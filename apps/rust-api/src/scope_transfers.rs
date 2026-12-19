//! Explicit ownership changes for existing datasets and adapters.
use super::*;
use sceneworks_core::safe_path::{confine_under, Confinement};

pub(crate) const PROMOTED_LORA_DIR: &str = "promoted-loras";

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

pub(crate) async fn lock_job_replay(
    state: &AppState,
    job_id: &str,
    changes: &JsonObject,
) -> Result<Option<tokio::sync::OwnedMutexGuard<()>>, ApiError> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _| store.get_job(&job_id)
    })
    .await?;
    let frozen_clips = job.job_type == JobType::LoraTrain
        && job
            .payload
            .contains_key(sceneworks_core::training::ltx_clip::PREPARATION_KEY);
    if frozen_clips {
        // Replay may change the resume switch, but must keep the original media and workspace.
        crate::jobs::validate_ltx_clip_replay(&job.payload, changes)?;
    }
    let mut payload = job.payload;
    payload.extend(changes.clone());
    let guard = lock_job_payload(state, &job.job_type, job.project_id.as_deref(), &payload).await?;
    if frozen_clips {
        validate_frozen_catalog_clips(state, job.project_id.as_deref(), payload).await?;
    }
    Ok(guard)
}

/// Check the source job's frozen inputs under the same lock that protects removal and enqueue.
/// A prepared bundle does not need its original clip and has no clip preparation entry.
async fn validate_frozen_catalog_clips(
    state: &AppState,
    project_id: Option<&str>,
    mut payload: JsonObject,
) -> Result<(), ApiError> {
    use sceneworks_core::catalog_local_sources::CatalogDirectory;
    use sceneworks_core::training::{
        ltx_clip::{ClipPreparation, PREPARATION_KEY},
        TrainingPlan,
    };
    use sceneworks_core::training_store::is_catalog_video_dataset;

    let invalid_plan = || {
        ApiError::conflict("This saved LTX-2.5 job has invalid clip preparation. Start a new job in Training Studio.")
    };
    let project_id = project_id.ok_or_else(invalid_plan)?.to_owned();
    let preparation: ClipPreparation =
        serde_json::from_value(payload.remove(PREPARATION_KEY).ok_or_else(invalid_plan)?)
            .map_err(|_| invalid_plan())?;
    let plan: TrainingPlan =
        serde_json::from_value(payload.remove("plan").ok_or_else(invalid_plan)?)
            .map_err(|_| invalid_plan())?;
    preparation
        .validate_for_plan(&plan)
        .map_err(|_| invalid_plan())?;

    let dataset_id = plan.dataset.dataset_id.clone();
    let missing = project_call(state.clone(), move |store| {
        let (dataset, root, _) =
            store.training_dataset_for_plan(&project_id, &plan.dataset.dataset_id)?;
        let relative = FsPath::new("training/datasets")
            .join(&dataset.id)
            .join("videos");
        let workspace = PathBuf::from(store.get_project(&project_id)?.path);
        let clips = workspace
            .canonicalize()
            .and_then(|workspace| CatalogDirectory::open(&workspace))
            .and_then(|workspace| workspace.directory(&relative, false));
        let missing = preparation.items.into_iter().find(|clip| {
            let file = format!("{}.mp4", clip.item_id);
            !is_catalog_video_dataset(&dataset)
                || FsPath::new(&plan.dataset.items[clip.item_index].image_path)
                    != root.join("videos").join(&file)
                || !clips
                    .as_ref()
                    .is_ok_and(|directory| directory.open_file(&file).is_ok())
        });
        Ok(missing.map(|clip| clip.item_id))
    })
    .await?;
    if let Some(item_id) = missing {
        return Err(ApiError::typed(
            StatusCode::CONFLICT,
            "A saved video clip for this job is unavailable. Restore that clip or start a new job in Training Studio using the current dataset.",
            "catalog_video_clip_unavailable",
            json!({"datasetId": dataset_id, "itemId": item_id}),
        ));
    }
    Ok(())
}

pub(crate) async fn lock_job_payload(
    state: &AppState,
    job_type: &JobType,
    project_id: Option<&str>,
    payload: &JsonObject,
) -> Result<Option<tokio::sync::OwnedMutexGuard<()>>, ApiError> {
    let dataset_ids = dataset_ids(payload);
    if let (Some(queue_project), Some(payload_project)) =
        (project_id, payload.get("projectId").and_then(Value::as_str))
    {
        if queue_project != payload_project {
            return Err(ApiError::bad_request(
                "Queue and payload projectId must match",
            ));
        }
    }
    let project_id = job_project_id(job_type, project_id, payload);
    let Some(project_id) =
        project_id.filter(|_| !dataset_ids.is_empty() || is_lora_writer(job_type))
    else {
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

pub(crate) async fn ensure_lora_not_promoted(state: &AppState, id: &str) -> Result<(), ApiError> {
    let entries = load_manifest_snapshot(
        state,
        &state.settings.config_dir.join("manifests/user.loras.jsonc"),
        "loras",
    )
    .await?;
    if entries.iter().any(|entry| {
        entry.get("id").and_then(Value::as_str) == Some(id)
            && entry
                .get("promotedFromProjectId")
                .and_then(Value::as_str)
                .is_some()
    }) {
        return Err(conflict(
            "This LoRA has been promoted to the global library; choose a new project LoRA ID",
        ));
    }
    Ok(())
}

fn is_lora_writer(job_type: &JobType) -> bool {
    matches!(
        job_type,
        JobType::LoraImport | JobType::LoraTrain | JobType::ControlTraining
    )
}

pub(crate) async fn ensure_job_lora_ownership(
    state: &AppState,
    job_type: &JobType,
    project_id: Option<&str>,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    if !is_lora_writer(job_type) || job_project_id(job_type, project_id, payload).is_none() {
        return Ok(());
    }
    if *job_type != JobType::LoraImport
        && payload
            .get("manifestEntry")
            .and_then(|entry| entry.get("scope"))
            .and_then(Value::as_str)
            == Some("global")
    {
        return Ok(());
    }
    for id in lora_ids(payload) {
        ensure_lora_not_promoted(state, id).await?;
    }
    Ok(())
}

pub(crate) async fn ensure_replay_lora_ownership(
    state: &AppState,
    job_id: &str,
    changes: &JsonObject,
) -> Result<(), ApiError> {
    let job = store_call(state.clone(), {
        let id = job_id.to_owned();
        move |store, _| store.get_job(&id)
    })
    .await?;
    let mut payload = job.payload;
    payload.extend(changes.clone());
    ensure_job_lora_ownership(state, &job.job_type, job.project_id.as_deref(), &payload).await
}

fn job_project_id<'a>(
    _job_type: &JobType,
    project_id: Option<&'a str>,
    payload: &'a JsonObject,
) -> Option<&'a str> {
    // Dataset consumers and imports resolve paths from the payload selector.
    // Admission rejects a mismatch; scans also consider the queue scope for old jobs.
    payload
        .get("projectId")
        .and_then(Value::as_str)
        .or(project_id)
}

fn lora_ids(payload: &JsonObject) -> Vec<&str> {
    [
        payload.get("loraId"),
        payload
            .get("manifestEntry")
            .and_then(|entry| entry.get("id")),
        payload
            .get("plan")
            .and_then(|plan| plan.pointer("/output/loraId")),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .collect()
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

/// Call with the workspace submission lock held so no new job can pin the dataset meanwhile.
pub(crate) async fn dataset_has_unfinished_jobs(
    state: &AppState,
    project_id: &str,
    dataset_id: &str,
) -> Result<bool, ApiError> {
    Ok(crate::refmods::unfinished_jobs(state)
        .await?
        .iter()
        .any(|job| {
            (job_project_id(&job.job_type, job.project_id.as_deref(), &job.payload)
                == Some(project_id)
                || job.project_id.as_deref() == Some(project_id))
                && dataset_ids(&job.payload).contains(&dataset_id)
        }))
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
    if dataset_has_unfinished_jobs(&state, &project_id, &dataset_id).await? {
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

fn validated_lora_cached_sources(
    entry: &Value,
    installed: &FsPath,
    data: &FsPath,
) -> Result<Option<std::collections::BTreeMap<String, PathBuf>>, ApiError> {
    if crate::loras::lora_huggingface_cached_file(entry, data).as_deref() != Some(installed) {
        return Ok(None);
    }
    use sceneworks_core::model_artifacts::{
        ArtifactFile, ArtifactIdentity, ArtifactMemberRole, ResolvedBundleClosure,
        ResolvedBundleMember,
    };
    let repo = entry
        .pointer("/source/repo")
        .or_else(|| entry.get("repo"))
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("Cached LoRA has no repository"))?;
    let snapshot = installed.ancestors().find(|path| {
        path.parent()
            .and_then(FsPath::file_name)
            .and_then(|name| name.to_str())
            == Some("snapshots")
    });
    let Some(snapshot) = snapshot else {
        return Ok(None);
    };
    let resolve = || -> Result<std::collections::BTreeMap<String, PathBuf>, sceneworks_core::model_artifacts::ArtifactContractError> {
        // A cached paired adapter must retain every declared final file, rather
        // than only the catalog's first loadable expert.
        let declared = entry.pointer("/source/files").or_else(|| entry.get("files")).and_then(Value::as_array);
        let files = match declared.filter(|files| !files.is_empty() && files.iter().all(|file| file.as_str().is_some_and(|name| !name.contains(['*', '?', '['])))) {
            Some(files) => files.iter().map(|file| ArtifactFile::new(file.as_str().unwrap())).collect::<Result<Vec<_>, _>>()?,
            None => vec![ArtifactFile::new(installed.strip_prefix(snapshot).unwrap())?],
        };
        let identity = ArtifactIdentity::pinned(
            repo,
            snapshot.file_name().unwrap().to_string_lossy(),
            "lora",
        )?;
        let closure = ResolvedBundleClosure::new(vec![ResolvedBundleMember {
            role: ArtifactMemberRole::Primary,
            component_id: None,
            source: identity.clone(),
            tier: None,
            source_subpath: PathBuf::new(),
            destination: PathBuf::new(),
            files,
        }])?;
        Ok(closure.source_file_locations(&identity, snapshot)?.into_iter().map(|location| (location.output_path.to_string_lossy().into_owned(), location.source_path)).collect())
    };
    resolve()
        .map(Some)
        .map_err(|error| ApiError::bad_request(error.to_string()))
}

async fn ensure_no_lora_writers(
    state: &AppState,
    project_id: &str,
    lora_id: &str,
) -> Result<(), ApiError> {
    let jobs = store_call(state.clone(), |store, _| {
        let mut jobs = store.list_unfinished_jobs()?;
        for id in store.pending_terminal_progress_side_effect_job_ids_as_of(i64::MAX, usize::MAX)? {
            jobs.push(store.get_job(&id)?);
        }
        Ok(jobs)
    })
    .await?;
    if jobs.iter().any(|job| {
        (job_project_id(&job.job_type, job.project_id.as_deref(), &job.payload) == Some(project_id)
            || job.project_id.as_deref() == Some(project_id))
            && lora_ids(&job.payload).contains(&lora_id)
    }) {
        return Err(conflict(
            "Wait for this LoRA's jobs and pending registration recovery to finish before promoting it",
        ));
    }
    Ok(())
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
    // Check registration recovery as well as live jobs, including handoffs in backoff.
    // The serializer is released during copying and reacquired for the final scan.
    let _progress_guard = state.progress_side_effects_lock.lock().await;
    ensure_no_lora_writers(&state, &project_id, &lora_id).await?;
    drop(_progress_guard);
    let original = load_manifest_snapshot(&state, &source_manifest, "loras").await?;
    let global = load_manifest_snapshot(&state, &global_manifest, "loras").await?;
    let builtin = load_manifest_snapshot(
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
    let entry_for_copy = entry.clone();
    let project_id_for_copy = project_id.clone();
    let mut approved_sources = vec![
        data.clone(),
        project.join("loras"),
        sceneworks_core::hf_home::model_source_library(&data)
            .root()
            .to_path_buf(),
    ];
    approved_sources.extend(state.settings.external_model_roots.clone());
    #[cfg(test)]
    let copy_hook = state.test_hooks.lora_promotion_copy_once.lock().take();
    let (promoted, published_directory, staging) =
        tokio::task::spawn_blocking(move || -> Result<_, ApiError> {
            let normalized = crate::loras::normalize_lora_entry(
                entry_for_copy.clone(),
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
            validate_import_source_path(&installed.to_string_lossy(), &approved_sources)?;
            let cached_sources = validated_lora_cached_sources(&entry_for_copy, &installed, &data)?;
            let (source_root, files) = if let Some(sources) = &cached_sources {
                (
                    installed.parent().unwrap().to_path_buf(),
                    sources.keys().cloned().collect::<Vec<_>>(),
                )
            } else if installed.is_file() {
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
                let declared = entry_for_copy.get("files").and_then(Value::as_array);
                let concrete = declared.is_some_and(|files| {
                    !files.is_empty()
                        && files.iter().all(|file| {
                            file.as_str()
                                .is_some_and(|name| !name.contains(['*', '?', '[']))
                        })
                });
                let files = if concrete {
                    trusted_adapter_files(entry_for_copy.get("files"), &installed).ok_or_else(
                        || ApiError::bad_request("LoRA adapter files are missing or invalid"),
                    )?
                } else {
                    Vec::new()
                };
                (installed, files)
            };
            let directory = confine_under(
                &data,
                &format!("{PROMOTED_LORA_DIR}/{id_for_copy}"),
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
            #[cfg(test)]
            let _copy_scope = copy_hook.map(|hook| hook.pause());
            if files.is_empty() {
                sceneworks_core::store_util::copy_dir_recursive(&source_root, staging.path())?;
            }
            for name in &files {
                let source = match cached_sources
                    .as_ref()
                    .and_then(|sources| sources.get(name))
                {
                    Some(source) => source.clone(),
                    None => confine_under(&source_root, name, Confinement::SymlinkSafe)
                        .map_err(|error| ApiError::bad_request(error.to_string()))?,
                };
                let target = confine_under(staging.path(), name, Confinement::SymlinkSafe)
                    .map_err(|error| ApiError::bad_request(error.to_string()))?;
                std::fs::create_dir_all(target.parent().unwrap())
                    .map_err(|error| ApiError::internal(error.to_string()))?;
                std::fs::copy(source, target)
                    .map_err(|error| ApiError::internal(error.to_string()))?;
            }
            let mut promoted = entry_for_copy;
            promoted["scope"] = json!("global");
            promoted["promotedFromProjectId"] = json!(project_id_for_copy);
            // Keep remote source metadata and training provenance, but local install ownership
            // now belongs to the global library. Historical run files remain in the project.
            promoted["source"]["path"] = json!(format!("{PROMOTED_LORA_DIR}/{id_for_copy}"));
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
            Ok((promoted, directory, staging))
        })
        .await
        .map_err(|error| ApiError::internal(error.to_string()))??;
    // Copies may be large. Only the revalidated manifest transaction holds the
    // process/file locks, so unrelated worker imports can publish during staging.
    let _progress_guard = state.progress_side_effects_lock.lock().await;
    ensure_no_lora_writers(&state, &project_id, &lora_id).await?;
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
    if original
        .iter()
        .find(|value| value.get("id").and_then(Value::as_str) == Some(&lora_id))
        != Some(&entry)
    {
        return Err(conflict(
            "The project LoRA changed while copying; refresh and try again",
        ));
    }
    let mut global = load_manifest_entries(&state, &global_manifest, "loras").await?;
    let builtin = load_manifest_snapshot(
        &state,
        &state
            .settings
            .config_dir
            .join("manifests/builtin.loras.jsonc"),
        "loras",
    )
    .await?;
    if global
        .iter()
        .chain(builtin.iter())
        .any(|value| value.get("id").and_then(Value::as_str) == Some(&lora_id))
        || published_directory.exists()
    {
        return Err(conflict(
            "The global LoRA destination changed while copying; refresh and try again",
        ));
    }
    tokio::fs::rename(staging.path(), &published_directory)
        .await
        .map_err(|error| ApiError::internal(error.to_string()))?;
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

    async fn promotion_fixture() -> (tempfile::TempDir, Settings, axum::Router, AppState, Value) {
        let temp = tempfile::tempdir().unwrap();
        let settings = test_settings(&temp);
        let (app, state) = create_app_with_state(settings.clone()).unwrap();
        let (_, project) = create_project(app.clone(), &"Source").await;
        let root = PathBuf::from(project["path"].as_str().unwrap());
        let adapter = root.join("loras/existing/adapter.safetensors");
        std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
        write_test_safetensors(&adapter);
        std::fs::write(root.join("loras/manifest.jsonc"), serde_json::to_vec(&json!({"loras":[{"id":"existing","scope":"project","source":{"provider":"local","path":"loras/existing"},"files":["adapter.safetensors"]}]})).unwrap()).unwrap();
        (temp, settings, app, state, project)
    }

    #[tokio::test]
    async fn lora_promotion_refuses_an_unapproved_absolute_source_in_a_saved_manifest() {
        let (_temp, settings, app, _state, project) = promotion_fixture().await;
        let external = tempfile::tempdir().unwrap();
        let source = external.path().join("private.safetensors");
        write_test_safetensors(&source);
        let root = PathBuf::from(project["path"].as_str().unwrap());
        std::fs::write(
            root.join("loras/manifest.jsonc"),
            serde_json::to_vec(&json!({"loras":[{"id":"external","scope":"project","source":{"provider":"local","path":source}}]})).unwrap(),
        ).unwrap();
        let (status, refused) = request(
            app,
            "POST",
            &format!(
                "/api/v1/loras/external/promote?projectId={}",
                project["id"].as_str().unwrap()
            ),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
        assert!(source.is_file());
        assert!(!settings.data_dir.join("promoted-loras/external").exists());
    }

    #[tokio::test]
    async fn raw_payload_scoped_dataset_consumers_block_moves_and_replays_after_moves() {
        let temp = tempfile::tempdir().unwrap();
        let (app, _state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, source) = create_project(app.clone(), &"Source").await;
        let (_, destination) = create_project(app.clone(), &"Destination").await;
        let project_id = source["id"].as_str().unwrap();
        let (_, dataset) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/projects/{project_id}/training/datasets"),
            json!({"name":"Captions"}),
        )
        .await;
        let dataset_id = dataset["id"].as_str().unwrap();
        let raw = json!({"type":"training_caption","payload":{"projectId":project_id,"datasetId":dataset_id,"mode":"triggerOnly"},"requestedGpu":"auto"});
        let (status, queued) = request(app.clone(), "POST", "/api/v1/jobs", raw.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "{queued}");
        let job_id = queued["id"].as_str().unwrap();
        let uri = format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/move");
        let body = json!({"destinationProjectId":destination["id"],"expectedVersion":1});
        let (status, refused) = request(app.clone(), "POST", &uri, body.clone()).await;
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        let (status, _) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/cancel"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, moved) = request(app.clone(), "POST", &uri, body).await;
        assert_eq!(status, StatusCode::OK, "{moved}");
        for (path, payload) in [
            ("/api/v1/jobs".to_owned(), raw),
            (format!("/api/v1/jobs/{job_id}/retry"), json!({})),
            (
                format!("/api/v1/jobs/{job_id}/duplicate"),
                json!({"payloadChanges":{}}),
            ),
        ] {
            let (status, refused) = request(app.clone(), "POST", &path, payload).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{refused}");
        }
        let (status, refused) = request(app,"POST","/api/v1/jobs",json!({"type":"training_caption","projectId":source["id"],"payload":{"projectId":destination["id"],"datasetId":dataset_id},"requestedGpu":"auto"})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    }

    #[tokio::test]
    async fn deleting_an_import_named_promoted_preserves_promoted_adapters() {
        let (_temp, settings, app, state, project) = promotion_fixture().await;
        let (status, promoted) = request(
            app.clone(),
            "POST",
            &format!(
                "/api/v1/loras/existing/promote?projectId={}",
                project["id"].as_str().unwrap()
            ),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{promoted}");
        let (status, imported) = request(
            app.clone(),
            "POST",
            "/api/v1/loras/import",
            json!({"scope":"global","loraId":"promoted","repo":"owner/another-adapter"}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{imported}");
        // Publish the normal import's worker-owned entry and directory, then delete
        // it through the normal API. Its parent must never own promoted bytes.
        let job = state
            .jobs_store
            .get_job(imported["id"].as_str().unwrap())
            .unwrap();
        let directory = PathBuf::from(job.payload["targetDir"].as_str().unwrap());
        std::fs::create_dir_all(&directory).unwrap();
        write_test_safetensors(&directory.join("another.safetensors"));
        mutate_manifest_entries(
            &state,
            &settings.config_dir.join("manifests/user.loras.jsonc"),
            "loras",
            |mut entries| {
                entries.push(job.payload["manifestEntry"].clone());
                Ok((entries, ()))
            },
        )
        .await
        .unwrap();
        let (status, deleted) = request(
            app.clone(),
            "DELETE",
            "/api/v1/loras/promoted?scope=global&permanent=true",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{deleted}");
        assert!(!directory.exists());
        let promoted_file = settings
            .data_dir
            .join("promoted-loras/existing/adapter.safetensors");
        assert!(promoted_file.is_file());
        let (_, catalog) = request(app.clone(), "GET", "/api/v1/loras", Value::Null).await;
        let entry = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "existing")
            .unwrap();
        assert_eq!(entry["installState"], "installed");
        let (status, deleted) = request(
            app,
            "DELETE",
            "/api/v1/loras/existing?scope=global&permanent=true",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{deleted}");
        assert!(!promoted_file.exists());
    }

    #[tokio::test]
    async fn promoted_training_refuses_old_output_replays_and_allows_independent_continuation() {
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
        let (_, project) = create_project(app.clone(), &"Wan source").await;
        let project_id = project["id"].as_str().unwrap();
        let (job_id, directory, adapter) =
            submit_real_training_job(app.clone(), project_id, &settings.data_dir).await;
        let payload = private_training_payload(&settings.data_dir, &job_id);
        let id = payload["manifestEntry"]["id"].as_str().unwrap();
        stage_trained_adapter(&directory, &adapter);
        let claim = claim_training_job(&app, &job_id).await;
        let (status,completed) = request(app.clone(),"POST",&format!("/api/v1/jobs/{job_id}/progress"),with_attempt_claim(json!({"status":"completed","stage":"completed","progress":1,"message":"Training completed","workerId":TEST_TRAINING_WORKER_ID,"result":{"outputPath":adapter}}),&claim)).await;
        assert_eq!(status, StatusCode::OK, "{completed}");
        let (status, promoted) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/loras/{id}/promote?projectId={project_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{promoted}");
        for (path, body) in [
            (format!("/api/v1/jobs/{job_id}/retry"), json!({})),
            (
                format!("/api/v1/jobs/{job_id}/duplicate"),
                json!({"payloadChanges":{}}),
            ),
            (
                "/api/v1/jobs".to_owned(),
                json!({"type":"lora_train","projectId":project_id,"payload":payload,"requestedGpu":"auto"}),
            ),
        ] {
            let (status, refused) = request(app.clone(), "POST", &path, body).await;
            assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        }
        assert!(crate::refmods::unfinished_jobs(&state)
            .await
            .unwrap()
            .is_empty());
        // Continuing a historical run has a fresh output identity and remains valid.
        let steps = payload["plan"]["config"]["steps"].as_u64().unwrap();
        let stem = adapter.file_stem().unwrap().to_str().unwrap();
        let header=serde_json::to_vec(&json!({"__metadata__":{"format":"candle-gen-resume-v1","step":steps.to_string(),"update_idx":steps.to_string(),"training_config":format!("steps={steps};accum=1;scheduler=Cosine"),"request_fingerprint":"dataset-identity"},"factor.test":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(1.25f32.to_le_bytes());
        std::fs::write(
            directory.join(format!("{stem}-step{steps:06}.resume.safetensors")),
            bytes,
        )
        .unwrap();
        let (status, continued) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/training/jobs/{job_id}/continue"),
            json!({"additionalSteps":1000}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{continued}");
        let next_job_id = continued["id"].as_str().unwrap();
        let next_payload = private_training_payload(&settings.data_dir, next_job_id);
        assert_ne!(next_payload["manifestEntry"]["id"], id);
        let next_directory = PathBuf::from(
            next_payload["plan"]["output"]["outputDir"]
                .as_str()
                .unwrap(),
        );
        let next_adapter =
            next_directory.join(next_payload["plan"]["output"]["fileName"].as_str().unwrap());
        stage_trained_adapter(&next_directory, &next_adapter);
        let claim = claim_training_job(&app, next_job_id).await;
        let (status,completed)=request(app.clone(),"POST",&format!("/api/v1/jobs/{next_job_id}/progress"),with_attempt_claim(json!({"status":"completed","stage":"completed","progress":1,"message":"Training completed","workerId":TEST_TRAINING_WORKER_ID,"result":{"outputPath":next_adapter}}),&claim)).await;
        assert_eq!(status, StatusCode::OK, "{completed}");
        let (_, catalog) = request(
            app,
            "GET",
            &format!("/api/v1/loras?projectId={project_id}"),
            Value::Null,
        )
        .await;
        let old = catalog
            .as_array()
            .unwrap()
            .iter()
            .filter(|entry| entry["id"] == id)
            .collect::<Vec<_>>();
        assert_eq!(old.len(), 1);
        assert_eq!(old[0]["scope"], "global");
        assert!(catalog
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["id"] == next_payload["manifestEntry"]["id"]
                && entry["scope"] == "project"));
    }

    #[tokio::test]
    async fn lora_import_replays_wait_for_promotion_and_cannot_restore_project_ownership() {
        let (_temp, settings, app, state, project) = promotion_fixture().await;
        let project_id = project["id"].as_str().unwrap();
        let (status, imported) = request(app.clone(), "POST", "/api/v1/loras/import", json!({"scope":"project","projectId":project_id,"loraId":"existing","repo":"owner/adapter"})).await;
        assert_eq!(status, StatusCode::CREATED, "{imported}");
        let job_id = imported["id"].as_str().unwrap();
        let raw_payload = state.jobs_store.get_job(job_id).unwrap().payload;
        let (status, canceled) = request(
            app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/cancel"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{canceled}");
        let hook = Arc::new(crate::test_hooks::BlockingIoTestHook::default());
        *state.test_hooks.lora_promotion_copy_once.lock() = Some(hook.clone());
        let promotion_app = app.clone();
        let uri = format!("/api/v1/loras/existing/promote?projectId={project_id}");
        let promotion =
            tokio::spawn(async move { request(promotion_app, "POST", &uri, Value::Null).await });
        hook.wait_until_reached().await;
        let mut replays = Vec::new();
        for (uri, body) in [
            (format!("/api/v1/jobs/{job_id}/retry"), json!({})),
            (
                format!("/api/v1/jobs/{job_id}/duplicate"),
                json!({"payloadChanges":{}}),
            ),
            (
                "/api/v1/jobs".to_owned(),
                json!({"type":"lora_import","payload":raw_payload,"requestedGpu":"auto"}),
            ),
        ] {
            let app = app.clone();
            replays.push(tokio::spawn(async move {
                request(app, "POST", &uri, body).await
            }));
        }
        for replay in &mut replays {
            assert!(tokio::time::timeout(Duration::from_millis(50), replay)
                .await
                .is_err());
        }
        // Uses the same short process/file-lock transaction as an unrelated
        // global import publication. Both locks must remain available mid-copy.
        let manifest = settings.config_dir.join("manifests/user.loras.jsonc");
        tokio::time::timeout(
            Duration::from_secs(1),
            mutate_manifest_entries(&state, &manifest, "loras", |mut entries| {
                entries.push(json!({"id":"unrelated","scope":"global"}));
                Ok((entries, ()))
            }),
        )
        .await
        .expect("global publication blocked by a copy")
        .unwrap();
        hook.release();
        let (status, promoted) = promotion.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{promoted}");
        for replay in replays {
            let (status, refused) = replay.await.unwrap();
            assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        }
        let (status, refused) = request(app, "POST", "/api/v1/loras/import", json!({"scope":"project","projectId":project_id,"loraId":"existing","repo":"owner/adapter"})).await;
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        assert!(crate::refmods::unfinished_jobs(&state)
            .await
            .unwrap()
            .is_empty());
        let entries = load_manifest_entries(&state, &manifest, "loras")
            .await
            .unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().any(|entry| entry["id"] == "unrelated"));
        assert!(load_manifest_entries(
            &state,
            &PathBuf::from(project["path"].as_str().unwrap()).join("loras/manifest.jsonc"),
            "loras"
        )
        .await
        .unwrap()
        .is_empty());
    }

    #[tokio::test]
    async fn lora_promotion_revalidates_source_and_destination_after_copying() {
        for change_source in [true, false] {
            let (_temp, settings, app, state, project) = promotion_fixture().await;
            let hook = Arc::new(crate::test_hooks::BlockingIoTestHook::default());
            *state.test_hooks.lora_promotion_copy_once.lock() = Some(hook.clone());
            let uri = format!(
                "/api/v1/loras/existing/promote?projectId={}",
                project["id"].as_str().unwrap()
            );
            let promotion =
                tokio::spawn(async move { request(app, "POST", &uri, Value::Null).await });
            hook.wait_until_reached().await;
            let manifest = if change_source {
                PathBuf::from(project["path"].as_str().unwrap()).join("loras/manifest.jsonc")
            } else {
                settings.config_dir.join("manifests/user.loras.jsonc")
            };
            mutate_manifest_entries(&state, &manifest, "loras", |mut entries| {
                if change_source {
                    entries[0]["notes"] = json!("edited during copy");
                } else {
                    entries.push(json!({"id":"existing","notes":"concurrent global import"}));
                }
                Ok((entries, ()))
            })
            .await
            .unwrap();
            hook.release();
            let (status, refused) = promotion.await.unwrap();
            assert_eq!(status, StatusCode::CONFLICT, "{refused}");
            let parent = settings.data_dir.join("promoted-loras");
            assert!(!parent.join("existing").exists());
            assert_eq!(
                std::fs::read_dir(parent).unwrap().count(),
                0,
                "staging leaked"
            );
            let entries = load_manifest_entries(&state, &manifest, "loras")
                .await
                .unwrap();
            assert!(entries[0]["notes"]
                .as_str()
                .unwrap()
                .contains(if change_source {
                    "edited"
                } else {
                    "concurrent"
                }));
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn lora_promotion_copies_hf_blob_links_and_rejects_links_outside_the_repository() {
        for outside in [false, true] {
            let (_temp, settings, app, _state, project) = promotion_fixture().await;
            let _cache = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
                settings.data_dir.clone(),
                _temp.path().join("hub"),
            );
            let library = sceneworks_core::hf_home::model_source_library(&settings.data_dir);
            let repository = library.repository_root("owner/adapter").unwrap();
            let revision = "a".repeat(40);
            let snapshot = repository.join("snapshots").join(&revision);
            std::fs::create_dir_all(&snapshot).unwrap();
            std::fs::create_dir_all(repository.join("blobs")).unwrap();
            let blob = if outside {
                settings.data_dir.join("outside.safetensors")
            } else {
                repository.join("blobs/adapter-blob")
            };
            write_test_safetensors(&blob);
            let link = if outside {
                blob
            } else {
                PathBuf::from("../../blobs/adapter-blob")
            };
            std::os::unix::fs::symlink(link, snapshot.join("adapter.safetensors")).unwrap();
            write_test_safetensors(&repository.join("blobs/second-blob"));
            std::os::unix::fs::symlink(
                "../../blobs/second-blob",
                snapshot.join("second.safetensors"),
            )
            .unwrap();
            let manifest =
                PathBuf::from(project["path"].as_str().unwrap()).join("loras/manifest.jsonc");
            std::fs::write(manifest, serde_json::to_vec(&json!({"loras":[{"id":"cached","scope":"project","source":{"provider":"huggingface","repo":"owner/adapter","revision":revision,"files":["adapter.safetensors","second.safetensors"]}}]})).unwrap()).unwrap();
            let (status, result) = request(
                app,
                "POST",
                &format!(
                    "/api/v1/loras/cached/promote?projectId={}",
                    project["id"].as_str().unwrap()
                ),
                Value::Null,
            )
            .await;
            if outside {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
            } else {
                assert_eq!(status, StatusCode::OK, "{result}");
                assert!(settings
                    .data_dir
                    .join("promoted-loras/cached/adapter.safetensors")
                    .is_file());
                assert!(settings
                    .data_dir
                    .join("promoted-loras/cached/second.safetensors")
                    .is_file());
            }
        }
    }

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
                memory_warning: None,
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
            .join("promoted-loras/legacy/nested/adapter.safetensors")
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
                memory_warning: None,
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
        let global_dir = settings.data_dir.join("promoted-loras/my-adapter");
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
