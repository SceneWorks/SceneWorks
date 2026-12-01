//! MiniMax-H3 RefMods (SW-F281, SW-6056): the RefMod catalog, the `ref_mod_create` job route, the
//! completion registrar and the video-submission check for `refModIds`.
//!
//! RefMods have a catalog of their own — `config_dir/manifests/user.refmods.jsonc`, field
//! `refmods`, written atomically under the shared manifest file lock — and their artifacts live
//! under `<data>/refmods/<id>/<id>.safetensors`. Artifact paths are always recomputed from a
//! validated RefMod id, never read from a job payload or a manifest entry.

use super::*;
use sceneworks_core::refmod::{
    asset_is_refmod_image, load_refmod_artifact, new_refmod_id, preview_refmod_tokens,
    purge_refmod_tombstone, refmod_artifact_file_name, refmod_artifact_path,
    refmod_artifact_relative_path, refmod_vae_identity_from_manifest_entry,
    restore_refmod_tombstone, source_image_geometry, tombstone_refmod_artifact, validate_refmod_id,
    RefModEngine, RefModEngineError, RefModPublishError, RefModRecipe, RefModSourceGeometry,
    RefModTokenPreview, REFMOD_MANIFEST_FIELD, REFMOD_MANIFEST_FILE, REFMOD_MAX_SOURCE_ASSETS,
    REFMOD_MODEL_ID,
};

/// `POST /api/v1/projects/:project_id/ref-mods/jobs` body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModJobRequest {
    /// Ordered project image asset ids; order is the RefMod's latent frame order.
    pub source_asset_ids: Vec<String>,
    #[serde(default)]
    pub recipe: RefModRecipe,
    #[serde(default = "default_requested_gpu")]
    pub requested_gpu: String,
}

/// `POST /api/v1/projects/:project_id/ref-mods/preview` body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModPreviewRequest {
    pub source_asset_ids: Vec<String>,
    #[serde(default)]
    pub recipe: RefModRecipe,
}

fn default_requested_gpu() -> String {
    "auto".to_owned()
}

/// The RefMod engine this API process validates artifacts with. Tests substitute a fake through
/// the test hooks; production always uses the engine linked into the build.
pub(crate) fn refmod_engine(state: &AppState) -> Arc<dyn RefModEngine> {
    #[cfg(test)]
    if let Some(engine) = state.test_hooks.refmod_engine_override.lock().clone() {
        return engine;
    }
    let _ = state;
    sceneworks_core::refmod::linked_refmod_engine()
}

fn refmod_manifest_path(state: &AppState) -> PathBuf {
    state
        .settings
        .config_dir
        .join("manifests")
        .join(REFMOD_MANIFEST_FILE)
}

fn not_found(detail: impl Into<String>) -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        detail: detail.into(),
        code: None,
        context: None,
    }
}

fn refmod_error(error: sceneworks_core::refmod::RefModError) -> ApiError {
    ApiError::bad_request(error.message)
}

/// Normalize one catalog entry for the wire: install state from the recomputed artifact path.
fn normalize_refmod_entry(data_dir: &FsPath, mut entry: Value) -> Value {
    let installed = entry
        .get("id")
        .and_then(Value::as_str)
        .and_then(|id| refmod_artifact_path(data_dir, id).ok())
        .is_some_and(|path| path.is_file());
    if let Some(object) = entry.as_object_mut() {
        object.insert(
            "installState".to_owned(),
            Value::String(if installed { "installed" } else { "missing" }.to_owned()),
        );
    }
    entry
}

/// The whole RefMod catalog, newest first.
pub(crate) async fn refmod_catalog(state: &AppState) -> Result<Vec<Value>, ApiError> {
    let entries =
        load_manifest_entries(state, &refmod_manifest_path(state), REFMOD_MANIFEST_FIELD).await?;
    let data_dir = state.settings.data_dir.clone();
    let mut items = tokio::task::spawn_blocking(move || {
        entries
            .into_iter()
            .map(|entry| normalize_refmod_entry(&data_dir, entry))
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?;
    items.sort_by(|left, right| {
        let created = |item: &Value| {
            item.get("createdAt")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        created(right).cmp(&created(left))
    });
    Ok(items)
}

/// `GET /api/v1/ref-mods`.
pub(crate) async fn list_ref_mods(
    State(state): State<AppState>,
) -> Result<Json<Vec<Value>>, ApiError> {
    Ok(Json(refmod_catalog(&state).await?))
}

/// `GET /api/v1/ref-mods/:ref_mod_id`.
pub(crate) async fn get_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    validate_refmod_id(&ref_mod_id).map_err(refmod_error)?;
    refmod_catalog(&state)
        .await?
        .into_iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(ref_mod_id.as_str()))
        .map(Json)
        .ok_or_else(|| not_found(format!("RefMod not found: {ref_mod_id}")))
}

/// `DELETE /api/v1/ref-mods/:ref_mod_id`: remove the catalog entry, then its artifact directory.
pub(crate) async fn delete_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    validate_refmod_id(&ref_mod_id).map_err(refmod_error)?;
    // Files first, as a reversible step: move the directory to a tombstone, drop the catalog
    // entry, then purge the tombstone. A failure before the entry is gone restores the directory;
    // a failure after it leaves only a tombstone the sweep reclaims. Never an entry without a file.
    let data_dir = state.settings.data_dir.clone();
    let tombstone = blocking({
        let data_dir = data_dir.clone();
        let id = ref_mod_id.clone();
        move || tombstone_refmod_artifact(&data_dir, &id)
    })
    .await?;
    let removed = crate::manifest::remove_catalog_manifest_entry(
        &state,
        &refmod_manifest_path(&state),
        REFMOD_MANIFEST_FIELD,
        &ref_mod_id,
    )
    .await;
    let restore = |tombstone: Option<PathBuf>| {
        let data_dir = data_dir.clone();
        let id = ref_mod_id.clone();
        async move {
            if let Some(tombstone) = tombstone {
                blocking(move || restore_refmod_tombstone(&data_dir, &id, &tombstone)).await?;
            }
            Ok::<(), ApiError>(())
        }
    };
    match removed {
        Err(error) => {
            restore(tombstone).await?;
            Err(error)
        }
        Ok(None) => {
            restore(tombstone).await?;
            Err(not_found(format!("RefMod not found: {ref_mod_id}")))
        }
        Ok(Some(_)) => {
            if let Some(tombstone) = tombstone {
                if let Err(error) = blocking(move || purge_refmod_tombstone(&tombstone)).await {
                    // The entry is gone; a leftover tombstone is reclaimed by the startup sweep.
                    tracing::warn!(
                        event = "refmod_tombstone_purge_failed",
                        detail = %error.detail,
                        "deleted RefMod left a tombstone for the sweep"
                    );
                }
            }
            Ok(StatusCode::NO_CONTENT)
        }
    }
}

/// Run a RefMod filesystem step off the async executor, mapping its errors to API errors.
async fn blocking<T: Send + 'static>(
    step: impl FnOnce() -> Result<T, RefModPublishError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(step)
        .await
        .map_err(|error| ApiError::internal(error.to_string()))?
        .map_err(|error| match error {
            RefModPublishError::InvalidId(error) => refmod_error(error),
            other => ApiError::internal(other.to_string()),
        })
}

/// Refuse a RefMod submission when this build links no RefMod engine — before anything is queued.
pub(crate) fn ensure_refmod_engine_available(state: &AppState) -> Result<(), ApiError> {
    refmod_engine(state).ensure_available().map_err(|error| {
        ApiError::service_unavailable("refmod_engine_unavailable", error.to_string())
    })
}

/// Leftovers older than this are reclaimable; anything younger may belong to an in-flight publish.
pub(crate) const REFMOD_SWEEP_MIN_AGE: std::time::Duration = std::time::Duration::from_secs(3600);

/// Reclaim stale `.refmod-*.partial` temporaries, delete tombstones and published directories that
/// no catalog entry and no queued/running/completed `ref_mod_create` job owns. Run once at
/// startup; a failure is logged and never fatal.
pub(crate) async fn sweep_refmod_artifacts_once(
    state: &AppState,
    min_age: std::time::Duration,
) -> Result<sceneworks_core::refmod::RefModSweepReport, ApiError> {
    let catalog_ids = refmod_catalog(state)
        .await?
        .iter()
        .filter_map(|entry| entry.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect::<std::collections::HashSet<_>>();
    let jobs = store_call(state.clone(), |store, _timeout| {
        store.list_jobs(None, None, sceneworks_core::jobs_store::MAX_LISTED_JOBS)
    })
    .await?;
    let owned_ids = jobs
        .iter()
        .filter(|job| matches!(job.job_type, JobType::RefModCreate))
        .filter(|job| {
            !matches!(
                job.status,
                JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
            )
        })
        .filter_map(|job| {
            job.payload
                .get("refModId")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect::<std::collections::HashSet<_>>();
    let data_dir = state.settings.data_dir.clone();
    blocking(move || {
        sceneworks_core::refmod::sweep_refmod_artifacts(
            &data_dir,
            &catalog_ids,
            &owned_ids,
            min_age,
        )
    })
    .await
}

/// The ordered, validated source asset ids plus each image's geometry. Every asset must be a
/// still image inside the project; its path is confined by the project store.
async fn resolve_refmod_sources(
    state: &AppState,
    project_id: &str,
    source_asset_ids: &[String],
) -> Result<(Vec<String>, Vec<RefModSourceGeometry>), ApiError> {
    if source_asset_ids.is_empty() {
        return Err(ApiError::bad_request(
            "sourceAssetIds must list at least one project image",
        ));
    }
    if source_asset_ids.len() > REFMOD_MAX_SOURCE_ASSETS {
        return Err(ApiError::bad_request(format!(
            "sourceAssetIds must contain at most {REFMOD_MAX_SOURCE_ASSETS} images"
        )));
    }
    let mut ids = Vec::with_capacity(source_asset_ids.len());
    for id in source_asset_ids {
        let id = id.trim();
        if id.is_empty() {
            return Err(ApiError::bad_request(
                "sourceAssetIds must not contain blank ids",
            ));
        }
        ids.push(id.to_owned());
    }
    let project_id = project_id.to_owned();
    let lookup_ids = ids.clone();
    let paths = project_call(state.clone(), move |store| {
        let mut paths = Vec::with_capacity(lookup_ids.len());
        for asset_id in &lookup_ids {
            let asset = store.get_asset(&project_id, asset_id)?;
            if !asset_is_refmod_image(&asset) {
                return Err(ProjectStoreError::BadRequest(format!(
                    "Asset {asset_id} is not a still image; a RefMod is built from project images"
                )));
            }
            let relative_path = asset
                .get("file")
                .and_then(|file| file.get("path"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ProjectStoreError::BadRequest(format!("Asset {asset_id} has no file path"))
                })?;
            paths.push(store.project_file(&project_id, relative_path)?.path);
        }
        Ok(paths)
    })
    .await?;
    let geometries = tokio::task::spawn_blocking(move || {
        paths
            .iter()
            .map(|path| source_image_geometry(path))
            .collect::<Result<Vec<_>, _>>()
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
    .map_err(refmod_error)?;
    Ok((ids, geometries))
}

/// `POST /api/v1/projects/:project_id/ref-mods/preview`: the expected token count for the selected
/// images under the recipe, from image geometry alone (nothing is encoded).
pub(crate) async fn preview_ref_mod(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(request): ApiJson<RefModPreviewRequest>,
) -> Result<Json<RefModTokenPreview>, ApiError> {
    let (_, geometries) =
        resolve_refmod_sources(&state, &project_id, &request.source_asset_ids).await?;
    Ok(Json(
        preview_refmod_tokens(&geometries, &request.recipe).map_err(refmod_error)?,
    ))
}

/// `POST /api/v1/projects/:project_id/ref-mods/jobs`: queue a `ref_mod_create` job. The RefMod id
/// is minted here, so a retry of the job re-publishes the same RefMod rather than a second one.
pub(crate) async fn create_ref_mod_job(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(request): ApiJson<RefModJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let recipe = request.recipe.normalized().map_err(refmod_error)?;
    ensure_refmod_engine_available(&state)?;
    let (source_asset_ids, geometries) =
        resolve_refmod_sources(&state, &project_id, &request.source_asset_ids).await?;
    let preview = preview_refmod_tokens(&geometries, &recipe).map_err(refmod_error)?;
    let model_entry = crate::models::resolve_model_manifest_entry(&state, REFMOD_MODEL_ID).await?;
    let vae = refmod_vae_identity_from_manifest_entry(&model_entry).ok_or_else(|| {
        ApiError::service_unavailable(
            "refmod_vae_unavailable",
            format!(
                "The MiniMax-H3 video VAE is not declared in the model catalog ({REFMOD_MODEL_ID}); \
                 RefMods cannot be created on this install"
            ),
        )
    })?;
    let ref_mod_id = new_refmod_id();
    let mut payload = JsonObject::new();
    payload.insert("projectId".to_owned(), json!(project_id));
    payload.insert("refModId".to_owned(), json!(ref_mod_id));
    payload.insert("model".to_owned(), json!(REFMOD_MODEL_ID));
    payload.insert("sourceAssetIds".to_owned(), json!(source_asset_ids));
    payload.insert("recipe".to_owned(), json!(recipe));
    payload.insert("vae".to_owned(), json!(vae));
    payload.insert("tokenPreview".to_owned(), json!(preview));
    let job = create_generation_job(
        state,
        JobType::RefModCreate,
        Some(project_id),
        None,
        payload,
        request.requested_gpu,
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// Duplicating a `ref_mod_create` job creates a new RefMod: the payload change that gives the copy a
/// fresh id. `None` for every other job type.
pub(crate) async fn fresh_ref_mod_duplicate(
    state: &AppState,
    job_id: &str,
) -> Result<Option<JsonObject>, ApiError> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await?;
    if !matches!(job.job_type, JobType::RefModCreate) {
        return Ok(None);
    }
    let mut changes = JsonObject::new();
    changes.insert("refModId".to_owned(), json!(new_refmod_id()));
    Ok(Some(changes))
}

/// Completion hook (`apply_progress_side_effects`): register a completed `ref_mod_create` job's
/// artifact in the RefMod catalog. Self-gates on the job type, so it never fires for any other job.
pub(crate) async fn register_completed_ref_mod(
    state: &AppState,
    job: &JobSnapshot,
) -> Option<JsonObject> {
    if !matches!(job.job_type, JobType::RefModCreate) {
        return None;
    }
    let mut status = JsonObject::new();
    match register_ref_mod(state, job).await {
        Ok(ref_mod_id) => {
            status.insert("refModRegistered".to_owned(), Value::Bool(true));
            status.insert("refModId".to_owned(), Value::String(ref_mod_id));
        }
        Err(error) => {
            tracing::error!(
                event = "refmod_registration_failed",
                jobId = %job.id,
                detail = %error.detail,
                "failed to register a created RefMod"
            );
            status.insert("refModRegistered".to_owned(), Value::Bool(false));
            status.insert(
                "refModRegistrationError".to_owned(),
                Value::String(error.detail),
            );
        }
    }
    Some(status)
}

/// Idempotent upsert of one completed RefMod. The id comes from the API-minted payload, the path
/// is recomputed from it, and the artifact must exist with exactly the digest the worker reported
/// — so a replayed or recovered completion re-registers the same entry and a tampered or missing
/// file registers nothing.
async fn register_ref_mod(state: &AppState, job: &JobSnapshot) -> Result<String, ApiError> {
    let payload = &job.payload;
    let ref_mod_id = payload
        .get("refModId")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("ref_mod_create job has no refModId"))?
        .to_owned();
    validate_refmod_id(&ref_mod_id).map_err(refmod_error)?;
    let reported_sha = job
        .result
        .get("artifactSha256")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("ref_mod_create result has no artifactSha256"))?
        .to_owned();
    let path = refmod_artifact_path(&state.settings.data_dir, &ref_mod_id).map_err(refmod_error)?;
    let (actual_sha, bytes) = tokio::task::spawn_blocking({
        let path = path.clone();
        move || -> std::io::Result<(String, u64)> {
            let bytes = std::fs::metadata(&path)?.len();
            Ok((sceneworks_core::hashing::sha256_file(&path)?, bytes))
        }
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
    .map_err(|error| {
        ApiError::internal(format!(
            "RefMod artifact {} is missing: {error}",
            path.display()
        ))
    })?;
    if actual_sha != reported_sha {
        return Err(ApiError::internal(format!(
            "RefMod artifact {} does not match the digest the worker reported",
            path.display()
        )));
    }
    let recipe: RefModRecipe = payload
        .get("recipe")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| ApiError::internal(format!("ref_mod_create recipe: {error}")))?
        .unwrap_or_default();
    let result = &job.result;
    let mut provenance = result
        .get("provenance")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    provenance.insert("sourceProjectId".to_owned(), json!(job.project_id));
    provenance.insert("jobId".to_owned(), json!(job.id));
    provenance.insert("recipe".to_owned(), json!(recipe));
    if let Some(vae) = payload.get("vae") {
        provenance.insert("vae".to_owned(), vae.clone());
    }
    provenance.insert("artifactSha256".to_owned(), json!(actual_sha));
    let now = now_rfc3339();
    let mut entry = json!({
        "id": ref_mod_id,
        "name": recipe.name,
        "description": recipe.description,
        "conceptType": recipe.concept_type,
        "tags": recipe.tags,
        "kind": result.get("kind").cloned().unwrap_or(Value::Null),
        "latent": {
            "t": result.get("latentT").cloned().unwrap_or(Value::Null),
            "h": result.get("latentH").cloned().unwrap_or(Value::Null),
            "w": result.get("latentW").cloned().unwrap_or(Value::Null),
        },
        "tokenCount": result.get("tokenCount").cloned().unwrap_or(Value::Null),
        "baseModel": REFMOD_MODEL_ID,
        "family": sceneworks_core::model_family::MINIMAX_H3,
        "source": {
            "provider": "refmod",
            "path": refmod_artifact_relative_path(&ref_mod_id).map_err(refmod_error)?,
        },
        "files": [refmod_artifact_file_name(&ref_mod_id)],
        "artifactSha256": actual_sha,
        "artifactBytes": bytes,
        "provenance": provenance,
        "createdAt": now,
        "updatedAt": now,
    });
    let upsert_id = ref_mod_id.clone();
    mutate_manifest_entries(
        state,
        &refmod_manifest_path(state),
        REFMOD_MANIFEST_FIELD,
        move |entries| {
            let created_at = entries
                .iter()
                .find(|item| item.get("id").and_then(Value::as_str) == Some(upsert_id.as_str()))
                .and_then(|item| item.get("createdAt").cloned());
            if let (Some(created_at), Some(object)) = (created_at, entry.as_object_mut()) {
                object.insert("createdAt".to_owned(), created_at);
            }
            let mut entries = entries
                .into_iter()
                .filter(|item| item.get("id").and_then(Value::as_str) != Some(upsert_id.as_str()))
                .collect::<Vec<_>>();
            entries.push(entry);
            Ok((entries, ()))
        },
    )
    .await?;
    Ok(ref_mod_id)
}

/// Reject a video submission whose `refModIds` name an unknown RefMod or a file the engine refuses,
/// before anything is queued. Admission per model (`limits.maxRefMods`) and the selection shape are
/// already enforced by the shared request validation.
pub(crate) async fn validate_video_ref_mods(
    state: &AppState,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    let selections =
        sceneworks_core::video_request::VideoRequest::from_payload(payload).ref_mod_ids;
    if selections.is_empty() {
        return Ok(());
    }
    let catalog = refmod_catalog(state).await?;
    let mut ids = Vec::with_capacity(selections.len());
    for selection in &selections {
        validate_refmod_id(&selection.id)
            .map_err(|error| ApiError::bad_request(format!("refModIds: {}", error.message)))?;
        if !catalog
            .iter()
            .any(|entry| entry.get("id").and_then(Value::as_str) == Some(selection.id.as_str()))
        {
            return Err(ApiError::bad_request(format!(
                "RefMod '{}' was not found. Choose a saved RefMod (GET /api/v1/ref-mods) or create \
                 one in Training Studio → RefMod.",
                selection.id
            )));
        }
        ids.push(selection.id.clone());
    }
    let engine = refmod_engine(state);
    let data_dir = state.settings.data_dir.clone();
    tokio::task::spawn_blocking(move || -> Result<(), ApiError> {
        for id in ids {
            load_refmod_artifact(engine.as_ref(), &data_dir, &id).map_err(|error| match error {
                RefModPublishError::Invalid(RefModEngineError::EngineUnavailable(detail)) => {
                    ApiError::service_unavailable("refmod_engine_unavailable", detail)
                }
                RefModPublishError::Io(error) => ApiError::bad_request(format!(
                    "RefMod '{id}' has no readable artifact ({error}). Delete it and create it \
                     again in Training Studio → RefMod."
                )),
                RefModPublishError::Invalid(error) => ApiError::bad_request(format!(
                    "RefMod '{id}' failed validation: {error}. Delete it and create it again."
                )),
                other => ApiError::bad_request(format!("RefMod '{id}': {other}")),
            })?;
        }
        Ok(())
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
}
