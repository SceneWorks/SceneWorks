//! Batch RefMod creation (SW-6061): preview and queue one `ref_mod_batch_create` job that builds one
//! RefMod per selected training dataset, and register each item as the worker records it.
//!
//! Every item is planned exactly as a single creation plans a one-dataset request
//! ([`super::plan_ref_mod`]), under the shared recipe with the item's own name (the dataset's name
//! unless one is given). Preview reports each item's plan or refusal; submission refuses the whole
//! batch while any item is refused, so nothing is queued that a worker would reject. Each item's
//! RefMod id is minted here and rides the payload, so a retry re-publishes the same RefMods.
//!
//! The worker records every item's state in the job's per-item results. A `succeeded` record is
//! registered in the catalog *before* it is stored (the same digest-verified, idempotent upsert a
//! single creation's completion runs), so a finished RefMod is catalogued the moment it is
//! recorded and stays catalogued whatever happens to the rest of the batch.

use super::*;
use sceneworks_core::refmod::{
    settle_batch_item_for_read, validate_refmod_batch_shape, RefModBatchItemStatus,
    REFMOD_BATCH_MAX_ITEMS,
};

/// `POST /api/v1/projects/:project_id/ref-mods/batch/{preview,jobs}` body: the datasets (each with
/// an optional RefMod name), and the mask, load caps, recipe, GPU and library every item shares.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModBatchBody {
    pub items: Vec<RefModBatchItemBody>,
    #[serde(default)]
    pub mask: Option<RefModMaskSpec>,
    #[serde(default)]
    pub load: Option<RefModFolderOptions>,
    /// The shared recipe; its `name` is ignored (each item is named on its own).
    #[serde(default)]
    pub recipe: Option<Value>,
    #[serde(default = "default_requested_gpu")]
    pub requested_gpu: String,
    #[serde(default)]
    pub scope: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModBatchItemBody {
    pub dataset_id: String,
    /// The dataset items to use; every one when omitted.
    #[serde(default)]
    pub item_ids: Option<Vec<String>>,
    /// The RefMod's name; the dataset's name when omitted or blank.
    #[serde(default)]
    pub name: Option<String>,
}

/// One planned item: its dataset, its effective recipe and its plan or refusal.
struct PlannedItem {
    dataset_id: String,
    item_ids: Option<Vec<String>>,
    dataset_name: String,
    recipe: RefModRecipe,
    outcome: Result<RefModPreview, ApiError>,
}

impl PlannedItem {
    fn to_wire(&self) -> Value {
        let mut item = json!({
            "datasetId": self.dataset_id,
            "datasetName": self.dataset_name,
            "name": self.recipe.name,
        });
        match &self.outcome {
            Ok(preview) => {
                item["status"] = json!("planned");
                item["preview"] = json!(preview);
            }
            Err(error) => {
                item["status"] = json!("refused");
                item["error"] = json!(error.detail);
            }
        }
        item
    }
}

/// The shared recipe with the item's name, checked as a creation (`named`) or a preview checks it.
fn item_recipe(shared: &RefModRecipe, name: &str, named: bool) -> Result<RefModRecipe, ApiError> {
    let recipe = RefModRecipe {
        name: name.to_owned(),
        ..shared.clone()
    };
    if named {
        normalize_recipe(&recipe).map_err(refmod_error)
    } else {
        preview_recipe(&recipe).map_err(refmod_error)
    }
}

/// Plan every item of a batch. Shape errors (no datasets, too many, a repeated dataset, a
/// per-source mask, an invalid shared recipe) refuse the request; an item's own problem (an
/// unknown dataset, an unreadable or out-of-bound source, a missing subject mask, a bad name) is
/// that item's refusal.
async fn plan_batch(
    state: &AppState,
    project_id: &str,
    body: &RefModBatchBody,
    named: bool,
) -> Result<Vec<PlannedItem>, ApiError> {
    let dataset_ids: Vec<&str> = body
        .items
        .iter()
        .map(|item| item.dataset_id.as_str())
        .collect();
    validate_refmod_batch_shape(&dataset_ids, body.mask.as_ref()).map_err(refmod_error)?;
    let shared = recipe_from_value(body.recipe.as_ref())
        .and_then(|recipe| {
            preview_recipe(&RefModRecipe {
                name: String::new(),
                ..recipe
            })
        })
        .map_err(refmod_error)?;
    let load = body.load.unwrap_or_default();
    let mut planned = Vec::with_capacity(body.items.len());
    for item in &body.items {
        let dataset = project_call(state.clone(), {
            let project_id = project_id.to_owned();
            let dataset_id = item.dataset_id.clone();
            move |store| store.get_training_dataset(&project_id, &dataset_id)
        })
        .await;
        let dataset_name = match &dataset {
            Ok(dataset) => dataset.name.clone(),
            Err(_) => item.dataset_id.clone(),
        };
        let name = item
            .name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .unwrap_or(&dataset_name)
            .to_owned();
        let mut recipe = RefModRecipe {
            name: name.clone(),
            ..shared.clone()
        };
        let outcome = async {
            dataset.map_err(|_| {
                not_found(format!(
                    "Training dataset {} was not found in this project",
                    item.dataset_id
                ))
            })?;
            recipe = item_recipe(&shared, &name, named)?;
            let spec = RefModSourcesSpec {
                inputs: vec![RefModInput::Dataset {
                    dataset_id: item.dataset_id.clone(),
                    item_ids: item.item_ids.clone(),
                }],
                mask: body.mask.clone(),
                load,
            };
            // A preview without a name plans under a placeholder, as the single preview does.
            let planned_recipe = RefModRecipe {
                name: if recipe.name.is_empty() {
                    "preview".to_owned()
                } else {
                    recipe.name.clone()
                },
                ..recipe.clone()
            };
            plan_ref_mod(state, project_id, &spec, &planned_recipe).await
        }
        .await;
        planned.push(PlannedItem {
            dataset_id: item.dataset_id.clone(),
            item_ids: item.item_ids.clone(),
            dataset_name,
            recipe,
            outcome,
        });
    }
    Ok(planned)
}

/// `POST /api/v1/projects/:project_id/ref-mods/batch/preview`: each dataset's plan (the same
/// preview a single creation shows) or its refusal. Nothing is encoded and no model loads.
pub(crate) async fn preview_ref_mod_batch(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(request): ApiJson<RefModBatchBody>,
) -> Result<Json<Value>, ApiError> {
    let planned = plan_batch(&state, &project_id, &request, false).await?;
    let refused = planned.iter().filter(|item| item.outcome.is_err()).count();
    Ok(Json(json!({
        "items": planned.iter().map(PlannedItem::to_wire).collect::<Vec<_>>(),
        "planned": planned.len() - refused,
        "refused": refused,
        "maxItems": REFMOD_BATCH_MAX_ITEMS,
    })))
}

/// `POST /api/v1/projects/:project_id/ref-mods/batch/jobs`: queue one `ref_mod_batch_create` job.
/// Every item must plan; a refused item refuses the batch (naming each dataset and why), so a
/// worker never receives an item the preview would refuse.
pub(crate) async fn create_ref_mod_batch_job(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(request): ApiJson<RefModBatchBody>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    ensure_refmod_engine_available(&state)?;
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    // SW-6062: the library is checked before any dataset is resolved or probed.
    let library =
        RefModLibrary::for_scope(&state, request.scope.as_deref(), Some(&project_id)).await?;
    let planned = plan_batch(&state, &project_id, &request, true).await?;
    let refusals: Vec<String> = planned
        .iter()
        .filter_map(|item| {
            item.outcome
                .as_ref()
                .err()
                .map(|error| format!("{}: {}", item.dataset_name, error.detail))
        })
        .collect();
    if !refusals.is_empty() {
        return Err(ApiError::bad_request(format!(
            "{} of {} datasets cannot be made into a RefMod — {}",
            refusals.len(),
            planned.len(),
            refusals.join("; ")
        )));
    }
    let encoders = refmod_encoders(&state).await?;
    let shared = recipe_from_value(request.recipe.as_ref())
        .and_then(|recipe| {
            preview_recipe(&RefModRecipe {
                name: String::new(),
                ..recipe
            })
        })
        .map_err(refmod_error)?;
    let items: Vec<Value> = planned
        .iter()
        .map(|item| {
            let preview = item.outcome.as_ref().ok();
            let mut queued = json!({
                "refModId": new_refmod_id(),
                "datasetId": item.dataset_id,
                "datasetName": item.dataset_name,
                "recipe": item.recipe,
                "plan": preview.map(|preview| json!({
                    "estimatedTokens": preview.plan.estimated_tokens,
                    "latentShape": preview.plan.latent_shape,
                    "exact": preview.exact,
                    "sources": preview.plan.sources.len(),
                    "excluded": preview.plan.excluded,
                    "skipped": preview.skipped,
                    "warnings": preview.plan.warnings,
                })),
            });
            if let Some(item_ids) = &item.item_ids {
                queued["itemIds"] = json!(item_ids);
            }
            queued
        })
        .collect();
    let mut payload = JsonObject::new();
    payload.insert("projectId".to_owned(), json!(project_id));
    payload.insert("scope".to_owned(), json!(library.scope.as_str()));
    encoders.write_payload(&mut payload);
    payload.insert("items".to_owned(), Value::Array(items));
    if let Some(mask) = &request.mask {
        payload.insert("mask".to_owned(), json!(mask));
    }
    payload.insert("load".to_owned(), json!(request.load.unwrap_or_default()));
    payload.insert("recipe".to_owned(), json!(shared));
    let job = create_generation_job(
        state,
        JobType::RefModBatchCreate,
        Some(project_id),
        None,
        payload,
        request.requested_gpu,
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// What registering a batch's records did: the refusals to report by RefMod id, and how to undo
/// each registration if the records are then not stored.
#[derive(Debug, Default)]
pub(crate) struct BatchRegistrations {
    pub errors: JsonObject,
    undo: Vec<RegistrationUndo>,
    /// Held from the check that no render uses a file about to be replaced until the swap or the
    /// undo (SW-6062); taken only when a record staged its bytes.
    lock: Option<RefModGuard>,
}

/// One registration and the catalog entry it replaced (`None`: there was none).
#[derive(Debug)]
struct RegistrationUndo {
    library: RefModLibrary,
    ref_mod_id: String,
    previous: Option<Value>,
    /// The digest of staged bytes this registration accepted (SW-6062), committed over the
    /// artifact once the record is stored.
    staged_sha256: Option<String>,
}

/// Result-items hook (`POST /api/v1/jobs/:job_id/result-items`): register every `succeeded` record
/// a batch's owning worker appends, before it is stored. A record whose artifact does not verify
/// is stored `failed` with the reason instead, and the reason is returned by RefMod id so the
/// worker records it too. Records of any other job, or from a worker that does not own the batch
/// (which the store refuses next), register nothing. If the store then refuses the records (the
/// batch ended in between), the caller undoes the registrations with
/// [`undo_batch_registrations`], so a RefMod is catalogued only with a stored record.
pub(crate) async fn register_batch_result_items(
    state: &AppState,
    job_id: &str,
    worker_id: Option<&str>,
    writes: &mut [JobResultItemWrite],
) -> Result<BatchRegistrations, ApiError> {
    let mut registrations = BatchRegistrations::default();
    let job = match store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await
    {
        Ok(job) => job,
        // The store's own append reports a missing job.
        Err(_) => return Ok(registrations),
    };
    let owned = job.worker_id.is_some() && job.worker_id.as_deref() == worker_id;
    if job.job_type != JobType::RefModBatchCreate
        || !owned
        || matches!(
            job.status,
            JobStatus::Completed | JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
        )
    {
        return Ok(registrations);
    }
    let library = job_refmod_library(state, &job).await?;
    let items = job
        .payload
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for write in writes.iter_mut() {
        if write.item.get("status").and_then(Value::as_str)
            != Some(RefModBatchItemStatus::Succeeded.as_str())
        {
            continue;
        }
        let ref_mod_id = write
            .item
            .get("itemId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let queued = items
            .iter()
            .find(|item| item.get("refModId").and_then(Value::as_str) == Some(ref_mod_id.as_str()));
        let staged_sha256 = pending_staged_sha(&library, &ref_mod_id, &write.item).await;
        if staged_sha256.is_some() && registrations.lock.is_none() {
            registrations.lock = Some(REFMOD_LOCK.lock().await);
        }
        let previous = library
            .entries(state)
            .await?
            .iter()
            .find(|entry| entry.get("id").and_then(Value::as_str) == Some(ref_mod_id.as_str()))
            .cloned();
        // SW-6062: a staged re-creation replaces the RefMod's file once its record is stored. A
        // queued or running render that selects this RefMod reads the file it pinned, so the swap
        // would pull that file out from under it: the item fails instead (its staged bytes are
        // discarded) and a later retry re-creates it once the render is over.
        let pinned_by = if staged_sha256.is_some() {
            render_using(state, &ref_mod_id).await?
        } else {
            None
        };
        let registered = match (queued, pinned_by) {
            (None, _) => Err(ApiError::bad_request(format!(
                "{ref_mod_id} is not an item of this batch"
            ))),
            (Some(_), Some(render)) => Err(ApiError::conflict(format!(
                "render job {render} is queued or running with this RefMod's current file, so the \
                 re-created file was not swapped in. Retry the batch once that job finishes, or \
                 cancel it first."
            ))),
            (Some(queued), None) => {
                register_ref_mod_artifact(
                    state,
                    &library,
                    &job,
                    &ref_mod_id,
                    queued.get("recipe"),
                    &write.item,
                )
                .await
            }
        };
        match registered {
            Ok(_) => {
                write.item.insert("registered".to_owned(), json!(true));
                registrations.undo.push(RegistrationUndo {
                    library: library.clone(),
                    ref_mod_id: ref_mod_id.clone(),
                    previous,
                    staged_sha256,
                });
            }
            Err(error) => {
                tracing::error!(
                    event = "refmod_batch_registration_failed",
                    jobId = %job.id,
                    refModId = %ref_mod_id,
                    detail = %error.detail,
                    "failed to register a RefMod of a batch"
                );
                let message = format!(
                    "The RefMod was saved but could not be registered: {}",
                    error.detail
                );
                fail_item(&mut write.item, &message);
                registrations.errors.insert(ref_mod_id, json!(message));
            }
        }
    }
    Ok(registrations)
}

/// The queued or running render that selects RefMod `ref_mod_id`, if any: it reads the file it
/// pinned, so that file must not be replaced under it.
async fn render_using(state: &AppState, ref_mod_id: &str) -> Result<Option<String>, ApiError> {
    Ok(crate::refmods::unfinished_jobs(state)
        .await?
        .into_iter()
        .find(|job| is_active_owner(&job.status) && job_renders_ref_mod(job, ref_mod_id))
        .map(|job| job.id))
}

/// The digest of the bytes `result` reports as staged (SW-6062) and not swapped in yet. `None` when
/// nothing was staged or the published artifact already has that digest (a replayed completion, or
/// a re-creation with identical bytes): the result then describes the artifact itself.
pub(super) async fn pending_staged_sha(
    library: &RefModLibrary,
    ref_mod_id: &str,
    result: &JsonObject,
) -> Option<String> {
    if result.get("staged").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    let sha256 = result.get("artifactSha256")?.as_str()?.to_owned();
    let path = refmod_artifact_path(&library.base_dir, ref_mod_id).ok()?;
    let published =
        tokio::task::spawn_blocking(move || sceneworks_core::hashing::sha256_file(&path).ok())
            .await
            .ok()
            .flatten();
    (published.as_deref() != Some(sha256.as_str())).then_some(sha256)
}

/// Register one RefMod of a completed creation or import whose bytes a retry may have staged over an
/// already-published artifact (SW-6062): refused while a render still uses the current file, then
/// registered, then swapped in. When any step fails the earlier entry and its file stay, and the
/// staged bytes are removed. A result that staged nothing is only registered.
pub(super) async fn register_and_swap<T>(
    state: &AppState,
    library: &RefModLibrary,
    ref_mod_id: &str,
    result: &JsonObject,
    register: impl std::future::Future<Output = Result<T, ApiError>>,
) -> Result<T, ApiError> {
    let Some(sha256) = pending_staged_sha(library, ref_mod_id, result).await else {
        return register.await;
    };
    let _lock = REFMOD_LOCK.lock().await;
    let outcome = async {
        if let Some(render) = render_using(state, ref_mod_id).await? {
            return Err(ApiError::conflict(format!(
                "render job {render} is queued or running with this RefMod's current file, so the \
                 new file was not swapped in. Retry once that job finishes, or cancel it first."
            )));
        }
        let previous = library
            .entries(state)
            .await?
            .iter()
            .find(|entry| entry.get("id").and_then(Value::as_str) == Some(ref_mod_id))
            .cloned();
        let registered = register.await?;
        if let Err(failure) = commit_staged(library, ref_mod_id, &sha256).await {
            restore_registration(
                state,
                RegistrationUndo {
                    library: library.clone(),
                    ref_mod_id: ref_mod_id.to_owned(),
                    previous,
                    staged_sha256: None,
                },
            )
            .await;
            return Err(ApiError::internal(swap_failure_message(&failure)));
        }
        Ok(registered)
    }
    .await;
    if outcome.is_err() {
        let (base_dir, id) = (library.base_dir.clone(), ref_mod_id.to_owned());
        // Best effort: staged bytes left behind are a stale partial the startup sweep reclaims.
        let _ = tokio::task::spawn_blocking(move || {
            sceneworks_core::refmod::discard_staged_refmod_artifact(&base_dir, &id)
        })
        .await;
    }
    outcome
}

/// Swap RefMod `ref_mod_id`'s staged bytes in over its artifact; the error is why it stayed.
async fn commit_staged(
    library: &RefModLibrary,
    ref_mod_id: &str,
    sha256: &str,
) -> Result<(), String> {
    let (base_dir, id, sha256) = (
        library.base_dir.clone(),
        ref_mod_id.to_owned(),
        sha256.to_owned(),
    );
    let committed = tokio::task::spawn_blocking(move || {
        sceneworks_core::refmod::commit_staged_refmod_artifact(&base_dir, &id, &sha256)
    })
    .await;
    let failure = match committed {
        Ok(Ok(())) => return Ok(()),
        Ok(Err(error)) => error.to_string(),
        Err(error) => error.to_string(),
    };
    tracing::error!(
        event = "refmod_staged_commit_failed",
        refModId = %ref_mod_id,
        detail = %failure,
        "a replacement RefMod could not replace its artifact; the earlier entry stays"
    );
    Err(failure)
}

fn swap_failure_message(failure: &str) -> String {
    format!(
        "The new RefMod file could not replace the earlier one, which stays in the library: \
         {failure}"
    )
}

/// Turn a `succeeded` record into a `failed` one with the reason.
fn fail_item(item: &mut JsonObject, message: &str) {
    item.insert(
        "status".to_owned(),
        json!(RefModBatchItemStatus::Failed.as_str()),
    );
    item.insert("registered".to_owned(), json!(false));
    item.insert("error".to_owned(), json!(message));
}

/// Undo `registrations` after their records were refused: each RefMod's catalog entry goes back
/// to what it was before (the earlier entry, or none). Staged bytes were never committed, so the
/// artifact on disk is still the one the restored entry records. Undoing is best effort — a
/// failure is logged, and the startup sweep and the next registration reconcile the catalog.
pub(crate) async fn undo_batch_registrations(state: &AppState, registrations: BatchRegistrations) {
    let BatchRegistrations { undo, lock, .. } = registrations;
    let _lock = lock;
    for undo in undo.into_iter().rev() {
        restore_registration(state, undo).await;
    }
}

/// Put one registration's catalog entry back to what it was before it.
async fn restore_registration(state: &AppState, undo: RegistrationUndo) {
    let RegistrationUndo {
        library,
        ref_mod_id,
        previous,
        ..
    } = undo;
    let id = ref_mod_id.clone();
    let restored = mutate_manifest_entries(
        state,
        &library.manifest_path,
        REFMOD_MANIFEST_FIELD,
        move |entries| {
            let mut entries = entries
                .into_iter()
                .filter(|entry| entry.get("id").and_then(Value::as_str) != Some(id.as_str()))
                .collect::<Vec<_>>();
            entries.extend(previous);
            Ok((entries, ()))
        },
    )
    .await;
    if let Err(error) = restored {
        tracing::error!(
            event = "refmod_batch_registration_undo_failed",
            refModId = %ref_mod_id,
            detail = %error.detail,
            "could not undo a RefMod registration whose record was refused"
        );
    }
}

/// After the records of `registrations` were stored (SW-6062): swap each accepted staged artifact
/// in over the published one. A swap that fails puts the catalog entry back to the one the
/// unchanged artifact on disk still matches, so the catalog digest never names bytes that are not
/// there; its stored record becomes `failed`, and the reason is returned by RefMod id so the worker
/// records it too.
pub(crate) async fn commit_batch_registrations(
    state: &AppState,
    job_id: &str,
    worker_id: Option<&str>,
    registrations: BatchRegistrations,
    writes: Vec<JobResultItemWrite>,
) -> JsonObject {
    let BatchRegistrations { undo, lock, .. } = registrations;
    let _lock = lock;
    let mut errors = JsonObject::new();
    for undo in undo {
        let Some(sha256) = undo.staged_sha256.clone() else {
            continue;
        };
        let Err(failure) = commit_staged(&undo.library, &undo.ref_mod_id, &sha256).await else {
            continue;
        };
        errors.insert(
            undo.ref_mod_id.clone(),
            json!(swap_failure_message(&failure)),
        );
        restore_registration(state, undo).await;
    }
    let failed: Vec<JobResultItemWrite> = writes
        .into_iter()
        .filter_map(|mut write| {
            let id = write.item.get("itemId").and_then(Value::as_str)?;
            let message = errors.get(id)?.as_str()?.to_owned();
            fail_item(&mut write.item, &message);
            Some(write)
        })
        .collect();
    if !failed.is_empty() {
        let (job_id, worker_id) = (job_id.to_owned(), worker_id.map(str::to_owned));
        let stored = store_call(state.clone(), move |store, _timeout| {
            store.append_job_result_items(&job_id, worker_id.as_deref(), &failed)
        })
        .await;
        if let Err(error) = stored {
            tracing::error!(
                event = "refmod_batch_commit_failure_unrecorded",
                detail = %error.detail,
                "could not record that a re-created RefMod did not replace its artifact"
            );
        }
    }
    errors
}

/// Present a page of a batch's records for reading: an item that never settled in a batch that is
/// over reads as canceled or interrupted (see `settle_batch_item_for_read`). Every other job's page
/// is returned as stored.
pub(crate) fn settle_batch_result_items(job: &JobSnapshot, page: &mut JobResultItemsPage) {
    if job.job_type != JobType::RefModBatchCreate {
        return;
    }
    for item in &mut page.items {
        settle_batch_item_for_read(item, &job.status);
    }
}
