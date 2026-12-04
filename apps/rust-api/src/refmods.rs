//! MiniMax-H3 RefMods (SW-F281, SW-6056, SW-6057): the RefMod catalog, the creation preview, the
//! `ref_mod_create` job route, creation presets, the completion registrar and the
//! video-submission check for `refModIds`.
//!
//! RefMods have a catalog of their own — `config_dir/manifests/user.refmods.jsonc`, field
//! `refmods`, written atomically under the shared manifest file lock — and their artifacts live
//! under `<data>/refmods/<id>/<id>.safetensors`. Artifact paths are always recomputed from a
//! validated RefMod id, never read from a job payload or a manifest entry. Creation presets live in
//! `user.refmod_presets.jsonc` (field `presets`) beside three read-only built-ins.
//!
//! Preview and creation share one path ([`plan_ref_mod`]): resolve and confine the ordered inputs
//! and masks, probe each source's header, then plan with the engine — no model, VAE or text
//! encoder is loaded, and an out-of-contract request is refused before anything is queued.
//!
//! Portable files (SW-6058) — import, the metadata inspector, export, rename and relink — live in
//! [`portable`]. Every entry reports its artifact state (`installState`: `installed`, `missing` or
//! `stale`, see `sceneworks_core::refmod::catalog`), and every consumer reads an artifact through
//! the one catalog gate that refuses a missing, stale or invalid file.

mod batch;
mod library;
mod portable;
pub(crate) use batch::{
    commit_batch_registrations, create_ref_mod_batch_job, preview_ref_mod_batch,
    register_batch_result_items, settle_batch_result_items, undo_batch_registrations,
};
pub(crate) use library::{
    find_ref_mod, refmod_libraries, resolve_ref_mod, RefModLibrary, RefModProjectQuery,
};
pub(crate) use portable::{
    export_ref_mod, import_ref_mods, inspect_ref_mod, relink_ref_mod, update_ref_mod,
    MAX_REFMOD_IMPORT_BODY_BYTES,
};

use super::*;
use sceneworks_core::refmod::inference::{RefModFolderOptions, RefModPlan};
use sceneworks_core::refmod::{
    builtin_refmod_presets, find_refmod_entry, load_catalogued_refmod_artifact, new_refmod_id,
    normalize_recipe, plan_refmod, plan_refmod_inputs, preview_recipe, probe_refmod_entries,
    purge_refmod_tombstone, read_refmod_artifact, recipe_from_value, refmod_artifact_file_name,
    refmod_artifact_path, refmod_artifact_relative_path, refmod_artifact_state,
    refmod_component_identity, refmod_concepts, refmod_entry_label, refmod_export_file_stem,
    refmod_latent_sha256, refmod_masks_for_plan, refmod_prompt_hint, resolve_refmod_inputs,
    resolve_refmod_masks, restore_refmod_tombstone, sanitize_refmod_name,
    tombstone_refmod_artifact, validate_refmod_id, RefModCatalogRefusal, RefModEncoder,
    RefModEngine, RefModEntryProbe, RefModInput, RefModMaskSpec, RefModProbeAbort,
    RefModProbeOptions, RefModPublishError, RefModRecipe, RefModResolvedEntry, RefModSourcesSpec,
    RefModVaeIdentity, REFMOD_ENCODER_SOURCES, REFMOD_MANIFEST_FIELD, REFMOD_MAX_DESCRIPTION_CHARS,
    REFMOD_MAX_NAME_CHARS, REFMOD_MODEL_ID,
};

/// The creation request shared by preview and job submission: the ordered inputs, optional
/// masks, the load caps and the recipe (omitted fields take the identity preset).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModCreateBody {
    pub inputs: Vec<RefModInput>,
    #[serde(default)]
    pub mask: Option<RefModMaskSpec>,
    #[serde(default)]
    pub load: Option<RefModFolderOptions>,
    #[serde(default)]
    pub recipe: Option<Value>,
    #[serde(default = "default_requested_gpu")]
    pub requested_gpu: String,
    /// The library the created RefMod is saved to: `global` (default) or `project` (this project).
    #[serde(default)]
    pub scope: Option<String>,
}

impl RefModCreateBody {
    fn spec(&self) -> RefModSourcesSpec {
        RefModSourcesSpec {
            inputs: self.inputs.clone(),
            mask: self.mask.clone(),
            load: self.load.unwrap_or_default(),
        }
    }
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

/// The ffmpeg program video headers are probed with. Tests substitute a stand-in that prints a
/// fixed header; production resolves the bundled/override ffmpeg.
fn refmod_ffmpeg(state: &AppState) -> String {
    #[cfg(test)]
    if let Some(program) = state.test_hooks.refmod_ffmpeg_override.lock().clone() {
        return program;
    }
    let _ = state;
    sceneworks_core::media_process::ffmpeg_program("ffmpeg")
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

/// Normalize one catalog entry of `library` for the wire: its library (`scope`, `projectId`), the
/// artifact state from the recomputed artifact path and the recorded digest (`installState`
/// `installed` / `missing` / `stale`, with the reason in `artifactState.message`), upstream's
/// prompt hint for the entry, and the file name an export downloads as.
fn normalize_refmod_entry(library: &RefModLibrary, mut entry: Value) -> Value {
    library.stamp(&mut entry);
    let state = refmod_artifact_state(&library.base_dir, &entry);
    let text = |key: &str| {
        entry
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    let prompt_hint = refmod_prompt_hint(&text("conceptType"), &text("description"));
    let export_file = format!("{}.safetensors", refmod_export_file_stem(&text("name")));
    if let Some(object) = entry.as_object_mut() {
        object.insert(
            "installState".to_owned(),
            Value::String(state.status.as_str().to_owned()),
        );
        let mut artifact_state = json!({"status": state.status});
        if let Some(message) = state.message {
            artifact_state["message"] = json!(message);
        }
        object.insert("artifactState".to_owned(), artifact_state);
        object.insert("promptHint".to_owned(), Value::String(prompt_hint));
        object.insert("exportFileName".to_owned(), Value::String(export_file));
    }
    entry
}

/// [`normalize_refmod_entry`] off the async executor (it may hash the artifact).
async fn normalized_refmod_entry(library: &RefModLibrary, entry: Value) -> Result<Value, ApiError> {
    let library = library.clone();
    tokio::task::spawn_blocking(move || normalize_refmod_entry(&library, entry))
        .await
        .map_err(|error| ApiError::internal(error.to_string()))
}

/// The RefMods a request sees — `project_id`'s library (when named) and the global one — newest
/// first.
pub(crate) async fn refmod_catalog(
    state: &AppState,
    project_id: Option<&str>,
) -> Result<Vec<Value>, ApiError> {
    let mut stored = Vec::new();
    for library in refmod_libraries(state, project_id).await? {
        let entries = library.entries(state).await?;
        stored.push((library, entries));
    }
    let mut items = tokio::task::spawn_blocking(move || {
        stored
            .into_iter()
            .flat_map(|(library, entries)| {
                entries
                    .into_iter()
                    .map(|entry| normalize_refmod_entry(&library, entry))
                    .collect::<Vec<_>>()
            })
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

/// `GET /api/v1/ref-mods?projectId=`: the global library, plus the project's when named.
pub(crate) async fn list_ref_mods(
    State(state): State<AppState>,
    Query(query): Query<RefModProjectQuery>,
) -> Result<Json<Vec<Value>>, ApiError> {
    Ok(Json(
        refmod_catalog(&state, query.project_id.as_deref()).await?,
    ))
}

/// `GET /api/v1/ref-mods/:ref_mod_id?projectId=`: one entry, normalized alone.
pub(crate) async fn get_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    Query(query): Query<RefModProjectQuery>,
) -> Result<Json<Value>, ApiError> {
    let (library, entry) =
        resolve_ref_mod(&state, &ref_mod_id, query.project_id.as_deref()).await?;
    Ok(Json(normalized_refmod_entry(&library, entry).await?))
}

/// `DELETE /api/v1/ref-mods/:ref_mod_id?projectId=`: remove the catalog entry from its library,
/// then its artifact directory.
pub(crate) async fn delete_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    Query(query): Query<RefModProjectQuery>,
) -> Result<StatusCode, ApiError> {
    let (library, _) = resolve_ref_mod(&state, &ref_mod_id, query.project_id.as_deref()).await?;
    // SW-6062: under the lock a retry checks and enqueues under, so a retry cannot start owning
    // this RefMod between the check below and the delete.
    let _refmod_lock = REFMOD_LOCK.lock().await;
    ensure_ref_mod_not_in_use(&state, &library, &ref_mod_id).await?;
    // Files first, as a reversible step: move the directory to a tombstone, drop the catalog
    // entry, then purge the tombstone. A failure before the entry is gone restores the directory;
    // a failure after it leaves only a tombstone the sweep reclaims. Never an entry without a file.
    let base_dir = library.base_dir.clone();
    let tombstone = blocking({
        let base_dir = base_dir.clone();
        let id = ref_mod_id.clone();
        move || tombstone_refmod_artifact(&base_dir, &id)
    })
    .await?;
    let removed = crate::manifest::remove_catalog_manifest_entry(
        &state,
        &library.manifest_path,
        REFMOD_MANIFEST_FIELD,
        &ref_mod_id,
    )
    .await;
    let restore = |tombstone: Option<PathBuf>| {
        let base_dir = base_dir.clone();
        let id = ref_mod_id.clone();
        async move {
            if let Some(tombstone) = tombstone {
                blocking(move || restore_refmod_tombstone(&base_dir, &id, &tombstone)).await?;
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

/// Whether `job` renders RefMod `ref_mod_id` (a `refModIds` selection; the worker reads its pinned
/// file when the job runs).
fn job_renders_ref_mod(job: &JobSnapshot, ref_mod_id: &str) -> bool {
    job.payload
        .get("refModIds")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|entry| entry.get("id").and_then(Value::as_str) == Some(ref_mod_id))
}

/// Every queued or running job, without the queue UI's row cap: an ownership check must see
/// them all.
pub(crate) async fn unfinished_jobs(state: &AppState) -> Result<Vec<JobSnapshot>, ApiError> {
    store_call(state.clone(), |store, _timeout| {
        store.list_unfinished_jobs()
    })
    .await
}

/// Refuse to delete a RefMod a queued or running job still needs (SW-6062), `409` naming the job:
/// a render that selects it (the worker reads the file the job pinned), or a creation, batch or
/// import job that owns its id in this library (it may still publish or register it — a batch
/// between registration and the staged swap included).
async fn ensure_ref_mod_not_in_use(
    state: &AppState,
    library: &RefModLibrary,
    ref_mod_id: &str,
) -> Result<(), ApiError> {
    let jobs = unfinished_jobs(state).await?;
    let key = (library.scope, library.project_id.as_deref());
    let blocking = jobs.iter().find(|job| {
        is_active_owner(&job.status)
            && (job_renders_ref_mod(job, ref_mod_id)
                || (job_library_key(job) == key
                    && job_ref_mod_ids(job).iter().any(|id| id == ref_mod_id)))
    });
    match blocking {
        Some(job) => Err(ApiError::conflict(format!(
            "RefMod {ref_mod_id} is used by job {}, which is still queued or running; wait for it \
             to finish or cancel it, then delete the RefMod.",
            job.id
        ))),
        None => Ok(()),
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

/// The library a creation or import job publishes into, as `(scope, project)`.
fn job_library_key(job: &JobSnapshot) -> (sceneworks_core::refmod::RefModScope, Option<&str>) {
    let scope = sceneworks_core::refmod::RefModScope::parse(
        job.payload.get("scope").and_then(Value::as_str),
    )
    .unwrap_or_default();
    let project = match scope {
        sceneworks_core::refmod::RefModScope::Global => None,
        sceneworks_core::refmod::RefModScope::Project => job.project_id.as_deref(),
    };
    (scope, project)
}

/// Every RefMod id a creation, batch or import job publishes under (none for any other job).
fn job_ref_mod_ids(job: &JobSnapshot) -> Vec<String> {
    match job.job_type {
        JobType::RefModCreate => job
            .payload
            .get("refModId")
            .and_then(Value::as_str)
            .map(|id| vec![id.to_owned()])
            .unwrap_or_default(),
        // SW-6061: a batch owns every item's RefMod id until it is over.
        JobType::RefModImport | JobType::RefModBatchCreate => job
            .payload
            .get("items")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|item| item.get("refModId").and_then(Value::as_str))
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

/// The RefMod ids the jobs `owning` selects own in `library`.
fn job_owned_ref_mod_ids(
    jobs: &[JobSnapshot],
    library: &RefModLibrary,
    owning: impl Fn(&JobStatus) -> bool,
) -> std::collections::HashSet<String> {
    jobs.iter()
        .filter(|job| owning(&job.status))
        .filter(|job| job_library_key(job) == (library.scope, library.project_id.as_deref()))
        .flat_map(job_ref_mod_ids)
        .collect()
}

/// A live (queued, running or completed) job's RefMods: its artifacts may exist before the
/// registrar catalogs them.
fn is_live_owner(status: &JobStatus) -> bool {
    !matches!(
        status,
        JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
    )
}

/// A job still queued or running: it may yet publish or register any of its RefMods.
fn is_active_owner(status: &JobStatus) -> bool {
    !matches!(
        status,
        JobStatus::Completed | JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
    )
}

/// Serializes the uses and the changes of RefMod files in this API process (SW-6062). Each holder
/// keeps it from its check to its change:
///
/// * a render submission, retry or duplicate, from verifying and pinning its RefMods' files to its
///   job being queued;
/// * a delete, a relink or a staged replacement, from finding no queued or running render of the
///   RefMod to the file being changed;
/// * a creation retry, from its active-owner check to its job being queued (two concurrent retries
///   can never both pass the check).
///
/// So a render is never queued on a file that is being replaced or deleted. Not reentrant: take it
/// once per request, never in a function a holder calls.
pub(crate) static REFMOD_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub(crate) type RefModGuard = tokio::sync::MutexGuard<'static, ()>;

/// Whether a job payload (or a replay's payload changes) selects any RefMod.
fn selects_ref_mods(payload: &JsonObject) -> bool {
    payload
        .get("refModIds")
        .and_then(Value::as_array)
        .is_some_and(|entries| !entries.is_empty())
}

/// Hold [`REFMOD_LOCK`] from pinning a render's RefMods until its job is queued; `None` for a render
/// that selects none.
pub(crate) async fn lock_ref_mods_for_render(payload: &JsonObject) -> Option<RefModGuard> {
    if selects_ref_mods(payload) {
        Some(REFMOD_LOCK.lock().await)
    } else {
        None
    }
}

/// Hold [`REFMOD_LOCK`] while `job_id` is retried or duplicated with `changes`, when the replay
/// renders RefMods or publishes under payload-minted RefMod ids (a `ref_mod_create`,
/// `ref_mod_batch_create` or `ref_mod_import` job); `None` for any other job, which needs no lock.
pub(crate) async fn lock_ref_mod_replay(
    state: &AppState,
    job_id: &str,
    changes: &JsonObject,
) -> Result<Option<RefModGuard>, ApiError> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await;
    let Ok(job) = job else {
        // The replay itself reports a missing job.
        return Ok(None);
    };
    let needed = matches!(
        job.job_type,
        JobType::RefModCreate | JobType::RefModBatchCreate | JobType::RefModImport
    ) || selects_ref_mods(&job.payload)
        || selects_ref_mods(changes);
    Ok(if needed {
        Some(REFMOD_LOCK.lock().await)
    } else {
        None
    })
}

/// Refuse to retry a RefMod creation while any queued or running job — the original itself, an
/// earlier retry, or another job — still owns one of its RefMod ids in its library: the retry
/// replays the same ids, so two workers would publish and register the same RefMod at once.
/// Called under [`lock_ref_mod_replay`].
pub(crate) async fn ensure_no_active_ref_mod_owner(
    state: &AppState,
    job: &JobSnapshot,
) -> Result<(), ApiError> {
    let ids: std::collections::HashSet<String> = job_ref_mod_ids(job).into_iter().collect();
    if ids.is_empty() {
        return Ok(());
    }
    let jobs = unfinished_jobs(state).await?;
    let library = job_library_key(job);
    let owner = jobs.iter().find(|other| {
        is_active_owner(&other.status)
            && job_library_key(other) == library
            && job_ref_mod_ids(other).iter().any(|id| ids.contains(id))
    });
    match owner {
        Some(owner) => Err(ApiError::conflict(format!(
            "Job {} is still queued or running and creates the same RefMod(s); wait for it to \
             finish or cancel it before retrying. Duplicate the job to create separate copies.",
            owner.id
        ))),
        None => Ok(()),
    }
}

/// Reclaim, in the global library and every project's: stale `.refmod-*.partial` temporaries,
/// delete tombstones, and published directories that no catalog entry and no live creation or
/// import job owns; plus abandoned download-import work directories. Run once at startup; a
/// failure is logged and never fatal.
pub(crate) async fn sweep_refmod_artifacts_once(
    state: &AppState,
    min_age: std::time::Duration,
) -> Result<sceneworks_core::refmod::RefModSweepReport, ApiError> {
    let jobs = store_call(state.clone(), |store, _timeout| {
        store.list_jobs(None, None, sceneworks_core::jobs_store::MAX_LISTED_JOBS)
    })
    .await?;
    let projects = project_call(state.clone(), |store| store.list_projects()).await?;
    let mut libraries = vec![RefModLibrary::global(state)];
    for project in projects {
        libraries.push(RefModLibrary::project(state, &project.id).await?);
    }
    let mut report = sceneworks_core::refmod::RefModSweepReport::default();
    for library in libraries {
        // Id → the digest the catalog records (empty when none), so the sweep can finish a staged
        // swap a crash interrupted (SW-6062).
        let catalog = library
            .entries(state)
            .await?
            .iter()
            .filter_map(|entry| {
                let id = entry.get("id").and_then(Value::as_str)?.to_owned();
                let sha = entry
                    .get("artifactSha256")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                Some((id, sha))
            })
            .collect::<std::collections::HashMap<_, _>>();
        let owned_ids = job_owned_ref_mod_ids(&jobs, &library, is_live_owner);
        let base_dir = library.base_dir.clone();
        let swept = blocking(move || {
            sceneworks_core::refmod::sweep_refmod_artifacts(
                &base_dir, &catalog, &owned_ids, min_age,
            )
        })
        .await?;
        report.partial_files += swept.partial_files;
        report.tombstones += swept.tombstones;
        report.orphan_dirs += swept.orphan_dirs;
        report.rolled_forward += swept.rolled_forward;
    }
    let live_imports = live_import_job_ids(&jobs);
    let downloads = state
        .settings
        .data_dir
        .join(sceneworks_core::refmod::REFMOD_DOWNLOAD_CACHE_DIR);
    blocking(move || {
        sceneworks_core::refmod::sweep_refmod_download_dirs(&downloads, &live_imports, min_age)
            .map_err(RefModPublishError::Io)
    })
    .await?;
    Ok(report)
}

/// The `ref_mod_import` jobs whose download work directories the sweep keeps (SW-6062): only
/// those that can still run — the same [`is_active_owner`] predicate the retry check uses, so an
/// interrupted import's directory is reclaimed exactly like a failed or canceled one's (its retry
/// is a new job with a directory of its own).
pub(crate) fn live_import_job_ids(jobs: &[JobSnapshot]) -> std::collections::HashSet<String> {
    jobs.iter()
        .filter(|job| matches!(job.job_type, JobType::RefModImport))
        .filter(|job| is_active_owner(&job.status))
        .map(|job| job.id.clone())
        .collect()
}

/// What a creation request will do, resolved and planned without a model: the engine plan, every
/// resolved entry with its probe or its exclusion reason, folder skips and the masks.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RefModPreview {
    pub plan: RefModPlan,
    pub sources: Vec<Value>,
    pub skipped: Vec<sceneworks_core::refmod::RefModSkippedEntry>,
    pub masks: Vec<sceneworks_core::refmod::RefModResolvedMask>,
    /// Sources a `datasetSubjectMasks` request extracts unmasked, with the reason.
    pub mask_warnings: Vec<String>,
    /// Whether any video's frame count is the container's duration × rate estimate.
    pub frames_estimated: bool,
    /// Whether the planned latent and token count are exact (no budget fit pending latents and no
    /// estimated frame count).
    pub exact: bool,
}

/// Resolve → probe → plan: the one path preview and creation share. Nothing is decoded and no
/// weight is read; every refusal names the input.
pub(crate) async fn plan_ref_mod(
    state: &AppState,
    project_id: &str,
    spec: &RefModSourcesSpec,
    recipe: &RefModRecipe,
) -> Result<RefModPreview, ApiError> {
    spec.validate().map_err(refmod_error)?;
    let (resolution, masks) = project_call(state.clone(), {
        let project_id = project_id.to_owned();
        let spec = spec.clone();
        move |store| {
            let bad = |error: sceneworks_core::refmod::RefModError| {
                ProjectStoreError::BadRequest(error.message)
            };
            let resolution = resolve_refmod_inputs(&store, &project_id, &spec).map_err(bad)?;
            let masks = match &spec.mask {
                Some(mask) => resolve_refmod_masks(&store, &project_id, mask).map_err(bad)?,
                None => Vec::new(),
            };
            Ok((resolution, masks))
        }
    })
    .await?;
    let probes = probe_refmod_entries(
        &resolution,
        &spec.load,
        &RefModProbeOptions::preview(refmod_ffmpeg(state)),
    )
    .await
    .map_err(|abort| match abort {
        RefModProbeAbort::Refused(error) => refmod_error(error),
        RefModProbeAbort::Canceled => ApiError::internal("the RefMod preview was canceled"),
    })?;
    let (masks, mask_layout) =
        refmod_masks_for_plan(spec.mask.as_ref(), masks, &resolution, &probes)
            .map_err(refmod_error)?;
    let inputs = plan_refmod_inputs(&resolution, &probes);
    let plan = plan_refmod(&inputs, mask_layout, recipe).map_err(refmod_error)?;
    let mask_warnings = masks
        .iter()
        .filter_map(sceneworks_core::refmod::RefModResolvedMask::warning)
        .collect();
    let frames_estimated = probes
        .iter()
        .filter_map(RefModEntryProbe::probe)
        .any(|probe| probe.frames_estimated);
    let sources = resolution
        .entries
        .iter()
        .zip(&probes)
        .map(|(entry, probe)| {
            let mut source = json!({
                "inputIndex": entry.input_index(),
                "label": entry.label(),
                "origin": entry.origin(),
            });
            if let RefModResolvedEntry::Source(resolved) = entry {
                source["format"] = json!(resolved.format);
            }
            match probe {
                RefModEntryProbe::Probed(probe) => {
                    source["status"] = json!("planned");
                    source["original"] = json!(probe.original);
                    source["framesEstimated"] = json!(probe.frames_estimated);
                    source["decoded"] = json!({
                        "width": probe.decode_width,
                        "height": probe.decode_height,
                        "frames": probe.frame_indices.len(),
                    });
                }
                RefModEntryProbe::Unreadable(reason) => {
                    source["status"] = json!("excluded");
                    source["reason"] = json!(reason);
                }
            }
            source
        })
        .collect();
    Ok(RefModPreview {
        exact: plan.exact && !frames_estimated,
        plan,
        sources,
        skipped: resolution.skipped,
        masks,
        mask_warnings,
        frames_estimated,
    })
}

/// `POST /api/v1/projects/:project_id/ref-mods/preview`: resolved inputs, exclusions with reasons,
/// every crop/frame decision and the estimated latent shape and tokens. Nothing is encoded, and the
/// RefMod need not be named yet.
pub(crate) async fn preview_ref_mod(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(request): ApiJson<RefModCreateBody>,
) -> Result<Json<RefModPreview>, ApiError> {
    let recipe = recipe_from_value(request.recipe.as_ref())
        .and_then(|recipe| preview_recipe(&recipe))
        .map_err(refmod_error)?;
    // The plan needs a name; an unnamed preview plans under a placeholder.
    let planned = RefModRecipe {
        name: if recipe.name.is_empty() {
            "preview".to_owned()
        } else {
            recipe.name.clone()
        },
        ..recipe
    };
    Ok(Json(
        plan_ref_mod(&state, &project_id, &request.spec(), &planned).await?,
    ))
}

/// One catalog model that can supply the H3 VAE encoder, and whether this host has it (SW-7370).
pub(crate) struct RefModEncoderOption {
    encoder: RefModEncoder,
    name: String,
    size_bytes: Option<u64>,
    installed: bool,
    /// The model's license must still be accepted before a job may use it.
    license_required: bool,
}

/// Where a creation loads the H3 VAE encoder from: the VAE identity every RefMod records and the
/// models that supply the encoder, in order of preference.
pub(crate) struct RefModEncoders {
    vae: RefModVaeIdentity,
    options: Vec<RefModEncoderOption>,
}

impl RefModEncoders {
    /// The model a creation loads its encoder from: the H3 video VAE when it is installed, else
    /// MiniMax-H3-Image's VAE when that is, else the H3 video VAE, which the job downloads.
    fn chosen(&self) -> &RefModEncoderOption {
        self.options
            .iter()
            .find(|option| option.installed)
            .unwrap_or(&self.options[0])
    }

    /// The job's model carrier, the VAE identity it records and, when the files it loads are not
    /// that VAE's own, the `encoder` it loads instead.
    pub(crate) fn write_payload(&self, payload: &mut JsonObject) {
        let encoder = &self.chosen().encoder;
        payload.insert("model".to_owned(), json!(encoder.model));
        payload.insert("vae".to_owned(), json!(self.vae));
        if encoder.model != REFMOD_MODEL_ID {
            payload.insert("encoder".to_owned(), json!(encoder));
        }
    }

    fn to_wire(&self) -> Value {
        let chosen = self.chosen();
        json!({
            "model": chosen.encoder.model,
            "installed": chosen.installed,
            "options": self
                .options
                .iter()
                .map(|option| json!({
                    "model": option.encoder.model,
                    "name": option.name,
                    "sizeBytes": option.size_bytes,
                    "installed": option.installed,
                    "licenseRequired": option.license_required,
                }))
                .collect::<Vec<_>>(),
        })
    }
}

/// Read the encoder sources from the model catalog and look for each one's pinned files on this
/// host. Creation needs the H3 video VAE's catalog row even when another model supplies the encoder:
/// it is the VAE a RefMod records.
pub(crate) async fn refmod_encoders(state: &AppState) -> Result<RefModEncoders, ApiError> {
    let mut rows = Vec::new();
    for source in &REFMOD_ENCODER_SOURCES {
        let mut entry = crate::models::resolve_model_manifest_entry(state, source.model_id).await?;
        sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
            &mut entry,
            std::env::consts::OS,
        );
        let Some(identity) = refmod_component_identity(&entry, source.component_id) else {
            if source.model_id == REFMOD_MODEL_ID {
                return Err(ApiError::service_unavailable(
                    "refmod_vae_unavailable",
                    format!(
                        "The MiniMax-H3 video VAE is not declared in the model catalog \
                         ({REFMOD_MODEL_ID}); RefMods cannot be created on this install"
                    ),
                ));
            }
            continue;
        };
        let row = entry["downloads"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|row| row["componentId"] == source.component_id)
            .cloned()
            .unwrap_or_default();
        let name = entry["name"].as_str().unwrap_or(source.model_id).to_owned();
        // The gate every job of this model passes at admission.
        let license_required = match entry.as_object() {
            Some(model) => match crate::models::ensure_run_license_acknowledged(state, model).await
            {
                Ok(()) => false,
                Err(error)
                    if error.code == Some(crate::models::LICENSE_ACKNOWLEDGMENT_REQUIRED_CODE) =>
                {
                    true
                }
                Err(error) => return Err(error),
            },
            None => false,
        };
        rows.push((source.model_id, name, identity, row, license_required));
    }
    let vae = rows[0].2.clone();
    let data_dir = state.settings.data_dir.clone();
    let options = tokio::task::spawn_blocking(move || {
        rows.into_iter()
            .map(
                |(model, name, identity, row, license_required)| RefModEncoderOption {
                    installed: crate::models::pinned_component_folders_complete(&data_dir, &row),
                    license_required,
                    size_bytes: row["estimatedSizeBytes"].as_u64(),
                    name,
                    encoder: RefModEncoder {
                        model: model.to_owned(),
                        repo: identity.repo,
                        revision: identity.revision,
                    },
                },
            )
            .collect()
    })
    .await
    .map_err(|error| ApiError::internal(format!("RefMod encoder lookup failed: {error}")))?;
    Ok(RefModEncoders { vae, options })
}

/// `POST /api/v1/projects/:project_id/ref-mods/jobs`: queue a `ref_mod_create` job. The request is
/// resolved and planned exactly as the preview plans it before anything is queued. The RefMod id is
/// minted here, so a retry of the job re-publishes the same RefMod rather than a second one.
pub(crate) async fn create_ref_mod_job(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(request): ApiJson<RefModCreateBody>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let recipe = recipe_from_value(request.recipe.as_ref())
        .and_then(|recipe| normalize_recipe(&recipe))
        .map_err(refmod_error)?;
    ensure_refmod_engine_available(&state)?;
    // SW-6062: the library is checked before any source is resolved or probed.
    let library =
        RefModLibrary::for_scope(&state, request.scope.as_deref(), Some(&project_id)).await?;
    let spec = request.spec();
    let preview = plan_ref_mod(&state, &project_id, &spec, &recipe).await?;
    let encoders = refmod_encoders(&state).await?;
    let ref_mod_id = new_refmod_id();
    let mut payload = JsonObject::new();
    payload.insert("projectId".to_owned(), json!(project_id));
    payload.insert("refModId".to_owned(), json!(ref_mod_id));
    payload.insert("scope".to_owned(), json!(library.scope.as_str()));
    encoders.write_payload(&mut payload);
    payload.insert("inputs".to_owned(), json!(spec.inputs));
    if let Some(mask) = &spec.mask {
        payload.insert("mask".to_owned(), json!(mask));
    }
    payload.insert("load".to_owned(), json!(spec.load));
    payload.insert("recipe".to_owned(), json!(recipe));
    payload.insert(
        "plan".to_owned(),
        json!({
            "estimatedTokens": preview.plan.estimated_tokens,
            "latentShape": preview.plan.latent_shape,
            "exact": preview.exact,
            "sources": preview.plan.sources.len(),
            "excluded": preview.plan.excluded,
            "skipped": preview.skipped,
            "tags": preview.plan.tags,
            "warnings": preview.plan.warnings,
        }),
    );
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

// ---- creation options and presets (SW-6057) -----------------------------------------------------

/// The creation-preset catalog (`<config>/manifests/user.refmod_presets.jsonc`).
pub(crate) const REFMOD_PRESETS_MANIFEST_FILE: &str = "user.refmod_presets.jsonc";
const REFMOD_PRESETS_FIELD: &str = "presets";
const REFMOD_PRESET_ID_PREFIX: &str = "refmodpreset_";
const MAX_REFMOD_PRESETS: usize = 256;

fn refmod_presets_path(state: &AppState) -> PathBuf {
    state
        .settings
        .config_dir
        .join("manifests")
        .join(REFMOD_PRESETS_MANIFEST_FILE)
}

/// `GET /api/v1/ref-mod-options`: what the creation form offers, read from the engine — the concept
/// categories with upstream's descriptions, the built-in presets, the defaults and every bound —
/// plus which installed model supplies the VAE encoder a creation loads (`encoder`, null when the
/// catalog declares none).
pub(crate) async fn ref_mod_options(State(state): State<AppState>) -> Json<Value> {
    use sceneworks_core::refmod::inference as engine;
    let range =
        |range: std::ops::RangeInclusive<u32>| json!({"min": range.start(), "max": range.end()});
    let encoder = refmod_encoders(&state)
        .await
        .ok()
        .map(|encoders| encoders.to_wire());
    Json(json!({
        "encoder": encoder,
        "concepts": refmod_concepts(),
        "presets": builtin_refmod_presets(),
        "defaults": {
            "recipe": RefModRecipe::identity(""),
            "load": RefModFolderOptions::default(),
        },
        "bounds": {
            "shortEdge": {"min": engine::REFMOD_SHORT_EDGE_RANGE.start(), "max": engine::REFMOD_SHORT_EDGE_RANGE.end(), "step": engine::REFMOD_SHORT_EDGE_STEP},
            "canvas": {"min": engine::REFMOD_CANVAS_RANGE.start(), "max": engine::REFMOD_CANVAS_RANGE.end(), "step": 32},
            "pool": {"min": engine::REFMOD_POOL_RANGE.start(), "max": engine::REFMOD_POOL_RANGE.end(), "step": 2},
            "latentFrames": range(engine::REFMOD_LATENT_FRAMES_RANGE),
            "refineSteps": {"min": 0, "max": engine::REFMOD_MAX_REFINE_STEPS},
            "refineLr": {"min": 0.0, "max": engine::REFMOD_MAX_REFINE_LR, "exclusiveMin": true},
            "multiplier": range(engine::REFMOD_MULTIPLIER_RANGE),
            "maxTokens": {"min": 0, "max": engine::REFMOD_MAX_TOKENS},
            "dedupThreshold": {"min": 0.0, "max": 1.0},
            "backgroundRetention": {"min": 0.0, "max": 1.0},
            "tags": {"max": engine::REFMOD_MAX_USER_TAGS, "maxChars": engine::REFMOD_MAX_TAG_CHARS},
            "name": {"maxChars": REFMOD_MAX_NAME_CHARS},
            "description": {"maxChars": REFMOD_MAX_DESCRIPTION_CHARS},
            "inputs": {"max": engine::REFMOD_MAX_SOURCES},
            "load": {
                "maxItems": {"min": 1, "max": engine::REFMOD_MAX_SOURCES},
                "maxFrames": {"min": 2, "max": engine::REFMOD_MAX_VIDEO_FRAMES},
                "maxEdge": {"min": 256, "max": 4096, "step": 64},
            },
        },
    }))
}

/// One saved creation preset as authored: a name, the full recipe and the load caps.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModPresetBody {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub recipe: Option<Value>,
    #[serde(default)]
    pub load: Option<RefModFolderOptions>,
}

fn preset_name(name: &str) -> Result<String, ApiError> {
    let name = name.trim();
    if name.is_empty() {
        return Err(ApiError::bad_request("A RefMod preset needs a name"));
    }
    if name.chars().count() > REFMOD_MAX_NAME_CHARS {
        return Err(ApiError::bad_request(format!(
            "A RefMod preset name must be at most {REFMOD_MAX_NAME_CHARS} characters"
        )));
    }
    Ok(name.to_owned())
}

fn preset_recipe(value: Option<&Value>) -> Result<RefModRecipe, ApiError> {
    recipe_from_value(value)
        .and_then(|recipe| preview_recipe(&recipe))
        .map_err(refmod_error)
}

fn preset_load(load: Option<RefModFolderOptions>) -> Result<RefModFolderOptions, ApiError> {
    let load = load.unwrap_or_default();
    load.validate()
        .map_err(|error| ApiError::bad_request(format!("load: {error}")))?;
    Ok(load)
}

fn is_builtin_preset(id: &str) -> bool {
    builtin_refmod_presets()
        .iter()
        .any(|preset| preset.id == id)
}

fn validate_preset_id(id: &str) -> Result<(), ApiError> {
    if is_builtin_preset(id) {
        return Err(ApiError {
            status: StatusCode::FORBIDDEN,
            detail: format!("'{id}' is a built-in RefMod preset and cannot be changed"),
            code: None,
            context: None,
        });
    }
    let valid = id.len() <= 96
        && id.len() > REFMOD_PRESET_ID_PREFIX.len()
        && id.starts_with(REFMOD_PRESET_ID_PREFIX)
        && id
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
    if valid {
        Ok(())
    } else {
        Err(ApiError::bad_request(format!(
            "'{id}' is not a RefMod preset id"
        )))
    }
}

/// `GET /api/v1/ref-mod-presets`: the built-in presets (read-only) then the saved ones, newest
/// first.
pub(crate) async fn list_ref_mod_presets(
    State(state): State<AppState>,
) -> Result<Json<Vec<Value>>, ApiError> {
    Ok(Json(ref_mod_preset_catalog(&state).await?))
}

/// `GET /api/v1/ref-mod-presets/:preset_id`: one built-in or saved preset.
pub(crate) async fn get_ref_mod_preset(
    State(state): State<AppState>,
    Path(preset_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    ref_mod_preset_catalog(&state)
        .await?
        .into_iter()
        .find(|preset| preset.get("id").and_then(Value::as_str) == Some(preset_id.as_str()))
        .map(Json)
        .ok_or_else(|| not_found(format!("RefMod preset not found: {preset_id}")))
}

async fn ref_mod_preset_catalog(state: &AppState) -> Result<Vec<Value>, ApiError> {
    let mut saved =
        load_manifest_entries(state, &refmod_presets_path(state), REFMOD_PRESETS_FIELD).await?;
    saved.sort_by(|left, right| {
        let created = |item: &Value| {
            item.get("createdAt")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        created(right).cmp(&created(left))
    });
    let mut presets: Vec<Value> = builtin_refmod_presets()
        .into_iter()
        .map(|preset| {
            json!({
                "id": preset.id,
                "name": preset.name,
                "description": preset.description,
                "builtin": true,
                "recipe": preset.recipe,
                "load": RefModFolderOptions::default(),
            })
        })
        .collect();
    presets.extend(saved.into_iter().map(|mut preset| {
        if let Some(object) = preset.as_object_mut() {
            object.insert("builtin".to_owned(), Value::Bool(false));
        }
        preset
    }));
    Ok(presets)
}

/// `POST /api/v1/ref-mod-presets`: save a creation preset (every recipe field and the load caps).
pub(crate) async fn create_ref_mod_preset(
    State(state): State<AppState>,
    ApiJson(body): ApiJson<RefModPresetBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let name = preset_name(body.name.as_deref().unwrap_or_default())?;
    let recipe = preset_recipe(body.recipe.as_ref())?;
    let load = preset_load(body.load)?;
    let now = now_rfc3339();
    let entry = json!({
        "id": format!("{REFMOD_PRESET_ID_PREFIX}{}", uuid::Uuid::new_v4().simple()),
        "name": name,
        "recipe": recipe,
        "load": load,
        "createdAt": now,
        "updatedAt": now,
    });
    let saved = entry.clone();
    mutate_manifest_entries(
        &state,
        &refmod_presets_path(&state),
        REFMOD_PRESETS_FIELD,
        move |mut entries| {
            if entries.len() >= MAX_REFMOD_PRESETS {
                return Err(ApiError::bad_request(format!(
                    "At most {MAX_REFMOD_PRESETS} RefMod presets can be saved; delete one first"
                )));
            }
            entries.push(entry);
            Ok((entries, ()))
        },
    )
    .await?;
    let mut saved = saved;
    saved["builtin"] = Value::Bool(false);
    Ok((StatusCode::CREATED, Json(saved)))
}

/// `PATCH /api/v1/ref-mod-presets/:preset_id`: rename a saved preset and/or replace its recipe or
/// load caps. Built-in presets are read-only.
pub(crate) async fn update_ref_mod_preset(
    State(state): State<AppState>,
    Path(preset_id): Path<String>,
    ApiJson(body): ApiJson<RefModPresetBody>,
) -> Result<Json<Value>, ApiError> {
    validate_preset_id(&preset_id)?;
    let name = body.name.as_deref().map(preset_name).transpose()?;
    let recipe = body
        .recipe
        .as_ref()
        .map(|recipe| preset_recipe(Some(recipe)))
        .transpose()?;
    let load = body.load.map(|load| preset_load(Some(load))).transpose()?;
    let now = now_rfc3339();
    let id = preset_id.clone();
    let updated = mutate_manifest_entries(
        &state,
        &refmod_presets_path(&state),
        REFMOD_PRESETS_FIELD,
        move |mut entries| {
            let entry = entries
                .iter_mut()
                .find(|entry| entry.get("id").and_then(Value::as_str) == Some(id.as_str()))
                .ok_or_else(|| not_found(format!("RefMod preset not found: {id}")))?;
            if let Some(object) = entry.as_object_mut() {
                if let Some(name) = name {
                    object.insert("name".to_owned(), json!(name));
                }
                if let Some(recipe) = recipe {
                    object.insert("recipe".to_owned(), json!(recipe));
                }
                if let Some(load) = load {
                    object.insert("load".to_owned(), json!(load));
                }
                object.insert("updatedAt".to_owned(), json!(now));
            }
            let updated = entry.clone();
            Ok((entries, updated))
        },
    )
    .await?;
    let mut updated = updated;
    updated["builtin"] = Value::Bool(false);
    Ok(Json(updated))
}

/// `DELETE /api/v1/ref-mod-presets/:preset_id`.
pub(crate) async fn delete_ref_mod_preset(
    State(state): State<AppState>,
    Path(preset_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    validate_preset_id(&preset_id)?;
    let removed = crate::manifest::remove_catalog_manifest_entry(
        &state,
        &refmod_presets_path(&state),
        REFMOD_PRESETS_FIELD,
        &preset_id,
    )
    .await?;
    match removed {
        Some(_) => Ok(StatusCode::NO_CONTENT),
        None => Err(not_found(format!("RefMod preset not found: {preset_id}"))),
    }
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
    let mut changes = JsonObject::new();
    match job.job_type {
        JobType::RefModCreate => {
            changes.insert("refModId".to_owned(), json!(new_refmod_id()));
        }
        // A duplicated download import imports the same files again under fresh ids, and a
        // duplicated batch creates every dataset's RefMod again under fresh ids (SW-6061).
        JobType::RefModImport | JobType::RefModBatchCreate => {
            let items = job
                .payload
                .get("items")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|mut item| {
                    item["refModId"] = json!(new_refmod_id());
                    item
                })
                .collect::<Vec<_>>();
            changes.insert("items".to_owned(), Value::Array(items));
        }
        _ => return Ok(None),
    }
    Ok(Some(changes))
}

/// The licence gate a `ref_mod_import` replay passes again: every repo or URL item, with the
/// acknowledgment the import route recorded on the payload.
pub(crate) async fn ensure_ref_mod_import_licenses(
    state: &AppState,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    let acknowledged = payload
        .get(crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY)
        .and_then(Value::as_bool)
        .unwrap_or(false);
    for item in payload
        .get("items")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        crate::models::ensure_license_acknowledged_for_source(
            state,
            &[item.get("repo").and_then(Value::as_str)],
            item.get("sourceUrl").and_then(Value::as_str),
            acknowledged,
        )
        .await?;
    }
    Ok(())
}

/// The library a creation or import job publishes to: its payload `scope` and its project.
pub(crate) async fn job_refmod_library(
    state: &AppState,
    job: &JobSnapshot,
) -> Result<RefModLibrary, ApiError> {
    RefModLibrary::for_scope(
        state,
        job.payload.get("scope").and_then(Value::as_str),
        job.project_id.as_deref(),
    )
    .await
}

/// Completion hook (`apply_progress_side_effects`): register a completed `ref_mod_create` job's
/// artifact in the RefMod catalog. Self-gates on the job type, so it never fires for any other job.
pub(crate) async fn register_completed_ref_mod(
    state: &AppState,
    job: &JobSnapshot,
) -> Option<JsonObject> {
    if matches!(job.job_type, JobType::RefModImport) {
        return Some(portable::register_imported_ref_mods(state, job).await);
    }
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
    let library = job_refmod_library(state, job).await?;
    batch::register_and_swap(
        state,
        &library,
        &ref_mod_id,
        &job.result,
        register_ref_mod_artifact(
            state,
            &library,
            job,
            &ref_mod_id,
            payload.get("recipe"),
            &job.result,
        ),
    )
    .await
}

/// Register the RefMod `ref_mod_id` a creation job (single or batch item, SW-6061) published in
/// `library`: verify the artifact on disk against the digest in `result` (the worker's completion
/// record), then upsert its catalog entry, keeping `createdAt` across re-registrations.
pub(crate) async fn register_ref_mod_artifact(
    state: &AppState,
    library: &RefModLibrary,
    job: &JobSnapshot,
    ref_mod_id: &str,
    recipe: Option<&Value>,
    result: &JsonObject,
) -> Result<String, ApiError> {
    let payload = &job.payload;
    let ref_mod_id = ref_mod_id.to_owned();
    validate_refmod_id(&ref_mod_id).map_err(refmod_error)?;
    let reported_sha = result
        .get("artifactSha256")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("RefMod creation result has no artifactSha256"))?
        .to_owned();
    // SW-6062: a retry that extracted an already-published RefMod again staged its bytes beside the
    // artifact; the registrar verifies those, and the caller commits them after the registration
    // ([`commit_batch_registrations`], [`batch::register_and_swap`]). The staged path is recomputed
    // from the validated id like the artifact's, never read from the result.
    let path = if batch::pending_staged_sha(library, &ref_mod_id, result)
        .await
        .is_some()
    {
        sceneworks_core::refmod::refmod_staged_artifact_path(&library.base_dir, &ref_mod_id)
    } else {
        refmod_artifact_path(&library.base_dir, &ref_mod_id)
    }
    .map_err(refmod_error)?;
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
    // The recipe the job ran: the full engine recipe (a SW-6056 payload's identity-preset subset
    // reads back as that preset).
    let recipe = recipe_from_value(recipe)
        .map_err(|error| ApiError::internal(format!("RefMod creation {}", error.message)))?;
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
    // The latent's own fingerprint lets a relink accept the same RefMod from another file. The
    // worker validated the artifact before publishing; a file the engine cannot read records none.
    let latent_sha256 = tokio::task::spawn_blocking({
        let path = path.clone();
        move || {
            std::fs::read(&path)
                .ok()
                .and_then(|bytes| read_refmod_artifact(&bytes).ok())
                .map(|artifact| refmod_latent_sha256(&artifact))
        }
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?;
    let now = now_rfc3339();
    let mut entry = json!({
        "id": ref_mod_id,
        "name": recipe.name,
        "description": recipe.description,
        "conceptType": recipe.concept_type.as_str(),
        "conceptDescription": recipe.concept_type.upstream_description(),
        "tags": recipe.tags,
        "mode": recipe.mode.as_str(),
        "recipe": recipe,
        "load": payload.get("load").cloned().unwrap_or(Value::Null),
        // The extractor's record of what it produced: actual latent shape, tokens and kept frames.
        "extraction": result.get("extraction").cloned().unwrap_or(Value::Null),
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
        "latentSha256": latent_sha256,
        "origin": "created",
        "provenance": provenance,
        "createdAt": now,
        "updatedAt": now,
    });
    library.stamp(&mut entry);
    let upsert_id = ref_mod_id.clone();
    mutate_manifest_entries(
        state,
        &library.manifest_path,
        REFMOD_MANIFEST_FIELD,
        move |entries| {
            let previous = entries
                .iter()
                .find(|item| item.get("id").and_then(Value::as_str) == Some(upsert_id.as_str()));
            let created_at = previous.and_then(|item| item.get("createdAt").cloned());
            if let (Some(created_at), Some(object)) = (created_at, entry.as_object_mut()) {
                object.insert("createdAt".to_owned(), created_at);
            }
            // SW-6062: names are unique in a library. A re-registration keeps the name the entry
            // already has (a rename survives a retry); a new RefMod whose name another entry uses
            // becomes "name (2)", as an import does.
            let name = match previous.and_then(|item| item.get("name").cloned()) {
                Some(name) => name,
                None => json!(sceneworks_core::refmod::unique_refmod_name(
                    entry
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                    entries
                        .iter()
                        .filter(|item| {
                            item.get("id").and_then(Value::as_str) != Some(upsert_id.as_str())
                        })
                        .filter_map(|item| item.get("name").and_then(Value::as_str)),
                )),
            };
            entry["name"] = name;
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

/// Resolve every selected RefMod against the job's project library and the global one
/// ([`resolve_ref_mod_entries`]), refuse an unknown one or one whose file is missing (removed or
/// moved), stale (changed since it was saved) or refused by the engine — before anything is queued
/// — and PIN the verified digest onto each selection as `artifactSha256` (SW-6058). A pin the
/// request already carries (a saved, retried or replayed request) must equal the verified digest,
/// or the request is refused: a replay renders the artifact its record names or nothing (SW-6059).
/// The worker reads exactly the pinned file and never the catalog.
///
/// SW-6059: the per-RefMod options and `refModComposition` are resolved by the engine over each
/// file's actual geometry, so an undefined axis, a per-frame curve of the wrong length or an
/// out-of-range copy count is refused here rather than at render. Admission per model
/// (`limits.maxRefMods`) and the selection shape are already enforced by the shared request
/// validation.
pub(crate) async fn validate_video_ref_mods(
    state: &AppState,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    validate_ref_mods(state, payload, None).await
}

/// [`validate_video_ref_mods`] for an image request (SW-7367), plus MiniMax-H3-Image's own rules:
/// the RefMods and the native references share the model's reference slots
/// (`limits.maxReferenceAssets`), and a denoising-step curve is refused. Any other image model
/// refuses RefMods and a composition here by `limits.maxRefMods`, whichever route built the payload.
pub(crate) async fn validate_image_ref_mods(
    state: &AppState,
    payload: &mut JsonObject,
    model: &str,
    entry: &JsonObject,
) -> Result<(), ApiError> {
    let selections = sceneworks_core::refmod::payload_ref_mod_selections(payload);
    let selections_error = sceneworks_core::refmod::ref_mod_ids_payload_error(payload);
    let composition = sceneworks_core::refmod::payload_ref_mod_composition(payload);
    if let Some(message) = sceneworks_core::refmod::image_slots::image_ref_mod_request_error(
        sceneworks_core::refmod::RefModRequest {
            model,
            model_manifest_entry: entry,
            selections: &selections,
            selections_error: selections_error.as_deref(),
            composition: composition.as_ref(),
        },
    ) {
        return Err(ApiError::bad_request(message));
    }
    let slots = ImageReferenceSlots {
        model: model.to_owned(),
        native: sceneworks_core::image_request::ordered_image_reference_ids_for_model(
            model, payload,
        )
        .map_or(0, |ids| ids.len()),
        cap: sceneworks_core::refmod::image_slots::image_reference_slot_cap(entry),
    };
    validate_ref_mods(state, payload, Some(slots)).await
}

/// The reference slots an image request's RefMods must fit beside its native references.
struct ImageReferenceSlots {
    model: String,
    native: usize,
    cap: usize,
}

async fn validate_ref_mods(
    state: &AppState,
    payload: &mut JsonObject,
    image_slots: Option<ImageReferenceSlots>,
) -> Result<(), ApiError> {
    // SW-6062: submission and replay refuse an entry the typed parse cannot read, by index.
    if let Some(message) = sceneworks_core::refmod::ref_mod_ids_payload_error(payload) {
        return Err(ApiError::bad_request(message));
    }
    let selections = sceneworks_core::refmod::payload_ref_mod_selections(payload);
    let composition = sceneworks_core::refmod::payload_ref_mod_composition(payload);
    // The composition is typed even without RefMods (it may still carry a step curve).
    sceneworks_core::refmod::compose::request_composition(composition.as_ref())
        .map_err(ApiError::bad_request)?;
    if selections.is_empty() {
        return Ok(());
    }
    sceneworks_core::refmod::compose::request_entry_options(&selections)
        .map_err(ApiError::bad_request)?;
    let project_id = payload
        .get("projectId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let resolved = resolve_ref_mod_entries(state, project_id.as_deref(), &selections).await?;
    let engine = refmod_engine(state);
    let checked = selections.clone();
    let pins = tokio::task::spawn_blocking(move || -> Result<Vec<RefModPin>, ApiError> {
        let mut pins = Vec::with_capacity(checked.len());
        let mut geometries = Vec::with_capacity(checked.len());
        let mut labels = Vec::with_capacity(checked.len());
        for (selection, (library, entry)) in checked.iter().zip(resolved) {
            let label = refmod_entry_label(&entry, &selection.id);
            // The catalog gate: installed, unchanged since cataloged, engine-valid. The loader
            // computes the file's digest once; it is the pin.
            let loaded = load_catalogued_refmod_artifact(
                engine.as_ref(),
                &library.base_dir,
                &selection.id,
                &label,
                entry.get("artifactSha256").and_then(Value::as_str),
            )
            .map_err(ref_mod_refusal)?;
            let actual = loaded.sha256.clone().ok_or_else(|| {
                ApiError::internal("the catalogued RefMod load returned no digest")
            })?;
            if let Some(pinned) = selection.artifact_sha256.as_deref() {
                if !pinned.eq_ignore_ascii_case(&actual) {
                    return Err(ref_mod_pin_refusal(&label, pinned, &actual));
                }
            }
            geometries.push(sceneworks_core::refmod::compose::RefModGeometry::from(
                &loaded.facts,
            ));
            labels.push(label);
            pins.push(RefModPin {
                artifact_sha256: actual,
                name: entry.get("name").and_then(Value::as_str).map(str::to_owned),
                latent_sha256: entry
                    .get("latentSha256")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            });
        }
        let resolved = sceneworks_core::refmod::compose::resolve_ref_mods(
            &checked,
            &geometries,
            composition.as_ref(),
        )
        .map_err(ApiError::bad_request)?;
        // SW-6062 (E7): the expanded token total (copies included) stays within the shared ceiling.
        if let Some(message) = sceneworks_core::refmod::compose::ref_mod_token_ceiling_error(
            resolved.resolution.total_tokens,
        ) {
            return Err(ApiError::bad_request(message));
        }
        if let Some(slots) = image_slots {
            sceneworks_core::refmod::image_slots::image_ref_mod_slots(
                &slots.model,
                &resolved,
                &geometries,
                &labels,
                slots.native,
                slots.cap,
            )
            .map_err(ApiError::bad_request)?;
        }
        Ok(pins)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))??;
    stamp_ref_mod_pins(payload, &selections, &pins)
}

/// What an accepted request records about one RefMod: the file it ran, and the name and latent
/// digest its catalog entry had.
pub(crate) struct RefModPin {
    pub(crate) artifact_sha256: String,
    pub(crate) name: Option<String>,
    pub(crate) latent_sha256: Option<String>,
}

/// A saved request whose RefMod file is no longer the one it ran. `label` names the RefMod
/// ([`refmod_entry_label`]).
pub(crate) fn ref_mod_pin_refusal(label: &str, pinned: &str, actual: &str) -> ApiError {
    ApiError::bad_request(format!(
        "RefMod {label} changed since this request was saved (it named artifact {pinned}; the \
         RefMod's file is now {actual}). Remove artifactSha256 to render with the current file, \
         or restore the original RefMod."
    ))
}

/// Pin each selection to the artifact it resolved to, in place, matching payload entries by id:
/// the enqueued payload (and so the job record, sidecar, history and every replay) names the exact
/// file this request ran. Every payload entry must be one of the checked selections — an entry the
/// tolerant typed parse dropped is refused rather than left unpinned.
pub(crate) fn stamp_ref_mod_pins(
    payload: &mut JsonObject,
    selections: &[sceneworks_core::refmod::RefModSelection],
    pins: &[RefModPin],
) -> Result<(), ApiError> {
    let Some(Value::Array(entries)) = payload.get_mut("refModIds") else {
        return Ok(());
    };
    if entries.len() != selections.len() {
        return Err(ApiError::bad_request(format!(
            "refModIds has {} entries but only {} are well-formed {{ id, strength?, options?, \
             artifactSha256?, name?, latentSha256? }} selections",
            entries.len(),
            selections.len()
        )));
    }
    for entry in entries.iter_mut() {
        let object = entry.as_object_mut().ok_or_else(|| {
            ApiError::bad_request("refModIds entries must be { id, strength } objects")
        })?;
        let id = object.get("id").and_then(Value::as_str).unwrap_or_default();
        let pin = selections
            .iter()
            .position(|selection| selection.id == id)
            .and_then(|index| pins.get(index))
            .ok_or_else(|| {
                ApiError::bad_request(format!("refModIds entry '{id}' was not resolved"))
            })?;
        object.insert(
            "artifactSha256".to_owned(),
            Value::String(pin.artifact_sha256.clone()),
        );
        // The catalog's values or nothing: never what the request carried.
        for (key, value) in [("name", &pin.name), ("latentSha256", &pin.latent_sha256)] {
            match value {
                Some(value) => object.insert(key.to_owned(), Value::String(value.clone())),
                None => object.remove(key),
            };
        }
    }
    Ok(())
}

/// THE catalog lookup for a request's RefMods — the single call site for submit, retry, duplicate
/// and the composition preview: every selection's library and stored entry, in order, searching the
/// job's project library first and then the global one (SW-6058 `find_ref_mod`). Unknown or
/// invalid ids are refused by name.
pub(crate) async fn resolve_ref_mod_entries(
    state: &AppState,
    project_id: Option<&str>,
    selections: &[sceneworks_core::refmod::RefModSelection],
) -> Result<Vec<(RefModLibrary, Value)>, ApiError> {
    let mut resolved = Vec::with_capacity(selections.len());
    for selection in selections {
        validate_refmod_id(&selection.id)
            .map_err(|error| ApiError::bad_request(format!("refModIds: {}", error.message)))?;
        let found = find_ref_mod(state, &selection.id, project_id)
            .await?
            .ok_or_else(|| {
                ref_mod_refusal(RefModCatalogRefusal::NotCatalogued {
                    label: refmod_entry_label(&json!({ "name": selection.name }), &selection.id),
                })
            })?;
        resolved.push(found);
    }
    Ok(resolved)
}

/// A submission-time catalog refusal: the request is wrong (`400`) unless no engine is linked.
fn ref_mod_refusal(refusal: RefModCatalogRefusal) -> ApiError {
    match refusal {
        RefModCatalogRefusal::EngineUnavailable(detail) => {
            ApiError::service_unavailable("refmod_engine_unavailable", detail)
        }
        other => ApiError {
            status: StatusCode::BAD_REQUEST,
            detail: other.to_string(),
            code: Some(other.code()),
            context: None,
        },
    }
}
