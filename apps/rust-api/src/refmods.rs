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

use super::*;
use sceneworks_core::refmod::inference::{RefModFolderOptions, RefModPlan};
use sceneworks_core::refmod::{
    builtin_refmod_presets, load_refmod_artifact, new_refmod_id, normalize_recipe, plan_refmod,
    plan_refmod_inputs, preview_recipe, probe_refmod_entries, purge_refmod_tombstone,
    recipe_from_value, refmod_artifact_file_name, refmod_artifact_path,
    refmod_artifact_relative_path, refmod_concepts, refmod_masks_for_plan,
    refmod_vae_identity_from_manifest_entry, resolve_refmod_inputs, resolve_refmod_masks,
    restore_refmod_tombstone, tombstone_refmod_artifact, validate_refmod_id, RefModEngine,
    RefModEngineError, RefModEntryProbe, RefModInput, RefModMaskSpec, RefModProbeAbort,
    RefModProbeOptions, RefModPublishError, RefModRecipe, RefModResolvedEntry, RefModSourcesSpec,
    REFMOD_MANIFEST_FIELD, REFMOD_MANIFEST_FILE, REFMOD_MAX_DESCRIPTION_CHARS,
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
    let spec = request.spec();
    let preview = plan_ref_mod(&state, &project_id, &spec, &recipe).await?;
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
    payload.insert("inputs".to_owned(), json!(spec.inputs));
    if let Some(mask) = &spec.mask {
        payload.insert("mask".to_owned(), json!(mask));
    }
    payload.insert("load".to_owned(), json!(spec.load));
    payload.insert("recipe".to_owned(), json!(recipe));
    payload.insert("vae".to_owned(), json!(vae));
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
/// categories with upstream's descriptions, the built-in presets, the defaults and every bound.
pub(crate) async fn ref_mod_options() -> Json<Value> {
    use sceneworks_core::refmod::inference as engine;
    let range =
        |range: std::ops::RangeInclusive<u32>| json!({"min": range.start(), "max": range.end()});
    Json(json!({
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
    // The recipe the job ran: the full engine recipe (a SW-6056 payload's identity-preset subset
    // reads back as that preset).
    let recipe = recipe_from_value(payload.get("recipe"))
        .map_err(|error| ApiError::internal(format!("ref_mod_create {}", error.message)))?;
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
///
/// SW-6059: each selection is then pinned to the artifact it resolved to — `artifactSha256` is
/// stamped onto the payload when absent, and a pin that no longer matches the file is refused —
/// and the per-RefMod options and `refModComposition` are resolved by the engine over each file's
/// actual geometry, so an undefined axis, a per-frame curve of the wrong length or an out-of-range
/// copy count is refused here rather than at render. Retries and duplicates run the same check, so
/// a replay renders the artifact its record names or is refused.
pub(crate) async fn validate_video_ref_mods(
    state: &AppState,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    let request = sceneworks_core::video_request::VideoRequest::from_payload(payload);
    let selections = request.ref_mod_ids;
    let composition = request.ref_mod_composition;
    // The composition is typed even without RefMods (it may still carry a step curve).
    sceneworks_core::refmod::compose::request_composition(composition.as_ref())
        .map_err(ApiError::bad_request)?;
    if selections.is_empty() {
        return Ok(());
    }
    sceneworks_core::refmod::compose::request_entry_options(&selections)
        .map_err(ApiError::bad_request)?;
    let project_id = payload.get("projectId").and_then(Value::as_str);
    resolve_ref_mod_entries(state, project_id, &selections).await?;
    let ids: Vec<String> = selections
        .iter()
        .map(|selection| selection.id.clone())
        .collect();
    let engine = refmod_engine(state);
    let data_dir = state.settings.data_dir.clone();
    let checked = selections.clone();
    let pins = tokio::task::spawn_blocking(move || -> Result<Vec<String>, ApiError> {
        let mut pins = Vec::with_capacity(ids.len());
        let mut geometries = Vec::with_capacity(ids.len());
        for (id, selection) in ids.iter().zip(&checked) {
            let loaded =
                load_refmod_artifact(engine.as_ref(), &data_dir, id).map_err(
                    |error| match error {
                        RefModPublishError::Invalid(RefModEngineError::EngineUnavailable(
                            detail,
                        )) => ApiError::service_unavailable("refmod_engine_unavailable", detail),
                        RefModPublishError::Io(error) => ApiError::bad_request(format!(
                        "RefMod '{id}' has no readable artifact ({error}). Delete it and create \
                         it again in Training Studio → RefMod."
                    )),
                        RefModPublishError::Invalid(error) => ApiError::bad_request(format!(
                        "RefMod '{id}' failed validation: {error}. Delete it and create it again."
                    )),
                        other => ApiError::bad_request(format!("RefMod '{id}': {other}")),
                    },
                )?;
            let actual = sceneworks_core::hashing::sha256_bytes(&loaded.bytes);
            if let Some(pinned) = selection.artifact_sha256.as_deref() {
                if pinned != actual {
                    return Err(ApiError::bad_request(format!(
                        "RefMod '{id}' changed since this request was saved (it named artifact \
                         {pinned}; the RefMod's file is now {actual}). Remove artifactSha256 to \
                         render with the current file, or restore the original RefMod."
                    )));
                }
            }
            geometries.push(sceneworks_core::refmod::compose::RefModGeometry::from(
                &loaded.facts,
            ));
            pins.push(actual);
        }
        sceneworks_core::refmod::compose::resolve_ref_mods(
            &checked,
            &geometries,
            composition.as_ref(),
        )
        .map_err(ApiError::bad_request)?;
        Ok(pins)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))??;
    stamp_ref_mod_pins(payload, &selections, &pins)
}

/// Pin each selection to the artifact it resolved to, in place, matching payload entries by id:
/// the enqueued payload (and so the job record, sidecar, history and every replay) names the exact
/// file this request ran. Every payload entry must be one of the checked selections — an entry the
/// tolerant typed parse dropped is refused rather than left unpinned.
pub(crate) fn stamp_ref_mod_pins(
    payload: &mut JsonObject,
    selections: &[sceneworks_core::refmod::RefModSelection],
    pins: &[String],
) -> Result<(), ApiError> {
    let Some(Value::Array(entries)) = payload.get_mut("refModIds") else {
        return Ok(());
    };
    if entries.len() != selections.len() {
        return Err(ApiError::bad_request(format!(
            "refModIds has {} entries but only {} are well-formed {{ id, strength?, options?, \
             artifactSha256? }} selections",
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
        object.insert("artifactSha256".to_owned(), Value::String(pin.clone()));
    }
    Ok(())
}

/// THE catalog lookup for a request's RefMods (SW-6059; the single call site the project + global
/// catalog resolver of SW-6058 replaces): every selection's catalog entry, in order, for the job's
/// project. Today the catalog is global, so `project_id` is not consulted yet. Unknown or invalid
/// ids are refused by name.
pub(crate) async fn resolve_ref_mod_entries(
    state: &AppState,
    _project_id: Option<&str>,
    selections: &[sceneworks_core::refmod::RefModSelection],
) -> Result<Vec<Value>, ApiError> {
    if selections.is_empty() {
        return Ok(Vec::new());
    }
    let catalog = refmod_catalog(state).await?;
    selections
        .iter()
        .map(|selection| {
            validate_refmod_id(&selection.id)
                .map_err(|error| ApiError::bad_request(format!("refModIds: {}", error.message)))?;
            catalog
                .iter()
                .find(|entry| {
                    entry.get("id").and_then(Value::as_str) == Some(selection.id.as_str())
                })
                .cloned()
                .ok_or_else(|| {
                    ApiError::bad_request(format!(
                        "RefMod '{}' was not found. Choose a saved RefMod (GET /api/v1/ref-mods) \
                         or create one in Training Studio → RefMod.",
                        selection.id
                    ))
                })
        })
        .collect()
}
