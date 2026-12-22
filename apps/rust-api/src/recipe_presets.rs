use super::manifest_entity::{
    create_manifest_entry, delete_manifest_entry, duplicate_manifest_entry,
    filter_manifest_catalog, find_manifest_entry, manifest_location_if_present,
    update_manifest_entry, ManifestWriteLocation,
};
use super::*;

pub(crate) async fn list_recipe_presets(
    State(state): State<AppState>,
    Query(query): Query<RecipePresetsQuery>,
) -> Result<Json<Vec<Value>>, ApiError> {
    validate_recipe_preset_query(&query)?;
    let presets = recipe_preset_catalog(&state, query.project_id.as_deref()).await?;
    // Recipe presets additionally filter by model and workflow; the shared helper applies
    // the archived + scope filters and this entity-specific predicate.
    let presets = filter_manifest_catalog(
        presets,
        query.include_archived.unwrap_or(false),
        query.scope.as_deref(),
        |preset| {
            query
                .model
                .as_deref()
                .is_none_or(|model| preset.get("model").and_then(Value::as_str) == Some(model))
                && query.workflow.as_deref().is_none_or(|workflow| {
                    preset.get("workflow").and_then(Value::as_str) == Some(workflow)
                })
        },
    );
    Ok(Json(presets))
}

pub(crate) async fn get_recipe_preset(
    State(state): State<AppState>,
    Path(preset_id): Path<String>,
    Query(query): Query<RecipePresetsQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_recipe_preset_query(&query)?;
    let catalog = recipe_preset_catalog(&state, query.project_id.as_deref()).await?;
    let preset = find_manifest_entry(
        catalog,
        &preset_id,
        query.scope.as_deref(),
        query.include_archived.unwrap_or(false),
        recipe_preset_not_found,
    )?;
    Ok(Json(preset))
}

pub(crate) async fn create_recipe_preset(
    State(state): State<AppState>,
    Query(query): Query<RecipePresetsQuery>,
    ApiJson(payload): ApiJson<Value>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    validate_recipe_preset_query(&query)?;
    let mut preset = recipe_preset_from_payload(payload)?;
    let scope = recipe_preset_write_scope(query.scope.as_deref(), recipe_preset_scope(&preset))?;
    let project_id = recipe_preset_context_project_id(&query, &mut preset);
    let manifest_path =
        recipe_preset_write_manifest_path(&state, &scope, project_id.as_deref()).await?;
    let models = model_catalog(&state).await?;
    let loras = lora_catalog(&state, project_id.as_deref()).await?;
    let preset = create_manifest_entry(
        &state,
        &manifest_path,
        "presets",
        preset,
        &scope,
        "Recipe preset must be an object",
        "Recipe preset name is required",
        "Recipe preset already exists",
        |value, scope, require_all| {
            recipe_preset_finalize_for_write(value, scope, require_all, &models, &loras)
        },
    )
    .await?;
    Ok((StatusCode::CREATED, Json(finalized_recipe_preset(preset)?)))
}

pub(crate) async fn update_recipe_preset(
    State(state): State<AppState>,
    Path(preset_id): Path<String>,
    Query(query): Query<RecipePresetsQuery>,
    ApiJson(payload): ApiJson<Value>,
) -> Result<Json<Value>, ApiError> {
    validate_recipe_preset_query(&query)?;
    let mut patch = recipe_preset_from_payload(payload)?;
    let project_id = recipe_preset_context_project_id(&query, &mut patch);
    strip_recipe_preset_write_context(&mut patch);
    let location = find_recipe_preset_write_location(
        &state,
        &preset_id,
        project_id.as_deref(),
        query.scope.as_deref(),
    )
    .await?;
    let models = model_catalog(&state).await?;
    let loras = lora_catalog(&state, project_id.as_deref()).await?;
    let preset = update_manifest_entry(
        &state,
        &location.manifest_path,
        "presets",
        &preset_id,
        &location.scope,
        patch,
        recipe_preset_not_found,
        |value, scope, require_all| {
            recipe_preset_finalize_for_write(value, scope, require_all, &models, &loras)
        },
    )
    .await?;
    Ok(Json(finalized_recipe_preset(preset)?))
}

pub(crate) async fn delete_recipe_preset(
    State(state): State<AppState>,
    Path(preset_id): Path<String>,
    Query(query): Query<RecipePresetsQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_recipe_preset_query(&query)?;
    let location = find_recipe_preset_write_location(
        &state,
        &preset_id,
        query.project_id.as_deref(),
        query.scope.as_deref(),
    )
    .await?;
    // Delete deliberately finalizes with normalize only (no model/LoRA catalog validation),
    // matching the prior behavior — archiving a preset whose model later became invalid must
    // still succeed.
    let preset = delete_manifest_entry(
        &state,
        &location.manifest_path,
        "presets",
        &preset_id,
        &location.scope,
        recipe_preset_not_found,
        normalize_recipe_preset_for_write,
    )
    .await?;
    Ok(Json(finalized_recipe_preset(preset)?))
}

pub(crate) async fn duplicate_recipe_preset(
    State(state): State<AppState>,
    Path(preset_id): Path<String>,
    Query(query): Query<RecipePresetsQuery>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    validate_recipe_preset_query(&query)?;
    let location = find_recipe_preset_write_location(
        &state,
        &preset_id,
        query.project_id.as_deref(),
        query.scope.as_deref(),
    )
    .await?;
    let models = model_catalog(&state).await?;
    let loras = lora_catalog(&state, query.project_id.as_deref()).await?;
    let preset = duplicate_manifest_entry(
        &state,
        &location.manifest_path,
        "presets",
        &preset_id,
        &location.scope,
        recipe_preset_not_found,
        // Recipe-preset duplicate strips manifestPath/builtInLoras/appliedDefaults/lastUsedAt
        // (a wider set than prompt batches — F-056, sc-11277 — carried verbatim).
        strip_recipe_preset_runtime_fields,
        |value, scope, require_all| {
            recipe_preset_finalize_for_write(value, scope, require_all, &models, &loras)
        },
    )
    .await?;
    Ok((StatusCode::CREATED, Json(finalized_recipe_preset(preset)?)))
}

/// Normalize a preset for write, then validate it against the model and LoRA catalogs.
/// This is the finalize step for create/update/duplicate (delete uses normalize alone).
fn recipe_preset_finalize_for_write(
    value: Value,
    scope: &str,
    require_all: bool,
    models: &[Value],
    loras: &[Value],
) -> Result<Value, ApiError> {
    let value = normalize_recipe_preset_for_write(value, scope, require_all)?;
    validate_recipe_preset_model_workflow(models, &value)?;
    validate_recipe_preset_resolution(models, &value)?;
    validate_recipe_preset_pag(models, &value)?;
    let attached_loras = validate_recipe_preset_lora_compatibility(models, loras, &value)?;
    validate_recipe_preset_nag(models, &attached_loras, &value)?;
    Ok(value)
}

pub(crate) async fn recipe_preset_catalog(
    state: &AppState,
    project_id: Option<&str>,
) -> Result<Vec<Value>, ApiError> {
    recipe_preset_catalog_with(state, project_id, None).await
}

/// `recipe_preset_catalog` with an optional request-scoped model catalog snapshot
/// (sc-8819). When present, it guarantees one consistent value across a job-create.
/// Without it, `model_catalog` uses SC-14784's process-shared generation cache, whose
/// cold callers coalesce and whose model lifecycle/manifest invalidations prevent stale
/// install state from surviving a mutation. Both paths finalize identical presets.
pub(crate) async fn recipe_preset_catalog_with(
    state: &AppState,
    project_id: Option<&str>,
    snapshot: Option<&JobCatalogSnapshot>,
) -> Result<Vec<Value>, ApiError> {
    let manifest_dir = state.settings.config_dir.join("manifests");
    let builtin_manifest = manifest_dir.join("builtin.recipe-presets.jsonc");
    let user_manifest = manifest_dir.join("user.recipe-presets.jsonc");
    let builtin = load_manifest_entries(state, &builtin_manifest, "presets")
        .await?
        .into_iter()
        .map(|preset| normalize_recipe_preset_entry(preset, "builtin", &builtin_manifest))
        .collect::<Result<Vec<_>, _>>()?;
    let user = load_manifest_entries(state, &user_manifest, "presets")
        .await?
        .into_iter()
        .map(|preset| normalize_recipe_preset_entry(preset, "global", &user_manifest))
        .collect::<Result<Vec<_>, _>>()?;
    // Reuse the request-scoped value when a job-create threaded one (sc-8819);
    // ordinary route callers reuse/build the process-shared generation snapshot.
    let owned_models;
    let models: &[Value] = match snapshot {
        Some(snapshot) => snapshot.models(state).await?,
        None => {
            owned_models = model_catalog(state).await?;
            &owned_models
        }
    };
    let mut presets = merge_entries_by_id(builtin, user);
    if let Some(project_id) = project_id {
        let project_path = project_path_for_id(state.clone(), project_id).await?;
        let project_manifest = project_path.join("recipes").join("presets.jsonc");
        let project_presets = load_manifest_entries(state, &project_manifest, "presets")
            .await?
            .into_iter()
            .map(|preset| normalize_recipe_preset_entry(preset, "project", &project_manifest))
            .collect::<Result<Vec<_>, _>>()?;
        presets = merge_entries_by_id(presets, project_presets);
    }
    for preset in presets.iter_mut() {
        finalize_recipe_preset_entry(preset, models)?;
    }
    // Overlay `lastUsedAt` from the usage side store (sc-10520). The store is the source
    // of truth for recency: builtin presets are read-only so their usage can't live in
    // their manifest, so every scope reads it here. A store value always wins over any
    // stale `lastUsedAt` carried in a writable manifest.
    let usage = load_recipe_preset_usage(state).await;
    if !usage.is_empty() {
        for preset in presets.iter_mut() {
            let Some(id) = preset.get("id").and_then(Value::as_str).map(str::to_owned) else {
                continue;
            };
            if let Some(last_used) = usage.get(&id).and_then(Value::as_str) {
                if let Some(object) = preset.as_object_mut() {
                    object.insert("lastUsedAt".to_owned(), Value::String(last_used.to_owned()));
                }
            }
        }
    }
    presets.sort_by(|left, right| {
        let left_key = (
            recipe_preset_scope_order(left.get("scope").and_then(Value::as_str)),
            left.get("order").and_then(Value::as_i64).unwrap_or(10_000),
            left.get("name").and_then(Value::as_str).unwrap_or_default(),
        );
        let right_key = (
            recipe_preset_scope_order(right.get("scope").and_then(Value::as_str)),
            right.get("order").and_then(Value::as_i64).unwrap_or(10_000),
            right
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        );
        left_key.cmp(&right_key)
    });
    Ok(presets)
}

pub(crate) fn recipe_preset_scope_order(scope: Option<&str>) -> u8 {
    match scope {
        Some("builtin") => 0,
        Some("global") => 1,
        Some("project") => 2,
        _ => 3,
    }
}

pub(crate) fn normalize_recipe_preset_entry(
    mut preset: Value,
    scope: &str,
    manifest_path: &FsPath,
) -> Result<Value, ApiError> {
    let object = preset
        .as_object_mut()
        .ok_or_else(|| ApiError::internal("Recipe preset manifest entry must be an object"))?;
    object
        .entry("scope".to_owned())
        .or_insert_with(|| Value::String(scope.to_owned()));
    object.insert(
        "manifestPath".to_owned(),
        Value::String(manifest_path.display().to_string()),
    );
    Ok(preset)
}

pub(crate) fn finalize_recipe_preset_entry(
    preset: &mut Value,
    models: &[Value],
) -> Result<(), ApiError> {
    let object = preset
        .as_object_mut()
        .ok_or_else(|| ApiError::internal("Recipe preset manifest entry must be an object"))?;
    if recipe_preset_object_is_general(object) {
        // General presets are deliberately model-agnostic (epic 11949): never infer a
        // workflow, default a model, synthesize modes, or migrate LoRAs. Just ensure the
        // open sub-objects exist so consumers can read prefix/suffix + defaults uniformly.
        object
            .entry("defaults".to_owned())
            .or_insert_with(|| Value::Object(JsonObject::new()));
        object
            .entry("prompt".to_owned())
            .or_insert_with(|| Value::Object(JsonObject::new()));
        return Ok(());
    }
    let mut migration_notes = Vec::new();
    if !object.contains_key("workflow") {
        if let Some(workflow) = inferred_recipe_preset_workflow(object) {
            object.insert("workflow".to_owned(), Value::String(workflow.to_owned()));
            migration_notes.push(Value::String(format!(
                "workflow inferred from legacy modes as {workflow}"
            )));
        }
    }
    if !object.contains_key("model") {
        if let Some(model) = object
            .get("workflow")
            .and_then(Value::as_str)
            .and_then(|workflow| default_recipe_preset_model_for_workflow(models, workflow))
        {
            object.insert("model".to_owned(), Value::String(model.clone()));
            migration_notes.push(Value::String(format!(
                "model defaulted to {model} for legacy preset"
            )));
        }
    }
    if !object.contains_key("modes") {
        if let Some(workflow) = object.get("workflow").and_then(Value::as_str) {
            object.insert(
                "modes".to_owned(),
                Value::Array(
                    default_recipe_preset_modes_for_workflow(workflow)
                        .into_iter()
                        .map(Value::String)
                        .collect(),
                ),
            );
        }
    }
    if !object.contains_key("loras") {
        if let Some(loras) = object.get("builtInLoras").cloned() {
            let migrated_count = loras.as_array().map(Vec::len).unwrap_or_default();
            object.insert("loras".to_owned(), loras);
            if migrated_count > 0 {
                migration_notes.push(Value::String("builtInLoras migrated to loras".to_owned()));
            }
        }
    }
    let loras = object
        .get("loras")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    object.entry("builtInLoras".to_owned()).or_insert(loras);
    object
        .entry("defaults".to_owned())
        .or_insert_with(|| Value::Object(JsonObject::new()));
    object
        .entry("prompt".to_owned())
        .or_insert_with(|| Value::Object(JsonObject::new()));
    if !migration_notes.is_empty() {
        object.insert(
            "appliedDefaults".to_owned(),
            json!({
                "notes": migration_notes
            }),
        );
    }
    Ok(())
}

pub(crate) fn default_recipe_preset_model_for_workflow(
    models: &[Value],
    workflow: &str,
) -> Option<String> {
    models
        .iter()
        .find(|model| {
            model_supports_recipe_workflow(model, workflow)
                && model.get("installState").and_then(Value::as_str) == Some("installed")
        })
        .and_then(|model| model.get("id").and_then(Value::as_str))
        .map(str::to_owned)
}

pub(crate) fn model_supports_recipe_workflow(model: &Value, workflow: &str) -> bool {
    model
        .get("capabilities")
        .and_then(Value::as_array)
        .is_some_and(|capabilities| {
            capabilities
                .iter()
                .filter_map(Value::as_str)
                .any(|capability| capability == workflow)
        })
}

pub(crate) fn default_recipe_preset_modes_for_workflow(workflow: &str) -> Vec<String> {
    match workflow {
        "text_to_image" => vec!["text_to_image", "character_image"],
        "edit_image" => vec!["edit_image"],
        "image_to_video" => vec!["image_to_video"],
        "text_to_video" => vec!["text_to_video"],
        "first_last_frame" => vec!["first_last_frame"],
        "reference_to_video" => vec!["reference_to_video"],
        _ => vec![workflow],
    }
    .into_iter()
    .map(str::to_owned)
    .collect()
}

pub(crate) fn inferred_recipe_preset_workflow(object: &JsonObject) -> Option<&'static str> {
    object
        .get("modes")
        .and_then(Value::as_array)?
        .iter()
        .filter_map(Value::as_str)
        .find_map(|mode| match mode {
            "text_to_image" => Some("text_to_image"),
            "edit_image" => Some("edit_image"),
            "image_to_video" => Some("image_to_video"),
            "text_to_video" => Some("text_to_video"),
            "first_last_frame" => Some("first_last_frame"),
            "reference_to_video" => Some("reference_to_video"),
            _ => None,
        })
}

pub(crate) fn recipe_preset_loras(preset: &Value) -> Vec<Value> {
    preset
        .get("loras")
        .or_else(|| preset.get("builtInLoras"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

pub(crate) fn finalized_recipe_preset(mut preset: Value) -> Result<Value, ApiError> {
    // Write paths require an explicit model before this point, so single-preset
    // response finalization does not need the read-side model catalog fallback.
    finalize_recipe_preset_entry(&mut preset, &[])?;
    Ok(preset)
}

pub(crate) fn recipe_preset_from_payload(payload: Value) -> Result<Value, ApiError> {
    match payload {
        Value::Null => Ok(Value::Object(JsonObject::new())),
        Value::Object(_) => Ok(payload),
        _ => Err(ApiError::bad_request(
            "Recipe preset payload must be an object",
        )),
    }
}

pub(crate) fn take_string_field(payload: &mut Value, field: &str) -> Option<String> {
    payload
        .as_object_mut()
        .and_then(|object| object.remove(field))
        .and_then(|value| value.as_str().map(str::to_owned))
}

pub(crate) fn recipe_preset_scope(preset: &Value) -> Option<&str> {
    preset.get("scope").and_then(Value::as_str)
}

pub(crate) fn recipe_preset_context_project_id(
    query: &RecipePresetsQuery,
    payload: &mut Value,
) -> Option<String> {
    query
        .project_id
        .clone()
        .or_else(|| take_string_field(payload, "projectId"))
}

pub(crate) fn strip_recipe_preset_write_context(payload: &mut Value) {
    if let Some(object) = payload.as_object_mut() {
        object.remove("projectId");
        object.remove("scope");
        object.remove("manifestPath");
        object.remove("builtInLoras");
        object.remove("appliedDefaults");
        // lastUsedAt is API-managed via the usage side store (sc-10520); a client
        // echoing it back on update must not be allowed to overwrite it.
        object.remove("lastUsedAt");
    }
}

pub(crate) fn strip_recipe_preset_runtime_fields(payload: &mut Value) {
    if let Some(object) = payload.as_object_mut() {
        object.remove("manifestPath");
        object.remove("builtInLoras");
        object.remove("appliedDefaults");
        // A duplicate is a brand-new, never-used preset — drop the source's recency
        // so it sorts as unused until applied to a job (sc-10520).
        object.remove("lastUsedAt");
    }
}

pub(crate) fn recipe_preset_write_scope(
    query_scope: Option<&str>,
    payload_scope: Option<&str>,
) -> Result<String, ApiError> {
    let scope = query_scope.or(payload_scope).unwrap_or("global").trim();
    match scope {
        "global" | "project" => Ok(scope.to_owned()),
        "builtin" => Err(ApiError::bad_request(
            "Built-in recipe presets are read-only",
        )),
        _ => Err(ApiError::bad_request(
            "Recipe preset scope must be global or project",
        )),
    }
}

pub(crate) fn validate_recipe_preset_query(query: &RecipePresetsQuery) -> Result<(), ApiError> {
    if let Some(workflow) = query.workflow.as_deref() {
        validate_recipe_preset_workflow(Some(workflow), false)?;
    }
    if let Some(scope) = query.scope.as_deref() {
        match scope {
            "builtin" | "global" | "project" => {}
            _ => return Err(ApiError::bad_request("Unsupported recipe preset scope")),
        }
    }
    Ok(())
}

pub(crate) async fn recipe_preset_write_manifest_path(
    state: &AppState,
    scope: &str,
    project_id: Option<&str>,
) -> Result<PathBuf, ApiError> {
    match scope {
        "global" => Ok(state
            .settings
            .config_dir
            .join("manifests")
            .join("user.recipe-presets.jsonc")),
        "project" => {
            let Some(project_id) = project_id else {
                return Err(ApiError::bad_request(
                    "Project recipe presets require projectId",
                ));
            };
            let project_path = project_path_for_id(state.clone(), project_id).await?;
            Ok(project_path.join("recipes").join("presets.jsonc"))
        }
        _ => Err(ApiError::bad_request(
            "Recipe preset scope must be global or project",
        )),
    }
}

pub(crate) fn recipe_preset_not_found() -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        detail: "Recipe preset not found".to_owned(),
        context: None,
        code: None,
    }
}

pub(crate) async fn find_recipe_preset_write_location(
    state: &AppState,
    preset_id: &str,
    project_id: Option<&str>,
    scope: Option<&str>,
) -> Result<ManifestWriteLocation, ApiError> {
    match scope {
        Some("builtin") => {
            return recipe_preset_readonly_or_not_found(state, preset_id, project_id).await
        }
        Some("global") => {
            return recipe_preset_location_if_present(state, preset_id, "global", project_id).await;
        }
        Some("project") => {
            return recipe_preset_location_if_present(state, preset_id, "project", project_id)
                .await;
        }
        Some(_) => return Err(ApiError::bad_request("Unsupported recipe preset scope")),
        None => {}
    }

    if project_id.is_some() {
        match recipe_preset_location_if_present(state, preset_id, "project", project_id).await {
            Ok(location) => return Ok(location),
            Err(error) if error.status == StatusCode::NOT_FOUND => {}
            Err(error) => return Err(error),
        }
    }
    match recipe_preset_location_if_present(state, preset_id, "global", project_id).await {
        Ok(location) => Ok(location),
        Err(error) if error.status == StatusCode::NOT_FOUND => {
            recipe_preset_readonly_or_not_found(state, preset_id, project_id).await
        }
        Err(error) => Err(error),
    }
}

pub(crate) async fn recipe_preset_location_if_present(
    state: &AppState,
    preset_id: &str,
    scope: &str,
    project_id: Option<&str>,
) -> Result<ManifestWriteLocation, ApiError> {
    let manifest_path = recipe_preset_write_manifest_path(state, scope, project_id).await?;
    manifest_location_if_present(
        state,
        preset_id,
        scope,
        "presets",
        manifest_path,
        recipe_preset_not_found,
    )
    .await
}

pub(crate) async fn recipe_preset_readonly_or_not_found(
    state: &AppState,
    preset_id: &str,
    project_id: Option<&str>,
) -> Result<ManifestWriteLocation, ApiError> {
    let catalog = recipe_preset_catalog(state, project_id).await?;
    if catalog.iter().any(|preset| {
        preset.get("id").and_then(Value::as_str) == Some(preset_id)
            && preset.get("scope").and_then(Value::as_str) == Some("builtin")
    }) {
        Err(ApiError::bad_request(
            "Built-in recipe presets are read-only",
        ))
    } else {
        Err(recipe_preset_not_found())
    }
}

pub(crate) fn normalize_recipe_preset_for_write(
    mut preset: Value,
    scope: &str,
    require_all: bool,
) -> Result<Value, ApiError> {
    let object = preset
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("Recipe preset must be an object"))?;
    object.insert("scope".to_owned(), Value::String(scope.to_owned()));
    validate_recipe_preset_id(object.get("id").and_then(Value::as_str))?;
    validate_recipe_preset_kind(object.get("kind"))?;
    validate_required_string_field(
        object,
        "name",
        require_all,
        "Recipe preset name is required",
    )?;
    if recipe_preset_object_is_general(object) {
        // General presets are model-agnostic prompt-fragment stacks (epic 11949): they
        // must not pin a model/workflow or carry LoRAs. Reject those fields rather than
        // silently dropping them, so a mis-built payload is visible. `defaults`/`prompt`
        // (prefix/suffix, negativePrompt, aspect, count) validate exactly as elsewhere.
        for field in ["model", "workflow", "loras", "builtInLoras"] {
            if recipe_preset_field_is_set(object, field) {
                return Err(ApiError::bad_request(format!(
                    "General recipe presets cannot set {field}"
                )));
            }
        }
    } else {
        validate_required_string_field(
            object,
            "model",
            require_all,
            "Recipe preset model is required",
        )?;
        validate_recipe_preset_workflow(
            object.get("workflow").and_then(Value::as_str),
            require_all,
        )?;
        normalize_recipe_preset_loras(object)?;
    }
    validate_recipe_preset_order(object.get("order"))?;
    validate_recipe_preset_defaults(object.get("defaults"))?;
    strip_recipe_preset_ref_mod_pins(object);
    if let Some(moss) = object.get("defaults").and_then(|d| d.get("mossImage")) {
        if !object
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(sceneworks_core::moss_image::is_moss)
        {
            return Err(ApiError::bad_request(
                "mossImage preset requires a MOSS-Image model",
            ));
        }
        let advanced = json!({ "mossImage": moss });
        sceneworks_core::moss_image::options(advanced.as_object().expect("object"))
            .map_err(ApiError::bad_request)?;
    }
    // SW-7106: a saved MiniMax-H3-Image sampler is validated like the job's own block, so a preset
    // can never persist one the job door would refuse.
    if let Some(sampler) = object.get("defaults").and_then(|d| d.get("h3ImageSampler")) {
        let key = sceneworks_core::image_sampling_controls::H3_IMAGE_SAMPLER_KEY;
        let advanced = json!({ key: sampler });
        sceneworks_core::image_sampling_controls::requested_h3_image_sampler(
            advanced.as_object().expect("object"),
        )
        .map_err(|message| ApiError::bad_request(format!("Recipe preset {message}")))?;
    }
    if let Some(pag) = object
        .get("defaults")
        .and_then(|d| d.get("pag"))
        .filter(|v| !v.is_null())
        .cloned()
    {
        if recipe_preset_object_is_general(object) {
            return Err(ApiError::bad_request(
                "General recipe presets cannot set defaults.pag",
            ));
        }
        sceneworks_core::options::pag::validate_standalone_pag_value(&pag)
            .map_err(|error| ApiError::bad_request(format!("Recipe preset {}", error.detail)))?;
        if let Some(wire) = sceneworks_core::options::pag::parse_pag_wire_value(&pag)
            .ok()
            .and_then(|wire| serde_json::to_value(wire).ok())
        {
            if let Some(defaults) = object.get_mut("defaults").and_then(Value::as_object_mut) {
                defaults.insert("pag".to_owned(), wire);
            }
        }
    }
    if let Some(nag) = object
        .get("defaults")
        .and_then(|d| d.get("nag"))
        .filter(|v| !v.is_null())
        .cloned()
    {
        if recipe_preset_object_is_general(object) {
            return Err(ApiError::bad_request(
                "General recipe presets cannot set defaults.nag",
            ));
        }
        sceneworks_core::options::nag::validate_standalone_nag_value(&nag)
            .map_err(|error| ApiError::bad_request(format!("Recipe preset {}", error.detail)))?;
        if let Some(wire) = sceneworks_core::options::nag::sanitize_share_nag(&nag) {
            if let Some(defaults) = object.get_mut("defaults").and_then(Value::as_object_mut) {
                defaults.insert("nag".into(), wire);
            }
        }
    }
    validate_recipe_preset_prompt(object.get("prompt"))?;
    Ok(preset)
}

/// A preset is "general" (model-agnostic) when it explicitly declares `kind: "general"`.
/// Absence of `kind` — every preset predating epic 11949 — reads as a model preset.
fn recipe_preset_object_is_general(object: &JsonObject) -> bool {
    object.get("kind").and_then(Value::as_str) == Some("general")
}

pub(crate) fn validate_recipe_preset_kind(value: Option<&Value>) -> Result<(), ApiError> {
    match value {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(kind)) if kind == "model" || kind == "general" => Ok(()),
        _ => Err(ApiError::bad_request(
            "Recipe preset kind must be \"model\" or \"general\"",
        )),
    }
}

/// Whether a field carries a meaningful value — used to reject model/workflow/LoRA
/// fields on a general preset while tolerating an omitted, null, or empty payload
/// (the editor simply omits them; a stray empty array/string is not an error).
fn recipe_preset_field_is_set(object: &JsonObject, field: &str) -> bool {
    match object.get(field) {
        None | Some(Value::Null) => false,
        Some(Value::String(value)) => !value.trim().is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(_) => true,
    }
}

pub(crate) fn validate_recipe_preset_id(value: Option<&str>) -> Result<(), ApiError> {
    let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) else {
        return Err(ApiError::bad_request("Recipe preset id is required"));
    };
    let valid = value.chars().enumerate().all(|(index, character)| {
        character.is_ascii_lowercase()
            || character.is_ascii_digit()
            || (index > 0 && matches!(character, '_' | '-'))
    });
    if !valid {
        return Err(ApiError::bad_request(
            "Recipe preset id must use lowercase letters, numbers, dashes, or underscores",
        ));
    }
    Ok(())
}

pub(crate) fn validate_required_string_field(
    object: &JsonObject,
    field: &str,
    require: bool,
    message: &'static str,
) -> Result<(), ApiError> {
    match object.get(field).and_then(Value::as_str).map(str::trim) {
        Some(value) if !value.is_empty() => Ok(()),
        _ if require => Err(ApiError::bad_request(message)),
        _ => Ok(()),
    }
}

pub(crate) fn validate_recipe_preset_workflow(
    value: Option<&str>,
    require: bool,
) -> Result<(), ApiError> {
    match value {
        Some(
            "text_to_image" | "edit_image" | "image_to_video" | "text_to_video"
            | "first_last_frame" | "reference_to_video",
        ) => Ok(()),
        Some(_) => Err(ApiError::bad_request("Unsupported recipe preset workflow")),
        None if require => Err(ApiError::bad_request("Recipe preset workflow is required")),
        None => Ok(()),
    }
}

pub(crate) fn validate_recipe_preset_order(value: Option<&Value>) -> Result<(), ApiError> {
    if value.is_some_and(|value| !value.is_i64()) {
        return Err(ApiError::bad_request(
            "Recipe preset order must be an integer",
        ));
    }
    Ok(())
}

pub(crate) fn validate_recipe_preset_defaults(value: Option<&Value>) -> Result<(), ApiError> {
    let Some(defaults) = value else {
        return Ok(());
    };
    let object = defaults
        .as_object()
        .ok_or_else(|| ApiError::bad_request("Recipe preset defaults must be an object"))?;
    if let Some(resolution) = object.get("resolution").and_then(Value::as_str) {
        // The size BOUNDS depend on the preset's model, so [`validate_recipe_preset_resolution`]
        // applies them at finalize time, where the model catalog is in hand. Here only the shape.
        parse_recipe_preset_resolution(resolution)?;
    }
    // SW-6059: a Video Studio preset may carry the RefMod selections (with their per-RefMod
    // composition options) and the request-level composition. They are persisted only when the
    // engine's own types accept them, so a restored preset never holds a composition the render
    // would refuse.
    if let Some(selections) = object.get("refModIds").filter(|value| !value.is_null()) {
        if let Some(message) = sceneworks_core::options::ref_mods::raw_ref_mod_ids_error(selections)
        {
            return Err(ApiError::bad_request(format!("Recipe preset {message}")));
        }
        let selections: Vec<sceneworks_core::refmod::RefModSelection> =
            serde_json::from_value(selections.clone())
                .map_err(|error| ApiError::bad_request(error.to_string()))?;
        sceneworks_core::refmod::compose::request_entry_options(&selections)
            .map_err(|message| ApiError::bad_request(format!("Recipe preset {message}")))?;
    }
    sceneworks_core::refmod::compose::payload_composition(object)
        .map_err(|message| ApiError::bad_request(format!("Recipe preset {message}")))?;
    // The MiniMax-H3 reference sizing a Reference -> Video preset carries, by the same rules a
    // request is judged with.
    sceneworks_core::options::video_request::requested_reference_image_short_edge(object)
        .map_err(|message| ApiError::bad_request(format!("Recipe preset {message}")))?;
    // A preset's stored value (not a request's advanced map): the mode's own wire parse.
    if let Some(mode) = object
        .get("referenceImageResizeMode")
        .filter(|value| !value.is_null())
    {
        if mode
            .as_str()
            .and_then(sceneworks_core::options::video_request::ReferenceImageResizeMode::parse)
            .is_none()
        {
            return Err(ApiError::bad_request(format!(
                "Recipe preset referenceImageResizeMode must be one of \"match\", \"max\" or \
                 \"diffusers\", got {mode}"
            )));
        }
    }
    // `aspect` is the general-preset ratio (e.g. "16:9"); the studio snaps it to the
    // active model's nearest supported resolution at apply time. Stored as W:H with both
    // parts positive integers.
    if let Some(aspect) = object.get("aspect").and_then(Value::as_str) {
        let parts: Vec<&str> = aspect.split(':').collect();
        let valid = parts.len() == 2
            && parts.iter().all(|part| {
                !part.is_empty()
                    && part.chars().all(|character| character.is_ascii_digit())
                    && part.parse::<u32>().map(|value| value > 0).unwrap_or(false)
            });
        if !valid {
            return Err(ApiError::bad_request(
                "Recipe preset aspect must be a ratio like \"16:9\"",
            ));
        }
    }
    if let Some(count) = object.get("count").and_then(Value::as_u64) {
        if !(1..=8).contains(&count) {
            return Err(ApiError::bad_request(
                "Recipe preset count must be between 1 and 8",
            ));
        }
    }
    // Studio "Save as Preset" snapshots carry generation knobs in defaults. Each
    // is range-checked only when present and numeric; non-numeric values are left
    // to forward-compat (never panics), and non-finite or out-of-range values are
    // rejected so a malformed payload can't be persisted.
    if let Some(steps) = recipe_preset_default_number(object, "steps") {
        if steps.fract() != 0.0 || !(1.0..=200.0).contains(&steps) {
            return Err(ApiError::bad_request(
                "Recipe preset steps must be a whole number between 1 and 200",
            ));
        }
    }
    for key in ["guidanceScale", "trueCfgScale", "schedulerShift"] {
        let Some(value) = object.get(key).filter(|value| !value.is_null()) else {
            continue;
        };
        if value.as_str().is_some_and(|text| text.trim().is_empty()) {
            continue;
        }
        let number = value
            .as_f64()
            .or_else(|| value.as_str()?.trim().parse().ok());
        let valid = number.is_some_and(|number| {
            number.is_finite()
                && (number as f32).is_finite()
                && (key != "schedulerShift" || (number as f32) > 0.0)
        });
        if !valid {
            return Err(ApiError::bad_request(format!(
                "Recipe preset {key} must be a finite native float{}",
                if key == "schedulerShift" { " > 0" } else { "" }
            )));
        }
    }
    for (key, min, max) in RECIPE_PRESET_DEFAULT_RANGES {
        if let Some(number) = recipe_preset_default_number(object, key) {
            if number < *min || number > *max {
                return Err(ApiError::bad_request(format!(
                    "Recipe preset {key} must be between {min} and {max}"
                )));
            }
        }
    }
    Ok(())
}

/// A preset is a reusable recipe, not a replay: its RefMods name a catalog id, and the API pins
/// whatever file that id resolves to when a job is submitted. A pin authored into a preset (API or
/// MCP) is dropped so a later re-created RefMod is not refused as stale (SW-6059), and so are the
/// name and latent digest an accepted request records beside it (SW-7369).
pub(crate) fn strip_recipe_preset_ref_mod_pins(object: &mut JsonObject) {
    if let Some(Value::Array(entries)) = object
        .get_mut("defaults")
        .and_then(Value::as_object_mut)
        .and_then(|defaults| defaults.get_mut("refModIds"))
    {
        for entry in entries.iter_mut().filter_map(Value::as_object_mut) {
            for recorded in ["artifactSha256", "name", "latentSha256"] {
                entry.remove(recorded);
            }
        }
    }
}

// Numeric generation knobs a studio snapshot may store in `defaults`, with the
// inclusive range each must fall in. Ranges are deliberately generous so valid
// model-specific values are never rejected — they only catch clearly bad input.
const RECIPE_PRESET_DEFAULT_RANGES: &[(&str, f64, f64)] = &[
    ("ipAdapterScale", 0.0, 2.0),
    ("controlnetScale", 0.0, 4.0),
    ("upscaleFactor", 1.0, 8.0),
    ("duration", 1.0, 120.0),
    ("fps", 1.0, 240.0),
    ("videoCfgGuidanceScale", 0.0, 60.0),
    ("videoStgGuidanceScale", 0.0, 60.0),
    ("videoRescaleScale", 0.0, 10.0),
];

// Read a defaults knob as a finite f64 whether stored as a JSON number or a
// numeric string (older studio snapshots stringified text inputs). Returns None
// for absent, non-numeric, or non-finite values so callers simply skip them.
fn recipe_preset_default_number(object: &JsonObject, key: &str) -> Option<f64> {
    let value = object.get(key)?;
    let number = value.as_f64().or_else(|| {
        value
            .as_str()
            .and_then(|text| text.trim().parse::<f64>().ok())
    })?;
    number.is_finite().then_some(number)
}

/// A preset's `defaults.resolution` against the size bounds its model generates at.
///
/// An image model that declares a size envelope (`limits.minDimension` / `maxDimension`, e.g.
/// MiniMax-H3-Image's 16..=6272) is judged by [`sceneworks_core::image_limits::image_dimension_error`],
/// the same function image generation calls, so a preset can be saved at every size the model can
/// actually render and the two cannot drift. Every other model, and a general preset with no model,
/// keeps the blanket 256..=[`MAX_IMAGE_DIMENSION`] bound.
pub(crate) fn validate_recipe_preset_resolution(
    models: &[Value],
    preset: &Value,
) -> Result<(), ApiError> {
    let Some(resolution) = preset
        .get("defaults")
        .and_then(|defaults| defaults.get("resolution"))
        .and_then(Value::as_str)
    else {
        return Ok(());
    };
    let (width, height) = parse_recipe_preset_resolution(resolution)?;
    let model_id = preset.get("model").and_then(Value::as_str);
    let image_entry = model_id.and_then(|id| {
        models
            .iter()
            .find(|model| model.get("id").and_then(Value::as_str) == Some(id))
            .filter(|model| model.get("type").and_then(Value::as_str) == Some("image"))
            .and_then(Value::as_object)
            .map(|entry| (id, entry))
    });
    if let Some((id, entry)) = image_entry {
        return match sceneworks_core::image_limits::image_dimension_error(
            id,
            width,
            height,
            entry,
            256,
            MAX_IMAGE_DIMENSION,
        ) {
            Some(message) => Err(ApiError::bad_request(message)),
            None => Ok(()),
        };
    }
    validate_dimension(width, "width", MAX_IMAGE_DIMENSION)?;
    validate_dimension(height, "height", MAX_IMAGE_DIMENSION)
}

pub(crate) fn validate_recipe_preset_pag(models: &[Value], preset: &Value) -> Result<(), ApiError> {
    let Some(pag) = preset
        .get("defaults")
        .and_then(|defaults| defaults.get("pag"))
        .filter(|value| !value.is_null())
    else {
        return Ok(());
    };
    let Some(model_id) = preset.get("model").and_then(Value::as_str) else {
        return Ok(());
    };
    if let Some(entry) = models
        .iter()
        .find(|model| model.get("id").and_then(Value::as_str) == Some(model_id))
        .and_then(Value::as_object)
    {
        sceneworks_core::options::pag::validate_pag_value_for_model(model_id, pag, entry)
            .map_err(|error| ApiError::bad_request(format!("Recipe preset {}", error.detail)))?;
    }
    Ok(())
}

fn validate_recipe_preset_nag(
    models: &[Value],
    attached_loras: &[Value],
    preset: &Value,
) -> Result<(), ApiError> {
    let Some(defaults) = preset.get("defaults").and_then(Value::as_object) else {
        return Ok(());
    };
    if defaults.get("nag").is_none_or(Value::is_null) {
        return Ok(());
    }
    let Some(model_id) = preset.get("model").and_then(Value::as_str) else {
        return Ok(());
    };
    {
        let empty = JsonObject::new();
        let entry = models
            .iter()
            .find(|model| model.get("id").and_then(Value::as_str) == Some(model_id))
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let payload = json!({
            "model": model_id,
            // A video preset validates against its own mode's declared capability (`nagModes`).
            "mode": preset
                .get("workflow")
                .and_then(Value::as_str)
                .or_else(|| defaults.get("mode").and_then(Value::as_str))
                .unwrap_or("text_to_image"),
            "loras": attached_loras
        });
        sceneworks_core::options::nag::requested_nag(
            model_id,
            payload.as_object().expect("object"),
            defaults,
            entry,
        )
        .map_err(|error| ApiError::bad_request(format!("Recipe preset {}", error.detail)))?;
    }
    Ok(())
}

pub(crate) fn validate_recipe_preset_model_workflow(
    models: &[Value],
    preset: &Value,
) -> Result<(), ApiError> {
    let Some(model_id) = preset.get("model").and_then(Value::as_str) else {
        return Ok(());
    };
    let Some(workflow) = preset.get("workflow").and_then(Value::as_str) else {
        return Ok(());
    };
    let model = models
        .iter()
        .find(|model| model.get("id").and_then(Value::as_str) == Some(model_id))
        .ok_or_else(|| {
            ApiError::bad_request(format!("Recipe preset model not found: {model_id}"))
        })?;
    let capabilities = model
        .get("capabilities")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if capabilities
        .iter()
        .filter_map(Value::as_str)
        .any(|capability| capability == workflow)
    {
        Ok(())
    } else {
        Err(ApiError::bad_request(format!(
            "Model {model_id} does not support workflow {workflow}"
        )))
    }
}

fn validate_recipe_preset_lora_compatibility(
    models: &[Value],
    loras: &[Value],
    preset: &Value,
) -> Result<Vec<Value>, ApiError> {
    let Some(model_id) = preset.get("model").and_then(Value::as_str) else {
        return Ok(Vec::new());
    };
    validate_lora_specs_for_model(
        models,
        loras,
        model_id,
        &recipe_preset_loras(preset),
        false,
        "Recipe preset LoRA",
    )
}

pub(crate) fn validate_recipe_preset_prompt(value: Option<&Value>) -> Result<(), ApiError> {
    if value.is_some_and(|value| !value.is_object()) {
        return Err(ApiError::bad_request(
            "Recipe preset prompt must be an object",
        ));
    }
    Ok(())
}

pub(crate) fn normalize_recipe_preset_loras(object: &mut JsonObject) -> Result<(), ApiError> {
    if !object.contains_key("loras") {
        if let Some(loras) = object.remove("builtInLoras") {
            object.insert("loras".to_owned(), loras);
        }
    } else {
        object.remove("builtInLoras");
    }
    let Some(loras) = object.get_mut("loras") else {
        return Ok(());
    };
    let items = loras
        .as_array_mut()
        .ok_or_else(|| ApiError::bad_request("Recipe preset loras must be an array"))?;
    if items.len() > sceneworks_core::lora_family::MAX_JOB_LORAS {
        return Err(ApiError::bad_request(format!(
            "Recipe presets can include at most {} LoRAs",
            sceneworks_core::lora_family::MAX_JOB_LORAS
        )));
    }
    for item in items {
        if let Some(id) = item.as_str().map(str::to_owned) {
            *item = json!({ "id": id });
        }
        let object = item
            .as_object()
            .ok_or_else(|| ApiError::bad_request("Recipe preset LoRA must be an object"))?;
        validate_recipe_preset_id(object.get("id").and_then(Value::as_str))?;
        if let Some(lora_id) = object.get("loraId").and_then(Value::as_str) {
            validate_recipe_preset_id(Some(lora_id))?;
        }
        if object
            .get("compatibility")
            .is_some_and(|value| !value.is_object())
        {
            return Err(ApiError::bad_request(
                "Recipe preset LoRA compatibility must be an object",
            ));
        }
        if let Some(weight) = object.get("weight").and_then(Value::as_f64) {
            if !(-2.0..=2.0).contains(&weight) {
                return Err(ApiError::bad_request(
                    "Recipe preset LoRA weight must be between -2 and 2",
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn preset_prompt(prompt: &str, preset: &Value) -> String {
    let fragments = preset.get("prompt").and_then(Value::as_object);
    [
        fragments
            .and_then(|value| value.get("prefix"))
            .and_then(Value::as_str),
        Some(prompt),
        fragments
            .and_then(|value| value.get("suffix"))
            .and_then(Value::as_str),
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .filter(|value| !value.is_empty())
    .collect::<Vec<_>>()
    .join(", ")
}

pub(crate) fn preset_lora_id(preset_lora: &Value) -> Option<&str> {
    preset_lora
        .as_str()
        .or_else(|| preset_lora.get("id").and_then(Value::as_str))
}

/// The apply weight a LoRA starts at when nothing explicit is recorded for it — ONE neutral 1.0
/// for every family. There is deliberately no per-family table: the sole exception used to be
/// krea-2 at 1.5 (sc-7579 / sc-7932 — Krea 2's distilled, CFG-free Turbo attenuates Raw-trained
/// LoRAs), which overshot in practice and landed fresh picks over-applied. A model that genuinely
/// wants a different starting point should ship `defaultWeight` on its LoRA manifest entry rather
/// than reintroduce a family branch here.
///
/// ⚠️ Mirrors the web `DEFAULT_LORA_WEIGHT` (`apps/web/src/presetUtils.js`) and MUST stay in
/// lockstep with it: this is the weight a preset actually APPLIES, while the web constant is the
/// weight the studio SHOWS on the slider. A divergence means a run silently uses a scale the user
/// never picked.
pub(crate) const DEFAULT_LORA_WEIGHT: f64 = 1.0;

pub(crate) fn preset_lora_weight(lora: &Value, preset_lora: &Value) -> f64 {
    preset_lora
        .get("weight")
        .and_then(Value::as_f64)
        .or_else(|| lora.get("defaultWeight").and_then(Value::as_f64))
        .or_else(|| lora.get("weight").and_then(Value::as_f64))
        .unwrap_or(DEFAULT_LORA_WEIGHT)
}

pub(crate) fn serialize_preset_lora(lora: &Value, preset_lora: &Value, lora_id: &str) -> Value {
    json!({
        "id": lora_id,
        "name": lora.get("name").and_then(Value::as_str).unwrap_or(lora_id),
        "scope": lora.get("scope").and_then(Value::as_str).unwrap_or("builtin"),
        "weight": preset_lora_weight(lora, preset_lora),
        "family": lora.get("family").cloned().unwrap_or(Value::Null),
        "families": lora.get("families").cloned().unwrap_or(Value::Null),
        "compatibleFamilies": lora.get("compatibleFamilies").cloned().unwrap_or(Value::Null),
        "modelFamilies": lora.get("modelFamilies").cloned().unwrap_or(Value::Null),
        "triggerWords": lora.get("triggerWords").cloned().unwrap_or_else(|| Value::Array(Vec::new())),
        "compatibility": lora.get("compatibility").cloned().unwrap_or_else(|| Value::Object(JsonObject::new())),
        "icLora": lora.get("icLora").cloned().unwrap_or(Value::Bool(false)),
        "conditioningRole": lora.get("conditioningRole").cloned().unwrap_or(Value::Null),
        // Sampling-regime role (`accelerator`, sc-13882) — round-tripped alongside `conditioningRole`
        // so a preset-managed accelerator LoRA switches Krea 2 Raw to the turbo regime (epic 13879 S3).
        "role": lora.get("role").cloned().unwrap_or(Value::Null),
        "installedPath": lora.get("installedPath").cloned().unwrap_or(Value::Null),
        // Carry the declared adapter filename(s) so the worker loads the record's final
        // adapter from its folder rather than an arbitrary sibling — e.g. a trained
        // LoRA's `<stem>.safetensors` over a `<stem>-stepNNN` checkpoint (sc-10221).
        "files": lora.get("files").cloned().unwrap_or(Value::Null),
        "source": lora.get("source").cloned().unwrap_or(Value::Null),
        "presetManaged": true
    })
}

pub(crate) fn slugify_preset_id(value: &str) -> String {
    let id = slugify_lora_id(value);
    if id == "lora" {
        "preset".to_owned()
    } else {
        id
    }
}

pub(crate) fn next_duplicate_preset_id(entries: &[Value], base_id: &str) -> String {
    let base_id = base_id.trim().trim_end_matches("_copy");
    let mut candidate = format!("{base_id}_copy");
    // At most entries.len() distinct candidates can already be occupied.
    for index in 2..=entries.len().saturating_add(1) {
        if !preset_id_exists(entries, &candidate) {
            break;
        }
        candidate = format!("{base_id}_copy_{index}");
    }
    candidate
}

pub(crate) fn preset_id_exists(entries: &[Value], id: &str) -> bool {
    entries
        .iter()
        .any(|entry| entry.get("id").and_then(Value::as_str) == Some(id))
}

pub(crate) fn next_duplicate_preset_name(entries: &[Value], base_name: &str) -> String {
    let mut candidate = format!("{base_name} Copy");
    for index in 2..=entries.len().saturating_add(1) {
        if !preset_name_exists(entries, &candidate) {
            break;
        }
        candidate = format!("{base_name} Copy {index}");
    }
    candidate
}

pub(crate) fn preset_name_exists(entries: &[Value], name: &str) -> bool {
    entries
        .iter()
        .any(|entry| entry.get("name").and_then(Value::as_str) == Some(name))
}

// -- Recipe preset usage side store (sc-10520) ------------------------------------
//
// `lastUsedAt` is persisted in a dedicated `recipe-preset-usage.json` keyed by preset
// id, NOT in the preset manifests, for two reasons: builtin presets are read-only so
// their usage can't live in `builtin.recipe-presets.jsonc`, and rewriting a JSONC
// manifest on the generate hot path is too costly. The store is overlaid onto the
// catalog on read (see `recipe_preset_catalog_with`) so every scope can surface it.

pub(crate) fn recipe_preset_usage_path(state: &AppState) -> PathBuf {
    state
        .settings
        .config_dir
        .join("manifests")
        .join("recipe-preset-usage.json")
}

/// Load the usage side store as an id → RFC3339 map. Best-effort: a missing or malformed
/// store yields an empty map so a usage-store problem can never fail a catalog read.
pub(crate) async fn load_recipe_preset_usage(state: &AppState) -> JsonObject {
    let path = recipe_preset_usage_path(state);
    let Ok(payload) = tokio::fs::read_to_string(&path).await else {
        return JsonObject::new();
    };
    serde_json::from_str::<Value>(&payload)
        .ok()
        .as_ref()
        .and_then(|value| value.get("lastUsed"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

/// Record `preset_id` as used at the current instant in the usage side store. Best-effort:
/// serialized by the shared manifest lock (in-process mutex + cross-process advisory lock)
/// so concurrent job submits don't clobber one another, but any failure is logged and
/// swallowed rather than failing the job the user actually asked for.
pub(crate) async fn stamp_recipe_preset_used(state: &AppState, preset_id: &str) {
    if let Err(error) = stamp_recipe_preset_used_inner(state, preset_id).await {
        tracing::warn!(
            preset_id,
            error = %error.detail,
            "failed to stamp recipe preset lastUsedAt"
        );
    }
}

async fn stamp_recipe_preset_used_inner(state: &AppState, preset_id: &str) -> Result<(), ApiError> {
    let path = recipe_preset_usage_path(state);
    let lock = manifest_write_lock(state, &path);
    let _guard = lock.lock().await;
    let _file_lock = acquire_manifest_file_lock(&path).await?;
    let mut root = match tokio::fs::read_to_string(&path).await {
        Ok(payload) => serde_json::from_str::<Value>(&payload)
            .ok()
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => JsonObject::new(),
        Err(error) => {
            return Err(ApiError::internal(format!(
                "Failed to read preset usage store {}: {error}",
                path.display()
            )))
        }
    };
    let last_used = root
        .entry("lastUsed".to_owned())
        .or_insert_with(|| Value::Object(JsonObject::new()));
    if !last_used.is_object() {
        *last_used = Value::Object(JsonObject::new());
    }
    if let Some(map) = last_used.as_object_mut() {
        map.insert(preset_id.to_owned(), Value::String(now_rfc3339()));
    }
    root.entry("schemaVersion".to_owned())
        .or_insert_with(|| json!(1));
    let payload = serde_json::to_string_pretty(&Value::Object(root)).map_err(|error| {
        ApiError::internal(format!("Failed to encode preset usage store: {error}"))
    })?;
    write_manifest_atomic(&path, &format!("{payload}\n")).await
}

#[cfg(test)]
mod pag_preset_tests {
    use super::*;

    #[test]
    fn nag_preset_uses_catalog_adapter_role_and_preserves_authored_guidance() {
        let model = json!({
            "id":"krea_2_raw", "family":"krea_2", "capabilities":["text_to_image"],
            "loraCompatibility":{"families":["krea_2"],"types":["acceleration","style"]},
            "nag":{"defaultGuidance":3.5,"cfgOffGuidance":0,"workspace":{
                "hiddenSize":8,"intermediateSize":16,"textEmbeddingWidth":8,
                "maxTextTokens":8,"maxEditTextTokens":16,"activationElementBytes":4,"imagePatchEdge":16
            }}
        });
        let catalog = [
            json!({"id":"speed","family":"krea_2","role":"accelerator","installState":"installed"}),
            json!({"id":"style","family":"krea_2","installState":"installed"}),
        ];
        let write = |preset, require_all| {
            recipe_preset_finalize_for_write(
                preset,
                "global",
                require_all,
                std::slice::from_ref(&model),
                &catalog,
            )
        };
        let mut preset = json!({
            "id":"portrait","name":"Portrait","model":"krea_2_raw","workflow":"text_to_image",
            "loras":[{"id":"speed","weight":0.8}],"defaults":{"nag":{"negativePrompt":"glasses"}}
        });
        let saved =
            write(preset.clone(), true).expect("blank guidance follows the catalog accelerator");
        assert_eq!(saved["loras"], preset["loras"]);
        assert!(saved["defaults"].get("guidanceScale").is_none());
        preset["loras"] = json!([{"id":"style","weight":0.8,"role":"accelerator"}]);
        let error = write(preset.clone(), false)
            .expect_err("a client-authored role cannot switch raw sampling");
        assert!(error.detail.contains("CFG"), "{}", error.detail);
        preset["defaults"]["guidanceScale"] = json!(0);
        let updated =
            write(preset, false).expect("explicit CFG off works with the ordinary adapter");
        assert_eq!(updated["defaults"]["guidanceScale"], 0);
    }

    #[test]
    fn accelerated_moss_preset_with_nag_and_blank_guidance_saves() {
        let model = json!({
            "id":"moss_image_sft", "family":"moss_image", "capabilities":["text_to_image","edit_image"],
            "nag":{"defaultGuidance":3,"cfgOffGuidance":1,"workspace":{
                "hiddenSize":8,"intermediateSize":16,"textEmbeddingWidth":8,
                "maxTextTokens":8,"maxEditTextTokens":16,"activationElementBytes":4,"imagePatchEdge":16
            }}
        });
        let write = |preset| {
            recipe_preset_finalize_for_write(
                preset,
                "global",
                true,
                std::slice::from_ref(&model),
                &[],
            )
        };
        for workflow in ["edit_image", "text_to_image"] {
            // The 8-step LoRA runs CFG 1 when the preset sets no guidance, so NAG is valid beside it.
            let mut preset = json!({
                "id":"turbo_nag","name":"Turbo NAG","model":"moss_image_sft","workflow":workflow,
                "defaults":{"mode":workflow,"nag":{"negativePrompt":"blur"},
                    "mossImage":{"acceleration":"turbo8_bf16"}}
            });
            let saved = write(preset.clone()).expect("blank guidance under turbo8 is CFG off");
            assert!(saved["defaults"].get("guidanceScale").is_none());
            preset["defaults"]["mossImage"]["acceleration"] = json!("off");
            let error = write(preset).expect_err("ordinary MOSS keeps its CFG 3 default");
            assert!(error.detail.contains("CFG"), "{}", error.detail);
        }
    }

    #[test]
    fn model_preset_normalizes_valid_pag_and_rejects_general_or_malformed_pag() {
        let normalized = normalize_recipe_preset_for_write(
            json!({
                "id": "flux2_pag_sharp",
                "name": "FLUX.2 Sharp PAG",
                "model": "flux2_dev",
                "workflow": "text_to_image",
                "defaults": {
                    "steps": 28,
                    "pag": {
                        "scale": 1.5,
                        "layers": [2, 5],
                        "start": 0.1,
                        "stop": 0.9,
                        "adaptive_scale": 0.25
                    }
                }
            }),
            "global",
            true,
        )
        .expect("valid model preset with defaults.pag");
        assert_eq!(
            normalized["defaults"]["pag"],
            json!({
                "scale": 1.5,
                "layers": [2, 5],
                "start": 0.1,
                "stop": 0.9,
                "adaptiveScale": 0.25
            })
        );

        let general_err = normalize_recipe_preset_for_write(
            json!({
                "id": "general_pag",
                "kind": "general",
                "name": "General PAG",
                "defaults": { "pag": { "scale": 1.5 } }
            }),
            "global",
            true,
        )
        .expect_err("general preset must refuse defaults.pag");
        assert!(
            general_err
                .detail
                .contains("General recipe presets cannot set defaults.pag"),
            "{}",
            general_err.detail
        );

        for invalid in [
            json!({ "scale": -1.0 }),
            json!({ "scale": 1.5, "start": 0.9, "stop": 0.2 }),
            json!({ "scale": 1.5, "unknownField": true }),
        ] {
            let err = normalize_recipe_preset_for_write(
                json!({
                    "id": "bad_pag",
                    "name": "Bad PAG",
                    "model": "flux2_dev",
                    "workflow": "text_to_image",
                    "defaults": { "pag": invalid }
                }),
                "global",
                true,
            )
            .expect_err("malformed defaults.pag must fail");
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn validate_recipe_preset_pag_enforces_model_capability_and_block_bounds() {
        let flux2_spec = sceneworks_core::registry::builtin_model_spec("flux2_dev")
            .expect("flux2_dev spec")
            .project(None);
        let sdxl_spec = sceneworks_core::registry::builtin_model_spec("sdxl")
            .expect("sdxl spec")
            .project(None);
        let models = vec![flux2_spec, sdxl_spec];

        validate_recipe_preset_pag(
            &models,
            &json!({
                "model": "flux2_dev",
                "defaults": { "pag": { "scale": 1.5, "layers": [0, 55] } }
            }),
        )
        .expect("layers within 0..56 succeed");

        let out_of_bounds = validate_recipe_preset_pag(
            &models,
            &json!({
                "model": "flux2_dev",
                "defaults": { "pag": { "scale": 1.5, "layers": [56] } }
            }),
        )
        .expect_err("layer 56 must fail on 56-block flux2_dev");
        assert!(
            out_of_bounds.detail.contains("pag.layers"),
            "{}",
            out_of_bounds.detail
        );

        let unsupported = validate_recipe_preset_pag(
            &models,
            &json!({
                "model": "sdxl",
                "defaults": { "pag": { "scale": 1.5 } }
            }),
        )
        .expect_err("sdxl does not support PAG");
        assert!(
            unsupported
                .detail
                .contains("sdxl does not support Perturbed-Attention Guidance"),
            "{}",
            unsupported.detail
        );
    }
}
