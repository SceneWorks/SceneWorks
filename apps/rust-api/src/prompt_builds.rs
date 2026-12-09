// Saved Prompt Builder builds (SW-7477, feature SW-F401 E20).
//
// A saved build is a named copy of the Prompt Builder's build: its selections, hand-edited step
// text, subject variant, pins and category states, so a pinned character can be reused across
// sessions. It is listed and managed (renamed, deleted) in the Preset Manager beside the recipe
// presets, and loaded back from the builder.
//
// It is a sibling of a prompt batch rather than a recipe preset: a recipe preset is a generation
// setup (model, workflow, LoRAs) that every studio's preset picker offers, and a saved build is
// none of those. Storage reuses the shared manifest-entity CRUD (`manifest_entity.rs`) in one
// GLOBAL manifest, `user.prompt-builds.jsonc`: a build holds catalog ids and text, nothing that
// belongs to a project, and E20's point is reuse across sessions. DELETE archives, like the other
// manifest entities. The server gives each build a random id, so ids never collide. Names are
// unique among live builds, compared trimmed and ignoring letter case; a deleted build's name is
// free again.
//
// The server checks the build's SHAPE (the types the web's `normalizeBuild` reads) and bounds its
// size. It does not check ids against the catalog: catalogs change between versions, and the web
// reports the picks a newer catalog no longer has when it loads the build.

use super::manifest_entity::{
    delete_manifest_entry, filter_manifest_catalog, find_manifest_entry, manifest_entry_archived,
    manifest_location_if_present, ManifestWriteLocation,
};
use super::recipe_presets::validate_required_string_field;
use super::*;

const MANIFEST_FIELD: &str = "builds";
const MANIFEST_FILE: &str = "user.prompt-builds.jsonc";
const SCOPE: &str = "global";

/// The build format version the web writes (`PROMPT_BUILD_VERSION` in
/// `apps/web/src/screens/promptBuilder/buildState.js`).
const PROMPT_BUILD_VERSION: u64 = 1;
/// Serialized bytes allowed for one saved build's `build` object.
pub(crate) const MAX_PROMPT_BUILD_BYTES: usize = 64 * 1024;
/// Longest saved-build name, in characters.
const MAX_PROMPT_BUILD_NAME_CHARS: usize = 120;
/// Roulette category states a build may store (`CATEGORY_STATES` in buildState.js).
const CATEGORY_STATES: [&str; 3] = ["roll", "pinned", "off"];

#[derive(Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PromptBuildsQuery {
    pub(crate) include_archived: Option<bool>,
    pub(crate) scope: Option<String>,
}

pub(crate) async fn list_prompt_builds(
    State(state): State<AppState>,
    Query(query): Query<PromptBuildsQuery>,
) -> Result<Json<Vec<Value>>, ApiError> {
    validate_prompt_build_query(&query)?;
    let builds = prompt_build_catalog(&state).await?;
    let builds = filter_manifest_catalog(
        builds,
        query.include_archived.unwrap_or(false),
        query.scope.as_deref(),
        |_| true,
    );
    Ok(Json(builds))
}

pub(crate) async fn get_prompt_build(
    State(state): State<AppState>,
    Path(build_id): Path<String>,
    Query(query): Query<PromptBuildsQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_prompt_build_query(&query)?;
    let catalog = prompt_build_catalog(&state).await?;
    let build = find_manifest_entry(
        catalog,
        &build_id,
        query.scope.as_deref(),
        query.include_archived.unwrap_or(false),
        prompt_build_not_found,
    )?;
    Ok(Json(build))
}

pub(crate) async fn create_prompt_build(
    State(state): State<AppState>,
    Query(query): Query<PromptBuildsQuery>,
    ApiJson(payload): ApiJson<Value>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    validate_prompt_build_query(&query)?;
    let mut entry = prompt_build_from_payload(payload)?;
    strip_prompt_build_write_context(&mut entry);
    let object = entry
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("Saved build must be an object"))?;
    // The server names every build. An id derived from the name collides after a rename ("Hero"
    // renamed, then a new "Hero"), between names that slug alike ("Hero!" and "hero"), and for
    // every name without Latin letters.
    object.insert(
        "id".to_owned(),
        Value::String(format!("build_{}", uuid::Uuid::new_v4().simple())),
    );
    let timestamp = now_rfc3339();
    object.insert("createdAt".to_owned(), Value::String(timestamp.clone()));
    object.insert("updatedAt".to_owned(), Value::String(timestamp));
    let entry = mutate_manifest_entries(
        &state,
        &prompt_build_manifest_path(&state),
        MANIFEST_FIELD,
        move |mut entries| {
            let entry = normalize_prompt_build_for_write(entry, SCOPE, true)?;
            refuse_live_name_conflict(&entries, &entry, None)?;
            entries.push(entry.clone());
            Ok((entries, entry))
        },
    )
    .await?;
    Ok((StatusCode::CREATED, Json(entry)))
}

/// PATCH renames (`name`) and/or replaces the whole `build`.
pub(crate) async fn update_prompt_build(
    State(state): State<AppState>,
    Path(build_id): Path<String>,
    Query(query): Query<PromptBuildsQuery>,
    ApiJson(payload): ApiJson<Value>,
) -> Result<Json<Value>, ApiError> {
    validate_prompt_build_query(&query)?;
    let mut patch = prompt_build_from_payload(payload)?;
    strip_prompt_build_write_context(&mut patch);
    if let Some(object) = patch.as_object_mut() {
        object.remove("id");
        object.remove("createdAt");
    }
    let location = prompt_build_write_location(&state, &build_id).await?;
    let scope = location.scope;
    let entry = mutate_manifest_entries(
        &state,
        &location.manifest_path,
        MANIFEST_FIELD,
        move |mut entries| {
            let Some(index) = entries
                .iter()
                .position(|entry| entry.get("id").and_then(Value::as_str) == Some(&build_id))
            else {
                return Err(prompt_build_not_found());
            };
            let mut entry = entries[index].clone();
            merge_object(&mut entry, patch);
            if let Some(object) = entry.as_object_mut() {
                object.insert("updatedAt".to_owned(), Value::String(now_rfc3339()));
            }
            let entry = normalize_prompt_build_for_write(entry, &scope, false)?;
            refuse_live_name_conflict(&entries, &entry, Some(index))?;
            entries[index] = entry.clone();
            Ok((entries, entry))
        },
    )
    .await?;
    Ok(Json(entry))
}

/// The name a build is compared by: trimmed and case-folded.
fn prompt_build_name_key(entry: &Value) -> Option<String> {
    entry
        .get("name")
        .and_then(Value::as_str)
        .map(|name| name.trim().to_lowercase())
}

/// Refuses `entry` when another live (not archived) build already has its name. `own_index` is
/// the stored position of the build being renamed, which never conflicts with itself.
fn refuse_live_name_conflict(
    entries: &[Value],
    entry: &Value,
    own_index: Option<usize>,
) -> Result<(), ApiError> {
    if manifest_entry_archived(entry) {
        return Ok(());
    }
    let Some(name) = prompt_build_name_key(entry) else {
        return Ok(());
    };
    let taken = entries.iter().enumerate().any(|(index, existing)| {
        Some(index) != own_index
            && !manifest_entry_archived(existing)
            && prompt_build_name_key(existing).as_deref() == Some(name.as_str())
    });
    if taken {
        return Err(ApiError::bad_request(
            "Another saved build already has this name (letter case is ignored); choose a different name",
        ));
    }
    Ok(())
}

pub(crate) async fn delete_prompt_build(
    State(state): State<AppState>,
    Path(build_id): Path<String>,
    Query(query): Query<PromptBuildsQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_prompt_build_query(&query)?;
    let location = prompt_build_write_location(&state, &build_id).await?;
    let entry = delete_manifest_entry(
        &state,
        &location.manifest_path,
        MANIFEST_FIELD,
        &build_id,
        &location.scope,
        prompt_build_not_found,
        normalize_prompt_build_for_write,
    )
    .await?;
    Ok(Json(entry))
}

fn prompt_build_manifest_path(state: &AppState) -> PathBuf {
    state
        .settings
        .config_dir
        .join("manifests")
        .join(MANIFEST_FILE)
}

async fn prompt_build_catalog(state: &AppState) -> Result<Vec<Value>, ApiError> {
    let manifest = prompt_build_manifest_path(state);
    let mut builds = load_manifest_entries(state, &manifest, MANIFEST_FIELD)
        .await?
        .into_iter()
        .map(|entry| normalize_prompt_build_entry(entry, &manifest))
        .collect::<Result<Vec<_>, _>>()?;
    builds.sort_by_key(|entry| {
        entry
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_lowercase()
    });
    Ok(builds)
}

fn normalize_prompt_build_entry(
    mut entry: Value,
    manifest_path: &FsPath,
) -> Result<Value, ApiError> {
    let object = entry
        .as_object_mut()
        .ok_or_else(|| ApiError::internal("Saved build manifest entry must be an object"))?;
    object
        .entry("scope".to_owned())
        .or_insert_with(|| Value::String(SCOPE.to_owned()));
    object.insert(
        "manifestPath".to_owned(),
        Value::String(manifest_path.display().to_string()),
    );
    Ok(entry)
}

fn prompt_build_from_payload(payload: Value) -> Result<Value, ApiError> {
    match payload {
        Value::Null => Ok(Value::Object(JsonObject::new())),
        Value::Object(_) => Ok(payload),
        _ => Err(ApiError::bad_request(
            "Saved build payload must be an object",
        )),
    }
}

fn strip_prompt_build_write_context(payload: &mut Value) {
    if let Some(object) = payload.as_object_mut() {
        object.remove("projectId");
        object.remove("scope");
        object.remove("manifestPath");
        object.remove("archived");
    }
}

fn validate_prompt_build_query(query: &PromptBuildsQuery) -> Result<(), ApiError> {
    match query.scope.as_deref() {
        None | Some(SCOPE) => Ok(()),
        Some(_) => Err(ApiError::bad_request(
            "Saved builds are global; scope must be global",
        )),
    }
}

fn prompt_build_not_found() -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        detail: "Saved build not found".to_owned(),
        context: None,
        code: None,
    }
}

async fn prompt_build_write_location(
    state: &AppState,
    build_id: &str,
) -> Result<ManifestWriteLocation, ApiError> {
    manifest_location_if_present(
        state,
        build_id,
        SCOPE,
        MANIFEST_FIELD,
        prompt_build_manifest_path(state),
        prompt_build_not_found,
    )
    .await
}

fn normalize_prompt_build_for_write(
    mut entry: Value,
    scope: &str,
    require_all: bool,
) -> Result<Value, ApiError> {
    let object = entry
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("Saved build must be an object"))?;
    object.insert("scope".to_owned(), Value::String(scope.to_owned()));
    validate_prompt_build_id(object.get("id").and_then(Value::as_str))?;
    validate_required_string_field(object, "name", require_all, "Saved build name is required")?;
    if let Some(name) = object.get("name") {
        let name = name
            .as_str()
            .ok_or_else(|| ApiError::bad_request("Saved build name must be a string"))?
            .trim()
            .to_owned();
        if name.is_empty() {
            return Err(ApiError::bad_request("Saved build name is required"));
        }
        if name.chars().count() > MAX_PROMPT_BUILD_NAME_CHARS {
            return Err(ApiError::bad_request(format!(
                "Saved build name must be at most {MAX_PROMPT_BUILD_NAME_CHARS} characters"
            )));
        }
        object.insert("name".to_owned(), Value::String(name));
    }
    match object.get("build") {
        Some(build) => validate_prompt_build_shape(build)?,
        None if require_all => return Err(ApiError::bad_request("Saved build requires a build")),
        None => {}
    }
    Ok(entry)
}

fn validate_prompt_build_id(value: Option<&str>) -> Result<(), ApiError> {
    let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) else {
        return Err(ApiError::bad_request("Saved build id is required"));
    };
    let valid = value.len() <= 128
        && value.chars().enumerate().all(|(index, character)| {
            character.is_ascii_lowercase()
                || character.is_ascii_digit()
                || (index > 0 && matches!(character, '_' | '-'))
        });
    if !valid {
        return Err(ApiError::bad_request(
            "Saved build id must use lowercase letters, numbers, dashes, or underscores",
        ));
    }
    Ok(())
}

fn bad_build(message: &str) -> ApiError {
    ApiError::bad_request(format!("Saved build {message}"))
}

/// `{ [id]: [string, ...] }`.
fn validate_id_lists(value: &Value, what: &str) -> Result<(), ApiError> {
    let object = value
        .as_object()
        .ok_or_else(|| bad_build(&format!("{what} must be an object")))?;
    for ids in object.values() {
        let ids = ids
            .as_array()
            .ok_or_else(|| bad_build(&format!("{what} must map ids to arrays of ids")))?;
        if ids.iter().any(|id| !id.is_string()) {
            return Err(bad_build(&format!("{what} must map ids to arrays of ids")));
        }
    }
    Ok(())
}

/// The build object the web stores (buildState.js): `{ version: 1, variant, selections, edits,
/// roulette: { variantPinned, categoryStates, pinnedOptions } }`. Every field but `version` may be
/// absent (the web reads a missing one as its default); a present one must have the right type.
pub(crate) fn validate_prompt_build_shape(build: &Value) -> Result<(), ApiError> {
    let object = build
        .as_object()
        .ok_or_else(|| bad_build("build must be an object"))?;
    let size = serde_json::to_string(build)
        .map(|body| body.len())
        .unwrap_or(usize::MAX);
    if size > MAX_PROMPT_BUILD_BYTES {
        return Err(bad_build(&format!(
            "is too large ({size} bytes; at most {MAX_PROMPT_BUILD_BYTES})"
        )));
    }
    if object.get("version").and_then(Value::as_u64) != Some(PROMPT_BUILD_VERSION) {
        return Err(bad_build(&format!(
            "build version must be {PROMPT_BUILD_VERSION}"
        )));
    }
    if object
        .get("variant")
        .is_some_and(|variant| !variant.is_string())
    {
        return Err(bad_build("variant must be a string"));
    }
    if let Some(selections) = object.get("selections") {
        validate_id_lists(selections, "selections")?;
    }
    if let Some(edits) = object.get("edits") {
        let edits = edits
            .as_object()
            .ok_or_else(|| bad_build("edits must be an object"))?;
        if edits.values().any(|text| !text.is_string()) {
            return Err(bad_build("edits must map step ids to text"));
        }
    }
    if let Some(roulette) = object.get("roulette") {
        let roulette = roulette
            .as_object()
            .ok_or_else(|| bad_build("roulette must be an object"))?;
        if roulette
            .get("variantPinned")
            .is_some_and(|pinned| !pinned.is_boolean())
        {
            return Err(bad_build("variantPinned must be true or false"));
        }
        if let Some(states) = roulette.get("categoryStates") {
            let states = states
                .as_object()
                .ok_or_else(|| bad_build("categoryStates must be an object"))?;
            if states.values().any(|state| {
                !state
                    .as_str()
                    .is_some_and(|state| CATEGORY_STATES.contains(&state))
            }) {
                return Err(bad_build(
                    "categoryStates must be \"roll\", \"pinned\" or \"off\"",
                ));
            }
        }
        if let Some(pinned) = roulette.get("pinnedOptions") {
            validate_id_lists(pinned, "pinnedOptions")?;
        }
    }
    Ok(())
}
