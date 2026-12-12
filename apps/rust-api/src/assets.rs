use super::*;

fn asset_list_filter(query: &AssetsQuery) -> sceneworks_core::project_store::AssetListFilter {
    sceneworks_core::project_store::AssetListFilter {
        include_rejected: query.include_rejected.unwrap_or(false),
        include_trashed: query.include_trashed.unwrap_or(false),
        scope: match query.scope.as_deref() {
            Some("library") => sceneworks_core::project_store::AssetScope::Library,
            _ => sceneworks_core::project_store::AssetScope::All,
        },
    }
}

fn asset_list_view(
    query: &AssetsQuery,
) -> Result<sceneworks_core::project_store::AssetListView, ApiError> {
    use sceneworks_core::project_store::AssetListView;
    match query.view.as_deref() {
        None | Some("full") => Ok(AssetListView::Full),
        Some("summary") => Ok(AssetListView::Summary),
        Some(_) => Err(ApiError::bad_request(
            "view must be \"full\" or \"summary\"",
        )),
    }
}

fn log_asset_list_operations(
    filesystem_operations: &sceneworks_core::project_store::AssetListFilesystemOperations,
    asset_count: usize,
    incremental: bool,
) {
    tracing::debug!(
        event = "asset_list_filesystem_operations",
        total = filesystem_operations.total(),
        registry_opens = filesystem_operations.registry_opens,
        registry_metadata_reads = filesystem_operations.registry_metadata_reads,
        registry_content_reads = filesystem_operations.registry_content_reads,
        path_stats = filesystem_operations.path_stats,
        directory_scans = filesystem_operations.directory_scans,
        sidecar_reads = filesystem_operations.sidecar_reads,
        generation_set_reads = filesystem_operations.generation_set_reads,
        timeline_reads = filesystem_operations.timeline_reads,
        character_reads = filesystem_operations.character_reads,
        poster_stats = filesystem_operations.poster_stats,
        poster_reads = filesystem_operations.poster_reads,
        index_marker_reads = filesystem_operations.index_marker_reads,
        index_marker_writes = filesystem_operations.index_marker_writes,
        index_marker_removes = filesystem_operations.index_marker_removes,
        directory_create_calls = filesystem_operations.directory_create_calls,
        db_opens = filesystem_operations.db_opens,
        asset_count,
        incremental,
        "listed assets from the indexed project store"
    );
}

/// `GET /api/v1/projects/:project_id/assets`.
///
/// Without `since` this is the historical listing: a bare array, newest first,
/// of full envelopes (or summaries with `view=summary`).
///
/// With `since` (empty for a first read) it is the incremental listing and
/// answers `{ cursor, reset, assets, removedIds }`:
///
/// * `reset: true` — no or stale cursor: `assets` is the complete listing and
///   the client replaces its catalog;
/// * `reset: false` — `assets` holds only the new/changed assets that match the
///   filters, and `removedIds` the ids to drop (purged, or changed out of the
///   filters, `characterId` included).
///
/// Either way the next call passes the returned `cursor` as `since`.
pub(crate) async fn list_assets(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    Query(query): Query<AssetsQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let filter = asset_list_filter(&query);
    let view = asset_list_view(&query)?;
    let character_id = query.character_id.clone().filter(|id| !id.is_empty());
    let Some(since) = query.since.clone() else {
        let (assets, filesystem_operations) = project_call(state.clone(), move |store| {
            store.list_assets_view_with_filesystem_operations(&project_id, filter, view)
        })
        .await?;
        log_asset_list_operations(&filesystem_operations, assets.len(), false);
        let assets = match character_id {
            Some(character_id) => assets
                .into_iter()
                .filter(|asset| asset_matches_character(asset, &character_id))
                .collect(),
            None => assets,
        };
        return Ok(Json(serde_json::Value::Array(assets)));
    };
    let (changes, filesystem_operations) = project_call(state.clone(), move |store| {
        store.list_asset_changes(&project_id, filter, view, Some(&since))
    })
    .await?;
    log_asset_list_operations(&filesystem_operations, changes.assets.len(), !changes.reset);
    let mut removed_ids = changes.removed_ids;
    let assets = match character_id {
        Some(character_id) => {
            let mut kept = Vec::with_capacity(changes.assets.len());
            for asset in changes.assets {
                if asset_matches_character(&asset, &character_id) {
                    kept.push(asset);
                } else if !changes.reset {
                    if let Some(id) = asset.get("id").and_then(serde_json::Value::as_str) {
                        removed_ids.push(id.to_owned());
                    }
                }
            }
            kept
        }
        None => changes.assets,
    };
    Ok(Json(serde_json::json!({
        "cursor": changes.cursor,
        "reset": changes.reset,
        "assets": assets,
        "removedIds": removed_ids,
    })))
}

/// An asset belongs to a character when it was generated in association with it
/// (recipe.normalizedSettings.characterId) or generated referencing it
/// (metadata.characterReferences[].characterId). Powers the per-character gallery so
/// character outputs persist beyond the transient "recent generations" window.
/// Both fields survive the summary view, so the filter reads the same on either shape.
fn asset_matches_character(asset: &serde_json::Value, character_id: &str) -> bool {
    let by_recipe = asset
        .get("recipe")
        .and_then(|recipe| recipe.get("normalizedSettings"))
        .and_then(|settings| settings.get("characterId"))
        .and_then(serde_json::Value::as_str)
        == Some(character_id);
    let by_reference = asset
        .get("metadata")
        .and_then(|metadata| metadata.get("characterReferences"))
        .and_then(serde_json::Value::as_array)
        .is_some_and(|refs| {
            refs.iter().any(|reference| {
                reference
                    .get("characterId")
                    .and_then(serde_json::Value::as_str)
                    == Some(character_id)
            })
        });
    by_recipe || by_reference
}

pub(crate) async fn get_asset(
    State(state): State<AppState>,
    Path((project_id, asset_id)): Path<(String, String)>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let lookup = project_id.clone();
    let asset = project_call(state.clone(), move |store| {
        store.get_asset(&lookup, &asset_id)
    })
    .await?;
    Ok(Json(asset))
}

pub(crate) async fn get_asset_poster(
    State(state): State<AppState>,
    Path((project_id, asset_id, poster_sha256)): Path<(String, String, String)>,
) -> Result<Response, ApiError> {
    let poster = project_call(state, move |store| {
        store.get_asset_poster(&project_id, &asset_id, &poster_sha256)
    })
    .await?;
    let length = poster.bytes.len().to_string();
    Ok((
        [
            (header::CONTENT_TYPE, "image/jpeg".to_owned()),
            (header::CONTENT_LENGTH, length),
            (
                header::CACHE_CONTROL,
                "private, max-age=31536000, immutable".to_owned(),
            ),
            (header::ETAG, format!("\"{}\"", poster.sha256)),
            (
                HeaderName::from_static("x-content-type-options"),
                "nosniff".to_owned(),
            ),
        ],
        poster.bytes,
    )
        .into_response())
}

pub(crate) async fn import_asset(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<serde_json::Value>), ApiError> {
    // Gather all fields: the `file` (required) plus optional `sourceAssetId` and
    // `provenance` carried by the Image Editor's Save (sc-2434) to record lineage.
    // Field order isn't guaranteed, so collect everything before importing.
    let mut file: Option<(String, Option<String>, PathBuf)> = None;
    let mut source_asset_id: Option<String> = None;
    let mut provenance: Option<serde_json::Value> = None;
    // sc-4204 (F-API-6): the `file` field can be staged to a temp file before a later
    // field errors (e.g. invalid `provenance` JSON, or a truncated multipart stream).
    // Collect inside a fallible block so a staged temp file is removed before we bail.
    let collect_result = async {
        while let Some(field) = multipart
            .next_field()
            .await
            .map_err(|error| ApiError::bad_request(error.to_string()))?
        {
            match field.name() {
                Some("file") => {
                    // sc-8883 (F-081): reject a second `file` field instead of
                    // overwriting `file` — the old code dropped the first staged temp
                    // path on the floor, leaking a multi-GB tmp until the 24h sweep (a
                    // disk-exhaustion lever for an authenticated caller). Matches the
                    // LoRA/model imports, which also reject a duplicate file field.
                    if file.is_some() {
                        return Err(ApiError::bad_request("Only one file field is allowed"));
                    }
                    let filename = field.file_name().unwrap_or("upload").to_owned();
                    let content_type = field.content_type().map(str::to_owned);
                    let tensor = filename.to_ascii_lowercase().ends_with(".npy")
                        || content_type.as_deref() == Some(sceneworks_core::tensor_artifact::MIME);
                    let temp_path = if tensor {
                        write_upload_field_to_dir_bounded(
                            &state,
                            field,
                            "uploads",
                            sceneworks_core::tensor_artifact::MAX_DATA_BYTES
                                + sceneworks_core::tensor_artifact::MAX_HEADER_BYTES
                                + 12,
                        )
                        .await?
                    } else {
                        write_upload_field_to_temp_file(&state, field).await?
                    };
                    file = Some((filename, content_type, temp_path));
                }
                Some("sourceAssetId") => {
                    let value = field
                        .text()
                        .await
                        .map_err(|error| ApiError::bad_request(error.to_string()))?;
                    let value = value.trim();
                    if !value.is_empty() {
                        source_asset_id = Some(value.to_owned());
                    }
                }
                Some("provenance") => {
                    let value = field
                        .text()
                        .await
                        .map_err(|error| ApiError::bad_request(error.to_string()))?;
                    if !value.trim().is_empty() {
                        let parsed: serde_json::Value =
                            serde_json::from_str(&value).map_err(|error| {
                                ApiError::bad_request(format!("Invalid provenance JSON: {error}"))
                            })?;
                        // `provenance` is written into the sidecar's `extra` OBJECT, so anything
                        // else is refused here rather than reshaped downstream. Any non-blank JSON
                        // text used to be accepted, including `42`, `"editor"`, `[1,2]` and `null`,
                        // and the store then made `extra` that value — which since sc-15949 also
                        // discards an embedded workflow the import had already read out of the
                        // file. `ProjectStore::import_asset` refuses the same shape, so neither
                        // layer depends on the other for it.
                        if !parsed.is_object() {
                            return Err(ApiError::bad_request(
                                "Invalid provenance JSON: provenance must be a JSON object",
                            ));
                        }
                        provenance = Some(parsed);
                    }
                }
                _ => {}
            }
        }
        Ok::<(), ApiError>(())
    }
    .await;
    if let Err(error) = collect_result {
        if let Some((_, _, temp_path)) = file.as_ref() {
            crate::uploads::cleanup_staged_upload(temp_path).await;
        }
        return Err(error);
    }

    let (filename, content_type, temp_path) =
        file.ok_or_else(|| ApiError::bad_request("Upload file field is required"))?;
    let source_path = temp_path.clone();
    let asset = project_call(state, move |store| {
        store.import_asset(
            &project_id,
            UploadAsset {
                filename,
                content_type,
                source_path,
                source_asset_id,
                provenance,
            },
        )
    })
    .await;
    if asset.is_err() {
        crate::uploads::cleanup_staged_upload(&temp_path).await;
    }
    Ok((StatusCode::CREATED, Json(asset?)))
}

pub(crate) async fn write_upload_field_to_temp_file(
    state: &AppState,
    field: axum::extract::multipart::Field<'_>,
) -> Result<PathBuf, ApiError> {
    write_upload_field_to_dir(state, field, "uploads").await
}

/// Remove stale asset-import temp uploads (`<data_dir>/cache/uploads/upload-*`) at
/// startup — the backstop for aborted or errored imports whose error path didn't
/// clean up (sc-4204). Thin wrapper over the shared `sweep_stale_uploads` (sc-8885).
pub(crate) fn sweep_stale_asset_uploads(data_dir: &FsPath) -> std::io::Result<usize> {
    sweep_stale_asset_uploads_before(
        data_dir,
        SystemTime::now() - Duration::from_secs(STALE_UPLOAD_SECONDS),
    )
}

pub(crate) fn sweep_stale_asset_uploads_before(
    data_dir: &FsPath,
    cutoff: SystemTime,
) -> std::io::Result<usize> {
    sweep_stale_uploads(data_dir, "uploads", cutoff)
}

/// Stream a multipart field to a unique temp file under `<data_dir>/cache/<subdir>`,
/// enforcing the upload size cap. Callers own the returned path (move it into place
/// or delete it). `subdir` lets transient flows isolate their staging area (e.g.
/// pose-source uploads use `pose-uploads` so they can be swept independently).
pub(crate) async fn write_upload_field_to_dir(
    state: &AppState,
    field: axum::extract::multipart::Field<'_>,
    subdir: &str,
) -> Result<PathBuf, ApiError> {
    write_upload_field_to_dir_bounded(state, field, subdir, MAX_UPLOAD_BYTES).await
}

async fn write_upload_field_to_dir_bounded(
    state: &AppState,
    field: axum::extract::multipart::Field<'_>,
    subdir: &str,
    limit: usize,
) -> Result<PathBuf, ApiError> {
    crate::uploads::stage_upload(state, field, subdir, None, limit, || {
        "Uploaded file is too large".to_owned()
    })
    .await
}

pub(crate) async fn update_asset_status(
    State(state): State<AppState>,
    Path((project_id, asset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<AssetStatusPatch>,
) -> Result<Json<serde_json::Value>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.update_asset_status(&project_id, &asset_id, payload)
        })
        .await?,
    ))
}

pub(crate) async fn update_asset_tags(
    State(state): State<AppState>,
    Path((project_id, asset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<AssetTagsPatch>,
) -> Result<Json<serde_json::Value>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.update_asset_tags(&project_id, &asset_id, payload)
        })
        .await?,
    ))
}

pub(crate) async fn move_asset_to_library(
    State(state): State<AppState>,
    Path((project_id, asset_id)): Path<(String, String)>,
) -> Result<Json<serde_json::Value>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.move_asset_to_library(&project_id, &asset_id)
        })
        .await?,
    ))
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AssetMoveToCharacterBody {
    character_id: String,
}

pub(crate) async fn move_asset_to_character(
    State(state): State<AppState>,
    Path((project_id, asset_id)): Path<(String, String)>,
    ApiJson(body): ApiJson<AssetMoveToCharacterBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.move_asset_to_character(&project_id, &asset_id, &body.character_id)
        })
        .await?,
    ))
}

pub(crate) async fn delete_asset(
    State(state): State<AppState>,
    Path((project_id, asset_id)): Path<(String, String)>,
) -> Result<Json<sceneworks_core::project_store::AssetMutationResult>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.delete_asset(&project_id, &asset_id)
        })
        .await?,
    ))
}

pub(crate) async fn purge_asset(
    State(state): State<AppState>,
    Path((project_id, asset_id)): Path<(String, String)>,
    Query(query): Query<AssetPurgeQuery>,
) -> Result<Json<sceneworks_core::project_store::AssetMutationResult>, ApiError> {
    let permanent = query.permanent.unwrap_or(false);
    Ok(Json(
        project_call(state, move |store| {
            store.purge_asset(&project_id, &asset_id, permanent)
        })
        .await?,
    ))
}

/// One asset's outcome in a batch purge response. `status` is `purged`,
/// `trash_unavailable` (the OS trash refused it; nothing was removed, so the client
/// may confirm and retry with `permanent`), `not_found`, or `failed` with `detail`.
#[derive(serde::Serialize)]
pub(crate) struct AssetBatchPurgeResult {
    id: String,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
}

#[derive(serde::Serialize)]
pub(crate) struct AssetBatchPurgeResponse {
    results: Vec<AssetBatchPurgeResult>,
}

pub(crate) async fn purge_assets(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(body): ApiJson<AssetBatchPurgeBody>,
) -> Result<Json<AssetBatchPurgeResponse>, ApiError> {
    let outcomes = project_call(state, move |store| {
        store.purge_assets(&project_id, &body.asset_ids, body.permanent)
    })
    .await?;
    let results = outcomes
        .into_iter()
        .map(|(id, outcome)| {
            let status = outcome.status();
            let detail = match outcome {
                sceneworks_core::project_store::AssetPurgeOutcome::Failed(error) => {
                    Some(ApiError::from(error).detail)
                }
                _ => None,
            };
            AssetBatchPurgeResult { id, status, detail }
        })
        .collect();
    Ok(Json(AssetBatchPurgeResponse { results }))
}

#[cfg(test)]
mod character_filter_tests {
    use super::asset_matches_character;
    use serde_json::json;

    #[test]
    fn matches_by_recipe_character_id() {
        let asset = json!({ "recipe": { "normalizedSettings": { "characterId": "char-1" } } });
        assert!(asset_matches_character(&asset, "char-1"));
        assert!(!asset_matches_character(&asset, "char-2"));
    }

    #[test]
    fn matches_by_character_reference() {
        let asset = json!({ "metadata": { "characterReferences": [{ "characterId": "char-9" }] } });
        assert!(asset_matches_character(&asset, "char-9"));
        assert!(!asset_matches_character(&asset, "char-1"));
    }

    #[test]
    fn no_match_when_unassociated() {
        let asset = json!({ "recipe": { "normalizedSettings": { "width": 1024 } } });
        assert!(!asset_matches_character(&asset, "char-1"));
    }
}
