//! MiniMax-H3 RefMod **composition** routes (SW-6059): resolve a Video Studio draft's RefMods and
//! composition into what the render will pack, and import / export portable curve presets.
//!
//! * `POST /api/v1/video/ref-mods/compose` — a draft video payload (`refModIds` with per-RefMod
//!   `options`, `refModComposition`, and the canvas, duration and native references when known)
//!   resolved by the engine: effective blocks in packed order, the expanded RefMod token total
//!   (copies included), the native reference tokens priced by the engine's H3 layout, frame- and
//!   step-curve preview samples, the effective (normalized) settings and upstream's prompt hint.
//!   Nothing is queued and no model or RefMod file is loaded: geometry comes from the catalog.
//! * `POST /api/v1/video/ref-mods/curves/import` — a curve preset from a PNG graph or JSON file
//!   (`data`, base64) or a legacy single-name curve (`legacyName`).
//! * `POST /api/v1/video/ref-mods/curves/export` — a curve as upstream's JSON preset or as a
//!   rendered graph PNG carrying the preset in its `graph` text chunk.
//!
//! Every rule is the engine's (`sceneworks_core::refmod::compose`); this module only gathers the
//! catalog and asset facts the engine needs.

use super::*;
use base64::Engine as _;
use sceneworks_core::refmod::compose::{
    self, CurvePresetSource, NativeCondition, RefModCompositionPreview, RefModCurveEnvelope,
    RefModGeometry, RefModHintSource, ReferenceCanvas,
};
use sceneworks_core::refmod::{
    raw_ref_mod_composition_error, RefModSelection, REF_MOD_COMPOSITION_FIELD,
};

/// The largest base64 body the curve-import route accepts: the engine's preset bound, encoded.
pub(crate) const MAX_CURVE_PRESET_BODY_BYTES: usize =
    sceneworks_core::refmod::inference::GRAPH_PRESET_MAX_BYTES / 3 * 4 + 64 * 1024;

fn selections_of(payload: &JsonObject) -> Result<Vec<RefModSelection>, ApiError> {
    let Some(value) = payload.get("refModIds").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    if let Some(message) = sceneworks_core::options::ref_mods::raw_ref_mod_ids_error(value) {
        return Err(ApiError::bad_request(message));
    }
    let selections: Vec<RefModSelection> = serde_json::from_value(value.clone())
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    if let Some(message) = sceneworks_core::refmod::ref_mod_selections_error(&selections) {
        return Err(ApiError::bad_request(message));
    }
    Ok(selections)
}

/// The tokens a draft's other packed conditions add — native reference images and clips (by
/// each asset's recorded size), MiniMax-H3 first/last keyframes and a continuation's guide clip —
/// priced by the engine's own H3 layout, so the total matches what the render packs. `Ok(None)`
/// while the draft does not pin them down yet (no canvas, or a reference without a project or a
/// recorded size): the preview then shows RefMod tokens alone rather than a guess.
async fn native_condition_tokens(
    state: &AppState,
    payload: &JsonObject,
) -> Result<Option<u64>, ApiError> {
    let images: Vec<String> = string_list(payload, "referenceAssetIds");
    let clips: Vec<String> = string_list(payload, "sourceClipAssetIds");
    // The keyframes and continuation guide a catalog H3 request packs, by the shared composition
    // reading of the payload (the one the API, the scheduler and the worker judge).
    let h3 =
        sceneworks_core::options::h3_composition::MinimaxH3Composition::from_payload(payload, None);
    let h3_catalog =
        sceneworks_core::options::h3_composition::is_minimax_h3_catalog_model(&h3.model);
    let mut conditions = Vec::new();
    if h3_catalog {
        conditions.extend(
            [h3.first_frame, h3.last_frame]
                .into_iter()
                .filter(|present| *present)
                .map(|_| NativeCondition::Keyframe),
        );
        if h3.mode == "extend_clip" && h3.continuation_clip {
            let guide = sceneworks_core::options::h3_composition::minimax_h3_continuation(
                h3.anchor_frames.as_ref(),
                h3.trim_overlap.as_ref(),
            )
            .map_err(ApiError::bad_request)?;
            conditions.push(NativeCondition::GuideClip {
                frames: guide.anchor_frames,
            });
        }
    }
    if images.is_empty() && clips.is_empty() && conditions.is_empty() {
        return Ok(Some(0));
    }
    let Some(canvas) = ReferenceCanvas::from_payload(payload).map_err(ApiError::bad_request)?
    else {
        return Ok(None);
    };
    if !images.is_empty() || !clips.is_empty() {
        let Some(project_id) = payload
            .get("projectId")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
            .map(str::to_owned)
        else {
            return Ok(None);
        };
        let ids: Vec<(String, bool)> = images
            .into_iter()
            .map(|id| (id, false))
            .chain(clips.into_iter().map(|id| (id, true)))
            .collect();
        let assets = project_call(state.clone(), move |store| {
            ids.into_iter()
                .map(|(id, clip)| store.get_asset(&project_id, &id).map(|asset| (asset, clip)))
                .collect::<Result<Vec<_>, _>>()
        })
        .await?;
        for (asset, clip) in assets {
            let size = |key: &str| {
                asset
                    .pointer(&format!("/file/{key}"))
                    .and_then(Value::as_u64)
                    .and_then(|value| u32::try_from(value).ok())
            };
            let (Some(width), Some(height)) = (size("width"), size("height")) else {
                return Ok(None);
            };
            conditions.push(if clip {
                NativeCondition::Clip { width, height }
            } else {
                NativeCondition::Image { width, height }
            });
        }
    }
    compose::native_condition_tokens(canvas, &conditions)
        .map(|tokens| Some(tokens.iter().sum()))
        .map_err(ApiError::bad_request)
}

fn string_list(payload: &JsonObject, key: &str) -> Vec<String> {
    payload
        .get(key)
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .filter(|id| !id.trim().is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// `POST /api/v1/video/ref-mods/compose`: see the module docs.
pub(crate) async fn compose_ref_mods(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<JsonObject>,
) -> Result<Json<RefModCompositionPreview>, ApiError> {
    let selections = selections_of(&payload)?;
    let composition = match payload.get(REF_MOD_COMPOSITION_FIELD) {
        None | Some(Value::Null) => None,
        Some(value) => {
            if let Some(message) = raw_ref_mod_composition_error(value) {
                return Err(ApiError::bad_request(message));
            }
            value.as_object().cloned()
        }
    };
    // SW-6062: the preview judges a draft exactly as submission will: the selected model's
    // RefMod admission (`limits.maxRefMods`, and no composition on a model that takes no RefMods)
    // when the draft names one, every RefMod's artifact state, and the expanded token ceiling.
    if let Some(model) = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
    {
        model_ref_mod_admission(&state, model, selections.len(), composition.as_ref()).await?;
        // The shared MiniMax-H3 composition rule submission runs (keyframes, continuation guide,
        // native references beside RefMods), at the draft's frame count when it has a canvas —
        // once the draft names its mode (a RefMod-only draft without one is still previewed).
        let mode_named = payload
            .get("mode")
            .and_then(Value::as_str)
            .is_some_and(|mode| !mode.trim().is_empty());
        let frames = ReferenceCanvas::from_payload(&payload)
            .ok()
            .flatten()
            .map(|canvas| canvas.frames);
        if let Some(message) = mode_named
            .then(|| {
                sceneworks_core::options::h3_composition::minimax_h3_composition_error(
                    &sceneworks_core::options::h3_composition::MinimaxH3Composition::from_payload(
                        &payload, frames,
                    ),
                )
            })
            .flatten()
        {
            return Err(ApiError::bad_request(message));
        }
    }
    let project_id = payload.get("projectId").and_then(Value::as_str);
    let entries = crate::refmods::resolve_ref_mod_entries(&state, project_id, &selections).await?;
    ensure_ref_mods_installed(&selections, &entries).await?;
    let mut geometries = Vec::with_capacity(selections.len());
    let mut sources = Vec::with_capacity(selections.len());
    for (selection, (_, entry)) in selections.iter().zip(&entries) {
        geometries.push(RefModGeometry::from_catalog_entry(entry).ok_or_else(|| {
            ApiError::bad_request(format!(
                "RefMod '{}' records no latent geometry, so its tokens cannot be previewed. \
                 Delete it and create it again.",
                selection.id
            ))
        })?);
        sources.push(RefModHintSource::from_catalog_entry(entry));
    }
    let native = native_condition_tokens(&state, &payload).await?;
    let preview = compose::preview_composition(
        &selections,
        &geometries,
        &sources,
        composition.as_ref(),
        native,
    )
    .map_err(ApiError::bad_request)?;
    if let Some(message) = compose::ref_mod_token_ceiling_error(preview.ref_mod_tokens) {
        return Err(ApiError::bad_request(message));
    }
    Ok(Json(preview))
}

/// The submit path's per-model RefMod admission for `model`: its declared `limits.maxRefMods`
/// over `count` selections, and a composition only on a model that takes RefMods.
async fn model_ref_mod_admission(
    state: &AppState,
    model: &str,
    count: usize,
    composition: Option<&JsonObject>,
) -> Result<(), ApiError> {
    let entry = crate::models::resolve_model_manifest_entry(state, model).await?;
    let Some(entry) = entry.as_object() else {
        return Ok(());
    };
    let composition = composition.cloned().map(Value::Object);
    if let Some(message) = sceneworks_core::refmod::ref_mod_limit_error(model, count, entry)
        .or_else(|| {
            sceneworks_core::refmod::ref_mod_composition_limit_error(
                model,
                composition.as_ref(),
                entry,
            )
        })
    {
        return Err(ApiError::bad_request(message));
    }
    Ok(())
}

/// Refuse a RefMod whose artifact is not installed (missing or stale), with the catalog's own
/// message and code, and a selection whose `artifactSha256` pin no longer matches the file — the
/// two refusals submission's catalog gate makes.
async fn ensure_ref_mods_installed(
    selections: &[RefModSelection],
    entries: &[(crate::refmods::RefModLibrary, Value)],
) -> Result<(), ApiError> {
    let checked: Vec<(Option<String>, crate::refmods::RefModLibrary, Value)> = selections
        .iter()
        .zip(entries)
        .map(|(selection, (library, entry))| {
            (
                selection.artifact_sha256.clone(),
                library.clone(),
                entry.clone(),
            )
        })
        .collect();
    let refusal = tokio::task::spawn_blocking(move || {
        checked.iter().find_map(|(pin, library, entry)| {
            let state = sceneworks_core::refmod::refmod_artifact_state(&library.base_dir, entry);
            if state.status != sceneworks_core::refmod::RefModArtifactStatus::Installed {
                return Some(ApiError {
                    status: StatusCode::BAD_REQUEST,
                    detail: state.message.unwrap_or_default(),
                    code: Some(match state.status {
                        sceneworks_core::refmod::RefModArtifactStatus::Stale => "refmod_stale",
                        _ => "refmod_missing",
                    }),
                    context: None,
                });
            }
            let id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
            let actual = state.actual_sha256.unwrap_or_default();
            pin.as_deref()
                .filter(|pinned| !pinned.eq_ignore_ascii_case(&actual))
                .map(|pinned| {
                    ApiError::bad_request(format!(
                        "RefMod '{id}' changed since this request was saved (it named artifact \
                         {pinned}; the RefMod's file is now {actual}). Remove artifactSha256 to \
                         render with the current file, or restore the original RefMod."
                    ))
                })
        })
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?;
    match refusal {
        None => Ok(()),
        Some(error) => Err(error),
    }
}

/// `POST /api/v1/video/ref-mods/curves/import` body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct CurveImportBody {
    /// The preset file's bytes, base64 — a PNG graph or a JSON preset (detected by content).
    #[serde(default)]
    pub data: Option<String>,
    /// A legacy single-name curve (`flat`, `fade_in`, `fade_out`, `bump`, `dip`).
    #[serde(default)]
    pub legacy_name: Option<String>,
}

/// An imported curve and the preset JSON it re-exports as.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CurveImport {
    pub curve: RefModCurveEnvelope,
    pub source: CurvePresetSource,
    /// The curve as upstream's current preset JSON — what an export of the imported curve writes.
    pub preset_json: String,
}

/// `POST /api/v1/video/ref-mods/curves/import`: see the module docs.
pub(crate) async fn import_ref_mod_curve(
    ApiJson(body): ApiJson<CurveImportBody>,
) -> Result<Json<CurveImport>, ApiError> {
    let (curve, source) = match (body.data, body.legacy_name) {
        // Up to ~43 MB of base64 to decode and a PNG to scan: off the async runtime.
        (Some(data), None) => tokio::task::spawn_blocking(move || {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data.trim())
                .map_err(|error| {
                    ApiError::bad_request(format!("data must be base64 file bytes: {error}"))
                })?;
            compose::import_curve_preset(&bytes).map_err(ApiError::bad_request)
        })
        .await
        .map_err(|error| ApiError::internal(error.to_string()))??,
        (None, Some(name)) => (
            compose::import_legacy_curve(&name).map_err(ApiError::bad_request)?,
            CurvePresetSource::LegacyName,
        ),
        _ => {
            return Err(ApiError::bad_request(
                "Send exactly one of data (a PNG graph or JSON preset, base64) or legacyName.",
            ))
        }
    };
    let preset_json = compose::export_curve_preset_json(&curve).map_err(ApiError::bad_request)?;
    Ok(Json(CurveImport {
        curve,
        source,
        preset_json,
    }))
}

/// Export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum CurveExportFormat {
    Png,
    Json,
}

/// `POST /api/v1/video/ref-mods/curves/export` body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct CurveExportBody {
    pub curve: RefModCurveEnvelope,
    pub format: CurveExportFormat,
    /// The download's base name (without extension); `refmod-curve` when omitted.
    #[serde(default)]
    pub name: Option<String>,
}

/// An exported preset file.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CurveExport {
    pub file_name: String,
    pub mime_type: &'static str,
    /// The file bytes, base64.
    pub data: String,
}

fn export_file_stem(name: Option<&str>) -> String {
    let stem: String = name
        .unwrap_or_default()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(64)
        .collect();
    let stem = stem.trim_matches('-');
    if stem.is_empty() {
        "refmod-curve".to_owned()
    } else {
        stem.to_owned()
    }
}

/// `POST /api/v1/video/ref-mods/curves/export`: see the module docs.
pub(crate) async fn export_ref_mod_curve(
    ApiJson(body): ApiJson<CurveExportBody>,
) -> Result<Json<CurveExport>, ApiError> {
    let stem = export_file_stem(body.name.as_deref());
    let (bytes, extension, mime_type) = match body.format {
        CurveExportFormat::Json => (
            compose::export_curve_preset_json(&body.curve)
                .map_err(ApiError::bad_request)?
                .into_bytes(),
            "json",
            "application/json",
        ),
        CurveExportFormat::Png => (
            tokio::task::spawn_blocking(move || compose::export_curve_preset_png(&body.curve))
                .await
                .map_err(|error| ApiError::internal(error.to_string()))?
                .map_err(ApiError::bad_request)?,
            "png",
            "image/png",
        ),
    };
    Ok(Json(CurveExport {
        file_name: format!("{stem}.{extension}"),
        mime_type,
        data: base64::engine::general_purpose::STANDARD.encode(bytes),
    }))
}
