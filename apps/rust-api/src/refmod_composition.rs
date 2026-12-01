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
    self, CurvePresetSource, NativeReference, RefModCompositionPreview, RefModCurveEnvelope,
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

/// The native reference geometry and render canvas of a draft, when every piece is known: a
/// project, a canvas, H3 frame count and each reference asset's recorded pixel size. `Ok(None)`
/// when the draft does not pin them down yet (the preview then shows RefMod tokens alone).
async fn native_reference_tokens(
    state: &AppState,
    payload: &JsonObject,
) -> Result<Option<u64>, ApiError> {
    let images: Vec<String> = string_list(payload, "referenceAssetIds");
    let clips: Vec<String> = string_list(payload, "sourceClipAssetIds");
    if images.is_empty() && clips.is_empty() {
        return Ok(Some(0));
    }
    let Some(project_id) = payload
        .get("projectId")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
    else {
        return Ok(None);
    };
    let Some(canvas) = ReferenceCanvas::from_payload(payload).map_err(ApiError::bad_request)?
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
    let mut references = Vec::with_capacity(assets.len());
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
        references.push(if clip {
            NativeReference::Clip { width, height }
        } else {
            NativeReference::Image { width, height }
        });
    }
    compose::native_reference_tokens(canvas, &references)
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
    let catalog = crate::refmods::refmod_catalog(&state).await?;
    let mut geometries = Vec::with_capacity(selections.len());
    let mut sources = Vec::with_capacity(selections.len());
    for selection in &selections {
        let entry = catalog
            .iter()
            .find(|entry| entry.get("id").and_then(Value::as_str) == Some(selection.id.as_str()))
            .ok_or_else(|| {
                ApiError::bad_request(format!(
                    "RefMod '{}' was not found. Choose a saved RefMod (GET /api/v1/ref-mods).",
                    selection.id
                ))
            })?;
        geometries.push(RefModGeometry::from_catalog_entry(entry).ok_or_else(|| {
            ApiError::bad_request(format!(
                "RefMod '{}' records no latent geometry, so its tokens cannot be previewed. \\
                 Delete it and create it again.",
                selection.id
            ))
        })?);
        sources.push(RefModHintSource::from_catalog_entry(entry));
    }
    let native = native_reference_tokens(&state, &payload).await?;
    compose::preview_composition(
        &selections,
        &geometries,
        &sources,
        composition.as_ref(),
        native,
    )
    .map(Json)
    .map_err(ApiError::bad_request)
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
        (Some(data), None) => {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data.trim())
                .map_err(|error| {
                    ApiError::bad_request(format!("data must be base64 file bytes: {error}"))
                })?;
            compose::import_curve_preset(&bytes).map_err(ApiError::bad_request)?
        }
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
