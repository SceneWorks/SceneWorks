//! Portable RefMods through the API (SW-6058): import (upload, local file or folder, base64),
//! the metadata inspector, export (the upstream-loadable file or its legacy sidecar), rename and
//! relink.
//!
//! Every file is validated by the inference reader ([`prepare_refmod_import`]) before anything is
//! written; an accepted file is published atomically under a fresh id (`publish_refmod_artifact`:
//! temp file → fsync → validate → rename) and only then catalogued, so a refused or failed import
//! leaves neither a catalog entry nor a file. A source file is only ever read: it is copied, never
//! moved, renamed or overwritten.

use super::*;
use base64::Engine as _;
use sceneworks_core::refmod::{
    discard_refmod_artifact, export_refmod_artifact, file_stem, find_refmod_entry,
    inspect_refmod_artifact, is_refmod_file_name, is_sidecar_file_name, prepare_refmod_import,
    prepare_refmod_relink, publish_refmod_artifact, refmod_import_catalog_entry,
    refmod_import_name, refmod_import_source_shape_error, unique_refmod_name, RefModExportOptions,
    RefModImportRefusal, RefModImportSource, RefModSidecar, REFMOD_DATA_DIR,
    REFMOD_MAX_IMPORT_BYTES, REFMOD_MAX_SIDECAR_BYTES,
};

/// Files one import request may carry (uploads, folder entries and listed sources together).
pub(crate) const MAX_REFMOD_IMPORT_FILES: usize = 64;
/// Bytes one request may hold in memory across its accepted files. An oversized file keeps only
/// its first [`OVERSIZED_PREFIX_BYTES`] (enough to name a RefLoRA bundle) and is drained.
pub(crate) const MAX_REFMOD_IMPORT_RETAINED_BYTES: u64 = 256 * 1024 * 1024;
/// The import/relink route body limit: room to drain a ~150 MB RefLoRA bundle so it is refused by
/// name rather than by a generic size error.
pub(crate) const MAX_REFMOD_IMPORT_BODY_BYTES: usize = 512 * 1024 * 1024;
const OVERSIZED_PREFIX_BYTES: u64 = 8 + REFMOD_MAX_SIDECAR_BYTES;

/// One source of a JSON import: a confined local path (a file, or a folder whose top-level
/// `.safetensors` files are imported) or inline base64 content.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModImportSourceBody {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub file_name: Option<String>,
    #[serde(default)]
    pub content_base64: Option<String>,
    /// Inline legacy sidecar for `contentBase64`; a local file's `<stem>.json` beside it is read
    /// automatically, as upstream reads it.
    #[serde(default)]
    pub sidecar_base64: Option<String>,
    /// The catalog name (single-file sources only); default: the file's `refmod_meta.name`.
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModImportBody {
    pub sources: Vec<RefModImportSourceBody>,
}

/// A source resolved to bytes (or refused while resolving), with its requested name.
enum ResolvedSource {
    Ready {
        source: RefModImportSource,
        name: Option<String>,
    },
    Refused {
        file_name: String,
        refusal: RefModImportRefusal,
    },
}

/// The folders a local `path` may name: `<data>/refmods` (drop files there) and every configured
/// external model root (a ComfyUI `models/` tree, whose `refmods/` is upstream's storage folder).
fn refmod_import_roots(state: &AppState) -> Vec<PathBuf> {
    std::iter::once(state.settings.data_dir.join(REFMOD_DATA_DIR))
        .chain(state.settings.external_model_roots.iter().cloned())
        .collect()
}

fn path_refused(path: &str, roots: &[PathBuf]) -> ApiError {
    let roots = roots
        .iter()
        .map(|root| root.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    ApiError {
        status: StatusCode::BAD_REQUEST,
        detail: format!(
            "'{path}' is not a RefMod file or folder inside an approved folder ({roots}). Upload \
             the file instead, or copy it into one of those folders."
        ),
        code: Some("refmod_path_refused"),
        context: None,
    }
}

/// Read up to the import bound of `path`, keeping only a classification prefix of a larger file.
fn read_bounded(path: &FsPath) -> std::io::Result<(Vec<u8>, u64)> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let total = file.metadata()?.len();
    let keep = if total > REFMOD_MAX_IMPORT_BYTES {
        OVERSIZED_PREFIX_BYTES
    } else {
        REFMOD_MAX_IMPORT_BYTES + 1
    };
    let mut bytes = Vec::with_capacity(total.min(keep) as usize);
    file.take(keep).read_to_end(&mut bytes)?;
    let read = bytes.len() as u64;
    Ok((bytes, total.max(read)))
}

/// The legacy `<stem>.json` beside a confined RefMod file, when present (itself confined).
fn sibling_sidecar(
    file: &FsPath,
    roots: &[PathBuf],
) -> Result<Option<RefModSidecar>, RefModImportRefusal> {
    let sidecar = file.with_extension("json");
    if !sidecar.is_file() {
        return Ok(None);
    }
    let file_name = sidecar
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    if crate::validate_import_source_path(&sidecar.display().to_string(), roots).is_err() {
        return Err(RefModImportRefusal::new(
            "bad_sidecar",
            format!("The sidecar '{file_name}' resolves outside the approved folders."),
        ));
    }
    let (bytes, total) = read_bounded(&sidecar).map_err(|error| {
        RefModImportRefusal::new(
            "bad_sidecar",
            format!("The sidecar '{file_name}' cannot be read ({error})."),
        )
    })?;
    if total > REFMOD_MAX_SIDECAR_BYTES {
        return Err(RefModImportRefusal::new(
            "bad_sidecar",
            format!(
                "The sidecar '{file_name}' is {total} bytes, above the \
                 {REFMOD_MAX_SIDECAR_BYTES}-byte bound for RefMod metadata."
            ),
        ));
    }
    Ok(Some(RefModSidecar { file_name, bytes }))
}

fn local_file_source(path: &FsPath, roots: &[PathBuf], name: Option<String>) -> ResolvedSource {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let refused = |refusal| ResolvedSource::Refused {
        file_name: file_name.clone(),
        refusal,
    };
    let (bytes, total_bytes) = match read_bounded(path) {
        Ok(read) => read,
        Err(error) => {
            return refused(RefModImportRefusal::new(
                "unreadable",
                format!("'{}' cannot be read ({error}).", path.display()),
            ))
        }
    };
    let sidecar = match sibling_sidecar(path, roots) {
        Ok(sidecar) => sidecar,
        Err(refusal) => return refused(refusal),
    };
    ResolvedSource::Ready {
        source: RefModImportSource {
            file_name: file_name.clone(),
            bytes,
            total_bytes,
            sidecar,
        },
        name,
    }
}

/// Resolve a confined local path: a `.safetensors` file, or a folder whose top-level `.safetensors`
/// files are imported in name order (upstream's storage-folder layout).
fn local_sources(
    path: &str,
    name: Option<String>,
    roots: &[PathBuf],
) -> Result<Vec<ResolvedSource>, ApiError> {
    crate::validate_import_source_path(path, roots).map_err(|_| path_refused(path, roots))?;
    let canonical = std::fs::canonicalize(path).map_err(|_| path_refused(path, roots))?;
    if canonical.is_file() {
        if !is_refmod_file_name(&canonical.display().to_string()) {
            return Err(path_refused(path, roots));
        }
        return Ok(vec![local_file_source(&canonical, roots, name)]);
    }
    if name.is_some() {
        return Err(ApiError::bad_request(
            "name applies to a single file; import a folder without a name (each RefMod keeps \
             its own)",
        ));
    }
    let mut files = std::fs::read_dir(&canonical)
        .map_err(|error| ApiError::bad_request(format!("'{path}' cannot be listed ({error})")))?
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .map(|entry| entry.path())
        .filter(|path| is_refmod_file_name(&path.display().to_string()))
        .collect::<Vec<_>>();
    files.sort();
    if files.is_empty() {
        return Err(ApiError::bad_request(format!(
            "'{path}' contains no .safetensors files to import"
        )));
    }
    Ok(files
        .iter()
        .map(|file| {
            if crate::validate_import_source_path(&file.display().to_string(), roots).is_err() {
                ResolvedSource::Refused {
                    file_name: file
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    refusal: RefModImportRefusal::new(
                        "unreadable",
                        "The file resolves outside the approved folders.",
                    ),
                }
            } else {
                local_file_source(file, roots, None)
            }
        })
        .collect())
}

fn decode_base64(label: &str, value: &str) -> Result<Vec<u8>, ApiError> {
    base64::engine::general_purpose::STANDARD
        .decode(value.trim())
        .map_err(|error| ApiError::bad_request(format!("{label} is not valid base64 ({error})")))
}

fn inline_source(body: &RefModImportSourceBody) -> Result<ResolvedSource, ApiError> {
    let file_name = body
        .file_name
        .as_deref()
        .map(str::trim)
        .unwrap_or_default()
        .to_owned();
    let content = body.content_base64.as_deref().unwrap_or_default();
    if content.len() as u64 > (REFMOD_MAX_IMPORT_BYTES / 3 + 1) * 4 + 4 {
        return Ok(ResolvedSource::Refused {
            refusal: RefModImportRefusal::new(
                "oversized",
                format!(
                    "'{file_name}' is larger than the {REFMOD_MAX_IMPORT_BYTES}-byte RefMod bound; \
                     a RefMod is a single small latent."
                ),
            ),
            file_name,
        });
    }
    let bytes = decode_base64("contentBase64", content)?;
    let sidecar = match body.sidecar_base64.as_deref() {
        Some(sidecar) => Some(RefModSidecar {
            file_name: format!("{}.json", file_stem(&file_name)),
            bytes: decode_base64("sidecarBase64", sidecar)?,
        }),
        None => None,
    };
    Ok(ResolvedSource::Ready {
        source: RefModImportSource::new(file_name, bytes).with_sidecar(sidecar),
        name: body.name.clone(),
    })
}

fn json_sources(state: &AppState, body: RefModImportBody) -> Result<Vec<ResolvedSource>, ApiError> {
    if body.sources.is_empty() {
        return Err(ApiError::bad_request(
            "sources must list at least one RefMod",
        ));
    }
    let roots = refmod_import_roots(state);
    let mut resolved = Vec::new();
    for source in &body.sources {
        if let Some(message) = refmod_import_source_shape_error(
            source.path.is_some(),
            source
                .file_name
                .as_deref()
                .is_some_and(|name| !name.trim().is_empty()),
            source.content_base64.is_some(),
            source.sidecar_base64.is_some(),
        ) {
            return Err(ApiError::bad_request(message));
        }
        match &source.path {
            Some(path) => resolved.extend(local_sources(path, source.name.clone(), &roots)?),
            None => resolved.push(inline_source(source)?),
        }
        if resolved.len() > MAX_REFMOD_IMPORT_FILES {
            break;
        }
    }
    Ok(resolved)
}

/// The client's file name as recorded (provenance, default name, sidecar matching): its last path
/// component without control characters, bounded. Nothing is written under this name.
fn upload_file_name(raw: &str) -> String {
    let base: String = raw
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(raw)
        .chars()
        .filter(|c| !c.is_control())
        .take(255)
        .collect();
    match base.trim() {
        "" => "refmod.safetensors".to_owned(),
        name => name.to_owned(),
    }
}

/// Read one multipart field, keeping at most the import bound (a larger file keeps only its
/// classification prefix and is drained), so memory per field stays bounded.
async fn read_field_bounded(
    mut field: axum::extract::multipart::Field<'_>,
    max: u64,
) -> Result<(Vec<u8>, u64), ApiError> {
    let mut bytes = Vec::new();
    let mut total = 0u64;
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?
    {
        total = total.saturating_add(chunk.len() as u64);
        let keep = if total > max {
            OVERSIZED_PREFIX_BYTES
        } else {
            max
        };
        let room = keep.saturating_sub(bytes.len() as u64) as usize;
        bytes.extend_from_slice(&chunk[..chunk.len().min(room)]);
        if total > max && bytes.len() as u64 > OVERSIZED_PREFIX_BYTES {
            bytes.truncate(OVERSIZED_PREFIX_BYTES as usize);
        }
    }
    Ok((bytes, total))
}

/// The uploaded files (`file`, repeatable), their legacy sidecars (`sidecar`, matched by stem) and
/// an optional `name` (single file only).
async fn multipart_sources(mut multipart: Multipart) -> Result<Vec<ResolvedSource>, ApiError> {
    let mut files: Vec<(String, Vec<u8>, u64)> = Vec::new();
    let mut sidecars: Vec<RefModSidecar> = Vec::new();
    let mut name = None;
    let mut retained = 0u64;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?
    {
        let field_name = field.name().unwrap_or_default().to_owned();
        match field_name.as_str() {
            "file" | "sidecar" => {
                let upload_name = upload_file_name(field.file_name().unwrap_or_default());
                if field_name == "file" && files.len() >= MAX_REFMOD_IMPORT_FILES {
                    return Err(ApiError::bad_request(format!(
                        "Import at most {MAX_REFMOD_IMPORT_FILES} RefMods per request"
                    )));
                }
                let max = if field_name == "file" {
                    REFMOD_MAX_IMPORT_BYTES
                } else {
                    REFMOD_MAX_SIDECAR_BYTES
                };
                let (bytes, total) = read_field_bounded(field, max).await?;
                retained = retained.saturating_add(bytes.len() as u64);
                if retained > MAX_REFMOD_IMPORT_RETAINED_BYTES {
                    return Err(ApiError::payload_too_large(format!(
                        "One import may carry at most {} MiB of RefMods; import the rest \
                         separately",
                        MAX_REFMOD_IMPORT_RETAINED_BYTES / (1024 * 1024)
                    )));
                }
                if field_name == "file" {
                    files.push((upload_name, bytes, total));
                } else if total > REFMOD_MAX_SIDECAR_BYTES {
                    return Err(ApiError::bad_request(format!(
                        "The sidecar '{upload_name}' is {total} bytes, above the \
                         {REFMOD_MAX_SIDECAR_BYTES}-byte bound for RefMod metadata"
                    )));
                } else {
                    if !is_sidecar_file_name(&upload_name) {
                        return Err(ApiError::bad_request(format!(
                            "'{upload_name}' is not a legacy sidecar (<stem>.json)"
                        )));
                    }
                    sidecars.push(RefModSidecar {
                        file_name: upload_name,
                        bytes,
                    });
                }
            }
            "name" => {
                let value = field
                    .text()
                    .await
                    .map_err(|error| ApiError::bad_request(error.to_string()))?;
                if !value.trim().is_empty() {
                    name = Some(value);
                }
            }
            _ => {}
        }
    }
    if files.is_empty() {
        return Err(ApiError::bad_request(
            "Upload at least one RefMod file in the `file` field",
        ));
    }
    if name.is_some() && files.len() > 1 {
        return Err(ApiError::bad_request(
            "name applies to a single file; each RefMod of a multi-file import keeps its own",
        ));
    }
    let mut resolved = Vec::with_capacity(files.len());
    for (file_name, bytes, total_bytes) in files {
        let stem = file_stem(&file_name);
        let sidecar = sidecars
            .iter()
            .position(|sidecar| file_stem(&sidecar.file_name) == stem)
            .map(|index| sidecars.swap_remove(index));
        resolved.push(ResolvedSource::Ready {
            source: RefModImportSource {
                file_name,
                bytes,
                total_bytes,
                sidecar,
            },
            name: name.clone(),
        });
    }
    if let Some(orphan) = sidecars.first() {
        return Err(ApiError::bad_request(format!(
            "The sidecar '{}' matches no uploaded .safetensors file (a legacy sidecar is named \
             <stem>.json after its <stem>.safetensors)",
            orphan.file_name
        )));
    }
    Ok(resolved)
}

/// The sources of an import or relink request, from a multipart upload or a JSON body.
#[allow(clippy::result_large_err)]
async fn request_sources(
    state: &AppState,
    request: AxumRequest,
) -> Result<Vec<ResolvedSource>, Response> {
    let is_multipart = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("multipart/form-data"));
    let sources = if is_multipart {
        let multipart = Multipart::from_request(request, state)
            .await
            .map_err(|error| ApiError::bad_request(error.to_string()).into_response())?;
        multipart_sources(multipart).await
    } else {
        let Json(body) = Json::<RefModImportBody>::from_request(request, state)
            .await
            .map_err(crate::json_rejection_response)?;
        json_sources(state, body)
    }
    .map_err(IntoResponse::into_response)?;
    if sources.len() > MAX_REFMOD_IMPORT_FILES {
        return Err(ApiError::bad_request(format!(
            "Import at most {MAX_REFMOD_IMPORT_FILES} RefMods per request"
        ))
        .into_response());
    }
    Ok(sources)
}

fn rejection(file_name: &str, refusal: &RefModImportRefusal) -> Value {
    json!({"fileName": file_name, "code": refusal.code, "error": refusal.message})
}

/// The `400` for an import that imported nothing (or a refused relink): the single refusal's code
/// and message, or a summary naming every file, with each refusal in `context.rejected`.
fn refusals_error(rejected: &[(String, RefModImportRefusal)]) -> ApiError {
    let (detail, code) = match rejected {
        [(file_name, refusal)] => (format!("{file_name}: {}", refusal.message), refusal.code),
        all => (
            format!(
                "None of the {} files is an importable RefMod: {}",
                all.len(),
                all.iter()
                    .map(|(file_name, refusal)| format!("{file_name} ({})", refusal.code))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "invalid_refmod",
        ),
    };
    ApiError {
        status: StatusCode::BAD_REQUEST,
        detail,
        code: Some(code),
        context: Some(json!({
            "rejected": rejected
                .iter()
                .map(|(file_name, refusal)| rejection(file_name, refusal))
                .collect::<Vec<_>>(),
        })),
    }
}

/// Validate, publish and catalog one source. `Err` is a per-file refusal; an infrastructure
/// failure is an `ApiError`.
async fn import_one(
    state: &AppState,
    source: RefModImportSource,
    requested_name: Option<String>,
) -> Result<Result<Value, RefModImportRefusal>, ApiError> {
    let now = now_rfc3339();
    let prepared = tokio::task::spawn_blocking({
        let now = now.clone();
        move || prepare_refmod_import(&source, &now)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?;
    let prepared = match prepared {
        Ok(prepared) => prepared,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let base_name = match refmod_import_name(requested_name.as_deref(), &prepared.inspection) {
        Ok(name) => name,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let ref_mod_id = new_refmod_id();
    let engine = refmod_engine(state);
    let data_dir = state.settings.data_dir.clone();
    let published = tokio::task::spawn_blocking({
        let id = ref_mod_id.clone();
        let bytes = prepared.bytes.clone();
        let data_dir = data_dir.clone();
        move || publish_refmod_artifact(engine.as_ref(), &data_dir, &id, &bytes, &|| false)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?;
    let published = match published {
        Ok(published) => published,
        Err(RefModPublishError::Invalid(error)) => {
            return Ok(Err(RefModImportRefusal::new(
                "invalid_refmod",
                error.to_string(),
            )))
        }
        Err(other) => return Err(ApiError::internal(other.to_string())),
    };
    let entry_template = refmod_import_catalog_entry(
        &ref_mod_id,
        &base_name,
        &prepared,
        &refmod_artifact_relative_path(&ref_mod_id).map_err(refmod_error)?,
        &refmod_artifact_file_name(&ref_mod_id),
        &published.sha256,
        REFMOD_MODEL_ID,
        sceneworks_core::model_family::MINIMAX_H3,
        &now,
    );
    let inserted = mutate_manifest_entries(
        state,
        &refmod_manifest_path(state),
        REFMOD_MANIFEST_FIELD,
        move |mut entries| {
            let name = unique_refmod_name(
                &base_name,
                entries
                    .iter()
                    .filter_map(|entry| entry.get("name").and_then(Value::as_str)),
            );
            let mut entry = entry_template;
            entry["name"] = json!(name);
            entries.push(entry.clone());
            Ok((entries, entry))
        },
    )
    .await;
    match inserted {
        Ok(entry) => Ok(Ok(normalized_refmod_entry(state, entry).await?)),
        Err(error) => {
            // Never a file without its catalog entry.
            let id = ref_mod_id.clone();
            let _ =
                tokio::task::spawn_blocking(move || discard_refmod_artifact(&data_dir, &id)).await;
            Err(error)
        }
    }
}

/// `POST /api/v1/ref-mods/import`: import one or more upstream-compatible RefMods (multipart
/// `file`s with optional `sidecar`s, or JSON `sources` of confined local paths/folders or base64
/// content). Each file is validated before anything is written and gets its own catalog entry; a
/// name already in the catalog becomes `name (2)`, `name (3)`… Responds `201 {imported, rejected}`
/// when at least one file was imported, else `400` naming every refusal.
#[allow(clippy::result_large_err)]
pub(crate) async fn import_ref_mods(
    State(state): State<AppState>,
    request: AxumRequest,
) -> Result<(StatusCode, Json<Value>), Response> {
    let sources = request_sources(&state, request).await?;
    let mut imported = Vec::new();
    let mut rejected = Vec::new();
    for source in sources {
        match source {
            ResolvedSource::Refused { file_name, refusal } => rejected.push((file_name, refusal)),
            ResolvedSource::Ready { source, name } => {
                let file_name = source.file_name.clone();
                match import_one(&state, source, name)
                    .await
                    .map_err(IntoResponse::into_response)?
                {
                    Ok(entry) => imported.push(entry),
                    Err(refusal) => rejected.push((file_name, refusal)),
                }
            }
        }
    }
    if imported.is_empty() {
        return Err(refusals_error(&rejected).into_response());
    }
    let rejected = rejected
        .iter()
        .map(|(file_name, refusal)| rejection(file_name, refusal))
        .collect::<Vec<_>>();
    Ok((
        StatusCode::CREATED,
        Json(json!({"imported": imported, "rejected": rejected})),
    ))
}

/// The catalog entry for `ref_mod_id` (raw, as stored), or 404.
async fn catalog_entry(state: &AppState, ref_mod_id: &str) -> Result<Value, ApiError> {
    validate_refmod_id(ref_mod_id).map_err(refmod_error)?;
    let entries =
        load_manifest_entries(state, &refmod_manifest_path(state), REFMOD_MANIFEST_FIELD).await?;
    find_refmod_entry(&entries, ref_mod_id)
        .cloned()
        .ok_or_else(|| not_found(format!("RefMod not found: {ref_mod_id}")))
}

/// The stored bytes of an installed RefMod, or the typed refusal (`409` for missing/stale).
async fn installed_artifact_bytes(
    state: &AppState,
    ref_mod_id: &str,
    entry: &Value,
) -> Result<Vec<u8>, ApiError> {
    let engine = refmod_engine(state);
    let data_dir = state.settings.data_dir.clone();
    let id = ref_mod_id.to_owned();
    let entry = entry.clone();
    tokio::task::spawn_blocking(move || {
        load_catalogued_refmod_artifact(engine.as_ref(), &data_dir, &id, Some(&entry))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
    .map(|loaded| loaded.bytes)
    .map_err(catalog_refusal_error)
}

/// A catalog refusal on a route that names one RefMod: missing/stale/invalid are a `409` (the
/// entry exists but its file cannot be used), an unlinked engine a `503`.
pub(crate) fn catalog_refusal_error(refusal: RefModCatalogRefusal) -> ApiError {
    let status = match &refusal {
        RefModCatalogRefusal::NotCatalogued { .. } => StatusCode::NOT_FOUND,
        RefModCatalogRefusal::EngineUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::CONFLICT,
    };
    ApiError {
        status,
        detail: refusal.to_string(),
        code: Some(refusal.code()),
        context: None,
    }
}

/// `GET /api/v1/ref-mods/:ref_mod_id/inspect`: the metadata inspector — the catalog entry with its
/// artifact state, and (for an installed artifact) every field the file declares: concept,
/// description, tags, mode (normalized and as written), kind, geometry, tokens, prompt hint,
/// provenance, recipe and import records.
pub(crate) async fn inspect_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let entry = catalog_entry(&state, &ref_mod_id).await?;
    let normalized = normalized_refmod_entry(&state, entry.clone()).await?;
    let installed = normalized.get("installState").and_then(Value::as_str) == Some("installed");
    let metadata = if installed {
        let bytes = installed_artifact_bytes(&state, &ref_mod_id, &entry).await?;
        let inspection = tokio::task::spawn_blocking(move || inspect_refmod_artifact(&bytes))
            .await
            .map_err(|error| ApiError::internal(error.to_string()))?
            .map_err(|refusal| ApiError {
                status: StatusCode::CONFLICT,
                detail: refusal.message,
                code: Some("refmod_invalid"),
                context: None,
            })?;
        json!(inspection)
    } else {
        Value::Null
    };
    Ok(Json(json!({
        "refMod": normalized,
        "metadata": metadata,
    })))
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModExportQuery {
    /// `keep` (default) or `strip` the SceneWorks provenance.
    #[serde(default)]
    pub provenance: Option<String>,
    /// `safetensors` (default) or `sidecar` (the legacy `<name>.json`).
    #[serde(default)]
    pub format: Option<String>,
}

/// `attachment` with an ASCII fallback name and the exact UTF-8 name (RFC 6266 / 5987).
fn attachment_disposition(file_name: &str) -> String {
    let ascii: String = file_name
        .chars()
        .map(|c| {
            if c.is_ascii_graphic() && c != '"' && c != '\\' || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let encoded: String = file_name
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_') {
                (byte as char).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect();
    format!("attachment; filename=\"{ascii}\"; filename*=UTF-8''{encoded}")
}

/// `GET /api/v1/ref-mods/:ref_mod_id/export`: download the RefMod as a file upstream's loader
/// accepts (`<name>.safetensors`: one F16 `latent` tensor, `refmod_meta` in the header, named after
/// the catalog name), optionally without SceneWorks provenance (`?provenance=strip`), or its legacy
/// sidecar (`?format=sidecar`). A missing or stale artifact is refused (`409`).
pub(crate) async fn export_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    Query(query): Query<RefModExportQuery>,
) -> Result<Response, ApiError> {
    let strip_provenance = match query.provenance.as_deref().unwrap_or("keep") {
        "keep" => false,
        "strip" => true,
        other => {
            return Err(ApiError::bad_request(format!(
                "provenance must be keep or strip, got '{other}'"
            )))
        }
    };
    let sidecar = match query.format.as_deref().unwrap_or("safetensors") {
        "safetensors" => false,
        "sidecar" => true,
        other => {
            return Err(ApiError::bad_request(format!(
                "format must be safetensors or sidecar, got '{other}'"
            )))
        }
    };
    let entry = catalog_entry(&state, &ref_mod_id).await?;
    let bytes = installed_artifact_bytes(&state, &ref_mod_id, &entry).await?;
    let options = RefModExportOptions {
        name: entry.get("name").and_then(Value::as_str).map(str::to_owned),
        strip_provenance,
    };
    let export = tokio::task::spawn_blocking(move || export_refmod_artifact(&bytes, &options))
        .await
        .map_err(|error| ApiError::internal(error.to_string()))?
        .map_err(|refusal| ApiError {
            status: StatusCode::CONFLICT,
            detail: refusal.message,
            code: Some("refmod_invalid"),
            context: None,
        })?;
    let (file_name, content_type, body) = if sidecar {
        (
            export.sidecar_file_name(),
            "application/json",
            export.sidecar.clone().into_bytes(),
        )
    } else {
        (
            export.file_name(),
            "application/octet-stream",
            export.bytes.clone(),
        )
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(
            header::CONTENT_DISPOSITION,
            attachment_disposition(&file_name),
        )
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .header(header::CONTENT_LENGTH, body.len().to_string())
        .body(Body::from(body))
        .map_err(|error| ApiError::internal(format!("RefMod export response: {error}")))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModUpdateBody {
    pub name: String,
}

/// `PATCH /api/v1/ref-mods/:ref_mod_id`: rename. The name is sanitized like upstream's
/// (separators → `_`), bounded, and must not equal another RefMod's (case-insensitive). The file
/// is not rewritten: export writes the current name into `refmod_meta.name`.
pub(crate) async fn update_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    ApiJson(body): ApiJson<RefModUpdateBody>,
) -> Result<Json<Value>, ApiError> {
    validate_refmod_id(&ref_mod_id).map_err(refmod_error)?;
    let name = sanitize_refmod_name(&body.name);
    if name.is_empty() {
        return Err(ApiError::bad_request("A RefMod name must not be empty"));
    }
    if name.chars().count() > REFMOD_MAX_NAME_CHARS {
        return Err(ApiError::bad_request(format!(
            "A RefMod name must be at most {REFMOD_MAX_NAME_CHARS} characters"
        )));
    }
    let now = now_rfc3339();
    let id = ref_mod_id.clone();
    let updated = mutate_manifest_entries(
        &state,
        &refmod_manifest_path(&state),
        REFMOD_MANIFEST_FIELD,
        move |mut entries| {
            if entries.iter().any(|entry| {
                entry.get("id").and_then(Value::as_str) != Some(id.as_str())
                    && entry
                        .get("name")
                        .and_then(Value::as_str)
                        .is_some_and(|other| other.trim().eq_ignore_ascii_case(&name))
            }) {
                return Err(ApiError::conflict(format!(
                    "Another RefMod is already named “{name}”; choose a different name"
                )));
            }
            let entry = entries
                .iter_mut()
                .find(|entry| entry.get("id").and_then(Value::as_str) == Some(id.as_str()))
                .ok_or_else(|| not_found(format!("RefMod not found: {id}")))?;
            entry["name"] = json!(name);
            entry["updatedAt"] = json!(now);
            let updated = entry.clone();
            Ok((entries, updated))
        },
    )
    .await?;
    Ok(Json(normalized_refmod_entry(&state, updated).await?))
}

/// `POST /api/v1/ref-mods/:ref_mod_id/relink`: re-attach an entry whose file was removed, moved or
/// changed to a file carrying the same latent (one source, same forms as import). The file is
/// validated first and published atomically in place; the entry's digest is updated.
#[allow(clippy::result_large_err)]
pub(crate) async fn relink_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    request: AxumRequest,
) -> Result<Json<Value>, Response> {
    let entry = catalog_entry(&state, &ref_mod_id)
        .await
        .map_err(IntoResponse::into_response)?;
    let mut sources = request_sources(&state, request).await?;
    if sources.len() != 1 {
        return Err(ApiError::bad_request("Relink takes exactly one RefMod file").into_response());
    }
    let (source, file_name) = match sources.remove(0) {
        ResolvedSource::Refused { file_name, refusal } => {
            return Err(refusals_error(&[(file_name, refusal)]).into_response())
        }
        ResolvedSource::Ready { source, name: None } => {
            let file_name = source.file_name.clone();
            (source, file_name)
        }
        ResolvedSource::Ready { name: Some(_), .. } => {
            return Err(ApiError::bad_request(
                "Relink keeps the RefMod's name; rename it separately",
            )
            .into_response())
        }
    };
    let now = now_rfc3339();
    let prepared = tokio::task::spawn_blocking({
        let entry = entry.clone();
        let now = now.clone();
        move || prepare_refmod_relink(&entry, &source, &now)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()).into_response())?
    .map_err(|refusal| refusals_error(&[(file_name.clone(), refusal)]).into_response())?;
    let engine = refmod_engine(&state);
    let data_dir = state.settings.data_dir.clone();
    let published = tokio::task::spawn_blocking({
        let id = ref_mod_id.clone();
        let bytes = prepared.bytes.clone();
        let data_dir = data_dir.clone();
        move || publish_refmod_artifact(engine.as_ref(), &data_dir, &id, &bytes, &|| false)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()).into_response())?
    .map_err(|error| relink_publish_error(error).into_response())?;
    let id = ref_mod_id.clone();
    let updated = mutate_manifest_entries(
        &state,
        &refmod_manifest_path(&state),
        REFMOD_MANIFEST_FIELD,
        move |mut entries| {
            let entry = entries
                .iter_mut()
                .find(|entry| entry.get("id").and_then(Value::as_str) == Some(id.as_str()))
                .ok_or_else(|| not_found(format!("RefMod not found: {id}")))?;
            entry["artifactSha256"] = json!(published.sha256);
            entry["artifactBytes"] = json!(published.bytes);
            entry["latentSha256"] = json!(prepared.latent_sha256);
            entry["relinkedAt"] = json!(now);
            entry["updatedAt"] = json!(now);
            if let Some(import) = prepared.import {
                entry["relinkedFrom"] = import;
            }
            let updated = entry.clone();
            Ok((entries, updated))
        },
    )
    .await
    .map_err(IntoResponse::into_response)?;
    Ok(Json(
        normalized_refmod_entry(&state, updated)
            .await
            .map_err(IntoResponse::into_response)?,
    ))
}

fn relink_publish_error(error: RefModPublishError) -> ApiError {
    match error {
        RefModPublishError::UnsafePath(_) | RefModPublishError::Invalid(_) => ApiError {
            status: StatusCode::CONFLICT,
            detail: error.to_string(),
            code: Some("refmod_relink_failed"),
            context: None,
        },
        other => ApiError::internal(other.to_string()),
    }
}
