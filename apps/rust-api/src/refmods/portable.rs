//! Portable RefMods through the API (SW-6058): import (upload, confined local file or folder,
//! base64, and — through a `ref_mod_import` download job — explicit Hugging Face files or a URL),
//! the metadata inspector, export (the upstream-loadable file or its legacy sidecar), rename and
//! relink, in the global or a project library.
//!
//! Every file is validated by the inference reader ([`prepare_refmod_import`]) before anything is
//! written; an accepted file is published atomically under a fresh id (`publish_refmod_artifact`:
//! temp file → fsync → validate → rename) and only then catalogued, so a refused or failed import
//! leaves neither a catalog entry nor a file. A source file is only ever read: it is copied, never
//! moved, renamed or overwritten. Downloaded files take the same path in the worker, and the
//! completion registrar ([`register_imported_ref_mods`]) catalogs them under the manifest lock with
//! the same collision naming.

use super::*;
use base64::Engine as _;
use sceneworks_core::refmod::{
    discard_refmod_artifact, export_refmod_artifact, file_stem, inspect_refmod_artifact,
    is_refmod_file_name, is_sidecar_file_name, prepare_refmod_import, prepare_refmod_relink,
    prepared_from_published, publish_refmod_artifact, refmod_catalog_metadata,
    refmod_import_catalog_entry, refmod_import_name, refmod_import_source_shape_error,
    refmod_repo_file_error, unique_refmod_name, PreparedRefModImport, RefModExportOptions,
    RefModImportRefusal, RefModImportSource, RefModImportSourceShape, RefModSidecar,
    REFMOD_DATA_DIR, REFMOD_MAX_IMPORT_BYTES, REFMOD_MAX_SIDECAR_BYTES,
};

/// Files one import request may carry (uploads, folder entries, listed and remote sources
/// together).
pub(crate) const MAX_REFMOD_IMPORT_FILES: usize = 64;
/// Bytes one request may hold in memory across its accepted files (uploads, local files and
/// decoded base64 alike). An oversized file keeps only its first [`OVERSIZED_PREFIX_BYTES`]
/// (enough to name a RefLoRA bundle).
pub(crate) const MAX_REFMOD_IMPORT_RETAINED_BYTES: u64 = 256 * 1024 * 1024;
/// The multipart import/relink route body limit: room to drain a ~150 MB RefLoRA bundle so it is
/// refused by name rather than by a generic size error. Uploads are read field by field with a
/// bounded buffer, so this bounds transfer, not memory.
pub(crate) const MAX_REFMOD_IMPORT_BODY_BYTES: usize = 512 * 1024 * 1024;
/// A JSON import body is buffered whole (then base64-decoded), so it gets a small limit of its
/// own: one RefMod at the file bound, base64-inflated, plus room for paths and options.
pub(crate) const MAX_REFMOD_IMPORT_JSON_BYTES: usize = 48 * 1024 * 1024;
const OVERSIZED_PREFIX_BYTES: u64 = 8 + REFMOD_MAX_SIDECAR_BYTES;

/// One source of a JSON import: a confined local path (a file, or a folder whose top-level
/// `.safetensors` files are imported), inline base64 content, explicit files of a Hugging Face
/// repo, or a URL. The last two are downloaded by a `ref_mod_import` job.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModImportSourceBody {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub file_name: Option<String>,
    #[serde(default)]
    pub content_base64: Option<String>,
    /// Inline legacy sidecar for `contentBase64`; a local or downloaded file's `<stem>.json` beside
    /// it is read automatically, as upstream reads it.
    #[serde(default)]
    pub sidecar_base64: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub files: Option<Vec<String>>,
    #[serde(default)]
    pub source_url: Option<String>,
    /// The catalog name (single-file sources only); default: the file's `refmod_meta.name`.
    #[serde(default)]
    pub name: Option<String>,
}

impl RefModImportSourceBody {
    fn shape(&self) -> RefModImportSourceShape {
        RefModImportSourceShape {
            path: self.path.is_some(),
            file_name: self
                .file_name
                .as_deref()
                .is_some_and(|name| !name.trim().is_empty()),
            content: self.content_base64.is_some(),
            sidecar: self.sidecar_base64.is_some(),
            repo: self.repo.is_some(),
            revision: self.revision.is_some(),
            files: self.files.as_ref().map(Vec::len),
            source_url: self.source_url.is_some(),
            name: self.name.is_some(),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModImportBody {
    pub sources: Vec<RefModImportSourceBody>,
    /// `global` (default) or `project`.
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub project_id: Option<String>,
    /// The licence acknowledgment a gated repo or URL requires (the LoRA/model import predicate).
    #[serde(default)]
    pub license_acknowledged: bool,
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

/// One file a `ref_mod_import` job downloads (the job payload's `items`).
#[derive(Debug, Clone)]
struct RemoteItem {
    item: JsonObject,
}

/// A parsed import or relink request.
#[derive(Default)]
struct ImportRequest {
    scope: Option<String>,
    project_id: Option<String>,
    license_acknowledged: bool,
    sources: Vec<ResolvedSource>,
    remote: Vec<RemoteItem>,
}

impl ImportRequest {
    fn file_count(&self) -> usize {
        self.sources.len() + self.remote.len()
    }
}

/// Bytes one request holds in memory, refused past [`MAX_REFMOD_IMPORT_RETAINED_BYTES`].
#[derive(Default)]
struct Retained(u64);

impl Retained {
    fn add(&mut self, bytes: u64) -> Result<(), ApiError> {
        self.0 = self.0.saturating_add(bytes);
        if self.0 > MAX_REFMOD_IMPORT_RETAINED_BYTES {
            return Err(ApiError::payload_too_large(format!(
                "One import may carry at most {} MiB of RefMods; import the rest separately",
                MAX_REFMOD_IMPORT_RETAINED_BYTES / (1024 * 1024)
            )));
        }
        Ok(())
    }
}

fn too_many_files() -> ApiError {
    ApiError::bad_request(format!(
        "Import at most {MAX_REFMOD_IMPORT_FILES} RefMods per request"
    ))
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

/// Open `path` for reading and prove the OPEN handle is a file inside `roots`: the path is
/// re-canonicalized after opening, checked against the canonical roots, and (on Unix) must name the
/// same device and inode as the handle — so a link or rename swapped in between the confinement
/// check and the open cannot redirect the read outside the approved folders.
fn open_confined(path: &FsPath, roots: &[PathBuf]) -> std::io::Result<std::fs::File> {
    let outside = || {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "the file resolves outside the approved folders",
        )
    };
    let file = std::fs::File::open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(outside());
    }
    let canonical = std::fs::canonicalize(path)?;
    if !roots
        .iter()
        .filter_map(|root| std::fs::canonicalize(root).ok())
        .any(|root| canonical.starts_with(root))
    {
        return Err(outside());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let named = std::fs::metadata(&canonical)?;
        if (named.dev(), named.ino()) != (opened.dev(), opened.ino()) {
            return Err(outside());
        }
    }
    Ok(file)
}

/// Read up to the import bound of an open file, keeping only a classification prefix of a larger
/// one.
fn read_bounded(file: std::fs::File) -> std::io::Result<(Vec<u8>, u64)> {
    use std::io::Read;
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
    let refused = |detail: String| {
        RefModImportRefusal::new(
            "bad_sidecar",
            format!("The sidecar '{file_name}' {detail}."),
        )
    };
    let handle = open_confined(&sidecar, roots).map_err(|error| refused(format!("{error}")))?;
    let (bytes, total) =
        read_bounded(handle).map_err(|error| refused(format!("cannot be read ({error})")))?;
    if total > REFMOD_MAX_SIDECAR_BYTES {
        return Err(refused(format!(
            "is {total} bytes, above the {REFMOD_MAX_SIDECAR_BYTES}-byte bound for RefMod metadata"
        )));
    }
    Ok(Some(RefModSidecar { file_name, bytes }))
}

fn local_file_source(
    path: &FsPath,
    roots: &[PathBuf],
    name: Option<String>,
    retained: &mut Retained,
) -> Result<ResolvedSource, ApiError> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let refused = |code: &'static str, detail: String| ResolvedSource::Refused {
        file_name: file_name.clone(),
        refusal: RefModImportRefusal::new(code, detail),
    };
    let handle = match open_confined(path, roots) {
        Ok(handle) => handle,
        Err(error) => {
            return Ok(refused(
                "unreadable",
                format!("'{}' cannot be read ({error}).", path.display()),
            ))
        }
    };
    let (bytes, total_bytes) = match read_bounded(handle) {
        Ok(read) => read,
        Err(error) => {
            return Ok(refused(
                "unreadable",
                format!("'{}' cannot be read ({error}).", path.display()),
            ))
        }
    };
    retained.add(bytes.len() as u64)?;
    let sidecar = match sibling_sidecar(path, roots) {
        Ok(sidecar) => sidecar,
        Err(refusal) => {
            return Ok(ResolvedSource::Refused {
                file_name: file_name.clone(),
                refusal,
            })
        }
    };
    Ok(ResolvedSource::Ready {
        source: RefModImportSource {
            file_name: file_name.clone(),
            bytes,
            total_bytes,
            sidecar,
            origin: None,
        },
        name,
    })
}

/// Resolve a confined local path: a `.safetensors` file, or a folder whose top-level `.safetensors`
/// files are imported in name order (upstream's storage-folder layout). A folder holding more
/// RefMods than one request may import is refused before any file is read.
fn local_sources(
    path: &str,
    name: Option<String>,
    roots: &[PathBuf],
    already: usize,
    retained: &mut Retained,
) -> Result<Vec<ResolvedSource>, ApiError> {
    crate::validate_import_source_path(path, roots).map_err(|_| path_refused(path, roots))?;
    let canonical = std::fs::canonicalize(path).map_err(|_| path_refused(path, roots))?;
    if canonical.is_file() {
        if !is_refmod_file_name(&canonical.display().to_string()) {
            return Err(path_refused(path, roots));
        }
        if already + 1 > MAX_REFMOD_IMPORT_FILES {
            return Err(too_many_files());
        }
        return Ok(vec![local_file_source(&canonical, roots, name, retained)?]);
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
    if files.is_empty() {
        return Err(ApiError::bad_request(format!(
            "'{path}' contains no .safetensors files to import"
        )));
    }
    if already + files.len() > MAX_REFMOD_IMPORT_FILES {
        return Err(ApiError::bad_request(format!(
            "'{path}' holds {} .safetensors files; one import takes at most \
             {MAX_REFMOD_IMPORT_FILES} — import the folder in parts",
            files.len()
        )));
    }
    files.sort();
    files
        .iter()
        .map(|file| local_file_source(file, roots, None, retained))
        .collect()
}

fn decode_base64(label: &str, value: &str) -> Result<Vec<u8>, ApiError> {
    base64::engine::general_purpose::STANDARD
        .decode(value.trim())
        .map_err(|error| ApiError::bad_request(format!("{label} is not valid base64 ({error})")))
}

fn inline_source(
    body: &RefModImportSourceBody,
    retained: &mut Retained,
) -> Result<ResolvedSource, ApiError> {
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
    // SW-6062: an oversized sidecar is refused before anything is decoded.
    if body
        .sidecar_base64
        .as_deref()
        .is_some_and(|sidecar| sidecar.len() as u64 > (REFMOD_MAX_SIDECAR_BYTES / 3 + 1) * 4 + 4)
    {
        return Ok(ResolvedSource::Refused {
            refusal: RefModImportRefusal::new(
                "oversized",
                format!(
                    "The sidecar for '{file_name}' is larger than the \
                     {REFMOD_MAX_SIDECAR_BYTES}-byte RefMod sidecar bound."
                ),
            ),
            file_name,
        });
    }
    let bytes = decode_base64("contentBase64", content)?;
    retained.add(bytes.len() as u64)?;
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

/// The download items of a `{repo, revision?, files}` source — explicit files only.
fn repo_items(body: &RefModImportSourceBody) -> Result<Vec<RemoteItem>, ApiError> {
    let repo = body.repo.as_deref().unwrap_or_default().trim();
    let repo = sceneworks_core::hf_repo_id::namespaced(repo)
        .map_err(|error| ApiError::bad_request(format!("repo: {error}")))?;
    let revision = body
        .revision
        .as_deref()
        .map(str::trim)
        .filter(|revision| !revision.is_empty())
        .unwrap_or("main");
    if revision.contains("..")
        || revision.starts_with('/')
        || !revision
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
    {
        return Err(ApiError::bad_request(format!(
            "revision '{revision}' is not a branch, tag or commit"
        )));
    }
    body.files
        .iter()
        .flatten()
        .map(|file| {
            let file = file.trim();
            if let Some(message) = refmod_repo_file_error(file) {
                return Err(ApiError::bad_request(message));
            }
            let mut item = JsonObject::new();
            item.insert("repo".to_owned(), json!(repo));
            item.insert("revision".to_owned(), json!(revision));
            item.insert("file".to_owned(), json!(file));
            if let Some(name) = &body.name {
                item.insert("name".to_owned(), json!(name));
            }
            Ok(RemoteItem { item })
        })
        .collect()
}

/// The download item of a `{sourceUrl}` source (public hosts only, a `.safetensors` file name).
fn url_item(body: &RefModImportSourceBody) -> Result<RemoteItem, ApiError> {
    let url = body.source_url.as_deref().unwrap_or_default().trim();
    crate::validate_source_url(url)?;
    let file_name = sceneworks_core::lora_url::lora_source_url_file_name(url)
        .map_err(|error| ApiError::bad_request(error.message().to_owned()))?;
    if !is_refmod_file_name(&file_name) {
        return Err(ApiError::bad_request(format!(
            "sourceUrl must name a .safetensors RefMod file, got '{file_name}'"
        )));
    }
    let mut item = JsonObject::new();
    item.insert("sourceUrl".to_owned(), json!(url));
    if let Some(name) = &body.name {
        item.insert("name".to_owned(), json!(name));
    }
    Ok(RemoteItem { item })
}

fn json_request(state: &AppState, body: RefModImportBody) -> Result<ImportRequest, ApiError> {
    if body.sources.is_empty() {
        return Err(ApiError::bad_request(
            "sources must list at least one RefMod",
        ));
    }
    let roots = refmod_import_roots(state);
    let mut request = ImportRequest {
        scope: body.scope,
        project_id: body.project_id,
        license_acknowledged: body.license_acknowledged,
        ..ImportRequest::default()
    };
    let mut retained = Retained::default();
    for source in &body.sources {
        if let Some(message) = refmod_import_source_shape_error(source.shape()) {
            return Err(ApiError::bad_request(message));
        }
        if let Some(path) = &source.path {
            let found = local_sources(
                path,
                source.name.clone(),
                &roots,
                request.file_count(),
                &mut retained,
            )?;
            request.sources.extend(found);
        } else if source.content_base64.is_some() {
            if request.file_count() + 1 > MAX_REFMOD_IMPORT_FILES {
                return Err(too_many_files());
            }
            request.sources.push(inline_source(source, &mut retained)?);
        } else if source.repo.is_some() {
            request.remote.extend(repo_items(source)?);
        } else {
            request.remote.push(url_item(source)?);
        }
        if request.file_count() > MAX_REFMOD_IMPORT_FILES {
            return Err(too_many_files());
        }
    }
    Ok(request)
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

/// The uploaded files (`file`, repeatable), their legacy sidecars (`sidecar`, matched by stem), an
/// optional `name` (single file only) and the target library (`scope`, `projectId`).
async fn multipart_request(mut multipart: Multipart) -> Result<ImportRequest, ApiError> {
    let mut files: Vec<(String, Vec<u8>, u64)> = Vec::new();
    let mut sidecars: Vec<RefModSidecar> = Vec::new();
    let mut name = None;
    let mut request = ImportRequest::default();
    let mut retained = Retained::default();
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
                    return Err(too_many_files());
                }
                let max = if field_name == "file" {
                    REFMOD_MAX_IMPORT_BYTES
                } else {
                    REFMOD_MAX_SIDECAR_BYTES
                };
                let (bytes, total) = read_field_bounded(field, max).await?;
                retained.add(bytes.len() as u64)?;
                if field_name == "file" {
                    files.push((upload_name, bytes, total));
                } else if total > REFMOD_MAX_SIDECAR_BYTES {
                    // SW-6062: the same typed refusal as an oversized inline sidecar.
                    let refusal = RefModImportRefusal::new(
                        "oversized",
                        format!(
                            "The sidecar '{upload_name}' is {total} bytes, above the \
                             {REFMOD_MAX_SIDECAR_BYTES}-byte bound for RefMod metadata."
                        ),
                    );
                    return Err(refusals_error(&[(upload_name, refusal)]));
                } else {
                    if !is_sidecar_file_name(&upload_name) {
                        let refusal = RefModImportRefusal::new(
                            "bad_sidecar",
                            format!("'{upload_name}' is not a legacy sidecar (<stem>.json)."),
                        );
                        return Err(refusals_error(&[(upload_name, refusal)]));
                    }
                    sidecars.push(RefModSidecar {
                        file_name: upload_name,
                        bytes,
                    });
                }
            }
            "name" | "scope" | "projectId" => {
                let value = field
                    .text()
                    .await
                    .map_err(|error| ApiError::bad_request(error.to_string()))?;
                let value = Some(value).filter(|value| !value.trim().is_empty());
                match field_name.as_str() {
                    "name" => name = value,
                    "scope" => request.scope = value,
                    _ => request.project_id = value,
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
    for (file_name, bytes, total_bytes) in files {
        let stem = file_stem(&file_name);
        let sidecar = sidecars
            .iter()
            .position(|sidecar| file_stem(&sidecar.file_name) == stem)
            .map(|index| sidecars.swap_remove(index));
        request.sources.push(ResolvedSource::Ready {
            source: RefModImportSource {
                file_name,
                bytes,
                total_bytes,
                sidecar,
                origin: None,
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
    Ok(request)
}

/// An import or relink request, from a multipart upload or a JSON body. A JSON body is buffered
/// under its own small limit ([`MAX_REFMOD_IMPORT_JSON_BYTES`]).
#[allow(clippy::result_large_err)]
async fn parse_request(state: &AppState, request: AxumRequest) -> Result<ImportRequest, Response> {
    let is_multipart = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("multipart/form-data"));
    if is_multipart {
        let multipart = Multipart::from_request(request, state)
            .await
            .map_err(|error| ApiError::bad_request(error.to_string()).into_response())?;
        return multipart_request(multipart)
            .await
            .map_err(IntoResponse::into_response);
    }
    let bytes = to_bytes(request.into_body(), MAX_REFMOD_IMPORT_JSON_BYTES)
        .await
        .map_err(|_| {
            ApiError::payload_too_large(format!(
                "A JSON RefMod import body may be at most {} MiB; upload large files as multipart \
                 or import them from a path",
                MAX_REFMOD_IMPORT_JSON_BYTES / (1024 * 1024)
            ))
            .into_response()
        })?;
    let body: RefModImportBody = serde_json::from_slice(&bytes).map_err(|error| {
        ApiError::bad_request(format!("Invalid RefMod import body: {error}")).into_response()
    })?;
    json_request(state, body).map_err(IntoResponse::into_response)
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

/// Catalog a published import in `library` under the manifest lock: a fresh entry takes a name no
/// entry of the library uses (`name (2)`…); re-registering the same id (a replayed completion)
/// keeps the stored name and `createdAt`.
async fn catalog_import(
    state: &AppState,
    library: &RefModLibrary,
    mut entry: Value,
    base_name: String,
) -> Result<Value, ApiError> {
    library.stamp(&mut entry);
    let id = entry
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    mutate_manifest_entries(
        state,
        &library.manifest_path,
        REFMOD_MANIFEST_FIELD,
        move |mut entries| {
            let existing = entries
                .iter()
                .position(|item| item.get("id").and_then(Value::as_str) == Some(id.as_str()));
            match existing {
                Some(index) => {
                    for key in ["name", "createdAt"] {
                        if let Some(value) = entries[index].get(key).cloned() {
                            entry[key] = value;
                        }
                    }
                    entries[index] = entry.clone();
                }
                None => {
                    entry["name"] = json!(unique_refmod_name(
                        &base_name,
                        entries
                            .iter()
                            .filter_map(|item| item.get("name").and_then(Value::as_str)),
                    ));
                    entries.push(entry.clone());
                }
            }
            Ok((entries, entry))
        },
    )
    .await
}

/// The catalog entry for a prepared, published import in `library`.
fn import_entry(
    ref_mod_id: &str,
    name: &str,
    prepared: &PreparedRefModImport,
    artifact_sha256: &str,
    now: &str,
) -> Result<Value, ApiError> {
    Ok(refmod_import_catalog_entry(
        ref_mod_id,
        name,
        prepared,
        &refmod_artifact_relative_path(ref_mod_id).map_err(refmod_error)?,
        &refmod_artifact_file_name(ref_mod_id),
        artifact_sha256,
        REFMOD_MODEL_ID,
        sceneworks_core::model_family::MINIMAX_H3,
        now,
    ))
}

/// Validate, publish and catalog one source in `library`. `Err` is a per-file refusal; an
/// infrastructure failure is an `ApiError`.
async fn import_one(
    state: &AppState,
    library: &RefModLibrary,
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
    let base_dir = library.base_dir.clone();
    let published = tokio::task::spawn_blocking({
        let id = ref_mod_id.clone();
        let bytes = prepared.bytes.clone();
        let base_dir = base_dir.clone();
        move || publish_refmod_artifact(engine.as_ref(), &base_dir, &id, &bytes, &|| false)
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
    let entry = import_entry(&ref_mod_id, &base_name, &prepared, &published.sha256, &now)?;
    match catalog_import(state, library, entry, base_name).await {
        Ok(entry) => Ok(Ok(normalized_refmod_entry(library, entry).await?)),
        Err(error) => {
            // Never a file without its catalog entry.
            let id = ref_mod_id.clone();
            let _ =
                tokio::task::spawn_blocking(move || discard_refmod_artifact(&base_dir, &id)).await;
            Err(error)
        }
    }
}

/// The licence gate every remote (repo or URL) source passes before anything of the request is
/// imported or queued: a mixed request that the gate refuses imports nothing, local files included.
async fn ensure_remote_import_licenses(
    state: &AppState,
    remote: &[RemoteItem],
    license_acknowledged: bool,
) -> Result<(), ApiError> {
    for item in remote {
        crate::models::ensure_license_acknowledged_for_source(
            state,
            &[item.item.get("repo").and_then(Value::as_str)],
            item.item.get("sourceUrl").and_then(Value::as_str),
            license_acknowledged,
        )
        .await?;
    }
    Ok(())
}

/// Queue the `ref_mod_import` download job for a request's remote sources (already through
/// [`ensure_remote_import_licenses`]): one item per file, each with the id it will be published
/// under, in the request's library.
async fn queue_download_import(
    state: &AppState,
    library: &RefModLibrary,
    remote: Vec<RemoteItem>,
    license_acknowledged: bool,
) -> Result<JobSnapshot, ApiError> {
    let items = remote
        .into_iter()
        .map(|mut remote| {
            remote
                .item
                .insert("refModId".to_owned(), json!(new_refmod_id()));
            Value::Object(remote.item)
        })
        .collect::<Vec<_>>();
    let mut payload = JsonObject::new();
    payload.insert("scope".to_owned(), json!(library.scope.as_str()));
    if let Some(project_id) = &library.project_id {
        payload.insert("projectId".to_owned(), json!(project_id));
    }
    payload.insert("model".to_owned(), json!(REFMOD_MODEL_ID));
    payload.insert("items".to_owned(), Value::Array(items));
    if license_acknowledged {
        payload.insert(
            crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY.to_owned(),
            Value::Bool(true),
        );
    }
    create_generation_job(
        state.clone(),
        JobType::RefModImport,
        library.project_id.clone(),
        None,
        payload,
        "auto".to_owned(),
    )
    .await
}

/// `POST /api/v1/ref-mods/import`: import one or more upstream-compatible RefMods into the global
/// library or a project's (`scope`, `projectId`). Multipart `file`s with optional `sidecar`s, or
/// JSON `sources`: confined local paths/folders and base64 content are imported now; `{repo,
/// revision?, files}` (explicit files only) and `{sourceUrl}` sources are downloaded by one queued
/// `ref_mod_import` job (`job` in the response). Each file is validated before anything is
/// written and gets its own catalog entry; a name the library already uses becomes `name (2)`…
/// Responds `201 {imported, rejected, job?}` when anything was imported or queued, else `400`
/// naming every refusal.
#[allow(clippy::result_large_err)]
pub(crate) async fn import_ref_mods(
    State(state): State<AppState>,
    request: AxumRequest,
) -> Result<(StatusCode, Json<Value>), Response> {
    let request = parse_request(&state, request).await?;
    let library = RefModLibrary::for_scope(
        &state,
        request.scope.as_deref(),
        request.project_id.as_deref(),
    )
    .await
    .map_err(IntoResponse::into_response)?;
    // SW-6062: the remote sources' gates run before any local file is imported, so a refused
    // remote source leaves the whole request unapplied rather than half imported.
    ensure_remote_import_licenses(&state, &request.remote, request.license_acknowledged)
        .await
        .map_err(IntoResponse::into_response)?;
    let mut imported = Vec::new();
    let mut rejected = Vec::new();
    for source in request.sources {
        match source {
            ResolvedSource::Refused { file_name, refusal } => rejected.push((file_name, refusal)),
            ResolvedSource::Ready { source, name } => {
                let file_name = source.file_name.clone();
                match import_one(&state, &library, source, name)
                    .await
                    .map_err(IntoResponse::into_response)?
                {
                    Ok(entry) => imported.push(entry),
                    Err(refusal) => rejected.push((file_name, refusal)),
                }
            }
        }
    }
    let job = if request.remote.is_empty() {
        None
    } else {
        Some(
            queue_download_import(
                &state,
                &library,
                request.remote,
                request.license_acknowledged,
            )
            .await
            .map_err(IntoResponse::into_response)?,
        )
    };
    if imported.is_empty() && job.is_none() {
        return Err(refusals_error(&rejected).into_response());
    }
    let rejected = rejected
        .iter()
        .map(|(file_name, refusal)| rejection(file_name, refusal))
        .collect::<Vec<_>>();
    let mut body = json!({"imported": imported, "rejected": rejected});
    if let Some(job) = job {
        body["job"] = json!(public_job_snapshot(job));
    }
    Ok((StatusCode::CREATED, Json(body)))
}

/// Completion hook for a `ref_mod_import` job: catalog every file the worker published, re-reading
/// each artifact from the job's library and checking the digest the worker reported (a tampered or
/// missing file registers nothing). Idempotent per id, so a replayed completion re-registers the
/// same entries. Returns the registration status merged into the job result.
pub(crate) async fn register_imported_ref_mods(state: &AppState, job: &JobSnapshot) -> JsonObject {
    let mut status = JsonObject::new();
    let mut registered = Vec::new();
    let mut errors = Vec::new();
    let library = match job_refmod_library(state, job).await {
        Ok(library) => library,
        Err(error) => {
            status.insert("refModRegistered".to_owned(), Value::Bool(false));
            status.insert(
                "refModRegistrationError".to_owned(),
                Value::String(error.detail),
            );
            return status;
        }
    };
    let requested = job
        .payload
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for item in job
        .result
        .get("items")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|item| item.get("status").and_then(Value::as_str) == Some("imported"))
    {
        let id = item
            .get("refModId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        // Only an id this job's payload minted is registered.
        let Some(request) = requested
            .iter()
            .find(|request| request.get("refModId").and_then(Value::as_str) == Some(id.as_str()))
        else {
            errors.push(json!({"refModId": id, "error": "not an item of this import job"}));
            continue;
        };
        let registration = match item.as_object() {
            Some(result) => {
                super::batch::register_and_swap(
                    state,
                    &library,
                    &id,
                    result,
                    register_downloaded(state, &library, request, item),
                )
                .await
            }
            None => Err(ApiError::internal("an import item is not an object")),
        };
        match registration {
            Ok(()) => registered.push(json!(id)),
            Err(error) => {
                tracing::error!(
                    event = "refmod_import_registration_failed",
                    jobId = %job.id,
                    refModId = %id,
                    detail = %error.detail,
                    "failed to register an imported RefMod"
                );
                errors.push(json!({"refModId": id, "error": error.detail}));
            }
        }
    }
    status.insert(
        "refModRegistered".to_owned(),
        Value::Bool(errors.is_empty() && !registered.is_empty()),
    );
    status.insert("refModIds".to_owned(), Value::Array(registered));
    if !errors.is_empty() {
        status.insert("refModRegistrationErrors".to_owned(), Value::Array(errors));
    }
    status
}

async fn register_downloaded(
    state: &AppState,
    library: &RefModLibrary,
    request: &Value,
    item: &Value,
) -> Result<(), ApiError> {
    let id = item
        .get("refModId")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    validate_refmod_id(&id).map_err(refmod_error)?;
    let reported = item
        .get("artifactSha256")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("ref_mod_import item has no artifactSha256"))?
        .to_owned();
    let staged = match item.as_object() {
        Some(result) => super::batch::pending_staged_sha(library, &id, result)
            .await
            .is_some(),
        None => false,
    };
    let path = if staged {
        sceneworks_core::refmod::refmod_staged_artifact_path(&library.base_dir, &id)
    } else {
        refmod_artifact_path(&library.base_dir, &id)
    }
    .map_err(refmod_error)?;
    let import = item.get("import").cloned().unwrap_or(Value::Null);
    let embedded = item
        .get("embedded")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let prepared = tokio::task::spawn_blocking(move || -> Result<_, ApiError> {
        let bytes = std::fs::read(&path).map_err(|error| {
            ApiError::internal(format!(
                "RefMod artifact {} is missing: {error}",
                path.display()
            ))
        })?;
        if !reported.eq_ignore_ascii_case(&sceneworks_core::hashing::sha256_bytes(&bytes)) {
            return Err(ApiError::internal(format!(
                "RefMod artifact {} does not match the digest the worker reported",
                path.display()
            )));
        }
        prepared_from_published(bytes, import, embedded)
            .map_err(|refusal| ApiError::internal(refusal.message))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))??;
    let base_name = refmod_import_name(
        request.get("name").and_then(Value::as_str),
        &prepared.inspection,
    )
    .or_else(|_| refmod_import_name(None, &prepared.inspection))
    .map_err(|refusal| ApiError::internal(refusal.message))?;
    let sha = sceneworks_core::hashing::sha256_bytes(&prepared.bytes);
    let entry = import_entry(&id, &base_name, &prepared, &sha, &now_rfc3339())?;
    catalog_import(state, library, entry, base_name).await?;
    Ok(())
}

/// The stored bytes of an installed RefMod, or the typed refusal (`409` for missing/stale).
async fn installed_artifact_bytes(
    state: &AppState,
    library: &RefModLibrary,
    ref_mod_id: &str,
    entry: &Value,
) -> Result<Vec<u8>, ApiError> {
    let engine = refmod_engine(state);
    let base_dir = library.base_dir.clone();
    let id = ref_mod_id.to_owned();
    let label = refmod_entry_label(entry, ref_mod_id);
    let expected = entry
        .get("artifactSha256")
        .and_then(Value::as_str)
        .map(str::to_owned);
    tokio::task::spawn_blocking(move || {
        load_catalogued_refmod_artifact(
            engine.as_ref(),
            &base_dir,
            &id,
            &label,
            expected.as_deref(),
        )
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

/// `GET /api/v1/ref-mods/:ref_mod_id/inspect?projectId=`: the metadata inspector — the catalog
/// entry with its artifact state, and (for an installed artifact) every field the file declares:
/// concept, description, tags, mode (normalized and as written), kind, geometry, tokens, prompt
/// hint, provenance, recipe and import records.
pub(crate) async fn inspect_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    Query(query): Query<RefModProjectQuery>,
) -> Result<Json<Value>, ApiError> {
    let (library, entry) =
        resolve_ref_mod(&state, &ref_mod_id, query.project_id.as_deref()).await?;
    let normalized = normalized_refmod_entry(&library, entry.clone()).await?;
    let installed = normalized.get("installState").and_then(Value::as_str) == Some("installed");
    let metadata = if installed {
        let bytes = installed_artifact_bytes(&state, &library, &ref_mod_id, &entry).await?;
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
    #[serde(default)]
    pub project_id: Option<String>,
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

/// `GET /api/v1/ref-mods/:ref_mod_id/export?projectId=`: download the RefMod as a file upstream's
/// loader accepts (`<name>.safetensors`: one `latent` tensor in its stored dtype — F16 for
/// everything upstream and SceneWorks write — and `refmod_meta` in the header, named after the
/// catalog name), optionally without SceneWorks provenance (`?provenance=strip`), or its legacy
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
    let (library, entry) =
        resolve_ref_mod(&state, &ref_mod_id, query.project_id.as_deref()).await?;
    let bytes = installed_artifact_bytes(&state, &library, &ref_mod_id, &entry).await?;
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

/// `PATCH /api/v1/ref-mods/:ref_mod_id?projectId=`: rename. The name is sanitized like upstream's
/// (separators → `_`), bounded, and must not equal another RefMod's in the same library
/// (case-insensitive). The file is not rewritten: export writes the current name into
/// `refmod_meta.name`.
pub(crate) async fn update_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    Query(query): Query<RefModProjectQuery>,
    ApiJson(body): ApiJson<RefModUpdateBody>,
) -> Result<Json<Value>, ApiError> {
    let (library, _) = resolve_ref_mod(&state, &ref_mod_id, query.project_id.as_deref()).await?;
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
        &library.manifest_path,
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
    Ok(Json(normalized_refmod_entry(&library, updated).await?))
}

/// `POST /api/v1/ref-mods/:ref_mod_id/relink?projectId=`: re-attach an entry whose file was
/// removed, moved or changed to a file carrying the same latent (one source: upload, path or
/// base64). The file is validated first and published atomically in place; the entry's digests
/// and the metadata the file declares (description, concept, tags, mode, geometry) are refreshed,
/// and a file without SceneWorks provenance of its own keeps the entry's.
#[allow(clippy::result_large_err)]
pub(crate) async fn relink_ref_mod(
    State(state): State<AppState>,
    Path(ref_mod_id): Path<String>,
    Query(query): Query<RefModProjectQuery>,
    request: AxumRequest,
) -> Result<Json<Value>, Response> {
    // SW-6062: relinks (and deletes) are serialized, so two relinks of one RefMod never interleave
    // their set-aside, publish and restore steps. The entry is read under the lock.
    let _refmod_lock = super::REFMOD_RETRY_LOCK.lock().await;
    let (library, entry) = resolve_ref_mod(&state, &ref_mod_id, query.project_id.as_deref())
        .await
        .map_err(IntoResponse::into_response)?;
    // SW-6062: relink re-attaches a missing or stale file only. An installed RefMod's file may be
    // pinned by queued jobs (they render exactly the digest they recorded), so its bytes are never
    // replaced here.
    let current = tokio::task::spawn_blocking({
        let base_dir = library.base_dir.clone();
        let entry = entry.clone();
        move || sceneworks_core::refmod::refmod_artifact_state(&base_dir, &entry)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()).into_response())?;
    if current.status == sceneworks_core::refmod::RefModArtifactStatus::Installed {
        return Err(ApiError {
            status: StatusCode::CONFLICT,
            detail: format!(
                "RefMod {} is installed (its file matches the catalog), so there is nothing to \
                 relink. Relink only re-attaches a missing or stale file; import the other file \
                 as a new RefMod instead.",
                sceneworks_core::refmod::refmod_entry_label(&entry, &ref_mod_id)
            ),
            code: Some("refmod_relink_installed"),
            context: None,
        }
        .into_response());
    }
    let mut request = parse_request(&state, request).await?;
    if !request.remote.is_empty() || request.sources.len() != 1 {
        return Err(ApiError::bad_request(
            "Relink takes exactly one local RefMod file (an upload, a path or base64 content)",
        )
        .into_response());
    }
    let (source, file_name) = match request.sources.remove(0) {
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
    // The file being replaced (a stale one) is set aside first, so a failed publish or catalog
    // update puts it back instead of leaving the entry pointing at bytes it never recorded.
    let backup = tokio::task::spawn_blocking({
        let base_dir = library.base_dir.clone();
        let id = ref_mod_id.clone();
        move || set_aside_relinked_file(&base_dir, &id)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()).into_response())?
    .map_err(|error| ApiError::internal(error.to_string()).into_response())?;
    let published = tokio::task::spawn_blocking({
        let id = ref_mod_id.clone();
        let bytes = prepared.bytes.clone();
        let base_dir = library.base_dir.clone();
        move || publish_refmod_artifact(engine.as_ref(), &base_dir, &id, &bytes, &|| false)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()).into_response())
    .and_then(|published| published.map_err(|error| relink_publish_error(error).into_response()));
    let published = match published {
        Ok(published) => published,
        Err(response) => {
            restore_relinked_file(&library.base_dir, &ref_mod_id, backup).await;
            return Err(response);
        }
    };
    let id = ref_mod_id.clone();
    let metadata = refmod_catalog_metadata(&prepared.inspection);
    let recipe = prepared
        .inspection
        .recipe
        .as_ref()
        .and_then(|recipe| recipe_from_value(Some(recipe)).ok());
    let updated = mutate_manifest_entries(
        &state,
        &library.manifest_path,
        REFMOD_MANIFEST_FIELD,
        move |mut entries| {
            let entry = entries
                .iter_mut()
                .find(|entry| entry.get("id").and_then(Value::as_str) == Some(id.as_str()))
                .ok_or_else(|| not_found(format!("RefMod not found: {id}")))?;
            if let Some(object) = entry.as_object_mut() {
                for (key, value) in metadata {
                    if value.is_null() {
                        object.remove(&key);
                    } else {
                        object.insert(key, value);
                    }
                }
                if let Some(recipe) = recipe {
                    object.insert("recipe".to_owned(), json!(recipe));
                }
            }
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
    .await;
    let updated = match updated {
        Ok(updated) => updated,
        Err(error) => {
            restore_relinked_file(&library.base_dir, &ref_mod_id, backup).await;
            return Err(error.into_response());
        }
    };
    if let Some(backup) = backup {
        // The entry now records the new file; the old one is no longer anyone's. A leftover is a
        // `.refmod-*.partial` the startup sweep reclaims.
        let _ = tokio::task::spawn_blocking(move || std::fs::remove_file(backup)).await;
    }
    Ok(Json(
        normalized_refmod_entry(&library, updated)
            .await
            .map_err(IntoResponse::into_response)?,
    ))
}

/// Move RefMod `id`'s current file (a stale one) aside inside its directory, as a
/// `.refmod-relink-*.partial` the startup sweep reclaims if a crash leaves it; `None` when there
/// is no file (or its directory is a symbolic link, which is never followed).
fn set_aside_relinked_file(base_dir: &FsPath, id: &str) -> std::io::Result<Option<PathBuf>> {
    let path = refmod_artifact_path(base_dir, id)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error.message))?;
    let Some(dir) = path.parent() else {
        return Ok(None);
    };
    if std::fs::symlink_metadata(dir).is_ok_and(|metadata| metadata.file_type().is_symlink())
        || !path.is_file()
    {
        return Ok(None);
    }
    let backup = dir.join(format!(
        ".refmod-relink-{}.partial",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::rename(&path, &backup)?;
    // A rename keeps the stale file's old mtime, which would make the backup look like an
    // abandoned partial to a startup sweep running beside this relink; it is fresh as of now.
    std::fs::File::options()
        .write(true)
        .open(&backup)?
        .set_modified(std::time::SystemTime::now())?;
    Ok(Some(backup))
}

/// Undo a relink that did not complete: put the set-aside file back (or, for a RefMod that had
/// no file, remove what the relink published), so the catalog entry and the disk agree again.
async fn restore_relinked_file(base_dir: &FsPath, id: &str, backup: Option<PathBuf>) {
    let path = match refmod_artifact_path(base_dir, id) {
        Ok(path) => path,
        Err(_) => return,
    };
    let restored = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
        match backup {
            Some(backup) => std::fs::rename(backup, &path),
            None => match std::fs::remove_file(&path) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
                _ => Ok(()),
            },
        }
    })
    .await;
    match restored {
        Ok(Ok(())) => {}
        Ok(Err(error)) => tracing::error!(
            event = "refmod_relink_restore_failed",
            refModId = %id,
            detail = %error,
            "a failed relink could not restore the RefMod's previous file"
        ),
        Err(error) => tracing::error!(
            event = "refmod_relink_restore_failed",
            refModId = %id,
            detail = %error,
            "a failed relink could not restore the RefMod's previous file"
        ),
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// SW-6062: a relink that does not complete puts the stale file back (or, when there was no
    /// file, removes what it published), so the entry and the disk agree again.
    #[tokio::test]
    async fn an_incomplete_relink_restores_the_previous_file() {
        let base = tempfile::tempdir().unwrap();
        let id = "refmod_relinkrestore";
        let path = refmod_artifact_path(base.path(), id).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"stale bytes").unwrap();
        // The stale file is days old; its set-aside copy must not look like an abandoned partial
        // to a startup sweep running beside the relink.
        let days_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(3 * 86_400);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(days_ago)
            .unwrap();
        let backup = set_aside_relinked_file(base.path(), id)
            .unwrap()
            .expect("the stale file is set aside");
        let age = std::fs::metadata(&backup)
            .unwrap()
            .modified()
            .unwrap()
            .elapsed()
            .unwrap_or_default();
        assert!(
            age < crate::refmods::REFMOD_SWEEP_MIN_AGE,
            "the backup is fresh ({age:?})"
        );
        assert!(!path.exists());
        assert!(backup
            .file_name()
            .unwrap()
            .to_string_lossy()
            .ends_with(".partial"));
        // The relink publishes new bytes, then its catalog update fails.
        std::fs::write(&path, b"relinked bytes").unwrap();
        restore_relinked_file(base.path(), id, Some(backup.clone())).await;
        assert_eq!(std::fs::read(&path).unwrap(), b"stale bytes");
        assert!(!backup.exists());

        // A missing RefMod had no file: the published one is removed again.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(set_aside_relinked_file(base.path(), id).unwrap(), None);
        std::fs::write(&path, b"relinked bytes").unwrap();
        restore_relinked_file(base.path(), id, None).await;
        assert!(!path.exists());
    }

    #[test]
    fn a_request_holds_at_most_the_retained_byte_cap() {
        let mut retained = Retained::default();
        retained.add(MAX_REFMOD_IMPORT_RETAINED_BYTES).unwrap();
        let error = retained.add(1).unwrap_err();
        assert_eq!(error.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(error.detail.contains("256 MiB"), "{}", error.detail);
    }

    /// The handle a local import reads is proved to be the confined file: a path that resolves
    /// outside the approved folders (directly or through a link) is refused after opening.
    #[cfg(unix)]
    #[test]
    fn an_opened_file_must_resolve_inside_the_approved_folders() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let inside = root.path().join("a.safetensors");
        std::fs::write(&inside, b"inside").unwrap();
        let roots = vec![root.path().to_path_buf()];
        let (bytes, total) = read_bounded(open_confined(&inside, &roots).unwrap()).unwrap();
        assert_eq!((bytes.as_slice(), total), (b"inside".as_slice(), 6));
        // A link swapped in for the confined name points outside: refused.
        let secret = outside.path().join("secret.safetensors");
        std::fs::write(&secret, b"secret").unwrap();
        std::fs::remove_file(&inside).unwrap();
        std::os::unix::fs::symlink(&secret, &inside).unwrap();
        let error = open_confined(&inside, &roots).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        // A directory is not a file to import.
        assert!(open_confined(root.path(), &roots).is_err());
    }
}
