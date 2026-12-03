//! Portable RefMods (SW-6058): import, inspect and export upstream-compatible `.safetensors` files.
//!
//! A RefMod is portable: the community shares single `<name>.safetensors` files (a `latent` tensor
//! plus `refmod_meta` in the header) that upstream's ComfyUI loader reads. This module is the
//! SceneWorks half of moving those files in and out of the catalog. Every byte is read and written
//! by the inference reader/writer ([`gen_core::refmod::RefModArtifact`]); this module decides what
//! SceneWorks does around it:
//!
//! * **Import** ([`prepare_refmod_import`]) validates an untrusted file — and its optional legacy
//!   `<stem>.json` sidecar — with the engine reader *before* anything is written, classifies every
//!   refusal into a typed [`RefModImportRefusal`], and produces the self-contained bytes the
//!   catalog stores: the source's metadata (unknown keys, the legacy `full`/`pooled` mode spelling,
//!   the description the prompt hint is built from, any recipe provenance) embedded in the header,
//!   plus an import record (source file name, sha256, time) under the namespaced `sceneworks`
//!   provenance key external loaders ignore. The latent is never changed: the stored latent is
//!   checked bit-identical to the source's.
//! * **Inspect** ([`inspect_refmod_artifact`]) reads every metadata field, the geometry, the prompt
//!   hint and the provenance from a stored file.
//! * **Export** ([`export_refmod_artifact`]) writes the upstream-loadable file (optionally without
//!   SceneWorks provenance) and the legacy sidecar JSON upstream also reads.
//! * **Relink** ([`prepare_refmod_relink`]) re-attaches a catalog entry whose file was removed or
//!   changed, accepting only a file that carries the same latent.

use super::engine::{refmod_artifact_facts, RefModArtifactFacts, RefModKind};
use super::{sanitize_refmod_name, REFMOD_MAX_NAME_CHARS};
use gen_core::refmod::{
    prompt_hint, RefModArtifact, RefModConcept, RefModError as EngineError, RefModProvenance,
    REFMOD_MAX_FILE_BYTES, REFMOD_MAX_HEADER_BYTES, REFMOD_META_KEY, SCENEWORKS_PROVENANCE_KEY,
};
use serde::Serialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fmt;
use std::str::FromStr;

/// The largest file an import accepts: the engine's RefMod file bound.
pub const REFMOD_MAX_IMPORT_BYTES: u64 = REFMOD_MAX_FILE_BYTES;
/// The largest legacy sidecar an import accepts (the engine's header bound).
pub const REFMOD_MAX_SIDECAR_BYTES: u64 = REFMOD_MAX_HEADER_BYTES;
/// The provenance field (under the `sceneworks` header key) holding the import records.
pub const REFMOD_IMPORTS_FIELD: &str = "imports";
/// Import records kept per artifact; the oldest are dropped first.
pub const REFMOD_MAX_IMPORT_RECORDS: usize = 16;
/// The RefMod file extension upstream loads.
pub const REFMOD_FILE_EXTENSION: &str = "safetensors";
/// The legacy sidecar extension.
pub const REFMOD_SIDECAR_EXTENSION: &str = "json";

/// Why a file was refused, with a stable machine code and an actionable message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModImportRefusal {
    /// `not_safetensors`, `unrelated_safetensors`, `reflora_bundle`, `wrong_tensors`,
    /// `wrong_dtype`, `wrong_shape`, `non_finite`, `missing_metadata`, `bad_metadata`,
    /// `metadata_mismatch`, `unsupported_kind`, `too_many_tokens`, `oversized`, `bad_sidecar`,
    /// `bad_file_name`, `relink_mismatch` or `invalid_refmod`.
    pub code: &'static str,
    pub message: String,
}

impl RefModImportRefusal {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for RefModImportRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for RefModImportRefusal {}

const NOT_A_REFMOD: &str = "This file is not a usable RefMod —";

/// The engine reader's typed failure as an import refusal. The engine message already names the
/// defect and the remedy; only an unrelated file's tensor list is shortened (a LoRA lists hundreds).
pub fn classify_refmod_error(error: &EngineError) -> RefModImportRefusal {
    let code = match error {
        EngineError::FileTooLarge { .. }
        | EngineError::HeaderTooLarge { .. }
        | EngineError::SidecarTooLarge { .. } => "oversized",
        EngineError::Container(_) => "not_safetensors",
        EngineError::MissingTensor { found, hint } => {
            let (code, what) = if hint.is_empty() {
                (
                    "unrelated_safetensors",
                    "it is a safetensors file without a `latent` tensor (a LoRA, checkpoint or other \
                     model file, not a RefMod)"
                        .to_owned(),
                )
            } else {
                (
                    "reflora_bundle",
                    "it is a RefLoRA bundle (a LoRA plus `ref_N` latents, format v5). SceneWorks \
                     and upstream's RefMod loader read only standalone RefMods; import the \
                     bundle's standalone `_refmod.safetensors` file instead"
                        .to_owned(),
                )
            };
            let shown = found.iter().take(5).cloned().collect::<Vec<_>>();
            let more = found.len().saturating_sub(shown.len());
            let tensors = if more > 0 {
                format!("{shown:?} and {more} more")
            } else {
                format!("{shown:?}")
            };
            return RefModImportRefusal::new(
                code,
                format!("{NOT_A_REFMOD} {what}. Tensors found: {tensors}."),
            );
        }
        EngineError::UnexpectedTensors { .. } => "wrong_tensors",
        EngineError::UnsupportedDtype { .. } => "wrong_dtype",
        EngineError::BadShape { .. }
        | EngineError::BadAxis { .. }
        | EngineError::PayloadSize { .. } => "wrong_shape",
        EngineError::NonFinite { .. } => "non_finite",
        EngineError::TooManyTokens { .. } => "too_many_tokens",
        EngineError::MissingMetadata { .. } => "missing_metadata",
        EngineError::MetadataField { .. } => "bad_metadata",
        EngineError::GeometryMismatch { .. } => "metadata_mismatch",
        EngineError::UnsupportedKind { kind, .. } => match kind.as_str() {
            "bundle" => "reflora_bundle",
            // `image`/`video` is refused only when it disagrees with the latent's frame count.
            "image" | "video" => "metadata_mismatch",
            _ => "unsupported_kind",
        },
        EngineError::Io { .. } => "unreadable",
        _ => "invalid_refmod",
    };
    RefModImportRefusal::new(code, format!("{NOT_A_REFMOD} {error}"))
}

/// One file offered for import: its name, its bytes (only a prefix when `total_bytes` exceeds the
/// import bound — enough to classify it), and the optional legacy sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefModImportSource {
    pub file_name: String,
    pub bytes: Vec<u8>,
    pub total_bytes: u64,
    pub sidecar: Option<RefModSidecar>,
    /// Where the file came from beyond its name (`sourceUrl`, or `repo`/`revision`/`file` for a
    /// Hugging Face download), merged into the import record.
    pub origin: Option<Map<String, Value>>,
}

impl RefModImportSource {
    /// A complete in-memory file.
    pub fn new(file_name: impl Into<String>, bytes: Vec<u8>) -> Self {
        let total_bytes = bytes.len() as u64;
        Self {
            file_name: file_name.into(),
            bytes,
            total_bytes,
            sidecar: None,
            origin: None,
        }
    }

    pub fn with_origin(mut self, origin: Option<Map<String, Value>>) -> Self {
        self.origin = origin;
        self
    }

    pub fn with_sidecar(mut self, sidecar: Option<RefModSidecar>) -> Self {
        self.sidecar = sidecar;
        self
    }

    /// The file stem upstream defaults `name` to (`<stem>.safetensors`).
    pub fn stem(&self) -> String {
        file_stem(&self.file_name)
    }
}

/// Which fields one JSON import source sets — the input of [`refmod_import_source_shape_error`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefModImportSourceShape {
    pub path: bool,
    pub file_name: bool,
    pub content: bool,
    pub sidecar: bool,
    pub repo: bool,
    pub revision: bool,
    /// `Some(count)` when `files` is present.
    pub files: Option<usize>,
    pub source_url: bool,
    pub name: bool,
}

/// The shape rule for one JSON import source, shared by the API route and the MCP tools so both
/// refuse a malformed source with the same message. A source is exactly one of: `{path}` (a confined
/// local file or folder), `{fileName, contentBase64, sidecarBase64?}`, `{repo, revision?, files}`
/// (explicit `.safetensors` files of a Hugging Face repo — never a whole repo) or `{sourceUrl}`;
/// each may carry a `name` when it names a single file. `None` when the shape is valid.
pub fn refmod_import_source_shape_error(shape: RefModImportSourceShape) -> Option<&'static str> {
    let kinds = [shape.path, shape.content, shape.repo, shape.source_url]
        .iter()
        .filter(|set| **set)
        .count();
    if kinds != 1 {
        return Some(
            "each source needs exactly one of path, contentBase64, repo (with files) or sourceUrl",
        );
    }
    let hf_fields = shape.revision || shape.files.is_some();
    let inline_fields = shape.file_name || shape.sidecar;
    if shape.path {
        if inline_fields || hf_fields {
            return Some(
                "a path source reads its own file name and sidecar; drop fileName, sidecarBase64, \
                 revision and files",
            );
        }
    } else if shape.content {
        if !shape.file_name {
            return Some("contentBase64 needs fileName (<name>.safetensors)");
        }
        if hf_fields {
            return Some("revision and files belong to a repo source");
        }
    } else if shape.repo {
        if inline_fields {
            return Some("a repo source downloads its files; drop fileName and sidecarBase64");
        }
        match shape.files {
            None | Some(0) => return Some(
                "a repo source must list its .safetensors files explicitly (files); whole-repo \
                     downloads are not supported",
            ),
            Some(count) if count > 1 && shape.name => {
                return Some("name applies to a single file; drop it or list one file")
            }
            _ => {}
        }
    } else if inline_fields || hf_fields {
        return Some(
            "a sourceUrl source downloads one file; drop fileName, sidecarBase64, revision and files",
        );
    }
    None
}

/// Why a repo-relative RefMod file path cannot be downloaded, or `None`: a plain relative
/// `.safetensors` path (no glob, traversal, backslash or control character).
pub fn refmod_repo_file_error(file: &str) -> Option<String> {
    let bad = file.is_empty()
        || file.starts_with('/')
        || file.contains('\\')
        || file
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
        || file
            .chars()
            .any(|c| c.is_control() || matches!(c, '*' | '?' | '[' | ']' | '{' | '}'));
    if bad {
        return Some(format!(
            "'{file}' is not a plain repo-relative file path (no globs, '..' or backslashes)"
        ));
    }
    if !is_refmod_file_name(file) {
        return Some(format!(
            "'{file}' is not a .safetensors file; list RefMod files (their legacy .json sidecars \
             are fetched automatically)"
        ));
    }
    None
}

/// A legacy `<stem>.json` sidecar holding `refmod_meta` as plain JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefModSidecar {
    pub file_name: String,
    pub bytes: Vec<u8>,
}

/// The last path component of an uploaded or local file name, without its extension.
pub fn file_stem(file_name: &str) -> String {
    let base = file_name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(file_name)
        .trim();
    match base.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_owned(),
        _ => base.to_owned(),
    }
}

/// Whether `file_name` names a RefMod file (`*.safetensors`, case-insensitive).
pub fn is_refmod_file_name(file_name: &str) -> bool {
    has_extension(file_name, REFMOD_FILE_EXTENSION)
}

/// Whether `file_name` names a legacy sidecar (`*.json`, case-insensitive).
pub fn is_sidecar_file_name(file_name: &str) -> bool {
    has_extension(file_name, REFMOD_SIDECAR_EXTENSION)
}

fn has_extension(file_name: &str, extension: &str) -> bool {
    file_name
        .rsplit_once('.')
        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case(extension))
}

/// Upstream's `MODE_ALIASES` (`core:123-128`): `full` → `encode`, `pooled` → `training`. The
/// engine reader applies the same mapping on load (it does not export it); SceneWorks needs it only
/// to tell whether a file was written with a legacy spelling.
fn normalize_mode(mode: &str) -> String {
    match mode {
        "full" => "encode".to_owned(),
        "pooled" => "training".to_owned(),
        other => other.to_owned(),
    }
}

/// The header JSON of a safetensors file (or of a file's leading bytes), when it parses.
fn raw_header(bytes: &[u8]) -> Option<Map<String, Value>> {
    let len = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?);
    if len > REFMOD_MAX_HEADER_BYTES {
        return None;
    }
    let end = 8usize.checked_add(usize::try_from(len).ok()?)?;
    match serde_json::from_slice::<Value>(bytes.get(8..end)?).ok()? {
        Value::Object(object) => Some(object),
        _ => None,
    }
}

/// `refmod_meta` from a header, parsed exactly as upstream's `read_refmod_meta` treats it (a
/// JSON-object string, anything else absent).
fn header_refmod_meta(header: &Map<String, Value>) -> Option<Map<String, Value>> {
    let text = header.get("__metadata__")?.get(REFMOD_META_KEY)?.as_str()?;
    match serde_json::from_str::<Value>(text).ok()? {
        Value::Object(object) => Some(object),
        _ => None,
    }
}

/// The `refmod_meta` object as written in the file: the header's, else the sidecar's. `None` when
/// neither parses (the engine has then already refused the file).
fn raw_refmod_meta(bytes: &[u8], sidecar: Option<&[u8]>) -> (Option<Map<String, Value>>, bool) {
    if let Some(meta) = raw_header(bytes).as_ref().and_then(header_refmod_meta) {
        return (Some(meta), false);
    }
    let sidecar_meta = sidecar.and_then(|bytes| match serde_json::from_slice::<Value>(bytes) {
        Ok(Value::Object(object)) => Some(object),
        _ => None,
    });
    let from_sidecar = sidecar_meta.is_some();
    (sidecar_meta, from_sidecar)
}

/// The legacy mode spelling (`full` / `pooled`) a file was written with, when it uses one.
fn mode_alias(raw_meta: Option<&Map<String, Value>>) -> Option<String> {
    let written = raw_meta?.get("mode")?.as_str()?;
    (normalize_mode(written) != written).then(|| written.to_owned())
}

/// A file too large to be a RefMod: refused, but classified from its header so a RefLoRA bundle (a
/// ~150 MB LoRA plus `ref_N` latents) is named as one.
fn oversized_refusal(source: &RefModImportSource) -> RefModImportRefusal {
    let header = raw_header(&source.bytes);
    let bundle = header.as_ref().is_some_and(|header| {
        header
            .keys()
            .any(|name| name.starts_with("ref_") || name.starts_with("lora_"))
            || header_refmod_meta(header)
                .is_some_and(|meta| meta.get("kind").and_then(Value::as_str) == Some("bundle"))
    });
    if bundle {
        return RefModImportRefusal::new(
            "reflora_bundle",
            format!(
                "{NOT_A_REFMOD} it is a RefLoRA bundle ({} bytes: a LoRA plus `ref_N` latents, \
                 format v5). SceneWorks and upstream's RefMod loader read only standalone RefMods; \
                 import the bundle's standalone `_refmod.safetensors` file instead.",
                source.total_bytes
            ),
        );
    }
    RefModImportRefusal::new(
        "oversized",
        format!(
            "{NOT_A_REFMOD} the file is {} bytes, above the {REFMOD_MAX_IMPORT_BYTES}-byte RefMod \
             bound. A RefMod is a single small latent (typically under 2 MB); file size alone never \
             makes a file valid, and this one is not a RefMod (or is corrupt).",
            source.total_bytes
        ),
    )
}

/// A digest of the latent itself — its `[24, T, H, W]` shape and every value as decoded — that is
/// independent of the header. Two files carry the same RefMod latent iff their digests match.
pub fn refmod_latent_sha256(artifact: &RefModArtifact) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"sceneworks-refmod-latent-v1");
    for axis in artifact.latent.shape() {
        hasher.update((axis as u64).to_le_bytes());
    }
    for value in artifact.latent.data() {
        hasher.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

/// A source file validated and rewritten for the catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedRefModImport {
    /// The self-contained bytes to publish (metadata in the header, import record embedded when
    /// the file has no foreign `sceneworks` value).
    pub bytes: Vec<u8>,
    pub facts: RefModArtifactFacts,
    pub inspection: RefModInspection,
    /// What the catalog records about the import (also embedded when `embedded`).
    pub import: Value,
    /// Whether the import record was embedded in the file's `sceneworks` provenance.
    pub embedded: bool,
    /// [`refmod_latent_sha256`] of the stored (and source) latent.
    pub latent_sha256: String,
    /// The source file's sha256.
    pub source_sha256: String,
}

/// Validate `source` with the engine reader and produce the bytes the catalog stores. Nothing is
/// written; every refusal is typed. `imported_at` is the RFC 3339 time recorded.
pub fn prepare_refmod_import(
    source: &RefModImportSource,
    imported_at: &str,
) -> Result<PreparedRefModImport, RefModImportRefusal> {
    prepare_import(source, imported_at, None)
}

/// [`prepare_refmod_import`], seeding the embedded provenance from `base_provenance` (a catalog
/// entry's provenance) when the file carries none of its own — so a relink to the original
/// community file keeps the recipe and source fingerprints SceneWorks recorded.
fn prepare_import(
    source: &RefModImportSource,
    imported_at: &str,
    base_provenance: Option<&Value>,
) -> Result<PreparedRefModImport, RefModImportRefusal> {
    if !is_refmod_file_name(&source.file_name) {
        return Err(RefModImportRefusal::new(
            "bad_file_name",
            format!(
                "'{}' is not a .safetensors file. A RefMod is a single <name>.safetensors file; a \
                 legacy <name>.json sidecar is imported together with its .safetensors file.",
                source.file_name
            ),
        ));
    }
    if source.total_bytes > REFMOD_MAX_IMPORT_BYTES
        || source.bytes.len() as u64 > REFMOD_MAX_IMPORT_BYTES
    {
        return Err(oversized_refusal(source));
    }
    if let Some(sidecar) = &source.sidecar {
        if sidecar.bytes.len() as u64 > REFMOD_MAX_SIDECAR_BYTES {
            return Err(RefModImportRefusal::new(
                "bad_sidecar",
                format!(
                    "The sidecar '{}' is {} bytes, above the {REFMOD_MAX_SIDECAR_BYTES}-byte bound \
                     for RefMod metadata.",
                    sidecar.file_name,
                    sidecar.bytes.len()
                ),
            ));
        }
        if file_stem(&sidecar.file_name) != source.stem() {
            return Err(RefModImportRefusal::new(
                "bad_sidecar",
                format!(
                    "The sidecar '{}' does not belong to '{}': a legacy sidecar is named \
                     <stem>.json after its <stem>.safetensors.",
                    sidecar.file_name, source.file_name
                ),
            ));
        }
    }
    if let Some(declared) = source
        .bytes
        .get(..8)
        .map(|len| u64::from_le_bytes(len.try_into().expect("8 bytes")))
    {
        // A header length past the end of the file is a corrupt or foreign file, not an oversized
        // RefMod.
        if declared > source.bytes.len() as u64 - 8 {
            return Err(RefModImportRefusal::new(
                "not_safetensors",
                format!(
                    "{NOT_A_REFMOD} it is not a safetensors file (its first 8 bytes declare a \
                     {declared}-byte header in a {}-byte file); it is corrupt or another format.",
                    source.bytes.len()
                ),
            ));
        }
    }
    let sidecar_bytes = source
        .sidecar
        .as_ref()
        .map(|sidecar| sidecar.bytes.as_slice());
    let mut artifact =
        RefModArtifact::read_safetensors_bytes(&source.bytes, sidecar_bytes, &source.stem())
            .map_err(|error| classify_refmod_error(&error))?;
    let source_latent = refmod_latent_sha256(&artifact);
    let (raw_meta, from_sidecar) = raw_refmod_meta(&source.bytes, sidecar_bytes);
    let alias = mode_alias(raw_meta.as_ref());
    if let Some(alias) = &alias {
        // Keep the legacy spelling in the stored file so it survives export; every reader
        // (upstream's and the engine's) normalizes it on load.
        artifact.meta.mode = alias.clone();
    }
    let source_sha256 = crate::hashing::sha256_bytes(&source.bytes);
    let mut record = Map::new();
    record.insert("sourceFileName".to_owned(), json!(source.file_name));
    for (key, value) in source.origin.iter().flatten() {
        record.insert(key.clone(), value.clone());
    }
    record.insert("sourceSha256".to_owned(), json!(source_sha256));
    record.insert("sourceBytes".to_owned(), json!(source.total_bytes));
    record.insert(
        "metadataSource".to_owned(),
        json!(if from_sidecar { "sidecar" } else { "header" }),
    );
    if let (true, Some(sidecar)) = (from_sidecar, &source.sidecar) {
        record.insert(
            "sidecar".to_owned(),
            json!({
                "fileName": sidecar.file_name,
                "sha256": crate::hashing::sha256_bytes(&sidecar.bytes),
            }),
        );
    }
    if let Some(alias) = &alias {
        record.insert("modeAlias".to_owned(), json!(alias));
    }
    record.insert("importedAt".to_owned(), json!(imported_at));
    let record = Value::Object(record);
    let embedded = match (
        artifact.meta.provenance.as_mut(),
        artifact.meta.extra.contains_key(SCENEWORKS_PROVENANCE_KEY),
    ) {
        (Some(provenance), _) => {
            push_import_record(provenance, record.clone());
            true
        }
        // Another tool's value under the namespaced key is preserved verbatim; the import is then
        // recorded in the catalog only.
        (None, true) => false,
        (None, false) => {
            let mut provenance = base_provenance
                .filter(|base| base.is_object())
                .and_then(|base| serde_json::from_value::<RefModProvenance>(base.clone()).ok())
                .unwrap_or_default();
            push_import_record(&mut provenance, record.clone());
            artifact.meta.provenance = Some(provenance);
            true
        }
    };
    let bytes = artifact.to_safetensors_bytes();
    let stored = RefModArtifact::read_safetensors_bytes(&bytes, None, &source.stem())
        .map_err(|error| classify_refmod_error(&error))?;
    if refmod_latent_sha256(&stored) != source_latent {
        return Err(RefModImportRefusal::new(
            "invalid_refmod",
            "Importing this RefMod would change its latent values, so it was refused. Re-export it \
             as F16 and try again.",
        ));
    }
    let inspection = inspect_artifact(&stored, &bytes);
    Ok(PreparedRefModImport {
        facts: refmod_artifact_facts(&stored),
        inspection,
        import: record,
        embedded,
        latent_sha256: source_latent,
        source_sha256,
        bytes,
    })
}

/// The [`PreparedRefModImport`] of bytes a worker already prepared and published (a download
/// import): re-read and re-inspected here, so the catalog describes the file on disk rather than
/// anything the worker reported. `import` is the worker's import record.
pub fn prepared_from_published(
    bytes: Vec<u8>,
    import: Value,
    embedded: bool,
) -> Result<PreparedRefModImport, RefModImportRefusal> {
    let artifact = RefModArtifact::read_safetensors_bytes(&bytes, None, "refmod")
        .map_err(|error| classify_refmod_error(&error))?;
    let source_sha256 = import
        .get("sourceSha256")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    Ok(PreparedRefModImport {
        facts: refmod_artifact_facts(&artifact),
        inspection: inspect_artifact(&artifact, &bytes),
        latent_sha256: refmod_latent_sha256(&artifact),
        import,
        embedded,
        source_sha256,
        bytes,
    })
}

fn push_import_record(provenance: &mut RefModProvenance, record: Value) {
    let mut records = match provenance.extra.remove(REFMOD_IMPORTS_FIELD) {
        Some(Value::Array(records)) => records,
        Some(other) => vec![other],
        None => Vec::new(),
    };
    records.push(record);
    let excess = records.len().saturating_sub(REFMOD_MAX_IMPORT_RECORDS);
    records.drain(..excess);
    provenance
        .extra
        .insert(REFMOD_IMPORTS_FIELD.to_owned(), Value::Array(records));
}

/// Everything a stored RefMod declares, for the metadata inspector.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModInspection {
    pub name: String,
    pub kind: RefModKind,
    /// `[1, 24, T, H, W]`, as upstream stores it.
    pub latent_shape: [usize; 5],
    /// The stored dtype (`F16` for everything upstream writes).
    pub dtype: &'static str,
    pub token_count: u64,
    /// `encode` / `training` after alias normalization.
    pub mode: String,
    /// The legacy spelling the file was written with (`full` / `pooled`), when it uses one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode_alias: Option<String>,
    pub concept_type: String,
    /// Upstream's description of `concept_type`, when it is one of upstream's categories.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub concept_description: Option<String>,
    pub description: String,
    pub tags: Vec<String>,
    pub source: String,
    pub source_shape: String,
    pub pool: String,
    pub optimize_steps: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format_version: Option<u64>,
    /// Upstream's prompt hint for this RefMod alone (`"{concept_type}: {description}"`, empty
    /// without a description). Data to show or append; never injected into a prompt.
    pub prompt_hint: String,
    /// The SceneWorks provenance block, when the file carries one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Value>,
    /// The creation recipe recorded in the provenance, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe: Option<Value>,
    /// The import records embedded in the provenance, oldest first.
    pub imports: Vec<Value>,
    /// Metadata keys neither upstream nor SceneWorks models, preserved verbatim.
    pub extra_keys: Vec<String>,
}

/// Inspect a stored RefMod's bytes (self-contained: the header carries `refmod_meta`).
pub fn inspect_refmod_artifact(bytes: &[u8]) -> Result<RefModInspection, RefModImportRefusal> {
    let artifact = RefModArtifact::read_safetensors_bytes(bytes, None, "refmod")
        .map_err(|error| classify_refmod_error(&error))?;
    Ok(inspect_artifact(&artifact, bytes))
}

fn inspect_artifact(artifact: &RefModArtifact, bytes: &[u8]) -> RefModInspection {
    let meta = &artifact.meta;
    let (raw_meta, _) = raw_refmod_meta(bytes, None);
    let concept_description = RefModConcept::from_str(&meta.concept_type)
        .ok()
        .map(|concept| concept.upstream_description().to_owned());
    let provenance = meta
        .provenance
        .as_ref()
        .and_then(|provenance| serde_json::to_value(provenance).ok());
    let imports = match meta
        .provenance
        .as_ref()
        .and_then(|provenance| provenance.extra.get(REFMOD_IMPORTS_FIELD))
    {
        Some(Value::Array(records)) => records.clone(),
        Some(other) => vec![other.clone()],
        None => Vec::new(),
    };
    let [channels, frames, height, width] = artifact.latent.shape();
    RefModInspection {
        name: meta.name.clone(),
        kind: refmod_artifact_facts(artifact).kind,
        latent_shape: [1, channels, frames, height, width],
        dtype: artifact.latent.source_dtype().as_str(),
        token_count: artifact.token_count() as u64,
        mode: normalize_mode(&meta.mode),
        mode_alias: mode_alias(raw_meta.as_ref()),
        concept_type: meta.concept_type.clone(),
        concept_description,
        description: meta.description.clone(),
        tags: meta.tags.clone(),
        source: meta.source.clone(),
        source_shape: meta.source_shape.clone(),
        pool: meta.pool.clone(),
        optimize_steps: meta.optimize_steps,
        format_version: meta.format_version,
        prompt_hint: refmod_prompt_hint(&meta.concept_type, &meta.description),
        provenance,
        recipe: meta
            .provenance
            .as_ref()
            .and_then(|provenance| provenance.recipe.clone())
            .filter(|recipe| !recipe.is_null()),
        imports,
        extra_keys: meta.extra.keys().cloned().collect(),
    }
}

/// Upstream's prompt hint for one RefMod (`core._prompt_hint` over a single row).
pub fn refmod_prompt_hint(concept_type: &str, description: &str) -> String {
    let concept = match concept_type.trim() {
        "" => "generic",
        concept => concept,
    };
    prompt_hint([(concept, description)])
}

/// How to export a stored RefMod.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefModExportOptions {
    /// The name to write into `refmod_meta.name` (the catalog name); `None` keeps the file's.
    pub name: Option<String>,
    /// Drop the namespaced `sceneworks` provenance (and any foreign value under that key).
    pub strip_provenance: bool,
}

/// An exported RefMod: the upstream-loadable file and the equivalent legacy sidecar.
#[derive(Debug, Clone, PartialEq)]
pub struct RefModExport {
    /// `<file_stem>.safetensors`: one `latent` tensor and `refmod_meta` in the header.
    pub bytes: Vec<u8>,
    /// The `refmod_meta` object as plain JSON (upstream's legacy `<file_stem>.json`).
    pub sidecar: String,
    pub file_stem: String,
}

impl RefModExport {
    pub fn file_name(&self) -> String {
        format!("{}.{REFMOD_FILE_EXTENSION}", self.file_stem)
    }

    pub fn sidecar_file_name(&self) -> String {
        format!("{}.{REFMOD_SIDECAR_EXTENSION}", self.file_stem)
    }
}

/// Export a stored RefMod as a file upstream's loader accepts. The latent is written unchanged in
/// its stored dtype; the legacy mode spelling and every unknown key are kept.
pub fn export_refmod_artifact(
    bytes: &[u8],
    options: &RefModExportOptions,
) -> Result<RefModExport, RefModImportRefusal> {
    let mut artifact = RefModArtifact::read_safetensors_bytes(bytes, None, "refmod")
        .map_err(|error| classify_refmod_error(&error))?;
    let latent = refmod_latent_sha256(&artifact);
    let (raw_meta, _) = raw_refmod_meta(bytes, None);
    if let Some(alias) = mode_alias(raw_meta.as_ref()) {
        artifact.meta.mode = alias;
    }
    if let Some(name) = options.name.as_deref() {
        let name = sanitize_refmod_name(name);
        if !name.is_empty() {
            artifact.meta.name = name;
        }
    }
    if options.strip_provenance {
        artifact.meta.provenance = None;
        artifact.meta.extra.remove(SCENEWORKS_PROVENANCE_KEY);
    }
    let out = artifact.to_safetensors_bytes();
    let check = RefModArtifact::read_safetensors_bytes(&out, None, "refmod")
        .map_err(|error| classify_refmod_error(&error))?;
    if refmod_latent_sha256(&check) != latent {
        return Err(RefModImportRefusal::new(
            "invalid_refmod",
            "Exporting this RefMod would change its latent values, so it was refused.",
        ));
    }
    Ok(RefModExport {
        bytes: out,
        sidecar: artifact.meta.to_json_string(),
        file_stem: refmod_export_file_stem(&artifact.meta.name),
    })
}

/// A file stem safe on every platform and in a download header, derived from a RefMod name the way
/// upstream names saved mods (`<name>.safetensors`, path separators replaced).
pub fn refmod_export_file_stem(name: &str) -> String {
    let cleaned: String = sanitize_refmod_name(name)
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .take(REFMOD_MAX_NAME_CHARS)
        .collect();
    let trimmed = cleaned.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        "refmod".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// The catalog name for an import: the requested name, else the file's `refmod_meta.name` (which
/// upstream defaults to the file stem), sanitized like upstream and bounded.
pub fn refmod_import_name(
    requested: Option<&str>,
    inspection: &RefModInspection,
) -> Result<String, RefModImportRefusal> {
    if let Some(requested) = requested {
        let name = sanitize_refmod_name(requested);
        if name.is_empty() {
            return Err(RefModImportRefusal::new(
                "bad_name",
                "A RefMod name must not be empty",
            ));
        }
        if name.chars().count() > REFMOD_MAX_NAME_CHARS {
            return Err(RefModImportRefusal::new(
                "bad_name",
                format!("A RefMod name must be at most {REFMOD_MAX_NAME_CHARS} characters"),
            ));
        }
        return Ok(name);
    }
    let name: String = sanitize_refmod_name(&inspection.name)
        .chars()
        .take(REFMOD_MAX_NAME_CHARS)
        .collect();
    Ok(if name.trim().is_empty() {
        "Imported RefMod".to_owned()
    } else {
        name.trim().to_owned()
    })
}

/// `base`, or `base (2)`, `base (3)`… — the first name no existing entry uses (case-insensitive),
/// so an import never shadows or replaces a RefMod of the same name.
pub fn unique_refmod_name<'a>(base: &str, existing: impl IntoIterator<Item = &'a str>) -> String {
    let taken = existing
        .into_iter()
        .map(|name| name.trim().to_lowercase())
        .collect::<std::collections::HashSet<_>>();
    if !taken.contains(&base.trim().to_lowercase()) {
        return base.to_owned();
    }
    for n in 2usize.. {
        let suffix = format!(" ({n})");
        let room = REFMOD_MAX_NAME_CHARS.saturating_sub(suffix.chars().count());
        let stem: String = base.chars().take(room).collect();
        let candidate = format!("{}{suffix}", stem.trim_end());
        if !taken.contains(&candidate.to_lowercase()) {
            return candidate;
        }
    }
    unreachable!("an unbounded counter always finds a free name")
}

/// The catalog entry for an imported RefMod. `artifact_path` is the data-relative artifact path;
/// `artifact_sha256`/`artifact_bytes` describe the published file.
#[allow(clippy::too_many_arguments)]
pub fn refmod_import_catalog_entry(
    id: &str,
    name: &str,
    prepared: &PreparedRefModImport,
    artifact_path: &str,
    artifact_file: &str,
    artifact_sha256: &str,
    model_id: &str,
    family: &str,
    now: &str,
) -> Value {
    let inspection = &prepared.inspection;
    let mut entry = json!({
        "id": id,
        "name": name,
        "origin": "import",
        "description": inspection.description,
        "conceptType": inspection.concept_type,
        "tags": inspection.tags,
        "mode": inspection.mode,
        "kind": inspection.kind,
        "latent": {
            "t": inspection.latent_shape[2],
            "h": inspection.latent_shape[3],
            "w": inspection.latent_shape[4],
        },
        "tokenCount": inspection.token_count,
        "baseModel": model_id,
        "family": family,
        "source": {"provider": "import", "path": artifact_path},
        "files": [artifact_file],
        "artifactSha256": artifact_sha256,
        "artifactBytes": prepared.bytes.len(),
        "latentSha256": prepared.latent_sha256,
        "import": prepared.import,
        "importEmbedded": prepared.embedded,
        "createdAt": now,
        "updatedAt": now,
    });
    let object = entry.as_object_mut().expect("entry is an object");
    if let Some(alias) = &inspection.mode_alias {
        object.insert("modeAlias".to_owned(), json!(alias));
    }
    if let Some(description) = &inspection.concept_description {
        object.insert("conceptDescription".to_owned(), json!(description));
    }
    // A SceneWorks-created RefMod carries its creation recipe; keeping it lets "Reuse recipe"
    // work on the imported copy.
    if let Some(recipe) = inspection
        .recipe
        .as_ref()
        .and_then(|recipe| super::recipe_from_value(Some(recipe)).ok())
    {
        object.insert("recipe".to_owned(), json!(recipe));
    }
    if let Some(provenance) = &inspection.provenance {
        object.insert("provenance".to_owned(), provenance.clone());
    }
    entry
}

/// A relink: the bytes to publish for an existing catalog entry, and what the file declares (the
/// catalog refreshes its description, concept, tags, mode and geometry from it).
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedRefModRelink {
    pub bytes: Vec<u8>,
    pub latent_sha256: String,
    /// Whether the file was the catalog's exact artifact (published verbatim).
    pub exact: bool,
    /// The import record, for a file that is not the exact artifact.
    pub import: Option<Value>,
    pub inspection: RefModInspection,
}

/// Re-attach catalog `entry` (whose file was removed, moved or changed) to `source`. Accepted only
/// when `source` is the entry's exact artifact (`artifactSha256`) or carries the same latent
/// (`latentSha256`); anything else is a different RefMod and is refused — import it instead. A
/// same-latent file without SceneWorks provenance of its own (the original community file) is
/// stored with the entry's provenance, so the recipe and source fingerprints are not lost.
pub fn prepare_refmod_relink(
    entry: &Value,
    source: &RefModImportSource,
    relinked_at: &str,
) -> Result<PreparedRefModRelink, RefModImportRefusal> {
    let prepared = prepare_import(source, relinked_at, entry.get("provenance"))?;
    let label = entry
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| entry.get("id").and_then(Value::as_str))
        .unwrap_or("this RefMod");
    if entry.get("artifactSha256").and_then(Value::as_str) == Some(prepared.source_sha256.as_str())
    {
        // The exact stored file: described by its own bytes (what `prepared` inspected was the
        // rewritten copy, so inspect the original).
        let inspection = inspect_refmod_artifact(&source.bytes)?;
        return Ok(PreparedRefModRelink {
            bytes: source.bytes.clone(),
            latent_sha256: prepared.latent_sha256,
            exact: true,
            import: None,
            inspection,
        });
    }
    match entry.get("latentSha256").and_then(Value::as_str) {
        Some(expected) if expected == prepared.latent_sha256 => Ok(PreparedRefModRelink {
            bytes: prepared.bytes,
            latent_sha256: prepared.latent_sha256,
            exact: false,
            import: Some(prepared.import),
            inspection: prepared.inspection,
        }),
        Some(_) => Err(RefModImportRefusal::new(
            "relink_mismatch",
            format!(
                "'{}' holds a different RefMod latent than '{label}', so it cannot replace its \
                 file. Import it as a new RefMod instead.",
                source.file_name
            ),
        )),
        None => Err(RefModImportRefusal::new(
            "relink_mismatch",
            format!(
                "'{}' is not the saved file of '{label}'. This RefMod records no latent \
                 fingerprint, so only its exact original file can be relinked; import the file as \
                 a new RefMod instead.",
                source.file_name
            ),
        )),
    }
}

/// The catalog fields a file's metadata determines, refreshed on relink (the entry's name, id,
/// scope and provenance stay the catalog's).
pub fn refmod_catalog_metadata(inspection: &RefModInspection) -> Map<String, Value> {
    let mut fields = Map::new();
    fields.insert("description".to_owned(), json!(inspection.description));
    fields.insert("conceptType".to_owned(), json!(inspection.concept_type));
    fields.insert(
        "conceptDescription".to_owned(),
        inspection
            .concept_description
            .as_ref()
            .map_or(Value::Null, |description| json!(description)),
    );
    fields.insert("tags".to_owned(), json!(inspection.tags));
    fields.insert("mode".to_owned(), json!(inspection.mode));
    fields.insert(
        "modeAlias".to_owned(),
        inspection
            .mode_alias
            .as_ref()
            .map_or(Value::Null, |alias| json!(alias)),
    );
    fields.insert("kind".to_owned(), json!(inspection.kind));
    fields.insert(
        "latent".to_owned(),
        json!({
            "t": inspection.latent_shape[2],
            "h": inspection.latent_shape[3],
            "w": inspection.latent_shape[4],
        }),
    );
    fields.insert("tokenCount".to_owned(), json!(inspection.token_count));
    fields
}

#[cfg(test)]
#[path = "portable_tests.rs"]
mod tests;
