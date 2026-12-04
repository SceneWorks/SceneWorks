//! The RefMod catalog's view of its artifacts (SW-6058): is each entry's file present, unchanged
//! and usable?
//!
//! A catalog entry records `artifactSha256`, the digest of the file it published. Its artifact is
//!
//! * **installed** — the file at `<data>/refmods/<id>/<id>.safetensors` has that digest;
//! * **missing** — the file was removed or moved (or its directory is a symbolic link, which is
//!   never followed); or
//! * **stale** — a file is there but its digest differs: it changed since it was saved.
//!
//! Only an installed artifact is ever selected or rendered. [`load_catalogued_refmod_artifact`] is
//! the one gate the API (video submission, retry, duplicate) and the worker (before any model load)
//! both pass, so a missing, stale, corrupt or uncatalogued RefMod is refused the same way, with the
//! same actionable message, everywhere.

use super::engine::{RefModEngine, RefModEngineError};
use super::publish::{checked_refmod_dir, LoadedRefModArtifact, RefModPublishError};
use super::{
    refmod_artifact_file_name, refmod_artifact_path, REFMOD_MANIFEST_FILE,
    REFMOD_PROJECT_MANIFEST_FILE,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

/// An entry's artifact state, as the catalog reports it (`installState` on the wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RefModArtifactStatus {
    Installed,
    Missing,
    Stale,
}

impl RefModArtifactStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Installed => "installed",
            Self::Missing => "missing",
            Self::Stale => "stale",
        }
    }
}

/// An entry's artifact state with the reason a non-installed artifact is unusable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModArtifactState {
    pub status: RefModArtifactStatus,
    /// What is wrong and what to do, for a missing or stale artifact.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// The digest of the file on disk, when one was read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_sha256: Option<String>,
}

/// What identifies one version of a file for the digest cache: length, modification time, and on
/// Unix the device, inode and status-change time — so a file replaced by another of the same size
/// and (restored) mtime, or rewritten in place, is hashed again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileVersion {
    len: u64,
    modified: SystemTime,
    dev: u64,
    ino: u64,
    ctime: (i64, i64),
}

impl FileVersion {
    fn of(metadata: &std::fs::Metadata) -> std::io::Result<Self> {
        #[cfg(unix)]
        let (dev, ino, ctime) = {
            use std::os::unix::fs::MetadataExt;
            (
                metadata.dev(),
                metadata.ino(),
                (metadata.ctime(), metadata.ctime_nsec()),
            )
        };
        #[cfg(not(unix))]
        let (dev, ino, ctime) = (0, 0, (0, 0));
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified()?,
            dev,
            ino,
            ctime,
        })
    }
}

/// File version → digest, per artifact path, so listing the catalog hashes each file once per
/// change rather than on every read.
type DigestCache = HashMap<PathBuf, (FileVersion, String)>;
static DIGESTS: LazyLock<Mutex<DigestCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));
const DIGEST_CACHE_LIMIT: usize = 4096;

fn cached_sha256(path: &Path) -> std::io::Result<String> {
    let version = FileVersion::of(&std::fs::metadata(path)?)?;
    if let Some((cached, sha)) = DIGESTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(path)
    {
        if *cached == version {
            return Ok(sha.clone());
        }
    }
    let sha = crate::hashing::sha256_file(path)?;
    let mut cache = DIGESTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if cache.len() >= DIGEST_CACHE_LIMIT {
        cache.clear();
    }
    cache.insert(path.to_path_buf(), (version, sha.clone()));
    Ok(sha)
}

/// How a catalog entry is named in a refusal: `“name” (id)`, or `'id'`.
pub fn refmod_entry_label(entry: &Value, id: &str) -> String {
    match entry.get("name").and_then(Value::as_str).map(str::trim) {
        Some(name) if !name.is_empty() => format!("“{name}” ({id})"),
        _ => format!("'{id}'"),
    }
}

/// The remedy every missing/stale message names, in API and UI terms.
fn remedy(id: &str) -> String {
    format!(
        "Relink it to its file (Training Studio → RefMod → Relink, POST /api/v1/ref-mods/{id}/relink \
         or the relink_ref_mod MCP tool) or remove it from the catalog."
    )
}

/// Why RefMod `id`'s directory is refused, without the machine's own path to it: these messages
/// reach the browser, MCP clients and job records.
fn unsafe_dir_detail(id: &str, error: RefModPublishError) -> String {
    match error {
        RefModPublishError::UnsafePath(_) => format!(
            "its library folder is a symbolic link, and {} is only read from a real directory",
            refmod_artifact_file_name(id)
        ),
        other => other.to_string(),
    }
}

fn missing_message(label: &str, id: &str, detail: &str) -> String {
    format!(
        "RefMod {label} is missing its file — {detail}. It was removed or moved, so it cannot be \
         used. {}",
        remedy(id)
    )
}

fn stale_message(label: &str, id: &str) -> String {
    format!(
        "RefMod {label} changed on disk since it was saved (its file no longer matches the \
         recorded digest), so it is not used. {}",
        remedy(id)
    )
}

/// The state of catalog `entry`'s artifact under `data_dir`. Never reads more than the file's
/// digest (cached per change).
pub fn refmod_artifact_state(data_dir: &Path, entry: &Value) -> RefModArtifactState {
    let id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
    let label = refmod_entry_label(entry, id);
    let missing = |detail: String| RefModArtifactState {
        status: RefModArtifactStatus::Missing,
        message: Some(missing_message(&label, id, &detail)),
        actual_sha256: None,
    };
    if let Err(error) = checked_refmod_dir(data_dir, id) {
        return missing(unsafe_dir_detail(id, error));
    }
    let Ok(path) = refmod_artifact_path(data_dir, id) else {
        return missing(format!("'{id}' is not a RefMod id"));
    };
    if !path.is_file() {
        return missing(format!("{} does not exist", refmod_artifact_file_name(id)));
    }
    let actual = match cached_sha256(&path) {
        Ok(actual) => actual,
        Err(error) => {
            return missing(format!(
                "{} cannot be read ({error})",
                refmod_artifact_file_name(id)
            ))
        }
    };
    match entry.get("artifactSha256").and_then(Value::as_str) {
        Some(expected) if !expected.eq_ignore_ascii_case(&actual) => RefModArtifactState {
            status: RefModArtifactStatus::Stale,
            message: Some(stale_message(&label, id)),
            actual_sha256: Some(actual),
        },
        _ => RefModArtifactState {
            status: RefModArtifactStatus::Installed,
            message: None,
            actual_sha256: Some(actual),
        },
    }
}

/// The user-global catalog, `<config>/manifests/user.refmods.jsonc` (artifacts under
/// `<data>/refmods/`).
pub fn refmod_global_manifest_path(config_dir: &Path) -> PathBuf {
    config_dir.join("manifests").join(REFMOD_MANIFEST_FILE)
}

/// A project's catalog, `<project>/refmods/manifest.jsonc` (artifacts under `<project>/refmods/`,
/// the same `<base>/refmods/<id>/<id>.safetensors` layout as the global library).
pub fn refmod_project_manifest_path(project_root: &Path) -> PathBuf {
    project_root
        .join(super::REFMOD_DATA_DIR)
        .join(REFMOD_PROJECT_MANIFEST_FILE)
}

/// The catalog entry with `id`, if any.
pub fn find_refmod_entry<'a>(entries: &'a [Value], id: &str) -> Option<&'a Value> {
    entries
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(id))
}

/// Why a selected RefMod cannot be used. Every variant's message names the RefMod and the remedy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefModCatalogRefusal {
    /// No catalog entry has this id (deleted, or never created).
    /// `label` is the name the request recorded ([`refmod_entry_label`]): no entry is left to ask.
    NotCatalogued { label: String },
    /// The entry's file is gone or unreachable.
    Missing { id: String, message: String },
    /// The file changed since it was saved.
    Stale { id: String, message: String },
    /// The file is unchanged but the engine refuses it.
    Invalid { id: String, message: String },
    /// This build links no RefMod engine.
    EngineUnavailable(String),
}

impl RefModCatalogRefusal {
    /// A stable machine code for the API.
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotCatalogued { .. } => "refmod_not_found",
            Self::Missing { .. } => "refmod_missing",
            Self::Stale { .. } => "refmod_stale",
            Self::Invalid { .. } => "refmod_invalid",
            Self::EngineUnavailable(_) => "refmod_engine_unavailable",
        }
    }
}

impl fmt::Display for RefModCatalogRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCatalogued { label } => write!(
                formatter,
                "RefMod {label} was not found. Choose a saved RefMod (GET /api/v1/ref-mods), or \
                 create or import one in Training Studio → RefMod."
            ),
            Self::Missing { message, .. }
            | Self::Stale { message, .. }
            | Self::Invalid { message, .. }
            | Self::EngineUnavailable(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for RefModCatalogRefusal {}

/// Read RefMod `id` from `<base>/refmods/<id>/<id>.safetensors` for use, refusing anything but an
/// unchanged, valid artifact: a missing or unreachable file, a file whose digest differs from
/// `expected_sha256` (the catalog's digest at the API, the digest the API pinned on the job at the
/// worker), or one the engine refuses. The digest is checked before the engine validates, so a
/// changed file is reported as changed rather than as whatever it now is. `label` names the
/// RefMod in a refusal ([`refmod_entry_label`]).
pub fn load_catalogued_refmod_artifact(
    engine: &dyn RefModEngine,
    base_dir: &Path,
    id: &str,
    label: &str,
    expected_sha256: Option<&str>,
) -> Result<LoadedRefModArtifact, RefModCatalogRefusal> {
    let missing = |detail: String| RefModCatalogRefusal::Missing {
        id: id.to_owned(),
        message: missing_message(label, id, &detail),
    };
    checked_refmod_dir(base_dir, id).map_err(|error| missing(unsafe_dir_detail(id, error)))?;
    let path = refmod_artifact_path(base_dir, id).map_err(|error| missing(error.message))?;
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(missing(format!(
                "{} does not exist",
                refmod_artifact_file_name(id)
            )))
        }
        Err(error) => {
            return Err(missing(format!(
                "{} cannot be read ({error})",
                refmod_artifact_file_name(id)
            )))
        }
    };
    // The one digest this load computes; returned so the caller never hashes the bytes again.
    let digest = crate::hashing::sha256_bytes(&bytes);
    if let Some(expected) = expected_sha256 {
        if !expected.eq_ignore_ascii_case(&digest) {
            return Err(RefModCatalogRefusal::Stale {
                id: id.to_owned(),
                message: stale_message(label, id),
            });
        }
    }
    let facts = engine
        .validate_artifact(&bytes)
        .map_err(|error| match error {
            RefModEngineError::EngineUnavailable(detail) => {
                RefModCatalogRefusal::EngineUnavailable(detail)
            }
            other => RefModCatalogRefusal::Invalid {
                id: id.to_owned(),
                message: format!(
                    "RefMod {label} failed validation: {other}. Delete it and create or import it \
                     again."
                ),
            },
        })?;
    Ok(LoadedRefModArtifact {
        id: id.to_owned(),
        path,
        bytes,
        facts,
        sha256: Some(digest),
    })
}
