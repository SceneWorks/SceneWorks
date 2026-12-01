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
use super::publish::{checked_refmod_dir, LoadedRefModArtifact};
use super::{refmod_artifact_path, REFMOD_MANIFEST_FIELD, REFMOD_MANIFEST_FILE};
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

/// `(len, modified)` → digest, per artifact path, so listing the catalog hashes each file once per
/// change rather than on every read.
type DigestCache = HashMap<PathBuf, (u64, SystemTime, String)>;
static DIGESTS: LazyLock<Mutex<DigestCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));
const DIGEST_CACHE_LIMIT: usize = 4096;

fn cached_sha256(path: &Path) -> std::io::Result<String> {
    let metadata = std::fs::metadata(path)?;
    let key = (metadata.len(), metadata.modified()?);
    if let Some((len, modified, sha)) = DIGESTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(path)
    {
        if (*len, *modified) == key {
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
    cache.insert(path.to_path_buf(), (key.0, key.1, sha.clone()));
    Ok(sha)
}

fn entry_label(entry: &Value, id: &str) -> String {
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
         catalog's digest), so it is not used. {}",
        remedy(id)
    )
}

/// The state of catalog `entry`'s artifact under `data_dir`. Never reads more than the file's
/// digest (cached per change).
pub fn refmod_artifact_state(data_dir: &Path, entry: &Value) -> RefModArtifactState {
    let id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
    let label = entry_label(entry, id);
    let missing = |detail: String| RefModArtifactState {
        status: RefModArtifactStatus::Missing,
        message: Some(missing_message(&label, id, &detail)),
        actual_sha256: None,
    };
    if let Err(error) = checked_refmod_dir(data_dir, id) {
        return missing(error.to_string());
    }
    let Ok(path) = refmod_artifact_path(data_dir, id) else {
        return missing(format!("'{id}' is not a RefMod id"));
    };
    if !path.is_file() {
        return missing(format!("{} does not exist", path.display()));
    }
    let actual = match cached_sha256(&path) {
        Ok(actual) => actual,
        Err(error) => return missing(format!("{} cannot be read ({error})", path.display())),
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

/// `<config>/manifests/user.refmods.jsonc`.
pub fn refmod_manifest_path(config_dir: &Path) -> PathBuf {
    config_dir.join("manifests").join(REFMOD_MANIFEST_FILE)
}

/// The catalog entries as stored (no file probing). A missing manifest is an empty catalog.
pub fn read_refmod_catalog(config_dir: &Path) -> std::io::Result<Vec<Value>> {
    let path = refmod_manifest_path(config_dir);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let parsed: Value = serde_json::from_str(&sceneworks_options::jsonc::strip_jsonc_comments(
        &text,
    ))
    .map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: {error}", path.display()),
        )
    })?;
    Ok(parsed
        .get(REFMOD_MANIFEST_FIELD)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default())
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
    NotCatalogued { id: String },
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
            Self::NotCatalogued { id } => write!(
                formatter,
                "RefMod '{id}' was not found. Choose a saved RefMod (GET /api/v1/ref-mods), or \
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

/// Read RefMod `id` for use, refusing anything but an installed, valid artifact. `entry` is the
/// catalog entry the caller resolved (`None`: not catalogued). The digest is checked before the
/// engine validates, so a changed file is reported as changed rather than as whatever it now is.
pub fn load_catalogued_refmod_artifact(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    id: &str,
    entry: Option<&Value>,
) -> Result<LoadedRefModArtifact, RefModCatalogRefusal> {
    let Some(entry) = entry else {
        return Err(RefModCatalogRefusal::NotCatalogued { id: id.to_owned() });
    };
    let label = entry_label(entry, id);
    let missing = |detail: String| RefModCatalogRefusal::Missing {
        id: id.to_owned(),
        message: missing_message(&label, id, &detail),
    };
    checked_refmod_dir(data_dir, id).map_err(|error| missing(error.to_string()))?;
    let path = refmod_artifact_path(data_dir, id).map_err(|error| missing(error.message))?;
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(missing(format!("{} does not exist", path.display())))
        }
        Err(error) => {
            return Err(missing(format!(
                "{} cannot be read ({error})",
                path.display()
            )))
        }
    };
    if let Some(expected) = entry.get("artifactSha256").and_then(Value::as_str) {
        if !expected.eq_ignore_ascii_case(&crate::hashing::sha256_bytes(&bytes)) {
            return Err(RefModCatalogRefusal::Stale {
                id: id.to_owned(),
                message: stale_message(&label, id),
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
    })
}

/// [`load_catalogued_refmod_artifact`] for a process that reads the catalog from disk (the
/// worker): the entry is looked up in `<config>/manifests/user.refmods.jsonc`.
pub fn load_catalogued_refmod_artifact_from_config(
    engine: &dyn RefModEngine,
    config_dir: &Path,
    data_dir: &Path,
    id: &str,
) -> Result<LoadedRefModArtifact, RefModCatalogRefusal> {
    let entries =
        read_refmod_catalog(config_dir).map_err(|error| RefModCatalogRefusal::Missing {
            id: id.to_owned(),
            message: format!(
                "RefMod '{id}' cannot be checked: the RefMod catalog ({}) is unreadable ({error}).",
                refmod_manifest_path(config_dir).display()
            ),
        })?;
    load_catalogued_refmod_artifact(engine, data_dir, id, find_refmod_entry(&entries, id))
}
