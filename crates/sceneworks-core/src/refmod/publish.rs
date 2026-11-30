//! Atomic RefMod artifact publication (SW-F281 D3).
//!
//! `temp file → fsync → validate the bytes on disk → cancel checkpoint → rename → fsync parent`.
//! The final `<data>/refmods/<id>/<id>.safetensors` therefore only ever appears complete and
//! validated; a failure or a cancel before the rename leaves no final file (the temporary file is
//! removed on drop, and an artifact directory this call created is removed again). Publication is
//! idempotent per id: a retried job re-publishes the same path, replacing the earlier bytes.
//! Cataloguing is the API registrar's job, after the worker reports completion.

use super::engine::{RefModArtifactFacts, RefModEngine, RefModEngineError};
use super::{refmod_artifact_dir, refmod_artifact_path, RefModError};
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};

/// A published, validated artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct PublishedRefModArtifact {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
    pub facts: RefModArtifactFacts,
}

/// Why publication published nothing.
#[derive(Debug)]
pub enum RefModPublishError {
    /// The id is not a valid RefMod id.
    InvalidId(RefModError),
    /// The engine rejected the written bytes.
    Invalid(RefModEngineError),
    /// The cancel checkpoint before the rename tripped.
    Canceled,
    Io(std::io::Error),
}

impl fmt::Display for RefModPublishError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId(error) => write!(formatter, "{error}"),
            Self::Invalid(error) => write!(formatter, "RefMod artifact failed validation: {error}"),
            Self::Canceled => formatter.write_str("RefMod publication canceled"),
            Self::Io(error) => write!(formatter, "RefMod artifact write failed: {error}"),
        }
    }
}

impl std::error::Error for RefModPublishError {}

impl From<std::io::Error> for RefModPublishError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Publish `artifact` as RefMod `id` under `data_dir`. See the module docs for the protocol.
pub fn publish_refmod_artifact(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    id: &str,
    artifact: &[u8],
    is_canceled: &dyn Fn() -> bool,
) -> Result<PublishedRefModArtifact, RefModPublishError> {
    let dir = refmod_artifact_dir(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let final_path = refmod_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let created_dir = !dir.exists();
    std::fs::create_dir_all(&dir)?;
    let outcome = publish_into(engine, &dir, &final_path, artifact, is_canceled);
    if outcome.is_err() && created_dir {
        // Leave nothing behind for a RefMod that was never published. `remove_dir` refuses a
        // non-empty directory, so a concurrent publication's file is never touched.
        let _ = std::fs::remove_dir(&dir);
    }
    outcome
}

fn publish_into(
    engine: &dyn RefModEngine,
    dir: &Path,
    final_path: &Path,
    artifact: &[u8],
    is_canceled: &dyn Fn() -> bool,
) -> Result<PublishedRefModArtifact, RefModPublishError> {
    let mut temporary = tempfile::Builder::new()
        .prefix(".refmod-")
        .suffix(".partial")
        .tempfile_in(dir)?;
    temporary.write_all(artifact)?;
    crate::fsutil::sync_file(temporary.as_file())?;
    // Validate what is on disk, not the caller's buffer: the bytes that will be renamed into place
    // are exactly the bytes the engine accepted.
    let written = std::fs::read(temporary.path())?;
    let facts = engine
        .validate_artifact(&written)
        .map_err(RefModPublishError::Invalid)?;
    if is_canceled() {
        return Err(RefModPublishError::Canceled);
    }
    temporary
        .persist(final_path)
        .map_err(|error| RefModPublishError::Io(error.error))?;
    crate::fsutil::sync_parent_directory(final_path)?;
    Ok(PublishedRefModArtifact {
        path: final_path.to_path_buf(),
        sha256: crate::hashing::sha256_bytes(&written),
        bytes: written.len() as u64,
        facts,
    })
}

/// A published RefMod read back for consumption, validated by the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedRefModArtifact {
    pub id: String,
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    pub facts: RefModArtifactFacts,
}

/// Read RefMod `id`'s artifact from its recomputed location and validate it with `engine`. The one
/// read path every consumer (API submission check, worker conditioning) shares, so a missing or
/// invalid file is refused the same way everywhere.
pub fn load_refmod_artifact(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    id: &str,
) -> Result<LoadedRefModArtifact, RefModPublishError> {
    let path = refmod_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let bytes = std::fs::read(&path)?;
    let facts = engine
        .validate_artifact(&bytes)
        .map_err(RefModPublishError::Invalid)?;
    Ok(LoadedRefModArtifact {
        id: id.to_owned(),
        path,
        bytes,
        facts,
    })
}

/// Remove RefMod `id`'s artifact directory (catalog delete). Missing is not an error.
pub fn discard_refmod_artifact(data_dir: &Path, id: &str) -> Result<(), RefModPublishError> {
    let dir = refmod_artifact_dir(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    match std::fs::remove_dir_all(&dir) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(RefModPublishError::Io(error)),
    }
}
