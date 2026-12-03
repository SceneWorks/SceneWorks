//! Atomic RefMod artifact publication (SW-F281 D3).
//!
//! `temp file → fsync → validate the bytes on disk → cancel checkpoint → rename → fsync parent`.
//! The final `<data>/refmods/<id>/<id>.safetensors` therefore only ever appears complete and
//! validated; a failure or a cancel before the rename leaves no final file (the temporary file is
//! removed on drop, and an artifact directory this call created is removed again). Publication is
//! idempotent per id: a retried job re-publishes the same path, replacing the earlier bytes.
//! Cataloguing is the API registrar's job, after the worker reports completion.
//!
//! Every write and delete refuses a symlinked `<data>/refmods` root or `<data>/refmods/<id>`
//! directory, so a link planted there cannot redirect an artifact write or a recursive delete.
//! What a crash leaves behind (a `.refmod-*.partial` temporary, a `.deleting-*` tombstone, or a
//! published directory no catalog entry or live job owns) is reclaimed by [`sweep_refmod_artifacts`].

use super::engine::{RefModArtifactFacts, RefModEngine, RefModEngineError};
use super::REFMOD_DATA_DIR;
use super::{refmod_artifact_dir, refmod_artifact_path, validate_refmod_id, RefModError};
use std::collections::HashSet;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

const PARTIAL_PREFIX: &str = ".refmod-";
const PARTIAL_SUFFIX: &str = ".partial";
const TOMBSTONE_PREFIX: &str = ".deleting-";

/// A published, validated artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct PublishedRefModArtifact {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
    pub facts: RefModArtifactFacts,
    /// Whether the bytes were STAGED beside an already-published artifact rather than renamed
    /// over it ([`publish_refmod_artifact_staged`]): `path` is then the staged file, and the
    /// artifact itself changes only when [`commit_staged_refmod_artifact`] swaps it in.
    pub staged: bool,
}

/// The file a staged replacement of RefMod `id` is written to, in the RefMod's own directory. It
/// is a `.refmod-*.partial`, so one a crash leaves behind is reclaimed by the sweep.
pub fn refmod_staged_artifact_path(data_dir: &Path, id: &str) -> Result<PathBuf, RefModError> {
    Ok(refmod_artifact_dir(data_dir, id)?.join(format!("{PARTIAL_PREFIX}staged{PARTIAL_SUFFIX}")))
}

/// [`publish_refmod_artifact`] for a job that may re-publish a RefMod that is already published
/// (SW-6062, a batch retry that extracts an item again): when `<id>.safetensors` already exists,
/// the validated bytes are written to [`refmod_staged_artifact_path`] instead, so the published
/// artifact — and every catalog entry and pinned job that names its digest — stays exactly as it
/// is until the registrar accepts the new bytes and [`commit_staged_refmod_artifact`] swaps them
/// in. A RefMod with no published artifact yet is published in place as before.
pub fn publish_refmod_artifact_staged(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    id: &str,
    artifact: &[u8],
    is_canceled: &dyn Fn() -> bool,
) -> Result<PublishedRefModArtifact, RefModPublishError> {
    let final_path = refmod_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let dir = checked_refmod_dir(data_dir, id)?;
    if !final_path.is_file() {
        return publish_refmod_artifact(engine, data_dir, id, artifact, is_canceled);
    }
    let staged =
        refmod_staged_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let mut published = publish_into(engine, &dir, &staged, artifact, is_canceled)?;
    published.staged = true;
    Ok(published)
}

/// Swap RefMod `id`'s staged bytes in as its artifact, once the registrar has accepted them: the
/// staged file must still have `expected_sha256` (the digest the registrar verified), then it is
/// renamed over `<id>.safetensors` and the directory is synced. An error means the artifact was not
/// replaced: once the rename succeeds, a failed directory sync is only logged, so a caller never
/// restores the earlier catalog entry over the new bytes.
pub fn commit_staged_refmod_artifact(
    data_dir: &Path,
    id: &str,
    expected_sha256: &str,
) -> Result<(), RefModPublishError> {
    checked_refmod_dir(data_dir, id)?;
    let staged =
        refmod_staged_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let final_path = refmod_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let actual = crate::hashing::sha256_file(&staged)?;
    if !actual.eq_ignore_ascii_case(expected_sha256) {
        return Err(RefModPublishError::Io(std::io::Error::other(format!(
            "the staged RefMod {} no longer has the registered digest",
            staged.display()
        ))));
    }
    std::fs::rename(&staged, &final_path)?;
    if let Err(error) = crate::fsutil::sync_parent_directory(&final_path) {
        tracing::warn!(
            event = "refmod_staged_commit_sync_failed",
            refModId = %id,
            error = %error,
            "a RefMod's artifact was replaced but its directory could not be synced"
        );
    }
    Ok(())
}

/// Remove RefMod `id`'s staged bytes (the registrar refused them). Missing is not an error.
pub fn discard_staged_refmod_artifact(data_dir: &Path, id: &str) -> Result<(), RefModPublishError> {
    checked_refmod_dir(data_dir, id)?;
    let staged =
        refmod_staged_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    match std::fs::remove_file(&staged) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(()),
    }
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
    /// `<data>/refmods` or the RefMod's directory is a symlink; nothing is written through it.
    UnsafePath(PathBuf),
    Io(std::io::Error),
}

impl fmt::Display for RefModPublishError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId(error) => write!(formatter, "{error}"),
            Self::Invalid(error) => write!(formatter, "RefMod artifact failed validation: {error}"),
            Self::Canceled => formatter.write_str("RefMod publication canceled"),
            Self::UnsafePath(path) => write!(
                formatter,
                "{} is a symbolic link; RefMods are only written to a real directory. Replace \
                 the link with a directory (or move the data directory) and try again.",
                path.display()
            ),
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

fn refuse_symlink(path: &Path) -> Result<(), RefModPublishError> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(RefModPublishError::UnsafePath(path.to_path_buf()))
        }
        _ => Ok(()),
    }
}

/// `<data>/refmods/<id>/`, refusing a symlinked root or RefMod directory.
pub(super) fn checked_refmod_dir(data_dir: &Path, id: &str) -> Result<PathBuf, RefModPublishError> {
    let dir = refmod_artifact_dir(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    refuse_symlink(&data_dir.join(REFMOD_DATA_DIR))?;
    refuse_symlink(&dir)?;
    Ok(dir)
}

/// Publish `artifact` as RefMod `id` under `data_dir`. See the module docs for the protocol.
pub fn publish_refmod_artifact(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    id: &str,
    artifact: &[u8],
    is_canceled: &dyn Fn() -> bool,
) -> Result<PublishedRefModArtifact, RefModPublishError> {
    let dir = checked_refmod_dir(data_dir, id)?;
    let final_path = refmod_artifact_path(data_dir, id).map_err(RefModPublishError::InvalidId)?;
    let created_dir = !dir.exists();
    std::fs::create_dir_all(&dir)?;
    // Re-check after creation: a link swapped in between the check and `create_dir_all` (which
    // follows links) must not receive the artifact either.
    checked_refmod_dir(data_dir, id)?;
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
        .prefix(PARTIAL_PREFIX)
        .suffix(PARTIAL_SUFFIX)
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
        staged: false,
    })
}

/// A published RefMod read back for consumption, validated by the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedRefModArtifact {
    pub id: String,
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    pub facts: RefModArtifactFacts,
    /// The file's SHA-256 when the reader computed it (`load_catalogued_refmod_artifact` always
    /// does, once), so a caller that records the digest never hashes the bytes a second time.
    pub sha256: Option<String>,
}

/// Read RefMod `id`'s artifact from its recomputed location and validate it with `engine`. The one
/// read path every consumer (API submission check, worker conditioning) shares, so a missing or
/// invalid file is refused the same way everywhere.
pub fn load_refmod_artifact(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    id: &str,
) -> Result<LoadedRefModArtifact, RefModPublishError> {
    checked_refmod_dir(data_dir, id)?;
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
        sha256: None,
    })
}

/// Remove RefMod `id`'s artifact directory. Missing is not an error.
pub fn discard_refmod_artifact(data_dir: &Path, id: &str) -> Result<(), RefModPublishError> {
    let dir = checked_refmod_dir(data_dir, id)?;
    match std::fs::remove_dir_all(&dir) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(RefModPublishError::Io(error)),
    }
}

/// The first step of a catalog delete: move RefMod `id`'s directory aside to a tombstone in the
/// same root, so a later failure can [`restore_refmod_tombstone`] it and a crash leaves a tombstone
/// the sweep reclaims — never a catalog entry without its file. `None` when there is no directory.
pub fn tombstone_refmod_artifact(
    data_dir: &Path,
    id: &str,
) -> Result<Option<PathBuf>, RefModPublishError> {
    let dir = checked_refmod_dir(data_dir, id)?;
    if !dir.exists() {
        return Ok(None);
    }
    let tombstone = data_dir.join(REFMOD_DATA_DIR).join(format!(
        "{TOMBSTONE_PREFIX}{id}-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::rename(&dir, &tombstone)?;
    Ok(Some(tombstone))
}

/// Undo [`tombstone_refmod_artifact`] when the catalog delete did not happen.
pub fn restore_refmod_tombstone(
    data_dir: &Path,
    id: &str,
    tombstone: &Path,
) -> Result<(), RefModPublishError> {
    let dir = checked_refmod_dir(data_dir, id)?;
    std::fs::rename(tombstone, dir)?;
    Ok(())
}

/// The last step of a catalog delete: remove the tombstone. A failure leaves only a tombstone.
pub fn purge_refmod_tombstone(tombstone: &Path) -> Result<(), RefModPublishError> {
    match std::fs::remove_dir_all(tombstone) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(RefModPublishError::Io(error)),
    }
}

/// What [`sweep_refmod_artifacts`] removed.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RefModSweepReport {
    pub partial_files: usize,
    pub tombstones: usize,
    pub orphan_dirs: usize,
    /// Staged re-creations the catalog already records, swapped in by the sweep (SW-6062).
    pub rolled_forward: usize,
}

/// Finish a staged swap a crash interrupted (SW-6062): the registrar recorded the staged bytes'
/// digest in the catalog and the record was stored, but the process stopped before the rename.
/// When `<id>/.refmod-staged.partial` has exactly the catalog digest and the artifact does not, the
/// rename is completed. Returns whether the staged file is the catalog's bytes (so it must never be
/// deleted as a stale partial) and whether it was rolled forward.
fn roll_forward_staged(
    dir: &Path,
    id: &str,
    catalog_sha256: &str,
) -> std::io::Result<(bool, bool)> {
    let staged = dir.join(format!("{PARTIAL_PREFIX}staged{PARTIAL_SUFFIX}"));
    if !staged.is_file() {
        return Ok((false, false));
    }
    if !crate::hashing::sha256_file(&staged)?.eq_ignore_ascii_case(catalog_sha256) {
        return Ok((false, false));
    }
    let artifact = dir.join(super::refmod_artifact_file_name(id));
    let current = crate::hashing::sha256_file(&artifact).ok();
    if current
        .as_deref()
        .is_some_and(|sha| sha.eq_ignore_ascii_case(catalog_sha256))
    {
        // Both hold the catalog's bytes: the staged copy is a leftover duplicate.
        return Ok((false, false));
    }
    std::fs::rename(&staged, &artifact)?;
    crate::fsutil::sync_parent_directory(&artifact)?;
    Ok((true, true))
}

fn older_than(path: &Path, min_age: Duration) -> bool {
    std::fs::symlink_metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| SystemTime::now().duration_since(modified).ok())
        .is_some_and(|age| age >= min_age)
}

/// Reclaim what an interrupted publish or delete left under `<data>/refmods`: stale
/// `.refmod-*.partial` temporaries, `.deleting-*` tombstones, and published RefMod directories
/// that neither the catalog (`catalog` — id → recorded artifact digest) nor a live or completed
/// creation job (`owned_ids`) owns. Only entries older than `min_age` are touched, so an in-flight
/// publish is never raced. A symlinked root is left alone (and nothing under it is deleted).
///
/// First, at any age, a staged re-creation whose digest the catalog already records is swapped in
/// ([`commit_staged_refmod_artifact`]'s rename, interrupted by a crash), and a staged file holding
/// the catalog's digest is never deleted as a stale partial.
pub fn sweep_refmod_artifacts(
    data_dir: &Path,
    catalog: &std::collections::HashMap<String, String>,
    owned_ids: &HashSet<String>,
    min_age: Duration,
) -> Result<RefModSweepReport, RefModPublishError> {
    let root = data_dir.join(REFMOD_DATA_DIR);
    refuse_symlink(&root)?;
    let mut report = RefModSweepReport::default();
    let entries = match std::fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(report),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        let mut keep_staged = false;
        if file_type.is_dir() && validate_refmod_id(&name).is_ok() {
            if let Some(sha) = catalog.get(&name).filter(|sha| !sha.is_empty()) {
                let (matches, rolled) = roll_forward_staged(&path, &name, sha)?;
                keep_staged = matches && !rolled;
                report.rolled_forward += usize::from(rolled);
            }
        }
        if !older_than(&path, min_age) {
            continue;
        }
        if name.starts_with(TOMBSTONE_PREFIX) && file_type.is_dir() {
            std::fs::remove_dir_all(&path)?;
            report.tombstones += 1;
            continue;
        }
        if !file_type.is_dir() || validate_refmod_id(&name).is_err() {
            continue;
        }
        if !catalog.contains_key(&name) && !owned_ids.contains(&name) {
            std::fs::remove_dir_all(&path)?;
            report.orphan_dirs += 1;
            continue;
        }
        for inner in std::fs::read_dir(&path)? {
            let inner = inner?;
            let inner_name = inner.file_name().to_string_lossy().into_owned();
            let staged = inner_name == format!("{PARTIAL_PREFIX}staged{PARTIAL_SUFFIX}");
            if inner_name.starts_with(PARTIAL_PREFIX)
                && inner_name.ends_with(PARTIAL_SUFFIX)
                && !(staged && keep_staged)
                && inner.file_type()?.is_file()
                && older_than(&inner.path(), min_age)
            {
                std::fs::remove_file(inner.path())?;
                report.partial_files += 1;
            }
        }
    }
    Ok(report)
}

/// Where a `ref_mod_import` job downloads its files (`<data>/cache/refmod-downloads/<job id>/`),
/// relative to the data directory. A job owns its directory: partial downloads resume there on
/// retry, and the job removes it once every file is registered or refused.
pub const REFMOD_DOWNLOAD_CACHE_DIR: &str = "cache/refmod-downloads";

/// Remove download-import work directories under `root` (`<data>/cache/refmod-downloads`) that no
/// live `ref_mod_import` job (`live_job_ids`) owns and that are older than `min_age`. A symlinked
/// root or entry is left alone. Returns how many were removed.
pub fn sweep_refmod_download_dirs(
    root: &Path,
    live_job_ids: &HashSet<String>,
    min_age: Duration,
) -> std::io::Result<usize> {
    if std::fs::symlink_metadata(root).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
        return Ok(0);
    }
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut removed = 0;
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if entry.file_type()?.is_symlink()
            || live_job_ids.contains(&name)
            || !older_than(&path, min_age)
        {
            continue;
        }
        if entry.file_type()?.is_dir() {
            std::fs::remove_dir_all(&path)?;
        } else {
            std::fs::remove_file(&path)?;
        }
        removed += 1;
    }
    Ok(removed)
}
