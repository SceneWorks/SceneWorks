//! Attempt-owned private output staging, idempotent promotion, and orphan reclamation
//! (`SW-7059` / `APP-5` / `LANE-4` / PLAN §4.4).
//!
//! All shared staging path conventions, confinement checks, promotion helpers, and attempt claim
//! descriptors live in `sceneworks-core` so both `sceneworks-worker` and `apps/rust-api` enforce
//! the exact same contract without expanding `api_worker_paths.txt`.

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::safe_path::{confine_under, portable_relative_path_parts, Confinement};

/// Project-relative root directory for private per-attempt staging trees.
pub const ATTEMPT_STAGING_DIR_REL: &str = ".staging/attempts";

/// Small metadata marker written inside each `<project>/.staging/attempts/<job_id>/<attempt_id>/`
/// directory so worker startup reclamation can distinguish its own abandoned attempts from other
/// workers' active attempts.
pub const ATTEMPT_MARKER_FILENAME: &str = ".attempt.json";

/// `assetWrites` key pointing to the attempt-private staged media file before promotion.
pub const STAGED_MEDIA_PATH_KEY: &str = "stagedMediaPath";

/// `assetWrites` key holding companion files (e.g. vector `preview.png`, `comparison-512.png`,
/// `provider-terminal.json`) that must be promoted atomically alongside `stagedMediaPath`.
pub const STAGED_COMPANIONS_KEY: &str = "stagedCompanions";

/// Wire key for the claiming attempt identifier on `ClaimResponse` and `ProgressRequest.extra`.
pub const ATTEMPT_ID_KEY: &str = "attemptId";

/// Wire key for the private claiming attempt secret on `ClaimResponse` and `ProgressRequest.extra`.
pub const ATTEMPT_TOKEN_KEY: &str = "attemptToken";

/// Wire key for the idempotent terminal finalization key on `ProgressRequest.extra`.
pub const FINALIZATION_KEY_KEY: &str = "finalizationKey";

/// Server-minted attempt identity and private capability returned to the claiming worker on EVERY
/// `claim_next_job_*` independent of dynamic-source key authentication.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttemptClaim {
    pub attempt_id: String,
    pub attempt_token: String,
}

/// Companion file staged beside a primary asset (e.g., SVG preview PNG or terminal transcript).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StagedCompanionFile {
    pub staged_path: String,
    pub target_path: String,
}

/// Metadata persisted in `<attempt_dir>/.attempt.json` when staging begins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttemptStagingMarker {
    pub job_id: String,
    pub attempt_id: String,
    pub worker_id: String,
    pub created_at: String,
}

#[derive(Debug)]
pub enum AttemptStagingError {
    InvalidPath(String),
    MissingStagedFile {
        staged_path: String,
        target_path: String,
    },
    Io(io::Error),
}

impl fmt::Display for AttemptStagingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(detail) => write!(formatter, "Invalid staged path: {detail}"),
            Self::MissingStagedFile {
                staged_path,
                target_path,
            } => write!(
                formatter,
                "Staged output file '{staged_path}' is missing and target '{target_path}' was not promoted"
            ),
            Self::Io(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for AttemptStagingError {}

impl From<io::Error> for AttemptStagingError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Single path component guard for `job_id` / `attempt_id` directory segments.
pub fn is_safe_attempt_component(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

/// Return `.staging/attempts/<job_id>/<attempt_id>` after strict component validation.
pub fn attempt_staging_dir_rel(
    job_id: &str,
    attempt_id: &str,
) -> Result<String, AttemptStagingError> {
    if !is_safe_attempt_component(job_id) {
        return Err(AttemptStagingError::InvalidPath(format!(
            "unsafe job_id '{job_id}'"
        )));
    }
    if !is_safe_attempt_component(attempt_id) {
        return Err(AttemptStagingError::InvalidPath(format!(
            "unsafe attempt_id '{attempt_id}'"
        )));
    }
    Ok(format!("{ATTEMPT_STAGING_DIR_REL}/{job_id}/{attempt_id}"))
}

/// Compute the attempt-private relative path for `target_rel`:
/// `.staging/attempts/<job_id>/<attempt_id>/<target_rel>`.
pub fn staged_relative_path(
    job_id: &str,
    attempt_id: &str,
    target_rel: &str,
) -> Result<String, AttemptStagingError> {
    let prefix = attempt_staging_dir_rel(job_id, attempt_id)?;
    portable_relative_path_parts(target_rel)
        .map_err(|reason| AttemptStagingError::InvalidPath(format!("{target_rel}: {reason}")))?;
    if target_rel == ".staging" || target_rel.starts_with(".staging/") {
        return Err(AttemptStagingError::InvalidPath(format!(
            "target path must not live under .staging: {target_rel}"
        )));
    }
    Ok(format!("{prefix}/{target_rel}"))
}

/// Verify that `staged_rel` is a valid portable relative path strictly confined inside
/// `.staging/attempts/<expected_job_id>/<attempt_id>/...` and return the parsed `attempt_id`.
pub fn validate_staged_relative_path(
    staged_rel: &str,
    expected_job_id: &str,
    expected_attempt_id: Option<&str>,
) -> Result<String, AttemptStagingError> {
    portable_relative_path_parts(staged_rel)
        .map_err(|reason| AttemptStagingError::InvalidPath(format!("{staged_rel}: {reason}")))?;
    let rest = staged_rel
        .strip_prefix(&format!("{ATTEMPT_STAGING_DIR_REL}/"))
        .ok_or_else(|| {
            AttemptStagingError::InvalidPath(format!(
                "path must reside under {ATTEMPT_STAGING_DIR_REL}/: {staged_rel}"
            ))
        })?;
    let mut parts = rest.splitn(3, '/');
    let job_part = parts.next().unwrap_or_default();
    let attempt_part = parts.next().unwrap_or_default();
    let tail = parts.next().unwrap_or_default();
    if job_part != expected_job_id || !is_safe_attempt_component(job_part) {
        return Err(AttemptStagingError::InvalidPath(format!(
            "staged path job mismatch (expected '{expected_job_id}', got '{job_part}')"
        )));
    }
    if !is_safe_attempt_component(attempt_part) {
        return Err(AttemptStagingError::InvalidPath(format!(
            "unsafe staged attempt component '{attempt_part}'"
        )));
    }
    if let Some(expected_attempt) = expected_attempt_id {
        if attempt_part != expected_attempt {
            return Err(AttemptStagingError::InvalidPath(format!(
                "staged path attempt mismatch (expected '{expected_attempt}', got '{attempt_part}')"
            )));
        }
    }
    if tail.is_empty() {
        return Err(AttemptStagingError::InvalidPath(
            "staged path missing relative file tail".to_owned(),
        ));
    }
    Ok(attempt_part.to_owned())
}

/// Check whether any `assetWrites` entry declares staged files, and verify every staged path in
/// the array is confined to `(job_id, expected_attempt_id)` with one consistent attempt id.
pub fn validate_asset_writes_staging(
    asset_writes: &[Value],
    job_id: &str,
    expected_attempt_id: Option<&str>,
) -> Result<Option<String>, AttemptStagingError> {
    let mut resolved_attempt: Option<String> = None;
    for fact in asset_writes {
        if let Some(staged_val) = fact.get(STAGED_MEDIA_PATH_KEY) {
            let staged_rel = staged_val.as_str().ok_or_else(|| {
                AttemptStagingError::InvalidPath("stagedMediaPath must be a string".to_owned())
            })?;
            let attempt = validate_staged_relative_path(staged_rel, job_id, expected_attempt_id)?;
            if let Some(prev) = &resolved_attempt {
                if prev != &attempt {
                    return Err(AttemptStagingError::InvalidPath(format!(
                        "mixed attempt ids in staged assetWrites: '{prev}' vs '{attempt}'"
                    )));
                }
            } else {
                resolved_attempt = Some(attempt);
            }
        }
        if let Some(companions_val) = fact.get(STAGED_COMPANIONS_KEY) {
            let companions: Vec<StagedCompanionFile> =
                serde_json::from_value(companions_val.clone()).map_err(|error| {
                    AttemptStagingError::InvalidPath(format!("invalid stagedCompanions: {error}"))
                })?;
            for companion in &companions {
                let attempt = validate_staged_relative_path(
                    &companion.staged_path,
                    job_id,
                    expected_attempt_id,
                )?;
                portable_relative_path_parts(&companion.target_path).map_err(|reason| {
                    AttemptStagingError::InvalidPath(format!(
                        "companion targetPath '{}': {reason}",
                        companion.target_path
                    ))
                })?;
                if companion.target_path == ".staging"
                    || companion.target_path.starts_with(".staging/")
                {
                    return Err(AttemptStagingError::InvalidPath(format!(
                        "companion targetPath must not live under .staging: {}",
                        companion.target_path
                    )));
                }
                if let Some(prev) = &resolved_attempt {
                    if prev != &attempt {
                        return Err(AttemptStagingError::InvalidPath(format!(
                            "mixed attempt ids in stagedCompanions: '{prev}' vs '{attempt}'"
                        )));
                    }
                } else {
                    resolved_attempt = Some(attempt);
                }
            }
        }
    }
    Ok(resolved_attempt)
}

/// Write `.attempt.json` inside `<project_path>/.staging/attempts/<job_id>/<attempt_id>/`.
pub fn write_attempt_marker(
    project_path: &Path,
    marker: &AttemptStagingMarker,
) -> Result<PathBuf, AttemptStagingError> {
    let dir_rel = attempt_staging_dir_rel(&marker.job_id, &marker.attempt_id)?;
    let dir_abs = confine_under(project_path, &dir_rel, Confinement::SymlinkSafe)?;
    fs::create_dir_all(&dir_abs)?;
    let marker_path = dir_abs.join(ATTEMPT_MARKER_FILENAME);
    let bytes = serde_json::to_vec_pretty(marker)
        .map_err(|error| AttemptStagingError::Io(io::Error::other(error)))?;
    crate::fsutil::write_atomic(&marker_path, &bytes)?;
    Ok(dir_abs)
}

/// Read `.attempt.json` inside an attempt staging directory, if present and valid.
pub fn read_attempt_marker(attempt_dir: &Path) -> Option<AttemptStagingMarker> {
    let raw = fs::read(attempt_dir.join(ATTEMPT_MARKER_FILENAME)).ok()?;
    serde_json::from_slice(&raw).ok()
}

/// Idempotently promote one staged file into its public `target_rel` inside `project_path`.
///
/// Returns `Ok(true)` if the file was moved from staging to target on this call, or `Ok(false)` if
/// the staged file was already absent and the public target already existed (idempotent recovery
/// after a prior partial promotion). Fails with [`AttemptStagingError::MissingStagedFile`] when
/// neither the staged file nor the public target exists.
pub fn promote_staged_file(
    project_path: &Path,
    job_id: &str,
    expected_attempt_id: Option<&str>,
    staged_rel: &str,
    target_rel: &str,
) -> Result<(bool, String), AttemptStagingError> {
    let attempt_id = validate_staged_relative_path(staged_rel, job_id, expected_attempt_id)?;
    portable_relative_path_parts(target_rel)
        .map_err(|reason| AttemptStagingError::InvalidPath(format!("{target_rel}: {reason}")))?;
    if target_rel == ".staging" || target_rel.starts_with(".staging/") {
        return Err(AttemptStagingError::InvalidPath(format!(
            "target path must not live under .staging: {target_rel}"
        )));
    }
    let staged_abs = confine_under(project_path, staged_rel, Confinement::SymlinkSafe)?;
    let target_abs = confine_under(project_path, target_rel, Confinement::SymlinkSafe)?;

    if staged_abs.is_file() {
        if let Some(parent) = target_abs.parent() {
            fs::create_dir_all(parent)?;
        }
        match fs::rename(&staged_abs, &target_abs) {
            Ok(()) => return Ok((true, attempt_id)),
            Err(rename_err) => {
                // On Windows, `rename` fails if the destination already exists; if a prior recovery
                // attempt already wrote `target_abs` or we need atomic replacement, handle cleanly.
                if target_abs.is_file() {
                    let staged_hash = crate::hashing::sha256_file(&staged_abs)?;
                    let target_hash = crate::hashing::sha256_file(&target_abs)?;
                    if staged_hash == target_hash {
                        let _ = fs::remove_file(&staged_abs);
                        return Ok((false, attempt_id));
                    }
                    let _ = fs::remove_file(&target_abs);
                    fs::rename(&staged_abs, &target_abs)?;
                    return Ok((true, attempt_id));
                }
                return Err(AttemptStagingError::Io(rename_err));
            }
        }
    }

    if target_abs.is_file() {
        return Ok((false, attempt_id));
    }

    Err(AttemptStagingError::MissingStagedFile {
        staged_path: staged_rel.to_owned(),
        target_path: target_rel.to_owned(),
    })
}

/// Promote all staged files declared on one `assetWrite` fact (`stagedMediaPath` -> `mediaPath`,
/// plus any `stagedCompanions`), stripping private staging keys from `fact` afterward so they
/// never enter public sidecars or job snapshots.
pub fn promote_asset_write_staged_files(
    project_path: &Path,
    job_id: &str,
    expected_attempt_id: Option<&str>,
    fact: &mut Value,
) -> Result<Option<String>, AttemptStagingError> {
    let mut promoted_attempt: Option<String> = None;

    let staged_media_rel = fact
        .get(STAGED_MEDIA_PATH_KEY)
        .and_then(Value::as_str)
        .map(str::to_owned);
    if let Some(staged_rel) = staged_media_rel {
        let target_rel = fact
            .get("mediaPath")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AttemptStagingError::InvalidPath("staged assetWrite missing mediaPath".to_owned())
            })?
            .to_owned();
        let (_, attempt_id) = promote_staged_file(
            project_path,
            job_id,
            expected_attempt_id,
            &staged_rel,
            &target_rel,
        )?;
        promoted_attempt = Some(attempt_id);
    }

    let companions: Vec<StagedCompanionFile> = match fact.get(STAGED_COMPANIONS_KEY) {
        Some(value) => serde_json::from_value(value.clone()).map_err(|error| {
            AttemptStagingError::InvalidPath(format!("invalid stagedCompanions: {error}"))
        })?,
        None => Vec::new(),
    };
    for companion in &companions {
        let (_, attempt_id) = promote_staged_file(
            project_path,
            job_id,
            promoted_attempt.as_deref().or(expected_attempt_id),
            &companion.staged_path,
            &companion.target_path,
        )?;
        if promoted_attempt.is_none() {
            promoted_attempt = Some(attempt_id);
        }
    }

    if let Some(object) = fact.as_object_mut() {
        object.remove(STAGED_MEDIA_PATH_KEY);
        object.remove(STAGED_COMPANIONS_KEY);
    }

    Ok(promoted_attempt)
}

/// Delete ONLY `<project_path>/.staging/attempts/<job_id>/<attempt_id>` and prune empty parent
/// staging directories (`<job_id>`, `attempts`, `.staging`) without ever touching sibling attempts
/// or public `assets/`.
pub fn cleanup_attempt_staging(
    project_path: &Path,
    job_id: &str,
    attempt_id: &str,
) -> Result<bool, AttemptStagingError> {
    let dir_rel = attempt_staging_dir_rel(job_id, attempt_id)?;
    let dir_abs = confine_under(project_path, &dir_rel, Confinement::SymlinkSafe)?;
    let removed = if dir_abs.exists() {
        fs::remove_dir_all(&dir_abs)?;
        true
    } else {
        false
    };
    prune_empty_staging_parents(project_path, job_id);
    Ok(removed)
}

/// After all staged files in an attempt have been promoted, remove the attempt marker and prune
/// empty directories under `<project_path>/.staging/attempts/<job_id>/<attempt_id>` and its
/// ancestors. Never removes non-empty sibling attempts or unpromoted files.
pub fn cleanup_empty_attempt_staging_after_promotion(
    project_path: &Path,
    job_id: &str,
    attempt_id: &str,
) -> Result<bool, AttemptStagingError> {
    let dir_rel = attempt_staging_dir_rel(job_id, attempt_id)?;
    let dir_abs = confine_under(project_path, &dir_rel, Confinement::SymlinkSafe)?;
    if !dir_abs.exists() {
        prune_empty_staging_parents(project_path, job_id);
        return Ok(false);
    }
    let marker = dir_abs.join(ATTEMPT_MARKER_FILENAME);
    if marker.is_file() {
        let _ = fs::remove_file(&marker);
    }
    let removed = prune_empty_tree(&dir_abs);
    prune_empty_staging_parents(project_path, job_id);
    Ok(removed)
}

fn prune_empty_tree(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let _ = prune_empty_tree(&path);
        }
    }
    fs::remove_dir(dir).is_ok()
}

fn prune_empty_staging_parents(project_path: &Path, job_id: &str) {
    if !is_safe_attempt_component(job_id) {
        return;
    }
    let job_dir = project_path.join(ATTEMPT_STAGING_DIR_REL).join(job_id);
    let _ = fs::remove_dir(&job_dir);
    let attempts_dir = project_path.join(ATTEMPT_STAGING_DIR_REL);
    let _ = fs::remove_dir(&attempts_dir);
    let staging_dir = project_path.join(".staging");
    let _ = fs::remove_dir(&staging_dir);
}

/// Scan `<project_path>/.staging/attempts/<job_id>/<attempt_id>` and remove any attempt staging
/// directory for which `is_live_attempt(job_id, attempt_id, marker)` returns `false`.
pub fn reclaim_orphaned_attempt_staging_in_project(
    project_path: &Path,
    mut is_live_attempt: impl FnMut(&str, &str, Option<&AttemptStagingMarker>) -> bool,
) -> io::Result<usize> {
    let attempts_root = project_path.join(ATTEMPT_STAGING_DIR_REL);
    if !attempts_root.is_dir() {
        return Ok(0);
    }
    let mut reclaimed = 0usize;
    let job_entries = match fs::read_dir(&attempts_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    for job_entry in job_entries.flatten() {
        let job_path = job_entry.path();
        if !job_path.is_dir() {
            continue;
        }
        let Some(job_id) = job_entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !is_safe_attempt_component(&job_id) {
            continue;
        }
        let Ok(attempt_entries) = fs::read_dir(&job_path) else {
            continue;
        };
        for attempt_entry in attempt_entries.flatten() {
            let attempt_path = attempt_entry.path();
            if !attempt_path.is_dir() {
                continue;
            }
            let Some(attempt_id) = attempt_entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !is_safe_attempt_component(&attempt_id) {
                continue;
            }
            let marker = read_attempt_marker(&attempt_path);
            if !is_live_attempt(&job_id, &attempt_id, marker.as_ref())
                && fs::remove_dir_all(&attempt_path).is_ok()
            {
                reclaimed += 1;
            }
        }
        let _ = fs::remove_dir(&job_path);
    }
    let _ = fs::remove_dir(&attempts_root);
    let _ = fs::remove_dir(project_path.join(".staging"));
    Ok(reclaimed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn staged_paths_are_confined_and_reject_traversal() {
        let rel = staged_relative_path("job_1", "att_abc", "assets/images/g/01.png").unwrap();
        assert_eq!(
            rel,
            ".staging/attempts/job_1/att_abc/assets/images/g/01.png"
        );
        assert_eq!(
            validate_staged_relative_path(&rel, "job_1", Some("att_abc")).unwrap(),
            "att_abc"
        );
        assert!(validate_staged_relative_path(&rel, "job_2", Some("att_abc")).is_err());
        assert!(validate_staged_relative_path(&rel, "job_1", Some("att_other")).is_err());
        assert!(staged_relative_path("../escape", "att_1", "assets/a.png").is_err());
        assert!(staged_relative_path("job_1", "att_1", "../escape.png").is_err());
        assert!(staged_relative_path("job_1", "att_1", ".staging/nested.png").is_err());
    }

    #[test]
    fn promote_is_idempotent_and_cleans_only_owning_attempt_dir() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();

        let staged_1 = staged_relative_path("job_1", "att_1", "assets/images/gs/a.png").unwrap();
        let staged_1_abs = project.join(&staged_1);
        fs::create_dir_all(staged_1_abs.parent().unwrap()).unwrap();
        fs::write(&staged_1_abs, b"attempt-1-bytes").unwrap();
        write_attempt_marker(
            project,
            &AttemptStagingMarker {
                job_id: "job_1".into(),
                attempt_id: "att_1".into(),
                worker_id: "w1".into(),
                created_at: "2026-12-05T00:00:00Z".into(),
            },
        )
        .unwrap();

        let staged_2 = staged_relative_path("job_1", "att_2", "assets/images/gs/b.png").unwrap();
        let staged_2_abs = project.join(&staged_2);
        fs::create_dir_all(staged_2_abs.parent().unwrap()).unwrap();
        fs::write(&staged_2_abs, b"attempt-2-bytes").unwrap();

        let mut fact = json!({
            "assetId": "asset_1",
            "mediaPath": "assets/images/gs/a.png",
            "stagedMediaPath": staged_1,
        });
        let first =
            promote_asset_write_staged_files(project, "job_1", Some("att_1"), &mut fact).unwrap();
        assert_eq!(first.as_deref(), Some("att_1"));
        assert!(fact.get(STAGED_MEDIA_PATH_KEY).is_none());
        assert_eq!(
            fs::read(project.join("assets/images/gs/a.png")).unwrap(),
            b"attempt-1-bytes"
        );
        assert!(!staged_1_abs.exists());

        // Second promotion call (recovery retry) succeeds idempotently when target already exists.
        let mut retry_fact = json!({
            "assetId": "asset_1",
            "mediaPath": "assets/images/gs/a.png",
            "stagedMediaPath": staged_relative_path("job_1", "att_1", "assets/images/gs/a.png").unwrap(),
        });
        promote_asset_write_staged_files(project, "job_1", Some("att_1"), &mut retry_fact).unwrap();

        // Cleaning empty att_1 leaves sibling att_2 intact!
        cleanup_empty_attempt_staging_after_promotion(project, "job_1", "att_1").unwrap();
        assert!(!project.join(".staging/attempts/job_1/att_1").exists());
        assert!(staged_2_abs.is_file());
    }

    #[test]
    fn cleanup_and_reclaim_preserve_live_sibling_attempts() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();

        for (job_id, attempt_id) in [("job_1", "att_old"), ("job_1", "att_live")] {
            let rel = staged_relative_path(job_id, attempt_id, "assets/images/gs/x.png").unwrap();
            let abs = project.join(&rel);
            fs::create_dir_all(abs.parent().unwrap()).unwrap();
            fs::write(&abs, attempt_id.as_bytes()).unwrap();
            write_attempt_marker(
                project,
                &AttemptStagingMarker {
                    job_id: job_id.into(),
                    attempt_id: attempt_id.into(),
                    worker_id: "w1".into(),
                    created_at: "2026-12-05T00:00:00Z".into(),
                },
            )
            .unwrap();
        }

        let reclaimed =
            reclaim_orphaned_attempt_staging_in_project(project, |job_id, att_id, _| {
                job_id == "job_1" && att_id == "att_live"
            })
            .unwrap();
        assert_eq!(reclaimed, 1);
        assert!(!project.join(".staging/attempts/job_1/att_old").exists());
        assert!(project
            .join(".staging/attempts/job_1/att_live/assets/images/gs/x.png")
            .is_file());
    }
}
