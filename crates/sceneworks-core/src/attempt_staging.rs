//! Attempt-owned private output staging, idempotent promotion, and orphan reclamation
//! (`SW-7059` / `APP-5` / `LANE-4` / PLAN §4.4).
//!
//! All shared staging path conventions, confinement checks, promotion helpers, and attempt claim
//! descriptors live in `sceneworks-core` so both `sceneworks-worker` and `apps/rust-api` enforce
//! the exact same contract without expanding `api_worker_paths.txt`.

use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::project_store::{
    confine_h3_continuity_file, h3_continuity_file_rel, is_h3_continuity_path,
    ltx_carry_matches_request, ltx_continuity_file_rel, read_ltx_carry_header,
    H3ContinuityAttachment, LinkedVideoFamily, LtxContinuityAttachment,
    H3_CONTINUITY_ATTACHMENT_KEY, H3_CONTINUITY_SETTINGS_KEY, LTX_CONTINUITY_ATTACHMENT_KEY,
    LTX_CONTINUITY_SETTINGS_KEY,
};
use crate::safe_path::{
    confine_under, is_link_or_reparse_point, portable_relative_path_parts, Confinement,
};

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

/// Subdirectories under `assets/` where generated job outputs and their companion files may be
/// promoted from attempt staging. Project metadata (`project.db`, `project.json`),
/// `generation-sets/`, `assets/uploads/`, `.staging/`, dotfiles, and API-owned `*.sceneworks.*`
/// durable sidecars are intentionally excluded.
pub const ALLOWED_GENERATED_OUTPUT_ASSET_DIRS: &[&str] = &[
    "images",
    "tensors",
    "documents",
    "videos",
    "audios",
    "audio",
    "depth",
    "frames",
    "renders",
    "poses",
    "keypoints",
    "masks",
];

/// Native media utility jobs share terminal attempt publication, including linked exports.
pub fn is_staged_media_utility(job_type: &crate::contracts::JobType) -> bool {
    use crate::contracts::JobType;
    matches!(
        job_type,
        JobType::FrameExtract
            | JobType::PersonDetect
            | JobType::PersonTrack
            | JobType::TimelineExport
    )
}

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
    InvalidH3Carry(String),
    InvalidLtxCarry(String),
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
            Self::InvalidH3Carry(detail) | Self::InvalidLtxCarry(detail) => formatter.write_str(detail),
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

/// Verify that `target_rel` is a portable project-relative path inside an allowed generated-output
/// directory (`assets/<subdir>/...`) and never targets project metadata (`project.db`,
/// `project.json`, `generation-sets/...`), `.staging/...`, hidden/dot segments, or API-owned
/// `*.sceneworks.*` durable sidecars.
pub fn validate_generated_output_target_rel(target_rel: &str) -> Result<(), AttemptStagingError> {
    portable_relative_path_parts(target_rel)
        .map_err(|reason| AttemptStagingError::InvalidPath(format!("{target_rel}: {reason}")))?;
    let parts: Vec<&str> = target_rel.split('/').collect();
    if parts.len() < 3
        || parts[0] != "assets"
        || !ALLOWED_GENERATED_OUTPUT_ASSET_DIRS.contains(&parts[1])
    {
        return Err(AttemptStagingError::InvalidPath(format!(
            "target path must reside under an allowed assets/<kind>/... generated-output directory: {target_rel}"
        )));
    }
    if parts.iter().any(|part| part.starts_with('.')) {
        return Err(AttemptStagingError::InvalidPath(format!(
            "target path must not contain hidden or dot-prefixed segments: {target_rel}"
        )));
    }
    if parts
        .last()
        .is_some_and(|name| name.to_ascii_lowercase().contains(".sceneworks."))
    {
        return Err(AttemptStagingError::InvalidPath(format!(
            "target path must not overwrite API-owned durable sidecars: {target_rel}"
        )));
    }
    Ok(())
}

/// Compute the attempt-private relative path for `target_rel`:
/// `.staging/attempts/<job_id>/<attempt_id>/<target_rel>`.
pub fn staged_relative_path(
    job_id: &str,
    attempt_id: &str,
    target_rel: &str,
) -> Result<String, AttemptStagingError> {
    let prefix = attempt_staging_dir_rel(job_id, attempt_id)?;
    validate_generated_output_target_rel(target_rel)?;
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

/// Match the private companion to its asset and the exact mirrored path in this attempt.
struct CarryCompanion {
    target: String,
    digest: String,
    family: LinkedVideoFamily,
    ltx_attachment: Option<LtxContinuityAttachment>,
}

fn invalid_carry(family: LinkedVideoFamily, reason: &str) -> AttemptStagingError {
    let family_name = match family {
        LinkedVideoFamily::H3 => "H3",
        LinkedVideoFamily::Ltx23 => "LTX-2.3",
    };
    let message = format!(
        "Linked {family_name} state {reason}. Render the take again or use ordinary Extend."
    );
    match family {
        LinkedVideoFamily::H3 => AttemptStagingError::InvalidH3Carry(message),
        LinkedVideoFamily::Ltx23 => AttemptStagingError::InvalidLtxCarry(message),
    }
}

fn continuity_companion(
    fact: &Value,
    job_id: &str,
    attempt_id: Option<&str>,
    companions: &[StagedCompanionFile],
) -> Result<Option<CarryCompanion>, AttemptStagingError> {
    let invalid = || {
        AttemptStagingError::InvalidPath(
            "linked video state must be an attempt-staged companion of its owning video".to_owned(),
        )
    };
    let private_staging = |path: &str| {
        path.splitn(5, '/')
            .nth(4)
            .is_some_and(is_h3_continuity_path)
    };
    let private_target = fact
        .get("mediaPath")
        .and_then(Value::as_str)
        .is_some_and(is_h3_continuity_path);
    let private_source = fact
        .get(STAGED_MEDIA_PATH_KEY)
        .and_then(Value::as_str)
        .is_some_and(private_staging);
    if private_target || private_source {
        return Err(invalid());
    }
    let mut states = companions.iter().filter(|file| {
        is_h3_continuity_path(&file.target_path) || private_staging(&file.staged_path)
    });
    let ltx = fact.get(LTX_CONTINUITY_ATTACHMENT_KEY);
    let h3 = fact.get(H3_CONTINUITY_ATTACHMENT_KEY);
    let (attachment, family, settings_key) = match (h3, ltx) {
        (Some(attachment), None) if fact.get(LTX_CONTINUITY_SETTINGS_KEY).is_none() => (
            attachment,
            LinkedVideoFamily::H3,
            H3_CONTINUITY_SETTINGS_KEY,
        ),
        (None, Some(attachment)) if fact.get(H3_CONTINUITY_SETTINGS_KEY).is_none() => (
            attachment,
            LinkedVideoFamily::Ltx23,
            LTX_CONTINUITY_SETTINGS_KEY,
        ),
        (None, None)
            if states.next().is_none()
                && fact.get(H3_CONTINUITY_SETTINGS_KEY).is_none()
                && fact.get(LTX_CONTINUITY_SETTINGS_KEY).is_none() =>
        {
            return Ok(None)
        }
        _ => return Err(invalid()),
    };
    let asset_id = fact
        .get("assetId")
        .and_then(Value::as_str)
        .ok_or_else(&invalid)?;
    let parse_error = |error: crate::project_store::ProjectStoreError| {
        AttemptStagingError::InvalidPath(error.to_string())
    };
    let (target, digest, ltx_attachment) = match family {
        LinkedVideoFamily::H3 => (
            h3_continuity_file_rel(asset_id),
            H3ContinuityAttachment::parse(attachment, asset_id)
                .map_err(parse_error)?
                .digest,
            None,
        ),
        LinkedVideoFamily::Ltx23 => {
            let attachment =
                LtxContinuityAttachment::parse(attachment, asset_id).map_err(parse_error)?;
            (
                ltx_continuity_file_rel(asset_id),
                attachment.digest.clone(),
                Some(attachment),
            )
        }
    };
    let target = target.map_err(|_| invalid())?;
    let companion = states.next().ok_or_else(&invalid)?;
    let attempt = attempt_id.ok_or_else(&invalid)?;
    let media = fact
        .get("mediaPath")
        .and_then(Value::as_str)
        .ok_or_else(&invalid)?;
    let staged_media = staged_relative_path(job_id, attempt, media)?;
    let poster = Path::new(media)
        .with_extension("poster.jpg")
        .to_string_lossy()
        .replace('\\', "/");
    let staged_poster = staged_relative_path(job_id, attempt, &poster)?;
    if states.next().is_some()
        || fact.get("type").and_then(Value::as_str) != Some("video")
        || fact.get(STAGED_MEDIA_PATH_KEY).and_then(Value::as_str) != Some(staged_media.as_str())
        || !fact.get(settings_key).is_some_and(Value::is_object)
        || companion.target_path != target
        || companion.staged_path != staged_relative_path(job_id, attempt, &target)?
        || companions.iter().any(|entry| {
            entry != companion
                && (entry.target_path != poster || entry.staged_path != staged_poster)
        })
    {
        return Err(invalid());
    }
    Ok(Some(CarryCompanion {
        target,
        digest,
        family,
        ltx_attachment,
    }))
}

/// Verify the native digest (payload SHA-256 followed by its 32-byte trailer) with bounded
/// working memory before moving any member of the set, including during recovery.
fn verify_continuity_companion(
    path: &Path,
    attachment: &CarryCompanion,
    fact: &Value,
) -> Result<(), AttemptStagingError> {
    let invalid = || invalid_carry(attachment.family, "is corrupt");
    let mut file = fs::File::open(path).map_err(|error| match error.kind() {
        io::ErrorKind::NotFound => invalid(),
        _ => AttemptStagingError::Io(error),
    })?;
    if let Some(ltx) = &attachment.ltx_attachment {
        let dimension = |key| {
            fact.get(key)
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(&invalid)
        };
        let metadata =
            read_ltx_carry_header(&mut file, ltx, dimension("width")?, dimension("height")?)
                .map_err(|error| match error {
                    crate::project_store::ProjectStoreError::Io(error) => {
                        AttemptStagingError::Io(error)
                    }
                    _ => invalid(),
                })?;
        if let Some(bindings) = fact.get(crate::project_store::LTX_CONTINUITY_INPUTS_KEY) {
            if !ltx_carry_matches_request(&metadata, &fact[LTX_CONTINUITY_SETTINGS_KEY], bindings) {
                return Err(invalid_carry(
                    attachment.family,
                    "does not match the selected motion, scene or end hold",
                ));
            }
        }
    }
    let digest_len = 32;
    let payload_len = file
        .metadata()?
        .len()
        .checked_sub(digest_len)
        .filter(|len| *len > 0)
        .ok_or_else(&invalid)?;
    let (digest, bytes) = crate::hashing::sha256_reader_retry((&mut file).take(payload_len))?;
    let mut trailer = [0; 32];
    file.read_exact(&mut trailer)
        .map_err(|error| match error.kind() {
            io::ErrorKind::UnexpectedEof => invalid(),
            _ => AttemptStagingError::Io(error),
        })?;
    if bytes != payload_len
        || digest != crate::hashing::hex(&trailer)
        || !digest.eq_ignore_ascii_case(&attachment.digest)
        || file.read(&mut [0])? != 0
    {
        return Err(invalid());
    }
    Ok(())
}

fn verify_carry_locations(
    root: &Path,
    job_id: &str,
    attempt_id: &str,
    attachment: &CarryCompanion,
    fact: &Value,
    allow_promoted: bool,
) -> Result<(), AttemptStagingError> {
    let resolve = |path| {
        confine_h3_continuity_file(root, path).map_err(|error| match error.kind() {
            io::ErrorKind::InvalidInput => invalid_carry(attachment.family, "has an unsafe path"),
            _ => AttemptStagingError::Io(error),
        })
    };
    let exists = |path: &Path| match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(true),
        Ok(_) => Err(invalid_carry(attachment.family, "is not a regular file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(AttemptStagingError::Io(error)),
    };
    let staged_rel = staged_relative_path(job_id, attempt_id, &attachment.target)?;
    let staged = resolve(&staged_rel)?;
    let target = resolve(&attachment.target)?;
    let staged_exists = exists(&staged)?;
    let target_exists = exists(&target)?;
    if staged_exists {
        verify_continuity_companion(&staged, attachment, fact)?;
    } else if !allow_promoted || !target_exists {
        return Err(invalid_carry(attachment.family, "is missing"));
    }
    if target_exists {
        // The bytes must match even when a valid copy is still staged. Check the immutable
        // destination up front so an unrelated file cannot block publication after video moves.
        verify_continuity_companion(&target, attachment, fact)?;
    }
    Ok(())
}

/// Verify a worker's carry file while its report is still an active claim. Recovery also verifies
/// the file independently because the server can restart after accepting and before publishing.
pub fn preflight_carry_staging(
    root: &Path,
    job_id: &str,
    attempt_id: &str,
    writes: &[Value],
) -> Result<(), AttemptStagingError> {
    validate_asset_writes_staging(writes, job_id, Some(attempt_id))?;
    for fact in writes {
        let companions = staged_companion_files(fact)?;
        if let Some(attachment) = continuity_companion(fact, job_id, Some(attempt_id), &companions)?
        {
            verify_carry_locations(root, job_id, attempt_id, &attachment, fact, false)?;
            let staged = fact[STAGED_MEDIA_PATH_KEY]
                .as_str()
                .expect("staging validated");
            let target = fact["mediaPath"].as_str().expect("staging validated");
            let (staged, target) =
                resolve_promotion_paths(root, job_id, attempt_id, staged, target)?;
            let media_is_staged = match fs::metadata(&staged) {
                Ok(meta) => meta.is_file(),
                Err(error) if error.kind() == io::ErrorKind::NotFound => false,
                Err(error) => return Err(error.into()),
            };
            if !media_is_staged
                || target.try_exists()?
                || !staged_media_size_matches(root, job_id, Some(attempt_id), fact)?
            {
                return Err(invalid_carry(
                    attachment.family,
                    "could not be published from this attempt",
                ));
            }
        }
    }
    Ok(())
}

fn staged_companion_files(fact: &Value) -> Result<Vec<StagedCompanionFile>, AttemptStagingError> {
    match fact.get(STAGED_COMPANIONS_KEY) {
        Some(value) => serde_json::from_value(value.clone()).map_err(|error| {
            AttemptStagingError::InvalidPath(format!("invalid stagedCompanions: {error}"))
        }),
        None => Ok(Vec::new()),
    }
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
            let target_rel = fact
                .get("mediaPath")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    AttemptStagingError::InvalidPath(
                        "staged assetWrite missing mediaPath".to_owned(),
                    )
                })?;
            validate_generated_output_target_rel(target_rel)?;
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
        let companions = staged_companion_files(fact)?;
        for companion in &companions {
            let attempt =
                validate_staged_relative_path(&companion.staged_path, job_id, expected_attempt_id)?;
            validate_generated_output_target_rel(&companion.target_path)?;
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
        continuity_companion(fact, job_id, resolved_attempt.as_deref(), &companions)?;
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
/// Refuses symlinked or reparse-point marker files so an attacker cannot redirect reads outside
/// the attempt staging tree.
pub fn read_attempt_marker(attempt_dir: &Path) -> Option<AttemptStagingMarker> {
    let marker_path = attempt_dir.join(ATTEMPT_MARKER_FILENAME);
    let meta = fs::symlink_metadata(&marker_path).ok()?;
    if is_link_or_reparse_point(&meta) || !meta.file_type().is_file() {
        return None;
    }
    let raw = fs::read(&marker_path).ok()?;
    serde_json::from_slice(&raw).ok()
}

/// Check the resolved paths too. A symlink inside the project must not let a primary or
/// companion cross into another attempt's staging area or into the reserved carry directory.
fn resolve_promotion_paths(
    root: &Path,
    job_id: &str,
    attempt_id: &str,
    staged_rel: &str,
    target_rel: &str,
) -> Result<(PathBuf, PathBuf), AttemptStagingError> {
    if is_h3_continuity_path(target_rel) {
        return Ok((
            confine_h3_continuity_file(root, staged_rel)?,
            confine_h3_continuity_file(root, target_rel)?,
        ));
    }
    let staged = confine_under(root, staged_rel, Confinement::SymlinkSafe)?;
    let target = confine_under(root, target_rel, Confinement::SymlinkSafe)?;
    let root = root.canonicalize()?;
    if target_rel.starts_with("person-tracks/")
        && (staged != root.join(staged_rel) || target != root.join(target_rel))
    {
        return Err(AttemptStagingError::InvalidPath(
            "person track mask path aliases another file".to_owned(),
        ));
    }
    let attempt = root.join(attempt_staging_dir_rel(job_id, attempt_id)?);
    let private = |path: &Path| {
        path.strip_prefix(&root)
            .ok()
            .is_some_and(|path| is_h3_continuity_path(&path.to_string_lossy().replace('\\', "/")))
    };
    let private_staged = staged
        .strip_prefix(&attempt)
        .ok()
        .is_some_and(|path| is_h3_continuity_path(&path.to_string_lossy().replace('\\', "/")));
    if !staged.starts_with(&attempt) || staged == attempt || private_staged || private(&target) {
        return Err(AttemptStagingError::InvalidPath(
            "staged file aliases another attempt or a private carry path".to_owned(),
        ));
    }
    Ok((staged, target))
}

/// Compare the worker's verified encoded size before publishing a streamed movie. When
/// recovering after a rename, the already-promoted file must still have the same length.
pub fn staged_media_size_matches(
    project_path: &Path,
    job_id: &str,
    expected_attempt_id: Option<&str>,
    fact: &Value,
) -> Result<bool, AttemptStagingError> {
    let field = |key| {
        fact.get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| AttemptStagingError::InvalidPath(format!("staged movie requires {key}")))
    };
    let staged = field(STAGED_MEDIA_PATH_KEY)?;
    let target = field("mediaPath")?;
    let attempt = validate_staged_relative_path(staged, job_id, expected_attempt_id)?;
    validate_generated_output_target_rel(target)?;
    let strict_path = |relative: &str| {
        crate::project_store::confined_deletion_target(project_path, relative, "Staged movie")
            .map_err(|error| match error {
                crate::project_store::ProjectStoreError::Io(error) => {
                    AttemptStagingError::Io(error)
                }
                other => AttemptStagingError::InvalidPath(other.to_string()),
            })
    };
    let poster = Path::new(target).with_extension("poster.jpg");
    let companions = staged_companion_files(fact)?;
    let carry = continuity_companion(fact, job_id, Some(&attempt), &companions)?;
    if companions.len() > 1 + usize::from(carry.is_some()) {
        return Err(AttemptStagingError::InvalidPath(
            "A staged movie can attach one poster and its requested carry state".to_owned(),
        ));
    }
    for companion in companions {
        if (Path::new(&companion.target_path) != poster
            && !carry
                .as_ref()
                .is_some_and(|state| state.target == companion.target_path))
            || companion.staged_path
                != staged_relative_path(job_id, &attempt, &companion.target_path)?
        {
            return Err(AttemptStagingError::InvalidPath(
                "A staged movie can attach one poster and its requested carry state".to_owned(),
            ));
        }
        strict_path(&companion.staged_path)?;
        strict_path(&companion.target_path)?;
    }
    if staged != staged_relative_path(job_id, &attempt, target)? {
        return Err(AttemptStagingError::InvalidPath(
            "Staged movie path does not match its publication target".to_owned(),
        ));
    }
    let staged = strict_path(staged)?;
    let target = strict_path(target)?;
    let metadata = match fs::metadata(staged) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => fs::metadata(target),
        other => other,
    };
    match metadata {
        Ok(metadata) => Ok(metadata.is_file()
            && metadata.len() > 0
            && fact.get("byteSize").and_then(Value::as_u64) == Some(metadata.len())),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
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
    validate_generated_output_target_rel(target_rel)?;
    promote_validated_staged_file(
        project_path,
        job_id,
        expected_attempt_id,
        staged_rel,
        target_rel,
    )
}

fn promote_validated_staged_file(
    project_path: &Path,
    job_id: &str,
    expected_attempt_id: Option<&str>,
    staged_rel: &str,
    target_rel: &str,
) -> Result<(bool, String), AttemptStagingError> {
    let attempt_id = validate_staged_relative_path(staged_rel, job_id, expected_attempt_id)?;
    let private = is_h3_continuity_path(target_rel);
    let (staged_abs, target_abs) =
        resolve_promotion_paths(project_path, job_id, &attempt_id, staged_rel, target_rel)?;

    if staged_abs.is_file() {
        if let Some(parent) = target_abs.parent() {
            fs::create_dir_all(parent)?;
            if private {
                crate::fsutil::sync_parent_directory(parent)?;
            }
        }
        if private {
            let promoted = match crate::fsutil::publish_noclobber(&staged_abs, &target_abs) {
                Ok(()) => true,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    if crate::hashing::sha256_file(&staged_abs)?
                        != crate::hashing::sha256_file(&target_abs)?
                    {
                        let family = if target_rel.ends_with(".ltxcarry") {
                            LinkedVideoFamily::Ltx23
                        } else {
                            LinkedVideoFamily::H3
                        };
                        return Err(invalid_carry(family, "cannot replace an immutable state"));
                    }
                    fs::remove_file(&staged_abs)?;
                    false
                }
                Err(error) => return Err(error.into()),
            };
            crate::fsutil::sync_parent_directory(&target_abs)?;
            crate::fsutil::sync_parent_directory(&staged_abs)?;
            return Ok((promoted, attempt_id));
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
        if private {
            crate::fsutil::sync_parent_directory(&target_abs)?;
        }
        return Ok((false, attempt_id));
    }

    Err(AttemptStagingError::MissingStagedFile {
        staged_path: staged_rel.to_owned(),
        target_path: target_rel.to_owned(),
    })
}

/// Check a track's attempt identity and exact mask filenames before accepting terminal progress.
/// Track masks keep the historical person-tracks layout, outside the generic asset allowlist.
/// Only this dedicated person-track route may promote them; the sidecar is created by the store.
pub fn validate_person_track_write<'a>(
    write: &'a Value,
    project_id: &str,
    job_id: &str,
    attempt_id: &str,
) -> Result<(&'a Value, Vec<String>), AttemptStagingError> {
    let invalid = |message: &str| AttemptStagingError::InvalidPath(message.to_owned());
    if write.get(ATTEMPT_ID_KEY).and_then(Value::as_str) != Some(attempt_id) {
        return Err(invalid("person track write attempt mismatch"));
    }
    let track = write
        .get("track")
        .ok_or_else(|| invalid("person track write missing track"))?;
    let track_id = track
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| id.starts_with("track_") && is_safe_attempt_component(id))
        .ok_or_else(|| invalid("invalid person track id"))?;
    if track.get("schemaVersion").and_then(Value::as_u64) != Some(1)
        || track.get("projectId").and_then(Value::as_str) != Some(project_id)
        || track.pointer("/lineage/jobId").and_then(Value::as_str) != Some(job_id)
    {
        return Err(invalid(
            "person track write does not match the accepted job",
        ));
    }
    let frames = track
        .get("frames")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("person track write missing frames"))?;
    let mut masks = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        if let Some(mask) = frame.get("mask").filter(|value| !value.is_null()) {
            let target = format!("person-tracks/{track_id}/masks/frame_{:06}.png", index + 1);
            if mask.as_str() != Some(target.as_str()) {
                return Err(invalid("invalid person track mask path"));
            }
            masks.push(target);
        }
    }
    Ok((track, masks))
}

/// Promote only the exact mask files bound to this track after terminal acceptance. Check all
/// source/target pairs first, then use the existing idempotent promotion primitive.
pub fn promote_person_track_masks(
    project_path: &Path,
    write: &Value,
    project_id: &str,
    job_id: &str,
    attempt_id: &str,
) -> Result<(), AttemptStagingError> {
    let (_, masks) = validate_person_track_write(write, project_id, job_id, attempt_id)?;
    let prefix = attempt_staging_dir_rel(job_id, attempt_id)?;
    for target in &masks {
        let staged = format!("{prefix}/{target}");
        let (staged_abs, target_abs) =
            resolve_promotion_paths(project_path, job_id, attempt_id, &staged, target)?;
        if !staged_abs.is_file() && !target_abs.is_file() {
            return Err(AttemptStagingError::MissingStagedFile {
                staged_path: staged,
                target_path: target.clone(),
            });
        }
    }
    for target in masks {
        let staged = format!("{prefix}/{target}");
        promote_validated_staged_file(project_path, job_id, Some(attempt_id), &staged, &target)?;
    }
    Ok(())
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
    let mut planned_promotions: Vec<(String, String)> = Vec::new();
    let mut resolved_attempt: Option<String> = None;

    if let Some(staged_val) = fact.get(STAGED_MEDIA_PATH_KEY) {
        let staged_rel = staged_val.as_str().ok_or_else(|| {
            AttemptStagingError::InvalidPath("stagedMediaPath must be a string".to_owned())
        })?;
        let target_rel = fact
            .get("mediaPath")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AttemptStagingError::InvalidPath("staged assetWrite missing mediaPath".to_owned())
            })?;
        let attempt_id = validate_staged_relative_path(staged_rel, job_id, expected_attempt_id)?;
        validate_generated_output_target_rel(target_rel)?;
        resolved_attempt = Some(attempt_id);
        planned_promotions.push((staged_rel.to_owned(), target_rel.to_owned()));
    }

    let companions = staged_companion_files(fact)?;
    for companion in &companions {
        let attempt_id = validate_staged_relative_path(
            &companion.staged_path,
            job_id,
            resolved_attempt.as_deref().or(expected_attempt_id),
        )?;
        validate_generated_output_target_rel(&companion.target_path)?;
        if let Some(prev) = &resolved_attempt {
            if prev != &attempt_id {
                return Err(AttemptStagingError::InvalidPath(format!(
                    "mixed attempt ids in stagedCompanions: '{prev}' vs '{attempt_id}'"
                )));
            }
        } else {
            resolved_attempt = Some(attempt_id);
        }
        planned_promotions.push((companion.staged_path.clone(), companion.target_path.clone()));
    }

    let carry = continuity_companion(fact, job_id, resolved_attempt.as_deref(), &companions)?;
    if let Some(attempt) = resolved_attempt.as_deref() {
        if let Some(attachment) = carry {
            verify_carry_locations(project_path, job_id, attempt, &attachment, fact, true)?;
        }
        // Check the entire footprint before moving any file. Unowned links and missing
        // companions must never leave the primary output partially promoted.
        for (staged_rel, target_rel) in &planned_promotions {
            let (staged_abs, target_abs) =
                resolve_promotion_paths(project_path, job_id, attempt, staged_rel, target_rel)?;
            if !staged_abs.is_file() && !target_abs.is_file() {
                return Err(AttemptStagingError::MissingStagedFile {
                    staged_path: staged_rel.clone(),
                    target_path: target_rel.clone(),
                });
            }
        }
    }
    if let Some(index) = planned_promotions
        .iter()
        .position(|(_, target)| is_h3_continuity_path(target))
    {
        // A destination collision discovered during the no-clobber promotion must leave the
        // public media untouched. The carry remains recoverable if a later media move fails.
        let carry = planned_promotions.remove(index);
        planned_promotions.insert(0, carry);
    }
    let mut promoted_attempt: Option<String> = None;
    for (staged_rel, target_rel) in &planned_promotions {
        let (_, attempt_id) = promote_staged_file(
            project_path,
            job_id,
            promoted_attempt.as_deref().or(expected_attempt_id),
            staged_rel,
            target_rel,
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

fn reject_symlink_or_reparse(path: &Path) -> Result<Option<fs::Metadata>, AttemptStagingError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_link_or_reparse_point(&meta) {
                return Err(AttemptStagingError::InvalidPath(format!(
                    "refusing symlink or reparse point in attempt staging: {}",
                    path.display()
                )));
            }
            Ok(Some(meta))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(AttemptStagingError::Io(error)),
    }
}

fn ensure_real_staging_ancestors(
    project_path: &Path,
    job_id: &str,
    attempt_id: &str,
) -> Result<Option<fs::Metadata>, AttemptStagingError> {
    reject_symlink_or_reparse(&project_path.join(".staging"))?;
    reject_symlink_or_reparse(&project_path.join(ATTEMPT_STAGING_DIR_REL))?;
    reject_symlink_or_reparse(&project_path.join(ATTEMPT_STAGING_DIR_REL).join(job_id))?;
    reject_symlink_or_reparse(
        &project_path
            .join(ATTEMPT_STAGING_DIR_REL)
            .join(job_id)
            .join(attempt_id),
    )
}

fn confined_real_dir(project_path: &Path, relative: &str) -> io::Result<Option<PathBuf>> {
    let candidate = project_path.join(relative);
    let metadata = match fs::symlink_metadata(&candidate) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if is_link_or_reparse_point(&metadata) || !metadata.file_type().is_dir() {
        return Ok(None);
    }
    let confined = match confine_under(project_path, relative, Confinement::SymlinkSafe) {
        Ok(path) => path,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
            ) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let confined_meta = match fs::symlink_metadata(&confined) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if is_link_or_reparse_point(&confined_meta) || !confined_meta.file_type().is_dir() {
        return Ok(None);
    }
    Ok(Some(confined))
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
    let target_meta = ensure_real_staging_ancestors(project_path, job_id, attempt_id)?;
    let dir_abs = confine_under(project_path, &dir_rel, Confinement::SymlinkSafe)?;
    let removed = if target_meta
        .as_ref()
        .is_some_and(|meta| meta.file_type().is_dir())
        && fs::symlink_metadata(&dir_abs)
            .is_ok_and(|meta| !is_link_or_reparse_point(&meta) && meta.file_type().is_dir())
    {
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
    let target_meta = ensure_real_staging_ancestors(project_path, job_id, attempt_id)?;
    let dir_abs = confine_under(project_path, &dir_rel, Confinement::SymlinkSafe)?;
    if !target_meta
        .as_ref()
        .is_some_and(|meta| meta.file_type().is_dir())
    {
        prune_empty_staging_parents(project_path, job_id);
        return Ok(false);
    }
    let marker = dir_abs.join(ATTEMPT_MARKER_FILENAME);
    if fs::symlink_metadata(&marker)
        .is_ok_and(|meta| !is_link_or_reparse_point(&meta) && meta.file_type().is_file())
    {
        let _ = fs::remove_file(&marker);
    }
    let removed = prune_empty_tree(&dir_abs);
    prune_empty_staging_parents(project_path, job_id);
    Ok(removed)
}

fn prune_empty_tree(dir: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if is_link_or_reparse_point(&meta) || !meta.file_type().is_dir() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if fs::symlink_metadata(&path).is_ok_and(|entry_meta| {
            !is_link_or_reparse_point(&entry_meta) && entry_meta.file_type().is_dir()
        }) {
            let _ = prune_empty_tree(&path);
        }
    }
    fs::remove_dir(dir).is_ok()
}

fn remove_empty_real_dir(project_path: &Path, relative: &str) {
    if let Ok(Some(dir_abs)) = confined_real_dir(project_path, relative) {
        let _ = fs::remove_dir(&dir_abs);
    }
}

fn prune_empty_staging_parents(project_path: &Path, job_id: &str) {
    if !is_safe_attempt_component(job_id) {
        return;
    }
    let job_rel = format!("{ATTEMPT_STAGING_DIR_REL}/{job_id}");
    remove_empty_real_dir(project_path, &job_rel);
    remove_empty_real_dir(project_path, ATTEMPT_STAGING_DIR_REL);
    remove_empty_real_dir(project_path, ".staging");
}

/// Scan `<project_path>/.staging/attempts/<job_id>/<attempt_id>` and remove any attempt staging
/// directory for which `is_live_attempt(job_id, attempt_id, marker)` returns `false`.
///
/// Rejects symlinks and reparse points at `.staging`, `.staging/attempts`, `<job_id>`, and
/// `<attempt_id>`, confines every traversed parent and deletion target with
/// [`Confinement::SymlinkSafe`], and delegates removal to [`cleanup_attempt_staging`].
pub fn reclaim_orphaned_attempt_staging_in_project(
    project_path: &Path,
    mut is_live_attempt: impl FnMut(&str, &str, Option<&AttemptStagingMarker>) -> bool,
) -> io::Result<usize> {
    if confined_real_dir(project_path, ".staging")?.is_none() {
        return Ok(0);
    }
    let Some(attempts_root) = confined_real_dir(project_path, ATTEMPT_STAGING_DIR_REL)? else {
        return Ok(0);
    };
    let mut reclaimed = 0usize;
    let job_entries = match fs::read_dir(&attempts_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    for job_entry in job_entries.flatten() {
        let Some(job_id) = job_entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !is_safe_attempt_component(&job_id) {
            continue;
        }
        let job_rel = format!("{ATTEMPT_STAGING_DIR_REL}/{job_id}");
        let Some(job_path) = confined_real_dir(project_path, &job_rel)? else {
            continue;
        };
        let Ok(attempt_entries) = fs::read_dir(&job_path) else {
            continue;
        };
        for attempt_entry in attempt_entries.flatten() {
            let Some(attempt_id) = attempt_entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !is_safe_attempt_component(&attempt_id) {
                continue;
            }
            let Ok(attempt_rel) = attempt_staging_dir_rel(&job_id, &attempt_id) else {
                continue;
            };
            let Some(attempt_path) = confined_real_dir(project_path, &attempt_rel)? else {
                continue;
            };
            let marker = read_attempt_marker(&attempt_path);
            if !is_live_attempt(&job_id, &attempt_id, marker.as_ref())
                && matches!(
                    cleanup_attempt_staging(project_path, &job_id, &attempt_id),
                    Ok(true)
                )
            {
                reclaimed += 1;
            }
        }
        remove_empty_real_dir(project_path, &job_rel);
    }
    remove_empty_real_dir(project_path, ATTEMPT_STAGING_DIR_REL);
    remove_empty_real_dir(project_path, ".staging");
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

    #[cfg(unix)]
    #[test]
    fn reclaim_and_cleanup_refuse_symlinked_staging_dirs_and_never_delete_external_targets() {
        use std::os::unix::fs::symlink;

        // Case 1: symlinked `<job_id>` directory pointing to an external tempdir containing an
        // attempt-shaped child directory.
        {
            let project_dir = tempfile::tempdir().unwrap();
            let external_dir = tempfile::tempdir().unwrap();
            let victim_file = external_dir.path().join("att_victim/assets/keep.png");
            fs::create_dir_all(victim_file.parent().unwrap()).unwrap();
            fs::write(&victim_file, b"external-precious-data").unwrap();

            let attempts_dir = project_dir.path().join(ATTEMPT_STAGING_DIR_REL);
            fs::create_dir_all(&attempts_dir).unwrap();
            symlink(external_dir.path(), attempts_dir.join("job_escape")).unwrap();

            let reclaimed =
                reclaim_orphaned_attempt_staging_in_project(project_dir.path(), |_, _, _| false)
                    .unwrap();
            assert_eq!(reclaimed, 0);
            assert!(
                victim_file.is_file(),
                "external directory child must never be deleted through symlinked job_id"
            );
            assert!(
                cleanup_attempt_staging(project_dir.path(), "job_escape", "att_victim").is_err(),
                "direct cleanup must also refuse symlinked job_id ancestor"
            );
            assert!(victim_file.is_file());
        }

        // Case 2: symlinked `.staging/attempts` pointing to an external tempdir containing
        // `<job_id>/<attempt_id>`.
        {
            let project_dir = tempfile::tempdir().unwrap();
            let external_dir = tempfile::tempdir().unwrap();
            let victim_file = external_dir.path().join("job_1/att_victim/assets/keep.png");
            fs::create_dir_all(victim_file.parent().unwrap()).unwrap();
            fs::write(&victim_file, b"external-precious-data").unwrap();

            let staging_dir = project_dir.path().join(".staging");
            fs::create_dir_all(&staging_dir).unwrap();
            symlink(external_dir.path(), staging_dir.join("attempts")).unwrap();

            let reclaimed =
                reclaim_orphaned_attempt_staging_in_project(project_dir.path(), |_, _, _| false)
                    .unwrap();
            assert_eq!(reclaimed, 0);
            assert!(
                victim_file.is_file(),
                "external directory child must never be deleted through symlinked .staging/attempts"
            );
            assert!(
                cleanup_attempt_staging(project_dir.path(), "job_1", "att_victim").is_err(),
                "direct cleanup must refuse symlinked .staging/attempts"
            );
            assert!(victim_file.is_file());
        }

        // Case 3: symlinked `.staging` or `<attempt_id>` (both external and in-project target).
        {
            let project_dir = tempfile::tempdir().unwrap();
            let external_dir = tempfile::tempdir().unwrap();
            let external_victim = external_dir.path().join("keep.png");
            fs::write(&external_victim, b"external").unwrap();

            let internal_victim = project_dir.path().join("assets/public.png");
            fs::create_dir_all(internal_victim.parent().unwrap()).unwrap();
            fs::write(&internal_victim, b"public").unwrap();

            let job_dir = project_dir
                .path()
                .join(ATTEMPT_STAGING_DIR_REL)
                .join("job_1");
            fs::create_dir_all(&job_dir).unwrap();
            symlink(external_dir.path(), job_dir.join("att_ext")).unwrap();
            symlink(project_dir.path().join("assets"), job_dir.join("att_int")).unwrap();

            let reclaimed =
                reclaim_orphaned_attempt_staging_in_project(project_dir.path(), |_, _, _| false)
                    .unwrap();
            assert_eq!(reclaimed, 0);
            assert!(external_victim.is_file());
            assert!(
                internal_victim.is_file(),
                "in-project symlink target (assets/) must never be deleted"
            );
            assert!(cleanup_attempt_staging(project_dir.path(), "job_1", "att_ext").is_err());
            assert!(cleanup_attempt_staging(project_dir.path(), "job_1", "att_int").is_err());
            assert!(external_victim.is_file());
            assert!(internal_victim.is_file());
        }
    }

    #[cfg(unix)]
    #[test]
    fn promotion_refuses_another_attempt_and_private_carry_aliases() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let target = "assets/videos/genset/take.mp4";
        let staged = staged_relative_path("job", "winner", target).unwrap();
        let other = root.join(staged_relative_path("job", "other", target).unwrap());
        let staged_file = root.join(&staged);
        fs::create_dir_all(other.parent().unwrap()).unwrap();
        fs::write(&other, b"other attempt").unwrap();
        fs::create_dir_all(staged_file.parent().unwrap()).unwrap();
        symlink(&other, &staged_file).unwrap();
        let fact = serde_json::json!({"mediaPath":target, STAGED_MEDIA_PATH_KEY:staged});
        assert!(
            promote_asset_write_staged_files(root, "job", Some("winner"), &mut fact.clone())
                .is_err()
        );
        assert!(!root.join(target).exists());
        assert!(other.is_file());

        fs::remove_file(&staged_file).unwrap();
        fs::write(&staged_file, b"winning attempt").unwrap();
        let private = root.join(h3_continuity_file_rel("owner").unwrap());
        fs::create_dir_all(private.parent().unwrap()).unwrap();
        fs::write(&private, b"immutable carry").unwrap();
        fs::create_dir_all(root.join(target).parent().unwrap()).unwrap();
        symlink(&private, root.join(target)).unwrap();
        assert!(
            promote_asset_write_staged_files(root, "job", Some("winner"), &mut fact.clone())
                .is_err()
        );
        assert!(staged_file.is_file());
        assert_eq!(fs::read(private).unwrap(), b"immutable carry");
    }

    #[cfg(unix)]
    #[test]
    fn person_track_masks_cannot_alias_other_attempts_or_carry_state() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let first = "person-tracks/track_test/masks/frame_000001.png";
        let second = "person-tracks/track_test/masks/frame_000002.png";
        let prefix = attempt_staging_dir_rel("job", "winner").unwrap();
        let staged_first = root.join(&prefix).join(first);
        let staged_second = root.join(&prefix).join(second);
        let other_prefix = attempt_staging_dir_rel("job", "other").unwrap();
        let other_file = root.join(other_prefix).join(second);
        fs::create_dir_all(staged_first.parent().unwrap()).unwrap();
        fs::create_dir_all(other_file.parent().unwrap()).unwrap();
        fs::write(&staged_first, b"first mask").unwrap();
        fs::write(&other_file, b"other attempt").unwrap();
        symlink(&other_file, &staged_second).unwrap();
        let write = serde_json::json!({
            "attemptId": "winner", "track": {
                "schemaVersion": 1, "id": "track_test", "projectId": "project",
                "lineage": {"jobId": "job"},
                "frames": [{"mask": first}, {"mask": second}]
            }
        });
        assert!(promote_person_track_masks(root, &write, "project", "job", "winner").is_err());
        assert!(staged_first.exists());
        assert!(!root.join(first).exists());

        fs::remove_file(&staged_second).unwrap();
        fs::write(&staged_second, b"second mask").unwrap();
        let private = root.join(h3_continuity_file_rel("owner").unwrap());
        fs::create_dir_all(private.parent().unwrap()).unwrap();
        fs::write(&private, b"immutable carry").unwrap();
        fs::create_dir_all(root.join(second).parent().unwrap()).unwrap();
        symlink(&private, root.join(second)).unwrap();
        assert!(promote_person_track_masks(root, &write, "project", "job", "winner").is_err());
        assert!(staged_first.exists());
        assert!(!root.join(first).exists());
        assert_eq!(fs::read(&private).unwrap(), b"immutable carry");
        assert_eq!(fs::read(&other_file).unwrap(), b"other attempt");
    }

    #[test]
    fn promotion_rejects_project_metadata_and_non_output_targets_without_partial_moves() {
        for allowed in [
            "assets/images/gs/out.png",
            "assets/images/gs/asset_1/vector.svg",
            "assets/images/gs/asset_1/preview.png",
            "assets/tensors/gs/0000.npy",
            "assets/tensors/gs/0000.sceneworks-workflow.json",
            "assets/documents/doc_1.json",
            "assets/videos/gs/clip.mp4",
            "assets/audios/gs/take.wav",
            "assets/audio/gs/take.wav",
            "assets/depth/gs/map.npy",
            "assets/depth/gs/map.preview.png",
            "assets/frames/frame_001.png",
            "assets/renders/render_001.mp4",
            "assets/poses/pose_001.json",
            "assets/keypoints/kps_001.json",
            "assets/masks/track_1/m0.png",
        ] {
            validate_generated_output_target_rel(allowed)
                .unwrap_or_else(|err| panic!("expected allowed target '{allowed}', got {err}"));
        }

        for rejected in [
            "project.db",
            "project.json",
            "generation-sets/gs_1.json",
            "assets/uploads/user.png",
            "assets/root.png",
            "assets/images/.hidden.png",
            "assets/images/gs/out.sceneworks.json",
            ".staging/attempts/job_1/att_1/assets/images/gs/out.png",
            "../escape.png",
        ] {
            assert!(
                validate_generated_output_target_rel(rejected).is_err(),
                "target '{rejected}' must be rejected"
            );
            assert!(
                staged_relative_path("job_1", "att_1", rejected).is_err(),
                "staged_relative_path must reject '{rejected}'"
            );
        }

        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let original_db = b"original-sqlite-bytes";
        let original_json = b"{\"id\":\"proj_1\"}";
        fs::write(project.join("project.db"), original_db).unwrap();
        fs::write(project.join("project.json"), original_json).unwrap();

        let staged_primary =
            staged_relative_path("job_1", "att_1", "assets/images/gs/good.png").unwrap();
        let staged_primary_abs = project.join(&staged_primary);
        fs::create_dir_all(staged_primary_abs.parent().unwrap()).unwrap();
        fs::write(&staged_primary_abs, b"good-png").unwrap();

        let staged_evil =
            staged_relative_path("job_1", "att_1", "assets/images/gs/evil.bin").unwrap();
        let staged_evil_abs = project.join(&staged_evil);
        fs::write(&staged_evil_abs, b"attacker-overwrite").unwrap();

        // Direct promote_staged_file refuses project.db and project.json.
        assert!(
            promote_staged_file(project, "job_1", Some("att_1"), &staged_evil, "project.db")
                .is_err()
        );
        assert!(promote_staged_file(
            project,
            "job_1",
            Some("att_1"),
            &staged_evil,
            "project.json"
        )
        .is_err());
        assert_eq!(fs::read(project.join("project.db")).unwrap(), original_db);
        assert_eq!(
            fs::read(project.join("project.json")).unwrap(),
            original_json
        );

        // mediaPath targeting project.db is rejected by both validate_asset_writes_staging and promote_asset_write_staged_files.
        let mut evil_media_fact = json!({
            "assetId": "asset_evil",
            "mediaPath": "project.db",
            STAGED_MEDIA_PATH_KEY: staged_evil,
        });
        assert!(
            validate_asset_writes_staging(&[evil_media_fact.clone()], "job_1", Some("att_1"))
                .is_err()
        );
        assert!(promote_asset_write_staged_files(
            project,
            "job_1",
            Some("att_1"),
            &mut evil_media_fact
        )
        .is_err());
        assert_eq!(fs::read(project.join("project.db")).unwrap(), original_db);

        // Valid primary paired with malicious companion targetPath: NEITHER project.db NOR primary is promoted!
        let mut evil_companion_fact = json!({
            "assetId": "asset_good",
            "mediaPath": "assets/images/gs/good.png",
            STAGED_MEDIA_PATH_KEY: staged_primary,
            STAGED_COMPANIONS_KEY: [{
                "stagedPath": staged_evil,
                "targetPath": "project.db",
            }],
        });
        assert!(validate_asset_writes_staging(
            &[evil_companion_fact.clone()],
            "job_1",
            Some("att_1")
        )
        .is_err());
        assert!(promote_asset_write_staged_files(
            project,
            "job_1",
            Some("att_1"),
            &mut evil_companion_fact
        )
        .is_err());
        assert_eq!(fs::read(project.join("project.db")).unwrap(), original_db);
        assert!(
            !project.join("assets/images/gs/good.png").exists(),
            "bad companion target must abort before promoting primary file"
        );
        assert!(
            staged_primary_abs.is_file(),
            "primary staged file must remain untouched when companion validation fails"
        );
    }
}
