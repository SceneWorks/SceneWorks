//! Attempt-owned private output staging, pre-commit manifest hashing/verification,
//! idempotent terminal commit redelivery, and worker startup orphan reclamation
//! (`SW-7059` / `APP-5` / `LANE-4` / PLAN §4.4).
//!
//! Every generation-lane attempt owns a private directory under
//! `<project>/.staging/attempts/<job_id>/<attempt_id>/` and NEVER publishes to
//! `assets/` or `project.db` during `Running`. On cancel, pre-commit failure, or
//! 409 supersession/rejection, cleanup removes ONLY this attempt's staging
//! directory — never touching sibling attempts or already-committed public assets.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::StatusCode;
use sceneworks_core::attempt_staging::{
    attempt_staging_dir_rel, cleanup_attempt_staging, read_attempt_marker, staged_relative_path,
    validate_staged_relative_path, write_attempt_marker, AttemptStagingMarker, StagedCompanionFile,
    ATTEMPT_ID_KEY, ATTEMPT_STAGING_DIR_REL, ATTEMPT_TOKEN_KEY, FINALIZATION_KEY_KEY,
    STAGED_COMPANIONS_KEY, STAGED_MEDIA_PATH_KEY,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, ProgressRequest};
use sceneworks_core::project_store::ProjectStore;
use sceneworks_core::safe_path::{confine_under, Confinement};
use serde_json::Value;
use uuid::Uuid;

use crate::{now_rfc3339, ApiClient, Settings, WorkerError, WorkerResult};

use super::BoxFuture;

/// Per-claim attempt identity and idempotent finalization key scoped to one claimed job future.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AttemptContext {
    pub(crate) attempt_id: String,
    pub(crate) attempt_token: Option<String>,
    pub(crate) finalization_key: String,
}

impl AttemptContext {
    pub(crate) fn from_claim(attempt_id: Option<String>, attempt_token: Option<String>) -> Self {
        let attempt_id = attempt_id
            .filter(|id| sceneworks_core::attempt_staging::is_safe_attempt_component(id))
            .unwrap_or_else(|| format!("att_{}", Uuid::new_v4().simple()));
        let finalization_key = format!("fin_{}", Uuid::new_v4().simple());
        Self {
            attempt_id,
            attempt_token,
            finalization_key,
        }
    }

    pub(crate) fn stamp_progress_request(&self, payload: &mut ProgressRequest, is_terminal: bool) {
        if !payload.extra.contains_key(ATTEMPT_ID_KEY) {
            payload.extra.insert(
                ATTEMPT_ID_KEY.to_owned(),
                Value::String(self.attempt_id.clone()),
            );
        }
        if let Some(token) = &self.attempt_token {
            if !payload.extra.contains_key(ATTEMPT_TOKEN_KEY) {
                payload
                    .extra
                    .insert(ATTEMPT_TOKEN_KEY.to_owned(), Value::String(token.clone()));
            }
        }
        if is_terminal && !payload.extra.contains_key(FINALIZATION_KEY_KEY) {
            payload.extra.insert(
                FINALIZATION_KEY_KEY.to_owned(),
                Value::String(self.finalization_key.clone()),
            );
        }
    }
}

/// Verified receipt for one staged file written into an attempt's private directory.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Fields are inspected by multi-artifact / interleaved document callers & tests.
pub(crate) struct StagedFileRecord {
    pub(crate) output_index: usize,
    pub(crate) asset_id: String,
    pub(crate) target_rel: String,
    pub(crate) staged_rel: String,
    pub(crate) sha256: String,
    pub(crate) companions: Vec<StagedCompanionFile>,
}

/// Attempt-owned private output stager bound to `(project_path, job_id, attempt_id)`.
///
/// Cleanup ownership:
/// - `mark_committed()` transfers staging ownership to the API's promotion & recovery pipeline.
/// - `preserve_for_recovery()` leaves staging intact when a terminal commit fails with an
///   ambiguous 5xx/transport error after retries (so server recovery can still promote if SQLite
///   committed).
/// - `cleanup()` (and `Drop`, unless committed or preserved) deletes ONLY
///   `<project_path>/.staging/attempts/<job_id>/<attempt_id>`.
#[derive(Debug)]
pub(crate) struct AttemptOutputStager {
    project_path: PathBuf,
    job_id: String,
    attempt_id: String,
    worker_id: String,
    finalization_key: String,
    marker_written: bool,
    records: Vec<StagedFileRecord>,
    committed: bool,
    preserve_on_drop: bool,
}

impl AttemptOutputStager {
    pub(crate) fn new(
        project_path: PathBuf,
        job_id: impl Into<String>,
        attempt_id: impl Into<String>,
        worker_id: impl Into<String>,
        finalization_key: impl Into<String>,
    ) -> Self {
        Self {
            project_path,
            job_id: job_id.into(),
            attempt_id: attempt_id.into(),
            worker_id: worker_id.into(),
            finalization_key: finalization_key.into(),
            marker_written: false,
            records: Vec::new(),
            committed: false,
            preserve_on_drop: false,
        }
    }

    /// Construct a stager from the currently scoped [`crate::progress::ACTIVE_ATTEMPT`], falling
    /// back to a fresh local attempt id when called outside a claimed job (e.g. unit tests).
    pub(crate) fn for_active_attempt(
        project_path: PathBuf,
        job_id: impl Into<String>,
        worker_id: impl Into<String>,
    ) -> Self {
        let context = crate::progress::current_attempt_context()
            .unwrap_or_else(|| AttemptContext::from_claim(None, None));
        Self::new(
            project_path,
            job_id,
            context.attempt_id,
            worker_id,
            context.finalization_key,
        )
    }

    pub(crate) fn attempt_id(&self) -> &str {
        &self.attempt_id
    }

    #[allow(dead_code)] // Used by tests and multi-artifact commit diagnostics.
    pub(crate) fn finalization_key(&self) -> &str {
        &self.finalization_key
    }

    #[allow(dead_code)] // Used by tests and staging inspections.
    pub(crate) fn project_path(&self) -> &Path {
        &self.project_path
    }

    #[allow(dead_code)] // Used by tests and staging inspections.
    pub(crate) fn job_id(&self) -> &str {
        &self.job_id
    }

    /// Compute `<project>/.staging/attempts/<job_id>/<attempt_id>` without creating it.
    #[allow(dead_code)] // Used by tests and multi-artifact staging helpers.
    pub(crate) fn attempt_dir(&self) -> WorkerResult<PathBuf> {
        let dir_rel = attempt_staging_dir_rel(&self.job_id, &self.attempt_id)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
        Ok(self.project_path.join(dir_rel))
    }

    /// Ensure the shared attempt marker exists and return the private attempt root.
    pub(crate) fn prepare_attempt_dir(&mut self) -> WorkerResult<PathBuf> {
        if !self.marker_written {
            write_attempt_marker(
                &self.project_path,
                &AttemptStagingMarker {
                    job_id: self.job_id.clone(),
                    attempt_id: self.attempt_id.clone(),
                    worker_id: self.worker_id.clone(),
                    created_at: now_rfc3339(),
                },
            )
            .map_err(|error| WorkerError::Io(std::io::Error::other(error.to_string())))?;
            self.marker_written = true;
        }
        self.attempt_dir()
    }

    /// Prepare the parent directory for a validated public asset target inside the attempt tree.
    pub(crate) fn prepare_staged_target(
        &mut self,
        target_rel: &str,
    ) -> WorkerResult<(String, PathBuf)> {
        self.prepare_attempt_dir()?;
        let staged_rel = staged_relative_path(&self.job_id, &self.attempt_id, target_rel)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
        let staged_abs = confine_under(&self.project_path, &staged_rel, Confinement::SymlinkSafe)?;
        if let Some(parent) = staged_abs.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Ok((staged_rel, staged_abs))
    }

    /// Atomically stage an arbitrary file payload (`bytes`) under this attempt's private tree,
    /// returning its verified [`StagedFileRecord`] with computed SHA-256 digest. Reusable across
    /// single images, vector bundles, and multi-artifact interleaved documents
    /// (`[img_0, img_1, doc.json]`).
    #[allow(dead_code)] // Used by multi-artifact / interleaved staging & fault-injection tests.
    pub(crate) fn stage_bytes(
        &mut self,
        output_index: usize,
        asset_id: impl Into<String>,
        target_rel: &str,
        bytes: &[u8],
    ) -> WorkerResult<StagedFileRecord> {
        let (staged_rel, staged_abs) = self.prepare_staged_target(target_rel)?;
        sceneworks_core::fsutil::write_atomic(&staged_abs, bytes)?;
        let sha256 = sceneworks_core::hashing::sha256_file(&staged_abs)?;
        let record = StagedFileRecord {
            output_index,
            asset_id: asset_id.into(),
            target_rel: target_rel.to_owned(),
            staged_rel,
            sha256,
            companions: Vec::new(),
        };
        self.records.push(record.clone());
        Ok(record)
    }

    /// Record an already-written staged file (e.g. a PNG encoded by `write_image_asset_staged` or
    /// vector SVG+preview) after verifying its confinement and computing its SHA-256 digest.
    #[allow(dead_code)] // Used by vector & detail staging callers.
    pub(crate) fn record_staged_file(
        &mut self,
        output_index: usize,
        asset_id: impl Into<String>,
        target_rel: impl Into<String>,
        staged_rel: impl Into<String>,
        companions: Vec<StagedCompanionFile>,
    ) -> WorkerResult<StagedFileRecord> {
        let staged_rel = staged_rel.into();
        validate_staged_relative_path(&staged_rel, &self.job_id, Some(&self.attempt_id))
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
        let staged_abs = confine_under(&self.project_path, &staged_rel, Confinement::SymlinkSafe)?;
        if !staged_abs.is_file() {
            return Err(WorkerError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("staged artifact missing at {staged_rel}"),
            )));
        }
        for companion in &companions {
            validate_staged_relative_path(
                &companion.staged_path,
                &self.job_id,
                Some(&self.attempt_id),
            )
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
            let companion_abs = confine_under(
                &self.project_path,
                &companion.staged_path,
                Confinement::SymlinkSafe,
            )?;
            if !companion_abs.is_file() {
                return Err(WorkerError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("staged companion missing at {}", companion.staged_path),
                )));
            }
        }
        let sha256 = sceneworks_core::hashing::sha256_file(&staged_abs)?;
        let record = StagedFileRecord {
            output_index,
            asset_id: asset_id.into(),
            target_rel: target_rel.into(),
            staged_rel,
            sha256,
            companions,
        };
        self.records.push(record.clone());
        Ok(record)
    }

    /// Hash and verify EVERY staged output declared in `asset_writes` in exact output order
    /// before terminal commit. Fails closed if any asset is missing, escapes this attempt's
    /// staging tree, duplicates an `assetId`, or misses a declared companion file.
    pub(crate) fn verify_and_hash_manifest(
        &self,
        asset_writes: &[Value],
    ) -> WorkerResult<Vec<(String, String)>> {
        let mut seen_ids = BTreeSet::new();
        let mut verified = Vec::with_capacity(asset_writes.len());
        for fact in asset_writes {
            let asset_id = fact
                .get("assetId")
                .and_then(Value::as_str)
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("staged asset write missing assetId".to_owned())
                })?;
            if !seen_ids.insert(asset_id.to_owned()) {
                return Err(WorkerError::InvalidPayload(format!(
                    "duplicate assetId '{asset_id}' in staged manifest"
                )));
            }
            let relative = fact
                .get(STAGED_MEDIA_PATH_KEY)
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    WorkerError::InvalidPayload(format!(
                        "staged asset '{asset_id}' missing {STAGED_MEDIA_PATH_KEY}"
                    ))
                })?;
            validate_staged_relative_path(relative, &self.job_id, Some(&self.attempt_id))
                .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
            let path = confine_under(&self.project_path, relative, Confinement::SymlinkSafe)?;
            if !path.is_file() {
                return Err(WorkerError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("staged file missing for '{asset_id}': {relative}"),
                )));
            }
            if let Some(companions_val) = fact.get(STAGED_COMPANIONS_KEY) {
                let companions: Vec<StagedCompanionFile> =
                    serde_json::from_value(companions_val.clone()).map_err(WorkerError::Json)?;
                for companion in companions {
                    validate_staged_relative_path(
                        &companion.staged_path,
                        &self.job_id,
                        Some(&self.attempt_id),
                    )
                    .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
                    let comp_path = confine_under(
                        &self.project_path,
                        &companion.staged_path,
                        Confinement::SymlinkSafe,
                    )?;
                    if !comp_path.is_file() {
                        return Err(WorkerError::Io(std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            format!(
                                "staged companion missing for '{asset_id}': {}",
                                companion.staged_path
                            ),
                        )));
                    }
                }
            }
            let digest = sceneworks_core::hashing::sha256_file(&path)?;
            verified.push((asset_id.to_owned(), digest));
        }
        Ok(verified)
    }

    /// Hash one staged artifact inside this attempt's staging tree (for `image_execution_receipt`).
    pub(crate) fn hash_staged_or_public(&self, relative: &str) -> WorkerResult<String> {
        if relative.starts_with(&format!("{ATTEMPT_STAGING_DIR_REL}/")) {
            validate_staged_relative_path(relative, &self.job_id, Some(&self.attempt_id))
                .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
        }
        let path = confine_under(&self.project_path, relative, Confinement::SymlinkSafe)?;
        Ok(sceneworks_core::hashing::sha256_file(&path)?)
    }

    /// Transfer staging ownership to the API once terminal commit succeeded.
    pub(crate) fn mark_committed(&mut self) {
        self.committed = true;
    }

    /// Preserve staged files when terminal commit ended with an ambiguous 5xx/transport failure
    /// (the server may have committed in SQLite and still need staged files for recovery).
    pub(crate) fn preserve_for_recovery(&mut self) {
        self.preserve_on_drop = true;
    }

    /// Delete ONLY `<project>/.staging/attempts/<job_id>/<attempt_id>`, never touching sibling
    /// attempts or public assets.
    pub(crate) fn cleanup(&mut self) -> WorkerResult<bool> {
        if self.committed || self.preserve_on_drop {
            return Ok(false);
        }
        self.marker_written = false;
        cleanup_attempt_staging(&self.project_path, &self.job_id, &self.attempt_id)
            .map_err(|error| WorkerError::Io(std::io::Error::other(error.to_string())))
    }
}

impl Drop for AttemptOutputStager {
    fn drop(&mut self) {
        if !self.committed && !self.preserve_on_drop {
            let _ = cleanup_attempt_staging(&self.project_path, &self.job_id, &self.attempt_id);
        }
    }
}

pub(crate) type SharedAttemptStager = Arc<Mutex<AttemptOutputStager>>;

pub(crate) fn shared_stager(stager: AttemptOutputStager) -> SharedAttemptStager {
    Arc::new(Mutex::new(stager))
}

/// Transport seam for idempotent terminal commit redelivery (`SW-7059` / AC2).
pub(crate) trait TerminalTransport: Send + Sync {
    fn send_terminal<'a>(
        &'a self,
        job_id: &'a str,
        payload: &'a ProgressRequest,
    ) -> BoxFuture<'a, WorkerResult<JobSnapshot>>;
}

/// Production [`TerminalTransport`] posting directly through [`ApiClient`].
pub(crate) struct ApiTerminalTransport<'a> {
    api: &'a ApiClient,
}

impl<'a> ApiTerminalTransport<'a> {
    pub(crate) fn new(api: &'a ApiClient) -> Self {
        Self { api }
    }
}

impl TerminalTransport for ApiTerminalTransport<'_> {
    fn send_terminal<'a>(
        &'a self,
        job_id: &'a str,
        payload: &'a ProgressRequest,
    ) -> BoxFuture<'a, WorkerResult<JobSnapshot>> {
        Box::pin(async move {
            self.api
                .post_json(&format!("/api/v1/jobs/{job_id}/progress"), payload)
                .await
        })
    }
}

/// Bounded retry policy for idempotent terminal commit redelivery.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TerminalCommitPolicy {
    pub(crate) max_attempts: usize,
    pub(crate) base_backoff: Duration,
    pub(crate) max_backoff: Duration,
}

impl Default for TerminalCommitPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 5,
            base_backoff: Duration::from_millis(150),
            max_backoff: Duration::from_secs(2),
        }
    }
}

/// Returns `true` when a terminal commit error may represent a lost acknowledgement or transient
/// transport/server error where redelivering with the identical `(attempt_id, finalization_key)`
/// is safe and required.
pub(crate) fn is_retryable_terminal_commit_error(error: &WorkerError) -> bool {
    match error {
        WorkerError::Http(_) => true,
        WorkerError::Api { status, .. } => {
            status.is_server_error()
                || *status == StatusCode::REQUEST_TIMEOUT
                || *status == StatusCode::TOO_MANY_REQUESTS
        }
        _ => false,
    }
}

/// Returns `true` when the server rejected `Completed` with 409 because `cancel_requested == 1`.
pub(crate) fn is_cancel_requested_conflict(error: &WorkerError) -> bool {
    matches!(
        error,
        WorkerError::Api {
            status,
            code: Some(code),
            detail,
        } if *status == StatusCode::CONFLICT
            && code == "attempt_superseded"
            && detail.contains("cancel_requested")
    )
}

/// Returns `true` when the server rejected the report with 409 conflict (superseded attempt, lost
/// ownership, already-terminal immutability, or conflicting finalization).
pub(crate) fn is_attempt_conflict(error: &WorkerError) -> bool {
    matches!(
        error,
        WorkerError::Api { status, .. } if *status == StatusCode::CONFLICT
    )
}

/// Returns `true` when a terminal commit failure proves the server did NOT commit this attempt
/// (4xx rejection or local validation/IO error), so immediate staging cleanup is safe.
pub(crate) fn is_definitely_uncommitted_error(error: &WorkerError) -> bool {
    match error {
        WorkerError::Api { status, .. } => status.is_client_error(),
        WorkerError::Http(_) => false,
        _ => true,
    }
}

/// Deliver a terminal [`ProgressRequest`] through `transport`, retrying lost-ack and transient
/// transport/5xx failures with the exact same `(attempt_id, finalization_key)` so the server
/// returns the committed [`JobSnapshot`] idempotently instead of routing into `fail_job(Failed)`.
pub(crate) async fn commit_terminal_with_redelivery(
    transport: &dyn TerminalTransport,
    job_id: &str,
    mut payload: ProgressRequest,
    attempt_id: Option<&str>,
    attempt_token: Option<&str>,
    finalization_key: Option<&str>,
    policy: TerminalCommitPolicy,
) -> WorkerResult<JobSnapshot> {
    if let Some(attempt_id) = attempt_id {
        if !payload.extra.contains_key(ATTEMPT_ID_KEY) {
            payload.extra.insert(
                ATTEMPT_ID_KEY.to_owned(),
                Value::String(attempt_id.to_owned()),
            );
        }
    }
    if let Some(attempt_token) = attempt_token {
        if !payload.extra.contains_key(ATTEMPT_TOKEN_KEY) {
            payload.extra.insert(
                ATTEMPT_TOKEN_KEY.to_owned(),
                Value::String(attempt_token.to_owned()),
            );
        }
    }
    if let Some(finalization_key) = finalization_key {
        if !payload.extra.contains_key(FINALIZATION_KEY_KEY) {
            payload.extra.insert(
                FINALIZATION_KEY_KEY.to_owned(),
                Value::String(finalization_key.to_owned()),
            );
        }
    }

    let max_attempts = policy.max_attempts.max(1);
    let mut delivery_attempt = 0usize;
    loop {
        delivery_attempt += 1;
        match transport.send_terminal(job_id, &payload).await {
            Ok(snapshot) => return Ok(snapshot),
            Err(error)
                if delivery_attempt < max_attempts
                    && is_retryable_terminal_commit_error(&error) =>
            {
                let multiplier = 1u32
                    .checked_shl((delivery_attempt - 1).min(8) as u32)
                    .unwrap_or(u32::MAX);
                let delay = policy
                    .base_backoff
                    .saturating_mul(multiplier)
                    .min(policy.max_backoff);
                let attempt_id_label = payload
                    .extra
                    .get(ATTEMPT_ID_KEY)
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let finalization_key_label = payload
                    .extra
                    .get(FINALIZATION_KEY_KEY)
                    .and_then(Value::as_str)
                    .unwrap_or("");
                tracing::warn!(
                    event = "terminal_commit_redelivery",
                    jobId = %job_id,
                    attemptId = attempt_id_label,
                    finalizationKey = finalization_key_label,
                    deliveryAttempt = delivery_attempt,
                    maxAttempts = max_attempts,
                    delayMs = delay.as_millis() as u64,
                    error = %error,
                    "terminal commit lost ack or hit transient error; redelivering with same finalizationKey"
                );
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
            }
            Err(error) => return Err(error),
        }
    }
}

/// Handle a failed terminal commit against `stager`: preserve staging on ambiguous 5xx/transport
/// failures (so server recovery can still promote if SQLite committed) and clean ONLY this
/// attempt's staging dir on definite rejections/conflicts.
pub(crate) fn handle_terminal_commit_error(stager: &SharedAttemptStager, error: &WorkerError) {
    let mut guard = stager.lock().unwrap_or_else(|poison| poison.into_inner());
    if is_definitely_uncommitted_error(error) {
        let _ = guard.cleanup();
    } else {
        guard.preserve_for_recovery();
    }
}

/// Finalize an active attempt after the server rejects its terminal `Completed` POST with 409
/// `attempt_superseded` (`cancel_requested`). Cleans any attempt-owned staging directory and
/// posts terminal `JobStatus::Canceled` with active attempt credentials so the job transitions
/// cleanly to `canceled` rather than remaining active and flipping to `interrupted` on the next
/// `Idle` worker heartbeat.
pub(crate) async fn finalize_cancel_barrier_conflict(
    api: &ApiClient,
    job_id: &str,
    stager: Option<&SharedAttemptStager>,
    payload: ProgressRequest,
) {
    if let Some(stager) = stager {
        let _ = stager
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .cleanup();
    }
    let _ = crate::progress::update_job_terminal_with_redelivery(api, job_id, payload).await;
}

/// Worker-startup orphan staging sweep (`SW-7059` / AC1).
///
/// Scans project `.staging/attempts/<job_id>/<attempt_id>` directories written by THIS `worker_id`
/// (from a prior crashed process) and removes ONLY those confirmed via the API to be terminal
/// without pending asset promotion (or 404). Never touches another worker's staging directories or
/// any attempt awaiting server promotion.
pub(crate) async fn reclaim_worker_orphaned_attempt_staging(
    api: &ApiClient,
    settings: &Settings,
) -> WorkerResult<usize> {
    let data_dir = settings.data_dir.clone();
    let worker_id = settings.worker_id.clone();
    let candidates: Vec<(PathBuf, String, String)> = crate::load_progress::spawn_blocking(
        move || -> WorkerResult<Vec<(PathBuf, String, String)>> {
            let store = ProjectStore::new(data_dir, "worker");
            let projects = match store.list_projects_read_only() {
                Ok(projects) => projects,
                Err(_) => return Ok(Vec::new()),
            };
            let mut found = Vec::new();
            for project in projects {
                let project_path = PathBuf::from(&project.path);
                let attempts_root = project_path.join(ATTEMPT_STAGING_DIR_REL);
                let Ok(job_dirs) = std::fs::read_dir(&attempts_root) else {
                    continue;
                };
                for job_entry in job_dirs.flatten() {
                    let job_path = job_entry.path();
                    if !job_path.is_dir() {
                        continue;
                    }
                    let Some(job_id) = job_entry.file_name().to_str().map(str::to_owned) else {
                        continue;
                    };
                    let Ok(attempt_dirs) = std::fs::read_dir(&job_path) else {
                        continue;
                    };
                    for attempt_entry in attempt_dirs.flatten() {
                        let attempt_path = attempt_entry.path();
                        if !attempt_path.is_dir() {
                            continue;
                        }
                        let Some(attempt_id) =
                            attempt_entry.file_name().to_str().map(str::to_owned)
                        else {
                            continue;
                        };
                        let Some(marker) = read_attempt_marker(&attempt_path) else {
                            continue;
                        };
                        if marker.worker_id == worker_id {
                            found.push((project_path.clone(), job_id.clone(), attempt_id));
                        }
                    }
                }
            }
            Ok(found)
        },
    )
    .await
    .map_err(|error| crate::task_join_error("worker orphan staging scan", error))??;

    let mut reclaimed = 0usize;
    for (project_path, job_id, attempt_id) in candidates {
        let safe_to_remove = match api
            .get_json::<JobSnapshot>(&format!("/api/v1/jobs/{job_id}"))
            .await
        {
            Ok(snapshot) => match snapshot.status {
                JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted => true,
                // If already completed AND `assetWrites` has been promoted/cleared, safe to remove.
                JobStatus::Completed => {
                    !snapshot.result.contains_key("assetWrites")
                        && !snapshot.result.contains_key("personTrackWrite")
                }
                _ => false,
            },
            Err(WorkerError::Api { status, .. }) if status == StatusCode::NOT_FOUND => true,
            Err(_) => false,
        };
        if safe_to_remove {
            let removed = crate::load_progress::spawn_blocking(move || {
                cleanup_attempt_staging(&project_path, &job_id, &attempt_id)
                    .map_err(|error| WorkerError::Io(std::io::Error::other(error.to_string())))
            })
            .await
            .map_err(|error| crate::task_join_error("worker orphan staging cleanup", error))??;
            if removed {
                reclaimed += 1;
            }
        }
    }
    Ok(reclaimed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeTerminalTransport {
        failures_before_ok: AtomicUsize,
        fail_kind: Mutex<Option<Box<dyn Fn() -> WorkerError + Send>>>,
        recorded: Mutex<Vec<(String, ProgressRequest)>>,
    }

    impl FakeTerminalTransport {
        fn new(
            failures_before_ok: usize,
            make_err: impl Fn() -> WorkerError + Send + 'static,
        ) -> Self {
            Self {
                failures_before_ok: AtomicUsize::new(failures_before_ok),
                fail_kind: Mutex::new(Some(Box::new(make_err))),
                recorded: Mutex::new(Vec::new()),
            }
        }
    }

    impl TerminalTransport for FakeTerminalTransport {
        fn send_terminal<'a>(
            &'a self,
            job_id: &'a str,
            payload: &'a ProgressRequest,
        ) -> BoxFuture<'a, WorkerResult<JobSnapshot>> {
            let job_id = job_id.to_owned();
            let payload = payload.clone();
            Box::pin(async move {
                self.recorded
                    .lock()
                    .unwrap()
                    .push((job_id.clone(), payload.clone()));
                if self.failures_before_ok.load(Ordering::SeqCst) > 0 {
                    self.failures_before_ok.fetch_sub(1, Ordering::SeqCst);
                    let err = self.fail_kind.lock().unwrap().as_ref().unwrap()();
                    return Err(err);
                }
                let mut snap: JobSnapshot =
                    serde_json::from_value(crate::tests::job_snapshot_json(&job_id, false))
                        .expect("fixture snapshot");
                snap.status = payload.status;
                snap.result = payload.result.unwrap_or_default();
                Ok(snap)
            })
        }
    }

    fn count_files(root: &Path) -> usize {
        fn walk(dir: &Path) -> usize {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return 0;
            };
            entries
                .flatten()
                .map(|entry| {
                    let path = entry.path();
                    if path.is_dir() {
                        walk(&path)
                    } else if path.is_file() {
                        1
                    } else {
                        0
                    }
                })
                .sum()
        }
        walk(root)
    }

    /// M11 Scenario 1 (worker): first-write failure on multi-artifact interleaved bundle
    /// `[img_0, img_1, doc.json]` leaves 0 public files and cleans owned staging.
    #[test]
    fn worker_m11_s1_first_write_failure_cleans_owned_staging_with_zero_public_files() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let mut stager = AttemptOutputStager::new(
            project.to_path_buf(),
            "job_w1",
            "att_w1",
            "worker-1",
            "fin_w1",
        );
        // Simulate first-write refusal (e.g. unsafe/failed write after opening attempt dir).
        let _ = stager
            .prepare_staged_target("assets/images/gs/img_0.png")
            .unwrap();
        assert!(stager.attempt_dir().unwrap().exists());
        // Failure during first write triggers cleanup -> 0 public files, staging removed.
        stager.cleanup().unwrap();
        assert_eq!(count_files(&project.join("assets")), 0);
        assert!(!stager.attempt_dir().unwrap().exists());
    }

    /// M11 Scenario 2 (worker): final-write failure after staging `img_0` and `img_1` privately
    /// leaves 0 public files and cleans owned staging on abort.
    #[test]
    fn worker_m11_s2_final_write_failure_interleaved_document_cleans_staging_zero_public() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let mut stager = AttemptOutputStager::new(
            project.to_path_buf(),
            "job_w2",
            "att_w2",
            "worker-1",
            "fin_w2",
        );
        let img0 = stager
            .stage_bytes(0, "asset_img_0", "assets/images/gs/img_0.png", b"png-0")
            .unwrap();
        let img1 = stager
            .stage_bytes(1, "asset_img_1", "assets/images/gs/img_1.png", b"png-1")
            .unwrap();
        assert_eq!(img0.sha256.len(), 64);
        assert_eq!(img1.sha256.len(), 64);
        // Nothing reached public `assets/` while staging!
        assert_eq!(count_files(&project.join("assets")), 0);
        // Final `doc.json` write fails -> invalid target or I/O error -> cleanup removes all staged files.
        assert!(stager
            .stage_bytes(2, "asset_doc_0", "../escape/doc.json", b"{}")
            .is_err());
        stager.cleanup().unwrap();
        assert_eq!(count_files(&project.join("assets")), 0);
        assert!(!stager.attempt_dir().unwrap().exists());
    }

    /// M11 Scenario 3 (worker): pre-commit manifest verification fails when a staged artifact is
    /// missing before transport commit -> 0 commits, 0 public files, owned staging cleaned.
    #[test]
    fn worker_m11_s3_pre_commit_manifest_failure_cleans_staging_before_commit() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let mut stager = AttemptOutputStager::new(
            project.to_path_buf(),
            "job_w3",
            "att_w3",
            "worker-1",
            "fin_w3",
        );
        let rec0 = stager
            .stage_bytes(0, "asset_0", "assets/images/gs/img_0.png", b"img-0")
            .unwrap();
        let missing_rel =
            staged_relative_path("job_w3", "att_w3", "assets/images/gs/img_1.png").unwrap();
        let writes = vec![
            json!({ "assetId": "asset_0", "mediaPath": "assets/images/gs/img_0.png", STAGED_MEDIA_PATH_KEY: rec0.staged_rel }),
            json!({ "assetId": "asset_1", "mediaPath": "assets/images/gs/img_1.png", STAGED_MEDIA_PATH_KEY: missing_rel }),
        ];
        assert!(stager.verify_and_hash_manifest(&writes).is_err());
        stager.cleanup().unwrap();
        assert_eq!(count_files(&project.join("assets")), 0);
        assert!(!stager.attempt_dir().unwrap().exists());
    }

    /// M11 Scenario 4 & 5 (worker): 409 `cancel_requested` and 409 `attempt_superseded` are NOT
    /// retried, clean ONLY the losing attempt's staging dir, and leave a sibling attempt untouched.
    #[tokio::test]
    async fn worker_m11_s4_s5_conflict_not_retried_and_cleans_only_losing_attempt_staging() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let stager_1 = shared_stager(AttemptOutputStager::new(
            project.to_path_buf(),
            "job_w5",
            "att_old",
            "worker-1",
            "fin_old",
        ));
        let stager_2 = shared_stager(AttemptOutputStager::new(
            project.to_path_buf(),
            "job_w5",
            "att_new",
            "worker-2",
            "fin_new",
        ));
        let rec1 = stager_1
            .lock()
            .unwrap()
            .stage_bytes(0, "stale_0", "assets/images/gs/stale.png", b"stale")
            .unwrap();
        let rec2 = stager_2
            .lock()
            .unwrap()
            .stage_bytes(0, "win_0", "assets/images/gs/win.png", b"winner")
            .unwrap();

        let transport = FakeTerminalTransport::new(5, || WorkerError::Api {
            status: StatusCode::CONFLICT,
            detail:
                "Progress rejected: attempt for job job_w5 was superseded (attempt_id_mismatch)."
                    .to_owned(),
            code: Some("attempt_superseded".to_owned()),
        });
        let payload = crate::progress::progress_payload(
            JobStatus::Completed,
            sceneworks_core::contracts::ProgressStage::Completed,
            1.0,
            "done",
            None,
            None,
            None,
        );
        let err = commit_terminal_with_redelivery(
            &transport,
            "job_w5",
            payload,
            Some("att_old"),
            Some("tok_old"),
            Some("fin_old"),
            TerminalCommitPolicy {
                max_attempts: 4,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(2),
            },
        )
        .await
        .unwrap_err();
        assert!(is_attempt_conflict(&err));
        assert_eq!(
            transport.recorded.lock().unwrap().len(),
            1,
            "409 conflict must never be retried"
        );
        handle_terminal_commit_error(&stager_1, &err);
        assert!(!project.join(&rec1.staged_rel).exists());
        assert!(
            project.join(&rec2.staged_rel).is_file(),
            "attempt 1 cleanup must never touch winning attempt 2's staging dir"
        );
        // Mark attempt 2 committed so Drop preserves it for server promotion.
        stager_2.lock().unwrap().mark_committed();
        drop(stager_2);
        assert!(project.join(&rec2.staged_rel).is_file());
    }

    /// M11 Scenario 7 (worker): lost-ack / 503 transient transport errors retry with the EXACT
    /// SAME `(attemptId, attemptToken, finalizationKey)` and succeed with the committed snapshot!
    #[tokio::test]
    async fn worker_m11_s7_lost_ack_redelivers_with_identical_finalization_key() {
        let transport = FakeTerminalTransport::new(2, || WorkerError::Api {
            status: StatusCode::SERVICE_UNAVAILABLE,
            detail: "transient lost ack".to_owned(),
            code: Some("database_locked".to_owned()),
        });
        let payload = crate::progress::progress_payload(
            JobStatus::Completed,
            sceneworks_core::contracts::ProgressStage::Completed,
            1.0,
            "Generated 2 outputs.",
            None,
            None,
            None,
        );
        let snapshot = commit_terminal_with_redelivery(
            &transport,
            "job_w7",
            payload,
            Some("att_win"),
            Some("tok_win"),
            Some("fin_win_123"),
            TerminalCommitPolicy {
                max_attempts: 4,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(2),
            },
        )
        .await
        .expect("redelivery must succeed on attempt 3");
        assert_eq!(snapshot.status, JobStatus::Completed);
        let calls = transport.recorded.lock().unwrap();
        assert_eq!(calls.len(), 3);
        for (_, sent) in calls.iter() {
            assert_eq!(sent.extra.get(ATTEMPT_ID_KEY), Some(&json!("att_win")));
            assert_eq!(sent.extra.get(ATTEMPT_TOKEN_KEY), Some(&json!("tok_win")));
            assert_eq!(
                sent.extra.get(FINALIZATION_KEY_KEY),
                Some(&json!("fin_win_123"))
            );
        }
    }
}
