//! Multipart staging ownership; callers retain their accepted fields, limits and error messages.
use crate::{stream_multipart_field_to_file, ApiError, AppState, Multipart, MAX_UPLOAD_BYTES};
use axum::extract::multipart::Field;
use axum::extract::{FromRequest, Request};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use sceneworks_core::contracts::JobSnapshot;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

/// Model and LoRA imports accept either their typed JSON request or a multipart form with
/// private staged files. The selected parser owns validation and parse-error cleanup; this
/// boundary owns cleanup if the queue rejects an otherwise successfully parsed upload.
#[allow(clippy::result_large_err)]
pub(crate) async fn submit_import_request<P, Parsed, Queued>(
    state: AppState,
    request: Request,
    parse_multipart: impl FnOnce(AppState, Multipart) -> Parsed,
    queue_job: impl FnOnce(AppState, P) -> Queued,
) -> Result<(StatusCode, Json<JobSnapshot>), Response>
where
    P: DeserializeOwned + Send,
    Parsed: Future<Output = Result<(P, Vec<PathBuf>), ApiError>> + Send,
    Queued: Future<Output = Result<(StatusCode, Json<JobSnapshot>), ApiError>> + Send,
{
    let is_multipart = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("multipart/form-data"));
    if is_multipart {
        let multipart = Multipart::from_request(request, &state)
            .await
            .map_err(|error| ApiError::bad_request(error.to_string()).into_response())?;
        let (payload, staged_paths) = parse_multipart(state.clone(), multipart)
            .await
            .map_err(IntoResponse::into_response)?;
        let result = queue_job(state, payload).await;
        if result.is_err() {
            for path in &staged_paths {
                cleanup_staged_upload(path).await;
            }
        }
        return result.map_err(IntoResponse::into_response);
    }
    let Json(payload) = Json::<P>::from_request(request, &state)
        .await
        .map_err(crate::json_rejection_response)?;
    queue_job(state, payload)
        .await
        .map_err(IntoResponse::into_response)
}

/// Common display-name precedence. Linked checkpoints additionally prefer their selected file's
/// stem before URL/local sources; LoRA callers have no linked selection.
pub(crate) fn import_display_name(
    name: Option<&str>,
    repo: Option<&str>,
    linked_path: Option<&str>,
    source_url: Option<&str>,
    source_path: Option<&str>,
    default_name: &str,
) -> String {
    let file_stem = |path: &str| {
        Path::new(path)
            .file_stem()
            .and_then(|value| value.to_str())
            .map(str::to_owned)
    };
    name.or(repo)
        .map(str::to_owned)
        .or_else(|| linked_path.and_then(file_stem))
        .or_else(|| source_url.and_then(|url| crate::lora_source_url_file_stem(url).ok()))
        .or_else(|| source_path.and_then(file_stem))
        .unwrap_or_else(|| default_name.to_owned())
}

/// `filename` selects a private per-upload directory. Without it, the caller's cache directory
/// owns uniquely named temporary files and must survive cleanup (assets/training/pose/keypoint).
pub(crate) async fn stage_upload(
    state: &AppState,
    field: Field<'_>,
    subdir: &str,
    filename: Option<&str>,
    limit: usize,
    limit_message: impl FnOnce() -> String,
) -> Result<PathBuf, ApiError> {
    let root = state.settings.data_dir.join("cache").join(subdir);
    let (directory, name) = match filename {
        Some(name) => (
            root.join(format!("upload-{}", Uuid::new_v4().simple())),
            name.to_owned(),
        ),
        None => (root, format!("upload-{}.tmp", Uuid::new_v4().simple())),
    };
    tokio::fs::create_dir_all(&directory)
        .await
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let path = directory.join(name);
    stream_multipart_field_to_file(field, &path, limit, limit_message, || {
        cleanup_staged_upload(&path)
    })
    .await?;
    Ok(path)
}

/// Best-effort cleanup of a staged file and its empty private upload directory. Shared cache
/// roots have no `upload-<uuid>` name and remain available to the other in-flight requests.
pub(crate) async fn cleanup_staged_upload(path: &Path) {
    let _ = tokio::fs::remove_file(path).await;
    if let Some(parent) = path.parent().filter(|parent| {
        parent
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("upload-"))
    }) {
        let _ = tokio::fs::remove_dir(parent).await;
    }
}

/// The pose and keypoint source routes accept the same ordered repeated `file` fields.
pub(crate) async fn stage_image_sources(
    state: &AppState,
    multipart: &mut Multipart,
    subdir: &str,
) -> Result<Vec<Value>, ApiError> {
    let mut sources = Vec::new();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?
    {
        if field.name() != Some("file") {
            continue;
        }
        let display_name = field.file_name().unwrap_or("image").to_owned();
        let path = stage_upload(state, field, subdir, None, MAX_UPLOAD_BYTES, || {
            "Uploaded file is too large".to_owned()
        })
        .await?;
        sources.push(json!({"path": path.to_string_lossy(), "displayName": display_name}));
    }
    if sources.is_empty() {
        return Err(ApiError::bad_request("At least one image file is required"));
    }
    Ok(sources)
}

pub(crate) fn sweep_stale_upload_entries(
    data_dir: &Path,
    subdir: &str,
    cutoff: SystemTime,
    should_continue: impl Fn() -> bool,
    retained: impl Fn(&std::fs::DirEntry) -> bool,
) -> std::io::Result<usize> {
    let upload_root = data_dir.join("cache").join(subdir);
    let entries = match std::fs::read_dir(upload_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut removed = 0usize;
    for entry in entries {
        if !should_continue() {
            break;
        }
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::warn!(
                    event = "stale_upload_entry_read_failed",
                    sweep = subdir,
                    error = %error,
                    "could not read a stale-upload dir entry; skipping it"
                );
                continue;
            }
        };
        if !entry.file_name().to_string_lossy().starts_with("upload-") {
            continue;
        }
        if retained(&entry) {
            continue;
        }
        if !should_continue() {
            break;
        }
        let is_dir = match entry.file_type() {
            Ok(file_type) => file_type.is_dir(),
            Err(error) => {
                tracing::warn!(
                    event = "stale_upload_stat_failed",
                    sweep = subdir,
                    error = %error,
                    "could not stat a stale-upload entry; skipping it"
                );
                continue;
            }
        };
        if !should_continue() {
            break;
        }
        let modified = match entry.metadata() {
            Ok(metadata) => metadata.modified().unwrap_or(UNIX_EPOCH),
            Err(error) => {
                tracing::warn!(
                    event = "stale_upload_stat_failed",
                    sweep = subdir,
                    error = %error,
                    "could not read a stale-upload entry's mtime; skipping it"
                );
                continue;
            }
        };
        if modified <= cutoff && should_continue() {
            let path = entry.path();
            let removal = if is_dir {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
            match removal {
                Ok(()) => removed += 1,
                Err(error) => {
                    // Best-effort: one locked/permission-denied temp must not block
                    // reclaiming the rest of the stale entries in this sweep.
                    tracing::warn!(
                        event = "stale_upload_remove_failed",
                        sweep = subdir,
                        error = %error,
                        "could not remove a stale upload entry; leaving it and continuing"
                    );
                }
            }
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cleanup_removes_private_staging_but_retains_shared_and_nonempty_directories() {
        let temp = tempfile::tempdir().unwrap();
        let private = temp.path().join("upload-0123456789abcdef");
        let shared = temp.path().join("pose-uploads");
        for directory in [&private, &shared] {
            tokio::fs::create_dir_all(directory).await.unwrap();
            let file = directory.join("source.png");
            tokio::fs::write(&file, b"metadata-only staged bytes")
                .await
                .unwrap();
            cleanup_staged_upload(&file).await;
            assert!(!file.exists());
        }
        assert!(!private.exists());
        assert!(shared.exists());
        let private = temp.path().join("upload-still-owned");
        tokio::fs::create_dir_all(&private).await.unwrap();
        let retained = private.join("another-file");
        tokio::fs::write(&retained, b"another owner").await.unwrap();
        let file = private.join("aborted");
        tokio::fs::write(&file, b"aborted field").await.unwrap();
        cleanup_staged_upload(&file).await;
        assert!(retained.is_file());
    }
}
