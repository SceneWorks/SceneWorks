//! Queue exact originals for the CPU detector. Neither source form imports an asset or reads its metadata.
use super::*;
use sceneworks_core::image_ai_analysis as analysis;
use sceneworks_image_quality::forensics::MAX_SOURCE_BYTES;
use tokio::io::AsyncReadExt;

pub(super) const MAX_MULTIPART_BYTES: usize = MAX_SOURCE_BYTES + 64 * 1024;

fn io_error(error: std::io::Error) -> ApiError {
    ApiError::internal(format!("Image analysis storage: {error}"))
}

async fn asset_id_field(
    mut field: axum::extract::multipart::Field<'_>,
) -> Result<String, ApiError> {
    let mut id = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?
    {
        if id.len() + chunk.len() > 256 {
            return Err(ApiError::bad_request("Invalid image asset ID"));
        }
        id.extend_from_slice(&chunk);
    }
    String::from_utf8(id)
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad_request("Invalid image asset ID"))
}

async fn stage_original(
    state: &AppState,
    project_id: &str,
    mut multipart: Multipart,
) -> Result<(tempfile::TempDir, String), ApiError> {
    let project_path = project_path_for_id(state.clone(), project_id).await?;
    let root = analysis::cache_root(&state.settings.data_dir).map_err(io_error)?;
    tokio::fs::create_dir_all(&root).await.map_err(io_error)?;
    let token = Uuid::new_v4().simple().to_string();
    let directory = analysis::input_directory_name(&token).map_err(io_error)?;
    // No suffix: the random, server-generated token is the entire durable name. An unused or
    // partially received upload is removed even if the client disconnects during the stream.
    let staged = analysis::private_directory(&root, &directory).map_err(io_error)?;
    let original = staged.path().join(analysis::ORIGINAL);
    let required = || ApiError::bad_request("Provide exactly one assetId or original file");
    let field = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?
        .ok_or_else(required)?;
    match field.name() {
        Some("file") => {
            stream_multipart_field_to_file(
                field,
                &original,
                MAX_SOURCE_BYTES,
                || "Image analysis original exceeds the supported size".into(),
                || async {},
            )
            .await?;
        }
        Some("assetId") => {
            let asset_id = asset_id_field(field).await?;
            let path = resolve_project_confined_asset_path(
                state.clone(),
                project_id,
                &asset_id,
                &project_path,
            )
            .await?;
            let source = tokio::fs::File::open(path).await.map_err(io_error)?;
            let mut target = tokio::fs::File::create_new(&original)
                .await
                .map_err(io_error)?;
            tokio::io::copy(&mut source.take(MAX_SOURCE_BYTES as u64 + 1), &mut target)
                .await
                .map_err(io_error)?;
            target.flush().await.map_err(io_error)?;
        }
        _ => return Err(required()),
    }
    if multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?
        .is_some()
    {
        return Err(required());
    }
    match tokio::fs::metadata(&original)
        .await
        .map_err(io_error)?
        .len()
    {
        0 => return Err(ApiError::bad_request("Original image is empty")),
        len if len > MAX_SOURCE_BYTES as u64 => {
            return Err(ApiError::payload_too_large(
                "Image analysis original exceeds the supported size",
            ))
        }
        _ => {}
    }

    Ok((staged, token))
}

pub(super) async fn create_job(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    multipart: Multipart,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let (staged, token) = stage_original(&state, &project_id, multipart).await?;
    let mut payload = JsonObject::new();
    payload.insert(analysis::INPUT_KEY.into(), json!(token));
    // The enqueue runs a blocking DB transaction. Keeping the path first also covers a client
    // disconnect after SQLite commits but before this future observes success. Startup reclaims
    // an interrupted pre-enqueue directory by comparing its token with retained job rows.
    let retained = staged.keep();
    match create_generation_job(
        state,
        JobType::ImageAiAnalysis,
        Some(project_id),
        None,
        payload,
        "cpu".to_owned(),
    )
    .await
    {
        Ok(job) => Ok((StatusCode::CREATED, Json(public_job_snapshot(job)))),
        Err(error) => {
            let _ = tokio::fs::remove_dir_all(retained).await;
            Err(error)
        }
    }
}

pub(super) async fn get_diagnostic(
    State(state): State<AppState>,
    Path((project_id, job_id, kind)): Path<(String, String, analysis::Diagnostic)>,
) -> Result<Response, ApiError> {
    let job = store_call(state.clone(), move |store, _| store.get_job(&job_id)).await?;
    let missing = || ApiError::from(JobsStoreError::NotFound("Image analysis diagnostic".into()));
    if !analysis::published_diagnostic(&job, &project_id, kind) {
        return Err(missing());
    }
    project_path_for_id(state.clone(), &project_id).await?;
    let path = kind
        .path(&state.settings.data_dir, &job.id)
        .map_err(|_| missing())?;
    let file = tokio::fs::File::open(path).await.map_err(|_| missing())?;
    let metadata = file.metadata().await.map_err(io_error)?;
    if !metadata.is_file() {
        return Err(missing());
    }
    Ok((
        [
            (header::CONTENT_TYPE, "image/png".to_owned()),
            (header::CONTENT_LENGTH, metadata.len().to_string()),
            (header::CACHE_CONTROL, "private, no-store".to_owned()),
            (
                HeaderName::from_static("x-content-type-options"),
                "nosniff".to_owned(),
            ),
        ],
        Body::from_stream(ReaderStream::new(file)),
    )
        .into_response())
}

pub(super) fn sweep(
    data_dir: &FsPath,
    jobs: &JobsStore,
    cutoff: SystemTime,
    should_continue: impl Fn() -> bool,
) -> std::io::Result<usize> {
    let root = analysis::cache_root(data_dir)?;
    let root = match root.canonicalize() {
        Ok(root) => root,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let mut retained = Vec::new();
    for (job, input, result_active) in jobs
        .image_analysis_attachments()
        .map_err(std::io::Error::other)?
    {
        retained.push(root.join(analysis::input_directory_name(&input)?));
        if result_active {
            retained.push(root.join(analysis::output_directory_name(&job)?));
        }
    }
    sweep_stale_uploads_retaining(
        data_dir,
        analysis::CACHE_DIR,
        cutoff,
        should_continue,
        &retained,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::support::{request_raw, test_settings};
    use axum::extract::FromRequest;

    async fn multipart(fields: &[(&str, &[u8])]) -> Multipart {
        let mut body = Vec::new();
        for (name, content) in fields {
            body.extend_from_slice(
                format!("--boundary\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
                    .as_bytes(),
            );
            body.extend_from_slice(content);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--boundary--\r\n");
        let req = Request::builder()
            .method("POST")
            .header("content-type", "multipart/form-data; boundary=boundary")
            .body(Body::from(body))
            .unwrap();
        Multipart::from_request(req, &()).await.unwrap()
    }

    #[tokio::test]
    async fn project_asset_and_direct_upload_snapshot_identical_originals_and_reject_mixed_sources()
    {
        let temp = tempfile::tempdir().unwrap();
        let settings = test_settings(&temp);
        let (app, state) = create_app_with_state(settings).unwrap();
        let project = state
            .project_store
            .create_project("Analysis source")
            .unwrap();
        let other = state.project_store.create_project("Other source").unwrap();
        let rel = "assets/images/set/variant.png";
        let path = PathBuf::from(&project.path).join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = b"selected variant's exact encoded bytes";
        std::fs::write(&path, original).unwrap();
        state.project_store.persist_generated_asset(&project.id,"job","set",&json!({
            "assetId":"selected_variant","mediaPath":rel,"mimeType":"image/png","type":"image","displayName":"irrelevant",
            "createdAt":"2026-11-29T00:00:00Z","mode":"image_generate","model":"model","adapter":"adapter","prompt":"ignored"
        })).unwrap();
        for fields in [
            vec![("file", original.as_slice())],
            vec![("assetId", b"selected_variant".as_slice())],
        ] {
            let (dir, _) = stage_original(&state, &project.id, multipart(&fields).await)
                .await
                .unwrap();
            assert_eq!(
                std::fs::read(dir.path().join(analysis::ORIGINAL)).unwrap(),
                original
            );
        }
        for fields in [
            vec![
                ("file", original.as_slice()),
                ("assetId", b"selected_variant".as_slice()),
            ],
            vec![("file", original.as_slice()), ("file", original.as_slice())],
            vec![("assetId", b"../escape".as_slice())],
            vec![("analysisInputId", b"spoof".as_slice())],
            vec![("assetId", &[b'x'; 257])],
        ] {
            assert!(
                stage_original(&state, &project.id, multipart(&fields).await)
                    .await
                    .is_err()
            );
        }
        assert!(stage_original(
            &state,
            &other.id,
            multipart(&[("assetId", b"selected_variant")]).await
        )
        .await
        .is_err());
        assert_eq!(
            std::fs::read_dir(analysis::cache_root(&state.settings.data_dir).unwrap())
                .unwrap()
                .count(),
            0
        );
        let (status,_,_) = request_raw(app, "POST","/api/v1/jobs", json!({"type":"image_ai_analysis", "projectId":project.id,"requestedGpu":"cpu","payload":{"analysisInputId":"spoof"}}).to_string(),
            &[("content-type","application/json")]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn serving_diagnostics_requires_auth_owner_completed_result_and_declared_kind() {
        let temp = tempfile::tempdir().unwrap();
        let mut settings = test_settings(&temp);
        settings.access_token = "analysis-test".into();
        let (app, state) = create_app_with_state(settings).unwrap();
        let project = state.project_store.create_project("Owner").unwrap();
        let other = state.project_store.create_project("Other").unwrap();
        let job = state
            .jobs_store
            .create_job(CreateJob {
                job_type: JobType::ImageAiAnalysis,
                project_id: Some(project.id.clone()),
                project_name: None,
                payload: JsonObject::new(),
                requested_gpu: "cpu".into(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
            })
            .unwrap();
        let root = analysis::cache_root(&state.settings.data_dir).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        let _dir =
            analysis::private_directory(&root, &analysis::output_directory_name(&job.id).unwrap())
                .unwrap();
        let path = analysis::Diagnostic::Base
            .path(&state.settings.data_dir, &job.id)
            .unwrap();
        let png = b"PNG bytes from the specific terminal job";
        std::fs::write(path, png).unwrap();
        let result = analysis::AnalysisResult {
            score: 50.0,
            interpretation: analysis::Interpretation::Inconclusive,
            detector_version: "test fixture".into(),
            diagnostics: analysis::Diagnostics::for_job(&project.id, &job.id, false, false)
                .unwrap(),
        };
        let url = &result.diagnostics.base;
        let headers = [("x-sceneworks-token", "analysis-test")];
        assert_eq!(
            request_raw(app.clone(), "GET", url, Body::empty(), &[])
                .await
                .0,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            request_raw(app.clone(), "GET", url, Body::empty(), &headers)
                .await
                .0,
            StatusCode::NOT_FOUND
        );
        // A retained historical row exercises the serving boundary without running a detector.
        let connection = rusqlite::Connection::open(&state.settings.jobs_db_path).unwrap();
        connection
            .execute(
                "update jobs set status='completed', result_json=?1 where id=?2",
                rusqlite::params![serde_json::to_string(&result).unwrap(), job.id],
            )
            .unwrap();
        let (status, response_headers, bytes) =
            request_raw(app.clone(), "GET", url, Body::empty(), &headers).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response_headers[header::CONTENT_TYPE], "image/png");
        assert_eq!(bytes, png);
        for absent in [
            url.replace(&project.id, &other.id),
            url.replace("/base", "/ela"),
            url.replace("/base", "/region"),
        ] {
            assert_eq!(
                request_raw(app.clone(), "GET", &absent, Body::empty(), &headers)
                    .await
                    .0,
                StatusCode::NOT_FOUND
            );
        }
        connection
            .execute("update jobs set type='placeholder' where id=?1", [&job.id])
            .unwrap();
        assert_eq!(
            request_raw(app, "GET", url, Body::empty(), &headers)
                .await
                .0,
            StatusCode::NOT_FOUND
        );
    }
}
