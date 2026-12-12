//! Queue exact image bytes for the CPU detector without importing an asset or reading its metadata.
use super::*;
use sceneworks_core::image_ai_analysis::{self as analysis, IMAGE_AI_ANALYSIS_CACHE_DIR};
use sceneworks_image_quality::forensics::MAX_SOURCE_BYTES;
use tokio::io::AsyncReadExt;

pub(super) const MAX_MULTIPART_BYTES: usize = MAX_SOURCE_BYTES + 64 * 1024;

fn io_error(error: std::io::Error) -> ApiError {
    ApiError::internal(format!("Image analysis storage: {error}"))
}

async fn source_text(
    mut field: axum::extract::multipart::Field<'_>,
    limit: usize,
    invalid: &'static str,
) -> Result<String, ApiError> {
    let mut value = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?
    {
        if value.len() + chunk.len() > limit {
            return Err(ApiError::bad_request(invalid));
        }
        value.extend_from_slice(&chunk);
    }
    String::from_utf8(value)
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad_request(invalid))
}

async fn stage_original(
    state: &AppState,
    project_id: &str,
    mut multipart: Multipart,
) -> Result<(tempfile::TempDir, String), ApiError> {
    project_path_for_id(state.clone(), project_id).await?;
    let root = analysis::cache_root(&state.settings.data_dir).map_err(io_error)?;
    tokio::fs::create_dir_all(&root).await.map_err(io_error)?;
    let token = Uuid::new_v4().simple().to_string();
    let directory = analysis::input_directory_name(&token).map_err(io_error)?;
    // No suffix: the random, server-generated token is the entire durable name. An unused or
    // partially received upload is removed even if the client disconnects during the stream.
    let staged = analysis::private_directory(&root, &directory).map_err(io_error)?;
    let original = staged.path().join(analysis::ORIGINAL);
    let required =
        || ApiError::bad_request("Provide exactly one assetId, datasetPath, or original file");
    let field = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?
        .ok_or_else(required)?;
    let source_path = match field.name() {
        Some("file") => {
            stream_multipart_field_to_file(
                field,
                &original,
                MAX_SOURCE_BYTES,
                || "Image analysis original exceeds the supported size".into(),
                || async {},
            )
            .await?;
            None
        }
        Some("assetId") => {
            let asset_id = source_text(field, 256, "Invalid image asset ID").await?;
            let owning_project = project_id.to_owned();
            Some(
                project_call(state.clone(), move |store| {
                    store.analysis_original_path(&owning_project, &asset_id)
                })
                .await?,
            )
        }
        Some("datasetPath") => {
            let invalid = "Invalid Dataset image path";
            let relative = source_text(field, 4096, invalid).await?;
            if !relative.starts_with("training/datasets/")
                && !relative.starts_with("training/uploads/")
            {
                return Err(ApiError::bad_request(invalid));
            }
            let owning_project = project_id.to_owned();
            // Resolve the same project-confined original served to the Dataset preview.
            Some(
                project_call(state.clone(), move |store| {
                    store
                        .project_file(&owning_project, &relative)
                        .map(|file| file.path)
                })
                .await?,
            )
        }
        _ => return Err(required()),
    };
    if let Some(path) = source_path {
        let source = tokio::fs::File::open(path).await.map_err(io_error)?;
        let mut target = tokio::fs::File::create_new(&original)
            .await
            .map_err(io_error)?;
        tokio::io::copy(&mut source.take(MAX_SOURCE_BYTES as u64 + 1), &mut target)
            .await
            .map_err(io_error)?;
        target.flush().await.map_err(io_error)?;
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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct SubmissionQuery {
    request_id: Option<String>,
}

async fn existing_submission(
    state: &AppState,
    id: &str,
    project_id: &str,
    digest: &str,
) -> Result<Option<JobSnapshot>, ApiError> {
    let id = id.to_owned();
    let existing = store_call(state.clone(), move |store, _| match store.get_job(&id) {
        Ok(job) => Ok(Some(job)),
        Err(JobsStoreError::NotFound(_)) => Ok(None),
        Err(e) => Err(e),
    })
    .await?;
    let Some(job) = existing else {
        return Ok(None);
    };
    if job.job_type != JobType::ImageAiAnalysis || job.project_id.as_deref() != Some(project_id) {
        return Err(ApiError::conflict(
            "Image analysis request ID is unavailable",
        ));
    }
    if job.status == JobStatus::Canceled && !job.payload.contains_key(analysis::INPUT_KEY)
        || job
            .payload
            .get(analysis::DIGEST_KEY)
            .and_then(Value::as_str)
            == Some(digest)
    {
        return Ok(Some(job));
    }
    Err(ApiError::conflict(
        "Image analysis request ID was already used for a different original",
    ))
}

pub(super) async fn cancel_submission(
    State(state): State<AppState>,
    Path((project_id, request_id)): Path<(String, String)>,
) -> Result<Json<JobSnapshot>, ApiError> {
    project_path_for_id(state.clone(), &project_id).await?;
    let job = store_call(state.clone(), move |store, _| {
        store.cancel_analysis_submission(&project_id, &request_id)
    })
    .await?;
    let job = public_job_snapshot(job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok(Json(job))
}

pub(super) async fn create_job(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    Query(query): Query<SubmissionQuery>,
    multipart: Multipart,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let id = query
        .request_id
        .as_deref()
        .map(|nonce| analysis::submission_job_id(&project_id, nonce))
        .transpose()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let (staged, token) = stage_original(&state, &project_id, multipart).await?;
    let mut payload = JsonObject::new();
    payload.insert(analysis::INPUT_KEY.into(), json!(token));
    let digest = if let Some(id) = &id {
        let path = staged.path().join(analysis::ORIGINAL);
        let digest =
            tokio::task::spawn_blocking(move || sceneworks_core::hashing::sha256_file(&path))
                .await
                .map_err(|e| ApiError::internal(e.to_string()))?
                .map_err(io_error)?;
        if let Some(job) = existing_submission(&state, id, &project_id, &digest).await? {
            return Ok((StatusCode::CREATED, Json(public_job_snapshot(job))));
        }
        payload.insert(analysis::DIGEST_KEY.into(), json!(&digest));
        Some(digest)
    } else {
        None
    };

    // A disconnected HTTP request cannot cancel an already-started blocking SQLite commit.
    // Let the admission task finish and either keep the input for the job or release it on
    // rejection. Startup cleanup covers process termination during that transaction.
    tokio::spawn(async move {
        let retained = staged.keep();
        let created = create_generation_job_with_binding(
            state.clone(),
            JobType::ImageAiAnalysis,
            Some(project_id.clone()),
            None,
            payload,
            "cpu".to_owned(),
            GenerationJobAdmission {
                job_id: id.clone(),
                ..Default::default()
            },
        )
        .await;
        match created {
            Ok(job) => Ok((StatusCode::CREATED, Json(public_job_snapshot(job)))),
            Err(error) => {
                // A racing cancellation or identical replay can win the explicit-ID transaction.
                // The ordinary store refuses the loser's different staging token. Keep the winner.
                let _ = tokio::fs::remove_dir_all(retained).await;
                if let Some((id, digest)) = id.zip(digest) {
                    if let Some(job) =
                        existing_submission(&state, &id, &project_id, &digest).await?
                    {
                        return Ok((StatusCode::CREATED, Json(public_job_snapshot(job))));
                    }
                }
                Err(error)
            }
        }
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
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
    if !root.try_exists()? {
        return Ok(0);
    }
    let mut retained = std::collections::HashSet::<std::ffi::OsString>::new();
    for (job, input, result_active) in jobs
        .image_analysis_attachments()
        .map_err(std::io::Error::other)?
    {
        retained.insert(analysis::input_directory_name(&input)?.into());
        if result_active {
            retained.insert(analysis::output_directory_name(&job)?.into());
        }
    }
    crate::uploads::sweep_stale_upload_entries(
        data_dir,
        IMAGE_AI_ANALYSIS_CACHE_DIR,
        cutoff,
        should_continue,
        |entry| retained.contains(&entry.file_name()),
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
    async fn dataset_source_stages_exact_bytes_and_refuses_unrelated_paths() {
        let temp = tempfile::tempdir().unwrap();
        let (_, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let project = state
            .project_store
            .create_project("Dataset source")
            .unwrap();
        let other = state.project_store.create_project("Other source").unwrap();
        let saved = "training/datasets/dataset-1/images/03 (1).jpg";
        let uploaded = "training/uploads/draft.png";
        let unrelated = "assets/images/another.png";
        for (relative, bytes) in [
            (saved, b"selected dataset JPEG".as_slice()),
            (uploaded, b"selected draft PNG".as_slice()),
            (unrelated, b"unrelated public image".as_slice()),
        ] {
            let file = PathBuf::from(&project.path).join(relative);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, bytes).unwrap();
        }
        for (relative, expected) in [
            (saved, b"selected dataset JPEG".as_slice()),
            (uploaded, b"selected draft PNG".as_slice()),
        ] {
            let (dir, _) = stage_original(
                &state,
                &project.id,
                multipart(&[("datasetPath", relative.as_bytes())]).await,
            )
            .await
            .unwrap();
            assert_eq!(
                std::fs::read(dir.path().join(analysis::ORIGINAL)).unwrap(),
                expected
            );
        }
        for (project_id, fields) in [
            (&other.id, vec![("datasetPath", saved.as_bytes())]),
            (&project.id, vec![("datasetPath", unrelated.as_bytes())]),
            (
                &project.id,
                vec![(
                    "datasetPath",
                    b"training/uploads/../../assets/images/another.png".as_slice(),
                )],
            ),
            (
                &project.id,
                vec![
                    ("datasetPath", saved.as_bytes()),
                    ("file", b"another source".as_slice()),
                ],
            ),
        ] {
            assert!(stage_original(&state, project_id, multipart(&fields).await)
                .await
                .is_err());
        }
        assert_eq!(
            std::fs::read_dir(analysis::cache_root(&state.settings.data_dir).unwrap())
                .unwrap()
                .count(),
            0
        );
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
                memory_warning: None,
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

    #[tokio::test]
    async fn normalized_library_import_preserves_the_exact_original_and_owns_its_lifetime() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let project = state.project_store.create_project("Rotated AVIF").unwrap();
        let bytes = include_bytes!(
            "../../../crates/sceneworks-image-quality/src/forensics/fixtures/rotated-alpha.avif"
        )
        .as_slice();
        let (status, asset) = crate::tests::support::request_multipart_upload(
            app.clone(),
            &format!("/api/v1/projects/{}/assets", project.id),
            "rotated.avif",
            "image/avif",
            bytes,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{asset}");
        let id = asset["id"].as_str().unwrap();
        assert_eq!(asset["file"]["hasOriginalUpload"], true);
        let stored = state
            .project_store
            .analysis_original_path(&project.id, id)
            .unwrap();
        let preview = state
            .project_store
            .project_file(&project.id, asset["file"]["path"].as_str().unwrap())
            .unwrap();
        assert_ne!(std::fs::read(preview.path).unwrap(), bytes);
        let (via_asset, _) = stage_original(
            &state,
            &project.id,
            multipart(&[("assetId", id.as_bytes())]).await,
        )
        .await
        .unwrap();
        let (direct, _) = stage_original(&state, &project.id, multipart(&[("file", bytes)]).await)
            .await
            .unwrap();
        for folder in [via_asset, direct] {
            assert_eq!(
                std::fs::read(folder.path().join(analysis::ORIGINAL)).unwrap(),
                bytes
            );
        }
        let private = format!(
            "/api/v1/projects/{}/files/assets/uploads/{id}.sceneworks.original",
            project.id
        );
        assert_eq!(
            request_raw(app, "GET", &private, Body::empty(), &[])
                .await
                .0,
            StatusCode::NOT_FOUND
        );
        state.project_store.delete_asset(&project.id, id).unwrap();
        assert!(stored.is_file());
        state
            .project_store
            .purge_asset(&project.id, id, true)
            .unwrap();
        assert!(!stored.exists());
    }

    #[tokio::test]
    async fn canceled_submission_cannot_be_enqueued_by_a_late_or_repeated_post() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let project = state.project_store.create_project("Cancel upload").unwrap();
        let nonce = Uuid::new_v4().to_string();
        let job_id = analysis::submission_job_id(&project.id, &nonce).unwrap();
        let cancel_url = format!(
            "/api/v1/projects/{}/ai-analysis/submissions/{nonce}/cancel",
            project.id
        );
        let submitted = format!(
            "/api/v1/projects/{}/ai-analysis/jobs?requestId={nonce}",
            project.id
        );
        let upload_app = app.clone();
        let upload_url = submitted.clone();
        let (reading, active) = tokio::sync::oneshot::channel();
        let (finish, wait) = tokio::sync::oneshot::channel();
        let upload = tokio::spawn(async move {
            use futures_util::stream;
            let head = b"--boundary\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nbytes";
            let stream = stream::once(async move { Ok::<_, std::io::Error>(head.as_slice()) })
                .chain(stream::once(async move {
                    reading.send(()).unwrap();
                    wait.await.unwrap();
                    Ok(b"\r\n--boundary--\r\n".as_slice())
                }));
            request_raw(
                upload_app,
                "POST",
                &upload_url,
                Body::from_stream(stream),
                &[("content-type", "multipart/form-data; boundary=boundary")],
            )
            .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(10), active)
            .await
            .expect("server must begin reading the multipart body")
            .unwrap();
        let (status, _, received) =
            request_raw(app.clone(), "POST", &cancel_url, Body::empty(), &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<Value>(&received).unwrap()["id"],
            job_id
        );
        finish.send(()).unwrap();
        let (status, _, received) = upload.await.unwrap();
        let body: Value = serde_json::from_slice(&received).unwrap();
        assert_eq!(status, StatusCode::CREATED, "{body}");
        assert_eq!(body["id"], job_id);
        assert_eq!(body["status"], "canceled");
        let (status, body) = crate::tests::support::request_multipart_upload(
            app.clone(),
            &submitted,
            "source.png",
            "image/png",
            b"bytes",
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        assert_eq!(body["id"], job_id);
        assert_eq!(body["status"], "canceled");
        assert!(state
            .jobs_store
            .image_analysis_attachments()
            .unwrap()
            .is_empty());
        assert_eq!(
            std::fs::read_dir(analysis::cache_root(&state.settings.data_dir).unwrap())
                .unwrap()
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn lost_receipt_reuses_identical_bytes_rejects_collisions_and_retains_shared_inputs() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let project = state
            .project_store
            .create_project("Recovered request")
            .unwrap();
        let nonce = Uuid::new_v4().to_string();
        let id = analysis::submission_job_id(&project.id, &nonce).unwrap();
        let token = Uuid::new_v4().simple().to_string();
        let root = analysis::cache_root(&state.settings.data_dir).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        let input = root.join(analysis::input_directory_name(&token).unwrap());
        std::fs::create_dir(&input).unwrap();
        let bytes = b"frame";
        std::fs::write(input.join(analysis::ORIGINAL), bytes).unwrap();
        let mut payload = JsonObject::new();
        payload.insert(analysis::INPUT_KEY.into(), json!(token));
        payload.insert(
            analysis::DIGEST_KEY.into(),
            json!(sceneworks_core::hashing::sha256_bytes(bytes)),
        );
        let source = state
            .jobs_store
            .create_job_with_id(
                id.clone(),
                CreateJob {
                    job_type: JobType::ImageAiAnalysis,
                    project_id: Some(project.id.clone()),
                    project_name: None,
                    payload,
                    requested_gpu: "cpu".into(),
                    source_job_id: None,
                    duplicate_of_job_id: None,
                    attempts: 1,
                    initial_status: None,
                    memory_warning: None,
                },
            )
            .unwrap();
        state
            .jobs_store
            .duplicate_job(
                &id,
                sceneworks_core::jobs_store::DuplicateJob {
                    payload_changes: Default::default(),
                    requested_gpu: None,
                },
            )
            .unwrap();
        let uri = format!(
            "/api/v1/projects/{}/ai-analysis/jobs?requestId={nonce}",
            project.id
        );
        let (status, result) = crate::tests::support::request_multipart_upload(
            app.clone(),
            &uri,
            "renamed.png",
            "image/png",
            bytes,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(result["id"], id);
        assert!(result["payload"].get(analysis::INPUT_KEY).is_none());
        let (status, _) = crate::tests::support::request_multipart_upload(
            app,
            &uri,
            "renamed.png",
            "image/png",
            b"different",
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let orphan = root.join(format!("upload-input-{}", Uuid::new_v4().simple()));
        std::fs::create_dir(&orphan).unwrap();
        let active_result = root.join(analysis::output_directory_name(&source.id).unwrap());
        std::fs::create_dir(&active_result).unwrap();
        assert_eq!(
            sweep(
                &state.settings.data_dir,
                &state.jobs_store,
                SystemTime::now() + Duration::from_secs(1),
                || true
            )
            .unwrap(),
            1
        );
        assert!(input.is_dir() && active_result.is_dir() && !orphan.exists());
    }
}
