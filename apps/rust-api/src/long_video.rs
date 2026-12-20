use super::*;
use sceneworks_core::options::video_windows::{video_windows_authored, video_windows_options};
use sceneworks_core::project_store::{
    new_long_video_run_id, LONG_VIDEO_REVISION_KEY, LONG_VIDEO_RUN_ID_KEY,
};

pub(crate) fn reject_private_options(payload: &JsonObject) -> Result<(), ApiError> {
    if payload.contains_key(LONG_VIDEO_RUN_ID_KEY) || payload.contains_key(LONG_VIDEO_REVISION_KEY)
    {
        return Err(ApiError::bad_request(
            "Long video workspace and revision are assigned by SceneWorks.",
        ));
    }
    Ok(())
}

pub(crate) async fn bind_workspace(
    state: &AppState,
    job_type: &JobType,
    project_id: Option<&str>,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    if !video_windows_authored(payload) {
        if payload.contains_key(LONG_VIDEO_RUN_ID_KEY) {
            return Err(ApiError::bad_request(
                "To leave Continuous video, submit a new ordinary video job.",
            ));
        }
        return Ok(());
    }
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mode = payload
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("text_to_video");
    video_windows_options(payload, model, mode).map_err(ApiError::bad_request)?;
    if job_type != &JobType::VideoGenerate {
        return Err(ApiError::bad_request(
            "Continuous video uses the Video Studio generation route.",
        ));
    }
    let project_id = project_id
        .ok_or_else(|| ApiError::bad_request("Select a project for Continuous video."))?;
    if payload
        .get("projectId")
        .is_some_and(|value| value.as_str() != Some(project_id))
    {
        return Err(ApiError::bad_request(
            "A Continuous video job must stay in its owning project.",
        ));
    }
    payload.insert("projectId".to_owned(), json!(project_id));
    let project_id = project_id.to_owned();
    project_call(state.clone(), move |store| store.get_project(&project_id)).await?;
    if !payload.contains_key(LONG_VIDEO_RUN_ID_KEY) {
        payload.insert(
            LONG_VIDEO_RUN_ID_KEY.to_owned(),
            Value::String(new_long_video_run_id()?),
        );
        payload.insert(LONG_VIDEO_REVISION_KEY.to_owned(), json!(1));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LongVideoHistoryQuery {
    before: Option<String>,
    limit: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LongVideoHistory {
    jobs: Vec<JobSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_before: Option<String>,
}

pub(crate) async fn list_runs(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    Query(query): Query<LongVideoHistoryQuery>,
) -> Result<Json<LongVideoHistory>, ApiError> {
    project_call(state.clone(), {
        let project_id = project_id.clone();
        move |store| store.get_project(&project_id)
    })
    .await?;
    let (jobs, next_before) = store_call(state, move |store, _| {
        store.list_long_video_runs(
            &project_id,
            query.before.as_deref(),
            query.limit.unwrap_or(100),
        )
    })
    .await?;
    Ok(Json(LongVideoHistory {
        jobs: jobs
            .into_iter()
            .map(crate::job_redaction::public_job_snapshot)
            .collect(),
        next_before,
    }))
}

pub(crate) async fn get_preview(
    State(state): State<AppState>,
    Path((project_id, job_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let unavailable = || {
        ApiError::from(ProjectStoreError::NotFound(
            "This long video review preview is unavailable.".to_owned(),
        ))
    };
    let binding = store_call(state.clone(), {
        let project_id = project_id.clone();
        let job_id = job_id.clone();
        move |store, _| {
            let job = match store.get_job(&job_id) {
                Ok(job) => job,
                Err(JobsStoreError::NotFound(_)) => return Ok(None),
                Err(error) => return Err(error),
            };
            let Some(run_id) = job
                .payload
                .get(LONG_VIDEO_RUN_ID_KEY)
                .and_then(Value::as_str)
            else {
                return Ok(None);
            };
            let review = job.result.get("longVideo");
            if job.project_id.as_deref() != Some(project_id.as_str())
                || job.status != JobStatus::Interrupted
                || job.cancel_requested
                || review
                    .and_then(|review| review.get("status"))
                    .and_then(Value::as_str)
                    != Some("paused")
                || review
                    .and_then(|review| review.get("previewWindow"))
                    .and_then(Value::as_u64)
                    .is_none()
            {
                return Ok(None);
            }
            Ok(store
                .long_video_review_attempt(&project_id, &job_id, run_id)?
                .map(|attempt| (run_id.to_owned(), attempt)))
        }
    })
    .await?;
    let (run_id, attempt_id) = binding.ok_or_else(unavailable)?;
    let movie = project_call(state, move |store| {
        store.open_long_video_preview(&project_id, &run_id, &job_id, &attempt_id)
    })
    .await?;
    let mut response = crate::project_files::serve_project_media(
        tokio::fs::File::from_std(movie),
        "video/mp4".to_owned(),
        headers,
    )
    .await?;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-store"),
    );
    Ok(response)
}

async fn reclaim_workspaces(state: &AppState) -> Result<usize, ApiError> {
    let jobs = state.jobs_store.clone();
    let retention_days = state.settings.jobs_retention_days;
    project_call(state.clone(), move |store| {
        let mut removed = 0;
        for project in store.list_projects_read_only()? {
            removed += store.reclaim_long_video_workspaces(&project.id, |run| {
                jobs.keep_long_video_workspace(&project.id, run, retention_days)
                    .unwrap_or(true)
            })?;
        }
        Ok(removed)
    })
    .await
}

pub(crate) fn spawn_workspace_recovery(state: AppState) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticks = tokio::time::interval(Duration::from_secs(60 * 60));
        loop {
            ticks.tick().await;
            if let Err(error) = reclaim_workspaces(&state).await {
                tracing::warn!(
                    event = "long_video_workspace_recovery_failed",
                    detail = %error.detail,
                    "could not reclaim long video workspaces"
                );
            }
        }
    })
}

/// The final asset is indexed and its result committed. A held workspace or transient cleanup
/// failure can be reclaimed on the next sweep.
pub(crate) fn reclaim_completed_workspace(state: &AppState, job: &JobSnapshot) {
    let (Some(project_id), Some(run_id)) = (
        job.project_id.as_deref(),
        job.payload
            .get(LONG_VIDEO_RUN_ID_KEY)
            .and_then(Value::as_str),
    ) else {
        return;
    };
    if job.status != JobStatus::Completed {
        return;
    }
    let state = state.clone();
    let project_id = project_id.to_owned();
    let run_id = run_id.to_owned();
    tokio::spawn(async move {
        if let Err(error) = project_call(state, move |store| {
            store.reclaim_completed_long_video_workspace(&project_id, &run_id)
        })
        .await
        {
            tracing::warn!(
                event = "long_video_workspace_completion_cleanup_failed",
                detail = %error.detail,
                "could not reclaim completed long video workspace"
            );
        }
    });
}
