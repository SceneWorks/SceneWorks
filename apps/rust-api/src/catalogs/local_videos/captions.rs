//! Caption state is keyed by the checked shot identity. Jobs have their own
//! durable state and can only contribute a generated suggestion to that identity.

use super::curation::source_for_shot;
use super::*;
use axum::{
    extract::{Path, State},
    http::StatusCode,
    Json,
};
use sceneworks_core::catalog_local_sources::open_source_file;
use sceneworks_core::catalog_store::{CatalogProcessingLease, CatalogRegistry};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JobType};
use sceneworks_core::dataset_batch_describe::{
    tiered_describer, TIERED_DESCRIBERS, VISION_CAPTIONER_REPO,
};
use sceneworks_core::jobs_store::{JobsStore, JobsStoreError};
use sceneworks_core::request_validation::utility_validation::{
    MAX_VIDEO_MOTION_FRAMES, VIDEO_MOTION_DESCRIBE_PROMPT, VIDEO_MOTION_DESCRIBE_TASK,
    VIDEO_MOTION_FRAME_CACHE_DIR,
};

use crate::catalogs::{catalog_call, validate_catalog_source_roots, CancelOnDrop};
use crate::{create_generation_job, public_job_snapshot, ApiError, ApiJson, AppState};

const MAX_CAPTION_CHARS: usize = 8_000;

pub(crate) fn require_shot_route(task: Option<&str>) -> Result<(), ApiError> {
    if task.is_some_and(|task| task.trim().eq_ignore_ascii_case(VIDEO_MOTION_DESCRIBE_TASK)) {
        return Err(ApiError::typed(
            StatusCode::BAD_REQUEST,
            "Open the shot in Dataset Catalogs to generate or retry its motion description.",
            "catalog_video_caption_required",
            json!({"field":"task"}),
        ));
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ShotCaption {
    pub content_hash: String,
    manual: Option<String>,
    generated: Option<String>,
    job_id: Option<String>,
}

impl ShotCaption {
    pub(super) fn effective(&self) -> (&str, bool) {
        if let Some(manual) = self.manual.as_deref() {
            (manual, true)
        } else {
            (self.generated.as_deref().unwrap_or_default(), false)
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CaptionView {
    #[serde(flatten)]
    caption: ShotCaption,
    job_status: Option<JobStatus>,
    job_error: Option<String>,
}

pub(super) fn shot_hash(record: &CatalogRecord) -> Result<&str, CatalogError> {
    if record.metadata.get("videoShot").is_none() {
        return Err(CatalogError::NotFound("Video shot not found".to_owned()));
    }
    record
        .metadata
        .pointer("/acquisition/contentHash")
        .and_then(Value::as_str)
        .filter(|hash| is_sha256(hash))
        .ok_or(CatalogError::ReviewOutOfDate)
}

fn key(record: &CatalogRecord) -> String {
    format!("video-caption:{}", record.id)
}

pub(super) fn read_caption(
    catalog: &Catalog,
    record: &CatalogRecord,
    jobs: &JobsStore,
) -> Result<CaptionView, CatalogError> {
    let content_hash = shot_hash(record)?;
    let saved = catalog
        .metadata(&key(record))?
        .map(|encoded| serde_json::from_str::<ShotCaption>(&encoded))
        .transpose()?
        .filter(|caption| caption.content_hash == content_hash);
    let mut caption = saved.unwrap_or_else(|| ShotCaption {
        content_hash: content_hash.to_owned(),
        ..Default::default()
    });
    let mut job_status = None;
    let mut job_error = None;
    if let Some(id) = &caption.job_id {
        match jobs.get_job(id) {
            Ok(job) if matches_caption_job(&job, catalog, record, content_hash) => {
                if job.status == JobStatus::Completed {
                    if let Some(text) = job.result.get("refinedPrompt").and_then(Value::as_str) {
                        let text: String = text.trim().chars().take(MAX_CAPTION_CHARS).collect();
                        if !text.is_empty() {
                            caption.generated = Some(text);
                        }
                    }
                }
                let public_job = public_job_snapshot(job);
                job_status = Some(public_job.status);
                job_error = public_job.error;
            }
            Ok(_) | Err(JobsStoreError::NotFound(_)) => caption.job_id = None,
            Err(error) => return Err(io::Error::other(error).into()),
        }
    }
    Ok(CaptionView {
        caption,
        job_status,
        job_error,
    })
}

pub(super) fn effective_caption(
    catalog: &Catalog,
    record: &CatalogRecord,
    jobs: &JobsStore,
) -> Result<(String, bool), CatalogError> {
    let view = read_caption(catalog, record, jobs)?;
    let effective = view.caption.effective();
    Ok((effective.0.to_owned(), effective.1))
}

fn matches_caption_job(
    job: &JobSnapshot,
    catalog: &Catalog,
    record: &CatalogRecord,
    hash: &str,
) -> bool {
    job.job_type == JobType::PromptRefine
        && job.payload.get("task").and_then(Value::as_str) == Some(VIDEO_MOTION_DESCRIBE_TASK)
        && job.payload.get("catalogVideoCaption")
            == Some(&json!({
                "catalogId": catalog.descriptor().id, "recordId": record.id, "contentHash": hash,
            }))
}

pub(crate) async fn persist_completed_motion_caption(
    state: &AppState,
    job: &JobSnapshot,
) -> Result<(), ApiError> {
    if job.job_type != JobType::PromptRefine
        || job.status != JobStatus::Completed
        || job.payload.get("task").and_then(Value::as_str) != Some(VIDEO_MOTION_DESCRIBE_TASK)
    {
        return Ok(());
    }
    let Some(identity) = job.payload.get("catalogVideoCaption") else {
        return Ok(());
    };
    let (Some(catalog_id), Some(record_id)) = (
        identity
            .get("catalogId")
            .and_then(Value::as_str)
            .map(str::to_owned),
        identity
            .get("recordId")
            .and_then(Value::as_str)
            .map(str::to_owned),
    ) else {
        return Ok(());
    };
    let config = state.settings.config_dir.clone();
    let jobs = state.jobs_store.clone();
    let id = job.id.clone();
    catalog_call(move || {
        let mut catalog = match CatalogRegistry::new(config).open_attached(&catalog_id) {
            Ok(catalog) => catalog,
            Err(CatalogError::NotFound(_)) => return Ok(()),
            Err(error) => return Err(error),
        };
        let _lease = CatalogProcessingLease::try_acquire(&catalog)?;
        let record = match catalog.record_by_id(&record_id) {
            Ok(record) if shot_hash(&record).is_ok() => record,
            Ok(_) | Err(CatalogError::NotFound(_)) => return Ok(()),
            Err(error) => return Err(error),
        };
        let mut view = read_caption(&catalog, &record, &jobs)?;
        if view.caption.job_id.as_deref() == Some(&id)
            && view.job_status == Some(JobStatus::Completed)
        {
            view.caption.job_id = None;
            save_caption(&mut catalog, &record, &view.caption)?;
        }
        Ok(())
    })
    .await
}

fn save_caption(
    catalog: &mut Catalog,
    record: &CatalogRecord,
    caption: &ShotCaption,
) -> Result<(), CatalogError> {
    catalog
        .append_records_and_metadata(&[], &[(&key(record), &serde_json::to_string(caption)?)])?;
    Ok(())
}

pub(crate) async fn get_video_caption(
    State(state): State<AppState>,
    Path((catalog_id, record_id)): Path<(String, String)>,
) -> Result<Json<CaptionView>, ApiError> {
    let config = state.settings.config_dir.clone();
    let jobs = state.jobs_store.clone();
    catalog_call(move || {
        let mut catalog = CatalogRegistry::new(config).open_attached(&catalog_id)?;
        let record = catalog.record_by_id(&record_id)?;
        let view = read_caption(&catalog, &record, &jobs)?;
        // Checkpoint a finished suggestion in catalog storage before the shared job
        // history ages out. A busy catalog can still display the durable job result.
        if view.job_status == Some(JobStatus::Completed) {
            if let Ok(_lease) = CatalogProcessingLease::try_acquire(&catalog) {
                let record = catalog.record_by_id(&record_id)?;
                let mut current = read_caption(&catalog, &record, &jobs)?;
                if current.job_status == Some(JobStatus::Completed) {
                    current.caption.job_id = None;
                    save_caption(&mut catalog, &record, &current.caption)?;
                    return Ok(Json(current));
                }
            }
        }
        Ok(Json(view))
    })
    .await
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct UpdateCaption {
    expected_content_hash: String,
    text: Option<String>,
}

pub(crate) async fn update_video_caption(
    State(state): State<AppState>,
    Path((catalog_id, record_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<UpdateCaption>,
) -> Result<Json<CaptionView>, ApiError> {
    if payload
        .text
        .as_deref()
        .is_some_and(|text| text.chars().count() > MAX_CAPTION_CHARS || text.contains('\0'))
    {
        return Err(ApiError::bad_request(
            "Enter at most 8,000 characters for a clip caption.",
        ));
    }
    let config = state.settings.config_dir.clone();
    let jobs = state.jobs_store.clone();
    catalog_call(move || {
        let mut catalog = CatalogRegistry::new(config).open_attached(&catalog_id)?;
        let _lease = CatalogProcessingLease::try_acquire(&catalog)?;
        let record = catalog.record_by_id(&record_id)?;
        if shot_hash(&record)? != payload.expected_content_hash {
            return Err(CatalogError::ReviewOutOfDate);
        }
        let mut view = read_caption(&catalog, &record, &jobs)?;
        view.caption.manual = payload.text.map(|text| text.trim().to_owned());
        save_caption(&mut catalog, &record, &view.caption)?;
        Ok(Json(view))
    })
    .await
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct QueueCaption {
    expected_content_hash: String,
    model: Option<String>,
    variant: Option<String>,
}

pub(crate) async fn queue_motion_caption(
    State(state): State<AppState>,
    Path((catalog_id, record_id)): Path<(String, String)>,
    ApiJson(request): ApiJson<QueueCaption>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let (model, variant) = installed_describer(&state, &request).await?;
    let config = state.settings.config_dir.clone();
    let data = state.settings.data_dir.clone();
    let jobs = state.jobs_store.clone();
    let token = CancellationToken::new();
    let _cancel = CancelOnDrop(token.clone());
    let expected_hash = request.expected_content_hash;
    let snapshot = catalog_call({
        let (catalog_id, record_id, token) = (catalog_id.clone(), record_id.clone(), token.clone());
        move || {
            let registry = CatalogRegistry::new(&config);
            let catalog = registry.open_attached(&catalog_id)?;
            let lease = CatalogProcessingLease::try_acquire(&catalog)?;
            let record = catalog.record_by_id(&record_id)?;
            let (root, source, shot) = source_for_shot(&catalog, &record)?;
            if shot_hash(&record)? != expected_hash {
                return Err(CatalogError::ReviewOutOfDate);
            }
            let frame_indices = sample_indices(shot);
            if frame_indices.len() < 2 {
                return Err(CatalogError::InvalidCatalog(
                    "A motion description needs at least two source frames.".to_owned(),
                ));
            }
            let timelines = CatalogDirectory::open(catalog.root())?
                .directory(FsPath::new(THUMBNAIL_DIRECTORY), false)?;
            let timeline = read_timeline(&timelines, &source.content_hash)?;
            let sample_times = frame_indices
                .iter()
                .map(|&index| {
                    timeline
                        .get(index)
                        .copied()
                        .ok_or(CatalogError::ReviewOutOfDate)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let view = read_caption(&catalog, &record, &jobs)?;
            if let Some(id) = view.caption.job_id.as_deref() {
                if view.job_status.as_ref().is_some_and(|status| {
                    !JobStatus::terminal_statuses().contains(&status.as_str())
                }) {
                    if let Ok(job) = jobs.get_job(id) {
                        return Ok(Err(Box::new(job)));
                    }
                }
            }
            let relative_cache = FsPath::new("cache").join(VIDEO_MOTION_FRAME_CACHE_DIR);
            let cache = data.join(&relative_cache);
            validate_catalog_source_roots(&registry, &cache, Some(&root))?;
            let scratch = video_scratch(&config, &root)?;
            let file = open_source_file(&root, &source.relative_path)?;
            let staged = stage_video(file, &source.relative_path, scratch.path(), || {
                check_cancelled(&token)
            })?;
            if staged.source.content_hash != source.content_hash {
                return Err(CatalogError::ReviewOutOfDate);
            }
            let data = canonical_source_directory(&data)?;
            let _cache = CatalogDirectory::open(&data)?.directory(&relative_cache, true)?;
            let cache = tempfile::Builder::new()
                .prefix("shot-")
                .tempdir_in(data.join(relative_cache))?;
            Ok(Ok((
                lease,
                staged,
                scratch,
                cache,
                source,
                frame_indices,
                sample_times,
                view.caption,
            )))
        }
    })
    .await?;
    let (lease, staged, _scratch, cache, source, frame_indices, sample_times, mut caption) =
        match snapshot {
            Ok(snapshot) => snapshot,
            Err(job) => return Ok((StatusCode::OK, Json(public_job_snapshot(*job)))),
        };
    let format = video_format(FsPath::new(&source.relative_path))
        .ok_or_else(|| ApiError::bad_request("Unsupported source video"))?;
    super::clip_media::sample_frames(
        staged.file.path(),
        format,
        &frame_indices,
        cache.path(),
        &token,
    )
    .await
    .map_err(|error| ApiError::bad_request(error.to_string()))?;
    let paths = (0..frame_indices.len())
        .map(|index| {
            let path = cache.path().join(format!("{index:02}.jpg"));
            path.into_os_string()
                .into_string()
                .map_err(|_| ApiError::internal("Motion caption path is not UTF-8"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    check_cancelled(&token).map_err(|_| ApiError::conflict("Motion caption was canceled"))?;
    // Finish queue admission and the job link together even if the HTTP client
    // disconnects as admission returns. Failed admission drops the staged samples.
    let job = tokio::spawn(async move {
        let config = state.settings.config_dir.clone();
        let mut payload = json!({
            "task": VIDEO_MOTION_DESCRIBE_TASK, "prompt": VIDEO_MOTION_DESCRIBE_PROMPT,
            "model": model, "imagePaths": paths,
            "sampleFrameIndices": frame_indices, "sampleTimestampsUs": sample_times,
            "catalogVideoCaption": { "catalogId": &catalog_id, "recordId": &record_id, "contentHash": &caption.content_hash }
        });
        if let Some(variant) = variant {
            payload["variant"] = json!(variant);
        }
        let job = create_generation_job(
            state, JobType::PromptRefine, None, None,
            payload.as_object().unwrap().clone(), "auto".to_owned(),
        ).await?;
        let _kept_cache = cache.keep();
        caption.job_id = Some(job.id.clone());
        catalog_call(move || {
            let _lease = lease;
            let mut catalog = CatalogRegistry::new(config).open_attached(&catalog_id)?;
            let record = catalog.record_by_id(&record_id)?;
            if shot_hash(&record)? != caption.content_hash {
                return Err(CatalogError::ReviewOutOfDate);
            }
            save_caption(&mut catalog, &record, &caption)
        }).await?;
        Ok::<_, ApiError>(job)
    }).await.map_err(|error| ApiError::internal(error.to_string()))??;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

fn sample_indices(shot: VideoShot) -> Vec<usize> {
    let count = (shot.end_frame - shot.start_frame).min(MAX_VIDEO_MOTION_FRAMES);
    if count < 2 {
        return Vec::new();
    }
    (0..count)
        .map(|index| {
            shot.start_frame + index * (shot.end_frame - 1 - shot.start_frame) / (count - 1)
        })
        .collect()
}

async fn installed_describer(
    state: &AppState,
    request: &QueueCaption,
) -> Result<(&'static str, Option<&'static str>), ApiError> {
    if request.variant.is_none()
        && request
            .model
            .as_deref()
            .is_none_or(|repo| repo == VISION_CAPTIONER_REPO)
    {
        if let Some(entry) =
            crate::models::find_model_by_id(state, "vision_caption_qwen3vl_8b").await?
        {
            if entry.get("installState").and_then(Value::as_str) == Some("installed") {
                return Ok((VISION_CAPTIONER_REPO, None));
            }
        }
        if request.model.is_some() {
            return Err(ApiError::bad_request(
                "Install Vision Captioner in Models to generate motion captions.",
            ));
        }
    }
    let candidates = match request.model.as_deref() {
        Some(model) => {
            std::slice::from_ref(tiered_describer(Some(model)).ok_or_else(|| {
                ApiError::bad_request("Choose a supported native vision describer.")
            })?)
        }
        None => TIERED_DESCRIBERS,
    };
    for describer in candidates {
        let entry = crate::models::resolve_model_manifest_entry(state, describer.model_id).await?;
        for &tier in describer.tiers {
            if request
                .variant
                .as_deref()
                .is_some_and(|variant| variant != tier)
            {
                continue;
            }
            let result = crate::models::ensure_pinned_variant_installed(
                &entry,
                tier,
                &state.settings.data_dir,
                std::env::consts::OS,
            );
            if result.is_ok() {
                return Ok((describer.repo, Some(tier)));
            }
        }
    }
    Err(ApiError::bad_request(
        "Install Vision Captioner or a native Qwen vision describer in Models to generate motion captions.",
    ))
}
