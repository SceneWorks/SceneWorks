//! Checked video dataset publication. Preview and build use the same frozen
//! catalog/caption/source contract. Only the confirmed clips are encoded.

use super::captions::{effective_caption, shot_hash};
use super::clip_media::{self, Geometry};
use super::curation::source_for_shot;
use super::*;
use axum::{
    body::Body,
    extract::{Path, State},
    http::{header, Response, StatusCode},
    Json,
};
use sceneworks_core::catalog_local_sources::open_source_file;
use sceneworks_core::catalog_store::{CatalogProcessingLease, CatalogRegistry};
use sceneworks_core::project_store::ProjectStoreError;
use sceneworks_core::training::{CaptionSource, TrainingDatasetStatus, TrainingModality};
use sceneworks_core::training_store::{
    validate_protected_dataset_destination, CaptionInput, ExternalTrainingDatasetItemInput,
    TrainingDatasetCreateInput, TrainingDatasetItemInput,
};
use std::collections::BTreeMap;
use tokio_util::io::ReaderStream;

use crate::catalogs::{
    catalog_call, materialization_response_from_dataset, CancelOnDrop, MaterializationSkip,
    MaterializeCatalogResponse, MAX_MATERIALIZED_ITEMS,
};
use crate::{project_call, ApiError, ApiJson, AppState};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Target {
    Ltx25,
    PortableMp4,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct VideoProfile {
    target: Target,
    geometry: Geometry,
    #[serde(default)]
    trim_end: bool,
    per_source_cap: Option<usize>,
}

impl VideoProfile {
    fn validate(self) -> Result<(), ApiError> {
        let Geometry {
            width,
            height,
            frames,
            fps,
        } = self.geometry;
        if !(1..=60).contains(&fps)
            || !(2..=1025).contains(&frames)
            || ![width, height]
                .into_iter()
                .all(|dim| (2..=2048).contains(&dim) && dim.is_multiple_of(2))
            || self
                .per_source_cap
                .is_some_and(|cap| !(1..=MAX_MATERIALIZED_ITEMS as usize).contains(&cap))
        {
            return Err(ApiError::bad_request(
                "Choose even dimensions up to 2048, 2–1025 frames, 1–60 FPS, and a positive per-source cap if used.",
            ));
        }
        if self.requires_audio()
            && (frames < 9
                || frames % 8 != 1
                || ![width, height]
                    .into_iter()
                    .all(|dim| dim >= 512 && dim.is_multiple_of(32)))
        {
            return Err(ApiError::bad_request(
                "LTX-2.5 needs 9, 17, 25, … frames and dimensions from 512 to 2048 in multiples of 32.",
            ));
        }
        Ok(())
    }

    fn requires_audio(self) -> bool {
        matches!(self.target, Target::Ltx25)
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct VideoPreview {
    fingerprint: String,
    profile: VideoProfile,
    rows: Vec<PreviewRow>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewRow {
    record_id: String,
    relative_path: String,
    shot_hash: Option<String>,
    source_hash: Option<String>,
    shot: Option<VideoShot>,
    output_range: Option<VideoShot>,
    has_audio: Option<bool>,
    caption: String,
    manual_caption: bool,
    omission: Option<&'static str>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct VideoBuild {
    project_id: String,
    name: String,
    profile: VideoProfile,
    fingerprint: String,
    acknowledge_omissions: bool,
    acknowledge_uncaptioned: bool,
    idempotency_key: String,
}

struct CheckedPreview {
    preview: VideoPreview,
    lease: CatalogProcessingLease,
    scratch: tempfile::TempDir,
    root: PathBuf,
    generation: u64,
}

struct SourceCandidate {
    source: VideoSource,
    timeline: Vec<u64>,
    rows: Vec<usize>,
}

pub(crate) async fn preview_video_dataset(
    State(state): State<AppState>,
    Path(catalog_id): Path<String>,
    ApiJson(profile): ApiJson<VideoProfile>,
) -> Result<Json<VideoPreview>, ApiError> {
    profile.validate()?;
    let token = CancellationToken::new();
    let _cancel = CancelOnDrop(token.clone());
    Ok(Json(
        check_preview(&state, &catalog_id, profile, &token)
            .await?
            .preview,
    ))
}

async fn check_preview(
    state: &AppState,
    catalog_id: &str,
    profile: VideoProfile,
    token: &CancellationToken,
) -> Result<CheckedPreview, ApiError> {
    let jobs = state.jobs_store.clone();
    let config = state.settings.config_dir.clone();
    let catalog_key = catalog_id.to_owned();
    let (root, lease, scratch, generation, mut rows, sources) = catalog_call(move || {
        let catalog = CatalogRegistry::new(&config).open_attached(&catalog_key)?;
        let lease = CatalogProcessingLease::try_acquire(&catalog)?;
        let generation = catalog.content_generation()?;
        let root = video_source_root(&catalog)?;
        let scratch = video_scratch(&config, &root)?;
        let directory = CatalogDirectory::open(catalog.root())?
            .directory(FsPath::new(THUMBNAIL_DIRECTORY), false);
        let mut rows = Vec::new();
        let mut sources = BTreeMap::<String, SourceCandidate>::new();
        for record in catalog.kept_records_for_materialization(MAX_MATERIALIZED_ITEMS as usize)? {
            let mut row = PreviewRow {
                relative_path: record
                    .metadata
                    .pointer("/localSource/relativePath")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                record_id: record.id.clone(),
                shot_hash: None,
                source_hash: None,
                shot: None,
                output_range: None,
                has_audio: None,
                caption: String::new(),
                manual_caption: false,
                omission: Some("unavailable"),
            };
            if let Ok((_, source, shot)) = source_for_shot(&catalog, &record) {
                row.shot = Some(shot);
                row.shot_hash = Some(shot_hash(&record)?.to_owned());
                row.source_hash = Some(source.content_hash.clone());
                (row.caption, row.manual_caption) = effective_caption(&catalog, &record, &jobs)?;
                let candidate = sources
                    .entry(source.relative_path.clone())
                    .or_insert_with(|| {
                        let timeline = directory
                            .as_ref()
                            .ok()
                            .and_then(|directory| {
                                read_timeline(directory, &source.content_hash).ok()
                            })
                            .unwrap_or_default();
                        SourceCandidate {
                            source: source.clone(),
                            timeline,
                            rows: Vec::new(),
                        }
                    });
                if candidate.source.content_hash == source.content_hash
                    && !candidate.timeline.is_empty()
                {
                    candidate.rows.push(rows.len());
                    match output_range(shot, &candidate.timeline, profile) {
                        Ok(range) => row.output_range = Some(range),
                        Err(reason) => row.omission = Some(reason),
                    }
                }
            }
            rows.push(row);
        }
        Ok((root, lease, scratch, generation, rows, sources))
    })
    .await?;

    for (relative, mut candidate) in sources {
        if candidate.rows.is_empty() {
            continue;
        }
        let Some(format) = video_format(FsPath::new(&relative)) else {
            continue;
        };
        candidate
            .rows
            .sort_by_key(|&index| rows[index].shot.map(|shot| shot.start_frame));
        let staged = stage_checked(
            &root,
            &relative,
            &candidate.source.content_hash,
            scratch.path(),
            token,
        )
        .await;
        let staged = match staged {
            Ok(staged) => staged,
            Err(error) if token.is_cancelled() => return Err(error),
            Err(_) => {
                for index in candidate.rows {
                    rows[index].omission = Some("unavailable");
                }
                continue;
            }
        };
        let mut accepted = 0;
        for index in candidate.rows {
            let row = &mut rows[index];
            let Some(range) = row.output_range else {
                continue;
            };
            if profile.per_source_cap.is_some_and(|cap| accepted >= cap) {
                row.omission = Some("source_cap");
                continue;
            }
            match clip_media::audio_present(staged.file.path(), format, range, token).await {
                Ok(has_audio) => {
                    row.has_audio = Some(has_audio);
                    if profile.requires_audio() && !has_audio {
                        row.omission = Some("missing_audio");
                    } else {
                        row.omission = None;
                        accepted += 1;
                    }
                }
                Err(error) if token.is_cancelled() => {
                    return Err(ApiError::conflict(error.to_string()))
                }
                Err(_) => row.omission = Some("unreadable_audio"),
            }
        }
    }
    rows.sort_by(|a, b| {
        (
            &a.relative_path,
            a.shot.map(|shot| shot.start_frame),
            &a.record_id,
        )
            .cmp(&(
                &b.relative_path,
                b.shot.map(|shot| shot.start_frame),
                &b.record_id,
            ))
    });
    let fingerprint = digest(&json!({
        "version": 1, "catalogId": catalog_id, "generation": generation,
        "profile": &profile, "rows": &rows,
    }))?;
    Ok(CheckedPreview {
        preview: VideoPreview {
            fingerprint,
            profile,
            rows,
        },
        lease,
        scratch,
        root,
        generation,
    })
}

fn output_range(
    shot: VideoShot,
    timeline: &[u64],
    profile: VideoProfile,
) -> Result<VideoShot, &'static str> {
    if timeline.get(shot.start_frame) != Some(&shot.start_us)
        || timeline.get(shot.end_frame) != Some(&shot.end_us)
        || shot.end_frame <= shot.start_frame
        || shot.end_us <= shot.start_us
    {
        return Err("unavailable");
    }
    let duration = shot.end_us - shot.start_us;
    let target = profile.geometry.duration_us();
    if duration.saturating_add(1) < target {
        return Err("too_short");
    }
    let (end_us, end_frame) = if duration <= target.saturating_add(1) {
        (shot.end_us, shot.end_frame)
    } else if profile.trim_end {
        let end_us = shot.start_us + target;
        let end_frame = timeline.partition_point(|&pts| pts < end_us);
        (end_us, end_frame)
    } else {
        return Err("end_trim_required");
    };
    Ok(VideoShot {
        end_us,
        end_frame,
        duration_us: end_us - shot.start_us,
        frame_count: end_frame - shot.start_frame,
        ..shot
    })
}

fn digest<T: Serialize>(value: &T) -> Result<String, ApiError> {
    serde_json::to_vec(value)
        .map(|bytes| sha256_bytes(&bytes))
        .map_err(|error| ApiError::internal(error.to_string()))
}

fn video_source_root(catalog: &Catalog) -> Result<PathBuf, CatalogError> {
    let source = catalog
        .contract_state()?
        .source_config
        .filter(|source| source.kind == LOCAL_VIDEO_SOURCE_KIND)
        .ok_or_else(|| CatalogError::InvalidCatalog("Choose a local video catalog".to_owned()))?;
    let [root] = source.paths.as_slice() else {
        return Err(CatalogError::InvalidCatalog(
            "Invalid local video source".to_owned(),
        ));
    };
    require_disjoint_catalog_paths(catalog.root(), root)?;
    Ok(root.clone())
}

async fn stage_checked(
    root: &FsPath,
    relative: &str,
    expected: &str,
    scratch: &FsPath,
    token: &CancellationToken,
) -> Result<StagedVideo, ApiError> {
    let (root, relative, expected, scratch, token) = (
        root.to_owned(),
        relative.to_owned(),
        expected.to_owned(),
        scratch.to_owned(),
        token.clone(),
    );
    catalog_call(move || {
        let file = open_source_file(&root, &relative)?;
        let staged = stage_video(file, &relative, &scratch, || check_cancelled(&token))?;
        if staged.source.content_hash != expected {
            return Err(CatalogError::ReviewOutOfDate);
        }
        Ok(staged)
    })
    .await
}

pub(crate) async fn build_video_dataset(
    State(state): State<AppState>,
    Path(catalog_id): Path<String>,
    ApiJson(mut request): ApiJson<VideoBuild>,
) -> Result<(StatusCode, Json<MaterializeCatalogResponse>), ApiError> {
    request.profile.validate()?;
    request.name = request.name.trim().to_owned();
    if request.name.is_empty()
        || request.name.chars().count() > 120
        || request.project_id.trim().is_empty()
        || !is_sha256(&request.fingerprint)
        || request.idempotency_key.trim().is_empty()
        || request.idempotency_key.len() > 128
    {
        return Err(ApiError::bad_request(
            "A workspace, dataset name, current preview and retry key are required.",
        ));
    }
    let request_hash = digest(
        &json!({"mode": "kept-local-videos", "catalogId": &catalog_id, "request": &request}),
    )?;
    let config = state.settings.config_dir.clone();
    let attached_root = catalog_call({
        let id = catalog_id.clone();
        let config = config.clone();
        move || match CatalogRegistry::new(config).get(&id) {
            Ok(attached) => Ok(Catalog::probe_source_config(FsPath::new(&attached.path))?
                .filter(|source| source.kind == LOCAL_VIDEO_SOURCE_KIND)
                .and_then(|source| source.paths.into_iter().next())),
            Err(CatalogError::NotFound(_)) => Ok(None),
            Err(error) => Err(error),
        }
    })
    .await?;
    let (workspace, existing) = project_call(state.clone(), {
        let id = request.project_id.clone();
        let key = request.idempotency_key.clone();
        move |store| {
            let workspace = PathBuf::from(store.get_project(&id)?.path);
            if let Some(root) = attached_root {
                validate_protected_dataset_destination(&workspace, &root)?;
            }
            let existing = store.get_catalog_materialization(&id, &key)?;
            Ok((workspace, existing))
        }
    })
    .await?;
    if let Some(existing) = existing {
        return Ok((
            StatusCode::OK,
            Json(materialization_response_from_dataset(
                existing,
                true,
                &request_hash,
            )?),
        ));
    }

    let token = CancellationToken::new();
    let _cancel = CancelOnDrop(token.clone());
    let checked = check_preview(&state, &catalog_id, request.profile, &token).await?;
    validate_protected_dataset_destination(&workspace, &checked.root)?;
    if checked.preview.fingerprint != request.fingerprint {
        // A concurrent retry may have published while this request was waiting.
        let previous = project_call(state.clone(), {
            let id = request.project_id.clone();
            let key = request.idempotency_key.clone();
            move |store| store.get_catalog_materialization(&id, &key)
        })
        .await?;
        if let Some(existing) = previous {
            return Ok((
                StatusCode::OK,
                Json(materialization_response_from_dataset(
                    existing,
                    true,
                    &request_hash,
                )?),
            ));
        }
        return Err(ApiError::conflict(
            "The kept clips or their captions changed. Refresh the preview before building.",
        ));
    }
    let mut selected = Vec::new();
    let mut skipped = Vec::new();
    for row in &checked.preview.rows {
        if let Some(reason) = row.omission {
            skipped.push(MaterializationSkip {
                record_id: row.record_id.clone(),
                reason: reason.to_owned(),
            });
        } else {
            selected.push(row);
        }
    }
    if selected.is_empty() {
        return Err(ApiError::bad_request("There are no eligible kept clips."));
    }
    if !skipped.is_empty() && !request.acknowledge_omissions {
        return Err(ApiError::bad_request(
            "Confirm the omitted clips before building.",
        ));
    }
    if selected.iter().any(|row| row.caption.is_empty()) && !request.acknowledge_uncaptioned {
        return Err(ApiError::bad_request(
            "Confirm the clips without captions before building.",
        ));
    }

    let mut current = None;
    let mut items = Vec::new();
    for row in &selected {
        let source_hash = row
            .source_hash
            .as_deref()
            .ok_or_else(|| ApiError::internal("Clip source hash missing"))?;
        if current
            .as_ref()
            .is_none_or(|(relative, _, _): &(&str, _, _)| *relative != row.relative_path)
        {
            drop(current.take());
            let format = video_format(FsPath::new(&row.relative_path))
                .ok_or_else(|| ApiError::internal("Clip demuxer missing"))?;
            let input = stage_checked(
                &checked.root,
                &row.relative_path,
                source_hash,
                checked.scratch.path(),
                &token,
            )
            .await?;
            current = Some((row.relative_path.as_str(), input, format));
        }
        let (_, staged, format) = current
            .as_ref()
            .ok_or_else(|| ApiError::internal("Clip staging missing"))?;
        if staged.source.content_hash != source_hash {
            return Err(ApiError::conflict("The source changed after the preview."));
        }
        let output = checked
            .scratch
            .path()
            .join(format!("{}.mp4", row.record_id));
        let range = row
            .output_range
            .ok_or_else(|| ApiError::internal("Clip range missing"))?;
        clip_media::encode(
            staged.file.path(),
            *format,
            range,
            request.profile.geometry,
            row.has_audio == Some(true),
            &output,
            &token,
        )
        .await
        .map_err(|error| {
            ApiError::conflict(format!("Could not build clip {}: {error}", row.record_id))
        })?;
        let hash = catalog_call({
            let output = output.clone();
            move || Ok(sceneworks_core::media_convert::file_content_hash(&output)?)
        })
        .await?;
        let extra = BTreeMap::from([(
            "videoSource".to_owned(),
            json!({
                "catalogId": &catalog_id, "recordId": &row.record_id,
                "relativePath": &row.relative_path, "contentHash": source_hash,
                "shot": row.shot, "selectedRange": range, "profile": request.profile,
                "hasAudio": row.has_audio == Some(true),
            }),
        )]);
        let item = TrainingDatasetItemInput {
            id: Some(row.record_id.clone()),
            asset_id: None,
            path: None,
            display_name: Some(format!(
                "{} · {:.3}s",
                row.relative_path,
                range.start_us as f64 / 1e6
            )),
            caption: Some(CaptionInput {
                text: row.caption.clone(),
                source: Some(if row.manual_caption {
                    CaptionSource::Manual
                } else {
                    CaptionSource::Auto
                }),
                ..Default::default()
            }),
            width: None,
            height: None,
            control_image_path: None,
            references: Vec::new(),
            extra: BTreeMap::new(),
        };
        items.push(ExternalTrainingDatasetItemInput {
            item,
            source_path: output,
            expected_content_hash: hash,
            expected_width: request.profile.geometry.width,
            expected_height: request.profile.geometry.height,
            extra,
        });
    }
    let extra = BTreeMap::from([(
        "catalogMaterialization".to_owned(),
        json!({
            "contractVersion": 1, "mode": "kept-local-videos", "catalog": { "id": &catalog_id },
            "requestFingerprint": &request_hash, "materializationFingerprint": checked.preview.fingerprint,
            "idempotencyKey": &request.idempotency_key, "requestedCount": checked.preview.rows.len(),
            "materializedCount": items.len(), "selectedRecordIds": selected.iter().map(|row| &row.record_id).collect::<Vec<_>>(),
            "skipped": skipped, "videoProfile": request.profile,
        }),
    )]);
    let create = TrainingDatasetCreateInput {
        name: request.name,
        modality: Some(TrainingModality::Video),
        status: Some(TrainingDatasetStatus::Draft),
        character_id: None,
        items: items.iter().map(|item| item.item.clone()).collect(),
    };
    let (dataset, reused) = project_call(state, move |store| {
        let (_lease, _scratch) = (checked.lease, checked.scratch);
        let catalog = CatalogRegistry::new(config)
            .open_attached(&catalog_id)
            .map_err(|error| ProjectStoreError::Conflict(error.to_string()))?;
        if catalog.content_generation().ok() != Some(checked.generation) {
            return Err(ProjectStoreError::Conflict(
                "The catalog changed while encoding. Refresh the preview.".to_owned(),
            ));
        }
        check_cancelled(&token)?;
        store.create_training_dataset_from_protected_source(
            &request.project_id,
            create,
            items,
            extra,
            &request.idempotency_key,
            &checked.root,
        )
    })
    .await?;
    let code = if reused {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    Ok((
        code,
        Json(materialization_response_from_dataset(
            dataset,
            reused,
            &request_hash,
        )?),
    ))
}

pub(crate) async fn export_video_dataset(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
) -> Result<Response<Body>, ApiError> {
    let token = CancellationToken::new();
    let _cancel = CancelOnDrop(token.clone());
    let config = state.settings.config_dir.clone();
    let scratch = catalog_call(move || {
        let config = canonical_source_directory(&config)?;
        let registry = CatalogRegistry::new(&config);
        crate::catalogs::validate_catalog_source_roots(&registry, &config, None)?;
        Ok(config)
    })
    .await?;
    let (archive, size, filename) = project_call(state, move |store| {
        let (dataset, root, _) = store.training_dataset_for_plan(&project_id, &dataset_id)?;
        if dataset.modality != TrainingModality::Video {
            return Err(ProjectStoreError::BadRequest(
                "Choose a video training dataset.".to_owned(),
            ));
        }
        // Accept aliases above the known workspace root (for example /var on
        // macOS), then descend through the dataset without following links.
        let workspace = PathBuf::from(store.get_project(&project_id)?.path);
        let dataset_path = root.strip_prefix(&workspace).map_err(io::Error::other)?;
        let clips = CatalogDirectory::open(&workspace.canonicalize()?)?
            .directory(&dataset_path.join("videos"), false)?;

        // Keep export staging inside checked app storage, independent of the
        // process temporary directory and every attached catalog source.
        let mut archive = tempfile::tempfile_in(&scratch)?;
        let mut zip = zip::ZipWriter::new(&mut archive);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for item in &dataset.items {
            check_cancelled(&token)?;
            let path = FsPath::new(&item.path);
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .filter(|name| {
                    path == FsPath::new("videos").join(name)
                        && path.extension().is_some_and(|extension| extension == "mp4")
                })
                .ok_or_else(|| {
                    ProjectStoreError::BadRequest(
                        "The video dataset contains an invalid clip name.".to_owned(),
                    )
                })?;
            let mut file = clips.open_file(name)?;
            let size = file.metadata()?.len();
            zip.start_file(name, options.large_file(size >= u64::from(u32::MAX)))
                .map_err(io::Error::other)?;
            let (hash, _) = sha256_reader_with(&mut file, |_, event| match event {
                ReadEvent::Before => check_cancelled(&token),
                ReadEvent::After(bytes) => zip.write_all(bytes),
            })?;
            if item.content_hash.as_deref() != Some(hash.as_str()) {
                return Err(ProjectStoreError::Conflict(
                    "A stored clip changed before export.".to_owned(),
                ));
            }
            zip.start_file(format!("{}.txt", name.trim_end_matches(".mp4")), options)
                .map_err(io::Error::other)?;
            let caption = item.caption.effective_text();
            if !caption.is_empty() {
                writeln!(zip, "{caption}")?;
            }
        }
        zip.finish().map_err(io::Error::other)?;
        let size = archive.metadata()?.len();
        use std::io::Seek;
        archive.rewind()?;
        Ok((archive, size, format!("{}.zip", dataset.id)))
    })
    .await?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/zip")
        .header(header::CONTENT_LENGTH, size)
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{filename}\""),
        )
        .header(header::CACHE_CONTROL, "private, no-store")
        .body(Body::from_stream(ReaderStream::new(
            tokio::fs::File::from_std(archive),
        )))
        .map_err(|error| ApiError::internal(error.to_string()))
}
