//! Playback and metadata editing against a catalogued source fingerprint.

use super::*;

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, Response, StatusCode};
use axum::Json;
use sceneworks_core::catalog_local_sources::open_source_file;
use sceneworks_core::catalog_store::{CatalogProcessingLease, CatalogRegistry};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio_util::io::ReaderStream;

use crate::catalogs::{catalog_call, CancelOnDrop};
use crate::file_serving::parse_single_byte_range;
use crate::{ApiError, ApiJson, AppState};

pub(super) fn source_for_shot(
    catalog: &Catalog,
    record: &CatalogRecord,
) -> Result<(PathBuf, VideoSource, VideoShot), CatalogError> {
    let config = catalog
        .contract_state()?
        .source_config
        .filter(|source| source.kind == LOCAL_VIDEO_SOURCE_KIND)
        .ok_or_else(|| CatalogError::NotFound("Local video catalog not found".to_owned()))?;
    let [root] = config.paths.as_slice() else {
        return Err(CatalogError::InvalidCatalog(
            "Invalid local video catalog source".to_owned(),
        ));
    };
    require_disjoint_catalog_paths(catalog.root(), root)?;
    if record
        .metadata
        .pointer("/acquisition/availability")
        .and_then(Value::as_str)
        != Some("available")
    {
        return Err(CatalogError::NotFound(
            "Source video is unavailable; rescan the folder".to_owned(),
        ));
    }
    let source: VideoSource = serde_json::from_value(record.metadata["localSource"].clone())
        .map_err(|_| CatalogError::NotFound("Video source not found".to_owned()))?;
    if source.inventory_id.is_none() {
        return Err(CatalogError::ReviewOutOfDate);
    }
    let shot: VideoShot = serde_json::from_value(record.metadata["videoShot"].clone())
        .map_err(|_| CatalogError::NotFound("Video shot not found".to_owned()))?;
    Ok((root.clone(), source, shot))
}

pub(crate) async fn catalog_record_video(
    State(state): State<AppState>,
    Path((catalog_id, record_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<Response<Body>, ApiError> {
    let config = state.settings.config_dir.clone();
    let (file, total, mime) = catalog_call(move || {
        let catalog = CatalogRegistry::new(config).open_attached(&catalog_id)?;
        let record = catalog.record_by_id(&record_id)?;
        let (root, source, _) = source_for_shot(&catalog, &record)?;
        let format = video_format(FsPath::new(&source.relative_path))
            .ok_or_else(|| CatalogError::NotFound("Source video type not supported".to_owned()))?;
        let file = open_source_file(&root, &source.relative_path).map_err(|_| {
            CatalogError::NotFound("Source video is unavailable; rescan the folder".to_owned())
        })?;
        let metadata = file.metadata()?;
        if metadata.len() != source.byte_length || modified_ns(&metadata)? != source.modified_ns {
            return Err(CatalogError::ReviewOutOfDate);
        }
        Ok((file, metadata.len(), format.mime))
    })
    .await?;
    let mut file = tokio::fs::File::from_std(file);
    let response = Response::builder()
        .header(header::CONTENT_TYPE, mime)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CACHE_CONTROL, "private, no-store")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff");
    if let Some(range) = headers.get(header::RANGE) {
        let Some((start, end)) = range
            .to_str()
            .ok()
            .and_then(|range| parse_single_byte_range(range, total))
        else {
            return response
                .status(StatusCode::RANGE_NOT_SATISFIABLE)
                .header(header::CONTENT_RANGE, format!("bytes */{total}"))
                .body(Body::empty())
                .map_err(video_response_error);
        };
        let length = end - start + 1;
        file.seek(io::SeekFrom::Start(start))
            .await
            .map_err(|error| ApiError::internal(error.to_string()))?;
        return response
            .status(StatusCode::PARTIAL_CONTENT)
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end}/{total}"),
            )
            .header(header::CONTENT_LENGTH, length)
            .body(Body::from_stream(ReaderStream::new(file.take(length))))
            .map_err(video_response_error);
    }
    response
        .status(StatusCode::OK)
        .header(header::CONTENT_LENGTH, total)
        .body(Body::from_stream(ReaderStream::new(file.take(total))))
        .map_err(video_response_error)
}

fn video_response_error(error: axum::http::Error) -> ApiError {
    ApiError::internal(format!("Could not serve catalog video: {error}"))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EditVideoShot {
    record_id: String,
    expected_content_hash: String,
    #[serde(flatten)]
    operation: ShotOperation,
}

#[derive(Deserialize)]
#[serde(
    tag = "operation",
    rename_all_fields = "camelCase",
    rename_all = "lowercase"
)]
enum ShotOperation {
    Trim { start: FrameBound, end: FrameBound },
    Split { at_us: u64 },
    Add { start: FrameBound, end: FrameBound },
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum FrameBound {
    Frame {
        frame: usize,
    },
    Time {
        #[serde(rename = "atUs")]
        at_us: u64,
    },
}

impl FrameBound {
    fn resolve(self, timeline: &[u64], exclusive: bool) -> Result<usize, CatalogError> {
        match self {
            Self::Frame { frame } => Ok(frame),
            Self::Time { at_us } if at_us <= timeline[timeline.len() - 1] => Ok(if exclusive {
                timeline.partition_point(|time| *time < at_us)
            } else {
                timeline
                    .partition_point(|time| *time <= at_us)
                    .saturating_sub(1)
            }),
            Self::Time { .. } => Err(CatalogError::InvalidCatalog(
                "Playhead is outside the source".to_owned(),
            )),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EditVideoShotResult {
    item: CatalogRecord,
}

pub(crate) async fn edit_video_shot(
    State(state): State<AppState>,
    Path(catalog_id): Path<String>,
    ApiJson(request): ApiJson<EditVideoShot>,
) -> Result<Json<EditVideoShotResult>, ApiError> {
    let config = state.settings.config_dir.clone();
    let runtime = tokio::runtime::Handle::current();
    let cancellation = CancellationToken::new();
    let _cancel_on_drop = CancelOnDrop(cancellation.clone());
    let slot = state
        .catalog_scan_work_slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            ApiError::service_unavailable(
                "catalog_worker_busy",
                "Catalog processing is busy; try again shortly",
            )
        })?;
    let item = catalog_call(move || {
        let _slot = slot;
        let mut catalog = CatalogRegistry::new(config.clone()).open_attached(&catalog_id)?;
        let record_id = edit_shot(&runtime, &mut catalog, &config, request, &cancellation)?;
        catalog.record_by_id(&record_id)
    })
    .await?;
    Ok(Json(EditVideoShotResult { item }))
}

pub(crate) fn edit_shot(
    runtime: &tokio::runtime::Handle,
    catalog: &mut Catalog,
    config_root: &FsPath,
    request: EditVideoShot,
    cancellation: &CancellationToken,
) -> Result<String, CatalogError> {
    let _lease = CatalogProcessingLease::try_acquire(catalog)?;
    let previous = catalog.record_by_id(&request.record_id)?;
    if previous
        .metadata
        .pointer("/acquisition/contentHash")
        .and_then(Value::as_str)
        != Some(request.expected_content_hash.as_str())
    {
        return Err(CatalogError::ReviewOutOfDate);
    }
    let (root, source, original) = source_for_shot(catalog, &previous)?;
    let directory = CatalogDirectory::open(catalog.root())?
        .directory(FsPath::new(THUMBNAIL_DIRECTORY), false)?;
    let timeline = read_timeline(&directory, &source.content_hash)?;
    let bounds = |start, end| {
        VideoShot::new(&timeline, start, end, true)
            .map_err(|error| CatalogError::InvalidCatalog(error.to_string()))
    };
    let (replaces, shots) = match request.operation {
        ShotOperation::Trim { start, end } => {
            let start_frame = start.resolve(&timeline, false)?;
            let end_frame = end.resolve(&timeline, true)?;
            if (start_frame, end_frame) == (original.start_frame, original.end_frame) {
                return Ok(previous.id);
            }
            (true, vec![bounds(start_frame, end_frame)?])
        }
        ShotOperation::Split { at_us } => {
            let split = timeline
                .partition_point(|time| *time <= at_us)
                .saturating_sub(1);
            if split <= original.start_frame || split >= original.end_frame {
                return Err(CatalogError::InvalidCatalog(
                    "Split must be inside the current shot".to_owned(),
                ));
            }
            (
                true,
                vec![
                    bounds(original.start_frame, split)?,
                    bounds(split, original.end_frame)?,
                ],
            )
        }
        ShotOperation::Add { start, end } => (
            false,
            vec![bounds(
                start.resolve(&timeline, false)?,
                end.resolve(&timeline, true)?,
            )?],
        ),
    };
    let format = video_format(FsPath::new(&source.relative_path))
        .ok_or_else(|| CatalogError::NotFound("Unsupported source video".to_owned()))?;
    let check_cancelled = || {
        if cancellation.is_cancelled() {
            Err(io::ErrorKind::Interrupted.into())
        } else {
            Ok(())
        }
    };
    let thumbnails: Vec<_> = shots
        .iter()
        .map(|shot| {
            let asset = format!("{}-{}", source.content_hash, shot.start_frame);
            let cached = directory
                .read(&format!("{asset}.jpg"), THUMBNAIL_MAX_BYTES)
                .is_ok_and(|bytes| {
                    bytes.starts_with(&[0xff, 0xd8]) && bytes.ends_with(&[0xff, 0xd9])
                });
            (asset, cached)
        })
        .collect();
    let file = open_source_file(&root, &source.relative_path)?;
    let (mut current, staged) = if thumbnails.iter().any(|(_, cached)| !cached) {
        let scratch = video_scratch(config_root, &root)?;
        let staged = stage_video(file, &source.relative_path, scratch.path(), check_cancelled)?;
        (staged.source.clone(), Some((scratch, staged)))
    } else {
        (
            verify_source(&file, &source.relative_path, None, check_cancelled)?,
            None,
        )
    };
    if current.content_hash != source.content_hash {
        return Err(CatalogError::ReviewOutOfDate);
    }
    current.inventory_id.clone_from(&source.inventory_id);
    let mut records = Vec::new();
    let existing_records = previous_shots(catalog)?;
    for (index, (shot, (asset, cached))) in shots.into_iter().zip(thumbnails).enumerate() {
        let id = if replaces && index == 0 {
            previous.id.clone()
        } else {
            format!("shot-manual-{}", uuid::Uuid::new_v4().simple())
        };
        // IDs stay stable during trims, so check spans as well as IDs.
        if existing_records.iter().any(|record| {
            (!replaces || record.id != previous.id)
                && record
                    .metadata
                    .pointer("/localSource/contentHash")
                    .and_then(Value::as_str)
                    == Some(source.content_hash.as_str())
                && record
                    .metadata
                    .pointer("/localSource/relativePath")
                    .and_then(Value::as_str)
                    == Some(source.relative_path.as_str())
                && record
                    .metadata
                    .pointer("/acquisition/availability")
                    .and_then(Value::as_str)
                    == Some("available")
                && serde_json::from_value::<VideoShot>(record.metadata["videoShot"].clone())
                    .is_ok_and(|existing| {
                        (existing.start_frame, existing.end_frame)
                            == (shot.start_frame, shot.end_frame)
                    })
        }) {
            return Err(CatalogError::Conflict(
                "A shot already uses that source span".to_owned(),
            ));
        }
        let thumb = if cached {
            format!("{THUMBNAIL_DIRECTORY}/{asset}.jpg")
        } else {
            let (scratch, staged) = staged.as_ref().expect("an uncached frame has staged input");
            let output = scratch.path().join(format!("{asset}.jpg"));
            runtime.block_on(inspect::thumbnail(
                staged.file.path(),
                format.demuxer,
                shot.start_frame,
                &output,
                async {
                    cancellation.cancelled().await;
                    io::ErrorKind::Interrupted.into()
                },
            ))?;
            publish_jpeg(&directory, &output, &asset)?
        };
        records.push(shot_record(id, &current, shot, thumb));
    }
    if cancellation.is_cancelled() {
        return Err(io::Error::from(io::ErrorKind::Interrupted).into());
    }
    let record_id = records[0].id.clone();
    let progress = catalog.contract_state()?.processing;
    let prior = if replaces { vec![previous] } else { Vec::new() };
    catalog.replace_local_inventory(prior, records, &progress)?;
    Ok(record_id)
}
