//! Advisory measurements for the current revisions of local catalog shots.
//! The analysis owns no review decisions and never writes original media.

mod measure;
mod similarity;

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use axum::extract::{Path as ApiPath, State};
use axum::http::StatusCode;
use axum::Json;
use sceneworks_core::catalog_local_sources::{CatalogDirectory, LOCAL_VIDEO_SOURCE_KIND};
use sceneworks_core::catalog_store::{
    Catalog, CatalogError, CatalogProcessingLease, CatalogRecord, CatalogRegistry,
    VIDEO_QUALITY_STATUS_METADATA_KEY,
};
use serde::{Deserialize, Serialize};
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;

use crate::catalog_scan_supervisor::CatalogScanSpawn;
use crate::catalogs::{catalog_call, catalog_scan_blocking};
use crate::{ApiError, AppState};

use super::{
    read_timeline, stage_video, video_format, video_scratch, VideoShot, THUMBNAIL_DIRECTORY,
};

const REPORT_VERSION: u8 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
enum RunState {
    Idle,
    Running,
    Completed,
    Interrupted,
    Failed,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct VideoQualityStatus {
    state: RunState,
    processed: usize,
    total: usize,
    unavailable: usize,
}

impl Default for VideoQualityStatus {
    fn default() -> Self {
        Self {
            state: RunState::Idle,
            processed: 0,
            total: 0,
            unavailable: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum EvidenceState {
    Measured,
    Partial,
    Unavailable,
}

#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
enum Flag {
    Blur,
    Still,
    Black,
    Frozen,
    Silence,
    LowSound,
    Letterbox,
    Overlay,
    DuplicateFrames,
    Compression,
    Transition,
    RepeatedTake,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum AudioState {
    NoTrack,
    Unmeasured,
    Silent,
    Measured,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AudioEvidence {
    state: AudioState,
    rms_dbfs: Option<f64>,
    silent_fraction: Option<f64>,
}

impl AudioEvidence {
    fn missing(state: AudioState) -> Self {
        Self {
            state,
            rms_dbfs: None,
            silent_fraction: None,
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Report {
    version: u8,
    state: EvidenceState,
    flags: BTreeMap<Flag, bool>,
    measurements: BTreeMap<&'static str, f64>,
    unavailable: BTreeMap<Flag, &'static str>,
    audio: AudioEvidence,
    retake_group: Option<String>,
    transition_at_us: Option<u64>,
    message: Option<&'static str>,
}

impl Report {
    fn new() -> Self {
        Self {
            version: REPORT_VERSION,
            state: EvidenceState::Measured,
            flags: BTreeMap::new(),
            measurements: BTreeMap::new(),
            unavailable: BTreeMap::new(),
            audio: AudioEvidence::missing(AudioState::Unmeasured),
            retake_group: None,
            transition_at_us: None,
            message: None,
        }
    }

    fn unavailable(message: &'static str) -> Self {
        Self {
            state: EvidenceState::Unavailable,
            message: Some(message),
            ..Self::new()
        }
    }

    fn set(&mut self, flag: Flag, finding: Option<bool>, reason: &'static str) {
        if let Some(finding) = finding {
            self.flags.insert(flag, finding);
        } else {
            self.state = EvidenceState::Partial;
            self.unavailable.insert(flag, reason);
        }
    }

    fn metric(&mut self, name: &'static str, measurement: Option<f64>) {
        if let Some(measurement) = measurement.filter(|value| value.is_finite()) {
            self.measurements.insert(name, measurement);
        }
    }
}

struct ShotRecord {
    id: String,
    fingerprint: Option<String>,
    relative_path: String,
    source_hash: String,
    shot: VideoShot,
}

impl ShotRecord {
    fn available(record: &CatalogRecord) -> Option<Self> {
        let metadata = &record.metadata;
        let read = |pointer| metadata.pointer(pointer)?.as_str().map(str::to_owned);
        if read("/acquisition/availability").as_deref() != Some("available") {
            return None;
        }
        let source_hash = read("/localSource/contentHash")?;
        let fingerprint = read("/acquisition/contentHash")?;
        Some(Self {
            id: record.id.clone(),
            fingerprint: Some(fingerprint),
            relative_path: read("/localSource/relativePath")?,
            source_hash,
            shot: serde_json::from_value(metadata.get("videoShot")?.clone()).ok()?,
        })
    }
}

struct Finding {
    id: String,
    fingerprint: Option<String>,
    report: Report,
    signature: Option<similarity::Signature>,
}

fn quality_key(catalog_id: &str) -> String {
    format!("video-quality:{catalog_id}")
}

fn read_status(catalog: &Catalog) -> Result<VideoQualityStatus, CatalogError> {
    let mut status: VideoQualityStatus = catalog
        .metadata(VIDEO_QUALITY_STATUS_METADATA_KEY)?
        .map(|json| serde_json::from_str(&json))
        .transpose()?
        .unwrap_or_default();
    if status.state == RunState::Running && !CatalogProcessingLease::is_active(catalog)? {
        status.state = RunState::Interrupted;
    }
    Ok(status)
}

fn write_status(catalog: &mut Catalog, status: &VideoQualityStatus) -> Result<(), CatalogError> {
    catalog.write_video_quality(&[], &serde_json::to_string(status)?)
}

pub(crate) async fn get_video_quality(
    State(state): State<AppState>,
    ApiPath(catalog_id): ApiPath<String>,
) -> Result<Json<VideoQualityStatus>, ApiError> {
    let root = state.settings.config_dir.clone();
    catalog_call(move || {
        let catalog = CatalogRegistry::new(root).open_attached(&catalog_id)?;
        require_video_source(&catalog)?;
        read_status(&catalog)
    })
    .await
    .map(Json)
}

pub(crate) async fn cancel_video_quality(
    State(state): State<AppState>,
    ApiPath(catalog_id): ApiPath<String>,
) -> StatusCode {
    state
        .catalog_scan_supervisor
        .cancel(&quality_key(&catalog_id))
        .await;
    StatusCode::NO_CONTENT
}

pub(crate) async fn start_video_quality(
    State(state): State<AppState>,
    ApiPath(catalog_id): ApiPath<String>,
) -> Result<(StatusCode, Json<VideoQualityStatus>), ApiError> {
    let root = state.settings.config_dir.clone();
    let work_root = root.clone();
    let work_catalog = catalog_id.clone();
    let (mut catalog, lease, source, mut status) = catalog_call(move || {
        let mut catalog = CatalogRegistry::new(root).open_attached(&work_catalog)?;
        let source = require_video_source(&catalog)?;
        let lease = CatalogProcessingLease::try_acquire(&catalog)?;
        let status = VideoQualityStatus {
            state: RunState::Running,
            ..VideoQualityStatus::default()
        };
        write_status(&mut catalog, &status)?;
        Ok((catalog, lease, source, status))
    })
    .await?;
    let accepted = status.clone();
    let slots = state.catalog_scan_work_slots.clone();
    let handle = Handle::current();
    let spawned = state
        .catalog_scan_supervisor
        .spawn(quality_key(&catalog_id), move |cancellation| async move {
            let work_cancellation = cancellation.clone();
            let result = catalog_scan_blocking(slots, &cancellation, move || {
                let _lease = lease;
                let result = analyze(
                    &handle,
                    &mut catalog,
                    &work_root,
                    &source,
                    &mut status,
                    &work_cancellation,
                );
                if let Err(error) = result {
                    status.state = if work_cancellation.is_cancelled() {
                        RunState::Interrupted
                    } else {
                        tracing::warn!(%error, "Video shot analysis stopped");
                        RunState::Failed
                    };
                    if let Err(error) = write_status(&mut catalog, &status) {
                        tracing::warn!(%error, "Could not save the shot analysis status");
                    }
                }
            })
            .await;
            if let Err(error) = result {
                tracing::error!(%error, "Video shot analysis task stopped unexpectedly");
            }
        })
        .await;
    if spawned == CatalogScanSpawn::ShuttingDown {
        return Err(ApiError::conflict("The API is shutting down"));
    }
    Ok((StatusCode::ACCEPTED, Json(accepted)))
}

fn require_video_source(catalog: &Catalog) -> Result<std::path::PathBuf, CatalogError> {
    let source = catalog.contract_state()?.source_config;
    if let Some(source) = source.filter(|source| source.kind == LOCAL_VIDEO_SOURCE_KIND) {
        if let [root] = source.paths.as_slice() {
            return Ok(root.clone());
        }
    }
    Err(CatalogError::InvalidCatalog(
        "Shot quality is available for local video catalogs".to_owned(),
    ))
}

fn analyze(
    runtime: &Handle,
    catalog: &mut Catalog,
    config_root: &Path,
    source_root: &Path,
    status: &mut VideoQualityStatus,
    cancellation: &CancellationToken,
) -> Result<(), CatalogError> {
    let mut by_source = BTreeMap::<String, Vec<ShotRecord>>::new();
    let mut findings = Vec::new();
    let mut offset = 0;
    loop {
        check_running(cancellation)?;
        let batch = catalog.page_records(offset, 500)?;
        if batch.is_empty() {
            break;
        }
        offset += batch.len() as u64;
        for record in batch {
            if let Some(shot) = ShotRecord::available(&record) {
                by_source
                    .entry(shot.relative_path.clone())
                    .or_default()
                    .push(shot);
            } else {
                findings.push(Finding {
                    id: record.id,
                    fingerprint: record
                        .metadata
                        .pointer("/acquisition/contentHash")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned),
                    report: Report::unavailable("The original shot is unavailable."),
                    signature: None,
                });
            }
        }
    }
    status.total = offset as usize;
    status.processed = findings.len();
    status.unavailable = findings.len();
    write_status(catalog, status)?;
    let root = CatalogDirectory::open(source_root);
    let storage = CatalogDirectory::open(catalog.root())?;
    let thumbnails = storage.directory(Path::new(THUMBNAIL_DIRECTORY), false);
    for shots in by_source.into_values() {
        check_running(cancellation)?;
        let result = match (&root, &thumbnails) {
            (Ok(root), Ok(thumbnails)) => analyze_source(
                runtime,
                config_root,
                source_root,
                root,
                thumbnails,
                &shots,
                cancellation,
            ),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                "Source or timeline unavailable",
            )),
        };
        match result {
            Ok(items) => findings.extend(items),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => return Err(error.into()),
            Err(error) => {
                tracing::debug!(kind = ?error.kind(), "Video shot quality input is unavailable");
                let message = match error.kind() {
                    io::ErrorKind::TimedOut => "The source exceeded the analysis time limit.",
                    io::ErrorKind::NotFound => "The source, timeline, or FFmpeg is unavailable.",
                    io::ErrorKind::InvalidData => "The source changed or could not be measured against the indexed frame timeline.",
                    _ => "The shot could not be measured with this FFmpeg installation.",
                };
                status.unavailable += shots.len();
                findings.extend(shots.into_iter().map(|shot| Finding {
                    id: shot.id,
                    fingerprint: shot.fingerprint,
                    report: Report::unavailable(message),
                    signature: None,
                }));
            }
        }
        status.processed = findings.len();
        write_status(catalog, status)?;
    }
    similarity::group_retakes(&mut findings, cancellation)?;
    check_running(cancellation)?;
    status.state = RunState::Completed;
    let records = findings
        .into_iter()
        .map(|item| {
            check_running(cancellation)?;
            Ok((
                item.id,
                item.fingerprint,
                serde_json::to_value(item.report).map_err(io::Error::other)?,
            ))
        })
        .collect::<io::Result<Vec<_>>>()?;
    check_running(cancellation)?;
    catalog.write_video_quality(&records, &serde_json::to_string(status)?)
}

fn check_running(cancellation: &CancellationToken) -> io::Result<()> {
    if cancellation.is_cancelled() {
        Err(io::ErrorKind::Interrupted.into())
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_source(
    runtime: &Handle,
    config_root: &Path,
    source_root: &Path,
    root: &CatalogDirectory,
    thumbnails: &CatalogDirectory,
    shots: &[ShotRecord],
    cancellation: &CancellationToken,
) -> io::Result<Vec<Finding>> {
    let source = &shots[0];
    let path = Path::new(&source.relative_path);
    let format = video_format(path).ok_or(io::ErrorKind::InvalidData)?;
    let scratch = video_scratch(config_root, source_root).map_err(io::Error::other)?;
    let directory = root.directory(path.parent().unwrap_or_else(|| Path::new("")), false)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or(io::ErrorKind::InvalidInput)?;
    let file = directory.open_file(name)?;
    let staged = stage_video(file, &source.relative_path, scratch.path(), || {
        check_running(cancellation)
    })?;
    if shots
        .iter()
        .any(|shot| shot.source_hash != staged.source.content_hash)
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let timeline = read_timeline(thumbnails, &source.source_hash)?;
    if shots.iter().any(|record| {
        let shot = &record.shot;
        shot.start_frame >= shot.end_frame
            || timeline.get(shot.start_frame) != Some(&shot.start_us)
            || timeline.get(shot.end_frame) != Some(&shot.end_us)
    }) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    run_measurements(
        runtime,
        #[cfg(test)]
        config_root,
        staged.file.path(),
        format.demuxer,
        timeline,
        shots,
        cancellation,
    )
}

fn run_measurements(
    runtime: &Handle,
    #[cfg(test)] config_root: &Path,
    input: &Path,
    format: &str,
    timeline: Vec<u64>,
    shots: &[ShotRecord],
    cancellation: &CancellationToken,
) -> io::Result<Vec<Finding>> {
    let sample_plan = similarity::SamplePlan::new(shots, timeline.len() - 1);
    let shot_samples = sample_plan.shots;
    let video = runtime.block_on(measure::video(
        input,
        format,
        &timeline,
        sample_plan.indices,
        cancellation,
    ))?;
    let audio = runtime.block_on(measure::audio(input, format, cancellation))?;
    #[cfg(test)]
    pause_after_decode_for_test(runtime, config_root, shots.len(), cancellation)?;
    shots
        .iter()
        .zip(shot_samples)
        .map(|(record, indices)| {
            check_running(cancellation)?;
            let mut report =
                measure::shot_report(record.shot, &timeline, &video, &audio, cancellation)?;
            let samples = indices
                .iter()
                .filter_map(|index| video.samples.get(index).map(Vec::as_slice))
                .collect::<Vec<_>>();
            let signature = similarity::signature(record.shot, &samples);
            report.set(
                Flag::Overlay,
                similarity::persistent_overlay(&samples),
                "Too few distinct samples to assess persistent overlays.",
            );
            Ok(Finding {
                id: record.id.clone(),
                fingerprint: record.fingerprint.clone(),
                report,
                signature,
            })
        })
        .collect()
}

#[cfg(test)]
type DecodePause = (std::path::PathBuf, tokio::sync::oneshot::Sender<usize>);

#[cfg(test)]
static DECODE_PAUSE: parking_lot::Mutex<Option<DecodePause>> = parking_lot::Mutex::new(None);

#[cfg(test)]
pub(crate) fn cancel_after_video_quality_decode(
    root: std::path::PathBuf,
) -> tokio::sync::oneshot::Receiver<usize> {
    let (ready, receiver) = tokio::sync::oneshot::channel();
    assert!(DECODE_PAUSE.lock().replace((root, ready)).is_none());
    receiver
}

#[cfg(test)]
fn pause_after_decode_for_test(
    runtime: &Handle,
    root: &Path,
    shot_count: usize,
    cancellation: &CancellationToken,
) -> io::Result<()> {
    let pause = DECODE_PAUSE.lock().take_if(|(path, _)| path == root);
    if let Some((_, ready)) = pause {
        if ready.send(shot_count).is_ok() {
            runtime
                .block_on(async {
                    tokio::time::timeout(
                        std::time::Duration::from_secs(15),
                        cancellation.cancelled(),
                    )
                    .await
                })
                .map_err(|_| io::Error::from(io::ErrorKind::TimedOut))?;
        }
    }
    Ok(())
}
