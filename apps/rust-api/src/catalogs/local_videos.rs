//! Local video catalogs index presentation timestamps and JPEG previews. Original
//! media remains in its selected source folder and all shot edits are metadata.

mod curation;
mod inspect;

pub(crate) use curation::{catalog_record_video, edit_video_shot};

use std::collections::{HashMap, HashSet};
use std::fs::{File, Metadata};
use std::io::{self, Read, Write};
use std::path::{Path as FsPath, PathBuf};
use std::time::{Duration, Instant, UNIX_EPOCH};

use sceneworks_core::catalog_local_sources::{
    require_disjoint_catalog_paths, CatalogDirectory, CatalogEntryKind, LOCAL_VIDEO_SOURCE_KIND,
};
use sceneworks_core::catalog_store::{
    catalog_timestamp_now, Catalog, CatalogError, CatalogProcessingProgress,
    CatalogProcessingState, CatalogRecord, NewCatalogRecord,
};
use sceneworks_core::hashing::{
    sha256_bytes, sha256_digest_from_hex, sha256_reader_with, ReadEvent,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::local_images::{
    ensure_running, run_local_scan, source_relative_path, THUMBNAIL_MAX_BYTES,
};
use super::{CatalogScanPlan, PreparedCatalogScan};

pub(super) const THUMBNAIL_DIRECTORY: &str = "thumbnails/local-videos";
const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const MAX_TIMELINE_BYTES: u64 = (350_000 + 1) * 8;

#[derive(Clone, Copy)]
struct VideoFormat {
    demuxer: &'static str,
    mime: &'static str,
}

fn video_format(path: &FsPath) -> Option<VideoFormat> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    let (demuxer, mime) = match extension.as_str() {
        "mp4" | "m4v" => ("mov", "video/mp4"),
        "mov" => ("mov", "video/quicktime"),
        "webm" => ("matroska", "video/webm"),
        _ => return None,
    };
    Some(VideoFormat { demuxer, mime })
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct VideoSource {
    relative_path: String,
    content_hash: String,
    byte_length: u64,
    modified_ns: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct VideoShot {
    start_frame: usize,
    end_frame: usize,
    start_us: u64,
    end_us: u64,
    frame_count: usize,
    duration_us: u64,
    manual: bool,
}

impl VideoShot {
    fn new(
        timeline: &[u64],
        start_frame: usize,
        end_frame: usize,
        manual: bool,
    ) -> io::Result<Self> {
        if start_frame >= end_frame || end_frame >= timeline.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Shot start must precede its end and both must be within the source frames",
            ));
        }
        Ok(Self {
            start_frame,
            end_frame,
            start_us: timeline[start_frame],
            end_us: timeline[end_frame],
            frame_count: timeline.len() - 1,
            duration_us: timeline[timeline.len() - 1],
            manual,
        })
    }
}

struct StagedVideo {
    file: tempfile::NamedTempFile,
    source: VideoSource,
}

fn modified_ns(metadata: &Metadata) -> io::Result<String> {
    let modified = metadata.modified()?;
    Ok(match modified.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos().to_string(),
        Err(error) => format!("-{}", error.duration().as_nanos()),
    })
}

fn stage_video(
    source: File,
    relative: &str,
    scratch: &FsPath,
    mut check: impl FnMut() -> io::Result<()>,
) -> io::Result<StagedVideo> {
    let metadata = source.metadata()?;
    let modified = modified_ns(&metadata)?;
    if metadata.len() == 0 || metadata.len() > MAX_SOURCE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Video is empty or exceeds the 16 GiB source limit",
        ));
    }

    let mut staged = tempfile::NamedTempFile::new_in(scratch)?;
    let (content_hash, bytes) = sha256_reader_with(
        (&source).take(MAX_SOURCE_BYTES + 1),
        |offset, event| match event {
            ReadEvent::Before => check(),
            ReadEvent::After(data) => {
                if offset + data.len() as u64 > MAX_SOURCE_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Video exceeds the 16 GiB source limit",
                    ));
                }
                staged.as_file_mut().write_all(data)
            }
        },
    )?;
    let current = source.metadata()?;
    if current.len() != bytes || bytes != metadata.len() || modified_ns(&current)? != modified {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Video changed while reading the source; rescan to continue",
        ));
    }
    staged.as_file_mut().flush()?;
    Ok(StagedVideo {
        file: staged,
        source: VideoSource {
            relative_path: relative.to_owned(),
            content_hash,
            byte_length: bytes,
            modified_ns: modified,
        },
    })
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && sha256_digest_from_hex(value).is_some()
}

fn timeline_file(hash: &str) -> io::Result<String> {
    if !is_sha256(hash) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid source digest",
        ));
    }
    Ok(format!("{hash}.frames"))
}

fn read_timeline(directory: &CatalogDirectory, hash: &str) -> io::Result<Vec<u64>> {
    let bytes = directory.read(&timeline_file(hash)?, MAX_TIMELINE_BYTES)?;
    let chunks = bytes.chunks_exact(8);
    if !chunks.remainder().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid frame timeline",
        ));
    }
    let times: Vec<u64> = chunks
        .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("exact frame bytes")))
        .collect();
    if times.len() < 2 || !times.windows(2).all(|pair| pair[1] > pair[0]) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid frame timeline",
        ));
    }
    Ok(times)
}

fn write_timeline(directory: &CatalogDirectory, hash: &str, timeline: &[u64]) -> io::Result<()> {
    let bytes: Vec<u8> = timeline
        .iter()
        .flat_map(|frame| frame.to_le_bytes())
        .collect();
    publish_file(directory, &timeline_file(hash)?, &bytes, MAX_TIMELINE_BYTES)
}

fn publish_file(
    directory: &CatalogDirectory,
    name: &str,
    bytes: &[u8],
    max: u64,
) -> io::Result<()> {
    if directory
        .read(name, max)
        .is_ok_and(|existing| existing == bytes)
    {
        return Ok(());
    }
    match directory.remove_file(name) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    directory.write_new(name, bytes)
}

fn publish_jpeg(directory: &CatalogDirectory, source: &FsPath, asset: &str) -> io::Result<String> {
    let filename = format!("{asset}.jpg");
    let mut bytes = Vec::new();
    File::open(source)?
        .take(THUMBNAIL_MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > THUMBNAIL_MAX_BYTES
        || !bytes.starts_with(&[0xff, 0xd8])
        || !bytes.ends_with(&[0xff, 0xd9])
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid shot thumbnail",
        ));
    }
    publish_file(directory, &filename, &bytes, THUMBNAIL_MAX_BYTES)?;
    Ok(format!("{THUMBNAIL_DIRECTORY}/{filename}"))
}

fn shot_id(relative: &str, start: usize) -> String {
    let identity = format!("{relative}\0{start}");
    format!("shot-{}", sha256_bytes(identity.as_bytes()))
}

fn shot_record(
    id: String,
    source: &VideoSource,
    shot: VideoShot,
    thumbnail: String,
) -> NewCatalogRecord {
    let identity = format!(
        "{}\0{}\0{}\0{}",
        source.content_hash, shot.start_frame, shot.end_frame, shot.start_us
    );
    NewCatalogRecord {
        image_path: format!("images/read-only/{id}"),
        id,
        thumbnail_path: Some(thumbnail),
        embedding_path: None,
        artifact_path: None,
        metadata: json!({
            "localSource": source,
            "videoShot": shot,
            "acquisition": { "availability": "available", "contentHash": sha256_bytes(identity.as_bytes()) },
        }),
    }
}

fn unavailable_record(relative: &str, reason: &str) -> NewCatalogRecord {
    // A failed probe occupies the first shot slot until the file can be indexed.
    let id = shot_id(relative, 0);
    NewCatalogRecord {
        image_path: format!("images/read-only/{id}"),
        id,
        thumbnail_path: None,
        embedding_path: None,
        artifact_path: None,
        metadata: json!({
            "localSource": { "relativePath": relative },
            "acquisition": { "availability": "unreadable", "message": reason },
        }),
    }
}

fn previous_shots(catalog: &Catalog) -> Result<Vec<CatalogRecord>, CatalogError> {
    let mut prior = Vec::new();
    loop {
        let batch = catalog.page_records(prior.len() as u64, 500)?;
        if batch.is_empty() {
            return Ok(prior);
        }
        prior.extend(batch);
    }
}

fn replay_shot(record: &CatalogRecord, source: &VideoSource) -> NewCatalogRecord {
    let mut metadata = record.metadata.clone();
    metadata["localSource"]["modifiedNs"] = Value::String(source.modified_ns.clone());
    metadata["acquisition"]["availability"] = Value::String("available".to_owned());
    NewCatalogRecord {
        id: record.id.clone(),
        image_path: record.image_path.clone(),
        thumbnail_path: record.thumbnail_path.clone(),
        embedding_path: record.embedding_path.clone(),
        artifact_path: record.artifact_path.clone(),
        metadata,
    }
}

async fn stop_on_pause(catalog: &Catalog, cancellation: &CancellationToken) -> io::Error {
    loop {
        tokio::select! {
            _ = cancellation.cancelled() => return io::ErrorKind::Interrupted.into(),
            _ = tokio::time::sleep(Duration::from_millis(250)) => {
                if let Err(error) = ensure_running(catalog, cancellation) {
                    return match error {
                        CatalogError::Io(error) => error,
                        error => io::Error::other(error),
                    };
                }
            }
        }
    }
}

pub(super) async fn run_local_video_scan(
    prepared: PreparedCatalogScan,
    cancellation: CancellationToken,
) {
    let CatalogScanPlan::LocalVideos(source) = &prepared.plan else {
        return;
    };
    let source = source.clone();
    let runtime = tokio::runtime::Handle::current();
    run_local_scan(
        prepared,
        source,
        cancellation,
        "videos",
        move |catalog, source, progress, cancellation| {
            scan(&runtime, catalog, source, progress, cancellation)
        },
    )
    .await;
}

fn scan(
    runtime: &tokio::runtime::Handle,
    catalog: &mut Catalog,
    source: &FsPath,
    progress: &mut CatalogProcessingProgress,
    cancellation: &CancellationToken,
) -> Result<(), CatalogError> {
    require_disjoint_catalog_paths(catalog.root(), source)?;
    let prior = previous_shots(catalog)?;
    let mut by_source: HashMap<&str, Vec<&CatalogRecord>> = HashMap::new();
    for record in &prior {
        if let Some(path) = record
            .metadata
            .pointer("/localSource/relativePath")
            .and_then(Value::as_str)
        {
            by_source.entry(path).or_default().push(record);
        }
    }
    let storage = CatalogDirectory::open(catalog.root())?;
    let mut thumbnails = storage.directory(FsPath::new(THUMBNAIL_DIRECTORY), true)?;
    let root = match CatalogDirectory::open(source) {
        Ok(directory) => Some(directory),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let mut records = Vec::new();
    let mut changed = 0usize;
    let mut scanned = HashSet::new();
    if let Some(root) = &root {
        let mut pending = vec![PathBuf::new()];
        while let Some(relative_dir) = pending.pop() {
            ensure_running(catalog, cancellation)?;
            let mut directory = root.directory(&relative_dir, false)?;
            for (name, kind) in directory.entries()? {
                ensure_running(catalog, cancellation)?;
                let path = relative_dir.join(&name);
                let Some(relative) = source_relative_path(&path) else {
                    continue;
                };
                if kind == CatalogEntryKind::Directory {
                    pending.push(path);
                    continue;
                }
                let Some(format) = video_format(&path).filter(|_| kind == CatalogEntryKind::File)
                else {
                    continue;
                };
                progress.candidate_count += 1;
                progress.processed_count += 1;
                scanned.insert(relative.clone());
                let previous = by_source
                    .get(relative.as_str())
                    .map_or(&[][..], Vec::as_slice);
                let scratch = tempfile::tempdir()?;
                let filename = name.to_str().expect("validated relative path");
                let staged = directory.open_file(filename).and_then(|file| {
                    let mut last_poll = Instant::now();
                    stage_video(file, &relative, scratch.path(), || {
                        if cancellation.is_cancelled() {
                            return Err(io::ErrorKind::Interrupted.into());
                        }
                        if last_poll.elapsed() >= Duration::from_millis(50) {
                            ensure_running(catalog, cancellation).map_err(|error| match error {
                                CatalogError::Io(error) => error,
                                error => io::Error::other(error),
                            })?;
                            last_poll = Instant::now();
                        }
                        Ok(())
                    })
                });
                let result = match staged {
                    Ok(staged) => {
                        if previous.iter().any(|record| {
                            record
                                .metadata
                                .pointer("/localSource/contentHash")
                                .and_then(Value::as_str)
                                .is_some_and(|digest| digest != staged.source.content_hash)
                                && record
                                    .metadata
                                    .pointer("/acquisition/availability")
                                    .and_then(Value::as_str)
                                    != Some("missing")
                        }) {
                            changed += 1;
                        }
                        indexed_video(
                            runtime,
                            catalog,
                            &thumbnails,
                            &staged,
                            format,
                            scratch.path(),
                            previous,
                            cancellation,
                        )
                    }
                    Err(error) => Err(error),
                };
                match result {
                    Ok(shots) => {
                        progress.accepted_count += 1;
                        records.extend(shots);
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                        return Err(error.into());
                    }
                    Err(error) => {
                        tracing::debug!(%error, "Could not inspect a local catalog video");
                        records.push(unavailable_record(
                            &relative,
                            match error.kind() {
                                io::ErrorKind::NotFound => "Source or FFmpeg is unavailable",
                                io::ErrorKind::TimedOut => {
                                    "Source inspection exceeded its time limit"
                                }
                                io::ErrorKind::InvalidData => {
                                    "Source could not be decoded into exact frame bounds"
                                }
                                _ => "Source video is unreadable",
                            },
                        ));
                        progress.error_count += 1;
                    }
                }
                progress.updated_at = catalog_timestamp_now();
                catalog.set_processing_progress(progress)?;
            }
        }
    }
    ensure_running(catalog, cancellation)?;
    let missing = by_source
        .keys()
        .filter(|source| !scanned.contains(**source))
        .count();
    progress.state = CatalogProcessingState::Completed;
    progress.message = Some(if root.is_some() {
        format!(
            "{} videos indexed, {} unreadable, {changed} changed, {missing} missing",
            progress.accepted_count, progress.error_count
        )
    } else {
        format!("Source folder is unavailable. {missing} videos missing.")
    });
    progress.updated_at = catalog_timestamp_now();
    catalog.replace_local_inventory(prior, records, progress)?;
    if let Err(error) = prune_video_artifacts(catalog, &mut thumbnails) {
        tracing::warn!(%error, "Could not clean old local video artifacts");
    }
    Ok(())
}

fn prune_video_artifacts(
    catalog: &Catalog,
    directory: &mut CatalogDirectory,
) -> Result<(), CatalogError> {
    let mut used = HashSet::new();
    for record in previous_shots(catalog)? {
        if let Some(path) = record.thumbnail_path.as_deref().and_then(|path| {
            FsPath::new(path)
                .strip_prefix(THUMBNAIL_DIRECTORY)
                .ok()?
                .to_str()
        }) {
            used.insert(path.to_owned());
        }
        if let Some(hash) = record
            .metadata
            .pointer("/localSource/contentHash")
            .and_then(Value::as_str)
        {
            used.insert(timeline_file(hash)?);
        }
    }
    for (name, kind) in directory.entries()? {
        let Some(name) = name.to_str() else { continue };
        if kind != CatalogEntryKind::File || used.contains(name) {
            continue;
        }
        let timeline = name.strip_suffix(".frames").is_some_and(is_sha256);
        let thumbnail = name
            .strip_suffix(".jpg")
            .and_then(|prefix| prefix.split_once('-'))
            .is_some_and(|(hash, frame)| {
                is_sha256(hash) && !frame.is_empty() && frame.bytes().all(|b| b.is_ascii_digit())
            });
        if timeline || thumbnail {
            directory.remove_file(name)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn indexed_video(
    runtime: &tokio::runtime::Handle,
    catalog: &Catalog,
    thumbnails: &CatalogDirectory,
    staged: &StagedVideo,
    format: VideoFormat,
    scratch: &FsPath,
    previous: &[&CatalogRecord],
    cancellation: &CancellationToken,
) -> io::Result<Vec<NewCatalogRecord>> {
    let unchanged: Vec<_> = previous
        .iter()
        .filter(|record| {
            record.metadata.get("videoShot").is_some()
                && record
                    .metadata
                    .pointer("/localSource/contentHash")
                    .and_then(Value::as_str)
                    == Some(staged.source.content_hash.as_str())
        })
        .collect();
    if !unchanged.is_empty() && read_timeline(thumbnails, &staged.source.content_hash).is_ok() {
        return Ok(unchanged
            .into_iter()
            .map(|record| replay_shot(record, &staged.source))
            .collect());
    }
    let inspection = runtime.block_on(inspect::inspect(
        staged.file.path(),
        format.demuxer,
        &scratch.join("shot-%06d.jpg"),
        stop_on_pause(catalog, cancellation),
    ))?;
    write_timeline(
        thumbnails,
        &staged.source.content_hash,
        &inspection.timeline,
    )?;
    inspection
        .cuts
        .iter()
        .copied()
        .enumerate()
        .map(|(index, start)| {
            let end = inspection
                .cuts
                .get(index + 1)
                .copied()
                .unwrap_or(inspection.timeline.len() - 1);
            let shot = VideoShot::new(&inspection.timeline, start, end, false)?;
            let thumb = publish_jpeg(
                thumbnails,
                &scratch.join(format!("shot-{:06}.jpg", index + 1)),
                &format!("{}-{}", staged.source.content_hash, shot.start_frame),
            )?;
            Ok(shot_record(
                shot_id(&staged.source.relative_path, start),
                &staged.source,
                shot,
                thumb,
            ))
        })
        .collect()
}
