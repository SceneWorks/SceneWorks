//! Reclaim server-owned motion-caption samples only after durable terminal job state.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};

use sceneworks_core::catalog_local_sources::{canonical_source_directory, CatalogDirectory};
use sceneworks_core::catalog_store::CatalogRegistry;
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JobType};
use sceneworks_core::jobs_store::JobsStore;
use sceneworks_core::request_validation::utility_validation::{
    MAX_VIDEO_MOTION_FRAMES, VIDEO_MOTION_DESCRIBE_TASK, VIDEO_MOTION_FRAME_CACHE_DIR,
};
use serde_json::Value;

use crate::AppState;

const SHOT_PREFIX: &str = "shot-";
const SHOT_RANDOM_CHARS: usize = 6;

pub(super) fn cache_relative_path() -> PathBuf {
    Path::new("cache").join(VIDEO_MOTION_FRAME_CACHE_DIR)
}

pub(super) fn new_frame_cache(path: PathBuf) -> io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .prefix(SHOT_PREFIX)
        .rand_bytes(SHOT_RANDOM_CHARS)
        .tempdir_in(path)
}

pub(super) fn frame_name(index: usize) -> String {
    format!("{index:02}.jpg")
}

fn shot_name<'a>(cache: &Path, frame: &'a Value) -> Option<&'a str> {
    let frame = Path::new(frame.as_str()?);
    let directory = frame.parent()?;
    if directory.parent()? != cache {
        return None;
    }
    let shot = directory.file_name()?.to_str()?;
    let random = shot.strip_prefix(SHOT_PREFIX)?;
    (random.len() == SHOT_RANDOM_CHARS && random.bytes().all(|byte| byte.is_ascii_alphanumeric()))
        .then_some(shot)
}

fn owned_shot<'a>(cache: &Path, frames: &'a [Value]) -> Option<&'a str> {
    if !(2..=MAX_VIDEO_MOTION_FRAMES).contains(&frames.len()) {
        return None;
    }
    let name = shot_name(cache, &frames[0])?;
    // Compare whole paths against server-generated names before descending through any directory.
    frames
        .iter()
        .enumerate()
        .all(|(index, frame)| {
            frame.as_str().map(Path::new)
                == Some(cache.join(name).join(frame_name(index)).as_path())
        })
        .then_some(name)
}

fn reclaim_shot(root: &CatalogDirectory, name: &str, count: usize) -> io::Result<()> {
    let directory = root.directory(Path::new(name), false)?;
    for index in 0..count {
        let file = frame_name(index);
        match directory.open_file(&file) {
            Ok(opened) => {
                drop(opened);
                directory.remove_file(&file)?;
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    root.remove_empty_directory(name, &directory)
}

fn reclaim_references(
    data: &Path,
    config: &Path,
    references: Vec<(bool, Vec<Value>)>,
) -> io::Result<usize> {
    if !references.iter().any(|(terminal, _)| *terminal) {
        return Ok(0);
    }
    let data = canonical_source_directory(data)?;
    let relative = cache_relative_path();
    let cache = data.join(&relative);
    let mut active = BTreeSet::new();
    let mut finished = BTreeMap::new();
    for (terminal, frames) in &references {
        if *terminal {
            if let Some(shot) = owned_shot(&cache, frames) {
                finished.insert(shot, frames.len());
            }
        } else {
            active.extend(frames.iter().filter_map(|frame| shot_name(&cache, frame)));
        }
    }
    finished.retain(|shot, _| !active.contains(shot));
    if finished.is_empty() {
        return Ok(0);
    }
    let _locations = crate::catalogs::CATALOG_LOCATIONS.read();
    let root = match CatalogDirectory::open(&data)?.directory(&relative, false) {
        Ok(root) => root,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    crate::catalogs::validate_catalog_output_path(&CatalogRegistry::new(config), &cache)
        .map_err(io::Error::other)?;
    let mut removed = 0;
    for (shot, count) in finished {
        match reclaim_shot(&root, shot, count) {
            Ok(()) => removed += 1,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => tracing::warn!(%shot, %error, "could not reclaim motion-caption samples"),
        }
    }
    Ok(removed)
}

/// Called after startup job recovery and before retention can discard terminal ownership rows.
pub(crate) fn reclaim_motion_frames_on_startup(
    data: &Path,
    config: &Path,
    jobs: &JobsStore,
) -> io::Result<usize> {
    let cache = data.join(cache_relative_path());
    match std::fs::symlink_metadata(&cache) {
        Ok(metadata)
            if metadata.is_dir()
                && !sceneworks_core::safe_path::is_link_or_reparse_point(&metadata) => {}
        Ok(_) => return Ok(0),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    }
    reclaim_references(data, config, durable_references(jobs, true)?)
}

fn durable_references(
    jobs: &JobsStore,
    include_terminal: bool,
) -> io::Result<Vec<(bool, Vec<Value>)>> {
    jobs.motion_caption_frame_references(include_terminal)
        .map_err(io::Error::other)?
        .into_iter()
        .map(|(terminal, paths)| {
            serde_json::from_str::<Vec<Value>>(&paths).map(|paths| (terminal, paths))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(io::Error::other)
}

pub(crate) fn spawn_terminal_motion_frame_cleanup(
    state: &AppState,
    jobs: &[JobSnapshot],
) -> Option<tokio::task::JoinHandle<()>> {
    let mut references: Vec<_> = jobs
        .iter()
        .filter_map(|job| {
            (job.job_type == JobType::PromptRefine
                && JobStatus::terminal_statuses().contains(&job.status.as_str())
                && job.payload.get("task").and_then(Value::as_str)
                    == Some(VIDEO_MOTION_DESCRIBE_TASK)
                && job
                    .payload
                    .get("catalogVideoCaption")
                    .is_some_and(Value::is_object))
            .then(|| job.payload.get("imagePaths").and_then(Value::as_array))
            .flatten()
            .map(|paths| (true, paths.clone()))
        })
        .collect();
    if references.is_empty() {
        return None;
    }
    let (data, config) = (
        state.settings.data_dir.clone(),
        state.settings.config_dir.clone(),
    );
    let jobs = state.jobs_store.clone();
    Some(tokio::task::spawn_blocking(move || {
        let result = durable_references(&jobs, false).and_then(|active| {
            references.extend(active);
            reclaim_references(&data, &config, references)
        });
        if let Err(error) = result {
            tracing::warn!(%error, "could not reclaim terminal motion-caption samples");
        }
    }))
}

pub(crate) async fn reclaim_terminal_motion_frames(state: &AppState, jobs: &[JobSnapshot]) {
    if let Some(cleanup) = spawn_terminal_motion_frame_cleanup(state, jobs) {
        if let Err(error) = cleanup.await {
            tracing::warn!(%error, "motion-caption cleanup worker failed");
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn terminal_motion_frames_stay_confined_and_respect_active_ownership() {
        let temporary = tempfile::tempdir().unwrap();
        let data = temporary.path().canonicalize().unwrap().join("data");
        let config = temporary.path().join("config");
        let cache = data.join(cache_relative_path());
        let active = cache.join("shot-active");
        let redirected = cache.join("shot-escape");
        let outside = temporary.path().join("outside");
        for directory in [&active, &outside, &config] {
            std::fs::create_dir_all(directory).unwrap();
        }
        std::os::unix::fs::symlink(&outside, &redirected).unwrap();
        for directory in [&active, &outside] {
            std::fs::write(directory.join("00.jpg"), b"first").unwrap();
            std::fs::write(directory.join("01.jpg"), b"second").unwrap();
        }
        let paths = |directory: &Path| {
            vec![
                json!(directory.join("00.jpg")),
                json!(directory.join("01.jpg")),
            ]
        };
        assert_eq!(
            reclaim_references(
                &data,
                &config,
                vec![
                    (true, paths(&outside)),
                    (true, paths(&redirected)),
                    (true, paths(&active)),
                    (false, paths(&active)),
                ]
            )
            .unwrap(),
            0
        );
        for directory in [&active, &outside] {
            assert_eq!(std::fs::read(directory.join("00.jpg")).unwrap(), b"first");
            assert_eq!(std::fs::read(directory.join("01.jpg")).unwrap(), b"second");
        }
        assert!(std::fs::symlink_metadata(&redirected).unwrap().is_symlink());
    }
}
