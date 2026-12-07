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

struct FrameReference {
    job_id: String,
    terminal: bool,
    frames: Vec<Value>,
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
                match directory.remove_file(&file) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    match root.remove_empty_directory(name, &directory) {
        // Only the declared JPEGs belong to this job, even if somebody added other files.
        Err(error) if error.kind() == io::ErrorKind::DirectoryNotEmpty => Ok(()),
        result => result,
    }
}

fn reclaim_references(
    cache: &Path,
    root: &CatalogDirectory,
    config: &Path,
    references: &[FrameReference],
) -> io::Result<BTreeSet<String>> {
    let mut active = BTreeSet::new();
    let mut finished = BTreeMap::new();
    for reference in references {
        if reference.terminal {
            if let Some(shot) = owned_shot(cache, &reference.frames) {
                finished.insert(shot, reference.frames.len());
            }
        } else {
            active.extend(
                reference
                    .frames
                    .iter()
                    .filter_map(|frame| shot_name(cache, frame)),
            );
        }
    }
    finished.retain(|shot, _| !active.contains(shot));
    if finished.is_empty() {
        return Ok(BTreeSet::new());
    }
    let _locations = crate::catalogs::CATALOG_LOCATIONS.read();
    crate::catalogs::validate_catalog_output_path(&CatalogRegistry::new(config), cache)
        .map_err(io::Error::other)?;
    let mut verified = BTreeSet::new();
    for (shot, count) in finished {
        match reclaim_shot(root, shot, count) {
            Ok(()) => {
                verified.insert(shot.to_owned());
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                verified.insert(shot.to_owned());
            }
            Err(error) => tracing::warn!(%shot, %error, "could not reclaim motion-caption samples"),
        }
    }
    Ok(verified)
}

fn open_frame_cache(data: &Path) -> io::Result<Option<(PathBuf, CatalogDirectory)>> {
    let data = canonical_source_directory(data)?;
    let relative = cache_relative_path();
    let cache = data.join(&relative);
    match CatalogDirectory::open(&data)?.directory(&relative, false) {
        Ok(directory) => Ok(Some((cache, directory))),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Reclaim recorded terminal samples before startup retention can discard their ownership rows.
pub(crate) fn reclaim_motion_frames_on_startup(
    data: &Path,
    config: &Path,
    jobs: &JobsStore,
) -> io::Result<Vec<String>> {
    let Some((cache, mut directory)) = open_frame_cache(data)? else {
        return Ok(Vec::new());
    };
    let mut references = durable_references(jobs, true)?;
    if !references.iter().any(|reference| reference.terminal) {
        return Ok(Vec::new());
    }
    let present = directory
        .entries()?
        .into_iter()
        .map(|(name, _)| name)
        .collect::<BTreeSet<_>>();
    references.retain(|reference| {
        !reference.terminal
            || owned_shot(&cache, &reference.frames)
                .is_some_and(|name| present.contains(std::ffi::OsStr::new(name)))
    });
    let verified = match reclaim_references(&cache, &directory, config, &references) {
        Ok(verified) => verified,
        Err(error) => {
            tracing::warn!(%error, "motion-caption cleanup deferred; keeping cache ownership records");
            BTreeSet::new()
        }
    };
    Ok(references
        .into_iter()
        .filter(|reference| {
            reference.terminal
                && owned_shot(&cache, &reference.frames)
                    .is_some_and(|name| !verified.contains(name))
        })
        .map(|reference| reference.job_id)
        .collect())
}

fn durable_references(jobs: &JobsStore, include_terminal: bool) -> io::Result<Vec<FrameReference>> {
    jobs.motion_caption_frame_references(include_terminal)
        .map_err(io::Error::other)?
        .into_iter()
        .map(|(job_id, terminal, paths)| {
            serde_json::from_str::<Vec<Value>>(&paths).map(|frames| FrameReference {
                job_id,
                terminal,
                frames,
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(io::Error::other)
}

pub(crate) fn spawn_terminal_motion_frame_cleanup(
    state: &AppState,
    jobs: &[JobSnapshot],
) -> Option<tokio::task::JoinHandle<()>> {
    let references = terminal_references(jobs);
    if references.is_empty() {
        return None;
    }
    let (data, config) = (
        state.settings.data_dir.clone(),
        state.settings.config_dir.clone(),
    );
    let jobs = state.jobs_store.clone();
    Some(tokio::task::spawn_blocking(move || {
        if let Err(error) = reclaim_terminal_references(&data, &config, &jobs, references) {
            tracing::warn!(%error, "could not reclaim terminal motion-caption samples");
        }
    }))
}

/// Reclaim only the terminal jobs produced by generic startup recovery, after its commit.
pub(crate) fn reclaim_newly_interrupted_motion_frames(
    data: &Path,
    config: &Path,
    jobs: &JobsStore,
    recovered: &[JobSnapshot],
) -> io::Result<usize> {
    reclaim_terminal_references(data, config, jobs, terminal_references(recovered))
}

fn terminal_references(jobs: &[JobSnapshot]) -> Vec<FrameReference> {
    jobs.iter()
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
            .map(|paths| FrameReference {
                job_id: job.id.clone(),
                terminal: true,
                frames: paths.clone(),
            })
        })
        .collect()
}

fn reclaim_terminal_references(
    data: &Path,
    config: &Path,
    jobs: &JobsStore,
    mut references: Vec<FrameReference>,
) -> io::Result<usize> {
    if references.is_empty() {
        return Ok(0);
    }
    let Some((cache, directory)) = open_frame_cache(data)? else {
        return Ok(0);
    };
    references.extend(durable_references(jobs, false)?);
    Ok(reclaim_references(&cache, &directory, config, &references)?.len())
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
        let reference = |terminal: bool, directory: &Path| FrameReference {
            job_id: "job".to_owned(),
            terminal,
            frames: vec![
                json!(directory.join("00.jpg")),
                json!(directory.join("01.jpg")),
            ],
        };
        let (_, directory) = open_frame_cache(&data).unwrap().unwrap();
        assert_eq!(
            reclaim_references(
                &cache,
                &directory,
                &config,
                &[
                    reference(true, &outside),
                    reference(true, &redirected),
                    reference(true, &active),
                    reference(false, &active),
                ]
            )
            .unwrap()
            .len(),
            0
        );
        for directory in [&active, &outside] {
            assert_eq!(std::fs::read(directory.join("00.jpg")).unwrap(), b"first");
            assert_eq!(std::fs::read(directory.join("01.jpg")).unwrap(), b"second");
        }
        assert!(std::fs::symlink_metadata(&redirected).unwrap().is_symlink());
    }
}
