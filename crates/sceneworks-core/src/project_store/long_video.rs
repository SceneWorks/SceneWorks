//! Project-owned native checkpoints and bounded, unpublished review media.
use super::*;
use crate::file_lock::{is_contended, FileLock};
use std::fs::File;

pub const LONG_VIDEO_RUN_ID_KEY: &str = "longVideoRunId";
pub const LONG_VIDEO_REVISION_KEY: &str = "longVideoRevision";
const WORKSPACE_ROOT: &str = ".staging/long-video";
const WORKSPACE_LOCK: &str = ".workspace.lock";
const PREVIEW_PREFIX: &str = "preview-";

pub fn new_long_video_run_id() -> ProjectStoreResult<String> {
    random_hex(16)
}

fn is_run_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

fn preview_filename(job_id: &str, attempt_id: &str) -> ProjectStoreResult<String> {
    if !crate::ids::is_safe_id_with_max(job_id, 64)
        || !crate::ids::is_safe_id_with_max(attempt_id, 64)
    {
        return Err(ProjectStoreError::BadRequest(
            "Invalid long video review identity".to_owned(),
        ));
    }
    Ok(format!("{PREVIEW_PREFIX}{job_id}-{attempt_id}.mp4"))
}

#[derive(Debug)]
pub struct LongVideoWorkspace {
    path: PathBuf,
    _lock: FileLock,
}

impl LongVideoWorkspace {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn preview_path(&self, job_id: &str, attempt_id: &str) -> ProjectStoreResult<PathBuf> {
        confined_deletion_target(
            &self.path,
            &preview_filename(job_id, attempt_id)?,
            "Long video preview",
        )
    }

    /// Only the current attempt's review media is retained. Native checkpoint slots remain.
    pub fn clear_previews(&self) -> ProjectStoreResult<()> {
        for entry in fs::read_dir(&self.path)? {
            let entry = entry?;
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with(PREVIEW_PREFIX)
                && !entry.file_type()?.is_dir()
            {
                fs::remove_file(entry.path())?;
            }
        }
        Ok(())
    }
}

fn workspace_path(project_path: &Path, run_id: &str) -> ProjectStoreResult<PathBuf> {
    if !is_run_id(run_id) {
        return Err(ProjectStoreError::BadRequest(
            "Invalid long video workspace identity".to_owned(),
        ));
    }
    confined_deletion_target(
        project_path,
        &format!("{WORKSPACE_ROOT}/{run_id}"),
        "Long video workspace",
    )
}

fn open_preview_file(path: &Path) -> std::io::Result<File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || crate::safe_path::is_link_or_reparse_point(&metadata) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Preview must be a regular file",
        ));
    }
    Ok(file)
}

impl ProjectStore {
    /// Own this workspace across native rendering and preview publication. Namespace
    /// mutations serialize briefly so reclamation cannot split the per-workspace lock inode.
    pub fn lock_long_video_workspace(
        &self,
        project_id: &str,
        run_id: &str,
    ) -> ProjectStoreResult<LongVideoWorkspace> {
        let project_path = self.find_project_path(project_id)?;
        let root = confined_deletion_target(&project_path, WORKSPACE_ROOT, "Long video workspace")?;
        fs::create_dir_all(&root)?;
        let _namespace = FileLock::open_exclusive(&root.join(".lock"))?;
        let path = workspace_path(&project_path, run_id)?;
        fs::create_dir_all(&path)?;
        let lock = FileLock::try_open_exclusive(&path.join(WORKSPACE_LOCK)).map_err(|error| {
            if is_contended(&error) {
                ProjectStoreError::Conflict("This long video is already being rendered.".to_owned())
            } else {
                error.into()
            }
        })?;
        Ok(LongVideoWorkspace { path, _lock: lock })
    }

    /// Open the exact reviewed file, so concurrent cleanup cannot redirect the stream.
    pub fn open_long_video_preview(
        &self,
        project_id: &str,
        run_id: &str,
        job_id: &str,
        attempt_id: &str,
    ) -> ProjectStoreResult<File> {
        let project_path = self.find_project_path(project_id)?;
        let workspace = workspace_path(&project_path, run_id)?;
        let relative = preview_filename(job_id, attempt_id)?;
        let unavailable = || {
            ProjectStoreError::NotFound("This long video review preview is unavailable.".to_owned())
        };
        if !workspace.is_dir() {
            return Err(unavailable());
        }
        let path = confined_deletion_target(&workspace, &relative, "Long video preview")
            .map_err(|_| unavailable())?;
        let file = open_preview_file(&path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                unavailable()
            } else {
                error.into()
            }
        })?;
        if file.metadata()?.len() == 0 {
            return Err(unavailable());
        }
        Ok(file)
    }

    /// Reclaim workspace trees only after the caller rechecks their durable job ownership.
    pub fn reclaim_long_video_workspaces(
        &self,
        project_id: &str,
        mut keep: impl FnMut(&str) -> bool,
    ) -> ProjectStoreResult<usize> {
        let project_path = self.find_project_path(project_id)?;
        let root = confined_deletion_target(&project_path, WORKSPACE_ROOT, "Long video workspace")?;
        if !root.exists() {
            return Ok(0);
        }
        let mut removed = 0;
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            let id = entry.file_name();
            let Some(id) = id.to_str().filter(|id| is_run_id(id)) else {
                continue;
            };
            let kind = entry.file_type()?;
            if !kind.is_dir() || crate::safe_path::is_link_or_reparse_point(&entry.metadata()?) {
                continue;
            }
            removed += usize::from(reclaim_workspace(&project_path, &root, id, &mut keep)?);
        }
        Ok(removed)
    }

    pub fn reclaim_completed_long_video_workspace(
        &self,
        project_id: &str,
        run_id: &str,
    ) -> ProjectStoreResult<bool> {
        let project_path = self.find_project_path(project_id)?;
        let root = confined_deletion_target(&project_path, WORKSPACE_ROOT, "Long video workspace")?;
        if !root.exists() {
            return Ok(false);
        }
        reclaim_workspace(&project_path, &root, run_id, &mut |_| false)
    }
}

fn reclaim_workspace(
    project_path: &Path,
    root: &Path,
    run_id: &str,
    keep: &mut impl FnMut(&str) -> bool,
) -> ProjectStoreResult<bool> {
    let _namespace = FileLock::open_exclusive(&root.join(".lock"))?;
    let path = workspace_path(project_path, run_id)?;
    if !path.is_dir() {
        return Ok(false);
    }
    let lock = match FileLock::try_open_exclusive(&path.join(WORKSPACE_LOCK)) {
        Ok(lock) => lock,
        Err(error) if is_contended(&error) => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    if keep(run_id) {
        return Ok(false);
    }
    // The namespace lock holds across release and deletion, including on Windows.
    drop(lock);
    fs::remove_dir_all(path)?;
    Ok(true)
}

// The staged publisher already owns file integrity and attempt authentication. Guard the
// continuous protocol here so early progress cannot publish an asset or claim a final clock.
pub(crate) fn validate_long_video_progress(
    job: &crate::contracts::JobSnapshot,
    status: &crate::contracts::JobStatus,
    result: Option<&crate::contracts::JsonObject>,
) -> Result<(), String> {
    use crate::contracts::JobStatus;
    use crate::options::video_windows::video_windows_options;

    if !job.payload.contains_key(LONG_VIDEO_RUN_ID_KEY) {
        return Ok(());
    }
    let report = result.and_then(|result| result.get("longVideo"));
    let number = |key| {
        report
            .and_then(|value| value.get(key))
            .and_then(Value::as_u64)
    };
    let report_status = report
        .and_then(|value| value.get("status"))
        .and_then(Value::as_str);
    let writes = result.and_then(|result| result.get("assetWrites"));
    let completed = status == &JobStatus::Completed;
    if !completed
        && result.is_some_and(|result| {
            ["assetWrites", "assetIds", "assets", "renderPath"]
                .into_iter()
                .any(|key| result.contains_key(key))
        })
    {
        return Err(
            "Continuous video can publish media only when rendering is complete.".to_owned(),
        );
    }
    if !completed && report_status != Some("paused") {
        return if report_status == Some("complete") {
            Err("Continuous video output needs the completed job status.".to_owned())
        } else {
            Ok(())
        };
    }
    let Some(options) = video_windows_options(
        &job.payload,
        job.payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        job.payload
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("text_to_video"),
    )?
    else {
        return Err("Continuous video has no authored window settings.".to_owned());
    };
    if report_status == Some("paused") {
        let expects_pause =
            options.pause_after_window.is_some() || options.pause_after_blend_step.is_some();
        let expected_preview = if options.preview_on_pause {
            options.pause_after_window.map(u64::from)
        } else {
            None
        };
        if status != &JobStatus::Interrupted
            || job.cancel_requested
            || !expects_pause
            || number("previewWindow") != expected_preview
            || number("windowCount") != Some(u64::from(options.window_count()))
        {
            return Err("Continuous video review does not match the authorized pause.".to_owned());
        }
        return Ok(());
    }

    let invalid_movie =
        || "Continuous video needs one staged movie with the exact authorized duration.".to_owned();
    let Some([movie]) = writes.and_then(Value::as_array).map(Vec::as_slice) else {
        return Err(invalid_movie());
    };
    let set_id = result
        .and_then(|result| result.get("generationSetId"))
        .and_then(Value::as_str)
        .ok_or_else(&invalid_movie)?;
    super::media::generated_movie_path(movie, set_id).map_err(|_| invalid_movie())?;
    let frames = Some(u64::from(options.total_frames));
    if report_status != Some("complete")
        || options.pause_after_window.is_some()
        || options.pause_after_blend_step.is_some()
        || number("windowCount") != Some(u64::from(options.window_count()))
        || number("frameCount") != frames
        || number("audioSampleCount") != Some(options.output_audio_sample_frames())
        || movie.get("encodedFrameCount").and_then(Value::as_u64) != frames
        || movie.get("encodedFps").and_then(Value::as_f64) != Some(f64::from(options.fps))
        || movie.get("hasAudio").and_then(Value::as_bool) != Some(options.audio_enabled)
        || movie.get("type").and_then(Value::as_str) != Some("video")
        || !movie
            .get("assetId")
            .and_then(Value::as_str)
            .is_some_and(is_safe_id)
        || !movie
            .get("byteSize")
            .and_then(Value::as_u64)
            .is_some_and(|size| size > 0)
        || !movie
            .get(crate::attempt_staging::STAGED_MEDIA_PATH_KEY)
            .is_some_and(Value::is_string)
    {
        return Err(invalid_movie());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_video_workspace_reclaims_only_unowned_runs() {
        let data = tempfile::tempdir().unwrap();
        let store = ProjectStore::new(data.path(), "test");
        let project = store.create_project("Long video workspace").unwrap();
        let active = new_long_video_run_id().unwrap();
        let review = new_long_video_run_id().unwrap();
        let orphan = new_long_video_run_id().unwrap();
        let active_guard = store
            .lock_long_video_workspace(&project.id, &active)
            .unwrap();
        let reviewed = store
            .lock_long_video_workspace(&project.id, &review)
            .unwrap();
        let preview = reviewed.preview_path("job", "attempt").unwrap();
        fs::write(&preview, b"review video").unwrap();
        fs::write(reviewed.path().join("native-checkpoint.bin"), b"checkpoint").unwrap();
        let orphaned = store
            .lock_long_video_workspace(&project.id, &orphan)
            .unwrap();
        let orphan_path = orphaned.path().to_owned();
        drop(orphaned);
        drop(reviewed);
        assert!(matches!(
            store.lock_long_video_workspace(&project.id, &active),
            Err(ProjectStoreError::Conflict(_))
        ));
        assert_eq!(
            store
                .reclaim_long_video_workspaces(&project.id, |id| id == review)
                .unwrap(),
            1
        );
        assert!(!orphan_path.exists());
        assert!(active_guard.path().exists());
        assert!(preview.is_file());
        let reviewed = store
            .lock_long_video_workspace(&project.id, &review)
            .unwrap();
        reviewed.clear_previews().unwrap();
        assert!(!preview.exists());
        assert!(reviewed.path().join("native-checkpoint.bin").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn long_video_workspace_refuses_aliased_paths() {
        use std::os::unix::fs::symlink;

        let data = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let store = ProjectStore::new(data.path(), "test");
        let project = store.create_project("Long video path check").unwrap();
        let run = new_long_video_run_id().unwrap();
        let work = store.lock_long_video_workspace(&project.id, &run).unwrap();
        let preview = work.preview_path("job", "attempt").unwrap();
        let external_file = outside.path().join("foreign.mp4");
        fs::write(&external_file, b"outside project").unwrap();
        symlink(&external_file, &preview).unwrap();
        assert!(store
            .open_long_video_preview(&project.id, &run, "job", "attempt")
            .is_err());
        let linked_workspace = work.path().with_file_name("a".repeat(32));
        symlink(outside.path(), &linked_workspace).unwrap();
        assert!(store
            .lock_long_video_workspace(&project.id, &"a".repeat(32))
            .is_err());
        assert_eq!(
            store
                .reclaim_long_video_workspaces(&project.id, |_| false)
                .unwrap(),
            0
        );
        assert_eq!(fs::read(&external_file).unwrap(), b"outside project");
    }
}
