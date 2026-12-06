//! Pure host Hugging Face snapshot resolution, superseded-revision materialization,
//! renamed-repository single-file resolution, and convert-source readiness checks.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::hf_home::{
    huggingface_hub_cache_dir, huggingface_repo_cache_path, model_source_library,
};
use crate::hf_repo_renames::{
    exact_huggingface_repo_rename, validate_exact_huggingface_repo_rename_snapshot,
    HuggingFaceRepoRename,
};
use crate::hf_revision_supersessions::{
    exact_huggingface_revision_supersession, validate_superseded_legacy_snapshot,
    validate_superseding_current_snapshot, AddedRevisionFile, HuggingFaceRevisionSupersession,
};
use crate::model_artifacts::{validate_immutable_revision, ModelArtifactResolver};
use crate::training_paths::safe_join;

/// Resolve the local Hugging Face snapshot directory for a cached repo (the dir that
/// actually holds the checkpoint files). Prefers the commit referenced by `refs/main`,
/// else the snapshot directory with the most files.
pub fn huggingface_snapshot_dir(data_dir: &Path, repo: &str) -> Option<PathBuf> {
    let dir = resolve_huggingface_snapshot_dir(data_dir, repo)?;
    #[cfg(windows)]
    materialize_snapshot_hardlinks(&dir);
    Some(dir)
}

/// Whether `revision` is an immutable pin (F-029) rather than a mutable branch name like `main`.
pub fn is_pinned_hf_revision(revision: &str) -> bool {
    validate_immutable_revision(revision).is_ok()
}

/// The outcome of [`convert_source_state`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertSourceState {
    /// The declared source file is on disk; the worker will find it.
    Ready,
    /// The repo has no materialized snapshot in the HF cache at all.
    RepoNotCached,
    /// The snapshot exists but this variant's source file has not landed yet.
    FileMissing,
}

/// Whether a convert job's declared source file is already materialized in the HF cache.
pub fn convert_source_state(data_dir: &Path, repo: &str, source_file: &str) -> ConvertSourceState {
    let Some(snapshot) = huggingface_snapshot_dir(data_dir, repo) else {
        return ConvertSourceState::RepoNotCached;
    };
    match safe_join(&snapshot, source_file) {
        Ok(path) if path.is_file() => ConvertSourceState::Ready,
        _ => ConvertSourceState::FileMissing,
    }
}

/// Resolve the local HF snapshot dir for a repo pinned to an exact commit (`snapshots/<revision>/`).
pub fn huggingface_pinned_snapshot_dir(
    data_dir: &Path,
    repo: &str,
    revision: &str,
) -> Option<PathBuf> {
    let resolver = ModelArtifactResolver::new(model_source_library(data_dir));
    let (_, dir) = resolver
        .discover_source_snapshot(repo, Some(revision))
        .ok()?;
    #[cfg(windows)]
    materialize_snapshot_hardlinks(&dir);
    Some(dir)
}

/// Resolve the exact pinned snapshot for a tier row, first materializing it cache-only from an
/// exact superseded revision when `hf_revision_supersessions` declares one for this row.
pub fn huggingface_pinned_tier_snapshot_dir(
    data_dir: &Path,
    repo: &str,
    revision: &str,
    files: &[String],
) -> Option<PathBuf> {
    if let Some(supersession) = exact_huggingface_revision_supersession(repo, revision, files) {
        let _ = materialize_superseded_hf_revision(data_dir, supersession);
    }
    huggingface_pinned_snapshot_dir(data_dir, repo, revision)
}

pub fn resolve_renamed_hf_single_file(
    data_dir: &Path,
    repo: &str,
    revision: &str,
    files: &[String],
) -> Option<PathBuf> {
    resolve_renamed_hf_single_file_using(data_dir, repo, revision, files, |source, destination| {
        std::fs::hard_link(source, destination)
    })
}

fn ensure_confined_subdirectory(canonical_root: &Path, relative: &Path) -> Option<PathBuf> {
    let mut current = canonical_root.to_path_buf();
    for component in relative.components() {
        let std::path::Component::Normal(component) = component else {
            return None;
        };
        let next = current.join(component);
        match std::fs::symlink_metadata(&next) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match std::fs::create_dir(&next) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(_) => return None,
                }
            }
            Err(_) => return None,
        }
        let canonical_next = std::fs::canonicalize(&next).ok()?;
        if !canonical_next.is_dir() || !canonical_next.starts_with(canonical_root) {
            return None;
        }
        current = canonical_next;
    }
    Some(current)
}

pub fn resolve_renamed_hf_single_file_using(
    data_dir: &Path,
    repo: &str,
    revision: &str,
    files: &[String],
    hard_link: impl Fn(&Path, &Path) -> std::io::Result<()>,
) -> Option<PathBuf> {
    let rename = exact_huggingface_repo_rename(repo, revision, files)?;
    let [file] = rename.files else {
        return None;
    };
    let hub_cache_root = huggingface_hub_cache_dir(data_dir);

    if let Some(source) = confined_renamed_hf_single_file(data_dir, rename.current_repo, rename) {
        return Some(source);
    }

    let legacy_repo_dir = huggingface_repo_cache_path(data_dir, rename.legacy_repo)?;
    let legacy_snapshot = safe_join(&legacy_repo_dir.join("snapshots"), revision).ok()?;
    let (_legacy_snapshot, sources) = validate_exact_huggingface_repo_rename_snapshot(
        &hub_cache_root,
        &legacy_repo_dir,
        &legacy_snapshot,
        rename,
    )?;
    let [legacy_source] = sources.as_slice() else {
        return None;
    };
    let legacy_source = legacy_source.to_path_buf();

    let current_source = (|| {
        std::fs::create_dir_all(&hub_cache_root).ok()?;
        let canonical_hub_root = std::fs::canonicalize(&hub_cache_root).ok()?;
        let current_repo_dir = huggingface_repo_cache_path(data_dir, repo)?;
        std::fs::create_dir_all(&current_repo_dir).ok()?;
        let canonical_current_root = std::fs::canonicalize(&current_repo_dir).ok()?;
        if !canonical_current_root.starts_with(&canonical_hub_root) {
            return None;
        }
        let current_snapshot = ensure_confined_subdirectory(
            &canonical_current_root,
            &Path::new("snapshots").join(revision),
        )?;

        let relative = Path::new(file);
        let relative_parent = relative.parent()?;
        let canonical_parent = ensure_confined_subdirectory(&current_snapshot, relative_parent)?;
        let destination = canonical_parent.join(relative.file_name()?);
        match std::fs::symlink_metadata(&destination) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match hard_link(&legacy_source, &destination) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(_) => return None,
                }
            }
            Err(_) => return None,
        }
        confined_renamed_hf_single_file(data_dir, rename.current_repo, rename)
    })();

    if let Some(current_source) = current_source {
        tracing::info!(
            event = "hf_renamed_repo_cache_relinked",
            legacy_repo = rename.legacy_repo,
            repo,
            revision,
            source = %current_source.display(),
            "re-linked a renamed Hugging Face repository file from the existing cache"
        );
        Some(current_source)
    } else {
        tracing::info!(
            event = "hf_renamed_repo_cache_legacy_fallback",
            legacy_repo = rename.legacy_repo,
            repo,
            revision,
            source = %legacy_source.display(),
            "using the validated plain legacy Hugging Face file because canonical cache materialization is unavailable"
        );
        Some(legacy_source)
    }
}

fn confined_renamed_hf_single_file(
    data_dir: &Path,
    repo: &str,
    rename: &HuggingFaceRepoRename,
) -> Option<PathBuf> {
    let [_file] = rename.files else {
        return None;
    };
    let repo_root = huggingface_repo_cache_path(data_dir, repo)?;
    let snapshot = safe_join(&repo_root.join("snapshots"), rename.revision).ok()?;
    validate_exact_huggingface_repo_rename_snapshot(
        &huggingface_hub_cache_dir(data_dir),
        &repo_root,
        &snapshot,
        rename,
    )
    .and_then(|(_, sources)| match sources.as_slice() {
        [source] => Some(source.to_path_buf()),
        _ => None,
    })
}

pub fn materialize_superseded_hf_revision(
    data_dir: &Path,
    supersession: &HuggingFaceRevisionSupersession,
) -> Option<PathBuf> {
    let hub_cache_root = huggingface_hub_cache_dir(data_dir);
    let repo_root = huggingface_repo_cache_path(data_dir, supersession.repo)?;
    let snapshots = repo_root.join("snapshots");
    let current_snapshot = safe_join(&snapshots, supersession.current_revision).ok()?;
    if let Some(snapshot) = validate_superseding_current_snapshot(
        &hub_cache_root,
        &repo_root,
        &current_snapshot,
        supersession,
    ) {
        return Some(snapshot);
    }
    let legacy_snapshot = safe_join(&snapshots, supersession.legacy_revision).ok()?;
    if !legacy_snapshot.is_dir() {
        return None;
    }
    let Some((_, sources)) = validate_superseded_legacy_snapshot(
        &hub_cache_root,
        &repo_root,
        &legacy_snapshot,
        supersession,
    ) else {
        tracing::info!(
            event = "hf_superseded_revision_cache_refused",
            repo = supersession.repo,
            legacy_revision = supersession.legacy_revision,
            revision = supersession.current_revision,
            files = ?supersession.files,
            "the superseded snapshot does not hold the complete carried tier; leaving the cache untouched"
        );
        return None;
    };

    let materialized = (|| {
        let canonical_hub_root = std::fs::canonicalize(&hub_cache_root).ok()?;
        let canonical_root = std::fs::canonicalize(&repo_root).ok()?;
        if !canonical_root.starts_with(&canonical_hub_root) {
            return None;
        }
        let current = ensure_confined_subdirectory(
            &canonical_root,
            &Path::new("snapshots").join(supersession.current_revision),
        )?;
        for (file, source) in supersession.carried.iter().zip(&sources) {
            link_superseded_snapshot_entry(&canonical_root, &current, file.path, source)?;
        }
        for added in supersession.added {
            let blobs = ensure_confined_subdirectory(&canonical_root, Path::new("blobs"))?;
            let blob = write_declared_blob(&blobs, added)?;
            link_superseded_snapshot_entry(&canonical_root, &current, added.path, &blob)?;
        }
        validate_superseding_current_snapshot(
            &hub_cache_root,
            &repo_root,
            &current_snapshot,
            supersession,
        )
    })();
    match &materialized {
        Some(snapshot) => tracing::info!(
            event = "hf_superseded_revision_cache_relinked",
            repo = supersession.repo,
            legacy_revision = supersession.legacy_revision,
            revision = supersession.current_revision,
            files = ?supersession.files,
            snapshot = %snapshot.display(),
            "materialized a superseding Hugging Face revision from the existing cache"
        ),
        None => tracing::info!(
            event = "hf_superseded_revision_cache_unavailable",
            repo = supersession.repo,
            legacy_revision = supersession.legacy_revision,
            revision = supersession.current_revision,
            files = ?supersession.files,
            "could not materialize the superseding Hugging Face revision from the existing cache"
        ),
    }
    materialized
}

fn link_superseded_snapshot_entry(
    canonical_root: &Path,
    snapshot: &Path,
    relative: &str,
    source: &Path,
) -> Option<()> {
    let relative = Path::new(relative);
    let parent = ensure_confined_subdirectory(snapshot, relative.parent()?)?;
    let destination = parent.join(relative.file_name()?);
    match std::fs::symlink_metadata(&destination) {
        Ok(_) => return Some(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return None,
    }
    let linked = match source.strip_prefix(canonical_root.join("blobs")) {
        #[cfg(unix)]
        Ok(blob) => {
            let depth = parent
                .strip_prefix(canonical_root)
                .ok()?
                .components()
                .count();
            let mut target = PathBuf::new();
            for _ in 0..depth {
                target.push("..");
            }
            target.push("blobs");
            target.push(blob);
            std::os::unix::fs::symlink(&target, &destination)
        }
        _ => std::fs::hard_link(source, &destination),
    };
    match linked {
        Ok(()) => Some(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Some(()),
        Err(_) => None,
    }
}

fn write_declared_blob(blobs: &Path, added: &AddedRevisionFile) -> Option<PathBuf> {
    if format!("{:x}", Sha256::digest(added.contents)) != added.sha256 {
        return None;
    }
    let blob = safe_join(blobs, added.blob).ok()?;
    match std::fs::symlink_metadata(&blob) {
        Ok(metadata) => {
            return (metadata.is_file() && std::fs::read(&blob).ok()? == added.contents)
                .then_some(blob);
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return None,
    }
    let temporary = blobs.join(format!(
        "{}.sceneworks-{}.incomplete",
        added.blob,
        std::process::id()
    ));
    std::fs::write(&temporary, added.contents).ok()?;
    if std::fs::rename(&temporary, &blob).is_err() {
        let _ = std::fs::remove_file(&temporary);
        return (std::fs::read(&blob).ok()? == added.contents).then_some(blob);
    }
    Some(blob)
}

pub fn resolve_huggingface_snapshot_dir(data_dir: &Path, repo: &str) -> Option<PathBuf> {
    let resolver = ModelArtifactResolver::new(model_source_library(data_dir));
    let repo_dir = resolver.source_library().repository_root(repo).ok()?;
    let snapshots = repo_dir.join("snapshots");
    if let Ok(rev) = std::fs::read_to_string(repo_dir.join("refs").join("main")) {
        let revision = rev.trim();
        let candidate = snapshots.join(revision);
        if snapshot_has_any_file(&candidate) {
            return resolver
                .source_library()
                .discover_installed_snapshot_path(repo, revision)
                .ok();
        }
    }
    let from_source_library = std::fs::read_dir(&snapshots)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .map(|path| (snapshot_file_count(&path), path))
        .filter(|(count, _)| *count > 0)
        .max_by_key(|(count, _)| *count)
        .and_then(|(_, path)| {
            let revision = path.file_name()?.to_str()?;
            resolver
                .source_library()
                .discover_installed_snapshot_path(repo, revision)
                .ok()
        });
    if from_source_library.is_some() {
        return from_source_library;
    }
    resolver
        .discover_source_snapshot(repo, None)
        .ok()
        .map(|(_, path)| path)
}

pub fn snapshot_tree_contains(dir: &Path, predicate: &impl Fn(&Path) -> bool) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        match entry.file_type() {
            Ok(file_type) if file_type.is_dir() => {
                if snapshot_tree_contains(&path, predicate) {
                    return true;
                }
            }
            Ok(_) if predicate(&path) => return true,
            Ok(_) | Err(_) => {}
        }
    }
    false
}

pub fn snapshot_has_any_file(dir: &Path) -> bool {
    snapshot_tree_contains(dir, &|_| true)
}

pub fn snapshot_file_count(dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut count = 0;
    for entry in entries.flatten() {
        match entry.file_type() {
            Ok(file_type) if file_type.is_dir() => count += snapshot_file_count(&entry.path()),
            Ok(_) => count += 1,
            Err(_) => {}
        }
    }
    count
}

#[cfg(any(windows, test, feature = "test-support"))]
pub fn materialize_snapshot_hardlinks(dir: &Path) {
    fn repair(dir: &Path) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if file_type.is_symlink() {
                relink_to_blob(&path);
            } else if file_type.is_dir() {
                repair(&path);
            }
        }
    }
    repair(dir);
}

#[cfg(any(windows, test, feature = "test-support"))]
fn relink_to_blob(link: &Path) {
    let Ok(target) = std::fs::read_link(link) else {
        return;
    };
    let Some(parent) = link.parent() else {
        return;
    };
    let Ok(blob) = std::fs::canonicalize(parent.join(target)) else {
        return;
    };
    let staged_name = format!(".relink-{}", uuid::Uuid::new_v4().simple());
    let replace = |staged: PathBuf, stage: &dyn Fn(&Path) -> std::io::Result<()>| {
        let replaced = stage(&staged).and_then(|()| std::fs::rename(&staged, link));
        let _ = std::fs::remove_file(&staged);
        replaced.is_ok()
    };
    if replace(blob.with_file_name(&staged_name), &|staged| {
        std::fs::hard_link(&blob, staged)
    }) {
        return;
    }
    if !std::fs::symlink_metadata(link).is_ok_and(|entry| entry.file_type().is_symlink()) {
        return;
    }
    replace(parent.join(&staged_name), &|staged| {
        std::fs::copy(&blob, staged).map(|_| ())
    });
}
