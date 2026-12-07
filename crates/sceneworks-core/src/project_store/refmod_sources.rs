//! ProjectStore reads behind RefMod creation inputs (SW-6057): a training dataset's item files and a
//! confined project folder listing. Both stay inside the project directory; a folder entry is
//! served afterwards only through [`ProjectStore::project_file`], so the public-file rules apply.

use super::*;

/// Most directory entries a RefMod folder listing reads before refusing the folder.
pub const MAX_PROJECT_FOLDER_ENTRIES: usize = 10_000;

/// One top-level entry of a project folder (name only; never a path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectFolderEntry {
    pub name: String,
    /// A regular file. Directories, symlinks and other entries are `false`.
    pub is_file: bool,
}

/// One training-dataset item's file, or why it cannot be served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingDatasetItemFile {
    pub item_id: String,
    pub display_name: String,
    pub asset_id: Option<String>,
    pub path: Result<PathBuf, String>,
    /// The item's stored subject mask from the dataset editor (an all-black mask is `Empty`).
    pub subject_mask: crate::training_subject_masks::SubjectMaskLookup,
}

/// An item's subject mask: the stored file for its current content hash, `Empty` when the index
/// marks it all black (no subject found), else `Missing`.
fn subject_mask(
    root: &Path,
    index: &crate::training_subject_masks::DatasetSubjectMasks,
    item: &crate::training::TrainingDatasetItem,
) -> crate::training_subject_masks::SubjectMaskLookup {
    use crate::training_subject_masks::{resolve_subject_mask_path, SubjectMaskLookup};
    match resolve_subject_mask_path(root, item) {
        None => SubjectMaskLookup::Missing,
        Some(path) => {
            let empty = item
                .content_hash
                .as_deref()
                .and_then(|hash| index.masks.get(hash))
                .is_some_and(|record| record.empty);
            if empty {
                SubjectMaskLookup::Empty
            } else {
                SubjectMaskLookup::Present(path)
            }
        }
    }
}

impl ProjectStore {
    /// Read-only asset view of a saved dataset item. It uses the dataset's current
    /// file (including saved edits), without creating an upload or a catalog row.
    /// Mutations still require a real asset sidecar and cannot delete dataset media.
    pub(super) fn dataset_source_asset(
        &self,
        project_id: &str,
        asset_id: &str,
        source: &str,
    ) -> ProjectStoreResult<Value> {
        let (dataset_id, item_id) = source
            .split_once(':')
            .filter(|(dataset, item)| is_safe_id(dataset) && is_safe_id(item))
            .ok_or_else(|| ProjectStoreError::BadRequest("Invalid dataset source id".into()))?;
        let project_path = self.find_project_path(project_id)?;
        let dataset =
            TrainingDatasetStore::new(project_path.clone()).get_dataset(project_id, dataset_id)?;
        let item = dataset
            .items
            .iter()
            .find(|item| item.id == item_id)
            .ok_or_else(|| ProjectStoreError::NotFound("Dataset source item not found".into()))?;
        let path = crate::training_store::dataset_item_path(&project_path, &dataset, item)?;
        let relative = relative_string(&project_path, &path)?;
        // Apply the same public-media and confinement rules as every project file.
        self.project_file(project_id, &relative)?;
        let mime = guess_mime_from_filename(&item.path)
            .unwrap_or_else(|| "application/octet-stream".into());
        let media_type = if mime.starts_with("video/") {
            "video"
        } else if mime.starts_with("audio/") {
            "audio"
        } else {
            "image"
        };
        // Dataset image edits size their output from these values, so measure the saved file
        // (header-only) rather than trusting manifest dimensions a caller may have supplied.
        let (width, height) = match (media_type == "image")
            .then(|| crate::media_convert::image_dimensions(&path))
            .flatten()
        {
            Some((width, height)) => (Some(width), Some(height)),
            None => (item.width, item.height),
        };
        Ok(json!({
            "schemaVersion": 1, "id": asset_id, "projectId": project_id,
            "origin": "dataset_source", "datasetOwned": true,
            "type": media_type, "displayName": item.display_name,
            "createdAt": item.added_at, "updatedAt": dataset.updated_at,
            "file": { "path": relative, "mimeType": mime,
                "width": width, "height": height },
            "status": { "favorite": false, "rejected": false, "trashed": false },
        }))
    }

    /// The items of a project training dataset, in dataset order, each with its confined file.
    pub fn training_dataset_item_files(
        &self,
        project_id: &str,
        dataset_id: &str,
    ) -> ProjectStoreResult<Vec<TrainingDatasetItemFile>> {
        if !is_safe_id(dataset_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid training dataset id".to_owned(),
            ));
        }
        let project_path = self.find_project_path(project_id)?;
        let dataset =
            TrainingDatasetStore::new(project_path.clone()).get_dataset(project_id, dataset_id)?;
        let root = crate::training_store::dataset_root(&project_path, dataset_id);
        let index = crate::training_subject_masks::read_subject_mask_index_at(&root)?;
        Ok(dataset
            .items
            .iter()
            .map(|item| TrainingDatasetItemFile {
                item_id: item.id.clone(),
                display_name: if item.display_name.trim().is_empty() {
                    item.id.clone()
                } else {
                    item.display_name.clone()
                },
                asset_id: item.asset_id.clone(),
                path: crate::training_store::dataset_item_path(&project_path, &dataset, item)
                    .map_err(|error| error.to_string()),
                subject_mask: subject_mask(&root, &index, item),
            })
            .collect())
    }

    /// The top-level entries of a project-relative folder. The folder must resolve inside the
    /// project (no `..`, no absolute path, no hidden component, no symlink escape); entries are
    /// read with `symlink_metadata`, so a symlink is never reported as a file.
    pub fn list_project_folder(
        &self,
        project_id: &str,
        relative_dir: &str,
    ) -> ProjectStoreResult<Vec<ProjectFolderEntry>> {
        let relative = relative_dir.trim().trim_end_matches(['/', '\\']);
        if relative.is_empty()
            || !is_safe_relative_path(relative)
            || relative
                .split(['/', '\\'])
                .any(|part| part.starts_with('.'))
        {
            return Err(ProjectStoreError::BadRequest(
                "Invalid project folder path".to_owned(),
            ));
        }
        // Only the project's media areas: their files are served through `project_file`'s public
        // rules, and nothing else (state, caches, adapters) is listed by name.
        let parts: Vec<&str> = relative.split(['/', '\\']).collect();
        if !matches!(
            parts.as_slice(),
            ["assets", _, ..] | ["training", "datasets", _, ..]
        ) {
            return Err(ProjectStoreError::BadRequest(format!(
                "Folder '{relative}' is outside the project's media folders; choose a folder under \
                 assets/ or training/datasets/"
            )));
        }
        let project_path = self.find_project_path(project_id)?;
        let dir = crate::safe_path::confine_under(
            &project_path,
            relative,
            crate::safe_path::Confinement::SymlinkSafe,
        )
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => {
                ProjectStoreError::NotFound("Folder not found".to_owned())
            }
            _ => ProjectStoreError::BadRequest("Invalid project folder path".to_owned()),
        })?;
        if !dir.is_dir() {
            return Err(ProjectStoreError::NotFound("Folder not found".to_owned()));
        }
        let mut entries = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let is_file = fs::symlink_metadata(entry.path())
                .map(|metadata| metadata.file_type().is_file())
                .unwrap_or(false);
            entries.push(ProjectFolderEntry { name, is_file });
            if entries.len() > MAX_PROJECT_FOLDER_ENTRIES {
                return Err(ProjectStoreError::BadRequest(format!(
                    "Folder has more than {MAX_PROJECT_FOLDER_ENTRIES} entries"
                )));
            }
        }
        Ok(entries)
    }
}
