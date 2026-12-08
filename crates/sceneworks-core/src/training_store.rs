use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::catalog_local_sources::{
    require_disjoint_catalog_paths, CatalogDirectory, CatalogEntryKind,
};
use crate::contracts::ExtraFields;
use crate::dataset_quality::{
    caption_hash, CachedTier0Scalars, DatasetEmbeddings, DatasetFaceRecords, QualityAck,
    QualityCheck,
};
use crate::hashing::{
    sha256_bytes, sha256_digest_from_hex, sha256_reader, sha256_reader_with, ReadEvent,
};
use crate::project_store::{connect_project_db_migrated, ProjectStoreError, ProjectStoreResult};
use crate::store_util::{
    atomic_write, ensure_column, is_safe_id, is_safe_relative_path, parse_string_enum, random_hex,
    read_json, relative_string, write_json,
};
use crate::time::utc_now;
use crate::training::{
    max_training_reference_images, Caption, CaptionMode, CaptionSource, TrainingDataset,
    TrainingDatasetItem, TrainingDatasetReference, TrainingDatasetStatus, TrainingModality,
    TRAINING_CONTRACT_SCHEMA_VERSION,
};

/// Which Iris training sidecar of a dataset item ([`TrainingDatasetStore::set_iris_item_sidecar`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrisSidecarKind {
    /// The aligned numerical depth map (`.npy` / 8- or 16-bit grayscale `.png`).
    Depth,
    /// The depth map's validity mask (`.npy` / `.png`, non-zero = valid).
    DepthMask,
    /// The aligned degraded input of a restoration pair.
    Degraded,
}

impl IrisSidecarKind {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "depth" => Some(Self::Depth),
            "mask" => Some(Self::DepthMask),
            "degraded" => Some(Self::Degraded),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Depth => "depth",
            Self::DepthMask => "mask",
            Self::Degraded => "degraded",
        }
    }
}

/// One sidecar write: the staged file + its extension (`None` removes the sidecar), and — for a
/// depth map — the per-item value conversion (`scale`, `minDepth`, `maxDepth`).
#[derive(Debug, Clone)]
pub struct IrisItemSidecar {
    pub kind: IrisSidecarKind,
    pub source: Option<(PathBuf, String)>,
    pub scale: Option<f64>,
    pub min_depth: Option<f64>,
    pub max_depth: Option<f64>,
}

const DATASET_MANIFEST_NAME: &str = "dataset.sceneworks.training-dataset.json";
// Tier-1 CLIP embeddings sidecar (sc-6535) — kept out of the manifest (768×f32 per item is too big
// to inline like tier0_scalars); content-hash-keyed so it survives dataset edits.
const DATASET_EMBEDDINGS_NAME: &str = "dataset.sceneworks.embeddings.json";
// Face-stack sidecar (sc-6538) — the largest-face ArcFace embedding + frame fraction per item. A
// *different* encoder than CLIP, so it lives in its own content-hash-keyed file beside the embeddings.
const DATASET_FACES_NAME: &str = "dataset.sceneworks.faces.json";

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetCreateInput {
    pub name: String,
    #[serde(default)]
    pub modality: Option<TrainingModality>,
    #[serde(default)]
    pub status: Option<TrainingDatasetStatus>,
    /// Optional owning character (sc-2022). `None` creates a general dataset.
    #[serde(default)]
    pub character_id: Option<String>,
    #[serde(default)]
    pub items: Vec<TrainingDatasetItemInput>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetUpdateInput {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub status: Option<TrainingDatasetStatus>,
    /// Associate the dataset with a character (sc-2022) when present. `Some`
    /// sets/changes the owning character; absent leaves it unchanged.
    #[serde(default)]
    pub character_id: Option<String>,
    /// Full replacement for the dataset's ordered item set when present.
    #[serde(default)]
    pub items: Option<Vec<TrainingDatasetItemInput>>,
    /// Keep the current stored caption for these unchanged items, even if a background
    /// caption job finished after the editor loaded its snapshot.
    #[serde(default)]
    pub preserve_caption_item_ids: Vec<String>,
}

/// Items to add AFTER an image dataset's current items (the Asset Library's "add to dataset"
/// action). Unlike [`TrainingDatasetUpdateInput::items`] this is not a replacement: the items the
/// dataset already holds are never re-sent, re-materialized or reordered. The store assigns every
/// new item id; an `id` on an input is ignored.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetAppendItemsInput {
    pub items: Vec<TrainingDatasetItemInput>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetAppendItemsResult {
    pub dataset: TrainingDataset,
    /// Ids of the items this append created, in input order.
    pub added_item_ids: Vec<String>,
    /// Library assets that were not added because the dataset already held them (or the request
    /// named them twice).
    pub skipped_asset_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetBatchRenameInput {
    pub items: Vec<TrainingDatasetRenameItemInput>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetRenameItemInput {
    pub item_id: String,
    #[serde(default)]
    pub new_item_id: Option<String>,
    #[serde(default)]
    pub file_stem: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetCaptionSidecarsInput {
    #[serde(default)]
    pub items: Vec<TrainingDatasetCaptionSidecarItemInput>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetCaptionSidecarItemInput {
    pub item_id: String,
    pub caption: CaptionInput,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetItemInput {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub asset_id: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub caption: Option<CaptionInput>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub control_image_path: Option<String>,
    /// The ORDERED reference images of an instruction-edit pair (sc-24161): each is a library
    /// `assetId` or a project-relative `path`, materialized into the dataset like the item image.
    /// The item image is the edit target and its caption the edit instruction. Order is kept.
    #[serde(default)]
    pub references: Vec<TrainingDatasetReferenceInput>,
    /// Forward-compatible per-item training inputs. LTX-2.5 uses
    /// `ltxPreparedBundlePath`; ordinary image datasets leave this empty.
    #[serde(flatten)]
    pub extra: ExtraFields,
}

/// One reference image of an instruction-edit dataset item (sc-24161) — the same source contract as
/// an item: a library `assetId`, else a project-relative `path`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetReferenceInput {
    #[serde(default)]
    pub asset_id: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
}

/// A trusted server-side source used to materialize bytes that do not yet live
/// inside the target project (for example, a verified Dataset Catalog cache
/// entry). This is deliberately not an HTTP request contract: callers must
/// resolve and validate the source before crossing this store boundary.
#[derive(Debug, Clone)]
pub struct ExternalTrainingDatasetItemInput {
    pub item: TrainingDatasetItemInput,
    pub source_path: PathBuf,
    pub expected_content_hash: String,
    pub expected_width: u32,
    pub expected_height: u32,
    pub extra: ExtraFields,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptionInput {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub source: Option<CaptionSource>,
    #[serde(default)]
    pub trigger_words: Vec<String>,
    /// The auto-caption mode that produced `text` (sc-24829); carried through unchanged.
    #[serde(default)]
    pub mode: Option<CaptionMode>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetSummary {
    pub id: String,
    pub project_id: String,
    pub name: String,
    pub modality: TrainingModality,
    pub status: TrainingDatasetStatus,
    pub version: u32,
    pub item_count: usize,
    pub created_at: String,
    pub updated_at: String,
    /// Project-relative path to the dataset's first item image, for a list
    /// thumbnail (sc-2025). `None` when the dataset has no items.
    #[serde(default)]
    pub cover_path: Option<String>,
    /// Owning character id (sc-2022), or `None` for a general dataset. Lets the
    /// Character Studio filter the list to one character's datasets client-side.
    #[serde(default)]
    pub character_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingDatasetMutationResult {
    pub id: String,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingCaptionSidecar {
    pub item_id: String,
    pub image_path: String,
    pub caption_path: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingCaptionSidecarsResult {
    pub dataset: TrainingDataset,
    pub sidecars: Vec<TrainingCaptionSidecar>,
}

#[derive(Debug)]
pub struct TrainingDatasetStore {
    project_path: PathBuf,
}

impl TrainingDatasetStore {
    pub(crate) fn move_dataset(
        &self,
        project_id: &str,
        dataset_id: &str,
        destination_project: &Path,
        destination_project_id: &str,
        expected_version: u32,
    ) -> ProjectStoreResult<TrainingDataset> {
        use crate::safe_path::{confine_under, Confinement};
        let original = self.get_dataset(project_id, dataset_id)?;
        if original.version != expected_version {
            return Err(ProjectStoreError::Conflict(
                "Dataset changed; refresh before moving it".to_owned(),
            ));
        }
        let relative = format!("training/datasets/{dataset_id}");
        let source = confine_under(&self.project_path, &relative, Confinement::SymlinkSafe)?;
        let destination = confine_under(destination_project, &relative, Confinement::SymlinkSafe)?;
        if destination.try_exists()? {
            return Err(ProjectStoreError::Conflict(
                "This dataset already exists in the destination workspace".to_owned(),
            ));
        }
        let parent = destination.parent().expect("dataset has a parent");
        fs::create_dir_all(parent)?;
        // Stage on the destination volume, preserving all dataset-owned sidecars. Never
        // change the source bytes until the complete destination has been persisted.
        let staging = tempfile::Builder::new()
            .prefix(".dataset-move-")
            .tempdir_in(parent)?;
        let staged = staging.path().join(dataset_id);
        crate::store_util::copy_dir_recursive(&source, &staged)?;
        let mut moved = original.clone();
        moved.project_id = Some(destination_project_id.to_owned());
        moved.character_id = None;
        moved.version = moved.version.checked_add(1).ok_or_else(|| {
            ProjectStoreError::Conflict("Dataset version limit reached".to_owned())
        })?;
        moved.updated_at = utc_now();
        for item in &mut moved.items {
            item.asset_id = None;
            for reference in &mut item.references {
                reference.asset_id = None;
            }
        }
        write_json(&staged.join(DATASET_MANIFEST_NAME), &moved)?;
        let destination_store = Self::new(destination_project);
        // Retire the source as a whole before removing it: a failed recursive cleanup
        // must never leave a partially deleted dataset at its public path.
        let retired = tempfile::Builder::new()
            .prefix(".dataset-moved-")
            .tempdir_in(source.parent().unwrap())?;
        let retired_source = retired.path().join(dataset_id);
        fs::rename(&staged, &destination)?;
        let commit = (|| {
            index_dataset(
                destination_project,
                &moved,
                &dataset_manifest_path(destination_project, dataset_id),
            )?;
            fs::rename(&source, &retired_source)?;
            remove_dataset_index(&self.project_path, dataset_id)
        })();
        if let Err(error) = commit {
            if retired_source.exists() {
                // Keep the recoverable copy if rollback itself is prevented by the filesystem.
                if let Err(rollback) = fs::rename(&retired_source, &source) {
                    let recovery = retired.keep();
                    return Err(ProjectStoreError::Conflict(format!(
                        "Move failed: {error}; source recovery is at {}: {rollback}",
                        recovery.display()
                    )));
                }
            }
            self.save_dataset(&original)?;
            destination_store.delete_dataset(destination_project_id, dataset_id)?;
            return Err(error);
        }
        Ok(moved)
    }

    pub fn new(project_path: impl Into<PathBuf>) -> Self {
        Self {
            project_path: project_path.into(),
        }
    }

    pub(crate) fn project_path(&self) -> &Path {
        &self.project_path
    }

    pub fn list_datasets(
        &self,
        project_id: &str,
    ) -> ProjectStoreResult<Vec<TrainingDatasetSummary>> {
        ensure_training_dataset_table(&self.project_path)?;
        list_dataset_summaries_from_index(&self.project_path, project_id)
    }

    pub fn create_dataset(
        &self,
        project_id: &str,
        input: TrainingDatasetCreateInput,
    ) -> ProjectStoreResult<TrainingDataset> {
        let name = validated_dataset_name(&input.name)?;
        let modality = input.modality.unwrap_or(TrainingModality::Image);
        validate_supported_modality(&modality)?;
        let dataset_id = format!("ds_{}", random_hex(16)?);
        let dataset_root = dataset_root(&self.project_path, &dataset_id);
        let media_dir = dataset_root.join("images");
        fs::create_dir_all(&media_dir)?;
        let now = utc_now();
        let items = match materialize_items(
            &self.project_path,
            &media_dir,
            &modality,
            project_id,
            input.items,
            &now,
        ) {
            Ok(items) => items,
            Err(error) => {
                let _ = fs::remove_dir_all(&dataset_root);
                return Err(error);
            }
        };
        let dataset = TrainingDataset {
            schema_version: TRAINING_CONTRACT_SCHEMA_VERSION,
            id: dataset_id,
            version: 1,
            project_id: Some(project_id.to_owned()),
            character_id: input.character_id,
            name,
            modality,
            status: input.status.unwrap_or(TrainingDatasetStatus::Draft),
            created_at: now.clone(),
            updated_at: now,
            items,
            extra: Default::default(),
        };
        if let Err(error) = self.save_dataset(&dataset) {
            let _ = fs::remove_dir_all(&dataset_root);
            return Err(error);
        }
        Ok(dataset)
    }

    pub fn create_dataset_from_external(
        &self,
        project_id: &str,
        input: TrainingDatasetCreateInput,
        external_items: Vec<ExternalTrainingDatasetItemInput>,
        extra: ExtraFields,
        idempotency_key: &str,
        protected_source: Option<&Path>,
    ) -> ProjectStoreResult<(TrainingDataset, bool)> {
        if let Some(source) = protected_source {
            validate_protected_dataset_destination(&self.project_path, source)?;
        }
        if let Some(existing) = self.get_catalog_materialization(project_id, idempotency_key)? {
            return Ok((existing, true));
        }
        if input.items.len() != external_items.len()
            || input
                .items
                .iter()
                .zip(&external_items)
                .any(|(left, right)| left.id != right.item.id)
        {
            return Err(ProjectStoreError::BadRequest(
                "External dataset item contract did not match its verified sources".to_owned(),
            ));
        }
        let name = validated_dataset_name(&input.name)?;
        let modality = input.modality.unwrap_or(TrainingModality::Image);
        let media_subdir = match modality {
            TrainingModality::Video if protected_source.is_some() => "videos",
            _ => {
                validate_supported_modality(&modality)?;
                "images"
            }
        };
        let dataset_id = format!("ds_{}", random_hex(16)?);
        let output = ExternalDatasetOutput::create(
            &self.project_path,
            &dataset_id,
            media_subdir,
            protected_source,
        )?;
        let now = utc_now();
        let result = (|| {
            let items = materialize_external_items(&output.media, &modality, external_items, &now)?;
            let dataset = TrainingDataset {
                schema_version: TRAINING_CONTRACT_SCHEMA_VERSION,
                id: dataset_id.clone(),
                version: 1,
                project_id: Some(project_id.to_owned()),
                character_id: input.character_id,
                name,
                modality,
                status: input.status.unwrap_or(TrainingDatasetStatus::Draft),
                created_at: now.clone(),
                updated_at: now,
                items,
                extra,
            };
            output.publish(&self.project_path, &dataset)?;
            Ok((dataset, false))
        })();
        if result.is_err() {
            output.cleanup(&dataset_id);
        }
        result
    }

    pub fn get_catalog_materialization(
        &self,
        project_id: &str,
        idempotency_key: &str,
    ) -> ProjectStoreResult<Option<TrainingDataset>> {
        if idempotency_key.is_empty() {
            return Ok(None);
        }
        for summary in list_dataset_summaries_from_index(&self.project_path, project_id)? {
            let dataset = self.read_dataset_by_id(&summary.id)?;
            if dataset
                .extra
                .get("catalogMaterialization")
                .and_then(|value| value.get("idempotencyKey"))
                .and_then(Value::as_str)
                == Some(idempotency_key)
            {
                return Ok(Some(dataset));
            }
        }
        Ok(None)
    }

    pub fn get_dataset(
        &self,
        project_id: &str,
        dataset_id: &str,
    ) -> ProjectStoreResult<TrainingDataset> {
        let dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        Ok(dataset)
    }

    pub fn update_dataset(
        &self,
        project_id: &str,
        dataset_id: &str,
        input: TrainingDatasetUpdateInput,
    ) -> ProjectStoreResult<TrainingDataset> {
        self.update_dataset_with_video_removal_check(project_id, dataset_id, input, |_| Ok(()))
    }

    pub(crate) fn update_dataset_with_video_removal_check(
        &self,
        project_id: &str,
        dataset_id: &str,
        input: TrainingDatasetUpdateInput,
        check: impl FnOnce(&Path) -> ProjectStoreResult<()>,
    ) -> ProjectStoreResult<TrainingDataset> {
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        if let Some(name) = input.name {
            dataset.name = validated_dataset_name(&name)?;
        }
        if let Some(status) = input.status {
            dataset.status = status;
        }
        // sc-2022: a present `character_id` (sets/changes the owning character);
        // applied before either save path below so both persist it.
        if let Some(character_id) = input.character_id {
            dataset.character_id = Some(character_id);
        }
        if dataset.modality == TrainingModality::Video {
            let mut removed = Vec::new();
            if let Some(items) = input.items {
                removed = update_video_dataset_items(
                    &mut dataset,
                    items,
                    &input.preserve_caption_item_ids,
                )?;
                dataset.version = dataset.version.saturating_add(1);
            }
            dataset.updated_at = utc_now();
            self.save_video_dataset(&mut dataset, removed, check)?;
            return Ok(dataset);
        }
        if let Some(mut items) = input.items {
            // Resolve preservation against the current manifest inside the store mutation,
            // not a frontend GET followed by PATCH that can race a completed caption job.
            for item in &mut items {
                if let Some(saved) = item.id.as_deref().and_then(|id| {
                    input
                        .preserve_caption_item_ids
                        .iter()
                        .any(|keep| keep == id)
                        .then(|| dataset.items.iter().find(|saved| saved.id == id))
                        .flatten()
                }) {
                    item.caption = Some(CaptionInput {
                        text: saved.caption.text.clone(),
                        source: Some(saved.caption.source.clone()),
                        trigger_words: saved.caption.trigger_words.clone(),
                        mode: saved.caption.mode.clone(),
                    });
                }
            }
            let dataset_root = dataset_root(&self.project_path, &dataset.id);
            remove_abandoned_media_copies(&dataset_root);
            let temp_media_dir =
                dataset_root.join(format!("{TEMP_MEDIA_PREFIX}{}", random_hex(8)?));
            fs::create_dir_all(&temp_media_dir)?;
            let now = utc_now();
            let next_items = match materialize_items(
                &self.project_path,
                &temp_media_dir,
                &dataset.modality,
                project_id,
                items,
                &now,
            ) {
                Ok(items) => items,
                Err(error) => {
                    let _ = fs::remove_dir_all(&temp_media_dir);
                    return Err(error);
                }
            };
            let backup_media_dir = replace_dataset_media_dir(&dataset_root, &temp_media_dir)
                .inspect_err(|_| {
                    let _ = fs::remove_dir_all(&temp_media_dir);
                })?;
            let previous_items = std::mem::replace(&mut dataset.items, next_items);
            carry_over_quality_records(&previous_items, &mut dataset.items);
            dataset.version = dataset.version.saturating_add(1);
            dataset.updated_at = utc_now();
            let manifest_path = dataset_manifest_path(&self.project_path, &dataset.id);
            if let Err(error) = write_json(&manifest_path, &dataset) {
                rollback_dataset_media_dir(&dataset_root, backup_media_dir.as_deref());
                return Err(error);
            }
            // The save is already committed; a backup that cannot be removed must not report it failed.
            if let Some(backup) = backup_media_dir {
                if let Err(error) = when_unlocked(|| fs::remove_dir_all(&backup)) {
                    tracing::warn!(
                        event = "dataset_media_backup_not_removed",
                        path = %backup.display(),
                        error = %error,
                        "a replaced dataset image folder could not be removed"
                    );
                }
            }
            index_dataset(&self.project_path, &dataset, &manifest_path)?;
            return Ok(dataset);
        }
        dataset.updated_at = utc_now();
        self.save_dataset(&dataset)?;
        Ok(dataset)
    }

    /// Add items after an image dataset's current ones without touching them: only the new images
    /// are copied, so the dataset's stored images, captions and quality records stay exactly as
    /// they are. A library asset the dataset already holds is skipped rather than added twice.
    ///
    /// The new media is staged in a scratch folder first and moved in file by file once every item
    /// materialized, so a failed append leaves the dataset's images folder unchanged. The caller
    /// holds the project lock (as for [`Self::update_dataset`]), so an editor save cannot
    /// interleave with this read-modify-write.
    pub fn append_dataset_items(
        &self,
        project_id: &str,
        dataset_id: &str,
        input: TrainingDatasetAppendItemsInput,
    ) -> ProjectStoreResult<TrainingDatasetAppendItemsResult> {
        if input.items.is_empty() {
            return Err(ProjectStoreError::BadRequest(
                "Choose at least one image to add to the dataset".to_owned(),
            ));
        }
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        validate_supported_modality(&dataset.modality)?;

        let mut held: HashSet<String> = dataset
            .items
            .iter()
            .filter_map(|item| item.asset_id.clone())
            .collect();
        let mut additions = Vec::with_capacity(input.items.len());
        let mut skipped_asset_ids = Vec::new();
        for mut item in input.items {
            if let Some(asset_id) = item.asset_id.as_deref() {
                if !held.insert(asset_id.to_owned()) {
                    skipped_asset_ids.push(asset_id.to_owned());
                    continue;
                }
            }
            item.id = None;
            additions.push(item);
        }
        let manifest_path = dataset_manifest_path(&self.project_path, &dataset.id);
        if additions.is_empty() {
            // Nothing new to copy, but still bring the index in line with the manifest: an
            // identical retry after an append whose index write failed repairs the list count.
            index_dataset(&self.project_path, &dataset, &manifest_path)?;
            return Ok(TrainingDatasetAppendItemsResult {
                dataset,
                added_item_ids: Vec::new(),
                skipped_asset_ids,
            });
        }

        let dataset_root = dataset_root(&self.project_path, &dataset.id);
        remove_abandoned_media_copies(&dataset_root);
        let media_dir = dataset_root.join("images");
        fs::create_dir_all(&media_dir)?;
        let item_ids = appended_item_ids(&dataset.items, &media_dir, additions.len());
        for (item, id) in additions.iter_mut().zip(&item_ids) {
            item.id = Some(id.clone());
        }
        let staging_dir = dataset_root.join(format!("{TEMP_MEDIA_PREFIX}{}", random_hex(8)?));
        fs::create_dir_all(&staging_dir)?;
        let now = utc_now();
        let staged = materialize_items(
            &self.project_path,
            &staging_dir,
            &dataset.modality,
            project_id,
            additions,
            &now,
        )
        .and_then(|items| move_staged_media(&staging_dir, &media_dir).map(|moved| (items, moved)));
        let _ = fs::remove_dir_all(&staging_dir);
        let (new_items, moved) = staged?;

        let original = dataset.clone();
        dataset.items.extend(new_items);
        dataset.version = dataset.version.saturating_add(1);
        dataset.updated_at = utc_now();
        if let Err(error) = write_json(&manifest_path, &dataset) {
            remove_files(&moved);
            return Err(error);
        }
        if let Err(error) = index_dataset(&self.project_path, &dataset, &manifest_path) {
            // Report failure only for an append that did not happen: put the previous manifest
            // back and drop the copies, so the detail, the list and the files still agree. If
            // that restore fails too, the manifest keeps the new items and their files, and an
            // identical retry finds them present and re-indexes (see the no-additions path).
            if write_json(&manifest_path, &original).is_ok() {
                remove_files(&moved);
            }
            return Err(error);
        }
        Ok(TrainingDatasetAppendItemsResult {
            dataset,
            added_item_ids: item_ids,
            skipped_asset_ids,
        })
    }

    /// Install one LTX-2.5 prepared example beside its owning dataset and stamp the item with a
    /// dataset-relative path. The upload contract is intentionally narrow: callers cannot choose
    /// a destination, and neither the dataset id nor item id may escape the dataset root.
    pub fn install_ltx_prepared_bundle(
        &self,
        project_id: &str,
        dataset_id: &str,
        item_id: &str,
        source_path: &Path,
    ) -> ProjectStoreResult<TrainingDataset> {
        self.install_ltx_prepared_bundle_with_save(
            project_id,
            dataset_id,
            item_id,
            source_path,
            |dataset| self.save_dataset(dataset),
        )
    }

    fn install_ltx_prepared_bundle_with_save<F>(
        &self,
        project_id: &str,
        dataset_id: &str,
        item_id: &str,
        source_path: &Path,
        save: F,
    ) -> ProjectStoreResult<TrainingDataset>
    where
        F: FnOnce(&TrainingDataset) -> ProjectStoreResult<()>,
    {
        if !is_safe_id(dataset_id) || !is_safe_id(item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid training dataset or item ID".to_owned(),
            ));
        }
        let metadata = fs::metadata(source_path)?;
        if !metadata.is_file() {
            return Err(ProjectStoreError::BadRequest(
                "LTX prepared bundle upload must be a regular safetensors file".to_owned(),
            ));
        }
        validate_ltx_prepared_bundle_header(source_path)?;

        let original_dataset = self.read_dataset_by_id(dataset_id)?;
        let mut dataset = original_dataset.clone();
        ensure_dataset_project(project_id, &dataset)?;
        let item = dataset
            .items
            .iter_mut()
            .find(|item| item.id == item_id)
            .ok_or_else(|| {
                ProjectStoreError::NotFound("Training dataset item not found".to_owned())
            })?;
        let prepared_dir = dataset_root(&self.project_path, dataset_id).join("prepared");
        // Refuse a redirected `prepared/` before writing anything, as the native cache does.
        open_prepared_directory(&dataset_root(&self.project_path, dataset_id), true)?;
        let relative = format!("prepared/{item_id}.safetensors");
        let destination = prepared_dir.join(format!("{item_id}.safetensors"));
        let staged = prepared_dir.join(format!(".{item_id}.{}.tmp", random_hex(8)?));
        fs::copy(source_path, &staged)?;
        let receipt = match inspect_ltx_prepared_bundle(&staged) {
            Ok(receipt) => receipt,
            Err(error) => {
                let _ = fs::remove_file(&staged);
                return Err(error);
            }
        };
        let backup = if destination.exists() {
            Some(prepared_dir.join(format!(".{item_id}.{}.previous", random_hex(8)?)))
        } else {
            None
        };
        if let Some(backup) = backup.as_ref() {
            fs::rename(&destination, backup)?;
        }
        if let Err(error) = fs::rename(&staged, &destination) {
            let _ = fs::remove_file(&staged);
            if let Some(backup) = backup.as_ref() {
                let _ = fs::rename(backup, &destination);
            }
            return Err(ProjectStoreError::Io(error));
        }
        item.extra
            .insert("ltxPreparedBundlePath".to_owned(), Value::String(relative));
        item.extra.insert(
            "ltxPreparedBundleSize".to_owned(),
            Value::from(receipt.size),
        );
        item.extra.insert(
            "ltxPreparedBundleSha256".to_owned(),
            Value::String(receipt.sha256),
        );
        dataset.version = dataset.version.saturating_add(1);
        dataset.updated_at = utc_now();
        if let Err(error) = save(&dataset) {
            let mut rollback_errors = Vec::new();
            if let Err(rollback_error) = fs::remove_file(&destination) {
                if rollback_error.kind() != std::io::ErrorKind::NotFound {
                    rollback_errors.push(format!("remove replacement: {rollback_error}"));
                }
            }
            if let Some(backup) = backup.as_ref() {
                if let Err(rollback_error) = fs::rename(backup, &destination) {
                    rollback_errors.push(format!("restore prior bundle: {rollback_error}"));
                }
            }
            if let Err(rollback_error) = self.save_dataset(&original_dataset) {
                rollback_errors.push(format!("restore dataset record: {rollback_error}"));
            }
            if rollback_errors.is_empty() {
                return Err(error);
            }
            return Err(ProjectStoreError::BadRequest(format!(
                "Prepared bundle save failed ({error}); rollback also failed: {}",
                rollback_errors.join("; ")
            )));
        }
        if let Some(backup) = backup {
            let _ = fs::remove_file(backup);
        }
        Ok(dataset)
    }

    /// Detach an item's LTX-2.5 prepared bundle (SW-7468): clear its `ltxPreparedBundle*` fields and,
    /// once the dataset record is saved, delete the bundle [`Self::install_ltx_prepared_bundle`]
    /// installed for it (`prepared/<item>.safetensors`). A path the item names but this store did not
    /// install is detached and left on disk. Removing an absent bundle returns the dataset unchanged
    /// (no save, no version bump). Like [`NativeLtxPreparedCache`], a `prepared/` that is a link is
    /// refused before anything changes.
    pub fn remove_ltx_prepared_bundle(
        &self,
        project_id: &str,
        dataset_id: &str,
        item_id: &str,
    ) -> ProjectStoreResult<TrainingDataset> {
        if !is_safe_id(dataset_id) || !is_safe_id(item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid training dataset or item ID".to_owned(),
            ));
        }
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let item = dataset
            .items
            .iter_mut()
            .find(|item| item.id == item_id)
            .ok_or_else(|| {
                ProjectStoreError::NotFound("Training dataset item not found".to_owned())
            })?;
        if !LTX_PREPARED_BUNDLE_FIELDS
            .iter()
            .any(|field| item.extra.contains_key(*field))
        {
            return Ok(dataset);
        }
        let installed_name = format!("{item_id}.safetensors");
        // Only the bundle this store installed is ever removed (never the item's image), and only
        // through the dataset's own `prepared/` directory.
        let installed = if item
            .extra
            .get("ltxPreparedBundlePath")
            .and_then(Value::as_str)
            == Some(format!("prepared/{installed_name}").as_str())
        {
            match open_prepared_directory(&dataset_root(&self.project_path, dataset_id), false) {
                Ok(prepared) => Some(prepared),
                Err(ProjectStoreError::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
                    None
                }
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        for field in LTX_PREPARED_BUNDLE_FIELDS {
            item.extra.remove(field);
        }
        dataset.version = dataset.version.saturating_add(1);
        dataset.updated_at = utc_now();
        self.save_dataset(&dataset)?;
        if let Some(prepared) = installed {
            if let Err(error) = prepared.remove_file(&installed_name) {
                if error.kind() != io::ErrorKind::NotFound {
                    tracing::warn!(
                        event = "ltx_prepared_bundle_not_removed",
                        file = %installed_name,
                        error = %error,
                        "a detached LTX prepared bundle could not be removed"
                    );
                }
            }
        }
        Ok(dataset)
    }

    /// Install (or, with `source: None`, remove) one Iris training sidecar of a dataset item
    /// (sc-25687 depth / sc-25688 restoration): the aligned depth map, its validity mask, or the
    /// aligned degraded input. The file is copied to `sidecars/<item>.<kind>.<ext>` beside the
    /// dataset and the item is stamped with its dataset-relative path (`extra.irisDepth` /
    /// `extra.irisDegradedImage`). Callers cannot choose a destination; the CONTENT (format,
    /// alignment with the item's image) is checked by the caller with the engine's own readers
    /// before this runs.
    pub fn set_iris_item_sidecar(
        &self,
        project_id: &str,
        dataset_id: &str,
        item_id: &str,
        sidecar: &IrisItemSidecar,
    ) -> ProjectStoreResult<TrainingDataset> {
        use crate::training::iris::depth::ITEM_DEPTH_KEY;
        use crate::training::iris::restore::ITEM_DEGRADED_KEY;
        if !is_safe_id(dataset_id) || !is_safe_id(item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid training dataset or item ID".to_owned(),
            ));
        }
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let root = dataset_root(&self.project_path, dataset_id);
        let item = dataset
            .items
            .iter_mut()
            .find(|item| item.id == item_id)
            .ok_or_else(|| {
                ProjectStoreError::NotFound("Training dataset item not found".to_owned())
            })?;
        let kind = sidecar.kind.as_str();
        let installed = match &sidecar.source {
            None => None,
            Some((source, extension)) => {
                let extension = extension.to_ascii_lowercase();
                let allowed: &[&str] = match sidecar.kind {
                    IrisSidecarKind::Depth | IrisSidecarKind::DepthMask => &["npy", "png"],
                    IrisSidecarKind::Degraded => &["png", "jpg", "jpeg", "webp"],
                };
                if !allowed.contains(&extension.as_str()) {
                    return Err(ProjectStoreError::BadRequest(format!(
                        "A {kind} sidecar must be one of: {}.",
                        allowed.join(", ")
                    )));
                }
                if !fs::metadata(source)?.is_file() {
                    return Err(ProjectStoreError::BadRequest(
                        "The sidecar upload must be a regular file".to_owned(),
                    ));
                }
                let dir = root.join("sidecars");
                fs::create_dir_all(&dir)?;
                let relative = format!("sidecars/{item_id}.{kind}.{extension}");
                let staged = dir.join(format!(".{item_id}.{kind}.{}.tmp", random_hex(8)?));
                fs::copy(source, &staged)?;
                Some((relative, staged))
            }
        };
        let previous_files = |value: Option<&Value>, keys: &[&str]| -> Vec<String> {
            keys.iter()
                .filter_map(|key| {
                    value
                        .and_then(|value| value.get(*key))
                        .and_then(Value::as_str)
                })
                .map(str::to_owned)
                .collect()
        };
        let mut stale: Vec<String> = Vec::new();
        match sidecar.kind {
            IrisSidecarKind::Depth => {
                let previous = item.extra.get(ITEM_DEPTH_KEY).cloned();
                match &installed {
                    Some((relative, _)) => {
                        stale.extend(previous_files(previous.as_ref(), &["path"]));
                        let mut depth = serde_json::Map::new();
                        depth.insert("path".to_owned(), Value::String(relative.clone()));
                        if let Some(mask) = previous
                            .as_ref()
                            .and_then(|value| value.get("maskPath"))
                            .cloned()
                        {
                            depth.insert("maskPath".to_owned(), mask);
                        }
                        for (key, number) in [
                            ("scale", sidecar.scale),
                            ("minDepth", sidecar.min_depth),
                            ("maxDepth", sidecar.max_depth),
                        ] {
                            if let Some(number) = number {
                                depth.insert(key.to_owned(), Value::from(number));
                            }
                        }
                        item.extra
                            .insert(ITEM_DEPTH_KEY.to_owned(), Value::Object(depth));
                    }
                    None => {
                        stale.extend(previous_files(previous.as_ref(), &["path", "maskPath"]));
                        item.extra.remove(ITEM_DEPTH_KEY);
                    }
                }
            }
            IrisSidecarKind::DepthMask => {
                let Some(Value::Object(depth)) = item.extra.get_mut(ITEM_DEPTH_KEY) else {
                    if let Some((_, staged)) = &installed {
                        let _ = fs::remove_file(staged);
                    }
                    return Err(ProjectStoreError::BadRequest(
                        "Attach the item's depth map before its validity mask.".to_owned(),
                    ));
                };
                if let Some(previous) = depth.get("maskPath").and_then(Value::as_str) {
                    stale.push(previous.to_owned());
                }
                match &installed {
                    Some((relative, _)) => {
                        depth.insert("maskPath".to_owned(), Value::String(relative.clone()));
                    }
                    None => {
                        depth.remove("maskPath");
                    }
                }
            }
            IrisSidecarKind::Degraded => {
                if let Some(previous) = item.extra.get(ITEM_DEGRADED_KEY).and_then(Value::as_str) {
                    stale.push(previous.to_owned());
                }
                match &installed {
                    Some((relative, _)) => {
                        item.extra.insert(
                            ITEM_DEGRADED_KEY.to_owned(),
                            Value::String(relative.clone()),
                        );
                    }
                    None => {
                        item.extra.remove(ITEM_DEGRADED_KEY);
                    }
                }
            }
        }
        if let Err(error) = crate::training::iris::validate_item_iris_extras(&item.extra) {
            if let Some((_, staged)) = &installed {
                let _ = fs::remove_file(staged);
            }
            return Err(ProjectStoreError::BadRequest(error));
        }
        if let Some((relative, staged)) = &installed {
            let destination = root.join(relative);
            if let Err(error) = fs::rename(staged, &destination) {
                let _ = fs::remove_file(staged);
                return Err(ProjectStoreError::Io(error));
            }
            stale.retain(|path| path != relative);
        }
        dataset.version = dataset.version.saturating_add(1);
        dataset.updated_at = utc_now();
        self.save_dataset(&dataset)?;
        // Only sidecars this method owns are ever removed (never the item's image).
        for path in stale {
            if path.starts_with("sidecars/") && is_safe_relative_path(&path) {
                let _ = fs::remove_file(root.join(&path));
            }
        }
        Ok(dataset)
    }

    /// Persist freshly-extracted Tier-0 scalars onto matching dataset items as the content-hash +
    /// bucket-keyed cache (sc-6533). This is a derived-metadata write: it does **not** bump the
    /// dataset version or `updated_at` (the pixels didn't change, only our cache of measurements),
    /// and it silently skips ids no longer present — the set may have been edited between the
    /// readiness read and this write, and a stale entry self-invalidates via
    /// [`CachedTier0Scalars::valid_for`].
    pub fn cache_tier0_scalars(
        &self,
        project_id: &str,
        dataset_id: &str,
        updates: &[(String, CachedTier0Scalars)],
    ) -> ProjectStoreResult<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let updates: HashMap<&str, &CachedTier0Scalars> = updates
            .iter()
            .map(|(id, entry)| (id.as_str(), entry))
            .collect();
        let mut changed = false;
        for item in &mut dataset.items {
            if let Some(entry) = updates.get(item.id.as_str()) {
                item.tier0_scalars = Some((*entry).clone());
                changed = true;
            }
        }
        if changed {
            self.save_dataset(&dataset)?;
        }
        Ok(())
    }

    /// Persist the dataset's CLIP image embeddings to the content-hash-keyed sidecar (sc-6535).
    /// Like `cache_tier0_scalars` this is a metadata write — it does NOT bump the dataset version
    /// (the pixels didn't change). The analysis job sends the full set, so the sidecar is replaced.
    pub fn write_dataset_embeddings(
        &self,
        project_id: &str,
        dataset_id: &str,
        embeddings: &DatasetEmbeddings,
    ) -> ProjectStoreResult<()> {
        let dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        write_json(
            &dataset_embeddings_path(&self.project_path, dataset_id),
            embeddings,
        )
    }

    /// Read the dataset's persisted CLIP embeddings, or `None` when the analysis job hasn't run yet.
    pub fn read_dataset_embeddings(
        &self,
        project_id: &str,
        dataset_id: &str,
    ) -> ProjectStoreResult<Option<DatasetEmbeddings>> {
        let dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        match fs::read(dataset_embeddings_path(&self.project_path, dataset_id)) {
            Ok(bytes) => Ok(Some(
                serde_json::from_slice(&bytes).map_err(ProjectStoreError::Json)?,
            )),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(ProjectStoreError::Io(error)),
        }
    }

    /// Persist the dataset's largest-face records to the content-hash-keyed sidecar (sc-6538) — the
    /// face-stack analog of `write_dataset_embeddings`. Like it, a metadata write: it does NOT bump the
    /// dataset version (the pixels didn't change). The worker face pass sends the full set, so the
    /// sidecar is replaced.
    pub fn write_dataset_faces(
        &self,
        project_id: &str,
        dataset_id: &str,
        faces: &DatasetFaceRecords,
    ) -> ProjectStoreResult<()> {
        let dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        write_json(&dataset_faces_path(&self.project_path, dataset_id), faces)
    }

    /// Read the dataset's persisted face records, or `None` when the face pass hasn't run yet.
    pub fn read_dataset_faces(
        &self,
        project_id: &str,
        dataset_id: &str,
    ) -> ProjectStoreResult<Option<DatasetFaceRecords>> {
        let dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        match fs::read(dataset_faces_path(&self.project_path, dataset_id)) {
            Ok(bytes) => Ok(Some(
                serde_json::from_slice(&bytes).map_err(ProjectStoreError::Json)?,
            )),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(ProjectStoreError::Io(error)),
        }
    }

    /// Persist (or clear) a per-image quality override (sc-6534). `checks` are the findings the user
    /// dismissed for the image; the non-acknowledgeable ones (`Decode` is untrainable, `Count` is
    /// dataset-level) are stripped, and an empty result clears any existing ack. Like
    /// `cache_tier0_scalars` this is a metadata write — it does NOT bump the dataset version (the
    /// pixels didn't change). The ack is keyed by the item's current content hash so it self-voids
    /// via [`QualityAck::valid_for`] if the image is later replaced. Returns the stored ack (or
    /// `None` when cleared) so the caller can confirm what was actually kept.
    pub fn set_item_quality_ack(
        &self,
        project_id: &str,
        dataset_id: &str,
        item_id: &str,
        checks: &[QualityCheck],
        expected_content_hash: Option<&str>,
        expected_caption_hash: Option<&str>,
    ) -> ProjectStoreResult<Option<QualityAck>> {
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let item = dataset
            .items
            .iter_mut()
            .find(|item| item.id == item_id)
            .ok_or_else(|| {
                ProjectStoreError::NotFound("Training dataset item not found".to_owned())
            })?;
        let kept: Vec<QualityCheck> = checks
            .iter()
            .filter(|check| !matches!(check, QualityCheck::Decode | QualityCheck::Count))
            .cloned()
            .collect();
        let expected_content_hash = expected_content_hash
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                ProjectStoreError::BadRequest(
                    "Quality acknowledgements require expectedContentHash.".to_owned(),
                )
            })?;
        if item.content_hash.as_deref() != Some(expected_content_hash) {
            return Err(ProjectStoreError::BadRequest(
                "Quality acknowledgement is stale; refresh dataset readiness.".to_owned(),
            ));
        }
        let expected_caption_hash = expected_caption_hash
            .map(str::trim)
            .filter(|value| !value.is_empty());
        if let Some(expected_caption_hash) = expected_caption_hash {
            if caption_hash(&item.caption.text) != expected_caption_hash {
                return Err(ProjectStoreError::BadRequest(
                    "Caption acknowledgement is stale; refresh dataset readiness.".to_owned(),
                ));
            }
        } else if kept.contains(&QualityCheck::CaptionAlignment) {
            return Err(ProjectStoreError::BadRequest(
                "Caption alignment acknowledgements require expectedCaptionHash.".to_owned(),
            ));
        }
        let ack = if kept.is_empty() {
            None
        } else {
            Some(QualityAck {
                content_hash: expected_content_hash.to_owned(),
                caption_hash: kept
                    .contains(&QualityCheck::CaptionAlignment)
                    .then(|| caption_hash(&item.caption.text)),
                checks: kept,
            })
        };
        item.quality_ack = ack.clone();
        self.save_dataset(&dataset)?;
        Ok(ack)
    }

    pub fn batch_rename_dataset_items(
        &self,
        project_id: &str,
        dataset_id: &str,
        input: TrainingDatasetBatchRenameInput,
    ) -> ProjectStoreResult<TrainingDataset> {
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let plans = rename_plans(&self.project_path, &dataset, input.items)?;
        if plans.is_empty() {
            return Ok(dataset);
        }
        let applied_renames = apply_file_renames(&plans)?;
        for plan in &plans {
            if let Some(item) = dataset
                .items
                .iter_mut()
                .find(|item| item.id == plan.original_item_id)
            {
                item.id = plan.next_item_id.clone();
                item.path = plan.next_relative_path.clone();
                item.display_name = plan.next_display_name.clone();
            }
        }
        dataset.version = dataset.version.saturating_add(1);
        dataset.updated_at = utc_now();
        if let Err(error) = self.save_dataset(&dataset) {
            rollback_file_renames(&applied_renames);
            return Err(error);
        }
        Ok(dataset)
    }

    /// Re-point dataset items at derived images (sc-6539 one-tap fixes). Each entry names an item and a
    /// project-relative `source_path` — the derived bytes the worker just wrote as a library child asset
    /// (e.g. an upscale) — plus that child `asset_id`. The bytes are copied into the dataset's `images/`
    /// so the dataset stays self-contained, then [`repoint_item`] swaps the item's source while
    /// preserving its caption/identity. Items edited away since the job ran are skipped (the fix
    /// self-invalidates). Bumps the dataset version, since the pixels changed.
    pub fn repoint_dataset_items(
        &self,
        project_id: &str,
        dataset_id: &str,
        repoints: &[DatasetItemRepoint],
    ) -> ProjectStoreResult<TrainingDataset> {
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let root = dataset_root(&self.project_path, &dataset.id);
        let project_root = fs::canonicalize(&self.project_path)?;
        let mut changed = false;
        for repoint in repoints {
            if !is_safe_relative_path(&repoint.source_path) {
                return Err(ProjectStoreError::BadRequest(
                    "Invalid derived image path".to_owned(),
                ));
            }
            let Some(index) = dataset
                .items
                .iter()
                .position(|item| item.id == repoint.item_id)
            else {
                continue;
            };
            let source = fs::canonicalize(self.project_path.join(&repoint.source_path)).map_err(
                |error| {
                    if error.kind() == std::io::ErrorKind::NotFound {
                        ProjectStoreError::NotFound("Derived image not found".to_owned())
                    } else {
                        ProjectStoreError::Io(error)
                    }
                },
            )?;
            if !source.starts_with(&project_root) || !source.is_file() {
                return Err(ProjectStoreError::BadRequest(
                    "Invalid derived image path".to_owned(),
                ));
            }
            // Normalize a valid-but-unsupported derived image (AVIF/HEIC/HEIF/TIFF/BMP/GIF) to PNG as
            // it lands in the dataset (sc-6143). Worker-derived outputs are PNG today, but routing this
            // copy through the same sniff-and-transcode chokepoint as every other ingestion path means
            // a producer that ever emits another format cannot slip an undecodable image into `images/`.
            let ingested = crate::media_convert::ingest_image_with_naming(
                &source,
                &root.join("images").join(&repoint.item_id),
                crate::media_convert::ImageCopyNaming::SourceExtension("png"),
            )?;
            let relative_path = format!("images/{}.{}", repoint.item_id, ingested.extension);
            let target = ingested.path;
            // Drop the item's previous file if its extension (hence path) changed, to avoid orphans.
            let previous = root.join(&dataset.items[index].path);
            if previous != target && previous.exists() {
                let _ = fs::remove_file(&previous);
            }
            let (width, height) = match crate::media_convert::image_dimensions(&target) {
                Some((file_w, file_h)) => (Some(file_w), Some(file_h)),
                None => (None, None),
            };
            let content_hash = crate::media_convert::file_content_hash(&target).ok();
            dataset.items[index] = repoint_item(
                &dataset.items[index],
                RepointSource {
                    asset_id: repoint.asset_id.clone(),
                    path: relative_path,
                    width,
                    height,
                    content_hash,
                },
            );
            changed = true;
        }
        if changed {
            dataset.version = dataset.version.saturating_add(1);
            dataset.updated_at = utc_now();
            self.save_dataset(&dataset)?;
        }
        Ok(dataset)
    }

    /// Backfill: transcode any dataset item whose stored bytes are a valid-but-unsupported format
    /// (AVIF/HEIC/HEIF/TIFF/BMP/GIF) to lossless PNG in place, repointing the item (sc-8225). A
    /// one-time fix for datasets built before import/build normalization (sc-6143 / sc-8224): the
    /// trainer reads dataset images straight through the engine with NO decode backstop, so a
    /// pre-existing AVIF would fail an actual LoRA run. Idempotent — a dataset whose images are all
    /// natively supported (or unreadable/unrecognized) is returned unchanged with no version bump.
    /// Repoints exactly like [`Self::repoint_dataset_items`] (new dims + content hash, stale Tier-0 /
    /// quality-ack caches cleared, version bumped) since the bytes genuinely change; the item id,
    /// caption, and asset lineage are preserved — the source is the item's own re-encoded image.
    pub fn normalize_unsupported_images(
        &self,
        project_id: &str,
        dataset_id: &str,
    ) -> ProjectStoreResult<TrainingDataset> {
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let root = dataset_root(&self.project_path, &dataset.id);
        let media_dir = root.join("images");
        let mut changed = false;
        for index in 0..dataset.items.len() {
            let source = root.join(&dataset.items[index].path);
            let Some(kind) = crate::media_convert::sniff_image_kind_at(&source) else {
                // Unreadable / unrecognized (e.g. a missing file or SVG) — leave it for the engine's
                // own error path; we only rewrite a format we positively recognize as transcodable.
                continue;
            };
            if kind.is_natively_supported() {
                continue;
            }
            let item_id = dataset.items[index].id.clone();
            fs::create_dir_all(&media_dir)?;
            // Transcode to a temp PNG first, then move it into the canonical slot. This also covers a
            // mislabeled `.png` whose bytes are really AVIF (source == target) without a sips
            // read-while-write clobber.
            let temp = media_dir.join(format!(".{item_id}.transcode.png"));
            crate::media_convert::transcode_to_png(&source, &temp).map_err(|error| {
                let _ = fs::remove_file(&temp);
                ProjectStoreError::BadRequest(format!(
                    "Could not convert {} dataset image to a supported format: {error}",
                    kind.label()
                ))
            })?;
            let relative_path = format!("images/{item_id}.png");
            let target = root.join(&relative_path);
            if fs::rename(&temp, &target).is_err() {
                fs::copy(&temp, &target)?;
                let _ = fs::remove_file(&temp);
            }
            // Drop the original if it was a differently-named file (e.g. `.avif`), to avoid orphans.
            if source != target && source.exists() {
                let _ = fs::remove_file(&source);
            }
            let (width, height) = match crate::media_convert::image_dimensions(&target) {
                Some((file_w, file_h)) => (Some(file_w), Some(file_h)),
                None => (None, None),
            };
            let content_hash = crate::media_convert::file_content_hash(&target).ok();
            dataset.items[index] = repoint_item(
                &dataset.items[index],
                RepointSource {
                    asset_id: dataset.items[index].asset_id.clone(),
                    path: relative_path,
                    width,
                    height,
                    content_hash,
                },
            );
            changed = true;
        }
        if changed {
            dataset.version = dataset.version.saturating_add(1);
            dataset.updated_at = utc_now();
            self.save_dataset(&dataset)?;
        }
        Ok(dataset)
    }

    pub fn write_caption_sidecars(
        &self,
        project_id: &str,
        dataset_id: &str,
        input: TrainingDatasetCaptionSidecarsInput,
    ) -> ProjectStoreResult<TrainingCaptionSidecarsResult> {
        let mut dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        if !input.items.is_empty() {
            let now = utc_now();
            apply_caption_patches(&mut dataset, input.items, &now)?;
            dataset.version = dataset.version.saturating_add(1);
            dataset.updated_at = now;
            self.save_dataset(&dataset)?;
        }
        let sidecars = write_dataset_caption_sidecars(&self.project_path, &dataset)?;
        Ok(TrainingCaptionSidecarsResult { dataset, sidecars })
    }

    pub fn delete_dataset(
        &self,
        project_id: &str,
        dataset_id: &str,
    ) -> ProjectStoreResult<TrainingDatasetMutationResult> {
        let dataset = self.read_dataset_by_id(dataset_id)?;
        ensure_dataset_project(project_id, &dataset)?;
        let root = dataset_root(&self.project_path, dataset_id);
        if root.exists() {
            fs::remove_dir_all(&root)?;
        }
        remove_dataset_index(&self.project_path, dataset_id)?;
        Ok(TrainingDatasetMutationResult {
            id: dataset_id.to_owned(),
            status: "deleted".to_owned(),
        })
    }

    pub(crate) fn read_dataset_by_id(
        &self,
        dataset_id: &str,
    ) -> ProjectStoreResult<TrainingDataset> {
        if !is_safe_id(dataset_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid training dataset ID".to_owned(),
            ));
        }
        let manifest_path = dataset_manifest_path(&self.project_path, dataset_id);
        if !manifest_path.exists() {
            return Err(ProjectStoreError::NotFound(
                "Training dataset not found".to_owned(),
            ));
        }
        read_dataset(&manifest_path)
    }

    pub(crate) fn save_dataset(&self, dataset: &TrainingDataset) -> ProjectStoreResult<()> {
        let manifest_path = dataset_manifest_path(&self.project_path, &dataset.id);
        write_json(&manifest_path, dataset)?;
        index_dataset(&self.project_path, dataset, &manifest_path)
    }

    fn save_video_dataset(
        &self,
        dataset: &mut TrainingDataset,
        removed: Vec<TrainingDatasetItem>,
        check: impl FnOnce(&Path) -> ProjectStoreResult<()>,
    ) -> ProjectStoreResult<()> {
        if !is_catalog_video_dataset(dataset) {
            return self.save_dataset(dataset);
        }
        let mut pending = pending_video_removals(dataset, removed)?;
        set_pending_video_removals(dataset, &pending);
        if pending.is_empty() {
            return self.save_dataset(dataset);
        }
        let workspace = self.project_path.canonicalize()?;
        let workspace_root = CatalogDirectory::open(&workspace)?;
        let dataset_relative = Path::new(TRAINING_DATASETS_DIRECTORY).join(&dataset.id);
        let dataset_directory = workspace_root.directory(&dataset_relative, false)?;
        check(&workspace)?;
        let visible = workspace_root.directory(&dataset_relative, false)?;
        if !dataset_directory.same_directory(&visible)? {
            return Err(ProjectStoreError::Conflict("The training dataset folder changed while saving. Reopen the workspace and try again.".to_owned()));
        }
        let manifest = dataset_manifest_path(&workspace, &dataset.id);
        // Commit the new references and the cleanup receipt before unlinking any bytes.
        write_owned_video_manifest(&dataset_directory, dataset)?;
        index_dataset(&workspace, dataset, &manifest)?;
        let directory = dataset_directory.directory(Path::new("videos"), false);
        let directory = match directory {
            Ok(directory) => directory,
            Err(error) => {
                tracing::warn!(dataset_id = %dataset.id, %error, "could not open dataset video folder for cleanup");
                return Ok(());
            }
        };
        let previous_count = pending.len();
        pending.retain(|id, removal| {
            let name = format!("{id}.mp4");
            let quarantine = format!(".pending-video-removal-{}", removal.quarantine);
            let result = directory.remove_verified_file(&name, &quarantine, |file| {
                let (hash, _) = sha256_reader(file)?;
                Ok(sha256_digest_from_hex(&hash) == sha256_digest_from_hex(&removal.sha256))
            });
            match result {
                Ok(()) => false,
                Err(error) if error.kind() == io::ErrorKind::NotFound => false,
                Err(error) => {
                    tracing::warn!(dataset_id = %dataset.id, item_id = %id, %quarantine, %error, "could not remove dataset video");
                    true
                }
            }
        });
        if pending.len() != previous_count {
            // The index already reflects this revision. Only the remaining cleanup receipt changes.
            let mut saved = dataset.clone();
            set_pending_video_removals(&mut saved, &pending);
            match write_owned_video_manifest(&dataset_directory, &saved) {
                Ok(()) => *dataset = saved,
                Err(error) => {
                    tracing::warn!(dataset_id = %dataset.id, %error, "could not clear dataset video cleanup receipt")
                }
            }
        }
        Ok(())
    }
}

fn write_owned_video_manifest(
    directory: &CatalogDirectory,
    dataset: &TrainingDataset,
) -> ProjectStoreResult<()> {
    let temporary = format!(".dataset-manifest-{}", random_hex(16)?);
    let mut payload = serde_json::to_vec_pretty(dataset)?;
    payload.push(b'\n');
    directory.replace_file(DATASET_MANIFEST_NAME, &temporary, &payload)?;
    Ok(())
}

/// The sanity window a prepared bundle's declared `fps` must sit in.
///
/// "Finite and positive" alone is not enough: a subnormal like `5e-324` clears it, and then
/// `output_frames / fps * 25.0` is `inf`, whose `floor` no longer fits a `u64` — the rounding in
/// [`python_round`] overflow-panics in debug builds on an *uploaded* header. No real capture
/// declares a rate outside this window, so the header is refused as invalid rather than trusted
/// into the arithmetic.
const PREPARED_MIN_FPS: f64 = 0.01;
const PREPARED_MAX_FPS: f64 = 1000.0;
const PREPARED_FPS_ERROR: &str = "metadata fps must be a finite number in 0.01..=1000";

/// Header-only admission check for uploaded prepared examples. Runtime-specific validators still
/// validate the selected workflow and all referenced condition tensors at dry-run/execute time.
fn validate_ltx_prepared_bundle_header(path: &Path) -> ProjectStoreResult<()> {
    let header = crate::safetensors::read_file_header(
        path,
        crate::safetensors::MAX_ADAPTER_HEADER_BYTES,
        crate::safetensors::HeaderJsonPolicy::Standard,
    )
    .map_err(|error| invalid_prepared_bundle(&error.to_string()))?;
    validate_ltx_prepared_bundle_descriptor(&header)
}

fn validate_ltx_prepared_bundle_descriptor(
    header: &crate::safetensors::Header,
) -> ProjectStoreResult<()> {
    let object = header
        .value
        .as_object()
        .expect("shared reader requires an object");
    let metadata = object
        .get("__metadata__")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            ProjectStoreError::BadRequest(
                "LTX prepared bundle must declare __metadata__.schemaVersion=ltx-prepared-v1"
                    .to_owned(),
            )
        })?;
    if metadata.get("schemaVersion").and_then(Value::as_str) != Some("ltx-prepared-v1") {
        return Err(ProjectStoreError::BadRequest(
            "LTX prepared bundle must declare __metadata__.schemaVersion=ltx-prepared-v1"
                .to_owned(),
        ));
    }
    if metadata.values().any(|value| !value.is_string()) {
        return Err(invalid_prepared_bundle(
            "all __metadata__ values must be strings",
        ));
    }
    let video_shape = prepared_metadata_shape(metadata, "videoShape", 5)?;
    let audio_shape = prepared_metadata_shape(metadata, "audioShape", 4)?;
    if video_shape[0] != 1 || video_shape[1] != 128 {
        return Err(invalid_prepared_bundle(
            "videoShape must be [1,128,F,H,W] with positive dimensions",
        ));
    }
    if audio_shape[0] != 1 || audio_shape[1].saturating_mul(audio_shape[3]) != 128 {
        return Err(invalid_prepared_bundle(
            "audioShape must be [1,C,T,F] with C*F=128 and positive dimensions",
        ));
    }
    let fps = metadata
        .get("fps")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_prepared_bundle("metadata fps is required"))?
        .parse::<f64>()
        .map_err(|_| invalid_prepared_bundle(PREPARED_FPS_ERROR))?;
    if !fps.is_finite() || !(PREPARED_MIN_FPS..=PREPARED_MAX_FPS).contains(&fps) {
        return Err(invalid_prepared_bundle(PREPARED_FPS_ERROR));
    }
    let output_frames = video_shape[2]
        .checked_sub(1)
        .and_then(|value| value.checked_mul(8))
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| invalid_prepared_bundle("videoShape duration overflows"))?;
    // `python_round` floors then adds 1, so a non-finite ratio reaches `floor as u64 + 1` and
    // overflow-panics in debug. Nothing downstream can rescue that, so the ratio is checked here
    // rather than defended inside the rounding helper.
    let audio_frame_ratio = output_frames as f64 / fps * 25.0;
    if !audio_frame_ratio.is_finite() {
        return Err(invalid_prepared_bundle(
            "videoShape duration and fps do not describe a representable audio length",
        ));
    }
    let expected_audio_frames = python_round(audio_frame_ratio) as usize;
    if audio_shape[2] != expected_audio_frames {
        return Err(invalid_prepared_bundle(&format!(
            "audioShape duration must contain {expected_audio_frames} latent frames for videoShape/fps"
        )));
    }

    let mut ranges = Vec::new();
    for (name, tensor) in object
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
    {
        ranges.push(validate_prepared_tensor_header(name, tensor)?);
    }
    ranges.sort_unstable_by_key(|range| range.0);
    let mut next_offset = 0_u64;
    for (start, end) in ranges {
        if start != next_offset {
            return Err(invalid_prepared_bundle(
                "tensor data offsets must be contiguous and non-overlapping",
            ));
        }
        next_offset = end;
    }
    validate_prepared_payload_length(header.file_len, header.data_start, next_offset)?;
    require_prepared_float_tensor(object, "video_latents", &video_shape)?;
    require_prepared_float_tensor(object, "audio_latents", &audio_shape)?;
    Ok(())
}

fn validate_prepared_payload_length(
    physical_bytes: u64,
    data_start: u64,
    declared_data_bytes: u64,
) -> ProjectStoreResult<()> {
    let expected_bytes = data_start
        .checked_add(declared_data_bytes)
        .ok_or_else(|| invalid_prepared_bundle("declared payload length overflows"))?;
    if physical_bytes != expected_bytes {
        return Err(invalid_prepared_bundle(&format!(
            "physical file length must exactly match its declared tensor payload ({physical_bytes} bytes present, {expected_bytes} declared)"
        )));
    }
    Ok(())
}

fn invalid_prepared_bundle(detail: &str) -> ProjectStoreError {
    ProjectStoreError::BadRequest(format!("Invalid LTX prepared safetensors bundle: {detail}"))
}

fn prepared_metadata_shape(
    metadata: &serde_json::Map<String, Value>,
    key: &str,
    rank: usize,
) -> ProjectStoreResult<Vec<usize>> {
    let raw = metadata
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_prepared_bundle(&format!("metadata {key} is required")))?;
    let shape: Vec<usize> = serde_json::from_str(raw)
        .map_err(|_| invalid_prepared_bundle(&format!("metadata {key} must be a JSON shape")))?;
    if shape.len() != rank || shape.contains(&0) {
        return Err(invalid_prepared_bundle(&format!(
            "metadata {key} must be a non-zero {rank}-axis shape"
        )));
    }
    Ok(shape)
}

fn validate_prepared_tensor_header(name: &str, value: &Value) -> ProjectStoreResult<(u64, u64)> {
    let tensor = value.as_object().ok_or_else(|| {
        invalid_prepared_bundle(&format!("tensor {name} header must be an object"))
    })?;
    let dtype = tensor
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_prepared_bundle(&format!("tensor {name} dtype is required")))?;
    let element_bytes = match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1_u64,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => {
            return Err(invalid_prepared_bundle(&format!(
                "tensor {name} has unsupported dtype {dtype}"
            )))
        }
    };
    let shape = tensor
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid_prepared_bundle(&format!("tensor {name} shape is required")))?;
    if shape.is_empty()
        || shape
            .iter()
            .any(|axis| axis.as_u64().is_none_or(|axis| axis == 0))
    {
        return Err(invalid_prepared_bundle(&format!(
            "tensor {name} shape must contain positive integer axes"
        )));
    }
    let elements = shape.iter().try_fold(1_u64, |total, axis| {
        total
            .checked_mul(axis.as_u64().expect("validated axis"))
            .ok_or_else(|| invalid_prepared_bundle(&format!("tensor {name} shape overflows")))
    })?;
    let offsets = tensor
        .get("data_offsets")
        .and_then(Value::as_array)
        .filter(|offsets| offsets.len() == 2)
        .ok_or_else(|| {
            invalid_prepared_bundle(&format!("tensor {name} data_offsets are required"))
        })?;
    let start = offsets[0].as_u64().ok_or_else(|| {
        invalid_prepared_bundle(&format!("tensor {name} start offset is invalid"))
    })?;
    let end = offsets[1]
        .as_u64()
        .ok_or_else(|| invalid_prepared_bundle(&format!("tensor {name} end offset is invalid")))?;
    let expected_bytes = elements
        .checked_mul(element_bytes)
        .ok_or_else(|| invalid_prepared_bundle(&format!("tensor {name} byte size overflows")))?;
    if end.checked_sub(start) != Some(expected_bytes) {
        return Err(invalid_prepared_bundle(&format!(
            "tensor {name} byte range does not match its shape and dtype"
        )));
    }
    Ok((start, end))
}

fn require_prepared_float_tensor(
    object: &serde_json::Map<String, Value>,
    name: &str,
    expected_shape: &[usize],
) -> ProjectStoreResult<()> {
    let tensor = object
        .get(name)
        .and_then(Value::as_object)
        .ok_or_else(|| invalid_prepared_bundle(&format!("bundle is missing {name}")))?;
    if !matches!(
        tensor.get("dtype").and_then(Value::as_str),
        Some("F16" | "BF16" | "F32" | "F64")
    ) {
        return Err(invalid_prepared_bundle(&format!(
            "tensor {name} must use a floating dtype"
        )));
    }
    let shape = tensor
        .get("shape")
        .and_then(Value::as_array)
        .and_then(|axes| axes.iter().map(Value::as_u64).collect::<Option<Vec<_>>>())
        .ok_or_else(|| invalid_prepared_bundle(&format!("tensor {name} shape is invalid")))?;
    if shape
        != expected_shape
            .iter()
            .map(|axis| *axis as u64)
            .collect::<Vec<_>>()
    {
        return Err(invalid_prepared_bundle(&format!(
            "tensor {name} shape disagrees with its metadata"
        )));
    }
    Ok(())
}

fn python_round(value: f64) -> u64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 || (fraction == 0.5 && (floor as u64).is_multiple_of(2)) {
        floor.max(0.0) as u64
    } else {
        floor.max(0.0) as u64 + 1
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedBundleReceipt {
    pub size: u64,
    pub sha256: String,
}

/// The item fields an LTX prepared bundle stamps on its dataset item.
const LTX_PREPARED_BUNDLE_FIELDS: [&str; 3] = [
    "ltxPreparedBundlePath",
    "ltxPreparedBundleSize",
    "ltxPreparedBundleSha256",
];

/// Open a dataset's `prepared/` directory the way [`NativeLtxPreparedCache`] does: through
/// [`CatalogDirectory`], which never follows a link, so a `prepared/` redirected elsewhere is
/// refused. The dataset root itself is resolved first.
fn open_prepared_directory(
    dataset_root: &Path,
    create: bool,
) -> ProjectStoreResult<CatalogDirectory> {
    let root = fs::canonicalize(dataset_root)?;
    Ok(CatalogDirectory::open(&root)?.directory(Path::new("prepared"), create)?)
}

fn inspect_ltx_prepared_bundle(path: &Path) -> ProjectStoreResult<PreparedBundleReceipt> {
    validate_ltx_prepared_bundle_header(path)?;
    let (sha256, size) = crate::hashing::sha256_reader(fs::File::open(path)?)?;
    Ok(PreparedBundleReceipt { size, sha256 })
}

/// Immutable native artifacts use their own namespace. Writes and cleanup stay under the opened
/// cache directory even if a dataset path is redirected while a job is running.
pub struct NativeLtxPreparedCache {
    directory: CatalogDirectory,
    relative_path: String,
    fingerprint: String,
}

impl NativeLtxPreparedCache {
    pub fn open(dataset_root: &Path, item_id: &str, fingerprint: &str) -> ProjectStoreResult<Self> {
        if !is_safe_id(item_id) || crate::hashing::sha256_digest_from_hex(fingerprint).is_none() {
            return Err(invalid_prepared_bundle("invalid native bundle identity"));
        }
        let relative_dir = format!("prepared/native/{item_id}/{fingerprint}");
        let directory =
            CatalogDirectory::open(dataset_root)?.directory(Path::new(&relative_dir), true)?;
        Ok(Self {
            directory,
            relative_path: format!("{relative_dir}/bundle.safetensors"),
            fingerprint: fingerprint.to_owned(),
        })
    }

    pub fn relative_path(&self) -> &str {
        &self.relative_path
    }

    fn lock(&self) -> std::io::Result<crate::file_lock::FileLock> {
        if let Err(error) = self.directory.write_new("lock", &[]) {
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(error);
            }
        }
        crate::file_lock::FileLock::exclusive(self.directory.open_file("lock")?)
    }

    pub fn lookup(&self) -> ProjectStoreResult<Option<PreparedBundleReceipt>> {
        let _lock = self.lock()?;
        self.lookup_locked()
    }

    fn lookup_locked(&self) -> ProjectStoreResult<Option<PreparedBundleReceipt>> {
        let recorded = match self.directory.read("receipt.json", 512) {
            Ok(bytes) => serde_json::from_slice::<PreparedBundleReceipt>(&bytes).ok(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        let Some(recorded) = recorded else {
            return Ok(None);
        };
        let mut file = match self.directory.open_file("bundle.safetensors") {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        if file.metadata()?.len() != recorded.size {
            return Ok(None);
        }
        match self.inspect_open_bundle(&mut file) {
            Ok(actual) => Ok((recorded == actual).then_some(recorded)),
            Err(ProjectStoreError::BadRequest(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub fn install(&self, source: &Path) -> ProjectStoreResult<PreparedBundleReceipt> {
        let _lock = self.lock()?;
        if let Some(receipt) = self.lookup_locked()? {
            return Ok(receipt);
        }
        let mut source = fs::File::open(source)?;
        let receipt = self.inspect_open_bundle(&mut source)?;
        source.rewind()?;
        for name in ["receipt.json", "bundle.safetensors"] {
            if let Err(error) = self.directory.remove_file(name) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    return Err(error.into());
                }
            }
        }
        self.directory
            .write_new_with("bundle.safetensors", |output| {
                std::io::copy(&mut source, output).map(|_| ())
            })?;
        let bytes = serde_json::to_vec(&receipt)
            .map_err(|error| invalid_prepared_bundle(&error.to_string()))?;
        self.directory.write_new("receipt.json", &bytes)?;
        Ok(receipt)
    }

    fn inspect_open_bundle(
        &self,
        file: &mut fs::File,
    ) -> ProjectStoreResult<PreparedBundleReceipt> {
        let length = file.metadata()?.len();
        let header = crate::safetensors::read_header(
            file,
            length,
            crate::safetensors::MAX_ADAPTER_HEADER_BYTES,
            crate::safetensors::HeaderJsonPolicy::RejectDuplicateKeys,
        )
        .map_err(|error| invalid_prepared_bundle(&error.to_string()))?;
        if header
            .value
            .pointer("/__metadata__/ltxClipFingerprint")
            .and_then(Value::as_str)
            != Some(self.fingerprint.as_str())
        {
            return Err(invalid_prepared_bundle(
                "native clip fingerprint does not match the cache key",
            ));
        }
        validate_ltx_prepared_bundle_descriptor(&header)?;
        file.rewind()?;
        let (sha256, size) = crate::hashing::sha256_reader(file)?;
        Ok(PreparedBundleReceipt { size, sha256 })
    }
}

#[derive(Debug, Clone)]
struct RenamePlan {
    original_item_id: String,
    next_item_id: String,
    next_relative_path: String,
    next_display_name: String,
    source_path: PathBuf,
    destination_path: PathBuf,
    source_caption_path: PathBuf,
    destination_caption_path: PathBuf,
}

#[derive(Debug, Clone)]
struct AppliedRename {
    source: PathBuf,
    destination: PathBuf,
    temp: PathBuf,
}

fn rename_plans(
    project_path: &Path,
    dataset: &TrainingDataset,
    inputs: Vec<TrainingDatasetRenameItemInput>,
) -> ProjectStoreResult<Vec<RenamePlan>> {
    if inputs.is_empty() {
        return Err(ProjectStoreError::BadRequest(
            "Batch rename requires at least one item".to_owned(),
        ));
    }
    let dataset_root = dataset_root(project_path, &dataset.id);
    let mut seen_inputs = Vec::new();
    let mut plans = Vec::new();
    for input in inputs {
        if !is_safe_id(&input.item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid training dataset item ID".to_owned(),
            ));
        }
        if seen_inputs.iter().any(|item_id| item_id == &input.item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Batch rename item IDs must be unique".to_owned(),
            ));
        }
        seen_inputs.push(input.item_id.clone());
        let item = dataset
            .items
            .iter()
            .find(|item| item.id == input.item_id)
            .ok_or_else(|| {
                ProjectStoreError::NotFound("Training dataset item not found".to_owned())
            })?;
        let next_item_id = match input.new_item_id.as_deref().map(str::trim) {
            Some(value) if !value.is_empty() && is_safe_id(value) => value.to_owned(),
            Some("") => item.id.clone(),
            Some(_) => {
                return Err(ProjectStoreError::BadRequest(
                    "Invalid training dataset item ID".to_owned(),
                ))
            }
            None => item.id.clone(),
        };
        let source_path = dataset_item_path(project_path, dataset, item)?;
        if !source_path.exists() {
            return Err(ProjectStoreError::NotFound(
                "Training dataset item file not found".to_owned(),
            ));
        }
        let extension = Path::new(&item.path)
            .extension()
            .and_then(|value| value.to_str())
            .filter(|value| !value.is_empty())
            .map(|value| format!(".{}", value.to_ascii_lowercase()))
            .unwrap_or_else(|| ".bin".to_owned());
        let current_stem = Path::new(&item.path)
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or(item.id.as_str());
        let next_stem = match input.file_stem.as_deref().map(str::trim) {
            Some(value) if !value.is_empty() && is_safe_file_stem(value) => value.to_owned(),
            Some("") => current_stem.to_owned(),
            Some(_) => {
                return Err(ProjectStoreError::BadRequest(
                    "Invalid training dataset file stem".to_owned(),
                ))
            }
            None => current_stem.to_owned(),
        };
        let next_relative_path = format!("images/{next_stem}{extension}");
        let destination_path = dataset_root
            .join("images")
            .join(format!("{next_stem}{extension}"));
        let next_display_name = display_name_for_rename(&input.display_name, &next_relative_path)?;
        if next_item_id != item.id
            || next_relative_path != item.path
            || next_display_name != item.display_name
        {
            plans.push(RenamePlan {
                original_item_id: item.id.clone(),
                next_item_id,
                next_relative_path,
                next_display_name,
                source_caption_path: source_path.with_extension("txt"),
                destination_caption_path: destination_path.with_extension("txt"),
                source_path,
                destination_path,
            });
        }
    }
    validate_projected_dataset_items(dataset, &plans)?;
    Ok(plans)
}

fn validate_projected_dataset_items(
    dataset: &TrainingDataset,
    plans: &[RenamePlan],
) -> ProjectStoreResult<()> {
    let mut projected_ids = Vec::new();
    let mut projected_paths = Vec::new();
    for item in &dataset.items {
        let plan = plans.iter().find(|plan| plan.original_item_id == item.id);
        let item_id = plan
            .map(|plan| plan.next_item_id.as_str())
            .unwrap_or(item.id.as_str());
        let path = plan
            .map(|plan| plan.next_relative_path.as_str())
            .unwrap_or(item.path.as_str());
        if projected_ids.iter().any(|existing| existing == &item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Training dataset item IDs must be unique".to_owned(),
            ));
        }
        if projected_paths.iter().any(|existing| existing == &path) {
            return Err(ProjectStoreError::BadRequest(
                "Training dataset item paths must be unique".to_owned(),
            ));
        }
        projected_ids.push(item_id);
        projected_paths.push(path);
    }
    let source_paths = plans
        .iter()
        .map(|plan| &plan.source_path)
        .collect::<Vec<_>>();
    for plan in plans {
        if plan.destination_path.exists()
            && plan.destination_path != plan.source_path
            && !source_paths.contains(&&plan.destination_path)
        {
            return Err(ProjectStoreError::BadRequest(
                "Training dataset item file already exists".to_owned(),
            ));
        }
    }
    Ok(())
}

fn apply_file_renames(plans: &[RenamePlan]) -> ProjectStoreResult<Vec<AppliedRename>> {
    let mut applied = Vec::new();
    let token = random_hex(8)?;
    let mut moves = Vec::new();
    for (index, plan) in plans.iter().enumerate() {
        if plan.source_path != plan.destination_path {
            moves.push((
                plan.source_path.clone(),
                plan.destination_path.clone(),
                plan.source_path
                    .with_file_name(format!(".rename-{token}-{index}.tmp")),
            ));
        }
        if plan.source_caption_path.exists()
            && plan.source_caption_path != plan.destination_caption_path
        {
            moves.push((
                plan.source_caption_path.clone(),
                plan.destination_caption_path.clone(),
                plan.source_caption_path
                    .with_file_name(format!(".caption-rename-{token}-{index}.tmp")),
            ));
        }
    }
    for (source, destination, temp) in &moves {
        if let Some(parent) = temp.parent() {
            fs::create_dir_all(parent)?;
        }
        match fs::rename(source, temp) {
            Ok(()) => applied.push(AppliedRename {
                source: source.clone(),
                destination: destination.clone(),
                temp: temp.clone(),
            }),
            Err(error) => {
                rollback_file_renames(&applied);
                return Err(ProjectStoreError::Io(error));
            }
        }
    }
    for rename in &applied {
        if let Some(parent) = rename.destination.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Err(error) = fs::rename(&rename.temp, &rename.destination) {
            rollback_file_renames(&applied);
            return Err(ProjectStoreError::Io(error));
        }
    }
    Ok(applied)
}

fn rollback_file_renames(applied: &[AppliedRename]) {
    for rename in applied.iter().rev() {
        if rename.temp.exists() {
            let _ = fs::rename(&rename.temp, &rename.source);
        } else if rename.destination.exists() && !rename.source.exists() {
            let _ = fs::rename(&rename.destination, &rename.source);
        }
    }
}

/// Refuses a caption whose `mode` is not one of the known caption modes (sc-24829, E6): an
/// unrecognized string deserializes to `CaptionMode::Unknown` and would otherwise be stored
/// silently on every dataset write path (create/update items, external items, caption sidecars).
fn validate_caption_input_mode(caption: Option<&CaptionInput>) -> ProjectStoreResult<()> {
    match caption.and_then(|caption| caption.mode.as_ref()) {
        Some(CaptionMode::Unknown(mode)) => Err(ProjectStoreError::FieldInvalid {
            field: "mode",
            code: "training_field_error",
            detail: format!(
                "caption.mode {mode:?} is not supported; use default, subjectOnly, or triggerOnly."
            ),
        }),
        _ => Ok(()),
    }
}

fn apply_caption_patches(
    dataset: &mut TrainingDataset,
    inputs: Vec<TrainingDatasetCaptionSidecarItemInput>,
    now: &str,
) -> ProjectStoreResult<()> {
    let mut seen_inputs = Vec::new();
    for input in inputs {
        validate_caption_input_mode(Some(&input.caption))?;
        if !is_safe_id(&input.item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid training dataset item ID".to_owned(),
            ));
        }
        if seen_inputs.iter().any(|item_id| item_id == &input.item_id) {
            return Err(ProjectStoreError::BadRequest(
                "Caption sidecar item IDs must be unique".to_owned(),
            ));
        }
        seen_inputs.push(input.item_id.clone());
        let item = dataset
            .items
            .iter_mut()
            .find(|item| item.id == input.item_id)
            .ok_or_else(|| {
                ProjectStoreError::NotFound("Training dataset item not found".to_owned())
            })?;
        item.caption = Caption {
            text: input.caption.text,
            source: input.caption.source.unwrap_or(CaptionSource::Manual),
            trigger_words: input.caption.trigger_words,
            mode: input.caption.mode,
            updated_at: Some(now.to_owned()),
            extra: Default::default(),
        };
    }
    Ok(())
}

fn write_dataset_caption_sidecars(
    project_path: &Path,
    dataset: &TrainingDataset,
) -> ProjectStoreResult<Vec<TrainingCaptionSidecar>> {
    let mut sidecars = Vec::new();
    for item in &dataset.items {
        let image_path = dataset_item_path(project_path, dataset, item)?;
        let caption_path = image_path.with_extension("txt");
        let text = item.caption.effective_text();
        if text.trim().is_empty() {
            // An uncaptioned image has no sidecar, including after an explicit caption clear.
            match fs::remove_file(&caption_path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            continue;
        }
        write_text(&caption_path, &format!("{text}\n"))?;
        sidecars.push(TrainingCaptionSidecar {
            item_id: item.id.clone(),
            image_path: item.path.clone(),
            caption_path: relative_string(project_path, &caption_path)?,
        });
    }
    Ok(sidecars)
}

fn materialize_items(
    project_path: &Path,
    media_dir: &Path,
    modality: &TrainingModality,
    project_id: &str,
    inputs: Vec<TrainingDatasetItemInput>,
    now: &str,
) -> ProjectStoreResult<Vec<TrainingDatasetItem>> {
    let item_ids = assign_item_ids(inputs.iter())?;
    let mut items = Vec::new();
    for (input, item_id) in inputs.into_iter().zip(item_ids) {
        let item = materialize_item(
            project_path,
            media_dir,
            modality,
            project_id,
            input,
            item_id,
            now,
        )?;
        // Stage captions beside the images before the directory swap, so a save neither
        // loses generated sidecars nor creates files for uncaptioned images.
        let text = item.caption.effective_text();
        if !text.trim().is_empty() {
            write_text(
                &media_dir.join(format!("{}.txt", item.id)),
                &format!("{text}\n"),
            )?;
        }
        items.push(item);
    }
    Ok(items)
}

/// Holds the workspace-owned output directories open for the entire copy,
/// manifest publication and failure cleanup. An alias swap cannot redirect
/// any of those filesystem operations through the dataset path.
pub(crate) struct ExternalDatasetOutput {
    datasets: CatalogDirectory,
    dataset: CatalogDirectory,
    pub(crate) media: CatalogDirectory,
    media_subdir: &'static str,
    workspace: PathBuf,
}

const TRAINING_DATASETS_DIRECTORY: &str = "training/datasets";

impl ExternalDatasetOutput {
    pub(crate) fn create(
        workspace: &Path,
        dataset_id: &str,
        media_subdir: &'static str,
        protected_source: Option<&Path>,
    ) -> ProjectStoreResult<Self> {
        if let Some(source) = protected_source {
            validate_protected_dataset_destination(workspace, source)?;
        }
        // Catalog output always uses the opened workspace to descend through
        // training/datasets. The presence of a selected local source adds a
        // disjointness check, but does not determine path confinement.
        let workspace = fs::canonicalize(workspace)?;
        let work_directory = CatalogDirectory::open(&workspace)?;
        let datasets = work_directory.directory(Path::new(TRAINING_DATASETS_DIRECTORY), true)?;
        let dataset = datasets.create_new_directory(dataset_id)?;
        let media = dataset
            .create_new_directory(media_subdir)
            .inspect_err(|_| {
                let _ = datasets.remove_empty_directory(dataset_id, &dataset);
            })?;
        Ok(Self {
            datasets,
            dataset,
            media,
            media_subdir,
            workspace,
        })
    }

    pub(crate) fn publish(
        &self,
        registered_workspace: &Path,
        dataset: &TrainingDataset,
    ) -> ProjectStoreResult<()> {
        if fs::canonicalize(registered_workspace).ok().as_deref() != Some(&self.workspace) {
            return Err(ProjectStoreError::Conflict(
                "The workspace location changed while copying the dataset.".to_owned(),
            ));
        }
        self.dataset
            .write_new(DATASET_MANIFEST_NAME, &serde_json::to_vec_pretty(dataset)?)?;
        let root = CatalogDirectory::open(&self.workspace)?;
        let current = root.directory(Path::new(TRAINING_DATASETS_DIRECTORY), false)?;
        let current_dataset = current.directory(Path::new(&dataset.id), false)?;
        let current_media = current_dataset.directory(Path::new(self.media_subdir), false)?;
        if !self.datasets.same_directory(&current)?
            || !self.dataset.same_directory(&current_dataset)?
            || !self.media.same_directory(&current_media)?
        {
            return Err(ProjectStoreError::Conflict(
                "The workspace dataset directory changed while copying the shortlist.".to_owned(),
            ));
        }
        index_dataset(
            &self.workspace,
            dataset,
            &dataset_manifest_path(&self.workspace, &dataset.id),
        )
    }

    pub(crate) fn cleanup(mut self, dataset_id: &str) {
        if let Ok(entries) = self.media.entries() {
            for (entry, kind) in entries {
                if kind == CatalogEntryKind::File {
                    if let Some(name) = entry.to_str() {
                        let _ = self.media.remove_file(name);
                    }
                }
            }
        }
        let _ = self.dataset.remove_file(DATASET_MANIFEST_NAME);
        let _ = self
            .dataset
            .remove_empty_directory(self.media_subdir, &self.media);
        drop(self.media);
        let _ = self
            .datasets
            .remove_empty_directory(dataset_id, &self.dataset);
    }
}

pub fn protected_dataset_write_paths(workspace: &Path) -> [PathBuf; 2] {
    [
        workspace.join("project.db"),
        workspace.join(TRAINING_DATASETS_DIRECTORY),
    ]
}

pub fn validate_protected_dataset_destination(
    workspace: &Path,
    source: &Path,
) -> ProjectStoreResult<()> {
    for path in protected_dataset_write_paths(workspace) {
        require_disjoint_catalog_paths(&path, source).map_err(|_| {
            ProjectStoreError::BadRequest(
                "Choose a workspace whose training files and database are outside the read-only catalog source."
                    .to_owned(),
            )
        })?;
    }
    Ok(())
}

fn materialize_external_items(
    media_dir: &CatalogDirectory,
    modality: &TrainingModality,
    inputs: Vec<ExternalTrainingDatasetItemInput>,
    now: &str,
) -> ProjectStoreResult<Vec<TrainingDatasetItem>> {
    let item_ids = assign_item_ids(inputs.iter().map(|input| &input.item))?;
    let mut items = Vec::with_capacity(inputs.len());
    for (input, item_id) in inputs.into_iter().zip(item_ids) {
        items.push(materialize_external_item(
            media_dir, modality, input, item_id, now,
        )?);
    }
    Ok(items)
}

fn materialize_external_item(
    media_dir: &CatalogDirectory,
    modality: &TrainingModality,
    input: ExternalTrainingDatasetItemInput,
    item_id: String,
    now: &str,
) -> ProjectStoreResult<TrainingDatasetItem> {
    crate::training::iris::validate_item_iris_extras(&input.extra)
        .map_err(ProjectStoreError::BadRequest)?;
    crate::training::iris::curricula::validate_item_split(&input.extra)
        .map_err(ProjectStoreError::BadRequest)?;
    validate_caption_input_mode(input.item.caption.as_ref())?;
    let source_path = fs::canonicalize(&input.source_path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ProjectStoreError::NotFound("Verified dataset source was unavailable".to_owned())
        } else {
            ProjectStoreError::Io(error)
        }
    })?;
    if !source_path.is_file() {
        return Err(ProjectStoreError::BadRequest(
            "Verified dataset source must be a regular file".to_owned(),
        ));
    }
    if !input.item.references.is_empty()
        || (*modality == TrainingModality::Video && input.item.control_image_path.is_some())
    {
        return Err(ProjectStoreError::BadRequest(
            "Catalog-materialized dataset items cannot carry edit reference images".to_owned(),
        ));
    }
    let (relative_path, content_hash) = if *modality == TrainingModality::Video {
        let filename = format!("{item_id}.mp4");
        let mut file = fs::File::open(&source_path)?;
        let mut header = [0; 12];
        file.read_exact(&mut header)?;
        if &header[4..8] != b"ftyp" || input.expected_width == 0 || input.expected_height == 0 {
            return Err(ProjectStoreError::BadRequest(
                "Verified clip must be an MP4 with measured dimensions".to_owned(),
            ));
        }
        file.rewind()?;
        copy_verified_video(media_dir, &filename, file, &input.expected_content_hash)?;
        (
            format!("videos/{filename}"),
            input.expected_content_hash.clone(),
        )
    } else {
        copy_verified_image(media_dir, &source_path, &input, &item_id)?
    };
    let item = input.item;
    let control_image_path = validated_control_image_path(item.control_image_path)?;
    let caption = item.caption.unwrap_or_default();
    Ok(TrainingDatasetItem {
        id: item_id,
        asset_id: None,
        path: relative_path,
        control_image_path,
        references: Vec::new(),
        display_name: item
            .display_name
            .unwrap_or_else(|| input_display_name(&source_path)),
        caption: Caption {
            text: caption.text,
            source: caption.source.unwrap_or(CaptionSource::Imported),
            trigger_words: caption.trigger_words,
            mode: caption.mode,
            updated_at: Some(now.to_owned()),
            extra: Default::default(),
        },
        width: Some(input.expected_width),
        height: Some(input.expected_height),
        content_hash: Some(content_hash),
        tier0_scalars: None,
        quality_ack: None,
        added_at: now.to_owned(),
        extra: forward_compatible_item_extra(input.extra),
    })
}

fn copy_verified_image(
    media_dir: &CatalogDirectory,
    source_path: &Path,
    input: &ExternalTrainingDatasetItemInput,
    item_id: &str,
) -> ProjectStoreResult<(String, String)> {
    ensure_supported_item_mime(source_path, &TrainingModality::Image)?;
    let bytes = fs::read(source_path)?;
    let source_kind = crate::media_convert::sniff_image_kind(&bytes).ok_or_else(|| {
        ProjectStoreError::BadRequest("Verified dataset source was not an image".to_owned())
    })?;
    if !source_kind.is_natively_supported() {
        return Err(ProjectStoreError::BadRequest(
            "Verified dataset source must use PNG, JPEG, or WebP".to_owned(),
        ));
    }
    let extension = format!(".{}", source_kind.canonical().0);
    let relative_path = format!("images/{item_id}{extension}");
    let size = imagesize::blob_size(&bytes).map_err(|_| {
        ProjectStoreError::BadRequest(
            "Verified dataset image dimensions could not be read".to_owned(),
        )
    })?;
    if size.width != input.expected_width as usize || size.height != input.expected_height as usize
    {
        return Err(ProjectStoreError::BadRequest(
            "Persisted dataset image dimensions changed during materialization".to_owned(),
        ));
    }
    let content_hash = sha256_bytes(&bytes);
    if content_hash != input.expected_content_hash {
        return Err(ProjectStoreError::BadRequest(
            "Persisted dataset image failed content verification".to_owned(),
        ));
    }
    media_dir.write_new(&format!("{item_id}{extension}"), &bytes)?;
    Ok((relative_path, content_hash))
}

fn copy_verified_video(
    directory: &CatalogDirectory,
    filename: &str,
    source: fs::File,
    expected_hash: &str,
) -> io::Result<()> {
    directory.write_new_with(filename, |file| {
        let (hash, _) = sha256_reader_with(source, |_, event| {
            if let ReadEvent::After(bytes) = event {
                file.write_all(bytes)?;
            }
            Ok(())
        })?;
        if hash != expected_hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Verified clip bytes changed",
            ));
        }
        Ok(())
    })
}

// A video item is already encoded, verified and owned by this dataset. Studio edits
// may change its caption/order/display name, but cannot replace its media or provenance.
fn update_video_dataset_items(
    dataset: &mut TrainingDataset,
    inputs: Vec<TrainingDatasetItemInput>,
    preserve_caption_item_ids: &[String],
) -> ProjectStoreResult<Vec<TrainingDatasetItem>> {
    let ids = assign_item_ids(inputs.iter())?;
    let mut saved: HashMap<_, _> = std::mem::take(&mut dataset.items)
        .into_iter()
        .map(|item| (item.id.clone(), item))
        .collect();
    let now = utc_now();
    dataset.items = ids
        .into_iter()
        .zip(inputs)
        .map(|(id, input)| {
            let mut item = saved.remove(&id).ok_or_else(|| {
                ProjectStoreError::BadRequest(
                    "Add verified video clips from Dataset Catalogs.".to_owned(),
                )
            })?;
            if input.id.as_deref() != Some(id.as_str())
                || input.asset_id.is_some()
                || !input.references.is_empty()
                || input.control_image_path.is_some()
                || input.path.as_ref().is_some_and(|path| {
                    *path != item.path
                        && *path != format!("training/datasets/{}/{}", dataset.id, item.path)
                })
            {
                return Err(ProjectStoreError::BadRequest(
                    "Video edits must refer to existing dataset clips.".to_owned(),
                ));
            }
            if let Some(display_name) = input.display_name {
                item.display_name = display_name;
            }
            if let Some(caption) = input
                .caption
                .filter(|_| !preserve_caption_item_ids.contains(&id))
            {
                validate_caption_input_mode(Some(&caption))?;
                item.caption = Caption {
                    text: caption.text,
                    source: caption.source.unwrap_or(CaptionSource::Manual),
                    trigger_words: caption.trigger_words,
                    mode: caption.mode,
                    updated_at: Some(now.clone()),
                    extra: Default::default(),
                };
            }
            Ok(item)
        })
        .collect::<ProjectStoreResult<_>>()?;
    Ok(saved.into_values().collect())
}

const PENDING_VIDEO_REMOVALS: &str = "pendingVideoRemovals";

#[derive(Deserialize, Serialize)]
struct PendingVideoRemoval {
    sha256: String,
    quarantine: String,
}

/// Catalog promotion owns the normalized clips it writes into the video dataset.
pub fn is_catalog_video_dataset(dataset: &TrainingDataset) -> bool {
    dataset.modality == TrainingModality::Video
        && dataset
            .extra
            .get("catalogMaterialization")
            .and_then(|receipt| receipt.get("mode"))
            .and_then(Value::as_str)
            == Some("kept-local-videos")
}

/// A metadata-only save can still finish a previously committed clip removal.
pub fn has_pending_catalog_video_removals(dataset: &TrainingDataset) -> bool {
    is_catalog_video_dataset(dataset)
        && dataset
            .extra
            .get(PENDING_VIDEO_REMOVALS)
            .and_then(Value::as_object)
            .is_some_and(|receipts| !receipts.is_empty())
}

fn pending_video_removals(
    dataset: &TrainingDataset,
    removed: Vec<TrainingDatasetItem>,
) -> ProjectStoreResult<BTreeMap<String, PendingVideoRemoval>> {
    let mut pending = BTreeMap::new();
    if let Some(receipt) = dataset
        .extra
        .get(PENDING_VIDEO_REMOVALS)
        .and_then(Value::as_object)
    {
        for (id, entry) in receipt {
            let Ok(removal) = serde_json::from_value::<PendingVideoRemoval>(entry.clone()) else {
                continue;
            };
            if is_safe_id(id)
                && sha256_digest_from_hex(&removal.sha256).is_some()
                && removal.quarantine.len() == 32
                && removal
                    .quarantine
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit())
            {
                pending.insert(id.clone(), removal);
            }
        }
    }
    let catalog = dataset
        .extra
        .get("catalogMaterialization")
        .and_then(|receipt| receipt.pointer("/catalog/id"))
        .and_then(Value::as_str);
    for item in removed {
        let Some(source) = item.extra.get("videoSource") else {
            continue;
        };
        if catalog.is_none()
            || catalog != source.get("catalogId").and_then(Value::as_str)
            || item.asset_id.is_some()
            || !is_safe_id(&item.id)
            || source.get("recordId").and_then(Value::as_str) != Some(item.id.as_str())
            || item.path != format!("videos/{}.mp4", item.id)
        {
            continue;
        }
        if let Some(hash) = item
            .content_hash
            .filter(|hash| sha256_digest_from_hex(hash).is_some())
        {
            pending.insert(
                item.id,
                PendingVideoRemoval {
                    sha256: hash,
                    quarantine: random_hex(16)?,
                },
            );
        }
    }
    if pending.is_empty() {
        return Ok(pending);
    }
    let dataset_prefix = format!("training/datasets/{}/", dataset.id.to_ascii_lowercase());
    let referenced = dataset
        .items
        .iter()
        .flat_map(|item| {
            std::iter::once(item.path.as_str())
                .chain(item.control_image_path.as_deref())
                .chain(
                    item.references
                        .iter()
                        .map(|reference| reference.path.as_str()),
                )
        })
        .filter_map(|path| crate::safe_path::relative_normal_components(path).ok())
        .map(|path| {
            path.to_string_lossy()
                .replace('\\', "/")
                .to_ascii_lowercase()
        })
        .map(|path| {
            path.strip_prefix(&dataset_prefix)
                .unwrap_or(&path)
                .to_owned()
        })
        .collect::<HashSet<_>>();
    pending
        .retain(|id, _| !referenced.contains(&format!("videos/{}.mp4", id.to_ascii_lowercase())));
    Ok(pending)
}

fn set_pending_video_removals(
    dataset: &mut TrainingDataset,
    pending: &BTreeMap<String, PendingVideoRemoval>,
) {
    if pending.is_empty() {
        dataset.extra.remove(PENDING_VIDEO_REMOVALS);
    } else {
        dataset.extra.insert(
            PENDING_VIDEO_REMOVALS.to_owned(),
            serde_json::json!(pending),
        );
    }
}

/// Resolves every input's item ID up front. Explicit IDs are validated and must be unique; an
/// input without one (a newly added image — the editor resends saved items with their IDs) gets
/// `item_{position}` when that is free, else the next free `item_NNNN`. Generating positionally
/// alone collided with a kept item's ID whenever an edit removed or reordered images before
/// adding one, refusing the save with "item IDs must be unique".
fn assign_item_ids<'a>(
    inputs: impl Iterator<Item = &'a TrainingDatasetItemInput>,
) -> ProjectStoreResult<Vec<String>> {
    let explicit = inputs
        .map(|input| match input.id.as_deref() {
            Some(id) if is_safe_id(id) => Ok(Some(id.to_owned())),
            Some(_) => Err(ProjectStoreError::BadRequest(
                "Invalid training dataset item ID".to_owned(),
            )),
            None => Ok(None),
        })
        .collect::<ProjectStoreResult<Vec<_>>>()?;
    let mut taken = std::collections::HashSet::new();
    for id in explicit.iter().flatten() {
        if !taken.insert(id.clone()) {
            return Err(ProjectStoreError::BadRequest(
                "Training dataset item IDs must be unique".to_owned(),
            ));
        }
    }
    Ok(explicit
        .into_iter()
        .enumerate()
        .map(|(index, id)| {
            id.unwrap_or_else(|| {
                let mut ordinal = index + 1;
                loop {
                    let candidate = format!("item_{ordinal:04}");
                    if taken.insert(candidate.clone()) {
                        break candidate;
                    }
                    ordinal += 1;
                }
            })
        })
        .collect())
}

/// `count` fresh item ids for an append, continuing the positional `item_NNNN` numbering after the
/// dataset's current items. An id is skipped when an item already holds it or when any file in the
/// images folder (or its `refs/` folder) is already named after it — a renamed item's image, a
/// caption sidecar or a reference image — so a new file can never land on an existing one.
fn appended_item_ids(
    existing: &[TrainingDatasetItem],
    media_dir: &Path,
    count: usize,
) -> Vec<String> {
    let mut taken: HashSet<String> = existing.iter().map(|item| item.id.clone()).collect();
    let mut stems = Vec::new();
    for dir in [media_dir.to_path_buf(), media_dir.join("refs")] {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) {
                stems.push(stem.to_owned());
            }
        }
    }
    let file_named_after = |candidate: &str| {
        let reference_prefix = format!("{candidate}_ref");
        stems
            .iter()
            .any(|stem| stem == candidate || stem.starts_with(&reference_prefix))
    };
    let mut ids = Vec::with_capacity(count);
    let mut ordinal = existing.len() + 1;
    while ids.len() < count {
        let candidate = format!("item_{ordinal:04}");
        ordinal += 1;
        if !file_named_after(&candidate) && taken.insert(candidate.clone()) {
            ids.push(candidate);
        }
    }
    ids
}

/// Move every file staged under `staging_dir` to the same relative place under `media_dir`,
/// refusing to replace a file that is already there. On any failure the files moved so far are
/// removed again, so the images folder is left as it was. Returns the moved destinations.
fn move_staged_media(staging_dir: &Path, media_dir: &Path) -> ProjectStoreResult<Vec<PathBuf>> {
    let mut moved = Vec::new();
    let result = move_staged_dir(staging_dir, media_dir, &mut moved);
    if result.is_err() {
        remove_files(&moved);
        moved.clear();
    }
    result.map(|()| moved)
}

fn move_staged_dir(from: &Path, to: &Path, moved: &mut Vec<PathBuf>) -> ProjectStoreResult<()> {
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let source = entry.path();
        let destination = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            fs::create_dir_all(&destination)?;
            move_staged_dir(&source, &destination, moved)?;
            continue;
        }
        if destination.exists() {
            return Err(ProjectStoreError::Conflict(format!(
                "The dataset already has a file named '{}'",
                entry.file_name().to_string_lossy()
            )));
        }
        fs::rename(&source, &destination)?;
        moved.push(destination);
    }
    Ok(())
}

fn remove_files(paths: &[PathBuf]) {
    for path in paths {
        let _ = fs::remove_file(path);
    }
}

fn materialize_item(
    project_path: &Path,
    media_dir: &Path,
    modality: &TrainingModality,
    project_id: &str,
    input: TrainingDatasetItemInput,
    item_id: String,
    now: &str,
) -> ProjectStoreResult<TrainingDatasetItem> {
    validate_supported_modality(modality)?;
    // Per-item named captions (`captions: {field: text}`, the Iris trainer's `caption_field(s)`
    // source) ride in the forward-compatible extra bag; refuse a malformed map at the store
    // boundary rather than at the trainer mid-epoch.
    crate::training::iris::validate_item_iris_extras(&input.extra)
        .map_err(ProjectStoreError::BadRequest)?;
    crate::training::iris::curricula::validate_item_split(&input.extra)
        .map_err(ProjectStoreError::BadRequest)?;
    validate_caption_input_mode(input.caption.as_ref())?;
    let reference_ceiling = max_training_reference_images() as usize;
    if input.references.len() > reference_ceiling {
        return Err(ProjectStoreError::BadRequest(format!(
            "Dataset item '{item_id}' carries {} reference images, but training accepts at most {reference_ceiling} reference images per edit item",
            input.references.len()
        )));
    }
    let source = resolve_item_source(project_path, project_id, &input, modality)?;
    let (relative_path, target_path) = store_item_media(&source, media_dir, "", &item_id)?;
    // Instruction-edit pairs (sc-24161): every ordered reference lands under `images/refs/`, named
    // by item id + 1-based ordinal, so the stored order is the order given and a later rename of the
    // item image (`images/<stem>.<ext>`) can never collide with a reference file.
    let mut references = Vec::with_capacity(input.references.len());
    for (index, reference) in input.references.iter().enumerate() {
        let reference_source = resolve_media_source(
            project_path,
            project_id,
            reference.asset_id.as_deref(),
            reference.path.as_deref(),
            modality,
            "Dataset item reference",
        )?;
        let (reference_path, reference_target) = store_item_media(
            &reference_source,
            media_dir,
            "refs/",
            &format!("{item_id}_ref{}", index + 1),
        )?;
        let (mut width, mut height) = (reference_source.width, reference_source.height);
        if width.is_none() || height.is_none() {
            if let Some((file_w, file_h)) =
                crate::media_convert::image_dimensions(&reference_target)
            {
                width = width.or(Some(file_w));
                height = height.or(Some(file_h));
            }
        }
        references.push(TrainingDatasetReference {
            asset_id: reference_source.asset_id,
            path: reference_path,
            display_name: reference
                .display_name
                .clone()
                .filter(|name| !name.trim().is_empty())
                .or(Some(reference_source.display_name)),
            width,
            height,
        });
    }
    let control_image_path = validated_control_image_path(input.control_image_path)?;
    let caption = input.caption.unwrap_or_default();
    // sc-6531 (Dataset Doctor): every item must carry real pixel dimensions + a content hash —
    // the foundation Tier-0 checks (min-resolution, crop-loss, exact-dup) rely on. Prefer
    // caller-/asset-provided dimensions; otherwise read them from the stored file's header
    // (covers path uploads and library assets with no recorded size, and backfills on any
    // re-materialize). The read is header-only and the hash streams the file — neither decodes
    // the image, so core stays codec-free.
    let mut width = input.width.or(source.width);
    let mut height = input.height.or(source.height);
    if width.is_none() || height.is_none() {
        if let Some((file_w, file_h)) = crate::media_convert::image_dimensions(&target_path) {
            width = width.or(Some(file_w));
            height = height.or(Some(file_h));
        }
    }
    let content_hash = crate::media_convert::file_content_hash(&target_path).ok();
    Ok(TrainingDatasetItem {
        id: item_id,
        asset_id: source.asset_id,
        path: relative_path,
        control_image_path,
        references,
        display_name: input.display_name.unwrap_or(source.display_name),
        caption: Caption {
            text: caption.text,
            source: caption.source.unwrap_or(CaptionSource::Manual),
            trigger_words: caption.trigger_words,
            mode: caption.mode,
            updated_at: Some(now.to_owned()),
            extra: Default::default(),
        },
        width,
        height,
        content_hash,
        // Fresh file → no cached Tier-0 scalars yet; the readiness endpoint fills them lazily
        // (and re-fills when content hash or bucket edge changes). sc-6533.
        tier0_scalars: None,
        // Fresh file → no dismissed findings yet (sc-6534).
        quality_ack: None,
        added_at: now.to_owned(),
        extra: forward_compatible_item_extra(input.extra),
    })
}

/// A dataset item returned by the API is also accepted as an update input. Serde's flattened
/// forward-compatible map therefore sees the server-owned output fields that are intentionally
/// absent from [`TrainingDatasetItemInput`]. Do not serialize those stale values beside the freshly
/// computed typed fields: duplicate `addedAt`/`contentHash` keys make the saved manifest unreadable,
/// while cached quality data must never survive rematerializing different bytes.
fn forward_compatible_item_extra(mut extra: ExtraFields) -> ExtraFields {
    for field in ["contentHash", "tier0Scalars", "qualityAck", "addedAt"] {
        extra.remove(field);
    }
    extra
}

/// Keep what the Dataset Doctor already knows about images a save did not change. A save
/// re-materializes every item, so without this one caption edit discards every measurement (the next
/// readiness check then decodes the whole dataset again) and every finding the user dismissed.
///
/// Both records are only valid for the bytes they were made on, so they follow an item only when its
/// freshly computed content hash matches.
fn carry_over_quality_records(previous: &[TrainingDatasetItem], items: &mut [TrainingDatasetItem]) {
    let previous: HashMap<&str, &TrainingDatasetItem> = previous
        .iter()
        .map(|item| (item.id.as_str(), item))
        .collect();
    for item in items {
        let Some(saved) = previous.get(item.id.as_str()) else {
            continue;
        };
        if item.content_hash.is_none() || item.content_hash != saved.content_hash {
            continue;
        }
        item.tier0_scalars = saved.tier0_scalars.clone();
        item.quality_ack = saved.quality_ack.clone();
    }
}

/// The derived image to re-point a dataset item at (sc-6539 one-tap fixes). Produced by a fix that
/// transforms an item's image (e.g. Real-ESRGAN upscale) and persists the result as a new child asset
/// with lineage back to the original; the item is then re-pointed here. The original asset/upload is
/// left untouched, so the fix is reversible by re-pointing back.
#[derive(Debug, Clone, PartialEq)]
pub struct RepointSource {
    /// The derived child asset, when the result was written to the library (the upscale path).
    pub asset_id: Option<String>,
    /// Path (dataset-root-relative) of the materialized derived image for the item.
    pub path: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// SHA-256 of the derived bytes — the new exact-dup / cache key.
    pub content_hash: Option<String>,
}

/// One item to re-point at a derived image (sc-6539). `source_path` is project-relative — the derived
/// child asset the worker wrote; `asset_id` is that child asset (so the item gains library lineage).
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetItemRepoint {
    pub item_id: String,
    pub asset_id: Option<String>,
    pub source_path: String,
}

/// Re-point a dataset item at a derived image (sc-6539 one-tap fixes). Preserves the item's
/// user-facing identity — id and position, display name, caption + trigger words, and `added_at` — and
/// swaps only the underlying source (`asset_id`/`path`/`content_hash`/dimensions). The per-image caches
/// the new bytes invalidate are cleared: `tier0_scalars` (measured on the old pixels) and `quality_ack`
/// (dismissals are content-hash keyed, so they must not carry to different bytes). Pure so the data
/// mutation is unit-tested independently of the transform that produced `source`.
pub fn repoint_item(item: &TrainingDatasetItem, source: RepointSource) -> TrainingDatasetItem {
    TrainingDatasetItem {
        id: item.id.clone(),
        asset_id: source.asset_id,
        path: source.path,
        // The condition was rendered from the OLD pixels — the new bytes invalidate it exactly
        // like tier0_scalars/quality_ack, so clear it (a re-point should re-render). epic 10159.
        control_image_path: None,
        // An edit pair's references are the edit's SOURCES, independent of the target's pixels, so
        // a re-pointed (e.g. upscaled) target keeps them (sc-24161).
        references: item.references.clone(),
        display_name: item.display_name.clone(),
        caption: item.caption.clone(),
        width: source.width,
        height: source.height,
        content_hash: source.content_hash,
        tier0_scalars: None,
        quality_ack: None,
        added_at: item.added_at.clone(),
        extra: item.extra.clone(),
    }
}

#[derive(Debug)]
struct ItemSource {
    path: PathBuf,
    asset_id: Option<String>,
    display_name: String,
    width: Option<u32>,
    height: Option<u32>,
}

fn validated_control_image_path(path: Option<String>) -> ProjectStoreResult<Option<String>> {
    let Some(path) = path.filter(|value| !value.trim().is_empty()) else {
        return Ok(None);
    };
    if !is_safe_relative_path(&path) {
        return Err(ProjectStoreError::BadRequest(
            "Invalid dataset item controlImagePath".to_owned(),
        ));
    }
    Ok(Some(path))
}

fn resolve_item_source(
    project_path: &Path,
    project_id: &str,
    input: &TrainingDatasetItemInput,
    modality: &TrainingModality,
) -> ProjectStoreResult<ItemSource> {
    resolve_media_source(
        project_path,
        project_id,
        input.asset_id.as_deref(),
        input.path.as_deref(),
        modality,
        "Dataset item",
    )
}

/// Resolve one dataset media source — a library `asset_id`, else a project-relative `path` — to a
/// verified in-project file. Shared by item images and their edit-pair references (sc-24161);
/// `label` names which one a refusal is about.
fn resolve_media_source(
    project_path: &Path,
    project_id: &str,
    asset_id: Option<&str>,
    path: Option<&str>,
    modality: &TrainingModality,
    label: &str,
) -> ProjectStoreResult<ItemSource> {
    if let Some(asset_id) = asset_id.filter(|value| !value.is_empty()) {
        return resolve_asset_source(project_path, project_id, asset_id, modality);
    }
    let relative_path = path
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            ProjectStoreError::BadRequest(format!("{label} assetId or path is required"))
        })?;
    if !is_safe_relative_path(relative_path) {
        return Err(ProjectStoreError::BadRequest(format!(
            "Invalid {} path",
            label.to_ascii_lowercase()
        )));
    }
    let root = fs::canonicalize(project_path)?;
    let path = fs::canonicalize(project_path.join(relative_path)).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ProjectStoreError::NotFound(format!("{label} file not found"))
        } else {
            ProjectStoreError::Io(error)
        }
    })?;
    if !path.starts_with(&root) || !path.is_file() {
        return Err(ProjectStoreError::BadRequest(format!(
            "Invalid {} path",
            label.to_ascii_lowercase()
        )));
    }
    ensure_supported_item_mime(&path, modality)?;
    Ok(ItemSource {
        display_name: input_display_name(&path),
        path,
        asset_id: None,
        width: None,
        height: None,
    })
}

/// Copy (or, for a valid-but-unsupported format, transcode to PNG) one resolved source into the
/// dataset media dir as `<media_dir>/<subdir><stem><ext>`, returning its dataset-root-relative path
/// (`images/<subdir><stem><ext>`) and absolute location.
///
/// sc-6143: a valid-but-unsupported image (AVIF/HEIC/HEIF/TIFF/BMP/GIF) is normalized to lossless
/// PNG as it lands in the dataset. Uploads are normalized at import, but a dataset built from a
/// library asset or a project-relative path copies the bytes verbatim — so without this an AVIF
/// reaches the dataset's `images/` and breaks BOTH actual training (the trainer reads dataset
/// images straight through the engine, with no decode backstop) and the Dataset Doctor. Format is
/// sniffed by content, never the extension; a file we cannot sniff (e.g. SVG) passes through with
/// its original extension.
fn store_item_media(
    source: &ItemSource,
    media_dir: &Path,
    subdir: &str,
    stem: &str,
) -> ProjectStoreResult<(String, PathBuf)> {
    let ingested = crate::media_convert::ingest_image(
        &source.path,
        &media_dir.join(format!("{subdir}{stem}")),
    )?;
    let relative_path = format!("images/{subdir}{stem}.{}", ingested.extension);
    Ok((relative_path, ingested.path))
}

fn resolve_asset_source(
    project_path: &Path,
    project_id: &str,
    asset_id: &str,
    modality: &TrainingModality,
) -> ProjectStoreResult<ItemSource> {
    if !is_safe_id(asset_id) {
        return Err(ProjectStoreError::BadRequest("Invalid asset ID".to_owned()));
    }
    let connection = connect_project_db_migrated(project_path)?;
    let (file_path, sidecar_path): (String, Option<String>) = connection
        .query_row(
            "select file_path, sidecar_path from assets where id = ?1",
            params![asset_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .map_err(|error| match error {
            rusqlite::Error::QueryReturnedNoRows => {
                ProjectStoreError::NotFound("Asset not found".to_owned())
            }
            other => ProjectStoreError::Sqlite(other),
        })?;
    let sidecar = sidecar_path
        .map(|path| project_path.join(path))
        .unwrap_or_else(|| {
            project_path
                .join(&file_path)
                .with_extension("sceneworks.json")
        });
    let asset: Value = read_json(&sidecar)?;
    if asset.get("projectId").and_then(Value::as_str) != Some(project_id) {
        return Err(ProjectStoreError::BadRequest(
            "Asset belongs to a different project".to_owned(),
        ));
    }
    let expected_type = match modality {
        TrainingModality::Image => "image",
        _ => {
            return Err(ProjectStoreError::BadRequest(
                "Only image training datasets are supported".to_owned(),
            ))
        }
    };
    if asset.get("type").and_then(Value::as_str) != Some(expected_type) {
        return Err(ProjectStoreError::BadRequest(
            "Training dataset items must be image assets".to_owned(),
        ));
    }
    let root = fs::canonicalize(project_path)?;
    let path = fs::canonicalize(project_path.join(&file_path))?;
    if !path.starts_with(&root) || !path.is_file() {
        return Err(ProjectStoreError::BadRequest(
            "Invalid asset file path".to_owned(),
        ));
    }
    Ok(ItemSource {
        path,
        asset_id: Some(asset_id.to_owned()),
        display_name: asset
            .get("displayName")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| input_display_name(Path::new(&file_path))),
        width: optional_u32(asset.pointer("/file/width")),
        height: optional_u32(asset.pointer("/file/height")),
    })
}

fn validated_dataset_name(name: &str) -> ProjectStoreResult<String> {
    let name = name.trim();
    if name.is_empty() {
        return Err(ProjectStoreError::BadRequest(
            "Training dataset name is required".to_owned(),
        ));
    }
    if name.chars().count() > 120 {
        return Err(ProjectStoreError::BadRequest(
            "Training dataset name must be at most 120 characters".to_owned(),
        ));
    }
    Ok(name.to_owned())
}

fn validate_supported_modality(modality: &TrainingModality) -> ProjectStoreResult<()> {
    match modality {
        TrainingModality::Image => Ok(()),
        _ => Err(ProjectStoreError::BadRequest(
            "Only image training datasets are supported".to_owned(),
        )),
    }
}

fn ensure_supported_item_mime(path: &Path, modality: &TrainingModality) -> ProjectStoreResult<()> {
    validate_supported_modality(modality)?;
    let mime = mime_guess::from_path(path).first_raw().unwrap_or_default();
    if !mime.starts_with("image/") {
        return Err(ProjectStoreError::BadRequest(
            "Training dataset items must be image files".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn ensure_dataset_project(
    project_id: &str,
    dataset: &TrainingDataset,
) -> ProjectStoreResult<()> {
    if dataset.project_id.as_deref() != Some(project_id) {
        return Err(ProjectStoreError::NotFound(
            "Training dataset not found".to_owned(),
        ));
    }
    Ok(())
}

pub fn ensure_training_dataset_table(project_path: &Path) -> ProjectStoreResult<()> {
    // Route through the shared helper: it applies the version-gated comprehensive
    // migration (so the training path stops replaying DDL on every call — the
    // table is created either way) AND sets the same busy_timeout as every other
    // opener (sc-11202 / F-026).
    connect_project_db_migrated(project_path).map(|_| ())
}

pub fn apply_training_dataset_migrations(connection: &Connection) -> ProjectStoreResult<()> {
    connection.execute_batch(
        "
        create table if not exists training_datasets (
          id text primary key,
          project_id text not null,
          name text not null,
          modality text not null,
          status text not null,
          version integer not null,
          item_count integer not null default 0,
          character_id text,
          file_path text not null,
          created_at text not null,
          updated_at text not null
        );
        create index if not exists idx_training_datasets_project_updated
          on training_datasets(project_id, updated_at);
        ",
    )?;
    ensure_training_dataset_column(connection, "item_count", "integer not null default 0")?;
    ensure_training_dataset_column(connection, "character_id", "text")?;
    Ok(())
}

fn list_dataset_summaries_from_index(
    project_path: &Path,
    project_id: &str,
) -> ProjectStoreResult<Vec<TrainingDatasetSummary>> {
    let connection = connect_project_db_migrated(project_path)?;
    let mut statement = connection.prepare(
        "
        select id, project_id, name, modality, status, version, item_count, created_at, updated_at, file_path, character_id
          from training_datasets
         where project_id = ?1
         order by updated_at desc, name asc
        ",
    )?;
    let rows = statement
        .query_map(params![project_id], |row| {
            let item_count: i64 = row.get(6)?;
            Ok((
                TrainingDatasetSummary {
                    id: row.get(0)?,
                    project_id: row.get(1)?,
                    name: row.get(2)?,
                    modality: parse_string_enum(&row.get::<_, String>(3)?),
                    status: parse_string_enum(&row.get::<_, String>(4)?),
                    version: row.get(5)?,
                    item_count: usize::try_from(item_count).unwrap_or(0),
                    created_at: row.get(7)?,
                    updated_at: row.get(8)?,
                    cover_path: None,
                    character_id: row.get::<_, Option<String>>(10)?,
                },
                row.get::<_, Option<String>>(9)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    let summaries = rows
        .into_iter()
        .map(|(mut summary, manifest_rel)| {
            summary.cover_path = manifest_rel
                .as_deref()
                .and_then(|rel| resolve_dataset_cover(project_path, &summary.id, rel));
            summary
        })
        .collect();
    Ok(summaries)
}

/// Project-relative path to a dataset's first item image, read from its on-disk
/// manifest. Powers the dataset list thumbnail (sc-2025) without storing a
/// denormalized column. `None` when the manifest is unreadable or item-less.
fn resolve_dataset_cover(
    project_path: &Path,
    dataset_id: &str,
    manifest_rel: &str,
) -> Option<String> {
    let manifest = read_json(&project_path.join(manifest_rel)).ok()?;
    let item_path = manifest
        .get("items")?
        .as_array()?
        .first()?
        .get("path")?
        .as_str()?;
    if !is_safe_relative_path(item_path) {
        return None;
    }
    relative_string(
        project_path,
        &dataset_root(project_path, dataset_id).join(item_path),
    )
    .ok()
}

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_DATASET_INDEX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Make the next `index_dataset` call on this thread fail, as a locked or full SQLite would.
#[cfg(test)]
pub(crate) fn fail_next_training_dataset_index() {
    FAIL_NEXT_DATASET_INDEX.with(|fail| fail.set(true));
}

fn index_dataset(
    project_path: &Path,
    dataset: &TrainingDataset,
    manifest_path: &Path,
) -> ProjectStoreResult<()> {
    #[cfg(test)]
    if FAIL_NEXT_DATASET_INDEX.with(|fail| fail.replace(false)) {
        return Err(ProjectStoreError::Io(io::Error::other(
            "injected training dataset index failure",
        )));
    }
    ensure_training_dataset_table(project_path)?;
    let rel_path = relative_string(project_path, manifest_path)?;
    let mut db = connect_project_db_migrated(project_path)?;
    let connection = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    connection.execute(
        "
        insert or replace into training_datasets (
          id, project_id, name, modality, status, version, item_count, character_id, file_path, created_at, updated_at
        ) values (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
        ",
        params![
            dataset.id,
            dataset.project_id.as_deref().unwrap_or_default(),
            dataset.name,
            dataset.modality.as_str(),
            dataset.status.as_str(),
            dataset.version,
            i64::try_from(dataset.items.len()).unwrap_or(i64::MAX),
            dataset.character_id,
            rel_path,
            dataset.created_at,
            dataset.updated_at,
        ],
    )?;
    connection.commit()?;
    Ok(())
}

fn remove_dataset_index(project_path: &Path, dataset_id: &str) -> ProjectStoreResult<()> {
    ensure_training_dataset_table(project_path)?;
    let mut db = connect_project_db_migrated(project_path)?;
    let connection = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    connection.execute(
        "delete from training_datasets where id = ?1",
        params![dataset_id],
    )?;
    connection.commit()?;
    Ok(())
}

fn ensure_training_dataset_column(
    connection: &Connection,
    column: &str,
    definition: &str,
) -> ProjectStoreResult<()> {
    // Thin fixed-table wrapper over the shared store_util helper (sc-4271).
    ensure_column(connection, "training_datasets", column, definition)?;
    Ok(())
}

pub(crate) fn dataset_root(project_path: &Path, dataset_id: &str) -> PathBuf {
    project_path
        .join("training")
        .join("datasets")
        .join(dataset_id)
}

fn dataset_manifest_path(project_path: &Path, dataset_id: &str) -> PathBuf {
    dataset_root(project_path, dataset_id).join(DATASET_MANIFEST_NAME)
}

fn dataset_embeddings_path(project_path: &Path, dataset_id: &str) -> PathBuf {
    dataset_root(project_path, dataset_id).join(DATASET_EMBEDDINGS_NAME)
}

fn dataset_faces_path(project_path: &Path, dataset_id: &str) -> PathBuf {
    dataset_root(project_path, dataset_id).join(DATASET_FACES_NAME)
}

const TEMP_MEDIA_PREFIX: &str = "images.tmp-";

/// How long a save waits for whoever is reading the dataset's images.
const MEDIA_UNLOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// Run a directory operation, waiting out readers of the files inside it. Windows refuses to rename a
/// directory while any file in it is open, and a large dataset always has some: the Dataset Doctor,
/// thumbnails, a worker job, antivirus.
fn when_unlocked(operation: impl Fn() -> std::io::Result<()>) -> std::io::Result<()> {
    let deadline = Instant::now() + MEDIA_UNLOCK_TIMEOUT;
    loop {
        match operation() {
            Err(error) if is_locked_by_reader(&error) && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            result => return result,
        }
    }
}

/// `ERROR_ACCESS_DENIED` (what a directory rename reports) or `ERROR_SHARING_VIOLATION`. Elsewhere open
/// files do not block these operations, so a refusal is a real one.
fn is_locked_by_reader(error: &std::io::Error) -> bool {
    cfg!(windows) && matches!(error.raw_os_error(), Some(5 | 32))
}

/// Remove image copies that earlier failed saves left behind; each is as large as the dataset. The
/// caller holds the project lock, so no other save is still filling one.
fn remove_abandoned_media_copies(dataset_root: &Path) {
    let Ok(entries) = fs::read_dir(dataset_root) else {
        return;
    };
    for entry in entries.flatten() {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(TEMP_MEDIA_PREFIX))
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn media_swap_error(error: std::io::Error) -> ProjectStoreError {
    if is_locked_by_reader(&error) {
        return ProjectStoreError::Conflict(
            "The dataset was not saved because its images are in use. Wait for any running dataset \
             check or job to finish, then save again."
                .to_owned(),
        );
    }
    ProjectStoreError::Io(error)
}

fn replace_dataset_media_dir(
    dataset_root: &Path,
    temp_media_dir: &Path,
) -> ProjectStoreResult<Option<PathBuf>> {
    let media_dir = dataset_root.join("images");
    let backup_dir = dataset_root.join(format!("images.backup-{}", random_hex(8)?));
    if media_dir.exists() {
        when_unlocked(|| fs::rename(&media_dir, &backup_dir)).map_err(media_swap_error)?;
    }
    match when_unlocked(|| fs::rename(temp_media_dir, &media_dir)) {
        Ok(()) => Ok(backup_dir.exists().then_some(backup_dir)),
        Err(error) => {
            if backup_dir.exists() {
                let _ = when_unlocked(|| fs::rename(&backup_dir, &media_dir));
            }
            Err(media_swap_error(error))
        }
    }
}

fn rollback_dataset_media_dir(dataset_root: &Path, backup_media_dir: Option<&Path>) {
    let media_dir = dataset_root.join("images");
    let _ = when_unlocked(|| fs::remove_dir_all(&media_dir));
    if let Some(backup_media_dir) = backup_media_dir {
        let _ = when_unlocked(|| fs::rename(backup_media_dir, &media_dir));
    }
}

fn read_dataset(path: &Path) -> ProjectStoreResult<TrainingDataset> {
    let payload = fs::read_to_string(path)?;
    let mut dataset: TrainingDataset = serde_json::from_str(&payload)?;
    // sc-6531 (Dataset Doctor): lazily backfill dimensions for items written before we measured
    // them, so *every* item carries accurate width/height (the foundation Tier-0 relies on). The
    // manifest lives at `<dataset_root>/<manifest>`, so its parent is the dataset root the item
    // paths are relative to. Header-only reads, in-memory only — a read never rewrites the
    // manifest; a later save persists the filled values opportunistically. The `is_some` guard
    // makes this zero-I/O once dimensions are present (the steady state after this ships).
    if let Some(dataset_root) = path.parent() {
        backfill_missing_dimensions(dataset_root, &mut dataset);
    }
    Ok(dataset)
}

/// Fill absent `width`/`height` on dataset items from their on-disk image headers (sc-6531).
/// Skips items that already have both dimensions or whose stored path is unsafe; a missing or
/// unreadable file leaves the item untouched (best-effort, never fails the read).
fn backfill_missing_dimensions(dataset_root: &Path, dataset: &mut TrainingDataset) {
    for item in &mut dataset.items {
        if item.width.is_some() && item.height.is_some() {
            continue;
        }
        if !is_safe_relative_path(&item.path) {
            continue;
        }
        if let Some((width, height)) =
            crate::media_convert::image_dimensions(&dataset_root.join(&item.path))
        {
            item.width = item.width.or(Some(width));
            item.height = item.height.or(Some(height));
        }
    }
}

fn write_text(path: &Path, payload: &str) -> ProjectStoreResult<()> {
    atomic_write(path, payload.as_bytes())
}

pub(crate) fn dataset_item_path(
    project_path: &Path,
    dataset: &TrainingDataset,
    item: &TrainingDatasetItem,
) -> ProjectStoreResult<PathBuf> {
    if !is_safe_relative_path(&item.path) {
        return Err(ProjectStoreError::BadRequest(
            "Invalid training dataset item path".to_owned(),
        ));
    }
    let path = dataset_root(project_path, &dataset.id).join(&item.path);
    let root = fs::canonicalize(project_path)?;
    let canonical = fs::canonicalize(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ProjectStoreError::NotFound("Training dataset item file not found".to_owned())
        } else {
            ProjectStoreError::Io(error)
        }
    })?;
    if !canonical.starts_with(root) || !canonical.is_file() {
        return Err(ProjectStoreError::BadRequest(
            "Invalid training dataset item path".to_owned(),
        ));
    }
    Ok(path)
}

fn is_safe_file_stem(value: &str) -> bool {
    let value = value.trim();
    crate::ids::is_safe_id_with_max(value, 96)
}

fn display_name_for_rename(
    input: &Option<String>,
    relative_path: &str,
) -> ProjectStoreResult<String> {
    match input.as_deref().map(str::trim) {
        Some(value) if value.chars().count() > 160 => Err(ProjectStoreError::BadRequest(
            "Training dataset display name must be at most 160 characters".to_owned(),
        )),
        Some(value) if !value.is_empty() => Ok(value.to_owned()),
        _ => Ok(input_display_name(Path::new(relative_path))),
    }
}

fn input_display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty())
        .unwrap_or("dataset-item")
        .to_owned()
}

fn optional_u32(value: Option<&Value>) -> Option<u32> {
    value
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_quality::Tier0Scalars;
    use serde_json::json;

    fn item(id: &str, content_hash: &str) -> TrainingDatasetItem {
        TrainingDatasetItem {
            id: id.to_owned(),
            asset_id: None,
            path: format!("images/{id}.png"),
            control_image_path: None,
            references: Vec::new(),
            display_name: id.to_owned(),
            caption: Caption {
                text: String::new(),
                source: CaptionSource::Manual,
                trigger_words: Vec::new(),
                mode: None,
                updated_at: None,
                extra: Default::default(),
            },
            width: Some(512),
            height: Some(512),
            content_hash: Some(content_hash.to_owned()),
            tier0_scalars: None,
            quality_ack: None,
            added_at: utc_now(),
            extra: Default::default(),
        }
    }

    fn saved_dataset(project_path: &Path) -> TrainingDatasetStore {
        let dataset = TrainingDataset {
            schema_version: TRAINING_CONTRACT_SCHEMA_VERSION,
            id: "ds_test".to_owned(),
            version: 1,
            project_id: Some("proj".to_owned()),
            character_id: None,
            name: "Test".to_owned(),
            modality: TrainingModality::Image,
            status: TrainingDatasetStatus::Draft,
            created_at: utc_now(),
            updated_at: utc_now(),
            items: vec![item("item_1", "h1"), item("item_2", "h2")],
            extra: Default::default(),
        };
        let store = TrainingDatasetStore::new(project_path.to_path_buf());
        store.save_dataset(&dataset).expect("save dataset");
        store
    }

    fn saved_catalog_video_dataset(project_path: &Path) -> (TrainingDatasetStore, PathBuf) {
        let store = saved_dataset(project_path);
        let mut dataset = store.get_dataset("proj", "ds_test").unwrap();
        dataset.modality = TrainingModality::Video;
        dataset.extra.insert(
            "catalogMaterialization".to_owned(),
            json!({"mode":"kept-local-videos", "catalog":{"id":"cat_test"}}),
        );
        let videos = dataset_root(project_path, &dataset.id).join("videos");
        fs::create_dir(&videos).unwrap();
        for item in &mut dataset.items {
            item.path = format!("videos/{}.mp4", item.id);
            item.content_hash = Some(sha256_bytes(item.id.as_bytes()));
            item.extra.insert(
                "videoSource".to_owned(),
                json!({"catalogId":"cat_test", "recordId": item.id}),
            );
            fs::write(videos.join(format!("{}.mp4", item.id)), &item.id).unwrap();
        }
        store.save_dataset(&dataset).unwrap();
        (store, videos)
    }

    #[test]
    fn video_dataset_edit_removes_only_unreferenced_owned_clips() {
        let temp = tempfile::tempdir().unwrap();
        let (store, videos) = saved_catalog_video_dataset(temp.path());
        let mut dataset = store.get_dataset("proj", "ds_test").unwrap();
        let mut alias = dataset.items[0].clone();
        alias.id = "alias".to_owned();
        alias.path = "training/datasets/ds_test/videos//./ITEM_1.mp4".to_owned();
        let mut legacy = item("legacy", &sha256_bytes(b"legacy bytes"));
        legacy.path = "videos/legacy.mp4".to_owned();
        fs::write(videos.join("legacy.mp4"), b"legacy bytes").unwrap();
        dataset.items.extend([alias, legacy]);
        store.save_dataset(&dataset).unwrap();

        let invalid = serde_json::from_value(json!({"items":[{"id":"missing"}]})).unwrap();
        assert!(store.update_dataset("proj", "ds_test", invalid).is_err());
        assert_eq!(store.get_dataset("proj", "ds_test").unwrap(), dataset);
        assert!(videos.join("item_2.mp4").is_file());

        let edit = serde_json::from_value(json!({"name":"Changed", "characterId":"subject", "items":[{"id":"alias", "caption":{"text":"Visible movement"}}]})).unwrap();
        let edited = store.update_dataset("proj", "ds_test", edit).unwrap();
        assert_eq!(edited.name, "Changed");
        assert_eq!(edited.version, dataset.version + 1);
        assert_eq!(edited.character_id.as_deref(), Some("subject"));
        assert_eq!(edited.items.len(), 1);
        assert_eq!(edited.items[0].caption.text, "Visible movement");
        assert_eq!(fs::read(videos.join("item_1.mp4")).unwrap(), b"item_1");
        assert_eq!(
            fs::read(videos.join("legacy.mp4")).unwrap(),
            b"legacy bytes"
        );
        assert!(!videos.join("item_2.mp4").exists());
        assert_eq!(store.get_dataset("proj", "ds_test").unwrap(), edited);
        assert!(!edited.extra.contains_key(PENDING_VIDEO_REMOVALS));
    }

    #[cfg(unix)]
    #[test]
    fn video_dataset_edit_retries_cleanup_without_unlinking_outside_media() {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let (store, videos) = saved_catalog_video_dataset(temp.path());
        let displaced = videos.with_file_name("saved-videos");
        fs::rename(&videos, &displaced).unwrap();
        let source = outside.path().join("item_2.mp4");
        fs::write(&source, b"item_2").unwrap();
        std::os::unix::fs::symlink(outside.path(), &videos).unwrap();

        let edit = serde_json::from_value(json!({"items":[{"id":"item_1"}]})).unwrap();
        let edited = store.update_dataset("proj", "ds_test", edit).unwrap();
        assert_eq!(edited.items.len(), 1);
        assert_eq!(store.get_dataset("proj", "ds_test").unwrap(), edited);
        assert_eq!(
            edited.extra[PENDING_VIDEO_REMOVALS]["item_2"]["sha256"],
            sha256_bytes(b"item_2")
        );
        assert_eq!(fs::read(&source).unwrap(), b"item_2");
        assert!(displaced.join("item_2.mp4").is_file());

        fs::remove_file(&videos).unwrap();
        fs::rename(&displaced, &videos).unwrap();
        // A later save retries the committed cleanup, without needing a stale copy of the edit.
        let edit = serde_json::from_value(json!({"name":"Reopened"})).unwrap();
        let reopened = store.update_dataset("proj", "ds_test", edit).unwrap();
        assert_eq!(reopened.items, edited.items);
        assert_eq!(reopened.version, edited.version);
        assert_eq!(reopened.name, "Reopened");
        assert_eq!(
            reopened.extra["catalogMaterialization"],
            edited.extra["catalogMaterialization"]
        );
        assert!(!reopened.extra.contains_key(PENDING_VIDEO_REMOVALS));
        assert!(!videos.join("item_2.mp4").exists());
        assert_eq!(fs::read(&source).unwrap(), b"item_2");
    }

    #[cfg(unix)]
    #[test]
    fn external_catalog_output_refuses_a_workspace_alias_changed_before_publication() {
        let scratch = tempfile::tempdir().unwrap();
        let original = scratch.path().join("original");
        let redirected = scratch.path().join("redirected");
        let alias = scratch.path().join("workspace");
        fs::create_dir(&original).unwrap();
        fs::create_dir(&redirected).unwrap();
        std::os::unix::fs::symlink(&original, &alias).unwrap();
        let output = ExternalDatasetOutput::create(&alias, "ds_test", "images", None).unwrap();
        output
            .media
            .write_new("item_1.png", b"staged image")
            .unwrap();
        let fixture = tempfile::tempdir().unwrap();
        let dataset = saved_dataset(fixture.path())
            .get_dataset("proj", "ds_test")
            .unwrap();
        fs::remove_file(&alias).unwrap();
        std::os::unix::fs::symlink(&redirected, &alias).unwrap();

        assert!(matches!(
            output.publish(&alias, &dataset),
            Err(ProjectStoreError::Conflict(_))
        ));
        output.cleanup(&dataset.id);

        assert!(!dataset_root(&original, &dataset.id).exists());
        assert!(!original.join("project.db").exists());
        assert!(fs::read_dir(&redirected).unwrap().next().is_none());
    }

    #[test]
    fn dataset_move_carries_captions_references_and_sidecars_without_source_asset_links() {
        let source = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        let store = saved_dataset(source.path());
        let mut original = store.get_dataset("proj", "ds_test").unwrap();
        original.character_id = Some("source-character".to_owned());
        original.items[0].asset_id = Some("source-asset".to_owned());
        original.items[0].caption.text = "My caption".to_owned();
        original.items[0].references.push(TrainingDatasetReference {
            asset_id: Some("reference-asset".to_owned()),
            path: "images/reference.png".to_owned(),
            display_name: Some("Reference".to_owned()),
            width: Some(512),
            height: Some(512),
        });
        store.save_dataset(&original).unwrap();
        let root = dataset_root(source.path(), "ds_test");
        fs::create_dir_all(root.join("images")).unwrap();
        for file in ["item_1.png", "item_2.png", "reference.png", "item_1.txt"] {
            fs::write(root.join("images").join(file), file.as_bytes()).unwrap();
        }
        fs::write(root.join(DATASET_EMBEDDINGS_NAME), b"embedding data").unwrap();
        let moved = store
            .move_dataset("proj", "ds_test", destination.path(), "other", 1)
            .unwrap();
        let destination_store = TrainingDatasetStore::new(destination.path());
        assert_eq!(
            destination_store.get_dataset("other", "ds_test").unwrap(),
            moved
        );
        assert!(store.list_datasets("proj").unwrap().is_empty());
        assert_eq!(
            destination_store.list_datasets("other").unwrap()[0].item_count,
            2
        );
        assert!(moved.character_id.is_none());
        assert!(moved.items[0].asset_id.is_none());
        assert!(moved.items[0].references[0].asset_id.is_none());
        assert_eq!(moved.items[0].caption, original.items[0].caption);
        assert_eq!(moved.items[0].references[0].path, "images/reference.png");
        assert!(!root.exists());
        let root = dataset_root(destination.path(), "ds_test");
        assert_eq!(
            fs::read(root.join(DATASET_EMBEDDINGS_NAME)).unwrap(),
            b"embedding data"
        );
        assert_eq!(
            fs::read(root.join("images/item_1.txt")).unwrap(),
            b"item_1.txt"
        );
    }

    #[test]
    fn dataset_move_refuses_collision_without_changing_either_copy() {
        let source = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        let store = saved_dataset(source.path());
        let original = store.get_dataset("proj", "ds_test").unwrap();
        let root = dataset_root(destination.path(), "ds_test");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("keep.txt"), b"existing data").unwrap();
        assert!(matches!(
            store.move_dataset("proj", "ds_test", destination.path(), "other", 1),
            Err(ProjectStoreError::Conflict(_))
        ));
        assert_eq!(store.get_dataset("proj", "ds_test").unwrap(), original);
        assert_eq!(fs::read(root.join("keep.txt")).unwrap(), b"existing data");
    }

    #[test]
    fn dataset_move_restores_the_source_when_its_index_update_fails() {
        let source = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        let store = saved_dataset(source.path());
        let original = store.get_dataset("proj", "ds_test").unwrap();
        let db = connect_project_db_migrated(source.path()).unwrap();
        db.execute_batch("create trigger refuse_dataset_delete before delete on training_datasets begin select raise(FAIL, 'forced index failure'); end;").unwrap();
        assert!(store
            .move_dataset("proj", "ds_test", destination.path(), "other", 1)
            .is_err());
        assert_eq!(store.get_dataset("proj", "ds_test").unwrap(), original);
        assert_eq!(store.list_datasets("proj").unwrap().len(), 1);
        assert!(!dataset_root(destination.path(), "ds_test").exists());
        assert!(TrainingDatasetStore::new(destination.path())
            .list_datasets("other")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn caption_sidecars_skip_empty_captions_and_remove_cleared_sidecars() {
        let dir = tempfile::tempdir().expect("temp dir");
        ensure_training_dataset_table(dir.path()).expect("init dataset table");
        let store = saved_dataset(dir.path());
        let images = dataset_root(dir.path(), "ds_test").join("images");
        fs::create_dir_all(&images).unwrap();
        fs::write(images.join("item_1.png"), b"image").unwrap();
        fs::write(images.join("item_2.png"), b"image").unwrap();
        let write = |items| {
            store
                .write_caption_sidecars(
                    "proj",
                    "ds_test",
                    TrainingDatasetCaptionSidecarsInput { items },
                )
                .expect("write sidecars")
        };
        assert!(write(Vec::new()).sidecars.is_empty());
        assert!(!images.join("item_1.txt").exists());
        assert!(!images.join("item_2.txt").exists());

        let patch = |text: &str| TrainingDatasetCaptionSidecarItemInput {
            item_id: "item_1".to_owned(),
            caption: CaptionInput {
                text: text.to_owned(),
                source: Some(CaptionSource::Auto),
                trigger_words: Vec::new(),
                mode: Some(CaptionMode::Default),
            },
        };
        let result = write(vec![patch("a portrait")]);
        assert_eq!(result.sidecars.len(), 1);
        assert_eq!(result.sidecars[0].item_id, "item_1");
        assert_eq!(
            fs::read_to_string(images.join("item_1.txt")).unwrap(),
            "a portrait\n"
        );
        assert!(!images.join("item_2.txt").exists());

        // Also clean up the newline-only files older versions wrote for uncaptioned images.
        fs::write(images.join("item_2.txt"), "\n").unwrap();
        assert!(write(vec![patch(" \n\t")]).sidecars.is_empty());
        assert!(!images.join("item_1.txt").exists());
        assert!(!images.join("item_2.txt").exists());
        assert!(write(Vec::new()).sidecars.is_empty());
    }

    #[test]
    fn dataset_save_preserves_background_captions_and_sidecars_but_allows_explicit_clear() {
        let dir = tempfile::tempdir().unwrap();
        ensure_training_dataset_table(dir.path()).unwrap();
        let store = saved_dataset(dir.path());
        let images = dataset_root(dir.path(), "ds_test").join("images");
        fs::create_dir_all(&images).unwrap();
        fs::write(images.join("item_1.png"), b"png-bytes").unwrap();
        let generated = json!({ "text": "a portrait", "source": "auto", "triggerWords": ["person"], "mode": "subjectOnly" });
        fs::write(images.join("item_2.png"), b"png-bytes").unwrap();
        store
            .write_caption_sidecars(
                "proj",
                "ds_test",
                serde_json::from_value(json!({
                    "items": [{ "itemId": "item_1", "caption": generated }]
                }))
                .unwrap(),
            )
            .unwrap();
        let mut payload = json!({
            "name": "Renamed",
            "preserveCaptionItemIds": ["item_1"],
            "items": [{ "id": "item_1", "path": "training/datasets/ds_test/images/item_1.png", "caption": { "text": "", "source": "manual" } }]
        });
        // The stale empty caption must never overwrite the caption written after the editor loaded.
        for _ in 0..2 {
            let saved = store
                .update_dataset(
                    "proj",
                    "ds_test",
                    serde_json::from_value(payload.clone()).unwrap(),
                )
                .unwrap();
            assert_eq!(saved.items[0].caption.text, "a portrait");
            assert_eq!(saved.items[0].caption.mode, Some(CaptionMode::SubjectOnly));
            assert_eq!(
                fs::read_to_string(images.join("item_1.txt")).unwrap(),
                "person, a portrait\n"
            );
        }
        payload["preserveCaptionItemIds"] = json!([]);
        let cleared = store
            .update_dataset("proj", "ds_test", serde_json::from_value(payload).unwrap())
            .unwrap();
        assert!(cleared.items[0].caption.text.is_empty());
        assert!(!images.join("item_1.txt").exists());
    }

    #[test]
    fn dataset_save_keeps_quality_records_only_for_unchanged_images() {
        let dir = tempfile::tempdir().unwrap();
        ensure_training_dataset_table(dir.path()).unwrap();
        let store = saved_dataset(dir.path());
        let images = dataset_root(dir.path(), "ds_test").join("images");
        fs::create_dir_all(&images).unwrap();
        fs::write(images.join("item_1.png"), b"first").unwrap();
        fs::write(images.join("item_2.png"), b"second").unwrap();
        let save = || {
            let payload = json!({ "items": [
                { "id": "item_1", "path": "training/datasets/ds_test/images/item_1.png",
                  "caption": { "text": "edited", "source": "manual" } },
                { "id": "item_2", "path": "training/datasets/ds_test/images/item_2.png" },
            ]});
            store
                .update_dataset("proj", "ds_test", serde_json::from_value(payload).unwrap())
                .unwrap()
        };
        let hashes = save()
            .items
            .iter()
            .map(|item| item.content_hash.clone().unwrap())
            .collect::<Vec<_>>();
        store
            .cache_tier0_scalars(
                "proj",
                "ds_test",
                &[
                    ("item_1".to_owned(), cache_entry(&hashes[0], 512)),
                    ("item_2".to_owned(), cache_entry(&hashes[1], 512)),
                ],
            )
            .unwrap();
        let mut dataset = store.get_dataset("proj", "ds_test").unwrap();
        for item in &mut dataset.items {
            item.quality_ack = Some(QualityAck {
                content_hash: item.content_hash.clone().unwrap(),
                caption_hash: None,
                checks: vec![QualityCheck::Blur],
            });
        }
        store.save_dataset(&dataset).unwrap();

        fs::write(images.join("item_2.png"), b"replaced").unwrap();
        let saved = save();
        assert!(saved.items[0].tier0_scalars.is_some());
        assert!(saved.items[0].quality_ack.is_some());
        assert!(saved.items[1].tier0_scalars.is_none());
        assert!(saved.items[1].quality_ack.is_none());
    }

    /// Windows refuses to rename a directory while any file inside it is open, so a save that lands
    /// while something reads the images has to wait for it rather than fail.
    #[test]
    fn dataset_save_waits_for_a_reader_and_leaves_no_copies_behind() {
        let dir = tempfile::tempdir().unwrap();
        ensure_training_dataset_table(dir.path()).unwrap();
        let store = saved_dataset(dir.path());
        let root = dataset_root(dir.path(), "ds_test");
        let images = root.join("images");
        fs::create_dir_all(&images).unwrap();
        fs::write(images.join("item_1.png"), b"first").unwrap();
        fs::create_dir_all(root.join("images.tmp-0000000000000000")).unwrap();

        let reader = fs::File::open(images.join("item_1.png")).unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(400));
            drop(reader);
        });
        let payload = json!({ "items": [
            { "id": "item_1", "path": "training/datasets/ds_test/images/item_1.png" },
        ]});
        let saved = store
            .update_dataset("proj", "ds_test", serde_json::from_value(payload).unwrap())
            .expect("the save waits for the reader");
        release.join().unwrap();

        assert_eq!(saved.items.len(), 1);
        assert_eq!(fs::read(images.join("item_1.png")).unwrap(), b"first");
        let copies: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.starts_with("images."))
            .collect();
        assert!(copies.is_empty(), "{copies:?}");
    }

    fn id_input(id: Option<&str>) -> TrainingDatasetItemInput {
        serde_json::from_value(json!({ "id": id, "path": "x.png" })).unwrap()
    }

    #[test]
    fn assign_item_ids_skips_ids_kept_items_already_hold() {
        // The editor resends saved items with their IDs and new images without one; a new image
        // in position 2 must not take `item_0002` from a kept item later in the list.
        let inputs = [
            id_input(Some("item_0003")),
            id_input(None),
            id_input(Some("item_0002")),
            id_input(None),
        ];
        assert_eq!(
            assign_item_ids(inputs.iter()).unwrap(),
            ["item_0003", "item_0004", "item_0002", "item_0005"]
        );
        // Positional IDs are unchanged when free (fresh create).
        let fresh = [id_input(None), id_input(None)];
        assert_eq!(
            assign_item_ids(fresh.iter()).unwrap(),
            ["item_0001", "item_0002"]
        );
        // Genuinely duplicated explicit IDs are still refused.
        let dupes = [id_input(Some("same")), id_input(Some("same"))];
        assert!(matches!(
            assign_item_ids(dupes.iter()),
            Err(ProjectStoreError::BadRequest(detail)) if detail == "Training dataset item IDs must be unique"
        ));
    }

    #[test]
    fn dataset_save_adding_an_image_after_removing_one_does_not_collide() {
        let dir = tempfile::tempdir().unwrap();
        ensure_training_dataset_table(dir.path()).unwrap();
        let store = TrainingDatasetStore::new(dir.path().to_path_buf());
        let images = dataset_root(dir.path(), "ds_test").join("images");
        fs::create_dir_all(&images).unwrap();
        let mut dataset_items = Vec::new();
        for id in ["item_0001", "item_0002"] {
            fs::write(images.join(format!("{id}.png")), b"png-bytes").unwrap();
            dataset_items.push(item(id, id));
        }
        let mut dataset: TrainingDataset = serde_json::from_value(json!({
            "schemaVersion": TRAINING_CONTRACT_SCHEMA_VERSION,
            "id": "ds_test", "version": 1, "projectId": "proj", "name": "Test",
            "modality": "image", "status": "draft",
            "createdAt": utc_now(), "updatedAt": utc_now(), "items": []
        }))
        .unwrap();
        dataset.items = dataset_items;
        store.save_dataset(&dataset).unwrap();
        fs::write(dir.path().join("new.png"), b"new-bytes").unwrap();
        // Remove item_0001, keep item_0002, add a new image second: positionally it was item_0002.
        let saved = store
            .update_dataset(
                "proj",
                "ds_test",
                serde_json::from_value(json!({
                    "items": [
                        { "id": "item_0002", "path": "training/datasets/ds_test/images/item_0002.png" },
                        { "path": "new.png" }
                    ]
                }))
                .unwrap(),
            )
            .expect("saving an added image beside a kept item succeeds");
        let ids = saved
            .items
            .iter()
            .map(|item| item.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, ["item_0002", "item_0003"]);
        assert_eq!(
            fs::read(images.join("item_0002.png")).unwrap(),
            b"png-bytes"
        );
        assert_eq!(
            fs::read(images.join("item_0003.png")).unwrap(),
            b"new-bytes"
        );
    }

    fn cache_entry(content_hash: &str, bucket_edge: u32) -> CachedTier0Scalars {
        CachedTier0Scalars {
            content_hash: content_hash.to_owned(),
            bucket_edge,
            metrics_version: crate::dataset_quality::TIER0_METRICS_VERSION,
            scalars: Tier0Scalars {
                blur_variance: 1234.0,
                shadow_clip: 0.0,
                highlight_clip: 0.0,
                well_exposed_fraction: 1.0,
                phash: vec![1, 2, 3, 4, 5, 6, 7, 8],
            },
        }
    }

    // sc-24829 (E6): an unknown caption mode on the external-item path is a field error, refused
    // before the source is even opened (the bogus source path would otherwise be NotFound).
    #[test]
    fn external_item_with_an_unknown_caption_mode_is_a_mode_field_error() {
        let temp = tempfile::tempdir().expect("temp dir");
        let input = ExternalTrainingDatasetItemInput {
            item: TrainingDatasetItemInput {
                id: Some("item_0001".to_owned()),
                asset_id: None,
                path: None,
                display_name: None,
                caption: Some(CaptionInput {
                    text: "a caption".to_owned(),
                    source: Some(CaptionSource::Auto),
                    trigger_words: Vec::new(),
                    mode: Some(CaptionMode::Unknown("faceOnly".to_owned())),
                }),
                width: None,
                height: None,
                control_image_path: None,
                references: Vec::new(),
                extra: Default::default(),
            },
            source_path: temp.path().join("missing.png"),
            expected_content_hash: String::new(),
            expected_width: 1,
            expected_height: 1,
            extra: Default::default(),
        };
        let media = CatalogDirectory::open(&fs::canonicalize(temp.path()).unwrap()).unwrap();
        let error = materialize_external_item(
            &media,
            &TrainingModality::Image,
            input,
            "item_0001".to_owned(),
            "now",
        )
        .expect_err("unknown caption mode is refused");
        match error {
            ProjectStoreError::FieldInvalid {
                field,
                code,
                detail,
            } => {
                assert_eq!((field, code), ("mode", "training_field_error"));
                assert!(detail.contains("caption.mode \"faceOnly\""), "{detail}")
            }
            other => panic!("expected a mode field error, got {other:?}"),
        }
    }

    /// sc-6143: building a dataset from a path-based item normalizes a valid-but-unsupported source
    /// (here BMP — the same decode gap AVIF hits) to PNG as it lands in `images/`, so neither the
    /// trainer (which reads dataset images straight through the engine, no decode backstop) nor the
    /// Dataset Doctor ever sees a format it can't decode. macOS-only (relies on `sips`); the ffmpeg
    /// path off macOS is identical.
    #[cfg(target_os = "macos")]
    #[test]
    fn create_dataset_transcodes_an_unsupported_item_source_to_png() {
        let dir = tempfile::tempdir().expect("temp dir");
        let project_path = dir.path();
        ensure_training_dataset_table(project_path).expect("init dataset table");

        // A path-based source: a real BMP placed inside the project (the verbatim-copy path that
        // previously let an unsupported format into the dataset).
        let src_rel = "uploads/pixel.bmp";
        let src_abs = project_path.join(src_rel);
        fs::create_dir_all(src_abs.parent().unwrap()).unwrap();
        fs::write(&src_abs, one_pixel_bmp()).unwrap();

        let store = TrainingDatasetStore::new(project_path.to_path_buf());
        let dataset = store
            .create_dataset(
                "proj",
                TrainingDatasetCreateInput {
                    name: "ds".to_owned(),
                    modality: Some(TrainingModality::Image),
                    status: None,
                    character_id: None,
                    items: vec![TrainingDatasetItemInput {
                        id: None,
                        asset_id: None,
                        path: Some(src_rel.to_owned()),
                        display_name: None,
                        caption: None,
                        width: None,
                        height: None,
                        control_image_path: None,
                        references: Vec::new(),
                        extra: Default::default(),
                    }],
                },
            )
            .expect("create dataset");

        let stored = &dataset.items[0];
        assert!(
            stored.path.ends_with(".png"),
            "the BMP was normalized to PNG: {}",
            stored.path
        );
        // The bytes on disk are genuinely PNG (sniffed by content), and dims were read from them.
        let stored_abs = dataset_root(project_path, &dataset.id).join(&stored.path);
        let bytes = fs::read(&stored_abs).expect("read stored image");
        assert_eq!(
            crate::media_convert::sniff_image_kind(&bytes),
            Some(crate::media_convert::ImageKind::Png)
        );
        assert_eq!((stored.width, stored.height), (Some(1), Some(1)));
    }

    /// A valid 1×1 24-bit BMP (no Rust image dep needed to build one).
    #[cfg(target_os = "macos")]
    fn one_pixel_bmp() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"BM");
        bytes.extend_from_slice(&58u32.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&54u32.to_le_bytes());
        bytes.extend_from_slice(&40u32.to_le_bytes());
        bytes.extend_from_slice(&1i32.to_le_bytes());
        bytes.extend_from_slice(&1i32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&24u16.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&2835i32.to_le_bytes());
        bytes.extend_from_slice(&2835i32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&[0x20, 0x40, 0x80, 0x00]);
        bytes
    }

    #[test]
    fn repoint_item_swaps_source_preserves_identity_and_clears_stale_caches() {
        use crate::dataset_quality::{QualityAck, QualityCheck};

        // A fully-populated item: a real caption + trigger words, a Tier-0 cache, and a dismissed
        // finding — all keyed to the OLD bytes.
        let mut original = item("item_7", "old_hash");
        original.asset_id = Some("asset_original".to_owned());
        original.display_name = "Mira_07".to_owned();
        original.caption = Caption {
            text: "a photo of Mira".to_owned(),
            source: CaptionSource::Auto,
            trigger_words: vec!["mira".to_owned()],
            mode: None,
            updated_at: Some("then".to_owned()),
            extra: Default::default(),
        };
        original.tier0_scalars = Some(cache_entry("old_hash", 512));
        original.quality_ack = Some(QualityAck {
            content_hash: "old_hash".to_owned(),
            caption_hash: None,
            checks: vec![QualityCheck::Blur],
        });

        let repointed = repoint_item(
            &original,
            RepointSource {
                asset_id: Some("asset_upscaled".to_owned()),
                path: "images/item_7.png".to_owned(),
                width: Some(2048),
                height: Some(2048),
                content_hash: Some("new_hash".to_owned()),
            },
        );

        // Identity + caption survive the swap.
        assert_eq!(repointed.id, "item_7");
        assert_eq!(repointed.display_name, "Mira_07");
        assert_eq!(repointed.caption, original.caption);
        assert_eq!(repointed.added_at, original.added_at);

        // Source is swapped to the derived image.
        assert_eq!(repointed.asset_id.as_deref(), Some("asset_upscaled"));
        assert_eq!(repointed.content_hash.as_deref(), Some("new_hash"));
        assert_eq!(repointed.width, Some(2048));
        assert_eq!(repointed.height, Some(2048));

        // Caches measured against the OLD bytes are cleared (they no longer describe the image).
        assert!(repointed.tier0_scalars.is_none());
        assert!(repointed.quality_ack.is_none());
    }

    #[test]
    fn repoint_item_handles_a_dataset_owned_item_with_no_parent_asset() {
        // A direct-upload (path-based) item has no library asset; re-pointing to a derived child asset
        // gives it one without disturbing its id/caption.
        let original = item("item_3", "h3"); // asset_id: None
        assert!(original.asset_id.is_none());
        let repointed = repoint_item(
            &original,
            RepointSource {
                asset_id: Some("asset_derived".to_owned()),
                path: "images/item_3.png".to_owned(),
                width: Some(1024),
                height: Some(1024),
                content_hash: Some("h3_up".to_owned()),
            },
        );
        assert_eq!(repointed.id, "item_3");
        assert_eq!(repointed.asset_id.as_deref(), Some("asset_derived"));
        assert_eq!(repointed.content_hash.as_deref(), Some("h3_up"));
    }

    #[test]
    fn repoint_dataset_items_copies_derived_bytes_swaps_source_and_bumps_version() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());

        // A "derived" image the worker would have written as a child asset under the project.
        let derived_rel = "assets/images/derived.png";
        let derived_abs = dir.path().join(derived_rel);
        std::fs::create_dir_all(derived_abs.parent().unwrap()).unwrap();
        std::fs::write(&derived_abs, b"upscaled-bytes").unwrap();

        let updated = store
            .repoint_dataset_items(
                "proj",
                "ds_test",
                &[
                    DatasetItemRepoint {
                        item_id: "item_1".to_owned(),
                        asset_id: Some("asset_upscaled".to_owned()),
                        source_path: derived_rel.to_owned(),
                    },
                    // An item edited away since the job ran is silently skipped.
                    DatasetItemRepoint {
                        item_id: "ghost".to_owned(),
                        asset_id: None,
                        source_path: derived_rel.to_owned(),
                    },
                ],
            )
            .expect("repoint");

        let item_1 = updated.items.iter().find(|i| i.id == "item_1").unwrap();
        assert_eq!(item_1.asset_id.as_deref(), Some("asset_upscaled"));
        assert_eq!(item_1.path, "images/item_1.png");

        // The derived bytes were copied into the dataset's images/, and the item now hashes them.
        let copied = dataset_root(&store.project_path, "ds_test").join("images/item_1.png");
        assert_eq!(std::fs::read(&copied).unwrap(), b"upscaled-bytes");
        assert_eq!(
            item_1.content_hash,
            crate::media_convert::file_content_hash(&copied).ok()
        );
        assert!(item_1.content_hash.is_some());

        // Pixels changed → version bumped once; the untouched item keeps its source.
        assert_eq!(updated.version, 2);
        let item_2 = updated.items.iter().find(|i| i.id == "item_2").unwrap();
        assert_eq!(item_2.content_hash.as_deref(), Some("h2"));
        assert!(item_2.asset_id.is_none());
    }

    #[test]
    fn repoint_dataset_items_replaces_a_jpg_with_png_and_removes_the_orphan() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());
        let root = dataset_root(&store.project_path, "ds_test");

        // Make item_1 a .jpg with a real on-disk file (the derived upscale is always .png).
        let mut dataset = store.get_dataset("proj", "ds_test").expect("read");
        dataset.items[0].path = "images/item_1.jpg".to_owned();
        store.save_dataset(&dataset).expect("save");
        let old_jpg = root.join("images/item_1.jpg");
        std::fs::create_dir_all(old_jpg.parent().unwrap()).unwrap();
        std::fs::write(&old_jpg, b"old-jpg-bytes").unwrap();

        let derived_rel = "assets/images/up.png";
        let derived_abs = dir.path().join(derived_rel);
        std::fs::create_dir_all(derived_abs.parent().unwrap()).unwrap();
        std::fs::write(&derived_abs, b"upscaled").unwrap();

        let updated = store
            .repoint_dataset_items(
                "proj",
                "ds_test",
                &[DatasetItemRepoint {
                    item_id: "item_1".to_owned(),
                    asset_id: None,
                    source_path: derived_rel.to_owned(),
                }],
            )
            .expect("repoint");

        let item = updated.items.iter().find(|i| i.id == "item_1").unwrap();
        assert_eq!(
            item.path, "images/item_1.png",
            "path follows the derived extension"
        );
        assert!(root.join("images/item_1.png").exists(), "new png written");
        assert!(!old_jpg.exists(), "the orphaned .jpg is removed");
    }

    /// sc-8225 backfill: a dataset built before normalization that still holds an AVIF/BMP on disk
    /// is transcoded to PNG in place and the item repointed (path, dims, hash, caches cleared, version
    /// bumped); a second pass is a no-op. macOS-only (relies on `sips`); the ffmpeg path is identical.
    #[cfg(target_os = "macos")]
    #[test]
    fn normalize_unsupported_images_transcodes_preexisting_items_and_is_idempotent() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path()); // ds_test @ v1, items item_1 + item_2 (both .png paths)
        let root = dataset_root(&store.project_path, "ds_test");
        let images = root.join("images");
        std::fs::create_dir_all(&images).unwrap();

        // Simulate a pre-normalization dataset: item_1's on-disk file is really a BMP (the same decode
        // gap AVIF hits); item_2 is a genuine (already-supported) PNG that must be left untouched.
        let mut dataset = store.get_dataset("proj", "ds_test").expect("read");
        dataset.items[0].path = "images/item_1.bmp".to_owned();
        dataset.items[0].tier0_scalars = None;
        store.save_dataset(&dataset).expect("save");
        std::fs::write(images.join("item_1.bmp"), one_pixel_bmp()).unwrap();
        std::fs::write(images.join("item_2.png"), b"\x89PNG\r\n\x1a\n fake png").unwrap();
        let version_before = store.get_dataset("proj", "ds_test").unwrap().version;

        let updated = store
            .normalize_unsupported_images("proj", "ds_test")
            .expect("backfill");

        // BMP item repointed to a real PNG; the orphaned .bmp is gone; version bumped once.
        assert_eq!(updated.version, version_before + 1);
        let item1 = updated.items.iter().find(|i| i.id == "item_1").unwrap();
        assert_eq!(item1.path, "images/item_1.png");
        assert!(!images.join("item_1.bmp").exists(), "orphaned .bmp removed");
        let stored = std::fs::read(images.join("item_1.png")).unwrap();
        assert_eq!(
            crate::media_convert::sniff_image_kind(&stored),
            Some(crate::media_convert::ImageKind::Png),
            "stored bytes are genuinely PNG"
        );
        assert_eq!((item1.width, item1.height), (Some(1), Some(1)));
        assert!(
            item1.tier0_scalars.is_none() && item1.quality_ack.is_none(),
            "stale caches cleared"
        );
        // The already-supported PNG item is left exactly as-is.
        let item2 = updated.items.iter().find(|i| i.id == "item_2").unwrap();
        assert_eq!(item2.path, "images/item_2.png");

        // Idempotent: nothing unsupported remains, so a second pass does not bump the version.
        let again = store
            .normalize_unsupported_images("proj", "ds_test")
            .expect("second backfill");
        assert_eq!(again.version, updated.version);
    }

    #[test]
    fn repoint_dataset_items_rejects_an_out_of_project_source() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());
        let result = store.repoint_dataset_items(
            "proj",
            "ds_test",
            &[DatasetItemRepoint {
                item_id: "item_1".to_owned(),
                asset_id: None,
                source_path: "../escape.png".to_owned(),
            }],
        );
        assert!(matches!(result, Err(ProjectStoreError::BadRequest(_))));
    }

    #[test]
    fn cache_tier0_scalars_persists_only_matching_items_without_bumping_version() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());

        let updates = vec![("item_1".to_owned(), cache_entry("h1", 512))];
        store
            .cache_tier0_scalars("proj", "ds_test", &updates)
            .expect("cache scalars");

        let reloaded = store.get_dataset("proj", "ds_test").expect("reload");
        let item_1 = reloaded.items.iter().find(|i| i.id == "item_1").unwrap();
        let cached = item_1.tier0_scalars.as_ref().expect("item_1 has cache");
        assert_eq!(cached.content_hash, "h1");
        assert_eq!(cached.bucket_edge, 512);
        assert_eq!(cached.scalars.blur_variance, 1234.0);

        // The unaddressed item stays uncached, and a metadata write leaves the version untouched.
        let item_2 = reloaded.items.iter().find(|i| i.id == "item_2").unwrap();
        assert!(item_2.tier0_scalars.is_none());
        assert_eq!(reloaded.version, 1);
    }

    #[test]
    fn cache_tier0_scalars_ignores_unknown_ids() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());

        store
            .cache_tier0_scalars(
                "proj",
                "ds_test",
                &[("ghost".to_owned(), cache_entry("hx", 512))],
            )
            .expect("unknown id is a no-op");

        let reloaded = store.get_dataset("proj", "ds_test").expect("reload");
        assert!(reloaded.items.iter().all(|i| i.tier0_scalars.is_none()));
    }

    #[test]
    fn set_item_quality_ack_strips_unacknowledgeable_and_keys_by_hash() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());

        // Blur is dismissable; Decode (untrainable) and the dataset-level Count are stripped.
        let stored = store
            .set_item_quality_ack(
                "proj",
                "ds_test",
                "item_1",
                &[
                    QualityCheck::Blur,
                    QualityCheck::Decode,
                    QualityCheck::Count,
                ],
                Some("h1"),
                None,
            )
            .expect("set ack")
            .expect("ack stored");
        assert_eq!(stored.checks, vec![QualityCheck::Blur]);
        assert_eq!(
            stored.content_hash, "h1",
            "keyed by the item's current hash"
        );

        let reloaded = store.get_dataset("proj", "ds_test").expect("reload");
        let item_1 = reloaded.items.iter().find(|i| i.id == "item_1").unwrap();
        assert_eq!(
            item_1.quality_ack.as_ref().map(|a| a.checks.clone()),
            Some(vec![QualityCheck::Blur])
        );
        // Metadata write: the version is untouched.
        assert_eq!(reloaded.version, 1);
    }

    #[test]
    fn set_item_quality_ack_clears_on_empty() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());

        store
            .set_item_quality_ack(
                "proj",
                "ds_test",
                "item_1",
                &[QualityCheck::Blur],
                Some("h1"),
                None,
            )
            .expect("set ack");
        // An empty set (or a set of only unacknowledgeable checks) clears the override.
        let cleared = store
            .set_item_quality_ack(
                "proj",
                "ds_test",
                "item_1",
                &[QualityCheck::Decode],
                Some("h1"),
                None,
            )
            .expect("clear ack");
        assert!(cleared.is_none());

        let reloaded = store.get_dataset("proj", "ds_test").expect("reload");
        let item_1 = reloaded.items.iter().find(|i| i.id == "item_1").unwrap();
        assert!(item_1.quality_ack.is_none());
    }

    #[test]
    fn set_item_quality_ack_rejects_stale_expected_hashes() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());

        let stale_content = store.set_item_quality_ack(
            "proj",
            "ds_test",
            "item_1",
            &[QualityCheck::Blur],
            Some("old_hash"),
            None,
        );
        assert!(matches!(
            stale_content,
            Err(ProjectStoreError::BadRequest(_))
        ));

        let stale_caption = store.set_item_quality_ack(
            "proj",
            "ds_test",
            "item_1",
            &[QualityCheck::CaptionAlignment],
            Some("h1"),
            Some(&caption_hash("old caption")),
        );
        assert!(matches!(
            stale_caption,
            Err(ProjectStoreError::BadRequest(_))
        ));

        let current_caption = caption_hash("");
        let stored = store
            .set_item_quality_ack(
                "proj",
                "ds_test",
                "item_1",
                &[QualityCheck::CaptionAlignment],
                Some("h1"),
                Some(&current_caption),
            )
            .expect("set current caption ack")
            .expect("ack stored");
        assert_eq!(
            stored.caption_hash.as_deref(),
            Some(current_caption.as_str())
        );
    }

    #[test]
    fn dataset_faces_round_trip_and_default_to_none() {
        use crate::dataset_quality::{DatasetFaceRecords, FaceRecord};
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());

        // No sidecar yet → None (the face pass hasn't run), exactly like the embeddings sidecar.
        assert!(store
            .read_dataset_faces("proj", "ds_test")
            .expect("read faces")
            .is_none());

        let faces = DatasetFaceRecords {
            space: "arcface-r100".to_owned(),
            records: BTreeMap::from([
                (
                    "h1".to_owned(),
                    FaceRecord {
                        embedding: vec![1.0, 0.0],
                        face_fraction: 0.15,
                    },
                ),
                // "examined, no face found": empty embedding + 0.0 fraction.
                (
                    "h2".to_owned(),
                    FaceRecord {
                        embedding: Vec::new(),
                        face_fraction: 0.0,
                    },
                ),
            ]),
        };
        store
            .write_dataset_faces("proj", "ds_test", &faces)
            .expect("write faces");

        let reloaded = store
            .read_dataset_faces("proj", "ds_test")
            .expect("read faces")
            .expect("sidecar present");
        assert_eq!(reloaded, faces);

        // Metadata write: the dataset version is untouched (the pixels didn't change).
        assert_eq!(store.get_dataset("proj", "ds_test").unwrap().version, 1);
    }

    fn write_prepared_bundle(path: &Path, schema: &str) {
        write_prepared_bundle_with_fingerprint(path, schema, None);
    }

    fn write_prepared_bundle_with_fingerprint(
        path: &Path,
        schema: &str,
        fingerprint: Option<&str>,
    ) {
        let mut descriptor = json!({
            "__metadata__": {
                "schemaVersion": schema,
                "videoShape": "[1,128,1,1,1]",
                "audioShape": "[1,8,1,16]",
                "fps": "25"
            },
            "video_latents": {
                "dtype": "F32",
                "shape": [1,128,1,1,1],
                "data_offsets": [0,512]
            },
            "audio_latents": {
                "dtype": "F32",
                "shape": [1,8,1,16],
                "data_offsets": [512,1024]
            }
        });
        if let Some(fingerprint) = fingerprint {
            descriptor["__metadata__"]["ltxClipFingerprint"] = json!(fingerprint);
        }
        let mut header = serde_json::to_vec(&descriptor).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = Vec::with_capacity(8 + header.len() + 1024);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.resize(bytes.len() + 1024, 0);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn native_ltx_cache_reuses_committed_bytes_and_preserves_manual_slot() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let staged = root.join("staged.safetensors");
        let fingerprint = "a".repeat(64);
        write_prepared_bundle_with_fingerprint(&staged, "ltx-prepared-v1", Some(&fingerprint));
        let current = NativeLtxPreparedCache::open(&root, "clip", &fingerprint).unwrap();
        let manual = root.join("prepared/clip.safetensors");
        fs::write(&manual, b"manual bundle").unwrap();
        assert!(current.lookup().unwrap().is_none());
        let receipt = current.install(&staged).unwrap();
        assert_eq!(current.lookup().unwrap(), Some(receipt.clone()));

        let changed = NativeLtxPreparedCache::open(&root, "clip", &"b".repeat(64)).unwrap();
        assert!(changed.lookup().unwrap().is_none());
        let mut tampered = fs::read(root.join(current.relative_path())).unwrap();
        *tampered.last_mut().unwrap() ^= 1;
        fs::write(root.join(current.relative_path()), tampered).unwrap();
        assert!(current.lookup().unwrap().is_none());
        assert_eq!(current.install(&staged).unwrap(), receipt);
        assert_eq!(fs::read(manual).unwrap(), b"manual bundle");
    }

    #[test]
    fn native_ltx_cache_refuses_valid_bundle_and_receipt_copied_under_another_key() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let old_key = "a".repeat(64);
        let new_key = "b".repeat(64);
        let staged = root.join("staged.safetensors");
        write_prepared_bundle_with_fingerprint(&staged, "ltx-prepared-v1", Some(&old_key));
        let old = NativeLtxPreparedCache::open(&root, "clip", &old_key).unwrap();
        let old_receipt = old.install(&staged).unwrap();
        let new = NativeLtxPreparedCache::open(&root, "clip", &new_key).unwrap();
        let old_bundle = root.join(old.relative_path());
        let new_bundle = root.join(new.relative_path());
        fs::copy(&old_bundle, &new_bundle).unwrap();
        fs::copy(
            old_bundle.with_file_name("receipt.json"),
            new_bundle.with_file_name("receipt.json"),
        )
        .unwrap();

        assert!(new.lookup().unwrap().is_none());
        assert!(new
            .install(&staged)
            .unwrap_err()
            .to_string()
            .contains("fingerprint"));
        assert_eq!(old.lookup().unwrap(), Some(old_receipt.clone()));

        write_prepared_bundle_with_fingerprint(&staged, "ltx-prepared-v1", Some(&new_key));
        let new_receipt = new.install(&staged).unwrap();
        assert_ne!(new_receipt, old_receipt);
        assert_eq!(new.lookup().unwrap(), Some(new_receipt));
    }

    #[cfg(unix)]
    #[test]
    fn native_ltx_cache_refuses_a_redirected_destination() {
        let root = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), root.path().join("prepared")).unwrap();
        assert!(NativeLtxPreparedCache::open(root.path(), "clip", &"a".repeat(64)).is_err());
        assert_eq!(fs::read_dir(elsewhere.path()).unwrap().count(), 0);
    }

    #[test]
    fn prepared_bundle_upload_is_confined_stamped_and_round_trips() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());
        let upload = dir.path().join("upload.safetensors");
        write_prepared_bundle(&upload, "ltx-prepared-v1");

        let updated = store
            .install_ltx_prepared_bundle("proj", "ds_test", "item_1", &upload)
            .expect("install prepared bundle");
        assert_eq!(updated.version, 2);
        assert_eq!(
            updated.items[0]
                .extra
                .get("ltxPreparedBundlePath")
                .and_then(Value::as_str),
            Some("prepared/item_1.safetensors")
        );
        assert!(updated.items[0]
            .extra
            .get("ltxPreparedBundleSize")
            .and_then(Value::as_u64)
            .is_some_and(|size| size > 1024));
        assert_eq!(
            updated.items[0]
                .extra
                .get("ltxPreparedBundleSha256")
                .and_then(Value::as_str)
                .map(str::len),
            Some(64)
        );
        assert!(dataset_root(dir.path(), "ds_test")
            .join("prepared/item_1.safetensors")
            .is_file());
        assert_eq!(
            store.get_dataset("proj", "ds_test").unwrap().items[0]
                .extra
                .get("ltxPreparedBundlePath")
                .and_then(Value::as_str),
            Some("prepared/item_1.safetensors")
        );

        write_prepared_bundle(&upload, "wrong-schema");
        let error = store
            .install_ltx_prepared_bundle("proj", "ds_test", "item_2", &upload)
            .unwrap_err();
        assert!(error.to_string().contains("schemaVersion=ltx-prepared-v1"));
        assert!(!dataset_root(dir.path(), "ds_test")
            .join("prepared/item_2.safetensors")
            .exists());
    }

    #[test]
    fn prepared_bundle_replacement_rolls_back_file_and_record_when_save_fails() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());
        let upload = dir.path().join("upload.safetensors");
        write_prepared_bundle(&upload, "ltx-prepared-v1");
        let first = store
            .install_ltx_prepared_bundle("proj", "ds_test", "item_1", &upload)
            .expect("initial install");
        let destination = dataset_root(dir.path(), "ds_test").join("prepared/item_1.safetensors");
        let prior_bytes = fs::read(&destination).unwrap();
        let prior_digest = first.items[0].extra["ltxPreparedBundleSha256"].clone();

        let mut replacement = fs::read(&upload).unwrap();
        *replacement.last_mut().unwrap() = 7;
        fs::write(&upload, replacement).unwrap();
        let manifest_path = dataset_manifest_path(dir.path(), "ds_test");
        let error = store
            .install_ltx_prepared_bundle_with_save(
                "proj",
                "ds_test",
                "item_1",
                &upload,
                |dataset| {
                    write_json(&manifest_path, dataset)?;
                    Err(ProjectStoreError::BadRequest(
                        "injected index failure".to_owned(),
                    ))
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("injected index failure"));
        assert_eq!(fs::read(&destination).unwrap(), prior_bytes);
        let reopened = store.get_dataset("proj", "ds_test").unwrap();
        assert_eq!(
            reopened.items[0].extra["ltxPreparedBundleSha256"],
            prior_digest
        );
        assert_eq!(reopened.version, first.version);
    }

    /// SW-7468: removal detaches the item and deletes only the bundle the upload installed for it.
    #[test]
    fn prepared_bundle_removal_detaches_and_deletes_only_the_installed_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());
        let upload = dir.path().join("upload.safetensors");
        write_prepared_bundle(&upload, "ltx-prepared-v1");
        let installed = store
            .install_ltx_prepared_bundle("proj", "ds_test", "item_1", &upload)
            .expect("install prepared bundle");
        let root = dataset_root(dir.path(), "ds_test");
        // item_2 names a bundle placed by hand: removal detaches it but leaves the file.
        let manual = root.join("prepared/manual.safetensors");
        fs::write(&manual, b"manual").unwrap();
        let mut dataset = store.get_dataset("proj", "ds_test").unwrap();
        dataset.items[1].extra.insert(
            "ltxPreparedBundlePath".to_owned(),
            Value::String("prepared/manual.safetensors".to_owned()),
        );
        store.save_dataset(&dataset).unwrap();

        let removed = store
            .remove_ltx_prepared_bundle("proj", "ds_test", "item_1")
            .expect("remove installed bundle");
        assert_eq!(removed.version, installed.version + 1);
        for key in [
            "ltxPreparedBundlePath",
            "ltxPreparedBundleSize",
            "ltxPreparedBundleSha256",
        ] {
            assert!(!removed.items[0].extra.contains_key(key), "{key}");
        }
        assert!(!root.join("prepared/item_1.safetensors").exists());
        let removed = store
            .remove_ltx_prepared_bundle("proj", "ds_test", "item_2")
            .expect("detach manual bundle");
        assert!(!removed.items[1].extra.contains_key("ltxPreparedBundlePath"));
        assert!(manual.is_file());
        assert!(store
            .get_dataset("proj", "ds_test")
            .unwrap()
            .items
            .iter()
            .all(|item| !item.extra.contains_key("ltxPreparedBundlePath")));
        assert!(matches!(
            store.remove_ltx_prepared_bundle("proj", "ds_test", "item_9"),
            Err(ProjectStoreError::NotFound(_))
        ));
    }

    /// SW-7468 review: removing a bundle the item does not have changes nothing.
    #[test]
    fn prepared_bundle_removal_of_an_absent_bundle_keeps_the_dataset_unchanged() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());
        let before = store.get_dataset("proj", "ds_test").unwrap();
        let manifest = dataset_manifest_path(dir.path(), "ds_test");
        let bytes = fs::read(&manifest).unwrap();

        let unchanged = store
            .remove_ltx_prepared_bundle("proj", "ds_test", "item_1")
            .expect("remove absent bundle");
        assert_eq!(unchanged.version, before.version);
        assert_eq!(unchanged.updated_at, before.updated_at);
        assert_eq!(fs::read(&manifest).unwrap(), bytes);
    }

    /// SW-7468 review: like the native cache, upload and removal refuse a `prepared/` that is a
    /// link and never write or delete through it.
    #[cfg(unix)]
    #[test]
    fn prepared_bundle_upload_and_removal_refuse_a_redirected_prepared_directory() {
        let dir = tempfile::tempdir().expect("temp dir");
        let store = saved_dataset(dir.path());
        let upload = dir.path().join("upload.safetensors");
        write_prepared_bundle(&upload, "ltx-prepared-v1");
        let root = dataset_root(dir.path(), "ds_test");
        let elsewhere = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), root.join("prepared")).unwrap();

        assert!(store
            .install_ltx_prepared_bundle("proj", "ds_test", "item_1", &upload)
            .is_err());
        assert_eq!(fs::read_dir(elsewhere.path()).unwrap().count(), 0);
        assert_eq!(store.get_dataset("proj", "ds_test").unwrap().version, 1);

        // An item recorded with the installed path whose `prepared/` now points elsewhere.
        let mut dataset = store.get_dataset("proj", "ds_test").unwrap();
        dataset.items[0].extra.insert(
            "ltxPreparedBundlePath".to_owned(),
            Value::String("prepared/item_1.safetensors".to_owned()),
        );
        store.save_dataset(&dataset).unwrap();
        let outside = elsewhere.path().join("item_1.safetensors");
        fs::write(&outside, b"outside").unwrap();
        assert!(store
            .remove_ltx_prepared_bundle("proj", "ds_test", "item_1")
            .is_err());
        assert_eq!(fs::read(&outside).unwrap(), b"outside");
        let kept = store.get_dataset("proj", "ds_test").unwrap();
        assert_eq!(kept.version, dataset.version);
        assert!(kept.items[0].extra.contains_key("ltxPreparedBundlePath"));
    }

    #[test]
    fn prepared_bundle_rejects_missing_modalities_shape_mismatch_and_bad_dtype() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("bad.safetensors");
        fs::write(&path, b"not-a-safetensors-header").unwrap();
        assert!(validate_ltx_prepared_bundle_header(&path)
            .unwrap_err()
            .to_string()
            .contains("Invalid LTX prepared safetensors bundle"));
        write_prepared_bundle(&path, "ltx-prepared-v1");
        let mut appended = fs::read(&path).unwrap();
        appended.push(0x7f);
        fs::write(&path, appended).unwrap();
        assert!(validate_ltx_prepared_bundle_header(&path)
            .unwrap_err()
            .to_string()
            .contains("physical file length must exactly match"));
        let cases = [
            json!({
                "__metadata__": {"schemaVersion":"ltx-prepared-v1","videoShape":"[1,128,1,1,1]","audioShape":"[1,8,1,16]","fps":"25"},
                "video_latents":{"dtype":"F32","shape":[1,128,1,1,1],"data_offsets":[0,512]}
            }),
            json!({
                "__metadata__": {"schemaVersion":"ltx-prepared-v1","videoShape":"[1,128,1,1,1]","audioShape":"[1,8,1,16]","fps":"25"},
                "video_latents":{"dtype":"F32","shape":[1,64,1,1,1],"data_offsets":[0,256]},
                "audio_latents":{"dtype":"F32","shape":[1,8,1,16],"data_offsets":[256,768]}
            }),
            json!({
                "__metadata__": {"schemaVersion":"ltx-prepared-v1","videoShape":"[1,128,1,1,1]","audioShape":"[1,8,1,16]","fps":"25"},
                "video_latents":{"dtype":"U8","shape":[1,128,1,1,1],"data_offsets":[0,128]},
                "audio_latents":{"dtype":"F32","shape":[1,8,1,16],"data_offsets":[128,640]}
            }),
        ];
        for header in cases {
            let mut encoded = serde_json::to_vec(&header).unwrap();
            while encoded.len() % 8 != 0 {
                encoded.push(b' ');
            }
            let data_end = header
                .as_object()
                .unwrap()
                .values()
                .filter_map(|value| value.get("data_offsets")?.as_array()?.get(1)?.as_u64())
                .max()
                .unwrap_or(0) as usize;
            let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(&encoded);
            bytes.resize(bytes.len() + data_end, 0);
            fs::write(&path, bytes).unwrap();
            assert!(validate_ltx_prepared_bundle_header(&path).is_err());
        }
    }

    /// A "finite and positive" fps is not a *usable* fps. `5e-324` is a subnormal that clears both
    /// checks, and then `output_frames / fps * 25.0` is `inf` — `python_round` floors it and adds
    /// 1, which overflow-panics in debug on an uploaded, attacker-shaped header. The window fails
    /// the header closed instead, and a plain 25 still admits.
    #[test]
    fn prepared_bundle_rejects_a_degenerate_fps_instead_of_panicking() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("fps.safetensors");
        for degenerate in ["5e-324", "0.001", "1e9", "0", "-25", "NaN", "inf"] {
            write_prepared_bundle_with_fps(&path, degenerate);
            let error = validate_ltx_prepared_bundle_header(&path)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("metadata fps must be a finite number in 0.01..=1000"),
                "fps {degenerate} produced {error}"
            );
        }
        write_prepared_bundle_with_fps(&path, "25");
        validate_ltx_prepared_bundle_header(&path).expect("a real fps still admits");
    }

    fn write_prepared_bundle_with_fps(path: &Path, fps: &str) {
        let mut header = serde_json::to_vec(&json!({
            "__metadata__": {
                "schemaVersion": "ltx-prepared-v1",
                "videoShape": "[1,128,1,1,1]",
                "audioShape": "[1,8,1,16]",
                "fps": fps
            },
            "video_latents": {"dtype":"F32","shape":[1,128,1,1,1],"data_offsets":[0,512]},
            "audio_latents": {"dtype":"F32","shape":[1,8,1,16],"data_offsets":[512,1024]}
        }))
        .unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.resize(bytes.len() + 1024, 0);
        fs::write(path, bytes).unwrap();
    }

    /// sc-11202 / F-026: the training path's project.db openers were raw
    /// `Connection::open` with no `busy_timeout` (so concurrent worker+API access
    /// got an immediate `SQLITE_BUSY` instead of waiting) and `resolve_asset_source`
    /// skipped migrations. They now route through the shared
    /// `connect_project_db_migrated` helper. This pins that a connection from that
    /// helper carries the same 5s `busy_timeout` every other opener sets AND that
    /// migrations ran (the `training_datasets` table exists), so the training path
    /// no longer differs from the rest of the store.
    #[test]
    fn training_path_connection_has_busy_timeout_and_runs_migrations() {
        let dir = tempfile::tempdir().expect("temp dir");
        let project_path = dir.path();

        let connection = connect_project_db_migrated(project_path).expect("project.db opens");

        let busy_timeout: i64 = connection
            .pragma_query_value(None, "busy_timeout", |row| row.get(0))
            .expect("busy_timeout pragma reads");
        assert_eq!(
            busy_timeout,
            crate::store_util::SQLITE_BUSY_TIMEOUT.as_millis() as i64,
            "training-path project.db connections get the shared 5s busy_timeout"
        );

        // Migrations ran: the comprehensive migration creates `training_datasets`,
        // which the old raw-open `resolve_asset_source` path never guaranteed.
        let table_count: i64 = connection
            .query_row(
                "select count(*) from sqlite_master \
                 where type = 'table' and name = 'training_datasets'",
                [],
                |row| row.get(0),
            )
            .expect("schema probe query");
        assert_eq!(
            table_count, 1,
            "connect_project_db_migrated applied the project migrations"
        );
    }
}
