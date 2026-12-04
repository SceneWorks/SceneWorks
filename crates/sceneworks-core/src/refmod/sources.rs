//! RefMod creation inputs (SW-6057): the ordered sources a RefMod is built from, its subject masks
//! and the media load caps, resolved against a project and turned into the engine plan's inputs.
//!
//! A creation request names an **ordered** list of [`RefModInput`]s:
//!
//! * a project **asset** — a still, a video or a GIF from the library;
//! * a training **dataset** — the items of a dataset built in the dataset editor, in dataset order:
//!   every one, or only those named by `itemIds`;
//! * a project **folder** — a project-relative directory expanded exactly as upstream's folder
//!   loader expands one ([`gen_core::refmod::plan_folder`]: top-level files sorted by name, images
//!   then videos, truncated to `maxItems`), confined to the project.
//!
//! Resolution ([`resolve_refmod_inputs`]) is filesystem-only and cheap: it confines every path,
//! classifies each file and records what upstream would skip (non-files, unsupported extensions,
//! items beyond `maxItems`) or could not read, with the reason. Probing
//! ([`super::probe::probe_refmod_entries`]) reads each source's geometry from its header (a video's
//! from the container) and applies the load caps; [`plan_refmod`] then runs the pure engine plan.
//! The API previews with exactly these three steps and the worker repeats them before it decodes
//! anything, so the decode is bounded by the plan the engine checked.

use super::probe::{RefModEntryProbe, RefModProbe};
use super::RefModError;
use crate::project_store::{ProjectStore, ProjectStoreError};
pub use crate::training_subject_masks::SubjectMaskLookup;
use gen_core::refmod::{
    plan_extraction, plan_folder, RefModEncoderGeometry, RefModFolderEntry, RefModFolderOptions,
    RefModFolderSkipReason, RefModGifFrames, RefModMaskLayout, RefModPlan, RefModPlanInput,
    RefModRecipe, REFMOD_FOLDER_IMAGE_EXTENSIONS, REFMOD_FOLDER_VIDEO_EXTENSIONS,
    REFMOD_MAX_SOURCES, REFMOD_MAX_SOURCE_EDGE,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;

const INPUTS_FIELD: &str = "inputs";
const MASK_FIELD: &str = "mask";

/// One ordered creation input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum RefModInput {
    /// A project library asset (still, video or GIF).
    #[serde(rename_all = "camelCase")]
    Asset { asset_id: String },
    /// The items of a project training dataset, in dataset order: every one, or only `item_ids`.
    #[serde(rename_all = "camelCase")]
    Dataset {
        dataset_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        item_ids: Option<Vec<String>>,
    },
    /// A project-relative folder, expanded as upstream's folder loader does.
    #[serde(rename_all = "camelCase")]
    Folder { path: String },
}

/// The subject mask(s): one image broadcast to every source, one image per included source in
/// source order (upstream `nodes:1356-1364`), or each dataset item's own subject mask from the
/// dataset editor. White keeps, black suppresses toward a blurred copy.
///
/// `datasetSubjectMasks` is a per-source layout built from the dataset: each readable dataset item
/// with a stored, non-empty subject mask (`<dataset>/masks/<content hash>.png`) is masked by it. A
/// source with no such mask — a dataset item the editor has not masked, one whose mask is all black
/// (no subject found), or a source that is not a dataset item — is extracted **unmasked** (an
/// all-keep mask, which the engine's blend leaves unchanged), and the preview warns about each one.
/// A request where no source has a mask is refused: it would silently be an unmasked extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum RefModMaskSpec {
    #[serde(rename_all = "camelCase")]
    Broadcast {
        asset_id: String,
    },
    #[serde(rename_all = "camelCase")]
    PerSource {
        asset_ids: Vec<String>,
    },
    DatasetSubjectMasks {},
}

impl RefModMaskSpec {
    /// The engine plan's mask layout, given the number of masks resolved for the readable sources
    /// (only `datasetSubjectMasks` depends on it: one per readable source).
    pub fn layout(&self, resolved_masks: usize) -> RefModMaskLayout {
        match self {
            Self::Broadcast { .. } => RefModMaskLayout::Broadcast,
            Self::PerSource { asset_ids } => RefModMaskLayout::PerSource {
                count: asset_ids.len(),
            },
            Self::DatasetSubjectMasks {} => RefModMaskLayout::PerSource {
                count: resolved_masks,
            },
        }
    }

    /// The mask asset ids, in order (none for dataset subject masks).
    pub fn asset_ids(&self) -> Vec<&str> {
        match self {
            Self::Broadcast { asset_id } => vec![asset_id.as_str()],
            Self::PerSource { asset_ids } => asset_ids.iter().map(String::as_str).collect(),
            Self::DatasetSubjectMasks {} => Vec::new(),
        }
    }
}

/// Everything that decides which pixels a RefMod is built from: the ordered inputs, the masks and
/// upstream's load-time caps (`maxItems` per folder; `maxFrames`, `maxEdge` and `gifFrames` for
/// videos, GIFs and folder files).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModSourcesSpec {
    pub inputs: Vec<RefModInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<RefModMaskSpec>,
    #[serde(default)]
    pub load: RefModFolderOptions,
}

fn blank_or_padded(value: &str) -> bool {
    value.trim().is_empty() || value.trim() != value
}

/// A dataset's chosen items: 1 to [`REFMOD_MAX_SOURCES`] distinct item ids. An empty list is refused
/// rather than read as "every item"; leave `itemIds` out for that. `what` names the dataset's place
/// in the request.
fn validate_dataset_item_ids(item_ids: &[String], what: &str) -> Result<(), RefModError> {
    let problem = if item_ids.is_empty() || item_ids.len() > REFMOD_MAX_SOURCES {
        format!(
            "{what}.itemIds must list 1 to {REFMOD_MAX_SOURCES} dataset items; omit it to use every \
             item"
        )
    } else if item_ids.iter().any(|id| blank_or_padded(id)) {
        format!("{what}.itemIds must be non-blank values without padding")
    } else if let Some(id) = item_ids
        .iter()
        .enumerate()
        .find_map(|(at, id)| item_ids[..at].contains(id).then_some(id))
    {
        format!("{what}.itemIds lists item {id} more than once")
    } else {
        return Ok(());
    };
    Err(RefModError::new(INPUTS_FIELD, problem))
}

impl RefModSourcesSpec {
    /// The request shape every layer checks before touching the filesystem.
    pub fn validate(&self) -> Result<(), RefModError> {
        if self.inputs.is_empty() {
            return Err(RefModError::new(
                INPUTS_FIELD,
                "inputs must list at least one image, video, GIF, dataset or folder",
            ));
        }
        if self.inputs.len() > REFMOD_MAX_SOURCES {
            return Err(RefModError::new(
                INPUTS_FIELD,
                format!("inputs must contain at most {REFMOD_MAX_SOURCES} entries"),
            ));
        }
        for (index, input) in self.inputs.iter().enumerate() {
            let (what, value) = match input {
                RefModInput::Asset { asset_id } => ("assetId", asset_id),
                RefModInput::Dataset { dataset_id, .. } => ("datasetId", dataset_id),
                RefModInput::Folder { path } => ("path", path),
            };
            if blank_or_padded(value) {
                return Err(RefModError::new(
                    INPUTS_FIELD,
                    format!("inputs[{index}].{what} must be a non-blank value without padding"),
                ));
            }
            if let RefModInput::Dataset {
                item_ids: Some(item_ids),
                ..
            } = input
            {
                validate_dataset_item_ids(item_ids, &format!("inputs[{index}]"))?;
            }
            if let RefModInput::Folder { path } = input {
                if !crate::store_util::is_safe_relative_path(path)
                    || path.split(['/', '\\']).any(|part| part.starts_with('.'))
                {
                    return Err(RefModError::new(
                        INPUTS_FIELD,
                        format!(
                            "inputs[{index}].path '{path}' must be a project-relative folder \
                             (no '..', no absolute path, no hidden folder)"
                        ),
                    ));
                }
            }
        }
        if let Some(mask) = self
            .mask
            .as_ref()
            .filter(|mask| !matches!(mask, RefModMaskSpec::DatasetSubjectMasks {}))
        {
            let ids = mask.asset_ids();
            if ids.is_empty() || ids.len() > REFMOD_MAX_SOURCES {
                return Err(RefModError::new(
                    MASK_FIELD,
                    format!("a per-source mask lists 1 to {REFMOD_MAX_SOURCES} mask images"),
                ));
            }
            if ids.iter().any(|id| blank_or_padded(id)) {
                return Err(RefModError::new(
                    MASK_FIELD,
                    "mask asset ids must be non-blank values without padding",
                ));
            }
        }
        self.load
            .validate()
            .map_err(|error| RefModError::new("load", format!("load: {error}")))
    }
}

/// How a source file is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModSourceFormat {
    /// A still (frame 0).
    Image,
    /// A GIF: a still or every frame, per `load.gifFrames`.
    Gif,
    /// A video container, decoded through ffmpeg.
    Video,
}

impl RefModSourceFormat {
    /// The format a file name's extension implies (upstream's folder extension lists).
    pub fn from_name(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        let extension = lower
            .rfind('.')
            .map(|dot| &lower[dot..])
            .unwrap_or_default();
        if extension == ".gif" {
            Some(Self::Gif)
        } else if REFMOD_FOLDER_IMAGE_EXTENSIONS.contains(&extension) {
            Some(Self::Image)
        } else if REFMOD_FOLDER_VIDEO_EXTENSIONS.contains(&extension) {
            Some(Self::Video)
        } else {
            None
        }
    }

    /// The format of a project asset record: its MIME type, else its type, else its file name.
    pub fn from_asset(asset: &Value) -> Option<Self> {
        let mime = asset
            .pointer("/file/mimeType")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if mime == "image/gif" {
            return Some(Self::Gif);
        }
        if mime.starts_with("image/") {
            return Some(Self::Image);
        }
        if mime.starts_with("video/") {
            return Some(Self::Video);
        }
        match asset.get("type").and_then(Value::as_str) {
            Some("image" | "frame") => Some(Self::Image),
            Some("video") => Some(Self::Video),
            _ => asset
                .pointer("/file/path")
                .and_then(Value::as_str)
                .and_then(Self::from_name),
        }
    }

    /// Whether `load.gifFrames` makes this source a multi-frame decode.
    pub fn decodes_frames(self, load: &RefModFolderOptions) -> bool {
        match self {
            Self::Image => false,
            Self::Gif => load.gif_frames == RefModGifFrames::All,
            Self::Video => true,
        }
    }
}

/// Where a resolved source came from (recorded in the preview and the artifact provenance).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum RefModSourceOrigin {
    #[serde(rename_all = "camelCase")]
    Asset { asset_id: String },
    #[serde(rename_all = "camelCase")]
    DatasetItem {
        dataset_id: String,
        item_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asset_id: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    FolderFile { folder: String, name: String },
}

/// One readable-looking source, confined and classified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefModResolvedSource {
    /// Index of the [`RefModInput`] it came from.
    pub input_index: usize,
    pub label: String,
    pub origin: RefModSourceOrigin,
    /// Confined absolute path.
    pub path: PathBuf,
    pub format: RefModSourceFormat,
    /// Upstream's folder loader downscales stills to `maxEdge` as it loads them; project assets
    /// and dataset items are upstream image slots and keep their size.
    pub still_downscale: bool,
    /// A dataset item's stored subject mask (`None` for a source that is not a dataset item).
    pub subject_mask: Option<SubjectMaskLookup>,
}

/// One expanded source, in extraction order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefModResolvedEntry {
    Source(RefModResolvedSource),
    /// A source that cannot be read; excluded, as upstream's loader skips it.
    Unreadable {
        input_index: usize,
        label: String,
        origin: RefModSourceOrigin,
        reason: String,
    },
}

impl RefModResolvedEntry {
    pub fn label(&self) -> &str {
        match self {
            Self::Source(source) => &source.label,
            Self::Unreadable { label, .. } => label,
        }
    }

    pub fn origin(&self) -> &RefModSourceOrigin {
        match self {
            Self::Source(source) => &source.origin,
            Self::Unreadable { origin, .. } => origin,
        }
    }

    pub fn input_index(&self) -> usize {
        match self {
            Self::Source(source) => source.input_index,
            Self::Unreadable { input_index, .. } => *input_index,
        }
    }
}

/// A folder entry upstream's loader does not select, with the reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModSkippedEntry {
    pub input_index: usize,
    pub folder: String,
    pub name: String,
    pub reason: String,
}

/// The expanded inputs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RefModResolution {
    pub entries: Vec<RefModResolvedEntry>,
    pub skipped: Vec<RefModSkippedEntry>,
}

fn store_message(error: ProjectStoreError) -> String {
    error.to_string()
}

fn skip_reason(reason: &RefModFolderSkipReason, options: &RefModFolderOptions) -> String {
    match reason {
        RefModFolderSkipReason::NotAFile => "not a regular file".to_owned(),
        RefModFolderSkipReason::UnsupportedExtension => {
            "not an image (png/jpg/jpeg/webp/bmp/gif) or video (mp4/webm/mov/mkv/avi/m4v)"
                .to_owned()
        }
        RefModFolderSkipReason::BeyondMaxItems => {
            format!("beyond the folder's maxItems ({})", options.max_items)
        }
    }
}

/// Expand and confine every input, in order. A missing asset, dataset or folder is an error (the
/// request names something that does not exist); a file that is present but cannot be served is an
/// [`RefModResolvedEntry::Unreadable`] entry with its reason.
pub fn resolve_refmod_inputs(
    store: &ProjectStore,
    project_id: &str,
    spec: &RefModSourcesSpec,
) -> Result<RefModResolution, RefModError> {
    spec.validate()?;
    let mut resolution = RefModResolution::default();
    for (input_index, input) in spec.inputs.iter().enumerate() {
        let refuse = |message: String| RefModError::new(INPUTS_FIELD, message);
        match input {
            RefModInput::Asset { asset_id } => {
                let asset = store.get_asset(project_id, asset_id).map_err(|error| {
                    refuse(format!(
                        "inputs[{input_index}]: asset {asset_id}: {}",
                        store_message(error)
                    ))
                })?;
                let label = asset
                    .get("displayName")
                    .and_then(Value::as_str)
                    .filter(|name| !name.trim().is_empty())
                    .unwrap_or(asset_id)
                    .to_owned();
                let origin = RefModSourceOrigin::Asset {
                    asset_id: asset_id.clone(),
                };
                let Some(format) = RefModSourceFormat::from_asset(&asset) else {
                    return Err(refuse(format!(
                        "inputs[{input_index}]: asset {asset_id} is not an image, video or GIF"
                    )));
                };
                let path = asset
                    .pointer("/file/path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "the asset has no media file".to_owned())
                    .and_then(|relative| {
                        store
                            .project_file(project_id, relative)
                            .map(|file| file.path)
                            .map_err(store_message)
                    });
                resolution.entries.push(match path {
                    Ok(path) => RefModResolvedEntry::Source(RefModResolvedSource {
                        input_index,
                        label,
                        origin,
                        path,
                        format,
                        still_downscale: false,
                        subject_mask: None,
                    }),
                    Err(reason) => RefModResolvedEntry::Unreadable {
                        input_index,
                        label,
                        origin,
                        reason,
                    },
                });
            }
            RefModInput::Dataset {
                dataset_id,
                item_ids,
            } => {
                let mut items = store
                    .training_dataset_item_files(project_id, dataset_id)
                    .map_err(|error| {
                        refuse(format!(
                            "inputs[{input_index}]: dataset {dataset_id}: {}",
                            store_message(error)
                        ))
                    })?;
                if items.is_empty() {
                    return Err(refuse(format!(
                        "inputs[{input_index}]: dataset {dataset_id} has no items"
                    )));
                }
                if let Some(chosen) = item_ids {
                    if let Some(gone) = chosen
                        .iter()
                        .find(|id| !items.iter().any(|item| item.item_id == **id))
                    {
                        return Err(refuse(format!(
                            "inputs[{input_index}]: dataset {dataset_id} no longer has item {gone}; \
                             choose its images again"
                        )));
                    }
                    items.retain(|item| chosen.contains(&item.item_id));
                }
                for item in items {
                    let origin = RefModSourceOrigin::DatasetItem {
                        dataset_id: dataset_id.clone(),
                        item_id: item.item_id.clone(),
                        asset_id: item.asset_id.clone(),
                    };
                    let label = item.display_name.clone();
                    let entry = match item.path {
                        Ok(path) => {
                            let name = path
                                .file_name()
                                .map(|name| name.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            match RefModSourceFormat::from_name(&name) {
                                Some(format) => RefModResolvedEntry::Source(RefModResolvedSource {
                                    input_index,
                                    label,
                                    origin,
                                    path,
                                    format,
                                    still_downscale: false,
                                    subject_mask: Some(item.subject_mask.clone()),
                                }),
                                None => RefModResolvedEntry::Unreadable {
                                    input_index,
                                    label,
                                    origin,
                                    reason: "not an image, video or GIF file".to_owned(),
                                },
                            }
                        }
                        Err(reason) => RefModResolvedEntry::Unreadable {
                            input_index,
                            label,
                            origin,
                            reason,
                        },
                    };
                    resolution.entries.push(entry);
                }
            }
            RefModInput::Folder { path: folder } => {
                let folder = folder.replace('\\', "/").trim_end_matches('/').to_owned();
                let listing = store
                    .list_project_folder(project_id, &folder)
                    .map_err(|error| {
                        refuse(format!(
                            "inputs[{input_index}]: folder '{folder}': {}",
                            store_message(error)
                        ))
                    })?;
                let entries: Vec<RefModFolderEntry> = listing
                    .into_iter()
                    .map(|entry| RefModFolderEntry {
                        name: entry.name,
                        is_file: entry.is_file,
                    })
                    .collect();
                let selected = plan_folder(&entries, &spec.load).map_err(|error| {
                    refuse(format!("inputs[{input_index}]: folder '{folder}': {error}"))
                })?;
                for skip in &selected.skipped {
                    resolution.skipped.push(RefModSkippedEntry {
                        input_index,
                        folder: folder.clone(),
                        name: skip.name.clone(),
                        reason: skip_reason(&skip.reason, &spec.load),
                    });
                }
                for item in selected.items {
                    let origin = RefModSourceOrigin::FolderFile {
                        folder: folder.clone(),
                        name: item.name.clone(),
                    };
                    let format = if item.gif {
                        RefModSourceFormat::Gif
                    } else if item.kind == gen_core::refmod::RefModMediaKind::Video {
                        RefModSourceFormat::Video
                    } else {
                        RefModSourceFormat::Image
                    };
                    let relative = format!("{folder}/{}", item.name);
                    resolution
                        .entries
                        .push(match store.project_file(project_id, &relative) {
                            Ok(file) => RefModResolvedEntry::Source(RefModResolvedSource {
                                input_index,
                                label: item.name,
                                origin,
                                path: file.path,
                                format,
                                still_downscale: true,
                                subject_mask: None,
                            }),
                            Err(error) => RefModResolvedEntry::Unreadable {
                                input_index,
                                label: item.name,
                                origin,
                                reason: store_message(error),
                            },
                        });
                }
            }
        }
        if resolution.entries.len() > REFMOD_MAX_SOURCES {
            return Err(RefModError::new(
                INPUTS_FIELD,
                format!(
                    "the inputs expand to more than {REFMOD_MAX_SOURCES} sources; lower a folder's \
                     maxItems or select fewer items"
                ),
            ));
        }
    }
    Ok(resolution)
}

/// Where one mask comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum RefModMaskOrigin {
    /// A library image.
    #[serde(rename_all = "camelCase")]
    Asset { asset_id: String },
    /// A dataset item's subject mask from the dataset editor.
    #[serde(rename_all = "camelCase")]
    DatasetSubjectMask {
        dataset_id: String,
        item_id: String,
        /// The source's label, so the mask names what it masks.
        source: String,
    },
    /// No mask for this source: it is extracted unmasked (an all-keep mask), for `reason`.
    #[serde(rename_all = "camelCase")]
    Unmasked { source: String, reason: String },
}

/// One resolved mask.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModResolvedMask {
    pub origin: RefModMaskOrigin,
    /// The mask image (`None` for an unmasked source).
    #[serde(skip)]
    pub path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
}

impl RefModResolvedMask {
    /// The warning a preview shows for a source this mask leaves unmasked.
    pub fn warning(&self) -> Option<String> {
        match &self.origin {
            RefModMaskOrigin::Unmasked { source, reason } => {
                Some(format!("{source} is extracted unmasked: {reason}"))
            }
            _ => None,
        }
    }
}

fn mask_image_size(path: &std::path::Path) -> Result<(u32, u32), String> {
    let size = imagesize::size(path).map_err(|error| format!("not a readable image: {error}"))?;
    let width = u32::try_from(size.width).unwrap_or(u32::MAX);
    let height = u32::try_from(size.height).unwrap_or(u32::MAX);
    if width == 0
        || height == 0
        || width > REFMOD_MAX_SOURCE_EDGE
        || height > REFMOD_MAX_SOURCE_EDGE
    {
        return Err(format!(
            "{width}x{height} is outside 1..={REFMOD_MAX_SOURCE_EDGE} px per side"
        ));
    }
    Ok((width, height))
}

/// Resolve every mask asset to a confined still whose header is readable. A mask that cannot be
/// read is an error, never a silent unmasked extraction. `datasetSubjectMasks` resolves nothing
/// here; its masks follow the probed sources ([`resolve_dataset_subject_masks`]).
pub fn resolve_refmod_masks(
    store: &ProjectStore,
    project_id: &str,
    spec: &RefModMaskSpec,
) -> Result<Vec<RefModResolvedMask>, RefModError> {
    let mut masks = Vec::new();
    for (index, asset_id) in spec.asset_ids().into_iter().enumerate() {
        let refuse = |detail: String| {
            RefModError::new(
                MASK_FIELD,
                format!("mask {index} (asset {asset_id}): {detail}"),
            )
        };
        let asset = store
            .get_asset(project_id, asset_id)
            .map_err(|error| refuse(store_message(error)))?;
        if !matches!(
            RefModSourceFormat::from_asset(&asset),
            Some(RefModSourceFormat::Image | RefModSourceFormat::Gif)
        ) {
            return Err(refuse("a mask must be an image".to_owned()));
        }
        let relative = asset
            .pointer("/file/path")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse("the asset has no media file".to_owned()))?;
        let path = store
            .project_file(project_id, relative)
            .map_err(|error| refuse(store_message(error)))?
            .path;
        let (width, height) = mask_image_size(&path).map_err(refuse)?;
        masks.push(RefModResolvedMask {
            origin: RefModMaskOrigin::Asset {
                asset_id: asset_id.to_owned(),
            },
            path: Some(path),
            width,
            height,
        });
    }
    Ok(masks)
}

/// The per-source masks of `datasetSubjectMasks`, one per readable (probed) source in order: a
/// dataset item's stored, non-empty subject mask, else an unmasked entry with the reason. Refused
/// when no source has a mask.
pub fn resolve_dataset_subject_masks(
    resolution: &RefModResolution,
    probes: &[RefModEntryProbe],
) -> Result<Vec<RefModResolvedMask>, RefModError> {
    let mut masks = Vec::new();
    for (entry, probe) in resolution.entries.iter().zip(probes) {
        let (RefModResolvedEntry::Source(source), RefModEntryProbe::Probed(_)) = (entry, probe)
        else {
            continue;
        };
        let unmasked = |reason: &str| RefModResolvedMask {
            origin: RefModMaskOrigin::Unmasked {
                source: source.label.clone(),
                reason: reason.to_owned(),
            },
            path: None,
            width: 1,
            height: 1,
        };
        let mask = match (&source.origin, &source.subject_mask) {
            (
                RefModSourceOrigin::DatasetItem {
                    dataset_id,
                    item_id,
                    ..
                },
                Some(SubjectMaskLookup::Present(path)),
            ) => {
                let (width, height) = mask_image_size(path).map_err(|detail| {
                    RefModError::new(
                        MASK_FIELD,
                        format!("the subject mask of {}: {detail}", source.label),
                    )
                })?;
                RefModResolvedMask {
                    origin: RefModMaskOrigin::DatasetSubjectMask {
                        dataset_id: dataset_id.clone(),
                        item_id: item_id.clone(),
                        source: source.label.clone(),
                    },
                    path: Some(path.clone()),
                    width,
                    height,
                }
            }
            (_, Some(SubjectMaskLookup::Empty)) => {
                unmasked("its subject mask is empty (no subject was found)")
            }
            (_, Some(_)) => {
                unmasked("the dataset item has no subject mask — generate or upload one in the dataset editor")
            }
            (_, None) => unmasked("it is not a dataset item"),
        };
        masks.push(mask);
    }
    if !masks.is_empty() && masks.iter().all(|mask| mask.path.is_none()) {
        return Err(RefModError::new(
            MASK_FIELD,
            "datasetSubjectMasks: none of the sources has a subject mask — generate masks in the \
             dataset editor, or extract without a mask",
        ));
    }
    Ok(masks)
}

/// Every mask of a request: the asset masks already resolved, or the dataset subject masks for the
/// probed sources; with the engine plan's layout.
pub fn refmod_masks_for_plan(
    spec: Option<&RefModMaskSpec>,
    asset_masks: Vec<RefModResolvedMask>,
    resolution: &RefModResolution,
    probes: &[RefModEntryProbe],
) -> Result<(Vec<RefModResolvedMask>, RefModMaskLayout), RefModError> {
    match spec {
        None => Ok((Vec::new(), RefModMaskLayout::None)),
        Some(RefModMaskSpec::DatasetSubjectMasks {}) => {
            let masks = resolve_dataset_subject_masks(resolution, probes)?;
            let layout = (RefModMaskSpec::DatasetSubjectMasks {}).layout(masks.len());
            Ok((masks, layout))
        }
        Some(spec) => {
            let layout = spec.layout(asset_masks.len());
            Ok((asset_masks, layout))
        }
    }
}

/// The engine plan's ordered inputs: each probed source's load-capped geometry, or the reason it is
/// excluded.
pub fn plan_refmod_inputs(
    resolution: &RefModResolution,
    probes: &[RefModEntryProbe],
) -> Vec<RefModPlanInput> {
    resolution
        .entries
        .iter()
        .zip(probes)
        .map(|(entry, probe)| match probe {
            RefModEntryProbe::Probed(RefModProbe { info, .. }) => {
                RefModPlanInput::Media(info.clone())
            }
            RefModEntryProbe::Unreadable(reason) => RefModPlanInput::Unreadable {
                label: entry.label().to_owned(),
                reason: reason.clone(),
            },
        })
        .collect()
}

/// The pure engine plan against the shipped MiniMax-H3 VAE geometry: no file, no weight.
pub fn plan_refmod(
    inputs: &[RefModPlanInput],
    mask: RefModMaskLayout,
    recipe: &RefModRecipe,
) -> Result<RefModPlan, RefModError> {
    plan_extraction(inputs, mask, recipe, RefModEncoderGeometry::MINIMAX_H3)
        .map_err(|error| RefModError::new("plan", error.to_string()))
}
