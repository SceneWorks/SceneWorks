//! MiniMax-H3 RefMods (SW-F281, SW-6056, SW-6057): the SceneWorks-owned half of the RefMod
//! contract.
//!
//! A RefMod is a saved, normalized H3 video-VAE latent (`[1,24,T,H,W]`, one safetensors tensor
//! `latent` plus a `refmod_meta` JSON header) extracted once from ordered stills, videos, GIFs,
//! training datasets and project folders, then reused as reference conditioning on MiniMax-H3
//! Ref2VA renders. Inference owns the format reader, the extraction recipe, the pure extraction
//! plan and the VAE-only extractor; this module owns everything SceneWorks decides around them:
//!
//! * the creation recipe as SceneWorks stores it ([`recipe`]): the engine
//!   [`gen_core::refmod::RefModRecipe`] itself, with omitted fields taking the identity preset and
//!   the catalog text bounds applied;
//! * the ordered inputs (project assets, training datasets, project folders), subject masks and
//!   media load caps, resolved and probed into the engine plan's inputs ([`sources`], [`probe`]) so
//!   the API previews and the worker executes the same plan without loading a model;
//! * catalog identity: RefMod ids, the `<data>/refmods/<id>/<id>.safetensors` artifact location and
//!   the `refmods` manifest field — a catalog of its own, never the LoRA catalog;
//! * the atomic publication protocol (temp file → fsync → validate → rename), and
//! * the narrow [`engine::RefModEngine`] seam through which SceneWorks reaches the inference
//!   implementation;
//! * portable files (SW-6058, [`portable`]): importing community/upstream RefMods (with legacy
//!   sidecars and mode aliases), inspecting them and exporting upstream-loadable files; and
//! * the catalog's view of each artifact (SW-6058, [`catalog`]): installed, missing or stale, and
//!   the one gate every consumer passes before a RefMod is used.

pub mod batch;
pub mod catalog;
pub mod compose;
pub mod engine;
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures;
pub mod image_slots;
pub mod portable;
pub mod probe;
pub mod publish;
pub mod recipe;
pub mod request;
pub mod sources;

/// The inference RefMod contract (recipe, plan, media and folder types) every SceneWorks layer
/// shares; re-exported so crates that do not link the engine name the same types.
pub use gen_core::refmod as inference;

pub use batch::{
    parse_refmod_batch_items, refmod_extract_fingerprint, settle_batch_item_for_read,
    unsettled_item_outcome, validate_refmod_batch_shape, RefModBatchItem, RefModBatchItemStatus,
    REFMOD_BATCH_MAX_ITEMS,
};
pub use catalog::{
    find_refmod_entry, load_catalogued_refmod_artifact, refmod_artifact_state, refmod_entry_label,
    refmod_global_manifest_path, refmod_project_manifest_path, RefModArtifactState,
    RefModArtifactStatus, RefModCatalogRefusal,
};
pub use engine::{
    extraction_provenance, finish_extraction, invalid_artifact, linked_refmod_engine,
    read_refmod_artifact, refmod_artifact_facts, RefModArtifactFacts, RefModDecodedMedia,
    RefModEngine, RefModEngineError, RefModExtractHooks, RefModExtractMask, RefModExtractMaskImage,
    RefModExtractRequest, RefModExtractSession, RefModExtractSource, RefModExtraction, RefModKind,
    RefModSessionKey, RefModVaeIdentity,
};
pub use portable::{
    classify_refmod_error, export_refmod_artifact, file_stem, inspect_refmod_artifact,
    is_refmod_file_name, is_sidecar_file_name, prepare_refmod_import, prepare_refmod_relink,
    prepared_from_published, refmod_catalog_metadata, refmod_export_file_stem,
    refmod_import_catalog_entry, refmod_import_name, refmod_import_source_shape_error,
    refmod_latent_sha256, refmod_prompt_hint, refmod_repo_file_error, unique_refmod_name,
    PreparedRefModImport, PreparedRefModRelink, RefModExport, RefModExportOptions,
    RefModImportRefusal, RefModImportSource, RefModImportSourceShape, RefModInspection,
    RefModSidecar, REFMOD_MAX_IMPORT_BYTES, REFMOD_MAX_SIDECAR_BYTES,
};
pub use probe::{
    count_video_frames, multi_frame_probe, probe_refmod_entries, probe_refmod_source,
    RefModEntryProbe, RefModMediaGeometry, RefModProbe, RefModProbeAbort, RefModProbeError,
    RefModProbeOptions,
};
pub use publish::{
    commit_staged_refmod_artifact, discard_refmod_artifact, discard_staged_refmod_artifact,
    load_refmod_artifact, publish_refmod_artifact, publish_refmod_artifact_staged,
    purge_refmod_tombstone, refmod_staged_artifact_path, restore_refmod_tombstone,
    sweep_refmod_artifacts, sweep_refmod_download_dirs, tombstone_refmod_artifact,
    LoadedRefModArtifact, PublishedRefModArtifact, RefModPublishError, RefModSweepReport,
    REFMOD_DOWNLOAD_CACHE_DIR,
};
pub use recipe::{
    builtin_refmod_presets, normalize_recipe, preview_recipe, recipe_from_value, refmod_concepts,
    RefModBuiltinPreset, RefModRecipe,
};
pub use request::{
    payload_ref_mod_composition, payload_ref_mod_selections, ref_mod_ids_payload_error,
    RefModRequest,
};
/// The request-side rules (selection shape, strength range, `limits.maxRefMods`) are shared with
/// the browser/MCP validation in `sceneworks-options`.
pub use sceneworks_options::ref_mods::{
    contributing_ref_mod_count, is_artifact_sha256, max_ref_mods, raw_ref_mod_composition_error,
    ref_mod_admission_error, ref_mod_composition_limit_error, ref_mod_contributes,
    ref_mod_limit_error, ref_mod_row_contributes, ref_mod_selections_error, RefModSelection,
    DEFAULT_REF_MOD_STRENGTH, MAX_VIDEO_REF_MODS, REF_MOD_COMPOSITION_FIELD,
};
pub use sources::{
    plan_refmod, plan_refmod_inputs, refmod_masks_for_plan, resolve_dataset_subject_masks,
    resolve_refmod_inputs, resolve_refmod_masks, RefModInput, RefModMaskOrigin, RefModMaskSpec,
    RefModResolution, RefModResolvedEntry, RefModResolvedMask, RefModResolvedSource,
    RefModSkippedEntry, RefModSourceFormat, RefModSourceOrigin, RefModSourcesSpec,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::path::{Path, PathBuf};

/// Every RefMod id starts with this prefix, so a RefMod id can never collide with a LoRA,
/// control-overlay or model id in any listing that shows several catalogs side by side.
pub const REFMOD_ID_PREFIX: &str = "refmod_";
/// The data-directory root that holds every RefMod artifact (`<data>/refmods/<id>/<id>.safetensors`).
pub const REFMOD_DATA_DIR: &str = "refmods";
/// The user-global catalog manifest (`<config>/manifests/user.refmods.jsonc`).
pub const REFMOD_MANIFEST_FILE: &str = "user.refmods.jsonc";
/// The manifest field holding the RefMod entries.
pub const REFMOD_MANIFEST_FIELD: &str = "refmods";
/// A project's catalog file inside its `<project>/refmods/` folder.
pub const REFMOD_PROJECT_MANIFEST_FILE: &str = "manifest.jsonc";

/// Which library a RefMod lives in, mirroring LoRAs: the user-global library
/// (`<config>/manifests/user.refmods.jsonc`, artifacts under `<data>/refmods/`) or one project's
/// (`<project>/refmods/manifest.jsonc`, artifacts under `<project>/refmods/`). Both use the same
/// `<base>/refmods/<id>/<id>.safetensors` layout, so every artifact function takes the base
/// directory (`<data>` or `<project>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RefModScope {
    #[default]
    Global,
    Project,
}

impl RefModScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Project => "project",
        }
    }

    /// `global` / `project` (absent → global, for entries and payloads written before scopes).
    pub fn parse(value: Option<&str>) -> Result<Self, RefModError> {
        match value.map(str::trim) {
            None | Some("") | Some("global") => Ok(Self::Global),
            Some("project") => Ok(Self::Project),
            Some(other) => Err(RefModError::new(
                "scope",
                format!("RefMod scope must be global or project, got '{other}'"),
            )),
        }
    }
}
/// The catalog model whose video VAE produces RefMods and whose Ref2VA route consumes them.
pub const REFMOD_MODEL_ID: &str = "minimax_h3_ref";
/// The model-manifest `coRequisite` component that names the H3 video VAE.
pub const REFMOD_VAE_COMPONENT_ID: &str = "video_vae";

/// A catalog model that installs the MiniMax-H3 VAE encoder RefMod creation loads (SW-7370).
///
/// MiniMax-H3 and MiniMax-H3-Image ship the same encoder: every `encoder.*` / `quant_conv.*` tensor
/// is byte-identical at the two revisions the catalog pins. So creation needs either model, never
/// both, and the RefMod, its recorded VAE and its catalog entry are the same whichever supplied it:
/// the VAE identity a RefMod records is always the H3 video VAE ([`REFMOD_MODEL_ID`]).
#[derive(Debug, PartialEq, Eq)]
pub struct RefModEncoderSource {
    pub model_id: &'static str,
    /// The model's `coRequisite` component that holds the encoder.
    pub component_id: &'static str,
}

/// The encoder sources, in order of preference: the H3 video VAE whenever it is installed.
pub const REFMOD_ENCODER_SOURCES: [RefModEncoderSource; 2] = [
    RefModEncoderSource {
        model_id: REFMOD_MODEL_ID,
        component_id: REFMOD_VAE_COMPONENT_ID,
    },
    RefModEncoderSource {
        model_id: crate::contracts::MINIMAX_H3_IMAGE_MODEL_ID,
        component_id: "image_vae",
    },
];

/// The encoder source catalog model `model_id` is, if it is one.
pub fn refmod_encoder_source(model_id: &str) -> Option<&'static RefModEncoderSource> {
    REFMOD_ENCODER_SOURCES
        .iter()
        .find(|source| source.model_id == model_id)
}

/// The encoder a creation job loads when it is not the recorded VAE's own files: payload `encoder`,
/// absent when the job loads the H3 video VAE itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModEncoder {
    /// The catalog model that installs it, which is also the job's `model`.
    pub model: String,
    pub repo: String,
    pub revision: String,
}

/// The encoder a creation payload loads: its `encoder`, or the H3 video VAE `vae` itself.
pub fn refmod_encoder_from_payload(
    payload: &serde_json::Map<String, Value>,
    vae: &RefModVaeIdentity,
) -> Result<RefModEncoder, RefModError> {
    let Some(value) = payload.get("encoder").filter(|value| !value.is_null()) else {
        return Ok(RefModEncoder {
            model: REFMOD_MODEL_ID.to_owned(),
            repo: vae.repo.clone(),
            revision: vae.revision.clone(),
        });
    };
    serde_json::from_value::<RefModEncoder>(value.clone())
        .ok()
        .filter(|encoder| refmod_encoder_source(&encoder.model).is_some())
        .ok_or_else(|| {
            RefModError::new(
                "encoder",
                "The RefMod's encoder must name a catalog model that installs the MiniMax-H3 VAE \
                 encoder, with its repo and revision",
            )
        })
}

/// Port decisions on the catalog-facing text fields (the engine bounds tags itself).
pub const REFMOD_MAX_NAME_CHARS: usize = 120;
pub const REFMOD_MAX_DESCRIPTION_CHARS: usize = 2000;

/// A RefMod contract violation, naming the field so the API can return an actionable 400.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefModError {
    pub field: &'static str,
    pub message: String,
}

impl RefModError {
    pub fn new(field: &'static str, message: impl Into<String>) -> Self {
        Self {
            field,
            message: message.into(),
        }
    }
}

impl fmt::Display for RefModError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for RefModError {}

/// Upstream `_sanitize_name`: strip, then replace path separators with `_`.
pub fn sanitize_refmod_name(name: &str) -> String {
    name.trim().replace(['/', '\\'], "_")
}

/// A new, unique RefMod id.
pub fn new_refmod_id() -> String {
    format!("{REFMOD_ID_PREFIX}{}", uuid::Uuid::new_v4().simple())
}

/// A RefMod id is the path component of its artifact directory, so it must be a plain
/// `refmod_[a-z0-9_-]+` token: no separators, no dots, bounded length.
pub fn validate_refmod_id(id: &str) -> Result<(), RefModError> {
    let valid = id.len() <= 96
        && id.len() > REFMOD_ID_PREFIX.len()
        && id.starts_with(REFMOD_ID_PREFIX)
        && id.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-')
        });
    if valid {
        Ok(())
    } else {
        Err(RefModError::new(
            "id",
            format!("'{id}' is not a RefMod id (expected {REFMOD_ID_PREFIX}<lowercase id>)"),
        ))
    }
}

/// The artifact file name inside its RefMod directory.
pub fn refmod_artifact_file_name(id: &str) -> String {
    format!("{id}.safetensors")
}

/// `refmods/<id>/<id>.safetensors`, relative to the data directory (the catalog `source.path`).
pub fn refmod_artifact_relative_path(id: &str) -> Result<String, RefModError> {
    validate_refmod_id(id)?;
    Ok(format!(
        "{REFMOD_DATA_DIR}/{id}/{}",
        refmod_artifact_file_name(id)
    ))
}

/// `<data>/refmods/<id>/`, recomputed from a validated id (never from a payload path).
pub fn refmod_artifact_dir(data_dir: &Path, id: &str) -> Result<PathBuf, RefModError> {
    validate_refmod_id(id)?;
    Ok(data_dir.join(REFMOD_DATA_DIR).join(id))
}

/// `<data>/refmods/<id>/<id>.safetensors`, recomputed from a validated id.
pub fn refmod_artifact_path(data_dir: &Path, id: &str) -> Result<PathBuf, RefModError> {
    Ok(refmod_artifact_dir(data_dir, id)?.join(refmod_artifact_file_name(id)))
}

/// The H3 video VAE identity (repo + pinned revision) declared by a model manifest entry's
/// `video_vae` co-requisite download row. `None` when the entry declares none.
pub fn refmod_vae_identity_from_manifest_entry(entry: &Value) -> Option<RefModVaeIdentity> {
    refmod_component_identity(entry, REFMOD_VAE_COMPONENT_ID)
}

/// The repo + pinned revision of a model manifest entry's `component_id` download row.
pub fn refmod_component_identity(entry: &Value, component_id: &str) -> Option<RefModVaeIdentity> {
    entry
        .get("downloads")
        .and_then(Value::as_array)?
        .iter()
        .find(|row| row.get("componentId").and_then(Value::as_str) == Some(component_id))
        .and_then(|row| {
            let repo = row.get("repo").and_then(Value::as_str)?.trim();
            let revision = row.get("revision").and_then(Value::as_str)?.trim();
            (!repo.is_empty() && !revision.is_empty()).then(|| RefModVaeIdentity {
                repo: repo.to_owned(),
                revision: revision.to_owned(),
            })
        })
}

#[cfg(test)]
mod tests;
