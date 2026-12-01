//! MiniMax-H3 RefMods (SW-F281, SW-6056): the SceneWorks-owned half of the RefMod contract.
//!
//! A RefMod is a saved, normalized H3 video-VAE latent (`[1,24,T,H,W]`, one safetensors tensor
//! `latent` plus a `refmod_meta` JSON header) extracted once from ordered project images and then
//! reused as reference conditioning on MiniMax-H3 Ref2VA renders. Inference owns the format reader,
//! validator and VAE-only extractor; this module owns everything SceneWorks decides around them:
//!
//! * the creation recipe (`encode` mode, the identity preset, metadata fields) and its bounds;
//! * the token-count preview computed from source geometry alone (no encoding), following the
//!   upstream resize / minimum-size / budget-fit rules (SPEC §2.4, §2.6);
//! * catalog identity: RefMod ids, the `<data>/refmods/<id>/<id>.safetensors` artifact location and
//!   the `refmods` manifest field — a catalog of its own, never the LoRA catalog;
//! * the atomic publication protocol (temp file → fsync → validate → rename), and
//! * the narrow [`engine::RefModEngine`] seam through which SceneWorks reaches the inference
//!   implementation.

pub mod engine;
pub mod publish;

pub use engine::{
    engine_recipe, extraction_provenance, finish_extraction, invalid_artifact,
    linked_refmod_engine, read_refmod_artifact, refmod_artifact_facts, RefModArtifactFacts,
    RefModEngine, RefModEngineError, RefModExtractHooks, RefModExtractRequest, RefModExtractSource,
    RefModExtraction, RefModKind, RefModVaeIdentity,
};
pub use publish::{
    discard_refmod_artifact, load_refmod_artifact, publish_refmod_artifact, purge_refmod_tombstone,
    restore_refmod_tombstone, sweep_refmod_artifacts, tombstone_refmod_artifact,
    LoadedRefModArtifact, PublishedRefModArtifact, RefModPublishError, RefModSweepReport,
};
/// The request-side rules (selection shape, strength range, `limits.maxRefMods`) are shared with
/// the browser/MCP validation in `sceneworks-options`.
pub use sceneworks_options::ref_mods::{
    contributing_ref_mod_count, max_ref_mods, ref_mod_contributes, ref_mod_limit_error,
    ref_mod_selections_error, RefModSelection, DEFAULT_REF_MOD_STRENGTH, MAX_VIDEO_REF_MODS,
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
/// The catalog model whose video VAE produces RefMods and whose Ref2VA route consumes them.
pub const REFMOD_MODEL_ID: &str = "minimax_h3_ref";
/// The model-manifest `coRequisite` component that names the H3 video VAE.
pub const REFMOD_VAE_COMPONENT_ID: &str = "video_vae";

/// The only creation mode SW-6056 ships. Upstream's `training` (pooled / refined) mode is SW-6057.
pub const REFMOD_MODE_ENCODE: &str = "encode";
/// Upstream `CONCEPT_TYPES`, verbatim and in order (SPEC §1.3).
pub const REFMOD_CONCEPT_TYPES: [&str; 6] = [
    "generic",
    "identity",
    "pose_motion",
    "clothing",
    "background",
    "style",
];
/// The community identity preset (SPEC §2.1): encode, identity, short edge 1024, 8192 tokens.
pub const REFMOD_DEFAULT_CONCEPT_TYPE: &str = "identity";
pub const REFMOD_DEFAULT_SHORT_EDGE: u32 = 1024;
pub const REFMOD_MIN_SHORT_EDGE: u32 = 256;
pub const REFMOD_MAX_SHORT_EDGE: u32 = 2048;
pub const REFMOD_SHORT_EDGE_STEP: u32 = 64;
pub const REFMOD_DEFAULT_MAX_TOKENS: u32 = 8192;
/// Upstream bound; `0` disables the budget fit.
pub const REFMOD_MAX_MAX_TOKENS: u32 = 65536;
/// Upstream folder loader default `max_items` is 32 with a 256 ceiling; a SceneWorks RefMod takes
/// at most this many ordered project images (each becomes one latent frame before the budget fit).
pub const REFMOD_MAX_SOURCE_ASSETS: usize = 64;
pub const REFMOD_MAX_NAME_CHARS: usize = 120;
pub const REFMOD_MAX_DESCRIPTION_CHARS: usize = 2000;
pub const REFMOD_MAX_TAGS: usize = 16;
pub const REFMOD_MAX_TAG_CHARS: usize = 48;
/// `_ensure_min_size` floor (SPEC §2.4 step 3).
pub const REFMOD_MIN_FRAME_EDGE: u32 = 320;
/// The H3 video VAE's spatial scale: 16 pixels per latent cell.
pub const REFMOD_LATENT_SCALE: u32 = 16;
/// Upstream's `/32` side rounding.
const REFMOD_SIDE_MULTIPLE: f64 = 32.0;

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

/// The user-editable creation recipe. Omitted fields take the identity preset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModRecipe {
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_short_edge")]
    pub short_edge: u32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_concept_type")]
    pub concept_type: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

fn default_mode() -> String {
    REFMOD_MODE_ENCODE.to_owned()
}

fn default_short_edge() -> u32 {
    REFMOD_DEFAULT_SHORT_EDGE
}

fn default_max_tokens() -> u32 {
    REFMOD_DEFAULT_MAX_TOKENS
}

fn default_concept_type() -> String {
    REFMOD_DEFAULT_CONCEPT_TYPE.to_owned()
}

impl Default for RefModRecipe {
    fn default() -> Self {
        Self::identity_preset()
    }
}

impl RefModRecipe {
    /// The community identity preset (SPEC §2.1) with an empty name.
    pub fn identity_preset() -> Self {
        Self {
            mode: default_mode(),
            short_edge: REFMOD_DEFAULT_SHORT_EDGE,
            max_tokens: REFMOD_DEFAULT_MAX_TOKENS,
            name: String::new(),
            description: String::new(),
            concept_type: default_concept_type(),
            tags: Vec::new(),
        }
    }

    /// The validated, canonical recipe: the name is sanitized like upstream `_sanitize_name`
    /// (trim, `/` and `\` become `_`, non-empty), text is trimmed, tags are trimmed and
    /// de-duplicated in order, and every numeric field is inside its upstream bound.
    pub fn normalized(&self) -> Result<Self, RefModError> {
        let mode = self.mode.trim();
        if mode != REFMOD_MODE_ENCODE {
            return Err(RefModError::new(
                "recipe.mode",
                format!(
                    "RefMod mode '{mode}' is not available; use '{REFMOD_MODE_ENCODE}' (the \
                     pooled/refined training modes are not supported yet)"
                ),
            ));
        }
        if !(REFMOD_MIN_SHORT_EDGE..=REFMOD_MAX_SHORT_EDGE).contains(&self.short_edge)
            || !self.short_edge.is_multiple_of(REFMOD_SHORT_EDGE_STEP)
        {
            return Err(RefModError::new(
                "recipe.shortEdge",
                format!(
                    "recipe.shortEdge must be a multiple of {REFMOD_SHORT_EDGE_STEP} between \
                     {REFMOD_MIN_SHORT_EDGE} and {REFMOD_MAX_SHORT_EDGE}, got {}",
                    self.short_edge
                ),
            ));
        }
        if self.max_tokens > REFMOD_MAX_MAX_TOKENS {
            return Err(RefModError::new(
                "recipe.maxTokens",
                format!(
                    "recipe.maxTokens must be between 0 (no budget) and {REFMOD_MAX_MAX_TOKENS}, \
                     got {}",
                    self.max_tokens
                ),
            ));
        }
        let name = sanitize_refmod_name(&self.name);
        if name.is_empty() {
            return Err(RefModError::new(
                "recipe.name",
                "recipe.name is required: give the RefMod a name",
            ));
        }
        if name.chars().count() > REFMOD_MAX_NAME_CHARS {
            return Err(RefModError::new(
                "recipe.name",
                format!("recipe.name must be at most {REFMOD_MAX_NAME_CHARS} characters"),
            ));
        }
        let description = self.description.trim().to_owned();
        if description.chars().count() > REFMOD_MAX_DESCRIPTION_CHARS {
            return Err(RefModError::new(
                "recipe.description",
                format!(
                    "recipe.description must be at most {REFMOD_MAX_DESCRIPTION_CHARS} characters"
                ),
            ));
        }
        let concept_type = self.concept_type.trim();
        let concept_type = if concept_type.is_empty() {
            "generic"
        } else {
            concept_type
        };
        if !REFMOD_CONCEPT_TYPES.contains(&concept_type) {
            return Err(RefModError::new(
                "recipe.conceptType",
                format!(
                    "recipe.conceptType '{concept_type}' is not one of {}",
                    REFMOD_CONCEPT_TYPES.join(", ")
                ),
            ));
        }
        let mut tags: Vec<String> = Vec::new();
        for tag in &self.tags {
            let tag = tag.trim();
            if tag.is_empty() {
                continue;
            }
            if tag.chars().count() > REFMOD_MAX_TAG_CHARS {
                return Err(RefModError::new(
                    "recipe.tags",
                    format!("each RefMod tag must be at most {REFMOD_MAX_TAG_CHARS} characters"),
                ));
            }
            if !tags.iter().any(|existing| existing == tag) {
                tags.push(tag.to_owned());
            }
        }
        if tags.len() > REFMOD_MAX_TAGS {
            return Err(RefModError::new(
                "recipe.tags",
                format!("recipe.tags must contain at most {REFMOD_MAX_TAGS} tags"),
            ));
        }
        Ok(Self {
            mode: REFMOD_MODE_ENCODE.to_owned(),
            short_edge: self.short_edge,
            max_tokens: self.max_tokens,
            name,
            description,
            concept_type: concept_type.to_owned(),
            tags,
        })
    }
}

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

/// Pixel size of one source image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModSourceGeometry {
    pub width: u32,
    pub height: u32,
}

/// What a recipe will produce from a set of source images, computed from geometry alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModTokenPreview {
    pub source_count: u32,
    /// Encoded frame size in pixels after resize and the minimum-size floor.
    pub frame_width: u32,
    pub frame_height: u32,
    /// Latent grid (16 px per cell).
    pub latent_width: u32,
    pub latent_height: u32,
    /// `(latent_h / 2) * (latent_w / 2)`.
    pub tokens_per_frame: u64,
    /// Latent frames before the budget fit (one per still image).
    pub frames: u32,
    /// Latent frames after the budget fit; near-duplicate removal can only lower this further.
    pub fitted_frames: u32,
    /// `fitted_frames * tokens_per_frame`: the upper bound of the saved RefMod's token count.
    pub expected_tokens: u64,
    /// The recipe budget (`0` = no budget).
    pub max_tokens: u32,
    /// True when the budget fit drops frames.
    pub budget_applied: bool,
    /// True when even one frame exceeds the budget (upstream keeps it and only warns).
    pub single_frame_over_budget: bool,
}

/// Python `round(x)`: round half to even.
fn round_half_even(value: f64) -> f64 {
    value.round_ties_even()
}

fn round_to_side_multiple(value: f64, floor: u32) -> u32 {
    let rounded = round_half_even(value / REFMOD_SIDE_MULTIPLE) * REFMOD_SIDE_MULTIPLE;
    (rounded as u32).max(floor)
}

/// Upstream `_resize_ref` target (SPEC §2.4 step 2): downscale only, so the short edge is at most
/// `short_edge`, each side rounded to a multiple of 32 (half to even) and at least 32.
/// Returns `(width, height)`.
pub fn resize_target(width: u32, height: u32, short_edge: u32) -> (u32, u32) {
    let short = f64::from(width.min(height).max(1));
    let scale = (f64::from(short_edge) / short).min(1.0);
    (
        round_to_side_multiple(f64::from(width) * scale, 32),
        round_to_side_multiple(f64::from(height) * scale, 32),
    )
}

/// Upstream `_ensure_min_size(floor=320)` (SPEC §2.4 step 3). Returns `(width, height)`.
pub fn ensure_min_size(width: u32, height: u32) -> (u32, u32) {
    let short = width.min(height);
    if short >= REFMOD_MIN_FRAME_EDGE {
        return (width, height);
    }
    let scale = f64::from(REFMOD_MIN_FRAME_EDGE) / f64::from(short.max(1));
    (
        round_to_side_multiple(f64::from(width) * scale, REFMOD_MIN_FRAME_EDGE),
        round_to_side_multiple(f64::from(height) * scale, REFMOD_MIN_FRAME_EDGE),
    )
}

/// Upstream token accounting (SPEC §1.6): `t * (h / 2) * (w / 2)` over latent cells.
pub fn refmod_token_count(latent_t: u32, latent_h: u32, latent_w: u32) -> u64 {
    u64::from(latent_t) * u64::from(latent_h / 2) * u64::from(latent_w / 2)
}

/// Frames left by upstream `fit_token_budget` when no frame is a near duplicate (SPEC §2.6 step 3):
/// unchanged under budget, otherwise `max(1, budget / per_frame)`.
pub fn fitted_frame_count(frames: u32, tokens_per_frame: u64, max_tokens: u32) -> u32 {
    if max_tokens == 0 || tokens_per_frame * u64::from(frames) <= u64::from(max_tokens) {
        return frames;
    }
    let fit = (u64::from(max_tokens) / tokens_per_frame.max(1)).max(1);
    frames.min(u32::try_from(fit).unwrap_or(u32::MAX))
}

/// The expected token count for `sources` under `recipe`, from geometry alone. In encode mode with
/// more than one source every frame is cover-cropped to the first source's target canvas (SPEC
/// §2.4), so the frame size follows source 0; each still image contributes one latent frame.
pub fn preview_refmod_tokens(
    sources: &[RefModSourceGeometry],
    recipe: &RefModRecipe,
) -> Result<RefModTokenPreview, RefModError> {
    let recipe = recipe.normalized_numbers()?;
    let Some(first) = sources.first() else {
        return Err(RefModError::new(
            "sourceAssetIds",
            "select at least one image to build a RefMod",
        ));
    };
    if sources.len() > REFMOD_MAX_SOURCE_ASSETS {
        return Err(RefModError::new(
            "sourceAssetIds",
            format!("a RefMod takes at most {REFMOD_MAX_SOURCE_ASSETS} images"),
        ));
    }
    if let Some(index) = sources
        .iter()
        .position(|source| source.width == 0 || source.height == 0)
    {
        return Err(RefModError::new(
            "sourceAssetIds",
            format!("source image {} has no readable pixel size", index + 1),
        ));
    }
    let (target_w, target_h) = resize_target(first.width, first.height, recipe.short_edge);
    let (frame_width, frame_height) = ensure_min_size(target_w, target_h);
    let latent_width = frame_width / REFMOD_LATENT_SCALE;
    let latent_height = frame_height / REFMOD_LATENT_SCALE;
    let tokens_per_frame = refmod_token_count(1, latent_height, latent_width);
    let frames = u32::try_from(sources.len()).unwrap_or(u32::MAX);
    let fitted_frames = fitted_frame_count(frames, tokens_per_frame, recipe.max_tokens);
    Ok(RefModTokenPreview {
        source_count: frames,
        frame_width,
        frame_height,
        latent_width,
        latent_height,
        tokens_per_frame,
        frames,
        fitted_frames,
        expected_tokens: tokens_per_frame * u64::from(fitted_frames),
        max_tokens: recipe.max_tokens,
        budget_applied: fitted_frames < frames,
        single_frame_over_budget: recipe.max_tokens > 0
            && tokens_per_frame > u64::from(recipe.max_tokens),
    })
}

impl RefModRecipe {
    /// The numeric half of [`Self::normalized`]: a preview is meaningful before the user has named
    /// the RefMod, so it checks only the fields that change geometry.
    fn normalized_numbers(&self) -> Result<Self, RefModError> {
        let mut probe = self.clone();
        if sanitize_refmod_name(&probe.name).is_empty() {
            probe.name = "preview".to_owned();
        }
        probe.normalized()
    }
}

/// Read a source image's pixel size from its header (no decode). The preview and the worker both
/// use this, so the token preview and the extraction see the same geometry.
pub fn source_image_geometry(path: &Path) -> Result<RefModSourceGeometry, RefModError> {
    let size = imagesize::size(path).map_err(|error| {
        RefModError::new(
            "sourceAssetIds",
            format!(
                "{} is not a readable image: {error}",
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default()
            ),
        )
    })?;
    let width = u32::try_from(size.width).unwrap_or(u32::MAX);
    let height = u32::try_from(size.height).unwrap_or(u32::MAX);
    if width == 0 || height == 0 {
        return Err(RefModError::new(
            "sourceAssetIds",
            "a source image has no pixels",
        ));
    }
    Ok(RefModSourceGeometry { width, height })
}

/// Whether a project asset record is a still image a RefMod can encode (SW-6056 takes images
/// only; clips, GIFs and video sources are SW-6057).
pub fn asset_is_refmod_image(asset: &Value) -> bool {
    let mime = asset
        .get("file")
        .and_then(|file| file.get("mimeType"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !mime.is_empty() {
        return mime.starts_with("image/") && mime != "image/gif";
    }
    asset.get("type").and_then(Value::as_str) == Some("image")
}

/// The H3 video VAE identity (repo + pinned revision) declared by a model manifest entry's
/// `video_vae` co-requisite download row. `None` when the entry declares none.
pub fn refmod_vae_identity_from_manifest_entry(entry: &Value) -> Option<RefModVaeIdentity> {
    entry
        .get("downloads")
        .and_then(Value::as_array)?
        .iter()
        .find(|row| row.get("componentId").and_then(Value::as_str) == Some(REFMOD_VAE_COMPONENT_ID))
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
