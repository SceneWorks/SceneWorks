//! The narrow seam between SceneWorks and the inference RefMod implementation (SW-F281 D2/D3).
//!
//! SceneWorks needs exactly two things from inference: validate an untrusted RefMod file before it
//! is published or consumed, and run the VAE-only extraction for a creation job. Both go through
//! [`RefModEngine`]. Every SceneWorks caller — the API (catalog + video submission validation), the
//! publication protocol and the worker's `ref_mod_create` handler — obtains the engine from
//! [`linked_refmod_engine`] (the inference artifact reader/validator); the worker wraps it with the
//! inference VAE-only extractor provider for `ref_mod_create`.

use super::RefModRecipe;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

/// `kind` from `refmod_meta`: `image` iff the latent has one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RefModKind {
    Image,
    Video,
}

impl RefModKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }
}

/// What a validated artifact is, as the engine read it from the file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModArtifactFacts {
    pub kind: RefModKind,
    pub latent_t: u32,
    pub latent_h: u32,
    pub latent_w: u32,
    /// `latent_t * (latent_h / 2) * (latent_w / 2)`.
    pub token_count: u64,
    /// `refmod_meta.mode` after legacy alias normalization (`encode` / `training`).
    pub mode: String,
    /// `refmod_meta.concept_type` (empty → `generic`).
    pub concept_type: String,
    /// `refmod_meta.name`.
    pub name: String,
}

/// The H3 video VAE identity recorded in provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModVaeIdentity {
    pub repo: String,
    pub revision: String,
}

/// One ordered source image, resolved and fingerprinted by the worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModExtractSource {
    pub asset_id: String,
    /// Confined absolute path of the decoded-ready source file.
    pub path: PathBuf,
    pub sha256: String,
    pub width: u32,
    pub height: u32,
}

/// Everything the extractor needs, fully resolved by SceneWorks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModExtractRequest {
    /// The ordered sources (images for SW-6056); order is the latent frame order.
    pub sources: Vec<RefModExtractSource>,
    /// The normalized recipe (mode, short edge, budget, name, description, concept, tags).
    pub recipe: RefModRecipe,
    /// The VAE the job was admitted against.
    pub vae: RefModVaeIdentity,
    /// The worker's local snapshot root for `vae.repo`, when it is present on this host.
    pub vae_snapshot_dir: Option<PathBuf>,
    /// The worker backend executing the job (`mlx` / `candle`).
    pub backend: String,
    /// SceneWorks provenance to embed under a namespaced metadata key that external loaders ignore.
    pub provenance: serde_json::Value,
}

/// The extractor's output: the complete safetensors file bytes plus what they contain.
#[derive(Debug, Clone, PartialEq)]
pub struct RefModExtraction {
    pub artifact: Vec<u8>,
    pub facts: RefModArtifactFacts,
}

/// Progress and cancellation hooks threaded into an extraction.
pub struct RefModExtractHooks<'a> {
    /// Cooperative cancellation; the extractor polls it between sources and encode stages.
    pub cancel: &'a gen_core::CancelFlag,
    /// `(fraction in 0..=1, message)` progress callback.
    pub progress: &'a (dyn Fn(f32, &str) + Send + Sync),
}

/// A typed engine failure. Every variant carries an actionable message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefModEngineError {
    /// This build does not link a RefMod engine yet.
    EngineUnavailable(String),
    /// The file is not a valid RefMod (wrong tensor, dtype, shape, metadata, bounds…).
    InvalidArtifact(String),
    /// The cancel flag was observed.
    Canceled,
    /// The extraction itself failed (missing VAE weights, decode error, device error…).
    Extraction(String),
}

impl fmt::Display for RefModEngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EngineUnavailable(message)
            | Self::InvalidArtifact(message)
            | Self::Extraction(message) => formatter.write_str(message),
            Self::Canceled => formatter.write_str("RefMod extraction canceled"),
        }
    }
}

impl std::error::Error for RefModEngineError {}

/// The inference RefMod implementation, as SceneWorks consumes it.
pub trait RefModEngine: Send + Sync {
    /// Whether this build can serve RefMods at all. Submission boundaries ask before queueing, so
    /// an unlinked engine is refused up front rather than failing a queued job.
    fn ensure_available(&self) -> Result<(), RefModEngineError>;

    /// Validate a complete RefMod safetensors file (tensor `latent`, `refmod_meta`, dtype, rank,
    /// 24 channels, even H/W, finite values, metadata/geometry consistency, resource bounds).
    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError>;

    /// Run the VAE-only extraction for `request` and return the finished file bytes. Must poll
    /// `hooks.cancel` and return [`RefModEngineError::Canceled`] when it trips.
    fn extract(
        &self,
        request: &RefModExtractRequest,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError>;
}

/// The RefMod engine linked into this build: the inference artifact reader/validator.
///
/// Every process (API, worker, tests) validates through it. Extraction is a worker-only capability
/// — it loads the H3 video VAE through the worker's provider registry — so this engine refuses
/// [`RefModEngine::extract`]; the worker wraps it with its extractor (`sceneworks-worker`
/// `refmod_engine`).
pub fn linked_refmod_engine() -> Arc<dyn RefModEngine> {
    Arc::new(InferenceRefModValidator)
}

/// What `name` defaults to when an artifact's `refmod_meta` omits it.
const ARTIFACT_STEM: &str = "refmod";

/// Read and validate a complete RefMod file with the inference reader. Only a self-contained file
/// is accepted: SceneWorks writes `refmod_meta` into the header, so the legacy sidecar is never
/// consulted.
pub fn read_refmod_artifact(
    bytes: &[u8],
) -> Result<gen_core::refmod::RefModArtifact, RefModEngineError> {
    gen_core::refmod::RefModArtifact::read_safetensors_bytes(bytes, None, ARTIFACT_STEM)
        .map_err(invalid_artifact)
}

/// The inference reader's typed failure as an actionable SceneWorks error. The inference message
/// already names the defect and the remedy; the prefix says which kind of file failed.
pub fn invalid_artifact(error: gen_core::refmod::RefModError) -> RefModEngineError {
    RefModEngineError::InvalidArtifact(format!("This file is not a usable RefMod — {error}"))
}

/// The facts SceneWorks catalogs, read from a validated artifact.
pub fn refmod_artifact_facts(artifact: &gen_core::refmod::RefModArtifact) -> RefModArtifactFacts {
    let latent = &artifact.latent;
    let kind = match artifact.meta.kind {
        gen_core::refmod::RefModKind::Image => RefModKind::Image,
        gen_core::refmod::RefModKind::Video => RefModKind::Video,
    };
    let concept_type = match artifact.meta.concept_type.trim() {
        "" => "generic".to_owned(),
        concept => concept.to_owned(),
    };
    RefModArtifactFacts {
        kind,
        latent_t: dimension(latent.frames()),
        latent_h: dimension(latent.height()),
        latent_w: dimension(latent.width()),
        token_count: latent.token_count() as u64,
        mode: artifact.meta.mode.clone(),
        concept_type,
        name: artifact.meta.name.clone(),
    }
}

fn dimension(value: usize) -> u32 {
    // The reader bounds every axis by the 65,536-token limit, so this never saturates.
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// The SceneWorks recipe as the inference extraction recipe. SW-6056 stores the identity-preset
/// fields; every other control keeps the inference identity preset's value, so the mapping is that
/// preset with these fields replaced.
pub fn engine_recipe(
    recipe: &RefModRecipe,
) -> Result<gen_core::refmod::RefModRecipe, RefModEngineError> {
    let invalid = |message: String| RefModEngineError::Extraction(message);
    let mode = recipe
        .mode
        .parse::<gen_core::refmod::RefModMode>()
        .map_err(|error| invalid(error.to_string()))?;
    let concept_type = recipe
        .concept_type
        .parse::<gen_core::refmod::RefModConcept>()
        .map_err(|error| invalid(error.to_string()))?;
    let engine = gen_core::refmod::RefModRecipe {
        description: recipe.description.clone(),
        concept_type,
        tags: recipe.tags.clone(),
        mode,
        short_edge: recipe.short_edge,
        max_tokens: recipe.max_tokens,
        ..gen_core::refmod::RefModRecipe::identity(recipe.name.clone())
    };
    engine
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(engine)
}

/// The provenance stamped into an extracted artifact: source fingerprints, the effective engine
/// recipe, the VAE, the pinned inference revision and the backend, plus the SceneWorks-only facts
/// (`sourceProjectId`, `sourceAssets`, the SceneWorks recipe) from `request.provenance`. The
/// extractor's own record of what it produced is kept.
pub fn extraction_provenance(
    request: &RefModExtractRequest,
    engine_recipe: &gen_core::refmod::RefModRecipe,
    extraction: Option<gen_core::refmod::RefModExtractionRecord>,
) -> gen_core::refmod::RefModProvenance {
    let mut extra = std::collections::BTreeMap::new();
    if let Some(object) = request.provenance.as_object() {
        for (key, value) in object {
            if !matches!(
                key.as_str(),
                "vae" | "engineRevision" | "backend" | "artifactSha256"
            ) {
                extra.insert(key.clone(), value.clone());
            }
        }
    }
    gen_core::refmod::RefModProvenance {
        source_fingerprints: request
            .sources
            .iter()
            .map(|source| source.sha256.clone())
            .collect(),
        recipe: serde_json::to_value(engine_recipe).ok(),
        vae: Some(gen_core::refmod::RefModVaeIdentity {
            repo: request.vae.repo.clone(),
            revision: request.vae.revision.clone(),
        }),
        engine_revision: Some(crate::inference_provenance::INFERENCE_REVISION.to_owned()),
        backend: Some(request.backend.clone()),
        extraction,
        extra,
    }
}

/// The extracted artifact as published bytes plus its facts: SceneWorks provenance applied, then
/// written by the inference writer and read back through the same validator every consumer uses,
/// so the facts describe exactly the bytes that will be published.
pub fn finish_extraction(
    request: &RefModExtractRequest,
    engine_recipe: &gen_core::refmod::RefModRecipe,
    mut artifact: gen_core::refmod::RefModArtifact,
) -> Result<RefModExtraction, RefModEngineError> {
    let extraction = artifact
        .meta
        .provenance
        .take()
        .and_then(|provenance| provenance.extraction);
    artifact.meta.provenance = Some(extraction_provenance(request, engine_recipe, extraction));
    let bytes = artifact.to_safetensors_bytes();
    let facts = refmod_artifact_facts(&read_refmod_artifact(&bytes)?);
    Ok(RefModExtraction {
        artifact: bytes,
        facts,
    })
}

const EXTRACT_IN_WORKER: &str = "RefMod extraction runs only in a SceneWorks worker: it loads the \
     MiniMax-H3 video VAE through the worker's provider registry. Submit a ref_mod_create job.";

/// The process-wide validator: the inference reader, without an extractor.
struct InferenceRefModValidator;

impl RefModEngine for InferenceRefModValidator {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        read_refmod_artifact(bytes).map(|artifact| refmod_artifact_facts(&artifact))
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        Err(RefModEngineError::EngineUnavailable(
            EXTRACT_IN_WORKER.to_owned(),
        ))
    }
}
