//! The narrow seam between SceneWorks and the inference RefMod implementation (SW-F281 D2/D3).
//!
//! SceneWorks needs exactly two things from inference: validate an untrusted RefMod file before it
//! is published or consumed, and run the VAE-only extraction for a creation job. Both go through
//! [`RefModEngine`]. Every SceneWorks caller — the API (catalog + video submission validation), the
//! publication protocol and the worker's `ref_mod_create` handler — obtains the engine from
//! [`linked_refmod_engine`], so replacing the one implementation there wires the whole product to
//! the inference artifact module and extractor provider.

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

/// The RefMod engine linked into this build.
pub fn linked_refmod_engine() -> Arc<dyn RefModEngine> {
    Arc::new(PendingInferenceRefModEngine)
}

// SW-6056 B1 seam: the inference artifact reader/validator and VAE-only extractor provider land in
// the paired inference change; SW-6056 B2 replaces this implementation with calls into them.
const ENGINE_UNAVAILABLE: &str = "RefMod support is not available in this build yet: the \
     inference RefMod engine (artifact validator and VAE extractor) is not linked. Update \
     SceneWorks to a build that includes MiniMax-H3 RefMod support.";

struct PendingInferenceRefModEngine;

impl RefModEngine for PendingInferenceRefModEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Err(RefModEngineError::EngineUnavailable(
            ENGINE_UNAVAILABLE.to_owned(),
        ))
    }

    fn validate_artifact(&self, _bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        Err(RefModEngineError::EngineUnavailable(
            ENGINE_UNAVAILABLE.to_owned(),
        ))
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        Err(RefModEngineError::EngineUnavailable(
            ENGINE_UNAVAILABLE.to_owned(),
        ))
    }
}
