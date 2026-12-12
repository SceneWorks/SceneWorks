//! The narrow seam between SceneWorks and the inference RefMod implementation (SW-F281 D2/D3).
//!
//! SceneWorks needs exactly two things from inference: validate an untrusted RefMod file before it
//! is published or consumed, and run the VAE-only extraction for a creation job. Both go through
//! [`RefModEngine`]. Every SceneWorks caller — the API (catalog + video submission validation), the
//! publication protocol and the worker's `ref_mod_create` handler — obtains the engine from
//! [`linked_refmod_engine`] (the inference artifact reader/validator); the worker wraps it with the
//! inference VAE-only extractor provider for `ref_mod_create`.

use super::probe::RefModProbe;
use super::sources::{RefModMaskOrigin, RefModMaskSpec, RefModSourceFormat, RefModSourceOrigin};
use super::{RefModEncoder, RefModRecipe};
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
    /// What the extractor recorded it produced (actual latent shape, tokens, kept frames), when the
    /// artifact carries an extraction record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extraction: Option<gen_core::refmod::RefModExtractionRecord>,
}

/// The H3 video VAE identity recorded in provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModVaeIdentity {
    pub repo: String,
    pub revision: String,
}

/// One ordered, readable source, resolved, probed and fingerprinted by the worker.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModExtractSource {
    /// The engine label (the asset's display name, the dataset item's name or the file name).
    pub label: String,
    pub origin: RefModSourceOrigin,
    /// Confined absolute path of the source file.
    #[serde(skip)]
    pub path: PathBuf,
    pub sha256: String,
    pub format: RefModSourceFormat,
    /// The stored geometry, the load decisions (frames to decode, decode size) and the planned
    /// geometry — the bound the decode is held to.
    pub probe: RefModProbe,
}

/// One resolved, fingerprinted subject mask: a library image, a dataset item's subject mask, or no
/// mask for that source (`path` and `sha256` absent: an all-keep mask).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModExtractMaskImage {
    pub origin: RefModMaskOrigin,
    #[serde(skip)]
    pub path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub width: u32,
    pub height: u32,
}

/// The request's subject masks: the layout as authored and each image, in order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModExtractMask {
    pub spec: RefModMaskSpec,
    pub images: Vec<RefModExtractMaskImage>,
}

/// The decoded pixels an extraction encodes, in [`RefModExtractRequest::sources`] order: each
/// source's planned frames at its planned decode size, and the mask weights.
#[derive(Debug, Clone, PartialEq)]
pub struct RefModDecodedMedia {
    pub sources: Vec<gen_core::refmod::RefModSource>,
    pub mask: Option<gen_core::refmod::RefModMaskInput>,
}

impl RefModDecodedMedia {
    /// The inference extraction request over this media.
    pub fn into_engine_request(
        self,
        recipe: RefModRecipe,
        cancel: gen_core::CancelFlag,
    ) -> gen_core::refmod::RefModExtractRequest {
        gen_core::refmod::RefModExtractRequest {
            sources: self.sources,
            mask: self.mask,
            recipe,
            cancel,
        }
    }
}

/// Everything the extractor needs, fully resolved by SceneWorks.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModExtractRequest {
    /// The ordered readable sources; order is the latent frame order.
    pub sources: Vec<RefModExtractSource>,
    /// The subject masks, if any.
    pub mask: Option<RefModExtractMask>,
    /// The normalized engine recipe.
    pub recipe: RefModRecipe,
    /// The engine plan over the probed geometry (sources, exclusions, every crop/frame decision,
    /// the estimated latent shape and tokens) that admission prices.
    pub plan: gen_core::refmod::RefModPlan,
    /// The VAE the job was admitted against.
    pub vae: RefModVaeIdentity,
    /// The encoder the job loads: that VAE's own, or another model's identical one (SW-7370).
    pub encoder: RefModEncoder,
    /// The worker's local snapshot root for `encoder.repo`, when it is present on this host.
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
    /// The backend classified a fatal process fault (`gen_core::Error::ProcessPoisoned`): the
    /// device state cannot be touched again in this process. The worker quarantines and recycles
    /// itself rather than failing one RefMod and claiming more work. The detail is the engine's,
    /// byte for byte.
    ProcessPoisoned(String),
}

impl fmt::Display for RefModEngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EngineUnavailable(message)
            | Self::InvalidArtifact(message)
            | Self::Extraction(message)
            | Self::ProcessPoisoned(message) => formatter.write_str(message),
            Self::Canceled => formatter.write_str("RefMod extraction canceled"),
        }
    }
}

impl std::error::Error for RefModEngineError {}

/// What makes two extractions share one loaded extractor (SW-6061): the same admitted encoder
/// snapshot (model, repository, revision and local root) on the same backend. Every extractor loads
/// the VAE at the precision the worker's load spec names (one per build), so precision is not part
/// of the key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModSessionKey {
    pub encoder: RefModEncoder,
    #[serde(skip)]
    pub vae_snapshot_dir: Option<PathBuf>,
    pub backend: String,
}

impl RefModSessionKey {
    /// The key `request` runs under.
    pub fn for_request(request: &RefModExtractRequest) -> Self {
        Self {
            encoder: request.encoder.clone(),
            vae_snapshot_dir: request.vae_snapshot_dir.clone(),
            backend: request.backend.clone(),
        }
    }
}

/// An opened extractor that serves several compatible extractions in turn (SW-6061: a batch keeps
/// one open across its items). Dropping it releases everything it loaded. Not `Send`: an MLX
/// extractor holds thread-bound arrays, so a session lives and dies on the thread that opened it.
pub trait RefModExtractSession {
    /// Extract one RefMod, exactly as [`RefModEngine::extract`] does for a single request.
    fn extract(
        &mut self,
        request: &RefModExtractRequest,
        media: RefModDecodedMedia,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError>;
}

/// The session an engine without a loadable extractor offers: every extraction goes through
/// [`RefModEngine::extract`], so nothing stays loaded between calls.
struct PerCallSession<'a, E: ?Sized> {
    engine: &'a E,
}

impl<E: RefModEngine + ?Sized> RefModExtractSession for PerCallSession<'_, E> {
    fn extract(
        &mut self,
        request: &RefModExtractRequest,
        media: RefModDecodedMedia,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        self.engine.extract(request, media, hooks)
    }
}

/// The inference RefMod implementation, as SceneWorks consumes it.
pub trait RefModEngine: Send + Sync {
    /// Whether this build can serve RefMods at all. Submission boundaries ask before queueing, so
    /// an unlinked engine is refused up front rather than failing a queued job.
    fn ensure_available(&self) -> Result<(), RefModEngineError>;

    /// Validate a complete RefMod safetensors file (tensor `latent`, `refmod_meta`, dtype, rank,
    /// 24 channels, even H/W, finite values, metadata/geometry consistency, resource bounds).
    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError>;

    /// Run the VAE-only extraction of `media` (decoded for `request`) and return the finished file
    /// bytes. Must poll `hooks.cancel` and return [`RefModEngineError::Canceled`] when it trips.
    fn extract(
        &self,
        request: &RefModExtractRequest,
        media: RefModDecodedMedia,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError>;

    /// Open an extractor for every request under `key` (SW-6061). The default serves each request
    /// through [`Self::extract`]; the worker engine loads the inference extractor once here and
    /// keeps it until the session is dropped.
    fn open_extract_session<'a>(
        &'a self,
        key: &RefModSessionKey,
    ) -> Result<Box<dyn RefModExtractSession + 'a>, RefModEngineError> {
        let _ = key;
        Ok(Box::new(PerCallSession { engine: self }))
    }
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
        extraction: artifact
            .meta
            .provenance
            .as_ref()
            .and_then(|provenance| provenance.extraction.clone()),
    }
}

fn dimension(value: usize) -> u32 {
    // The reader bounds every axis by the 65,536-token limit, so this never saturates.
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// The provenance stamped into an extracted artifact: source fingerprints, the effective engine
/// recipe, the VAE, the pinned inference revision and the backend, plus the SceneWorks-only facts
/// (`sourceProjectId`, `sources`, `masks`, `excluded`, `load`) from `request.provenance`. The
/// extractor's own record of what it produced is kept.
pub fn extraction_provenance(
    request: &RefModExtractRequest,
    extraction: Option<gen_core::refmod::RefModExtractionRecord>,
) -> gen_core::refmod::RefModProvenance {
    let mut extra = std::collections::BTreeMap::new();
    if let Some(object) = request.provenance.as_object() {
        for (key, value) in object {
            // The engine-owned fields are written from the request itself; a same-named SceneWorks
            // key would serialize a duplicate.
            if !matches!(
                key.as_str(),
                "vae"
                    | "engineRevision"
                    | "backend"
                    | "artifactSha256"
                    | "recipe"
                    | "sourceFingerprints"
                    | "extraction"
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
        recipe: serde_json::to_value(&request.recipe).ok(),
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
    mut artifact: gen_core::refmod::RefModArtifact,
) -> Result<RefModExtraction, RefModEngineError> {
    let extraction = artifact
        .meta
        .provenance
        .take()
        .and_then(|provenance| provenance.extraction);
    artifact.meta.provenance = Some(extraction_provenance(request, extraction));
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
        _media: RefModDecodedMedia,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        Err(RefModEngineError::EngineUnavailable(
            EXTRACT_IN_WORKER.to_owned(),
        ))
    }
}
