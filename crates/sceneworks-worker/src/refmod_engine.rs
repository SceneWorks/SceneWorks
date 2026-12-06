//! The worker's RefMod engine (SW-F281 / SW-6056 B2): the inference artifact validator that every
//! process shares ([`sceneworks_core::refmod::linked_refmod_engine`]) plus the inference VAE-only
//! extractor provider (`minimax_h3_refmod`), loaded through this worker's provider registry for its
//! active backend — MLX on macOS, Candle off-Mac. Extraction runs only here, in the worker process;
//! the API only validates.
//!
//! The extraction loads the H3 video VAE's encode half from the pinned `MiniMaxAI/MiniMax-H3`
//! snapshot the job was admitted against (no DiT, no text encoder), encodes the decoded ordered
//! sources (stills, videos, GIFs, with their masks) under the inference plan for the job's recipe,
//! stamps SceneWorks provenance and returns the file bytes the publication protocol validates again
//! on disk.

use gen_core::refmod::{RefModMediaKind, RefModPlannedSource};
use sceneworks_core::refmod::{
    RefModArtifactFacts, RefModDecodedMedia, RefModEncoder, RefModEngine, RefModEngineError,
    RefModExtractHooks, RefModExtractRequest, RefModExtractSession, RefModExtractSource,
    RefModExtraction, RefModSessionKey, RefModSourceFormat,
};
#[cfg(native_lane)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

/// The inference extractor id (the same on both backends).
pub(crate) const REFMOD_EXTRACTOR_ID: &str = "minimax_h3_refmod";

/// The engine the worker's `ref_mod_create` handler runs.
pub(crate) fn worker_refmod_engine() -> Arc<dyn RefModEngine> {
    Arc::new(WorkerRefModEngine {
        validator: sceneworks_core::refmod::linked_refmod_engine(),
    })
}

struct WorkerRefModEngine {
    validator: Arc<dyn RefModEngine>,
}

impl RefModEngine for WorkerRefModEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        #[cfg(native_lane)]
        {
            self.validator.ensure_available()
        }
        #[cfg(not(native_lane))]
        {
            Err(no_tensor_backend())
        }
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        self.validator.validate_artifact(bytes)
    }

    fn extract(
        &self,
        request: &RefModExtractRequest,
        media: RefModDecodedMedia,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        // A single extraction is a one-request session: the extractor loads here and is released
        // at the end of this call — unless the extraction classified a fatal process fault, in
        // which case the session is forgotten: its destructor must not touch the poisoned device.
        let mut session = self.open_extract_session(&RefModSessionKey::for_request(request))?;
        let extracted = session.extract(request, media, hooks);
        crate::release_or_forget(session);
        extracted
    }

    fn open_extract_session<'a>(
        &'a self,
        key: &RefModSessionKey,
    ) -> Result<Box<dyn RefModExtractSession + 'a>, RefModEngineError> {
        #[cfg(native_lane)]
        {
            Ok(Box::new(NativeExtractSession::open(key)?))
        }
        #[cfg(not(native_lane))]
        {
            let _ = key;
            Err(no_tensor_backend())
        }
    }
}

#[cfg(not(native_lane))]
fn no_tensor_backend() -> RefModEngineError {
    RefModEngineError::EngineUnavailable(
        "This worker links no tensor backend, so it cannot extract RefMods. Run a worker with the \
         MLX (macOS) or Candle backend."
            .to_owned(),
    )
}

/// The folder of snapshot `root` the extractor reads the H3 VAE from, by the extractor's own rule:
/// MiniMax-H3-Image's `vae_diffusers/`, else MiniMax-H3's `vae/` (SW-7370). `None` without either.
fn refmod_vae_folder(root: &std::path::Path) -> Option<PathBuf> {
    ["vae_diffusers", "vae"]
        .into_iter()
        .map(|folder| root.join(folder))
        .find(|folder| folder.join("config.json").is_file())
}

/// The local snapshot root that holds the admitted encoder: the exact revision the job names, never
/// another snapshot of the same repository.
pub(crate) fn refmod_vae_root(
    request: &RefModExtractRequest,
) -> Result<PathBuf, RefModEngineError> {
    refmod_vae_root_for(&request.encoder, request.vae_snapshot_dir.as_deref())
}

/// [`refmod_vae_root`] for an encoder and its local snapshot root.
pub(crate) fn refmod_vae_root_for(
    encoder: &RefModEncoder,
    snapshot_dir: Option<&std::path::Path>,
) -> Result<PathBuf, RefModEngineError> {
    let missing = || {
        RefModEngineError::Extraction(format!(
            "The MiniMax-H3 VAE encoder ({}@{}) is not installed on this worker. Download \
             MiniMax-H3 References or MiniMax-H3-Image in the Model Manager, then retry.",
            encoder.repo, encoder.revision
        ))
    };
    let root = snapshot_dir.map(PathBuf::from).ok_or_else(missing)?;
    refmod_vae_folder(&root).ok_or_else(missing)?;
    Ok(root)
}

/// The engine's progress as `(fraction, message)` for the job, or `None` for an event that does
/// not move it. `Step { current, total }` counts the plan's WORK UNITS (SW-6062): one per encoder
/// clip across the whole plan (a still is one clip; a video may encode several) plus, in training
/// mode, one per refinement step — not sources — so the fraction and the message read the engine's
/// own `total` and never assume one step per source.
pub(crate) fn progress_report(progress: &gen_core::Progress) -> Option<(f32, String)> {
    match progress {
        gen_core::Progress::Loading(_) => {
            Some((0.02, "Loading the MiniMax-H3 VAE encoder.".to_owned()))
        }
        gen_core::Progress::Step { current, total } => {
            let total = (*total).max(1);
            let done = (*current).min(total);
            Some((
                0.05 + 0.85 * done as f32 / total as f32,
                format!("Extracting the RefMod: step {done} of {total}."),
            ))
        }
        gen_core::Progress::PostProcessing => Some((0.95, "Assembling the RefMod.".to_owned())),
        _ => None,
    }
}

/// A provider failure as a typed engine error; a cancellation stays a cancellation and a fatal
/// process fault stays a process fault. The fault is classified here, on the extracting thread
/// ([`crate::classify_engine_error`]): that latches the quarantine process-wide and marks this
/// thread's device cleanup unsafe, so the session holding the extractor is forgotten rather than
/// dropped, even when no consumer is left to see the error.
pub(crate) fn extraction_error(error: gen_core::Error) -> RefModEngineError {
    match error {
        gen_core::Error::Canceled => RefModEngineError::Canceled,
        poisoned @ gen_core::Error::ProcessPoisoned(_) => {
            match crate::classify_engine_error("RefMod extraction", poisoned) {
                crate::WorkerError::ProcessPoisoned(detail) => {
                    RefModEngineError::ProcessPoisoned(detail)
                }
                other => RefModEngineError::Extraction(other.to_string()),
            }
        }
        other => RefModEngineError::Extraction(format!("RefMod extraction failed: {other}")),
    }
}

/// The inference request over the decoded media, checked and planned before any weight is read.
/// The plan is the engine's own over the decoded frames; it matches the probed plan the job was
/// admitted with whenever the container's frame count was exact (stills and GIFs always).
pub(crate) fn planned_engine_request(
    request: &RefModExtractRequest,
    media: RefModDecodedMedia,
    cancel: gen_core::CancelFlag,
) -> Result<
    (
        gen_core::refmod::RefModExtractRequest,
        gen_core::refmod::RefModPlan,
    ),
    RefModEngineError,
> {
    if media.sources.len() != request.sources.len() {
        return Err(RefModEngineError::Extraction(format!(
            "{} sources were decoded for {} planned sources",
            media.sources.len(),
            request.sources.len()
        )));
    }
    let engine_request = media.into_engine_request(request.recipe.clone(), cancel);
    let plan = engine_request
        .plan(gen_core::refmod::RefModEncoderGeometry::MINIMAX_H3)
        .map_err(|error| RefModEngineError::Extraction(error.to_string()))?;
    Ok((engine_request, plan))
}

/// One loaded inference extractor shared by compatible requests (SW-6061): a single creation
/// opens one for its one extraction, a batch keeps one open across its items. The session owns
/// whatever the extractor keeps loaded between `extract` calls; what that is — the H3 video VAE's
/// encode half kept resident, or only its snapshot root with the VAE mapped inside each call — is
/// the pinned extractor's own choice (`MiniMaxH3RefModExtractor` on each backend), not this
/// session's. Releasing the session releases it, through `release_or_forget`: once the extracting
/// thread classified a process fault the session is forgotten, never dropped onto the device.
#[cfg(native_lane)]
struct NativeExtractSession {
    key: RefModSessionKey,
    extractor: Box<dyn gen_core::RefModExtractor>,
}

#[cfg(native_lane)]
impl NativeExtractSession {
    fn open(key: &RefModSessionKey) -> Result<Self, RefModEngineError> {
        let root = refmod_vae_root_for(&key.encoder, key.vae_snapshot_dir.as_deref())?;
        let spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(root));
        let extractor = crate::inference_runtime::load_refmod_extractor(REFMOD_EXTRACTOR_ID, &spec)
            .map_err(extraction_error)?;
        Ok(Self {
            key: key.clone(),
            extractor,
        })
    }
}

#[cfg(native_lane)]
impl RefModExtractSession for NativeExtractSession {
    fn extract(
        &mut self,
        request: &RefModExtractRequest,
        media: RefModDecodedMedia,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        if RefModSessionKey::for_request(request) != self.key {
            return Err(RefModEngineError::Extraction(format!(
                "this RefMod extractor was opened for {}@{} on {}; a request for {}@{} on {} needs \
                 its own",
                self.key.encoder.repo,
                self.key.encoder.revision,
                self.key.backend,
                request.encoder.repo,
                request.encoder.revision,
                request.backend
            )));
        }
        if hooks.cancel.is_cancelled() {
            return Err(RefModEngineError::Canceled);
        }
        let (engine_request, _plan) = planned_engine_request(request, media, hooks.cancel.clone())?;
        let artifact = self
            .extractor
            .extract(&engine_request, &mut |progress| {
                if let Some((fraction, message)) = progress_report(&progress) {
                    (hooks.progress)(fraction, &message);
                }
            })
            .map_err(extraction_error)?;
        drop(engine_request);
        // SW-6062: the VAE is resident now; its measured weights replace the header estimate in
        // every later admission for this snapshot and backend.
        let measured: u64 = self
            .extractor
            .checkpoint_weight_facts_by_source()
            .iter()
            .map(gen_core::CheckpointWeightFacts::resident_bytes)
            .sum();
        record_measured_vae_resident(&self.key, measured);
        if hooks.cancel.is_cancelled() {
            return Err(RefModEngineError::Canceled);
        }
        sceneworks_core::refmod::finish_extraction(request, artifact)
    }
}

/// What identifies one loaded VAE for its measured resident bytes: the snapshot root, the
/// repository revision and the backend (the session key, minus nothing).
#[cfg_attr(not(native_lane), allow(dead_code))]
type ResidentKey = (Option<PathBuf>, String, String, String);

#[cfg_attr(not(native_lane), allow(dead_code))]
fn resident_key(key: &RefModSessionKey) -> ResidentKey {
    (
        key.vae_snapshot_dir.clone(),
        key.encoder.repo.clone(),
        key.encoder.revision.clone(),
        key.backend.clone(),
    )
}

/// Measured resident bytes of each VAE an extractor has held in this process (SW-6062): the sum of
/// the extractor's `checkpoint_weight_facts_by_source` resident bytes while it was loaded.
#[cfg_attr(not(native_lane), allow(dead_code))]
fn measured_vae_residents() -> &'static std::sync::Mutex<std::collections::HashMap<ResidentKey, u64>>
{
    static MEASURED: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<ResidentKey, u64>>,
    > = std::sync::OnceLock::new();
    MEASURED.get_or_init(Default::default)
}

/// Record what a loaded extractor reports as resident; nothing (zero) records nothing.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn record_measured_vae_resident(key: &RefModSessionKey, bytes: u64) {
    if bytes == 0 {
        return;
    }
    measured_vae_residents()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(resident_key(key), bytes);
}

/// The resident term admission charges: the VAE's measured resident bytes when an extractor in
/// this process already held this snapshot, else the header-derived estimate.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn resident_term(key: &RefModSessionKey, estimated: u64) -> u64 {
    measured_vae_residents()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&resident_key(key))
        .copied()
        .unwrap_or(estimated)
}

// ---- memory admission ---------------------------------------------------------------------------

/// One planned source as admission prices it: its VAE input size and how many frames it encodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedEncode {
    pub width: u32,
    pub height: u32,
    /// Planned frames handed to the VAE (`1` for a still).
    pub frames: usize,
    /// `[T, H, W]` of the full encode (what training-mode refinement optimizes against).
    pub encoded_latent: [usize; 3],
}

impl PlannedEncode {
    fn from_plan(source: &RefModPlannedSource) -> Self {
        Self {
            width: source.pixel_width,
            height: source.pixel_height,
            frames: match source.kind {
                RefModMediaKind::Image => 1,
                RefModMediaKind::Video => source.frame_indices.len().max(1),
            },
            encoded_latent: source.encoded_latent,
        }
    }

    fn is_clip(&self) -> bool {
        self.frames > 1
    }
}

/// The H3 VAE's pixel frames per encoded clip: extractors prepare and encode one clip at a time
/// (`RefModEncoderGeometry::clip_spans`), so no more than one clip of a video is ever live.
const CLIP_FRAMES: usize = gen_core::refmod::RefModEncoderGeometry::MINIMAX_H3.clip_length as usize;

/// The canvas area the shared envelope prices a reference clip's encode at (the native clip fit,
/// `veda::workspace`); a larger planned clip is scaled up from it by area.
const CLIP_ENVELOPE_PIXELS: u64 = 1_032_192;

/// The peak bytes a RefMod extraction holds: the H3 video VAE's resident weights (the same
/// header-derived allocation the H3 render pricing uses for its VAE) plus the larger of the load
/// cast temporary and the encode working set of the planned sources, priced by the inference H3
/// conditioning-memory envelope — stills as image references at their planned pixel size, each
/// video as one 17-frame clip (the most the extractor ever has in the VAE). No DiT or text encoder
/// is loaded, so neither is charged.
///
/// Deliberate, safe over-pricing: the resident term prices the whole VAE component (encode AND
/// decode tensors; H3-Image's decoder is the smaller one). The extractor maps only the encode half
/// (`load_encode_only`: `encoder.*` + `quant_conv.*`), but inference exposes no encoder-only
/// allocation, and splitting the header set here would restate the provider's readset in SceneWorks. Charging the decoder's weights too
/// can only refuse an extraction that would have fit, never admit one that would not.
///
/// Returned as its two parts (SW-6061): the VAE's resident weights, held once however many
/// extractions share the loaded VAE, and this request's own working set (the larger of the load
/// cast temporary and the encode working set). The peak is their sum.
#[cfg(native_lane)]
pub(crate) fn extraction_peak_parts(
    root: &Path,
    planned: &[PlannedEncode],
    unified_memory: bool,
) -> Result<(u64, u64), String> {
    let vae = refmod_vae_folder(root)
        .ok_or_else(|| format!("{}: no vae/ or vae_diffusers/ config", root.display()))?;
    let config = std::fs::read_to_string(vae.join("config.json"))
        .map_err(|error| format!("{}: {error}", vae.join("config.json").display()))?;
    let facts = vae_encode_facts(&config, unified_memory)?;
    let headers =
        gen_core::weightsmeta::safetensors_path_tensor_headers(&vae).map_err(|e| e.to_string())?;
    let allocation = gen_core_h3::h3_memory::video_allocation(
        &headers,
        gen_core::weightsmeta::Dtype::BF16,
        true,
    )
    .map_err(|e| e.to_string())?;
    let facts = gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts {
        video_forward_extra_bytes: allocation.forward_extra_bytes,
        ..facts
    };
    let encode = planned_encode_bytes(planned, &facts)?;
    Ok((
        allocation.resident_bytes,
        allocation.load_extra_bytes.max(encode),
    ))
}

/// The encode-half facts from the snapshot's VAE config, read with the provider's own config parser
/// for this backend. MiniMax-H3-Image's config has no temporal plan; a RefMod is always encoded on
/// the video VAE's, so the clip plan comes from the shared RefMod geometry. Only the video-encoder
/// fields are read: an extraction runs no decoder and no audio VAE, so their facts keep the
/// published defaults and are never priced.
#[cfg(native_lane)]
fn vae_encode_facts(
    config: &str,
    unified_memory: bool,
) -> Result<gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts, String> {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    use runtime_cuda::memory_helpers::minimax_h3::config::MiniMaxH3VaeConfig;
    #[cfg(target_os = "macos")]
    use runtime_macos::memory_helpers::minimax_h3::config::MiniMaxH3VaeConfig;
    let geometry = gen_core::refmod::RefModEncoderGeometry::MINIMAX_H3;
    let class = serde_json::from_str::<serde_json::Value>(config).map_err(|e| e.to_string())?;
    let (cfg, clip_length, token_drop) = if class["_class_name"] == "AutoencoderKLMiniMaxH3Image" {
        let cfg =
            MiniMaxH3VaeConfig::from_image_diffusers_json(config).map_err(|e| e.to_string())?;
        (cfg, geometry.clip_length.into(), geometry.token_drop.into())
    } else {
        let cfg = MiniMaxH3VaeConfig::from_diffusers_json(config).map_err(|e| e.to_string())?;
        let (clip_length, token_drop) = (cfg.clip_length as u64, cfg.token_drop as u64);
        (cfg, clip_length, token_drop)
    };
    Ok(
        gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts {
            lazy_encode: true,
            unified_memory,
            // bf16, as both extractors run the VAE unless fp32 is asked for.
            video_element_bytes: 2,
            latent_channels: cfg.latent_channels as u64,
            pixel_channels: cfg.out_channels as u64,
            encoder_channels: cfg.block_out_channels.iter().map(|&c| c as u64).collect(),
            encoder_spatial_strides: cfg
                .spatial_downsample_factors
                .iter()
                .map(|&f| f as u64)
                .collect(),
            encoder_temporal_strides: cfg
                .temporal_downsample_factors
                .iter()
                .map(|&f| f as u64)
                .collect(),
            encoder_layers_per_block: cfg.layers_per_block as u64,
            clip_length,
            token_drop,
            // The VAE's spatial tile — the envelope tiles the encode on it (see `vae_tile`).
            tile_edge: vae_tile().0,
            tile_overlap: vae_tile().1,
            spatial_ratio: cfg.patch_size as u64,
            temporal_ratio: cfg.patch_size_t as u64,
            ..gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts::default()
        },
    )
}

/// The H3 VAE spatial tile `(edge, overlap)` in pixels that the encode envelope tiles on.
///
/// MLX: the provider's `DECODE_TILE_EDGE` / `DECODE_OVERLAP`, which are its
/// `spatial_tiling::TILE_SAMPLE_MIN_SIZE` / `TILE_SAMPLE_MIN_OVERLAP` (the values its own
/// conditioning facts use). Candle: `runtime-cuda` does not re-export `spatial_tiling`, so the
/// published `H3ConditioningMemoryFacts` defaults are used; they equal Candle's
/// `TILE_SAMPLE_MIN_SIZE` (256) / `TILE_SAMPLE_MIN_OVERLAP` (64) at the pinned revision, and a
/// macOS test pins the defaults to the MLX constants so the two cannot drift unseen.
#[cfg(native_lane)]
fn vae_tile() -> (u64, u64) {
    #[cfg(target_os = "macos")]
    {
        use runtime_macos::memory_helpers::minimax_h3::memory_strategy::{
            DECODE_OVERLAP, DECODE_TILE_EDGE,
        };
        (u64::from(DECODE_TILE_EDGE), u64::from(DECODE_OVERLAP))
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        let defaults = gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts::default();
        (defaults.tile_edge, defaults.tile_overlap)
    }
}

/// The stored file's bytes, read whole before it is decoded; a file that is gone fails the decode.
fn encoded_file_bytes(path: &std::path::Path) -> u64 {
    std::fs::metadata(path).map_or(0, |metadata| metadata.len())
}

/// The transient peak of decoding one source, beside the frames it keeps. A still or a GIF frame is
/// decoded at its STORED size, however small `maxEdge` makes the kept copy: the encoded file, the
/// decoded pixels (up to 16-bit RGBA; a GIF's canvas and frame are two RGBA8 copies), their RGB8
/// copy and the Lanczos resize. A video's frames come from ffmpeg already at the decode size.
fn source_decode_bytes(source: &RefModExtractSource) -> u64 {
    const DECODED_BYTES: u64 = 8;
    const RGB_BYTES: u64 = 3;
    let probe = &source.probe;
    let (decode_width, decode_height) = (probe.decode_width, probe.decode_height);
    let from_ffmpeg =
        probe.info.kind == RefModMediaKind::Video && source.format != RefModSourceFormat::Gif;
    let (width, height, file) = if from_ffmpeg {
        (decode_width, decode_height, 0)
    } else {
        (
            probe.original.width,
            probe.original.height,
            encoded_file_bytes(&source.path),
        )
    };
    let resize = if (width, height) == (decode_width, decode_height) {
        0
    } else {
        // Sizes whose accounting overflows are refused by the budget, not waved through.
        gen_core::imageops::resize_lanczos_u8_host_bytes(height, width, decode_height, decode_width)
            .unwrap_or(u64::MAX)
    };
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(DECODED_BYTES + RGB_BYTES)
        .saturating_add(file)
        .saturating_add(resize)
}

/// The transient peak of decoding one mask, beside its weights: the encoded file, the decoded pixels
/// (up to 16-bit RGBA), their RGBA8 copy and their luma copy.
fn mask_decode_bytes(image: &sceneworks_core::refmod::RefModExtractMaskImage) -> u64 {
    let Some(path) = &image.path else {
        return 0;
    };
    u64::from(image.width)
        .saturating_mul(u64::from(image.height))
        .saturating_mul(8 + 4 + 1)
        .saturating_add(encoded_file_bytes(path))
}

/// Host bytes the extraction holds outside the VAE while it runs. Held throughout:
///
/// * every source decoded at its planned decode size and frame count (RGB8), all at once — the
///   decode is bounded by the probe, so these are the sizes that are live;
/// * the mask weights (`f32`).
///
/// On top of them, the larger of two phases that never overlap. The decode: one source or mask at a
/// time ([`source_decode_bytes`], [`mask_decode_bytes`]). Then the extraction:
///
/// * one encoder clip of prepared frames (RGB8 at the planned pixel size) for the largest source —
///   extractors prepare a clip at a time;
/// * training-mode refinement: the full encode latent and its optimizer state (parameter, gradient,
///   two Adam moments, reconstruction and target, `f32`) for the largest source, since refinement
///   runs on the host latent one source at a time;
/// * the assembled latent stack (stacked, repeated and budget-fitted copies, `f32`).
pub(crate) fn extraction_host_bytes(request: &RefModExtractRequest) -> u64 {
    let decoded = request
        .sources
        .iter()
        .map(|source| {
            let info = &source.probe.info;
            (info.frames as u64)
                .saturating_mul(u64::from(info.width))
                .saturating_mul(u64::from(info.height))
                .saturating_mul(3)
        })
        .fold(0, u64::saturating_add);
    let prepared_clip = request
        .plan
        .sources
        .iter()
        .map(|planned| {
            let frames = if planned.kind == RefModMediaKind::Video {
                planned.frame_indices.len().min(CLIP_FRAMES)
            } else {
                1
            };
            (frames as u64)
                .saturating_mul(u64::from(planned.pixel_width))
                .saturating_mul(u64::from(planned.pixel_height))
                .saturating_mul(3)
        })
        .max()
        .unwrap_or(0);
    let masks = request.mask.as_ref().map_or(0, |mask| {
        mask.images
            .iter()
            .map(|image| u64::from(image.width) * u64::from(image.height) * 4)
            .fold(0, u64::saturating_add)
    });
    let decoding = request
        .sources
        .iter()
        .map(source_decode_bytes)
        .chain(
            request
                .mask
                .iter()
                .flat_map(|mask| mask.images.iter().map(mask_decode_bytes)),
        )
        .max()
        .unwrap_or(0);
    let latent_cells = |shape: [usize; 3]| (shape[0] * shape[1] * shape[2]) as u64 * 24 * 4;
    let refinement = if request.recipe.effective_refine_steps() > 0 {
        request
            .plan
            .sources
            .iter()
            .map(|planned| latent_cells(planned.encoded_latent).saturating_mul(6))
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    let [_, t, h, w] = request.plan.latent_shape;
    let stack = latent_cells([request.plan.repeated_frames.max(t), h, w]).saturating_mul(3);
    let extracting = prepared_clip
        .saturating_add(refinement)
        .saturating_add(stack);
    decoded
        .saturating_add(masks)
        .saturating_add(decoding.max(extracting))
}

/// The admission demand per memory pool: `(device, host)`. On unified memory the host-side bytes
/// share the one pool with the VAE, so they are added to it; on a discrete GPU they are host RAM.
pub(crate) fn extraction_demand(peak: u64, host: u64, unified_memory: bool) -> (u64, u64) {
    if unified_memory {
        (peak.saturating_add(host), 0)
    } else {
        (peak, host)
    }
}

/// Refuse when the host-side bytes exceed the host RAM available right now (discrete-GPU hosts;
/// unified memory prices them in the one pool instead).
pub(crate) fn host_admission_decision(needed: u64, available: Option<u64>) -> Result<(), String> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let decision = crate::admission::utility::admit_refmod_host(needed, available);
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            if refusal.reason_code == "budget_probe_unavailable" {
                Err(
                    "available host RAM could not be read; refusing to decode the RefMod sources unbounded"
                        .to_owned(),
                )
            } else {
                Err(format!(
                    "decoding the RefMod sources needs about {:.1} GB of host RAM, but {:.1} GB is \
                     available. Use fewer or smaller sources, lower maxFrames or maxEdge, or free host \
                     memory and retry.",
                    needed as f64 / GIB,
                    available.unwrap_or(0) as f64 / GIB
                ))
            }
        }
        _ => Ok(()),
    }
}

/// The encode working set of the planned sources: the stills together as image references at
/// their planned sizes, and each video as one encoder clip; the extractor encodes one source at a
/// time, so the peak is the larger of the two.
pub(crate) fn planned_encode_bytes(
    planned: &[PlannedEncode],
    facts: &gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts,
) -> Result<u64, String> {
    let stills: Vec<[u32; 2]> = planned
        .iter()
        .filter(|source| !source.is_clip())
        .map(|source| [source.width, source.height])
        .collect();
    let mut peak = if stills.is_empty() {
        0
    } else {
        encode_workspace_bytes(&stills, facts)?
    };
    for clip in planned.iter().filter(|source| source.is_clip()) {
        peak = peak.max(clip_workspace_bytes(clip.width, clip.height, facts)?);
    }
    Ok(peak)
}

/// The encode working set for still sources at `planned_pixels`, priced as image references on a
/// canvas the size of the largest source so the shared envelope keeps each at its planned size.
pub(crate) fn encode_workspace_bytes(
    planned_pixels: &[[u32; 2]],
    facts: &gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts,
) -> Result<u64, String> {
    let width = planned_pixels.iter().map(|p| p[0]).max().unwrap_or(0);
    let height = planned_pixels.iter().map(|p| p[1]).max().unwrap_or(0);
    // Only the reference geometry is read; the pixels are never touched.
    let conditioning: Vec<gen_core::Conditioning> = planned_pixels
        .iter()
        .map(|&[width, height]| gen_core::Conditioning::Reference {
            image: gen_core::Image {
                width,
                height,
                pixels: Vec::new(),
            },
            strength: None,
        })
        .collect();
    let shape = gen_core_h3::veda::workspace::Request {
        veda: None,
        width,
        height,
        // The envelope requires a resolved clip; a still reference is one latent frame either way.
        frames: 5,
        count: 1,
        prompt: "",
        conditioning: &conditioning,
        reference_image_short_edge: Some(width.min(height).max(1)),
        reference_image_resize_mode: Some(gen_core::ReferenceImageResizeMode::Max),
        refmods: None,
        checkpoint: None,
    };
    gen_core_h3::h3_conditioning_memory::workspace(&shape, facts)
        .map(|workspace| workspace.conditioning_bytes)
        .map_err(|e| e.to_string())
}

/// The encode working set of one 17-frame clip at `width x height`. The shared envelope prices a
/// reference clip as exactly one clip when the request is one clip long (17 frames), on its native
/// ~1 MP canvas at the clip's aspect; a larger planned clip is scaled up by area (every encode term
/// grows at most linearly with area under spatial tiling), a smaller one keeps the canvas price.
/// Both directions can only over-price.
pub(crate) fn clip_workspace_bytes(
    width: u32,
    height: u32,
    facts: &gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts,
) -> Result<u64, String> {
    let conditioning = [gen_core::Conditioning::ReferenceVideo {
        frames: vec![gen_core::Image {
            width,
            height,
            pixels: Vec::new(),
        }],
        fps: 24.0,
        audio: None,
    }];
    let shape = gen_core_h3::veda::workspace::Request {
        veda: None,
        width: width.max(32),
        height: height.max(32),
        frames: CLIP_FRAMES as u32,
        count: 1,
        prompt: "",
        conditioning: &conditioning,
        reference_image_short_edge: None,
        reference_image_resize_mode: None,
        refmods: None,
        checkpoint: None,
    };
    let canvas = gen_core_h3::h3_conditioning_memory::workspace(&shape, facts)
        .map(|workspace| workspace.conditioning_bytes)
        .map_err(|e| e.to_string())?;
    let area = u64::from(width) * u64::from(height);
    if area <= CLIP_ENVELOPE_PIXELS {
        return Ok(canvas);
    }
    Ok(
        ((canvas as u128 * area as u128).div_ceil(CLIP_ENVELOPE_PIXELS as u128))
            .min(u64::MAX as u128) as u64,
    )
}

/// Refuse an extraction whose priced peak exceeds what this lane has free — the same lane budget
/// (unified total minus the host reserve on macOS, free VRAM minus the dedicated reserve on CUDA)
/// the other single-model GPU jobs admit against. An unreadable budget refuses rather than running
/// unbounded.
pub(crate) fn admission_decision(
    needed_bytes: u64,
    available_gb: Option<f64>,
) -> Result<(), String> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let decision =
        crate::admission::utility::admit_refmod_device(backend, needed_bytes, available_gb);
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            if refusal.reason_code == "budget_probe_unavailable" {
                Err(
                    "the GPU memory budget is unavailable; refusing an unbounded RefMod extraction"
                        .to_owned(),
                )
            } else {
                let needed_gb = needed_bytes as f64 / GIB;
                let available_gb = available_gb.unwrap_or(0.0);
                Err(format!(
                    "RefMod extraction needs about {needed_gb:.1} GB (MiniMax-H3 video VAE encoder plus \
                     the encode working set), but {available_gb:.1} GB is available. Lower shortEdge, use \
                     fewer or shorter sources, or free GPU memory and retry."
                ))
            }
        }
        _ => Ok(()),
    }
}

/// Every planned source's VAE input, read from the job's plan over the probed geometry — no decode.
pub(crate) fn planned_encodes(request: &RefModExtractRequest) -> Vec<PlannedEncode> {
    request
        .plan
        .sources
        .iter()
        .map(PlannedEncode::from_plan)
        .collect()
}

/// What one extraction needs (SW-6061): the VAE's resident weights, its own device working set and
/// the host bytes it decodes. Extractions that share one loaded VAE run one at a time, so a batch
/// needs the resident weights once plus the largest single working set — never their sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExtractionPrice {
    pub resident: u64,
    pub working: u64,
    pub host: u64,
}

/// The lane budget extractions are admitted against, read once before anything loads: the GPU
/// budget in GB and, on a discrete-GPU host, the host RAM available.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExtractionBudget {
    pub available_gb: Option<f64>,
    pub host_available: Option<u64>,
    pub unified_memory: bool,
}

/// Admit one priced extraction against `budget`: its peak (the resident VAE plus its own working
/// set) on the device pool, its decoded sources on the host pool (or the one pool on unified
/// memory).
pub(crate) fn admit_price(
    price: &ExtractionPrice,
    budget: &ExtractionBudget,
) -> Result<(), String> {
    let (device, host) = extraction_demand(
        price.resident.saturating_add(price.working),
        price.host,
        budget.unified_memory,
    );
    host_admission_decision(host, budget.host_available)?;
    admission_decision(device, budget.available_gb)
}

/// Every item of a batch admitted against one budget read before the batch loads anything. The
/// items share one loaded VAE and run one at a time, so each is admitted at the resident VAE plus
/// its own working set; an item that cannot fit is refused alone (the others still run), and a
/// batch whose items each fit is admitted however many it holds.
pub(crate) fn admit_batch(
    prices: &[ExtractionPrice],
    budget: &ExtractionBudget,
) -> Vec<Result<(), String>> {
    prices
        .iter()
        .map(|price| admit_price(price, budget))
        .collect()
}

/// Price one extraction from its plan and the VAE headers — no decode, no load.
#[cfg(native_lane)]
pub(crate) async fn price_extraction(
    request: &RefModExtractRequest,
) -> crate::WorkerResult<ExtractionPrice> {
    let invalid = |message: String| crate::WorkerError::InvalidPayload(message);
    let root = refmod_vae_root(request).map_err(|error| invalid(error.to_string()))?;
    let planned = planned_encodes(request);
    let unified = cfg!(target_os = "macos");
    let host = extraction_host_bytes(request);
    let (resident, working) = crate::load_progress::spawn_blocking(move || {
        extraction_peak_parts(&root, &planned, unified)
    })
    .await
    .map_err(|error| crate::task_join_error("refmod admission", error))?
    .map_err(|detail| invalid(format!("RefMod extraction could not be priced: {detail}")))?;
    Ok(ExtractionPrice {
        resident: resident_term(&RefModSessionKey::for_request(request), resident),
        working,
        host,
    })
}

/// Evict a resident generator or transform, then read the budget the extractions will run in.
#[cfg(native_lane)]
pub(crate) async fn read_extraction_budget(
    settings: &crate::Settings,
) -> crate::WorkerResult<ExtractionBudget> {
    crate::generator_cache::evict_cached_generator().await?;
    crate::transform_cache::evict_resident_transform().await?;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let host_available = crate::admission::budget::probe_host_available_bytes().await;
    #[cfg(target_os = "macos")]
    let host_available = None;
    Ok(ExtractionBudget {
        available_gb: crate::admission::budget::probe_lane_available_gb(&settings.gpu_id)
            .await
            .ok(),
        host_available,
        unified_memory: cfg!(target_os = "macos"),
    })
}

/// Price the job and admit it against this worker's lane before anything is decoded or loaded.
/// Evicts a resident generator or transform first, so the budget it reads is the one the
/// extraction will run in.
#[cfg(native_lane)]
pub(crate) async fn admit_extraction(
    settings: &crate::Settings,
    request: &RefModExtractRequest,
) -> crate::WorkerResult<()> {
    let price = price_extraction(request).await?;
    let budget = read_extraction_budget(settings).await?;
    admit_price(&price, &budget).map_err(crate::WorkerError::InvalidPayload)
}

#[cfg(test)]
#[path = "refmod_engine_tests.rs"]
mod tests;
