//! The worker's RefMod engine (SW-F281 / SW-6056 B2): the inference artifact validator that every
//! process shares ([`sceneworks_core::refmod::linked_refmod_engine`]) plus the inference VAE-only
//! extractor provider (`minimax_h3_refmod`), loaded through this worker's provider registry for its
//! active backend — MLX on macOS, Candle off-Mac. Extraction runs only here, in the worker process;
//! the API only validates.
//!
//! The extraction loads the H3 video VAE's encode half from the pinned `MiniMaxAI/MiniMax-H3`
//! snapshot the job was admitted against (no DiT, no text encoder), encodes the ordered source
//! images under the inference plan for the job's recipe, stamps SceneWorks provenance and returns
//! the file bytes the publication protocol validates again on disk.

#[cfg(native_lane)]
use sceneworks_core::refmod::RefModExtractSource;
use sceneworks_core::refmod::{
    RefModArtifactFacts, RefModEngine, RefModEngineError, RefModExtractHooks, RefModExtractRequest,
    RefModExtraction,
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
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        #[cfg(native_lane)]
        {
            extract_native(request, hooks)
        }
        #[cfg(not(native_lane))]
        {
            let _ = (request, hooks);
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

/// The local snapshot root that holds the admitted VAE's `vae/`: the exact revision the job names,
/// never another snapshot of the same repository (the provenance records that revision).
pub(crate) fn refmod_vae_root(
    request: &RefModExtractRequest,
) -> Result<PathBuf, RefModEngineError> {
    let missing = || {
        RefModEngineError::Extraction(format!(
            "The MiniMax-H3 video VAE ({}@{}) is not installed on this worker. Download MiniMax-H3 \
             References in the Model Manager, then retry.",
            request.vae.repo, request.vae.revision
        ))
    };
    let root = request.vae_snapshot_dir.clone().ok_or_else(missing)?;
    if !root.join("vae").join("config.json").is_file() {
        return Err(missing());
    }
    Ok(root)
}

/// The engine's progress as `(fraction, message)` for the job, or `None` for an event that does
/// not move it. `Step` is one finished source.
pub(crate) fn progress_report(
    progress: &gen_core::Progress,
    sources: usize,
) -> Option<(f32, String)> {
    match progress {
        gen_core::Progress::Loading(_) => {
            Some((0.02, "Loading the MiniMax-H3 video VAE encoder.".to_owned()))
        }
        gen_core::Progress::Step { current, total } => {
            let total = (*total).max(1);
            let done = (*current).min(total);
            Some((
                0.05 + 0.85 * done as f32 / total as f32,
                format!("Encoded image {done} of {}.", sources.max(total as usize)),
            ))
        }
        gen_core::Progress::PostProcessing => Some((0.95, "Assembling the RefMod.".to_owned())),
        _ => None,
    }
}

/// A provider failure as a typed engine error; a cancellation stays a cancellation.
pub(crate) fn extraction_error(error: gen_core::Error) -> RefModEngineError {
    match error {
        gen_core::Error::Canceled => RefModEngineError::Canceled,
        other => RefModEngineError::Extraction(format!("RefMod extraction failed: {other}")),
    }
}

/// Decode one fingerprinted source to the RGB8 image the extractor encodes. An alpha channel is
/// dropped (upstream `convert("RGB")`), as every native reference image is.
#[cfg(native_lane)]
fn decode_source(source: &RefModExtractSource) -> Result<gen_core::Image, RefModEngineError> {
    let decoded = crate::image_decode::decode_image_any(&source.path).map_err(|error| {
        RefModEngineError::Extraction(format!(
            "RefMod source {} could not be decoded ({}): {error}",
            source.asset_id,
            source.path.display()
        ))
    })?;
    let rgb = decoded.to_rgb8();
    Ok(gen_core::Image {
        width: rgb.width(),
        height: rgb.height(),
        pixels: rgb.into_raw(),
    })
}

/// The inference extraction request for decoded `images` (in source order), labelled with their
/// asset ids so a plan or refusal names the asset.
pub(crate) fn engine_extract_request(
    request: &RefModExtractRequest,
    images: Vec<gen_core::Image>,
    recipe: gen_core::refmod::RefModRecipe,
    cancel: gen_core::CancelFlag,
) -> gen_core::refmod::RefModExtractRequest {
    gen_core::refmod::RefModExtractRequest {
        sources: request
            .sources
            .iter()
            .zip(images)
            .map(|(source, image)| gen_core::refmod::RefModSource::image(&source.asset_id, image))
            .collect(),
        mask: None,
        recipe,
        cancel,
    }
}

#[cfg(native_lane)]
fn extract_native(
    request: &RefModExtractRequest,
    hooks: &RefModExtractHooks<'_>,
) -> Result<RefModExtraction, RefModEngineError> {
    let canceled = || hooks.cancel.is_cancelled();
    if canceled() {
        return Err(RefModEngineError::Canceled);
    }
    let root = refmod_vae_root(request)?;
    let recipe = sceneworks_core::refmod::engine_recipe(&request.recipe)?;
    let mut images = Vec::with_capacity(request.sources.len());
    for source in &request.sources {
        if canceled() {
            return Err(RefModEngineError::Canceled);
        }
        images.push(decode_source(source)?);
    }
    let engine_request =
        engine_extract_request(request, images, recipe.clone(), hooks.cancel.clone());
    // The plan refusals (source bounds, recipe) before any weight is read.
    engine_request
        .validate()
        .map_err(|error| RefModEngineError::Extraction(error.to_string()))?;
    let spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(root));
    let extractor = crate::inference_runtime::load_refmod_extractor(REFMOD_EXTRACTOR_ID, &spec)
        .map_err(extraction_error)?;
    let sources = request.sources.len();
    let artifact = extractor
        .extract(&engine_request, &mut |progress| {
            if let Some((fraction, message)) = progress_report(&progress, sources) {
                (hooks.progress)(fraction, &message);
            }
        })
        .map_err(extraction_error)?;
    drop(extractor);
    if canceled() {
        return Err(RefModEngineError::Canceled);
    }
    sceneworks_core::refmod::finish_extraction(request, &recipe, artifact)
}

// ---- memory admission ---------------------------------------------------------------------------

/// The peak bytes a RefMod extraction holds: the H3 video VAE's resident weights (the same
/// header-derived allocation the H3 render pricing uses for its VAE) plus the larger of the load
/// cast temporary and the encode working set of the planned sources, priced by the inference H3
/// conditioning-memory envelope for image references at the planned pixel size. No DiT or text
/// encoder is loaded, so neither is charged.
///
/// Deliberate, safe over-pricing: the resident term prices the whole `vae/` component (encode AND
/// decode tensors). The extractor maps only the encode half (`load_encode_only`: `encoder.*` +
/// `quant_conv.*`), but inference exposes no encoder-only allocation, and splitting the header
/// set here would restate the provider's readset in SceneWorks. Charging the decoder's weights too
/// can only refuse an extraction that would have fit, never admit one that would not.
#[cfg(native_lane)]
pub(crate) fn extraction_peak_bytes(
    root: &Path,
    planned_pixels: &[[u32; 2]],
    unified_memory: bool,
) -> Result<u64, String> {
    let vae = root.join("vae");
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
    let encode = encode_workspace_bytes(planned_pixels, &facts)?;
    Ok(allocation
        .resident_bytes
        .saturating_add(allocation.load_extra_bytes.max(encode)))
}

/// The encode-half facts from the snapshot's `vae/config.json`, read with the provider's own config
/// parser for this backend. Only the video-encoder fields are read: an extraction runs no decoder and
/// no audio VAE, so their facts keep the published defaults and are never priced.
#[cfg(native_lane)]
fn vae_encode_facts(
    config: &str,
    unified_memory: bool,
) -> Result<gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts, String> {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    use runtime_cuda::memory_helpers::minimax_h3::config::MiniMaxH3VaeConfig;
    #[cfg(target_os = "macos")]
    use runtime_macos::memory_helpers::minimax_h3::config::MiniMaxH3VaeConfig;
    let cfg = MiniMaxH3VaeConfig::from_diffusers_json(config).map_err(|e| e.to_string())?;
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
            clip_length: cfg.clip_length as u64,
            token_drop: cfg.token_drop as u64,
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

/// Host bytes the decoded sources hold while the extraction runs: every source is decoded to
/// full-resolution RGB8 before the extractor plans and resizes it, so the probed source sizes are
/// what is live, all at once.
pub(crate) fn decoded_source_bytes(request: &RefModExtractRequest) -> u64 {
    request
        .sources
        .iter()
        .map(|source| u64::from(source.width) * u64::from(source.height) * 3)
        .fold(0, u64::saturating_add)
}

/// The admission demand per memory pool: `(device, host)`. On unified memory the decoded sources
/// share the one pool with the VAE, so they are added to it; on a discrete GPU they are host RAM.
pub(crate) fn extraction_demand(peak: u64, decoded: u64, unified_memory: bool) -> (u64, u64) {
    if unified_memory {
        (peak.saturating_add(decoded), 0)
    } else {
        (peak, decoded)
    }
}

/// Refuse when the decoded sources exceed the host RAM available right now (discrete-GPU hosts;
/// unified memory prices them in the one pool instead).
#[cfg(any(test, not(target_os = "macos")))]
pub(crate) fn host_admission_decision(needed: u64, available: Option<u64>) -> Result<(), String> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if needed == 0 {
        return Ok(());
    }
    let available = available.ok_or_else(|| {
        "available host RAM could not be read; refusing to decode the RefMod sources unbounded"
            .to_owned()
    })?;
    if needed > available {
        return Err(format!(
            "decoding the RefMod source images needs about {:.1} GB of host RAM, but {:.1} GB is \
             available. Use fewer or smaller source images, or free host memory and retry.",
            needed as f64 / GIB,
            available as f64 / GIB
        ));
    }
    Ok(())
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

/// Refuse an extraction whose priced peak exceeds what this lane has free — the same lane budget
/// (unified total minus the host reserve on macOS, free VRAM minus the dedicated reserve on CUDA)
/// the other single-model GPU jobs admit against. An unreadable budget refuses rather than running
/// unbounded.
pub(crate) fn admission_decision(
    needed_bytes: u64,
    available_gb: Option<f64>,
) -> Result<(), String> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let available_gb = available_gb.ok_or_else(|| {
        "the GPU memory budget is unavailable; refusing an unbounded RefMod extraction".to_owned()
    })?;
    let needed_gb = needed_bytes as f64 / GIB;
    if needed_gb > available_gb {
        return Err(format!(
            "RefMod extraction needs about {needed_gb:.1} GB (MiniMax-H3 video VAE encoder plus \
             the encode working set), but {available_gb:.1} GB is available. Lower shortEdge, use \
             fewer source images, or free GPU memory and retry."
        ));
    }
    Ok(())
}

/// The planned VAE input size of every source, read from the inference plan over the sources'
/// probed geometry — no decode.
pub(crate) fn planned_source_pixels(
    request: &RefModExtractRequest,
) -> Result<Vec<[u32; 2]>, RefModEngineError> {
    let recipe = sceneworks_core::refmod::engine_recipe(&request.recipe)?;
    let inputs: Vec<gen_core::refmod::RefModPlanInput> = request
        .sources
        .iter()
        .map(|source| {
            gen_core::refmod::RefModPlanInput::Media(gen_core::refmod::RefModSourceInfo {
                label: source.asset_id.clone(),
                kind: gen_core::refmod::RefModMediaKind::Image,
                width: source.width,
                height: source.height,
                frames: 1,
                fps: None,
            })
        })
        .collect();
    let plan = gen_core::refmod::plan_extraction(
        &inputs,
        gen_core::refmod::RefModMaskLayout::None,
        &recipe,
        gen_core::refmod::RefModEncoderGeometry::MINIMAX_H3,
    )
    .map_err(|error| RefModEngineError::Extraction(error.to_string()))?;
    Ok(plan
        .sources
        .iter()
        .map(|source| [source.pixel_width, source.pixel_height])
        .collect())
}

/// Price the job and admit it against this worker's lane before anything loads. Evicts a resident
/// generator or transform first, so the budget it reads is the one the extraction will run in.
#[cfg(native_lane)]
pub(crate) async fn admit_extraction(
    settings: &crate::Settings,
    request: &RefModExtractRequest,
) -> crate::WorkerResult<()> {
    let invalid = |message: String| crate::WorkerError::InvalidPayload(message);
    let root = refmod_vae_root(request).map_err(|error| invalid(error.to_string()))?;
    let planned = planned_source_pixels(request).map_err(|error| invalid(error.to_string()))?;
    let unified = cfg!(target_os = "macos");
    let decoded = decoded_source_bytes(request);
    let peak = crate::load_progress::spawn_blocking(move || {
        extraction_peak_bytes(&root, &planned, unified)
    })
    .await
    .map_err(|error| crate::task_join_error("refmod admission", error))?
    .map_err(|detail| invalid(format!("RefMod extraction could not be priced: {detail}")))?;
    crate::generator_cache::evict_cached_generator().await?;
    crate::transform_cache::evict_resident_transform().await?;
    let (device, host) = extraction_demand(peak, decoded, unified);
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    host_admission_decision(host, crate::yue2_admission::host_available_bytes().await)
        .map_err(invalid)?;
    #[cfg(target_os = "macos")]
    debug_assert_eq!(host, 0, "unified memory has one pool");
    let available_gb = crate::fit_gate::lane_available_gb(&settings.gpu_id).await;
    admission_decision(device, available_gb).map_err(invalid)
}

#[cfg(test)]
#[path = "refmod_engine_tests.rs"]
mod tests;
