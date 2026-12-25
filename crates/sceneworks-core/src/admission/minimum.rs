//! Minimum-memory admission seam (`SW-7417` / `MMA-1`).
//!
//! Pure, cfg-free shared seam for minimum-memory admission across every job lane:
//! - [`MinimumProvider`] per job kind (`E1`, `E2`), backed by the packaged anchor store with zero
//!   model-file reads and zero loader-closure currency checks (`E7`).
//! - [`RefusalRuleProvider`] per lane (`D8`, `D12`, `E3`, `E10`), encapsulating each lane's exact
//!   legacy refusal rule so no request admitted today is ever newly refused.
//! - [`evaluate_pre_guard_minimum`] for the worker pre-source-guard check (`E3`).
//! - [`evaluate_submit_capacity_minimum`] for the API submit-time capacity check (`E4`).

use gen_core::{MemoryStrategy, MemoryStrategyParameters};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contracts::{
    minimax_h3_image_expander_model, JobType, JsonObject, MINIMAX_H3_IMAGE_EXPANDER_MODEL_KEY,
    MINIMAX_H3_IMAGE_PE_TIER_KEY,
};
use crate::dataset_batch_describe::{tiered_describer, JOYCAPTION_REPO, VISION_CAPTIONER_REPO};
use crate::image_request::ordered_image_reference_ids_for_model;
use crate::loop_utility;
use crate::memory_anchor::{
    gib_to_bytes, inference_canvas, windowed_transformer_bytes, AnchorBackend, AnchorDerivedPhases,
    ArchitectureFacts, AudioAnchorKey, ComponentBytes, MemoryAnchorStore, ModelQuantAnchors,
    ModelQuantKey, OptimizedAudioScaleRequest, OptimizedImageScaleRequest,
    OptimizedLlmVlmScaleRequest, OptimizedTrainingScaleRequest, OptimizedVideoScaleRequest,
    RequestRegime, TrainingAnchorKey, TrainingAnchorMode, DEDICATED_VRAM_ALLOCATOR_SLACK_GB,
    MLX_OS_APP_RESERVE_GB,
};
use crate::memory_calibration::{Ltx25Decoder, Ltx25TransformerVariant};
use crate::model_artifacts::artifact_selection::requested_runtime_variant_typed;
use crate::resolved_options::{RouteField, RouteOptionFacts};
use crate::training::iris::{
    curricula, iris_objective_memory_floor, iris_training_geometry, is_iris_training_kernel,
    IrisObjective,
};
use crate::training::{training_admission_geometry, TrainingConfig};
use crate::video_request::video_frame_count;

use super::{
    AdmissionPhase, AdmissionRefusal, BackendBudget, BudgetDomain, DomainBudget, EvidenceBasis,
    MemoryWarning, MemoryWarningPhase,
};

const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Job kind axis for minimum providers (`REQUIREMENTS.md` §4, `E2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinimumJobKind {
    Image,
    Video,
    LlmVlm,
    Training,
    Audio,
    OtherModel,
}

impl MinimumJobKind {
    pub const fn for_job_type(job_type: &JobType) -> Option<Self> {
        match job_type {
            JobType::ImageGenerate
            | JobType::ImageEdit
            | JobType::ImageDetail
            | JobType::ImageUpscale
            | JobType::ImageDepth
            | JobType::ImageDlss5
            | JobType::VectorGenerate => Some(Self::Image),
            JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::VideoUpscale => Some(Self::Video),
            JobType::ImageVqa
            | JobType::ImageInterleave
            | JobType::PromptRefine
            | JobType::DatasetBatchDescribe
            | JobType::TrainingCaption => Some(Self::LlmVlm),
            JobType::LoraTrain | JobType::ControlTraining => Some(Self::Training),
            JobType::AudioGenerate => Some(Self::Audio),
            JobType::RefModCreate
            | JobType::RefModBatchCreate
            | JobType::DatasetUpscale
            | JobType::DatasetSubjectMask
            | JobType::ImageSegment
            | JobType::ModelConvert => Some(Self::OtherModel),
            _ => None,
        }
    }
}

/// Pure, catalog-only context passed to a [`MinimumProvider`] (`E1`, `E2`, `E3`, `E4`, `E7`).
///
/// Carries only the job type, payload, target backend, visible device count, and the packaged
/// anchor store. Never touches model files on disk or loader-closure currency.
#[derive(Clone, Copy)]
pub struct MinimumLookupContext<'a> {
    pub job_type: &'a JobType,
    pub payload: &'a JsonObject,
    pub backend: &'a str,
    pub store: Option<&'a MemoryAnchorStore>,
    /// Number of visible training devices on the target host (defaults to 1).
    pub visible_devices: u64,
}

impl<'a> MinimumLookupContext<'a> {
    pub fn new(
        job_type: &'a JobType,
        payload: &'a JsonObject,
        backend: &'a str,
        store: Option<&'a MemoryAnchorStore>,
    ) -> Self {
        Self {
            job_type,
            payload,
            backend,
            store,
            visible_devices: 1,
        }
    }

    pub fn with_visible_devices(mut self, visible_devices: u64) -> Self {
        self.visible_devices = visible_devices.max(1);
        self
    }
}

/// Reserve semantics carried by a [`ComputedMinimum`] (`SW-7417`, `E3`, `E4`, `E10`).
///
/// Different lanes record minimums with different reserve conventions:
/// - Measured/derived image/video minimums are raw peak bytes and must be compared against the
///   host budget/capacity after subtracting the backend's SW-F352 reserve
///   (`LEGACY_UNIFIED_FALLBACK_RESERVE_GB` on MLX, `DEDICATED_VRAM_ALLOCATOR_SLACK_GB` on Candle).
/// - Iris Candle training floors already fold dedicated-VRAM allocator slack into each table row
///   (`iris_training::under_floor` uses `reserve = 0.0`), so subtracting an extra 2 GiB would
///   double-count reserve.
/// - Iris MLX training floors are judged against unified memory minus `MLX_OS_APP_RESERVE_GB`
///   (4.0 GiB), which is stricter than `LEGACY_UNIFIED_FALLBACK_RESERVE_GB` (2.0 GiB).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinimumReserveRule {
    /// Apply the backend's standard SW-F352 reserve already carried by the probed budget/capacity.
    BackendDefault,
    /// Minimum already folds in the backend reserve (no reserve subtracted from raw total/free).
    IncludedInMinimum,
    /// Apply at least this many reserve bytes (`default_reserve_bytes.max(min_reserve_bytes)`),
    /// e.g. Iris MLX `MLX_OS_APP_RESERVE_GB` (4.0 GiB).
    AtLeastBytes(u64),
}

impl MinimumReserveRule {
    /// Resolve the reserve in bytes to subtract given the probe/capacity's default reserve.
    pub const fn resolve_reserve_bytes(self, default_reserve_bytes: u64) -> u64 {
        match self {
            Self::BackendDefault => default_reserve_bytes,
            Self::IncludedInMinimum => 0,
            Self::AtLeastBytes(min_reserve_bytes) => {
                if default_reserve_bytes > min_reserve_bytes {
                    default_reserve_bytes
                } else {
                    min_reserve_bytes
                }
            }
        }
    }
}

/// Computed absolute minimum memory requirement for a job at its request geometry (`E1`, `E2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputedMinimum {
    pub job_kind: MinimumJobKind,
    pub model_id: String,
    pub tier: String,
    pub backend: String,
    pub domain: BudgetDomain,
    pub minimum_bytes: u64,
    pub basis: EvidenceBasis,
    pub source_anchor_id: Option<String>,
    /// Reserve semantics to apply when comparing `minimum_bytes` against a host budget/capacity.
    pub reserve_rule: MinimumReserveRule,
    /// Whether the request carries an exact-replay rung pin (`E5`), in which case admission never
    /// switches its composition and exact-replay semantics remain unchanged.
    pub exact_replay_pinned: bool,
    /// Whether any requested overlay lacked a recorded byte size and was left unpriced (`E2`).
    pub unpriced_overlay: bool,
    /// Optimized composition (every equivalent measure implemented for this cell engaged at once)
    /// selected when the lane's own candidates do not fit (`D4`, `E5`, `E6`).
    pub optimized_strategy: MemoryStrategy,
    pub optimized_parameters: MemoryStrategyParameters,
}

/// Result of resolving a job's minimum memory requirement (`D3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MinimumResolution {
    Resolved(ComputedMinimum),
    None {
        job_kind: Option<MinimumJobKind>,
        reason: String,
    },
}

impl MinimumResolution {
    pub fn resolved(&self) -> Option<&ComputedMinimum> {
        match self {
            Self::Resolved(min) => Some(min),
            Self::None { .. } => None,
        }
    }
}

/// One minimum provider per job kind (`SW-7417`, `E1`, `E2`).
///
/// Lane items (`MMA-4`..`MMA-7`) implement this trait in their own module and register it in
/// [`MinimumRegistry::default_providers`].
pub trait MinimumProvider: Send + Sync {
    fn job_kind(&self) -> MinimumJobKind;

    /// Compute the minimum for `ctx` from catalog/store data alone.
    /// Returns `None` if this provider does not own `ctx.job_type` / payload.
    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution>;
}

/// Registry dispatching a job to its [`MinimumProvider`] behind one shared call.
pub struct MinimumRegistry {
    providers: Vec<Box<dyn MinimumProvider>>,
}

impl MinimumRegistry {
    pub fn new(providers: Vec<Box<dyn MinimumProvider>>) -> Self {
        Self { providers }
    }

    /// Default provider set for the workspace.
    ///
    /// Registers every job-kind minimum provider: [`ImageMinimumProvider`],
    /// [`VideoMinimumProvider`] (`SW-7420`), [`TrainingMinimumProvider`] (`SW-7422`),
    /// [`LlmVlmMinimumProvider`] (`SW-7421`), [`AudioMinimumProvider`] (`SW-7423`), and
    /// [`OtherModelMinimumProvider`] (`SW-7423`).
    pub fn default_providers() -> Self {
        Self::new(vec![
            Box::new(ImageMinimumProvider),
            Box::new(VideoMinimumProvider),
            Box::new(TrainingMinimumProvider),
            Box::new(LlmVlmMinimumProvider),
            Box::new(AudioMinimumProvider),
            Box::new(OtherModelMinimumProvider),
        ])
    }

    pub fn register(&mut self, provider: Box<dyn MinimumProvider>) {
        self.providers.push(provider);
    }

    pub fn compute(&self, ctx: &MinimumLookupContext<'_>) -> MinimumResolution {
        let Some(job_kind) = MinimumJobKind::for_job_type(ctx.job_type) else {
            return MinimumResolution::None {
                job_kind: None,
                reason: format!("job type {} is not minimum-routed", ctx.job_type.as_str()),
            };
        };
        for provider in &self.providers {
            if provider.job_kind() != job_kind {
                continue;
            }
            if let Some(resolution) = provider.compute_minimum(ctx) {
                return resolution;
            }
        }
        MinimumResolution::None {
            job_kind: Some(job_kind),
            reason: format!(
                "no minimum provider produced a minimum for {}",
                ctx.job_type.as_str()
            ),
        }
    }
}

/// Pure, catalog-only request for computing an image cell's minimum (`SW-7419` / `MMA-3`, `E1`,
/// `E2`, `D5`, `E7`).
///
/// Shared by [`ImageMinimumProvider`] (API submit & worker pre-guard) and every worker image lane
/// (MLX, Candle, bespoke, imported checkpoints, MOSS, InstantID, SenseNova, Iris restoration/depth,
/// DLSS 5, StarVector) so all phases compute the exact same byte minimum with zero file reads.
#[derive(Clone, Debug)]
pub struct ImageCellMinimumRequest<'a> {
    pub model_id: &'a str,
    /// Optional checkpoint family (e.g. `"sdxl"`, `"krea_2"`) for imported checkpoints whose
    /// `model_id` is not a built-in catalog anchor (`E2`).
    pub imported_family: Option<&'a str>,
    /// Optional recorded import-record weight size in bytes (`E2`, zero file reads).
    pub imported_weight_bytes: Option<u64>,
    /// True when the imported checkpoint replaces only the transformer/DiT component rather than a
    /// fused full-model checkpoint (such as SDXL).
    pub imported_transformer_only: bool,
    pub backend: &'a str,
    pub tier: &'a str,
    pub width: u32,
    pub height: u32,
    pub batch: u32,
    pub reference_count: u32,
    pub overlay_bytes: u64,
    pub mode: &'a str,
    pub exact_replay_pinned: bool,
    pub unpriced_overlay: bool,
}

fn optimized_composition_from_regime(
    regime: RequestRegime,
) -> (MemoryStrategy, MemoryStrategyParameters) {
    let strategy = if regime.transformer_window.is_some() {
        MemoryStrategy::BoundedTransformerResidency
    } else if regime.attention_chunk_scores.is_some() {
        MemoryStrategy::BoundedAttention
    } else if regime.decode_tile.is_some() {
        MemoryStrategy::BoundedDecode
    } else if regime.staged {
        MemoryStrategy::StagedResidency
    } else {
        MemoryStrategy::Resident
    };
    let parameters = MemoryStrategyParameters {
        stage_residency: regime.staged.then_some(true),
        decode_tile_edge: regime.decode_tile.map(|t| t.edge),
        decode_overlap: regime.decode_tile.map(|t| t.overlap),
        attention_chunk_size: None,
        transformer_window_size: regime.transformer_window,
        ..MemoryStrategyParameters::default()
    };
    (strategy, parameters)
}

/// Map an imported checkpoint's declared family string to the canonical packaged anchor model id
/// (`E2`: imported checkpoints of a known family use that family's cell at the same tier).
pub fn canonical_anchor_model_for_family(family: &str) -> Option<&'static str> {
    match family.trim().to_ascii_lowercase().as_str() {
        "sdxl" | "sdxl-base" | "sdxl_base" => Some("sdxl"),
        "krea" | "krea_2" | "krea-2" | "krea_2_raw" | "krea-2-raw" => Some("krea_2_raw"),
        "krea_2_turbo" | "krea-2-turbo" => Some("krea_2_turbo"),
        "flux" | "flux1" | "flux-1" | "flux_dev" | "flux-dev" => Some("flux_dev"),
        "flux_schnell" | "flux-schnell" => Some("flux_schnell"),
        "flux2" | "flux-2" | "flux2_dev" | "flux2-dev" => Some("flux2_dev"),
        "flux2_klein" | "flux2-klein" | "flux2_klein_9b" | "flux2-klein-9b" => {
            Some("flux2_klein_9b")
        }
        "z-image" | "z_image" => Some("z_image"),
        "z-image-turbo" | "z_image_turbo" => Some("z_image_turbo"),
        "qwen-image" | "qwen_image" => Some("qwen_image"),
        "sd3.5" | "sd3_5" | "sd3-5" | "sd3_5_large" => Some("sd3_5_large"),
        "sana" | "sana_1600m" | "sana-1600m" => Some("sana_1600m"),
        "ideogram" | "ideogram_4" | "ideogram-4" => Some("ideogram_4"),
        "kolors" => Some("kolors"),
        "minimax_h3" | "minimax-h3" | "minimax_h3_image" => Some("minimax_h3_image"),
        _ => None,
    }
}

fn apply_signed_weight_delta(
    phase_bytes: u64,
    new_weight_bytes: u64,
    old_weight_bytes: u64,
) -> u64 {
    if new_weight_bytes >= old_weight_bytes {
        phase_bytes.saturating_add(new_weight_bytes - old_weight_bytes)
    } else {
        phase_bytes
            .saturating_sub(old_weight_bytes - new_weight_bytes)
            .max(1)
    }
}

/// Adjust per-phase derived peaks for an imported checkpoint's recorded weight bytes before taking
/// the phase maximum (`E2`).
///
/// For transformer-only imports, only the phases that hold the transformer shift, scaled by the
/// active transformer residency window ([`windowed_transformer_bytes`]). In staged regimes,
/// conditioning and decode peaks remain untouched so a smaller transformer can never discount an
/// unchanged decoder or conditioning peak.
fn adjust_phases_by_import_weight_delta(
    phases: AnchorDerivedPhases,
    import_weight_bytes: u64,
    components: ComponentBytes,
    transformer_only: bool,
    regime: RequestRegime,
    facts: ArchitectureFacts,
) -> AnchorDerivedPhases {
    if import_weight_bytes == 0 {
        return phases;
    }
    if transformer_only {
        if components.transformer == 0 {
            return phases;
        }
        let old_tx = windowed_transformer_bytes(
            components.transformer,
            regime.transformer_window,
            facts.transformer_blocks,
        );
        let new_tx = windowed_transformer_bytes(
            import_weight_bytes,
            regime.transformer_window,
            facts.transformer_blocks,
        );
        if regime.staged {
            AnchorDerivedPhases {
                conditioning: phases.conditioning,
                denoise: apply_signed_weight_delta(phases.denoise, new_tx, old_tx),
                decode: phases.decode,
            }
        } else {
            AnchorDerivedPhases {
                conditioning: apply_signed_weight_delta(phases.conditioning, new_tx, old_tx),
                denoise: apply_signed_weight_delta(phases.denoise, new_tx, old_tx),
                decode: apply_signed_weight_delta(phases.decode, new_tx, old_tx),
            }
        }
    } else {
        let family_total = components.total();
        if family_total == 0 {
            return phases;
        }
        if !regime.staged && regime.transformer_window.is_none() {
            return AnchorDerivedPhases {
                conditioning: apply_signed_weight_delta(
                    phases.conditioning,
                    import_weight_bytes,
                    family_total,
                ),
                denoise: apply_signed_weight_delta(
                    phases.denoise,
                    import_weight_bytes,
                    family_total,
                ),
                decode: apply_signed_weight_delta(phases.decode, import_weight_bytes, family_total),
            };
        }
        let scale_share = |part: u64| -> u64 {
            if part == 0 {
                return 0;
            }
            let num = u128::from(part) * u128::from(import_weight_bytes);
            let den = u128::from(family_total);
            u64::try_from(num.div_ceil(den)).unwrap_or(u64::MAX)
        };
        let new_cond = scale_share(components.conditioning);
        let new_tx_full = scale_share(components.transformer);
        let new_dec = scale_share(components.decoder);
        let old_tx = windowed_transformer_bytes(
            components.transformer,
            regime.transformer_window,
            facts.transformer_blocks,
        );
        let new_tx = windowed_transformer_bytes(
            new_tx_full,
            regime.transformer_window,
            facts.transformer_blocks,
        );
        if regime.staged {
            AnchorDerivedPhases {
                conditioning: apply_signed_weight_delta(
                    phases.conditioning,
                    new_cond,
                    components.conditioning,
                ),
                denoise: apply_signed_weight_delta(phases.denoise, new_tx, old_tx),
                decode: apply_signed_weight_delta(phases.decode, new_dec, components.decoder),
            }
        } else {
            let old_all = components
                .conditioning
                .saturating_add(old_tx)
                .saturating_add(components.decoder);
            let new_all = new_cond.saturating_add(new_tx).saturating_add(new_dec);
            AnchorDerivedPhases {
                conditioning: apply_signed_weight_delta(phases.conditioning, new_all, old_all),
                denoise: apply_signed_weight_delta(phases.denoise, new_all, old_all),
                decode: apply_signed_weight_delta(phases.decode, new_all, old_all),
            }
        }
    }
}

/// The measured fully resident peak for this request, used as an upper bound on its derived minimum.
///
/// A minimum is the most optimized composition's peak, so it can never exceed what the same cell
/// measures fully resident. The single-anchor laws can: they assume a full `heads x tokens²` score
/// tensor and a decode working set linear in pixels, which the engines' fused or budget-chunked
/// attention and bounded decode never allocate. Where the model carries a two-size resident pair
/// (`resident_large`), [`ResidentGrowth::price`] replaces that assumption with the measured slope.
///
/// `None` (no bound) without a pair, for a mode or reference count the resident anchor did not
/// measure, and past the larger measured size: the store does not carry the engine's attention
/// score cap, so nothing here proves the line still holds there.
///
/// [`ResidentGrowth::price`]: crate::memory_anchor::ResidentGrowth::price
fn measured_resident_ceiling(
    request: &ImageCellMinimumRequest<'_>,
    anchors: &ModelQuantAnchors<'_>,
    imported_from_family: bool,
    store: &MemoryAnchorStore,
) -> Option<(u64, String)> {
    let resident = anchors.resident?;
    if request.mode != resident.mode || request.reference_count != resident.reference_count {
        return None;
    }
    let mut phases = store
        .resident_growth(&resident.model_id, resident.backend)?
        .price(
            resident,
            request.width,
            request.height,
            request.batch.max(1),
            None,
            false,
        )?;
    if imported_from_family {
        if let Some(import_bytes) = request.imported_weight_bytes {
            phases = adjust_phases_by_import_weight_delta(
                phases,
                import_bytes,
                resident.resolved_component_bytes()?,
                request.imported_transformer_only,
                RequestRegime::default(),
                resident.resolved_architecture_facts().unwrap_or_default(),
            );
        }
    }
    Some((
        phases.peak_bytes().saturating_add(request.overlay_bytes),
        resident.id.clone(),
    ))
}

/// Compute an image cell's minimum directly from the packaged anchor store with zero file reads
/// (`SW-7419` / `MMA-3`, `E1`, `E2`, `D5`, `E7`).
///
/// Supports both built-in catalog models and imported checkpoints of a known family (adjusting the
/// family cell's minimum by `import_weight_bytes - family_component_bytes` with zero file reads).
pub fn compute_image_cell_minimum(
    request: &ImageCellMinimumRequest<'_>,
    store: &MemoryAnchorStore,
) -> MinimumResolution {
    compute_image_cell_minimum_with_manifest(
        request,
        store,
        crate::builtin_manifests::builtin_model_entry(request.model_id),
    )
}

/// The declared Candle activation term, in GiB per megapixel.
pub fn declared_activation_gb_per_megapixel(manifest: &JsonObject) -> Option<f64> {
    manifest
        .get("candle")
        .and_then(|candle| candle.get("imageActivationGbPerMegapixel"))
        .and_then(Value::as_f64)
        .filter(|gb| gb.is_finite() && *gb > 0.0)
}

pub const DECLARED_ACTIVATION_FLOOR_PIXELS: u64 = 1024 * 1024;

/// Additional declared activation bytes above a single image at 1024².
pub fn declared_image_activation_overlay_bytes(
    manifest: &JsonObject,
    width: u32,
    height: u32,
    batch: u32,
) -> Option<u64> {
    let megapixels =
        (f64::from(width) * f64::from(height) / DECLARED_ACTIVATION_FLOOR_PIXELS as f64).max(1.0);
    let units = f64::from(batch.max(1)) * megapixels - 1.0;
    if units <= 0.0 {
        return Some(0);
    }
    declared_activation_gb_per_megapixel(manifest)
        .map(|gb| (units * gb * crate::memory_anchor::BYTES_PER_GIB).round() as u64)
}

/// The measured sequential row, or the conservative Q8 row for an unmeasured NVFP4 tier.
pub fn measured_sequential_peak_gb(manifest: &JsonObject, tier: &str) -> Option<f64> {
    let rows = manifest.get("candle")?.get("sequentialPeakGb")?;
    let measured = |key: &str| {
        let value = rows.get(key)?;
        value
            .as_f64()
            .or_else(|| value.as_str()?.trim().parse().ok())
    };
    measured(tier).or_else(|| (tier == "nvfp4").then(|| measured("q8")).flatten())
}

/// Retain the measured staged working set (or the declared sequential row) plus the
/// request overlay until a fully optimized capture establishes the deeper saving.
pub fn declared_staged_area_floor_bytes(
    store: Option<&MemoryAnchorStore>,
    model_id: &str,
    manifest: &JsonObject,
    tier: &str,
    overlay_bytes: u64,
) -> Option<u64> {
    declared_activation_gb_per_megapixel(manifest)?;
    let anchors = store.map(|store| {
        store.anchors_for_model_quant(&ModelQuantKey::image(model_id, AnchorBackend::Candle, tier))
    });
    if anchors
        .as_ref()
        .is_some_and(|pair| pair.optimized.is_some())
    {
        return None;
    }
    let measured = anchors
        .and_then(|pair| pair.interim_source)
        .filter(|row| row.measured_regime.staged)
        .map(|row| row.measured_peak_bytes());
    measured
        .or_else(|| {
            measured_sequential_peak_gb(manifest, tier)
                .map(crate::host_capacity::gib_to_bytes_rounded)
        })
        .map(|bytes| bytes.saturating_add(overlay_bytes))
}

/// Use the request's manifest and already priced overlays at both submission and worker admission.
pub fn compute_image_cell_minimum_with_manifest(
    request: &ImageCellMinimumRequest<'_>,
    store: &MemoryAnchorStore,
    manifest: Option<&JsonObject>,
) -> MinimumResolution {
    let mut result = compute_image_cell_minimum_inner(request, store, true);
    if crate::registry::calibration_parent(request.model_id).is_some() {
        if let (MinimumResolution::Resolved(derived), MinimumResolution::Resolved(historical)) = (
            &mut result,
            compute_image_cell_minimum_inner(request, store, false),
        ) {
            if derived.source_anchor_id != historical.source_anchor_id {
                // Retained mode/adapter measurements bound the positive residual of
                // the base-derived law at the request's geometry. Preserve that
                // evidence when the base does not model its complete workspace yet.
                derived.minimum_bytes = derived.minimum_bytes.max(historical.minimum_bytes);
                if let Some(backend) = normalize_backend(request.backend) {
                    let backend = if backend == "mlx" {
                        AnchorBackend::Mlx
                    } else {
                        AnchorBackend::Candle
                    };
                    if let Some(resident) = store.resident_anchor_for(&ModelQuantKey::image(
                        request.model_id,
                        backend,
                        request.tier,
                    )) {
                        if resident.geometry.width == request.width
                            && resident.geometry.height == request.height
                            && resident.mode == request.mode
                            && resident.reference_count == request.reference_count
                            && request.batch == 1
                            && request.overlay_bytes == 0
                        {
                            derived.minimum_bytes =
                                derived.minimum_bytes.min(resident.measured_peak_bytes());
                        }
                    }
                }
                derived.basis = EvidenceBasis::AnchorDerived;
            }
        }
    }
    if normalize_backend(request.backend) == Some("candle") {
        if let (Some(manifest), MinimumResolution::Resolved(minimum)) = (manifest, &mut result) {
            if let Some(floor) = declared_staged_area_floor_bytes(
                Some(store),
                request.model_id,
                manifest,
                request.tier,
                request.overlay_bytes,
            ) {
                if floor > minimum.minimum_bytes {
                    minimum.minimum_bytes = floor;
                    minimum.basis = EvidenceBasis::Floor;
                    minimum.source_anchor_id = None;
                }
                minimum.reserve_rule = MinimumReserveRule::AtLeastBytes(
                    crate::host_capacity::candle_vram_reserve_bytes(),
                );
            }
        }
    }
    result
}

fn compute_image_cell_minimum_inner(
    request: &ImageCellMinimumRequest<'_>,
    store: &MemoryAnchorStore,
    use_calibration_parent: bool,
) -> MinimumResolution {
    let Some(backend_key) = normalize_backend(request.backend) else {
        return MinimumResolution::None {
            job_kind: Some(MinimumJobKind::Image),
            reason: format!("unsupported backend {}", request.backend),
        };
    };
    let anchor_backend = match backend_key {
        "mlx" => AnchorBackend::Mlx,
        "candle" => AnchorBackend::Candle,
        _ => {
            return MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: format!("unsupported backend {}", request.backend),
            };
        }
    };
    let domain = match anchor_backend {
        AnchorBackend::Mlx => BudgetDomain::UnifiedMemory,
        AnchorBackend::Candle => BudgetDomain::DeviceVram,
    };

    let direct_key = ModelQuantKey::image(request.model_id, anchor_backend, request.tier);
    let calibration_estimates = use_calibration_parent
        .then(|| store.calibration_estimates(&direct_key))
        .flatten();
    let from_calibration_parent = calibration_estimates.is_some();
    let direct_anchors = calibration_estimates.as_ref().map_or_else(
        || store.anchors_for_model_quant(&direct_key),
        |estimates| estimates.anchors(),
    );
    let has_direct = direct_anchors.optimized.is_some()
        || direct_anchors.resident.is_some()
        || direct_anchors.interim_source.is_some();

    let (anchors, imported_from_family) = if has_direct {
        (direct_anchors, false)
    } else if let Some(family) = request
        .imported_family
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let canonical = canonical_anchor_model_for_family(family).or_else(|| {
            store
                .anchors
                .iter()
                .chain(store.regime_anchors.iter())
                .find(|a| {
                    a.backend == anchor_backend
                        && a.tier == request.tier
                        && a.model_family.eq_ignore_ascii_case(family)
                })
                .map(|a| a.model_id.as_str())
        });
        let Some(family_model_id) = canonical else {
            return MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: format!(
                    "no optimized or derivable anchor for {} (imported family {family}, {backend_key}/{})",
                    request.model_id, request.tier
                ),
            };
        };
        let family_key = ModelQuantKey::image(family_model_id, anchor_backend, request.tier);
        (store.anchors_for_model_quant(&family_key), true)
    } else {
        (direct_anchors, false)
    };

    let batch = request.batch.max(1);
    let mut scale_req = OptimizedImageScaleRequest::new(request.width, request.height);
    scale_req.batch = batch;
    scale_req.reference_count = request.reference_count;
    scale_req.overlay_bytes = request.overlay_bytes;
    scale_req.mode = Some(request.mode.to_owned());

    let resident_ceiling = if from_calibration_parent {
        None // The parent's resident growth cannot cap a derived checkpoint's mode costs.
    } else {
        measured_resident_ceiling(request, &anchors, imported_from_family, store)
    };
    // A measured minimum stands as measured; only a derived one is bounded.
    let bounded_minimum =
        |derived: u64, anchor_id: &str, basis: EvidenceBasis| match &resident_ceiling {
            Some((ceiling, resident_id))
                if basis == EvidenceBasis::AnchorDerived && *ceiling < derived =>
            {
                (*ceiling, resident_id.clone())
            }
            _ => (derived, anchor_id.to_owned()),
        };

    // 1. Measured optimized anchor (preferred; E1 + E2).
    if let Some(opt) = anchors.optimized {
        let facts = opt.resolved_architecture_facts().unwrap_or_default();
        let Some(derived) = opt.scale_optimized_image_peak(&scale_req, facts) else {
            return MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: format!("optimized anchor {} could not scale request", opt.id),
            };
        };
        let regime = opt.optimized_request_regime();
        let (optimized_strategy, optimized_parameters) = optimized_composition_from_regime(regime);
        let mut phases = derived;
        let mut basis = {
            let req_canvas = inference_canvas(&opt.provider, request.width, request.height);
            let anc_canvas =
                inference_canvas(&opt.provider, opt.geometry.width, opt.geometry.height);
            let exact_anchor_match = !imported_from_family
                && !from_calibration_parent
                && req_canvas == anc_canvas
                && batch == 1
                && request.reference_count == opt.reference_count
                && request.overlay_bytes == 0
                && request.mode == opt.mode;
            if exact_anchor_match {
                EvidenceBasis::Measured
            } else {
                EvidenceBasis::AnchorDerived
            }
        };
        if imported_from_family {
            basis = EvidenceBasis::AnchorDerived;
            if let (Some(import_bytes), Some(components)) = (
                request.imported_weight_bytes,
                opt.resolved_component_bytes(),
            ) {
                phases = adjust_phases_by_import_weight_delta(
                    phases,
                    import_bytes,
                    components,
                    request.imported_transformer_only,
                    regime,
                    facts,
                );
            }
        }
        let (minimum_bytes, source_anchor_id) =
            bounded_minimum(phases.peak_bytes(), &opt.id, basis);
        return MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::Image,
            model_id: request.model_id.to_owned(),
            tier: request.tier.to_owned(),
            backend: backend_key.to_owned(),
            domain,
            minimum_bytes,
            basis,
            source_anchor_id: Some(source_anchor_id),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: request.exact_replay_pinned,
            unpriced_overlay: request.unpriced_overlay,
            optimized_strategy,
            optimized_parameters,
        });
    }

    // 2. D5 interim minimum: derive optimized composition from any derivable resident or interim
    //    anchor using its recorded component bytes and architecture facts (zero file reads). When
    //    both a resident and a partly optimized (e.g. staged-only) interim anchor exist, prefer
    //    the tighter derived peak so a staged capture's measured phase separation is not masked by
    //    resident progressive-materialization residue.
    let mut best_d5: Option<(
        &crate::memory_anchor::MemoryAnchor,
        crate::memory_anchor::AnchorDerivedPhases,
        crate::memory_anchor::ComponentBytes,
        crate::memory_anchor::ArchitectureFacts,
    )> = None;
    for candidate in [anchors.interim_source, anchors.resident]
        .into_iter()
        .flatten()
    {
        if let (Some(components), Some(facts)) = (
            candidate.resolved_component_bytes(),
            candidate.resolved_architecture_facts(),
        ) {
            if let Some(derived) =
                candidate.derive_d5_interim_image_minimum(&scale_req, components, facts)
            {
                let replace = match &best_d5 {
                    None => true,
                    Some((_, current, _, _)) => derived.peak_bytes() < current.peak_bytes(),
                };
                if replace {
                    best_d5 = Some((candidate, derived, components, facts));
                }
            }
        }
    }
    if let Some((base, derived, components, facts)) = best_d5 {
        let regime = base.optimized_request_regime();
        let (optimized_strategy, optimized_parameters) = optimized_composition_from_regime(regime);
        let mut phases = derived;
        if imported_from_family {
            if let Some(import_bytes) = request.imported_weight_bytes {
                phases = adjust_phases_by_import_weight_delta(
                    phases,
                    import_bytes,
                    components,
                    request.imported_transformer_only,
                    regime,
                    facts,
                );
            }
        }
        let (minimum_bytes, source_anchor_id) =
            bounded_minimum(phases.peak_bytes(), &base.id, EvidenceBasis::AnchorDerived);
        return MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::Image,
            model_id: request.model_id.to_owned(),
            tier: request.tier.to_owned(),
            backend: backend_key.to_owned(),
            domain,
            minimum_bytes,
            basis: EvidenceBasis::AnchorDerived,
            source_anchor_id: Some(source_anchor_id),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: request.exact_replay_pinned,
            unpriced_overlay: request.unpriced_overlay,
            optimized_strategy,
            optimized_parameters,
        });
    }

    MinimumResolution::None {
        job_kind: Some(MinimumJobKind::Image),
        reason: format!(
            "no optimized or derivable anchor for {} ({backend_key}/{})",
            request.model_id, request.tier
        ),
    }
}

/// Image-lane [`MinimumProvider`] (`SW-7417`, `SW-7419`, `E1`, `E2`, `D5`, `E7`).
///
/// Uses the two-anchor lookup (`ModelQuantKey`) against the packaged anchor store with zero
/// model-file reads and zero currency checks. Scales a measured optimized anchor to the request
/// geometry (`width`, `height`, `batch`, references, overlays); when only a resident/staged anchor
/// is present with recorded `component_bytes` and `architecture_facts`, derives the D5 interim
/// minimum. Imported checkpoints of a known family resolve to that family's cell adjusted by their
/// import-record weight bytes with zero file reads (`E2`).
pub struct ImageMinimumProvider;

impl MinimumProvider for ImageMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::Image
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        if !matches!(
            ctx.job_type,
            JobType::ImageGenerate
                | JobType::ImageEdit
                | JobType::ImageDetail
                | JobType::ImageUpscale
                | JobType::ImageDepth
                | JobType::ImageDlss5
                | JobType::VectorGenerate
        ) {
            return None;
        }
        let Some(model_id) = extract_image_model_id_for_job_type(ctx.job_type, ctx.payload) else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: "image payload names no catalog model id".to_owned(),
            });
        };
        let imported_family = extract_imported_checkpoint_family(ctx.payload);
        let imported_weight_bytes = extract_imported_checkpoint_weight_bytes(ctx.payload);
        let imported_transformer_only = is_imported_checkpoint_transformer_only(ctx.payload);
        let Some(tier) =
            extract_image_tier_for_job_type(ctx.job_type, ctx.payload, imported_family.is_some())
                .or_else(|| match model_id.as_str() {
                    "moss_image_base" | "moss_image_sft" => Some("default".to_owned()),
                    "anima_base" | "anima_aesthetic" | "anima_turbo" => Some(
                        if normalize_backend(ctx.backend) == Some("mlx") {
                            let floor = ctx
                                .payload
                                .get("modelManifestEntry")
                                .and_then(|entry| entry.get("mlx"))
                                .and_then(|mlx| mlx.get("minQualityTier"))
                                .and_then(Value::as_str)
                                .map(str::trim);
                            crate::image_request::default_mlx_image_tier(floor)
                        } else {
                            "default"
                        }
                        .to_owned(),
                    ),
                    _ => None,
                })
        else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: format!("image request for {model_id} names no tier"),
            });
        };
        let Some(store) = ctx.store else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: "no anchor store available".to_owned(),
            });
        };

        let (width, height) = extract_image_dimensions(ctx.payload, &model_id);
        let count = ctx
            .payload
            .get("count")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(1)
            .max(1);
        let prompt_count = ctx
            .payload
            .get(crate::image_sampling_controls::PROMPTS_KEY)
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let manifest_entry = ctx
            .payload
            .get("modelManifestEntry")
            .and_then(Value::as_object)
            .or_else(|| crate::builtin_manifests::builtin_model_entry(&model_id));
        let batch = crate::image_sampling_controls::effective_execution_batch(
            prompt_count,
            count,
            manifest_entry,
        );
        let reference_count = extract_image_reference_count(&model_id, ctx.payload);
        let (mut overlay_bytes, unpriced_overlay) = extract_image_overlay_bytes(ctx.payload);
        if normalize_backend(ctx.backend) == Some("candle") {
            if let Some(activation) = manifest_entry.and_then(|entry| {
                declared_image_activation_overlay_bytes(entry, width, height, batch)
            }) {
                overlay_bytes = overlay_bytes.saturating_add(activation);
            }
        }
        let exact_replay_pinned = has_exact_replay_memory_pin(ctx.payload);
        let mode: &str = match ctx
            .payload
            .get("mode")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some("edit") => "edit_image",
            Some(explicit)
                if explicit != "text_to_image"
                    || (!matches!(ctx.job_type, JobType::ImageEdit) && reference_count == 0) =>
            {
                explicit
            }
            _ if matches!(ctx.job_type, JobType::ImageEdit) || reference_count > 0 => "edit_image",
            _ => "text_to_image",
        };

        let resolution = compute_image_cell_minimum_with_manifest(
            &ImageCellMinimumRequest {
                model_id: &model_id,
                imported_family: imported_family.as_deref(),
                imported_weight_bytes,
                imported_transformer_only,
                backend: ctx.backend,
                tier: &tier,
                width,
                height,
                batch,
                reference_count,
                overlay_bytes,
                mode,
                exact_replay_pinned,
                unpriced_overlay,
            },
            store,
            manifest_entry,
        );
        if matches!(resolution, MinimumResolution::None { .. })
            && model_id == crate::kandinsky_imagesr::KANDINSKY_IMAGESR_MODEL_ID
        {
            if let Some(backend_key) = normalize_backend(ctx.backend) {
                let floor_gb = manifest_entry
                    .and_then(|entry| entry.get(backend_key))
                    .and_then(|lane| lane.get("minMemoryGb"))
                    .and_then(Value::as_f64)
                    .filter(|gb| gb.is_finite() && *gb > 0.0);
                if let Some(floor_gb) = floor_gb {
                    let domain = if backend_key == "mlx" {
                        BudgetDomain::UnifiedMemory
                    } else {
                        BudgetDomain::DeviceVram
                    };
                    return Some(MinimumResolution::Resolved(ComputedMinimum {
                        job_kind: MinimumJobKind::Image,
                        model_id,
                        tier,
                        backend: backend_key.to_owned(),
                        domain,
                        minimum_bytes: gib_to_bytes(floor_gb),
                        basis: EvidenceBasis::Floor,
                        source_anchor_id: None,
                        reserve_rule: MinimumReserveRule::IncludedInMinimum,
                        exact_replay_pinned,
                        unpriced_overlay,
                        optimized_strategy: MemoryStrategy::Resident,
                        optimized_parameters: MemoryStrategyParameters::default(),
                    }));
                }
            }
        }
        Some(resolution)
    }
}

/// Pure, catalog-only query for resolving a video cell's minimum from a [`MemoryAnchorStore`]
/// (`SW-7420` / `MMA-4`, `E1`, `E2`, `D5`, `E7`).
///
/// Shared by [`VideoMinimumProvider`] (API submit + worker pre-guard) and the worker's post-load /
/// pre-load video admission paths so every admission phase prices the exact same byte minimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoMinimumQuery<'a> {
    pub model_id: &'a str,
    pub backend: AnchorBackend,
    pub tier: &'a str,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub mode: &'a str,
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    pub decoder: Option<Ltx25Decoder>,
    pub overlay_bytes: u64,
}

/// Resolved video minimum from the anchor store (`SW-7420` / `MMA-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedVideoAnchorMinimum {
    pub minimum_bytes: u64,
    pub basis: EvidenceBasis,
    pub source_anchor_id: String,
    /// Total component bytes recorded on the source anchor row, when present (used for imported
    /// ComfyUI Wan family-cell weight delta adjustment under `E2`).
    pub source_component_total_bytes: Option<u64>,
}

/// Resolve one video request's minimum memory bytes from `store` without touching model files or
/// loader-closure currency (`SW-7420` / `MMA-4`, `E1`, `E2`, `D5`, `E7`).
///
/// 1. Measured optimized anchor (`anchors.optimized`): scaled via
///    [`crate::memory_anchor::MemoryAnchor::scale_optimized_video_peak`] (bounded terms fixed,
///    geometry terms scaled by `area * latent_frames`). Returns [`EvidenceBasis::Measured`] at
///    exact anchor geometry/mode/zero-overlay, else [`EvidenceBasis::AnchorDerived`].
/// 2. D5 interim video minimum (`anchors.resident.or(anchors.interim_source)`): derived via
///    [`crate::memory_anchor::MemoryAnchor::derive_d5_interim_video_minimum`] when the anchor is
///    derivable (`underived_reason.is_none()`). Returns [`EvidenceBasis::AnchorDerived`].
pub fn resolve_video_minimum_from_store(
    store: &MemoryAnchorStore,
    query: &VideoMinimumQuery<'_>,
) -> Option<ResolvedVideoAnchorMinimum> {
    if query.width == 0 || query.height == 0 || query.frames == 0 {
        return None;
    }
    if query.model_id == "scail2_14b"
        && query.backend == AnchorBackend::Candle
        && !scail2_candle_low_memory_request(query)
    {
        return None;
    }
    let (transformer_variant, decoder) = if query.model_id == "ltx_2_5" {
        (query.transformer_variant, query.decoder)
    } else {
        (None, None)
    };
    let canonical_mode = canonical_video_anchor_mode(query.model_id, query.mode);
    let key = ModelQuantKey::video(
        query.model_id,
        query.backend,
        query.tier,
        transformer_variant,
        decoder,
    );
    let calibration_estimates = store.calibration_estimates(&key);
    let anchors = calibration_estimates.as_ref().map_or_else(
        || store.anchors_for_model_quant(&key),
        |estimates| estimates.anchors(),
    );

    if let Some(opt) = anchors.optimized {
        let facts = opt.resolved_architecture_facts().unwrap_or_default();
        let mut scale_req =
            OptimizedVideoScaleRequest::new(query.width, query.height, query.frames);
        scale_req.overlay_bytes = query.overlay_bytes;
        scale_req.mode = Some(canonical_mode.to_owned());
        let derived = opt.scale_optimized_video_peak(&scale_req, facts)?;
        let exact_anchor_match = calibration_estimates.is_none()
            && query.width == opt.geometry.width
            && query.height == opt.geometry.height
            && query.frames == opt.geometry.frames
            && query.overlay_bytes == 0
            && canonical_mode == opt.mode;
        let basis = if exact_anchor_match {
            EvidenceBasis::Measured
        } else {
            EvidenceBasis::AnchorDerived
        };
        let source_component_total_bytes = opt.resolved_component_bytes().map(|c| {
            c.conditioning
                .saturating_add(c.transformer)
                .saturating_add(c.decoder)
        });
        return Some(ResolvedVideoAnchorMinimum {
            minimum_bytes: derived.peak_bytes(),
            basis,
            source_anchor_id: opt.id.clone(),
            source_component_total_bytes,
        });
    }

    let mut best_d5: Option<(
        &crate::memory_anchor::MemoryAnchor,
        crate::memory_anchor::AnchorDerivedPhases,
    )> = None;
    for candidate in [anchors.interim_source, anchors.resident]
        .into_iter()
        .flatten()
    {
        if candidate.underived_reason.is_none() {
            if let Some(derived) = candidate.derive_d5_interim_video_minimum(
                query.width,
                query.height,
                query.frames,
                Some(canonical_mode),
                query.overlay_bytes,
            ) {
                let replace = match &best_d5 {
                    None => true,
                    Some((_, current)) => derived.peak_bytes() < current.peak_bytes(),
                };
                if replace {
                    best_d5 = Some((candidate, derived));
                }
            }
        }
    }
    if let Some((base, derived)) = best_d5 {
        let source_component_total_bytes = base.resolved_component_bytes().map(|c| {
            c.conditioning
                .saturating_add(c.transformer)
                .saturating_add(c.decoder)
        });
        return Some(ResolvedVideoAnchorMinimum {
            minimum_bytes: derived.peak_bytes(),
            basis: EvidenceBasis::AnchorDerived,
            source_anchor_id: base.id.clone(),
            source_component_total_bytes,
        });
    }

    // 3. Exact-point replay for non-derivable (`underived_reason.is_some()`) interim or resident
    //    video anchors when no fully optimized anchor exists: return the tighter measured peak at
    //    the exact measured `(width, height, frames, mode, overlay=0)` coordinate as
    //    `AnchorDerived`, but never extrapolate an underived row to larger/different geometry.
    let mut best_exact: Option<(&crate::memory_anchor::MemoryAnchor, u64)> = None;
    for candidate in [anchors.interim_source, anchors.resident]
        .into_iter()
        .flatten()
    {
        let exact_anchor_match = query.width == candidate.geometry.width
            && query.height == candidate.geometry.height
            && query.frames == candidate.geometry.frames
            && query.overlay_bytes == 0
            && canonical_mode == candidate.mode;
        if !exact_anchor_match {
            continue;
        }
        let peak = candidate.measured_peak_bytes();
        let replace = match best_exact {
            None => true,
            Some((_, current_peak)) => peak < current_peak,
        };
        if replace {
            best_exact = Some((candidate, peak));
        }
    }
    if let Some((base, minimum_bytes)) = best_exact {
        let source_component_total_bytes = base.resolved_component_bytes().map(|c| {
            c.conditioning
                .saturating_add(c.transformer)
                .saturating_add(c.decoder)
        });
        return Some(ResolvedVideoAnchorMinimum {
            minimum_bytes,
            basis: EvidenceBasis::AnchorDerived,
            source_anchor_id: base.id.clone(),
            source_component_total_bytes,
        });
    }

    None
}

/// Whether the Candle engine can render this SCAIL-2 request in its low-memory composition. A
/// minimum published for any other request admits a job that then loads everything.
///
/// Only bf16 has a capture of that composition. Transformer block streaming refuses adapters, and
/// the engine takes a memory context only for these canvases and clip lengths.
fn scail2_candle_low_memory_request(query: &VideoMinimumQuery<'_>) -> bool {
    query.tier == "bf16"
        && query.overlay_bytes == 0
        && matches!(
            (query.width, query.height),
            (832, 480) | (480, 832) | (1280, 704) | (704, 1280)
        )
        && matches!(query.frames, 45 | 61 | 77)
}

/// Peak bytes of the fully resident composition for one video request, or `None` when the route is
/// not priced this way or either of its two anchors is missing. See
/// [`crate::memory_anchor::MemoryAnchor::scale_resident_video_peak`].
pub fn resolve_resident_video_peak_from_store(
    store: &MemoryAnchorStore,
    query: &VideoMinimumQuery<'_>,
) -> Option<u64> {
    let anchors = store.anchors_for_model_quant(&ModelQuantKey::video(
        query.model_id,
        query.backend,
        query.tier,
        None,
        None,
    ));
    let (resident, _) = anchors.resident.zip(anchors.optimized)?;
    resident
        .scale_resident_video_peak(query.width, query.height, query.frames)?
        .checked_add(resident.mode_component_bytes_for(query.mode))?
        .checked_add(query.overlay_bytes)
}

/// Resolve a video cell's minimum from `store`, falling back to the `wan_2_2_t2v_14b` family cell
/// adjusted by the import record's weight delta for ComfyUI / external Wan checkpoints (`E2`).
///
/// Shared by pre-guard (`VideoMinimumProvider`) and post-load (`video_admission`) so both phases
/// resolve identical minimums for built-in and external Wan checkpoints.
pub fn resolve_video_minimum_from_store_with_manifest(
    store: &MemoryAnchorStore,
    query: &VideoMinimumQuery<'_>,
    manifest_entry: Option<&JsonObject>,
) -> Option<ResolvedVideoAnchorMinimum> {
    if let Some(resolved) = resolve_video_minimum_from_store(store, query) {
        return Some(resolved);
    }
    if is_external_wan_video_checkpoint_entry(query.model_id, manifest_entry) {
        let family_query = VideoMinimumQuery {
            model_id: "wan_2_2_t2v_14b",
            backend: query.backend,
            tier: query.tier,
            width: query.width,
            height: query.height,
            frames: query.frames,
            mode: query.mode,
            transformer_variant: None,
            decoder: None,
            overlay_bytes: query.overlay_bytes,
        };
        if let Some(resolved) = resolve_video_minimum_from_store(store, &family_query) {
            let adjusted = adjust_external_video_minimum_bytes_for_entry(
                resolved.minimum_bytes,
                resolved.source_component_total_bytes,
                manifest_entry,
            );
            return Some(ResolvedVideoAnchorMinimum {
                minimum_bytes: adjusted,
                basis: EvidenceBasis::AnchorDerived,
                source_anchor_id: resolved.source_anchor_id,
                source_component_total_bytes: resolved.source_component_total_bytes,
            });
        }
    }
    None
}

/// Video-lane [`MinimumProvider`] (`SW-7420` / `MMA-4`, `E1`, `E2`, `D5`, `E7`, `E10`).
///
/// Covers every video route (`VideoGenerate`, `VideoExtend`, `VideoBridge`, `VideoUpscale`) —
/// Wan, LTX-2.3, LTX-2.5, MiniMax-H3, SCAIL-2, VACE-Fun, Mochi, ComfyUI Wan (external Wan checkpoints via the `wan_2_2_t2v_14b` family cell), and SeedVR2 video
/// upscale — from catalog and anchor-store data alone with zero model-file reads.
pub struct VideoMinimumProvider;

impl MinimumProvider for VideoMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::Video
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        if !matches!(
            ctx.job_type,
            JobType::VideoGenerate
                | JobType::VideoExtend
                | JobType::VideoBridge
                | JobType::VideoUpscale
        ) {
            return None;
        }
        let backend_key = normalize_backend(ctx.backend)?;
        let anchor_backend = match backend_key {
            "mlx" => AnchorBackend::Mlx,
            "candle" => AnchorBackend::Candle,
            _ => {
                return Some(MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::Video),
                    reason: format!("unsupported backend {}", ctx.backend),
                });
            }
        };
        let domain = match anchor_backend {
            AnchorBackend::Mlx => BudgetDomain::UnifiedMemory,
            AnchorBackend::Candle => BudgetDomain::DeviceVram,
        };
        let Some(model_id) = extract_video_model_id(ctx.job_type, ctx.payload) else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Video),
                reason: "video payload names no catalog model id".to_owned(),
            });
        };
        let tier = extract_video_tier(ctx.payload, &model_id, anchor_backend);
        let mode = extract_video_mode(ctx.job_type, ctx.payload, &model_id);
        let windows = match sceneworks_options::video_windows::video_windows_options(
            ctx.payload,
            &model_id,
            &mode,
        ) {
            Ok(windows) => windows,
            Err(reason) => {
                return Some(MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::Video),
                    reason,
                })
            }
        };
        let carry_authored = sceneworks_options::h3_continuity::h3_continuity_authored(ctx.payload);
        let ltx_authored = sceneworks_options::ltx_continuity::ltx_continuity_authored(ctx.payload);
        let (width, height, frames) = if carry_authored || ltx_authored || windows.is_some() {
            // Match the canvas and the full native window before the overlap is removed.
            let request = crate::video_request::VideoRequest::from_payload(ctx.payload);
            (
                request.width,
                request.height,
                windows.as_ref().map_or_else(
                    || request.frame_count(),
                    |windows| windows.largest_window_frames(),
                ),
            )
        } else {
            let (width, height) = extract_video_dimensions(ctx.job_type, ctx.payload, &model_id);
            let frames = extract_video_frames(ctx.job_type, ctx.payload, &model_id);
            (width, height, frames)
        };
        let (transformer_variant, decoder) = extract_ltx25_axes(ctx.payload, &model_id);
        let (overlay_bytes, unpriced_overlay) = extract_image_overlay_bytes(ctx.payload);
        let exact_replay_pinned = has_exact_replay_memory_pin(ctx.payload);
        let budget = |host: u64, device: u64| {
            if domain == BudgetDomain::UnifiedMemory {
                host.saturating_add(device)
            } else {
                device
            }
        };
        let continuity_budget = (|| {
            use sceneworks_options::video_windows::VideoWindowFamily;
            if let Some(windows) = &windows {
                return match windows.family {
                    VideoWindowFamily::H3 => super::video_windows::estimate_h3_video_windows(
                        &model_id,
                        width,
                        height,
                        windows,
                        ctx.payload,
                    )
                    .map(|allowance| budget(allowance.host_bytes, allowance.device_bytes)),
                    VideoWindowFamily::Ltx23 => super::video_windows::estimate_ltx_video_windows(
                        width,
                        height,
                        windows,
                        ctx.payload,
                    )
                    .map(|allowance| budget(allowance.host_bytes, allowance.device_bytes)),
                };
            }
            if ltx_authored {
                use sceneworks_options::ltx_continuity::ltx_continuity_options;
                let options = ltx_continuity_options(ctx.payload, &model_id, &mode, Some(frames))?
                    .ok_or_else(|| "missing LTX-2.3 continuity options".to_owned())?;
                return super::ltx_continuity::estimate_ltx_continuity(
                    gen_core::ltx_continuity::LtxCarryGeometry {
                        width,
                        height,
                        frames: frames as usize,
                        fps: options.fps,
                    },
                    &options,
                    ctx.payload,
                )
                .map(|allowance| budget(allowance.host_bytes, allowance.device_bytes));
            }
            if carry_authored {
                use sceneworks_options::h3_continuity::h3_continuity_options;
                let options = h3_continuity_options(ctx.payload, &model_id, &mode, Some(frames))?
                    .ok_or_else(|| "missing MiniMax-H3 continuity options".to_owned())?;
                return super::h3_continuity::estimate_carry_with_geometry(
                    width,
                    height,
                    frames,
                    &options,
                    ctx.payload,
                )
                .map(|allowance| budget(allowance.host_bytes, allowance.device_bytes));
            }
            Ok(0)
        })();
        let continuity_budget = match continuity_budget {
            Ok(bytes) => bytes,
            Err(reason) => {
                return Some(MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::Video),
                    reason,
                })
            }
        };

        if let Some(store) = ctx.store {
            let manifest_entry = ctx
                .payload
                .get("modelManifestEntry")
                .and_then(Value::as_object);
            let query = VideoMinimumQuery {
                model_id: &model_id,
                backend: anchor_backend,
                tier: &tier,
                width,
                height,
                frames,
                mode: &mode,
                transformer_variant,
                decoder,
                overlay_bytes,
            };
            if let Some(resolved) =
                resolve_video_minimum_from_store_with_manifest(store, &query, manifest_entry)
            {
                return Some(MinimumResolution::Resolved(ComputedMinimum {
                    job_kind: MinimumJobKind::Video,
                    model_id,
                    tier,
                    backend: backend_key.to_owned(),
                    domain,
                    minimum_bytes: resolved.minimum_bytes.saturating_add(continuity_budget),
                    basis: if continuity_budget == 0 {
                        resolved.basis
                    } else {
                        EvidenceBasis::AnchorDerived
                    },
                    source_anchor_id: Some(resolved.source_anchor_id),
                    reserve_rule: MinimumReserveRule::BackendDefault,
                    exact_replay_pinned,
                    unpriced_overlay,

                    optimized_strategy: MemoryStrategy::Resident,
                    optimized_parameters: MemoryStrategyParameters::default(),
                }));
            }
        }

        Some(MinimumResolution::None {
            job_kind: Some(MinimumJobKind::Video),
            reason: format!(
                "no optimized or derivable video anchor for {model_id} ({backend_key}/{tier})"
            ),
        })
    }
}

fn canonical_video_anchor_mode<'a>(model_id: &str, mode: &'a str) -> &'a str {
    let trimmed = mode.trim();
    if model_id == "scail2_14b" {
        return match trimmed {
            "animate_character" => "animation",
            "replace_person" => "replacement",
            _ => trimmed,
        };
    }
    trimmed
}

fn extract_video_model_id(job_type: &JobType, payload: &JsonObject) -> Option<String> {
    let extracted = extract_image_model_id(payload);
    if matches!(job_type, JobType::VideoUpscale) {
        return match extracted {
            None => Some("seedvr2_upscaler".to_owned()),
            Some(ref id)
                if id.eq_ignore_ascii_case("seedvr2")
                    || id.eq_ignore_ascii_case("seedvr2_3b")
                    || id.eq_ignore_ascii_case("seedvr2_upscaler") =>
            {
                Some("seedvr2_upscaler".to_owned())
            }
            Some(other) => Some(other),
        };
    }
    extracted
}

fn valid_nonempty_str(field: &RouteField<String>) -> Option<&str> {
    match field {
        RouteField::Valid(value) => {
            let trimmed = value.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        }
        _ => None,
    }
}

fn extract_video_tier(payload: &JsonObject, model_id: &str, backend: AnchorBackend) -> String {
    let facts = RouteOptionFacts::from_payload_syntax(payload);
    let named_tier = valid_nonempty_str(&facts.quant_tier)
        .or_else(|| valid_nonempty_str(&facts.quant))
        .or_else(|| valid_nonempty_str(&facts.quantization))
        .or_else(|| valid_nonempty_str(&facts.precision));
    let bits = match facts.mlx_quantize {
        RouteField::Valid(bits) => Some(bits),
        _ => None,
    };

    if let Some(tier) = requested_runtime_variant_typed(facts.variant.as_deref(), named_tier, bits)
    {
        return tier;
    }
    if let Some(downloads) = payload
        .get("modelManifestEntry")
        .and_then(|entry| entry.get("downloads"))
        .and_then(Value::as_array)
    {
        if let Some(variant) = downloads
            .iter()
            .find(|row| row.get("default").and_then(Value::as_bool) == Some(true))
            .or_else(|| {
                downloads
                    .iter()
                    .find(|row| row.get("coRequisite").and_then(Value::as_bool) != Some(true))
            })
            .and_then(|row| row.get("variant"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return variant.to_ascii_lowercase();
        }
    }
    match model_id {
        "seedvr2_upscaler" | "seedvr2_3b" | "seedvr2" => "fp16".to_owned(),
        "wan_2_2_vace_fun_14b" if backend == AnchorBackend::Candle => "bf16".to_owned(),
        "wan_vace" => "bf16".to_owned(),
        _ => "q4".to_owned(),
    }
}

fn extract_video_dimensions(
    job_type: &JobType,
    payload: &JsonObject,
    model_id: &str,
) -> (u32, u32) {
    if matches!(job_type, JobType::VideoUpscale) {
        let target_w = payload
            .get("targetWidth")
            .or_else(|| payload.get("width"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0);
        let target_h = payload
            .get("targetHeight")
            .or_else(|| payload.get("height"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0);
        if let (Some(w), Some(h)) = (target_w, target_h) {
            return (w, h);
        }
        if let Some(target_res) = payload
            .get("targetResolution")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            let long_edge = target_res.saturating_mul(16).div_ceil(9);
            return (long_edge, target_res);
        }
        let scale = payload
            .get("factor")
            .or_else(|| payload.get("scale"))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(2.0);
        let src_w = payload
            .get("sourceWidth")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0);
        let src_h = payload
            .get("sourceHeight")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0);
        if let (Some(sw), Some(sh)) = (src_w, src_h) {
            return (
                ((f64::from(sw) * scale).round() as u32).max(1),
                ((f64::from(sh) * scale).round() as u32).max(1),
            );
        }
        return (1920, 1080);
    }

    let width = payload
        .get("width")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let height = payload
        .get("height")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    if let (Some(w), Some(h)) = (width, height) {
        return (w, h);
    }
    if let Some(res) = payload
        .get("modelManifestEntry")
        .and_then(|entry| entry.get("defaults"))
        .and_then(|defaults| defaults.get("resolution"))
        .and_then(Value::as_str)
    {
        if let Some((w, h)) = res.split_once('x').or_else(|| res.split_once('X')) {
            if let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>()) {
                if w > 0 && h > 0 {
                    return (width.unwrap_or(w), height.unwrap_or(h));
                }
            }
        }
    }
    let (default_w, default_h) = match model_id {
        "mochi_1" => (848, 480),
        "wan_2_2" | "scail2_14b" | "wan_2_2_vace_fun_14b" => (832, 480),
        "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b" => (1280, 720),
        "minimax_h3" | "minimax_h3_ref" => (1344, 768),
        _ => (768, 512),
    };
    (width.unwrap_or(default_w), height.unwrap_or(default_h))
}

fn extract_video_frames(job_type: &JobType, payload: &JsonObject, model_id: &str) -> u32 {
    if matches!(job_type, JobType::VideoUpscale) {
        // SeedVR2 streams in bounded temporal worker windows (max 64 frames per GPU chunk).
        const SEEDVR2_WINDOW_MAX_FRAMES: u32 = 64;
        let explicit = payload
            .get("frames")
            .or_else(|| payload.get("frameCount"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0);
        return explicit
            .unwrap_or(SEEDVR2_WINDOW_MAX_FRAMES)
            .clamp(1, SEEDVR2_WINDOW_MAX_FRAMES);
    }

    let facts = RouteOptionFacts::from_payload_syntax(payload);
    if let Some(explicit_frames) = payload
        .get("frames")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        return video_frame_count(model_id, explicit_frames);
    }

    let defaults = payload
        .get("modelManifestEntry")
        .and_then(|e| e.get("defaults"));
    let (default_dur, default_fps) = match model_id {
        "ltx_2_5" | "ltx_2_3" | "ltx_2_3_eros" => (6.0, 25u32),
        "wan_2_2" => (5.0, 24u32),
        "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b" | "wan_2_2_vace_fun_14b" | "scail2_14b" => {
            (5.0, 16u32)
        }
        "minimax_h3" | "minimax_h3_ref" => (5.1667, 24u32),
        "mochi_1" => (5.0, 30u32),
        _ => (5.0, 24u32),
    };
    let explicit_duration = payload
        .get("duration")
        .and_then(|v| v.as_f64().or_else(|| v.as_str()?.trim().parse().ok()))
        .filter(|v| v.is_finite() && *v > 0.0);
    let auto_duration_max = if model_id == "ltx_2_5"
        && explicit_duration.is_none()
        && matches!(facts.auto_duration, RouteField::Valid(true))
    {
        match facts.auto_duration_max_seconds {
            RouteField::Valid(v) if v.is_finite() && v > 0.0 => Some(v),
            _ => None,
        }
    } else {
        None
    };
    let duration = explicit_duration
        .or(auto_duration_max)
        .or_else(|| {
            defaults
                .and_then(|d| d.get("duration"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
        })
        .unwrap_or(default_dur)
        .clamp(1.0, 30.0);
    let fps = payload
        .get("fps")
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.trim().parse().ok()))
        .or_else(|| defaults.and_then(|d| d.get("fps")).and_then(Value::as_u64))
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_fps)
        .clamp(1, 60);
    let raw_frames = (duration * f64::from(fps)).round().max(1.0) as u32;
    video_frame_count(model_id, raw_frames)
}

fn extract_video_mode(job_type: &JobType, payload: &JsonObject, model_id: &str) -> String {
    match job_type {
        JobType::VideoUpscale => return "video_upscale".to_owned(),
        JobType::VideoExtend => return "extend_clip".to_owned(),
        JobType::VideoBridge => return "video_bridge".to_owned(),
        _ => {}
    }
    if let Some(mode) = payload
        .get("mode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return canonical_video_anchor_mode(model_id, mode).to_owned();
    }
    if payload
        .get("sourceAssetId")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        "image_to_video".to_owned()
    } else {
        "text_to_video".to_owned()
    }
}

fn extract_ltx25_axes(
    payload: &JsonObject,
    model_id: &str,
) -> (Option<Ltx25TransformerVariant>, Option<Ltx25Decoder>) {
    if model_id != "ltx_2_5" {
        return (None, None);
    }
    let facts = RouteOptionFacts::from_payload_syntax(payload);
    let variant = match valid_nonempty_str(&facts.transformer_variant) {
        Some("dev") => Ltx25TransformerVariant::Dev,
        _ => Ltx25TransformerVariant::Distilled,
    };
    let decoder = match valid_nonempty_str(&facts.vae_decoder) {
        Some("diffusion") | Some("diffvae") => Ltx25Decoder::DiffVae,
        _ => Ltx25Decoder::Conv,
    };
    (Some(variant), Some(decoder))
}

fn is_external_wan_video_checkpoint_entry(model_id: &str, entry: Option<&JsonObject>) -> bool {
    let family = entry.and_then(|e| e.get("family")).and_then(Value::as_str);
    let is_wan_family = family == Some("wan-video");
    if model_id.starts_with("external_base_") {
        return is_wan_family || family.is_none();
    }
    let has_external_layout = entry.is_some_and(|e| {
        e.get("components").and_then(Value::as_array).is_some() || e.get("checkpointPlan").is_some()
    });
    is_wan_family
        && has_external_layout
        && !matches!(
            model_id,
            "wan_2_2" | "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b" | "wan_2_2_vace_fun_14b" | "wan_vace"
        )
}

fn adjust_external_video_minimum_bytes_for_entry(
    family_minimum_bytes: u64,
    family_component_total_bytes: Option<u64>,
    entry: Option<&JsonObject>,
) -> u64 {
    let Some(family_bytes) = family_component_total_bytes.filter(|&b| b > 0) else {
        return family_minimum_bytes;
    };
    let direct_bytes = entry
        .and_then(|e| {
            e.get("sizeBytes")
                .or_else(|| e.get("fileSizeBytes"))
                .or_else(|| e.get("checkpointPlan").and_then(|cp| cp.get("totalBytes")))
        })
        .and_then(Value::as_u64)
        .filter(|&b| b > 0);
    let component_sum = entry
        .and_then(|e| e.get("components"))
        .and_then(Value::as_array)
        .map(|components| {
            components
                .iter()
                .filter_map(|c| {
                    c.get("sizeBytes")
                        .or_else(|| c.get("fileSizeBytes"))
                        .and_then(Value::as_u64)
                })
                .sum::<u64>()
        })
        .filter(|&b| b > 0);
    let Some(import_bytes) = direct_bytes.or(component_sum) else {
        return family_minimum_bytes;
    };
    if import_bytes >= family_bytes {
        family_minimum_bytes.saturating_add(import_bytes - family_bytes)
    } else {
        family_minimum_bytes
            .saturating_sub(family_bytes - import_bytes)
            .max(1)
    }
}

/// Unified training-lane [`MinimumProvider`] (`SW-7422` / `MMA-6`, `E1`, `E2`, `E3`, `E4`, `E10`).
///
/// Covers every training job kind with zero model-file reads and zero currency checks (`E7`):
/// - LoRA / LoKr training across every trainable family (`JobType::LoraTrain`),
/// - Full fine-tune (`networkType == "full"`), with or without activation/gradient checkpointing,
/// - Iris-3B training (`iris_3b`, `iris_3b_depth`, `iris_3b_restore`), including `ranks_per_device`
///   and REPA teacher scaling,
/// - ControlNet branch training (`JobType::ControlTraining`, e.g. `krea_control`).
///
/// Reads measured training anchor rows from `store.training_anchors` first (scaling activations by
/// `pixels * batch`, adapter trainable/optimizer state by `rank`, multiplying per-rank need by
/// `ranks_per_device`, and adding the REPA teacher once). For Iris cells without a measured
/// training anchor yet (including the 6 declared adapter rows), falls back to the Iris floor with
/// `basis: Floor` (`E10`); non-Iris cells without a training anchor abstain (`D3`).
pub struct TrainingMinimumProvider;

/// Legacy Iris-only training [`MinimumProvider`] alias (`SW-7417`), kept exported for
/// compatibility and backed by [`TrainingMinimumProvider`].
pub struct IrisTrainingMinimumProvider;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrainingPlanTargetRef {
    kernel: String,
    base_model: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrainingPlanRef {
    target: TrainingPlanTargetRef,
    config: TrainingConfig,
}

struct ResolvedTrainingQuery {
    plan: TrainingPlanRef,
    lane: &'static str,
    anchor_backend: AnchorBackend,
    domain: BudgetDomain,
    is_iris: bool,
    mode: TrainingAnchorMode,
    scale_req: OptimizedTrainingScaleRequest,
    tier_label: String,
    base_tier: Option<String>,
    iris_objective: Option<IrisObjective>,
}

enum TrainingQueryParse {
    NotApplicable,
    Unresolved(MinimumResolution),
    Resolved(Box<ResolvedTrainingQuery>),
}

fn parse_training_query(ctx: &MinimumLookupContext<'_>, iris_only: bool) -> TrainingQueryParse {
    if !matches!(ctx.job_type, JobType::LoraTrain | JobType::ControlTraining) {
        return TrainingQueryParse::NotApplicable;
    }
    if ctx
        .payload
        .get("dryRun")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return TrainingQueryParse::NotApplicable;
    }
    let Some(plan_val) = ctx.payload.get("plan") else {
        return TrainingQueryParse::NotApplicable;
    };
    let Ok(plan) = serde_json::from_value::<TrainingPlanRef>(plan_val.clone()) else {
        return TrainingQueryParse::NotApplicable;
    };
    let is_iris = is_iris_training_kernel(&plan.target.kernel);
    if iris_only && (!matches!(ctx.job_type, JobType::LoraTrain) || !is_iris) {
        return TrainingQueryParse::NotApplicable;
    }
    let Some(lane) = normalize_backend(ctx.backend) else {
        return TrainingQueryParse::NotApplicable;
    };
    let anchor_backend = if lane == "mlx" {
        AnchorBackend::Mlx
    } else {
        AnchorBackend::Candle
    };
    let domain = if lane == "mlx" {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let is_control =
        matches!(ctx.job_type, JobType::ControlTraining) || plan.target.kernel == "krea_control";

    let (mode, scale_req, tier_label, base_tier, iris_objective) = if is_iris {
        let Some(objective) = IrisObjective::from_base_model(&plan.target.base_model) else {
            return TrainingQueryParse::Unresolved(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Training),
                reason: format!(
                    "unknown Iris training base model {}",
                    plan.target.base_model
                ),
            });
        };
        let geo = iris_training_geometry(objective, &plan.config, ctx.visible_devices);
        let mode = if geo.is_full {
            if geo.activation_checkpointing {
                TrainingAnchorMode::FullCheckpointed
            } else {
                TrainingAnchorMode::Full
            }
        } else {
            TrainingAnchorMode::Adapter
        };
        let mut req = OptimizedTrainingScaleRequest::new(geo.width, geo.height, geo.batch_size)
            .with_ranks_per_device(geo.ranks_per_device)
            .with_repa(geo.repa_enabled);
        if let Some(rank) = geo.rank {
            req = req.with_rank(rank);
        }
        (
            mode,
            req,
            geo.tier_label().to_owned(),
            None,
            Some(objective),
        )
    } else if is_control {
        let geo = training_admission_geometry(&plan.config);
        let req = OptimizedTrainingScaleRequest::new(geo.width, geo.height, geo.batch_size);
        let base_tier = geo.base_tier;
        let tier_label = match base_tier.as_deref() {
            Some(bt) => format!("{bt}:control"),
            None => "control".to_owned(),
        };
        (
            TrainingAnchorMode::ControlNet,
            req,
            tier_label,
            base_tier,
            None,
        )
    } else {
        let geo = training_admission_geometry(&plan.config);
        let mode = if geo.is_full {
            if geo.gradient_checkpointing {
                TrainingAnchorMode::FullCheckpointed
            } else {
                TrainingAnchorMode::Full
            }
        } else {
            TrainingAnchorMode::Adapter
        };
        let mut req = OptimizedTrainingScaleRequest::new(geo.width, geo.height, geo.batch_size);
        if let Some(rank) = geo.rank {
            req = req.with_rank(rank);
        }
        let base_tier = geo.base_tier;
        let tier_label = match base_tier.as_deref() {
            Some(bt) => format!("{bt}:{}", mode.as_key()),
            None => mode.as_key().to_owned(),
        };
        (mode, req, tier_label, base_tier, None)
    };

    TrainingQueryParse::Resolved(Box::new(ResolvedTrainingQuery {
        plan,
        lane,
        anchor_backend,
        domain,
        is_iris,
        mode,
        scale_req,
        tier_label,
        base_tier,
        iris_objective,
    }))
}

/// Compute the scaled resident training anchor peak (bytes) for a training request when the anchor
/// store carries a resident anchor for that cell (`SW-7422` / `MMA-6`, `E5`, `E6`).
///
/// Returns `None` when the job is not a training run, no store is supplied, or the cell has no
/// resident training anchor recorded (for instance, when only an optimized anchor exists).
pub fn compute_training_resident_peak_bytes(ctx: &MinimumLookupContext<'_>) -> Option<u64> {
    let store = ctx.store?;
    let TrainingQueryParse::Resolved(query) = parse_training_query(ctx, false) else {
        return None;
    };
    let mut key = TrainingAnchorKey::new(
        &query.plan.target.base_model,
        query.anchor_backend,
        query.mode,
    )
    .with_kernel(&query.plan.target.kernel);
    if let Some(bt) = query.base_tier.as_deref() {
        key = key.with_tier(bt);
    }
    let pair = store.training_anchors_for(&key);
    pair.resident
        .and_then(|resident| resident.scale_training_peak(&query.scale_req))
}

fn compute_training_minimum_inner(
    ctx: &MinimumLookupContext<'_>,
    iris_only: bool,
) -> Option<MinimumResolution> {
    let query = match parse_training_query(ctx, iris_only) {
        TrainingQueryParse::NotApplicable => return None,
        TrainingQueryParse::Unresolved(res) => return Some(res),
        TrainingQueryParse::Resolved(query) => query,
    };

    // 1. Measured/derived training anchor row from the store (preferred for every training kind,
    //    including Iris-3B; E1, E2, E10). Never consults loader-closure currency (E7).
    if let Some(store) = ctx.store {
        let mut key = TrainingAnchorKey::new(
            &query.plan.target.base_model,
            query.anchor_backend,
            query.mode,
        )
        .with_kernel(&query.plan.target.kernel);
        if let Some(bt) = query.base_tier.as_deref() {
            key = key.with_tier(bt);
        }
        let pair = store.training_anchors_for(&key);
        if let Some(anchor) = pair.optimized.or(pair.resident).or(pair.interim_source) {
            if let Some(minimum_bytes) = anchor.scale_training_peak(&query.scale_req) {
                let basis = if anchor.anchor_role.is_optimized()
                    && query.scale_req.is_exact_match_for(anchor)
                {
                    EvidenceBasis::Measured
                } else {
                    EvidenceBasis::AnchorDerived
                };
                // Anchor peaks are raw measured peaks (not reserve-padded): Iris MLX uses
                // `MLX_OS_APP_RESERVE_GB` (4.0 GiB), while every other training anchor uses the
                // backend's standard SW-F352 reserve.
                let reserve_rule = if query.is_iris && query.lane == "mlx" {
                    MinimumReserveRule::AtLeastBytes(gib_to_bytes(MLX_OS_APP_RESERVE_GB))
                } else {
                    MinimumReserveRule::BackendDefault
                };
                return Some(MinimumResolution::Resolved(ComputedMinimum {
                    job_kind: MinimumJobKind::Training,
                    model_id: query.plan.target.base_model,
                    tier: query.tier_label,
                    backend: query.lane.to_owned(),
                    domain: query.domain,
                    minimum_bytes,
                    basis,
                    source_anchor_id: Some(anchor.id.clone()),
                    reserve_rule,
                    exact_replay_pinned: false,
                    unpriced_overlay: false,

                    optimized_strategy: MemoryStrategy::Resident,
                    optimized_parameters: MemoryStrategyParameters::default(),
                }));
            }
        }
    }

    // 2. Iris floor fallback (`basis: Floor`, kept for the 6 declared adapter rows and for
    //    unanchored Iris cells until the MMA-9 campaign records training anchors; E10).
    if let Some(objective) = query.iris_objective {
        let floor = if objective == IrisObjective::Generation {
            curricula::iris_run_memory_floor(query.lane, &query.plan.config, ctx.visible_devices)
        } else {
            iris_objective_memory_floor(objective, query.lane, &query.plan.config)
        };
        let Some(floor) = floor else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Training),
                reason: format!(
                    "no Iris training floor declared for {} on {}",
                    query.plan.target.base_model, query.lane
                ),
            });
        };
        let minimum_bytes = u64::from(floor.gib).saturating_mul(BYTES_PER_GIB);
        // Iris MLX floors are judged against unified memory minus `MLX_OS_APP_RESERVE_GB` (4.0 GiB),
        // whereas Iris Candle floors already fold dedicated-VRAM allocator slack into each table row.
        let reserve_rule = if query.lane == "mlx" {
            MinimumReserveRule::AtLeastBytes(gib_to_bytes(MLX_OS_APP_RESERVE_GB))
        } else {
            MinimumReserveRule::IncludedInMinimum
        };
        return Some(MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::Training,
            model_id: query.plan.target.base_model,
            tier: query.tier_label,
            backend: query.lane.to_owned(),
            domain: query.domain,
            minimum_bytes,
            basis: EvidenceBasis::Floor,
            source_anchor_id: None,
            reserve_rule,
            exact_replay_pinned: false,
            unpriced_overlay: false,

            optimized_strategy: MemoryStrategy::Resident,
            optimized_parameters: MemoryStrategyParameters::default(),
        }));
    }

    // 3. Non-Iris training cell without a training anchor yet: abstain cleanly (`D3`).
    Some(MinimumResolution::None {
        job_kind: Some(MinimumJobKind::Training),
        reason: format!(
            "no training anchor for {} ({}/{})",
            query.plan.target.base_model,
            query.lane,
            query.mode.as_key()
        ),
    })
}

impl MinimumProvider for TrainingMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::Training
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        compute_training_minimum_inner(ctx, false)
    }
}

impl MinimumProvider for IrisTrainingMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::Training
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        compute_training_minimum_inner(ctx, true)
    }
}

// ---------------------------------------------------------------------------------------------
// LLM / VLM minimum provider (`SW-7421` / `MMA-5`, `E1`, `E2`, `E3`, `E5`, `E10`).
// ---------------------------------------------------------------------------------------------

const DEFAULT_ANUBIS_REFINE_REPO: &str = "TheDrummer/Anubis-Mini-8B-v1";
const ANUBIS_REFINE_MODEL_ID: &str = "prompt_refine_anubis_8b";
const VISION_CAPTIONER_MODEL_ID: &str = "vision_caption_qwen3vl_8b";
const JOYCAPTION_MODEL_ID: &str = "joycaption_beta_one";
const QWEN_PE_T2I_REPO: &str = "Qwen/Qwen-Image-2.1-PE-T2I";
const QWEN_PE_I2I_REPO: &str = "Qwen/Qwen-Image-2.1-PE-I2I";
const QWEN_PE_T2I_MODEL_ID: &str = "qwen_image_2_1_pe_t2i";
const QWEN_PE_I2I_MODEL_ID: &str = "qwen_image_2_1_pe_i2i";
use sceneworks_options::sensenova_validation::DEFAULT_SENSENOVA_MODEL_ID;
const DEFAULT_VISION_TOKENS_PER_IMAGE: u32 = 576;

/// Catalog-only resolved target identity of an LLM / VLM job (`SW-7421` / `MMA-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmVlmTarget {
    pub model_id: String,
    pub tier: String,
    pub is_sensenova: bool,
    pub is_vision_task: bool,
    pub image_count: u32,
}

/// Resolve the catalog `(model_id, tier)` and vision/reference shape of an LLM / VLM job from its
/// payload alone, with zero model-file reads (`E3`, `E4`, `E7`).
pub fn resolve_llm_vlm_target(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
) -> Option<LlmVlmTarget> {
    fn trimmed(value: Option<&Value>) -> Option<&str> {
        value
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
    fn payload_variant_opt(payload: &JsonObject) -> Option<Option<&str>> {
        match payload.get("variant") {
            None | Some(Value::Null) => Some(None),
            Some(Value::String(s)) => Some(Some(s.as_str())),
            Some(_) => None,
        }
    }

    match job_type {
        JobType::DatasetBatchDescribe => {
            if payload.get("measureOnly").and_then(Value::as_bool) == Some(true) {
                return None;
            }
            let model = trimmed(payload.get("model")).unwrap_or(VISION_CAPTIONER_REPO);
            if let Some(describer) = tiered_describer(Some(model)) {
                let requested = payload_variant_opt(payload)?;
                let tier = describer.resolve_tier(requested).ok()?;
                return Some(LlmVlmTarget {
                    model_id: describer.model_id.to_owned(),
                    tier: tier.to_owned(),
                    is_sensenova: false,
                    is_vision_task: true,
                    image_count: 1,
                });
            }
            if model == loop_utility::MODEL_REPO {
                let tier = loop_utility::tier(trimmed(payload.get("variant"))).ok()?;
                return Some(LlmVlmTarget {
                    model_id: loop_utility::MODEL_ID.to_owned(),
                    tier: tier.to_owned(),
                    is_sensenova: false,
                    is_vision_task: true,
                    image_count: 1,
                });
            }
            if model == JOYCAPTION_REPO {
                return Some(LlmVlmTarget {
                    model_id: JOYCAPTION_MODEL_ID.to_owned(),
                    tier: "default".to_owned(),
                    is_sensenova: false,
                    is_vision_task: true,
                    image_count: 1,
                });
            }
            if model == VISION_CAPTIONER_REPO {
                return Some(LlmVlmTarget {
                    model_id: VISION_CAPTIONER_MODEL_ID.to_owned(),
                    tier: "default".to_owned(),
                    is_sensenova: false,
                    is_vision_task: true,
                    image_count: 1,
                });
            }
            None
        }
        JobType::TrainingCaption => {
            if payload.get("mode").and_then(Value::as_str) == Some("triggerOnly") {
                return None;
            }
            let captioner = payload
                .get("captioner")
                .and_then(Value::as_str)
                .unwrap_or("joy_caption");
            let model_name = trimmed(payload.get("modelNameOrPath")).unwrap_or(JOYCAPTION_REPO);
            if captioner == loop_utility::CAPTIONER && model_name == loop_utility::MODEL_REPO {
                let tier = loop_utility::tier(trimmed(payload.get("variant"))).ok()?;
                return Some(LlmVlmTarget {
                    model_id: loop_utility::MODEL_ID.to_owned(),
                    tier: tier.to_owned(),
                    is_sensenova: false,
                    is_vision_task: true,
                    image_count: 1,
                });
            }
            if captioner == "joy_caption" && model_name != loop_utility::MODEL_REPO {
                return Some(LlmVlmTarget {
                    model_id: JOYCAPTION_MODEL_ID.to_owned(),
                    tier: "default".to_owned(),
                    is_sensenova: false,
                    is_vision_task: true,
                    image_count: 1,
                });
            }
            None
        }
        JobType::PromptRefine => {
            let task = crate::request_validation::utility_validation::prompt_refine_task(
                payload.get("task").and_then(Value::as_str),
            );
            let image_count = count_prompt_refine_images(payload);
            if task == "minimax_h3_image_expand" {
                let expander = minimax_h3_image_expander_model(
                    payload
                        .get(MINIMAX_H3_IMAGE_EXPANDER_MODEL_KEY)
                        .and_then(Value::as_str),
                )
                .ok()?;
                let tier = trimmed(payload.get(MINIMAX_H3_IMAGE_PE_TIER_KEY))
                    .or_else(|| trimmed(payload.get("variant")))
                    .unwrap_or("q4");
                return Some(LlmVlmTarget {
                    model_id: expander.to_owned(),
                    tier: tier.to_owned(),
                    is_sensenova: false,
                    is_vision_task: image_count > 0,
                    image_count,
                });
            }
            if task == "qwen_image_rewrite" {
                let model_id = if image_count > 0 {
                    QWEN_PE_I2I_MODEL_ID
                } else {
                    QWEN_PE_T2I_MODEL_ID
                };
                return Some(LlmVlmTarget {
                    model_id: model_id.to_owned(),
                    tier: "default".to_owned(),
                    is_sensenova: false,
                    is_vision_task: image_count > 0,
                    image_count,
                });
            }
            let model = trimmed(payload.get("model")).unwrap_or(DEFAULT_ANUBIS_REFINE_REPO);
            let is_vision = matches!(task, "image_describe" | "image_caption") || image_count > 0;
            if let Some(describer) = tiered_describer(Some(model)) {
                let requested = payload_variant_opt(payload)?;
                let tier = describer.resolve_tier(requested).ok()?;
                return Some(LlmVlmTarget {
                    model_id: describer.model_id.to_owned(),
                    tier: tier.to_owned(),
                    is_sensenova: false,
                    is_vision_task: is_vision,
                    image_count: if is_vision { image_count.max(1) } else { 0 },
                });
            }
            if model == loop_utility::MODEL_REPO {
                let tier = loop_utility::tier(trimmed(payload.get("variant"))).ok()?;
                return Some(LlmVlmTarget {
                    model_id: loop_utility::MODEL_ID.to_owned(),
                    tier: tier.to_owned(),
                    is_sensenova: false,
                    is_vision_task: is_vision,
                    image_count: if is_vision { image_count.max(1) } else { 0 },
                });
            }
            let model_id = match model {
                VISION_CAPTIONER_REPO | VISION_CAPTIONER_MODEL_ID => VISION_CAPTIONER_MODEL_ID,
                JOYCAPTION_REPO | JOYCAPTION_MODEL_ID => JOYCAPTION_MODEL_ID,
                DEFAULT_ANUBIS_REFINE_REPO | ANUBIS_REFINE_MODEL_ID => ANUBIS_REFINE_MODEL_ID,
                QWEN_PE_T2I_REPO | QWEN_PE_T2I_MODEL_ID => QWEN_PE_T2I_MODEL_ID,
                QWEN_PE_I2I_REPO | QWEN_PE_I2I_MODEL_ID => QWEN_PE_I2I_MODEL_ID,
                _ => return None,
            };
            Some(LlmVlmTarget {
                model_id: model_id.to_owned(),
                tier: "default".to_owned(),
                is_sensenova: false,
                is_vision_task: is_vision || model_id == JOYCAPTION_MODEL_ID,
                image_count: if is_vision || model_id == JOYCAPTION_MODEL_ID {
                    image_count.max(1)
                } else {
                    0
                },
            })
        }
        JobType::ImageVqa | JobType::ImageInterleave => {
            let model_id = extract_image_model_id(payload)
                .unwrap_or_else(|| DEFAULT_SENSENOVA_MODEL_ID.to_owned());
            let tier = extract_image_tier(payload)
                .or_else(|| default_catalog_variant(&model_id, backend))
                .unwrap_or_else(|| "q4".to_owned());
            let image_count = if matches!(job_type, JobType::ImageVqa) {
                1
            } else {
                payload
                    .get("sourceAssetIds")
                    .and_then(Value::as_array)
                    .map_or(0, |a| u32::try_from(a.len()).unwrap_or(u32::MAX))
            };
            Some(LlmVlmTarget {
                model_id,
                tier,
                is_sensenova: true,
                is_vision_task: true,
                image_count,
            })
        }
        _ => None,
    }
}

fn count_prompt_refine_images(payload: &JsonObject) -> u32 {
    if let Some(items) = payload.get("imagePaths").and_then(Value::as_array) {
        let count = items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .count();
        if count > 0 {
            return u32::try_from(count).unwrap_or(u32::MAX);
        }
    }
    let single = payload
        .get("imagePath")
        .or_else(|| payload.get("referencePath"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    u32::from(single)
}

fn default_catalog_variant(model_id: &str, backend: &str) -> Option<String> {
    let entry = crate::builtin_manifests::builtin_model_entry(model_id)?;
    let downloads = entry.get("downloads").and_then(Value::as_array)?;
    let platform_matches = |row: &Value| {
        let Some(platforms) = row.get("platforms").and_then(Value::as_array) else {
            return true;
        };
        platforms.iter().filter_map(Value::as_str).any(|p| {
            if backend == "mlx" {
                p == "macos"
            } else {
                p == "windows" || p == "linux"
            }
        })
    };
    downloads
        .iter()
        .find(|row| {
            row.get("default").and_then(Value::as_bool) == Some(true) && platform_matches(row)
        })
        .or_else(|| {
            downloads.iter().find(|row| {
                row.get("coRequisite").and_then(Value::as_bool) != Some(true)
                    && platform_matches(row)
            })
        })
        .and_then(|row| row.get("variant"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Find the catalog entry for `model_id` from the job payload (`modelManifestEntries` or
/// `modelManifestEntry`), falling back to the embedded shipped catalog (`builtin_model_entry`).
pub fn find_llm_vlm_manifest_entry<'a>(
    payload: &'a JsonObject,
    model_id: &str,
) -> Option<&'a JsonObject> {
    if let Some(entry) = payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .filter(|e| e.get("id").and_then(Value::as_str) == Some(model_id))
    {
        return Some(entry);
    }
    if let Some(entries) = payload
        .get("modelManifestEntries")
        .and_then(Value::as_array)
    {
        if let Some(entry) = entries
            .iter()
            .filter_map(Value::as_object)
            .find(|e| e.get("id").and_then(Value::as_str) == Some(model_id))
        {
            return Some(entry);
        }
    }
    crate::builtin_manifests::builtin_model_entry(model_id)
}

/// Catalog floor (GiB) for an LLM / VLM `(model_id, backend, tier)` from catalog data alone
/// (`E10`: retains Qwen3.8's `floor` basis and other catalog floors until measured in MMA-9).
///
/// Mirrors the exact backend catalog lookup:
/// - Candle: `candle.vramGbByTier[tier] + DEDICATED_VRAM_ALLOCATOR_SLACK_GB`, else
///   `candle.minMemoryGbByTier[tier]`, else `candle.minMemoryGb`, else top-level `minMemoryGb`.
/// - MLX: `mlx.vramGbByTier[tier]`, else `mlx.minMemoryGbByTier[tier]`, else `mlx.minMemoryGb`,
///   else top-level `minMemoryGb`.
pub fn llm_vlm_catalog_floor_gb(
    payload: &JsonObject,
    model_id: &str,
    backend: &str,
    tier: &str,
) -> Option<f64> {
    let entry = find_llm_vlm_manifest_entry(payload, model_id)?;
    llm_vlm_catalog_floor_gb_from_entry(entry, backend, tier)
}

/// Pure manifest-entry reader for [`llm_vlm_catalog_floor_gb`].
pub fn llm_vlm_catalog_floor_gb_from_entry(
    entry: &JsonObject,
    backend: &str,
    tier: &str,
) -> Option<f64> {
    let json_pos_f64 = |val: &Value| val.as_f64().filter(|v| v.is_finite() && *v > 0.0);
    if let Some(block) = entry.get(backend) {
        if let Some(peak) = block
            .get("vramGbByTier")
            .and_then(|tiers| tiers.get(tier))
            .and_then(json_pos_f64)
        {
            return Some(if backend == "candle" {
                peak + DEDICATED_VRAM_ALLOCATOR_SLACK_GB
            } else {
                peak
            });
        }
        if let Some(floor) = block
            .get("minMemoryGbByTier")
            .and_then(|tiers| tiers.get(tier))
            .and_then(json_pos_f64)
        {
            return Some(floor);
        }
        if let Some(floor) = block.get("minMemoryGb").and_then(json_pos_f64) {
            return Some(floor);
        }
    }
    entry.get("minMemoryGb").and_then(json_pos_f64)
}

/// Extract request-geometry axes (`prompt_tokens`, `output_tokens`, `image_tokens`, `batch`) for
/// scaling a measured LLM / VLM optimized anchor (`E2`).
pub fn extract_llm_vlm_scale_request(
    job_type: &JobType,
    payload: &JsonObject,
    target: &LlmVlmTarget,
) -> OptimizedLlmVlmScaleRequest {
    let explicit_prompt = payload
        .get("promptTokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let prompt_tokens = explicit_prompt.unwrap_or_else(|| {
        let text_chars = payload
            .get("prompt")
            .or_else(|| payload.get("instruction"))
            .or_else(|| payload.get("question"))
            .and_then(Value::as_str)
            .map(|s| s.trim().len())
            .unwrap_or(0);
        if text_chars > 0 {
            u32::try_from((text_chars / 4).max(1)).unwrap_or(u32::MAX)
        } else {
            512
        }
    });

    let explicit_output = payload
        .get("maxNewTokens")
        .or_else(|| payload.get("maxTokens"))
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let output_tokens = explicit_output.unwrap_or_else(|| match job_type {
        JobType::ImageVqa => 256,
        JobType::DatasetBatchDescribe | JobType::TrainingCaption | JobType::ImageInterleave => 1024,
        JobType::PromptRefine => {
            match crate::request_validation::utility_validation::prompt_refine_task(
                payload.get("task").and_then(Value::as_str),
            ) {
                "film_plan" | "minimax_h3_image_expand" => 2048,
                _ => 512,
            }
        }
        _ => 512,
    });

    let explicit_image_tokens = payload
        .get("imageTokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let image_tokens = explicit_image_tokens.unwrap_or_else(|| {
        if target.is_vision_task {
            target
                .image_count
                .max(1)
                .saturating_mul(DEFAULT_VISION_TOKENS_PER_IMAGE)
        } else {
            0
        }
    });

    let batch = payload
        .get("batchSize")
        .or_else(|| payload.get("count"))
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(1)
        .max(1);

    OptimizedLlmVlmScaleRequest::new(prompt_tokens, output_tokens, image_tokens, batch)
}

/// LLM and vision-language [`MinimumProvider`] (`SW-7421` / `MMA-5`, `E1`, `E2`, `E3`, `E5`,
/// `E10`).
///
/// Resolution order (zero model-file reads, zero currency checks — `E7`):
/// 1. Measured LLM/VLM anchor in `store.llm_vlm_anchors` (scaled to prompt+output tokens, image
///    tokens, and batch via [`crate::memory_anchor::LlmVlmAnchor::scale_optimized_peak`]).
/// 2. Measured SenseNova-U1 unified anchor in `store.anchors` / `store.regime_anchors` (for
///    `ImageVqa` and `ImageInterleave`, scaled cross-mode via `E2`).
/// 3. Catalog floor (`minMemoryGbByTier` / `vramGbByTier` / `minMemoryGb`, basis `Floor`,
///    `MinimumReserveRule::IncludedInMinimum`), retaining Qwen3.8's `floor` basis until measured
///    (`E10`).
/// 4. Abstains (`MinimumResolution::None`) when neither an anchor nor a catalog floor exists (`D3`).
pub struct LlmVlmMinimumProvider;

impl MinimumProvider for LlmVlmMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::LlmVlm
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        if !matches!(
            ctx.job_type,
            JobType::DatasetBatchDescribe
                | JobType::PromptRefine
                | JobType::TrainingCaption
                | JobType::ImageVqa
                | JobType::ImageInterleave
        ) {
            return None;
        }
        let backend_key = normalize_backend(ctx.backend)?;
        let anchor_backend = match backend_key {
            "mlx" => AnchorBackend::Mlx,
            "candle" => AnchorBackend::Candle,
            _ => {
                return Some(MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::LlmVlm),
                    reason: format!("unsupported backend {}", ctx.backend),
                });
            }
        };
        let domain = match anchor_backend {
            AnchorBackend::Mlx => BudgetDomain::UnifiedMemory,
            AnchorBackend::Candle => BudgetDomain::DeviceVram,
        };
        let Some(target) = resolve_llm_vlm_target(ctx.job_type, ctx.payload, backend_key) else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::LlmVlm),
                reason: format!(
                    "no LLM/VLM target model resolved for {}",
                    ctx.job_type.as_str()
                ),
            });
        };
        let exact_replay_pinned = has_exact_replay_memory_pin(ctx.payload);
        let key = ModelQuantKey::llm_vlm(&target.model_id, anchor_backend, &target.tier);

        // 1. Measured LLM/VLM anchor (preferred; E1 + E2).
        if let Some(store) = ctx.store {
            let anchors = store.llm_vlm_anchors_for_model_quant(&key);
            let scale_req = extract_llm_vlm_scale_request(ctx.job_type, ctx.payload, &target);
            if let Some(opt) = anchors.optimized {
                if let Some(peak_bytes) = opt.scale_optimized_peak(&scale_req) {
                    let basis = if opt.matches_anchor_geometry(&scale_req) {
                        EvidenceBasis::Measured
                    } else {
                        EvidenceBasis::AnchorDerived
                    };
                    return Some(MinimumResolution::Resolved(ComputedMinimum {
                        job_kind: MinimumJobKind::LlmVlm,
                        model_id: target.model_id,
                        tier: target.tier,
                        backend: backend_key.to_owned(),
                        domain,
                        minimum_bytes: peak_bytes,
                        basis,
                        source_anchor_id: Some(opt.id.clone()),
                        reserve_rule: MinimumReserveRule::BackendDefault,
                        exact_replay_pinned,
                        unpriced_overlay: false,

                        optimized_strategy: MemoryStrategy::Resident,
                        optimized_parameters: MemoryStrategyParameters::default(),
                    }));
                }
            }
            if let Some(base) = anchors.resident.or(anchors.interim_source) {
                if let Some(peak_bytes) = base.scale_optimized_peak(&scale_req) {
                    return Some(MinimumResolution::Resolved(ComputedMinimum {
                        job_kind: MinimumJobKind::LlmVlm,
                        model_id: target.model_id,
                        tier: target.tier,
                        backend: backend_key.to_owned(),
                        domain,
                        minimum_bytes: peak_bytes,
                        basis: EvidenceBasis::AnchorDerived,
                        source_anchor_id: Some(base.id.clone()),
                        reserve_rule: MinimumReserveRule::BackendDefault,
                        exact_replay_pinned,
                        unpriced_overlay: false,

                        optimized_strategy: MemoryStrategy::Resident,
                        optimized_parameters: MemoryStrategyParameters::default(),
                    }));
                }
            }

            // 2. Measured SenseNova-U1 unified anchor from the image anchor store (E2 cross-mode).
            //    Require a measured optimized endpoint (two-anchor rule) before cross-mode
            //    derivation; a resident-only capture falls through to the catalog floor below.
            if target.is_sensenova {
                let sn_key = ModelQuantKey::image(&target.model_id, anchor_backend, &target.tier);
                let sn_anchors = store.anchors_for_model_quant(&sn_key);
                if let Some(opt) = sn_anchors.optimized {
                    let facts = opt.resolved_architecture_facts().unwrap_or_default();
                    let (width, height) = (
                        ctx.payload
                            .get("width")
                            .and_then(Value::as_u64)
                            .and_then(|v| u32::try_from(v).ok())
                            .filter(|&v| v > 0)
                            .unwrap_or(opt.geometry.width),
                        ctx.payload
                            .get("height")
                            .and_then(Value::as_u64)
                            .and_then(|v| u32::try_from(v).ok())
                            .filter(|&v| v > 0)
                            .unwrap_or(opt.geometry.height),
                    );
                    let mut scale_req = OptimizedImageScaleRequest::new(width, height);
                    scale_req.reference_count = target.image_count;
                    scale_req.mode = Some(if matches!(ctx.job_type, JobType::ImageVqa) {
                        "vqa".to_owned()
                    } else {
                        "interleave".to_owned()
                    });
                    if let Some(derived) = opt.scale_optimized_image_peak(&scale_req, facts) {
                        return Some(MinimumResolution::Resolved(ComputedMinimum {
                            job_kind: MinimumJobKind::LlmVlm,
                            model_id: target.model_id,
                            tier: target.tier,
                            backend: backend_key.to_owned(),
                            domain,
                            minimum_bytes: derived.peak_bytes(),
                            basis: EvidenceBasis::AnchorDerived,
                            source_anchor_id: Some(opt.id.clone()),
                            reserve_rule: MinimumReserveRule::BackendDefault,
                            exact_replay_pinned,
                            unpriced_overlay: false,

                            optimized_strategy: MemoryStrategy::Resident,
                            optimized_parameters: MemoryStrategyParameters::default(),
                        }));
                    }
                }
            }
        }

        // 3. Catalog floor (keeps Qwen3.8's `floor` basis and other catalog floors until measured
        //    in MMA-9 — E10). Floors already include headroom/reserve.
        if let Some(floor_gb) =
            llm_vlm_catalog_floor_gb(ctx.payload, &target.model_id, backend_key, &target.tier)
        {
            return Some(MinimumResolution::Resolved(ComputedMinimum {
                job_kind: MinimumJobKind::LlmVlm,
                model_id: target.model_id,
                tier: target.tier,
                backend: backend_key.to_owned(),
                domain,
                minimum_bytes: gib_to_bytes(floor_gb),
                basis: EvidenceBasis::Floor,
                source_anchor_id: None,
                reserve_rule: MinimumReserveRule::IncludedInMinimum,
                exact_replay_pinned,
                unpriced_overlay: false,

                optimized_strategy: MemoryStrategy::Resident,
                optimized_parameters: MemoryStrategyParameters::default(),
            }));
        }

        // 4. D3: no anchor and no catalog floor -> abstain cleanly.
        Some(MinimumResolution::None {
            job_kind: Some(MinimumJobKind::LlmVlm),
            reason: format!(
                "no LLM/VLM anchor or catalog floor for {} ({backend_key}/{})",
                target.model_id, target.tier
            ),
        })
    }
}

// =============================================================================================
// SW-7423 (MMA-7): Audio (YuE, YuE2, transcription) and remaining model jobs (RefMod, SAM3,
// dataset upscale, model convert on host memory)
// =============================================================================================

/// Audio-lane [`MinimumProvider`] (`SW-7423` / `MMA-7`, `E1`, `E2`, `E7`).
///
/// Covers:
/// - YuE (`family == "yue"` / `yue_*`): measured optimized [`crate::memory_anchor::AudioMemoryAnchor`] scaled linearly in
///   tokens, falling back to the catalog-only staged-residency floor until MMA-9 captures anchors.
/// - YuE2 (`payload.yue2`, non-transcription): measured optimized [`crate::memory_anchor::AudioMemoryAnchor`] scaled
///   linearly in tokens, falling back to the catalog-only optimized-controls floor.
/// - YuE2 cover transcription (`payload.yue2.kind == "transcribe"`, SheetSage2 + MERT-v2-FullSong):
///   measured optimized [`crate::memory_anchor::AudioMemoryAnchor`] scaled linearly in window tokens/duration, falling
///   back to the catalog-only host/unified floor.
/// - Any other audio model carrying a measured optimized [`crate::memory_anchor::AudioMemoryAnchor`] in `ctx.store`.
pub struct AudioMinimumProvider;

impl MinimumProvider for AudioMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::Audio
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        if !matches!(ctx.job_type, JobType::AudioGenerate) {
            return None;
        }
        let backend_key = normalize_backend(ctx.backend)?;
        let anchor_backend = match backend_key {
            "mlx" => AnchorBackend::Mlx,
            "candle" => AnchorBackend::Candle,
            _ => {
                return Some(MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::Audio),
                    reason: format!("unsupported backend {}", ctx.backend),
                });
            }
        };

        // 1. YuE2 (generation, plan, cover, decode, or SheetSage2 transcription).
        if let Some(yue2_block) = ctx
            .payload
            .get(crate::yue2_score::jobs::PAYLOAD_KEY)
            .filter(|v| !v.is_null())
        {
            return Some(compute_yue2_minimum(
                ctx.payload,
                yue2_block,
                backend_key,
                anchor_backend,
                ctx.store,
            ));
        }

        // 2. YuE1 lyrics-to-song family (`yue_en_cot`, `yue_en_icl`, etc.).
        if is_yue_audio_payload(ctx.payload) {
            return Some(compute_yue_minimum(
                ctx.payload,
                backend_key,
                anchor_backend,
                ctx.store,
            ));
        }

        // 3. Generic audio models: resolve only when a measured audio anchor exists (D3).
        let Some(model_id) = extract_image_model_id(ctx.payload) else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Audio),
                reason: "audio payload names no catalog model id".to_owned(),
            });
        };
        let tier = ctx
            .payload
            .get("quantTier")
            .or_else(|| ctx.payload.get("variant"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_owned());
        if let Some(store) = ctx.store {
            let anchors = store.audio_anchors_for(&AudioAnchorKey::new(
                &model_id,
                anchor_backend,
                &tier,
                None,
            ));
            if let Some(opt) = anchors.optimized {
                let req = ctx
                    .payload
                    .get("targetDurationSecs")
                    .and_then(Value::as_f64)
                    .map(|secs| OptimizedAudioScaleRequest::from_duration_secs(secs, 50.0))
                    .unwrap_or_else(|| OptimizedAudioScaleRequest::new(opt.anchor_tokens));
                if let Some(min_bytes) = opt.scale_optimized_peak(&req) {
                    let basis = if req.tokens == opt.anchor_tokens && req.batch == 1 {
                        EvidenceBasis::Measured
                    } else {
                        EvidenceBasis::AnchorDerived
                    };
                    let domain = if anchor_backend == AnchorBackend::Mlx {
                        BudgetDomain::UnifiedMemory
                    } else {
                        BudgetDomain::DeviceVram
                    };
                    return Some(MinimumResolution::Resolved(ComputedMinimum {
                        job_kind: MinimumJobKind::Audio,
                        model_id,
                        tier,
                        backend: backend_key.to_owned(),
                        domain,
                        minimum_bytes: min_bytes,
                        basis,
                        source_anchor_id: Some(opt.id.clone()),
                        reserve_rule: MinimumReserveRule::BackendDefault,
                        exact_replay_pinned: false,
                        unpriced_overlay: false,

                        optimized_strategy: MemoryStrategy::Resident,
                        optimized_parameters: MemoryStrategyParameters::default(),
                    }));
                }
            }
        }
        Some(MinimumResolution::None {
            job_kind: Some(MinimumJobKind::Audio),
            reason: format!("no audio minimum or anchor for {model_id} ({backend_key}/{tier})"),
        })
    }
}

fn is_yue_audio_payload(payload: &JsonObject) -> bool {
    if payload
        .get("modelManifestEntry")
        .and_then(|e| e.get("family"))
        .and_then(Value::as_str)
        == Some("yue")
    {
        return true;
    }
    extract_image_model_id(payload).is_some_and(|id| {
        matches!(
            id.as_str(),
            "yue_en_cot"
                | "yue_en_icl"
                | "yue_zh_cot"
                | "yue_zh_icl"
                | "yue_jp_kr_cot"
                | "yue_jp_kr_icl"
        )
    })
}

fn count_yue_lyric_sections(lyrics: &str) -> usize {
    let bytes = lyrics.as_bytes();
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b']' && bytes[end] != b'[' {
                end += 1;
            }
            if end < bytes.len() && bytes[end] == b']' && end > start {
                let tag = &lyrics[start..end];
                if tag.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    count += 1;
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    count
}

fn yue_manifest_download_bytes(
    manifest: Option<&Value>,
    component: Option<&str>,
    variant: Option<&str>,
) -> Option<u64> {
    let downloads = manifest?.get("downloads")?.as_array()?;
    downloads
        .iter()
        .find(|d| {
            let co = d.get("coRequisite").and_then(Value::as_bool) == Some(true);
            let id = d.get("componentId").and_then(Value::as_str);
            co == component.is_some()
                && (component.is_none() || id == component)
                && (variant.is_none() || d.get("variant").and_then(Value::as_str) == variant)
        })
        .and_then(|d| {
            d.get("estimatedSizeBytes")
                .and_then(Value::as_u64)
                .or_else(|| d.pointer("/footprint/diskSizeBytes")?.as_u64())
        })
        .filter(|&b| b > 0)
}

fn yue_default_tier_weights(tier: &str) -> (u64, u64, u64) {
    // Shipped `config/manifests/builtin.models.jsonc` YuE tier sizes (stage1, stage2, xcodec).
    const XCODEC: u64 = 888_703_120;
    match tier {
        "bf16" => (12_456_344_476, 3_932_179_917, XCODEC),
        "q8" => (7_265_869_349, 2_414_365_844, XCODEC),
        _ => (4_497_628_709, 1_604_865_100, XCODEC),
    }
}

fn compute_yue_minimum(
    payload: &JsonObject,
    backend_key: &str,
    anchor_backend: AnchorBackend,
    store: Option<&MemoryAnchorStore>,
) -> MinimumResolution {
    const STAGE1_LAYERS: u64 = 32;
    const STAGE1_HEADS: u64 = 32;
    const STAGE1_KV_HEADS: u64 = 4;
    const STAGE1_HEAD_DIM: u64 = 128;
    const STAGE1_CONTEXT: u64 = 16_384;
    const ATTN_QUERY_CHUNK: u64 = 256;
    const STAGE1_PREFILL_CHUNK: u64 = 512;
    const STAGE2_LAYERS: u64 = 32;
    const STAGE2_KV_HEADS: u64 = 16;
    const STAGE2_HEAD_DIM: u64 = 128;
    const STAGE2_HEADS: u64 = 16;
    const STAGE2_CHUNK_FRAMES: u64 = 300;
    const STAGE2_BATCH: u64 = 4;
    const NUM_CODEBOOKS: u64 = 8;
    const KV_ELEMENT_BYTES: u64 = 2;
    const DECODE_CHUNK_FRAMES: u64 = 250;
    const XCODEC_CONTEXT_FRAMES: u64 = 12;
    const CODEC_SAMPLES_PER_FRAME: u64 = 320;
    const CODEC_WIDEST_BYTES_PER_SAMPLE: u64 = 64 * 4;
    const UNIFIED_CODEC_ACTIVATION_TENSORS: u64 = 16;
    const UNIFIED_CODEC_BYTES_PER_SONG_SEC: u64 = 5_872_026;

    let model_id = extract_image_model_id(payload).unwrap_or_else(|| "yue_en_cot".to_owned());
    let manifest = payload.get("modelManifestEntry");
    let tier = payload
        .get("quantTier")
        .or_else(|| payload.get("variant"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "q4" | "q8" | "bf16"))
        .or_else(|| {
            manifest
                .and_then(|m| m.get("downloads"))
                .and_then(Value::as_array)
                .and_then(|arr| {
                    arr.iter()
                        .find(|d| d.get("default").and_then(Value::as_bool) == Some(true))
                        .and_then(|d| d.get("variant"))
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_ascii_lowercase())
                })
        })
        .unwrap_or_else(|| "q4".to_owned());
    let domain = if anchor_backend == AnchorBackend::Mlx {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };

    let lyrics = payload.get("lyrics").and_then(Value::as_str).unwrap_or("");
    let prompt = payload.get("prompt").and_then(Value::as_str).unwrap_or("");
    let requested_segments = payload
        .get("segments")
        .and_then(Value::as_u64)
        .map(|v| v.min(u64::from(u32::MAX)) as u32)
        .unwrap_or(2);
    let sections = u32::try_from(count_yue_lyric_sections(lyrics)).unwrap_or(u32::MAX);
    let segments = requested_segments.min(sections).max(1);
    let max_new_tokens = payload
        .get("maxNewTokensPerSegment")
        .and_then(Value::as_u64)
        .map(|v| v.min(u64::from(u32::MAX)) as u32)
        .unwrap_or(3_000);
    let guidance_enabled = payload.get("guidanceEnabled").and_then(Value::as_bool);
    let guidance = payload.get("guidance").and_then(Value::as_f64);
    let cfg = guidance_enabled != Some(false) && guidance.is_none_or(|g| g > 1.0);
    let batch: u64 = if cfg { 2 } else { 1 };

    let icl_mode = payload
        .get("iclMode")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let (icl_tokens, icl_end_secs) = if let Some(ref mode) = icl_mode {
        let tracks: u64 = if mode == "single" { 1 } else { 2 };
        let start = payload
            .get("iclStartSecs")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            .max(0.0);
        let end = payload
            .get("iclEndSecs")
            .and_then(Value::as_f64)
            .unwrap_or(30.0)
            .max(0.0);
        let window = (end - start).max(0.0);
        let tokens = (window * 50.0).ceil() as u64 * tracks;
        (tokens, Some(end))
    } else {
        (0, None)
    };

    let prompt_tokens = 64u64
        + prompt.len() as u64
        + 2 * lyrics.len() as u64
        + 32 * u64::from(segments)
        + icl_tokens;
    let generated = u64::from(segments) * (u64::from(max_new_tokens) + 1);
    let positions = prompt_tokens.saturating_add(generated).min(STAGE1_CONTEXT);

    // 1. Measured optimized audio anchor if present (`E1`, `E2`, `E7`).
    if let Some(store) = store {
        let anchors =
            store.audio_anchors_for(&AudioAnchorKey::new(&model_id, anchor_backend, &tier, None));
        if let Some(opt) = anchors.optimized {
            let req = OptimizedAudioScaleRequest::new(positions).with_batch(batch as u32);
            if let Some(min_bytes) = opt.scale_optimized_peak(&req) {
                let basis = if positions == opt.anchor_tokens && batch == 1 {
                    EvidenceBasis::Measured
                } else {
                    EvidenceBasis::AnchorDerived
                };
                return MinimumResolution::Resolved(ComputedMinimum {
                    job_kind: MinimumJobKind::Audio,
                    model_id,
                    tier,
                    backend: backend_key.to_owned(),
                    domain,
                    minimum_bytes: min_bytes,
                    basis,
                    source_anchor_id: Some(opt.id.clone()),
                    reserve_rule: MinimumReserveRule::BackendDefault,
                    exact_replay_pinned: false,
                    unpriced_overlay: false,

                    optimized_strategy: MemoryStrategy::Resident,
                    optimized_parameters: MemoryStrategyParameters::default(),
                });
            }
        }
    }

    // 2. Catalog-only YuE floor (exact mirror of `yue_admission::estimate`, `E10`).
    let (def_s1, def_s2, def_codec) = yue_default_tier_weights(&tier);
    let stage1 = yue_manifest_download_bytes(manifest, None, Some(&tier)).unwrap_or(def_s1);
    let stage2 =
        yue_manifest_download_bytes(manifest, Some("stage2"), Some(&tier)).unwrap_or(def_s2);
    let codec = yue_manifest_download_bytes(manifest, Some("xcodec"), None).unwrap_or(def_codec);

    let kv1 = 2
        * STAGE1_LAYERS
        * STAGE1_KV_HEADS
        * STAGE1_HEAD_DIM
        * KV_ELEMENT_BYTES
        * batch
        * positions;
    let scores1 =
        3 * batch * STAGE1_HEADS * ATTN_QUERY_CHUNK.min(positions) * positions * KV_ELEMENT_BYTES;
    let ws1 = if cfg {
        let prefill =
            batch * STAGE1_PREFILL_CHUNK.min(positions) * positions * (4 + KV_ELEMENT_BYTES);
        let step = batch * positions * KV_ELEMENT_BYTES;
        scores1 + prefill + step
    } else {
        scores1
    };

    let frames = (u64::from(segments) * u64::from(max_new_tokens) / 2).max(1);
    let rows2 = frames.div_ceil(STAGE2_CHUNK_FRAMES).clamp(1, STAGE2_BATCH);
    let chunk2 = frames.min(STAGE2_CHUNK_FRAMES);
    let cap2 = chunk2 + 3 + NUM_CODEBOOKS * chunk2 - 1;
    let kv2 =
        2 * STAGE2_LAYERS * STAGE2_KV_HEADS * STAGE2_HEAD_DIM * KV_ELEMENT_BYTES * rows2 * cap2;
    let prefix2 = chunk2 + 4;
    let ws2 = 3 * rows2 * STAGE2_HEADS * ATTN_QUERY_CHUNK.min(prefix2) * prefix2 * KV_ELEMENT_BYTES;

    let scale_u64 = |bytes: u64, factor: f64| -> u64 { (bytes as f64 * factor).ceil() as u64 };
    let unified = anchor_backend == AnchorBackend::Mlx;
    let floor_bytes = if unified {
        let load_factor = if tier == "bf16" { 1.25 } else { 2.05 };
        let icl_bytes = icl_end_secs.map_or(0, |secs| {
            ((1.9 + 0.011 * secs.max(0.0)) * BYTES_PER_GIB as f64).ceil() as u64
        });
        let s1_run = stage1 + kv1 + ws1 + scale_u64(kv1 + ws1, 1.0);
        let s1_load = stage1 + scale_u64(stage1, load_factor - 1.0);
        let s1_peak = icl_bytes + s1_run.max(s1_load);
        let s2_peak = icl_bytes + scale_u64(stage1, 0.6) + stage2 + kv2 + ws2;
        let window = frames.min(DECODE_CHUNK_FRAMES + 2 * XCODEC_CONTEXT_FRAMES);
        let widest = window * CODEC_SAMPLES_PER_FRAME * CODEC_WIDEST_BYTES_PER_SAMPLE;
        let codec_act = UNIFIED_CODEC_ACTIVATION_TENSORS
            .saturating_mul(widest.next_power_of_two())
            .saturating_add(
                (frames as f64 / 50.0 * UNIFIED_CODEC_BYTES_PER_SONG_SEC as f64).ceil() as u64,
            );
        let codec_peak = codec + scale_u64(stage2, 0.35) + codec_act;
        s1_peak.max(s2_peak).max(codec_peak)
    } else {
        let s2_non_kv_gib = match tier.as_str() {
            "bf16" => 0.14,
            "q8" => 0.32,
            _ => 0.29,
        };
        let s2_non_kv = (s2_non_kv_gib * BYTES_PER_GIB as f64).ceil() as u64;
        let s1_peak = stage1 + kv1 + ws1 + scale_u64(kv1 + ws1, 0.05);
        let s2_peak = stage2 + kv2 + ws2 + scale_u64(kv2 + ws2, 0.05) + s2_non_kv;
        s1_peak.max(s2_peak).max(codec)
    };

    MinimumResolution::Resolved(ComputedMinimum {
        job_kind: MinimumJobKind::Audio,
        model_id,
        tier,
        backend: backend_key.to_owned(),
        domain,
        minimum_bytes: floor_bytes,
        basis: EvidenceBasis::Floor,
        source_anchor_id: None,
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: MemoryStrategyParameters::default(),
    })
}

/// Canonical snake_case audio-anchor mode key for a [`crate::yue2_score::jobs::Yue2JobKind`]
/// (`SW-7423`). Shared between pre-guard minimum computation and post-guard `yue2_admission::check`.
pub const fn yue2_anchor_mode(kind: crate::yue2_score::jobs::Yue2JobKind) -> &'static str {
    use crate::yue2_score::jobs::Yue2JobKind;
    match kind {
        Yue2JobKind::Create => "create",
        Yue2JobKind::Plan => "plan",
        Yue2JobKind::FromPlan => "from_plan",
        Yue2JobKind::Cover => "cover",
        Yue2JobKind::RenderVersion => "render_version",
        Yue2JobKind::Decode => "decode",
        Yue2JobKind::Transcribe => "transcribe",
    }
}

fn compute_yue2_minimum(
    payload: &JsonObject,
    yue2_block: &Value,
    backend_key: &str,
    anchor_backend: AnchorBackend,
    store: Option<&MemoryAnchorStore>,
) -> MinimumResolution {
    use crate::yue2_score::jobs::{
        ComputePolicy, ComputePrecision, Planning, Yue2JobKind, Yue2JobSpec, ABC_TOKEN_DEFAULTS,
        CONTEXT_TOKENS, MODEL_ID, SEMANTIC_TOKEN_DEFAULTS, TRANSCRIPTION_WINDOW_SECONDS,
    };

    let Ok(spec) = serde_json::from_value::<Yue2JobSpec>(yue2_block.clone()) else {
        return MinimumResolution::None {
            job_kind: Some(MinimumJobKind::Audio),
            reason: "yue2 payload block could not be parsed".to_owned(),
        };
    };

    // Case A: SheetSage2 + MERT-v2-FullSong transcription (`kind == "transcribe"`).
    if spec.kind == Yue2JobKind::Transcribe {
        let model_id = "yue2_transcription".to_owned();
        let tier = "f32".to_owned();
        let domain = if anchor_backend == AnchorBackend::Mlx {
            BudgetDomain::UnifiedMemory
        } else {
            BudgetDomain::HostRam
        };
        let reserve_rule = if anchor_backend == AnchorBackend::Mlx {
            MinimumReserveRule::BackendDefault
        } else {
            MinimumReserveRule::IncludedInMinimum
        };
        let window_secs = spec
            .transcription
            .and_then(|t| t.max_seconds)
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(|s| s.clamp(1.0, TRANSCRIPTION_WINDOW_SECONDS).ceil() as u64)
            .unwrap_or(TRANSCRIPTION_WINDOW_SECONDS as u64);
        let tokens = window_secs.saturating_mul(25); // MERT-v2 25 Hz frames/s.

        if let Some(store) = store {
            let anchors = store.audio_anchors_for(&AudioAnchorKey::new(
                &model_id,
                anchor_backend,
                &tier,
                Some("transcribe"),
            ));
            if let Some(opt) = anchors.optimized {
                let req = OptimizedAudioScaleRequest::new(tokens);
                if let Some(min_bytes) = opt.scale_optimized_peak(&req) {
                    let basis = if tokens == opt.anchor_tokens {
                        EvidenceBasis::Measured
                    } else {
                        EvidenceBasis::AnchorDerived
                    };
                    return MinimumResolution::Resolved(ComputedMinimum {
                        job_kind: MinimumJobKind::Audio,
                        model_id,
                        tier,
                        backend: backend_key.to_owned(),
                        domain,
                        minimum_bytes: min_bytes,
                        basis,
                        source_anchor_id: Some(opt.id.clone()),
                        reserve_rule,
                        exact_replay_pinned: false,
                        unpriced_overlay: false,

                        optimized_strategy: MemoryStrategy::Resident,
                        optimized_parameters: MemoryStrategyParameters::default(),
                    });
                }
            }
        }

        // Catalog-only transcription floor: SheetSage2 + MERT-v2 weights + 1-window activations
        // (exact mirror of `yue2_admission::transcription_terms`).
        let weights = yue2_transcriber_catalog_bytes(payload.get("modelManifestEntry"));
        let frames = tokens;
        let encoder = 3u64
            .saturating_mul(16)
            .saturating_mul(512u64.min(frames))
            .saturating_mul(frames)
            .saturating_mul(4)
            .saturating_add((4 * 1024 + 4 * 4096) * frames * 4);
        let floor_bytes = weights.saturating_add(encoder);

        return MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::Audio,
            model_id,
            tier,
            backend: backend_key.to_owned(),
            domain,
            minimum_bytes: floor_bytes,
            basis: EvidenceBasis::Floor,
            source_anchor_id: None,
            reserve_rule,
            exact_replay_pinned: false,
            unpriced_overlay: false,

            optimized_strategy: MemoryStrategy::Resident,
            optimized_parameters: MemoryStrategyParameters::default(),
        });
    }

    // Case B: YuE2 song synthesis / plan / cover / decode.
    let model_id = MODEL_ID.to_owned();
    let tier = spec
        .tier
        .map(|t| t.as_str().to_owned())
        .unwrap_or_else(|| "bf16".to_owned());
    let mode = yue2_anchor_mode(spec.kind);
    let domain = if anchor_backend == AnchorBackend::Mlx {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let context = u64::from(CONTEXT_TOKENS);
    let prompt_bytes = 256u64
        + spec.style.as_deref().map_or(0, str::len) as u64
        + spec.lyrics.as_deref().map_or(0, str::len) as u64;
    let abc_max = spec
        .score_sampling
        .and_then(|s| s.max_tokens)
        .map(u64::from)
        .unwrap_or_else(|| u64::from(ABC_TOKEN_DEFAULTS.1));
    let sem_max = spec
        .semantic_sampling
        .and_then(|s| s.max_tokens)
        .map(u64::from)
        .unwrap_or_else(|| u64::from(SEMANTIC_TOKEN_DEFAULTS.1));
    let planning_off = spec.planning == Some(Planning::Off) && spec.cover.is_none();
    let supplied_score_bytes = spec
        .score
        .as_deref()
        .or_else(|| spec.cover.as_ref().and_then(|c| c.score.as_deref()))
        .map_or(0, str::len) as u64;
    let guidance = spec.cfg_scale.unwrap_or(
        if planning_off || matches!(spec.kind, Yue2JobKind::FromPlan) {
            1.01
        } else {
            1.0
        },
    );
    let cfg = guidance != 1.0;
    let tokens = match spec.kind {
        Yue2JobKind::Plan => prompt_bytes.saturating_add(abc_max).min(context),
        Yue2JobKind::Decode => sem_max.min(context),
        _ => {
            let abc_part = if planning_off {
                0
            } else if supplied_score_bytes > 0 {
                supplied_score_bytes
            } else {
                abc_max
            };
            prompt_bytes
                .saturating_add(abc_part)
                .saturating_add(sem_max)
                .min(context)
        }
    }
    .max(1);

    // 1. Measured optimized audio anchor if present (`E1`, `E2`, `E7`).
    if let Some(store) = store {
        let anchors = store.audio_anchors_for(&AudioAnchorKey::new(
            &model_id,
            anchor_backend,
            &tier,
            Some(mode),
        ));
        if let Some(opt) = anchors.optimized {
            let batch = if cfg && !matches!(spec.kind, Yue2JobKind::Plan | Yue2JobKind::Decode) {
                2
            } else {
                1
            };
            let req = OptimizedAudioScaleRequest::new(tokens).with_batch(batch);
            if let Some(min_bytes) = opt.scale_optimized_peak(&req) {
                let basis = if tokens == opt.anchor_tokens && batch == 1 && opt.mode == mode {
                    EvidenceBasis::Measured
                } else {
                    EvidenceBasis::AnchorDerived
                };
                return MinimumResolution::Resolved(ComputedMinimum {
                    job_kind: MinimumJobKind::Audio,
                    model_id,
                    tier,
                    backend: backend_key.to_owned(),
                    domain,
                    minimum_bytes: min_bytes,
                    basis,
                    source_anchor_id: Some(opt.id.clone()),
                    reserve_rule: MinimumReserveRule::BackendDefault,
                    exact_replay_pinned: false,
                    unpriced_overlay: false,

                    optimized_strategy: MemoryStrategy::Resident,
                    optimized_parameters: MemoryStrategyParameters::default(),
                });
            }
        }
    }

    // 2. Catalog-only YuE2 optimized-composition floor (matches `yue2_admission::estimate` at
    //    tightest equivalent controls: smallest NAR attention chunk, AR offload on CUDA, 1-frame
    //    decode tile when free).
    let fp32 = spec.compute_policy == Some(ComputePolicy::Fp32)
        || spec.precision == Some(ComputePrecision::Fp32);
    let dense_bytes: u64 = if fp32 { 4 } else { 2 };
    let weights_bytes = match (tier.as_str(), fp32) {
        ("q4", false) => 2_658_814_800u64,
        ("q4", true) => 3_800_000_000u64,
        ("q8", false) => 4_259_655_808u64,
        ("q8", true) => 5_400_000_000u64,
        (_, true) => 14_522_736_896u64,
        (_, false) => 7_264_046_963u64,
    };
    let kv_bytes = |pos: u64| -> u64 { 28u64 * 2 * 8 * 128 * pos.min(context) * dense_bytes };
    let metal_kv_pad = |pos: u64| -> u64 {
        let tensor = 8u64 * 128 * pos.min(context) * dense_bytes;
        28u64 * 2 * (tensor.next_power_of_two() - tensor)
    };
    let ar_ws = |pos: u64| -> u64 {
        3u64 * 16 * 256u64 * pos.min(context) * dense_bytes
            + 3 * 512 * 6144 * dense_bytes
            + 4 * 512 * 2048 * dense_bytes
            + 4 * 184_704 * 4
    };
    let ggml_transient = |rows: u64| -> u64 {
        if tier == "bf16" {
            0
        } else {
            rows * (2048 + 6144) * 4
        }
    };
    let branches: u64 = if cfg && !matches!(spec.kind, Yue2JobKind::Plan | Yue2JobKind::Decode) {
        2
    } else {
        1
    };
    let mut semantic_peak = weights_bytes
        .saturating_add(branches.saturating_mul(kv_bytes(tokens)))
        .saturating_add(ar_ws(tokens))
        .saturating_add(ggml_transient(512u64.min(tokens)));
    if anchor_backend == AnchorBackend::Mlx {
        semantic_peak = semantic_peak.saturating_add(branches.saturating_mul(metal_kv_pad(tokens)));
    }
    let load_peak = if anchor_backend == AnchorBackend::Candle && fp32 {
        weights_bytes.saturating_add(BYTES_PER_GIB)
    } else {
        weights_bytes
    };
    // Decode peak at 1-frame tile core (optimized composition): weights + 1 GiB decode reserve +
    // tile activation (min(33, song_frames) * 28 MiB) + waveform.
    let decode_peak = if matches!(spec.kind, Yue2JobKind::Plan) {
        0
    } else {
        let song_frames = sem_max.min(context).max(1);
        let tile_frames = 33u64.min(song_frames);
        let waveform = song_frames * (3 * 1920 * 2 * 4 + 64 * 4);
        weights_bytes
            .saturating_add(BYTES_PER_GIB)
            .saturating_add(tile_frames * (28 << 20))
            .saturating_add(waveform)
    };
    let mut floor_bytes = semantic_peak.max(load_peak).max(decode_peak);
    if anchor_backend == AnchorBackend::Mlx {
        // Metal process/allocator reserve (`METAL_PROCESS_RESERVE_BYTES` = 2.25 GiB) + optional
        // explicit-FP32 Metal MoT allowance (3 GiB).
        floor_bytes = floor_bytes.saturating_add(9 << 28);
        if fp32 {
            floor_bytes = floor_bytes.saturating_add(3 * BYTES_PER_GIB);
        }
    }

    MinimumResolution::Resolved(ComputedMinimum {
        job_kind: MinimumJobKind::Audio,
        model_id,
        tier,
        backend: backend_key.to_owned(),
        domain,
        minimum_bytes: floor_bytes,
        basis: EvidenceBasis::Floor,
        source_anchor_id: None,
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: MemoryStrategyParameters::default(),
    })
}

fn yue2_transcriber_catalog_bytes(manifest: Option<&Value>) -> u64 {
    const PINNED_SHEETSAGE2_AND_MERT_BYTES: u64 = 228_772_419 + 2_529_845_146;
    let Some(components) = manifest
        .and_then(|m| m.get("conditionalComponents"))
        .and_then(Value::as_array)
    else {
        return PINNED_SHEETSAGE2_AND_MERT_BYTES;
    };
    let sum: u64 = components
        .iter()
        .filter(|c| {
            matches!(
                c.get("componentId").and_then(Value::as_str),
                Some("yue2_sheetsage2" | "yue2_mert_v2_fullsong")
            )
        })
        .filter_map(|c| c.get("estimatedSizeBytes").and_then(Value::as_u64))
        .sum();
    if sum > 0 {
        sum
    } else {
        PINNED_SHEETSAGE2_AND_MERT_BYTES
    }
}

/// Remaining model-job [`MinimumProvider`] (`SW-7423` / `MMA-7`, `E3`, `E5`, `D9 a`).
///
/// Covers:
/// - RefMod (`RefModCreate`, `RefModBatchCreate`): MiniMax-H3 video VAE encoder minimum.
/// - SAM3 segmentation (`ImageSegment`, `DatasetSubjectMask`): SAM3 checkpoint minimum.
/// - Dataset upscale (`DatasetUpscale`): Real-ESRGAN ONNX tiled minimum.
/// - Model convert (`ModelConvert`, `D9 a`): host-memory minimum on [`BudgetDomain::HostRam`].
pub struct OtherModelMinimumProvider;

impl MinimumProvider for OtherModelMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::OtherModel
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        match ctx.job_type {
            JobType::RefModCreate | JobType::RefModBatchCreate => {
                Some(compute_refmod_minimum(ctx.backend, ctx.store))
            }
            JobType::ImageSegment | JobType::DatasetSubjectMask => {
                Some(compute_sam3_minimum(ctx.backend, ctx.store))
            }
            JobType::DatasetUpscale => Some(compute_dataset_upscale_minimum(
                ctx.payload,
                ctx.backend,
                ctx.store,
            )),
            JobType::ModelConvert => Some(compute_model_convert_minimum(ctx.payload, ctx.backend)),
            _ => None,
        }
    }
}

fn compute_refmod_minimum(backend: &str, store: Option<&MemoryAnchorStore>) -> MinimumResolution {
    // MiniMax-H3 video VAE BF16 weights (`2_336_975_375` B) + 384 MiB tiled encode workspace.
    const REFMOD_VAE_FLOOR_BYTES: u64 = 2_336_975_375 + (384 << 20);
    let Some(backend_key) = normalize_backend(backend) else {
        return MinimumResolution::None {
            job_kind: Some(MinimumJobKind::OtherModel),
            reason: format!("unsupported backend {backend}"),
        };
    };
    let anchor_backend = if backend_key == "mlx" {
        AnchorBackend::Mlx
    } else {
        AnchorBackend::Candle
    };
    let domain = if anchor_backend == AnchorBackend::Mlx {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    if let Some(opt) = store.and_then(|s| {
        s.optimized_anchor_for(&ModelQuantKey::image(
            "minimax_h3_refmod",
            anchor_backend,
            "fp16",
        ))
    }) {
        let peak = opt
            .phase_active_peak_bytes
            .conditioning
            .max(opt.phase_active_peak_bytes.denoise)
            .max(opt.phase_active_peak_bytes.decode);
        return MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::OtherModel,
            model_id: "minimax_h3_refmod".to_owned(),
            tier: "fp16".to_owned(),
            backend: backend_key.to_owned(),
            domain,
            minimum_bytes: peak,
            basis: EvidenceBasis::Measured,
            source_anchor_id: Some(opt.id.clone()),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: false,
            unpriced_overlay: false,

            optimized_strategy: MemoryStrategy::Resident,
            optimized_parameters: MemoryStrategyParameters::default(),
        });
    }
    MinimumResolution::Resolved(ComputedMinimum {
        job_kind: MinimumJobKind::OtherModel,
        model_id: "minimax_h3_refmod".to_owned(),
        tier: "fp16".to_owned(),
        backend: backend_key.to_owned(),
        domain,
        minimum_bytes: REFMOD_VAE_FLOOR_BYTES,
        basis: EvidenceBasis::Floor,
        source_anchor_id: None,
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: MemoryStrategyParameters::default(),
    })
}

fn compute_sam3_minimum(backend: &str, store: Option<&MemoryAnchorStore>) -> MinimumResolution {
    // MLX quantizes SAM3 to Q8 (~0.9 GB weights + parse/ViT 1008^2 working set -> 2 GiB floor).
    // Candle runs dense F32 (`model.safetensors` 3.44 GB + ViT 1008^2 working set -> 4 GiB floor).
    const SAM3_MLX_Q8_FLOOR_BYTES: u64 = 2 * BYTES_PER_GIB;
    const SAM3_CANDLE_F32_FLOOR_BYTES: u64 = 4 * BYTES_PER_GIB;
    let Some(backend_key) = normalize_backend(backend) else {
        return MinimumResolution::None {
            job_kind: Some(MinimumJobKind::OtherModel),
            reason: format!("unsupported backend {backend}"),
        };
    };
    let (anchor_backend, domain, tier, floor_bytes) = if backend_key == "mlx" {
        (
            AnchorBackend::Mlx,
            BudgetDomain::UnifiedMemory,
            "q8",
            SAM3_MLX_Q8_FLOOR_BYTES,
        )
    } else {
        (
            AnchorBackend::Candle,
            BudgetDomain::DeviceVram,
            "f32",
            SAM3_CANDLE_F32_FLOOR_BYTES,
        )
    };
    if let Some(opt) = store.and_then(|s| {
        s.optimized_anchor_for(&ModelQuantKey::image(
            "sam3_person_segment",
            anchor_backend,
            tier,
        ))
    }) {
        let peak = opt
            .phase_active_peak_bytes
            .conditioning
            .max(opt.phase_active_peak_bytes.denoise)
            .max(opt.phase_active_peak_bytes.decode);
        return MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::OtherModel,
            model_id: "sam3_person_segment".to_owned(),
            tier: tier.to_owned(),
            backend: backend_key.to_owned(),
            domain,
            minimum_bytes: peak,
            basis: EvidenceBasis::Measured,
            source_anchor_id: Some(opt.id.clone()),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: false,
            unpriced_overlay: false,

            optimized_strategy: MemoryStrategy::Resident,
            optimized_parameters: MemoryStrategyParameters::default(),
        });
    }
    MinimumResolution::Resolved(ComputedMinimum {
        job_kind: MinimumJobKind::OtherModel,
        model_id: "sam3_person_segment".to_owned(),
        tier: tier.to_owned(),
        backend: backend_key.to_owned(),
        domain,
        minimum_bytes: floor_bytes,
        basis: EvidenceBasis::Floor,
        source_anchor_id: None,
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: MemoryStrategyParameters::default(),
    })
}

fn compute_dataset_upscale_minimum(
    payload: &JsonObject,
    backend: &str,
    store: Option<&MemoryAnchorStore>,
) -> MinimumResolution {
    const REAL_ESRGAN_X2_FLOOR_BYTES: u64 = 512 << 20;
    const REAL_ESRGAN_X4_FLOOR_BYTES: u64 = BYTES_PER_GIB;
    let Some(backend_key) = normalize_backend(backend) else {
        return MinimumResolution::None {
            job_kind: Some(MinimumJobKind::OtherModel),
            reason: format!("unsupported backend {backend}"),
        };
    };
    let anchor_backend = if backend_key == "mlx" {
        AnchorBackend::Mlx
    } else {
        AnchorBackend::Candle
    };
    let domain = if anchor_backend == AnchorBackend::Mlx {
        BudgetDomain::UnifiedMemory
    } else {
        BudgetDomain::DeviceVram
    };
    let factor = payload.get("factor").and_then(Value::as_u64).unwrap_or(2);
    let (tier, floor_bytes) = if factor == 4 {
        ("x4", REAL_ESRGAN_X4_FLOOR_BYTES)
    } else {
        ("x2", REAL_ESRGAN_X2_FLOOR_BYTES)
    };
    if let Some(opt) = store.and_then(|s| {
        s.optimized_anchor_for(&ModelQuantKey::image("real_esrgan", anchor_backend, tier))
    }) {
        let peak = opt
            .phase_active_peak_bytes
            .conditioning
            .max(opt.phase_active_peak_bytes.denoise)
            .max(opt.phase_active_peak_bytes.decode);
        return MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::OtherModel,
            model_id: "real_esrgan".to_owned(),
            tier: tier.to_owned(),
            backend: backend_key.to_owned(),
            domain,
            minimum_bytes: peak,
            basis: EvidenceBasis::Measured,
            source_anchor_id: Some(opt.id.clone()),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: false,
            unpriced_overlay: false,

            optimized_strategy: MemoryStrategy::Resident,
            optimized_parameters: MemoryStrategyParameters::default(),
        });
    }
    MinimumResolution::Resolved(ComputedMinimum {
        job_kind: MinimumJobKind::OtherModel,
        model_id: "real_esrgan".to_owned(),
        tier: tier.to_owned(),
        backend: backend_key.to_owned(),
        domain,
        minimum_bytes: floor_bytes,
        basis: EvidenceBasis::Floor,
        source_anchor_id: None,
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: MemoryStrategyParameters::default(),
    })
}

fn compute_model_convert_minimum(payload: &JsonObject, backend: &str) -> MinimumResolution {
    let model_id = extract_image_model_id(payload).unwrap_or_else(|| "model_convert".to_owned());
    let converter = payload
        .get("converter")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let quantize_bits = payload.get("quantizeBits").and_then(Value::as_u64);
    let backend_label = normalize_backend(backend).unwrap_or("host");

    let (tier, floor_bytes) = match converter {
        "ltx_video" => {
            let bits = quantize_bits.unwrap_or(4);
            if bits >= 16 {
                ("bf16".to_owned(), 48 * BYTES_PER_GIB)
            } else if bits >= 8 {
                ("q8".to_owned(), 32 * BYTES_PER_GIB)
            } else {
                ("q4".to_owned(), 24 * BYTES_PER_GIB)
            }
        }
        "flux2_dev_quant" => {
            let bits = quantize_bits.unwrap_or(4);
            (format!("q{bits}"), 35 * BYTES_PER_GIB)
        }
        "flux2_klein_diffusers" => ("bf16".to_owned(), 20 * BYTES_PER_GIB),
        "sd3_5_large_quant" | "sd3_5_large_turbo_quant" => {
            let bits = quantize_bits.unwrap_or(8);
            (format!("q{bits}"), 16 * BYTES_PER_GIB)
        }
        "sd3_5_medium_quant" => {
            let bits = quantize_bits.unwrap_or(8);
            (format!("q{bits}"), 6 * BYTES_PER_GIB)
        }
        "anima_quant" => ("matrix".to_owned(), 6 * BYTES_PER_GIB),
        "supra2_img" => ("bf16".to_owned(), 4 * BYTES_PER_GIB),
        _ => {
            // Fall back to manifest download size if supplied, else abstain (D3).
            let manifest_size = payload
                .get("modelManifestEntry")
                .and_then(|e| e.get("downloads"))
                .and_then(Value::as_array)
                .and_then(|arr| {
                    arr.iter()
                        .filter(|d| d.get("coRequisite").and_then(Value::as_bool) != Some(true))
                        .filter_map(|d| d.get("estimatedSizeBytes").and_then(Value::as_u64))
                        .max()
                })
                .filter(|&b| b > 0);
            let Some(bytes) = manifest_size else {
                return MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::OtherModel),
                    reason: format!(
                        "no host-memory convert minimum declared for {model_id} (converter={converter:?})"
                    ),
                };
            };
            let tier = quantize_bits
                .map(|b| format!("q{b}"))
                .unwrap_or_else(|| "host".to_owned());
            (tier, bytes)
        }
    };

    MinimumResolution::Resolved(ComputedMinimum {
        job_kind: MinimumJobKind::OtherModel,
        model_id,
        tier,
        backend: backend_label.to_owned(),
        domain: BudgetDomain::HostRam,
        minimum_bytes: floor_bytes,
        basis: EvidenceBasis::Floor,
        source_anchor_id: None,
        reserve_rule: MinimumReserveRule::IncludedInMinimum,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: MemoryStrategyParameters::default(),
    })
}

/// Whether today's refusal rule for a lane can evaluate from catalog data alone before the source
/// guard (`E3`, `D12`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreGuardRefusalEligibility {
    /// Today's refusal rule reads only catalog data and can refuse before the source guard
    /// (e.g. Iris training, Qwen3.8 describer, Loop, SenseNova).
    CatalogOnly,
    /// Today's refusal rule reads model files, installed tiers, or a loaded model — or the lane
    /// has no refusal today — so pre-guard warns only and defers refusal to today's point (`D8`,
    /// `D12`).
    DeferredToLane,
}

/// Outcome of evaluating today's exact refusal rule (`D8`, `E3`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum LegacyRefusalVerdict {
    Refuse(AdmissionRefusal),
    Allow,
}

/// Inputs passed to a [`RefusalRuleProvider`] when the live budget is below the computed minimum.
pub struct RefusalRuleContext<'a> {
    pub job_type: &'a JobType,
    pub payload: &'a JsonObject,
    pub minimum: &'a ComputedMinimum,
    /// Effective live budget bytes (free + reclaimable - reserve) in `minimum.domain`, or `None`
    /// when the live budget probe was unavailable.
    pub live_budget_bytes: Option<u64>,
    /// Total host capacity bytes in `minimum.domain` (used by rules such as Iris training whose
    /// legacy table compares total capacity minus reserve), or `None` when probe was unavailable.
    pub total_capacity_bytes: Option<u64>,
    pub reserve_bytes: u64,
    pub visible_devices: u64,
}

/// Provider encapsulating one lane's exact "today's refusal rule" (`SW-7417`, `D8`, `E3`, `E10`).
pub trait RefusalRuleProvider: Send + Sync {
    fn lane_id(&self) -> &'static str;

    /// Classify whether this provider handles `(job_type, payload)` and whether today's rule can
    /// execute before the source guard.
    fn eligibility(
        &self,
        job_type: &JobType,
        payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility>;

    /// Evaluate today's exact refusal rule. Called only when `eligibility` returned
    /// `Some(PreGuardRefusalEligibility::CatalogOnly)`.
    fn evaluate_refusal(&self, ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict;
}

/// Outcome of the worker pre-source-guard minimum check (`E3`, `E5`, `D3`, `D8`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum PreGuardDecision {
    /// No minimum or unavailable probe on a non-refusing lane (`D3`): proceed with no warning.
    Abstain { reason: String },
    /// Live budget covers the minimum (`D4`): proceed with no warning.
    Fits {
        minimum: ComputedMinimum,
        live_budget_bytes: u64,
    },
    /// Live budget is below the minimum, but today's refusal rule either admits the request or
    /// runs after files/load (`D8`, `D12`, `E5`): proceed with the warning recorded on the job.
    Warn {
        minimum: ComputedMinimum,
        warning: MemoryWarning,
    },
    /// Live budget is below the minimum AND today's catalog-only refusal rule refuses (`E3`):
    /// refuse immediately before the source guard, downloader, or evictor ever runs.
    Refuse {
        minimum: ComputedMinimum,
        refusal: AdmissionRefusal,
    },
}

/// Evaluate the worker pre-source-guard minimum check (`SW-7417`, `E3`, `E5`, `E7`).
///
/// Never reads model files, never evicts cached models, and never consults loader-closure
/// currency.
pub fn evaluate_pre_guard_minimum(
    ctx: &MinimumLookupContext<'_>,
    minimum_registry: &MinimumRegistry,
    refusal_providers: &[&dyn RefusalRuleProvider],
    budget: &dyn BackendBudget,
) -> PreGuardDecision {
    let minimum = match minimum_registry.compute(ctx) {
        MinimumResolution::Resolved(min) => min,
        MinimumResolution::None { reason, .. } => {
            return PreGuardDecision::Abstain { reason };
        }
    };
    evaluate_pre_guard_with_minimum(ctx, minimum, refusal_providers, budget)
}

/// Evaluate the worker pre-source-guard check for an already-computed [`ComputedMinimum`].
///
/// Allows async callers (such as `utility_dispatch`) to compute the catalog-only minimum first and
/// skip expensive GPU/unified-memory probes altogether for unrouted jobs.
pub fn evaluate_pre_guard_with_minimum(
    ctx: &MinimumLookupContext<'_>,
    minimum: ComputedMinimum,
    refusal_providers: &[&dyn RefusalRuleProvider],
    budget: &dyn BackendBudget,
) -> PreGuardDecision {
    let matching_provider = refusal_providers.iter().find_map(|provider| {
        provider
            .eligibility(ctx.job_type, ctx.payload)
            .map(|eligibility| (*provider, eligibility))
    });

    let snapshot = match budget.probe(AdmissionPhase::Plan, &minimum.model_id) {
        Ok(snapshot) => snapshot,
        Err(unavailable) => {
            if let Some((provider, PreGuardRefusalEligibility::CatalogOnly)) = matching_provider {
                let refusal_ctx = RefusalRuleContext {
                    job_type: ctx.job_type,
                    payload: ctx.payload,
                    minimum: &minimum,
                    live_budget_bytes: None,
                    total_capacity_bytes: None,
                    reserve_bytes: 0,
                    visible_devices: ctx.visible_devices,
                };
                if let LegacyRefusalVerdict::Refuse(refusal) =
                    provider.evaluate_refusal(&refusal_ctx)
                {
                    let refusal = enrich_minimum_refusal(refusal, &minimum, 0);
                    return PreGuardDecision::Refuse { minimum, refusal };
                }
            }
            return PreGuardDecision::Abstain {
                reason: format!("live budget probe unavailable: {unavailable}"),
            };
        }
    };

    let Some(domain_budget) = snapshot.domain(minimum.domain) else {
        return PreGuardDecision::Abstain {
            reason: format!("budget snapshot omits domain {}", minimum.domain.as_key()),
        };
    };

    let effective_reserve_bytes = minimum
        .reserve_rule
        .resolve_reserve_bytes(domain_budget.reserve_bytes);
    let adjusted_domain = DomainBudget::new(
        minimum.domain,
        domain_budget.total_bytes,
        domain_budget.committed_bytes,
        domain_budget.reclaimable_bytes,
        effective_reserve_bytes,
    );
    let live_budget_bytes = adjusted_domain.effective_bytes();
    if live_budget_bytes >= minimum.minimum_bytes {
        return PreGuardDecision::Fits {
            minimum,
            live_budget_bytes,
        };
    }

    // Live budget is strictly below minimum.
    // Under D8 + E3, refuse here ONLY when today's catalog-only refusal rule refuses on the exact
    // same inputs (and never switch or early-refuse an exact-replay pinned request).
    if !minimum.exact_replay_pinned {
        if let Some((provider, PreGuardRefusalEligibility::CatalogOnly)) = matching_provider {
            let refusal_ctx = RefusalRuleContext {
                job_type: ctx.job_type,
                payload: ctx.payload,
                minimum: &minimum,
                live_budget_bytes: Some(live_budget_bytes),
                total_capacity_bytes: Some(domain_budget.total_bytes),
                reserve_bytes: effective_reserve_bytes,
                visible_devices: ctx.visible_devices,
            };
            if let LegacyRefusalVerdict::Refuse(refusal) = provider.evaluate_refusal(&refusal_ctx) {
                let refusal = enrich_minimum_refusal(refusal, &minimum, live_budget_bytes);
                return PreGuardDecision::Refuse { minimum, refusal };
            }
        }
    }

    let warning = MemoryWarning::below_minimum(
        Some(minimum.model_id.clone()),
        Some(minimum.tier.clone()),
        Some(minimum.backend.clone()),
        minimum.domain,
        minimum.minimum_bytes,
        minimum.basis,
        live_budget_bytes,
        MemoryWarningPhase::Claim,
    );
    PreGuardDecision::Warn { minimum, warning }
}

fn enrich_minimum_refusal(
    refusal: AdmissionRefusal,
    minimum: &ComputedMinimum,
    budget_bytes: u64,
) -> AdmissionRefusal {
    let min_gib = minimum.minimum_bytes as f64 / (BYTES_PER_GIB as f64);
    let budget_gib = budget_bytes as f64 / (BYTES_PER_GIB as f64);
    let context_summary = format!(
        "[model={}, tier={}, backend={}, minimum={min_gib:.1} GiB ({} B), budget={budget_gib:.1} GiB ({budget_bytes} B), basis={}]",
        minimum.model_id,
        minimum.tier,
        minimum.backend,
        minimum.minimum_bytes,
        minimum.basis.as_key(),
    );
    let message = if refusal.message.contains("basis=") {
        refusal.message.clone()
    } else {
        format!("{} {context_summary}", refusal.message)
    };
    refusal.with_message(message).with_minimum_context(
        minimum.model_id.clone(),
        minimum.tier.clone(),
        minimum.backend.clone(),
        minimum.minimum_bytes,
        budget_bytes,
        minimum.basis,
    )
}

/// Host memory capacity used by the API submit-time check (`E4`).
///
/// Represents total device VRAM (Candle) or total unified memory (MLX), less the SW-F352 reserve
/// — never live free memory, so queued jobs behind an active run are not falsely warned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCapacity {
    pub domain: BudgetDomain,
    pub total_bytes: u64,
    pub reserve_bytes: u64,
}

impl HostCapacity {
    pub const fn new(domain: BudgetDomain, total_bytes: u64, reserve_bytes: u64) -> Self {
        Self {
            domain,
            total_bytes,
            reserve_bytes,
        }
    }

    pub const fn usable_bytes(self) -> u64 {
        self.total_bytes.saturating_sub(self.reserve_bytes)
    }
}

/// Outcome of the API submit-time minimum-vs-capacity check (`E4`, `D8`).
///
/// The API adds no new memory refusal: a request whose minimum exceeds capacity is accepted with
/// [`Self::Warn`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitCapacityDecision {
    NoWarning {
        reason: String,
    },
    Fits {
        minimum: ComputedMinimum,
        usable_capacity_bytes: u64,
    },
    Warn {
        minimum: ComputedMinimum,
        warning: MemoryWarning,
    },
}

impl SubmitCapacityDecision {
    pub fn warning(&self) -> Option<&MemoryWarning> {
        match self {
            Self::Warn { warning, .. } => Some(warning),
            _ => None,
        }
    }

    pub fn into_warning(self) -> Option<MemoryWarning> {
        match self {
            Self::Warn { warning, .. } => Some(warning),
            _ => None,
        }
    }
}

/// Evaluate the API submit-time minimum check against host capacity (`SW-7417`, `E4`, `D8`).
///
/// Called before `capture_portable_model_binding` with zero model-file reads. Never refuses.
pub fn evaluate_submit_capacity_minimum(
    ctx: &MinimumLookupContext<'_>,
    minimum_registry: &MinimumRegistry,
    capacity: Option<HostCapacity>,
) -> SubmitCapacityDecision {
    let minimum = match minimum_registry.compute(ctx) {
        MinimumResolution::Resolved(min) => min,
        MinimumResolution::None { reason, .. } => {
            return SubmitCapacityDecision::NoWarning { reason };
        }
    };
    evaluate_submit_capacity_with_minimum(minimum, capacity)
}

/// Evaluate the API submit-time check for an already-computed [`ComputedMinimum`].
pub fn evaluate_submit_capacity_with_minimum(
    minimum: ComputedMinimum,
    capacity: Option<HostCapacity>,
) -> SubmitCapacityDecision {
    let Some(capacity) = capacity else {
        return SubmitCapacityDecision::NoWarning {
            reason: "no compatible worker capacity known".to_owned(),
        };
    };
    if capacity.domain != minimum.domain {
        return SubmitCapacityDecision::NoWarning {
            reason: format!(
                "capacity domain {} does not match minimum domain {}",
                capacity.domain.as_key(),
                minimum.domain.as_key()
            ),
        };
    }
    let effective_reserve_bytes = minimum
        .reserve_rule
        .resolve_reserve_bytes(capacity.reserve_bytes);
    let usable_capacity_bytes = capacity.total_bytes.saturating_sub(effective_reserve_bytes);
    if minimum.minimum_bytes > usable_capacity_bytes {
        let warning = MemoryWarning::below_minimum(
            Some(minimum.model_id.clone()),
            Some(minimum.tier.clone()),
            Some(minimum.backend.clone()),
            minimum.domain,
            minimum.minimum_bytes,
            minimum.basis,
            usable_capacity_bytes,
            MemoryWarningPhase::Submit,
        );
        SubmitCapacityDecision::Warn { minimum, warning }
    } else {
        SubmitCapacityDecision::Fits {
            minimum,
            usable_capacity_bytes,
        }
    }
}

fn normalize_backend(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mlx" | "mps" => Some("mlx"),
        "candle" | "cuda" => Some("candle"),
        _ => None,
    }
}

fn extract_image_model_id_for_job_type(job_type: &JobType, payload: &JsonObject) -> Option<String> {
    if let Some(id) = extract_image_model_id(payload) {
        return Some(id);
    }
    match job_type {
        JobType::ImageUpscale => {
            let engine = payload
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if crate::kandinsky_imagesr::is_kandinsky_imagesr_engine(engine) {
                Some(crate::kandinsky_imagesr::KANDINSKY_IMAGESR_MODEL_ID.to_owned())
            } else {
                Some("iris_3b_restore".to_owned())
            }
        }
        JobType::ImageDepth => Some("iris_3b_depth".to_owned()),
        JobType::ImageDlss5 => Some("dlss5".to_owned()),
        _ => None,
    }
}

fn extract_image_model_id(payload: &JsonObject) -> Option<String> {
    for key in ["model", "modelId"] {
        if let Some(id) = payload
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(id.to_owned());
        }
    }
    payload
        .get("modelManifestEntry")
        .and_then(|entry| entry.get("id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Extract an imported checkpoint's declared family string from payload/manifest metadata with
/// zero file reads (`E2`).
pub fn extract_imported_checkpoint_family(payload: &JsonObject) -> Option<String> {
    let entry_val = payload.get("modelManifestEntry");
    let candidate = entry_val
        .and_then(|e| e.get("family"))
        .or_else(|| entry_val.and_then(|e| e.get("modelFamily")))
        .or_else(|| entry_val.and_then(|e| e.pointer("/importPlan/summary/family")))
        .or_else(|| entry_val.and_then(|e| e.pointer("/importPlan/family")))
        .or_else(|| payload.get("family"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    candidate.map(str::to_owned)
}

/// Extract an imported checkpoint's recorded weight bytes from its import record / manifest entry
/// with zero file reads (`E2`).
pub fn extract_imported_checkpoint_weight_bytes(payload: &JsonObject) -> Option<u64> {
    let entry_val = payload.get("modelManifestEntry");
    let candidates = [
        entry_val.and_then(|e| e.pointer("/importPlan/summary/sizeBytes")),
        entry_val.and_then(|e| e.pointer("/importPlan/sizeBytes")),
        entry_val.and_then(|e| e.get("sizeBytes")),
        entry_val.and_then(|e| e.get("weightBytes")),
        payload.get("importRecord").and_then(|r| r.get("sizeBytes")),
        payload
            .get("importRecord")
            .and_then(|r| r.get("weightBytes")),
        payload.get("sizeBytes"),
        payload.get("weightBytes"),
    ];
    for value in candidates.into_iter().flatten() {
        if let Some(bytes) = value.as_u64().filter(|&b| b > 0) {
            return Some(bytes);
        }
    }
    None
}

/// Return true when an imported checkpoint record explicitly declares a transformer/DiT-only
/// artifact rather than a fused full-model checkpoint (such as SDXL).
pub fn is_imported_checkpoint_transformer_only(payload: &JsonObject) -> bool {
    let entry_val = payload.get("modelManifestEntry");
    if let Some(shape) = entry_val
        .and_then(|e| e.get("importSourceShape"))
        .and_then(Value::as_str)
        .map(str::trim)
    {
        if matches!(
            shape.to_ascii_lowercase().as_str(),
            "transformer"
                | "transformer_file"
                | "transformer_directory"
                | "dit"
                | "unet"
                | "diffusion_model"
        ) {
            return true;
        }
        if matches!(
            shape.to_ascii_lowercase().as_str(),
            "checkpoint" | "fused" | "fused_checkpoint" | "complete" | "comfy_ui_tree"
        ) {
            return false;
        }
    }
    if let Some(roles) = entry_val
        .and_then(|e| e.pointer("/importPlan/summary/layerRoles"))
        .and_then(Value::as_array)
    {
        if !roles.is_empty()
            && roles.iter().all(|role| {
                role.as_str().is_some_and(|r| {
                    matches!(
                        r.trim().to_ascii_lowercase().as_str(),
                        "transformer" | "dit" | "unet" | "diffusion_model"
                    )
                })
            })
        {
            return true;
        }
    }
    false
}

fn infer_imported_checkpoint_tier(payload: &JsonObject) -> Option<String> {
    let entry = payload.get("modelManifestEntry").and_then(Value::as_object);
    let raw_quant = entry
        .and_then(|e| {
            e.get("importQuantFormat")
                .or_else(|| e.get("quant"))
                .or_else(|| e.get("sourcePrecision"))
        })
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    match raw_quant.as_deref() {
        Some("q4" | "int4" | "nf4" | "nvfp4" | "fp4") => Some("q4".to_owned()),
        Some(q) if q.starts_with("q8") || q.starts_with("fp8") || q.starts_with("int8") => {
            Some("q8".to_owned())
        }
        Some("bf16" | "fp16" | "f16" | "fp32" | "f32") => Some("bf16".to_owned()),
        _ => {
            let is_imported = entry.is_some_and(|e| {
                e.contains_key("importPlan")
                    || e.contains_key("importSourceShape")
                    || e.contains_key("family")
                    || e.contains_key("modelFamily")
            });
            is_imported.then(|| "bf16".to_owned())
        }
    }
}

fn extract_image_tier_for_job_type(
    job_type: &JobType,
    payload: &JsonObject,
    has_imported_family: bool,
) -> Option<String> {
    if let Some(tier) = extract_image_tier(payload) {
        return Some(tier);
    }
    if has_imported_family {
        if let Some(tier) = infer_imported_checkpoint_tier(payload) {
            return Some(tier);
        }
    }
    match job_type {
        JobType::ImageUpscale => {
            let engine = payload
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if crate::kandinsky_imagesr::is_kandinsky_imagesr_engine(engine) {
                Some("bf16".to_owned())
            } else {
                Some("fp16".to_owned())
            }
        }
        JobType::ImageDepth => Some("fp16".to_owned()),
        JobType::ImageDlss5 => Some("native".to_owned()),
        JobType::VectorGenerate => Some("bf16".to_owned()),
        _ => None,
    }
}

fn extract_image_tier(payload: &JsonObject) -> Option<String> {
    let facts = RouteOptionFacts::from_payload_syntax(payload);
    let named_tier =
        valid_nonempty_str(&facts.quant_tier).or_else(|| valid_nonempty_str(&facts.quant));
    let bits = match facts.mlx_quantize {
        RouteField::Valid(bits) => Some(bits),
        _ => None,
    };

    if let Some(tier) = requested_runtime_variant_typed(facts.variant.as_deref(), named_tier, bits)
    {
        return Some(tier);
    }
    if let Some(entry) = payload.get("modelManifestEntry").and_then(Value::as_object) {
        if entry
            .get("mlx")
            .and_then(|mlx| mlx.get("standardTierLayout"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            if let Some(tier) = crate::image_request::declared_standard_image_default_tier(entry) {
                return Some(tier.to_owned());
            }
        }
    }
    // Fall back to the payload's catalog manifest entry default download variant (catalog-only,
    // zero file reads).
    let downloads = payload
        .get("modelManifestEntry")
        .and_then(|entry| entry.get("downloads"))
        .and_then(Value::as_array)?;
    downloads
        .iter()
        .find(|row| row.get("default").and_then(Value::as_bool) == Some(true))
        .or_else(|| {
            downloads
                .iter()
                .find(|row| row.get("coRequisite").and_then(Value::as_bool) != Some(true))
        })
        .and_then(|row| row.get("variant"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn extract_image_dimensions(payload: &JsonObject, model_id: &str) -> (u32, u32) {
    let width = payload
        .get("width")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let height = payload
        .get("height")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    if let (Some(w), Some(h)) = (width, height) {
        return (w, h);
    }
    if let Some(res) = payload
        .get("modelManifestEntry")
        .and_then(|entry| entry.get("defaults"))
        .and_then(|defaults| defaults.get("resolution"))
        .and_then(Value::as_str)
    {
        if let Some((w, h)) = res.split_once('x').or_else(|| res.split_once('X')) {
            if let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>()) {
                if w > 0 && h > 0 {
                    return (width.unwrap_or(w), height.unwrap_or(h));
                }
            }
        }
    }
    let default_side = if model_id == "minimax_h3_image" {
        2048
    } else {
        1024
    };
    (
        width.unwrap_or(default_side),
        height.unwrap_or(default_side),
    )
}

fn extract_image_reference_count(model_id: &str, payload: &JsonObject) -> u32 {
    if let Some(ids) = ordered_image_reference_ids_for_model(model_id, payload) {
        if !ids.is_empty() {
            return u32::try_from(ids.len()).unwrap_or(u32::MAX);
        }
    }
    let array_count = payload
        .get("referenceAssetIds")
        .or_else(|| payload.get("referenceImages"))
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if array_count > 0 {
        return u32::try_from(array_count).unwrap_or(u32::MAX);
    }
    let has_single_input = payload
        .get("inputImageAssetId")
        .or_else(|| payload.get("sourceAssetId"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    u32::from(has_single_input)
}

fn extract_image_overlay_bytes(payload: &JsonObject) -> (u64, bool) {
    let mut total: u64 = 0;
    let mut unpriced = false;
    if let Some(loras) = payload.get("loras").and_then(Value::as_array) {
        for lora in loras {
            if let Some(size) = lora
                .get("sizeBytes")
                .or_else(|| lora.get("fileSizeBytes"))
                .or_else(|| lora.pointer("/source/sizeBytes"))
                .and_then(Value::as_u64)
                .filter(|&b| b > 0)
            {
                total = total.saturating_add(size);
            } else {
                unpriced = true;
            }
        }
    }
    (total, unpriced)
}

/// Extract recorded LoRA/overlay byte size from a job payload (`E2`, catalog-only).
pub fn extract_payload_overlay_bytes(payload: &JsonObject) -> u64 {
    extract_image_overlay_bytes(payload).0
}

fn has_exact_replay_memory_pin(payload: &JsonObject) -> bool {
    let facts = RouteOptionFacts::from_payload_syntax(payload);
    matches!(
        facts.memory_strategy,
        RouteField::Valid(ref strategy) if strategy.exact_replay_pin().is_some()
    )
}

/// Whether `payload` carries an exact-replay rung pin (`advanced.memoryStrategy` bound as
/// `exact_replay_memory_pin`, `E5`). Replay-pinned requests keep today's refusal and composition
/// behavior.
pub fn payload_has_exact_replay_memory_pin(payload: &JsonObject) -> bool {
    has_exact_replay_memory_pin(payload)
}

#[cfg(test)]
mod tests {
    #[test]
    fn standard_image_admission_uses_the_declared_default_and_quality_floor() {
        let request = |floor, advanced| {
            let entry = serde_json::json!({"mlx": {"standardTierLayout": true, "quantize": 4, "minQualityTier": floor},
                "downloads": [{"default": true, "variant": "q4"}]});
            let payload = serde_json::json!({"model": "qwen_image_edit_2511", "advanced": advanced, "modelManifestEntry": entry});
            super::extract_image_tier(payload.as_object().unwrap())
        };
        assert_eq!(request("", serde_json::json!({})).as_deref(), Some("q4"));
        assert_eq!(request("q8", serde_json::json!({})).as_deref(), Some("q8"));
        assert_eq!(
            request("q8", serde_json::json!({"mlxQuantize": 4})).as_deref(),
            Some("q4")
        );
        assert_eq!(
            request("q8", serde_json::json!({"mlxQuantize": 0})).as_deref(),
            Some("bf16")
        );
    }

    use super::*;
    use crate::admission::{
        AdmissionPhase, AdmissionRefusal, BackendBudget, BudgetDomain, BudgetUnavailable,
        DomainBudget, MarginPolicy, MemoryBudgetSnapshot,
    };
    use crate::memory_anchor::{
        load_memory_anchors, packaged_memory_anchors, ArchitectureFacts, ComponentBytes,
        PACKAGED_MEMORY_ANCHORS,
    };
    use gen_core::MemoryCacheState;
    use serde_json::json;

    struct StubBudget {
        backend: &'static str,
        snapshot: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    }

    impl StubBudget {
        fn with_domain(backend: &'static str, domain: BudgetDomain, effective_bytes: u64) -> Self {
            Self {
                backend,
                snapshot: Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, effective_bytes, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
            }
        }

        fn with_total_and_reserve(
            backend: &'static str,
            domain: BudgetDomain,
            total_bytes: u64,
            reserve_bytes: u64,
        ) -> Self {
            Self {
                backend,
                snapshot: Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, total_bytes, 0, 0, reserve_bytes),
                    MemoryCacheState::Cold,
                )),
            }
        }
    }

    impl BackendBudget for StubBudget {
        fn backend_id(&self) -> &'static str {
            self.backend
        }

        fn probe(
            &self,
            _phase: AdmissionPhase,
            _route_id: &str,
        ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
            self.snapshot.clone()
        }

        fn reclaimable(&self, _route_id: &str) -> u64 {
            0
        }

        fn margins(&self, _domain: BudgetDomain) -> MarginPolicy {
            MarginPolicy::ZERO
        }
    }

    struct StubCatalogRefusalProvider {
        should_refuse: bool,
    }

    impl RefusalRuleProvider for StubCatalogRefusalProvider {
        fn lane_id(&self) -> &'static str {
            "stub_catalog"
        }

        fn eligibility(
            &self,
            job_type: &JobType,
            _payload: &JsonObject,
        ) -> Option<PreGuardRefusalEligibility> {
            matches!(job_type, JobType::LoraTrain)
                .then_some(PreGuardRefusalEligibility::CatalogOnly)
        }

        fn evaluate_refusal(&self, ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
            if self.should_refuse {
                LegacyRefusalVerdict::Refuse(AdmissionRefusal::insufficient_memory(
                    &ctx.minimum.model_id,
                    &ctx.minimum.tier,
                    AdmissionPhase::Plan,
                    "iris_training_floor",
                    ctx.minimum.domain,
                    ctx.minimum.minimum_bytes,
                    ctx.live_budget_bytes.unwrap_or(0),
                    ctx.reserve_bytes,
                    vec![ctx.minimum.tier.clone()],
                    vec!["Lower resolution".to_owned()],
                ))
            } else {
                LegacyRefusalVerdict::Allow
            }
        }
    }

    fn json_obj(val: Value) -> JsonObject {
        val.as_object().cloned().expect("json object")
    }

    #[test]
    fn minimax_h3_image_all_six_rows_resolve_from_packaged_store_without_files() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();

        for (backend, domain) in [
            ("mlx", BudgetDomain::UnifiedMemory),
            ("candle", BudgetDomain::DeviceVram),
        ] {
            for tier in ["q4", "q8", "bf16"] {
                let payload = json_obj(json!({
                    "model": "minimax_h3_image",
                    "width": 1024,
                    "height": 1024,
                    "count": 1,
                    "variant": tier,
                }));
                let ctx = MinimumLookupContext::new(
                    &JobType::ImageGenerate,
                    &payload,
                    backend,
                    Some(store),
                );
                let MinimumResolution::Resolved(min) = registry.compute(&ctx) else {
                    panic!("expected resolved minimum for minimax_h3_image {backend}/{tier}");
                };
                assert_eq!(min.model_id, "minimax_h3_image");
                assert_eq!(min.tier, tier);
                assert_eq!(min.backend, backend);
                assert_eq!(min.domain, domain);
                assert_eq!(min.basis, EvidenceBasis::Measured);
                assert!(min.minimum_bytes > 1_000_000_000, "{min:?}");
                assert!(min.source_anchor_id.is_some());

                // Verify two-anchor lookup matches E1: MLX H3 has BOTH resident (always-staged)
                // and optimized anchors; Candle H3 has optimized + interim_source (staged base is
                // NOT the resident anchor).
                let anchor_backend = if backend == "mlx" {
                    AnchorBackend::Mlx
                } else {
                    AnchorBackend::Candle
                };
                let pair = store.anchors_for_model_quant(&ModelQuantKey::image(
                    "minimax_h3_image",
                    anchor_backend,
                    tier,
                ));
                let opt = pair.optimized.expect("optimized anchor");
                assert_eq!(
                    min.minimum_bytes,
                    opt.phase_active_peak_bytes
                        .conditioning
                        .max(opt.phase_active_peak_bytes.denoise)
                        .max(opt.phase_active_peak_bytes.decode),
                    "scaling back to anchor geometry must return exact anchor peak"
                );
                assert!(opt.resolved_component_bytes().is_some());
                assert!(opt.resolved_architecture_facts().is_some());
                if backend == "mlx" {
                    assert!(
                        pair.resident.is_some(),
                        "MLX always-staging minimax_h3_image must have a resident anchor"
                    );
                } else {
                    if let Some(res) = pair.resident {
                        assert_eq!(
                            res.anchor_role,
                            Some(crate::memory_anchor::AnchorRole::Resident),
                            "Candle resident anchor must be an explicit :resident capture, never the staged lane-default row (§2)"
                        );
                    }
                    assert!(pair.interim_source.is_some());
                }
            }
        }
    }

    #[test]
    fn candle_iris_submission_and_explicit_manifest_use_the_same_staged_floor() {
        let mut store = packaged_memory_anchors().expect("packaged store").clone();
        for anchors in [&mut store.anchors, &mut store.regime_anchors] {
            anchors.retain(|anchor| {
                !(anchor.model_id == "iris_3b"
                    && anchor.backend == AnchorBackend::Candle
                    && anchor.tier == "bf16"
                    && anchor.anchor_role.is_some_and(|role| role.is_optimized()))
            });
        }
        let manifest = json_obj(json!({"candle": {
            "sequentialPeakGb": {"bf16": 12}, "imageActivationGbPerMegapixel": 6
        }}));
        let registry = MinimumRegistry::default_providers();
        for (size, extra_gib) in [(1024, 0), (2048, 18)] {
            let activation =
                declared_image_activation_overlay_bytes(&manifest, size, size, 1).unwrap();
            assert_eq!(activation, extra_gib * BYTES_PER_GIB);
            let explicit = compute_image_cell_minimum_with_manifest(
                &ImageCellMinimumRequest {
                    model_id: "iris_3b",
                    imported_family: None,
                    imported_weight_bytes: None,
                    imported_transformer_only: false,
                    backend: "candle",
                    tier: "bf16",
                    width: size,
                    height: size,
                    batch: 1,
                    reference_count: 0,
                    overlay_bytes: activation,
                    mode: "text_to_image",
                    exact_replay_pinned: false,
                    unpriced_overlay: false,
                },
                &store,
                Some(&manifest),
            )
            .resolved()
            .expect("Iris worker minimum")
            .clone();
            let payload = json_obj(json!({
                "model": "iris_3b", "variant": "bf16", "mode": "text_to_image",
                "width": size, "height": size, "modelManifestEntry": manifest,
            }));
            let submitted = registry.compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &payload,
                "candle",
                Some(&store),
            ));
            let submitted = submitted.resolved().expect("Iris submit minimum");
            assert_eq!(submitted.minimum_bytes, explicit.minimum_bytes);
            assert_eq!(submitted.reserve_rule, explicit.reserve_rule);
            assert_eq!(submitted.basis, explicit.basis);
            let floor = declared_staged_area_floor_bytes(
                Some(&store),
                "iris_3b",
                &manifest,
                "bf16",
                activation,
            )
            .expect("retained staged floor");
            assert!(submitted.minimum_bytes >= floor);
            assert_eq!(
                submitted.reserve_rule.resolve_reserve_bytes(0),
                crate::host_capacity::candle_vram_reserve_bytes()
            );
        }
    }

    #[test]
    fn anima_submission_uses_the_same_mlx_default_tier_as_the_worker() {
        let mut store = packaged_memory_anchors().expect("packaged store").clone();
        let pair = store.anchors_for_model_quant(&ModelQuantKey::image(
            "anima_base",
            AnchorBackend::Mlx,
            "q4",
        ));
        let resident_template = pair.resident.expect("Anima resident fixture").clone();
        let optimized_template = pair.optimized.expect("Anima optimized fixture").clone();
        // Isolate the synthetic tier receipts from successful real calibration captures.
        let keep = |anchor: &crate::memory_anchor::MemoryAnchor| {
            anchor.model_id != "anima_base" || anchor.backend != AnchorBackend::Mlx
        };
        store.anchors.retain(&keep);
        store.regime_anchors.retain(keep);
        store
            .exceeded_bounds
            .retain(|bound| bound.model_id != "anima_base" || bound.backend != AnchorBackend::Mlx);
        for (tier, peak) in [("bf16", 16 * BYTES_PER_GIB), ("q8", 8 * BYTES_PER_GIB)] {
            let mut resident = resident_template.clone();
            resident.id = format!("anima_base:{tier}:mlx:resident-fixture");
            resident.tier = tier.to_owned();
            resident.phase_active_peak_bytes.denoise = peak * 2;
            resident.overall_allocator_envelope_bytes = peak * 2;
            store.regime_anchors.push(resident);

            let mut anchor = optimized_template.clone();
            anchor.id = format!("anima_base:{tier}:mlx:fixture");
            anchor.tier = tier.to_owned();
            anchor.geometry.width = 1024;
            anchor.geometry.height = 1024;
            anchor.phase_active_peak_bytes.denoise = peak;
            anchor.overall_allocator_envelope_bytes = peak;
            store.regime_anchors.push(anchor);
        }
        let registry = MinimumRegistry::default_providers();
        for (model_id, floor, expected) in [
            ("anima_base", "q8", "q8"),
            ("anima_aesthetic", "q8", "q8"),
            ("anima_turbo", "q4", "q8"),
            ("anima_base", "bf16", "bf16"),
        ] {
            let payload = json_obj(json!({
                "model": model_id, "mode": "text_to_image", "width": 1024, "height": 1024,
                "modelManifestEntry": { "downloads": [{"repo": "anima-source"}], "mlx": {"minQualityTier": floor} }
            }));
            let decision = registry.compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &payload,
                "mlx",
                Some(&store),
            ));
            let minimum = decision
                .resolved()
                .expect("Anima default resolves a planned anchor");
            assert_eq!(minimum.tier, expected, "{model_id}/{floor}");
            assert_eq!(
                minimum.source_anchor_id.as_deref(),
                Some(format!("anima_base:{expected}:mlx:fixture").as_str())
            );
        }
    }

    #[test]
    fn moss_base_worker_bf16_resolves_the_default_calibration_pair() {
        use crate::memory_anchor::AnchorRole;
        let mut store = packaged_memory_anchors().expect("packaged store").clone();
        // Recreate the planned default-tier coordinate using an existing measured image pair.
        // The fixture tests lookup, not MOSS's numerical memory law.
        let key = ModelQuantKey::image("minimax_h3_image", AnchorBackend::Mlx, "q4");
        let pair = store.anchors_for_model_quant(&key);
        let resident_fixture = pair.resident.expect("resident fixture").clone();
        let optimized_fixture = pair.optimized.expect("optimized fixture").clone();
        for (backend, backend_id) in [
            (AnchorBackend::Mlx, "mlx"),
            (AnchorBackend::Candle, "candle"),
        ] {
            let mut resident = resident_fixture.clone();
            let mut optimized = optimized_fixture.clone();
            for (anchor, role) in [
                (&mut resident, AnchorRole::Resident),
                (&mut optimized, AnchorRole::Optimized),
            ] {
                anchor.model_id = "moss_image_base".to_owned();
                anchor.backend = backend;
                anchor.tier = "default".to_owned();
                anchor.anchor_role = Some(role);
            }
            let (width, height) = (optimized.geometry.width, optimized.geometry.height);
            store.regime_anchors.extend([resident, optimized]);
            let request = |tier| ImageCellMinimumRequest {
                model_id: "moss_image_base",
                imported_family: None,
                imported_weight_bytes: None,
                imported_transformer_only: false,
                backend: backend_id,
                tier,
                width,
                height,
                batch: 1,
                reference_count: 0,
                overlay_bytes: 0,
                mode: "text_to_image",
                exact_replay_pinned: false,
                unpriced_overlay: false,
            };
            let explicit = compute_image_cell_minimum(&request("default"), &store);
            let worker = compute_image_cell_minimum(&request("bf16"), &store);
            let expected = explicit.resolved().expect("default-tier minimum");
            let actual = worker.resolved().expect("worker BF16 minimum");
            assert_eq!(actual.minimum_bytes, expected.minimum_bytes);
            assert_eq!(actual.source_anchor_id, expected.source_anchor_id);
            assert!(compute_image_cell_minimum(&request("q8"), &store)
                .resolved()
                .is_none());
        }
    }

    #[test]
    fn e2_optimized_image_anchor_scales_geometries_and_returns_exact_peak_at_anchor() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();

        let anchor_payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "count": 1,
            "variant": "q4",
        }));
        let large_payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 4096,
            "height": 4096,
            "count": 1,
            "variant": "q4",
        }));
        let batch_payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 4096,
            "height": 4096,
            "prompt": "a",
            "prompts": ["a", "b"],
            "count": 1,
            "variant": "q4",
        }));
        let edit_payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 2048,
            "height": 2048,
            "count": 1,
            "variant": "q4",
            "referenceAssetIds": ["asset-1", "asset-2"],
        }));

        let min_anchor = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &anchor_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("anchor min")
            .clone();
        let min_large = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &large_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("large min")
            .clone();
        let min_batch = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &batch_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("batch min")
            .clone();
        let min_edit = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageEdit,
                &edit_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("edit min")
            .clone();

        assert_eq!(min_anchor.basis, EvidenceBasis::Measured);
        assert_eq!(min_large.basis, EvidenceBasis::AnchorDerived);
        assert_eq!(min_batch.basis, EvidenceBasis::AnchorDerived);
        assert_eq!(min_edit.basis, EvidenceBasis::AnchorDerived);
        assert!(
            min_large.minimum_bytes > min_anchor.minimum_bytes,
            "larger geometry must yield larger minimum: {} vs {}",
            min_large.minimum_bytes,
            min_anchor.minimum_bytes
        );
        assert!(
            min_batch.minimum_bytes > min_large.minimum_bytes,
            "larger batch must yield larger minimum: {} vs {}",
            min_batch.minimum_bytes,
            min_large.minimum_bytes
        );
        assert!(
            min_edit.minimum_bytes > min_anchor.minimum_bytes,
            "edit references must add conditioning/denoise minimum: {} vs {}",
            min_edit.minimum_bytes,
            min_anchor.minimum_bytes
        );
    }

    #[test]
    fn e7_stale_loader_closure_digest_does_not_change_minimum() {
        let mut raw: Value =
            serde_json::from_str(PACKAGED_MEMORY_ANCHORS).expect("packaged store parses");
        for row in raw["regimeAnchors"].as_array_mut().expect("regimeAnchors") {
            row["source"]["loaderClosureDigest"] = json!("0".repeat(64));
        }
        let stale_store = load_memory_anchors(&raw.to_string()).expect("stale store loads");
        let fresh_store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 2048,
            "height": 2048,
            "variant": "q8",
        }));
        let fresh_min = registry.compute(&MinimumLookupContext::new(
            &JobType::ImageGenerate,
            &payload,
            "mlx",
            Some(fresh_store),
        ));
        let stale_min = registry.compute(&MinimumLookupContext::new(
            &JobType::ImageGenerate,
            &payload,
            "mlx",
            Some(&stale_store),
        ));
        assert_eq!(fresh_min, stale_min);
    }

    #[test]
    fn d5_interim_minimum_derives_from_staged_anchor_when_optimized_absent() {
        let mut raw: Value =
            serde_json::from_str(PACKAGED_MEMORY_ANCHORS).expect("packaged store parses");
        // Drop regimeAnchors so minimax_h3_image has no measured optimized anchor, leaving only
        // its base anchor (which carries resolved component_bytes + architecture_facts).
        raw["regimeAnchors"] = json!([]);
        let mut interim_store =
            load_memory_anchors(&raw.to_string()).expect("store without regimeAnchors loads");
        // Also populate component_bytes + architecture_facts on a non-H3 anchor to test generic D5.
        let z_anchor = interim_store
            .anchors
            .iter_mut()
            .find(|a| {
                a.model_id == "z_image_turbo"
                    && a.backend == AnchorBackend::Candle
                    && a.tier == "q4"
            })
            .expect("z_image_turbo candle q4 anchor");
        z_anchor.component_bytes = Some(ComponentBytes {
            conditioning: 2_260_000_000,
            transformer: 3_470_000_000,
            decoder: 160_000_000,
        });
        z_anchor.architecture_facts = Some(ArchitectureFacts {
            attention_heads: Some(30),
            head_dim: Some(128),
            transformer_blocks: Some(30),
            patch_size: Some(2),
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            vae_temporal_scale: Some(1),
            activation_dtype_width: Some(2),
        });

        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "model": "z_image_turbo",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
        }));
        let res = registry.compute(&MinimumLookupContext::new(
            &JobType::ImageGenerate,
            &payload,
            "candle",
            Some(&interim_store),
        ));
        let MinimumResolution::Resolved(min) = res else {
            panic!("expected D5 interim minimum, got {res:?}");
        };
        assert_eq!(min.basis, EvidenceBasis::AnchorDerived);
        assert!(min.minimum_bytes > 0);
    }

    #[test]
    fn e5_pre_guard_boundary_one_byte_above_exact_and_one_byte_below() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
        }));
        let ctx = MinimumLookupContext::new(&JobType::ImageGenerate, &payload, "mlx", Some(store));
        let min = registry
            .compute(&ctx)
            .resolved()
            .expect("resolved min")
            .clone();

        // 1 byte above minimum -> Fits, no warning.
        let above =
            StubBudget::with_domain("mlx", BudgetDomain::UnifiedMemory, min.minimum_bytes + 1);
        assert!(matches!(
            evaluate_pre_guard_minimum(&ctx, &registry, &[], &above),
            PreGuardDecision::Fits { .. }
        ));

        // Exact equality -> Fits, no warning.
        let exact = StubBudget::with_domain("mlx", BudgetDomain::UnifiedMemory, min.minimum_bytes);
        assert!(matches!(
            evaluate_pre_guard_minimum(&ctx, &registry, &[], &exact),
            PreGuardDecision::Fits { .. }
        ));

        // 1 byte below minimum -> Warn (deferred lane, never newly refused).
        let below =
            StubBudget::with_domain("mlx", BudgetDomain::UnifiedMemory, min.minimum_bytes - 1);
        match evaluate_pre_guard_minimum(&ctx, &registry, &[], &below) {
            PreGuardDecision::Warn { warning, .. } => {
                assert_eq!(warning.minimum_bytes, min.minimum_bytes);
                assert_eq!(warning.budget_bytes, min.minimum_bytes - 1);
                assert_eq!(warning.basis, EvidenceBasis::Measured);
                assert_eq!(warning.phase, MemoryWarningPhase::Claim);
                assert!(warning.message.contains("run out of memory"));
                assert!(warning.message.contains("slow the machine"));
            }
            other => panic!("expected Warn one byte below minimum, got {other:?}"),
        }
    }

    #[test]
    fn e3_catalog_only_refusal_provider_refuses_with_typed_minimum_fields() {
        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "dryRun": false,
            "plan": {
                "target": {
                    "kernel": crate::training::iris::IRIS_TRAINING_KERNEL,
                    "baseModel": "iris_3b"
                },
                "config": {
                    "rank": 16,
                    "alpha": 16,
                    "learningRate": 0.0001,
                    "steps": 100,
                    "batchSize": 1,
                    "gradientAccumulation": 1,
                    "resolution": 1024,
                    "saveEvery": 50,
                    "seed": 42,
                    "optimizer": "adamw",
                    "advanced": {
                        "networkType": "full"
                    }
                }
            }
        }));
        let ctx = MinimumLookupContext::new(&JobType::LoraTrain, &payload, "mlx", None);
        let budget = StubBudget::with_total_and_reserve(
            "mlx",
            BudgetDomain::UnifiedMemory,
            32 * BYTES_PER_GIB,
            8 * BYTES_PER_GIB,
        );
        let refusing = StubCatalogRefusalProvider {
            should_refuse: true,
        };
        match evaluate_pre_guard_minimum(&ctx, &registry, &[&refusing], &budget) {
            PreGuardDecision::Refuse { refusal, .. } => {
                assert_eq!(refusal.model.as_deref(), Some("iris_3b"));
                assert_eq!(refusal.tier.as_deref(), Some("full"));
                assert_eq!(refusal.backend.as_deref(), Some("mlx"));
                assert!(refusal.minimum_bytes.is_some());
                assert_eq!(refusal.budget_bytes, Some(24 * BYTES_PER_GIB));
                assert_eq!(refusal.basis, Some(EvidenceBasis::Floor));
                assert!(refusal.message.contains("model=iris_3b"));
                assert!(refusal.message.contains("tier=full"));
                assert!(refusal.message.contains("backend=mlx"));
                assert!(refusal.message.contains("basis=floor"));
            }
            other => panic!("expected Refuse, got {other:?}"),
        }

        // When today's rule allows, D8 mandates warning instead of refusal.
        let allowing = StubCatalogRefusalProvider {
            should_refuse: false,
        };
        assert!(matches!(
            evaluate_pre_guard_minimum(&ctx, &registry, &[&allowing], &budget),
            PreGuardDecision::Warn { .. }
        ));
    }

    #[test]
    fn e4_submit_capacity_warns_below_and_never_refuses() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
        }));
        let ctx =
            MinimumLookupContext::new(&JobType::ImageGenerate, &payload, "candle", Some(store));
        let min = registry
            .compute(&ctx)
            .resolved()
            .expect("minimax_h3_image candle bf16 min")
            .clone();

        let small_cap = HostCapacity::new(BudgetDomain::DeviceVram, min.minimum_bytes - 1, 0);
        let warn_decision = evaluate_submit_capacity_minimum(&ctx, &registry, Some(small_cap));
        let warning = warn_decision
            .warning()
            .expect("must warn when below capacity");
        assert_eq!(warning.phase, MemoryWarningPhase::Submit);
        assert_eq!(warning.minimum_bytes, min.minimum_bytes);
        assert_eq!(warning.budget_bytes, min.minimum_bytes - 1);
        assert!(warning.message.contains("run out of memory"));
        assert!(!warning.message.contains("this Mac"));

        let large_cap = HostCapacity::new(BudgetDomain::DeviceVram, min.minimum_bytes, 0);
        assert!(
            evaluate_submit_capacity_minimum(&ctx, &registry, Some(large_cap))
                .warning()
                .is_none()
        );
        assert!(evaluate_submit_capacity_minimum(&ctx, &registry, None)
            .warning()
            .is_none());
    }

    #[test]
    fn e5_exact_replay_pin_is_detected_and_never_refused_early() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
            "advanced": {
                "memoryStrategy": {
                    "rung": "staged_residency"
                }
            }
        }));
        let ctx = MinimumLookupContext::new(&JobType::ImageGenerate, &payload, "mlx", Some(store));
        let min = registry.compute(&ctx).resolved().expect("min").clone();
        assert!(min.exact_replay_pinned);
    }

    #[test]
    fn reserve_alignment_iris_mlx_uses_os_app_reserve_and_candle_does_not_double_subtract() {
        let registry = MinimumRegistry::default_providers();
        let iris_adapter_256 = json_obj(json!({
            "dryRun": false,
            "plan": {
                "target": {
                    "kernel": crate::training::iris::IRIS_TRAINING_KERNEL,
                    "baseModel": "iris_3b"
                },
                "config": {
                    "rank": 16,
                    "alpha": 16,
                    "learningRate": 0.0001,
                    "steps": 100,
                    "batchSize": 1,
                    "gradientAccumulation": 1,
                    "resolution": 256,
                    "saveEvery": 50,
                    "seed": 42,
                    "optimizer": "adamw",
                    "advanced": {
                        "networkType": "lora"
                    }
                }
            }
        }));

        // Iris MLX adapter@256px (floor 16 GiB) on an 18 GiB Mac with legacy 2 GiB probe reserve:
        // MinimumReserveRule::AtLeastBytes(4 GiB) applies OS_APP_RESERVE_GB (4 GiB) so effective
        // budget is 14 GiB < 16 GiB, invoking the catalog-only refusal rule.
        let mlx_ctx =
            MinimumLookupContext::new(&JobType::LoraTrain, &iris_adapter_256, "mlx", None);
        let mlx_min = registry
            .compute(&mlx_ctx)
            .resolved()
            .expect("iris mlx min")
            .clone();
        assert_eq!(mlx_min.minimum_bytes, 16 * BYTES_PER_GIB);
        assert_eq!(
            mlx_min.reserve_rule,
            MinimumReserveRule::AtLeastBytes(4 * BYTES_PER_GIB)
        );
        let mac_18_gib_legacy_reserve = StubBudget::with_total_and_reserve(
            "mlx",
            BudgetDomain::UnifiedMemory,
            18 * BYTES_PER_GIB,
            2 * BYTES_PER_GIB,
        );
        let refusing = StubCatalogRefusalProvider {
            should_refuse: true,
        };
        match evaluate_pre_guard_minimum(
            &mlx_ctx,
            &registry,
            &[&refusing],
            &mac_18_gib_legacy_reserve,
        ) {
            PreGuardDecision::Refuse { refusal, .. } => {
                assert_eq!(refusal.budget_bytes, Some(14 * BYTES_PER_GIB));
                assert_eq!(refusal.minimum_bytes, Some(16 * BYTES_PER_GIB));
            }
            other => panic!("18 GiB Mac Iris MLX adapter@256px must refuse, got {other:?}"),
        }

        // Iris Candle adapter@256px (floor 24 GiB) on a 24 GiB card carrying SW-F352's 2 GiB
        // dedicated-VRAM reserve: IncludedInMinimum avoids double-subtracting the 2 GiB reserve.
        let candle_ctx =
            MinimumLookupContext::new(&JobType::LoraTrain, &iris_adapter_256, "candle", None);
        let candle_min = registry
            .compute(&candle_ctx)
            .resolved()
            .expect("iris candle min")
            .clone();
        assert_eq!(candle_min.minimum_bytes, 24 * BYTES_PER_GIB);
        assert_eq!(
            candle_min.reserve_rule,
            MinimumReserveRule::IncludedInMinimum
        );
        let candle_24_gib_budget = StubBudget::with_total_and_reserve(
            "candle",
            BudgetDomain::DeviceVram,
            24 * BYTES_PER_GIB,
            2 * BYTES_PER_GIB,
        );
        assert!(matches!(
            evaluate_pre_guard_minimum(&candle_ctx, &registry, &[&refusing], &candle_24_gib_budget),
            PreGuardDecision::Fits {
                live_budget_bytes,
                ..
            } if live_budget_bytes == 24 * BYTES_PER_GIB
        ));
        let candle_24_gib_cap = HostCapacity::new(
            BudgetDomain::DeviceVram,
            24 * BYTES_PER_GIB,
            2 * BYTES_PER_GIB,
        );
        assert!(matches!(
            evaluate_submit_capacity_minimum(&candle_ctx, &registry, Some(candle_24_gib_cap)),
            SubmitCapacityDecision::Fits {
                usable_capacity_bytes,
                ..
            } if usable_capacity_bytes == 24 * BYTES_PER_GIB
        ));
    }

    #[test]
    fn reserve_alignment_candle_non_iris_keeps_dedicated_vram_reserve_on_submit_and_claim() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
        }));
        let ctx =
            MinimumLookupContext::new(&JobType::ImageGenerate, &payload, "candle", Some(store));
        let min = registry
            .compute(&ctx)
            .resolved()
            .expect("minimax_h3_image candle bf16 min")
            .clone();
        assert_eq!(min.reserve_rule, MinimumReserveRule::BackendDefault);
        // minimax_h3_image bf16 optimized peak is ~3.63 GiB (< 4 GiB raw, > 2 GiB after 2 GiB slack).
        assert!(min.minimum_bytes > 2 * BYTES_PER_GIB && min.minimum_bytes < 4 * BYTES_PER_GIB);

        let cap_4_gib = HostCapacity::new(
            BudgetDomain::DeviceVram,
            4 * BYTES_PER_GIB,
            2 * BYTES_PER_GIB,
        );
        let submit = evaluate_submit_capacity_minimum(&ctx, &registry, Some(cap_4_gib));
        let submit_warn = submit
            .warning()
            .expect("4 GiB Candle card with 2 GiB reserve must emit submit warning");
        assert_eq!(submit_warn.budget_bytes, 2 * BYTES_PER_GIB);
        assert_eq!(submit_warn.phase, MemoryWarningPhase::Submit);

        let budget_4_gib = StubBudget::with_total_and_reserve(
            "candle",
            BudgetDomain::DeviceVram,
            4 * BYTES_PER_GIB,
            2 * BYTES_PER_GIB,
        );
        match evaluate_pre_guard_minimum(&ctx, &registry, &[], &budget_4_gib) {
            PreGuardDecision::Warn { warning, .. } => {
                assert_eq!(warning.budget_bytes, 2 * BYTES_PER_GIB);
                assert_eq!(warning.phase, MemoryWarningPhase::Claim);
            }
            other => panic!(
                "4 GiB Candle card with 2 GiB reserve must emit claim warning, got {other:?}"
            ),
        }
    }

    /// SW-7418 (MMA-2) AC1: an `edit_image` request derives a minimum from the model quant's
    /// `text_to_image` anchors with no model directory present on disk.
    #[test]
    fn ac1_edit_mode_derives_minimum_from_text_to_image_anchors_without_model_dir() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();

        // 1. Two-anchor pair (`qwen_image:candle:q4`, measured anchors are `text_to_image`).
        let t2i_payload = json_obj(json!({
            "model": "qwen_image",
            "mode": "text_to_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
        }));
        let edit_payload = json_obj(json!({
            "model": "qwen_image",
            "mode": "edit_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
            "referenceImages": ["missing-file-never-opened.png"],
        }));
        let t2i_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &t2i_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("qwen_image t2i minimum resolves without model dir")
            .clone();
        let edit_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &edit_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("qwen_image edit_image minimum derives from t2i anchors without model dir")
            .clone();
        assert_eq!(t2i_min.basis, EvidenceBasis::Measured);
        assert_eq!(edit_min.basis, EvidenceBasis::AnchorDerived);
        assert!(
            edit_min.minimum_bytes > t2i_min.minimum_bytes,
            "edit_image minimum ({}) must strictly exceed text_to_image minimum ({}) per E2",
            edit_min.minimum_bytes,
            t2i_min.minimum_bytes
        );

        // 2. D5 interim path (`flux2_dev:candle:q4`, single staged `text_to_image` anchor).
        let flux_t2i = json_obj(json!({
            "model": "flux2_dev",
            "mode": "text_to_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
        }));
        let flux_edit = json_obj(json!({
            "model": "flux2_dev",
            "mode": "edit_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
            "referenceImages": ["missing-file-never-opened.png"],
        }));
        let flux_t2i_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &flux_t2i,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("flux2_dev t2i derives D5 interim minimum without files")
            .clone();
        let flux_edit_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &flux_edit,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("flux2_dev edit_image derives D5 interim minimum from t2i anchor without files")
            .clone();
        assert!(
            matches!(
                flux_t2i_min.basis,
                EvidenceBasis::Measured | EvidenceBasis::AnchorDerived
            ),
            "flux2_dev t2i basis must be measured (once optimized anchor is captured) or anchor_derived, got {:?}",
            flux_t2i_min.basis
        );
        assert_eq!(flux_edit_min.basis, EvidenceBasis::AnchorDerived);
        assert!(
            flux_edit_min.minimum_bytes > flux_t2i_min.minimum_bytes,
            "flux2_dev edit_image minimum ({}) must strictly exceed text_to_image minimum ({})",
            flux_edit_min.minimum_bytes,
            flux_t2i_min.minimum_bytes
        );
    }

    /// SW-7418 (MMA-2) AC3: a LoRA request adds the LoRA record's recorded `sizeBytes` (or
    /// `source.sizeBytes`), and stamps `unpriced_overlay = true` when no size is recorded.
    #[test]
    fn ac3_lora_request_adds_recorded_lora_size_and_marks_unpriced_when_absent() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();

        let base_payload = json_obj(json!({
            "model": "krea_2_turbo",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
        }));
        let base_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &base_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("krea_2_turbo base minimum")
            .clone();

        let lora_size: u64 = 512 * 1024 * 1024;
        let with_recorded_lora = json_obj(json!({
            "model": "krea_2_turbo",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
            "loras": [{ "id": "style_lora", "weight": 0.8, "sizeBytes": lora_size }],
        }));
        let lora_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &with_recorded_lora,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("krea_2_turbo + recorded LoRA minimum")
            .clone();
        assert!(!lora_min.unpriced_overlay);
        assert_eq!(
            lora_min.minimum_bytes,
            base_min.minimum_bytes + lora_size,
            "recorded LoRA sizeBytes must be added to the denoise phase peak"
        );

        let with_source_sized_lora = json_obj(json!({
            "model": "krea_2_turbo",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
            "loras": [{ "id": "style_lora", "source": { "sizeBytes": lora_size } }],
        }));
        let source_lora_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &with_source_sized_lora,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("krea_2_turbo + source.sizeBytes LoRA minimum")
            .clone();
        assert!(!source_lora_min.unpriced_overlay);
        assert_eq!(source_lora_min.minimum_bytes, lora_min.minimum_bytes);

        let with_unrecorded_lora = json_obj(json!({
            "model": "krea_2_turbo",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
            "loras": [{ "id": "legacy_lora", "weight": 0.8 }],
        }));
        let unpriced_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &with_unrecorded_lora,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("krea_2_turbo + unrecorded LoRA minimum")
            .clone();
        assert!(unpriced_min.unpriced_overlay);
        assert_eq!(unpriced_min.minimum_bytes, base_min.minimum_bytes);
    }

    fn training_payload(
        kernel: &str,
        base_model: &str,
        resolution: u32,
        batch_size: u32,
        rank: u32,
        advanced: Value,
    ) -> JsonObject {
        json_obj(json!({
            "dryRun": false,
            "plan": {
                "target": {
                    "kernel": kernel,
                    "baseModel": base_model
                },
                "config": {
                    "rank": rank,
                    "alpha": rank,
                    "learningRate": 0.0001,
                    "steps": 100,
                    "batchSize": batch_size,
                    "gradientAccumulation": 1,
                    "resolution": resolution,
                    "saveEvery": 50,
                    "seed": 42,
                    "optimizer": "adamw",
                    "advanced": advanced
                }
            }
        }))
    }

    fn fixture_training_anchor_store() -> MemoryAnchorStore {
        let raw = json!({
            "schemaVersion": 1,
            "anchors": [],
            "trainingAnchors": [
                {
                    "id": "train:z_image_turbo:candle:adapter:opt",
                    "modelId": "z_image_turbo",
                    "kernel": "z_image_lora",
                    "backend": "candle",
                    "mode": "adapter",
                    "anchorRole": "optimized",
                    "gradientCheckpointing": true,
                    "anchorWidth": 512,
                    "anchorHeight": 512,
                    "anchorBatchSize": 1,
                    "anchorRank": 16,
                    "peakBytes": 16 * BYTES_PER_GIB,
                    "activationBytesAtAnchor": 2 * BYTES_PER_GIB,
                    "trainableStateBytesPerRank": 32 * 1024 * 1024
                },
                {
                    "id": "train:sdxl:mlx:full:opt",
                    "modelId": "sdxl",
                    "kernel": "sdxl_lora",
                    "backend": "mlx",
                    "mode": "full",
                    "anchorRole": "optimized",
                    "gradientCheckpointing": false,
                    "anchorWidth": 1024,
                    "anchorHeight": 1024,
                    "anchorBatchSize": 1,
                    "peakBytes": 28 * BYTES_PER_GIB,
                    "activationBytesAtAnchor": 4 * BYTES_PER_GIB
                },
                {
                    "id": "train:sdxl:mlx:full_ac:opt",
                    "modelId": "sdxl",
                    "kernel": "sdxl_lora",
                    "backend": "mlx",
                    "mode": "full_checkpointed",
                    "anchorRole": "optimized",
                    "gradientCheckpointing": true,
                    "anchorWidth": 1024,
                    "anchorHeight": 1024,
                    "anchorBatchSize": 1,
                    "peakBytes": 22 * BYTES_PER_GIB,
                    "activationBytesAtAnchor": 2 * BYTES_PER_GIB
                },
                {
                    "id": "train:krea_2_raw:candle:control:opt",
                    "modelId": "krea_2_raw",
                    "kernel": "krea_control",
                    "backend": "candle",
                    "mode": "control_net",
                    "anchorRole": "optimized",
                    "gradientCheckpointing": true,
                    "anchorWidth": 1024,
                    "anchorHeight": 1024,
                    "anchorBatchSize": 1,
                    "peakBytes": 30 * BYTES_PER_GIB,
                    "activationBytesAtAnchor": 4 * BYTES_PER_GIB
                },
                {
                    "id": "train:iris_3b:candle:full:opt",
                    "modelId": "iris_3b",
                    "kernel": "iris_train",
                    "backend": "candle",
                    "mode": "full",
                    "anchorRole": "optimized",
                    "gradientCheckpointing": false,
                    "anchorWidth": 512,
                    "anchorHeight": 512,
                    "anchorBatchSize": 1,
                    "peakBytes": 84 * BYTES_PER_GIB,
                    "activationBytesAtAnchor": 8 * BYTES_PER_GIB,
                    "repaTeacherBytes": 4 * BYTES_PER_GIB
                },
                {
                    "id": "train:iris_3b_depth:mlx:full_ac:opt",
                    "modelId": "iris_3b_depth",
                    "kernel": "iris_train",
                    "backend": "mlx",
                    "mode": "full_checkpointed",
                    "anchorRole": "optimized",
                    "gradientCheckpointing": true,
                    "anchorWidth": 640,
                    "anchorHeight": 480,
                    "anchorBatchSize": 1,
                    "peakBytes": 54 * BYTES_PER_GIB,
                    "activationBytesAtAnchor": 4 * BYTES_PER_GIB
                },
                {
                    "id": "train:iris_3b_restore:candle:full_ac:opt",
                    "modelId": "iris_3b_restore",
                    "kernel": "iris_train",
                    "backend": "candle",
                    "mode": "full_checkpointed",
                    "anchorRole": "optimized",
                    "gradientCheckpointing": true,
                    "anchorWidth": 1024,
                    "anchorHeight": 1024,
                    "anchorBatchSize": 1,
                    "peakBytes": 81 * BYTES_PER_GIB,
                    "activationBytesAtAnchor": 8 * BYTES_PER_GIB
                }
            ]
        });
        load_memory_anchors(&raw.to_string()).expect("fixture training store parses")
    }

    #[test]
    fn mma6_training_provider_covers_lora_full_controlnet_and_iris_objectives() {
        let store = fixture_training_anchor_store();
        let registry = MinimumRegistry::default_providers();

        // 1. Non-Iris LoRA at exact anchor geometry => Measured; scaled => AnchorDerived.
        let lora_anchor = training_payload(
            "z_image_lora",
            "z_image_turbo",
            512,
            1,
            16,
            json!({ "networkType": "lora" }),
        );
        let min_lora = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &lora_anchor,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("z_image_turbo LoRA min")
            .clone();
        assert_eq!(min_lora.basis, EvidenceBasis::Measured);
        assert_eq!(min_lora.minimum_bytes, 16 * BYTES_PER_GIB);
        assert_eq!(
            min_lora.source_anchor_id.as_deref(),
            Some("train:z_image_turbo:candle:adapter:opt")
        );

        let lora_scaled = training_payload(
            "z_image_lora",
            "z_image_turbo",
            1024,
            2,
            32,
            json!({ "networkType": "lora" }),
        );
        let min_lora_scaled = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &lora_scaled,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("scaled LoRA min")
            .clone();
        assert_eq!(min_lora_scaled.basis, EvidenceBasis::AnchorDerived);
        assert!(min_lora_scaled.minimum_bytes > min_lora.minimum_bytes);

        // 2. Non-Iris full fine-tune (uncheckpointed vs checkpointed).
        let full_plain = training_payload(
            "sdxl_lora",
            "sdxl",
            1024,
            1,
            16,
            json!({ "networkType": "full", "gradientCheckpointing": false }),
        );
        let full_ac = training_payload(
            "sdxl_lora",
            "sdxl",
            1024,
            1,
            16,
            json!({ "networkType": "full", "gradientCheckpointing": true }),
        );
        let min_full = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &full_plain,
                "mlx",
                Some(&store),
            ))
            .resolved()
            .expect("sdxl full min")
            .clone();
        let min_full_ac = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &full_ac,
                "mlx",
                Some(&store),
            ))
            .resolved()
            .expect("sdxl full_ac min")
            .clone();
        assert_eq!(min_full.minimum_bytes, 28 * BYTES_PER_GIB);
        assert_eq!(min_full_ac.minimum_bytes, 22 * BYTES_PER_GIB);
        assert_eq!(min_full.tier, "full");
        assert_eq!(min_full_ac.tier, "full_ac");

        // 3. ControlNet training (`JobType::ControlTraining`, `krea_control`).
        let control = training_payload("krea_control", "krea_2_raw", 1024, 1, 16, json!({}));
        let min_ctrl = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ControlTraining,
                &control,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("control training min")
            .clone();
        assert_eq!(min_ctrl.basis, EvidenceBasis::Measured);
        assert_eq!(min_ctrl.tier, "control");
        assert_eq!(min_ctrl.minimum_bytes, 30 * BYTES_PER_GIB);

        // 4. Iris-3B full reads from anchor row (Measured / AnchorDerived), while declared adapter
        //    stays basis: Floor until measured (E10).
        let iris_full = training_payload(
            crate::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b",
            512,
            1,
            16,
            json!({ "networkType": "full" }),
        );
        let min_iris_full = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &iris_full,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("iris_3b full anchor min")
            .clone();
        assert_eq!(min_iris_full.basis, EvidenceBasis::Measured);
        assert_eq!(min_iris_full.minimum_bytes, 84 * BYTES_PER_GIB);
        assert_eq!(
            min_iris_full.source_anchor_id.as_deref(),
            Some("train:iris_3b:candle:full:opt")
        );

        let iris_adapter = training_payload(
            crate::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b",
            512,
            1,
            16,
            json!({ "networkType": "lora" }),
        );
        let min_iris_adapter = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &iris_adapter,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("iris_3b adapter floor min")
            .clone();
        assert_eq!(min_iris_adapter.basis, EvidenceBasis::Floor);
        assert!(min_iris_adapter.source_anchor_id.is_none());

        // 5. Iris depth (rectangular depth_size) and restoration from anchor rows.
        let iris_depth = training_payload(
            crate::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b_depth",
            512,
            1,
            16,
            json!({
                "networkType": "full",
                "gradientCheckpointing": true,
                "iris": { "depth_size": [480, 640] }
            }),
        );
        let min_depth = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &iris_depth,
                "mlx",
                Some(&store),
            ))
            .resolved()
            .expect("iris_3b_depth anchor min")
            .clone();
        assert_eq!(min_depth.basis, EvidenceBasis::Measured);
        assert_eq!(min_depth.minimum_bytes, 54 * BYTES_PER_GIB);

        let iris_restore = training_payload(
            crate::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b_restore",
            1024,
            1,
            16,
            json!({ "networkType": "full", "gradientCheckpointing": true }),
        );
        let min_restore = registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &iris_restore,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("iris_3b_restore anchor min")
            .clone();
        assert_eq!(min_restore.basis, EvidenceBasis::Measured);
        assert_eq!(min_restore.minimum_bytes, 81 * BYTES_PER_GIB);

        // 6. Dry runs never resolve a minimum (load no weights).
        let mut dry = lora_anchor.clone();
        dry.insert("dryRun".to_owned(), json!(true));
        assert!(registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &dry,
                "candle",
                Some(&store),
            ))
            .resolved()
            .is_none());

        // 7. Non-Iris training cell with no anchor abstains cleanly (D3).
        let unanchored = training_payload(
            "wan_lora",
            "wan_2_2",
            512,
            1,
            16,
            json!({ "networkType": "lora" }),
        );
        assert!(registry
            .compute(&MinimumLookupContext::new(
                &JobType::LoraTrain,
                &unanchored,
                "candle",
                Some(&store),
            ))
            .resolved()
            .is_none());
    }

    #[test]
    fn mma6_training_pre_guard_and_submit_warn_below_minimum_for_lora_full_and_controlnet() {
        let store = fixture_training_anchor_store();
        let registry = MinimumRegistry::default_providers();

        for (job_type, payload, backend, domain) in [
            (
                JobType::LoraTrain,
                training_payload(
                    "z_image_lora",
                    "z_image_turbo",
                    512,
                    1,
                    16,
                    json!({ "networkType": "lora" }),
                ),
                "candle",
                BudgetDomain::DeviceVram,
            ),
            (
                JobType::LoraTrain,
                training_payload(
                    "sdxl_lora",
                    "sdxl",
                    1024,
                    1,
                    16,
                    json!({ "networkType": "full", "gradientCheckpointing": false }),
                ),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                JobType::ControlTraining,
                training_payload("krea_control", "krea_2_raw", 1024, 1, 16, json!({})),
                "candle",
                BudgetDomain::DeviceVram,
            ),
        ] {
            let ctx = MinimumLookupContext::new(&job_type, &payload, backend, Some(&store));
            let min = registry.compute(&ctx).resolved().expect("min").clone();

            // Pre-guard: 1 byte below => Warn (never newly refused; D8); exact => Fits.
            let below = StubBudget::with_domain(backend, domain, min.minimum_bytes - 1);
            let exact = StubBudget::with_domain(backend, domain, min.minimum_bytes);
            assert!(
                matches!(
                    evaluate_pre_guard_minimum(&ctx, &registry, &[], &below),
                    PreGuardDecision::Warn { .. }
                ),
                "{} must warn below minimum",
                min.model_id
            );
            assert!(
                matches!(
                    evaluate_pre_guard_minimum(&ctx, &registry, &[], &exact),
                    PreGuardDecision::Fits { .. }
                ),
                "{} must fit at minimum",
                min.model_id
            );

            // Submit capacity: 1 byte below => Warn; exact => Fits (no warning).
            let cap_below = HostCapacity::new(domain, min.minimum_bytes - 1, 0);
            let cap_exact = HostCapacity::new(domain, min.minimum_bytes, 0);
            let submit_warn =
                evaluate_submit_capacity_minimum(&ctx, &registry, Some(cap_below)).into_warning();
            assert_eq!(
                submit_warn.as_ref().map(|w| w.phase),
                Some(MemoryWarningPhase::Submit)
            );
            assert!(
                evaluate_submit_capacity_minimum(&ctx, &registry, Some(cap_exact))
                    .warning()
                    .is_none()
            );
        }
    }

    #[test]
    fn e2_llm_vlm_anchor_scales_tokens_image_tokens_and_batch_and_returns_exact_peak_at_anchor() {
        use crate::memory_anchor::{
            AnchorRole, LlmVlmAnchor, LlmVlmAnchorGeometry, LlmVlmArchitectureFacts,
            OptimizedLlmVlmScaleRequest,
        };

        let anchor = LlmVlmAnchor {
            id: "vision_describe_qwen3_8_27b:mlx:q4:optimized".to_owned(),
            model_quant_id: Some("vision_describe_qwen3_8_27b:mlx:q4".to_owned()),
            model_id: "vision_describe_qwen3_8_27b".to_owned(),
            backend: AnchorBackend::Mlx,
            tier: "q4".to_owned(),
            anchor_role: AnchorRole::Optimized,
            geometry: LlmVlmAnchorGeometry::new(512, 1024, 576, 1),
            architecture_facts: LlmVlmArchitectureFacts {
                num_layers: 64,
                num_kv_layers: Some(16),
                num_kv_heads: 4,
                head_dim: 128,
                kv_dtype_bytes: 2,
                hidden_size: Some(5120),
                vision_activation_bytes_per_token: None,
            },
            peak_bytes: 20 * BYTES_PER_GIB,
            weights_bytes: Some(16 * BYTES_PER_GIB),
            kv_compression_engaged: false,
            speculative_draft_engaged: false,
            source_capture: Some("fixture-capture-v1".to_owned()),
        };

        // Scaling back to exact anchor geometry returns exact anchor peak.
        let exact_req = OptimizedLlmVlmScaleRequest::new(512, 1024, 576, 1);
        assert_eq!(
            anchor.scale_optimized_peak(&exact_req),
            Some(anchor.peak_bytes)
        );
        assert!(anchor.matches_anchor_geometry(&exact_req));

        // Larger prompt+output tokens -> strictly larger minimum.
        let longer_tokens = OptimizedLlmVlmScaleRequest::new(4096, 2048, 576, 1);
        let longer_peak = anchor
            .scale_optimized_peak(&longer_tokens)
            .expect("longer tokens scale");
        assert!(longer_peak > anchor.peak_bytes);

        // Larger image tokens -> strictly larger minimum.
        let more_images = OptimizedLlmVlmScaleRequest::new(512, 1024, 576 * 4, 1);
        let more_images_peak = anchor
            .scale_optimized_peak(&more_images)
            .expect("more image tokens scale");
        assert!(more_images_peak > anchor.peak_bytes);

        // Larger batch -> strictly larger minimum than single batch.
        let larger_batch = OptimizedLlmVlmScaleRequest::new(4096, 2048, 576, 2);
        let larger_batch_peak = anchor
            .scale_optimized_peak(&larger_batch)
            .expect("larger batch scale");
        assert!(larger_batch_peak > longer_peak);

        // Verify store lookup + provider basis transitions (Measured vs AnchorDerived) and E7
        // staleness invariance.
        let mut store = packaged_memory_anchors().expect("packaged store").clone();
        store.llm_vlm_anchors.push(anchor.clone());
        let registry = MinimumRegistry::default_providers();

        let exact_payload = json_obj(json!({
            "model": crate::dataset_batch_describe::QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
            "promptTokens": 512,
            "maxNewTokens": 1024,
            "imageTokens": 576,
            "batchSize": 1,
        }));
        let exact_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetBatchDescribe,
                &exact_payload,
                "mlx",
                Some(&store),
            ))
            .resolved()
            .expect("anchored Qwen3.8 exact min")
            .clone();
        assert_eq!(exact_min.basis, EvidenceBasis::Measured);
        assert_eq!(exact_min.minimum_bytes, anchor.peak_bytes);
        assert_eq!(exact_min.reserve_rule, MinimumReserveRule::BackendDefault);

        let scaled_payload = json_obj(json!({
            "model": crate::dataset_batch_describe::QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
            "promptTokens": 4096,
            "maxNewTokens": 2048,
            "imageTokens": 576,
            "batchSize": 1,
        }));
        let scaled_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetBatchDescribe,
                &scaled_payload,
                "mlx",
                Some(&store),
            ))
            .resolved()
            .expect("anchored Qwen3.8 scaled min")
            .clone();
        assert_eq!(scaled_min.basis, EvidenceBasis::AnchorDerived);
        assert_eq!(scaled_min.minimum_bytes, longer_peak);
    }

    #[test]
    fn llm_vlm_minimum_provider_resolves_shipped_lanes_without_files() {
        use crate::dataset_batch_describe::{
            JOYCAPTION_REPO, QWEN38_27B_DESCRIBER_REPO, QWEN4_35B_A3B_DESCRIBER_REPO,
            VISION_CAPTIONER_REPO,
        };
        use crate::memory_anchor::{
            AnchorRole, LlmVlmAnchor, LlmVlmAnchorGeometry, LlmVlmArchitectureFacts,
        };

        let store = packaged_memory_anchors().expect("packaged store");
        let registry = MinimumRegistry::default_providers();

        // 1. Qwen3.8-27B describe keeps its catalog `floor` basis until measured (E10).
        let qwen38 = json_obj(json!({
            "model": QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
        }));
        let q38_mlx = registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetBatchDescribe,
                &qwen38,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("Qwen3.8 MLX q4 floor")
            .clone();
        assert_eq!(q38_mlx.model_id, "vision_describe_qwen3_8_27b");
        assert_eq!(q38_mlx.tier, "q4");
        assert_eq!(q38_mlx.basis, EvidenceBasis::Floor);
        assert_eq!(q38_mlx.minimum_bytes, 27 * BYTES_PER_GIB);
        assert_eq!(q38_mlx.reserve_rule, MinimumReserveRule::IncludedInMinimum);

        let q38_candle = registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetBatchDescribe,
                &qwen38,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("Qwen3.8 Candle q4 floor")
            .clone();
        assert_eq!(q38_candle.basis, EvidenceBasis::Floor);
        assert_eq!(q38_candle.minimum_bytes, 21 * BYTES_PER_GIB);

        // 2. Qwen4-35B-A3B describe, Loop, Rewrite, FilmPlan, H3 expander, VisionCaptioner, Anubis.
        let qwen4 = json_obj(json!({ "model": QWEN4_35B_A3B_DESCRIBER_REPO, "variant": "q4" }));
        assert_eq!(
            registry
                .compute(&MinimumLookupContext::new(
                    &JobType::DatasetBatchDescribe,
                    &qwen4,
                    "mlx",
                    Some(store),
                ))
                .resolved()
                .expect("Qwen4 MLX q4")
                .minimum_bytes,
            32 * BYTES_PER_GIB
        );

        let loop_payload = json_obj(json!({
            "model": crate::loop_utility::MODEL_REPO,
            "variant": "q4",
        }));
        assert_eq!(
            registry
                .compute(&MinimumLookupContext::new(
                    &JobType::DatasetBatchDescribe,
                    &loop_payload,
                    "candle",
                    Some(store),
                ))
                .resolved()
                .expect("Loop Candle q4")
                .minimum_bytes,
            10 * BYTES_PER_GIB
        );

        let rewrite_qwen38 = json_obj(json!({
            "task": "rewrite",
            "model": QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
            "prompt": "a sunlit mountain cabin",
        }));
        assert_eq!(
            registry
                .compute(&MinimumLookupContext::new(
                    &JobType::PromptRefine,
                    &rewrite_qwen38,
                    "mlx",
                    Some(store),
                ))
                .resolved()
                .expect("Qwen3.8 Rewrite")
                .minimum_bytes,
            27 * BYTES_PER_GIB
        );

        let h3_expand = json_obj(json!({
            "task": "minimax_h3_image_expand",
            "prompt": "cinematic portrait",
        }));
        assert_eq!(
            registry
                .compute(&MinimumLookupContext::new(
                    &JobType::PromptRefine,
                    &h3_expand,
                    "candle",
                    Some(store),
                ))
                .resolved()
                .expect("H3 prompt expander q4")
                .minimum_bytes,
            24 * BYTES_PER_GIB
        );

        let vision_cap = json_obj(json!({ "model": VISION_CAPTIONER_REPO }));
        assert!(registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetBatchDescribe,
                &vision_cap,
                "mlx",
                Some(store),
            ))
            .resolved()
            .is_some());

        // 3. SenseNova-U1 VQA & Interleave: a resident-only packaged SenseNova store (where
        //    `bounded_attention` is implemented but no optimized endpoint is measured) must NOT
        //    supply an anchor-derived VQA minimum — it falls back to the catalog floor. Once a
        //    paired optimized endpoint is present, cross-mode E2 derivation resolves `AnchorDerived`.
        let vqa_payload = json_obj(json!({
            "model": "sensenova_u1_8b_infographic_v3",
            "variant": "q4",
            "question": "What is in the image?",
        }));
        let sn_key = ModelQuantKey::image(
            "sensenova_u1_8b_infographic_v3",
            AnchorBackend::Candle,
            "q4",
        );
        let mut resident_sn_store = store.clone();
        let sn_id = sn_key.canonical_id();
        let keep_resident = |anchor: &crate::memory_anchor::MemoryAnchor| {
            anchor.canonical_model_quant_id() != sn_id
                || anchor.anchor_role != Some(crate::memory_anchor::AnchorRole::Optimized)
        };
        resident_sn_store.anchors.retain(&keep_resident);
        resident_sn_store.regime_anchors.retain(keep_resident);
        let sn_pair = resident_sn_store.anchors_for_model_quant(&sn_key);
        assert!(
            sn_pair.resident.is_some() && sn_pair.optimized.is_none(),
            "SenseNova regression fixture has only its resident anchor"
        );
        let vqa_floor = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageVqa,
                &vqa_payload,
                "candle",
                Some(&resident_sn_store),
            ))
            .resolved()
            .expect("SenseNova VQA Candle q4 floor fallback")
            .clone();
        assert_eq!(vqa_floor.model_id, "sensenova_u1_8b_infographic_v3");
        assert_eq!(vqa_floor.tier, "q4");
        assert_eq!(vqa_floor.basis, EvidenceBasis::Floor);
        assert!(vqa_floor.source_anchor_id.is_none());

        let mut paired_sn_store = resident_sn_store.clone();
        let mut sn_opt = sn_pair
            .resident
            .expect("packaged sensenova_u1_8b_infographic_v3:candle:q4 resident")
            .clone();
        sn_opt.id =
            "regime:sensenova_u1_8b_infographic_v3:candle:q4:base:base:optimized:test".to_owned();
        sn_opt.regime = Some(crate::memory_calibration::AnchorRegime::Optimized);
        sn_opt.anchor_role = Some(crate::memory_anchor::AnchorRole::Optimized);
        sn_opt.measured_regime.attention_chunked = true;
        paired_sn_store.regime_anchors.push(sn_opt);
        let vqa_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageVqa,
                &vqa_payload,
                "candle",
                Some(&paired_sn_store),
            ))
            .resolved()
            .expect("SenseNova VQA Candle q4 paired optimized anchor")
            .clone();
        assert_eq!(vqa_min.model_id, "sensenova_u1_8b_infographic_v3");
        assert_eq!(vqa_min.tier, "q4");
        assert_eq!(vqa_min.basis, EvidenceBasis::AnchorDerived);
        assert!(vqa_min.minimum_bytes > 10 * BYTES_PER_GIB);

        // 4. JoyCaption abstains cleanly when unanchored (D3), and resolves when anchored.
        let joy_payload = json_obj(json!({
            "captioner": "joy_caption",
            "modelNameOrPath": JOYCAPTION_REPO,
        }));
        assert!(registry
            .compute(&MinimumLookupContext::new(
                &JobType::TrainingCaption,
                &joy_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .is_none());

        let mut anchored_store = store.clone();
        anchored_store.llm_vlm_anchors.push(LlmVlmAnchor {
            id: "joycaption_beta_one:mlx:default:optimized".to_owned(),
            model_quant_id: Some("joycaption_beta_one:mlx:default".to_owned()),
            model_id: "joycaption_beta_one".to_owned(),
            backend: AnchorBackend::Mlx,
            tier: "default".to_owned(),
            anchor_role: AnchorRole::ResidentAndOptimized,
            geometry: LlmVlmAnchorGeometry::new(512, 1024, 576, 1),
            architecture_facts: LlmVlmArchitectureFacts {
                num_layers: 32,
                num_kv_layers: None,
                num_kv_heads: 8,
                head_dim: 128,
                kv_dtype_bytes: 2,
                hidden_size: Some(4096),
                vision_activation_bytes_per_token: None,
            },
            peak_bytes: 18 * BYTES_PER_GIB,
            weights_bytes: Some(16 * BYTES_PER_GIB),
            kv_compression_engaged: false,
            speculative_draft_engaged: false,
            source_capture: None,
        });
        let joy_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::TrainingCaption,
                &joy_payload,
                "mlx",
                Some(&anchored_store),
            ))
            .resolved()
            .expect("anchored JoyCaption minimum")
            .clone();
        assert_eq!(joy_min.model_id, "joycaption_beta_one");
        assert_eq!(joy_min.minimum_bytes, 18 * BYTES_PER_GIB);
        assert_eq!(joy_min.basis, EvidenceBasis::Measured);

        // 5. No-model modes (`measureOnly` / `triggerOnly`) abstain cleanly.
        let measure_only = json_obj(json!({
            "model": QWEN38_27B_DESCRIBER_REPO,
            "measureOnly": true,
        }));
        assert!(registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetBatchDescribe,
                &measure_only,
                "mlx",
                Some(store),
            ))
            .resolved()
            .is_none());
        let trigger_only = json_obj(json!({
            "captioner": "joy_caption",
            "mode": "triggerOnly",
        }));
        assert!(registry
            .compute(&MinimumLookupContext::new(
                &JobType::TrainingCaption,
                &trigger_only,
                "mlx",
                Some(store),
            ))
            .resolved()
            .is_none());

        // 6. PromptRefine task normalization is case-insensitive, matching `RefineTask::from_payload`.
        let mixed_h3 = json_obj(json!({
            "task": "  MiniMax_H3_Image_Expand ",
            "variant": "q4",
            "prompt": "cinematic neon rain",
        }));
        let h3_target = resolve_llm_vlm_target(&JobType::PromptRefine, &mixed_h3, "mlx")
            .expect("mixed-case minimax_h3_image_expand resolves");
        assert_eq!(h3_target.model_id, "minimax_h3_image_pe");
        assert_eq!(h3_target.tier, "q4");

        let mixed_qwen_rewrite = json_obj(json!({
            "task": "QWEN_IMAGE_REWRITE",
            "prompt": "editorial portrait",
        }));
        let qwen_target =
            resolve_llm_vlm_target(&JobType::PromptRefine, &mixed_qwen_rewrite, "mlx")
                .expect("mixed-case qwen_image_rewrite resolves");
        assert_eq!(qwen_target.model_id, QWEN_PE_T2I_MODEL_ID);

        let mixed_describe = json_obj(json!({
            "task": "Image_Describe",
            "model": QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
        }));
        let describe_target =
            resolve_llm_vlm_target(&JobType::PromptRefine, &mixed_describe, "mlx")
                .expect("mixed-case image_describe resolves");
        assert!(describe_target.is_vision_task);
        assert_eq!(describe_target.image_count, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn synthetic_video_optimized_anchor(
        template: &crate::memory_anchor::MemoryAnchor,
        model_id: &str,
        family: &str,
        backend: AnchorBackend,
        tier: &str,
        mode: &str,
        width: u32,
        height: u32,
        frames: u32,
        denoise_peak: u64,
    ) -> crate::memory_anchor::MemoryAnchor {
        let mut anchor = template.clone();
        anchor.id = format!(
            "{model_id}:{}:{tier}:base:base:fixture-opt:imc-01",
            backend.as_key()
        );
        anchor.model_quant_id = Some(format!("{model_id}:{}:{tier}", backend.as_key()));
        anchor.model_id = model_id.to_owned();
        anchor.model_family = family.to_owned();
        anchor.route = model_id.to_owned();
        anchor.provider = model_id.to_owned();
        anchor.backend = backend;
        anchor.tier = tier.to_owned();
        anchor.transformer_variant = None;
        anchor.decoder = None;
        anchor.anchor_role = Some(crate::memory_anchor::AnchorRole::Optimized);
        anchor.mode = mode.to_owned();
        anchor.overlay = None;
        anchor.reference_count = 0;
        anchor.underived_reason = None;
        anchor.geometry = crate::memory_anchor::AnchorGeometry {
            width,
            height,
            frames,
            fps: None,
        };
        anchor.phase_active_peak_bytes = crate::memory_anchor::AnchorPhaseBytes {
            conditioning: denoise_peak / 2,
            denoise: denoise_peak,
            decode: denoise_peak * 3 / 4,
        };
        anchor.phase_allocator_envelope_bytes = Some(anchor.phase_active_peak_bytes);
        anchor.overall_allocator_envelope_bytes = denoise_peak;
        anchor.component_bytes = Some(ComponentBytes {
            conditioning: 4_000_000_000,
            transformer: 10_000_000_000,
            decoder: 1_000_000_000,
        });
        anchor.architecture_facts = Some(ArchitectureFacts {
            attention_heads: Some(32),
            head_dim: Some(128),
            transformer_blocks: Some(40),
            patch_size: Some(2),
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            vae_temporal_scale: Some(4),
            activation_dtype_width: Some(2),
        });
        anchor
    }

    #[test]
    fn vace_fun_submission_uses_the_calibrated_backend_default_tier() {
        let mut store = packaged_memory_anchors().expect("packaged store").clone();
        let template = store
            .anchors
            .iter()
            .find(|anchor| anchor.geometry.frames > 1)
            .expect("video fixture")
            .clone();
        let registry = MinimumRegistry::default_providers();
        let payload = json_obj(json!({
            "model": "wan_2_2_vace_fun_14b",
            "mode": "replace_person",
            "width": 832,
            "height": 480,
            "frames": 45
        }));
        for (backend, tier, peak) in [
            (AnchorBackend::Mlx, "q4", 20 * BYTES_PER_GIB),
            (AnchorBackend::Candle, "bf16", 40 * BYTES_PER_GIB),
        ] {
            let anchor = synthetic_video_optimized_anchor(
                &template,
                "wan_2_2_vace_fun_14b",
                "wan-video",
                backend,
                tier,
                "replace_person",
                832,
                480,
                45,
                peak,
            );
            let source_id = anchor.id.clone();
            store.regime_anchors.push(anchor);
            let decision = registry.compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &payload,
                backend.as_key(),
                Some(&store),
            ));
            let minimum = decision
                .resolved()
                .expect("planned VACE-Fun endpoint resolves for an ordinary submission");
            assert_eq!(minimum.tier, tier);
            assert_eq!(
                minimum.source_anchor_id.as_deref(),
                Some(source_id.as_str())
            );
        }
    }

    #[test]
    fn e2_video_optimized_anchor_scales_geometries_and_returns_exact_peak_at_anchor() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();

        // 1. Packaged optimized anchor: ltx_2_5 MLX bf16 distilled/conv (engages every
        //    capability-declared equivalent optimization). Exact anchor geometry returns
        //    `Measured` at the exact peak; larger geometry scales via `AnchorDerived`.
        let opt = store
            .optimized_anchor_for(&ModelQuantKey::video(
                "ltx_2_5",
                AnchorBackend::Mlx,
                "bf16",
                Some(Ltx25TransformerVariant::Distilled),
                Some(Ltx25Decoder::Conv),
            ))
            .expect("ltx_2_5 MLX bf16 distilled/conv optimized anchor");
        let anchor_payload = json_obj(json!({
            "model": "ltx_2_5",
            "mode": "text_to_video",
            "width": opt.geometry.width,
            "height": opt.geometry.height,
            "frames": opt.geometry.frames,
            "variant": "bf16",
            "advanced": { "transformerVariant": "distilled", "vaeDecoder": "conv" }
        }));
        let larger_payload = json_obj(json!({
            "model": "ltx_2_5",
            "mode": "text_to_video",
            "width": 1920,
            "height": 1088,
            "frames": 241,
            "variant": "bf16",
            "advanced": { "transformerVariant": "distilled", "vaeDecoder": "conv" }
        }));
        let min_anchor = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &anchor_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("ltx_2_5 MLX bf16 anchor min")
            .clone();
        let min_larger = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &larger_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("ltx_2_5 MLX bf16 larger min")
            .clone();

        assert_eq!(min_anchor.basis, EvidenceBasis::Measured);
        assert_eq!(
            min_anchor.minimum_bytes,
            opt.measured_peak_bytes(),
            "scaling back to anchor geometry must return exact anchor peak"
        );
        assert_eq!(min_larger.basis, EvidenceBasis::AnchorDerived);
        assert!(
            min_larger.minimum_bytes > min_anchor.minimum_bytes,
            "larger video geometry must yield larger minimum: {} vs {}",
            min_larger.minimum_bytes,
            min_anchor.minimum_bytes
        );

        // 2. D5 interim video minimum: ltx_2_5 Candle bf16 distilled/conv.
        let ltx25_candle = json_obj(json!({
            "model": "ltx_2_5",
            "mode": "text_to_video",
            "width": 1280,
            "height": 704,
            "frames": 145,
            "variant": "bf16",
            "advanced": { "transformerVariant": "distilled", "vaeDecoder": "conv" }
        }));
        let ltx25_candle_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &ltx25_candle,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("ltx_2_5 Candle bf16 D5 interim min")
            .clone();
        assert_eq!(ltx25_candle_min.basis, EvidenceBasis::AnchorDerived);
        assert!(ltx25_candle_min.minimum_bytes > 0);

        // 3. SCAIL-2 on Candle publishes a minimum only where the engine can run its low-memory
        //    composition: bf16 without adapters, at an admitted size and length.
        let scail_payload = json_obj(json!({
            "model": "scail2_14b",
            "mode": "animate_character",
            "width": 832,
            "height": 480,
            "frames": 77,
            "variant": "q4",
        }));
        for tier in ["q4", "q8", "bf16"] {
            let mut payload = scail_payload.clone();
            payload.insert("variant".to_owned(), json!(tier));
            let resolution = registry.compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &payload,
                "candle",
                Some(store),
            ));
            assert_eq!(resolution.resolved().is_some(), tier == "bf16", "{tier}");
        }
    }

    #[test]
    fn e2_video_provider_covers_comfyui_wan_family_delta_and_video_upscale() {
        let mut fixture_store = packaged_memory_anchors().expect("packaged store").clone();
        let template = fixture_store
            .anchors
            .iter()
            .find(|a| a.geometry.frames > 1)
            .expect("video anchor template")
            .clone();
        fixture_store.anchors.push(synthetic_video_optimized_anchor(
            &template,
            "wan_2_2_t2v_14b",
            "wan-video",
            AnchorBackend::Candle,
            "q8",
            "text_to_video",
            1280,
            720,
            81,
            24 * BYTES_PER_GIB,
        ));
        fixture_store.anchors.push(synthetic_video_optimized_anchor(
            &template,
            "seedvr2_upscaler",
            "seedvr2",
            AnchorBackend::Mlx,
            "fp16",
            "video_upscale",
            1920,
            1080,
            64,
            14 * BYTES_PER_GIB,
        ));
        let registry = MinimumRegistry::default_providers();

        // ComfyUI Wan (external_base_* with family "wan-video") resolves via wan_2_2_t2v_14b
        // and adjusts by the import record's weight byte delta.
        let comfyui_payload = json_obj(json!({
            "model": "external_base_wan_custom",
            "mode": "text_to_video",
            "width": 1280,
            "height": 720,
            "frames": 81,
            "variant": "q8",
            "modelManifestEntry": {
                "id": "external_base_wan_custom",
                "family": "wan-video",
                "sizeBytes": 17_000_000_000u64
            }
        }));
        let comfyui_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &comfyui_payload,
                "candle",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("ComfyUI Wan resolves via wan_2_2_t2v_14b family cell")
            .clone();
        assert_eq!(comfyui_min.model_id, "external_base_wan_custom");
        assert_eq!(comfyui_min.basis, EvidenceBasis::AnchorDerived);
        // Family component total is 15 GB, import size is 17 GB -> +2 GB delta over 24 GiB.
        assert_eq!(
            comfyui_min.minimum_bytes,
            24 * BYTES_PER_GIB + 2_000_000_000
        );

        // Video upscale (JobType::VideoUpscale) defaults to seedvr2_upscaler fp16.
        let upscale_payload = json_obj(json!({
            "targetWidth": 1920,
            "targetHeight": 1080,
            "frames": 64
        }));
        let upscale_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoUpscale,
                &upscale_payload,
                "mlx",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("VideoUpscale resolves seedvr2_upscaler minimum")
            .clone();
        assert_eq!(upscale_min.model_id, "seedvr2_upscaler");
        assert_eq!(upscale_min.basis, EvidenceBasis::Measured);
        assert_eq!(upscale_min.minimum_bytes, 14 * BYTES_PER_GIB);

        // Real VideoUpscalePanel payload shape ("model": "seedvr2_3b", "engine": "seedvr2",
        // "factor": 4) resolves "seedvr2_upscaler" at "fp16" with factor-scaled dimensions.
        let panel_2x = json_obj(json!({
            "sourceAssetId": "vid_1",
            "model": "seedvr2_3b",
            "engine": "seedvr2",
            "factor": 2,
            "sourceWidth": 960,
            "sourceHeight": 540,
            "frames": 64,
            "softness": 0
        }));
        let panel_2x_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoUpscale,
                &panel_2x,
                "mlx",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("VideoUpscalePanel 2x resolves seedvr2_upscaler fp16")
            .clone();
        assert_eq!(panel_2x_min.model_id, "seedvr2_upscaler");
        assert_eq!(panel_2x_min.tier, "fp16");
        assert_eq!(panel_2x_min.basis, EvidenceBasis::Measured);
        assert_eq!(panel_2x_min.minimum_bytes, 14 * BYTES_PER_GIB);

        let panel_4x = json_obj(json!({
            "sourceAssetId": "vid_1",
            "model": "seedvr2_3b",
            "engine": "seedvr2",
            "factor": 4,
            "sourceWidth": 960,
            "sourceHeight": 540,
            "frames": 64,
            "softness": 0
        }));
        let panel_4x_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoUpscale,
                &panel_4x,
                "mlx",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("VideoUpscalePanel 4x resolves seedvr2_upscaler fp16")
            .clone();
        assert_eq!(panel_4x_min.model_id, "seedvr2_upscaler");
        assert_eq!(panel_4x_min.tier, "fp16");
        assert_eq!(panel_4x_min.basis, EvidenceBasis::AnchorDerived);
        assert!(
            panel_4x_min.minimum_bytes > panel_2x_min.minimum_bytes,
            "factor=4 (3840x2160) must scale above factor=2 (1920x1080): {} vs {}",
            panel_4x_min.minimum_bytes,
            panel_2x_min.minimum_bytes
        );

        let seedvr2_alias = json_obj(json!({
            "model": "seedvr2",
            "targetWidth": 1920,
            "targetHeight": 1080,
            "frames": 64
        }));
        let seedvr2_alias_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoUpscale,
                &seedvr2_alias,
                "mlx",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("seedvr2 alias resolves seedvr2_upscaler fp16")
            .clone();
        assert_eq!(seedvr2_alias_min.model_id, "seedvr2_upscaler");
        assert_eq!(seedvr2_alias_min.tier, "fp16");

        // SCAIL-2 replace_person maps to canonical anchor mode "replacement".
        fixture_store.anchors.retain(|a| {
            !(a.model_id == "scail2_14b" && a.backend == AnchorBackend::Candle && a.tier == "q4")
        });
        fixture_store.regime_anchors.retain(|a| {
            !(a.model_id == "scail2_14b" && a.backend == AnchorBackend::Candle && a.tier == "q4")
        });
        fixture_store.anchors.push(synthetic_video_optimized_anchor(
            &template,
            "scail2_14b",
            "scail2",
            AnchorBackend::Mlx,
            "q4",
            "replacement",
            832,
            480,
            77,
            20 * BYTES_PER_GIB,
        ));
        let scail_replace = json_obj(json!({
            "model": "scail2_14b",
            "mode": "replace_person",
            "width": 832,
            "height": 480,
            "frames": 77,
            "variant": "q4"
        }));
        let scail_replace_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &scail_replace,
                "mlx",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("scail2_14b replace_person resolves against replacement anchor")
            .clone();
        assert_eq!(scail_replace_min.basis, EvidenceBasis::Measured);
        assert_eq!(scail_replace_min.minimum_bytes, 20 * BYTES_PER_GIB);
    }

    #[test]
    fn sw7423_audio_minimum_provider_scales_measured_anchor_linearly_in_tokens_for_yue_yue2_and_transcription(
    ) {
        use crate::memory_anchor::{AnchorRole, AudioMemoryAnchor};

        let mut store = packaged_memory_anchors()
            .expect("packaged store loads")
            .clone();
        store.audio_anchors = vec![
            AudioMemoryAnchor {
                id: "yue_en_cot:candle:q4:generate:opt".to_owned(),
                model_id: "yue_en_cot".to_owned(),
                backend: AnchorBackend::Candle,
                tier: "q4".to_owned(),
                mode: "generate".to_owned(),
                anchor_role: AnchorRole::Optimized,
                anchor_tokens: 3_100,
                anchor_duration_secs: Some(30),
                peak_bytes: 5_500_000_000,
                host_peak_bytes: None,
                bytes_per_token: 65_536,
                fixed_floor_bytes: Some(4_500_000_000),
                max_tokens: Some(16_384),
                source: None,
            },
            AudioMemoryAnchor {
                id: "yue2:mlx:q4:create:opt".to_owned(),
                model_id: "yue2".to_owned(),
                backend: AnchorBackend::Mlx,
                tier: "q4".to_owned(),
                mode: "create".to_owned(),
                anchor_role: AnchorRole::Optimized,
                anchor_tokens: 4_000,
                anchor_duration_secs: None,
                peak_bytes: 6_200_000_000,
                host_peak_bytes: None,
                bytes_per_token: 114_688,
                fixed_floor_bytes: Some(2_700_000_000),
                max_tokens: Some(24_576),
                source: None,
            },
            AudioMemoryAnchor {
                id: "yue2_transcription:candle:f32:transcribe:opt".to_owned(),
                model_id: "yue2_transcription".to_owned(),
                backend: AnchorBackend::Candle,
                tier: "f32".to_owned(),
                mode: "transcribe".to_owned(),
                anchor_role: AnchorRole::ResidentAndOptimized,
                anchor_tokens: 7_500, // 300 s * 25 Hz
                anchor_duration_secs: Some(300),
                peak_bytes: 4_100_000_000,
                host_peak_bytes: None,
                bytes_per_token: 131_072,
                fixed_floor_bytes: Some(2_800_000_000),
                max_tokens: Some(7_500),
                source: None,
            },
        ];

        let registry = MinimumRegistry::default_providers();

        // 1. YuE: larger maxNewTokensPerSegment scales linearly above smaller.
        let yue_small = json_obj(json!({
            "model": "yue_en_cot",
            "quantTier": "q4",
            "guidanceEnabled": false,
            "segments": 1,
            "maxNewTokensPerSegment": 1500,
            "prompt": "pop",
            "lyrics": "[verse]\nhi"
        }));
        let yue_large = json_obj(json!({
            "model": "yue_en_cot",
            "quantTier": "q4",
            "guidanceEnabled": false,
            "segments": 2,
            "maxNewTokensPerSegment": 3000,
            "prompt": "pop",
            "lyrics": "[verse]\nhi\n[chorus]\nyo"
        }));
        let m_small = registry
            .compute(&MinimumLookupContext::new(
                &JobType::AudioGenerate,
                &yue_small,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("yue small")
            .clone();
        let m_large = registry
            .compute(&MinimumLookupContext::new(
                &JobType::AudioGenerate,
                &yue_large,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("yue large")
            .clone();
        assert_eq!(m_small.basis, EvidenceBasis::AnchorDerived);
        assert_eq!(m_large.basis, EvidenceBasis::AnchorDerived);
        assert!(m_large.minimum_bytes > m_small.minimum_bytes);

        // 2. YuE2: larger semantic maxTokens yields strictly larger minimum.
        let yue2_small = json_obj(json!({
            "model": "yue2",
            "yue2": {
                "kind": "create",
                "tier": "q4",
                "planning": "off",
                "cfgScale": 1.0,
                "lyrics": "[verse]\nhello",
                "semanticSampling": { "maxTokens": 2000 }
            }
        }));
        let yue2_large = json_obj(json!({
            "model": "yue2",
            "yue2": {
                "kind": "create",
                "tier": "q4",
                "planning": "off",
                "cfgScale": 1.0,
                "lyrics": "[verse]\nhello",
                "semanticSampling": { "maxTokens": 8000 }
            }
        }));
        let y2_small = registry
            .compute(&MinimumLookupContext::new(
                &JobType::AudioGenerate,
                &yue2_small,
                "mlx",
                Some(&store),
            ))
            .resolved()
            .expect("yue2 small")
            .clone();
        let y2_large = registry
            .compute(&MinimumLookupContext::new(
                &JobType::AudioGenerate,
                &yue2_large,
                "mlx",
                Some(&store),
            ))
            .resolved()
            .expect("yue2 large")
            .clone();
        assert!(y2_large.minimum_bytes > y2_small.minimum_bytes);

        // 3. YuE2 transcription: exact 300 s anchor returns exact peak with basis Measured on HostRam.
        let tx_300 = json_obj(json!({
            "model": "yue2",
            "yue2": {
                "kind": "transcribe",
                "sourceAudioAssetId": "asset-rec-1",
                "transcription": { "maxSeconds": 300.0 }
            }
        }));
        let tx_60 = json_obj(json!({
            "model": "yue2",
            "yue2": {
                "kind": "transcribe",
                "sourceAudioAssetId": "asset-rec-1",
                "transcription": { "maxSeconds": 60.0 }
            }
        }));
        let m_tx_300 = registry
            .compute(&MinimumLookupContext::new(
                &JobType::AudioGenerate,
                &tx_300,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("tx 300")
            .clone();
        let m_tx_60 = registry
            .compute(&MinimumLookupContext::new(
                &JobType::AudioGenerate,
                &tx_60,
                "candle",
                Some(&store),
            ))
            .resolved()
            .expect("tx 60")
            .clone();
        assert_eq!(m_tx_300.domain, BudgetDomain::HostRam);
        assert_eq!(m_tx_300.basis, EvidenceBasis::Measured);
        assert_eq!(m_tx_300.minimum_bytes, 4_100_000_000);
        assert_eq!(m_tx_60.basis, EvidenceBasis::AnchorDerived);
        assert!(m_tx_60.minimum_bytes < m_tx_300.minimum_bytes);
    }

    #[test]
    fn sw7423_audio_and_other_model_providers_resolve_catalog_floors_without_files() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();

        // RefMod (create & batch) -> UnifiedMemory / DeviceVram floor.
        for job_type in [JobType::RefModCreate, JobType::RefModBatchCreate] {
            let payload = json_obj(json!({ "projectId": "p1", "refModId": "rm-1" }));
            let min = registry
                .compute(&MinimumLookupContext::new(
                    &job_type,
                    &payload,
                    "mlx",
                    Some(store),
                ))
                .resolved()
                .expect("refmod floor")
                .clone();
            assert_eq!(min.model_id, "minimax_h3_refmod");
            assert_eq!(min.domain, BudgetDomain::UnifiedMemory);
            assert_eq!(min.basis, EvidenceBasis::Floor);
            assert!(min.minimum_bytes > 2 * BYTES_PER_GIB);
        }

        // SAM3 (ImageSegment & DatasetSubjectMask) -> MLX q8 vs Candle f32 floor.
        for (backend, domain, expected_tier) in [
            ("mlx", BudgetDomain::UnifiedMemory, "q8"),
            ("candle", BudgetDomain::DeviceVram, "f32"),
        ] {
            for job_type in [JobType::ImageSegment, JobType::DatasetSubjectMask] {
                let payload = json_obj(json!({ "sourceAssetId": "a1" }));
                let min = registry
                    .compute(&MinimumLookupContext::new(
                        &job_type,
                        &payload,
                        backend,
                        Some(store),
                    ))
                    .resolved()
                    .expect("sam3 floor")
                    .clone();
                assert_eq!(min.model_id, "sam3_person_segment");
                assert_eq!(min.domain, domain);
                assert_eq!(min.tier, expected_tier);
                assert_eq!(min.basis, EvidenceBasis::Floor);
            }
        }

        // DatasetUpscale (x2 vs x4).
        let x2 = registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetUpscale,
                &json_obj(json!({ "factor": 2 })),
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("x2 floor")
            .clone();
        let x4 = registry
            .compute(&MinimumLookupContext::new(
                &JobType::DatasetUpscale,
                &json_obj(json!({ "factor": 4 })),
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("x4 floor")
            .clone();
        assert_eq!(x2.tier, "x2");
        assert_eq!(x4.tier, "x4");
        assert!(x4.minimum_bytes > x2.minimum_bytes);

        // ModelConvert (D9 a) -> routed on HostRam for both backends.
        for backend in ["mlx", "candle"] {
            let ltx = registry
                .compute(&MinimumLookupContext::new(
                    &JobType::ModelConvert,
                    &json_obj(json!({
                        "modelId": "ltx_2_3_eros",
                        "converter": "ltx_video",
                        "quantizeBits": 4
                    })),
                    backend,
                    Some(store),
                ))
                .resolved()
                .expect("ltx convert floor")
                .clone();
            assert_eq!(ltx.domain, BudgetDomain::HostRam);
            assert_eq!(ltx.reserve_rule, MinimumReserveRule::IncludedInMinimum);
            assert_eq!(ltx.tier, "q4");
            assert_eq!(ltx.minimum_bytes, 24 * BYTES_PER_GIB);
        }
    }

    #[test]
    fn mma3_ac2_imported_sdxl_checkpoint_minimum_adjusts_for_import_record_bytes_without_file_reads(
    ) {
        let store = packaged_memory_anchors().expect("packaged anchors");
        let registry = MinimumRegistry::default_providers();

        let base_sdxl = compute_image_cell_minimum(
            &ImageCellMinimumRequest {
                model_id: "sdxl",
                imported_family: None,
                imported_weight_bytes: None,
                imported_transformer_only: false,
                backend: "candle",
                tier: "bf16",
                width: 1024,
                height: 1024,
                batch: 1,
                reference_count: 0,
                overlay_bytes: 0,
                mode: "image_generation",
                exact_replay_pinned: false,
                unpriced_overlay: false,
            },
            store,
        )
        .resolved()
        .expect("packaged sdxl candle bf16 minimum")
        .clone();
        let sdxl_anchors = store.anchors_for_model_quant(&ModelQuantKey::image(
            "sdxl",
            AnchorBackend::Candle,
            "bf16",
        ));
        let anchor = [
            sdxl_anchors.optimized,
            sdxl_anchors.interim_source,
            sdxl_anchors.resident,
        ]
        .into_iter()
        .flatten()
        .find(|anchor| Some(anchor.id.as_str()) == base_sdxl.source_anchor_id.as_deref())
        .expect("selected SDXL candle BF16 anchor");
        let sdxl_components = anchor
            .component_bytes
            .expect("sdxl anchor must carry component bytes");
        let sdxl_total = sdxl_components.total();
        assert!(sdxl_total > 0, "sdxl anchor must have component bytes");
        let facts = anchor
            .resolved_architecture_facts()
            .expect("SDXL architecture");
        assert!(anchor.optimized_request_regime().staged);
        assert!(facts.transformer_blocks.is_none(), "SDXL uses a UNet");
        let mut scale = OptimizedImageScaleRequest::new(1024, 1024);
        scale.mode = Some("image_generation".into());
        let base_phases = if anchor.anchor_role.is_some_and(|role| role.is_optimized()) {
            anchor.scale_optimized_image_peak(&scale, facts)
        } else {
            anchor.derive_d5_interim_image_minimum(&scale, sdxl_components, facts)
        }
        .expect("selected SDXL phase estimates");
        assert_eq!(base_phases.peak_bytes(), base_sdxl.minimum_bytes);
        let expected_fused = |import_bytes: u64| {
            // A larger or smaller fused file changes the component share of each staged phase.
            // The conditioning, UNet and decoder do not all contribute to every phase peak.
            let phase = |peak: u64, component: u64| {
                let scaled = (u128::from(component) * u128::from(import_bytes))
                    .div_ceil(u128::from(sdxl_total)) as u64;
                peak.checked_sub(component).unwrap() + scaled
            };
            [
                phase(base_phases.conditioning, sdxl_components.conditioning),
                phase(base_phases.denoise, sdxl_components.transformer),
                phase(base_phases.decode, sdxl_components.decoder),
            ]
            .into_iter()
            .max()
            .unwrap()
        };

        // 1. Larger imported SDXL checkpoint (+1 GiB over packaged SDXL weights) via
        // `modelManifestEntry.importPlan.summary.sizeBytes`, pointing at a NON-EXISTENT path to
        // prove zero file reads.
        let delta = BYTES_PER_GIB;
        let larger_bytes = sdxl_total + delta;
        let larger_payload = json_obj(json!({
            "model": "imported_sdxl_pony_v6",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "modelPath": "/nonexistent/path/must/never/be/read/pony_v6.safetensors",
            "modelManifestEntry": {
                "id": "imported_sdxl_pony_v6",
                "modelFamily": "sdxl",
                "importPlan": {
                    "summary": {
                        "family": "sdxl",
                        "sizeBytes": larger_bytes
                    }
                }
            }
        }));
        let larger_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &larger_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("imported larger sdxl minimum")
            .clone();
        assert_eq!(
            larger_min.minimum_bytes,
            expected_fused(larger_bytes),
            "imported SDXL checkpoint minimum must price each staged component from import-record bytes"
        );
        assert!(larger_min.minimum_bytes >= base_sdxl.minimum_bytes);
        assert!(larger_min.minimum_bytes <= base_sdxl.minimum_bytes + delta);
        assert_eq!(larger_min.basis, EvidenceBasis::AnchorDerived);
        assert_eq!(larger_min.optimized_strategy, base_sdxl.optimized_strategy);
        assert_eq!(
            larger_min.optimized_parameters,
            base_sdxl.optimized_parameters
        );

        // 2. Smaller imported SDXL checkpoint (-512 MiB) via top-level `importPlan.sizeBytes`.
        let shrink = 512 * 1024 * 1024_u64;
        let smaller_bytes = sdxl_total - shrink;
        let smaller_payload = json_obj(json!({
            "model": "imported_sdxl_pruned",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "modelManifestEntry": {
                "id": "imported_sdxl_pruned",
                "family": "sdxl",
                "importPlan": {
                    "sizeBytes": smaller_bytes
                }
            }
        }));
        let smaller_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &smaller_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("imported smaller sdxl minimum")
            .clone();
        assert_eq!(smaller_min.minimum_bytes, expected_fused(smaller_bytes));
        assert!(smaller_min.minimum_bytes <= base_sdxl.minimum_bytes);
        assert!(smaller_min.minimum_bytes >= base_sdxl.minimum_bytes - shrink);
        assert_eq!(smaller_min.basis, EvidenceBasis::AnchorDerived);

        // 3. Exact matching bytes equals the sdxl cell minimum.
        let exact_payload = json_obj(json!({
            "model": "imported_sdxl_exact",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "modelManifestEntry": {
                "id": "imported_sdxl_exact",
                "importPlan": {
                    "summary": {
                        "family": "sdxl",
                        "sizeBytes": sdxl_total
                    }
                }
            }
        }));
        let exact_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &exact_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("imported exact sdxl minimum")
            .clone();
        assert_eq!(exact_min.minimum_bytes, base_sdxl.minimum_bytes);

        // 4. Transformer-only checkpoint (`"importSourceShape": "transformer_file"` + `"modelFamily"`)
        //    must adjust against `components.transformer`, NOT `components.total()`.
        assert!(
            sdxl_components.transformer > 0 && sdxl_components.transformer < sdxl_total,
            "sdxl packaged anchor must distinguish transformer bytes from total component bytes"
        );
        let transformer_delta = 512 * 1024 * 1024_u64;
        let imported_transformer_bytes = sdxl_components.transformer + transformer_delta;
        let transformer_payload = json_obj(json!({
            "model": "imported_sdxl_dit_only",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "modelManifestEntry": {
                "id": "imported_sdxl_dit_only",
                "modelFamily": "sdxl",
                "importSourceShape": "transformer_file",
                "sizeBytes": imported_transformer_bytes
            }
        }));
        assert!(is_imported_checkpoint_transformer_only(
            &transformer_payload
        ));
        assert_eq!(
            extract_imported_checkpoint_family(&transformer_payload).as_deref(),
            Some("sdxl")
        );
        let transformer_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &transformer_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("imported transformer_file sdxl minimum")
            .clone();
        assert_eq!(
            transformer_min.minimum_bytes,
            base_phases
                .conditioning
                .max(base_phases.denoise + transformer_delta)
                .max(base_phases.decode),
            "transformer_file import must adjust against components.transformer, not components.total()"
        );
        assert_ne!(
            transformer_min.minimum_bytes,
            expected_fused(imported_transformer_bytes),
            "transformer_file must not be treated as a fused full-model checkpoint"
        );

        // 5. Fused/complete shapes explicitly stay non-transformer-only.
        for shape in [
            "checkpoint",
            "fused",
            "fused_checkpoint",
            "complete",
            "comfy_ui_tree",
        ] {
            let fused = json_obj(json!({
                "modelManifestEntry": { "importSourceShape": shape }
            }));
            assert!(
                !is_imported_checkpoint_transformer_only(&fused),
                "shape {shape} must not be classified as transformer-only"
            );
        }
        for shape in [
            "transformer",
            "transformer_file",
            "transformer_directory",
            "dit",
            "unet",
            "diffusion_model",
        ] {
            let dit = json_obj(json!({
                "modelManifestEntry": { "importSourceShape": shape }
            }));
            assert!(
                is_imported_checkpoint_transformer_only(&dit),
                "shape {shape} must be classified as transformer-only"
            );
        }
    }

    #[test]
    fn mma3_image_minimum_provider_covers_detail_upscale_depth_dlss5_vector() {
        for job_type in [
            JobType::ImageGenerate,
            JobType::ImageEdit,
            JobType::ImageDetail,
            JobType::ImageUpscale,
            JobType::ImageDepth,
            JobType::ImageDlss5,
            JobType::VectorGenerate,
        ] {
            assert_eq!(
                MinimumJobKind::for_job_type(&job_type),
                Some(MinimumJobKind::Image),
                "{job_type:?} must classify as MinimumJobKind::Image"
            );
        }
        let store = packaged_memory_anchors().expect("packaged anchors");
        let registry = MinimumRegistry::default_providers();
        let detail_payload = json_obj(json!({
            "model": "sdxl",
            "width": 1024,
            "height": 1024,
            "variant": "bf16"
        }));
        let detail_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageDetail,
                &detail_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("ImageDetail resolves sdxl minimum")
            .clone();
        assert!(detail_min.minimum_bytes > 0);

        let kandinsky_payload = json_obj(json!({
            "engine": "kandinsky-imagesr",
            "factor": 2,
            "creativity": 4,
            "sourceAssetId": "src-1"
        }));
        let kandinsky_mlx = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageUpscale,
                &kandinsky_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("Kandinsky ImageUpscale resolves MLX floor")
            .clone();
        assert_eq!(kandinsky_mlx.model_id, "kandinsky_imagesr_2");
        assert_eq!(kandinsky_mlx.tier, "bf16");
        assert_eq!(kandinsky_mlx.minimum_bytes, gib_to_bytes(18.0));

        let kandinsky_candle = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageUpscale,
                &kandinsky_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("Kandinsky ImageUpscale resolves Candle floor")
            .clone();
        assert_eq!(kandinsky_candle.model_id, "kandinsky_imagesr_2");
        assert_eq!(kandinsky_candle.tier, "bf16");
        assert_eq!(kandinsky_candle.minimum_bytes, gib_to_bytes(14.0));
    }

    #[test]
    fn imported_smaller_transformer_preserves_unchanged_decoder_peak_on_staged_windowed_anchor() {
        let store = packaged_memory_anchors().expect("packaged anchors");
        let registry = MinimumRegistry::default_providers();

        let z_anchors = store.anchors_for_model_quant(&ModelQuantKey::image(
            "z_image",
            AnchorBackend::Mlx,
            "q4",
        ));
        let opt = z_anchors
            .optimized
            .expect("z_image mlx q4 packaged optimized anchor");
        let components = opt
            .resolved_component_bytes()
            .expect("z_image mlx q4 component bytes");
        let facts = opt
            .resolved_architecture_facts()
            .expect("z_image mlx q4 architecture facts");
        assert!(
            opt.optimized_request_regime().staged
                && opt.optimized_request_regime().transformer_window.is_some(),
            "z_image mlx q4 must be staged and transformer-windowed"
        );
        assert!(
            opt.phase_active_peak_bytes.decode > opt.phase_active_peak_bytes.denoise,
            "z_image mlx q4 optimized anchor must be decode-dominated"
        );

        let base = compute_image_cell_minimum(
            &ImageCellMinimumRequest {
                model_id: "z_image",
                imported_family: None,
                imported_weight_bytes: None,
                imported_transformer_only: false,
                backend: "mlx",
                tier: "q4",
                width: opt.geometry.width,
                height: opt.geometry.height,
                batch: 1,
                reference_count: 0,
                overlay_bytes: 0,
                mode: "image_generation",
                exact_replay_pinned: false,
                unpriced_overlay: false,
            },
            store,
        )
        .resolved()
        .expect("z_image mlx q4 base minimum")
        .clone();
        assert_eq!(base.minimum_bytes, opt.phase_active_peak_bytes.decode);

        // 1. A much smaller transformer-only import (-2 GiB vs family transformer) must NOT
        //    discount the unchanged decode peak on a staged/windowed anchor.
        let smaller_tx_bytes = components.transformer.saturating_sub(2 * BYTES_PER_GIB);
        assert!(smaller_tx_bytes > 0);
        let smaller_payload = json_obj(json!({
            "model": "imported_z_image_pruned_dit",
            "width": opt.geometry.width,
            "height": opt.geometry.height,
            "variant": "q4",
            "modelManifestEntry": {
                "id": "imported_z_image_pruned_dit",
                "modelFamily": "z_image",
                "importSourceShape": "transformer_file",
                "sizeBytes": smaller_tx_bytes
            }
        }));
        let smaller_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &smaller_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("smaller z_image transformer-only minimum")
            .clone();
        assert_eq!(
            smaller_min.minimum_bytes, opt.phase_active_peak_bytes.decode,
            "smaller transformer-only import must leave unchanged decoder peak intact"
        );
        assert_eq!(smaller_min.basis, EvidenceBasis::AnchorDerived);

        // 2. A moderately larger transformer-only import (+3 GiB total => ~100 MiB windowed at
        //    1/30 blocks) still stays below the decode peak, whereas a large enough increase whose
        //    windowed share pushes denoise past decode overtakes the peak cleanly.
        let blocks = u64::from(
            facts
                .transformer_blocks
                .expect("z_image transformer blocks"),
        );
        let moderate_payload = json_obj(json!({
            "model": "imported_z_image_moderate_dit",
            "width": opt.geometry.width,
            "height": opt.geometry.height,
            "variant": "q4",
            "modelManifestEntry": {
                "id": "imported_z_image_moderate_dit",
                "modelFamily": "z_image",
                "importSourceShape": "transformer_file",
                "sizeBytes": components.transformer + 3 * BYTES_PER_GIB
            }
        }));
        let moderate_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &moderate_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("moderate z_image transformer-only minimum")
            .clone();
        assert_eq!(
            moderate_min.minimum_bytes, opt.phase_active_peak_bytes.decode,
            "windowed transformer increase still below decode peak must keep decode as maximum"
        );

        let huge_tx_bytes = components.transformer + 60 * BYTES_PER_GIB;
        let huge_payload = json_obj(json!({
            "model": "imported_z_image_huge_dit",
            "width": opt.geometry.width,
            "height": opt.geometry.height,
            "variant": "q4",
            "modelManifestEntry": {
                "id": "imported_z_image_huge_dit",
                "modelFamily": "z_image",
                "importSourceShape": "transformer_file",
                "sizeBytes": huge_tx_bytes
            }
        }));
        let huge_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &huge_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("huge z_image transformer-only minimum")
            .clone();
        let expected_window_delta =
            windowed_transformer_bytes(huge_tx_bytes, Some(1), Some(blocks as u32))
                - windowed_transformer_bytes(components.transformer, Some(1), Some(blocks as u32));
        assert_eq!(
            huge_min.minimum_bytes,
            opt.phase_active_peak_bytes.denoise + expected_window_delta,
            "windowed transformer growth pushing denoise above decode must govern the new maximum"
        );
    }

    /// Codex PR #3665 P2 regression: `ImageMinimumProvider` must price the simultaneously resident
    /// execution batch (`effective_execution_batch`), never sequential output `count`:
    /// - ordinary single-prompt job with `count: 4` on a non-`nativeCountBatch` model (e.g.
    ///   `realvisxl`) executes 1 image at a time -> same minimum as `count: 1`;
    /// - native prompt batch (`prompts: ["a", "b"], count: 2`) executes 4 images at once -> strictly
    ///   higher minimum than batch 1;
    /// - model declaring `image.nativeCountBatch: true` with `count: 3` executes 3 images at once
    ///   -> strictly higher minimum than batch 1.
    #[test]
    fn image_minimum_prices_execution_batch_not_sequential_output_count() {
        let store = packaged_memory_anchors().expect("packaged anchors");
        let registry = MinimumRegistry::default_providers();

        // 1. Sequential `count > 1` on untiled `realvisxl:candle:bf16` (no `nativeCountBatch`):
        //    must stay at execution batch 1 (never 4x untiled decoder workspace).
        let single_payload = json_obj(json!({
            "model": "realvisxl",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "count": 1
        }));
        let sequential_four_payload = json_obj(json!({
            "model": "realvisxl",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "count": 4
        }));
        let single_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &single_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("realvisxl count=1 minimum")
            .minimum_bytes;
        let sequential_four_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &sequential_four_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("realvisxl count=4 minimum")
            .minimum_bytes;
        assert_eq!(
            sequential_four_min, single_min,
            "sequential count=4 without nativeCountBatch must price execution batch 1, not 4"
        );

        // 2. Native multi-prompt batch (`prompts: ["a", "b"], count: 2` => 4 resident images):
        //    must price strictly above batch 1.
        let prompt_batch_payload = json_obj(json!({
            "model": "realvisxl",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "prompt": "a",
            "prompts": ["a", "b"],
            "count": 2
        }));
        let prompt_batch_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &prompt_batch_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("realvisxl prompt batch minimum")
            .minimum_bytes;
        assert!(
            prompt_batch_min > single_min,
            "native prompt batch (2 prompts x count 2 = batch 4) must exceed single-image minimum ({prompt_batch_min} vs {single_min})"
        );

        // 3. Native count batch (`image.nativeCountBatch: true`, count: 3 => 3 resident images):
        //    must price strictly above batch 1.
        let native_count_payload = json_obj(json!({
            "model": "realvisxl",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "count": 3,
            "modelManifestEntry": {
                "id": "realvisxl",
                "image": { "nativeCountBatch": true }
            }
        }));
        let native_count_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::ImageGenerate,
                &native_count_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("nativeCountBatch count=3 minimum")
            .minimum_bytes;
        assert!(
            native_count_min > single_min,
            "nativeCountBatch=true count=3 must price batch 3 above single-image minimum ({native_count_min} vs {single_min})"
        );
    }

    /// Krea 2 fine-tunes price off the Raw cell. Before its optimized anchor was measured, the
    /// interim derivation put a 1664x2496 render at 71 GiB (185 GiB when the worker multiplied by
    /// the image count), so every job warned on a 96 GB card that renders it at ~40 GiB.
    #[test]
    fn a_derived_image_minimum_never_exceeds_the_measured_resident_price() {
        let store = packaged_memory_anchors().expect("packaged anchors");
        let resident = store
            .anchors_for_model_quant(&ModelQuantKey::image(
                "krea_2_raw",
                AnchorBackend::Candle,
                "bf16",
            ))
            .resident
            .expect("krea_2_raw bf16 resident anchor");
        let growth = store
            .resident_growth("krea_2_raw", AnchorBackend::Candle)
            .expect("krea_2_raw resident pair");
        let transformer = resident
            .resolved_component_bytes()
            .expect("component bytes")
            .transformer;
        let minimum_from = |target_store: &MemoryAnchorStore,
                            width,
                            height,
                            reference_count,
                            overlay_bytes,
                            import: Option<u64>| {
            compute_image_cell_minimum(
                &ImageCellMinimumRequest {
                    model_id: "my_fine_tune",
                    imported_family: Some("krea_2"),
                    imported_weight_bytes: import,
                    imported_transformer_only: true,
                    backend: "candle",
                    tier: "bf16",
                    width,
                    height,
                    batch: 1,
                    reference_count,
                    overlay_bytes,
                    mode: "text_to_image",
                    exact_replay_pinned: false,
                    unpriced_overlay: false,
                },
                target_store,
            )
            .resolved()
            .expect("imported krea minimum")
            .clone()
        };
        let measured = growth
            .price(resident, 1664, 2496, 1, None, false)
            .expect("inside the measured pair")
            .peak_bytes();

        // Packaged store with capability-derived D5 interim optimizations stays well below the
        // measured resident ceiling.
        let packaged_plain = minimum_from(store, 1664, 2496, 0, 0, None);
        assert!(packaged_plain.minimum_bytes <= measured);
        assert_eq!(packaged_plain.basis, EvidenceBasis::AnchorDerived);
        assert!(packaged_plain.minimum_bytes < gib_to_bytes(45.0));

        // When a cell's single-anchor derivation WOULD exceed the measured resident pair (e.g.
        // without deeper optimization measures), `measured_resident_ceiling` clamps it exactly to
        // `measured` while still charging adapters and checkpoint weight deltas in full.
        let mut unoptimized_store = store.clone();
        unoptimized_store.anchors.retain(|a| {
            !(a.model_id == "krea_2_raw" && a.backend == AnchorBackend::Candle && a.tier == "bf16")
        });
        unoptimized_store.regime_anchors.retain(|a| {
            !(a.model_id == "krea_2_raw"
                && a.backend == AnchorBackend::Candle
                && a.tier == "bf16"
                && a.anchor_role.is_some_and(|role| role.is_optimized()))
        });
        assert!(unoptimized_store
            .anchors_for_model_quant(&ModelQuantKey::image(
                "krea_2_raw",
                AnchorBackend::Candle,
                "bf16",
            ))
            .optimized
            .is_none());
        for anchor in &mut unoptimized_store.regime_anchors {
            if anchor.model_id == "krea_2_raw"
                && anchor.backend == AnchorBackend::Candle
                && anchor.tier == "bf16"
            {
                anchor.implemented_measures = Some(crate::memory_anchor::AnchorMeasuredRegime {
                    decode_tiled: false,
                    transformer_windowed: false,
                    staged: false,
                    attention_chunked: false,
                });
            }
        }
        let minimum = |width, height, reference_count, overlay_bytes, import: Option<u64>| {
            minimum_from(
                &unoptimized_store,
                width,
                height,
                reference_count,
                overlay_bytes,
                import,
            )
        };

        let plain = minimum(1664, 2496, 0, 0, None);
        assert_eq!(plain.minimum_bytes, measured);
        assert_eq!(plain.basis, EvidenceBasis::AnchorDerived);
        assert_eq!(
            plain.source_anchor_id.as_deref(),
            Some(resident.id.as_str())
        );
        assert!(plain.minimum_bytes < gib_to_bytes(45.0));

        // Adapters and a heavier checkpoint still charge in full.
        let gib = gib_to_bytes(1.0);
        assert_eq!(
            minimum(1664, 2496, 0, 2 * gib, None).minimum_bytes,
            measured + 2 * gib
        );
        assert_eq!(
            minimum(1664, 2496, 0, 0, Some(transformer + gib)).minimum_bytes,
            measured + gib
        );

        // Neither an unmeasured shape nor a size past the pair is bounded by it.
        assert!(minimum(1664, 2496, 1, 0, None).minimum_bytes > measured);
        assert!(minimum(4096, 4096, 0, 0, None).minimum_bytes > gib_to_bytes(100.0));
    }
}
