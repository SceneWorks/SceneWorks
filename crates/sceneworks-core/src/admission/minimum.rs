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

use crate::contracts::{JobType, JsonObject};
use crate::image_request::ordered_image_reference_ids_for_model;
use crate::memory_anchor::{
    gib_to_bytes, inference_canvas, AnchorBackend, MemoryAnchorStore, ModelQuantKey,
    OptimizedImageScaleRequest, RequestRegime, MLX_OS_APP_RESERVE_GB,
};
use crate::model_artifacts::artifact_selection::requested_runtime_variant_typed;
use crate::resolved_options::{RouteField, RouteOptionFacts};
use crate::training::iris::{
    curricula, iris_full_activation_checkpointing, iris_objective_memory_floor,
    is_iris_training_kernel, IrisObjective,
};
use crate::training::TrainingConfig;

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
    /// MMA-1 registers [`ImageMinimumProvider`] and [`IrisTrainingMinimumProvider`].
    /// Subsequent lane items (`MMA-4`..`MMA-7`) register their providers here.
    pub fn default_providers() -> Self {
        Self::new(vec![
            Box::new(ImageMinimumProvider),
            Box::new(IrisTrainingMinimumProvider),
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
        "chroma" | "chroma1" | "chroma1_hd" => Some("chroma1_hd"),
        "ideogram" | "ideogram_4" | "ideogram-4" => Some("ideogram_4"),
        "kolors" => Some("kolors"),
        "minimax_h3" | "minimax-h3" | "minimax_h3_image" => Some("minimax_h3_image"),
        _ => None,
    }
}

/// Adjust a family cell's minimum bytes by the difference between an imported checkpoint's
/// recorded weight bytes and the family anchor's corresponding component bytes (`E2`).
fn adjust_minimum_by_import_weight_delta(
    family_minimum_bytes: u64,
    import_weight_bytes: u64,
    family_component_bytes: u64,
) -> u64 {
    if family_component_bytes == 0 || import_weight_bytes == 0 {
        return family_minimum_bytes;
    }
    if import_weight_bytes >= family_component_bytes {
        family_minimum_bytes.saturating_add(import_weight_bytes - family_component_bytes)
    } else {
        family_minimum_bytes
            .saturating_sub(family_component_bytes - import_weight_bytes)
            .max(1)
    }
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
    let direct_anchors = store.anchors_for_model_quant(&direct_key);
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

    // 1. Measured optimized anchor (preferred; E1 + E2).
    if let Some(opt) = anchors.optimized {
        let facts = opt.resolved_architecture_facts().unwrap_or_default();
        let Some(derived) = opt.scale_optimized_image_peak(&scale_req, facts) else {
            return MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: format!("optimized anchor {} could not scale request", opt.id),
            };
        };
        let (optimized_strategy, optimized_parameters) =
            optimized_composition_from_regime(opt.optimized_request_regime());
        let mut minimum_bytes = derived.peak_bytes();
        let mut basis = {
            let req_canvas = inference_canvas(&opt.provider, request.width, request.height);
            let anc_canvas =
                inference_canvas(&opt.provider, opt.geometry.width, opt.geometry.height);
            let exact_anchor_match = !imported_from_family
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
                let family_ref = if request.imported_transformer_only {
                    components.transformer
                } else {
                    components.total()
                };
                minimum_bytes =
                    adjust_minimum_by_import_weight_delta(minimum_bytes, import_bytes, family_ref);
            }
        }
        return MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::Image,
            model_id: request.model_id.to_owned(),
            tier: request.tier.to_owned(),
            backend: backend_key.to_owned(),
            domain,
            minimum_bytes,
            basis,
            source_anchor_id: Some(opt.id.clone()),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: request.exact_replay_pinned,
            unpriced_overlay: request.unpriced_overlay,
            optimized_strategy,
            optimized_parameters,
        });
    }

    // 2. D5 interim minimum: derive optimized composition from a derivable resident/staged
    //    anchor using its recorded component bytes and architecture facts (zero file reads).
    if let Some(base) = anchors.resident.or(anchors.interim_source) {
        if let (Some(components), Some(facts)) = (
            base.resolved_component_bytes(),
            base.resolved_architecture_facts(),
        ) {
            if let Some(derived) =
                base.derive_d5_interim_image_minimum(&scale_req, components, facts)
            {
                let (optimized_strategy, optimized_parameters) =
                    optimized_composition_from_regime(base.optimized_request_regime());
                let mut minimum_bytes = derived.peak_bytes();
                if imported_from_family {
                    if let Some(import_bytes) = request.imported_weight_bytes {
                        let family_ref = if request.imported_transformer_only {
                            components.transformer
                        } else {
                            components.total()
                        };
                        minimum_bytes = adjust_minimum_by_import_weight_delta(
                            minimum_bytes,
                            import_bytes,
                            family_ref,
                        );
                    }
                }
                return MinimumResolution::Resolved(ComputedMinimum {
                    job_kind: MinimumJobKind::Image,
                    model_id: request.model_id.to_owned(),
                    tier: request.tier.to_owned(),
                    backend: backend_key.to_owned(),
                    domain,
                    minimum_bytes,
                    basis: EvidenceBasis::AnchorDerived,
                    source_anchor_id: Some(base.id.clone()),
                    reserve_rule: MinimumReserveRule::BackendDefault,
                    exact_replay_pinned: request.exact_replay_pinned,
                    unpriced_overlay: request.unpriced_overlay,
                    optimized_strategy,
                    optimized_parameters,
                });
            }
        }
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
        let batch = ctx
            .payload
            .get("count")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(1)
            .max(1);
        let reference_count = extract_image_reference_count(&model_id, ctx.payload);
        let (overlay_bytes, unpriced_overlay) = extract_image_overlay_bytes(ctx.payload);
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

        Some(compute_image_cell_minimum(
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
        ))
    }
}

/// Iris-3B training [`MinimumProvider`] (`SW-7417`, `E3`, `E10`).
///
/// Reads the catalog Iris floor table (`basis: Floor`, kept until the MMA-9 campaign measures
/// Iris training anchors) including `ranks_per_device`, REPA teacher, activation checkpointing,
/// and task objectives. Never touches model files on disk.
pub struct IrisTrainingMinimumProvider;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct IrisPlanTargetRef {
    kernel: String,
    base_model: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct IrisPlanRef {
    target: IrisPlanTargetRef,
    config: TrainingConfig,
}

impl MinimumProvider for IrisTrainingMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::Training
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        if !matches!(ctx.job_type, JobType::LoraTrain) {
            return None;
        }
        if ctx
            .payload
            .get("dryRun")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return None;
        }
        let plan: IrisPlanRef = serde_json::from_value(ctx.payload.get("plan")?.clone()).ok()?;
        if !is_iris_training_kernel(&plan.target.kernel) {
            return None;
        }
        let lane = normalize_backend(ctx.backend)?;
        let domain = if lane == "mlx" {
            BudgetDomain::UnifiedMemory
        } else {
            BudgetDomain::DeviceVram
        };
        let Some(objective) = IrisObjective::from_base_model(&plan.target.base_model) else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Training),
                reason: format!(
                    "unknown Iris training base model {}",
                    plan.target.base_model
                ),
            });
        };
        let floor = if objective == IrisObjective::Generation {
            curricula::iris_run_memory_floor(lane, &plan.config, ctx.visible_devices)
        } else {
            iris_objective_memory_floor(objective, lane, &plan.config)
        };
        let Some(floor) = floor else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Training),
                reason: format!(
                    "no Iris training floor declared for {} on {lane}",
                    plan.target.base_model
                ),
            });
        };
        let tier =
            iris_training_tier_label(&plan.target.kernel, &plan.target.base_model, &plan.config);
        let minimum_bytes = u64::from(floor.gib).saturating_mul(BYTES_PER_GIB);
        // Iris MLX floors are judged against unified memory minus `MLX_OS_APP_RESERVE_GB` (4.0 GiB),
        // whereas Iris Candle floors already fold dedicated-VRAM allocator slack into each table row.
        let reserve_rule = if lane == "mlx" {
            MinimumReserveRule::AtLeastBytes(gib_to_bytes(MLX_OS_APP_RESERVE_GB))
        } else {
            MinimumReserveRule::IncludedInMinimum
        };
        Some(MinimumResolution::Resolved(ComputedMinimum {
            job_kind: MinimumJobKind::Training,
            model_id: plan.target.base_model,
            tier,
            backend: lane.to_owned(),
            domain,
            minimum_bytes,
            basis: EvidenceBasis::Floor,
            source_anchor_id: None,
            reserve_rule,
            exact_replay_pinned: false,
            unpriced_overlay: false,
            optimized_strategy: MemoryStrategy::Resident,
            optimized_parameters: MemoryStrategyParameters::default(),
        }))
    }
}

fn iris_training_tier_label(kernel: &str, base_model: &str, config: &TrainingConfig) -> String {
    let is_full =
        crate::resolved_options::TrainingExecutionOptions::for_config(config, kernel, base_model)
            .map(|opts| opts.common.network_type.eq_ignore_ascii_case("full"))
            .unwrap_or_else(|_| {
                config
                    .advanced
                    .get("networkType")
                    .or_else(|| config.advanced.get("network_type"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("full"))
            });
    if is_full {
        if iris_full_activation_checkpointing(config) {
            "full_ac".to_owned()
        } else {
            "full".to_owned()
        }
    } else {
        "adapter".to_owned()
    }
}

/// Whether today's refusal rule for a lane can evaluate from catalog data alone before the source
/// guard (`E3`, `D12`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreGuardRefusalEligibility {
    /// Today's refusal rule reads only catalog data and can refuse before the source guard
    /// (e.g. Iris training, Qwen3.8 describer, Loop, SenseNova, SVD).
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
        JobType::ImageUpscale => Some("iris_3b_restore".to_owned()),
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
        JobType::ImageUpscale | JobType::ImageDepth => Some("fp16".to_owned()),
        JobType::ImageDlss5 => Some("native".to_owned()),
        JobType::VectorGenerate => Some("bf16".to_owned()),
        _ => None,
    }
}

fn extract_image_tier(payload: &JsonObject) -> Option<String> {
    let top_variant = payload
        .get("variant")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let advanced = payload.get("advanced").and_then(Value::as_object);
    let named_tier = advanced
        .and_then(|adv| adv.get("quantTier").or_else(|| adv.get("quant")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let bits = advanced
        .and_then(|adv| adv.get("mlxQuantize"))
        .and_then(Value::as_i64);

    if let Some(tier) = requested_runtime_variant_typed(top_variant, named_tier, bits) {
        return Some(tier);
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

fn has_exact_replay_memory_pin(payload: &JsonObject) -> bool {
    let facts = RouteOptionFacts::from_payload_syntax(payload);
    matches!(
        facts.memory_strategy,
        RouteField::Valid(ref strategy) if strategy.exact_replay_pin().is_some()
    )
}

#[cfg(test)]
mod tests {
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
                    assert!(
                        pair.resident.is_none(),
                        "Candle staged lane-default row is NOT the resident anchor (§2)"
                    );
                    assert!(pair.interim_source.is_some());
                }
            }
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
            "count": 2,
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
        assert_eq!(flux_t2i_min.basis, EvidenceBasis::AnchorDerived);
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
        let anchor = sdxl_anchors
            .optimized
            .or(sdxl_anchors.interim_source)
            .or(sdxl_anchors.resident)
            .expect("sdxl candle bf16 anchor");
        let sdxl_components = anchor
            .component_bytes
            .expect("sdxl anchor must carry component bytes");
        let sdxl_total = sdxl_components.total();
        assert!(sdxl_total > 0, "sdxl anchor must have component bytes");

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
            base_sdxl.minimum_bytes + delta,
            "imported SDXL checkpoint minimum must equal sdxl cell minimum adjusted by import-record bytes"
        );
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
        assert_eq!(smaller_min.minimum_bytes, base_sdxl.minimum_bytes - shrink);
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
            base_sdxl.minimum_bytes + transformer_delta,
            "transformer_file import must adjust against components.transformer, not components.total()"
        );
        assert_ne!(
            transformer_min.minimum_bytes,
            base_sdxl
                .minimum_bytes
                .saturating_sub(sdxl_total.saturating_sub(imported_transformer_bytes)),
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
    }
}
