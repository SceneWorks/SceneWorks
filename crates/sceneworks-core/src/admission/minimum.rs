//! Minimum-memory admission seam (`SW-7417` / `MMA-1`).
//!
//! Pure, cfg-free shared seam for minimum-memory admission across every job lane:
//! - [`MinimumProvider`] per job kind (`E1`, `E2`), backed by the packaged anchor store with zero
//!   model-file reads and zero loader-closure currency checks (`E7`).
//! - [`RefusalRuleProvider`] per lane (`D8`, `D12`, `E3`, `E10`), encapsulating each lane's exact
//!   legacy refusal rule so no request admitted today is ever newly refused.
//! - [`evaluate_pre_guard_minimum`] for the worker pre-source-guard check (`E3`).
//! - [`evaluate_submit_capacity_minimum`] for the API submit-time capacity check (`E4`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contracts::{JobType, JsonObject};
use crate::image_request::ordered_image_reference_ids_for_model;
use crate::memory_anchor::{
    gib_to_bytes, inference_canvas, AnchorBackend, MemoryAnchorStore, ModelQuantKey,
    OptimizedImageScaleRequest, OptimizedVideoScaleRequest, MLX_OS_APP_RESERVE_GB,
};
use crate::memory_calibration::{Ltx25Decoder, Ltx25TransformerVariant};
use crate::model_artifacts::artifact_selection::requested_runtime_variant_typed;
use crate::resolved_options::{RouteField, RouteOptionFacts};
use crate::training::iris::{
    curricula, iris_full_activation_checkpointing, iris_objective_memory_floor,
    is_iris_training_kernel, IrisObjective,
};
use crate::training::TrainingConfig;
use crate::video_request::video_frame_count;

use super::{
    AdmissionPhase, AdmissionRefusal, BackendBudget, BudgetDomain, DomainBudget, EvidenceBasis,
    MemoryWarning, MemoryWarningPhase,
};

const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Smallest physical-card class (GiB) that can contain the measured SVD-XT default-profile peak
/// (17.521 GiB in UNet on RTX PRO 4500, sc-14625).
///
/// Retained as the input of today's Candle SVD refusal rule (`E10`) and as the pre-campaign
/// `EvidenceBasis::Floor` fallback when no SVD anchor exists in the packaged store yet.
pub const SVD_VALIDATED_PROFILE_MIN_VRAM_GB: f64 = 18.0;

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
            | JobType::ImageUpscale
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
    /// Registers [`ImageMinimumProvider`], [`VideoMinimumProvider`], and
    /// [`IrisTrainingMinimumProvider`]. Subsequent lane items register their providers here.
    pub fn default_providers() -> Self {
        Self::new(vec![
            Box::new(ImageMinimumProvider),
            Box::new(VideoMinimumProvider),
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

/// Image-lane [`MinimumProvider`] (`SW-7417`, `E1`, `E2`, `D5`, `E7`).
///
/// Uses the two-anchor lookup (`ModelQuantKey`) against the packaged anchor store with zero
/// model-file reads and zero currency checks. Scales a measured optimized anchor to the request
/// geometry (`width`, `height`, `batch`, references, overlays); when only a resident/staged anchor
/// is present with recorded `component_bytes` and `architecture_facts`, derives the D5 interim
/// minimum.
pub struct ImageMinimumProvider;

impl MinimumProvider for ImageMinimumProvider {
    fn job_kind(&self) -> MinimumJobKind {
        MinimumJobKind::Image
    }

    fn compute_minimum(&self, ctx: &MinimumLookupContext<'_>) -> Option<MinimumResolution> {
        if !matches!(
            ctx.job_type,
            JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail
        ) {
            return None;
        }
        let backend_key = normalize_backend(ctx.backend)?;
        let anchor_backend = match backend_key {
            "mlx" => AnchorBackend::Mlx,
            "candle" => AnchorBackend::Candle,
            _ => {
                return Some(MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::Image),
                    reason: format!("unsupported backend {}", ctx.backend),
                });
            }
        };
        let domain = match anchor_backend {
            AnchorBackend::Mlx => BudgetDomain::UnifiedMemory,
            AnchorBackend::Candle => BudgetDomain::DeviceVram,
        };
        let Some(model_id) = extract_image_model_id(ctx.payload) else {
            return Some(MinimumResolution::None {
                job_kind: Some(MinimumJobKind::Image),
                reason: "image payload names no catalog model id".to_owned(),
            });
        };
        let Some(tier) = extract_image_tier(ctx.payload) else {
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
        let key = ModelQuantKey::image(&model_id, anchor_backend, &tier);
        let anchors = store.anchors_for_model_quant(&key);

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

        let mut scale_req = OptimizedImageScaleRequest::new(width, height);
        scale_req.batch = batch;
        scale_req.reference_count = reference_count;
        scale_req.overlay_bytes = overlay_bytes;
        scale_req.mode = Some(mode.to_owned());

        // 1. Measured optimized anchor (preferred; E1 + E2).
        if let Some(opt) = anchors.optimized {
            let facts = opt.resolved_architecture_facts().unwrap_or_default();
            let Some(derived) = opt.scale_optimized_image_peak(&scale_req, facts) else {
                return Some(MinimumResolution::None {
                    job_kind: Some(MinimumJobKind::Image),
                    reason: format!("optimized anchor {} could not scale request", opt.id),
                });
            };
            let req_canvas = inference_canvas(&opt.provider, width, height);
            let anc_canvas =
                inference_canvas(&opt.provider, opt.geometry.width, opt.geometry.height);
            let exact_anchor_match = req_canvas == anc_canvas
                && batch == 1
                && reference_count == opt.reference_count
                && overlay_bytes == 0
                && mode == opt.mode;
            let basis = if exact_anchor_match {
                EvidenceBasis::Measured
            } else {
                EvidenceBasis::AnchorDerived
            };
            return Some(MinimumResolution::Resolved(ComputedMinimum {
                job_kind: MinimumJobKind::Image,
                model_id,
                tier,
                backend: backend_key.to_owned(),
                domain,
                minimum_bytes: derived.peak_bytes(),
                basis,
                source_anchor_id: Some(opt.id.clone()),
                reserve_rule: MinimumReserveRule::BackendDefault,
                exact_replay_pinned,
                unpriced_overlay,
            }));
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
                    return Some(MinimumResolution::Resolved(ComputedMinimum {
                        job_kind: MinimumJobKind::Image,
                        model_id,
                        tier,
                        backend: backend_key.to_owned(),
                        domain,
                        minimum_bytes: derived.peak_bytes(),
                        basis: EvidenceBasis::AnchorDerived,
                        source_anchor_id: Some(base.id.clone()),
                        reserve_rule: MinimumReserveRule::BackendDefault,
                        exact_replay_pinned,
                        unpriced_overlay,
                    }));
                }
            }
        }

        Some(MinimumResolution::None {
            job_kind: Some(MinimumJobKind::Image),
            reason: format!(
                "no optimized or derivable anchor for {model_id} ({backend_key}/{tier})"
            ),
        })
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
    let anchors = store.anchors_for_model_quant(&key);

    if let Some(opt) = anchors.optimized {
        let facts = opt.resolved_architecture_facts().unwrap_or_default();
        let mut scale_req =
            OptimizedVideoScaleRequest::new(query.width, query.height, query.frames);
        scale_req.overlay_bytes = query.overlay_bytes;
        scale_req.mode = Some(canonical_mode.to_owned());
        let derived = opt.scale_optimized_video_peak(&scale_req, facts)?;
        let exact_anchor_match = query.width == opt.geometry.width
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

    if let Some(base) = anchors.resident.or(anchors.interim_source) {
        if base.underived_reason.is_none() {
            if let Some(derived) = base.derive_d5_interim_video_minimum(
                query.width,
                query.height,
                query.frames,
                Some(canonical_mode),
                query.overlay_bytes,
            ) {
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
        }
    }

    None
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
/// Wan, LTX-2.3, LTX-2.5, MiniMax-H3, SCAIL-2, VACE-Fun, Bernini, Krea Realtime, Mochi, SVD,
/// ComfyUI Wan (external Wan checkpoints via the `wan_2_2_t2v_14b` family cell), and SeedVR2 video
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
        let tier = extract_video_tier(ctx.payload, &model_id);
        let (width, height) = extract_video_dimensions(ctx.job_type, ctx.payload, &model_id);
        let frames = extract_video_frames(ctx.job_type, ctx.payload, &model_id);
        let mode = extract_video_mode(ctx.job_type, ctx.payload, &model_id);
        let (transformer_variant, decoder) = extract_ltx25_axes(ctx.payload, &model_id);
        let (overlay_bytes, unpriced_overlay) = extract_image_overlay_bytes(ctx.payload);
        let exact_replay_pinned = has_exact_replay_memory_pin(ctx.payload);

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
                    minimum_bytes: resolved.minimum_bytes,
                    basis: resolved.basis,
                    source_anchor_id: Some(resolved.source_anchor_id),
                    reserve_rule: MinimumReserveRule::BackendDefault,
                    exact_replay_pinned,
                    unpriced_overlay,
                }));
            }
        }

        // Pre-campaign Candle SVD floor (`E3`, `E10`): when no SVD anchor is retained in the store
        // yet, expose the 18 GiB validated-profile physical-card floor (`EvidenceBasis::Floor`) so
        // pre-guard admission can refuse impossible cards before resolving or downloading the
        // 9.56 GB SVD snapshot. As soon as an SVD anchor exists in the store, the anchor above
        // supersedes this floor automatically and the 18 GiB constant stays strictly inside
        // today's SVD refusal rule.
        if model_id == "svd" && anchor_backend == AnchorBackend::Candle {
            return Some(MinimumResolution::Resolved(ComputedMinimum {
                job_kind: MinimumJobKind::Video,
                model_id,
                tier,
                backend: backend_key.to_owned(),
                domain,
                minimum_bytes: gib_to_bytes(SVD_VALIDATED_PROFILE_MIN_VRAM_GB),
                basis: EvidenceBasis::Floor,
                source_anchor_id: None,
                reserve_rule: MinimumReserveRule::IncludedInMinimum,
                exact_replay_pinned,
                unpriced_overlay,
            }));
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

fn extract_video_tier(payload: &JsonObject, model_id: &str) -> String {
    let top_variant = payload
        .get("variant")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let advanced = payload.get("advanced").and_then(Value::as_object);
    let named_tier = advanced
        .and_then(|adv| {
            adv.get("quantTier")
                .or_else(|| adv.get("quant"))
                .or_else(|| adv.get("quantization"))
                .or_else(|| adv.get("precision"))
        })
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let bits = advanced
        .and_then(|adv| adv.get("mlxQuantize"))
        .and_then(Value::as_i64);

    if let Some(tier) = requested_runtime_variant_typed(top_variant, named_tier, bits) {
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
        "svd" | "seedvr2_upscaler" | "seedvr2_3b" | "seedvr2" => "fp16".to_owned(),
        "wan_2_2_vace_fun_14b" | "wan_vace" => "bf16".to_owned(),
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
        "svd" => (1024, 576),
        "mochi_1" | "bernini" => (848, 480),
        "wan_2_2" | "scail2_14b" | "wan_2_2_vace_fun_14b" | "krea_realtime_14b" => (832, 480),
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
            .min(SEEDVR2_WINDOW_MAX_FRAMES)
            .max(1);
    }

    let advanced = payload.get("advanced").and_then(Value::as_object);
    if model_id == "svd" {
        let num_frames = advanced
            .and_then(|adv| adv.get("numFrames"))
            .or_else(|| payload.get("frames"))
            .or_else(|| {
                payload
                    .get("modelManifestEntry")
                    .and_then(|e| e.get("numFrames"))
            })
            .and_then(|v| v.as_i64().or_else(|| v.as_str()?.trim().parse().ok()))
            .unwrap_or(25)
            .clamp(1, 25);
        return num_frames as u32;
    }

    if let Some(explicit_frames) = payload
        .get("frames")
        .or_else(|| advanced.and_then(|adv| adv.get("numFrames")))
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
        "wan_2_2_t2v_14b"
        | "wan_2_2_i2v_14b"
        | "wan_2_2_vace_fun_14b"
        | "scail2_14b"
        | "bernini" => (5.0, 16u32),
        "krea_realtime_14b" => (4.0, 24u32),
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
        && advanced
            .and_then(|adv| adv.get("autoDuration"))
            .and_then(Value::as_bool)
            == Some(true)
    {
        advanced
            .and_then(|adv| adv.get("autoDurationMaxSeconds"))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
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
    if model_id == "svd"
        || payload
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
    let advanced = payload.get("advanced").and_then(Value::as_object);
    let variant = match advanced
        .and_then(|adv| adv.get("transformerVariant"))
        .and_then(Value::as_str)
        .map(str::trim)
    {
        Some("dev") => Ltx25TransformerVariant::Dev,
        _ => Ltx25TransformerVariant::Distilled,
    };
    let decoder = match advanced
        .and_then(|adv| adv.get("vaeDecoder"))
        .and_then(Value::as_str)
        .map(str::trim)
    {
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
    fn e2_video_optimized_anchor_scales_geometries_and_returns_exact_peak_at_anchor() {
        let store = packaged_memory_anchors().expect("packaged store loads");
        let registry = MinimumRegistry::default_providers();

        // 1. Packaged optimized anchor: ltx_2_3 MLX q8 (704x1280, 177 frames, text_to_video).
        let anchor_payload = json_obj(json!({
            "model": "ltx_2_3",
            "mode": "text_to_video",
            "width": 704,
            "height": 1280,
            "frames": 177,
            "variant": "q8",
        }));
        let larger_payload = json_obj(json!({
            "model": "ltx_2_3",
            "mode": "text_to_video",
            "width": 1280,
            "height": 1280,
            "frames": 241,
            "variant": "q8",
        }));
        let min_anchor = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &anchor_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("ltx_2_3 MLX q8 anchor min")
            .clone();
        let min_larger = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &larger_payload,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("ltx_2_3 MLX q8 larger min")
            .clone();

        let opt = store
            .optimized_anchor_for(&ModelQuantKey::video(
                "ltx_2_3",
                AnchorBackend::Mlx,
                "q8",
                None,
                None,
            ))
            .expect("ltx_2_3 MLX q8 optimized anchor");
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

        // 2. Packaged optimized anchor: ltx_2_5 MLX bf16 distilled/conv (1280x704, 145 frames)
        //    + D5 interim Candle bf16.
        let ltx25_mlx = json_obj(json!({
            "model": "ltx_2_5",
            "mode": "text_to_video",
            "width": 1280,
            "height": 704,
            "frames": 145,
            "variant": "bf16",
            "advanced": { "transformerVariant": "distilled", "vaeDecoder": "conv" }
        }));
        let ltx25_mlx_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &ltx25_mlx,
                "mlx",
                Some(store),
            ))
            .resolved()
            .expect("ltx_2_5 MLX bf16 min")
            .clone();
        assert_eq!(ltx25_mlx_min.basis, EvidenceBasis::Measured);
        let ltx25_candle_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &ltx25_mlx,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("ltx_2_5 Candle bf16 D5 interim min")
            .clone();
        assert_eq!(ltx25_candle_min.basis, EvidenceBasis::AnchorDerived);
        assert!(ltx25_candle_min.minimum_bytes > 0);

        // 3. Packaged scail2_14b Candle q4 (mode animate_character canonicalizes to animation).
        let scail_payload = json_obj(json!({
            "model": "scail2_14b",
            "mode": "animate_character",
            "width": 832,
            "height": 480,
            "frames": 77,
            "variant": "q4",
        }));
        let scail_min = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &scail_payload,
                "candle",
                Some(store),
            ))
            .resolved()
            .expect("scail2_14b Candle q4 min")
            .clone();
        assert_eq!(scail_min.basis, EvidenceBasis::Measured);
    }

    #[test]
    fn e2_video_provider_covers_comfyui_wan_family_delta_video_upscale_and_svd_floor() {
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

        // SVD Candle pre-campaign floor when unanchored; anchor supersedes immediately when added.
        let svd_payload = json_obj(json!({
            "model": "svd",
            "mode": "image_to_video",
            "width": 1024,
            "height": 576
        }));
        let svd_floor = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &svd_payload,
                "candle",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("SVD Candle pre-campaign floor")
            .clone();
        assert_eq!(svd_floor.basis, EvidenceBasis::Floor);
        assert_eq!(svd_floor.minimum_bytes, 18 * BYTES_PER_GIB);
        assert_eq!(
            svd_floor.reserve_rule,
            MinimumReserveRule::IncludedInMinimum
        );

        // Add an SVD optimized anchor -> anchor immediately replaces the 18 GiB floor (E10).
        fixture_store.anchors.push(synthetic_video_optimized_anchor(
            &template,
            "svd",
            "svd",
            AnchorBackend::Candle,
            "fp16",
            "image_to_video",
            1024,
            576,
            25,
            16 * BYTES_PER_GIB,
        ));
        let svd_measured = registry
            .compute(&MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &svd_payload,
                "candle",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("SVD measured anchor supersedes floor")
            .clone();
        assert_eq!(svd_measured.basis, EvidenceBasis::Measured);
        assert_eq!(svd_measured.minimum_bytes, 16 * BYTES_PER_GIB);
        assert_eq!(
            svd_measured.reserve_rule,
            MinimumReserveRule::BackendDefault
        );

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
        fixture_store.anchors.push(synthetic_video_optimized_anchor(
            &template,
            "scail2_14b",
            "scail2",
            AnchorBackend::Candle,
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
                "candle",
                Some(&fixture_store),
            ))
            .resolved()
            .expect("scail2_14b replace_person resolves against replacement anchor")
            .clone();
        assert_eq!(scail_replace_min.basis, EvidenceBasis::Measured);
        assert_eq!(scail_replace_min.minimum_bytes, 20 * BYTES_PER_GIB);
    }
}
