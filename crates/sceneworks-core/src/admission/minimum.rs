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
    gib_to_bytes, inference_canvas, AnchorBackend, AudioAnchorKey, MemoryAnchorStore,
    ModelQuantKey, OptimizedAudioScaleRequest, OptimizedImageScaleRequest, MLX_OS_APP_RESERVE_GB,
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
    /// MMA-1 registers [`ImageMinimumProvider`] and [`IrisTrainingMinimumProvider`].
    /// MMA-7 registers [`AudioMinimumProvider`] and [`OtherModelMinimumProvider`].
    /// Subsequent lane items (`MMA-4`..`MMA-6`) register their providers here.
    pub fn default_providers() -> Self {
        Self::new(vec![
            Box::new(ImageMinimumProvider),
            Box::new(IrisTrainingMinimumProvider),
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

// =============================================================================================
// SW-7423 (MMA-7): Audio (YuE, YuE2, transcription) and remaining model jobs (RefMod, SAM3,
// dataset upscale, model convert on host memory)
// =============================================================================================

/// Audio-lane [`MinimumProvider`] (`SW-7423` / `MMA-7`, `E1`, `E2`, `E7`).
///
/// Covers:
/// - YuE (`family == "yue"` / `yue_*`): measured optimized [`AudioMemoryAnchor`] scaled linearly in
///   tokens, falling back to the catalog-only staged-residency floor until MMA-9 captures anchors.
/// - YuE2 (`payload.yue2`, non-transcription): measured optimized [`AudioMemoryAnchor`] scaled
///   linearly in tokens, falling back to the catalog-only optimized-controls floor.
/// - YuE2 cover transcription (`payload.yue2.kind == "transcribe"`, SheetSage2 + MERT-v2-FullSong):
///   measured optimized [`AudioMemoryAnchor`] scaled linearly in window tokens/duration, falling
///   back to the catalog-only host/unified floor.
/// - Any other audio model carrying a measured optimized [`AudioMemoryAnchor`] in `ctx.store`.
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
    })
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
}
