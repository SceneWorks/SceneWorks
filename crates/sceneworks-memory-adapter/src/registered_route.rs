//! Backend-agnostic registered-route resolution for the SceneWorks memory adapter (`SW-7068`).
//!
//! Resolves every planned calibration target against:
//! 1. `sceneworks_core::registry` (builtin `ModelSpec` and verbatim `evidence.json` rows), and
//! 2. the platform runtime catalog's `ProviderRegistry` / `RouteRecord` / transform registrations.
//!
//! Zero per-family match arms: every classification, `LoadSpec`, `GenerationRequest`,
//! `TransformRequest`, `AudioTransformRequest`, and `MemorySelection` is derived solely from
//! registered route metadata and the request plan.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use gen_core::{
    AcceptedControlKinds, AdapterKind, AdapterSpec, AudioParams, AudioTarget, AudioTrack,
    AudioTransformDescriptor, AudioTransformKind, AudioTransformRequest, ComponentPrecisionFloor,
    Conditioning, ConditioningKind, ControlKind, GenerationRequest, IdentityWeights, Image,
    InputSizing, LoadShape, LoadSpec, MemoryBudget, MemoryCacheState, MemoryGeometry, MemoryMode,
    MemoryNumericTier, MemoryOptimizationAuthority, MemoryProviderContract, MemoryRunContext,
    MemorySelection, MemoryStrategy, MemoryStrategyParameters, Modality, ModelDescriptor,
    OffloadPolicy, Precision, ProviderRegistry, Quant, ReplacementMode, RouteCalibrationSource,
    RouteMemoryDerivationMode, RouteRecord, StepSupport, TargetSize, TransformDescriptor,
    TransformRequest, TransformerComponent, VideoMode, WeightsSource,
};
use sceneworks_core::memory_calibration::AnchorRegime;
use sceneworks_core::registry::{builtin_memory_evidence, builtin_model_spec, ModelSpec};
use serde_json::{json, Map, Value};

const DEFAULT_CALIBRATION_PROMPT: &str =
    "a photorealistic red apple on a wooden table, studio lighting";
const DEFAULT_AUDIO_PROMPT: &str = "clear calm spoken studio narration in a quiet room";
const DEFAULT_VECTOR_PROMPT: &str = "minimalist geometric emblem of a compass rose";
const DEFAULT_CALIBRATION_SEED: u64 = 16_402;
const DEFAULT_VIDEO_FPS: u32 = 24;
const DEFAULT_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const DEFAULT_SYNTHETIC_AUDIO_SAMPLE_RATE: u32 = 24_000;
const DEFAULT_SYNTHETIC_AUDIO_SECS: usize = 1;

/// Which sub-registry of a platform `RuntimeCatalog` owns a resolved route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RouteLane {
    Media,
    Audio,
}

impl RouteLane {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Media => "media",
            Self::Audio => "audio",
        }
    }
}

/// Borrowed view over a platform `RuntimeCatalog` (works with `runtime_macos`, `runtime_cuda`,
/// and synthetic `ProviderRegistry` fixtures in weights-free unit tests).
#[derive(Clone, Copy)]
pub struct CatalogRef<'a> {
    pub backend: &'a str,
    pub platform: &'a str,
    pub media: &'a ProviderRegistry,
    pub audio: Option<&'a ProviderRegistry>,
}

impl<'a> CatalogRef<'a> {
    pub fn registry(&self, lane: RouteLane) -> Option<&'a ProviderRegistry> {
        match lane {
            RouteLane::Media => Some(self.media),
            RouteLane::Audio => self.audio,
        }
    }

    pub fn route_record(&self, id: &str) -> Option<(RouteLane, &'a RouteRecord)> {
        if let Some(route) = self.media.route_record(id) {
            return Some((RouteLane::Media, route));
        }
        self.audio
            .and_then(|audio| audio.route_record(id))
            .map(|route| (RouteLane::Audio, route))
    }

    /// Machine-readable inventory of every registered route in this catalog, emitted by `"probe"`
    /// as `registeredRoutes` so downstream tooling never needs to regex-parse Rust source.
    pub fn registered_route_summaries(&self) -> Vec<RegisteredRouteSummary> {
        let mut by_key: BTreeMap<(RouteLane, String), RegisteredRouteSummary> = BTreeMap::new();

        for (lane, registry) in std::iter::once((RouteLane::Media, self.media))
            .chain(self.audio.into_iter().map(|a| (RouteLane::Audio, a)))
        {
            for route in registry.route_records() {
                let (dispatch_kind, base_route_id) = classify_route_record(registry, lane, route);
                let has_memory_contract = route.structure.memory_contract.is_some()
                    || registry
                        .memory_strategy_registrations()
                        .any(|reg| reg.provider_id == route.route_id);
                let summary = RegisteredRouteSummary {
                    route_id: route.route_id.to_owned(),
                    family: route.family.to_owned(),
                    backend: route.backend.to_owned(),
                    lane,
                    modality: modality_name(route.modality).to_owned(),
                    dispatch_kind,
                    base_route_id: base_route_id.map(str::to_owned),
                    has_render_plan: route.bindings.render_plan.is_some()
                        || registry.render_plan_registration(route.route_id).is_some(),
                    has_video_plan: route.bindings.video_plan.is_some()
                        || registry.has_video_plan(route.route_id),
                    has_memory_contract,
                };
                by_key.insert((lane, route.route_id.to_owned()), summary);
            }

            for descriptor in registry.generator_descriptors() {
                by_key
                    .entry((lane, descriptor.id.to_owned()))
                    .or_insert_with(|| RegisteredRouteSummary {
                        route_id: descriptor.id.to_owned(),
                        family: descriptor.family.to_owned(),
                        backend: descriptor.backend.to_owned(),
                        lane,
                        modality: modality_name(descriptor.modality).to_owned(),
                        dispatch_kind: RouteDispatchKind::Generator,
                        base_route_id: None,
                        has_render_plan: registry.render_plan_registration(descriptor.id).is_some(),
                        has_video_plan: registry.has_video_plan(descriptor.id),
                        has_memory_contract: registry
                            .memory_strategy_registrations()
                            .any(|reg| reg.provider_id == descriptor.id),
                    });
            }

            for feature_route in registry.feature_route_registrations() {
                by_key
                    .entry((lane, feature_route.route_id.to_owned()))
                    .or_insert_with(|| {
                        let descriptor = (feature_route.descriptor)();
                        let base_route_id = feature_route
                            .parent_provider_id
                            .filter(|base| registry.generator_descriptor(base).is_some());
                        let dispatch_kind = if base_route_id.is_some() {
                            RouteDispatchKind::FeatureRoute
                        } else {
                            RouteDispatchKind::UtilityUnsupported
                        };
                        RegisteredRouteSummary {
                            route_id: feature_route.route_id.to_owned(),
                            family: descriptor.family.to_owned(),
                            backend: descriptor.backend.to_owned(),
                            lane,
                            modality: modality_name(descriptor.modality).to_owned(),
                            dispatch_kind,
                            base_route_id: base_route_id.map(str::to_owned),
                            has_render_plan: feature_route.render_plan.is_some()
                                || registry
                                    .render_plan_registration(feature_route.route_id)
                                    .is_some(),
                            has_video_plan: registry.has_video_plan(feature_route.route_id),
                            has_memory_contract: registry
                                .memory_strategy_registrations()
                                .any(|reg| reg.provider_id == feature_route.route_id),
                        }
                    });
            }

            for transform in registry.transforms() {
                let descriptor = (transform.descriptor)();
                by_key
                    .entry((lane, descriptor.id.to_owned()))
                    .or_insert_with(|| RegisteredRouteSummary {
                        route_id: descriptor.id.to_owned(),
                        family: descriptor.family.to_owned(),
                        backend: descriptor.backend.to_owned(),
                        lane,
                        modality: "transform".to_owned(),
                        dispatch_kind: RouteDispatchKind::Transform,
                        base_route_id: None,
                        has_render_plan: false,
                        has_video_plan: false,
                        has_memory_contract: false,
                    });
            }

            for audio_transform in registry.audio_transforms() {
                let descriptor = (audio_transform.descriptor)();
                by_key
                    .entry((lane, descriptor.id.to_owned()))
                    .or_insert_with(|| RegisteredRouteSummary {
                        route_id: descriptor.id.to_owned(),
                        family: descriptor.family.to_owned(),
                        backend: descriptor.backend.to_owned(),
                        lane,
                        modality: "audio_transform".to_owned(),
                        dispatch_kind: RouteDispatchKind::AudioTransform,
                        base_route_id: None,
                        has_render_plan: false,
                        has_video_plan: false,
                        has_memory_contract: false,
                    });
            }
        }

        by_key.into_values().collect()
    }
}

/// How the shared adapter runner executes a resolved registered route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteDispatchKind {
    Generator,
    FeatureRoute,
    Transform,
    AudioTransform,
    DepthEstimator,
    UtilityUnsupported,
}

impl RouteDispatchKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generator => "generator",
            Self::FeatureRoute => "feature_route",
            Self::Transform => "transform",
            Self::AudioTransform => "audio_transform",
            Self::DepthEstimator => "depth_estimator",
            Self::UtilityUnsupported => "utility_unsupported",
        }
    }

    pub const fn capturable(self) -> bool {
        !matches!(self, Self::UtilityUnsupported)
    }
}

/// Typed summary of one registered route emitted by `"probe"`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredRouteSummary {
    pub route_id: String,
    pub family: String,
    pub backend: String,
    pub lane: RouteLane,
    pub modality: String,
    pub dispatch_kind: RouteDispatchKind,
    pub base_route_id: Option<String>,
    pub has_render_plan: bool,
    pub has_video_plan: bool,
    pub has_memory_contract: bool,
}

impl RegisteredRouteSummary {
    pub fn to_json(&self) -> Value {
        json!({
            "routeId": self.route_id,
            "family": self.family,
            "backend": self.backend,
            "lane": self.lane.as_str(),
            "modality": self.modality,
            "dispatchKind": self.dispatch_kind.as_str(),
            "baseRouteId": self.base_route_id,
            "hasRenderPlan": self.has_render_plan,
            "hasVideoPlan": self.has_video_plan,
            "hasMemoryContract": self.has_memory_contract,
            "capturable": self.dispatch_kind.capturable(),
        })
    }
}

/// Parsed geometry axes from `planned.target.geometry`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedGeometry {
    pub width: u32,
    pub height: u32,
    pub batch: u32,
    pub frames: u32,
    pub fps: Option<u32>,
    pub duration_secs: Option<f32>,
}

/// Parsed planned target and strategy inputs from a `"run"` request.
#[derive(Clone, Debug)]
pub struct PlannedTarget {
    pub model_id: String,
    pub provider: String,
    pub tier: String,
    pub mode: String,
    pub overlay: String,
    pub anchor_regime: Option<AnchorRegime>,
    pub transformer_variant: Option<String>,
    pub decoder: Option<String>,
    pub geometry: PlannedGeometry,
    pub strategy_rung: MemoryStrategy,
    pub strategy_parameters: Map<String, Value>,
    pub offload_policy_override: Option<OffloadPolicy>,
    pub load_shape: LoadShape,
    pub fixture: String,
    pub calibration_fingerprint: String,
    pub backend: Option<String>,
}

/// Resolved artifact source metadata for `LoadSpec` and the protocol `artifact` receipt block.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedArtifactSource {
    pub weights: WeightsSource,
    pub repository: String,
    pub resolved_revision: String,
    pub text_encoder: Option<WeightsSource>,
    pub control: Option<WeightsSource>,
    pub ip_adapter: Option<WeightsSource>,
    pub identity: Option<IdentityWeights>,
    pub components: Vec<(String, WeightsSource)>,
    pub adapters: Vec<AdapterSpec>,
}

impl ResolvedArtifactSource {
    pub fn weights_path(&self) -> &Path {
        match &self.weights {
            WeightsSource::Dir(path) | WeightsSource::File(path) => path.as_path(),
        }
    }

    pub fn weights_exist(&self) -> bool {
        match &self.weights {
            WeightsSource::Dir(path) => path.is_dir(),
            WeightsSource::File(path) => path.is_file(),
        }
    }

    pub fn artifact_json(&self, tier: &str) -> Value {
        json!({
            "repository": self.repository,
            "resolvedRevision": self.resolved_revision,
            "variant": tier,
        })
    }

    pub fn loadability_fingerprint(&self, tier: &str) -> String {
        format!("{}@{}:{tier}", self.repository, self.resolved_revision)
    }
}

/// Resolved executable dispatch target derived solely from `RouteRecord` / registry registrations.
#[derive(Clone, Debug)]
pub enum ResolvedDispatch {
    Generator {
        lane: RouteLane,
        route_id: &'static str,
        descriptor: Box<ModelDescriptor>,
        has_render_plan: bool,
        has_video_plan: bool,
    },
    FeatureRoute {
        lane: RouteLane,
        route_id: &'static str,
        base_route_id: &'static str,
        descriptor: Box<ModelDescriptor>,
        has_render_plan: bool,
        has_video_plan: bool,
    },
    Transform {
        lane: RouteLane,
        route_id: &'static str,
        descriptor: TransformDescriptor,
    },
    AudioTransform {
        lane: RouteLane,
        route_id: &'static str,
        descriptor: AudioTransformDescriptor,
    },
    DepthEstimator {
        lane: RouteLane,
        route_id: &'static str,
        family: &'static str,
    },
    UtilityUnsupported {
        lane: RouteLane,
        route_id: String,
        reason: String,
    },
}

impl ResolvedDispatch {
    pub fn kind(&self) -> RouteDispatchKind {
        match self {
            Self::Generator { .. } => RouteDispatchKind::Generator,
            Self::FeatureRoute { .. } => RouteDispatchKind::FeatureRoute,
            Self::Transform { .. } => RouteDispatchKind::Transform,
            Self::AudioTransform { .. } => RouteDispatchKind::AudioTransform,
            Self::DepthEstimator { .. } => RouteDispatchKind::DepthEstimator,
            Self::UtilityUnsupported { .. } => RouteDispatchKind::UtilityUnsupported,
        }
    }

    pub fn lane(&self) -> RouteLane {
        match self {
            Self::Generator { lane, .. }
            | Self::FeatureRoute { lane, .. }
            | Self::Transform { lane, .. }
            | Self::AudioTransform { lane, .. }
            | Self::DepthEstimator { lane, .. }
            | Self::UtilityUnsupported { lane, .. } => *lane,
        }
    }

    pub fn route_id(&self) -> &str {
        match self {
            Self::Generator { route_id, .. }
            | Self::FeatureRoute { route_id, .. }
            | Self::Transform { route_id, .. }
            | Self::AudioTransform { route_id, .. } => route_id,
            Self::DepthEstimator { route_id, .. } => route_id,
            Self::UtilityUnsupported { route_id, .. } => route_id,
        }
    }

    pub fn load_route_id(&self) -> Option<&'static str> {
        match self {
            Self::Generator { route_id, .. } => Some(*route_id),
            Self::FeatureRoute { base_route_id, .. } => Some(*base_route_id),
            Self::Transform { route_id, .. }
            | Self::AudioTransform { route_id, .. }
            | Self::DepthEstimator { route_id, .. } => Some(*route_id),
            Self::UtilityUnsupported { .. } => None,
        }
    }

    pub fn model_descriptor(&self) -> Option<&ModelDescriptor> {
        match self {
            Self::Generator { descriptor, .. } | Self::FeatureRoute { descriptor, .. } => {
                Some(descriptor)
            }
            Self::Transform { .. }
            | Self::AudioTransform { .. }
            | Self::DepthEstimator { .. }
            | Self::UtilityUnsupported { .. } => None,
        }
    }

    pub fn family(&self) -> Option<&str> {
        match self {
            Self::Generator { descriptor, .. } | Self::FeatureRoute { descriptor, .. } => {
                Some(descriptor.family)
            }
            Self::Transform { descriptor, .. } => Some(descriptor.family),
            Self::AudioTransform { descriptor, .. } => Some(descriptor.family),
            Self::DepthEstimator { family, .. } => Some(family),
            Self::UtilityUnsupported { .. } => None,
        }
    }
}

/// Typed executable request synthesized from `PlannedTarget` + `RouteRecord` / descriptor metadata.
#[derive(Clone, Debug)]
pub enum SynthesizedRequest {
    Generation(Box<GenerationRequest>),
    Transform(TransformRequest),
    AudioTransform(AudioTransformRequest),
    Depth(gen_core_iris::depth::DepthRequest),
}

/// Complete weights-free resolution of one planned adapter operation.
#[derive(Debug)]
pub struct ResolvedRoutePlan<'a> {
    pub target: PlannedTarget,
    pub model_spec: Option<&'static ModelSpec>,
    /// Verbatim `config/manifests/registry/evidence.json` record for `target.model_id` (ADM-5).
    pub memory_evidence: Option<&'static Value>,
    pub route_record: Option<&'a RouteRecord>,
    pub dispatch: ResolvedDispatch,
    pub artifact: ResolvedArtifactSource,
    pub load_spec: LoadSpec,
    pub memory_contract: Option<MemoryProviderContract>,
    pub selection: MemorySelection,
    pub request: Option<SynthesizedRequest>,
    /// Caller-bound supplemental resource case when `request.resourceCase` is present.
    pub resource_case: Option<crate::native_boundary::BoundResourceCase>,
}

impl ResolvedRoutePlan<'_> {
    pub fn execution_path(&self) -> String {
        format!(
            "registered {} {} route {} ({})",
            self.dispatch.lane().as_str(),
            self.dispatch.kind().as_str(),
            self.dispatch.route_id(),
            self.target.mode
        )
    }

    /// Build a `MemoryRunContext` for the resolved route, selection, hardware budget, and
    /// synthesized request.
    pub fn build_memory_run_context(
        &self,
        total_bytes: u64,
        cache_state: MemoryCacheState,
        contract_override: Option<&MemoryProviderContract>,
    ) -> MemoryRunContext {
        let contract = contract_override.or(self.memory_contract.as_ref());
        let calibration = contract.and_then(|c| c.calibration.as_ref());
        let calibration_abi = calibration.map_or(1, |c| c.abi);
        // Preserve the planned calibration fingerprint rather than replacing it with the loaded
        // provider's fingerprint so downstream safety checks still catch stale plans.
        let calibration_fingerprint = self.target.calibration_fingerprint.clone();
        let load_shape = calibration
            .map(|c| c.load_shape)
            .unwrap_or(self.target.load_shape);
        let mut reference_count = match &self.request {
            Some(SynthesizedRequest::Generation(req)) => {
                if self.target.mode == "animation"
                    || req
                        .conditioning
                        .iter()
                        .any(|c| matches!(c, Conditioning::ControlClip { .. }))
                {
                    u32::try_from(
                        req.conditioning
                            .iter()
                            .filter(|c| matches!(c, Conditioning::Reference { .. }))
                            .count(),
                    )
                    .unwrap_or(1)
                    .max(1)
                } else {
                    count_request_references(req)
                }
            }
            _ => 0,
        };
        if self.target.mode == "character_image" && reference_count == 0 {
            reference_count = 1;
        }
        let optimization_authority = if !self.selection.strategy.is_optimized() {
            MemoryOptimizationAuthority::Resident
        } else if calibration.is_some() {
            MemoryOptimizationAuthority::Calibrated
        } else {
            MemoryOptimizationAuthority::Estimated
        };
        let reserved_headroom_bytes = DEFAULT_HEADROOM_BYTES.min(total_bytes / 4);
        let predicted_peak_bytes = total_bytes.saturating_sub(reserved_headroom_bytes).max(1);
        // The MLX encoder-based identity route follows the worker's standard image-to-image
        // admission mode. Keep the catalog's character_image evidence key and the native
        // control-conditioned identity route's distinct mode unchanged.
        let native_mode = if self.target.mode == "character_image"
            && self
                .dispatch
                .model_descriptor()
                .is_some_and(|descriptor| descriptor.backend == "mlx")
            && self.route_record.is_some_and(|route| {
                let weights = &route.structure.weight_plan;
                weights.requires_identity_overlay && !weights.requires_control_overlay
            }) {
            sceneworks_core::memory_contracts::mlx_image_request_mode(&self.target.mode).0
        } else {
            memory_mode_from_str(&self.target.mode)
        };
        let mut context = MemoryRunContext {
            selection: self.selection,
            optimization_authority,
            calibration_abi,
            calibration_fingerprint,
            load_shape,
            mode: native_mode,
            has_reference: reference_count > 0 || self.target.mode == "character_image",
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: self.target.geometry.width,
                height: self.target.geometry.height,
                batch: self.target.geometry.batch,
                frames: self.target.geometry.frames,
                reference_count,
            },
            reference_resources: None,
            overlay: (self.target.overlay != "none").then(|| self.target.overlay.clone()),
            budget: MemoryBudget {
                total_bytes,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes,
            },
            predicted_peak_bytes,
            cache_state,
            evidence_revision: format!("sw-7068-registered-route@{}", crate::INFERENCE_PIN),
            low_res_start: None,
        };
        if let Some(case) = &self.resource_case {
            let count = case.generation_request.image_reference_count();
            context.mode = if count == 0 {
                MemoryMode::TextToImage
            } else {
                MemoryMode::Edit
            };
            context.has_reference = count > 0;
            context.geometry.width = case.generation_request.width;
            context.geometry.height = case.generation_request.height;
            context.geometry.reference_count = count;
            context.reference_resources = case.reference_resources.clone();
            if !case.adapters.is_empty() {
                context.overlay = Some("lora".to_owned());
            }
            context.evidence_revision =
                format!("supplemental:{}:{}", case.case_id, case.request_sha256);
        }
        context
    }
}

pub const fn modality_name(modality: Modality) -> &'static str {
    match modality {
        Modality::Image => "image",
        Modality::Video => "video",
        Modality::Both => "both",
        Modality::Audio => "audio",
        Modality::Vector => "vector",
    }
}

pub fn parse_tier_precision_quant(tier: &str) -> Result<(Precision, Option<Quant>), String> {
    match tier {
        "default" | "bf16" | "dense" | "f16" | "fp16" => Ok((Precision::Bf16, None)),
        "f32" | "fp32" => Ok((Precision::Fp32, None)),
        "q4" | "int4" => Ok((Precision::Bf16, Some(Quant::Q4))),
        "q8" | "int8" => Ok((Precision::Bf16, Some(Quant::Q8))),
        "nvfp4" => Ok((Precision::Bf16, Some(Quant::Nvfp4))),
        "fp8" | "fp8r" | "fp8_rowwise" => Ok((Precision::Bf16, Some(Quant::Fp8Rowwise))),
        other => Err(format!("unsupported numeric tier {other:?}")),
    }
}

pub fn parse_load_shape(load_shape: &str) -> Result<LoadShape, String> {
    match load_shape {
        crate::LOAD_SHAPE_EAGER => Ok(LoadShape::EagerMaterialization),
        crate::LOAD_SHAPE_DEFERRED => Ok(LoadShape::DeferredMaterialization),
        other => Err(format!("unsupported planned.loadShape {other:?}")),
    }
}

pub fn parse_offload_policy(value: &str) -> Result<OffloadPolicy, String> {
    match value {
        "resident" => Ok(OffloadPolicy::Resident),
        "sequential" => Ok(OffloadPolicy::Sequential),
        other => Err(format!("unsupported offloadPolicy {other:?}")),
    }
}

#[cfg(test)]
use gen_core::RouteStagedResidencyMode;
pub use sceneworks_core::memory_contracts::route_supports_sequential_offload;

pub fn offload_policy_for_strategy(
    strategy: MemoryStrategy,
    stage_residency: Option<bool>,
    offload_policy_override: Option<OffloadPolicy>,
    route: Option<&RouteRecord>,
) -> OffloadPolicy {
    if let Some(explicit) = offload_policy_override {
        return explicit;
    }
    let supports_sequential = route_supports_sequential_offload(route);
    match stage_residency {
        Some(false) => OffloadPolicy::Resident,
        Some(true) => {
            if supports_sequential {
                OffloadPolicy::Sequential
            } else {
                OffloadPolicy::Resident
            }
        }
        None => match strategy {
            MemoryStrategy::Resident => OffloadPolicy::Resident,
            MemoryStrategy::StagedResidency
            | MemoryStrategy::BoundedDecode
            | MemoryStrategy::BoundedAttention
            | MemoryStrategy::BoundedTransformerResidency => {
                if supports_sequential {
                    OffloadPolicy::Sequential
                } else {
                    OffloadPolicy::Resident
                }
            }
        },
    }
}

pub fn active_component_floors(
    declared: &'static [ComponentPrecisionFloor],
    selected: Option<Quant>,
) -> &'static [ComponentPrecisionFloor] {
    match selected {
        Some(selected)
            if !declared.is_empty() && declared.iter().all(|floor| floor.applies_to(selected)) =>
        {
            declared
        }
        _ => &[],
    }
}

pub fn memory_mode_from_str(mode: &str) -> MemoryMode {
    match mode {
        "text_to_image" => MemoryMode::TextToImage,
        "image_to_image" => MemoryMode::ImageToImage,
        "edit" | "edit_image" => MemoryMode::Edit,
        other => MemoryMode::Other(other.to_owned()),
    }
}

/// Parse the planned target fields from a `"run"` request without normalizing identities.
pub fn parse_planned_target(request: &Value, lane_label: &str) -> Result<PlannedTarget, String> {
    let planned = crate::planned(request)?;
    let target = crate::plan_object(planned, "/target")?;
    let model_id = crate::target_str(target, "modelId")?.to_owned();
    let provider = crate::target_str(target, "provider")?.to_owned();
    let tier = crate::target_str(target, "tier")?.to_owned();
    let mode = crate::target_str(target, "mode")?.to_owned();
    let overlay = crate::target_overlay(request)?;
    let anchor_regime = target
        .get("anchorRegime")
        .map(|value| {
            serde_json::from_value(value.clone())
                .map_err(|error| format!("planned.target.anchorRegime: {error}"))
        })
        .transpose()?;
    let transformer_variant = target
        .get("transformerVariant")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let decoder = target
        .get("decoder")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let geometry_map = target
        .get("geometry")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.target.geometry must be an object".to_owned())?;
    let width = crate::geometry_axis_u32(geometry_map, "width").unwrap_or(0);
    let height = crate::geometry_axis_u32(geometry_map, "height").unwrap_or(0);
    let batch = geometry_map
        .get("batch")
        .and_then(Value::as_u64)
        .map(|value| {
            u32::try_from(value)
                .map_err(|_| "planned.target.geometry.batch must fit u32".to_owned())
        })
        .transpose()?
        .unwrap_or(1);
    let frames = geometry_map
        .get("frames")
        .and_then(Value::as_u64)
        .map(|value| {
            u32::try_from(value)
                .map_err(|_| "planned.target.geometry.frames must fit u32".to_owned())
        })
        .transpose()?
        .unwrap_or(1);
    let fps = geometry_map
        .get("fps")
        .and_then(Value::as_u64)
        .map(|value| {
            u32::try_from(value).map_err(|_| "planned.target.geometry.fps must fit u32".to_owned())
        })
        .transpose()?;
    let duration_secs = geometry_map
        .get("durationSecs")
        .or_else(|| geometry_map.get("duration"))
        .and_then(Value::as_f64)
        .map(|value| value as f32);

    let strategy_rung = crate::planned_memory_strategy(request, lane_label)?;
    let strategy_parameters = crate::strategy_parameters(request)?.clone();
    let offload_policy_override = request
        .pointer("/offloadPolicy")
        .or_else(|| planned.pointer("/offloadPolicy"))
        .or_else(|| strategy_parameters.get("offloadPolicy"))
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| "offloadPolicy must be a string".to_owned())
                .and_then(parse_offload_policy)
        })
        .transpose()?;
    let load_shape = parse_load_shape(crate::planned_load_shape(request)?)?;
    let fixture = crate::planned_fixture(request)?.to_owned();
    let calibration_fingerprint = crate::planned_calibration_fingerprint(request)?.to_owned();
    let backend = crate::plan_optional_str(planned, "/backend").map(str::to_owned);

    Ok(PlannedTarget {
        model_id,
        provider,
        tier,
        mode,
        overlay,
        anchor_regime,
        transformer_variant,
        decoder,
        geometry: PlannedGeometry {
            width,
            height,
            batch,
            frames,
            fps,
            duration_secs,
        },
        strategy_rung,
        strategy_parameters,
        offload_policy_override,
        load_shape,
        fixture,
        calibration_fingerprint,
        backend,
    })
}

/// Resolve a planned target against `sceneworks_core::registry` and `CatalogRef` with zero
/// per-family match arms.
pub fn resolve_planned_route<'a>(
    catalog: &CatalogRef<'a>,
    request: &Value,
) -> Result<ResolvedRoutePlan<'a>, String> {
    let keys: Vec<String> = std::env::vars().map(|(key, _)| key).collect();
    resolve_planned_route_with_env_keys(
        catalog,
        request,
        &|name| std::env::var(name).ok(),
        Some(&keys),
    )
}

/// Deterministic, env-injectable version of [`resolve_planned_route`] for weights-free unit tests.
pub fn resolve_planned_route_with_env<'a>(
    catalog: &CatalogRef<'a>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ResolvedRoutePlan<'a>, String> {
    resolve_planned_route_with_env_keys(catalog, request, env, None)
}

/// Env-injectable variant that also supplies known environment variable names for generic
/// `SCENEWORKS_ADAPTER_COMPONENT_<NAME>` / `SCENEWORKS_<STEM>_COMPONENT_<NAME>` discovery.
pub fn resolve_planned_route_with_env_keys<'a>(
    catalog: &CatalogRef<'a>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
    env_keys: Option<&[String]>,
) -> Result<ResolvedRoutePlan<'a>, String> {
    let target = parse_planned_target(request, catalog.backend)?;
    if let Some(planned_backend) = &target.backend {
        if planned_backend != catalog.backend {
            return Err(format!(
                "{} adapter received a planned case for backend {planned_backend:?}",
                catalog.backend
            ));
        }
    }

    let model_spec = builtin_model_spec(&target.model_id);
    let memory_evidence = builtin_memory_evidence(&target.model_id);

    let (route_record, dispatch) = resolve_dispatch(catalog, &target.provider, &target.model_id)?;
    let ideogram_source = match target.tier.as_str() {
        "fp8" => Some("ideogram_4_6_fp8_snapshot"),
        "nf4" => Some("ideogram_4_6_nf4_snapshot"),
        "int8-convrot" => Some("ideogram_4_6_convrot_snapshot"),
        _ => None,
    }
    .filter(|_| target.model_id == "ideogram_4_6_dev" && target.provider == target.model_id);
    let (precision, quant) = if ideogram_source.is_some() {
        if catalog.backend != "candle" {
            return Err("Ideogram 4.6 publisher weight dialects require Candle/CUDA.".into());
        }
        (Precision::Bf16, None)
    } else {
        parse_tier_precision_quant(&target.tier)?
    };

    // Reject platform-disallowed quants before constructing specs or touching weights.
    if let Some(quant) = quant {
        let registry = catalog
            .registry(dispatch.lane())
            .ok_or_else(|| format!("catalog missing {:?} lane", dispatch.lane()))?;
        if let Some((_, reason)) = registry
            .rejected_quants()
            .iter()
            .find(|(rejected, _)| *rejected == quant)
        {
            return Err(format!(
                "quant tier {quant:?} is not supported on {} for route {:?}: {reason}",
                catalog.backend,
                dispatch.route_id()
            ));
        }
        if quant == Quant::Fp8Rowwise {
            let advertised = dispatch
                .model_descriptor()
                .is_some_and(|desc| desc.capabilities.supported_quants.contains(&quant));
            if !advertised {
                return Err(format!(
                    "route {:?} does not advertise fp8r packed quant support on {}",
                    dispatch.route_id(),
                    catalog.backend
                ));
            }
        }
    }

    let mut artifact = resolve_artifact_source(
        request,
        &target,
        catalog.backend,
        model_spec,
        route_record,
        &dispatch,
        env,
        env_keys,
    )?;
    if target.model_id == "ltx_2_5" {
        if let Some(variant) = target.transformer_variant.as_deref() {
            if !matches!(variant, "dev" | "distilled")
                || artifact
                    .weights_path()
                    .parent()
                    .and_then(Path::file_name)
                    .and_then(|part| part.to_str())
                    != Some(variant)
            {
                return Err(format!("LTX-2.5 calibration weights must belong to the selected {variant} transformer directory"));
            }
        }
        let diffusion = artifact
            .components
            .iter()
            .find(|(name, _)| name == "diffusion_video_vae");
        match target.decoder.as_deref() {
            Some("diffvae") => {
                let expected = WeightsSource::File(
                    artifact
                        .weights_path()
                        .join("vae_diffusion_decoder.safetensors"),
                );
                if let Some((_, source)) = diffusion {
                    if source != &expected {
                        return Err(
                            "LTX-2.5 DiffVAE binding must point to the selected tier's decoder"
                                .to_owned(),
                        );
                    }
                } else {
                    artifact
                        .components
                        .push(("diffusion_video_vae".to_owned(), expected));
                }
            }
            Some("conv") if diffusion.is_some() => {
                return Err(
                    "LTX-2.5 ConvVAE calibration cannot bind the diffusion decoder".to_owned(),
                )
            }
            Some("conv") | None => {}
            Some(other) => return Err(format!("unsupported LTX-2.5 calibration decoder {other}")),
        }
    }
    if let Some(component) = ideogram_source {
        if !matches!(artifact.components.as_slice(), [(name, WeightsSource::Dir(_))] if name == component)
        {
            return Err(format!(
                "Ideogram 4.6 tier {:?} requires exactly the {component} snapshot component.",
                target.tier
            ));
        }
    }

    let resource_case = if let Some(case_value) = request.get("resourceCase") {
        let descriptor = dispatch.model_descriptor().ok_or_else(|| {
            "BLOCKED: native-boundary: resourceCase applies to Generator routes only".to_owned()
        })?;
        let (_, fixture_steps) = parse_fixture_seed_and_steps(&target.fixture);
        let default_steps = route_record
            .and_then(|r| r.defaults.steps)
            .or(fixture_steps);
        let default_guidance = descriptor
            .capabilities
            .supports_guidance
            .then(|| route_record.and_then(|r| r.defaults.guidance))
            .flatten();
        let bound = crate::native_boundary::bind_resource_case(
            case_value,
            catalog.backend,
            &target.model_id,
            &target.provider,
            &target.tier,
            descriptor.capabilities.supports_guidance,
            default_steps,
            default_guidance,
            env,
        )?;
        validate_spatial_bounds(
            descriptor,
            bound.generation_request.width,
            bound.generation_request.height,
        )?;
        if !bound.adapters.is_empty() {
            artifact.adapters = bound.adapters.clone();
        }
        for (name, source) in &bound.components {
            artifact.components.retain(|(existing, _)| existing != name);
            artifact.components.push((name.clone(), source.clone()));
        }
        Some(bound)
    } else {
        None
    };

    let selection = build_memory_selection(&target, &dispatch, precision, quant)?;
    let load_quant = quant.filter(|_| {
        !sceneworks_core::registry::dense_text_encoder_tier(
            model_spec.and_then(|spec| spec.product.fields.get("mlx")),
        )
    });
    #[allow(unused_mut)]
    let mut load_spec = build_load_spec(
        &target,
        route_record,
        &dispatch,
        &artifact,
        &selection,
        precision,
        load_quant,
    );
    #[cfg(all(target_os = "macos", feature = "mlx"))]
    if target.model_id == sceneworks_core::image_request::ideogram46::ID
        && target.provider == target.model_id
        && request.get("action").and_then(Value::as_str) != Some("validate_plan")
        && artifact.weights_exist()
    {
        let paths = runtime_macos::memory_helpers::ideogram::memory_admission_files(&load_spec)
            .map_err(|error| format!("resolve Ideogram 4.6 capture inventory: {error}"))?;
        let pins = paths
            .iter()
            .map(gen_core::PinnedWeightsFile::pin)
            .collect::<gen_core::Result<Vec<_>>>()
            .map_err(|error| format!("pin Ideogram 4.6 capture inventory: {error}"))?;
        load_spec
            .prepare_with_file_pins(pins)
            .map_err(|error| format!("seal Ideogram 4.6 capture inventory: {error}"))?;
    }

    let memory_contract = resolve_memory_contract(catalog, &dispatch, &load_spec)?;
    let resource_anchor =
        resource_case.is_none() && request.get("resourceEnvelope") == Some(&Value::Bool(true));
    let synthesized = match &dispatch {
        ResolvedDispatch::Generator { descriptor, .. }
        | ResolvedDispatch::FeatureRoute { descriptor, .. } => {
            let gen_req = if let Some(bound) = &resource_case {
                bound.generation_request.clone()
            } else {
                build_generation_request(&target, route_record, descriptor, resource_anchor)?
            };
            Some(SynthesizedRequest::Generation(Box::new(gen_req)))
        }
        ResolvedDispatch::Transform { descriptor, .. } => Some(SynthesizedRequest::Transform(
            build_transform_request(&target, descriptor)?,
        )),
        ResolvedDispatch::AudioTransform { descriptor, .. } => Some(
            SynthesizedRequest::AudioTransform(build_audio_transform_request(&target, descriptor)?),
        ),
        ResolvedDispatch::DepthEstimator { .. } => {
            if target.mode != "depth"
                || target.geometry.batch != 1
                || target.geometry.frames != 1
                || target.geometry.width == 0
                || target.geometry.height == 0
            {
                return Err("depth calibration requires a single source image".to_owned());
            }
            Some(SynthesizedRequest::Depth(
                gen_core_iris::depth::DepthRequest {
                    image: synthetic_image(target.geometry.width, target.geometry.height),
                    resolution: gen_core_iris::depth::DepthResolution::Native,
                    ..Default::default()
                },
            ))
        }
        ResolvedDispatch::UtilityUnsupported { .. } => None,
    };

    Ok(ResolvedRoutePlan {
        target,
        model_spec,
        memory_evidence,
        route_record,
        dispatch,
        artifact,
        load_spec,
        memory_contract,
        selection,
        request: synthesized,
        resource_case,
    })
}

fn classify_route_record(
    registry: &ProviderRegistry,
    lane: RouteLane,
    route: &RouteRecord,
) -> (RouteDispatchKind, Option<&'static str>) {
    if route.bindings.generator.is_some() {
        return (RouteDispatchKind::Generator, None);
    }
    if let Some(feature_route) = &route.bindings.feature_route {
        if let Some(base_id) = feature_route.parent_provider_id {
            if registry.generator_descriptor(base_id).is_some() {
                return (RouteDispatchKind::FeatureRoute, Some(base_id));
            }
        }
    }
    if lane == RouteLane::Media
        && registry
            .transforms()
            .any(|t| (t.descriptor)().id == route.route_id)
    {
        return (RouteDispatchKind::Transform, None);
    }
    if lane == RouteLane::Audio
        && registry
            .audio_transforms()
            .any(|t| (t.descriptor)().id == route.route_id)
    {
        return (RouteDispatchKind::AudioTransform, None);
    }
    // Iris publishes its float32 depth API as a composed memory route. It cannot be represented
    // by an RGB Transform or Generator, but uses the same registered memory contract.
    if lane == RouteLane::Media
        && route.route_id == gen_core_iris::DEPTH_MODEL_ID
        && route.structure.memory_contract.is_some()
    {
        return (RouteDispatchKind::DepthEstimator, None);
    }
    (RouteDispatchKind::UtilityUnsupported, None)
}

fn resolve_dispatch<'a>(
    catalog: &CatalogRef<'a>,
    provider: &str,
    model_id: &str,
) -> Result<(Option<&'a RouteRecord>, ResolvedDispatch), String> {
    if let Some((lane, route)) = catalog.route_record(provider) {
        let registry = catalog
            .registry(lane)
            .ok_or_else(|| format!("catalog missing {:?} lane", lane))?;
        let (kind, base_route_id) = classify_route_record(registry, lane, route);
        let dispatch = match kind {
            RouteDispatchKind::Generator => {
                let descriptor = registry
                    .generator_descriptor(route.route_id)
                    .cloned()
                    .unwrap_or_else(|| route.compute_descriptor());
                ResolvedDispatch::Generator {
                    lane,
                    route_id: route.route_id,
                    descriptor: Box::new(descriptor),
                    has_render_plan: route.bindings.render_plan.is_some()
                        || registry.render_plan_registration(route.route_id).is_some(),
                    has_video_plan: route.bindings.video_plan.is_some()
                        || registry.has_video_plan(route.route_id),
                }
            }
            RouteDispatchKind::FeatureRoute => {
                let base_route_id = base_route_id.expect("classified FeatureRoute has base id");
                let descriptor = route
                    .bindings
                    .feature_route
                    .map(|fr| (fr.descriptor)())
                    .unwrap_or_else(|| route.compute_descriptor());
                ResolvedDispatch::FeatureRoute {
                    lane,
                    route_id: route.route_id,
                    base_route_id,
                    descriptor: Box::new(descriptor),
                    has_render_plan: route.bindings.render_plan.is_some()
                        || registry.render_plan_registration(route.route_id).is_some(),
                    has_video_plan: route.bindings.video_plan.is_some()
                        || registry.has_video_plan(route.route_id),
                }
            }
            RouteDispatchKind::Transform => {
                let reg = registry
                    .transforms()
                    .find(|t| (t.descriptor)().id == route.route_id)
                    .expect("classified Transform exists");
                let descriptor = (reg.descriptor)();
                ResolvedDispatch::Transform {
                    lane,
                    route_id: descriptor.id,
                    descriptor,
                }
            }
            RouteDispatchKind::AudioTransform => {
                let reg = registry
                    .audio_transforms()
                    .find(|t| (t.descriptor)().id == route.route_id)
                    .expect("classified AudioTransform exists");
                let descriptor = (reg.descriptor)();
                ResolvedDispatch::AudioTransform {
                    lane,
                    route_id: descriptor.id,
                    descriptor,
                }
            }
            RouteDispatchKind::DepthEstimator => ResolvedDispatch::DepthEstimator {
                lane,
                route_id: route.route_id,
                family: route.family,
            },
            RouteDispatchKind::UtilityUnsupported => ResolvedDispatch::UtilityUnsupported {
                lane,
                route_id: route.route_id.to_owned(),
                reason: format!(
                    "registered route {:?} on {} has no executable Generator, Transform, or AudioTransform binding",
                    route.route_id, catalog.backend
                ),
            },
        };
        return Ok((Some(route), dispatch));
    }

    for (lane, registry) in std::iter::once((RouteLane::Media, catalog.media))
        .chain(catalog.audio.into_iter().map(|a| (RouteLane::Audio, a)))
    {
        if let Some(descriptor) = registry.generator_descriptor(provider) {
            return Ok((
                None,
                ResolvedDispatch::Generator {
                    lane,
                    route_id: descriptor.id,
                    descriptor: Box::new(descriptor.clone()),
                    has_render_plan: registry.render_plan_registration(descriptor.id).is_some(),
                    has_video_plan: registry.has_video_plan(descriptor.id),
                },
            ));
        }
        if let Some(transform) = registry
            .transforms()
            .find(|t| (t.descriptor)().id == provider)
        {
            let descriptor = (transform.descriptor)();
            return Ok((
                None,
                ResolvedDispatch::Transform {
                    lane,
                    route_id: descriptor.id,
                    descriptor,
                },
            ));
        }
        if let Some(audio_transform) = registry
            .audio_transforms()
            .find(|t| (t.descriptor)().id == provider)
        {
            let descriptor = (audio_transform.descriptor)();
            return Ok((
                None,
                ResolvedDispatch::AudioTransform {
                    lane,
                    route_id: descriptor.id,
                    descriptor,
                },
            ));
        }
        if let Some(feature_route) = registry
            .feature_route_registrations()
            .find(|f| f.route_id == provider)
        {
            if let Some(base_route_id) = feature_route
                .parent_provider_id
                .filter(|base| registry.generator_descriptor(base).is_some())
            {
                let descriptor = (feature_route.descriptor)();
                return Ok((
                    None,
                    ResolvedDispatch::FeatureRoute {
                        lane,
                        route_id: feature_route.route_id,
                        base_route_id,
                        descriptor: Box::new(descriptor),
                        has_render_plan: feature_route.render_plan.is_some()
                            || registry
                                .render_plan_registration(feature_route.route_id)
                                .is_some(),
                        has_video_plan: registry.has_video_plan(feature_route.route_id),
                    },
                ));
            }
            return Ok((
                None,
                ResolvedDispatch::UtilityUnsupported {
                    lane,
                    route_id: feature_route.route_id.to_owned(),
                    reason: format!(
                        "feature route {:?} on {} has no registered base generator",
                        feature_route.route_id, catalog.backend
                    ),
                },
            ));
        }
    }

    Err(format!(
        "{} registered-route adapter has no registered route for provider {provider:?} (modelId {model_id:?})",
        catalog.backend
    ))
}

fn env_stem(id: &str) -> String {
    id.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() {
                ch.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

fn first_nonempty(candidates: impl IntoIterator<Item = Option<String>>) -> Option<String> {
    candidates
        .into_iter()
        .flatten()
        .find(|value| !value.trim().is_empty())
}

fn request_string(request: &Value, pointer: &str) -> Option<String> {
    request
        .pointer(pointer)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
}

fn download_identity_from_spec(
    model_spec: Option<&ModelSpec>,
    backend: &str,
    tier: &str,
) -> Option<(String, String)> {
    let downloads = model_spec?
        .product
        .fields
        .get("downloads")
        .and_then(Value::as_array)?;
    let select = |require_tier: bool| {
        downloads.iter().find_map(|entry| {
            let repo = entry.get("repo").and_then(Value::as_str)?;
            let revision = entry.get("revision").and_then(Value::as_str)?;
            let variant = entry.get("variant").and_then(Value::as_str).unwrap_or("");
            let matches_backend =
                entry
                    .get("platforms")
                    .and_then(Value::as_array)
                    .is_none_or(|platforms| {
                        platforms.iter().any(|p| {
                            let s = p.as_str().unwrap_or("");
                            (backend == "mlx" && s.contains("mac"))
                                || (backend == "candle"
                                    && (s.contains("win") || s.contains("linux")))
                        })
                    });
            let matches_tier = !require_tier
                || variant.eq_ignore_ascii_case(tier)
                || variant
                    .to_ascii_lowercase()
                    .contains(&tier.to_ascii_lowercase());
            (matches_backend && matches_tier).then(|| (repo.to_owned(), revision.to_owned()))
        })
    };
    select(true).or_else(|| select(false))
}

fn push_unique(list: &mut Vec<String>, value: String) {
    if !value.is_empty() && !list.contains(&value) {
        list.push(value);
    }
}

/// Collapse underscores between adjacent digits (`WAN2_2_TI2V_5B` -> `WAN22_TI2V_5B`,
/// `LTX_2_5` -> `LTX_25`) and around digit transitions (`LTX_2_5` -> `LTX25`) generically so
/// legacy environment prefixes resolve without hardcoding model IDs.
fn expand_stem_variants(stem: &str, out: &mut Vec<String>) {
    push_unique(out, stem.to_owned());

    let bytes = stem.as_bytes();
    let mut digit_pairs = String::with_capacity(stem.len());
    let mut alnum_digits = String::with_capacity(stem.len());
    for (idx, &b) in bytes.iter().enumerate() {
        let prev = idx.checked_sub(1).and_then(|i| bytes.get(i).copied());
        let next = bytes.get(idx + 1).copied();
        let between_digits = b == b'_'
            && prev.is_some_and(|c| c.is_ascii_digit())
            && next.is_some_and(|c| c.is_ascii_digit());
        let before_digit = b == b'_'
            && prev.is_some_and(|c| c.is_ascii_alphanumeric())
            && next.is_some_and(|c| c.is_ascii_digit());
        if !between_digits {
            digit_pairs.push(b as char);
        }
        if !between_digits && !before_digit {
            alnum_digits.push(b as char);
        }
    }
    push_unique(out, digit_pairs);
    push_unique(out, alnum_digits);
}

fn env_stems(
    target: &PlannedTarget,
    route_family: Option<&str>,
    backend: &str,
) -> (Vec<String>, Vec<String>) {
    let mut base_explicit = Vec::new();
    for raw in [&target.provider, &target.model_id] {
        let stem = env_stem(raw);
        expand_stem_variants(&stem, &mut base_explicit);
    }

    let backend_upper = env_stem(backend);
    let tier_upper = env_stem(&target.tier);
    let mut explicit = Vec::new();
    for stem in &base_explicit {
        push_unique(&mut explicit, stem.clone());
        if !backend_upper.is_empty() {
            push_unique(&mut explicit, format!("{stem}_{backend_upper}"));
        }
        if !tier_upper.is_empty() {
            push_unique(&mut explicit, format!("{stem}_{tier_upper}"));
        }
        if target.tier.eq_ignore_ascii_case("bf16") {
            push_unique(&mut explicit, format!("{stem}_DENSE"));
        }
    }

    let mut all = explicit.clone();
    if let Some(family) = route_family {
        let stem = env_stem(family);
        let mut family_variants = Vec::new();
        expand_stem_variants(&stem, &mut family_variants);
        for variant in family_variants {
            push_unique(&mut all, variant.clone());
            if !backend_upper.is_empty() {
                push_unique(&mut all, format!("{variant}_{backend_upper}"));
            }
            if !tier_upper.is_empty() {
                push_unique(&mut all, format!("{variant}_{tier_upper}"));
            }
            if target.tier.eq_ignore_ascii_case("bf16") {
                push_unique(&mut all, format!("{variant}_DENSE"));
            }
        }
    }
    (explicit, all)
}

fn parse_adapter_items(items: &[Value]) -> Result<Vec<AdapterSpec>, String> {
    let mut adapters = Vec::with_capacity(items.len());
    for item in items {
        let path = item
            .get("path")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| "artifact.adapters[].path must be a non-empty string".to_owned())?;
        let scale = item
            .get("scale")
            .or_else(|| item.get("weight"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32;
        if !scale.is_finite() {
            return Err("artifact.adapters[].scale must be a finite number".to_owned());
        }
        let kind = match item.get("kind").and_then(Value::as_str).unwrap_or("lora") {
            "lora" => AdapterKind::Lora,
            "lokr" => AdapterKind::Lokr,
            other => return Err(format!("unsupported adapter kind {other:?}")),
        };
        adapters.push(AdapterSpec::new(PathBuf::from(path), scale, kind));
    }
    Ok(adapters)
}

fn resolve_lora_file_path(raw_path: &str, file_hint: Option<&str>) -> Result<PathBuf, String> {
    let base = PathBuf::from(raw_path);
    if let Some(file) = file_hint.filter(|value| !value.trim().is_empty()) {
        return Ok(base.join(file));
    }
    if base.is_dir() {
        let mut candidates = Vec::new();
        let entries = std::fs::read_dir(&base)
            .map_err(|error| format!("read LoRA directory {}: {error}", base.display()))?;
        for entry in entries {
            let path = entry
                .map_err(|error| format!("read LoRA entry in {}: {error}", base.display()))?
                .path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            {
                candidates.push(path);
            }
        }
        candidates.sort();
        if candidates.len() == 1 {
            return Ok(candidates.remove(0));
        }
        if candidates.len() > 1 {
            return Err(format!(
                "ambiguous LoRA directory {} contains {} .safetensors files; pass SCENEWORKS_ADAPTER_ADAPTERS_JSON or an explicit file path",
                base.display(),
                candidates.len()
            ));
        }
    }
    Ok(base)
}

fn target_env_tokens(target: &PlannedTarget) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    for raw in [&target.model_id, &target.provider] {
        for token in env_stem(raw).split('_') {
            if !token.is_empty() {
                tokens.insert(token.to_owned());
            }
        }
    }
    tokens
}

fn path_to_weights_source(path: &str) -> WeightsSource {
    let pb = PathBuf::from(path);
    if pb.is_file() {
        WeightsSource::File(pb)
    } else {
        WeightsSource::Dir(pb)
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_artifact_source(
    request: &Value,
    target: &PlannedTarget,
    backend: &str,
    model_spec: Option<&ModelSpec>,
    route_record: Option<&RouteRecord>,
    dispatch: &ResolvedDispatch,
    env: &dyn Fn(&str) -> Option<String>,
    env_keys: Option<&[String]>,
) -> Result<ResolvedArtifactSource, String> {
    let route_family = route_record.map(|r| r.family).or_else(|| dispatch.family());
    let (explicit_stems, all_stems) = env_stems(target, route_family, backend);

    let env_for_stems = |stems: &[String], suffix: &str| -> Option<String> {
        stems
            .iter()
            .find_map(|stem| env(&format!("SCENEWORKS_{stem}_{suffix}")))
            .filter(|value| !value.trim().is_empty())
    };

    let weights_file = first_nonempty([
        request_string(request, "/weightsFile"),
        request_string(request, "/artifact/file"),
        request_string(request, "/planned/artifact/file"),
        env("SCENEWORKS_ADAPTER_WEIGHTS_FILE"),
        env_for_stems(&all_stems, "FILE"),
    ]);
    let weights_dir = first_nonempty([
        request_string(request, "/weightsRoot"),
        request_string(request, "/artifact/root"),
        request_string(request, "/planned/artifact/root"),
        env("SCENEWORKS_ADAPTER_WEIGHTS_ROOT"),
        env("SCENEWORKS_WEIGHTS_ROOT"),
        env_for_stems(&all_stems, "ROOT"),
    ]);

    let weights = if let Some(file) = weights_file {
        WeightsSource::File(PathBuf::from(file))
    } else if let Some(dir) = weights_dir {
        WeightsSource::Dir(PathBuf::from(dir))
    } else {
        WeightsSource::Dir(PathBuf::from(format!(
            "/__sceneworks_unprovisioned__/{}/{}",
            target.provider, target.tier
        )))
    };

    let spec_download = download_identity_from_spec(model_spec, backend, &target.tier);
    let repository = first_nonempty([
        request_string(request, "/artifact/repository"),
        request_string(request, "/planned/artifact/repository"),
        env("SCENEWORKS_ADAPTER_REPOSITORY"),
        env_for_stems(&all_stems, "REPOSITORY"),
        spec_download.as_ref().map(|(repo, _)| repo.clone()),
    ])
    .unwrap_or_else(|| format!("local/{}", target.model_id));

    let resolved_revision = first_nonempty([
        request_string(request, "/artifact/resolvedRevision"),
        request_string(request, "/planned/artifact/resolvedRevision"),
        env("SCENEWORKS_ADAPTER_REVISION"),
        env_for_stems(&all_stems, "REVISION"),
        spec_download.map(|(_, rev)| rev),
    ])
    .unwrap_or_else(|| "0".repeat(40));

    let text_encoder = first_nonempty([
        request_string(request, "/textEncoderRoot"),
        request_string(request, "/artifact/textEncoderRoot"),
        env("SCENEWORKS_ADAPTER_TEXT_ENCODER_ROOT"),
        env_for_stems(&all_stems, "TEXT_ENCODER_ROOT"),
    ])
    .map(|path| WeightsSource::Dir(PathBuf::from(path)));

    let control = first_nonempty([
        request_string(request, "/controlPath"),
        request_string(request, "/artifact/controlPath"),
        env("SCENEWORKS_ADAPTER_CONTROL_PATH"),
        env_for_stems(&all_stems, "CONTROL_PATH"),
    ])
    .map(|path| path_to_weights_source(&path));

    let identity_source = |field: &str, suffix: &str| {
        first_nonempty([
            request_string(request, &format!("/artifact/identity/{field}")),
            env(&format!("SCENEWORKS_ADAPTER_IDENTITY_{suffix}")),
        ])
        .map(|path| path_to_weights_source(&path))
    };
    let identity = IdentityWeights {
        encoder: identity_source("encoder", "ENCODER"),
        eva: identity_source("eva", "EVA"),
        face_dir: identity_source("faceDir", "FACE_DIR"),
    };
    let identity =
        (identity.encoder.is_some() || identity.eva.is_some() || identity.face_dir.is_some())
            .then_some(identity);
    let ip_adapter = first_nonempty([
        request_string(request, "/artifact/ipAdapterPath"),
        env("SCENEWORKS_ADAPTER_IP_ADAPTER_PATH"),
    ])
    .map(|path| path_to_weights_source(&path));

    let mut components_map: BTreeMap<String, WeightsSource> = BTreeMap::new();
    if let Some(map) = request
        .get("components")
        .or_else(|| request.pointer("/artifact/components"))
        .and_then(Value::as_object)
    {
        for (name, value) in map {
            let path = value
                .as_str()
                .ok_or_else(|| format!("components.{name} must be a path string"))?;
            components_map.insert(name.clone(), path_to_weights_source(path));
        }
    }

    let required_components: &[&str] = dispatch
        .model_descriptor()
        .map_or(&[], |desc| desc.required_components);
    let mut candidate_components: BTreeSet<String> = required_components
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    if let Some(keys) = env_keys {
        let component_name = |suffix: &str| {
            required_components
                .iter()
                .find(|name| env_stem(name) == suffix)
                .map(|name| (*name).to_owned())
                .unwrap_or_else(|| suffix.to_ascii_lowercase())
        };
        for key in keys {
            if let Some(suffix) = key.strip_prefix("SCENEWORKS_ADAPTER_COMPONENT_") {
                if !suffix.is_empty() {
                    candidate_components.insert(component_name(suffix));
                }
            }
            for stem in &explicit_stems {
                let prefix = format!("SCENEWORKS_{stem}_COMPONENT_");
                if let Some(suffix) = key.strip_prefix(&prefix) {
                    if !suffix.is_empty() {
                        candidate_components.insert(component_name(suffix));
                    }
                }
            }
        }
    } else {
        for standard in [
            "text_encoder",
            "vae",
            "autoencoder",
            "tokenizer",
            "tokenizer_clip_l",
            "tokenizer_clip_bigg",
            "vae_fp16_fix",
            "base_snapshot",
            "upsampler",
        ] {
            candidate_components.insert(standard.to_owned());
        }
    }

    for name in candidate_components {
        if components_map.contains_key(&name) {
            continue;
        }
        let comp_stem = env_stem(&name);
        let is_required = required_components.contains(&name.as_str());
        let search_stems = if is_required {
            &all_stems
        } else {
            &explicit_stems
        };
        let resolved = first_nonempty([
            env(&format!("SCENEWORKS_ADAPTER_COMPONENT_{comp_stem}")),
            env_for_stems(search_stems, &format!("COMPONENT_{comp_stem}")),
        ]);
        if let Some(path) = resolved {
            components_map.insert(name, path_to_weights_source(&path));
        }
    }
    let components: Vec<(String, WeightsSource)> = components_map.into_iter().collect();

    let mut adapters = Vec::new();
    if let Some(items) = request
        .get("adapters")
        .or_else(|| request.pointer("/artifact/adapters"))
        .and_then(Value::as_array)
    {
        adapters = parse_adapter_items(items)?;
    } else if let Some(raw_json) =
        env("SCENEWORKS_ADAPTER_ADAPTERS_JSON").filter(|value| !value.trim().is_empty())
    {
        let parsed: Value = serde_json::from_str(&raw_json)
            .map_err(|error| format!("parse SCENEWORKS_ADAPTER_ADAPTERS_JSON: {error}"))?;
        let items = parsed
            .as_array()
            .ok_or_else(|| "SCENEWORKS_ADAPTER_ADAPTERS_JSON must be a JSON array".to_owned())?;
        adapters = parse_adapter_items(items)?;
    } else {
        // Generic env fallback derived strictly from route/model stems (zero per-family arms).
        let direct_lora = first_nonempty([
            env("SCENEWORKS_ADAPTER_LORA_PATH"),
            env("SCENEWORKS_ADAPTER_LORA_ROOT"),
            env_for_stems(&explicit_stems, "LORA_PATH"),
            env_for_stems(&explicit_stems, "LORA_ROOT"),
        ]);
        if let Some(raw_path) = direct_lora {
            let file_hint = first_nonempty([
                env("SCENEWORKS_ADAPTER_LORA_FILE"),
                env_for_stems(&explicit_stems, "LORA_FILE"),
            ]);
            let resolved_path = resolve_lora_file_path(&raw_path, file_hint.as_deref())?;
            adapters.push(AdapterSpec::new(resolved_path, 1.0, AdapterKind::Lora));
        } else if let Some(keys) = env_keys {
            let tokens = target_env_tokens(target);
            let mut matched_keys: Vec<(&str, &str)> = keys
                .iter()
                .filter_map(|key| {
                    let stem = key.strip_prefix("SCENEWORKS_").and_then(|rest| {
                        rest.strip_suffix("_LORA_PATH")
                            .or_else(|| rest.strip_suffix("_LORA_ROOT"))
                    })?;
                    let stem_tokens: Vec<&str> =
                        stem.split('_').filter(|part| !part.is_empty()).collect();
                    if stem_tokens.is_empty()
                        || stem_tokens.iter().any(|part| !tokens.contains(*part))
                    {
                        return None;
                    }
                    Some((key.as_str(), stem))
                })
                .collect();
            matched_keys.sort_unstable();
            for (key, stem) in matched_keys {
                if let Some(raw_path) = env(key).filter(|value| !value.trim().is_empty()) {
                    let file_hint = env(&format!("SCENEWORKS_{stem}_LORA_FILE"));
                    let resolved_path = resolve_lora_file_path(&raw_path, file_hint.as_deref())?;
                    adapters.push(AdapterSpec::new(resolved_path, 1.0, AdapterKind::Lora));
                    break;
                }
            }
        }
    }

    Ok(ResolvedArtifactSource {
        weights,
        repository,
        resolved_revision,
        text_encoder,
        control,
        ip_adapter,
        identity,
        components,
        adapters,
    })
}

fn build_load_spec(
    target: &PlannedTarget,
    route_record: Option<&RouteRecord>,
    dispatch: &ResolvedDispatch,
    artifact: &ResolvedArtifactSource,
    selection: &MemorySelection,
    precision: Precision,
    quant: Option<Quant>,
) -> LoadSpec {
    let offload_policy = offload_policy_for_strategy(
        target.strategy_rung,
        selection.parameters.stage_residency,
        target.offload_policy_override,
        route_record,
    );
    let mut spec = LoadSpec::new(artifact.weights.clone())
        .with_offload_policy(offload_policy)
        .with_load_shape(target.load_shape)
        .with_resolved_route(target.model_id.clone());
    spec.precision = precision;
    if let Some(text_encoder) = &artifact.text_encoder {
        spec.text_encoder = Some(text_encoder.clone());
    }
    if let Some(control) = &artifact.control {
        spec.control = Some(control.clone());
    }
    spec.ip_adapter = artifact.ip_adapter.clone();
    spec.identity = artifact.identity.clone();
    for (name, source) in &artifact.components {
        spec = spec.with_component(name.clone(), source.clone());
    }
    for adapter in &artifact.adapters {
        spec.adapters.push(adapter.clone());
    }
    if let Some(quant) = quant {
        let supports_load_quant = dispatch
            .model_descriptor()
            .is_some_and(|desc| desc.capabilities.supported_quants.contains(&quant));
        if supports_load_quant {
            let candidate = spec.clone().with_quant(quant);
            let dir_rejects_quant = matches!(candidate.weights, WeightsSource::Dir(_))
                && route_record.is_some_and(|route| {
                    route.structure.memory_contract.is_some()
                        && route
                            .validate_memory_load(&candidate, RouteMemoryDerivationMode::Production)
                            .is_err()
                        && route
                            .validate_memory_load(&spec, RouteMemoryDerivationMode::Production)
                            .is_ok()
                });
            if !dir_rejects_quant {
                spec = candidate;
            }
        }
    }
    spec
}

fn resolve_memory_contract(
    catalog: &CatalogRef<'_>,
    dispatch: &ResolvedDispatch,
    spec: &LoadSpec,
) -> Result<Option<MemoryProviderContract>, String> {
    let registry = match catalog.registry(dispatch.lane()) {
        Some(registry) => registry,
        None => return Ok(None),
    };
    let candidate_ids: Vec<&str> = match dispatch {
        ResolvedDispatch::Generator { route_id, .. } => vec![*route_id],
        ResolvedDispatch::FeatureRoute {
            route_id,
            base_route_id,
            ..
        } => vec![*route_id, *base_route_id],
        ResolvedDispatch::Transform { route_id, .. }
        | ResolvedDispatch::DepthEstimator { route_id, .. }
            if registry
                .route_record(route_id)
                .is_some_and(|route| route.structure.memory_contract.is_some()) =>
        {
            vec![*route_id]
        }
        ResolvedDispatch::Transform { .. }
        | ResolvedDispatch::DepthEstimator { .. }
        | ResolvedDispatch::AudioTransform { .. }
        | ResolvedDispatch::UtilityUnsupported { .. } => return Ok(None),
    };

    for &id in &candidate_ids {
        // Weights-free derivation never opens files on disk and works in both preflight and unit
        // tests; fall back to `memory_strategy_contract` when a route has not adopted
        // `structure.memory_contract` yet.
        match registry.weights_free_memory_contract(id, spec) {
            Ok(Some(mut contract)) => {
                if let Some(memory) = registry
                    .route_record(id)
                    .and_then(|route| route.structure.memory_contract.as_ref())
                {
                    let declaration = memory.calibration;
                    if declaration.weights_free != RouteCalibrationSource::None
                        && declaration.weights_free != declaration.production_default
                    {
                        // The registry behavior identity may differ from the production identity.
                        // A fixed production default is known before load. For an artifact-defined
                        // identity, defer equality to the loaded provider's contract.
                        match declaration.production_default {
                            RouteCalibrationSource::Fixed(fingerprint) => {
                                if let Some(calibration) = &mut contract.calibration {
                                    calibration.fingerprint = fingerprint.to_owned();
                                }
                            }
                            _ => contract.calibration = None,
                        }
                    }
                }
                return Ok(Some(contract));
            }
            Ok(None) => {}
            Err(error) => {
                // If the route has no generator/composed registration under this id (e.g. a
                // feature route whose contract lives on its base generator), try the fallback.
                if candidate_ids.len() > 1 && id != *candidate_ids.last().unwrap() {
                    continue;
                }
                return Err(format!(
                    "resolve weights-free memory contract for {id:?}: {error}"
                ));
            }
        }
        if let Ok(Some(contract)) = registry.memory_strategy_contract(id, spec) {
            return Ok(Some(contract));
        }
    }
    Ok(None)
}

fn build_memory_selection(
    target: &PlannedTarget,
    dispatch: &ResolvedDispatch,
    precision: Precision,
    quant: Option<Quant>,
) -> Result<MemorySelection, String> {
    let params = &target.strategy_parameters;
    let opt_u32 = |name: &str| -> Result<Option<u32>, String> {
        params
            .get(name)
            .map(|value| {
                value
                    .as_u64()
                    .ok_or_else(|| format!("planned.strategy.parameters.{name} must be an integer"))
                    .and_then(|v| {
                        u32::try_from(v)
                            .map_err(|_| format!("planned.strategy.parameters.{name} exceeds u32"))
                    })
            })
            .transpose()
    };
    let stage_residency = params
        .get("stageResidency")
        .map(|value| {
            value.as_bool().ok_or_else(|| {
                "planned.strategy.parameters.stageResidency must be a boolean".to_owned()
            })
        })
        .transpose()?;
    let transformer_window_component = params
        .get("transformerWindowComponent")
        .map(|value| match value.as_str() {
            Some("dit") => Ok(TransformerComponent::Dit),
            Some("text_encoder") => Ok(TransformerComponent::TextEncoder),
            Some("both") => Ok(TransformerComponent::Both),
            _ => Err(
                "planned.strategy.parameters.transformerWindowComponent must be dit|text_encoder|both"
                    .to_owned(),
            ),
        })
        .transpose()?;
    let transformer_window_size = opt_u32("transformerWindowSize")?;

    let declared_floors = dispatch
        .model_descriptor()
        .map_or(&[][..], |desc| desc.capabilities.component_precision_floors);

    Ok(MemorySelection {
        strategy: target.strategy_rung,
        parameters: MemoryStrategyParameters {
            stage_residency,
            decode_tile_edge: opt_u32("decodeTileEdge")?,
            decode_overlap: opt_u32("decodeOverlap")?,
            attention_chunk_size: opt_u32("attentionChunkSize")?,
            transformer_window_size,
            transformer_window_component: transformer_window_component
                .or_else(|| transformer_window_size.map(|_| TransformerComponent::Dit)),
        },
        tier: MemoryNumericTier {
            precision,
            quant,
            component_precision_floors: active_component_floors(declared_floors, quant),
        },
    })
}

fn parse_fixture_seed_and_steps(fixture: &str) -> (u64, Option<u32>) {
    let seed = fixture
        .split('-')
        .find_map(|token| {
            token
                .strip_prefix("seed")
                .and_then(|s| s.parse::<u64>().ok())
        })
        .unwrap_or(DEFAULT_CALIBRATION_SEED);
    let steps = fixture.split('-').find_map(|token| {
        token
            .strip_prefix("step")
            .and_then(|s| s.parse::<u32>().ok())
    });
    (seed, steps)
}

fn resolve_legal_steps(
    fixture_steps: Option<u32>,
    route: Option<&RouteRecord>,
    descriptor: &ModelDescriptor,
) -> Option<u32> {
    let support = &descriptor.capabilities.supported_steps;
    let route_default = route.and_then(|r| r.defaults.steps);
    if let Some(steps) = fixture_steps {
        if support.admits(steps) {
            return Some(steps);
        }
    }
    if let Some(default_steps) = route_default {
        if support.admits(default_steps) {
            return Some(default_steps);
        }
    }
    match support {
        StepSupport::Exact(allowed) => allowed.first().copied(),
        StepSupport::Range { min, .. } => Some((*min).max(1)),
        StepSupport::Unconstrained => Some(2),
    }
}

fn parse_fixture_fps(fixture: &str) -> Option<u32> {
    fixture.split('-').find_map(|token| {
        token
            .strip_prefix("fps")
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|fps| *fps > 0)
    })
}

fn synthetic_animation_plane(width: u32, height: u32, salt: u32) -> Image {
    let w = width.max(1);
    let h = height.max(1);
    let row_bytes = (w as usize) * 3;
    let mut base_row = Vec::with_capacity(row_bytes);
    for x in 0..w {
        let base = x.wrapping_mul(7).wrapping_add(salt);
        base_row.push((base % 251) as u8);
        base_row.push((base.wrapping_mul(3) % 241) as u8);
        base_row.push((base.wrapping_mul(5) % 239) as u8);
    }
    let mut pixels = vec![0_u8; row_bytes * (h as usize)];
    for y in 0..(h as usize) {
        let offset = (y % w as usize) * 3;
        let dst = &mut pixels[y * row_bytes..(y + 1) * row_bytes];
        let tail = row_bytes - offset;
        dst[..tail].copy_from_slice(&base_row[offset..]);
        if offset > 0 {
            dst[tail..].copy_from_slice(&base_row[..offset]);
        }
    }
    Image {
        width: w,
        height: h,
        pixels,
    }
}

fn synthetic_image(width: u32, height: u32) -> Image {
    let w = width.max(1);
    let h = height.max(1);
    Image {
        width: w,
        height: h,
        pixels: crate::synthetic_reference_rgb(w, h),
    }
}

fn synthetic_mask(width: u32, height: u32) -> Image {
    let w = width.max(1);
    let h = height.max(1);
    let mut pixels = vec![0_u8; (w as usize) * (h as usize) * 3];
    for y in (h / 4)..(3 * h / 4).max(h / 4 + 1) {
        for x in (w / 4)..(3 * w / 4).max(w / 4 + 1) {
            let offset = ((y as usize) * (w as usize) + (x as usize)) * 3;
            if offset + 2 < pixels.len() {
                pixels[offset] = 255;
                pixels[offset + 1] = 255;
                pixels[offset + 2] = 255;
            }
        }
    }
    Image {
        width: w,
        height: h,
        pixels,
    }
}

fn synthetic_audio_track(sample_rate: u32) -> AudioTrack {
    let rate = sample_rate.max(8_000);
    let len = (rate as usize) * DEFAULT_SYNTHETIC_AUDIO_SECS;
    let samples = (0..len)
        .map(|i| {
            let t = (i as f32) / (rate as f32);
            (t * std::f32::consts::TAU * 220.0).sin() * 0.1
        })
        .collect();
    AudioTrack {
        samples,
        sample_rate: rate,
        channels: 1,
        stems: Vec::new(),
    }
}

fn first_control_kind(route: Option<&RouteRecord>, descriptor: &ModelDescriptor) -> ControlKind {
    let policy = route
        .and_then(|r| r.structure.conditioning.control_kinds.as_ref())
        .or(descriptor.control_kinds.as_ref());
    match policy {
        Some(AcceptedControlKinds::Only(kinds)) => {
            kinds.first().cloned().unwrap_or(ControlKind::Canny)
        }
        Some(AcceptedControlKinds::Any) | None => ControlKind::Canny,
    }
}

fn build_generation_request(
    target: &PlannedTarget,
    route: Option<&RouteRecord>,
    descriptor: &ModelDescriptor,
    resource_anchor: bool,
) -> Result<GenerationRequest, String> {
    let modality = descriptor.modality;
    let caps = &descriptor.capabilities;
    let (seed, fixture_steps) = parse_fixture_seed_and_steps(&target.fixture);

    // Geometry validation driven strictly by declared Modality & Capabilities.
    match modality {
        Modality::Image => {
            if target.geometry.frames != 1 {
                return Err(format!(
                    "image route {:?} requires geometry.frames == 1, got {}",
                    descriptor.id, target.geometry.frames
                ));
            }
            if target.geometry.batch == 0 || target.geometry.batch > caps.max_count.max(1) {
                return Err(format!(
                    "image route {:?} requires 1 <= geometry.batch <= {}, got {}",
                    descriptor.id,
                    caps.max_count.max(1),
                    target.geometry.batch
                ));
            }
            validate_spatial_bounds(descriptor, target.geometry.width, target.geometry.height)?;
        }
        Modality::Video => {
            if target.geometry.batch != 1 {
                return Err(format!(
                    "video route {:?} requires geometry.batch == 1, got {}",
                    descriptor.id, target.geometry.batch
                ));
            }
            if target.geometry.frames == 0 {
                return Err(format!(
                    "video route {:?} requires positive geometry.frames",
                    descriptor.id
                ));
            }
            validate_spatial_bounds(descriptor, target.geometry.width, target.geometry.height)?;
        }
        Modality::Both => {
            if target.geometry.batch == 0 || target.geometry.frames == 0 {
                return Err(format!(
                    "route {:?} requires positive geometry.batch and geometry.frames",
                    descriptor.id
                ));
            }
            validate_spatial_bounds(descriptor, target.geometry.width, target.geometry.height)?;
        }
        Modality::Audio | Modality::Vector => {}
    }

    let prompt = match modality {
        Modality::Audio => DEFAULT_AUDIO_PROMPT.to_owned(),
        Modality::Vector => DEFAULT_VECTOR_PROMPT.to_owned(),
        Modality::Image | Modality::Video | Modality::Both => {
            if resource_anchor {
                crate::native_boundary::RESOURCE_ANCHOR_PROMPT.to_owned()
            } else {
                DEFAULT_CALIBRATION_PROMPT.to_owned()
            }
        }
    };

    let mut req = GenerationRequest {
        prompt,
        width: target.geometry.width,
        height: target.geometry.height,
        count: target.geometry.batch.max(1),
        seed: Some(seed),
        steps: resolve_legal_steps(fixture_steps, route, descriptor),
        guidance: caps
            .supports_guidance
            .then(|| route.and_then(|r| r.defaults.guidance))
            .flatten(),
        ..Default::default()
    };
    if target.model_id == "ltx_2_5" && target.transformer_variant.as_deref() == Some("dev") {
        req.steps = Some(30);
        req.guidance = None;
    }

    let accepts = |kind: ConditioningKind| caps.conditioning.contains(&kind);
    let default_strength = route.and_then(|r| r.defaults.strength);

    let resolved_video_fps = target
        .geometry
        .fps
        .or_else(|| parse_fixture_fps(&target.fixture))
        .unwrap_or(DEFAULT_VIDEO_FPS);

    if modality == Modality::Video || (modality == Modality::Both && target.geometry.frames > 1) {
        req.frames = Some(target.geometry.frames);
        req.fps = Some(resolved_video_fps);
        req.video_mode = calibration_video_mode(target)?;
    }

    match modality {
        Modality::Audio => {
            let voice = route
                .and_then(|r| r.defaults.audio_voice)
                .or_else(|| caps.audio_voices.first().copied())
                .map(str::to_owned);
            let sample_rate = route
                .and_then(|r| r.defaults.audio_sample_rate)
                .or_else(|| caps.audio_sample_rates.first().copied());
            let language = route
                .and_then(|r| r.defaults.audio_language)
                .or_else(|| caps.audio_languages.first().copied())
                .map(str::to_owned);
            let target_duration = target.geometry.duration_secs.or_else(|| {
                caps.max_audio_duration_secs
                    .map(|max_secs| max_secs.min(4.0))
            });
            req.audio = Some(AudioParams {
                voice,
                language,
                target_duration,
                sample_rate,
                ..Default::default()
            });
        }
        Modality::Image | Modality::Video | Modality::Both | Modality::Vector => {}
    }

    // Attach conditioning based on planned mode + overlay + RouteRecord declared conditioning kinds.
    attach_mode_conditioning(
        &mut req,
        target,
        route,
        descriptor,
        accepts,
        default_strength,
    )?;

    Ok(req)
}

fn calibration_video_mode(target: &PlannedTarget) -> Result<Option<VideoMode>, String> {
    if matches!(
        target.provider.as_str(),
        "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled"
    ) {
        // LTX derives the route intent from conditioning. Its provider video mode
        // is the independent audio selection, also used by the production worker.
        let mut modes = target
            .overlay
            .split('+')
            .filter_map(|axis| axis.strip_prefix("provider_video_mode:"));
        let mode = match modes.next() {
            None => None,
            Some("no_audio") => Some(VideoMode::from_name("no_audio")),
            Some(mode) => return Err(format!("unsupported LTX provider video mode {mode:?}")),
        };
        if modes.next().is_some() {
            return Err("duplicate LTX provider video mode in calibration overlay".to_owned());
        }
        Ok(mode)
    } else {
        Ok(Some(VideoMode::from_name(&target.mode)))
    }
}

fn validate_spatial_bounds(
    descriptor: &ModelDescriptor,
    width: u32,
    height: u32,
) -> Result<(), String> {
    let caps = &descriptor.capabilities;
    if width == 0 || height == 0 {
        return Err(format!(
            "route {:?} requires positive width/height, got {width}x{height}",
            descriptor.id
        ));
    }
    if caps.min_size > 0 && (width < caps.min_size || height < caps.min_size) {
        return Err(format!(
            "route {:?} requires dimensions >= {}, got {width}x{height}",
            descriptor.id, caps.min_size
        ));
    }
    if caps.max_size > 0 && (width > caps.max_size || height > caps.max_size) {
        return Err(format!(
            "route {:?} requires dimensions <= {}, got {width}x{height}",
            descriptor.id, caps.max_size
        ));
    }
    Ok(())
}

/// Attach the ordered `Reference(strength: None) + Mask + ControlClip(frames, mask)` carrier
/// required by animation routes (`GenerationRequest::scail2_animation_conditioning()`).
fn attach_animation_carrier(req: &mut GenerationRequest, width: u32, height: u32, frames: u32) {
    let frame_count = frames.max(1);
    req.conditioning.push(Conditioning::Reference {
        image: synthetic_animation_plane(width, height, 2),
        strength: None,
    });
    req.conditioning.push(Conditioning::Mask {
        image: synthetic_animation_plane(width, height, 3),
    });
    req.conditioning.push(Conditioning::ControlClip {
        frames: (0..frame_count)
            .map(|index| synthetic_animation_plane(width, height, 100 + index))
            .collect(),
        mask: (0..frame_count)
            .map(|index| synthetic_animation_plane(width, height, 5_000 + index))
            .collect(),
        masking_strength: 1.0,
        start_frame: 0,
        mode: ReplacementMode::default(),
    });
}

/// Wan's replacement carrier is distinct from SCAIL's animation carrier: the
/// clip is first, then references without per-image strengths, and the ordered
/// pixels bind a synthetic calibration fixture's replacement identity.
fn attach_wan_replacement_carrier(
    req: &mut GenerationRequest,
    width: u32,
    height: u32,
    frames: u32,
) {
    use sha2::{Digest, Sha256};
    let clip: Vec<_> = (0..frames)
        .map(|index| synthetic_animation_plane(width, height, 100 + index))
        .collect();
    let masks: Vec<_> = (0..frames)
        .map(|index| synthetic_animation_plane(width, height, 5_000 + index))
        .collect();
    let reference = synthetic_animation_plane(width, height, 2);
    let mut digest = Sha256::new();
    digest.update(b"sceneworks-calibration-wan-replacement-v1");
    digest.update(width.to_le_bytes());
    digest.update(height.to_le_bytes());
    digest.update(frames.to_le_bytes());
    for plane in clip.iter().chain(&masks).chain(std::iter::once(&reference)) {
        digest.update(&plane.pixels);
    }
    req.video_mode = Some(VideoMode::from_name(&format!(
        "replace_person@{:x}",
        digest.finalize()
    )));
    req.conditioning.push(Conditioning::ControlClip {
        frames: clip,
        mask: masks,
        masking_strength: 1.0,
        start_frame: 0,
        mode: ReplacementMode::default(),
    });
    req.conditioning.push(Conditioning::Reference {
        image: reference,
        strength: None,
    });
}

fn attach_mode_conditioning(
    req: &mut GenerationRequest,
    target: &PlannedTarget,
    route: Option<&RouteRecord>,
    descriptor: &ModelDescriptor,
    accepts: impl Fn(ConditioningKind) -> bool,
    default_strength: Option<f32>,
) -> Result<(), String> {
    let w = target.geometry.width.max(64);
    let h = target.geometry.height.max(64);

    match target.mode.as_str() {
        "image_to_image" | "edit_image" | "edit" | "upscale" | "character_image" => {
            let image = if target.mode == "character_image"
                && matches!(target.provider.as_str(), "pulid_flux" | "instantid")
            {
                // Both native identity branches detect a face before computing
                // conditioning. A generated RGB pattern can never exercise that
                // route. Reuse the repository's existing PuLID portrait fixture.
                let rgb = image::load_from_memory(include_bytes!(
                    "../../../tests/fixtures/describer-compare/pulid-flux-portrait.png"
                ))
                .map_err(|error| format!("decode identity calibration portrait: {error}"))?
                .resize_exact(w, h, image::imageops::FilterType::Lanczos3)
                .to_rgb8();
                Image {
                    width: w,
                    height: h,
                    pixels: rgb.into_raw(),
                }
            } else {
                synthetic_image(w, h)
            };
            let strength = if target.provider == "ideogram_4_6_dev" {
                None
            } else {
                default_strength.or_else(|| (target.mode == "character_image").then_some(1.0))
            };
            if accepts(ConditioningKind::Reference) {
                req.conditioning
                    .push(Conditioning::Reference { image, strength });
            } else if accepts(ConditioningKind::MultiReference) {
                req.conditioning.push(Conditioning::MultiReference {
                    images: vec![image],
                });
            } else {
                req.source_image = Some(image);
            }
        }
        "inpaint" => {
            let image = synthetic_image(w, h);
            if accepts(ConditioningKind::Reference) {
                req.conditioning.push(Conditioning::Reference {
                    image,
                    strength: default_strength,
                });
            }
            if accepts(ConditioningKind::Mask) {
                req.conditioning.push(Conditioning::Mask {
                    image: synthetic_mask(w, h),
                });
            }
        }
        "control" | "control_image" if accepts(ConditioningKind::Control) => {
            req.conditioning.push(Conditioning::Control {
                image: synthetic_image(w, h),
                kind: first_control_kind(route, descriptor),
                scale: default_strength,
            });
        }
        "image_to_video" => {
            let image = synthetic_image(w, h);
            if accepts(ConditioningKind::Reference) {
                req.conditioning.push(Conditioning::Reference {
                    image,
                    strength: Some(1.0),
                });
            } else if accepts(ConditioningKind::Keyframe) {
                req.conditioning.push(Conditioning::Keyframe {
                    image,
                    frame_idx: 0,
                    strength: 1.0,
                });
            }
        }
        "first_last_frame" => {
            let first = synthetic_image(w, h);
            let last = synthetic_image(w, h);
            if accepts(ConditioningKind::Keyframe) {
                let last_idx = i32::try_from(target.geometry.frames.saturating_sub(1)).unwrap_or(0);
                req.conditioning.push(Conditioning::Keyframe {
                    image: first,
                    frame_idx: 0,
                    strength: 1.0,
                });
                req.conditioning.push(Conditioning::Keyframe {
                    image: last,
                    frame_idx: last_idx,
                    strength: 1.0,
                });
            } else if accepts(ConditioningKind::Reference) {
                req.conditioning.push(Conditioning::Reference {
                    image: first,
                    strength: Some(1.0),
                });
            }
        }
        "last_frame_to_video" | "last_only" => {
            let last = synthetic_image(w, h);
            if accepts(ConditioningKind::Keyframe) {
                let last_idx = i32::try_from(target.geometry.frames.saturating_sub(1)).unwrap_or(0);
                req.conditioning.push(Conditioning::Keyframe {
                    image: last,
                    frame_idx: last_idx,
                    strength: 1.0,
                });
            } else if accepts(ConditioningKind::Reference) {
                req.conditioning.push(Conditioning::Reference {
                    image: last,
                    strength: Some(1.0),
                });
            }
        }
        "reference_to_video" | "r2v" => {
            let image = synthetic_image(w, h);
            if accepts(ConditioningKind::MultiReference) {
                req.conditioning.push(Conditioning::MultiReference {
                    images: vec![image],
                });
            } else if accepts(ConditioningKind::Reference) {
                req.conditioning.push(Conditioning::Reference {
                    image,
                    strength: Some(1.0),
                });
            }
        }
        "animation" => {
            attach_animation_carrier(req, w, h, target.geometry.frames.max(1));
        }
        "replace_person"
            if matches!(target.provider.as_str(), "wan_vace" | "wan2_2_vace_fun_14b") =>
        {
            attach_wan_replacement_carrier(req, w, h, target.geometry.frames.max(1));
        }
        "video_to_video" | "extend_clip" | "video_bridge" | "animate_character"
        | "replace_person" => {
            if matches!(target.mode.as_str(), "animate_character" | "replace_person")
                && accepts(ConditioningKind::ControlClip)
            {
                attach_animation_carrier(req, w, h, target.geometry.frames.max(1));
            } else {
                let frames = vec![synthetic_image(w, h), synthetic_image(w, h)];
                if accepts(ConditioningKind::VideoClip) {
                    req.conditioning.push(Conditioning::VideoClip {
                        frames,
                        frame_idx: 0,
                        strength: 1.0,
                    });
                } else if accepts(ConditioningKind::ReferenceVideo) {
                    req.conditioning.push(Conditioning::ReferenceVideo {
                        frames,
                        fps: target
                            .geometry
                            .fps
                            .or_else(|| parse_fixture_fps(&target.fixture))
                            .unwrap_or(DEFAULT_VIDEO_FPS) as f32,
                        audio: None,
                    });
                } else if accepts(ConditioningKind::Reference) {
                    req.conditioning.push(Conditioning::Reference {
                        image: frames[0].clone(),
                        strength: Some(1.0),
                    });
                }
            }
        }
        "image_to_vector" if accepts(ConditioningKind::Reference) => {
            req.conditioning.push(Conditioning::Reference {
                image: synthetic_image(w, h),
                strength: default_strength,
            });
        }
        _ => {}
    }

    // If the target explicitly declares a control overlay and we haven't already attached one.
    if target.overlay == "control"
        && accepts(ConditioningKind::Control)
        && !req
            .conditioning
            .iter()
            .any(|c| matches!(c, Conditioning::Control { .. }))
    {
        req.conditioning.push(Conditioning::Control {
            image: synthetic_image(w, h),
            kind: first_control_kind(route, descriptor),
            scale: default_strength,
        });
    }
    Ok(())
}

fn build_transform_request(
    target: &PlannedTarget,
    descriptor: &TransformDescriptor,
) -> Result<TransformRequest, String> {
    if target.geometry.width == 0 || target.geometry.height == 0 {
        return Err(format!(
            "transform route {:?} requires positive width/height",
            descriptor.id
        ));
    }
    if target.geometry.frames != 1 || target.geometry.batch != 1 {
        return Err(format!(
            "transform route {:?} requires single-still geometry (batch=1, frames=1), got batch={} frames={}",
            descriptor.id, target.geometry.batch, target.geometry.frames
        ));
    }
    let (seed, steps) = parse_fixture_seed_and_steps(&target.fixture);
    let caps = &descriptor.capabilities;
    let (image, target_size) = if caps.scale {
        let mut scale = if caps.default_scale.is_finite() && caps.default_scale > 0.0 {
            caps.default_scale
        } else {
            1.0
        };
        if caps.max_scale.is_finite() && caps.max_scale > 0.0 {
            scale = scale.min(caps.max_scale);
        }
        let in_w = ((target.geometry.width as f32 / scale).round() as u32).max(16);
        let in_h = ((target.geometry.height as f32 / scale).round() as u32).max(16);
        (synthetic_image(in_w, in_h), TargetSize::Scale(scale))
    } else if caps.resolution {
        (
            synthetic_image(target.geometry.width, target.geometry.height),
            TargetSize::Resolution {
                width: target.geometry.width,
                height: target.geometry.height,
            },
        )
    } else if caps.min_edge {
        (
            synthetic_image(target.geometry.width, target.geometry.height),
            TargetSize::MinEdge(target.geometry.width.min(target.geometry.height)),
        )
    } else {
        (
            synthetic_image(target.geometry.width, target.geometry.height),
            TargetSize::ModelDefault,
        )
    };
    Ok(TransformRequest {
        image,
        target: target_size,
        seed: caps.is_diffusion.then_some(seed),
        steps: caps.is_diffusion.then_some(steps).flatten(),
        input_sizing: InputSizing::Original,
        ..Default::default()
    })
}

fn build_audio_transform_request(
    target: &PlannedTarget,
    descriptor: &AudioTransformDescriptor,
) -> Result<AudioTransformRequest, String> {
    let (seed, steps) = parse_fixture_seed_and_steps(&target.fixture);
    let source = synthetic_audio_track(DEFAULT_SYNTHETIC_AUDIO_SAMPLE_RATE);
    let target_reference = match descriptor.capabilities.kind {
        AudioTransformKind::VoiceConversion => {
            Some(synthetic_audio_track(DEFAULT_SYNTHETIC_AUDIO_SAMPLE_RATE))
        }
        AudioTransformKind::StemSeparation | AudioTransformKind::SuperResolution => None,
    };
    Ok(AudioTransformRequest {
        audio: source,
        target_reference,
        target: AudioTarget::Preserve,
        seed: descriptor.capabilities.is_diffusion.then_some(seed),
        strength: None,
        steps: descriptor
            .capabilities
            .is_diffusion
            .then_some(steps)
            .flatten(),
        cancel: Default::default(),
    })
}

fn count_request_references(req: &GenerationRequest) -> u32 {
    let mut total = u32::from(req.source_image.is_some());
    for cond in &req.conditioning {
        total = total.saturating_add(match cond {
            Conditioning::Reference { .. }
            | Conditioning::ReferenceRgba { .. }
            | Conditioning::ReferenceAudio { .. }
            | Conditioning::ReferenceVideo { .. }
            | Conditioning::Control { .. }
            | Conditioning::Depth { .. }
            | Conditioning::Mask { .. }
            | Conditioning::Keyframe { .. }
            | Conditioning::VideoClip { .. }
            | Conditioning::ControlClip { .. }
            | Conditioning::VideoSync { .. }
            | Conditioning::VoiceEmbedding { .. }
            | Conditioning::AudioEdit { .. }
            | Conditioning::AudioEditRegions { .. } => 1,
            Conditioning::MultiReference { images } => u32::try_from(images.len()).unwrap_or(1),
            Conditioning::ReduxRefs { refs } => u32::try_from(refs.len()).unwrap_or(1),
            _ => 0,
        });
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generic_runner::batch_load_spec_for_plans;
    use gen_core::{
        Capabilities, Generator, MemoryBackendRealization, MemoryCalibrationIdentity,
        MemoryProviderContract, MemorySafetyDecision, MemoryStrategySupport,
        ProviderRegistryBuilder, ResidentRequestMemory, RouteAttentionMemorySpec, RouteBindings,
        RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec,
        RouteCodecMemorySpec, RouteControlOverlayRule, RouteDefaults, RouteFormulaEnvelopeMode,
        RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
        RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemorySurfaceUniverse,
        RouteOverlayDirRule, RouteStructure, RouteSynchronizedPhaseRelease, SeedAndBatchSemantics,
        TransformCapabilities,
    };

    fn dummy_load(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
        Err(gen_core::Error::Unsupported(
            "weights-free unit test".into(),
        ))
    }

    fn base_memory_contract_spec(
        resident_only: bool,
        staged_residency: RouteStagedResidencyMode,
    ) -> RouteMemoryContractSpec {
        RouteMemoryContractSpec {
            resident_only,
            surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
            backend: RouteMemoryBackendSpec::MLX_STANDARD,
            staged_residency,
            synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenStagedImplemented,
            codec: RouteCodecMemorySpec::Missing,
            pid_decode: None,
            attention: RouteAttentionMemorySpec::Missing,
            block_stack: RouteBlockStackMemorySpec::Unsupported,
            additional_prerequisites: &[],
            default_engagement_exclusions: &[],
            resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
            formula: RouteMemoryFormulaSpec {
                mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
                base_variables: &[],
                include_attention_chunk_when_implemented: false,
                include_transformer_window_when_implemented: false,
                include_overlay_when_resident_overlay_present: false,
                static_resident_components: &[],
                include_decode_tile_when_implemented: false,
                formula_phases_override: None,
            },
            calibration: RouteCalibrationSpec {
                weights_free: RouteCalibrationSource::None,
                production_default: RouteCalibrationSource::None,
                route_aliases: &[],
            },
            architecture: RouteMemoryArchitectureSpec::SnapshotGated,
            phase_facts: None,
            load_rules: RouteMemoryLoadRules {
                require_dir_in_weights_free: false,
                require_dir_in_production: false,
                required_precision: None,
                validate_supported_quants_from_weight_plan: false,
                allow_adapters: true,
                allow_control: RouteControlOverlayRule::AllowOptional,
                allow_extra_controls: true,
                allow_ip_adapter: RouteOverlayDirRule::AllowAny,
                allow_pid_when_clean_base: true,
                allow_identity: true,
                allow_external_text_encoder: true,
                allow_named_components: true,
            },
            pinned_load_shape: None,
            lifecycle_phases_override: Some(&[
                gen_core::MemoryPhase::Conditioning,
                gen_core::MemoryPhase::Denoise,
                gen_core::MemoryPhase::Decode,
            ]),
        }
    }

    fn test_plan_request(
        model_id: &str,
        provider: &str,
        tier: &str,
        rung: &str,
        parameters: Value,
    ) -> Value {
        json!({
            "action": "run",
            "hardware": { "probe": "unit", "memoryBytes": 64_u64 * 1024 * 1024 * 1024 },
            "planned": {
                "backend": "mlx",
                "loadShape": "eager_materialization",
                "fixture": format!("{provider}-{tier}-seed16402-step2"),
                "calibrationFingerprint": "unit-fp-v1",
                "target": {
                    "modelId": model_id,
                    "provider": provider,
                    "tier": tier,
                    "mode": "text_to_image",
                    "overlay": "none",
                    "geometry": { "width": 512, "height": 512, "batch": 1, "frames": 1 }
                },
                "strategy": {
                    "rung": rung,
                    "engagedRungs": [rung],
                    "parameters": parameters
                }
            }
        })
    }

    #[test]
    fn artifact_preflight_exercises_registered_admission_without_loading_weights() {
        use crate::generic_runner::{
            validate_registered_artifact_plan, BackendAdapterHooks, CaptureTelemetrySession,
        };

        fn record() -> RouteRecord {
            let mut memory_contract =
                base_memory_contract_spec(true, RouteStagedResidencyMode::Unsupported);
            // A static production fingerprint alone does not attest an artifact.
            // The registered callback must still validate its actual sources.
            memory_contract.calibration.weights_free =
                RouteCalibrationSource::Fixed("fixture-registry-behavior-v1");
            memory_contract.calibration.production_default =
                RouteCalibrationSource::Fixed("unit-fp-v1");
            RouteRecord {
                route_id: "preflight_resident_fixture",
                family: "preflight_fixture",
                backend: "mlx",
                modality: Modality::Image,
                mac_only: false,
                structure: RouteStructure {
                    memory_contract: Some(memory_contract),
                    ..Default::default()
                },
                limits: gen_core::ProductLimits {
                    min_size: 64,
                    max_size: 1024,
                    ..Default::default()
                },
                seed_and_batch: SeedAndBatchSemantics::default(),
                defaults: RouteDefaults::default(),
                bindings: RouteBindings::generator(descriptor, dummy_load),
            }
        }
        fn descriptor() -> ModelDescriptor {
            record().compute_descriptor()
        }
        fn contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
            if let WeightsSource::Dir(root) = &spec.weights {
                if root.join(".gitattributes").exists() {
                    return Err(gen_core::Error::Unsupported(
                        "injected hidden artifact rejected by production seal".into(),
                    ));
                }
            }
            let mut contract = record().memory_contract_for_route(spec)?;
            contract.calibration = Some(gen_core::MemoryCalibrationIdentity::new(
                "unit-fp-v1",
                spec.load_shape,
            ));
            Ok(contract)
        }
        fn safety_check(
            spec: &LoadSpec,
            contract: &MemoryProviderContract,
            context: &MemoryRunContext,
        ) -> MemorySafetyDecision {
            if spec.resolved_route.as_deref() != Some("preflight_resident_fixture")
                || context.evidence_revision != "native-fixture-revision"
                || contract
                    .calibration
                    .as_ref()
                    .map(|id| id.fingerprint.as_str())
                    != Some("unit-fp-v1")
            {
                return MemorySafetyDecision::Reject {
                    reason: "wrong native request receipt".into(),
                };
            }
            MemorySafetyDecision::Accept
        }
        fn prepare_execution(
            _: &LoadSpec,
            contract: &MemoryProviderContract,
            context: &MemoryRunContext,
        ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
            let execution = gen_core::PreparedMemoryExecution::from_contract(contract, context)?
                .with_admitted_request_validator(|request| {
                    if request.video_mode.is_some() {
                        return Err(gen_core::Error::Unsupported(
                            "injected invalid provider mode".into(),
                        ));
                    }
                    Ok(())
                });
            Ok(Some(gen_core::MemoryRunHandle::noop(execution)))
        }
        struct Hooks(bool, bool);
        impl BackendAdapterHooks for Hooks {
            fn backend_name(&self) -> &'static str {
                "mlx"
            }
            fn adapter_name(&self) -> &'static str {
                "fixture"
            }
            fn probe_hardware(&self) -> Result<Value, String> {
                panic!("unexpected probe")
            }
            fn check_exceeded_bound(&self, _: &Value) -> Result<Option<String>, String> {
                Ok(None)
            }
            fn open_telemetry_session(
                &self,
                _: &Value,
            ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
                panic!("artifact admission must not start a capture")
            }
            fn project_loaded_memory_context(
                &self,
                _: &str,
                _: &LoadSpec,
                _: Option<&MemoryProviderContract>,
                _: Option<&gen_core::MemoryStructuralResidentEvidence>,
                request: &mut GenerationRequest,
                context: &mut MemoryRunContext,
            ) -> Result<(), String> {
                if self.0 {
                    context.evidence_revision = "native-fixture-revision".into();
                }
                if self.1 {
                    request.video_mode = Some(VideoMode::from_name("invalid"));
                }
                Ok(())
            }
        }
        let media = ProviderRegistryBuilder::new()
            .register_route(record())
            .register_memory_strategy(gen_core::MemoryRegistration {
                provider_id: "preflight_resident_fixture",
                contract,
                safety_check,
            })
            .register_memory_execution(gen_core::MemoryExecutionRegistration {
                provider_id: "preflight_resident_fixture",
                valid_fixtures: |_, _, _| Ok(Vec::new()),
                prepare_execution,
            })
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };
        let weights = tempfile::tempdir().unwrap();
        let mut request = test_plan_request(
            "preflight_resident_fixture",
            "preflight_resident_fixture",
            "bf16",
            "resident",
            json!({}),
        );
        request["weightsRoot"] = json!(weights.path());
        assert_eq!(
            validate_registered_artifact_plan(&Hooks(true, false), &catalog, &request).unwrap(),
            json!({ "valid": true, "artifactContract": "validated" })
        );
        let hidden = weights.path().join(".gitattributes");
        std::fs::write(&hidden, "repository metadata").unwrap();
        assert!(
            validate_registered_artifact_plan(&Hooks(true, false), &catalog, &request)
                .unwrap_err()
                .contains("injected hidden artifact rejected by production seal")
        );
        std::fs::remove_file(hidden).unwrap();
        assert!(
            validate_registered_artifact_plan(&Hooks(false, false), &catalog, &request)
                .unwrap_err()
                .contains("wrong native request receipt")
        );
        assert!(
            validate_registered_artifact_plan(&Hooks(true, true), &catalog, &request)
                .unwrap_err()
                .contains("injected invalid provider mode")
        );
        request["planned"]["calibrationFingerprint"] = json!("stale-fp-v1");
        assert!(
            validate_registered_artifact_plan(&Hooks(true, false), &catalog, &request)
                .unwrap_err()
                .contains("plan/provider calibration mismatch")
        );

        // Artifact-defined declarations defer fingerprint equality during static validation, but
        // an installed artifact without the real production identity must never be admitted.
        let mut missing_identity = record();
        let declaration = &mut missing_identity
            .structure
            .memory_contract
            .as_mut()
            .unwrap()
            .calibration;
        declaration.production_default = RouteCalibrationSource::None;
        let media = ProviderRegistryBuilder::new()
            .register_route(missing_identity)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            media: &media,
            ..catalog
        };
        request["planned"]["calibrationFingerprint"] = json!("unit-fp-v1");
        assert_eq!(
            crate::generic_runner::validate_registered_plan_with_env(
                &catalog,
                &request,
                &|_| None,
                None,
            )
            .unwrap(),
            json!({ "valid": true })
        );
        assert!(
            validate_registered_artifact_plan(&Hooks(true, false), &catalog, &request)
                .unwrap_err()
                .contains("did not publish its production calibration identity")
        );
    }

    #[test]
    fn wan_replacement_fixture_binds_exact_ordered_control_clip_and_reference() {
        let mut request = GenerationRequest::default();
        attach_wan_replacement_carrier(&mut request, 832, 480, 45);
        let mode = request.video_mode.as_deref().unwrap();
        assert_eq!(mode.strip_prefix("replace_person@").unwrap().len(), 64);
        assert!(
            matches!(request.conditioning.as_slice(), [Conditioning::ControlClip { frames, mask, .. }, Conditioning::Reference { strength: None, .. }] if frames.len() == 45 && mask.len() == 45)
        );
        let clip = request.control_clip().unwrap();
        assert!(clip
            .frames
            .iter()
            .chain(clip.mask)
            .all(|plane| plane.width == 832 && plane.height == 480));
    }

    #[test]
    fn build_load_spec_always_sets_resolved_route_and_respects_quant_and_dir_validation() {
        fn prepacked_dir_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "prepacked_dir_route",
                family: "prepacked_fam",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    supported_quants: &[Quant::Q4, Quant::Q8],
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        fn dense_only_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "dense_only_route",
                family: "dense_fam",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    supported_quants: &[],
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        fn reject_dir_quant(_id: &str, spec: &LoadSpec) -> gen_core::Result<()> {
            if matches!(spec.weights, WeightsSource::Dir(_)) && spec.quantize.is_some() {
                return Err(gen_core::Error::Unsupported(
                    "directory turnkey carries pre-packed weights; quantize must be None".into(),
                ));
            }
            Ok(())
        }

        let mut prepacked_structure = RouteStructure {
            memory_contract: Some(base_memory_contract_spec(
                false,
                RouteStagedResidencyMode::Unconditional,
            )),
            ..Default::default()
        };
        prepacked_structure.weight_plan.supported_quants = &[Quant::Q4, Quant::Q8];
        let mut prepacked_route = RouteRecord {
            route_id: "prepacked_dir_route",
            family: "prepacked_fam",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: prepacked_structure,
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::generator(prepacked_dir_desc, dummy_load),
        };
        prepacked_route.bindings.memory.load_validation = Some(reject_dir_quant);

        let dense_route = RouteRecord {
            route_id: "dense_only_route",
            family: "dense_fam",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::generator(dense_only_desc, dummy_load),
        };

        let media = ProviderRegistryBuilder::new()
            .register_route(prepacked_route)
            .register_route(dense_route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };

        // 1. Even when model_id == route_id, resolved_route MUST be Some(model_id).
        //    And when Dir mode rejects LoadSpec.quantize, spec.quantize falls back to None while
        //    MemorySelection.tier.quant keeps Some(Quant::Q4).
        let dir_req = test_plan_request(
            "prepacked_dir_route",
            "prepacked_dir_route",
            "q4",
            "resident",
            json!({}),
        );
        let dir_plan = resolve_planned_route_with_env(&catalog, &dir_req, &|_| None).unwrap();
        assert_eq!(
            dir_plan.load_spec.resolved_route.as_deref(),
            Some("prepacked_dir_route"),
            "resolved_route must always be set even when model_id == route_id"
        );
        assert_eq!(
            dir_plan.load_spec.quantize, None,
            "directory-mode load_validation rejection must fall back to LoadSpec.quantize = None"
        );
        assert_eq!(
            dir_plan.selection.tier.quant,
            Some(Quant::Q4),
            "MemorySelection.tier.quant must retain Some(Quant::Q4)"
        );

        // 2. Same route loaded from WeightsSource::File keeps LoadSpec.quantize = Some(Quant::Q4).
        let mut file_req = dir_req.clone();
        file_req["weightsFile"] = json!("/tmp/mock.safetensors");
        let file_plan = resolve_planned_route_with_env(&catalog, &file_req, &|_| None).unwrap();
        assert_eq!(file_plan.load_spec.quantize, Some(Quant::Q4));

        // 3. Route without Quant::Q4 in capabilities.supported_quants leaves LoadSpec.quantize = None.
        let dense_req = test_plan_request(
            "dense_only_route",
            "dense_only_route",
            "q4",
            "resident",
            json!({}),
        );
        let dense_plan = resolve_planned_route_with_env(&catalog, &dense_req, &|_| None).unwrap();
        assert_eq!(
            dense_plan.load_spec.resolved_route.as_deref(),
            Some("dense_only_route")
        );
        assert_eq!(dense_plan.load_spec.quantize, None);
        assert_eq!(dense_plan.selection.tier.quant, Some(Quant::Q4));
    }

    #[test]
    fn offload_policy_respects_stage_residency_override_route_contract_and_batch_mode() {
        fn resident_only_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "resident_only_route",
                family: "res_fam",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        fn staged_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "staged_capable_route",
                family: "staged_fam",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }

        let resident_only_route = RouteRecord {
            route_id: "resident_only_route",
            family: "res_fam",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure {
                memory_contract: Some(base_memory_contract_spec(
                    true,
                    RouteStagedResidencyMode::Unsupported,
                )),
                ..Default::default()
            },
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::generator(resident_only_desc, dummy_load),
        };
        let staged_route = RouteRecord {
            route_id: "staged_capable_route",
            family: "staged_fam",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure {
                memory_contract: Some(base_memory_contract_spec(
                    false,
                    RouteStagedResidencyMode::Unconditional,
                )),
                ..Default::default()
            },
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::generator(staged_desc, dummy_load),
        };

        // Direct unit checks of offload_policy_for_strategy.
        assert_eq!(
            offload_policy_for_strategy(
                MemoryStrategy::BoundedDecode,
                Some(false),
                None,
                Some(&staged_route)
            ),
            OffloadPolicy::Resident,
            "explicit stageResidency: false must keep Resident"
        );
        assert_eq!(
            offload_policy_for_strategy(
                MemoryStrategy::Resident,
                Some(true),
                None,
                Some(&staged_route)
            ),
            OffloadPolicy::Sequential,
            "explicit stageResidency: true must select Sequential on staged-capable route"
        );
        assert_eq!(
            offload_policy_for_strategy(
                MemoryStrategy::StagedResidency,
                None,
                None,
                Some(&resident_only_route)
            ),
            OffloadPolicy::Resident,
            "resident_only routes must never be forced to Sequential"
        );
        assert_eq!(
            offload_policy_for_strategy(
                MemoryStrategy::BoundedDecode,
                Some(true),
                Some(OffloadPolicy::Resident),
                Some(&staged_route)
            ),
            OffloadPolicy::Resident,
            "explicit offloadPolicy override takes precedence"
        );

        let media = ProviderRegistryBuilder::new()
            .register_route(resident_only_route)
            .register_route(staged_route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };

        // Explicit offloadPolicy in request overrides strategy default.
        let mut override_req = test_plan_request(
            "staged_capable_route",
            "staged_capable_route",
            "bf16",
            "staged_residency",
            json!({}),
        );
        override_req["offloadPolicy"] = json!("resident");
        let override_plan =
            resolve_planned_route_with_env(&catalog, &override_req, &|_| None).unwrap();
        assert_eq!(
            override_plan.load_spec.offload_policy,
            OffloadPolicy::Resident
        );

        // Batch load spec selects Sequential for staged-capable route even though rung 0 is Resident.
        let rungs = ["resident", "staged_residency", "bounded_decode"];
        let staged_plans: Vec<_> = rungs
            .iter()
            .map(|rung| {
                let req = test_plan_request(
                    "staged_capable_route",
                    "staged_capable_route",
                    "bf16",
                    rung,
                    json!({}),
                );
                resolve_planned_route_with_env(&catalog, &req, &|_| None).unwrap()
            })
            .collect();
        assert_eq!(
            staged_plans[0].load_spec.offload_policy,
            OffloadPolicy::Resident
        );
        assert_eq!(
            batch_load_spec_for_plans(&staged_plans).offload_policy,
            OffloadPolicy::Sequential
        );

        // Batch load spec stays Resident for resident_only route.
        let resident_plans: Vec<_> = rungs
            .iter()
            .map(|rung| {
                let req = test_plan_request(
                    "resident_only_route",
                    "resident_only_route",
                    "bf16",
                    rung,
                    json!({}),
                );
                resolve_planned_route_with_env(&catalog, &req, &|_| None).unwrap()
            })
            .collect();
        assert_eq!(
            batch_load_spec_for_plans(&resident_plans).offload_policy,
            OffloadPolicy::Resident
        );
    }

    #[test]
    fn memory_run_context_uses_estimated_authority_when_optimized_and_uncalibrated() {
        fn uncal_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "uncalibrated_route",
                family: "uncal_fam",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        let route = RouteRecord {
            route_id: "uncalibrated_route",
            family: "uncal_fam",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::generator(uncal_desc, dummy_load),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };

        let mut uncal_contract = MemoryProviderContract::compatibility_default(
            "uncalibrated_route",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        for cap in &mut uncal_contract.strategies {
            cap.support = MemoryStrategySupport::Implemented;
        }
        assert!(uncal_contract.calibration.is_none());

        // 1. Optimized + uncalibrated => Estimated authority, which passes gen-core safety check!
        let opt_req = test_plan_request(
            "uncalibrated_route",
            "uncalibrated_route",
            "bf16",
            "staged_residency",
            json!({}),
        );
        let opt_plan = resolve_planned_route_with_env(&catalog, &opt_req, &|_| None).unwrap();
        let ctx_uncal = opt_plan.build_memory_run_context(
            32 * 1024 * 1024 * 1024,
            MemoryCacheState::Cold,
            Some(&uncal_contract),
        );
        assert_eq!(
            ctx_uncal.optimization_authority,
            MemoryOptimizationAuthority::Estimated
        );
        assert_eq!(
            gen_core::default_memory_strategy_safety_check(&uncal_contract, &ctx_uncal),
            MemorySafetyDecision::Accept
        );

        // 2. Optimized + calibrated => Calibrated authority.
        let mut cal_contract = uncal_contract.clone();
        cal_contract.calibration = Some(MemoryCalibrationIdentity::new(
            "unit-fp-v1",
            LoadShape::EagerMaterialization,
        ));
        let ctx_cal = opt_plan.build_memory_run_context(
            32 * 1024 * 1024 * 1024,
            MemoryCacheState::Cold,
            Some(&cal_contract),
        );
        assert_eq!(
            ctx_cal.optimization_authority,
            MemoryOptimizationAuthority::Calibrated
        );

        // 3. Resident + uncalibrated => Resident authority.
        let res_req = test_plan_request(
            "uncalibrated_route",
            "uncalibrated_route",
            "bf16",
            "resident",
            json!({}),
        );
        let res_plan = resolve_planned_route_with_env(&catalog, &res_req, &|_| None).unwrap();
        let ctx_res = res_plan.build_memory_run_context(
            32 * 1024 * 1024 * 1024,
            MemoryCacheState::Cold,
            Some(&uncal_contract),
        );
        assert_eq!(
            ctx_res.optimization_authority,
            MemoryOptimizationAuthority::Resident
        );
    }

    #[test]
    fn transform_request_derives_scale_from_capabilities_and_preserves_when_non_scaling() {
        fn make_tx_target(width: u32, height: u32) -> PlannedTarget {
            PlannedTarget {
                model_id: "tx".to_owned(),
                provider: "tx".to_owned(),
                tier: "bf16".to_owned(),
                mode: "upscale".to_owned(),
                overlay: "none".to_owned(),
                anchor_regime: None,
                transformer_variant: None,
                decoder: None,
                geometry: PlannedGeometry {
                    width,
                    height,
                    batch: 1,
                    frames: 1,
                    fps: None,
                    duration_secs: None,
                },
                strategy_rung: MemoryStrategy::Resident,
                strategy_parameters: Map::new(),
                offload_policy_override: None,
                load_shape: LoadShape::EagerMaterialization,
                fixture: "tx-bf16-seed42-step4".to_owned(),
                calibration_fingerprint: "fp".to_owned(),
                backend: Some("mlx".to_owned()),
            }
        }

        // 1. Scaling transform uses default_scale clamped by max_scale.
        let desc_2x = TransformDescriptor {
            id: "esrgan_x2",
            family: "esrgan",
            backend: "mlx",
            capabilities: TransformCapabilities {
                scale: true,
                default_scale: 2.0,
                max_scale: 2.0,
                is_diffusion: false,
                ..Default::default()
            },
        };
        let req_2x = build_transform_request(&make_tx_target(512, 512), &desc_2x).unwrap();
        assert_eq!(req_2x.target, TargetSize::Scale(2.0));
        assert_eq!((req_2x.image.width, req_2x.image.height), (256, 256));
        assert_eq!(req_2x.seed, None);

        // 2. default_scale exceeding max_scale is clamped to max_scale.
        let desc_clamped = TransformDescriptor {
            id: "clamped_x4",
            family: "esrgan",
            backend: "mlx",
            capabilities: TransformCapabilities {
                scale: true,
                default_scale: 8.0,
                max_scale: 4.0,
                is_diffusion: true,
                ..Default::default()
            },
        };
        let req_clamped =
            build_transform_request(&make_tx_target(512, 512), &desc_clamped).unwrap();
        assert_eq!(req_clamped.target, TargetSize::Scale(4.0));
        assert_eq!(
            (req_clamped.image.width, req_clamped.image.height),
            (128, 128)
        );
        assert_eq!(req_clamped.seed, Some(42));
        assert_eq!(req_clamped.steps, Some(4));

        // 3. Non-scaling transform preserves (width, height).
        let desc_preserve = TransformDescriptor {
            id: "face_restore",
            family: "restore",
            backend: "mlx",
            capabilities: TransformCapabilities {
                scale: false,
                resolution: true,
                ..Default::default()
            },
        };
        let req_preserve =
            build_transform_request(&make_tx_target(512, 384), &desc_preserve).unwrap();
        assert_eq!(
            req_preserve.target,
            TargetSize::Resolution {
                width: 512,
                height: 384
            }
        );
        assert_eq!(
            (req_preserve.image.width, req_preserve.image.height),
            (512, 384)
        );

        // 4. Non-scaling transform without resolution/min_edge uses ModelDefault at (width, height).
        let desc_default = TransformDescriptor {
            id: "color_fix",
            family: "restore",
            backend: "mlx",
            capabilities: TransformCapabilities {
                scale: false,
                resolution: false,
                min_edge: false,
                ..Default::default()
            },
        };
        let req_default =
            build_transform_request(&make_tx_target(512, 384), &desc_default).unwrap();
        assert_eq!(req_default.target, TargetSize::ModelDefault);
        assert_eq!(
            (req_default.image.width, req_default.image.height),
            (512, 384)
        );
    }

    #[test]
    fn resolve_artifact_source_reads_generic_stem_and_component_env_vars() {
        fn multi_comp_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "my_custom_route",
                family: "custom_fam",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &["text_encoder", "vae"],
                control_kinds: None,
            }
        }
        let mut custom_structure = RouteStructure::default();
        custom_structure.weight_plan.required_components = &["text_encoder", "vae"];
        let route = RouteRecord {
            route_id: "my_custom_route",
            family: "custom_fam",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: custom_structure,
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::generator(multi_comp_desc, dummy_load),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };

        let req = test_plan_request(
            "my_custom_model",
            "my_custom_route",
            "bf16",
            "resident",
            json!({}),
        );
        let identity_dir = tempfile::tempdir().unwrap();
        let encoder = identity_dir.path().join("encoder.safetensors");
        let eva = identity_dir.path().join("eva.safetensors");
        let ip_adapter = identity_dir.path().join("ip-adapter.safetensors");
        for file in [&encoder, &eva, &ip_adapter] {
            std::fs::write(file, b"fixture").unwrap();
        }
        let env_map: BTreeMap<&str, &str> = BTreeMap::from([
            ("SCENEWORKS_CUSTOM_FAM_ROOT", "/weights/family-fallback"),
            (
                "SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER",
                "/weights/adapter-te",
            ),
            (
                "SCENEWORKS_MY_CUSTOM_ROUTE_COMPONENT_TEXT_ENCODER",
                "/weights/route-te-shadowed",
            ),
            (
                "SCENEWORKS_MY_CUSTOM_ROUTE_COMPONENT_VAE",
                "/weights/route-vae",
            ),
            (
                "SCENEWORKS_MY_CUSTOM_MODEL_COMPONENT_AUX_NET",
                "/weights/model-aux",
            ),
            (
                "SCENEWORKS_ADAPTER_IDENTITY_ENCODER",
                encoder.to_str().unwrap(),
            ),
            ("SCENEWORKS_ADAPTER_IDENTITY_EVA", eva.to_str().unwrap()),
            (
                "SCENEWORKS_ADAPTER_IDENTITY_FACE_DIR",
                identity_dir.path().to_str().unwrap(),
            ),
            (
                "SCENEWORKS_ADAPTER_IP_ADAPTER_PATH",
                ip_adapter.to_str().unwrap(),
            ),
            ("SCENEWORKS_ADAPTER_CONTROL_PATH", "/weights/controlnet"),
        ]);
        let keys: Vec<String> = env_map.keys().map(|k| (*k).to_owned()).collect();
        let plan = resolve_planned_route_with_env_keys(
            &catalog,
            &req,
            &|name| env_map.get(name).map(|v| (*v).to_owned()),
            Some(&keys),
        )
        .unwrap();

        assert_eq!(
            plan.load_spec.weights,
            WeightsSource::Dir(PathBuf::from("/weights/family-fallback"))
        );
        assert_eq!(
            plan.load_spec.components.get("text_encoder"),
            Some(&WeightsSource::Dir(PathBuf::from("/weights/adapter-te"))),
            "SCENEWORKS_ADAPTER_COMPONENT_<NAME> takes precedence over stem env"
        );
        assert_eq!(
            plan.load_spec.components.get("vae"),
            Some(&WeightsSource::Dir(PathBuf::from("/weights/route-vae")))
        );
        assert_eq!(
            plan.load_spec.components.get("aux_net"),
            Some(&WeightsSource::Dir(PathBuf::from("/weights/model-aux")))
        );
        let identity = plan.load_spec.identity.as_ref().unwrap();
        assert_eq!(identity.encoder, Some(WeightsSource::File(encoder.clone())));
        assert_eq!(identity.eva, Some(WeightsSource::File(eva.clone())));
        assert_eq!(
            identity.face_dir,
            Some(WeightsSource::Dir(identity_dir.path().to_owned()))
        );
        assert_eq!(
            plan.load_spec.ip_adapter,
            Some(WeightsSource::File(ip_adapter.clone()))
        );
        assert_eq!(
            plan.load_spec.control,
            Some(WeightsSource::Dir(PathBuf::from("/weights/controlnet")))
        );

        // Request components override env vars.
        let mut req_override = req.clone();
        req_override["components"] = json!({ "vae": "/weights/request-vae" });
        let plan_override = resolve_planned_route_with_env_keys(
            &catalog,
            &req_override,
            &|name| env_map.get(name).map(|v| (*v).to_owned()),
            Some(&keys),
        )
        .unwrap();
        assert_eq!(
            plan_override.load_spec.components.get("vae"),
            Some(&WeightsSource::Dir(PathBuf::from("/weights/request-vae")))
        );
    }

    #[test]
    fn legacy_compact_digit_and_canonical_adapter_envs_resolve_weights_generically() {
        fn ltx_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "ltx_2_5",
                family: "ltx",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        fn wan_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "wan2_2_ti2v_5b",
                family: "wan",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        fn z_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "z_image_turbo",
                family: "z_image",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        let make = |route_id: &'static str, family: &'static str, desc: fn() -> ModelDescriptor| {
            RouteRecord {
                route_id,
                family,
                backend: "mlx",
                modality: Modality::Image,
                mac_only: false,
                structure: RouteStructure::default(),
                limits: gen_core::ProductLimits {
                    min_size: 64,
                    max_size: 1024,
                    ..Default::default()
                },
                seed_and_batch: SeedAndBatchSemantics::default(),
                defaults: RouteDefaults::default(),
                bindings: RouteBindings::generator(desc, dummy_load),
            }
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(make("ltx_2_5", "ltx", ltx_desc))
            .register_route(make("wan2_2_ti2v_5b", "wan", wan_desc))
            .register_route(make("z_image_turbo", "z_image", z_desc))
            .build()
            .unwrap();
        let mlx_catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };
        let candle_catalog = CatalogRef {
            backend: "candle",
            platform: "windows",
            media: &media,
            audio: None,
        };

        // 1. Compact-digit legacy stem: `ltx_2_5` -> `SCENEWORKS_LTX25_ROOT` (no hardcoded model IDs).
        let ltx_req = test_plan_request("ltx_2_5", "ltx_2_5", "q4", "resident", json!({}));
        let ltx_env = BTreeMap::from([
            ("SCENEWORKS_LTX25_ROOT", "/weights/ltx25/dev/q4"),
            ("SCENEWORKS_LTX25_REPOSITORY", "SceneWorks/ltx-2.5-mlx"),
            (
                "SCENEWORKS_LTX25_REVISION",
                "081658ce6886cacba20817ce0359bbefef706ff2",
            ),
        ]);
        let ltx_plan = resolve_planned_route_with_env(&mlx_catalog, &ltx_req, &|name| {
            ltx_env.get(name).map(|v| (*v).to_owned())
        })
        .unwrap();
        assert_eq!(
            ltx_plan.load_spec.weights,
            WeightsSource::Dir(PathBuf::from("/weights/ltx25/dev/q4"))
        );
        assert_eq!(ltx_plan.artifact.repository, "SceneWorks/ltx-2.5-mlx");

        let mut diffusion_req = ltx_req.clone();
        diffusion_req["planned"]["target"]["transformerVariant"] = json!("dev");
        diffusion_req["planned"]["target"]["decoder"] = json!("diffvae");
        let diffusion = resolve_planned_route_with_env(&mlx_catalog, &diffusion_req, &|name| {
            ltx_env.get(name).map(|v| (*v).to_owned())
        })
        .unwrap();
        assert_eq!(
            diffusion.load_spec.components.get("diffusion_video_vae"),
            Some(&WeightsSource::File(
                "/weights/ltx25/dev/q4/vae_diffusion_decoder.safetensors".into()
            ))
        );
        assert!(
            matches!(&diffusion.request, Some(SynthesizedRequest::Generation(request)) if request.steps == Some(30) && request.guidance.is_none())
        );
        diffusion_req["planned"]["target"]["transformerVariant"] = json!("distilled");
        assert!(
            resolve_planned_route_with_env(&mlx_catalog, &diffusion_req, &|name| ltx_env
                .get(name)
                .map(|v| (*v).to_owned()))
            .is_err()
        );

        // 2. Compact-digit + backend-qualified legacy stems for Wan 2.2 on MLX and Candle.
        let wan_mlx_req =
            test_plan_request("wan_2_2", "wan2_2_ti2v_5b", "q4", "resident", json!({}));
        let wan_mlx_env = BTreeMap::from([
            ("SCENEWORKS_WAN22_TI2V_5B_MLX_ROOT", "/weights/wan-mlx/q4"),
            (
                "SCENEWORKS_WAN22_TI2V_5B_MLX_REPOSITORY",
                "SceneWorks/wan2.2-ti2v-5b-mlx",
            ),
        ]);
        let wan_mlx_plan = resolve_planned_route_with_env(&mlx_catalog, &wan_mlx_req, &|name| {
            wan_mlx_env.get(name).map(|v| (*v).to_owned())
        })
        .unwrap();
        assert_eq!(
            wan_mlx_plan.load_spec.weights,
            WeightsSource::Dir(PathBuf::from("/weights/wan-mlx/q4"))
        );

        let mut wan_candle_req = wan_mlx_req.clone();
        wan_candle_req["planned"]["backend"] = json!("candle");
        let wan_candle_env = BTreeMap::from([
            (
                "SCENEWORKS_WAN22_TI2V_5B_CANDLE_ROOT",
                "/weights/wan-candle/q4",
            ),
            (
                "SCENEWORKS_WAN22_TI2V_5B_CANDLE_REPOSITORY",
                "SceneWorks/wan2.2-ti2v-5b-candle-ggml",
            ),
        ]);
        let wan_candle_plan =
            resolve_planned_route_with_env(&candle_catalog, &wan_candle_req, &|name| {
                wan_candle_env.get(name).map(|v| (*v).to_owned())
            })
            .unwrap();
        assert_eq!(
            wan_candle_plan.load_spec.weights,
            WeightsSource::Dir(PathBuf::from("/weights/wan-candle/q4"))
        );

        // 3. Canonical SCENEWORKS_ADAPTER_* takes priority over legacy env vars.
        let z_req = test_plan_request(
            "z_image_turbo",
            "z_image_turbo",
            "q4",
            "resident",
            json!({}),
        );
        let z_env = BTreeMap::from([
            ("SCENEWORKS_ADAPTER_WEIGHTS_ROOT", "/weights/canonical/q4"),
            (
                "SCENEWORKS_ADAPTER_REPOSITORY",
                "SceneWorks/z-image-turbo-mlx",
            ),
            (
                "SCENEWORKS_ADAPTER_REVISION",
                "1111111111111111111111111111111111111111",
            ),
            ("SCENEWORKS_Z_IMAGE_ROOT", "/weights/legacy-shadowed/q4"),
        ]);
        let z_plan = resolve_planned_route_with_env(&mlx_catalog, &z_req, &|name| {
            z_env.get(name).map(|v| (*v).to_owned())
        })
        .unwrap();
        assert_eq!(
            z_plan.load_spec.weights,
            WeightsSource::Dir(PathBuf::from("/weights/canonical/q4"))
        );
        assert_eq!(
            z_plan.artifact.resolved_revision,
            "1111111111111111111111111111111111111111"
        );
    }

    #[test]
    fn qwen_edit_lightning_campaign_env_populates_pinned_lora_in_load_spec() {
        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-qwen-lightning-lora-")
            .tempdir()
            .unwrap();
        let lora_file = temp_dir
            .path()
            .join("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors");
        std::fs::write(&lora_file, b"stub-lightning-lora").unwrap();

        fn qwen_edit_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "qwen_image_edit",
                family: "qwen_image_edit",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 1024,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        let route = RouteRecord {
            route_id: "qwen_image_edit",
            family: "qwen_image_edit",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::generator(qwen_edit_desc, dummy_load),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };

        let lightning_req = test_plan_request(
            "qwen_image_edit_2511_lightning",
            "qwen_image_edit",
            "q4",
            "resident",
            json!({}),
        );

        // 1. Canonical SCENEWORKS_ADAPTER_ADAPTERS_JSON emitted by classifyAnchor.
        let adapters_json = json!([{
            "path": lora_file.to_string_lossy(),
            "scale": 1.0,
            "kind": "lora",
            "role": "lora",
            "name": "QWEN_EDIT_LIGHTNING_LORA",
        }])
        .to_string();
        let canonical_env = BTreeMap::from([
            (
                "SCENEWORKS_ADAPTER_WEIGHTS_ROOT",
                "/weights/qwen-edit/q4".to_owned(),
            ),
            ("SCENEWORKS_ADAPTER_ADAPTERS_JSON", adapters_json),
        ]);
        let canonical_keys: Vec<String> = canonical_env.keys().map(|k| (*k).to_owned()).collect();
        let canonical_plan = resolve_planned_route_with_env_keys(
            &catalog,
            &lightning_req,
            &|name| canonical_env.get(name).cloned(),
            Some(&canonical_keys),
        )
        .unwrap();
        assert_eq!(canonical_plan.load_spec.adapters.len(), 1);
        assert_eq!(canonical_plan.load_spec.adapters[0].path, lora_file);
        assert_eq!(canonical_plan.load_spec.adapters[0].scale, 1.0);
        assert_eq!(canonical_plan.load_spec.adapters[0].kind, AdapterKind::Lora);

        // 2. Direct legacy SCENEWORKS_QWEN_EDIT_LIGHTNING_LORA_ROOT fallback resolves the pinned file.
        let legacy_env = BTreeMap::from([
            (
                "SCENEWORKS_QWEN_IMAGE_EDIT_ROOT",
                "/weights/qwen-edit/q4".to_owned(),
            ),
            (
                "SCENEWORKS_QWEN_EDIT_LIGHTNING_LORA_ROOT",
                temp_dir.path().to_string_lossy().into_owned(),
            ),
        ]);
        let legacy_keys: Vec<String> = legacy_env.keys().map(|k| (*k).to_owned()).collect();
        let legacy_plan = resolve_planned_route_with_env_keys(
            &catalog,
            &lightning_req,
            &|name| legacy_env.get(name).cloned(),
            Some(&legacy_keys),
        )
        .unwrap();
        assert_eq!(legacy_plan.load_spec.adapters.len(), 1);
        assert_eq!(legacy_plan.load_spec.adapters[0].path, lora_file);

        // 3. Plain qwen_image_edit_2511 does NOT pick up the Lightning LoRA env var.
        let plain_req = test_plan_request(
            "qwen_image_edit_2511",
            "qwen_image_edit",
            "q4",
            "resident",
            json!({}),
        );
        let plain_plan = resolve_planned_route_with_env_keys(
            &catalog,
            &plain_req,
            &|name| legacy_env.get(name).cloned(),
            Some(&legacy_keys),
        )
        .unwrap();
        assert!(
            plain_plan.load_spec.adapters.is_empty(),
            "plain edit route must not inherit Lightning LoRA"
        );
    }

    #[test]
    fn character_image_calibration_plan_row_attaches_reference_conditioning_and_context() {
        let plan_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/memory-calibration-plan.json");
        let plan_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&plan_path).unwrap()).unwrap();
        let row = &plan_json["anchors"]["pulid_flux_dev:q4:mlx"];
        assert_eq!(row["provider"], "pulid_flux");
        assert_eq!(row["mode"], "character_image");

        fn pulid_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "pulid_flux",
                family: "flux",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 256,
                    max_size: 2048,
                    max_count: 1,
                    conditioning: vec![ConditioningKind::Reference],
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        let mut structure = RouteStructure::default();
        structure.conditioning.kinds = vec![ConditioningKind::Reference];
        let route = RouteRecord {
            route_id: "pulid_flux",
            family: "flux",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure,
            limits: gen_core::ProductLimits {
                min_size: 256,
                max_size: 2048,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(2),
                dimensions: Some((1024, 1024)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(pulid_desc, dummy_load),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };

        let request = json!({
            "action": "run",
            "hardware": { "memoryBytes": 128_u64 * 1024 * 1024 * 1024 },
            "planned": {
                "backend": "mlx",
                "loadShape": row["loadShape"],
                "calibrationFingerprint": row["calibrationFingerprint"],
                "fixture": row["fixture"],
                "target": {
                    "modelId": "pulid_flux_dev",
                    "provider": row["provider"],
                    "tier": "q4",
                    "mode": row["mode"],
                    "overlay": row["overlay"],
                    "geometry": row["geometry"],
                },
                "strategy": {
                    "rung": "resident",
                    "engagedRungs": ["resident"],
                    "parameters": {},
                },
            },
        });

        let resolved = resolve_planned_route_with_env(&catalog, &request, &|_| None).unwrap();
        let gen_req = match &resolved.request {
            Some(SynthesizedRequest::Generation(req)) => req,
            other => panic!("expected synthesized GenerationRequest, got {other:?}"),
        };
        assert!(
            gen_req
                .conditioning
                .iter()
                .any(|c| matches!(c, Conditioning::Reference { image, .. } if image.width == 1024 && image.height == 1024 && image.pixels.len() == 1024 * 1024 * 3)),
            "character_image route must attach a Reference conditioning image, got {:?}",
            gen_req.conditioning
        );
        let ctx = resolved.build_memory_run_context(
            128_u64 * 1024 * 1024 * 1024,
            MemoryCacheState::Cold,
            None,
        );
        assert!(
            ctx.has_reference,
            "MemoryRunContext.has_reference must be true for character_image"
        );
        assert!(
            ctx.geometry.reference_count >= 1,
            "MemoryRunContext.geometry.reference_count must be >= 1 for character_image, got {}",
            ctx.geometry.reference_count
        );
    }

    #[test]
    fn scail2_animation_plan_row_synthesizes_typed_carrier_accepted_by_scail2_validator() {
        let plan_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/memory-calibration-plan.json");
        let plan_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&plan_path).unwrap()).unwrap();
        let row = &plan_json["anchors"]["scail2_14b:q4:mlx"];
        assert_eq!(row["provider"], "scail2_14b");
        assert_eq!(row["mode"], "animation");

        fn scail2_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "scail2_14b",
                family: "wan",
                backend: "mlx",
                modality: Modality::Video,
                capabilities: Capabilities {
                    min_size: 256,
                    max_size: 2048,
                    max_count: 1,
                    conditioning: vec![
                        ConditioningKind::Reference,
                        ConditioningKind::Mask,
                        ConditioningKind::ControlClip,
                    ],
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        let mut structure = RouteStructure::default();
        structure.conditioning.kinds = vec![
            ConditioningKind::Reference,
            ConditioningKind::Mask,
            ConditioningKind::ControlClip,
        ];
        let route = RouteRecord {
            route_id: "scail2_14b",
            family: "wan",
            backend: "mlx",
            modality: Modality::Video,
            mac_only: false,
            structure,
            limits: gen_core::ProductLimits {
                min_size: 256,
                max_size: 2048,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(20),
                dimensions: Some((832, 480)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(scail2_desc, dummy_load),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };

        let request = json!({
            "action": "run",
            "hardware": { "memoryBytes": 128_u64 * 1024 * 1024 * 1024 },
            "planned": {
                "backend": "mlx",
                "loadShape": row["loadShape"],
                "calibrationFingerprint": row["calibrationFingerprint"],
                "fixture": row["fixture"],
                "target": {
                    "modelId": "scail2_14b",
                    "provider": row["provider"],
                    "tier": "q4",
                    "mode": row["mode"],
                    "overlay": row["overlay"],
                    "geometry": row["geometry"],
                },
                "strategy": {
                    "rung": "resident",
                    "engagedRungs": ["resident"],
                    "parameters": {},
                },
            },
        });

        let resolved = resolve_planned_route_with_env(&catalog, &request, &|_| None).unwrap();
        let gen_req = match &resolved.request {
            Some(SynthesizedRequest::Generation(req)) => req,
            other => panic!("expected synthesized GenerationRequest, got {other:?}"),
        };
        let carrier = gen_req
            .scail2_animation_conditioning()
            .expect("synthesized animation request must satisfy scail2_animation_conditioning()");
        assert_eq!(gen_req.fps, Some(16));
        assert_eq!(carrier.driving_frames.len(), 77);
        assert_eq!(carrier.driving_masks.len(), 77);
        for plane in [carrier.character, carrier.character_mask] {
            assert_eq!((plane.width, plane.height), (832, 480));
            assert_eq!(plane.pixels.len(), 832 * 480 * 3);
        }
        let ctx = resolved.build_memory_run_context(
            128_u64 * 1024 * 1024 * 1024,
            MemoryCacheState::Cold,
            None,
        );
        assert!(ctx.has_reference);
        assert_eq!(ctx.geometry.reference_count, 1);
    }
}
