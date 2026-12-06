//! Data-driven route resolvers for video, SenseNova (VQA/interleave), and upscale/restoration
//! jobs (`SW-7062` / `APP-6` / `LANE-2`).
//!
//! Mirrors [`super::route_resolver::DataDrivenImageRouteResolver`]: derives executable routes from
//! the linked [`gen_core::ProviderRegistry`], compiled manifest [`ModelSpec`], and
//! [`sceneworks_core::registry::route_bindings`] rather than bespoke per-model dispatch tables.
//!
//! All three resolvers are intentionally `cfg`-free (except the process-wide runtime registry
//! lookup) so they compile and test identically on macOS MLX, Windows/Linux Candle, and
//! neither-backend Linux CI.

#![allow(dead_code)] // Cross-platform LANE-2 resolvers; some arms are only called on native_lane or tests.

use gen_core::{Modality, ModelDescriptor, ProviderRegistry};
use sceneworks_core::registry::{route_bindings, ModelSpec};

use crate::{WorkerError, WorkerResult};

use super::{GenerationRouteTarget, RenderPlanMode, RouteResolver};

// ===========================================================================
// Video route resolver (`VideoGenerate`, `VideoExtend`, `VideoBridge`, `PersonReplace`, `VideoUpscale`)
// ===========================================================================

/// Canonical execution class of a video generation / video upscale request (`LANE-2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VideoRouteClass {
    /// Standard text-to-video, image-to-video, first/last-frame, Ref2VA, animate, or realtime clip.
    Standard,
    /// Clip continuation (`extend_clip`) or bridge (`video_bridge`).
    ExtendOrBridge,
    /// Person replacement (`replace_person` via Wan-VACE, VACE-Fun, SCAIL-2, or LTX).
    ReplacePerson,
    /// SeedVR2 video super-resolution (`JobType::VideoUpscale`).
    VideoUpscale,
    /// Plan-backed imported video checkpoint (e.g. imported MiniMax-H3 DiT or ComfyUI Wan).
    ImportedCheckpoint,
    /// Explicit refusal (unsupported backend/model combination or missing lane).
    Refusal,
}

/// Input handed to [`DataDrivenVideoRouteResolver`] via [`super::GenerationLane::plan`].
#[derive(Clone, Debug)]
pub(crate) struct VideoRouteResolutionInput {
    pub(crate) model_id: String,
    pub(crate) backend: String,
    pub(crate) mode: String,
    pub(crate) route_class: VideoRouteClass,
    pub(crate) route_name_override: Option<String>,
    pub(crate) engine_id_override: Option<String>,
    pub(crate) adapter_label_override: Option<String>,
    pub(crate) uses_shared_generator_cache_override: Option<bool>,
    pub(crate) refusal_reason: Option<String>,
}

impl VideoRouteResolutionInput {
    pub(crate) fn for_class(
        model_id: impl Into<String>,
        backend: impl Into<String>,
        mode: impl Into<String>,
        route_class: VideoRouteClass,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            backend: backend.into(),
            mode: mode.into(),
            route_class,
            route_name_override: None,
            engine_id_override: None,
            adapter_label_override: None,
            uses_shared_generator_cache_override: None,
            refusal_reason: None,
        }
    }
}

/// Data-driven [`RouteResolver`] for video generation and video upscaling (`LANE-2`, `SW-7062`).
pub(crate) struct DataDrivenVideoRouteResolver<'r> {
    registry: &'r ProviderRegistry,
}

impl DataDrivenVideoRouteResolver<'static> {
    pub(crate) fn for_runtime() -> Self {
        Self {
            registry: crate::inference_runtime::media(),
        }
    }
}

impl<'r> DataDrivenVideoRouteResolver<'r> {
    pub(crate) fn with_registry(registry: &'r ProviderRegistry) -> Self {
        Self { registry }
    }

    /// Resolve the canonical video engine ID for `(model_id, backend, mode)` from manifest
    /// [`ModelSpec::routes`], [`route_bindings::video_route_ids`], and direct registry lookup.
    pub(crate) fn resolve_engine_id<'a>(
        &self,
        model_id: &'a str,
        backend: &str,
        mode: &str,
        model_spec: Option<&'a ModelSpec>,
    ) -> Option<&'a str> {
        if let Some(route) = model_spec.and_then(|spec| spec.routes.get(backend)) {
            if self.registry.generator_descriptor(&route.id).is_some() {
                return Some(route.id.as_str());
            }
        }
        for candidate in route_bindings::video_route_ids(backend, model_id, mode) {
            if self.registry.generator_descriptor(candidate).is_some() {
                return Some(candidate);
            }
        }
        if self.registry.generator_descriptor(model_id).is_some() {
            return Some(model_id);
        }
        model_spec
            .and_then(|spec| spec.routes.get(backend))
            .map(|route| route.id.as_str())
    }

    pub(crate) fn derived_adapter_label(&self, engine_id: &str, backend: &str) -> String {
        if let Some(desc) = self.registry.generator_descriptor(engine_id) {
            let family = desc.family.trim().to_lowercase().replace('-', "_");
            if !family.is_empty() {
                return format!("{backend}_{family}");
            }
        }
        format!("{backend}_{engine_id}")
    }
}

impl RouteResolver<VideoRouteResolutionInput> for DataDrivenVideoRouteResolver<'_> {
    fn resolve(
        &self,
        request: &VideoRouteResolutionInput,
        model_spec: Option<&'static ModelSpec>,
    ) -> WorkerResult<GenerationRouteTarget> {
        if matches!(request.route_class, VideoRouteClass::Refusal) {
            if let Some(reason) = &request.refusal_reason {
                return Err(WorkerError::InvalidPayload(reason.clone()));
            }
            return Err(WorkerError::InvalidPayload(format!(
                "video model '{}' mode '{}' is refused on backend '{}'",
                request.model_id, request.mode, request.backend
            )));
        }

        // Manifest policy gate when resolving purely data-driven (no legacy override).
        if request.route_name_override.is_none()
            && request.engine_id_override.is_none()
            && !matches!(
                request.route_class,
                VideoRouteClass::ImportedCheckpoint | VideoRouteClass::VideoUpscale
            )
        {
            if let Some(policy) = model_spec.and_then(|spec| spec.routing.as_ref()) {
                let allowed = match request.backend.as_str() {
                    "mlx" => policy.mlx_routed(),
                    "candle" => policy.candle_routed(),
                    _ => true,
                };
                if !allowed {
                    return Err(WorkerError::InvalidPayload(format!(
                        "video model '{}' is not routed on backend '{}' by manifest policy",
                        request.model_id, request.backend
                    )));
                }
            }
        }

        let explicit_engine = request
            .engine_id_override
            .as_deref()
            .filter(|id| !id.is_empty());

        let (engine_id, desc, route_name): (String, Option<&ModelDescriptor>, String) =
            match request.route_class {
                VideoRouteClass::VideoUpscale => {
                    let id = explicit_engine.unwrap_or("seedvr2_3b").to_owned();
                    let desc = self.registry.generator_descriptor(&id);
                    let route_name = request
                        .route_name_override
                        .clone()
                        .unwrap_or_else(|| format!("VideoUpscale({id})"));
                    (id, desc, route_name)
                }
                VideoRouteClass::ImportedCheckpoint => {
                    let id = explicit_engine
                        .or_else(|| {
                            self.resolve_engine_id(
                                &request.model_id,
                                &request.backend,
                                &request.mode,
                                model_spec,
                            )
                        })
                        .unwrap_or(&request.model_id)
                        .to_owned();
                    let desc = self.registry.generator_descriptor(&id);
                    let route_name = request
                        .route_name_override
                        .clone()
                        .unwrap_or_else(|| format!("ImportedVideo({id})"));
                    (id, desc, route_name)
                }
                VideoRouteClass::Standard
                | VideoRouteClass::ExtendOrBridge
                | VideoRouteClass::ReplacePerson => {
                    let id = explicit_engine
                        .or_else(|| {
                            self.resolve_engine_id(
                                &request.model_id,
                                &request.backend,
                                &request.mode,
                                model_spec,
                            )
                        })
                        .unwrap_or(&request.model_id)
                        .to_owned();
                    let desc = self.registry.generator_descriptor(&id);
                    if request.route_name_override.is_none()
                        && desc.is_some_and(|d| d.modality != Modality::Video)
                    {
                        return Err(WorkerError::InvalidPayload(format!(
                            "registered provider '{id}' has modality {:?}, expected Video",
                            desc.unwrap().modality
                        )));
                    }
                    let default_prefix = match request.route_class {
                        VideoRouteClass::ReplacePerson => "ReplacePerson",
                        VideoRouteClass::ExtendOrBridge => "ExtendBridge",
                        _ => "RegistryVideo",
                    };
                    let route_name = request
                        .route_name_override
                        .clone()
                        .unwrap_or_else(|| format!("{default_prefix}({id})"));
                    (id, desc, route_name)
                }
                VideoRouteClass::Refusal => unreachable!("handled above"),
            };

        let render_plan_mode = if self.registry.render_plan_registration(&engine_id).is_some() {
            RenderPlanMode::CompileRenderPlan
        } else {
            RenderPlanMode::Direct
        };
        let adapter_label = request
            .adapter_label_override
            .clone()
            .unwrap_or_else(|| self.derived_adapter_label(&engine_id, &request.backend));
        let uses_shared_generator_cache = request
            .uses_shared_generator_cache_override
            .unwrap_or_else(|| desc.is_some() && route_name != "Stub");

        Ok(GenerationRouteTarget {
            model_id: request.model_id.clone(),
            engine_id,
            backend: request.backend.clone(),
            route_name,
            adapter_label,
            expected_outputs: 1,
            render_plan_mode,
            uses_shared_generator_cache,
        })
    }
}

// ===========================================================================
// SenseNova route resolver (`ImageVqa`, `ImageInterleave`)
// ===========================================================================

/// SenseNova understanding/interleave operation kind (`LANE-2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SenseNovaRouteKind {
    Vqa,
    Interleave,
}

/// Input handed to [`DataDrivenSenseNovaRouteResolver`] via [`super::GenerationLane::plan`].
#[derive(Clone, Debug)]
pub(crate) struct SenseNovaRouteResolutionInput {
    pub(crate) model_id: String,
    pub(crate) backend: String,
    pub(crate) kind: SenseNovaRouteKind,
    pub(crate) max_images: u32,
    pub(crate) adapter_label: String,
}

/// Data-driven [`RouteResolver`] for `JobType::ImageVqa` and `JobType::ImageInterleave` (`SW-7062`).
pub(crate) struct DataDrivenSenseNovaRouteResolver<'r> {
    registry: &'r ProviderRegistry,
}

impl DataDrivenSenseNovaRouteResolver<'static> {
    pub(crate) fn for_runtime() -> Self {
        Self {
            registry: crate::inference_runtime::media(),
        }
    }
}

impl<'r> DataDrivenSenseNovaRouteResolver<'r> {
    pub(crate) fn with_registry(registry: &'r ProviderRegistry) -> Self {
        Self { registry }
    }
}

impl RouteResolver<SenseNovaRouteResolutionInput> for DataDrivenSenseNovaRouteResolver<'_> {
    fn resolve(
        &self,
        request: &SenseNovaRouteResolutionInput,
        model_spec: Option<&'static ModelSpec>,
    ) -> WorkerResult<GenerationRouteTarget> {
        let engine_id = model_spec
            .and_then(|spec| spec.routes.get(&request.backend))
            .map(|route| route.id.clone())
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| request.model_id.clone());
        let render_plan_mode = if self.registry.render_plan_registration(&engine_id).is_some() {
            RenderPlanMode::CompileRenderPlan
        } else {
            RenderPlanMode::Direct
        };
        let (route_name, expected_outputs) = match request.kind {
            SenseNovaRouteKind::Vqa => (format!("SenseNovaVqa({engine_id})"), 1),
            SenseNovaRouteKind::Interleave => (
                format!("SenseNovaInterleave({engine_id})"),
                // Document asset + up to max_images segment images (actual realized count is
                // conditional and bounded by ConditionalPlan, B2 / PLAN §6.10).
                request.max_images.saturating_add(1).max(1),
            ),
        };
        Ok(GenerationRouteTarget {
            model_id: request.model_id.clone(),
            engine_id,
            backend: request.backend.clone(),
            route_name,
            adapter_label: request.adapter_label.clone(),
            expected_outputs,
            render_plan_mode,
            // Matches `CacheOwner::LaneManaged` in `sceneworks_core::job_classification`.
            uses_shared_generator_cache: false,
        })
    }
}

// ===========================================================================
// Upscale / Restore route resolver (`ImageUpscale`: Real-ESRGAN, SeedVR2, Iris)
// ===========================================================================

/// Execution engine class for `JobType::ImageUpscale` (`LANE-2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UpscaleEngineClass {
    /// Real-ESRGAN ONNX Runtime (`CacheOwner::LaneManaged`).
    RealEsrgan,
    /// SeedVR2 one-step diffusion image upscaler (`CacheOwner::SharedGeneratorCache`).
    SeedVr2Image,
    /// Iris-3B tiled image restoration (`CacheOwner::SharedTransformCache`).
    IrisRestore,
}

/// Input handed to [`DataDrivenUpscaleRouteResolver`] via [`super::GenerationLane::plan`].
#[derive(Clone, Debug)]
pub(crate) struct UpscaleRouteResolutionInput {
    pub(crate) model_id: String,
    pub(crate) backend: String,
    pub(crate) engine_class: UpscaleEngineClass,
}

/// Data-driven [`RouteResolver`] for `JobType::ImageUpscale` (`Real-ESRGAN`, `SeedVR2`, `Iris`)
/// (`SW-7062` / `LANE-2`).
pub(crate) struct DataDrivenUpscaleRouteResolver<'r> {
    registry: &'r ProviderRegistry,
}

impl DataDrivenUpscaleRouteResolver<'static> {
    pub(crate) fn for_runtime() -> Self {
        Self {
            registry: crate::inference_runtime::media(),
        }
    }
}

impl<'r> DataDrivenUpscaleRouteResolver<'r> {
    pub(crate) fn with_registry(registry: &'r ProviderRegistry) -> Self {
        Self { registry }
    }
}

impl RouteResolver<UpscaleRouteResolutionInput> for DataDrivenUpscaleRouteResolver<'_> {
    fn resolve(
        &self,
        request: &UpscaleRouteResolutionInput,
        model_spec: Option<&'static ModelSpec>,
    ) -> WorkerResult<GenerationRouteTarget> {
        let (engine_id, route_name, adapter_label, uses_shared_generator_cache) =
            match request.engine_class {
                UpscaleEngineClass::RealEsrgan => (
                    "real-esrgan".to_owned(),
                    "ImageUpscale(real-esrgan)".to_owned(),
                    "real-esrgan".to_owned(),
                    false,
                ),
                UpscaleEngineClass::SeedVr2Image => {
                    let id = model_spec
                        .and_then(|spec| spec.routes.get(&request.backend))
                        .map(|route| route.id.clone())
                        .filter(|id| self.registry.generator_descriptor(id).is_some())
                        .unwrap_or_else(|| "seedvr2".to_owned());
                    let route_name = format!("ImageUpscale({id})");
                    (id, route_name, "seedvr2".to_owned(), true)
                }
                UpscaleEngineClass::IrisRestore => (
                    request.model_id.clone(),
                    format!("IrisRestore({})", request.model_id),
                    sceneworks_core::image_restoration::IRIS_RESTORE_ENGINE.to_owned(),
                    false,
                ),
            };
        let render_plan_mode = if self.registry.render_plan_registration(&engine_id).is_some() {
            RenderPlanMode::CompileRenderPlan
        } else {
            RenderPlanMode::Direct
        };
        Ok(GenerationRouteTarget {
            model_id: request.model_id.clone(),
            engine_id,
            backend: request.backend.clone(),
            route_name,
            adapter_label,
            expected_outputs: 1,
            render_plan_mode,
            uses_shared_generator_cache,
        })
    }
}
