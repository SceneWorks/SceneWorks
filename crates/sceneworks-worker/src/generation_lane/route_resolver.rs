//! Data-driven image route resolution (`SW-7058` / `LANE-2`).
//!
//! Derives executable image routes from three authoritative data sources instead of hardcoded
//! per-model switch ladders:
//! 1. The linked [`gen_core::ProviderRegistry`] (`ModelDescriptor`, `RenderPlanRegistration`,
//!    and `ImportedModelRegistration` via `imported_model_descriptor_as`),
//! 2. Registered [`gen_core::CheckpointAdapterRegistration`] entries for imported checkpoints, and
//! 3. Compiled manifest policy (`sceneworks_core::registry::ModelSpec` + `route_bindings`).
//!
//! Adding a new route in an existing class (`TextToImage`, `Control`, `Edit`, `IpAdapter`,
//! `Detail`, or an imported checkpoint adapter) requires registering the provider/descriptor in the
//! registry and manifest — with zero worker switch-case edits.
//!
//! All genuine unsupported combinations and legacy refusals (`PIPE-18`, `B1`) — including
//! no-silent-T2I pose rejections, FLUX.1 IP+pose conflicts, Kolors Candle composite conflicts,
//! missing control bases, ineligible checkpoint backends, and unrouted manifest policies — are
//! preserved explicitly.

use gen_core::{
    CheckpointBackend, ConditioningKind, ControlKind, ImportedModelOperation, ImportedModelSource,
    Modality, ModelDescriptor, ProviderRegistry,
};
use sceneworks_core::registry::{route_bindings, ModelSpec};

use crate::{WorkerError, WorkerResult};

use super::{GenerationRouteTarget, RenderPlanMode, RouteResolver};

/// Canonical execution class of an image generation request (`LANE-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Some variants are constructed only on MLX, Candle, or tests.
pub(crate) enum ImageRouteClass {
    /// Ordinary text-to-image (and unified base img2img/reference routes).
    TextToImage,
    /// Image editing (`edit_image` / multi-reference edit / instruction edit).
    Edit,
    /// Structural control (`advanced.poses` / `controlMode` / `controlImage`).
    Control { kind: Option<ControlKind> },
    /// Identity / IP-Adapter reference conditioning (`*_ip_adapter`, `pulid_flux`, `instantid`).
    IpAdapter,
    /// Per-tile detail refinement (`JobType::ImageDetail` -> `sdxl_detail` / `sdxl`).
    Detail,
    /// Plan-backed or legacy imported single-file / ComfyUI checkpoint.
    ImportedCheckpoint,
    /// Explicit refusal (unsupported combination, missing control base, or policy denial).
    Refusal,
}

/// Imported checkpoint metadata carried into [`DataDrivenImageRouteResolver`] so imported
/// checkpoints resolve through `CheckpointAdapterRegistration` + `imported_model_descriptor_as`
/// while preserving legacy imported lanes (`krea_imported`, `krea_imported_control`,
/// `sdxl_imported`, `zimage_comfyui_candle`, `qwen_comfyui_candle`, `flux2_comfyui_candle`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Fields are constructed on native_lane and unit tests.
pub(crate) struct ImportedCheckpointRouteHint {
    pub(crate) family: String,
    pub(crate) source: ImportedModelSource,
    pub(crate) operation: ImportedModelOperation,
    pub(crate) bound_provider: Option<String>,
    /// Legacy imported route label when an entry is served by a pre-plan imported lane rather than
    /// a persisted `CheckpointPlan` (e.g. `KreaImported`, `KreaImportedControl`, `SdxlImported`,
    /// `ZimageComfyui`, `QwenImageComfyui`, `Flux2Comfyui`).
    pub(crate) legacy_route_name: Option<String>,
}

/// Input handed to [`DataDrivenImageRouteResolver`] via [`GenerationLane::plan`].
#[derive(Clone, Debug)]
pub(crate) struct ImageRouteResolutionInput {
    pub(crate) model_id: String,
    pub(crate) backend: String,
    pub(crate) route_class: ImageRouteClass,
    pub(crate) expected_outputs: u32,
    /// Optional explicit route name preserved for telemetry/logging parity with backend route
    /// enums (e.g. `"Flux2Control"`, `"CheckpointPlan"`, `"Stub"`).
    pub(crate) route_name_override: Option<String>,
    /// Optional explicit engine ID when a caller has already pinned a specialized route (e.g.
    /// `"krea_2_turbo_control"` for `KreaImportedControl` or `"krea_2_turbo"` for `KreaTurboOnRaw`).
    pub(crate) engine_id_override: Option<String>,
    /// Optional explicit per-asset adapter label preserved for sidecar compatibility.
    pub(crate) adapter_label_override: Option<String>,
    /// Optional explicit override for shared generator-cache usage (e.g. `Some(false)` for `Stub`
    /// or `InstantId` extended action hooks).
    pub(crate) uses_shared_generator_cache_override: Option<bool>,
    /// Imported checkpoint resolution hint (`CheckpointPlan` or legacy imported lanes).
    pub(crate) imported: Option<ImportedCheckpointRouteHint>,
    /// Explicit refusal reason (`PIPE-18`, `B1`). When `Some(...)` on [`ImageRouteClass::Refusal`],
    /// resolution fails closed with [`WorkerError::InvalidPayload`].
    pub(crate) refusal_reason: Option<String>,
}

impl ImageRouteResolutionInput {
    /// Convenience constructor for pure data-driven resolution in an existing route class.
    #[allow(dead_code)] // Used by detail.rs, image_adapter.rs, and tests.
    pub(crate) fn for_class(
        model_id: impl Into<String>,
        backend: impl Into<String>,
        route_class: ImageRouteClass,
        expected_outputs: u32,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            backend: backend.into(),
            route_class,
            expected_outputs,
            route_name_override: None,
            engine_id_override: None,
            adapter_label_override: None,
            uses_shared_generator_cache_override: None,
            imported: None,
            refusal_reason: None,
        }
    }
}

/// Data-driven [`RouteResolver`] derived from [`ProviderRegistry`],
/// [`gen_core::CheckpointAdapterRegistration`], and manifest [`ModelSpec`] policy (`LANE-2`).
pub(crate) struct DataDrivenImageRouteResolver<'r> {
    registry: &'r ProviderRegistry,
    checkpoint_backend: Option<CheckpointBackend>,
}

impl DataDrivenImageRouteResolver<'static> {
    /// Construct a resolver bound to the process-wide linked media [`ProviderRegistry`].
    pub(crate) fn for_runtime() -> Self {
        #[cfg(native_lane)]
        let checkpoint_backend = Some(crate::inference_runtime::CHECKPOINT_BACKEND);
        #[cfg(not(native_lane))]
        let checkpoint_backend = None;
        Self {
            registry: crate::inference_runtime::media(),
            checkpoint_backend,
        }
    }
}

impl<'r> DataDrivenImageRouteResolver<'r> {
    /// Construct a resolver bound to an explicit [`ProviderRegistry`] (used by tests to prove
    /// registering a new route in an existing class requires zero worker switch-case edits).
    #[allow(dead_code)] // Used by unit tests and custom registry callers.
    pub(crate) fn with_registry(
        registry: &'r ProviderRegistry,
        checkpoint_backend: Option<CheckpointBackend>,
    ) -> Self {
        Self {
            registry,
            checkpoint_backend,
        }
    }

    /// Resolve the canonical base engine ID for `model_id` on `backend` using manifest policy,
    /// `route_bindings`, and direct registry lookup.
    pub(crate) fn base_engine_id<'a>(
        &self,
        model_id: &'a str,
        backend: &str,
        model_spec: Option<&'a ModelSpec>,
    ) -> Option<&'a str> {
        if let Some(route) = model_spec.and_then(|spec| spec.routes.get(backend)) {
            if self.registry.generator_descriptor(&route.id).is_some() {
                return Some(route.id.as_str());
            }
        }
        if let Some(id) = route_bindings::image_route_id(model_id, |candidate| {
            self.registry.generator_descriptor(candidate).is_some()
        }) {
            return Some(id);
        }
        if let Some(id) = route_bindings::bespoke_image_route_id(model_id) {
            if self.registry.generator_descriptor(id).is_some() {
                return Some(id);
            }
        }
        if self.registry.generator_descriptor(model_id).is_some() {
            return Some(model_id);
        }
        model_spec
            .and_then(|spec| spec.routes.get(backend))
            .map(|route| route.id.as_str())
    }

    /// Resolve the registered control-engine ID for `model_id` on `backend` purely from the
    /// registry (`{base}_control` or `{base}` advertising [`ConditioningKind::Control`]).
    #[allow(dead_code)] // Used on native_lane and unit tests.
    pub(crate) fn resolve_control_engine_id(
        &self,
        model_id: &str,
        backend: &str,
        control_kind: Option<&ControlKind>,
        model_spec: Option<&ModelSpec>,
    ) -> Option<String> {
        let base = self.base_engine_id(model_id, backend, model_spec)?;
        let candidate = format!("{base}_control");
        if let Some(desc) = self.registry.generator_descriptor(&candidate) {
            if descriptor_supports_control(desc, control_kind) {
                return Some(candidate);
            }
        }
        if let Some(desc) = self.registry.generator_descriptor(base) {
            if descriptor_supports_control(desc, control_kind) {
                return Some(base.to_owned());
            }
        }
        None
    }

    /// True when `model_id` has a dedicated `{base}_control` provider registered in the media
    /// registry with [`ConditioningKind::Control`].
    #[allow(dead_code)] // Used on native_lane and unit tests.
    pub(crate) fn has_dedicated_control_route(
        &self,
        model_id: &str,
        backend: &str,
        model_spec: Option<&ModelSpec>,
    ) -> bool {
        let Some(base) = self.base_engine_id(model_id, backend, model_spec) else {
            return false;
        };
        let candidate = format!("{base}_control");
        self.registry
            .generator_descriptor(&candidate)
            .is_some_and(|desc| descriptor_supports_control(desc, None))
    }

    /// Derive a per-asset adapter label for `engine_id` on `backend` from the registered
    /// [`ModelDescriptor::family`] when no legacy product override applies.
    pub(crate) fn derived_adapter_label(&self, engine_id: &str, backend: &str) -> String {
        if let Some(desc) = self.registry.generator_descriptor(engine_id) {
            let family = desc.family.trim().to_lowercase().replace('-', "_");
            if !family.is_empty() {
                return format!("{backend}_{family}");
            }
        }
        format!("{backend}_{engine_id}")
    }

    fn resolve_imported(
        &self,
        request: &ImageRouteResolutionInput,
    ) -> WorkerResult<(String, Option<&'r ModelDescriptor>, String)> {
        if let Some(override_id) = request
            .engine_id_override
            .as_deref()
            .filter(|id| !id.is_empty())
        {
            let desc = self.registry.generator_descriptor(override_id);
            let route_name = request
                .route_name_override
                .clone()
                .or_else(|| {
                    request
                        .imported
                        .as_ref()
                        .and_then(|hint| hint.legacy_route_name.clone())
                })
                .unwrap_or_else(|| format!("Imported({override_id})"));
            return Ok((override_id.to_owned(), desc, route_name));
        }

        let Some(hint) = &request.imported else {
            return Err(WorkerError::InvalidPayload(format!(
                "imported checkpoint route for '{}' is missing its checkpoint hint",
                request.model_id
            )));
        };

        // Check registered CheckpointAdapterRegistration first (eligible_backends authority).
        if let Some(adapter) = self
            .registry
            .checkpoint_adapters()
            .find(|adapter| adapter.compatibility_projection.family == hint.family)
        {
            if let Some(active_backend) = self.checkpoint_backend {
                if !adapter.eligible_backends.contains(&active_backend) {
                    return Err(WorkerError::InvalidPayload(format!(
                        "[checkpoint-plan:ineligible-backend] checkpoint family '{}' is not eligible on backend {:?}",
                        hint.family, active_backend
                    )));
                }
            }
        }

        if let Some(descriptor) = self.registry.imported_model_descriptor_as(
            &hint.family,
            hint.source,
            hint.operation,
            hint.bound_provider.as_deref(),
        ) {
            let desc_ref = self.registry.generator_descriptor(descriptor.id);
            let route_name = request
                .route_name_override
                .clone()
                .or_else(|| hint.legacy_route_name.clone())
                .unwrap_or_else(|| format!("CheckpointPlan({})", descriptor.id));
            return Ok((descriptor.id.to_owned(), desc_ref, route_name));
        }

        // Preserve legacy imported lanes (e.g. ComfyUI trees or pre-plan SDXL/Krea imports) when
        // explicitly identified by a legacy route name; otherwise refuse loudly (never stub).
        if let Some(legacy_name) = &hint.legacy_route_name {
            let engine_id = hint
                .bound_provider
                .clone()
                .unwrap_or_else(|| request.model_id.clone());
            let desc_ref = self.registry.generator_descriptor(&engine_id);
            return Ok((engine_id, desc_ref, legacy_name.clone()));
        }

        Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:no-adapter-binding] no imported provider binding for family '{}' ({:?}, {:?})",
            hint.family, hint.source, hint.operation
        )))
    }

    fn resolve_class_engine(
        &self,
        request: &ImageRouteResolutionInput,
        model_spec: Option<&'static ModelSpec>,
    ) -> WorkerResult<(String, Option<&'r ModelDescriptor>, String)> {
        // Explicit refusal arm (`PIPE-18`, `B1`).
        if matches!(request.route_class, ImageRouteClass::Refusal) {
            if let Some(reason) = &request.refusal_reason {
                return Err(WorkerError::InvalidPayload(reason.clone()));
            }
            let route_name = request
                .route_name_override
                .clone()
                .unwrap_or_else(|| "Refusal".to_owned());
            return Ok((request.model_id.clone(), None, route_name));
        }

        // Manifest policy check when resolving purely data-driven (no legacy route override).
        if request.route_name_override.is_none()
            && request.engine_id_override.is_none()
            && !matches!(request.route_class, ImageRouteClass::ImportedCheckpoint)
        {
            if let Some(policy) = model_spec.and_then(|spec| spec.routing.as_ref()) {
                let allowed = match request.backend.as_str() {
                    "mlx" => policy.mlx_routed(),
                    "candle" => policy.candle_routed(),
                    _ => true,
                };
                if !allowed {
                    return Err(WorkerError::InvalidPayload(format!(
                        "model '{}' is not routed on backend '{}' by manifest policy",
                        request.model_id, request.backend
                    )));
                }
            }
        }

        if matches!(request.route_class, ImageRouteClass::ImportedCheckpoint) {
            return self.resolve_imported(request);
        }

        let explicit_override = request
            .engine_id_override
            .as_deref()
            .filter(|id| !id.is_empty());

        let base = explicit_override
            .or_else(|| self.base_engine_id(&request.model_id, &request.backend, model_spec))
            .unwrap_or(request.model_id.as_str());

        match &request.route_class {
            ImageRouteClass::Control { kind } => {
                if let Some(id) = explicit_override {
                    if let Some(desc) = self.registry.generator_descriptor(id) {
                        if !descriptor_supports_control(desc, kind.as_ref()) {
                            return Err(WorkerError::InvalidPayload(format!(
                                "control route '{}' does not support control kind {:?}",
                                id, kind
                            )));
                        }
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryControl({id})"));
                        return Ok((id.to_owned(), Some(desc), route_name));
                    }
                }

                let suffix_id = format!("{base}_control");
                if let Some(desc) = self.registry.generator_descriptor(&suffix_id) {
                    if !descriptor_supports_control(desc, kind.as_ref()) {
                        return Err(WorkerError::InvalidPayload(format!(
                            "control route '{}' does not support control kind {:?}",
                            suffix_id, kind
                        )));
                    }
                    let route_name = request
                        .route_name_override
                        .clone()
                        .unwrap_or_else(|| format!("RegistryControl({suffix_id})"));
                    return Ok((suffix_id, Some(desc), route_name));
                }

                if let Some(desc) = self.registry.generator_descriptor(base) {
                    if descriptor_supports_control(desc, kind.as_ref()) {
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryControl({base})"));
                        return Ok((base.to_owned(), Some(desc), route_name));
                    }
                }

                if let Some(route_name) = &request.route_name_override {
                    let fallback_id = explicit_override.unwrap_or(base).to_owned();
                    return Ok((fallback_id, None, route_name.clone()));
                }

                Err(WorkerError::InvalidPayload(format!(
                    "control intent ({:?}) is not supported for model '{}' on backend '{}' — refusing rather than silently generating an unconditioned image",
                    kind, request.model_id, request.backend
                )))
            }
            ImageRouteClass::Edit => {
                if let Some(id) = explicit_override {
                    if let Some(desc) = self.registry.generator_descriptor(id) {
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryEdit({id})"));
                        return Ok((id.to_owned(), Some(desc), route_name));
                    }
                }

                let suffix_id = format!("{base}_edit");
                if let Some(desc) = self.registry.generator_descriptor(&suffix_id) {
                    let route_name = request
                        .route_name_override
                        .clone()
                        .unwrap_or_else(|| format!("RegistryEdit({suffix_id})"));
                    return Ok((suffix_id, Some(desc), route_name));
                }

                if let Some(desc) = self.registry.generator_descriptor(base) {
                    if descriptor_supports_edit(desc) {
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryEdit({base})"));
                        return Ok((base.to_owned(), Some(desc), route_name));
                    }
                }

                if let Some(route_name) = &request.route_name_override {
                    let fallback_id = explicit_override.unwrap_or(base).to_owned();
                    return Ok((fallback_id, None, route_name.clone()));
                }

                Err(WorkerError::InvalidPayload(format!(
                    "edit mode is not supported for model '{}' on backend '{}'",
                    request.model_id, request.backend
                )))
            }
            ImageRouteClass::IpAdapter => {
                if let Some(id) = explicit_override {
                    if let Some(desc) = self.registry.generator_descriptor(id) {
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryIpAdapter({id})"));
                        return Ok((id.to_owned(), Some(desc), route_name));
                    }
                }

                let suffix_id = format!("{base}_ip_adapter");
                if let Some(desc) = self.registry.generator_descriptor(&suffix_id) {
                    let route_name = request
                        .route_name_override
                        .clone()
                        .unwrap_or_else(|| format!("RegistryIpAdapter({suffix_id})"));
                    return Ok((suffix_id, Some(desc), route_name));
                }

                if let Some(desc) = self.registry.generator_descriptor(base) {
                    if descriptor_supports_reference(desc) {
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryIpAdapter({base})"));
                        return Ok((base.to_owned(), Some(desc), route_name));
                    }
                }

                if let Some(route_name) = &request.route_name_override {
                    let fallback_id = explicit_override.unwrap_or(base).to_owned();
                    return Ok((fallback_id, None, route_name.clone()));
                }

                Err(WorkerError::InvalidPayload(format!(
                    "reference/IP-Adapter conditioning is not supported for model '{}' on backend '{}'",
                    request.model_id, request.backend
                )))
            }
            ImageRouteClass::Detail => {
                let suffix_id = format!("{base}_detail");
                if let Some(desc) = self.registry.generator_descriptor(&suffix_id) {
                    let route_name = request
                        .route_name_override
                        .clone()
                        .unwrap_or_else(|| format!("RegistryDetail({suffix_id})"));
                    return Ok((suffix_id, Some(desc), route_name));
                }

                if let Some(desc) = self.registry.generator_descriptor(base) {
                    if descriptor_supports_control(desc, None) {
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryDetail({base})"));
                        return Ok((base.to_owned(), Some(desc), route_name));
                    }
                }

                if let Some(route_name) = &request.route_name_override {
                    let fallback_id = explicit_override.unwrap_or(base).to_owned();
                    return Ok((fallback_id, None, route_name.clone()));
                }

                Err(WorkerError::InvalidPayload(format!(
                    "detail tile refinement is not supported for model '{}' on backend '{}'",
                    request.model_id, request.backend
                )))
            }
            ImageRouteClass::TextToImage => {
                if let Some(desc) = self.registry.generator_descriptor(base) {
                    if desc.modality == Modality::Image || base == "bernini" {
                        let route_name = request
                            .route_name_override
                            .clone()
                            .unwrap_or_else(|| format!("RegistryTextToImage({base})"));
                        return Ok((base.to_owned(), Some(desc), route_name));
                    }
                    return Err(WorkerError::InvalidPayload(format!(
                        "registered provider '{}' has modality {:?}, not Image",
                        base, desc.modality
                    )));
                }

                if let Some(route_name) = &request.route_name_override {
                    let fallback_id = explicit_override.unwrap_or(base).to_owned();
                    return Ok((fallback_id, None, route_name.clone()));
                }

                Err(WorkerError::InvalidPayload(format!(
                    "no registered image generator found for model '{}' on backend '{}'",
                    request.model_id, request.backend
                )))
            }
            ImageRouteClass::ImportedCheckpoint | ImageRouteClass::Refusal => {
                unreachable!("handled above")
            }
        }
    }
}

fn descriptor_supports_control(desc: &ModelDescriptor, kind: Option<&ControlKind>) -> bool {
    if !desc
        .capabilities
        .conditioning
        .contains(&ConditioningKind::Control)
    {
        return false;
    }
    match (kind, &desc.control_kinds) {
        (Some(requested), Some(policy)) => policy.accepts(requested),
        _ => true,
    }
}

fn descriptor_supports_edit(desc: &ModelDescriptor) -> bool {
    desc.capabilities.conditioning.iter().any(|kind| {
        matches!(
            kind,
            ConditioningKind::Reference
                | ConditioningKind::MultiReference
                | ConditioningKind::ReferenceRgba
                | ConditioningKind::Mask
        )
    })
}

fn descriptor_supports_reference(desc: &ModelDescriptor) -> bool {
    desc.capabilities.conditioning.iter().any(|kind| {
        matches!(
            kind,
            ConditioningKind::Reference
                | ConditioningKind::MultiReference
                | ConditioningKind::ReferenceRgba
        )
    })
}

impl RouteResolver<ImageRouteResolutionInput> for DataDrivenImageRouteResolver<'_> {
    fn resolve(
        &self,
        request: &ImageRouteResolutionInput,
        model_spec: Option<&'static ModelSpec>,
    ) -> WorkerResult<GenerationRouteTarget> {
        let (engine_id, descriptor, route_name) = self.resolve_class_engine(request, model_spec)?;
        let render_plan_mode = if self.registry.render_plan_registration(&engine_id).is_some() {
            RenderPlanMode::CompileRenderPlan
        } else {
            RenderPlanMode::Direct
        };
        let uses_shared_generator_cache = request
            .uses_shared_generator_cache_override
            .unwrap_or(descriptor.is_some());
        let adapter_label = request
            .adapter_label_override
            .clone()
            .unwrap_or_else(|| self.derived_adapter_label(&engine_id, &request.backend));

        Ok(GenerationRouteTarget {
            model_id: request.model_id.clone(),
            engine_id,
            backend: request.backend.clone(),
            route_name,
            adapter_label,
            expected_outputs: request.expected_outputs,
            render_plan_mode,
            uses_shared_generator_cache,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation_lane::{GenerationLane, GenerationStage, WatchdogPolicy};
    use gen_core::{
        AcceptedControlKinds, Capabilities, CheckpointAdapterCapabilityRegistration,
        CheckpointAdapterRegistration, CheckpointBackendBindingRegistration,
        CheckpointBaseCompatibilityRegistration, CheckpointCanonicalMappingRegistration,
        CheckpointComponentRegistration, CheckpointConfigRecoveryRegistration,
        CheckpointDialectRegistration, CheckpointSignatureRegistration, Generator,
        ImportedModelCompatibilityProjectionRegistration, LoadSpec, ModelRegistration,
        ProviderRegistryBuilder, RenderPlan, RenderPlanRegistration,
    };
    use sceneworks_core::contracts::JobType;

    fn dummy_load(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
        Err(gen_core::Error::Msg("fixture only".into()))
    }

    fn dummy_plan(
        _spec: &LoadSpec,
        _req: &gen_core::GenerationRequest,
    ) -> gen_core::Result<Option<RenderPlan>> {
        Ok(None)
    }

    fn synthetic_base_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "aurora_v1",
            family: "aurora",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities {
                supports_lora: true,
                ..Capabilities::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    fn synthetic_control_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "aurora_v1_control",
            family: "aurora",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities {
                conditioning: vec![ConditioningKind::Control],
                supports_lora: true,
                ..Capabilities::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: Some(AcceptedControlKinds::Only(vec![
                ControlKind::Pose,
                ControlKind::Canny,
            ])),
        }
    }

    fn synthetic_edit_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "aurora_v1_edit",
            family: "aurora",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities {
                conditioning: vec![
                    ConditioningKind::Reference,
                    ConditioningKind::MultiReference,
                ],
                ..Capabilities::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    fn synthetic_ip_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "aurora_v1_ip_adapter",
            family: "aurora",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities {
                conditioning: vec![ConditioningKind::Reference],
                ..Capabilities::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    fn synthetic_detail_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "aurora_v1_detail",
            family: "aurora",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities {
                conditioning: vec![ConditioningKind::Reference, ConditioningKind::Control],
                ..Capabilities::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    fn build_synthetic_registry() -> ProviderRegistry {
        const DIALECTS: &[CheckpointDialectRegistration] = &[CheckpointDialectRegistration {
            id: "aurora_single_file",
            source: ImportedModelSource::TransformerFile,
        }];
        const SIGNATURES: &[CheckpointSignatureRegistration] = &[CheckpointSignatureRegistration {
            id: "aurora_sig",
            dialect: "aurora_single_file",
            required_tensor_names: &["transformer.blocks.0.weight"],
        }];
        const COMPONENTS: &[CheckpointComponentRegistration] = &[CheckpointComponentRegistration {
            role: "transformer",
            min_count: 1,
            max_count: 1,
        }];
        const BASE_COMPAT: &[CheckpointBaseCompatibilityRegistration] =
            &[CheckpointBaseCompatibilityRegistration {
                component_role: "transformer",
                compatible_families: &["aurora"],
            }];
        const MAPPINGS: &[CheckpointCanonicalMappingRegistration] =
            &[CheckpointCanonicalMappingRegistration {
                dialect: "aurora_single_file",
                mapping_id: "aurora_identity",
                plan_driven_backends: &[],
            }];
        const CONFIG_RECOVERY: &[CheckpointConfigRecoveryRegistration] =
            &[CheckpointConfigRecoveryRegistration {
                field: "hidden_size",
                recovery_id: "aurora_hidden_size",
            }];
        const BINDINGS: &[CheckpointBackendBindingRegistration] =
            &[CheckpointBackendBindingRegistration {
                backend: CheckpointBackend::Mlx,
                source: ImportedModelSource::TransformerFile,
                operation: ImportedModelOperation::Generate,
                provider_id: "aurora_v1",
                required_components: None,
                inherit_adapters: true,
            }];
        const CAPABILITIES: &[CheckpointAdapterCapabilityRegistration] =
            &[CheckpointAdapterCapabilityRegistration {
                operation: ImportedModelOperation::Generate,
                inherit_provider_capabilities: true,
                supports_adapter_inheritance: true,
            }];
        const ADAPTER: CheckpointAdapterRegistration = CheckpointAdapterRegistration {
            adapter_id: "aurora_adapter",
            loader_reuse: None,
            family: "aurora",
            compatibility_projection: ImportedModelCompatibilityProjectionRegistration {
                family: "aurora",
            },
            signatures: SIGNATURES,
            dialects: DIALECTS,
            component_topology: COMPONENTS,
            base_compatibility: BASE_COMPAT,
            canonical_mappings: MAPPINGS,
            config_recovery: CONFIG_RECOVERY,
            eligible_backends: &[CheckpointBackend::Mlx],
            backend_bindings: BINDINGS,
            operations: &[ImportedModelOperation::Generate],
            capabilities: CAPABILITIES,
        };

        ProviderRegistryBuilder::new()
            .register_generator(ModelRegistration {
                descriptor: synthetic_base_descriptor,
                load: dummy_load,
                footprint: None,
            })
            .register_generator(ModelRegistration {
                descriptor: synthetic_control_descriptor,
                load: dummy_load,
                footprint: None,
            })
            .register_generator(ModelRegistration {
                descriptor: synthetic_edit_descriptor,
                load: dummy_load,
                footprint: None,
            })
            .register_generator(ModelRegistration {
                descriptor: synthetic_ip_descriptor,
                load: dummy_load,
                footprint: None,
            })
            .register_generator(ModelRegistration {
                descriptor: synthetic_detail_descriptor,
                load: dummy_load,
                footprint: None,
            })
            .register_render_plan(RenderPlanRegistration {
                provider_id: "aurora_v1",
                compile: dummy_plan,
            })
            .register_render_plan(RenderPlanRegistration {
                provider_id: "aurora_v1_control",
                compile: dummy_plan,
            })
            .register_checkpoint_adapter(ADAPTER)
            .build()
            .expect("synthetic registry must build cleanly")
    }

    /// SW-7058 AC1 regression test: registering a brand-new model family (`aurora_v1`) across all
    /// existing classes (`TextToImage`, `Control`, `Edit`, `IpAdapter`, `Detail`, and
    /// `ImportedCheckpoint`) resolves cleanly through [`DataDrivenImageRouteResolver`] and
    /// [`GenerationLane::plan`] with ZERO worker switch-case edits.
    #[test]
    fn sw7058_ac1_new_route_in_existing_class_resolves_with_zero_worker_edits() {
        let registry = build_synthetic_registry();
        let resolver =
            DataDrivenImageRouteResolver::with_registry(&registry, Some(CheckpointBackend::Mlx));
        let watchdog = WatchdogPolicy::for_settings(&crate::test_env::offline_settings());

        // 1. TextToImage (with RenderPlanRegistration -> CompileRenderPlan)
        let t2i = GenerationLane::plan(
            "job-aurora-t2i",
            JobType::ImageGenerate,
            "aurora_v1",
            &ImageRouteResolutionInput::for_class(
                "aurora_v1",
                "mlx",
                ImageRouteClass::TextToImage,
                2,
            ),
            &resolver,
            watchdog,
        )
        .expect("new TextToImage route resolves purely from ProviderRegistry");
        assert_eq!(t2i.route.engine_id, "aurora_v1");
        assert_eq!(t2i.route.adapter_label, "mlx_aurora");
        assert_eq!(
            t2i.route.render_plan_mode,
            RenderPlanMode::CompileRenderPlan
        );
        assert!(t2i.route.uses_shared_generator_cache);
        assert_eq!(
            t2i.stages,
            vec![
                GenerationStage::PlanValidate,
                GenerationStage::ModelSpecSnapshot,
                GenerationStage::Route,
            ]
        );

        // 2. Control (supported kind Pose resolves; unsupported kind Depth refuses explicitly!)
        let ctrl = GenerationLane::plan(
            "job-aurora-ctrl",
            JobType::ImageGenerate,
            "aurora_v1",
            &ImageRouteResolutionInput::for_class(
                "aurora_v1",
                "mlx",
                ImageRouteClass::Control {
                    kind: Some(ControlKind::Pose),
                },
                3,
            ),
            &resolver,
            watchdog,
        )
        .expect("new Control route resolves purely from ProviderRegistry");
        assert_eq!(ctrl.route.engine_id, "aurora_v1_control");
        assert_eq!(
            ctrl.route.render_plan_mode,
            RenderPlanMode::CompileRenderPlan
        );
        assert!(ctrl.route.uses_shared_generator_cache);

        let unsupported_ctrl = GenerationLane::plan(
            "job-aurora-ctrl-depth",
            JobType::ImageGenerate,
            "aurora_v1",
            &ImageRouteResolutionInput::for_class(
                "aurora_v1",
                "mlx",
                ImageRouteClass::Control {
                    kind: Some(ControlKind::Depth),
                },
                1,
            ),
            &resolver,
            watchdog,
        );
        assert!(
            matches!(unsupported_ctrl, Err(WorkerError::InvalidPayload(_))),
            "unsupported control kind must refuse explicitly rather than dropping control"
        );

        // 3. Edit (Direct when no RenderPlanRegistration)
        let edit = GenerationLane::plan(
            "job-aurora-edit",
            JobType::ImageEdit,
            "aurora_v1",
            &ImageRouteResolutionInput::for_class("aurora_v1", "mlx", ImageRouteClass::Edit, 1),
            &resolver,
            watchdog,
        )
        .expect("new Edit route resolves purely from ProviderRegistry");
        assert_eq!(edit.route.engine_id, "aurora_v1_edit");
        assert_eq!(edit.route.render_plan_mode, RenderPlanMode::Direct);
        assert!(edit.route.uses_shared_generator_cache);

        // 4. IpAdapter
        let ip = GenerationLane::plan(
            "job-aurora-ip",
            JobType::ImageGenerate,
            "aurora_v1",
            &ImageRouteResolutionInput::for_class(
                "aurora_v1",
                "mlx",
                ImageRouteClass::IpAdapter,
                1,
            ),
            &resolver,
            watchdog,
        )
        .expect("new IpAdapter route resolves purely from ProviderRegistry");
        assert_eq!(ip.route.engine_id, "aurora_v1_ip_adapter");
        assert!(ip.route.uses_shared_generator_cache);

        // 5. Detail
        let detail = GenerationLane::plan(
            "job-aurora-detail",
            JobType::ImageDetail,
            "aurora_v1",
            &ImageRouteResolutionInput::for_class("aurora_v1", "mlx", ImageRouteClass::Detail, 1),
            &resolver,
            watchdog,
        )
        .expect("new Detail route resolves purely from ProviderRegistry");
        assert_eq!(detail.route.engine_id, "aurora_v1_detail");
        assert!(detail.route.uses_shared_generator_cache);

        // 6. ImportedCheckpoint via CheckpointAdapterRegistration (eligible on MLX, refused on Candle)
        let mut imported_input = ImageRouteResolutionInput::for_class(
            "external_aurora_custom",
            "mlx",
            ImageRouteClass::ImportedCheckpoint,
            1,
        );
        imported_input.imported = Some(ImportedCheckpointRouteHint {
            family: "aurora".to_owned(),
            source: ImportedModelSource::TransformerFile,
            operation: ImportedModelOperation::Generate,
            bound_provider: None,
            legacy_route_name: None,
        });
        let imported = GenerationLane::plan(
            "job-aurora-import",
            JobType::ImageGenerate,
            "external_aurora_custom",
            &imported_input,
            &resolver,
            watchdog,
        )
        .expect(
            "new CheckpointAdapterRegistration resolves imported checkpoint on eligible backend",
        );
        assert_eq!(imported.route.engine_id, "aurora_v1");
        assert_eq!(imported.route.route_name, "CheckpointPlan(aurora_v1)");

        let candle_resolver =
            DataDrivenImageRouteResolver::with_registry(&registry, Some(CheckpointBackend::Candle));
        let ineligible = GenerationLane::plan(
            "job-aurora-import-candle",
            JobType::ImageGenerate,
            "external_aurora_custom",
            &imported_input,
            &candle_resolver,
            watchdog,
        );
        assert!(
            matches!(ineligible, Err(WorkerError::InvalidPayload(ref msg)) if msg.contains("ineligible-backend")),
            "ineligible backend must refuse explicitly via CheckpointAdapterRegistration"
        );
    }

    #[test]
    fn sw7058_ac1_refusals_and_legacy_imported_routes_are_preserved_explicitly() {
        let registry = build_synthetic_registry();
        let resolver =
            DataDrivenImageRouteResolver::with_registry(&registry, Some(CheckpointBackend::Mlx));
        let watchdog = WatchdogPolicy::for_settings(&crate::test_env::offline_settings());

        // Explicit legacy refusal (`PIPE-18` / `B1`) fails closed.
        let mut refusal_input =
            ImageRouteResolutionInput::for_class("flux_dev", "mlx", ImageRouteClass::Refusal, 1);
        refusal_input.refusal_reason = Some(
            "FLUX.1 IP-Adapter reference conditioning cannot be combined with strict pose control"
                .to_owned(),
        );
        let refused = GenerationLane::plan(
            "job-flux-conflict",
            JobType::ImageGenerate,
            "flux_dev",
            &refusal_input,
            &resolver,
            watchdog,
        );
        assert!(matches!(refused, Err(WorkerError::InvalidPayload(_))));

        // Unregistered control route refuses loudly rather than silently dropping poses to T2I.
        let missing_ctrl = GenerationLane::plan(
            "job-no-ctrl",
            JobType::ImageGenerate,
            "unknown_model",
            &ImageRouteResolutionInput::for_class(
                "unknown_model",
                "mlx",
                ImageRouteClass::Control {
                    kind: Some(ControlKind::Pose),
                },
                1,
            ),
            &resolver,
            watchdog,
        );
        assert!(
            matches!(missing_ctrl, Err(WorkerError::InvalidPayload(ref msg)) if msg.contains("refusing rather than silently")),
            "missing control route must refuse loudly (no silent T2I)"
        );

        // Legacy imported control route (e.g. Candle KreaImportedControl -> krea_2_turbo_control)
        // preserves its explicit route & engine binding.
        let mut krea_imported_ctrl = ImageRouteResolutionInput::for_class(
            "imported_krea_custom",
            "candle",
            ImageRouteClass::ImportedCheckpoint,
            2,
        );
        krea_imported_ctrl.engine_id_override = Some("krea_2_turbo_control".to_owned());
        krea_imported_ctrl.route_name_override = Some("KreaImportedControl".to_owned());
        krea_imported_ctrl.adapter_label_override = Some("krea_imported".to_owned());
        let resolved = GenerationLane::plan(
            "job-krea-import-ctrl",
            JobType::ImageGenerate,
            "imported_krea_custom",
            &krea_imported_ctrl,
            &resolver,
            watchdog,
        )
        .expect("legacy imported control route resolves cleanly");
        assert_eq!(resolved.route.engine_id, "krea_2_turbo_control");
        assert_eq!(resolved.route.route_name, "KreaImportedControl");
        assert_eq!(resolved.route.adapter_label, "krea_imported");
    }

    #[cfg(native_lane)]
    #[test]
    fn sw7058_ac1_runtime_registry_resolves_shipped_image_and_detail_routes() {
        let resolver = DataDrivenImageRouteResolver::for_runtime();
        let watchdog = WatchdogPolicy::for_settings(&crate::test_env::offline_settings());
        let backend = if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "candle"
        };

        // Detail resolves to `sdxl` on MLX and `sdxl_detail` on Candle directly from the live registry!
        let detail = GenerationLane::plan(
            "job-live-detail",
            JobType::ImageDetail,
            "sdxl",
            &ImageRouteResolutionInput::for_class("sdxl", backend, ImageRouteClass::Detail, 1),
            &resolver,
            watchdog,
        )
        .expect("live runtime registry must resolve ImageDetail for sdxl");
        let expected_detail_engine = if cfg!(target_os = "macos") {
            "sdxl"
        } else {
            "sdxl_detail"
        };
        assert_eq!(detail.route.engine_id, expected_detail_engine);
        assert!(detail.route.uses_shared_generator_cache);

        // Control routes resolve directly from live ProviderRegistry without worker switch cases.
        for (model_id, expected_engine) in [
            ("flux_dev", "flux1_dev_control"),
            ("flux2_dev", "flux2_dev_control"),
            ("qwen_image", "qwen_image_control"),
            ("z_image_turbo", "z_image_turbo_control"),
            ("krea_2_turbo", "krea_2_turbo_control"),
        ] {
            let plan = GenerationLane::plan(
                "job-live-ctrl",
                JobType::ImageGenerate,
                model_id,
                &ImageRouteResolutionInput::for_class(
                    model_id,
                    backend,
                    ImageRouteClass::Control {
                        kind: Some(ControlKind::Pose),
                    },
                    1,
                ),
                &resolver,
                watchdog,
            )
            .unwrap_or_else(|err| panic!("expected live control route for {model_id}: {err}"));
            assert_eq!(plan.route.engine_id, expected_engine);
            assert!(plan.route.uses_shared_generator_cache);
        }

        // Models without control routes refuse loudly (no silent T2I).
        for uncontroled in ["flux_schnell", "chroma1_base", "flux2_klein_9b"] {
            let err = GenerationLane::plan(
                "job-live-ctrl-reject",
                JobType::ImageGenerate,
                uncontroled,
                &ImageRouteResolutionInput::for_class(
                    uncontroled,
                    backend,
                    ImageRouteClass::Control {
                        kind: Some(ControlKind::Pose),
                    },
                    1,
                ),
                &resolver,
                watchdog,
            );
            assert!(
                matches!(err, Err(WorkerError::InvalidPayload(_))),
                "{uncontroled} has no control route and must refuse control intent"
            );
        }
    }
}
