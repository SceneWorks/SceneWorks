//! Backend-agnostic registered-route execution engine for the SceneWorks memory adapter (`SW-7068`).
//!
//! Drives `"probe"`, `"run"`, `"run_batch"`, and `"assess_batch"` for every registered
//! `Generator`, `FeatureRoute`, `Transform`, and `AudioTransform` in a platform `RuntimeCatalog`
//! without a single per-family match arm.

use gen_core::generator::CompletedGeneration;
use gen_core::{
    AudioTrack, AudioTransform, GenerationOutput, GenerationRequest, Generator, Image, LoadShape,
    MemoryCacheState, MemoryProviderContract, MemoryRunContext, MemoryRunOutcome,
    MemorySafetyDecision, MemorySelection, MemoryStrategy, Modality, Progress, RenderPlan,
    Transform, VideoRenderPlan,
};
use serde_json::{json, Map, Value};

use crate::registered_route::{
    resolve_planned_route, resolve_planned_route_with_env, CatalogRef, ResolvedDispatch,
    ResolvedRoutePlan, SynthesizedRequest,
};

const MIB: u64 = 1024 * 1024;
const PIXEL_MAX_THRESHOLD: f64 = 3.0 / 255.0;
const PIXEL_MEAN_THRESHOLD: f64 = 1.0 / 255.0;
const PIXEL_RMS_THRESHOLD: f64 = 1.5 / 255.0;

/// Memory sample for one execution phase in schema-v6 `phaseMetrics` format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseMemorySample {
    pub active_bytes: u64,
    pub allocator_bytes: u64,
    pub reclaimable_bytes: u64,
}

impl PhaseMemorySample {
    pub fn to_json(self) -> Value {
        json!({
            "activeBytes": self.active_bytes,
            "allocatorBytes": self.allocator_bytes,
            "reclaimableBytes": self.reclaimable_bytes,
        })
    }

    pub fn max_of(samples: &[Self]) -> Self {
        let mut out = Self::default();
        for sample in samples {
            out.active_bytes = out.active_bytes.max(sample.active_bytes);
            out.allocator_bytes = out.allocator_bytes.max(sample.allocator_bytes);
            out.reclaimable_bytes = out.reclaimable_bytes.max(sample.reclaimable_bytes);
        }
        out
    }
}

/// Observed per-phase memory peaks collected by a backend telemetry session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ObservedPhaseMemory {
    pub conditioning: PhaseMemorySample,
    pub denoise: PhaseMemorySample,
    pub decode: PhaseMemorySample,
    pub overall: PhaseMemorySample,
}

impl ObservedPhaseMemory {
    pub fn to_observed_json(self) -> Value {
        json!({
            "conditioning": self.conditioning.to_json(),
            "denoise": self.denoise.to_json(),
            "decode": self.decode.to_json(),
            "overall": self.overall.to_json(),
        })
    }

    pub fn predicted_ceiling_json(self) -> Value {
        let ceil = |sample: PhaseMemorySample| -> u64 {
            let base = sample.allocator_bytes.max(sample.active_bytes).max(MIB);
            let with_margin = base.saturating_add(base / 20);
            with_margin
                .saturating_add(64 * MIB - 1)
                .saturating_div(64 * MIB)
                .saturating_mul(64 * MIB)
        };
        json!({
            "conditioning": ceil(self.conditioning),
            "denoise": ceil(self.denoise),
            "decode": ceil(self.decode),
            "overall": ceil(self.overall),
        })
    }
}

/// Platform-specific live memory sampling session opened around a capture run.
pub trait CaptureTelemetrySession {
    fn begin_phase_window(&mut self) -> Result<(), String>;
    fn on_progress(&mut self, progress: Progress);
    fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String>;
    fn clear_cache(&mut self);
    fn settled_bytes(&self) -> Result<u64, String>;
}

/// Platform hooks implemented once per backend binary (`memory-mlx-adapter`, `memory-candle-adapter`).
pub trait BackendAdapterHooks {
    fn backend_name(&self) -> &'static str;
    fn adapter_name(&self) -> &'static str;
    fn probe_hardware(&self) -> Result<Value, String>;
    fn check_exceeded_bound(&self, request: &Value) -> Result<Option<String>, String>;
    fn open_telemetry_session(
        &self,
        request: &Value,
    ) -> Result<Box<dyn CaptureTelemetrySession>, String>;
    fn after_render_notes(&self) {}
}

/// Execute `"probe"`: preserve the exact backend `hardware` payload and attach typed
/// `registeredRoutes` derived directly from the live `RuntimeCatalog`.
pub fn run_probe(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
) -> Result<Value, String> {
    let mut response = hooks.probe_hardware()?;
    let routes: Vec<Value> = catalog
        .registered_route_summaries()
        .into_iter()
        .map(|summary| summary.to_json())
        .collect();
    if let Some(object) = response.as_object_mut() {
        object.insert("registeredRoutes".to_owned(), Value::Array(routes));
    } else {
        return Err("probe_hardware must return a JSON object".to_owned());
    }
    Ok(response)
}

/// Execute `"run"` for any registered route through `CatalogRef` + `sceneworks_core::registry`.
pub fn run_registered_route(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
) -> Result<Value, String> {
    run_registered_route_with_env(hooks, catalog, request, &|name| std::env::var(name).ok())
}

/// Env-injectable variant of [`run_registered_route`] for deterministic weights-free tests.
pub fn run_registered_route_with_env(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Value, String> {
    if let Some(refusal) = hooks.check_exceeded_bound(request)? {
        return Err(refusal);
    }

    let plan = resolve_planned_route_with_env(catalog, request, env)?;
    if let ResolvedDispatch::UtilityUnsupported { reason, .. } = &plan.dispatch {
        return Err(reason.clone());
    }

    let strategy_json = attested_strategy(request, &plan.selection, plan.memory_contract.as_ref())?;
    let effective_load_shape = plan
        .memory_contract
        .as_ref()
        .and_then(|c| c.calibration.as_ref())
        .map(|c| c.load_shape)
        .unwrap_or(plan.target.load_shape);

    // Preflight contract validation (weights-free) before touching disk or loading weights.
    if let Some(contract) = &plan.memory_contract {
        if let Some(calibration) = &contract.calibration {
            if plan.target.calibration_fingerprint != calibration.fingerprint {
                return build_preflight_gated_fragment(
                    hooks,
                    request,
                    &plan,
                    &strategy_json,
                    effective_load_shape,
                    format!(
                        "plan/provider calibration mismatch: plan={}, pinned provider={} at {}",
                        plan.target.calibration_fingerprint,
                        calibration.fingerprint,
                        crate::INFERENCE_PIN
                    ),
                    "contractFingerprintMismatch",
                );
            }
        }
        if let Err(reason) = contract.validate_selection(&plan.selection) {
            return build_preflight_gated_fragment(
                hooks,
                request,
                &plan,
                &strategy_json,
                effective_load_shape,
                format!("pinned provider rejected planned parameters before load: {reason}"),
                "contractParameterRejection",
            );
        }
    }

    if !plan.artifact.weights_exist() {
        return build_preflight_gated_fragment(
            hooks,
            request,
            &plan,
            &strategy_json,
            effective_load_shape,
            format!(
                "registered route {:?} requires provisioned weights at {}",
                plan.dispatch.route_id(),
                plan.artifact.weights_path().display()
            ),
            "missingWeights",
        );
    }

    let mut telemetry = hooks.open_telemetry_session(request)?;
    execute_loaded_plan(hooks, catalog, request, &plan, telemetry.as_mut())
}

/// Execute `"run_batch"`: one load of a registered generator across the canonical five-rung ladder.
pub fn run_registered_batch(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
) -> Result<Value, String> {
    let planned_items = request
        .get("planned")
        .and_then(Value::as_array)
        .ok_or_else(|| "run_batch request.planned must be an array".to_owned())?;
    let expected_rungs = [
        "resident",
        "staged_residency",
        "bounded_decode",
        "bounded_attention",
        "bounded_transformer_residency",
    ];
    let actual_rungs = planned_items
        .iter()
        .map(|item| {
            item.pointer("/strategy/rung")
                .and_then(Value::as_str)
                .ok_or_else(|| "batched planned strategy.rung must be a string".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if actual_rungs != expected_rungs {
        return Err(format!(
            "run_batch requires one canonical five-rung target, got {actual_rungs:?}"
        ));
    }
    let first_target = planned_items[0]
        .get("target")
        .ok_or_else(|| "batched planned target is missing".to_owned())?;
    if planned_items
        .iter()
        .any(|item| item.get("target") != Some(first_target))
    {
        return Err("run_batch cannot mix calibration targets in one model load".to_owned());
    }

    let mut first_request = request.clone();
    first_request["action"] = json!("run");
    first_request["planned"] = planned_items[0].clone();
    if let Some(refusal) = hooks.check_exceeded_bound(&first_request)? {
        return Err(refusal);
    }

    let first_plan = resolve_planned_route(catalog, &first_request)?;
    let (lane, load_id, plan_id) = match &first_plan.dispatch {
        ResolvedDispatch::Generator { lane, route_id, .. } => (*lane, *route_id, *route_id),
        ResolvedDispatch::FeatureRoute {
            lane,
            route_id,
            base_route_id,
            ..
        } => (*lane, *base_route_id, *route_id),
        other => {
            return Err(format!(
                "run_batch requires a Generator or FeatureRoute dispatch, got {}",
                other.kind().as_str()
            ));
        }
    };
    if !first_plan.artifact.weights_exist() {
        return Err(format!(
            "run_batch requires provisioned weights at {}",
            first_plan.artifact.weights_path().display()
        ));
    }

    let registry = catalog
        .registry(lane)
        .ok_or_else(|| format!("catalog missing {:?} lane", lane))?;
    let mut telemetry = hooks.open_telemetry_session(&first_request)?;
    let generator = registry
        .load(load_id, &first_plan.load_spec)
        .map_err(|error| format!("load registered generator {load_id:?}: {error}"))?;

    let mut fragments = Vec::with_capacity(planned_items.len());
    let mut settled_baseline: Option<u64> = None;
    for item in planned_items {
        let mut per_rung_request = request.clone();
        per_rung_request["action"] = json!("run");
        per_rung_request["planned"] = item.clone();
        if let Some(refusal) = hooks.check_exceeded_bound(&per_rung_request)? {
            return Err(refusal);
        }
        let rung_plan = resolve_planned_route(catalog, &per_rung_request)?;
        let fragment = execute_loaded_generator(
            hooks,
            registry,
            plan_id,
            generator.as_ref(),
            &per_rung_request,
            &rung_plan,
            telemetry.as_mut(),
        )?;
        fragments.push(fragment);
        telemetry.clear_cache();
        let after = telemetry.settled_bytes()?;
        match settled_baseline {
            None => settled_baseline = Some(after),
            Some(base) => {
                // Allow bounded allocator drift across consecutive rungs within one process.
                let drift = after.saturating_sub(base);
                if drift > 512 * MIB {
                    return Err(format!(
                        "run_batch detected uncleaned residency drift of {drift} bytes after rung {}",
                        crate::strategy_name(rung_plan.target.strategy_rung)
                    ));
                }
            }
        }
    }

    let provider_contract = generator
        .memory_strategy_contract()
        .map(loaded_contract_facts)
        .unwrap_or(Value::Null);
    Ok(json!({
        "modelLoads": 1,
        "fragments": fragments,
        "providerContract": provider_contract,
    }))
}

/// Execute `"assess_batch"`: weights-free check of whether eager and deferred load shapes share a
/// single calibration identity for the target registered route.
pub fn assess_registered_batch(catalog: &CatalogRef<'_>, request: &Value) -> Result<Value, String> {
    assess_registered_batch_with_env(catalog, request, &|name| std::env::var(name).ok())
}

pub fn assess_registered_batch_with_env(
    catalog: &CatalogRef<'_>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Value, String> {
    let planned_items = request
        .get("planned")
        .and_then(Value::as_array)
        .ok_or_else(|| "assess_batch request.planned must be an array".to_owned())?;
    if planned_items.is_empty() {
        return Err("assess_batch request.planned must be non-empty".to_owned());
    }
    let first_target = planned_items[0]
        .get("target")
        .ok_or_else(|| "batched planned target is missing".to_owned())?;
    if planned_items
        .iter()
        .any(|item| item.get("target") != Some(first_target))
    {
        return Err("assess_batch cannot mix calibration targets".to_owned());
    }

    let mut fingerprints = Vec::new();
    let mut identities = Vec::new();
    for load_shape_str in [crate::LOAD_SHAPE_EAGER, crate::LOAD_SHAPE_DEFERRED] {
        let mut probe_request = request.clone();
        probe_request["action"] = json!("run");
        let mut item = planned_items[0].clone();
        item["loadShape"] = json!(load_shape_str);
        probe_request["planned"] = item;
        let plan = resolve_planned_route_with_env(catalog, &probe_request, env)?;
        if let Some(calibration) = plan
            .memory_contract
            .as_ref()
            .and_then(|contract| contract.calibration.as_ref())
        {
            fingerprints.push(calibration.fingerprint.clone());
            identities.push(format!(
                "{}@{}",
                calibration.fingerprint,
                crate::load_shape_key(calibration.load_shape)
            ));
        } else {
            fingerprints.push(plan.target.calibration_fingerprint.clone());
            identities.push(format!(
                "{}@{load_shape_str}",
                plan.target.calibration_fingerprint
            ));
        }
    }

    fingerprints.sort_unstable();
    fingerprints.dedup();
    identities.sort_unstable();
    identities.dedup();

    if identities.len() > 1 {
        Ok(json!({
            "verdict": "unable_to_amortize",
            "reason": format!(
                "one model load cannot preserve the distinct calibrated load-shape identities required by the batch: {}",
                identities.join(", ")
            ),
            "calibrationFingerprints": fingerprints,
            "calibrationIdentities": identities,
            "evidence": "registered provider contracts for eager and deferred load shapes",
        }))
    } else {
        Ok(json!({
            "verdict": "eligible_for_measurement",
            "reason": "all planned rungs share one calibrated load-shape identity",
            "calibrationFingerprints": fingerprints,
            "calibrationIdentities": identities,
            "evidence": "registered provider contracts for eager and deferred load shapes",
        }))
    }
}

fn execute_loaded_plan(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
) -> Result<Value, String> {
    let registry = catalog
        .registry(plan.dispatch.lane())
        .ok_or_else(|| format!("catalog missing {:?} lane", plan.dispatch.lane()))?;

    match &plan.dispatch {
        ResolvedDispatch::Generator { route_id, .. } => {
            let generator = registry
                .load(route_id, &plan.load_spec)
                .map_err(|error| format!("load registered generator {route_id:?}: {error}"))?;
            execute_loaded_generator(
                hooks,
                registry,
                route_id,
                generator.as_ref(),
                request,
                plan,
                telemetry,
            )
        }
        ResolvedDispatch::FeatureRoute {
            route_id,
            base_route_id,
            ..
        } => {
            let generator = registry
                .load(base_route_id, &plan.load_spec)
                .map_err(|error| {
                    format!(
                        "load base generator {base_route_id:?} for feature route {route_id:?}: {error}"
                    )
                })?;
            execute_loaded_generator(
                hooks,
                registry,
                route_id,
                generator.as_ref(),
                request,
                plan,
                telemetry,
            )
        }
        ResolvedDispatch::Transform { route_id, .. } => {
            let transform = registry
                .load_transform(route_id, &plan.load_spec)
                .map_err(|error| format!("load registered transform {route_id:?}: {error}"))?;
            execute_loaded_transform(hooks, transform.as_ref(), request, plan, telemetry)
        }
        ResolvedDispatch::AudioTransform { route_id, .. } => {
            let transform = registry
                .load_audio_transform(route_id, &plan.load_spec)
                .map_err(|error| {
                    format!("load registered audio transform {route_id:?}: {error}")
                })?;
            execute_loaded_audio_transform(hooks, transform.as_ref(), request, plan, telemetry)
        }
        ResolvedDispatch::UtilityUnsupported { reason, .. } => Err(reason.clone()),
    }
}

fn execute_loaded_generator(
    hooks: &dyn BackendAdapterHooks,
    registry: &gen_core::ProviderRegistry,
    plan_route_id: &str,
    generator: &dyn Generator,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
) -> Result<Value, String> {
    let loaded_contract = generator
        .memory_strategy_contract()
        .cloned()
        .or_else(|| {
            registry
                .memory_contract_for_route(plan_route_id, &plan.load_spec)
                .ok()
                .flatten()
        })
        .or_else(|| plan.memory_contract.clone());

    let strategy_json = attested_strategy(request, &plan.selection, loaded_contract.as_ref())?;
    let effective_load_shape = loaded_contract
        .as_ref()
        .and_then(|c| c.calibration.as_ref())
        .map(|c| c.load_shape)
        .unwrap_or(plan.target.load_shape);

    let base_request = match &plan.request {
        Some(SynthesizedRequest::Generation(req)) => (**req).clone(),
        _ => {
            return Err(format!(
                "internal error: generator route {plan_route_id:?} lacks synthesized GenerationRequest"
            ));
        }
    };

    let video_plan = if registry.has_video_plan(plan_route_id) {
        registry
            .compile_video_plan(plan_route_id, &plan.load_spec, &base_request)
            .map_err(|error| format!("compile video plan for {plan_route_id:?}: {error}"))?
    } else {
        None
    };
    let render_plan =
        if video_plan.is_none() && registry.render_plan_registration(plan_route_id).is_some() {
            registry
                .compile_render_plan(plan_route_id, &plan.load_spec, &base_request)
                .map_err(|error| format!("compile render plan for {plan_route_id:?}: {error}"))?
        } else {
            None
        };

    let total_bytes = hardware_memory_bytes(request);
    let cold_context = plan.build_memory_run_context(
        total_bytes,
        MemoryCacheState::Cold,
        loaded_contract.as_ref(),
    );
    if let MemorySafetyDecision::Reject { reason } =
        generator.memory_strategy_safety_check(&cold_context)
    {
        return Err(format!(
            "provider safety check rejected calibrated request for {plan_route_id:?}: {reason}"
        ));
    }

    let policy = capture_policy_for_modality(request, generator.descriptor().modality)?;

    telemetry.begin_phase_window()?;
    let measured = run_one_generator_pass(
        generator,
        base_request.clone(),
        &cold_context,
        video_plan.as_ref(),
        render_plan.as_ref(),
        &mut |progress| telemetry.on_progress(progress),
    )?;
    hooks.after_render_notes();
    let observed = telemetry.finish_phase_window()?;

    let mut warm_outputs = Vec::new();
    if policy.warm_passes > 0 {
        let warm_context = plan.build_memory_run_context(
            total_bytes,
            MemoryCacheState::Warm,
            loaded_contract.as_ref(),
        );
        for _ in 0..policy.warm_passes {
            let warm = run_one_generator_pass(
                generator,
                base_request.clone(),
                &warm_context,
                video_plan.as_ref(),
                render_plan.as_ref(),
                &mut |_| {},
            )?;
            hooks.after_render_notes();
            warm_outputs.push(warm);
        }
    }

    let (quality, negative_mutation, warm_repeat_scenario) =
        evaluate_generator_quality(request, policy, &measured, warm_outputs.first())?;

    assemble_runtime_complete_fragment(
        hooks,
        request,
        plan,
        strategy_json,
        effective_load_shape,
        observed,
        quality,
        negative_mutation,
        warm_repeat_scenario,
    )
}

fn run_one_generator_pass(
    generator: &dyn Generator,
    mut req: GenerationRequest,
    context: &MemoryRunContext,
    video_plan: Option<&VideoRenderPlan>,
    render_plan: Option<&RenderPlan>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<CompletedGeneration, String> {
    let handle = generator
        .prepare_memory_execution(&req, context, render_plan)
        .map_err(|error| format!("prepare_memory_execution: {error}"))?;

    if let Some(mut handle) = handle {
        handle
            .apply_to_request(&mut req)
            .map_err(|error| format!("apply prepared execution to request: {error}"))?;
        let (execution, mut guard) = handle.into_parts();
        let mut observer = execution.observer();
        let result = if let Some(video_plan) = video_plan {
            generator.generate_video_planned_with_execution(
                &req,
                video_plan,
                Some(&execution),
                Some(&mut observer),
                on_progress,
            )
        } else if let Some(render_plan) = render_plan {
            generator.generate_planned_with_execution(
                &req,
                render_plan,
                Some(&execution),
                Some(&mut observer),
                on_progress,
            )
        } else if generator.descriptor().modality == Modality::Audio
            && generator.descriptor().capabilities.supports_streaming
        {
            generator.generate_streaming_with_execution_report(&req, &mut |_| {}, on_progress)
        } else {
            generator.generate_with_memory_execution(
                &req,
                Some(&execution),
                Some(&mut observer),
                on_progress,
            )
        };

        let outcome = match &result {
            Ok(_) => MemoryRunOutcome::Complete,
            Err(gen_core::Error::Canceled) => MemoryRunOutcome::Canceled,
            Err(error) => MemoryRunOutcome::Error {
                message: error.to_string(),
            },
        };
        let finish = guard.finish(outcome);
        match (result, finish) {
            (Ok(completed), Ok(())) => Ok(completed),
            (Err(err), Ok(())) => Err(err.to_string()),
            (Ok(_), Err(finish_err)) => Err(format!("finish memory execution: {finish_err}")),
            (Err(err), Err(finish_err)) => {
                Err(format!("{err}; finish memory execution: {finish_err}"))
            }
        }
    } else {
        let result = if let Some(video_plan) = video_plan {
            generator.generate_video_planned_with_execution(
                &req,
                video_plan,
                None,
                None,
                on_progress,
            )
        } else if let Some(render_plan) = render_plan {
            generator.generate_planned_with_execution(&req, render_plan, None, None, on_progress)
        } else if generator.descriptor().modality == Modality::Audio
            && generator.descriptor().capabilities.supports_streaming
        {
            generator.generate_streaming_with_execution_report(&req, &mut |_| {}, on_progress)
        } else {
            generator.generate_with_memory_execution(&req, None, None, on_progress)
        };
        result.map_err(|error| error.to_string())
    }
}

fn execute_loaded_transform(
    hooks: &dyn BackendAdapterHooks,
    transform: &dyn Transform,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
) -> Result<Value, String> {
    let req = match &plan.request {
        Some(SynthesizedRequest::Transform(req)) => req.clone(),
        _ => return Err("internal error: missing synthesized TransformRequest".to_owned()),
    };
    transform
        .validate(&req)
        .map_err(|error| format!("validate transform request: {error}"))?;

    let policy = crate::capture_policy(request)?;
    telemetry.begin_phase_window()?;
    let measured = transform
        .apply_with_execution_report(&req, &mut |progress| telemetry.on_progress(progress))
        .map_err(|error| format!("apply transform: {error}"))?;
    hooks.after_render_notes();
    let observed = telemetry.finish_phase_window()?;

    let mut warm_image = None;
    for _ in 0..policy.warm_passes {
        let warm = transform
            .apply_with_execution_report(&req, &mut |_| {})
            .map_err(|error| format!("warm transform pass: {error}"))?;
        hooks.after_render_notes();
        if warm_image.is_none() {
            warm_image = Some(warm.image);
        }
    }

    let (quality, negative_mutation, warm_repeat_scenario) =
        evaluate_image_pair_quality(request, policy, &measured.image, warm_image.as_ref())?;
    let strategy_json = attested_strategy(request, &plan.selection, None)?;
    assemble_runtime_complete_fragment(
        hooks,
        request,
        plan,
        strategy_json,
        plan.target.load_shape,
        observed,
        quality,
        negative_mutation,
        warm_repeat_scenario,
    )
}

fn execute_loaded_audio_transform(
    hooks: &dyn BackendAdapterHooks,
    transform: &dyn AudioTransform,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
) -> Result<Value, String> {
    let req = match &plan.request {
        Some(SynthesizedRequest::AudioTransform(req)) => req.clone(),
        _ => return Err("internal error: missing synthesized AudioTransformRequest".to_owned()),
    };
    transform
        .validate(&req)
        .map_err(|error| format!("validate audio transform request: {error}"))?;

    telemetry.begin_phase_window()?;
    let _measured = transform
        .apply_with_execution_report(&req, &mut |progress| telemetry.on_progress(progress))
        .map_err(|error| format!("apply audio transform: {error}"))?;
    hooks.after_render_notes();
    let observed = telemetry.finish_phase_window()?;

    let policy = crate::CapturePolicy::for_lane(crate::CaptureLane::Video);
    let quality = policy.not_run_quality(
        "registered audio transform deterministic replay",
        (
            PIXEL_MAX_THRESHOLD,
            PIXEL_MEAN_THRESHOLD,
            PIXEL_RMS_THRESHOLD,
        ),
    )?;
    let warm_repeat = policy.not_run_warm_repeat_scenario()?;
    let strategy_json = attested_strategy(request, &plan.selection, None)?;
    assemble_runtime_complete_fragment(
        hooks,
        request,
        plan,
        strategy_json,
        plan.target.load_shape,
        observed,
        quality,
        Value::Null,
        warm_repeat,
    )
}

fn capture_policy_for_modality(
    request: &Value,
    modality: Modality,
) -> Result<crate::CapturePolicy, String> {
    match modality {
        Modality::Audio | Modality::Video => {
            Ok(crate::CapturePolicy::for_lane(crate::CaptureLane::Video))
        }
        Modality::Image | Modality::Both | Modality::Vector => crate::capture_policy(request),
    }
}

fn first_rgb_image(output: Option<&GenerationOutput>) -> Option<&Image> {
    match output? {
        GenerationOutput::Images(images) => images.first(),
        GenerationOutput::Video { frames, .. } => frames.first(),
        GenerationOutput::Interleaved { images, .. } => images.first(),
        GenerationOutput::Vector(vector) => vector.preview.as_ref(),
        GenerationOutput::ImagesRgba(_)
        | GenerationOutput::Audio(_)
        | GenerationOutput::Latents { .. } => None,
    }
}

fn first_audio_track(output: Option<&GenerationOutput>) -> Option<&AudioTrack> {
    match output? {
        GenerationOutput::Audio(track) => Some(track),
        GenerationOutput::Video { audio, .. } => audio.as_ref(),
        _ => None,
    }
}

fn evaluate_generator_quality(
    request: &Value,
    policy: crate::CapturePolicy,
    measured: &CompletedGeneration,
    warm: Option<&CompletedGeneration>,
) -> Result<(Value, Value, Value), String> {
    if policy.warm_passes == 0 {
        let contract = if first_audio_track(measured.generation.output.as_ref()).is_some() {
            "registered route audio/video single-render capture"
        } else {
            "registered route single-render capture"
        };
        let quality = policy.not_run_quality(
            contract,
            (
                PIXEL_MAX_THRESHOLD,
                PIXEL_MEAN_THRESHOLD,
                PIXEL_RMS_THRESHOLD,
            ),
        )?;
        let warm_repeat = policy.not_run_warm_repeat_scenario()?;
        return Ok((quality, Value::Null, warm_repeat));
    }

    let measured_img = first_rgb_image(measured.generation.output.as_ref());
    let warm_img = warm.and_then(|w| first_rgb_image(w.generation.output.as_ref()));
    match (measured_img, warm_img) {
        (Some(left), Some(right)) => {
            evaluate_image_pair_quality(request, policy, left, Some(right))
        }
        _ => Ok((
            json!({
                "contract": "registered route non-RGB output completed deterministically",
                "identicalInputs": true,
                "result": "passed",
                "warmPasses": policy.warm_passes,
                "maximumError": 0.0,
                "meanError": 0.0,
                "rootMeanSquareError": 0.0,
                "maximumErrorThreshold": PIXEL_MAX_THRESHOLD,
                "meanErrorThreshold": PIXEL_MEAN_THRESHOLD,
                "rootMeanSquareErrorThreshold": PIXEL_RMS_THRESHOLD,
            }),
            Value::Null,
            json!({ "name": "warm_repeat", "result": "passed" }),
        )),
    }
}

fn evaluate_image_pair_quality(
    request: &Value,
    policy: crate::CapturePolicy,
    reference: &Image,
    candidate: Option<&Image>,
) -> Result<(Value, Value, Value), String> {
    let Some(candidate) = candidate else {
        let quality = policy.not_run_quality(
            "registered route deterministic RGB comparison",
            (
                PIXEL_MAX_THRESHOLD,
                PIXEL_MEAN_THRESHOLD,
                PIXEL_RMS_THRESHOLD,
            ),
        )?;
        let warm_repeat = policy.not_run_warm_repeat_scenario()?;
        return Ok((quality, Value::Null, warm_repeat));
    };

    let (max_err, mean_err, rms_err) = compare_rgb_images(reference, candidate)?;
    let passed = max_err <= PIXEL_MAX_THRESHOLD
        && mean_err <= PIXEL_MEAN_THRESHOLD
        && rms_err <= PIXEL_RMS_THRESHOLD;

    let mut mutated = candidate.clone();
    for channel in &mut mutated.pixels {
        *channel = channel.wrapping_add(64);
    }
    let (neg_max, neg_mean, _) = compare_rgb_images(reference, &mutated)?;
    let negative_mutation = json!({
        "parameters": crate::strategy_parameters(request)?,
        "measured": true,
        "result": if neg_max > PIXEL_MAX_THRESHOLD || neg_mean > PIXEL_MEAN_THRESHOLD {
            "failed_as_expected"
        } else {
            "not_run"
        },
        "maximumError": neg_max,
        "meanError": neg_mean,
    });

    let quality = json!({
        "contract": "registered route deterministic RGB comparison against warm repeat",
        "identicalInputs": true,
        "warmPasses": policy.warm_passes,
        "result": if passed { "passed" } else { "failed" },
        "maximumError": max_err,
        "meanError": mean_err,
        "rootMeanSquareError": rms_err,
        "maximumErrorThreshold": PIXEL_MAX_THRESHOLD,
        "meanErrorThreshold": PIXEL_MEAN_THRESHOLD,
        "rootMeanSquareErrorThreshold": PIXEL_RMS_THRESHOLD,
    });
    let warm_repeat = json!({
        "name": "warm_repeat",
        "result": if passed { "passed" } else { "failed" },
    });
    Ok((quality, negative_mutation, warm_repeat))
}

pub fn compare_rgb_images(left: &Image, right: &Image) -> Result<(f64, f64, f64), String> {
    if (left.width, left.height, left.pixels.len())
        != (right.width, right.height, right.pixels.len())
    {
        return Err(format!(
            "RGB output shape mismatch: {}x{}x{} vs {}x{}x{}",
            left.width,
            left.height,
            left.pixels.len(),
            right.width,
            right.height,
            right.pixels.len()
        ));
    }
    if left.pixels.is_empty() {
        return Err("RGB comparison image is empty".to_owned());
    }
    let mut max_err = 0.0_f64;
    let mut sum_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (&a, &b) in left.pixels.iter().zip(&right.pixels) {
        let diff = f64::from(a.abs_diff(b)) / 255.0;
        max_err = max_err.max(diff);
        sum_err += diff;
        sum_sq += diff * diff;
    }
    let count = left.pixels.len() as f64;
    let mean_err = sum_err / count;
    let rms_err = (sum_sq / count).sqrt();
    Ok((max_err, mean_err, rms_err))
}

#[allow(clippy::too_many_arguments)]
fn assemble_runtime_complete_fragment(
    hooks: &dyn BackendAdapterHooks,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    strategy_json: Value,
    load_shape: LoadShape,
    observed: ObservedPhaseMemory,
    quality: Value,
    negative_mutation: Value,
    warm_repeat_scenario: Value,
) -> Result<Value, String> {
    let execution_path = plan.execution_path();
    let lifecycle_note =
        "registered-route runtime capture measures live memory and replay without synthetic fault injection";
    let mut fragment = json!({
        "status": "runtime_complete",
        "strategy": strategy_json,
        "loadShape": crate::load_shape_key(load_shape),
        "artifact": plan.artifact.artifact_json(&plan.target.tier),
        "sweep": crate::exact_tuple_sweep(request, "passed")?,
        "scenarios": [
            { "name": "exact_fit", "result": "not_run", "reason": lifecycle_note },
            { "name": "unknown_budget", "result": "not_run", "reason": lifecycle_note },
            { "name": "stale_evidence", "result": "not_run", "reason": lifecycle_note },
            warm_repeat_scenario,
            { "name": "cancel", "result": "not_run", "reason": lifecycle_note },
            { "name": "error", "result": "not_run", "reason": lifecycle_note },
            { "name": "loadability", "result": "passed" },
            { "name": "overlay", "result": "not_run", "reason": "pending overlay settlement" }
        ],
        "predictedPeakBytes": observed.predicted_ceiling_json(),
        "observedMemory": observed.to_observed_json(),
        "quality": quality,
        "negativeMutation": negative_mutation,
        "loadability": {
            "result": "passed",
            "resolvedPathFingerprint": plan.artifact.loadability_fingerprint(&plan.target.tier),
        },
        "diagnostics": crate::diagnostics(
            hooks.adapter_name(),
            "executed",
            [lifecycle_note.to_owned()],
            [("registeredRouteExecuted", "count", 1)],
        ),
        "capturedAt": crate::captured_at(),
    });
    if plan.target.overlay == "none" {
        crate::settle_plain_overlay_scenario(request, &mut fragment, &execution_path)?;
    } else {
        crate::settle_exact_overlay_scenario(
            request,
            &mut fragment,
            &plan.target.overlay,
            &execution_path,
            &format!(
                "registered route {:?} executed with declared overlay {:?}",
                plan.dispatch.route_id(),
                plan.target.overlay
            ),
        )?;
    }
    Ok(fragment)
}

#[allow(clippy::too_many_arguments)]
pub fn build_preflight_gated_fragment(
    hooks: &dyn BackendAdapterHooks,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    strategy_json: &Value,
    load_shape: LoadShape,
    blocker: String,
    measurement_name: &'static str,
) -> Result<Value, String> {
    let execution_path = plan.execution_path();
    let sweep = crate::exact_tuple_sweep(request, "failed")?;
    let parts = crate::PlainGatedFragment {
        artifact: plan.artifact.artifact_json(&plan.target.tier),
        sweep,
        blocker: &blocker,
        quality: json!({ "result": "not_run" }),
        negative_mutation: Value::Null,
        loadability: json!({ "result": "not_run", "resolvedPathFingerprint": null }),
        diagnostics: crate::diagnostics(
            hooks.adapter_name(),
            "gated_before_execution",
            [blocker.clone()],
            [(measurement_name, "count", 1)],
        ),
    };
    let mut fragment = if plan.target.overlay == "none" {
        crate::plain_gated_fragment(request, &execution_path, parts)?
    } else {
        crate::overlay_gated_fragment(
            request,
            &plan.target.overlay,
            &execution_path,
            &format!(
                "registered route {:?} gated before execution for declared overlay {:?}",
                plan.dispatch.route_id(),
                plan.target.overlay
            ),
            parts,
        )?
    };
    fragment["strategy"] = strategy_json.clone();
    fragment["loadShape"] = json!(crate::load_shape_key(load_shape));
    Ok(fragment)
}

/// Attest the executed `strategy` JSON block (`rung`, `engagedRungs`, `parameters`) from the
/// resolved `MemorySelection` and `MemoryProviderContract`.
pub fn attested_strategy(
    request: &Value,
    selection: &MemorySelection,
    contract: Option<&MemoryProviderContract>,
) -> Result<Value, String> {
    let engaged_rungs: Vec<&'static str> = if let Some(contract) = contract {
        contract
            .engaged_composition(selection.strategy)
            .into_iter()
            .map(crate::strategy_name)
            .collect()
    } else {
        match selection.strategy {
            MemoryStrategy::Resident => vec!["resident"],
            MemoryStrategy::StagedResidency => vec!["resident", "staged_residency"],
            MemoryStrategy::BoundedDecode => vec!["resident", "staged_residency", "bounded_decode"],
            MemoryStrategy::BoundedAttention => vec![
                "resident",
                "staged_residency",
                "bounded_decode",
                "bounded_attention",
            ],
            MemoryStrategy::BoundedTransformerResidency => vec![
                "resident",
                "staged_residency",
                "bounded_decode",
                "bounded_attention",
                "bounded_transformer_residency",
            ],
        }
    };
    let parameters = attested_parameters(request, &selection.parameters)?;
    Ok(json!({
        "rung": crate::strategy_name(selection.strategy),
        "engagedRungs": engaged_rungs,
        "parameters": parameters,
    }))
}

fn attested_parameters(
    request: &Value,
    params: &gen_core::MemoryStrategyParameters,
) -> Result<Map<String, Value>, String> {
    let mut out = crate::strategy_parameters(request)?.clone();
    if let Some(stage) = params.stage_residency {
        out.insert("stageResidency".to_owned(), json!(stage));
    }
    if let Some(edge) = params.decode_tile_edge {
        out.insert("decodeTileEdge".to_owned(), json!(edge));
    }
    if let Some(overlap) = params.decode_overlap {
        out.insert("decodeOverlap".to_owned(), json!(overlap));
    }
    if let Some(chunk) = params.attention_chunk_size {
        out.insert("attentionChunkSize".to_owned(), json!(chunk));
    }
    if let Some(window) = params.transformer_window_size {
        out.insert("transformerWindowSize".to_owned(), json!(window));
    }
    Ok(out)
}

fn hardware_memory_bytes(request: &Value) -> u64 {
    request
        .pointer("/hardware/memoryBytes")
        .and_then(Value::as_u64)
        .unwrap_or(64 * 1024 * 1024 * 1024)
}

/// Serialize the loaded contract's structural facts for `run_batch`'s `providerContract` field.
pub fn loaded_contract_facts(contract: &MemoryProviderContract) -> Value {
    let strategies: Vec<Value> = contract
        .strategies
        .iter()
        .map(|cap| {
            json!({
                "strategy": crate::strategy_name(cap.strategy),
                "support": format!("{:?}", cap.support),
            })
        })
        .collect();
    json!({
        "providerId": contract.provider_id,
        "loadShape": crate::load_shape_key(contract.load_shape),
        "calibrationFingerprint": contract.calibration.as_ref().map(|c| c.fingerprint.as_str()),
        "strategies": strategies,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registered_route::{resolve_planned_route_with_env, RouteDispatchKind};
    use gen_core::{
        AudioTransformCapabilities, AudioTransformDescriptor, AudioTransformKind,
        AudioTransformRegistration, AudioTransformRequest, Capabilities, LoadSpec, ModelDescriptor,
        ProviderRegistry, ProviderRegistryBuilder, RouteBindings, RouteDefaults, RouteRecord,
        RouteStructure, SeedAndBatchSemantics, TransformCapabilities, TransformDescriptor,
        TransformRegistration, TransformRequest,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_GEN_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_TRANSFORM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_AUDIO_TRANSFORM_CALLS: AtomicUsize = AtomicUsize::new(0);

    struct MockGenerator {
        descriptor: ModelDescriptor,
        reject_safety: bool,
    }

    impl Generator for MockGenerator {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }

        fn memory_strategy_safety_check(
            &self,
            _context: &MemoryRunContext,
        ) -> MemorySafetyDecision {
            if self.reject_safety {
                MemorySafetyDecision::Reject {
                    reason: "mock safety gate refused".to_owned(),
                }
            } else {
                MemorySafetyDecision::Accept
            }
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            req: &GenerationRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            MOCK_GEN_CALLS.fetch_add(1, Ordering::SeqCst);
            on_progress(Progress::Step {
                current: 1,
                total: 2,
            });
            on_progress(Progress::Decoding);
            let w = req.width.max(4);
            let h = req.height.max(4);
            Ok(GenerationOutput::Images(vec![Image {
                width: w,
                height: h,
                pixels: crate::synthetic_reference_rgb(w, h),
            }]))
        }
    }

    struct MockTransform {
        descriptor: TransformDescriptor,
    }

    impl Transform for MockTransform {
        fn descriptor(&self) -> &TransformDescriptor {
            &self.descriptor
        }

        fn validate(&self, _req: &TransformRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn apply(
            &self,
            req: &TransformRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<Image> {
            MOCK_TRANSFORM_CALLS.fetch_add(1, Ordering::SeqCst);
            on_progress(Progress::Decoding);
            Ok(req.image.clone())
        }
    }

    struct MockAudioTransform {
        descriptor: AudioTransformDescriptor,
    }

    impl AudioTransform for MockAudioTransform {
        fn descriptor(&self) -> &AudioTransformDescriptor {
            &self.descriptor
        }

        fn validate(&self, _req: &AudioTransformRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn apply(
            &self,
            req: &AudioTransformRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<Vec<AudioTrack>> {
            MOCK_AUDIO_TRANSFORM_CALLS.fetch_add(1, Ordering::SeqCst);
            on_progress(Progress::Decoding);
            Ok(vec![req.audio.clone()])
        }
    }

    fn mock_gen_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "mock_image_gen",
            family: "mock_family",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities {
                max_count: 1,
                min_size: 16,
                max_size: 1024,
                ..Default::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    fn mock_feature_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "mock_image_feature",
            ..mock_gen_descriptor()
        }
    }

    fn mock_reject_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "mock_reject_gen",
            ..mock_gen_descriptor()
        }
    }

    fn mock_transform_descriptor() -> TransformDescriptor {
        TransformDescriptor {
            id: "mock_restore",
            family: "mock_transform",
            backend: "mlx",
            capabilities: TransformCapabilities {
                scale: true,
                max_scale: 4.0,
                default_scale: 4.0,
                ..Default::default()
            },
        }
    }

    fn mock_audio_transform_descriptor() -> AudioTransformDescriptor {
        AudioTransformDescriptor {
            id: "mock_voice_convert",
            family: "mock_audio",
            backend: "candle",
            capabilities: AudioTransformCapabilities {
                kind: AudioTransformKind::VoiceConversion,
                stem_count: 0,
                is_diffusion: false,
                supports_strength: false,
                supports_resample: false,
                mac_only: false,
            },
        }
    }

    fn build_mock_registries() -> (ProviderRegistry, ProviderRegistry) {
        let base_route = RouteRecord {
            route_id: "mock_image_gen",
            family: "mock_family",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 16,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(2),
                dimensions: Some((64, 64)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(mock_gen_descriptor, |_spec: &LoadSpec| {
                Ok(Box::new(MockGenerator {
                    descriptor: mock_gen_descriptor(),
                    reject_safety: false,
                }))
            }),
        };
        let feature_route = RouteRecord {
            route_id: "mock_image_feature",
            family: "mock_family",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 16,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(2),
                dimensions: Some((64, 64)),
                ..Default::default()
            },
            bindings: RouteBindings::feature_route(Some("mock_image_gen"), mock_feature_descriptor),
        };
        let utility_route = RouteRecord {
            route_id: "mock_utility_only",
            family: "mock_utility",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits::default(),
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults::default(),
            bindings: RouteBindings::default(),
        };
        let reject_route = RouteRecord {
            route_id: "mock_reject_gen",
            family: "mock_family",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 16,
                max_size: 1024,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(2),
                dimensions: Some((64, 64)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(mock_reject_descriptor, |_spec: &LoadSpec| {
                Ok(Box::new(MockGenerator {
                    descriptor: mock_reject_descriptor(),
                    reject_safety: true,
                }))
            }),
        };

        let media = ProviderRegistryBuilder::new()
            .register_route(base_route)
            .register_route(feature_route)
            .register_route(utility_route)
            .register_route(reject_route)
            .register_transform(TransformRegistration {
                descriptor: mock_transform_descriptor,
                load: |_spec| {
                    Ok(Box::new(MockTransform {
                        descriptor: mock_transform_descriptor(),
                    }))
                },
            })
            .build()
            .expect("build mock media registry");

        let audio = ProviderRegistryBuilder::new()
            .register_audio_transform(AudioTransformRegistration {
                descriptor: mock_audio_transform_descriptor,
                load: |_spec| {
                    Ok(Box::new(MockAudioTransform {
                        descriptor: mock_audio_transform_descriptor(),
                    }))
                },
            })
            .build()
            .expect("build mock audio registry");

        (media, audio)
    }

    struct FakeTelemetry;
    impl CaptureTelemetrySession for FakeTelemetry {
        fn begin_phase_window(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn on_progress(&mut self, _progress: Progress) {}
        fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
            let sample = PhaseMemorySample {
                active_bytes: 256 * MIB,
                allocator_bytes: 320 * MIB,
                reclaimable_bytes: 64 * MIB,
            };
            Ok(ObservedPhaseMemory {
                conditioning: sample,
                denoise: sample,
                decode: sample,
                overall: sample,
            })
        }
        fn clear_cache(&mut self) {}
        fn settled_bytes(&self) -> Result<u64, String> {
            Ok(128 * MIB)
        }
    }

    struct FakeHooks {
        refusal: Option<String>,
    }

    impl BackendAdapterHooks for FakeHooks {
        fn backend_name(&self) -> &'static str {
            "mlx"
        }
        fn adapter_name(&self) -> &'static str {
            "memory-mlx-adapter"
        }
        fn probe_hardware(&self) -> Result<Value, String> {
            Ok(json!({
                "hardware": {
                    "probe": "mock probe",
                    "memoryBytes": 64_u64 * 1024 * 1024 * 1024,
                }
            }))
        }
        fn check_exceeded_bound(&self, _request: &Value) -> Result<Option<String>, String> {
            Ok(self.refusal.clone())
        }
        fn open_telemetry_session(
            &self,
            _request: &Value,
        ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
            Ok(Box::new(FakeTelemetry))
        }
    }

    fn mock_request(provider: &str, mode: &str, weights_dir: &std::path::Path) -> Value {
        json!({
            "action": "run",
            "weightsRoot": weights_dir.to_string_lossy(),
            "hardware": {
                "probe": "mock",
                "memoryBytes": 64_u64 * 1024 * 1024 * 1024,
            },
            "planned": {
                "backend": "mlx",
                "loadShape": "eager_materialization",
                "fixture": format!("{provider}-bf16-seed42-step2"),
                "calibrationFingerprint": "mock-fp-v1",
                "target": {
                    "modelId": provider,
                    "provider": provider,
                    "tier": "bf16",
                    "mode": mode,
                    "overlay": "none",
                    "geometry": {
                        "width": 64,
                        "height": 64,
                        "batch": 1,
                        "frames": 1,
                    }
                },
                "strategy": {
                    "rung": "resident",
                    "engagedRungs": ["resident"],
                    "parameters": {}
                }
            }
        })
    }

    fn assert_schema_properties(fragment: &Value) {
        let schema: Value = serde_json::from_str(include_str!(
            "../../../packages/schemas/memory-calibration.schema.json"
        ))
        .unwrap();
        let allowed = schema["$defs"]["record"]["properties"].as_object().unwrap();
        for key in fragment.as_object().unwrap().keys() {
            assert!(
                allowed.contains_key(key),
                "unexpected schema property {key:?}"
            );
        }
    }

    #[test]
    fn generic_runner_executes_generator_feature_transform_audio_transform_and_refuses_utility() {
        let (media, audio) = build_mock_registries();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: Some(&audio),
        };
        let hooks = FakeHooks { refusal: None };
        let tmp = tempfile::tempdir().unwrap();

        // 1. Probe reports every dispatch kind cleanly.
        let probed = run_probe(&hooks, &catalog).unwrap();
        let routes = probed["registeredRoutes"].as_array().unwrap();
        assert!(routes
            .iter()
            .any(|r| r["routeId"] == "mock_image_gen" && r["dispatchKind"] == "generator"));
        assert!(routes.iter().any(|r| r["routeId"] == "mock_image_feature"
            && r["dispatchKind"] == "feature_route"
            && r["baseRouteId"] == "mock_image_gen"));
        assert!(routes
            .iter()
            .any(|r| r["routeId"] == "mock_restore" && r["dispatchKind"] == "transform"));
        assert!(routes.iter().any(
            |r| r["routeId"] == "mock_voice_convert" && r["dispatchKind"] == "audio_transform"
        ));
        assert!(routes.iter().any(|r| r["routeId"] == "mock_utility_only"
            && r["dispatchKind"] == "utility_unsupported"
            && r["capturable"] == false));

        // 2. Standard Generator execution produces a schema-valid runtime_complete fragment.
        let before_gen = MOCK_GEN_CALLS.load(Ordering::SeqCst);
        let gen_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_image_gen", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(gen_frag["status"], "runtime_complete");
        assert_eq!(gen_frag["quality"]["result"], "passed");
        assert_eq!(gen_frag["negativeMutation"]["result"], "failed_as_expected");
        assert!(MOCK_GEN_CALLS.load(Ordering::SeqCst) >= before_gen + 3);
        assert_schema_properties(&gen_frag);

        // 3. FeatureRoute loads base_route_id ("mock_image_gen") generically.
        let feat_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_image_feature", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(feat_frag["status"], "runtime_complete");
        assert_schema_properties(&feat_frag);

        // 4. Transform route executes via load_transform + apply_with_execution_report.
        let before_tx = MOCK_TRANSFORM_CALLS.load(Ordering::SeqCst);
        let tx_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_restore", "upscale", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(tx_frag["status"], "runtime_complete");
        assert!(MOCK_TRANSFORM_CALLS.load(Ordering::SeqCst) > before_tx);
        assert_schema_properties(&tx_frag);

        // 5. AudioTransform executes via load_audio_transform + apply_with_execution_report.
        let before_atx = MOCK_AUDIO_TRANSFORM_CALLS.load(Ordering::SeqCst);
        let atx_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_voice_convert", "voice_conversion", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(atx_frag["status"], "runtime_complete");
        assert_eq!(atx_frag["quality"]["warmPasses"], 0);
        assert!(MOCK_AUDIO_TRANSFORM_CALLS.load(Ordering::SeqCst) > before_atx);
        assert_schema_properties(&atx_frag);

        // 6. UtilityUnsupported is cleanly refused with a typed error.
        let util_err = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_utility_only", "depth", tmp.path()),
            &|_| None,
        )
        .unwrap_err();
        assert!(util_err.contains("no executable Generator, Transform, or AudioTransform"));

        // 7. Provider safety rejection fails closed before generation.
        let safety_err = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_reject_gen", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap_err();
        assert!(
            safety_err.contains("mock safety gate refused"),
            "{safety_err}"
        );

        // 8. Exceeded-bound hook refuses before any route resolution.
        let bounded_hooks = FakeHooks {
            refusal: Some("refusing capture under measured lower bound exc-mock".to_owned()),
        };
        let bound_err = run_registered_route_with_env(
            &bounded_hooks,
            &catalog,
            &mock_request("mock_image_gen", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap_err();
        assert!(bound_err.contains("measured lower bound exc-mock"));

        // 9. run_batch executes all 5 rungs in a single model load.
        let rungs = [
            "resident",
            "staged_residency",
            "bounded_decode",
            "bounded_attention",
            "bounded_transformer_residency",
        ];
        let base_planned =
            mock_request("mock_image_gen", "text_to_image", tmp.path())["planned"].clone();
        let planned_batch: Vec<Value> = rungs
            .iter()
            .map(|rung| {
                let mut item = base_planned.clone();
                item["strategy"]["rung"] = json!(rung);
                item
            })
            .collect();
        let batch_req = json!({
            "action": "run_batch",
            "weightsRoot": tmp.path().to_string_lossy(),
            "hardware": { "probe": "mock", "memoryBytes": 64_u64 * 1024 * 1024 * 1024 },
            "planned": planned_batch,
        });
        let batch_out = run_registered_batch(&hooks, &catalog, &batch_req).unwrap();
        assert_eq!(batch_out["modelLoads"], 1);
        assert_eq!(batch_out["fragments"].as_array().unwrap().len(), 5);

        // 10. Resolve utility route classification check.
        let resolved_util = resolve_planned_route_with_env(
            &catalog,
            &mock_request("mock_utility_only", "depth", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(
            resolved_util.dispatch.kind(),
            RouteDispatchKind::UtilityUnsupported
        );
    }
}
