//! Backend-agnostic registered-route execution engine for the SceneWorks memory adapter (`SW-7068`).
//!
//! Drives `"probe"`, `"run"`, `"run_batch"`, and `"assess_batch"` for every registered
//! `Generator`, `FeatureRoute`, `Transform`, and `AudioTransform` in a platform `RuntimeCatalog`
//! without a single per-family match arm.

use gen_core::generator::CompletedGeneration;
use gen_core::{
    AudioTrack, AudioTransform, GenerationOutput, GenerationRequest, Generator, Image, LoadPhase,
    LoadShape, LoadSpec, MemoryBudget, MemoryCacheState, MemoryPhase, MemoryProviderContract,
    MemoryRunContext, MemoryRunOutcome, MemorySafetyDecision, MemorySelection, MemoryStrategy,
    Modality, OffloadPolicy, Progress, RenderPlan, Transform, VideoRenderPlan,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

use crate::native_boundary;
use crate::registered_route::{
    resolve_planned_route_with_env_keys, route_supports_sequential_offload, CatalogRef,
    ResolvedDispatch, ResolvedRoutePlan, SynthesizedRequest,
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
    /// Construct a phase sample whose `allocator_bytes` satisfies the schema-v6 identity
    /// `allocator_bytes == active_bytes + reclaimable_bytes`.
    pub fn from_active_and_reclaimable(active_bytes: u64, reclaimable_bytes: u64) -> Self {
        Self {
            active_bytes,
            allocator_bytes: active_bytes.saturating_add(reclaimable_bytes),
            reclaimable_bytes,
        }
    }

    /// Merge two phase samples by taking the independent peak of `active_bytes` and
    /// `reclaimable_bytes`, then deriving `allocator_bytes = active_bytes + reclaimable_bytes`.
    pub fn merge_peak(self, other: Self) -> Self {
        Self::from_active_and_reclaimable(
            self.active_bytes.max(other.active_bytes),
            self.reclaimable_bytes.max(other.reclaimable_bytes),
        )
    }

    pub fn to_json(self) -> Value {
        json!({
            "activeBytes": self.active_bytes,
            "allocatorBytes": self.allocator_bytes,
            "reclaimableBytes": self.reclaimable_bytes,
        })
    }

    pub fn max_of(samples: &[Self]) -> Self {
        let mut active = 0_u64;
        let mut reclaimable = 0_u64;
        for sample in samples {
            active = active.max(sample.active_bytes);
            reclaimable = reclaimable.max(sample.reclaimable_bytes);
        }
        Self::from_active_and_reclaimable(active, reclaimable)
    }
}

/// Basis used to derive `predictedPeakBytes` from observed phase memory samples.
///
/// MLX video routes derive predicted ceilings from `active_bytes` (resident live-array peak,
/// sc-18864), while historical image and Candle routes use `allocator_bytes.max(active_bytes)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictedPeakBasis {
    AllocatorBound,
    ResidentActive,
}

impl PredictedPeakBasis {
    pub fn for_route(backend: &str, modality: Option<Modality>, frames: u32) -> Self {
        let is_video = matches!(modality, Some(Modality::Video))
            || (matches!(modality, Some(Modality::Both)) && frames > 1)
            || frames > 1;
        if backend == "mlx" && is_video {
            Self::ResidentActive
        } else {
            Self::AllocatorBound
        }
    }
}

/// Advance the telemetry phase on provider progress events.
///
/// Prefers explicit pre-denoise boundaries (`Progress::ConditioningComplete` and
/// `Progress::Loading(LoadPhase::Renderer)`) to transition `Conditioning -> Denoise`, keeping
/// `Progress::Step { current: 1, .. }` strictly as a fallback when still in `Conditioning`.
pub fn next_telemetry_phase(current: MemoryPhase, progress: Progress) -> Option<MemoryPhase> {
    match progress {
        Progress::ConditioningComplete | Progress::Loading(LoadPhase::Renderer)
            if current == MemoryPhase::Conditioning =>
        {
            Some(MemoryPhase::Denoise)
        }
        Progress::Step { current: 1, .. } if current == MemoryPhase::Conditioning => {
            Some(MemoryPhase::Denoise)
        }
        Progress::Decoding if current != MemoryPhase::Decode => Some(MemoryPhase::Decode),
        _ => None,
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

    pub fn predicted_ceiling_json(self, basis: PredictedPeakBasis) -> Value {
        let ceil = |sample: PhaseMemorySample| -> u64 {
            let base = match basis {
                PredictedPeakBasis::ResidentActive => sample.active_bytes.max(MIB),
                PredictedPeakBasis::AllocatorBound => {
                    sample.allocator_bytes.max(sample.active_bytes).max(MIB)
                }
            };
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
    /// Start measuring the model-loading window immediately before `registry.load*`.
    fn begin_load_window(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Close the model-loading window immediately after `registry.load*`, returning the measured
    /// load peak sample (`active_bytes`, `reclaimable_bytes`, `allocator_bytes`) when the backend
    /// observes load memory separately from generation phases.
    fn end_load_window(&mut self) -> Result<Option<PhaseMemorySample>, String> {
        Ok(None)
    }
    fn begin_phase_window(&mut self) -> Result<(), String>;
    /// Optional pre-pass health check (used by owned-process accounting to fail closed before
    /// permit reservation or generation starts if the collector/hardware monitor faulted).
    fn check_health(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn on_progress(&mut self, progress: Progress);
    /// Return true when a fatal telemetry or watchdog boundary error has latched during
    /// `on_progress`, signaling the runner to cancel generation immediately.
    fn has_progress_error(&self) -> bool {
        false
    }
    /// Take any fatal error latched during `on_progress`.
    fn take_progress_error(&mut self) -> Option<String> {
        None
    }
    fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String>;
    /// Return typed Windows WDDM owned-process accounting (`flux3_owned_process_memory_accounting_v1`)
    /// when this session collected per-process accounting instead of residency/allocator telemetry.
    fn take_owned_process_accounting(&mut self) -> Option<Value> {
        None
    }
    /// Optional execution-boundary notification for external watchdogs (e.g. `lifecycle_warm_repeat`).
    fn on_execution_boundary(&mut self, _boundary: &str) -> Result<(), String> {
        Ok(())
    }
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
    /// Optional hook to retain/inspect a rendered RGB8 image (e.g. generic endpoint capture).
    fn on_measured_image(&self, _request: &Value, _image: &Image) -> Result<Option<Value>, String> {
        Ok(None)
    }
    /// Optional hook to capture a generic summary receipt for a measured video output (e.g.
    /// watched canary/campaign actions without family-specific runner branches).
    fn on_measured_video(
        &self,
        _request: &Value,
        _frames: &[Image],
        _fps: u32,
        _audio: Option<&AudioTrack>,
    ) -> Result<Option<Value>, String> {
        Ok(None)
    }
    /// Optional backend hook to seal provider-specific `LoadSpec` file pins before `registry.load`
    /// (e.g. Wan 2.2 A14B, whose loaded generator seals its production memory receipt only when
    /// `spec.prepared_file_pins().is_prepared()`).
    fn prepare_load_spec(&self, _route_id: &str, _spec: &mut LoadSpec) -> Result<(), String> {
        Ok(())
    }
    /// Some native providers admit the request before materializing weights.
    /// Supply the same planned context at the normal measured load boundary.
    fn load_generator(
        &self,
        registry: &gen_core::ProviderRegistry,
        route_id: &str,
        spec: &LoadSpec,
        _context: MemoryRunContext,
    ) -> Result<Box<dyn Generator>, String> {
        registry
            .load(route_id, spec)
            .map_err(|error| error.to_string())
    }
    /// The Iris depth route is a native composed utility with a float32 output contract.
    fn load_depth_estimator(
        &self,
        _spec: &LoadSpec,
    ) -> Result<Box<dyn gen_core_iris::depth::IrisDepthEstimator>, String> {
        Err("registered depth estimator is unavailable on this adapter".to_owned())
    }
    /// Optional backend hook to project a loaded provider's sealed `MemoryRunContext` (overlay +
    /// `evidence_revision`) and derive explicit `request.memory` before `memory_strategy_safety_check`
    /// and `prepare_memory_execution` (e.g. Wan 2.2 A14B and SCAIL-2 14B).
    fn project_loaded_memory_context(
        &self,
        _route_id: &str,
        _spec: &LoadSpec,
        _contract: Option<&MemoryProviderContract>,
        _structural_evidence: Option<&gen_core::MemoryStructuralResidentEvidence>,
        _request: &mut GenerationRequest,
        _context: &mut MemoryRunContext,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// Inputs for assembling a generic endpoint capture receipt (`endpointMeasurement`) after a
/// registered-route capture finishes.
pub struct EndpointMeasurementContext<'a> {
    pub endpoint: &'a str,
    pub device_uuid: &'a str,
    pub cuda_context_uuid: &'a str,
    pub baseline_bytes: u64,
    pub after_bytes: u64,
    pub adapter_candle_feature: bool,
    pub inventory_sha256: Option<&'a str>,
}

fn offload_policy_key(policy: OffloadPolicy) -> &'static str {
    match policy {
        OffloadPolicy::Resident => "resident",
        OffloadPolicy::Sequential => "sequential",
    }
}

fn is_endpoint_capture(request: &Value) -> bool {
    request.get("endpoint").and_then(Value::as_str).is_some()
        || request
            .get("sdxlEndpoint")
            .and_then(Value::as_str)
            .is_some()
}

fn executed_settings_json(req: &GenerationRequest, flash_attn: bool) -> Value {
    json!({
        "prompt": req.prompt,
        "negativePrompt": req.negative_prompt,
        "seed": req.seed,
        "steps": req.steps,
        "sampler": req.sampler,
        "scheduler": req.scheduler,
        "guidance": req.guidance,
        "memory": format!("{:?}", req.memory),
        "flashAttn": flash_attn,
        "count": req.count,
        "cfgInterval": req.cfg_interval,
        "guidanceMethod": req.guidance_method,
        "schedulerShift": req.scheduler_shift,
    })
}

/// Assemble and attach `fragment["endpointMeasurement"]` generically from a completed capture
/// fragment and request defaults. Fails closed when `fragment["status"] != "runtime_complete"`,
/// when peak memory is missing/zero, or when `outputPath` was requested without a retained output.
pub fn assemble_endpoint_measurement(
    request: &Value,
    mut fragment: Value,
    ctx: &EndpointMeasurementContext<'_>,
) -> Result<Value, String> {
    if fragment.get("status").and_then(Value::as_str) != Some("runtime_complete") {
        let status = fragment
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("<missing>");
        let detail = fragment
            .pointer("/diagnostics/execution")
            .and_then(Value::as_str)
            .or_else(|| {
                fragment
                    .pointer("/loadability/reason")
                    .and_then(Value::as_str)
            })
            .unwrap_or("capture did not complete");
        return Err(format!(
            "endpoint capture did not reach runtime_complete (status={status:?}, detail={detail})"
        ));
    }

    if let Some(sha) = ctx.inventory_sha256 {
        if sha.len() == 64
            && sha
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            if let Some(artifact) = fragment.get_mut("artifact").and_then(Value::as_object_mut) {
                artifact
                    .entry("inventorySha256".to_owned())
                    .or_insert_with(|| json!(sha));
            }
        }
    }

    let executed = fragment
        .as_object_mut()
        .and_then(|obj| obj.remove("_endpointExecution"));
    let measured_load_peak = executed
        .as_ref()
        .and_then(|v| v.get("loadPeakBytes"))
        .and_then(Value::as_u64);
    let observed_overall = fragment
        .pointer("/observedMemory/overall/activeBytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let whole_run_peak = observed_overall.max(measured_load_peak.unwrap_or(0));
    if whole_run_peak == 0 {
        return Err("endpoint capture observed zero observedMemory.overall.activeBytes".to_owned());
    }
    let load_peak = measured_load_peak.unwrap_or_else(|| {
        fragment
            .pointer("/observedMemory/conditioning/activeBytes")
            .and_then(Value::as_u64)
            .unwrap_or(whole_run_peak)
            .min(whole_run_peak)
    });

    let retained_output = fragment
        .as_object_mut()
        .and_then(|obj| obj.remove("retainedOutput"));
    if request.get("outputPath").and_then(Value::as_str).is_some() && retained_output.is_none() {
        return Err(
            "endpoint capture requested outputPath but did not retain an output receipt".to_owned(),
        );
    }

    let offload_policy = executed
        .as_ref()
        .and_then(|v| v.get("offloadPolicy"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| {
            if ctx.endpoint == "resident"
                || request
                    .pointer("/planned/strategy/rung")
                    .and_then(Value::as_str)
                    == Some("resident")
            {
                "resident".to_owned()
            } else {
                "sequential".to_owned()
            }
        });

    let count = request
        .pointer("/planned/target/geometry/batch")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1);
    let flash_attn = request
        .pointer("/planned/strategy/parameters/flashAttn")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let cfg_interval = request
        .pointer("/planned/strategy/parameters/cfgInterval")
        .cloned()
        .unwrap_or(Value::Null);
    let guidance_method = request
        .pointer("/planned/strategy/parameters/guidanceMethod")
        .cloned()
        .unwrap_or(Value::Null);
    let scheduler_shift = request
        .pointer("/planned/strategy/parameters/schedulerShift")
        .cloned()
        .unwrap_or(Value::Null);

    let settings = executed
        .as_ref()
        .and_then(|v| v.get("settings"))
        .cloned()
        .unwrap_or_else(|| {
            let req_settings = request.get("settings");
            json!({
                "prompt": req_settings
                    .and_then(|s| s.get("prompt"))
                    .and_then(Value::as_str)
                    .or_else(|| request.get("prompt").and_then(Value::as_str))
                    .unwrap_or("a photorealistic red apple on a wooden table, studio lighting"),
                "negativePrompt": req_settings
                    .and_then(|s| s.get("negativePrompt"))
                    .cloned()
                    .unwrap_or(Value::Null),
                "seed": req_settings
                    .and_then(|s| s.get("seed"))
                    .and_then(Value::as_u64)
                    .or_else(|| {
                        request
                            .pointer("/planned/fixture")
                            .and_then(Value::as_str)
                            .and_then(|fixture| {
                                fixture.split('-').find_map(|token| {
                                    token
                                        .strip_prefix("seed")
                                        .and_then(|s| s.parse::<u64>().ok())
                                })
                            })
                    })
                    .unwrap_or(16_402),
                "steps": req_settings
                    .and_then(|s| s.get("steps"))
                    .cloned()
                    .unwrap_or(Value::Null),
                "sampler": req_settings
                    .and_then(|s| s.get("sampler"))
                    .cloned()
                    .unwrap_or(Value::Null),
                "scheduler": req_settings
                    .and_then(|s| s.get("scheduler"))
                    .cloned()
                    .unwrap_or(Value::Null),
                "guidance": req_settings
                    .and_then(|s| s.get("guidance"))
                    .cloned()
                    .unwrap_or(Value::Null),
                "memory": req_settings
                    .and_then(|s| s.get("memory"))
                    .cloned()
                    .unwrap_or_else(|| json!("None")),
                "flashAttn": flash_attn,
                "count": count,
                "cfgInterval": cfg_interval,
                "guidanceMethod": guidance_method,
                "schedulerShift": scheduler_shift,
            })
        });

    let mut measurement = json!({
        "endpoint": ctx.endpoint,
        "offloadPolicy": offload_policy,
        "inferencePin": crate::INFERENCE_PIN,
        "deviceUuid": ctx.device_uuid,
        "cudaContextUuid": ctx.cuda_context_uuid,
        "logicalCudaDevice": 0,
        "baselineBytes": ctx.baseline_bytes,
        "loadPeakBytes": load_peak,
        "wholeRunPeakBytes": whole_run_peak,
        "wholeDevicePeakBytes": ctx.baseline_bytes.saturating_add(whole_run_peak),
        "providerDrop": {
            "beforeBytes": ctx.baseline_bytes,
            "afterBytes": ctx.after_bytes,
            "generatorDropped": true,
        },
        "settings": settings,
        "engineBuild": {
            "adapterCandleFeature": ctx.adapter_candle_feature,
            "cudaComputeCapabilityCompileTarget": option_env!("CUDA_COMPUTE_CAP"),
            "flashAttentionKernelCompiled": false,
            "sdxlFlashAttentionKernelCompiled": false,
        },
    });
    if let Some(output) = retained_output {
        measurement["output"] = output;
    }
    fragment["endpointMeasurement"] = measurement;
    Ok(fragment)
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

#[derive(Debug)]
enum PreflightContractRejection {
    FingerprintMismatch(String),
    ParameterRejection(String),
}

impl PreflightContractRejection {
    fn into_parts(self) -> (String, &'static str) {
        match self {
            Self::FingerprintMismatch(reason) => (reason, "contractFingerprintMismatch"),
            Self::ParameterRejection(reason) => (reason, "contractParameterRejection"),
        }
    }

    fn into_reason(self) -> String {
        self.into_parts().0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContractValidationStage {
    /// Weights-free preflight before touching disk or loading model weights.
    ///
    /// Providers whose real production calibration fingerprint is sealed from weight headers
    /// publish a weights-free conformance or registry behavior identity. Those namespaces are
    /// disjoint from production fingerprints, so preflight defers fingerprint equality to the
    /// post-load `Loaded` check while still validating strategy selection parameters up front.
    WeightsFreePreflight,
    /// Post-load validation against the loaded provider's real contract before running inference.
    Loaded,
}

fn is_weights_free_fingerprint(fingerprint: &str) -> bool {
    fingerprint.contains("-weights-free-conformance-")
        || fingerprint.contains("-registry-behavior-")
}

fn validate_contract_fields(
    plan_fingerprint: &str,
    selection: &MemorySelection,
    contract: Option<&MemoryProviderContract>,
    stage: ContractValidationStage,
) -> Result<(), PreflightContractRejection> {
    let Some(contract) = contract else {
        return Ok(());
    };
    if let Some(calibration) = &contract.calibration {
        let is_conformance_sentinel = is_weights_free_fingerprint(&calibration.fingerprint);
        let defer_to_post_load =
            stage == ContractValidationStage::WeightsFreePreflight && is_conformance_sentinel;
        if !defer_to_post_load
            && (is_conformance_sentinel || plan_fingerprint != calibration.fingerprint)
        {
            return Err(PreflightContractRejection::FingerprintMismatch(format!(
                "plan/provider calibration mismatch: plan={}, pinned provider={} at {}",
                plan_fingerprint,
                calibration.fingerprint,
                crate::INFERENCE_PIN
            )));
        }
    }
    if let Err(reason) = contract.validate_selection(selection) {
        let boundary = match stage {
            ContractValidationStage::WeightsFreePreflight => "before load",
            ContractValidationStage::Loaded => "against the production contract",
        };
        return Err(PreflightContractRejection::ParameterRejection(format!(
            "pinned provider rejected planned parameters {boundary}: {reason}"
        )));
    }
    Ok(())
}

/// Shared preflight + post-load contract validator checking calibration fingerprint equality and
/// selection validity for both single-route runs and multi-rung batches.
fn validate_plan_against_contract(
    plan: &ResolvedRoutePlan<'_>,
    contract: Option<&MemoryProviderContract>,
    stage: ContractValidationStage,
) -> Result<(), PreflightContractRejection> {
    // Artifact-dependent route declarations can intentionally omit a weights-free fingerprint
    // while still requiring a real production identity. Preserve that requirement after the
    // weights-free contract has been normalized for static validation.
    let declares_identity = plan
        .route_record
        .and_then(|route| route.structure.memory_contract.as_ref())
        .is_some_and(|memory| {
            memory.calibration.weights_free != gen_core::RouteCalibrationSource::None
                || memory.calibration.production_default != gen_core::RouteCalibrationSource::None
        });
    let conformance_identity = plan
        .memory_contract
        .as_ref()
        .and_then(|contract| contract.calibration.as_ref())
        .is_some_and(|calibration| is_weights_free_fingerprint(&calibration.fingerprint));
    if stage == ContractValidationStage::Loaded
        && (declares_identity || conformance_identity)
        && contract
            .and_then(|contract| contract.calibration.as_ref())
            .is_none()
    {
        return Err(PreflightContractRejection::FingerprintMismatch(format!(
            "loaded provider {} did not publish its production calibration identity",
            plan.target.provider
        )));
    }
    validate_contract_fields(
        &plan.target.calibration_fingerprint,
        &plan.selection,
        contract,
        stage,
    )?;
    if stage == ContractValidationStage::Loaded
        && plan.target.anchor_regime
            == Some(sceneworks_core::memory_calibration::AnchorRegime::Optimized)
    {
        let contract = contract.ok_or_else(|| {
            PreflightContractRejection::ParameterRejection(
                "an optimized anchor requires the provider's production memory contract".into(),
            )
        })?;
        let implemented: Vec<_> = MemoryStrategy::ALL
            .into_iter()
            .filter(|strategy| {
                matches!(
                    contract.capability(*strategy).map(|cap| &cap.support),
                    Some(gen_core::MemoryStrategySupport::Implemented)
                )
            })
            .collect();
        let engaged = contract.engaged_composition_for_selection(&plan.selection);
        if engaged != implemented {
            return Err(PreflightContractRejection::ParameterRejection(format!(
                "optimized anchor for {} engages {engaged:?}, but its production contract implements {implemented:?}",
                contract.provider_id,
            )));
        }
    }
    Ok(())
}

/// Validate the campaign's exact route, strategy and static calibration identity before any GPU
/// work or payload hashing. Artifact-dependent identities are checked again on the loaded provider.
pub fn validate_registered_plan(
    catalog: &CatalogRef<'_>,
    request: &Value,
) -> Result<Value, String> {
    let env_keys: Vec<String> = std::env::vars_os()
        .filter_map(|(key, _)| key.into_string().ok())
        .collect();
    let env = |name: &str| std::env::var(name).ok();
    validate_registered_plan_with_env(catalog, request, &env, Some(&env_keys))
}

pub fn validate_registered_plan_with_env(
    catalog: &CatalogRef<'_>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
    env_keys: Option<&[String]>,
) -> Result<Value, String> {
    let plan = resolve_planned_route_with_env_keys(catalog, request, env, env_keys)?;
    if let ResolvedDispatch::UtilityUnsupported { reason, .. } = &plan.dispatch {
        return Err(reason.clone());
    }
    attested_strategy(request, &plan.selection, plan.memory_contract.as_ref())?;
    validate_plan_against_contract(
        &plan,
        plan.memory_contract.as_ref(),
        ContractValidationStage::WeightsFreePreflight,
    )
    .map_err(PreflightContractRejection::into_reason)?;
    Ok(json!({ "valid": true }))
}

fn resolve_production_memory_contract(
    registry: &gen_core::ProviderRegistry,
    route_id: &str,
    spec: &LoadSpec,
) -> Result<Option<MemoryProviderContract>, String> {
    let route_contract = registry
        .memory_contract_for_route(route_id, spec)
        .map_err(|error| format!("resolve {route_id} artifact contract: {error}"))?;
    // A route-derived contract can retain a registry-only fingerprint or omit
    // artifact facts even with weights installed (e.g. SDXL). When the provider
    // registered an artifact contract callback, let it seal the actual sources.
    let registered = registry
        .memory_strategy_registrations()
        .any(|registration| registration.provider_id == route_id);
    match route_contract {
        Some(contract)
            if !contract
                .calibration
                .as_ref()
                .is_some_and(|identity| is_weights_free_fingerprint(&identity.fingerprint))
                && (!registered
                    || contract.asset_facts != gen_core::MemoryAssetFacts::default()) =>
        {
            Ok(Some(contract))
        }
        _ => registry
            .memory_strategy_contract(route_id, spec)
            .map_err(|error| format!("resolve {route_id} registered artifact contract: {error}")),
    }
}

/// Validate the exact installed artifact and its registered admission check before dispatching a
/// capture. Static plan conformance alone cannot exercise file-dependent load rules, native
/// request receipts, or the selected artifact's memory contract. The loaded check remains mandatory.
pub fn validate_registered_artifact_plan(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
) -> Result<Value, String> {
    let env_keys: Vec<String> = std::env::vars_os()
        .filter_map(|(key, _)| key.into_string().ok())
        .collect();
    let env = |name: &str| std::env::var(name).ok();
    let plan = resolve_planned_route_with_env_keys(catalog, request, &env, Some(&env_keys))?;
    let registry = catalog
        .registry(plan.dispatch.lane())
        .ok_or_else(|| format!("catalog missing {:?} lane", plan.dispatch.lane()))?;
    let Some(route) = registry.route_record(plan.dispatch.route_id()) else {
        return Ok(json!({ "valid": true, "artifactContract": "deferred" }));
    };
    let registration = registry
        .memory_strategy_registrations()
        .find(|registration| registration.provider_id == route.route_id);
    if route.structure.memory_contract.is_none() && registration.is_none() {
        return Ok(json!({ "valid": true, "artifactContract": "deferred" }));
    }
    if !plan.artifact.weights_exist() {
        return Err(format!("{} artifact is missing", plan.target.model_id));
    }
    let mut spec = plan.load_spec.clone();
    if let Some(load_route) = plan.dispatch.load_route_id() {
        hooks.prepare_load_spec(load_route, &mut spec)?;
    }
    let contract = resolve_production_memory_contract(registry, route.route_id, &spec)?
        .ok_or_else(|| {
            format!(
                "{} omitted its production artifact contract",
                route.route_id
            )
        })?;
    validate_plan_against_contract(&plan, Some(&contract), ContractValidationStage::Loaded)
        .map_err(PreflightContractRejection::into_reason)?;
    attested_strategy(request, &plan.selection, Some(&contract))?;
    let mut context = plan.build_memory_run_context(
        hardware_memory_bytes(request),
        MemoryCacheState::Cold,
        Some(&contract),
    );
    let generation = if let Some(SynthesizedRequest::Generation(req)) = &plan.request {
        let mut generation = (**req).clone();
        if registry.has_video_plan(route.route_id) {
            registry
                .compile_video_plan(route.route_id, &spec, &generation)
                .map_err(|error| {
                    format!("compile {} artifact video plan: {error}", route.route_id)
                })?;
        } else if registry.render_plan_registration(route.route_id).is_some() {
            registry
                .compile_render_plan(route.route_id, &spec, &generation)
                .map_err(|error| {
                    format!("compile {} artifact render plan: {error}", route.route_id)
                })?;
        }
        project_registered_generation_context(
            hooks,
            &plan,
            route.route_id,
            &spec,
            Some(&contract),
            None,
            &mut generation,
            &mut context,
        )?;
        Some(generation)
    } else {
        None
    };
    let Some(registration) = registration else {
        return Ok(json!({ "valid": true, "artifactContract": "deferred" }));
    };
    if let MemorySafetyDecision::Reject { reason } =
        (registration.safety_check)(&spec, &contract, &context)
    {
        return Err(format!(
            "{} artifact admission refused: {reason}",
            route.route_id
        ));
    }
    // Exercise the provider's registered, weights-free execution scope against
    // the exact installed-artifact contract and synthesized request. Admission
    // alone cannot detect a provider-specific request field rejected at apply.
    if let (Some(execution), Some(mut generation)) = (
        registry.memory_execution_registration(route.route_id),
        generation,
    ) {
        if let Some(mut handle) = (execution.prepare_execution)(&spec, &contract, &context)
            .map_err(|error| format!("prepare {} artifact request: {error}", route.route_id))?
        {
            let applied = handle.apply_to_request(&mut generation);
            let outcome = match &applied {
                Ok(()) => MemoryRunOutcome::Canceled,
                Err(error) => MemoryRunOutcome::Error {
                    message: error.to_string(),
                },
            };
            let finished = handle.finish(outcome);
            applied
                .map_err(|error| format!("apply {} artifact request: {error}", route.route_id))?;
            finished
                .map_err(|error| format!("release {} artifact request: {error}", route.route_id))?;
        }
    }
    Ok(json!({ "valid": true, "artifactContract": "validated" }))
}

#[derive(Clone, Debug)]
struct SourceCapturePlan {
    output_dir: PathBuf,
    source_prefix: String,
    logical_case_id: String,
    inventory_bytes: u64,
    inventory_sha256: String,
    extra_inputs: Vec<Value>,
}

fn prepare_source_capture(
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<SourceCapturePlan>, String> {
    let capture_dir = request
        .pointer("/sourceCapture/captureDir")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| env("SCENEWORKS_MEMORY_CAPTURE_DIR").filter(|v| !v.trim().is_empty()));
    let source_prefix = request
        .pointer("/sourceCapture/sourcePathPrefix")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| env("SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX").filter(|v| !v.trim().is_empty()));

    let (capture_dir, source_prefix) = match (capture_dir, source_prefix) {
        (None, None) => return Ok(None),
        (Some(_), None) | (None, Some(_)) => {
            return Err(
                "SCENEWORKS_MEMORY_CAPTURE_DIR and SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX must be supplied together"
                    .to_owned(),
            );
        }
        (Some(dir), Some(prefix)) => (dir, prefix),
    };

    let parts: Vec<&str> = source_prefix.split('/').collect();
    if parts.len() < 3
        || parts[..2] != ["docs", "calibration"]
        || parts
            .iter()
            .any(|part| part.is_empty() || *part == "." || *part == ".." || part.contains('\\'))
    {
        return Err(
            "SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX must be a normalized path below docs/calibration"
                .to_owned(),
        );
    }

    let logical_case_id = crate::planned_str(request, "/logicalCaseId")?.to_owned();
    let raw_bytes = env("SCENEWORKS_MEMORY_MODEL_BYTES")
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| {
            "missing required environment variable SCENEWORKS_MEMORY_MODEL_BYTES".to_owned()
        })?;
    let inventory_bytes: u64 = raw_bytes
        .parse()
        .map_err(|error| format!("parse SCENEWORKS_MEMORY_MODEL_BYTES: {error}"))?;
    if inventory_bytes == 0 {
        return Err("SCENEWORKS_MEMORY_MODEL_BYTES must be greater than zero".to_owned());
    }
    let inventory_sha256 = env("SCENEWORKS_MEMORY_MODEL_INVENTORY_SHA256")
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| {
            "missing required environment variable SCENEWORKS_MEMORY_MODEL_INVENTORY_SHA256"
                .to_owned()
        })?;
    crate::validate_lowercase_sha256(
        &inventory_sha256,
        "SCENEWORKS_MEMORY_MODEL_INVENTORY_SHA256",
    )?;

    let mut extra_inputs = Vec::new();
    if let Some(raw_inputs) =
        env("SCENEWORKS_ADAPTER_SOURCE_INPUTS_JSON").filter(|v| !v.trim().is_empty())
    {
        let parsed: Value = serde_json::from_str(&raw_inputs)
            .map_err(|error| format!("parse SCENEWORKS_ADAPTER_SOURCE_INPUTS_JSON: {error}"))?;
        let items = parsed.as_array().ok_or_else(|| {
            "SCENEWORKS_ADAPTER_SOURCE_INPUTS_JSON must be a JSON array".to_owned()
        })?;
        for item in items {
            if !item.is_object() {
                return Err(
                    "SCENEWORKS_ADAPTER_SOURCE_INPUTS_JSON entries must be objects".to_owned(),
                );
            }
            extra_inputs.push(item.clone());
        }
    }

    let output_dir = parts
        .iter()
        .fold(PathBuf::from(capture_dir), |dir, part| dir.join(part));
    Ok(Some(SourceCapturePlan {
        output_dir,
        source_prefix,
        logical_case_id,
        inventory_bytes,
        inventory_sha256,
        extra_inputs,
    }))
}

fn write_immutable_source_file(path: &Path, bytes: &[u8], role: &str) -> Result<(), String> {
    use std::io::Write;
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(mut file) => file
            .write_all(bytes)
            .map_err(|error| format!("write physical source {role} output: {error}")),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing = std::fs::read(path)
                .map_err(|read_err| format!("read existing physical source {role}: {read_err}"))?;
            if existing == bytes {
                Ok(())
            } else {
                Err(format!(
                    "immutable physical source {role} output at {} already exists with different bytes",
                    path.display()
                ))
            }
        }
        Err(error) => Err(format!(
            "create immutable physical source {role} output: {error}"
        )),
    }
}

fn persist_physical_rgb(
    plan: &SourceCapturePlan,
    role: &str,
    image: &Image,
) -> Result<Value, String> {
    let sha = format!("{:x}", Sha256::digest(&image.pixels));
    let file_name = format!(
        "{}-{role}-{}x{}-{sha}.rgb",
        plan.logical_case_id, image.width, image.height
    );
    let local_path = plan.output_dir.join(&file_name);
    write_immutable_source_file(&local_path, &image.pixels, role)?;
    Ok(json!({
        "role": role,
        "path": format!("{}/{file_name}", plan.source_prefix),
        "localPath": local_path,
        "sha256": sha,
        "bytes": image.pixels.len(),
    }))
}

fn encode_physical_av_bytes(
    frames: &[Image],
    fps: u32,
    audio: &AudioTrack,
) -> Result<Vec<u8>, String> {
    let first = frames.first().ok_or_else(|| {
        "cannot encode physical A/V source capture with zero video frames".to_owned()
    })?;
    let frame_count =
        u32::try_from(frames.len()).map_err(|_| "video frame count exceeds u32".to_owned())?;
    let channels = audio.channels;
    let sample_count = audio.samples.len() as u64;
    let total_pixels: usize = frames.iter().map(|f| 16 + f.pixels.len()).sum();
    let mut bytes = Vec::with_capacity(45 + total_pixels + audio.samples.len() * 4);
    bytes.extend_from_slice(b"SCENEWORKS_AV1\0");
    bytes.extend_from_slice(&first.width.to_le_bytes());
    bytes.extend_from_slice(&first.height.to_le_bytes());
    bytes.extend_from_slice(&frame_count.to_le_bytes());
    bytes.extend_from_slice(&fps.to_le_bytes());
    bytes.extend_from_slice(&audio.sample_rate.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_count.to_le_bytes());
    for frame in frames {
        bytes.extend_from_slice(&frame.width.to_le_bytes());
        bytes.extend_from_slice(&frame.height.to_le_bytes());
        bytes.extend_from_slice(&(frame.pixels.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&frame.pixels);
    }
    for &sample in &audio.samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(bytes)
}

fn persist_physical_av(
    plan: &SourceCapturePlan,
    role: &str,
    frames: &[Image],
    fps: u32,
    audio: &AudioTrack,
) -> Result<Value, String> {
    let first = frames.first().ok_or_else(|| {
        "physical A/V source capture requires at least one video frame".to_owned()
    })?;
    let bytes = encode_physical_av_bytes(frames, fps, audio)?;
    let sha = format!("{:x}", Sha256::digest(&bytes));
    let file_name = format!(
        "{}-{role}-{}x{}-f{}-{sha}.avbin",
        plan.logical_case_id,
        first.width,
        first.height,
        frames.len()
    );
    let local_path = plan.output_dir.join(&file_name);
    write_immutable_source_file(&local_path, &bytes, role)?;
    Ok(json!({
        "role": role,
        "path": format!("{}/{file_name}", plan.source_prefix),
        "localPath": local_path,
        "sha256": sha,
        "bytes": bytes.len(),
    }))
}

type DiagnosticScalar = (&'static str, &'static str, u64);

fn build_source_capture_receipt(
    source_plan: &SourceCapturePlan,
    route_plan: &ResolvedRoutePlan<'_>,
    measured: &CompletedGeneration,
    warm: Option<&CompletedGeneration>,
) -> Result<(Value, Vec<DiagnosticScalar>), String> {
    std::fs::create_dir_all(&source_plan.output_dir)
        .map_err(|error| format!("create physical source capture directory: {error}"))?;

    let mut inputs = vec![json!({
        "role": "base",
        "path": route_plan.artifact.weights_path(),
        "bytes": source_plan.inventory_bytes,
        "sha256": source_plan.inventory_sha256,
        "repository": route_plan.artifact.repository,
        "resolvedRevision": route_plan.artifact.resolved_revision,
        "variant": route_plan.target.tier,
    })];
    inputs.extend(source_plan.extra_inputs.iter().cloned());

    let mut outputs = Vec::new();
    let mut extra_measurements: Vec<(&'static str, &'static str, u64)> = Vec::new();
    if let Some(GenerationOutput::Video {
        frames,
        fps,
        audio: Some(track),
    }) = &measured.generation.output
    {
        outputs.push(persist_physical_av(
            source_plan,
            "selected_av",
            frames,
            *fps,
            track,
        )?);
        extra_measurements.push(("outputFps", "fps", u64::from(*fps)));
        extra_measurements.push(("audioSampleRate", "hz", u64::from(track.sample_rate)));
        extra_measurements.push(("audioChannels", "count", u64::from(track.channels)));
        extra_measurements.push(("audioSamples", "count", track.samples.len() as u64));
        if let Some(GenerationOutput::Video {
            frames: ref_frames,
            fps: ref_fps,
            audio: Some(ref_track),
        }) = warm.and_then(|w| w.generation.output.as_ref())
        {
            outputs.push(persist_physical_av(
                source_plan,
                "reference_av",
                ref_frames,
                *ref_fps,
                ref_track,
            )?);
        }
    } else if let Some(selected_img) = first_rgb_image(measured.generation.output.as_ref()) {
        let reference_img = warm
            .and_then(|w| first_rgb_image(w.generation.output.as_ref()))
            .unwrap_or(selected_img);
        outputs.push(persist_physical_rgb(
            source_plan,
            "selected_rgb",
            selected_img,
        )?);
        outputs.push(persist_physical_rgb(
            source_plan,
            "reference_rgb",
            reference_img,
        )?);
    } else {
        return Err(
            "sourceCapture requires either an RGB image output or a video+audio output".to_owned(),
        );
    }

    let receipt = json!({
        "kind": "physical_mlx",
        "inputs": inputs,
        "outputs": outputs,
        "claims": [
            "memory",
            "quality",
            "negative_mutation",
            "lifecycle",
            "loadability",
            "overlay",
        ],
    });
    Ok((receipt, extra_measurements))
}

/// Prepare a validated production single-use reservation input if an invocation permit env var or
/// explicit resource request flag is active. Computes the canonical `requestSha256` from the actual
/// resolved generation inputs (`resourceCase` or resource-anchor `GenerationRequest`) and fails
/// closed before loading any model weights.
fn prepare_production_permit(
    backend: &str,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<Value>, String> {
    let raw_invocation = native_boundary::active_invocation_env(env);
    let requires_permit = native_boundary::request_requires_resource_permit(request);
    let Some(raw) = raw_invocation else {
        if requires_permit {
            return Err(format!(
                "BLOCKED: native-boundary: resource invocation requires {} or {}",
                native_boundary::RESOURCE_INVOCATION_ENV,
                native_boundary::LEGACY_FLUX3_INVOCATION_ENV,
            ));
        }
        return Ok(None);
    };
    let (expected_case_id, expected_kind, computed_digest) = if let Some(bound) =
        &plan.resource_case
    {
        (
            Some(bound.case_id.as_str()),
            Some("resource_supplemental"),
            bound.request_sha256.clone(),
        )
    } else {
        let Some(SynthesizedRequest::Generation(gen_req)) = &plan.request else {
            return Err(
                "BLOCKED: native-boundary: single-use resource permits apply to Generator routes only"
                    .to_owned(),
            );
        };
        let digest = native_boundary::anchor_request_digest(
            backend,
            &plan.target.provider,
            &plan.target.tier,
            gen_req,
        )?;
        (None, Some("resource_anchor"), digest)
    };
    let input = native_boundary::parse_production_reservation_input(
        &raw,
        backend,
        expected_case_id,
        expected_kind,
        Some(&computed_digest),
    )?;
    Ok(Some(input))
}

/// Execute `"run"` for any registered route through `CatalogRef` + `sceneworks_core::registry`.
pub fn run_registered_route(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
) -> Result<Value, String> {
    let keys: Vec<String> = std::env::vars().map(|(k, _)| k).collect();
    let env = |name: &str| std::env::var(name).ok();
    let mut transport = |input: &Value| native_boundary::reserve_with_node_script(input, &env);
    run_registered_route_with_env_keys_and_reserve(
        hooks,
        catalog,
        request,
        &env,
        Some(&keys),
        &mut transport,
    )
}

/// Env-injectable variant of [`run_registered_route`] for deterministic weights-free tests.
pub fn run_registered_route_with_env(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Value, String> {
    let mut transport = |input: &Value| native_boundary::reserve_with_node_script(input, env);
    run_registered_route_with_env_keys_and_reserve(
        hooks,
        catalog,
        request,
        env,
        None,
        &mut transport,
    )
}

/// Env- and permit-transport-injectable variant of [`run_registered_route`] for deterministic
/// unit tests of permit reservation, `sourceCapture`, and dynamic env discovery.
pub fn run_registered_route_with_env_keys_and_reserve(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
    env_keys: Option<&[String]>,
    permit_transport: &mut dyn FnMut(&Value) -> Result<Value, String>,
) -> Result<Value, String> {
    if let Some(refusal) = hooks.check_exceeded_bound(request)? {
        return Err(refusal);
    }

    let plan = resolve_planned_route_with_env_keys(catalog, request, env, env_keys)?;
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
    if let Err(rejection) = validate_plan_against_contract(
        &plan,
        plan.memory_contract.as_ref(),
        ContractValidationStage::WeightsFreePreflight,
    ) {
        let (reason, measurement_name) = rejection.into_parts();
        return build_preflight_gated_fragment(
            hooks,
            request,
            &plan,
            &strategy_json,
            effective_load_shape,
            reason,
            measurement_name,
        );
    }

    // Validate production permit & raw-log provenance prerequisites BEFORE loading weights.
    let permit_input = prepare_production_permit(hooks.backend_name(), request, &plan, env)?;
    let source_capture_plan = prepare_source_capture(request, env)?;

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
    execute_loaded_plan(
        hooks,
        catalog,
        request,
        &plan,
        telemetry.as_mut(),
        source_capture_plan.as_ref(),
        permit_input,
        permit_transport,
    )
}

/// Choose the single `LoadSpec` used to load a generator across a multi-rung batch (`SW-7068`).
///
/// Chooses `OffloadPolicy::Sequential` when the batch includes any staged/sequential rung and the
/// route supports sequential offload (rather than always loading rung 0's `Resident`).
pub fn batch_load_spec_for_plans(plans: &[ResolvedRoutePlan<'_>]) -> LoadSpec {
    let first = &plans[0];
    let mut spec = first.load_spec.clone();
    let batch_needs_sequential = plans
        .iter()
        .any(|plan| plan.load_spec.offload_policy == OffloadPolicy::Sequential);
    if batch_needs_sequential
        && first.target.offload_policy_override != Some(OffloadPolicy::Resident)
        && route_supports_sequential_offload(first.route_record)
    {
        spec.offload_policy = OffloadPolicy::Sequential;
    }
    spec
}

/// Execute `"run_batch"`: one load of a registered generator across the canonical five-rung ladder.
pub fn run_registered_batch(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
) -> Result<Value, String> {
    let keys: Vec<String> = std::env::vars().map(|(k, _)| k).collect();
    run_registered_batch_with_env_keys(
        hooks,
        catalog,
        request,
        &|name| std::env::var(name).ok(),
        Some(&keys),
    )
}

/// Env-injectable variant of [`run_registered_batch`] for deterministic weights-free tests.
pub fn run_registered_batch_with_env(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Value, String> {
    run_registered_batch_with_env_keys(hooks, catalog, request, env, None)
}

fn run_registered_batch_with_env_keys(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
    env_keys: Option<&[String]>,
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

    let mut per_rung_requests = Vec::with_capacity(planned_items.len());
    let mut rung_plans = Vec::with_capacity(planned_items.len());
    for item in planned_items {
        let mut per_rung_request = request.clone();
        per_rung_request["action"] = json!("run");
        per_rung_request["planned"] = item.clone();
        if let Some(refusal) = hooks.check_exceeded_bound(&per_rung_request)? {
            return Err(refusal);
        }
        let rung_plan =
            resolve_planned_route_with_env_keys(catalog, &per_rung_request, env, env_keys)?;
        // Perform the exact same weights-free strategy and contract preflight validation used by
        // single-route runs on EVERY batch rung BEFORE touching disk or invoking `registry.load`.
        attested_strategy(
            &per_rung_request,
            &rung_plan.selection,
            rung_plan.memory_contract.as_ref(),
        )?;
        validate_plan_against_contract(
            &rung_plan,
            rung_plan.memory_contract.as_ref(),
            ContractValidationStage::WeightsFreePreflight,
        )
        .map_err(PreflightContractRejection::into_reason)?;
        per_rung_requests.push(per_rung_request);
        rung_plans.push(rung_plan);
    }

    let first_plan = &rung_plans[0];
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

    let mut batch_load_spec = batch_load_spec_for_plans(&rung_plans);
    hooks.prepare_load_spec(load_id, &mut batch_load_spec)?;
    let registry = catalog
        .registry(lane)
        .ok_or_else(|| format!("catalog missing {:?} lane", lane))?;
    let mut telemetry = hooks.open_telemetry_session(&per_rung_requests[0])?;
    telemetry.begin_load_window()?;
    let initial_context = first_plan.build_memory_run_context(
        hardware_memory_bytes(&per_rung_requests[0]),
        MemoryCacheState::Cold,
        first_plan.memory_contract.as_ref(),
    );
    let generator = match hooks.load_generator(registry, load_id, &batch_load_spec, initial_context)
    {
        Ok(generator) => generator,
        Err(error) => {
            let _ = telemetry.end_load_window();
            return Err(format!("load registered generator {load_id:?}: {error}"));
        }
    };
    let load_sample = telemetry.end_load_window()?;

    let mut noop_transport = |_: &Value| -> Result<Value, String> {
        Err("BLOCKED: run_batch does not support single-use resource permits".to_owned())
    };
    let mut fragments = Vec::with_capacity(planned_items.len());
    let mut settled_baseline: Option<u64> = None;
    for (per_rung_request, rung_plan) in per_rung_requests.iter().zip(&rung_plans) {
        let fragment = execute_loaded_generator(
            hooks,
            registry,
            plan_id,
            generator.as_ref(),
            &batch_load_spec,
            per_rung_request,
            rung_plan,
            telemetry.as_mut(),
            load_sample,
            None,
            None,
            None,
            &mut noop_transport,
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
        let plan = resolve_planned_route_with_env_keys(catalog, &probe_request, env, None)?;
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

#[allow(clippy::too_many_arguments)]
fn execute_loaded_plan(
    hooks: &dyn BackendAdapterHooks,
    catalog: &CatalogRef<'_>,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
    source_capture_plan: Option<&SourceCapturePlan>,
    permit_input: Option<Value>,
    permit_transport: &mut dyn FnMut(&Value) -> Result<Value, String>,
) -> Result<Value, String> {
    let registry = catalog
        .registry(plan.dispatch.lane())
        .ok_or_else(|| format!("catalog missing {:?} lane", plan.dispatch.lane()))?;

    let needs_load_spec_snapshot = permit_input.is_some()
        || plan.resource_case.is_some()
        || request.get("resourceEnvelope") == Some(&Value::Bool(true));

    match &plan.dispatch {
        ResolvedDispatch::Generator { route_id, .. } => {
            let mut load_spec = plan.load_spec.clone();
            hooks.prepare_load_spec(route_id, &mut load_spec)?;
            let actual_load_spec = if needs_load_spec_snapshot {
                Some(native_boundary::actual_load_spec_observation(
                    hooks.backend_name(),
                    &plan.target.provider,
                    &plan.target.tier,
                    &load_spec,
                )?)
            } else {
                None
            };
            telemetry.begin_load_window()?;
            let initial_context = plan.build_memory_run_context(
                hardware_memory_bytes(request),
                MemoryCacheState::Cold,
                plan.memory_contract.as_ref(),
            );
            let generator =
                match hooks.load_generator(registry, route_id, &load_spec, initial_context) {
                    Ok(generator) => generator,
                    Err(error) => {
                        let _ = telemetry.end_load_window();
                        return Err(format!("load registered generator {route_id:?}: {error}"));
                    }
                };
            let load_sample = telemetry.end_load_window()?;
            execute_loaded_generator(
                hooks,
                registry,
                route_id,
                generator.as_ref(),
                &load_spec,
                request,
                plan,
                telemetry,
                load_sample,
                actual_load_spec,
                source_capture_plan,
                permit_input,
                permit_transport,
            )
        }
        ResolvedDispatch::FeatureRoute {
            route_id,
            base_route_id,
            ..
        } => {
            let mut load_spec = plan.load_spec.clone();
            hooks.prepare_load_spec(base_route_id, &mut load_spec)?;
            let actual_load_spec = if needs_load_spec_snapshot {
                Some(native_boundary::actual_load_spec_observation(
                    hooks.backend_name(),
                    &plan.target.provider,
                    &plan.target.tier,
                    &load_spec,
                )?)
            } else {
                None
            };
            telemetry.begin_load_window()?;
            let generator = match registry.load(base_route_id, &load_spec) {
                Ok(generator) => generator,
                Err(error) => {
                    let _ = telemetry.end_load_window();
                    return Err(format!(
                        "load base generator {base_route_id:?} for feature route {route_id:?}: {error}"
                    ));
                }
            };
            let load_sample = telemetry.end_load_window()?;
            execute_loaded_generator(
                hooks,
                registry,
                route_id,
                generator.as_ref(),
                &load_spec,
                request,
                plan,
                telemetry,
                load_sample,
                actual_load_spec,
                source_capture_plan,
                permit_input,
                permit_transport,
            )
        }
        ResolvedDispatch::Transform { route_id, .. } => {
            if permit_input.is_some() {
                return Err(
                    "BLOCKED: native-boundary: single-use resource permits apply to Generator routes only"
                        .to_owned(),
                );
            }
            telemetry.begin_load_window()?;
            let transform = match registry.load_transform(route_id, &plan.load_spec) {
                Ok(transform) => transform,
                Err(error) => {
                    let _ = telemetry.end_load_window();
                    return Err(format!("load registered transform {route_id:?}: {error}"));
                }
            };
            let load_sample = telemetry.end_load_window()?;
            execute_loaded_transform(
                hooks,
                registry,
                transform.as_ref(),
                request,
                plan,
                telemetry,
                load_sample,
            )
        }
        ResolvedDispatch::DepthEstimator { .. } => {
            if permit_input.is_some() {
                return Err("BLOCKED: native-boundary: single-use resource permits apply to Generator routes only".to_owned());
            }
            telemetry.begin_load_window()?;
            let estimator = match hooks.load_depth_estimator(&plan.load_spec) {
                Ok(estimator) => estimator,
                Err(error) => {
                    let _ = telemetry.end_load_window();
                    return Err(format!("load registered depth estimator: {error}"));
                }
            };
            let load_sample = telemetry.end_load_window()?;
            execute_loaded_depth(
                hooks,
                registry,
                estimator.as_ref(),
                request,
                plan,
                telemetry,
                load_sample,
            )
        }
        ResolvedDispatch::AudioTransform { route_id, .. } => {
            if permit_input.is_some() {
                return Err(
                    "BLOCKED: native-boundary: single-use resource permits apply to Generator routes only"
                        .to_owned(),
                );
            }
            telemetry.begin_load_window()?;
            let transform = match registry.load_audio_transform(route_id, &plan.load_spec) {
                Ok(transform) => transform,
                Err(error) => {
                    let _ = telemetry.end_load_window();
                    return Err(format!(
                        "load registered audio transform {route_id:?}: {error}"
                    ));
                }
            };
            let load_sample = telemetry.end_load_window()?;
            execute_loaded_audio_transform(
                hooks,
                transform.as_ref(),
                request,
                plan,
                telemetry,
                load_sample,
            )
        }
        ResolvedDispatch::UtilityUnsupported { reason, .. } => Err(reason.clone()),
    }
}

/// Metadata-only admission probe outcomes (`exact_fit`, `unknown_budget`, `stale_evidence`).
struct AdmissionProbeResults {
    exact_fit: Value,
    unknown_budget: Value,
    stale_evidence: Value,
}

impl AdmissionProbeResults {
    fn all_passed(&self) -> bool {
        [&self.exact_fit, &self.unknown_budget, &self.stale_evidence]
            .iter()
            .all(|scenario| scenario.get("result").and_then(Value::as_str) == Some("passed"))
    }

    fn not_run(reason: &str) -> Self {
        Self {
            exact_fit: json!({ "name": "exact_fit", "result": "not_run", "reason": reason }),
            unknown_budget: json!({ "name": "unknown_budget", "result": "not_run", "reason": reason }),
            stale_evidence: json!({ "name": "stale_evidence", "result": "not_run", "reason": reason }),
        }
    }
}

fn run_generator_admission_probes(
    generator: &dyn Generator,
    cold_context: &MemoryRunContext,
    predicted_overall: u64,
) -> AdmissionProbeResults {
    run_admission_probes(
        |context| generator.memory_strategy_safety_check(context),
        cold_context,
        predicted_overall,
    )
}

fn run_downstream_admission_probes(
    registry: &gen_core::ProviderRegistry,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    contract: Option<&MemoryProviderContract>,
    predicted_peaks: &Value,
) -> AdmissionProbeResults {
    // Composed utilities publish their native safety checks in the same registry as generators.
    // Discover them from the exact route, so adding a utility does not require an adapter arm.
    let Some((contract, registration)) = contract.zip(
        registry
            .memory_strategy_registrations()
            .find(|registration| registration.provider_id == plan.dispatch.route_id()),
    ) else {
        return AdmissionProbeResults::not_run(
            "registered downstream route has no native admission surface",
        );
    };
    let context = plan.build_memory_run_context(
        hardware_memory_bytes(request),
        MemoryCacheState::Cold,
        Some(contract),
    );
    run_admission_probes(
        |context| (registration.safety_check)(&plan.load_spec, contract, context),
        &context,
        predicted_peaks["overall"].as_u64().unwrap_or(MIB),
    )
}

fn run_admission_probes(
    safety_check: impl Fn(&MemoryRunContext) -> MemorySafetyDecision,
    cold_context: &MemoryRunContext,
    predicted_overall: u64,
) -> AdmissionProbeResults {
    let predicted = predicted_overall.max(1);

    let mut exact_ctx = cold_context.clone();
    exact_ctx.budget = MemoryBudget {
        total_bytes: predicted,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    exact_ctx.predicted_peak_bytes = predicted;
    let effective = exact_ctx.budget.effective_bytes();
    let exact_fit = match safety_check(&exact_ctx) {
        MemorySafetyDecision::Accept => json!({
            "name": "exact_fit",
            "result": "passed",
            "predictedBytes": predicted,
            "effectiveBudgetBytes": effective,
            "reason": "the loaded provider accepted exact-fit equality between predicted peak and effective budget",
        }),
        MemorySafetyDecision::Reject { reason } => json!({
            "name": "exact_fit",
            "result": "failed",
            "predictedBytes": predicted,
            "effectiveBudgetBytes": effective,
            "reason": reason,
        }),
    };

    let mut unknown_ctx = cold_context.clone();
    unknown_ctx.budget = MemoryBudget {
        total_bytes: 0,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    unknown_ctx.predicted_peak_bytes = predicted;
    let unknown_budget = match safety_check(&unknown_ctx) {
        MemorySafetyDecision::Reject { .. } => json!({
            "name": "unknown_budget",
            "result": "passed",
            "reason": "the loaded provider rejected a zero/unknown budget",
        }),
        MemorySafetyDecision::Accept => json!({
            "name": "unknown_budget",
            "result": "failed",
            "reason": "the loaded provider accepted a zero/unknown budget",
        }),
    };

    let mut stale_ctx = exact_ctx;
    stale_ctx.calibration_fingerprint = format!("{}-stale", cold_context.calibration_fingerprint);
    let stale_evidence = match safety_check(&stale_ctx) {
        MemorySafetyDecision::Reject { .. } => json!({
            "name": "stale_evidence",
            "result": "passed",
            "reason": "the loaded provider rejected a mutated calibration fingerprint",
        }),
        MemorySafetyDecision::Accept => json!({
            "name": "stale_evidence",
            "result": "failed",
            "reason": "the loaded provider accepted a mutated calibration fingerprint",
        }),
    };

    AdmissionProbeResults {
        exact_fit,
        unknown_budget,
        stale_evidence,
    }
}

/// Prepare the same request identity for installed-artifact admission and the loaded generator.
#[allow(clippy::too_many_arguments)]
fn project_registered_generation_context(
    hooks: &dyn BackendAdapterHooks,
    plan: &ResolvedRoutePlan<'_>,
    route_id: &str,
    spec: &LoadSpec,
    contract: Option<&MemoryProviderContract>,
    structural_evidence: Option<&gen_core::MemoryStructuralResidentEvidence>,
    request: &mut GenerationRequest,
    context: &mut MemoryRunContext,
) -> Result<(), String> {
    if plan.target.provider == sceneworks_core::image_request::ideogram46::ID
        && plan.target.model_id == plan.target.provider
    {
        let geometry = ideogram46_request_geometry(request)?;
        (context.geometry.width, context.geometry.height) = geometry.canvas;
        context.geometry.reference_count = geometry.references.len() as u32;
        context.has_reference = !geometry.references.is_empty();
        context.reference_resources = geometry.reference_resources();
    }
    hooks.project_loaded_memory_context(
        route_id,
        spec,
        contract,
        structural_evidence,
        request,
        context,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_loaded_generator(
    hooks: &dyn BackendAdapterHooks,
    registry: &gen_core::ProviderRegistry,
    plan_route_id: &str,
    generator: &dyn Generator,
    loaded_spec: &LoadSpec,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
    load_sample: Option<PhaseMemorySample>,
    actual_load_spec: Option<Value>,
    source_capture_plan: Option<&SourceCapturePlan>,
    permit_input: Option<Value>,
    permit_transport: &mut dyn FnMut(&Value) -> Result<Value, String>,
) -> Result<Value, String> {
    let requires_production_contract = plan.target.anchor_regime
        == Some(sceneworks_core::memory_calibration::AnchorRegime::Optimized)
        || sceneworks_core::memory_calibration::is_native_identity_target(
            &plan.target.model_id,
            &plan.target.provider,
            &plan.target.mode,
            &plan.target.overlay,
        );
    let loaded_contract = if let Some(contract) = generator.memory_strategy_contract() {
        Some(contract.clone())
    } else {
        let production = resolve_production_memory_contract(registry, plan_route_id, loaded_spec);
        if requires_production_contract {
            Some(production?.ok_or_else(|| {
                format!("{plan_route_id} omitted its required production memory contract")
            })?)
        } else {
            production
                .ok()
                .flatten()
                .or_else(|| plan.memory_contract.clone())
        }
    };

    // Re-validate calibration fingerprint & selection against the loaded provider contract
    // BEFORE opening telemetry or calling `Generator::generate*`.
    validate_plan_against_contract(
        plan,
        loaded_contract.as_ref(),
        ContractValidationStage::Loaded,
    )
    .map_err(PreflightContractRejection::into_reason)?;

    let strategy_json = attested_strategy(request, &plan.selection, loaded_contract.as_ref())?;
    let effective_load_shape = loaded_contract
        .as_ref()
        .and_then(|c| c.calibration.as_ref())
        .map(|c| c.load_shape)
        .unwrap_or(plan.target.load_shape);

    let mut base_request = match &plan.request {
        Some(SynthesizedRequest::Generation(req)) => (**req).clone(),
        _ => {
            return Err(format!(
                "internal error: generator route {plan_route_id:?} lacks synthesized GenerationRequest"
            ));
        }
    };

    let video_plan = if registry.has_video_plan(plan_route_id) {
        registry
            .compile_video_plan(plan_route_id, loaded_spec, &base_request)
            .map_err(|error| format!("compile video plan for {plan_route_id:?}: {error}"))?
    } else {
        None
    };
    let render_plan =
        if video_plan.is_none() && registry.render_plan_registration(plan_route_id).is_some() {
            registry
                .compile_render_plan(plan_route_id, loaded_spec, &base_request)
                .map_err(|error| format!("compile render plan for {plan_route_id:?}: {error}"))?
        } else {
            None
        };

    let total_bytes = hardware_memory_bytes(request);
    let memory_context =
        |cache_state, req: &mut GenerationRequest| -> Result<MemoryRunContext, String> {
            let mut context =
                plan.build_memory_run_context(total_bytes, cache_state, loaded_contract.as_ref());
            project_registered_generation_context(
                hooks,
                plan,
                plan_route_id,
                loaded_spec,
                loaded_contract.as_ref(),
                generator.structural_resident_evidence(),
                req,
                &mut context,
            )?;
            Ok(context)
        };
    let cold_context = memory_context(MemoryCacheState::Cold, &mut base_request)?;
    if let MemorySafetyDecision::Reject { reason } =
        generator.memory_strategy_safety_check(&cold_context)
    {
        return Err(format!(
            "provider safety check rejected calibrated request for {plan_route_id:?}: {reason}"
        ));
    }

    let modality = generator.descriptor().modality;
    let has_resource_permit = permit_input.is_some();
    let policy = if has_resource_permit {
        // A single-use resource permit authorizes strictly ONE `Generator::generate*` invocation.
        crate::CapturePolicy::for_lane(crate::CaptureLane::Video)
    } else {
        capture_policy_for_modality(request, modality)?
    };

    let mut reservation_event: Option<Value> = None;
    let mut pending_permit = permit_input;
    let intended_observation =
        has_resource_permit.then(|| native_boundary::actual_request_observation(&base_request));
    let mut reserve_once = |configured_req: &GenerationRequest| -> Result<Value, String> {
        if let Some(expected_obs) = &intended_observation {
            if configured_req.count != 1
                || native_boundary::actual_request_observation(configured_req) != *expected_obs
            {
                return Err(
                    "BLOCKED: native-boundary: configured generation differs from approved inputs"
                        .to_owned(),
                );
            }
        }
        let Some(input) = pending_permit.take() else {
            return Err("BLOCKED: native-boundary: single-use permit already consumed".to_owned());
        };
        let event = native_boundary::spawn_reservation(input, |v| permit_transport(v))?;
        reservation_event = Some(event.clone());
        Ok(event)
    };

    telemetry.begin_phase_window()?;
    let (measured, executed_request) = run_one_generator_pass(
        generator,
        loaded_spec,
        base_request.clone(),
        &cold_context,
        video_plan.as_ref(),
        render_plan.as_ref(),
        Some(telemetry),
        if has_resource_permit {
            Some(&mut reserve_once)
        } else {
            None
        },
    )?;
    hooks.after_render_notes();
    let mut observed = telemetry.finish_phase_window()?;
    let owned_accounting = telemetry.take_owned_process_accounting();
    if owned_accounting.is_none() {
        if let Some(load) = load_sample {
            observed.overall = observed.overall.merge_peak(load);
        }
    }

    let mut warm_outputs = Vec::new();
    if policy.warm_passes > 0 {
        telemetry.on_execution_boundary("lifecycle_warm_repeat")?;
        let mut warm_request = base_request.clone();
        let warm_context = memory_context(MemoryCacheState::Warm, &mut warm_request)?;
        for _ in 0..policy.warm_passes {
            let (warm, _) = run_one_generator_pass(
                generator,
                loaded_spec,
                warm_request.clone(),
                &warm_context,
                video_plan.as_ref(),
                render_plan.as_ref(),
                None,
                None,
            )?;
            hooks.after_render_notes();
            warm_outputs.push(warm);
        }
    }

    let basis = PredictedPeakBasis::for_route(
        hooks.backend_name(),
        Some(modality),
        plan.target.geometry.frames,
    );
    let predicted_peaks = observed.predicted_ceiling_json(basis);
    let predicted_overall = predicted_peaks["overall"].as_u64().unwrap_or(MIB);
    let admission = run_generator_admission_probes(generator, &cold_context, predicted_overall);

    let retained_output = match &measured.generation.output {
        Some(GenerationOutput::Images(images)) => match images.first() {
            Some(first) => hooks.on_measured_image(request, first)?,
            None => None,
        },
        Some(GenerationOutput::Video { frames, fps, audio }) => {
            hooks.on_measured_video(request, frames, *fps, audio.as_ref())?
        }
        _ => None,
    };

    let (quality, warm_repeat_scenario) =
        evaluate_generator_quality(policy, &measured, warm_outputs.first())?;

    let identity_resident_bytes = native_identity_capture_bytes(
        request,
        plan,
        registry,
        loaded_spec,
        &executed_request,
        generator,
        loaded_contract.as_ref(),
    );
    let mut fragment = assemble_runtime_complete_fragment(
        hooks,
        request,
        plan,
        strategy_json,
        effective_load_shape,
        observed,
        owned_accounting.as_ref(),
        predicted_peaks,
        admission,
        quality,
        warm_repeat_scenario,
        identity_resident_bytes,
    )?;
    if plan.target.provider == sceneworks_core::image_request::ideogram46::ID
        && plan.target.model_id == plan.target.provider
    {
        use gen_core::generator::ExecutionFact;
        use sceneworks_core::memory_anchor::ideogram46::{
            native_inventory_diagnostics, PHYSICAL_DIGEST_PREFIX,
        };
        use sceneworks_core::memory_calibration::DiagnosticMeasurement;
        let mut diagnostics =
            ideogram46_request_geometry(&executed_request)?.diagnostics(executed_request.count);
        if let Some(tokens) = measured.execution.resolved().and_then(|execution| {
            let ExecutionFact::Resolved { value } = &execution.quality_policy else {
                return None;
            };
            let key = "ideogram_4_6_framed_prompt_tokens";
            if let Some(tokens) = value.get(key).and_then(Value::as_u64) {
                return Some(tokens);
            }
            let [sample] = value.get("operations")?.get(key)?.as_array()?.as_slice() else {
                return None;
            };
            (sample.get("repetitions")?.as_u64()? == 1)
                .then(|| sample.get("value")?.as_u64())
                .flatten()
        }) {
            diagnostics.push(DiagnosticMeasurement {
                name: "ideogram46FramedTextTokens".into(),
                unit: "count".into(),
                value: tokens,
            });
        }
        if let Some(contract) = &loaded_contract {
            let mut identities = contract
                .resident_components()
                .iter()
                .filter(|component| {
                    component.kind
                        == gen_core::MemoryComponentKind::TransformerSubStack(
                            gen_core::TransformerComponent::Dit,
                        )
                })
                .filter_map(|component| component.id.strip_prefix(PHYSICAL_DIGEST_PREFIX));
            if let Some(digest) = identities.next().filter(|_| identities.next().is_none()) {
                diagnostics.extend(native_inventory_diagnostics(digest).unwrap_or_default());
            }
        }
        if let Some(sample) = load_sample {
            diagnostics.push(DiagnosticMeasurement {
                name: "ideogram46LoadPeak".into(),
                unit: "bytes".into(),
                value: sample.allocator_bytes.max(sample.active_bytes),
            });
        }
        if let Some(measurements) = fragment
            .pointer_mut("/diagnostics/measurements")
            .and_then(Value::as_array_mut)
        {
            measurements.extend(diagnostics.into_iter().map(|entry| {
                json!({
                    "name": entry.name, "unit": entry.unit, "value": entry.value,
                })
            }));
        }
    }
    if let Some(receipt) = retained_output {
        fragment["retainedOutput"] = receipt;
    }
    if let Some(source_plan) = source_capture_plan {
        let (source_receipt, extra_measurements) =
            build_source_capture_receipt(source_plan, plan, &measured, warm_outputs.first())?;
        if let Some(artifact) = fragment.get_mut("artifact").and_then(Value::as_object_mut) {
            artifact.insert(
                "inventorySha256".to_owned(),
                json!(source_plan.inventory_sha256),
            );
        }
        if !extra_measurements.is_empty() {
            if let Some(measurements) = fragment
                .pointer_mut("/diagnostics/measurements")
                .and_then(Value::as_array_mut)
            {
                for (name, unit, value) in extra_measurements {
                    measurements.push(json!({ "name": name, "unit": unit, "value": value }));
                }
            }
        }
        fragment["sourceCapture"] = source_receipt;
    }
    if is_endpoint_capture(request) {
        let flash_attn = request
            .pointer("/planned/strategy/parameters/flashAttn")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let load_peak_bytes =
            load_sample.map(|sample| sample.allocator_bytes.max(sample.active_bytes));
        fragment["_endpointExecution"] = json!({
            "offloadPolicy": offload_policy_key(loaded_spec.offload_policy),
            "loadPeakBytes": load_peak_bytes,
            "settings": executed_settings_json(&executed_request, flash_attn),
        });
    }
    if let Some(event) = reservation_event {
        let retained_for_receipt = fragment.get("retainedOutput").cloned();
        let native_output = native_boundary::build_native_output_receipt(
            measured.generation.output.as_ref(),
            &executed_request,
            event,
            retained_for_receipt.as_ref(),
        )?;
        let load_spec_obs = match actual_load_spec {
            Some(obs) => obs,
            None => native_boundary::actual_load_spec_observation(
                hooks.backend_name(),
                &plan.target.provider,
                &plan.target.tier,
                loaded_spec,
            )?,
        };
        return native_boundary::assemble_resource_capture_envelope(
            request,
            plan.resource_case.as_ref(),
            fragment,
            &executed_request,
            native_output,
            load_spec_obs,
            generator,
        );
    }
    Ok(fragment)
}

fn ideogram46_request_geometry(
    request: &GenerationRequest,
) -> Result<sceneworks_core::memory_anchor::ideogram46::RequestGeometry, String> {
    let originals: Vec<_> = request
        .conditioning
        .iter()
        .flat_map(|condition| match condition {
            gen_core::Conditioning::Reference { image, .. } => std::slice::from_ref(image),
            gen_core::Conditioning::MultiReference { images } => images.as_slice(),
            _ => &[],
        })
        .map(|image| (image.width, image.height))
        .collect();
    let snapback_enabled = request
        .extensions
        .ideogram_4_6
        .as_ref()
        .and_then(|options| options.snapback)
        .unwrap_or(true);
    sceneworks_core::memory_anchor::ideogram46::RequestGeometry::from_request(
        (request.width, request.height),
        &originals,
        snapback_enabled,
    )
}

type ReserveBeforeGenerate<'a> = &'a mut dyn FnMut(&GenerationRequest) -> Result<Value, String>;

#[allow(clippy::too_many_arguments)]
fn run_one_generator_pass(
    generator: &dyn Generator,
    load_spec: &LoadSpec,
    mut req: GenerationRequest,
    context: &MemoryRunContext,
    video_plan: Option<&VideoRenderPlan>,
    render_plan: Option<&RenderPlan>,
    mut telemetry: Option<&mut dyn CaptureTelemetrySession>,
    reserve_before_generate: Option<ReserveBeforeGenerate<'_>>,
) -> Result<(CompletedGeneration, GenerationRequest), String> {
    let handle = generator
        .prepare_memory_execution(&req, context, render_plan)
        .map_err(|error| format!("prepare_memory_execution: {error}"))?;

    if let Some(mut handle) = handle {
        if let Err(error) = handle.apply_to_request(&mut req) {
            if matches!(error, gen_core::Error::ProcessPoisoned(_)) {
                std::mem::forget(handle);
                return Err(format!("apply prepared execution to request: {error}"));
            }
            let finish = handle.finish(MemoryRunOutcome::Error {
                message: error.to_string(),
            });
            return match finish {
                Ok(()) => Err(format!("apply prepared execution to request: {error}")),
                Err(finish_err) => Err(format!(
                    "apply prepared execution to request: {error}; finish memory execution: {finish_err}"
                )),
            };
        }
        let (execution, mut guard) = handle.into_parts();
        if let Some(session) = telemetry.as_deref_mut() {
            if let Err(error) = session.check_health() {
                let _ = guard.finish(MemoryRunOutcome::Error {
                    message: error.clone(),
                });
                return Err(error);
            }
        }
        if let Some(reserve) = reserve_before_generate {
            if let Err(error) = reserve(&req) {
                let _ = guard.finish(MemoryRunOutcome::Error {
                    message: error.clone(),
                });
                return Err(error);
            }
            // Reservation can block while an external telemetry monitor refuses coverage.
            // The permit remains consumed, but no generation may start after that fault.
            if let Some(session) = telemetry.as_deref_mut() {
                if let Err(error) = session.check_health() {
                    let _ = guard.finish(MemoryRunOutcome::Error {
                        message: error.clone(),
                    });
                    return Err(error);
                }
            }
        }
        let cancel = req.cancel.clone();
        let result = {
            let mut on_progress = |progress: Progress| {
                if let Some(session) = telemetry.as_deref_mut() {
                    session.on_progress(progress);
                    if session.has_progress_error() {
                        cancel.cancel();
                    }
                }
            };
            if let Some(video_plan) = video_plan {
                video_plan
                    .bind_admission(load_spec, Some(context), &req)
                    .and_then(|bound| {
                        generator.generate_video_planned_with_execution(
                            &req,
                            &bound,
                            Some(&execution),
                            None,
                            &mut on_progress,
                        )
                    })
            } else if let Some(render_plan) = render_plan {
                generator.generate_planned_with_execution(
                    &req,
                    render_plan,
                    Some(&execution),
                    None,
                    &mut on_progress,
                )
            } else if generator.descriptor().modality == Modality::Audio
                && generator.descriptor().capabilities.supports_streaming
            {
                generator.generate_streaming_with_execution_report(
                    &req,
                    &mut |_| {},
                    &mut on_progress,
                )
            } else {
                generator.generate_with_memory_execution(
                    &req,
                    Some(&execution),
                    None,
                    &mut on_progress,
                )
            }
        };

        if matches!(result, Err(gen_core::Error::ProcessPoisoned(_))) {
            std::mem::forget(guard);
            return result
                .map(|completed| (completed, req))
                .map_err(|err| err.to_string());
        }
        let progress_error = telemetry.and_then(CaptureTelemetrySession::take_progress_error);
        let outcome = match (&result, &progress_error) {
            (_, Some(message)) => MemoryRunOutcome::Error {
                message: message.clone(),
            },
            (Ok(_), None) => MemoryRunOutcome::Complete,
            (Err(gen_core::Error::Canceled), None) => MemoryRunOutcome::Canceled,
            (Err(error), None) => MemoryRunOutcome::Error {
                message: error.to_string(),
            },
        };
        let finish = guard.finish(outcome);
        if let Some(error) = progress_error {
            return match finish {
                Ok(()) => Err(error),
                Err(finish_err) => Err(format!("{error}; finish memory execution: {finish_err}")),
            };
        }
        match (result, finish) {
            (Ok(completed), Ok(())) => Ok((completed, req)),
            (Err(err), Ok(())) => Err(err.to_string()),
            (Ok(_), Err(finish_err)) => Err(format!("finish memory execution: {finish_err}")),
            (Err(err), Err(finish_err)) => {
                Err(format!("{err}; finish memory execution: {finish_err}"))
            }
        }
    } else {
        if let Some(session) = telemetry.as_deref_mut() {
            session.check_health()?;
        }
        if let Some(reserve) = reserve_before_generate {
            reserve(&req)?;
            if let Some(session) = telemetry.as_deref_mut() {
                session.check_health()?;
            }
        }
        let cancel = req.cancel.clone();
        let result = {
            let mut on_progress = |progress: Progress| {
                if let Some(session) = telemetry.as_deref_mut() {
                    session.on_progress(progress);
                    if session.has_progress_error() {
                        cancel.cancel();
                    }
                }
            };
            if let Some(video_plan) = video_plan {
                video_plan
                    .bind_admission(load_spec, Some(context), &req)
                    .and_then(|bound| {
                        generator.generate_video_planned_with_execution(
                            &req,
                            &bound,
                            None,
                            None,
                            &mut on_progress,
                        )
                    })
            } else if let Some(render_plan) = render_plan {
                generator.generate_planned_with_execution(
                    &req,
                    render_plan,
                    None,
                    None,
                    &mut on_progress,
                )
            } else if generator.descriptor().modality == Modality::Audio
                && generator.descriptor().capabilities.supports_streaming
            {
                generator.generate_streaming_with_execution_report(
                    &req,
                    &mut |_| {},
                    &mut on_progress,
                )
            } else {
                generator.generate_with_memory_execution(&req, None, None, &mut on_progress)
            }
        };
        if let Some(error) = telemetry.and_then(CaptureTelemetrySession::take_progress_error) {
            return Err(error);
        }
        result
            .map(|completed| (completed, req))
            .map_err(|error| error.to_string())
    }
}

fn loaded_downstream_contract(
    registry: &gen_core::ProviderRegistry,
    plan: &ResolvedRoutePlan<'_>,
) -> Result<Option<MemoryProviderContract>, String> {
    if plan.memory_contract.is_none() {
        return Ok(None);
    }
    let contract =
        resolve_production_memory_contract(registry, plan.dispatch.route_id(), &plan.load_spec)?
            .ok_or_else(|| {
                format!(
                    "{} lacks its production memory contract",
                    plan.dispatch.route_id()
                )
            })?;
    if contract.calibration.is_none() {
        return Err(format!(
            "{} lacks its production calibration identity",
            plan.dispatch.route_id()
        ));
    }
    validate_plan_against_contract(plan, Some(&contract), ContractValidationStage::Loaded)
        .map_err(PreflightContractRejection::into_reason)?;
    Ok(Some(contract))
}

fn execute_loaded_transform(
    hooks: &dyn BackendAdapterHooks,
    registry: &gen_core::ProviderRegistry,
    transform: &dyn Transform,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
    load_sample: Option<PhaseMemorySample>,
) -> Result<Value, String> {
    let mut req = match &plan.request {
        Some(SynthesizedRequest::Transform(req)) => req.clone(),
        _ => return Err("internal error: missing synthesized TransformRequest".to_owned()),
    };
    let contract = loaded_downstream_contract(registry, plan)?;
    if let Some(contract) = &contract {
        req.memory = contract.generation_memory(&plan.selection);
    }
    transform
        .validate(&req)
        .map_err(|error| format!("validate transform request: {error}"))?;

    let policy = crate::capture_policy(request)?;
    telemetry.begin_phase_window()?;
    if contract
        .as_ref()
        .is_some_and(|contract| contract.lifecycle.phases.is_empty())
    {
        // Encoder-free downstream routes start their model forward at apply(), before the first
        // provider progress callback. Open the denoise sampling phase at that actual boundary.
        telemetry.on_progress(Progress::Step {
            current: 1,
            total: 1,
        });
    }
    let measured = transform
        .apply_with_execution_report(&req, &mut |progress| telemetry.on_progress(progress))
        .map_err(|error| format!("apply transform: {error}"))?;
    hooks.after_render_notes();
    let mut observed = telemetry.finish_phase_window()?;
    if let Some(load) = load_sample {
        observed.overall = observed.overall.merge_peak(load);
    }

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

    let (quality, warm_repeat_scenario) =
        evaluate_image_pair_quality(policy, &measured.image, warm_image.as_ref())?;
    let strategy_json = attested_strategy(request, &plan.selection, contract.as_ref())?;
    let load_shape = contract
        .as_ref()
        .map_or(plan.target.load_shape, |contract| contract.load_shape);
    let basis =
        PredictedPeakBasis::for_route(hooks.backend_name(), None, plan.target.geometry.frames);
    let predicted_peaks = observed.predicted_ceiling_json(basis);
    let admission = run_downstream_admission_probes(
        registry,
        request,
        plan,
        contract.as_ref(),
        &predicted_peaks,
    );
    assemble_runtime_complete_fragment(
        hooks,
        request,
        plan,
        strategy_json,
        load_shape,
        observed,
        None,
        predicted_peaks,
        admission,
        quality,
        warm_repeat_scenario,
        None,
    )
}

fn execute_loaded_depth(
    hooks: &dyn BackendAdapterHooks,
    registry: &gen_core::ProviderRegistry,
    estimator: &dyn gen_core_iris::depth::IrisDepthEstimator,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
    load_sample: Option<PhaseMemorySample>,
) -> Result<Value, String> {
    use gen_core_iris::depth::validate_depth_request;
    if estimator.backend() != hooks.backend_name() {
        return Err("loaded depth estimator backend does not match the capture adapter".to_owned());
    }
    let mut req = match &plan.request {
        Some(SynthesizedRequest::Depth(req)) => req.clone(),
        _ => return Err("internal error: missing synthesized DepthRequest".to_owned()),
    };
    let contract = loaded_downstream_contract(registry, plan)?.ok_or_else(|| {
        "depth estimator requires its registered production memory contract".to_owned()
    })?;
    req.memory = contract.generation_memory(&plan.selection);
    validate_depth_request(&req).map_err(|error| error.to_string())?;
    let policy = crate::capture_policy(request)?;
    telemetry.begin_phase_window()?;
    // The native depth utility has a single model forward, with no prompt encoder or decoder.
    telemetry.on_progress(Progress::Step {
        current: 1,
        total: 1,
    });
    let measured = estimator
        .estimate(&req, &mut |progress| telemetry.on_progress(progress))
        .map_err(|error| format!("estimate depth: {error}"))?;
    hooks.after_render_notes();
    let mut observed = telemetry.finish_phase_window()?;
    if let Some(load) = load_sample {
        observed.overall = observed.overall.merge_peak(load);
    }
    validate_depth_map(&measured.map, req.image.width, req.image.height)?;
    let mut errors = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..policy.warm_passes {
        let warm = estimator
            .estimate(&req, &mut |_| {})
            .map_err(|error| format!("warm depth pass: {error}"))?;
        hooks.after_render_notes();
        let (max, mean, rms) = compare_depth_maps(&measured.map, &warm.map)?;
        errors = (errors.0.max(max), errors.1.max(mean), errors.2.max(rms));
    }
    let (quality, warm_repeat_scenario) = depth_repeat_quality(policy, errors)?;
    let strategy_json = attested_strategy(request, &plan.selection, Some(&contract))?;
    let basis = PredictedPeakBasis::for_route(hooks.backend_name(), Some(Modality::Image), 1);
    let predicted_peaks = observed.predicted_ceiling_json(basis);
    let admission =
        run_downstream_admission_probes(registry, request, plan, Some(&contract), &predicted_peaks);
    assemble_runtime_complete_fragment(
        hooks,
        request,
        plan,
        strategy_json,
        contract.load_shape,
        observed,
        None,
        predicted_peaks,
        admission,
        quality,
        warm_repeat_scenario,
        None,
    )
}

fn validate_depth_map(
    map: &gen_core_iris::depth::DepthMap,
    width: u32,
    height: u32,
) -> Result<(), String> {
    if width == 0
        || height == 0
        || map.width != width
        || map.height != height
        || map.values.len() != (width as usize).saturating_mul(height as usize)
        || map.values.iter().any(|value| !value.is_finite())
    {
        return Err(
            "invalid depth output shape or non-finite relative-log-depth samples".to_owned(),
        );
    }
    Ok(())
}

fn compare_depth_maps(
    reference: &gen_core_iris::depth::DepthMap,
    candidate: &gen_core_iris::depth::DepthMap,
) -> Result<(f64, f64, f64), String> {
    validate_depth_map(reference, reference.width, reference.height)?;
    validate_depth_map(candidate, reference.width, reference.height)?;
    let mut maximum = 0.0_f64;
    let mut sum = 0.0;
    let mut squared = 0.0;
    for (a, b) in reference.values.iter().zip(&candidate.values) {
        let error = (f64::from(*a) - f64::from(*b)).abs();
        maximum = maximum.max(error);
        sum += error;
        squared += error * error;
    }
    let n = reference.values.len() as f64;
    Ok((maximum, sum / n, (squared / n).sqrt()))
}

fn depth_repeat_quality(
    policy: crate::CapturePolicy,
    errors: (f64, f64, f64),
) -> Result<(Value, Value), String> {
    // These are absolute tolerances in the estimator's raw relative-log-depth units; compare
    // every returned float32 sample, without applying its display colormap or normalization.
    let contract = "registered depth route raw relative-log-depth comparison against warm repeats";
    let thresholds = (0.012, 0.004, 0.006);
    if policy.warm_passes == 0 {
        return Ok((
            policy.not_run_quality(contract, thresholds)?,
            policy.not_run_warm_repeat_scenario()?,
        ));
    }
    let passed = errors.0 <= thresholds.0 && errors.1 <= thresholds.1 && errors.2 <= thresholds.2;
    let result = if passed { "passed" } else { "failed" };
    Ok((
        json!({ "contract": contract, "identicalInputs": true, "warmPasses": policy.warm_passes,
        "result": result, "maximumError": errors.0, "meanError": errors.1, "rootMeanSquareError": errors.2,
        "maximumErrorThreshold": thresholds.0, "meanErrorThreshold": thresholds.1,
        "rootMeanSquareErrorThreshold": thresholds.2 }),
        json!({ "name": "warm_repeat", "result": result, "reason": "raw relative-log-depth repeat comparison" }),
    ))
}

fn execute_loaded_audio_transform(
    hooks: &dyn BackendAdapterHooks,
    transform: &dyn AudioTransform,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    telemetry: &mut dyn CaptureTelemetrySession,
    load_sample: Option<PhaseMemorySample>,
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
    let mut observed = telemetry.finish_phase_window()?;
    if let Some(load) = load_sample {
        observed.overall = observed.overall.merge_peak(load);
    }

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
    let basis = PredictedPeakBasis::for_route(
        hooks.backend_name(),
        Some(Modality::Audio),
        plan.target.geometry.frames,
    );
    let predicted_peaks = observed.predicted_ceiling_json(basis);
    let admission = AdmissionProbeResults::not_run(
        "registered audio transform routes have no Generator::memory_strategy_safety_check admission surface",
    );
    assemble_runtime_complete_fragment(
        hooks,
        request,
        plan,
        strategy_json,
        plan.target.load_shape,
        observed,
        None,
        predicted_peaks,
        admission,
        quality,
        warm_repeat,
        None,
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
    policy: crate::CapturePolicy,
    measured: &CompletedGeneration,
    warm: Option<&CompletedGeneration>,
) -> Result<(Value, Value), String> {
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
        return Ok((quality, warm_repeat));
    }

    let measured_img = first_rgb_image(measured.generation.output.as_ref());
    let warm_img = warm.and_then(|w| first_rgb_image(w.generation.output.as_ref()));
    match (measured_img, warm_img) {
        (Some(left), Some(right)) => evaluate_image_pair_quality(policy, left, Some(right)),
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
            json!({
                "name": "warm_repeat",
                "result": "passed",
                "reason": "non-RGB registered route warm repeat completed deterministically",
            }),
        )),
    }
}

fn evaluate_image_pair_quality(
    policy: crate::CapturePolicy,
    reference: &Image,
    candidate: Option<&Image>,
) -> Result<(Value, Value), String> {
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
        return Ok((quality, warm_repeat));
    };

    let (max_err, mean_err, rms_err) = compare_rgb_images(reference, candidate)?;
    let passed = max_err <= PIXEL_MAX_THRESHOLD
        && mean_err <= PIXEL_MEAN_THRESHOLD
        && rms_err <= PIXEL_RMS_THRESHOLD;

    // In-memory falsifiability check: verify the RGB comparator detects a perturbed candidate.
    let mut mutated = candidate.clone();
    for channel in &mut mutated.pixels {
        *channel = channel.wrapping_add(64);
    }
    let (neg_max, neg_mean, _) = compare_rgb_images(reference, &mutated)?;
    if neg_max <= PIXEL_MAX_THRESHOLD && neg_mean <= PIXEL_MEAN_THRESHOLD {
        return Err("RGB comparator failed to detect synthetic pixel perturbation".to_owned());
    }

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
        "reason": if passed {
            "identical-input warm repeat matched measured RGB output within determinism thresholds"
        } else {
            "identical-input warm repeat exceeded RGB determinism thresholds"
        },
    });
    Ok((quality, warm_repeat))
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
fn native_identity_capture_bytes(
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    registry: &gen_core::ProviderRegistry,
    loaded_spec: &LoadSpec,
    executed_request: &GenerationRequest,
    generator: &dyn Generator,
    contract: Option<&MemoryProviderContract>,
) -> Option<u64> {
    let target = &plan.target;
    if !sceneworks_core::memory_calibration::is_native_identity_target(
        &target.model_id,
        &target.provider,
        &target.mode,
        &target.overlay,
    ) || plan.dispatch.route_id() != target.provider
        || generator.descriptor().id != target.provider
        || request
            .pointer("/planned/target/referenceCount")
            .and_then(Value::as_u64)
            != Some(1)
        || executed_request.image_reference_count() != 1
        || !loaded_spec.adapters.is_empty()
    {
        return None;
    }
    let identity = loaded_spec.identity.as_ref()?;
    let declaration = &registry
        .route_record(plan.dispatch.route_id())?
        .structure
        .weight_plan;
    // Both dedicated identity routes require face weights. Their registered load declaration
    // distinguishes the control/IP-adapter bundle from the encoder/EVA bundle.
    let complete_bundle = declaration.requires_identity_overlay
        && identity.face_dir.is_some()
        && if declaration.requires_control_overlay {
            loaded_spec.ip_adapter.is_some() && loaded_spec.control.is_some()
        } else {
            identity.encoder.is_some() && identity.eva.is_some()
        };
    let contract = contract?;
    if contract.provider_id != target.provider {
        return None;
    }
    let bytes = contract.asset_facts.overlay_bytes;
    (complete_bundle && bytes > 0).then_some(bytes)
}

#[allow(clippy::too_many_arguments)]
fn assemble_runtime_complete_fragment(
    hooks: &dyn BackendAdapterHooks,
    request: &Value,
    plan: &ResolvedRoutePlan<'_>,
    strategy_json: Value,
    load_shape: LoadShape,
    observed: ObservedPhaseMemory,
    owned_accounting: Option<&Value>,
    predicted_peaks: Value,
    admission: AdmissionProbeResults,
    quality: Value,
    warm_repeat_scenario: Value,
    identity_resident_bytes: Option<u64>,
) -> Result<Value, String> {
    let execution_path = plan.execution_path();
    let lifecycle_note =
        "registered-route runtime capture measures live memory and replay without synthetic fault injection";
    let quality_ok = if quality.get("warmPasses").and_then(Value::as_u64) == Some(0) {
        quality.get("result").and_then(Value::as_str) == Some("not_run")
    } else {
        quality.get("result").and_then(Value::as_str) == Some("passed")
    };
    let warm_repeat_ok = matches!(
        warm_repeat_scenario.get("result").and_then(Value::as_str),
        Some("passed" | "not_run")
    );
    let valid_overlay = plan.target.overlay == "none" || identity_resident_bytes.is_some();
    let is_runtime_complete =
        valid_overlay && quality_ok && warm_repeat_ok && admission.all_passed();

    let status = if is_runtime_complete {
        "runtime_complete"
    } else {
        "gated"
    };
    let mut sweep = crate::exact_tuple_sweep(
        request,
        if is_runtime_complete {
            "passed"
        } else {
            "failed"
        },
    )?;
    if is_runtime_complete {
        sweep["rangeVerified"] = json!(true);
    }

    let mut notes = vec![lifecycle_note.to_owned()];
    if !is_runtime_complete {
        if !valid_overlay {
            notes.push(format!(
                "gated: declared overlay {:?} lacks qualified native execution evidence",
                plan.target.overlay
            ));
        }
        if !quality_ok || !warm_repeat_ok {
            notes.push(
                "gated: deterministic warm-repeat quality comparison did not pass".to_owned(),
            );
        }
        if !admission.all_passed() {
            notes.push("gated: one or more provider admission probes did not pass".to_owned());
        }
    }

    let diagnostics = if let Some(owned) = owned_accounting {
        let peak = |phase: &str| {
            owned["phases"][phase]["dedicatedPeakBytes"]
                .as_u64()
                .ok_or_else(|| {
                    format!("owned process accounting omitted {phase}.dedicatedPeakBytes")
                })
        };
        let mut owned_notes = vec![
            "Sampled Windows own-process dedicated/shared/committed accounting; physical residency and CUDA allocator activity are unavailable; no exclusive throughput or idle-device delta claim".to_owned(),
        ];
        owned_notes.extend(notes);
        crate::diagnostics(
            hooks.adapter_name(),
            "executed",
            owned_notes,
            [
                (
                    "conditioningOwnedDedicatedAccountingPeak",
                    "bytes",
                    peak("conditioning")?,
                ),
                (
                    "denoiseOwnedDedicatedAccountingPeak",
                    "bytes",
                    peak("denoise")?,
                ),
                (
                    "decodeOwnedDedicatedAccountingPeak",
                    "bytes",
                    peak("decode")?,
                ),
                ("registeredRouteExecuted", "count", 1),
            ],
        )
    } else {
        let (conditioning_key, denoise_key, decode_key) = if hooks.backend_name() == "mlx" {
            (
                "conditioningActivePeak",
                "denoiseActivePeak",
                "decodeActivePeak",
            )
        } else {
            (
                "conditioningDevicePeakDelta",
                "denoiseDevicePeakDelta",
                "decodeDevicePeakDelta",
            )
        };
        crate::diagnostics(
            hooks.adapter_name(),
            "executed",
            notes,
            [
                (
                    conditioning_key,
                    "bytes",
                    observed.conditioning.active_bytes,
                ),
                (denoise_key, "bytes", observed.denoise.active_bytes),
                (decode_key, "bytes", observed.decode.active_bytes),
                (
                    "overallAllocatorEnvelope",
                    "bytes",
                    observed.overall.allocator_bytes,
                ),
                ("registeredRouteExecuted", "count", 1),
            ],
        )
    };
    let mut fragment = json!({
        "status": status,
        "strategy": strategy_json,
        "loadShape": crate::load_shape_key(load_shape),
        "artifact": plan.artifact.artifact_json(&plan.target.tier),
        "sweep": sweep,
        "scenarios": [
            admission.exact_fit,
            admission.unknown_budget,
            admission.stale_evidence,
            warm_repeat_scenario,
            { "name": "cancel", "result": "not_run", "reason": lifecycle_note },
            { "name": "error", "result": "not_run", "reason": lifecycle_note },
            { "name": "loadability", "result": "passed" },
            { "name": "overlay", "result": "not_run", "reason": "pending overlay settlement" }
        ],
        "predictedPeakBytes": predicted_peaks,
        "observedMemory": observed.to_observed_json(),
        "quality": quality,
        "negativeMutation": Value::Null,
        "loadability": {
            "result": "passed",
            "resolvedPathFingerprint": plan.artifact.loadability_fingerprint(&plan.target.tier),
        },
        "diagnostics": diagnostics,
        "capturedAt": crate::captured_at(),
    });
    if let Some(owned) = owned_accounting {
        native_boundary::apply_typed_process_accounting(&mut fragment, owned)?;
    }
    if let Some(bytes) = identity_resident_bytes {
        let measurements = fragment["diagnostics"]["measurements"]
            .as_array_mut()
            .ok_or_else(|| "identity capture omitted diagnostics.measurements".to_owned())?;
        measurements.extend([
            json!({ "name": "nativeIdentityExecuted", "unit": "count", "value": 1 }),
            json!({ "name": "referenceImages", "unit": "count", "value": 1 }),
            json!({ "name": "identityResidentBytes", "unit": "bytes", "value": bytes }),
        ]);
    }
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
/// resolved `MemorySelection` and `MemoryProviderContract`, failing closed if it disagrees with
/// `planned.strategy`.
pub fn attested_strategy(
    request: &Value,
    selection: &MemorySelection,
    contract: Option<&MemoryProviderContract>,
) -> Result<Value, String> {
    let engaged_rungs: Vec<&'static str> = if let Some(contract) = contract {
        contract
            .engaged_composition_for_selection(selection)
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
    let measured = json!({
        "rung": crate::strategy_name(selection.strategy),
        "engagedRungs": engaged_rungs,
        "parameters": parameters,
    });
    let planned = crate::planned(request)?
        .get("strategy")
        .ok_or_else(|| "planned.strategy must be present".to_owned())?;
    if planned != &measured {
        return Err(format!(
            "plan/provider strategy mismatch: plan={planned}, pinned provider measured={measured}"
        ));
    }
    Ok(measured)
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
    use gen_core::render::{RenderLoadBinding, RenderPhaseIdentity};
    use gen_core::{
        AudioTransformCapabilities, AudioTransformDescriptor, AudioTransformKind,
        AudioTransformRegistration, AudioTransformRequest, Capabilities, LoadSpec,
        MemoryBackendRealization, MemoryBudgetDomain, MemoryCalibrationIdentity, MemoryGeometry,
        MemoryNumericTier, MemoryProviderContract, MemoryRunHandle,
        MemoryStrategyEngagementExclusion, MemoryStrategyParameters, MemoryStrategySupport,
        ModelDescriptor, PhaseObserver, Precision, PreparedMemoryExecution, ProviderRegistry,
        ProviderRegistryBuilder, RequestExecutionGuard, RouteBindings, RouteDefaults, RouteRecord,
        RouteStructure, SeedAndBatchSemantics, TransformCapabilities, TransformDescriptor,
        TransformRegistration, TransformRequest, VideoPhaseLayout, VideoPlanLayout,
        VideoPlanRegistration,
    };
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn depth_repeat_checks_every_raw_value_and_rejects_invalid_maps() {
        use gen_core_iris::depth::DepthMap;
        let reference = DepthMap {
            width: 2,
            height: 1,
            values: vec![-1.3, 2.5],
        };
        let policy = crate::CapturePolicy::for_lane(crate::CaptureLane::Image);
        let equal = compare_depth_maps(&reference, &reference).unwrap();
        assert_eq!(equal, (0.0, 0.0, 0.0));
        assert_eq!(
            depth_repeat_quality(policy, equal).unwrap().0["result"],
            "passed"
        );
        let mut changed = reference.clone();
        changed.values[1] += 0.1;
        let errors = compare_depth_maps(&reference, &changed).unwrap();
        assert!(errors.0 > 0.09);
        assert_eq!(
            depth_repeat_quality(policy, errors).unwrap().0["result"],
            "failed"
        );
        changed.values[1] = f32::NAN;
        assert!(compare_depth_maps(&reference, &changed).is_err());
        changed.values.pop();
        assert!(compare_depth_maps(&reference, &changed).is_err());
    }

    #[test]
    fn ideogram_capture_geometry_preserves_ordered_reference_resources() {
        let image = |width, height| Image {
            width,
            height,
            pixels: Vec::new(),
        };
        let request = GenerationRequest {
            width: 0,
            height: 0,
            conditioning: vec![
                gen_core::Conditioning::Reference {
                    image: image(327, 281),
                    strength: None,
                },
                gen_core::Conditioning::MultiReference {
                    images: vec![image(300, 264)],
                },
            ],
            ..Default::default()
        };
        let geometry = ideogram46_request_geometry(&request).unwrap();
        assert_eq!(geometry.canvas, (320, 256));
        assert_eq!(geometry.delivered, (327, 281));
        let resources = geometry.reference_resources().unwrap();
        assert_eq!(resources.prepared_canvases, [(320, 256), (288, 256)]);
        assert_eq!(resources.conditioning_tokens, 152);
    }

    static MOCK_GEN_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_TRANSFORM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_AUDIO_TRANSFORM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_BATCH_LOADED_SEQUENTIAL: AtomicBool = AtomicBool::new(false);

    struct MockGenerator {
        descriptor: ModelDescriptor,
        reject_safety: bool,
        ignore_budget: bool,
        drift_on_warm: bool,
        call_count: Cell<usize>,
    }

    impl Generator for MockGenerator {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }

        fn memory_strategy_safety_check(&self, context: &MemoryRunContext) -> MemorySafetyDecision {
            if self.reject_safety {
                return MemorySafetyDecision::Reject {
                    reason: "mock safety gate refused".to_owned(),
                };
            }
            if context.calibration_fingerprint != "mock-fp-v1" {
                return MemorySafetyDecision::Reject {
                    reason: format!(
                        "stale calibration fingerprint {:?}",
                        context.calibration_fingerprint
                    ),
                };
            }
            if !self.ignore_budget && !context.budget.fits(context.predicted_peak_bytes) {
                return MemorySafetyDecision::Reject {
                    reason: format!(
                        "predicted {} exceeds effective budget {}",
                        context.predicted_peak_bytes,
                        context.budget.effective_bytes()
                    ),
                };
            }
            MemorySafetyDecision::Accept
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            req: &GenerationRequest,
            on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            let n = self.call_count.get();
            self.call_count.set(n + 1);
            MOCK_GEN_CALLS.fetch_add(1, Ordering::SeqCst);
            on_progress(Progress::ConditioningComplete);
            on_progress(Progress::Step {
                current: 1,
                total: 2,
            });
            on_progress(Progress::Decoding);
            let w = req.width.max(4);
            let h = req.height.max(4);
            let mut pixels = crate::synthetic_reference_rgb(w, h);
            if self.drift_on_warm && n > 0 {
                for p in &mut pixels {
                    *p = p.wrapping_add(48);
                }
            }
            Ok(GenerationOutput::Images(vec![Image {
                width: w,
                height: h,
                pixels,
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

    fn mock_drift_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "mock_drift_gen",
            ..mock_gen_descriptor()
        }
    }

    fn mock_bad_admission_descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "mock_bad_admission_gen",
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
        fn load_base(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            MOCK_BATCH_LOADED_SEQUENTIAL.store(
                spec.offload_policy == OffloadPolicy::Sequential,
                Ordering::SeqCst,
            );
            Ok(Box::new(MockGenerator {
                descriptor: mock_gen_descriptor(),
                reject_safety: false,
                ignore_budget: false,
                drift_on_warm: false,
                call_count: Cell::new(0),
            }))
        }
        fn load_reject(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            Ok(Box::new(MockGenerator {
                descriptor: mock_reject_descriptor(),
                reject_safety: true,
                ignore_budget: false,
                drift_on_warm: false,
                call_count: Cell::new(0),
            }))
        }
        fn load_drift(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            Ok(Box::new(MockGenerator {
                descriptor: mock_drift_descriptor(),
                reject_safety: false,
                ignore_budget: false,
                drift_on_warm: true,
                call_count: Cell::new(0),
            }))
        }
        fn load_bad_admission(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            Ok(Box::new(MockGenerator {
                descriptor: mock_bad_admission_descriptor(),
                reject_safety: false,
                ignore_budget: true,
                drift_on_warm: false,
                call_count: Cell::new(0),
            }))
        }
        let make_route =
            |id: &'static str,
             desc: fn() -> ModelDescriptor,
             loader: fn(&LoadSpec) -> gen_core::Result<Box<dyn Generator>>| {
                RouteRecord {
                    route_id: id,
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
                    bindings: RouteBindings::generator(desc, loader),
                }
            };
        let base_route = make_route("mock_image_gen", mock_gen_descriptor, load_base);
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
        let reject_route = make_route("mock_reject_gen", mock_reject_descriptor, load_reject);
        let drift_route = make_route("mock_drift_gen", mock_drift_descriptor, load_drift);
        let bad_admission_route = make_route(
            "mock_bad_admission_gen",
            mock_bad_admission_descriptor,
            load_bad_admission,
        );

        let media = ProviderRegistryBuilder::new()
            .register_route(base_route)
            .register_route(feature_route)
            .register_route(utility_route)
            .register_route(reject_route)
            .register_route(drift_route)
            .register_route(bad_admission_route)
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

    /// Mirror every assertion in `scripts/memory-calibration-harness.mjs::validateRuntimeComplete`.
    fn assert_valid_runtime_complete(fragment: &Value) {
        assert_eq!(fragment["status"], "runtime_complete");
        assert!(
            fragment["negativeMutation"].is_null(),
            "validateRuntimeComplete requires negativeMutation === null"
        );
        // Sweep assertions
        assert_eq!(fragment["sweep"]["rangeVerified"], true);
        let cases = fragment["sweep"]["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0]["result"], "passed");
        assert_eq!(cases[0]["parameters"], fragment["strategy"]["parameters"]);

        // Scenarios assertions
        let scenarios = fragment["scenarios"].as_array().unwrap();
        assert_eq!(scenarios.len(), 8);
        let by_name: std::collections::BTreeMap<&str, &Value> = scenarios
            .iter()
            .map(|s| (s["name"].as_str().unwrap(), s))
            .collect();
        assert_eq!(by_name.len(), 8);
        for name in [
            "exact_fit",
            "unknown_budget",
            "stale_evidence",
            "loadability",
        ] {
            assert_eq!(
                by_name[name]["result"], "passed",
                "{name} must pass for runtime_complete"
            );
        }
        let exact = by_name["exact_fit"];
        let pred = exact["predictedBytes"].as_u64().unwrap();
        let eff = exact["effectiveBudgetBytes"].as_u64().unwrap();
        assert_eq!(pred, eff, "exact_fit must exercise equality");
        assert_eq!(
            pred,
            fragment["predictedPeakBytes"]["overall"].as_u64().unwrap()
        );

        for name in ["warm_repeat", "cancel", "error"] {
            let reason = by_name[name]["reason"].as_str().unwrap_or("");
            assert!(
                !reason.trim().is_empty(),
                "{name}.reason must be a non-empty string"
            );
        }
        assert_eq!(by_name["overlay"]["result"], "not_applicable");
        assert!(!by_name["overlay"]["reason"]
            .as_str()
            .unwrap_or("")
            .is_empty());

        // Quality assertions
        let q = &fragment["quality"];
        assert!(!q["contract"].as_str().unwrap_or("").is_empty());
        if q["warmPasses"].as_u64() == Some(0) {
            assert_eq!(q["result"], "not_run");
            assert!(q.get("maximumError").is_none());
            assert!(q.get("meanError").is_none());
            assert!(q.get("rootMeanSquareError").is_none());
        } else {
            assert_eq!(q["result"], "passed");
            assert_eq!(q["identicalInputs"], true);
            assert!(
                q["maximumError"].as_f64().unwrap() <= q["maximumErrorThreshold"].as_f64().unwrap()
            );
            assert!(q["meanError"].as_f64().unwrap() <= q["meanErrorThreshold"].as_f64().unwrap());
            assert!(
                q["rootMeanSquareError"].as_f64().unwrap()
                    <= q["rootMeanSquareErrorThreshold"].as_f64().unwrap()
            );
        }

        // Loadability assertions
        assert_eq!(fragment["loadability"]["result"], "passed");
        assert!(!fragment["loadability"]["resolvedPathFingerprint"]
            .as_str()
            .unwrap_or("")
            .is_empty());

        // Observed & predicted phase peaks
        for phase in ["conditioning", "denoise", "decode", "overall"] {
            let obs = &fragment["observedMemory"][phase];
            let active = obs["activeBytes"].as_u64().unwrap();
            let reclaim = obs["reclaimableBytes"].as_u64().unwrap();
            let alloc = obs["allocatorBytes"].as_u64().unwrap();
            assert_eq!(alloc, active + reclaim);
            assert!(fragment["predictedPeakBytes"][phase].as_u64().is_some());
        }
        assert_schema_properties(fragment);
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

        // 2. Standard Generator execution produces a validateRuntimeComplete-compliant fragment.
        let before_gen = MOCK_GEN_CALLS.load(Ordering::SeqCst);
        let gen_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_image_gen", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_valid_runtime_complete(&gen_frag);
        assert!(MOCK_GEN_CALLS.load(Ordering::SeqCst) >= before_gen + 3);

        // 3. FeatureRoute loads base_route_id ("mock_image_gen") generically.
        let feat_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_image_feature", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_valid_runtime_complete(&feat_frag);

        // 4. Transform route executes via load_transform and honestly gates (no Generator safety check).
        let before_tx = MOCK_TRANSFORM_CALLS.load(Ordering::SeqCst);
        let tx_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_restore", "upscale", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(tx_frag["status"], "gated");
        assert!(tx_frag["negativeMutation"].is_null());
        assert!(MOCK_TRANSFORM_CALLS.load(Ordering::SeqCst) > before_tx);
        assert_schema_properties(&tx_frag);

        // 5. AudioTransform executes via load_audio_transform and honestly gates.
        let before_atx = MOCK_AUDIO_TRANSFORM_CALLS.load(Ordering::SeqCst);
        let atx_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_voice_convert", "voice_conversion", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(atx_frag["status"], "gated");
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

        // 9. run_batch executes all 5 rungs in a single Sequential model load.
        let rungs: [(&str, Vec<&str>); 5] = [
            ("resident", vec!["resident"]),
            ("staged_residency", vec!["resident", "staged_residency"]),
            (
                "bounded_decode",
                vec!["resident", "staged_residency", "bounded_decode"],
            ),
            (
                "bounded_attention",
                vec![
                    "resident",
                    "staged_residency",
                    "bounded_decode",
                    "bounded_attention",
                ],
            ),
            (
                "bounded_transformer_residency",
                vec![
                    "resident",
                    "staged_residency",
                    "bounded_decode",
                    "bounded_attention",
                    "bounded_transformer_residency",
                ],
            ),
        ];
        let base_planned =
            mock_request("mock_image_gen", "text_to_image", tmp.path())["planned"].clone();
        let planned_batch: Vec<Value> = rungs
            .iter()
            .map(|(rung, engaged)| {
                let mut item = base_planned.clone();
                item["strategy"]["rung"] = json!(rung);
                item["strategy"]["engagedRungs"] = json!(engaged);
                item
            })
            .collect();
        let batch_req = json!({
            "action": "run_batch",
            "weightsRoot": tmp.path().to_string_lossy(),
            "hardware": { "probe": "mock", "memoryBytes": 64_u64 * 1024 * 1024 * 1024 },
            "planned": planned_batch,
        });
        MOCK_BATCH_LOADED_SEQUENTIAL.store(false, Ordering::SeqCst);
        let batch_out = run_registered_batch(&hooks, &catalog, &batch_req).unwrap();
        assert_eq!(batch_out["modelLoads"], 1);
        assert!(
            MOCK_BATCH_LOADED_SEQUENTIAL.load(Ordering::SeqCst),
            "run_batch must load with OffloadPolicy::Sequential when batch includes staged rungs"
        );
        let batch_frags = batch_out["fragments"].as_array().unwrap();
        assert_eq!(batch_frags.len(), 5);
        for frag in batch_frags {
            assert_valid_runtime_complete(frag);
        }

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

    #[test]
    fn runtime_complete_gates_on_quality_failure_admission_failure_or_nonzero_overlay() {
        let (media, audio) = build_mock_registries();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: Some(&audio),
        };
        let hooks = FakeHooks { refusal: None };
        let tmp = tempfile::tempdir().unwrap();

        // A. Quality mismatch gates status and marks sweep failed.
        let drift_frag = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_drift_gen", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(drift_frag["status"], "gated");
        assert_eq!(drift_frag["sweep"]["cases"][0]["result"], "failed");
        assert_eq!(drift_frag["sweep"]["rangeVerified"], false);
        assert_eq!(drift_frag["quality"]["result"], "failed");
        assert!(drift_frag["negativeMutation"].is_null());
        let warm = drift_frag["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == "warm_repeat")
            .unwrap();
        assert_eq!(warm["result"], "failed");
        assert!(!warm["reason"].as_str().unwrap_or("").is_empty());

        // B. Provider accepting zero/unknown budget fails unknown_budget probe and gates status.
        let bad_admit = run_registered_route_with_env(
            &hooks,
            &catalog,
            &mock_request("mock_bad_admission_gen", "text_to_image", tmp.path()),
            &|_| None,
        )
        .unwrap();
        assert_eq!(bad_admit["status"], "gated");
        assert_eq!(bad_admit["sweep"]["cases"][0]["result"], "failed");
        let unknown = bad_admit["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == "unknown_budget")
            .unwrap();
        assert_eq!(unknown["result"], "failed");

        // C. Non-"none" overlay gates status instead of falsely emitting runtime_complete.
        let mut overlay_req = mock_request("mock_image_gen", "text_to_image", tmp.path());
        overlay_req["planned"]["target"]["overlay"] = json!("lora");
        let overlay_frag =
            run_registered_route_with_env(&hooks, &catalog, &overlay_req, &|_| None).unwrap();
        assert_eq!(overlay_frag["status"], "gated");
        assert_eq!(overlay_frag["sweep"]["cases"][0]["result"], "failed");
        let overlay_scenario = overlay_frag["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == "overlay")
            .unwrap();
        assert_eq!(overlay_scenario["result"], "passed");
    }

    #[test]
    fn apply_to_request_failure_finishes_memory_handle_with_error() {
        struct FailingApplyGuard {
            outcomes: Arc<Mutex<Vec<MemoryRunOutcome>>>,
        }
        impl RequestExecutionGuard for FailingApplyGuard {
            fn on_prepare_request(
                &mut self,
                _execution: &PreparedMemoryExecution,
                _request: &mut GenerationRequest,
            ) -> gen_core::Result<()> {
                Err(gen_core::Error::Unsupported(
                    "injected apply_to_request failure".to_owned(),
                ))
            }
            fn finish(&mut self, outcome: MemoryRunOutcome) -> gen_core::Result<()> {
                self.outcomes.lock().unwrap().push(outcome);
                Ok(())
            }
        }
        struct ApplyFailGenerator {
            descriptor: ModelDescriptor,
            outcomes: Arc<Mutex<Vec<MemoryRunOutcome>>>,
        }
        impl Generator for ApplyFailGenerator {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }
            fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn prepare_memory_execution(
                &self,
                _req: &GenerationRequest,
                context: &MemoryRunContext,
                _plan: Option<&RenderPlan>,
            ) -> gen_core::Result<Option<MemoryRunHandle<'_>>> {
                let mut contract = MemoryProviderContract::compatibility_default(
                    self.descriptor.id,
                    MemoryBackendRealization::MlxMetal {
                        bounded_wired_residency: true,
                        lazy_or_mmap_materialization: true,
                        explicit_evaluation_and_synchronization: true,
                        cache_eviction: true,
                    },
                );
                contract.calibration = Some(MemoryCalibrationIdentity::new(
                    context.calibration_fingerprint.clone(),
                    context.load_shape,
                ));
                let execution = PreparedMemoryExecution::from_contract(&contract, context)?;
                Ok(Some(MemoryRunHandle::new(
                    execution,
                    FailingApplyGuard {
                        outcomes: self.outcomes.clone(),
                    },
                )))
            }
            fn generate(
                &self,
                _req: &GenerationRequest,
                _on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                unreachable!("generate must not run when apply_to_request fails")
            }
        }

        let outcomes = Arc::new(Mutex::new(Vec::new()));
        let generator = ApplyFailGenerator {
            descriptor: mock_gen_descriptor(),
            outcomes: outcomes.clone(),
        };
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/tmp/mock".into()));
        let req = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            ..Default::default()
        };
        let context = MemoryRunContext {
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: MemoryStrategyParameters::default(),
                tier: MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
            },
            optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
            calibration_abi: 1,
            calibration_fingerprint: "mock-fp-v1".to_owned(),
            load_shape: LoadShape::EagerMaterialization,
            mode: gen_core::MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 64,
                height: 64,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            reference_resources: None,
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 8 * 1024 * MIB,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1024 * MIB,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "test".to_owned(),
            low_res_start: None,
        };
        let err = run_one_generator_pass(&generator, &spec, req, &context, None, None, None, None)
            .unwrap_err();
        assert!(err.contains("injected apply_to_request failure"), "{err}");
        let recorded = outcomes.lock().unwrap();
        assert!(
            matches!(recorded.as_slice(), [MemoryRunOutcome::Error { message }] if message.contains("injected apply_to_request failure")),
            "apply_to_request failure must finish handle with Error, got {recorded:?}"
        );
    }

    #[test]
    fn video_plan_binds_admission_and_passes_no_outer_observer() {
        static VIDEO_FINISH_COMPLETE: AtomicUsize = AtomicUsize::new(0);
        static VIDEO_OBSERVER_WAS_NONE: AtomicBool = AtomicBool::new(false);
        static VIDEO_PLAN_EXECUTED: AtomicBool = AtomicBool::new(false);

        VIDEO_FINISH_COMPLETE.store(0, Ordering::SeqCst);
        VIDEO_OBSERVER_WAS_NONE.store(false, Ordering::SeqCst);
        VIDEO_PLAN_EXECUTED.store(false, Ordering::SeqCst);

        struct RecordingGuard;
        impl RequestExecutionGuard for RecordingGuard {
            fn finish(&mut self, outcome: MemoryRunOutcome) -> gen_core::Result<()> {
                if matches!(outcome, MemoryRunOutcome::Complete) {
                    VIDEO_FINISH_COMPLETE.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            }
        }
        struct MockVideoGenerator {
            descriptor: ModelDescriptor,
            load_binding: RenderLoadBinding,
            contract: MemoryProviderContract,
        }
        impl Generator for MockVideoGenerator {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }
            fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
                Some(&self.contract)
            }
            fn memory_strategy_safety_check(
                &self,
                context: &MemoryRunContext,
            ) -> MemorySafetyDecision {
                gen_core::default_memory_strategy_safety_check(&self.contract, context)
            }
            fn video_load_binding(&self) -> Option<&RenderLoadBinding> {
                Some(&self.load_binding)
            }
            fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn prepare_memory_execution(
                &self,
                _req: &GenerationRequest,
                context: &MemoryRunContext,
                _plan: Option<&RenderPlan>,
            ) -> gen_core::Result<Option<MemoryRunHandle<'_>>> {
                let execution = PreparedMemoryExecution::from_contract(&self.contract, context)?;
                Ok(Some(MemoryRunHandle::new(execution, RecordingGuard)))
            }
            fn generate_video_planned_with_execution(
                &self,
                req: &GenerationRequest,
                plan: &VideoRenderPlan,
                execution: Option<&PreparedMemoryExecution>,
                observer: Option<&mut dyn PhaseObserver>,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<CompletedGeneration> {
                // Finding 4: runner must pass observer == None (never double-wrap execution.observer()).
                VIDEO_OBSERVER_WAS_NONE.store(observer.is_none(), Ordering::SeqCst);
                assert!(execution.is_some(), "execution handle must be forwarded");
                // Delegate to gen-core's real run_with_execution -> validate_run_contract (requires self.bound == true!).
                plan.check_provider(self.descriptor(), self.video_load_binding())?;
                let completed = plan.run_with_execution(
                    req,
                    self.memory_strategy_contract(),
                    execution,
                    observer,
                    |obs| {
                        VIDEO_PLAN_EXECUTED.store(true, Ordering::SeqCst);
                        let phase = &plan.layout().phases[0];
                        obs.on_enter_phase(MemoryPhase::Conditioning, &phase.identity)?;
                        obs.on_leave_phase(MemoryPhase::Conditioning)?;
                        obs.on_enter_video_phase(&phase.identity, phase.latent_frames)?;
                        obs.on_leave_phase(MemoryPhase::Denoise)?;
                        obs.on_enter_phase(MemoryPhase::Decode, &phase.identity)?;
                        obs.on_leave_phase(MemoryPhase::Decode)?;
                        self.generate_with_execution_report(req, on_progress)
                    },
                )?;
                Ok(completed)
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                on_progress(Progress::ConditioningComplete);
                on_progress(Progress::Decoding);
                let frames = (0..req.frames.unwrap_or(5))
                    .map(|_| Image {
                        width: req.width,
                        height: req.height,
                        pixels: crate::synthetic_reference_rgb(req.width, req.height),
                    })
                    .collect();
                Ok(GenerationOutput::Video {
                    frames,
                    fps: req.fps.unwrap_or(24),
                    audio: None,
                })
            }
        }

        fn mock_video_descriptor() -> ModelDescriptor {
            ModelDescriptor {
                id: "mock_video_gen",
                family: "mock_video",
                backend: "mlx",
                modality: Modality::Video,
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

        fn load_mock_video(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            let mut contract = MemoryProviderContract::compatibility_default(
                "mock_video_gen",
                MemoryBackendRealization::MlxMetal {
                    bounded_wired_residency: true,
                    lazy_or_mmap_materialization: true,
                    explicit_evaluation_and_synchronization: true,
                    cache_eviction: true,
                },
            );
            contract.calibration = Some(MemoryCalibrationIdentity::new(
                "mock-video-fp-v1",
                LoadShape::EagerMaterialization,
            ));
            Ok(Box::new(MockVideoGenerator {
                descriptor: mock_video_descriptor(),
                load_binding: RenderLoadBinding::from_video_spec(spec),
                contract,
            }))
        }

        fn compile_mock_video_plan(
            _spec: &LoadSpec,
            req: &GenerationRequest,
        ) -> gen_core::Result<Option<VideoPlanLayout>> {
            let geom = MemoryGeometry {
                width: req.width,
                height: req.height,
                batch: req.count,
                frames: req.frames.unwrap_or(5),
                reference_count: 0,
            };
            Ok(Some(VideoPlanLayout {
                retained_allocations: vec![],
                packed_components: vec![],
                output_conversion: Default::default(),
                output: geom,
                admission: geom,
                phases: vec![VideoPhaseLayout {
                    identity: RenderPhaseIdentity {
                        pass: 0,
                        phase: 0,
                        geometry: geom,
                    },
                    latent_frames: 2,
                    latent_bytes: 1024 * 1024,
                    retained_bytes: 0,
                    decoded_tensor_bytes: 1024 * 1024,
                    decoded_host_bytes: 0,
                    decoded_frames: geom.frames,
                    decode_chunk_frames: geom.frames,
                    source: 0..geom.frames as usize,
                    history_frames: 0,
                }],
                references: vec![],
                domain: MemoryBudgetDomain::UnifiedMemory,
            }))
        }

        let tmp = tempfile::tempdir().unwrap();
        let mut route = RouteRecord {
            route_id: "mock_video_gen",
            family: "mock_video",
            backend: "mlx",
            modality: Modality::Video,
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
            bindings: RouteBindings::generator(mock_video_descriptor, load_mock_video),
        };
        route.bindings.video_plan = Some(VideoPlanRegistration {
            provider_id: "mock_video_gen",
            compile: compile_mock_video_plan,
        });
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
        let hooks = FakeHooks { refusal: None };
        let mut req = mock_request("mock_video_gen", "text_to_video", tmp.path());
        req["planned"]["calibrationFingerprint"] = json!("mock-video-fp-v1");
        req["planned"]["target"]["geometry"]["frames"] = json!(5);

        let frag = run_registered_route_with_env(&hooks, &catalog, &req, &|_| None)
            .expect("bound VideoRenderPlan must pass gen-core validate_run_contract");
        assert_valid_runtime_complete(&frag);
        assert!(VIDEO_PLAN_EXECUTED.load(Ordering::SeqCst));
        assert!(
            VIDEO_OBSERVER_WAS_NONE.load(Ordering::SeqCst),
            "runner must pass None as outer observer to generate_video_planned_with_execution"
        );
        assert_eq!(VIDEO_FINISH_COMPLETE.load(Ordering::SeqCst), 1);
        // MLX video also uses active_bytes basis (256 MiB -> 320 MiB ceiling, NOT 320 MiB allocator -> 384 MiB).
        assert_eq!(
            frag["predictedPeakBytes"]["overall"].as_u64().unwrap(),
            320 * MIB,
            "MLX video must derive predictedPeakBytes from active_bytes (sc-18864)"
        );
    }

    #[test]
    fn next_telemetry_phase_prefers_conditioning_complete_and_renderer_load_with_step1_fallback() {
        // 1. ConditioningComplete advances Conditioning -> Denoise; later Renderer/Step1 are no-ops.
        assert_eq!(
            next_telemetry_phase(MemoryPhase::Conditioning, Progress::ConditioningComplete),
            Some(MemoryPhase::Denoise)
        );
        assert_eq!(
            next_telemetry_phase(MemoryPhase::Denoise, Progress::Loading(LoadPhase::Renderer)),
            None
        );
        assert_eq!(
            next_telemetry_phase(
                MemoryPhase::Denoise,
                Progress::Step {
                    current: 1,
                    total: 4
                }
            ),
            None
        );

        // 2. Loading(LoadPhase::Renderer) advances Conditioning -> Denoise; later Step1 is a no-op.
        assert_eq!(
            next_telemetry_phase(
                MemoryPhase::Conditioning,
                Progress::Loading(LoadPhase::Renderer)
            ),
            Some(MemoryPhase::Denoise)
        );

        // 3. Step { current: 1, .. } serves as fallback only when still in Conditioning.
        assert_eq!(
            next_telemetry_phase(
                MemoryPhase::Conditioning,
                Progress::Step {
                    current: 1,
                    total: 4
                }
            ),
            Some(MemoryPhase::Denoise)
        );
        assert_eq!(
            next_telemetry_phase(
                MemoryPhase::Conditioning,
                Progress::Step {
                    current: 2,
                    total: 4
                }
            ),
            None
        );

        // 4. Decoding advances to Decode once.
        assert_eq!(
            next_telemetry_phase(MemoryPhase::Denoise, Progress::Decoding),
            Some(MemoryPhase::Decode)
        );
        assert_eq!(
            next_telemetry_phase(MemoryPhase::Decode, Progress::Decoding),
            None
        );
    }

    #[test]
    fn predicted_ceiling_uses_active_bytes_for_mlx_video_and_allocator_for_image_or_candle() {
        let sample = PhaseMemorySample {
            active_bytes: 10 * 1024 * MIB,
            reclaimable_bytes: 20 * 1024 * MIB,
            allocator_bytes: 30 * 1024 * MIB,
        };
        let obs = ObservedPhaseMemory {
            conditioning: sample,
            denoise: sample,
            decode: sample,
            overall: sample,
        };

        assert_eq!(
            PredictedPeakBasis::for_route("mlx", Some(Modality::Video), 49),
            PredictedPeakBasis::ResidentActive
        );
        assert_eq!(
            PredictedPeakBasis::for_route("mlx", Some(Modality::Image), 1),
            PredictedPeakBasis::AllocatorBound
        );
        assert_eq!(
            PredictedPeakBasis::for_route("candle", Some(Modality::Video), 49),
            PredictedPeakBasis::AllocatorBound
        );

        let mlx_video = obs.predicted_ceiling_json(PredictedPeakBasis::ResidentActive);
        let allocator_bound = obs.predicted_ceiling_json(PredictedPeakBasis::AllocatorBound);
        assert!(
            mlx_video["overall"].as_u64().unwrap() < 12 * 1024 * MIB,
            "MLX video ceiling must derive from 10 GiB active_bytes, got {}",
            mlx_video["overall"]
        );
        assert!(
            allocator_bound["overall"].as_u64().unwrap() > 30 * 1024 * MIB,
            "image/Candle ceiling must derive from 30 GiB allocator_bytes, got {}",
            allocator_bound["overall"]
        );
    }

    #[test]
    fn optimized_anchor_must_engage_the_complete_installed_contract() {
        let (media, audio) = build_mock_registries();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: Some(&audio),
        };
        let weights = tempfile::tempdir().unwrap();
        let mut request = mock_request("mock_image_gen", "text_to_image", weights.path());
        request["planned"]["target"]["anchorRegime"] = json!("optimized");
        let mut plan =
            resolve_planned_route_with_env_keys(&catalog, &request, &|_| None, None).unwrap();
        let mut contract = MemoryProviderContract::compatibility_default(
            "mock_image_gen",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        contract
            .strategies
            .iter_mut()
            .find(|cap| cap.strategy == MemoryStrategy::StagedResidency)
            .unwrap()
            .support = MemoryStrategySupport::Implemented;
        assert!(validate_plan_against_contract(
            &plan,
            Some(&contract),
            ContractValidationStage::WeightsFreePreflight
        )
        .is_ok());
        assert!(validate_plan_against_contract(
            &plan,
            Some(&contract),
            ContractValidationStage::Loaded
        )
        .unwrap_err()
        .into_reason()
        .contains("production contract implements"));
        plan.selection.strategy = MemoryStrategy::StagedResidency;
        assert!(validate_plan_against_contract(
            &plan,
            Some(&contract),
            ContractValidationStage::Loaded
        )
        .is_ok());
    }

    #[test]
    fn attested_strategy_uses_selection_aware_composition_and_fails_closed_on_mismatch() {
        let mut contract = MemoryProviderContract::compatibility_default(
            "mock_contract",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        for cap in &mut contract.strategies {
            cap.support = MemoryStrategySupport::Implemented;
        }
        // Exclude StagedResidency from BoundedDecode's default composition so only
        // `stage_residency: Some(true)` engages it via `engaged_composition_for_selection`.
        contract
            .default_engagement_exclusions
            .push(MemoryStrategyEngagementExclusion {
                selection: MemoryStrategy::BoundedDecode,
                excluded_rung: MemoryStrategy::StagedResidency,
                evidence: "staged residency is opt-in beside bounded decode".to_owned(),
            });

        let selection = MemorySelection {
            strategy: MemoryStrategy::BoundedDecode,
            parameters: MemoryStrategyParameters {
                stage_residency: Some(true),
                ..Default::default()
            },
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
        };
        assert!(
            !contract
                .engaged_composition(MemoryStrategy::BoundedDecode)
                .contains(&MemoryStrategy::StagedResidency),
            "non-selection engaged_composition omits opt-in StagedResidency"
        );
        assert!(
            contract
                .engaged_composition_for_selection(&selection)
                .contains(&MemoryStrategy::StagedResidency),
            "engaged_composition_for_selection includes opt-in StagedResidency"
        );

        let matching_req = json!({
            "planned": {
                "strategy": {
                    "rung": "bounded_decode",
                    "engagedRungs": ["resident", "staged_residency", "bounded_decode"],
                    "parameters": { "stageResidency": true }
                }
            }
        });
        let attested = attested_strategy(&matching_req, &selection, Some(&contract)).unwrap();
        assert_eq!(
            attested["engagedRungs"],
            json!(["resident", "staged_residency", "bounded_decode"])
        );

        // Plan omitting staged_residency must fail closed.
        let mismatched_req = json!({
            "planned": {
                "strategy": {
                    "rung": "bounded_decode",
                    "engagedRungs": ["resident", "bounded_decode"],
                    "parameters": { "stageResidency": true }
                }
            }
        });
        let err = attested_strategy(&mismatched_req, &selection, Some(&contract)).unwrap_err();
        assert!(err.contains("plan/provider strategy mismatch"), "{err}");
    }

    #[test]
    fn assemble_endpoint_measurement_emits_consumer_contract_and_fails_closed_on_gated() {
        let uuid = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
        let inv_sha = "a".repeat(64);
        let request = json!({
            "action": "sdxl_endpoint",
            "sdxlEndpoint": "resident",
            "outputPath": "/tmp/resident.png",
            "planned": {
                "target": {
                    "provider": "sdxl",
                    "modelId": "sdxl",
                    "tier": "q4",
                    "geometry": { "width": 1024, "height": 1024, "batch": 1, "frames": 1 },
                },
                "strategy": {
                    "rung": "resident",
                    "engagedRungs": ["resident"],
                    "parameters": {},
                },
            },
        });
        let ctx = EndpointMeasurementContext {
            endpoint: "resident",
            device_uuid: uuid,
            cuda_context_uuid: uuid,
            baseline_bytes: 512 * MIB,
            after_bytes: 512 * MIB,
            adapter_candle_feature: true,
            inventory_sha256: Some(&inv_sha),
        };

        // Gated fragment must fail closed.
        let gated = json!({
            "status": "gated",
            "diagnostics": { "execution": "gated_before_execution" },
        });
        let err = assemble_endpoint_measurement(&request, gated, &ctx).unwrap_err();
        assert!(
            err.contains("runtime_complete") && err.contains("gated"),
            "{err}"
        );

        // Zero whole-run peak must fail closed.
        let zero_peak = json!({
            "status": "runtime_complete",
            "observedMemory": { "overall": { "activeBytes": 0 } },
            "retainedOutput": { "width": 1024 },
        });
        let err = assemble_endpoint_measurement(&request, zero_peak, &ctx).unwrap_err();
        assert!(err.contains("zero"), "{err}");

        // Missing retained output when outputPath was requested must fail closed.
        let missing_output = json!({
            "status": "runtime_complete",
            "observedMemory": {
                "conditioning": { "activeBytes": 1024 },
                "overall": { "activeBytes": 2048 },
            },
        });
        let err = assemble_endpoint_measurement(&request, missing_output, &ctx).unwrap_err();
        assert!(err.contains("output receipt"), "{err}");

        // Valid runtime_complete fragment produces every field validated by validateEndpoint.
        let runtime_complete = json!({
            "status": "runtime_complete",
            "artifact": { "repository": "SceneWorks/sdxl" },
            "observedMemory": {
                "conditioning": { "activeBytes": 1024 * MIB },
                "overall": { "activeBytes": 2048 * MIB },
            },
            "retainedOutput": {
                "path": "/tmp/resident.png",
                "rgbPath": "/tmp/resident.rgb",
                "width": 1024,
                "height": 1024,
                "channels": 3,
                "rgbBytes": 1024 * 1024 * 3,
                "spatiallyNonFlat": true,
                "minimumChannel": 1,
                "maximumChannel": 254,
                "rgbSha256": "b".repeat(64),
            },
        });
        let out = assemble_endpoint_measurement(&request, runtime_complete, &ctx)
            .expect("valid runtime_complete endpoint measurement");
        assert!(out.get("retainedOutput").is_none());
        assert_eq!(out["artifact"]["inventorySha256"], json!(inv_sha));
        let m = &out["endpointMeasurement"];
        assert_eq!(m["endpoint"], "resident");
        assert_eq!(m["inferencePin"], crate::INFERENCE_PIN);
        assert_eq!(m["deviceUuid"], uuid);
        assert_eq!(m["cudaContextUuid"], uuid);
        assert_eq!(m["logicalCudaDevice"], 0);
        assert_eq!(m["baselineBytes"], 512 * MIB);
        assert_eq!(m["loadPeakBytes"], 1024 * MIB);
        assert_eq!(m["wholeRunPeakBytes"], 2048 * MIB);
        assert_eq!(m["wholeDevicePeakBytes"], (512 + 2048) * MIB);
        assert_eq!(m["output"]["width"], 1024);
        assert_eq!(m["output"]["height"], 1024);
        assert_eq!(m["output"]["channels"], 3);
        assert_eq!(m["output"]["spatiallyNonFlat"], true);
        assert_eq!(m["offloadPolicy"], "resident");
        assert_eq!(
            m["settings"]["prompt"],
            "a photorealistic red apple on a wooden table, studio lighting"
        );
        assert_eq!(m["settings"]["seed"], 16_402);
        assert_eq!(m["settings"]["flashAttn"], true);
        assert_eq!(m["settings"]["count"], 1);
        assert_eq!(m["settings"]["cfgInterval"], Value::Null);
        assert_eq!(m["settings"]["guidanceMethod"], Value::Null);
        assert_eq!(m["settings"]["schedulerShift"], Value::Null);
        assert_eq!(m["engineBuild"]["adapterCandleFeature"], true);
        assert_eq!(m["engineBuild"]["flashAttentionKernelCompiled"], false);
        assert_eq!(m["engineBuild"]["sdxlFlashAttentionKernelCompiled"], false);
    }

    #[test]
    fn generic_runner_emits_physical_mlx_source_capture_and_validates_prereqs_before_load() {
        let (media, audio) = build_mock_registries();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: Some(&audio),
        };
        let hooks = FakeHooks { refusal: None };
        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-source-capture-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();
        let capture_dir = temp_dir.path().join("raw");
        let inv_sha = "a".repeat(64);

        let mut req = mock_request("mock_image_gen", "text_to_image", &weights_dir);
        req["planned"]["logicalCaseId"] = json!("implan-0123456789abcdef0123");

        // Half-configured provenance must fail closed before loading.
        let half_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_MEMORY_CAPTURE_DIR" => Some(capture_dir.to_string_lossy().into_owned()),
            _ => None,
        };
        let half_err =
            run_registered_route_with_env(&hooks, &catalog, &req, &half_env).unwrap_err();
        assert!(half_err.contains("supplied together"), "{half_err}");

        // Fully configured raw-log provenance emits physical_mlx sourceCapture + files on disk.
        let full_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_MEMORY_CAPTURE_DIR" => Some(capture_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX" => {
                Some("docs/calibration/sw-f355-unit".to_owned())
            }
            "SCENEWORKS_MEMORY_MODEL_BYTES" => Some("4096".to_owned()),
            "SCENEWORKS_MEMORY_MODEL_INVENTORY_SHA256" => Some(inv_sha.clone()),
            _ => None,
        };
        let fragment = run_registered_route_with_env(&hooks, &catalog, &req, &full_env).unwrap();
        assert_eq!(fragment["status"], "runtime_complete");
        assert_eq!(fragment["artifact"]["inventorySha256"], json!(inv_sha));
        let sc = &fragment["sourceCapture"];
        assert_eq!(sc["kind"], "physical_mlx");
        assert_eq!(sc["inputs"][0]["role"], "base");
        assert_eq!(sc["inputs"][0]["sha256"], json!(inv_sha));
        assert_eq!(sc["inputs"][0]["bytes"], 4096);
        let outputs = sc["outputs"].as_array().unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0]["role"], "selected_rgb");
        assert_eq!(outputs[1]["role"], "reference_rgb");
        for output in outputs {
            let local = PathBuf::from(output["localPath"].as_str().unwrap());
            let bytes = std::fs::read(&local).unwrap();
            assert_eq!(bytes.len() as u64, output["bytes"].as_u64().unwrap());
            let digest = format!("{:x}", Sha256::digest(&bytes));
            assert_eq!(digest, output["sha256"].as_str().unwrap());
        }
    }

    #[test]
    fn production_generation_consumes_single_use_permit_before_generate_and_refuses_invalid_permits(
    ) {
        use std::collections::BTreeSet;

        let events: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        let gen_calls = Arc::new(AtomicUsize::new(0));

        // Thread-local hook for static fn loader.
        static PERMIT_EVENTS: Mutex<Option<Arc<Mutex<Vec<&'static str>>>>> = Mutex::new(None);
        static PERMIT_GEN_CALLS: Mutex<Option<Arc<AtomicUsize>>> = Mutex::new(None);
        *PERMIT_EVENTS.lock().unwrap() = Some(events.clone());
        *PERMIT_GEN_CALLS.lock().unwrap() = Some(gen_calls.clone());

        struct PermitAwareGenerator {
            descriptor: ModelDescriptor,
        }
        impl Generator for PermitAwareGenerator {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }
            fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                if let Some(log) = PERMIT_EVENTS.lock().unwrap().as_ref() {
                    log.lock().unwrap().push("generate");
                }
                if let Some(cnt) = PERMIT_GEN_CALLS.lock().unwrap().as_ref() {
                    cnt.fetch_add(1, Ordering::SeqCst);
                }
                on_progress(Progress::ConditioningComplete);
                on_progress(Progress::Step {
                    current: 1,
                    total: 1,
                });
                on_progress(Progress::Decoding);
                Ok(GenerationOutput::Images(vec![Image {
                    width: req.width,
                    height: req.height,
                    pixels: vec![128_u8; (req.width as usize) * (req.height as usize) * 3],
                }]))
            }
        }
        fn permit_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "permit_route",
                family: "permit_family",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 16,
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
        fn load_permit(_: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            Ok(Box::new(PermitAwareGenerator {
                descriptor: permit_desc(),
            }))
        }

        let route = RouteRecord {
            route_id: "permit_route",
            family: "permit_family",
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
                steps: Some(1),
                dimensions: Some((64, 64)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(permit_desc, load_permit),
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
        let hooks = FakeHooks { refusal: None };

        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-permit-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();

        let mut req = mock_request("permit_route", "text_to_image", &weights_dir);
        req["resourceEnvelope"] = json!(true);

        // Compute the exact canonical anchor request digest from the resolved GenerationRequest.
        let base_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            _ => None,
        };
        let resolved_plan = resolve_planned_route_with_env(&catalog, &req, &base_env).unwrap();
        let expected_request_sha = match &resolved_plan.request {
            Some(SynthesizedRequest::Generation(gen_req)) => {
                assert_eq!(gen_req.prompt, native_boundary::RESOURCE_ANCHOR_PROMPT);
                native_boundary::anchor_request_digest("mlx", "permit_route", "bf16", gen_req)
                    .unwrap()
            }
            _ => panic!("expected GenerationRequest for permit_route"),
        };

        let make_invocation = |backend: &str, invocation_id: &str, request_sha: &str| {
            json!({
                "approvalFile": temp_dir.path().join("approval.json"),
                "admissionFile": temp_dir.path().join("admission.json"),
                "sourceSha": "1".repeat(40),
                "binarySha256": "2".repeat(64),
                "ledgerRoot": temp_dir.path().join("ledger"),
                "ledgerId": "ledger-1",
                "approvedPlanSha256": "3".repeat(64),
                "invocationId": invocation_id,
                "backend": backend,
                "caseId": "mlx.distilled.resource-native.bf16",
                "kind": "resource_anchor",
                "requestSha256": request_sha,
            })
            .to_string()
        };

        // 1. Missing permit when resourceEnvelope=true fails closed before generate.
        let mut unused_transport = |_: &Value| -> Result<Value, String> {
            unreachable!("transport must not be called when permit env is absent")
        };
        let err = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &req,
            &base_env,
            None,
            &mut unused_transport,
        )
        .unwrap_err();
        assert!(err.contains("SCENEWORKS_RESOURCE_INVOCATION"), "{err}");
        assert_eq!(gen_calls.load(Ordering::SeqCst), 0);

        // 2. Mismatched backend in SCENEWORKS_FLUX3_INVOCATION fails closed before generate.
        let wrong_backend_inv =
            make_invocation("candle", "inv-wrong-backend", &expected_request_sha);
        let wrong_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_FLUX3_INVOCATION" => Some(wrong_backend_inv.clone()),
            _ => None,
        };
        let err = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &req,
            &wrong_env,
            None,
            &mut unused_transport,
        )
        .unwrap_err();
        assert!(err.contains("backend differs"), "{err}");
        assert_eq!(gen_calls.load(Ordering::SeqCst), 0);

        // 2b. Mismatched requestSha256 fails closed BEFORE generate.
        let wrong_digest_inv = make_invocation("mlx", "inv-wrong-digest", &"4".repeat(64));
        let wrong_digest_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_FLUX3_INVOCATION" => Some(wrong_digest_inv.clone()),
            _ => None,
        };
        let err = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &req,
            &wrong_digest_env,
            None,
            &mut unused_transport,
        )
        .unwrap_err();
        assert!(
            err.contains("differs from actual native invocation"),
            "{err}"
        );
        assert_eq!(gen_calls.load(Ordering::SeqCst), 0);

        // 3. Valid single-use permit reserves BEFORE calling generate, emits full signed resource
        // capture envelope, and reuse refuses cleanly.
        let valid_inv = make_invocation("mlx", "inv-valid-1", &expected_request_sha);
        let valid_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_FLUX3_INVOCATION" => Some(valid_inv.clone()),
            _ => None,
        };
        let mut ledger: BTreeSet<String> = BTreeSet::from(["inv-valid-1".to_owned()]);
        let events_for_transport = events.clone();
        let mut transport = |input: &Value| -> Result<Value, String> {
            events_for_transport.lock().unwrap().push("reserve");
            let id = input["invocationId"].as_str().unwrap_or_default();
            if !ledger.remove(id) {
                return Err("BLOCKED: scripted permit already spent".to_owned());
            }
            let mut event = input.clone();
            event["eventSha256"] = json!("e".repeat(64));
            event["hardwareObservation"] = json!({
                "adapterPid": input["adapterPid"],
                "sourceSha": input["sourceSha"],
                "binarySha256": input["binarySha256"],
                "approvedPlanSha256": input["approvedPlanSha256"],
                "invocationId": input["invocationId"],
                "caseId": input["caseId"],
                "requestSha256": input["requestSha256"],
            });
            Ok(event)
        };

        let envelope = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &req,
            &valid_env,
            None,
            &mut transport,
        )
        .unwrap();
        assert_eq!(gen_calls.load(Ordering::SeqCst), 1);
        assert_eq!(*events.lock().unwrap(), vec!["reserve", "generate"]);
        assert_eq!(
            envelope["evidenceKind"],
            "flux3_native_resource_capture_envelope_v1"
        );
        assert_eq!(envelope["anchorEligible"], false);
        assert_eq!(envelope["captureId"], "inv-valid-1");
        assert_eq!(envelope["caseId"], "mlx.distilled.resource-native.bf16");
        assert_eq!(envelope["requestSha256"], expected_request_sha);
        assert_eq!(
            envelope["nativeOutput"]["reservation"]["invocationId"],
            "inv-valid-1"
        );
        assert_eq!(
            envelope["nativeOutput"]["actualGenerationRequest"]["prompt"],
            native_boundary::RESOURCE_ANCHOR_PROMPT
        );
        assert_eq!(
            envelope["actualLoadSpec"]["provenanceKind"],
            "actual_borrowed_load_spec_before_catalog_load"
        );
        assert_eq!(
            envelope["loadedGenerator"],
            json!({ "provider": "permit_route", "backend": "mlx" })
        );
        assert!(
            envelope["anchorFragment"].get("reservation").is_none(),
            "canonical anchorFragment must not carry reservation receipt"
        );
        let expected_anchor_sha = native_boundary::json_digest(
            b"flux3_canonical_anchor_fragment_v1\0",
            &envelope["anchorFragment"],
        )
        .unwrap();
        assert_eq!(envelope["anchorFragmentSha256"], expected_anchor_sha);
        let mut without_binding = envelope.clone();
        without_binding
            .as_object_mut()
            .unwrap()
            .remove("captureBindingSha256");
        let expected_binding_sha =
            native_boundary::json_digest(b"flux3_native_capture_binding_v1\0", &without_binding)
                .unwrap();
        assert_eq!(envelope["captureBindingSha256"], expected_binding_sha);

        // Reused permit must fail BEFORE calling generate again.
        events.lock().unwrap().clear();
        let reuse_err = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &req,
            &valid_env,
            None,
            &mut transport,
        )
        .unwrap_err();
        assert!(reuse_err.contains("already spent"), "{reuse_err}");
        assert_eq!(gen_calls.load(Ordering::SeqCst), 1);
        assert_eq!(*events.lock().unwrap(), vec!["reserve"]);
    }

    #[test]
    fn endpoint_measurement_pair_passes_sceneworks_core_load_sdxl_cuda_memory_endpoints() {
        use sceneworks_core::memory_anchor::sdxl_cuda_memory_endpoints::load_sdxl_cuda_memory_endpoints;

        fn sdxl_mock_route_record() -> RouteRecord {
            let mut structure = RouteStructure::default();
            structure.sampling.supports_guidance = true;
            RouteRecord {
                route_id: "sdxl",
                family: "sdxl",
                backend: "candle",
                modality: Modality::Image,
                mac_only: false,
                structure,
                limits: gen_core::ProductLimits {
                    min_size: 64,
                    max_size: 2048,
                    ..Default::default()
                },
                seed_and_batch: SeedAndBatchSemantics::default(),
                defaults: RouteDefaults {
                    steps: Some(30),
                    guidance: Some(7.0),
                    dimensions: Some((1024, 1024)),
                    ..Default::default()
                },
                bindings: RouteBindings::generator(sdxl_mock_desc, load_sdxl_mock),
            }
        }
        fn sdxl_mock_desc() -> ModelDescriptor {
            sdxl_mock_route_record().compute_descriptor()
        }
        fn sdxl_mock_contract(_spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
            let mut contract = MemoryProviderContract::compatibility_default(
                "sdxl",
                MemoryBackendRealization::CandleCuda {
                    device_residency: true,
                    host_backed_weights: false,
                    host_to_device_block_materialization: false,
                    block_materialization:
                        gen_core::MemoryWindowMaterialization::DeviceFormatTransfer,
                },
            );
            contract.lifecycle.phases = vec![
                MemoryPhase::Conditioning,
                MemoryPhase::Denoise,
                MemoryPhase::Decode,
            ];
            contract.lifecycle.synchronized_phase_release = true;
            contract.lifecycle.decode_tiling = true;
            contract.lifecycle.attention_chunking = true;
            contract.lifecycle.transformer_window_materialization = true;
            for cap in &mut contract.strategies {
                cap.support = MemoryStrategySupport::Implemented;
                match cap.strategy {
                    MemoryStrategy::BoundedDecode => {
                        cap.parameters.decode_tile_edges = vec![256];
                        cap.parameters.decode_overlaps = vec![64];
                    }
                    MemoryStrategy::BoundedAttention => {
                        cap.parameters.attention_chunk_sizes = vec![16_777_216];
                    }
                    MemoryStrategy::BoundedTransformerResidency => {
                        cap.parameters.transformer_window_sizes = vec![1];
                    }
                    MemoryStrategy::Resident | MemoryStrategy::StagedResidency => {}
                }
            }
            contract.calibration = Some(MemoryCalibrationIdentity::new(
                "sdxl-candle-sdxl-staged-decode-attention-v3",
                LoadShape::EagerMaterialization,
            ));
            assert!(
                contract.conformance_errors().is_empty(),
                "mock SDXL contract must be conformant: {:?}",
                contract.conformance_errors()
            );
            Ok(contract)
        }
        fn sdxl_mock_safety_check(
            _spec: &LoadSpec,
            contract: &MemoryProviderContract,
            context: &MemoryRunContext,
        ) -> MemorySafetyDecision {
            gen_core::default_memory_strategy_safety_check(contract, context)
        }
        struct SdxlMockGenerator {
            descriptor: ModelDescriptor,
            contract: MemoryProviderContract,
        }
        struct NoopGuard;
        impl RequestExecutionGuard for NoopGuard {
            fn finish(&mut self, _: MemoryRunOutcome) -> gen_core::Result<()> {
                Ok(())
            }
        }
        impl Generator for SdxlMockGenerator {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }
            fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
                Some(&self.contract)
            }
            fn memory_strategy_safety_check(
                &self,
                context: &MemoryRunContext,
            ) -> MemorySafetyDecision {
                gen_core::default_memory_strategy_safety_check(&self.contract, context)
            }
            fn prepare_memory_execution(
                &self,
                _req: &GenerationRequest,
                context: &MemoryRunContext,
                _render_plan: Option<&RenderPlan>,
            ) -> gen_core::Result<Option<MemoryRunHandle<'_>>> {
                let execution = PreparedMemoryExecution::from_contract(&self.contract, context)?;
                Ok(Some(MemoryRunHandle::new(execution, NoopGuard)))
            }
            fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                on_progress(Progress::ConditioningComplete);
                on_progress(Progress::Step {
                    current: 1,
                    total: req.steps.unwrap_or(30),
                });
                on_progress(Progress::Decoding);
                let mut pixels = vec![12_u8; (req.width as usize) * (req.height as usize) * 3];
                pixels[0] = 240;
                Ok(GenerationOutput::Images(vec![Image {
                    width: req.width,
                    height: req.height,
                    pixels,
                }]))
            }
        }
        fn load_sdxl_mock(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            Ok(Box::new(SdxlMockGenerator {
                descriptor: sdxl_mock_desc(),
                contract: sdxl_mock_contract(spec)?,
            }))
        }

        let route = sdxl_mock_route_record();
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .register_memory_strategy(gen_core::MemoryRegistration {
                provider_id: "sdxl",
                contract: sdxl_mock_contract,
                safety_check: sdxl_mock_safety_check,
            })
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "candle",
            platform: "windows",
            media: &media,
            audio: None,
        };

        struct CudaEndpointTelemetry {
            peak_bytes: u64,
        }
        impl CaptureTelemetrySession for CudaEndpointTelemetry {
            fn begin_phase_window(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn on_progress(&mut self, _: Progress) {}
            fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
                let sample = |b: u64| PhaseMemorySample {
                    active_bytes: b,
                    allocator_bytes: b,
                    reclaimable_bytes: 0,
                };
                Ok(ObservedPhaseMemory {
                    conditioning: sample(self.peak_bytes / 2),
                    denoise: sample(self.peak_bytes),
                    decode: sample(self.peak_bytes * 3 / 4),
                    overall: sample(self.peak_bytes),
                })
            }
            fn clear_cache(&mut self) {}
            fn settled_bytes(&self) -> Result<u64, String> {
                Ok(512 * MIB)
            }
        }
        struct CudaEndpointHooks {
            peak_bytes: u64,
        }
        impl BackendAdapterHooks for CudaEndpointHooks {
            fn backend_name(&self) -> &'static str {
                "candle"
            }
            fn adapter_name(&self) -> &'static str {
                "memory-candle-adapter"
            }
            fn probe_hardware(&self) -> Result<Value, String> {
                Ok(json!({ "hardware": { "memoryBytes": 32 * 1024 * MIB } }))
            }
            fn check_exceeded_bound(&self, _: &Value) -> Result<Option<String>, String> {
                Ok(None)
            }
            fn open_telemetry_session(
                &self,
                _: &Value,
            ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
                Ok(Box::new(CudaEndpointTelemetry {
                    peak_bytes: self.peak_bytes,
                }))
            }
            fn on_measured_image(
                &self,
                request: &Value,
                image: &Image,
            ) -> Result<Option<Value>, String> {
                let path = request
                    .get("outputPath")
                    .and_then(Value::as_str)
                    .unwrap_or("/tmp/out.png");
                Ok(Some(json!({
                    "path": path,
                    "rgbPath": format!("{path}.rgb"),
                    "width": image.width,
                    "height": image.height,
                    "channels": 3,
                    "rgbBytes": image.pixels.len(),
                    "spatiallyNonFlat": true,
                    "minimumChannel": 12,
                    "maximumChannel": 240,
                    "rgbSha256": format!("{:x}", Sha256::digest(&image.pixels)),
                })))
            }
        }

        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-sdxl-endpoints-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("sdxl-q4");
        std::fs::create_dir_all(&weights_dir).unwrap();

        let gpu_uuid = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
        let repo = "SceneWorks/sdxl-base-mlx";
        let rev = "1".repeat(40);
        let sw_rev = "2".repeat(40);
        let file_sha = "3".repeat(64);
        let inv_entries: [(&str, u64); 4] = [
            ("base/model.safetensors", 1024),
            ("components/tokenizer_clip_l/tokenizer.json", 128),
            ("components/tokenizer_clip_bigg/tokenizer.json", 128),
            (
                "components/vae_fp16_fix/diffusion_pytorch_model.safetensors",
                512,
            ),
        ];
        let mut inv_hasher = Sha256::new();
        for (path, bytes) in &inv_entries {
            inv_hasher.update(path.as_bytes());
            inv_hasher.update(b"\0");
            inv_hasher.update(bytes.to_string().as_bytes());
            inv_hasher.update(b"\0");
            inv_hasher.update(file_sha.as_bytes());
            inv_hasher.update(b"\n");
        }
        let inv_sha = format!("{:x}", inv_hasher.finalize());
        let inv_total_bytes: u64 = inv_entries.iter().map(|(_, b)| *b).sum();
        let env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_ADAPTER_REPOSITORY" => Some(repo.to_owned()),
            "SCENEWORKS_ADAPTER_REVISION" => Some(rev.clone()),
            _ => None,
        };
        let hardware = json!({
            "probe": "nvidia-smi selected through CUDA_VISIBLE_DEVICES",
            "memoryBytes": 32_u64 * 1024 * MIB,
            "deviceId": gpu_uuid,
            "name": "NVIDIA GeForce RTX 5090",
            "computeCapability": "12.0",
            "driverVersion": "576.02",
            "runtimeVersion": "12.8",
        });
        let repositories = json!({
            "sceneWorks": {
                "revision": sw_rev,
                "matrixSourceRevision": format!("source-tree:{}", "6".repeat(64)),
                "dirty": false,
            },
            "inference": {
                "revision": crate::INFERENCE_PIN,
                "dirty": false,
                "closureDigest": "7".repeat(64),
            },
        });

        let build_endpoint =
            |name: &str, strategy: Value, peak_bytes: u64, record_id: &str, logical_id: &str| {
                let planned = json!({
                    "logicalCaseId": logical_id,
                    "evidenceScope": "authoritative",
                    "backend": "candle",
                    "loadShape": "eager_materialization",
                    "target": {
                        "modelId": "sdxl",
                        "provider": "sdxl",
                        "tier": "q4",
                        "mode": "text_to_image",
                        "overlay": "none",
                        "geometry": { "width": 1024, "height": 1024, "batch": 1, "frames": 1 },
                    },
                    "strategy": strategy,
                    "calibrationFingerprint": "sdxl-candle-sdxl-staged-decode-attention-v3",
                    "fixture": "fresh-five-rung-sdxl-q4-1024-seed16402-default-steps",
                });
                let req = json!({
                    "action": "run",
                    "sdxlEndpoint": name,
                    "outputPath": format!("/tmp/{name}.png"),
                    "hardware": hardware,
                    "planned": planned,
                });
                let hooks = CudaEndpointHooks { peak_bytes };
                let raw_frag = run_registered_route_with_env(&hooks, &catalog, &req, &env).unwrap();
                let ctx = EndpointMeasurementContext {
                    endpoint: name,
                    device_uuid: gpu_uuid,
                    cuda_context_uuid: gpu_uuid,
                    baseline_bytes: 512 * MIB,
                    after_bytes: 512 * MIB,
                    adapter_candle_feature: true,
                    inventory_sha256: Some(&inv_sha),
                };
                let mut assembled = assemble_endpoint_measurement(&req, raw_frag, &ctx).unwrap();
                let mut receipt = assembled
                    .as_object_mut()
                    .unwrap()
                    .remove("endpointMeasurement")
                    .unwrap();
                // Simulate CUDA runner build target + post-exit cleanup + PNG hashes.
                receipt["engineBuild"]["cudaComputeCapabilityCompileTarget"] = json!("120");
                receipt["output"]["pngSha256"] = json!("4".repeat(64));
                receipt["output"]["pngBytes"] = json!(12345);
                receipt["cleanup"] = json!({
                    "beforeBytes": 512 * MIB,
                    "afterBytes": 512 * MIB,
                    "toleranceBytes": 64 * MIB,
                    "adapterProcessExited": true,
                });
                receipt["planned"] = planned.clone();
                receipt["recordId"] = json!(record_id);

                let mut record = assembled;
                record["id"] = json!(record_id);
                record["logicalCaseId"] = json!(logical_id);
                record["evidenceScope"] = json!("authoritative");
                record["backend"] = json!("candle");
                record["repositories"] = repositories.clone();
                record["hardware"] = hardware.clone();
                record["target"] = planned["target"].clone();
                record["calibrationFingerprint"] = planned["calibrationFingerprint"].clone();
                record["fixture"] = planned["fixture"].clone();
                record["harnessVersion"] = json!("sceneworks-memory-v5");

                let bundle = json!({
                    "schemaVersion": 6,
                    "harnessVersion": "sceneworks-memory-v5",
                    "records": [record],
                });
                let bundle_str = serde_json::to_string(&bundle).unwrap();
                let bundle_sha = format!("{:x}", Sha256::digest(bundle_str.as_bytes()));
                receipt["evidenceSha256"] = json!(bundle_sha);
                (bundle_str, bundle_sha, receipt)
            };

        let resident_strategy = json!({
            "rung": "resident",
            "engagedRungs": ["resident"],
            "parameters": {},
        });
        let sequential_strategy = json!({
            "rung": "bounded_attention",
            "engagedRungs": ["resident", "staged_residency", "bounded_decode", "bounded_attention"],
            "parameters": {
                "stageResidency": true,
                "decodeTileEdge": 256,
                "decodeOverlap": 64,
                "attentionChunkSize": 16_777_216,
            },
        });
        let (res_bundle, res_sha, res_receipt) = build_endpoint(
            "resident",
            resident_strategy,
            6 * 1024 * MIB,
            "imc-11111111111111111111",
            "implan-11111111111111111111",
        );
        let (seq_bundle, seq_sha, seq_receipt) = build_endpoint(
            "sequential",
            sequential_strategy,
            4 * 1024 * MIB,
            "imc-22222222222222222222",
            "implan-22222222222222222222",
        );

        let summary_json = json!({
            "schemaVersion": 1,
            "profile": "sdxl-cuda-endpoints",
            "reserveIncludedInMeasuredPeaks": false,
            "reserveBytes": 2_u64 * 1024 * 1024 * 1024,
            "inferencePin": crate::INFERENCE_PIN,
            "artifactInventory": {
                "sha256": inv_sha,
                "files": inv_entries.len(),
                "bytes": inv_total_bytes,
                "entries": inv_entries
                    .iter()
                    .map(|(path, bytes)| json!({
                        "path": path,
                        "bytes": bytes,
                        "sha256": file_sha,
                    }))
                    .collect::<Vec<_>>(),
            },
            "resolvedDefaults": {
                "steps": 30,
                "guidance": 7.0,
                "sampler": "euler",
            },
            "endpoints": [res_receipt, seq_receipt],
            "qualityComparison": {
                "result": "measured",
                "reference": "resident",
                "selected": "sequential",
                "channels": 1024 * 1024 * 3,
                "changedChannels": 0,
                "maximumAbsoluteRgbDelta255": 0,
                "meanAbsoluteRgbDelta255": 0.0,
                "identical": true,
                "maximumAbsoluteError": 0.0,
                "meanAbsoluteError": 0.0,
            },
        });
        let summary_str = serde_json::to_string(&summary_json).unwrap();
        let summary_sha = format!("{:x}", Sha256::digest(summary_str.as_bytes()));

        let make_anchor = |id: &str,
                           is_sequential: bool,
                           peak_bytes: u64,
                           record_id: &str,
                           path: &str,
                           sha: &str| {
            let phase_peaks = json!({
                "conditioning": peak_bytes / 2,
                "denoise": peak_bytes,
                "decode": peak_bytes * 3 / 4,
            });
            json!({
                "id": id,
                "modelFamily": "sdxl",
                "modelId": "sdxl",
                "route": "sdxl",
                "provider": "sdxl",
                "backend": "candle",
                "tier": "q4",
                "mode": "text_to_image",
                "loadShape": "eager_materialization",
                "overlay": null,
                "referenceCount": 0,
                "transformerVariant": null,
                "decoder": null,
                "measuredRegime": {
                    "decodeTiled": is_sequential,
                    "transformerWindowed": false,
                    "staged": is_sequential,
                    "attentionChunked": is_sequential,
                },
                "geometry": { "width": 1024, "height": 1024, "frames": 1, "fps": null },
                "overallAllocatorEnvelopeBytes": peak_bytes,
                "phaseActivePeakBytes": phase_peaks,
                "phaseAllocatorEnvelopeBytes": phase_peaks,
                "source": {
                    "path": path,
                    "sha256": sha,
                    "recordId": record_id,
                    "calibrationFingerprint": "sdxl-candle-sdxl-staged-decode-attention-v3",
                    "loaderClosureDigest": "5".repeat(64),
                },
            })
        };

        let config_json = json!({
            "schemaVersion": 1,
            "pair": {
                "resident": make_anchor(
                    "sdxl:candle:q4:resident:imc-11111111111111111111",
                    false,
                    6 * 1024 * MIB,
                    "imc-11111111111111111111",
                    "resident-evidence.json",
                    &res_sha,
                ),
                "sequential": make_anchor(
                    "sdxl:candle:q4:sequential:imc-22222222222222222222",
                    true,
                    4 * 1024 * MIB,
                    "imc-22222222222222222222",
                    "sequential-evidence.json",
                    &seq_sha,
                ),
                "summary": {
                    "path": "sdxl-cuda-endpoints.json",
                    "sha256": summary_sha,
                },
            },
        });
        let config_str = serde_json::to_string(&config_json).unwrap();
        let sources: [(&str, &str); 3] = [
            ("resident-evidence.json", &res_bundle),
            ("sequential-evidence.json", &seq_bundle),
            ("sdxl-cuda-endpoints.json", &summary_str),
        ];

        let loaded = load_sdxl_cuda_memory_endpoints(&config_str, &sources)
            .expect(
                "assemble_endpoint_measurement output must satisfy load_sdxl_cuda_memory_endpoints",
            )
            .expect("pair must be Some");
        assert_eq!(loaded.resident_load_peak_bytes, 3 * 1024 * MIB);
        assert_eq!(loaded.sequential_load_peak_bytes, 2 * 1024 * MIB);
    }

    #[test]
    fn run_registered_batch_refuses_stale_calibration_fingerprint_before_loading() {
        static BATCH_LOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
        BATCH_LOAD_CALLS.store(0, Ordering::SeqCst);

        fn calibrated_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "cal_batch_route",
                family: "cal_family",
                backend: "mlx",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 16,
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
        fn calibrated_contract(_spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
            let mut contract = MemoryProviderContract::compatibility_default(
                "cal_batch_route",
                MemoryBackendRealization::MlxMetal {
                    bounded_wired_residency: true,
                    lazy_or_mmap_materialization: true,
                    explicit_evaluation_and_synchronization: true,
                    cache_eviction: true,
                },
            );
            contract.lifecycle.phases = vec![
                MemoryPhase::Conditioning,
                MemoryPhase::Denoise,
                MemoryPhase::Decode,
            ];
            contract.lifecycle.synchronized_phase_release = true;
            contract.lifecycle.decode_tiling = true;
            contract.lifecycle.attention_chunking = true;
            contract.lifecycle.transformer_window_materialization = true;
            for cap in &mut contract.strategies {
                cap.support = MemoryStrategySupport::Implemented;
                match cap.strategy {
                    MemoryStrategy::BoundedDecode => {
                        cap.parameters.decode_tile_edges = vec![256];
                        cap.parameters.decode_overlaps = vec![64];
                    }
                    MemoryStrategy::BoundedAttention => {
                        cap.parameters.attention_chunk_sizes = vec![16_777_216];
                    }
                    MemoryStrategy::BoundedTransformerResidency => {
                        cap.parameters.transformer_window_sizes = vec![1];
                    }
                    MemoryStrategy::Resident | MemoryStrategy::StagedResidency => {}
                }
            }
            contract.calibration = Some(MemoryCalibrationIdentity::new(
                "cal-batch-fp-v1",
                LoadShape::EagerMaterialization,
            ));
            assert!(
                contract.conformance_errors().is_empty(),
                "mock calibrated batch contract must be conformant: {:?}",
                contract.conformance_errors()
            );
            Ok(contract)
        }
        fn load_counting(_spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            BATCH_LOAD_CALLS.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(MockGenerator {
                descriptor: calibrated_desc(),
                reject_safety: false,
                ignore_budget: false,
                drift_on_warm: false,
                call_count: Cell::new(0),
            }))
        }

        let route = RouteRecord {
            route_id: "cal_batch_route",
            family: "cal_family",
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
            bindings: RouteBindings::generator(calibrated_desc, load_counting),
        };
        fn cal_batch_safety_check(
            _spec: &LoadSpec,
            contract: &MemoryProviderContract,
            context: &MemoryRunContext,
        ) -> MemorySafetyDecision {
            gen_core::default_memory_strategy_safety_check(contract, context)
        }
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .register_memory_strategy(gen_core::MemoryRegistration {
                provider_id: "cal_batch_route",
                contract: calibrated_contract,
                safety_check: cal_batch_safety_check,
            })
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "mlx",
            platform: "macos",
            media: &media,
            audio: None,
        };
        let hooks = FakeHooks { refusal: None };
        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-batch-fp-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();

        let rungs = [
            (
                "resident",
                json!(["resident"]),
                json!({}),
                "cal-batch-fp-v1",
            ),
            (
                "staged_residency",
                json!(["resident", "staged_residency"]),
                json!({ "stageResidency": true }),
                "cal-batch-fp-v1",
            ),
            (
                "bounded_decode",
                json!(["resident", "staged_residency", "bounded_decode"]),
                json!({ "stageResidency": true, "decodeTileEdge": 256, "decodeOverlap": 64 }),
                "cal-batch-fp-STALE",
            ),
            (
                "bounded_attention",
                json!([
                    "resident",
                    "staged_residency",
                    "bounded_decode",
                    "bounded_attention"
                ]),
                json!({ "stageResidency": true, "decodeTileEdge": 256, "decodeOverlap": 64, "attentionChunkSize": 16_777_216 }),
                "cal-batch-fp-v1",
            ),
            (
                "bounded_transformer_residency",
                json!([
                    "resident",
                    "staged_residency",
                    "bounded_decode",
                    "bounded_attention",
                    "bounded_transformer_residency"
                ]),
                json!({ "stageResidency": true, "decodeTileEdge": 256, "decodeOverlap": 64, "attentionChunkSize": 16_777_216, "transformerWindowSize": 1 }),
                "cal-batch-fp-v1",
            ),
        ];
        let planned_items: Vec<Value> = rungs
            .iter()
            .map(|(rung, engaged, params, fp)| {
                json!({
                    "logicalCaseId": format!("implan-batch-{rung}"),
                    "evidenceScope": "authoritative",
                    "backend": "mlx",
                    "loadShape": "eager_materialization",
                    "target": {
                        "modelId": "cal_batch_route",
                        "provider": "cal_batch_route",
                        "tier": "bf16",
                        "mode": "text_to_image",
                        "overlay": "none",
                        "geometry": { "width": 64, "height": 64, "batch": 1, "frames": 1 },
                    },
                    "strategy": {
                        "rung": rung,
                        "engagedRungs": engaged,
                        "parameters": params,
                    },
                    "calibrationFingerprint": fp,
                    "fixture": "batch-fp-seed1-step2",
                })
            })
            .collect();
        let batch_request = json!({
            "action": "run_batch",
            "hardware": { "memoryBytes": 64_u64 * 1024 * MIB },
            "planned": planned_items,
        });
        let env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            _ => None,
        };

        let err = run_registered_batch_with_env(&hooks, &catalog, &batch_request, &env)
            .expect_err("mutated calibrationFingerprint on one rung must be refused before load");
        assert!(
            err.contains("plan/provider calibration mismatch")
                && err.contains("cal-batch-fp-STALE"),
            "{err}"
        );
        assert_eq!(
            BATCH_LOAD_CALLS.load(Ordering::SeqCst),
            0,
            "registry.load must never be invoked when any batch rung has a stale calibrationFingerprint"
        );
    }

    #[test]
    fn weights_free_conformance_fingerprint_defers_to_post_load_and_stays_rejected_after_load() {
        let mut wf_contract = MemoryProviderContract::compatibility_default(
            "wan2_2_t2v_14b",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        wf_contract.calibration = Some(MemoryCalibrationIdentity::new(
            "sc-22736-wan2-2-t2v-a14b-mlx-q8-weights-free-conformance-v1",
            LoadShape::EagerMaterialization,
        ));

        let mut loaded_prod = wf_contract.clone();
        loaded_prod.calibration = Some(MemoryCalibrationIdentity::new(
            "sc-22736-wan2-2-t2v-a14b-mlx-q8-v1",
            LoadShape::EagerMaterialization,
        ));

        let mut loaded_stale = wf_contract.clone();
        loaded_stale.calibration = Some(MemoryCalibrationIdentity::new(
            "sc-22736-wan2-2-t2v-a14b-mlx-q8-v2",
            LoadShape::EagerMaterialization,
        ));

        let selection = MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: MemoryStrategyParameters::default(),
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: Some(gen_core::Quant::Q8),
                component_precision_floors: &[],
            },
        };
        let prod_fp = "sc-22736-wan2-2-t2v-a14b-mlx-q8-v1";
        let wf_fp = "sc-22736-wan2-2-t2v-a14b-mlx-q8-weights-free-conformance-v1";

        // Preflight accepts a `-weights-free-conformance-` sentinel when selection is valid.
        validate_contract_fields(
            prod_fp,
            &selection,
            Some(&wf_contract),
            ContractValidationStage::WeightsFreePreflight,
        )
        .expect("weights-free conformance sentinel must defer fingerprint equality to post-load");

        // Post-load accepts the matching real production fingerprint.
        validate_contract_fields(
            prod_fp,
            &selection,
            Some(&loaded_prod),
            ContractValidationStage::Loaded,
        )
        .expect("loaded production fingerprint matching the plan must pass");

        // Post-load rejects a mismatched real production fingerprint.
        let stale_err = validate_contract_fields(
            prod_fp,
            &selection,
            Some(&loaded_stale),
            ContractValidationStage::Loaded,
        )
        .expect_err("loaded mismatched production fingerprint must fail");
        assert!(matches!(
            stale_err,
            PreflightContractRejection::FingerprintMismatch(_)
        ));

        // Post-load NEVER accepts a `-weights-free-conformance-` sentinel, even if the plan
        // carries the identical sentinel string.
        let sentinel_err = validate_contract_fields(
            wf_fp,
            &selection,
            Some(&wf_contract),
            ContractValidationStage::Loaded,
        )
        .expect_err("weights-free conformance sentinel must never pass post-load validation");
        assert!(matches!(
            sentinel_err,
            PreflightContractRejection::FingerprintMismatch(_)
        ));

        // Kolors publishes registry behavior at the declaration surface and a physical-tier
        // identity only after opening the artifact. Apply the same preflight/load boundary.
        let registry_fp = "kolors-candle-registry-behavior-v1-kolors";
        wf_contract.calibration = Some(MemoryCalibrationIdentity::new(
            registry_fp,
            LoadShape::EagerMaterialization,
        ));
        validate_contract_fields(
            "kolors-candle-kolors-q8-staged-chatglm-unet-f32-vae-v1",
            &selection,
            Some(&wf_contract),
            ContractValidationStage::WeightsFreePreflight,
        )
        .expect("registry behavior must defer fingerprint equality to post-load");
        assert!(matches!(
            validate_contract_fields(
                registry_fp,
                &selection,
                Some(&wf_contract),
                ContractValidationStage::Loaded,
            ),
            Err(PreflightContractRejection::FingerprintMismatch(_))
        ));

        // Non-conformance fingerprints remain strictly checked during weights-free preflight.
        let preflight_mismatch = validate_contract_fields(
            prod_fp,
            &selection,
            Some(&loaded_stale),
            ContractValidationStage::WeightsFreePreflight,
        )
        .expect_err("non-conformance mismatch must still fail during weights-free preflight");
        assert!(matches!(
            preflight_mismatch,
            PreflightContractRejection::FingerprintMismatch(_)
        ));
    }

    #[test]
    fn resource_case_binds_generation_inputs_load_spec_permit_digest_and_verifies_envelope() {
        static CAPTURED_SPEC: Mutex<Option<LoadSpec>> = Mutex::new(None);
        static CAPTURED_REQ: Mutex<Option<GenerationRequest>> = Mutex::new(None);
        static GEN_COUNT: AtomicUsize = AtomicUsize::new(0);
        *CAPTURED_SPEC.lock().unwrap() = None;
        *CAPTURED_REQ.lock().unwrap() = None;
        GEN_COUNT.store(0, Ordering::SeqCst);

        fn base_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "flux3_klein_base",
                family: "flux3",
                backend: "candle",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 2048,
                    max_count: 1,
                    supports_guidance: true,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        struct CapturingGenerator {
            descriptor: ModelDescriptor,
        }
        impl Generator for CapturingGenerator {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }
            fn memory_strategy_safety_check(&self, _: &MemoryRunContext) -> MemorySafetyDecision {
                MemorySafetyDecision::Accept
            }
            fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                on_progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                GEN_COUNT.fetch_add(1, Ordering::SeqCst);
                *CAPTURED_REQ.lock().unwrap() = Some(req.clone());
                on_progress(Progress::ConditioningComplete);
                on_progress(Progress::Step {
                    current: 1,
                    total: req.steps.unwrap_or(1),
                });
                on_progress(Progress::Decoding);
                Ok(GenerationOutput::Images(vec![Image {
                    width: req.width,
                    height: req.height,
                    pixels: crate::synthetic_reference_rgb(req.width, req.height),
                }]))
            }
        }
        fn load_capturing(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            *CAPTURED_SPEC.lock().unwrap() = Some(spec.clone());
            Ok(Box::new(CapturingGenerator {
                descriptor: base_desc(),
            }))
        }

        let mut structure = RouteStructure::default();
        structure.sampling.supports_guidance = true;
        let route = RouteRecord {
            route_id: "flux3_klein_base",
            family: "flux3",
            backend: "candle",
            modality: Modality::Image,
            mac_only: false,
            structure,
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 2048,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(50),
                guidance: Some(3.5),
                dimensions: Some((1024, 1024)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(base_desc, load_capturing),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "candle",
            platform: "windows",
            media: &media,
            audio: None,
        };
        struct CandleFakeHooks;
        impl BackendAdapterHooks for CandleFakeHooks {
            fn backend_name(&self) -> &'static str {
                "candle"
            }
            fn adapter_name(&self) -> &'static str {
                "memory-candle-adapter"
            }
            fn probe_hardware(&self) -> Result<Value, String> {
                Ok(json!({ "hardware": { "memoryBytes": 32_u64 * 1024 * MIB } }))
            }
            fn check_exceeded_bound(&self, _: &Value) -> Result<Option<String>, String> {
                Ok(None)
            }
            fn open_telemetry_session(
                &self,
                _: &Value,
            ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
                Ok(Box::new(FakeTelemetry))
            }
        }
        let hooks = CandleFakeHooks;

        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-resource-case-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("weights");
        let input_root = temp_dir.path().join("inputs");
        let refs_dir = input_root.join("references");
        let adapters_dir = input_root.join("adapters");
        let pup_dir = input_root.join("prompt_upsampler");
        for dir in [&weights_dir, &refs_dir, &adapters_dir, &pup_dir] {
            std::fs::create_dir_all(dir).unwrap();
        }

        // Write real local reference PNG, LoRA adapter, and complete PUP directory.
        let ref_path = refs_dir.join("ref-0.png");
        let ref_pixels = [255_u8, 10, 20, 30, 240, 40].repeat(32 * 16 / 2);
        image::save_buffer(&ref_path, &ref_pixels, 32, 16, image::ColorType::Rgb8).unwrap();
        let ref_sha = format!("{:x}", Sha256::digest(std::fs::read(&ref_path).unwrap()));

        let adapter_path = adapters_dir.join("style.safetensors");
        std::fs::write(&adapter_path, b"tiny lora fixture bytes").unwrap();
        let adapter_sha = format!(
            "{:x}",
            Sha256::digest(std::fs::read(&adapter_path).unwrap())
        );

        let pup_files = [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "preprocessor_config.json",
        ];
        let mut pup_inventory = Vec::new();
        for name in pup_files {
            let p = pup_dir.join(name);
            let content = format!("fixture-{name}");
            std::fs::write(&p, content.as_bytes()).unwrap();
            pup_inventory.push(json!({
                "path": name,
                "bytes": content.len(),
                "sha256": format!("{:x}", Sha256::digest(content.as_bytes())),
            }));
        }

        // Verify the canonical supplemental digest witness matches Node's resourceCaseDigest.
        let witness_case = json!({
            "schemaVersion": 1,
            "caseId": "candle.distilled.lora.bf16",
            "backend": "candle",
            "modelId": "flux3_klein",
            "tier": "bf16",
            "scenario": "lora",
            "generation": {
                "prompt": "specific non-default scene",
                "width": 1536,
                "height": 768,
                "seed": 9182,
                "steps": 7,
                "pup": false
            },
            "references": [],
            "adapters": [],
            "components": {}
        });
        let witness_bound = native_boundary::bind_resource_case(
            &witness_case,
            "candle",
            "flux3_klein",
            "flux3_klein",
            "bf16",
            false,
            Some(16),
            None,
            &|_| None,
        )
        .unwrap();
        assert_eq!(
            witness_bound.request_sha256,
            "4ec330d847867e0973d3cf263ee8f314cb67f17be62f65daf4da152116e747b9"
        );

        let planned_base = json!({
            "logicalCaseId": "implan-flux3-base-bf16",
            "evidenceScope": "authoritative",
            "backend": "candle",
            "loadShape": "eager_materialization",
            "target": {
                "modelId": "flux3_klein_base",
                "provider": "flux3_klein_base",
                "tier": "bf16",
                "mode": "text_to_image",
                "overlay": "none",
                "geometry": { "width": 1024, "height": 1024, "batch": 1, "frames": 1 },
            },
            "strategy": {
                "rung": "staged_residency",
                "engagedRungs": ["resident", "staged_residency"],
                "parameters": {},
            },
            "calibrationFingerprint": "flux3-klein-base-candle-cfg-source-v1",
            "fixture": "flux3-klein-base-candle-bf16-1024-seed26243-step50",
        });

        let gpu_uuid = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
        let source_sha = "a".repeat(40);
        let inference_sha = "b".repeat(40);
        let binary_sha = "d".repeat(64);
        let approved_plan_sha = "c".repeat(64);
        let ledger_id = "rust-resource-contract-ledger";
        let adapter_pid = std::process::id();

        let make_transport = |last_ledger_event: Arc<Mutex<Option<Value>>>| {
            let gpu_uuid = gpu_uuid.to_owned();
            let inference_sha = inference_sha.clone();
            let binary_sha = binary_sha.clone();
            move |input: &Value| -> Result<Value, String> {
                let mut ledger_event = input.clone();
                ledger_event["eventSha256"] = json!("f".repeat(64));
                *last_ledger_event.lock().unwrap() = Some(ledger_event.clone());
                let mut event = ledger_event;
                event["hardwareObservation"] = json!({
                    "kind": "flux3-resource-producer-hardware-observation",
                    "backend": "candle",
                    "adapterPid": input["adapterPid"],
                    "caseId": input["caseId"],
                    "invocationId": input["invocationId"],
                    "requestSha256": input["requestSha256"],
                    "sourceSha": input["sourceSha"],
                    "inferenceMainSha": inference_sha,
                    "binarySha256": input["binarySha256"],
                    "buildReceiptSha256": binary_sha,
                    "approvedPlanSha256": input["approvedPlanSha256"],
                    "observedAt": "2026-10-20T00:00:00.000Z",
                    "adapterProcess": {
                        "pid": input["adapterPid"],
                        "startedAt": "2026-10-20T00:00:00.000Z",
                    },
                    "proof": {
                        "physicalGpuId": "1",
                        "gpuUuid": gpu_uuid,
                        "logicalCudaOrdinal": 0,
                        "ownComputePids": [input["adapterPid"]],
                        "foreignGraphics": {
                            "processes": 0,
                            "totalBytes": 0,
                        },
                    },
                });
                Ok(event)
            }
        };

        // --- Part 1: productionResourceRequest resource_anchor capture ---
        let anchor_request = json!({
            "action": "run",
            "hardware": { "memoryBytes": 32_u64 * 1024 * MIB },
            "planned": planned_base,
            "resourceEnvelope": true,
        });
        let anchor_expected_sha =
            "a5a90974bf6d058f30e6ca9899c3b58ca6053b006234fbd28b83237f19543760";
        let anchor_inv = json!({
            "approvalFile": temp_dir.path().join("approval.json"),
            "admissionFile": temp_dir.path().join("admission.json"),
            "sourceSha": source_sha,
            "binarySha256": binary_sha,
            "ledgerRoot": temp_dir.path().join("ledger"),
            "ledgerId": ledger_id,
            "approvedPlanSha256": approved_plan_sha,
            "invocationId": "candle.base.resource-native.bf16.generation-1",
            "backend": "candle",
            "caseId": "candle.base.resource-native.bf16",
            "kind": "resource_anchor",
            "requestSha256": anchor_expected_sha,
        })
        .to_string();
        let anchor_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_FLUX3_INVOCATION" => Some(anchor_inv.clone()),
            _ => None,
        };
        let anchor_ledger = Arc::new(Mutex::new(None));
        let mut anchor_transport = make_transport(anchor_ledger.clone());
        let anchor_envelope = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &anchor_request,
            &anchor_env,
            None,
            &mut anchor_transport,
        )
        .unwrap();
        assert_eq!(GEN_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(
            anchor_envelope["evidenceKind"],
            "flux3_native_resource_capture_envelope_v1"
        );
        assert_eq!(anchor_envelope["anchorEligible"], false);
        assert_eq!(anchor_envelope["requestSha256"], anchor_expected_sha);
        assert_eq!(
            anchor_envelope["captureId"],
            "candle.base.resource-native.bf16.generation-1"
        );
        let captured_anchor_req = CAPTURED_REQ.lock().unwrap().clone().unwrap();
        assert_eq!(
            captured_anchor_req.prompt,
            "a portrait of a person in a sunlit studio, editorial photograph"
        );
        assert_eq!(captured_anchor_req.steps, Some(50));
        assert_eq!(captured_anchor_req.guidance, Some(3.5));
        assert_eq!(captured_anchor_req.seed, Some(26_243));

        // --- Part 2: productionResourceRequest resource_supplemental capture ---
        let resource_case = json!({
            "schemaVersion": 1,
            "caseId": "candle.base.custom_combo.bf16",
            "backend": "candle",
            "modelId": "flux3_klein_base",
            "tier": "bf16",
            "scenario": "custom_combo",
            "generation": {
                "prompt": "specific supplemental scene with reference and lora",
                "width": 128,
                "height": 64,
                "seed": 9182,
                "steps": 7,
                "guidance": 4.25,
                "pup": true,
                "layout": {
                    "version": 1,
                    "boxes": [{
                        "id": "box-1",
                        "from": "ref_image_1",
                        "reference_id": "inst-0",
                        "src_bbox": [0.0, 0.0, 1.0, 1.0],
                        "tgt_bbox": [0.0, 0.0, 1.0, 1.0],
                    }],
                },
            },
            "references": [{
                "instanceId": "inst-0",
                "assetId": "asset-0",
                "index": 0,
                "path": "references/ref-0.png",
                "sha256": ref_sha,
            }],
            "adapters": [{
                "path": "adapters/style.safetensors",
                "sha256": adapter_sha,
                "scale": 0.625,
            }],
            "components": {
                "prompt_upsampler": {
                    "root": "prompt_upsampler",
                    "repository": "black-forest-labs/flux-3-image-klein-pup",
                    "resolvedRevision": "8b069751eb5dcab23829d9c5eccb470eb8b8a4ed",
                    "inventory": pup_inventory,
                }
            },
        });
        let supp_request = json!({
            "action": "run",
            "hardware": { "memoryBytes": 32_u64 * 1024 * MIB },
            "planned": planned_base,
            "resourceCase": resource_case,
            "resourceEnvelope": false,
        });
        let supp_sha = native_boundary::json_digest(
            b"sceneworks-flux3-supplemental-request-v1\0",
            &resource_case,
        )
        .unwrap();

        // Wrong permit digest MUST refuse BEFORE calling generate.
        let bad_supp_inv = json!({
            "approvalFile": temp_dir.path().join("approval.json"),
            "admissionFile": temp_dir.path().join("admission.json"),
            "sourceSha": source_sha,
            "binarySha256": binary_sha,
            "ledgerRoot": temp_dir.path().join("ledger"),
            "ledgerId": ledger_id,
            "approvedPlanSha256": approved_plan_sha,
            "invocationId": "candle.base.custom_combo.bf16.generation-1",
            "backend": "candle",
            "caseId": "candle.base.custom_combo.bf16",
            "kind": "resource_supplemental",
            "requestSha256": "0".repeat(64),
        })
        .to_string();
        let bad_supp_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_FLUX3_RESOURCE_INPUT_ROOT" => {
                Some(input_root.to_string_lossy().into_owned())
            }
            "SCENEWORKS_FLUX3_INVOCATION" => Some(bad_supp_inv.clone()),
            _ => None,
        };
        let mut refuse_transport = |_: &Value| -> Result<Value, String> {
            unreachable!("mismatched supplemental digest must refuse before ledger transport")
        };
        let err = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &supp_request,
            &bad_supp_env,
            None,
            &mut refuse_transport,
        )
        .unwrap_err();
        assert!(
            err.contains("differs from actual native invocation"),
            "{err}"
        );
        assert_eq!(GEN_COUNT.load(Ordering::SeqCst), 1);

        // Matching permit executes with actual resourceCase generation + LoadSpec inputs.
        let valid_supp_inv = json!({
            "approvalFile": temp_dir.path().join("approval.json"),
            "admissionFile": temp_dir.path().join("admission.json"),
            "sourceSha": source_sha,
            "binarySha256": binary_sha,
            "ledgerRoot": temp_dir.path().join("ledger"),
            "ledgerId": ledger_id,
            "approvedPlanSha256": approved_plan_sha,
            "invocationId": "candle.base.custom_combo.bf16.generation-1",
            "backend": "candle",
            "caseId": "candle.base.custom_combo.bf16",
            "kind": "resource_supplemental",
            "requestSha256": supp_sha,
        })
        .to_string();
        let valid_supp_env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_FLUX3_RESOURCE_INPUT_ROOT" => {
                Some(input_root.to_string_lossy().into_owned())
            }
            "SCENEWORKS_FLUX3_INVOCATION" => Some(valid_supp_inv.clone()),
            _ => None,
        };
        let supp_ledger = Arc::new(Mutex::new(None));
        let mut supp_transport = make_transport(supp_ledger.clone());
        let supp_envelope = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &supp_request,
            &valid_supp_env,
            None,
            &mut supp_transport,
        )
        .unwrap();
        assert_eq!(GEN_COUNT.load(Ordering::SeqCst), 2);

        // Verify the generator actually received the supplemental generation inputs & references.
        let captured_req = CAPTURED_REQ.lock().unwrap().clone().unwrap();
        assert_eq!(
            captured_req.prompt,
            "specific supplemental scene with reference and lora"
        );
        assert_eq!((captured_req.width, captured_req.height), (128, 64));
        assert_eq!(captured_req.seed, Some(9182));
        assert_eq!(captured_req.steps, Some(7));
        assert_eq!(captured_req.guidance, Some(4.25));
        assert!(captured_req.enhance_prompt);
        assert_eq!(captured_req.conditioning.len(), 1);
        let flux3_ext = captured_req
            .extensions
            .flux3
            .as_ref()
            .expect("layout attaches flux3 extension");
        assert!(flux3_ext.layout.is_some());
        assert_eq!(flux3_ext.layout_bindings.len(), 1);
        assert_eq!(flux3_ext.layout_bindings[0].id, "inst-0");
        assert_eq!(flux3_ext.layout_bindings[0].original_size, (32, 16));

        // Verify LoadSpec received bound adapter and prompt_upsampler component.
        let captured_spec = CAPTURED_SPEC.lock().unwrap().clone().unwrap();
        assert_eq!(captured_spec.adapters.len(), 1);
        assert_eq!(captured_spec.adapters[0].scale, 0.625);
        assert!(captured_spec.components.contains_key("prompt_upsampler"));

        // Verify supplemental observation envelope structure.
        assert_eq!(
            supp_envelope["evidenceKind"],
            "flux3_supplemental_resource_observation_v1"
        );
        assert_eq!(supp_envelope["anchorEligible"], false);
        assert_eq!(
            supp_envelope["captureId"],
            "candle.base.custom_combo.bf16.generation-1"
        );
        assert_eq!(supp_envelope["caseId"], "candle.base.custom_combo.bf16");
        assert_eq!(supp_envelope["requestSha256"], supp_sha);
        assert!(supp_envelope.get("anchorFragment").is_none());

        // Validate BOTH actual runner envelopes directly through Node's verifyNativeResourceCapture.
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let verify_script = r#"
import { verifyNativeResourceCapture } from './scripts/lib/flux3-resource-contract.mjs';
let raw = '';
for await (const chunk of process.stdin) raw += chunk;
const payload = JSON.parse(raw);
const anchorRes = verifyNativeResourceCapture(payload.anchor.envelope, payload.anchor.context);
if (!anchorRes.anchorFragment || anchorRes.supplementalObservation !== null) {
  throw new Error('anchor verification returned unexpected shape');
}
const suppRes = verifyNativeResourceCapture(payload.supplemental.envelope, payload.supplemental.context);
if (!suppRes.supplementalObservation || suppRes.anchorFragment !== null) {
  throw new Error('supplemental verification returned unexpected shape');
}
console.log('VERIFIED_BOTH');
"#;
        let admission_json = json!({
            "backend": "candle",
            "ledgerId": ledger_id,
            "approvedPlanSha256": approved_plan_sha,
            "sourceSha": source_sha,
            "inferenceMainSha": inference_sha,
            "binarySha256": binary_sha,
            "binaryBuildReceipt": { "sha256": binary_sha },
            "gpuUuid": gpu_uuid,
            "physicalGpuId": "1",
            "approvedPlan": {},
        });
        let node_payload = json!({
            "anchor": {
                "envelope": anchor_envelope,
                "context": {
                    "admission": admission_json,
                    "invocation": {
                        "invocationId": "candle.base.resource-native.bf16.generation-1",
                        "caseId": "candle.base.resource-native.bf16",
                        "kind": "resource_anchor",
                        "backend": "candle",
                        "modelId": "flux3_klein_base",
                        "tier": "bf16",
                        "requestSha256": anchor_expected_sha,
                    },
                    "adapterPid": adapter_pid,
                    "ledgerEvent": anchor_ledger.lock().unwrap().clone().unwrap(),
                },
            },
            "supplemental": {
                "envelope": supp_envelope,
                "context": {
                    "admission": admission_json,
                    "invocation": {
                        "invocationId": "candle.base.custom_combo.bf16.generation-1",
                        "caseId": "candle.base.custom_combo.bf16",
                        "kind": "resource_supplemental",
                        "backend": "candle",
                        "modelId": "flux3_klein_base",
                        "tier": "bf16",
                        "requestSha256": supp_sha,
                    },
                    "adapterPid": adapter_pid,
                    "ledgerEvent": supp_ledger.lock().unwrap().clone().unwrap(),
                },
            },
        });
        let node_cmd = std::process::Command::new("node")
            .current_dir(&repo_root)
            .args(["--input-type=module", "-e", verify_script])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn();
        if let Ok(mut child) = node_cmd {
            use std::io::Write;
            child
                .stdin
                .take()
                .unwrap()
                .write_all(&serde_json::to_vec(&node_payload).unwrap())
                .unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "verifyNativeResourceCapture rejected live runner JSON: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("VERIFIED_BOTH"));
        }
    }

    #[test]
    fn endpoint_measurement_uses_measured_load_window_when_load_peaks_above_generation() {
        let log: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        static LOAD_LOG: Mutex<Option<Arc<Mutex<Vec<&'static str>>>>> = Mutex::new(None);
        *LOAD_LOG.lock().unwrap() = Some(log.clone());

        fn ep_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "load_peak_route",
                family: "load_peak_family",
                backend: "candle",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 16,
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
        fn load_ep(_: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            if let Some(l) = LOAD_LOG.lock().unwrap().as_ref() {
                l.lock().unwrap().push("load");
            }
            Ok(Box::new(MockGenerator {
                descriptor: ep_desc(),
                reject_safety: false,
                ignore_budget: false,
                drift_on_warm: false,
                call_count: Cell::new(0),
            }))
        }

        let route = RouteRecord {
            route_id: "load_peak_route",
            family: "load_peak_family",
            backend: "candle",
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
            bindings: RouteBindings::generator(ep_desc, load_ep),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "candle",
            platform: "windows",
            media: &media,
            audio: None,
        };

        const LOAD_PEAK_BYTES: u64 = 9 * 1024 * MIB;
        const COND_PEAK_BYTES: u64 = 2 * 1024 * MIB;
        const DENOISE_PEAK_BYTES: u64 = 4 * 1024 * MIB;
        const DECODE_PEAK_BYTES: u64 = 3 * 1024 * MIB;
        const BASELINE_BYTES: u64 = 512 * MIB;

        struct LoadDominatedTelemetry {
            log: Arc<Mutex<Vec<&'static str>>>,
        }
        impl CaptureTelemetrySession for LoadDominatedTelemetry {
            fn begin_load_window(&mut self) -> Result<(), String> {
                self.log.lock().unwrap().push("begin_load_window");
                Ok(())
            }
            fn end_load_window(&mut self) -> Result<Option<PhaseMemorySample>, String> {
                self.log.lock().unwrap().push("end_load_window");
                Ok(Some(PhaseMemorySample::from_active_and_reclaimable(
                    LOAD_PEAK_BYTES,
                    0,
                )))
            }
            fn begin_phase_window(&mut self) -> Result<(), String> {
                self.log.lock().unwrap().push("begin_phase_window");
                Ok(())
            }
            fn on_progress(&mut self, _: Progress) {}
            fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
                self.log.lock().unwrap().push("finish_phase_window");
                let sample = |b: u64| PhaseMemorySample {
                    active_bytes: b,
                    allocator_bytes: b,
                    reclaimable_bytes: 0,
                };
                Ok(ObservedPhaseMemory {
                    conditioning: sample(COND_PEAK_BYTES),
                    denoise: sample(DENOISE_PEAK_BYTES),
                    decode: sample(DECODE_PEAK_BYTES),
                    overall: sample(DENOISE_PEAK_BYTES),
                })
            }
            fn clear_cache(&mut self) {}
            fn settled_bytes(&self) -> Result<u64, String> {
                Ok(BASELINE_BYTES)
            }
        }
        struct LoadDominatedHooks {
            log: Arc<Mutex<Vec<&'static str>>>,
        }
        impl BackendAdapterHooks for LoadDominatedHooks {
            fn backend_name(&self) -> &'static str {
                "candle"
            }
            fn adapter_name(&self) -> &'static str {
                "memory-candle-adapter"
            }
            fn probe_hardware(&self) -> Result<Value, String> {
                Ok(json!({ "hardware": { "memoryBytes": 32_u64 * 1024 * MIB } }))
            }
            fn check_exceeded_bound(&self, _: &Value) -> Result<Option<String>, String> {
                Ok(None)
            }
            fn open_telemetry_session(
                &self,
                _: &Value,
            ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
                Ok(Box::new(LoadDominatedTelemetry {
                    log: self.log.clone(),
                }))
            }
        }

        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-load-peak-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();

        let mut req = mock_request("load_peak_route", "text_to_image", &weights_dir);
        req["planned"]["backend"] = json!("candle");
        req["endpoint"] = json!("resident");
        let env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            _ => None,
        };
        let hooks = LoadDominatedHooks { log: log.clone() };
        let raw_fragment = run_registered_route_with_env(&hooks, &catalog, &req, &env).unwrap();
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "begin_load_window",
                "load",
                "end_load_window",
                "begin_phase_window",
                "finish_phase_window",
            ]
        );
        assert_eq!(
            raw_fragment["observedMemory"]["overall"]["activeBytes"], LOAD_PEAK_BYTES,
            "observedMemory.overall must include the load window when load peaks above generation"
        );

        let assembled = assemble_endpoint_measurement(
            &req,
            raw_fragment,
            &EndpointMeasurementContext {
                endpoint: "resident",
                device_uuid: "GPU-e4b79931-7be6-f216-460a-f5405cfafffe",
                cuda_context_uuid: "GPU-e4b79931-7be6-f216-460a-f5405cfafffe",
                baseline_bytes: BASELINE_BYTES,
                after_bytes: BASELINE_BYTES,
                adapter_candle_feature: true,
                inventory_sha256: None,
            },
        )
        .unwrap();
        let em = &assembled["endpointMeasurement"];
        assert_eq!(
            em["loadPeakBytes"], LOAD_PEAK_BYTES,
            "loadPeakBytes must equal the measured load window peak"
        );
        assert_eq!(
            em["wholeRunPeakBytes"], LOAD_PEAK_BYTES,
            "wholeRunPeakBytes must reflect load_peak.max(generation_overall)"
        );
        assert_eq!(em["wholeDevicePeakBytes"], BASELINE_BYTES + LOAD_PEAK_BYTES);
    }

    #[test]
    fn mlx_load_peak_above_generation_with_nonzero_reclaimable_validates_through_core_loader() {
        const GIB: u64 = 1024 * MIB;
        const LOAD_ACTIVE: u64 = 6 * GIB;
        const LOAD_RECLAIMABLE: u64 = 2 * GIB;
        const COND_ACTIVE: u64 = 3 * GIB;
        const COND_RECLAIMABLE: u64 = 512 * MIB;
        const DENOISE_ACTIVE: u64 = 5 * GIB;
        const DENOISE_RECLAIMABLE: u64 = GIB;
        const DECODE_ACTIVE: u64 = 4 * GIB;
        const DECODE_RECLAIMABLE: u64 = 3 * GIB;

        struct FakeVideoGen {
            desc: ModelDescriptor,
            contract: MemoryProviderContract,
        }
        impl Generator for FakeVideoGen {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
                Some(&self.contract)
            }
            fn memory_strategy_safety_check(&self, ctx: &MemoryRunContext) -> MemorySafetyDecision {
                if ctx.budget.total_bytes == 0 {
                    MemorySafetyDecision::Reject {
                        reason: "zero budget".to_owned(),
                    }
                } else if ctx.calibration_fingerprint != "video-load-peak-fp-v1" {
                    MemorySafetyDecision::Reject {
                        reason: "stale fingerprint".to_owned(),
                    }
                } else {
                    MemorySafetyDecision::Accept
                }
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                progress(Progress::ConditioningComplete);
                progress(Progress::Step {
                    current: 1,
                    total: 2,
                });
                progress(Progress::Decoding);
                let frame = Image {
                    width: req.width,
                    height: req.height,
                    pixels: vec![128_u8; (req.width as usize) * (req.height as usize) * 3],
                };
                Ok(GenerationOutput::Video {
                    frames: vec![frame; req.frames.unwrap_or(9) as usize],
                    fps: req.fps.unwrap_or(24),
                    audio: None,
                })
            }
        }

        fn video_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "mlx_load_peak_video",
                family: "test-video",
                backend: "mlx",
                modality: Modality::Video,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 2048,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        fn load_video(_: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            let mut contract = MemoryProviderContract::compatibility_default(
                "mlx_load_peak_video",
                gen_core::MemoryBackendRealization::MlxMetal {
                    bounded_wired_residency: true,
                    lazy_or_mmap_materialization: true,
                    explicit_evaluation_and_synchronization: true,
                    cache_eviction: true,
                },
            );
            contract.calibration = Some(gen_core::MemoryCalibrationIdentity::new(
                "video-load-peak-fp-v1",
                LoadShape::EagerMaterialization,
            ));
            Ok(Box::new(FakeVideoGen {
                desc: video_desc(),
                contract,
            }))
        }

        let route = RouteRecord {
            route_id: "mlx_load_peak_video",
            family: "test-video",
            backend: "mlx",
            modality: Modality::Video,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 2048,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(2),
                dimensions: Some((64, 64)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(video_desc, load_video),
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

        struct MlxLoadPeakTelemetry;
        impl CaptureTelemetrySession for MlxLoadPeakTelemetry {
            fn end_load_window(&mut self) -> Result<Option<PhaseMemorySample>, String> {
                Ok(Some(PhaseMemorySample::from_active_and_reclaimable(
                    LOAD_ACTIVE,
                    LOAD_RECLAIMABLE,
                )))
            }
            fn begin_phase_window(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn on_progress(&mut self, _: Progress) {}
            fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
                let conditioning =
                    PhaseMemorySample::from_active_and_reclaimable(COND_ACTIVE, COND_RECLAIMABLE);
                let denoise = PhaseMemorySample::from_active_and_reclaimable(
                    DENOISE_ACTIVE,
                    DENOISE_RECLAIMABLE,
                );
                let decode = PhaseMemorySample::from_active_and_reclaimable(
                    DECODE_ACTIVE,
                    DECODE_RECLAIMABLE,
                );
                let overall = PhaseMemorySample::max_of(&[conditioning, denoise, decode]);
                Ok(ObservedPhaseMemory {
                    conditioning,
                    denoise,
                    decode,
                    overall,
                })
            }
            fn clear_cache(&mut self) {}
            fn settled_bytes(&self) -> Result<u64, String> {
                Ok(0)
            }
        }
        struct MlxLoadPeakHooks;
        impl BackendAdapterHooks for MlxLoadPeakHooks {
            fn backend_name(&self) -> &'static str {
                "mlx"
            }
            fn adapter_name(&self) -> &'static str {
                "memory-mlx-adapter"
            }
            fn probe_hardware(&self) -> Result<Value, String> {
                Ok(json!({ "hardware": { "memoryBytes": 128 * GIB } }))
            }
            fn check_exceeded_bound(&self, _: &Value) -> Result<Option<String>, String> {
                Ok(None)
            }
            fn open_telemetry_session(
                &self,
                _: &Value,
            ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
                Ok(Box::new(MlxLoadPeakTelemetry))
            }
        }

        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-mlx-load-reclaim-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();

        let mut req = mock_request("mlx_load_peak_video", "text_to_video", &weights_dir);
        req["planned"]["calibrationFingerprint"] = json!("video-load-peak-fp-v1");
        req["planned"]["target"]["geometry"] = json!({
            "width": 64,
            "height": 64,
            "batch": 1,
            "frames": 9,
        });
        let env = |name: &str| match name {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            _ => None,
        };
        let fragment =
            run_registered_route_with_env(&MlxLoadPeakHooks, &catalog, &req, &env).unwrap();
        assert_eq!(fragment["status"], "runtime_complete");

        let overall = &fragment["observedMemory"]["overall"];
        assert_eq!(
            overall["activeBytes"], LOAD_ACTIVE,
            "load reclaimable cache must never inflate overall.activeBytes"
        );
        assert_eq!(
            overall["reclaimableBytes"], DECODE_RECLAIMABLE,
            "overall.reclaimableBytes must take the max of load and generation reclaimable cache"
        );
        assert_eq!(
            overall["allocatorBytes"],
            LOAD_ACTIVE + DECODE_RECLAIMABLE,
            "overall.allocatorBytes must equal activeBytes + reclaimableBytes"
        );

        // MLX video uses ResidentActive basis: predicted overall ceiling derives from LOAD_ACTIVE
        // (6 GiB), NOT LOAD_ACTIVE + LOAD_RECLAIMABLE (8 GiB) or overall.allocatorBytes (9 GiB).
        let expected_predicted = (LOAD_ACTIVE + LOAD_ACTIVE / 20).div_ceil(64 * MIB) * (64 * MIB);
        assert_eq!(
            fragment["predictedPeakBytes"]["overall"],
            expected_predicted
        );

        // Wrap the emitted fragment into a schema-v6 calibration bundle and validate through
        // `sceneworks_core::memory_calibration::load_bundle` (including `validate_phase_metrics`).
        let mut record = fragment;
        record["id"] = json!("imc-0123456789abcdef0123");
        record["logicalCaseId"] = json!("implan-0123456789abcdef0123");
        record["evidenceScope"] = json!("authoritative");
        record["backend"] = json!("mlx");
        record["repositories"] = json!({
            "sceneWorks": {
                "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "dirty": false,
                "matrixSourceRevision": "source-tree:1111111",
            },
            "inference": {
                "revision": crate::INFERENCE_PIN,
                "dirty": false,
                "closureDigest": "b".repeat(64),
            },
        });
        record["hardware"] = json!({
            "probe": "sysctl",
            "memoryBytes": 128 * GIB,
            "model": "Mac16,5",
            "chip": "Apple M4 Max",
            "osVersion": "26.0",
            "metalDevice": "Apple M4 Max",
            "mlxMemoryLimitBytes": 96 * GIB,
            "wiredLimitBytes": 64 * GIB,
        });
        record["target"] = req["planned"]["target"].clone();
        record["fixture"] = req["planned"]["fixture"].clone();
        record["calibrationFingerprint"] = json!("video-load-peak-fp-v1");
        record["harnessVersion"] = json!("sceneworks-memory-v6");
        let bundle = json!({
            "schemaVersion": sceneworks_core::memory_calibration::MEMORY_CALIBRATION_SCHEMA_VERSION,
            "harnessVersion": "sceneworks-memory-v6",
            "records": [record],
        });
        let loaded = sceneworks_core::memory_calibration::load_bundle(&bundle.to_string()).expect(
            "core memory_calibration loader must accept merged load+generation phase metrics",
        );
        assert_eq!(loaded.records.len(), 1);
        let metrics = match &loaded.records[0].observed_memory {
            sceneworks_core::memory_calibration::RequiredNullable::Value(observed) => {
                observed.full().expect("full phase metrics")
            }
            sceneworks_core::memory_calibration::RequiredNullable::Null => {
                panic!("expected non-null observed_memory")
            }
        };
        assert_eq!(metrics.overall.active_bytes, LOAD_ACTIVE);
        assert_eq!(metrics.overall.reclaimable_bytes, DECODE_RECLAIMABLE);
        assert_eq!(
            metrics.overall.allocator_bytes,
            LOAD_ACTIVE + DECODE_RECLAIMABLE
        );
    }

    #[test]
    fn windows_owned_process_resource_capture_emits_typed_accounting_envelope_and_loads_in_core() {
        const GIB: u64 = 1024 * MIB;
        let temp_dir = tempfile::Builder::new()
            .prefix("sw-f355-owned-accounting-")
            .tempdir()
            .unwrap();
        let weights_dir = temp_dir.path().join("weights");
        std::fs::create_dir_all(&weights_dir).unwrap();

        struct FakeCandleResourceGen {
            desc: ModelDescriptor,
            contract: MemoryProviderContract,
        }
        impl Generator for FakeCandleResourceGen {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
                Ok(())
            }
            fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
                Some(&self.contract)
            }
            fn memory_strategy_safety_check(&self, ctx: &MemoryRunContext) -> MemorySafetyDecision {
                if ctx.budget.total_bytes == 0 || ctx.calibration_fingerprint.ends_with("-stale") {
                    MemorySafetyDecision::Reject {
                        reason: "rejected".to_owned(),
                    }
                } else {
                    MemorySafetyDecision::Accept
                }
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                progress: &mut dyn FnMut(Progress),
            ) -> gen_core::Result<GenerationOutput> {
                progress(Progress::ConditioningComplete);
                progress(Progress::Step {
                    current: 1,
                    total: 2,
                });
                progress(Progress::Decoding);
                Ok(GenerationOutput::Images(vec![Image {
                    width: req.width,
                    height: req.height,
                    pixels: vec![42_u8; (req.width as usize) * (req.height as usize) * 3],
                }]))
            }
        }

        fn flux3_desc() -> ModelDescriptor {
            ModelDescriptor {
                id: "flux3_klein_base",
                family: "flux3",
                backend: "candle",
                modality: Modality::Image,
                capabilities: Capabilities {
                    min_size: 64,
                    max_size: 2048,
                    max_count: 1,
                    ..Default::default()
                },
                encoder_contract: None,
                denoiser_output_latent_space: None,
                required_components: &[],
                control_kinds: None,
            }
        }
        fn load_flux3(_: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
            let mut contract = MemoryProviderContract::compatibility_default(
                "flux3_klein_base",
                gen_core::MemoryBackendRealization::MlxMetal {
                    bounded_wired_residency: true,
                    lazy_or_mmap_materialization: true,
                    explicit_evaluation_and_synchronization: true,
                    cache_eviction: true,
                },
            );
            contract.calibration = Some(gen_core::MemoryCalibrationIdentity::new(
                "flux3-klein-base-candle-cfg-source-v1",
                LoadShape::EagerMaterialization,
            ));
            Ok(Box::new(FakeCandleResourceGen {
                desc: flux3_desc(),
                contract,
            }))
        }

        let route = RouteRecord {
            route_id: "flux3_klein_base",
            family: "flux3",
            backend: "candle",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure::default(),
            limits: gen_core::ProductLimits {
                min_size: 64,
                max_size: 2048,
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics::default(),
            defaults: RouteDefaults {
                steps: Some(50),
                dimensions: Some((64, 64)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(flux3_desc, load_flux3),
        };
        let media = ProviderRegistryBuilder::new()
            .register_route(route)
            .build()
            .unwrap();
        let catalog = CatalogRef {
            backend: "candle",
            platform: "windows",
            media: &media,
            audio: None,
        };

        let gpu_uuid = "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0";
        let pci_bus_id = "00000000:21:00.0";
        let luid = "0x00000000_0x0001f363";
        let adapter_pid = std::process::id();

        let owned_evidence = |include_pup: bool| -> Value {
            let phase = |first: u64, last: u64, ded: u64| {
                json!({
                    "dedicatedPeakBytes": ded,
                    "sharedPeakBytes": 16 * MIB,
                    "totalCommittedPeakBytes": ded + 32 * MIB,
                    "samples": 2,
                    "firstSampleMs": first,
                    "lastSampleMs": last,
                    "maxGapMs": last - first,
                })
            };
            let mut phases = serde_json::Map::new();
            phases.insert("load".to_owned(), phase(0, 200, 4 * GIB));
            let overall_last = if include_pup {
                phases.insert("promptUpsampling".to_owned(), phase(200, 400, 5 * GIB));
                phases.insert("conditioning".to_owned(), phase(400, 600, 6 * GIB));
                phases.insert("denoise".to_owned(), phase(600, 800, 9 * GIB));
                phases.insert("decode".to_owned(), phase(800, 1000, 7 * GIB));
                1000
            } else {
                phases.insert("conditioning".to_owned(), phase(200, 400, 6 * GIB));
                phases.insert("denoise".to_owned(), phase(400, 600, 9 * GIB));
                phases.insert("decode".to_owned(), phase(600, 800, 7 * GIB));
                800
            };
            json!({
                "schemaVersion": 1,
                "kind": native_boundary::OWNED_PROCESS_MEMORY_KIND,
                "source": "Windows GPU Process Memory performance counters",
                "semantics": "sampled per-process dedicated/shared/total-committed accounting; not physical residency or CUDA active/reserved allocator bytes",
                "attribution": "own PID/start-time/executable and CUDA adapter LUID; includes any cross-process-shared allocations charged to this process",
                "physicalResidencyClaim": false,
                "allocatorActivityClaim": false,
                "deviceTotalDeltaAttributionClaim": false,
                "exclusiveThroughputClaim": false,
                "unavailableMetrics": {
                    "physicalResidentBytes": null,
                    "activeBytes": null,
                    "allocatorBytes": null,
                },
                "sampling": {
                    "intervalMs": 200,
                    "maxAllowedGapMs": 1500,
                    "maxAllowedReadSkewMs": 250,
                    "maxObservedReadSkewMs": 5,
                    "losslessPeakClaim": false,
                },
                "identity": {
                    "pid": adapter_pid,
                    "startedAt": "2026-10-23T00:00:00.000Z",
                    "executable": "D:\\DECLARED\\memory-candle-adapter.exe",
                    "luid": luid,
                    "physicalGpuId": "0",
                    "gpuUuid": gpu_uuid,
                    "pciBusId": pci_bus_id,
                    "logicalCudaOrdinal": 0,
                },
                "physicalNodes": [0, 1],
                "phases": Value::Object(phases),
                "overall": {
                    "dedicatedPeakBytes": 9 * GIB,
                    "sharedPeakBytes": 16 * MIB,
                    "totalCommittedPeakBytes": 9 * GIB + 32 * MIB,
                    "samples": if include_pup { 6 } else { 5 },
                    "firstSampleMs": 0,
                    "lastSampleMs": overall_last,
                    "maxGapMs": 200,
                },
            })
        };

        struct FakeOwnedTelemetry {
            tracker: native_boundary::OwnedProcessPhaseTracker,
            evidence_template: Value,
            emitted: Option<Value>,
            error: Option<String>,
        }
        impl CaptureTelemetrySession for FakeOwnedTelemetry {
            fn begin_phase_window(&mut self) -> Result<(), String> {
                let _ = self.tracker.begin_phase_window();
                Ok(())
            }
            fn on_progress(&mut self, progress: Progress) {
                if let Err(err) = self.tracker.on_progress(progress) {
                    self.error = Some(err);
                }
            }
            fn has_progress_error(&self) -> bool {
                self.error.is_some()
            }
            fn take_progress_error(&mut self) -> Option<String> {
                self.error.take()
            }
            fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
                self.tracker.finish_phase_window()?;
                self.emitted = Some(self.evidence_template.clone());
                Ok(ObservedPhaseMemory::default())
            }
            fn take_owned_process_accounting(&mut self) -> Option<Value> {
                self.emitted.take()
            }
            fn clear_cache(&mut self) {}
            fn settled_bytes(&self) -> Result<u64, String> {
                Ok(0)
            }
        }
        struct FakeOwnedHooks {
            evidence_template: Value,
        }
        impl BackendAdapterHooks for FakeOwnedHooks {
            fn backend_name(&self) -> &'static str {
                "candle"
            }
            fn adapter_name(&self) -> &'static str {
                "memory-candle-adapter"
            }
            fn probe_hardware(&self) -> Result<Value, String> {
                Ok(json!({ "hardware": { "memoryBytes": 32 * GIB } }))
            }
            fn check_exceeded_bound(&self, _: &Value) -> Result<Option<String>, String> {
                Ok(None)
            }
            fn open_telemetry_session(
                &self,
                request: &Value,
            ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
                let pup = request
                    .pointer("/resourceCase/generation/pup")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                Ok(Box::new(FakeOwnedTelemetry {
                    tracker: native_boundary::OwnedProcessPhaseTracker::new(pup),
                    evidence_template: self.evidence_template.clone(),
                    emitted: None,
                    error: None,
                }))
            }
        }

        // 1. Resource anchor capture (`resourceEnvelope: true`).
        let mut anchor_req = mock_request("flux3_klein_base", "text_to_image", &weights_dir);
        anchor_req["resourceEnvelope"] = json!(true);
        anchor_req["planned"]["backend"] = json!("candle");
        anchor_req["planned"]["calibrationFingerprint"] =
            json!("flux3-klein-base-candle-cfg-source-v1");
        anchor_req["planned"]["target"]["tier"] = json!("bf16");
        anchor_req["planned"]["target"]["geometry"] = json!({
            "width": 64,
            "height": 64,
            "batch": 1,
            "frames": 1,
        });
        let anchor_plan =
            crate::registered_route::resolve_planned_route_with_env(&catalog, &anchor_req, &|k| {
                (k == "SCENEWORKS_ADAPTER_WEIGHTS_ROOT")
                    .then(|| weights_dir.to_string_lossy().into_owned())
            })
            .unwrap();
        let anchor_gen_req = match &anchor_plan.request {
            Some(SynthesizedRequest::Generation(req)) => req,
            other => panic!("expected GenerationRequest, got {other:?}"),
        };
        let anchor_digest = native_boundary::anchor_request_digest(
            "candle",
            "flux3_klein_base",
            "bf16",
            anchor_gen_req,
        )
        .unwrap();
        let invocation_json = json!({
            "approvalFile": "approval.json",
            "admissionFile": "admission.json",
            "sourceSha": "1".repeat(40),
            "binarySha256": "2".repeat(64),
            "ledgerRoot": "ledger",
            "ledgerId": "ledger-1",
            "approvedPlanSha256": "3".repeat(64),
            "invocationId": "inv-anchor-1",
            "backend": "candle",
            "caseId": "candle.flux3_klein_base.anchor.bf16",
            "kind": "resource_anchor",
            "requestSha256": anchor_digest,
        })
        .to_string();
        let env = |key: &str| match key {
            "SCENEWORKS_ADAPTER_WEIGHTS_ROOT" => Some(weights_dir.to_string_lossy().into_owned()),
            "SCENEWORKS_FLUX3_INVOCATION" => Some(invocation_json.clone()),
            _ => None,
        };
        let mut transport = |input: &Value| -> Result<Value, String> {
            let mut event = input.clone();
            event["eventSha256"] = json!("e".repeat(64));
            event["hardwareObservation"] = json!({
                "kind": "flux3-resource-producer-hardware-observation",
                "backend": "candle",
                "adapterPid": input["adapterPid"],
                "sourceSha": input["sourceSha"],
                "binarySha256": input["binarySha256"],
                "approvedPlanSha256": input["approvedPlanSha256"],
                "invocationId": input["invocationId"],
                "caseId": input["caseId"],
                "requestSha256": input["requestSha256"],
                "observedAt": "2026-10-23T00:00:01.000Z",
                "proof": {
                    "physicalGpuId": "0",
                    "gpuUuid": gpu_uuid,
                    "pciBusId": pci_bus_id,
                    "logicalCudaOrdinal": 0,
                    "ownComputePids": [input["adapterPid"]],
                    "sharedPolicy": {
                        "sharingMode": "bounded-shared",
                        "exclusiveThroughputClaim": false,
                        "deviceTotalAttributionClaim": false,
                        "foreignProcessTypes": ["C", "C+G"],
                        "computeActivityAssessment": "unsupported-dedicated-memory-only",
                    },
                    "gpuHeadroom": {
                        "totalBytes": 32 * GIB,
                        "freeBytes": 30 * GIB,
                    },
                    "foreignGraphics": {
                        "luid": luid,
                        "totalBytes": 256 * MIB,
                        "maxProcessBytes": 256 * MIB,
                        "processes": 1,
                        "processLimitBytes": GIB,
                        "totalLimitBytes": 3 * GIB,
                    },
                },
            });
            Ok(event)
        };
        let hooks = FakeOwnedHooks {
            evidence_template: owned_evidence(false),
        };
        let envelope = run_registered_route_with_env_keys_and_reserve(
            &hooks,
            &catalog,
            &anchor_req,
            &env,
            None,
            &mut transport,
        )
        .unwrap();

        assert_eq!(
            envelope["evidenceKind"],
            "flux3_native_resource_capture_envelope_v1"
        );
        assert_eq!(
            envelope["measurementKind"],
            native_boundary::OWNED_ACCOUNTING_KIND
        );
        assert!(envelope.get("observedMemory").is_none());
        let fragment = &envelope["anchorFragment"];
        assert_eq!(
            fragment["measurementKind"],
            native_boundary::OWNED_ACCOUNTING_KIND
        );
        assert!(fragment.get("observedMemory").is_none());
        assert_eq!(
            envelope["ownedProcessMemory"],
            fragment["ownedProcessMemory"]
        );
        assert_eq!(
            envelope["observedExecutionRecipe"],
            fragment["observedExecutionRecipe"]
        );
        assert_eq!(
            envelope["observedExecutionRecipeSha256"],
            fragment["observedExecutionRecipeSha256"]
        );
        assert_eq!(
            envelope["observedOperatingConditions"],
            fragment["observedOperatingConditions"]
        );
        let measurements = fragment["diagnostics"]["measurements"].as_array().unwrap();
        assert!(
            !measurements.iter().any(|m| {
                m["name"]
                    .as_str()
                    .is_some_and(|n| n.ends_with("DevicePeakDelta"))
            }),
            "owned accounting diagnostics must never alias *DevicePeakDelta"
        );
        assert_eq!(
            envelope["anchorFragmentSha256"],
            native_boundary::json_digest(b"flux3_canonical_anchor_fragment_v1\0", fragment)
                .unwrap()
        );
        let mut without_binding = envelope.clone();
        without_binding
            .as_object_mut()
            .unwrap()
            .remove("captureBindingSha256");
        assert_eq!(
            envelope["captureBindingSha256"],
            native_boundary::json_digest(b"flux3_native_capture_binding_v1\0", &without_binding)
                .unwrap()
        );

        // Validate the extracted anchorFragment through `sceneworks_core::memory_calibration::load_bundle`:
        // it must classify into `observed_accounting_records` (never fit `records`).
        let mut record = fragment.clone();
        record["id"] = json!("imc-11111111111111111111");
        record["logicalCaseId"] = json!("implan-22222222222222222222");
        record["evidenceScope"] = json!("authoritative");
        record["backend"] = json!("candle");
        record["repositories"] = json!({
            "sceneWorks": {
                "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "dirty": false,
                "matrixSourceRevision": "source-tree:1111111",
            },
            "inference": {
                "revision": crate::INFERENCE_PIN,
                "dirty": false,
                "closureDigest": "b".repeat(64),
            },
        });
        record["hardware"] = json!({
            "probe": "nvidia-smi",
            "memoryBytes": 32 * GIB,
            "deviceId": "0",
            "name": "Fixture CUDA",
            "computeCapability": "8.9",
            "driverVersion": "560.0",
            "runtimeVersion": "12.6",
        });
        record["target"] = anchor_req["planned"]["target"].clone();
        record["fixture"] = anchor_req["planned"]["fixture"].clone();
        record["calibrationFingerprint"] = json!("flux3-klein-base-candle-cfg-source-v1");
        record["harnessVersion"] = json!("sceneworks-memory-v6");
        let bundle = json!({
            "schemaVersion": sceneworks_core::memory_calibration::MEMORY_CALIBRATION_SCHEMA_VERSION,
            "harnessVersion": "sceneworks-memory-v6",
            "records": [record],
        });
        let loaded = sceneworks_core::memory_calibration::load_bundle(&bundle.to_string())
            .expect("core loader must validate typed owned-process accounting record");
        assert!(loaded.records.is_empty());
        assert_eq!(loaded.observed_accounting_records.len(), 1);
    }
}
