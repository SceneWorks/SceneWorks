//! Opt-in test access to the production training execution seam.
//!
//! This changes only trainer construction. Plan validation, source resolution,
//! dataset preparation, progress, cancellation and API completion use the same
//! execution path as an ordinary worker. It does not start a worker claim loop.

use crate::{api_client::ApiClient, Settings, WorkerResult};
use sceneworks_core::contracts::{JobSnapshot, JsonObject};
use sceneworks_core::training::TrainingPlan;

mod acceptance_progress;
pub use acceptance_progress::{
    acceptance_api_cancel_controller, acceptance_progress_snapshot, observe_acceptance_trainer,
    request_acceptance_api_cancel, AcceptanceProgressLedger, AcceptanceProgressObservation,
};

pub use gen_core;

/// SW-6059: the MiniMax-H3 RefMod conditioning and composition the worker builds for a queued
/// video job payload (its pinned RefMods read from `project_path`'s library or `data_dir`'s).
pub fn minimax_h3_ref_mod_engine_parts(
    data_dir: &std::path::Path,
    project_path: Option<&std::path::Path>,
    payload: &JsonObject,
) -> WorkerResult<(
    Vec<gen_core::Conditioning>,
    Option<gen_core::refmod::RefModComposition>,
)> {
    let request = sceneworks_core::video_request::VideoRequest::from_payload(payload);
    crate::video_jobs::minimax_h3_ref_mod_engine_parts(data_dir, project_path, &request)
}
/// SW-6062: the H3 video VAE root a claimed `ref_mod_create` / `ref_mod_batch_create` job opens
/// after this worker's pre-loader source guard has judged its route of the job's portable binding —
/// the guard `run_utility_job` runs before dispatch. Lets API tests prove that what admission froze
/// for a RefMod creation is what the worker accepts and loads, with no model and no claim loop.
pub fn ref_mod_guarded_vae_root(
    settings: &Settings,
    job: &JobSnapshot,
    binding: &sceneworks_core::model_artifacts::portable_binding::PortableJobBinding,
) -> WorkerResult<std::path::PathBuf> {
    crate::refmod_jobs::guarded_ref_mod_vae_root(settings, job, binding)
}
pub use crate::inference_runtime::test_support::{generation_request, Fixture};
pub use gen_core_moss_image;
pub use gen_core_telemetry::host_process_rss_bytes;
pub use gen_core_testkit::moss_training_probe::{EvaluationManifest, TrainingProbe};

/// Exact production adapter selection with its source tokens retained for the
/// full fixture load/generate scope. No parallel path, kind or scale mapper.
pub struct PreparedAdapterSelection {
    specs: Vec<gen_core::AdapterSpec>,
    pins: Vec<gen_core::PinnedWeightsFile>,
}

impl PreparedAdapterSelection {
    pub fn specs(&self) -> &[gen_core::AdapterSpec] {
        &self.specs
    }

    pub fn ensure_unchanged(&self) -> WorkerResult<()> {
        for pin in &self.pins {
            pin.ensure_unchanged().map_err(|error| {
                crate::provider_error(error, |error| {
                    crate::WorkerError::InvalidPayload(format!(
                        "Prepared adapter source changed: {error}"
                    ))
                })
            })?;
        }
        Ok(())
    }
}

pub fn prepare_selected_adapters(
    settings: &Settings,
    payload: &JsonObject,
) -> WorkerResult<PreparedAdapterSelection> {
    let request = sceneworks_core::image_request::ImageRequest::from_payload(payload);
    let (specs, pins) = crate::image_jobs::prepared_adapter_selection_for_test(&request, settings)?;
    Ok(PreparedAdapterSelection { specs, pins })
}

/// Register through the real startup-health/discovery/registry chain. No fake
/// capability advertisement and no CPU fallback can count as GPU acceptance.
/// Call only against the caller's isolated loopback API and settings.
pub async fn register_real_acceptance_worker(
    settings: &Settings,
) -> WorkerResult<sceneworks_core::contracts::WorkerSnapshot> {
    require_acceptance_loopback(settings)?;
    let health = crate::cuda_startup_health(settings).await;
    if !health.is_usable() {
        return Err(crate::WorkerError::InvalidPayload(
            "real GPU startup health refused acceptance registration".into(),
        ));
    }
    let gpu = crate::gpu::discover_gpu(settings, &health).await;
    if gpu.id == "cpu"
        || gpu.name == format!("GPU {}", gpu.id)
        || !gpu
            .capabilities
            .contains(&sceneworks_core::contracts::WorkerCapability::Gpu)
        || !crate::worker_capabilities(&gpu)
            .contains(&sceneworks_core::contracts::WorkerCapability::LoraTrainExecute)
    {
        return Err(crate::WorkerError::InvalidPayload(
            "discovered device does not expose real GPU training execution".into(),
        ));
    }
    crate::register_worker(&ApiClient::new(settings), settings, &gpu).await
}

/// Register the separate production CPU utility identity for local adapter imports. Register
/// immediately before each import: a preceding GPU training run may outlast the idle-worker lease.
/// This does not alter the GPU worker's identity or advertise utility capabilities on it.
pub async fn register_acceptance_cpu_utility_worker(
    settings: &Settings,
) -> WorkerResult<(Settings, sceneworks_core::contracts::WorkerSnapshot)> {
    require_acceptance_loopback(settings)?;
    let mut utility = settings.clone();
    utility.worker_id = crate::gpu::cpu_worker_id(&settings.worker_id);
    utility.gpu_id = "cpu".into();
    let gpu = crate::gpu::cpu_gpu();
    let registered = crate::register_worker(&ApiClient::new(&utility), &utility, &gpu).await?;
    Ok((utility, registered))
}

fn require_acceptance_loopback(settings: &Settings) -> WorkerResult<()> {
    let url = reqwest::Url::parse(&settings.api_url)
        .map_err(|error| crate::WorkerError::InvalidPayload(error.to_string()))?;
    if settings.access_token.is_some()
        || !settings.credentials.is_empty()
        || url.scheme() != "http"
        || !matches!(url.host_str(), Some("127.0.0.1" | "::1"))
    {
        return Err(crate::WorkerError::InvalidPayload(
            "acceptance registration requires credential-free owned loopback settings".into(),
        ));
    }
    Ok(())
}

/// The client the acceptance paths hand the dispatcher for downloads: the worker loop's own
/// streaming client (connect and read timeouts, no total timeout). The API client's control-plane
/// client caps a whole request, body included, at 30 s, which cuts any weight shard that takes
/// longer.
fn acceptance_download_client() -> reqwest::Client {
    crate::downloads::streaming_download_client()
}

/// Full production utility dispatcher, including source guard, import/image
/// routing, terminal reconciliation and metrics. Unit return is NOT success:
/// callers must read and validate the actual API terminal job snapshot.
pub fn run_acceptance_utility_job(
    settings: &Settings,
    job: JobSnapshot,
    execution_claim_capability: Option<String>,
) -> impl std::future::Future<Output = ()> + '_ {
    run_acceptance_utility_job_with_attempt(settings, job, execution_claim_capability, None)
}

/// Same as [`run_acceptance_utility_job`], forwarding the server-minted
/// `AttemptClaim` (`attemptId` + `attemptToken`) into the worker's `ACTIVE_ATTEMPT` scope.
pub async fn run_acceptance_utility_job_with_attempt(
    settings: &Settings,
    job: JobSnapshot,
    execution_claim_capability: Option<String>,
    attempt: Option<sceneworks_core::attempt_staging::AttemptClaim>,
) {
    // Keep the production dispatcher and task-local scopes out of the enclosing
    // acceptance future layouts. Directly await the same job; no task,
    // controller or teardown is detached, and the production worker's
    // dispatch/stack contract is unchanged.
    Box::pin(async move {
        let api = ApiClient::new(settings);
        let downloads = acceptance_download_client();
        let attempt_ctx = attempt.map(|claim| {
            crate::generation_lane::staging::AttemptContext::from_claim(
                Some(claim.attempt_id),
                Some(claim.attempt_token),
            )
        });
        crate::progress::with_active_attempt(
            attempt_ctx,
            crate::progress::with_execution_claim_capability(
                execution_claim_capability,
                crate::run_utility_job(
                    &api,
                    settings,
                    &downloads,
                    job,
                    None,
                    gen_core::CancelFlag::new(),
                ),
            ),
        )
        .await;
    })
    .await;
}

/// Claim one pre-submitted product job through the normal authenticated poll and verify its
/// exact portable route before entering the same supervised dispatcher as the worker loop.
pub async fn run_bound_acceptance_job(
    settings: &Settings,
    expected_job: &str,
    verify: impl FnOnce(
        Option<&sceneworks_core::model_artifacts::portable_binding::PortableRouteBinding>,
    ) -> Result<(), String>,
) -> WorkerResult<()> {
    require_acceptance_loopback(settings)?;
    let api = ApiClient::new(settings);
    let health = crate::cuda_startup_health(settings).await;
    let mut heartbeat =
        crate::IdleHeartbeat::new(std::time::Duration::from_secs(settings.heartbeat_seconds));
    let claimed = crate::poll_once(&api, settings, &mut heartbeat, &health)
        .await?
        .filter(|claimed| claimed.job.id == expected_job)
        .ok_or_else(|| {
            crate::WorkerError::InvalidPayload(
                "worker did not claim the submitted acceptance job".into(),
            )
        })?;
    verify(claimed.portable_model_binding.as_ref()).map_err(crate::WorkerError::InvalidPayload)?;
    let downloads = acceptance_download_client();
    Box::pin(crate::run_job_with_shutdown(
        &api, settings, &downloads, claimed,
    ))
    .await;
    Ok(())
}

/// Match the production worker's private terminal-claim scope in direct acceptance runs.
pub async fn with_acceptance_execution_claim<F: std::future::Future>(
    capability: Option<String>,
    future: F,
) -> F::Output {
    crate::progress::with_execution_claim_capability(capability, future).await
}

/// Match the production worker's private terminal-claim AND attempt-credential scopes in direct
/// acceptance runs (`SW-7059`).
pub async fn with_acceptance_execution_claim_and_attempt<F: std::future::Future>(
    capability: Option<String>,
    attempt: Option<sceneworks_core::attempt_staging::AttemptClaim>,
    future: F,
) -> F::Output {
    let attempt_ctx = attempt.map(|claim| {
        crate::generation_lane::staging::AttemptContext::from_claim(
            Some(claim.attempt_id),
            Some(claim.attempt_token),
        )
    });
    crate::progress::with_active_attempt(
        attempt_ctx,
        crate::progress::with_execution_claim_capability(capability, future),
    )
    .await
}

/// Measure the actual unpolled dispatcher and acceptance-wrapper future layouts.
/// The closures are never called: this constructs no API client, model or tensor.
pub fn acceptance_utility_future_sizes() -> (usize, usize) {
    fn size<A, F: std::future::Future>(_: impl FnOnce(A) -> F) -> usize {
        std::mem::size_of::<F>()
    }
    let dispatcher = size(
        |(api, settings, http, job): (
            &'static ApiClient,
            &'static Settings,
            &'static reqwest::Client,
            JobSnapshot,
        )| {
            crate::run_utility_job(api, settings, http, job, None, gen_core::CancelFlag::new())
        },
    );
    let wrapper = size(|(settings, job): (&'static Settings, JobSnapshot)| {
        run_acceptance_utility_job(settings, job, None)
    });
    (dispatcher, wrapper)
}

/// Header-only forecast through the same selected spec, component/adapter pins
/// and native structural demand routines used by the production image handler.
#[cfg(native_lane)]
pub fn moss_generation_preload(
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<serde_json::Value> {
    crate::image_jobs::moss_generation_preload_for_test(settings, job)
}

/// Same production forecast with synchronous owned cancellation/deadline checks.
#[cfg(native_lane)]
pub fn moss_generation_preload_with_check(
    settings: &Settings,
    job: &JobSnapshot,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> WorkerResult<serde_json::Value> {
    crate::image_jobs::moss_generation_preload_for_test_with_check(settings, job, check)
}

pub async fn run_training_execution_using(
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    load_trainer: impl FnOnce(&str, &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Trainer>>
        + Send
        + 'static,
) -> WorkerResult<()> {
    let api = ApiClient::new(settings);
    crate::training_jobs::run_training_execution_using(&api, settings, job, plan, load_trainer)
        .await
}

/// Observe the original request token for causal cancellation assertions. The
/// observer must not cancel, clear or replace it; cancellation still comes from
/// the ordinary API poll and the production event consumer.
pub async fn run_training_execution_observing_cancel(
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    load_trainer: impl FnOnce(&str, &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Trainer>>
        + Send
        + 'static,
    observe_cancel: impl FnOnce(&gen_core::CancelFlag) + Send + 'static,
) -> WorkerResult<()> {
    run_training_execution_observing_request(settings, job, plan, load_trainer, move |request| {
        observe_cancel(&request.cancel)
    })
    .await
}

/// Inspect the same prepared native request before loading. CPU fixture callers
/// can bind header-derived demand to the real API dataset/config without a second
/// request mapper. Production passes no observer and no request is altered here.
pub async fn run_training_execution_observing_request(
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    load_trainer: impl FnOnce(&str, &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Trainer>>
        + Send
        + 'static,
    observe_request: impl FnOnce(&gen_core::TrainingRequest) + Send + 'static,
) -> WorkerResult<()> {
    let api = ApiClient::new(settings);
    crate::training_jobs::run_training_execution_drive_observing_cancel(
        &api,
        settings,
        job,
        plan,
        crate::admission::training::TrainingExecutionAdmission::default(),
        load_trainer,
        std::sync::Arc::new(crate::iris_dist::CurrentExeLauncher),
        observe_request,
    )
    .await
}

/// Device/cap observation without trainer construction or a training memory plan.
/// Cross-load consumes ordinary generation only; its demand is checked separately
/// through the production-selected generation headers, including the actual adapter.
#[cfg(native_lane)]
pub fn moss_generation_acceptance_device(settings: &Settings) -> WorkerResult<serde_json::Value> {
    let (bytes, fraction) = match settings.requested_gpu_memory_limit()? {
        sceneworks_core::app_paths::GpuMemoryLimitRequest::Bytes(bytes) => {
            ((bytes != 0).then_some(bytes), None)
        }
        sceneworks_core::app_paths::GpuMemoryLimitRequest::Fraction(fraction) => {
            (None, Some(fraction))
        }
    };
    moss_acceptance_device(bytes, fraction)
        .map(|(metadata, _device)| metadata)
        .map_err(|error| {
            crate::provider_error(error, |error| {
                crate::WorkerError::InvalidPayload(error.to_string())
            })
        })
}

#[cfg(target_os = "macos")]
fn moss_acceptance_device(
    memory_limit_bytes: Option<u64>,
    memory_limit_fraction: Option<f32>,
) -> gen_core::Result<(serde_json::Value, ())> {
    let unsupported =
        |error: &dyn std::fmt::Display| gen_core::Error::Unsupported(error.to_string());
    if !cfg!(target_arch = "aarch64") {
        return Err(gen_core::Error::Unsupported(
            "MLX acceptance requires Apple Silicon".into(),
        ));
    }
    let device = crate::inference_runtime::mlx::Device::try_default()
        .map_err(|error| unsupported(&error))?;
    if !matches!(
        device.get_type().map_err(|error| unsupported(&error))?,
        crate::inference_runtime::mlx::DeviceType::Gpu
    ) {
        return Err(gen_core::Error::Unsupported(
            "MLX acceptance refuses a CPU default device".into(),
        ));
    }
    let stream = crate::inference_runtime::mlx::Stream::task_local_or_default()
        .get_index()
        .map_err(|error| unsupported(&error))?;
    let gpu_stream = crate::inference_runtime::mlx::Stream::gpu()
        .get_index()
        .map_err(|error| unsupported(&error))?;
    if stream != gpu_stream {
        return Err(gen_core::Error::Unsupported(
            "MLX acceptance requires its original default GPU stream".into(),
        ));
    }
    let total = gen_core_moss_image::moss_image_training::recovery::host::total_bytes()
        .map_err(|error| unsupported(&error))?;
    let ceiling = gen_core::train::effective_memory_budget_with_fraction(
        total,
        Some(total),
        memory_limit_bytes,
        memory_limit_fraction,
    )
    .map_err(|error| unsupported(&error))?;
    let frozen = gen_core::train::effective_memory_budget_with_fraction(
        total,
        Some(total),
        None,
        Some(0.60),
    )
    .map_err(|error| unsupported(&error))?;
    if ceiling > frozen {
        return Err(gen_core::Error::Unsupported(
            "acceptance request exceeds the frozen global MLX fraction".into(),
        ));
    }
    let metadata = serde_json::json!({
        "backend":"mlx", "deviceIdentity":format!("mlx-default-gpu/stream-{stream}"),
        "totalCapacityBytes":total, "resolvedCapBytes":ceiling,
        "resolvedCapProvenance":"product gpuMemoryLimitFraction -> actual unified total via recovery::host::total_bytes -> gen_core::train::effective_memory_budget_with_fraction",
        "weightsLoaded":false
    });
    Ok((metadata, ()))
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn moss_acceptance_device(
    memory_limit_bytes: Option<u64>,
    memory_limit_fraction: Option<f32>,
) -> gen_core::Result<(
    serde_json::Value,
    crate::inference_runtime::cuda::media::candle_core::Device,
)> {
    let unsupported =
        |error: &dyn std::fmt::Display| gen_core::Error::Unsupported(error.to_string());
    let device = crate::inference_runtime::cuda::media::default_device()
        .map_err(|error| unsupported(&error))?;
    if !device.is_cuda() {
        return Err(gen_core::Error::Unsupported(
            "Candle acceptance refuses a CPU/non-CUDA allocator device".into(),
        ));
    }
    let (total, identity) = {
        let cuda = device
            .as_cuda_device()
            .map_err(|error| unsupported(&error))?;
        let stream = cuda.cuda_stream();
        let context = stream.context();
        let (_, total) = context
            .mem_get_info()
            .map_err(|error| unsupported(&error))?;
        let uuid = context.uuid().map_err(|error| unsupported(&error))?;
        let mut identity = String::from("GPU-");
        use std::fmt::Write as _;
        for (index, byte) in uuid.bytes.map(|byte| byte as u8).iter().enumerate() {
            if matches!(index, 4 | 6 | 8 | 10) {
                identity.push('-');
            }
            write!(identity, "{byte:02x}").map_err(|error| unsupported(&error))?;
        }
        (
            u64::try_from(total).map_err(|error| unsupported(&error))?,
            identity,
        )
    };
    let ceiling = gen_core::train::effective_memory_budget_with_fraction(
        total,
        Some(total),
        memory_limit_bytes,
        memory_limit_fraction,
    )
    .map_err(|error| unsupported(&error))?;
    let frozen = gen_core::train::effective_memory_budget_with_fraction(
        total,
        Some(total),
        None,
        Some(0.85),
    )
    .map_err(|error| unsupported(&error))?;
    if ceiling > frozen {
        return Err(gen_core::Error::Unsupported(
            "acceptance request exceeds the frozen global CUDA fraction".into(),
        ));
    }
    let metadata = serde_json::json!({
        "backend":"cuda", "deviceIdentity":identity,
        "totalCapacityBytes":total, "resolvedCapBytes":ceiling,
        "resolvedCapProvenance":"actual allocator-selected CUDA context mem_get_info TOTAL -> product gen_core::train::effective_memory_budget_with_fraction; never host/free/max-across-devices",
        "weightsLoaded":false
    });
    Ok((metadata, device))
}

/// Official-source, header-only acceptance construction. Call this inside the
/// existing blocking loader closure: the returned Trainer is intentionally not Send.
/// This never selects a Fixture, overrides a discovered budget, loads model
/// tensors, or changes a device/stream. The native plan performs normal admission.
pub fn real_moss_trainer_with_probe(
    engine_id: &str,
    spec: &gen_core::LoadSpec,
    request: &gen_core::TrainingRequest,
    probe: TrainingProbe,
) -> gen_core::Result<(Box<dyn gen_core::Trainer>, serde_json::Value)> {
    let variant = match engine_id {
        "moss_image_base" => gen_core::moss_image::MossImageVariant::Base,
        "moss_image_sft" => gen_core::moss_image::MossImageVariant::Sft,
        _ => {
            return Err(gen_core::Error::Unsupported(
                "acceptance requires an exact MOSS Base/SFT provider".into(),
            ))
        }
    };
    let unsupported =
        |error: &dyn std::fmt::Display| gen_core::Error::Unsupported(error.to_string());
    #[cfg(target_os = "macos")]
    {
        let (mut metadata, _device) = moss_acceptance_device(
            request.config.memory_limit_bytes,
            request.config.memory_limit_fraction,
        )?;
        let mut trainer =
            crate::inference_runtime::mlx::test_support::MossImageTrainer::load(variant, spec)
                .map_err(|error| unsupported(&error))?;
        trainer.set_test_probe(Some(probe));
        let plan = trainer
            .test_memory_plan(request)
            .map_err(|error| unsupported(&error))?;
        metadata["nativePlan"] = serde_json::to_value(plan).map_err(|error| unsupported(&error))?;
        metadata["headerDemandProvenance"] = serde_json::json!(
            "mlx MossImageTrainer::test_memory_plan (probe attached before planning)"
        );
        metadata["observationSchema"] = moss_acceptance_observation_schema();
        Ok((Box::new(trainer), metadata))
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        let (mut metadata, device) = moss_acceptance_device(
            request.config.memory_limit_bytes,
            request.config.memory_limit_fraction,
        )?;
        let mut trainer =
            crate::inference_runtime::cuda::test_support::MossImageTrainer::load_on_device(
                variant, spec, device,
            )
            .map_err(|error| unsupported(&error))?;
        trainer.set_test_probe(Some(probe));
        let plan = trainer
            .test_memory_plan(request)
            .map_err(|error| unsupported(&error))?;
        metadata["nativePlan"] = serde_json::to_value(plan).map_err(|error| unsupported(&error))?;
        metadata["headerDemandProvenance"] = serde_json::json!(
            "cuda MossImageTrainer::test_memory_plan (probe attached before planning)"
        );
        metadata["observationSchema"] = moss_acceptance_observation_schema();
        Ok((Box::new(trainer), metadata))
    }
    #[cfg(not(native_lane))]
    {
        let _ = (variant, spec, request, probe, unsupported);
        Err(gen_core::Error::Unsupported(
            "real MOSS acceptance requires the linked MLX or Candle/CUDA backend".into(),
        ))
    }
}

/// Type-schema inspection only, never a fabricated run or a measurement. A
/// consumer must fail closed when required native diagnostic fields are absent.
pub fn moss_acceptance_observation_schema() -> serde_json::Value {
    // TYPE-SCHEMA ONLY: Some(empty pair) survives a round trip only when the
    // linked receipt understands this optional diagnostic. Default serializes
    // None by omission; checking Default alone misidentifies a capable engine.
    // This value is never persisted or used as native execution evidence.
    let mut fields =
        serde_json::to_value(gen_core_testkit::moss_training_probe::RunReceipt::default())
            .expect("native diagnostic receipt schema serializes");
    fields["prepared_evaluation"] = serde_json::json!({"before":null,"after":null});
    let schema: gen_core_testkit::moss_training_probe::RunReceipt =
        serde_json::from_value(fields).expect("native diagnostic receipt type-schema round trip");
    let fields = serde_json::to_value(schema).expect("native diagnostic type-schema serializes");
    serde_json::json!({
        "gradientObservations":fields.get("gradient_tensors").is_some(),
        "fixedEvaluationPair":fields.get("evaluation_before").is_some() && fields.get("evaluation_after").is_some(),
        "numericFactorDelta":fields.get("final_parameter_delta").is_some(),
        "preparedTensorSnapshots":fields.get("prepared_evaluation").is_some_and(|pair| pair.is_object()),
        "schemaOnlyNotRunEvidence":true
    })
}

#[cfg(all(not(target_os = "macos"), feature = "model-inference-proof"))]
mod moss_bounded;
#[cfg(all(not(target_os = "macos"), feature = "model-inference-proof"))]
pub use moss_bounded::*;
