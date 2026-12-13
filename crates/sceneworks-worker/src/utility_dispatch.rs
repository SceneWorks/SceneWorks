//! Utility dispatch and terminal failure reconciliation.
use super::*;
use sceneworks_core::model_artifacts::local_preference::PortableOverlayWaitCancellation;

/// Dropping the async owner (including heartbeat failure or job cancellation) wakes its
/// blocking source guard so it cannot retain a FIFO ticket after the job has gone away.
struct CancelOverlayWaitOnDrop(PortableOverlayWaitCancellation);

impl Drop for CancelOverlayWaitOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(crate) fn missing_portable_revision_files(
    binding: &PortableRouteBinding,
    settings: &Settings,
) -> std::collections::BTreeMap<(String, String), Vec<String>> {
    let mut missing = std::collections::BTreeMap::new();
    let library = sceneworks_core::hf_home::model_source_library(&settings.data_dir);
    for member in binding.models.iter().flat_map(|model| &model.members) {
        let sceneworks_core::model_artifacts::portable_binding::PortableSourceIdentity::Revision {
            identity,
        } = &member.source
        else {
            continue;
        };
        let snapshot = library
            .discover_snapshot(&identity.repository, Some(&identity.revision))
            .ok()
            .map(|(_, path)| path);
        for file in &member.files {
            if !snapshot
                .as_ref()
                .is_some_and(|root| root.join(&file.relative_path).is_file())
            {
                missing
                    .entry((identity.repository.clone(), identity.revision.clone()))
                    .or_insert_with(Vec::new)
                    .push(file.relative_path.to_string_lossy().into_owned());
            }
        }
    }
    for files in missing.values_mut() {
        files.sort();
        files.dedup();
    }
    missing
}

#[derive(Debug)]
pub(crate) enum SourceGuardBeforeFetch {
    Ready(Box<external_library_runtime::RuntimeSourceGuard>),
    Missing(std::collections::BTreeMap<(String, String), Vec<String>>),
}

/// The source guard owns local-tier selection and the installed-external refusal. Let it select
/// and lease a complete local bundle before considering any network fetch. Only a genuinely absent
/// frozen revision member may reach the downloader; every other guard refusal stays terminal.
#[cfg(test)]
pub(crate) fn begin_source_guard_before_fetch(
    job_type: &JobType,
    payload: &JsonObject,
    settings: &Settings,
    binding: Option<&PortableRouteBinding>,
) -> WorkerResult<SourceGuardBeforeFetch> {
    begin_source_guard_before_fetch_cancelable(job_type, payload, settings, binding, None)
}

#[cfg(test)]
#[test]
fn lost_guard_heartbeat_cancels_blocking_overlay_wait() {
    use sceneworks_core::model_artifacts::local_preference::{
        prefer_portable_snapshots, wait_for_portable_snapshots, LocalArtifactOverlayEntry,
    };

    let temp = tempfile::tempdir().unwrap();
    let entry = |root: &str| LocalArtifactOverlayEntry {
        repository: "overlay-heartbeat-test/model".to_owned(),
        revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
        snapshot_root: temp.path().join(root),
        files: Vec::new(),
    };
    let first_entry = entry("first");
    let second_entry = entry("second");
    let first = prefer_portable_snapshots(vec![first_entry]).unwrap();
    let cancellation = PortableOverlayWaitCancellation::default();
    let owner = CancelOverlayWaitOnDrop(cancellation.clone());
    let (result_tx, result_rx) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || {
        result_tx
            .send(wait_for_portable_snapshots(
                vec![second_entry],
                &cancellation,
            ))
            .unwrap();
    });
    // Dropping the async heartbeat owner must release its blocking waiter before A exits.
    drop(owner);
    assert!(result_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .is_err());
    waiter.join().unwrap();
    drop(first);
}

pub(crate) fn begin_source_guard_before_fetch_cancelable(
    job_type: &JobType,
    payload: &JsonObject,
    settings: &Settings,
    binding: Option<&PortableRouteBinding>,
    cancellation: Option<&PortableOverlayWaitCancellation>,
) -> WorkerResult<SourceGuardBeforeFetch> {
    match external_library_runtime::RuntimeSourceGuard::begin_with_binding_cancelable(
        job_type,
        payload,
        settings,
        binding,
        cancellation,
    ) {
        Ok(guard) => Ok(SourceGuardBeforeFetch::Ready(Box::new(guard))),
        Err(error) => {
            let cold_revision = matches!(&error, WorkerError::InvalidPayload(detail)
                if detail == "portable model binding: frozen source snapshot is unavailable"
                    || detail == "portable model binding: a frozen member is missing from every authorized source tier"
                    || detail.starts_with("portable model binding: artifact file is unavailable:")
                    || (detail.starts_with("portable model binding: source snapshot ")
                        && detail.ends_with(" is not installed")));
            let Some(binding) = binding.filter(|_| cold_revision) else {
                return Err(error);
            };
            let missing = missing_portable_revision_files(binding, settings);
            if missing.is_empty() {
                Err(error)
            } else {
                Ok(SourceGuardBeforeFetch::Missing(missing))
            }
        }
    }
}

/// The job and settings a handler receives once the source guard has admitted `job`: the guard's
/// private dispatch payload, and the typed paths of its verified, immutable attempt snapshot (plan
/// layers and pinned revision primaries). The guard must outlive the dispatch, since it holds the
/// snapshot's lease. `run_utility_job` and the RefMod test seam share this one construction.
pub(crate) fn guarded_dispatch(
    job: &JobSnapshot,
    settings: &Settings,
    source_guard: &external_library_runtime::RuntimeSourceGuard,
) -> (JobSnapshot, Settings) {
    let mut dispatch_job = job.clone();
    dispatch_job.payload = source_guard.dispatch_payload().clone();
    let mut dispatch_settings = settings.clone();
    dispatch_settings.verified_plan_layers = source_guard.plan_layers();
    dispatch_settings.verified_revision_sources = source_guard.verified_revision_sources();
    (dispatch_job, dispatch_settings)
}

/// Dispatch one claimed job to its handler and reconcile the terminal state.
///
/// `shutdown` (sc-8845, F-043) is the process-shutdown [`CancelFlag`] tripped by
/// `run_job_with_shutdown` when SIGTERM/Ctrl-C arrives mid-job. The caller's
/// bounded-wait-then-terminal-`Canceled` write is what GUARANTEES no job dangles `running` even for a
/// handler that cannot observe the flag. The always-compiled placeholder path threads it directly so
/// the shutdown-during-job behavior is exercised on every target (the GPU handlers are macOS/candle-
/// gated). sc-9618 (F-043 follow-up): the dispatch below is scoped in [`with_shutdown_flag`], binding
/// the flag as a task-local so the per-engine GPU consumer loops (image `consume_gen_events`, video
/// `generate_video`, training `consume_training_events`, the shared `run_batched_analysis_job`, and the
/// image-detail loop) consult it via `shutdown_requested()` at their existing per-step cancel
/// checkpoints — tripping the engine cancel mid-step on quit instead of winding down at the grace
/// window. MLX and candle twins stay in sync because both funnel through those SAME shared consumers.
pub(super) async fn run_utility_job(
    api: &ApiClient,
    settings: &Settings,
    http_client: &reqwest::Client,
    job: JobSnapshot,
    portable_model_binding: Option<PortableRouteBinding>,
    shutdown: gen_core::CancelFlag,
) {
    let job_id = job.id.clone();
    load_progress::with_job_model_keys(
        api,
        &job_id,
        sceneworks_core::jobs_store::llm_model_affinity_keys(&job.job_type, &job.payload),
        sceneworks_core::jobs_store::generator_affinity_key(&job.job_type, &job.payload),
        Box::pin(run_utility_job_inner(
            api,
            settings,
            http_client,
            job,
            portable_model_binding,
            shutdown,
        )),
    )
    .await;
}

/// Bind saved weights only after the shared guard has selected this worker's actual source.
pub(crate) fn saved_quantizations(
    guard: &external_library_runtime::RuntimeSourceGuard,
    settings: &Settings,
) -> std::sync::Arc<sceneworks_core::quantization_cache::SavedQuantizations> {
    let payload = guard.dispatch_payload();
    let entry = payload
        .get("modelManifestEntry")
        .or_else(|| payload.get("manifestEntry"))
        .and_then(serde_json::Value::as_object);
    let owner = entry
        .and_then(|entry| entry.get("id"))
        .or_else(|| payload.get("modelId"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("runtime-weights")
        .to_owned();
    let source = entry
        .and_then(sceneworks_core::jobs_store::imported_entry_loadable_path)
        .map(std::path::PathBuf::from)
        .filter(|path| path.is_absolute())
        .unwrap_or_else(|| settings.data_dir.clone());
    let checkpoint = entry
        .and_then(sceneworks_core::quantization_cache::source_identity)
        .map(str::to_owned)
        .unwrap_or_else(|| owner.clone());
    // One default for the entire dispatch: catalog, imported, packed and dense sources share
    // the same lazy store. Jobs that never quantize a weight do not create cache artifacts.
    std::sync::Arc::new(
        sceneworks_core::quantization_cache::SavedQuantizations::new(
            &settings.data_dir,
            source,
            owner,
            checkpoint,
        )
        .with_source_digest(guard.quantized_sources_digest().map(str::to_owned)),
    )
}

async fn run_utility_job_inner(
    api: &ApiClient,
    settings: &Settings,
    http_client: &reqwest::Client,
    mut job: JobSnapshot,
    portable_model_binding: Option<PortableRouteBinding>,
    shutdown: gen_core::CancelFlag,
) {
    // Bind the process-shutdown flag as a task-local for the whole dispatch (sc-9618, F-043 follow-up)
    // so the per-engine GPU consumer loops awaited below honor it at their per-step cancel checkpoints
    // (via `shutdown_requested()`), stopping a gen/prompt mid-step on quit instead of waiting out the
    // grace window — without threading the flag through every stream-handler signature. The placeholder
    // path keeps its explicit `&shutdown` (it's the always-compiled reference implementation).
    // Per-run metrics probe (epic 10402, sc-10404): reset the MLX peak-memory
    // window and start the background GPU-load/memory sampler before the job
    // runs, so peak memory + peak load cover the whole job. Consumed after the
    // handler returns to POST the hardware/timing block; settings + phase
    // timings are posted separately by the handlers and coalesce-merge server-side.
    let metrics_probe = job_metrics::JobMetricsProbe::start(&settings.gpu_id);
    // SW-7426 (E12): on the macOS MLX worker, monitor system memory pressure and process
    // `ri_phys_footprint` ~4x/sec while the job runs. Critical pressure cancels the job
    // cooperatively at its next engine eval point, drops cached models, and fails the job with
    // the typed `OutOfMemoryFailure` while keeping the worker alive.
    let memory_guard_session =
        crate::memory_guard::MlxMemoryGuardSession::start_for_job(settings, &job);
    let memory_guard_handle = memory_guard_session
        .as_ref()
        .map(|session| session.handle());
    let mut result = crate::memory_guard::with_active_memory_guard(
        memory_guard_handle,
        with_shutdown_flag(
            shutdown.clone(),
            Box::pin(async {
            job.payload = sceneworks_core::options::upgrade::upgrade_object(
                &job.payload,
                sceneworks_core::options::upgrade::request_carrier(
                    if matches!(&job.job_type, JobType::ImageInterleave) {
                        "interleave"
                    } else {
                        ""
                    },
                ),
            )
            .map_err(|error| {
                (
                    "Request schema upgrade refused.",
                    WorkerError::InvalidPayload(
                        serde_json::to_string(&error).unwrap_or_else(|_| error.to_string()),
                    ),
                )
            })?;
            validate_static_job_options(&job.job_type, &job.payload)
                .map_err(|error| ("Invalid generation options.", error))?;
            if let Some(expected) = EXACT_REPLAY_EXPECTED.try_with(Clone::clone).ok().flatten() {
                use sceneworks_core::execution_receipt::{
                    require_deterministic_scope, require_image_seed_binding, ReplayUnavailable,
                    SAME_DEVICE_PINNED_RUNTIME_SCOPE,
                };
                let unavailable = |reason, field| {
                    (
                        "Exact replay unavailable.",
                        WorkerError::ReplayUnavailable(ReplayUnavailable::new(reason, field)),
                    )
                };
                if expected.worker_id != settings.worker_id
                    || expected.accepted_device != settings.gpu_id
                    || expected.accepted_backend != crate::portable_runtime_backend(settings)
                    || expected.inference_revision
                        != sceneworks_core::inference_provenance::INFERENCE_REVISION
                    || expected.accepted_source_route
                        != portable_model_binding
                            .as_ref()
                            .map(serde_json::to_value)
                            .transpose()
                            .map_err(|_| unavailable("source_route_changed", "source"))?
                {
                    return Err(unavailable("replay_binding_changed", "source"));
                }
                require_deterministic_scope(&expected, SAME_DEVICE_PINNED_RUNTIME_SCOPE).map_err(
                    |reason| {
                        (
                            "Exact replay unavailable.",
                            WorkerError::ReplayUnavailable(reason),
                        )
                    },
                )?;
                require_image_seed_binding(&expected, &job.payload).map_err(|reason| {
                    (
                        "Exact replay unavailable.",
                        WorkerError::ReplayUnavailable(reason),
                    )
                })?;
            }
            // Validate the claimed route before any source work. The guard below selects a local
            // bundle first, then a genuinely cold revision may be fetched and re-guarded.
            if job.job_type == JobType::ImageAiAnalysis
                && (settings.api_local_proof.is_none()
                    || !portable_model_binding
                        .as_ref()
                        .is_some_and(sceneworks_core::image_ai_analysis::is_detector_route))
            {
                return Err((
                    "Model source unavailable.",
                    WorkerError::InvalidPayload(
                        sceneworks_core::image_ai_analysis::INSTALL_MESSAGE.to_owned(),
                    ),
                ));
            }
            if let Some(binding) = portable_model_binding.as_ref() {
                binding.validate().map_err(|_| {
                    (
                        "Model source unavailable.",
                        WorkerError::InvalidPayload("portable model binding is invalid".to_owned()),
                    )
                })?;
                if binding.backend != crate::portable_runtime_backend(settings)
                    || binding.platform != std::env::consts::OS
                {
                    return Err((
                        "Model source unavailable.",
                        WorkerError::InvalidPayload(
                            "portable model route does not match this worker".to_owned(),
                        ),
                    ));
                }
            }
            // SW-7417 / SW-7421 / SW-7422 (MMA-1 / MMA-5 / MMA-6 / E3): check the catalog-only
            // minimum against the live budget BEFORE the source guard, downloader, or evictor
            // touches any model file. Refuses only where today's catalog-only refusal rule refuses
            // (Iris training, tiered describers, Loop, SenseNova); emits a job memory warning
            // otherwise and continues to today's decision point unchanged.
            let pre_guard = evaluate_worker_pre_guard_minimum(settings, &job).await?;
            if let Some(warning) = pre_guard.warning {
                job.memory_warning = Some(warning.clone());
                progress::report_memory_warning(api, settings, &job.id, &warning).await;
            }
            let training_admission = pre_guard.training_admission;
            // sc-19708: the ONE pre-loader guard. Typed model-source admission happens here for every
            // job type, before any handler runs; handlers never carry availability or cache policy.
            //
            // sc-19707: run it on the BLOCKING pool. The guard walks the resolved-cache journal, stats
            // whole closures, and — when it leases a local bundle — takes the entry's shared artifact
            // lock through the blocking `FileExt::lock_shared`. An evictor holding that lock
            // exclusively would otherwise stall this runtime worker thread, not just this job.
            let guard_job_type = job.job_type.clone();
            let guard_payload = job.payload.clone();
            let guard_settings = settings.clone();
            let guard_binding = portable_model_binding.clone();
            let guard_cancellation = PortableOverlayWaitCancellation::default();
            let _cancel_wait_on_drop = CancelOverlayWaitOnDrop(guard_cancellation.clone());
            let guard_task = crate::load_progress::spawn_blocking(move || {
                begin_source_guard_before_fetch_cancelable(
                    &guard_job_type,
                    &guard_payload,
                    &guard_settings,
                    guard_binding.as_ref(),
                    Some(&guard_cancellation),
                )
            });
            // The guard's admission pass can re-verify a multi-GB resolved bundle, which outlasts the
            // API's stale-worker timeout — the sc-13856 hazard at a new call site. Awaiting the handle
            // bare let the sweep mark a still-healthy worker offline mid-verification (the Krea bf16
            // 90s lost-heartbeat incident), so the wait must pump heartbeats on the progress interval.
            let first_guard = progress::heartbeat_while_blocking(
                api,
                settings,
                &job.id,
                "model source guard",
                guard_task,
            )
            .await
            .map_err(|error| ("Model source unavailable.", error))?;
            let source_guard = match first_guard {
                SourceGuardBeforeFetch::Ready(guard) => *guard,
                SourceGuardBeforeFetch::Missing(_) if job.job_type == JobType::ImageAiAnalysis => {
                    return Err((
                        "Model source unavailable.",
                        WorkerError::InvalidPayload(
                            sceneworks_core::image_ai_analysis::INSTALL_MESSAGE.to_owned(),
                        ),
                    ));
                }
                SourceGuardBeforeFetch::Missing(missing) => {
                    for ((repo, revision), files) in missing {
                        crate::model_jobs::ensure_hf_files_cached(
                            api, settings, &job, &repo, &revision, &files,
                        )
                        .await
                        .map_err(|error| ("Model source unavailable.", error))?;
                    }
                    let guard_job_type = job.job_type.clone();
                    let guard_payload = job.payload.clone();
                    let guard_settings = settings.clone();
                    let guard_binding = portable_model_binding.clone();
                    let guard_cancellation = PortableOverlayWaitCancellation::default();
                    let _cancel_wait_on_drop = CancelOverlayWaitOnDrop(guard_cancellation.clone());
                    let guard_task = crate::load_progress::spawn_blocking(move || {
                        external_library_runtime::RuntimeSourceGuard::begin_with_binding_cancelable(
                            &guard_job_type,
                            &guard_payload,
                            &guard_settings,
                            guard_binding.as_ref(),
                            Some(&guard_cancellation),
                        )
                    });
                    progress::heartbeat_while_blocking(
                        api,
                        settings,
                        &job.id,
                        "model source guard",
                        guard_task,
                    )
                    .await
                    .map_err(|error| ("Model source unavailable.", error))?
                }
            };
            // The guard below outlives this dispatch, retaining its exclusive lease through load.
            let (dispatch_job, dispatch_settings) = guarded_dispatch(&job, settings, &source_guard);
            let quantization_cache = saved_quantizations(&source_guard, &dispatch_settings);
            // SW-7276: the shared candle FlashAttention-2 toggle is process-wide. Open one scope per
            // candle generation job: it resets the toggle to its default (on) and the path counters,
            // logs the `attention_path` event at the end and restores the default, so a stale "off"
            // never leaks into the next job. The image and video lanes set the job's own
            // `advanced.flashAttn` from their typed request (`attention_path::apply_*_request`).
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            let attention_scope = crate::attention_path::AttentionJobScope::begin(&dispatch_job);
            let dispatch_result = load_progress::with_quantization_cache(
                Some(quantization_cache),
                Box::pin(dispatch_utility_job(
                    api,
                    &dispatch_settings,
                    http_client,
                    &dispatch_job,
                    &shutdown,
                    source_guard.portable_aux(),
                    training_admission,
                )),
            )
            .await;
            // SW-6132: the job's attention path receipt (INT8 / Sol-Attn calls, refusals, adaptations)
            // joins its generation metrics row; the scope's drop resets both switches.
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            if let Some(scope) = attention_scope {
                let attention_metrics = scope.finish();
                crate::job_metrics::post_generation_metrics(
                    api,
                    &dispatch_job.id,
                    &attention_metrics,
                )
                .await;
            }
            // Success releases the operation-owned source sessions; failure re-probes the exact bound
            // sources so a mid-load disconnect surfaces as the typed unavailable condition instead of
            // a raw loader error (sc-19708). An error with the source still present stays verbatim.
            match dispatch_result {
                Ok(()) => source_guard
                    .finish_success()
                    .map_err(|error| ("Model source session cleanup failed.", error)),
                Err((message, error)) => {
                    Err((message, source_guard.classify_failure(settings, error)))
                }
            }
            }),
        ),
    )
    .await;
    if let Some(session) = memory_guard_session {
        let (oom_failure, oom_cancel_intercepted) = session.finish();
        if let Some(oom) = oom_failure {
            crate::memory_guard::drop_cached_models_after_oom().await;
            result = reconcile_oom_guard_result(result, oom, oom_cancel_intercepted);
        }
    }
    // Model uploads are retry inputs: the model importer releases them only after durable
    // successful publication. LoRA imports retain their existing cleanup policy.
    if job.job_type == JobType::LoraImport {
        let _ = cleanup_uploaded_import_source(settings, &job.payload).await;
    }
    if let Err((message, error)) = result {
        handle_job_failure(api, settings, &job, &shutdown, message, error).await;
    }
    // Capture + POST the run's hardware metrics for every job type — including
    // failed/canceled runs, which still carry a meaningful peak + wall-clock
    // (epic 10402, sc-10404). Best-effort: never fails the job.
    let metrics = metrics_probe.finish().await;
    job_metrics::post_generation_metrics(api, &job.id, &metrics).await;
    // Do not advertise Idle after a poison latch. The next loop turn reports Unhealthy and exits
    // before polling, so no scheduler observation can mistake this process for claimable between
    // the active job's truthful failure and the supervisor's replacement.
    if settings.gpu_id != "mlx" || mlx_worker_recovery::global().can_claim() {
        let _ = heartbeat(api, settings, WorkerStatus::Idle, None).await;
    }
}

/// Reconcile a dispatched job's `result` against a triggered MLX [`OutOfMemoryFailure`].
///
/// Fatal process-poisoning faults (`WorkerError::ProcessPoisoned`) and 409 attempt-conflict errors
/// (`is_attempt_conflict`) must never be overwritten by `OutOfMemory`, so fatal-fault recycle
/// latching and attempt-ownership conflict semantics stay intact.
fn reconcile_oom_guard_result(
    result: Result<(), (&'static str, WorkerError)>,
    oom: crate::memory_guard::OutOfMemoryFailure,
    oom_cancel_intercepted: bool,
) -> Result<(), (&'static str, WorkerError)> {
    let preserve_existing_error = matches!(&result, Err((_, WorkerError::ProcessPoisoned(_))))
        || matches!(
            &result,
            Err((_, error)) if crate::generation_lane::staging::is_attempt_conflict(error)
        );
    if preserve_existing_error {
        return result;
    }
    if result.is_err() || oom_cancel_intercepted {
        Err((oom.summary_message(), WorkerError::OutOfMemory(oom)))
    } else {
        result
    }
}

struct PreGuardOutcome {
    warning: Option<crate::admission::MemoryWarning>,
    training_admission: crate::admission::training::TrainingExecutionAdmission,
}

/// Resolve the effective visible-device count for a Candle BF16 tiered-describer pre-guard check
/// (`SW-7363` / Codex PR #3665 P1 `#4891474655`).
///
/// Matches `batch_describe_jobs::resolve_bf16_tp2_plan`: when a 2-GPU CUDA pair is visible and
/// both cards' total capacity covers `describer.candle_bf16_tp2_per_gpu_gb()`, promotes
/// `visible_devices` to at least `2` so both automatic TP=2 (`gpu_id = "0"` on a dual-GPU host)
/// and explicit TP=2 (`gpu_id = "0,1"`) defer to `resolve_candle_bf16_tp2_admission` instead of
/// refusing pre-guard on the single-GPU BF16 floor. When no qualifying 2-GPU pair is present
/// (single GPU, dual 24 GiB, or asymmetric 32+16 GiB), returns `1` so the pre-guard refuses before
/// touching model files.
pub(crate) fn resolve_pre_guard_visible_devices_for_describer_tp2(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
    base_visible_devices: u64,
    pair_total_gb: Option<[f64; 2]>,
) -> u64 {
    let Some(per_gpu_needed_gb) =
        crate::admission::utility::candle_bf16_tp2_per_gpu_floor_gb(job_type, payload, backend)
    else {
        return base_visible_devices;
    };
    match pair_total_gb {
        Some([t0, t1]) if t0.min(t1) >= per_gpu_needed_gb => base_visible_devices.max(2),
        _ => 1,
    }
}

/// Pre-source-guard minimum-memory check (`SW-7417`, `E3`, `E5`).
///
/// Computes the catalog-only minimum FIRST (so unrouted utility/download/CLIP jobs never run a
/// GPU/unified-memory probe), then evaluates it against a non-evicting live budget probe before
/// `begin_source_guard_before_fetch_cancelable`, any download, or any eviction.
async fn evaluate_worker_pre_guard_minimum(
    settings: &Settings,
    job: &JobSnapshot,
) -> Result<PreGuardOutcome, (&'static str, WorkerError)> {
    let runtime_backend = crate::portable_runtime_backend(settings);
    let backend = if runtime_backend == "cpu"
        && matches!(
            crate::admission::MinimumJobKind::for_job_type(&job.job_type),
            Some(crate::admission::MinimumJobKind::LlmVlm)
        ) {
        if cfg!(target_os = "macos") {
            "mlx"
        } else if cfg!(feature = "backend-candle") {
            "candle"
        } else {
            runtime_backend
        }
    } else {
        runtime_backend
    };
    let mut visible_devices = crate::iris_dist::visible_training_devices(settings);
    let gpu_id = settings.gpu_id.as_str();
    if crate::admission::utility::candle_bf16_tp2_per_gpu_floor_gb(
        &job.job_type,
        &job.payload,
        backend,
    )
    .is_some()
    {
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let pair_total_gb =
            Box::pin(crate::admission::budget::probe_candle_tp2_pair_budgets_fresh(gpu_id))
                .await
                .map(|[a, b]| [a.total_gb, b.total_gb]);
        #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
        let pair_total_gb: Option<[f64; 2]> = None;
        visible_devices = resolve_pre_guard_visible_devices_for_describer_tp2(
            &job.job_type,
            &job.payload,
            backend,
            visible_devices,
            pair_total_gb,
        );
    }
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    let decision = Box::pin(evaluate_worker_pre_guard_minimum_with_domain_probe(
        &job.job_type,
        &job.payload,
        backend,
        visible_devices,
        store,
        |domain| async move {
            match domain {
                crate::admission::BudgetDomain::HostRam => {
                    crate::admission::budget::probe_host_ram_pre_guard_snapshot().await
                }
                crate::admission::BudgetDomain::UnifiedMemory => {
                    crate::admission::budget::probe_mlx_pre_guard_live_snapshot().await
                }
                crate::admission::BudgetDomain::DeviceVram => {
                    crate::admission::budget::probe_candle_pre_guard_snapshot(gpu_id).await
                }
            }
        },
    ))
    .await;
    let resident_peak_bytes =
        if matches!(job.job_type, JobType::LoraTrain | JobType::ControlTraining) {
            let lookup_ctx = crate::admission::MinimumLookupContext::new(
                &job.job_type,
                &job.payload,
                backend,
                store,
            )
            .with_visible_devices(visible_devices);
            crate::admission::compute_training_resident_peak_bytes(&lookup_ctx)
        } else {
            None
        };
    let training_admission =
        crate::admission::training::training_execution_admission_from_pre_guard(
            &decision,
            resident_peak_bytes,
        );
    match decision {
        crate::admission::PreGuardDecision::Abstain { .. } => Ok(PreGuardOutcome {
            warning: None,
            training_admission,
        }),
        crate::admission::PreGuardDecision::Fits {
            minimum,
            live_budget_bytes,
        } => {
            crate::memory_guard::record_active_job_memory_context(
                Some(minimum.minimum_bytes),
                Some(live_budget_bytes),
            );
            Ok(PreGuardOutcome {
                warning: None,
                training_admission,
            })
        }
        crate::admission::PreGuardDecision::Warn { minimum, warning } => {
            crate::memory_guard::record_active_job_memory_context(
                Some(minimum.minimum_bytes),
                Some(warning.budget_bytes),
            );
            Ok(PreGuardOutcome {
                warning: Some(warning),
                training_admission,
            })
        }
        crate::admission::PreGuardDecision::Refuse { refusal, .. } => Err((
            pre_guard_failure_label(&job.job_type),
            crate::admission::refusal_to_worker_error(refusal),
        )),
    }
}

/// Async worker pre-guard minimum evaluation with an injectable live-snapshot probe (`SW-7417`,
/// `E3`). Computes the catalog-only minimum FIRST so unrouted utility/download/CLIP jobs never
/// invoke the budget probe.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn evaluate_worker_pre_guard_minimum_with_probe<F, Fut>(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
    visible_devices: u64,
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    probe_snapshot: F,
) -> crate::admission::PreGuardDecision
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<
        Output = Result<
            crate::admission::MemoryBudgetSnapshot,
            crate::admission::BudgetUnavailable,
        >,
    >,
{
    evaluate_worker_pre_guard_minimum_with_domain_probe(
        job_type,
        payload,
        backend,
        visible_devices,
        store,
        |_domain| probe_snapshot(),
    )
    .await
}

/// Domain-aware async worker pre-guard minimum evaluation (`SW-7423`, `D9 a`, `E3`): passes the
/// computed minimum's [`BudgetDomain`] to `probe_snapshot` so host-memory jobs (`ModelConvert`,
/// off-Mac transcription) probe `HostRam` without waking a GPU probe.
pub(crate) async fn evaluate_worker_pre_guard_minimum_with_domain_probe<F, Fut>(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
    visible_devices: u64,
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    probe_snapshot: F,
) -> crate::admission::PreGuardDecision
where
    F: FnOnce(crate::admission::BudgetDomain) -> Fut,
    Fut: std::future::Future<
        Output = Result<
            crate::admission::MemoryBudgetSnapshot,
            crate::admission::BudgetUnavailable,
        >,
    >,
{
    let registry = crate::admission::MinimumRegistry::default_providers();
    let ctx = crate::admission::MinimumLookupContext::new(job_type, payload, backend, store)
        .with_visible_devices(visible_devices);
    let minimum = match registry.compute(&ctx) {
        crate::admission::MinimumResolution::Resolved(min) => min,
        crate::admission::MinimumResolution::None { reason, .. } => {
            return crate::admission::PreGuardDecision::Abstain { reason };
        }
    };
    let probe = probe_snapshot(minimum.domain).await;
    let backend_static: &'static str = if backend == "mlx" { "mlx" } else { "candle" };
    let budget = crate::admission::image::SnapshotBackendBudget::single(
        backend_static,
        probe,
        0,
        crate::admission::MarginPolicy::ZERO,
    );
    let providers = crate::admission::pre_guard_refusal_rule_providers();
    let provider_refs: Vec<&dyn crate::admission::RefusalRuleProvider> =
        providers.iter().map(|p| p.as_ref()).collect();
    crate::admission::evaluate_pre_guard_with_minimum(&ctx, minimum, &provider_refs, &budget)
}

/// Pure, injectable worker pre-guard minimum evaluation shared by tests.
#[cfg(test)]
pub(crate) fn evaluate_worker_pre_guard_minimum_with_budget(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
    visible_devices: u64,
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    budget: &dyn crate::admission::BackendBudget,
) -> crate::admission::PreGuardDecision {
    let registry = crate::admission::MinimumRegistry::default_providers();
    let providers = crate::admission::pre_guard_refusal_rule_providers();
    let provider_refs: Vec<&dyn crate::admission::RefusalRuleProvider> =
        providers.iter().map(|p| p.as_ref()).collect();
    let ctx = crate::admission::MinimumLookupContext::new(job_type, payload, backend, store)
        .with_visible_devices(visible_devices);
    crate::admission::evaluate_pre_guard_minimum(&ctx, &registry, &provider_refs, budget)
}

fn pre_guard_failure_label(job_type: &JobType) -> &'static str {
    match job_type {
        JobType::LoraTrain | JobType::ControlTraining => "Training failed.",
        JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail => {
            "Image generation failed."
        }
        JobType::VideoGenerate | JobType::VideoExtend | JobType::VideoBridge => {
            "Video generation failed."
        }
        JobType::AudioGenerate => "Audio generation failed.",
        JobType::RefModCreate | JobType::RefModBatchCreate => "RefMod creation failed.",
        JobType::ImageSegment => "Image segmentation failed.",
        JobType::DatasetSubjectMask => "Subject mask generation failed.",
        JobType::DatasetUpscale => "Dataset upscale failed.",
        JobType::ModelConvert => "Model conversion failed.",
        JobType::DatasetBatchDescribe => "Dataset batch describe failed.",
        JobType::TrainingCaption => "Training captioning failed.",
        JobType::PromptRefine => "Prompt refinement failed.",
        JobType::ImageVqa => "Visual question answering failed.",
        JobType::ImageInterleave => "Interleaved generation failed.",
        _ => "Job admission refused.",
    }
}

/// Route the claimed type without changing its handler or lane-specific failure label.
#[allow(clippy::too_many_arguments)]
async fn dispatch_utility_job(
    api: &ApiClient,
    settings: &Settings,
    http_client: &reqwest::Client,
    job: &JobSnapshot,
    shutdown: &gen_core::CancelFlag,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
    training_admission: crate::admission::training::TrainingExecutionAdmission,
) -> Result<(), (&'static str, WorkerError)> {
    let binding = dispatch_binding(&job.job_type);
    debug_assert_eq!(
        binding.classification(),
        sceneworks_core::job_classification::classify_job_type(&job.job_type),
        "utility_dispatch binding must match sceneworks_core::job_classification"
    );
    match job.job_type {
        JobType::Placeholder => run_placeholder_job(api, settings, job, shutdown)
            .await
            .map_err(|error| ("Placeholder job failed.", error)),
        // Native MLX image generation, served in-process by the linked mlx-gen
        // engine on the macOS Apple-Silicon GPU worker (epic 3018). Off macOS the
        // capability is never advertised, so this arm is unreachable there.
        JobType::ImageGenerate => {
            Box::pin(run_image_generate_job(api, settings, job, portable_aux))
                .await
                .map_err(|error| ("Image generation failed.", error))
        }
        // Plain Image Edit (sc-3513): the distinct `image_edit` job type (`mode=edit_image`
        // + `sourceAssetId`, epic 2427) shares the generate handler — it dispatches on
        // payload model+mode (qwen/flux2/sdxl edit streams), not job type. The API only
        // routes MLX-eligible edit models here (jobs_store::image_job_is_mlx_eligible); off
        // macOS the `image_edit` capability is never advertised, so this arm is unreachable.
        JobType::ImageEdit => Box::pin(run_image_generate_job(api, settings, job, portable_aux))
            .await
            .map_err(|error| ("Image edit failed.", error)),
        JobType::VectorGenerate => run_vector_job(api, settings, job)
            .await
            .map_err(|error| ("Vector generation failed.", error)),
        // Native MLX tile-ControlNet detail refine (epic 3041, sc-3060), served in-process
        // by the engine on the macOS Apple-Silicon GPU worker. Off macOS the capability is
        // never advertised, so this arm is unreachable there and the job remains queued.
        JobType::ImageDetail => run_image_detail_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("Image detail enhancement failed.", error)),
        // SenseNova-U1 visual question answering + Document Studio interleave (epic 3180,
        // sc-3905). These bypass the `Generator` registry and call the concrete `T2iModel`
        // directly (text / text+images output the `GenerationOutput` contract can't express).
        // On Mac the API routes them here through `understanding_job_is_mlx_eligible`; off-Mac
        // the candle worker advertises the same capabilities and uses the candle handlers below.
        JobType::ImageVqa => run_vqa_job(api, settings, job)
            .await
            .map_err(|error| ("Visual question answering failed.", error)),
        JobType::ImageInterleave => run_interleave_job(api, settings, job)
            .await
            .map_err(|error| ("Interleaved generation failed.", error)),
        // Native MLX video generation, served in-process by the linked mlx-gen engine
        // on the macOS Apple-Silicon GPU worker (epic 3018). sc-3033 ships the runtime
        // + procedural stub; the real Wan (sc-3034) / LTX+audio (sc-3035) models link
        // their provider crates. Off macOS the capability is never advertised, so this
        // arm is unreachable there.
        // The clip-conditioning advanced video modes (epic 3040, sc-3522) share the video
        // generation handler — `run_video_generate_job` dispatches `extend_clip` /
        // `video_bridge` by the request `mode` into the LTX IC-LoRA `VideoClip` path. The API
        // only routes the LTX-eligible jobs here (`video_job_is_mlx_eligible`); off macOS the
        // VideoExtend/VideoBridge capabilities are never advertised, so these arms are
        // unreachable there (the procedural stub would otherwise ignore the conditioning).
        JobType::VideoGenerate | JobType::VideoExtend | JobType::VideoBridge => {
            Box::pin(run_video_generate_job(api, settings, job, portable_aux))
                .await
                .map_err(|error| ("Video generation failed.", error))
        }
        // replace_person → native Wan-VACE (epic 3040, sc-3521): the `PersonReplace` job
        // type (and `video_generate` mode=`replace_person`) shares the video handler, which
        // dispatches on `mode == "replace_person"` to the engine `wan_vace` provider — the
        // native equivalent of the torch `WanVACEPipeline` path. The API routes only
        // MLX-eligible replace_person jobs here (`jobs_store::video_job_is_mlx_eligible`). The
        // off-Mac candle lane serves eligible Wan-VACE/SCAIL-2 replacement; unsupported models
        // are refused and remain queued.
        JobType::PersonReplace => {
            Box::pin(run_video_generate_job(api, settings, job, portable_aux))
                .await
                .map_err(|error| ("Person replacement failed.", error))
        }
        // Pure audio synthesis (SceneWorks Audio Studio, epic 13400 / sc-13404): Kokoro TTS (and
        // future SFX/music) served in-process by the runtime's candle audio lane
        // (`inference_runtime::load_audio` → `catalog().audio()`). Advertised only by a worker
        // that links the audio registry (the macOS mlx worker, whose `runtime-macos` bundle ships
        // it default-on); a worker without the lane never advertises `audio_generate`, so this arm
        // is unreachable there and the job stays queued for a capable worker.
        JobType::AudioGenerate => run_audio_generate_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("Audio generation failed.", error)),
        // Native MLX LoRA/LoKr training (epic 3039, sc-3043/3049), served in-process
        // by the linked mlx-gen engine on the macOS Apple-Silicon GPU worker. The API
        // routes only MLX-native families here (jobs_store::training_job_is_mlx_eligible);
        // unsupported shapes are refused and remain queued for a compatible native trainer.
        // Off macOS the execute capability is advertised only by a linked native trainer.
        JobType::LoraTrain => Box::pin(run_lora_train_job(api, settings, job, training_admission))
            .await
            .map_err(|error| ("LoRA training failed.", error)),
        // ControlNet Training Studio (epic 10159, sc-10162): render the per-image control
        // condition from the plan's dataset (A1/A2), then train the control branch through the
        // same native executor as LoRA (`krea_control` → `krea_2_control`). Candle-only today; the
        // routing gate keeps it on a candle worker (or the linked mlx build), the stub fails loudly
        // elsewhere.
        JobType::ControlTraining => {
            control_training_jobs::run_control_training_job(api, settings, job, training_admission)
                .await
                .map_err(|error| ("ControlNet training failed.", error))
        }
        // Native MLX JoyCaption dataset captioning (epic 3550, sc-3556). The API
        // routes only `captioner=joy_caption` jobs here; other captioners remain queued unless
        // another compatible native captioner registers.
        JobType::TrainingCaption => run_training_caption_job(api, settings, job)
            .await
            .map_err(|error| ("Training captioning failed.", error)),
        JobType::DatasetParquetImport => run_dataset_parquet_import_job(api, settings, job)
            .await
            .map_err(|error| ("Parquet dataset import failed.", error)),
        // Dataset Doctor CLIP-embedding analysis (sc-6535): the native MLX or Candle worker embeds
        // every dataset image (clip_vit_l14) and POSTs the content-hash sidecar.
        JobType::DatasetAnalysis => run_dataset_analysis_job(api, settings, job)
            .await
            .map_err(|error| ("Dataset analysis failed.", error)),
        JobType::CatalogAnalysis => run_catalog_analysis_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("Catalog analysis failed.", error)),
        // Dataset Doctor face pass (sc-6538): the native SCRFD+ArcFace stack embeds the largest face of
        // each Person-dataset image and POSTs the face sidecar. MLX on Mac (`mlx-gen-face`), candle on
        // the candle lane; off both the handler returns a precise unsupported error.
        JobType::DatasetFaceAnalysis => {
            run_dataset_face_analysis_job(api, settings, job, portable_aux)
                .await
                .map_err(|error| ("Dataset face analysis failed.", error))
        }
        // Training subject masks (sc-2126): SAM3 "person" segmentation of every dataset image,
        // POSTed to the mask sidecar. Routed by the `image_segment` capability; MLX on Mac, candle
        // off-Mac; off both the handler returns a precise unsupported error.
        JobType::DatasetSubjectMask => run_dataset_subject_mask_job(api, settings, job)
            .await
            .map_err(|error| ("Subject mask generation failed.", error)),
        // On-demand "compare image to another" likeness tool (sc-4415): scores a CANDIDATE asset
        // against a SOURCE identity reference asset through the shared SCRFD+ArcFace scorer. MLX on Mac,
        // candle off-Mac; off both the handler returns a precise unsupported error. Like the
        // dataset-face pass, the job-type capability is gpu.rs-hardcoded (the face stack has no gen-core
        // registry), so a job stays queued rather than mis-claimed where the stack isn't linked.
        JobType::FaceLikenessCompare => {
            run_face_likeness_compare_job(api, settings, job, portable_aux)
                .await
                .map_err(|error| ("Face likeness compare failed.", error))
        }
        // Native candle prompt refinement (epic 5095, sc-5525; consolidated onto candle-llm in sc-7404):
        // routes `prompt_refine` to the candle `core_llm::TextLlm` provider (candle-llama, resolved
        // model-first). The candle worker advertises `prompt_refine` only when `backend_candle_enabled`
        // (engines::registry_capabilities from the registered core_llm provider); without a native
        // text provider the capability is not advertised and the job remains queued.
        JobType::PromptRefine => run_prompt_refine_job(api, settings, job)
            .await
            .map_err(|error| ("Prompt refinement failed.", error)),
        // SW-7082: the dataset prompt-batch describe job runs the Vision Captioner over a training
        // dataset's images through the same native `core_llm::TextLlm` provider as `prompt_refine`,
        // and routes by that capability.
        JobType::DatasetBatchDescribe => run_dataset_batch_describe_job(api, settings, job)
            .await
            .map_err(|error| ("Dataset batch describe failed.", error)),
        // SW-6056: MiniMax-H3 RefMod creation through the linked RefMod engine (VAE-only encode),
        // published atomically under `<data>/refmods/`. Routed by the `ref_mod_create` capability.
        JobType::RefModCreate => run_ref_mod_create_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("RefMod creation failed.", error)),
        // SW-6061: batch RefMod creation, one RefMod per training dataset; routed by the same
        // `ref_mod_create` capability.
        JobType::RefModBatchCreate => run_ref_mod_batch_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("RefMod batch creation failed.", error)),
        JobType::ModelDownload => run_model_download_job(api, settings, http_client, job)
            .await
            .map_err(|error| ("Model download failed.", error)),
        JobType::LoraImport => run_lora_import_job(api, settings, http_client, job)
            .await
            .map_err(|error| ("LoRA import failed.", error)),
        // SW-6058: download-import portable RefMods (explicit HF files or a URL) into the job's
        // RefMod library; the API registrar catalogs them on completion.
        JobType::RefModImport => run_ref_mod_import_job(api, settings, http_client, job)
            .await
            .map_err(|error| ("RefMod import failed.", error)),
        JobType::LoraDownload => run_lora_download_job(api, settings, http_client, job)
            .await
            .map_err(|error| ("LoRA download failed.", error)),
        JobType::ModelImport => run_model_import_job(api, settings, http_client, job)
            .await
            .map_err(|error| ("Model import failed.", error)),
        JobType::ModelConvert => run_model_convert_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("Model conversion failed.", error)),
        JobType::ImageAiAnalysis => {
            crate::image_ai_analysis::run_job(api, settings, job, portable_aux)
                .await
                .map_err(|error| ("Image analysis failed.", error))
        }
        JobType::FrameExtract => run_frame_extract_job(api, settings, job)
            .await
            .map_err(|error| ("Frame extraction failed.", error)),
        JobType::TimelineExport => run_timeline_export_job(api, settings, job)
            .await
            .map_err(|error| ("Timeline export failed.", error)),
        JobType::PersonDetect => run_person_detect_job(api, settings, job)
            .await
            .map_err(|error| ("Person detection failed.", error)),
        // DWPose whole-body pose detection (epic 3482, sc-3487 Mac / sc-5496 off-Mac):
        // RTMW via onnxruntime, replacing the Python rtmlib path — CoreML EP on the
        // macOS MLX worker, CUDA EP on the off-Mac candle GPU worker. Available on Mac
        // AND the candle lane; on a candle-disabled box `PoseDetect` is never advertised, so the
        // job remains queued and this falls to the `_` arm only if called defensively.
        #[cfg(native_lane)]
        JobType::PoseDetect => run_pose_detect_job(api, settings, job)
            .await
            .map_err(|error| ("Pose detection failed.", error)),
        // SCRFD 5-point landmark extraction (epic 4422, sc-4433): native-MLX SCRFD on Mac + the candle
        // SCRFD/ArcFace stack on the Windows/Linux candle lane (sc-5497, epic 5482), served in-process
        // for the Key Point Library. Available on Mac AND the candle lane; on a candle-disabled box
        // `KpsExtract` is never advertised, so the job remains queued and this falls to the `_` arm
        // only if called defensively.
        #[cfg(native_lane)]
        JobType::KpsExtract => run_kps_extract_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("Keypoint extraction failed.", error)),
        // Image upscaling, served in-process by `upscale_jobs::run_image_upscale_job`: Real-ESRGAN
        // RRDBNet x2/x4 via onnxruntime/CoreML (epic 3482, sc-3489, Mac) + SeedVR2 one-step diffusion
        // (native MLX on Mac sc-4815 / candle CUDA on Windows sc-5928). Available on Mac AND the
        // Windows/CUDA candle lane; on a build without either lane `ImageUpscale` is never advertised,
        // so the job remains queued. The routing oracle admits only the engines each native lane serves.
        #[cfg(native_lane)]
        JobType::ImageUpscale => run_image_upscale_job(api, settings, job)
            .await
            .map_err(|error| ("Image upscale failed.", error)),
        // Dataset Doctor one-tap upscale (sc-6539): Real-ESRGAN over flagged low-res items, then
        // re-point each via the API. Same engine + worker lanes as image_upscale.
        #[cfg(native_lane)]
        JobType::DatasetUpscale => run_dataset_upscale_job(api, settings, job)
            .await
            .map_err(|error| ("Dataset upscale failed.", error)),
        // Smart-select segmentation (epic 6087, sc-6105): native-MLX SAM3 box-prompt segmentation,
        // served in-process by `segment_jobs::run_image_segment_job` — a box prompt → a binary
        // inpaint mask asset for the Image Editor. Advertised by both native workers; Candle
        // point prompts fail closed because the pinned provider exposes box PVS only.
        #[cfg(native_lane)]
        JobType::ImageSegment => segment_jobs::run_image_segment_job(api, settings, job)
            .await
            .map_err(|error| ("Smart-select segmentation failed.", error)),
        // Iris-3B monocular depth (sc-25682): the `iris_3b_depth` task export on the native MLX
        // worker (macOS) or the Candle worker (off-Mac); a build without either lane never
        // advertises `image_depth`, so the job remains queued.
        #[cfg(native_lane)]
        JobType::ImageDepth => depth_jobs::run_image_depth_job(api, settings, job)
            .await
            .map_err(|error| ("Depth estimation failed.", error)),
        // DLSS 5 (SW-F396): runs the user's own `video2dlssnr` program. Only a Windows worker whose
        // desktop shell passed the setup check advertises `image_dlss5`; anywhere else the job would
        // be refused here by the missing setup.
        #[cfg(native_lane)]
        JobType::ImageDlss5 => dlss5_jobs::run_image_dlss5_job(api, settings, job)
            .await
            .map_err(|error| ("DLSS 5 failed.", error)),
        // SeedVR2 video upscaling (epic 4811): one-step super-resolution — native MLX on Mac (sc-4816)
        // / candle CUDA on Windows (sc-5928). SceneWorks' first video upscaler: decodes the source
        // clip, runs the temporal-chunked 5D upscale, re-encodes, and passes the source audio through.
        // Available on Mac + the Windows/CUDA candle lane; elsewhere `VideoUpscale` is never advertised
        // (no torch path), so it falls to the `_` arm and the routing oracle reports it unsupported.
        #[cfg(native_lane)]
        JobType::VideoUpscale => video_jobs::seedvr2::run_video_upscale_job(api, settings, job)
            .await
            .map_err(|error| ("Video upscale failed.", error)),
        JobType::PersonTrack => run_person_track_job(api, settings, job)
            .await
            .map_err(|error| ("Person tracking failed.", error)),
        _ => {
            let result = fail_job(
                api,
                &job.id,
                "No utility exists for this job type.",
                Some(format!(
                    "Unsupported utility job type: {}",
                    job.job_type.as_str()
                )),
            )
            .await;
            result.map_err(|error| ("Utility job failed.", error))
        }
    }
}

/// Explicit dispatch binding for one [`JobType`] (`SW-7063` / `LANE-1`).
///
/// Exhaustively pairs every dispatched [`JobType`] arm in [`dispatch_utility_job`] with its
/// handler name, native-lane requirement, and canonical [`sceneworks_core::job_classification::JobClassification`]
/// (`JobExecutionClass`, `AdmissionOwner`, `CacheOwner`), so `utility_dispatch.rs` and
/// `sceneworks_core::job_classification::JOB_CLASSIFICATION_TABLE` cannot silently drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // Inspected by runtime/structural ownership tests across all build targets.
pub(crate) struct UtilityDispatchBinding {
    pub(crate) handler: &'static str,
    pub(crate) requires_native_lane: bool,
    pub(crate) execution_class: sceneworks_core::job_classification::JobExecutionClass,
    pub(crate) admission_owner: sceneworks_core::job_classification::AdmissionOwner,
    pub(crate) cache_owner: sceneworks_core::job_classification::CacheOwner,
}

impl UtilityDispatchBinding {
    const fn new(
        handler: &'static str,
        requires_native_lane: bool,
        execution_class: sceneworks_core::job_classification::JobExecutionClass,
        admission_owner: sceneworks_core::job_classification::AdmissionOwner,
        cache_owner: sceneworks_core::job_classification::CacheOwner,
    ) -> Self {
        Self {
            handler,
            requires_native_lane,
            execution_class,
            admission_owner,
            cache_owner,
        }
    }

    #[allow(dead_code)] // Compared directly against `JOB_CLASSIFICATION_TABLE` in tests.
    pub(crate) const fn classification(
        &self,
    ) -> sceneworks_core::job_classification::JobClassification {
        sceneworks_core::job_classification::JobClassification::new(
            self.execution_class,
            self.admission_owner,
            self.cache_owner,
        )
    }
}

/// Exhaustively resolve the dispatch binding for every [`JobType`] variant (all 44 concrete
/// variants plus [`JobType::Unknown`], with no wildcard arm) (`SW-7063`).
#[allow(dead_code)] // Invoked by dispatch tracing and SW-7063 parity tests.
pub(crate) const fn dispatch_binding(job_type: &JobType) -> UtilityDispatchBinding {
    use sceneworks_core::admission::AdmissionRouteFamily as F;
    use sceneworks_core::job_classification::{
        AdmissionOwner::{None as NoAdmission, SharedPipeline, SharedPipelineBackendImage},
        CacheOwner as C,
        JobExecutionClass::{GenerationLane, LaneHooks, Utility},
    };

    match job_type {
        // GenerationLane (13 variants)
        JobType::ImageGenerate | JobType::ImageEdit => UtilityDispatchBinding::new(
            "run_image_generate_job",
            false,
            GenerationLane,
            SharedPipelineBackendImage {
                mlx: F::MlxImageRequest,
                candle: F::CandleImageMain,
            },
            C::SharedGeneratorCache,
        ),
        JobType::ImageVqa => UtilityDispatchBinding::new(
            "run_vqa_job",
            false,
            GenerationLane,
            SharedPipeline(F::SenseNovaDirect),
            C::LaneManaged,
        ),
        JobType::ImageInterleave => UtilityDispatchBinding::new(
            "run_interleave_job",
            false,
            GenerationLane,
            SharedPipeline(F::SenseNovaDirect),
            C::LaneManaged,
        ),
        JobType::VectorGenerate => UtilityDispatchBinding::new(
            "run_vector_job",
            false,
            GenerationLane,
            SharedPipeline(F::VectorStarVector),
            C::SharedGeneratorCache,
        ),
        JobType::VideoGenerate
        | JobType::VideoExtend
        | JobType::VideoBridge
        | JobType::PersonReplace => UtilityDispatchBinding::new(
            "run_video_generate_job",
            false,
            GenerationLane,
            SharedPipeline(F::VideoStandard),
            C::SharedGeneratorCache,
        ),
        JobType::AudioGenerate => UtilityDispatchBinding::new(
            "run_audio_generate_job",
            false,
            GenerationLane,
            SharedPipeline(F::AudioYueAndYue2),
            C::LaneManaged,
        ),
        JobType::ImageUpscale => UtilityDispatchBinding::new(
            "run_image_upscale_job",
            true,
            GenerationLane,
            SharedPipeline(F::IrisRestoration),
            C::RouteDependent,
        ),
        JobType::ImageDetail => UtilityDispatchBinding::new(
            "run_image_detail_job",
            false,
            GenerationLane,
            SharedPipeline(F::CandleBespokeSharedLadder),
            C::SharedGeneratorCache,
        ),
        JobType::VideoUpscale => UtilityDispatchBinding::new(
            "video_jobs::seedvr2::run_video_upscale_job",
            true,
            GenerationLane,
            NoAdmission {
                reason: "SeedVR2/Real-ESRGAN video upscaler utility with no memory admission gate",
            },
            C::SharedGeneratorCache,
        ),

        // LaneHooks (10 variants)
        JobType::LoraTrain => UtilityDispatchBinding::new(
            "run_lora_train_job",
            false,
            LaneHooks,
            SharedPipeline(F::TrainingIrisWorker),
            C::LaneManaged,
        ),
        JobType::ControlTraining => UtilityDispatchBinding::new(
            "control_training_jobs::run_control_training_job",
            false,
            LaneHooks,
            NoAdmission {
                reason: "dedicated ControlNet training job (no Iris floor table)",
            },
            C::LaneManaged,
        ),
        JobType::TrainingCaption => UtilityDispatchBinding::new(
            "run_training_caption_job",
            false,
            LaneHooks,
            NoAdmission {
                reason: "captioning utility job outside Qwen3.8 batch describe",
            },
            C::RouteDependent,
        ),
        JobType::PromptRefine => UtilityDispatchBinding::new(
            "run_prompt_refine_job",
            false,
            LaneHooks,
            NoAdmission {
                reason: "interactive prompt refinement utility",
            },
            C::SharedRefineModelCache,
        ),
        JobType::DatasetBatchDescribe => UtilityDispatchBinding::new(
            "run_dataset_batch_describe_job",
            false,
            LaneHooks,
            SharedPipeline(F::DatasetBatchDescribeQwen38),
            C::SharedRefineModelCache,
        ),
        JobType::ImageDepth => UtilityDispatchBinding::new(
            "depth_jobs::run_image_depth_job",
            true,
            LaneHooks,
            SharedPipeline(F::IrisDepth),
            C::LaneManaged,
        ),
        JobType::ImageSegment => UtilityDispatchBinding::new(
            "segment_jobs::run_image_segment_job",
            true,
            LaneHooks,
            SharedPipeline(F::Sam3Segmentation),
            C::LaneManaged,
        ),
        JobType::ImageDlss5 => UtilityDispatchBinding::new(
            "dlss5_jobs::run_image_dlss5_job",
            true,
            LaneHooks,
            SharedPipeline(F::Dlss5),
            C::LaneManaged,
        ),
        JobType::RefModCreate => UtilityDispatchBinding::new(
            "run_ref_mod_create_job",
            false,
            LaneHooks,
            SharedPipeline(F::RefModExtractAndBatch),
            C::LaneManaged,
        ),
        JobType::RefModBatchCreate => UtilityDispatchBinding::new(
            "run_ref_mod_batch_job",
            false,
            LaneHooks,
            SharedPipeline(F::RefModExtractAndBatch),
            C::LaneManaged,
        ),

        // Utility (21 concrete variants + Unknown)
        JobType::Placeholder => UtilityDispatchBinding::new(
            "run_placeholder_job",
            false,
            Utility,
            NoAdmission {
                reason: "no-op synthetic placeholder job",
            },
            C::None,
        ),
        JobType::PersonDetect => UtilityDispatchBinding::new(
            "run_person_detect_job",
            false,
            Utility,
            NoAdmission {
                reason: "small ONNX detector/tracker utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::PersonTrack => UtilityDispatchBinding::new(
            "run_person_track_job",
            false,
            Utility,
            NoAdmission {
                reason: "small ONNX detector/tracker utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::PoseDetect => UtilityDispatchBinding::new(
            "run_pose_detect_job",
            true,
            Utility,
            NoAdmission {
                reason: "small ONNX DWPose detector utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::KpsExtract => UtilityDispatchBinding::new(
            "run_kps_extract_job",
            true,
            Utility,
            NoAdmission {
                reason: "small SCRFD/ArcFace face utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::DatasetFaceAnalysis => UtilityDispatchBinding::new(
            "run_dataset_face_analysis_job",
            false,
            Utility,
            NoAdmission {
                reason: "small SCRFD/ArcFace face utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::FaceLikenessCompare => UtilityDispatchBinding::new(
            "run_face_likeness_compare_job",
            false,
            Utility,
            NoAdmission {
                reason: "small SCRFD/ArcFace face utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::FrameExtract => UtilityDispatchBinding::new(
            "run_frame_extract_job",
            false,
            Utility,
            NoAdmission {
                reason: "CPU/ffmpeg media I/O job with no model load",
            },
            C::None,
        ),
        JobType::TimelineExport => UtilityDispatchBinding::new(
            "run_timeline_export_job",
            false,
            Utility,
            NoAdmission {
                reason: "CPU/ffmpeg media I/O job with no model load",
            },
            C::None,
        ),
        JobType::ModelDownload => UtilityDispatchBinding::new(
            "run_model_download_job",
            false,
            Utility,
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
            C::None,
        ),
        JobType::ModelImport => UtilityDispatchBinding::new(
            "run_model_import_job",
            false,
            Utility,
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
            C::None,
        ),
        JobType::ModelConvert => UtilityDispatchBinding::new(
            "run_model_convert_job",
            false,
            Utility,
            SharedPipeline(F::ModelConvert),
            C::None,
        ),
        JobType::LoraImport => UtilityDispatchBinding::new(
            "run_lora_import_job",
            false,
            Utility,
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
            C::None,
        ),
        JobType::LoraDownload => UtilityDispatchBinding::new(
            "run_lora_download_job",
            false,
            Utility,
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
            C::None,
        ),
        JobType::RefModImport => UtilityDispatchBinding::new(
            "run_ref_mod_import_job",
            false,
            Utility,
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
            C::None,
        ),
        JobType::DatasetParquetImport => UtilityDispatchBinding::new(
            "run_dataset_parquet_import_job",
            false,
            Utility,
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
            C::None,
        ),
        JobType::ImageAiAnalysis => UtilityDispatchBinding::new(
            "image_ai_analysis::run_job",
            false,
            Utility,
            NoAdmission {
                reason: "CLIP/analysis utility job with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::DatasetAnalysis => UtilityDispatchBinding::new(
            "run_dataset_analysis_job",
            false,
            Utility,
            NoAdmission {
                reason: "CLIP/analysis utility job with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::CatalogAnalysis => UtilityDispatchBinding::new(
            "run_catalog_analysis_job",
            false,
            Utility,
            NoAdmission {
                reason: "CLIP/analysis utility job with no memory admission gate",
            },
            C::SharedRefineModelCache,
        ),
        JobType::DatasetUpscale => UtilityDispatchBinding::new(
            "run_dataset_upscale_job",
            true,
            Utility,
            SharedPipeline(F::DatasetUpscale),
            C::LaneManaged,
        ),
        JobType::DatasetSubjectMask => UtilityDispatchBinding::new(
            "run_dataset_subject_mask_job",
            false,
            Utility,
            SharedPipeline(F::Sam3Segmentation),
            C::LaneManaged,
        ),
        JobType::Unknown(_) | _ => UtilityDispatchBinding::new(
            "fail_job",
            false,
            Utility,
            NoAdmission {
                reason: "unknown job type",
            },
            C::None,
        ),
    }
}

/// Reconcile one handler failure before metrics and the final worker heartbeat.
async fn handle_job_failure(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    shutdown: &gen_core::CancelFlag,
    message: &'static str,
    error: WorkerError,
) {
    handle_job_failure_with(
        mlx_worker_recovery::global(),
        api,
        settings,
        job,
        shutdown,
        message,
        error,
    )
    .await;
}

/// [`handle_job_failure`] against an injected recovery state, so lifecycle tests can model a
/// poisoned process without quarantining the test binary's production singleton.
async fn handle_job_failure_with(
    recovery: &mlx_worker_recovery::MlxWorkerRecovery,
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    shutdown: &gen_core::CancelFlag,
    message: &'static str,
    error: WorkerError,
) {
    let replay_active = EXACT_REPLAY_EXPECTED
        .try_with(|expected| expected.is_some())
        .unwrap_or(false);
    let replay_reason = if matches!(error, WorkerError::Canceled(_))
        || crate::generation_lane::staging::is_attempt_conflict(&error)
    {
        None
    } else if replay_active {
        use sceneworks_core::execution_receipt::ReplayUnavailable;
        Some(match &error {
            WorkerError::ReplayUnavailable(reason) => reason.clone(),
            WorkerError::ExternalLibraryUnavailable(_) => {
                ReplayUnavailable::new("source_unavailable", "source")
            }
            WorkerError::Api {
                code: Some(code), ..
            } if code == "replay_unavailable" => {
                ReplayUnavailable::new("completed_execution_changed", "executionReceipt")
            }
            _ => ReplayUnavailable::new("execution_failed", "execution"),
        })
    } else {
        None
    };
    // Classify a fatal process fault before any terminal write, exact replay included: a
    // quarantined process recycles only after its active job's failure is persisted.
    let original_detail = error.to_string();
    let recovery_detail = match &error {
        WorkerError::Canceled(_)
        | WorkerError::Validation(_)
        | WorkerError::OutOfMemory(_)
        | WorkerError::AdmissionRefused(_) => None,
        error if crate::generation_lane::staging::is_attempt_conflict(error) => None,
        WorkerError::ProcessPoisoned(_) => Some(recovery.observe_process_fault(&original_detail)),
        _ if settings.gpu_id == "mlx" => recovery.observe(&original_detail),
        _ => None,
    };
    if let Some(detail) = &recovery_detail {
        emit_event_value(
            Level::ERROR,
            json!({
                "event": if matches!(error, WorkerError::ProcessPoisoned(_)) {
                    "native_owner_executor_worker_poisoned"
                } else {
                    "mlx_h3_i2v_worker_poisoned"
                },
                "workerId": settings.worker_id,
                "gpuId": settings.gpu_id,
                "jobId": job.id,
                "originalError": original_detail,
                "jobError": detail,
            }),
        );
    }
    if let Some(reason) = replay_reason {
        let result = json!({"replayUnavailable": reason}).as_object().cloned();
        let payload = progress_payload(
            JobStatus::Failed,
            ProgressStage::Failed,
            1.0,
            "Exact replay unavailable.",
            Some("The recorded execution cannot be replayed exactly.".into()),
            result,
            None,
        );
        if recovery_detail.is_some() {
            persist_poisoned_terminal_failure(recovery, api, settings, job, shutdown, payload)
                .await;
        } else {
            let _ = update_job(api, &job.id, payload).await;
        }
        tracing::error!(event = "exact_replay_unavailable", jobId = %job.id, reason = %reason.reason, cause = %error);
        return;
    }
    match error {
        WorkerError::Canceled(_) => {}
        error if crate::generation_lane::staging::is_cancel_requested_conflict(&error) => {
            // Codex Round 2 P1 (`#discussion_r4814866566`): when a standalone handler finishes
            // work just as user cancellation arrives, the store rejects `Completed` with 409
            // `attempt_superseded` (`cancel_requested`) while leaving the job `running`. Clean
            // any owned staging and post terminal `Canceled` with active attempt credentials so
            // the job transitions cleanly to `canceled` instead of flipping to `interrupted` on
            // the subsequent `Idle` heartbeat.
            let stager = crate::progress::current_attempt_stager();
            crate::generation_lane::staging::finalize_cancel_barrier_conflict(
                api,
                &job.id,
                stager.as_ref(),
                progress_payload(
                    JobStatus::Canceled,
                    ProgressStage::Canceled,
                    1.0,
                    "Job canceled by user.",
                    None,
                    None,
                    None,
                ),
            )
            .await;
            tracing::info!(
                event = "attempt_canceled_on_cancel_barrier",
                jobId = %job.id,
                error = %error,
                "worker finalized job as Canceled after 409 cancel_requested barrier"
            );
        }
        error if crate::generation_lane::staging::is_attempt_conflict(&error) => {
            // SW-7059 (APP-5 / §4.4): a non-cancel 409 conflict means this attempt was
            // superseded by another owner/attempt or rejected by an immutable terminal state.
            // Never overwrite with `fail_job(Failed)` or `Canceled`; clean any owned staging.
            if let Some(stager) = crate::progress::current_attempt_stager() {
                let _ = stager
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .cleanup();
            }
            tracing::warn!(
                event = "attempt_abandoned_on_conflict",
                jobId = %job.id,
                error = %error,
                "worker abandoned job after 409 attempt conflict without posting Failed"
            );
        }
        // A typed refusal posts only its own key: the store adds it to the job's stored result,
        // so every key the worker reported during the run stays (SW-7505).
        WorkerError::Validation(error) => {
            let mut result = JsonObject::new();
            result.insert(
                "validationRefusal".to_owned(),
                serde_json::to_value(&error).expect("serializable refusal"),
            );
            let payload = progress_payload(
                JobStatus::Failed,
                ProgressStage::Failed,
                1.0,
                message,
                Some(error.detail),
                Some(result),
                None,
            );
            let _ = update_job(api, &job.id, payload).await;
        }
        WorkerError::OutOfMemory(oom) => {
            let mut result = job.result.clone();
            result.insert(
                sceneworks_core::memory_guard::OUT_OF_MEMORY_RESULT_KEY.to_owned(),
                serde_json::to_value(&oom).expect("serializable out-of-memory failure"),
            );
            let payload = progress_payload(
                JobStatus::Failed,
                ProgressStage::Failed,
                1.0,
                oom.summary_message(),
                Some(oom.to_string()),
                Some(result),
                None,
            );
            let _ = update_job_terminal_with_redelivery(api, &job.id, payload).await;
            tracing::error!(
                event = "utility_job_out_of_memory",
                jobId = %job.id,
                peakFootprintBytes = oom.peak_footprint_bytes,
                minimumBytes = oom.minimum_bytes,
                budgetBytes = oom.budget_bytes,
                error = %oom,
                "Job failed due to critical memory pressure"
            );
        }
        WorkerError::AdmissionRefused(refusal) => {
            let mut result = JsonObject::new();
            crate::error::record_admission_refusal(&mut result, &refusal);
            tracing::error!(
                event = "utility_job_failed",
                jobId = %job.id,
                error = %refusal.message,
                "{message}"
            );
            let payload = progress_payload(
                JobStatus::Failed,
                ProgressStage::Failed,
                1.0,
                message,
                Some(refusal.message),
                Some(result),
                None,
            );
            let _ = update_job(api, &job.id, payload).await;
        }
        error => {
            // sc-16247: this detail is what `QueueScreen` renders as `job.error`, so it is the
            // last point before a raw `DriverError(...)` reaches the user. `classify_engine_error`
            // already annotates the lanes that route through it (the reported krea_2_turbo path),
            // but ~35 other load seams build `WorkerError::Engine` directly — a host driver
            // problem hits all of them identically. Annotating here catches every one, and is a
            // no-op when the guidance is already present.
            let poisoned = recovery_detail.is_some();
            let detail =
                recovery_detail.unwrap_or_else(|| annotate_cuda_driver_failure(&original_detail));
            if poisoned {
                let payload = progress_payload(
                    JobStatus::Failed,
                    ProgressStage::Failed,
                    1.0,
                    message,
                    Some(detail),
                    None,
                    None,
                );
                persist_poisoned_terminal_failure(recovery, api, settings, job, shutdown, payload)
                    .await;
            } else {
                let _ = fail_job(api, &job.id, message, Some(detail)).await;
            }
            tracing::error!(
                event = "utility_job_failed",
                jobId = %job.id,
                error = %error,
                "{message}"
            );
        }
    }
}

/// Persist a poisoned process's terminal job write, then arm its recycle.
///
/// A clean child exit is not an abnormal death, so the supervisor deliberately will not invent a
/// second terminal attribution for it. Persist the original failure before arming that exit.
/// Transport/API failures keep this process quarantined and retry without claiming; shutdown
/// cancellation stops the retry and leaves the loop's no-claim backstop armed.
async fn persist_poisoned_terminal_failure(
    recovery: &mlx_worker_recovery::MlxWorkerRecovery,
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    shutdown: &gen_core::CancelFlag,
    payload: ProgressRequest,
) {
    let mut attempt = 0_u32;
    let _ = mlx_worker_recovery::persist_terminal_failure_with(recovery, || {
        attempt = attempt.saturating_add(1);
        let post_attempt = attempt;
        let payload = payload.clone();
        let job_id = job.id.clone();
        let shutdown = shutdown.clone();
        async move {
            let Err(terminal_error) = update_job(api, &job_id, payload).await else {
                return mlx_worker_recovery::TerminalPersistenceAttempt::Persisted;
            };
            emit_event_value(
                Level::ERROR,
                json!({
                    "event": "mlx_h3_i2v_terminal_failure_retry",
                    "workerId": settings.worker_id,
                    "gpuId": settings.gpu_id,
                    "jobId": &job_id,
                    "attempt": post_attempt,
                    "error": terminal_error.to_string(),
                }),
            );
            if shutdown.is_cancelled() {
                return mlx_worker_recovery::TerminalPersistenceAttempt::Stop;
            }
            let _ = heartbeat_with_reason(
                api,
                settings,
                WorkerStatus::Unhealthy,
                Some(&job_id),
                recovery.quarantine_reason(),
            )
            .await;
            tokio::time::sleep(Duration::from_secs(settings.poll_seconds.max(1))).await;
            mlx_worker_recovery::TerminalPersistenceAttempt::Retry
        }
    })
    .await;
}

/// The static admission gate runs before source/device checks and every tolerant job parser.
pub(crate) fn validate_static_job_options(
    job_type: &JobType,
    payload: &JsonObject,
) -> WorkerResult<()> {
    sceneworks_core::request_validation::reject_retired_image_job(job_type, payload)
        .map_err(WorkerError::Validation)?;
    if let Some(kind) = sceneworks_core::request_validation::kind_for_job(job_type) {
        let entry = sceneworks_core::request_validation::facts_for_job(job_type, payload);
        let validation_view = matches!(job_type, JobType::LoraTrain | JobType::ControlTraining)
            .then(|| {
                sceneworks_core::request_validation::trusted_training_plan_validation_view(payload)
            });
        sceneworks_core::request_validation::validate(
            kind,
            validation_view.as_ref().unwrap_or(payload),
            &entry,
        )
        .map_err(WorkerError::Validation)?;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn shared_person_and_prompt_refusals_precede_worker_parsing() {
    for (job_type, kind, payload) in [
        (JobType::PersonDetect, "personDetect", serde_json::json!({})),
        (
            JobType::PersonDetect,
            "personDetect",
            serde_json::json!({"sourceAssetId":"clip","sourceTimestamp":-1}),
        ),
        (
            JobType::PersonTrack,
            "personTrack",
            serde_json::json!({"sourceAssetId":"clip","representativeFrameAssetId":"frame","detection":{}}),
        ),
        (
            JobType::PromptRefine,
            "promptRefine",
            serde_json::json!({"prompt":"tree","sourceAssetIds":null}),
        ),
        (
            JobType::PromptRefine,
            "promptRefine",
            serde_json::json!({"task":"image_caption","sourceAssetId":"source","prompt":null}),
        ),
        (
            JobType::PromptRefine,
            "promptRefine",
            serde_json::json!({"task":"image_caption","imagePaths":["",42]}),
        ),
        (
            JobType::PromptRefine,
            "promptRefine",
            serde_json::json!({"task":"image_caption","imagePaths":["image.png",42]}),
        ),
        (
            JobType::PromptRefine,
            "promptRefine",
            serde_json::json!({"task":"image_caption","imagePaths":null}),
        ),
        (
            JobType::PromptRefine,
            "promptRefine",
            serde_json::json!({"task":"image_caption","imagePaths":vec!["image.png";7]}),
        ),
        (
            JobType::PromptRefine,
            "promptRefine",
            serde_json::json!({"task":"image_caption","sourceAssetIds":["asset"],"imagePaths":[]}),
        ),
    ] {
        let payload = payload.as_object().unwrap();
        let expected =
            sceneworks_core::request_validation::validate_shape(kind, payload).unwrap_err();
        match validate_static_job_options(&job_type, payload).unwrap_err() {
            WorkerError::Validation(actual) => assert_eq!(actual, expected),
            other => panic!("lost typed refusal: {other}"),
        }
    }
}

#[cfg(test)]
#[test]
fn shared_promptless_svd_passes_worker_admission_without_inventing_text() {
    let model = sceneworks_core::registry::builtin_model_spec("svd")
        .unwrap()
        .project(None);
    let payload = serde_json::json!({"projectId":"p","model":"svd","mode":"image_to_video","prompt":"","sourceAssetId":"image","modelManifestEntry":model});
    validate_static_job_options(&JobType::VideoGenerate, payload.as_object().unwrap()).unwrap();
    assert_eq!(payload["prompt"], "");
}

#[cfg(test)]
#[test]
fn shared_flash_attention_toggle_passes_worker_admission_for_image_and_video() {
    // SW-7276: `advanced.flashAttn` is the one shared candle attention toggle, accepted on video
    // requests as well as every non-MOSS image family (it was an SDXL-only image option).
    let svd = sceneworks_core::registry::builtin_model_spec("svd")
        .unwrap()
        .project(None);
    for flash in [true, false] {
        let payload = serde_json::json!({"projectId":"p","model":"svd","mode":"image_to_video","prompt":"","sourceAssetId":"image","modelManifestEntry":svd,"advanced":{"flashAttn":flash}});
        validate_static_job_options(&JobType::VideoGenerate, payload.as_object().unwrap())
            .unwrap_or_else(|error| panic!("video flashAttn={flash}: {error}"));
    }
}

#[cfg(test)]
#[test]
fn promoted_vector_workflow_keeps_raster_carrier_through_worker_admission() {
    let model = sceneworks_core::registry::builtin_model_spec("starvector_1b")
        .unwrap()
        .project(None);
    let payload = serde_json::json!({
        "projectId": "p",
        "model": "starvector_1b",
        "mode": "image_to_svg",
        "sourceAssetId": "retained_raster",
        "modelManifestEntry": model,
        "modelManifestEntries": [{"id": "flux_dev"}],
        "workflow": {"kind": "raster_to_vector"}
    });
    validate_static_job_options(&JobType::VectorGenerate, payload.as_object().unwrap()).unwrap();
    assert_eq!(
        payload["modelManifestEntries"],
        serde_json::json!([{"id": "flux_dev"}])
    );
}

#[cfg(test)]
#[test]
fn shared_sensenova_legacy_numbers_survive_worker_gate() {
    let model = sceneworks_core::registry::builtin_model_spec("sensenova_u1_8b")
        .unwrap()
        .project(None);
    for (kind, job_type, mut payload) in [
        (
            "vqa",
            JobType::ImageVqa,
            serde_json::json!({"projectId":"p","model":"sensenova_u1_8b","sourceAssetId":"source","question":"What?","maxNewTokens":"4096","maxImagePixels":2.5}),
        ),
        (
            "interleave",
            JobType::ImageInterleave,
            serde_json::json!({"projectId":"p","model":"sensenova_u1_8b","prompt":"tree","width":"9999","height":12.9,"advanced":{"timestepShift":1.5,"schedulerShift":9}}),
        ),
        (
            "interleave",
            JobType::ImageInterleave,
            serde_json::json!({"projectId":"p","model":"sensenova_u1_8b","prompt":"tree","width":4096,"advanced":{"timestepShift":1.5},"maxImages":99}),
        ),
        (
            "interleave",
            JobType::ImageInterleave,
            serde_json::json!({"projectId":"p","model":"sensenova_u1_8b","prompt":"tree","width":4096,"maxImages":2,"advanced":{"timestepShift":1.5,"maxImages":4}}),
        ),
    ] {
        payload["modelManifestEntry"] = serde_json::json!(model);
        validate_static_job_options(&job_type, payload.as_object().unwrap()).unwrap();
        let resolved = sceneworks_core::request_validation::resolve(
            kind,
            payload.as_object().unwrap(),
            model.as_object().unwrap(),
        )
        .unwrap();
        if kind == "vqa" {
            assert_eq!(resolved["maxNewTokens"], 2048);
        } else {
            assert_eq!(resolved["width"], 4096);
            assert_eq!(resolved["advanced"]["timestepShift"], 1.5);
        }
        if payload.get("maxImages").is_some() {
            assert_eq!(
                resolved["advanced"]["maxImages"],
                if payload["maxImages"] == 99 { 10 } else { 4 }
            );
        }
        let key = if kind == "vqa" {
            "maxNewTokens"
        } else {
            "width"
        };
        for value in [
            serde_json::json!("bad"),
            serde_json::json!("NaN"),
            serde_json::json!("2.5"),
            serde_json::json!("1e100"),
            serde_json::json!(null),
        ] {
            payload[key] = value;
            validate_static_job_options(&job_type, payload.as_object().unwrap()).unwrap();
            let resolved = sceneworks_core::request_validation::resolve(
                kind,
                payload.as_object().unwrap(),
                model.as_object().unwrap(),
            )
            .unwrap();
            assert_eq!(resolved[key], if kind == "vqa" { 256 } else { 2048 });
        }
    }
}

#[cfg(test)]
#[test]
fn shared_image_detail_checks_registered_controls_without_prompt_requirement() {
    let valid = serde_json::json!({"model":"flux_dev","sourceAssetId":"source","advanced":{"tileControlNetRepo":"example/control"}});
    validate_static_job_options(&JobType::ImageDetail, valid.as_object().unwrap()).unwrap();
    let effective = sceneworks_core::request_validation::resolve_request(
        "imageDetail",
        valid.as_object().unwrap(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(effective.as_payload()["advanced"], valid["advanced"]);
    let mut invalid = valid;
    invalid["advanced"]["tileControlNetRepo"] = serde_json::json!(42);
    assert!(matches!(
        validate_static_job_options(&JobType::ImageDetail, invalid.as_object().unwrap()),
        Err(WorkerError::Validation(_))
    ));
}

#[cfg(test)]
#[test]
fn shared_source_utility_fields_resolve_without_generation_requirements() {
    for kind in [
        JobType::ModelConvert,
        JobType::DatasetAnalysis,
        JobType::TrainingCaption,
    ] {
        let payload = serde_json::json!({"advanced":{"mlxQuantize":"4"}});
        validate_static_job_options(&kind, payload.as_object().unwrap()).unwrap();
        let owner_kind = sceneworks_core::request_validation::kind_for_job(&kind).unwrap();
        let effective = sceneworks_core::request_validation::resolve_request(
            owner_kind,
            payload.as_object().unwrap(),
            &Default::default(),
        )
        .unwrap();
        assert_eq!(effective.as_payload()["advanced"]["mlxQuantize"], 4);
        let malformed = serde_json::json!({"advanced":{"mlxQuantize":"bad"}});
        assert!(matches!(
            validate_static_job_options(&kind, malformed.as_object().unwrap()),
            Err(WorkerError::Validation(_))
        ));
    }
}

/// Codex P1 on PR #3434: a cached generator that reports `ProcessPoisoned` during an exact-replay
/// job must still persist the replay-unavailable terminal failure AND arm the one recycle. Before
/// the fix the replay branch returned before fatal-fault handling, so the process stayed
/// quarantined forever with `begin_recycle()` never returning a request.
#[cfg(test)]
#[tokio::test]
async fn poisoned_exact_replay_persists_replay_failure_and_arms_recycle() {
    let (base_url, posts) = crate::tests::spawn_no_user_cancel_capture_stub().await;
    let mut settings = crate::tests::test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(json!({
        "id": "job-replay-poisoned", "type": "image_generate", "status": "running",
        "projectId": null, "projectName": null, "payload": {}, "result": {},
        "requestedGpu": "auto", "assignedGpu": null, "workerId": "test-worker",
        "progress": 0.5, "stage": "running", "message": "running", "error": null,
        "etaSeconds": null, "elapsedSeconds": null, "attempts": 1, "sourceJobId": null,
        "duplicateOfJobId": null, "cancelRequested": false,
        "createdAt": "2026-11-17T00:00:00Z", "updatedAt": "2026-11-17T00:00:00Z",
        "startedAt": null, "completedAt": null, "canceledAt": null, "lastHeartbeatAt": null
    }))
    .expect("job snapshot deserializes");
    let expected: sceneworks_core::execution_receipt::TrustedExecutionReceipt =
        serde_json::from_value(json!({
            "version": 1, "jobId": "job-replay-poisoned", "jobType": "image_generate",
            "workerId": "test-worker", "attemptId": "attempt", "acceptedBackend": "mlx",
            "acceptedDevice": "mlx", "acceptedSourceRoute": null, "inferenceRevision": "rev",
            "acceptedBindingSha256": "binding", "acceptedResultSha256": "result",
            "execution": {}, "outputs": []
        }))
        .expect("receipt deserializes");
    let recovery = mlx_worker_recovery::MlxWorkerRecovery::new();
    let shutdown = gen_core::CancelFlag::new();

    crate::progress::with_exact_replay_expected(
        Some(expected),
        handle_job_failure_with(
            &recovery,
            &api,
            &settings,
            &job,
            &shutdown,
            "Image generation failed.",
            WorkerError::ProcessPoisoned("owner device lost".into()),
        ),
    )
    .await;

    let posts = posts.lock().expect("posts lock");
    assert_eq!(posts.len(), 1, "exactly one terminal write: {posts:?}");
    assert_eq!(posts[0]["status"], "failed");
    assert_eq!(
        posts[0]["result"]["replayUnavailable"]["reason"], "execution_failed",
        "the replay-unavailable result is kept"
    );
    assert!(
        !recovery.can_claim(),
        "a poisoned process never claims again"
    );
    let recycle = recovery
        .begin_recycle()
        .expect("the persisted terminal failure arms the recycle");
    assert_eq!(recycle.process_fault.as_deref(), Some("owner device lost"));
}

/// SW-7059: a 409 attempt conflict during an exact-replay job must NOT enter the
/// `exact_replay_unavailable` branch or post `JobStatus::Failed`; it falls through cleanly to the
/// 409 conflict no-op branch without poisoning worker recovery.
#[cfg(test)]
#[tokio::test]
async fn exact_replay_attempt_conflict_does_not_post_failed_or_poison_recovery() {
    let (base_url, posts) = crate::tests::spawn_no_user_cancel_capture_stub().await;
    let mut settings = crate::tests::test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.gpu_id = "mlx".into();
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(json!({
        "id": "job-replay-conflict", "type": "image_generate", "status": "running",
        "projectId": null, "projectName": null, "payload": {}, "result": {},
        "requestedGpu": "auto", "assignedGpu": null, "workerId": "test-worker",
        "progress": 0.5, "stage": "running", "message": "running", "error": null,
        "etaSeconds": null, "elapsedSeconds": null, "attempts": 1, "sourceJobId": null,
        "duplicateOfJobId": null, "cancelRequested": false,
        "createdAt": "2026-11-17T00:00:00Z", "updatedAt": "2026-11-17T00:00:00Z",
        "startedAt": null, "completedAt": null, "canceledAt": null, "lastHeartbeatAt": null
    }))
    .expect("job snapshot deserializes");
    let expected: sceneworks_core::execution_receipt::TrustedExecutionReceipt =
        serde_json::from_value(json!({
            "version": 1, "jobId": "job-replay-conflict", "jobType": "image_generate",
            "workerId": "test-worker", "attemptId": "attempt", "acceptedBackend": "mlx",
            "acceptedDevice": "mlx", "acceptedSourceRoute": null, "inferenceRevision": "rev",
            "acceptedBindingSha256": "binding", "acceptedResultSha256": "result",
            "execution": {}, "outputs": []
        }))
        .expect("receipt deserializes");
    let recovery = mlx_worker_recovery::MlxWorkerRecovery::new();
    let shutdown = gen_core::CancelFlag::new();

    crate::progress::with_exact_replay_expected(
        Some(expected),
        handle_job_failure_with(
            &recovery,
            &api,
            &settings,
            &job,
            &shutdown,
            "Image generation failed.",
            WorkerError::Api {
                status: reqwest::StatusCode::CONFLICT,
                code: Some("attempt_superseded".into()),
                detail: "attempt was superseded".into(),
            },
        ),
    )
    .await;

    let posts = posts.lock().expect("posts lock");
    assert!(
        posts.is_empty(),
        "409 conflict during exact replay must not post Failed/replayUnavailable: {posts:?}"
    );
    assert!(
        recovery.can_claim(),
        "409 attempt conflict must not poison MLX recovery"
    );
}

/// Codex Round 2 P1 (`#discussion_r4814866566`): when a standalone handler (e.g. `image_upscale`)
/// finishes work right as user cancellation arrives, the store rejects `Completed` with 409
/// `attempt_superseded` (`cancel_requested`) while leaving the job `running`.
/// `handle_job_failure_with` must distinguish that cancel-barrier conflict from genuine attempt
/// supersession, clean any active staging, and post `JobStatus::Canceled` with active attempt
/// credentials (even under `EXACT_REPLAY_EXPECTED`) so the job transitions cleanly to `canceled`
/// and does NOT flip to `interrupted` on the subsequent `Idle` heartbeat.
#[cfg(test)]
#[tokio::test]
async fn cancel_barrier_409_finalizes_standalone_job_canceled_and_survives_idle_heartbeat() {
    use axum::{
        extract::{Path, State},
        http::StatusCode,
        response::IntoResponse,
        routing::post,
        Json, Router,
    };
    use sceneworks_core::attempt_staging::{
        ATTEMPT_ID_KEY, ATTEMPT_TOKEN_KEY, FINALIZATION_KEY_KEY,
    };
    use sceneworks_core::contracts::WorkerCapability;
    use sceneworks_core::jobs_store::{
        AttemptProgressBinding, CreateJob, JobsStore, JobsStoreError, ProgressUpdate,
        RegisterWorker, WorkerHeartbeat,
    };
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct StoreApiState {
        store: Arc<JobsStore>,
        posts: Arc<Mutex<Vec<(StatusCode, Value)>>>,
    }

    async fn progress_handler(
        State(state): State<StoreApiState>,
        Path(job_id): Path<String>,
        Json(body): Json<Value>,
    ) -> impl IntoResponse {
        let parsed: ProgressRequest =
            serde_json::from_value(body.clone()).expect("valid progress request");
        let binding = AttemptProgressBinding {
            attempt_id: parsed.extra.get(ATTEMPT_ID_KEY).and_then(Value::as_str),
            attempt_token: parsed.extra.get(ATTEMPT_TOKEN_KEY).and_then(Value::as_str),
            finalization_key: parsed
                .extra
                .get(FINALIZATION_KEY_KEY)
                .and_then(Value::as_str),
        };
        let update = ProgressUpdate {
            status: parsed.status,
            stage: parsed.stage,
            progress: parsed.progress.as_f64().unwrap_or(0.0),
            message: parsed.message,
            error: parsed.error,
            result: parsed.result,
            eta_seconds: parsed.eta_seconds.as_ref().and_then(|n| n.as_f64()),
            peak_gpu_memory_pct: parsed.peak_gpu_memory_pct.as_ref().and_then(|n| n.as_f64()),
            peak_gpu_load_pct: parsed.peak_gpu_load_pct.as_ref().and_then(|n| n.as_f64()),
            backend: parsed.backend,
            worker_id: parsed.worker_id,
        };
        let (status, response_body) = match state.store.update_job_progress_with_attempt(
            &job_id,
            update,
            Some(&binding),
            None,
            None,
        ) {
            Ok(outcome) => (
                StatusCode::OK,
                serde_json::to_value(&outcome.job).expect("serializable job"),
            ),
            Err(JobsStoreError::AttemptSuperseded {
                job_id,
                attempt_id,
                reason,
            }) => (
                StatusCode::CONFLICT,
                json!({
                    "detail": format!(
                        "Progress rejected: attempt for job {job_id} was superseded ({reason})."
                    ),
                    "code": "attempt_superseded",
                    "context": {
                        "jobId": job_id,
                        "attemptId": attempt_id,
                        "reason": reason,
                    }
                }),
            ),
            Err(JobsStoreError::TerminalJobImmutable { job_id, status }) => (
                StatusCode::CONFLICT,
                json!({
                    "detail": format!(
                        "Job {job_id} is already {status}; terminal jobs cannot be updated."
                    ),
                }),
            ),
            Err(other) => (StatusCode::CONFLICT, json!({ "detail": other.to_string() })),
        };
        state.posts.lock().unwrap().push((status, body));
        (status, Json(response_body))
    }

    let temp = tempfile::tempdir().unwrap();
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&project_dir).unwrap();
    let store = Arc::new(JobsStore::new(temp.path().join("jobs.sqlite")));
    store.initialize().unwrap();
    store
        .register_worker(RegisterWorker {
            worker_id: "worker-standalone".into(),
            gpu_id: "mlx".into(),
            gpu_name: None,
            capabilities: vec![WorkerCapability::FrameExtract, WorkerCapability::Gpu],
            loaded_models: vec![],
            utilization: None,
        })
        .unwrap();

    let created = store
        .create_job(CreateJob {
            job_type: JobType::FrameExtract,
            project_id: Some("proj_up".into()),
            project_name: None,
            payload: json!({ "sourceAssetId": "asset_1", "timestampSeconds": 1.0 })
                .as_object()
                .unwrap()
                .clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .unwrap();
    let claimed = store
        .claim_next_job("worker-standalone")
        .unwrap()
        .expect("worker claims standalone utility job");
    assert_eq!(claimed.id, created.id);
    let claim = store
        .active_attempt_claim(&claimed.id, "worker-standalone")
        .unwrap()
        .expect("claimed job has server-minted attempt credentials");

    // User cancellation arrives right before the standalone handler posts Completed.
    let after_cancel_req = store.cancel_job(&claimed.id).unwrap();
    assert_eq!(after_cancel_req.status, JobStatus::Preparing);
    assert!(after_cancel_req.cancel_requested);

    let api_state = StoreApiState {
        store: store.clone(),
        posts: Arc::new(Mutex::new(Vec::new())),
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .route("/api/v1/jobs/:job_id/progress", post(progress_handler))
        .with_state(api_state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let mut settings = crate::tests::test_settings(format!("http://{addr}"), None);
    settings.api_url = format!("http://{addr}");
    settings.worker_id = "worker-standalone".into();
    settings.gpu_id = "mlx".into();
    let api = ApiClient::new(&settings);
    let recovery = mlx_worker_recovery::MlxWorkerRecovery::new();
    let shutdown = gen_core::CancelFlag::new();

    let attempt_ctx = crate::generation_lane::staging::AttemptContext::from_claim(
        Some(claim.attempt_id.clone()),
        Some(claim.attempt_token.clone()),
    );
    let mut raw_stager = crate::generation_lane::staging::AttemptOutputStager::new(
        project_dir.clone(),
        claimed.id.clone(),
        attempt_ctx.attempt_id.clone(),
        settings.worker_id.clone(),
        attempt_ctx.finalization_key.clone(),
    );
    raw_stager
        .stage_bytes(0, "up_0", "assets/images/gs/up_0.png", b"upscaled-png")
        .unwrap();
    let staged_attempt_dir = raw_stager.attempt_dir().unwrap();
    assert!(staged_attempt_dir.is_dir());
    let stager = crate::generation_lane::staging::shared_stager(raw_stager);

    let expected_replay: sceneworks_core::execution_receipt::TrustedExecutionReceipt =
        serde_json::from_value(json!({
            "version": 1, "jobId": claimed.id, "jobType": "frame_extract",
            "workerId": "worker-standalone", "attemptId": claim.attempt_id, "acceptedBackend": "mlx",
            "acceptedDevice": "mlx", "acceptedSourceRoute": null, "inferenceRevision": "rev",
            "acceptedBindingSha256": "binding", "acceptedResultSha256": "result",
            "execution": {}, "outputs": []
        }))
        .unwrap();

    crate::progress::with_active_attempt(
        Some(attempt_ctx.clone()),
        crate::progress::with_active_attempt_stager(
            Some(stager.clone()),
            crate::progress::with_exact_replay_expected(Some(expected_replay), async {
                let completed_err = update_job(
                    &api,
                    &claimed.id,
                    progress_payload(
                        JobStatus::Completed,
                        ProgressStage::Completed,
                        1.0,
                        "Upscale complete.",
                        None,
                        None,
                        None,
                    ),
                )
                .await
                .expect_err("cancel_requested must reject Completed with 409");
                assert!(
                    crate::generation_lane::staging::is_cancel_requested_conflict(&completed_err),
                    "expected cancel_requested conflict, got {completed_err:?}"
                );
                // Job is still active/non-terminal before handle_job_failure_with runs.
                assert_eq!(
                    store.get_job(&claimed.id).unwrap().status,
                    JobStatus::Preparing
                );

                handle_job_failure_with(
                    &recovery,
                    &api,
                    &settings,
                    &claimed,
                    &shutdown,
                    "Image upscale failed.",
                    completed_err,
                )
                .await;
            }),
        ),
    )
    .await;

    // 1. Job is now cleanly terminal Canceled in SQLite (NOT Failed, NOT replayUnavailable).
    let finalized = store.get_job(&claimed.id).unwrap();
    assert_eq!(finalized.status, JobStatus::Canceled);
    assert_eq!(finalized.stage, ProgressStage::Canceled);
    assert!(finalized.result.get("replayUnavailable").is_none());
    assert!(
        !staged_attempt_dir.exists(),
        "owned staging must be cleaned up on cancel-barrier conflict"
    );
    assert!(
        recovery.can_claim(),
        "cancel-barrier conflict must not poison MLX recovery"
    );

    // 2. Subsequent Idle worker heartbeat keeps the job Canceled (NEVER flips to Interrupted).
    let hb = store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-standalone".into(),
            status: WorkerStatus::Idle,
            current_job_id: None,
            loaded_models: vec![],
            utilization: None,
            status_reason: None,
        })
        .unwrap();
    assert!(
        hb.interrupted_job.is_none(),
        "idle heartbeat must not interrupt an already-canceled job: {:?}",
        hb.interrupted_job
    );
    assert_eq!(
        store.get_job(&claimed.id).unwrap().status,
        JobStatus::Canceled
    );

    // 3. Negative control: genuinely superseded attempt (409 attempt_superseded with
    // attempt_id_mismatch) or immutable terminal 409 stays a strict no-op (zero POSTs).
    let posts_before_noop = api_state.posts.lock().unwrap().len();
    assert_eq!(
        posts_before_noop, 2,
        "expected exactly Completed (409) + Canceled (200) POSTs"
    );
    for non_cancel_conflict in [
        WorkerError::Api {
            status: reqwest::StatusCode::CONFLICT,
            code: Some("attempt_superseded".into()),
            detail: format!(
                "Progress rejected: attempt for job {} was superseded (attempt_id_mismatch).",
                claimed.id
            ),
        },
        WorkerError::Api {
            status: reqwest::StatusCode::CONFLICT,
            code: None,
            detail: format!(
                "Job {} is already completed; terminal jobs cannot be updated.",
                claimed.id
            ),
        },
    ] {
        handle_job_failure_with(
            &recovery,
            &api,
            &settings,
            &claimed,
            &shutdown,
            "Image upscale failed.",
            non_cancel_conflict,
        )
        .await;
    }
    assert_eq!(
        api_state.posts.lock().unwrap().len(),
        posts_before_noop,
        "non-cancel 409 conflicts must remain strict no-ops"
    );
    assert!(recovery.can_claim());

    server.abort();
}

#[cfg(test)]
#[test]
fn reconcile_oom_guard_result_preserves_process_poisoned_and_attempt_conflict() {
    let gib = 1_u64 << 30;
    let oom = crate::memory_guard::OutOfMemoryFailure::new(
        "mlx",
        90 * gib,
        Some(76 * gib),
        Some(64 * gib),
    );

    // 1. Fatal ProcessPoisoned must never be overwritten by OutOfMemory (even when intercepted).
    let poisoned = reconcile_oom_guard_result(
        Err((
            "Image generation failed.",
            WorkerError::ProcessPoisoned("metal command buffer wedged".to_owned()),
        )),
        oom.clone(),
        true,
    );
    assert!(
        matches!(
            poisoned,
            Err(("Image generation failed.", WorkerError::ProcessPoisoned(ref msg)))
                if msg == "metal command buffer wedged"
        ),
        "ProcessPoisoned must be preserved: {poisoned:?}"
    );

    // 2. 409 attempt conflict must never be overwritten by OutOfMemory.
    let conflict = reconcile_oom_guard_result(
        Err((
            "Image generation failed.",
            WorkerError::Api {
                status: reqwest::StatusCode::CONFLICT,
                code: Some("attempt_superseded".to_owned()),
                detail: "attempt was superseded".to_owned(),
            },
        )),
        oom.clone(),
        true,
    );
    assert!(
        matches!(
            conflict,
            Err((_, ref err)) if crate::generation_lane::staging::is_attempt_conflict(err)
        ),
        "409 attempt conflict must be preserved: {conflict:?}"
    );

    // 3. Cooperative Canceled (or generic engine error) converts to typed OutOfMemory.
    let converted = reconcile_oom_guard_result(
        Err((
            "Image generation failed.",
            WorkerError::Canceled("stopped at eval".to_owned()),
        )),
        oom.clone(),
        false,
    );
    assert!(
        matches!(
            converted,
            Err((msg, WorkerError::OutOfMemory(ref actual)))
                if msg == oom.summary_message() && actual == &oom
        ),
        "cooperative cancel must become OutOfMemory: {converted:?}"
    );

    // 4. Ok(()) becomes OutOfMemory only when a Canceled write was intercepted.
    let intercepted_ok = reconcile_oom_guard_result(Ok(()), oom.clone(), true);
    assert!(matches!(
        intercepted_ok,
        Err((_, WorkerError::OutOfMemory(ref actual))) if actual == &oom
    ));
    let clean_ok = reconcile_oom_guard_result(Ok(()), oom, false);
    assert!(clean_ok.is_ok());
}

#[cfg(test)]
mod minimum_admission_pre_guard_tests {
    use super::*;
    use crate::admission::{
        AdmissionDecision, AdmissionPipeline, AdmissionRefusal, AdmissionRequest,
        AdmissionRouteFamily, BackendBudget, BudgetDomain, CandidateFeature, DomainBudget,
        EvidenceBasis, EvidenceCoverage, ExactReplayPin, MarginPolicy, MemoryBudgetSnapshot,
        MemoryWarning, MemoryWarningPhase, PreGuardDecision, PricingPlan,
    };
    use gen_core::{MemoryCacheState, MemoryPhase, MemoryStrategy, MemoryStrategyParameters};
    use serde_json::json;

    const GIB: u64 = 1024 * 1024 * 1024;

    /// Drive the exact pre-guard -> warning -> source guard -> downloader -> evictor -> handler
    /// sequence with caller-supplied stubs so tests fail immediately if a forbidden stage is
    /// entered after an early refusal.
    #[allow(clippy::too_many_arguments)]
    fn execute_pre_guard_sequence_with_stubs<FGuard, FDownload, FEvict, FHandler>(
        job: &mut JobSnapshot,
        backend: &str,
        visible_devices: u64,
        budget: &dyn BackendBudget,
        mut source_guard: FGuard,
        mut downloader: FDownload,
        mut evictor: FEvict,
        mut handler: FHandler,
    ) -> Result<(), Box<AdmissionRefusal>>
    where
        FGuard: FnMut(&JobSnapshot) -> bool,
        FDownload: FnMut(&JobSnapshot),
        FEvict: FnMut(&JobSnapshot),
        FHandler: FnMut(&JobSnapshot),
    {
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
        match evaluate_worker_pre_guard_minimum_with_budget(
            &job.job_type,
            &job.payload,
            backend,
            visible_devices,
            store,
            budget,
        ) {
            PreGuardDecision::Refuse { refusal, .. } => return Err(Box::new(refusal)),
            PreGuardDecision::Warn { warning, .. } => {
                job.memory_warning = Some(warning);
            }
            PreGuardDecision::Fits { .. } | PreGuardDecision::Abstain { .. } => {}
        }
        let needs_download = source_guard(job);
        if needs_download {
            downloader(job);
        }
        evictor(job);
        handler(job);
        Ok(())
    }

    fn stub_job(job_type: JobType, payload: serde_json::Value) -> JobSnapshot {
        JobSnapshot {
            id: "job-mma1-test".to_owned(),
            job_type,
            status: JobStatus::Running,
            project_id: Some("proj-1".to_owned()),
            project_name: Some("Project".to_owned()),
            payload: payload.as_object().cloned().expect("object payload"),
            result: JsonObject::new(),
            requested_gpu: "mlx".to_owned(),
            assigned_gpu: Some("mlx".to_owned()),
            worker_id: Some("worker-1".to_owned()),
            progress: serde_json::Number::from(0),
            stage: ProgressStage::Preparing,
            message: String::new(),
            error: None,
            eta_seconds: None,
            elapsed_seconds: None,
            attempts: 1,
            source_job_id: None,
            duplicate_of_job_id: None,
            cancel_requested: false,
            created_at: "2026-12-06T00:00:00Z".to_owned(),
            updated_at: "2026-12-06T00:00:00Z".to_owned(),
            started_at: Some("2026-12-06T00:00:00Z".to_owned()),
            completed_at: None,
            canceled_at: None,
            last_heartbeat_at: None,
            peak_gpu_memory_pct: None,
            peak_gpu_load_pct: None,
            backend: Some("mlx".to_owned()),
            title: None,
            memory_warning: None,
            extra: Default::default(),
        }
    }

    #[test]
    fn ac1_iris_training_below_minimum_refuses_before_source_guard_downloader_and_evictor() {
        let mut job = stub_job(
            JobType::LoraTrain,
            json!({
                "dryRun": false,
                "plan": {
                    "target": {
                        "kernel": sceneworks_core::training::iris::IRIS_TRAINING_KERNEL,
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
            }),
        );
        // 32 GiB Mac (24 GiB usable after 8 GiB OS reserve): well below Iris full-1024 MLX floor.
        let budget = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, 32 * GIB, 0, 0, 8 * GIB),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );

        let refusal = execute_pre_guard_sequence_with_stubs(
            &mut job,
            "mlx",
            1,
            &budget,
            |_job| panic!("AC1 violation: source guard must NEVER be called on Iris early refusal"),
            |_job| panic!("AC1 violation: downloader must NEVER be called on Iris early refusal"),
            |_job| panic!("AC1 violation: evictor must NEVER be called on Iris early refusal"),
            |_job| panic!("AC1 violation: handler must NEVER be called on Iris early refusal"),
        )
        .expect_err("undersized Iris training job must be refused before source guard");

        assert_eq!(refusal.model.as_deref(), Some("iris_3b"));
        assert_eq!(refusal.tier.as_deref(), Some("full"));
        assert_eq!(refusal.backend.as_deref(), Some("mlx"));
        assert!(refusal.minimum_bytes.is_some_and(|b| b > 24 * GIB));
        assert_eq!(refusal.budget_bytes, Some(24 * GIB));
        assert_eq!(refusal.basis, Some(EvidenceBasis::Floor));
        assert!(refusal.message.contains("iris_3b"), "{}", refusal.message);
        assert!(refusal.message.contains("full"), "{}", refusal.message);
        assert!(refusal.message.contains("mlx"), "{}", refusal.message);
        assert!(refusal.message.contains("floor"), "{}", refusal.message);
        assert!(job.memory_warning.is_none());
    }

    #[test]
    fn ac2_minimax_h3_image_below_minimum_warns_and_runs_to_todays_decision_point() {
        let mut job = stub_job(
            JobType::ImageGenerate,
            json!({
                "model": "minimax_h3_image",
                "width": 1024,
                "height": 1024,
                "count": 1,
                "variant": "q4"
            }),
        );
        // 1 GiB live budget is strictly below minimax_h3_image MLX q4 optimized minimum (~2.02 GB).
        let budget = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, GIB, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );

        let trace = std::cell::RefCell::new(Vec::new());
        let mut handler_saw_warning: Option<MemoryWarning> = None;
        execute_pre_guard_sequence_with_stubs(
            &mut job,
            "mlx",
            1,
            &budget,
            |_job| {
                trace.borrow_mut().push("source_guard");
                false
            },
            |_job| trace.borrow_mut().push("downloader"),
            |_job| trace.borrow_mut().push("evictor"),
            |job| {
                trace.borrow_mut().push("handler");
                handler_saw_warning = job.memory_warning.clone();
            },
        )
        .expect("minimax_h3_image below minimum must warn and continue to today's decision point");

        assert_eq!(
            trace.into_inner(),
            vec!["source_guard", "evictor", "handler"]
        );
        let warning = handler_saw_warning.expect("warning must be attached to the job record");
        assert_eq!(warning.phase, MemoryWarningPhase::Claim);
        assert_eq!(warning.model.as_deref(), Some("minimax_h3_image"));
        assert_eq!(warning.tier.as_deref(), Some("q4"));
        assert_eq!(warning.backend.as_deref(), Some("mlx"));
        assert_eq!(warning.basis, EvidenceBasis::Measured);
        assert_eq!(warning.budget_bytes, GIB);
        assert!(warning.minimum_bytes > GIB);
        assert!(warning.message.contains("run out of memory"));
        assert!(warning.message.contains("slow the machine"));
    }

    #[test]
    fn ac2_minimax_h3_image_replay_pinned_keeps_todays_pinned_behaviour() {
        let mut job = stub_job(
            JobType::ImageGenerate,
            json!({
                "model": "minimax_h3_image",
                "width": 1024,
                "height": 1024,
                "count": 1,
                "variant": "q4",
                "advanced": {
                    "memoryStrategy": {
                        "rung": "staged_residency"
                    }
                }
            }),
        );
        // Budget below the pinned `staged_residency` rung (15 GiB) and even below optimized (~2.02 GB):
        // pre-guard must NOT early-refuse or rewrite the rung; today's pipeline enforces the pin
        // and returns `replay_unavailable`.
        let budget = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, GIB, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );

        let mut reached_lane_decision = false;
        execute_pre_guard_sequence_with_stubs(
            &mut job,
            "mlx",
            1,
            &budget,
            |_job| false,
            |_job| {},
            |_job| {},
            |job| {
                reached_lane_decision = true;
                // Today's exact-replay pipeline evaluates the pinned rung (`staged_residency`) and
                // refuses with `replay_unavailable` rather than switching to `bounded_transformer_residency`.
                let staged_candidate = CandidateFeature::equivalent(
                    None,
                    MemoryStrategy::StagedResidency,
                    MemoryStrategyParameters::default(),
                    PricingPlan::single_stage(
                        "staged",
                        MemoryPhase::Denoise,
                        BudgetDomain::UnifiedMemory,
                        15 * GIB,
                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                        EvidenceBasis::Measured,
                    ),
                    "staged_residency",
                );
                let opt_candidate = CandidateFeature::equivalent(
                    None,
                    MemoryStrategy::BoundedTransformerResidency,
                    MemoryStrategyParameters::default(),
                    PricingPlan::single_stage(
                        "optimized",
                        MemoryPhase::Denoise,
                        BudgetDomain::UnifiedMemory,
                        512 * 1024 * 1024,
                        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                        EvidenceBasis::Measured,
                    ),
                    "bounded_transformer_residency",
                );
                let request = AdmissionRequest::new(
                    "minimax_h3_image",
                    "mlx",
                    "q4",
                    BudgetDomain::UnifiedMemory,
                    vec![staged_candidate, opt_candidate],
                )
                .with_profile(&sceneworks_core::admission::route_admission_profile(
                    AdmissionRouteFamily::MlxImageRequest,
                ))
                .with_exact_replay(ExactReplayPin::for_strategy(
                    MemoryStrategy::StagedResidency,
                ));
                let decision = AdmissionPipeline::admit_plan(&request, &budget);
                match decision {
                    AdmissionDecision::Refuse(refusal) => {
                        assert_eq!(refusal.reason_code, "replay_unavailable");
                        assert!(refusal.replay_unavailable.is_some());
                    }
                    other => panic!(
                        "replay-pinned minimax_h3_image must keep replay_unavailable, got {other:?}"
                    ),
                }
                assert!(job.memory_warning.is_some());
            },
        )
        .expect("pre-guard must let replay-pinned request reach today's decision point");
        assert!(reached_lane_decision);
    }

    fn iris_training_payload(network_type: &str, resolution: u32) -> serde_json::Value {
        json!({
            "dryRun": false,
            "plan": {
                "target": {
                    "kernel": sceneworks_core::training::iris::IRIS_TRAINING_KERNEL,
                    "baseModel": "iris_3b"
                },
                "config": {
                    "rank": 16,
                    "alpha": 16,
                    "learningRate": 0.0001,
                    "steps": 100,
                    "batchSize": 1,
                    "gradientAccumulation": 1,
                    "resolution": resolution,
                    "saveEvery": 50,
                    "seed": 42,
                    "optimizer": "adamw",
                    "advanced": {
                        "networkType": network_type
                    }
                }
            }
        })
    }

    #[tokio::test]
    async fn multi_gpu_candle_iris_job_on_two_80gib_cards_is_not_refused() {
        let reserve_bytes = crate::admission::budget::candle_vram_reserve_bytes();
        let make_card = |total_gib: u64, free_gib: u64| {
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    total_gib * GIB,
                    free_gib * GIB,
                    0,
                    reserve_bytes,
                ),
                MemoryCacheState::Cold,
            ))
        };
        let two_80_gib = crate::admission::budget::probe_candle_multi_gpu_preflight_snapshot_with(
            "0,1",
            move |id| async move {
                match id.as_str() {
                    "0" | "1" => make_card(80, 78),
                    other => Err(crate::admission::BudgetUnavailable::new(
                        BudgetDomain::DeviceVram,
                        "vram_probe_unavailable",
                        format!("unknown GPU {other}"),
                    )),
                }
            },
        )
        .await
        .expect("multi-GPU 0,1 probe must split comma-separated GPU ids");
        let domain = two_80_gib
            .domain(BudgetDomain::DeviceVram)
            .expect("DeviceVram domain");
        assert_eq!(domain.total_bytes, 80 * GIB);

        // Valid multi-GPU Iris Candle full_ac@1024px job (79 GiB floor) on two 80 GiB cards must
        // NOT be refused — previously passing raw "0,1" returned BudgetUnavailable -> Refuse.
        let mut payload = iris_training_payload("full", 1024)
            .as_object()
            .cloned()
            .unwrap();
        payload["plan"]["config"]["advanced"]["iris"] = json!({
            "activation_checkpointing": "full"
        });
        let budget = crate::admission::image::SnapshotBackendBudget::single(
            "candle",
            Ok(two_80_gib),
            0,
            MarginPolicy::ZERO,
        );
        let decision = evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::LoraTrain,
            &payload,
            "candle",
            2,
            None,
            &budget,
        );
        // Live headroom is 78 GiB (< 79 GiB floor), but total capacity is 80 GiB (>= 79 GiB):
        // IrisTrainingRefusalRuleProvider admits, so pre-guard warns rather than refusing!
        assert!(
            matches!(decision, PreGuardDecision::Warn { .. }),
            "valid multi-GPU 0,1 Iris job on two 80 GiB cards (78 GiB free) must warn, not refuse, got {decision:?}"
        );

        // With 80 GiB free on both 80 GiB cards, the same 79 GiB full_ac@1024px job Fits cleanly.
        let two_80_gib_idle =
            crate::admission::budget::probe_candle_multi_gpu_preflight_snapshot_with(
                "0,1",
                move |id| async move {
                    match id.as_str() {
                        "0" | "1" => make_card(80, 80),
                        other => Err(crate::admission::BudgetUnavailable::new(
                            BudgetDomain::DeviceVram,
                            "vram_probe_unavailable",
                            format!("unknown GPU {other}"),
                        )),
                    }
                },
            )
            .await
            .expect("multi-GPU 0,1 idle probe succeeds");
        let idle_budget = crate::admission::image::SnapshotBackendBudget::single(
            "candle",
            Ok(two_80_gib_idle),
            0,
            MarginPolicy::ZERO,
        );
        let idle_decision = evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::LoraTrain,
            &payload,
            "candle",
            2,
            None,
            &idle_budget,
        );
        assert!(
            matches!(idle_decision, PreGuardDecision::Fits { live_budget_bytes, .. } if live_budget_bytes == 80 * GIB),
            "valid multi-GPU 0,1 Iris job on two idle 80 GiB cards must Fit, got {idle_decision:?}"
        );

        // Heterogeneous pair ("0,1" = 96 GiB + 48 GiB) uses the smallest card (48 GiB), and an
        // unreadable card ("0,7") fails closed just like `iris_training::worker_card_capacity_gb`.
        let heterogeneous =
            crate::admission::budget::probe_candle_multi_gpu_preflight_snapshot_with(
                "0,1",
                move |id| async move {
                    match id.as_str() {
                        "0" => make_card(96, 90),
                        "1" => make_card(48, 40),
                        other => Err(crate::admission::BudgetUnavailable::new(
                            BudgetDomain::DeviceVram,
                            "vram_probe_unavailable",
                            format!("unknown GPU {other}"),
                        )),
                    }
                },
            )
            .await
            .expect("heterogeneous 0,1 probe succeeds");
        let het_domain = heterogeneous
            .domain(BudgetDomain::DeviceVram)
            .expect("DeviceVram domain");
        assert_eq!(het_domain.total_bytes, 48 * GIB);
        assert_eq!(het_domain.free_bytes(), 40 * GIB);

        let missing_card =
            crate::admission::budget::probe_candle_multi_gpu_preflight_snapshot_with(
                "0,7",
                move |id| async move {
                    match id.as_str() {
                        "0" => make_card(80, 80),
                        other => Err(crate::admission::BudgetUnavailable::new(
                            BudgetDomain::DeviceVram,
                            "vram_probe_unavailable",
                            format!("unknown GPU {other}"),
                        )),
                    }
                },
            )
            .await;
        assert!(
            missing_card.is_err(),
            "unreadable card in multi-GPU list must return BudgetUnavailable"
        );
    }

    #[test]
    fn iris_mlx_adapter_256_on_18gib_mac_refuses_before_source_guard() {
        let mut job = stub_job(JobType::LoraTrain, iris_training_payload("lora", 256));
        // Mirror `MlxBackendBudget::total_capacity()` on an 18 GiB Mac: 18 GiB total minus 2 GiB
        // legacy unified reserve (16 GiB raw effective). Iris MLX applies OS_APP_RESERVE_GB (4 GiB)
        // -> 14 GiB usable < 16 GiB floor -> MUST refuse BEFORE source guard!
        let snapshot_18_gib = crate::admission::budget::mlx_live_pre_guard_snapshot_from_readings(
            Some(18 * GIB),
            None,
            Some(18 * GIB),
            0,
            0,
        )
        .expect("18 GiB MLX snapshot");
        let budget = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(snapshot_18_gib),
            0,
            MarginPolicy::ZERO,
        );
        let refusal = execute_pre_guard_sequence_with_stubs(
            &mut job,
            "mlx",
            1,
            &budget,
            |_job| panic!("source guard must NEVER be called for 18 GiB Mac Iris adapter@256px"),
            |_job| panic!("downloader must NEVER be called for 18 GiB Mac Iris adapter@256px"),
            |_job| panic!("evictor must NEVER be called for 18 GiB Mac Iris adapter@256px"),
            |_job| panic!("handler must NEVER be called for 18 GiB Mac Iris adapter@256px"),
        )
        .expect_err("18 GiB Mac running Iris adapter@256px must refuse before source guard");

        assert_eq!(refusal.model.as_deref(), Some("iris_3b"));
        assert_eq!(refusal.tier.as_deref(), Some("adapter"));
        assert_eq!(refusal.backend.as_deref(), Some("mlx"));
        assert_eq!(refusal.minimum_bytes, Some(16 * GIB));
        assert_eq!(refusal.budget_bytes, Some(14 * GIB));
    }

    #[test]
    fn candle_4gib_card_minimax_h3_bf16_emits_claim_warning_with_2gib_reserve() {
        let mut job = stub_job(
            JobType::ImageGenerate,
            json!({
                "model": "minimax_h3_image",
                "width": 1024,
                "height": 1024,
                "count": 1,
                "variant": "bf16"
            }),
        );
        let reserve_bytes = crate::admission::budget::candle_vram_reserve_bytes();
        assert_eq!(reserve_bytes, 2 * GIB);
        // 4 GiB Candle card with 4 GiB free and SW-F352's 2 GiB dedicated-VRAM allocator slack:
        // usable = 2 GiB < minimax_h3_image bf16 minimum (~3.63 GiB) -> must emit Claim warning!
        let budget = crate::admission::image::SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    4 * GIB,
                    4 * GIB,
                    0,
                    reserve_bytes,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        let mut handler_warning: Option<MemoryWarning> = None;
        execute_pre_guard_sequence_with_stubs(
            &mut job,
            "candle",
            1,
            &budget,
            |_job| false,
            |_job| {},
            |_job| {},
            |job| {
                handler_warning = job.memory_warning.clone();
            },
        )
        .expect("minimax_h3_image on 4 GiB Candle card warns and continues (D8)");

        let warning = handler_warning.expect("4 GiB Candle card must emit Claim warning");
        assert_eq!(warning.phase, MemoryWarningPhase::Claim);
        assert_eq!(warning.backend.as_deref(), Some("candle"));
        assert_eq!(warning.budget_bytes, 2 * GIB);
        assert!(warning.minimum_bytes > 2 * GIB && warning.minimum_bytes < 4 * GIB);
    }

    #[tokio::test]
    async fn unrouted_utility_download_and_clip_jobs_skip_budget_probe() {
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
        for job_type in [
            JobType::ModelDownload,
            JobType::ImageAiAnalysis,
            JobType::DatasetAnalysis,
            JobType::CatalogAnalysis,
            JobType::Placeholder,
        ] {
            let decision = evaluate_worker_pre_guard_minimum_with_probe(
                &job_type,
                &JsonObject::new(),
                "candle",
                1,
                store,
                || async {
                    panic!(
                        "unrouted job type {} must NEVER invoke a GPU/memory probe",
                        job_type.as_str()
                    );
                },
            )
            .await;
            assert!(
                matches!(decision, PreGuardDecision::Abstain { .. }),
                "expected Abstain for unrouted job {}, got {decision:?}",
                job_type.as_str()
            );
        }
    }

    #[test]
    fn mlx_live_non_reclaimable_memory_below_minimax_h3_minimum_emits_claim_warning() {
        let mut job = stub_job(
            JobType::ImageGenerate,
            json!({
                "model": "minimax_h3_image",
                "width": 1024,
                "height": 1024,
                "count": 1,
                "variant": "q4"
            }),
        );
        // 36 GiB Mac with 33 GiB active non-reclaimable memory (only 3 GiB live available, 0
        // cached generator residency, 0 MLX allocator cache) -> 3 GiB - 2 GiB reserve = 1 GiB
        // effective live headroom < ~2.02 GB minimax_h3_image MLX q4 minimum -> Claim warning!
        let live_pressured = crate::admission::budget::mlx_live_pre_guard_snapshot_from_readings(
            Some(36 * GIB),
            None,
            Some(3 * GIB),
            0,
            0,
        )
        .expect("live MLX snapshot");
        let budget = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(live_pressured),
            0,
            MarginPolicy::ZERO,
        );
        let mut handler_warning: Option<MemoryWarning> = None;
        execute_pre_guard_sequence_with_stubs(
            &mut job,
            "mlx",
            1,
            &budget,
            |_job| false,
            |_job| {},
            |_job| {},
            |job| {
                handler_warning = job.memory_warning.clone();
            },
        )
        .expect("pressured MLX minimax_h3_image warns and runs (D8)");

        let warning = handler_warning
            .expect("active non-reclaimable memory pushing MLX headroom below minimum must warn");
        assert_eq!(warning.phase, MemoryWarningPhase::Claim);
        assert_eq!(warning.budget_bytes, GIB);
        assert!(warning.minimum_bytes > GIB);

        // Negative control: if 8 GiB of that committed memory is reclaimable cached generator
        // residency, live effective headroom is 3 + 8 - 2 = 9 GiB >= minimum -> Fits (no warning).
        let live_reclaimable = crate::admission::budget::mlx_live_pre_guard_snapshot_from_readings(
            Some(36 * GIB),
            None,
            Some(3 * GIB),
            0,
            8 * GIB,
        )
        .expect("live MLX snapshot with reclaimable cached generator");
        let budget_reclaimable = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(live_reclaimable),
            8 * GIB,
            MarginPolicy::ZERO,
        );
        let decision = evaluate_worker_pre_guard_minimum_with_budget(
            &job.job_type,
            &job.payload,
            "mlx",
            1,
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            &budget_reclaimable,
        );
        assert!(
            matches!(decision, PreGuardDecision::Fits { live_budget_bytes, .. } if live_budget_bytes == 9 * GIB),
            "reclaimable cached generator residency must credit live headroom without eviction, got {decision:?}"
        );
    }

    #[test]
    fn mma6_ac1_and_ac2_worker_pre_guard_for_lora_full_controlnet_and_iris() {
        let store = sceneworks_core::memory_anchor::load_memory_anchors(
            &json!({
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
                        "peakBytes": 16 * GIB,
                        "activationBytesAtAnchor": 2 * GIB,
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
                        "peakBytes": 28 * GIB,
                        "activationBytesAtAnchor": 4 * GIB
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
                        "peakBytes": 30 * GIB,
                        "activationBytesAtAnchor": 4 * GIB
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
                        "peakBytes": 86 * GIB,
                        "activationBytesAtAnchor": 8 * GIB,
                        "repaTeacherBytes": 4 * GIB
                    }
                ]
            })
            .to_string(),
        )
        .expect("training fixture store parses");

        let mk_payload = |kernel: &str, base: &str, resolution: u32, adv: serde_json::Value| {
            json!({
                "dryRun": false,
                "plan": {
                    "target": { "kernel": kernel, "baseModel": base },
                    "config": {
                        "rank": 16,
                        "alpha": 16,
                        "learningRate": 0.0001,
                        "steps": 100,
                        "batchSize": 1,
                        "gradientAccumulation": 1,
                        "resolution": resolution,
                        "saveEvery": 50,
                        "seed": 42,
                        "optimizer": "adamw",
                        "advanced": adv
                    }
                }
            })
            .as_object()
            .cloned()
            .unwrap()
        };

        let reserve_candle = crate::admission::budget::candle_vram_reserve_bytes();

        // AC1: Non-Iris LoRA (z_image_turbo), full fine-tune (sdxl), and ControlNet (krea_control)
        // below their minimum warn and run (never refused).
        let lora_payload = mk_payload(
            "z_image_lora",
            "z_image_turbo",
            512,
            json!({ "networkType": "lora" }),
        );
        let candle_12 = crate::admission::image::SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    12 * GIB,
                    12 * GIB,
                    0,
                    reserve_candle,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        match evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::LoraTrain,
            &lora_payload,
            "candle",
            1,
            Some(&store),
            &candle_12,
        ) {
            PreGuardDecision::Warn { warning, .. } => {
                assert_eq!(warning.phase, MemoryWarningPhase::Claim);
                assert_eq!(warning.minimum_bytes, 16 * GIB);
                assert_eq!(warning.basis, EvidenceBasis::Measured);
            }
            other => panic!("non-Iris LoRA below minimum must warn, got {other:?}"),
        }

        let full_payload = mk_payload("sdxl_lora", "sdxl", 1024, json!({ "networkType": "full" }));
        let mlx_24 = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(
                crate::admission::budget::mlx_live_pre_guard_snapshot_from_readings(
                    Some(24 * GIB),
                    None,
                    Some(24 * GIB),
                    0,
                    0,
                )
                .expect("mlx 24 GiB snapshot"),
            ),
            0,
            MarginPolicy::ZERO,
        );
        match evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::LoraTrain,
            &full_payload,
            "mlx",
            1,
            Some(&store),
            &mlx_24,
        ) {
            PreGuardDecision::Warn { warning, .. } => {
                assert_eq!(warning.phase, MemoryWarningPhase::Claim);
                assert_eq!(warning.minimum_bytes, 28 * GIB);
                assert_eq!(warning.basis, EvidenceBasis::Measured);
            }
            other => panic!("non-Iris full fine-tune below minimum must warn, got {other:?}"),
        }

        let control_payload = mk_payload("krea_control", "krea_2_raw", 1024, json!({}));
        match evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::ControlTraining,
            &control_payload,
            "candle",
            1,
            Some(&store),
            &candle_12,
        ) {
            PreGuardDecision::Warn { warning, .. } => {
                assert_eq!(warning.phase, MemoryWarningPhase::Claim);
                assert_eq!(warning.minimum_bytes, 30 * GIB);
            }
            other => panic!("ControlNet training below minimum must warn, got {other:?}"),
        }

        // AC2: Iris training warns when anchor minimum (86 GiB) exceeds usable budget (80 GiB)
        // while old table (79 GiB) admits on an 82 GiB card, and refuses when old table refuses
        // (including ranks-per-device + REPA teacher).
        let iris_payload = mk_payload(
            sceneworks_core::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b",
            512,
            json!({ "networkType": "full" }),
        );
        let candle_82 = crate::admission::image::SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::from_total_and_free(
                    BudgetDomain::DeviceVram,
                    82 * GIB,
                    82 * GIB,
                    0,
                    reserve_candle,
                ),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        assert!(
            matches!(
                evaluate_worker_pre_guard_minimum_with_budget(
                    &JobType::LoraTrain,
                    &iris_payload,
                    "candle",
                    1,
                    Some(&store),
                    &candle_82,
                ),
                PreGuardDecision::Warn { .. }
            ),
            "Iris anchor above budget while table admits must warn, not refuse"
        );

        let iris_repa_2ranks = mk_payload(
            sceneworks_core::training::iris::IRIS_TRAINING_KERNEL,
            "iris_3b",
            512,
            json!({
                "networkType": "full",
                "iris": {
                    "repa": { "weight": 0.5 },
                    "dist": { "strategy": "ddp", "world": { "world_size": 2, "share_device": true } }
                }
            }),
        );
        assert!(
            matches!(
                evaluate_worker_pre_guard_minimum_with_budget(
                    &JobType::LoraTrain,
                    &iris_repa_2ranks,
                    "candle",
                    1,
                    Some(&store),
                    &candle_82,
                ),
                PreGuardDecision::Refuse { .. }
            ),
            "Iris with 2 ranks sharing 1 device + REPA must refuse before source guard"
        );
    }

    #[test]
    fn ac1_qwen38_describe_refused_by_legacy_rule_refuses_before_source_guard_and_fits_above() {
        use sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER_REPO;

        for (backend, domain, min_gib) in [
            ("mlx", BudgetDomain::UnifiedMemory, 27u64),
            ("candle", BudgetDomain::DeviceVram, 21u64),
        ] {
            let min_bytes = min_gib * GIB;
            let mut job = stub_job(
                JobType::DatasetBatchDescribe,
                json!({
                    "model": QWEN38_27B_DESCRIBER_REPO,
                    "variant": "q4",
                }),
            );
            // minimum - 1: below Qwen3.8's floor -> today's rule refuses BEFORE source guard,
            // downloader, evictor, or handler ever runs!
            let below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min_bytes - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let refusal = execute_pre_guard_sequence_with_stubs(
                &mut job,
                backend,
                1,
                &below,
                |_job| panic!("source guard must NEVER run for unfit Qwen3.8-27B ({backend})"),
                |_job| panic!("downloader must NEVER run for unfit Qwen3.8-27B ({backend})"),
                |_job| panic!("evictor must NEVER run for unfit Qwen3.8-27B ({backend})"),
                |_job| panic!("handler must NEVER run for unfit Qwen3.8-27B ({backend})"),
            )
            .expect_err("Qwen3.8-27B describe below minimum must refuse before source guard");

            assert_eq!(
                refusal.model.as_deref(),
                Some("vision_describe_qwen3_8_27b")
            );
            assert_eq!(refusal.tier.as_deref(), Some("q4"));
            assert_eq!(refusal.backend.as_deref(), Some(backend));
            assert_eq!(refusal.minimum_bytes, Some(min_bytes));
            assert_eq!(refusal.budget_bytes, Some(min_bytes - 1));
            assert_eq!(refusal.basis, Some(EvidenceBasis::Floor));
            assert!(
                refusal.message.contains("Qwen3.8 27B describer")
                    && refusal.message.contains("basis=floor"),
                "{}",
                refusal.message
            );

            // minimum + 1: Fits with no warning.
            let above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min_bytes + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let decision = evaluate_worker_pre_guard_minimum_with_budget(
                &job.job_type,
                &job.payload,
                backend,
                1,
                sceneworks_core::memory_anchor::packaged_memory_anchors(),
                &above,
            );
            assert!(
                matches!(decision, PreGuardDecision::Fits { .. }),
                "Qwen3.8-27B at minimum + 1 ({backend}) must Fit, got {decision:?}"
            );
        }
    }

    #[test]
    fn ac1_rewrite_and_joycaption_below_minimum_run_with_warning_never_refuse() {
        use sceneworks_core::dataset_batch_describe::{JOYCAPTION_REPO, QWEN38_27B_DESCRIBER_REPO};
        use sceneworks_core::memory_anchor::{
            AnchorBackend, AnchorRole, LlmVlmAnchor, LlmVlmAnchorGeometry, LlmVlmArchitectureFacts,
        };

        // 1. Qwen3.8-27B Rewrite job (minimum 27 GiB on MLX, 21 GiB on Candle; no memory refusal today).
        for (backend, domain, min_gib) in [
            ("mlx", BudgetDomain::UnifiedMemory, 27u64),
            ("candle", BudgetDomain::DeviceVram, 21u64),
        ] {
            let min_bytes = min_gib * GIB;
            let mut rewrite_job = stub_job(
                JobType::PromptRefine,
                json!({
                    "task": "rewrite",
                    "model": QWEN38_27B_DESCRIBER_REPO,
                    "variant": "q4",
                    "prompt": "misty pine forest at dawn",
                }),
            );
            let below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min_bytes - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let mut ran_handler = false;
            let mut observed_warning: Option<MemoryWarning> = None;
            execute_pre_guard_sequence_with_stubs(
                &mut rewrite_job,
                backend,
                1,
                &below,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| {
                    ran_handler = true;
                    observed_warning = job.memory_warning.clone();
                },
            )
            .expect("Rewrite below minimum must NEVER refuse (D8 / AC1)");
            assert!(ran_handler, "Rewrite job must continue to handler");
            let warning = observed_warning.expect("Rewrite below minimum must carry Claim warning");
            assert_eq!(warning.phase, MemoryWarningPhase::Claim);
            assert_eq!(warning.minimum_bytes, min_bytes);
            assert_eq!(warning.budget_bytes, min_bytes - 1);

            let above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min_bytes + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let decision = evaluate_worker_pre_guard_minimum_with_budget(
                &rewrite_job.job_type,
                &rewrite_job.payload,
                backend,
                1,
                sceneworks_core::memory_anchor::packaged_memory_anchors(),
                &above,
            );
            assert!(
                matches!(decision, PreGuardDecision::Fits { .. }),
                "Rewrite at minimum + 1 ({backend}) must Fit, got {decision:?}"
            );
        }

        // 2. JoyCaption job with fixture optimized anchor: below minimum -> Warn (never refuses!),
        //    at minimum + 1 -> Fits with no warning.
        let mut store = sceneworks_core::memory_anchor::packaged_memory_anchors()
            .expect("packaged store")
            .clone();
        let joy_peak = 18 * GIB;
        store.llm_vlm_anchors.push(LlmVlmAnchor {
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
            peak_bytes: joy_peak,
            weights_bytes: Some(16 * GIB),
            kv_compression_engaged: false,
            speculative_draft_engaged: false,
            source_capture: None,
        });
        let joy_payload = json!({
            "captioner": "joy_caption",
            "modelNameOrPath": JOYCAPTION_REPO,
        })
        .as_object()
        .cloned()
        .unwrap();

        let joy_below = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, joy_peak - 1, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        match evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::TrainingCaption,
            &joy_payload,
            "mlx",
            1,
            Some(&store),
            &joy_below,
        ) {
            PreGuardDecision::Warn { warning, .. } => {
                assert_eq!(warning.model.as_deref(), Some("joycaption_beta_one"));
                assert_eq!(warning.minimum_bytes, joy_peak);
                assert_eq!(warning.budget_bytes, joy_peak - 1);
                assert_eq!(warning.basis, EvidenceBasis::Measured);
                assert_eq!(warning.phase, MemoryWarningPhase::Claim);
            }
            other => panic!("JoyCaption below minimum must Warn (never refuse), got {other:?}"),
        }

        let joy_above = crate::admission::image::SnapshotBackendBudget::single(
            "mlx",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, joy_peak + 1, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        assert!(matches!(
            evaluate_worker_pre_guard_minimum_with_budget(
                &JobType::TrainingCaption,
                &joy_payload,
                "mlx",
                1,
                Some(&store),
                &joy_above,
            ),
            PreGuardDecision::Fits { .. }
        ));
    }

    #[test]
    fn llm_vlm_lanes_pre_guard_matrix_minimum_plus_one_and_minus_one() {
        use sceneworks_core::dataset_batch_describe::{
            QWEN38_27B_DESCRIBER_REPO, QWEN4_35B_A3B_DESCRIBER_REPO, VISION_CAPTIONER_REPO,
        };
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        // Catalog-only refusing lanes: Qwen4 describe, Qwen4 Prompt-from-image, Loop (all 3 jobs),
        // and Candle SenseNova VQA/Interleave.
        let refusing_cases: Vec<(&str, JobType, Value, &str, BudgetDomain, u64)> = vec![
            (
                "qwen4_describe_mlx",
                JobType::DatasetBatchDescribe,
                json!({ "model": QWEN4_35B_A3B_DESCRIBER_REPO, "variant": "q4" }),
                "mlx",
                BudgetDomain::UnifiedMemory,
                32 * GIB,
            ),
            (
                "qwen4_prompt_from_image_candle",
                JobType::PromptRefine,
                json!({
                    "task": "image_describe",
                    "model": QWEN4_35B_A3B_DESCRIBER_REPO,
                    "variant": "q4",
                    "imagePath": "a.png",
                }),
                "candle",
                BudgetDomain::DeviceVram,
                22 * GIB,
            ),
            (
                "qwen4_prompt_from_image_mixed_case_candle",
                JobType::PromptRefine,
                json!({
                    "task": "Image_Describe",
                    "model": QWEN4_35B_A3B_DESCRIBER_REPO,
                    "variant": "q4",
                    "imagePath": "a.png",
                }),
                "candle",
                BudgetDomain::DeviceVram,
                22 * GIB,
            ),
            (
                "loop_describe_candle",
                JobType::DatasetBatchDescribe,
                json!({ "model": sceneworks_core::loop_utility::MODEL_REPO, "variant": "q4" }),
                "candle",
                BudgetDomain::DeviceVram,
                10 * GIB,
            ),
            (
                "loop_prompt_refine_mlx",
                JobType::PromptRefine,
                json!({
                    "task": "image_describe",
                    "model": sceneworks_core::loop_utility::MODEL_REPO,
                    "variant": "q4",
                    "imagePath": "a.png",
                }),
                "mlx",
                BudgetDomain::UnifiedMemory,
                20 * GIB,
            ),
            (
                "loop_training_caption_candle",
                JobType::TrainingCaption,
                json!({
                    "captioner": sceneworks_core::loop_utility::CAPTIONER,
                    "modelNameOrPath": sceneworks_core::loop_utility::MODEL_REPO,
                    "variant": "q4",
                }),
                "candle",
                BudgetDomain::DeviceVram,
                10 * GIB,
            ),
        ];

        for (label, job_type, payload_val, backend, domain, expected_min) in refusing_cases {
            let payload = payload_val.as_object().cloned().unwrap();
            let below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, expected_min - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type, &payload, backend, 1, store, &below,
                    ),
                    PreGuardDecision::Refuse { .. }
                ),
                "{label}: expected Refuse at minimum - 1"
            );
            let above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, expected_min + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type, &payload, backend, 1, store, &above,
                    ),
                    PreGuardDecision::Fits { .. }
                ),
                "{label}: expected Fits at minimum + 1"
            );
        }

        // SenseNova-U1 VQA & Interleave: Candle refuses below minimum (legacy rule refuses), MLX
        // warns below minimum (legacy MLX SenseNova admits unpriced -> zero new refusals!).
        for job_type in [JobType::ImageVqa, JobType::ImageInterleave] {
            let sn_payload = json!({ "model": "sensenova_u1_8b", "variant": "q4" })
                .as_object()
                .cloned()
                .unwrap();
            let sn_candle_resolved = crate::admission::MinimumRegistry::default_providers()
                .compute(&crate::admission::MinimumLookupContext::new(
                    &job_type,
                    &sn_payload,
                    "candle",
                    store,
                ))
                .resolved()
                .expect("SenseNova Candle q4 min")
                .clone();
            let sn_candle_min = sn_candle_resolved.minimum_bytes;
            let reserve = sn_candle_resolved
                .reserve_rule
                .resolve_reserve_bytes(crate::admission::budget::candle_vram_reserve_bytes());
            let sn_candle_below = crate::admission::image::SnapshotBackendBudget::single(
                "candle",
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(
                        BudgetDomain::DeviceVram,
                        sn_candle_min + reserve - 1,
                        0,
                        0,
                        reserve,
                    ),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type,
                        &sn_payload,
                        "candle",
                        1,
                        store,
                        &sn_candle_below,
                    ),
                    PreGuardDecision::Refuse { .. }
                ),
                "Candle SenseNova {:?} below minimum must Refuse before source guard",
                job_type
            );
            let sn_candle_above = crate::admission::image::SnapshotBackendBudget::single(
                "candle",
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(
                        BudgetDomain::DeviceVram,
                        sn_candle_min + reserve + 1,
                        0,
                        0,
                        reserve,
                    ),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            assert!(matches!(
                evaluate_worker_pre_guard_minimum_with_budget(
                    &job_type,
                    &sn_payload,
                    "candle",
                    1,
                    store,
                    &sn_candle_above,
                ),
                PreGuardDecision::Fits { .. }
            ));

            // Resident-only SenseNova MLX (no measured optimized endpoint and no MLX floor)
            // abstains cleanly (`D3`), whereas a paired optimized SenseNova MLX anchor resolves
            // and Warns below minimum (`D8`).
            let sn_mlx_resident_only = crate::admission::MinimumRegistry::default_providers()
                .compute(&crate::admission::MinimumLookupContext::new(
                    &job_type,
                    &sn_payload,
                    "mlx",
                    store,
                ));
            assert!(
                sn_mlx_resident_only.resolved().is_none(),
                "resident-only SenseNova MLX {:?} without floor must abstain until optimized endpoint lands",
                job_type
            );
            let mut paired_sn_mlx_store = store.expect("packaged store").clone();
            let mut sn_mlx_opt = paired_sn_mlx_store
                .anchors_for_model_quant(&sceneworks_core::memory_anchor::ModelQuantKey::image(
                    "sensenova_u1_8b",
                    sceneworks_core::memory_anchor::AnchorBackend::Mlx,
                    "q4",
                ))
                .resident
                .expect("packaged sensenova_u1_8b:mlx:q4 resident anchor")
                .clone();
            sn_mlx_opt.id = "regime:sensenova_u1_8b:mlx:q4:base:base:optimized:test".to_owned();
            sn_mlx_opt.regime = Some(sceneworks_core::memory_calibration::AnchorRegime::Optimized);
            sn_mlx_opt.anchor_role = Some(sceneworks_core::memory_anchor::AnchorRole::Optimized);
            sn_mlx_opt.measured_regime.attention_chunked = true;
            paired_sn_mlx_store.regime_anchors.push(sn_mlx_opt);

            let sn_mlx_min = crate::admission::MinimumRegistry::default_providers()
                .compute(&crate::admission::MinimumLookupContext::new(
                    &job_type,
                    &sn_payload,
                    "mlx",
                    Some(&paired_sn_mlx_store),
                ))
                .resolved()
                .expect("paired SenseNova MLX q4 min")
                .minimum_bytes;
            let sn_mlx_below = crate::admission::image::SnapshotBackendBudget::single(
                "mlx",
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::UnifiedMemory, sn_mlx_min - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type,
                        &sn_payload,
                        "mlx",
                        1,
                        Some(&paired_sn_mlx_store),
                        &sn_mlx_below,
                    ),
                    PreGuardDecision::Warn { .. }
                ),
                "MLX SenseNova {:?} below minimum must Warn (legacy admits unpriced — D8)",
                job_type
            );
        }

        // Non-refusing LLM/VLM lanes: FilmPlan, H3 prompt expander, VisionCaptioner, Anubis,
        // QwenImageRewrite — ALL warn at minimum - 1 and Fit at minimum + 1 (NEVER refuse!).
        let warning_only_cases: Vec<(&str, JobType, Value, &str, BudgetDomain)> = vec![
            (
                "film_plan_qwen38",
                JobType::PromptRefine,
                json!({
                    "task": "film_plan",
                    "model": QWEN38_27B_DESCRIBER_REPO,
                    "variant": "q4",
                    "prompt": "short sci-fi film plan",
                }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                "h3_prompt_expander",
                JobType::PromptRefine,
                json!({ "task": "minimax_h3_image_expand", "prompt": "neon alleyway" }),
                "candle",
                BudgetDomain::DeviceVram,
            ),
            (
                "vision_captioner_describe",
                JobType::DatasetBatchDescribe,
                json!({ "model": VISION_CAPTIONER_REPO }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                "anubis_prompt_refine",
                JobType::PromptRefine,
                json!({ "task": "rewrite", "prompt": "a quiet cafe" }),
                "candle",
                BudgetDomain::DeviceVram,
            ),
            (
                "qwen_image_rewrite",
                JobType::PromptRefine,
                json!({ "task": "qwen_image_rewrite", "prompt": "sunset harbor" }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
        ];
        for (label, job_type, payload_val, backend, domain) in warning_only_cases {
            let payload = payload_val.as_object().cloned().unwrap();
            let min_bytes = crate::admission::MinimumRegistry::default_providers()
                .compute(&crate::admission::MinimumLookupContext::new(
                    &job_type, &payload, backend, store,
                ))
                .resolved()
                .unwrap_or_else(|| panic!("{label}: expected resolved minimum"))
                .minimum_bytes;
            let below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min_bytes - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type, &payload, backend, 1, store, &below,
                    ),
                    PreGuardDecision::Warn { .. }
                ),
                "{label}: expected Warn (never Refuse) at minimum - 1"
            );
            let above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min_bytes + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type, &payload, backend, 1, store, &above,
                    ),
                    PreGuardDecision::Fits { .. }
                ),
                "{label}: expected Fits at minimum + 1"
            );
        }
    }

    fn mma4_video_fixture_store() -> sceneworks_core::memory_anchor::MemoryAnchorStore {
        use sceneworks_core::memory_anchor::{
            AnchorBackend, AnchorGeometry, AnchorPhaseBytes, AnchorRole, ArchitectureFacts,
            ComponentBytes,
        };
        let mut store = sceneworks_core::memory_anchor::packaged_memory_anchors()
            .expect("packaged store")
            .clone();
        let template = store
            .anchors
            .iter()
            .find(|a| a.geometry.frames > 1)
            .expect("video anchor template")
            .clone();
        let make_anchor = |model_id: &str,
                           family: &str,
                           backend: AnchorBackend,
                           tier: &str,
                           mode: &str,
                           w: u32,
                           h: u32,
                           f: u32,
                           peak: u64| {
            let mut a = template.clone();
            a.id = format!(
                "{model_id}:{}:{tier}:base:base:mma4-fixture:imc-01",
                backend.as_key()
            );
            a.model_quant_id = Some(format!("{model_id}:{}:{tier}", backend.as_key()));
            a.model_id = model_id.to_owned();
            a.model_family = family.to_owned();
            a.route = model_id.to_owned();
            a.provider = model_id.to_owned();
            a.backend = backend;
            a.tier = tier.to_owned();
            a.transformer_variant = None;
            a.decoder = None;
            a.anchor_role = Some(AnchorRole::Optimized);
            a.mode = mode.to_owned();
            a.overlay = None;
            a.reference_count = 0;
            a.underived_reason = None;
            a.geometry = AnchorGeometry {
                width: w,
                height: h,
                frames: f,
                fps: None,
            };
            a.phase_active_peak_bytes = AnchorPhaseBytes {
                conditioning: peak / 2,
                denoise: peak,
                decode: peak * 3 / 4,
            };
            a.phase_allocator_envelope_bytes = Some(a.phase_active_peak_bytes);
            a.overall_allocator_envelope_bytes = peak;
            a.component_bytes = Some(ComponentBytes {
                conditioning: 4_000_000_000,
                transformer: 10_000_000_000,
                decoder: 1_000_000_000,
            });
            a.architecture_facts = Some(ArchitectureFacts {
                attention_heads: Some(32),
                head_dim: Some(128),
                transformer_blocks: Some(40),
                patch_size: Some(2),
                latent_channels: Some(16),
                vae_spatial_scale: Some(8),
                vae_temporal_scale: Some(4),
                activation_dtype_width: Some(2),
            });
            a
        };
        store.anchors.push(make_anchor(
            "wan_2_2",
            "wan-video",
            AnchorBackend::Mlx,
            "q4",
            "text_to_video",
            832,
            480,
            121,
            16 * GIB,
        ));
        store.anchors.push(make_anchor(
            "ltx_2_3",
            "ltx-video",
            AnchorBackend::Mlx,
            "q8",
            "text_to_video",
            768,
            512,
            177,
            22 * GIB,
        ));
        store.anchors.push(make_anchor(
            "wan_2_2_t2v_14b",
            "wan-video",
            AnchorBackend::Candle,
            "q8",
            "text_to_video",
            1280,
            720,
            81,
            24 * GIB,
        ));
        store.anchors.push(make_anchor(
            "minimax_h3",
            "minimax_h3",
            AnchorBackend::Candle,
            "q4",
            "text_to_video",
            1344,
            768,
            124,
            36 * GIB,
        ));
        store.anchors.push(make_anchor(
            "wan_2_2_vace_fun_14b",
            "wan-video",
            AnchorBackend::Candle,
            "bf16",
            "replace_person",
            832,
            480,
            81,
            48 * GIB,
        ));
        store.anchors.push(make_anchor(
            "mochi_1",
            "mochi",
            AnchorBackend::Mlx,
            "q4",
            "text_to_video",
            848,
            480,
            151,
            28 * GIB,
        ));
        store.anchors.push(make_anchor(
            "mochi_1",
            "mochi",
            AnchorBackend::Candle,
            "q4",
            "text_to_video",
            848,
            480,
            151,
            28 * GIB,
        ));
        store.anchors.push(make_anchor(
            "svd",
            "svd",
            AnchorBackend::Mlx,
            "fp16",
            "image_to_video",
            1024,
            576,
            25,
            16 * GIB,
        ));
        store.anchors.push(make_anchor(
            "seedvr2_upscaler",
            "seedvr2",
            AnchorBackend::Mlx,
            "fp16",
            "video_upscale",
            1920,
            1080,
            64,
            14 * GIB,
        ));
        store.anchors.push(make_anchor(
            "seedvr2_upscaler",
            "seedvr2",
            AnchorBackend::Candle,
            "fp16",
            "video_upscale",
            1920,
            1080,
            64,
            14 * GIB,
        ));
        store
    }

    fn single_domain_budget(
        backend: &'static str,
        domain: BudgetDomain,
        total_bytes: u64,
        committed_bytes: u64,
        reserve_bytes: u64,
    ) -> crate::admission::image::SnapshotBackendBudget {
        crate::admission::image::SnapshotBackendBudget::single(
            backend,
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, total_bytes, committed_bytes, 0, reserve_bytes),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        )
    }

    #[test]
    fn mma4_ac1_svd_below_minimum_refuses_before_source_guard_and_admits_above_or_when_legacy_allows(
    ) {
        let mut svd_job = stub_job(
            JobType::VideoGenerate,
            json!({
                "model": "svd",
                "mode": "image_to_video",
                "width": 1024,
                "height": 576,
                "advanced": { "numFrames": 25, "decodeChunkSize": 8, "steps": 25 }
            }),
        );

        // 16 GiB GPU: below SVD's 18 GiB minimum AND refused by today's SVD rule -> refused BEFORE
        // source guard, downloader, evictor, or handler ever runs (AC1).
        let gpu_16gb =
            single_domain_budget("candle", BudgetDomain::DeviceVram, 16 * GIB, 0, 2 * GIB);
        let refusal = execute_pre_guard_sequence_with_stubs(
            &mut svd_job,
            "candle",
            1,
            &gpu_16gb,
            |_job| panic!("AC1 violation: source guard must NEVER run on SVD early refusal"),
            |_job| panic!("AC1 violation: downloader must NEVER run on SVD early refusal"),
            |_job| panic!("AC1 violation: evictor must NEVER run on SVD early refusal"),
            |_job| panic!("AC1 violation: handler must NEVER run on SVD early refusal"),
        )
        .expect_err("16 GiB Candle SVD job must be refused before source guard");

        assert_eq!(refusal.model.as_deref(), Some("svd"));
        assert_eq!(refusal.tier.as_deref(), Some("fp16"));
        assert_eq!(refusal.backend.as_deref(), Some("candle"));
        assert_eq!(refusal.minimum_bytes, Some(18 * GIB));
        assert_eq!(refusal.budget_bytes, Some(16 * GIB));
        assert_eq!(refusal.basis, Some(EvidenceBasis::Floor));
        assert!(refusal.message.contains("model=svd"), "{}", refusal.message);
        assert!(refusal.message.contains("tier=fp16"), "{}", refusal.message);
        assert!(
            refusal.message.contains("backend=candle"),
            "{}",
            refusal.message
        );
        assert!(
            refusal.message.contains("basis=floor"),
            "{}",
            refusal.message
        );

        // 24 GiB GPU busy (12 GiB free -> below 18 GiB minimum, but 24 GiB physical card is
        // ADMITTED by today's SVD rule): D8 mandates Warn, NOT refusal!
        let busy_24gb = single_domain_budget(
            "candle",
            BudgetDomain::DeviceVram,
            24 * GIB,
            12 * GIB,
            2 * GIB,
        );
        let decision = evaluate_worker_pre_guard_minimum_with_budget(
            &svd_job.job_type,
            &svd_job.payload,
            "candle",
            1,
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            &busy_24gb,
        );
        assert!(
            matches!(decision, PreGuardDecision::Warn { .. }),
            "busy 24 GiB card admitted by today's SVD rule must warn, not refuse (D8): {decision:?}"
        );

        // Non-64-aligned SVD payload (1040x580) normalizes to 1024x576 identically to
        // `svd_vram_preflight` (VideoRequest::from_payload): on a busy 24 GiB card, pre-guard
        // MUST emit Warn, never a new refusal (D8/E3).
        let unaligned_svd_payload = json!({
            "model": "svd",
            "mode": "image_to_video",
            "width": 1040,
            "height": 580,
            "numFrames": 25,
            "decodeChunkSize": 8
        })
        .as_object()
        .cloned()
        .unwrap();
        let unaligned_decision = evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::VideoGenerate,
            &unaligned_svd_payload,
            "candle",
            1,
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            &busy_24gb,
        );
        assert!(
            matches!(unaligned_decision, PreGuardDecision::Warn { .. }),
            "1040x580 SVD on busy 24 GiB card must normalize to 1024x576 and Warn, not Refuse: {unaligned_decision:?}"
        );
        let mut unaligned_with_manifest = unaligned_svd_payload.clone();
        unaligned_with_manifest.insert(
            "modelManifestEntry".to_owned(),
            serde_json::Value::Object(
                sceneworks_core::builtin_manifests::builtin_model_entry("svd")
                    .expect("svd builtin manifest")
                    .clone(),
            ),
        );
        let unaligned_manifest_decision = evaluate_worker_pre_guard_minimum_with_budget(
            &JobType::VideoGenerate,
            &unaligned_with_manifest,
            "candle",
            1,
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            &busy_24gb,
        );
        assert!(
            matches!(unaligned_manifest_decision, PreGuardDecision::Warn { .. }),
            "1040x580 SVD with builtin manifest on busy 24 GiB card must Warn, not Refuse: {unaligned_manifest_decision:?}"
        );

        // 1 byte above SVD minimum -> Fits (no warning, no refusal).
        let above_min =
            single_domain_budget("candle", BudgetDomain::DeviceVram, 18 * GIB + 1, 0, 0);
        let fits = evaluate_worker_pre_guard_minimum_with_budget(
            &svd_job.job_type,
            &svd_job.payload,
            "candle",
            1,
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            &above_min,
        );
        assert!(matches!(fits, PreGuardDecision::Fits { .. }), "{fits:?}");

        // MLX SVD (no legacy SVD refusal rule) at minimum - 1 -> Warn, at minimum + 1 -> Fits.
        let fixture = mma4_video_fixture_store();
        let mlx_below =
            single_domain_budget("mlx", BudgetDomain::UnifiedMemory, 16 * GIB - 1, 0, 0);
        let mlx_above =
            single_domain_budget("mlx", BudgetDomain::UnifiedMemory, 16 * GIB + 1, 0, 0);
        assert!(matches!(
            evaluate_worker_pre_guard_minimum_with_budget(
                &svd_job.job_type,
                &svd_job.payload,
                "mlx",
                1,
                Some(&fixture),
                &mlx_below,
            ),
            PreGuardDecision::Warn { .. }
        ));
        assert!(matches!(
            evaluate_worker_pre_guard_minimum_with_budget(
                &svd_job.job_type,
                &svd_job.payload,
                "mlx",
                1,
                Some(&fixture),
                &mlx_above,
            ),
            PreGuardDecision::Fits { .. }
        ));
    }

    #[test]
    fn mma4_ac1_fail_closed_video_families_warn_before_source_guard_at_minus_one_and_fit_at_plus_one(
    ) {
        let fixture = mma4_video_fixture_store();
        let registry = crate::admission::MinimumRegistry::default_providers();

        // H3, SCAIL-2, and VACE-Fun: all three are fail-closed families whose legacy refusal reads
        // weights/loaded contract, so pre-guard warns at minimum - 1 and fits at minimum + 1.
        let cases = [
            (
                "minimax_h3",
                json!({ "model": "minimax_h3", "mode": "text_to_video", "width": 1344, "height": 768, "frames": 124, "variant": "q4" }),
            ),
            (
                "scail2_14b",
                json!({ "model": "scail2_14b", "mode": "animate_character", "width": 832, "height": 480, "frames": 77, "variant": "q4" }),
            ),
            (
                "wan_2_2_vace_fun_14b",
                json!({ "model": "wan_2_2_vace_fun_14b", "mode": "replace_person", "width": 832, "height": 480, "frames": 81, "variant": "bf16" }),
            ),
        ];

        for (label, payload_json) in cases {
            let payload = payload_json.as_object().cloned().unwrap();
            let ctx = crate::admission::MinimumLookupContext::new(
                &JobType::VideoGenerate,
                &payload,
                "candle",
                Some(&fixture),
            );
            let min = registry
                .compute(&ctx)
                .resolved()
                .unwrap_or_else(|| panic!("{label} must resolve a video minimum"))
                .clone();

            let plus_one = single_domain_budget(
                "candle",
                BudgetDomain::DeviceVram,
                min.minimum_bytes + 1,
                0,
                0,
            );
            let minus_one = single_domain_budget(
                "candle",
                BudgetDomain::DeviceVram,
                min.minimum_bytes - 1,
                0,
                0,
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &JobType::VideoGenerate,
                        &payload,
                        "candle",
                        1,
                        Some(&fixture),
                        &plus_one,
                    ),
                    PreGuardDecision::Fits { .. }
                ),
                "{label} at minimum + 1 must Fit"
            );
            match evaluate_worker_pre_guard_minimum_with_budget(
                &JobType::VideoGenerate,
                &payload,
                "candle",
                1,
                Some(&fixture),
                &minus_one,
            ) {
                PreGuardDecision::Warn { warning, .. } => {
                    assert_eq!(warning.phase, MemoryWarningPhase::Claim);
                    assert_eq!(warning.minimum_bytes, min.minimum_bytes);
                    assert_eq!(warning.budget_bytes, min.minimum_bytes - 1);
                }
                other => panic!(
                    "{label} below minimum must Warn before source guard (never refuse pre-guard, AC1): {other:?}"
                ),
            }
        }
    }

    #[test]
    fn mma4_all_video_routes_pre_guard_boundaries_at_plus_one_and_minus_one() {
        let fixture = mma4_video_fixture_store();
        let registry = crate::admission::MinimumRegistry::default_providers();

        let cases: [(&str, JobType, &'static str, BudgetDomain, serde_json::Value); 7] = [
            (
                "wan_2_2_mlx",
                JobType::VideoGenerate,
                "mlx",
                BudgetDomain::UnifiedMemory,
                json!({ "model": "wan_2_2", "mode": "text_to_video", "width": 832, "height": 480, "frames": 121, "variant": "q4" }),
            ),
            (
                "ltx_2_3_mlx",
                JobType::VideoGenerate,
                "mlx",
                BudgetDomain::UnifiedMemory,
                json!({ "model": "ltx_2_3", "mode": "text_to_video", "width": 768, "height": 512, "frames": 177, "variant": "q8" }),
            ),
            (
                "ltx_2_5_mlx",
                JobType::VideoGenerate,
                "mlx",
                BudgetDomain::UnifiedMemory,
                json!({ "model": "ltx_2_5", "mode": "text_to_video", "width": 768, "height": 512, "frames": 145, "variant": "bf16", "advanced": { "transformerVariant": "distilled", "vaeDecoder": "conv" } }),
            ),
            (
                "mochi_mlx",
                JobType::VideoGenerate,
                "mlx",
                BudgetDomain::UnifiedMemory,
                json!({ "model": "mochi_1", "mode": "text_to_video", "width": 848, "height": 480, "frames": 151, "variant": "q4" }),
            ),
            (
                "comfyui_wan_candle",
                JobType::VideoGenerate,
                "candle",
                BudgetDomain::DeviceVram,
                json!({ "model": "external_base_wan_custom", "mode": "text_to_video", "width": 1280, "height": 720, "frames": 81, "variant": "q8", "modelManifestEntry": { "id": "external_base_wan_custom", "family": "wan-video", "sizeBytes": 16_000_000_000u64 } }),
            ),
            (
                "video_upscale_mlx",
                JobType::VideoUpscale,
                "mlx",
                BudgetDomain::UnifiedMemory,
                json!({ "targetWidth": 1920, "targetHeight": 1080, "frames": 64 }),
            ),
            (
                "video_upscale_candle",
                JobType::VideoUpscale,
                "candle",
                BudgetDomain::DeviceVram,
                json!({ "targetWidth": 1920, "targetHeight": 1080, "frames": 64 }),
            ),
        ];

        for (label, job_type, backend, domain, payload_json) in cases {
            let payload = payload_json.as_object().cloned().unwrap();
            let ctx = crate::admission::MinimumLookupContext::new(
                &job_type,
                &payload,
                backend,
                Some(&fixture),
            );
            let min = registry
                .compute(&ctx)
                .resolved()
                .unwrap_or_else(|| panic!("{label} must resolve a video minimum"))
                .clone();

            let plus_one = single_domain_budget(backend, domain, min.minimum_bytes + 1, 0, 0);
            let minus_one = single_domain_budget(backend, domain, min.minimum_bytes - 1, 0, 0);

            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type,
                        &payload,
                        backend,
                        1,
                        Some(&fixture),
                        &plus_one,
                    ),
                    PreGuardDecision::Fits { .. }
                ),
                "{label} at minimum + 1 must Fit"
            );
            assert!(
                matches!(
                    evaluate_worker_pre_guard_minimum_with_budget(
                        &job_type,
                        &payload,
                        backend,
                        1,
                        Some(&fixture),
                        &minus_one,
                    ),
                    PreGuardDecision::Warn { .. }
                ),
                "{label} at minimum - 1 must Warn before source guard (never refuse pre-guard)"
            );
        }
    }

    #[test]
    fn sw7423_ac1_yue_explicit_tier_fits_above_and_refuses_before_source_guard_below() {
        let payload = json!({
            "model": "yue_en_cot",
            "quantTier": "q4",
            "segments": 2,
            "maxNewTokensPerSegment": 3000,
            "prompt": "pop",
            "lyrics": "[verse]\na\n[chorus]\nb"
        });
        let registry = crate::admission::MinimumRegistry::default_providers();
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        for (backend, domain) in [
            ("candle", BudgetDomain::DeviceVram),
            ("mlx", BudgetDomain::UnifiedMemory),
        ] {
            let min = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &JobType::AudioGenerate,
                    payload.as_object().unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("yue minimum")
                .clone();
            assert_eq!(min.model_id, "yue_en_cot");
            assert_eq!(min.tier, "q4");
            assert_eq!(min.domain, domain);

            // minimum + 1 -> Fits with no warning.
            let mut job_fit = stub_job(JobType::AudioGenerate, payload.clone());
            let budget_above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let mut reached = false;
            execute_pre_guard_sequence_with_stubs(
                &mut job_fit,
                backend,
                1,
                &budget_above,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| {
                    reached = true;
                    assert!(job.memory_warning.is_none());
                },
            )
            .expect("YuE at minimum + 1 must fit");
            assert!(reached);

            // minimum - 1 -> Refuses BEFORE source guard, downloader, and evictor!
            let mut job_under = stub_job(JobType::AudioGenerate, payload.clone());
            let budget_below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let refusal = execute_pre_guard_sequence_with_stubs(
                &mut job_under,
                backend,
                1,
                &budget_below,
                |_job| panic!("AC1 violation: source guard must NOT run on YuE early refusal"),
                |_job| panic!("AC1 violation: downloader must NOT run on YuE early refusal"),
                |_job| panic!("AC1 violation: evictor must NOT run on YuE early refusal"),
                |_job| panic!("AC1 violation: handler must NOT run on YuE early refusal"),
            )
            .expect_err(
                "YuE with explicit quantTier below minimum must refuse before source guard",
            );
            assert_eq!(refusal.model.as_deref(), Some("yue_en_cot"));
            assert_eq!(refusal.tier.as_deref(), Some("q4"));
            assert_eq!(refusal.backend.as_deref(), Some(backend));
            assert_eq!(refusal.minimum_bytes, Some(min.minimum_bytes));
            assert_eq!(refusal.budget_bytes, Some(min.minimum_bytes - 1));
            assert_eq!(refusal.basis, Some(EvidenceBasis::Floor));
        }
    }

    #[test]
    fn sw7423_ac1_yue_omitted_tier_warns_before_source_guard_and_defers_to_lane() {
        // Without `quantTier`, `resolve_audio_tier` reads installed tiers on disk -> DeferredToLane.
        let payload = json!({
            "model": "yue_en_cot",
            "segments": 2,
            "maxNewTokensPerSegment": 3000,
            "prompt": "pop",
            "lyrics": "[verse]\na\n[chorus]\nb"
        });
        let mut job = stub_job(JobType::AudioGenerate, payload);
        let budget_below = crate::admission::image::SnapshotBackendBudget::single(
            "candle",
            Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::DeviceVram, GIB, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            0,
            MarginPolicy::ZERO,
        );
        let mut handler_warning: Option<MemoryWarning> = None;
        execute_pre_guard_sequence_with_stubs(
            &mut job,
            "candle",
            1,
            &budget_below,
            |_job| false,
            |_job| {},
            |_job| {},
            |job| {
                handler_warning = job.memory_warning.clone();
            },
        )
        .expect("YuE with omitted quantTier must warn and defer to resolve_audio_tier");
        let warning = handler_warning.expect("must carry warning");
        assert_eq!(warning.phase, MemoryWarningPhase::Claim);
        assert_eq!(warning.model.as_deref(), Some("yue_en_cot"));
    }

    #[test]
    fn sw7423_ac1_yue2_catalog_only_fits_above_and_refuses_before_source_guard_below() {
        let payload = json!({
            "model": "yue2",
            "yue2": {
                "kind": "create",
                "tier": "q4",
                "planning": "off",
                "cfgScale": 1.0,
                "lyrics": "[verse]\nhello world",
                "semanticSampling": { "maxTokens": 4000 }
            }
        });
        let registry = crate::admission::MinimumRegistry::default_providers();
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        for (backend, domain) in [
            ("candle", BudgetDomain::DeviceVram),
            ("mlx", BudgetDomain::UnifiedMemory),
        ] {
            let min = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &JobType::AudioGenerate,
                    payload.as_object().unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("yue2 minimum")
                .clone();

            // minimum + 1 -> Fits with no warning.
            let mut job_fit = stub_job(JobType::AudioGenerate, payload.clone());
            let budget_above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            execute_pre_guard_sequence_with_stubs(
                &mut job_fit,
                backend,
                1,
                &budget_above,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| assert!(job.memory_warning.is_none()),
            )
            .expect("YuE2 at minimum + 1 must fit");

            // minimum - 1 -> Refuses BEFORE source guard, downloader, and evictor!
            let mut job_under = stub_job(JobType::AudioGenerate, payload.clone());
            let budget_below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let refusal = execute_pre_guard_sequence_with_stubs(
                &mut job_under,
                backend,
                1,
                &budget_below,
                |_job| panic!("AC1 violation: source guard must NOT run on YuE2 early refusal"),
                |_job| panic!("AC1 violation: downloader must NOT run on YuE2 early refusal"),
                |_job| panic!("AC1 violation: evictor must NOT run on YuE2 early refusal"),
                |_job| panic!("AC1 violation: handler must NOT run on YuE2 early refusal"),
            )
            .expect_err("YuE2 catalog-only job below minimum must refuse before source guard");
            assert_eq!(refusal.model.as_deref(), Some("yue2"));
            assert_eq!(refusal.tier.as_deref(), Some("q4"));
            assert_eq!(refusal.backend.as_deref(), Some(backend));
            assert_eq!(refusal.minimum_bytes, Some(min.minimum_bytes));
            assert_eq!(refusal.budget_bytes, Some(min.minimum_bytes - 1));
        }
    }

    #[test]
    fn sw7423_ac1_yue2_transcription_and_refmod_fit_above_and_warn_before_source_guard_below() {
        let registry = crate::admission::MinimumRegistry::default_providers();
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        let cases: Vec<(JobType, serde_json::Value, &str, BudgetDomain)> = vec![
            (
                JobType::AudioGenerate,
                json!({
                    "model": "yue2",
                    "yue2": {
                        "kind": "transcribe",
                        "sourceAudioAssetId": "asset-rec-1",
                        "transcription": { "maxSeconds": 120.0 }
                    }
                }),
                "candle",
                BudgetDomain::HostRam,
            ),
            (
                JobType::AudioGenerate,
                json!({
                    "model": "yue2",
                    "yue2": {
                        "kind": "transcribe",
                        "sourceAudioAssetId": "asset-rec-1",
                        "transcription": { "maxSeconds": 120.0 }
                    }
                }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                JobType::RefModCreate,
                json!({ "projectId": "p1", "refModId": "rm-1" }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                JobType::RefModBatchCreate,
                json!({ "projectId": "p1", "items": [] }),
                "candle",
                BudgetDomain::DeviceVram,
            ),
        ];

        for (job_type, payload, backend, domain) in cases {
            let min = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &job_type,
                    payload.as_object().unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("resolved minimum")
                .clone();
            assert_eq!(min.domain, domain);

            // minimum + 1 -> Fits with no warning.
            let mut job_fit = stub_job(job_type.clone(), payload.clone());
            let budget_above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            execute_pre_guard_sequence_with_stubs(
                &mut job_fit,
                backend,
                1,
                &budget_above,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| assert!(job.memory_warning.is_none()),
            )
            .expect("must fit at minimum + 1");

            // minimum - 1 -> Warns before source guard (refusal stays at today's file/media point).
            let mut job_under = stub_job(job_type.clone(), payload.clone());
            let budget_below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let mut warning_seen: Option<MemoryWarning> = None;
            execute_pre_guard_sequence_with_stubs(
                &mut job_under,
                backend,
                1,
                &budget_below,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| warning_seen = job.memory_warning.clone(),
            )
            .expect("deferred lane must warn rather than refuse before source guard");
            let warning = warning_seen.expect("must carry claim warning");
            assert_eq!(warning.phase, MemoryWarningPhase::Claim);
            assert_eq!(warning.minimum_bytes, min.minimum_bytes);
            assert_eq!(warning.budget_bytes, min.minimum_bytes - 1);
        }
    }

    #[test]
    fn sw7423_ac1_sam3_dataset_upscale_and_model_convert_fit_above_and_warn_without_refusal_below()
    {
        let registry = crate::admission::MinimumRegistry::default_providers();
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        let cases: Vec<(JobType, serde_json::Value, &str, BudgetDomain)> = vec![
            (
                JobType::ImageSegment,
                json!({ "sourceAssetId": "a1", "box": [0, 0, 100, 100] }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                JobType::DatasetSubjectMask,
                json!({ "datasetId": "ds1" }),
                "candle",
                BudgetDomain::DeviceVram,
            ),
            (
                JobType::DatasetUpscale,
                json!({ "datasetId": "ds1", "factor": 4 }),
                "candle",
                BudgetDomain::DeviceVram,
            ),
            (
                JobType::ModelConvert,
                json!({
                    "modelId": "ltx_2_3_eros",
                    "sourceRepo": "TenStrip/LTX2.3-10Eros",
                    "outputDir": "ltx_2_3_eros",
                    "converter": "ltx_video",
                    "quantizeBits": 4
                }),
                "mlx",
                BudgetDomain::HostRam,
            ),
            (
                JobType::ModelConvert,
                json!({
                    "modelId": "flux2_klein_9b_true_v2",
                    "sourceRepo": "wikeeyang/flux2",
                    "outputDir": "flux2",
                    "converter": "flux2_klein_diffusers"
                }),
                "candle",
                BudgetDomain::HostRam,
            ),
        ];

        for (job_type, payload, backend, domain) in cases {
            let min = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &job_type,
                    payload.as_object().unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("resolved minimum")
                .clone();
            assert_eq!(min.domain, domain);

            // Pre-guard at minimum + 1 -> Fits with no warning.
            let mut job_fit = stub_job(job_type.clone(), payload.clone());
            let budget_above = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes + 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            execute_pre_guard_sequence_with_stubs(
                &mut job_fit,
                backend,
                1,
                &budget_above,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| assert!(job.memory_warning.is_none()),
            )
            .expect("must fit at minimum + 1");

            // Pre-guard at minimum - 1 -> Warns (NEVER refuses — zero new refusals per E5).
            let mut job_under = stub_job(job_type.clone(), payload.clone());
            let budget_below = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, min.minimum_bytes - 1, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let mut warning_seen: Option<MemoryWarning> = None;
            execute_pre_guard_sequence_with_stubs(
                &mut job_under,
                backend,
                1,
                &budget_below,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| warning_seen = job.memory_warning.clone(),
            )
            .expect("no-legacy-refusal lane must warn and continue below minimum");
            let warning = warning_seen.expect("must carry claim warning");
            assert_eq!(warning.phase, MemoryWarningPhase::Claim);
            assert_eq!(warning.domain, domain.into());
            assert_eq!(warning.minimum_bytes, min.minimum_bytes);
            assert_eq!(warning.budget_bytes, min.minimum_bytes - 1);

            // Handler AdmissionPipeline routing: admits at minimum + 1, warns (never refuses) at minimum - 1.
            let backend_static: &'static str = if backend == "mlx" { "mlx" } else { "candle" };
            let (above_out, below_out) = match job_type {
                JobType::ImageSegment | JobType::DatasetSubjectMask => (
                    crate::admission::utility::admit_sam3_segmentation(
                        backend_static,
                        &min.tier,
                        min.minimum_bytes,
                        min.basis,
                        Some(min.minimum_bytes + 1),
                    ),
                    crate::admission::utility::admit_sam3_segmentation(
                        backend_static,
                        &min.tier,
                        min.minimum_bytes,
                        min.basis,
                        Some(min.minimum_bytes - 1),
                    ),
                ),
                JobType::DatasetUpscale => (
                    crate::admission::utility::admit_dataset_upscale(
                        backend_static,
                        4,
                        min.minimum_bytes,
                        min.basis,
                        Some(min.minimum_bytes + 1),
                    ),
                    crate::admission::utility::admit_dataset_upscale(
                        backend_static,
                        4,
                        min.minimum_bytes,
                        min.basis,
                        Some(min.minimum_bytes - 1),
                    ),
                ),
                JobType::ModelConvert => (
                    crate::admission::utility::admit_model_convert(
                        &min.model_id,
                        backend_static,
                        &min.tier,
                        min.minimum_bytes,
                        min.basis,
                        Some(min.minimum_bytes + 1),
                    ),
                    crate::admission::utility::admit_model_convert(
                        &min.model_id,
                        backend_static,
                        &min.tier,
                        min.minimum_bytes,
                        min.basis,
                        Some(min.minimum_bytes - 1),
                    ),
                ),
                _ => unreachable!(),
            };
            assert!(
                above_out.warning().is_none(),
                "handler must admit above minimum"
            );
            let handler_warn = below_out
                .warning()
                .expect("handler must admit with warning below minimum (never refuse)");
            assert_eq!(handler_warn.phase, MemoryWarningPhase::Run);
            assert_eq!(handler_warn.minimum_bytes, min.minimum_bytes);
            assert_eq!(handler_warn.budget_bytes, min.minimum_bytes - 1);
        }
    }

    #[test]
    fn sw7423_model_convert_domain_aware_pre_guard_probes_host_ram_not_gpu() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        let payload = json!({
            "modelId": "ltx_2_3_eros",
            "converter": "ltx_video",
            "quantizeBits": 4
        })
        .as_object()
        .cloned()
        .unwrap();
        let probed_domain = std::sync::Arc::new(std::sync::Mutex::new(None));
        let probed_clone = probed_domain.clone();
        let decision = rt.block_on(evaluate_worker_pre_guard_minimum_with_domain_probe(
            &JobType::ModelConvert,
            &payload,
            "candle",
            1,
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            move |domain| async move {
                *probed_clone.lock().unwrap() = Some(domain);
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::HostRam, 16 * GIB, 0, 0, 0),
                    MemoryCacheState::Cold,
                ))
            },
        ));
        assert_eq!(*probed_domain.lock().unwrap(), Some(BudgetDomain::HostRam));
        assert!(matches!(decision, PreGuardDecision::Warn { .. }));
    }

    #[test]
    fn sw7423_e6_d4_yue2_selects_optimized_controls_at_measured_minimum() {
        use crate::yue2_admission::{
            self, Yue2Admission, Yue2ArMode, Yue2Backend, Yue2Budget, Yue2Controls, Yue2Pins,
            Yue2Planning, Yue2Precision, Yue2Shape, Yue2Tier, Yue2Work,
        };
        let shape = Yue2Shape {
            tier: Yue2Tier::Q4,
            precision: Yue2Precision::Default,
            ar: Yue2ArMode::Native,
            text_tokens: 512,
            work: Yue2Work::Generate {
                planning: Yue2Planning::Off,
                semantic_max_tokens: 4000,
                cfg: false,
            },
            decoder_bytes: 530_546_498,
            transcription_secs: None,
            transcriber_bytes: 0,
            pins: Yue2Pins::default(),
        };
        // Live CUDA budget of 6 GiB total / 6 GiB free (4 GiB usable after 2 GiB reserve):
        // below the legacy analytic estimate (~5+ GiB), but 1 byte above a measured optimized
        // anchor of 4 GiB - 1 byte -> D4 + E6 admits with optimized controls!
        let measured_min = 4 * GIB - 1;
        let budget = Yue2Budget::Dedicated {
            free_bytes: 6 * GIB,
            total_bytes: 6 * GIB,
            reclaimable_bytes: 0,
            host_available_bytes: None,
            gpu_id: "0".to_owned(),
            compute_cap: None,
        };
        assert!(matches!(
            yue2_admission::decide("yue2", &shape, Some(&budget), 0),
            Yue2Admission::Refuse(_)
        ));
        match yue2_admission::decide_with_minimum(
            "yue2",
            &shape,
            Some(&budget),
            0,
            Some(measured_min),
        ) {
            Yue2Admission::Admit(est) => {
                assert_eq!(
                    est.controls,
                    Yue2Controls::optimized(Yue2Backend::Cuda, Yue2Pins::default()),
                    "E6: admission at measured minimum must select the cell's optimized composition"
                );
                assert!(est.controls.offload_ar);
                assert_eq!(est.controls.decode_core_frames, 1);
            }
            other => {
                panic!("expected Admit in optimized composition at measured minimum, got {other:?}")
            }
        }
    }

    #[test]
    fn sw7423_yue2_default_create_uses_cfg_false_with_zero_pre_guard_refusal_between_kv_budgets() {
        // Default YuE2 `create` (`planning` omitted -> Full, `cfgScale` omitted -> 1.0) must set
        // `cfg = false` (1 KV branch), mirroring `yue2_admission::shape_of`. A live budget strictly
        // between the 1-branch and 2-branch KV budgets must NOT refuse before the source guard.
        let default_payload = json!({
            "model": "yue2",
            "yue2": {
                "kind": "create",
                "tier": "q4",
                "lyrics": "[verse]\nhello world",
                "semanticSampling": { "maxTokens": 12000 }
            }
        });
        let two_branch_payload = json!({
            "model": "yue2",
            "yue2": {
                "kind": "create",
                "tier": "q4",
                "cfgScale": 1.5,
                "lyrics": "[verse]\nhello world",
                "semanticSampling": { "maxTokens": 12000 }
            }
        });
        let planning_off_payload = json!({
            "model": "yue2",
            "yue2": {
                "kind": "create",
                "tier": "q4",
                "planning": "off",
                "lyrics": "[verse]\nhello world",
                "semanticSampling": { "maxTokens": 12000 }
            }
        });
        let registry = crate::admission::MinimumRegistry::default_providers();
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        for (backend, domain) in [
            ("candle", BudgetDomain::DeviceVram),
            ("mlx", BudgetDomain::UnifiedMemory),
        ] {
            let min_1_branch = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &JobType::AudioGenerate,
                    default_payload.as_object().unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("default create minimum")
                .clone();
            let min_2_branch = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &JobType::AudioGenerate,
                    two_branch_payload.as_object().unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("2-branch create minimum")
                .clone();
            let min_planning_off = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &JobType::AudioGenerate,
                    planning_off_payload.as_object().unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("planning-off default cfg minimum")
                .clone();
            assert!(
                min_1_branch.minimum_bytes < min_2_branch.minimum_bytes,
                "{backend}: default create (cfg=false, 1 branch = {}) must be strictly smaller than cfg=true (2 branches = {})",
                min_1_branch.minimum_bytes,
                min_2_branch.minimum_bytes,
            );
            // When planning is explicitly `off` without cover and `cfgScale` is omitted, default
            // guidance is 1.01 (`cfg = true`, 2 KV branches), strictly above 1-branch `planning: off, cfgScale: 1.0`.
            let planning_off_no_cfg = registry
                .compute(&crate::admission::MinimumLookupContext::new(
                    &JobType::AudioGenerate,
                    json!({
                        "model": "yue2",
                        "yue2": {
                            "kind": "create",
                            "tier": "q4",
                            "planning": "off",
                            "cfgScale": 1.0,
                            "lyrics": "[verse]\nhello world",
                            "semanticSampling": { "maxTokens": 12000 }
                        }
                    })
                    .as_object()
                    .unwrap(),
                    backend,
                    store,
                ))
                .resolved()
                .expect("planning-off cfg=1.0 minimum")
                .clone();
            assert!(
                min_planning_off.minimum_bytes > planning_off_no_cfg.minimum_bytes,
                "{backend}: planning=off with omitted cfgScale must default to cfg=true (1.01)"
            );

            // Live budget strictly between the 1-branch and 2-branch KV budgets:
            let mid_budget_bytes = min_1_branch.minimum_bytes
                + (min_2_branch.minimum_bytes - min_1_branch.minimum_bytes) / 2;
            assert!(mid_budget_bytes > min_1_branch.minimum_bytes);
            assert!(mid_budget_bytes < min_2_branch.minimum_bytes);

            let mut job_default = stub_job(JobType::AudioGenerate, default_payload.clone());
            let budget_mid = crate::admission::image::SnapshotBackendBudget::single(
                backend,
                Ok(MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(domain, mid_budget_bytes, 0, 0, 0),
                    MemoryCacheState::Cold,
                )),
                0,
                MarginPolicy::ZERO,
            );
            let mut handler_ran = false;
            execute_pre_guard_sequence_with_stubs(
                &mut job_default,
                backend,
                1,
                &budget_mid,
                |_job| false,
                |_job| {},
                |_job| {},
                |job| {
                    handler_ran = true;
                    assert!(
                        job.memory_warning.is_none(),
                        "{backend}: default create between 1-branch and 2-branch budgets must fit without warning"
                    );
                },
            )
            .expect("default YuE2 create between 1-branch and 2-branch KV budgets must NOT refuse before source guard");
            assert!(handler_ran);
        }
    }
}

/// SW-7505: a memory-admission refusal fails the job with its own message and records
/// `result.admissionRefusal` (keeping the job's earlier result); an admission error that is not a
/// memory refusal fails the job without it.
#[cfg(test)]
#[tokio::test]
async fn memory_admission_refusal_records_admission_refusal_and_other_errors_do_not() {
    let (base_url, posts) = crate::tests::spawn_no_user_cancel_capture_stub().await;
    let mut settings = crate::tests::test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(json!({
        "id": "job-admission-refused", "type": "image_generate", "status": "running",
        "projectId": null, "projectName": null, "payload": {}, "result": {"seed": 7},
        "requestedGpu": "auto", "assignedGpu": null, "workerId": "test-worker",
        "progress": 0.1, "stage": "running", "message": "running", "error": null,
        "etaSeconds": null, "elapsedSeconds": null, "attempts": 1, "sourceJobId": null,
        "duplicateOfJobId": null, "cancelRequested": false,
        "createdAt": "2026-12-10T00:00:00Z", "updatedAt": "2026-12-10T00:00:00Z",
        "startedAt": null, "completedAt": null, "canceledAt": null, "lastHeartbeatAt": null
    }))
    .expect("job snapshot deserializes");
    let recovery = mlx_worker_recovery::MlxWorkerRecovery::new();
    let shutdown = gen_core::CancelFlag::new();
    let message = "flux_2_dev needs ~48 GB of unified memory but this machine has ~32 GB.";

    for error in [
        crate::admission::memory_refusal_gb(
            crate::admission::BudgetDomain::UnifiedMemory,
            "weights_residency",
            48.0,
            32.0,
            message,
        ),
        WorkerError::InvalidPayload("SenseNova-U1 MLX admission was not prepared".to_owned()),
    ] {
        handle_job_failure_with(
            &recovery,
            &api,
            &settings,
            &job,
            &shutdown,
            "Image generation failed.",
            error,
        )
        .await;
    }

    let posts = posts.lock().expect("posts lock");
    assert_eq!(posts.len(), 2, "one terminal write per failure: {posts:?}");
    assert_eq!(posts[0]["status"], "failed");
    assert_eq!(posts[0]["error"], message);
    assert!(
        posts[0]["result"].get("seed").is_none(),
        "the claim-time result is not re-posted; the store keeps the stored keys"
    );
    assert_eq!(
        posts[0]["result"]["admissionRefusal"],
        json!({
            "reasonCode": "insufficient_memory",
            "domain": "unified_memory",
            "neededBytes": 48_u64 << 30,
            "availableBytes": 32_u64 << 30,
        })
    );
    assert_eq!(posts[1]["status"], "failed");
    assert!(
        posts[1]["result"].get("admissionRefusal").is_none(),
        "a non-memory admission error carries no admissionRefusal: {}",
        posts[1]
    );
    assert!(recovery.can_claim(), "a refusal never poisons the worker");
}

/// Codex PR #3665 P1 finding (`#4891474655`): on a dual-32-GiB Candle host, Qwen3.8-27B BF16
/// supports TP=2 with a 30 GiB per-GPU floor (`resolve_candle_bf16_tp2_admission`) even though a
/// single 32 GiB card cannot hold the ~60 GiB single-GPU BF16 floor. The pre-guard must preserve
/// both automatic (`gpu_id = "0"`) and explicit (`gpu_id = "0,1"`) TP=2 admission while still
/// refusing single-32-GiB, dual-24-GiB, and asymmetric 32+16-GiB hosts before touching model files.
#[test]
fn candle_bf16_tp2_dual_32gib_describer_is_not_refused_by_pre_guard() {
    use gen_core::MemoryCacheState;
    use sceneworks_core::admission::{
        BudgetDomain, DomainBudget, MemoryBudgetSnapshot, PreGuardDecision,
    };
    use sceneworks_core::dataset_batch_describe::{
        QWEN38_27B_DESCRIBER_MODEL_ID, QWEN38_27B_DESCRIBER_REPO,
    };

    const GIB: u64 = 1024 * 1024 * 1024;
    let payload: JsonObject = json!({
        "model": QWEN38_27B_DESCRIBER_REPO,
        "variant": "bf16",
        "modelManifestEntry": {
            "id": QWEN38_27B_DESCRIBER_MODEL_ID,
            "candle": {
                "minMemoryGbByTier": {
                    "q4": 20.0,
                    "q8": 34.0,
                    "bf16": 60.0
                }
            }
        }
    })
    .as_object()
    .cloned()
    .unwrap();
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    let snap_for_gib = |gib: u64| {
        Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, gib * GIB, GIB, 0, 2 * GIB),
            MemoryCacheState::Cold,
        ))
    };

    // 1. Automatic TP=2 (gpu_id = "0" -> base_visible_devices = 1) on dual 32 GiB GPUs:
    //    pair satisfies 30 GiB per-GPU floor -> promoted to 2 -> pre-guard defers (Warn, not Refuse).
    let auto_tp2_devices = resolve_pre_guard_visible_devices_for_describer_tp2(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        1,
        Some([32.0, 32.0]),
    );
    assert_eq!(auto_tp2_devices, 2);
    let auto_decision = rt.block_on(evaluate_worker_pre_guard_minimum_with_domain_probe(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        auto_tp2_devices,
        store,
        |_| async { snap_for_gib(32) },
    ));
    assert!(
        matches!(auto_decision, PreGuardDecision::Warn { .. }),
        "dual-32-GiB automatic TP=2 Qwen3.8-27B BF16 must not be refused pre-guard: {auto_decision:?}"
    );

    // 2. Explicit TP=2 (gpu_id = "0,1" -> base_visible_devices = 2) on dual 32 GiB GPUs:
    let explicit_tp2_devices = resolve_pre_guard_visible_devices_for_describer_tp2(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        2,
        Some([32.0, 32.0]),
    );
    assert_eq!(explicit_tp2_devices, 2);
    let explicit_decision = rt.block_on(evaluate_worker_pre_guard_minimum_with_domain_probe(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        explicit_tp2_devices,
        store,
        |_| async { snap_for_gib(32) },
    ));
    assert!(
        matches!(explicit_decision, PreGuardDecision::Warn { .. }),
        "dual-32-GiB explicit TP=2 Qwen3.8-27B BF16 must not be refused pre-guard: {explicit_decision:?}"
    );

    // 3. Single 32 GiB GPU (pair_total_gb = None) must still refuse pre-guard before downloads.
    let single_32_devices = resolve_pre_guard_visible_devices_for_describer_tp2(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        1,
        None,
    );
    assert_eq!(single_32_devices, 1);
    let single_decision = rt.block_on(evaluate_worker_pre_guard_minimum_with_domain_probe(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        single_32_devices,
        store,
        |_| async { snap_for_gib(32) },
    ));
    assert!(
        matches!(single_decision, PreGuardDecision::Refuse { .. }),
        "single-32-GiB Qwen3.8-27B BF16 must still refuse pre-guard: {single_decision:?}"
    );

    // 4. Dual 24 GiB GPUs (24 < 30 GiB TP=2 per-GPU floor) must still refuse pre-guard.
    let dual_24_devices = resolve_pre_guard_visible_devices_for_describer_tp2(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        2,
        Some([24.0, 24.0]),
    );
    assert_eq!(dual_24_devices, 1);
    let dual_24_decision = rt.block_on(evaluate_worker_pre_guard_minimum_with_domain_probe(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        dual_24_devices,
        store,
        |_| async { snap_for_gib(24) },
    ));
    assert!(
        matches!(dual_24_decision, PreGuardDecision::Refuse { .. }),
        "dual-24-GiB Qwen3.8-27B BF16 cannot satisfy 30 GiB TP=2 floor and must refuse pre-guard: {dual_24_decision:?}"
    );

    // 5. Asymmetric 32 GiB + 16 GiB host (min = 16 < 30 GiB) must still refuse pre-guard.
    let asym_devices = resolve_pre_guard_visible_devices_for_describer_tp2(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        2,
        Some([32.0, 16.0]),
    );
    assert_eq!(asym_devices, 1);
    let asym_decision = rt.block_on(evaluate_worker_pre_guard_minimum_with_domain_probe(
        &JobType::DatasetBatchDescribe,
        &payload,
        "candle",
        asym_devices,
        store,
        |_| async { snap_for_gib(32) },
    ));
    assert!(
        matches!(asym_decision, PreGuardDecision::Refuse { .. }),
        "asymmetric 32+16 GiB Qwen3.8-27B BF16 cannot satisfy 30 GiB TP=2 floor and must refuse pre-guard: {asym_decision:?}"
    );
}
