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
        run_utility_job_inner(
            api,
            settings,
            http_client,
            job,
            portable_model_binding,
            shutdown,
        ),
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
    let result = with_shutdown_flag(shutdown.clone(), async {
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
        // SW-F394 (E7, E11): a describer tier this worker cannot hold is refused before the guard
        // below hash-verifies its files (up to the whole tier), under the handler's own label.
        crate::batch_describe_jobs::refuse_unfit_describer_before_verification(settings, &job)
            .await
            .map_err(|error| {
                let label = match job.job_type {
                    JobType::DatasetBatchDescribe => "Dataset batch describe failed.",
                    JobType::TrainingCaption => "Training captioning failed.",
                    _ => "Prompt refinement failed.",
                };
                (label, error)
            })?;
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
            dispatch_utility_job(
                api,
                &dispatch_settings,
                http_client,
                &dispatch_job,
                &shutdown,
                source_guard.portable_aux(),
            ),
        )
        .await;
        // SW-6132: the job's attention path receipt (INT8 / Sol-Attn calls, refusals, adaptations)
        // joins its generation metrics row; the scope's drop resets both switches.
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        if let Some(scope) = attention_scope {
            let attention_metrics = scope.finish();
            crate::job_metrics::post_generation_metrics(api, &dispatch_job.id, &attention_metrics)
                .await;
        }
        // Success releases the operation-owned source sessions; failure re-probes the exact bound
        // sources so a mid-load disconnect surfaces as the typed unavailable condition instead of
        // a raw loader error (sc-19708). An error with the source still present stays verbatim.
        match dispatch_result {
            Ok(()) => source_guard
                .finish_success()
                .map_err(|error| ("Model source session cleanup failed.", error)),
            Err((message, error)) => Err((message, source_guard.classify_failure(settings, error))),
        }
    })
    .await;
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

/// Route the claimed type without changing its handler or lane-specific failure label.
async fn dispatch_utility_job(
    api: &ApiClient,
    settings: &Settings,
    http_client: &reqwest::Client,
    job: &JobSnapshot,
    shutdown: &gen_core::CancelFlag,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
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
        JobType::ImageGenerate => run_image_generate_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("Image generation failed.", error)),
        // Plain Image Edit (sc-3513): the distinct `image_edit` job type (`mode=edit_image`
        // + `sourceAssetId`, epic 2427) shares the generate handler — it dispatches on
        // payload model+mode (qwen/flux2/sdxl edit streams), not job type. The API only
        // routes MLX-eligible edit models here (jobs_store::image_job_is_mlx_eligible); off
        // macOS the `image_edit` capability is never advertised, so this arm is unreachable.
        JobType::ImageEdit => run_image_generate_job(api, settings, job, portable_aux)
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
            run_video_generate_job(api, settings, job, portable_aux)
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
        JobType::PersonReplace => run_video_generate_job(api, settings, job, portable_aux)
            .await
            .map_err(|error| ("Person replacement failed.", error)),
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
        JobType::LoraTrain => run_lora_train_job(api, settings, job)
            .await
            .map_err(|error| ("LoRA training failed.", error)),
        // ControlNet Training Studio (epic 10159, sc-10162): render the per-image control
        // condition from the plan's dataset (A1/A2), then train the control branch through the
        // same native executor as LoRA (`krea_control` → `krea_2_control`). Candle-only today; the
        // routing gate keeps it on a candle worker (or the linked mlx build), the stub fails loudly
        // elsewhere.
        JobType::ControlTraining => {
            control_training_jobs::run_control_training_job(api, settings, job)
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
            NoAdmission {
                reason: "SAM3 segmentation utility with no memory admission gate",
            },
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
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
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
            NoAdmission {
                reason: "Real-ESRGAN dataset upscaler utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::DatasetSubjectMask => UtilityDispatchBinding::new(
            "run_dataset_subject_mask_job",
            false,
            Utility,
            NoAdmission {
                reason: "SAM3 segmentation utility with no memory admission gate",
            },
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
