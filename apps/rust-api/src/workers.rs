use super::*;

pub(crate) struct AuthenticatedWorkerClaims {
    pub(crate) claims: Vec<sceneworks_core::model_artifacts::portable_binding::PortableSourceClaim>,
    pub(crate) seen_at: std::time::Instant,
    /// Heartbeats received from this worker under its key. A worker heartbeats sequentially, so
    /// the second one received after any moment was built after it: an on-demand source proof uses
    /// that to know a worker's post-answer claims have arrived (a heartbeat's receipt time alone
    /// does not, since it may carry claims snapshotted before the answer).
    pub(crate) heartbeats: u64,
}

// Process-only authority for reading a staged original. Standalone worker credentials and
// client-controlled worker IDs cannot establish that the worker shares this API's data directory.
pub(crate) fn api_local_proof() -> &'static str {
    static PROOF: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PROOF.get_or_init(|| uuid::Uuid::new_v4().to_string())
}

pub(crate) fn is_api_local(extra: &sceneworks_core::contracts::ExtraFields) -> bool {
    use subtle::ConstantTimeEq;
    extra
        .get("apiLocalProof")
        .and_then(Value::as_str)
        .is_some_and(|presented| {
            bool::from(api_local_proof().as_bytes().ct_eq(presented.as_bytes()))
        })
}

pub(crate) fn presented_worker_proof(
    state: &AppState,
    worker_id: &str,
    extra: &sceneworks_core::contracts::ExtraFields,
) -> Result<bool, ApiError> {
    use subtle::ConstantTimeEq;
    let Some(supplied) = extra.get("portableProofKey").and_then(Value::as_str) else {
        return Ok(false);
    };
    let expected = sceneworks_core::worker_proof::derive_worker_key(
        &state.portable_worker_proof_master,
        worker_id,
    )
    .map_err(|_| ApiError::bad_request("Invalid worker source capability"))?;
    if supplied.len() != expected.len()
        || !bool::from(supplied.as_bytes().ct_eq(expected.as_bytes()))
    {
        return Err(ApiError::bad_request("Invalid worker source capability"));
    }
    Ok(true)
}

pub(crate) async fn queue_summary(
    State(state): State<AppState>,
) -> Result<Json<QueueSummary>, ApiError> {
    Ok(Json(queue_summary_snapshot(state).await?))
}

pub(crate) async fn list_workers(
    State(state): State<AppState>,
) -> Result<Json<Vec<WorkerSnapshot>>, ApiError> {
    let (sweep, workers) = store_call(state.clone(), move |store, timeout| {
        let sweep = store.mark_stale_workers_interrupted(timeout)?;
        let workers = store.list_workers();
        Ok((sweep, workers))
    })
    .await?;
    handle_stale_sweep(&state, &sweep);
    let workers = workers?;
    Ok(Json(workers))
}

/// Person-workflow readiness derived from the live (non-offline) workers: a
/// capability is ready when some live worker advertises it. Surfaces, per
/// dependency, whether real detection/tracking/segmentation/replacement (and the
/// procedural previews) can actually run, so the UI can gate Replace Person and
/// explain why an action is unavailable (sc-1484).
///
/// `Unhealthy` is excluded alongside `Offline` (sc-16260): such a worker is heartbeating, so it is
/// not offline, but its accelerator is unusable and it will claim nothing. Counting it would
/// report Replace Person as ready on a host whose GPU cannot be initialized — the same misleading
/// state on the API side that `appHelpers::isActiveWorker` removes on the web side. In practice a
/// candle worker also withholds these capabilities when it goes unhealthy, so this is the backstop
/// for the case where it cannot.
pub(crate) fn person_readiness_from_workers(workers: &[WorkerSnapshot]) -> Value {
    let live: Vec<&WorkerSnapshot> = workers
        .iter()
        .filter(|worker| {
            !matches!(
                worker.status,
                WorkerStatus::Offline | WorkerStatus::Unhealthy
            )
        })
        .collect();
    let entry = |capability: WorkerCapability| {
        let cap = capability.as_str();
        let ready = live.iter().any(|worker| {
            worker
                .capabilities
                .iter()
                .any(|owned| owned.as_str() == cap)
        });
        json!({ "capability": cap, "ready": ready })
    };
    json!({
        "detect": entry(WorkerCapability::PersonDetect),
        "track": entry(WorkerCapability::PersonTrack),
        "segment": entry(WorkerCapability::PersonSegment),
        "replace": entry(WorkerCapability::PersonReplace),
        "detectPreview": entry(WorkerCapability::PersonDetectPreview),
        "trackPreview": entry(WorkerCapability::PersonTrackPreview),
    })
}

pub(crate) async fn person_capability_readiness(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    let (sweep, workers) = store_call(state.clone(), move |store, timeout| {
        let sweep = store.mark_stale_workers_interrupted(timeout)?;
        let workers = store.list_workers();
        Ok((sweep, workers))
    })
    .await?;
    handle_stale_sweep(&state, &sweep);
    let workers = workers?;
    Ok(Json(
        json!({ "person": person_readiness_from_workers(&workers) }),
    ))
}

/// Mac UI gating capabilities (sc-3486): the master switch (`macGatingActive`, the
/// `SCENEWORKS_MLX_REQUIRED` rollout flag) plus every non-model capability surface the web client
/// may gate on Mac (LyCORIS, upscale, pose-from-photo, person detect/track, captioning, advanced
/// video, training kernels). Platform is the API host's OS, so a Docker/Windows/Linux client reads
/// `macGatingActive=false` and applies no gating at all. Per-model support rides on
/// `GET /api/v1/models` (`macSupport`); this endpoint carries the global/feature half.
pub(crate) async fn mac_capability_support(State(state): State<AppState>) -> Json<MacCapabilities> {
    // The host OS comes off `Settings` (sc-19570), which holds `std::env::consts::OS` in
    // production. Same value, one substitutable seam: `candleGatingActive` is derived from it, and
    // a guard for off-Mac gating that can only run off-Mac is a guard that never runs in CI.
    Json(mac_capabilities(
        &state.settings.host_os,
        state.settings.mlx_required,
    ))
}

/// Host memory for remote-browser model gating (epic 4484 story 9). A remote browser
/// can't call the desktop-only Tauri `get_gpu_info`, so it reads the host's memory
/// here, derived from the registered GPU worker's reported utilization: the macOS MLX
/// worker reports unified memory (`sysctl hw.memsize`) as its total, and the Windows
/// candle worker reports discrete GPU VRAM. Auth-protected (not in `PUBLIC_PATHS`) and
/// leaks no paths/secrets — only aggregate memory totals + the platform string. The
/// desktop keeps using the richer Tauri probe; this serves the remote browser.
pub(crate) async fn host_capabilities(
    State(state): State<AppState>,
) -> Result<Json<HostCapabilitiesResponse>, ApiError> {
    let workers = store_call(state, move |store, _timeout| store.list_workers()).await?;
    let mb_to_gb = |mb: u64| (mb as f64) / 1024.0;
    // Unified memory: the macOS MLX worker reports sysctl hw.memsize as its total.
    let unified_memory_gb = workers
        .iter()
        .find(|worker| worker.gpu_id == "mlx")
        .and_then(|worker| worker.utilization.as_ref())
        .and_then(|util| util.memory_total_mb)
        .map(mb_to_gb);
    // GPU VRAM: largest total across the discrete GPU workers (Windows candle / CUDA).
    let gpu_memory_gb = workers
        .iter()
        .filter(|worker| worker.gpu_id != "mlx" && worker.gpu_id != "cpu")
        .filter_map(|worker| {
            worker
                .utilization
                .as_ref()
                .and_then(|util| util.memory_total_mb)
        })
        .max()
        .map(mb_to_gb);
    let (memory_kind, memory_gb) = if std::env::consts::OS == "macos" {
        (unified_memory_gb.map(|_| "unified"), unified_memory_gb)
    } else {
        (gpu_memory_gb.map(|_| "dedicated"), gpu_memory_gb)
    };
    Ok(Json(HostCapabilitiesResponse {
        platform: std::env::consts::OS,
        memory_kind,
        memory_gb,
        unified_memory_gb,
        gpu_memory_gb,
    }))
}

/// Remote-admin GPU worker restart (epic 4484 story 12). The API process does NOT
/// supervise the GPU worker — the desktop shell does — so it can't kill it directly.
/// Instead it prints a unique sentinel to stdout that the desktop's existing
/// sidecar-output reader matches, then the desktop performs the same kill-and-respawn
/// as its local "Restart worker" button. In a server/Docker deployment (no desktop
/// supervisor reading stdout) the sentinel is just a log line and nothing restarts —
/// container workers are managed by their own supervisors. Auth-protected (not a public
/// path), so only an authenticated remote admin can trigger it.
pub(crate) async fn request_worker_restart() -> Json<Value> {
    // A plain stdout line (Rust stdout is line-buffered, so the trailing newline
    // flushes it) — not structured tracing — so the desktop reader matches it
    // unambiguously regardless of the active log format.
    println!("{}", sceneworks_core::WORKER_RESTART_SENTINEL);
    tracing::info!(
        event = "worker_restart_requested",
        "remote worker restart requested over REST"
    );
    Json(json!({ "ok": true }))
}

pub(crate) async fn register_worker(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<WorkerRegisterRequest>,
) -> Result<Json<WorkerSnapshot>, ApiError> {
    if payload
        .capabilities
        .contains(&WorkerCapability::ImageAiAnalysis)
        && (!is_api_local(&payload.extra)
            || payload.gpu_id != "cpu"
            || payload.platform.as_deref() != Some(std::env::consts::OS))
    {
        return Err(ApiError::bad_request(
            "Image analysis requires the API's local CPU worker",
        ));
    }
    let worker_id = payload.worker_id.clone();
    let keyed = presented_worker_proof(&state, &worker_id, &payload.extra)?;
    let mut authenticated = state.authenticated_worker_claims.lock().await;
    if !keyed && authenticated.contains_key(&worker_id) {
        return Err(ApiError::bad_request("Worker source proof is required"));
    }
    let submitted_claims = payload.portable_source_claims.clone().unwrap_or_default();
    let worker = store_call(state.clone(), move |store, _timeout| {
        let worker = store.register_worker_with_portable_sources(
            RegisterWorker {
                worker_id: payload.worker_id,
                gpu_id: payload.gpu_id,
                gpu_name: payload.gpu_name,
                capabilities: payload.capabilities,
                loaded_models: payload.loaded_models,
                utilization: payload.utilization,
            },
            payload.platform.as_deref(),
            payload.portable_source_claims.as_deref(),
        )?;
        if keyed {
            store.set_worker_source_proof_authenticated(&worker.id, true)?;
        }
        Ok(worker)
    })
    .await?;
    if keyed {
        authenticated.insert(
            worker_id,
            AuthenticatedWorkerClaims {
                claims: submitted_claims,
                seen_at: std::time::Instant::now(),
                heartbeats: 0,
            },
        );
    }
    drop(authenticated);
    publish(&state, "worker.updated", &worker);
    request_queue_publish(&state);
    Ok(Json(worker))
}

pub(crate) async fn heartbeat_worker(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    ApiJson(payload): ApiJson<WorkerHeartbeatRequest>,
) -> Result<Json<WorkerSnapshot>, ApiError> {
    let keyed = presented_worker_proof(&state, &worker_id, &payload.extra)?;
    let mut authenticated = state.authenticated_worker_claims.lock().await;
    if !keyed && authenticated.contains_key(&worker_id) {
        return Err(ApiError::bad_request("Worker source proof is required"));
    }
    // A keyed worker this process has not seen (the API restarted while the worker kept running)
    // omits claims once it has acknowledged its inventory generation. Its database claims were
    // proven to an earlier process, so they are not trusted here; nor is an empty vector, which
    // would silently fail every local utility proof. Ask for a full republication instead.
    if keyed && payload.portable_source_claims.is_none() && !authenticated.contains_key(&worker_id)
    {
        return Err(ApiError::model_artifact_conflict(
            "Worker source claims must be republished to this API process",
            sceneworks_core::model_artifacts::portable_binding::PORTABLE_SOURCE_CLAIMS_REQUIRED_CODE,
        ));
    }
    let authenticated_worker_id = worker_id.clone();
    let stored_worker_id = worker_id.clone();
    let submitted_claims = payload.portable_source_claims.clone();
    let outcome = store_call(state.clone(), move |store, _timeout| {
        let outcome = store.heartbeat_worker_with_portable_sources(
            WorkerHeartbeat {
                worker_id,
                status: payload.status,
                current_job_id: payload.current_job_id,
                loaded_models: payload.loaded_models,
                utilization: payload.utilization,
                status_reason: payload.status_reason,
            },
            payload.portable_source_claims.as_deref(),
        )?;
        if keyed {
            store.set_worker_source_proof_authenticated(&stored_worker_id, true)?;
        }
        Ok(outcome)
    })
    .await?;
    if keyed {
        let prior = authenticated.remove(&authenticated_worker_id);
        let heartbeats = prior.as_ref().map_or(0, |entry| entry.heartbeats) + 1;
        authenticated.insert(
            authenticated_worker_id,
            AuthenticatedWorkerClaims {
                claims: submitted_claims
                    .or_else(|| prior.map(|entry| entry.claims))
                    .unwrap_or_default(),
                seen_at: std::time::Instant::now(),
                heartbeats,
            },
        );
    }
    drop(authenticated);
    // An idle heartbeat from a restarted worker terminates the job its previous
    // incarnation was running. Announce that job, exactly as `handle_stale_sweep`
    // does for the time-based sweep (sc-18182): the web client is SSE-driven and does
    // not poll jobs, so an unpublished terminal transition leaves the studio showing
    // "generating" forever even though the job is already terminal in the database.
    if let Some(job) = &outcome.interrupted_job {
        invalidate_model_catalog_for_terminal_jobs(&state, std::slice::from_ref(job));
        let _cleanup = crate::catalogs::local_videos::spawn_terminal_motion_frame_cleanup(
            &state,
            std::slice::from_ref(job),
        );
        publish(&state, "job.updated", job);
        // The interrupt is already committed and `job.updated` already sent; the
        // coalesced queue refresh can never fail this heartbeat (a failed rebuild is
        // logged and retried by the publisher).
        request_queue_publish(&state);
    }
    publish(&state, "worker.updated", &outcome.worker);
    Ok(Json(outcome.worker))
}

pub(crate) async fn portable_source_challenges(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    ApiJson(probe): ApiJson<PortableSourceChallengeAccess>,
) -> Result<Json<Vec<crate::portable_admission::PortableSourceChallenge>>, ApiError> {
    verify_worker_source_capability(&state, &worker_id, &probe.capability)?;
    if !state
        .authenticated_worker_claims
        .lock()
        .await
        .contains_key(&worker_id)
    {
        return Err(ApiError::bad_request("Worker source proof is required"));
    }
    state
        .jobs_store
        .get_worker(&worker_id)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    Ok(Json(
        crate::portable_admission::pending_portable_source_challenges(&state, &worker_id),
    ))
}

fn verify_worker_source_capability(
    state: &AppState,
    worker_id: &str,
    supplied: &str,
) -> Result<(), ApiError> {
    use subtle::ConstantTimeEq;
    let expected = sceneworks_core::worker_proof::derive_worker_key(
        &state.portable_worker_proof_master,
        worker_id,
    )
    .map_err(|_| ApiError::bad_request("Invalid worker source capability"))?;
    if expected.len() != supplied.len()
        || !bool::from(expected.as_bytes().ct_eq(supplied.as_bytes()))
    {
        return Err(ApiError::bad_request("Invalid worker source capability"));
    }
    Ok(())
}

pub(crate) async fn publish_portable_source_proof(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    ApiJson(proof): ApiJson<PortableSourceChallengeProof>,
) -> Result<Json<Value>, ApiError> {
    use subtle::ConstantTimeEq;
    verify_worker_source_capability(&state, &worker_id, &proof.capability)?;
    if !state
        .authenticated_worker_claims
        .lock()
        .await
        .contains_key(&worker_id)
    {
        return Err(ApiError::bad_request("Worker source proof is required"));
    }
    let mut pending = state.portable_source_challenges.lock();
    if let Some(challenge) = pending.get_mut(&proof.id).filter(|challenge| {
        challenge.allowed_worker_ids.contains(&worker_id)
            && challenge
                .expires_at
                .is_some_and(|until| until > std::time::Instant::now())
    }) {
        challenge.answered_worker_ids.insert(worker_id.clone());
        if let Ok(expected) =
            sceneworks_core::model_artifacts::portable_binding::portable_file_ledger_sha256(
                &challenge.files,
            )
        {
            if expected.len() == proof.ledger_sha256.len()
                && bool::from(expected.as_bytes().ct_eq(proof.ledger_sha256.as_bytes()))
            {
                challenge.proved_worker_ids.insert(worker_id);
            }
        }
    }
    // A valid worker key receives no source-matching oracle; success and mismatch look identical.
    Ok(Json(json!({"ok":true})))
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PortableSourceChallengeAccess {
    capability: String,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PortableSourceChallengeProof {
    id: String,
    capability: String,
    ledger_sha256: String,
}

/// The supervisor reports a worker child that terminated abnormally — killed by an
/// uncatchable signal (SIGKILL/OOM, SIGABRT, SIGSEGV, …) or exited on its own with
/// a non-zero status (e.g. a Rust panic, exit code 101). We fail that worker's
/// still-active job with an attributed error instead of waiting for the heartbeat
/// sweep to mark it the generic `interrupted` — so the user sees a real, actionable
/// failure rather than a frozen progress bar (sc-4881 signals; sc-6320 non-signal
/// exits). Returns the failed job, if any.
pub(crate) async fn worker_terminated(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    ApiJson(payload): ApiJson<WorkerTerminationRequest>,
) -> Result<Json<Option<JobSnapshot>>, ApiError> {
    let failed = store_call(state.clone(), move |store, _timeout| {
        store.fail_worker_jobs_terminated_with_oom(
            &worker_id,
            payload.signal,
            payload.exit_code,
            payload.panic_message.as_deref(),
            payload.out_of_memory.as_ref(),
        )
    })
    .await?;
    if !failed.is_empty() {
        invalidate_model_catalog_for_terminal_jobs(&state, &failed);
        for job in &failed {
            publish(&state, "job.updated", job);
        }
        // sc-18182: the job is already committed as failed and `job.updated` is
        // already out; the coalesced queue refresh cannot turn this SUCCESSFUL
        // attribution into a 500 (a failed rebuild is logged and retried).
        request_queue_publish(&state);
    }
    Ok(Json(failed.into_iter().next().map(public_job_snapshot)))
}

#[cfg(test)]
mod image_analysis_registration_tests {
    use super::*;

    #[tokio::test]
    async fn image_detector_rejects_remote_registration_even_with_matching_cpu_identity() {
        let dir = tempfile::tempdir().unwrap();
        let (_, state) =
            crate::create_app_with_state(crate::tests::support::test_settings(&dir)).unwrap();
        let request: WorkerRegisterRequest = serde_json::from_value(json!({
            "workerId":"same-platform","gpuId":"cpu","platform":std::env::consts::OS,
            "capabilities":["image_ai_analysis"],"loadedModels":[],"apiLocalProof":"forged"
        }))
        .unwrap();
        assert!(
            register_worker(State(state.clone()), ApiJson(request.clone()))
                .await
                .is_err()
        );
        let mut local = request;
        local
            .extra
            .insert("apiLocalProof".into(), json!(api_local_proof()));
        let worker = register_worker(State(state), ApiJson(local)).await.unwrap();
        assert!(worker
            .capabilities
            .contains(&WorkerCapability::ImageAiAnalysis));
    }
}
