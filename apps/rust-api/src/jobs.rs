use super::*;

pub(crate) async fn list_jobs(
    State(state): State<AppState>,
    Query(query): Query<JobsQuery>,
) -> Result<Json<Vec<JobSnapshot>>, ApiError> {
    if let Some(status) = &query.status {
        if !JOB_STATUSES.contains(&status.as_str()) {
            return Err(ApiError::bad_request("Unsupported job status"));
        }
    }
    let (sweep, jobs) = store_call(state.clone(), move |store, timeout| {
        let sweep = store.mark_stale_workers_interrupted(timeout)?;
        let jobs = store.list_jobs(
            query.project_id.as_deref(),
            query.status.as_deref(),
            query.limit.unwrap_or(MAX_LISTED_JOBS),
        );
        Ok((sweep, jobs))
    })
    .await?;
    handle_stale_sweep(&state, &sweep);
    let jobs = jobs?;
    Ok(Json(public_job_snapshots(jobs)))
}

#[cfg(test)]
mod typed_image_detail_tier_tests {
    use super::*;

    fn payload(advanced: Value) -> JsonObject {
        json!({"advanced":advanced}).as_object().unwrap().clone()
    }

    #[test]
    fn candle_detail_preserves_numeric_string_and_explicit_dense_semantics() {
        for advanced in [
            json!({"mlxQuantize":" 4 "}),
            json!({"mlxQuantize":"4.5"}),
            json!({"convRot":true}),
            json!({"convRot":"true"}),
            json!({"quantTier":"q8"}),
        ] {
            assert!(reject_image_detail_packed_tier_for_candle(&payload(advanced)).is_err());
        }
        for advanced in [
            json!({"mlxQuantize":" 0 "}),
            json!({"mlxQuantize":null}),
            json!({"convRot":false}),
            json!({"quantTier":" Bf16 "}),
            json!({}),
        ] {
            assert!(reject_image_detail_packed_tier_for_candle(&payload(advanced)).is_ok());
        }
    }

    /// SW-7190: the dense-tier check judges the tier admission selects, so a top-level `variant`
    /// outranks the advanced carriers exactly as it does in `requested_runtime_variant`.
    #[test]
    fn candle_detail_judges_the_top_level_variant_admission_selects() {
        let request = |value: Value| value.as_object().unwrap().clone();
        for value in [
            json!({"variant":"q4"}),
            json!({"variant":" Q8 ","advanced":{"mlxQuantize":0}}),
            json!({"variant":"nvfp4","advanced":{"quantTier":"bf16"}}),
            json!({"variant":"int8-convrot","advanced":{"convRot":false}}),
        ] {
            assert!(
                reject_image_detail_packed_tier_for_candle(&request(value.clone())).is_err(),
                "{value}"
            );
        }
        for value in [
            json!({"variant":"bf16"}),
            json!({"variant":"BF16","advanced":{"mlxQuantize":4,"quantTier":"q8"}}),
            json!({"variant":"bf16","advanced":{"convRot":true}}),
            json!({"variant":" ","advanced":{"mlxQuantize":0}}),
        ] {
            assert!(
                reject_image_detail_packed_tier_for_candle(&request(value.clone())).is_ok(),
                "{value}"
            );
        }
    }
}

/// Worker → API write of a job's structured generation metrics (epic 10402).
/// Posted once on completion; upserts (merges) into the `generation_metrics`
/// table and echoes the stored block back.
pub(crate) async fn upsert_job_metrics(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    ApiJson(payload): ApiJson<GenerationMetrics>,
) -> Result<Json<GenerationMetrics>, ApiError> {
    let metrics = store_call(state, move |store, _timeout| {
        store.upsert_generation_metrics(&job_id, &payload)?;
        Ok::<GenerationMetrics, JobsStoreError>(payload)
    })
    .await?;
    Ok(Json(metrics))
}

/// Read a single job's structured metrics (epic 10402). Returns `null` (200)
/// when the job never recorded metrics — friendlier for the detail view than a
/// 404 for the common "older job" case.
pub(crate) async fn get_job_metrics(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<Option<GenerationMetrics>>, ApiError> {
    Ok(Json(
        store_call(state, move |store, _timeout| {
            store.get_generation_metrics(&job_id)
        })
        .await?,
    ))
}

/// Worker → API append of a job's per-item results (SW-7082). Only the worker that owns the
/// running job may write (409 otherwise, like progress); each item is capped at
/// `MAX_JOB_RESULT_ITEM_BYTES`. Returns how many items the job now has.
pub(crate) async fn append_job_result_items(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    ApiJson(payload): ApiJson<JobResultItemsAppend>,
) -> Result<Json<Value>, ApiError> {
    let mut writes: Vec<JobResultItemWrite> = payload
        .items
        .into_iter()
        .map(|body| JobResultItemWrite {
            position: body.position,
            item: body.item,
        })
        .collect();
    // SW-6061: a RefMod batch's finished item is registered in the catalog before its record is
    // stored, so it is catalogued whatever happens to the rest of the batch.
    let mut registrations = crate::refmods::register_batch_result_items(
        &state,
        &job_id,
        payload.worker_id.as_deref(),
        &mut writes,
    )
    .await?;
    let mut registration_errors = std::mem::take(&mut registrations.errors);
    let stored = store_call(state.clone(), {
        let (job_id, worker_id, writes) =
            (job_id.clone(), payload.worker_id.clone(), writes.clone());
        move |store, _timeout| store.append_job_result_items(&job_id, worker_id.as_deref(), &writes)
    })
    .await;
    let total = match stored {
        Ok(total) => total,
        Err(error) => {
            // The batch ended (or changed owner) between registration and the store: a RefMod is
            // catalogued only together with its stored record, so take the registrations back.
            crate::refmods::undo_batch_registrations(&state, registrations).await;
            return Err(error);
        }
    };
    // SW-6062: the records are stored, so a re-created RefMod's staged bytes replace its artifact.
    registration_errors.extend(
        crate::refmods::commit_batch_registrations(
            &state,
            &job_id,
            payload.worker_id.as_deref(),
            registrations,
            writes,
        )
        .await,
    );
    let mut answer = json!({ "total": total });
    if !registration_errors.is_empty() {
        answer["registrationErrors"] = Value::Object(registration_errors);
    }
    Ok(Json(answer))
}

/// Read a page of a job's per-item results in order (SW-7082): `offset` (default 0) and `limit`
/// (default 100, at most `MAX_JOB_RESULT_ITEMS_PAGE_LIMIT`); a page also stops at a byte budget.
/// `nextOffset` is the next page's offset, or null at the end.
pub(crate) async fn list_job_result_items(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Query(query): Query<JobResultItemsQuery>,
) -> Result<Json<JobResultItemsPage>, ApiError> {
    let offset = query.offset.unwrap_or(0);
    let limit = query.limit.unwrap_or(100);
    let (job, mut page) = store_call(state, move |store, _timeout| {
        let page = store.list_job_result_items(&job_id, offset, limit)?;
        Ok((store.get_job(&job_id)?, page))
    })
    .await?;
    // SW-6061: a RefMod batch that is over shows its unfinished items canceled or interrupted.
    crate::refmods::settle_batch_result_items(&job, &mut page);
    Ok(Json(page))
}

/// Aggregate metrics feed powering the Generation Stats comparison charts
/// (epic 10402). Newest first, filterable by job type / model / quant.
pub(crate) async fn list_metrics(
    State(state): State<AppState>,
    Query(query): Query<MetricsQuery>,
) -> Result<Json<Vec<GenerationMetricsRow>>, ApiError> {
    Ok(Json(
        store_call(state, move |store, _timeout| {
            store.list_generation_metrics(
                query.job_type.as_deref(),
                query.model.as_deref(),
                query.quant.as_deref(),
                query.limit.unwrap_or(2000),
            )
        })
        .await?,
    ))
}

pub(crate) async fn create_job(
    State(state): State<AppState>,
    ApiJson(mut payload): ApiJson<JobCreateRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    // SW-7541: a raw payload naming a retired model, engine or video mode gets the retired-model
    // refusal first — before the typed-route redirect below, so a raw caller learns the model is
    // gone rather than being sent to a route that would refuse it anyway.
    sceneworks_core::request_validation::reject_retired_model_job(
        &payload.job_type,
        &payload.payload,
    )
    .map_err(retired_model_error)?;
    crate::long_video::reject_private_options(&payload.payload)?;
    if sceneworks_core::options::video_windows::video_windows_authored(&payload.payload) {
        return Err(ApiError::bad_request(
            "Submit Continuous video through Video Studio.",
        ));
    }
    if crate::h3_sequences::has_private_sequence_fields(&payload.payload) {
        return Err(ApiError::bad_request(
            "Export linked takes from their project sequence.",
        ));
    }
    if payload
        .payload
        .contains_key(sceneworks_core::training::ltx_clip::PREPARATION_KEY)
    {
        return Err(ApiError::bad_request(
            "Submit saved LTX-2.5 clips through Training Studio.",
        ));
    }
    if payload.job_type == JobType::PromptRefine {
        crate::catalogs::local_videos::require_shot_route(
            payload.payload.get("task").and_then(Value::as_str),
        )?;
    }
    if payload.job_type == JobType::ImageAiAnalysis {
        return Err(ApiError::bad_request(
            "Submit an original through the project's image analysis route",
        ));
    }
    if matches!(payload.job_type, JobType::CatalogAnalysis) {
        return Err(ApiError::bad_request(
            "catalog_analysis jobs must be created through POST /api/v1/catalogs/:catalog_id/analyze",
        ));
    }
    // SW-6056: the RefMod route resolves and fingerprints the sources, normalizes the recipe and
    // mints the RefMod id; a raw payload could name an existing RefMod and overwrite it.
    if matches!(payload.job_type, JobType::RefModCreate) {
        return Err(ApiError::bad_request(
            "ref_mod_create jobs must be created through POST /api/v1/projects/:project_id/ref-mods/jobs",
        ));
    }
    // SW-6061: the batch route plans every dataset and mints every item's RefMod id.
    if matches!(payload.job_type, JobType::RefModBatchCreate) {
        return Err(ApiError::bad_request(
            "ref_mod_batch_create jobs must be created through POST /api/v1/projects/:project_id/ref-mods/batch/jobs",
        ));
    }
    // SW-6058: the import route validates the sources, applies the licence gate and mints every
    // RefMod id; a raw payload could name an existing RefMod and overwrite it.
    if matches!(payload.job_type, JobType::RefModImport) {
        return Err(ApiError::bad_request(
            "ref_mod_import jobs must be created through POST /api/v1/ref-mods/import",
        ));
    }
    // A generation job type must be created through its typed route, which resolves the
    // model's merged manifest entry into the payload (and validates the request). This
    // route is the raw queue primitive: it enqueues `job_type` + payload verbatim, so a
    // generation job through this door carries no `modelManifestEntry` and renders at the
    // wrong geometry with no error (sc-12305). See `typed_generation_route`.
    if let Some(route) = typed_generation_route(&payload.job_type) {
        return Err(ApiError::bad_request(format!(
            "{} jobs must be created via POST {route}. That route resolves the model's \
             manifest entry — its repo, quant and geometry limits — and validates the \
             request; POST /api/v1/jobs enqueues the payload verbatim, so the job would run \
             with none of it.",
            payload.job_type.as_str()
        )));
    }
    // The raw queue endpoint accepts authored IDs/options, never source metadata. Every carrier
    // below is resolved by the server after validation; a caller-supplied path or download must
    // not short-circuit the catalog lookup in ensure_runtime_model_sources.
    for key in [
        "modelManifestEntry",
        "baseModelManifestEntry",
        "modelManifestEntries",
        "modelProvenance",
    ] {
        payload.payload.remove(key);
    }
    validate_raw_job_payload(
        &state,
        &payload.job_type,
        &mut payload.payload,
        FetchingLicenseValidation::FreshSubmission,
    )
    .await?;
    let canonical_entry =
        canonicalize_image_model_payload(&state, &payload.job_type, &mut payload.payload).await?;
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &payload.job_type,
        &mut payload.payload,
    )
    .await?;
    if let Some(kind) = sceneworks_core::request_validation::kind_for_job(&payload.job_type) {
        let entry =
            sceneworks_core::request_validation::facts_for_job(&payload.job_type, &payload.payload);
        sceneworks_core::request_validation::validate(kind, &payload.payload, &entry)
            .map_err(ApiError::from)?;
    }
    // SW-6132: the shared lossy-attention enqueue guard (MLX host, standalone engines).
    crate::generation::admit_lossy_attention_enqueue(&state, &payload.job_type, &payload.payload)?;
    if matches!(payload.job_type, JobType::ImageDetail) {
        validate_job_lora_compatibility(
            &state,
            payload.project_id.as_deref(),
            &mut payload.payload,
            false,
        )
        .await?;
    }
    let scope_guard = crate::scope_transfers::lock_job_payload(
        &state,
        &payload.job_type,
        payload.project_id.as_deref(),
        &payload.payload,
    )
    .await?;
    crate::scope_transfers::ensure_job_lora_ownership(
        &state,
        &payload.job_type,
        payload.project_id.as_deref(),
        &payload.payload,
    )
    .await?;
    let selected_entry = canonical_entry.as_ref().or_else(|| {
        if crate::model_sources::canonical_utility_model_carrier(&payload.job_type) {
            payload.payload.get("modelManifestEntry")
        } else {
            None
        }
    });
    let model_provenance =
        canonical_model_provenance(&state, selected_entry, &payload.payload).await?;
    // SW-7417 (MMA-1 / E4): compute the catalog-only minimum against host capacity BEFORE
    // `capture_portable_model_binding` touches any installed model file. Never refuses; emits a
    // warning on the created job when the minimum exceeds capacity.
    let memory_warning = evaluate_submit_memory_warning(
        &state,
        &payload.job_type,
        &payload.payload,
        &payload.requested_gpu,
    )
    .await?;
    let admitted = crate::model_verification::admit_portable_binding(
        &state,
        &payload.job_type,
        &payload.payload,
        &payload.requested_gpu,
    )
    .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        let _scope_guard = scope_guard;
        store.create_job_with_portable_binding_once(
            CreateJob {
                job_type: payload.job_type,
                project_id: payload.project_id,
                project_name: payload.project_name,
                payload: payload.payload,
                requested_gpu: payload.requested_gpu,
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning,
            },
            model_provenance.as_ref(),
            None,
            portable_binding.as_ref(),
            None,
            payload.from_image_editor.unwrap_or_default(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

pub(crate) async fn claim_job(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<ClaimRequest>,
) -> Result<Json<ClaimResponse>, ApiError> {
    let api_local = crate::workers::is_api_local(&payload.extra);
    let keyed = crate::workers::presented_worker_proof(&state, &payload.worker_id, &payload.extra)?;
    if state
        .authenticated_worker_claims
        .lock()
        .await
        .contains_key(&payload.worker_id)
        && !keyed
    {
        return Err(ApiError::bad_request("Worker source proof is required"));
    }
    let historical_changed = upgrade_historical_queued_carriers(&state).await?;
    let mlx_required = state.settings.mlx_required;
    let enforce_unsupported = state.settings.mlx_enforce_unsupported;
    let candle_required = state.settings.candle_required;
    let candle_enforce = state.settings.candle_enforce_unsupported;
    let host_os = state.settings.host_os.clone();
    let portable_backend = payload.portable_backend.clone();
    let portable_platform = payload.portable_platform.clone();
    let (stale_sweep, claim_result) = store_call(state.clone(), move |store, timeout| {
        let stale_sweep = store.mark_stale_workers_interrupted(timeout)?;
        let claim_result = (|| {
            // macOS MLX-required (sc-3483): before claiming, fail any MLX-eligible job left
            // stranded because no live `mlx` worker took it within the grace window — reusing
            // the worker timeout as that window. No-op when the flag is off.
            let stranded = store.fail_stranded_mlx_jobs(mlx_required, timeout)?;
            // macOS MLX-required + enforce (sc-3484): fail any queued job the Rust/MLX flow
            // can't run. No-op in warn mode (the default) — the gap is logged at claim instead.
            let unsupported = store.fail_unsupported_mlx_jobs(mlx_required, enforce_unsupported)?;
            // Off-Mac candle-required (sc-5502, epic 5483): the Windows/Linux twins of the two
            // sweeps above — fail any candle-eligible job stranded with no live candle worker, and
            // (enforce) any queued job the candle/CUDA flow can't serve. Both no-op when the flag
            // is off (the default), so normal capability routing is unaffected.
            let candle_stranded = store.fail_stranded_candle_jobs(candle_required, timeout)?;
            let candle_unsupported =
                store.fail_unsupported_candle_jobs(candle_required, candle_enforce)?;
            // Platform reachability (sc-19570): fail any queued video job whose mode no lane on
            // THIS host can ever claim. Unlike the four sweeps above it takes no flag and no grace
            // window — the gap is structural, not transient, and every one of those four declines
            // to touch this job (the stranded sweeps bail the moment a live worker of their own
            // kind exists; both unsupported sweeps default to warn), which is why it hung.
            // `POST /api/v1/video/jobs` runs the same sweep inline so the hang closes even where no
            // worker ever polls; this arm covers the raw `POST /api/v1/jobs`, retry and duplicate
            // paths that never pass through that route.
            let platform_unreachable = store.fail_platform_unreachable_jobs(&host_os)?;
            let (job, decision, portable_binding) = store
                .claim_next_job_routed_with_portable_binding_authenticated(
                    &payload.worker_id,
                    mlx_required,
                    payload.portable_model_binding_version.unwrap_or(0),
                    payload.portable_backend.as_deref(),
                    payload.portable_platform.as_deref(),
                    sceneworks_core::jobs_store::WorkerClaimProofs {
                        dynamic_source: keyed,
                        api_local,
                    },
                )?;
            let execution_claim_capability = job
                .as_ref()
                .map(|claimed| store.execution_claim_capability(&claimed.id, &payload.worker_id))
                .transpose()?
                .flatten();
            let active_attempt = job
                .as_ref()
                .map(|claimed| store.active_attempt_claim(&claimed.id, &payload.worker_id))
                .transpose()?
                .flatten();
            let exact_replay_expected = job
                .as_ref()
                .map(|claimed| {
                    store.exact_replay_expected_for_claim(&claimed.id, &payload.worker_id)
                })
                .transpose()?
                .flatten();
            Ok::<_, JobsStoreError>((
                job,
                decision,
                portable_binding,
                execution_claim_capability,
                active_attempt,
                exact_replay_expected,
                stranded,
                unsupported,
                candle_stranded,
                candle_unsupported,
                platform_unreachable,
            ))
        })();
        Ok((stale_sweep, claim_result))
    })
    .await?;
    handle_stale_sweep(&state, &stale_sweep);
    let (
        response,
        decision,
        portable_binding,
        execution_claim_capability,
        active_attempt,
        exact_replay_expected,
        stranded,
        unsupported,
        candle_stranded,
        candle_unsupported,
        platform_unreachable,
    ) = claim_result?;
    let portable_model_binding = portable_binding
        .map(
            serde_json::from_value::<
                sceneworks_core::model_artifacts::portable_binding::PortableJobBinding,
            >,
        )
        .transpose()
        .map_err(|error| {
            ApiError::internal(format!("Invalid stored portable model binding: {error}"))
        })?
        .map(|envelope| {
            envelope
                .select_route(
                    portable_backend.as_deref().unwrap_or_default(),
                    portable_platform.as_deref().unwrap_or_default(),
                )
                .cloned()
                .map_err(|error| {
                    ApiError::internal(format!("Invalid claimed portable route: {error}"))
                })
        })
        .transpose()?;
    for job in &stranded {
        emit_mlx_unavailable(job);
        publish(&state, "job.updated", job);
    }
    for (job, reason) in &unsupported {
        emit_mlx_unsupported(job, reason, "enforce");
        publish(&state, "job.updated", job);
    }
    for job in &candle_stranded {
        emit_candle_unavailable(job);
        publish(&state, "job.updated", job);
    }
    for (job, reason) in &candle_unsupported {
        emit_candle_unsupported(job, reason, "enforce");
        publish(&state, "job.updated", job);
    }
    for job in &platform_unreachable {
        emit_platform_unreachable(job);
        publish(&state, "job.updated", job);
    }
    if let Some(decision) = &decision {
        emit_route_decision(decision);
    }
    if let Some(job) = &response {
        // Warn-only (sc-3484): an unsupported job claimed by a non-MLX GPU descriptor on a Mac —
        // log the gap once so the inventory materializes.
        // In enforce mode such a job was already failed above and never reaches here.
        if mlx_required && !enforce_unsupported {
            if let Err(reason) = mac_rust_supported(job) {
                emit_mlx_unsupported(job, &reason, "warn");
            }
        }
        // Warn-only (sc-5502): the off-Mac candle twin — log the gap once if a non-candle GPU
        // descriptor claims it, so the off-Mac port-or-drop inventory materializes. In enforce mode
        // such a job was already failed above and never reaches here.
        if candle_required && !candle_enforce {
            if let Err(reason) = candle_supported(job) {
                emit_candle_unsupported(job, &reason, "warn");
            }
        }
        publish(&state, "job.updated", job);
    }
    if response.is_some()
        || historical_changed
        || !stale_sweep.workers.is_empty()
        || !stale_sweep.jobs.is_empty()
        || !stranded.is_empty()
        || !unsupported.is_empty()
        || !candle_stranded.is_empty()
        || !candle_unsupported.is_empty()
        || !platform_unreachable.is_empty()
    {
        // claim_job already ran mark_stale_workers_interrupted above (its own
        // transaction), so refresh the queue WITHOUT sweeping a second time
        // (sc-8889 / F-087). The old sweeping publish path swept again on every
        // claim; that second sweep found nothing (the first already interrupted
        // the stale jobs) yet still cost a blocking round-trip.
        request_queue_publish_skip_sweep(&state);
    }
    let (attempt_id, attempt_token) = match active_attempt {
        Some(claim) => (Some(claim.attempt_id), Some(claim.attempt_token)),
        None => (None, None),
    };
    Ok(Json(ClaimResponse {
        job: response,
        portable_model_binding,
        execution_claim_capability,
        attempt_id,
        attempt_token,
        exact_replay_expected,
        extra: Default::default(),
    }))
}

/// Older queued jobs have no private portable ledger. Rebuild a small batch from their original
/// immutable carrier before selecting a claim; the store independently excludes every unbound
/// model-backed row from every claim, whatever protocol version (or none) the worker sends, so an
/// unavailable source or a concurrent poll can never reach a worker.
///
/// The upgrade runs inside the claim request, whose worker gives the WHOLE request
/// [`CONTROL_REQUEST_TIMEOUT`](sceneworks_core::network_policy::CONTROL_REQUEST_TIMEOUT), while one
/// carrier's pinned publisher metadata lookup may take the API's much longer outbound timeout. So
/// the batch shares [`HISTORICAL_UPGRADE_CLAIM_BUDGET`]: a carrier still unresolved when it runs out
/// is deferred exactly like any other transient source failure (queued, unbound, so unclaimable),
/// never failed, and the claim proceeds to runnable work. A later claim retries it.
async fn upgrade_historical_queued_carriers(state: &AppState) -> Result<bool, ApiError> {
    let deadline = tokio::time::Instant::now() + HISTORICAL_UPGRADE_CLAIM_BUDGET;
    let originals =
        store_call(state.clone(), |store, _| store.unbound_queued_model_jobs(8)).await?;
    let mut changed = false;
    for original in originals {
        match tokio::time::timeout_at(deadline, upgrade_historical_carrier(state, &original)).await
        {
            Ok(upgraded) => changed |= upgraded?,
            Err(_) => {
                // Every write the abandoned upgrade could have reached is a single conditional store
                // transaction, so the row is either untouched or already bound/failed; deferring
                // only touches a row that is still queued and unbound.
                defer_historical_carrier(state, &original).await?;
                break;
            }
        }
    }
    Ok(changed)
}

/// The share of the worker's claim deadline that historical carrier upgrades may spend before the
/// claim itself runs, leaving the rest for the claim transaction and the response.
const HISTORICAL_UPGRADE_CLAIM_BUDGET: std::time::Duration = std::time::Duration::from_secs(
    sceneworks_core::network_policy::CONTROL_REQUEST_TIMEOUT.as_secs() / 3,
);

/// Rebuild one historical carrier and bind, fail or defer it. `Ok(true)` when a row changed in a
/// way the queue must publish.
async fn upgrade_historical_carrier(
    state: &AppState,
    original: &JobSnapshot,
) -> Result<bool, ApiError> {
    if let Err(error) = sceneworks_core::request_validation::reject_retired_model_job(
        &original.job_type,
        &original.payload,
    ) {
        return fail_historical_carrier(state, original, error.detail).await;
    }
    let mut current = original.payload.clone();
    let canonical = match original.job_type {
        JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail => {
            upgrade_historical_image_carrier(state, &original.job_type, &mut current).await
        }
        JobType::VideoGenerate
        | JobType::VideoExtend
        | JobType::VideoBridge
        | JobType::PersonReplace => {
            let model_id = current
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let entry = resolve_model_manifest_entry(state, model_id).await;
            entry.map(|entry| {
                current.insert("modelManifestEntry".to_owned(), entry);
            })
        }
        // Every other model-backed carrier (audio, vector, conversion, training bases, fixed
        // utilities and reference models) re-resolves each slot from the current catalog, so a
        // same-ID replacement is compared like an image or video one instead of against itself.
        _ => reresolve_historical_entries(state, &original.job_type, &mut current).await,
    };
    if let Err(error) = canonical {
        if error.status == axum::http::StatusCode::BAD_REQUEST {
            // The current catalog refuses this carrier outright (a removed model, a trained
            // checkpoint whose output directory is gone, an unavailable authored choice): the
            // same request would be refused at create/retry, so it can never run.
            return fail_historical_carrier(state, original, error.detail).await;
        }
        // A disconnected library or other transient catalog resolution failure cannot
        // establish a replacement. The row remains unbound and unclaimable for retry.
        defer_historical_carrier(state, original).await?;
        return Ok(false);
    }
    let authority = crate::portable_admission::validate_historical_source_carrier(
        state,
        &original.payload,
        &current,
    )
    .await;
    if let Err(conflict) = authority {
        // An identity or byte conflict is permanent: the original declaration can never be
        // satisfied again, so the job fails with the reason instead of waiting forever.
        return fail_historical_carrier(state, original, conflict.detail).await;
    }
    let Some(binding) = crate::portable_admission::capture_portable_model_binding(
        state,
        &original.job_type,
        &current,
        &original.requested_gpu,
    )
    .await
    .ok()
    .flatten() else {
        // The original authority, including its local bytes, was verified above, so a capture
        // failure here is about proving a route now: no eligible worker has advertised the
        // exact closure yet, proof capacity is busy, or pinned publisher metadata is
        // unreachable. Leave the row unbound and unclaimable; a later poll retries it.
        defer_historical_carrier(state, original).await?;
        return Ok(false);
    };
    let binding = serde_json::to_value(binding)
        .map_err(|error| ApiError::internal(format!("Serialize historical source: {error}")))?;
    let original_for_store = original.clone();
    store_call(state.clone(), move |store, _| {
        store.bind_historical_queued_job(&original_for_store, &current, &binding)
    })
    .await
}

async fn fail_historical_carrier(
    state: &AppState,
    original: &JobSnapshot,
    detail: String,
) -> Result<bool, ApiError> {
    let original_for_store = original.clone();
    let failed = store_call(state.clone(), move |store, _| {
        store.fail_historical_unbound_queued_job(&original_for_store, &detail)
    })
    .await?;
    let changed = failed.is_some();
    if let Some(failed) = failed {
        publish(state, "job.updated", &failed);
    }
    Ok(changed)
}

async fn defer_historical_carrier(
    state: &AppState,
    original: &JobSnapshot,
) -> Result<(), ApiError> {
    let original_for_store = original.clone();
    store_call(state.clone(), move |store, _| {
        store.defer_historical_queued_job(&original_for_store)
    })
    .await
}

/// Rebuild an image carrier exactly as create/retry/duplicate do: the current catalog entry, then
/// the server-owned resolution of the authored text-encoder choice. Without the second stamp a
/// historical job that chose a non-default encoder could never match its original carrier.
async fn upgrade_historical_image_carrier(
    state: &AppState,
    job_type: &JobType,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    let Some(mut entry) = canonicalize_image_model_payload(state, job_type, payload).await? else {
        return Ok(());
    };
    if matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
        let model_id = payload
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad_request("model must be a string"))?
            .to_owned();
        resolve_selected_image_text_encoder(state, payload, &model_id, &mut entry).await?;
        payload.insert("modelManifestEntry".to_owned(), entry);
    }
    Ok(())
}

/// Replace each model carrier slot of a non-image/video historical job with the current catalog's
/// entry for the same id. A slot without an id has nothing to re-resolve; it becomes `null`, so the
/// identity comparison refuses it rather than trusting the stored carrier (fail closed).
async fn reresolve_historical_entries(
    state: &AppState,
    job_type: &JobType,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    async fn current_entry(
        state: &AppState,
        job_type: &JobType,
        entry: &Value,
    ) -> Result<Value, ApiError> {
        let Some(id) = entry
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        else {
            return Ok(Value::Null);
        };
        validate_model_id(id)?;
        if *job_type == JobType::VectorGenerate {
            // Vector admission stamps the public catalog row (`create_vector_job`).
            return Ok(crate::models::find_model_by_id(state, id)
                .await?
                .unwrap_or_else(|| json!({})));
        }
        resolve_model_manifest_entry(state, id).await
    }
    for key in ["modelManifestEntry", "baseModelManifestEntry"] {
        if let Some(entry) = payload.get(key).filter(|entry| !entry.is_null()).cloned() {
            let replacement = current_entry(state, job_type, &entry).await?;
            payload.insert(key.to_owned(), replacement);
        }
    }
    if let Some(entries) = payload
        .get("modelManifestEntries")
        .and_then(Value::as_array)
        .cloned()
    {
        let mut rebuilt = Vec::with_capacity(entries.len());
        for entry in &entries {
            rebuilt.push(current_entry(state, job_type, entry).await?);
        }
        payload.insert("modelManifestEntries".to_owned(), Value::Array(rebuilt));
    }
    Ok(())
}

/// Emit the macOS `mlx_unsupported` gap event (epic 3482 / sc-3484) as a structured JSON line
/// for the desktop stdout capture + headless `GET /api/v1/logs` buffer (sc-3447/3451/3453).
/// `mode` is `"enforce"` (the job was failed terminal) or `"warn"` (logged while it remains
/// queued for a compatible native worker). The body is the feature-precise [`UnsupportedReason`] — model/feature/detail/
/// suggestedEpic — so the Logs surface and the gap inventory name the exact port-or-drop work.
fn emit_mlx_unsupported(job: &JobSnapshot, reason: &UnsupportedReason, mode: &str) {
    let mut value = serde_json::to_value(reason).unwrap_or_else(|_| json!({}));
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "event".to_owned(),
            Value::String("mlx_unsupported".to_owned()),
        );
        object.insert("mode".to_owned(), Value::String(mode.to_owned()));
        object.insert("jobId".to_owned(), Value::String(job.id.clone()));
        object.insert(
            "jobType".to_owned(),
            Value::String(job.job_type.as_str().to_owned()),
        );
    }
    // Through the tracing backbone: the stdout JSON layer feeds the desktop capture
    // and the API's own ring buffer (GET /api/v1/logs) via the session-log layer.
    sceneworks_core::observability::emit_event(tracing::Level::INFO, value);
}

/// Emit the macOS `mlx_unavailable` terminal-routing event as a structured JSON line for
/// the desktop's stdout capture + the headless `GET /api/v1/logs` buffer (sc-3447/3451/3453).
/// Mirrors [`emit_route_decision`]: this is the System → Logs surface that turns "no MLX
/// worker took the job" into a named, actionable line instead of a job silently stuck or
/// entering the legacy MPS compatibility branch (sc-3483). `reason` carries the full actionable
/// error set on the job.
fn emit_mlx_unavailable(job: &JobSnapshot) {
    let model = job.payload.get("model").and_then(Value::as_str);
    sceneworks_core::observability::emit_event(
        tracing::Level::INFO,
        json!({
            "event": "mlx_unavailable",
            "jobId": job.id,
            "jobType": job.job_type.as_str(),
            "model": model,
            "reason": job.error,
        }),
    );
}

/// Emit the off-Mac `candle_unsupported` gap event (sc-5502, epic 5483) — the candle twin of
/// [`emit_mlx_unsupported`]. `mode` is `"enforce"` (the job was failed terminal) or `"warn"`
/// (logged if a non-candle GPU descriptor claimed it). The body is the feature-precise
/// [`UnsupportedReason`] so the Logs surface + the off-Mac gap inventory name the exact
/// port-or-drop work.
fn emit_candle_unsupported(job: &JobSnapshot, reason: &UnsupportedReason, mode: &str) {
    let mut value = serde_json::to_value(reason).unwrap_or_else(|_| json!({}));
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "event".to_owned(),
            Value::String("candle_unsupported".to_owned()),
        );
        object.insert("mode".to_owned(), Value::String(mode.to_owned()));
        object.insert("jobId".to_owned(), Value::String(job.id.clone()));
        object.insert(
            "jobType".to_owned(),
            Value::String(job.job_type.as_str().to_owned()),
        );
    }
    sceneworks_core::observability::emit_event(tracing::Level::INFO, value);
}

/// Emit the off-Mac `candle_unavailable` terminal-routing event (sc-5502, epic 5483) — the candle
/// twin of [`emit_mlx_unavailable`]: the System → Logs surface that turns "no candle worker took
/// the job" into a named, actionable line instead of a job silently stuck. `reason` carries the
/// full actionable error set on the job.
fn emit_candle_unavailable(job: &JobSnapshot) {
    let model = job.payload.get("model").and_then(Value::as_str);
    sceneworks_core::observability::emit_event(
        tracing::Level::INFO,
        json!({
            "event": "candle_unavailable",
            "jobId": job.id,
            "jobType": job.job_type.as_str(),
            "model": model,
            "reason": job.error,
        }),
    );
}

/// Emit the `platform_unreachable` terminal-routing event (sc-19570) — the System → Logs surface
/// for a video job whose mode has no lane on this host at all.
///
/// A SEPARATE event from `mlx_unavailable` / `candle_unavailable` on purpose, not a fifth `mode` on
/// one of them: those two say a worker of the right kind failed to check in, which is transient and
/// operational ("confirm the worker is running"). This one says no such worker can exist here, and
/// the only remedy is a different model or a different mode. Collapsing them would send an operator
/// looking for a process that is not missing.
///
/// `pub(crate)` because the video enqueue route emits it too — `POST /api/v1/video/jobs` runs the
/// same sweep inline so the terminal state does not wait on a worker poll.
pub(crate) fn emit_platform_unreachable(job: &JobSnapshot) {
    let model = job.payload.get("model").and_then(Value::as_str);
    let mode = job.payload.get("mode").and_then(Value::as_str);
    sceneworks_core::observability::emit_event(
        tracing::Level::INFO,
        json!({
            "event": "platform_unreachable",
            "jobId": job.id,
            "jobType": job.job_type.as_str(),
            "model": model,
            "mode": mode,
            "reason": job.error,
        }),
    );
}

/// Emit the GPU routing decision as a structured JSON line on the API's stdout
/// (sc-3449). The desktop wrapper captures this into `api.log` + the in-app Logs buffer,
/// so *which backend ran a job* is explained at claim time rather than inferred from
/// archaeology. Shape mirrors the worker's `emit_worker_event` events
/// (`event` + `reportedAt` + payload).
fn emit_route_decision(decision: &RouteDecision) {
    let mut value = serde_json::to_value(decision).unwrap_or_else(|_| json!({}));
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "event".to_owned(),
            Value::String("gpu_route_decision".to_owned()),
        );
    }
    // Emitted through the tracing backbone: the stdout JSON layer reaches the desktop
    // wrapper's capture (sc-3451) + api.log, and the session-log layer records it into
    // the API's own buffer for the headless `GET /api/v1/logs` (sc-3453).
    sceneworks_core::observability::emit_event(tracing::Level::INFO, value);
}

pub(crate) async fn get_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<JobSnapshot>, ApiError> {
    let (job, side_effects_pending) = store_call(state, move |store, _timeout| {
        store.get_job_with_side_effects_pending(&job_id)
    })
    .await?;
    Ok(Json(public_job_snapshot(present_pending_side_effects(
        job,
        side_effects_pending,
    ))))
}

/// Terminal acceptance commits `completed` before the terminal-commit tail promotes and indexes
/// the job's assets into its result, so for that window the row is `completed` with no assets.
/// The SSE completion event is already deferred to the end of that tail (SW-7059 §4.4); this does
/// the same for a poller of `GET /api/v1/jobs/:id`, which reports the job as still `running` at
/// stage `saving` until its result carries its outputs (SW-7481: a tile generator read a
/// `completed` snapshot with no result asset). Failed and canceled jobs publish no assets and are
/// reported as they are.
pub(crate) fn present_pending_side_effects(
    mut job: JobSnapshot,
    side_effects_pending: bool,
) -> JobSnapshot {
    if side_effects_pending && matches!(job.status, JobStatus::Completed) {
        job.status = JobStatus::Running;
        job.stage = sceneworks_core::contracts::ProgressStage::Saving;
        job.completed_at = None;
    }
    job
}

/// Public execution facts omit the private source route and the claim secret.
/// The result remains read-only; exact replay is a separate POST action.
pub(crate) async fn get_execution_receipt(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let receipt = store_call(state, move |store, _timeout| {
        store.completed_execution_receipt(&job_id)
    })
    .await?
    .ok_or_else(|| {
        ApiError::typed(
            StatusCode::CONFLICT,
            "This job has no complete execution receipt.",
            "replay_unavailable",
            json!({"reason":"receipt_missing","field":"executionReceipt"}),
        )
    })?;
    Ok(Json(json!({
        "version": receipt.version,
        "jobId": receipt.job_id,
        "jobType": receipt.job_type,
        "attemptId": receipt.attempt_id,
        "acceptedBackend": receipt.accepted_backend,
        "acceptedDevice": receipt.accepted_device,
        "inferenceRevision": receipt.inference_revision,
        "acceptedBindingSha256": receipt.accepted_binding_sha256,
        "acceptedResultSha256": receipt.accepted_result_sha256,
        "execution": receipt.execution,
        "outputs": receipt.outputs,
    })))
}

/// Re-enter the queue only through the stored completed identity. The store
/// atomically freezes the expected receipt on the new job and pins the worker,
/// device, source route and current inference revision at claim.
pub(crate) async fn exact_replay_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    request: AxumRequest,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let headers = request.headers().clone();
    let body = to_bytes(request.into_body(), 1024)
        .await
        .map_err(|error| ApiError::bad_request(format!("Invalid exact replay body: {error}")))?;
    auth::require_json_content_type(&headers, !body.is_empty())?;
    if !body.iter().all(|byte| byte.is_ascii_whitespace())
        && serde_json::from_slice::<Value>(&body)
            .map_err(|error| ApiError::bad_request(format!("Invalid exact replay body: {error}")))?
            != json!({})
    {
        tracing::info!(event = "exact_replay_refused", job_id = %job_id, reason = "options_not_allowed");
        return Err(ApiError::typed(
            StatusCode::BAD_REQUEST,
            "Exact replay accepts no changed options.",
            "replay_unavailable",
            json!({"reason":"options_not_allowed","field":"payload"}),
        ));
    }
    let replay_source = store_call(state.clone(), {
        let job_id = job_id.clone();
        move |store, _| store.get_job(&job_id)
    })
    .await?;
    if sceneworks_core::request_validation::kind_for_job(&replay_source.job_type) == Some("video") {
        let mut replay_payload = replay_source.payload.clone();
        crate::generation::bind_h3_continuity_source(
            &state,
            replay_source.project_id.as_deref(),
            &mut replay_payload,
            Some(&replay_source.payload),
        )
        .await?;
        crate::ltx_sources::bind_ltx_continuity_sources(
            &state,
            replay_source.project_id.as_deref(),
            &mut replay_payload,
            Some(&replay_source.payload),
        )
        .await?;
        let key = sceneworks_core::admission::ltx_guides::LTX_GUIDE_FRAME_COUNTS_KEY;
        crate::ltx_sources::bind_ltx_guide_frame_counts(
            &state,
            replay_source.project_id.as_deref(),
            &mut replay_payload,
        )
        .await?;
        if replay_source
            .payload
            .get(key)
            .is_some_and(|saved| !saved.is_null() && replay_payload.get(key) != Some(saved))
        {
            return Err(ApiError::bad_request(
                "An LTX-2.3 guide changed after this job was saved. Submit a new take with the current guide.",
            ));
        }
    }
    crate::h3_sequences::revalidate_linked_export(&state, &replay_source, &JsonObject::new())
        .await?;
    let replay_job_id = job_id.clone();
    let job = store_call(state.clone(), move |store, timeout| {
        store.create_exact_replay_job(&job_id, timeout)
    })
    .await
    .inspect_err(|error| {
        if error.code == Some("replay_unavailable") {
            let reason = error
                .context
                .as_ref()
                .and_then(|context| context.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or("unspecified");
            tracing::info!(event = "exact_replay_refused", job_id = %replay_job_id, reason);
        }
    })?;
    publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ImportClaimProbeRequest {
    worker_id: String,
    target_job_id: String,
    commitment: String,
    capability: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ImportClaimProbeResponse {
    job: JobSnapshot,
    payload_matches: bool,
}

/// Worker-only read of a claimed import or its retry ancestry. The public snapshot keeps its
/// source-path redaction; the comparison reads the same stored row before that redaction. A worker
/// must own the active claimed job, and the target must lie on that job's server-owned retry chain.
pub(crate) async fn verify_model_import_claim(
    State(state): State<AppState>,
    Path(claimed_job_id): Path<String>,
    ApiJson(request): ApiJson<ImportClaimProbeRequest>,
) -> Result<Json<ImportClaimProbeResponse>, ApiError> {
    use subtle::ConstantTimeEq;

    if !sceneworks_core::ids::is_safe_id(&request.target_job_id)
        || !request.commitment.starts_with("sha256:")
        || request.commitment.len() != 71
        || !request.commitment[7..]
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(ApiError::bad_request("Invalid import claim probe"));
    }
    let target_id = request.target_job_id;
    let worker_id = request.worker_id;
    let capability = request.capability;
    let candidate = store_call(state.clone(), move |store, _| {
        let mut current = store.get_job(&claimed_job_id)?;
        if current.job_type != JobType::ModelImport
            || current.worker_id.as_deref() != Some(worker_id.as_str())
            || !sceneworks_core::jobs_store::ACTIVE_STATUSES.contains(&current.status.as_str())
            || current
                .payload
                .get(sceneworks_core::jobs_store::IMPORT_CLAIM_CAPABILITY_KEY)
                .and_then(Value::as_str)
                .is_none_or(|expected| {
                    expected.len() != 64
                        || capability.len() != 64
                        || !bool::from(expected.as_bytes().ct_eq(capability.as_bytes()))
                })
        {
            return Ok(None);
        }
        for _ in 0..64 {
            if current.id == target_id {
                return Ok(Some(current));
            }
            let Some(parent) = current.source_job_id.as_deref() else {
                break;
            };
            if !sceneworks_core::ids::is_safe_id(parent) {
                break;
            }
            current = store.get_job(parent)?;
        }
        Ok(None)
    })
    .await?
    .ok_or_else(|| ApiError::forbidden("Import claim is not owned by this worker"))?;
    let mut authored_payload = candidate.payload.clone();
    authored_payload.remove(sceneworks_core::jobs_store::IMPORT_CLAIM_CAPABILITY_KEY);
    let payload_matches =
        sceneworks_core::model_artifacts::portable_binding::canonical_object_sha256(
            &Value::Object(authored_payload),
        )
        .map_err(|error| ApiError::internal(error.to_string()))?
            == request.commitment;
    Ok(Json(ImportClaimProbeResponse {
        job: public_job_snapshot(candidate),
        payload_matches,
    }))
}

pub(crate) async fn cancel_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<JobSnapshot>, ApiError> {
    let job = store_call(state.clone(), move |store, _timeout| {
        store.cancel_job(&job_id)
    })
    .await?;
    crate::catalogs::local_videos::reclaim_terminal_motion_frames(
        &state,
        std::slice::from_ref(&job),
    )
    .await;
    crate::generation::cascade_cancel_vector_prompt_workflow(&state, &job).await?;
    publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    request_queue_publish(&state);
    Ok(Json(public_job_snapshot(job)))
}

pub(crate) async fn retry_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    request: AxumRequest,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let mut payload = retry_job_request_from_body(request).await?;
    let scope_guard =
        crate::scope_transfers::lock_job_replay(&state, &job_id, &payload.payload_changes).await?;
    guard_iris_training_rerun(&state, &job_id, false).await?;
    // SW-6061, SW-6062: a replay that creates or renders RefMods checks them and enqueues under one
    // lock.
    let _refmod_lock =
        crate::refmods::lock_ref_mod_replay(&state, &job_id, &payload.payload_changes).await?;
    apply_training_retry_resume(
        &state,
        &job_id,
        payload.resume,
        &mut payload.payload_changes,
    )
    .await?;
    if let Some(job) = crate::generation::replay_vector_prompt_workflow(
        state.clone(),
        &job_id,
        false,
        None,
        !payload.payload_changes.is_empty(),
    )
    .await?
    {
        return Ok((StatusCode::CREATED, Json(public_job_snapshot(job))));
    }
    let (canonical_payload, model_provenance, download_binding, portable_binding, _) =
        validate_and_canonicalize_merged_generation_payload(
            &state,
            &job_id,
            &payload.payload_changes,
            true,
            None,
        )
        .await?;
    payload.payload_changes = canonical_payload;
    crate::scope_transfers::ensure_replay_lora_ownership(&state, &job_id, &payload.payload_changes)
        .await?;
    let initial_status = portable_binding.initial_status();
    let binding_now = portable_binding.binding.clone();
    let job = store_call(state.clone(), move |store, _timeout| {
        let _scope_guard = scope_guard;
        store.retry_job_with_admission(
            &job_id,
            RetryJob {
                payload_changes: payload.payload_changes,
            },
            model_provenance.as_ref(),
            download_binding.as_ref(),
            binding_now.as_ref(),
            initial_status,
        )
    })
    .await?;
    portable_binding.admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// The Iris training rerun guard (S9a, [`crate::iris_training::guard_iris_training_rerun`]): a
/// retry of a run another job still writes, or that already checkpointed / exported, is refused
/// typed; a duplicate gets its own output id — the returned payload changes. Every other job is
/// untouched (`None`).
async fn guard_iris_training_rerun(
    state: &AppState,
    job_id: &str,
    duplicate: bool,
) -> Result<Option<JsonObject>, ApiError> {
    let source = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await;
    match source {
        Ok(job) => crate::iris_training::guard_iris_training_rerun(state, &job, duplicate).await,
        // A missing job is the store's own 404 on the retry/duplicate below.
        Err(_) => Ok(None),
    }
}

/// sc-25785: fold a retry's `resume` choice (when given) into the training plan the retry will run, so a caller
/// resumes (or restarts) a training job in one call without resending the plan. The plan is the
/// caller's `payloadChanges.plan` when supplied, else the persisted one, with `advanced.resume`
/// set to `resume`. Resuming is refused, typed, unless the job ended without completing and its
/// output directory holds a resume checkpoint of that plan's run — the trainer would otherwise
/// start from step 0 while the caller believed it resumed. Either way the retry is refused while
/// another run into the same output directory is still in flight: a restart would delete that
/// run's resume bundles, and a second resume would train two runs into one directory.
async fn apply_training_retry_resume(
    state: &AppState,
    job_id: &str,
    resume: Option<bool>,
    payload_changes: &mut JsonObject,
) -> Result<(), ApiError> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await?;
    if !matches!(job.job_type, JobType::LoraTrain | JobType::ControlTraining) {
        return match resume {
            None => Ok(()),
            Some(_) => Err(ApiError::bad_request(
                "resume applies only to training jobs (lora_train, control_training).",
            )),
        };
    }
    let mut plan = payload_changes
        .get("plan")
        .or_else(|| job.payload.get("plan"))
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| ApiError::bad_request("Training job has no plan to retry."))?;
    // An Iris run (epic 25678) checkpoints into its own `<stem>.checkpoints` tree, never the generic
    // resume bundles this fold scans for, and resumes only through the Training Studio's Resume / New
    // phase (`advanced.resumeFromJobId`); the Iris rerun guard has already vetted this retry.
    if plan
        .get("target")
        .and_then(|target| target.get("kernel"))
        .and_then(Value::as_str)
        .is_some_and(sceneworks_core::training::iris::is_iris_training_kernel)
    {
        return match resume {
            Some(true) => Err(ApiError::bad_request(
                "An Iris training run resumes from the Training Studio (Resume or New phase), not \
                 from a retry.",
            )),
            _ => Ok(()),
        };
    }
    if resume == Some(true)
        && !matches!(
            job.status,
            JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
        )
    {
        return Err(ApiError::bad_request(
            "Only a failed, canceled or interrupted training job can be resumed.",
        ));
    }
    let source_is_flux3 = job
        .payload
        .get("plan")
        .and_then(|plan| plan.pointer("/target/kernel"))
        .and_then(Value::as_str)
        .is_some_and(|kernel| sceneworks_core::training::flux3::KERNELS.contains(&kernel));
    let authored_training =
        sceneworks_core::resolved_options::TrainingRouteFacts::from_plan_syntax(&plan);
    let effective_resume = resume.unwrap_or(matches!(
        authored_training.resume,
        sceneworks_core::resolved_options::RouteField::Valid(true)
    ));
    if source_is_flux3 && effective_resume {
        let original = job
            .payload
            .get("plan")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ApiError::bad_request("FLUX.3 resume requires the original stored training plan.")
            })?;
        let normalize = |plan: &JsonObject| {
            let mut value = Value::Object(plan.clone());
            if let Some(advanced) = value
                .pointer_mut("/config/advanced")
                .and_then(Value::as_object_mut)
            {
                advanced.remove("resume");
            }
            value
        };
        if normalize(original) != normalize(&plan) {
            return Err(ApiError::bad_request("FLUX.3 checkpoint identity mismatch: resume must keep the original model, options, dataset and output. Start a new training run to change them."));
        }
    }
    let output_dir = plan
        .get("output")
        .and_then(|output| output.get("outputDir"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    if let Some(output_dir) = output_dir.as_deref() {
        let active = store_call(state.clone(), move |store, _timeout| {
            let mut active = Vec::new();
            // Every unfinished status, including a run still verifying its model files (SW-7527).
            for status in JobStatus::pending_statuses()
                .into_iter()
                .chain(JobStatus::active_statuses())
            {
                active.extend(store.list_jobs(None, Some(status), 500)?);
            }
            Ok(active)
        })
        .await?;
        if active.iter().any(|other| {
            matches!(
                other.job_type,
                JobType::LoraTrain | JobType::ControlTraining
            ) && other
                .payload
                .get("plan")
                .and_then(|plan| plan.pointer("/output/outputDir"))
                .and_then(Value::as_str)
                == Some(output_dir)
        }) {
            return Err(ApiError::bad_request(
                "Another run of this training job is still queued or running; wait for it to finish or cancel it first.",
            ));
        }
    }
    // A continuation whose model files failed to verify lost the checkpoint copy it resumes from;
    // put it back before the resume check below reads it (SW-7527).
    if effective_resume {
        crate::training::restore_continuation_checkpoint(state, &job, &plan).await?;
    }
    let Some(resume) = resume else {
        return Ok(());
    };
    if resume {
        let plan_value = Value::Object(plan.clone());
        let state_for_scan = state.clone();
        let step = tokio::task::spawn_blocking(move || {
            training_plan_resume_checkpoint_step(&state_for_scan, &plan_value)
        })
        .await
        .map_err(|error| ApiError::internal(format!("resume checkpoint scan failed: {error}")))??;
        if step.is_none() {
            return Err(ApiError::bad_request(
                "This training job has no saved checkpoint to resume from; restart it from step 0 instead.",
            ));
        }
    }
    let config = plan
        .entry("config")
        .or_insert_with(|| Value::Object(JsonObject::new()))
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("Training plan config must be an object."))?;
    config
        .entry("advanced")
        .or_insert_with(|| Value::Object(JsonObject::new()))
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("Training plan advanced must be an object."))?
        .insert("resume".to_owned(), Value::Bool(resume));
    payload_changes.insert("plan".to_owned(), Value::Object(plan));
    Ok(())
}

/// The latest resume-checkpoint step of a training plan's run in its `output.outputDir`, after
/// confining that directory exactly as the worker does and matching the engine's checkpoint stem
/// (`output.fileName`). `None` when the plan names no valid output dir or the dir holds no resume
/// bundle of that run. Blocking filesystem work (sc-25785).
fn training_plan_resume_checkpoint_step(
    state: &AppState,
    plan: &Value,
) -> Result<Option<u32>, ApiError> {
    let Some(output_dir) = plan.pointer("/output/outputDir").and_then(Value::as_str) else {
        return Ok(None);
    };
    let Some(file_name) = plan.pointer("/output/fileName").and_then(Value::as_str) else {
        return Ok(None);
    };
    let output_dir = sceneworks_core::training_paths::resolve_training_output_dir_under(
        &state.settings.data_dir,
        output_dir,
        "Training outputDir",
    )
    .map_err(ApiError::bad_request)?;
    if plan.pointer("/target/kernel").and_then(Value::as_str) == Some("moss_image_lora") {
        return sceneworks_core::training_paths::latest_moss_training_resume_step(
            &output_dir,
            file_name,
        )
        .map_err(ApiError::bad_request);
    }
    Ok(
        sceneworks_core::training_paths::latest_training_resume_step(
            &output_dir,
            sceneworks_core::training_paths::training_resume_stem(file_name),
        ),
    )
}

async fn retry_job_request_from_body(request: AxumRequest) -> Result<RetryJobRequest, ApiError> {
    let headers = request.headers().clone();
    let bytes = to_bytes(request.into_body(), 1024 * 1024)
        .await
        .map_err(|error| {
            ApiError::bad_request(format!("Unable to read retry request body: {error}"))
        })?;
    auth::require_json_content_type(&headers, !bytes.is_empty())?;
    if bytes.iter().all(|byte| byte.is_ascii_whitespace()) {
        return Ok(RetryJobRequest::default());
    }
    serde_json::from_slice::<RetryJobRequest>(&bytes)
        .map_err(|error| ApiError::bad_request(format!("Invalid retry request body: {error}")))
}

pub(crate) async fn duplicate_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    ApiJson(mut payload): ApiJson<DuplicateJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let fresh_output = guard_iris_training_rerun(&state, &job_id, true).await?;
    let scope_guard =
        crate::scope_transfers::lock_job_replay(&state, &job_id, &payload.payload_changes).await?;
    // SW-6062: as for a retry.
    let _refmod_lock =
        crate::refmods::lock_ref_mod_replay(&state, &job_id, &payload.payload_changes).await?;
    if let Some(job) = crate::generation::replay_vector_prompt_workflow(
        state.clone(),
        &job_id,
        true,
        payload.requested_gpu.clone(),
        !payload.payload_changes.is_empty(),
    )
    .await?
    {
        return Ok((StatusCode::CREATED, Json(public_job_snapshot(job))));
    }
    let (
        canonical_payload,
        model_provenance,
        download_binding,
        portable_binding,
        fresh_portable_selection,
    ) = validate_and_canonicalize_merged_generation_payload(
        &state,
        &job_id,
        &payload.payload_changes,
        false,
        payload.requested_gpu.as_deref(),
    )
    .await?;
    payload.payload_changes = canonical_payload;
    // An Iris training duplicate trains under its own output id (merged last: never overridable).
    if let Some(fresh_output) = fresh_output {
        payload.payload_changes.extend(fresh_output);
    }
    // A duplicated RefMod creation builds a NEW RefMod (SW-6056): a fresh server-minted id, merged
    // last so a caller cannot point the duplicate at an existing RefMod. A retry keeps its id.
    if let Some(fresh_ref_mod) = crate::refmods::fresh_ref_mod_duplicate(&state, &job_id).await? {
        payload.payload_changes.extend(fresh_ref_mod);
    }
    let fresh_job_id = if let Some((id, owned_output)) =
        crate::training::fresh_flux3_training_duplicate(&state, &job_id, &payload.payload_changes)
            .await?
    {
        // Merge server-owned bindings last: even a complete caller-supplied plan cannot restore the
        // old output directory, manifest id or resume flag after freshening this duplicate.
        payload.payload_changes.extend(owned_output);
        Some(id)
    } else {
        None
    };
    crate::scope_transfers::ensure_replay_lora_ownership(&state, &job_id, &payload.payload_changes)
        .await?;
    let initial_status = portable_binding.initial_status();
    let binding_now = portable_binding.binding.clone();
    let job = store_call(state.clone(), move |store, _timeout| {
        let _scope_guard = scope_guard;
        // Both halves: main's preallocated id for a freshened FLUX.3 training duplicate, and the
        // feature's canonical-admission source provenance (never read from payload metadata).
        store.duplicate_job_with_portable_binding(
            fresh_job_id,
            &job_id,
            DuplicateJob {
                payload_changes: payload.payload_changes,
                requested_gpu: payload.requested_gpu,
            },
            model_provenance.as_ref(),
            download_binding.as_ref(),
            DuplicatePortableBinding {
                binding: binding_now.as_ref(),
                allow_rebind: fresh_portable_selection,
                initial_status,
            },
        )
    })
    .await?;
    portable_binding.admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// The character-route inline LoRA links a job's PERSISTED payload already carried — the ONLY
/// adapters a retry/duplicate of that job may re-validate as inline. Empty for every other job.
///
/// `characters.rs`'s test-job route is the one image-generation boundary that validates with inline
/// LoRAs allowed. A character's attached adapters are inline links, not catalog rows:
/// `character_store::attach_lora` mints `id: "character_lora_<hex>"` with `category: "character"` and
/// a `sourcePath`/`projectPath`, copies the file into the project, and registers it in NO LoRA
/// catalog. Re-validating that set as catalog-backed refuses it with "LoRA not found" — which broke
/// even a no-op retry of a character test job when this boundary's gate was first mirrored.
///
/// ## Why the link SHAPE and not the `characterId` / `mode` markers
///
/// Both of those look server-stamped but are caller-settable: `ImageJobRequest` exposes
/// `character_id` and `mode`, so `POST /api/v1/image/jobs { mode: "character_image", loras: [] }` is
/// an ordinary image job that create admits (the LoRA gate no-ops on an empty set) while bearing
/// both markers. Deriving permission from them would let that job's retry attach an arbitrary
/// path-bearing adapter and have it accepted as "inline".
///
/// The link shape cannot be forged the same way, because it can only have been PERSISTED by a
/// boundary that already allowed inline LoRAs:
/// - `create_image_job` / `create_video_job` validate with `allow_inline_loras = false`, so a
///   non-catalog adapter is refused before any job row exists.
/// - `POST /api/v1/jobs` refuses image/video generation job types outright (`typed_generation_route`).
/// - retry/duplicate reach this function, which is where the permission is being decided.
///
/// So the only way a persisted `image_generate` payload holds a character link is the character
/// route. Requiring a non-empty `characterId` as well costs nothing (that route stamps it onto the
/// same payload it writes the links into) and keeps the predicate honest about what it identifies.
///
/// An empty persisted set deliberately yields an empty permit: the gate no-ops on it anyway, and a
/// character job whose character had no adapters must not become a hole through which a retry can add
/// inline ones — attaching them to the character is the supported path.
fn persisted_character_inline_loras(persisted_payload: &JsonObject) -> Vec<Value> {
    let has_character = persisted_payload
        .get("characterId")
        .and_then(Value::as_str)
        .is_some_and(|id| !id.trim().is_empty());
    if !has_character {
        return Vec::new();
    }
    persisted_payload
        .get("loras")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|lora| {
            lora.get("category").and_then(Value::as_str) == Some("character")
                || lora
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| id.starts_with("character_lora_"))
        })
        .cloned()
        .collect()
}

/// Whether `candidate` IS one of the persisted character links in `permitted`, and therefore may be
/// hydrated inline.
///
/// Identity is the link id AND agreement on every loader locator the candidate carries. Matching
/// on the id alone would let `normalize_inline_job_lora` retain a caller's `installedPath`, `path`,
/// `source.path`, or file selector instead of the admitted source. Omitted locators ask for the
/// persisted link; supplied locators must agree exactly.
fn matches_permitted_inline_lora(candidate: &Value, permitted: &[Value]) -> bool {
    let Some(candidate_id) = job_lora_id(candidate) else {
        return false;
    };
    permitted.iter().any(|link| {
        if job_lora_id(link) != Some(candidate_id) {
            return false;
        }
        [
            "installedPath",
            "sourcePath",
            "projectPath",
            "path",
            "files",
        ]
        .iter()
        .all(|field| {
            candidate
                .get(*field)
                .is_none_or(|value| link.get(*field) == Some(value))
        }) && candidate
            .pointer("/source/path")
            .is_none_or(|value| link.pointer("/source/path") == Some(value))
    })
}

/// Re-validate a merged retry/duplicate payload's `loras`, granting inline hydration ONLY to the
/// adapters the persisted payload already carried (`permitted_inline`) and requiring catalog backing
/// for everything else — including any ADDITION to a genuine character job's set.
///
/// A single `allow_inline_loras = true` would have covered the whole merged array, so a retry of a
/// real character job could swap in arbitrary inline path-bearing adapters. Splitting the array is
/// verdict-preserving: `validate_lora_specs_for_model` decides each attached adapter independently
/// (no cross-adapter state), so validating two sub-arrays yields exactly the per-adapter verdicts one
/// pass over the whole array would, and the original order is restored afterwards.
async fn validate_merged_job_loras(
    state: &AppState,
    project_id: Option<&str>,
    merged: &mut JsonObject,
    permitted_inline: &[Value],
    directives: Vec<crate::loras::prompt_directives::Directive>,
) -> Result<(), ApiError> {
    // No inline permit (every job but a character test job's replay): one catalog-only pass, which
    // is the create path's own posture.
    if permitted_inline.is_empty() {
        return validate_job_lora_compatibility_with(
            state,
            project_id,
            merged,
            false,
            None,
            Some(directives),
        )
        .await;
    }
    crate::loras::prompt_directives::resolve_for_inline_replay(
        state, project_id, merged, directives,
    )
    .await?;
    let Some(loras) = merged
        .get("loras")
        .and_then(Value::as_array)
        .filter(|loras| !loras.is_empty())
        .cloned()
    else {
        return Ok(());
    };

    // Partition, remembering each adapter's slot so the normalized array keeps the caller's order.
    let mut inline_slots = Vec::new();
    let mut catalog_slots = Vec::new();
    for (slot, lora) in loras.iter().enumerate() {
        if matches_permitted_inline_lora(lora, permitted_inline) {
            // Public job snapshots redact private locators. Restore every loader locator from
            // the persisted link after the exact-id/locator check, including aliases that the
            // safetensors header inspector would otherwise prefer over `sourcePath`.
            let admitted = permitted_inline
                .iter()
                .find(|link| job_lora_id(link) == job_lora_id(lora))
                .expect("matched persisted inline LoRA");
            let mut hydrated = if lora.is_object() {
                lora.clone()
            } else {
                admitted.clone()
            };
            if let Some(fields) = hydrated.as_object_mut() {
                for key in [
                    "installedPath",
                    "sourcePath",
                    "projectPath",
                    "path",
                    "source",
                    "files",
                ] {
                    if let Some(value) = admitted.get(key) {
                        fields.insert(key.to_owned(), value.clone());
                    } else {
                        fields.remove(key);
                    }
                }
            }
            inline_slots.push((slot, hydrated));
        } else {
            catalog_slots.push((slot, lora.clone()));
        }
    }

    let mut normalized = vec![Value::Null; loras.len()];
    for (allow_inline, slots) in [(true, inline_slots), (false, catalog_slots)] {
        if slots.is_empty() {
            continue;
        }
        let mut probe = merged.clone();
        probe.insert(
            "loras".to_owned(),
            Value::Array(slots.iter().map(|(_, lora)| lora.clone()).collect()),
        );
        validate_job_lora_compatibility(state, project_id, &mut probe, allow_inline).await?;
        let validated = probe
            .get("loras")
            .and_then(Value::as_array)
            .ok_or_else(|| ApiError::internal("LoRA validation dropped the adapter array"))?;
        // `validate_lora_specs_for_model` may legitimately SKIP an entry (an unusable spec that
        // `hydrate_lora_spec` returns `None` for), so pair by position over what came back rather
        // than assuming a 1:1 mapping.
        for ((slot, _), value) in slots.iter().zip(validated) {
            normalized[*slot] = value.clone();
        }
    }
    merged.insert(
        "loras".to_owned(),
        Value::Array(normalized.into_iter().filter(|v| !v.is_null()).collect()),
    );
    Ok(())
}

fn replay_selection_uses_moss(model: &str, entry: Option<&JsonObject>) -> bool {
    if sceneworks_core::moss_image::is_moss(model) {
        return true;
    }
    entry
        .filter(|entry| entry.get("id").and_then(Value::as_str) == Some(model))
        .and_then(|entry| {
            sceneworks_core::checkpoint_loader::bound_base(entry)
                .ok()
                .flatten()
        })
        .and_then(|base| base.get("id").and_then(Value::as_str).map(str::to_owned))
        .is_some_and(|model| sceneworks_core::moss_image::is_moss(&model))
}

/// Validate and canonicalize the exact payload a retry/duplicate will enqueue. Existing job
/// payloads are immutable, so reading and merging before the create transaction cannot race with a
/// payload update. Returning the complete merged payload is intentional: the store's shallow merge
/// then persists this canonical object rather than allowing a nested `advanced.controlWeights`
/// replacement to bypass the typed image route's authorization boundary.
async fn validate_and_canonicalize_merged_generation_payload(
    state: &AppState,
    job_id: &str,
    payload_changes: &JsonObject,
    retry: bool,
    requested_gpu_override: Option<&str>,
) -> Result<
    (
        JsonObject,
        Option<Value>,
        Option<Value>,
        ReplayBinding,
        bool,
    ),
    ApiError,
> {
    crate::long_video::reject_private_options(payload_changes)?;
    let job_id = job_id.to_owned();
    let (job, download_binding, mut frozen_portable_binding, unverified) =
        store_call(state.clone(), move |store, _timeout| {
            Ok((
                store.get_job(&job_id)?,
                store.download_binding(&job_id)?,
                store.portable_model_binding(&job_id)?,
                store.model_verification_unfinished(&job_id)?,
            ))
        })
        .await?;
    crate::h3_sequences::revalidate_linked_export(state, &job, payload_changes).await?;
    validate_ltx_clip_replay(&job.payload, payload_changes)?;
    if job.job_type == JobType::PromptRefine {
        // A catalog caption is associated with a single shot and job id. A
        // generic replay cannot allocate the source frames or replace that link.
        crate::catalogs::local_videos::require_shot_route(
            job.payload.get("task").and_then(Value::as_str),
        )?;
    }
    if job.job_type == JobType::ImageAiAnalysis
        && !job
            .payload
            .contains_key(sceneworks_core::image_ai_analysis::INPUT_KEY)
    {
        return Err(ApiError::conflict(
            "This analysis was canceled before receiving an original. Submit the image again.",
        ));
    }
    if job.job_type == JobType::ImageAiAnalysis
        && (!payload_changes.is_empty() || requested_gpu_override.is_some_and(|gpu| gpu != "cpu"))
    {
        return Err(ApiError::bad_request(
            "Retry or duplicate image analysis with its original and CPU worker",
        ));
    }
    // SW-6056: a RefMod creation replays exactly as the typed route queued it — its sources were
    // resolved and its recipe normalized there, and its RefMod id is server-owned (a duplicate gets
    // a fresh one later). A changed copy is a new creation, made through that route.
    if job.job_type == JobType::RefModCreate {
        if !payload_changes.is_empty() {
            return Err(ApiError::bad_request(
                "Retry or duplicate a RefMod creation as it was queued; to change its images or \
                 recipe, create a new RefMod in Training Studio → RefMod",
            ));
        }
        crate::refmods::ensure_refmod_engine_available(state)?;
        if retry {
            crate::refmods::ensure_no_active_ref_mod_owner(state, &job).await?;
        }
    }
    // SW-6061: a RefMod batch replays exactly as the batch route queued it: the same RefMod ids, so
    // a retry keeps every item an earlier attempt finished with unchanged sources and recipe, and
    // re-creates the rest in place.
    if job.job_type == JobType::RefModBatchCreate {
        if !payload_changes.is_empty() {
            return Err(ApiError::bad_request(
                "Retry or duplicate a RefMod batch as it was queued; to change its datasets or \
                 recipe, start a new batch in Training Studio → RefMod",
            ));
        }
        crate::refmods::ensure_refmod_engine_available(state)?;
        if retry {
            crate::refmods::ensure_no_active_ref_mod_owner(state, &job).await?;
        }
    }
    // SW-6058: a RefMod download import replays exactly as the import route queued it (its sources
    // were validated and its ids minted there; a duplicate gets fresh ids later), and its sources
    // pass the licence gate again.
    if job.job_type == JobType::RefModImport {
        if !payload_changes.is_empty() {
            return Err(ApiError::bad_request(
                "Retry or duplicate a RefMod import as it was queued; to import other files, \
                 start a new import",
            ));
        }
        crate::refmods::ensure_ref_mod_import_licenses(state, &job.payload).await?;
        // SW-6062: a retried import replays the same ids, so it waits for any active owner.
        if retry {
            crate::refmods::ensure_no_active_ref_mod_owner(state, &job).await?;
        }
    }
    let job_type = job.job_type.clone();
    let requested_gpu = requested_gpu_override
        .unwrap_or(&job.requested_gpu)
        .to_owned();
    let project_id = job.project_id.clone();
    // sc-26691: only a job that actually rendered can be a legacy (pre-resize-mode) render.
    let persisted_rendered = matches!(job.status, JobStatus::Completed);
    let upgrade = |payload: &JsonObject| {
        sceneworks_core::options::upgrade::upgrade_object(
            payload,
            sceneworks_core::options::upgrade::request_carrier(
                if matches!(&job_type, JobType::ImageInterleave) {
                    "interleave"
                } else {
                    ""
                },
            ),
        )
        .map_err(|error| {
            ApiError::typed(
                StatusCode::UNPROCESSABLE_ENTITY,
                error.to_string(),
                error.code,
                json!({ "field": error.field }),
            )
        })
    };
    // SW-7541: a retry/duplicate that still names a retired model, engine or video mode gets the
    // retired-model refusal before its carrier is upgraded. The recorded identity is never
    // remapped; only an explicit supported replacement in the patch clears it.
    reject_retired_replay_identity(&job_type, &job.payload, payload_changes)?;
    // Each source must be internally consistent. A patch is allowed to override a stored
    // value using either spelling, so normalize before merging rather than treating the two
    // sources as conflicting authorship in one document.
    let mut merged = upgrade(&job.payload)?;
    let changes = upgrade(payload_changes)?;
    // Inline-LoRA permission comes only from the persisted job, never from the patch.
    let permitted_inline_loras = persisted_character_inline_loras(&merged);
    let persisted = merged.clone();
    for spec in sceneworks_core::options::registry()
        .filter(|spec| spec.location == "image" && !spec.aliases.is_empty())
    {
        if let Some(value) = changes.get(spec.key) {
            for alias in spec.aliases {
                if let Some(existing) = merged.get_mut(*alias) {
                    *existing = value.clone();
                }
            }
        }
    }
    merged.extend(changes.clone());
    if job_type == JobType::ControlTraining {
        sceneworks_core::training::upgrade_retired_krea_control_optimizer(&mut merged, &persisted);
    }
    if job_type == JobType::PromptRefine {
        crate::catalogs::local_videos::require_shot_route(
            merged.get("task").and_then(Value::as_str),
        )?;
    }
    // Match fresh generation: prompt content (including native-batch equality) is validated
    // after removing directives, while adapter admission stays at the normal LoRA gate.
    let mut prompt_loras = if matches!(
        job_type,
        JobType::ImageGenerate
            | JobType::ImageEdit
            | JobType::ImageDetail
            | JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace
    ) {
        crate::loras::prompt_directives::take_from_payload(&mut merged)
    } else {
        Vec::new()
    };
    if !retry {
        sceneworks_core::options::upgrade::strip_machine_decisions(&mut merged);
    }
    if merged.get("model") == persisted.get("model") {
        // A retry of the same selection retains the admitted identity even when a patch replaces
        // other settings. Same-id catalog rebinding cannot opt out of the original checkpoint.
        if let Some(expected) = persisted
            .get("expectedImportedModelRef")
            .filter(|value| !value.is_null())
        {
            merged.insert("expectedImportedModelRef".to_owned(), expected.clone());
        }
    } else if !payload_changes.contains_key("expectedImportedModelRef") {
        // Deliberately choosing another model is a new selection. Null clears the old key through
        // the store's shallow merge, rather than leaving an invisible stale replay constraint.
        merged.insert("expectedImportedModelRef".to_owned(), Value::Null);
    }
    let canonical_raw_image = matches!(job_type, JobType::ImageDetail)
        || crate::model_sources::canonical_utility_model_carrier(&job_type);
    if canonical_raw_image {
        for key in [
            "baseModelManifestEntry",
            "modelManifestEntries",
            "modelProvenance",
        ] {
            merged.remove(key);
        }
    }
    let mut canonical_audio_selection = false;
    if generation_job_model_is_path_backed(&job_type) {
        validate_payload_model(&merged)?;
        // A YuE2 retry/duplicate is held to the contract the worker enforces (sc-22999): the block
        // cannot be injected, removed or pointed at another model, and a block-less replay cannot
        // name a symbolic-song model the generic audio route refuses.
        if matches!(job_type, JobType::AudioGenerate) {
            // The canonicalizer re-resolves a YuE2 replay's manifest carrier from the live
            // catalog, so its stamped carrier is server-selected evidence like the video branch's
            // `canonical_selection = true` stamp below.
            canonical_audio_selection = crate::yue2_jobs::canonicalize_replayed_audio_payload(
                state,
                &persisted,
                &mut merged,
                retry,
            )
            .await?;
        }
    } else {
        if let Some(binding) = download_binding.as_ref() {
            if !matches!(job_type, JobType::ModelDownload) {
                return Err(ApiError::bad_request("Invalid saved download binding"));
            }
            crate::models::validate_catalog_download_replay(state, binding, &merged).await?;
        }
        let license_validation = if download_binding.is_some() {
            FetchingLicenseValidation::VerifiedCatalogReplay
        } else {
            FetchingLicenseValidation::Replay
        };
        validate_raw_job_payload(state, &job_type, &mut merged, license_validation).await?;
    }
    let persisted_model = persisted.get("model").and_then(Value::as_str).unwrap_or("");
    let merged_model = merged.get("model").and_then(Value::as_str).unwrap_or("");
    let persisted_moss = replay_selection_uses_moss(
        persisted_model,
        persisted
            .get("modelManifestEntry")
            .and_then(Value::as_object),
    );
    let merged_moss = if merged_model == persisted_model {
        persisted_moss
    } else if matches!(
        job_type,
        JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail
    ) {
        // A model patch cannot lend its authored manifest carrier to the new selection.
        let target = crate::models::find_model_by_id(state, merged_model).await?;
        replay_selection_uses_moss(merged_model, target.as_ref().and_then(Value::as_object))
    } else {
        false
    };
    // A replay model switch resets inherited MOSS controls. Explicit new advanced controls still
    // reach validation, so headless clients cannot silently drop a conflicting authored setting.
    if merged.get("model") != persisted.get("model")
        && !(sceneworks_core::moss_image::is_edit(&persisted)
            && sceneworks_core::moss_image::is_edit(&merged)
            && persisted_moss
            && merged_moss)
        && (persisted_moss || merged_moss)
        && !payload_changes.contains_key("advanced")
    {
        if let Some(advanced) = merged.get_mut("advanced").and_then(Value::as_object_mut) {
            for key in [
                "mossImage",
                "sampler",
                "scheduler",
                "schedulerShift",
                "guidanceScale",
                "guidanceMethod",
                "cfgInterval",
                "steps",
            ] {
                advanced.remove(key);
            }
        }
    }
    // Edit options are server-defaulted and compatible across Base/SFT, but must not leak into
    // another model or ordinary generation. An explicit advanced replacement remains authored
    // input and reaches strict validation unchanged.
    if !payload_changes.contains_key("advanced")
        && persisted_moss
        && sceneworks_core::moss_image::is_edit(&persisted)
        && !(merged_moss && sceneworks_core::moss_image::is_edit(&merged))
    {
        if let Some(advanced) = merged.get_mut("advanced").and_then(Value::as_object_mut) {
            advanced.remove(sceneworks_core::moss_image::EDIT_OPTIONS_KEY);
            advanced.remove(sceneworks_core::moss_image_advanced::KEY);
            advanced.remove("promptBatch");
        }
    }
    let canonical_model_entry = canonicalize_image_model_payload_with_replay_changes(
        state,
        &job_type,
        &mut merged,
        Some(&changes),
    )
    .await?;
    // Local control-flow evidence, never a serialized/caller-supplied trust marker.
    let mut canonical_selection = canonical_model_entry.is_some() || canonical_audio_selection;
    // The store SHALLOW-merges this object over the persisted payload, so a recorded checkpoint
    // alias the canonicalizer dropped (the replay picked another model) must be cleared explicitly
    // or the persisted value would survive the merge.
    if matches!(
        job_type,
        JobType::AudioGenerate
            | JobType::ImageVqa
            | JobType::ImageInterleave
            | JobType::VectorGenerate
    ) {
        let model = merged
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let entry = resolve_model_manifest_entry(state, model).await?;
        if let (Some(kind), Some(facts)) = (
            sceneworks_core::request_validation::kind_for_job(&job_type),
            entry.as_object(),
        ) {
            sceneworks_core::request_validation::validate(kind, &merged, facts)
                .map_err(ApiError::from)?;
        }
        merged.insert("modelManifestEntry".to_owned(), entry);
    }
    if matches!(
        job_type,
        JobType::VideoUpscale
            | JobType::PersonDetect
            | JobType::PersonTrack
            | JobType::PromptRefine
            | JobType::LoraTrain
            | JobType::ControlTraining
            | JobType::ImageDetail
            | JobType::ModelConvert
            | JobType::DatasetAnalysis
            | JobType::TrainingCaption
    ) {
        let kind = sceneworks_core::request_validation::kind_for_job(&job_type)
            .expect("registered utility");
        let validation_payload =
            if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining)
                && ["iris", "iris_restore"].into_iter().all(|options| {
                    ["resume_from", "load_from"].into_iter().all(|key| {
                        let path = format!("/config/advanced/{options}/{key}");
                        merged.get("plan").and_then(|plan| plan.pointer(&path))
                            == persisted.get("plan").and_then(|plan| plan.pointer(&path))
                    })
                })
            {
                sceneworks_core::request_validation::trusted_training_plan_validation_view(&merged)
            } else {
                merged.clone()
            };
        sceneworks_core::request_validation::validate(
            kind,
            &validation_payload,
            &sceneworks_core::request_validation::facts_for_job(&job_type, &merged),
        )
        .map_err(ApiError::from)?;
    }
    // SW-6132: retry and duplicate are enqueue boundaries too; the merged payload passes the same
    // lossy-attention guard as a fresh submission (MLX host, standalone engine).
    crate::generation::admit_lossy_attention_enqueue(state, &job_type, &merged)?;
    let checkpoint_key = crate::iris_training::CHECKPOINT_MODEL_ID_KEY;
    if persisted.contains_key(checkpoint_key) && !merged.contains_key(checkpoint_key) {
        merged.insert(checkpoint_key.to_owned(), Value::Null);
    }
    if matches!(
        job_type,
        JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace
    ) {
        let model_id = merged
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad_request("model must be a string"))?
            .to_owned();
        // A retry/duplicate can replace `model`, so re-resolve the authoritative entry instead of
        // trusting the original job's modelManifestEntry. This is the replay counterpart to the
        // typed `/video/jobs` pre-enqueue platform gate.
        let model_manifest_entry = resolve_model_manifest_entry(state, &model_id).await?;
        ensure_expected_imported_model_reference(state, &merged, &model_manifest_entry)?;
        if let Some(entry) = model_manifest_entry.as_object() {
            sceneworks_core::source_precision::canonicalize_for_entry(
                &mut merged,
                entry,
                Some(&changes),
            )?;
            sceneworks_core::request_validation::validate("video", &merged, entry)
                .map_err(ApiError::from)?;
        }
        // Retry/duplicate are video creation boundaries too. Validate the exact shallow-merged
        // reference array against the CURRENT server-owned entry before stamping it: malformed
        // arrays must not be cleaned by VideoRequest's tolerant parser, and a legacy multi-ref row
        // must not bypass today's descriptor gate simply because its stored entry is rebuilt here.
        validate_video_reference_asset_ids_payload(&merged, &model_manifest_entry)?;
        // SW-6056: a replayed RefMod selection passes the same catalog + artifact check as a fresh
        // submission (unknown id → 400, unlinked engine → 503) before anything is queued.
        crate::refmods::validate_video_ref_mods(state, &mut merged).await?;
        // The portable video validator above checks Veda against the selected recipe and
        // authoritative entry before this replay is stamped and queued.
        crate::generation::ensure_video_model_available_on_platform(
            &model_id,
            &model_manifest_entry,
            crate::generation::video_job_platform(state),
        )?;
        if let Some(entry) = model_manifest_entry.as_object() {
            // Re-freeze the identity that will actually be enqueued: the entry above was resolved
            // from the CURRENT catalog, so it is authority for what runs, not for what the original
            // replay named (checked above, before this point).
            let provenance = sceneworks_core::model_artifacts::provenance::resolved_model_provenance(
                &state.settings.data_dir, entry,
            ).map_err(|error| ApiError::bad_request(format!("Cannot verify imported replay identity: {error}. Reimport the original checkpoint.")))?;
            if let Some(reference) = imported_reference_from_provenance(entry, provenance.as_ref())
            {
                merged.insert("expectedImportedModelRef".to_owned(), reference);
            }
        }
        canonical_selection = true;
        merged.insert("modelManifestEntry".to_owned(), model_manifest_entry);
        // sc-26691. A replay keeps the resize mode its record names (the shallow merge carried it).
        // Every creation boundary and every claim since stamps the key, so a MiniMax-H3 record that
        // names NONE and COMPLETED rendered before the upgrade, under the forced short edge, and
        // replays as `diffusers`; an unstamped record that never rendered takes today's `match`.
        // Applied after the CURRENT entry lands, so an imported H3 checkpoint is recognised by its
        // resolved family. See `stamp_replayed_reference_image_resize_mode`.
        sceneworks_core::video_request::stamp_replayed_reference_image_resize_mode(
            &mut merged,
            &persisted,
            persisted_rendered,
            payload_changes,
        )
        .map_err(ApiError::bad_request)?;
        crate::long_video::bind_workspace(state, &job_type, project_id.as_deref(), &mut merged)
            .await?;
        crate::generation::bind_h3_continuity_source(
            state,
            project_id.as_deref(),
            &mut merged,
            Some(&persisted),
        )
        .await?;
        crate::ltx_sources::bind_ltx_continuity_sources(
            state,
            project_id.as_deref(),
            &mut merged,
            Some(&persisted),
        )
        .await?;
        crate::ltx_sources::bind_ltx_guide_frame_counts(state, project_id.as_deref(), &mut merged)
            .await?;
    }
    if job_type != JobType::VideoGenerate
        && sceneworks_core::options::video_windows::video_windows_authored(&merged)
    {
        return Err(ApiError::bad_request(
            "Submit Continuous video through Video Studio.",
        ));
    }
    if matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
        if let Some(advanced) = merged.get("advanced").and_then(Value::as_object) {
            validate_image_prompt_extras(
                merged
                    .get("negativePrompt")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                advanced,
            )?;
        }
        // PRECEDENCE DIVERGENCE, deliberate: `create_image_job` resolves the control overlay AFTER
        // its LoRA gate, this boundary resolves it BEFORE. Acceptance is equivalent — the two read
        // disjoint fields (`advanced.controlWeights.overlayId` vs the top-level `loras` array) and
        // neither can change the other's verdict — so no payload is admitted here that create would
        // refuse, or vice versa. Only the FIRST error reported for a payload that is invalid on both
        // axes differs. Left as-is rather than reordered: this call predates the gate mirror and the
        // existing ordering is pinned by the sc-13639 control-weights reauthorization tests.
        crate::control_overlays::resolve_control_overlay_selection(
            state,
            project_id.as_deref(),
            &mut merged,
        )
        .await?;
        crate::generation::validate_owned_reference_payload(
            state.clone(),
            project_id.as_deref(),
            &merged,
        )
        .await?;
        validate_prompt_enhancement_payload(&merged)?;

        // Retry and duplicate are image-job creation boundaries too. The canonicalizer above
        // already discarded any persisted or caller-supplied path-bearing resolution and rebuilt
        // `modelManifestEntry` from the current catalog plus the authored opaque id; re-resolve
        // the authored text-encoder selection against that rebuilt entry so a removed/retargeted
        // choice fails before the queue transaction.
        if let Some(mut manifest_entry) = canonical_model_entry {
            let model_id = merged
                .get("model")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::bad_request("model must be a string"))?
                .to_owned();
            resolve_selected_image_text_encoder(state, &merged, &model_id, &mut manifest_entry)
                .await?;
            // The `create_image_job` capability gates this boundary did not run, applied to the
            // SAME merged object the queue transaction will persist (sc-18420). `payload_changes`
            // is a SHALLOW merge, so both `advanced` and the top-level `loras` array arrive
            // REPLACED WHOLESALE: without these, a retry/duplicate could enqueue a decoder+`usePid`
            // pair, an uninstalled or wrong-backend decoder, a family-incompatible or uninstalled
            // LoRA set, or an imported request shape — every one of which the create path 400s, and
            // all of them exactly the combinations this boundary's own doc comment claims it
            // re-validates.
            //
            // Order mirrors `create_image_job`: the decoder gate reads the rebuilt entry directly,
            // the entry is then stamped, the LoRA gate runs (it also NORMALIZES `loras` in place,
            // and the canonical object returned from here is what gets persisted), and the imported
            // gate runs last so it sees the server-owned row and the normalized adapter list rather
            // than anything the caller sent.
            crate::generation::validate_selected_decoder_for_manifest(
                crate::generation::enqueue_backend(state),
                &merged,
                &manifest_entry,
            )?;
            merged.insert("modelManifestEntry".to_owned(), manifest_entry);
            // Hires.fix (sc-26644): the same shared core gate `create_image_job` runs, applied to
            // the merged object the queue transaction will persist — a retry/duplicate's
            // `payload_changes` (a shallow merge) could otherwise carry a `hiresFix` block to a
            // model that refuses it, or switch the model out from under a stored block, and only
            // fail at the worker instead of being refused at this creation boundary.
            {
                let facts = sceneworks_core::request_validation::facts_for_job(&job_type, &merged);
                let resolved =
                    sceneworks_core::request_validation::resolve_request("image", &merged, &facts)
                        .map_err(ApiError::from)?;
                let request = sceneworks_core::image_request::ImageRequest::from_resolved(
                    &merged,
                    resolved.as_payload(),
                )
                .map_err(|error| ApiError::bad_request(error.to_string()))?;
                let family = merged
                    .get("modelManifestEntry")
                    .and_then(|entry| entry.get("family"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or_default();
                if let Some(message) =
                    sceneworks_core::image_request::hires_fix_request_error(&request, family)
                {
                    return Err(ApiError::bad_request(message));
                }
            }
            // SW-7367: a replayed RefMod selection passes the gate a fresh image submission passes:
            // its pinned file is checked, its reference slots are counted against the merged
            // references, and a model switched in under a stored selection refuses it. The caller
            // holds the RefMod lock (`lock_ref_mod_replay`).
            let entry = merged
                .get("modelManifestEntry")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            crate::refmods::validate_image_ref_mods(state, &mut merged, &model_id, &entry).await?;
            validate_merged_job_loras(
                state,
                project_id.as_deref(),
                &mut merged,
                &permitted_inline_loras,
                std::mem::take(&mut prompt_loras),
            )
            .await?;
            crate::generation::validate_imported_submission(state, &model_id, &merged)?;
        }
    } else if matches!(
        job_type,
        JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace
    ) {
        // The video half of the same bypass — `create_video_job` runs both of these too.
        // `canonicalize_image_model_payload` is image-only, so there is no rebuilt entry to gate
        // against here; resolve the catalog row for the merged model exactly as `create_video_job`
        // does and gate on that. Read-only on purpose — this closes the bypass without taking on
        // video's separate entry-canonicalization question.
        //
        // The decoder gate is keyed off an actually-present `advanced.decoder`, which is precisely
        // when it stops being a no-op, so the overwhelmingly common decoder-less replay costs no
        // extra catalog resolution. The LoRA gate needs no such guard: it returns before touching a
        // catalog when `loras` is absent or empty.
        let route_options =
            sceneworks_core::resolved_options::RouteOptionFacts::from_payload_syntax(&merged);
        let selects_decoder = !matches!(
            route_options.decoder,
            sceneworks_core::resolved_options::RouteField::Absent
        );
        if let Some(model_id) = merged
            .get("model")
            .and_then(Value::as_str)
            .filter(|_| selects_decoder)
        {
            let entry = crate::models::resolve_model_manifest_entry(state, model_id).await?;
            crate::generation::validate_selected_decoder_for_manifest(
                crate::generation::enqueue_backend(state),
                &merged,
                &entry,
            )?;
        }
        validate_merged_job_loras(
            state,
            project_id.as_deref(),
            &mut merged,
            &permitted_inline_loras,
            std::mem::take(&mut prompt_loras),
        )
        .await?;
    }
    if canonical_raw_image {
        crate::model_sources::ensure_runtime_model_sources(state, &job_type, &mut merged).await?;
        if matches!(job_type, JobType::ImageDetail) {
            validate_job_lora_compatibility_with(
                state,
                project_id.as_deref(),
                &mut merged,
                false,
                None,
                Some(std::mem::take(&mut prompt_loras)),
            )
            .await?;
        }
        if crate::model_sources::canonical_utility_model_carrier(&job_type) {
            canonical_selection = true;
        }
        // The store shallow-merges replay payloads: explicitly clear discarded historical claims.
        for key in [
            "baseModelManifestEntry",
            "modelManifestEntries",
            "modelProvenance",
        ] {
            if persisted.contains_key(key) && !merged.contains_key(key) {
                merged.insert(key.to_owned(), Value::Null);
            }
        }
    }
    let mut persisted_source_options = std::borrow::Cow::Borrowed(&persisted);
    let fixed_model_id = merged
        .get("modelManifestEntry")
        .filter(|_| sceneworks_core::source_precision::applies_to_job(&job_type))
        .and_then(Value::as_object)
        .filter(|entry| {
            sceneworks_core::source_precision::SourcePrecision::for_entry(entry).is_some()
        })
        .and_then(|entry| entry.get("id").and_then(Value::as_str))
        .map(str::to_owned);
    if let Some(model_id) = &fixed_model_id {
        if persisted.contains_key("variant") {
            // The storage boundary shallow-merges this canonical payload over the old one.
            merged.insert("variant".to_owned(), Value::Null);
        }
        if merged.get("model") == persisted.get("model") {
            sceneworks_core::source_precision::clear_precision_selectors(
                persisted_source_options.to_mut(),
            );
            if let Some(binding) = &mut frozen_portable_binding {
                use sceneworks_core::model_artifacts::portable_binding::PortableJobBinding;
                let frozen: PortableJobBinding =
                    serde_json::from_value(binding.clone()).map_err(|error| {
                        ApiError::bad_request(format!("Invalid saved source binding: {error}"))
                    })?;
                *binding = serde_json::to_value(
                    frozen
                        .with_fixed_source_precision(model_id)
                        .map_err(|error| ApiError::bad_request(error.to_string()))?,
                )
                .map_err(|error| ApiError::internal(error.to_string()))?;
            }
        }
    }
    // A duplicate with an explicitly changed source selection is a new admission. Only a
    // server-canonicalized carrier can take this path; retries and prompt-only duplicates keep
    // the original frozen source even if the catalog has changed since their first admission.
    let fresh_portable_selection = !retry
        && canonical_selection
        && frozen_portable_binding.is_some()
        && crate::portable_admission::portable_authored_options(&merged)
            != crate::portable_admission::portable_authored_options(&persisted_source_options);
    // A job canceled or failed while its model files were still being verified (SW-7527) froze no
    // bytes: unlike a historical job, its replay is admitted afresh, exactly as a new submission.
    let historical_new_selection = !retry
        && !unverified
        && frozen_portable_binding.is_none()
        && merged.get("model") != persisted.get("model");
    let historical_same_selection = frozen_portable_binding.is_none()
        && !unverified
        && !historical_new_selection
        && !sceneworks_core::model_artifacts::portable_binding::model_free_job(&job_type, &merged)
        && crate::portable_admission::portable_authored_options(&merged)
            == crate::portable_admission::portable_authored_options(&persisted_source_options);
    if historical_same_selection {
        crate::portable_admission::validate_historical_source_carrier(state, &persisted, &merged)
            .await?;
    }
    if let Some(frozen) = &frozen_portable_binding {
        let license_acknowledged = merged
            .get(crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY)
            .and_then(Value::as_bool)
            .unwrap_or(false);
        for entry in [
            merged.get("modelManifestEntry"),
            merged.get("baseModelManifestEntry"),
        ]
        .into_iter()
        .flatten()
        .chain(
            merged
                .get("modelManifestEntries")
                .and_then(Value::as_array)
                .into_iter()
                .flatten(),
        ) {
            if let Some(entry) = entry.as_object() {
                crate::models::ensure_inherited_component_licenses_acknowledged(
                    state,
                    entry,
                    license_acknowledged,
                )
                .await?;
            }
        }
        // The persisted carrier was minted by the server at the original admission. Preserve its
        // revision and logical slots across a mutable catalog/HF HEAD change. The frozen replay
        // validator below checks authored choices and re-verifies the exact bound sources against
        // current local paths or worker claims; it never treats these old locators as authority.
        if !fresh_portable_selection {
            let refresh_precision = canonical_selection
                && fixed_model_id.is_some()
                && merged.get("model") == persisted.get("model");
            for key in [
                "modelManifestEntry",
                "baseModelManifestEntry",
                "modelManifestEntries",
            ] {
                if let Some(original) = persisted.get(key) {
                    let restored = match merged.get(key) {
                        Some(current) if key == "modelManifestEntry" && refresh_precision => {
                            restore_replay_source_precision(state, original, current, frozen)
                                .await?
                        }
                        _ => original.clone(),
                    };
                    merged.insert(key.to_owned(), restored);
                } else {
                    merged.remove(key);
                }
            }
        }
    }
    let selected_entry = if canonical_selection {
        merged.get("modelManifestEntry")
    } else {
        None
    };
    let provenance = canonical_model_provenance(state, selected_entry, &merged).await?;
    let historical = historical_same_selection || historical_new_selection;
    // A model-backed capture always yields a binding, so an unbound non-historical replay of a
    // model-backed job can never pass the check below: refuse it before reading any file.
    if frozen_portable_binding.is_none()
        && !historical
        && !unverified
        && !sceneworks_core::model_artifacts::portable_binding::model_free_job(&job_type, &merged)
    {
        return Err(no_historical_portable_binding());
    }
    // A frozen replay re-verifies and keeps its admitted binding; every other replay captures one.
    // Either may outlast the request (SW-7527): the replay is then created `pending_verification`,
    // carrying the frozen binding it replays (or none), and promoted when verification finishes.
    let frozen_replay = frozen_portable_binding
        .clone()
        .filter(|_| !fresh_portable_selection);
    let capture = {
        let state = state.clone();
        let job_type = job_type.clone();
        let payload = merged.clone();
        let requested_gpu = requested_gpu.clone();
        let frozen_replay = frozen_replay.clone();
        let had_frozen = frozen_portable_binding.is_some();
        let source_job_id = job.id.clone();
        async move {
            if let Some(frozen) = frozen_replay {
                verify_frozen_replay(&state, &job_type, &payload, &requested_gpu, &frozen).await?;
                return Ok(Some(frozen));
            }
            let candidate = crate::model_verification::capture_binding_value(
                state.clone(),
                job_type,
                payload,
                requested_gpu,
            )
            .await?;
            if had_frozen {
                // Only a fresh duplicate selection reaches a capture with a frozen binding. The
                // store refuses a rebind whose authored choices did not change; a rebind that
                // finishes in the background is checked here against the same stored binding.
                check_rebind_changed_choices(&state, source_job_id, candidate.as_ref()).await?;
            } else if candidate.is_some() && !historical && !unverified {
                return Err(no_historical_portable_binding());
            }
            Ok(candidate)
        }
    };
    let admitted = crate::model_verification::admit(state, capture).await?;
    let binding_now = match &admitted {
        crate::model_verification::AdmittedBinding::Ready(binding) => binding.clone(),
        crate::model_verification::AdmittedBinding::Pending(_) => frozen_replay,
    };
    Ok((
        merged,
        provenance,
        download_binding,
        ReplayBinding {
            binding: binding_now,
            admitted,
        },
        fresh_portable_selection,
    ))
}

/// The portable binding a retry or duplicate creates its job with, and whether its model-file
/// verification is still running (SW-7527).
pub(crate) struct ReplayBinding {
    /// Written with the new job: the verified binding, or while verification runs, the frozen
    /// binding a replay keeps (none for a fresh capture).
    binding: Option<Value>,
    admitted: crate::model_verification::AdmittedBinding,
}

impl ReplayBinding {
    fn initial_status(&self) -> Option<JobStatus> {
        self.admitted.initial_status(None)
    }
}

/// A fresh duplicate selection of `source_job_id` rebinds its sources: refuse it when the source
/// is bound and the new capture found no binding, or kept the same authored choices. Shared by the
/// duplicate request and the restart of a duplicate whose verification an API restart interrupted.
pub(crate) async fn check_rebind_changed_choices(
    state: &AppState,
    source_job_id: String,
    candidate: Option<&Value>,
) -> Result<(), ApiError> {
    let previous = store_call(state.clone(), move |store, _timeout| {
        store.portable_model_binding(&source_job_id)
    })
    .await?;
    let Some(previous) = previous else {
        return Ok(());
    };
    match candidate {
        None => Err(source_changed_since_admission()),
        Some(candidate) if previous.get("authoredOptions") == candidate.get("authoredOptions") => {
            Err(ApiError::bad_request(
                "Portable source rebind requires changed authored choices",
            ))
        }
        Some(_) => Ok(()),
    }
}

fn source_changed_since_admission() -> ApiError {
    ApiError::bad_request(
        "The model source changed since this job was admitted. Restore the original source bytes before replaying.",
    )
}

fn no_historical_portable_binding() -> ApiError {
    ApiError::bad_request(
        "This historical job has no portable source binding. Upgrade its manifest before retrying.",
    )
}

/// Re-verify the bytes of a frozen replay binding against the current sources and confirm every
/// route still available is one the original admission froze. Shared by retry/duplicate and the
/// restart of a replay whose verification an API restart interrupted.
pub(crate) async fn verify_frozen_replay(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    frozen: &Value,
) -> Result<(), ApiError> {
    let typed: sceneworks_core::model_artifacts::portable_binding::PortableJobBinding =
        serde_json::from_value(frozen.clone()).map_err(|error| {
            ApiError::bad_request(format!("Invalid saved source binding: {error}"))
        })?;
    let actual = crate::portable_admission::validate_frozen_replay_binding(
        state,
        job_type,
        payload,
        requested_gpu,
        &typed,
    )
    .await?;
    let actual = serde_json::to_value(actual).map_err(|error| {
        ApiError::internal(format!("Serialize portable model binding: {error}"))
    })?;
    if portable_replay_matches_frozen(frozen, &actual, true)? {
        Ok(())
    } else {
        Err(source_changed_since_admission())
    }
}

pub(crate) fn validate_ltx_clip_replay(
    persisted: &JsonObject,
    changes: &JsonObject,
) -> Result<(), ApiError> {
    let key = sceneworks_core::training::ltx_clip::PREPARATION_KEY;
    if changes.contains_key(key) {
        return Err(ApiError::bad_request(
            "LTX-2.5 clip preparation is resolved from the saved dataset.",
        ));
    }
    if persisted.contains_key(key) {
        if changes.keys().any(|field| field != "plan") {
            return Err(ApiError::bad_request(
                "Start a new Training Studio job to change a saved clip run.",
            ));
        }
        if let Some(plan) = changes.get("plan") {
            // The normal retry route may change only the resume switch on the frozen plan.
            if !persisted.get("plan").is_some_and(|saved| {
                sceneworks_core::training::same_training_plan_except_resume(saved, plan)
            }) {
                return Err(ApiError::bad_request("Start a new Training Studio job to change the saved clips or training settings."));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod ltx_clip_replay_tests {
    use super::*;

    #[test]
    fn replay_keeps_server_preparation_and_its_training_inputs_frozen() {
        let persisted = json!({"ltxClipPreparation":{"workflow":"t2v_lora"}, "plan":{
            "config":{"advanced":{"ltxWorkflow":"t2v_lora"}}, "dataset":{"items":[{"caption":"original"}]}
        }}).as_object().unwrap().clone();
        assert!(validate_ltx_clip_replay(&persisted, &JsonObject::new()).is_ok());
        let mut plan = persisted["plan"].clone();
        plan["config"]["advanced"]["resume"] = json!(false);
        assert!(
            validate_ltx_clip_replay(&persisted, json!({"plan":plan}).as_object().unwrap()).is_ok()
        );
        let mut other_controls = plan.clone();
        other_controls["config"]["advanced"]["ltxVideo"] =
            json!({"conditions":[{"type":"firstFrame"}]});
        assert!(validate_ltx_clip_replay(
            &persisted,
            json!({"plan":other_controls}).as_object().unwrap()
        )
        .is_err());
        let mut changed_shape = plan.clone();
        changed_shape["config"]["advanced"] = Value::Null;
        assert!(validate_ltx_clip_replay(
            &persisted,
            json!({"plan":changed_shape}).as_object().unwrap()
        )
        .is_err());
        plan["dataset"]["items"][0]["caption"] = json!("changed");
        for change in [
            json!({"plan":plan}),
            json!({"ltxClipPreparation":null}),
            json!({"dryRun":true}),
        ] {
            assert!(validate_ltx_clip_replay(&persisted, change.as_object().unwrap()).is_err());
        }
        assert!(validate_ltx_clip_replay(
            &JsonObject::new(),
            json!({"ltxClipPreparation":{}}).as_object().unwrap()
        )
        .is_err());
    }
}

/// New source facts can migrate a saved carrier only after verifying their frozen byte identity.
/// The saved entry still owns every locator, component slot, and plan field used for replay.
async fn restore_replay_source_precision(
    state: &AppState,
    original: &Value,
    current: &Value,
    frozen: &Value,
) -> Result<Value, ApiError> {
    use sceneworks_core::source_precision::SourcePrecision;

    let mut restored = original.clone();
    let (Some(old), Some(new)) = (restored.as_object_mut(), current.as_object()) else {
        return Ok(restored);
    };
    let Some(precision) = SourcePrecision::for_entry(new) else {
        return Ok(restored);
    };
    if SourcePrecision::for_entry(old).is_some() {
        return Ok(restored);
    }
    let conflict = || {
        ApiError::model_artifact_conflict(
            "Cannot verify source precision for the frozen replay model.".to_owned(),
            "model_artifact_incomplete",
        )
    };
    if [
        "id",
        "type",
        "family",
        "catalogScope",
        "importSourceShape",
        "importPlan",
    ]
    .into_iter()
    .any(|key| old.get(key) != new.get(key))
    {
        return Err(conflict());
    }
    let format = new.get("importQuantFormat").ok_or_else(conflict)?;
    old.insert("importQuantFormat".to_owned(), format.clone());
    if !SourcePrecision::for_entry(old).is_some_and(|old| old.format() == precision.format()) {
        return Err(conflict());
    }
    let frozen = serde_json::from_value(frozen.clone())
        .map_err(|error| ApiError::bad_request(format!("Invalid saved source binding: {error}")))?;
    crate::portable_admission::verify_replay_precision_source(state, current, &frozen).await?;
    SourcePrecision::project(old);
    Ok(restored)
}

/// Replay validation may find only a subset of the original frozen routes currently available.
/// Every accepted route must retain the original bytes and authored intent; the persisted job
/// continues carrying the original envelope so later worker availability can recover.
fn portable_replay_matches_frozen(
    frozen: &Value,
    candidate: &Value,
    allow_route_subset: bool,
) -> Result<bool, ApiError> {
    use sceneworks_core::model_artifacts::portable_binding::PortableJobBinding;
    let frozen: PortableJobBinding = serde_json::from_value(frozen.clone())
        .map_err(|error| ApiError::bad_request(format!("Invalid saved source binding: {error}")))?;
    frozen
        .validate()
        .map_err(|error| ApiError::bad_request(format!("Invalid saved source binding: {error}")))?;
    let candidate: PortableJobBinding =
        serde_json::from_value(candidate.clone()).map_err(|error| {
            ApiError::bad_request(format!("Invalid replay source binding: {error}"))
        })?;
    candidate.validate().map_err(|error| {
        ApiError::bad_request(format!("Invalid replay source binding: {error}"))
    })?;
    if !allow_route_subset {
        return Ok(frozen == candidate);
    }
    Ok(frozen.authored_options == candidate.authored_options
        && candidate
            .routes
            .iter()
            .all(|(key, route)| frozen.routes.get(key) == Some(route)))
}

/// Accept only the entry returned by an actual server canonicalizer. Presence in an incoming or
/// persisted payload is not evidence of its origin and is never a fallback for this argument.
async fn canonical_model_provenance(
    state: &AppState,
    entry: Option<&Value>,
    payload: &JsonObject,
) -> Result<Option<Value>, ApiError> {
    let Some(entry) = entry.and_then(Value::as_object) else {
        return Ok(None);
    };
    crate::models::ensure_inherited_component_licenses_acknowledged(
        state,
        entry,
        payload
            .get(crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY)
            .and_then(Value::as_bool)
            .unwrap_or(false),
    )
    .await?;
    sceneworks_core::model_artifacts::provenance::resolved_model_provenance(
        &state.settings.data_dir,
        entry,
    )
    .map_err(ApiError::bad_request)
}

/// The server-owned marker recording that `advanced.mlxQuantize` was frozen by
/// [`freeze_minimax_h3_image_implicit_tier`] rather than chosen by the user.
const MLX_QUANTIZE_FROZEN_KEY: &str = "mlxQuantizeFrozen";

/// MiniMax-H3-Image renders an unselected request from its densest installed tier (bf16, q8, q4;
/// the worker's `minimax_h3_image::resolve_tier_dir`). It does not declare
/// `mlx.standardTierLayout` (its tiers are the upstream snapshot root plus a re-host's `{tier}/`,
/// not one turnkey's `q4/ q8/ bf16/`), so portable admission's implicit standard-tier rule does not
/// apply and the binding would freeze the catalog's bf16 default. Freeze the installed tier into
/// the request instead, as the explicit `advanced.mlxQuantize` the loader, the binding and the
/// worker's portable guard all read, so the three select one tier. The tier is the render loader's
/// own choice (`minimax_h3_image_installed_render_tier`), so a partial install cannot read as one
/// tier here and another there.
///
/// A frozen tier is marked `advanced.mlxQuantizeFrozen`, which only this function sets. Every pass
/// drops a marked value (and any marker a client sent) before judging the request, so a retry or
/// duplicate re-freezes against what is installed now, and a duplicate that switches to another
/// model does not carry the frozen tier as if the user had picked it. A tier the user chose is
/// never marked and is left unchanged; so is a host with no tier installed.
fn freeze_minimax_h3_image_implicit_tier(
    state: &AppState,
    job_type: &JobType,
    model_id: &str,
    entry: &Value,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    if let Some(advanced) = payload.get_mut("advanced").and_then(Value::as_object_mut) {
        if advanced
            .remove(MLX_QUANTIZE_FROZEN_KEY)
            .is_some_and(|marker| marker.as_bool() == Some(true))
        {
            advanced.remove("mlxQuantize");
        }
    }
    if model_id != sceneworks_core::contracts::MINIMAX_H3_IMAGE_MODEL_ID
        || !matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit)
        || sceneworks_core::model_artifacts::artifact_selection::requested_runtime_variant(payload)
            .is_some()
    {
        return Ok(());
    }
    let Some(bits) = sceneworks_core::minimax_h3_image::minimax_h3_image_installed_render_tier(
        &state.settings.data_dir,
        entry,
    )
    .map(|tier| match tier {
        "q4" => 4,
        "q8" => 8,
        _ => 0,
    }) else {
        return Ok(());
    };
    let advanced = payload
        .entry("advanced".to_owned())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("advanced must be an object"))?;
    advanced.insert("mlxQuantize".to_owned(), json!(bits));
    advanced.insert(MLX_QUANTIZE_FROZEN_KEY.to_owned(), json!(true));
    Ok(())
}

/// Resolve and stamp the authoritative catalog entry at every image-job creation boundary.
///
/// The typed image route, raw Batch Detail route, retry, and duplicate all reach this seam. That is
/// security-sensitive for imported/custom models: scheduling uses the entry's family and installed
/// path hints, and the native workers then confine the resulting path before opening it. A caller may
/// choose the catalog model id, but may never replace the server-owned entry that proves what that id
/// means. Keeping this post-merge also prevents `payloadChanges` from reopening that trust boundary.
///
/// Historical raw `image_detail` jobs without an explicit model remain untouched. They predate model
/// metadata hydration and are used by the public queue/claim contract; stamping an empty entry and a
/// tier selector into that shape neither helps the worker nor preserves the contract. The shipped
/// Batch Detail request names `realvisxl`, so a real request resolves a non-empty entry below.
pub(crate) async fn canonicalize_image_model_payload(
    state: &AppState,
    job_type: &JobType,
    payload: &mut JsonObject,
) -> Result<Option<Value>, ApiError> {
    canonicalize_image_model_payload_with_replay_changes(state, job_type, payload, None).await
}

async fn canonicalize_image_model_payload_with_replay_changes(
    state: &AppState,
    job_type: &JobType,
    payload: &mut JsonObject,
    replay_changes: Option<&JsonObject>,
) -> Result<Option<Value>, ApiError> {
    if !matches!(
        job_type,
        JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail
    ) {
        return Ok(None);
    }

    let Some(model_id) = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned)
    else {
        if matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
            return Err(ApiError::bad_request("model is required"));
        }
        reject_image_detail_packed_tier(payload)?;
        // Never forward CATALOG metadata that cannot be tied to an explicit catalog id — a forged
        // entry is the thing this drop exists to destroy, and the established `{}` contract stays
        // exact.
        //
        // The server-resolved text encoder is the one exception, and it is not an exception to the
        // rule so much as a different kind of value: `resolvedTextEncoder` is written by the API
        // itself when it resolves the client's opaque option id, it is worker-private rather than
        // client-authored, and the worker claim is required to retain it (sc-18314). Dropping it
        // here would silently strip a resolution the client never supplied and could not forge,
        // and would leave the public projection with nothing to key its path redaction on — so the
        // private path would then survive in any sibling payload field instead of being scrubbed.
        // Keep only that sub-object; everything else in the entry still goes.
        let resolved_text_encoder = payload
            .get_mut("modelManifestEntry")
            .and_then(Value::as_object_mut)
            .and_then(|entry| entry.remove("resolvedTextEncoder"));
        payload.remove("modelManifestEntry");
        if let Some(resolution) = resolved_text_encoder {
            payload.insert(
                "modelManifestEntry".to_owned(),
                Value::Object(serde_json::Map::from_iter([(
                    "resolvedTextEncoder".to_owned(),
                    resolution,
                )])),
            );
        }
        return Ok(None);
    };
    validate_model_id(&model_id)?;
    sceneworks_core::request_validation::reject_retired_model_identity("model", &model_id)
        .map_err(retired_model_error)?;

    // A retried/duplicated request for a trained checkpoint was aliased onto its engine model at
    // create time; re-resolve from the checkpoint the user picked so the alias is re-derived from
    // the catalog (never trusted from the stored payload). The recorded checkpoint is honoured ONLY
    // while `model` is still that checkpoint's engine: a duplicate that picked another model, or a
    // client-authored key naming something that is not a trained checkpoint of `model`, drops the
    // key and resolves `model` itself.
    let requested_checkpoint = payload
        .get(crate::iris_training::CHECKPOINT_MODEL_ID_KEY)
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut honoured_checkpoint = None;
    if let Some(checkpoint) = requested_checkpoint {
        validate_model_id(&checkpoint)?;
        let entry = project_image_manifest_for_worker(
            crate::models::resolve_model_manifest_entry(state, &checkpoint).await?,
        );
        let engine = entry
            .as_object()
            .and_then(crate::iris_training::trained_checkpoint_engine_model);
        if engine == Some(model_id.as_str()) {
            honoured_checkpoint = Some((checkpoint, entry));
        } else {
            payload.remove(crate::iris_training::CHECKPOINT_MODEL_ID_KEY);
        }
    }
    let (model_id, mut model_manifest_entry) = match honoured_checkpoint {
        Some(resolved) => resolved,
        None => {
            let entry = project_image_manifest_for_worker(
                crate::models::resolve_model_manifest_entry(state, &model_id).await?,
            );
            (model_id, entry)
        }
    };
    // A trained Iris full-model export renders through the `iris_3b` generation engine on its own
    // backbone directory (sc-25685/sc-25686).
    if let Some(engine_entry) = crate::iris_training::alias_trained_checkpoint(
        state,
        &model_id,
        &model_manifest_entry,
        payload,
    )
    .await?
    {
        model_manifest_entry = engine_entry;
    } else {
        payload.remove(crate::iris_training::CHECKPOINT_MODEL_ID_KEY);
    }
    if matches!(job_type, JobType::ImageDetail)
        && !model_manifest_entry
            .as_object()
            .is_some_and(|entry| !entry.is_empty())
    {
        return Err(ApiError::bad_request(format!(
            "image_detail model '{model_id}' was not found in the model catalog"
        )));
    }

    if let Some(entry) = model_manifest_entry.as_object() {
        sceneworks_core::source_precision::canonicalize_for_entry(payload, entry, replay_changes)?;
    }
    // Tier capability does not certify an installable artifact. This check is shared by create,
    // retry and duplicate after resolving the authoritative catalog (never caller metadata).
    let empty = JsonObject::new();
    let advanced = payload
        .get("advanced")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    if let Some(reason) = sceneworks_core::image_request::flux3_catalog_tier_refusal(
        &model_id,
        payload.get("variant").and_then(Value::as_str),
        advanced,
        &model_manifest_entry,
    ) {
        return Err(ApiError::bad_request(reason));
    }
    freeze_minimax_h3_image_implicit_tier(
        state,
        job_type,
        &model_id,
        &model_manifest_entry,
        payload,
    )?;

    if !matches!(job_type, JobType::ImageDetail) {
        if let Some(entry) = model_manifest_entry.as_object() {
            sceneworks_core::request_validation::validate("image", payload, entry)
                .map_err(ApiError::from)?;
        }
    }
    // Every image entry point reaches this post-expansion/post-merge seam.
    sceneworks_core::moss_image::scrub_reports(payload);
    if let Some(entry) = model_manifest_entry.as_object() {
        // Artifact hashing/validation can stream hundreds of MiB. Keep that bounded host I/O
        // off the async request executor, and persist only the fully validated result.
        let data_dir = state.settings.data_dir.clone();
        let tensor_entry = entry.clone();
        let mut tensor_payload = payload.clone();
        *payload = tokio::task::spawn_blocking(move || {
            let tensor_store = ProjectStore::new(data_dir, "api");
            sceneworks_core::moss_image_advanced::canonicalize(
                &tensor_store,
                &mut tensor_payload,
                &tensor_entry,
            )?;
            Ok::<_, String>(tensor_payload)
        })
        .await
        .map_err(|error| ApiError::internal(error.to_string()))?
        .map_err(ApiError::bad_request)?;
        // sc-24215: Supra2-IMG's published interface (text-to-image, 256x256, prompt / seed /
        // guidance / steps / count) — anything else is a 400 here, before a job exists.
        sceneworks_core::supra2::validate_request(payload, entry).map_err(ApiError::bad_request)?;
        if let Some(request) = sceneworks_core::moss_image::native_request(payload, entry)
            .map_err(ApiError::bad_request)?
        {
            if sceneworks_core::moss_image::is_edit(payload) {
                let project_id = payload
                    .get("projectId")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::bad_request("MOSS edit requires projectId"))?
                    .to_owned();
                let ids = sceneworks_core::moss_image::edit_reference_ids(payload)
                    .map_err(ApiError::bad_request)?;
                crate::generation::validate_ordered_image_references(
                    state.clone(),
                    project_id,
                    ids,
                )
                .await?;
                payload
                    .entry("width".to_owned())
                    .or_insert(json!(request.width));
                payload
                    .entry("height".to_owned())
                    .or_insert(json!(request.height));
                payload
                    .entry("negativePrompt".to_owned())
                    .or_insert_with(|| json!(request.negative_prompt.as_deref().unwrap_or("")));
                // Null records an authored random seed; egress replaces it with the actual
                // per-image seed in the persisted recipe, as it does for every generation.
                payload.entry("seed".to_owned()).or_insert(Value::Null);
                let controls =
                    sceneworks_core::moss_image::edit_effective_controls(&model_id, &request)
                        .map_err(ApiError::bad_request)?;
                let advanced = payload
                    .entry("advanced".to_owned())
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .ok_or_else(|| ApiError::bad_request("advanced must be an object"))?;
                for (key, value) in controls {
                    advanced.entry(key).or_insert(value);
                }
                let edit = sceneworks_core::moss_image::edit_options(
                    payload
                        .get("advanced")
                        .and_then(Value::as_object)
                        .unwrap_or(&JsonObject::new()),
                )
                .map_err(ApiError::bad_request)?;
                payload
                    .entry("advanced".to_owned())
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .ok_or_else(|| ApiError::bad_request("advanced must be an object"))?
                    .insert(
                        sceneworks_core::moss_image::EDIT_OPTIONS_KEY.into(),
                        serde_json::to_value(edit)
                            .map_err(|e| ApiError::internal(e.to_string()))?,
                    );
            }
            let options = request
                .extensions
                .moss_image
                .as_ref()
                .and_then(|ext| ext.options.as_ref())
                .expect("MOSS request carries options");
            if matches!(job_type, JobType::ImageDetail) {
                return Err(ApiError::bad_request(
                    "MOSS-Image supports text-to-image generation, not image_detail",
                ));
            }
            payload
                .entry("advanced".to_owned())
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .ok_or_else(|| ApiError::bad_request("advanced must be an object"))?
                .insert(
                    "mossImage".to_owned(),
                    serde_json::to_value(options).map_err(|e| ApiError::internal(e.to_string()))?,
                );

            if let Some(purpose) = sceneworks_core::moss_image::request_purpose(payload, options) {
                let rows = sceneworks_core::model_usage_policy::conditional_component_downloads(
                    &model_manifest_entry,
                    purpose,
                )
                .map_err(|e| ApiError::bad_request(e.to_string()))?;
                for row in rows {
                    if crate::models::pinned_component_presence(&state.settings.data_dir, &row) != sceneworks_core::model_artifacts::artifact_selection::CoRequisitePresence::Installed {
                        let component = row.get("componentId").and_then(Value::as_str).unwrap_or("selected component");
                        return Err(ApiError::bad_request(format!("MOSS-Image {component} missing or incomplete at its frozen revision; install via /api/v1/models/{model_id}/conditional-components/{purpose}/download")));
                    }
                }
            }
            let installed = |row: &Value| {
                crate::models::pinned_component_presence(&state.settings.data_dir, row)
                    == sceneworks_core::model_artifacts::artifact_selection::CoRequisitePresence::Installed
            };
            let head = sceneworks_core::moss_image::enhancer_head_rows(entry);
            if sceneworks_core::moss_image::enhances_prompt(payload)
                && (head.is_empty() || !head.iter().all(installed))
            {
                let component = sceneworks_core::moss_image::PROMPT_ENHANCER_COMPONENT;
                let purpose = sceneworks_core::moss_image::PROMPT_ENHANCER_PURPOSE;
                return Err(ApiError::bad_request(format!("MOSS-Image prompt enhancement needs {component} at its frozen revision; install via /api/v1/models/{model_id}/conditional-components/{purpose}/download or turn enhancement off")));
            }
            // Bound whenever installed, so toggling enhancement never changes the load identity.
            model_manifest_entry =
                Value::Object(sceneworks_core::moss_image::with_installed_enhancer_head(
                    sceneworks_core::moss_image::selected_components_for_purpose(
                        entry,
                        sceneworks_core::moss_image::request_purpose(payload, options),
                    )
                    .map_err(ApiError::bad_request)?,
                    entry,
                    installed,
                ));
        }
    }

    // Overwrite rather than merge. The selected id was path-confined above; imported/custom
    // workers independently confine the authoritative entry's `modelPath` / `paths.model` before
    // opening it, preserving the established two-boundary defense.
    payload.insert(
        "modelManifestEntry".to_owned(),
        model_manifest_entry.clone(),
    );
    if matches!(job_type, JobType::ImageDetail)
        && model_manifest_entry
            .as_object()
            .and_then(sceneworks_core::source_precision::SourcePrecision::for_entry)
            .is_none()
    {
        canonicalize_image_detail_dense_tier(payload)?;
    }
    Ok(Some(model_manifest_entry))
}

/// Project catalog-only, request-scoped components out of the generic image worker payload.
///
/// The shared SDXL OpenPose checkpoint is a soft install companion so Model Manager can provision
/// and repair it alongside each supported backbone. It is not a descriptor-required component and
/// must never be staged by ordinary txt2img, edit, or Batch Detail jobs. The dedicated
/// `sdxl_control` pose route owns its strict authority tuple and resolves that exact component
/// synchronously from the pinned cache before load, so forwarding this catalog row to unrelated
/// jobs only broadens their worker-visible artifact set without helping the pose route.
///
/// Keep every other soft component: selected decoders and other request-specific features resolve
/// their own authored component ids from this worker-private entry.
pub(crate) fn project_image_manifest_for_worker(mut entry: Value) -> Value {
    if let Some(downloads) = entry.get_mut("downloads").and_then(Value::as_array_mut) {
        downloads.retain(|download| {
            !(download.get("coRequisite").and_then(Value::as_bool) == Some(true)
                && download.get("required").and_then(Value::as_str) == Some("soft")
                && download.get("componentId").and_then(Value::as_str)
                    == Some("controlnet_openpose"))
        });
    }
    entry
}

#[cfg(not(target_os = "macos"))]
fn canonicalize_image_detail_dense_tier(payload: &mut JsonObject) -> Result<(), ApiError> {
    // Candle's SDXL detail provider supports only the dense bf16 base. Batch Detail does not expose
    // a tier picker, so the API owns this selector. Reject all three packed carriers the image
    // product surface can emit instead of silently converting a caller's explicit request.
    reject_image_detail_packed_tier(payload)?;
    let advanced = payload
        .entry("advanced".to_owned())
        .or_insert_with(|| json!({}));
    let advanced = advanced
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("image_detail advanced must be an object"))?;

    advanced.remove("convRot");
    advanced.remove("quantTier");
    advanced.remove("mlxQuantizeExplicit");
    advanced.insert("mlxQuantize".to_owned(), Value::from(0));
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn reject_image_detail_packed_tier(payload: &JsonObject) -> Result<(), ApiError> {
    reject_image_detail_packed_tier_for_candle(payload)
}

#[cfg(any(not(target_os = "macos"), test))]
fn reject_image_detail_packed_tier_for_candle(payload: &JsonObject) -> Result<(), ApiError> {
    use sceneworks_core::resolved_options::{RouteField, RouteOptionFacts};
    if payload
        .get("advanced")
        .is_some_and(|advanced| !advanced.is_object() && !advanced.is_null())
    {
        // `canonicalize_image_detail_dense_tier` refuses a non-object `advanced` itself.
        return Ok(());
    }
    let options = RouteOptionFacts::from_payload_syntax(payload);
    if options.mlx_quantize == RouteField::Invalid {
        return Err(ApiError::bad_request(
            "image_detail advanced.mlxQuantize must be an integer",
        ));
    }
    if options.conv_rot == RouteField::Invalid {
        return Err(ApiError::bad_request(
            "image_detail advanced.convRot must be a boolean",
        ));
    }
    if options.quant_tier == RouteField::Invalid {
        return Err(dense_image_detail_error());
    }
    // Judge the tier admission selects (the top-level `variant`, then `quantTier`, then the
    // `mlxQuantize` bit count) and its ConvRot choice, so a packed `variant` cannot slip past a
    // refusal its advanced spelling would trigger, and a dense `variant` outranks a packed carrier.
    let packed = options.conv_rot_selected()
        || options
            .requested_runtime_variant(options.variant.as_deref())
            .is_some_and(|tier| tier != "bf16");
    if packed {
        return Err(dense_image_detail_error());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn canonicalize_image_detail_dense_tier(_payload: &mut JsonObject) -> Result<(), ApiError> {
    // Batch Detail's MLX route retains its established platform-specific quant semantics.
    Ok(())
}

#[cfg(target_os = "macos")]
fn reject_image_detail_packed_tier(_payload: &JsonObject) -> Result<(), ApiError> {
    Ok(())
}

#[cfg(any(not(target_os = "macos"), test))]
fn dense_image_detail_error() -> ApiError {
    ApiError::bad_request(
        "Candle image_detail requires the dense bf16 model tier; packed quant selectors are unsupported",
    )
}

enum FetchingLicenseValidation {
    FreshSubmission,
    Replay,
    VerifiedCatalogReplay,
}

fn is_license_gated_fetching_job(job_type: &JobType) -> bool {
    matches!(
        job_type,
        JobType::ModelDownload
            | JobType::ModelImport
            | JobType::ModelConvert
            | JobType::LoraDownload
            | JobType::LoraImport
    )
}

/// Refuse a retry/duplicate whose effective model, engine or video mode is retired. The patch wins
/// over the recorded payload, so a caller who explicitly picks a supported replacement is admitted
/// (and then validated like any fresh request); the server-derived carriers of the recorded model
/// are not consulted once the patch names a different model.
fn reject_retired_replay_identity(
    job_type: &JobType,
    recorded: &JsonObject,
    changes: &JsonObject,
) -> Result<(), ApiError> {
    let mut requested = recorded.clone();
    if changes
        .get("model")
        .is_some_and(|model| Some(model) != recorded.get("model"))
    {
        for key in [
            "modelManifestEntry",
            "baseModelManifestEntry",
            "modelManifestEntries",
            "checkpointModelId",
        ] {
            requested.remove(key);
        }
    }
    requested.extend(changes.clone());
    sceneworks_core::request_validation::reject_retired_model_job(job_type, &requested)
        .map_err(retired_model_error)
}

pub(crate) fn retired_model_error(
    error: sceneworks_core::request_validation::ValidationRefusal,
) -> ApiError {
    ApiError::typed(
        StatusCode::BAD_REQUEST,
        error.detail,
        error.code,
        *error.context,
    )
}

/// Jobs created through the raw queue route do not pass a typed request validator. Keep this
/// inventory aligned with worker payload fields that reach filesystem model resolution:
/// `image_upscale`, `image_detail`, and `prompt_refine` consume `model`; the model-management jobs
/// consume `modelId`, and `model_convert.outputDir` selects its final install location. Other raw
/// job payloads may contain descriptive model metadata, but are deliberately absent unless that
/// field selects a filesystem path.
///
/// `async` since sc-17227: the licence-acknowledgment check on the fetching job types awaits the
/// catalog. Both call sites (`create_job`, and the retry/duplicate path) must `.await` it.
async fn validate_raw_job_payload(
    state: &AppState,
    job_type: &JobType,
    payload: &mut JsonObject,
    license_validation: FetchingLicenseValidation,
) -> Result<(), ApiError> {
    sceneworks_core::request_validation::reject_retired_model_job(job_type, payload)
        .map_err(retired_model_error)?;
    if matches!(job_type, JobType::ModelConvert)
        && payload
            .get("quantizeOnly")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    {
        return Err(ApiError::bad_request(
            crate::models::QUANTIZE_ONLY_UNSUPPORTED,
        ));
    }
    if matches!(
        job_type,
        JobType::ImageDetail
            | JobType::ModelConvert
            | JobType::DatasetAnalysis
            | JobType::TrainingCaption
    ) {
        let kind = sceneworks_core::request_validation::kind_for_job(job_type)
            .expect("registered source utility");
        sceneworks_core::request_validation::validate_shape(kind, payload)
            .map_err(ApiError::from)?;
    }
    if matches!(
        job_type,
        JobType::ImageUpscale | JobType::ImageDetail | JobType::PromptRefine
    ) {
        validate_payload_model(payload)?;
    }
    if matches!(job_type, JobType::ImageUpscale) {
        validate_image_upscale_engine_controls(payload)?;
    }
    if matches!(
        job_type,
        JobType::ModelDownload | JobType::ModelImport | JobType::ModelConvert
    ) {
        validate_payload_model_id(payload)?;
    }
    if matches!(job_type, JobType::ModelDownload) {
        if let Some(identity) = sceneworks_core::managed_file::authoritative_job_identity(payload)
            .map_err(ApiError::bad_request)?
        {
            identity.stamp(payload);
        }
    }
    if matches!(job_type, JobType::ImageDepth) {
        crate::depth_jobs::validate_raw_image_depth_payload(payload)?;
    }
    if matches!(job_type, JobType::ImageDlss5) {
        sceneworks_core::dlss5::ImageDlss5JobPayload::from_job_payload(payload)
            .map_err(ApiError::bad_request)?;
    }
    // A trained Iris depth / restoration model named by `irisModel` (sc-25687 / sc-25688) must be a
    // registered model of that task.
    let trained = match job_type {
        JobType::ImageDepth => {
            sceneworks_core::depth_map::ImageDepthJobPayload::from_job_payload(payload)
                .ok()
                .and_then(|request| request.trained_model().map(str::to_owned))
                .map(|model| (model, sceneworks_core::training::iris::IrisObjective::Depth))
        }
        JobType::ImageUpscale => {
            sceneworks_core::image_restoration::parse_iris_restore_model(payload)
                .map_err(ApiError::bad_request)?
                .map(|model| {
                    (
                        model,
                        sceneworks_core::training::iris::IrisObjective::Restoration,
                    )
                })
        }
        JobType::ImageGenerate | JobType::ImageEdit => payload
            .get("upscale")
            .and_then(Value::as_object)
            .map(sceneworks_core::image_restoration::parse_iris_restore_model)
            .transpose()
            .map_err(ApiError::bad_request)?
            .flatten()
            .map(|model| {
                (
                    model,
                    sceneworks_core::training::iris::IrisObjective::Restoration,
                )
            }),
        _ => None,
    };
    if let Some((model, objective)) = trained {
        crate::iris_training::validate_trained_task_model(state, &model, objective).await?;
    }
    // Licence-acknowledgment gate for the FETCHING job types (sc-17227), keyed on the payload's
    // `repo`/`sourceUrl` rather than on a model id.
    //
    // This route enqueues `job_type` + payload VERBATIM: `run_model_download_job` reads `repo` /
    // `files` / `revision` straight out of the payload with no catalog lookup anywhere in between,
    // and `validate_payload_model_id` above only FORMAT-checks `modelId` — which the payload need
    // not carry at all. So a `model_download` posted here fetched `MiniMaxAI/MiniMax-H3` and was
    // answered 201 while the typed `POST /api/v1/models/:id/download` answered 403 for the same
    // bytes. Rejecting the whole job type instead would break retry/duplicate, which re-validate a
    // stored `model_download` payload through this same function. Replays with a private typed
    // binding revalidate the selected catalog entry and current receipt before reaching this gate;
    // unbound replays use this canonical repo check without trusting an old assertion.
    //
    // The LoRA download/import types are in the list because they take the same `repo` + `files`
    // shape through `run_lora_download_job` and would otherwise be the identical bypass wearing a
    // different `job_type`. `/loras/import` applies the SAME predicate on its own typed route
    // (`queue_lora_import_job`) — it fetches whatever repo the caller names and never consults the
    // LoRA catalog for it, so what the catalog happens to declare has no bearing on what that route
    // can reach. `/loras/:id/download` now applies the SAME predicate on its own typed route too
    // (`create_lora_download_job`, `apps/rust-api/src/loras.rs`). The reasoning previously recorded
    // here for exempting it — that it resolves the repo FROM the catalog entry named by the path id
    // and 404s an unknown id, so "a caller cannot point it at a repo" — answered a different
    // question, and sc-17227 overturned it: who CHOOSES the repo is not who is bound by its licence.
    // A catalog LoRA whose `source.repo` names a repo a `requiresLicenseAcknowledgment` model
    // declares was fetched there with no acknowledgment, while the identical `lora_download` job
    // posted to THIS route was answered 403 — the asymmetry, not the reachability, was the defect.
    //
    // `model_convert` is here because it is a fetching job type too, and less obviously so: it
    // names no `repo`, but `resolve_convert_plan`'s LTX arm hands the payload's `baseRepo` to
    // `ensure_ltx_upscaler_cached` → `ensure_hf_files_cached`, and `upscalerFile` is a GLOB — so
    // `"**"` downloads the entire named repo. Adding the job type alone would have been inert;
    // `ensure_job_payload_license_acknowledged` reads `baseRepo`/`sourceRepo` as well as `repo`
    // (`LICENSE_GATED_REPO_PAYLOAD_KEYS`), which is what makes this line bite.
    if is_license_gated_fetching_job(job_type) {
        match license_validation {
            FetchingLicenseValidation::VerifiedCatalogReplay => {}
            FetchingLicenseValidation::FreshSubmission => {
                crate::models::ensure_job_payload_license_acknowledged(state, payload).await?;
            }
            FetchingLicenseValidation::Replay => {
                // Ignore the old assertion only for authorization. Saved import payloads are
                // also committed-request identities and must remain unchanged on retry.
                let mut receipt_view = payload.clone();
                receipt_view.insert(
                    crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY.to_owned(),
                    Value::Bool(false),
                );
                crate::models::ensure_job_payload_license_acknowledged(state, &receipt_view)
                    .await?;
            }
        }
    }
    // sc-24159: the training twin — a hand-built `lora_train`/`control_training` plan naming a
    // licence-bound target (Qwen Image 2.1) must not reach the queue around the typed route's gate.
    if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining) {
        // sc-25907: a base that is deliberately not trainable (the distilled Qwen-Image 2.1 Turbo)
        // is a 400 that says to train on base, before any licence question is asked about it.
        if let Some(error) = crate::training::raw_training_payload_base_error(payload) {
            return Err(error);
        }
        if let Some(error) = crate::training::raw_training_payload_license_error(payload) {
            return Err(error);
        }
        // sc-24161: a hand-built plan whose edit-pair shape contradicts its kernel is refused here,
        // not first discovered by the worker.
        if let Some(error) = crate::training::raw_training_payload_edit_shape_error(payload) {
            return Err(error);
        }
    }
    if matches!(job_type, JobType::ModelConvert) {
        let output_dir = payload
            .get("outputDir")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| ApiError::bad_request("model_convert outputDir must be a string"))?;
        sceneworks_core::training_paths::resolve_model_convert_output(
            &state.settings.data_dir,
            output_dir,
        )
        .map_err(ApiError::bad_request)?;
    }
    Ok(())
}

/// The engine-specific controls of a raw `image_upscale` job (sc-25683, SW-7281).
/// - Iris restoration is sized by `scale` (with `inputSizing` / `colorFix`) and refuses `factor` /
///   `softness` / `seed` and Kandinsky-only keys.
/// - Kandinsky ImageSR 2.0 is sized by `factor` (2 or 4) with `creativity` (`0..=8`) or raw baked
///   `oneStepT` (mutually exclusive), plus optional `overlap` / `tileBatchSize`, and refuses
///   `softness` and Iris-only keys.
/// - Every other engine refuses both Iris-only and Kandinsky-only keys.
///
/// Refusing at submission keeps a control from being silently ignored by the worker (which applies
/// the same rules).
fn validate_image_upscale_engine_controls(payload: &JsonObject) -> Result<(), ApiError> {
    use sceneworks_core::image_restoration::{
        is_iris_engine, parse_iris_restore_params, reject_iris_only_keys,
    };
    use sceneworks_core::kandinsky_imagesr::{
        is_kandinsky_imagesr_engine, parse_kandinsky_imagesr_params, reject_kandinsky_only_keys,
    };
    let engine = payload
        .get("engine")
        .and_then(Value::as_str)
        .unwrap_or("real-esrgan");
    if is_iris_engine(engine) {
        if let Some(key) = ["factor", "softness", "seed"]
            .into_iter()
            .find(|key| payload.get(*key).is_some_and(|value| !value.is_null()))
        {
            return Err(ApiError::bad_request(format!(
                "{key} is not a control of the Iris restoration engine; it is sized by scale"
            )));
        }
        reject_kandinsky_only_keys(payload, engine).map_err(ApiError::bad_request)?;
        parse_iris_restore_params(payload).map_err(ApiError::bad_request)?;
        Ok(())
    } else if is_kandinsky_imagesr_engine(engine) {
        if let Some(factor_val) = payload.get("factor").filter(|v| !v.is_null()) {
            let factor = factor_val.as_u64().ok_or_else(|| {
                ApiError::bad_request("Image upscale supports only factor 2 or 4.")
            })?;
            sceneworks_core::contracts::image_upscale_factor(factor)
                .map_err(ApiError::bad_request)?;
        }
        if payload
            .get("softness")
            .is_some_and(|value| !value.is_null())
        {
            return Err(ApiError::bad_request(
                "softness is not a control of the Kandinsky ImageSR engine; use creativity (0..=8)",
            ));
        }
        reject_iris_only_keys(payload, engine).map_err(ApiError::bad_request)?;
        parse_kandinsky_imagesr_params(payload).map_err(ApiError::bad_request)?;
        Ok(())
    } else {
        reject_iris_only_keys(payload, engine).map_err(ApiError::bad_request)?;
        reject_kandinsky_only_keys(payload, engine).map_err(ApiError::bad_request)
    }
}

/// Generation kinds whose `model` selects weights and therefore reaches worker path resolution.
/// This is deliberately separate from `typed_generation_route`: VQA/interleave have typed routes
/// but need no manifest injection, so the raw-route predicate intentionally excludes them.
fn generation_job_model_is_path_backed(job_type: &JobType) -> bool {
    matches!(
        job_type,
        JobType::ImageGenerate
            | JobType::ImageEdit
            | JobType::ImageVqa
            | JobType::ImageInterleave
            | JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace
            | JobType::AudioGenerate
    )
}

fn validate_payload_model(payload: &JsonObject) -> Result<(), ApiError> {
    if let Some(model) = payload.get("model") {
        let model = model
            .as_str()
            .ok_or_else(|| ApiError::bad_request("model must be a string"))?;
        validate_model_id(model)?;
    }
    Ok(())
}

fn validate_payload_model_id(payload: &JsonObject) -> Result<(), ApiError> {
    if let Some(model_id) = payload.get("modelId") {
        let model_id = model_id
            .as_str()
            .ok_or_else(|| ApiError::bad_request("modelId must be a string"))?;
        validate_model_id(model_id)?;
    }
    Ok(())
}

/// Clear completed items from the queue (sc-12231, issue #1556). Soft-hides every
/// terminal (completed / failed / canceled / interrupted) job so it drops off the
/// operator's queue list + counts, optionally scoped to one project via the
/// request body. The job rows are kept so the Generation Stats feed and the
/// generated assets are untouched (see `JobsStore::clear_terminal_jobs`). Returns
/// the cleared ids so the client can prune them from its live queue immediately.
pub(crate) async fn clear_jobs(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<ClearJobsRequest>,
) -> Result<Json<ClearJobsResponse>, ApiError> {
    let cleared_ids = store_call(state.clone(), move |store, _timeout| {
        store.clear_terminal_jobs(payload.project_id.as_deref())
    })
    .await?;
    if !cleared_ids.is_empty() {
        publish(&state, "jobs.cleared", &json!({ "ids": &cleared_ids }));
    }
    // Republish the queue so every subscriber's status counts drop the cleared
    // jobs; the acting client also prunes them locally from the returned ids.
    request_queue_publish(&state);
    Ok(Json(ClearJobsResponse {
        cleared: cleared_ids.len(),
        cleared_ids,
        extra: Default::default(),
    }))
}

/// Cancel every pending (not-yet-started) item in the queue (sc-13448) — the bulk
/// analog of the per-job cancel fast path. A `queued`, `pending_caption`, or `pending_workflow` job has no
/// worker to acknowledge the cancel, so each is flipped straight to terminal
/// `canceled` in one pass (see `JobsStore::cancel_pending_jobs`), optionally scoped
/// to one project via the request body (matching the queue's project filter). Active
/// (worker-owned) jobs are left untouched — those cancel one at a time so the owning
/// worker acknowledges. Broadcasts `job.updated` per canceled job so every SSE client
/// flips the card, plus one queue refresh, and returns the updated snapshots so the
/// acting client updates instantly.
pub(crate) async fn cancel_pending_jobs(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<CancelPendingJobsRequest>,
) -> Result<Json<CancelPendingJobsResponse>, ApiError> {
    let jobs = store_call(state.clone(), move |store, _timeout| {
        store.cancel_pending_jobs(payload.project_id.as_deref())
    })
    .await?;
    crate::catalogs::local_videos::reclaim_terminal_motion_frames(&state, &jobs).await;
    let mut cascade_error = None;
    // Per-job `job.updated` so every subscriber's card flips to Cancelled (the queue
    // summary alone only updates counts, not individual cards), then one queue refresh
    // for the status counts. The pending set is bounded by what a user queued, so the
    // fan-out is small.
    for job in &jobs {
        if let Err(error) =
            crate::generation::cascade_cancel_vector_prompt_workflow(&state, job).await
        {
            cascade_error.get_or_insert(error);
        }
        publish(&state, "job.updated", job);
    }
    request_queue_publish(&state);
    if let Some(error) = cascade_error {
        return Err(error);
    }
    Ok(Json(CancelPendingJobsResponse {
        canceled: jobs.len(),
        jobs: public_job_snapshots(jobs),
        extra: Default::default(),
    }))
}

/// Upper bound on `POST /api/v1/jobs/cancel`'s id list (the same cap as prioritize). A larger
/// batch is sent in several requests by the client.
const MAX_CANCEL_SELECTION: usize = 500;

/// Cancel an explicit set of jobs in one request — Image Studio's batch Stop. One store
/// transaction cancels each listed job exactly as [`cancel_job`] would (pending jobs go
/// straight to `canceled`, worker-owned jobs get a cooperative cancel request, terminal jobs
/// are returned unchanged, unknown ids are skipped), then one `job.updated` per job and ONE
/// queue refresh. The batch used to send one `/jobs/:id/cancel` per job, ~6 at a time, each
/// waiting on its own queue rebuild: a 42-job batch took minutes and starved the browser's
/// connection pool.
pub(crate) async fn cancel_jobs(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<CancelJobsRequest>,
) -> Result<Json<CancelJobsResponse>, ApiError> {
    if payload.job_ids.len() > MAX_CANCEL_SELECTION {
        return Err(ApiError::bad_request(format!(
            "At most {MAX_CANCEL_SELECTION} jobs can be canceled at once"
        )));
    }
    let job_ids = payload
        .job_ids
        .into_iter()
        .filter(|job_id| !job_id.trim().is_empty())
        .collect::<Vec<_>>();
    let jobs = store_call(state.clone(), move |store, _timeout| {
        store.cancel_jobs(&job_ids)
    })
    .await?;
    crate::catalogs::local_videos::reclaim_terminal_motion_frames(&state, &jobs).await;
    let mut cascade_error = None;
    for job in &jobs {
        if let Err(error) =
            crate::generation::cascade_cancel_vector_prompt_workflow(&state, job).await
        {
            cascade_error.get_or_insert(error);
        }
        publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    }
    if !jobs.is_empty() {
        request_queue_publish(&state);
    }
    if let Some(error) = cascade_error {
        return Err(error);
    }
    Ok(Json(CancelJobsResponse {
        canceled: jobs.len(),
        jobs: public_job_snapshots(jobs),
        extra: Default::default(),
    }))
}

/// Move selected not-yet-started jobs to the front of the worker queue. The store applies the
/// change under the same immediate transaction used for claims, so a worker either claims a job
/// first (and it is ignored here) or observes its new rank — there is no preemption race. Prompt
/// refinement uses the same rank mechanism automatically when it is created.
pub(crate) async fn prioritize_jobs(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<PrioritizeJobsRequest>,
) -> Result<Json<PrioritizeJobsResponse>, ApiError> {
    const MAX_PRIORITY_SELECTION: usize = 500;
    if payload.job_ids.is_empty() {
        return Err(ApiError::bad_request("Select at least one queued job"));
    }
    if payload.job_ids.len() > MAX_PRIORITY_SELECTION {
        return Err(ApiError::bad_request(format!(
            "At most {MAX_PRIORITY_SELECTION} jobs can be prioritized at once"
        )));
    }

    let job_ids = payload
        .job_ids
        .into_iter()
        .filter(|job_id| !job_id.trim().is_empty())
        .collect::<Vec<_>>();
    if job_ids.is_empty() {
        return Err(ApiError::bad_request("Select at least one queued job"));
    }

    let jobs = store_call(state.clone(), move |store, _timeout| {
        store.prioritize_jobs(&job_ids)
    })
    .await?;
    for job in &jobs {
        publish(&state, "job.updated", job);
    }
    if !jobs.is_empty() {
        request_queue_publish(&state);
    }
    Ok(Json(PrioritizeJobsResponse {
        prioritized: jobs.len(),
        jobs,
        extra: Default::default(),
    }))
}

/// Clear a single completed item from the queue (sc-12231, issue #1556) — the
/// per-card "×" dismiss. Soft-hides one terminal job (see `JobsStore::clear_job`)
/// so it drops off the queue list + counts while its row (and generated assets)
/// stay put. Rejects a non-terminal job with 400 (cancel an in-flight job
/// instead). Returns the updated snapshot and republishes the queue.
pub(crate) async fn clear_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<JobSnapshot>, ApiError> {
    let job = store_call(state.clone(), move |store, _timeout| {
        store.clear_job(&job_id)
    })
    .await?;
    publish(&state, "jobs.cleared", &json!({ "ids": [job.id.clone()] }));
    request_queue_publish(&state);
    Ok(Json(public_job_snapshot(job)))
}

pub(crate) async fn update_job_progress(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    ApiJson(payload): ApiJson<ProgressRequest>,
) -> Result<Json<JobSnapshot>, ApiError> {
    let progress = number_to_f64(&payload.progress, "progress")?;
    let eta_seconds = optional_number_to_f64(payload.eta_seconds.as_ref(), "etaSeconds")?;
    let peak_gpu_memory_pct =
        optional_number_to_f64(payload.peak_gpu_memory_pct.as_ref(), "peakGpuMemoryPct")?;
    let peak_gpu_load_pct =
        optional_number_to_f64(payload.peak_gpu_load_pct.as_ref(), "peakGpuLoadPct")?;
    let submitted_result = payload.result;
    if submitted_result.as_ref().is_some_and(|result| {
        result.contains_key("executionReceipt")
            || result.contains_key("executionClaimCapability")
            || result.contains_key(sceneworks_core::attempt_staging::ATTEMPT_TOKEN_KEY)
    }) {
        return Err(ApiError::bad_request(
            "Execution receipts and attempt tokens use the private terminal report fields",
        ));
    }
    let submitted_execution_receipt = payload
        .extra
        .get("executionReceipt")
        .cloned()
        .map(serde_json::from_value::<sceneworks_core::execution_receipt::WorkerExecutionReceipt>)
        .transpose()
        .map_err(|error| ApiError::bad_request(format!("Invalid execution receipt: {error}")))?;
    let execution_claim_capability = payload
        .extra
        .get("executionClaimCapability")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let submitted_attempt_id = payload
        .extra
        .get(sceneworks_core::attempt_staging::ATTEMPT_ID_KEY)
        .and_then(Value::as_str)
        .map(str::to_owned);
    let submitted_attempt_token = payload
        .extra
        .get(sceneworks_core::attempt_staging::ATTEMPT_TOKEN_KEY)
        .and_then(Value::as_str)
        .map(str::to_owned);
    let submitted_finalization_key = payload
        .extra
        .get(sceneworks_core::attempt_staging::FINALIZATION_KEY_KEY)
        .and_then(Value::as_str)
        .map(str::to_owned);

    if payload.status == JobStatus::Completed {
        if let (Some(result), Some(worker), Some(attempt), Some(token)) = (
            submitted_result.as_ref(),
            payload.worker_id.as_deref(),
            submitted_attempt_id.as_deref(),
            submitted_attempt_token.as_deref(),
        ) {
            preflight_reported_carry(
                &state,
                &job_id,
                worker,
                attempt,
                token,
                execution_claim_capability.as_deref(),
                result,
            )
            .await?;
        }
    }

    // Test-only one-shot rendezvous that makes a competing terminal transition
    // deterministic. Take the hook before awaiting so the competing request is
    // not blocked by the same mutex.
    #[cfg(test)]
    let progress_barrier = state.test_hooks.progress_before_accept_once.lock().take();
    #[cfg(test)]
    if let Some(barrier) = progress_barrier {
        barrier.wait().await;
        barrier.wait().await;
    }

    // Win the authoritative ownership/terminal-state race before performing
    // any async catalog or project writes. A snapshot precheck is insufficient:
    // cancel/sweep/a competing terminal report can commit while those writes
    // await and make the later progress update return 409 after side effects.
    let accepted = store_call(state.clone(), {
        let job_id = job_id.clone();
        let result = submitted_result.clone();
        let worker_id = payload.worker_id.clone();
        let status = payload.status.clone();
        let stage = payload.stage;
        let message = payload.message.clone();
        let error = payload.error.clone();
        let backend = payload.backend.clone();
        let receipt = submitted_execution_receipt.clone();
        let capability = execution_claim_capability.clone();
        let attempt_id = submitted_attempt_id.clone();
        let attempt_token = submitted_attempt_token.clone();
        let finalization_key = submitted_finalization_key.clone();
        let memory_warning = payload.memory_warning.clone();
        move |store, _timeout| {
            let attempt = sceneworks_core::jobs_store::AttemptProgressBinding {
                attempt_id: attempt_id.as_deref(),
                attempt_token: attempt_token.as_deref(),
                finalization_key: finalization_key.as_deref(),
            };
            store.update_job_progress_for_attempt_with_memory_warning(
                &job_id,
                ProgressUpdate {
                    status,
                    stage,
                    progress,
                    message,
                    error,
                    result,
                    eta_seconds,
                    peak_gpu_memory_pct,
                    peak_gpu_load_pct,
                    backend,
                    worker_id,
                },
                Some(&attempt),
                receipt.as_ref(),
                capability.as_deref(),
                memory_warning.as_ref(),
            )
        }
    })
    .await?;
    let status_changed = accepted.previous_status != accepted.job.status;
    let terminal_side_effects_pending = accepted.side_effects_pending;
    let defer_completion_event = accepted.completion_event_pending;
    let mut job = accepted.job;

    // Model workers mutate install receipts, imported manifests, or converted
    // output directories before reporting a terminal status. Advance the
    // shared catalog generation for every accepted terminal outcome (including
    // failures/cancellation, which may leave an incomplete cache) so the next
    // `/models`, preset, or job-validation caller observes the new filesystem.
    if accepted.applied && terminal_model_job_changes_catalog(&job.job_type, &job.status) {
        state.model_catalog_cache.invalidate();
    }
    // SW-7285: a completed download of a SUPERSEDING tier reclaims the retired repository's exact
    // legacy tier it replaces (`hf_revision_supersessions::HuggingFaceRepoRetirement`).
    if accepted.applied
        && matches!(job.job_type, JobType::ModelDownload)
        && matches!(job.status, JobStatus::Completed)
    {
        crate::models::spawn_retired_tier_reclaim(state.clone(), job.payload.clone());
    }

    // Test-only two-phase rendezvous after this request's acceptance CAS and before it reaches
    // the terminal-commit tail, so a redelivery can register the tail first.
    #[cfg(test)]
    if terminal_side_effects_pending || defer_completion_event {
        let pause = state.test_hooks.progress_after_accept_once.lock().take();
        if let Some(barrier) = pause {
            barrier.wait().await;
            barrier.wait().await;
        }
    }
    if terminal_side_effects_pending || defer_completion_event {
        // The durable terminal handoff (promotion/indexing, then the deferred completion event)
        // runs to completion in a detached task: a worker whose 30 s commit timeout fires drops
        // this handler, and that must not cancel promotion part-way. A redelivery of the same
        // report joins the running tail rather than restarting it behind the global lock.
        let job = run_terminal_commit_tail(
            &state,
            &job_id,
            TerminalCommitAcceptance {
                accepted_job: job,
                applied: accepted.applied,
                status_changed,
                defer_completion_event,
            },
        )
        .await?;
        return Ok(Json(public_job_snapshot(job)));
    }

    if accepted.applied {
        job = apply_progress_side_effects(&state, job, false).await?;
        publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    }
    // sc-4203 (F-API-5): workers POST progress per inference step. The queue summary
    // is a full SQLite aggregation plus a stale-worker sweep, serialized and
    // broadcast to every SSE subscriber — but the queue composition only changes when
    // a job's status transitions (queued/running/terminal), not on a percentage tick.
    // Skip the refresh on pure ticks; the stale sweep still runs on worker heartbeats
    // and on every status transition.
    if status_changed {
        request_queue_publish(&state);
    }
    Ok(Json(public_job_snapshot(job)))
}

const INVALID_LTX_CARRY_OUTPUT: &str = "invalid_ltx_carry_output";
const INVALID_H3_CARRY_OUTPUT: &str = "invalid_h3_carry_output";
const MISSING_LONG_VIDEO_OUTPUT: &str = "missing_long_video_output";
const MISSING_LTX_MOVIE: &str = "missing_ltx_movie";
const MISSING_H3_MOVIE: &str = "missing_h3_movie";

fn project_staging_error(
    error: sceneworks_core::attempt_staging::AttemptStagingError,
) -> ProjectStoreError {
    use sceneworks_core::attempt_staging::AttemptStagingError::*;
    match error {
        InvalidH3Carry(detail) => ProjectStoreError::FieldInvalid {
            detail,
            code: INVALID_H3_CARRY_OUTPUT,
            field: "assetWrites",
        },
        InvalidLtxCarry(detail) => ProjectStoreError::FieldInvalid {
            detail,
            code: INVALID_LTX_CARRY_OUTPUT,
            field: "assetWrites",
        },
        InvalidPath(detail) => ProjectStoreError::BadRequest(detail),
        MissingStagedFile {
            staged_path,
            target_path,
        } => ProjectStoreError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Staged output '{staged_path}' missing and '{target_path}' not promoted"),
        )),
        Io(error) => ProjectStoreError::Io(error),
    }
}

#[derive(Clone, Copy)]
enum StagedMovieKind {
    Continuous,
    H3,
    Ltx23,
}

impl StagedMovieKind {
    fn for_job(job: &JobSnapshot) -> Option<Self> {
        use sceneworks_core::project_store::LinkedVideoFamily;
        if job
            .payload
            .contains_key(sceneworks_core::project_store::LONG_VIDEO_RUN_ID_KEY)
        {
            Some(Self::Continuous)
        } else if let Some(family) = sceneworks_core::h3_sequence::linked_sequence_family(job) {
            Some(match family {
                LinkedVideoFamily::H3 => Self::H3,
                LinkedVideoFamily::Ltx23 => Self::Ltx23,
            })
        } else if sceneworks_core::options::h3_continuity::h3_continuity_authored(&job.payload) {
            Some(Self::H3)
        } else if sceneworks_core::options::ltx_continuity::ltx_continuity_authored(&job.payload) {
            Some(Self::Ltx23)
        } else {
            None
        }
    }

    fn lost(self) -> ProjectStoreError {
        let (detail, code) = match self {
            Self::Continuous => (
                "The staged movie could not be recovered. Retry to resume from the saved windows.",
                MISSING_LONG_VIDEO_OUTPUT,
            ),
            Self::H3 => (
                "The staged H3 movie could not be recovered. Retry to render it again.",
                MISSING_H3_MOVIE,
            ),
            Self::Ltx23 => (
                "The staged LTX-2.3 movie could not be recovered. Retry to render it again.",
                MISSING_LTX_MOVIE,
            ),
        };
        ProjectStoreError::FieldInvalid {
            detail: detail.to_owned(),
            code,
            field: "assetWrites",
        }
    }
}

async fn preflight_reported_carry(
    state: &AppState,
    job_id: &str,
    worker: &str,
    attempt: &str,
    token: &str,
    capability: Option<&str>,
    result: &JsonObject,
) -> Result<(), ApiError> {
    let writes = result.get("assetWrites").and_then(Value::as_array);
    let Some(writes) = writes.filter(|writes| {
        writes.iter().any(|fact| {
            [
                sceneworks_core::project_store::H3_CONTINUITY_ATTACHMENT_KEY,
                sceneworks_core::project_store::LTX_CONTINUITY_ATTACHMENT_KEY,
            ]
            .into_iter()
            .any(|key| fact.get(key).is_some())
        })
    }) else {
        return Ok(());
    };
    let project = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        let worker = worker.to_owned();
        let attempt = attempt.to_owned();
        let token = token.to_owned();
        let capability = capability.map(str::to_owned);
        let result = result.clone();
        move |store, _| {
            store.carry_preflight_project(
                &job_id,
                &worker,
                &attempt,
                &token,
                capability.as_deref(),
                &result,
            )
        }
    })
    .await?;
    let Some((project, payload)) = project else {
        // Inactive claims and redeliveries use the existing terminal CAS without an FS read.
        return Ok(());
    };
    let verified = project_call(state.clone(), {
        let job_id = job_id.to_owned();
        let attempt = attempt.to_owned();
        let mut writes = writes.clone();
        crate::ltx_sources::stamp_ltx_input_history(&payload, &mut writes);
        move |store| {
            let project = store.get_project(&project)?;
            sceneworks_core::attempt_staging::preflight_carry_staging(
                FsPath::new(&project.path),
                &job_id,
                &attempt,
                &writes,
            )
            .map_err(project_staging_error)
        }
    })
    .await;
    if verified.is_err() {
        // A concurrent redelivery can win and move the files during our read. Let the normal
        // terminal acceptance check the winner's finalization key and report in that case.
        let status = store_call(state.clone(), {
            let job_id = job_id.to_owned();
            move |store, _| Ok(store.get_job(&job_id)?.status)
        })
        .await?;
        if status == JobStatus::Completed {
            return Ok(());
        }
    }
    verified
}

async fn fail_unpublished_movie(
    state: &AppState,
    job: JobSnapshot,
    detail: String,
) -> Result<JobSnapshot, ApiError> {
    let job_id = job.id.clone();
    let attempt_id = store_call(state.clone(), {
        let job_id = job_id.clone();
        move |store, _| store.job_attempt_id(&job_id)
    })
    .await?;
    let project_id = job.project_id.clone();
    let sequence_family = sceneworks_core::h3_sequence::linked_sequence_family(&job);
    let set_id = job
        .result
        .get("generationSetId")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let fact = job
        .result
        .get("assetWrites")
        .and_then(Value::as_array)
        .and_then(|facts| facts.first())
        .cloned();
    if let (Some(project), Some(attempt), Some(fact)) = (project_id, attempt_id, fact) {
        project_call(state.clone(), move |store| {
            store.discard_unpublished_movie(
                &project,
                &job_id,
                &attempt,
                &set_id,
                &fact,
                sequence_family,
            )
        })
        .await?;
    }
    store_call(state.clone(), move |store, _| {
        store.fail_movie_publication(&job, &detail)
    })
    .await
}

/// One in-flight terminal-commit tail: a detached task's outcome that every request for the same
/// job (the accepting request and any redelivery that arrives while it runs) awaits, plus the
/// publication obligations those requests merge into it before it publishes.
#[derive(Clone)]
pub(crate) struct TerminalCommitTail {
    outcome: futures_util::future::Shared<
        futures_util::future::BoxFuture<'static, Result<JobSnapshot, ApiError>>,
    >,
    obligations: Arc<Mutex<TerminalCommitObligations>>,
}

/// What one request learned from its acceptance CAS: the snapshot it saw and what it owes
/// subscribers (`job.updated`, a queue refresh) once the terminal handoff drains.
#[derive(Clone)]
struct TerminalCommitAcceptance {
    accepted_job: JobSnapshot,
    applied: bool,
    status_changed: bool,
    defer_completion_event: bool,
}

impl TerminalCommitAcceptance {
    /// Fold another request's obligations into these. Whichever request won the CAS
    /// (`applied`) supplies the accepted snapshot: a redelivery that registered the tail first
    /// only saw the already-committed row and owes nothing of its own.
    fn merge(&mut self, other: TerminalCommitAcceptance) {
        if other.applied && !self.applied {
            self.accepted_job = other.accepted_job;
        }
        self.applied |= other.applied;
        self.status_changed |= other.status_changed;
        self.defer_completion_event |= other.defer_completion_event;
    }
}

/// The merged obligations of every request joined to one tail. `published` closes the merge:
/// once the tail has read these to publish, a later joiner discharges its own obligations itself.
struct TerminalCommitObligations {
    acceptance: TerminalCommitAcceptance,
    published: bool,
}

/// Join the job's in-flight terminal-commit tail, or start one as a detached task.
///
/// The tail is spawned rather than awaited inline so it owns its own lifetime: when the reporting
/// client disconnects (hyper drops this handler's future), promotion, indexing, and the completion
/// event still run to completion exactly once. A redelivery that arrives while the tail runs awaits
/// that same tail and returns its committed snapshot; one that arrives after it finished starts a
/// fresh tail, which finds nothing pending and returns the stored snapshot. The process-wide
/// `progress_side_effects_lock` and the durable pending bits still serialize the tail against the
/// recovery loop, so recovery behavior is unchanged.
///
/// Requests can reach the registry in either order: a redelivery may register the tail before
/// the request that actually committed the transition resumes from its CAS. A joiner therefore
/// merges its publication obligations into the tail's, or — if the tail already published —
/// discharges them itself once the tail resolves, so the committing request's `job.updated` and
/// queue refresh are never lost to whichever request registered first.
async fn run_terminal_commit_tail(
    state: &AppState,
    job_id: &str,
    acceptance: TerminalCommitAcceptance,
) -> Result<JobSnapshot, ApiError> {
    use futures_util::FutureExt;

    let (outcome, residual) = {
        let mut tails = state.terminal_commit_tails.lock();
        if let Some(existing) = tails.get(job_id) {
            let mut obligations = existing.obligations.lock();
            let residual = if obligations.published {
                Some(acceptance)
            } else {
                obligations.acceptance.merge(acceptance);
                None
            };
            (existing.outcome.clone(), residual)
        } else {
            let obligations = Arc::new(Mutex::new(TerminalCommitObligations {
                acceptance,
                published: false,
            }));
            let handle = tokio::spawn({
                let state = state.clone();
                let job_id = job_id.to_owned();
                let obligations = obligations.clone();
                async move {
                    // Deregister on every exit, panics included, so a later redelivery never joins
                    // a finished tail. Registration happens under the same lock before this task
                    // can observe it, so the entry removed here is always this tail's own.
                    let _deregister = TerminalCommitTailRegistration {
                        state: state.clone(),
                        job_id: job_id.clone(),
                    };
                    finish_terminal_commit(&state, &job_id, &obligations).await
                }
            });
            let outcome = async move {
                handle.await.unwrap_or_else(|error| {
                    Err(ApiError::internal(format!(
                        "terminal progress side effects did not finish: {error}"
                    )))
                })
            }
            .boxed()
            .shared();
            tails.insert(
                job_id.to_owned(),
                TerminalCommitTail {
                    outcome: outcome.clone(),
                    obligations,
                },
            );
            (outcome, None)
        }
    };
    let result = outcome.await;
    if let Some(acceptance) = residual {
        // The tail published before this request joined; publish what this request owes. No
        // await separates this from the resolved outcome, so a dropped request cannot skip it.
        publish_terminal_commit(state, &result, &acceptance);
    }
    result
}

struct TerminalCommitTailRegistration {
    state: AppState,
    job_id: String,
}

impl Drop for TerminalCommitTailRegistration {
    fn drop(&mut self) {
        self.state.terminal_commit_tails.lock().remove(&self.job_id);
    }
}

/// Drain the durable terminal handoff for the accepted terminal report(s) joined to this tail,
/// then publish: the deferred completion event for generation-lane completions (strictly after
/// promotion/indexing), or the ordinary `job.updated` for everything else.
async fn finish_terminal_commit(
    state: &AppState,
    job_id: &str,
    obligations: &Mutex<TerminalCommitObligations>,
) -> Result<JobSnapshot, ApiError> {
    // The request that accepted the terminal state gets the first chance to
    // drain its durable handoff. If it errors or the process dies, the
    // production recovery loop discovers the same pending row without
    // depending on a worker retry.
    let result = match process_pending_terminal_progress_side_effects(state, job_id).await {
        Ok(Some(job)) => Ok(job),
        Ok(None) => {
            store_call(state.clone(), {
                let job_id = job_id.to_owned();
                move |store, _timeout| store.get_job(&job_id)
            })
            .await
        }
        Err(error) => Err(error),
    };
    // Close the merge: every obligation joined so far is published below, and later joiners
    // publish their own.
    let acceptance = {
        let mut obligations = obligations.lock();
        obligations.published = true;
        obligations.acceptance.clone()
    };
    match result {
        Ok(job) if acceptance.defer_completion_event => {
            Ok(publish_pending_completion_event(state, job_id)
                .await?
                .unwrap_or(job))
        }
        result => {
            publish_terminal_commit(state, &result, &acceptance);
            result
        }
    }
}

/// Publish what one terminal acceptance owes subscribers once its handoff has drained (or failed).
/// Deferred generation-lane completions publish only through the durable completion-event claim,
/// which is exactly-once on its own, so they owe nothing here.
fn publish_terminal_commit(
    state: &AppState,
    result: &Result<JobSnapshot, ApiError>,
    acceptance: &TerminalCommitAcceptance,
) {
    if acceptance.defer_completion_event {
        return;
    }
    match result {
        Ok(job) => {
            if acceptance.applied || *job != acceptance.accepted_job {
                publish(state, "job.updated", &public_job_snapshot(job.clone()));
            }
        }
        // For generation-lane completions (`defer_completion_event`, SW-7059 / §4.4) a failed
        // promotion/indexing NEVER emits a premature terminal `"job.updated"`: both pending bits
        // stay durable until recovery completes. Everything else (e.g. `LoraTrain`) still
        // announces the accepted transition so subscribers observe it immediately.
        Err(_) => {
            if acceptance.status_changed {
                publish(
                    state,
                    "job.updated",
                    &public_job_snapshot(acceptance.accepted_job.clone()),
                );
            }
        }
    }
    // sc-4203 (F-API-5): the queue summary only changes on a status transition.
    if acceptance.status_changed {
        request_queue_publish(state);
    }
}

pub(crate) fn terminal_model_job_changes_catalog(job_type: &JobType, status: &JobStatus) -> bool {
    matches!(
        job_type,
        JobType::ModelDownload | JobType::ModelImport | JobType::ModelConvert
    ) && matches!(
        status,
        JobStatus::Completed | JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
    )
}

pub(crate) fn invalidate_model_catalog_for_terminal_jobs(state: &AppState, jobs: &[JobSnapshot]) {
    if jobs
        .iter()
        .any(|job| terminal_model_job_changes_catalog(&job.job_type, &job.status))
    {
        state.model_catalog_cache.invalidate();
    }
}

pub(crate) const PROGRESS_SIDE_EFFECT_RECOVERY_BATCH: usize = 128;
const PROGRESS_SIDE_EFFECT_RECOVERY_INTERVAL: Duration = Duration::from_secs(1);

/// Apply the API-owned writes for one accepted progress snapshot, then fold the
/// derived result back through the store's ownership/status/result CAS.
async fn apply_progress_side_effects(
    state: &AppState,
    job: JobSnapshot,
    clear_terminal_side_effects: bool,
) -> Result<JobSnapshot, ApiError> {
    crate::catalogs::local_videos::reclaim_terminal_motion_frames(
        state,
        std::slice::from_ref(&job),
    )
    .await;
    let job_id = job.id.clone();
    #[cfg(test)]
    if clear_terminal_side_effects {
        *state
            .test_hooks
            .terminal_side_effect_runs
            .lock()
            .entry(job_id.clone())
            .or_default() += 1;
    }
    // Start from the store's accepted result because it may have merged
    // accumulated training-sample history into the submitted object.
    let accepted_result = job.result.clone();
    let mut result = accepted_result.clone();
    if let Some(component_jobs) =
        crate::models::acquire_autodetected_import_components(state, &job).await?
    {
        result.insert("componentJobIds".into(), json!(component_jobs));
    }
    // On a completing real training run, register the produced adapter as a
    // SceneWorks LoRA after authoritative completion acceptance, then fold the
    // registration outcome into the persisted result (story 1418).
    // A trainer that finishes a cancel durably (Iris after its first optimizer step) has published
    // a checkpoint AND an export; the worker marks that result `trainedArtifactExported`, and the
    // export registers exactly as a completed run's would (the registrars still verify the files).
    // Only the Iris trainer finishes a cancel durably; any other trainer's canceled run registers
    // nothing even if a result claims an export (E8: existing trainers keep their behaviour).
    let canceled_with_export = matches!(job.status, JobStatus::Canceled)
        && matches!(job.job_type, JobType::LoraTrain)
        && job
            .payload
            .get("plan")
            .and_then(|plan| plan.get("target"))
            .and_then(|target| target.get("kernel"))
            .and_then(Value::as_str)
            .is_some_and(sceneworks_core::training::iris::is_iris_training_kernel)
        && accepted_result
            .get("trainedArtifactExported")
            .and_then(Value::as_bool)
            == Some(true);
    if matches!(job.status, JobStatus::Completed) || canceled_with_export {
        crate::catalogs::local_videos::persist_completed_motion_caption(state, &job).await?;
        if let Some(status) = register_completed_training_lora(state, &job_id).await {
            result.extend(status);
        }
        // A completing ControlTraining run registers its trained overlay into the control-overlay
        // manifest so it is selectable + runnable in generation (sc-10165, B4). Gates on
        // `JobType::ControlTraining`, so exactly one of these two fires per job.
        if let Some(status) = register_completed_control_overlay(state, &job_id).await {
            result.extend(status);
        }
        // A completing FULL base fine-tune registers its trained checkpoint into the MODEL catalog
        // so it is selectable + runnable in generation (sc-15036, epic 14034 F6). Like the pair
        // above it self-gates — on the plan's `outputKind`, which is `base_checkpoint` only for a
        // `networkType: "full"` run — so exactly one of the three registrars fires per job and the
        // LoRA registrar defers rather than mis-registering an 8 GB base checkpoint as an adapter.
        if let Some(status) = register_completed_base_checkpoint(state, &job_id).await {
            result.extend(status);
        }
        // A completing `ref_mod_create` job registers its published RefMod in the RefMod catalog
        // (SW-6056). Self-gates on the job type, so it never fires beside the three above.
        if let Some(status) = crate::refmods::register_completed_ref_mod(state, &job).await {
            result.extend(status);
        }
    }
    // Park a terminal drain mid-way (after catalog registration, before asset promotion) so a
    // test can drop the reporting request while the side effects are in flight.
    #[cfg(test)]
    if clear_terminal_side_effects {
        let pause = state
            .test_hooks
            .terminal_side_effects_pause_once
            .lock()
            .take();
        if let Some(barrier) = pause {
            barrier.wait().await;
            barrier.wait().await;
        }
    }
    // Fail after catalog registration but before project persistence/CAS so
    // the recovery regression covers a genuinely partial side-effect run. The
    // resumed registration must upsert rather than duplicate.
    #[cfg(test)]
    if clear_terminal_side_effects
        && std::mem::take(&mut *state.test_hooks.progress_side_effects_fail_once.lock())
    {
        return Err(ApiError::internal(
            "injected post-acceptance progress side-effect failure",
        ));
    }
    #[cfg(test)]
    if clear_terminal_side_effects
        && state
            .test_hooks
            .progress_side_effects_fail_job_ids
            .lock()
            .contains(&job_id)
    {
        *state
            .test_hooks
            .progress_side_effects_attempts
            .lock()
            .entry(job_id.clone())
            .or_default() += 1;
        return Err(ApiError::internal(
            "injected persistent progress side-effect failure",
        ));
    }
    // Persist any generated assets the worker reported as `assetWrites` facts and
    // re-inject the built sidecars into the result (story 1656 — Rust is the single
    // project-store writer).
    // SW-7059 (§4.4): generation-lane jobs NEVER promote or index assets during
    // `Running`, `Canceled`, or `Failed`; publication is strictly bound to terminal
    // `Completed` acceptance.
    let terminal_publication =
        sceneworks_core::job_classification::classify_job_type(&job.job_type).execution_class
            == sceneworks_core::job_classification::JobExecutionClass::GenerationLane
            || sceneworks_core::attempt_staging::is_staged_media_utility(&job.job_type);
    if !terminal_publication || matches!(job.status, JobStatus::Completed) {
        if let Err(error) = persist_reported_assets(state, &job_id, &mut result).await {
            if clear_terminal_side_effects
                && matches!(
                    error.code,
                    Some(
                        INVALID_H3_CARRY_OUTPUT
                            | INVALID_LTX_CARRY_OUTPUT
                            | MISSING_LONG_VIDEO_OUTPUT
                            | MISSING_LTX_MOVIE
                            | MISSING_H3_MOVIE
                    )
                )
            {
                return fail_unpublished_movie(state, job, error.detail).await;
            }
            return Err(error);
        }
    }
    if job.job_type == JobType::PersonTrack && job.status == JobStatus::Completed {
        if let Some(write) = result.remove("personTrackWrite") {
            let project_id = job
                .project_id
                .clone()
                .ok_or_else(|| ApiError::bad_request("Person track project is required"))?;
            let job_id = job_id.clone();
            let attempt_id = store_call(state.clone(), {
                let job_id = job_id.clone();
                move |store, _timeout| store.job_attempt_id(&job_id)
            })
            .await?
            .ok_or_else(|| ApiError::bad_request("Person track attempt is required"))?;
            let track = project_call(state.clone(), move |store| {
                let track = store.persist_reported_person_track(
                    &project_id,
                    &job_id,
                    &attempt_id,
                    &write,
                )?;
                let project = store.get_project(&project_id)?;
                let _ = sceneworks_core::attempt_staging::cleanup_attempt_staging(
                    &PathBuf::from(project.path),
                    &job_id,
                    &attempt_id,
                );
                Ok(track)
            })
            .await?;
            let track_id = track["id"]
                .as_str()
                .ok_or_else(|| ApiError::internal("Person track id missing"))?;
            result.insert("trackId".to_owned(), json!(track_id));
            result.insert(
                "path".to_owned(),
                json!(format!(
                    "person-tracks/{track_id}.sceneworks.person-track.json"
                )),
            );
            result.insert("track".to_owned(), track);
        }
    }
    // YuE2 (sc-22999): a finished plan becomes a score version; a score-version render — completed
    // or failed — is recorded against its version. Idempotent per job for the recovery sweep.
    crate::yue2_jobs::apply_yue2_side_effects(state, &job, &mut result).await?;

    if result == accepted_result && !clear_terminal_side_effects {
        return Ok(job);
    }
    let expected_worker_id = job.worker_id.clone();
    let expected_status = job.status.clone();
    store_call(state.clone(), move |store, _timeout| {
        store.replace_job_result_after_progress(
            &job_id,
            expected_worker_id.as_deref(),
            expected_status,
            &accepted_result,
            &result,
            clear_terminal_side_effects,
        )
    })
    .await
}

/// Atomically drain a job's deferred completion notification outbox (`completion_event_pending`:
/// `1 -> 0`) once side effects have finished, ensuring strictly post-promotion/indexing ordering
/// and exactly-once `"job.updated"` emission across redelivery and recovery (`SW-7059` / §4.4).
async fn publish_pending_completion_event(
    state: &AppState,
    job_id: &str,
) -> Result<Option<JobSnapshot>, ApiError> {
    let _guard = state.progress_side_effects_lock.lock().await;
    #[cfg(test)]
    if std::mem::take(
        &mut *state
            .test_hooks
            .progress_before_completion_notify_fail_once
            .lock(),
    ) {
        return Err(ApiError::internal(
            "injected post-commit pre-notify failure",
        ));
    }
    let published = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.claim_completion_event_publication(&job_id)
    })
    .await?;
    if let Some(job) = published {
        publish(state, "job.updated", &public_job_snapshot(job.clone()));
        crate::long_video::reclaim_completed_workspace(state, &job);
        request_queue_publish(state);
        return Ok(Some(job));
    }
    Ok(None)
}

/// Claim one durable terminal handoff under the process-wide serializer,
/// re-checking status and owner after taking the lock. The same function serves
/// the accepting request, live background recovery, and startup recovery.
async fn process_pending_terminal_progress_side_effects(
    state: &AppState,
    job_id: &str,
) -> Result<Option<JobSnapshot>, ApiError> {
    let _guard = state.progress_side_effects_lock.lock().await;
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| {
            let current = store.get_job(&job_id)?;
            store.pending_terminal_progress_side_effects(
                &job_id,
                current.worker_id.as_deref(),
                current.status,
            )
        }
    })
    .await?;
    let Some(job) = job else {
        return Ok(None);
    };
    apply_progress_side_effects(state, job, true)
        .await
        .map(Some)
}

/// Drain the batch that is due *now* — the production entry point, called on
/// startup and on the background cadence. Resolving the instant here rather
/// than inside the scan is what lets the drain below be driven from a fixed
/// instant; see it for the behavior and for why.
pub(crate) async fn recover_pending_terminal_progress_side_effects_once(
    state: &AppState,
) -> Result<usize, ApiError> {
    recover_pending_terminal_progress_side_effects_as_of(state, now_unix_seconds()).await
}

/// Drain one bounded batch of durable terminal handoffs, taking those due as of
/// `as_of` (Unix seconds) rather than at the wall clock. Per-job failures are
/// isolated and remain pending for the next cadence; a DB enumeration failure
/// is returned so the lifecycle loop can report it without exiting.
///
/// Production passes `now` via the wrapper above; tests freeze the instant so an
/// assertion about the durable backoff cannot be decided by how long the test
/// took (sc-17640). Only this read side honors `as_of` — a failed attempt is
/// still deferred against real time by the store.
pub(crate) async fn recover_pending_terminal_progress_side_effects_as_of(
    state: &AppState,
    as_of: i64,
) -> Result<usize, ApiError> {
    let ids = store_call(state.clone(), move |store, _timeout| {
        store.pending_terminal_progress_side_effect_job_ids_as_of(
            as_of,
            PROGRESS_SIDE_EFFECT_RECOVERY_BATCH,
        )
    })
    .await?;
    let mut recovered = 0;
    for job_id in ids {
        let had_deferred_event = store_call(state.clone(), {
            let job_id = job_id.clone();
            move |store, _timeout| store.completion_event_pending(&job_id)
        })
        .await
        .unwrap_or(false);
        let outcome: Result<bool, ApiError> = async {
            let side_effect_job =
                process_pending_terminal_progress_side_effects(state, &job_id).await?;
            if had_deferred_event {
                let notified = publish_pending_completion_event(state, &job_id)
                    .await?
                    .is_some();
                Ok(side_effect_job.is_some() || notified)
            } else if let Some(job) = side_effect_job {
                publish(state, "job.updated", &public_job_snapshot(job.clone()));
                Ok(true)
            } else {
                Ok(false)
            }
        }
        .await;
        match outcome {
            Ok(true) => {
                recovered += 1;
            }
            Ok(false) => {}
            Err(error) => {
                let deferred = store_call(state.clone(), {
                    let job_id = job_id.clone();
                    move |store, _timeout| {
                        store.defer_pending_terminal_progress_side_effects(&job_id)
                    }
                })
                .await;
                match deferred {
                    Ok(retry_deferred) => tracing::warn!(
                        event = "terminal_progress_side_effect_recovery_failed",
                        job_id,
                        status = error.status.as_u16(),
                        detail = %error.detail,
                        retry_deferred,
                        "terminal progress side-effect recovery remains pending"
                    ),
                    Err(defer_error) => tracing::error!(
                        event = "terminal_progress_side_effect_retry_schedule_failed",
                        job_id,
                        status = error.status.as_u16(),
                        detail = %error.detail,
                        defer_status = defer_error.status.as_u16(),
                        defer_detail = %defer_error.detail,
                        "terminal progress side-effect failed and its retry could not be scheduled"
                    ),
                }
            }
        }
    }
    Ok(recovered)
}

/// Reclaim orphaned per-attempt staging trees across all projects at server startup (`SW-7059`).
/// Any `(job_id, attempt_id)` belonging to a non-terminal job or a terminal job with pending side
/// effects or pending completion notification is preserved intact. Before deleting any candidate
/// staging directory not present in the initial live snapshot, re-verifies point-in-time liveness
/// against `jobs_store` (failing closed on read error) so a live claim can never have its staging
/// removed out from under it.
pub(crate) async fn reclaim_orphaned_attempt_staging_once(
    state: &AppState,
) -> Result<usize, ApiError> {
    let live_keys = store_call(state.clone(), move |store, _timeout| {
        store.live_attempt_staging_keys()
    })
    .await?;
    let jobs_store = state.jobs_store.clone();
    project_call(state.clone(), move |store| {
        let projects = store.list_projects_read_only()?;
        let mut reclaimed = 0usize;
        for project in projects {
            let project_path = PathBuf::from(&project.path);
            reclaimed +=
                sceneworks_core::attempt_staging::reclaim_orphaned_attempt_staging_in_project(
                    &project_path,
                    |job_id, attempt_id, _| {
                        if live_keys.contains(&(job_id.to_owned(), attempt_id.to_owned())) {
                            return true;
                        }
                        // Point-in-time re-verification against `jobs_store` right before deleting:
                        // fail closed (`true`) on any DB read error so a live attempt is never deleted.
                        jobs_store
                            .is_attempt_staging_live(job_id, attempt_id)
                            .unwrap_or(true)
                    },
                )?;
        }
        Ok(reclaimed)
    })
    .await
}

/// Production lifecycle task: run immediately on API startup, then continue at
/// a short cadence so a post-acceptance 500 recovers even while the process and
/// worker remain alive. The durable DB bit survives a crash/restart.
pub(crate) fn spawn_terminal_progress_side_effect_recovery(
    state: AppState,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            if let Err(error) = recover_pending_terminal_progress_side_effects_once(&state).await {
                tracing::warn!(
                    event = "terminal_progress_side_effect_recovery_scan_failed",
                    status = error.status.as_u16(),
                    detail = %error.detail,
                    "could not scan pending terminal progress side effects"
                );
            }
            tokio::time::sleep(PROGRESS_SIDE_EFFECT_RECOVERY_INTERVAL).await;
        }
    })
}

/// Persist the generated assets a worker reports as `assetWrites` facts in its
/// progress result, promoting any attempt-private staged files (`stagedMediaPath`
/// and `stagedCompanions`) to their public paths BEFORE indexing `project.db`,
/// then re-inject the built sidecars into `result.assets` / `result.assetIds`
/// (story 1656, SW-7059). Idempotent: re-applied progress updates or recovery
/// sweeps skip already-promoted files and upsert the same rows/files, removing
/// empty attempt staging dirs after promotion.
pub(crate) async fn persist_reported_assets(
    state: &AppState,
    job_id: &str,
    result: &mut JsonObject,
) -> Result<(), ApiError> {
    let Some(asset_writes) = result.get("assetWrites").and_then(Value::as_array) else {
        return Ok(());
    };
    if asset_writes.is_empty() {
        return Ok(());
    }
    let mut asset_writes = asset_writes.clone();
    for asset_write in &mut asset_writes {
        redact_private_binding_markers(asset_write);
    }
    let generation_set_id = result
        .get("generationSetId")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let generation_set = result.get("generationSet").cloned();
    // Only a server-canonical admission can freeze source authority. Historical payload carriers
    // may be client-authored, malformed, or belong to another real import; NULL remains unknown.
    // In particular, finishing an old job must not reconstruct provenance or retry forever.
    let (job, model_provenance, expected_attempt_id) = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| {
            Ok((
                store.get_job(&job_id)?,
                store.model_provenance(&job_id)?,
                store.job_attempt_id(&job_id)?,
            ))
        }
    })
    .await?;
    sceneworks_core::model_artifacts::provenance::stamp_asset_provenance(
        &mut asset_writes,
        model_provenance.as_ref(),
    );
    crate::h3_sources::stamp_h3_input_history(&job.payload, &mut asset_writes);
    crate::ltx_sources::stamp_ltx_input_history(&job.payload, &mut asset_writes);
    stamp_vector_workflow_asset_writes(&job.job_type, &job.payload, &job.id, &mut asset_writes);
    // Read tags from the durable job, so completion/recovery never depends on an open UI.
    if let Some(tags) = job
        .payload
        .get("tags")
        .filter(|_| matches!(job.job_type, JobType::ImageGenerate | JobType::ImageEdit))
    {
        let tags: Vec<String> = serde_json::from_value(tags.clone())
            .map_err(|_| ApiError::bad_request("Asset tags must be an array of strings"))?;
        let tags = sceneworks_core::options::asset_tags::normalize_asset_tags(&tags)
            .map_err(ApiError::bad_request)?;
        for fact in &mut asset_writes {
            let is_image = fact.get("type").and_then(Value::as_str).map_or_else(
                || {
                    fact.get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("image/png")
                        .starts_with("image/")
                },
                |kind| kind == "image",
            );
            if is_image {
                if let Some(object) = fact.as_object_mut() {
                    object.insert("tags".to_owned(), json!(tags));
                }
            }
        }
    }
    crate::yue2_jobs::stamp_export_usage_policies(&job.job_type, &job.payload, &mut asset_writes);
    let Some(project_id) = job.project_id.clone() else {
        return Ok(());
    };
    let job_id_owned = job_id.to_owned();
    let movie = StagedMovieKind::for_job(&job);
    let provenance_data_dir = state.settings.data_dir.clone();
    let built = project_call(state.clone(), move |store| {
        let project = store.get_project(&project_id)?;
        let project_path = PathBuf::from(&project.path);
        // SW-7059 (§4.4): validate EVERY staged source and generated-output target across the
        // entire batch before promoting any file, then promote attempt-private staged files
        // (`stagedMediaPath` and `stagedCompanions`) into their public targets BEFORE writing
        // generation sets, sidecars, or `project.db` index rows. Promotion is idempotent across
        // crash recovery.
        sceneworks_core::attempt_staging::validate_asset_writes_staging(
            &asset_writes,
            &job_id_owned,
            expected_attempt_id.as_deref(),
        )
        .map_err(project_staging_error)?;
        let mut promoted_attempts = std::collections::BTreeSet::new();
        let staging_error = |error| {
            use sceneworks_core::attempt_staging::AttemptStagingError::{
                InvalidPath, MissingStagedFile,
            };
            match movie {
                Some(movie) if matches!(&error, MissingStagedFile { .. } | InvalidPath(_)) => {
                    movie.lost()
                }
                _ => project_staging_error(error),
            }
        };
        for fact in &mut asset_writes {
            if let Some(movie) = movie {
                if !sceneworks_core::attempt_staging::staged_media_size_matches(
                    &project_path,
                    &job_id_owned,
                    expected_attempt_id.as_deref(),
                    fact,
                )
                .map_err(staging_error)?
                {
                    return Err(movie.lost());
                }
            }
            if let Some(attempt_id) =
                sceneworks_core::attempt_staging::promote_asset_write_staged_files(
                    &project_path,
                    &job_id_owned,
                    expected_attempt_id.as_deref(),
                    fact,
                )
                .map_err(staging_error)?
            {
                promoted_attempts.insert(attempt_id);
            }
        }
        // An asset derived from a policy-bearing input inherits its usage policy (sc-22999).
        crate::yue2_jobs::inherit_usage_policies(&store, &project_id, &mut asset_writes)?;
        sceneworks_core::model_artifacts::provenance::verify_asset_derivative_provenance(
            &provenance_data_dir,
            &mut asset_writes,
        )
        .map_err(ProjectStoreError::BadRequest)?;
        if let Some(generation_set) = generation_set.as_ref() {
            store.write_generation_set(
                &project_id,
                &job_id_owned,
                generation_set,
                asset_writes.first(),
            )?;
        }
        let mut built = Vec::with_capacity(asset_writes.len());
        for fact in &asset_writes {
            built.push(store.persist_generated_asset(
                &project_id,
                &job_id_owned,
                &generation_set_id,
                fact,
            )?);
        }
        for attempt_id in promoted_attempts {
            let _ = sceneworks_core::attempt_staging::cleanup_empty_attempt_staging_after_promotion(
                &project_path,
                &job_id_owned,
                &attempt_id,
            );
        }
        Ok(built)
    })
    .await?;
    if job.job_type == JobType::PersonDetect {
        if let Some(frame) = built.into_iter().next() {
            result.insert("frameAssetId".to_owned(), frame["id"].clone());
            result.insert("frameAsset".to_owned(), frame);
        }
    } else {
        let asset_ids: Vec<Value> = built
            .iter()
            .filter_map(|asset| asset.get("id").cloned())
            .collect();
        result.insert("assets".to_owned(), Value::Array(built));
        result.insert("assetIds".to_owned(), Value::Array(asset_ids));
    }
    result.remove("assetWrites");
    result.remove("generationSet");
    Ok(())
}

/// Replace any worker-authored ownership marker with the server-authored relationship persisted
/// on the ordinary raster child. This makes the intermediate hidden and cleanup-owned in its first
/// sidecar write, rather than exposing it until the workflow coordinator's next poll.
pub(crate) fn stamp_vector_workflow_asset_writes(
    job_type: &JobType,
    payload: &JsonObject,
    job_id: &str,
    asset_writes: &mut [Value],
) {
    const OWNERSHIP_KEY: &str = "vectorWorkflowOwnership";
    for fact in asset_writes.iter_mut() {
        if let Some(object) = fact.as_object_mut() {
            object.remove(OWNERSHIP_KEY);
        }
    }
    if !matches!(job_type, JobType::ImageGenerate) {
        return;
    }
    let Some(parent_job_id) = payload
        .get("workflowParentId")
        .and_then(Value::as_str)
        .filter(|id| valid_server_workflow_id(id, "job_"))
    else {
        return;
    };
    let Some(workflow_id) = payload
        .get("workflowId")
        .and_then(Value::as_str)
        .filter(|id| valid_server_workflow_id(id, "vwf_"))
    else {
        return;
    };
    if !valid_server_workflow_id(job_id, "job_") {
        return;
    }
    let ownership = json!({
        "role": "retained_intermediate",
        "publication": "unpublished",
        "workflowId": workflow_id,
        "parentJobId": parent_job_id,
        "childJobId": job_id,
        "hidden": true,
    });
    for fact in asset_writes {
        if let Some(object) = fact.as_object_mut() {
            object.insert(OWNERSHIP_KEY.to_owned(), ownership.clone());
        }
    }
}

fn valid_server_workflow_id(value: &str, prefix: &str) -> bool {
    value.strip_prefix(prefix).is_some_and(|suffix| {
        !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_alphanumeric())
    })
}

/// Attempts LoRA registration for a job reporting completion, returning result
/// fields that describe the outcome — or `None` when the job is not a real
/// training run with a staged output. Never errors the progress update: a
/// registration failure is logged and surfaced via `loraRegistered: false` +
/// `loraRegistrationError` so the trained output is not silently lost.
pub(crate) async fn register_completed_training_lora(
    state: &AppState,
    job_id: &str,
) -> Option<JsonObject> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await
    .ok()?;
    if !matches!(job.job_type, JobType::LoraTrain) {
        return None;
    }
    match register_trained_lora(state, &job).await {
        Ok(None) => None,
        Ok(Some((lora_id, manifest_path))) => {
            let mut status = JsonObject::new();
            status.insert("loraRegistered".to_owned(), Value::Bool(true));
            status.insert("loraId".to_owned(), Value::String(lora_id));
            status.insert(
                "loraManifestPath".to_owned(),
                Value::String(manifest_path.display().to_string()),
            );
            Some(status)
        }
        Err(error) => {
            tracing::error!(
                event = "lora_registration_failed",
                jobId = %job.id,
                detail = %error.detail,
                "failed to register trained LoRA"
            );
            let mut status = JsonObject::new();
            status.insert("loraRegistered".to_owned(), Value::Bool(false));
            status.insert(
                "loraRegistrationError".to_owned(),
                Value::String(error.detail),
            );
            Some(status)
        }
    }
}

/// Registers a completed real training run's output as a normal SceneWorks LoRA,
/// returning the registered `(lora_id, manifest_path)` or `None` when there is
/// nothing to register (a dry run, or a job without a staged entry).
///
/// Security: the manifest path and output directory are recomputed from the
/// run's scope, owning project, and a validated LoRA id — never from the
/// (mutable) job payload — so a crafted or duplicated `lora_train` job cannot
/// redirect the manifest write outside the two canonical LoRA manifests
/// (`config_dir/manifests/user.loras.jsonc` or `<project>/loras/manifest.jsonc`).
/// A run whose adapter is missing under the recomputed output dir registers
/// nothing, so a failed/canceled/unwritten job never leaves a broken entry. The
/// entry shows up in `/api/v1/loras` and is selectable in the Studio (Image or
/// Video Studio, by LoRA family).
pub(crate) async fn register_trained_lora(
    state: &AppState,
    job: &JobSnapshot,
) -> Result<Option<(String, PathBuf)>, ApiError> {
    if job
        .payload
        .get("dryRun")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        return Ok(None);
    }
    // sc-15036 — a FULL base fine-tune does not produce an adapter at all. It writes a diffusers
    // transformer component directory (a full fine-tuned base checkpoint, ~8 GB) into a DIFFERENT
    // tree, and it belongs in the model catalog, not the LoRA library. `register_completed_base_\
    // checkpoint` owns it; defer here so exactly one registrar claims each job. Keyed on the plan's
    // `outputKind` — the one discriminator `sceneworks_core::training::training_output_kind` stamps
    // — not on a second reading of `networkType`.
    if job_plan_is_base_checkpoint(job) {
        return Ok(None);
    }
    let Some(manifest_entry) = job
        .payload
        .get("manifestEntry")
        .and_then(Value::as_object)
        .cloned()
    else {
        return Ok(None);
    };
    // Derive the security-sensitive fields from the entry but trust nothing: the
    // scope is validated by `resolve_training_output_location`, and the id must be
    // a safe single path component before it can name an output dir / manifest.
    let scope = manifest_entry
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or("project")
        .to_owned();
    let lora_id = manifest_entry
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("Training manifest entry requires an id"))?
        .to_owned();
    validate_lora_id_component(&lora_id)?;

    // Recompute the output dir and manifest path from trusted inputs; the job
    // payload's own manifest/output paths are deliberately ignored.
    let (output_dir, manifest_path) =
        resolve_training_output_location(state, &scope, job.project_id.as_deref(), &lora_id)
            .await?;
    // Register the adapter file(s) the plan declared, validated as plain in-tree
    // files that exist under the recomputed output dir. Using the declared final
    // name (not the first `.safetensors` on disk) means a step checkpoint sharing
    // the directory is never registered in place of the final adapter, while the
    // validation still rejects any `..`-traversing name a crafted payload injects.
    let Some(files) = trusted_adapter_files(manifest_entry.get("files"), &output_dir) else {
        return Err(ApiError::internal(format!(
            "No declared trained adapter found under {}; skipping LoRA registration",
            output_dir.display()
        )));
    };

    use sceneworks_core::training::ideogram;
    let ideogram_mode = match job
        .payload
        .get("plan")
        .and_then(|plan| plan.pointer("/target/kernel"))
        .and_then(Value::as_str)
    {
        Some(ideogram::CAPTIONED_KERNEL) => Some("captioned"),
        Some(ideogram::EDIT_KERNEL) => Some("edit"),
        _ => None,
    };
    if let Some(mode) = ideogram_mode {
        use sceneworks_core::{lora_family, model_family};
        if manifest_entry.get("family").and_then(Value::as_str)
            != Some(model_family::IDEOGRAM_4_6_DEV)
            || manifest_entry.get("baseModel").and_then(Value::as_str) != Some(ideogram::BASE_ID)
            || manifest_entry.get("trainingMode").and_then(Value::as_str) != Some(mode)
        {
            return Err(ApiError::internal(
                "Ideogram 4.6 Dev training manifest has inconsistent base or mode.",
            ));
        }
        for file in &files {
            let header =
                crate::loras::read_safetensors_header_for_api(&lora_id, &output_dir.join(file))?;
            lora_family::validate_ideogram_46_adapter_header(&header)
                .map_err(ApiError::bad_request)?;
            if lora_family::detect_lora_family(&header).as_deref()
                != Some(model_family::IDEOGRAM_4_6_DEV)
                || lora_family::read_adapter_metadata(&header)
                    .ideogram_46_training_mode
                    .as_deref()
                    != Some(mode)
            {
                return Err(ApiError::internal(
                    "Trained adapter did not record the Ideogram 4.6 Dev family and dataset mode.",
                ));
            }
        }
    }

    // Overwrite the security-sensitive fields with the trusted values, keeping
    // the descriptive metadata (name, family, triggerWords, baseModel,
    // provenance) the submit step captured. `source.path` stays relative so
    // `normalize_lora_entry` resolves it under the scope root.
    let mut entry = manifest_entry;
    if job
        .payload
        .contains_key(sceneworks_core::training::ltx_clip::PREPARATION_KEY)
    {
        let result = job
            .result
            .get("ltxPreparedClips")
            .filter(|receipts| receipts.as_array().is_some_and(|items| !items.is_empty()))
            .ok_or_else(|| {
                ApiError::internal("Completed clip training has no preparation provenance")
            })?;
        let provenance = entry
            .get_mut("provenance")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| ApiError::internal("Completed clip training has no run provenance"))?;
        provenance.insert("trainingJobId".to_owned(), json!(job.id));
        provenance.insert("ltxPreparedClips".to_owned(), result.clone());
    }
    entry.insert("id".to_owned(), Value::String(lora_id.clone()));
    entry.insert("scope".to_owned(), Value::String(scope));
    entry.insert(
        "source".to_owned(),
        json!({ "provider": "training", "path": format!("loras/{lora_id}") }),
    );
    entry.insert(
        "files".to_owned(),
        Value::Array(files.into_iter().map(Value::String).collect()),
    );
    entry.insert("updatedAt".to_owned(), Value::String(now_rfc3339()));

    let upsert_id = lora_id.clone();
    mutate_manifest_entries(state, &manifest_path, "loras", move |entries| {
        // Replace any prior entry with this id (re-run) so provenance refreshes
        // without duplicating, preserving the original createdAt.
        let created_at = entries
            .iter()
            .find(|item| item.get("id").and_then(Value::as_str) == Some(upsert_id.as_str()))
            .and_then(|item| item.get("createdAt").cloned());
        let mut entries = entries
            .into_iter()
            .filter(|item| item.get("id").and_then(Value::as_str) != Some(upsert_id.as_str()))
            .collect::<Vec<_>>();
        let mut entry = entry;
        if let Some(created_at) = created_at {
            entry.insert("createdAt".to_owned(), created_at);
        }
        entries.push(Value::Object(entry));
        Ok((entries, ()))
    })
    .await?;
    Ok(Some((lora_id, manifest_path)))
}

/// Whether a training job's resolved plan declares it produces a FULL base checkpoint (sc-15036).
///
/// Reads the plan's own `target.outputKind` — the single discriminator
/// `sceneworks_core::training::training_output_kind` stamps at submit — rather than re-deriving the
/// answer from `advanced.networkType` a second time here. The expected token comes from the enum
/// itself, so renaming the variant's wire value cannot silently orphan this gate. Fails closed: a
/// job with no plan, or any other kind, is not a base checkpoint.
fn job_plan_is_base_checkpoint(job: &JobSnapshot) -> bool {
    job.payload
        .get("plan")
        .and_then(|plan| plan.get("target"))
        .and_then(|target| target.get("outputKind"))
        .and_then(Value::as_str)
        == Some(sceneworks_core::training::TrainingOutputKind::BaseCheckpoint.as_str())
}

/// The model-catalog analog of [`register_completed_training_lora`] (sc-15036, epic 14034 F6).
///
/// A completing FULL base fine-tune leaves a diffusers transformer component directory that neither
/// existing registrar has a shape for: the LoRA registry offers adapters to stack onto a base, and
/// this artifact IS a base. Without this the run trains, converges, writes a valid checkpoint — and
/// the checkpoint cannot be selected at generation, which is not a delivered capability.
///
/// Registers it into the user MODEL catalog, which is also what makes it appear without a restart:
/// `mutate_manifest_entries` invalidates `state.model_catalog_cache` on any `"models"` write, and
/// the web already refetches `/api/v1/models` on a completed `lora_train` job. (Note the
/// `terminal_model_job_changes_catalog` hook is NOT the right seam for this — it fires in
/// `update_job_progress` BEFORE `apply_progress_side_effects` runs, so it would invalidate a
/// generation older than the write it is meant to publish.)
///
/// Never errors the progress update: a failure is logged and surfaced via
/// `baseCheckpointRegistered: false` + `baseCheckpointRegistrationError` so the trained checkpoint is
/// not silently lost.
pub(crate) async fn register_completed_base_checkpoint(
    state: &AppState,
    job_id: &str,
) -> Option<JsonObject> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await
    .ok()?;
    if !matches!(job.job_type, JobType::LoraTrain) || !job_plan_is_base_checkpoint(&job) {
        return None;
    }
    match register_trained_base_checkpoint(state, &job).await {
        Ok(None) => None,
        Ok(Some((model_id, manifest_path))) => {
            let mut status = JsonObject::new();
            status.insert("baseCheckpointRegistered".to_owned(), Value::Bool(true));
            status.insert("baseCheckpointModelId".to_owned(), Value::String(model_id));
            status.insert(
                "baseCheckpointManifestPath".to_owned(),
                Value::String(manifest_path.display().to_string()),
            );
            Some(status)
        }
        Err(error) => {
            tracing::error!(
                event = "base_checkpoint_registration_failed",
                job_id,
                status = error.status.as_u16(),
                detail = %error.detail,
                "trained base checkpoint could not be registered into the model catalog"
            );
            let mut status = JsonObject::new();
            status.insert("baseCheckpointRegistered".to_owned(), Value::Bool(false));
            status.insert(
                "baseCheckpointRegistrationError".to_owned(),
                Value::String(error.detail.clone()),
            );
            Some(status)
        }
    }
}

/// Upsert the completed full fine-tune's checkpoint into the user model catalog (sc-15036).
///
/// Same trusted-input discipline as [`register_trained_lora`]: the id is validated to a safe single
/// path component, and the output dir + manifest path are RECOMPUTED from it rather than read back
/// from the mutable job payload. Two things differ, both because the artifact is a model:
///
///   what `trusted_adapter_files`'s `is_file()` contract cannot express; and
/// * `paths.model` is stamped with the recomputed absolute directory, so the catalog's install-state
///   derivation and the worker's render lane resolve the same path the API just validated.
///
/// `apply_model_manifest_defaults` then fills the family surface (`adapter`, `capabilities`,
/// resolutions/defaults, `loraCompatibility`) exactly as the model-import job does, so a fine-tune
/// arrives in the Studio with its base's surface rather than a bare 4-option resolution list.
pub(crate) async fn register_trained_base_checkpoint(
    state: &AppState,
    job: &JobSnapshot,
) -> Result<Option<(String, PathBuf)>, ApiError> {
    if job
        .payload
        .get("dryRun")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        return Ok(None);
    }
    let Some(manifest_entry) = job
        .payload
        .get("manifestEntry")
        .and_then(Value::as_object)
        .cloned()
    else {
        return Ok(None);
    };
    let model_id = manifest_entry
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("Training manifest entry requires an id"))?
        .to_owned();
    let source_model_id = job
        .payload
        .get("plan")
        .and_then(|plan| plan.pointer("/target/baseModel"))
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(|| ApiError::internal("Training plan requires a base model identity"))?;
    if sceneworks_core::model_family::retired_model_family(source_model_id).is_some()
        || sceneworks_core::model_family::retired_model_entry(&manifest_entry).is_some()
    {
        return Ok(None);
    }
    validate_lora_id_component(&model_id)?;
    let (output_dir, manifest_path) = resolve_finetune_output_location(state, &model_id);

    // Iris-3B (sc-25685/sc-25686): the full-model export is `<output_dir>/<stem>/{config.yaml,
    // model.safetensors}` — upstream's export layout, which the generation engine loads as its
    // backbone resource unchanged — not Mage's diffusers transformer tree.
    if manifest_entry.get("family").and_then(Value::as_str)
        == Some(sceneworks_core::training::iris::IRIS_FAMILY)
    {
        let entry = crate::iris_training::iris_full_checkpoint_entry(
            job,
            manifest_entry,
            &output_dir,
            &model_id,
        )?;
        let export = entry
            .get("paths")
            .and_then(|paths| paths.get("model"))
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .ok_or_else(|| ApiError::internal("Iris export path missing"))?;
        tokio::fs::write(
            export.join(".sceneworks-download-complete.json"),
            serde_json::to_vec_pretty(&json!({
                "modelId": model_id,
                "provider": "training",
                "jobId": job.id,
                "completedAt": now_rfc3339(),
            }))
            .map_err(|error| ApiError::internal(error.to_string()))?,
        )
        .await
        .map_err(|error| {
            ApiError::internal(format!(
                "Could not mark the Iris export at {} as installed: {error}",
                export.display()
            ))
        })?;
        sceneworks_core::produced_artifacts::write_produced_artifact_receipt(
            &export,
            &job.id,
            source_model_id,
            &model_id,
        )
        .map_err(|error| ApiError::internal(format!("Could not attest Iris export: {error}")))?;
        let upsert_id = model_id.clone();
        mutate_manifest_entries(state, &manifest_path, "models", move |entries| {
            let created_at = entries
                .iter()
                .find(|item| item.get("id").and_then(Value::as_str) == Some(upsert_id.as_str()))
                .and_then(|item| item.get("createdAt").cloned());
            let mut entries = entries
                .into_iter()
                .filter(|item| item.get("id").and_then(Value::as_str) != Some(upsert_id.as_str()))
                .collect::<Vec<_>>();
            let mut entry = entry;
            if let Some(created_at) = created_at {
                entry.insert("createdAt".to_owned(), created_at);
            }
            entries.push(Value::Object(entry));
            Ok((entries, ()))
        })
        .await?;
        return Ok(Some((model_id, manifest_path)));
    }

    Ok(None)
}

/// The control-overlay analog of [`register_completed_training_lora`] (sc-10165, epic 10159 B4). A
/// completing `ControlTraining` run leaves a trained overlay in its output dir that nothing yet
/// registers (`register_completed_training_lora` is `LoraTrain`-only), so a Krea ControlNet was produced
/// but not usable in generation. This registers it into the control-overlay manifest. Never errors the
/// progress update: a failure is logged and surfaced via `controlOverlayRegistered: false` +
/// `controlOverlayRegistrationError` so the trained output is not silently lost.
pub(crate) async fn register_completed_control_overlay(
    state: &AppState,
    job_id: &str,
) -> Option<JsonObject> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await
    .ok()?;
    if !matches!(job.job_type, JobType::ControlTraining) {
        return None;
    }
    match register_trained_control_overlay(state, &job).await {
        Ok(None) => None,
        Ok(Some((overlay_id, manifest_path))) => {
            let mut status = JsonObject::new();
            status.insert("controlOverlayRegistered".to_owned(), Value::Bool(true));
            status.insert("controlOverlayId".to_owned(), Value::String(overlay_id));
            status.insert(
                "controlOverlayManifestPath".to_owned(),
                Value::String(manifest_path.display().to_string()),
            );
            Some(status)
        }
        Err(error) => {
            tracing::error!(
                event = "control_overlay_registration_failed",
                jobId = %job.id,
                detail = %error.detail,
                "failed to register trained control overlay"
            );
            let mut status = JsonObject::new();
            status.insert("controlOverlayRegistered".to_owned(), Value::Bool(false));
            status.insert(
                "controlOverlayRegistrationError".to_owned(),
                Value::String(error.detail),
            );
            Some(status)
        }
    }
}

/// Registers a completed control-training run's overlay as a SceneWorks control overlay, returning the
/// registered `(overlay_id, manifest_path)` or `None` when there is nothing to register (a dry run, or a
/// job without a staged entry).
///
/// Security: mirrors [`register_trained_lora`] exactly — the manifest path and output dir are recomputed
/// from the run's scope, owning project, and a validated overlay id (never the mutable job payload), so a
/// crafted or duplicated job cannot redirect the write outside the two canonical control-overlay
/// manifests (`config_dir/manifests/user.control_overlays.jsonc` or
/// `<project>/control-overlays/manifest.jsonc`). A run whose overlay is missing under the recomputed dir
/// registers nothing. The entry lands in the `controlOverlays` field and is selectable as a ControlNet
/// for its backbone in the Studio.
pub(crate) async fn register_trained_control_overlay(
    state: &AppState,
    job: &JobSnapshot,
) -> Result<Option<(String, PathBuf)>, ApiError> {
    if job
        .payload
        .get("dryRun")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        return Ok(None);
    }
    let Some(manifest_entry) = job
        .payload
        .get("manifestEntry")
        .and_then(Value::as_object)
        .cloned()
    else {
        return Ok(None);
    };
    let scope = manifest_entry
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or("project")
        .to_owned();
    let overlay_id = manifest_entry
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("Control training manifest entry requires an id"))?
        .to_owned();
    validate_lora_id_component(&overlay_id)?;

    // Recompute the output dir + manifest path from trusted inputs; the payload's own paths are ignored.
    let (output_dir, manifest_path) = resolve_control_overlay_output_location(
        state,
        &scope,
        job.project_id.as_deref(),
        &overlay_id,
    )
    .await?;
    let Some(files) = trusted_adapter_files(manifest_entry.get("files"), &output_dir) else {
        return Err(ApiError::internal(format!(
            "No declared trained overlay found under {}; skipping control-overlay registration",
            output_dir.display()
        )));
    };

    // Overwrite the security-sensitive fields with trusted values, keeping the descriptive control
    // metadata (name, controlType, controlEngine, backbone, baseModel, kind, provenance) the submit step
    // captured. `source.path` stays relative so the catalog resolves it under the scope root.
    let mut entry = manifest_entry;
    entry.insert("id".to_owned(), Value::String(overlay_id.clone()));
    entry.insert("scope".to_owned(), Value::String(scope));
    entry.insert(
        "source".to_owned(),
        json!({ "provider": "training", "path": format!("control-overlays/{overlay_id}") }),
    );
    entry.insert(
        "files".to_owned(),
        Value::Array(files.into_iter().map(Value::String).collect()),
    );
    entry.insert("updatedAt".to_owned(), Value::String(now_rfc3339()));

    let upsert_id = overlay_id.clone();
    mutate_manifest_entries(state, &manifest_path, "controlOverlays", move |entries| {
        // Replace any prior entry with this id (re-run) so provenance refreshes without duplicating,
        // preserving the original createdAt.
        let created_at = entries
            .iter()
            .find(|item| item.get("id").and_then(Value::as_str) == Some(upsert_id.as_str()))
            .and_then(|item| item.get("createdAt").cloned());
        let mut entries = entries
            .into_iter()
            .filter(|item| item.get("id").and_then(Value::as_str) != Some(upsert_id.as_str()))
            .collect::<Vec<_>>();
        let mut entry = entry;
        if let Some(created_at) = created_at {
            entry.insert("createdAt".to_owned(), created_at);
        }
        entries.push(Value::Object(entry));
        Ok((entries, ()))
    })
    .await?;
    Ok(Some((overlay_id, manifest_path)))
}

#[cfg(test)]
mod imported_policy_replay_tests {
    use super::replay_selection_uses_moss;
    use serde_json::json;

    #[test]
    fn replay_policy_follows_the_selected_checkpoint_and_its_compatible_base() {
        let entry = json!({"id":"serenity","family":"moss-image","baseModel":"moss_image_base"});
        assert!(replay_selection_uses_moss("serenity", entry.as_object()));
        // A saved carrier cannot lend the old model's policy to a switched selection.
        assert!(!replay_selection_uses_moss("different", entry.as_object()));
        let incompatible = json!({"id":"serenity","family":"krea_2","baseModel":"moss_image_base","policyModel":"moss_image_base"});
        assert!(!replay_selection_uses_moss(
            "serenity",
            incompatible.as_object()
        ));
        assert!(replay_selection_uses_moss("moss_image_sft", None));
    }
}

#[cfg(test)]
mod portable_replay_tests {
    use super::*;
    use sceneworks_core::model_artifacts::portable_binding::{
        canonical_authored_options_sha256, PortableArtifactFile, PortableArtifactMember,
        PortableJobBinding, PortableModelBinding, PortableRouteBinding, PortableSourceIdentity,
    };
    use sceneworks_core::model_artifacts::{ArtifactIdentity, ArtifactMemberRole};
    use std::collections::BTreeMap;

    fn binding(backends: &[(&str, &str)], digest: &str) -> Value {
        let authored = json!({"model":"fixture"});
        let authored_hash = canonical_authored_options_sha256(&authored).unwrap();
        let routes = backends
            .iter()
            .map(|(backend, platform)| {
                let model = PortableModelBinding::new(
                    "modelManifestEntry",
                    "fixture",
                    *backend,
                    "default",
                    None,
                    &authored_hash,
                    vec![PortableArtifactMember {
                        role: ArtifactMemberRole::Primary,
                        component_id: None,
                        source: PortableSourceIdentity::Revision {
                            identity: ArtifactIdentity::pinned(
                                "fixture/model",
                                "1".repeat(40),
                                "default",
                            )
                            .unwrap(),
                        },
                        tier: None,
                        files: vec![PortableArtifactFile {
                            relative_path: "weights.safetensors".into(),
                            size_bytes: 1,
                            sha256: format!("sha256:{digest}"),
                        }],
                    }],
                )
                .unwrap();
                let route = PortableRouteBinding::new(*backend, *platform, vec![model]).unwrap();
                (route.key(), route)
            })
            .collect::<BTreeMap<_, _>>();
        serde_json::to_value(PortableJobBinding::new(authored, routes).unwrap()).unwrap()
    }

    #[test]
    fn duplicate_can_narrow_only_to_an_original_frozen_route() {
        let frozen = binding(&[("mlx", "macos"), ("candle", "linux")], &"a".repeat(64));
        let narrow = binding(&[("mlx", "macos")], &"a".repeat(64));
        let new_route = binding(&[("candle", "windows")], &"a".repeat(64));
        let changed_bytes = binding(&[("mlx", "macos")], &"b".repeat(64));
        assert!(portable_replay_matches_frozen(&frozen, &narrow, true).unwrap());
        assert!(!portable_replay_matches_frozen(&frozen, &narrow, false).unwrap());
        assert!(!portable_replay_matches_frozen(&frozen, &new_route, true).unwrap());
        assert!(!portable_replay_matches_frozen(&frozen, &changed_bytes, true).unwrap());
    }
}

#[cfg(test)]
mod image_manifest_projection_tests {
    use super::*;

    #[test]
    fn worker_projection_removes_only_the_exact_soft_openpose_component() {
        let primary = json!({
            "provider": "huggingface",
            "repo": "SceneWorks/sdxl-base-mlx",
            "files": ["q4/*"]
        });
        let hard = json!({
            "coRequisite": true,
            "componentId": "vae_fp16_fix",
            "repo": "madebyollin/sdxl-vae-fp16-fix"
        });
        let selected_vae = json!({
            "coRequisite": true,
            "required": "soft",
            "componentId": "vae",
            "repo": "operator/selected-vae",
            "files": ["vae.safetensors"]
        });
        let openpose = json!({
            "coRequisite": true,
            "required": "soft",
            "componentId": "controlnet_openpose",
            "repo": "xinsir/controlnet-openpose-sdxl-1.0",
            "files": ["diffusion_pytorch_model.safetensors"]
        });
        let entry = json!({
            "id": "projection-probe",
            "downloads": [
                primary.clone(),
                hard.clone(),
                selected_vae.clone(),
                openpose
            ],
            "ui": { "description": "preserved metadata" }
        });

        assert_eq!(
            project_image_manifest_for_worker(entry),
            json!({
                "id": "projection-probe",
                "downloads": [primary, hard, selected_vae],
                "ui": { "description": "preserved metadata" }
            }),
            "projection must remove only required:soft/controlnet_openpose and preserve every other Value exactly"
        );
    }
}

/// Compute the catalog-only submit-time minimum memory warning against the target host's
/// capacity (`SW-7417` / `MMA-1` / `E4`, `D8`).
///
/// Called strictly BEFORE `capture_portable_model_binding` with zero model-file reads. Never
/// refuses a submission: returns `Some(MemoryWarning)` when the computed minimum exceeds the
/// host's usable capacity (total minus reserve), or `None` when it fits, when no minimum is
/// available, or when no compatible worker capacity is known.
pub(crate) async fn evaluate_submit_memory_warning(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
) -> Result<Option<sceneworks_core::admission::MemoryWarning>, ApiError> {
    let backend = crate::generation::enqueue_backend(state);
    let visible_devices =
        if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining) && backend != "mlx" {
            let workers = store_call(state.clone(), |store, _timeout| store.list_workers()).await?;
            sceneworks_core::training::iris::curricula::max_worker_devices(
                workers
                    .iter()
                    .filter(|worker| {
                        !matches!(worker.status, WorkerStatus::Offline)
                            && sceneworks_core::jobs_store::worker_matches_requested_gpu(
                                worker,
                                requested_gpu,
                            )
                    })
                    .map(|worker| worker.gpu_id.as_str()),
            )
        } else {
            1
        };
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    let registry = sceneworks_core::admission::MinimumRegistry::default_providers();
    let ctx =
        sceneworks_core::admission::MinimumLookupContext::new(job_type, payload, backend, store)
            .with_visible_devices(visible_devices);
    let sceneworks_core::admission::MinimumResolution::Resolved(minimum) = registry.compute(&ctx)
    else {
        return Ok(None);
    };
    let capacity =
        resolve_submit_host_capacity_for_domain(state, backend, minimum.domain, requested_gpu)
            .await?;
    Ok(
        sceneworks_core::admission::evaluate_submit_capacity_with_minimum(minimum, capacity)
            .into_warning(),
    )
}

/// Pure submit-time minimum-vs-capacity check shared by production API endpoints and tests.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn evaluate_submit_memory_warning_with_capacity(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
    capacity: Option<sceneworks_core::admission::HostCapacity>,
) -> Option<sceneworks_core::admission::MemoryWarning> {
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    evaluate_submit_memory_warning_with_store_and_capacity(
        job_type, payload, backend, 1, store, capacity,
    )
}

/// Pure submit-time minimum-vs-capacity check with injectable anchor store and visible device
/// count (`SW-7422` / `MMA-6`, `E4`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn evaluate_submit_memory_warning_with_store_and_capacity(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &str,
    visible_devices: u64,
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    capacity: Option<sceneworks_core::admission::HostCapacity>,
) -> Option<sceneworks_core::admission::MemoryWarning> {
    let registry = sceneworks_core::admission::MinimumRegistry::default_providers();
    let ctx =
        sceneworks_core::admission::MinimumLookupContext::new(job_type, payload, backend, store)
            .with_visible_devices(visible_devices);
    sceneworks_core::admission::evaluate_submit_capacity_minimum(&ctx, &registry, capacity)
        .into_warning()
}

/// Build a Candle [`HostCapacity`] with SW-F352's dedicated-VRAM allocator slack
/// (`DEDICATED_VRAM_ALLOCATOR_SLACK_GB`, 2.0 GiB). Lanes whose minimums already include reserve
/// (such as Iris Candle floors) override this via [`MinimumReserveRule::IncludedInMinimum`].
fn candle_submit_host_capacity(total_bytes: u64) -> sceneworks_core::admission::HostCapacity {
    sceneworks_core::admission::HostCapacity::new(
        sceneworks_core::admission::BudgetDomain::DeviceVram,
        total_bytes,
        sceneworks_core::host_capacity::candle_vram_reserve_bytes(),
    )
}

/// Resolve host capacity for the specific [`BudgetDomain`] required by the computed minimum
/// (`SW-7423`, `D9 a`, `E4`): host-memory jobs (`ModelConvert`, off-Mac transcription) compare
/// against local host RAM capacity rather than GPU VRAM.
async fn resolve_submit_host_capacity_for_domain(
    state: &AppState,
    backend: &str,
    domain: sceneworks_core::admission::BudgetDomain,
    requested_gpu: &str,
) -> Result<Option<sceneworks_core::admission::HostCapacity>, ApiError> {
    if domain == sceneworks_core::admission::BudgetDomain::HostRam {
        return Ok(sceneworks_core::host_capacity::probe_local_host_ram_total_capacity().ok());
    }
    resolve_submit_host_capacity(state, backend, requested_gpu).await
}

/// Resolve the target machine's usable memory capacity for submit-time admission (`E4`).
///
/// - On a co-located MLX host (macOS): reads local unified memory (honouring
///   `SCENEWORKS_MLX_MEMORY_CAP_GB`) less the SW-F352 unified reserve when `requested_gpu` matches
///   `"auto"` or `"mlx"`.
/// - Otherwise (remote worker or Candle host): uses `SCENEWORKS_CUDA_VRAM_CAP_GB` when set, else
///   the largest `utilization.memory_total_mb` reported by compatible registered workers eligible
///   for `requested_gpu` (sharing `jobs_store::worker_matches_requested_gpu`), with SW-F352's
///   2.0 GiB dedicated-VRAM allocator slack, or `None` when none is known.
async fn resolve_submit_host_capacity(
    state: &AppState,
    backend: &str,
    requested_gpu: &str,
) -> Result<Option<sceneworks_core::admission::HostCapacity>, ApiError> {
    use sceneworks_core::admission::{BudgetDomain, HostCapacity};

    const BYTES_PER_MIB: u64 = 1024 * 1024;
    if backend == "mlx" {
        if requested_gpu == "auto" || requested_gpu.eq_ignore_ascii_case("mlx") {
            if let Ok(capacity) = sceneworks_core::host_capacity::probe_mlx_total_unified_capacity()
            {
                return Ok(Some(capacity));
            }
        }
        let workers = store_call(state.clone(), |store, _timeout| store.list_workers()).await?;
        let max_mb = workers
            .iter()
            .filter(|worker| {
                worker.gpu_id == "mlx"
                    && sceneworks_core::jobs_store::worker_matches_requested_gpu(
                        worker,
                        requested_gpu,
                    )
            })
            .filter_map(|worker| worker.utilization.as_ref()?.memory_total_mb)
            .max();
        return Ok(max_mb.map(|mb| {
            let total_bytes = mb.saturating_mul(BYTES_PER_MIB);
            let total_gib = (mb as f64) / 1024.0;
            let reserve_bytes =
                sceneworks_core::host_capacity::mlx_unified_reserve_bytes(total_gib);
            HostCapacity::new(BudgetDomain::UnifiedMemory, total_bytes, reserve_bytes)
        }));
    }

    if let Some(cap_gb) = sceneworks_core::host_capacity::cuda_vram_cap_gb() {
        let total_bytes = sceneworks_core::host_capacity::gib_to_bytes_rounded(cap_gb);
        return Ok(Some(candle_submit_host_capacity(total_bytes)));
    }
    let workers = store_call(state.clone(), |store, _timeout| store.list_workers()).await?;
    let max_mb = workers
        .iter()
        .filter(|worker| {
            worker.gpu_id != "mlx"
                && worker.gpu_id != "cpu"
                && sceneworks_core::jobs_store::worker_matches_requested_gpu(worker, requested_gpu)
        })
        .filter_map(|worker| worker.utilization.as_ref()?.memory_total_mb)
        .max();
    Ok(max_mb.map(|mb| candle_submit_host_capacity(mb.saturating_mul(BYTES_PER_MIB))))
}

#[cfg(test)]
mod submit_minimum_warning_tests {
    use super::*;
    use sceneworks_core::admission::{
        BudgetDomain, EvidenceBasis, HostCapacity, MemoryWarningPhase,
    };

    const GIB: u64 = 1024 * 1024 * 1024;

    /// Drive the exact API submit order: minimum capacity check -> binding capture -> atomic job
    /// store insert, with an injected binding-capture hook so tests prove the warning is computed
    /// strictly before `capture_portable_model_binding` and persisted atomically with zero model
    /// files on disk.
    fn submit_with_order_hooks<FBinding>(
        store: &JobsStore,
        job_type: JobType,
        payload: JsonObject,
        backend: &str,
        capacity: Option<HostCapacity>,
        mut capture_binding: FBinding,
    ) -> Result<(JobSnapshot, Vec<&'static str>), String>
    where
        FBinding: FnMut(Option<&sceneworks_core::admission::MemoryWarning>) -> Result<(), String>,
    {
        let mut order = Vec::new();
        let warning =
            evaluate_submit_memory_warning_with_capacity(&job_type, &payload, backend, capacity);
        order.push("minimum_check");
        capture_binding(warning.as_ref())?;
        order.push("binding_capture");
        let job = store
            .create_job(CreateJob {
                job_type,
                project_id: Some("proj-1".to_owned()),
                project_name: Some("Project".to_owned()),
                payload,
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: warning,
            })
            .map_err(|e| e.to_string())?;
        order.push("job_created");
        Ok((job, order))
    }

    #[test]
    fn ac3_colocated_submit_exceeding_capacity_is_accepted_with_warning_before_binding_capture() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = JobsStore::new(dir.path().join("jobs.db"));
        store.initialize().expect("initialize store");
        let payload = json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "count": 1,
            "variant": "q4"
        })
        .as_object()
        .cloned()
        .unwrap();

        // Co-located host with 1 GiB usable capacity (below minimax_h3_image MLX q4 minimum ~2.02 GB).
        let small_capacity = Some(HostCapacity::new(BudgetDomain::UnifiedMemory, GIB, 0));
        let mut binding_saw_warning = false;
        let (job, order) = submit_with_order_hooks(
            &store,
            JobType::ImageGenerate,
            payload.clone(),
            "mlx",
            small_capacity,
            |computed_warning| {
                // Binding capture runs ONLY AFTER the minimum check already produced the warning.
                binding_saw_warning = computed_warning.is_some();
                Ok(())
            },
        )
        .expect("below-capacity submit must be accepted (D8)");

        assert_eq!(
            order,
            vec!["minimum_check", "binding_capture", "job_created"]
        );
        assert!(
            binding_saw_warning,
            "minimum warning must be computed before capture_portable_model_binding runs"
        );
        let warning = job
            .memory_warning
            .as_ref()
            .expect("submit result job must carry memoryWarning");
        assert_eq!(warning.phase, MemoryWarningPhase::Submit);
        assert_eq!(warning.basis, EvidenceBasis::Measured);
        assert_eq!(warning.budget_bytes, GIB);
        assert!(warning.minimum_bytes > GIB);
        assert!(warning.message.contains("run out of memory"));
        // Verify persisted outside `payload` in SQLite.
        let reloaded = store.get_job(&job.id).expect("reload job");
        assert_eq!(reloaded.memory_warning, job.memory_warning);
        assert!(!reloaded.payload.contains_key("memoryWarning"));

        // Negative control: when capacity covers the minimum, no warning is attached.
        let large_capacity = Some(HostCapacity::new(
            BudgetDomain::UnifiedMemory,
            64 * GIB,
            8 * GIB,
        ));
        let (fitting_job, _) = submit_with_order_hooks(
            &store,
            JobType::ImageGenerate,
            payload.clone(),
            "mlx",
            large_capacity,
            |computed_warning| {
                assert!(computed_warning.is_none());
                Ok(())
            },
        )
        .expect("fitting submit succeeds");
        assert!(fitting_job.memory_warning.is_none());

        // Proves binding capture is never required for the minimum check itself: even if binding
        // capture fails (e.g., stub fails when called), the minimum warning is already computed.
        let mut computed_before_stub_failed = None;
        let err = submit_with_order_hooks(
            &store,
            JobType::ImageGenerate,
            payload,
            "mlx",
            small_capacity,
            |computed_warning| {
                computed_before_stub_failed = computed_warning.cloned();
                Err("binding capture stub failed".to_owned())
            },
        )
        .expect_err("binding stub error propagates");
        assert_eq!(err, "binding capture stub failed");
        assert!(
            computed_before_stub_failed.is_some(),
            "minimum warning must already be computed before binding capture is entered"
        );
    }

    #[test]
    fn e5_worker_progress_update_replaces_submit_warning_with_claim_warning_outside_payload() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = JobsStore::new(dir.path().join("jobs.db"));
        store.initialize().expect("initialize store");
        let payload = json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4"
        })
        .as_object()
        .cloned()
        .unwrap();
        let submit_warning = evaluate_submit_memory_warning_with_capacity(
            &JobType::ImageGenerate,
            &payload,
            "mlx",
            Some(HostCapacity::new(BudgetDomain::UnifiedMemory, GIB, 0)),
        )
        .expect("submit warning");
        let job = store
            .create_job(CreateJob {
                job_type: JobType::Placeholder,
                project_id: Some("proj-1".to_owned()),
                project_name: Some("Project".to_owned()),
                payload: payload.clone(),
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: Some(submit_warning.clone()),
            })
            .expect("create job atomically with submit warning");
        assert_eq!(
            job.memory_warning.as_ref().map(|w| w.phase),
            Some(MemoryWarningPhase::Submit)
        );
        store
            .register_worker(sceneworks_core::jobs_store::RegisterWorker {
                worker_id: "worker-1".to_owned(),
                gpu_id: "mlx".to_owned(),
                gpu_name: Some("Apple Silicon".to_owned()),
                capabilities: vec![sceneworks_core::contracts::WorkerCapability::Placeholder],
                loaded_models: Vec::new(),
                utilization: None,
            })
            .expect("register worker");
        let claimed = store
            .claim_next_job("worker-1")
            .expect("claim job")
            .expect("claimed job");
        assert_eq!(claimed.id, job.id);
        assert_eq!(
            claimed.memory_warning.as_ref().map(|w| w.phase),
            Some(MemoryWarningPhase::Submit)
        );

        let active_attempt = store
            .active_attempt_claim(&job.id, "worker-1")
            .expect("load active attempt")
            .expect("active attempt");
        let attempt = sceneworks_core::jobs_store::AttemptProgressBinding {
            attempt_id: Some(&active_attempt.attempt_id),
            attempt_token: Some(&active_attempt.attempt_token),
            finalization_key: None,
        };
        let claim_warning = sceneworks_core::admission::MemoryWarning::below_minimum(
            Some("minimax_h3_image".to_owned()),
            Some("q4".to_owned()),
            Some("mlx".to_owned()),
            BudgetDomain::UnifiedMemory,
            submit_warning.minimum_bytes,
            EvidenceBasis::Measured,
            512 * 1024 * 1024,
            MemoryWarningPhase::Claim,
        );
        let outcome = store
            .update_job_progress_for_attempt_with_memory_warning(
                &job.id,
                ProgressUpdate {
                    status: JobStatus::Running,
                    stage: sceneworks_core::contracts::ProgressStage::Preparing,
                    progress: 0.05,
                    message: "Checking memory requirements".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: Some("mlx".to_owned()),
                    worker_id: Some("worker-1".to_owned()),
                },
                Some(&attempt),
                None,
                None,
                Some(&claim_warning),
            )
            .expect("update progress with claim warning");
        assert!(outcome.applied);
        let reloaded = store.get_job(&job.id).expect("reload job");
        assert_eq!(reloaded.memory_warning.as_ref(), Some(&claim_warning));
        assert!(!reloaded.payload.contains_key("memoryWarning"));

        // Subsequent progress reports without a new warning must preserve the recorded claim warning.
        let followup = store
            .update_job_progress_for_attempt_with_memory_warning(
                &job.id,
                ProgressUpdate {
                    status: JobStatus::Running,
                    stage: sceneworks_core::contracts::ProgressStage::Generating,
                    progress: 0.5,
                    message: "Denoising".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: Some("mlx".to_owned()),
                    worker_id: Some("worker-1".to_owned()),
                },
                Some(&attempt),
                None,
                None,
                None,
            )
            .expect("followup progress");
        assert!(followup.applied);
        let after_followup = store.get_job(&job.id).expect("reload job after followup");
        assert_eq!(after_followup.memory_warning.as_ref(), Some(&claim_warning));
        assert!(!after_followup.payload.contains_key("memoryWarning"));
    }

    #[test]
    fn candle_4gib_card_minimax_h3_bf16_emits_submit_warning_with_2gib_reserve() {
        let payload = json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "count": 1,
            "variant": "bf16"
        })
        .as_object()
        .cloned()
        .unwrap();
        let capacity = candle_submit_host_capacity(4 * GIB);
        assert_eq!(capacity.reserve_bytes, 2 * GIB);
        let warning = evaluate_submit_memory_warning_with_capacity(
            &JobType::ImageGenerate,
            &payload,
            "candle",
            Some(capacity),
        )
        .expect("4 GiB Candle card with 2 GiB reserve must emit submit warning for minimax_h3_image bf16");
        assert_eq!(warning.phase, MemoryWarningPhase::Submit);
        assert_eq!(warning.backend.as_deref(), Some("candle"));
        assert_eq!(warning.budget_bytes, 2 * GIB);
        assert!(warning.minimum_bytes > 2 * GIB && warning.minimum_bytes < 4 * GIB);

        // Iris Candle adapter@256px (floor 24 GiB, reserve already folded into floor) on a 24 GiB
        // card with the same 2 GiB default Candle capacity reserve must NOT falsely warn.
        let iris_payload = json!({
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
                    "resolution": 256,
                    "saveEvery": 50,
                    "seed": 42,
                    "optimizer": "adamw",
                    "advanced": { "networkType": "lora" }
                }
            }
        })
        .as_object()
        .cloned()
        .unwrap();
        assert!(
            evaluate_submit_memory_warning_with_capacity(
                &JobType::LoraTrain,
                &iris_payload,
                "candle",
                Some(candle_submit_host_capacity(24 * GIB)),
            )
            .is_none(),
            "Iris Candle floor already includes 2 GiB slack and must not double-subtract"
        );
    }

    #[test]
    fn llm_vlm_submit_capacity_warns_below_minimum_and_never_refuses() {
        use sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER_REPO;

        let rewrite_payload = json!({
            "task": "rewrite",
            "model": QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
            "prompt": "dramatic alpine storm",
        })
        .as_object()
        .cloned()
        .unwrap();

        // Qwen3.8-27B q4 on MLX has a 27 GiB catalog floor (reserve folded into floor).
        let warn = evaluate_submit_memory_warning_with_capacity(
            &JobType::PromptRefine,
            &rewrite_payload,
            "mlx",
            Some(HostCapacity::new(
                BudgetDomain::UnifiedMemory,
                27 * GIB - 1,
                2 * GIB,
            )),
        )
        .expect("Rewrite below minimum capacity must emit submit warning");
        assert_eq!(warn.phase, MemoryWarningPhase::Submit);
        assert_eq!(warn.minimum_bytes, 27 * GIB);
        assert_eq!(warn.basis, EvidenceBasis::Floor);

        assert!(
            evaluate_submit_memory_warning_with_capacity(
                &JobType::PromptRefine,
                &rewrite_payload,
                "mlx",
                Some(HostCapacity::new(
                    BudgetDomain::UnifiedMemory,
                    27 * GIB,
                    2 * GIB,
                )),
            )
            .is_none(),
            "Rewrite at capacity == minimum must not warn"
        );

        // DatasetBatchDescribe (Qwen3.8-27B q4 MLX: 27 GiB catalog floor).
        let describe_payload = json!({
            "model": QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
        })
        .as_object()
        .cloned()
        .unwrap();
        let describe_warn = evaluate_submit_memory_warning_with_capacity(
            &JobType::DatasetBatchDescribe,
            &describe_payload,
            "mlx",
            Some(HostCapacity::new(
                BudgetDomain::UnifiedMemory,
                27 * GIB - 1,
                2 * GIB,
            )),
        )
        .expect("DatasetBatchDescribe below minimum capacity must emit submit warning");
        assert_eq!(describe_warn.phase, MemoryWarningPhase::Submit);
        assert_eq!(describe_warn.minimum_bytes, 27 * GIB);
        assert_eq!(describe_warn.basis, EvidenceBasis::Floor);
        assert!(
            evaluate_submit_memory_warning_with_capacity(
                &JobType::DatasetBatchDescribe,
                &describe_payload,
                "mlx",
                Some(HostCapacity::new(
                    BudgetDomain::UnifiedMemory,
                    27 * GIB,
                    2 * GIB,
                )),
            )
            .is_none(),
            "DatasetBatchDescribe at capacity == minimum must not warn"
        );

        // TrainingCaption (SenseNova-Loop-9B q4: 20 GiB MLX / 10 GiB Candle catalog floor).
        let loop_caption_payload = json!({
            "captioner": sceneworks_core::loop_utility::CAPTIONER,
            "modelNameOrPath": sceneworks_core::loop_utility::MODEL_REPO,
            "variant": "q4",
            "mode": "default",
        })
        .as_object()
        .cloned()
        .unwrap();
        let caption_warn = evaluate_submit_memory_warning_with_capacity(
            &JobType::TrainingCaption,
            &loop_caption_payload,
            "mlx",
            Some(HostCapacity::new(
                BudgetDomain::UnifiedMemory,
                20 * GIB - 1,
                2 * GIB,
            )),
        )
        .expect("TrainingCaption below minimum capacity must emit submit warning");
        assert_eq!(caption_warn.phase, MemoryWarningPhase::Submit);
        assert_eq!(caption_warn.minimum_bytes, 20 * GIB);
        assert_eq!(caption_warn.basis, EvidenceBasis::Floor);
        assert!(
            evaluate_submit_memory_warning_with_capacity(
                &JobType::TrainingCaption,
                &loop_caption_payload,
                "mlx",
                Some(HostCapacity::new(
                    BudgetDomain::UnifiedMemory,
                    20 * GIB,
                    2 * GIB,
                )),
            )
            .is_none(),
            "TrainingCaption at capacity == minimum must not warn"
        );
    }

    #[test]
    fn sw7423_submit_warnings_cover_audio_refmod_sam3_dataset_upscale_and_model_convert_host_ram() {
        let registry = sceneworks_core::admission::MinimumRegistry::default_providers();
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        let cases: Vec<(JobType, serde_json::Value, &str, BudgetDomain)> = vec![
            (
                JobType::AudioGenerate,
                json!({
                    "model": "yue_en_cot",
                    "quantTier": "q4",
                    "segments": 2,
                    "maxNewTokensPerSegment": 3000,
                    "prompt": "pop",
                    "lyrics": "[verse]\na\n[chorus]\nb"
                }),
                "candle",
                BudgetDomain::DeviceVram,
            ),
            (
                JobType::AudioGenerate,
                json!({
                    "model": "yue2",
                    "yue2": {
                        "kind": "create",
                        "tier": "q4",
                        "planning": "off",
                        "cfgScale": 1.0,
                        "lyrics": "[verse]\nhello",
                        "semanticSampling": { "maxTokens": 4000 }
                    }
                }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                JobType::AudioGenerate,
                json!({
                    "model": "yue2",
                    "yue2": {
                        "kind": "transcribe",
                        "sourceAudioAssetId": "rec-1",
                        "transcription": { "maxSeconds": 120.0 }
                    }
                }),
                "candle",
                BudgetDomain::HostRam,
            ),
            (
                JobType::RefModCreate,
                json!({ "projectId": "p1", "refModId": "rm-1" }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                JobType::ImageSegment,
                json!({ "sourceAssetId": "a1", "box": [0, 0, 100, 100] }),
                "candle",
                BudgetDomain::DeviceVram,
            ),
            (
                JobType::DatasetUpscale,
                json!({ "datasetId": "ds1", "factor": 4 }),
                "mlx",
                BudgetDomain::UnifiedMemory,
            ),
            (
                JobType::ModelConvert,
                json!({
                    "modelId": "ltx_2_3_eros",
                    "converter": "ltx_video",
                    "quantizeBits": 4
                }),
                "mlx",
                BudgetDomain::HostRam,
            ),
        ];

        for (job_type, payload, backend, domain) in cases {
            let payload_obj = payload.as_object().cloned().unwrap();
            let min = registry
                .compute(&sceneworks_core::admission::MinimumLookupContext::new(
                    &job_type,
                    &payload_obj,
                    backend,
                    store,
                ))
                .resolved()
                .expect("resolved minimum")
                .clone();
            assert_eq!(min.domain, domain);

            // At exact minimum -> no warning.
            let fits_cap = HostCapacity::new(domain, min.minimum_bytes, 0);
            assert!(
                evaluate_submit_memory_warning_with_capacity(
                    &job_type,
                    &payload_obj,
                    backend,
                    Some(fits_cap),
                )
                .is_none(),
                "{job_type:?} ({backend}) must not warn at capacity == minimum"
            );

            // 1 byte below minimum -> Submit warning, never refusal.
            let small_cap = HostCapacity::new(domain, min.minimum_bytes - 1, 0);
            let warn = evaluate_submit_memory_warning_with_capacity(
                &job_type,
                &payload_obj,
                backend,
                Some(small_cap),
            )
            .expect("must emit submit warning 1 byte below minimum");
            assert_eq!(warn.phase, MemoryWarningPhase::Submit);
            assert_eq!(warn.minimum_bytes, min.minimum_bytes);
            assert_eq!(warn.budget_bytes, min.minimum_bytes - 1);
        }
    }

    #[test]
    fn atomic_insert_visible_on_immediate_claim_and_idempotent_retry_preserves_worker_warning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = JobsStore::new(dir.path().join("jobs.db"));
        store.initialize().expect("initialize store");
        let payload = json!({
            "model": "minimax_h3_image",
            "width": 1024,
            "height": 1024,
            "variant": "q4"
        })
        .as_object()
        .cloned()
        .unwrap();
        let submit_warning = evaluate_submit_memory_warning_with_capacity(
            &JobType::ImageGenerate,
            &payload,
            "mlx",
            Some(HostCapacity::new(BudgetDomain::UnifiedMemory, GIB, 0)),
        )
        .expect("submit warning");

        // 1. Atomic insert via `create_job_with_portable_binding_once`: immediately visible on
        //    claim with ZERO follow-up `set_job_memory_warning` call.
        let job_id = "job_idempotent_memory_warning_test";
        let created = store
            .create_job_with_portable_binding_once(
                CreateJob {
                    job_type: JobType::Placeholder,
                    project_id: Some("proj-1".to_owned()),
                    project_name: Some("Project".to_owned()),
                    payload: payload.clone(),
                    requested_gpu: "auto".to_owned(),
                    source_job_id: None,
                    duplicate_of_job_id: None,
                    attempts: 1,
                    initial_status: None,
                    memory_warning: Some(submit_warning.clone()),
                },
                None,
                None,
                None,
                Some(job_id),
                false,
            )
            .expect("atomic create with submit warning");
        assert_eq!(created.memory_warning.as_ref(), Some(&submit_warning));

        store
            .register_worker(sceneworks_core::jobs_store::RegisterWorker {
                worker_id: "worker-atomic".to_owned(),
                gpu_id: "mlx".to_owned(),
                gpu_name: Some("Apple Silicon".to_owned()),
                capabilities: vec![sceneworks_core::contracts::WorkerCapability::Placeholder],
                loaded_models: Vec::new(),
                utilization: None,
            })
            .expect("register worker");
        let claimed = store
            .claim_next_job("worker-atomic")
            .expect("claim job")
            .expect("claimed job");
        assert_eq!(claimed.id, job_id);
        assert_eq!(
            claimed.memory_warning.as_ref(),
            Some(&submit_warning),
            "submit warning must be visible immediately on claim in the same transaction"
        );

        // 2. Worker upgrades warning to Claim (or Run) phase.
        let active_attempt = store
            .active_attempt_claim(job_id, "worker-atomic")
            .expect("load active attempt")
            .expect("active attempt");
        let attempt = sceneworks_core::jobs_store::AttemptProgressBinding {
            attempt_id: Some(&active_attempt.attempt_id),
            attempt_token: Some(&active_attempt.attempt_token),
            finalization_key: None,
        };
        let worker_claim_warning = sceneworks_core::admission::MemoryWarning::below_minimum(
            Some("minimax_h3_image".to_owned()),
            Some("q4".to_owned()),
            Some("mlx".to_owned()),
            BudgetDomain::UnifiedMemory,
            submit_warning.minimum_bytes,
            EvidenceBasis::Measured,
            512 * 1024 * 1024,
            MemoryWarningPhase::Claim,
        );
        let outcome = store
            .update_job_progress_for_attempt_with_memory_warning(
                job_id,
                ProgressUpdate {
                    status: JobStatus::Running,
                    stage: sceneworks_core::contracts::ProgressStage::Preparing,
                    progress: 0.05,
                    message: "Worker pre-guard warning".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: Some("mlx".to_owned()),
                    worker_id: Some("worker-atomic".to_owned()),
                },
                Some(&attempt),
                None,
                None,
                Some(&worker_claim_warning),
            )
            .expect("worker updates warning to Claim phase");
        assert!(outcome.applied);

        // 3. Idempotent retry with the same deterministic `job_id` carrying the original Submit
        //    warning MUST return the existing row WITHOUT clobbering the worker's Claim warning!
        let retried = store
            .create_job_with_portable_binding_once(
                CreateJob {
                    job_type: JobType::Placeholder,
                    project_id: Some("proj-1".to_owned()),
                    project_name: Some("Project".to_owned()),
                    payload,
                    requested_gpu: "auto".to_owned(),
                    source_job_id: None,
                    duplicate_of_job_id: None,
                    attempts: 1,
                    initial_status: None,
                    memory_warning: Some(submit_warning),
                },
                None,
                None,
                None,
                Some(job_id),
                false,
            )
            .expect("idempotent retry succeeds");
        assert_eq!(
            retried.memory_warning.as_ref(),
            Some(&worker_claim_warning),
            "idempotent retry must NOT clobber worker's Claim warning"
        );
        let persisted = store.get_job(job_id).expect("reload job");
        assert_eq!(
            persisted.memory_warning.as_ref(),
            Some(&worker_claim_warning)
        );
    }

    #[test]
    fn ac3_lora_recorded_size_bytes_propagates_and_adds_to_submit_minimum() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lora_file = dir.path().join("adapter.safetensors");
        // Minimal valid safetensors file with a non-trivial size.
        let header = b"{}";
        let mut bytes = Vec::with_capacity(8 + header.len() + 4096);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.resize(8 + header.len() + 4096, 0u8);
        std::fs::write(&lora_file, &bytes).expect("write adapter");
        let expected_size = bytes.len() as u64;

        let normalized = crate::loras::normalize_lora_entry(
            json!({
                "id": "qwen_style",
                "name": "Qwen Style",
                "family": "qwen-image",
                "source": { "path": lora_file.display().to_string() },
            }),
            "global",
            dir.path(),
            dir.path(),
            dir.path(),
        )
        .expect("normalize installed lora");
        assert_eq!(normalized["sizeBytes"].as_u64(), Some(expected_size));

        // Uninstalled LoRA with no manifest sizeBytes stays unrecorded (unpriced).
        let missing = crate::loras::normalize_lora_entry(
            json!({
                "id": "qwen_missing",
                "name": "Qwen Missing",
                "family": "qwen-image",
                "source": { "provider": "huggingface", "repo": "example/missing" },
            }),
            "global",
            dir.path(),
            dir.path(),
            dir.path(),
        )
        .expect("normalize missing lora");
        assert!(missing.get("sizeBytes").is_none());

        // Submit-time minimum check adds the LoRA record's recorded sizeBytes.
        let lora_size: u64 = 1_073_741_824; // 1 GiB
        let base_payload: JsonObject = serde_json::from_value(json!({
            "model": "krea_2_turbo",
            "width": 1024,
            "height": 1024,
            "variant": "q4",
        }))
        .unwrap();
        let mut lora_payload = base_payload.clone();
        lora_payload.insert(
            "loras".to_owned(),
            json!([{ "id": "krea_style", "weight": 1.0, "sizeBytes": lora_size }]),
        );
        let cap = sceneworks_core::admission::HostCapacity::new(
            sceneworks_core::admission::BudgetDomain::DeviceVram,
            4 * 1_073_741_824,
            2 * 1_073_741_824,
        );
        let base_warn = evaluate_submit_memory_warning_with_capacity(
            &JobType::ImageGenerate,
            &base_payload,
            "candle",
            Some(cap),
        )
        .expect("base warns on 4 GiB card");
        let lora_warn = evaluate_submit_memory_warning_with_capacity(
            &JobType::ImageGenerate,
            &lora_payload,
            "candle",
            Some(cap),
        )
        .expect("lora warns on 4 GiB card");
        assert_eq!(lora_warn.minimum_bytes, base_warn.minimum_bytes + lora_size);
    }

    #[test]
    fn mma6_ac1_and_ac2_training_submit_warnings_for_lora_full_controlnet_and_iris() {
        let store = sceneworks_core::memory_anchor::load_memory_anchors(
            &json!({
                "schemaVersion": 1,
                "anchors": [],
                "trainingAnchors": [
                    {
                        "id": "train:z_image_turbo:mlx:adapter:opt",
                        "modelId": "z_image_turbo",
                        "kernel": "z_image_lora",
                        "backend": "mlx",
                        "mode": "adapter",
                        "anchorRole": "optimized",
                        "gradientCheckpointing": true,
                        "anchorWidth": 512,
                        "anchorHeight": 512,
                        "anchorBatchSize": 1,
                        "anchorRank": 16,
                        "peakBytes": 18 * GIB,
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
        .expect("fixture training store parses");

        let mk_payload = |kernel: &str, base: &str, resolution: u32, adv: Value| -> JsonObject {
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

        // AC1: Co-located host with 16 GiB usable unified memory warns on BOTH non-Iris LoRA
        // (18 GiB min) and non-Iris full fine-tune (28 GiB min) before binding capture, and
        // persists the submit warning atomically on the job without reading any model file.
        let dir = tempfile::tempdir().expect("tempdir");
        let jobs_store = JobsStore::new(dir.path().join("jobs.db"));
        jobs_store.initialize().expect("initialize store");
        let mlx_16_cap = HostCapacity::new(BudgetDomain::UnifiedMemory, 18 * GIB, 2 * GIB);

        let lora_payload = mk_payload(
            "z_image_lora",
            "z_image_turbo",
            512,
            json!({ "networkType": "lora" }),
        );
        let lora_warn = evaluate_submit_memory_warning_with_store_and_capacity(
            &JobType::LoraTrain,
            &lora_payload,
            "mlx",
            1,
            Some(&store),
            Some(mlx_16_cap),
        )
        .expect("non-Iris LoRA below co-located host capacity must emit submit warning");
        assert_eq!(lora_warn.phase, MemoryWarningPhase::Submit);
        assert_eq!(lora_warn.minimum_bytes, 18 * GIB);
        assert_eq!(lora_warn.budget_bytes, 16 * GIB);
        assert_eq!(lora_warn.basis, EvidenceBasis::Measured);

        let created_lora = jobs_store
            .create_job(CreateJob {
                job_type: JobType::LoraTrain,
                project_id: None,
                project_name: None,
                payload: lora_payload.clone(),
                requested_gpu: "mlx".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: Some(lora_warn.clone()),
            })
            .expect("create LoRA job with submit warning");
        assert_eq!(created_lora.memory_warning, Some(lora_warn));

        let full_payload = mk_payload("sdxl_lora", "sdxl", 1024, json!({ "networkType": "full" }));
        let full_warn = evaluate_submit_memory_warning_with_store_and_capacity(
            &JobType::LoraTrain,
            &full_payload,
            "mlx",
            1,
            Some(&store),
            Some(mlx_16_cap),
        )
        .expect("non-Iris full fine-tune below co-located host capacity must emit submit warning");
        assert_eq!(full_warn.phase, MemoryWarningPhase::Submit);
        assert_eq!(full_warn.minimum_bytes, 28 * GIB);
        assert_eq!(full_warn.basis, EvidenceBasis::Measured);

        // Fitting co-located host carries no submit warning.
        let mlx_64_cap = HostCapacity::new(BudgetDomain::UnifiedMemory, 64 * GIB, 2 * GIB);
        assert!(evaluate_submit_memory_warning_with_store_and_capacity(
            &JobType::LoraTrain,
            &lora_payload,
            "mlx",
            1,
            Some(&store),
            Some(mlx_64_cap),
        )
        .is_none());
        assert!(evaluate_submit_memory_warning_with_store_and_capacity(
            &JobType::LoraTrain,
            &full_payload,
            "mlx",
            1,
            Some(&store),
            Some(mlx_64_cap),
        )
        .is_none());

        // ControlNet training below Candle capacity warns at submit.
        let control_payload = mk_payload("krea_control", "krea_2_raw", 1024, json!({}));
        let control_warn = evaluate_submit_memory_warning_with_store_and_capacity(
            &JobType::ControlTraining,
            &control_payload,
            "candle",
            1,
            Some(&store),
            Some(candle_submit_host_capacity(24 * GIB)),
        )
        .expect("ControlNet training below Candle capacity must warn at submit");
        assert_eq!(control_warn.phase, MemoryWarningPhase::Submit);
        assert_eq!(control_warn.minimum_bytes, 30 * GIB);

        // AC2: Iris training submit warning respects anchor minimum, ranks_per_device, and REPA.
        // 2 ranks + REPA on 2 visible devices => 1 rank/device => 86 + 4 = 90 GiB anchor minimum.
        // On an 88 GiB card (86 GiB usable), warns; on a 96 GiB card (94 GiB usable), fits.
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
        let iris_warn = evaluate_submit_memory_warning_with_store_and_capacity(
            &JobType::LoraTrain,
            &iris_repa_2ranks,
            "candle",
            2,
            Some(&store),
            Some(candle_submit_host_capacity(88 * GIB)),
        )
        .expect("Iris anchor + REPA exceeding 86 GiB usable capacity must warn at submit");
        assert_eq!(iris_warn.minimum_bytes, 90 * GIB);
        assert_eq!(iris_warn.basis, EvidenceBasis::AnchorDerived);
        assert!(evaluate_submit_memory_warning_with_store_and_capacity(
            &JobType::LoraTrain,
            &iris_repa_2ranks,
            "candle",
            2,
            Some(&store),
            Some(candle_submit_host_capacity(96 * GIB)),
        )
        .is_none());
    }

    #[test]
    fn mma4_video_submit_warns_below_capacity_before_binding_capture_and_fits_above() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = JobsStore::new(dir.path().join("jobs.db"));
        store.initialize().expect("initialize store");

        // 1. LTX-2.5 MLX bf16 (measured optimized anchor ~11.73 GB at 1280x704x145).
        let ltx_payload: JsonObject = serde_json::from_value(json!({
            "model": "ltx_2_5",
            "mode": "text_to_video",
            "width": 1280,
            "height": 704,
            "frames": 145,
            "variant": "bf16",
            "advanced": { "transformerVariant": "distilled", "vaeDecoder": "conv" }
        }))
        .unwrap();
        let small_mac = Some(HostCapacity::new(BudgetDomain::UnifiedMemory, 8 * GIB, 0));
        let mut binding_saw_warning = false;
        let (job, order) = submit_with_order_hooks(
            &store,
            JobType::VideoGenerate,
            ltx_payload.clone(),
            "mlx",
            small_mac,
            |warn| {
                binding_saw_warning = warn.is_some();
                Ok(())
            },
        )
        .expect("below-capacity video submit must be accepted with warning (E4 / D8)");
        assert_eq!(
            order,
            vec!["minimum_check", "binding_capture", "job_created"]
        );
        assert!(binding_saw_warning);
        let warning = job
            .memory_warning
            .as_ref()
            .expect("video submit below capacity must carry submit warning");
        assert_eq!(warning.phase, MemoryWarningPhase::Submit);
        assert_eq!(warning.basis, EvidenceBasis::Measured);

        let large_mac = Some(HostCapacity::new(
            BudgetDomain::UnifiedMemory,
            64 * GIB,
            8 * GIB,
        ));
        let (fitting_job, _) = submit_with_order_hooks(
            &store,
            JobType::VideoGenerate,
            ltx_payload,
            "mlx",
            large_mac,
            |warn| {
                assert!(warn.is_none());
                Ok(())
            },
        )
        .expect("fitting video submit succeeds");
        assert!(fitting_job.memory_warning.is_none());

        // 2. A Candle video request on a small card warns at submit (never refuses at API, E4 / D8)
        //    and fits on a large one. (SVD drove this leg until SW-7541 retired it.)
        let ltx_q8_payload: JsonObject = serde_json::from_value(json!({
            "model": "ltx_2_3",
            "mode": "image_to_video",
            "sourceAssetId": "img-1",
            "width": 768,
            "height": 512,
            "frames": 97,
            "variant": "q8"
        }))
        .unwrap();
        let gpu_4gb = Some(HostCapacity::new(
            BudgetDomain::DeviceVram,
            4 * GIB,
            2 * GIB,
        ));
        let ltx_q8_warn = evaluate_submit_memory_warning_with_capacity(
            &JobType::VideoGenerate,
            &ltx_q8_payload,
            "candle",
            gpu_4gb,
        )
        .expect("4 GiB GPU must emit submit warning for LTX-2.3 q8");
        assert_eq!(ltx_q8_warn.phase, MemoryWarningPhase::Submit);
        assert!(ltx_q8_warn.minimum_bytes > 2 * GIB, "{ltx_q8_warn:?}");

        let gpu_96gb = Some(HostCapacity::new(
            BudgetDomain::DeviceVram,
            96 * GIB,
            2 * GIB,
        ));
        assert!(
            evaluate_submit_memory_warning_with_capacity(
                &JobType::VideoGenerate,
                &ltx_q8_payload,
                "candle",
                gpu_96gb,
            )
            .is_none(),
            "a 96 GiB GPU covers LTX-2.3 q8 and must not warn"
        );
    }

    #[test]
    fn mma3_ac2_submit_imported_sdxl_checkpoint_uses_import_record_bytes_without_file_reads() {
        let store =
            sceneworks_core::memory_anchor::packaged_memory_anchors().expect("packaged anchors");
        let base_request = sceneworks_core::admission::ImageCellMinimumRequest {
            model_id: "sdxl",
            imported_family: None,
            imported_weight_bytes: None,
            imported_transformer_only: false,
            backend: "candle",
            tier: "bf16",
            width: 1024,
            height: 1024,
            batch: 1,
            reference_count: 0,
            overlay_bytes: 0,
            mode: "image_generation",
            exact_replay_pinned: false,
            unpriced_overlay: false,
        };
        let base_sdxl =
            sceneworks_core::admission::compute_image_cell_minimum(&base_request, store)
                .resolved()
                .expect("sdxl candle bf16 minimum")
                .clone();
        let sdxl_anchors =
            store.anchors_for_model_quant(&sceneworks_core::memory_anchor::ModelQuantKey::image(
                "sdxl",
                sceneworks_core::memory_anchor::AnchorBackend::Candle,
                "bf16",
            ));
        let sdxl_anchor = [
            sdxl_anchors.optimized,
            sdxl_anchors.interim_source,
            sdxl_anchors.resident,
        ]
        .into_iter()
        .flatten()
        .find(|anchor| Some(anchor.id.as_str()) == base_sdxl.source_anchor_id.as_deref())
        .expect("selected SDXL anchor");
        let extra_bytes = GIB;
        let import_bytes = sdxl_anchor
            .component_bytes
            .expect("sdxl anchor component bytes")
            .total()
            + extra_bytes;
        // The core prices imported weights in the phases in which they are resident.
        // For staged/windowed SDXL, the whole checkpoint delta need not be live at once.
        let expected = sceneworks_core::admission::compute_image_cell_minimum(
            &sceneworks_core::admission::ImageCellMinimumRequest {
                model_id: "imported_sdxl_juggernaut",
                imported_family: Some("sdxl"),
                imported_weight_bytes: Some(import_bytes),
                ..base_request
            },
            store,
        )
        .resolved()
        .expect("imported sdxl candle bf16 minimum")
        .clone();
        let expected_min = expected.minimum_bytes;
        assert!(expected_min > base_sdxl.minimum_bytes);
        assert!(expected_min <= base_sdxl.minimum_bytes + extra_bytes);

        let payload = json!({
            "model": "imported_sdxl_juggernaut",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "modelPath": "/nonexistent/imported_sdxl_juggernaut.safetensors",
            "modelManifestEntry": {
                "id": "imported_sdxl_juggernaut",
                "modelFamily": "sdxl",
                "importPlan": {
                    "summary": {
                        "family": "sdxl",
                        "sizeBytes": import_bytes
                    }
                }
            }
        })
        .as_object()
        .cloned()
        .unwrap();

        let below_warning = evaluate_submit_memory_warning_with_capacity(
            &JobType::ImageGenerate,
            &payload,
            "candle",
            Some(HostCapacity::new(
                BudgetDomain::DeviceVram,
                expected_min - 1,
                0,
            )),
        )
        .expect("below adjusted minimum must warn at submit");
        assert_eq!(below_warning.phase, MemoryWarningPhase::Submit);
        assert_eq!(below_warning.minimum_bytes, expected_min);
        assert_eq!(below_warning.basis, EvidenceBasis::AnchorDerived);

        let above = evaluate_submit_memory_warning_with_capacity(
            &JobType::ImageGenerate,
            &payload,
            "candle",
            Some(HostCapacity::new(
                BudgetDomain::DeviceVram,
                expected_min + 1,
                0,
            )),
        );
        assert!(
            above.is_none(),
            "one byte above adjusted imported SDXL minimum must not warn at submit"
        );
    }

    /// Codex PR #3665 P2 finding (`#4890744981`): on a multi-GPU Candle host with differently
    /// sized cards (8 GiB GPU 0 and 24 GiB GPU 1), a request explicitly pinned to the smaller
    /// card must evaluate submit-time capacity against that card alone rather than taking the
    /// maximum across cards that cannot claim the job.
    #[tokio::test]
    async fn submit_warning_honors_pinned_requested_gpu_on_multi_gpu_candle_host() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut settings = crate::tests::support::test_settings(&dir);
        settings.candle_required = true;
        let (_app, state) = crate::create_app_with_state(settings).expect("create app with state");

        let register = |worker_id: &str, gpu_id: &str, total_mb: u64| {
            sceneworks_core::jobs_store::RegisterWorker {
                worker_id: worker_id.to_owned(),
                gpu_id: gpu_id.to_owned(),
                gpu_name: Some(format!("CUDA GPU {gpu_id}")),
                capabilities: vec![
                    sceneworks_core::contracts::WorkerCapability::Gpu,
                    sceneworks_core::contracts::WorkerCapability::ImageGenerate,
                ],
                loaded_models: Vec::new(),
                utilization: Some(sceneworks_core::contracts::WorkerUtilizationSnapshot {
                    memory_total_mb: Some(total_mb),
                    memory_used_mb: Some(0),
                    memory_free_mb: Some(total_mb),
                    gpu_load_percent: Some(0.0),
                }),
            }
        };
        let store = state.jobs_store.clone();
        store
            .register_worker(register("worker-small", "0", 8 * 1024))
            .expect("register 8 GiB GPU 0");
        store
            .register_worker(register("worker-large", "1", 24 * 1024))
            .expect("register 24 GiB GPU 1");

        // `krea_2_turbo` Candle `bf16` 1024x1024 minimum (~8.0 GiB) exceeds GPU 0's 6 GiB usable
        // capacity (8 GiB - 2 GiB reserve) but fits GPU 1's 22 GiB usable capacity (24 - 2 GiB).
        let payload = json!({
            "model": "krea_2_turbo",
            "width": 1024,
            "height": 1024,
            "variant": "bf16",
            "count": 1
        })
        .as_object()
        .cloned()
        .unwrap();

        let auto_warning =
            evaluate_submit_memory_warning(&state, &JobType::ImageGenerate, &payload, "auto")
                .await
                .expect("evaluate auto submit warning");
        assert!(
            auto_warning.is_none(),
            "auto routing can claim 24 GiB GPU 1, so no submit warning should be emitted: {auto_warning:?}"
        );

        let pinned_small_warning =
            evaluate_submit_memory_warning(&state, &JobType::ImageGenerate, &payload, "0")
                .await
                .expect("evaluate GPU 0 pinned submit warning")
                .expect("pinning to 8 GiB GPU 0 must emit a submit memory warning");
        assert_eq!(pinned_small_warning.phase, MemoryWarningPhase::Submit);
        assert_eq!(pinned_small_warning.domain, BudgetDomain::DeviceVram.into());
        assert_eq!(
            pinned_small_warning.budget_bytes,
            6 * GIB,
            "usable capacity must reflect GPU 0 (8 GiB - 2 GiB reserve), not GPU 1"
        );
        assert!(
            pinned_small_warning.minimum_bytes > pinned_small_warning.budget_bytes,
            "warning minimum ({}) must exceed GPU 0 usable capacity ({})",
            pinned_small_warning.minimum_bytes,
            pinned_small_warning.budget_bytes
        );

        let pinned_large_warning =
            evaluate_submit_memory_warning(&state, &JobType::ImageGenerate, &payload, "1")
                .await
                .expect("evaluate GPU 1 pinned submit warning");
        assert!(
            pinned_large_warning.is_none(),
            "pinning to 24 GiB GPU 1 covers the minimum and must not warn: {pinned_large_warning:?}"
        );
    }

    #[test]
    fn kandinsky_imagesr_upscale_controls_validate_and_reject_foreign_keys() {
        let obj = |v: Value| v.as_object().cloned().unwrap();

        // Valid standalone Kandinsky requests (2x/4x, creativity, raw baked oneStepT, overlap, tileBatchSize).
        for valid in [
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "creativity": 4 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 4, "creativity": 0 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 4, "creativity": 8, "overlap": 0.25, "tileBatchSize": 2 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "oneStepT": 0.15 }),
        ] {
            validate_image_upscale_engine_controls(&obj(valid.clone()))
                .unwrap_or_else(|e| panic!("expected valid {valid}, got {e:?}"));
        }

        // Invalid Kandinsky controls + foreign keys.
        for invalid in [
            json!({ "engine": "kandinsky-imagesr", "factor": 3 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "creativity": 9 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "creativity": 4, "oneStepT": 0.15 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "oneStepT": 0.1234 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "overlap": 1.0 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "tileBatchSize": 0 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "softness": 0.2 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "scale": 2.0 }),
            json!({ "engine": "kandinsky-imagesr", "factor": 2, "colorFix": true }),
            // Foreign Kandinsky keys refused on Real-ESRGAN, SeedVR2, Iris.
            json!({ "engine": "real-esrgan", "factor": 2, "creativity": 4 }),
            json!({ "engine": "seedvr2", "factor": 2, "oneStepT": 0.15 }),
            json!({ "engine": "seedvr2", "factor": 2, "overlap": 0.25 }),
            json!({ "engine": "iris", "scale": 2.0, "creativity": 4 }),
            json!({ "engine": "iris", "scale": 2.0, "tileBatchSize": 2 }),
        ] {
            assert!(
                validate_image_upscale_engine_controls(&obj(invalid.clone())).is_err(),
                "expected refusal for {invalid}"
            );
        }

        // Inline ImageUpscaleRequest contract agrees with standalone validation.
        let inline_valid: sceneworks_core::contracts::ImageUpscaleRequest = serde_json::from_value(
            json!({ "enabled": true, "engine": "kandinsky-imagesr", "factor": 4, "creativity": 6 }),
        )
        .unwrap();
        assert!(inline_valid.validate().is_ok());
        assert_eq!(inline_valid.kandinsky_params().unwrap().creativity, Some(6));

        let inline_bad: sceneworks_core::contracts::ImageUpscaleRequest = serde_json::from_value(
            json!({ "enabled": true, "engine": "kandinsky-imagesr", "factor": 2, "softness": 0.5 }),
        )
        .unwrap();
        assert!(inline_bad.validate().is_err());

        let inline_foreign: sceneworks_core::contracts::ImageUpscaleRequest =
            serde_json::from_value(
                json!({ "enabled": true, "engine": "seedvr2", "factor": 2, "creativity": 4 }),
            )
            .unwrap();
        assert!(inline_foreign.validate().is_err());
    }
}
