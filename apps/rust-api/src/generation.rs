use super::*;
use crate::dto::VectorSampling;

#[derive(Default)]
pub(crate) struct GenerationJobAdmission {
    pub(crate) initial_status: Option<JobStatus>,
    pub(crate) download_binding: Option<Value>,
    pub(crate) job_id: Option<String>,
    pub(crate) from_image_editor: bool,
    /// Runs once the job holds its verified model binding in `initial_status`: right after
    /// creation, or after a background model-file verification promotes it (SW-7527).
    pub(crate) on_bound: Option<crate::model_verification::OnBound>,
}

pub(crate) async fn create_generation_job_with_binding(
    state: AppState,
    job_type: JobType,
    project_id: Option<String>,
    project_name: Option<String>,
    mut payload: JsonObject,
    requested_gpu: String,
    admission: GenerationJobAdmission,
) -> Result<JobSnapshot, ApiError> {
    let GenerationJobAdmission {
        initial_status,
        mut download_binding,
        job_id,
        from_image_editor,
        on_bound,
    } = admission;
    if sceneworks_core::request_validation::kind_for_job(&job_type) == Some("video") {
        bind_h3_continuity_source(&state, project_id.as_deref(), &mut payload, None).await?;
    }
    model_sources::ensure_runtime_model_sources(&state, &job_type, &mut payload).await?;
    // sc-26687 / sc-26690: freeze the server-trusted provenance of the checkpoint this job
    // admitted, in the SAME transaction that enqueues it, so a later re-import or rescan cannot
    // change the identity the generated asset will report.
    //
    // Typed handlers mint the primary with their own canonical resolver. The source seam fills
    // runtime companions and canonicalizes the utility roles; mere presence of a primary in an
    // arbitrary incoming payload is not authority. Unbound/builtin entries honestly get None.
    let model_provenance = match payload.get("modelManifestEntry").and_then(Value::as_object) {
        Some(entry) => {
            // Imported component terms are independent of the author's terms. Covered here are
            // typed generation jobs with a server-resolved primary; queue_model_import_job owns
            // the component-download gate. Raw POST /jobs admission is gated separately in
            // jobs.rs::create_job on its actual canonical selection, before atomic enqueue.
            crate::models::ensure_inherited_component_licenses_acknowledged(
                &state,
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
            .map_err(|error| ApiError::internal(format!("resolve model provenance: {error}")))?
        }
        None => None,
    };
    let empty = JsonObject::new();
    let entry = payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    if let Some(kind) = sceneworks_core::request_validation::kind_for_job(&job_type) {
        let facts = sceneworks_core::request_validation::facts_for_job(&job_type, &payload);
        sceneworks_core::request_validation::validate(kind, &payload, &facts)
            .map_err(ApiError::from)?;
    }
    admit_lossy_attention_enqueue(&state, &job_type, &payload)?;
    validate_expected_imported_model_reference(&payload, entry, model_provenance.as_ref())?;
    // Freeze the admitted selection for retry/duplicate too, including requests that were not
    // themselves replays. A later same-id catalog rebind must not change their weights.
    if let Some(reference) = imported_reference_from_provenance(entry, model_provenance.as_ref()) {
        payload.insert("expectedImportedModelRef".to_owned(), reference);
    }
    if let Some(binding) = download_binding.as_mut().and_then(Value::as_object_mut) {
        binding.insert("payload".to_owned(), json!(payload));
    }
    // SW-7417 (MMA-1 / E4): compute the catalog-only minimum against host capacity BEFORE
    // `capture_portable_model_binding` touches any installed model file. Never refuses; attaches
    // any below-capacity warning to the created job record and submit response.
    let memory_warning =
        crate::jobs::evaluate_submit_memory_warning(&state, &job_type, &payload, &requested_gpu)
            .await?;
    // A replayed vector raster child re-verifies the route its parent froze; every other job
    // captures its binding. Either finishes in the background when it outlasts the inline wait
    // (SW-7527).
    let admitted = if let Some(capture) =
        replayed_vector_raster_child_capture(&state, &job_type, &payload, &requested_gpu).await?
    {
        crate::model_verification::admit(&state, capture).await?
    } else {
        crate::model_verification::admit_portable_binding(
            &state,
            &job_type,
            &payload,
            &requested_gpu,
        )
        .await?
    };
    let bound_status = initial_status.clone().unwrap_or(JobStatus::Queued);
    let initial_status = admitted.initial_status(initial_status);
    let portable_binding = admitted.binding().cloned();
    let verifying = matches!(
        admitted,
        crate::model_verification::AdmittedBinding::Pending(_)
    );
    let next = bound_status.clone();
    let job = store_call(state.clone(), move |store, _timeout| {
        let request = CreateJob {
            job_type,
            project_id,
            project_name,
            payload,
            requested_gpu,
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status,
            memory_warning,
        };
        if verifying {
            store.create_job_verifying_once(
                request,
                model_provenance.as_ref(),
                download_binding.as_ref(),
                next,
                job_id.as_deref(),
                from_image_editor,
            )
        } else {
            store.create_job_with_portable_binding_once(
                request,
                model_provenance.as_ref(),
                download_binding.as_ref(),
                portable_binding.as_ref(),
                job_id.as_deref(),
                from_image_editor,
            )
        }
    })
    .await?;
    // A repeated request with the same job id gets the existing job back, which may be past the
    // state this request admitted (SW-7527): only a job in the state created here is continued.
    match admitted {
        crate::model_verification::AdmittedBinding::Pending(pending)
            if job.status == JobStatus::PendingVerification =>
        {
            pending.finish(
                state.clone(),
                crate::model_verification::Completion::Promote {
                    job_id: job.id.clone(),
                    next: bound_status,
                    then: on_bound,
                },
            )
        }
        crate::model_verification::AdmittedBinding::Ready(_) if job.status == bound_status => {
            if let Some(on_bound) = on_bound {
                on_bound(state.clone(), job.clone());
            }
        }
        _ => {}
    }
    publish(&state, "job.updated", &public_job_snapshot(job.clone()));
    request_queue_publish(&state);
    Ok(job)
}

/// The single backend this API instance can actually enqueue for — the one authority every
/// enqueue-time capability gate must key off.
///
/// macOS runs the MLX worker, *unless* the operator forced the Candle one
/// (`SCENEWORKS_CANDLE_REQUIRED` → [`Settings::candle_required`]); every other platform is
/// Candle-only. A bare `cfg!(target_os = "macos")` is wrong in precisely the mode the setting
/// exists for: the gate would validate the request against MLX's capability lists while the job
/// executes on Candle, so an MLX-only choice is admitted and then fails on the worker, and a
/// Candle-valid choice is 400'd (sc-18420). One derivation, one place.
///
/// ## Scope: enqueue gates only — NOT the catalog advertisement lanes
///
/// `models.rs`'s `apply_imported_lora_advertisement`, `apply_imported_provider_surface` and the
/// `mlx_catalog_status` probe keep their own bare `cfg!(target_os = "macos")` deliberately. They
/// answer a DIFFERENT question: *which engines does this BUILD link* (macOS links MLX and no candle
/// engine; Windows/Linux/Docker link candle and no MLX), and the MLX tier probe additionally reads
/// convert-output directories that only exist on macOS. This function answers *which single backend
/// does this INSTANCE route a job to*, which `candle_required` can move at runtime.
///
/// Three reasons not to unify them:
/// 1. Those sites need a LANE PAIR, consulted ASYMMETRICALLY — a withdrawal crosses lanes, a
///    positive advertisement never does. Collapsing that into this one-hot routing answer would
///    break the invariant `apply_imported_lora_advertisement` documents.
/// 2. A macOS build links no candle engine, so deriving the advertisement from `candle_required`
///    would publish verdicts for an engine this binary cannot run.
/// 3. Routing the `mlx_catalog_status` probe through here would HIDE `mlxTiers` and its per-tier
///    state from the Studio on macOS under `candle_required`, for tier directories that are
///    genuinely on disk — a regression, not a unification.
///
/// The residual skew is real but unshipped: on macOS the desktop wrapper sets
/// `SCENEWORKS_CANDLE_REQUIRED` only under `cfg(not(target_os = "macos"))` and
/// [`Settings::candle_required`] is documented "Absent on macOS", so reaching it takes a manual
/// operator override. Under that override the catalog still advertises MLX-derived imported verdicts
/// while these gates refuse against candle. Closing it properly means making the advertisement lane
/// pair a runtime DEPLOYMENT fact (including remote candle workers registered with this API), not
/// re-pointing it at this function.
pub(crate) fn enqueue_backend(state: &AppState) -> &'static str {
    if !cfg!(target_os = "macos") || state.settings.candle_required {
        "candle"
    } else {
        "mlx"
    }
}

/// SW-6132: the lossy attention kernels (`advanced.lossyAttention`: INT8 QK / Sol-Attn) exist only
/// in the candle (CUDA) runtime. On an MLX host no worker can ever claim such a job, so it is a
/// typed 400 at enqueue rather than a job queued forever or rendered on the exact path.
/// `active_backend` comes from [`enqueue_backend`].
pub(crate) fn refuse_lossy_attention_off_candle(
    active_backend: &str,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    if active_backend != "candle"
        && sceneworks_core::options::lossy_attention::payload_requests_lossy_attention(payload)
    {
        let model = payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("this model");
        return Err(ApiError::from(
            sceneworks_core::options::lossy_attention::mlx_refusal(model),
        ));
    }
    Ok(())
}

/// The backend the lossy-attention guard judges against: [`enqueue_backend`]'s answer, read through
/// the `Settings::host_os` seam (sc-19570; production fills it with `std::env::consts::OS`) so the
/// MLX branch is exercised by tests on every host.
pub(crate) fn lossy_attention_enqueue_backend(state: &AppState) -> &'static str {
    if state.settings.host_os != "macos" || state.settings.candle_required {
        "candle"
    } else {
        "mlx"
    }
}

/// SW-6132: THE enqueue guard for `advanced.lossyAttention`, called by every path that writes a job
/// (generation creates through [`create_generation_job_with_binding`], the generic
/// `POST /api/v1/jobs`, retry and duplicate, the replayed vector raster child): no worker on an MLX
/// host can claim the option, and a standalone engine-named job (upscale / restoration) is judged by
/// its engine (`sceneworks_core::lossy_attention`). Model-catalog admission stays in the shared
/// request validation.
pub(crate) fn admit_lossy_attention_enqueue(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    refuse_lossy_attention_off_candle(lossy_attention_enqueue_backend(state), payload)?;
    if sceneworks_core::lossy_attention::is_standalone_job(job_type) {
        sceneworks_core::lossy_attention::standalone_lossy_attention(job_type, payload)
            .map_err(ApiError::from)?;
    }
    Ok(())
}

/// Validate `advanced.decoder` against the descriptor-derived options on the exact post-preset model
/// row. This is an enqueue-time fail-closed gate: z48/video/unknown models have no compatible option,
/// and a soft donor that is not installed cannot produce a job that will fail later on the worker.
///
/// `active_backend` must come from [`enqueue_backend`] — never a hand-rolled `cfg!` — so the list
/// consulted here is the list the worker that runs this job will actually offer.
pub(crate) fn validate_selected_decoder_for_manifest(
    active_backend: &str,
    job_payload: &JsonObject,
    model_manifest_entry: &Value,
) -> Result<(), ApiError> {
    let route_options =
        sceneworks_core::resolved_options::RouteOptionFacts::from_payload_syntax(job_payload);
    let decoder_id = match &route_options.decoder {
        sceneworks_core::resolved_options::RouteField::Absent
        | sceneworks_core::resolved_options::RouteField::Null => return Ok(()),
        sceneworks_core::resolved_options::RouteField::Valid(value)
            if value.trim().is_empty() || value == "native" =>
        {
            return Ok(());
        }
        sceneworks_core::resolved_options::RouteField::Valid(value) => value.as_str(),
        sceneworks_core::resolved_options::RouteField::Invalid => {
            return Err(ApiError::bad_request(
                "advanced.decoder must be a decoder id string (or 'native')",
            ))
        }
    };
    if matches!(
        route_options.use_pid,
        sceneworks_core::resolved_options::RouteField::Valid(true)
    ) {
        return Err(ApiError::bad_request(
            "advanced.decoder cannot be combined with advanced.usePid; select exactly one decoder",
        ));
    }

    // The catalog carries capability facts for every deployable backend, but this API instance can
    // enqueue only for the backend it actually routes to. Looking across every list would let a Linux
    // candle deployment accept an MLX-only choice and defer the rejection to the worker.
    let matching: Vec<&Value> = model_manifest_entry
        .get(sceneworks_core::decoder_support::DECODERS_FIELD)
        .and_then(|decoders| decoders.get(sceneworks_core::decoder_support::BY_BACKEND_FIELD))
        .and_then(Value::as_object)
        .and_then(|by_backend| by_backend.get(active_backend))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|option| option.get("id").and_then(Value::as_str) == Some(decoder_id))
        .collect();
    if matching.is_empty() {
        let model_id = model_manifest_entry
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("selected model");
        return Err(ApiError::bad_request(format!(
            "decoder '{decoder_id}' is not compatible with {model_id}; z48 and unsupported providers fail closed"
        )));
    }
    if !matching
        .iter()
        .any(|option| option.get("available").and_then(Value::as_bool) == Some(true))
    {
        return Err(ApiError::bad_request(format!(
            "decoder '{decoder_id}' is not installed; install or repair its standalone pinned component before submitting"
        )));
    }
    Ok(())
}

pub(crate) async fn create_image_job(
    State(state): State<AppState>,
    ApiJson(mut payload): ApiJson<ImageJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    validate_image_job(&payload)?;
    payload.tags = sceneworks_core::options::asset_tags::normalize_asset_tags(&payload.tags)
        .map_err(ApiError::bad_request)?;
    let job_type = if payload.mode == "edit_image" {
        JobType::ImageEdit
    } else {
        JobType::ImageGenerate
    };
    let requested_gpu = payload.requested_gpu.clone();
    let project_id = Some(payload.project_id.clone());
    let project_name = payload.project_name.clone();
    let mut job_payload = to_json_object(&payload)?;
    sceneworks_core::moss_image_advanced::normalize_carrier(&mut job_payload)
        .map_err(ApiError::bad_request)?;
    job_payload.remove("requestedGpu");
    job_payload.remove("fromImageEditor");
    if payload.recipe_preset_id.is_none() {
        job_payload.remove("recipePresetId");
    }
    // One request-scoped catalog snapshot threaded through preset expansion + LoRA
    // validation so the per-model/per-LoRA filesystem install-state probes run once per
    // job-create instead of 2–3× (sc-8819, F-017).
    let catalogs = JobCatalogSnapshot::default();
    apply_recipe_preset_to_image_payload(&state, &payload, &mut job_payload, &catalogs).await?;
    // Style-catalog fold (sc-13134): a headless/MCP client that sends a `styleId` + raw prompt gets
    // the SAME `Subject:`/`Style:` composition the web app does. Runs AFTER the preset fold so it
    // wraps the preset-composed prompt exactly as the web's composeStyledPrompt is the LAST wrap; a
    // no-op for a web request (which sends the already-composed prompt + presetPromptResolvedClientSide
    // and no top-level styleId), so a web-composed prompt is never double-folded.
    crate::styles::apply_style_to_image_payload(&state, &payload, &mut job_payload).await?;
    // Strip prompt directives before caption expansion and prompt-batch/negative-prompt gates.
    // Resolve them at the ordinary LoRA gate, preserving request-validation error precedence.
    let prompt_loras = crate::loras::prompt_directives::take_from_payload(&mut job_payload);
    // Prompt enhancement is route-specific, so validate the canonical post-preset model rather
    // than trusting the DTO's pre-expansion model. This is also where client attempts to forge the
    // worker-owned report block are refused.
    validate_prompt_enhancement_payload(&job_payload)?;
    // Ideogram 4 headless/API parity (sc-6519, fully async per sc-9120): a plain-text Ideogram 4 job
    // needs its prompt expanded into a rich JSON caption via the magic-prompt utility model — the same
    // separate prompt_refine job the web runs (sc-6501) — or it stochastically renders the safety-filter
    // placeholder. Rather than block the POST on that expansion, we detect the need here, create the
    // image job IMMEDIATELY in a non-claimable `pending_caption` status, and let a background task run
    // the expansion and rewrite the prompt before promoting the job to `queued`. A no-op (→ normal
    // `queued` create) for every other model, an already-structured caption, or an image-conditioned
    // edit. The worker's format-guard + reseed net remains the fallback if the expansion is unavailable.
    let caption_request = crate::ideogram::caption_request_for_ideogram(&job_payload);
    // Keyed off the POST-preset job_payload["model"], NOT the DTO's payload.model — see the
    // matching note in create_video_job (sc-12300). apply_recipe_preset_to_image_payload above
    // may have replaced the model with the preset's own when the caller omitted one, which
    // leaves payload.model stale and would resolve the DEFAULT model's entry.
    let model_id = job_payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(payload.model.as_str())
        .to_owned();
    // The shared canonicalizer reads the final payload and also owns retry/duplicate, so no
    // alternate image boundary can retain caller-supplied manifest metadata.
    let mut model_manifest_entry = if let Some((frozen_raster, _)) =
        vector_replay_raster_source(&state, &job_payload).await?
    {
        if frozen_raster.get("id").and_then(Value::as_str) != Some(model_id.as_str()) {
            return Err(ApiError::bad_request(
                "Recorded vector raster source differs from the replayed model",
            ));
        }
        job_payload.insert("modelManifestEntry".into(), frozen_raster.clone());
        frozen_raster
    } else {
        crate::jobs::canonicalize_image_model_payload(&state, &job_type, &mut job_payload)
            .await?
            .ok_or_else(|| {
                ApiError::internal("image model canonicalization returned no catalog entry")
            })?
    };
    // Overlay the authored text-encoder selection onto the canonical entry and re-stamp it, so the
    // worker sees the resolved encoder rather than the catalog default. The decoder gate then runs
    // against the same server-owned entry.
    resolve_selected_image_text_encoder(&state, &job_payload, &model_id, &mut model_manifest_entry)
        .await?;
    validate_selected_decoder_for_manifest(
        enqueue_backend(&state),
        &job_payload,
        &model_manifest_entry,
    )?;
    job_payload.insert(
        "modelManifestEntry".to_owned(),
        model_manifest_entry.clone(),
    );
    // The model's declared `defaults.resolution`, keyed off the canonical post-preset entry for the same
    // reason the video route's gates are (sc-12300). The image half of the dead-`defaults.*` sweep:
    // the web honors this key (`ImageStudio.jsx:215`) but Rust did not, so a caller that named no
    // size rendered a blanket 1024x1024 — HALF the declared 2048x2048 on the four sensenova_u1_8b
    // variants, the text/infographic family where resolution is the whole point, and 1024 instead of
    // chroma1_flash's declared 768. Silent: geometry coerces, so nothing ever errored (sc-12400).
    //
    // Written back per side only when the caller named none, so a caller's own size is untouched.
    let reference_derived_size = if sceneworks_core::image_request::flux3::is_model(&model_id) {
        !sceneworks_core::image_request::flux3::parse(&job_payload)
            .map_err(ApiError::bad_request)?
            .asset_ids
            .is_empty()
    } else if model_id == sceneworks_core::image_request::ideogram46::ID {
        let ids = sceneworks_core::image_request::ideogram46::reference_ids(&job_payload)
            .map_err(ApiError::bad_request)?;
        if !ids.is_empty() {
            validate_ideogram46_geometry(
                state.clone(),
                payload.project_id.clone(),
                &job_payload,
                ids,
            )
            .await?;
            if sceneworks_core::image_request::ideogram46::requested_size(&job_payload)
                .map_err(ApiError::bad_request)?
                .is_none()
            {
                job_payload.insert("width".into(), Value::from(0));
                job_payload.insert("height".into(), Value::from(0));
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if let Some(entry) = model_manifest_entry.as_object() {
        sceneworks_core::source_precision::canonicalize_for_entry(&mut job_payload, entry, None)?;
        sceneworks_core::image_request::validate_image_request_payload(&job_payload, entry)
            .map_err(ApiError::bad_request)?;
        crate::models::ensure_run_license_acknowledged(&state, entry).await?;
        let (default_width, default_height) =
            image_default_resolution(entry).unwrap_or((1024, 1024));
        // Preserve omitted sides through storage/retry. The worker derives their actual canvas
        // from the owned decoded references before admission; numeric defaults are not intent.
        if !reference_derived_size && !job_payload.contains_key("width") {
            job_payload.insert("width".to_owned(), Value::from(default_width));
        }
        if !reference_derived_size && !job_payload.contains_key("height") {
            job_payload.insert("height".to_owned(), Value::from(default_height));
        }
        // `defaults.count`, the resolution key's other half — 29 of the 45 image models declare
        // `count: 1` against this layer's blanket 4. Reading only the geometry made the bare call
        // WORSE, not better: sensenova_u1_8b declares `2048x2048` AND `count: 1`, so honoring the
        // size alone took `generate_image(model = "sensenova_u1_8b", prompt = …)` from 4x1024² to
        // 4x2048² — 4x the pixels — where the model asks for 1x2048², i.e. the original cost at the
        // correct geometry. One intent, two keys; reading half of it is what over-charged.
        if !job_payload.contains_key("count") {
            let count = image_default_count(entry).unwrap_or(4);
            job_payload.insert("count".to_owned(), Value::from(count));
        }
        // The model's declared `limits.hardMinSteps` / `limits.steps`, enforced at IMAGE enqueue
        // (sc-24108). Until now this key was video-only — `steps_limit_error`'s two call sites were
        // `create_video_job` and the worker's video lane — and the schema said so. Qwen-Image 2.1 is
        // the first image model with a real sampling floor: its engine refuses `steps < 2`, so
        // `advanced.steps: 1` used to travel all the way to the MLX provider and die there, which
        // reaches the user as a failed render rather than a 400 naming the floor.
        //
        // Same shape as the video call site: the count is read off `job_payload` (post-preset, so
        // the gate judges what is actually enqueued), rejected rather than clamped — raising the
        // step count for the caller silently doubles the compute they asked for — and ABSENT means
        // no floor, so every image model that declares nothing is byte-for-byte unchanged. Today
        // exactly one does.
        if let Some(steps) = job_payload
            .get("advanced")
            .and_then(Value::as_object)
            .and_then(requested_steps)
        {
            if let Some(message) = steps_limit_error(&model_id, steps, entry) {
                return Err(ApiError::bad_request(message));
            }
        }
        // Hires.fix (sc-26644): the shared core gate the worker re-applies before any model load
        // (`image_request::hires_fix_request_error`). The typed DTO used to silently drop the web's
        // top-level `hiresFix`, so the second pass never ran AND the worker's refusals never fired —
        // a POST for a model that should refuse it returned 201 and failed later (or rendered
        // without the pass). Judged against the FINAL payload (post-preset, with the resolved
        // dimensions above) and the server-owned manifest entry. Bind the same effective typed
        // options the worker consumes after shared validation; the authored payload stays intact
        // for persistence. Read after the width/height/count defaults because the 4096-target
        // check needs the resolved geometry.
        {
            admit_lossy_attention_enqueue(&state, &job_type, &job_payload)?;
            let resolved =
                sceneworks_core::request_validation::resolve_request("image", &job_payload, entry)
                    .map_err(ApiError::from)?;
            let request = sceneworks_core::image_request::ImageRequest::from_resolved(
                &job_payload,
                resolved.as_payload(),
            )
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
            let family = entry
                .get("family")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or_default();
            if let Some(message) =
                sceneworks_core::image_request::hires_fix_request_error(&request, family)
            {
                return Err(ApiError::bad_request(message));
            }
        }
        // The declared sampler / scheduler MENU (sc-24114): a name no lane advertises is one the
        // worker silently falls back from, so it is refused here, naming the menu.
        if let Some(advanced) = job_payload.get("advanced").and_then(Value::as_object) {
            if let Some(message) =
                sceneworks_core::image_limits::image_sampling_knob_error(&model_id, advanced, entry)
            {
                return Err(ApiError::bad_request(message));
            }
        }
        // The remaining sampling controls (sc-25681): schedule shift without a scheduler menu,
        // guidance interval, caption-overflow policy, and the CFG-bound negative prompt. An
        // undeclared control, a malformed value, or one that would be accepted and ignored at the
        // resolved guidance (interval / bound negative prompt at CFG 1.0) is refused here, before
        // a job exists — the same core function the worker re-applies before load.
        {
            let empty = JsonObject::new();
            let advanced = job_payload
                .get("advanced")
                .and_then(Value::as_object)
                .unwrap_or(&empty);
            let negative_prompt = job_payload
                .get("negativePrompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if let Some(message) =
                sceneworks_core::image_sampling_controls::image_sampling_control_error(
                    &model_id,
                    advanced,
                    negative_prompt,
                    entry,
                )
            {
                return Err(ApiError::bad_request(message));
            }
        }
        // A native prompt batch (sc-25681): only for a model that renders one in a single pass,
        // `prompts × count` within its declared cap, and `prompt` (after every server-side fold
        // above) still `prompts[0]`. Refused here, before a job exists.
        {
            let prompts: Vec<String> = job_payload
                .get(sceneworks_core::image_sampling_controls::PROMPTS_KEY)
                .and_then(Value::as_array)
                .map(|prompts| {
                    prompts
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let prompt = job_payload
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let count = job_payload
                .get("count")
                .and_then(Value::as_u64)
                .and_then(|count| u32::try_from(count).ok())
                .unwrap_or(1);
            if let Some(message) = sceneworks_core::image_sampling_controls::prompt_batch_error(
                &model_id, prompt, &prompts, count, entry,
            ) {
                return Err(ApiError::bad_request(message));
            }
        }
        // The model's declared ORDERED reference ceiling, `limits.maxReferenceAssets`
        // (sc-24113 introduced the key and this call; sc-24110 corrected what is counted).
        //
        // `validate_image_job` never looked at `referenceAssetIds` at all: the only image-side caps
        // were per-family constants deep in the worker (`MAX_EDIT_REFERENCES`, Krea's 2, FLUX.2's
        // 5), which silently TRUNCATE. For Qwen-Image 2.1 truncation is not a smaller render, it is
        // a DIFFERENT one — the template numbers the references (`<image1>` …) and block-causal
        // attention makes each visible only to what follows, so shortening the list renumbers every
        // reference after the cut. The engine refuses an 11th by name at `validate`; this says so
        // at enqueue instead, before a job exists.
        //
        // What is counted is the FLATTENED ordered list, not `referenceAssetIds` alone (sc-24110).
        // The engine receives ONE list, and `sourceAssetId` and `maskAssetId` are entries in it —
        // on this model a mask is an ordinary reference the prompt names, not a mask tensor. A
        // per-carrier count would therefore admit `source + mask + 9` as "nine references" and hand
        // the worker eleven images. `ordered_image_reference_ids` is the SAME function the routing
        // predicate and the worker's resolver read, so the API cannot cap a different list than the
        // one that gets rendered.
        //
        // Read off `job_payload` rather than the DTO so the count reflects what is actually
        // enqueued after preset/style patching. ABSENT ⇒ no cap, so every other image model is
        // byte-for-byte unchanged.
        if let Some(message) = sceneworks_core::image_limits::image_reference_limit_error(
            &model_id,
            sceneworks_core::image_request::ordered_image_reference_ids_for_model(
                &model_id,
                &job_payload,
            )
            .map_or(0, |ids| ids.len()),
            entry,
        ) {
            return Err(ApiError::bad_request(message));
        }
        // The model's declared FREE-SIZE envelope — `limits.minDimension` / `maxDimension` /
        // `requiresDimensionsMultipleOf` (sc-24113).
        //
        // `validate_image_job` enforces one global 256..=4096 with no stride, which is both too
        // narrow and too wide for a native-resolution model: Qwen-Image 2.1 renders from 32 px (far
        // BELOW the global floor) up to 2752 (far below its ceiling), on a 32-px grid. Without this
        // an off-grid or over-cap size passed every check in the app and died in the provider,
        // reaching the user as a failed render rather than a 400 naming the bound.
        //
        // Read post-default, so the gate judges the geometry actually enqueued — including the one
        // this function just filled in from `defaults.resolution`, which is exactly the value a
        // bare API call renders at. ABSENT ⇒ the global bounds alone, unchanged.
        if let (Some(width), Some(height)) = (
            job_payload.get("width").and_then(Value::as_u64),
            job_payload.get("height").and_then(Value::as_u64),
        ) {
            if let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) {
                // The declared request-geometry ENVELOPE (sc-24112, `admissionGeometry`): the
                // largest-preset area, the reference count and the batch, jointly. Per-side bounds
                // cannot express it — 2752x2752 passes every side check and is still 7.57 Mpx
                // against a 4.30 Mpx envelope — and the worker refuses it anyway, so without this
                // the job enqueued and failed later instead of 400ing here. The SAME core function
                // the worker calls, over the same ordered reference list the worker renders.
                // ABSENT block ⇒ inert.
                let reference_count =
                    sceneworks_core::image_request::ordered_image_reference_ids_for_model(
                        &model_id,
                        &job_payload,
                    )
                    .map_or(0, |ids| ids.len());
                let batch = job_payload
                    .get("count")
                    .and_then(Value::as_u64)
                    .unwrap_or(1);
                let domain = if cfg!(target_os = "macos") {
                    sceneworks_core::admission::BudgetDomain::UnifiedMemory
                } else {
                    sceneworks_core::admission::BudgetDomain::DeviceVram
                };
                if let sceneworks_core::admission::AdmissionDecision::Refuse(refusal) =
                    sceneworks_core::admission::AdmissionPipeline::admit_geometry_envelope(
                        &model_id,
                        entry,
                        width,
                        height,
                        u32::try_from(reference_count).unwrap_or(u32::MAX),
                        u32::try_from(batch).unwrap_or(u32::MAX),
                        domain,
                    )
                {
                    return Err(ApiError::from(refusal));
                }
            }
        }
        // The SHAPE half of the same contract (sc-24110): a conditioned mode with NOTHING to
        // condition on, a malformed carrier, and a per-reference `strength` the engine has no input
        // for. Counting is the cap gate's job above; this is everything else the ordered list can
        // be wrong about, and it is pure — no I/O.
        if let Some(message) = sceneworks_core::image_request::ordered_image_reference_error(
            &model_id,
            &job_payload,
            entry,
        ) {
            return Err(ApiError::bad_request(message));
        }
        // The PER-ENTRY half: each ordered reference must actually BE a raster image this project
        // owns. Needs the asset store, so it cannot live in the pure core helper. Only runs for a
        // model that declares the cap — no other image model pays an asset read it never paid.
        if sceneworks_core::image_limits::image_max_reference_assets(entry).is_some() {
            let ordered = sceneworks_core::image_request::ordered_image_reference_ids_for_model(
                &model_id,
                &job_payload,
            )
            .unwrap_or_default();
            if !ordered.is_empty() {
                validate_ordered_image_references(
                    state.clone(),
                    payload.project_id.clone(),
                    ordered,
                )
                .await?;
            }
        }
    }
    validate_job_lora_compatibility_with(
        &state,
        Some(&payload.project_id),
        &mut job_payload,
        false,
        Some(&catalogs),
        Some(prompt_loras),
    )
    .await?;
    // Resolve a selected control overlay id → its installed `.safetensors` path (sc-10165, B4), so a
    // ControlNet the user picked in the Studio's ControlPanel is loadable by the worker strict-control
    // lane. A no-op unless `advanced.controlWeights.overlayId` is set.
    crate::control_overlays::resolve_control_overlay_selection(
        &state,
        Some(&payload.project_id),
        &mut job_payload,
    )
    .await?;
    validate_imported_submission(&state, &model_id, &job_payload)?;
    // SW-7367: the same RefMod gate a video submission passes, for every image model: one that takes
    // none refuses them, and MiniMax-H3-Image checks each file, pins it and counts its reference
    // slots. The lock is held until this job is queued, so no RefMod it pins is replaced or deleted
    // in between.
    let _refmod_lock = crate::refmods::lock_ref_mods_for_render(&job_payload).await;
    let ref_mod_entry = model_manifest_entry
        .as_object()
        .cloned()
        .unwrap_or_default();
    crate::refmods::validate_image_ref_mods(&state, &mut job_payload, &model_id, &ref_mod_entry)
        .await?;
    if payload.seed.is_none() {
        // `job_payload["count"]` is the resolved count — the block above writes the model's declared
        // `defaults.count` whenever the caller named none, so the seed batch matches what actually
        // renders. The fallback only survives for a manifest entry that is not an object (an
        // unknown model resolves to `{}`, which IS one), where the caller's own count, then the
        // blanket, is all there is.
        let count = job_payload
            .get("count")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or_else(|| payload.count.unwrap_or_else(default_image_count));
        let mut seeds = random_image_seeds(count);
        // sc-24215: a native count batch (`image.nativeCountBatch`, Supra2-IMG) renders image k on
        // seed `seeds[0] + k` in one engine call, so the recorded batch must be that run, not
        // independent draws the engine never used.
        if model_manifest_entry
            .as_object()
            .is_some_and(sceneworks_core::image_sampling_controls::native_count_batch)
        {
            if let Some(base) = seeds
                .as_array()
                .and_then(|seeds| seeds.first())
                .and_then(Value::as_i64)
            {
                seeds = Value::Array(
                    (0..i64::from(count))
                        .map(|k| Value::from(base + k))
                        .collect(),
                );
            }
        }
        job_payload.insert("seeds".to_owned(), seeds);
    }
    // Create in `pending_caption` when an async caption is pending, else the default `queued`. The
    // POST returns 201 immediately either way — it never waits on the expansion (sc-9120).
    let initial_status = caption_request.as_ref().map(|_| JobStatus::PendingCaption);
    // Kick off the async expansion + promotion once the job row holds its verified binding: right
    // after creation, or after a background model-file verification moves it to `pending_caption`.
    // The watcher always leaves the job claimable (rewritten to the rich caption, or degraded to
    // the original prompt), and recovers to `queued` on an API restart if it is lost mid-flight, so
    // the job can never sit un-claimable.
    let on_bound = caption_request.map(|caption_request| {
        Box::new(move |state: AppState, job: JobSnapshot| {
            crate::ideogram::spawn_ideogram_caption_watcher(state, job.id, caption_request);
        }) as crate::model_verification::OnBound
    });
    let job = create_generation_job_with_binding(
        state.clone(),
        job_type,
        project_id,
        project_name,
        job_payload,
        requested_gpu,
        GenerationJobAdmission {
            initial_status,
            from_image_editor: payload.from_image_editor.unwrap_or_default(),
            on_bound,
            ..Default::default()
        },
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

fn validate_vector_request(payload: &VectorRequest) -> Result<(), ApiError> {
    sceneworks_core::request_validation::shape::validate_vector_request(payload)
        .map_err(ApiError::from)
}

fn validate_vector_model_manifest(
    model_id: &str,
    mode: VectorMode,
    manifest: &Value,
) -> Result<(), ApiError> {
    sceneworks_core::request_validation::shape::validate_vector_model_manifest(
        model_id, mode, manifest,
    )
    .map_err(ApiError::from)
}

fn validate_vector_model_availability(
    model_id: &str,
    backend: &str,
    model: &Value,
) -> Result<(), ApiError> {
    let provider = model
        .pointer(&format!("/vector/providers/{backend}"))
        .and_then(Value::as_object);
    if provider
        .and_then(|value| value.get("available"))
        .and_then(Value::as_bool)
        != Some(true)
    {
        let reason = provider
            .and_then(|value| value.get("reason"))
            .and_then(Value::as_str)
            .unwrap_or("provider_not_linked");
        return Err(ApiError::typed(
            StatusCode::CONFLICT,
            format!("Model {model_id} is unavailable on the {backend} vector backend"),
            "vector_backend_unavailable",
            json!({ "reason": reason, "modelId": model_id, "backend": backend }),
        ));
    }
    let install_state = model
        .get("installState")
        .and_then(Value::as_str)
        .unwrap_or("missing");
    let cache_state = model
        .get("cacheState")
        .and_then(Value::as_str)
        .unwrap_or("missing");
    if install_state != "installed" || cache_state != "complete" {
        let reason = if cache_state == "incomplete" {
            "model_incomplete"
        } else {
            "model_missing"
        };
        return Err(ApiError::typed(
            StatusCode::CONFLICT,
            format!(
                "Model {model_id} is not completely installed; download or repair it in Model Manager before submitting"
            ),
            "vector_model_unavailable",
            json!({
                "reason": reason,
                "modelId": model_id,
                "installState": install_state,
                "cacheState": cache_state,
                "downloadable": model.get("downloadable").and_then(Value::as_bool).unwrap_or(false),
                "repairAvailable": model.get("repairAvailable").and_then(Value::as_bool).unwrap_or(false),
                "missingRequiredFiles": model.get("missingRequiredFiles").cloned().unwrap_or_else(|| json!([])),
            }),
        ));
    }
    Ok(())
}

fn validate_vector_provider_request(
    payload: &VectorRequest,
    model: &Value,
) -> Result<(), ApiError> {
    sceneworks_core::request_validation::shape::validate_vector_provider_request(payload, model)
        .map_err(ApiError::from)
}

/// Resolve an opaque video asset against the job's project before queueing and provide the
/// scheduler with the actual size of the saved context. Workers re-open and verify the native
/// state when they use it, including if it has changed or disappeared while queued.
pub(crate) async fn bind_h3_continuity_source(
    state: &AppState,
    project_id: Option<&str>,
    payload: &mut JsonObject,
    replay_payload: Option<&JsonObject>,
) -> Result<(), ApiError> {
    use sceneworks_core::options::h3_continuity::{
        h3_continuity_authored, h3_continuity_options, H3ContinuitySource, H3_CONTINUITY_SOURCE_KEY,
    };
    use sceneworks_core::video_request::VideoRequest;

    if payload.remove(H3_CONTINUITY_SOURCE_KEY).is_some() {
        // The retry/duplicate store shallow-merges this payload onto the original.
        payload.insert(H3_CONTINUITY_SOURCE_KEY.to_owned(), Value::Null);
    }
    if !h3_continuity_authored(payload) {
        return Ok(());
    }
    let request = VideoRequest::from_payload(payload);
    let options = h3_continuity_options(
        payload,
        &request.model,
        &request.mode,
        Some(request.frame_count()),
    )
    .map_err(ApiError::bad_request)?;
    let Some(overlap) = options.and_then(|options| options.overlap) else {
        return Ok(());
    };
    let project_id = project_id
        .ok_or_else(|| ApiError::bad_request("Linked H3 continuity requires a project"))?
        .to_owned();
    let asset_id = request.source_clip_asset_id.ok_or_else(|| {
        ApiError::bad_request(
            "Choose a source take with saved linked H3 state or use ordinary Extend.",
        )
    })?;
    // Only the original stored request may supply a replay commitment. A new linked
    // request (including a duplicate of an ordinary Extend) makes its first commitment.
    let expected_source = replay_payload
        .filter(|old| h3_continuity_authored(old) && old.get("mode").and_then(Value::as_str) == Some("extend_clip"))
        .map(|old| {
            old.get(H3_CONTINUITY_SOURCE_KEY)
                .and_then(|value| serde_json::from_value::<H3ContinuitySource>(value.clone()).ok())
                .ok_or_else(|| ApiError::bad_request(
                    "This linked recipe has no verified parent identity. Submit a new continuation from the chosen take or use ordinary Extend.",
                ))
        })
        .transpose()?;
    let source = project_call(state.clone(), move |store| {
        let (file, attachment, asset) = store.open_h3_continuity_with_asset(&project_id, &asset_id)?;
        if expected_source.as_ref().is_some_and(|expected| {
            !expected.matches_parent(&project_id, &asset_id, &attachment.digest)
        }) {
            return Err(ProjectStoreError::BadRequest(
                "The linked H3 parent changed since this job was submitted. Select the original take or submit a new continuation from the current take.".to_owned(),
            ));
        }
        if asset.pointer("/recipe/model").and_then(Value::as_str) != Some(request.model.as_str())
            || asset.pointer("/file/width").and_then(Value::as_u64) != Some(u64::from(request.width))
            || asset.pointer("/file/height").and_then(Value::as_u64) != Some(u64::from(request.height))
        {
            return Err(ProjectStoreError::BadRequest(
                "Linked H3 continuation requires the source take's model and exact frame size. Match those settings or use ordinary Extend.".to_owned(),
            ));
        }
        let tail_frames = attachment.tail_frames as u32;
        let window_frames = attachment.window_frames as u32;
        overlap.validate_source(tail_frames, window_frames, attachment.has_audio)
            .map_err(ProjectStoreError::BadRequest)?;
        Ok(H3ContinuitySource {
            project_id,
            asset_id,
            digest: attachment.digest,
            tail_frames,
            window_frames,
            has_audio: attachment.has_audio,
            state_bytes: file.metadata()?.len(),
        })
    }).await?;
    payload.insert(
        H3_CONTINUITY_SOURCE_KEY.to_owned(),
        serde_json::to_value(source).map_err(|error| ApiError::internal(error.to_string()))?,
    );
    Ok(())
}

/// SW-6060: a MiniMax-H3 continuation whose source clip's recorded size does not match the render
/// canvas's aspect ratio is refused before anything is queued — the engine cover-crops the guide,
/// so the shot would reframe at the seam. The rule is shared with the worker, which re-checks the
/// decoded frames (`h3_composition::minimax_h3_guide_aspect_error`). A clip this project does not
/// hold, or one with no recorded size, is left to the worker, which resolves the real media.
async fn validate_minimax_h3_continuation_aspect(
    state: &AppState,
    project_id: &str,
    model_id: &str,
    job_payload: &serde_json::Map<String, Value>,
) -> Result<(), ApiError> {
    if !sceneworks_core::options::h3_composition::is_minimax_h3_catalog_model(model_id)
        || job_payload.get("mode").and_then(Value::as_str) != Some("extend_clip")
    {
        return Ok(());
    }
    let Some(clip_id) = job_payload
        .get("sourceClipAssetId")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return Ok(());
    };
    let dimension = |key: &str| {
        job_payload
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
    };
    let (Some(canvas_width), Some(canvas_height)) = (dimension("width"), dimension("height"))
    else {
        return Ok(());
    };
    let project = project_id.to_owned();
    let Ok(asset) = project_call(state.clone(), move |store| {
        store.get_asset(&project, &clip_id)
    })
    .await
    else {
        return Ok(());
    };
    let size = |key: &str| {
        asset
            .pointer(&format!("/file/{key}"))
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
    };
    if let (Some(width), Some(height)) = (size("width"), size("height")) {
        if let Some(message) =
            sceneworks_core::options::h3_composition::minimax_h3_guide_aspect_error(
                model_id,
                width,
                height,
                canvas_width,
                canvas_height,
            )
        {
            return Err(ApiError::bad_request(message));
        }
    }
    Ok(())
}

async fn validate_vector_source_asset(
    state: AppState,
    project_id: String,
    source_asset_id: String,
) -> Result<(), ApiError> {
    let (asset, media_exists) = project_call(state, move |store| {
        let asset = store.get_asset(&project_id, &source_asset_id)?;
        let media_path = store.resolve_asset_media_path(&project_id, &source_asset_id)?;
        Ok((asset, media_path.is_file()))
    })
    .await?;
    let media_type = asset
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mime = asset
        .pointer("/file/mimeType")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !sceneworks_core::contracts::is_raster_image_asset(media_type, mime) {
        return Err(ApiError::bad_request(
            "sourceAssetId must name a raster image owned by projectId",
        ));
    }
    if !media_exists {
        return Err(ApiError::bad_request(
            "sourceAssetId media is missing from its project",
        ));
    }
    Ok(())
}

/// Reject an ordered image-reference set whose entries are not raster images this project owns
/// (sc-24110).
///
/// The counterpart to `sceneworks_core::image_request::ordered_image_reference_error`, which judges
/// the SHAPE of the set (count, cap, strength, malformed carriers) with no I/O. This judges each
/// ENTRY, and needs the asset store to do it. Same three questions as
/// [`validate_vector_source_asset`] — is it an image, is it raster, is its media still on disk —
/// plus the pixel dimensions, because a zero-dimension asset is exactly the per-reference geometry
/// error the engine refuses after the weights are already loaded.
///
/// The ORDINAL is named in every message. On this route the position is semantic (the prompt
/// numbers the images), so "reference 3" is information the caller can act on in a way that a bare
/// asset id is not.
///
/// Deliberately serial rather than a join: the sets are at most ten entries, the store call is a
/// blocking task, and the first bad entry is the one the caller has to fix — reporting it in
/// request order is more useful than reporting whichever read finished first.
/// Retry/duplicate revalidate the exact authored reference slots against the owning job project,
/// not a project id the payload patch can replace. No native or model code runs in the API.
pub(crate) async fn validate_owned_reference_payload(
    state: AppState,
    project_id: Option<&str>,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let ids = if model == sceneworks_core::image_request::ideogram46::ID {
        sceneworks_core::image_request::ideogram46::validate(payload)
            .map_err(ApiError::bad_request)?;
        sceneworks_core::image_request::ideogram46::reference_ids(payload)
            .map_err(ApiError::bad_request)?
    } else if sceneworks_core::image_request::flux3::is_model(model) {
        sceneworks_core::image_request::flux3::parse(payload)
            .map_err(ApiError::bad_request)?
            .asset_ids
    } else {
        return Ok(());
    };
    if ids.is_empty() {
        return Ok(());
    }
    let project_id = project_id
        .filter(|id| !id.is_empty())
        .ok_or_else(|| ApiError::bad_request("Image references require an owning projectId"))?;
    if payload.get("projectId").and_then(Value::as_str) != Some(project_id) {
        return Err(ApiError::bad_request(
            "Reference payload projectId must match the owning job project",
        ));
    }
    if model == sceneworks_core::image_request::ideogram46::ID {
        validate_ideogram46_geometry(state, project_id.to_owned(), payload, ids).await
    } else {
        validate_ordered_image_references(state, project_id.to_owned(), ids).await
    }
}

async fn validate_ideogram46_geometry(
    state: AppState,
    project: String,
    payload: &JsonObject,
    ids: Vec<String>,
) -> Result<(), ApiError> {
    let requested = sceneworks_core::image_request::ideogram46::requested_size(payload)
        .map_err(ApiError::bad_request)?
        .unwrap_or((0, 0));
    let sizes = validate_reference_assets(state, project, ids, true).await?;
    sceneworks_core::image_request::ideogram46_geometry(requested, &sizes)
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(())
}

pub(crate) async fn validate_ordered_image_references(
    state: AppState,
    project_id: String,
    asset_ids: Vec<String>,
) -> Result<(), ApiError> {
    validate_reference_assets(state, project_id, asset_ids, false).await?;
    Ok(())
}

async fn validate_reference_assets(
    state: AppState,
    project_id: String,
    asset_ids: Vec<String>,
    read_dimensions: bool,
) -> Result<Vec<(u32, u32)>, ApiError> {
    let mut sizes = Vec::new();
    for (index, asset_id) in asset_ids.iter().enumerate() {
        let ordinal = index + 1;
        let project = project_id.clone();
        let id = asset_id.clone();
        let (asset, raster, media_exists, dimensions) = project_call(state.clone(), move |store| {
            let asset = store.get_asset(&project, &id)?;
            let media_path = store.resolve_asset_media_path(&project, &id)?;
            let raster = sceneworks_core::contracts::is_raster_image_asset(
                asset
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                asset
                    .pointer("/file/mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            );
            let dimensions = if raster && read_dimensions {
                sceneworks_core::media_convert::raster_dimensions(&media_path)
            } else {
                None
            };
            Ok((asset, raster, media_path.is_file(), dimensions))
        })
        .await
        .map_err(|_| {
            ApiError::bad_request(format!(
                "reference {ordinal} ({asset_id}) is not an asset of this project"
            ))
        })?;
        if !raster {
            return Err(ApiError::bad_request(format!(
                "reference {ordinal} ({asset_id}) must name a raster image owned by projectId"
            )));
        }
        if !media_exists {
            return Err(ApiError::bad_request(format!(
                "reference {ordinal} ({asset_id}) media is missing from its project"
            )));
        }
        if read_dimensions {
            sizes.push(dimensions.ok_or_else(|| {
                ApiError::bad_request(format!(
                    "Cannot read dimensions for reference {ordinal} ({asset_id})"
                ))
            })?);
        }
        // Dimensions are checked only when the asset records them. An absent pair is NOT an error:
        // the record is written by several ingest paths and an older asset may predate the field,
        // and refusing those would break re-editing art the user already has. A RECORDED zero is a
        // different statement — it says the ingest measured the image and found no pixels — so it
        // is refused here rather than at load time.
        for axis in ["width", "height"] {
            if let Some(value) = asset
                .pointer(&format!("/file/{axis}"))
                .or_else(|| asset.get(axis))
                .and_then(Value::as_i64)
            {
                if value <= 0 {
                    return Err(ApiError::bad_request(format!(
                        "reference {ordinal} ({asset_id}) records a {axis} of {value}; a reference \
                         image must have non-zero pixel dimensions"
                    )));
                }
            }
        }
    }
    Ok(sizes)
}

/// Create a typed Vector Studio job. The API resolves all caller-owned identifiers and model
/// capability facts before enqueue; the worker alone owns provider streaming, SVG sanitization,
/// preview rasterization, and atomic publication.
pub(crate) async fn create_vector_job(
    State(state): State<AppState>,
    ApiJson(mut payload): ApiJson<VectorRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    validate_vector_request(&payload)?;
    if let Some(source_asset_id) = payload.source_asset_id.clone() {
        validate_vector_source_asset(state.clone(), payload.project_id.clone(), source_asset_id)
            .await?;
    }
    let model_manifest_entry = crate::models::find_model_by_id(&state, payload.model.as_str())
        .await?
        .unwrap_or_else(|| json!({}));
    validate_vector_model_manifest(&payload.model, payload.mode, &model_manifest_entry)?;
    validate_vector_provider_request(&payload, &model_manifest_entry)?;
    validate_vector_model_availability(
        &payload.model,
        enqueue_backend(&state),
        &model_manifest_entry,
    )?;
    resolve_vector_sampling_seed(&mut payload.sampling);
    let requested_gpu = payload.requested_gpu.clone();
    let project_id = payload.project_id.clone();
    let project_name = payload.project_name.clone();
    let mut job_payload = to_json_object(&payload)?;
    job_payload.remove("requestedGpu");
    job_payload.insert("modelManifestEntry".to_owned(), model_manifest_entry);
    let job = create_generation_job(
        state,
        JobType::VectorGenerate,
        Some(project_id),
        project_name,
        job_payload,
        requested_gpu,
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// Resolve stochastic vector sampling at the API boundary so the worker, asset recipe, and every
/// replay all observe one durable seed instead of independently choosing time-derived defaults.
fn resolve_vector_sampling_seed(sampling: &mut VectorSampling) {
    if sampling.seed.is_some() {
        return;
    }
    let bytes = *uuid::Uuid::new_v4().as_bytes();
    // Keep server-generated seeds exactly representable by the JavaScript client while retaining
    // the native provider's u64 wire type. This matches the established image-seed policy.
    sampling.seed = Some(u64::from(u32::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3],
    ])));
}

const VECTOR_PROMPT_WORKFLOW_KIND: &str = "create_from_prompt";
const VECTOR_WORKFLOW_POLL_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Clone, Copy)]
enum VectorWorkflowReplayRelation<'a> {
    Fresh,
    Retry {
        source_job_id: &'a str,
        attempts: u32,
    },
    Duplicate {
        duplicate_of_job_id: &'a str,
    },
}

struct VectorReplayChild {
    job: JobSnapshot,
    binding: Value,
    provenance: Option<Value>,
    download_binding: Option<Value>,
}

struct VectorReplaySource {
    parent: JobSnapshot,
    binding: Value,
    child: Option<VectorReplayChild>,
}

/// The newly created vector parent carries its original raster slot on replay. Read this
/// server-owned carrier and frozen envelope before the typed image route consults current catalog
/// defaults; a mutable publisher ref may have moved since the first workflow was admitted.
async fn vector_replay_raster_source(
    state: &AppState,
    payload: &JsonObject,
) -> Result<Option<(Value, Value)>, ApiError> {
    let Some(parent_id) = payload.get("workflowParentId").and_then(Value::as_str) else {
        return Ok(None);
    };
    let parent_id = parent_id.to_owned();
    store_call(state.clone(), move |store, _timeout| {
        let parent = store.get_job(&parent_id)?;
        let Some(original_id) = parent
            .source_job_id
            .clone()
            .or_else(|| parent.duplicate_of_job_id.clone())
        else {
            return Ok(None);
        };
        // An original that never got its verified binding (SW-7527) froze no bytes: its replay
        // captured every source afresh, and so does its raster child.
        if store.model_verification_unfinished(&original_id)? {
            return Ok(None);
        }
        sceneworks_core::request_validation::reject_retired_image_job(
            &parent.job_type,
            &parent.payload,
        )
        .map_err(JobsStoreError::RetiredModel)?;
        let raster = parent
            .payload
            .get("modelManifestEntries")
            .and_then(Value::as_array)
            .and_then(|entries| entries.first())
            .cloned()
            .ok_or_else(|| {
                JobsStoreError::InvalidStatus(
                    "recorded vector workflow has no frozen raster carrier".into(),
                )
            })?;
        // The replay froze its original's binding. Read it there: a replay parent whose
        // verification outlasted its request holds no binding yet (SW-7527).
        let binding = store.portable_model_binding(&original_id)?.ok_or_else(|| {
            JobsStoreError::InvalidStatus(
                "recorded vector workflow has no frozen source binding".into(),
            )
        })?;
        Ok(Some((raster, binding)))
    })
    .await
}

async fn vector_replay_source(
    state: &AppState,
    relation: VectorWorkflowReplayRelation<'_>,
) -> Result<Option<VectorReplaySource>, ApiError> {
    let original_id = match relation {
        VectorWorkflowReplayRelation::Fresh => return Ok(None),
        VectorWorkflowReplayRelation::Retry { source_job_id, .. } => source_job_id,
        VectorWorkflowReplayRelation::Duplicate {
            duplicate_of_job_id,
        } => duplicate_of_job_id,
    }
    .to_owned();
    store_call(state.clone(), move |store, _timeout| {
        let parent = store.get_job(&original_id)?;
        sceneworks_core::request_validation::reject_retired_image_job(
            &parent.job_type,
            &parent.payload,
        )
        .map_err(JobsStoreError::RetiredModel)?;
        // A workflow that never got its verified binding (SW-7527) froze no bytes to replay: the
        // replay admits both stages afresh, as a new workflow does.
        if store.model_verification_unfinished(&original_id)? {
            return Ok(None);
        }
        let binding = store.portable_model_binding(&original_id)?.ok_or_else(|| {
            JobsStoreError::InvalidStatus("vector workflow has no frozen source binding".into())
        })?;
        let child_id = parent
            .payload
            .get("workflow")
            .and_then(|workflow| workflow.get("childJobId"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        // A raster child canceled or failed while its own files were still being verified
        // (SW-7527) froze no bytes, even when its parent did: the replay derives its raster child
        // from the route the parent froze, as for an original that never linked its child.
        let child_id = match child_id {
            Some(child_id) if store.model_verification_unfinished(&child_id)? => None,
            child_id => child_id,
        };
        let child = child_id
            .as_deref()
            .map(|child_id| {
                let job = store.get_job(child_id)?;
                sceneworks_core::request_validation::reject_retired_image_job(
                    &job.job_type,
                    &job.payload,
                )
                .map_err(JobsStoreError::RetiredModel)?;
                let binding = store.portable_model_binding(child_id)?.ok_or_else(|| {
                    JobsStoreError::InvalidStatus(
                        "vector raster child has no frozen source binding".into(),
                    )
                })?;
                Ok::<VectorReplayChild, JobsStoreError>(VectorReplayChild {
                    job,
                    binding,
                    provenance: store.model_provenance(child_id)?,
                    download_binding: store.download_binding(child_id)?,
                })
            })
            .transpose()?;
        Ok(Some(VectorReplaySource {
            parent,
            binding,
            child,
        }))
    })
    .await
}

/// Whether `job` is the raster child a vector workflow replay created from its original's
/// recorded child: it carries that child's frozen binding and no replay relation of its own.
pub(crate) fn is_replayed_vector_raster_child(job: &JobSnapshot) -> bool {
    job.payload.contains_key("workflowParentId")
        && job.source_job_id.is_none()
        && job.duplicate_of_job_id.is_none()
}

/// Re-verify the frozen files of a replayed vector raster child against the current sources.
pub(crate) async fn verify_replayed_vector_raster_child(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    frozen: &Value,
) -> Result<(), ApiError> {
    let frozen: sceneworks_core::model_artifacts::portable_binding::PortableJobBinding =
        serde_json::from_value(frozen.clone()).map_err(|error| {
            ApiError::bad_request(format!("Invalid recorded raster source binding: {error}"))
        })?;
    crate::portable_admission::validate_frozen_replay_binding(
        state,
        job_type,
        payload,
        requested_gpu,
        &frozen,
    )
    .await?;
    Ok(())
}

/// The binding capture of a raster child whose vector workflow replays a frozen original: derive
/// it from the raster route the original froze. `None` for every other job, which captures its
/// own binding.
pub(crate) async fn replayed_vector_raster_child_capture(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
) -> Result<
    Option<impl std::future::Future<Output = Result<Option<Value>, ApiError>> + Send + 'static>,
    ApiError,
> {
    let Some((_, parent_binding)) = vector_replay_raster_source(state, payload).await? else {
        return Ok(None);
    };
    let frozen: sceneworks_core::model_artifacts::portable_binding::PortableJobBinding =
        serde_json::from_value(parent_binding).map_err(|error| {
            ApiError::bad_request(format!("Invalid recorded vector source binding: {error}"))
        })?;
    let state = state.clone();
    let job_type = job_type.clone();
    let payload = payload.clone();
    let requested_gpu = requested_gpu.to_owned();
    Ok(Some(async move {
        let binding = crate::portable_admission::derive_vector_raster_child_binding(
            &state,
            &job_type,
            &payload,
            &requested_gpu,
            &frozen,
        )
        .await?;
        serde_json::to_value(binding).map(Some).map_err(|error| {
            ApiError::internal(format!("Serialize portable model binding: {error}"))
        })
    }))
}

async fn enqueue_replayed_vector_raster_child(
    state: &AppState,
    source: &VectorReplayChild,
    parent_id: &str,
    workflow_id: &str,
    requested_gpu: &str,
) -> Result<JobSnapshot, ApiError> {
    if !matches!(
        source.job.job_type,
        JobType::ImageGenerate | JobType::ImageEdit
    ) {
        return Err(ApiError::bad_request(
            "Recorded vector raster child has an invalid job type",
        ));
    }
    let mut payload = source.job.payload.clone();
    payload.insert(
        "workflowParentId".into(),
        Value::String(parent_id.to_owned()),
    );
    payload.insert("workflowId".into(), Value::String(workflow_id.to_owned()));
    let memory_warning = crate::jobs::evaluate_submit_memory_warning(
        state,
        &source.job.job_type,
        &payload,
        requested_gpu,
    )
    .await?;
    admit_lossy_attention_enqueue(state, &source.job.job_type, &payload)?;
    // Re-verify the recorded child's frozen files; a verification that outlasts the inline wait
    // finishes in the background on the created job, which carries the frozen binding (SW-7527).
    let capture = {
        let state = state.clone();
        let job_type = source.job.job_type.clone();
        let payload = payload.clone();
        let requested_gpu = requested_gpu.to_owned();
        let binding = source.binding.clone();
        async move {
            verify_replayed_vector_raster_child(
                &state,
                &job_type,
                &payload,
                &requested_gpu,
                &binding,
            )
            .await?;
            Ok(Some(binding))
        }
    };
    let admitted = crate::model_verification::admit(state, capture).await?;
    let initial_status = admitted.initial_status(None);
    let job = store_call(state.clone(), {
        let job_type = source.job.job_type.clone();
        let project_id = source.job.project_id.clone();
        let project_name = source.job.project_name.clone();
        let requested_gpu = requested_gpu.to_owned();
        let provenance = source.provenance.clone();
        let download_binding = source.download_binding.clone();
        let binding = source.binding.clone();
        move |store, _timeout| {
            store.create_job_with_portable_binding(
                CreateJob {
                    job_type,
                    project_id,
                    project_name,
                    payload,
                    requested_gpu,
                    source_job_id: None,
                    duplicate_of_job_id: None,
                    attempts: 1,
                    initial_status,
                    memory_warning,
                },
                provenance.as_ref(),
                download_binding.as_ref(),
                Some(&binding),
            )
        }
    })
    .await?;
    admitted.continue_for(state, &job);
    publish(state, "job.updated", &public_job_snapshot(job.clone()));
    request_queue_publish(state);
    Ok(job)
}

fn typed_vector_workflow_error(code: &'static str, detail: impl Into<String>) -> ApiError {
    ApiError::typed(
        StatusCode::CONFLICT,
        detail.into(),
        code,
        json!({ "workflow": VECTOR_PROMPT_WORKFLOW_KIND }),
    )
}

/// Exactly one immutable primary artifact identity is required. Imported/path-backed rows and
/// multi-revision tier sets deliberately fail closed: a prompt workflow must be replayable without
/// guessing which bytes the first stage meant.
///
/// SW-7285: the identity is read off the primary rows THIS host installs, from the repository of
/// its default primary row. A family whose packed tiers are platform-split onto a Candle-native
/// twin ships its q4/q8 from `<x>-candle` off-Mac while bf16 stays on `<x>-mlx`; the prompt
/// workflow's raster stage always loads the default tier, so the twin's tier set is the identity
/// and the other repository's dense tier is not a competing claim. A tier set that disagrees with
/// itself (two revisions in one repository, a mutable ref, no primary) still refuses.
pub(crate) fn authoritative_workflow_revision(model: &Value) -> Result<String, ApiError> {
    authoritative_workflow_revision_on(model, std::env::consts::OS)
}

pub(crate) fn authoritative_workflow_revision_on(
    model: &Value,
    os: &str,
) -> Result<String, ApiError> {
    let visible = model
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|download| download.get("coRequisite").and_then(Value::as_bool) != Some(true))
        .filter(|download| {
            download
                .get("platforms")
                .and_then(Value::as_array)
                .is_none_or(|platforms| platforms.iter().any(|platform| platform == os))
        })
        .collect::<Vec<_>>();
    let mut defaults = visible
        .iter()
        .filter(|download| download.get("default").and_then(Value::as_bool) == Some(true));
    let default_repo = match (defaults.next(), defaults.next()) {
        (Some(default), None) => default.get("repo").and_then(Value::as_str),
        _ => None,
    };
    let primary_downloads = visible
        .into_iter()
        .filter(|download| {
            default_repo
                .is_none_or(|repo| download.get("repo").and_then(Value::as_str) == Some(repo))
        })
        .collect::<Vec<_>>();
    let revisions = primary_downloads
        .iter()
        .filter_map(|download| download.get("revision").and_then(Value::as_str))
        .collect::<std::collections::BTreeSet<_>>();
    let every_revision_is_immutable = primary_downloads.iter().all(|download| {
        download
            .get("revision")
            .and_then(Value::as_str)
            .is_some_and(|revision| {
                revision.len() == 40
                    && revision
                        .bytes()
                        .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            })
    });
    if primary_downloads.is_empty() || !every_revision_is_immutable || revisions.len() != 1 {
        return Err(typed_vector_workflow_error(
            "vector_workflow_artifact_ambiguous",
            "Create from Prompt requires one immutable authoritative revision for each stage.",
        ));
    }
    Ok(revisions
        .into_iter()
        .next()
        .expect("one immutable primary revision")
        .to_owned())
}

fn validate_workflow_revision(
    stage: &str,
    actual: &str,
    expected: Option<&str>,
) -> Result<(), ApiError> {
    if expected.is_some_and(|expected| expected != actual) {
        return Err(ApiError::typed(
            StatusCode::CONFLICT,
            format!(
                "The {stage} model revision changed since this workflow was recorded; replay was not queued."
            ),
            "vector_workflow_revision_drift",
            json!({ "stage": stage, "expectedRevision": expected, "actualRevision": actual }),
        ));
    }
    Ok(())
}

fn validate_raster_workflow_model(
    state: &AppState,
    model_id: &str,
    model: &Value,
) -> Result<String, ApiError> {
    if model.get("type").and_then(Value::as_str) != Some("image")
        || !model
            .get("capabilities")
            .and_then(Value::as_array)
            .is_some_and(|capabilities| {
                capabilities
                    .iter()
                    .any(|capability| capability.as_str() == Some("text_to_image"))
            })
    {
        return Err(typed_vector_workflow_error(
            "vector_workflow_raster_unsupported",
            format!("Model {model_id} does not declare text_to_image."),
        ));
    }
    let backend_support = if enqueue_backend(state) == "mlx" {
        model.pointer("/macSupport/supported")
    } else {
        model.pointer("/candleSupport/supported")
    };
    if backend_support.and_then(Value::as_bool) != Some(true)
        || model.get("usable").and_then(Value::as_bool) == Some(false)
    {
        return Err(typed_vector_workflow_error(
            "vector_workflow_raster_unclaimable",
            format!("Model {model_id} is not claimable by the current raster backend."),
        ));
    }
    if model.get("installState").and_then(Value::as_str) != Some("installed")
        || model.get("cacheState").and_then(Value::as_str) != Some("complete")
    {
        return Err(typed_vector_workflow_error(
            "vector_workflow_raster_unavailable",
            format!("Model {model_id} must be completely installed in Model Manager."),
        ));
    }
    authoritative_workflow_revision(model)
}

fn workflow_stage<'a>(payload: &'a JsonObject, stage: &str) -> Result<&'a Value, ApiError> {
    payload
        .get("workflow")
        .and_then(|workflow| workflow.get(stage))
        .ok_or_else(|| ApiError::internal(format!("vector workflow is missing {stage}")))
}

async fn create_vector_prompt_workflow_internal(
    state: AppState,
    payload: VectorPromptWorkflowRequest,
    relation: VectorWorkflowReplayRelation<'_>,
) -> Result<JobSnapshot, ApiError> {
    let replay_source = vector_replay_source(&state, relation).await?;
    if replay_source.is_some() {
        // Keep the original byte identity, while rechecking whether today's server still permits
        // the same logical stages. A removed/disabled model cannot be revived by its old carrier.
        let current_raster = crate::models::find_model_by_id(&state, &payload.raster_model)
            .await?
            .ok_or_else(|| {
                ApiError::bad_request("Recorded raster model is no longer registered")
            })?;
        if current_raster.get("type").and_then(Value::as_str) != Some("image")
            || current_raster.get("usable").and_then(Value::as_bool) == Some(false)
            || !current_raster
                .get("capabilities")
                .and_then(Value::as_array)
                .is_some_and(|capabilities| {
                    capabilities
                        .iter()
                        .any(|capability| capability.as_str() == Some("text_to_image"))
                })
        {
            return Err(typed_vector_workflow_error(
                "vector_workflow_raster_unsupported",
                "Recorded raster model is no longer authorized for text_to_image.",
            ));
        }
        let current_vector = crate::models::find_model_by_id(&state, &payload.vector_model)
            .await?
            .ok_or_else(|| {
                ApiError::bad_request("Recorded vector model is no longer registered")
            })?;
        validate_vector_model_manifest(
            &payload.vector_model,
            VectorMode::ImageToSvg,
            &current_vector,
        )?;
        if current_vector.get("usable").and_then(Value::as_bool) == Some(false) {
            return Err(typed_vector_workflow_error(
                "vector_workflow_vector_unclaimable",
                "Recorded vector model is no longer usable.",
            ));
        }
        for current in [&current_raster, &current_vector] {
            if let Some(entry) = current.as_object() {
                crate::models::ensure_inherited_component_licenses_acknowledged(
                    &state, entry, false,
                )
                .await?;
            }
        }
    }
    let raster_request: ImageJobRequest = serde_json::from_value(json!({
        "projectId": payload.project_id,
        "projectName": payload.project_name,
        "mode": "text_to_image",
        "prompt": payload.prompt,
        "negativePrompt": payload.negative_prompt,
        "model": payload.raster_model,
        "count": 1,
        "seed": payload.seed,
        "width": payload.width,
        "height": payload.height,
        "requestedGpu": payload.requested_gpu,
    }))
    .map_err(|error| ApiError::bad_request(format!("Invalid raster stage: {error}")))?;
    validate_image_job(&raster_request)?;

    let raster_model = if let Some(source) = &replay_source {
        source
            .parent
            .payload
            .get("modelManifestEntries")
            .and_then(Value::as_array)
            .and_then(|entries| entries.first())
            .or_else(|| {
                source
                    .child
                    .as_ref()
                    .and_then(|child| child.job.payload.get("modelManifestEntry"))
            })
            .cloned()
            .ok_or_else(|| ApiError::bad_request("Recorded raster stage has no model carrier"))?
    } else {
        crate::models::find_model_by_id(&state, &payload.raster_model)
            .await?
            .unwrap_or_else(|| json!({}))
    };
    let vector_model = if let Some(source) = &replay_source {
        source
            .parent
            .payload
            .get("modelManifestEntry")
            .cloned()
            .ok_or_else(|| ApiError::bad_request("Recorded vector parent has no model carrier"))?
    } else {
        crate::models::find_model_by_id(&state, &payload.vector_model)
            .await?
            .unwrap_or_else(|| json!({}))
    };
    sceneworks_core::request_validation::validate(
        "vectorPrompt",
        &to_json_object(&payload)?,
        json!({"raster":raster_model,"vector":vector_model})
            .as_object()
            .unwrap(),
    )
    .map_err(ApiError::from)?;
    let raster_revision = if replay_source.is_some() {
        authoritative_workflow_revision(&raster_model)?
    } else {
        validate_raster_workflow_model(&state, &payload.raster_model, &raster_model)?
    };
    let vector_revision = authoritative_workflow_revision(&vector_model)?;
    validate_workflow_revision(
        "raster",
        &raster_revision,
        payload.expected_raster_revision.as_deref(),
    )?;
    validate_workflow_revision(
        "vector",
        &vector_revision,
        payload.expected_vector_revision.as_deref(),
    )?;
    validate_vector_model_manifest(&payload.vector_model, VectorMode::ImageToSvg, &vector_model)?;
    let mut vector_sampling = payload.sampling.clone();
    resolve_vector_sampling_seed(&mut vector_sampling);
    let pending_vector_request = VectorRequest {
        project_id: payload.project_id.clone(),
        project_name: payload.project_name.clone(),
        mode: VectorMode::ImageToSvg,
        model: payload.vector_model.clone(),
        source_asset_id: Some("workflow_pending_source".to_owned()),
        // StarVector-1B does not accept guidance. The disclosed prompt belongs only to the raster
        // stage; forwarding it here would falsely turn the composition into native text-to-SVG.
        prompt: String::new(),
        sampling: vector_sampling.clone(),
        detail_budget: payload.detail_budget.clone(),
        requested_gpu: payload.requested_gpu.clone(),
    };
    validate_vector_request(&pending_vector_request)?;
    validate_vector_provider_request(&pending_vector_request, &vector_model)?;
    if replay_source.is_none() {
        validate_vector_model_availability(
            &payload.vector_model,
            enqueue_backend(&state),
            &vector_model,
        )?;
    }

    let parent_id = format!("job_{}", uuid::Uuid::new_v4().simple());
    let workflow_id = format!("vwf_{}", uuid::Uuid::new_v4().simple());
    let mut parent_payload = to_json_object(&pending_vector_request)?;
    parent_payload.remove("requestedGpu");
    parent_payload.remove("sourceAssetId");
    parent_payload.insert("modelManifestEntry".to_owned(), vector_model.clone());
    // The parent is durable before its raster child is enqueued. Freeze both stage sources here,
    // so a child-creation failure can still retry the original raster revision after HEAD drifts.
    parent_payload.insert(
        "modelManifestEntries".to_owned(),
        Value::Array(vec![raster_model.clone()]),
    );
    parent_payload.insert(
        "workflow".to_owned(),
        json!({
            "kind": VECTOR_PROMPT_WORKFLOW_KIND,
            "disclosure": "raster_to_vector",
            "id": workflow_id,
            "parentJobId": parent_id,
            "childJobId": Value::Null,
            "intermediateAssetId": Value::Null,
            "intermediateVisibility": "hidden_retained_on_success",
            "rasterStage": {
                "model": payload.raster_model,
                "revision": raster_revision,
                "prompt": payload.prompt,
                "negativePrompt": payload.negative_prompt,
                "seed": payload.seed,
                "width": payload.width,
                "height": payload.height,
                "count": 1,
            },
            "vectorStage": {
                "model": payload.vector_model,
                "revision": vector_revision,
                "mode": "image_to_svg",
                "sampling": vector_sampling,
                "detailBudget": payload.detail_budget,
            },
        }),
    );
    let (source_job_id, duplicate_of_job_id, attempts) = match relation {
        VectorWorkflowReplayRelation::Fresh => (None, None, 1),
        VectorWorkflowReplayRelation::Retry {
            source_job_id,
            attempts,
        } => (Some(source_job_id.to_owned()), None, attempts),
        VectorWorkflowReplayRelation::Duplicate {
            duplicate_of_job_id,
        } => (None, Some(duplicate_of_job_id.to_owned()), 1),
    };
    let memory_warning = crate::jobs::evaluate_submit_memory_warning(
        &state,
        &JobType::VectorGenerate,
        &parent_payload,
        &payload.requested_gpu,
    )
    .await?;
    // The parent verifies the files of both stages. When that outlasts the inline wait
    // (SW-7527), the parent is created unbound in `pending_workflow` and bound in the background
    // ([`finish_vector_parent_verification`]); the coordinator dispatches it only once bound.
    let capture = vector_parent_capture(
        state.clone(),
        parent_payload.clone(),
        payload.requested_gpu.clone(),
        replay_source.as_ref().map(|source| source.binding.clone()),
    );
    let admitted = crate::model_verification::admit(&state, capture).await?;
    let portable_binding = admitted.binding().cloned();
    let verifying = matches!(
        admitted,
        crate::model_verification::AdmittedBinding::Pending(_)
    );
    let parent = store_call(state.clone(), {
        let parent_id = parent_id.clone();
        let project_id = payload.project_id.clone();
        let project_name = payload.project_name.clone();
        let requested_gpu = payload.requested_gpu.clone();
        let parent_payload = parent_payload.clone();
        let portable_binding = portable_binding.clone();
        move |store, _timeout| {
            let request = CreateJob {
                job_type: JobType::VectorGenerate,
                project_id: Some(project_id),
                project_name,
                payload: parent_payload,
                requested_gpu,
                source_job_id,
                duplicate_of_job_id,
                attempts,
                initial_status: Some(JobStatus::PendingWorkflow),
                memory_warning,
            };
            if verifying {
                store.create_job_with_id_verifying(parent_id, request, JobStatus::PendingWorkflow)
            } else {
                store.create_job_with_id_and_portable_binding(
                    parent_id,
                    request,
                    portable_binding.as_ref(),
                )
            }
        }
    })
    .await?;
    if let crate::model_verification::AdmittedBinding::Pending(pending) = admitted {
        pending.finish(
            state.clone(),
            crate::model_verification::Completion::WorkflowParent {
                parent_id: parent_id.clone(),
            },
        );
    }
    publish(&state, "job.updated", &public_job_snapshot(parent.clone()));
    request_queue_publish(&state);

    let mut child_request = raster_request;
    child_request.workflow_parent_id = Some(parent_id.clone());
    child_request.workflow_id = Some(workflow_id.clone());
    let child_result = if let Some(source) = replay_source
        .as_ref()
        .and_then(|source| source.child.as_ref())
    {
        enqueue_replayed_vector_raster_child(
            &state,
            source,
            &parent_id,
            &workflow_id,
            &payload.requested_gpu,
        )
        .await
    } else {
        create_image_job(State(state.clone()), ApiJson(child_request))
            .await
            .map(|(_, Json(child))| child)
    };
    let child = match child_result {
        Ok(child) => child,
        Err(error) => {
            let _ = store_call(state.clone(), {
                let parent_id = parent_id.clone();
                let detail = error.detail.clone();
                move |store, _timeout| {
                    store
                        .terminate_pending_workflow_job(
                            &parent_id,
                            JobStatus::Failed,
                            "Raster stage could not be queued.",
                            Some(&detail),
                        )
                        .map(|transition| transition.job)
                }
            })
            .await;
            return Err(error);
        }
    };
    let mut linked_payload = parent.payload.clone();
    if let Some(workflow) = linked_payload
        .get_mut("workflow")
        .and_then(Value::as_object_mut)
    {
        workflow.insert("childJobId".to_owned(), Value::String(child.id.clone()));
        if let Some(seed) = child
            .payload
            .get("seeds")
            .and_then(Value::as_array)
            .and_then(|seeds| seeds.first())
            .cloned()
        {
            workflow
                .get_mut("rasterStage")
                .and_then(Value::as_object_mut)
                .expect("raster stage object")
                .insert("seed".to_owned(), seed);
        }
    }
    let linked = store_call(state.clone(), {
        let parent_id = parent_id.clone();
        move |store, _timeout| store.update_pending_workflow_payload(&parent_id, linked_payload)
    })
    .await?;
    if !linked.changed {
        let _ = store_call(state.clone(), {
            let child_id = child.id.clone();
            move |store, _timeout| store.cancel_job(&child_id)
        })
        .await;
        return Ok(linked.job);
    }
    publish(&state, "job.updated", &linked.job);
    spawn_vector_prompt_workflow_coordinator(state, parent_id);
    Ok(linked.job)
}

/// A vector workflow parent's binding: a replay re-verifies the binding its original froze, any
/// other parent captures the files of both stages.
async fn vector_parent_capture(
    state: AppState,
    parent_payload: JsonObject,
    requested_gpu: String,
    frozen: Option<Value>,
) -> Result<Option<Value>, ApiError> {
    let binding = if let Some(frozen) = frozen {
        let typed: sceneworks_core::model_artifacts::portable_binding::PortableJobBinding =
            serde_json::from_value(frozen.clone()).map_err(|error| {
                ApiError::bad_request(format!("Invalid recorded vector source binding: {error}"))
            })?;
        crate::portable_admission::validate_frozen_replay_binding(
            &state,
            &JobType::VectorGenerate,
            &parent_payload,
            &requested_gpu,
            &typed,
        )
        .await?;
        Some(frozen)
    } else {
        crate::model_verification::capture_binding_value(
            state,
            JobType::VectorGenerate,
            parent_payload,
            requested_gpu,
        )
        .await?
    };
    if binding.is_none() {
        return Err(no_vector_workflow_binding());
    }
    Ok(binding)
}

/// [`vector_parent_capture`] for a parent an API restart left unbound: a replay re-verifies its
/// original's binding again (unless the original never got one), any other parent captures afresh.
pub(crate) async fn recovered_vector_parent_capture(
    state: AppState,
    parent: JobSnapshot,
) -> Result<Option<Value>, ApiError> {
    let original = parent
        .source_job_id
        .clone()
        .or_else(|| parent.duplicate_of_job_id.clone());
    let frozen = match original {
        Some(original_id) => {
            store_call(state.clone(), move |store, _timeout| {
                if store.model_verification_unfinished(&original_id)? {
                    return Ok(None);
                }
                store
                    .portable_model_binding(&original_id)?
                    .map(Some)
                    .ok_or_else(|| {
                        JobsStoreError::InvalidStatus(
                            "vector workflow has no frozen source binding".into(),
                        )
                    })
            })
            .await?
        }
        None => None,
    };
    vector_parent_capture(state, parent.payload, parent.requested_gpu, frozen).await
}

fn no_vector_workflow_binding() -> ApiError {
    ApiError::bad_request("The vector workflow has no complete portable model source binding.")
}

/// Whether `job` is the parent of a prompt-to-vector workflow.
pub(crate) fn is_vector_prompt_workflow_parent(job: &JobSnapshot) -> bool {
    vector_prompt_workflow(&job.payload).is_some()
}

/// Record the outcome of a vector workflow parent's background model-file verification: bind the
/// parent (it stays `pending_workflow` until its raster child finishes), or fail the workflow with
/// the verification error and cancel its raster child.
pub(crate) async fn finish_vector_parent_verification(
    state: &AppState,
    parent_id: &str,
    outcome: Result<Option<Value>, ApiError>,
) {
    let result = async {
        let parent = store_call(state.clone(), {
            let parent_id = parent_id.to_owned();
            move |store, _timeout| store.get_job(&parent_id)
        })
        .await?;
        let binding = outcome.and_then(|binding| binding.ok_or_else(no_vector_workflow_binding));
        let failure = match binding {
            Ok(binding) => {
                let bound = store_call(state.clone(), {
                    let parent_id = parent_id.to_owned();
                    move |store, _timeout| store.bind_pending_workflow_job(&parent_id, &binding)
                })
                .await;
                match bound {
                    Ok(transition) => {
                        if transition.changed {
                            publish(state, "job.updated", &public_job_snapshot(transition.job));
                        }
                        None
                    }
                    // The verified binding could not be recorded: fail the workflow rather than
                    // leave its parent waiting for a binding that never comes.
                    Err(error) => Some(format!(
                        "Could not record the verified model files: {}",
                        error.detail
                    )),
                }
            }
            Err(error) => Some(error.detail),
        };
        if let Some(detail) = failure {
            let terminal = terminate_vector_prompt_parent(
                state,
                &parent,
                JobStatus::Failed,
                "Model-file verification failed.",
                &detail,
            )
            .await?;
            if terminal.status == JobStatus::Failed {
                cascade_cancel_vector_prompt_workflow(state, &terminal).await?;
            }
        }
        Ok::<(), ApiError>(())
    }
    .await;
    if let Err(error) = result {
        tracing::error!(
            event = "vector_workflow_verification_record_failed",
            %parent_id,
            error = %error.detail,
            "could not record a vector workflow's background model-file verification"
        );
    }
}

pub(crate) async fn create_vector_prompt_workflow(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<VectorPromptWorkflowRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let job =
        create_vector_prompt_workflow_internal(state, payload, VectorWorkflowReplayRelation::Fresh)
            .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

fn vector_prompt_workflow(payload: &JsonObject) -> Option<&serde_json::Map<String, Value>> {
    payload
        .get("workflow")
        .and_then(Value::as_object)
        .filter(|workflow| {
            workflow.get("kind").and_then(Value::as_str) == Some(VECTOR_PROMPT_WORKFLOW_KIND)
        })
}

async fn cleanup_vector_prompt_intermediate(
    state: &AppState,
    parent: &JobSnapshot,
) -> Result<bool, ApiError> {
    let Some(workflow) = vector_prompt_workflow(&parent.payload) else {
        return Ok(false);
    };
    let Some(asset_id) = workflow
        .get("intermediateAssetId")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return Ok(false);
    };
    cleanup_named_vector_prompt_intermediate(state, parent, &asset_id).await
}

/// Cleanup by the asset id held by the coordinator, including the narrow race where the child
/// asset has been ownership-stamped but cancel wins before that id is attached to the parent row.
async fn cleanup_named_vector_prompt_intermediate(
    state: &AppState,
    parent: &JobSnapshot,
    asset_id: &str,
) -> Result<bool, ApiError> {
    let Some(project_id) = parent.project_id.clone() else {
        return Ok(false);
    };
    let Some(workflow_id) = vector_prompt_workflow(&parent.payload)
        .and_then(|workflow| workflow.get("id"))
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return Ok(false);
    };
    let parent_id = parent.id.clone();
    let asset_id = asset_id.to_owned();
    project_call(state.clone(), move |store| {
        store.purge_vector_workflow_intermediate(&project_id, &asset_id, &workflow_id, &parent_id)
    })
    .await
}

/// Cancel the ordinary raster child when its composed parent is canceled. Cleanup remains
/// ownership-checked and idempotent, so this is safe before, during, or after child publication.
pub(crate) async fn cascade_cancel_vector_prompt_workflow(
    state: &AppState,
    parent: &JobSnapshot,
) -> Result<(), ApiError> {
    let Some(workflow) = vector_prompt_workflow(&parent.payload) else {
        return Ok(());
    };
    if let Some(child_id) = workflow
        .get("childJobId")
        .and_then(Value::as_str)
        .map(str::to_owned)
    {
        let child = store_call(state.clone(), move |store, _timeout| {
            store.cancel_job(&child_id)
        })
        .await?;
        publish(state, "job.updated", &child);
    }
    let _ = cleanup_vector_prompt_intermediate(state, parent).await?;
    Ok(())
}

fn spawn_vector_prompt_workflow_coordinator(state: AppState, parent_id: String) {
    tokio::spawn(async move {
        if let Err(error) = run_vector_prompt_workflow_coordinator(&state, &parent_id).await {
            tracing::error!(
                event = "vector_prompt_workflow_coordinator_failed",
                %parent_id,
                error = %error.detail,
                "prompt-to-vector workflow coordinator stopped"
            );
        }
    });
}

/// Resume every disclosed workflow visible in the retained jobs window. Pending parents continue
/// their child watch; queued/active parents continue terminal cleanup; terminal failures get one
/// idempotent ownership-checked cleanup attempt.
pub(crate) fn spawn_vector_prompt_workflow_recovery(state: AppState) {
    tokio::spawn(async move {
        let jobs = match store_call(state.clone(), |store, _timeout| {
            store.list_vector_prompt_workflow_jobs_for_recovery()
        })
        .await
        {
            Ok(jobs) => jobs,
            Err(error) => {
                tracing::error!(event = "vector_workflow_recovery_scan_failed", error = %error.detail);
                return;
            }
        };
        for job in jobs {
            if vector_prompt_workflow(&job.payload).is_some() {
                spawn_vector_prompt_workflow_coordinator(state.clone(), job.id);
            }
        }
    });
}

async fn terminate_vector_prompt_parent(
    state: &AppState,
    parent: &JobSnapshot,
    status: JobStatus,
    message: &str,
    error: &str,
) -> Result<JobSnapshot, ApiError> {
    let transition = store_call(state.clone(), {
        let parent_id = parent.id.clone();
        let message = message.to_owned();
        let error = error.to_owned();
        move |store, _timeout| {
            store.terminate_pending_workflow_job(&parent_id, status, &message, Some(&error))
        }
    })
    .await?;
    if transition.changed {
        publish(state, "job.updated", &transition.job);
        request_queue_publish(state);
    }
    Ok(transition.job)
}

async fn prepare_vector_parent_from_intermediate(
    state: &AppState,
    parent: &JobSnapshot,
    child: &JobSnapshot,
    asset_id: &str,
) -> Result<JsonObject, ApiError> {
    let project_id = parent
        .project_id
        .clone()
        .ok_or_else(|| ApiError::internal("vector workflow parent has no project"))?;
    let workflow = vector_prompt_workflow(&parent.payload)
        .ok_or_else(|| ApiError::internal("vector workflow metadata is missing"))?;
    let workflow_id = workflow
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("vector workflow id is missing"))?
        .to_owned();
    let vector_stage = workflow_stage(&parent.payload, "vectorStage")?;
    let vector_model_id = vector_stage
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("vector workflow model is missing"))?
        .to_owned();
    let expected_revision = vector_stage
        .get("revision")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::internal("vector workflow revision is missing"))?
        .to_owned();
    let model = crate::models::find_model_by_id(state, vector_model_id.as_str())
        .await?
        .unwrap_or_else(|| json!({}));
    let actual_revision = authoritative_workflow_revision(&model)?;
    validate_workflow_revision("vector", &actual_revision, Some(&expected_revision))?;
    validate_vector_model_manifest(&vector_model_id, VectorMode::ImageToSvg, &model)?;
    validate_vector_model_availability(&vector_model_id, enqueue_backend(state), &model)?;
    validate_vector_source_asset(state.clone(), project_id.clone(), asset_id.to_owned()).await?;

    let child_id = child.id.clone();
    let marked = project_call(state.clone(), {
        let project_id = project_id.clone();
        let asset_id = asset_id.to_owned();
        let parent_id = parent.id.clone();
        let workflow_id = workflow_id.clone();
        move |store| {
            store.mark_vector_workflow_intermediate(
                &project_id,
                &asset_id,
                &workflow_id,
                &parent_id,
                &child_id,
            )
        }
    })
    .await?;
    if marked.get("type").and_then(Value::as_str) != Some("image") {
        return Err(ApiError::internal(
            "workflow intermediate changed type while being retained",
        ));
    }

    let mut resolved = parent.payload.clone();
    resolved.insert(
        "sourceAssetId".to_owned(),
        Value::String(asset_id.to_owned()),
    );
    resolved.insert("modelManifestEntry".to_owned(), model);
    let workflow = resolved
        .get_mut("workflow")
        .and_then(Value::as_object_mut)
        .expect("workflow object");
    workflow.insert(
        "intermediateAssetId".to_owned(),
        Value::String(asset_id.to_owned()),
    );
    workflow
        .get_mut("rasterStage")
        .and_then(Value::as_object_mut)
        .expect("raster stage")
        .insert("jobId".to_owned(), Value::String(child.id.clone()));
    Ok(resolved)
}

async fn run_vector_prompt_workflow_coordinator(
    state: &AppState,
    parent_id: &str,
) -> Result<(), ApiError> {
    let mut completed_without_asset_polls = 0u32;
    loop {
        let parent = store_call(state.clone(), {
            let parent_id = parent_id.to_owned();
            move |store, _timeout| store.get_job(&parent_id)
        })
        .await?;
        if vector_prompt_workflow(&parent.payload).is_none() {
            return Ok(());
        }
        if matches!(parent.status, JobStatus::Completed) {
            return Ok(());
        }
        if matches!(
            parent.status,
            JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
        ) {
            let _ = cleanup_vector_prompt_intermediate(state, &parent).await?;
            return Ok(());
        }
        if parent.status != JobStatus::PendingWorkflow {
            tokio::time::sleep(VECTOR_WORKFLOW_POLL_INTERVAL).await;
            continue;
        }
        let child_id = vector_prompt_workflow(&parent.payload)
            .and_then(|workflow| workflow.get("childJobId"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let Some(child_id) = child_id else {
            tokio::time::sleep(VECTOR_WORKFLOW_POLL_INTERVAL).await;
            continue;
        };
        let child = store_call(state.clone(), {
            let child_id = child_id.clone();
            move |store, _timeout| store.get_job(&child_id)
        })
        .await?;
        match child.status {
            JobStatus::Completed => {
                let asset_id = child
                    .result
                    .get("assetIds")
                    .and_then(Value::as_array)
                    .and_then(|ids| ids.first())
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let Some(asset_id) = asset_id else {
                    // Terminal progress is accepted before its durable asset side effect completes.
                    // Give that idempotent recovery handoff time to publish the child sidecar.
                    completed_without_asset_polls += 1;
                    if completed_without_asset_polls < 300 {
                        tokio::time::sleep(VECTOR_WORKFLOW_POLL_INTERVAL).await;
                        continue;
                    }
                    let terminal = terminate_vector_prompt_parent(
                        state,
                        &parent,
                        JobStatus::Failed,
                        "Raster stage completed without a publishable asset.",
                        "vector_workflow_raster_asset_missing",
                    )
                    .await?;
                    let _ = cleanup_vector_prompt_intermediate(state, &terminal).await?;
                    return Ok(());
                };
                // A parent whose model files are still verifying in the background (SW-7527)
                // dispatches once bound; a failed verification fails it (handled above).
                let bound = store_call(state.clone(), {
                    let parent_id = parent.id.clone();
                    move |store, _timeout| store.portable_model_binding(&parent_id)
                })
                .await?
                .is_some();
                if !bound {
                    tokio::time::sleep(VECTOR_WORKFLOW_POLL_INTERVAL).await;
                    continue;
                }
                match prepare_vector_parent_from_intermediate(state, &parent, &child, &asset_id)
                    .await
                {
                    Ok(payload) => {
                        let transition = store_call(state.clone(), {
                            let parent_id = parent.id.clone();
                            move |store, _timeout| {
                                store.promote_pending_workflow_job(&parent_id, payload)
                            }
                        })
                        .await?;
                        if transition.changed {
                            publish(state, "job.updated", &transition.job);
                            request_queue_publish(state);
                        } else {
                            let _ = cleanup_named_vector_prompt_intermediate(
                                state,
                                &transition.job,
                                &asset_id,
                            )
                            .await?;
                            return Ok(());
                        }
                    }
                    Err(error) => {
                        let terminal = terminate_vector_prompt_parent(
                            state,
                            &parent,
                            JobStatus::Failed,
                            "Vector stage became unavailable before dispatch.",
                            &error.detail,
                        )
                        .await?;
                        let _ = cleanup_vector_prompt_intermediate(state, &terminal).await?;
                        return Ok(());
                    }
                }
            }
            JobStatus::Failed | JobStatus::Interrupted => {
                let terminal = terminate_vector_prompt_parent(
                    state,
                    &parent,
                    JobStatus::Failed,
                    "Raster stage failed; vectorization was not dispatched.",
                    child
                        .error
                        .as_deref()
                        .unwrap_or("vector_workflow_raster_failed"),
                )
                .await?;
                let _ = cleanup_vector_prompt_intermediate(state, &terminal).await?;
                return Ok(());
            }
            JobStatus::Canceled => {
                let terminal = terminate_vector_prompt_parent(
                    state,
                    &parent,
                    JobStatus::Canceled,
                    "Raster stage was canceled; vectorization was not dispatched.",
                    "vector_workflow_raster_canceled",
                )
                .await?;
                let _ = cleanup_vector_prompt_intermediate(state, &terminal).await?;
                return Ok(());
            }
            _ => {}
        }
        tokio::time::sleep(VECTOR_WORKFLOW_POLL_INTERVAL).await;
    }
}

pub(crate) async fn replay_vector_prompt_workflow(
    state: AppState,
    job_id: &str,
    duplicate: bool,
    requested_gpu: Option<String>,
    has_payload_changes: bool,
) -> Result<Option<JobSnapshot>, ApiError> {
    let original = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await?;
    let Some(workflow) = vector_prompt_workflow(&original.payload) else {
        return Ok(None);
    };
    if has_payload_changes {
        let operation = if duplicate { "duplicate" } else { "retry" };
        return Err(ApiError::bad_request(format!(
            "Create-from-Prompt {operation} does not accept payloadChanges; replay the recorded two-stage recipe."
        )));
    }
    let raster = workflow
        .get("rasterStage")
        .ok_or_else(|| ApiError::internal("workflow raster stage is missing"))?;
    let vector = workflow
        .get("vectorStage")
        .ok_or_else(|| ApiError::internal("workflow vector stage is missing"))?;
    let request: VectorPromptWorkflowRequest = serde_json::from_value(json!({
        "projectId": original.project_id,
        "projectName": original.project_name,
        "prompt": raster.get("prompt"),
        "negativePrompt": raster.get("negativePrompt"),
        "rasterModel": raster.get("model"),
        "vectorModel": vector.get("model"),
        "seed": raster.get("seed"),
        "width": raster.get("width"),
        "height": raster.get("height"),
        "sampling": vector.get("sampling"),
        "detailBudget": vector.get("detailBudget"),
        "requestedGpu": requested_gpu.unwrap_or(original.requested_gpu.clone()),
        "expectedRasterRevision": raster.get("revision"),
        "expectedVectorRevision": vector.get("revision"),
    }))
    .map_err(|error| {
        ApiError::internal(format!("stored vector workflow cannot replay: {error}"))
    })?;
    let relation = if duplicate {
        VectorWorkflowReplayRelation::Duplicate {
            duplicate_of_job_id: &original.id,
        }
    } else {
        if original.attempts >= sceneworks_core::jobs_store::MAX_JOB_ATTEMPTS {
            return Err(ApiError::bad_request("Job retry limit reached."));
        }
        VectorWorkflowReplayRelation::Retry {
            source_job_id: &original.id,
            attempts: original.attempts + 1,
        }
    };
    create_vector_prompt_workflow_internal(state, request, relation)
        .await
        .map(Some)
}

/// Refuse every imported request shape that the selected backend cannot execute. The exact stamped
/// source shape and operation select one provider registration; family identity alone never admits
/// a request. Builtins retain their id-keyed routing and are out of this family gate.
pub(crate) fn validate_imported_submission(
    state: &AppState,
    model_id: &str,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    let Some(entry) = payload.get("modelManifestEntry").and_then(Value::as_object) else {
        return Ok(());
    };
    if entry.get("catalogScope").and_then(Value::as_str) == Some("builtin")
        || sceneworks_core::jobs_store::is_builtin_image_model(model_id)
    {
        return Ok(());
    }
    let route_options =
        sceneworks_core::resolved_options::RouteOptionFacts::from_payload_syntax(payload);
    let has_material_control =
        sceneworks_core::jobs_store::imported_control_intent_is_material_with_facts(&route_options);
    let poses_present = matches!(
        route_options.poses,
        sceneworks_core::resolved_options::RouteField::Valid(count) if count > 0
    );
    let phases_present = matches!(
        route_options.phases,
        sceneworks_core::resolved_options::RouteField::Valid(count) if count > 0
    );
    let backend = enqueue_backend(state);
    let candle_required = backend == "candle";
    let family = entry
        .get("family")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|family| !family.is_empty())
        .unwrap_or("unknown");
    if sceneworks_core::jobs_store::imported_image_request_provider_eligible(
        model_id, payload, backend,
    ) {
        return Ok(());
    }
    let feature = if has_material_control && !poses_present {
        "control image/mode without a supported Pose request"
    } else if poses_present {
        "strict-pose control"
    } else if phases_present {
        "multi-phase denoise"
    } else if payload.get("mode").and_then(Value::as_str) == Some("edit_image") {
        "image edit"
    } else if payload
        .get("loras")
        .and_then(Value::as_array)
        .is_some_and(|values| !values.is_empty())
    {
        "LoRA/LoKr adapters"
    } else {
        "requested generation shape"
    };
    let code = if candle_required {
        "candle_unsupported"
    } else if has_material_control {
        "imported_control_unsupported"
    } else {
        "imported_unsupported"
    };
    Err(ApiError::bad_request(format!(
        "{code}: imported {family} {feature} is not supported by the resolved {backend} provider \
         registration for this exact source and operation; the request was not queued"
    )))
}

pub(crate) async fn create_vqa_job(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<VqaJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    validate_vqa_job(&payload)?;
    let requested_gpu = payload.requested_gpu.clone();
    let project_id = Some(payload.project_id.clone());
    let project_name = payload.project_name.clone();
    let mut job_payload = to_json_object(&payload)?;
    job_payload.remove("requestedGpu");
    let job = create_generation_job(
        state,
        JobType::ImageVqa,
        project_id,
        project_name,
        job_payload,
        requested_gpu,
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

pub(crate) fn validate_vqa_job(payload: &VqaJobRequest) -> Result<(), ApiError> {
    sceneworks_core::request_validation::shape::validate_vqa_job(payload).map_err(ApiError::from)
}

pub(crate) async fn create_interleave_job(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<InterleaveJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    validate_interleave_job(&payload)?;
    let requested_gpu = payload.requested_gpu.clone();
    let project_id = Some(payload.project_id.clone());
    let project_name = payload.project_name.clone();
    let mut job_payload = to_json_object(&payload)?;
    job_payload.remove("requestedGpu");
    let job = create_generation_job(
        state,
        JobType::ImageInterleave,
        project_id,
        project_name,
        job_payload,
        requested_gpu,
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

pub(crate) fn validate_interleave_job(payload: &InterleaveJobRequest) -> Result<(), ApiError> {
    sceneworks_core::request_validation::shape::validate_interleave_job(payload)
        .map_err(ApiError::from)
}

/// Request-scoped, lazily-memoized snapshot of the model and LoRA catalogs (sc-8819,
/// F-017). A single preset-backed `POST /image/jobs` (or `/video/jobs`) fans out into
/// `recipe_preset_catalog`, `merge_preset_loras_into_payload`, and
/// `validate_job_lora_compatibility`, each of which formerly re-assembled
/// `model_catalog`/`lora_catalog` from scratch — re-running the per-model install-state
/// probes (recursive HF-cache walks, `model_is_installed`, `mlx_catalog_status`) 2–3×
/// over the whole catalog per submit. Threading one snapshot through those seams limits
/// each request to one model value and one LoRA value; the model value may require no
/// new filesystem probing when the process-shared generation is already warm.
///
/// The request-scoped layer still guarantees that preset expansion and LoRA validation
/// see identical values within one job-create. Its model value is sourced from the
/// process-shared, generation-keyed install-state cache (SC-14784), which coalesces cold
/// callers and is invalidated by model lifecycle completion, model deletion, and model
/// manifest writes. LoRAs remain memoized only per `(request, project_id)`.
#[derive(Default)]
pub(crate) struct JobCatalogSnapshot {
    models: tokio::sync::OnceCell<Vec<Value>>,
    loras_by_project: tokio::sync::Mutex<HashMap<Option<String>, Arc<Vec<Value>>>>,
}

impl JobCatalogSnapshot {
    /// The model catalog, fetched once per request and reused thereafter. The direct
    /// `model_catalog(state)` call may itself reuse the current process-shared generation.
    pub(crate) async fn models(&self, state: &AppState) -> Result<&[Value], ApiError> {
        let models = self
            .models
            .get_or_try_init(|| async { model_catalog(state).await })
            .await?;
        Ok(models.as_slice())
    }

    /// The LoRA catalog for `project_id`, built once per (request, project) and reused
    /// thereafter. Identical output to a direct `lora_catalog(state, project_id)` call.
    pub(crate) async fn loras(
        &self,
        state: &AppState,
        project_id: Option<&str>,
    ) -> Result<Arc<Vec<Value>>, ApiError> {
        let key = project_id.map(str::to_owned);
        let mut guard = self.loras_by_project.lock().await;
        if let Some(existing) = guard.get(&key) {
            return Ok(existing.clone());
        }
        let loras = Arc::new(lora_catalog(state, project_id).await?);
        guard.insert(key, loras.clone());
        Ok(loras)
    }
}

pub(crate) async fn apply_recipe_preset_to_image_payload(
    state: &AppState,
    payload: &ImageJobRequest,
    job_payload: &mut JsonObject,
    snapshot: &JobCatalogSnapshot,
) -> Result<(), ApiError> {
    let Some(preset_id) = payload.recipe_preset_id.as_deref() else {
        return Ok(());
    };
    if payload.project_id.is_empty() {
        return Err(ApiError::bad_request("projectId is required"));
    }
    let presets =
        recipe_preset_catalog_with(state, Some(&payload.project_id), Some(snapshot)).await?;
    let preset = presets
        .iter()
        .find(|item| item.get("id").and_then(Value::as_str) == Some(preset_id))
        .ok_or_else(|| ApiError::bad_request("Recipe preset not found"))?;

    // Submitting a job with a preset is the strong "used" signal, and the one place the
    // backend already sees the resolved preset id — stamp lastUsedAt now (sc-10520).
    stamp_recipe_preset_used(state, preset_id).await;

    let expanded_prompt = if payload.preset_prompt_resolved_client_side.unwrap_or(false) {
        // The studio already composed the full preset-stack prompt client-side; take it
        // verbatim so we don't double-fold this preset's prefix/suffix (epic 11949).
        payload.prompt.clone()
    } else {
        preset_prompt(&payload.prompt, preset)
    };
    job_payload.insert("prompt".to_owned(), Value::String(expanded_prompt));
    if payload.model == default_image_model() {
        if let Some(model) = preset
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            job_payload.insert("model".to_owned(), Value::String(model.to_owned()));
        }
    }
    // MOSS's model-specific controls survive headless preset expansion. Presence wins, including
    // explicit OFF; never inherit an enabled preset over a caller's deliberate ordinary request.
    if let Some(moss) = preset.get("defaults").and_then(|d| d.get("mossImage")) {
        let authored =
            sceneworks_core::resolved_options::AppearanceAuthoredInputs::from_payload_syntax(
                job_payload,
            );
        let advanced = job_payload
            .entry("advanced".to_owned())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| ApiError::bad_request("advanced must be an object"))?;
        if !authored.moss_image_present {
            advanced.insert("mossImage".to_owned(), moss.clone());
            if moss
                .get("acceleration")
                .and_then(Value::as_str)
                .is_some_and(|v| v != "off")
            {
                if let Some(steps) = preset
                    .get("defaults")
                    .and_then(|d| d.get("mossDmdSteps").or_else(|| d.get("steps")))
                {
                    advanced
                        .entry("steps".to_owned())
                        .or_insert_with(|| steps.clone());
                }
            }
        }
    }
    // SW-7106: a preset's MiniMax-H3-Image sampler survives headless expansion onto the preset's
    // own model. A caller's explicit block wins, and another model never inherits it.
    if let Some(sampler) = preset.get("defaults").and_then(|d| d.get("h3ImageSampler")) {
        let same_model = preset.get("model").and_then(Value::as_str)
            == job_payload.get("model").and_then(Value::as_str);
        if same_model {
            let advanced = job_payload
                .entry("advanced".to_owned())
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .ok_or_else(|| ApiError::bad_request("advanced must be an object"))?;
            advanced
                .entry(sceneworks_core::image_sampling_controls::H3_IMAGE_SAMPLER_KEY.to_owned())
                .or_insert_with(|| sampler.clone());
        }
    }
    // Studio/replay seed the form themselves, so omission preserves explicit guidance-off choices.
    // Headless requests inherit a model-scoped attention-guidance block only when absent.
    if !payload.preset_loras_resolved_client_side.unwrap_or(false) {
        use sceneworks_core::options::nag::{validate_standalone_nag_value, NAG_KEY};
        let same_model = preset.get("model").and_then(Value::as_str)
            == job_payload.get("model").and_then(Value::as_str);
        if let Some(defaults) = preset.get("defaults").filter(|_| same_model) {
            for key in ["pag", NAG_KEY] {
                let Some(value) = defaults.get(key).filter(|v| !v.is_null()) else {
                    continue;
                };
                let advanced = job_payload
                    .entry("advanced".to_owned())
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .ok_or_else(|| ApiError::bad_request("advanced must be an object"))?;
                let effective = advanced
                    .entry(key.to_owned())
                    .or_insert_with(|| value.clone());
                if key != NAG_KEY {
                    continue;
                }
                let Some(guidance) = defaults.get("guidanceScale").filter(|v| !v.is_null()) else {
                    continue;
                };
                // The saved scale belongs to the active NAG preset. An active NAG override can
                // keep that scale, while explicit guidance (including null) or NAG off wins.
                let active = |value: &Value| {
                    validate_standalone_nag_value(value).is_ok_and(|nag| nag.is_active())
                };
                if active(value) && active(effective) {
                    advanced
                        .entry("guidanceScale".to_owned())
                        .or_insert_with(|| guidance.clone());
                }
            }
        }
    }
    // Render defaults (count/resolution/negativePrompt) are intentionally NOT
    // applied here — the studio seeds those into the form from the preset and the
    // user can override them, so the submitted values are authoritative.
    job_payload.insert(
        "stylePreset".to_owned(),
        Value::String(preset_id.to_owned()),
    );
    merge_preset_loras_into_payload(
        state,
        &payload.project_id,
        preset_id,
        preset,
        job_payload,
        Some(snapshot),
        payload.preset_loras_resolved_client_side.unwrap_or(false),
    )
    .await
}

/// Prepend a preset's declared LoRAs to whatever LoRAs the client already sent,
/// skipping ids that are already present. Records ids the catalog can't resolve
/// under advanced.presetMissingLoras and stamps advanced.recipePresetId. Shared
/// by the image and video job paths so preset-LoRA semantics stay identical.
///
/// When `client_resolved` is set (the web studio seeds a selected preset's LoRAs
/// straight into `loras` and sends presetLorasResolvedClientSide), the client is
/// authoritative for the preset's LoRAs — including weight edits and removals — so
/// the merge is skipped and `loras` is left exactly as sent; only the advanced
/// recipePresetId stamp is applied. Headless/API clients that send only
/// recipePresetId leave the flag unset and get the server-side merge.
pub(crate) async fn merge_preset_loras_into_payload(
    state: &AppState,
    project_id: &str,
    preset_id: &str,
    preset: &Value,
    job_payload: &mut JsonObject,
    snapshot: Option<&JobCatalogSnapshot>,
    client_resolved: bool,
) -> Result<(), ApiError> {
    // Stamp the resolved preset id onto advanced regardless of who owns the LoRAs.
    let advanced = job_payload
        .entry("advanced".to_owned())
        .or_insert_with(|| Value::Object(JsonObject::new()));
    if !advanced.is_object() {
        *advanced = Value::Object(JsonObject::new());
    }
    let advanced = advanced
        .as_object_mut()
        .ok_or_else(|| ApiError::internal("advanced payload must be an object"))?;
    advanced.insert(
        "recipePresetId".to_owned(),
        Value::String(preset_id.to_owned()),
    );
    advanced.remove("recipePresetName");
    advanced.remove("recipePresetPrompt");

    // Client owns the preset LoRAs — leave `loras` untouched. There's no server-resolved
    // "missing" set in this path (the studio only seeds LoRAs it can actually apply), so
    // clear any stale marker and return.
    if client_resolved {
        advanced.remove("presetMissingLoras");
        return Ok(());
    }

    // Reuse the request-scoped LoRA catalog snapshot when threaded (sc-8819), else build
    // fresh. Both paths see identical catalog contents.
    let loras = match snapshot {
        Some(snapshot) => snapshot.loras(state, Some(project_id)).await?,
        None => Arc::new(lora_catalog(state, Some(project_id)).await?),
    };
    let existing_lora_ids = job_payload
        .get("loras")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("id").and_then(Value::as_str).map(str::to_owned))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut seen_lora_ids = existing_lora_ids;
    let mut preset_loras = Vec::new();
    let mut missing_lora_ids = Vec::new();
    for preset_lora in recipe_preset_loras(preset) {
        let Some(lora_id) = preset_lora_id(&preset_lora) else {
            continue;
        };
        let Some(lora) = loras
            .iter()
            .find(|item| item.get("id").and_then(Value::as_str) == Some(lora_id))
        else {
            missing_lora_ids.push(Value::String(lora_id.to_owned()));
            continue;
        };
        if seen_lora_ids.iter().any(|seen_id| seen_id == lora_id) {
            continue;
        }
        preset_loras.push(serialize_preset_lora(lora, &preset_lora, lora_id));
        seen_lora_ids.push(lora_id.to_owned());
    }

    // Re-borrow advanced (the stamp borrow above has ended) to record any unresolved ids.
    let advanced = job_payload
        .get_mut("advanced")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| ApiError::internal("advanced payload must be an object"))?;
    if missing_lora_ids.is_empty() {
        advanced.remove("presetMissingLoras");
    } else {
        advanced.insert(
            "presetMissingLoras".to_owned(),
            Value::Array(missing_lora_ids),
        );
    }

    let user_loras = job_payload
        .remove("loras")
        .and_then(|value| value.as_array().cloned())
        .unwrap_or_default();
    preset_loras.extend(user_loras);
    job_payload.insert("loras".to_owned(), Value::Array(preset_loras));
    Ok(())
}

pub(crate) fn parse_recipe_preset_resolution(value: &str) -> Result<(u32, u32), ApiError> {
    let Some((width, height)) = value.split_once('x') else {
        return Err(ApiError::bad_request(
            "Recipe preset resolution must use WIDTHxHEIGHT",
        ));
    };
    let width = width
        .parse::<u32>()
        .map_err(|_| ApiError::bad_request("Recipe preset width must be a number"))?;
    let height = height
        .parse::<u32>()
        .map_err(|_| ApiError::bad_request("Recipe preset height must be a number"))?;
    Ok((width, height))
}

/// Server-side expansion of a video job's recipe preset, mirroring
/// apply_recipe_preset_to_image_payload: the client sends the raw prompt plus
/// recipePresetId and the server folds in the preset's prompt prefix/suffix,
/// model, and LoRAs. Render defaults (duration/fps/resolution/quality/
/// negativePrompt) are intentionally NOT applied here — the studio seeds those
/// into the form from the preset and the user can override them, so the
/// submitted values are authoritative.
pub(crate) async fn apply_recipe_preset_to_video_payload(
    state: &AppState,
    payload: &VideoJobRequest,
    job_payload: &mut JsonObject,
    snapshot: &JobCatalogSnapshot,
) -> Result<(), ApiError> {
    let Some(preset_id) = payload.recipe_preset_id.as_deref() else {
        return Ok(());
    };
    if payload.project_id.is_empty() {
        return Err(ApiError::bad_request("projectId is required"));
    }
    let presets =
        recipe_preset_catalog_with(state, Some(&payload.project_id), Some(snapshot)).await?;
    let preset = presets
        .iter()
        .find(|item| item.get("id").and_then(Value::as_str) == Some(preset_id))
        .ok_or_else(|| ApiError::bad_request("Recipe preset not found"))?;

    // Submitting a job with a preset is the strong "used" signal, and the one place the
    // backend already sees the resolved preset id — stamp lastUsedAt now (sc-10520).
    stamp_recipe_preset_used(state, preset_id).await;

    let expanded_prompt = if payload.preset_prompt_resolved_client_side.unwrap_or(false) {
        // The studio already composed the full preset-stack prompt client-side; take it
        // verbatim so we don't double-fold this preset's prefix/suffix (epic 11949).
        payload.prompt.clone()
    } else {
        preset_prompt(&payload.prompt, preset)
    };
    job_payload.insert("prompt".to_owned(), Value::String(expanded_prompt));
    if payload.model == default_video_model() {
        if let Some(model) = preset
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            job_payload.insert("model".to_owned(), Value::String(model.to_owned()));
        }
    }
    merge_preset_loras_into_payload(
        state,
        &payload.project_id,
        preset_id,
        preset,
        job_payload,
        Some(snapshot),
        payload.preset_loras_resolved_client_side.unwrap_or(false),
    )
    .await
}

/// Validate and normalize the LTX-2.5-only generation controls before enqueue.
///
/// Returns whether auto-duration remains active. When a caller also supplied `duration`, the
/// explicit value wins by removing the predictor keys from the enqueued payload; the worker keeps
/// the same precedence as a replay/backstop. No other video family may carry these keys because
/// accepting a visible-but-inert control is worse than refusing it at submission.
fn normalize_ltx25_generation_controls(
    model_id: &str,
    job_payload: &mut JsonObject,
    model_manifest_entry: &Value,
) -> Result<bool, ApiError> {
    sceneworks_core::video_request::normalize_ltx25_generation_controls(
        model_id,
        job_payload,
        model_manifest_entry,
    )
    .map_err(ApiError::from)
}

#[cfg(test)]
mod ltx25_generation_control_tests {
    use super::*;

    fn entry() -> Value {
        json!({
            "id": "ltx_2_5",
            "limits": { "hardMinDuration": 1, "hardMaxDuration": 15 }
        })
    }

    fn payload(value: Value) -> JsonObject {
        value.as_object().cloned().expect("payload object")
    }

    #[test]
    fn auto_duration_omits_duration_but_explicit_duration_wins() {
        let mut automatic = payload(json!({
            "advanced": {
                "autoDuration": true,
                "autoDurationMinSeconds": 2,
                "autoDurationMaxSeconds": 12
            }
        }));
        assert!(
            normalize_ltx25_generation_controls("ltx_2_5", &mut automatic, &entry())
                .expect("valid auto-duration")
        );
        assert!(!automatic.contains_key("duration"));

        let mut explicit = payload(json!({
            "duration": 7,
            "advanced": {
                "autoDuration": true,
                "autoDurationMinSeconds": "ignored because duration wins",
                "autoDurationMaxSeconds": -1,
                "vaeDecoder": "diffusion",
                "temporalUpsampleRounds": 2
            }
        }));
        assert!(
            !normalize_ltx25_generation_controls("ltx_2_5", &mut explicit, &entry())
                .expect("explicit duration wins")
        );
        let advanced = explicit["advanced"].as_object().unwrap();
        assert!(!advanced.contains_key("autoDuration"));
        assert!(!advanced.contains_key("autoDurationMinSeconds"));
        assert!(!advanced.contains_key("autoDurationMaxSeconds"));
        assert_eq!(advanced["vaeDecoder"], "diffusion");
        assert_eq!(advanced["temporalUpsampleRounds"], 2);
    }

    #[test]
    fn ltx25_controls_reject_dead_or_out_of_contract_requests() {
        let mut wrong_model = payload(json!({
            "advanced": { "vaeDecoder": "diffusion" }
        }));
        assert!(normalize_ltx25_generation_controls(
            "ltx_2_3",
            &mut wrong_model,
            &json!({ "id": "ltx_2_3" })
        )
        .is_err());

        let mut too_long = payload(json!({
            "advanced": {
                "autoDuration": true,
                "autoDurationMinSeconds": 2,
                "autoDurationMaxSeconds": 20
            }
        }));
        assert!(normalize_ltx25_generation_controls("ltx_2_5", &mut too_long, &entry()).is_err());

        let mut bad_rounds = payload(json!({
            "advanced": { "temporalUpsampleRounds": 3 }
        }));
        assert!(normalize_ltx25_generation_controls("ltx_2_5", &mut bad_rounds, &entry()).is_err());

        let mut dead_guidance = payload(json!({
            "advanced": { "transformerVariant": "dev", "guidanceScale": 4.2 }
        }));
        assert!(
            normalize_ltx25_generation_controls("ltx_2_5", &mut dead_guidance, &entry()).is_err()
        );
    }

    /// The legacy LTX guider knobs are as inert on 2.5 as `guidanceScale` — nothing in the worker
    /// reads any of them on the 2.5 arm — so accepting them would leave the studio showing a
    /// control that silently does nothing, the exact outcome this routine exists to prevent.
    #[test]
    fn ltx25_refuses_the_legacy_guider_keys_the_way_it_refuses_guidance_scale() {
        for key in [
            "guidanceScale",
            "videoCfgGuidanceScale",
            "videoStgGuidanceScale",
            "videoRescaleScale",
        ] {
            let mut inert = payload(json!({ "advanced": { key: 4.2 } }));
            let error = normalize_ltx25_generation_controls("ltx_2_5", &mut inert, &entry())
                .expect_err("an inert guider knob must be refused, not accepted");
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert!(
                error.detail.contains(key),
                "{key} refusal should name the key: {}",
                error.detail
            );
        }
    }

    /// `transformerVariant` is read only on the 2.5 arm, so it is a 2.5-only control: refused
    /// elsewhere (like `vaeDecoder`) and accepted here.
    #[test]
    fn transformer_variant_is_an_ltx25_only_control() {
        let mut wrong_model = payload(json!({
            "advanced": { "transformerVariant": "dev" }
        }));
        assert!(normalize_ltx25_generation_controls(
            "ltx_2_3",
            &mut wrong_model,
            &json!({ "id": "ltx_2_3" })
        )
        .is_err());

        let mut on_25 = payload(json!({
            "advanced": { "transformerVariant": "dev" }
        }));
        assert!(
            !normalize_ltx25_generation_controls("ltx_2_5", &mut on_25, &entry())
                .expect("2.5 accepts its own transformer variant")
        );
        assert_eq!(on_25["advanced"]["transformerVariant"], "dev");
    }
}

pub(crate) async fn create_video_job(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<VideoJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    validate_video_job(&payload)?;
    // The mode → job-type mapping lives in core (sc-19570) because the UI-gating probes must build
    // the SAME pair this route enqueues before asking the claim predicates about it. Two copies
    // would let the oracle answer about a job type that is never created.
    let job_type = video_job_type_for_mode(payload.mode.as_str());
    let requested_gpu = payload.requested_gpu.clone();
    let project_id = Some(payload.project_id.clone());
    let project_name = payload.project_name.clone();
    let mut job_payload = to_json_object(&payload)?;
    job_payload.remove("requestedGpu");
    if payload.recipe_preset_id.is_none() {
        job_payload.remove("recipePresetId");
    }
    // One request-scoped catalog snapshot threaded through preset expansion + LoRA
    // validation so the per-model/per-LoRA filesystem install-state probes run once per
    // job-create instead of 2–3× (sc-8819, F-017).
    let catalogs = JobCatalogSnapshot::default();
    apply_recipe_preset_to_video_payload(&state, &payload, &mut job_payload, &catalogs).await?;
    if let Some(selection) = payload.appearance.as_ref() {
        crate::styles::apply_appearance_to_payload(
            &state,
            &payload.model,
            selection,
            None,
            payload.preset_prompt_resolved_client_side.unwrap_or(false),
            &mut job_payload,
        )
        .await?;
    }

    let prompt_loras = crate::loras::prompt_directives::take_from_payload(&mut job_payload);

    // Resolve the model manifest entry here so the GPU worker never re-parses
    // builtin/user.models.jsonc itself — Rust owns manifest parsing/merging
    // (story 1653). An unknown model resolves to {}, matching the worker's
    // existing fallback to the model's default repo.
    //
    // Keyed off the POST-preset job_payload["model"], NOT the DTO's payload.model:
    // apply_recipe_preset_to_video_payload above may have replaced the model with the
    // preset's own when the caller omitted one, which leaves payload.model stale (sc-12300).
    // Resolving from the stale id enqueued the overridden model id alongside the DEFAULT
    // model's entry — wrong repo/paths/quant, and wrong `limits`, which normalized_dimensions
    // honors for the dimension floor (sc-11993). Mirrors how validate_job_lora_compatibility_with
    // below already reads the model from job_payload.
    let model_id = job_payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(payload.model.as_str())
        .to_owned();
    let model_manifest_entry = resolve_model_manifest_entry(&state, &model_id).await?;
    ensure_expected_imported_model_reference(&state, &job_payload, &model_manifest_entry)?;
    // Do not advertise or enqueue the paired source layout until the pinned inference descriptor
    // records it. The worker implementation is deliberately source-ready ahead of that pin, but a
    // direct API client must not be able to send additional references to an older engine that
    // cannot consume them. The catalog flag is absent today and will be set only with the paired
    // descriptor/pin evidence.
    if let Some(entry) = model_manifest_entry.as_object() {
        sceneworks_core::source_precision::canonicalize_for_entry(&mut job_payload, entry, None)?;
        sceneworks_core::request_validation::validate("video", &job_payload, entry)
            .map_err(ApiError::from)?;
    }
    admit_lossy_attention_enqueue(&state, &job_type, &job_payload)?;
    let auto_duration_active =
        normalize_ltx25_generation_controls(&model_id, &mut job_payload, &model_manifest_entry)?;
    validate_video_reference_asset_ids_payload(&job_payload, &model_manifest_entry)?;
    validate_selected_decoder_for_manifest(
        enqueue_backend(&state),
        &job_payload,
        &model_manifest_entry,
    )?;
    ensure_video_model_available_on_platform(
        &model_id,
        &model_manifest_entry,
        video_job_platform(&state),
    )?;
    // The model's declared `limits.hardMaxDuration`, enforced at enqueue (sc-12297). It had ten
    // declarations and zero readers, so `validate_video_job`'s blanket `1..=30` was the ONLY
    // ceiling: a raw API/MCP/preset-replay caller could ask mochi_1 (cap 5) for 30s @ 30fps, and
    // the resulting 901 frames clear the engine's own `frames % 6 == 1` check — nothing downstream
    // says no. Rejected, never clamped: silently rendering 5s of a 30s request is the same
    // silent-coercion class as the 848→832 rewrite (sc-11993/sc-12294).
    //
    // It lives HERE, not in `validate_video_job`, because this is the first point that holds BOTH
    // halves of the decision: the resolved manifest entry (the cap) and the post-preset `model_id`
    // (whose cap). Reading either from the DTO is precisely sc-12300 — a preset may have replaced
    // the model, leaving `payload.model` stale, which would gate against the DEFAULT model's cap.
    // Duration comes off `job_payload` for the same reason: gate the value actually enqueued.
    // (Presets deliberately do not patch duration today — see `apply_recipe_preset_to_video_payload`
    // — so this reads the DTO's value; it just stops being a latent bug if that ever changes.)
    //
    // The duration is RESOLVED against the model's declared `defaults.duration` first, for the same
    // reason the fps menu is below — and sc-12297 shipped without it, which is the bug sc-12400
    // fixes. The DTO blanket was 6.0, serialized unconditionally, and 6.0 is past the cap of 7 of
    // the 10 shipped video models: a payload that named NO duration was rejected for "asking for
    // 6s", a value the caller never set, with a lever ("shorten the clip") for a field they never
    // touched. Enforcing a manifest constraint requires the layer's own default to be
    // manifest-aware first, or the gate refuses a payload this route constructed itself.
    if !auto_duration_active {
        if let Some(entry) = model_manifest_entry.as_object() {
            let duration = resolve_duration(job_payload.get("duration"), entry);
            if let Some(message) = duration_limit_error(&model_id, duration, entry) {
                return Err(ApiError::bad_request(message));
            }
            // Write back ONLY the resolved default. A duration the caller named is already in the
            // payload verbatim — `validate_video_job` bounded it to 1..=30, so it needs no clamp — and
            // rewriting it would flatten its JSON shape: `duration` is a `ContractNumber`
            // (= `serde_json::Number`), which carries int-vs-float across the wire, so a caller's `10`
            // must not become `10.0`.
            if !job_payload.contains_key("duration") {
                job_payload.insert("duration".to_owned(), contract_number(duration));
            }
        }
    }
    // The portable validator above checks Veda using the selected H3 recipe. The worker
    // resolves the same bound wire against its final step schedule before model load.
    // The model's declared `limits.hardMinSteps` AND `limits.steps`, enforced at enqueue (sc-19426,
    // sc-19502 — one call, because `steps_limit_error` owns both). A FOURTH axis: the
    // three gates around it bound how long the clip is and how much conditioning media it carries,
    // never how it is SAMPLED — so a MiniMax-H3 request at exactly its 5.1667s floor and its one
    // advertised 24 fps, with no references at all, clears every one of them carrying
    // `advanced.steps = 1` — a single Euler jump from pure noise, which is not a fast draft. Until
    // this key existed the constraint could only be written as a manifest comment, and a comment
    // enforces nothing.
    //
    // The unit is MODEL EVALUATIONS everywhere on this seam — `advanced.steps`, `defaults.steps`,
    // `limits.hardMinSteps`, `limits.steps`, and each turbo adapter's declared `sampling.steps`. The
    // MiniMax-H3 engine appends its own terminal sigma grid point (`evaluations + 1`), so no ±1 is
    // applied on this side of the boundary (sc-18726). A gate that read grid points while the worker
    // passed evaluations would be off by one on every model in the family.
    //
    // Rejected, never clamped, for the duration cap's reason: raising the step count for the caller
    // doubles the compute they asked for with no error and no signal.
    //
    // sc-19502 widened this from a floor to also cover an EXACT menu, and the same call site serves
    // both. LTX-2.3 is distilled — 8 baked sigma waypoints, no other renderable count — so an
    // `advanced.steps = 30` request used to 400 late from the candle engine and, on mlx, be accepted
    // and silently rendered at 8 anyway. Both lanes now refuse it, and this gate refuses it here
    // first, before the job is dispatched.
    //
    // Same placement rationale as the three gates above — keyed off the post-preset `model_id` and
    // the resolved entry, with the count read off `job_payload` so the gate judges the value
    // actually enqueued. Unlike duration and fps there is no write-back and no resolved default:
    // `advanced` is a verbatim passthrough map, so an omitted `steps` means the engine picks, which
    // is not a value this gate may invent (see `requested_steps`).
    if let Some(entry) = model_manifest_entry.as_object() {
        if let Some(steps) = job_payload
            .get("advanced")
            .and_then(Value::as_object)
            .and_then(requested_steps)
        {
            if let Some(message) = steps_limit_error(&model_id, steps, entry) {
                return Err(ApiError::bad_request(message));
            }
        }
    }
    // The model's declared `defaults.fps` + `limits.fps`, the other half of `frames = duration ×
    // fps` (sc-12347). The cap above closes the *duration* axis only: a legally-5s mochi_1 request
    // (cap 5 ✓) at 60 fps is 301 frames — double the shipped default's 151 — and `301 % 6 == 1`
    // clears the engine's own check, so nothing downstream refuses it.
    //
    // Resolving the omission is what makes the menu enforceable, not a separate nicety. The DTO
    // used to default fps to a blanket 25, which is off-menu for 7 of the 10 shipped video models,
    // so gating alone would 400 a payload this route constructed itself — and the MCP server omits
    // `fps` whenever its caller does, making that the likeliest non-UI call shape. It was already
    // silently wrong: `generate_video(model = "mochi_1", duration = 5)` rendered at 25 fps, not
    // mochi's declared 30, playing a 30 fps motion prior 20% slow. The web never had this bug —
    // `VideoStudio.jsx:223` reads `defaults.fps` — so this is the API converging on the UI.
    //
    // Same placement rationale as the duration cap: keyed off the post-preset `model_id` and the
    // resolved entry (reading either from the DTO is sc-12300). The RESOLVED rate is written back so
    // the enqueued payload records what was actually rendered — the worker re-resolves identically
    // from the same entry, but a recipe replay reads this row.
    // The model's declared reference-media caps (sc-17160) — `limits.maxReferenceAssets` /
    // `maxSourceClipAssets` / `maxReferenceAudioAssets` / `maxCombinedReferenceAssets`. This is the
    // BINDING half of the caps; `validate_video_job`'s three constants are only the payload-sanity
    // outer bound, for the same reason `1..=30` is for duration — that gate runs before the model is
    // known, and a recipe preset can still replace it (sc-12300).
    //
    // It is what makes raising the image blanket 8 -> 9 for MiniMax-H3 safe for every OTHER video
    // model: `reference_caps` defaults to 8 images / 8 clips / 0 audio / no combined ceiling, so a
    // family that declares nothing behaves byte-for-byte as it did before this key had a reader — a
    // 9th reference to bernini is still refused, just here instead of one layer up. A per-family cap
    // rather than a global bump, which is what the "raising a shared constant affects every video
    // model" warning on the story asks for.
    //
    // Same placement rationale as the duration and fps caps above: keyed off the post-preset
    // `model_id` and the resolved entry. The counts come off the DTO, not `job_payload`, because no
    // preset patches the id lists — they are the caller's media, verbatim.
    if let Some(entry) = model_manifest_entry.as_object() {
        if let Some(message) = reference_limit_error(
            &model_id,
            payload.reference_asset_ids.len(),
            payload.source_clip_asset_ids.len(),
            payload.reference_audio_asset_ids.len(),
            entry,
        ) {
            return Err(ApiError::bad_request(message));
        }
        // RefMods follow the resolved model's declared cap, including imported H3 checkpoints.
        if let Some(message) = sceneworks_core::refmod::ref_mod_limit_error(
            &model_id,
            payload.ref_mod_ids.len(),
            entry,
        ) {
            return Err(ApiError::bad_request(message));
        }
    }
    // SW-6056: every selected RefMod must be in the catalog and its file must pass the engine's
    // artifact validation before anything is queued. SW-6062: the lock is held until this job is
    // queued, so no RefMod it pins is replaced or deleted in between.
    let _refmod_lock = crate::refmods::lock_ref_mods_for_render(&job_payload).await;
    crate::refmods::validate_video_ref_mods(&state, &mut job_payload).await?;
    if let Some(entry) = model_manifest_entry.as_object() {
        let fps = resolve_fps(job_payload.get("fps"), entry);
        if let Some(message) = fps_limit_error(&model_id, fps, entry) {
            return Err(ApiError::bad_request(message));
        }
        job_payload.insert("fps".to_owned(), Value::from(fps));

        // The model's declared `defaults.resolution` — the third dead `defaults.*` key, and the one
        // with no error surface: dimensions COERCE rather than reject, so this was silent by
        // construction. The blanket 768×512 is not in `limits.resolutions` for 8 of the 10 shipped
        // video models, so an MCP `generate_video(model = "mochi_1", prompt = …)` naming no size
        // rendered at 768×512 — a geometry mochi was never trained on — while the web rendered its
        // declared 848×480 from the identical request (`VideoStudio.jsx:234`). Same convergence as
        // fps and duration: the API adopts what the manifest and the dropdown already say.
        //
        // Written back per side only when the caller named none, so a caller's own size is untouched
        // and each side still falls back independently. The stride/area normalization stays in
        // core's `normalized_dimensions` — this records the RESOLVED request, not the final
        // geometry, exactly as it did when the blanket lived in the DTO.
        let (default_width, default_height) = default_resolution(entry).unwrap_or((768, 512));
        if !job_payload.contains_key("width") {
            job_payload.insert("width".to_owned(), Value::from(default_width));
        }
        if !job_payload.contains_key("height") {
            job_payload.insert("height".to_owned(), Value::from(default_height));
        }
    }
    validate_minimax_h3_continuation_aspect(&state, &payload.project_id, &model_id, &job_payload)
        .await?;
    job_payload.insert("modelManifestEntry".to_owned(), model_manifest_entry);
    // sc-26691. A fresh request takes the engine's own `match` when it names no resize mode, and
    // the persisted job SAYS so: the only job payload that may then lack the key is one written
    // before it existed, which is how a replay recognises a `diffusers`-rendered record. Stamped
    // after the manifest entry lands so an imported H3 checkpoint (no `minimax_h3` id prefix) is
    // recognised by its resolved family.
    sceneworks_core::video_request::stamp_reference_image_resize_mode(
        &mut job_payload,
        sceneworks_core::video_request::REFERENCE_IMAGE_RESIZE_MODE_DEFAULT,
    )
    .map_err(ApiError::bad_request)?;
    validate_job_lora_compatibility_with(
        &state,
        Some(&payload.project_id),
        &mut job_payload,
        false,
        Some(&catalogs),
        Some(prompt_loras),
    )
    .await?;
    // **THE NO-LANE GATE (sc-19504).** Last, on the payload actually about to be enqueued, so it
    // judges the post-preset model + the resolved geometry rather than the DTO (sc-12300) — and
    // after the LoRA validation, because a rejected adapter is a better error than "no backend".
    //
    // Every gate above this one asks "is this request well-formed?". This one asks the different
    // question that GH #2074, sc-15328 and sc-19504 all turned on: **will anything ever run it?**
    // A video job no lane claims is not rejected and not failed — it sits `queued` /
    // "Waiting for an available worker." forever, next to an idle worker, with no error and no
    // terminal state. `wan_2_2_i2v_14b` + `first_last_frame` was exactly that: admitted by the
    // `VIDEO_JOB_MODES` allow-list, advertised by the manifest, offered as a Video Studio tab
    // off-Mac, and claimable by neither the MLX engine (the I2V-A14B descriptor declares
    // `conditioning: [Reference]` — no `Keyframe`) nor the candle i2v gate (which requires
    // `mode == "image_to_video"`). Withdrawing the capability stops the TAB; only this stops the
    // HANG, because `VIDEO_JOB_MODES` is global and an MCP / raw-REST / recipe-replay caller can
    // still name any admitted mode against any model.
    //
    // Derived from the real claim predicates `worker_supports_job` consults, never a restated list,
    // so a routing change moves this gate with it — see
    // `video_request_is_claimable_by_any_lane`, which also documents why this is neither a
    // capability gate nor a platform gate.
    if !video_request_is_claimable_by_any_lane(&job_type, &job_payload) {
        let mode = job_payload
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or(payload.mode.as_str());
        return Err(ApiError::bad_request(format!(
            "{model_id} cannot render the \"{mode}\" mode — no backend implements it, so this job \
             would wait for a worker that will never claim it. Choose a mode this model lists in \
             its capabilities, or a model that supports this one."
        )));
    }
    // **THE PLATFORM HALF OF THE SAME DEFECT IS NOT DECIDED HERE (sc-19570).** The gate above is
    // platform-independent and stays that way, so it admits a request some OTHER host's lane would
    // claim — `ltx_2_3` + `image_to_video`, `wan_2_2` + `first_last_frame` and the rest of the
    // measured MLX-only set. Off-Mac nothing can claim those, and the job used to hang forever.
    //
    // sc-19570 first refused them right here with a `400`, which made `POST /api/v1/video/jobs`
    // answer differently on Windows than on macOS for byte-identical bodies. That was ruled out:
    // **an HTTP contract is not platform-dependent.** The status code, response shape and error
    // envelope are the same on every host; what a given machine can actually RENDER is an execution
    // outcome, and it is reported as one.
    //
    // So the platform verdict moved into the job lifecycle —
    // `JobsStore::fail_platform_unreachable_jobs`, run below and again on every claim — and the job
    // reaches a terminal `failed` with a `platform_unreachable:` reason instead of sitting queued.
    // Nothing about the two gates' ORDER or wording is coupled: this one still 400s a mode no lane
    // serves anywhere, on every platform alike.
    let job = create_generation_job(
        state.clone(),
        job_type,
        project_id,
        project_name,
        job_payload,
        requested_gpu,
    )
    .await?;
    // Terminate an unreachable job NOW rather than leaving it for the claim-time sweep. The sweep
    // runs when a worker polls, and the deployments that most need this answer are exactly the ones
    // where no worker ever will (an API-only container, a Windows host whose GPU worker is not
    // installed). Waiting for a poll would reintroduce the hang this story exists to remove, so the
    // response the caller already holds carries the terminal state.
    let job = fail_job_if_platform_unreachable(&state, job).await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

pub(crate) fn video_job_platform(_state: &AppState) -> &'static str {
    #[cfg(test)]
    if let Some(platform) = *_state.test_hooks.video_platform_override.lock() {
        return platform;
    }
    std::env::consts::OS
}

pub(crate) fn ensure_video_model_available_on_platform(
    model_id: &str,
    model_manifest_entry: &Value,
    platform: &str,
) -> Result<(), ApiError> {
    if crate::models::video_model_withdrawn_on_platform(model_id, model_manifest_entry, platform) {
        return Err(ApiError::bad_request(format!(
            "Model {model_id} is available only on macOS and cannot create video jobs on {platform}."
        )));
    }
    Ok(())
}

/// Run the sc-19570 platform-reachability sweep and return `job` as it now stands: unchanged on a
/// Mac and for any pair this host's lane serves, terminal `failed` when nothing here can ever claim
/// it.
///
/// The status code does NOT depend on the verdict — the caller returns `201` either way, on every
/// platform. Only the snapshot's `status` / `error` differ, which is what an execution outcome is.
///
/// It calls the same store method the claim path calls rather than duplicating the decision, so the
/// two entry points can never disagree about which pairs are unreachable.
async fn fail_job_if_platform_unreachable(
    state: &AppState,
    job: JobSnapshot,
) -> Result<JobSnapshot, ApiError> {
    let host_os = state.settings.host_os.clone();
    let failed = store_call(state.clone(), move |store, _timeout| {
        store.fail_platform_unreachable_jobs(&host_os)
    })
    .await?;
    let mut result = job;
    for failed_job in failed {
        crate::jobs::emit_platform_unreachable(&failed_job);
        publish(state, "job.updated", &failed_job);
        if failed_job.id == result.id {
            result = failed_job;
        }
    }
    Ok(result)
}

/// `POST /api/v1/audio/jobs` — the SceneWorks Audio Studio job path (epic 13400 / sc-13404), the
/// audio analogue of [`create_video_job`]. Validates the request, resolves + injects the model's
/// merged manifest entry (so the worker never re-parses the jsonc, exactly as the image/video routes
/// do — sc-1653/sc-12300), asserts the model is an `audio`-type model, and enqueues an
/// `audio_generate` job. The worker builds the `GenerationRequest { audio: Some(AudioParams{..}) }`
/// from this payload and dispatches it through the runtime's candle audio registry to the
/// `Modality::Audio` generator.
///
/// Deliberately simpler than the video route: audio has no recipe-preset / LoRA / duration-fps
/// resolution — its knobs (`voice` / `language` / `targetDurationSecs`) go straight through to the
/// worker's `AudioParams`, and the model's declared duration/voice/language surface is enforced by
/// the shared gen-core validation floor at generate time.
pub(crate) async fn create_audio_job(
    State(state): State<AppState>,
    ApiJson(payload): ApiJson<AudioJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    validate_audio_job(&payload)?;
    let requested_gpu = payload.requested_gpu.clone();
    let project_id = Some(payload.project_id.clone());
    let project_name = payload.project_name.clone();
    let mut job_payload = to_json_object(&payload)?;
    job_payload.remove("requestedGpu");
    // Resolve the model manifest entry here so the audio worker never re-parses the jsonc — Rust owns
    // manifest parsing/merging (story 1653), mirroring create_image_job / create_video_job. Keyed off
    // the request model (audio has no preset that could replace it, so payload.model is authoritative).
    let model_id = payload.model.clone();
    let model_manifest_entry = resolve_model_manifest_entry(&state, &model_id).await?;
    // The audio route only serves `type: audio` models. An unknown id resolves to `{}` (no type), and
    // a mis-typed id (an image/video model posted here) is rejected up front rather than failing deep
    // in the worker's audio lane with an opaque "no generator registered" — the typed-route contract
    // (a door per media kind). The seeded audio models all declare `type: audio` (sc-13402).
    let entry_type = model_manifest_entry
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if entry_type != "audio" {
        return Err(ApiError::bad_request(format!(
            "Model {model_id} is not an audio model (type: \"audio\" required)"
        )));
    }
    // sc-22999: a symbolic-plan song model (YuE2) is submitted through its own route, which owns
    // its eligibility (licence acknowledgment, commercial-use refusal) and source resolution.
    crate::yue2_jobs::refuse_symbolic_song_on_audio_route(&model_id, &model_manifest_entry)?;
    // Segmented-song / ICL / tier fields vs the model's declared capabilities (sc-19384): an ICL
    // mode on a non-`_icl` checkpoint (or a missing one on an `_icl` checkpoint) is a validation
    // error here, not a failed job.
    if let Some(entry) = model_manifest_entry.as_object() {
        sceneworks_core::request_validation::validate("audio", &job_payload, entry)
            .map_err(ApiError::from)?;
    }
    crate::validate_audio_job_for_model(&payload, &model_manifest_entry)?;
    job_payload.insert("modelManifestEntry".to_owned(), model_manifest_entry);
    // Voice Clone (sc-13411 C4): the two-call chain runs a SECOND model — the base TTS (Kokoro) whose
    // speech the selected converter (OpenVoice V2) re-timbres. Resolve + inject its manifest entry too so
    // the worker resolves BOTH snapshots without re-parsing the jsonc, exactly as the primary model entry
    // is injected. Only when the request actually carries a reference voice (the voice-clone discriminator).
    if payload
        .reference_audio_asset_id
        .as_deref()
        .is_some_and(|id| !id.trim().is_empty())
    {
        let base_model_id = payload.base_model.clone();
        let base_entry = resolve_model_manifest_entry(&state, &base_model_id).await?;
        let base_type = base_entry
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if base_type != "audio" {
            return Err(ApiError::bad_request(format!(
                "Base voice model {base_model_id} is not an audio model (type: \"audio\" required)"
            )));
        }
        job_payload.insert("baseModelManifestEntry".to_owned(), base_entry);
    }
    let job = create_generation_job(
        state,
        JobType::AudioGenerate,
        project_id,
        project_name,
        job_payload,
        requested_gpu,
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// A resolved `duration` in the payload's `ContractNumber` (= `serde_json::Number`) shape: an
/// integral value stays integral.
///
/// `pub(crate)` only so `a_fractional_resolved_duration_keeps_the_manifests_own_decimal` can assert
/// the encoding directly rather than through a whole enqueue round-trip.
///
/// The wire has always carried `"duration": 5`, not `5.0` — `ContractNumber` preserves whatever the
/// caller sent, and every shipped `defaults.duration` is a whole number. Writing an `f32` straight
/// in flattens that (`Value::from(5.0_f32)` is `5.0`), a gratuitous contract change that the
/// payload-normalization tests correctly catch.
pub(crate) fn contract_number(value: f32) -> Value {
    if value.fract() == 0.0 {
        return Value::from(value as i64);
    }
    // A FRACTIONAL default must round-trip to the decimal the manifest declared, not to the f32's
    // binary expansion (sc-17159). `Value::from(f32)` widens to `f64`, so MiniMax-H3's
    // `defaults.duration: 5.1667` was enqueued as `5.1666998863220215` — numerically harmless
    // (`VideoRequest` reads it back as the same f32 and lands on frame 124) but not EQUAL to any of
    // the fourteen values in that model's `limits.durations`, which is the menu the duration
    // dropdown preselects against and the set a recipe replay is compared to. Every video model
    // before this family had a whole-number default, so the fractional branch had never carried a
    // shipped value.
    //
    // `f32::to_string` emits the shortest decimal that reproduces the f32 exactly ("5.1667"), so
    // parsing that back yields the manifest's own number. The fallback keeps the historical shape
    // for any value whose text somehow does not re-parse.
    serde_json::from_str(&value.to_string()).unwrap_or_else(|_| Value::from(value))
}

/// The typed route that owns `job_type`, or `None` for every job type the generic
/// `POST /api/v1/jobs` legitimately serves (`image_upscale`, `image_detail`,
/// `model_download`, …). The guard list for `create_job` (sc-12305).
///
/// This is exactly the set of job types produced by [`create_image_job`] /
/// [`create_video_job`] — the only two routes in the tree that resolve a model's merged
/// manifest entry and inject it as `modelManifestEntry`. Enqueued raw through the generic
/// route, such a job carries no entry at all: the worker falls back to the model's default
/// repo/knobs, and on the video lane `VideoRequest::from_payload` misses
/// `limits.requiresDimensionsMultipleOf` and falls back to ÷32 — silently rendering
/// Mochi's native (and only trained) 848x480 as 832x480, a rewrite the engine's own ÷16
/// check cannot catch because `832 % 16 == 0`. The video geometry is the *silent* failure
/// (see `mochi_without_manifest_entry_silently_loses_its_native_bucket`); the image lane
/// reads the same entry for its family/repo knobs, where a miss surfaces sooner.
///
/// Rejecting is deliberate over resolving the entry here. The manifest entry is one of
/// several things these routes do: they also validate the request (`validate_video_job` —
/// projectId, model id, prompt bounds, mode allowlist), expand recipe presets (which can
/// *replace* the model — sc-12300), check LoRA compatibility, and map `mode` to the job
/// type. Filling in only the entry would leave a path that renders at the right geometry
/// while skipping every one of those, which is a subtler trap than the one being closed.
/// One door per generation job type.
///
/// Keep in step with [`create_image_job`] / [`create_video_job`]: a new generation route
/// that injects a `modelManifestEntry` belongs here too. (`image_vqa` / `image_interleave`
/// have typed routes but resolve no manifest entry, so they are deliberately absent.)
pub(crate) fn typed_generation_route(job_type: &JobType) -> Option<&'static str> {
    match job_type {
        JobType::ImageGenerate | JobType::ImageEdit => Some("/api/v1/image/jobs"),
        JobType::VectorGenerate => Some("/api/v1/image/vectorize/jobs"),
        JobType::VideoGenerate
        | JobType::VideoExtend
        | JobType::VideoBridge
        | JobType::PersonReplace => Some("/api/v1/video/jobs"),
        // The audio route resolves + injects the model's manifest entry (sc-13404), so — like the
        // image/video routes — an `audio_generate` job enqueued raw through the generic
        // `POST /api/v1/jobs` would reach the worker without its entry. One door per generation kind.
        JobType::AudioGenerate => Some("/api/v1/audio/jobs"),
        _ => None,
    }
}

#[cfg(test)]
mod decoder_selection_tests {
    use super::*;

    fn manifest(available: bool) -> Value {
        json!({
            "id": "qwen_image",
            "decoders": { "byBackend": {
                "mlx": [{
                    "id": "wan_2_1_vae",
                    "componentId": "vae",
                    "available": available
                }],
                "candle": []
            } }
        })
    }

    /// A row whose `mlx` and `candle` lists advertise DIFFERENT installed decoders, so which list
    /// the gate consulted is observable from the error alone. The shipped facts happen to declare
    /// no candle decoders at all today, which would make "consulted candle" and "consulted nothing"
    /// indistinguishable — this fixture keeps the assertion about the backend selection itself.
    fn split_manifest() -> Value {
        json!({
            "id": "qwen_image",
            "decoders": { "byBackend": {
                "mlx": [{ "id": "mlx_only_vae", "componentId": "vae", "available": true }],
                "candle": [{ "id": "candle_only_vae", "componentId": "vae", "available": true }]
            } }
        })
    }

    fn payload(value: Value) -> JsonObject {
        value.as_object().expect("payload object").clone()
    }

    #[test]
    fn decoder_submission_is_default_off_and_fails_closed() {
        assert!(validate_selected_decoder_for_manifest(
            "mlx",
            &payload(json!({})),
            &manifest(false)
        )
        .is_ok());
        assert!(validate_selected_decoder_for_manifest(
            "mlx",
            &payload(json!({ "advanced": { "decoder": "native" } })),
            &manifest(false),
        )
        .is_ok());
        assert!(validate_selected_decoder_for_manifest(
            "mlx",
            &payload(json!({ "advanced": { "decoder": "wan_2_1_vae" } })),
            &manifest(false),
        )
        .is_err());
        assert!(validate_selected_decoder_for_manifest(
            "mlx",
            &payload(json!({ "advanced": { "decoder": "wan_2_1_vae" } })),
            &manifest(true),
        )
        .is_ok());
        // The same installed MLX option on the candle lane: the shipped facts declare no candle
        // decoders, so it fails closed rather than deferring the rejection to the worker.
        assert!(validate_selected_decoder_for_manifest(
            "candle",
            &payload(json!({ "advanced": { "decoder": "wan_2_1_vae" } })),
            &manifest(true),
        )
        .is_err());
        assert!(validate_selected_decoder_for_manifest(
            "mlx",
            &payload(json!({ "advanced": { "decoder": "wan_2_1_vae" } })),
            &json!({ "id": "wan_2_2_t2v_a14b" }),
        )
        .is_err());
    }

    /// Both directions of the backend selection, against one row that advertises a different
    /// installed decoder per lane. This is the half a bare `cfg!(target_os = "macos")` got wrong
    /// (sc-18420): under `SCENEWORKS_CANDLE_REQUIRED` on macOS the gate consulted the MLX list
    /// while the job ran on candle, admitting the MLX-only id and refusing the candle-valid one.
    #[test]
    fn the_gate_consults_only_the_executing_backends_option_list() {
        for (backend, valid, foreign) in [
            ("mlx", "mlx_only_vae", "candle_only_vae"),
            ("candle", "candle_only_vae", "mlx_only_vae"),
        ] {
            assert!(
                validate_selected_decoder_for_manifest(
                    backend,
                    &payload(json!({ "advanced": { "decoder": valid } })),
                    &split_manifest(),
                )
                .is_ok(),
                "{backend} must admit its own installed option {valid}"
            );
            let error = validate_selected_decoder_for_manifest(
                backend,
                &payload(json!({ "advanced": { "decoder": foreign } })),
                &split_manifest(),
            )
            .expect_err("the other lane's option must not be admitted")
            .detail;
            assert!(
                error.contains("is not compatible with qwen_image"),
                "{backend} got: {error}"
            );
        }
    }

    #[test]
    fn alternate_decoder_and_pid_are_mutually_exclusive() {
        let error = validate_selected_decoder_for_manifest(
            "mlx",
            &payload(json!({
                "advanced": { "decoder": "wan_2_1_vae", "usePid": true }
            })),
            &manifest(true),
        )
        .unwrap_err()
        .detail;
        assert!(error.contains("exactly one decoder"), "got: {error}");
    }
}

/// End-to-end enqueue coverage for an IMPORTED plan-backed Wan checkpoint (epic 20398, sc-20651).
///
/// The unit-level claim predicates live in `sceneworks-core`; this module asserts the thing the
/// user actually experiences — that `POST /api/v1/video/jobs` answers `201` and the job is really
/// on the queue, rather than the `400` the sc-19504 no-lane gate returned for every imported Wan
/// checkpoint while the video claim predicates had no `importPlan` awareness.
#[cfg(test)]
mod plan_backed_video_enqueue_tests {
    use crate::tests::support::*;

    /// The manifest set `test_settings` reads, with `user.models.jsonc` supplied by the caller.
    fn write_manifests(config_dir: &std::path::Path, user_models: &str) {
        std::fs::create_dir_all(config_dir).expect("manifest dir creates");
        for (name, body) in [
            (
                "builtin.models.jsonc",
                r#"{ "schemaVersion": 1, "models": [] }"#,
            ),
            ("user.models.jsonc", user_models),
            (
                "builtin.loras.jsonc",
                r#"{ "schemaVersion": 1, "loras": [] }"#,
            ),
            ("user.loras.jsonc", r#"{ "schemaVersion": 1, "loras": [] }"#),
            (
                "builtin.recipe-presets.jsonc",
                r#"{ "schemaVersion": 1, "presets": [] }"#,
            ),
            (
                "user.recipe-presets.jsonc",
                r#"{ "schemaVersion": 1, "presets": [] }"#,
            ),
        ] {
            std::fs::write(config_dir.join(name), body).expect("manifest writes");
        }
    }

    /// An app whose catalog holds ONE imported `wan-video` model. `import_plan` is spliced in
    /// verbatim so the control case can drop it and change nothing else.
    fn app_with_imported_wan(
        temp_dir: &tempfile::TempDir,
        import_plan: &str,
    ) -> (axum::Router, crate::AppState) {
        if !import_plan.is_empty() {
            use sceneworks_core::checkpoint_import::{
                CheckpointContainerV1, ImportLayerV1, ImportPlanV1, SourceLocatorV1,
            };
            let library = temp_dir.path().join("wan-library");
            std::fs::create_dir_all(&library).unwrap();
            std::fs::write(library.join("model.safetensors"), b"wan-fixture").unwrap();
            let root = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
                &test_settings(temp_dir).data_dir,
            )
            .approve_root(&library)
            .unwrap();
            let plan = ImportPlanV1::new(
                format!("checkpoint-plan-{}", "3".repeat(64)),
                "wan-video",
                vec![ImportLayerV1 {
                    layer_id: "dit".into(),
                    role: "transformer".into(),
                    target_path: "model.safetensors".into(),
                    container: CheckpointContainerV1::Safetensors,
                    source: SourceLocatorV1::linked(
                        &root.root_id,
                        "model.safetensors",
                        sceneworks_core::hashing::sha256_bytes(b"wan-fixture"),
                    )
                    .unwrap(),
                }],
            )
            .unwrap();
            persist_checkpoint_plan_fixture(&test_settings(temp_dir), "ckpt_wan_abc123", &plan);
        }
        write_manifests(
            &temp_dir.path().join("config/manifests"),
            &format!(
                r#"{{
                  "schemaVersion": 1,
                  "models": [{{
                    "id": "imported_wan_2_2_abc123",
                    "name": "Imported Wan 2.2",
                    "type": "video",
                    "family": "wan-video"{import_plan}
                  }}]
                }}"#
            ),
        );
        let (app, state) = create_app_with_state(test_settings(temp_dir)).expect("app creates");
        if !import_plan.is_empty() {
            use sceneworks_core::jobs_store::RegisterWorker;
            use sceneworks_core::model_artifacts::portable_binding::{
                portable_file_ledger_sha256, PortableArtifactFile, PortableSourceClaim,
                PortableSourceProvenance,
            };
            let files = vec![PortableArtifactFile {
                relative_path: "artifact".into(),
                size_bytes: b"wan-fixture".len() as u64,
                sha256: format!(
                    "sha256:{}",
                    sceneworks_core::hashing::sha256_bytes(b"wan-fixture")
                ),
            }];
            let source_id = sceneworks_core::portable_sources::registered_digest_claim_id(
                "model-bytes",
                "imported_wan_2_2_abc123",
                None,
                &portable_file_ledger_sha256(&files).unwrap(),
            )
            .unwrap();
            let claim = PortableSourceClaim::new(
                source_id,
                PortableSourceProvenance::OperatorOverride,
                files,
            )
            .unwrap();
            for (worker_id, gpu_id, platform) in [
                ("wan-plan-mlx", "mlx", "macos"),
                ("wan-plan-candle-linux", "cuda:0", "linux"),
                ("wan-plan-candle-windows", "cuda:1", "windows"),
            ] {
                let mut capabilities = vec![
                    sceneworks_core::contracts::WorkerCapability::Gpu,
                    sceneworks_core::contracts::WorkerCapability::VideoGenerate,
                ];
                if gpu_id != "mlx" {
                    capabilities.push(sceneworks_core::contracts::WorkerCapability::Unknown(
                        "candle".into(),
                    ));
                }
                state
                    .jobs_store
                    .register_worker_with_portable_sources(
                        RegisterWorker {
                            worker_id: worker_id.into(),
                            gpu_id: gpu_id.into(),
                            gpu_name: None,
                            capabilities,
                            loaded_models: vec![],
                            utilization: None,
                        },
                        Some(platform),
                        Some(std::slice::from_ref(&claim)),
                    )
                    .unwrap();
            }
        }
        (app, state)
    }

    const IMPORT_PLAN: &str = r#","importPlan": { "checkpointId": "ckpt_wan_abc123" }"#;

    async fn create_project(app: &axum::Router) {
        let (status, project) =
            crate::tests::support::create_project(app.clone(), &"Imported Wan").await;
        assert_eq!(status, StatusCode::CREATED, "project create: {project}");
    }

    #[tokio::test]
    async fn a_plan_backed_wan_checkpoint_enqueues_a_text_to_video_job() {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let (app, state) = app_with_imported_wan(&temp_dir, IMPORT_PLAN);
        create_project(&app).await;

        let (status, job) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": "project-1",
                "model": "imported_wan_2_2_abc123",
                "mode": "text_to_video",
                "prompt": "a fox in the rain"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "enqueue answered: {job}");
        assert_eq!(job["type"], "video_generate");
        // Not merely accepted — still QUEUED after `fail_job_if_platform_unreachable` has run, so
        // the row is genuinely waiting for a worker rather than terminal-failed on the way out.
        assert_eq!(job["status"], "queued", "{job}");
        let frozen = state
            .jobs_store
            .portable_model_binding(job["id"].as_str().unwrap())
            .unwrap()
            .expect("checkpoint job has a private portable binding");
        let frozen: sceneworks_core::model_artifacts::portable_binding::PortableJobBinding =
            serde_json::from_value(frozen).unwrap();
        let plan = frozen.routes.values().next().unwrap().models[0]
            .checkpoint_plan
            .as_ref()
            .expect("trusted checkpoint plan is frozen");
        assert_eq!(plan.family, "wan-video");
        assert_eq!(plan.layers[0].target_path, "model.safetensors");
        assert!(!serde_json::to_string(plan).unwrap().contains("wan-library"));
        // The plan identity the worker's Wan lane resolves through is on the enqueued payload.
        assert_eq!(
            job["payload"]["modelManifestEntry"]["importPlan"]["checkpointId"],
            "ckpt_wan_abc123"
        );

        let (status, queue) = request(app, "GET", "/api/v1/queue", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(queue["counts"]["queued"], 1, "the job must be on the queue");
    }

    /// The control that makes the test above an assertion about the PLAN. The identical catalog
    /// entry with no `importPlan` is claimed by no lane — its model id is in no static routed list
    /// — so the no-lane gate 400s it, which is exactly what the plan-backed request used to get.
    #[tokio::test]
    async fn the_same_imported_wan_entry_without_a_plan_is_still_refused_by_the_no_lane_gate() {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let (app, _) = app_with_imported_wan(&temp_dir, "");
        create_project(&app).await;

        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": "project-1",
                "model": "imported_wan_2_2_abc123",
                "mode": "text_to_video",
                "prompt": "a fox in the rain"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "answered: {error}");
        assert!(
            error.to_string().contains("no backend implements it"),
            "the no-lane gate must be what refused it: {error}"
        );

        let (status, queue) = request(app, "GET", "/api/v1/queue", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(queue["counts"]["queued"], 0);
    }

    /// A mode the plan-backed Wan lane does not serve is refused at the gate that can still explain
    /// why (a `400`), rather than enqueued and later refused by the worker — the claim predicate and
    /// `resolve_candle_video_route`'s plan-backed arm agree on the served set.
    #[tokio::test]
    async fn a_plan_backed_wan_checkpoint_is_refused_on_a_mode_its_lane_does_not_serve() {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let (app, _) = app_with_imported_wan(&temp_dir, IMPORT_PLAN);
        create_project(&app).await;

        let (status, error) = request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": "project-1",
                "model": "imported_wan_2_2_abc123",
                "mode": "image_to_video",
                "prompt": "a fox in the rain",
                "sourceAssetId": "asset-1"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "answered: {error}");

        let (status, queue) = request(app, "GET", "/api/v1/queue", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(queue["counts"]["queued"], 0);
    }
}

/// sc-26680 (epic 26679): an imported dense MiniMax-H3 DiT entry — exactly the shape the worker's
/// model-import job stamps — is selectable in the catalog and enqueues through the PUBLIC video
/// route under its OWN id, with the validated binding riding the payload to the worker. Each
/// positive has a control that differs only in the binding, so the tests are about the plan.
#[cfg(test)]
mod imported_minimax_h3_video_tests {
    use crate::tests::support::*;
    use sceneworks_core::minimax_h3_import_fixture::{
        stage_managed_minimax_h3_import, ManagedMiniMaxH3Import,
    };
    use sceneworks_core::model_artifacts::portable_binding::{
        canonical_authored_options_sha256, registered_digest_member_claim_id, PortableArtifactFile,
        PortableCheckpointPlan, PortableJobBinding, PortableModelBinding, PortableSourceClaim,
        PortableSourceIdentity, PortableSourceProvenance,
    };
    use sceneworks_core::model_artifacts::ArtifactMemberRole;

    const IMPORTED_ID: &str = "minimax_h3_custom";

    fn pinned_component_metadata(selectors: &[String]) -> Vec<PortableArtifactFile> {
        selectors
            .iter()
            .map(|selector| PortableArtifactFile {
                relative_path: selector.replace('*', "fixture.safetensors").into(),
                size_bytes: 1,
                sha256: format!("sha256:{}", "a".repeat(64)),
            })
            .collect()
    }

    /// E6/E8/E9: a fresh import captures real component contents BEFORE committing its plan.
    /// Retain the fixture's scoped source-library guard for the entire API request lifetime.
    fn imported_entry(temp_dir: &tempfile::TempDir, with_assembly: bool) -> ManagedMiniMaxH3Import {
        let mut imported =
            stage_managed_minimax_h3_import(&test_settings(temp_dir).data_dir, IMPORTED_ID);
        assert_h3_component_authority_required(&test_settings(temp_dir).data_dir, &imported.entry);
        if !with_assembly {
            imported.entry["importPlan"]
                .as_object_mut()
                .expect("importPlan object")
                .remove("assembly");
        }
        imported
    }

    fn app_and_state_with(
        temp_dir: &tempfile::TempDir,
        entry: Value,
    ) -> (axum::Router, crate::AppState) {
        let config_dir = temp_dir.path().join("config/manifests");
        std::fs::create_dir_all(&config_dir).expect("manifest dir creates");
        let user_models = json!({ "schemaVersion": 1, "models": [entry] }).to_string();
        for (name, body) in [
            (
                "builtin.models.jsonc",
                r#"{ "schemaVersion": 1, "models": [] }"#,
            ),
            ("user.models.jsonc", user_models.as_str()),
            (
                "builtin.loras.jsonc",
                r#"{ "schemaVersion": 1, "loras": [] }"#,
            ),
            ("user.loras.jsonc", r#"{ "schemaVersion": 1, "loras": [] }"#),
            (
                "builtin.recipe-presets.jsonc",
                r#"{ "schemaVersion": 1, "presets": [] }"#,
            ),
            (
                "user.recipe-presets.jsonc",
                r#"{ "schemaVersion": 1, "presets": [] }"#,
            ),
        ] {
            std::fs::write(config_dir.join(name), body).expect("manifest writes");
        }
        // This success fixture represents consent already recorded by the import workflow.
        let settings = test_settings(temp_dir);
        let ack_path =
            sceneworks_core::license_acknowledgments::acknowledgments_file(&settings.config_dir);
        for component in sceneworks_core::minimax_h3_import::inherited_component_entries(
            entry.as_object().unwrap(),
        ) {
            sceneworks_core::license_acknowledgments::record_acknowledgment(
                &ack_path,
                &component,
                "test",
                "2026-10-24T00:00:00Z",
            )
            .unwrap();
        }
        let (app, state) = create_app_with_state(test_settings(temp_dir)).expect("app creates");
        // The imported primary is real managed checkpoint bytes. The unrelated publisher
        // companions need deterministic pinned metadata for this weights-free API route test.
        *state.test_hooks.pinned_metadata_override.lock() =
            Some(std::sync::Arc::new(|_, _, selectors| {
                pinned_component_metadata(selectors)
            }));
        (app, state)
    }

    fn app_with(temp_dir: &tempfile::TempDir, entry: Value) -> axum::Router {
        app_and_state_with(temp_dir, entry).0
    }

    fn register_imported_h3_worker(state: &crate::AppState, entry: &Value) {
        use sceneworks_core::contracts::WorkerCapability;
        use sceneworks_core::jobs_store::RegisterWorker;

        let slot = "modelManifestEntry";
        let checkpoint_id = entry["importPlan"]["checkpointId"]
            .as_str()
            .expect("import checkpoint id");
        let resolved = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
            &state.settings.data_dir,
        )
        .resolve(checkpoint_id)
        .expect("trusted imported plan");
        let members = crate::portable_admission::capture_local_model_entry(state, entry, slot)
            .expect("exact managed local bytes");
        let layer_prefix = format!("{slot}/importPlan/layers/");
        let primary_layer = resolved.plan.layers.iter().find(|layer| {
            !members.iter().any(|member| {
                member.component_id.as_deref()
                    == Some(format!("{layer_prefix}{}", layer.layer_id).as_str())
            })
        });
        let plan = PortableCheckpointPlan::from_import_plan(
            &resolved.plan,
            primary_layer.map(|layer| layer.layer_id.clone()),
        )
        .expect("portable imported plan");
        let binding = PortableModelBinding::new(
            slot,
            IMPORTED_ID,
            "mlx",
            "local",
            None,
            canonical_authored_options_sha256(&json!({})).expect("authored options hash"),
            members,
        )
        .expect("portable model")
        .with_checkpoint_plan(plan)
        .expect("plan-backed portable model");
        let claims = binding
            .members
            .iter()
            .filter(|member| matches!(member.source, PortableSourceIdentity::Digest { .. }))
            .map(|member| {
                PortableSourceClaim::new(
                    registered_digest_member_claim_id(&binding, member, &json!({}))
                        .expect("logical source ID"),
                    PortableSourceProvenance::OperatorOverride,
                    member.files.clone(),
                )
                .expect("exact worker source claim")
            })
            .collect::<Vec<_>>();
        state
            .jobs_store
            .register_worker_with_portable_sources(
                RegisterWorker {
                    worker_id: "imported-h3-worker".into(),
                    gpu_id: "mlx".into(),
                    gpu_name: None,
                    capabilities: vec![WorkerCapability::Gpu, WorkerCapability::VideoGenerate],
                    loaded_models: vec![],
                    utilization: None,
                },
                Some("macos"),
                Some(&claims),
            )
            .expect("worker advertises all imported bytes");
    }

    async fn create_project(app: &axum::Router) -> String {
        let (status, project) =
            crate::tests::support::create_project(app.clone(), &"Imported H3").await;
        assert_eq!(status, StatusCode::CREATED, "project create: {project}");
        project["id"].as_str().expect("project id").to_owned()
    }

    async fn catalog_row(app: &axum::Router) -> Value {
        let (status, models) = request(app.clone(), "GET", "/api/v1/models", Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{models}");
        models
            .as_array()
            .expect("model list")
            .iter()
            .find(|model| model["id"] == IMPORTED_ID)
            .cloned()
            .expect("the imported entry is listed")
    }

    async fn enqueue_t2v(app: &axum::Router, project_id: &str) -> (StatusCode, Value) {
        request(
            app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": project_id,
                "model": IMPORTED_ID,
                "mode": "text_to_video",
                "prompt": "a courier crosses a rain-lit square"
            }),
        )
        .await
    }

    #[tokio::test]
    async fn the_imported_h3_entry_is_a_selectable_video_model_on_both_lanes() {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let imported = imported_entry(&temp_dir, true);
        let app = app_with(&temp_dir, Value::Object(imported.entry.clone()));
        let row = catalog_row(&app).await;

        assert_eq!(row["type"], "video");
        assert_eq!(row["catalogScope"], "user");
        assert_eq!(row["limits"]["maxRefMods"], 8);
        assert_eq!(
            row["capabilities"],
            json!(["text_to_video", "image_to_video", "first_last_frame"])
        );
        assert_eq!(
            row["importPlan"]["assembly"]["components"]["transformer"]["source"],
            "plan"
        );
        for block in ["macSupport", "candleSupport"] {
            assert_eq!(row[block]["supported"], true, "{block}: {row}");
            for mode in ["text_to_video", "image_to_video", "first_last_frame"] {
                assert_eq!(
                    row[block]["features"]["videoModes"][mode], true,
                    "{block} {mode}"
                );
            }
            assert_eq!(
                row[block]["features"]["videoModes"]["reference_to_video"], false,
                "{block}: the bound partition is the base one"
            );
        }
        // E5/S9: compatible imported H3 checkpoints retain their adapter surface.
        assert_eq!(row["loraCompatibility"]["supported"], true, "{row}");
        assert_eq!(
            row["loraCompatibility"]["families"],
            json!(["minimax-h3"]),
            "{row}"
        );
        assert!(!row["importPlan"]["assembly"]["componentClosure"]
            .as_array()
            .expect("fresh import component closure")
            .is_empty());

        // Control: the identical row without its validated binding is an incomplete assembly, and
        // must not read as a usable model on either lane.
        let unbound_dir = tempfile::tempdir().expect("temp dir creates");
        let unbound_import = imported_entry(&unbound_dir, false);
        let unbound = catalog_row(&app_with(
            &unbound_dir,
            Value::Object(unbound_import.entry.clone()),
        ))
        .await;
        assert_eq!(unbound["macSupport"]["supported"], false, "{unbound}");
        assert_eq!(unbound["candleSupport"]["supported"], false, "{unbound}");
    }

    #[tokio::test]
    async fn an_imported_h3_request_with_ref_mods_enqueues_with_its_binding() {
        use base64::Engine as _;
        use sceneworks_core::refmod::fixtures::{small_meta, small_refmod};

        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let imported = imported_entry(&temp_dir, true);
        let (app, state) = app_and_state_with(&temp_dir, Value::Object(imported.entry.clone()));
        register_imported_h3_worker(&state, &Value::Object(imported.entry.clone()));
        let project_id = create_project(&app).await;

        let bytes = small_refmod(Some(&small_meta("Rain", "a raincoat")), [1, 2, 4], "F16", 0);
        let (status, ref_mod) = request(app.clone(), "POST", "/api/v1/ref-mods/import", json!({
            "sources": [{"fileName": "rain.safetensors", "contentBase64": base64::engine::general_purpose::STANDARD.encode(bytes)}]
        })).await;
        assert_eq!(status, StatusCode::CREATED, "{ref_mod}");
        let id = ref_mod["imported"][0]["id"]
            .as_str()
            .expect("imported RefMod");
        let artifact_hash = ref_mod["imported"][0]["artifactSha256"]
            .as_str()
            .expect("published RefMod digest");
        let body = json!({
            "projectId": project_id, "model": IMPORTED_ID, "mode": "text_to_video",
            "prompt": "a courier crosses a rain-lit square",
            "refModIds": [{"id": id, "strength": 0.8, "options": {"copies": 2}}],
            "refModComposition": {"retention": 0.7}
        });
        let mut keyframe_draft = body.clone();
        keyframe_draft["mode"] = json!("image_to_video");
        keyframe_draft["sourceAssetId"] = json!("first");
        keyframe_draft["width"] = json!(1344);
        keyframe_draft["height"] = json!(768);
        keyframe_draft["duration"] = json!(5.1667);
        keyframe_draft["fps"] = json!(24);
        let (status, preview) = request(
            app.clone(),
            "POST",
            "/api/v1/video/ref-mods/compose",
            keyframe_draft,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{preview}");
        assert_eq!(preview["refModTokens"], 4);
        assert_eq!(
            preview["totalTokens"], 1012,
            "42 × 24 keyframe tokens and 4 RefMod tokens"
        );

        let (status, job) = request(app, "POST", "/api/v1/video/jobs", body.clone()).await;
        assert_eq!(status, StatusCode::CREATED, "enqueue answered: {job}");
        assert_eq!(job["type"], "video_generate");
        assert_eq!(job["status"], "queued", "{job}");
        // The request names the IMPORTED id — no builtin id anywhere — and the worker receives the
        // plan identity and binding it resolves through.
        assert_eq!(job["payload"]["model"], IMPORTED_ID);
        assert_eq!(job["payload"]["refModIds"][0]["id"], id);
        assert_eq!(
            job["payload"]["refModIds"][0]["artifactSha256"],
            artifact_hash
        );
        assert_eq!(job["payload"]["refModIds"][0]["options"]["copies"], 2);
        assert_eq!(
            job["payload"]["refModComposition"],
            body["refModComposition"]
        );
        let entry = &job["payload"]["modelManifestEntry"];
        assert_eq!(
            entry["importPlan"]["checkpointId"],
            format!("managed/{IMPORTED_ID}")
        );
        assert_eq!(
            entry["importPlan"]["assembly"]["partition"], "fl2va",
            "{entry}"
        );
        // The base partition's surface resolved the request: its 24 fps and its default canvas.
        assert_eq!(job["payload"]["fps"], 24);
        assert_eq!(job["payload"]["width"], 1344);
        let binding =
            sceneworks_core::jobs_store::JobsStore::new(test_settings(&temp_dir).jobs_db_path)
                .portable_model_binding(job["id"].as_str().expect("job id"))
                .expect("binding read")
                .expect("portable binding persisted");
        let binding: PortableJobBinding = serde_json::from_value(binding).expect("typed binding");
        assert!(
            !binding.routes.is_empty(),
            "at least one native route is bound"
        );
        for route in binding.routes.values() {
            let model = route
                .models
                .iter()
                .find(|model| model.model_id == IMPORTED_ID)
                .expect("imported model slot");
            assert!(
                model.checkpoint_plan.is_some(),
                "trusted import plan is frozen"
            );
            assert!(
                model
                    .members
                    .iter()
                    .any(|member| member.role == ArtifactMemberRole::Primary
                        && matches!(member.source, PortableSourceIdentity::Digest { .. })),
                "local primary is bound by exact bytes"
            );
            assert!(
                model
                    .members
                    .iter()
                    .any(|member| member.role == ArtifactMemberRole::CoRequisite
                        && matches!(member.source, PortableSourceIdentity::Revision { .. })),
                "publisher companions remain pinned revisions"
            );
        }
    }

    #[tokio::test]
    async fn the_imported_h3_entry_without_its_binding_is_refused_by_the_no_lane_gate() {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let imported = imported_entry(&temp_dir, false);
        let app = app_with(&temp_dir, Value::Object(imported.entry.clone()));
        let project_id = create_project(&app).await;

        let (status, error) = enqueue_t2v(&app, &project_id).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "answered: {error}");
        assert!(
            error.to_string().contains("no backend implements it"),
            "the no-lane gate must be what refused it: {error}"
        );
    }
}

#[cfg(test)]
mod lossy_attention_enqueue_tests {
    use super::refuse_lossy_attention_off_candle;
    use serde_json::json;

    /// SW-6132: an MLX host refuses a lossy attention opt-in at enqueue (no worker could claim it);
    /// a candle host passes it on to the catalog-driven validation.
    #[test]
    fn only_the_candle_backend_enqueues_a_lossy_attention_opt_in() {
        let lossy =
            json!({ "model": "krea_2_turbo", "advanced": { "lossyAttention": { "int8": {} } } });
        let plain = json!({ "model": "krea_2_turbo", "advanced": {} });
        let empty = json!({ "model": "krea_2_turbo", "advanced": { "lossyAttention": {} } });
        let lossy = lossy.as_object().unwrap();
        assert!(refuse_lossy_attention_off_candle("candle", lossy).is_ok());
        let refused = refuse_lossy_attention_off_candle("mlx", lossy).unwrap_err();
        assert_eq!(refused.status, axum::http::StatusCode::BAD_REQUEST);
        assert!(refused.detail.contains("CUDA"), "{}", refused.detail);
        assert!(refuse_lossy_attention_off_candle("mlx", plain.as_object().unwrap()).is_ok());
        assert!(refuse_lossy_attention_off_candle("mlx", empty.as_object().unwrap()).is_ok());
    }
}
