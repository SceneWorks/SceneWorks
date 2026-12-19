use super::*;
use sceneworks_core::training::{CaptionMode, TrainingModality};
mod continuation;
pub(crate) use continuation::{
    continue_training_job, discard_unverified_continuation_output, list_saved_training_runs,
    remove_saved_training_run, restore_continuation_checkpoint,
};

/// The training job's portable model binding: verified within the request, or still verifying in
/// the background, in which case the job is created `pending_verification` (SW-7527).
async fn portable_training_binding(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
) -> Result<crate::model_verification::AdmittedBinding, ApiError> {
    crate::model_verification::admit_portable_binding(state, job_type, payload, requested_gpu).await
}

pub(crate) async fn list_training_targets() -> Json<TrainingTargetRegistry> {
    Json(effective_training_targets())
}

pub(crate) async fn list_training_presets(
) -> Json<sceneworks_core::training::TrainingPresetRegistry> {
    Json(effective_training_presets())
}

/// A duplicate is a new FLUX.3 run, not another writer/resume of the source run. Allocate all
/// product identities before the store inserts the new job atomically; never copy or alter files
/// in the source output directory. Like the existing Iris duplicate surface, this copies inputs;
/// changing training inputs belongs to a new Training Studio submission.
pub(crate) async fn fresh_flux3_training_duplicate(
    state: &AppState,
    job_id: &str,
    requested_changes: &JsonObject,
) -> Result<Option<(String, JsonObject)>, ApiError> {
    let job = store_call(state.clone(), {
        let job_id = job_id.to_owned();
        move |store, _timeout| store.get_job(&job_id)
    })
    .await?;
    if !matches!(job.job_type, JobType::LoraTrain | JobType::ControlTraining) {
        return Ok(None);
    }
    let Some(kernel) = job
        .payload
        .get("plan")
        .and_then(|plan| plan.pointer("/target/kernel"))
        .and_then(Value::as_str)
    else {
        return Ok(None);
    };
    if !sceneworks_core::training::flux3::KERNELS.contains(&kernel) {
        return Ok(None);
    }
    if job.job_type != JobType::LoraTrain {
        return Err(ApiError::bad_request(
            "FLUX.3 adaptation requires a LoRA training job.",
        ));
    }
    let original = job.payload.get("plan").ok_or_else(|| {
        ApiError::bad_request("FLUX.3 duplicate requires its original training plan.")
    })?;
    let without_resume = |value: &Value| {
        let mut value = value.clone();
        if let Some(advanced) = value
            .pointer_mut("/config/advanced")
            .and_then(Value::as_object_mut)
        {
            advanced.remove("resume");
        }
        value
    };
    if requested_changes
        .get("plan")
        .is_some_and(|plan| without_resume(plan) != without_resume(original))
        || requested_changes
            .get("manifestEntry")
            .is_some_and(|entry| Some(entry) != job.payload.get("manifestEntry"))
        || requested_changes
            .get("baseModel")
            .is_some_and(|base| Some(base) != job.payload.get("baseModel"))
    {
        return Err(ApiError::bad_request(
            "FLUX.3 duplicate copies the original training inputs with a fresh server-owned output identity. Use Training Studio to change model, options or dataset.",
        ));
    }
    let mut plan: sceneworks_core::training::TrainingPlan =
        serde_json::from_value(original.clone()).map_err(|error| {
            ApiError::bad_request(format!("Invalid FLUX.3 source plan: {error}"))
        })?;
    let target = sceneworks_core::training::flux3::target(kernel == "flux3_klein_edit_lora");
    if plan.target.target_id != target.id
        || plan.target.base_model != target.base_model
        || plan.target.family != target.family
        || plan.target.base_model_repo != target.base_model_repo
        || plan.target.output_kind != sceneworks_core::training::TrainingOutputKind::Lora
        || job.payload.get("baseModel").and_then(Value::as_str) != Some(target.base_model.as_str())
    {
        return Err(ApiError::bad_request(
            "FLUX.3 duplicate requires the original publisher-base LoRA identity.",
        ));
    }
    sceneworks_core::training::validate_training_config_for_target(&target, &plan.config)
        .map_err(training_plan_error_to_api_error)?;
    if !is_plain_relative_file(&plan.output.file_name)
        || !plan.output.file_name.ends_with(".safetensors")
    {
        return Err(ApiError::bad_request(
            "FLUX.3 duplicate requires a safe adapter filename.",
        ));
    }
    let mut entry = job
        .payload
        .get("manifestEntry")
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| {
            ApiError::bad_request("FLUX.3 duplicate requires its original output record.")
        })?;
    let scope = entry
        .get("scope")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("FLUX.3 output scope is missing."))?;
    let resolved_scope = sceneworks_core::resolved_options::TrainingExecutionOptions::for_config(
        &plan.config,
        &plan.target.kernel,
        &plan.target.base_model,
    )
    .map_err(ApiError::bad_request)?
    .common
    .output_scope;
    if scope != resolved_scope.as_str()
        || entry.get("id").and_then(Value::as_str) != Some(plan.output.lora_id.as_str())
    {
        return Err(ApiError::bad_request(
            "FLUX.3 source output identity is inconsistent.",
        ));
    }
    let fresh_job_id = format!("job_{}", Uuid::new_v4().simple());
    let fresh_lora_id = format!("lora_{}", Uuid::new_v4().simple());
    let (output_dir, _) =
        resolve_training_output_location(state, scope, job.project_id.as_deref(), &fresh_lora_id)
            .await?;
    plan.job_id = fresh_job_id.clone();
    plan.output.lora_id = fresh_lora_id.clone();
    plan.output.output_dir = output_dir.display().to_string();
    plan.config.advanced.insert("resume".into(), json!(false));
    let config = serde_json::to_value(&plan.config)
        .map_err(|error| ApiError::internal(error.to_string()))?;
    plan.provenance.output_lora_id = fresh_lora_id.clone();
    plan.provenance.source_job_id = fresh_job_id.clone();
    plan.provenance.created_at = now_rfc3339();
    plan.provenance.config_snapshot = config
        .as_object()
        .cloned()
        .ok_or_else(|| ApiError::internal("Training config must serialize as an object."))?;
    entry.insert("id".into(), json!(fresh_lora_id));
    entry.insert(
        "source".into(),
        json!({"provider":"training", "path":format!("loras/{fresh_lora_id}")}),
    );
    entry.insert("baseModel".into(), json!(target.base_model));
    entry.insert("family".into(), json!(target.family));
    entry.insert("networkType".into(), json!("lora"));
    entry.insert("files".into(), json!([plan.output.file_name]));
    entry.insert("createdAt".into(), json!(plan.provenance.created_at));
    entry.insert("updatedAt".into(), json!(plan.provenance.created_at));
    let provenance = entry
        .entry("provenance")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| ApiError::bad_request("FLUX.3 output provenance must be an object."))?;
    provenance.insert("trainingJobId".into(), json!(fresh_job_id));
    provenance.insert("configSnapshot".into(), config);
    provenance.insert("createdAt".into(), json!(plan.provenance.created_at));
    let plan = serde_json::to_value(plan).map_err(|error| ApiError::internal(error.to_string()))?;
    if job.payload.get("dryRun").and_then(Value::as_bool) != Some(true) {
        write_training_config_snapshot(&output_dir, &plan).await;
    }
    Ok(Some((
        fresh_job_id,
        JsonObject::from_iter([
            ("plan".to_owned(), plan),
            ("manifestEntry".to_owned(), Value::Object(entry)),
        ]),
    )))
}

/// Return the training catalog as it executes on this platform. The core registry deliberately
/// retains the established MLX defaults; on non-macOS hosts the API projects only the Candle
/// limitations into the response the Studio seeds and later submits. That makes the visible form,
/// submitted config, resolved plan, and provenance snapshot agree without a worker-side override.
pub(crate) fn effective_training_targets() -> TrainingTargetRegistry {
    effective_training_targets_for_candle(!cfg!(target_os = "macos"))
}

pub(crate) fn effective_training_targets_for_candle(candle: bool) -> TrainingTargetRegistry {
    sceneworks_core::training::effective_training_targets_for_candle(candle)
}

fn effective_training_presets() -> sceneworks_core::training::TrainingPresetRegistry {
    effective_training_presets_for_candle(!cfg!(target_os = "macos"))
}

pub(crate) fn effective_training_presets_for_candle(
    candle: bool,
) -> sceneworks_core::training::TrainingPresetRegistry {
    let mut presets = builtin_training_presets();
    if candle {
        let targets = builtin_training_targets();
        for preset in &mut presets.presets {
            if let Some(target) = targets
                .targets
                .iter()
                .find(|target| target.id == preset.target_id)
            {
                sceneworks_core::training::apply_candle_training_defaults(
                    &target.kernel,
                    &mut preset.config,
                );
            }
        }
    }
    presets
}

pub(crate) async fn list_training_datasets(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
) -> Result<Json<Vec<TrainingDatasetSummary>>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.list_training_datasets(&project_id)
        })
        .await?,
    ))
}

pub(crate) async fn create_training_dataset(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(payload): ApiJson<TrainingDatasetCreateInput>,
) -> Result<(StatusCode, Json<TrainingDataset>), ApiError> {
    let dataset = project_call(state, move |store| {
        store.create_training_dataset(&project_id, payload)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(dataset)))
}

pub(crate) async fn upload_training_dataset_item(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<serde_json::Value>), ApiError> {
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?
    {
        if field.name() != Some("file") {
            continue;
        }
        let filename = field.file_name().unwrap_or("dataset-upload").to_owned();
        let content_type = field.content_type().map(str::to_owned);
        let temp_path = write_upload_field_to_temp_file(&state, field).await?;
        let source_path = temp_path.clone();
        let upload = sceneworks_core::project_store::TrainingDatasetUpload {
            filename,
            content_type,
            source_path,
        };
        let item = project_call(state, move |store| {
            store.upload_training_dataset_item(&project_id, upload)
        })
        .await;
        if item.is_err() {
            crate::uploads::cleanup_staged_upload(&temp_path).await;
        }
        return Ok((StatusCode::CREATED, Json(item?)));
    }
    Err(ApiError::bad_request("Upload file field is required"))
}

pub(crate) async fn upload_ltx_prepared_bundle(
    State(state): State<AppState>,
    Path((project_id, dataset_id, item_id)): Path<(String, String, String)>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<TrainingDataset>), ApiError> {
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?
    {
        if field.name() != Some("file") {
            continue;
        }
        let temp_path = write_upload_field_to_temp_file(&state, field).await?;
        let source_path = temp_path.clone();
        let dataset = project_call(state, move |store| {
            store.install_ltx_prepared_bundle(&project_id, &dataset_id, &item_id, &source_path)
        })
        .await;
        crate::uploads::cleanup_staged_upload(&temp_path).await;
        return Ok((StatusCode::CREATED, Json(dataset?)));
    }
    Err(ApiError::bad_request("Upload file field is required"))
}

/// Detach an item's LTX prepared bundle and delete the file the upload installed (SW-7468).
pub(crate) async fn delete_ltx_prepared_bundle(
    State(state): State<AppState>,
    Path((project_id, dataset_id, item_id)): Path<(String, String, String)>,
) -> Result<Json<TrainingDataset>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.remove_ltx_prepared_bundle(&project_id, &dataset_id, &item_id)
        })
        .await?,
    ))
}

pub(crate) async fn get_training_dataset(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
) -> Result<Json<TrainingDataset>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.get_training_dataset(&project_id, &dataset_id)
        })
        .await?,
    ))
}

/// Running readiness checks by `(project id, dataset id)`.
pub(crate) type ReadinessPasses =
    Arc<Mutex<HashMap<(String, String), Arc<sceneworks_image_quality::MeasureProgress>>>>;

/// One running readiness check. It is owned by the request, so a client that navigates away, or asks
/// again for a newer dataset version, drops it and stops the blocking decode pass it started.
struct ReadinessPass {
    passes: ReadinessPasses,
    key: (String, String),
    progress: Arc<sceneworks_image_quality::MeasureProgress>,
}

impl ReadinessPass {
    fn begin(passes: &ReadinessPasses, project_id: &str, dataset_id: &str) -> Self {
        let key = (project_id.to_owned(), dataset_id.to_owned());
        let progress = Arc::<sceneworks_image_quality::MeasureProgress>::default();
        passes.lock().insert(key.clone(), progress.clone());
        Self {
            passes: passes.clone(),
            key,
            progress,
        }
    }
}

impl Drop for ReadinessPass {
    fn drop(&mut self) {
        self.progress.cancel();
        let mut passes = self.passes.lock();
        // A newer check of the same dataset may already have taken the slot.
        if passes
            .get(&self.key)
            .is_some_and(|current| Arc::ptr_eq(current, &self.progress))
        {
            passes.remove(&self.key);
        }
    }
}

/// How far the running readiness check of a dataset has got: `total` images need decoding and
/// `checked` are done. Both are zero when no check is running.
pub(crate) async fn get_training_dataset_readiness_progress(
    State(state): State<AppState>,
    Path(key): Path<(String, String)>,
) -> Json<Value> {
    let (checked, total) = state
        .readiness_passes
        .lock()
        .get(&key)
        .map_or((0, 0), |progress| progress.counts());
    Json(json!({ "checked": checked, "total": total }))
}

/// Tier-0 readiness report for a dataset (sc-6533). Computed server-side and returned as one
/// structured payload the training screens render; replaces the client-only `datasetHealth`.
pub(crate) async fn get_training_dataset_readiness(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    Query(query): Query<ReadinessQuery>,
) -> Result<Json<sceneworks_core::dataset_quality::DatasetReadinessReport>, ApiError> {
    let pass = ReadinessPass::begin(&state.readiness_passes, &project_id, &dataset_id);
    let progress = pass.progress.clone();
    Ok(Json(
        project_call(state, move |store| {
            dataset_readiness_report(&store, &project_id, &dataset_id, &query, &progress)
        })
        .await?,
    ))
}

/// Persist (or clear) a per-image quality override (sc-6534). The body lists the checks the user
/// dismissed for the image; the store strips the non-acknowledgeable ones (`decode`, `count`) and
/// keys the ack by the item's current content hash, so a later image swap voids it. Returns the
/// stored ack, or `null` when the override was cleared.
pub(crate) async fn set_training_dataset_item_quality_ack(
    State(state): State<AppState>,
    Path((project_id, dataset_id, item_id)): Path<(String, String, String)>,
    ApiJson(payload): ApiJson<QualityAckBody>,
) -> Result<Json<Option<sceneworks_core::dataset_quality::QualityAck>>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.set_dataset_item_quality_ack(
                &project_id,
                &dataset_id,
                &item_id,
                &payload.checks,
                payload.expected_content_hash.as_deref(),
                payload.expected_caption_hash.as_deref(),
            )
        })
        .await?,
    ))
}

/// Read the dataset, reuse any still-valid cached Tier-0 scalars, decode the rest via
/// `sceneworks-image-quality`, roll the readiness report up, and persist the freshly-extracted
/// scalars as the content-hash + bucket-keyed cache. Runs synchronously inside `project_call`'s
/// blocking task (the image decode belongs off the async runtime).
fn dataset_readiness_report(
    store: &ProjectStore,
    project_id: &str,
    dataset_id: &str,
    query: &ReadinessQuery,
    progress: &sceneworks_image_quality::MeasureProgress,
) -> Result<sceneworks_core::dataset_quality::DatasetReadinessReport, ProjectStoreError> {
    use sceneworks_core::dataset_quality::{
        caption_hash, dataset_text_embedding_key, evaluate_aesthetic, evaluate_caption_alignment,
        evaluate_identity, evaluate_tier1, readiness_context, AestheticThresholds,
        CachedTier0Scalars, CaptionAlignmentThresholds, DatasetKind, FaceItem, IdentityThresholds,
        ItemCaptionAlignment, ItemEmbedding, Tier1Thresholds,
    };
    use sceneworks_image_quality::{
        aesthetic_predictor, compute_readiness, measure_readiness_items, ReadinessItem,
    };

    let (dataset, root, _project_stem) = store.training_dataset_for_plan(project_id, dataset_id)?;

    let recommended_for: Vec<String> = query
        .recommended_for
        .as_deref()
        .map(|tags| {
            tags.split(',')
                .map(|tag| tag.trim().to_owned())
                .filter(|tag| !tag.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let context = readiness_context(
        query.target_resolution,
        &recommended_for,
        query.character_type.as_deref(),
        query.min_items,
    );

    let mut items: Vec<ReadinessItem> = dataset
        .items
        .iter()
        .map(|item| {
            let cached_scalars = item
                .tier0_scalars
                .as_ref()
                .filter(|cache| cache.valid_for(item.content_hash.as_deref(), context.bucket_edge))
                .map(|cache| cache.scalars.clone());
            // Resolve the user's dismissed findings (sc-6534) against the current bytes — a stale
            // ack (image replaced since) yields no effective checks.
            let acknowledged = item
                .quality_ack
                .as_ref()
                .map(|ack| {
                    let caption_digest = caption_hash(&item.caption.text);
                    ack.effective_checks_for_caption(
                        item.content_hash.as_deref(),
                        Some(caption_digest.as_str()),
                    )
                })
                .unwrap_or_default();
            ReadinessItem {
                item_id: item.id.clone(),
                width: item.width,
                height: item.height,
                content_hash: item.content_hash.clone(),
                image_path: Some(root.join(&item.path)),
                cached_scalars,
                acknowledged,
            }
        })
        .collect();

    // Measure what the cache does not cover, saving as it goes: a check the user interrupts resumes
    // where it stopped instead of decoding a large dataset from the start again.
    let content_hashes: HashMap<&str, &str> = dataset
        .items
        .iter()
        .filter_map(|item| Some((item.id.as_str(), item.content_hash.as_deref()?)))
        .collect();
    let decode_failed =
        measure_readiness_items(&mut items, context.bucket_edge, progress, |measured| {
            // Key the cache by the item's content hash; skip items without one (they can't be
            // validated on reuse, so they're recomputed each time).
            let updates: Vec<(String, CachedTier0Scalars)> = measured
                .iter()
                .filter_map(|(item_id, scalars)| {
                    Some((
                        item_id.clone(),
                        CachedTier0Scalars {
                            content_hash: (*content_hashes.get(item_id.as_str())?).to_owned(),
                            bucket_edge: context.bucket_edge,
                            metrics_version:
                                sceneworks_core::dataset_quality::TIER0_METRICS_VERSION,
                            scalars: scalars.clone(),
                        },
                    ))
                })
                .collect();
            store.cache_dataset_tier0_scalars(project_id, dataset_id, &updates)
        })?;
    if progress.is_cancelled() {
        // Nobody is waiting for this report any more.
        return Err(ProjectStoreError::BadRequest(
            "The dataset check was stopped".to_owned(),
        ));
    }

    // Tier-1 (sc-6535): if the analysis worker has persisted an embedding sidecar, fold its findings
    // (embedding near-duplicates + low set diversity) into the report. Each item's dismissed checks
    // (sc-6534) carry through, so an acknowledged near-dup drops from the rollups. No sidecar (the
    // job hasn't run) → `None` → the report stays Tier-0 only, exactly as before.
    let sidecar = store.read_dataset_embeddings(project_id, dataset_id)?;
    let embeddings: Vec<ItemEmbedding> = sidecar
        .as_ref()
        .map(|sidecar| {
            dataset
                .items
                .iter()
                .filter_map(|item| {
                    let content_hash = item.content_hash.as_deref()?;
                    let embedding = sidecar.embeddings.get(content_hash)?.clone();
                    let acknowledged = item
                        .quality_ack
                        .as_ref()
                        .map(|ack| {
                            let caption_digest = caption_hash(&item.caption.text);
                            ack.effective_checks_for_caption(
                                item.content_hash.as_deref(),
                                Some(caption_digest.as_str()),
                            )
                        })
                        .unwrap_or_default();
                    Some(ItemEmbedding {
                        item_id: item.id.clone(),
                        embedding,
                        acknowledged,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let alignment_required_count = dataset
        .items
        .iter()
        .filter(|item| item.content_hash.is_some() && !item.caption.text.trim().is_empty())
        .count();
    let alignments: Vec<ItemCaptionAlignment> = sidecar
        .as_ref()
        .map(|sidecar| {
            dataset
                .items
                .iter()
                .filter_map(|item| {
                    let content_hash = item.content_hash.as_deref()?;
                    if item.caption.text.trim().is_empty() {
                        return None;
                    }
                    let image_embedding = sidecar.embeddings.get(content_hash)?.clone();
                    let caption_digest = caption_hash(&item.caption.text);
                    let text_key = dataset_text_embedding_key(content_hash, &caption_digest);
                    let text_embedding = sidecar.text_embeddings.get(&text_key)?.clone();
                    let acknowledged = item
                        .quality_ack
                        .as_ref()
                        .map(|ack| {
                            ack.effective_checks_for_caption(
                                item.content_hash.as_deref(),
                                Some(caption_digest.as_str()),
                            )
                        })
                        .unwrap_or_default();
                    Some(ItemCaptionAlignment {
                        item_id: item.id.clone(),
                        image_embedding,
                        text_embedding,
                        acknowledged,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    // A sidecar with no current item matching it (every image changed since the analysis) is not
    // Tier-1 data — fall back to Tier-0 only rather than a misleading 1.0 diversity.
    let tier1 = (!embeddings.is_empty())
        .then(|| evaluate_tier1(&embeddings, &Tier1Thresholds::for_kind(&context.kind)));
    // Caption alignment is a dataset-level readout; a partial sidecar (some captions stale/missing)
    // stays absent rather than making one fresh pair look like whole-dataset coverage.
    let alignment = (alignment_required_count > 0 && alignments.len() == alignment_required_count)
        .then(|| evaluate_caption_alignment(&alignments, &CaptionAlignmentThresholds::default()))
        .flatten();
    // Aesthetic (sc-6537): STYLE datasets only — score the same embeddings with the bundled LAION
    // predictor. Person/object never get an aesthetic sub-score or flag (documented bias).
    let aesthetic = if context.kind == DatasetKind::Style {
        evaluate_aesthetic(
            &embeddings,
            aesthetic_predictor(),
            &context.kind,
            &AestheticThresholds::default(),
        )
    } else {
        None
    };
    // Face stack (sc-6538): PERSON datasets only. If the worker face pass has persisted a face
    // sidecar, fold its identity-consistency + subject-prominence findings into the report; each
    // item's dismissed checks (sc-6534) carry through, content-hash-keyed (a face flag is not
    // caption-dependent). Non-person / no sidecar → `None` → the identity sub-score + flags stay
    // untouched. A sidecar that matches no current item (every image changed) yields an empty list
    // and falls back to no findings, exactly like the Tier-1 fold.
    let identity = if context.kind == DatasetKind::Person {
        let faces = store.read_dataset_faces(project_id, dataset_id)?;
        let face_items: Vec<FaceItem> = faces
            .as_ref()
            .map(|faces| {
                dataset
                    .items
                    .iter()
                    .filter_map(|item| {
                        let content_hash = item.content_hash.as_deref()?;
                        let record = faces.records.get(content_hash)?;
                        let acknowledged = item
                            .quality_ack
                            .as_ref()
                            .map(|ack| ack.effective_checks(item.content_hash.as_deref()))
                            .unwrap_or_default();
                        Some(FaceItem {
                            item_id: item.id.clone(),
                            embedding: record.embedding.clone(),
                            face_fraction: record.face_fraction,
                            acknowledged,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        (!face_items.is_empty())
            .then(|| evaluate_identity(&face_items, &IdentityThresholds::default_person()))
    } else {
        None
    };

    let mut report = compute_readiness(
        &items,
        &decode_failed,
        context.bucket_edge,
        context.min_items,
        &context.thresholds,
        tier1.as_ref(),
        alignment.as_ref(),
        aesthetic.as_ref(),
        identity.as_ref(),
    );
    // Echo the resolved kind so the client branches its kind-aware recommendations on the same
    // source of truth that already shaped the gate/flags (sc-6540).
    report.kind = Some(context.kind.clone());

    Ok(report)
}

pub(crate) async fn update_training_dataset(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<TrainingDatasetUpdateInput>,
) -> Result<Json<TrainingDataset>, ApiError> {
    use sceneworks_core::training_store::{
        has_pending_catalog_video_removals, is_catalog_video_dataset,
    };

    let load_dataset = || {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        project_call(state.clone(), move |store| {
            store.get_training_dataset(&project_id, &dataset_id)
        })
    };
    let catalog_video = is_catalog_video_dataset(&load_dataset().await?);
    let submission_guard = if catalog_video {
        let guard = crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
        let current = load_dataset().await?;
        let removes_clips = payload.items.as_ref().is_some_and(|items| {
            let retained = items
                .iter()
                .filter_map(|item| item.id.as_deref())
                .collect::<std::collections::HashSet<_>>();
            current
                .items
                .iter()
                .any(|item| !retained.contains(item.id.as_str()))
        });
        if (removes_clips || has_pending_catalog_video_removals(&current))
            && crate::scope_transfers::dataset_has_unfinished_jobs(&state, &project_id, &dataset_id)
                .await?
        {
            return Err(ApiError::conflict("Wait for this dataset's queued or running jobs to finish before removing video clips."));
        }
        Some(guard)
    } else {
        None
    };
    let config = state.settings.config_dir.clone();
    #[cfg(test)]
    let update_hook = state
        .test_hooks
        .catalog_video_before_dataset_update_once
        .lock()
        .take();
    Ok(Json(
        project_call(state, move |store| {
            // The blocking mutation can outlive the request that started it.
            let _submission_guard = submission_guard;
            #[cfg(test)]
            let _test_scope = update_hook.map(|hook| hook.pause());
            if catalog_video {
                crate::catalogs::update_catalog_video_dataset(
                    &config,
                    &store,
                    &project_id,
                    &dataset_id,
                    payload,
                )
            } else {
                store.update_training_dataset(&project_id, &dataset_id, payload)
            }
        })
        .await?,
    ))
}

/// Add library images after an image dataset's current items without re-sending them (the Asset
/// Library's "add to dataset" action). Assets the dataset already holds are reported as skipped.
pub(crate) async fn append_training_dataset_items(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<TrainingDatasetAppendItemsInput>,
) -> Result<Json<TrainingDatasetAppendItemsResult>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.append_training_dataset_items(&project_id, &dataset_id, payload)
        })
        .await?,
    ))
}

pub(crate) async fn batch_rename_training_dataset_items(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<TrainingDatasetBatchRenameInput>,
) -> Result<Json<TrainingDataset>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.batch_rename_training_dataset_items(&project_id, &dataset_id, payload)
        })
        .await?,
    ))
}

pub(crate) async fn write_training_dataset_caption_sidecars(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<TrainingDatasetCaptionSidecarsInput>,
) -> Result<Json<TrainingCaptionSidecarsResult>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.write_training_dataset_caption_sidecars(&project_id, &dataset_id, payload)
        })
        .await?,
    ))
}

pub(crate) async fn create_training_dataset_caption_job(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<TrainingCaptionJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    validate_training_caption_job_request(&payload)?;
    let (dataset, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;
    if dataset.items.is_empty() {
        return Err(ApiError::bad_request(
            "Training dataset has no items to caption.",
        ));
    }
    // sc-2025: a per-image Re-Caption targets specific item ids and always
    // recaptions them; otherwise the dataset-wide recaption/missing rule applies.
    let target_ids: Option<std::collections::HashSet<&str>> = payload
        .item_ids
        .as_ref()
        .map(|ids| ids.iter().map(String::as_str).collect());
    let request_trigger_words = payload
        .trigger_words
        .iter()
        .map(|word| word.trim().to_owned())
        .collect::<Vec<_>>();
    let items = dataset
        .items
        .iter()
        .filter(|item| match &target_ids {
            Some(ids) => ids.contains(item.id.as_str()),
            None => payload.recaption || item.caption.text.trim().is_empty(),
        })
        .map(|item| {
            // sc-24829: an item with no trigger words of its own takes the request's.
            let own_words = item
                .caption
                .trigger_words
                .iter()
                .any(|word| !word.trim().is_empty());
            let trigger_words = if own_words {
                item.caption.trigger_words.clone()
            } else {
                request_trigger_words.clone()
            };
            json!({
                "itemId": item.id.clone(),
                "imagePath": dataset_root.join(&item.path).display().to_string(),
                "existingCaption": item.caption.text.clone(),
                "triggerWords": trigger_words,
            })
        })
        .collect::<Vec<_>>();
    if items.is_empty() {
        return Err(ApiError::bad_request(
            "No dataset items need captions. Enable recaption to overwrite existing captions.",
        ));
    }
    // sc-24829: a trigger-only caption IS the trigger words, so an image without any would be
    // written an empty caption. Refuse up front, naming how many images are missing them.
    let trigger_only = payload.mode == CaptionMode::TriggerOnly;
    if trigger_only {
        let missing = items
            .iter()
            .filter(|item| {
                !item["triggerWords"].as_array().is_some_and(|words| {
                    words
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|word| !word.trim().is_empty())
                })
            })
            .count();
        if missing > 0 {
            return Err(training_field_error(
                "triggerWords",
                format!(
                    "Caption mode triggerOnly needs trigger words on every image; {missing} image(s) have none."
                ),
            ));
        }
    }
    let options = serde_json::to_value(payload.options)
        .map_err(|error| ApiError::internal(format!("caption options serialize: {error}")))?;
    let captioner = payload.captioner.trim().to_owned();
    let model_name_or_path = payload.model_name_or_path.trim().to_owned();
    let requested_gpu = payload.requested_gpu;
    let variant = payload.variant;
    let mut job_payload = match json!({
        "provider": "training",
        "kind": "training_caption",
        "captioner": captioner,
        "modelNameOrPath": model_name_or_path,
        "projectId": project_id.clone(),
        "datasetId": dataset.id,
        "datasetVersion": dataset.version,
        "datasetRoot": dataset_root.display().to_string(),
        "recaption": payload.recaption,
        "mode": payload.mode,
        "options": options,
        "items": items,
    }) {
        Value::Object(map) => map,
        _ => return Err(ApiError::internal("caption job payload must be an object")),
    };
    // A trigger-only job loads no captioner (sc-24829), so it carries no model source — the same
    // model-free exemption the worker's runtime-source guard applies to it.
    if !trigger_only {
        if captioner == sceneworks_core::loop_utility::CAPTIONER {
            let tier = sceneworks_core::loop_utility::tier(variant.as_deref())
                .map_err(|message| training_field_error("variant", message))?;
            crate::loop_utility::ensure_tier_installed(&state, tier).await?;
            job_payload.insert("variant".to_owned(), json!(tier));
        }
        crate::model_sources::ensure_runtime_model_sources(
            &state,
            &JobType::TrainingCaption,
            &mut job_payload,
        )
        .await?;
    }
    let memory_warning = crate::jobs::evaluate_submit_memory_warning(
        &state,
        &JobType::TrainingCaption,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let admitted = portable_training_binding(
        &state,
        &JobType::TrainingCaption,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        store.create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::TrainingCaption,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu,
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning,
            },
            None,
            None,
            portable_binding.as_ref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

const MAX_PARQUET_IMPORT_CONCURRENCY: usize = 64;
const MAX_PARQUET_FILTER_TERMS: usize = 32;
const MAX_PARQUET_FILTER_TERM_CHARS: usize = 64;

fn validate_parquet_import_request(
    payload: &DatasetParquetImportJobRequest,
) -> Result<std::path::PathBuf, ApiError> {
    if payload.max_items == 0
        || payload.max_items > sceneworks_core::contracts::MAX_DATASET_PARQUET_IMPORT_ITEMS
    {
        return Err(ApiError::bad_request(format!(
            "Parquet maxItems must be between 1 and {}.",
            sceneworks_core::contracts::MAX_DATASET_PARQUET_IMPORT_ITEMS
        )));
    }
    if payload.min_edge > 8192 {
        return Err(ApiError::bad_request(
            "Parquet minEdge must be between 0 and 8192.",
        ));
    }
    if payload.concurrency == 0 || payload.concurrency > MAX_PARQUET_IMPORT_CONCURRENCY {
        return Err(ApiError::bad_request(format!(
            "Parquet concurrency must be between 1 and {MAX_PARQUET_IMPORT_CONCURRENCY}."
        )));
    }
    for (label, column) in [
        ("urlColumn", payload.url_column.trim()),
        ("captionColumn", payload.caption_column.trim()),
    ] {
        if column.is_empty() || column.chars().count() > 128 {
            return Err(ApiError::bad_request(format!(
                "Parquet {label} must contain between 1 and 128 characters."
            )));
        }
    }
    for (label, terms) in [
        ("captionIncludes", &payload.caption_includes),
        ("captionExcludes", &payload.caption_excludes),
    ] {
        if terms.len() > MAX_PARQUET_FILTER_TERMS
            || terms.iter().any(|term| {
                term.trim().is_empty()
                    || term.trim().chars().count() > MAX_PARQUET_FILTER_TERM_CHARS
            })
        {
            return Err(ApiError::bad_request(format!(
                "Parquet {label} accepts at most {MAX_PARQUET_FILTER_TERMS} non-empty terms of up to {MAX_PARQUET_FILTER_TERM_CHARS} characters."
            )));
        }
    }
    // Named caption columns become item caption FIELD names, so they follow the store's field-name
    // rule (non-empty, no surrounding whitespace, at most 64 characters) and must be distinct.
    if payload.caption_field_columns.len() > 16 {
        return Err(ApiError::bad_request(
            "Parquet captionFieldColumns accepts at most 16 columns.",
        ));
    }
    let mut seen_columns = std::collections::BTreeSet::new();
    for column in &payload.caption_field_columns {
        if column.trim().is_empty()
            || column.trim() != column
            || column.chars().count() > 64
            || !seen_columns.insert(column.as_str())
        {
            return Err(ApiError::bad_request(format!(
                "Parquet captionFieldColumns entries must be distinct column names of 1 to 64 \
                 characters with no surrounding whitespace (got {column:?})."
            )));
        }
    }
    let source = std::path::PathBuf::from(payload.source_path.trim());
    if !source.is_absolute() {
        return Err(ApiError::bad_request(
            "Parquet sourcePath must be absolute.",
        ));
    }
    let source = std::fs::canonicalize(&source).map_err(|error| {
        ApiError::bad_request(format!("Parquet sourcePath is unavailable: {error}"))
    })?;
    let metadata = std::fs::metadata(&source).map_err(|_| {
        ApiError::bad_request("Parquet sourcePath must point to a file or directory.")
    })?;
    if !metadata.is_file() && !metadata.is_dir() {
        return Err(ApiError::bad_request(
            "Parquet sourcePath must point to a file or directory.",
        ));
    }
    if metadata.is_file()
        && !source
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| value.eq_ignore_ascii_case("parquet"))
    {
        return Err(ApiError::bad_request(
            "Parquet sourcePath file must end in .parquet.",
        ));
    }
    Ok(source)
}

/// Queue a resumable materialization pass for LAION-style URL/caption Parquet shards.
/// Import is separate from ControlNet training so Dataset Doctor can inspect the local targets
/// before the expensive condition-render + training run.
pub(crate) async fn create_training_dataset_parquet_import_job(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    connect_info: Option<axum::extract::ConnectInfo<std::net::SocketAddr>>,
    ApiJson(payload): ApiJson<DatasetParquetImportJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    auth::local_only(connect_info.map(|axum::extract::ConnectInfo(addr)| addr))?;
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    let (payload, source_path) = tokio::task::spawn_blocking(move || {
        let source_path = validate_parquet_import_request(&payload)?;
        Ok::<_, ApiError>((payload, source_path))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))??;
    let (dataset, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;
    if !dataset.items.is_empty() {
        return Err(ApiError::bad_request(
            "Parquet import currently requires an empty dataset.",
        ));
    }
    let project_root = dataset_root
        .ancestors()
        .nth(3)
        .ok_or_else(|| ApiError::internal("training dataset root has an invalid layout"))?
        .to_path_buf();
    let mut job_payload = match json!({
        "provider": "training",
        "kind": "dataset_parquet_import",
        "projectId": project_id.clone(),
        "datasetId": dataset.id,
        "datasetName": dataset.name,
        "datasetVersion": dataset.version,
        "projectRoot": project_root.display().to_string(),
        "datasetRoot": dataset_root.display().to_string(),
        "sourcePath": source_path.display().to_string(),
        "urlColumn": payload.url_column.trim(),
        "captionColumn": payload.caption_column.trim(),
        "maxItems": payload.max_items,
        "minEdge": payload.min_edge,
        "concurrency": payload.concurrency,
        "captionIncludes": payload.caption_includes.iter().map(|term| term.trim()).collect::<Vec<_>>(),
        "captionExcludes": payload.caption_excludes.iter().map(|term| term.trim()).collect::<Vec<_>>(),
        "captionFieldColumns": payload.caption_field_columns,
    }) {
        Value::Object(map) => map,
        _ => {
            return Err(ApiError::internal(
                "Parquet import payload must be an object",
            ));
        }
    };
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &JobType::DatasetParquetImport,
        &mut job_payload,
    )
    .await?;
    let admitted =
        portable_training_binding(&state, &JobType::DatasetParquetImport, &job_payload, "auto")
            .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        store.create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::DatasetParquetImport,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning: None,
            },
            None,
            None,
            portable_binding.as_ref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DatasetParquetImportFinalizeRequest {
    pub(crate) job_id: String,
    pub(crate) dataset_version: u32,
    pub(crate) items: Vec<sceneworks_core::training_store::TrainingDatasetItemInput>,
}

/// Commit a worker's fully materialized import. Every item must resolve below the dataset's
/// job-scoped staging directory, preventing this worker-only endpoint from becoming an arbitrary
/// local-file copier.
pub(crate) async fn finalize_training_dataset_parquet_import(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetParquetImportFinalizeRequest>,
) -> Result<Json<TrainingDataset>, ApiError> {
    if payload.items.is_empty() {
        return Err(ApiError::bad_request(
            "Parquet import produced no usable images.",
        ));
    }
    if payload.items.len() > sceneworks_core::contracts::MAX_DATASET_PARQUET_IMPORT_ITEMS {
        return Err(ApiError::bad_request(
            "Parquet import contains too many items.",
        ));
    }
    let (dataset, dataset_root, _) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;
    if dataset.version != payload.dataset_version {
        return Err(ApiError::conflict(format!(
            "Dataset changed during Parquet import (expected version {}, found {}).",
            payload.dataset_version, dataset.version
        )));
    }
    if !dataset.items.is_empty() {
        return Err(ApiError::conflict(
            "Dataset is no longer empty; Parquet import was not applied.",
        ));
    }
    if !payload.job_id.starts_with("job_")
        || !payload
            .job_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    {
        return Err(ApiError::bad_request("Invalid Parquet import jobId."));
    }
    let staging_root = dataset_root.join("parquet-imports").join(&payload.job_id);
    let project_root = dataset_root
        .ancestors()
        .nth(3)
        .ok_or_else(|| ApiError::internal("training dataset root has an invalid layout"))?
        .to_path_buf();
    let expected_version = payload.dataset_version;
    let items = payload.items;
    #[cfg(test)]
    let test_gate = state
        .test_hooks
        .parquet_finalize_before_validation_once
        .lock()
        .take();
    let items = tokio::task::spawn_blocking(move || {
        #[cfg(test)]
        let _test_scope = test_gate.map(|gate| gate.pause());
        let canonical_staging = std::fs::canonicalize(&staging_root).map_err(|error| {
            ApiError::bad_request(format!(
                "Parquet import staging directory is unavailable: {error}"
            ))
        })?;
        for item in &items {
            let relative = item
                .path
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("Parquet import item path is required."))?;
            let candidate = project_root.join(relative);
            let canonical = std::fs::canonicalize(&candidate).map_err(|error| {
                ApiError::bad_request(format!("Parquet import item is unavailable: {error}"))
            })?;
            if !canonical.starts_with(&canonical_staging) || !canonical.is_file() {
                return Err(ApiError::bad_request(
                    "Parquet import item path escapes its job staging directory.",
                ));
            }
        }
        Ok::<_, ApiError>(items)
    })
    .await
    .map_err(|error| ApiError::internal(format!("Parquet validation task failed: {error}")))??;
    let dataset = project_call(state, move |store| {
        store.finalize_training_dataset_import(&project_id, &dataset_id, expected_version, items)
    })
    .await?;
    Ok(Json(dataset))
}

/// Enqueue a Dataset Doctor CLIP-embedding analysis job over a training dataset (sc-6535).
/// Mirrors [`create_training_dataset_caption_job`]: build a per-item work list (item id + absolute
/// image path + content hash) and create a GPU-routed `dataset_analysis` job. The Rust/MLX worker
/// runs the `clip_vit_l14` embedder once it advertises the capability (after the cross-repo re-pin);
/// until then the job stays queued.
pub(crate) async fn create_training_dataset_analysis_job(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetAnalysisJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    validate_dataset_analysis_job_request(&payload)?;
    let (dataset, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;
    if dataset.items.is_empty() {
        return Err(ApiError::bad_request(
            "Training dataset has no items to analyze.",
        ));
    }
    // No item_ids → analyze the whole dataset; otherwise just the named items.
    let target_ids: Option<std::collections::HashSet<&str>> = payload
        .item_ids
        .as_ref()
        .map(|ids| ids.iter().map(String::as_str).collect());
    let items = dataset
        .items
        .iter()
        .filter(|item| match &target_ids {
            Some(ids) => ids.contains(item.id.as_str()),
            None => true,
        })
        .map(|item| {
            let caption_text = item.caption.text.clone();
            let caption_hash = sceneworks_core::dataset_quality::caption_hash(&caption_text);
            json!({
                "itemId": item.id.clone(),
                "imagePath": dataset_root.join(&item.path).display().to_string(),
                "contentHash": item.content_hash.clone(),
                "captionText": caption_text,
                "captionHash": caption_hash,
            })
        })
        .collect::<Vec<_>>();
    if items.is_empty() {
        return Err(ApiError::bad_request(
            "No matching dataset items to analyze.",
        ));
    }
    let embedder = payload.embedder;
    let model_name_or_path = payload.model_name_or_path;
    let requested_gpu = payload.requested_gpu;
    let mut job_payload = match json!({
        "provider": "training",
        "kind": "dataset_analysis",
        "embedder": embedder,
        "modelNameOrPath": model_name_or_path,
        "projectId": project_id.clone(),
        "datasetId": dataset.id,
        "datasetVersion": dataset.version,
        "datasetRoot": dataset_root.display().to_string(),
        "items": items,
    }) {
        Value::Object(map) => map,
        _ => {
            return Err(ApiError::internal(
                "dataset analysis job payload must be an object",
            ));
        }
    };
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &JobType::DatasetAnalysis,
        &mut job_payload,
    )
    .await?;
    let admitted = portable_training_binding(
        &state,
        &JobType::DatasetAnalysis,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        store.create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::DatasetAnalysis,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu,
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning: None,
            },
            None,
            None,
            portable_binding.as_ref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

pub(crate) fn validate_dataset_analysis_job_request(
    payload: &DatasetAnalysisJobRequest,
) -> Result<(), ApiError> {
    if payload.embedder.trim() != "clip_vit_l14" {
        return Err(ApiError::bad_request(
            "Unsupported dataset analysis embedder. Use clip_vit_l14.",
        ));
    }
    Ok(())
}

/// Enqueue a Dataset Doctor face-embedding pass over a training dataset (sc-6538). Mirrors
/// [`create_training_dataset_analysis_job`]: build a per-item work list (item id, absolute image path,
/// content hash) and create a GPU-routed `dataset_face_analysis` job. The worker runs the native
/// SCRFD+ArcFace stack once it advertises the capability (sc-6538 slice 4b); until then the job stays
/// queued. The web only offers this for Person datasets (the readiness fold consumes the sidecar only
/// for Person), so there is no server-side kind gate — a stray run just produces ignored records.
pub(crate) async fn create_training_dataset_face_analysis_job(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetFaceAnalysisJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    let (dataset, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;
    if dataset.items.is_empty() {
        return Err(ApiError::bad_request(
            "Training dataset has no items to analyze.",
        ));
    }
    // No item_ids → analyze the whole dataset; otherwise just the named items.
    let target_ids: Option<std::collections::HashSet<&str>> = payload
        .item_ids
        .as_ref()
        .map(|ids| ids.iter().map(String::as_str).collect());
    let items = dataset
        .items
        .iter()
        .filter(|item| match &target_ids {
            Some(ids) => ids.contains(item.id.as_str()),
            None => true,
        })
        .map(|item| {
            json!({
                "itemId": item.id.clone(),
                "imagePath": dataset_root.join(&item.path).display().to_string(),
                "contentHash": item.content_hash.clone(),
            })
        })
        .collect::<Vec<_>>();
    if items.is_empty() {
        return Err(ApiError::bad_request(
            "No matching dataset items to analyze.",
        ));
    }
    let requested_gpu = payload.requested_gpu;
    let mut job_payload = match json!({
        "provider": "training",
        "kind": "dataset_face_analysis",
        "projectId": project_id.clone(),
        "datasetId": dataset.id,
        "datasetVersion": dataset.version,
        "datasetRoot": dataset_root.display().to_string(),
        "items": items,
    }) {
        Value::Object(map) => map,
        _ => {
            return Err(ApiError::internal(
                "dataset face analysis job payload must be an object",
            ));
        }
    };
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &JobType::DatasetFaceAnalysis,
        &mut job_payload,
    )
    .await?;
    let admitted = portable_training_binding(
        &state,
        &JobType::DatasetFaceAnalysis,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        store.create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::DatasetFaceAnalysis,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu,
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning: None,
            },
            None,
            None,
            portable_binding.as_ref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// Persist the analysis worker's computed CLIP embeddings to the dataset's content-hash-keyed
/// sidecar (sc-6535) — the embedding-side analog of `write_training_dataset_caption_sidecars`. A
/// metadata write: it does not bump the dataset version. Returns the count stored.
pub(crate) async fn write_training_dataset_analysis_embeddings(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetEmbeddingsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mut image_embeddings = std::collections::BTreeMap::new();
    let mut text_embeddings = std::collections::BTreeMap::new();
    for record in payload.items {
        image_embeddings.insert(record.content_hash.clone(), record.embedding);
        match (record.caption_hash, record.text_embedding) {
            (Some(caption_hash), Some(text_embedding)) if !caption_hash.trim().is_empty() => {
                if let Some(image_embedding) = image_embeddings.get(&record.content_hash) {
                    if image_embedding.len() != text_embedding.len() {
                        return Err(ApiError::bad_request(
                            "textEmbedding length must match embedding length.",
                        ));
                    }
                }
                text_embeddings.insert(
                    sceneworks_core::dataset_quality::dataset_text_embedding_key(
                        &record.content_hash,
                        caption_hash.trim(),
                    ),
                    text_embedding,
                );
            }
            (None, None) => {}
            _ => {
                return Err(ApiError::bad_request(
                    "Text embedding records require both captionHash and textEmbedding.",
                ));
            }
        }
    }
    let embeddings = sceneworks_core::dataset_quality::DatasetEmbeddings {
        space: payload.space,
        embeddings: image_embeddings,
        text_embeddings,
    };
    let stored = embeddings.embeddings.len();
    let stored_text = embeddings.text_embeddings.len();
    project_call(state, move |store| {
        let mut merged = embeddings;
        if let Some(existing) = store.read_dataset_embeddings(&project_id, &dataset_id)? {
            if existing.space == merged.space {
                let mut image_embeddings = existing.embeddings;
                image_embeddings.extend(std::mem::take(&mut merged.embeddings));
                let mut text_embeddings = existing.text_embeddings;
                text_embeddings.extend(std::mem::take(&mut merged.text_embeddings));
                merged.embeddings = image_embeddings;
                merged.text_embeddings = text_embeddings;
            }
        }
        store.write_dataset_embeddings(&project_id, &dataset_id, &merged)
    })
    .await?;
    Ok(Json(json!({ "stored": stored, "storedText": stored_text })))
}

/// Persist the worker face pass's largest-face records to the dataset's content-hash-keyed sidecar
/// (sc-6538) — the face-stack analog of `write_training_dataset_analysis_embeddings`. A metadata
/// write: it does not bump the dataset version. Records merge into any existing sidecar of the same
/// space, so a partial re-run (only the changed items) updates in place. Returns the count stored.
pub(crate) async fn write_training_dataset_face_embeddings(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetFaceRecordsBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mut records = std::collections::BTreeMap::new();
    for record in payload.items {
        records.insert(
            record.content_hash,
            sceneworks_core::dataset_quality::FaceRecord {
                embedding: record.embedding,
                face_fraction: record.face_fraction,
            },
        );
    }
    let faces = sceneworks_core::dataset_quality::DatasetFaceRecords {
        space: payload.space,
        records,
    };
    let stored = faces.records.len();
    project_call(state, move |store| {
        let mut merged = faces;
        if let Some(existing) = store.read_dataset_faces(&project_id, &dataset_id)? {
            if existing.space == merged.space {
                let mut records = existing.records;
                records.extend(std::mem::take(&mut merged.records));
                merged.records = records;
            }
        }
        store.write_dataset_faces(&project_id, &dataset_id, &merged)
    })
    .await?;
    Ok(Json(json!({ "stored": stored })))
}

/// The segmentation space recorded on subject masks POSTed by the worker (sc-2126).
pub(crate) const SUBJECT_MASK_SPACE: &str = "sam3-person";

/// Enqueue SAM3 subject-mask generation over a training dataset (sc-2126). Builds the per-item work
/// list (item id, absolute image path, content hash — legacy items get their hash backfilled) and
/// creates a GPU-routed `dataset_subject_mask` job, which routes to any worker advertising the SAM3
/// `image_segment` capability. The worker POSTs the masks back to `/subject-masks`.
pub(crate) async fn create_training_dataset_subject_mask_job(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetSubjectMaskJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    let item_ids = payload.item_ids.clone();
    let (dataset, targets, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| {
            let (targets, root, project_name) = store.training_dataset_subject_mask_targets(
                &project_id,
                &dataset_id,
                item_ids.as_deref(),
            )?;
            let dataset = store.get_training_dataset(&project_id, &dataset_id)?;
            Ok((dataset, targets, root, project_name))
        }
    })
    .await?;
    if targets.is_empty() {
        return Err(ApiError::bad_request(
            "Training dataset has no images to mask.",
        ));
    }
    let items = targets
        .iter()
        .map(|target| {
            json!({
                "itemId": target.item_id,
                "imagePath": target.image_path.display().to_string(),
                "contentHash": target.content_hash,
            })
        })
        .collect::<Vec<_>>();
    let requested_gpu = payload.requested_gpu;
    let mut job_payload = match json!({
        "provider": "training",
        "kind": "dataset_subject_mask",
        "projectId": project_id.clone(),
        "datasetId": dataset.id,
        "datasetName": dataset.name,
        "datasetVersion": dataset.version,
        "datasetRoot": dataset_root.display().to_string(),
        "items": items,
    }) {
        Value::Object(map) => map,
        _ => {
            return Err(ApiError::internal(
                "dataset subject mask job payload must be an object",
            ));
        }
    };
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &JobType::DatasetSubjectMask,
        &mut job_payload,
    )
    .await?;
    let memory_warning = crate::jobs::evaluate_submit_memory_warning(
        &state,
        &JobType::DatasetSubjectMask,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let admitted = portable_training_binding(
        &state,
        &JobType::DatasetSubjectMask,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        store.create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::DatasetSubjectMask,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu,
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning,
            },
            None,
            None,
            portable_binding.as_ref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// Enqueue a dataset prompt-batch describe (SW-7082): the Vision Captioner, JoyCaption (SW-7083) or
/// a tiered describer at a tier describes each image of the dataset (or of `itemIds`, in
/// dataset order) as seven JSON fields plus its pixel size; `fitTo` and `condenseRows` add or run
/// only the condensing step. The job routes by the capability of its model (`prompt_refine` for
/// the Vision Captioner-class describers, `training_caption` for JoyCaption). The worker
/// appends the fixed JSON output contract to the describing instruction, so `prompt` carries only
/// the user's instruction.
pub(crate) async fn create_training_dataset_batch_describe_job(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetBatchDescribeJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    let (model, tier, prompt) = validate_batch_describe_request(&payload)?;
    let fit_to = match payload
        .fit_to
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
    {
        Some(id) => {
            let entry = crate::models::resolve_model_manifest_entry(&state, id).await?;
            Some((id.to_owned(), fit_to_target_entry(id, entry)?))
        }
        None => None,
    };
    let condense_rows = validate_condense_rows(&payload, fit_to.is_some())?;
    let (dataset, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;
    let item_ids = condense_rows
        .as_ref()
        .map(|rows| rows.keys().cloned().collect::<Vec<_>>());
    let mut items = batch_describe_items(
        &dataset,
        &dataset_root,
        item_ids.as_deref().or(payload.item_ids.as_deref()),
    )?;
    if let Some(rows) = &condense_rows {
        for item in &mut items {
            let row = item
                .get("itemId")
                .and_then(Value::as_str)
                .and_then(|id| rows.get(id));
            if let (Some(object), Some(row)) = (item.as_object_mut(), row) {
                object.insert("fields".to_owned(), json!(row.fields));
                object.insert("width".to_owned(), json!(row.width));
                object.insert("height".to_owned(), json!(row.height));
                object.insert("notice".to_owned(), json!(row.notice));
                if payload.measure_only {
                    object.insert("condensedText".to_owned(), json!(row.condensed_text));
                }
            }
        }
    }
    let mut job_payload = match json!({
        "provider": "training",
        "kind": "dataset_batch_describe",
        "reviewMode": payload.review_mode,
        "model": model,
        "projectId": project_id.clone(),
        "datasetId": dataset.id,
        "datasetName": dataset.name,
        "datasetVersion": dataset.version,
        "datasetRoot": dataset_root.display().to_string(),
        "items": items,
    }) {
        Value::Object(map) => map,
        _ => {
            return Err(ApiError::internal(
                "dataset batch describe job payload must be an object",
            ))
        }
    };
    // A tiered describer carries its tier on every request mode: a condense-only job reloads the
    // tier the row was described with, never the default.
    if let Some(tier) = tier {
        job_payload.insert("variant".to_owned(), json!(tier));
    }
    // A full describe starts a new table, even if it stops before its first result. Persist
    // that boundary with the job so reopening cannot fill gaps from an earlier model/run.
    // Subset retries, condensing and measuring keep the current table's other rows.
    if payload.item_ids.is_none() && condense_rows.is_none() {
        job_payload.insert("resetPreviousResults".to_owned(), json!(true));
    }
    if let Some(prompt) = prompt.filter(|_| condense_rows.is_none()) {
        job_payload.insert("prompt".to_owned(), json!(prompt));
    }
    if !payload.prompt_exclusions.is_empty() {
        job_payload.insert(
            "promptExclusions".to_owned(),
            json!(payload.prompt_exclusions),
        );
    }
    if let Some((id, entry)) = fit_to {
        // A projection of the target's own catalog entry, so the worker reads the limit (and
        // finds the target's tokenizer) from the server's catalog, never from a client number.
        // It is not a model the job loads, so it rides outside the model-source carriers.
        job_payload.insert("fitTo".to_owned(), json!(id));
        job_payload.insert("fitToManifestEntry".to_owned(), fit_to_projection(&entry));
    }
    if condense_rows.is_some() {
        let mode = if payload.measure_only {
            "measureOnly"
        } else {
            "condenseOnly"
        };
        job_payload.insert(mode.to_owned(), json!(true));
    }
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &JobType::DatasetBatchDescribe,
        &mut job_payload,
    )
    .await?;
    // Describe and condense-only jobs load the tier, so it must be installed. A model-free job
    // (measure-only) loads no describer and carries no source, the same rule the source
    // preparation above and the claim gate apply.
    let model_free = sceneworks_core::model_artifacts::portable_binding::model_free_job(
        &JobType::DatasetBatchDescribe,
        &job_payload,
    );
    if let Some(tier) = tier.filter(|_| !model_free) {
        if model == sceneworks_core::loop_utility::MODEL_REPO {
            crate::loop_utility::ensure_tier_installed(&state, tier).await?;
        } else if let Some(describer) =
            sceneworks_core::dataset_batch_describe::tiered_describer(Some(model))
        {
            ensure_describe_tier_installed(
                &state.settings.data_dir,
                &job_payload,
                describer,
                tier,
            )?;
        }
    }
    let requested_gpu = payload.requested_gpu;
    let memory_warning = crate::jobs::evaluate_submit_memory_warning(
        &state,
        &JobType::DatasetBatchDescribe,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    // Freeze the exact source each worker route loads (for a tiered describer, that tier's row on
    // that platform) now, like the other dataset jobs, so a claim runs only what was admitted.
    let admitted = portable_training_binding(
        &state,
        &JobType::DatasetBatchDescribe,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        store.create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::DatasetBatchDescribe,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu,
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning,
            },
            None,
            None,
            portable_binding.as_ref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// The most describe jobs one page of a dataset's history lists. Each "Describe" click, re-run and
/// "Describe remaining" is one job; the dialog pages further back while images remain uncovered.
const MAX_LISTED_BATCH_DESCRIBE_JOBS: u32 = 200;

/// A page of a dataset's batch describe jobs, newest first (`offset`, `limit`). The Create Prompt
/// Batch dialog reads their stored result items to rebuild its table when it reopens, after a
/// restart included.
pub(crate) async fn list_training_dataset_batch_describe_jobs(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    Query(query): Query<crate::dto::BatchDescribeJobsQuery>,
) -> Result<Json<Vec<JobSnapshot>>, ApiError> {
    let unfinished = query.unfinished.unwrap_or(false);
    let offset = query.offset.unwrap_or(0);
    let limit = query
        .limit
        .unwrap_or(MAX_LISTED_BATCH_DESCRIBE_JOBS)
        .clamp(1, MAX_LISTED_BATCH_DESCRIBE_JOBS);
    let jobs = store_call(state, move |store, _timeout| {
        store.list_dataset_batch_describe_jobs(&project_id, &dataset_id, unfinished, offset, limit)
    })
    .await?;
    Ok(Json(public_job_snapshots(jobs)))
}

/// Validate a batch describe request: the model (absent means the Vision Captioner; JoyCaption is
/// the other accepted describer) and the instruction length, which depends on the model (JoyCaption
/// takes one prompt of at most 4,000 characters, so its instruction is capped lower). Returns the
/// model repo and the trimmed instruction, `None` when the worker's default instruction applies.
pub(crate) fn validate_batch_describe_request(
    payload: &DatasetBatchDescribeJobRequest,
) -> Result<(&'static str, Option<&'static str>, Option<String>), ApiError> {
    use sceneworks_core::dataset_batch_describe::{
        max_describe_prompt_chars, resolve_describe_tier,
    };
    let model = resolve_describe_model(payload.model.as_deref())?;
    payload
        .review_mode
        .validate_for_model(model)
        .map_err(|message| training_field_error("reviewMode", message))?;
    let tier = resolve_describe_tier(Some(model), payload.variant.as_deref())
        .map_err(|message| training_field_error("variant", message))?;
    let prompt = payload
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty());
    let limit = max_describe_prompt_chars(Some(model));
    if prompt.is_some_and(|prompt| prompt.chars().count() > limit) {
        return Err(training_field_error(
            "prompt",
            format!("The describing prompt must be at most {limit} characters for this model."),
        ));
    }
    Ok((model, tier, prompt.map(str::to_owned)))
}

/// Refuse a describe tier this host has not installed, before the job is queued. Each tier is its
/// own download (the q4 and q8 tiers are separate folders of a re-host), so the model being
/// installed in some tier says nothing about the tier the request names. Installed means the
/// tier's pinned revision holds every file its row names, the snapshot the worker loads: another
/// cached revision of the re-host does not count.
fn ensure_describe_tier_installed(
    data_dir: &std::path::Path,
    job_payload: &JsonObject,
    describer: &sceneworks_core::dataset_batch_describe::TieredDescriber,
    tier: &str,
) -> Result<(), ApiError> {
    let Some(entry) = job_payload
        .get("modelManifestEntries")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(describer.model_id))
    else {
        return Err(ApiError::internal(format!(
            "{} {} describe job carries no catalog entry",
            describer.family, describer.size
        )));
    };
    crate::models::ensure_pinned_variant_installed(entry, tier, data_dir, std::env::consts::OS)
}

/// The catalog entry of a "Fit to" target (SW-7163), as `resolve_model_manifest_entry` returned it
/// for `id`: refused when the id is not in the catalog, or its entry declares no
/// `image.maxPromptTokens` or one below `MIN_FIT_TO_PROMPT_TOKENS` (too small to hold every
/// person's pose).
pub(crate) fn fit_to_target_entry(id: &str, entry: Value) -> Result<Value, ApiError> {
    use sceneworks_core::dataset_batch_describe::{prompt_token_limit, MIN_FIT_TO_PROMPT_TOKENS};
    if entry.as_object().is_none_or(|object| object.is_empty()) {
        return Err(training_field_error(
            "fitTo",
            format!("Unknown Fit to model {id:?}."),
        ));
    }
    match prompt_token_limit(&entry) {
        None => Err(training_field_error(
            "fitTo",
            format!("Fit to model {id:?} declares no prompt token limit."),
        )),
        Some(limit) if limit < MIN_FIT_TO_PROMPT_TOKENS => Err(training_field_error(
            "fitTo",
            format!(
                "Fit to model {id:?} reads only {limit} prompt tokens; a Fit to target needs at \
                 least {MIN_FIT_TO_PROMPT_TOKENS} to keep every person's pose."
            ),
        )),
        Some(_) => Ok(entry),
    }
}

/// The part of a target's catalog entry the worker reads: its id, name, adapter (which picks its
/// exact counter), `image` prompt facts, and each download's repository, revision, files and
/// co-requisite flag (where its tokenizer is installed). Job listings carry this, not the entry.
pub(crate) fn fit_to_projection(entry: &Value) -> Value {
    let downloads: Vec<Value> = entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|download| {
            json!({
                "repo": download.get("repo"),
                "revision": download.get("revision"),
                "files": download.get("files"),
                "coRequisite": download.get("coRequisite"),
            })
        })
        .collect();
    json!({
        "id": entry.get("id"),
        "name": entry.get("name"),
        "adapter": entry.get("adapter"),
        "image": {
            "maxPromptTokens": entry.get("image").and_then(|image| image.get("maxPromptTokens")),
            "promptOverflow": entry.get("image").and_then(|image| image.get("promptOverflow")),
        },
        "downloads": downloads,
    })
}

/// A condense-only or measure-only request's rows by item id (SW-7163), `None` for an ordinary
/// describe request. Condensing needs a Fit to target and a describer that condenses (JoyCaption
/// has no text step), takes its items from the rows (so `itemIds` is refused beside them), and
/// accepts at most one row per item. Each field is one of the seven and no longer than a described
/// field can be; a row holds at most `MAX_CONDENSE_ROW_CHARS` across its fields and is never all
/// empty. A measure-only row must carry its edited `condensedText`.
pub(crate) fn validate_condense_rows(
    payload: &DatasetBatchDescribeJobRequest,
    has_fit_to: bool,
) -> Result<Option<std::collections::BTreeMap<String, crate::dto::CondenseRowRequest>>, ApiError> {
    use sceneworks_core::dataset_batch_describe::{
        describer_condenses, DESCRIBE_FIELDS, MAX_CONDENSE_ROW_CHARS, MAX_DESCRIBE_FIELD_CHARS,
    };
    if has_fit_to && !describer_condenses(payload.model.as_deref()) {
        return Err(training_field_error(
            "fitTo",
            "Fit to needs a describer with a text step; JoyCaption rows are not condensed.",
        ));
    }
    let Some(rows) = payload.condense_rows.as_ref() else {
        if payload.measure_only {
            return Err(training_field_error(
                "condenseRows",
                "measureOnly needs condenseRows.",
            ));
        }
        return Ok(None);
    };
    let refuse = |detail: String| Err(training_field_error("condenseRows", detail));
    if !has_fit_to {
        return refuse("condenseRows needs a fitTo target.".to_owned());
    }
    if payload.item_ids.is_some() {
        return refuse("Send condenseRows or itemIds, not both.".to_owned());
    }
    if rows.is_empty() {
        return refuse("condenseRows must hold at least one row.".to_owned());
    }
    let mut by_id = std::collections::BTreeMap::new();
    for row in rows {
        let id = &row.item_id;
        if let Some(name) = row
            .fields
            .keys()
            .find(|name| !DESCRIBE_FIELDS.contains(&name.as_str()))
        {
            return refuse(format!("Row {id} has an unknown field {name:?}."));
        }
        if let Some((name, _)) = row
            .fields
            .iter()
            .find(|(_, text)| text.chars().count() > MAX_DESCRIBE_FIELD_CHARS)
        {
            return refuse(format!(
                "Row {id} field {name:?} is longer than {MAX_DESCRIBE_FIELD_CHARS} characters."
            ));
        }
        let total: usize = row.fields.values().map(|text| text.chars().count()).sum();
        if total > MAX_CONDENSE_ROW_CHARS {
            return refuse(format!(
                "Row {id} has {total} characters across its fields; at most \
                 {MAX_CONDENSE_ROW_CHARS} can be condensed."
            ));
        }
        if row.fields.values().all(|text| text.trim().is_empty()) {
            return refuse(format!("Row {id} has no text in any field to condense."));
        }
        let text_len = |text: &Option<String>| text.as_deref().map_or(0, |t| t.chars().count());
        if text_len(&row.notice) > MAX_DESCRIBE_FIELD_CHARS
            || text_len(&row.condensed_text) > MAX_DESCRIBE_FIELD_CHARS
        {
            return refuse(format!(
                "Row {id} notice or condensed prompt is longer than {MAX_DESCRIBE_FIELD_CHARS} \
                 characters."
            ));
        }
        if payload.measure_only
            && row
                .condensed_text
                .as_deref()
                .is_none_or(|text| text.trim().is_empty())
        {
            return refuse(format!("Row {id} has no condensed prompt to measure."));
        }
        if by_id.insert(id.clone(), row.clone()).is_some() {
            return refuse(format!("Row {id} appears twice."));
        }
    }
    Ok(Some(by_id))
}

/// The describe model a request names: absent or blank is the Vision Captioner; JoyCaption, the
/// tiered describers and Loop are accepted, anything else is refused. Shared by the describe job
/// and the default describing prompt route so both accept exactly the same `model` values.
pub(crate) fn resolve_describe_model(model: Option<&str>) -> Result<&'static str, ApiError> {
    use sceneworks_core::dataset_batch_describe::{
        tiered_describer, tiered_describer_names, JOYCAPTION_REPO, VISION_CAPTIONER_REPO,
    };
    if let Some(describer) = tiered_describer(model) {
        return Ok(describer.repo);
    }
    match model.map(str::trim) {
        None | Some("") | Some(VISION_CAPTIONER_REPO) => Ok(VISION_CAPTIONER_REPO),
        Some(JOYCAPTION_REPO) => Ok(JOYCAPTION_REPO),
        Some(sceneworks_core::loop_utility::MODEL_REPO) => {
            Ok(sceneworks_core::loop_utility::MODEL_REPO)
        }
        Some(other) => Err(training_field_error(
            "model",
            format!(
                "Unsupported describe model {other:?}. Use the Vision Captioner \
                 ({VISION_CAPTIONER_REPO}), JoyCaption ({JOYCAPTION_REPO}), {}, or \
                 SenseNova-Loop-9B ({}).",
                tiered_describer_names(),
                sceneworks_core::loop_utility::MODEL_REPO
            ),
        )),
    }
}

/// The worker items of a batch describe job, in dataset order: every item, or exactly the requested
/// `item_ids` (an unknown id is refused rather than silently skipped).
fn batch_describe_items(
    dataset: &sceneworks_core::training::TrainingDataset,
    dataset_root: &std::path::Path,
    item_ids: Option<&[String]>,
) -> Result<Vec<Value>, ApiError> {
    if let Some(ids) = item_ids {
        if ids.is_empty() {
            return Err(training_field_error(
                "itemIds",
                "itemIds must name at least one dataset item.",
            ));
        }
        let known: std::collections::HashSet<&str> =
            dataset.items.iter().map(|item| item.id.as_str()).collect();
        let unknown: Vec<&str> = ids
            .iter()
            .map(String::as_str)
            .filter(|id| !known.contains(id))
            .collect();
        if !unknown.is_empty() {
            return Err(training_field_error(
                "itemIds",
                format!("Unknown dataset item id(s): {}.", unknown.join(", ")),
            ));
        }
    }
    let wanted: Option<std::collections::HashSet<&str>> =
        item_ids.map(|ids| ids.iter().map(String::as_str).collect());
    let items: Vec<Value> = dataset
        .items
        .iter()
        .filter(|item| {
            wanted
                .as_ref()
                .is_none_or(|ids| ids.contains(item.id.as_str()))
        })
        .map(|item| {
            json!({
                "itemId": item.id,
                "imagePath": dataset_root.join(&item.path).display().to_string(),
                "relativePath": item.path,
                "assetId": item.asset_id,
                // The image's identity when it was described, so a reopened dialog can tell a
                // result for these pixels from one for an image cropped or repointed since.
                "contentHash": item.content_hash,
            })
        })
        .collect();
    if items.is_empty() {
        return Err(ApiError::bad_request(
            "Training dataset has no images to describe.",
        ));
    }
    Ok(items)
}

/// Persist the worker's generated subject masks (sc-2126). Each base64 PNG is validated and
/// normalized against its image by the store; the response is the dataset's coverage report plus the
/// count stored. A metadata write: the dataset version does not change.
pub(crate) async fn write_training_dataset_subject_masks(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetSubjectMasksBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    use base64::Engine as _;
    if payload.space != SUBJECT_MASK_SPACE {
        return Err(ApiError::bad_request(format!(
            "Unsupported subject mask space {:?}; expected {SUBJECT_MASK_SPACE}.",
            payload.space
        )));
    }
    let writes = payload
        .items
        .into_iter()
        .map(|item| {
            let png = base64::engine::general_purpose::STANDARD
                .decode(item.mask_png.as_bytes())
                .map_err(|error| {
                    ApiError::bad_request(format!(
                        "Subject mask for {} is not valid base64: {error}",
                        item.content_hash
                    ))
                })?;
            Ok(sceneworks_core::training_subject_masks::SubjectMaskWrite {
                content_hash: item.content_hash,
                png,
            })
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    let submitted = writes.len();
    let report = project_call(state, move |store| {
        store.write_training_dataset_subject_masks(
            &project_id,
            &dataset_id,
            writes,
            sceneworks_core::training_subject_masks::SubjectMaskSource::Auto,
        )
    })
    .await?;
    // A mask whose image left the dataset while the job ran is skipped (not stored), never a 404
    // that would discard the rest of the batch.
    let skipped = report.skipped_content_hashes.clone();
    Ok(Json(json!({
        "stored": submitted - skipped.len(),
        "skipped": skipped,
        "report": report,
    })))
}

/// The dataset's subject-mask coverage and per-image mask status (sc-2126).
pub(crate) async fn get_training_dataset_subject_masks(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
) -> Result<Json<sceneworks_core::training_subject_masks::SubjectMaskReport>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.training_dataset_subject_mask_report(&project_id, &dataset_id)
        })
        .await?,
    ))
}

/// Replace one image's subject mask with an uploaded PNG/JPEG/WebP (sc-2126). The upload is
/// validated (type, size, aspect) and resized deterministically to the image; a rejection is a
/// field-level 400 on `file`. Returns the updated coverage report.
pub(crate) async fn upload_training_dataset_subject_mask(
    State(state): State<AppState>,
    Path((project_id, dataset_id, item_id)): Path<(String, String, String)>,
    mut multipart: Multipart,
) -> Result<Json<sceneworks_core::training_subject_masks::SubjectMaskReport>, ApiError> {
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| ApiError::bad_request(error.to_string()))?
    {
        if field.name() != Some(sceneworks_core::training_subject_masks::SUBJECT_MASK_UPLOAD_FIELD)
        {
            continue;
        }
        let temp_path = write_upload_field_to_temp_file(&state, field).await?;
        let source_path = temp_path.clone();
        let report = project_call(state, move |store| {
            store.upload_training_dataset_subject_mask(
                &project_id,
                &dataset_id,
                &item_id,
                &source_path,
            )
        })
        .await;
        crate::uploads::cleanup_staged_upload(&temp_path).await;
        return Ok(Json(report?));
    }
    Err(ApiError::typed(
        StatusCode::BAD_REQUEST,
        "Subject mask upload requires a file.",
        "subject_mask_missing",
        json!({ "field": sceneworks_core::training_subject_masks::SUBJECT_MASK_UPLOAD_FIELD }),
    ))
}

/// Remove one image's subject mask, generated or uploaded (SW-7468). Returns the updated coverage
/// report, like the upload.
pub(crate) async fn delete_training_dataset_subject_mask(
    State(state): State<AppState>,
    Path((project_id, dataset_id, item_id)): Path<(String, String, String)>,
) -> Result<Json<sceneworks_core::training_subject_masks::SubjectMaskReport>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.remove_training_dataset_subject_mask(&project_id, &dataset_id, &item_id)
        })
        .await?,
    ))
}

/// Enqueue a Real-ESRGAN upscale over the named (low-resolution-flagged) dataset items (sc-6539
/// one-tap fix). The worker upscales each, writes a child asset, and re-points the item via
/// `/repoint`. Mirrors `create_training_dataset_analysis_job`.
pub(crate) async fn create_training_dataset_upscale_job(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetUpscaleJobRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let _dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    sceneworks_core::contracts::image_upscale_factor(u64::from(payload.factor))
        .map_err(|_| ApiError::bad_request("Upscale factor must be 2 or 4."))?;
    if payload.item_ids.is_empty() {
        return Err(ApiError::bad_request("No items to upscale."));
    }
    let (dataset, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let dataset_id = dataset_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;
    let target_ids: std::collections::HashSet<&str> =
        payload.item_ids.iter().map(String::as_str).collect();
    let items = dataset
        .items
        .iter()
        .filter(|item| target_ids.contains(item.id.as_str()))
        .map(|item| {
            json!({
                "itemId": item.id.clone(),
                "imagePath": dataset_root.join(&item.path).display().to_string(),
                "assetId": item.asset_id.clone(),
            })
        })
        .collect::<Vec<_>>();
    if items.is_empty() {
        return Err(ApiError::bad_request(
            "No matching dataset items to upscale.",
        ));
    }
    let factor = payload.factor;
    let requested_gpu = payload.requested_gpu;
    let mut job_payload = match json!({
        "provider": "training",
        "kind": "dataset_upscale",
        "factor": factor,
        "projectId": project_id.clone(),
        "datasetId": dataset.id,
        "datasetName": dataset.name,
        "datasetVersion": dataset.version,
        "datasetRoot": dataset_root.display().to_string(),
        "items": items,
    }) {
        Value::Object(map) => map,
        _ => {
            return Err(ApiError::internal(
                "dataset upscale job payload must be an object",
            ));
        }
    };
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &JobType::DatasetUpscale,
        &mut job_payload,
    )
    .await?;
    let memory_warning = crate::jobs::evaluate_submit_memory_warning(
        &state,
        &JobType::DatasetUpscale,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let admitted = portable_training_binding(
        &state,
        &JobType::DatasetUpscale,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        store.create_job_with_portable_binding(
            CreateJob {
                job_type: JobType::DatasetUpscale,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu,
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning,
            },
            None,
            None,
            portable_binding.as_ref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// Re-point dataset items at the upscaled child assets the worker just wrote (sc-6539) — the
/// dataset-mutation analog of the caption job's `/caption-sidecars` write. Bumps the dataset version.
pub(crate) async fn repoint_training_dataset_items(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetRepointBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if payload.items.is_empty() {
        return Ok(Json(json!({ "repointed": 0 })));
    }
    let repoints: Vec<DatasetItemRepoint> = payload
        .items
        .into_iter()
        .map(|record| DatasetItemRepoint {
            item_id: record.item_id,
            asset_id: record.asset_id,
            source_path: record.source_path,
        })
        .collect();
    let count = repoints.len();
    let updated = project_call(state, move |store| {
        store.repoint_dataset_items(&project_id, &dataset_id, &repoints)
    })
    .await?;
    Ok(Json(
        json!({ "repointed": count, "version": updated.version }),
    ))
}

/// Crop-loss target the smart-crop fix trims to — comfortably under the 0.35 flag threshold so the
/// crop clears the CropLoss flag with margin (sc-6539).
const SMART_CROP_TARGET: f64 = 0.25;

/// Apply a per-image pixel transform to the named (or all) dataset items and re-point each at the
/// result, synchronously (sc-6539 smart-crop / EXIF-strip). The transform writes an upright PNG to a
/// temp file under the dataset; `repoint_dataset_items` then copies it into `images/`, recomputes
/// dims + hash, and bumps the version. Temp copies are cleaned up on both the success and error
/// paths. Returns the updated dataset + the number of items processed.
fn apply_dataset_image_fix(
    store: &ProjectStore,
    project_id: &str,
    dataset_id: &str,
    item_ids: Option<&[String]>,
    transform: impl Fn(&std::path::Path, &std::path::Path) -> Result<(), String>,
) -> Result<(TrainingDataset, usize), ProjectStoreError> {
    let (dataset, root, _stem) = store.training_dataset_for_plan(project_id, dataset_id)?;
    let target: Option<std::collections::HashSet<&str>> =
        item_ids.map(|ids| ids.iter().map(String::as_str).collect());
    let targets: Vec<(String, String)> = dataset
        .items
        .iter()
        .filter(|item| {
            target
                .as_ref()
                .is_none_or(|set| set.contains(item.id.as_str()))
        })
        .map(|item| (item.id.clone(), item.path.clone()))
        .collect();
    if targets.is_empty() {
        return Ok((dataset, 0));
    }

    let tmp_dir = root.join("transform-tmp");
    std::fs::create_dir_all(&tmp_dir)?;
    let mut repoints = Vec::new();
    let mut tmp_files = Vec::new();
    let mut failure: Option<ProjectStoreError> = None;
    for (item_id, path) in &targets {
        let out_abs = tmp_dir.join(format!("{item_id}.png"));
        match transform(&root.join(path), &out_abs) {
            Ok(()) => {
                tmp_files.push(out_abs);
                repoints.push(DatasetItemRepoint {
                    item_id: item_id.clone(),
                    asset_id: None,
                    source_path: format!(
                        "training/datasets/{dataset_id}/transform-tmp/{item_id}.png"
                    ),
                });
            }
            Err(detail) => {
                failure = Some(ProjectStoreError::BadRequest(format!(
                    "Could not process image for item {item_id}: {detail}"
                )));
                break;
            }
        }
    }

    let outcome = match failure {
        Some(error) => Err(error),
        None => store
            .repoint_dataset_items(project_id, dataset_id, &repoints)
            .map(|updated| (updated, repoints.len())),
    };
    // Best-effort cleanup on BOTH paths: repoint already copied the temps into images/, so they are
    // redundant on success and stale on error.
    for path in &tmp_files {
        let _ = std::fs::remove_file(path);
    }
    let _ = std::fs::remove_dir(&tmp_dir);
    outcome
}

/// Smart-crop the named (CropLoss-flagged) items toward a trainable aspect (sc-6539). Synchronous —
/// the response carries the updated dataset so the UI refreshes immediately.
pub(crate) async fn smart_crop_training_dataset_items(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetImageFixBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (dataset, applied) = project_call(state, move |store| {
        apply_dataset_image_fix(
            &store,
            &project_id,
            &dataset_id,
            payload.item_ids.as_deref(),
            |src, out| {
                sceneworks_image_quality::transform::write_smart_cropped(
                    src,
                    SMART_CROP_TARGET,
                    None,
                    out,
                )
                .map(|_| ())
                .map_err(|error| error.to_string())
            },
        )
    })
    .await?;
    Ok(Json(
        json!({ "applied": applied, "version": dataset.version, "dataset": dataset }),
    ))
}

/// Strip EXIF/metadata (and bake orientation) from the named items, or every item when none are
/// named (sc-6539). Synchronous; returns the updated dataset.
pub(crate) async fn strip_exif_training_dataset_items(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
    ApiJson(payload): ApiJson<DatasetImageFixBody>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (dataset, applied) = project_call(state, move |store| {
        apply_dataset_image_fix(
            &store,
            &project_id,
            &dataset_id,
            payload.item_ids.as_deref(),
            |src, out| {
                sceneworks_image_quality::transform::write_metadata_stripped(src, out)
                    .map_err(|error| error.to_string())
            },
        )
    })
    .await?;
    Ok(Json(
        json!({ "applied": applied, "version": dataset.version, "dataset": dataset }),
    ))
}

/// Caption-job trigger-word limits (sc-24829, E6) — mirror `captionTriggerWordLimits` in
/// `apps/web/src/training/joyCaptionPrompts.js`.
pub(crate) const TRAINING_CAPTION_TRIGGER_WORDS_MAX: usize = 16;
pub(crate) const TRAINING_CAPTION_TRIGGER_WORD_MAX_CHARS: usize = 64;

/// A 400 attributed to one training input field (epic 2123 E6): `code: "training_field_error"` and
/// the field in `context.field`, so the client can mark that input instead of parsing `detail`.
fn training_field_error(field: &str, detail: impl Into<String>) -> ApiError {
    ApiError::typed(
        StatusCode::BAD_REQUEST,
        detail.into(),
        "training_field_error",
        json!({ "field": field }),
    )
}

pub(crate) fn validate_training_caption_job_request(
    payload: &TrainingCaptionJobRequest,
) -> Result<(), ApiError> {
    use sceneworks_core::loop_utility;
    match payload.captioner.trim() {
        "joy_caption" if payload.model_name_or_path.trim() == loop_utility::MODEL_REPO => {
            return Err(training_field_error(
                "captioner",
                "Select the SenseNova-Loop-9B captioner.",
            ));
        }
        "joy_caption" if payload.variant.is_some() => {
            return Err(training_field_error(
                "variant",
                "JoyCaption has no selectable tier.",
            ));
        }
        "joy_caption" => {}
        loop_utility::CAPTIONER
            if payload.model_name_or_path.trim() == loop_utility::MODEL_REPO =>
        {
            if payload.mode != CaptionMode::TriggerOnly {
                loop_utility::tier(payload.variant.as_deref())
                    .map_err(|message| training_field_error("variant", message))?;
            }
        }
        _ => {
            return Err(ApiError::bad_request(
                "Unsupported training captioner or model.",
            ))
        }
    }
    match &payload.mode {
        CaptionMode::Default | CaptionMode::TriggerOnly => {}
        // The subject-only prompt is owned by the worker; a caller prompt would silently replace
        // it, so the two are refused together rather than one being ignored.
        CaptionMode::SubjectOnly if !payload.options.caption_prompt.trim().is_empty() => {
            return Err(training_field_error(
                "mode",
                "Caption mode subjectOnly uses its own prompt; leave captionPrompt empty.",
            ));
        }
        CaptionMode::SubjectOnly => {}
        _ => {
            return Err(training_field_error(
                "mode",
                "Caption mode must be one of default, subjectOnly, or triggerOnly.",
            ));
        }
    }
    if payload.trigger_words.len() > TRAINING_CAPTION_TRIGGER_WORDS_MAX {
        return Err(training_field_error(
            "triggerWords",
            format!(
                "triggerWords: use at most {TRAINING_CAPTION_TRIGGER_WORDS_MAX} trigger words."
            ),
        ));
    }
    for word in &payload.trigger_words {
        let word = word.trim();
        if word.is_empty() {
            return Err(training_field_error(
                "triggerWords",
                "triggerWords: trigger words must not be empty.",
            ));
        }
        if word.chars().count() > TRAINING_CAPTION_TRIGGER_WORD_MAX_CHARS {
            return Err(training_field_error(
                "triggerWords",
                format!(
                    "triggerWords: each trigger word must be at most {TRAINING_CAPTION_TRIGGER_WORD_MAX_CHARS} characters."
                ),
            ));
        }
    }
    if payload.model_name_or_path.trim().is_empty() {
        return Err(ApiError::bad_request(
            "Joy Caption model name or path is required.",
        ));
    }
    let options = &payload.options;
    if !(0.0..=2.0).contains(&options.temperature) {
        return Err(ApiError::bad_request(
            "Caption temperature must be between 0 and 2.",
        ));
    }
    if !(0.0..=1.0).contains(&options.top_p) {
        return Err(ApiError::bad_request(
            "Caption topP must be between 0 and 1.",
        ));
    }
    if options.max_new_tokens == 0 || options.max_new_tokens > 1024 {
        return Err(ApiError::bad_request(
            "Caption maxNewTokens must be between 1 and 1024.",
        ));
    }
    if options.caption_prompt.chars().count() > 4000 {
        return Err(ApiError::bad_request(
            "Caption prompt must be at most 4000 characters.",
        ));
    }
    if options.name_input.chars().count() > 120 {
        return Err(ApiError::bad_request(
            "Caption name must be at most 120 characters.",
        ));
    }
    if options.extra_options.len() > 16 {
        return Err(ApiError::bad_request(
            "Choose at most 16 caption extra options.",
        ));
    }
    if options
        .extra_options
        .iter()
        .any(|option| option.chars().count() > 500)
    {
        return Err(ApiError::bad_request(
            "Caption extra options must be at most 500 characters.",
        ));
    }
    Ok(())
}

pub(crate) async fn delete_training_dataset(
    State(state): State<AppState>,
    Path((project_id, dataset_id)): Path<(String, String)>,
) -> Result<Json<TrainingDatasetMutationResult>, ApiError> {
    Ok(Json(
        project_call(state, move |store| {
            store.delete_training_dataset(&project_id, &dataset_id)
        })
        .await?,
    ))
}

pub(crate) async fn create_training_job(
    State(state): State<AppState>,
    Path(project_id): Path<String>,
    ApiJson(payload): ApiJson<LoraTrainingRequest>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let dataset_guard =
        crate::scope_transfers::lock_training_workspace(&state, &project_id).await?;
    let validated = validate_training_submission(&payload)?;
    let prepared =
        prepare_training_submission(state.clone(), project_id, payload, validated).await?;
    enqueue_training_submission(state, prepared, Some(dataset_guard), None, None).await
}
struct ValidatedTrainingSubmission {
    target: TrainingTarget,
    controls: sceneworks_core::resolved_options::IrisTrainingOptions,
    training_adapter: Option<&'static sceneworks_core::training::depth_anchoring::AuxTrainingModel>,
    subject_mask_consumer: Option<&'static str>,
    is_control: bool,
    is_base_checkpoint: bool,
    qlora_quantized_base: bool,
    qlora_base_tier: Option<String>,
    preset_metadata: Option<TrainingPresetProvenance>,
    output_name: String,
}

/// Re-resolve a stored plan against the native catalog before an API admission check consumes
/// training controls. The saved plan remains the authored provenance snapshot.
fn bind_resolved_training_options(
    kind: &str,
    authored: &JsonObject,
) -> Result<sceneworks_core::resolved_options::IrisTrainingOptions, ApiError> {
    use sceneworks_core::resolved_options::{BindingInput, IrisTrainingOptions};

    let facts =
        serde_json::to_value(effective_training_targets()).expect("training catalog serializes");
    let facts = facts.as_object().expect("training catalog object");
    let resolved = sceneworks_core::request_validation::resolve_request(kind, authored, facts)
        .map_err(ApiError::from)?;
    IrisTrainingOptions::bind(&BindingInput::new(authored, resolved.as_payload()))
        .map_err(|error| ApiError::bad_request(format!("Invalid training control: {error:?}")))
}

pub(crate) fn resolved_training_options_for_plan(
    plan: &sceneworks_core::training::TrainingPlan,
) -> Result<sceneworks_core::resolved_options::IrisTrainingOptions, ApiError> {
    // A stored plan can contain paths that this API derived from an earlier run. The portable
    // request validator rightly rejects those keys from clients, so remove them only from this
    // binding view; the original plan still carries them to the trainer.
    let authored = json!({ "plan": plan });
    let authored = authored.as_object().expect("training plan wrapper");
    let binding_view =
        sceneworks_core::request_validation::trusted_training_plan_validation_view(authored);
    let kind = if plan.target.kernel == "krea_control" {
        "control_training"
    } else {
        "lora_train"
    };
    bind_resolved_training_options(kind, &binding_view)
}

pub(crate) fn resolved_training_options_for_config(
    target: &TrainingTarget,
    config: &sceneworks_core::training::TrainingConfig,
) -> Result<sceneworks_core::resolved_options::IrisTrainingOptions, ApiError> {
    let authored = json!({ "plan": { "target": target, "config": config } });
    let authored = authored.as_object().expect("training config wrapper");
    bind_resolved_training_options("lora_train", authored)
}

fn validate_training_submission(
    payload: &LoraTrainingRequest,
) -> Result<ValidatedTrainingSubmission, ApiError> {
    // Both dry-run plan validation and real execution exist (story 1417). A
    // dry-run resolves and validates the plan without producing weights; a real
    // run hands the same plan to the worker's Z-Image LoRA kernel.
    //
    sceneworks_core::request_validation::reject_retired_model_identity(
        "targetId",
        &payload.target_id,
    )
    .map_err(crate::jobs::retired_model_error)?;
    // Targets come from the Rust-owned registry; the request only names one.
    let registry = effective_training_targets();
    let target = registry
        .targets
        .iter()
        .find(|target| target.id == payload.target_id)
        .ok_or_else(|| {
            ApiError::bad_request(format!("Unknown training target: {}", payload.target_id))
        })?;
    if let Some(error) = untrainable_target_base_error(target) {
        return Err(error);
    }
    // Enforce the Rust-owned target capability before touching a dataset, allocating
    // output ids, or normalizing an image in place. The target catalog is returned
    // directly to clients, so every advertised numeric bound is a submit-time
    // contract rather than an advisory UI hint. This also runs the shared MOSS field-shape
    // validator used by worker preflight, before malformed controls can enter the queue.
    let submitted = serde_json::to_value(payload).expect("training request serializes");
    let facts = serde_json::to_value(target).expect("training target serializes");
    let authored = submitted.as_object().expect("request object");
    let resolved = sceneworks_core::request_validation::resolve_request(
        "training",
        authored,
        facts.as_object().expect("target object"),
    )
    .map_err(ApiError::from)?;
    let execution = sceneworks_core::resolved_options::TrainingExecutionOptions::bind_for_target(
        authored, &resolved, target,
    )
    .map_err(|error| match error {
        sceneworks_core::resolved_options::TrainingExecutionError::Validation(error) => {
            ApiError::from(error)
        }
        sceneworks_core::resolved_options::TrainingExecutionError::Technique(error) => {
            training_plan_error_to_api_error(error)
        }
        sceneworks_core::resolved_options::TrainingExecutionError::Binding(error) => {
            ApiError::bad_request(format!("Invalid training control: {error}"))
        }
    })?;
    let controls = execution.iris;
    let training_adapter = execution.training_adapter;
    let subject_mask_consumer = execution.subject_mask_consumer;
    let qlora_quantized_base = execution.common.qlora_quantized_base;
    let qlora_base_tier = execution.common.qlora_base_tier;
    // ControlNet training (epic 10159) reuses this submit path — same target registry, dataset
    // resolution, plan build, and output/guardrail plumbing — but produces a control branch, not a
    // LoRA. A `ControlBranch` target enqueues the orchestrated `control_training` job (render the
    // per-image condition, then train) instead of `lora_train`. It has no dry-run mode (the worker
    // always renders + trains), so a dry-run request is rejected rather than silently producing
    // nothing.
    let is_control = matches!(
        target.output_kind,
        sceneworks_core::training::TrainingOutputKind::ControlBranch
    );
    // sc-15036 (epic 14034 F6): the SAME target produces an adapter or a full base checkpoint
    // depending on `advanced.networkType`, so this is a per-JOB property. Derived through the one
    // shared discriminator in `sceneworks_core::training` that also stamps the plan's `outputKind`
    // and drives the worker's `full_finetune` engine flag, so the three cannot disagree.
    let output_kind =
        sceneworks_core::training::training_output_kind(&target.output_kind, &payload.config);
    let is_base_checkpoint = matches!(
        output_kind,
        sceneworks_core::training::TrainingOutputKind::BaseCheckpoint
    );
    let preset_metadata = match payload.preset_id.as_deref() {
        Some(preset_id) => {
            let preset_registry = effective_training_presets();
            let preset = preset_registry
                .presets
                .iter()
                .find(|preset| preset.id == preset_id)
                .ok_or_else(|| {
                    ApiError::bad_request(format!("Unknown training preset: {preset_id}"))
                })?;
            sceneworks_core::training::validate_preset_binding(
                &target.id,
                &preset.id,
                &preset.target_id,
                preset.version,
                payload.preset_version,
            )
            .map_err(ApiError::from)?;
            let preset_config_snapshot = serde_json::to_value(&preset.config)
                .ok()
                .and_then(|value| match value {
                    Value::Object(map) => Some(map),
                    _ => None,
                })
                .unwrap_or_default();
            Some(TrainingPresetProvenance {
                preset_id: preset.id.clone(),
                preset_version: preset.version,
                preset_name: preset.name.clone(),
                preset_config_snapshot,
            })
        }
        None => None,
    };

    let output_name = payload.output_name.trim().to_owned();

    Ok(ValidatedTrainingSubmission {
        target: target.clone(),
        controls,
        training_adapter,
        subject_mask_consumer,
        is_control,
        is_base_checkpoint,
        qlora_quantized_base,
        qlora_base_tier,
        preset_metadata,
        output_name,
    })
}

struct PreparedTrainingSubmission {
    job_id: String,
    project_id: String,
    project_name: String,
    job_payload: JsonObject,
    requested_gpu: String,
    training_job_type: JobType,
    source_job_id: Option<String>,
}

async fn prepare_training_submission(
    state: AppState,
    project_id: String,
    mut payload: LoraTrainingRequest,
    validated: ValidatedTrainingSubmission,
) -> Result<PreparedTrainingSubmission, ApiError> {
    let ValidatedTrainingSubmission {
        target,
        controls,
        training_adapter,
        subject_mask_consumer,
        is_control,
        is_base_checkpoint,
        qlora_quantized_base,
        qlora_base_tier,
        preset_metadata,
        output_name,
    } = validated;
    let target = &target;
    // Load the dataset, its absolute root, and the project name for the queue.
    let dataset_id = payload.dataset_id.clone();
    let (mut dataset, dataset_root, project_name) = project_call(state.clone(), {
        let project_id = project_id.clone();
        move |store| store.training_dataset_for_plan(&project_id, &dataset_id)
    })
    .await?;

    // We persist only the dataset's current version, so an older pin is unrunnable. Checked against
    // the version the caller saw, before the pre-train backfill below may bump it.
    if let Some(requested_version) = payload.dataset_version {
        if requested_version != dataset.version {
            return Err(ApiError::bad_request(format!(
                "Dataset {} is at version {}, but the request pinned version {requested_version}.",
                dataset.id, dataset.version
            )));
        }
    }

    // sc-8225: a real run hands each dataset image path straight to the engine, which decodes it with
    // no backstop. Datasets built before normalization (sc-6143 / sc-8224) can still hold a valid-but-
    // unsupported image (AVIF/HEIC) on disk, which would fail the run. Backfill it to PNG in place
    // first (idempotent; only bumps the version if it actually rewrote a file), then build the plan
    // from the normalized dataset. A dry run only resolves/validates the plan (no decode), so it stays
    // side-effect-free and skips this.
    if !payload.dry_run && dataset.modality == TrainingModality::Image {
        let dataset_id = payload.dataset_id.clone();
        dataset = project_call(state.clone(), {
            let project_id = project_id.clone();
            move |store| {
                store.normalize_training_dataset_unsupported_images(&project_id, &dataset_id)
            }
        })
        .await?;
    }

    // Resolve absolute on-host paths and ids the kernel will consume. The job id
    // is pre-allocated so the plan can embed its own `jobId`/`sourceJobId`.
    let data_dir = state.settings.data_dir.clone();
    let mut base_model_path = resolve_base_model_path(target, &data_dir);
    // Explicit user opt-in QLoRA (SW-7436 / OPT-9): when `qloraQuantizedBase = true` on a
    // supported large DiT trainer, allow selecting an installed packed Q8/Q4 tier directory
    // instead of requiring the dense `bf16/` tier. Freeze the resolved tier into
    // `advanced.baseTier` (mirroring MiniMax-H3-Image below) so portable admission and the
    // worker's source guard bind and verify the exact packed tier the trainer loads. Never runs
    // when `qloraQuantizedBase = false`.
    let qlora_supported = sceneworks_core::training::supports_qlora_quantized_base(
        &target.kernel,
        &target.base_model,
    );
    let qlora_packed_base = if qlora_quantized_base && qlora_supported {
        resolve_qlora_packed_base_dir(&data_dir, target, qlora_base_tier.as_deref())
    } else {
        None
    };
    if let Some((tier, ref packed_dir)) = qlora_packed_base {
        payload.config.advanced.insert(
            sceneworks_core::training::MINIMAX_H3_IMAGE_BASE_TIER_KEY.to_owned(),
            Value::String(tier.to_owned()),
        );
        base_model_path = packed_dir.display().to_string();
    }
    // MiniMax-H3-Image (SW-7103) trains over an installed tier, which may be a packed q8/q4
    // directory of the re-host rather than the bf16 snapshot `resolve_base_model_path` names.
    // Freeze the tier the trainer will load (`advanced.baseTier`) and its directory into the plan,
    // so portable admission binds and verifies that tier's sources. With no installed tier the plan
    // keeps the request's own choice; a real run is refused below with the install step.
    if sceneworks_core::training::is_minimax_h3_image_training_kernel(&target.kernel) {
        if let Ok((tier, dir)) = sceneworks_core::minimax_h3_image::minimax_h3_image_training_base(
            &data_dir,
            &payload.config,
        ) {
            payload.config.advanced.insert(
                sceneworks_core::training::MINIMAX_H3_IMAGE_BASE_TIER_KEY.to_owned(),
                Value::String(tier.to_owned()),
            );
            base_model_path = dir.display().to_string();
        }
    }
    // The output id is also the on-disk directory name AND — for a full fine-tune — the catalog
    // model id the user sees in the Studio picker, so it carries what the artifact IS rather than
    // labelling an 8 GB base checkpoint `lora_…`.
    let lora_id = if is_base_checkpoint {
        format!("finetune_{}", Uuid::new_v4().simple())
    } else {
        format!("lora_{}", Uuid::new_v4().simple())
    };
    let file_name = format!("{}.safetensors", slugify_lora_id(&output_name));
    let job_id = format!("job_{}", Uuid::new_v4().simple());
    let requested_gpu = requested_gpu_or_auto(
        controls
            .requested_gpu
            .as_ref()
            .map(|value| value.value.clone())
            .unwrap_or_default(),
    );
    // The adapter's network parameterization (epic 2193). Recorded on the trained
    // LoRA so generation can route LoKr off the MLX backend (which is LoRA-only)
    // without opening the file — mirrors how `baseModel` gates Wan 5B/14B.
    let network_type = controls
        .network_type
        .as_ref()
        .map(|value| value.value.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "lora".to_owned());

    // Where the produced adapter is written. The target's default `outputScope`
    // (project) lives in the config's `advanced` bag: project outputs land in the
    // project's LoRA store, global outputs in the shared data dir. The manifest
    // `source.path` stays relative to the scope's root so `normalize_lora_entry`
    // resolves the installed path on either side. The matching manifest path is
    // recomputed from the same trusted inputs at registration time
    // (`register_trained_lora`), never read back from the job payload.
    let output_scope = controls
        .output_scope
        .as_ref()
        .map(|value| value.value.clone())
        .unwrap_or_else(|| "project".to_owned());
    // A control overlay is a distinct artifact class (registered into its own store + manifest, applied at
    // inference on a frozen base via a strict-control lane, not a mergeable adapter), so its output +
    // source path go to `control-overlays/`, never the LoRA tree (sc-10165, epic 10159 B4).
    // A full base fine-tune is a MODEL, not an adapter (sc-15036): it registers into the model
    // catalog and its ~8 GB transformer component dir lands under `<data>/models/finetunes/`, so
    // the LoRA scope knob does not apply to it (the model catalog is global-only — see
    // `resolve_finetune_output_location`).
    let (output_dir, _manifest_path) = if is_base_checkpoint {
        resolve_finetune_output_location(&state, &lora_id)
    } else if is_control {
        resolve_control_overlay_output_location(&state, &output_scope, Some(&project_id), &lora_id)
            .await?
    } else {
        resolve_training_output_location(&state, &output_scope, Some(&project_id), &lora_id).await?
    };
    let source_relpath = if is_base_checkpoint {
        format!("models/finetunes/{lora_id}")
    } else if is_control {
        format!("control-overlays/{lora_id}")
    } else {
        format!("loras/{lora_id}")
    };
    // Capture the control kind before `payload.config` is moved into `build_training_plan` below; used
    // only when shaping the control-overlay manifest entry (sc-10165, B4).
    let control_type = controls
        .control_type
        .as_ref()
        .map(|value| value.value.trim())
        .filter(|value| !value.is_empty())
        .unwrap_or("pose")
        .to_ascii_lowercase();

    // Operational guardrails (story 1419): fail fast with actionable errors for
    // the common setup problems, before a job is queued.
    //
    // The produced LoRA's family must be one an installed model accepts, or the
    // output would never be selectable in the Studio. When no model manifests
    // are present the set is empty and this is a no-op. Families come straight
    // from the manifests (not `model_catalog`) so this guardrail — which runs on
    // every submit, including the offline dry-run path — makes no network calls.
    let normalized_family = normalize_lora_family(&target.family);
    let known_families = known_lora_families_from_manifests(&state).await?;
    // A full base fine-tune produces a MODEL, not a LoRA, so "an installed model must accept this
    // LoRA family" is not its guardrail (sc-25685: an Iris full export registers as a model).
    if !is_base_checkpoint
        && !known_families.is_empty()
        && !known_families
            .iter()
            .any(|family| family == &normalized_family)
    {
        return Err(ApiError::bad_request(format!(
            "Training target '{}' produces LoRA family '{}', which no installed model accepts ({}). Install a compatible base model first.",
            target.id,
            target.family,
            known_families.join(", ")
        )));
    }

    // A real run loads the base model and writes weights, so it must have the
    // model installed and room on disk. A dry run only resolves the plan, so it
    // is exempt — that is how you preview a plan before installing the model.
    // Iris depth / restoration (sc-25687 / sc-25688): a task run needs its own task export (and, for
    // restoration, the pinned training-only resources), not the shared repo's generation files — so
    // availability is judged per resource, not off the repo-level install marker.
    // Iris GENERATION is judged per task resource too (S7): the root backbone at the pinned
    // revision AND the Qwen3-VL text encoder — never the repo-wide marker, which any depth/ or
    // upscaler/ file satisfies. Every Iris refusal is typed (`iris_training_refused` + `kind`, S8).
    let iris_task =
        sceneworks_core::iris_task_training::task_objective(&target.kernel, &target.base_model);
    let iris_objective = sceneworks_core::training::iris::is_iris_training_kernel(&target.kernel)
        .then(|| {
            sceneworks_core::training::iris::IrisObjective::from_base_model(&target.base_model)
        })
        .flatten();
    if !payload.dry_run {
        // A base whose licence binds derivatives (Qwen Image 2.1's Qwen RESEARCH licence, epic 24107
        // E12) needs the user's explicit acceptance before a run starts. The Training Studio shows
        // the notice and sends the assertion; this is the backstop for every other client.
        if let Some(error) = training_license_acknowledgment_error(target, &payload.extra) {
            return Err(error);
        }
        // A kernel with no candle trainer can never be claimed off-Mac, so a real run here would
        // sit queued forever. Refuse it with the reason instead.
        if let Some(message) = training_host_unavailable_message(target, cfg!(target_os = "macos"))
        {
            return Err(ApiError::bad_request(message));
        }
        if let Some(objective) = iris_objective {
            if let Some(refusal) =
                sceneworks_core::iris_task_training::iris_training_install_refusal(
                    &data_dir,
                    objective,
                    &payload.config,
                )
            {
                return Err(crate::iris_curricula::iris_install_refused(refusal));
            }
        } else if sceneworks_core::training::is_minimax_h3_image_training_kernel(&target.kernel) {
            // MiniMax-H3-Image (SW-7103) trains over whichever tier is installed (or the one
            // `advanced.baseTier` names), with MiniMax-H3's text encoder at that tier — the worker's
            // own resolution, so the gate and the trainer load agree on one tier.
            if let Some(message) =
                sceneworks_core::minimax_h3_image::minimax_h3_image_training_install_refusal(
                    &data_dir,
                    &payload.config,
                )
            {
                return Err(ApiError::bad_request(message));
            }
        } else if qlora_packed_base.is_some() {
            // Explicit user opt-in QLoRA resolved a complete packed Q4/Q8 tier on disk (SW-7436).
        } else if let Some(message) = training_base_unavailable_message_with_qlora(
            training_base_model_status(&data_dir, target),
            &target.base_model,
            qlora_quantized_base && qlora_supported,
            qlora_base_tier.as_deref(),
        ) {
            return Err(ApiError::bad_request(message));
        }
        if let Some(message) = training_disk_space_error(&output_dir) {
            return Err(ApiError::bad_request(message));
        }
        // sc-25213: the de-distill training adapter the plan selects resolves from the installed
        // library only (the worker refuses a missing one too) — refuse it here as a field error on
        // the version the user picked, instead of queueing a job that fails at the worker.
        if let Some(adapter) = training_adapter {
            if sceneworks_core::training_engine::installed_aux_training_model_dir(
                &data_dir, adapter,
            )
            .is_none()
            {
                return Err(training_field_error(
                    sceneworks_core::training::training_adapter::TRAINING_ADAPTER_VERSION_KEY,
                    format!(
                        "The de-distill training adapter '{}' ({}) is not installed. Install it \
                         from the Models screen.",
                        adapter.label, adapter.id
                    ),
                ));
            }
        }
        // Iris-3B (sc-25685/sc-25686, SW-7422 / E10): today's catalog-only Iris refusal rule
        // (`IRIS_MEMORY_FLOORS_GIB`) refuses an undersized co-located Mac before a job exists, and
        // the worker repeats the exact same rule before the source guard on every lane (VRAM on
        // Candle). Measuring a model never changes what this rule refuses. Non-Iris LoRA, full
        // fine-tune, and ControlNet runs are never refused here (`D8`); all training lanes receive
        // their catalog-only submit capacity warning in `enqueue_training_submission` before
        // binding capture (`E4`).
        if sceneworks_core::training::iris::is_iris_training_kernel(&target.kernel) {
            if let Some(refusal) = sceneworks_core::iris_training::admit_iris_training_api(
                &target.base_model,
                &payload.config,
            )
            .refusal()
            {
                return Err(ApiError::from(refusal.clone()));
            }
        }
    }

    // sc-2124: masked-loss runs (on by default for Z-Image character presets) need a subject mask
    // per image. Missing ones are generated by the worker with SAM3 before training, so a freshly
    // imported dataset trains as-is; only what generation cannot fix is refused here.
    let subject_mask_prepass = training_subject_mask_prepass(
        &state,
        &project_id,
        &dataset,
        subject_mask_consumer,
        payload.dry_run,
    )
    .await?;

    // Rust resolves and validates the normalized plan before any job is queued.
    let mut plan = build_training_plan(BuildTrainingPlan {
        job_id: &job_id,
        target,
        dataset: &dataset,
        config: payload.config,
        preset: preset_metadata,
        lora_id: &lora_id,
        base_model_path,
        dataset_root: &dataset_root,
        output_dir: &output_dir,
        file_name,
        created_at: now_rfc3339(),
    })
    .map_err(training_plan_error_to_api_error)?;
    let ltx_clip_preparation =
        sceneworks_core::training::ltx_clip::for_saved_dataset(&dataset, &plan)
            .map_err(ApiError::bad_request)?;
    // Iris resume / new phase / load-from: the client named a previous run; SceneWorks derives the
    // checkpoint/export path from that run's trusted ids and hands it to the trainer.
    crate::iris_training::resolve_iris_run_sources(&state, &project_id, &mut plan).await?;
    // Iris curricula / REPA / distributed (sc-25689): lineage, teacher, topology and the engine's
    // own plan resolution, and the receipts the run and its registered output carry.
    let iris_receipts = crate::iris_curricula::check_iris_submit(
        &state,
        &project_id,
        target,
        &plan,
        payload.dry_run,
    )
    .await?;
    // Restoration's synthetic-degradation overrides go through the engine's own parser (unknown
    // Real-ESRGAN keys, bad ranges, a kernel larger than the crop) before a job exists.
    if iris_task == Some(sceneworks_core::training::iris::IrisObjective::Restoration) {
        crate::iris_training::check_restore_degradation_overrides(&plan)?;
    }

    // Pre-build the LoRA registry entry the completed job will register, mirroring
    // the `lora_import` pattern: Rust owns LoRA registration. The descriptive
    // metadata is captured here; the manifest path and the security-sensitive
    // fields (id, scope, source path) are recomputed from trusted inputs when the
    // entry is upserted on completion (story 1418), so this stays purely
    // informational. Dry runs never register.
    let timestamp = now_rfc3339();
    let manifest_files = training_adapter_manifest_files(&plan);
    let mut manifest_entry = json!({
        "id": lora_id.clone(),
        "name": output_name.clone(),
        "scope": output_scope,
        "family": target.family.clone(),
        "baseModel": target.base_model.clone(),
        "networkType": network_type,
        "triggerWords": plan.output.trigger_words.clone(),
        "source": {
            "provider": "training",
            "path": source_relpath,
        },
        "files": manifest_files,
        "provenance": {
            "kind": "training",
            "trainingJobId": job_id.clone(),
            "targetId": plan.provenance.target_id.clone(),
            "datasetId": plan.provenance.dataset_id.clone(),
            "datasetVersion": plan.provenance.dataset_version,
            "baseModel": plan.provenance.base_model.clone(),
            "baseModelRepo": plan.provenance.base_model_repo.clone(),
            "presetId": plan.provenance.preset_id.clone(),
            "presetVersion": plan.provenance.preset_version,
            "presetName": plan.provenance.preset_name.clone(),
            "presetConfigSnapshot": plan.provenance.preset_config_snapshot.clone(),
            "configSnapshot": plan.provenance.config_snapshot.clone(),
            "createdAt": timestamp.clone(),
        },
        "createdAt": timestamp.clone(),
        "updatedAt": timestamp,
    });
    if let Some(provenance) = manifest_entry
        .get_mut("provenance")
        .and_then(Value::as_object_mut)
    {
        provenance.retain(|_, value| !value.is_null());
    }
    // A trained adapter is a derivative of its base, so it records the base's licence (epic 24107
    // E12 — a Qwen Image 2.1 adapter inherits the Qwen RESEARCH licence). `baseModel` is already
    // recorded above; `register_trained_lora` keeps these descriptive fields verbatim.
    if let Some(entry) = manifest_entry.as_object_mut() {
        entry.extend(trained_adapter_license_fields(target));
        // An instruction-edit target (sc-24161) produces an EDIT adapter: record it the way the
        // engine stamps the adapter's own metadata (`trainingMode=edit`), so the library can tell
        // an edit adapter from a text-to-image one under the same `qwen-image-2-1` family.
        if sceneworks_core::training::training_target_trains_edit_pairs(target) {
            entry.insert("trainingMode".to_owned(), Value::String("edit".to_owned()));
        } else if target.kernel == sceneworks_core::training::ideogram::CAPTIONED_KERNEL {
            entry.insert(
                "trainingMode".to_owned(),
                Value::String("captioned".to_owned()),
            );
        }
        if target.base_model == sceneworks_core::training::ideogram::BASE_ID {
            entry.insert(
                "baseRevision".to_owned(),
                json!(sceneworks_core::training::ideogram::BASE_REVISION),
            );
        }
    }

    // A control overlay registers as a ControlNet, not a LoRA (sc-10165, B4): swap the LoRA-shaped
    // descriptive fields (networkType/triggerWords/family) for its inference-side control identity — the
    // control kind, the STRICT_CONTROL_ENGINES engine id, and the frozen base the overlay applies on at
    // generation (krea_2 trains against krea_2_raw but applies on krea_2_turbo). `register_completed_\
    // control_overlay` writes this into the control-overlay manifest; the security-sensitive id/scope/
    // source are recomputed from trusted inputs there, so this stays purely descriptive.
    if is_base_checkpoint {
        if let Some(entry) = manifest_entry.as_object_mut() {
            entry.remove("triggerWords");
            entry.insert("type".to_owned(), Value::String("image".to_owned()));
            entry.insert("scope".to_owned(), Value::String("global".to_owned()));
        }
    }

    if sceneworks_core::training::iris::is_iris_training_kernel(&target.kernel) {
        if let Some(entry) = manifest_entry.as_object_mut() {
            crate::iris_training::shape_iris_manifest_entry(
                entry,
                &output_dir,
                &plan.output.file_name,
                is_base_checkpoint,
                &target.base_model,
            );
            if let Some(receipts) = &iris_receipts {
                entry.insert(
                    crate::iris_curricula::IRIS_RECEIPTS_KEY.to_owned(),
                    receipts.clone(),
                );
            }
        }
    }

    if is_control {
        let (control_engine, inference_base) = control_overlay_inference_identity(&target.family)
            .ok_or_else(|| {
                ApiError::bad_request(format!(
                    "Control training target '{}' (family '{}') has no control-inference lane to apply the overlay on",
                    target.id, target.family
                ))
            })?;
        if let Some(entry) = manifest_entry.as_object_mut() {
            entry.remove("networkType");
            entry.remove("triggerWords");
            entry.remove("family");
            entry.insert("backbone".to_owned(), Value::String(target.family.clone()));
            entry.insert(
                "controlType".to_owned(),
                Value::String(control_type.clone()),
            );
            entry.insert(
                "controlEngine".to_owned(),
                Value::String(control_engine.to_owned()),
            );
            entry.insert(
                "kind".to_owned(),
                Value::String(format!("{control_type}_control_branch")),
            );
            // Override the training base (krea_2_raw) with the inference base the overlay is used on.
            entry.insert(
                "baseModel".to_owned(),
                Value::String(inference_base.to_owned()),
            );
        }
    }

    let plan_value =
        serde_json::to_value(&plan).map_err(|error| ApiError::internal(error.to_string()))?;

    // A real run gets a human-readable copy of the resolved plan dropped into its output dir up
    // front — before the worker even claims the job — so the settings that produced (or were
    // attempted for) each adapter are visible as `training-config.json` next to it, even when the
    // run later fails or is abandoned (exactly the run whose config you want to inspect). Dry runs
    // produce no adapter, so they are skipped. Best-effort and purely informational: the worker
    // and registration drive off the job payload, never this file, so a failure is logged and does
    // not block the submit.
    if !payload.dry_run {
        write_training_config_snapshot(&output_dir, &plan_value).await;
    }

    let mut job_payload = JsonObject::new();
    job_payload.insert("dryRun".to_owned(), Value::Bool(payload.dry_run));
    job_payload.insert("outputName".to_owned(), Value::String(output_name));
    job_payload.insert("plan".to_owned(), plan_value);
    job_payload.insert("manifestEntry".to_owned(), manifest_entry);
    if let Some(preparation) = ltx_clip_preparation {
        job_payload.insert(
            sceneworks_core::training::ltx_clip::PREPARATION_KEY.to_owned(),
            serde_json::to_value(preparation)
                .map_err(|error| ApiError::internal(error.to_string()))?,
        );
    }
    if let Some(receipts) = iris_receipts {
        job_payload.insert(
            crate::iris_curricula::IRIS_RECEIPTS_KEY.to_owned(),
            receipts,
        );
    }
    if let Some(prepass) = subject_mask_prepass {
        job_payload.insert("subjectMaskPrepass".to_owned(), prepass);
    }
    // The acceptance this route already enforced travels with the job, so a retry/duplicate (which
    // re-validates the stored payload through the raw-job gate) of an accepted run still passes.
    // Stamped only from an actual assertion (never for an unacknowledged dry run), so flipping a
    // stored dry run to a real one through retry/duplicate still hits the gate.
    if sceneworks_core::training::training_target_requires_license_acknowledgment(target)
        && training_license_acknowledgment_error(target, &payload.extra).is_none()
    {
        job_payload.insert(
            crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY.to_owned(),
            Value::Bool(true),
        );
    }
    // Route-owned DATA for the model-source seam: a real training run loads this base model, so
    // it must carry the same typed identity as generation. The seam resolves and preflights it.
    job_payload.insert(
        "baseModel".to_owned(),
        Value::String(target.base_model.clone()),
    );

    let training_job_type = if is_control {
        JobType::ControlTraining
    } else {
        JobType::LoraTrain
    };
    crate::model_sources::ensure_runtime_model_sources(
        &state,
        &training_job_type,
        &mut job_payload,
    )
    .await?;

    Ok(PreparedTrainingSubmission {
        job_id,
        project_id,
        project_name,
        job_payload,
        requested_gpu,
        training_job_type,
        source_job_id: None,
    })
}

/// `admitted` carries a binding the caller already admitted for this exact payload (a training
/// continuation admits before it copies any state); otherwise the binding is admitted here.
/// `owned_output` is a directory the caller made for this job (a continuation's copied
/// checkpoint), removed if the job's model files then fail to verify in the background.
async fn enqueue_training_submission(
    state: AppState,
    prepared: PreparedTrainingSubmission,
    dataset_guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    admitted: Option<crate::model_verification::AdmittedBinding>,
    owned_output: Option<String>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let PreparedTrainingSubmission {
        job_id,
        project_id,
        project_name,
        job_payload,
        requested_gpu,
        training_job_type,
        source_job_id,
    } = prepared;
    let memory_warning = crate::jobs::evaluate_submit_memory_warning(
        &state,
        &training_job_type,
        &job_payload,
        &requested_gpu,
    )
    .await?;
    let admitted = match admitted {
        Some(admitted) => admitted,
        None => {
            portable_training_binding(&state, &training_job_type, &job_payload, &requested_gpu)
                .await?
        }
    };
    let initial_status = admitted.initial_status(None);
    let portable_binding = admitted.binding().cloned();
    let job = store_call(state.clone(), move |store, _timeout| {
        let _dataset_guard = dataset_guard;
        store.create_job_with_id_owning_output(
            job_id,
            CreateJob {
                job_type: training_job_type,
                project_id: Some(project_id),
                project_name: Some(project_name),
                payload: job_payload,
                requested_gpu,
                source_job_id,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status,
                memory_warning,
            },
            portable_binding.as_ref(),
            owned_output.as_deref(),
        )
    })
    .await?;
    admitted.continue_for(&state, &job);
    publish(&state, "job.updated", &job);
    request_queue_publish(&state);
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// Most image names a subject-mask refusal lists before summarising the rest as "and N more".
const SUBJECT_MASK_REFUSAL_NAME_CAP: usize = 10;

/// The subject-mask prepass of a training submit (sc-2124). `None` when the run reads no subject
/// mask (see [`sceneworks_core::training::subject_mask_consumer`]) or every image already has one;
/// otherwise the `subjectMaskPrepass` payload — `{ projectId, datasetId, datasetRoot, items:
/// [{itemId, imagePath, contentHash}] }`, the shape of a `dataset_subject_mask` job — naming the images whose
/// masks the worker generates with SAM3 before it trains (a dry run only validates that it would).
///
/// Refused here, as a field error on the technique's field, is only what generation cannot fix:
/// - an image SAM3 already examined and found no subject in (an empty mask — regenerating would
///   find none again), naming the images and the fix;
/// - for a real run, a SAM3 Person Segmenter that is not installed (nothing is downloaded
///   mid-job), naming the model to install.
async fn training_subject_mask_prepass(
    state: &AppState,
    project_id: &str,
    dataset: &sceneworks_core::training::TrainingDataset,
    subject_mask_consumer: Option<&'static str>,
    dry_run: bool,
) -> Result<Option<Value>, ApiError> {
    let Some(field) = subject_mask_consumer else {
        return Ok(None);
    };
    let report = project_call(state.clone(), {
        let project_id = project_id.to_owned();
        let dataset_id = dataset.id.clone();
        move |store| store.training_dataset_subject_mask_report(&project_id, &dataset_id)
    })
    .await?;
    let name_of = |item_id: &str| {
        dataset
            .items
            .iter()
            .find(|item| item.id == item_id)
            .map(|item| item.display_name.clone())
            .unwrap_or_else(|| item_id.to_owned())
    };
    let list = |names: Vec<String>| {
        let shown = names.len().min(SUBJECT_MASK_REFUSAL_NAME_CAP);
        let mut text = names[..shown].join(", ");
        if names.len() > shown {
            text.push_str(&format!(" and {} more", names.len() - shown));
        }
        text
    };
    let technique = if field == sceneworks_core::training::SUBJECT_MASK_LOSS_KEY {
        "Subject-masked loss"
    } else {
        "The subject-restricted normal loss"
    };
    let empty = report
        .items
        .iter()
        .filter(|item| item.has_mask && item.empty)
        .map(|item| name_of(&item.item_id))
        .collect::<Vec<_>>();
    if !empty.is_empty() {
        return Err(training_field_error(
            field,
            format!(
                "{technique} needs a subject on every dataset image, but subject mask generation \
                 found no person in {} of {}: {}. Upload a subject mask for those images in Data \
                 Sets, remove them from the dataset, or turn off {technique}.",
                empty.len(),
                report.items.len(),
                list(empty)
            ),
        ));
    }
    let missing = report
        .items
        .iter()
        .filter(|item| !item.has_mask)
        .map(|item| item.item_id.clone())
        .collect::<Vec<_>>();
    if missing.is_empty() {
        return Ok(None);
    }
    if !dry_run && !subject_segmenter_installed(state).await? {
        return Err(training_field_error(
            field,
            format!(
                "{technique} needs a subject mask on every dataset image; {} of {} have none, and \
                 the SAM3 Person Segmenter that generates them is not installed. Install \
                 \"SAM3 Person Segmenter\" from the Models screen, or generate or upload the masks \
                 in Data Sets.",
                missing.len(),
                report.items.len()
            ),
        ));
    }
    let (targets, dataset_root, _) = project_call(state.clone(), {
        let project_id = project_id.to_owned();
        let dataset_id = dataset.id.clone();
        move |store| {
            store.training_dataset_subject_mask_targets(&project_id, &dataset_id, Some(&missing))
        }
    })
    .await?;
    let items = targets
        .iter()
        .map(|target| {
            json!({
                "itemId": target.item_id,
                "imagePath": target.image_path.display().to_string(),
                "contentHash": target.content_hash,
            })
        })
        .collect::<Vec<_>>();
    Ok(Some(json!({
        "projectId": project_id,
        "datasetId": dataset.id,
        "datasetRoot": dataset_root.display().to_string(),
        "items": items,
    })))
}

/// Whether the catalog's SAM3 Person Segmenter (`sam3_person_segment`, the model the
/// subject-mask generation loads) is installed — the Models screen's own install state.
async fn subject_segmenter_installed(state: &AppState) -> Result<bool, ApiError> {
    Ok(crate::models::model_catalog_snapshot(state)
        .await?
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(SUBJECT_SEGMENTER_MODEL_ID))
        .and_then(|entry| entry.get("installState").and_then(Value::as_str))
        == Some("installed"))
}

/// Catalog id of the SAM3 person segmenter subject-mask generation loads (the model-source seam's
/// fixed `dataset_subject_mask` utility model).
pub(crate) const SUBJECT_SEGMENTER_MODEL_ID: &str = "sam3_person_segment";

fn training_plan_error_to_api_error(
    error: sceneworks_core::training::TrainingPlanError,
) -> ApiError {
    sceneworks_core::training::policy_refusal(error).into()
}

/// Final adapter files a trainer is required to produce. Wan A14B is a dual-expert model and its
/// production trainers write one adapter per noise expert; declaring only the primary high-noise
/// path let completion register a half-trained stack while silently dropping the low expert.
pub(crate) fn training_adapter_manifest_files(
    plan: &sceneworks_core::training::TrainingPlan,
) -> Vec<String> {
    if plan.target.kernel != "wan_moe_lora" {
        return vec![plan.output.file_name.clone()];
    }
    ["high_noise", "low_noise"]
        .into_iter()
        .map(|suffix| training_file_with_suffix(&plan.output.file_name, suffix))
        .collect()
}

fn training_file_with_suffix(file_name: &str, suffix: &str) -> String {
    match file_name.rsplit_once('.') {
        Some((stem, extension)) => format!("{stem}.{suffix}.{extension}"),
        None => format!("{file_name}.{suffix}"),
    }
}

/// Write the resolved training plan to `<output_dir>/training-config.json` at submit time as a
/// human-readable record of the settings for a run (config hyperparameters, dataset, target, and
/// provenance snapshot) — the exact JSON otherwise trapped in the jobs store. Written up front so
/// the file sits next to the produced adapter and survives even a run that later fails or is
/// abandoned. Creates the output dir if the worker has not yet done so.
///
/// Best-effort and purely informational: the worker and LoRA registration both drive off the job
/// payload, never this file, so any dir/serialize/write failure is logged and swallowed rather
/// than failing the training submit.
pub(crate) async fn write_training_config_snapshot(output_dir: &std::path::Path, plan: &Value) {
    if let Err(error) = tokio::fs::create_dir_all(output_dir).await {
        tracing::warn!(
            event = "training_config_snapshot_dir_failed",
            path = %output_dir.display(),
            error = %error,
            "failed to create output dir for training-config.json — skipping"
        );
        return;
    }
    let path = output_dir.join("training-config.json");
    let bytes = match serde_json::to_vec_pretty(plan) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(
                event = "training_config_snapshot_serialize_failed",
                error = %error,
                "failed to serialize training plan for training-config.json — skipping"
            );
            return;
        }
    };
    if let Err(error) = tokio::fs::write(&path, bytes).await {
        tracing::warn!(
            event = "training_config_snapshot_write_failed",
            path = %path.display(),
            error = %error,
            "failed to write training-config.json — skipping (training submit continues)"
        );
    }
}

/// Absolute path to the target's base model weights on the worker host. Prefers a
/// locally-converted MLX model dir (`requiresConversion` models like Wan), then the
/// Hugging Face hub snapshot for the target's repo, falling back to the local models
/// directory. The path need not exist yet — model installation is a separate job; the
/// dry-run plan only records where the kernel will read from.
pub(crate) fn resolve_base_model_path(target: &TrainingTarget, data_dir: &FsPath) -> String {
    if target.base_model == sceneworks_core::training::ideogram::BASE_ID {
        return sceneworks_core::training::ideogram::base_snapshot(data_dir)
            .unwrap_or_else(|| data_dir.join("models").join(&target.base_model))
            .display()
            .to_string();
    }
    if target.base_model == sceneworks_core::training::flux3::BASE_ID {
        return flux3_training_snapshot(data_dir).display().to_string();
    }
    // Locally-converted MLX model: `requiresConversion` models (Wan TI2V-5B / A14B) keep
    // their usable weights in the app-managed `<data>/models/mlx/<id>` tree, NOT the HF cache
    // — which holds only the native *source* checkpoint the converter consumes. Inference reads
    // the converted dir via `video_jobs::local_mlx_dir` (gated on `config.json`); training must
    // read the same tree, so prefer it whenever it is populated. The converted dir is keyed by
    // the manifest model id, which equals `target.base_model` for every conversion target.
    let converted = data_dir.join("models").join("mlx").join(&target.base_model);
    if converted.join("config.json").is_file() {
        return converted.display().to_string();
    }
    // macOS Wan: the trainer loads the installed MLX turnkey's dense tier, NOT the Windows/Linux
    // diffusers `base_model_repo` below (never installed on macOS) — sc-13878. Inert off-Mac / non-Wan.
    if let Some(path) = macos_wan_base_path(data_dir, target) {
        return path;
    }
    if let Some((tier, _)) = platform_ltx_training_tier(target, data_dir, std::env::consts::OS) {
        return tier.display().to_string();
    }
    if let Some(repo) = target
        .base_model_repo
        .as_deref()
        .map(str::trim)
        .filter(|repo| !repo.is_empty())
    {
        if let Some(cache_path) = huggingface_repo_cache_path(data_dir, repo) {
            // The diffusers component tree (tokenizer/ text_encoder/ transformer/ vae/) the
            // trainer and pipeline read lives inside the resolved snapshot dir
            // (snapshots/<rev>/), not at the repo cache root — which holds only blobs/ refs/
            // snapshots/. Descend into the main snapshot so callers get a usable component
            // root, exactly as inference does. Fall back to the cache root when no snapshot is
            // materialized yet (the path need not exist at dry-run time).
            let snapshots = huggingface_snapshot_dirs(&cache_path);
            // Hand the LTX-2.3 trainer the snapshot that actually carries the packed `q4/` tier: on a
            // cache split across two bundle revisions that is not always the ranked-first one, and the
            // worker loads `plan.target.baseModelPath` verbatim, so the gate and the path it records
            // must agree on one snapshot (#2953). With no complete tier anywhere — a dry run against an
            // uninstalled base — this falls through to the shared resolution below unchanged.
            if is_ltx23_packed_training_target(target) {
                if let Some(snapshot) = ltx_q4_training_snapshot(&snapshots) {
                    return snapshot.join("q4").display().to_string();
                }
            }
            if let Some(snapshot) = snapshots.into_iter().next() {
                // Iris depth and restoration are separate exports in one pinned repository.
                // Bind only the task directory the trainer loads, even when both are installed.
                if target.kernel == "iris_train" {
                    let task_dir = match target.base_model.as_str() {
                        "iris_3b_depth" => Some("depth"),
                        "iris_3b_restore" => Some("upscaler"),
                        _ => None,
                    };
                    if let Some(task_dir) = task_dir {
                        return snapshot.join(task_dir).display().to_string();
                    }
                }
                return tiered_turnkey_train_dir(snapshot, target)
                    .display()
                    .to_string();
            }
            return cache_path.display().to_string();
        }
    }
    data_dir
        .join("models")
        .join(safe_download_dir(&target.base_model))
        .display()
        .to_string()
}

/// Training always selects the known publisher base revision, never whichever refs/main snapshot
/// sorts first, a converted generation directory, or an unproven q4/q8 tier.
fn flux3_training_snapshot(data_dir: &FsPath) -> PathBuf {
    use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
    sceneworks_core::produced_artifacts::flux3_receipted_snapshot(
        data_dir,
        BASE_REPO,
        BASE_REVISION,
        BASE_ID,
    )
    // The existing uninstalled app-managed location is only a weights-free plan placeholder.
    // Neither training_base_model_status nor TrainerLoadInputs accepts it as installation
    // authority: both independently require the exact receipt-backed publisher snapshot.
    .unwrap_or_else(|| data_dir.join("models").join(BASE_ID))
}

/// Whether a diffusers component tree roots here, keyed on its denoiser dir. DiT models (Krea 2 Raw,
/// LTX, Z-Image) pack the backbone under `transformer/`; the SDXL family (SDXL, RealVisXL, Kolors,
/// Illustrious) packs it under `unet/`, never `transformer/` — the same split
/// `image_jobs::base::standard_tier_subdir` probes for on the generation side.
fn has_backbone_dir(root: &FsPath) -> bool {
    root.join("transformer").is_dir() || root.join("unet").is_dir()
}

/// Whether a resolved HF snapshot is a tiered-turnkey re-host (epic 9992): tier subdirs (`bf16/ q8/
/// q4/`) with NO flat component tree at the root. A flat diffusers snapshot (z-image / lens / the
/// retired `krea/Krea-2-Raw` tree, `stabilityai/stable-diffusion-xl-base-1.0`) roots its backbone
/// dir and is NOT tiered.
fn snapshot_is_tiered_turnkey(snapshot: &FsPath) -> bool {
    !has_backbone_dir(snapshot)
        && (snapshot.join("bf16").is_dir()
            || snapshot.join("q8").is_dir()
            || snapshot.join("q4").is_dir())
}

/// Whether a `bf16/` tier holds the dense component tree the trainer needs (backbone,
/// `text_encoder/`, `vae/`). The repo-level completion marker does NOT certify a tier (sc-9909), so
/// check the actual dirs. Testing the backbone as `transformer/`-only silently reported every
/// SDXL-family tiered turnkey as un-installed, since those pack `unet/` (sc-10613).
fn bf16_component_tree_present(bf16: &FsPath) -> bool {
    if !has_backbone_dir(bf16) {
        return false;
    }
    if bf16.join("text_encoder").is_dir() && bf16.join("vae").is_dir() {
        return true;
    }
    // sc-14980: a SPLIT tier ships only the components it owns, and declares exactly those in its
    // own `model_index.json`. Mage-Flow's bf16 tier is the DiT + scheduler; its text encoder and VAE
    // are bit-identical across all six variants and are hosted once as shared co-requisites, so
    // requiring them *inside* the tier would report a complete, trainable install as
    // `TrainingTierMissing` forever.
    //
    // This arm is purely ADDITIVE — it is only reached when the classic check already failed, and it
    // only passes when the tier DECLARES a component set that excludes text_encoder/vae and has
    // every declared component on disk. A tier that declares `text_encoder` (krea-2-raw-mlx's bf16
    // declares transformer + text_encoder + tokenizer + vae + scheduler, and every SDXL-family
    // turnkey the same) still fails here exactly as before, so no existing target is weakened.
    let Some(declared) = sceneworks_core::mlx_tier_completeness::tier_declared_components(bf16)
    else {
        return false;
    };
    !declared.is_empty()
        && !declared.iter().any(|component| component == "text_encoder")
        && declared
            .iter()
            .all(|component| bf16.join(component).is_dir())
}

/// LTX is the packed-training exception to the dense-tier rule: both native trainers run QLoRA
/// directly against the SceneWorks turnkey's packed tier (`q4/` by default, or `q8/` under
/// explicit QLoRA opt-in) and its sibling Gemma encoder. Pin the exact LTX files so a partial,
/// generation-only download cannot pass the run gate.
fn ltx_packed_tier_files_present(snapshot: &FsPath, tier: &str) -> bool {
    let dir = snapshot.join(tier);
    [
        "quantize_config.json",
        "transformer.safetensors",
        "connector.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
    ]
    .iter()
    .all(|file| dir.join(file).is_file())
}

fn ltx_q4_tier_files_present(snapshot: &FsPath) -> bool {
    ltx_packed_tier_files_present(snapshot, "q4")
}

/// Whether this target runs QLoRA against the FLAT packed `q4/` LTX-2.3 turnkey tier — as opposed to
/// LTX-2.5's nested `dev/q4/` identity, or the dense `bf16/` tier every other tiered turnkey trains on.
fn is_ltx23_packed_training_target(target: &TrainingTarget) -> bool {
    target.kernel == "ltx_mlx_lora" && target.base_model != "ltx_2_5"
}

/// The installed platform-specific packed LTX training tier and its readiness. Both callers use
/// the immutable row that Model Manager installs. A legacy install still uses its existing lookup
/// when the platform tier is absent.
pub(crate) fn platform_ltx_training_tier(
    target: &TrainingTarget,
    data_dir: &FsPath,
    os: &str,
) -> Option<(PathBuf, TrainingBaseStatus)> {
    if target.kernel != "ltx_mlx_lora" {
        return None;
    }
    let source = sceneworks_core::model_artifacts::platform_tiers::builtin_platform_tier_source(
        &target.base_model,
        "q4",
        os,
        target.base_model_repo.as_deref()?,
    )?;
    let snapshot = sceneworks_core::hf_snapshot::huggingface_pinned_tier_snapshot_dir(
        data_dir,
        &source.repo,
        &source.revision,
        &source.files,
    )?;
    let (path, status) = if target.base_model == "ltx_2_5" {
        let status = if ltx25_q4_training_tier_present(&snapshot) {
            TrainingBaseStatus::Ready
        } else {
            TrainingBaseStatus::TrainingTierMissing
        };
        (
            snapshot.join(sceneworks_core::training_paths::ltx25_training_tier_subdirectory()),
            status,
        )
    } else {
        let status = if !ltx_q4_tier_files_present(&snapshot) {
            TrainingBaseStatus::TrainingTierMissing
        } else if sceneworks_core::text_encoder_selection::ltx_catalog_gemma_dir(data_dir).is_none()
        {
            TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE)
        } else {
            TrainingBaseStatus::Ready
        };
        (snapshot.join("q4"), status)
    };
    Some((path, status))
}

/// The LTX-2.3 turnkey snapshot whose packed `q4/` tier is complete, searched across EVERY
/// materialized snapshot of the repo cache rather than only the ranked-first one.
///
/// Hugging Face keeps each filtered download under the revision it was fetched at, so a real install
/// straddles two snapshots whenever the bundle pin moves: an install predating the sc-18853 bump
/// keeps `q4/` under the parent revision while any later fetch materializes the bumped one.
/// Generation tolerates exactly that split — the worker scans both bundle revisions for a complete
/// tier (`ltx_bundle_subdir_across_revisions`, sc-18853) — so a gate that reads one snapshot refuses
/// a real run whose weights the trainer would have loaded happily. That is the
/// "installed for generation, but training needs the packed q4 tier" dead end in #2953. Ranked order
/// is preserved, so the `refs/main` / fullest snapshot still wins when several carry the tier.
fn ltx_q4_training_snapshot(snapshots: &[PathBuf]) -> Option<&PathBuf> {
    snapshots
        .iter()
        .find(|snapshot| ltx_q4_tier_files_present(snapshot))
}

/// How the LTX-2.3 Gemma-3 co-requisite is named to the user when it is what blocks a real run.
/// Names the `gemma/` directory as well as the encoder, because the manifest installs it as its own
/// filtered download (`files: ["gemma/*"]`, ~26 GB) separate from the `q4/` tier — so "the model is
/// installed" and "this encoder is installed" are genuinely independent facts on disk.
pub(crate) const LTX_GEMMA_CO_REQUISITE: &str =
    "Gemma-3 text encoder co-requisite (the bundle's `gemma/`)";

/// Whether a complete Gemma-3 co-requisite is reachable for an LTX-2.3 run: the snapshot the tier
/// resolved from first, then its siblings.
///
/// The trainer resolves its `LoadSpec::text_encoder` through the worker's `bundled_ltx_gemma_dir`,
/// which already scans sibling revisions for precisely this reason (sc-14377 — "Hugging Face can
/// retain different filtered downloads in different snapshot revisions"). Requiring `gemma/` inside
/// the tier's own snapshot made this gate stricter than the loader it exists to predict, so a
/// split-cache install was refused at submit even though the trainer resolves it.
fn ltx_gemma_co_requisite_present(snapshots: &[PathBuf], tier_snapshot: &FsPath) -> bool {
    use sceneworks_core::safetensors::gemma_text_encoder_dir_is_complete;
    gemma_text_encoder_dir_is_complete(&tier_snapshot.join("gemma"))
        || snapshots.iter().any(|snapshot| {
            snapshot.as_path() != tier_snapshot
                && gemma_text_encoder_dir_is_complete(&snapshot.join("gemma"))
        })
}

/// Pre-flight status for the LTX-2.3 packed lane over a materialized turnkey cache: `Ready` only when
/// a complete `q4/` tier AND a complete Gemma co-requisite are both reachable somewhere in it.
///
/// Otherwise the two blockers are reported SEPARATELY, because they are separate downloads with
/// separate remedies: no complete packed tier anywhere is `TrainingTierMissing`, while a complete
/// tier whose Gemma encoder is absent or torn is `TrainingCoRequisiteMissing` (#2953). Never
/// `Missing` — the repo itself is on disk by the time this runs.
fn ltx23_packed_training_status(snapshots: &[PathBuf]) -> TrainingBaseStatus {
    match ltx_q4_training_snapshot(snapshots) {
        Some(snapshot) if ltx_gemma_co_requisite_present(snapshots, snapshot) => {
            TrainingBaseStatus::Ready
        }
        // The packed tier is complete and the Gemma encoder is not: report THAT, rather than a
        // tier the user already has. These two causes carry different remedies, and collapsing
        // them is what left #2953 unexitable — "install the packed q4 tier" to someone whose q4
        // tier is already whole is advice that cannot work however many times it is followed.
        Some(_) => TrainingBaseStatus::TrainingCoRequisiteMissing(LTX_GEMMA_CO_REQUISITE),
        None => TrainingBaseStatus::TrainingTierMissing,
    }
}

/// LTX-2.5 is also packed-tier training, but its undistilled training identity is nested under
/// `dev/{tier}/` (`dev/q4/` by default, or `dev/q8/` under explicit QLoRA opt-in) and self-contains
/// its Gemma-4 text encoder. Pin the same complete component set the generation worker requires so
/// a partial nested install cannot pass the training gate.
fn ltx25_packed_tier_files_present(snapshot: &FsPath, tier: &str) -> bool {
    let Some(subdirectory) =
        sceneworks_core::training_paths::ltx25_training_tier_subdirectory_for(tier)
    else {
        return false;
    };
    let dir = snapshot.join(subdirectory);
    [
        "split_model.json",
        "transformer.safetensors",
        "connector.safetensors",
        "text_encoder.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
        "diffusion_vae_encoder.safetensors",
        "vae_diffusion_decoder.safetensors",
        "audio_vae.safetensors",
        "vocoder.safetensors",
        "spatial_upsampler.safetensors",
        "temporal_upsampler.safetensors",
        "duration_head.safetensors",
    ]
    .iter()
    .all(|file| dir.join(file).is_file())
}

fn ltx25_q4_training_tier_present(snapshot: &FsPath) -> bool {
    ltx25_packed_tier_files_present(snapshot, "q4")
}

/// The tier subdirectory training reads, as path segments so the caller joins them with the
/// platform separator (a `"dev/q4"` literal would embed a forward slash on Windows).
fn training_tier_segments(target: &TrainingTarget) -> &'static [&'static str] {
    if target.kernel == "ltx_mlx_lora" {
        &["q4"]
    } else {
        &["bf16"]
    }
}

fn training_tier_present(snapshot: &FsPath, target: &TrainingTarget) -> bool {
    if target.base_model == "ltx_2_5" {
        ltx25_q4_training_tier_present(snapshot)
    } else if target.kernel == "ltx_mlx_lora" {
        // Single-snapshot form. `training_base_model_status` routes the LTX-2.3 lane through
        // `ltx23_packed_training_status` instead, which searches the whole repo cache (#2953); this
        // arm remains the conservative fallback for a hypothetical packed target with no tier split.
        ltx_q4_tier_files_present(snapshot)
            && sceneworks_core::safetensors::gemma_text_encoder_dir_is_complete(
                &snapshot.join("gemma"),
            )
    } else {
        bf16_component_tree_present(&snapshot.join("bf16"))
    }
}

/// For a tiered-turnkey re-host (epic 9992 Krea 2 Raw: `SceneWorks/krea-2-raw-mlx` ships `bf16/ q8/ q4/`
/// tier subdirs), training reads the DENSE `bf16/` tier — the trainer needs the full-precision base, and
/// the bf16 tier is byte-identical to the retired `krea/Krea-2-Raw` diffusers tree. A flat diffusers
/// snapshot (transformer/ at the root) is returned unchanged, so this is backward-compatible. Mirrors
/// how generation resolves a tier subdir via `krea_model_subdir`.
fn tiered_turnkey_train_dir(
    snapshot: std::path::PathBuf,
    target: &TrainingTarget,
) -> std::path::PathBuf {
    if target.base_model == "ltx_2_5" {
        return snapshot.join(sceneworks_core::training_paths::ltx25_training_tier_subdirectory());
    }
    if snapshot_is_tiered_turnkey(&snapshot) {
        return training_tier_segments(target)
            .iter()
            .fold(snapshot, |dir, segment| dir.join(segment));
    }
    snapshot
}

// ---- macOS Wan training-base resolution (sc-13878) ----
//
// The three Wan targets (`wan_lora` 5B + the two A14B MoE) name a Windows/Linux torch/diffusers
// `base_model_repo` (`Wan-AI/Wan2.2-*-Diffusers`). That repo is gated to `platforms:[windows,linux]`
// in the manifest, so macOS NEVER installs it — macOS installs the pre-converted MLX turnkey
// (`SceneWorks/wan2.2-*-mlx`, `platforms:[macos]`) and routes the job to the in-process native MLX
// trainer (`MLX_ROUTED_TRAINING_KERNELS` → mlx-gen-wan). So on macOS the pre-flight gate and the
// base-path resolver must key off the MLX turnkey, not the diffusers repo, or every real Wan train
// click 400s "not installed" against a repo that cannot exist there while the weights the trainer
// actually loads sit installed. Off-Mac and for non-Wan targets these overrides are inert (`None`),
// so the shared diffusers-turnkey logic below is unchanged.

/// The macOS MLX turnkey repo the native Wan trainer loads for a Wan `base_model`, or `None` for a
/// non-Wan base. The per-platform counterpart to the target's diffusers `base_model_repo`. Mirrors the
/// worker's generation-side `resolve_wan_model_dir` (video_jobs.rs) 1:1; a manifest-parity test
/// (`macos_wan_repos_match_manifest_macos_downloads`) pins each pair so the two cannot drift.
#[cfg(target_os = "macos")]
pub(crate) fn macos_wan_mlx_repo(base_model: &str) -> Option<&'static str> {
    match base_model {
        "wan_2_2" => Some("SceneWorks/wan2.2-ti2v-5b-mlx"),
        "wan_2_2_t2v_14b" => Some("SceneWorks/wan2.2-t2v-a14b-mlx"),
        "wan_2_2_i2v_14b" => Some("SceneWorks/wan2.2-i2v-a14b-mlx"),
        _ => None,
    }
}

/// The resolved MLX turnkey snapshot dir for a Wan `base_model` on macOS, or `None` when the turnkey
/// is not materialized (nor a Wan base). Same HF-cache resolution the shared logic uses.
#[cfg(target_os = "macos")]
fn macos_wan_turnkey_snapshot(data_dir: &FsPath, base_model: &str) -> Option<PathBuf> {
    let repo = macos_wan_mlx_repo(base_model)?;
    huggingface_repo_cache_path(data_dir, repo)
        .and_then(|cache| huggingface_snapshot_dirs(&cache).into_iter().next())
}

/// The dense (bf16) MLX Wan training weights inside a resolved turnkey `snapshot`, or `None` when only
/// a quantized generation tier (q4/q8) is present. Training needs full precision — the trainer freezes
/// the bf16 DiT and learns f32 adapter factors, so a q4/q8-only install is present-but-not-trainable.
/// The turnkey ships the dense tier either as a `bf16/` subdir (the quant-matrix layout) or, on legacy
/// installs, as the flat snapshot root itself; both are the flat MLX layout the trainer reads directly,
/// so prefer the `bf16/` subdir and fall back to the root. The `q4/`/`q8/` subdirs are never selected.
#[cfg(target_os = "macos")]
fn wan_mlx_dense_train_dir(snapshot: &FsPath) -> Option<PathBuf> {
    use sceneworks_core::mlx_tier_completeness::wan_tier_complete;
    let bf16 = snapshot.join("bf16");
    if wan_tier_complete(&bf16) {
        return Some(bf16);
    }
    if wan_tier_complete(snapshot) {
        return Some(snapshot.to_path_buf());
    }
    None
}

/// macOS Wan override for the pre-flight training-base status, or `None` (fall through to the shared
/// diffusers-turnkey logic) off-Mac or for a non-Wan target. `Ready` when the turnkey's dense tier is
/// present; `TrainingTierMissing` when the turnkey is installed for generation (e.g. only q4) but has no
/// dense tier; `Missing` when the turnkey is not installed at all.
fn macos_wan_base_status(data_dir: &FsPath, target: &TrainingTarget) -> Option<TrainingBaseStatus> {
    #[cfg(target_os = "macos")]
    {
        if macos_wan_mlx_repo(&target.base_model).is_some() {
            // A locally-converted dir (`<data>/models/mlx/<id>`, keyed on config.json) is what
            // `resolve_base_model_path` returns FIRST, so honor it here too or the gate and resolver
            // disagree. This is the legacy local-conversion tree; the turnkey is the standard install.
            let converted = data_dir.join("models").join("mlx").join(&target.base_model);
            if converted.join("config.json").is_file() {
                return Some(TrainingBaseStatus::Ready);
            }
            return Some(
                match macos_wan_turnkey_snapshot(data_dir, &target.base_model) {
                    Some(snapshot) if wan_mlx_dense_train_dir(&snapshot).is_some() => {
                        TrainingBaseStatus::Ready
                    }
                    Some(_) => TrainingBaseStatus::TrainingTierMissing,
                    None => TrainingBaseStatus::Missing,
                },
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (data_dir, target);
    }
    None
}

/// macOS Wan override for the base-model path the trainer loads, or `None` (fall through) off-Mac or
/// for a non-Wan target. Prefers the dense tier; when only a quant tier is present (a real run is gated
/// `TrainingTierMissing` anyway) falls back to the snapshot root so a dry run still resolves a real path.
fn macos_wan_base_path(data_dir: &FsPath, target: &TrainingTarget) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        if macos_wan_mlx_repo(&target.base_model).is_some() {
            if let Some(snapshot) = macos_wan_turnkey_snapshot(data_dir, &target.base_model) {
                let dir = wan_mlx_dense_train_dir(&snapshot).unwrap_or(snapshot);
                return Some(dir.display().to_string());
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (data_dir, target);
    }
    None
}

/// Single source of truth for where a training run's adapter is written and its
/// LoRA registered, derived only from trusted inputs: the scope, the owning
/// project, and the pre-allocated LoRA id. `create_training_job` uses it to place
/// the plan's output dir at submit time, and `register_trained_lora` recomputes
/// it at completion so a (mutable) job payload can never redirect a manifest
/// write outside the two canonical LoRA manifests. Returns
/// `(output_dir, manifest_path)`.
pub(crate) async fn resolve_training_output_location(
    state: &AppState,
    scope: &str,
    project_id: Option<&str>,
    lora_id: &str,
) -> Result<(PathBuf, PathBuf), ApiError> {
    match scope {
        "project" => {
            let project_id = project_id.ok_or_else(|| {
                ApiError::bad_request("Project-scoped training requires a project id")
            })?;
            let loras_dir = project_path_for_id(state.clone(), project_id)
                .await?
                .join("loras");
            Ok((loras_dir.join(lora_id), loras_dir.join("manifest.jsonc")))
        }
        "global" => {
            let loras_dir = state.settings.data_dir.join("loras");
            Ok((
                loras_dir.join(lora_id),
                state
                    .settings
                    .config_dir
                    .join("manifests")
                    .join("user.loras.jsonc"),
            ))
        }
        other => Err(ApiError::bad_request(format!(
            "Unsupported training outputScope: {other}. Use project or global."
        ))),
    }
}

/// The control-overlay analog of [`resolve_training_output_location`] (sc-10165, epic 10159 B4). A
/// registered ControlNet overlay is a distinct artifact class from a LoRA — it applies at inference on a
/// frozen base via a strict-control lane, not as a mergeable adapter — so it gets its own store + manifest
/// (`control-overlays/` + `control_overlays.jsonc`), never the LoRA tree. Same trusted-input recomputation
/// discipline: the id is validated to a safe path component before it can name a dir/manifest. Returns
/// `(output_dir, manifest_path)`.
pub(crate) async fn resolve_control_overlay_output_location(
    state: &AppState,
    scope: &str,
    project_id: Option<&str>,
    overlay_id: &str,
) -> Result<(PathBuf, PathBuf), ApiError> {
    match scope {
        "project" => {
            let project_id = project_id.ok_or_else(|| {
                ApiError::bad_request("Project-scoped training requires a project id")
            })?;
            let overlays_dir = project_path_for_id(state.clone(), project_id)
                .await?
                .join("control-overlays");
            Ok((
                overlays_dir.join(overlay_id),
                overlays_dir.join("manifest.jsonc"),
            ))
        }
        "global" => {
            let overlays_dir = state.settings.data_dir.join("control-overlays");
            Ok((
                overlays_dir.join(overlay_id),
                state
                    .settings
                    .config_dir
                    .join("manifests")
                    .join("user.control_overlays.jsonc"),
            ))
        }
        other => Err(ApiError::bad_request(format!(
            "Unsupported training outputScope: {other}. Use project or global."
        ))),
    }
}

/// The full-base-fine-tune analog of [`resolve_training_output_location`] (sc-15036, epic 14034 F6).
///
/// A full fine-tune produces a **base model**, not an adapter, so it is registered into the MODEL
/// catalog (`user.models.jsonc`) and its weights land under `<data>/models/finetunes/<id>` — never
/// the LoRA tree, whose entries the Studio offers as adapters to stack onto a base.
///
/// Deliberately takes no `scope`: the model catalog has exactly one user manifest and it is
/// **global** (the worker's `model_manifest_target` allow-list hard-restricts a model write to
/// `<config>/manifests/user.models.jsonc`, and the catalog build reads only that file). There is no
/// project-scoped model store to honour a `"project"` scope with, so rather than silently writing a
/// project-scoped request to the global manifest, the caller records the effective scope on the
/// entry. `<data>/models` is already an allowed training output root worker-side.
pub(crate) fn resolve_finetune_output_location(
    state: &AppState,
    finetune_id: &str,
) -> (PathBuf, PathBuf) {
    (
        state
            .settings
            .data_dir
            .join("models")
            .join("finetunes")
            .join(finetune_id),
        state
            .settings
            .config_dir
            .join("manifests")
            .join("user.models.jsonc"),
    )
}

/// Maps a control training target's family to its inference-side control identity (sc-10165, B4): the
/// [`STRICT_CONTROL_ENGINES`](../../../crates/sceneworks-worker) engine id + the frozen base model the
/// trained overlay applies on at generation time. The inference base is DISTINCT from the training base —
/// e.g. `krea_2` trains against `krea_2_raw` but the overlay applies on `krea_2_turbo` (the deployed base
/// the control branch was frozen against; the trainer records the same in its overlay meta). Returns
/// `None` for a family with no candle control-inference lane (a control overlay nothing can run).
pub(crate) fn control_overlay_inference_identity(
    family: &str,
) -> Option<(&'static str, &'static str)> {
    match family {
        "krea_2" => Some(("krea_2_turbo_control", "krea_2_turbo")),
        _ => None,
    }
}

/// Rejects a LoRA id that is not a single safe path component, so a crafted job
/// payload cannot escape the LoRA output/manifest tree via `..` or path
/// separators. Server-generated ids (`lora_<hex>`) always pass.
pub(crate) fn validate_lora_id_component(lora_id: &str) -> Result<(), ApiError> {
    let invalid = lora_id.is_empty()
        || lora_id == "."
        || lora_id == ".."
        || lora_id.contains("..")
        || lora_id.chars().any(|character| {
            !(character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.'))
        });
    if invalid {
        return Err(ApiError::bad_request(format!(
            "Invalid LoRA id for training output: {lora_id}"
        )));
    }
    Ok(())
}

/// Outcome of the pre-flight training-base check. Splitting "nothing on disk" from "the model is
/// installed for generation but its dense training tier isn't" lets the run-gate give the second case
/// an actionable "install the training tier" message instead of a bare "not installed" — the exact
/// confusion the #1694 fix surfaced (sc-13860, AC #4). `TrainingCoRequisiteMissing` carries that same
/// principle one step further for a tier whose sibling downloads can be absent independently (#2953).
/// Every non-`Ready` state blocks a real run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrainingBaseStatus {
    /// The dense training weights are present on disk — a real run can proceed.
    Ready,
    /// The base repo IS on disk but its family-specific training tier is absent (`bf16/` generally,
    /// packed `q4/` for LTX).
    TrainingTierMissing,
    /// The family-specific training tier IS complete, but a separately-downloaded co-requisite the
    /// trainer loads alongside it — named by the payload — is absent or torn. Distinct from
    /// [`TrainingBaseStatus::TrainingTierMissing`] because the remedy is different: re-installing the
    /// tier cannot fix it, so blaming the tier sends the user round a loop they cannot exit (#2953).
    TrainingCoRequisiteMissing(&'static str),
    /// Nothing for this base is on disk — the model was never installed.
    Missing,
}

/// Project the ordinary training admission probe into the live model catalog. A generation
/// variant's broader cache search alone cannot certify the exact training snapshot.
pub(crate) fn annotate_training_base_statuses(
    model: &mut Value,
    targets: &[TrainingTarget],
    data_dir: &FsPath,
) {
    let Some(id) = model.get("id").and_then(Value::as_str) else {
        return;
    };
    let statuses: JsonObject = targets
        .iter()
        .filter(|target| target.base_model == id)
        // These task-specific trainers admit a selected tier or task resource set separately.
        .filter(|target| {
            !sceneworks_core::training::is_minimax_h3_image_training_kernel(&target.kernel)
                && (!sceneworks_core::training::iris::is_iris_training_kernel(&target.kernel)
                    || sceneworks_core::iris_task_training::task_objective(
                        &target.kernel, &target.base_model,
                    ) == Some(sceneworks_core::training::iris::IrisObjective::Depth))
        })
        .map(|target| {
            if sceneworks_core::iris_task_training::task_objective(&target.kernel, &target.base_model)
                == Some(sceneworks_core::training::iris::IrisObjective::Depth)
            {
                let refusal = sceneworks_core::iris_task_training::iris_depth_parent_install_refusal(data_dir);
                return (
                    target.id.clone(),
                    json!({ "depthParent": {
                        "state": if refusal.is_some() { "coRequisiteMissing" } else { "ready" },
                        "detail": refusal.map(|refusal| refusal.message),
                    }}),
                );
            }
            let status = training_base_model_status(data_dir, target);
            let state = match status {
                TrainingBaseStatus::Ready => "ready",
                TrainingBaseStatus::Missing => "missing",
                TrainingBaseStatus::TrainingTierMissing => "tierMissing",
                TrainingBaseStatus::TrainingCoRequisiteMissing(_) => "coRequisiteMissing",
            };
            (
                target.id.clone(),
                json!({
                    "state": state,
                    "detail": training_base_unavailable_message_with_qlora(status, &target.base_model, false, None),
                }),
            )
        })
        .collect();
    if !statuses.is_empty() {
        model["trainingBaseStatuses"] = Value::Object(statuses);
    }
}

/// Whether the training target's base model weights are present on disk, using
/// the same resolution `model_catalog` reports: the shared Hugging Face hub
/// cache for the target's repo, or a SceneWorks-managed `data/models/<id>`
/// install marker. A real run requires [`TrainingBaseStatus::Ready`]; a dry run does not.
pub(crate) fn training_base_model_status(
    data_dir: &FsPath,
    target: &TrainingTarget,
) -> TrainingBaseStatus {
    if target.base_model == sceneworks_core::training::ideogram::BASE_ID {
        use sceneworks_core::training::ideogram;
        return match ideogram::base_snapshot(data_dir) {
            Some(snapshot) if ideogram::snapshot_has_training_files(&snapshot) => {
                TrainingBaseStatus::Ready
            }
            Some(_) => TrainingBaseStatus::TrainingTierMissing,
            None => TrainingBaseStatus::Missing,
        };
    }
    if target.base_model == sceneworks_core::training::flux3::BASE_ID {
        use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
        return match sceneworks_core::produced_artifacts::flux3_receipted_snapshot(
            data_dir,
            BASE_REPO,
            BASE_REVISION,
            BASE_ID,
        ) {
            Some(snapshot)
                if sceneworks_core::produced_artifacts::flux3_runtime_bundle_check(
                    &snapshot, BASE_ID,
                )
                .is_ok() =>
            {
                TrainingBaseStatus::Ready
            }
            Some(_) => TrainingBaseStatus::TrainingTierMissing,
            None => TrainingBaseStatus::Missing,
        };
    }
    // macOS Wan: certify the installed MLX turnkey the native trainer loads, NOT the Windows/Linux
    // diffusers `base_model_repo` below (never installed on macOS) — sc-13878. Inert off-Mac / non-Wan.
    if let Some(status) = macos_wan_base_status(data_dir, target) {
        return status;
    }
    if let Some((_, status)) = platform_ltx_training_tier(target, data_dir, std::env::consts::OS) {
        return status;
    }
    if let Some(repo) = target
        .base_model_repo
        .as_deref()
        .map(str::trim)
        .filter(|repo| !repo.is_empty())
    {
        if let Some(cache_path) = huggingface_repo_cache_path(data_dir, repo) {
            let snapshots = huggingface_snapshot_dirs(&cache_path);
            // LTX-2.3 QLoRA reads the packed `q4/` tier plus the sibling Gemma encoder, and both can
            // sit in a DIFFERENT snapshot than the ranked-first one on an install whose bundle pin has
            // moved — a split the generation lane and the trainer's own text-encoder resolver both
            // accommodate. Search the whole repo cache so this gate stops refusing installs the
            // trainer would load (#2953).
            if is_ltx23_packed_training_target(target) && !snapshots.is_empty() {
                return ltx23_packed_training_status(&snapshots);
            }
            // Tiered-turnkey re-host (epic 9992 Krea 2 Raw): training reads the DENSE `bf16/` tier, but
            // generation may have installed only the q4/q8 default. The repo-level completion marker does
            // NOT certify a tier (sc-9909), so require the bf16 component tree specifically — otherwise
            // the run-gate would green-light training on a repo that has no dense weights to train. A
            // turnkey on disk without that tier is `TrainingTierMissing`, not `Missing`.
            if let Some(snapshot) = snapshots.into_iter().next() {
                if target.base_model == "ltx_2_5" || snapshot_is_tiered_turnkey(&snapshot) {
                    return if training_tier_present(&snapshot, target) {
                        TrainingBaseStatus::Ready
                    } else {
                        TrainingBaseStatus::TrainingTierMissing
                    };
                }
            }
            if models::huggingface_cache_health(&cache_path, &[]).installed {
                return TrainingBaseStatus::Ready;
            }
        }
        let managed = data_dir.join("models").join(safe_download_dir(repo));
        if model_is_installed(&managed) {
            return TrainingBaseStatus::Ready;
        }
    }
    let managed = data_dir
        .join("models")
        .join(safe_download_dir(&target.base_model));
    if model_is_installed(&managed) {
        return TrainingBaseStatus::Ready;
    }
    // Split-repo bases (Qwen Image 2.1): the dense training base and the quantized generation tiers
    // live in DIFFERENT repos, so "the training repo is absent" is not the same as "nothing is
    // installed". A host that installed only the q8/q4 re-host for generation gets the actionable
    // "install the bf16 tier" answer (QLoRA is a non-goal), not a bare "not installed".
    if quantized_generation_repos(&target.base_model)
        .iter()
        .filter_map(|repo| huggingface_repo_cache_path(data_dir, repo))
        .any(|cache_path| !huggingface_snapshot_dirs(&cache_path).is_empty())
    {
        return TrainingBaseStatus::TrainingTierMissing;
    }
    TrainingBaseStatus::Missing
}

/// The quantized-tier generation repos of a base whose dense training tier is a SEPARATE repo (the
/// target's `base_model_repo`). Qwen Image 2.1 ships bf16 as the upstream `Qwen/Qwen-Image-2.1`
/// snapshot and q8/q4 as the `SceneWorks/qwen-image-2-1-mlx` re-host (epic 24107 S5), and its
/// trainer runs only on the dense base (sc-24159; QLoRA is an epic non-goal). Pinned to the
/// manifest by `quantized_generation_repos_match_the_manifest_tiers`. SW-7285: off-Mac those tiers
/// install from the Candle-native GGML twin `SceneWorks/qwen-image-2-1-candle`, so an install of
/// either re-host is a generation-tier install the "training tier missing" message must recognise.
pub(crate) fn quantized_generation_repos(base_model: &str) -> &'static [&'static str] {
    match base_model {
        "qwen_image_2_1" => &[
            "SceneWorks/qwen-image-2-1-candle",
            "SceneWorks/qwen-image-2-1-mlx",
        ],
        _ => &[],
    }
}

/// Resolve an installed packed `q8`/`q4` base tier and directory for an explicitly opted-in QLoRA
/// DiT training run (`SW-7436` / `OPT-9`).
///
/// Only called when the user explicitly set `qloraQuantizedBase = true` on a supported large DiT
/// trainer (`qwen_image_2_1`, `wan`, `ltx`, `sd3_5`, `krea`, `z_image`, `flux3`). Never called
/// when `qloraQuantizedBase = false` (the default), preserving exact dense `bf16` resolution and
/// `TrainingTierMissing` behavior.
pub(crate) fn resolve_qlora_packed_base_dir(
    data_dir: &FsPath,
    target: &TrainingTarget,
    preferred_tier: Option<&str>,
) -> Option<(&'static str, PathBuf)> {
    resolve_qlora_packed_base_dir_for_os(data_dir, target, preferred_tier, std::env::consts::OS)
}

/// Platform-strict implementation of [`resolve_qlora_packed_base_dir`], parameterized by `os`
/// (`"macos"`, `"windows"`, `"linux"`) so unit tests can prove both MLX and Candle GGML twin
/// lookup on any host.
///
/// Resolves each candidate tier (`q8`/`q4`) strictly through the catalog's OS-visible source
/// (`builtin_platform_tier_source` / `tier_download_for_os`) so Candle/CUDA on Windows/Linux
/// matches `-candle` / `-candle-ggml` twin repos and macOS MLX matches `-mlx` repos only — never
/// crossing `-mlx` <-> `-candle` — and verifies full family tier completeness before admitting.
pub(crate) fn resolve_qlora_packed_base_dir_for_os(
    data_dir: &FsPath,
    target: &TrainingTarget,
    preferred_tier: Option<&str>,
    os: &str,
) -> Option<(&'static str, PathBuf)> {
    use sceneworks_core::model_artifacts::platform_tiers::{
        builtin_platform_tier_source, tier_download_for_os,
    };

    if !sceneworks_core::training::supports_qlora_quantized_base(&target.kernel, &target.base_model)
    {
        return None;
    }
    if preferred_tier.is_some_and(|tier| tier.eq_ignore_ascii_case("bf16")) {
        return None;
    }
    let candidates: &[&'static str] = match preferred_tier {
        Some(tier) if tier.eq_ignore_ascii_case("q8") => &["q8"],
        Some(tier) if tier.eq_ignore_ascii_case("q4") => &["q4"],
        None => &["q8", "q4"],
        Some(_) => return None,
    };

    // FLUX.3 (`flux3_klein_base`): packed `q8`/`q4` tiers are catalog-pinned local derivations
    // paired with the verified pinned publisher snapshot's text encoder and autoencoder.
    if target.base_model == sceneworks_core::training::flux3::BASE_ID {
        for &tier in candidates {
            if let Some(dir) = sceneworks_core::produced_artifacts::flux3_training_derived_tier_dir(
                data_dir, tier, os,
            ) {
                return Some((tier, dir));
            }
        }
        return None;
    }

    let base_repo = target
        .base_model_repo
        .as_deref()
        .map(str::trim)
        .unwrap_or_default();

    for &tier in candidates {
        // Resolve the single platform-strict repo (plus optional pinned revision/files) for
        // `(target.base_model, tier, os)`. Never cross `-mlx` <-> `-candle` repos.
        let (repo, pinned): (String, Option<(String, Vec<String>)>) = if let Some(source) =
            builtin_platform_tier_source(&target.base_model, tier, os, base_repo)
        {
            (source.repo, Some((source.revision, source.files)))
        } else if let Some(spec) = sceneworks_core::registry::builtin_model_spec(&target.base_model)
        {
            let Some(downloads) = spec.product.fields.get("downloads") else {
                continue;
            };
            let entry = serde_json::json!({ "downloads": downloads });
            let Some(row) = tier_download_for_os(&entry, tier, os) else {
                continue;
            };
            let Some(repo) = row
                .get("repo")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|repo| !repo.is_empty())
            else {
                continue;
            };
            let revision = row
                .get("revision")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|rev| !rev.is_empty())
                .map(str::to_owned);
            let files = row
                .get("files")
                .and_then(Value::as_array)
                .map(|files| {
                    files
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            (repo.to_owned(), revision.map(|rev| (rev, files)))
        } else if !base_repo.is_empty() {
            (base_repo.to_owned(), None)
        } else {
            continue;
        };

        let mut snapshots = Vec::new();
        if let Some((ref revision, ref files)) = pinned {
            if let Some(pinned_snapshot) =
                sceneworks_core::hf_snapshot::huggingface_pinned_tier_snapshot_dir(
                    data_dir, &repo, revision, files,
                )
            {
                snapshots.push(pinned_snapshot);
            }
        }
        if let Some(cache_path) = huggingface_repo_cache_path(data_dir, &repo) {
            for snapshot in huggingface_snapshot_dirs(&cache_path) {
                if !snapshots.contains(&snapshot) {
                    snapshots.push(snapshot);
                }
            }
        }

        for snapshot in &snapshots {
            if target.base_model == "ltx_2_5" {
                if let Some(subdirectory) =
                    sceneworks_core::training_paths::ltx25_training_tier_subdirectory_for(tier)
                {
                    if ltx25_packed_tier_files_present(snapshot, tier) {
                        return Some((tier, snapshot.join(subdirectory)));
                    }
                }
            } else if target.kernel == "ltx_mlx_lora" {
                let gemma_ready = ltx_gemma_co_requisite_present(&snapshots, snapshot)
                    || sceneworks_core::text_encoder_selection::ltx_catalog_gemma_dir(data_dir)
                        .is_some();
                if ltx_packed_tier_files_present(snapshot, tier) && gemma_ready {
                    return Some((tier, snapshot.join(tier)));
                }
            } else if matches!(
                target.base_model.as_str(),
                "wan_2_2" | "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b"
            ) {
                let dir = snapshot.join(tier);
                let complete = if os == "macos" {
                    sceneworks_core::mlx_tier_completeness::wan_tier_complete(&dir)
                } else {
                    let is_a14b = matches!(
                        target.base_model.as_str(),
                        "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b"
                    );
                    bf16_component_tree_present(&dir)
                        && dir.join("tokenizer").is_dir()
                        && (!is_a14b || dir.join("transformer_2").is_dir())
                };
                if complete {
                    return Some((tier, dir));
                }
            } else if snapshot_is_tiered_turnkey(snapshot) {
                let dir = snapshot.join(tier);
                if bf16_component_tree_present(&dir) {
                    return Some((tier, dir));
                }
            }
        }
    }

    None
}

/// Thin boolean wrapper over [`training_base_model_status`]: `true` only when the dense training
/// weights are ready. Test-only — production wants the richer status for its actionable messages
/// (sc-13860); the readiness tests only care ready-or-not.
#[cfg(test)]
pub(crate) fn training_base_model_installed(data_dir: &FsPath, target: &TrainingTarget) -> bool {
    matches!(
        training_base_model_status(data_dir, target),
        TrainingBaseStatus::Ready
    )
}

/// sc-25907: the typed route's refusal for a registry target whose base is deliberately not
/// trainable — the distilled Qwen-Image 2.1 Turbo — by name, with what to do instead; `None` for
/// every trainable base. No built-in target names such a base and there is no user-target registry
/// today, so this guards a mis-edited built-in or a future registry from queuing a Turbo run (the
/// raw `/jobs` route has its own check, `jobs::raw_training_payload_base_error`).
pub(crate) fn untrainable_target_base_error(target: &TrainingTarget) -> Option<ApiError> {
    sceneworks_core::training::untrainable_base_model_reason(&target.base_model)
        .map(ApiError::bad_request)
}

/// The refusal for a real run against a target whose base licence requires acceptance
/// (`ui.requiresLicenseAcknowledgment`) when the request does not assert `licenseAcknowledged:
/// true`, or `None` when the run may proceed. Same status + machine code as the pre-download gate
/// (`models::LICENSE_ACKNOWLEDGMENT_REQUIRED_CODE`), so a client handles both refusals one way.
pub(crate) fn training_license_acknowledgment_error(
    target: &TrainingTarget,
    request_extra: &sceneworks_core::contracts::ExtraFields,
) -> Option<ApiError> {
    if !sceneworks_core::training::training_target_requires_license_acknowledgment(target) {
        return None;
    }
    let acknowledged = request_extra
        .get(crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY)
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if acknowledged {
        return None;
    }
    let license = target
        .ui
        .get("license")
        .and_then(Value::as_str)
        .unwrap_or("its base model's licence");
    Some(ApiError {
        status: StatusCode::FORBIDDEN,
        detail: format!(
            "Training '{}' requires accepting {license} first: adapters trained from '{}' are \
             derivatives that inherit its restrictions. Accept the licence notice in the Training \
             Studio, or send `licenseAcknowledged: true` to assert that the user has accepted it.",
            target.name, target.base_model
        ),
        code: Some(crate::models::LICENSE_ACKNOWLEDGMENT_REQUIRED_CODE),
        context: None,
    })
}

/// The raw-job twin of the typed route's licence gate (`POST /api/v1/jobs`, retry, duplicate): a
/// `lora_train` / `control_training` payload whose plan names a licence-bound target — by target id
/// OR by kernel, so a hand-built plan cannot dodge it with a made-up id — and is not an explicit dry
/// run must carry `licenseAcknowledged: true`. The typed route stamps it on the jobs it accepted.
pub(crate) fn raw_training_payload_license_error(payload: &JsonObject) -> Option<ApiError> {
    if payload.get("dryRun").and_then(Value::as_bool) == Some(true) {
        return None;
    }
    let plan_target = payload.get("plan").and_then(|plan| plan.get("target"));
    let field = |key: &str| {
        plan_target
            .and_then(|target| target.get(key))
            .and_then(Value::as_str)
            .map(str::trim)
    };
    let (target_id, kernel) = (field("targetId"), field("kernel"));
    builtin_training_targets()
        .targets
        .iter()
        .filter(|target| {
            target_id == Some(target.id.as_str()) || kernel == Some(target.kernel.as_str())
        })
        .find_map(|target| {
            let extra = payload
                .get(crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY)
                .map(|value| {
                    sceneworks_core::contracts::ExtraFields::from([(
                        crate::models::LICENSE_ACKNOWLEDGED_PAYLOAD_KEY.to_owned(),
                        value.clone(),
                    )])
                })
                .unwrap_or_default();
            training_license_acknowledgment_error(target, &extra)
        })
}

/// The refusal for a hand-built `lora_train` / `control_training` plan on the raw
/// `POST /api/v1/jobs` route whose target names a catalog model that is deliberately not a training
/// base (`sceneworks_core::training::untrainable_base_model_reason` — Qwen-Image 2.1 Turbo, epic
/// 25899). The typed route cannot name one (no registered target has it as a base); this closes
/// the raw route with a 400 that says what to do instead, rather than a job the worker would fail.
pub(crate) fn raw_training_payload_base_error(payload: &JsonObject) -> Option<ApiError> {
    let base_model = payload
        .get("plan")
        .and_then(|plan| plan.get("target"))
        .and_then(|target| target.get("baseModel"))
        .and_then(Value::as_str)?;
    let kernel = payload
        .get("plan")
        .and_then(|plan| plan.pointer("/target/kernel"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default();
    use sceneworks_core::training::ideogram;
    if ideogram::KERNELS.contains(&kernel) != (base_model == ideogram::BASE_ID) {
        return Some(ApiError::bad_request(
            "Ideogram 4.6 LoRA training requires its matching Dev base and training target.",
        ));
    }
    sceneworks_core::training::untrainable_base_model_reason(base_model).map(ApiError::bad_request)
}

/// The refusal for a hand-built `lora_train` plan on the raw `POST /api/v1/jobs` route whose
/// instruction-edit shape contradicts its kernel (sc-24161): references under a captioned-only kernel
/// or a reference-less item under an edit kernel. The typed route's target-level check never sees
/// these plans, and both Qwen Image 2.1 kernels share one engine trainer, so this is the submit-time
/// twin of the worker's own floor (`sceneworks_core::training::edit_pair_kernel_shape_error`).
pub(crate) fn raw_training_payload_edit_shape_error(payload: &JsonObject) -> Option<ApiError> {
    let plan = payload.get("plan")?;
    let kernel = plan
        .get("target")
        .and_then(|target| target.get("kernel"))
        .and_then(Value::as_str)?
        .trim();
    let items = plan
        .get("dataset")
        .and_then(|dataset| dataset.get("items"))
        .and_then(Value::as_array)?;
    let count_error = sceneworks_core::training::edit_pair_kernel_shape_error(
        kernel,
        items.iter().map(|item| {
            item.get("referenceImagePaths")
                .and_then(Value::as_array)
                .map_or(0, Vec::len)
        }),
    );
    let item_error = || {
        items.iter().enumerate().find_map(|(index, item)| {
            sceneworks_core::training::ideogram::item_caption_or_control_error(
                kernel,
                item.get("caption")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                item.get("controlImagePath")
                    .is_some_and(|value| !value.is_null()),
            )
            .map(|reason| format!("Training plan item {index}: {reason}"))
        })
    };
    count_error.or_else(item_error).map(ApiError::bad_request)
}

/// The refusal for a real run that no worker on this host can ever claim, or `None`. Off-Mac only
/// candle workers run training, so a kernel outside `CANDLE_ROUTED_TRAINING_KERNELS` (none of the
/// shipped targets since sc-24160 gave Qwen Image 2.1 its candle lane) would queue forever.
/// `macos_host` is a parameter so both sides are testable.
pub(crate) fn training_host_unavailable_message(
    target: &TrainingTarget,
    macos_host: bool,
) -> Option<String> {
    if macos_host || sceneworks_core::jobs_store::training_kernel_is_candle_routed(&target.kernel) {
        return None;
    }
    Some(format!(
        "Training '{}' runs on Apple Silicon (native MLX) only; this host has no trainer for it \
         (kernel '{}'), so the run would never start. Train it on a Mac.",
        target.name, target.kernel
    ))
}

/// The licence fields a trained adapter's library entry inherits from its target (`ui.license` /
/// `ui.licenseUrl`). Empty for a target that declares no licence, so existing entries are unchanged.
pub(crate) fn trained_adapter_license_fields(target: &TrainingTarget) -> JsonObject {
    ["license", "licenseUrl"]
        .into_iter()
        .filter_map(|key| {
            target
                .ui
                .get(key)
                .filter(|value| value.as_str().is_some_and(|text| !text.trim().is_empty()))
                .map(|value| (key.to_owned(), value.clone()))
        })
        .collect()
}

/// The 400 detail to reject a real run whose base model isn't training-ready, or `None` when it is.
/// Every blocking state gets a DISTINCT message, because each has its own remedy: `Missing` keeps the
/// historical "not installed … install it from the model catalog" wording; `TrainingTierMissing` says
/// the model IS installed (for generation) but training needs its family-specific tier — dense bf16
/// generally, packed q4 for LTX QLoRA; and `TrainingCoRequisiteMissing` says the tier is there and
/// names the co-requisite that isn't, so the reader is not sent to re-install weights they already
/// hold (#2953). Split out as a pure fn so the wording is unit-testable without the API.
#[cfg(test)]
pub(crate) fn training_base_unavailable_message(
    status: TrainingBaseStatus,
    base_model: &str,
) -> Option<String> {
    training_base_unavailable_message_with_qlora(status, base_model, false, None)
}

/// QLoRA-aware sibling of [`training_base_unavailable_message`] (`SW-7436` / `OPT-9`):
/// when `qlora_quantized_base = true` and `qlora_base_tier` explicitly names `"q4"` or `"q8"`
/// (and that packed tier was not resolved on disk), refuse explicitly naming the missing packed
/// tier — never silently falling back to dense `bf16` even if `bf16` is installed (`Ready`).
pub(crate) fn training_base_unavailable_message_with_qlora(
    status: TrainingBaseStatus,
    base_model: &str,
    qlora_quantized_base: bool,
    qlora_base_tier: Option<&str>,
) -> Option<String> {
    if qlora_quantized_base {
        if let Some(tier @ ("q4" | "q8")) = qlora_base_tier {
            return Some(format!(
                "The requested packed '{tier}' QLoRA tier for base model '{base_model}' is not \
                 installed or is incomplete. Install the {tier} tier from the model catalog \
                 before starting a real QLoRA training run (dry runs work without it)."
            ));
        }
    }
    match status {
        TrainingBaseStatus::Ready => None,
        TrainingBaseStatus::TrainingTierMissing => {
            let tier = if matches!(base_model, "ltx_2_3" | "ltx_2_5") {
                if qlora_quantized_base {
                    "packed q8 or q4"
                } else {
                    "packed q4"
                }
            } else if qlora_quantized_base {
                "packed (q8/q4) or full-precision (bf16)"
            } else {
                "full-precision (bf16)"
            };
            Some(format!(
                "The training tier for base model '{base_model}' is not installed. It's installed \
                 for generation, but training needs the {tier} tier — install that tier from the \
                 model catalog before starting a real training run (dry runs work without it)."
            ))
        }
        TrainingBaseStatus::TrainingCoRequisiteMissing(co_requisite) => Some(format!(
            "The training tier for base model '{base_model}' is installed, but the {co_requisite} \
             that training loads alongside it is missing or incomplete. Re-install '{base_model}' \
             from the model catalog to fetch it, then start the real training run again (dry runs \
             work without it)."
        )),
        TrainingBaseStatus::Missing => Some(format!(
            "Base model '{base_model}' is not installed. Install it from the model catalog before \
             starting a real training run (dry runs work without it)."
        )),
    }
}

/// Minimum free space we require at the output location before queuing a real
/// training run: enough headroom for periodic checkpoints plus the final
/// adapter. Conservative so it only trips when a disk is genuinely low.
const MIN_FREE_TRAINING_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Returns an actionable error message when the output volume is too low on
/// space for a real run, or `None` when there is room (or free space cannot be
/// determined — we do not block on an unknowable answer).
pub(crate) fn training_disk_space_error(output_dir: &FsPath) -> Option<String> {
    // `output_dir` itself rarely exists yet; probe the nearest existing parent.
    let probe = nearest_existing_ancestor(output_dir)?;
    let available = sceneworks_core::disk::disk_free_bytes(&probe).ok()?;
    insufficient_disk_space(available, MIN_FREE_TRAINING_BYTES).then(|| {
        format!(
            "Not enough free disk space to train: {} available on the volume holding {}, but at least {} is recommended. Free up space and try again.",
            human_gib(available),
            probe.display(),
            human_gib(MIN_FREE_TRAINING_BYTES)
        )
    })
}

/// Pure decision split out so the threshold logic is unit-testable without
/// touching a real filesystem.
pub(crate) fn insufficient_disk_space(available: u64, required: u64) -> bool {
    available < required
}

/// Nearest ancestor of `path` (including itself) that exists on disk.
pub(crate) fn nearest_existing_ancestor(path: &FsPath) -> Option<PathBuf> {
    let mut current = Some(path);
    while let Some(candidate) = current {
        if candidate.exists() {
            return Some(candidate.to_path_buf());
        }
        current = candidate.parent();
    }
    None
}

pub(crate) fn human_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// The trusted `files` list for a trained LoRA: the adapter file names the plan
/// declared (staged into `manifestEntry.files` at submit), each validated as a
/// plain in-tree file and confirmed to exist under the recomputed output dir.
/// Returns `None` unless every declared file qualifies. This is apply-or-reject for multi-file
/// adapters: a Wan A14B run must never register only one noise expert because its sibling is absent.
///
/// Trusting the declared name rather than the first `.safetensors` on disk
/// matters: the trainer leaves step checkpoints (`<stem>-stepNNN.safetensors`)
/// in the same directory as the final `<stem>.safetensors`, and an arbitrary
/// pick could register an under-trained checkpoint. Requiring plain components
/// also keeps a crafted `..`-traversing `files` value from pointing generation
/// at a safetensors outside `installedPath`.
pub(crate) fn trusted_adapter_files(
    declared: Option<&Value>,
    output_dir: &FsPath,
) -> Option<Vec<String>> {
    let declared = declared?.as_array()?;
    if declared.is_empty() {
        None
    } else {
        declared
            .iter()
            .map(|value| {
                let name = value.as_str()?;
                (is_plain_relative_file(name) && output_dir.join(name).is_file())
                    .then(|| name.to_owned())
            })
            .collect()
    }
}

/// Whether `name` is a single relative file path made only of normal components
/// (no `..`, root, drive prefix, or `.`), so joining it to an output dir cannot
/// escape that dir.
pub(crate) fn is_plain_relative_file(name: &str) -> bool {
    // Export filenames originate on the native trainer, so keep Windows native separators.
    sceneworks_core::safe_path::path_normal_components(FsPath::new(name)).is_ok()
}

#[cfg(test)]
mod readiness_pass_tests {
    use super::*;

    #[test]
    fn dropping_a_check_stops_it_without_hiding_the_one_that_replaced_it() {
        let passes = ReadinessPasses::default();
        let key = ("project".to_owned(), "dataset".to_owned());
        let first = ReadinessPass::begin(&passes, &key.0, &key.1);
        let first_progress = first.progress.clone();
        let second = ReadinessPass::begin(&passes, &key.0, &key.1);

        drop(first);
        assert!(first_progress.is_cancelled());
        assert!(!second.progress.is_cancelled());
        assert!(Arc::ptr_eq(
            passes.lock().get(&key).expect("the newer check is listed"),
            &second.progress
        ));

        drop(second);
        assert!(passes.lock().is_empty());
    }
}
