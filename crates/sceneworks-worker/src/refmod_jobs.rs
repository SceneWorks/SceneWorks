//! `ref_mod_create` (SW-F281 / SW-6056, SW-6057): build a MiniMax-H3 RefMod from an ordered mix of
//! project stills, videos, GIFs, training datasets and project folders, with optional subject masks.
//!
//! The handler repeats the API's preview steps before it decodes anything — resolve and confine
//! every input, probe each source's geometry, plan the extraction with the engine — so the decode
//! and the memory admission are bounded by the plan the engine checked. It then fingerprints the
//! readable sources and masks, decodes them to the planned frames and sizes
//! ([`crate::refmod_media`]), hands the decoded media to the worker's [`RefModEngine`]
//! (`crate::refmod_engine`: the inference VAE-only extractor) and publishes the returned artifact
//! through the shared atomic protocol ([`sceneworks_core::refmod::publish_refmod_artifact`]:
//! temp → fsync → validate → rename). A cancel or failure before the rename publishes nothing; the
//! API registrar catalogs the artifact only after this handler reports `completed`. The RefMod id
//! is minted by the API and carried in the payload, so a retried job re-creates the same RefMod: over
//! an already-published one its bytes are staged beside the artifact, and the registrar swaps them in.

use crate::{
    heartbeat, heartbeat_while_blocking, mark_job_canceled, progress_payload,
    run_blocking_with_heartbeat_keeping_ok, update_job, ApiClient, Settings, WorkerError,
    WorkerResult,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JsonObject, ProgressStage, WorkerStatus};
use sceneworks_core::project_store::ProjectStore;
use sceneworks_core::refmod::{
    discard_refmod_artifact, discard_staged_refmod_artifact, normalize_recipe, plan_refmod,
    plan_refmod_inputs, probe_refmod_entries, publish_refmod_artifact_staged, recipe_from_value,
    refmod_encoder_from_payload, refmod_masks_for_plan, resolve_refmod_inputs,
    resolve_refmod_masks, validate_refmod_id, PublishedRefModArtifact, RefModDecodedMedia,
    RefModEncoder, RefModEngine, RefModEngineError, RefModEntryProbe, RefModExtractHooks,
    RefModExtractMask, RefModExtractMaskImage, RefModExtractRequest, RefModExtractSource,
    RefModProbeAbort, RefModProbeOptions, RefModPublishError, RefModRecipe, RefModResolution,
    RefModResolvedEntry, RefModResolvedMask, RefModSourcesSpec, RefModVaeIdentity,
};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

const CANCEL_MESSAGE: &str = "RefMod creation canceled.";

/// The validated `ref_mod_create` payload.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RefModCreateJob {
    pub project_id: String,
    pub ref_mod_id: String,
    pub spec: RefModSourcesSpec,
    pub recipe: RefModRecipe,
    /// The VAE the RefMod records: always the H3 video VAE.
    pub vae: RefModVaeIdentity,
    /// The installed encoder the job loads: the H3 video VAE's, or MiniMax-H3-Image's byte-identical
    /// one (SW-7370).
    pub encoder: RefModEncoder,
    /// Whether the source guard froze and verified the job's model sources through its portable
    /// binding. Only the guard's own record says so; the payload never does.
    pub frozen_sources: bool,
}

pub(crate) fn parse_ref_mod_create_job(
    job: &JobSnapshot,
    frozen_sources: bool,
) -> WorkerResult<RefModCreateJob> {
    let payload = &job.payload;
    let invalid = |detail: String| WorkerError::InvalidPayload(detail);
    let project_id = crate::payload::trimmed_string(payload.get("projectId"))
        .or(job.project_id.as_deref())
        .ok_or_else(|| invalid("RefMod creation needs a projectId".to_owned()))?
        .to_owned();
    let ref_mod_id = crate::payload::required_trimmed_str(
        payload,
        "refModId",
        "RefMod creation needs a refModId",
    )?
    .to_owned();
    validate_refmod_id(&ref_mod_id).map_err(|error| invalid(error.message))?;
    let mut sources = serde_json::Map::new();
    for key in ["inputs", "mask", "load"] {
        if let Some(value) = payload.get(key).filter(|value| !value.is_null()) {
            sources.insert(key.to_owned(), value.clone());
        }
    }
    let spec: RefModSourcesSpec =
        serde_json::from_value(Value::Object(sources)).map_err(|error| {
            invalid(format!(
                "RefMod creation needs inputs: an ordered list of assets, datasets or folders \
             ({error})"
            ))
        })?;
    spec.validate().map_err(|error| invalid(error.message))?;
    let recipe = recipe_from_value(payload.get("recipe"))
        .and_then(|recipe| normalize_recipe(&recipe))
        .map_err(|error| invalid(error.message))?;
    let vae: RefModVaeIdentity = serde_json::from_value(
        payload.get("vae").cloned().unwrap_or(Value::Null),
    )
    .map_err(|_| invalid("RefMod creation needs the H3 video VAE identity (vae)".to_owned()))?;
    let encoder =
        refmod_encoder_from_payload(payload, &vae).map_err(|error| invalid(error.message))?;
    Ok(RefModCreateJob {
        project_id,
        ref_mod_id,
        spec,
        recipe,
        vae,
        encoder,
        frozen_sources,
    })
}

/// Resolve and confine every input and asset mask against the project (filesystem only).
pub(crate) fn resolve_ref_mod_job(
    data_dir: &Path,
    job: &RefModCreateJob,
) -> WorkerResult<(RefModResolution, Vec<RefModResolvedMask>)> {
    let store = ProjectStore::new(data_dir.to_path_buf(), "worker");
    let resolution = resolve_refmod_inputs(&store, &job.project_id, &job.spec)
        .map_err(|error| WorkerError::InvalidPayload(error.message))?;
    let masks = match &job.spec.mask {
        Some(mask) => resolve_refmod_masks(&store, &job.project_id, mask)
            .map_err(|error| WorkerError::InvalidPayload(error.message))?,
        None => Vec::new(),
    };
    Ok((resolution, masks))
}

/// Fingerprint every readable, probed source and every mask file, in order.
pub(crate) fn fingerprint_ref_mod_sources(
    resolution: &RefModResolution,
    probes: &[RefModEntryProbe],
    masks: &[RefModResolvedMask],
) -> WorkerResult<(Vec<RefModExtractSource>, Vec<RefModExtractMaskImage>)> {
    let mut sources = Vec::new();
    for (entry, probe) in resolution.entries.iter().zip(probes) {
        let (RefModResolvedEntry::Source(source), RefModEntryProbe::Probed(probe)) = (entry, probe)
        else {
            continue;
        };
        sources.push(RefModExtractSource {
            label: source.label.clone(),
            origin: source.origin.clone(),
            path: source.path.clone(),
            sha256: sceneworks_core::hashing::sha256_file(&source.path)?,
            format: source.format,
            probe: probe.clone(),
        });
    }
    let masks = masks
        .iter()
        .map(|mask| {
            Ok(RefModExtractMaskImage {
                origin: mask.origin.clone(),
                path: mask.path.clone(),
                sha256: mask
                    .path
                    .as_deref()
                    .map(sceneworks_core::hashing::sha256_file)
                    .transpose()?,
                width: mask.width,
                height: mask.height,
            })
        })
        .collect::<WorkerResult<Vec<_>>>()?;
    Ok((sources, masks))
}

/// Watches the job for a cancel request (and keeps it heart-beating) while the worker probes its
/// sources, tripping the flag every probe polls. Stops when dropped.
pub(crate) struct CancelWatch {
    pub flag: gen_core::CancelFlag,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for CancelWatch {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(crate) fn watch_job_cancel(api: &ApiClient, settings: &Settings, job_id: &str) -> CancelWatch {
    let flag = gen_core::CancelFlag::new();
    let task = crate::load_progress::spawn({
        let (api, settings, job_id, flag) = (
            api.clone(),
            settings.clone(),
            job_id.to_owned(),
            flag.clone(),
        );
        async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(1));
            loop {
                interval.tick().await;
                let _ = heartbeat(&api, &settings, WorkerStatus::Busy, Some(&job_id)).await;
                // Cancellation can arrive inside a codec call that must finish before the
                // worker settles the job. Keep heartbeating until its owner drops the watch.
                if !flag.is_cancelled() && crate::cancel_requested_peek(&api, &job_id).await {
                    flag.cancel();
                }
            }
        }
    });
    CancelWatch { flag, task }
}

/// A fully resolved extraction request plus the folder entries upstream would skip.
pub(crate) struct PreparedRefMod {
    pub request: RefModExtractRequest,
    pub skipped: Vec<sceneworks_core::refmod::RefModSkippedEntry>,
}

/// The snapshot root holding the job's H3 VAE encoder. A bound job opens exactly the encoder its
/// source guard verified, and is refused when the guard verified none for this identity — whether
/// the payload names another one or the binding froze it in a form that hands off no verified
/// revision path. Only a job dispatched without a binding reads the pinned library snapshot.
fn refmod_vae_snapshot_dir(
    settings: &Settings,
    request_job: &RefModCreateJob,
) -> WorkerResult<Option<std::path::PathBuf>> {
    let encoder = &request_job.encoder;
    if let Some(path) =
        settings.verified_revision_source(&encoder.model, &encoder.repo, &encoder.revision)
    {
        return Ok(Some(path.to_path_buf()));
    }
    if request_job.frozen_sources {
        return Err(WorkerError::InvalidPayload(format!(
            "The RefMod's H3 VAE encoder ({}@{}) is not a source this job's model binding verified.",
            encoder.repo, encoder.revision
        )));
    }
    Ok(crate::model_jobs::huggingface_pinned_snapshot_dir(
        &settings.data_dir,
        &encoder.repo,
        &encoder.revision,
    ))
}

/// The H3 VAE encoder root a claimed RefMod creation (single or batch) opens: this worker's route of
/// the job's portable `binding`, judged by the pre-loader source guard `run_utility_job` runs before
/// dispatch, then resolved exactly as [`prepare_ref_mod_request`] resolves it. No model is loaded.
#[cfg(all(feature = "test-support", native_lane))]
pub(crate) fn guarded_ref_mod_vae_root(
    settings: &Settings,
    job: &JobSnapshot,
    binding: &sceneworks_core::model_artifacts::portable_binding::PortableJobBinding,
) -> WorkerResult<std::path::PathBuf> {
    let invalid = |detail: String| WorkerError::InvalidPayload(detail);
    let key = format!(
        "{}:{}",
        crate::portable_runtime_backend(settings),
        std::env::consts::OS
    );
    let route = binding
        .routes
        .get(&key)
        .ok_or_else(|| invalid(format!("the job's binding has no {key} route")))?;
    let guard = match crate::utility_dispatch::begin_source_guard_before_fetch_cancelable(
        &job.job_type,
        &job.payload,
        settings,
        Some(route),
        None,
    )? {
        crate::utility_dispatch::SourceGuardBeforeFetch::Ready(guard) => guard,
        crate::utility_dispatch::SourceGuardBeforeFetch::Missing(missing) => {
            return Err(invalid(format!(
                "the guard found frozen sources missing: {:?}",
                missing.keys().collect::<Vec<_>>()
            )));
        }
    };
    let (dispatch_job, dispatch_settings) =
        crate::utility_dispatch::guarded_dispatch(job, settings, &guard);
    let frozen_sources = guard.portable_aux().frozen_sources();
    let request_job = match dispatch_job.job_type {
        sceneworks_core::contracts::JobType::RefModBatchCreate => {
            let batch =
                crate::refmod_batch_jobs::parse_ref_mod_batch_job(&dispatch_job, frozen_sources)?;
            let item = batch
                .items
                .first()
                .ok_or_else(|| invalid("the RefMod batch has no item".to_owned()))?;
            batch.item_job(item)
        }
        _ => parse_ref_mod_create_job(&dispatch_job, frozen_sources)?,
    };
    let snapshot = refmod_vae_snapshot_dir(&dispatch_settings, &request_job)?;
    crate::refmod_engine::refmod_vae_root_for(&request_job.encoder, snapshot.as_deref())
        .map_err(|error| invalid(error.to_string()))
}

/// The fully resolved extraction request: the API's resolve → probe → plan, with every video's
/// frame count counted exactly (so the planned frame indices are the frames that are decoded), then
/// fingerprints. The plan refuses an out-of-bound source before anything is decoded; a cancel
/// request stops a running probe and returns [`WorkerError::Canceled`] without ending the job.
pub(crate) async fn prepare_ref_mod_request(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    request_job: &RefModCreateJob,
    backend: &str,
) -> WorkerResult<PreparedRefMod> {
    let (resolution, asset_masks) = {
        let data_dir = settings.data_dir.clone();
        let request_job = request_job.clone();
        crate::load_progress::spawn_blocking(move || resolve_ref_mod_job(&data_dir, &request_job))
            .await
            .map_err(|error| crate::task_join_error("refmod source resolve", error))??
    };
    let watch = watch_job_cancel(api, settings, job_id);
    let options = RefModProbeOptions {
        ffmpeg: sceneworks_core::media_process::ffmpeg_program("ffmpeg"),
        exact_video_frames: true,
        cancel: watch.flag.clone(),
    };
    let probes = probe_refmod_entries(&resolution, &request_job.spec.load, &options).await;
    drop(watch);
    let probes = match probes {
        Ok(probes) => probes,
        Err(RefModProbeAbort::Refused(error)) => {
            return Err(WorkerError::InvalidPayload(error.message))
        }
        // The caller settles a cancel (a single creation ends canceled at once; a batch first
        // records its unfinished items).
        Err(RefModProbeAbort::Canceled) => {
            return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()))
        }
    };
    let (masks, mask_layout) = refmod_masks_for_plan(
        request_job.spec.mask.as_ref(),
        asset_masks,
        &resolution,
        &probes,
    )
    .map_err(|error| WorkerError::InvalidPayload(error.message))?;
    let inputs = plan_refmod_inputs(&resolution, &probes);
    let plan = plan_refmod(&inputs, mask_layout, &request_job.recipe)
        .map_err(|error| WorkerError::InvalidPayload(error.message))?;
    let (sources, mask_images) =
        heartbeat_while_blocking(api, settings, job_id, "refmod source fingerprint", {
            let resolution = resolution.clone();
            let probes = probes.clone();
            crate::load_progress::spawn_blocking(move || {
                fingerprint_ref_mod_sources(&resolution, &probes, &masks)
            })
        })
        .await?;
    let mask = request_job.spec.mask.clone().map(|spec| RefModExtractMask {
        spec,
        images: mask_images,
    });
    Ok(PreparedRefMod {
        request: RefModExtractRequest {
            sources,
            mask,
            recipe: request_job.recipe.clone(),
            plan,
            vae: request_job.vae.clone(),
            encoder: request_job.encoder.clone(),
            vae_snapshot_dir: refmod_vae_snapshot_dir(settings, request_job)?,
            backend: backend.to_owned(),
            // Stamped once the media is decoded (`ref_mod_provenance`).
            provenance: Value::Null,
        },
        skipped: resolution.skipped,
    })
}

/// The engine plan over the decoded media itself: the frame/crop/size decisions the extractor
/// executes.
pub(crate) fn decoded_plan(
    request: &RefModExtractRequest,
    media: &RefModDecodedMedia,
) -> WorkerResult<gen_core::refmod::RefModPlan> {
    let inputs: Vec<gen_core::refmod::RefModPlanInput> = media
        .sources
        .iter()
        .map(|source| gen_core::refmod::RefModPlanInput::Media(source.info()))
        .collect();
    let layout = media
        .mask
        .as_ref()
        .map(gen_core::refmod::RefModMaskInput::layout)
        .unwrap_or_default();
    plan_refmod(&inputs, layout, &request.recipe)
        .map_err(|error| WorkerError::InvalidPayload(error.message))
}

/// An engine failure as the worker's error class. A fatal process fault stays
/// [`WorkerError::ProcessPoisoned`] (classified, and so latched, on the calling thread), so the
/// job's failure path quarantines and recycles the worker instead of failing one RefMod and
/// claiming the next GPU job on a poisoned device.
pub(crate) fn engine_error(error: RefModEngineError) -> WorkerError {
    match error {
        RefModEngineError::Canceled => WorkerError::Canceled(CANCEL_MESSAGE.to_owned()),
        RefModEngineError::ProcessPoisoned(detail) => crate::classify_engine_error(
            "RefMod extraction",
            gen_core::Error::ProcessPoisoned(detail),
        ),
        other => WorkerError::Engine(other.to_string()),
    }
}

/// The blocking body: run the extraction, then publish its artifact atomically. Nothing reaches
/// `<data>/refmods/<id>/` unless the engine validated it and the cancel flag stayed clear.
pub(crate) fn extract_and_publish(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    ref_mod_id: &str,
    request: &RefModExtractRequest,
    media: RefModDecodedMedia,
    cancel: &gen_core::CancelFlag,
    progress: &(dyn Fn(f32, &str) + Send + Sync),
) -> WorkerResult<PublishedRefModArtifact> {
    let extraction = engine.extract(request, media, &RefModExtractHooks { cancel, progress });
    publish_extraction(engine, data_dir, ref_mod_id, extraction, cancel, progress)
}

/// Publish a finished extraction atomically, unless it failed or the cancel flag tripped. A retry
/// whose RefMod is already published stages its bytes beside that artifact until the registrar
/// accepts them (SW-6062; [`publish_refmod_artifact_staged`]).
pub(crate) fn publish_extraction(
    engine: &dyn RefModEngine,
    data_dir: &Path,
    ref_mod_id: &str,
    extraction: Result<sceneworks_core::refmod::RefModExtraction, RefModEngineError>,
    cancel: &gen_core::CancelFlag,
    progress: &(dyn Fn(f32, &str) + Send + Sync),
) -> WorkerResult<PublishedRefModArtifact> {
    let extraction = extraction.map_err(engine_error)?;
    if cancel.is_cancelled() {
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    progress(1.0, "Saving RefMod");
    publish_refmod_artifact_staged(engine, data_dir, ref_mod_id, &extraction.artifact, &|| {
        cancel.is_cancelled()
    })
    .map_err(|error| match error {
        RefModPublishError::Canceled => WorkerError::Canceled(CANCEL_MESSAGE.to_owned()),
        RefModPublishError::Io(error) => WorkerError::Io(error),
        other => WorkerError::Engine(other.to_string()),
    })
}

/// The SceneWorks provenance stamped into the artifact (namespaced metadata) and the job result:
/// every source's origin, fingerprint, the source frames decoded at load (`loadFrameIndices`) and
/// the plan's per-source decisions over the decoded media (frame positions, crop, fit, encoded
/// size, masked); the exclusions and folder skips with their reasons, the masks (origin and
/// fingerprint), the load caps, the VAE, the engine revision and the backend. The effective recipe
/// and the source fingerprints ride the engine provenance fields.
pub(crate) fn ref_mod_provenance(
    job: &RefModCreateJob,
    request: &RefModExtractRequest,
    decoded: &gen_core::refmod::RefModPlan,
    skipped: &[sceneworks_core::refmod::RefModSkippedEntry],
    backend: &str,
) -> Value {
    json!({
        "sourceProjectId": job.project_id,
        "sources": request
            .sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                let planned = decoded.sources.get(index);
                json!({
                    "label": source.label,
                    "origin": source.origin,
                    "format": source.format,
                    "sha256": source.sha256,
                    "original": source.probe.original,
                    "framesEstimated": source.probe.frames_estimated,
                    "loadFrameIndices": source.probe.frame_indices,
                    "decoded": {
                        "width": source.probe.decode_width,
                        "height": source.probe.decode_height,
                        "frames": source.probe.frame_indices.len(),
                    },
                    "plan": planned.map(|planned| json!({
                        "kind": planned.kind,
                        "frameIndices": planned.frame_indices,
                        "crop": planned.crop,
                        "fit": planned.fit,
                        "resizeWidth": planned.resize_width,
                        "resizeHeight": planned.resize_height,
                        "minSizeUpscaled": planned.min_size_upscaled,
                        "pixelWidth": planned.pixel_width,
                        "pixelHeight": planned.pixel_height,
                        "storedLatent": planned.stored_latent,
                        "masked": planned.masked,
                    })),
                })
            })
            .collect::<Vec<_>>(),
        "excluded": request.plan.excluded,
        "skipped": skipped,
        "mask": request.mask,
        "load": job.spec.load,
        "vae": job.vae,
        "engineRevision": sceneworks_core::inference_provenance::INFERENCE_REVISION,
        "backend": backend,
    })
}

/// The completed job's result: what the registrar verifies and catalogs, with the extractor's
/// record of the actual geometry and tokens.
pub(crate) fn ref_mod_completion_result(
    job: &RefModCreateJob,
    provenance: Value,
    published: &PublishedRefModArtifact,
) -> JsonObject {
    let facts = &published.facts;
    let mut provenance = provenance;
    if let Some(object) = provenance.as_object_mut() {
        object.insert("artifactSha256".to_owned(), json!(published.sha256));
    }
    let extraction = facts.extraction.as_ref().map(|record| {
        json!({
            "latentShape": record.latent_shape,
            "tokens": record.tokens,
            "sources": record.sources,
            "stackedFrames": record.stacked_frames,
            "keptFrames": record.kept_frames,
        })
    });
    let mut result = json!({
        "refModId": job.ref_mod_id,
        "artifactSha256": published.sha256,
        "artifactBytes": published.bytes,
        "kind": facts.kind.as_str(),
        "latentT": facts.latent_t,
        "latentH": facts.latent_h,
        "latentW": facts.latent_w,
        "tokenCount": facts.token_count,
        "extraction": extraction,
        "recipe": job.recipe,
        "provenance": provenance,
    });
    if published.staged {
        // The registrar verifies the staged bytes and commits them (SW-6062).
        result["staged"] = json!(true);
    }
    result.as_object().cloned().unwrap_or_default()
}

pub(crate) fn worker_backend(settings: &Settings) -> &'static str {
    if settings.backend_mlx_enabled {
        "mlx"
    } else if settings.backend_candle_enabled {
        "candle"
    } else {
        "none"
    }
}

/// Run a `ref_mod_create` job end to end through the linked engine.
pub(crate) async fn run_ref_mod_create_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<()> {
    run_ref_mod_create_job_with(
        api,
        settings,
        job,
        portable_aux.frozen_sources(),
        crate::refmod_engine::worker_refmod_engine(),
        true,
    )
    .await
}

/// The production body. `admit` runs the extraction's memory admission (the production engine);
/// tests pass a fake engine that loads nothing and skip it.
async fn run_ref_mod_create_job_with(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    frozen_sources: bool,
    engine: Arc<dyn RefModEngine>,
    admit: bool,
) -> WorkerResult<()> {
    // SW-6058: the library the RefMod is saved to (global `<data>`, or the job's project).
    let base_dir = refmod_job_base_dir(settings, &job.payload)?;
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.05,
            "Reading RefMod sources.",
            None,
            None,
            None,
        ),
    )
    .await?;
    let request_job = parse_ref_mod_create_job(job, frozen_sources)?;
    let backend = worker_backend(settings);
    let PreparedRefMod {
        request: mut extract_request,
        skipped,
    } = match prepare_ref_mod_request(api, settings, &job.id, &request_job, backend).await {
        Err(WorkerError::Canceled(message)) => {
            mark_job_canceled(api, &job.id, &message).await?;
            return Err(WorkerError::Canceled(message));
        }
        prepared => prepared?,
    };
    // Memory admission for this VAE-only job, before anything is decoded or loaded: the H3 video
    // VAE encoder, the planned encode working set (one clip per video) and the decoded sources
    // against this lane's budget. Only the production engine is admitted; a test engine loads
    // nothing.
    #[cfg(native_lane)]
    if admit {
        crate::refmod_engine::admit_extraction(settings, &extract_request).await?;
    }
    #[cfg(not(native_lane))]
    let _ = admit;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.08,
            &format!(
                "Decoding {} source(s) to their planned frames.",
                extract_request.sources.len()
            ),
            None,
            None,
            None,
        ),
    )
    .await?;
    let media = crate::refmod_media::decode_refmod_media(
        api,
        settings,
        &job.id,
        CANCEL_MESSAGE,
        true,
        &extract_request,
    )
    .await?;
    // Provenance records what is actually encoded: the decoded source frames and the plan over the
    // decoded media (the extractor plans the same media).
    let actual_plan = decoded_plan(&extract_request, &media)?;
    let provenance = ref_mod_provenance(
        &request_job,
        &extract_request,
        &actual_plan,
        &skipped,
        backend,
    );
    extract_request.provenance = provenance.clone();
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.1,
            &format!(
                "Encoding {} source(s) into a RefMod.",
                extract_request.sources.len()
            ),
            None,
            None,
            None,
        ),
    )
    .await?;

    // Engine progress is forwarded from the blocking task through a channel so a slow encode keeps
    // the job's progress current without blocking the extractor on an HTTP post. Bursts coalesce to
    // the latest report; the channel closes when the task drops its sender.
    let (progress_tx, mut progress_rx) = tokio::sync::mpsc::unbounded_channel::<(f32, String)>();
    let forwarder = crate::load_progress::spawn({
        let api = api.clone();
        let job_id = job.id.clone();
        async move {
            while let Some(mut latest) = progress_rx.recv().await {
                while let Ok(newer) = progress_rx.try_recv() {
                    latest = newer;
                }
                let (fraction, message) = latest;
                let _ = update_job(
                    &api,
                    &job_id,
                    progress_payload(
                        JobStatus::Running,
                        ProgressStage::Running,
                        0.1 + 0.85 * f64::from(fraction.clamp(0.0, 1.0)),
                        &message,
                        None,
                        None,
                        None,
                    ),
                )
                .await;
            }
        }
    });

    let cancel = gen_core::CancelFlag::new();
    let task = {
        let cancel = cancel.clone();
        let engine = engine.clone();
        let data_dir = base_dir.clone();
        let ref_mod_id = request_job.ref_mod_id.clone();
        crate::load_progress::spawn_blocking(move || {
            let report = move |fraction: f32, message: &str| {
                let _ = progress_tx.send((fraction, message.to_owned()));
            };
            extract_and_publish(
                engine.as_ref(),
                &data_dir,
                &ref_mod_id,
                &extract_request,
                media,
                &cancel,
                &report,
            )
        })
    };
    // `keeping_ok` hands back a task that passed its last cancel checkpoint and published, so the
    // published artifact is never left behind unowned: a cancel that raced the rename is honored
    // below by removing that artifact before the job ends canceled.
    let cancel_requested = cancel.clone();
    let published = run_blocking_with_heartbeat_keeping_ok(
        api,
        settings,
        &job.id,
        Some(cancel),
        CANCEL_MESSAGE,
        "refmod create task",
        crate::no_cancel_ack(),
        task,
    )
    .await;
    // A finished task has dropped its sender, so the forwarder drains and ends: its last report
    // lands before `completed`. A failed or canceled run stops forwarding at once.
    let published = match published {
        Ok(published) => {
            let _ = forwarder.await;
            published
        }
        Err(error) => {
            forwarder.abort();
            return Err(error);
        }
    };

    report_published(
        api,
        &job.id,
        &request_job,
        provenance,
        &published,
        cancel_requested.is_cancelled(),
    )
    .await
}

/// Settle a published artifact: a cancel that raced the rename removes what this attempt published
/// and ends the job canceled; otherwise the job completes with the registrar's result, and a
/// completion the API refuses removes the bytes nothing will ever register. An artifact an earlier
/// attempt published stays: a retry over it only staged its own bytes.
pub(crate) async fn report_published(
    api: &ApiClient,
    job_id: &str,
    request_job: &RefModCreateJob,
    provenance: Value,
    published: &PublishedRefModArtifact,
    canceled: bool,
) -> WorkerResult<()> {
    let discard = || {
        discard_attempt(
            &published_base_dir(published),
            &request_job.ref_mod_id,
            published.staged,
        )
    };
    if canceled {
        discard();
        mark_job_canceled(api, job_id, CANCEL_MESSAGE).await?;
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    let result = ref_mod_completion_result(request_job, provenance, published);
    let completed = update_job(
        api,
        job_id,
        progress_payload(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            "RefMod saved.",
            None,
            Some(result),
            None,
        ),
    )
    .await;
    if let Err(error) = completed {
        // The API refused the completion (the job was canceled or reclaimed meanwhile), so nothing
        // will ever register this artifact: remove it rather than orphan it. A transport failure
        // may still have been accepted, so its artifact stays for the registrar or the sweep.
        if completion_was_refused(&error) {
            discard();
        }
        return Err(error);
    }
    Ok(())
}

/// The library base of a published artifact (`<base>/refmods/<id>/<id>.safetensors`).
pub(crate) fn published_base_dir(published: &PublishedRefModArtifact) -> std::path::PathBuf {
    published
        .path
        .ancestors()
        .nth(3)
        .map(Path::to_path_buf)
        .unwrap_or_default()
}

/// The library a RefMod job publishes to (SW-6058): `<data>` for the global library (no `scope`, or
/// `scope: "global"`), the job's project root for `scope: "project"` — resolved from the trusted
/// project store, never from a payload path.
pub(crate) fn refmod_job_base_dir(
    settings: &Settings,
    payload: &JsonObject,
) -> WorkerResult<std::path::PathBuf> {
    let scope =
        sceneworks_core::refmod::RefModScope::parse(payload.get("scope").and_then(Value::as_str))
            .map_err(|error| WorkerError::InvalidPayload(error.message))?;
    match scope {
        sceneworks_core::refmod::RefModScope::Global => Ok(settings.data_dir.clone()),
        sceneworks_core::refmod::RefModScope::Project => {
            crate::paths::project_path_for_payload(settings, payload)?.ok_or_else(|| {
                WorkerError::InvalidPayload("a project RefMod job requires projectId".to_owned())
            })
        }
    }
}

/// Whether the API answered and refused a progress post (as opposed to an unknown outcome).
pub(crate) fn completion_was_refused(error: &WorkerError) -> bool {
    matches!(error, WorkerError::Api { status, .. } if status.is_client_error())
}

pub(crate) fn discard_published(base_dir: &Path, ref_mod_id: &str) {
    discard_attempt(base_dir, ref_mod_id, false);
}

/// Remove what one attempt published: only its staged bytes when it staged them beside an artifact
/// an earlier attempt published, else the artifact itself.
pub(crate) fn discard_attempt(base_dir: &Path, ref_mod_id: &str, staged: bool) {
    let discarded = if staged {
        discard_staged_refmod_artifact(base_dir, ref_mod_id)
    } else {
        discard_refmod_artifact(base_dir, ref_mod_id)
    };
    if let Err(error) = discarded {
        tracing::warn!(
            event = "refmod_discard_failed",
            ref_mod_id,
            detail = %error,
            "could not remove an unowned RefMod artifact; the startup sweep reclaims it"
        );
    }
}

#[cfg(test)]
#[path = "refmod_jobs_tests.rs"]
mod tests;
