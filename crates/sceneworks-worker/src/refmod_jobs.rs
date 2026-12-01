//! `ref_mod_create` (SW-F281 / SW-6056): build a MiniMax-H3 RefMod from ordered project images.
//!
//! The handler resolves and fingerprints the source images, hands a fully resolved
//! [`RefModExtractRequest`] to the worker's [`RefModEngine`] (`crate::refmod_engine`: the inference
//! VAE-only extractor, after a memory admission), and publishes the returned artifact through the
//! shared atomic protocol
//! ([`sceneworks_core::refmod::publish_refmod_artifact`]: temp → fsync → validate → rename). A
//! cancel or failure before the rename publishes nothing; the API registrar catalogs the artifact
//! only after this handler reports `completed`. The RefMod id is minted by the API and carried in
//! the payload, so a retried job re-publishes the same RefMod in place.

use crate::{
    heartbeat, heartbeat_while_blocking, mark_job_canceled, progress_payload,
    run_blocking_with_heartbeat_keeping_ok, update_job, ApiClient, Settings, WorkerError,
    WorkerResult,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JsonObject, ProgressStage, WorkerStatus};
use sceneworks_core::project_store::ProjectStore;
use sceneworks_core::refmod::{
    asset_is_refmod_image, discard_refmod_artifact, publish_refmod_artifact, source_image_geometry,
    validate_refmod_id, PublishedRefModArtifact, RefModEngine, RefModEngineError,
    RefModExtractHooks, RefModExtractRequest, RefModExtractSource, RefModPublishError,
    RefModRecipe, RefModVaeIdentity,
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
    pub source_asset_ids: Vec<String>,
    pub recipe: RefModRecipe,
    pub vae: RefModVaeIdentity,
}

pub(crate) fn parse_ref_mod_create_job(job: &JobSnapshot) -> WorkerResult<RefModCreateJob> {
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
    let source_asset_ids = payload
        .get("sourceAssetIds")
        .and_then(Value::as_array)
        .map(|ids| {
            ids.iter()
                .map(|id| {
                    id.as_str()
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                })
                .collect::<Option<Vec<_>>>()
        })
        .unwrap_or(None)
        .filter(|ids| !ids.is_empty())
        .ok_or_else(|| {
            invalid("RefMod creation needs sourceAssetIds: a list of image asset ids".to_owned())
        })?;
    let recipe: RefModRecipe =
        serde_json::from_value(payload.get("recipe").cloned().unwrap_or_else(|| json!({})))
            .map_err(|error| invalid(format!("RefMod recipe: {error}")))?;
    let recipe = recipe
        .normalized()
        .map_err(|error| invalid(error.message))?;
    let vae: RefModVaeIdentity = serde_json::from_value(
        payload.get("vae").cloned().unwrap_or(Value::Null),
    )
    .map_err(|_| invalid("RefMod creation needs the H3 video VAE identity (vae)".to_owned()))?;
    Ok(RefModCreateJob {
        project_id,
        ref_mod_id,
        source_asset_ids,
        recipe,
        vae,
    })
}

/// Resolve every source asset to its confined path, fingerprint it and read its geometry, in the
/// payload's order. A non-image or missing asset is a clean `InvalidPayload`.
pub(crate) fn resolve_ref_mod_sources(
    data_dir: &Path,
    request: &RefModCreateJob,
) -> WorkerResult<Vec<RefModExtractSource>> {
    let store = ProjectStore::new(data_dir.to_path_buf(), "worker");
    let mut sources = Vec::with_capacity(request.source_asset_ids.len());
    for asset_id in &request.source_asset_ids {
        let asset = store.get_asset(&request.project_id, asset_id)?;
        if !asset_is_refmod_image(&asset) {
            return Err(WorkerError::InvalidPayload(format!(
                "Asset {asset_id} is not a still image; a RefMod is built from project images"
            )));
        }
        let relative = asset
            .get("file")
            .and_then(|file| file.get("path"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(format!("Asset {asset_id} has no file path"))
            })?;
        let path = store.project_file(&request.project_id, relative)?.path;
        let geometry = source_image_geometry(&path)
            .map_err(|error| WorkerError::InvalidPayload(error.message))?;
        let sha256 = sceneworks_core::hashing::sha256_file(&path)?;
        sources.push(RefModExtractSource {
            asset_id: asset_id.clone(),
            path,
            sha256,
            width: geometry.width,
            height: geometry.height,
        });
    }
    Ok(sources)
}

fn engine_error(error: RefModEngineError) -> WorkerError {
    match error {
        RefModEngineError::Canceled => WorkerError::Canceled(CANCEL_MESSAGE.to_owned()),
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
    cancel: &gen_core::CancelFlag,
    progress: &(dyn Fn(f32, &str) + Send + Sync),
) -> WorkerResult<PublishedRefModArtifact> {
    let extraction = engine
        .extract(request, &RefModExtractHooks { cancel, progress })
        .map_err(engine_error)?;
    if cancel.is_cancelled() {
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    progress(1.0, "Saving RefMod");
    publish_refmod_artifact(engine, data_dir, ref_mod_id, &extraction.artifact, &|| {
        cancel.is_cancelled()
    })
    .map_err(|error| match error {
        RefModPublishError::Canceled => WorkerError::Canceled(CANCEL_MESSAGE.to_owned()),
        RefModPublishError::Io(error) => WorkerError::Io(error),
        other => WorkerError::Engine(other.to_string()),
    })
}

/// The SceneWorks provenance stamped into the artifact (namespaced metadata) and the job result.
pub(crate) fn ref_mod_provenance(
    job: &RefModCreateJob,
    sources: &[RefModExtractSource],
    backend: &str,
) -> Value {
    json!({
        "sourceProjectId": job.project_id,
        "sourceAssets": sources
            .iter()
            .map(|source| json!({
                "assetId": source.asset_id,
                "sha256": source.sha256,
                "width": source.width,
                "height": source.height,
            }))
            .collect::<Vec<_>>(),
        "recipe": job.recipe,
        "vae": job.vae,
        "engineRevision": sceneworks_core::inference_provenance::INFERENCE_REVISION,
        "backend": backend,
    })
}

/// The completed job's result: what the registrar verifies and catalogs.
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
    let result = json!({
        "refModId": job.ref_mod_id,
        "artifactSha256": published.sha256,
        "artifactBytes": published.bytes,
        "kind": facts.kind.as_str(),
        "latentT": facts.latent_t,
        "latentH": facts.latent_h,
        "latentW": facts.latent_w,
        "tokenCount": facts.token_count,
        "provenance": provenance,
    });
    result.as_object().cloned().unwrap_or_default()
}

fn worker_backend(settings: &Settings) -> &'static str {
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
) -> WorkerResult<()> {
    run_ref_mod_create_job_with(
        api,
        settings,
        job,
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
    engine: Arc<dyn RefModEngine>,
    admit: bool,
) -> WorkerResult<()> {
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.05,
            "Reading RefMod source images.",
            None,
            None,
            None,
        ),
    )
    .await?;
    let request_job = parse_ref_mod_create_job(job)?;
    let sources = heartbeat_while_blocking(api, settings, &job.id, "refmod source fingerprint", {
        let data_dir = settings.data_dir.clone();
        let request_job = request_job.clone();
        crate::load_progress::spawn_blocking(move || {
            resolve_ref_mod_sources(&data_dir, &request_job)
        })
    })
    .await?;
    let backend = worker_backend(settings);
    let provenance = ref_mod_provenance(&request_job, &sources, backend);
    let extract_request = RefModExtractRequest {
        sources,
        recipe: request_job.recipe.clone(),
        vae: request_job.vae.clone(),
        vae_snapshot_dir: crate::model_jobs::huggingface_pinned_snapshot_dir(
            &settings.data_dir,
            &request_job.vae.repo,
            &request_job.vae.revision,
        ),
        backend: backend.to_owned(),
        provenance: provenance.clone(),
    };
    // Memory admission for this VAE-only job, before anything loads: the H3 video VAE encoder and
    // the planned encode working set against this lane's budget. Only the production engine is
    // admitted; a test engine loads nothing.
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
            JobStatus::Running,
            ProgressStage::Running,
            0.1,
            &format!(
                "Encoding {} image(s) into a RefMod.",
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
        let data_dir = settings.data_dir.clone();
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
        settings,
        &job.id,
        &request_job,
        provenance,
        &published,
        cancel_requested.is_cancelled(),
    )
    .await
}

/// Settle a published artifact: a cancel that raced the rename removes it and ends the job
/// canceled; otherwise the job completes with the registrar's result, and a completion the API
/// refuses removes the artifact nothing will ever register.
pub(crate) async fn report_published(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    request_job: &RefModCreateJob,
    provenance: Value,
    published: &PublishedRefModArtifact,
    canceled: bool,
) -> WorkerResult<()> {
    if canceled {
        discard_published(settings, &request_job.ref_mod_id);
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
            discard_published(settings, &request_job.ref_mod_id);
        }
        return Err(error);
    }
    Ok(())
}

/// Whether the API answered and refused a progress post (as opposed to an unknown outcome).
fn completion_was_refused(error: &WorkerError) -> bool {
    matches!(error, WorkerError::Api { status, .. } if status.is_client_error())
}

fn discard_published(settings: &Settings, ref_mod_id: &str) {
    if let Err(error) = discard_refmod_artifact(&settings.data_dir, ref_mod_id) {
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
