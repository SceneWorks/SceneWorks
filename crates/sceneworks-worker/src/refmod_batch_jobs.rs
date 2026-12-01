//! `ref_mod_batch_create` (SW-6061): one RefMod per selected training dataset, in one job.
//!
//! Each item runs the single-creation path (`crate::refmod_jobs`): resolve, probe, plan and
//! fingerprint its dataset, decode the planned frames, extract and publish atomically under the
//! API-minted RefMod id. What the batch adds:
//!
//! * **Per-item outcomes.** Every item's state (pending → running → succeeded / failed / canceled)
//!   is recorded in the job's per-item results, keyed by its RefMod id. A failed item does not
//!   stop the others. A succeeded item carries the same completion result a single creation
//!   reports, and the API registers it in the catalog as that record arrives — so a cancel, a lost
//!   worker or a failed batch keeps every RefMod that already finished.
//! * **Recovery.** A retry replays the payload (same ids). For each item the worker reads the most
//!   recent record any earlier attempt of the chain left (`sourceJobId`); a `succeeded` record whose
//!   fingerprint ([`refmod_extract_fingerprint`]) matches the item as prepared now, and whose
//!   artifact still has the recorded digest, is kept without extracting again (the API re-registers
//!   it idempotently). Anything else — never finished, published but never recorded, or prepared
//!   from changed sources or another recipe — is extracted from scratch and republished in place.
//! * **One extractor for compatible items.** Extraction runs on one blocking thread that keeps the
//!   engine's extractor session open across items with the same VAE snapshot and backend
//!   ([`ExtractionSessions`]); it reopens for an incompatible item, releases after a failed item,
//!   and releases on completion, cancel or failure when the batch drops it.
//! * **Bounded admission.** Every prepared item is priced up front and admitted against one budget
//!   read before anything loads, at the resident VAE plus its own working set (the items share the
//!   VAE and run one at a time). An item that cannot fit fails with a capacity error; the others
//!   still run.

use crate::refmod_jobs::{
    decoded_plan, discard_published, engine_error, prepare_ref_mod_request, publish_extraction,
    ref_mod_completion_result, ref_mod_provenance, refmod_job_base_dir, worker_backend,
    PreparedRefMod, RefModCreateJob,
};
use crate::{
    heartbeat, mark_job_canceled, progress_payload, run_blocking_with_heartbeat_keeping_ok,
    update_job, ApiClient, Settings, WorkerError, WorkerResult,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JsonObject, ProgressStage, WorkerStatus};
use sceneworks_core::refmod::inference::RefModFolderOptions;
use sceneworks_core::refmod::{
    parse_refmod_batch_items, refmod_artifact_path, refmod_extract_fingerprint,
    PublishedRefModArtifact, RefModBatchItem, RefModBatchItemStatus, RefModDecodedMedia,
    RefModEngine, RefModExtractHooks, RefModExtractRequest, RefModExtractSession, RefModMaskSpec,
    RefModSessionKey, RefModSourcesSpec, RefModVaeIdentity,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const CANCEL_MESSAGE: &str = "RefMod batch canceled.";

/// Most per-item records one append carries (the store's per-append bound).
const RECORDS_PER_APPEND: usize = sceneworks_core::jobs_store::MAX_JOB_RESULT_ITEMS_PER_APPEND;

/// How many earlier attempts a retry reads back for kept items (the retry limit bounds the chain).
const MAX_PREVIOUS_ATTEMPTS: usize = 16;

/// The longest error text stored on an item.
const MAX_ITEM_ERROR_CHARS: usize = 2000;

/// The validated `ref_mod_batch_create` payload.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RefModBatchJob {
    pub project_id: String,
    pub items: Vec<RefModBatchItem>,
    pub mask: Option<RefModMaskSpec>,
    pub load: RefModFolderOptions,
    pub vae: RefModVaeIdentity,
}

impl RefModBatchJob {
    /// The single-creation request one item runs.
    fn item_job(&self, item: &RefModBatchItem) -> RefModCreateJob {
        RefModCreateJob {
            project_id: self.project_id.clone(),
            ref_mod_id: item.ref_mod_id.clone(),
            spec: RefModSourcesSpec {
                inputs: vec![sceneworks_core::refmod::RefModInput::Dataset {
                    dataset_id: item.dataset_id.clone(),
                }],
                mask: self.mask.clone(),
                load: self.load,
            },
            recipe: item.recipe.clone(),
            vae: self.vae.clone(),
        }
    }
}

pub(crate) fn parse_ref_mod_batch_job(job: &JobSnapshot) -> WorkerResult<RefModBatchJob> {
    let payload = &job.payload;
    let invalid = |detail: String| WorkerError::InvalidPayload(detail);
    let project_id = crate::payload::trimmed_string(payload.get("projectId"))
        .or(job.project_id.as_deref())
        .ok_or_else(|| invalid("A RefMod batch needs a projectId".to_owned()))?
        .to_owned();
    let mask: Option<RefModMaskSpec> = match payload.get("mask").filter(|mask| !mask.is_null()) {
        Some(mask) => Some(
            serde_json::from_value(mask.clone())
                .map_err(|error| invalid(format!("RefMod batch mask: {error}")))?,
        ),
        None => None,
    };
    let load: RefModFolderOptions = match payload.get("load").filter(|load| !load.is_null()) {
        Some(load) => serde_json::from_value(load.clone())
            .map_err(|error| invalid(format!("RefMod batch load: {error}")))?,
        None => RefModFolderOptions::default(),
    };
    let items = parse_refmod_batch_items(payload.get("items"), mask.as_ref())
        .map_err(|error| invalid(error.message))?;
    for item in &items {
        sceneworks_core::refmod::normalize_recipe(&item.recipe)
            .map_err(|error| invalid(format!("{}: {}", item.dataset_name, error.message)))?;
    }
    let vae: RefModVaeIdentity = serde_json::from_value(
        payload.get("vae").cloned().unwrap_or(Value::Null),
    )
    .map_err(|_| invalid("A RefMod batch needs the H3 video VAE identity (vae)".to_owned()))?;
    Ok(RefModBatchJob {
        project_id,
        items,
        mask,
        load,
        vae,
    })
}

// ---- per-item records ---------------------------------------------------------------------------

/// One item's record as the job stores it: identity, state and outcome.
#[derive(Debug, Clone)]
struct ItemRecord {
    position: usize,
    fields: JsonObject,
}

impl ItemRecord {
    fn pending(position: usize, item: &RefModBatchItem) -> Self {
        let mut fields = JsonObject::new();
        fields.insert("itemId".to_owned(), json!(item.ref_mod_id));
        fields.insert("refModId".to_owned(), json!(item.ref_mod_id));
        fields.insert("datasetId".to_owned(), json!(item.dataset_id));
        fields.insert("datasetName".to_owned(), json!(item.dataset_name));
        fields.insert("name".to_owned(), json!(item.recipe.name));
        fields.insert(
            "status".to_owned(),
            json!(RefModBatchItemStatus::Pending.as_str()),
        );
        fields.insert("progress".to_owned(), json!(0.0));
        Self { position, fields }
    }

    fn status(&self) -> RefModBatchItemStatus {
        self.fields
            .get("status")
            .and_then(Value::as_str)
            .and_then(RefModBatchItemStatus::parse)
            .unwrap_or(RefModBatchItemStatus::Pending)
    }

    fn set_status(&mut self, status: RefModBatchItemStatus, message: &str) {
        self.fields
            .insert("status".to_owned(), json!(status.as_str()));
        self.fields.insert("message".to_owned(), json!(message));
        if status.is_settled() {
            self.fields.insert("progress".to_owned(), json!(1.0));
        }
    }

    fn fail(&mut self, error: &str) {
        let error: String = error.chars().take(MAX_ITEM_ERROR_CHARS).collect();
        self.set_status(RefModBatchItemStatus::Failed, "RefMod not created.");
        self.fields.insert("error".to_owned(), json!(error));
    }

    fn name(&self) -> String {
        self.fields
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    }
}

/// Append records to the job's per-item results as the worker that owns the job. A refusal (the
/// job was canceled, swept or reclaimed) propagates like a refused progress post. The API
/// registers every `succeeded` record before it stores it, and answers with each record it stored.
async fn record_items(
    api: &ApiClient,
    job_id: &str,
    records: &[&ItemRecord],
) -> WorkerResult<Value> {
    let mut answer = Value::Null;
    for chunk in records.chunks(RECORDS_PER_APPEND) {
        let items: Vec<Value> = chunk
            .iter()
            .map(|record| json!({"position": record.position, "item": record.fields}))
            .collect();
        answer = api
            .post_json(
                &format!("/api/v1/jobs/{job_id}/result-items"),
                &json!({"workerId": api.worker_id, "items": items}),
            )
            .await?;
    }
    Ok(answer)
}

/// The registration outcome the API returned for `item_id`, when it refused to register it.
fn registration_error(answer: &Value, item_id: &str) -> Option<String> {
    answer
        .get("registrationErrors")
        .and_then(|errors| errors.get(item_id))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// The most recent record of every item that any earlier attempt of this batch left, newest
/// attempt first (`sourceJobId` chain). Unreadable history keeps nothing: every item then runs.
async fn previous_item_records(api: &ApiClient, job: &JobSnapshot) -> HashMap<String, Value> {
    let mut records = HashMap::new();
    let mut source = job.source_job_id.clone();
    for _ in 0..MAX_PREVIOUS_ATTEMPTS {
        let Some(source_id) = source.take() else {
            break;
        };
        match read_job_records(api, &source_id).await {
            Ok((items, next)) => {
                for item in items {
                    if let Some(id) = item.get("itemId").and_then(Value::as_str) {
                        records.entry(id.to_owned()).or_insert(item);
                    }
                }
                source = next;
            }
            Err(error) => {
                tracing::warn!(
                    event = "refmod_batch_history_unreadable",
                    jobId = %job.id,
                    sourceJobId = %source_id,
                    detail = %error,
                    "could not read an earlier attempt's items; they will be extracted again"
                );
                break;
            }
        }
    }
    records
}

/// One earlier attempt's records and the attempt before it.
async fn read_job_records(
    api: &ApiClient,
    job_id: &str,
) -> WorkerResult<(Vec<Value>, Option<String>)> {
    let job: JobSnapshot = api.get_json(&format!("/api/v1/jobs/{job_id}")).await?;
    if job.job_type != sceneworks_core::contracts::JobType::RefModBatchCreate {
        return Ok((Vec::new(), None));
    }
    let mut items = Vec::new();
    let mut offset = Some(0usize);
    while let Some(start) = offset {
        let page: Value = api
            .get_json(&format!(
                "/api/v1/jobs/{job_id}/result-items?offset={start}&limit=100"
            ))
            .await?;
        items.extend(
            page.get("items")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
        );
        offset = page
            .get("nextOffset")
            .and_then(Value::as_u64)
            .map(|next| next as usize)
            .filter(|next| *next > start);
    }
    Ok((items, job.source_job_id))
}

/// An earlier attempt's `succeeded` record this attempt may keep: same fingerprint, and the
/// artifact on disk still has the digest that attempt recorded.
async fn keepable_record(
    previous: Option<&Value>,
    fingerprint: &str,
    base_dir: &Path,
    ref_mod_id: &str,
) -> Option<JsonObject> {
    let record = previous?.as_object()?;
    let succeeded = record.get("status").and_then(Value::as_str)
        == Some(RefModBatchItemStatus::Succeeded.as_str());
    if !succeeded || record.get("fingerprint").and_then(Value::as_str) != Some(fingerprint) {
        return None;
    }
    let recorded = record.get("artifactSha256")?.as_str()?.to_owned();
    let path = refmod_artifact_path(base_dir, ref_mod_id).ok()?;
    let actual = crate::load_progress::spawn_blocking(move || {
        sceneworks_core::hashing::sha256_file(&path).ok()
    })
    .await
    .ok()??;
    (actual == recorded).then(|| record.clone())
}

/// Whether an item-level failure (the item fails, the batch goes on) rather than a job failure.
fn is_item_failure(error: &WorkerError) -> bool {
    matches!(
        error,
        WorkerError::InvalidPayload(_)
            | WorkerError::Engine(_)
            | WorkerError::Io(_)
            | WorkerError::ProjectStore(_)
            | WorkerError::Validation(_)
            | WorkerError::ExternalLibraryUnavailable(_)
    )
}

// ---- the extraction thread ----------------------------------------------------------------------

/// How many extractor sessions a batch opened and released (SW-6061 lifecycle counters).
#[derive(Debug, Default)]
pub(crate) struct SessionCounters {
    pub opened: AtomicUsize,
    pub released: AtomicUsize,
}

/// Where an extraction reports `(fraction, message)` progress.
type ProgressSink = Box<dyn Fn(f32, &str) + Send + Sync>;

/// One extraction handed to the extraction thread.
struct ExtractCall {
    key: RefModSessionKey,
    request: RefModExtractRequest,
    media: RefModDecodedMedia,
    base_dir: PathBuf,
    ref_mod_id: String,
    cancel: gen_core::CancelFlag,
    progress: ProgressSink,
    reply: tokio::sync::oneshot::Sender<WorkerResult<PublishedRefModArtifact>>,
}

/// The batch's extraction thread: it owns the open extractor session (an MLX extractor is bound to
/// the thread that loaded it) and serves one extraction at a time. Dropping this handle closes the
/// queue; the thread finishes the extraction in flight (whose cancel flag the batch trips first)
/// and releases its session, so completion, cancel, failure, an early return and a panic all
/// release the extractor.
pub(crate) struct ExtractionSessions {
    queue: Option<std::sync::mpsc::Sender<ExtractCall>>,
    thread: Option<tokio::task::JoinHandle<()>>,
    counters: Arc<SessionCounters>,
}

impl ExtractionSessions {
    pub(crate) fn start(engine: Arc<dyn RefModEngine>) -> Self {
        let (queue, calls) = std::sync::mpsc::channel::<ExtractCall>();
        let counters = Arc::new(SessionCounters::default());
        let thread = crate::load_progress::spawn_blocking({
            let counters = counters.clone();
            move || serve_extractions(engine.as_ref(), &calls, &counters)
        });
        Self {
            queue: Some(queue),
            thread: Some(thread),
            counters,
        }
    }

    /// Queue one extraction; the handle resolves with its published artifact.
    #[allow(clippy::too_many_arguments)]
    fn submit(
        &self,
        request: RefModExtractRequest,
        media: RefModDecodedMedia,
        base_dir: PathBuf,
        ref_mod_id: String,
        cancel: gen_core::CancelFlag,
        progress: ProgressSink,
    ) -> tokio::task::JoinHandle<WorkerResult<PublishedRefModArtifact>> {
        let (reply, answer) = tokio::sync::oneshot::channel();
        let call = ExtractCall {
            key: RefModSessionKey::for_request(&request),
            request,
            media,
            base_dir,
            ref_mod_id,
            cancel,
            progress,
            reply,
        };
        let queued = self
            .queue
            .as_ref()
            .is_some_and(|queue| queue.send(call).is_ok());
        crate::load_progress::spawn(async move {
            if !queued {
                return Err(WorkerError::Engine(
                    "the RefMod extraction thread is not running".to_owned(),
                ));
            }
            answer.await.unwrap_or_else(|_| {
                Err(WorkerError::Engine(
                    "the RefMod extraction thread stopped before it answered".to_owned(),
                ))
            })
        })
    }

    /// Close the queue and wait until the thread has released its session.
    pub(crate) async fn finish(mut self) -> (usize, usize) {
        self.queue.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.await;
        }
        (
            self.counters.opened.load(Ordering::SeqCst),
            self.counters.released.load(Ordering::SeqCst),
        )
    }
}

impl Drop for ExtractionSessions {
    fn drop(&mut self) {
        // Closing the queue ends the thread after the extraction in flight; it releases its
        // session on the way out.
        self.queue.take();
    }
}

/// The extraction thread's open session and the key it was opened for.
type OpenSession<'a> = Option<(RefModSessionKey, Box<dyn RefModExtractSession + 'a>)>;

fn release(open: &mut OpenSession<'_>, counters: &SessionCounters) {
    if let Some((_, session)) = open.take() {
        drop(session);
        counters.released.fetch_add(1, Ordering::SeqCst);
    }
}

fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_owned())
}

/// The extraction thread's loop: keep one session open while consecutive requests share its key,
/// reopen for an incompatible one, release after a failed or panicked extraction (its device state
/// is not trusted again), and release when the queue closes.
fn serve_extractions(
    engine: &dyn RefModEngine,
    calls: &std::sync::mpsc::Receiver<ExtractCall>,
    counters: &SessionCounters,
) {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let mut open: OpenSession<'_> = None;
    while let Ok(call) = calls.recv() {
        if open.as_ref().is_some_and(|(key, _)| *key != call.key) {
            release(&mut open, counters);
        }
        if open.is_none() {
            match catch_unwind(AssertUnwindSafe(|| engine.open_extract_session(&call.key))) {
                Ok(Ok(session)) => {
                    counters.opened.fetch_add(1, Ordering::SeqCst);
                    open = Some((call.key.clone(), session));
                }
                Ok(Err(error)) => {
                    let _ = call.reply.send(Err(engine_error(error)));
                    continue;
                }
                Err(panic) => {
                    let _ = call.reply.send(Err(WorkerError::Engine(format!(
                        "loading the RefMod extractor panicked: {}",
                        panic_text(panic.as_ref())
                    ))));
                    continue;
                }
            }
        }
        let Some((_, session)) = open.as_mut() else {
            continue;
        };
        let ExtractCall {
            request,
            media,
            base_dir,
            ref_mod_id,
            cancel,
            progress,
            reply,
            ..
        } = call;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let extraction = session.extract(
                &request,
                media,
                &RefModExtractHooks {
                    cancel: &cancel,
                    progress: progress.as_ref(),
                },
            );
            publish_extraction(
                engine,
                &base_dir,
                &ref_mod_id,
                extraction,
                &cancel,
                progress.as_ref(),
            )
        }));
        let result = outcome.unwrap_or_else(|panic| {
            Err(WorkerError::Engine(format!(
                "RefMod extraction panicked: {}",
                panic_text(panic.as_ref())
            )))
        });
        if result.is_err() {
            release(&mut open, counters);
        }
        let _ = reply.send(result);
    }
    release(&mut open, counters);
}

// ---- the job ------------------------------------------------------------------------------------

/// A prepared item waiting for admission and extraction.
struct PreparedItem {
    index: usize,
    prepared: PreparedRefMod,
    fingerprint: String,
}

fn batch_progress(done: usize, total: usize, within: f64) -> f64 {
    let total = total.max(1) as f64;
    0.1 + 0.85 * ((done as f64 + within.clamp(0.0, 1.0)) / total)
}

async fn post_progress(
    api: &ApiClient,
    job_id: &str,
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
) -> WorkerResult<()> {
    update_job(
        api,
        job_id,
        progress_payload(status, stage, progress, message, None, None, None),
    )
    .await
    .map(drop)
}

/// End the batch canceled: every item that has not settled is recorded `canceled`, then the job.
async fn cancel_batch(
    api: &ApiClient,
    job_id: &str,
    records: &mut [ItemRecord],
) -> WorkerResult<()> {
    let mut unsettled = Vec::new();
    for record in records.iter_mut() {
        if !record.status().is_settled() {
            record.set_status(RefModBatchItemStatus::Canceled, CANCEL_MESSAGE);
            unsettled.push(record.position);
        }
    }
    let canceled: Vec<&ItemRecord> = records
        .iter()
        .filter(|record| unsettled.contains(&record.position))
        .collect();
    // The job may already be over (a cancel the API settled first); the reader then shows these
    // items canceled anyway, so a refused record does not keep the job from ending canceled.
    if let Err(error) = record_items(api, job_id, &canceled).await {
        tracing::warn!(event = "refmod_batch_cancel_record_failed", jobId = %job_id, detail = %error);
    }
    mark_job_canceled(api, job_id, CANCEL_MESSAGE).await?;
    Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()))
}

/// Run a `ref_mod_batch_create` job through the linked engine.
pub(crate) async fn run_ref_mod_batch_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    run_ref_mod_batch_job_with(
        api,
        settings,
        job,
        crate::refmod_engine::worker_refmod_engine(),
        true,
    )
    .await
}

/// The production body. `admit` runs the memory admission (the production engine); tests pass a
/// fake engine that loads nothing and admit through [`crate::refmod_engine::admit_batch`]
/// directly.
pub(crate) async fn run_ref_mod_batch_job_with(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    engine: Arc<dyn RefModEngine>,
    admit: bool,
) -> WorkerResult<()> {
    let base_dir = refmod_job_base_dir(settings, &job.payload)?;
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    let batch = parse_ref_mod_batch_job(job)?;
    let total = batch.items.len();
    post_progress(
        api,
        &job.id,
        JobStatus::Preparing,
        ProgressStage::Preparing,
        0.02,
        &format!("Preparing {total} RefMod(s)."),
    )
    .await?;
    let backend = worker_backend(settings);
    let mut records: Vec<ItemRecord> = batch
        .items
        .iter()
        .enumerate()
        .map(|(position, item)| ItemRecord::pending(position, item))
        .collect();
    record_items(api, &job.id, &records.iter().collect::<Vec<_>>()).await?;
    let previous = previous_item_records(api, job).await;

    // Prepare every item (resolve, probe, plan, fingerprint): no decode, no load. An item an
    // earlier attempt finished with the same fingerprint is kept as it is.
    let mut prepared: Vec<PreparedItem> = Vec::new();
    for (index, item) in batch.items.iter().enumerate() {
        if crate::cancel_requested_peek(api, &job.id).await {
            return cancel_batch(api, &job.id, &mut records).await;
        }
        post_progress(
            api,
            &job.id,
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.02 + 0.08 * (index as f64 / total as f64),
            &format!("Reading {} ({} of {total}).", item.dataset_name, index + 1),
        )
        .await?;
        let request_job = batch.item_job(item);
        match prepare_ref_mod_request(api, settings, &job.id, &request_job, backend).await {
            Ok(ready) => {
                let fingerprint = refmod_extract_fingerprint(&ready.request, &batch.load);
                if let Some(kept) = keepable_record(
                    previous.get(&item.ref_mod_id),
                    &fingerprint,
                    &base_dir,
                    &item.ref_mod_id,
                )
                .await
                {
                    let record = &mut records[index];
                    record.fields = kept;
                    record.fields.insert("reused".to_owned(), json!(true));
                    record.set_status(
                        RefModBatchItemStatus::Succeeded,
                        "Kept from an earlier attempt: its sources and recipe are unchanged.",
                    );
                    let answer = record_items(api, &job.id, &[&records[index]]).await?;
                    if let Some(error) = registration_error(&answer, &item.ref_mod_id) {
                        records[index].fail(&error);
                        record_items(api, &job.id, &[&records[index]]).await?;
                    }
                    continue;
                }
                prepared.push(PreparedItem {
                    index,
                    prepared: ready,
                    fingerprint,
                });
            }
            Err(WorkerError::Canceled(_)) => {
                return cancel_batch(api, &job.id, &mut records).await;
            }
            Err(error) if is_item_failure(&error) => {
                records[index].fail(&error.to_string());
                record_items(api, &job.id, &[&records[index]]).await?;
            }
            Err(error) => return Err(error),
        }
    }

    // Admission: one budget read before anything loads; each item at the resident VAE plus its
    // own working set.
    #[cfg(native_lane)]
    if admit && !prepared.is_empty() {
        let mut prices = Vec::with_capacity(prepared.len());
        let mut priced = Vec::with_capacity(prepared.len());
        for item in prepared {
            match crate::refmod_engine::price_extraction(&item.prepared.request).await {
                Ok(price) => {
                    prices.push(price);
                    priced.push(item);
                }
                Err(error) => {
                    records[item.index].fail(&error.to_string());
                    record_items(api, &job.id, &[&records[item.index]]).await?;
                }
            }
        }
        let budget = crate::refmod_engine::read_extraction_budget(settings).await?;
        let decisions = crate::refmod_engine::admit_batch(&prices, &budget);
        prepared = Vec::with_capacity(priced.len());
        for (item, decision) in priced.into_iter().zip(decisions) {
            match decision {
                Ok(()) => prepared.push(item),
                Err(reason) => {
                    let name = records[item.index].name();
                    records[item.index].fail(&format!(
                        "{name} does not fit in memory and was skipped; the other RefMods \
                         continue. {reason}"
                    ));
                    record_items(api, &job.id, &[&records[item.index]]).await?;
                }
            }
        }
    }
    #[cfg(not(native_lane))]
    let _ = admit;

    // Extraction: one thread, one extractor session for compatible items.
    let sessions = ExtractionSessions::start(engine.clone());
    let queued = prepared.len();
    for (done, item) in prepared.into_iter().enumerate() {
        if crate::cancel_requested_peek(api, &job.id).await {
            drop(sessions);
            return cancel_batch(api, &job.id, &mut records).await;
        }
        let outcome = run_item(
            api,
            settings,
            job,
            &batch,
            &base_dir,
            backend,
            &sessions,
            &mut records,
            item,
            done,
            queued,
        )
        .await;
        match outcome {
            Ok(ItemEnd::Done) => {}
            Ok(ItemEnd::CancelAfter) => {
                drop(sessions);
                return cancel_batch(api, &job.id, &mut records).await;
            }
            // The shared helpers already ended the job canceled (a cancel seen mid-item); the
            // reader shows the items that never settled as canceled.
            Err(WorkerError::Canceled(message)) => return Err(WorkerError::Canceled(message)),
            Err(error) => return Err(error),
        }
    }
    let (opened, released) = sessions.finish().await;
    finish_batch(api, &job.id, &records, opened, released).await
}

enum ItemEnd {
    Done,
    /// The item settled, and a cancel was requested while it ran.
    CancelAfter,
}

/// Decode, extract, publish and record one prepared item.
#[allow(clippy::too_many_arguments)]
async fn run_item(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    batch: &RefModBatchJob,
    base_dir: &Path,
    backend: &str,
    sessions: &ExtractionSessions,
    records: &mut [ItemRecord],
    item: PreparedItem,
    done: usize,
    queued: usize,
) -> WorkerResult<ItemEnd> {
    let PreparedItem {
        index,
        prepared,
        fingerprint,
    } = item;
    let batch_item = &batch.items[index];
    let name = records[index].name();
    records[index].set_status(RefModBatchItemStatus::Running, "Decoding sources.");
    records[index]
        .fields
        .insert("fingerprint".to_owned(), json!(fingerprint));
    record_items(api, &job.id, &[&records[index]]).await?;
    post_progress(
        api,
        &job.id,
        JobStatus::Running,
        ProgressStage::Running,
        batch_progress(done, queued, 0.0),
        &format!("Decoding {name} ({} of {queued}).", done + 1),
    )
    .await?;
    let PreparedRefMod {
        request: mut extract_request,
        skipped,
    } = prepared;
    let media = match crate::refmod_media::decode_refmod_media(
        api,
        settings,
        &job.id,
        CANCEL_MESSAGE,
        &extract_request,
    )
    .await
    {
        Ok(media) => media,
        Err(error) if is_item_failure(&error) => {
            records[index].fail(&error.to_string());
            record_items(api, &job.id, &[&records[index]]).await?;
            return Ok(ItemEnd::Done);
        }
        Err(error) => return Err(error),
    };
    let request_job = batch.item_job(batch_item);
    let actual_plan = match decoded_plan(&extract_request, &media) {
        Ok(plan) => plan,
        Err(error) => {
            records[index].fail(&error.to_string());
            record_items(api, &job.id, &[&records[index]]).await?;
            return Ok(ItemEnd::Done);
        }
    };
    let mut provenance = ref_mod_provenance(
        &request_job,
        &extract_request,
        &actual_plan,
        &skipped,
        backend,
    );
    if let Some(object) = provenance.as_object_mut() {
        object.insert("batchJobId".to_owned(), json!(job.id));
        object.insert("batchFingerprint".to_owned(), json!(fingerprint));
    }
    extract_request.provenance = provenance.clone();

    // Engine progress reaches the job (and, every few seconds, the item) through a channel, so a
    // slow encode never blocks the extractor on an HTTP post.
    let (progress_tx, mut progress_rx) = tokio::sync::mpsc::unbounded_channel::<(f32, String)>();
    let forwarder = crate::load_progress::spawn({
        let api = api.clone();
        let job_id = job.id.clone();
        let mut record = records[index].clone();
        let name = name.clone();
        async move {
            let mut last_item_write = std::time::Instant::now();
            while let Some(mut latest) = progress_rx.recv().await {
                while let Ok(newer) = progress_rx.try_recv() {
                    latest = newer;
                }
                let (fraction, message) = latest;
                let fraction = f64::from(fraction.clamp(0.0, 1.0));
                let _ = post_progress(
                    &api,
                    &job_id,
                    JobStatus::Running,
                    ProgressStage::Running,
                    batch_progress(done, queued, fraction),
                    &format!("{name}: {message}"),
                )
                .await;
                if last_item_write.elapsed() >= std::time::Duration::from_secs(2) {
                    last_item_write = std::time::Instant::now();
                    record.fields.insert("progress".to_owned(), json!(fraction));
                    record.fields.insert("message".to_owned(), json!(message));
                    let _ = record_items(&api, &job_id, &[&record]).await;
                }
            }
        }
    });
    let cancel = gen_core::CancelFlag::new();
    let task = sessions.submit(
        extract_request,
        media,
        base_dir.to_path_buf(),
        batch_item.ref_mod_id.clone(),
        cancel.clone(),
        Box::new(move |fraction: f32, message: &str| {
            let _ = progress_tx.send((fraction, message.to_owned()));
        }),
    );
    // `keeping_ok`: an item that passed its last cancel checkpoint and published is kept — a batch
    // preserves every finished RefMod — and the batch ends canceled right after recording it.
    let published = run_blocking_with_heartbeat_keeping_ok(
        api,
        settings,
        &job.id,
        Some(cancel.clone()),
        CANCEL_MESSAGE,
        "refmod batch extraction",
        crate::no_cancel_ack(),
        task,
    )
    .await;
    let published = match published {
        Ok(published) => {
            let _ = forwarder.await;
            published
        }
        Err(error) if is_item_failure(&error) => {
            forwarder.abort();
            records[index].fail(&error.to_string());
            record_items(api, &job.id, &[&records[index]]).await?;
            return Ok(ItemEnd::Done);
        }
        Err(error) => {
            forwarder.abort();
            return Err(error);
        }
    };
    let completion = ref_mod_completion_result(&request_job, provenance, &published);
    let record = &mut records[index];
    record.fields.extend(completion);
    record
        .fields
        .insert("fingerprint".to_owned(), json!(fingerprint));
    record.set_status(RefModBatchItemStatus::Succeeded, "RefMod saved.");
    match record_items(api, &job.id, &[&records[index]]).await {
        Ok(answer) => {
            if let Some(error) = registration_error(&answer, &batch_item.ref_mod_id) {
                records[index].fail(&error);
                record_items(api, &job.id, &[&records[index]]).await?;
            }
        }
        Err(error) => {
            // The API refused the record (the batch was canceled or reclaimed meanwhile), so
            // nothing will register this artifact: remove it rather than orphan it. A transport
            // failure may still have been accepted, so its artifact stays for a retry to keep.
            if crate::refmod_jobs::completion_was_refused(&error) {
                discard_published(base_dir, &batch_item.ref_mod_id);
            }
            return Err(error);
        }
    }
    Ok(if cancel.is_cancelled() {
        ItemEnd::CancelAfter
    } else {
        ItemEnd::Done
    })
}

/// End the batch: completed with a summary when at least one RefMod exists, else failed with every
/// item's reason.
async fn finish_batch(
    api: &ApiClient,
    job_id: &str,
    records: &[ItemRecord],
    opened: usize,
    released: usize,
) -> WorkerResult<()> {
    let count = |status: RefModBatchItemStatus| {
        records
            .iter()
            .filter(|record| record.status() == status)
            .count()
    };
    let succeeded = count(RefModBatchItemStatus::Succeeded);
    let failed = count(RefModBatchItemStatus::Failed);
    if succeeded == 0 {
        let reasons = records
            .iter()
            .map(|record| {
                format!(
                    "{}: {}",
                    record.name(),
                    record
                        .fields
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("not created")
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        return crate::fail_job(api, job_id, "No RefMod was created.", Some(reasons)).await;
    }
    let ref_mod_ids: Vec<&Value> = records
        .iter()
        .filter(|record| record.status() == RefModBatchItemStatus::Succeeded)
        .filter_map(|record| record.fields.get("refModId"))
        .collect();
    let mut result = JsonObject::new();
    result.insert("total".to_owned(), json!(records.len()));
    result.insert("succeeded".to_owned(), json!(succeeded));
    result.insert("failed".to_owned(), json!(failed));
    result.insert(
        "reused".to_owned(),
        json!(records
            .iter()
            .filter(|record| record.fields.get("reused") == Some(&json!(true)))
            .count()),
    );
    result.insert("refModIds".to_owned(), json!(ref_mod_ids));
    result.insert(
        "extractorSessions".to_owned(),
        json!({"opened": opened, "released": released}),
    );
    let message = if failed == 0 {
        format!("Created {succeeded} RefMod(s).")
    } else {
        format!("Created {succeeded} RefMod(s); {failed} failed.")
    };
    update_job(
        api,
        job_id,
        progress_payload(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            &message,
            None,
            Some(result),
            None,
        ),
    )
    .await
    .map(drop)
}

#[cfg(test)]
#[path = "refmod_batch_jobs_tests.rs"]
mod tests;
