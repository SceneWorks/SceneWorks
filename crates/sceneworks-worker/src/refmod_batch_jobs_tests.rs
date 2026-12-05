//! SW-6061 — `ref_mod_batch_create` end to end with a fake RefMod engine and a stub API.
//!
//! `run_ref_mod_batch_job_with` is the production body: payload contract, per-dataset resolve →
//! probe → plan → fingerprint, decode, the extraction thread with its extractor session, atomic
//! publication, per-item records and recovery from an earlier attempt all run for real. Only the
//! engine (which counts the extractor sessions it opens and releases) and the API (which stores the
//! records and keeps a catalog of what it registered) are stand-ins. No model runs.

use super::*;
use axum::extract::{Path as AxumPath, Query, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use sceneworks_core::project_store::ProjectStore;
use sceneworks_core::refmod::{
    RefModArtifactFacts, RefModEngineError, RefModExtraction, RefModKind, RefModRecipe,
};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ---- the fake engine ----------------------------------------------------------------------------

/// What one extraction does.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Behavior {
    Succeed,
    Fail,
    Panic,
    /// Spin until the cancel flag trips, then report `Canceled` (bounded by a timeout).
    WaitForCancel,
    /// The backend classifies a fatal process fault (SW-6062).
    Poison,
}

#[derive(Default)]
struct Lifecycle {
    opened: AtomicUsize,
    released: AtomicUsize,
    extractions: AtomicUsize,
}

struct FakeEngine {
    /// Behaviors by extraction order; past the end every extraction succeeds.
    script: Mutex<Vec<Behavior>>,
    lifecycle: Arc<Lifecycle>,
    /// Every request extracted, in order.
    seen: Mutex<Vec<RefModExtractRequest>>,
}

impl FakeEngine {
    fn new(script: &[Behavior]) -> Arc<Self> {
        Arc::new(Self {
            script: Mutex::new(script.iter().rev().copied().collect()),
            lifecycle: Arc::default(),
            seen: Mutex::default(),
        })
    }

    fn opened(&self) -> usize {
        self.lifecycle.opened.load(Ordering::SeqCst)
    }

    fn released(&self) -> usize {
        self.lifecycle.released.load(Ordering::SeqCst)
    }

    fn extractions(&self) -> usize {
        self.lifecycle.extractions.load(Ordering::SeqCst)
    }
}

fn facts() -> RefModArtifactFacts {
    RefModArtifactFacts {
        kind: RefModKind::Image,
        latent_t: 1,
        latent_h: 2,
        latent_w: 2,
        token_count: 1,
        mode: "encode".to_owned(),
        concept_type: "identity".to_owned(),
        name: "fixture".to_owned(),
        extraction: None,
    }
}

/// A session that counts its release.
struct FakeSession<'a> {
    engine: &'a FakeEngine,
}

impl Drop for FakeSession<'_> {
    fn drop(&mut self) {
        self.engine
            .lifecycle
            .released
            .fetch_add(1, Ordering::SeqCst);
    }
}

impl RefModExtractSession for FakeSession<'_> {
    fn extract(
        &mut self,
        request: &RefModExtractRequest,
        _media: RefModDecodedMedia,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        self.engine
            .lifecycle
            .extractions
            .fetch_add(1, Ordering::SeqCst);
        self.engine.seen.lock().unwrap().push(request.clone());
        (hooks.progress)(0.5, "Encoding");
        let behavior = self
            .engine
            .script
            .lock()
            .unwrap()
            .pop()
            .unwrap_or(Behavior::Succeed);
        match behavior {
            Behavior::Succeed => Ok(RefModExtraction {
                // Distinct bytes per RefMod, so digests tell the artifacts apart.
                artifact: format!("RMOD-{}-{}", request.recipe.name, request.sources[0].sha256)
                    .into_bytes(),
                facts: facts(),
            }),
            Behavior::Fail => Err(RefModEngineError::Extraction(
                "the device ran out of memory".to_owned(),
            )),
            Behavior::Panic => panic!("extractor bug"),
            Behavior::Poison => Err(RefModEngineError::ProcessPoisoned(
                "sw6062 fixture: the Metal device was lost".to_owned(),
            )),
            Behavior::WaitForCancel => {
                let deadline = Instant::now() + Duration::from_secs(30);
                while !hooks.cancel.is_cancelled() {
                    assert!(Instant::now() < deadline, "cancel never reached the engine");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(RefModEngineError::Canceled)
            }
        }
    }
}

impl RefModEngine for FakeEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        if bytes.starts_with(b"RMOD") {
            Ok(facts())
        } else {
            Err(RefModEngineError::InvalidArtifact(
                "not a RefMod".to_owned(),
            ))
        }
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _media: RefModDecodedMedia,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("a batch extracts through its session")
    }

    fn open_extract_session<'a>(
        &'a self,
        _key: &RefModSessionKey,
    ) -> Result<Box<dyn RefModExtractSession + 'a>, RefModEngineError> {
        self.lifecycle.opened.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(FakeSession { engine: self }))
    }
}

// ---- the stub API -------------------------------------------------------------------------------

/// A fault the stub injects into the first `succeeded` record of one item.
#[derive(Clone, Debug, PartialEq)]
enum Fault {
    /// The API dies before it registers or stores the record (the worker sees a 500).
    BeforeRegistrar,
    /// The API registers the RefMod, then dies before it stores the record (a 500).
    AfterRegistrar,
    /// The API registers the RefMod, then the store refuses the record (the batch ended
    /// meanwhile): the API takes the registration back and answers 409.
    StoreRefuses,
    /// As `StoreRefuses`, but this worker is stale: a retry already published the same bytes
    /// under the same id and registered them, so after the undo the RefMod is still registered.
    StoreRefusesAfterRetryRegistered,
    /// As `StoreRefuses`, but a retry republished the RefMod with other bytes and registered them.
    StoreRefusesAfterRetryRepublished,
}

/// The engine's lifecycle counters as `(opened, released)`.
type LifecycleProbe = Arc<dyn Fn() -> (usize, usize) + Send + Sync>;

#[derive(Default)]
struct Stub {
    /// Every worker heartbeat fails (SW-6062: the worker lost the API mid-extraction).
    heartbeat_fails: bool,
    /// Job snapshots the stub serves by id (earlier attempts); the running job is synthesized.
    jobs: HashMap<String, Value>,
    cancel: bool,
    /// Request a cancel once this many `succeeded` records arrived.
    cancel_after_succeeded: Option<usize>,
    succeeded_records: usize,
    fault: Option<(String, Fault)>,
    /// Per job: item id → (position, record).
    records: HashMap<String, BTreeMap<String, (u64, Value)>>,
    /// Every stored record write in order: `(item id, status)`.
    history: Vec<(String, String)>,
    posts: Vec<Value>,
    /// The catalog: RefMod id → (digest, how many times it was registered).
    catalog: HashMap<String, (String, usize)>,
    /// Where RefMods are published (the retry faults write there).
    data_dir: Option<PathBuf>,
    /// Read at the terminal progress post: whether the extractor was already released.
    lifecycle: Option<LifecycleProbe>,
    lifecycle_at_terminal: Option<(usize, usize)>,
}

type Shared = Arc<Mutex<Stub>>;

fn running_snapshot(job_id: &str, cancel: bool) -> Value {
    let mut snapshot = crate::tests::job_snapshot_json(job_id, cancel);
    snapshot["type"] = json!("ref_mod_batch_create");
    snapshot
}

async fn job_route(State(stub): State<Shared>, AxumPath(job_id): AxumPath<String>) -> Response {
    let stub = stub.lock().unwrap();
    let snapshot = stub
        .jobs
        .get(&job_id)
        .cloned()
        .unwrap_or_else(|| running_snapshot(&job_id, stub.cancel));
    Json(snapshot).into_response()
}

async fn progress_route(
    State(stub): State<Shared>,
    AxumPath(job_id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    let mut stub = stub.lock().unwrap();
    if matches!(
        body["status"].as_str(),
        Some("completed" | "failed" | "canceled")
    ) {
        stub.lifecycle_at_terminal = stub.lifecycle.as_ref().map(|probe| probe());
    }
    stub.posts.push(body);
    Json(running_snapshot(&job_id, stub.cancel)).into_response()
}

fn api_error(status: axum::http::StatusCode, detail: &str) -> Response {
    (status, Json(json!({"detail": detail}))).into_response()
}

/// The result-items route in the API's order: register each `succeeded` record (an idempotent
/// upsert by RefMod id), then store the records; if the store refuses, take the registrations
/// back (restore the earlier entry) and answer 409.
async fn append_route(
    State(stub): State<Shared>,
    AxumPath(job_id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    let mut stub = stub.lock().unwrap();
    let mut undo: Vec<(String, Option<(String, usize)>)> = Vec::new();
    let mut store_refuses = false;
    let mut items = Vec::new();
    for write in body["items"].as_array().unwrap() {
        let mut item = write["item"].clone();
        let id = item["itemId"].as_str().unwrap().to_owned();
        if item["status"] == "succeeded" {
            let fault = match &stub.fault {
                Some((target, fault)) if *target == id => Some(fault.clone()),
                _ => None,
            };
            if fault.is_some() {
                stub.fault = None;
            }
            if fault == Some(Fault::BeforeRegistrar) {
                return api_error(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "the API stopped",
                );
            }
            // A retry that finished first, as a stale worker's refused record finds it.
            let path = stub
                .data_dir
                .as_ref()
                .map(|dir| refmod_artifact_path(dir, &id).unwrap());
            match fault {
                Some(Fault::StoreRefusesAfterRetryRegistered) => {
                    let sha = item["artifactSha256"].as_str().unwrap().to_owned();
                    stub.catalog.insert(id.clone(), (sha, 1));
                }
                Some(Fault::StoreRefusesAfterRetryRepublished) => {
                    let path = path.expect("a data dir");
                    std::fs::write(&path, b"RMOD-the-retry's-bytes").unwrap();
                    let sha = sceneworks_core::hashing::sha256_file(&path).unwrap();
                    stub.catalog.insert(id.clone(), (sha, 1));
                }
                _ => {}
            }
            // The registrar: an idempotent upsert by RefMod id.
            undo.push((id.clone(), stub.catalog.get(&id).cloned()));
            let sha = item["artifactSha256"].as_str().unwrap().to_owned();
            let entry = stub.catalog.entry(id.clone()).or_insert((sha.clone(), 0));
            entry.0 = sha;
            entry.1 += 1;
            if fault == Some(Fault::AfterRegistrar) {
                return api_error(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "the API stopped",
                );
            }
            store_refuses |= matches!(
                fault,
                Some(
                    Fault::StoreRefuses
                        | Fault::StoreRefusesAfterRetryRegistered
                        | Fault::StoreRefusesAfterRetryRepublished
                )
            );
            item["registered"] = json!(true);
        }
        items.push((write["position"].as_u64().unwrap(), id, item));
    }
    if store_refuses {
        for (id, previous) in undo.into_iter().rev() {
            match previous {
                Some(previous) => stub.catalog.insert(id, previous),
                None => stub.catalog.remove(&id),
            };
        }
        return api_error(axum::http::StatusCode::CONFLICT, "Job is already canceled");
    }
    for (position, id, item) in items {
        // SW-6062: the stored record's staged bytes replace the artifact (the API's commit).
        if item["status"] == "succeeded" && item["staged"] == true {
            let data_dir = stub.data_dir.clone().expect("a data dir");
            let staged =
                sceneworks_core::refmod::refmod_staged_artifact_path(&data_dir, &id).unwrap();
            std::fs::rename(staged, refmod_artifact_path(&data_dir, &id).unwrap()).unwrap();
        }
        if item["status"] == "succeeded" {
            stub.succeeded_records += 1;
            if stub
                .cancel_after_succeeded
                .is_some_and(|count| stub.succeeded_records >= count)
            {
                stub.cancel = true;
            }
        }
        let status = item["status"].as_str().unwrap_or_default().to_owned();
        stub.history.push((id.clone(), status));
        stub.records
            .entry(job_id.clone())
            .or_default()
            .insert(id, (position, item));
    }
    let total = stub.records.get(&job_id).map_or(0, BTreeMap::len);
    Json(json!({"total": total})).into_response()
}

async fn list_route(
    State(stub): State<Shared>,
    AxumPath(job_id): AxumPath<String>,
    Query(_query): Query<HashMap<String, String>>,
) -> Response {
    let stub = stub.lock().unwrap();
    let mut items: Vec<(u64, Value)> = stub
        .records
        .get(&job_id)
        .map(|records| records.values().cloned().collect())
        .unwrap_or_default();
    items.sort_by_key(|(position, _)| *position);
    let items: Vec<Value> = items.into_iter().map(|(_, item)| item).collect();
    Json(json!({"items": items, "total": items.len(), "nextOffset": null})).into_response()
}

/// `GET /api/v1/ref-mods/:id`: the catalog entry, or 404.
async fn ref_mod_route(State(stub): State<Shared>, AxumPath(id): AxumPath<String>) -> Response {
    let stub = stub.lock().unwrap();
    match stub.catalog.get(&id) {
        Some((sha, _)) => Json(json!({"id": id, "artifactSha256": sha})).into_response(),
        None => api_error(axum::http::StatusCode::NOT_FOUND, "RefMod not found"),
    }
}

async fn heartbeat_route(
    State(stub): State<Shared>,
    AxumPath(worker_id): AxumPath<String>,
) -> Response {
    if stub.lock().unwrap().heartbeat_fails {
        return api_error(axum::http::StatusCode::CONFLICT, "the job was reclaimed");
    }
    Json(json!({
        "id": worker_id, "gpuId": "cpu", "gpuName": null, "status": "busy",
        "currentJobId": "job-batch", "capabilities": [], "loadedModels": [],
        "registeredAt": "2026-12-01T00:00:00Z", "lastSeenAt": "2026-12-01T00:00:00Z"
    }))
    .into_response()
}

async fn spawn_stub(stub: Shared) -> String {
    let app = Router::new()
        .route("/api/v1/jobs/:job_id", get(job_route))
        .route("/api/v1/jobs/:job_id/progress", post(progress_route))
        .route(
            "/api/v1/jobs/:job_id/result-items",
            post(append_route).get(list_route),
        )
        .route("/api/v1/ref-mods/:ref_mod_id", get(ref_mod_route))
        .route(
            "/api/v1/workers/:worker_id/heartbeat",
            post(heartbeat_route),
        )
        .with_state(stub);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{address}")
}

// ---- fixtures -----------------------------------------------------------------------------------

struct Fixture {
    data: tempfile::TempDir,
    project_id: String,
    /// `(dataset id, dataset name)` for Ada, Bea and Cy: one still each.
    datasets: Vec<(String, String)>,
}

fn fixture() -> Fixture {
    let data = tempfile::tempdir().unwrap();
    let store = ProjectStore::new(data.path().to_path_buf(), "test");
    let project = store.create_project("RefMod batch").unwrap();
    let project_path = PathBuf::from(&project.path);
    std::fs::create_dir_all(project_path.join("assets/images/batch")).unwrap();
    let mut datasets = Vec::new();
    for (index, name) in ["Ada", "Bea", "Cy"].into_iter().enumerate() {
        let asset_id = format!("asset_{}", name.to_lowercase());
        let rel = format!("assets/images/batch/{}.png", name.to_lowercase());
        let shade = 40 * (index as u8 + 1);
        image::RgbImage::from_pixel(8, 6, image::Rgb([shade, shade, shade]))
            .save(project_path.join(&rel))
            .unwrap();
        store
            .persist_generated_asset(
                &project.id,
                "job-src",
                &asset_id,
                &json!({
                    "assetId": asset_id, "mediaPath": rel, "mimeType": "image/png",
                    "width": 8, "height": 6, "displayName": format!("{name}.png"),
                    "mode": "text_to_image", "createdAt": "2026-12-01T00:00:00Z",
                    "model": "fixture", "adapter": "fixture", "prompt": "x", "loras": [],
                }),
            )
            .unwrap();
        let dataset = store
            .create_training_dataset(
                &project.id,
                serde_json::from_value(json!({
                    "name": format!("{name} set"),
                    "items": [{"assetId": asset_id}],
                }))
                .unwrap(),
            )
            .unwrap();
        datasets.push((dataset.id, name.to_owned()));
    }
    Fixture {
        data,
        project_id: project.id,
        datasets,
    }
}

fn ref_mod_id(name: &str) -> String {
    format!("refmod_{}", name.to_lowercase())
}

/// A batch job over `datasets` (`(dataset id, RefMod name)`), optionally a retry of `source`.
fn batch_job(
    job_id: &str,
    project_id: &str,
    datasets: &[(String, String)],
    source: Option<&str>,
) -> JobSnapshot {
    let mut snapshot = running_snapshot(job_id, false);
    snapshot["sourceJobId"] = json!(source);
    snapshot["projectId"] = json!(project_id);
    let mut job: JobSnapshot = serde_json::from_value(snapshot).unwrap();
    let items: Vec<Value> = datasets
        .iter()
        .map(|(dataset_id, name)| {
            json!({
                "refModId": ref_mod_id(name),
                "datasetId": dataset_id,
                "datasetName": format!("{name} set"),
                "recipe": RefModRecipe::identity(name),
            })
        })
        .collect();
    job.payload = json!({
        "projectId": project_id,
        "scope": "global",
        "model": "minimax_h3_ref",
        "items": items,
        "load": {},
        "recipe": RefModRecipe::identity(""),
        "vae": {"repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765"},
    })
    .as_object()
    .unwrap()
    .clone();
    job
}

struct Run {
    outcome: WorkerResult<()>,
    stub: Shared,
}

impl Run {
    fn records(&self, job_id: &str) -> Vec<Value> {
        let stub = self.stub.lock().unwrap();
        let mut records: Vec<(u64, Value)> = stub
            .records
            .get(job_id)
            .map(|records| records.values().cloned().collect())
            .unwrap_or_default();
        records.sort_by_key(|(position, _)| *position);
        records.into_iter().map(|(_, record)| record).collect()
    }

    fn statuses(&self, job_id: &str) -> Vec<String> {
        self.records(job_id)
            .iter()
            .map(|record| record["status"].as_str().unwrap().to_owned())
            .collect()
    }

    fn terminal(&self) -> Option<Value> {
        self.stub
            .lock()
            .unwrap()
            .posts
            .iter()
            .rev()
            .find(|post| {
                matches!(
                    post["status"].as_str(),
                    Some("completed" | "failed" | "canceled")
                )
            })
            .cloned()
    }

    fn catalog(&self) -> HashMap<String, (String, usize)> {
        self.stub.lock().unwrap().catalog.clone()
    }
}

fn run_with(fixture: &Fixture, job: &JobSnapshot, engine: Arc<FakeEngine>, stub: Shared) -> Run {
    run_with_admission(fixture, job, engine, stub, BatchAdmission::Skip)
}

/// Request a cancel once the engine has started its `nth` extraction.
fn cancel_once_extracting(
    stub: &Shared,
    engine: &Arc<FakeEngine>,
    nth: usize,
) -> std::thread::JoinHandle<()> {
    let (stub, engine) = (stub.clone(), engine.clone());
    std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(30);
        while engine.extractions() < nth {
            assert!(Instant::now() < deadline, "extraction {nth} never started");
            std::thread::sleep(Duration::from_millis(10));
        }
        stub.lock().unwrap().cancel = true;
    })
}

fn run_with_admission(
    fixture: &Fixture,
    job: &JobSnapshot,
    engine: Arc<FakeEngine>,
    stub: Shared,
    admission: BatchAdmission,
) -> Run {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    stub.lock()
        .unwrap()
        .data_dir
        .get_or_insert_with(|| fixture.data.path().to_path_buf());
    let outcome = runtime.block_on(async {
        let base_url = spawn_stub(stub.clone()).await;
        let mut settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
        settings.data_dir = fixture.data.path().to_path_buf();
        settings.api_url = base_url;
        let api = ApiClient::new(&settings);
        run_ref_mod_batch_job_with(&api, &settings, job, false, engine, admission).await
    });
    // Drop (not `shutdown_timeout`): the worker's heartbeats may start the process-wide background
    // inventory on this runtime, and abandoning that scan mid-flight leaves it running detached
    // with this test's fixture cache root retained — in full-suite runs that stalled
    // `portable_source_claims::tests::a_full_inventory_pass_publishes_each_verified_claim`.
    // Waiting for it costs these tests about 40 s in all.
    drop(runtime);
    Run { outcome, stub }
}

fn artifact(fixture: &Fixture, name: &str) -> PathBuf {
    refmod_artifact_path(fixture.data.path(), &ref_mod_id(name)).unwrap()
}

/// The earlier attempt `job_id`, as the stub serves it to a retry: over (its status), with its
/// records kept.
fn finish_attempt(stub: &Shared, job: &JobSnapshot, status: &str) {
    let mut snapshot = running_snapshot(&job.id, false);
    snapshot["status"] = json!(status);
    snapshot["sourceJobId"] = json!(job.source_job_id);
    let mut stub = stub.lock().unwrap();
    stub.jobs.insert(job.id.clone(), snapshot);
    stub.cancel = false;
    stub.cancel_after_succeeded = None;
}

// ---- AC1: one RefMod per dataset, per-item outcomes ---------------------------------------------

#[test]
fn a_batch_creates_one_registered_refmod_per_dataset_with_per_item_outcomes() {
    let fixture = fixture();
    // Ada and Cy succeed; Bea's extraction fails; a fourth item names a dataset that is gone.
    let mut datasets = fixture.datasets.clone();
    datasets.push(("dataset_missing".to_owned(), "Dee".to_owned()));
    let job = batch_job("job-batch", &fixture.project_id, &datasets, None);
    let engine = FakeEngine::new(&[Behavior::Succeed, Behavior::Fail, Behavior::Succeed]);
    let run = run_with(&fixture, &job, engine.clone(), Shared::default());
    run.outcome.as_ref().unwrap();

    assert_eq!(
        run.statuses("job-batch"),
        ["succeeded", "failed", "succeeded", "failed"]
    );
    let records = run.records("job-batch");
    // A succeeded item carries everything the registrar and the UI need.
    let ada = &records[0];
    assert_eq!(ada["refModId"], "refmod_ada");
    assert_eq!(ada["datasetId"], fixture.datasets[0].0.as_str());
    assert_eq!(ada["datasetName"], "Ada set");
    assert_eq!(ada["name"], "Ada");
    assert_eq!(ada["registered"], true);
    assert_eq!(ada["progress"], 1.0);
    assert_eq!(ada["recipe"]["name"], "Ada");
    assert_eq!(ada["fingerprint"].as_str().unwrap().len(), 64);
    assert_eq!(
        ada["artifactSha256"],
        sceneworks_core::hashing::sha256_file(&artifact(&fixture, "Ada")).unwrap()
    );
    assert_eq!(
        ada["provenance"]["batchFingerprint"], ada["fingerprint"],
        "the fingerprint rides the provenance"
    );
    assert_eq!(
        ada["provenance"]["sources"][0]["origin"]["kind"],
        "datasetItem"
    );
    // A failed item names why; the others still ran.
    assert!(records[1]["error"]
        .as_str()
        .unwrap()
        .contains("ran out of memory"));
    assert!(records[3]["error"]
        .as_str()
        .unwrap()
        .contains("dataset_missing"));
    assert!(!artifact(&fixture, "Bea").exists());

    // Each finished RefMod registered once, under its own id.
    let catalog = run.catalog();
    assert_eq!(catalog.len(), 2);
    assert_eq!(catalog["refmod_ada"].1, 1);
    assert_eq!(catalog["refmod_cy"].1, 1);

    let terminal = run.terminal().expect("terminal post");
    assert_eq!(terminal["status"], "completed");
    assert_eq!(terminal["result"]["total"], 4);
    assert_eq!(terminal["result"]["succeeded"], 2);
    assert_eq!(terminal["result"]["failed"], 2);
    assert_eq!(
        terminal["result"]["refModIds"],
        json!(["refmod_ada", "refmod_cy"])
    );
    assert_eq!(terminal["message"], "Created 2 RefMod(s); 2 failed.");
}

#[test]
fn a_batch_where_every_item_fails_fails_with_each_reason() {
    let fixture = fixture();
    let job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..2],
        None,
    );
    let engine = FakeEngine::new(&[Behavior::Fail, Behavior::Fail]);
    let run = run_with(&fixture, &job, engine, Shared::default());
    run.outcome.as_ref().unwrap();
    assert_eq!(run.statuses("job-batch"), ["failed", "failed"]);
    let terminal = run.terminal().unwrap();
    assert_eq!(terminal["status"], "failed");
    let error = terminal["error"].as_str().unwrap();
    assert!(
        error.contains("Ada: ") && error.contains("Bea: "),
        "{error}"
    );
    assert!(run.catalog().is_empty());
}

// ---- AC3: one extractor for compatible items, released on every path ---------------------------

#[test]
fn compatible_items_share_one_extractor_and_completion_releases_it() {
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &job, engine.clone(), Shared::default());
    run.outcome.as_ref().unwrap();
    assert_eq!(engine.extractions(), 3);
    assert_eq!(engine.opened(), 1, "one load for three compatible items");
    assert_eq!(engine.released(), 1, "completion releases it");
    assert_eq!(
        run.terminal().unwrap()["result"]["extractorSessions"],
        json!({"opened": 1, "released": 1})
    );
}

#[test]
fn a_failed_or_panicked_item_releases_the_extractor_and_the_next_item_reloads() {
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let engine = FakeEngine::new(&[Behavior::Fail, Behavior::Panic, Behavior::Succeed]);
    let run = run_with(&fixture, &job, engine.clone(), Shared::default());
    run.outcome.as_ref().unwrap();
    assert_eq!(run.statuses("job-batch"), ["failed", "failed", "succeeded"]);
    assert!(run.records("job-batch")[1]["error"]
        .as_str()
        .unwrap()
        .contains("panicked"));
    assert_eq!(engine.opened(), 3);
    assert_eq!(engine.released(), 3);
}

#[test]
fn an_incompatible_request_reopens_the_extractor() {
    let fixture = fixture();
    // Capture a real prepared request, then serve it under two backends.
    let job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..1],
        None,
    );
    let probe = FakeEngine::new(&[]);
    run_with(&fixture, &job, probe.clone(), Shared::default())
        .outcome
        .unwrap();
    let mlx = probe.seen.lock().unwrap()[0].clone();
    let candle = RefModExtractRequest {
        backend: "candle".to_owned(),
        ..mlx.clone()
    };
    let engine = FakeEngine::new(&[]);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let sessions = ExtractionSessions::start(engine.clone());
        for (index, request) in [mlx.clone(), mlx.clone(), candle, mlx]
            .into_iter()
            .enumerate()
        {
            let published = sessions
                .submit(
                    request,
                    RefModDecodedMedia {
                        sources: Vec::new(),
                        mask: None,
                    },
                    fixture.data.path().to_path_buf(),
                    format!("refmod_session_{index}"),
                    gen_core::CancelFlag::new(),
                    Box::new(|_, _| {}),
                )
                .await
                .unwrap();
            published.unwrap();
        }
        let (opened, released) = sessions.finish().await;
        assert_eq!((opened, released), (3, 3));
    });
    // mlx, mlx share one; candle needs its own; back to mlx needs another.
    assert_eq!(engine.opened(), 3);
    assert_eq!(engine.released(), 3);
}

// ---- AC2: cancellation keeps finished items ----------------------------------------------------

#[test]
fn a_cancel_between_items_keeps_finished_refmods_and_records_the_rest_canceled() {
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let engine = FakeEngine::new(&[]);
    let stub = Shared::default();
    stub.lock().unwrap().cancel_after_succeeded = Some(1);
    let run = run_with(&fixture, &job, engine.clone(), stub);
    assert!(matches!(run.outcome, Err(WorkerError::Canceled(_))));
    assert_eq!(
        run.statuses("job-batch"),
        ["succeeded", "canceled", "canceled"]
    );
    assert!(
        artifact(&fixture, "Ada").is_file(),
        "the finished RefMod stays"
    );
    assert!(!artifact(&fixture, "Bea").exists());
    assert_eq!(run.catalog().len(), 1);
    assert_eq!(run.terminal().unwrap()["status"], "canceled");
    assert_eq!(
        engine.opened(),
        engine.released(),
        "cancel releases the extractor"
    );
}

#[test]
fn a_cancel_during_an_extraction_stops_it_and_releases_the_extractor() {
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let engine = FakeEngine::new(&[Behavior::Succeed, Behavior::WaitForCancel]);
    // The cancel arrives while Bea extracts, past the item-boundary check.
    let stub = probed_stub(&engine);
    let canceler = cancel_once_extracting(&stub, &engine, 2);
    let run = run_with(&fixture, &job, engine.clone(), stub);
    canceler.join().unwrap();
    assert!(matches!(run.outcome, Err(WorkerError::Canceled(_))));
    // The batch settles the cancel itself, after the extractor stopped: every item that did not
    // finish is recorded canceled, and the job is reported canceled only once it is released.
    assert_eq!(
        run.statuses("job-batch"),
        ["succeeded", "canceled", "canceled"]
    );
    assert_eq!(run.stub.lock().unwrap().lifecycle_at_terminal, Some((1, 1)));
    assert!(artifact(&fixture, "Ada").is_file());
    assert!(!artifact(&fixture, "Bea").exists());
    assert_eq!(run.terminal().unwrap()["status"], "canceled");
    assert_eq!(engine.opened(), 1);
    assert_eq!(
        engine.released(),
        1,
        "a canceled batch releases the extractor"
    );
}

// ---- AC2: retry and restart recovery ------------------------------------------------------------

#[test]
fn a_retry_keeps_finished_items_and_extracts_only_the_rest() {
    let fixture = fixture();
    let first = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let stub = Shared::default();
    // Attempt 1: Ada and Bea finish, Cy fails.
    let engine = FakeEngine::new(&[Behavior::Succeed, Behavior::Succeed, Behavior::Fail]);
    let run = run_with(&fixture, &first, engine, stub.clone());
    run.outcome.as_ref().unwrap();
    let ada_sha = run.records("job-batch")[0]["artifactSha256"].clone();
    finish_attempt(&stub, &first, "completed");

    // Attempt 2 (the retry replays the payload): only Cy is extracted.
    let retry = batch_job(
        "job-batch-2",
        &fixture.project_id,
        &fixture.datasets,
        Some("job-batch"),
    );
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &retry, engine.clone(), stub);
    run.outcome.as_ref().unwrap();
    assert_eq!(engine.extractions(), 1);
    assert_eq!(engine.seen.lock().unwrap()[0].recipe.name, "Cy");
    assert_eq!(
        run.statuses("job-batch-2"),
        ["succeeded", "succeeded", "succeeded"]
    );
    let records = run.records("job-batch-2");
    assert_eq!(records[0]["reused"], true);
    assert_eq!(records[0]["artifactSha256"], ada_sha);
    assert_eq!(records[1]["reused"], true);
    assert!(records[2].get("reused").is_none());
    // Every RefMod is catalogued once by id; a kept item is re-registered in place.
    let catalog = run.catalog();
    assert_eq!(catalog.len(), 3);
    assert_eq!(catalog["refmod_ada"].1, 2);
    assert_eq!(catalog["refmod_cy"].1, 1);
    assert_eq!(run.terminal().unwrap()["result"]["reused"], 2);
}

#[test]
fn a_worker_lost_mid_batch_resumes_unfinished_items_on_retry() {
    let fixture = fixture();
    let first = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let stub = Shared::default();
    // Attempt 1 stops mid-batch with Ada finished: the cancel stands in for the worker going away
    // (the API reads unsettled items of an interrupted batch back as interrupted).
    stub.lock().unwrap().cancel_after_succeeded = Some(1);
    let run = run_with(&fixture, &first, FakeEngine::new(&[]), stub.clone());
    assert!(run.outcome.is_err());
    finish_attempt(&stub, &first, "interrupted");

    let retry = batch_job(
        "job-batch-2",
        &fixture.project_id,
        &fixture.datasets,
        Some("job-batch"),
    );
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &retry, engine.clone(), stub);
    run.outcome.as_ref().unwrap();
    let names: Vec<String> = engine
        .seen
        .lock()
        .unwrap()
        .iter()
        .map(|request| request.recipe.name.clone())
        .collect();
    assert_eq!(names, ["Bea", "Cy"], "only the unfinished items run");
    assert_eq!(run.catalog().len(), 3);
}

#[test]
fn a_changed_dataset_is_extracted_again_and_unchanged_ones_are_kept() {
    let fixture = fixture();
    let first = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..2],
        None,
    );
    let stub = Shared::default();
    let run = run_with(&fixture, &first, FakeEngine::new(&[]), stub.clone());
    run.outcome.as_ref().unwrap();
    let before = run.records("job-batch");
    finish_attempt(&stub, &first, "completed");

    // Bea's dataset image is edited after the first attempt.
    let store = ProjectStore::new(fixture.data.path().to_path_buf(), "test");
    let files = store
        .training_dataset_item_files(&fixture.project_id, &fixture.datasets[1].0)
        .unwrap();
    let path = files[0].path.clone().unwrap();
    image::RgbImage::from_pixel(8, 6, image::Rgb([250, 10, 10]))
        .save(&path)
        .unwrap();

    let retry = batch_job(
        "job-batch-2",
        &fixture.project_id,
        &fixture.datasets[..2],
        Some("job-batch"),
    );
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &retry, engine.clone(), stub.clone());
    run.outcome.as_ref().unwrap();
    let after = run.records("job-batch-2");
    assert_eq!(
        engine.extractions(),
        1,
        "only the changed dataset is re-extracted"
    );
    assert_eq!(engine.seen.lock().unwrap()[0].recipe.name, "Bea");
    assert_eq!(after[0]["reused"], true);
    assert_eq!(after[0]["fingerprint"], before[0]["fingerprint"]);
    assert!(after[1].get("reused").is_none());
    assert_eq!(after[1]["staged"], true);
    assert_ne!(after[1]["fingerprint"], before[1]["fingerprint"]);
    assert_ne!(after[1]["artifactSha256"], before[1]["artifactSha256"]);
    // Republished in place under the same id.
    assert_eq!(
        after[1]["artifactSha256"],
        sceneworks_core::hashing::sha256_file(&artifact(&fixture, "Bea")).unwrap()
    );
    assert_eq!(run.catalog().len(), 2);
    finish_attempt(&stub, &retry, "completed");

    // A third attempt with unchanged sources keeps the re-created RefMod. Its staged file was
    // swapped in, so the kept record no longer asks for one.
    let third = batch_job(
        "job-batch-3",
        &fixture.project_id,
        &fixture.datasets[..2],
        Some("job-batch-2"),
    );
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &third, engine.clone(), stub);
    run.outcome.as_ref().unwrap();
    assert_eq!(engine.extractions(), 0, "nothing changed");
    let kept = run.records("job-batch-3");
    assert_eq!(kept[1]["status"], "succeeded", "{}", kept[1]);
    assert_eq!(kept[1]["reused"], true);
    assert!(kept[1].get("staged").is_none(), "{}", kept[1]);
    assert_eq!(kept[1]["artifactSha256"], after[1]["artifactSha256"]);
}

/// SW-6062: a retry that re-extracts an already-registered RefMod stages its bytes; when the API
/// refuses them (the record is refused and the registration undone, or the registrar refuses), the
/// published artifact is untouched, so the catalog digest still matches the bytes on disk.
#[test]
fn a_refused_re_extraction_never_replaces_the_registered_artifact() {
    for fault in [Fault::StoreRefuses, Fault::BeforeRegistrar] {
        let fixture = fixture();
        let first = batch_job(
            "job-batch",
            &fixture.project_id,
            &fixture.datasets[..2],
            None,
        );
        let stub = Shared::default();
        run_with(&fixture, &first, FakeEngine::new(&[]), stub.clone())
            .outcome
            .unwrap();
        finish_attempt(&stub, &first, "completed");
        let registered = sceneworks_core::hashing::sha256_file(&artifact(&fixture, "Bea")).unwrap();
        // Bea's dataset changes, so the retry extracts it again — and the API refuses that.
        let store = ProjectStore::new(fixture.data.path().to_path_buf(), "test");
        let files = store
            .training_dataset_item_files(&fixture.project_id, &fixture.datasets[1].0)
            .unwrap();
        image::RgbImage::from_pixel(8, 6, image::Rgb([250, 10, 10]))
            .save(files[0].path.clone().unwrap())
            .unwrap();
        stub.lock().unwrap().fault = Some(("refmod_bea".to_owned(), fault.clone()));
        let retry = batch_job(
            "job-batch-2",
            &fixture.project_id,
            &fixture.datasets[..2],
            Some("job-batch"),
        );
        let run = run_with(&fixture, &retry, FakeEngine::new(&[]), stub.clone());
        assert!(run.outcome.is_err(), "{fault:?}");
        let on_disk = sceneworks_core::hashing::sha256_file(&artifact(&fixture, "Bea")).unwrap();
        assert_eq!(on_disk, registered, "{fault:?}: the artifact is untouched");
        assert_eq!(
            run.catalog()["refmod_bea"].0,
            on_disk,
            "{fault:?}: the catalog digest matches the bytes on disk"
        );
        let staged =
            sceneworks_core::refmod::refmod_staged_artifact_path(fixture.data.path(), "refmod_bea")
                .unwrap();
        if fault == Fault::StoreRefuses {
            assert!(!staged.exists(), "refused staged bytes are discarded");
        }
    }
}

#[test]
fn a_tampered_artifact_is_not_kept() {
    let fixture = fixture();
    let first = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..1],
        None,
    );
    let stub = Shared::default();
    run_with(&fixture, &first, FakeEngine::new(&[]), stub.clone())
        .outcome
        .unwrap();
    finish_attempt(&stub, &first, "completed");
    std::fs::write(artifact(&fixture, "Ada"), b"RMOD-tampered").unwrap();
    let retry = batch_job(
        "job-batch-2",
        &fixture.project_id,
        &fixture.datasets[..1],
        Some("job-batch"),
    );
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &retry, engine.clone(), stub);
    run.outcome.as_ref().unwrap();
    assert_eq!(engine.extractions(), 1);
    assert_ne!(
        std::fs::read(artifact(&fixture, "Ada")).unwrap(),
        b"RMOD-tampered"
    );
}

// ---- AC2: duplicate-publication fault injection ------------------------------------------------

fn faulted_then_retried(fault: Fault) -> (Fixture, Run, Arc<FakeEngine>) {
    let fixture = fixture();
    let first = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..2],
        None,
    );
    let stub = Shared::default();
    stub.lock().unwrap().fault = Some(("refmod_bea".to_owned(), fault));
    let run = run_with(&fixture, &first, FakeEngine::new(&[]), stub.clone());
    assert!(run.outcome.is_err(), "the API failure stops the attempt");
    finish_attempt(&stub, &first, "failed");
    let retry = batch_job(
        "job-batch-2",
        &fixture.project_id,
        &fixture.datasets[..2],
        Some("job-batch"),
    );
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &retry, engine.clone(), stub);
    run.outcome.as_ref().unwrap();
    (fixture, run, engine)
}

#[test]
fn a_crash_after_publish_before_the_registrar_republishes_without_a_duplicate() {
    let (fixture, run, engine) = faulted_then_retried(Fault::BeforeRegistrar);
    // Bea's artifact was published but never recorded: the retry extracts it again in place.
    assert_eq!(engine.extractions(), 1);
    let catalog = run.catalog();
    assert_eq!(catalog.len(), 2);
    assert_eq!(catalog["refmod_bea"].1, 1, "registered exactly once");
    assert_eq!(
        catalog["refmod_bea"].0,
        sceneworks_core::hashing::sha256_file(&artifact(&fixture, "Bea")).unwrap()
    );
    assert_eq!(run.statuses("job-batch-2"), ["succeeded", "succeeded"]);
}

#[test]
fn a_crash_after_the_registrar_before_the_record_re_registers_in_place() {
    let (fixture, run, _engine) = faulted_then_retried(Fault::AfterRegistrar);
    let catalog = run.catalog();
    // Registered by the first attempt and again by the retry: one entry, upserted by id.
    assert_eq!(catalog.len(), 2);
    assert_eq!(catalog["refmod_bea"].1, 2);
    assert_eq!(
        catalog["refmod_bea"].0,
        sceneworks_core::hashing::sha256_file(&artifact(&fixture, "Bea")).unwrap()
    );
}

fn refused_record_run(fault: Fault) -> (Fixture, Run, Arc<FakeEngine>) {
    let fixture = fixture();
    let job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..2],
        None,
    );
    let stub = Shared::default();
    {
        let mut stub = stub.lock().unwrap();
        stub.fault = Some(("refmod_bea".to_owned(), fault));
        stub.data_dir = Some(fixture.data.path().to_path_buf());
    }
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &job, engine.clone(), stub);
    assert!(matches!(
        &run.outcome,
        Err(WorkerError::Api { status, .. }) if *status == axum::http::StatusCode::CONFLICT
    ));
    assert_eq!(
        engine.opened(),
        engine.released(),
        "an early return releases the extractor"
    );
    (fixture, run, engine)
}

#[test]
fn a_record_the_store_refuses_is_unregistered_and_its_artifact_removed() {
    let (fixture, run, _engine) = refused_record_run(Fault::StoreRefuses);
    assert!(
        artifact(&fixture, "Ada").is_file(),
        "the registered RefMod stays"
    );
    // The API registered Bea, the store refused the record, the API took the registration back:
    // nothing owns the file, so the worker removes it.
    assert!(!run.catalog().contains_key("refmod_bea"));
    assert!(!artifact(&fixture, "Bea").exists());
}

#[test]
fn a_stale_worker_keeps_an_artifact_a_retry_registered_with_the_same_bytes() {
    let (fixture, run, _engine) = refused_record_run(Fault::StoreRefusesAfterRetryRegistered);
    let sha = sceneworks_core::hashing::sha256_file(&artifact(&fixture, "Bea")).unwrap();
    assert_eq!(
        run.catalog()["refmod_bea"].0,
        sha,
        "the retry's entry is restored"
    );
    assert!(
        artifact(&fixture, "Bea").is_file(),
        "the registered file stays"
    );
}

#[test]
fn a_stale_worker_keeps_an_artifact_a_retry_republished() {
    let (fixture, run, _engine) = refused_record_run(Fault::StoreRefusesAfterRetryRepublished);
    let bytes = std::fs::read(artifact(&fixture, "Bea")).unwrap();
    assert_eq!(
        bytes, b"RMOD-the-retry's-bytes",
        "the retry's file is untouched"
    );
    assert_eq!(
        run.catalog()["refmod_bea"].0,
        sceneworks_core::hashing::sha256_bytes(&bytes)
    );
}

// ---- release before the terminal report; progress ordering; admission through the job ------

fn probed_stub(engine: &Arc<FakeEngine>) -> Shared {
    let stub = Shared::default();
    let lifecycle = engine.lifecycle.clone();
    stub.lock().unwrap().lifecycle = Some(Arc::new(move || {
        (
            lifecycle.opened.load(Ordering::SeqCst),
            lifecycle.released.load(Ordering::SeqCst),
        )
    }));
    stub
}

#[test]
fn the_extractor_is_released_before_the_batch_is_reported_over() {
    // Completed.
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let engine = FakeEngine::new(&[]);
    let run = run_with(&fixture, &job, engine.clone(), probed_stub(&engine));
    run.outcome.as_ref().unwrap();
    assert_eq!(run.terminal().unwrap()["status"], "completed");
    assert_eq!(run.stub.lock().unwrap().lifecycle_at_terminal, Some((1, 1)));

    // Every item failed: the batch fails after the release (cancel: see
    // `a_cancel_during_an_extraction_stops_it_and_releases_the_extractor`).
    let fixture = self::fixture();
    let job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..1],
        None,
    );
    let engine = FakeEngine::new(&[Behavior::Fail]);
    let run = run_with(&fixture, &job, engine.clone(), probed_stub(&engine));
    assert_eq!(run.terminal().unwrap()["status"], "failed");
    assert_eq!(run.stub.lock().unwrap().lifecycle_at_terminal, Some((1, 1)));
}

#[test]
fn no_progress_write_lands_after_an_items_outcome() {
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    // Every extraction reports progress before its outcome; Bea fails.
    let engine = FakeEngine::new(&[Behavior::Succeed, Behavior::Fail, Behavior::Succeed]);
    let run = run_with(&fixture, &job, engine, Shared::default());
    run.outcome.as_ref().unwrap();
    let history = run.stub.lock().unwrap().history.clone();
    for name in ["Ada", "Bea", "Cy"] {
        let id = ref_mod_id(name);
        let writes: Vec<&str> = history
            .iter()
            .filter(|(item, _)| *item == id)
            .map(|(_, status)| status.as_str())
            .collect();
        assert!(
            writes.contains(&"running"),
            "{name}: progress reached the item ({writes:?})"
        );
        let last = *writes.last().unwrap();
        assert!(
            matches!(last, "succeeded" | "failed"),
            "{name}: the outcome is the last write ({writes:?})"
        );
        let settled_at = writes.iter().position(|status| *status == last).unwrap();
        assert!(
            writes[settled_at..].iter().all(|status| *status == last),
            "{name}: nothing follows the outcome ({writes:?})"
        );
    }
}

#[test]
fn admission_through_the_job_skips_only_the_item_that_cannot_fit() {
    const GIB: u64 = 1 << 30;
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let engine = FakeEngine::new(&[]);
    // A 10 GB resident VAE; Bea needs 25 GB of working set on a 30 GB budget, the others 4 GB
    // (together they would need far more than 30 GB, but they share the VAE and run in turn).
    let admission = BatchAdmission::Fixed {
        price: Box::new(|request: &RefModExtractRequest| {
            let working = if request.recipe.name == "Bea" { 25 } else { 4 };
            Ok(crate::refmod_engine::ExtractionPrice {
                resident: 10 * GIB,
                working: working * GIB,
                host: 0,
            })
        }),
        budget: crate::refmod_engine::ExtractionBudget {
            available_gb: Some(30.0),
            host_available: None,
            unified_memory: true,
        },
    };
    let run = run_with_admission(&fixture, &job, engine.clone(), Shared::default(), admission);
    run.outcome.as_ref().unwrap();
    assert_eq!(
        run.statuses("job-batch"),
        ["succeeded", "failed", "succeeded"]
    );
    let error = run.records("job-batch")[1]["error"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(error.contains("Bea does not fit in memory"), "{error}");
    assert!(error.contains("about 35.0 GB"), "{error}");
    let extracted: Vec<String> = engine
        .seen
        .lock()
        .unwrap()
        .iter()
        .map(|request| request.recipe.name.clone())
        .collect();
    assert_eq!(extracted, ["Ada", "Cy"]);
}

// ---- payload contract ---------------------------------------------------------------------------

#[test]
fn a_malformed_batch_payload_is_refused_before_anything_runs() {
    let fixture = fixture();
    let mut job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..2],
        None,
    );
    let mut repeated = job.payload["items"].clone();
    repeated[1]["datasetId"] = repeated[0]["datasetId"].clone();
    job.payload.insert("items".to_owned(), repeated);
    let error = parse_ref_mod_batch_job(&job, false).unwrap_err();
    assert!(error.to_string().contains("more than once"), "{error}");

    let mut job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..1],
        None,
    );
    job.payload.insert(
        "mask".to_owned(),
        json!({"kind": "perSource", "assetIds": ["asset_ada"]}),
    );
    assert!(parse_ref_mod_batch_job(&job, false)
        .unwrap_err()
        .to_string()
        .contains("perSource"));

    let mut job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..1],
        None,
    );
    // SW-7370: every item loads the encoder the batch names and records the batch's VAE.
    job.payload.insert(
        "encoder".to_owned(),
        json!({"model": "minimax_h3_image", "repo": "MiniMaxAI/MiniMax-H3-Image", "revision": "492fd8c4"}),
    );
    // An item keeps its choice of dataset images.
    job.payload["items"][0]["itemIds"] = json!(["item_a"]);
    let batch = parse_ref_mod_batch_job(&job, false).unwrap();
    let item = batch.item_job(&batch.items[0]);
    assert_eq!(
        json!(item.spec.inputs),
        json!([{"kind": "dataset", "datasetId": fixture.datasets[0].0, "itemIds": ["item_a"]}])
    );
    assert_eq!(item.encoder.model, "minimax_h3_image");
    assert_eq!(item.vae.repo, "MiniMaxAI/MiniMax-H3");

    job.payload.remove("vae");
    assert!(parse_ref_mod_batch_job(&job, false)
        .unwrap_err()
        .to_string()
        .contains("vae"));
}

// ---- SW-6062: process faults and abandoned extractions -----------------------------------------

#[test]
fn a_process_fault_fails_the_batch_latches_the_quarantine_and_forgets_the_extractor() {
    let fixture = fixture();
    let job = batch_job("job-batch", &fixture.project_id, &fixture.datasets, None);
    let engine = FakeEngine::new(&[Behavior::Succeed, Behavior::Poison, Behavior::Succeed]);
    let run = run_with(&fixture, &job, engine.clone(), Shared::default());
    match &run.outcome {
        Err(WorkerError::ProcessPoisoned(detail)) => {
            assert_eq!(detail, "sw6062 fixture: the Metal device was lost")
        }
        other => panic!("a process fault must fail the batch as a whole, got {other:?}"),
    }
    assert_eq!(engine.extractions(), 2, "no item starts after the fault");
    assert_eq!(engine.opened(), 1);
    assert_eq!(
        engine.released(),
        0,
        "the poisoned session is forgotten, never dropped onto the device"
    );
    assert!(crate::error::test_latched_process_faults()
        .lock()
        .unwrap()
        .iter()
        .any(|detail| detail == "sw6062 fixture: the Metal device was lost"));
    let statuses = run.statuses("job-batch");
    assert_eq!(statuses[0], "succeeded", "a finished RefMod stays");
    assert_ne!(statuses[1], "failed", "a fault is not an item failure");
    assert!(
        run.terminal().is_none(),
        "the job's failure path reports the fault, not the batch"
    );
}

#[test]
fn the_extraction_thread_refuses_work_after_a_latched_fault() {
    let fixture = fixture();
    let job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..1],
        None,
    );
    let probe = FakeEngine::new(&[]);
    run_with(&fixture, &job, probe.clone(), Shared::default())
        .outcome
        .unwrap();
    let request = probe.seen.lock().unwrap()[0].clone();
    let engine = FakeEngine::new(&[Behavior::Poison]);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let sessions = ExtractionSessions::start(engine.clone());
        let mut outcomes = Vec::new();
        for index in 0..2 {
            outcomes.push(
                sessions
                    .submit(
                        request.clone(),
                        RefModDecodedMedia {
                            sources: Vec::new(),
                            mask: None,
                        },
                        fixture.data.path().to_path_buf(),
                        format!("refmod_fault_{index}"),
                        gen_core::CancelFlag::new(),
                        Box::new(|_, _| {}),
                    )
                    .await
                    .unwrap(),
            );
        }
        for outcome in outcomes {
            assert!(
                matches!(outcome, Err(WorkerError::ProcessPoisoned(_))),
                "{outcome:?}"
            );
        }
        sessions.finish().await;
    });
    assert_eq!(
        engine.extractions(),
        1,
        "the second call never reached the engine"
    );
    assert_eq!(
        engine.opened(),
        1,
        "no extractor reopens on a poisoned thread"
    );
    assert_eq!(engine.released(), 0);
}

#[test]
fn a_heartbeat_failure_mid_extraction_cancels_and_joins_it() {
    let fixture = fixture();
    let job = batch_job(
        "job-batch",
        &fixture.project_id,
        &fixture.datasets[..1],
        None,
    );
    let engine = FakeEngine::new(&[Behavior::WaitForCancel]);
    let stub = Shared::default();
    // Heartbeats fail once the extraction is running: the bounded cancel-and-join trips the
    // engine's flag and waits for it; a cooperative stop is not a quarantine.
    let failing = {
        let (stub, engine) = (stub.clone(), engine.clone());
        std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(30);
            while engine.extractions() < 1 {
                assert!(Instant::now() < deadline, "the extraction never started");
                std::thread::sleep(Duration::from_millis(10));
            }
            stub.lock().unwrap().heartbeat_fails = true;
        })
    };
    let run = run_with(&fixture, &job, engine.clone(), stub);
    failing.join().unwrap();
    assert!(
        matches!(&run.outcome, Err(WorkerError::Api { status, .. }) if *status == reqwest::StatusCode::CONFLICT),
        "{:?}",
        run.outcome
    );
    assert_eq!(
        engine.opened(),
        engine.released(),
        "the extractor is released"
    );
    assert!(!artifact(&fixture, "Ada").exists());
}

#[test]
fn an_extraction_that_outlives_the_cancel_grace_quarantines_the_worker() {
    let heartbeat = || WorkerError::Engine("heartbeat refused".to_owned());
    // Finished within the grace: the heartbeat error, unless the task itself faulted.
    assert!(matches!(
        after_abandoned_wait(heartbeat(), Some(Ok(Err(WorkerError::Engine("x".into()))))),
        WorkerError::Engine(ref detail) if detail == "heartbeat refused"
    ));
    assert!(matches!(
        after_abandoned_wait(
            heartbeat(),
            Some(Ok(Err(WorkerError::ProcessPoisoned("device lost".into()))))
        ),
        WorkerError::ProcessPoisoned(ref detail) if detail == "device lost"
    ));
    // Never joined: the extraction may still be on the device.
    let abandoned = after_abandoned_wait(heartbeat(), None);
    let WorkerError::ProcessPoisoned(detail) = abandoned else {
        panic!("an abandoned extraction must quarantine, got {abandoned:?}");
    };
    assert!(
        detail.contains("did not stop within the cancel grace"),
        "{detail}"
    );
    assert!(crate::error::test_latched_process_faults()
        .lock()
        .unwrap()
        .contains(&detail));
    // Aborted after the grace (the reply waiter is cancelled, the extraction thread is not).
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let cancelled = runtime.block_on(async {
        let task = tokio::spawn(std::future::pending::<WorkerResult<PublishedRefModArtifact>>());
        task.abort();
        task.await.unwrap_err()
    });
    assert!(matches!(
        after_abandoned_wait(heartbeat(), Some(Err(cancelled))),
        WorkerError::ProcessPoisoned(_)
    ));
}
