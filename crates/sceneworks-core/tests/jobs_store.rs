use std::ops::Deref;
use std::path::{Path, PathBuf};

use rusqlite::{params, Connection};
use sceneworks_core::contracts::{
    GenerationMetrics, JobSnapshot, JobStatus, JobType, ProgressStage, WorkerCapability,
    WorkerSnapshot, WorkerStatus, WorkerUtilizationSnapshot,
};
use sceneworks_core::jobs_store::{
    candle_supported, mac_capabilities, mac_rust_supported, model_mac_support, CreateJob,
    DuplicateJob, JobsStore, JobsStoreError, ProgressUpdate, RegisterWorker, RetryJob,
    RouteDecision, WorkerHeartbeat, MAC_NOT_AVAILABLE_LABEL, MAX_JOB_ATTEMPTS,
};
use sceneworks_core::time::now_unix_seconds;
use serde_json::{json, Map, Value};

/// A test database that owns the directory it lives in and takes the whole
/// directory with it when it drops.
///
/// The shape this replaces — `temp_dir()/sceneworks-core-{name}-{pid}.db`,
/// unlinked at the *start* of a run — was wrong twice over (sc-17641). Nothing
/// ever removed the file, so every test in every run left its database behind:
/// 46,773 of them had piled up in this box's `%TEMP%`, roughly a third of
/// everything in it. And because the uniqueness key was the PID while only the
/// `.db` was unlinked, a run that landed on a recycled PID opened a fresh, empty
/// database next to a stale `-wal` left by an unrelated earlier run — a silent
/// and very hard to trace flake source.
///
/// Owning a directory fixes both halves: `tempfile` names it uniquely per *call*
/// rather than per process, and the `-wal`/`-shm` siblings leave with their
/// parent. Cleanup rides on `Drop` rather than a line at the end of each test,
/// because a test that panics is exactly the one whose leftovers matter.
struct TempDb {
    dir: tempfile::TempDir,
}

impl TempDb {
    /// Path to the database file inside the guarded directory.
    fn path(&self) -> PathBuf {
        self.dir.path().join("jobs.db")
    }
}

fn temp_db(name: &str) -> TempDb {
    let dir = tempfile::Builder::new()
        .prefix(&format!("sceneworks-core-{name}-"))
        .tempdir()
        .expect("temp dir for the test database");
    TempDb { dir }
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().expect("test value is an object").clone()
}

/// A [`JobsStore`] bundled with the temp directory it lives in, so callers keep
/// writing `let store = store("name");` and still get cleanup for free.
///
/// Field order is load-bearing: `store` drops first, closing the long-lived write
/// connection, and only then does `_db` remove the directory. Windows refuses to
/// delete a file that still has an open handle, so the reverse order would leave
/// the database behind — the very leak this replaces.
struct TestStore {
    store: JobsStore,
    _db: TempDb,
}

impl Deref for TestStore {
    type Target = JobsStore;

    fn deref(&self) -> &JobsStore {
        &self.store
    }
}

/// Empty, but load-bearing: a `Drop` impl makes `TestStore` non-destructurable, so no
/// caller can write `store("name").store` and move the `JobsStore` out on its own. That
/// would drop the directory guard at the end of the statement and delete the database
/// out from under a still-live connection.
impl Drop for TestStore {
    fn drop(&mut self) {}
}

/// The production admission/claim protocol for these routing fixtures (SW-7031 AC4).
///
/// Since the portable model registry, an unbound model-backed job is unclaimable for every claim
/// protocol version: the API freezes a portable source binding at admission (or upgrades a
/// historical carrier) before any worker can fetch or load it, and the shipped Rust worker always
/// claims with `PORTABLE_MODEL_BINDING_VERSION` plus its backend and platform. These fixtures
/// therefore admit, register and claim exactly that way instead of reaching a model job through a
/// versionless legacy claim:
///
/// * Jobs are created as the legacy unbound carriers these fixtures have always used. Before every
///   claim, `claim_portable_routed` runs the API's historical upgrade through the store's
///   production seam (`unbound_queued_model_jobs` + `bind_historical_queued_job`) with a
///   pinned-revision binding naming every portable route a fixture worker can speak. Model-free
///   jobs are never offered to that batch and stay unbound, exactly as in production. The routing
///   facts derived from the payload, not the binding, still decide which worker may run a job.
/// * `register_portable_worker` records the platform the shipped worker reports for its backend.
/// * `claim_portable` / `claim_portable_routed` claim with the production protocol version,
///   backend and platform. A retired torch descriptor (`mps`, `gpu-N`, `cuda:N` without the
///   `candle` capability) speaks no portable route, so it keeps the versionless claim and can only
///   ever receive model-free work.
trait PortableProtocolFixture {
    fn upgrade_historical_carriers(&self) -> Result<(), JobsStoreError>;
    /// Admission-time binding, as `create_image_job` stores it, for a test whose row must not
    /// pass through the historical upgrade (which would recompute its routing facts).
    fn create_admitted_job(&self, request: CreateJob) -> Result<JobSnapshot, JobsStoreError>;
    fn register_portable_worker(
        &self,
        request: RegisterWorker,
    ) -> Result<WorkerSnapshot, JobsStoreError>;
    fn claim_portable(&self, worker_id: &str) -> Result<Option<JobSnapshot>, JobsStoreError>;
    fn claim_portable_routed(
        &self,
        worker_id: &str,
        mlx_required: bool,
    ) -> Result<(Option<JobSnapshot>, Option<RouteDecision>), JobsStoreError>;
}

const FIXTURE_ROUTES: [(&str, &str); 3] = [("mlx", "macos"), ("candle", "linux"), ("cpu", "linux")];

fn fixture_portable_route(
    gpu_id: &str,
    capabilities: &[WorkerCapability],
) -> Option<(&'static str, &'static str)> {
    if gpu_id.eq_ignore_ascii_case("mlx") {
        Some(FIXTURE_ROUTES[0])
    } else if capabilities
        .iter()
        .any(|capability| capability.as_str() == "candle")
    {
        Some(FIXTURE_ROUTES[1])
    } else if gpu_id.eq_ignore_ascii_case("cpu") {
        Some(FIXTURE_ROUTES[2])
    } else {
        None
    }
}

fn fixture_portable_binding(job: &JobSnapshot) -> Value {
    fixture_portable_binding_for(&job.payload)
}

fn fixture_portable_binding_for(payload: &Map<String, Value>) -> Value {
    use sceneworks_core::model_artifacts::portable_binding::{
        canonical_authored_options_sha256, PortableArtifactFile, PortableArtifactMember,
        PortableJobBinding, PortableModelBinding, PortableRouteBinding, PortableSourceIdentity,
    };
    use sceneworks_core::model_artifacts::{ArtifactIdentity, ArtifactMemberRole};
    let model_id = payload
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.trim().is_empty())
        .unwrap_or("fixture-model");
    let authored = json!({ "model": model_id });
    let authored_sha256 = canonical_authored_options_sha256(&authored).expect("authored digest");
    let routes = FIXTURE_ROUTES
        .iter()
        .map(|(backend, platform)| {
            let member = PortableArtifactMember {
                role: ArtifactMemberRole::Primary,
                component_id: None,
                source: PortableSourceIdentity::Revision {
                    identity: ArtifactIdentity::pinned("fixture/model", "1".repeat(40), "default")
                        .expect("pinned fixture identity"),
                },
                tier: None,
                files: vec![PortableArtifactFile {
                    relative_path: "weights.safetensors".into(),
                    size_bytes: 1,
                    sha256: format!("sha256:{}", "a".repeat(64)),
                }],
            };
            let model = PortableModelBinding::new(
                "modelManifestEntry",
                model_id,
                *backend,
                "default",
                None,
                authored_sha256.clone(),
                vec![member],
            )
            .expect("fixture model binding");
            let route =
                PortableRouteBinding::new(*backend, *platform, vec![model]).expect("fixture route");
            (route.key(), route)
        })
        .collect();
    serde_json::to_value(PortableJobBinding::new(authored, routes).expect("fixture binding"))
        .expect("fixture binding serializes")
}

impl PortableProtocolFixture for JobsStore {
    fn create_admitted_job(&self, request: CreateJob) -> Result<JobSnapshot, JobsStoreError> {
        let binding = fixture_portable_binding_for(&request.payload);
        self.create_job_with_portable_binding(request, None, None, Some(&binding))
    }

    fn upgrade_historical_carriers(&self) -> Result<(), JobsStoreError> {
        // The batch is bounded (8 rows); a row a concurrent claimer already bound or claimed is
        // refused by the store and drops out of the next batch.
        for _ in 0..1_000 {
            let batch = self.unbound_queued_model_jobs(8)?;
            if batch.is_empty() {
                return Ok(());
            }
            for job in batch {
                self.bind_historical_queued_job(
                    &job,
                    &job.payload,
                    &fixture_portable_binding(&job),
                )?;
            }
        }
        panic!("historical fixture upgrade did not converge");
    }

    fn register_portable_worker(
        &self,
        request: RegisterWorker,
    ) -> Result<WorkerSnapshot, JobsStoreError> {
        let platform = fixture_portable_route(&request.gpu_id, &request.capabilities)
            .map(|(_, platform)| platform);
        self.register_worker_with_platform(request, platform)
    }

    fn claim_portable(&self, worker_id: &str) -> Result<Option<JobSnapshot>, JobsStoreError> {
        Ok(self.claim_portable_routed(worker_id, false)?.0)
    }

    fn claim_portable_routed(
        &self,
        worker_id: &str,
        mlx_required: bool,
    ) -> Result<(Option<JobSnapshot>, Option<RouteDecision>), JobsStoreError> {
        self.upgrade_historical_carriers()?;
        let worker = self.get_worker(worker_id)?;
        let Some((backend, platform)) =
            fixture_portable_route(&worker.gpu_id, &worker.capabilities)
        else {
            return self.claim_next_job_routed(worker_id, mlx_required);
        };
        self.claim_next_job_routed_with_portable_binding(
            worker_id,
            mlx_required,
            sceneworks_core::model_artifacts::portable_binding::PORTABLE_MODEL_BINDING_VERSION,
            Some(backend),
            Some(platform),
        )
        .map(|(job, decision, _)| (job, decision))
    }
}

fn store(name: &str) -> TestStore {
    let db = temp_db(name);
    let store = JobsStore::new(db.path());
    store.initialize().expect("store initializes");
    TestStore { store, _db: db }
}

/// A store whose owning API process "started" at `unix_seconds`.
fn store_started_at(name: &str, unix_seconds: i64) -> TestStore {
    let db = temp_db(name);
    let store = JobsStore::new(db.path()).with_session_started_at(unix_seconds);
    store.initialize().expect("store initializes");
    TestStore { store, _db: db }
}

/// The generic lifecycle fixture job. These tests are about queue/progress/heartbeat semantics,
/// not model routing, so a job that names no model runs a shipped model the generic worker's
/// production lane (the candle descriptor below) can serve. Before the portable registry the
/// synthetic torch descriptor claimed model-less image jobs; no shipped worker does that now.
const GENERIC_FIXTURE_MODEL: &str = "z_image_turbo";

fn image_job(mut payload: Map<String, Value>) -> CreateJob {
    payload
        .entry("model")
        .or_insert_with(|| Value::String(GENERIC_FIXTURE_MODEL.to_owned()));
    CreateJob {
        job_type: JobType::ImageGenerate,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload,
        requested_gpu: "auto".to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

/// The generic GPU worker: the shipped non-MLX GPU worker (the candle descriptor), which speaks
/// the portable claim protocol. A retired torch descriptor can no longer run any model job.
fn register_image_worker(store: &JobsStore) {
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: Some("GPU 0".to_owned()),
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
}

/// Assert a guarded directory is gone once its guard has dropped.
///
/// `TempDir::drop` removes the directory and SWALLOWS any failure, so a one-shot
/// `exists()` here would itself be a flake — in the very suite this story de-flaked.
/// A bounded wait costs nothing when cleanup worked (the first look succeeds) and
/// still fails loudly when it did not: a genuinely leaked directory stays forever,
/// not for a second.
fn assert_removed(directory: &Path) {
    for _ in 0..40 {
        if !directory.exists() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    panic!(
        "temp database directory outlived its guard: {}",
        directory.display()
    );
}

/// Rows currently in a store's `jobs` table, read through a fresh connection.
fn job_count(store: &JobsStore) -> i64 {
    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .query_row("select count(*) from jobs", [], |row| row.get(0))
        .expect("job count reads")
}

#[test]
fn same_named_stores_are_independent_databases() {
    // The old scheme keyed uniqueness on `std::process::id()`, so two same-named
    // databases in one process WERE one file, and a run landing on a recycled PID
    // reopened an earlier run's path — inheriting whatever `-wal` it had stranded
    // there. Assert the behaviour rather than just the names: separate paths are only
    // interesting because the stores cannot see each other's rows.
    let first = store("uniqueness");
    let second = store("uniqueness");
    assert_ne!(
        first.db_path(),
        second.db_path(),
        "two stores with the same name must not share a path"
    );

    register_image_worker(&first);
    first
        .create_job(image_job(object(
            json!({ "prompt": "only in the first store" }),
        )))
        .expect("job creates");

    assert_eq!(job_count(&first), 1, "the first store holds its own job");
    assert_eq!(
        job_count(&second),
        0,
        "a same-named store must be a separate database, not the same file reopened"
    );
}

#[test]
fn temp_db_guard_removes_the_database_and_its_wal_siblings() {
    let directory = {
        let db = temp_db("guard-cleanup");
        let path = db.path();

        let store = JobsStore::new(path.clone());
        store.initialize().expect("store initializes");
        register_image_worker(&store);
        store
            .create_job(image_job(object(
                json!({ "prompt": "leaves a wal behind" }),
            )))
            .expect("job creates");

        // WAL mode parks `-wal`/`-shm` next to the database while a connection is open,
        // and the old cleanup unlinked only the `.db`, stranding exactly those. Enabling
        // WAL is explicitly allowed to fail (sc-4275 / F-CORE-16), in which case there is
        // no sidecar to strand — so only demand the siblings when WAL actually took.
        let connection = Connection::open(&path).expect("db opens");
        let journal_mode: String = connection
            .query_row("pragma journal_mode", [], |row| row.get(0))
            .expect("journal mode reads");
        drop(connection);
        if journal_mode.eq_ignore_ascii_case("wal") {
            assert!(
                path.with_extension("db-wal").exists(),
                "expected a -wal sibling while the write connection is open"
            );
            assert!(
                path.with_extension("db-shm").exists(),
                "expected a -shm sibling while the write connection is open"
            );
        }

        path.parent()
            .expect("database sits in its own directory")
            .to_path_buf()
    };

    assert_removed(&directory);
}

#[test]
fn store_helper_removes_its_directory_after_closing_the_connection() {
    let directory = {
        let store = store("guard-store-cleanup");
        register_image_worker(&store);
        store
            .create_job(image_job(object(
                json!({ "prompt": "opens the long-lived write connection" }),
            )))
            .expect("job creates");
        store
            .db_path()
            .parent()
            .expect("database sits in its own directory")
            .to_path_buf()
    };

    // On WINDOWS this also pins the drop ORDER of `TestStore`'s fields: the OS refuses to
    // unlink a file that still has an open handle, so a directory that is gone here proves
    // the store's long-lived write connection closed before the guard removed it. On Unix
    // `remove_dir_all` succeeds against an open descriptor, so there this checks only that
    // cleanup happened at all — the ordering guarantee is Windows-verified.
    assert_removed(&directory);
}

#[test]
fn completed_lora_history_survives_queue_clearing_and_retention() {
    let db = temp_db("saved-lora-history");
    let store = JobsStore::new(db.path());
    store.initialize().unwrap();
    let connection = Connection::open(db.path()).unwrap();
    for (id, output_kind, dry_run) in [
        ("saved", "lora", false),
        ("saved-uncleared", "lora", false),
        ("dry-run", "lora", true),
        ("other-output", "base_checkpoint", false),
    ] {
        let payload = serde_json::json!({
            "dryRun": dry_run, "plan": {"target": {"outputKind": output_kind}}
        });
        connection.execute(
            "insert into jobs (
                id,type,status,project_id,payload_json,result_json,requested_gpu,progress,stage,message,
                attempts,cancel_requested,created_at,updated_at,completed_at
             ) values (?1,'lora_train','completed','project',?2,'{}','auto',1,'completed','',1,0,
                       '2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z')",
            params![id, payload.to_string()],
        ).unwrap();
    }
    store.clear_job("saved").unwrap();
    assert_eq!(
        store
            .purge_terminal_jobs_completed_before("2021-01-01T00:00:00Z")
            .unwrap(),
        2
    );
    assert!(store
        .list_jobs(Some("project"), None, 100)
        .unwrap()
        .is_empty());
    let history = store.list_saved_lora_runs("project", 0, 1).unwrap();
    assert_eq!(history.len(), 1);
    assert_eq!(history[0].id, "saved-uncleared");
    assert_eq!(
        store.list_saved_lora_runs("project", 1, 1).unwrap()[0].id,
        "saved"
    );
    assert!(store
        .list_saved_lora_runs("project", 2, 1)
        .unwrap()
        .is_empty());
    assert!(store
        .list_saved_lora_runs("other-project", 0, 100)
        .unwrap()
        .is_empty());
    assert_eq!(store.get_job("saved").unwrap().payload["dryRun"], false);
}

/// Canceled and interrupted LoRA runs are saved work too (resumed from their last checkpoint):
/// listed and retained like completed runs until a retry supersedes them. Checkpointed failures
/// are saved too; a failure without a checkpoint or a superseded run stays queue history.
#[test]
fn stopped_lora_runs_are_saved_until_a_retry_supersedes_them() {
    let db = temp_db("stopped-lora-history");
    let store = JobsStore::new(db.path());
    store.initialize().unwrap();
    let connection = Connection::open(db.path()).unwrap();
    for (id, status, source, completed_at) in [
        ("completed", "completed", None, "2020-01-01T00:00:04Z"),
        ("canceled", "canceled", None, "2020-01-01T00:00:03Z"),
        ("interrupted", "interrupted", None, "2020-01-01T00:00:02Z"),
        ("failed", "failed", None, "2020-01-01T00:00:01Z"),
        ("failed-checkpoint", "failed", None, "2020-01-01T00:00:01Z"),
        ("failed-superseded", "failed", None, "2020-01-01T00:00:00Z"),
        (
            "failed-retry",
            "running",
            Some("failed-superseded"),
            "2020-01-01T00:00:00Z",
        ),
        ("superseded", "canceled", None, "2020-01-01T00:00:00Z"),
        (
            "retry",
            "running",
            Some("superseded"),
            "2020-01-01T00:00:00Z",
        ),
        // A completed run stays saved however many continuations link back to it.
        (
            "continued",
            "queued",
            Some("completed"),
            "2020-01-01T00:00:00Z",
        ),
    ] {
        let payload = serde_json::json!({
            "dryRun": false, "plan": {"target": {"outputKind": "lora"}}
        });
        let completed_at = (!matches!(status, "running" | "queued")).then_some(completed_at);
        connection.execute(
            "insert into jobs (
                id,type,status,project_id,payload_json,result_json,requested_gpu,progress,stage,message,
                attempts,source_job_id,cancel_requested,created_at,updated_at,completed_at
             ) values (?1,'lora_train',?2,'project',?3,'{}','auto',0,?2,'',1,?4,0,
                       '2020-01-01T00:00:00Z','2020-01-01T00:00:00Z',?5)",
            params![id, status, payload.to_string(), source, completed_at],
        ).unwrap();
    }
    connection.execute(
        "update jobs set result_json = '{\"resumeCheckpointStep\":500}' where id in ('failed-checkpoint', 'failed-superseded')",
        [],
    ).unwrap();
    let ids = |store: &JobsStore| {
        store
            .list_saved_lora_runs("project", 0, 100)
            .unwrap()
            .into_iter()
            .map(|job| job.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids(&store),
        ["completed", "canceled", "interrupted", "failed-checkpoint"]
    );
    // Retention keeps checkpointed failures; failed runs without checkpoints and superseded
    // runs are purged as ordinary history.
    assert_eq!(
        store
            .purge_terminal_jobs_completed_before("2021-01-01T00:00:00Z")
            .unwrap(),
        3
    );
    assert!(store.get_job("failed").is_err());
    assert!(store.get_job("failed-superseded").is_err());
    assert_eq!(
        store.get_job("failed-checkpoint").unwrap().result["resumeCheckpointStep"],
        500
    );
    assert!(store.get_job("superseded").is_err());
    assert_eq!(
        ids(&store),
        ["completed", "canceled", "interrupted", "failed-checkpoint"]
    );
    let queue = store
        .list_jobs(Some("project"), None, 100)
        .unwrap()
        .into_iter()
        .map(|job| job.id)
        .collect::<Vec<_>>();
    assert!(!queue.contains(&"canceled".to_owned()), "{queue:?}");
}

/// Removing a saved LoRA run is permanent: it leaves the saved list and the queue, a second
/// removal (or one from another project, or of a job that is not a saved run) is NotFound, and
/// retention then purges the row as ordinary history.
#[test]
fn removed_saved_lora_runs_never_return_and_are_purged_by_retention() {
    let db = temp_db("removed-lora-history");
    let store = JobsStore::new(db.path());
    store.initialize().unwrap();
    let connection = Connection::open(db.path()).unwrap();
    for (id, job_type, status) in [
        ("kept", "lora_train", "completed"),
        ("removed", "lora_train", "canceled"),
        ("image", "image_generate", "completed"),
    ] {
        let payload = serde_json::json!({
            "dryRun": false, "plan": {"target": {"outputKind": "lora"}}
        });
        connection
            .execute(
                "insert into jobs (
                id,type,status,project_id,payload_json,result_json,requested_gpu,progress,stage,message,
                attempts,cancel_requested,created_at,updated_at,completed_at
             ) values (?1,?2,?3,'project',?4,'{}','auto',1,?3,'',1,0,
                       '2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z')",
                params![id, job_type, status, payload.to_string()],
            )
            .unwrap();
    }
    let not_found = |result: sceneworks_core::jobs_store::JobsStoreResult<()>| {
        matches!(
            result,
            Err(sceneworks_core::jobs_store::JobsStoreError::NotFound(_))
        )
    };
    assert!(not_found(
        store.remove_saved_lora_run("other-project", "removed")
    ));
    assert!(not_found(store.remove_saved_lora_run("project", "image")));
    store.remove_saved_lora_run("project", "removed").unwrap();
    assert!(not_found(store.remove_saved_lora_run("project", "removed")));
    let saved = store.list_saved_lora_runs("project", 0, 100).unwrap();
    assert_eq!(
        saved.iter().map(|job| job.id.as_str()).collect::<Vec<_>>(),
        ["kept"]
    );
    let queue = store.list_jobs(Some("project"), None, 100).unwrap();
    assert!(queue.iter().all(|job| job.id != "removed"));
    assert_eq!(
        store
            .purge_terminal_jobs_completed_before("2021-01-01T00:00:00Z")
            .unwrap(),
        2,
        "the removed run and the image job are purged; the kept run is retained"
    );
    assert!(store.get_job("removed").is_err());
    assert!(store.get_job("kept").is_ok());
}

#[test]
fn startup_retention_purges_only_expired_terminal_jobs_and_owned_metrics() {
    let db = temp_db("retention");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().expect("store initializes");
    let connection = Connection::open(&path).expect("db opens");
    for (id, status, completed_at) in [
        ("old-completed", "completed", "2020-01-01T00:00:00Z"),
        ("old-failed", "failed", "2020-01-01T00:00:00Z"),
        ("old-canceled", "canceled", "2020-01-01T00:00:00Z"),
        ("old-interrupted", "interrupted", "2020-01-01T00:00:00Z"),
        ("recent", "failed", "2999-01-01T00:00:00Z"),
        ("active", "running", "2020-01-01T00:00:00Z"),
    ] {
        connection
            .execute(
                "insert into jobs (
                   id,type,status,payload_json,result_json,requested_gpu,progress,stage,message,
                   attempts,cancel_requested,created_at,updated_at,completed_at
                 ) values (?1,'image_generate',?2,'{}','{}','auto',0,?2,'',1,0,?3,?3,?3)",
                params![id, status, completed_at],
            )
            .expect("job seeds");
        connection
            .execute(
                "insert into generation_metrics(job_id,updated_at) values (?1,?2)",
                params![id, completed_at],
            )
            .expect("metrics seed");
    }
    // Straddle the 90-day cutoff by half a day each way rather than sitting exactly on it: this
    // test reads the wall clock twice (once to seed, once inside the purge), so a row seeded ON
    // the cutoff lands on whichever side the clock reached by the time the sweep runs — it was
    // asserting the elapsed time between two statements, not the retention window (sc-17597).
    // Twelve hours of slack is ~40k× the observed jitter and still resolves a one-day error in
    // either direction. The exact-tie semantics are pinned separately, and deterministically, by
    // `retention_retains_a_job_completed_exactly_on_the_cutoff`. `strftime` rather than
    // `datetime` so the fixtures carry the same `...THH:MM:SSZ` shape production writes.
    for (id, days, hours) in [
        ("boundary", "-89 days", "-12 hours"),
        ("just-expired", "-90 days", "-12 hours"),
    ] {
        connection
            .execute(
                "insert into jobs (
                   id,type,status,payload_json,result_json,requested_gpu,progress,stage,message,
                   attempts,cancel_requested,created_at,updated_at,completed_at
                 ) values (?1,'image_generate','completed','{}','{}','auto',1,'completed','',1,0,
                           strftime('%Y-%m-%dT%H:%M:%SZ','now',?2,?3),
                           strftime('%Y-%m-%dT%H:%M:%SZ','now',?2,?3),
                           strftime('%Y-%m-%dT%H:%M:%SZ','now',?2,?3))",
                params![id, days, hours],
            )
            .expect("cutoff-adjacent job seeds");
        connection
            .execute(
                "insert into generation_metrics(job_id,updated_at)
                 values (?1,strftime('%Y-%m-%dT%H:%M:%SZ','now',?2,?3))",
                params![id, days, hours],
            )
            .expect("cutoff-adjacent metrics seed");
    }
    connection
        .execute(
            "insert into generation_metrics(job_id,updated_at) values ('orphan','2020-01-01T00:00:00Z')",
            [],
        )
        .expect("orphan metrics seed");
    drop(connection);

    assert_eq!(
        store
            .purge_terminal_jobs_older_than(90)
            .expect("retention succeeds"),
        5
    );
    let connection = Connection::open(&path).expect("db reopens");
    assert_eq!(
        connection
            .query_row(
                "select count(*) from jobs where id like 'old-%'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        0
    );
    assert_eq!(
        connection
            .query_row(
                "select count(*) from jobs where id='just-expired'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        0,
        "a terminal job an hour past the cutoff is purged"
    );
    assert_eq!(
        connection
            .query_row(
                "select count(*) from generation_metrics where job_id='just-expired'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        0,
        "the purged job's owned metrics go with it"
    );
    assert_eq!(
        connection
            .query_row("select count(*) from jobs where id='boundary'", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap(),
        1,
        "a terminal job an hour inside the cutoff is retained"
    );
    assert_eq!(
        connection
            .query_row(
                "select count(*) from generation_metrics where job_id='boundary'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        1,
        "the retained job keeps its owned metrics"
    );
    assert_eq!(
        connection
            .query_row(
                "select count(*) from generation_metrics where job_id like 'old-%'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        0
    );
    assert_eq!(
        connection
            .query_row("select count(*) from jobs", [], |row| row.get::<_, i64>(0))
            .unwrap(),
        3
    );
    assert_eq!(
        connection
            .query_row(
                "select count(*) from generation_metrics where job_id='orphan'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        0,
        "legacy orphan metrics are job-owned garbage"
    );
    assert_eq!(
        connection
            .query_row(
                "select count(*) from generation_metrics_history",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        5,
        "only the purged jobs materialize — retained ones would double-count in the stats union"
    );
    drop(connection);
    let historical = store
        .list_generation_metrics(None, None, None, 100)
        .expect("aggregate history remains queryable");
    assert_eq!(
        historical
            .iter()
            .filter(|row| row.job_id.starts_with("old-"))
            .count(),
        4,
        "purged queue rows remain in Generation Stats"
    );
    assert!(
        historical.iter().any(|row| row.job_id == "boundary"),
        "the job inside the cutoff is still live in Generation Stats"
    );
    assert!(
        historical.iter().any(|row| row.job_id == "just-expired"),
        "a job purged from just past the cutoff is materialized into Generation Stats"
    );
    let connection = Connection::open(&path).expect("db reopens");
    assert!(connection
        .query_row(
            "select 1 from sqlite_master where type='index' and name='idx_jobs_worker_status'",
            [],
            |_| Ok(())
        )
        .is_ok());
}

#[test]
fn retention_retains_a_job_completed_exactly_on_the_cutoff() {
    // "Older than 90 days" excludes a job that is exactly 90 days old, so the sweep compares with
    // `<`, not `<=`. That tie is only observable if the caller owns the cutoff — while it was a
    // `datetime('now','-90 days')` modifier that SQLite re-evaluated per statement, no test could
    // seed a row onto it without racing the clock (sc-17597). Going through the cutoff-taking
    // entry point pins the comparison exactly, with no wall-clock dependence at all.
    let db = temp_db("retention-exact-tie");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().expect("store initializes");
    let cutoff = "2026-05-07T00:00:00Z";
    let connection = Connection::open(&path).expect("db opens");
    for (id, completed_at) in [
        ("one-second-before", "2026-05-06T23:59:59Z"),
        ("exactly-on-cutoff", cutoff),
        ("one-second-after", "2026-05-07T00:00:01Z"),
    ] {
        connection
            .execute(
                "insert into jobs (
                   id,type,status,payload_json,result_json,requested_gpu,progress,stage,message,
                   attempts,cancel_requested,created_at,updated_at,completed_at
                 ) values (?1,'image_generate','completed','{}','{}','auto',1,'completed','',
                           1,0,?2,?2,?2)",
                params![id, completed_at],
            )
            .expect("tie job seeds");
    }
    drop(connection);

    assert_eq!(
        store
            .purge_terminal_jobs_completed_before(cutoff)
            .expect("retention succeeds"),
        1,
        "only the job completed strictly before the cutoff is purged"
    );
    let connection = Connection::open(&path).expect("db reopens");
    let surviving = |id: &str| {
        connection
            .query_row(
                "select count(*) from jobs where id=?1",
                params![id],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
    };
    assert_eq!(surviving("one-second-before"), 0, "a second past is purged");
    assert_eq!(
        surviving("exactly-on-cutoff"),
        1,
        "a job exactly 90 days old is not OLDER than 90 days, so it is retained"
    );
    assert_eq!(
        surviving("one-second-after"),
        1,
        "a second short is retained"
    );
}

#[test]
fn retention_is_atomic_when_job_deletion_fails() {
    let db = temp_db("retention-rollback");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().expect("store initializes");
    let connection = Connection::open(&path).expect("db opens");
    connection
        .execute_batch(
            "
            insert into jobs (
              id,type,status,payload_json,result_json,requested_gpu,progress,stage,message,
              attempts,cancel_requested,created_at,updated_at,completed_at
            ) values (
              'old-fail','image_generate','completed','{}','{}','auto',1,'completed','',
              1,0,'2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z'
            );
            insert into generation_metrics(job_id,updated_at)
              values ('old-fail','2020-01-01T00:00:00Z'),
                     ('orphan','2020-01-01T00:00:00Z');
            create trigger fail_retention before delete on jobs
              when old.id = 'old-fail'
              begin select raise(abort, 'forced retention failure'); end;
            ",
        )
        .expect("failure fixture seeds");
    drop(connection);

    assert!(
        store.purge_terminal_jobs_older_than(90).is_err(),
        "trigger forces the final delete to fail"
    );
    let connection = Connection::open(&path).expect("db reopens");
    for (table, expected) in [
        ("jobs", 1_i64),
        ("generation_metrics", 2_i64),
        ("generation_metrics_history", 0_i64),
    ] {
        let actual: i64 = connection
            .query_row(&format!("select count(*) from {table}"), [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(actual, expected, "{table} must roll back atomically");
    }
}

#[test]
fn zero_retention_preserves_terminal_history() {
    let db = temp_db("retention-disabled");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().expect("store initializes");
    let connection = Connection::open(&path).expect("db opens");
    connection
        .execute(
            "insert into jobs (
               id,type,status,payload_json,result_json,requested_gpu,progress,stage,message,
               attempts,cancel_requested,created_at,updated_at,completed_at
             ) values ('old','image_generate','completed','{}','{}','auto',1,'completed','',1,0,
                       '2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z')",
            [],
        )
        .unwrap();
    drop(connection);
    assert_eq!(store.purge_terminal_jobs_older_than(0).unwrap(), 0);
    assert!(store.get_job("old").is_ok());
}

#[test]
fn generation_metrics_upsert_get_list_and_merge() {
    let store = store("gen-metrics");
    let job = store
        .create_job(image_job(object(json!({ "prompt": "mist over hills" }))))
        .expect("job creates");

    let metrics = GenerationMetrics {
        model: Some("qwen_image".to_owned()),
        quant_label: Some("q8".to_owned()),
        quant_bits: Some(8),
        sampler: Some("euler".to_owned()),
        scheduler: Some("karras".to_owned()),
        steps: Some(20),
        image_count: Some(4),
        guidance_scale: serde_json::Number::from_f64(4.0),
        use_pid: Some(false),
        width: Some(1024),
        height: Some(1024),
        seed: Some(42),
        loras: Some(vec!["style-a".to_owned()]),
        load_ms: Some(2100),
        sample_ms: Some(6400),
        decode_ms: Some(900),
        total_ms: Some(9400),
        peak_memory_bytes: Some(12_884_901_888),
        peak_memory_pct: serde_json::Number::from_f64(71.5),
        peak_gpu_load_pct: serde_json::Number::from_f64(88.0),
        backend: Some("mlx".to_owned()),
        ..Default::default()
    };
    store
        .upsert_generation_metrics(&job.id, &metrics)
        .expect("metrics upsert");

    let read = store
        .get_generation_metrics(&job.id)
        .expect("metrics read")
        .expect("metrics present");
    assert_eq!(read.model.as_deref(), Some("qwen_image"));
    assert_eq!(read.quant_label.as_deref(), Some("q8"));
    assert_eq!(read.steps, Some(20));
    assert_eq!(read.image_count, Some(4));
    assert_eq!(read.use_pid, Some(false));
    assert_eq!(read.seed, Some(42));
    assert_eq!(read.loras.as_deref(), Some(&["style-a".to_owned()][..]));
    assert_eq!(read.total_ms, Some(9400));
    assert_eq!(read.peak_memory_bytes, Some(12_884_901_888));
    assert_eq!(
        read.guidance_scale
            .as_ref()
            .and_then(serde_json::Number::as_f64),
        Some(4.0)
    );

    let rows = store
        .list_generation_metrics(None, None, None, 100)
        .expect("metrics list");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].job_id, job.id);
    assert_eq!(rows[0].job_type, JobType::ImageGenerate);
    assert_eq!(rows[0].metrics.model.as_deref(), Some("qwen_image"));

    // A partial second report (only total_ms) must merge, not wipe prior fields.
    let partial = GenerationMetrics {
        total_ms: Some(9100),
        ..Default::default()
    };
    store
        .upsert_generation_metrics(&job.id, &partial)
        .expect("metrics merge upsert");
    let merged = store
        .get_generation_metrics(&job.id)
        .expect("metrics reread")
        .expect("metrics still present");
    assert_eq!(merged.total_ms, Some(9100), "total_ms overwritten");
    assert_eq!(
        merged.model.as_deref(),
        Some("qwen_image"),
        "prior fields preserved on partial upsert"
    );

    // Filters narrow the aggregate feed.
    assert_eq!(
        store
            .list_generation_metrics(None, Some("qwen_image"), Some("q8"), 100)
            .expect("filtered list")
            .len(),
        1
    );
    assert!(store
        .list_generation_metrics(None, Some("no-such-model"), None, 100)
        .expect("empty filtered list")
        .is_empty());
}

/// Telemetry keeps the source codec and the execution representation as two separate columns
/// beside the request tier, and carries both through the retention sweep into the history mirror
/// (sc-21484, epic 11037).
///
/// The three are correlated but independent: `quantLabel` is the tier that was *requested*,
/// `sourceCodec` is what the file *stores*, and `executionRepresentation` is what this host
/// *materialized* it as. The failure this pins is a stats row that says `nvfp4` and leaves a reader
/// to assume the run executed NVFP4 natively when it took the dense BF16 fallback.
#[test]
fn veda_metrics_survive_partial_updates_retention_and_later_job_isolation() {
    let db = temp_db("veda-metrics");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().unwrap();
    let connection = Connection::open(&path).unwrap();
    for id in ["sparse-run", "dense-run", "later-run"] {
        connection.execute("insert into jobs (id,type,status,payload_json,created_at,updated_at,completed_at)
            values (?1,'video_generate','completed','{}','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z')", [id]).unwrap();
    }
    let sparse = json!({"effective":"sparse","kernel":"actual-native-kernel","plan":"trained",
        "planMatch":"nearest","totalAttentionFraction":0.4375});
    let dense = json!({"effective":"dense","totalAttentionFraction":1.0,"fallbackReason":"missing predictor"});
    for (id, outcome) in [("sparse-run", sparse.clone()), ("dense-run", dense.clone())] {
        store
            .upsert_generation_metrics(
                id,
                &GenerationMetrics {
                    veda_execution: Some(outcome.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
        store
            .upsert_generation_metrics(
                id,
                &GenerationMetrics {
                    total_ms: Some(1234),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            store
                .get_generation_metrics(id)
                .unwrap()
                .unwrap()
                .veda_execution,
            Some(outcome)
        );
    }
    store
        .upsert_generation_metrics("later-run", &GenerationMetrics::default())
        .unwrap();
    assert!(store
        .get_generation_metrics("later-run")
        .unwrap()
        .unwrap()
        .veda_execution
        .is_none());
    store
        .purge_terminal_jobs_completed_before("2021-01-01T00:00:00Z")
        .unwrap();
    let rows = store
        .list_generation_metrics(None, None, None, 100)
        .unwrap();
    assert_eq!(
        rows.iter()
            .find(|r| r.job_id == "sparse-run")
            .unwrap()
            .metrics
            .veda_execution,
        Some(sparse)
    );
    assert_eq!(
        rows.iter()
            .find(|r| r.job_id == "dense-run")
            .unwrap()
            .metrics
            .veda_execution,
        Some(dense)
    );
    assert!(rows
        .iter()
        .find(|r| r.job_id == "later-run")
        .unwrap()
        .metrics
        .veda_execution
        .is_none());
}

#[test]
fn generation_metrics_separate_source_codec_from_execution_representation() {
    let db = temp_db("gen-metrics-facts");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().expect("store initializes");

    let connection = Connection::open(&path).expect("db opens");
    connection
        .execute(
            "insert into jobs (
               id,type,status,payload_json,result_json,requested_gpu,progress,stage,message,
               attempts,cancel_requested,created_at,updated_at,completed_at
             ) values ('dense-run','image_generate','completed','{}','{}','auto',1,'completed','',
                       1,0,'2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z')",
            [],
        )
        .expect("terminal job seeds");
    drop(connection);

    // A pre-Blackwell / sm_100 / CPU host running an NVFP4-stored checkpoint: the tier the user
    // picked and the codec the file stores both say NVFP4, and the run was still dense.
    let dense = GenerationMetrics {
        model: Some("kreamania-v7".to_owned()),
        quant_label: Some("nvfp4".to_owned()),
        veda_execution: Some(
            json!({"effective":"dense","fallbackReason":"forced self-test failure","totalAttentionFraction":1.0}),
        ),
        source_codec: Some("nvfp4-v1".to_owned()),
        execution_representation: Some("dense-fallback".to_owned()),
        backend: Some("cuda".to_owned()),
        ..Default::default()
    };
    store
        .upsert_generation_metrics("dense-run", &dense)
        .expect("metrics upsert");

    let read = store
        .get_generation_metrics("dense-run")
        .expect("metrics read")
        .expect("metrics present");
    assert_eq!(read.quant_label.as_deref(), Some("nvfp4"));
    assert_eq!(read.source_codec.as_deref(), Some("nvfp4-v1"));
    assert_eq!(
        read.execution_representation.as_deref(),
        Some("dense-fallback"),
        "the source tier must not stand in for what actually ran"
    );
    assert_ne!(
        read.source_codec.as_deref(),
        read.quant_label.as_deref(),
        "the codec id and the tier are different vocabularies"
    );

    // The wire shape the web stats screen reads.
    let wire = serde_json::to_value(&read).expect("metrics serialize");
    assert_eq!(wire["sourceCodec"], json!("nvfp4-v1"));
    assert_eq!(wire["executionRepresentation"], json!("dense-fallback"));

    // A partial re-report must not wipe either fact.
    store
        .upsert_generation_metrics(
            "dense-run",
            &GenerationMetrics {
                total_ms: Some(1234),
                ..Default::default()
            },
        )
        .expect("partial upsert");
    let merged = store
        .get_generation_metrics("dense-run")
        .expect("metrics reread")
        .expect("still present");
    assert_eq!(merged.source_codec.as_deref(), Some("nvfp4-v1"));
    assert_eq!(
        merged.execution_representation.as_deref(),
        Some("dense-fallback")
    );

    // Retention materializes the row into the history mirror. The insert names every column on
    // both sides; a positional `select m.*` would have the same arity here and would silently
    // write the job's type into `source_codec`.
    store
        .purge_terminal_jobs_completed_before("2021-01-01T00:00:00Z")
        .expect("retention sweep");
    let historical = store
        .list_generation_metrics(None, None, None, 100)
        .expect("history queryable");
    let row = historical
        .iter()
        .find(|row| row.job_id == "dense-run")
        .expect("the purged run survives in Generation Stats");
    assert_eq!(row.job_type, JobType::ImageGenerate);
    assert_eq!(row.metrics.source_codec.as_deref(), Some("nvfp4-v1"));
    assert_eq!(
        row.metrics.execution_representation.as_deref(),
        Some("dense-fallback"),
        "the history mirror must carry the representation, not a shifted column"
    );
    assert_eq!(row.metrics.model.as_deref(), Some("kreamania-v7"));
    assert_eq!(row.metrics.total_ms, Some(1234));
    assert_eq!(
        row.metrics.veda_execution.as_ref().unwrap()["effective"],
        "dense"
    );
}

/// The same separation, on a database that EXISTED before the two columns did — the only shape in
/// which the physical column order of `generation_metrics_history` differs from the order the
/// history query produces (sc-21484 review).
///
/// The fresh-database test above cannot see this. `create table … as select` gives a fresh mirror
/// the same column order as `generation_metrics`, so a positional `select *` in
/// `list_generation_metrics` is accidentally correct there. On an upgraded database `ensure_column`
/// APPENDS `source_codec` and `execution_representation` after the `j_*` identity columns, while
/// the query's left branch produces them before `j_type`. Same arity, so nothing errors: every
/// history row would read back with `source_codec` holding `j_type`, `execution_representation`
/// holding `j_status`, and `j_type` holding whatever landed there — unparseable, so Generation
/// Stats breaks for every install that predates this change. Naming both branches' columns is what
/// this pins.
///
/// Driven at TWO ages of database (sc-11045 review). The older one predates `image_count` as well:
/// that column was back-filled onto `generation_metrics` by epic 10402 but never onto the history
/// mirror, while both pieces of named SQL reference it on that table BY NAME — so on an install
/// old enough to have a history table without it, every retention sweep and every Generation Stats
/// read failed outright with "no such column". A test that always seeds `image_count` cannot see
/// that; this one seeds a schema without it.
#[test]
fn generation_metrics_history_survives_a_pre_migration_schema() {
    for (label, with_image_count) in [
        ("gen-metrics-upgrade", true),
        ("gen-metrics-upgrade-pre-image-count", false),
    ] {
        generation_metrics_history_upgrade_case(label, with_image_count);
    }
}

/// One age of pre-migration database. `with_image_count: false` is the epic-10402-era shape.
///
/// Failing mutation (run): delete the `ensure_column(…, "generation_metrics_history",
/// "image_count", …)` call in `initialize`. The second case then fails on the retention sweep with
/// `no such column: image_count`.
fn generation_metrics_history_upgrade_case(label: &str, with_image_count: bool) {
    let db = temp_db(label);
    let path = db.path();

    // Build the schema as it shipped BEFORE sc-21484: `generation_metrics` without the two
    // columns, and a history mirror materialized from that older shape. Written by hand rather
    // than by an older `initialize()` because the point is the physical column ORDER, and only a
    // literal `create table` fixes it.
    let image_count_column = if with_image_count {
        "image_count integer,"
    } else {
        ""
    };
    let connection = Connection::open(&path).expect("db opens");
    connection
        .execute_batch(&format!(
            "
            create table generation_metrics (
              job_id text primary key,
              model text,
              quant_label text,
              quant_bits integer,
              sampler text,
              scheduler text,
              scheduler_shift real,
              steps integer,
              {image_count_column}
              guidance_scale real,
              true_cfg_scale real,
              guidance_method text,
              use_pid integer,
              pid_target text,
              width integer,
              height integer,
              seed integer,
              loras_json text,
              load_ms integer,
              sample_ms integer,
              decode_ms integer,
              total_ms integer,
              peak_memory_bytes integer,
              peak_memory_pct real,
              peak_gpu_load_pct real,
              backend text,
              updated_at text not null
            );
            create table generation_metrics_history as
              select m.*, 'x' as j_type, 'x' as j_status, 'x' as j_project_id, 'x' as j_created_at
                from generation_metrics m where 0;
            "
        ))
        .expect("pre-migration schema seeds");
    drop(connection);

    let store = JobsStore::new(path.clone());
    store.initialize().expect("store upgrades in place");

    // The upgrade must have put the two new columns AFTER the `j_*` ones — otherwise this test is
    // not exercising the shape it claims to.
    let connection = Connection::open(&path).expect("db reopens");
    let statement = connection
        .prepare("select * from generation_metrics_history")
        .expect("history is queryable");
    let columns: Vec<String> = statement.column_names().map(str::to_owned).collect();
    drop(statement);
    let index = |name: &str| {
        columns
            .iter()
            .position(|column| column == name)
            .unwrap_or_else(|| panic!("history is missing {name}: {columns:?}"))
    };
    assert!(
        index("source_codec") > index("j_created_at"),
        "an upgraded history mirror must have the new columns appended after the identity \
         columns, or this test proves nothing: {columns:?}"
    );
    // The older shape's `image_count` is back-filled too, and it lands in the appended block — the
    // exact position the named SQL is indifferent to and a positional one would not be.
    if !with_image_count {
        assert!(
            index("image_count") > index("j_created_at"),
            "{label}: an epic-10402-era mirror gets image_count appended: {columns:?}"
        );
    }

    connection
        .execute(
            "insert into jobs (
               id,type,status,payload_json,result_json,requested_gpu,progress,stage,message,
               attempts,cancel_requested,created_at,updated_at,completed_at
             ) values ('upgraded-run','image_generate','completed','{}','{}','auto',1,'completed',
                       '',1,0,'2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z')",
            [],
        )
        .expect("terminal job seeds");
    drop(connection);

    store
        .upsert_generation_metrics(
            "upgraded-run",
            &GenerationMetrics {
                model: Some("kreamania-v7".to_owned()),
                quant_label: Some("nvfp4".to_owned()),
                veda_execution: Some(json!({"effective":"dense","fallbackReason":"forced self-test failure","totalAttentionFraction":1.0})),
                source_codec: Some("nvfp4-v1".to_owned()),
                execution_representation: Some("dense-fallback".to_owned()),
                image_count: Some(3),
                total_ms: Some(4321),
                ..Default::default()
            },
        )
        .expect("metrics upsert");
    store
        .purge_terminal_jobs_completed_before("2021-01-01T00:00:00Z")
        .expect("retention sweep");

    let historical = store
        .list_generation_metrics(None, None, None, 100)
        .expect("history queryable through the union");
    let row = historical
        .iter()
        .find(|row| row.job_id == "upgraded-run")
        .expect("the purged run survives in Generation Stats");
    assert_eq!(
        row.metrics.source_codec.as_deref(),
        Some("nvfp4-v1"),
        "a positional union reads j_type here instead of the codec"
    );
    assert_eq!(
        row.metrics.execution_representation.as_deref(),
        Some("dense-fallback")
    );
    assert_eq!(
        row.job_type,
        JobType::ImageGenerate,
        "a positional union shifts j_type off the end and it stops parsing"
    );
    assert_eq!(row.metrics.model.as_deref(), Some("kreamania-v7"));
    assert_eq!(row.metrics.quant_label.as_deref(), Some("nvfp4"));
    assert_eq!(row.metrics.total_ms, Some(4321));
    assert_eq!(
        row.metrics.veda_execution.as_ref().unwrap()["effective"],
        "dense"
    );
    assert_eq!(
        row.metrics.veda_execution.as_ref().unwrap()["fallbackReason"],
        "forced self-test failure"
    );
    assert_eq!(
        row.metrics.image_count,
        Some(3),
        "{label}: the back-filled image_count carries through the sweep and the union"
    );

    // And the type filter — which reads `stats.j_type` — still finds it.
    assert_eq!(
        store
            .list_generation_metrics(Some("image_generate"), None, None, 100)
            .expect("filtered list")
            .len(),
        1
    );
}

/// A historical row records neither fact, and absence must stay absence — an unmeasured run is not
/// a dense run (sc-21484).
#[test]
fn generation_metrics_omit_both_facts_when_nothing_classified_or_measured() {
    let store = store("gen-metrics-absent");
    let job = store
        .create_job(image_job(object(json!({ "prompt": "p" }))))
        .expect("job creates");
    store
        .upsert_generation_metrics(
            &job.id,
            &GenerationMetrics {
                quant_label: Some("q8".to_owned()),
                ..Default::default()
            },
        )
        .expect("metrics upsert");

    let read = store
        .get_generation_metrics(&job.id)
        .expect("metrics read")
        .expect("present");
    assert_eq!(read.source_codec, None);
    assert_eq!(read.execution_representation, None);
    let wire = serde_json::to_value(&read).expect("serializes");
    assert!(
        wire.get("sourceCodec").is_none() && wire.get("executionRepresentation").is_none(),
        "an unclassified, unmeasured run omits both facts rather than defaulting them: {wire}"
    );
}

#[test]
fn job_lifecycle_create_claim_complete() {
    let store = store("lifecycle");
    register_image_worker(&store);

    let created = store
        .create_job(image_job(object(json!({ "prompt": "mist over hills" }))))
        .expect("job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    assert_eq!(claimed.id, created.id);
    assert_eq!(claimed.status, JobStatus::Preparing);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("gpu-0"));

    let completed = store
        .update_job_progress(
            &claimed.id,
            ProgressUpdate {
                status: JobStatus::Completed,
                stage: ProgressStage::Completed,
                progress: 1.0,
                message: "Done".to_owned(),
                error: None,
                result: Some(object(json!({ "assetIds": ["asset-1"] }))),
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id: Some("worker-1".to_owned()),
            },
        )
        .expect("progress updates");
    let worker = store.get_worker("worker-1").expect("worker loads");

    assert_eq!(completed.status, JobStatus::Completed);
    assert_eq!(completed.result, object(json!({ "assetIds": ["asset-1"] })));
    assert_eq!(worker.status, WorkerStatus::Idle);
    assert_eq!(worker.current_job_id, None);
}

#[test]
fn clear_terminal_jobs_soft_hides_from_queue_but_keeps_stats() {
    // sc-12231 / issue #1556: "Clear completed" drops every terminal job from the
    // operator's queue list + counts, WITHOUT deleting the rows — the Generation
    // Stats feed inner-joins metrics to jobs, so a hard delete would wipe history.
    let store = store("clear-terminal");
    register_image_worker(&store);

    // A completed run (with recorded generation metrics)...
    let completed = store
        .create_job(image_job(object(json!({ "prompt": "done" }))))
        .expect("job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim")
        .expect("claimed");
    assert_eq!(claimed.id, completed.id);
    store
        .update_job_progress(
            &completed.id,
            ProgressUpdate {
                status: JobStatus::Completed,
                stage: ProgressStage::Completed,
                progress: 1.0,
                message: "Done".to_owned(),
                error: None,
                result: Some(object(json!({ "assetIds": ["asset-1"] }))),
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id: Some("worker-1".to_owned()),
            },
        )
        .expect("completes");
    store
        .upsert_generation_metrics(
            &completed.id,
            &GenerationMetrics {
                model: Some("qwen_image".to_owned()),
                total_ms: Some(9400),
                ..Default::default()
            },
        )
        .expect("metrics upsert");

    // ...a canceled job (terminal)...
    let canceled = store
        .create_job(image_job(object(json!({ "prompt": "stop" }))))
        .expect("job creates");
    store.cancel_job(&canceled.id).expect("cancels");

    // ...and a still-queued job (active).
    let queued = store
        .create_job(image_job(object(json!({ "prompt": "wait" }))))
        .expect("job creates");

    // Before clearing, all three are listed.
    assert_eq!(store.list_jobs(None, None, 100).expect("list").len(), 3);

    let cleared = store
        .clear_terminal_jobs(None)
        .expect("clears terminal jobs");
    assert_eq!(
        cleared.len(),
        2,
        "completed + canceled cleared, queued kept"
    );
    assert!(cleared.contains(&completed.id));
    assert!(cleared.contains(&canceled.id));
    let requested = store
        .list_existing_jobs_by_ids(&[completed.id.clone(), canceled.id.clone(), queued.id.clone()])
        .expect("requested reconnect jobs load");
    assert_eq!(
        requested.iter().map(|job| &job.id).collect::<Vec<_>>(),
        vec![&queued.id],
        "targeted reconnect lookup must not compose soft-hidden rows with clear tombstones"
    );

    // The queue now lists only the still-queued job.
    let remaining = store.list_jobs(None, None, 100).expect("list after clear");
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, queued.id);

    // Status counts drop the cleared jobs.
    let summary = store.queue_summary().expect("summary");
    assert_eq!(*summary.counts.get(&JobStatus::Completed).unwrap_or(&0), 0);
    assert_eq!(*summary.counts.get(&JobStatus::Canceled).unwrap_or(&0), 0);
    assert_eq!(*summary.counts.get(&JobStatus::Queued).unwrap_or(&0), 1);

    // Generation Stats history survives: the completed run's metrics are kept
    // because the job row is soft-hidden, not deleted, so the join still matches.
    let metrics = store
        .list_generation_metrics(None, None, None, 100)
        .expect("metrics list");
    assert_eq!(metrics.len(), 1);
    assert_eq!(metrics[0].job_id, completed.id);

    // A second clear is a no-op — the already-cleared rows are not re-reported.
    assert!(store
        .clear_terminal_jobs(None)
        .expect("second clear")
        .is_empty());
}

#[test]
fn clear_terminal_jobs_scopes_to_one_project() {
    // sc-12231: the clear honors the queue's project filter — clearing one project
    // must never touch another project's completed items.
    let store = store("clear-terminal-scope");
    let job_in = |project: &str, prompt: &str| CreateJob {
        project_id: Some(project.to_owned()),
        ..image_job(object(json!({ "prompt": prompt })))
    };

    let a = store.create_job(job_in("project-a", "a")).expect("creates");
    store.cancel_job(&a.id).expect("cancels a");
    let b = store.create_job(job_in("project-b", "b")).expect("creates");
    store.cancel_job(&b.id).expect("cancels b");

    let cleared = store
        .clear_terminal_jobs(Some("project-a"))
        .expect("clears project-a");
    assert_eq!(cleared, vec![a.id.clone()]);

    // project-a's queue is empty; project-b's canceled job is untouched.
    assert!(store
        .list_jobs(Some("project-a"), None, 100)
        .expect("list a")
        .is_empty());
    let b_list = store
        .list_jobs(Some("project-b"), None, 100)
        .expect("list b");
    assert_eq!(b_list.len(), 1);
    assert_eq!(b_list[0].id, b.id);
}

#[test]
fn clear_job_soft_hides_a_single_terminal_job() {
    // sc-12231 / issue #1556: the per-card "×" clears one terminal job, leaving
    // its siblings in the queue and (like the bulk clear) keeping the row so
    // Generation Stats history survives.
    let store = store("clear-one");

    let canceled = store
        .create_job(image_job(object(json!({ "prompt": "stop" }))))
        .expect("job creates");
    store.cancel_job(&canceled.id).expect("cancels");
    let other_terminal = store
        .create_job(image_job(object(json!({ "prompt": "also done" }))))
        .expect("job creates");
    store.cancel_job(&other_terminal.id).expect("cancels other");
    let queued = store
        .create_job(image_job(object(json!({ "prompt": "wait" }))))
        .expect("job creates");

    let cleared = store.clear_job(&canceled.id).expect("clears one job");
    assert_eq!(cleared.id, canceled.id);
    assert_eq!(
        store
            .cleared_job_ids_by_ids(&[
                queued.id.clone(),
                canceled.id.clone(),
                other_terminal.id.clone(),
            ])
            .expect("clear tombstones read"),
        vec![canceled.id.clone()]
    );
    assert!(
        store
            .cleared_job_ids_by_ids(&[queued.id.clone(), other_terminal.id.clone()])
            .expect("unrelated tombstone query reads")
            .is_empty(),
        "clear reconciliation returns only requested cleared ids"
    );

    // Only the one job is gone; the other terminal job and the queued job remain.
    let remaining: Vec<String> = store
        .list_jobs(None, None, 100)
        .expect("list")
        .into_iter()
        .map(|job| job.id)
        .collect();
    assert!(!remaining.contains(&canceled.id));
    assert!(remaining.contains(&other_terminal.id));
    assert!(remaining.contains(&queued.id));

    // Idempotent: clearing an already-cleared job is a no-op success.
    assert_eq!(
        store.clear_job(&canceled.id).expect("second clear").id,
        canceled.id
    );
}

#[test]
fn clear_job_rejects_a_non_terminal_job() {
    // sc-12231: an active job can't be cleared — it would resurrect on the next
    // SSE tick and "clear" is for finished work. Rejected with InvalidStatus (400).
    let store = store("clear-active");
    let queued = store
        .create_job(image_job(object(json!({ "prompt": "wait" }))))
        .expect("job creates");

    let error = store
        .clear_job(&queued.id)
        .expect_err("non-terminal is rejected");
    assert!(matches!(error, JobsStoreError::InvalidStatus(_)));

    // The job is untouched — still listed in the queue.
    let listed = store.list_jobs(None, None, 100).expect("list");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, queued.id);
}

#[test]
fn reconnect_window_prioritizes_recently_updated_old_jobs() {
    let store = store("reconnect-updated-window");
    let old = store
        .create_job(image_job(Map::new()))
        .expect("old creates");
    let newer = store
        .create_job(image_job(Map::new()))
        .expect("newer creates");
    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update jobs set created_at = '2000-01-01T00:00:00Z', updated_at = '2000-01-01T00:00:00Z' where id = ?1",
            params![old.id],
        )
        .expect("old timestamps set");
    connection
        .execute(
            "update jobs set created_at = '2020-01-01T00:00:00Z', updated_at = '2020-01-01T00:00:00Z' where id = ?1",
            params![newer.id],
        )
        .expect("newer timestamps set");
    store.cancel_job(&old.id).expect("old job transitions now");

    assert_eq!(
        store
            .list_jobs_recently_updated(1)
            .expect("reconnect window reads")[0]
            .id,
        old.id,
        "an old job's missed terminal transition must stay in the bounded reconnect window"
    );
}

#[test]
fn cancel_pending_jobs_cancels_only_not_yet_started_jobs() {
    // sc-13448: "Cancel pending" flips every queued / pending_caption job straight to
    // terminal `canceled`, while leaving worker-owned (active) and already-terminal
    // jobs untouched.
    let store = store("cancel-pending-mix");
    register_image_worker(&store);

    // Two queued jobs and one pending_caption job — all "pending" (no worker owns
    // them). A claimed job (active/Preparing) and an already-canceled job round out
    // the mix to prove the scope boundary.
    let queued_a = store
        .create_job(image_job(object(json!({ "prompt": "wait a" }))))
        .expect("creates");
    let queued_b = store
        .create_job(image_job(object(json!({ "prompt": "wait b" }))))
        .expect("creates");
    let pending_caption = store
        .create_job(pending_caption_job(
            json!({ "prompt": "a fox", "model": "ideogram_4" }),
        ))
        .expect("creates");
    // Claim one job so it becomes worker-owned/active (Preparing).
    let active = store
        .claim_portable("worker-1")
        .expect("claim runs")
        .expect("claimed");
    assert_eq!(active.status, JobStatus::Preparing);
    // A job canceled ahead of time is already terminal.
    let already = store
        .create_job(image_job(object(json!({ "prompt": "stop" }))))
        .expect("creates");
    store.cancel_job(&already.id).expect("cancels");

    let canceled = store
        .cancel_pending_jobs(None)
        .expect("cancels pending jobs");
    let canceled_ids: Vec<String> = canceled.iter().map(|job| job.id.clone()).collect();

    // Exactly the two queued jobs + the pending_caption job were canceled — the
    // active job is NOT among them (claim consumed queued_a; queued_b + the
    // pending_caption remain pending).
    assert_eq!(canceled.len(), 2);
    assert!(canceled_ids.contains(&queued_b.id));
    assert!(canceled_ids.contains(&pending_caption.id));
    assert!(!canceled_ids.contains(&active.id));
    assert!(!canceled_ids.contains(&already.id));
    // Every returned snapshot is the real post-cancel terminal state.
    for job in &canceled {
        assert_eq!(job.status, JobStatus::Canceled);
        assert_eq!(job.stage, ProgressStage::Canceled);
        assert!(job.cancel_requested);
        assert!(job.canceled_at.is_some());
    }
    // queued_a was the one claimed into `active`.
    assert_eq!(active.id, queued_a.id);

    // The active job is untouched: still Preparing, no cancel requested.
    let active_after = store.get_job(&active.id).expect("active reload");
    assert_eq!(active_after.status, JobStatus::Preparing);
    assert!(!active_after.cancel_requested);

    // A second sweep is a no-op — nothing pending remains.
    assert!(store
        .cancel_pending_jobs(None)
        .expect("second sweep")
        .is_empty());
}

#[test]
fn cancel_pending_jobs_scopes_to_one_project() {
    // sc-13448: the bulk cancel honors the queue's project filter — cancelling one
    // project's pending jobs must never touch another project's queue.
    let store = store("cancel-pending-scope");
    let job_in = |project: &str, prompt: &str| CreateJob {
        project_id: Some(project.to_owned()),
        ..image_job(object(json!({ "prompt": prompt })))
    };

    let a = store.create_job(job_in("project-a", "a")).expect("creates");
    let b = store.create_job(job_in("project-b", "b")).expect("creates");

    let canceled = store
        .cancel_pending_jobs(Some("project-a"))
        .expect("cancels project-a");
    assert_eq!(canceled.len(), 1);
    assert_eq!(canceled[0].id, a.id);
    assert_eq!(canceled[0].status, JobStatus::Canceled);

    // project-b's queued job is untouched (still queued).
    let b_after = store.get_job(&b.id).expect("b reload");
    assert_eq!(b_after.status, JobStatus::Queued);
    assert!(!b_after.cancel_requested);
}

#[test]
fn cancel_pending_jobs_preserves_the_selected_newest_first_order() {
    let store = store("cancel-pending-order");
    let oldest = store
        .create_job(image_job(object(json!({ "prompt": "oldest" }))))
        .expect("oldest creates");
    let middle = store
        .create_job(image_job(object(json!({ "prompt": "middle" }))))
        .expect("middle creates");
    let newest = store
        .create_job(image_job(object(json!({ "prompt": "newest" }))))
        .expect("newest creates");
    let connection = Connection::open(store.db_path()).expect("db opens");
    for (job_id, created_at) in [
        (&oldest.id, "2026-01-01T00:00:00Z"),
        (&middle.id, "2026-01-02T00:00:00Z"),
        (&newest.id, "2026-01-03T00:00:00Z"),
    ] {
        connection
            .execute(
                "update jobs set created_at = ?2, updated_at = ?2 where id = ?1",
                params![job_id, created_at],
            )
            .expect("timestamps update");
    }
    drop(connection);

    let canceled_ids: Vec<String> = store
        .cancel_pending_jobs(None)
        .expect("pending jobs cancel")
        .into_iter()
        .map(|job| job.id)
        .collect();
    assert_eq!(canceled_ids, vec![newest.id, middle.id, oldest.id]);
}

#[test]
fn cancel_jobs_cancels_exactly_the_listed_jobs_in_one_pass() {
    // Image Studio's batch cancel: an explicit id list, mixing pending and worker-owned
    // jobs, cancels each one as `cancel_job` would and leaves every other job alone.
    let store = store("cancel-jobs-listed");
    register_image_worker(&store);
    let running = store
        .create_job(image_job(object(json!({ "prompt": "running" }))))
        .expect("creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim runs")
        .expect("claimed");
    assert_eq!(claimed.id, running.id);
    let queued = store
        .create_job(image_job(object(json!({ "prompt": "queued" }))))
        .expect("creates");
    let pending_caption = store
        .create_job(pending_caption_job(
            json!({ "prompt": "a fox", "model": "ideogram_4" }),
        ))
        .expect("creates");
    let finished = store
        .create_job(image_job(object(json!({ "prompt": "already" }))))
        .expect("creates");
    store.cancel_job(&finished.id).expect("cancels");
    let untouched = store
        .create_job(image_job(object(json!({ "prompt": "not in the batch" }))))
        .expect("creates");

    let listed = vec![
        queued.id.clone(),
        running.id.clone(),
        "missing-job".to_owned(),
        pending_caption.id.clone(),
        queued.id.clone(),
        finished.id.clone(),
    ];
    let jobs = store.cancel_jobs(&listed).expect("batch cancels");
    let ids: Vec<&str> = jobs.iter().map(|job| job.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            queued.id.as_str(),
            running.id.as_str(),
            pending_caption.id.as_str(),
            finished.id.as_str()
        ],
        "first-seen order, duplicates once, unknown ids skipped"
    );
    for job in [&jobs[0], &jobs[2]] {
        assert_eq!(job.status, JobStatus::Canceled, "{}", job.id);
        assert!(job.cancel_requested);
    }
    // The worker-owned job asks its worker to stop, exactly like the single route.
    assert_eq!(jobs[1].status, JobStatus::Preparing);
    assert!(jobs[1].cancel_requested);
    assert_eq!(jobs[3].status, JobStatus::Canceled);

    let untouched_after = store.get_job(&untouched.id).expect("reload");
    assert_eq!(untouched_after.status, JobStatus::Queued);
    assert!(!untouched_after.cancel_requested);
    assert!(store.cancel_jobs(&[]).expect("empty batch").is_empty());
}

/// An Ideogram auto-caption image job (sc-9120). Created NON-claimable in `pending_caption`.
fn pending_caption_job(payload: Value) -> CreateJob {
    CreateJob {
        initial_status: Some(JobStatus::PendingCaption),
        ..image_job(object(payload))
    }
}

/// A `prompt_refine` magic-prompt job, mirroring what the API's caption watcher enqueues.
fn magic_prompt_job(prompt: &str, aspect_ratio: &str) -> CreateJob {
    CreateJob {
        job_type: JobType::PromptRefine,
        project_id: None,
        project_name: None,
        payload: object(json!({
            "task": "magic_prompt",
            "prompt": prompt,
            "aspectRatio": aspect_ratio,
        })),
        requested_gpu: "auto".to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

/// sc-9120: a job created in `pending_caption` is persisted with that status/stage and is NOT
/// claimable by a worker (the claim SELECT is hard `where status='queued'`), so the caption can be
/// produced async without a worker ever seeing the un-rewritten prompt.
#[test]
fn pending_caption_job_is_not_claimable() {
    let store = store("pending-caption-not-claimable");
    register_image_worker(&store);
    let created = store
        .create_job(pending_caption_job(
            json!({ "prompt": "a fox", "model": "ideogram_4" }),
        ))
        .expect("job creates");
    assert_eq!(created.status, JobStatus::PendingCaption);
    assert_eq!(created.stage, ProgressStage::PendingCaption);

    // A worker must not be able to claim it while it is pending.
    assert!(
        store
            .claim_portable("worker-1")
            .expect("claim runs")
            .is_none(),
        "a pending_caption job must never be claimed"
    );

    // It still counts as an in-flight (non-terminal) job in the queue summary.
    let summary = store.queue_summary().expect("summary");
    assert_eq!(
        summary.counts.get(&JobStatus::PendingCaption).copied(),
        Some(1)
    );
    assert!(summary.active_jobs.iter().any(|job| job.id == created.id));
}

/// sc-9120: promoting with a rewritten payload flips the job to `queued` (claimable) and replaces the
/// stored prompt with the rich caption; the worker then claims it normally.
#[test]
fn promote_pending_caption_rewrites_prompt_and_queues() {
    let store = store("promote-caption-rewrite");
    register_image_worker(&store);
    let created = store
        .create_job(pending_caption_job(
            json!({ "prompt": "a fox", "model": "ideogram_4" }),
        ))
        .expect("job creates");

    let mut new_payload = created.payload.clone();
    new_payload.insert(
        "prompt".to_owned(),
        Value::String(r#"{"compositional_deconstruction": {}}"#.to_owned()),
    );
    let promotion = store
        .promote_pending_caption_job(&created.id, Some(new_payload))
        .expect("promotes");
    assert!(promotion.promoted, "the pending job should be promoted");
    assert_eq!(promotion.job.status, JobStatus::Queued);
    assert_eq!(
        promotion.job.payload.get("prompt").and_then(Value::as_str),
        Some(r#"{"compositional_deconstruction": {}}"#)
    );

    // Now claimable.
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim runs")
        .expect("promoted job is claimable");
    assert_eq!(claimed.id, created.id);
}

/// sc-9120: promoting with `None` (expansion unavailable/timeout) degrades to `queued` with the
/// ORIGINAL prompt untouched — never leaving a stranded pending_caption row.
#[test]
fn promote_pending_caption_degrades_to_original_prompt() {
    let store = store("promote-caption-degrade");
    let created = store
        .create_job(pending_caption_job(
            json!({ "prompt": "a fox", "model": "ideogram_4" }),
        ))
        .expect("job creates");
    let promotion = store
        .promote_pending_caption_job(&created.id, None)
        .expect("promotes");
    assert!(promotion.promoted);
    assert_eq!(promotion.job.status, JobStatus::Queued);
    assert_eq!(
        promotion.job.payload.get("prompt").and_then(Value::as_str),
        Some("a fox"),
        "the original prompt must be preserved on degrade"
    );
}

/// sc-9120: the promotion is race-free — a job that was canceled while its caption was expanding is
/// NOT resurrected. The guarded UPDATE (`where status='pending_caption'`) matches nothing, so the
/// promotion reports `promoted = false` and the job stays canceled.
#[test]
fn promote_pending_caption_does_not_resurrect_a_canceled_job() {
    let store = store("promote-caption-canceled");
    let created = store
        .create_job(pending_caption_job(
            json!({ "prompt": "a fox", "model": "ideogram_4" }),
        ))
        .expect("job creates");
    // A pending_caption job cancels immediately (no worker to acknowledge), like `queued`.
    let canceled = store.cancel_job(&created.id).expect("cancels");
    assert_eq!(canceled.status, JobStatus::Canceled);

    let promotion = store
        .promote_pending_caption_job(&created.id, None)
        .expect("promotion runs");
    assert!(
        !promotion.promoted,
        "a canceled job must not be promoted back to queued"
    );
    assert_eq!(
        promotion.job.status,
        JobStatus::Canceled,
        "the job must stay canceled"
    );
}

/// sc-9120: a mid-flight API restart loses the caption watcher, so the startup recovery must flip any
/// stranded `pending_caption` row to `queued` (degraded to the original prompt) rather than stranding
/// it un-claimable. Unowned active jobs still go to `interrupted`; a `queued` job is left alone.
#[test]
fn startup_recovers_stranded_pending_caption_to_queued() {
    let store = store("startup-recover-pending");
    register_image_worker(&store);
    let pending = store
        .create_job(pending_caption_job(
            json!({ "prompt": "a fox", "model": "ideogram_4" }),
        ))
        .expect("pending job creates");
    // A separate API-owned job taken into an ACTIVE status: it must be INTERRUPTED, not degraded —
    // proving pending-caption recovery remains distinct from the active-job interrupt sweep.
    let active = store
        .create_job(image_job(object(json!({ "prompt": "active" }))))
        .expect("active job creates");
    Connection::open(store.db_path())
        .expect("db opens")
        .execute(
            "update jobs set status = 'preparing', stage = 'preparing' where id = ?1",
            params![active.id],
        )
        .expect("API-owned active fixture updates");

    store
        .mark_interrupted_on_startup()
        .expect("startup recovery runs");

    let recovered = store.get_job(&pending.id).expect("pending job loads");
    assert_eq!(
        recovered.status,
        JobStatus::Queued,
        "a stranded pending_caption job must be recovered to queued"
    );
    assert_eq!(
        recovered.payload.get("prompt").and_then(Value::as_str),
        Some("a fox"),
        "recovery keeps the original prompt"
    );
    // The active job is interrupted by the same sweep.
    assert_eq!(
        store.get_job(&active.id).expect("active loads").status,
        JobStatus::Interrupted
    );
}

/// sc-9120: a repeated auto-caption (an impatient client re-POSTing the same image job) reuses an
/// in-flight refine job instead of stacking a fresh one; a terminal refine job is never reused.
#[test]
fn find_reusable_prompt_refine_matches_in_flight_only() {
    let store = store("reuse-refine-job");
    let created = store
        .create_job(magic_prompt_job("a fox on a beach", "16:9"))
        .expect("refine job creates");

    // An in-flight refine job with the same prompt+aspect is reused.
    let found = store
        .find_reusable_prompt_refine_job("a fox on a beach", "16:9")
        .expect("query runs")
        .expect("an in-flight refine job matches");
    assert_eq!(found.id, created.id);

    // A different prompt or aspect does not match.
    assert!(store
        .find_reusable_prompt_refine_job("a different scene", "16:9")
        .expect("query runs")
        .is_none());
    assert!(store
        .find_reusable_prompt_refine_job("a fox on a beach", "1:1")
        .expect("query runs")
        .is_none());

    // Once the refine job reaches a terminal state it is no longer reusable.
    store.cancel_job(&created.id).expect("cancels");
    assert!(store
        .find_reusable_prompt_refine_job("a fox on a beach", "16:9")
        .expect("query runs")
        .is_none());
}

/// sc-9120: a job can only be born `queued` or `pending_caption`; any other initial status is a
/// programmer error and is rejected rather than creating a job mid-lifecycle.
#[test]
fn create_job_rejects_illegal_initial_status() {
    let store = store("illegal-initial-status");
    let error = store
        .create_job(CreateJob {
            initial_status: Some(JobStatus::Running),
            ..image_job(object(json!({ "prompt": "a fox" })))
        })
        .expect_err("running is not a legal initial status");
    assert!(matches!(error, JobsStoreError::InvalidInitialStatus(_)));
}

/// sc-2086 — successive progress reports must ratchet the per-job peak GPU
/// stats up only, so a stale low sample later in the run can't clobber the
/// max. Also covers clamp-to-100 and the None-passthrough case for status-only
/// updates.
#[test]
fn progress_keeps_running_max_for_peak_gpu_meters() {
    let store = store("peak-gpu-meters");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(object(json!({ "prompt": "p" }))))
        .expect("job creates");
    store.claim_portable("worker-1").expect("claim ok");

    fn progress(memory: Option<f64>, load: Option<f64>) -> ProgressUpdate {
        ProgressUpdate {
            status: JobStatus::Running,
            stage: ProgressStage::Running,
            progress: 0.5,
            message: "running".to_owned(),
            error: None,
            result: None,
            eta_seconds: None,
            peak_gpu_memory_pct: memory,
            peak_gpu_load_pct: load,
            backend: None,
            worker_id: Some("worker-1".to_owned()),
        }
    }

    let job = store
        .update_job_progress(&created.id, progress(Some(40.0), Some(60.0)))
        .expect("first sample");
    assert_eq!(
        job.peak_gpu_memory_pct.as_ref().and_then(|n| n.as_f64()),
        Some(40.0)
    );
    assert_eq!(
        job.peak_gpu_load_pct.as_ref().and_then(|n| n.as_f64()),
        Some(60.0)
    );

    // Higher samples ratchet up.
    let job = store
        .update_job_progress(&created.id, progress(Some(72.5), Some(85.0)))
        .expect("higher sample");
    assert_eq!(
        job.peak_gpu_memory_pct.as_ref().and_then(|n| n.as_f64()),
        Some(72.5)
    );
    assert_eq!(
        job.peak_gpu_load_pct.as_ref().and_then(|n| n.as_f64()),
        Some(85.0)
    );

    // Lower samples are ignored — peak stays at the previous max.
    let job = store
        .update_job_progress(&created.id, progress(Some(20.0), Some(10.0)))
        .expect("lower sample");
    assert_eq!(
        job.peak_gpu_memory_pct.as_ref().and_then(|n| n.as_f64()),
        Some(72.5)
    );
    assert_eq!(
        job.peak_gpu_load_pct.as_ref().and_then(|n| n.as_f64()),
        Some(85.0)
    );

    // None passes through (status-only update) and leaves peaks untouched.
    let job = store
        .update_job_progress(&created.id, progress(None, None))
        .expect("status-only update");
    assert_eq!(
        job.peak_gpu_memory_pct.as_ref().and_then(|n| n.as_f64()),
        Some(72.5)
    );
    assert_eq!(
        job.peak_gpu_load_pct.as_ref().and_then(|n| n.as_f64()),
        Some(85.0)
    );

    // Over-100 samples (rare but possible from buggy backends) clamp.
    let job = store
        .update_job_progress(&created.id, progress(Some(120.0), Some(150.0)))
        .expect("clamped sample");
    assert_eq!(
        job.peak_gpu_memory_pct.as_ref().and_then(|n| n.as_f64()),
        Some(100.0)
    );
    assert_eq!(
        job.peak_gpu_load_pct.as_ref().and_then(|n| n.as_f64()),
        Some(100.0)
    );
}

/// A job whose every progress update omits the peak fields (e.g. a CPU-only
/// utility worker, or a path where gpu_utilization() returned nothing) must
/// keep peak_gpu_memory_pct / peak_gpu_load_pct NULL across the whole
/// lifecycle — otherwise the snapshot diverges from a job that ran on a
/// peerless backend, breaking parity (sc-2086 fix-forward).
#[test]
fn progress_leaves_peaks_null_when_no_samples_arrive() {
    let store = store("peak-null-no-samples");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(object(json!({ "prompt": "p" }))))
        .expect("job creates");
    store.claim_portable("worker-1").expect("claim ok");

    let progress_no_peaks = ProgressUpdate {
        status: JobStatus::Running,
        stage: ProgressStage::Running,
        progress: 0.5,
        message: "running".to_owned(),
        error: None,
        result: None,
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: None,
        worker_id: Some("worker-1".to_owned()),
    };
    for _ in 0..3 {
        store
            .update_job_progress(&created.id, progress_no_peaks.clone())
            .expect("progress update");
    }
    let final_job = store.get_job(&created.id).expect("loads");
    assert!(final_job.peak_gpu_memory_pct.is_none());
    assert!(final_job.peak_gpu_load_pct.is_none());
}

/// sc-2087 — server-side job-title derivation populates the JobSnapshot.title
/// field per the design spec table. Front-end falls back to its own derivation
/// only when this is None, so the queue never displays a raw job id.
#[test]
fn job_snapshot_title_is_derived_from_payload() {
    let store = store("title-derivation");
    register_image_worker(&store);

    fn create(store: &JobsStore, job_type: JobType, payload: Value) -> String {
        store
            .create_job(CreateJob {
                job_type,
                project_id: Some("p".to_owned()),
                project_name: Some("P".to_owned()),
                payload: object(payload),
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            })
            .expect("job creates")
            .id
    }

    let image_id = create(
        &store,
        JobType::ImageGenerate,
        json!({ "prompt": "a sunset over the mountains" }),
    );
    let lora_train_id = create(
        &store,
        JobType::LoraTrain,
        json!({ "loraName": "kelsie-v3" }),
    );
    let caption_id = create(
        &store,
        JobType::TrainingCaption,
        json!({ "datasetName": "kelsie-set" }),
    );
    let video_id = create(
        &store,
        JobType::VideoGenerate,
        json!({ "prompt": "slow push-in on a foggy lighthouse" }),
    );
    let character_id_job = create(
        &store,
        JobType::ImageGenerate,
        json!({ "prompt": "ignored", "characterId": "char-1", "characterName": "Aria" }),
    );
    let lora_import_id = create(
        &store,
        JobType::LoraImport,
        json!({ "loraName": "detail_lora" }),
    );
    let model_download_id = create(
        &store,
        JobType::ModelDownload,
        json!({ "modelName": "Z-Image Turbo" }),
    );
    let prompt_refine_id = create(
        &store,
        JobType::PromptRefine,
        json!({ "prompt": "make it better please" }),
    );
    let unnamed_lora_id = create(&store, JobType::LoraTrain, json!({}));
    let person_detect_id = create(&store, JobType::PersonDetect, json!({}));

    let title = |id: &str| store.get_job(id).expect("loads").title.clone();
    assert_eq!(
        title(&image_id).as_deref(),
        Some("Generate Image — a sunset over the mountains"),
    );
    assert_eq!(
        title(&lora_train_id).as_deref(),
        Some("Training Run — kelsie-v3"),
    );
    assert_eq!(
        title(&caption_id).as_deref(),
        Some("Dataset Captioning — kelsie-set"),
    );
    assert_eq!(
        title(&video_id).as_deref(),
        Some("Generate Video — slow push-in on a foggy lighthouse"),
    );
    assert_eq!(
        title(&character_id_job).as_deref(),
        Some("Character Turnaround — Aria"),
    );
    assert_eq!(
        title(&lora_import_id).as_deref(),
        Some("LoRA Import — detail_lora"),
    );
    assert_eq!(
        title(&model_download_id).as_deref(),
        Some("Model Import — Z-Image Turbo"),
    );
    assert_eq!(
        title(&prompt_refine_id).as_deref(),
        Some("Prompt Refine — make it better please"),
    );
    assert_eq!(
        title(&unnamed_lora_id).as_deref(),
        Some("Training Run — (unnamed LoRA)"),
    );
    // person_detect (and other types without a meaningful subject) intentionally
    // return None so the frontend can fall back to its own derivation.
    assert_eq!(title(&person_detect_id), None);
}

/// Long image-generation prompts are truncated on a word boundary with an
/// ellipsis so the title doesn't blow out the queue row.
#[test]
fn job_snapshot_title_truncates_long_prompts() {
    let store = store("title-truncation");
    register_image_worker(&store);
    // 100 chars of "a " repeating, well over the 80-char cap.
    let long_prompt = "a ".repeat(60);
    let id = store
        .create_job(CreateJob {
            job_type: JobType::ImageGenerate,
            project_id: Some("p".to_owned()),
            project_name: Some("P".to_owned()),
            payload: object(json!({ "prompt": long_prompt })),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("job creates")
        .id;
    let title = store.get_job(&id).expect("loads").title.unwrap();
    assert!(title.starts_with("Generate Image — "));
    assert!(
        title.ends_with("…"),
        "title should end with ellipsis: {title}"
    );
    assert!(title.len() < 110, "title should be short: {title}");
}

#[test]
fn non_gpu_jobs_can_claim_while_gpu_is_busy() {
    let store = store("non-gpu-claim");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
                WorkerCapability::ModelDownload,
            ],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");

    let gpu_job = store
        .create_job(image_job(Map::new()))
        .expect("gpu job creates");
    let download_job = store
        .create_job(CreateJob {
            job_type: JobType::ModelDownload,
            project_id: None,
            project_name: None,
            payload: object(json!({ "repo": "owner/model" })),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("download job creates");

    assert_eq!(
        store
            .claim_portable("worker-1")
            .expect("first claim succeeds")
            .expect("first job")
            .id,
        gpu_job.id
    );
    let second = store
        .claim_portable("worker-1")
        .expect("second claim succeeds")
        .expect("second job");
    assert_eq!(second.id, download_job.id);
    assert_eq!(second.assigned_gpu.as_deref(), Some("cpu"));
}

#[test]
fn model_convert_can_claim_while_gpu_is_busy() {
    // sc-1629: model_convert is declared non-GPU (NON_GPU_JOB_TYPES) and the
    // worker/UI treat it that way, but the dispatch SQL used to omit it from its
    // non-GPU lists — so a queued model_convert would be gated behind GPU work.
    // It must claim on the CPU lane even while a GPU job is active on the worker.
    let store = store("model-convert-claim");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
                WorkerCapability::ModelConvert,
            ],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");

    let gpu_job = store
        .create_job(image_job(Map::new()))
        .expect("gpu job creates");
    let convert_job = store
        .create_job(CreateJob {
            job_type: JobType::ModelConvert,
            project_id: None,
            project_name: None,
            payload: object(json!({ "model": "owner/model" })),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("convert job creates");

    // First claim takes the GPU job; it is now active on gpu-0.
    assert_eq!(
        store
            .claim_portable("worker-1")
            .expect("first claim succeeds")
            .expect("first job")
            .id,
        gpu_job.id
    );
    // With a GPU job active only non-GPU work is claimable; model_convert must
    // still claim and land on the CPU lane.
    let second = store
        .claim_portable("worker-1")
        .expect("second claim succeeds")
        .expect("second job");
    assert_eq!(second.id, convert_job.id);
    assert_eq!(second.assigned_gpu.as_deref(), Some("cpu"));
}

#[test]
fn claim_skips_jobs_not_supported_by_worker_capabilities() {
    let store = store("capabilities");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![WorkerCapability::ModelDownload],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    store
        .create_job(image_job(Map::new()))
        .expect("gpu job creates");
    let download_job = store
        .create_job(CreateJob {
            job_type: JobType::ModelDownload,
            project_id: None,
            project_name: None,
            payload: object(json!({ "repo": "owner/model" })),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("download job creates");

    assert_eq!(
        store
            .claim_portable("worker-1")
            .expect("claim succeeds")
            .expect("job claimed")
            .id,
        download_job.id
    );
}

#[test]
fn claim_finds_compatible_job_behind_large_incompatible_prefix() {
    // sc-1630: a worker must still claim a compatible job even when far more than the
    // old 50-row query cap of incompatible jobs precede it in the queue — otherwise a
    // specialized/utility worker sits idle behind a long incompatible prefix.
    let store = store("starvation");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "downloader".to_owned(),
            // The shipped utility lane: a CPU worker on the portable protocol.
            gpu_id: "cpu".to_owned(),
            gpu_name: None,
            capabilities: vec![WorkerCapability::ModelDownload],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");

    // 60 image jobs the worker cannot run (no ImageGenerate capability), enqueued first
    // so they fill the front of the created_at ordering (well past the old limit 50).
    for index in 0..60 {
        let prompt = format!("incompatible {index}");
        store
            .create_job(image_job(object(json!({ "prompt": prompt }))))
            .expect("incompatible job creates");
    }
    let download_job = store
        .create_job(CreateJob {
            job_type: JobType::ModelDownload,
            project_id: None,
            project_name: None,
            payload: object(json!({ "repo": "owner/model" })),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("download job creates");

    let claimed = store
        .claim_portable("downloader")
        .expect("claim succeeds")
        .expect("compatible job claimed despite the incompatible prefix");
    assert_eq!(claimed.id, download_job.id);
    let hydration = store.last_claim_hydration();
    assert_eq!(
        hydration.candidate_rows_scanned, 61,
        "every durable header is scanned so the compatible tail cannot starve"
    );
    assert_eq!(
        hydration.routing_snapshots_hydrated, 1,
        "the 60 incompatible image rows must not hydrate payload/result JSON"
    );
    assert_eq!(
        hydration.claimed_snapshot_hydrated, 1,
        "only the selected row is reloaded after assignment"
    );
}

#[test]
fn claim_hydrates_one_snapshot_behind_same_type_dynamic_incompatibilities() {
    let store = store("same-type-routing-prefix");
    register_candle_worker(&store, "worker-candle");

    // Every prefix row advertises the same ImageGenerate type/capability as the
    // tail. Only payload policy distinguishes them: unsupported model, reserved
    // mode, unpublished packed tier, and unsupported adapter composition.
    for index in 0..80 {
        let payload = match index % 4 {
            0 => json!({ "model": "pulid_flux_dev", "prompt": "unsupported model" }),
            1 => json!({
                "model": "flux2_dev",
                "mode": "style_variations",
                "prompt": "unsupported mode"
            }),
            2 => json!({
                "model": "flux_schnell",
                "prompt": "unsupported tier",
                "advanced": { "mlxQuantize": 6 }
            }),
            _ => json!({
                "model": "boogu_image",
                "prompt": "unsupported adapter",
                "loras": [{ "id": "style", "scale": 0.8 }]
            }),
        };
        store
            .create_job(image_job(object(payload)))
            .expect("same-type incompatible job creates");
    }
    let compatible = store
        .create_job(image_job(object(json!({
            "model": "z_image_turbo",
            "prompt": "compatible tail"
        }))))
        .expect("compatible job creates");

    let claimed = store
        .claim_portable("worker-candle")
        .expect("claim succeeds")
        .expect("compatible tail claims");
    assert_eq!(claimed.id, compatible.id);
    assert_eq!(
        store.last_claim_hydration(),
        sceneworks_core::jobs_store::ClaimHydrationStats {
            candidate_rows_scanned: 81,
            routing_snapshots_hydrated: 1,
            claimed_snapshot_hydrated: 1,
        },
        "same-type model/mode/tier/adapter rejections stay header-only"
    );
}

#[test]
fn same_rank_warm_model_selection_hydrates_only_the_winner() {
    let store = store("same-rank-warm-model-headers");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: vec!["z_image_turbo".to_owned()],
            utilization: None,
        })
        .expect("worker registers");

    for index in 0..80 {
        store
            .create_job(image_job(object(json!({
                "model": format!("cold-model-{index}"),
                "prompt": "cold peer"
            }))))
            .expect("cold compatible peer creates");
    }
    let warm = store
        .create_job(image_job(object(json!({
            "model": "z_image_turbo",
            "prompt": "warm compatible tail"
        }))))
        .expect("warm job creates");

    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("warm job claims");
    assert_eq!(claimed.id, warm.id);
    let hydration = store.last_claim_hydration();
    assert_eq!(hydration.candidate_rows_scanned, 81);
    assert_eq!(hydration.routing_snapshots_hydrated, 1);
    assert_eq!(hydration.claimed_snapshot_hydrated, 1);
}

#[test]
fn direct_payload_sql_fails_closed_until_initialize_backfills_facts() {
    let store = store("direct-payload-stales-claim-facts");
    register_candle_worker(&store, "worker-candle");
    let job = store
        .create_admitted_job(image_job(object(json!({
            "model": "z_image_turbo",
            "prompt": "original"
        }))))
        .expect("job creates");

    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update jobs set payload_json = ?1 where id = ?2",
            params![
                json!({ "model": "z_image_turbo", "prompt": "out-of-band" }).to_string(),
                job.id
            ],
        )
        .expect("direct payload edit writes");
    drop(connection);

    assert!(matches!(
        store.claim_portable("worker-candle"),
        Err(JobsStoreError::StaleClaimRoutingFacts { ref job_id, .. }) if job_id == &job.id
    ));
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued,
        "stale facts must never claim or skip the row silently"
    );

    store
        .initialize()
        .expect("initialize backfills current facts");
    assert_eq!(
        store
            .claim_portable("worker-candle")
            .expect("claim succeeds after backfill")
            .expect("job claims")
            .id,
        job.id
    );
}

#[test]
fn selected_snapshot_rejects_corrupt_current_version_projection() {
    let store = store("corrupt-current-claim-facts");
    register_candle_worker(&store, "worker-candle");
    let job = store
        .create_admitted_job(image_job(object(json!({
            "model": "pulid_flux_dev",
            "prompt": "not candle compatible"
        }))))
        .expect("job creates");

    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update jobs set claim_candle_eligible = 1 where id = ?1",
            params![job.id],
        )
        .expect("projection corruption writes");
    drop(connection);

    assert!(matches!(
        store.claim_portable("worker-candle"),
        Err(JobsStoreError::ClaimRoutingFactsMismatch { ref job_id, .. }) if job_id == &job.id
    ));
    assert_eq!(store.last_claim_hydration().routing_snapshots_hydrated, 1);
    assert_eq!(store.last_claim_hydration().claimed_snapshot_hydrated, 0);
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn pending_caption_payload_rewrite_refreshes_claim_facts_atomically() {
    let store = store("caption-payload-refreshes-claim-facts");
    register_candle_worker(&store, "worker-candle");
    let job = store
        .create_job(CreateJob {
            initial_status: Some(JobStatus::PendingCaption),
            ..image_job(object(json!({
                "model": "pulid_flux_dev",
                "prompt": "before caption"
            })))
        })
        .expect("pending job creates");

    let promotion = store
        .promote_pending_caption_job(
            &job.id,
            Some(object(json!({
                "model": "z_image_turbo",
                "prompt": "after caption"
            }))),
        )
        .expect("promotion succeeds");
    assert!(promotion.promoted);
    let connection = Connection::open(store.db_path()).expect("db opens");
    let (eligible, payload_revision, facts_payload_revision): (i64, i64, i64) = connection
        .query_row(
            "select claim_candle_eligible, payload_revision, claim_payload_revision
               from jobs where id = ?1",
            params![job.id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .expect("facts read");
    assert_eq!(eligible, 1);
    assert_eq!(payload_revision, facts_payload_revision);
    drop(connection);

    assert_eq!(
        store
            .claim_portable("worker-candle")
            .expect("claim succeeds")
            .expect("rewritten job claims")
            .id,
        job.id
    );
}

#[test]
fn real_lora_train_requires_execute_capability() {
    let store = store("lora-train-execute-routing");
    // A GPU worker that can validate dry-run plans but lacks the inference backend
    // advertises lora_train but not lora_train_execute. Both workers are the shipped candle
    // lane, so the real (model-backed) run reaches the execute gate through the bound claim.
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "dry-only".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: with_candle(vec![WorkerCapability::Gpu, WorkerCapability::LoraTrain]),
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    let real = store
        .create_job(trainable_lora_train_job(false))
        .expect("real training job creates");

    // The dry-run-only worker must not claim the real job; it stays queued for a
    // backend-capable worker instead of being claimed and failed.
    assert!(store
        .claim_portable("dry-only")
        .expect("claim succeeds")
        .is_none());

    store
        .register_portable_worker(RegisterWorker {
            worker_id: "trainer".to_owned(),
            gpu_id: "gpu-1".to_owned(),
            gpu_name: None,
            capabilities: with_candle(vec![
                WorkerCapability::Gpu,
                WorkerCapability::LoraTrain,
                WorkerCapability::LoraTrainExecute,
            ]),
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    assert_eq!(
        store
            .claim_portable("trainer")
            .expect("claim succeeds")
            .expect("job claimed")
            .id,
        real.id
    );
}

#[test]
fn dry_run_lora_train_does_not_require_execute_capability() {
    let store = store("lora-train-dry-routing");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "dry-only".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![WorkerCapability::Gpu, WorkerCapability::LoraTrain],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    let dry = store
        .create_job(lora_train_job("auto", true))
        .expect("dry-run training job creates");

    assert_eq!(
        store
            .claim_portable("dry-only")
            .expect("claim succeeds")
            .expect("job claimed")
            .id,
        dry.id
    );
}

#[test]
fn training_progress_stages_persist_under_running_and_reject_unknown_status() {
    let store = store("training-progress-stages");
    register_gpu_worker(&store, "trainer", "gpu-0", with_candle(training_caps()));
    let job = store
        .create_job(trainable_lora_train_job(false))
        .expect("training job creates");
    assert_eq!(
        store
            .claim_portable("trainer")
            .expect("claim succeeds")
            .expect("training job is claimable")
            .id,
        job.id
    );

    // The trainer reports caching/training/checkpointing stages under the running
    // status; all must be accepted and persisted, not rejected as invalid.
    for (stage, label) in [
        (ProgressStage::CachingLatents, "caching_latents"),
        (ProgressStage::Training, "training"),
        (ProgressStage::Checkpointing, "checkpointing"),
    ] {
        let updated = store
            .update_job_progress(
                &job.id,
                ProgressUpdate {
                    status: JobStatus::Running,
                    stage,
                    progress: 0.5,
                    message: "training".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("trainer".to_owned()),
                },
            )
            .expect("running status with a training stage is accepted");
        assert_eq!(updated.status, JobStatus::Running);
        assert_eq!(updated.stage.as_str(), label);
    }

    // A non-contract status like "caching" (an earlier kernel bug) must be rejected
    // rather than silently persisted.
    let error = store
        .update_job_progress(
            &job.id,
            ProgressUpdate {
                status: JobStatus::Unknown("caching".to_owned()),
                stage: ProgressStage::CachingLatents,
                progress: 0.5,
                message: "caching".to_owned(),
                error: None,
                result: None,
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id: Some("trainer".to_owned()),
            },
        )
        .expect_err("an unknown status is rejected");
    assert!(matches!(error, JobsStoreError::InvalidStatus(_)));
}

#[test]
fn training_progress_merges_latest_sample_batches_into_history() {
    let store = store("training-sample-history");
    register_gpu_worker(&store, "trainer", "gpu-0", with_candle(training_caps()));
    let job = store
        .create_job(trainable_lora_train_job(false))
        .expect("training job creates");
    assert_eq!(
        store
            .claim_portable("trainer")
            .expect("claim succeeds")
            .expect("training job is claimable")
            .id,
        job.id
    );

    for (step, path) in [
        (250, "training/job-1/samples/step-000250/front.png"),
        (500, "training/job-1/samples/step-000500/front.png"),
    ] {
        store
            .update_job_progress(
                &job.id,
                ProgressUpdate {
                    status: JobStatus::Running,
                    stage: ProgressStage::Rendering,
                    progress: 0.5,
                    message: format!("Rendered samples at step {step}."),
                    error: None,
                    result: Some(object(json!({
                        "latestTrainingSamples": [{
                            "step": step,
                            "prompt": "front",
                            "relativePath": path,
                        }]
                    }))),
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("trainer".to_owned()),
                },
            )
            .expect("sample progress updates");
    }

    let updated = store.get_job(&job.id).expect("job loads");
    let samples = updated
        .result
        .get("trainingSamples")
        .and_then(Value::as_array)
        .expect("training sample history is present");

    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0]["step"], json!(250));
    assert_eq!(samples[1]["step"], json!(500));
    assert_eq!(
        updated.result["latestTrainingSamples"][0]["relativePath"],
        json!("training/job-1/samples/step-000500/front.png")
    );
}

#[test]
fn gpu_generation_jobs_reject_cpu_requested_gpu() {
    let store = store("gpu-jobs-reject-cpu");

    let error = store
        .create_job(CreateJob {
            requested_gpu: " CPU ".to_owned(),
            ..image_job(Map::new())
        })
        .expect_err("cpu requestedGpu should be rejected");

    assert!(matches!(error, JobsStoreError::InvalidRequestedGpu(_)));
    assert!(error.to_string().contains("cannot target CPU workers"));
}

#[test]
fn cpu_worker_cannot_claim_auto_gpu_generation_job_even_with_capability() {
    let store = store("cpu-cannot-claim-auto-gpu-job");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-cpu".to_owned(),
            gpu_id: "CPU".to_owned(),
            gpu_name: Some("CPU inference worker".to_owned()),
            capabilities: vec![WorkerCapability::Cpu, WorkerCapability::ImageGenerate],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    store
        .create_job(image_job(Map::new()))
        .expect("gpu job creates");

    assert!(store
        .claim_portable("worker-cpu")
        .expect("claim succeeds")
        .is_none());
}

#[test]
fn auto_claim_prefers_job_matching_loaded_model() {
    let store = store("loaded-model-preference");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: vec![
                "z_image_turbo".to_owned(),
                "Tongyi-MAI/Z-Image-Turbo".to_owned(),
            ],
            utilization: None,
        })
        .expect("worker registers");
    let other_model_job = store
        .create_job(image_job(object(json!({ "model": "chroma1_base" }))))
        .expect("other model job creates");
    let warm_model_job = store
        .create_job(image_job(object(json!({ "model": "z_image_turbo" }))))
        .expect("warm model job creates");

    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    assert_eq!(claimed.id, warm_model_job.id);
    assert_eq!(
        store
            .get_job(&other_model_job.id)
            .expect("other model job loads")
            .status,
        JobStatus::Queued
    );
}

#[test]
fn prompt_refinement_automatically_jumps_a_compatible_worker_queue() {
    let store = store("prompt-refine-priority");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::Gpu,
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
                WorkerCapability::PromptRefine,
            ],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    let ordinary = store
        .create_job(image_job(object(json!({ "prompt": "ordinary render" }))))
        .expect("ordinary job creates");
    let refinement = store
        .create_job(magic_prompt_job("refine me", "1:1"))
        .expect("refinement creates");

    assert_eq!(ordinary.extra["queueRank"], json!(0));
    assert!(
        refinement.extra["queueRank"].as_i64().unwrap_or_default() > 0,
        "prompt refinement receives a durable priority rank at enqueue"
    );
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    assert_eq!(claimed.id, refinement.id);
    assert_eq!(
        store
            .get_job(&ordinary.id)
            .expect("ordinary job loads")
            .status,
        JobStatus::Queued
    );
}

#[test]
fn automatic_queue_priority_puts_image_editor_and_language_model_jobs_first() {
    let store = store("automatic-queue-priority");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::Gpu,
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: vec!["z_image_turbo".to_owned()],
            utilization: None,
        })
        .unwrap();
    let active = store.create_job(image_job(Map::new())).unwrap();
    assert_eq!(
        store.claim_portable("worker-1").unwrap().unwrap().id,
        active.id
    );
    let ordinary = store
        .create_job(image_job(object(json!({ "model": "z_image_turbo" }))))
        .unwrap();
    let promoted = store
        .prioritize_jobs(std::slice::from_ref(&ordinary.id))
        .unwrap();
    let mut last_rank = promoted[0].extra["queueRank"].as_i64().unwrap();

    for (job_type, payload) in [
        (JobType::PromptRefine, json!({})),
        (JobType::ImageVqa, json!({})),
        (JobType::ImageInterleave, json!({})),
        (JobType::VectorGenerate, json!({})),
        (
            JobType::TrainingCaption,
            json!({"captioner": "joy_caption"}),
        ),
        (JobType::DatasetBatchDescribe, json!({"condenseOnly": true})),
        (
            JobType::CatalogAnalysis,
            json!({"structuredAnalysisEnabled": true, "visionAnalysisEnabled": true}),
        ),
    ] {
        let job = store
            .create_job(CreateJob {
                job_type,
                ..image_job(object(payload))
            })
            .unwrap();
        let rank = job.extra["queueRank"].as_i64().unwrap();
        assert!(
            rank > last_rank,
            "{} should go to the front",
            job.job_type.as_str()
        );
        last_rank = rank;
    }

    for (job_type, payload) in [
        (JobType::TrainingCaption, json!({"mode": "triggerOnly"})),
        (JobType::DatasetBatchDescribe, json!({"measureOnly": true})),
        (
            JobType::CatalogAnalysis,
            json!({"structuredAnalysisEnabled": true, "visionAnalysisEnabled": false, "semanticEmbeddingsEnabled": true}),
        ),
    ] {
        let job = store
            .create_job(CreateJob {
                job_type,
                ..image_job(object(payload))
            })
            .unwrap();
        assert_eq!(
            job.extra["queueRank"],
            json!(0),
            "{}",
            job.job_type.as_str()
        );
    }
    let editor = store
        .create_job_with_portable_binding_once(
            image_job(object(json!({ "model": "sdxl" }))),
            None,
            None,
            None,
            None,
            true,
        )
        .unwrap();
    assert!(editor.extra["queueRank"].as_i64().unwrap() > last_rank);
    assert_eq!(
        store.get_job(&active.id).unwrap().status,
        JobStatus::Preparing
    );

    complete_job(&store, &active.id);
    assert_eq!(
        store.claim_portable("worker-1").unwrap().unwrap().id,
        editor.id
    );
    assert_eq!(
        store.get_job(&ordinary.id).unwrap().status,
        JobStatus::Queued
    );
}

#[test]
fn manual_priority_moves_only_pending_jobs_and_beats_gpu_affinity() {
    let store = store("manual-queue-priority");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::Gpu,
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: vec!["z_image_turbo".to_owned()],
            utilization: None,
        })
        .expect("worker registers");

    let active = store
        .create_job(image_job(object(json!({ "model": "sdxl" }))))
        .expect("active job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("first claim succeeds")
        .expect("first job claimed");
    assert_eq!(claimed.id, active.id);

    let selected = store
        .create_job(image_job(object(json!({ "model": "chroma1_base" }))))
        .expect("selected job creates");
    let affinity_favorite = store
        .create_job(CreateJob {
            requested_gpu: "gpu-0".to_owned(),
            ..image_job(object(json!({ "model": "z_image_turbo" })))
        })
        .expect("affinity-favored job creates");

    let prioritized = store
        .prioritize_jobs(&[active.id.clone(), selected.id.clone()])
        .expect("priority update succeeds");
    assert_eq!(
        prioritized.iter().map(|job| &job.id).collect::<Vec<_>>(),
        vec![&selected.id],
        "the already worker-owned job is ignored rather than preempted"
    );
    assert_eq!(
        store.get_job(&active.id).expect("active job loads").status,
        JobStatus::Preparing
    );

    complete_job(&store, &active.id);
    let claimed = store
        .claim_portable("worker-1")
        .expect("next claim succeeds")
        .expect("next job claimed");
    assert_eq!(
        claimed.id, selected.id,
        "manual queue priority must outrank explicit-GPU and warm-model affinity"
    );
    assert_eq!(
        store
            .get_job(&affinity_favorite.id)
            .expect("affinity job loads")
            .status,
        JobStatus::Queued
    );
}

#[test]
fn loaded_model_preference_does_not_skip_explicit_gpu_job() {
    let store = store("loaded-model-explicit-gpu");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: vec!["z_image_turbo".to_owned()],
            utilization: None,
        })
        .expect("worker registers");
    let explicit_job = store
        .create_job(CreateJob {
            requested_gpu: "gpu-0".to_owned(),
            ..image_job(object(json!({ "model": "chroma1_base" })))
        })
        .expect("explicit job creates");
    store
        .create_job(image_job(object(json!({ "model": "z_image_turbo" }))))
        .expect("warm model job creates");

    assert_eq!(
        store
            .claim_portable("worker-1")
            .expect("claim succeeds")
            .expect("job claimed")
            .id,
        explicit_job.id
    );
}

#[test]
fn explicit_gpu_job_beats_younger_warm_auto_match() {
    let store = store("explicit-gpu-before-warm-auto");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: None,
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: vec!["z_image_turbo".to_owned()],
            utilization: None,
        })
        .expect("worker registers");
    let auto_other = store
        .create_job(image_job(object(json!({ "model": "chroma1_base" }))))
        .expect("auto other job creates");
    let explicit_job = store
        .create_job(CreateJob {
            requested_gpu: "gpu-0".to_owned(),
            ..image_job(object(json!({ "model": "chroma1_base" })))
        })
        .expect("explicit job creates");
    let warm_auto = store
        .create_job(image_job(object(json!({ "model": "z_image_turbo" }))))
        .expect("warm auto job creates");

    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    assert_eq!(claimed.id, explicit_job.id);
    assert_eq!(
        store
            .get_job(&auto_other.id)
            .expect("auto other job loads")
            .status,
        JobStatus::Queued
    );
    assert_eq!(
        store
            .get_job(&warm_auto.id)
            .expect("warm auto job loads")
            .status,
        JobStatus::Queued
    );
}

#[test]
fn auto_gpu_claim_defers_to_less_loaded_compatible_worker() {
    let store = store("auto-gpu-utilization-preference");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-loaded".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: Some("Loaded GPU".to_owned()),
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: Vec::new(),
            utilization: Some(WorkerUtilizationSnapshot {
                memory_total_mb: Some(24_000),
                memory_used_mb: Some(22_000),
                memory_free_mb: Some(2_000),
                gpu_load_percent: Some(92.0),
            }),
        })
        .expect("loaded worker registers");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-idle".to_owned(),
            gpu_id: "gpu-1".to_owned(),
            gpu_name: Some("Idle GPU".to_owned()),
            capabilities: vec![
                WorkerCapability::ImageGenerate,
                WorkerCapability::Unknown("candle".to_owned()),
            ],
            loaded_models: Vec::new(),
            utilization: Some(WorkerUtilizationSnapshot {
                memory_total_mb: Some(24_000),
                memory_used_mb: Some(4_000),
                memory_free_mb: Some(20_000),
                gpu_load_percent: Some(8.0),
            }),
        })
        .expect("idle worker registers");
    let job = store
        .create_job(image_job(object(json!({ "prompt": "mist" }))))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-loaded")
        .expect("loaded claim succeeds")
        .is_none());
    let claimed = store
        .claim_portable("worker-idle")
        .expect("idle claim succeeds")
        .expect("idle worker claims");

    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("gpu-1"));
}

#[test]
fn cpu_utility_worker_does_not_claim_gpu_generation_job() {
    let store = store("cpu-utility-no-gpu-jobs");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-cpu".to_owned(),
            gpu_id: "cpu".to_owned(),
            gpu_name: Some("CPU utility worker".to_owned()),
            capabilities: vec![
                WorkerCapability::Cpu,
                WorkerCapability::ModelDownload,
                WorkerCapability::LoraImport,
                WorkerCapability::FrameExtract,
                WorkerCapability::TimelineExport,
            ],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    store
        .create_job(image_job(Map::new()))
        .expect("gpu job creates");

    assert!(store
        .claim_portable("worker-cpu")
        .expect("claim succeeds")
        .is_none());
}

#[test]
fn idle_heartbeat_interrupts_previous_heartbeated_job() {
    let store = store("idle-heartbeat");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    assert_eq!(claimed.id, created.id);

    // The owning worker reports at least one heartbeat for the job (records
    // last_heartbeat_at), so a later idle heartbeat is a genuine restart and
    // must reclaim the now-orphaned active job.
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Busy,
            current_job_id: Some(created.id.clone()),
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("busy heartbeat succeeds");

    let outcome = store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Idle,
            current_job_id: None,
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("heartbeat succeeds");
    let interrupted_job = outcome.interrupted_job;
    let worker = outcome.worker;
    let job = store.get_job(&created.id).expect("job loads");

    assert_eq!(worker.status, WorkerStatus::Idle);
    assert_eq!(worker.current_job_id, None);
    assert_eq!(job.status, JobStatus::Interrupted);
    assert_eq!(job.worker_id, None);
    // sc-18182: the store must hand the interrupted job back, or the API has nothing
    // to broadcast `job.updated` for and an SSE-only client never leaves "generating".
    assert_eq!(
        interrupted_job.as_ref().map(|job| job.id.as_str()),
        Some(created.id.as_str()),
        "the heartbeat must report the job it interrupted"
    );
    assert_eq!(
        interrupted_job.map(|job| job.status),
        Some(JobStatus::Interrupted),
        "the reported snapshot must be the post-update one, not the pre-update row"
    );
}

#[test]
fn startup_interrupt_returns_post_update_job_snapshots() {
    let store = store("startup-interrupt-post-update");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    Connection::open(store.db_path())
        .expect("db opens")
        .execute(
            "update jobs set status = 'preparing', stage = 'preparing' where id = ?1",
            params![created.id],
        )
        .expect("API-owned active fixture updates");

    let interrupted = store
        .mark_interrupted_on_startup()
        .expect("startup interrupt succeeds");
    let persisted = store.get_job(&created.id).expect("job loads");
    let worker = store.get_worker("worker-1").expect("worker loads");

    assert_eq!(interrupted.len(), 1);
    assert_eq!(interrupted[0].id, created.id);
    assert_eq!(interrupted[0].status, JobStatus::Interrupted);
    assert_eq!(interrupted[0].stage, ProgressStage::Interrupted);
    assert_eq!(interrupted[0].worker_id, None);
    assert_eq!(persisted.status, JobStatus::Interrupted);
    assert_eq!(persisted.stage, ProgressStage::Interrupted);
    assert_eq!(worker.status, WorkerStatus::Offline);
    assert_eq!(worker.current_job_id, None);
}

#[test]
fn startup_interrupt_collects_every_active_status() {
    // sc-8896 / F-094: mark_interrupted_on_startup selects the in-flight jobs via
    // list_jobs_by_status_on_connection(ACTIVE_STATUSES), now a single
    // `status in (...)` scan instead of a per-status loop. This pins that the fold
    // still gathers jobs sitting in DIFFERENT active statuses (running vs saving),
    // not just one, and leaves a queued (non-active) job alone.
    let store = store("startup-interrupt-all-statuses");

    // These simulate API-owned tasks: active status, deliberately no worker owner. Job A is
    // running and job B saving, so a per-status miss would drop one.
    let running = store
        .create_job(image_job(Map::new()))
        .expect("job A creates");
    let saving = store
        .create_job(image_job(Map::new()))
        .expect("job B creates");
    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update jobs set status = 'running', stage = 'running' where id = ?1",
            params![running.id],
        )
        .expect("A -> running");
    connection
        .execute(
            "update jobs set status = 'saving', stage = 'saving' where id = ?1",
            params![saving.id],
        )
        .expect("B -> saving");

    // A third job stays queued (not an active status) and must be left untouched.
    let queued = store
        .create_job(image_job(Map::new()))
        .expect("job C creates");

    let interrupted = store
        .mark_interrupted_on_startup()
        .expect("startup interrupt succeeds");
    let interrupted_ids = interrupted
        .iter()
        .map(|job| job.id.as_str())
        .collect::<Vec<_>>();

    assert_eq!(
        interrupted.len(),
        2,
        "both active jobs across running+saving are collected, got {interrupted_ids:?}"
    );
    assert!(interrupted_ids.contains(&running.id.as_str()));
    assert!(interrupted_ids.contains(&saving.id.as_str()));
    for job in &interrupted {
        assert_eq!(job.status, JobStatus::Interrupted);
    }
    // The queued job is untouched — not active, so not swept.
    let queued = store.get_job(&queued.id).expect("queued job loads");
    assert_eq!(queued.status, JobStatus::Queued);
}

#[test]
fn startup_preserves_exact_worker_owner_until_same_id_worker_reports_idle() {
    let store = store("startup-preserves-worker-owner");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    store
        .update_job_progress(
            &created.id,
            ProgressUpdate {
                status: JobStatus::Running,
                stage: ProgressStage::Running,
                progress: 0.4,
                message: "rendering".to_owned(),
                error: None,
                result: None,
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: Some("mlx".to_owned()),
                worker_id: Some("worker-1".to_owned()),
            },
        )
        .expect("job starts");
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Busy,
            current_job_id: Some(created.id.clone()),
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("active worker heartbeat succeeds");

    let interrupted = store
        .mark_interrupted_on_startup()
        .expect("API startup recovery succeeds");
    assert!(interrupted.is_empty(), "live worker-owned job is preserved");
    let job = store.get_job(&created.id).expect("job loads");
    let worker = store.get_worker("worker-1").expect("worker loads");
    assert_eq!(job.status, JobStatus::Running);
    assert_eq!(job.worker_id.as_deref(), Some("worker-1"));
    assert_eq!(worker.status, WorkerStatus::Busy);
    assert_eq!(worker.current_job_id.as_deref(), Some(created.id.as_str()));

    // A surviving external worker may re-register after the API socket comes back. The same order
    // applies to the API's newly spawned in-process utility worker: register first, then its
    // immediately-due idle heartbeat. Registration must not erase ownership before that heartbeat
    // tells us whether this is the same process.
    let registered = store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-1".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: Some("GPU 0".to_owned()),
            capabilities: vec![WorkerCapability::ImageGenerate],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("same-ID worker re-registers");
    assert_eq!(registered.status, WorkerStatus::Busy);
    assert_eq!(
        registered.current_job_id.as_deref(),
        Some(created.id.as_str())
    );

    // A restarted worker with the same ID reports idle. That is the deterministic ownership
    // boundary: the old active job is interrupted rather than becoming immortal.
    let heartbeat = store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Idle,
            current_job_id: None,
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("idle heartbeat succeeds");
    assert_eq!(
        heartbeat.interrupted_job.as_ref().map(|job| &job.id),
        Some(&created.id)
    );
    assert_eq!(
        store.get_job(&created.id).expect("job reloads").status,
        JobStatus::Interrupted
    );
}

#[test]
fn startup_preserved_worker_job_is_bounded_by_the_stale_sweep() {
    let store = store("startup-preserved-worker-goes-stale");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Busy,
            current_job_id: Some(created.id.clone()),
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("worker heartbeat succeeds");
    assert!(store
        .mark_interrupted_on_startup()
        .expect("startup recovery succeeds")
        .is_empty());

    Connection::open(store.db_path())
        .expect("db opens")
        .execute(
            "update workers set last_seen_at = '2000-01-01T00:00:00Z' where id = ?1",
            params!["worker-1"],
        )
        .expect("worker timestamp ages");
    let sweep = store
        .mark_stale_workers_interrupted(1)
        .expect("stale sweep succeeds");
    assert_eq!(sweep.jobs.len(), 1);
    assert_eq!(sweep.jobs[0].id, created.id);
    assert_eq!(sweep.jobs[0].status, JobStatus::Interrupted);
    assert_eq!(sweep.workers[0].status, WorkerStatus::Offline);
}

#[test]
fn startup_interrupts_an_active_job_with_inconsistent_worker_ownership() {
    let store = store("startup-inconsistent-worker-owner");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    Connection::open(store.db_path())
        .expect("db opens")
        .execute(
            "update workers set status = 'idle', current_job_id = null where id = ?1",
            params!["worker-1"],
        )
        .expect("inconsistent worker fixture updates");

    let interrupted = store
        .mark_interrupted_on_startup()
        .expect("startup recovery succeeds");
    assert_eq!(interrupted.len(), 1);
    assert_eq!(interrupted[0].id, created.id);
    assert_eq!(interrupted[0].status, JobStatus::Interrupted);
    assert_eq!(
        store.get_worker("worker-1").expect("worker loads").status,
        WorkerStatus::Offline
    );
}

#[test]
fn signal_death_fails_active_job_with_attributed_error() {
    // sc-4881: a worker hard-killed by SIGKILL/OOM can't report its own death, so
    // the supervisor attributes it. The worker's active job must become a real
    // FAILURE (with an actionable, signal-attributed error), not a heartbeat-sweep
    // `interrupted` that reads as a frozen progress bar. sc-5567: the remediation
    // must fit the dead job's kind — an image job points at count/resolution, NOT the
    // training-only gradient-checkpointing hint.
    let store = store("signal-death-fails-job");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    assert_eq!(claimed.id, created.id);

    let failed = store
        .fail_worker_job_terminated("worker-1", Some(9), None, None)
        .expect("signal death recorded")
        .expect("the worker's active job is failed");

    assert_eq!(failed.id, created.id);
    assert_eq!(failed.status, JobStatus::Failed);
    assert_eq!(failed.worker_id, None);
    let error = failed.error.clone().unwrap_or_default();
    assert!(
        error.contains("signal 9 (SIGKILL)")
            && error.contains("out-of-memory")
            && error.contains("image count or resolution"),
        "error should attribute the OOM SIGKILL and give image-job remediation, got {error:?}"
    );
    // sc-5567: the training-only hint must not leak onto an image job.
    assert!(
        !error.contains("Gradient Checkpointing"),
        "image-job OOM must not surface the training gradient-checkpointing hint, got {error:?}"
    );

    // The worker is released so the UI never shows it pinned to the dead job.
    let worker = store.get_worker("worker-1").expect("worker loads");
    assert_eq!(worker.current_job_id, None);
    assert_eq!(worker.status, WorkerStatus::Offline);
}

#[test]
fn signal_death_with_no_active_job_is_a_noop() {
    // A worker that dies idle between jobs has nothing to fail (sc-4881).
    let store = store("signal-death-idle-worker");
    register_image_worker(&store);

    let failed = store
        .fail_worker_job_terminated("worker-1", Some(11), None, None)
        .expect("signal death recorded");

    assert!(failed.is_none(), "an idle worker death fails no job");
}

#[test]
fn non_signal_exit_fails_active_job_with_exit_code_error() {
    // sc-6320: a worker child that exited on its own with a non-zero status (e.g. a
    // Rust panic that unwound to exit 101) is just as dead as a signaled one, but
    // the supervisor reports an exit code, not a signal. It must still become a real
    // FAILURE that names the exit code, not a heartbeat-sweep `interrupted` that
    // reads as a frozen progress bar.
    let store = store("non-signal-exit-fails-job");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    assert_eq!(claimed.id, created.id);

    let failed = store
        .fail_worker_job_terminated("worker-1", None, Some(101), None)
        .expect("termination recorded")
        .expect("the worker's active job is failed");

    assert_eq!(failed.id, created.id);
    assert_eq!(failed.status, JobStatus::Failed);
    assert_eq!(failed.worker_id, None);
    let error = failed.error.clone().unwrap_or_default();
    assert!(
        error.contains("panicked") && error.contains("101"),
        "a code-101 exit must self-name the panic, got {error:?}"
    );
    // A non-signal exit is not a signal — it must not claim to be one.
    assert!(
        !error.contains("signal"),
        "a non-signal exit must not report a signal, got {error:?}"
    );

    // The worker is released, exactly as on a signal death.
    let worker = store.get_worker("worker-1").expect("worker loads");
    assert_eq!(worker.current_job_id, None);
    assert_eq!(worker.status, WorkerStatus::Offline);
}

#[test]
fn generator_abort_receipt_persists_specific_terminal_failure_once() {
    let store = store("generator-abort-receipt");
    register_image_worker(&store);
    let first = store.create_job(image_job(Map::new())).unwrap();
    // A model-bearing job is claimable only through a portable-binding claim.
    let claimed = store.claim_portable("worker-1").unwrap().unwrap();
    assert_eq!(claimed.id, first.id);
    // Claim routing admits one GPU job per worker. Inject an out-of-band stale
    // active row to prove abnormal-exit cleanup cannot leave it stuck or attach
    // the current job's panic cause to it.
    let second = store.create_job(image_job(Map::new())).unwrap();
    let connection = Connection::open(store._db.path()).unwrap();
    connection
        .execute(
            "update jobs set status = 'preparing', worker_id = 'worker-1' where id = ?1",
            params![second.id],
        )
        .unwrap();
    drop(connection);
    let failed = store
        .fail_worker_jobs_terminated(
            "worker-1",
            Some(6),
            None,
            Some("driver fault\nGPU state poisoned"),
        )
        .unwrap();
    assert_eq!(failed.len(), 2);
    let current = failed.iter().find(|job| job.id == first.id).unwrap();
    let old = failed.iter().find(|job| job.id == second.id).unwrap();
    assert_eq!(old.status, JobStatus::Failed);
    assert_eq!(current.status, JobStatus::Failed);
    assert!(!old.error.as_deref().unwrap().contains("driver fault"));
    assert!(current
        .error
        .as_deref()
        .unwrap()
        .contains("driver faultGPU state poisoned"));
    assert!(store
        .fail_worker_job_terminated("worker-1", Some(6), None, Some("again"))
        .unwrap()
        .is_none());
}

#[test]
fn idle_heartbeat_does_not_interrupt_just_claimed_job() {
    // A job claimed by one worker incarnation must survive an idle heartbeat
    // (currentJobId=null) that races the claim — e.g. from another process
    // sharing the same worker_id, or a restart firing its first idle heartbeat
    // before any progress is reported. Without a recorded heartbeat there is no
    // evidence the job was abandoned, so it must not be interrupted here.
    let store = store("idle-heartbeat-race");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    assert_eq!(claimed.id, created.id);

    let outcome = store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Idle,
            current_job_id: None,
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("heartbeat succeeds");
    // sc-18182: nothing was interrupted, so nothing must be reported — otherwise the
    // API would broadcast a terminal `job.updated` for a job that is still running.
    assert!(
        outcome.interrupted_job.is_none(),
        "a heartbeat that interrupts nothing must report no job, got {:?}",
        outcome.interrupted_job
    );
    let worker = outcome.worker;
    let job = store.get_job(&created.id).expect("job loads");

    assert_eq!(worker.status, WorkerStatus::Idle);
    assert!(
        matches!(job.status, JobStatus::Preparing),
        "just-claimed job should stay active, got {:?}",
        job.status
    );
    assert_eq!(job.worker_id.as_deref(), Some("worker-1"));
}

#[test]
fn heartbeat_only_refreshes_a_job_the_reporting_worker_owns() {
    // sc-8873 / F-071: a heartbeat may only refresh the liveness timestamps of a
    // job the reporting worker actually owns. A stale/second worker that reports
    // someone else's `current_job_id` must NOT bump last_heartbeat_at — otherwise
    // it keeps the job looking alive and the time-based stale sweep can never
    // reclaim it. The owning worker's heartbeat still refreshes the job.
    let store = store("heartbeat-ownership");
    register_image_worker(&store);
    // A second, distinct worker that does not own the claimed job.
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-2".to_owned(),
            gpu_id: "gpu-1".to_owned(),
            gpu_name: Some("GPU 1".to_owned()),
            capabilities: vec![WorkerCapability::ImageGenerate],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("second worker registers");

    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    assert_eq!(claimed.id, created.id);
    assert_eq!(claimed.worker_id.as_deref(), Some("worker-1"));

    // The owning worker records a first heartbeat, establishing a baseline
    // last_heartbeat_at we can watch for (non-)refresh.
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Busy,
            current_job_id: Some(created.id.clone()),
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("owner heartbeat succeeds");
    let baseline = store.get_job(&created.id).expect("job loads");
    let baseline_heartbeat = baseline
        .last_heartbeat_at
        .clone()
        .expect("owner heartbeat recorded last_heartbeat_at");

    // A NON-owning worker heartbeats the same job id. It must be a no-op on the
    // job's liveness — the timestamps stay exactly where the owner left them, and
    // the job keeps its owner. (Timestamps are second-granular, so equality is a
    // faithful "did not touch" assertion regardless of wall-clock drift.)
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-2".to_owned(),
            status: WorkerStatus::Busy,
            current_job_id: Some(created.id.clone()),
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("non-owner heartbeat still returns the worker snapshot");
    let after_intruder = store.get_job(&created.id).expect("job loads");
    assert_eq!(
        after_intruder.last_heartbeat_at.as_deref(),
        Some(baseline_heartbeat.as_str()),
        "a non-owning worker must not refresh the job's last_heartbeat_at"
    );
    assert_eq!(
        after_intruder.worker_id.as_deref(),
        Some("worker-1"),
        "a non-owning heartbeat must not steal or clear ownership"
    );

    // The owner can still refresh the job it owns — and the refresh must actually
    // ADVANCE last_heartbeat_at, not just leave a non-null value (a no-op owner
    // heartbeat would still read as `is_some()`). Timestamps are second-granular
    // and the store stamps `utc_now()` with no injectable clock, so a real sleep
    // would need to cross a whole-second boundary to be observable — flaky and
    // slow. Instead, deterministically age the stored last_heartbeat_at back to a
    // known OLD baseline via a test-only UPDATE, then require the owner heartbeat
    // to stamp a strictly greater (current-wall-clock) value.
    let old_baseline = "2000-01-01T00:00:00Z";
    {
        let connection = Connection::open(store.db_path()).expect("db opens");
        let updated = connection
            .execute(
                "update jobs set last_heartbeat_at = ?1 where id = ?2",
                params![old_baseline, created.id],
            )
            .expect("ages the stored heartbeat to a known baseline");
        assert_eq!(updated, 1, "exactly the target job's heartbeat is aged");
    }
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Busy,
            current_job_id: Some(created.id.clone()),
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("owner heartbeat succeeds");
    let owner_refreshed = store.get_job(&created.id).expect("job loads");
    let refreshed_heartbeat = owner_refreshed
        .last_heartbeat_at
        .as_deref()
        .expect("the owning worker's heartbeat keeps refreshing the job it owns");
    assert!(
        refreshed_heartbeat > old_baseline,
        "the owning worker's heartbeat must ADVANCE last_heartbeat_at past the \
         aged baseline, not leave it unchanged: got {refreshed_heartbeat:?}"
    );
}

#[test]
fn retry_job_is_capped() {
    let store = store("retry-cap");
    let job = store
        .create_job(CreateJob {
            attempts: MAX_JOB_ATTEMPTS,
            ..image_job(Map::new())
        })
        .expect("job creates");

    assert!(matches!(
        store.retry_job(
            &job.id,
            RetryJob {
                payload_changes: Map::new(),
            },
        ),
        Err(JobsStoreError::RetryLimit {
            max_attempts: MAX_JOB_ATTEMPTS
        })
    ));
}

#[test]
fn cancel_retry_and_duplicate_preserve_python_metadata_shapes() {
    let store = store("cancel-retry-duplicate");
    let original = store
        .create_job(image_job(object(json!({ "prompt": "mist over hills" }))))
        .expect("job creates");

    let canceled = store.cancel_job(&original.id).expect("job cancels");
    assert_eq!(canceled.status, JobStatus::Canceled);
    assert_eq!(canceled.stage, ProgressStage::Canceled);
    assert!(canceled.cancel_requested);
    assert_eq!(canceled.progress.as_f64(), Some(1.0));
    assert!(canceled.completed_at.is_some());
    assert!(canceled.canceled_at.is_some());

    let retry = store
        .retry_job(
            &canceled.id,
            RetryJob {
                payload_changes: Map::new(),
            },
        )
        .expect("job retries");
    assert_eq!(retry.source_job_id.as_deref(), Some(canceled.id.as_str()));
    assert_eq!(retry.attempts, canceled.attempts + 1);
    assert_eq!(retry.duplicate_of_job_id, None);
    assert_eq!(retry.payload, canceled.payload);

    let resume_retry = store
        .retry_job(
            &canceled.id,
            RetryJob {
                payload_changes: object(json!({ "downloadAction": "resume" })),
            },
        )
        .expect("resume retry creates");
    assert_eq!(
        resume_retry.source_job_id.as_deref(),
        Some(canceled.id.as_str())
    );
    assert_eq!(resume_retry.payload["prompt"], json!("mist over hills"));
    assert_eq!(resume_retry.payload["downloadAction"], json!("resume"));

    let duplicate = store
        .duplicate_job(
            &canceled.id,
            DuplicateJob {
                payload_changes: object(json!({ "prompt": "clear morning", "seed": 42 })),
                requested_gpu: Some("gpu-1".to_owned()),
            },
        )
        .expect("job duplicates");
    assert_eq!(
        duplicate.duplicate_of_job_id.as_deref(),
        Some(canceled.id.as_str())
    );
    assert_eq!(duplicate.source_job_id, None);
    assert_eq!(duplicate.requested_gpu, "gpu-1");
    assert_eq!(duplicate.payload["prompt"], json!("clear morning"));
    assert_eq!(duplicate.payload["seed"], json!(42));
}

#[test]
fn preallocated_duplicate_id_is_atomic_unique_and_preserves_the_source() {
    let store = store("preallocated-training-duplicate");
    let original = store
        .create_job(image_job(object(json!({"prompt":"original"}))))
        .unwrap();
    let id = "job_preallocated_training_duplicate";
    let duplicate = store
        .duplicate_job_with_id(
            id.to_owned(),
            &original.id,
            DuplicateJob {
                payload_changes: object(json!({"plan":{"jobId":id}})),
                requested_gpu: Some("gpu-1".into()),
            },
        )
        .unwrap();
    assert_eq!(duplicate.id, id);
    assert_eq!(duplicate.payload["plan"]["jobId"], id);
    assert_eq!(
        duplicate.duplicate_of_job_id.as_deref(),
        Some(original.id.as_str())
    );
    assert_eq!(duplicate.requested_gpu, "gpu-1");
    let count = store.list_jobs(None, None, 100).unwrap().len();
    assert!(store
        .duplicate_job_with_id(
            id.to_owned(),
            &original.id,
            DuplicateJob {
                payload_changes: object(json!({"prompt":"must not replace"})),
                requested_gpu: None,
            }
        )
        .is_err());
    assert_eq!(store.list_jobs(None, None, 100).unwrap().len(), count);
    assert_eq!(store.get_job(id).unwrap().payload, duplicate.payload);
    assert_eq!(
        store.get_job(&original.id).unwrap().payload,
        original.payload
    );
}

#[test]
fn stale_sweep_marks_worker_offline_and_job_interrupted() {
    let store = store("stale-sweep");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update workers set last_seen_at = '2000-01-01T00:00:00Z' where id = ?1",
            params!["worker-1"],
        )
        .expect("worker timestamp updates");
    connection
        .execute(
            "update jobs set last_heartbeat_at = '2000-01-01T00:00:00Z' where id = ?1",
            params![created.id],
        )
        .expect("job timestamp updates");

    let sweep = store
        .mark_stale_workers_interrupted(1)
        .expect("sweep succeeds");

    assert_eq!(sweep.workers[0].status, WorkerStatus::Offline);
    assert_eq!(sweep.workers[0].current_job_id, None);
    assert_eq!(sweep.jobs[0].status, JobStatus::Interrupted);
    assert_eq!(sweep.jobs[0].worker_id, None);
    // sc-6320: the timeout error must be honest (the worker may have crashed, hung,
    // or lost its connection — not a confirmed death) and name the timeout window.
    let error = sweep.jobs[0].error.clone().unwrap_or_default();
    assert!(
        error.contains("No heartbeat from the worker for 1s")
            && error.contains("crashed, hung, or lost"),
        "stale-sweep error must state the ambiguity + timeout, got {error:?}"
    );
    assert_eq!(sweep.jobs[0].message, "Lost contact with the worker.");
}

/// Claim a job on `worker-1`, then backdate the worker's last heartbeat to 2000-01-01 so the
/// next sweep finds it stale. Returns the claimed job's id.
fn claim_and_go_quiet_since_2000(store: &JobsStore) -> String {
    register_image_worker(store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update workers set last_seen_at = '2000-01-01T00:00:00Z' where id = ?1",
            params!["worker-1"],
        )
        .expect("worker timestamp updates");
    created.id
}

#[test]
fn stale_sweep_names_an_app_stop_when_the_worker_predates_this_session() {
    // The worker's last heartbeat (2000) predates this API process (2001): the whole app or
    // machine stopped mid-job, so the sweep must not tell the user the worker went quiet
    // while the app kept running — and it must say when contact was lost.
    let store = store_started_at("stale-sweep-app-stop", 978_307_200);
    let job_id = claim_and_go_quiet_since_2000(&store);

    let sweep = store
        .mark_stale_workers_interrupted(1)
        .expect("sweep succeeds");

    assert_eq!(sweep.workers[0].status, WorkerStatus::Offline);
    assert_eq!(sweep.jobs[0].id, job_id);
    assert_eq!(sweep.jobs[0].status, JobStatus::Interrupted);
    assert_eq!(sweep.jobs[0].worker_id, None);
    assert_eq!(
        sweep.jobs[0].message,
        "SceneWorks stopped while this job was running."
    );
    let error = sweep.jobs[0].error.clone().unwrap_or_default();
    assert!(
        error.contains("stopped or restarted while this job was running")
            && error.contains("last heartbeat was at 2000-01-01T00:00:00Z (UTC)")
            && !error.contains("No heartbeat from the worker"),
        "app-stop sweep error must name the stop and the last heartbeat, got {error:?}"
    );
}

#[test]
fn stale_sweep_keeps_lost_contact_wording_for_a_worker_seen_this_session() {
    // The API started (1999) before the worker's last heartbeat (2000): the worker reported to
    // this process and then went quiet, which is the generic lost-contact case.
    let store = store_started_at("stale-sweep-live-quiet", 915_148_800);
    claim_and_go_quiet_since_2000(&store);

    let sweep = store
        .mark_stale_workers_interrupted(1)
        .expect("sweep succeeds");

    assert_eq!(sweep.jobs[0].message, "Lost contact with the worker.");
    let error = sweep.jobs[0].error.clone().unwrap_or_default();
    assert!(
        error.contains("No heartbeat from the worker for 1s"),
        "live-quiet sweep error must keep the timeout wording, got {error:?}"
    );
}

#[test]
fn json_columns_use_python_compatible_sorted_key_order() {
    let store = store("json-order");
    let job = store
        .create_job(image_job_with(
            json!({
                "z": 1,
                "a": {
                    "b": 2,
                    "a": 1,
                    "items": [{ "z": 3, "a": 2 }]
                }
            }),
            "auto",
        ))
        .expect("job creates");

    let connection = Connection::open(store.db_path()).expect("db opens");
    let payload_json: String = connection
        .query_row(
            "select payload_json from jobs where id = ?1",
            params![job.id],
            |row| row.get(0),
        )
        .expect("payload json loads");

    assert_eq!(
        payload_json,
        r#"{"a":{"a":1,"b":2,"items":[{"a":2,"z":3}]},"z":1}"#
    );
}

#[test]
fn invalid_progress_numbers_are_rejected() {
    let store = store("invalid-progress");
    let job = store
        .create_job(image_job(Map::new()))
        .expect("job creates");

    assert!(matches!(
        store.update_job_progress(
            &job.id,
            ProgressUpdate {
                status: JobStatus::Running,
                stage: ProgressStage::Running,
                progress: f64::NAN,
                message: "bad progress".to_owned(),
                error: None,
                result: None,
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id: None,
            },
        ),
        Err(JobsStoreError::InvalidNumber(field)) if field == "progress"
    ));
}

#[test]
fn elapsed_seconds_accepts_fractional_rfc3339_timestamps() {
    let store = store("fractional-time");
    let job = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            r#"
            update jobs
               set started_at = '2026-05-17T13:00:04.521Z',
                   completed_at = '2026-05-17T13:00:09.999Z'
             where id = ?1
            "#,
            params![job.id.clone()],
        )
        .expect("timestamps update");

    let loaded = store.get_job(&job.id).expect("job loads");

    assert_eq!(
        loaded.elapsed_seconds.and_then(|value| value.as_i64()),
        Some(5)
    );
}

fn lora_train_job(requested_gpu: &str, dry_run: bool) -> CreateJob {
    CreateJob {
        job_type: JobType::LoraTrain,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(json!({ "dryRun": dry_run, "plan": { "planVersion": 1 } })),
        requested_gpu: requested_gpu.to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

/// A `lora_train` job whose resolved plan names a shipped native trainer (Z-Image LoRA), so the
/// shipped candle worker can claim its real run through the bound claim. The plan-only
/// [`lora_train_job`] names no kernel, which no native worker trains.
fn trainable_lora_train_job(dry_run: bool) -> CreateJob {
    let mut job = lora_train_job("auto", dry_run);
    job.payload.insert(
        "plan".to_owned(),
        json!({
            "planVersion": 1,
            "target": { "kernel": "z_image_lora", "baseModel": "z_image_turbo" },
            "config": { "advanced": { "networkType": "lora" } }
        }),
    );
    job
}

#[test]
fn lora_train_rejects_cpu_requested_gpu() {
    let store = store("lora-train-rejects-cpu");

    let error = store
        .create_job(lora_train_job("cpu", true))
        .expect_err("cpu requestedGpu should be rejected for lora_train");

    assert!(matches!(error, JobsStoreError::InvalidRequestedGpu(_)));
    assert!(error.to_string().contains("cannot target CPU workers"));
}

#[test]
fn cpu_worker_cannot_claim_lora_train_even_with_capability() {
    let store = store("cpu-cannot-claim-lora-train");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-cpu".to_owned(),
            gpu_id: "cpu".to_owned(),
            gpu_name: Some("CPU inference worker".to_owned()),
            capabilities: vec![WorkerCapability::Cpu, WorkerCapability::LoraTrain],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    store
        .create_job(lora_train_job("auto", true))
        .expect("lora_train job creates");

    assert!(store
        .claim_portable("worker-cpu")
        .expect("claim succeeds")
        .is_none());
}

#[test]
fn gpu_worker_with_capability_claims_lora_train() {
    let store = store("gpu-claims-lora-train");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-gpu".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: Some("GPU 0".to_owned()),
            capabilities: vec![WorkerCapability::Gpu, WorkerCapability::LoraTrain],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    let created = store
        .create_job(lora_train_job("auto", true))
        .expect("lora_train job creates");

    let claimed = store
        .claim_portable("worker-gpu")
        .expect("claim succeeds")
        .expect("job claimed");

    assert_eq!(claimed.id, created.id);
    assert_eq!(claimed.job_type, JobType::LoraTrain);
    assert_eq!(claimed.status, JobStatus::Preparing);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("gpu-0"));
}

#[test]
fn gpu_worker_without_training_capability_skips_lora_train() {
    let store = store("gpu-without-training-cap");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "worker-gpu".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            gpu_name: Some("GPU 0".to_owned()),
            capabilities: vec![WorkerCapability::Gpu, WorkerCapability::ImageGenerate],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
    store
        .create_job(lora_train_job("auto", true))
        .expect("lora_train job creates");

    assert!(store
        .claim_portable("worker-gpu")
        .expect("claim succeeds")
        .is_none());
}

#[test]
fn create_job_with_id_uses_supplied_id() {
    let store = store("create-job-with-id");

    let job = store
        .create_job_with_id(
            "job_lora_train_fixture".to_owned(),
            lora_train_job("auto", true),
        )
        .expect("job creates with supplied id");

    assert_eq!(job.id, "job_lora_train_fixture");
    assert_eq!(
        store
            .get_job("job_lora_train_fixture")
            .expect("job loads")
            .job_type,
        JobType::LoraTrain
    );
}

// --- Epic 3018: MLX-vs-torch image-job routing (sc-3021) ---

fn register_gpu_worker(
    store: &JobsStore,
    worker_id: &str,
    gpu_id: &str,
    capabilities: Vec<WorkerCapability>,
) {
    store
        .register_portable_worker(RegisterWorker {
            worker_id: worker_id.to_owned(),
            gpu_id: gpu_id.to_owned(),
            gpu_name: None,
            capabilities,
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");
}

/// The shipped Windows/Linux GPU lane: a fixture GPU descriptor that also advertises `candle`, so
/// it speaks the portable claim protocol (the retired torch descriptor never can).
fn with_candle(mut capabilities: Vec<WorkerCapability>) -> Vec<WorkerCapability> {
    capabilities.push(WorkerCapability::Unknown("candle".to_owned()));
    capabilities
}

fn image_caps() -> Vec<WorkerCapability> {
    vec![WorkerCapability::Gpu, WorkerCapability::ImageGenerate]
}

fn image_job_with(payload: Value, requested_gpu: &str) -> CreateJob {
    CreateJob {
        job_type: JobType::ImageGenerate,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(payload),
        requested_gpu: requested_gpu.to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

/// Capabilities a real image GPU worker advertises once it also serves the distinct
/// `image_edit` job type (sc-3513). The synthetic generic descriptor used by these routing tests
/// and the macOS mlx worker (`gpu::mlx_gpu`) carry `image_edit` alongside `image_generate`.
fn image_edit_caps() -> Vec<WorkerCapability> {
    vec![
        WorkerCapability::Gpu,
        WorkerCapability::ImageGenerate,
        WorkerCapability::ImageEdit,
    ]
}

/// A `JobType::ImageEdit` job — "plain Image Edit" (Image Studio/Editor, epic 2427),
/// the sibling of [`image_job_with`] for the edit job type the bug missed (sc-3513).
fn image_edit_job_with(payload: Value, requested_gpu: &str) -> CreateJob {
    CreateJob {
        job_type: JobType::ImageEdit,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(payload),
        requested_gpu: requested_gpu.to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

fn complete_job(store: &JobsStore, job_id: &str) {
    let worker_id = store.get_job(job_id).expect("job loads").worker_id;
    store
        .update_job_progress(
            job_id,
            ProgressUpdate {
                status: JobStatus::Completed,
                stage: ProgressStage::Completed,
                progress: 1.0,
                message: "Done".to_owned(),
                error: None,
                result: Some(Map::new()),
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id,
            },
        )
        .expect("job completes");
}

#[test]
fn mlx_eligible_image_job_defers_from_torch_worker_to_idle_mlx_worker() {
    let store = store("mlx-routing-defer");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "a misty fjord" }),
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses the MLX-eligible job; the idle mlx worker claims it.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    // The mlx worker claims it and runs it in-process.
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn qwen_edit_image_job_defers_to_mlx_worker() {
    let store = store("mlx-routing-qwen-edit");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // Qwen-Image-Edit (sc-3397): an edit_image job with a source routes to the mlx worker.
    let job = store
        .create_job(image_job_with(
            json!({
                "model": "qwen_image_edit_2511",
                "mode": "edit_image",
                "sourceAssetId": "asset_1",
                "prompt": "make it a watercolor painting"
            }),
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses it; the idle mlx worker claims it.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn sensenova_understanding_jobs_defer_to_mlx_worker() {
    // sc-3905: SenseNova-U1 VQA (`image_vqa`) + Document-Studio interleave (`image_interleave`)
    // are served in-process via the concrete `T2iModel`. A worker that advertises the
    // understanding capabilities defers an eligible job to the idle mlx worker, which claims it.
    let understanding_caps = vec![
        WorkerCapability::Gpu,
        WorkerCapability::ImageVqa,
        WorkerCapability::ImageInterleave,
    ];
    let cases = [
        (
            "vqa",
            JobType::ImageVqa,
            json!({ "model": "sensenova_u1_8b", "sourceAssetId": "asset_1", "question": "what is this?" }),
        ),
        (
            "interleave",
            JobType::ImageInterleave,
            json!({ "model": "sensenova_u1_8b_fast", "prompt": "a short illustrated guide" }),
        ),
    ];
    for (label, job_type, payload) in cases {
        let store = store(&format!("mlx-routing-sensenova-{label}"));
        register_gpu_worker(&store, "worker-torch", "mps", understanding_caps.clone());
        register_gpu_worker(&store, "worker-mlx", "mlx", understanding_caps.clone());

        let job = store
            .create_job(CreateJob {
                job_type,
                project_id: Some("project-1".to_owned()),
                project_name: Some("Project 1".to_owned()),
                payload: object(payload),
                requested_gpu: "auto".to_owned(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            })
            .expect("job creates");

        // The synthetic generic descriptor refuses it; the idle mlx worker claims it in-process.
        assert!(
            store
                .claim_portable("worker-torch")
                .expect("torch claim ok")
                .is_none(),
            "{label}: torch worker should defer to the idle mlx worker"
        );
        let claimed = store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .expect("mlx claims the job");
        assert_eq!(claimed.id, job.id, "{label}");
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"), "{label}");
    }
}

#[test]
fn qwen_edit_lightning_image_job_defers_to_mlx_worker() {
    let store = store("mlx-routing-qwen-edit-lightning");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // Qwen-Image-Edit Lightning (sc-3398): the distilled id routes through the same
    // gate as the base edit ids — an edit_image job with a source goes to the mlx worker.
    let job = store
        .create_job(image_job_with(
            json!({
                "model": "qwen_image_edit_2511_lightning",
                "mode": "edit_image",
                "sourceAssetId": "asset_1",
                "prompt": "make it a watercolor painting"
            }),
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn mlx_worker_excluded_from_unsupported_image_job() {
    let store = store("mlx-routing-exclude");
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // edit_image on a Z-Image model without the required source shape is refused by MLX.
    let job = store
        .create_job(image_job_with(
            json!({
                "model": "z_image_turbo",
                "mode": "edit_image",
                "referenceAssetId": "asset_1"
            }),
            "auto",
        ))
        .expect("job creates");

    // The mlx worker must not claim an unsupported image job.
    assert!(store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .is_none());

    // No native lane serves the source-less edit: the shipped candle worker declines it too, and
    // the job remains queued instead of reaching a claimant that would drop the edit.
    register_gpu_worker(&store, "worker-candle", "0", with_candle(image_caps()));
    assert!(store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .is_none());
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn mlx_eligible_image_job_falls_back_to_torch_when_no_mlx_worker() {
    let store = store("mlx-routing-fallback");
    // No mlx worker registered (Windows/Linux, or the mlx worker is down).
    register_gpu_worker(&store, "worker-torch", "cuda:0", with_candle(image_caps()));

    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "a misty fjord" }),
            "auto",
        ))
        .expect("job creates");

    // Legacy warn-mode fixture: the synthetic generic descriptor can claim when no mlx worker is idle.
    // Production has no fallback; unsupported work remains queued.
    let claimed = store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .expect("torch claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("cuda:0"));
}

// epic 3482 / sc-3483 — macOS "MLX-required": a synthetic MPS descriptor never claims an MLX-eligible
// job, and a job no live `mlx` worker takes within the grace window fails terminal with
// `mlx_unavailable` rather than entering the legacy compatibility branch. Ships behind a flag
// (default OFF); the sibling legacy-routing fixtures above pin the OFF behaviour.

/// Backdate a job's `created_at` so the grace sweep treats it as having outlived the
/// window (mirrors how `stale_sweep_*` backdates `last_seen_at`).
fn backdate_job_created_at(store: &JobsStore, job_id: &str) {
    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update jobs set created_at = '2000-01-01T00:00:00Z' where id = ?1",
            params![job_id],
        )
        .expect("job created_at backdates");
}

/// sc-4208 / F-CORE-4: `queue_summary` must derive per-status counts and the
/// active-jobs list from the WHOLE table, not from a newest-500 cap. Before the
/// fix, once a project exceeded 500 jobs the counts silently undercounted and an
/// old still-queued job could fall out of the newest-500 window and vanish from
/// `active_jobs` entirely.
#[test]
fn queue_summary_counts_and_active_jobs_ignore_500_row_cap() {
    let store = store("queue-summary-cap");

    // One old queued job, backdated so it is the OLDEST row by created_at —
    // exactly the row a newest-500 window would evict first.
    let old_queued = store
        .create_job(image_job(object(json!({ "prompt": "oldest queued" }))))
        .expect("old job creates");
    backdate_job_created_at(&store, &old_queued.id);

    // 501 newer jobs so the table exceeds the 500-row cap; mark them completed
    // via raw SQL so the newest-500 window is entirely terminal.
    for i in 0..501 {
        store
            .create_job(image_job(object(
                json!({ "prompt": format!("completed {i}") }),
            )))
            .expect("job creates");
    }
    let connection = Connection::open(store.db_path()).expect("db opens");
    let updated = connection
        .execute(
            "update jobs set status = 'completed' where id != ?1",
            params![old_queued.id],
        )
        .expect("bulk completes newer jobs");
    assert_eq!(updated, 501, "exactly the newer jobs are completed");

    let summary = store.queue_summary().expect("summary computes");

    // Counts come from `group by` over all 502 rows, not a 500-row sample.
    assert_eq!(
        summary.counts.get(&JobStatus::Completed).copied(),
        Some(501)
    );
    assert_eq!(summary.counts.get(&JobStatus::Queued).copied(), Some(1));

    // The old queued job survives in active_jobs despite 501 newer terminal rows.
    assert_eq!(summary.active_jobs.len(), 1);
    assert_eq!(summary.active_jobs[0].id, old_queued.id);
}

#[test]
fn mlx_required_defers_eligible_job_even_with_no_idle_mlx_worker() {
    let store = store("mlx-required-defer");
    // The only `mlx` worker is busy with another job — no idle `mlx` worker to take this one, so
    // the flag-OFF soft deferral (idle mlx worker only) would let the non-mlx worker claim it.
    // With the flag ON the non-mlx worker yields unconditionally ("never off-MLX" on Mac).
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());
    let busy = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "the mlx worker's current job" }),
            "auto",
        ))
        .expect("busy job creates");
    assert_eq!(
        store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .expect("mlx claims its current job")
            .id,
        busy.id
    );
    register_gpu_worker(&store, "worker-candle", "0", with_candle(image_caps()));
    store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "a misty fjord" }),
            "auto",
        ))
        .expect("job creates");

    let (claimed, decision) = store
        .claim_portable_routed("worker-candle", true)
        .expect("claim ok");
    assert!(
        claimed.is_none(),
        "a non-mlx worker must not claim the MLX-eligible job when mlx is required"
    );
    let decision = decision.expect("a routing decision is reported");
    assert_eq!(decision.decision, "deferred_to_mlx");
}

#[test]
fn mlx_required_fails_stranded_eligible_job_when_no_live_mlx_worker() {
    let store = store("mlx-required-strand");
    register_gpu_worker(&store, "worker-mps", "mps", image_caps());
    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");
    backdate_job_created_at(&store, &job.id);

    let failed = store.fail_stranded_mlx_jobs(true, 90).expect("sweep ok");
    assert_eq!(failed.len(), 1, "the stranded MLX-eligible job is failed");
    assert_eq!(failed[0].id, job.id);
    assert_eq!(failed[0].status, JobStatus::Failed);
    assert!(
        failed[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("mlx_unavailable"),
        "error names the mlx_unavailable cause: {:?}",
        failed[0].error
    );
    // The terminal transition is persisted, not just reported.
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Failed
    );
}

#[test]
fn mlx_required_does_not_fail_when_a_live_mlx_worker_is_present() {
    let store = store("mlx-required-live");
    // A live `mlx` worker exists (just registered → recent heartbeat); the job waits for
    // it instead of being failed — covers the "mlx worker merely busy" case.
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());
    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");
    backdate_job_created_at(&store, &job.id);

    let failed = store.fail_stranded_mlx_jobs(true, 90).expect("sweep ok");
    assert!(failed.is_empty(), "a live mlx worker keeps the job queued");
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn fail_stranded_mlx_jobs_is_noop_when_not_required() {
    let store = store("mlx-required-off");
    register_gpu_worker(&store, "worker-mps", "mps", image_caps());
    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");
    backdate_job_created_at(&store, &job.id);

    // Flag off (Windows/Linux/Docker, Mac pre-cutover): the sweep never fails anything.
    let failed = store.fail_stranded_mlx_jobs(false, 90).expect("sweep ok");
    assert!(failed.is_empty());
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn mlx_required_still_lets_a_non_mlx_worker_claim_a_non_eligible_job() {
    // 3483 only gates MLX-*eligible* jobs. A 14B Wan MoE `extend_clip` has no MLX keyframe path
    // (not eligible) but is served by the candle Wan-VACE lane, so the candle worker can still
    // claim it with mlx required — surfacing MLX-unsupported work as a loud `mlx_unsupported`
    // failure is sc-3484's job, not this slice's. A live mlx worker is registered so the claim
    // has an MLX home it could have deferred to.
    let store = store("mlx-required-noneligible");
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());
    register_gpu_worker(&store, "worker-candle", "0", with_candle(video_caps()));
    let job = store
        .create_job(video_job_typed(
            JobType::VideoExtend,
            json!({ "model": "wan_2_2_t2v_14b", "mode": "extend_clip", "sourceClipAssetId": "left" }),
            "auto",
        ))
        .expect("job creates");

    let claimed = store
        .claim_portable_routed("worker-candle", true)
        .expect("claim ok")
        .0
        .expect("candle claims the non-eligible job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("0"));
}

// epic 5483 / sc-5502 — the off-Mac candle twin of the MLX sweeps: the `candle_supported` oracle
// (inverse of the candle eligibility predicates) + `fail_unsupported_candle_jobs` (enforce) +
// `fail_stranded_candle_jobs` (grace). The candle worker is identified by the `candle` marker
// capability (`WorkerCapability::Unknown("candle")`), not a `gpu_id` — it runs on a real CUDA index.

fn register_candle_worker(store: &JobsStore, worker_id: &str) {
    register_gpu_worker(
        store,
        worker_id,
        "0",
        vec![
            WorkerCapability::Gpu,
            WorkerCapability::ImageGenerate,
            WorkerCapability::Unknown("candle".to_owned()),
        ],
    );
}

#[test]
fn candle_supported_accepts_eligible_and_in_process_jobs() {
    let store = store("candle-oracle-ok");
    // A candle-eligible txt2img → supported (consistent with candle routing by construction).
    let eligible = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );
    assert!(candle_supported(&eligible).is_ok());
    // A plain LTX text-to-video request remains candle-eligible when it carries a user LoRA. This is
    // the exact shape that previously reached the enforce sweep and failed as `candle_unsupported`.
    let ltx_lora = job_of(
        &store,
        JobType::VideoGenerate,
        json!({
            "model": "ltx_2_3",
            "mode": "text_to_video",
            "prompt": "p",
            "loras": [{ "id": "ltx_style", "path": "loras/style.safetensors" }],
        }),
    );
    assert!(candle_supported(&ltx_lora).is_ok());
    // In-process job types run off-Mac on native Rust lanes.
    let download = job_of(&store, JobType::ModelDownload, json!({ "repo": "x/y" }));
    assert!(candle_supported(&download).is_ok());
    let refine = job_of(&store, JobType::PromptRefine, json!({ "prompt": "p" }));
    assert!(candle_supported(&refine).is_ok());
}

#[test]
fn candle_supported_rejects_unsupported_strict_pose() {
    // The sc-5968 case generalized: Chroma + poses has no candle strict-pose lane, so the
    // candle/CUDA flow can't serve it — it must fail loudly off-Mac, not silently render an
    // unconditioned T2I. SDXL is no longer a valid unsupported sentinel: sc-20747 added its native
    // OpenPose lane on both MLX and Candle.
    let store = store("candle-oracle-pose");
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "chroma1_base", "prompt": "p", "advanced": { "poses": [{ "id": "p" }] } }),
    );
    let reason = candle_supported(&job).unwrap_err();
    assert_eq!(reason.model.as_deref(), Some("chroma1_base"));
    assert!(reason.feature.contains("strict-pose"));
    assert!(reason
        .candle_error_message()
        .starts_with("candle_unsupported:"));
    let message = reason.candle_error_message();
    for model in [
        "sdxl",
        "qwen_image",
        "kolors",
        "z_image_turbo",
        "z_image",
        "flux2_dev",
        "flux_dev",
    ] {
        assert!(
            message.contains(model),
            "strict-pose gap should name supported Candle family {model}: {message}"
        );
    }
}

#[test]
fn mac_rust_supported_classifies_every_sensenova_id_as_the_same_strict_pose_gap() {
    for model in [
        "sensenova_u1_8b",
        "sensenova_u1_8b_infographic_v2",
        "sensenova_u1_8b_infographic_v3",
        "sensenova_u1_8b_fast",
        "sensenova_u1_8b_infographic_v2_fast",
        "sensenova_u1_8b_infographic_v3_fast",
    ] {
        let store = store(&format!("sensenova-strict-pose-{model}"));
        let job = job_of(
            &store,
            JobType::ImageGenerate,
            json!({
                "model": model,
                "prompt": "p",
                "advanced": { "poses": [{ "id": "pose-1" }] }
            }),
        );
        let reason = mac_rust_supported(&job).expect_err("strict pose is not MLX-supported");
        assert_eq!(reason.model.as_deref(), Some(model));
        assert_eq!(
            reason.feature, "strict pose (ControlNet)",
            "{model} should hit the strict-pose gap, not a generic model gap"
        );
    }
}

#[test]
fn a_lossy_attention_job_is_a_typed_mac_gap_and_candle_supported() {
    // SW-6132: the INT8 QK / Sol-Attn kernels exist only in the candle runtime. An image or video
    // job that opts in is never MLX-claimed and is a named Mac gap for every model (including one
    // MLX otherwise serves), while the candle oracle still serves it.
    for (job_type, model) in [
        (JobType::ImageGenerate, "krea_2_turbo"),
        (JobType::ImageGenerate, "flux_dev"),
        (JobType::VideoGenerate, "wan_2_2"),
    ] {
        let store = store(&format!("lossy-attention-{model}"));
        let lossy = job_of(
            &store,
            job_type.clone(),
            json!({
                "model": model,
                "prompt": "p",
                "advanced": { "lossyAttention": { "int8": {} } }
            }),
        );
        let reason = mac_rust_supported(&lossy).expect_err("lossy attention is CUDA-only");
        assert_eq!(reason.model.as_deref(), Some(model));
        assert_eq!(reason.feature, "lossy attention (advanced.lossyAttention)");
        // The same job without the opt-in is not this gap.
        let plain = job_of(
            &store,
            job_type,
            json!({ "model": model, "prompt": "p", "advanced": {} }),
        );
        if let Err(reason) = mac_rust_supported(&plain) {
            assert_ne!(reason.feature, "lossy attention (advanced.lossyAttention)");
        }
    }
}

#[test]
fn candle_supported_flags_a_torch_only_image_model() {
    // `pulid_flux_dev` plain txt2img is unsupported off-Mac: its ONLY candle lane is the bespoke
    // character-reference path (`pulid_flux_candle_eligible`, which needs character_image + a
    // referenceAssetId), so a PLAIN txt2img prompt has no candle route and it is not in
    // CANDLE_ROUTED_MODELS — the candle/CUDA oracle must flag it as an unsupported image model off-Mac.
    // (`bernini_image` used to be the example here but is now candle-routed — sc-10996, epic 6562; the
    // base `sana_1600m` was the example next but is now candle-routed too — sc-11780, epic 8485; then
    // `sana_sprint_1600m`, but the CFG-free SANA-Sprint distill is candle-routed too now — sc-11781,
    // epic 8485. PuLID-FLUX's reference-less txt2img shape is the remaining unsupported representative.)
    let store = store("candle-oracle-torch-model");
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "pulid_flux_dev", "prompt": "p" }),
    );
    let reason = candle_supported(&job).unwrap_err();
    assert_eq!(reason.model.as_deref(), Some("pulid_flux_dev"));
    assert!(reason
        .candle_error_message()
        .starts_with("candle_unsupported:"));
}

/// sc-24109 retires sc-24108's "macOS-only model" refusal for `qwen_image_2_1`: the native
/// Candle/CUDA port serves the id off-Mac, so a candle worker CLAIMS a plain 2.1 text-to-image job
/// through the same oracle that used to refuse it.
///
/// This is the one assertion that cannot be made from the routing tables alone — `candle_supported`
/// is the gate an off-Mac worker actually consults, and a refusal here is what would leave the job
/// terminal-failed on a Windows/Linux host no matter what the catalog said. The negative half is
/// the discriminator: not only is the job claimed, none of the retired refusal's wording can still
/// reach a user.
#[test]
fn candle_claims_qwen_image_2_1_text_to_image_off_mac() {
    let store = store("candle-oracle-qwen-2-1");
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "qwen_image_2_1", "prompt": "a lighthouse" }),
    );
    assert!(
        candle_supported(&job).is_ok(),
        "an off-Mac worker must claim a plain Qwen Image 2.1 txt2img job (sc-24109)"
    );

    // A reference-conditioned request is claimed too (sc-24110): the Candle port declares the same
    // `Reference` / `ReferenceRgba` / `MultiReference` conditioning as MLX, and the lane is keyed
    // on the ordered reference list, never the mode — so the manifest's `image_to_image` shape (a
    // plain request carrying a `referenceAssetId`) is claimed off-Mac exactly as on a Mac.
    let conditioned = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "qwen_image_2_1", "prompt": "p", "referenceAssetId": "ref_1" }),
    );
    assert!(
        candle_supported(&conditioned).is_ok(),
        "an off-Mac worker must claim a reference-conditioned Qwen Image 2.1 job"
    );

    // A carrier 2.1 does not declare (a pose set) is still refused — for the CARRIER, not for a
    // platform boundary that no longer exists, so the reason names something the user can act on.
    let posed = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "qwen_image_2_1", "prompt": "p", "advanced": { "poses": [{ "id": "p" }] } }),
    );
    let reason = candle_supported(&posed).unwrap_err();
    assert_eq!(reason.model.as_deref(), Some("qwen_image_2_1"));
    let message = reason.candle_error_message();
    assert!(message.starts_with("candle_unsupported:"));
    assert!(
        !message.contains("only on the native MLX backend"),
        "the retired macOS-only refusal must be unreachable: {message}"
    );
}

#[test]
fn candle_required_enforce_fails_unsupported_job() {
    let store = store("candle-enforce");
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "chroma1_base", "prompt": "p", "advanced": { "poses": [{ "id": "p" }] } }),
    );
    // Warn mode (enforce = false): no-op; the unsupported job stays queued.
    let warn = store
        .fail_unsupported_candle_jobs(true, false)
        .expect("sweep ok");
    assert!(warn.is_empty());
    assert_eq!(
        store.get_job(&job.id).expect("loads").status,
        JobStatus::Queued
    );
    // Off (candle not required): no-op even with enforce requested.
    assert!(store
        .fail_unsupported_candle_jobs(false, true)
        .expect("sweep ok")
        .is_empty());
    // Enforce: the unsupported job fails terminal with candle_unsupported.
    let failed = store
        .fail_unsupported_candle_jobs(true, true)
        .expect("sweep ok");
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].0.id, job.id);
    assert_eq!(failed[0].0.status, JobStatus::Failed);
    assert!(failed[0]
        .0
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("candle_unsupported"));
    assert_eq!(
        store.get_job(&job.id).expect("loads").status,
        JobStatus::Failed
    );
}

#[test]
fn candle_required_enforce_leaves_eligible_job_queued() {
    // Partition: a candle-eligible job is Ok in the oracle, so the enforce sweep never touches it.
    let store = store("candle-enforce-eligible");
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );
    let failed = store
        .fail_unsupported_candle_jobs(true, true)
        .expect("sweep ok");
    assert!(failed.is_empty());
    assert_eq!(
        store.get_job(&job.id).expect("loads").status,
        JobStatus::Queued
    );
}

#[test]
fn candle_required_fails_stranded_eligible_job_when_no_live_candle_worker() {
    let store = store("candle-strand");
    // A synthetic generic GPU descriptor exists, but no candle worker; the candle-eligible job strands.
    register_gpu_worker(&store, "worker-torch", "0", image_caps());
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );
    backdate_job_created_at(&store, &job.id);

    let failed = store.fail_stranded_candle_jobs(true, 90).expect("sweep ok");
    assert_eq!(
        failed.len(),
        1,
        "the stranded candle-eligible job is failed"
    );
    assert_eq!(failed[0].id, job.id);
    assert_eq!(failed[0].status, JobStatus::Failed);
    assert!(
        failed[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("candle_unavailable"),
        "error names the candle_unavailable cause: {:?}",
        failed[0].error
    );
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Failed
    );
}

#[test]
fn candle_required_does_not_fail_when_a_live_candle_worker_is_present() {
    let store = store("candle-strand-live");
    // A live candle worker exists (just registered → recent heartbeat); the job waits for it
    // instead of being failed — covers the "candle worker merely busy" case.
    register_candle_worker(&store, "worker-candle");
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );
    backdate_job_created_at(&store, &job.id);

    let failed = store.fail_stranded_candle_jobs(true, 90).expect("sweep ok");
    assert!(
        failed.is_empty(),
        "a live candle worker keeps the job queued"
    );
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

/// sc-16260: an UNHEALTHY candle worker must keep candle-eligible work QUEUED, not let the grace
/// sweep terminally fail it.
///
/// This is the trap the capability-withholding design walks straight into. The withheld set drops
/// every job capability, and if it dropped the `candle` LANE MARKER too, `fail_stranded_candle_jobs`
/// would see no live candle worker, conclude candle is unavailable, and fail every queued
/// candle-eligible job after the grace window with `candle_unavailable: ... confirm the candle
/// worker is running` — a message that is both wrong (it IS running) and silent about the driver.
/// `SCENEWORKS_CANDLE_REQUIRED=1` ships in docker-compose, the Dockerfile and the desktop, so that
/// is the default path for exactly the lane this story targets: it would have converted "one job
/// fails at a time with the real CUDA error" into "all of them fail at once with a misleading one".
///
/// Hence the marker survives the withholding, and this pins it from the store's side.
#[test]
fn an_unhealthy_candle_worker_keeps_stranded_jobs_queued() {
    let store = store("candle-strand-unhealthy");
    // Exactly what `with_candle_capabilities` advertises for an unusable GPU: the lane marker and
    // no job capability at all.
    register_gpu_worker(
        &store,
        "worker-candle",
        "0",
        vec![
            WorkerCapability::Placeholder,
            WorkerCapability::Gpu,
            WorkerCapability::Unknown("nvidia".to_owned()),
            WorkerCapability::Unknown("candle".to_owned()),
        ],
    );
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-candle".to_owned(),
            status: WorkerStatus::Unhealthy,
            current_job_id: None,
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: Some("reboot onto the staged driver".to_owned()),
        })
        .expect("unhealthy heartbeat succeeds");

    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );
    backdate_job_created_at(&store, &job.id);

    let failed = store.fail_stranded_candle_jobs(true, 90).expect("sweep ok");
    assert!(
        failed.is_empty(),
        "an unhealthy candle worker is still a candle host — its queued work must WAIT for the          driver to be fixed, not be failed as candle_unavailable: {failed:?}"
    );
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued,
        "the job must remain queued for a host that gets fixed"
    );
    // And the worker still claims nothing, so "queued" does not quietly become "claimed and failed".
    assert!(
        store
            .claim_portable("worker-candle")
            .expect("claim query succeeds")
            .is_none(),
        "the unhealthy worker must not claim the job it is keeping queued"
    );
}

#[test]
fn candle_stranded_sweep_partitions_and_is_noop_when_off() {
    let store = store("candle-strand-partition");
    // No candle worker. An UNSUPPORTED job (Chroma + poses) is not candle-eligible, so the stranded
    // sweep leaves it for the enforce sweep — the two partition the queue.
    let unsupported = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "chroma1_base", "prompt": "p", "advanced": { "poses": [{ "id": "p" }] } }),
    );
    backdate_job_created_at(&store, &unsupported.id);
    let failed = store.fail_stranded_candle_jobs(true, 90).expect("sweep ok");
    assert!(
        failed.is_empty(),
        "stranded sweep only fails candle-eligible jobs"
    );
    assert_eq!(
        store.get_job(&unsupported.id).expect("loads").status,
        JobStatus::Queued
    );
    // And the whole sweep is a no-op when candle is not required (today's off-Mac default).
    let eligible = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );
    backdate_job_created_at(&store, &eligible.id);
    assert!(store
        .fail_stranded_candle_jobs(false, 90)
        .expect("sweep ok")
        .is_empty());
    assert_eq!(
        store.get_job(&eligible.id).expect("loads").status,
        JobStatus::Queued
    );
}

// sc-19570 — the PLATFORM-reachability sweep. The store-level twin of the API guards in
// `apps/rust-api/src/tests/jobs.rs`: those prove the HTTP contract is platform-independent and the
// job terminates; these pin the mechanism's exact reach.

/// The sweep fails an MLX-only video job off-Mac, IMMEDIATELY and with a named reason, and leaves
/// it alone on a Mac.
///
/// No `backdate_job_created_at` anywhere in this test, unlike every `fail_stranded_*` sibling
/// above, and that is the point: those sweeps hold a grace window because their gap is transient (a
/// worker that has not checked in yet). This gap is structural — no worker that could claim the job
/// can register on this OS at all — so waiting would only extend the hang. A future edit that adds
/// a grace window here turns this red.
#[test]
fn platform_sweep_fails_an_mlx_only_video_job_off_mac_immediately() {
    let store = store("platform-unreachable-offmac");
    // `krea_realtime_14b`, not `ltx_2_3`. This test needs a pair that is MLX-claimable and
    // candle-unclaimable, and sc-19570 originally used LTX because that held on the epic branch.
    // Syncing `main` gave the LTX pair a real candle lane (`candle_video_engine_id` resolves it to
    // `ltx_2_3_distilled`), so the old pair is now candle-SERVED and the sweep is correctly inert on
    // it — the assertion below would fail for the right reason. Krea Realtime has no
    // `candle-gen-krea-realtime` at all, so it is still MLX-only; it is one of the seven pairs left
    // in `MLX_ONLY_ADVERTISED_PAIRS` after that same sync.
    let job = job_of(
        &store,
        JobType::VideoGenerate,
        json!({ "model": "krea_realtime_14b", "mode": "image_to_video", "sourceAssetId": "img-1", "prompt": "p" }),
    );

    // macOS FIRST, on the very same job: the MLX engine renders this pair, so the sweep must be
    // inert there. Asserting it before the off-Mac arm means a sweep that failed everything cannot
    // reach the interesting assertion at all.
    assert!(store
        .fail_platform_unreachable_jobs("macos")
        .expect("sweep ok")
        .is_empty());
    assert!(store
        .fail_platform_unreachable_jobs("darwin")
        .expect("sweep ok")
        .is_empty());
    assert_eq!(
        store.get_job(&job.id).expect("loads").status,
        JobStatus::Queued
    );

    let failed = store
        .fail_platform_unreachable_jobs("windows")
        .expect("sweep ok");
    assert_eq!(failed.len(), 1, "the unreachable job is failed");
    assert_eq!(failed[0].id, job.id);
    assert_eq!(failed[0].status, JobStatus::Failed);
    // WHICH error. `is_err()`-shaped assertions are satisfied by the wrong failure, and the three
    // neighbouring causes describe situations with different remedies — `candle_unavailable` and
    // `mlx_unavailable` say "start the worker", `*_unsupported` says "port the surface". This one
    // says "there is nothing to start and nothing to enable".
    let error = failed[0].error.as_deref().unwrap_or_default();
    assert!(
        error.starts_with("platform_unreachable: "),
        "error names its own cause: {error:?}"
    );
    for foreign in [
        "candle_unavailable",
        "mlx_unavailable",
        "candle_unsupported",
        "mlx_unsupported",
    ] {
        assert!(
            !error.contains(foreign),
            "the platform reason must not be confusable with {foreign}: {error}"
        );
    }
    assert!(
        error.contains("krea_realtime_14b")
            && error.contains("image_to_video")
            && error.contains("windows"),
        "the reason names the model, the mode and the host: {error}"
    );
    assert_eq!(
        store.get_job(&job.id).expect("loads").status,
        JobStatus::Failed,
        "the transition is persisted, not just reported"
    );
    // Idempotent: a second pass finds nothing, because the row is no longer `queued`.
    assert!(store
        .fail_platform_unreachable_jobs("linux")
        .expect("sweep ok")
        .is_empty());
}

/// **THE SCOPING GUARD.** The sweep must touch ONLY the four video job types.
///
/// `video_request_is_candle_eligible` answers `false` for every other job type — its match arm is
/// literally `_ => false` — so a sweep that skipped the job-type filter would read "unreachable"
/// for an image, training or upscale job and fail the entire off-Mac queue on the first claim.
/// That is a far worse defect than the one sc-19570 fixes, and nothing about the reachability
/// predicate's own signature prevents it.
///
/// Every job below is created queued, swept on `windows`, and must survive.
#[test]
fn platform_sweep_never_touches_a_non_video_or_candle_served_job() {
    let store = store("platform-unreachable-scope");
    let survivors = [
        // Non-video: the candle lane runs all of these off-Mac.
        job_of(
            &store,
            JobType::ImageGenerate,
            json!({ "model": "z_image_turbo", "prompt": "p" }),
        ),
        job_of(
            &store,
            JobType::ImageUpscale,
            json!({ "model": "z_image_turbo", "prompt": "p" }),
        ),
        job_of(
            &store,
            JobType::LoraTrain,
            json!({ "model": "z_image_turbo", "prompt": "p" }),
        ),
        // Video, but candle-SERVED off-Mac — the half a too-broad sweep would break.
        job_of(
            &store,
            JobType::VideoGenerate,
            json!({ "model": "wan_2_2", "mode": "text_to_video", "prompt": "p" }),
        ),
        job_of(
            &store,
            JobType::VideoExtend,
            json!({ "model": "wan_2_2", "mode": "extend_clip", "sourceClipAssetId": "clip-1", "prompt": "p" }),
        ),
        job_of(
            &store,
            JobType::PersonReplace,
            json!({ "model": "wan_2_2", "mode": "replace_person", "sourceClipAssetId": "clip-1", "personTrackId": "t-1", "characterId": "c-1", "prompt": "p" }),
        ),
    ];

    let failed = store
        .fail_platform_unreachable_jobs("windows")
        .expect("sweep ok");
    assert!(
        failed.is_empty(),
        "the sweep reached outside the four video job types or refused a candle-served pair: {:?}",
        failed
            .iter()
            .map(|job| (job.job_type.as_str(), job.error.clone()))
            .collect::<Vec<_>>()
    );
    for job in &survivors {
        assert_eq!(
            store.get_job(&job.id).expect("loads").status,
            JobStatus::Queued,
            "{} must stay claimable off-Mac",
            job.job_type.as_str()
        );
    }

    // …and the sweep is not simply inert: an unreachable job in the SAME store, on the same pass,
    // is still failed. Without this arm every assertion above would pass on a no-op.
    // Krea Realtime rather than LTX, for the reason spelled out in
    // `platform_sweep_fails_an_mlx_only_video_job_off_mac_immediately`: syncing `main` gave the LTX
    // pair a candle lane, so an LTX job is no longer stranded off-Mac and this arm would assert a
    // no-op — the precise failure it exists to prevent.
    let stranded = job_of(
        &store,
        JobType::VideoGenerate,
        json!({ "model": "krea_realtime_14b", "mode": "image_to_video", "sourceAssetId": "img-1", "prompt": "p" }),
    );
    let failed = store
        .fail_platform_unreachable_jobs("windows")
        .expect("sweep ok");
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert_eq!(failed[0].id, stranded.id);
}

/// A claim-time sweep must read payload JSON only for rows its durable routing
/// headers have already proven unreachable. In particular, a large queued
/// prefix of reachable video and non-video work cannot turn each worker poll
/// into an unbounded payload-hydration pass.
#[test]
fn platform_sweep_hydrates_only_platform_unreachable_video_candidates() {
    let store = store("platform-unreachable-bounded-hydration");
    let mut survivors = Vec::new();
    for index in 0..80 {
        survivors.push(job_of(
            &store,
            JobType::ImageGenerate,
            json!({ "model": "z_image_turbo", "prompt": format!("image {index}") }),
        ));
        survivors.push(job_of(
            &store,
            JobType::VideoGenerate,
            json!({ "model": "wan_2_2", "mode": "text_to_video", "prompt": format!("video {index}") }),
        ));
    }
    let unreachable = job_of(
        &store,
        JobType::VideoGenerate,
        json!({ "model": "krea_realtime_14b", "mode": "image_to_video", "sourceAssetId": "img-1", "prompt": "p" }),
    );

    let failed = store
        .fail_platform_unreachable_jobs("windows")
        .expect("sweep ok");
    assert_eq!(failed.len(), 1, "only the unreachable video row fails");
    assert_eq!(failed[0].id, unreachable.id);
    assert_eq!(
        store.last_platform_reachability_sweep(),
        sceneworks_core::jobs_store::PlatformReachabilitySweepStats {
            candidate_rows_scanned: 1,
            snapshots_hydrated: 1,
        },
        "reachable/non-video queued rows stay header-only regardless of prefix size"
    );
    for job in survivors {
        assert_eq!(
            store.get_job(&job.id).expect("loads").status,
            JobStatus::Queued,
            "reachable/non-video rows remain untouched"
        );
    }
}

/// The sweep fires **regardless of worker presence**, which is what separates it from
/// `fail_stranded_candle_jobs` and is the reason that sweep could never have covered this case.
///
/// A live, healthy candle worker is registered here. `fail_stranded_candle_jobs` returns early the
/// moment it sees one — correctly: the job is not unserved, it is unclaimable — and that early
/// return is exactly why the twenty measured pairs hung on real Windows deployments, which do run
/// a candle worker. Asserting both sweeps against the same store makes the division explicit.
#[test]
fn platform_sweep_fires_even_with_a_live_candle_worker_that_will_never_claim() {
    let store = store("platform-unreachable-live-worker");
    register_candle_worker(&store, "worker-candle");
    let job = job_of(
        &store,
        JobType::VideoGenerate,
        // Krea Realtime remains macOS-only, so a live generic Candle worker cannot rescue it.
        json!({
            "model": "krea_realtime_14b",
            "mode": "image_to_video",
            "sourceAssetId": "img-1",
            "prompt": "p"
        }),
    );
    backdate_job_created_at(&store, &job.id);

    // The pre-existing sweep declines — a live candle worker exists, so as far as it is concerned
    // the job is simply waiting. This is the false-negative sc-19570 had to work around.
    assert!(
        store
            .fail_stranded_candle_jobs(true, 90)
            .expect("sweep ok")
            .is_empty(),
        "fail_stranded_candle_jobs cannot see this class — that is why a second sweep exists"
    );
    assert_eq!(
        store.get_job(&job.id).expect("loads").status,
        JobStatus::Queued
    );

    let failed = store
        .fail_platform_unreachable_jobs("windows")
        .expect("sweep ok");
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert_eq!(failed[0].id, job.id);
    assert_eq!(failed[0].status, JobStatus::Failed);
}

// epic 3482 / sc-3484 — mac_rust_supported oracle (the inverse of the eligibility predicates)
// + the enforce sweep that fails unsupported jobs terminal with `mlx_unsupported`.

fn job_of(store: &JobsStore, job_type: JobType, payload: Value) -> JobSnapshot {
    store
        .create_job(CreateJob {
            job_type,
            project_id: Some("project-1".to_owned()),
            project_name: Some("Project 1".to_owned()),
            payload: object(payload),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("job creates")
}

#[test]
fn mac_rust_supported_accepts_eligible_and_mlx_agnostic_jobs() {
    let store = store("oracle-ok");
    // MLX-eligible generation → supported (consistent with routing by construction).
    let eligible = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );
    assert!(mac_rust_supported(&eligible).is_ok());
    // Chroma text-to-image (epic 3531 / sc-3843) is now MLX-eligible on every variant.
    for id in ["chroma1_hd", "chroma1_base", "chroma1_flash"] {
        let chroma = job_of(
            &store,
            JobType::ImageGenerate,
            json!({ "model": id, "prompt": "p" }),
        );
        assert!(
            mac_rust_supported(&chroma).is_ok(),
            "{id} should be MLX-eligible"
        );
    }
    // MLX-agnostic job types run in-process with no Python torch dependency.
    let download = job_of(&store, JobType::ModelDownload, json!({ "repo": "x/y" }));
    assert!(mac_rust_supported(&download).is_ok());
    let refine = job_of(&store, JobType::PromptRefine, json!({ "prompt": "p" }));
    assert!(mac_rust_supported(&refine).is_ok());
}

#[test]
fn mac_capabilities_features_agree_with_the_rust_oracle() {
    // sc-4206 (F-CORE-2): a feature the Mac UI gates must agree with what
    // mac_rust_supported refuses for the corresponding job type — "what the UI hides
    // can never drift from what routing refuses". poseFromPhoto/PoseDetect was the
    // drift this guards (DWPose is ported to Rust, sc-3487).
    let store = store("capabilities-oracle-agreement");
    let features = mac_capabilities("darwin", true).features;
    for (feature, job_type) in [
        ("poseFromPhoto", JobType::PoseDetect),
        ("personDetect", JobType::PersonDetect),
    ] {
        let supported = features
            .get(feature)
            .unwrap_or_else(|| panic!("{feature} capability is present"))
            .supported;
        let job = job_of(&store, job_type, json!({}));
        assert_eq!(
            supported,
            mac_rust_supported(&job).is_ok(),
            "{feature} capability must agree with its mac_rust_supported job-type arm"
        );
    }
}

#[test]
fn mac_rust_supported_flags_an_unported_image_model_as_needing_a_port_epic() {
    let store = store("oracle-torch-model");
    // Every shipping image model now has a Rust/MLX engine and is in `MLX_ROUTED_MODELS`, so none
    // reaches the whole-model torch-only classifier anymore: z_image_edit (epic 3529 / sc-3923),
    // Kolors (epic 3090 / sc-3875), pulid_flux_dev (epic 3069 / sc-3344), instantid_realvisxl
    // (sc-3345), SenseNova-U1 (epic 3180 / sc-3900 + sc-3905), and finally Lens / Lens-Turbo
    // (epic 3164 / sc-5105) — the LAST whole-model torch-only image family. The torch-only gap path
    // now only fires for a hypothetical *unported* model id; lacking a dedicated port epic, the
    // oracle flags it `mlx_unsupported` and reports "needs an epic" (suggested_epic None — epic 3482
    // policy: file a porting epic + drop on Mac until it lands).
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "unported_image_model", "prompt": "p" }),
    );
    let reason = mac_rust_supported(&job).unwrap_err();
    assert_eq!(reason.model.as_deref(), Some("unported_image_model"));
    assert_eq!(reason.suggested_epic.as_deref(), None);
    assert!(reason.error_message().starts_with("mlx_unsupported:"));
}

#[test]
fn mac_rust_supported_instantid_full_surface_ok() {
    let store = store("oracle-instantid");
    // The full InstantID surface is native on Mac: identity (sc-3345), angle set (sc-3345),
    // pose-library mode + face-restore (sc-3381, #193 engine). All character_image + reference
    // shapes are supported.
    for advanced in [
        json!({}),
        json!({ "angleSet": true }),
        json!({ "poses": [{ "id": "a" }] }),
        json!({ "faceRestore": true }),
        json!({ "poses": [{ "id": "a" }], "faceRestore": true }),
    ] {
        let job = job_of(
            &store,
            JobType::ImageGenerate,
            json!({
                "model": "instantid_realvisxl",
                "mode": "character_image",
                "referenceAssetId": "asset_1",
                "prompt": "p",
                "advanced": advanced,
            }),
        );
        assert!(
            mac_rust_supported(&job).is_ok(),
            "InstantID character_image should be MLX-supported"
        );
    }
}

#[test]
fn mac_rust_supported_bernini_image_t2i_and_i2i() {
    // Bernini still-image companion (epic 4699 / sc-5424): the `bernini_image` id routes its t2i +
    // i2i jobs to the in-process Rust worker (same `engine_id:"bernini"`, `frames:1`).
    let store = store("oracle-bernini-image");
    // Plain text-to-image → supported.
    let t2i = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "bernini_image", "prompt": "p" }),
    );
    assert!(
        mac_rust_supported(&t2i).is_ok(),
        "bernini_image t2i should be MLX-supported"
    );
    // i2i (`edit_image`) WITH a source → supported (the source becomes the engine's Reference).
    let i2i = job_of(
        &store,
        JobType::ImageGenerate,
        json!({
            "model": "bernini_image",
            "mode": "edit_image",
            "sourceAssetId": "asset_1",
            "prompt": "p",
        }),
    );
    assert!(
        mac_rust_supported(&i2i).is_ok(),
        "bernini_image i2i with a source should be MLX-supported"
    );
    // `edit_image` WITHOUT a source has nothing to edit → not routed (mirrors z_image_edit). The
    // oracle flags it rather than silently degrading to t2i against a dropped source.
    let i2i_no_source = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "bernini_image", "mode": "edit_image", "prompt": "p" }),
    );
    assert!(
        mac_rust_supported(&i2i_no_source).is_err(),
        "bernini_image edit_image without a source must not be MLX-eligible"
    );
}

#[test]
fn mac_rust_supported_names_qwen_strict_pose_and_lycoris() {
    let store = store("oracle-features");
    // Strict-pose ControlNet on Qwen is now Rust/MLX (epic 3401 / sc-3575).
    let pose = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "qwen_image", "prompt": "p", "advanced": { "poses": [{ "x": 1 }] } }),
    );
    assert!(mac_rust_supported(&pose).is_ok());
    // Third-party LyCORIS now applies on every MLX provider (epic 3641: core sc-3642/3643 +
    // SDXL/Wan/LTX sc-3671) → no longer a gap, runs on the Rust/MLX flow.
    let lycoris = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "sdxl", "prompt": "p", "loras": [{ "networkType": "lycoris" }] }),
    );
    assert!(mac_rust_supported(&lycoris).is_ok());
}

#[test]
fn mac_rust_supported_names_infra_job_types() {
    let store = store("oracle-infra");
    // Person detection + tracking are ported to the Rust worker (sc-3488 /
    // sc-3633/3634/3709): native-MLX YOLO11 + SORT/ByteTrack + SAM2 segmentation → both
    // supported. (replace_person end-to-end still needs epic 3040 — asserted below.)
    let person_detect = job_of(&store, JobType::PersonDetect, json!({}));
    assert!(mac_rust_supported(&person_detect).is_ok());
    let person_track = job_of(&store, JobType::PersonTrack, json!({}));
    assert!(mac_rust_supported(&person_track).is_ok());
    // replace_person → native Wan-VACE is supported on a replace-capable MLX video model
    // (sc-3521); a replace_person job on a model with no native video engine remains queued.
    let replace_mlx = job_of(
        &store,
        JobType::PersonReplace,
        json!({ "model": "wan_2_2", "mode": "replace_person" }),
    );
    assert!(mac_rust_supported(&replace_mlx).is_ok());
    let replace = job_of(&store, JobType::PersonReplace, json!({}));
    let replace_reason = mac_rust_supported(&replace).unwrap_err();
    assert!(replace_reason
        .suggested_epic
        .as_deref()
        .is_some_and(|epic| epic.contains("epic 3040")));
    // DWPose pose detection is ported to the Rust worker (sc-3487) → supported.
    let pose = job_of(&store, JobType::PoseDetect, json!({}));
    assert!(mac_rust_supported(&pose).is_ok());
    // SCRFD kps extraction is native-MLX on the Rust worker (sc-4433) → supported.
    let kps = job_of(&store, JobType::KpsExtract, json!({}));
    assert!(mac_rust_supported(&kps).is_ok());
    // Real-ESRGAN upscaling is ported to the Rust worker (sc-3489): the default engine
    // (real-esrgan) is supported; the AuraSR engine is dropped on Mac (sc-3668) and off-Mac as an
    // offered engine (sc-5499). SeedVR2 is the one-step diffusion upscaler (epic 4811 / sc-4815) and
    // is also supported.
    let upscale = job_of(&store, JobType::ImageUpscale, json!({}));
    assert!(mac_rust_supported(&upscale).is_ok());
    let seedvr2 = job_of(
        &store,
        JobType::ImageUpscale,
        json!({ "engine": "seedvr2" }),
    );
    assert!(mac_rust_supported(&seedvr2).is_ok());
    let aura = job_of(
        &store,
        JobType::ImageUpscale,
        json!({ "engine": "aura-sr" }),
    );
    let aura_reason = mac_rust_supported(&aura).unwrap_err();
    assert!(aura_reason.feature.contains("AuraSR"));
    assert_eq!(aura_reason.suggested_epic.as_deref(), Some("sc-5499"));
    // JoyCaption dataset captioning is ported to the Rust/MLX worker (sc-3556).
    let caption = job_of(
        &store,
        JobType::TrainingCaption,
        json!({ "captioner": "joy_caption" }),
    );
    assert!(mac_rust_supported(&caption).is_ok());
    let unknown_caption = job_of(&store, JobType::TrainingCaption, json!({}));
    let reason = mac_rust_supported(&unknown_caption).unwrap_err();
    assert_eq!(reason.suggested_epic.as_deref(), Some("sc-3556"));
}

#[test]
fn mac_rust_supported_names_advanced_video_and_svd() {
    let store = store("oracle-video");
    // Extend / bridge on a 14B Wan MoE engine has no `Keyframe` path, so it is a native gap
    // (sc-3522 / sc-3357).
    // The mode is derived from the job type, so a missing payload `mode` still classifies correctly.
    let extend = job_of(
        &store,
        JobType::VideoExtend,
        json!({ "model": "wan_2_2_t2v_14b" }),
    );
    assert_eq!(
        mac_rust_supported(&extend)
            .unwrap_err()
            .suggested_epic
            .as_deref(),
        Some("epic 3040")
    );
    // extend / bridge on the LTX IC-LoRA path + Wan TI2V-5B boundary-keyframe path are supported
    // (sc-3522 / sc-3357).
    let wan_extend = job_of(&store, JobType::VideoExtend, json!({ "model": "wan_2_2" }));
    assert!(mac_rust_supported(&wan_extend).is_ok());
    let ltx_extend = job_of(
        &store,
        JobType::VideoExtend,
        json!({
            "model": "ltx_2_3",
            "loras": [{ "conditioningRole": "ic_lora" }],
        }),
    );
    assert!(mac_rust_supported(&ltx_extend).is_ok());
    let ltx_bridge = job_of(
        &store,
        JobType::VideoBridge,
        json!({
            "model": "ltx_2_3_eros",
            "loras": [{ "conditioningRole": "ic_lora" }],
        }),
    );
    assert!(mac_rust_supported(&ltx_bridge).is_ok());
    // SVD image→video is now MLX-supported (sc-3523: `svd`→`svd_xt`, image-conditioned only).
    let svd = job_of(
        &store,
        JobType::VideoGenerate,
        json!({ "model": "svd", "mode": "image_to_video" }),
    );
    assert!(
        mac_rust_supported(&svd).is_ok(),
        "svd image_to_video should be MLX-supported (sc-3523)"
    );
    // SVD is image-conditioned only — text→video on it is not in the Rust/MLX flow.
    let svd_text = job_of(
        &store,
        JobType::VideoGenerate,
        json!({ "model": "svd", "mode": "text_to_video" }),
    );
    assert!(
        mac_rust_supported(&svd_text).is_err(),
        "svd text_to_video is not MLX-eligible (image-conditioned only)"
    );
}

#[test]
fn mac_rust_supported_convert_flux2_ok_else_python_gap() {
    let store = store("oracle-convert");
    // The in-process Rust FLUX.2 converters are supported.
    let flux2 = job_of(
        &store,
        JobType::ModelConvert,
        json!({ "model": "flux2_klein_9b_true_v2", "converter": "flux2_klein_diffusers" }),
    );
    assert!(mac_rust_supported(&flux2).is_ok());
    // FLUX.2-dev pre-quantization (sc-5921) is likewise an in-process Rust/MLX convert.
    let flux2_dev = job_of(
        &store,
        JobType::ModelConvert,
        json!({ "model": "flux2_dev", "converter": "flux2_dev_quant" }),
    );
    assert!(mac_rust_supported(&flux2_dev).is_ok());
    // Anima (sc-10517) is an in-process Rust/MLX convert (the on-device q4/q8/bf16 matrix).
    let anima = job_of(
        &store,
        JobType::ModelConvert,
        json!({ "model": "anima_base", "converter": "anima_quant" }),
    );
    assert!(mac_rust_supported(&anima).is_ok());
    // LTX-2.3 (mlx-gen-ltx, sc-3240) is a live in-process convert — the sc-10573 regression: it
    // ships in the builtin manifest yet the gate's old hardcoded list omitted it, so a valid LTX
    // install-convert was mis-classified as an mlx gap.
    let ltx = job_of(
        &store,
        JobType::ModelConvert,
        json!({ "model": "ltx_2_3_eros", "converter": "ltx_video" }),
    );
    assert!(
        mac_rust_supported(&ltx).is_ok(),
        "ltx_video is a native in-process convert (sc-10573)"
    );
    // SD3.5 transformer pre-quantization (sc-7871) is likewise a native convert.
    let sd3 = job_of(
        &store,
        JobType::ModelConvert,
        json!({ "model": "sd3_5_medium", "converter": "sd3_5_medium_quant" }),
    );
    assert!(mac_rust_supported(&sd3).is_ok());
    // The default/absent converter has no native implementation and remains an unsupported gap.
    let wan = job_of(&store, JobType::ModelConvert, json!({ "model": "wan_2_2" }));
    assert_eq!(
        mac_rust_supported(&wan)
            .unwrap_err()
            .suggested_epic
            .as_deref(),
        Some("sc-3491 / sc-3224")
    );
    // A genuinely unknown converter (not in NATIVE_CONVERTERS) is still a gap.
    let bogus = job_of(
        &store,
        JobType::ModelConvert,
        json!({ "model": "whatever", "converter": "not_a_real_converter" }),
    );
    assert!(mac_rust_supported(&bogus).is_err());
}

/// sc-10573 drift guard (the core half): every converter a shipped builtin model declares in
/// `mlx.converter` MUST be covered by the convert-gap allow-list ([`NATIVE_CONVERTERS`]) — otherwise
/// its install-convert job is misclassified as an mlx gap by [`mac_rust_supported`]. That is exactly
/// the bug that shipped: `ltx_video` was a live builtin converter absent from the gate's old
/// hardcoded list. This test goes RED if a manifest converter is missing from the const (verified by
/// temporarily dropping `ltx_video` from `NATIVE_CONVERTERS`).
#[test]
fn every_builtin_manifest_converter_is_in_the_convert_gap_allowlist() {
    let manifest = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc is embedded in BUILTIN_MANIFESTS");
    let parsed: Value =
        serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(manifest))
            .expect("builtin.models.jsonc parses after comment stripping");
    let models = parsed
        .get("models")
        .and_then(Value::as_array)
        .expect("manifest has a models array");
    let declared: std::collections::BTreeSet<String> = models
        .iter()
        .filter_map(|model| {
            model
                .get("mlx")
                .and_then(Value::as_object)
                .and_then(|mlx| mlx.get("converter"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|converter| !converter.is_empty())
                .map(str::to_owned)
        })
        .collect();
    // Guard against the test silently rotting into a no-op if the manifest ever stops declaring any
    // `mlx.converter` (or the parse shape drifts): the guard is only meaningful with something to check.
    assert!(
        !declared.is_empty(),
        "expected builtin.models.jsonc to declare at least one mlx.converter"
    );
    for converter in &declared {
        assert!(
            sceneworks_core::jobs_store::NATIVE_CONVERTERS.contains(&converter.as_str()),
            "builtin converter '{converter}' is not covered by NATIVE_CONVERTERS (the convert-gap \
             allow-list) — its install-convert job would be misclassified as an mlx gap (sc-10573)"
        );
    }
}

/// sc-10573 arm→const drift guard for the LATENT (manifest-absent) converters. The sibling
/// `every_builtin_manifest_converter_is_in_the_convert_gap_allowlist` only covers converters a
/// shipped builtin declares in `mlx.converter`; `flux2_dev_quant` and the `sd3_5_*_quant` set ship
/// turnkey (no `mlx.converter` in the builtin manifest), so that guard can't see them. Silently
/// dropping one of those from the const would disable it — the gate and the worker would both reject
/// the convert consistently (a latent regression, not a runtime lie) — and NO other test would fail.
/// Pinning the exact set here forces every edit (add OR remove, including the latent ones) to be a
/// deliberate, reviewed change: additions MUST also gain a `resolve_convert_plan` arm (enforced by
/// the worker's `native_converters_match_resolve_convert_plan_arms` guard), and removals MUST be
/// intentional (the converter is truly retired, not merely absent from the manifest).
#[test]
fn native_converters_registry_contents_are_pinned() {
    use std::collections::BTreeSet;
    let expected: BTreeSet<&str> = [
        "flux2_klein_diffusers",
        "ltx_video",
        "flux2_dev_quant",
        "sd3_5_large_quant",
        "sd3_5_large_turbo_quant",
        "sd3_5_medium_quant",
        "anima_quant",
        "supra2_img",
    ]
    .into_iter()
    .collect();
    let actual: BTreeSet<&str> = sceneworks_core::jobs_store::NATIVE_CONVERTERS
        .iter()
        .copied()
        .collect();
    assert_eq!(
        actual, expected,
        "NATIVE_CONVERTERS drifted from its pinned set — every add/remove (including the latent, \
         manifest-absent converters flux2_dev_quant + sd3_5_*_quant) must be a deliberate, reviewed \
         update: additions need a resolve_convert_plan arm, removals must be intentional (sc-10573)"
    );
}

/// sc-20529: `CANDLE_NATIVE_CONVERTERS` names the converters with a REAL off-macOS implementation,
/// and it drives two user-visible behaviours — the worker's unconverted-model preflight and the
/// API's off-Mac MLX status surfacing. Adding an id here claims an off-Mac convert lane exists;
/// getting that wrong flips installed models to `missing` on Windows/Linux and refuses renders that
/// work today (the Anima trap). Pin the set so every edit is deliberate.
#[test]
fn candle_native_converters_registry_contents_are_pinned() {
    use std::collections::BTreeSet;
    // sc-24214: `supra2_img`'s converter is the backend-neutral `gen_core_checkpoint::supra2` one, compiled on
    // every platform, and the Candle provider loads the bundle it writes.
    let expected: BTreeSet<&str> = ["flux2_klein_diffusers", "supra2_img"]
        .into_iter()
        .collect();
    let actual: BTreeSet<&str> = sceneworks_core::jobs_store::CANDLE_NATIVE_CONVERTERS
        .iter()
        .copied()
        .collect();
    assert_eq!(
        actual, expected,
        "CANDLE_NATIVE_CONVERTERS drifted from its pinned set — an id here asserts the worker has a \
         non-macOS `convert_*` arm that is NOT the 'requires macOS' stub. Adding one without that \
         arm makes the API report needs_conversion off-Mac for a model that can never be converted \
         there; removing one silently reverts flux2_klein_9b_true_v2 to the sc-20529 failure"
    );
}

/// Every off-Mac converter must also be a native converter: `CANDLE_NATIVE_CONVERTERS` is a
/// SUBSET of `NATIVE_CONVERTERS`, never a parallel universe. An id in the former but not the latter
/// would be rejected by `resolve_convert_plan`'s "Unknown MLX converter." fallback, so the API would
/// advertise a convert affordance whose job fails on submit.
#[test]
fn candle_native_converters_are_a_subset_of_native_converters() {
    for converter in sceneworks_core::jobs_store::CANDLE_NATIVE_CONVERTERS {
        assert!(
            sceneworks_core::jobs_store::NATIVE_CONVERTERS.contains(converter),
            "'{converter}' is in CANDLE_NATIVE_CONVERTERS but not NATIVE_CONVERTERS — \
             resolve_convert_plan has no arm for it, so the convert job would fail on submit"
        );
    }
}

/// sc-20529 derive-don't-duplicate guard. A convert-at-install model names its source checkpoint
/// TWICE: once as `mlx.convertSourceFile` (what the converter reads) and once as the download
/// entry's `files` allow-list (what gets fetched). These are the same file by construction — the
/// single-file declaration exists precisely BECAUSE only the convert source is wanted out of a repo
/// that also hosts unused GGUF/fp8/fp4 quants (`wikeeyang/Flux2-Klein-9B-True-V2` is ~73 GB whole,
/// 18 GB for the one file). It is therefore NOT the pinned-allow-list antipattern the whole-repo
/// download rule forbids.
///
/// What it IS exposed to is drift: editing one spelling and not the other yields a download that
/// fetches a file the converter never reads, and a conversion that fails on a file that was never
/// fetched — with no compile error and no test failure. This pins them together so the manifest
/// cannot express the mismatch.
///
/// Two strengths, chosen by the manifest contract rather than by model id:
///
/// * **Every** convert-at-install entry: `files[0]` IS the convert source. Position matters — the
///   allow-list's first entry is the primary artifact the converter reads; the rest (where present)
///   are the companions it reads alongside. A `contains` check alone accepts a list that fetches
///   the source as an afterthought behind unrelated files.
/// * An entry that declares **`convertBaseRepo`** borrows its text encoder / VAE / tokenizer from a
///   separately-installed base, so it has nothing else to fetch: its source-repo download must be
///   EXACTLY the one convert source, which is what `flux2_klein_9b_true_v2`'s manifest comment
///   claims ("it must name exactly one file") and what keeps the ~73 GB whole-repo pull off the
///   wire. Entries with NO `convertBaseRepo` (Anima) are exempt by construction: their download IS
///   the component bundle the converter reads (DiT + Qwen3 TE + VAE), so a longer list is correct
///   there and asserting exactness would fail three shipped models.
#[test]
fn convert_source_file_matches_its_download_allow_list() {
    let manifest = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc is embedded in BUILTIN_MANIFESTS");
    let parsed: Value =
        serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(manifest))
            .expect("builtin.models.jsonc parses after comment stripping");
    let models = parsed
        .get("models")
        .and_then(Value::as_array)
        .expect("manifest has a models array");
    let mut checked = 0_usize;
    for model in models {
        let id = model.get("id").and_then(Value::as_str).unwrap_or_default();
        let Some(mlx) = model.get("mlx").and_then(Value::as_object) else {
            continue;
        };
        if mlx.get("requiresConversion").and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let (Some(source_repo), Some(source_file)) = (
            mlx.get("convertSourceRepo").and_then(Value::as_str),
            mlx.get("convertSourceFile").and_then(Value::as_str),
        ) else {
            continue;
        };
        // Only the download entries that target the CONVERT SOURCE repo are constrained. A model may
        // legitimately declare sibling downloads from other repos (ltx_2_3_eros pulls its Gemma
        // bundle and a distill LoRA), and those carry their own unrelated file lists.
        for download in model
            .get("downloads")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|download| download.get("repo").and_then(Value::as_str) == Some(source_repo))
        {
            let files: Vec<&str> = download
                .get("files")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            // An EMPTY/absent list is the whole-repo download — the convert source is included by
            // definition, so there is nothing to drift.
            if files.is_empty() {
                continue;
            }
            assert_eq!(
                files.first().copied(),
                Some(source_file),
                "{id}: mlx.convertSourceFile '{source_file}' is not the FIRST entry of the \
                 {source_repo} download files list {files:?} — the primary artifact the converter \
                 reads must lead the allow-list, and it must be fetched at all. Keep the two \
                 spellings identical (sc-20529)"
            );
            // A base-borrowing entry fetches its convert source and NOTHING else: the text
            // encoder / VAE / tokenizer come from the separately-installed `convertBaseRepo`.
            if mlx.contains_key("convertBaseRepo") {
                assert_eq!(
                    files,
                    vec![source_file],
                    "{id}: declares convertBaseRepo, so its {source_repo} download must be exactly \
                     the one convert source — every other component is borrowed from the base. A \
                     longer list silently widens the pull (the wikeeyang repo is ~73 GB whole) and \
                     contradicts the manifest comment on this entry (sc-20529)"
                );
            }
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "expected at least one convert-at-install model with a pinned source-repo download list; \
         if none remains, this guard has rotted into a no-op and should be removed deliberately"
    );
}

#[test]
fn mac_rust_supported_feature_gaps_point_at_their_spikes() {
    let store = store("oracle-feature-spikes");
    // FLUX.1 reference (XLabs IP-Adapter) is now ported to MLX (spike sc-3535 → epic 3621,
    // sc-3625): the Rust engine drives the IP-Adapter natively on both schnell + dev, so it is
    // supported on the Rust/MLX worker rather than a torch-fallback gap.
    let flux_ref = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "flux_dev", "prompt": "p", "referenceAssetId": "asset_1" }),
    );
    assert!(
        mac_rust_supported(&flux_ref).is_ok(),
        "FLUX.1 reference (IP-Adapter) should be MLX-supported (epic 3621)"
    );
    // Z-Image reference without a pose set is now ported to MLX (sc-3536 spike → sc-3619):
    // the base engine's plain img2img-init path drives the reference identity natively, so
    // it is supported on the Rust/MLX worker rather than a torch-fallback gap.
    let z_ref = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p", "referenceAssetId": "asset_1" }),
    );
    assert!(
        mac_rust_supported(&z_ref).is_ok(),
        "z-image reference-without-pose should be MLX-supported (sc-3619)"
    );
    // Image understanding (VQA) + Document-Studio interleave are now ported to the Rust MLX worker
    // for the SenseNova-U1 ids (epic 3180 / sc-3905, via the concrete `T2iModel`), so they are
    // MLX-supported rather than a torch-fallback gap.
    for (job_type, payload) in [
        (
            JobType::ImageVqa,
            json!({ "model": "sensenova_u1_8b", "sourceAssetId": "asset_1", "question": "what is this?" }),
        ),
        (
            JobType::ImageVqa,
            json!({ "model": "sensenova_u1_8b_fast", "sourceAssetId": "asset_1", "question": "?" }),
        ),
        (
            JobType::ImageInterleave,
            json!({ "model": "sensenova_u1_8b", "prompt": "a tutorial" }),
        ),
    ] {
        let job = job_of(&store, job_type, payload);
        assert!(
            mac_rust_supported(&job).is_ok(),
            "SenseNova-U1 understanding/interleave should be MLX-supported (sc-3905)"
        );
    }
    // A non-SenseNova understanding job has no in-process path and stays gap-classified to the
    // SenseNova epic (the only model that serves these modes).
    let other_vqa = job_of(
        &store,
        JobType::ImageVqa,
        json!({ "model": "some_future_vlm" }),
    );
    assert_eq!(
        mac_rust_supported(&other_vqa)
            .unwrap_err()
            .suggested_epic
            .as_deref(),
        Some("epic 3180")
    );
}

#[test]
fn model_mac_support_hides_torch_only_models_keeps_mlx_models() {
    // sc-3486: the picker-gating view of the same routing predicates. An *unported* image model (no
    // Rust/MLX engine, not in `MLX_ROUTED_MODELS`) is unsupported — hidden/disabled on Mac — and,
    // lacking a dedicated port epic, reports "needs an epic" (suggested_epic None). No real image
    // model is torch-only anymore: Lens — formerly this example — is MLX-routed after epic 3164 /
    // sc-5105 (asserted below), as is pulid_flux_dev after sc-3344.
    let torch_only = model_mac_support("unported_image_model", "image", None);
    assert!(!torch_only.supported);
    assert!(torch_only.reason.is_some());
    assert_eq!(
        torch_only
            .reason
            .as_ref()
            .and_then(|r| r.suggested_epic.as_deref()),
        None
    );
    // Lens / Lens-Turbo (epic 3164 / sc-5105) are MLX-routed now — pure T2I, so both are supported
    // and in the picker with no gap reason. The edit-mode gating (Lens has no edit path) is asserted
    // in `model_mac_support_feature_flags_mirror_routing_without_over_gating`.
    // PuLID-FLUX (sc-3344) is MLX-routed now — it stays in the picker as a supported face-ID
    // backbone (character_image reference), no longer a torch-only port-epic gap.
    let pulid = model_mac_support("pulid_flux_dev", "image", None);
    assert!(pulid.supported);
    assert!(pulid.features.reference);
    // Kolors runs its full surface on MLX (epic 3090): T2I (sc-3875), img2img (sc-4765), the
    // IP-Adapter-Plus reference (sc-4767) and the strict-pose tier (sc-4766 / engine sc-5012), so all
    // three advanced features are enabled.
    let kolors = model_mac_support("kolors", "image", None);
    assert!(kolors.supported);
    assert!(kolors.features.edit);
    assert!(kolors.features.pose);
    assert!(kolors.features.reference);
    // An MLX-routed base family stays in the picker.
    let z_image = model_mac_support("z_image_turbo", "image", None);
    assert!(z_image.supported);
    assert!(z_image.reason.is_none());
    // Base (undistilled, full-CFG) Z-Image is MLX-routed on macOS too (real `z_image` MODEL_TABLE
    // engine + `ZImageBaseControl`), so it must NOT be hidden behind "Not available on Mac" — the
    // sc-8320/sc-8251 wiring gap this fix closes.
    let z_image_base = model_mac_support("z_image", "image", None);
    assert!(z_image_base.supported);
    assert!(z_image_base.reason.is_none());
    // Chroma (epic 3531 / sc-3843) is now MLX-routed — all three variants stay in the picker
    // and no longer report an `mlx_unsupported` port-epic gap.
    for id in ["chroma1_hd", "chroma1_base", "chroma1_flash"] {
        let chroma = model_mac_support(id, "image", None);
        assert!(chroma.supported, "{id} should be MLX-supported");
        assert!(chroma.reason.is_none(), "{id} should carry no gap reason");
    }
    // SVD is now MLX-routed (sc-3523, image→video only) so it stays in the picker, like Wan/LTX;
    // a genuinely engine-less video model id is still hidden.
    assert!(model_mac_support("svd", "video", None).supported);
    assert!(model_mac_support("wan_2_2", "video", None).supported);
    assert!(!model_mac_support("some_torch_only_video", "video", None).supported);
    // Utility/infra models are never hidden by model-level gating (their actions are
    // gated by mac_capabilities at the job-type level instead).
    assert!(model_mac_support("real_esrgan", "utility", None).supported);
}

#[test]
fn model_mac_support_feature_flags_mirror_routing_without_over_gating() {
    // Base Qwen strict-pose ControlNet, Z-Image, and SDXL pose are MLX → enabled.
    assert!(model_mac_support("qwen_image", "image", None).features.pose);
    assert!(
        model_mac_support("z_image_turbo", "image", None)
            .features
            .pose
    );
    assert!(model_mac_support("sdxl", "image", None).features.pose);
    // Z-Image reference-identity (no pose) is ported to MLX (sc-3619) → reference enabled;
    // img2img-edit is now ported too (epic 3529 / sc-3923) → edit enabled.
    let z_image = model_mac_support("z_image_turbo", "image", None);
    assert!(z_image.features.reference);
    assert!(z_image.features.edit);
    // The dedicated z_image_edit model is supported on Mac with edit enabled (no dead-end).
    let z_image_edit = model_mac_support("z_image_edit", "image", None);
    assert!(z_image_edit.supported);
    assert!(z_image_edit.features.edit);
    // Base Z-Image: pose (base Fun-Controlnet-Union) + reference (generic img2img-init) are MLX, so both
    // are enabled — but the base has NO `edit_image` checkpoint (that's Turbo-weights-only), so `edit`
    // must stay FALSE. This discriminates the base arm from Turbo's (which enables edit).
    let z_image_base = model_mac_support("z_image", "image", None);
    assert!(z_image_base.features.pose);
    assert!(z_image_base.features.reference);
    assert!(!z_image_base.features.edit);
    // FLUX.1 reference (XLabs IP-Adapter) is ported to MLX (epic 3621) → reference enabled on
    // both variants; edit_image stays off (no FLUX.1 edit on any platform — future Kontext).
    let flux = model_mac_support("flux_dev", "image", None);
    assert!(flux.features.reference);
    assert!(!flux.features.edit);
    let flux_schnell = model_mac_support("flux_schnell", "image", None);
    assert!(flux_schnell.features.reference);
    assert!(!flux_schnell.features.edit);
    // SDXL + FLUX.2 do reference/edit on the native MLX lane (epic 3041), with native Candle
    // siblings off-Mac → enabled.
    let sdxl = model_mac_support("sdxl", "image", None);
    assert!(sdxl.features.reference);
    assert!(sdxl.features.edit);
    let flux2 = model_mac_support("flux2_klein_9b", "image", None);
    assert!(flux2.features.reference);
    assert!(flux2.features.edit);
    // Qwen-Image-Edit conditions reference/edit on its modes → both enabled (no over-gate).
    let qwen_edit = model_mac_support("qwen_image_edit_2511", "image", None);
    assert!(qwen_edit.features.reference);
    assert!(qwen_edit.features.edit);
    // Lens / Lens-Turbo (epic 3164 / sc-5105) are pure T2I — no edit path on any platform, so
    // `edit_image` is gated off (mirrors Chroma / FLUX.1); a lens edit job never silently degrades to
    // T2I against a dropped source image.
    // Bernini still-image companion (epic 4699 / sc-5424): the image-typed `bernini_image` id
    // serves t2i + i2i (`edit_image`) on MLX → supported with edit enabled. (Like lens/chroma it
    // gates only `edit_image`, so the "available in some MLX config" `reference`/`pose` probes come
    // out permissively true — harmless: the manifest `capabilities` are the real UI gate and the
    // engine ignores a stray reference on a t2i job. The meaningful flag here is `edit`.)
    let bernini_image = model_mac_support("bernini_image", "image", None);
    assert!(
        bernini_image.supported,
        "bernini_image should be MLX-supported"
    );
    assert!(bernini_image.reason.is_none());
    assert!(bernini_image.features.edit, "bernini_image i2i is MLX");
    // Third-party LyCORIS now applies on every MLX provider (epic 3641) → supported.
    assert!(model_mac_support("sdxl", "image", None).features.lycoris);
    // Video models expose per-mode eligibility.
    let wan = model_mac_support("wan_2_2", "video", None)
        .features
        .video_modes;
    assert_eq!(wan.get("text_to_video"), Some(&true));
    assert_eq!(wan.get("image_to_video"), Some(&true));
    assert_eq!(wan.get("first_last_frame"), Some(&true)); // Wan TI2V-5B FLF is MLX
    assert_eq!(wan.get("replace_person"), Some(&true)); // → native Wan-VACE (sc-3521)
                                                        // Wan TI2V-5B serves extend/bridge via single-frame boundary keyframe conditioning (sc-3357).
    assert_eq!(wan.get("extend_clip"), Some(&true));
    assert_eq!(wan.get("video_bridge"), Some(&true));
    // LTX serves the IC-LoRA clip-conditioning modes on MLX → extend/bridge enabled (sc-3522/3773).
    let ltx = model_mac_support("ltx_2_3", "video", None)
        .features
        .video_modes;
    assert_eq!(ltx.get("extend_clip"), Some(&true));
    assert_eq!(ltx.get("video_bridge"), Some(&true));
    // The 14B Wan MoE engines have no FLF Keyframe path, so FLF is unsupported.
    assert_eq!(
        model_mac_support("wan_2_2_t2v_14b", "video", None)
            .features
            .video_modes
            .get("first_last_frame"),
        Some(&false)
    );
    // Bernini (epic 4699) has native MLX and Candle lanes for text generation plus its shipped
    // reference/edit modes. The assertions below keep genuinely unsupported video shapes off.
    let bernini = model_mac_support("bernini", "video", None);
    assert!(bernini.supported, "bernini should be MLX-supported");
    assert!(bernini.reason.is_none());
    assert_eq!(
        bernini.features.video_modes.get("text_to_video"),
        Some(&true)
    );
    assert_eq!(
        bernini.features.video_modes.get("image_to_video"),
        Some(&false)
    );
    assert_eq!(
        bernini.features.video_modes.get("first_last_frame"),
        Some(&false)
    );
    assert_eq!(
        bernini.features.video_modes.get("replace_person"),
        Some(&false)
    );
    // SCAIL-2 (epic 5439) is MLX-routed for the standalone character-animation mode (sc-5448) AND
    // cross-identity replace_person (sc-5452 — the same engine, replace_flag=true, as the integrated
    // backend behind the person-track pipeline); the worker paints its masks from native SAM3. No
    // text/image-to-video.
    let scail2 = model_mac_support("scail2_14b", "video", None);
    assert!(scail2.supported, "scail2 should be MLX-supported");
    assert!(scail2.reason.is_none());
    assert_eq!(
        scail2.features.video_modes.get("animate_character"),
        Some(&true)
    );
    assert_eq!(
        scail2.features.video_modes.get("replace_person"),
        Some(&true)
    );
    assert_eq!(
        scail2.features.video_modes.get("text_to_video"),
        Some(&false)
    );
    assert_eq!(
        scail2.features.video_modes.get("image_to_video"),
        Some(&false)
    );
}

#[test]
fn mac_capabilities_master_switch_and_infra_features() {
    // On a non-Mac host (or a Mac still in observe mode) the gating is inert.
    let inert = mac_capabilities("linux", false);
    assert!(!inert.mac_gating_active);
    assert_eq!(inert.platform, "linux");
    assert_eq!(inert.not_available_label, MAC_NOT_AVAILABLE_LABEL);
    // Unsupported infra surfaces carry their port spike so the UI affordance can name it.
    let mac = mac_capabilities("macos", true);
    assert!(mac.mac_gating_active);
    let epic = |key: &str| {
        mac.features
            .get(key)
            .and_then(|f| f.reason.as_ref())
            .and_then(|r| r.suggested_epic.as_deref())
            .map(str::to_owned)
    };
    // Real-ESRGAN upscaling is ported (sc-3489) → the tool is supported, no reason/epic.
    assert_eq!(epic("imageUpscale"), None);
    assert!(mac.features["imageUpscale"].supported);
    // The AuraSR engine is dropped on Mac (sc-3668) AND off-Mac as an offered engine (sc-5499) → its
    // per-engine feature is unsupported on every platform and names the drop; this must agree with the
    // AuraSR arm of `mac_rust_supported`.
    assert!(!mac.features["imageUpscaleAuraSr"].supported);
    assert_eq!(epic("imageUpscaleAuraSr"), Some("sc-5499".to_owned()));
    // SeedVR2 is the native-MLX upscaler (epic 4811 / sc-4815) → supported on Mac, no reason/epic.
    assert!(mac.features["imageUpscaleSeedvr2"].supported);
    assert_eq!(epic("imageUpscaleSeedvr2"), None);
    // DWPose pose detection is ported (sc-3487) → supported, no reason/epic (sc-4206).
    assert_eq!(epic("poseFromPhoto"), None);
    assert!(mac.features["poseFromPhoto"].supported);
    // Person detect/track is ported (sc-3488 / sc-3633/3634/3709) → supported, no epic.
    assert_eq!(epic("personDetect"), None);
    assert!(mac.features["personDetect"].supported);
    // Smart-select segmentation is native SAM3 on MLX and Candle (sc-6105 / sc-18480).
    assert_eq!(epic("imageSegment"), None);
    assert!(mac.features["imageSegment"].supported);
    // Iris-3B depth runs on native MLX on Mac and Candle off-Mac (sc-25682).
    assert_eq!(epic("imageDepth"), None);
    assert!(mac.features["imageDepth"].supported);
    assert_eq!(epic("datasetCaptioning"), None);
    // LyCORIS is ported to MLX (epic 3641) → no longer a capability gap entry at all.
    assert!(!mac.features.contains_key("lycoris"));
    // The global advancedVideoModes flag is gone (sc-3773) — extend/bridge are gated per-model
    // via each video model's macSupport.features.videoModes instead.
    assert!(!mac.features.contains_key("advancedVideoModes"));
    assert!(mac.features["datasetCaptioning"].supported);
    // Video upscale is net-new on Mac (epic 4811 / sc-4816, native-MLX SeedVR2) → supported, no epic.
    assert_eq!(epic("videoUpscale"), None);
    assert!(mac.features["videoUpscale"].supported);
    // datasetCaptioning + imageSegment + imageUpscale + imageUpscaleSeedvr2 + personDetect +
    // poseFromPhoto + videoUpscale are the ported (supported) infra features; the rest stay gated
    // until their port lands. poseFromPhoto joined the supported set in sc-4206 (DWPose ported,
    // sc-3487); imageUpscaleSeedvr2 in sc-4815, videoUpscale in sc-4816 (both native-MLX SeedVR2,
    // epic 4811); imageSegment in sc-6105 (native-MLX SAM3 smart-select).
    assert!(mac
        .features
        .iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "datasetCaptioning"
                    | "imageDepth"
                    | "imageSegment"
                    | "imageUpscale"
                    | "imageUpscaleSeedvr2"
                    | "imageUpscaleIris"
                    | "imageUpscaleKandinskyImagesr"
                    | "personDetect"
                    | "poseFromPhoto"
                    | "videoUpscale"
            )
        })
        .all(|(_, f)| !f.supported));
    // SeedVR2 now has a backend on every GPU platform: native MLX on Mac, and the candle CUDA/NVIDIA
    // port on Windows (sc-5928) + Linux (sc-5160 — candle is CPU+CUDA cross-platform, so Linux rides
    // the Windows port). On the (inert-gated) Linux host the capability is platform-true with no
    // reason, so the web picker offers `engine=seedvr2` there too.
    assert!(inert.features["imageUpscaleSeedvr2"].supported);
    assert!(inert.features["imageUpscaleSeedvr2"].reason.is_none());
    // Windows carries the same candle SeedVR2 backend (sc-5928): platform-true there too (not just Mac).
    let windows = mac_capabilities("windows", false);
    assert!(windows.features["imageUpscaleSeedvr2"].supported);
    assert!(windows.features["imageUpscaleSeedvr2"].reason.is_none());
    // Iris restoration (sc-25683) has a backend on the same three platforms (MLX + Candle).
    assert!(mac.features["imageUpscaleIris"].supported);
    assert!(windows.features["imageUpscaleIris"].supported);
    assert!(inert.features["imageUpscaleIris"].supported);
    assert!(!mac_capabilities("freebsd", false).features["imageUpscaleIris"].supported);
    // Kandinsky ImageSR 2.0 (SW-7281) has a backend on the same three platforms (MLX + Candle).
    assert!(mac.features["imageUpscaleKandinskyImagesr"].supported);
    assert!(windows.features["imageUpscaleKandinskyImagesr"].supported);
    assert!(inert.features["imageUpscaleKandinskyImagesr"].supported);
    assert!(!mac_capabilities("freebsd", false).features["imageUpscaleKandinskyImagesr"].supported);
    assert!(windows.features["imageSegment"].supported);
    assert!(windows.features["imageSegment"].reason.is_none());
    assert!(inert.features["imageSegment"].supported);
    assert!(inert.features["imageSegment"].reason.is_none());
    assert!(windows.features["imageDepth"].supported);
    assert!(inert.features["imageDepth"].supported);
    let other = mac_capabilities("freebsd", false);
    assert!(!other.features["imageDepth"].supported);
    assert_eq!(
        other.features["imageDepth"]
            .reason
            .as_ref()
            .and_then(|r| r.suggested_epic.clone()),
        Some("sc-25682".to_owned())
    );
    // AuraSR is dropped as an offered engine off-Mac too (sc-5499): unsupported on Windows (and Linux),
    // not just under active Mac gating — so the web picker hides it on every platform.
    assert!(!windows.features["imageUpscaleAuraSr"].supported);
    assert!(!inert.features["imageUpscaleAuraSr"].supported);
    // Training kernels with a native Rust trainer stay enabled; LoKr-on-Wan does not.
    assert!(mac
        .training
        .supported_kernels
        .iter()
        .any(|k| k == "z_image_lora"));
    assert!(mac
        .training
        .supported_kernels
        .iter()
        .any(|k| k == "sdxl_lora"));
    // Kolors gained a native Rust trainer (sc-4568) and is now advertised (sc-4732).
    assert!(mac
        .training
        .supported_kernels
        .iter()
        .any(|k| k == "kolors_lora"));
    assert!(!mac.training.lokr_on_wan_supported);
}

#[test]
fn fail_unsupported_mlx_jobs_enforce_fails_only_unsupported() {
    let store = store("oracle-enforce");
    let unsupported = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "pulid_flux_dev", "prompt": "p" }),
    );
    let eligible = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "z_image_turbo", "prompt": "p" }),
    );

    let failed = store
        .fail_unsupported_mlx_jobs(true, true)
        .expect("sweep ok");
    assert_eq!(failed.len(), 1, "only the unsupported job is failed");
    assert_eq!(failed[0].0.id, unsupported.id);
    assert_eq!(failed[0].0.status, JobStatus::Failed);
    assert!(failed[0]
        .0
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("mlx_unsupported"));
    // The eligible job is untouched — it's routing/`fail_stranded`'s concern, not this sweep's.
    assert_eq!(
        store.get_job(&eligible.id).expect("loads").status,
        JobStatus::Queued
    );
}

#[test]
fn fail_unsupported_mlx_jobs_noop_when_warn_or_off() {
    let store = store("oracle-warn-off");
    let job = job_of(
        &store,
        JobType::ImageGenerate,
        json!({ "model": "pulid_flux_dev", "prompt": "p" }),
    );
    // Warn-only (enforce=false): logged at claim time, never failed by the sweep.
    assert!(store
        .fail_unsupported_mlx_jobs(true, false)
        .expect("ok")
        .is_empty());
    // Flag off (not mlx-required): never touches anything (Windows/Linux/Docker).
    assert!(store
        .fail_unsupported_mlx_jobs(false, true)
        .expect("ok")
        .is_empty());
    assert_eq!(
        store.get_job(&job.id).expect("loads").status,
        JobStatus::Queued
    );
}

// sc-3449 — claim_next_job_routed reports *why* an MLX-eligible job landed where it did.

#[test]
fn routing_decision_reports_claimed_by_gpu_for_uncategorized_worker() {
    let store = store("route-decision-gpu");
    // Defensive catch-all: a GPU worker that is neither `mlx` nor candle (no `candle` marker)
    // claims an MLX-eligible auto job. With the Python torch worker retired from every surface
    // this should not happen in practice, so the decision is named generically
    // (`claimed_by_gpu`) rather than after a backend that no longer exists. Such a worker speaks
    // no portable route, so it can only ever reach model-free work: a dry-run plan validation of
    // an MLX-native training family is the MLX-eligible job it can still claim.
    register_gpu_worker(&store, "worker-gpu", "cuda:0", training_caps());
    let job = store
        .create_job(trainable_lora_train_job(true))
        .expect("job creates");

    let (claimed, decision) = store
        .claim_portable_routed("worker-gpu", false)
        .expect("gpu claim ok");
    assert_eq!(claimed.expect("gpu worker claims it").id, job.id);
    let decision = decision.expect("routing decision present");
    assert_eq!(decision.decision, "claimed_by_gpu");
    assert_eq!(decision.reason, "gpu_worker");
    assert_eq!(decision.gpu_id, "cuda:0");
    assert_eq!(decision.job_type, "lora_train");
}

#[test]
fn routing_decision_reports_claimed_by_candle() {
    let store = store("route-decision-candle");
    // The Windows/Linux happy path: the candle (CUDA) worker — identified by the `candle`
    // capability marker, on a real gpu index ("0") — claims an MLX-eligible auto job. The
    // decision names candle directly: nothing is missing here.
    register_candle_worker(&store, "worker-candle");
    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");

    let (claimed, decision) = store
        .claim_portable_routed("worker-candle", false)
        .expect("candle claim ok");
    assert_eq!(claimed.expect("candle claims it").id, job.id);
    let decision = decision.expect("routing decision present");
    assert_eq!(decision.decision, "claimed_by_candle");
    assert_eq!(decision.reason, "candle_worker");
    assert_eq!(decision.gpu_id, "0");
}

#[test]
fn routing_decision_reports_deferred_to_mlx_for_candle_worker() {
    let store = store("route-decision-defer");
    register_gpu_worker(&store, "worker-candle", "0", with_candle(image_caps()));
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());
    store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");

    let (claimed, decision) = store
        .claim_portable_routed("worker-candle", false)
        .expect("candle claim ok");
    assert!(claimed.is_none(), "candle defers to the idle mlx worker");
    let decision = decision.expect("routing decision present");
    assert_eq!(decision.decision, "deferred_to_mlx");
    assert_eq!(decision.reason, "idle_mlx_available");
    assert_eq!(decision.gpu_id, "0");
    assert_eq!(decision.model.as_deref(), Some("z_image_turbo"));
}

#[test]
fn routing_decision_reports_claimed_by_mlx() {
    let store = store("route-decision-mlx");
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());
    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");

    let (claimed, decision) = store
        .claim_portable_routed("worker-mlx", false)
        .expect("mlx claim ok");
    assert_eq!(claimed.expect("mlx claims it").id, job.id);
    let decision = decision.expect("routing decision present");
    assert_eq!(decision.decision, "claimed_by_mlx");
    assert_eq!(decision.reason, "mlx_worker");
    assert_eq!(decision.gpu_id, "mlx");
}

#[test]
fn routing_decision_is_none_for_non_mlx_job() {
    let store = store("route-decision-none");
    // A 14B Wan MoE `extend_clip` has no MLX keyframe path; the candle Wan-VACE lane serves it.
    register_gpu_worker(&store, "worker-candle", "0", with_candle(video_caps()));
    store
        .create_job(video_job_typed(
            JobType::VideoExtend,
            json!({ "model": "wan_2_2_t2v_14b", "mode": "extend_clip", "sourceClipAssetId": "left" }),
            "auto",
        ))
        .expect("job creates");

    let (claimed, decision) = store
        .claim_portable_routed("worker-candle", false)
        .expect("candle claim ok");
    assert!(claimed.is_some(), "candle claims the non-MLX job");
    assert!(
        decision.is_none(),
        "a non-MLX-eligible claim is routing-neutral (no event)"
    );
}

// --- sc-3513: the `image_edit` job type (plain Image Edit) routes to MLX too ---
//
// "Plain Image Edit" is submitted as JobType::ImageEdit (mode=edit_image + sourceAssetId),
// a *distinct* job type from the character/reference flow (JobType::ImageGenerate). The
// engine dispatches edits on payload model+mode, not job type, so the edit-capable families
// (qwen/flux2/sdxl) must route to the in-process mlx worker exactly like the generate flow.
// Unsupported edit models remain queued. Before sc-3513 the routing gate excluded every
// non-ImageGenerate type, so these jobs took the generic branch with no `gpu_route_decision`.

#[test]
fn qwen_image_edit_job_type_defers_to_mlx_worker() {
    let store = store("mlx-routing-image-edit-qwen");
    register_gpu_worker(&store, "worker-torch", "mps", image_edit_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_edit_caps());

    let job = store
        .create_job(image_edit_job_with(
            json!({
                "model": "qwen_image_edit_2511_lightning",
                "mode": "edit_image",
                "sourceAssetId": "asset_1",
                "prompt": "make it a watercolor painting"
            }),
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses the MLX-eligible edit; the idle mlx worker claims it.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn sdxl_masked_image_edit_job_type_defers_to_mlx_worker() {
    let store = store("mlx-routing-image-edit-sdxl-mask");
    register_gpu_worker(&store, "worker-torch", "mps", image_edit_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_edit_caps());

    // A masked inpaint is an image_edit job carrying a maskAssetId. Only SDXL/RealVisXL
    // are image_inpaint-capable, and sc-3060's advanced SDXL stream handles masked
    // inpaint/outpaint on the engine — so the mask is honoured on MLX, not dropped.
    let job = store
        .create_job(image_edit_job_with(
            json!({
                "model": "sdxl",
                "mode": "edit_image",
                "sourceAssetId": "asset_1",
                "maskAssetId": "asset_mask",
                "prompt": "replace the sky"
            }),
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn active_mlx_image_edit_blocks_a_second_apple_gpu_image_edit_claim() {
    // The Apple unified GPU runs one GPU job at a time: while an image edit is active on it, a
    // second image edit waits instead of being claimed onto the same GPU.
    let store = store("mlx-shared-gpu-active-mlx");
    register_gpu_worker(&store, "worker-mlx", "mlx", image_edit_caps());

    let first = store
        .create_job(image_edit_job_with(
            json!({
                "model": "qwen_image_edit_2511_lightning",
                "mode": "edit_image",
                "sourceAssetId": "asset_1",
                "prompt": "make it a watercolor painting"
            }),
            "auto",
        ))
        .expect("first job creates");
    let claimed_first = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the first job");
    assert_eq!(claimed_first.id, first.id);
    assert_eq!(claimed_first.assigned_gpu.as_deref(), Some("mlx"));

    let second = store
        .create_job(image_edit_job_with(
            json!({
                "model": "qwen_image_edit_2511_lightning",
                "mode": "edit_image",
                "sourceAssetId": "asset_2",
                "prompt": "make it a charcoal sketch"
            }),
            "auto",
        ))
        .expect("second job creates");

    assert!(
        store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .is_none(),
        "a second edit must wait while the first is using the shared Apple GPU"
    );

    complete_job(&store, &claimed_first.id);
    let claimed_second = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims once the first edit completes");
    assert_eq!(claimed_second.id, second.id);
    assert_eq!(claimed_second.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn active_candle_image_edit_blocks_another_workers_claim_on_the_same_gpu() {
    // Two worker registrations on one CUDA index (for example a restarted worker whose
    // predecessor's job is still active) share that GPU: while one holds an active image edit,
    // the other waits instead of claiming a second GPU job onto the same device.
    let store = store("candle-shared-gpu-active-edit");
    register_gpu_worker(&store, "worker-a", "0", with_candle(image_edit_caps()));
    register_gpu_worker(&store, "worker-b", "0", with_candle(image_edit_caps()));

    let first = store
        .create_job(image_edit_job_with(
            json!({
                "model": "qwen_image_edit_2511_lightning",
                "mode": "edit_image",
                "sourceAssetId": "asset_1",
                "prompt": "make it a watercolor painting"
            }),
            "auto",
        ))
        .expect("first job creates");
    let claimed_first = store
        .claim_portable("worker-a")
        .expect("worker-a claim ok")
        .expect("worker-a claims the first job");
    assert_eq!(claimed_first.id, first.id);
    assert_eq!(claimed_first.assigned_gpu.as_deref(), Some("0"));

    let second = store
        .create_job(image_edit_job_with(
            json!({
                "model": "qwen_image_edit_2511_lightning",
                "mode": "edit_image",
                "sourceAssetId": "asset_2",
                "prompt": "make it a charcoal sketch"
            }),
            "auto",
        ))
        .expect("second job creates");

    assert!(
        store
            .claim_portable("worker-b")
            .expect("worker-b claim ok")
            .is_none(),
        "worker-b must wait while worker-a is using the shared GPU"
    );

    complete_job(&store, &claimed_first.id);
    let claimed_second = store
        .claim_portable("worker-b")
        .expect("worker-b claim ok")
        .expect("worker-b claims once the first edit completes");
    assert_eq!(claimed_second.id, second.id);
    assert_eq!(claimed_second.assigned_gpu.as_deref(), Some("0"));
}

#[test]
fn routing_decision_reports_claimed_by_mlx_for_image_edit() {
    let store = store("route-decision-image-edit-mlx");
    register_gpu_worker(&store, "worker-mlx", "mlx", image_edit_caps());
    let job = store
        .create_job(image_edit_job_with(
            json!({
                "model": "flux2_klein_9b_true_v2",
                "mode": "edit_image",
                "sourceAssetId": "asset_1",
                "prompt": "p"
            }),
            "auto",
        ))
        .expect("job creates");

    // The fix makes the claim non-routing-neutral: a gpu_route_decision is now emitted.
    let (claimed, decision) = store
        .claim_portable_routed("worker-mlx", false)
        .expect("mlx claim ok");
    assert_eq!(claimed.expect("mlx claims it").id, job.id);
    let decision = decision.expect("routing decision present");
    assert_eq!(decision.decision, "claimed_by_mlx");
    assert_eq!(decision.reason, "mlx_worker");
    assert_eq!(decision.gpu_id, "mlx");
}

#[test]
fn unported_image_model_stays_queued_off_every_native_lane() {
    let store = store("mlx-routing-image-unported");
    register_gpu_worker(&store, "worker-mlx", "mlx", image_edit_caps());

    // An unported image model (not in MLX_ROUTED_MODELS) is refused by the mlx worker and remains
    // queued in production. Every ported image family — incl. Kolors' full surface (epic 3090),
    // PuLID-FLUX (sc-3344), and Lens (epic 3164 / sc-5105, the last one) — is MLX now, so this
    // example must use an unported model id.
    let job = store
        .create_job(image_job_with(
            json!({
                "model": "unported_image_model",
                "prompt": "p"
            }),
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .is_none());

    // The shipped candle lane has no route for it either: the refusal is routing-neutral (no
    // gpu_route_decision) and the job remains queued.
    register_gpu_worker(&store, "worker-candle", "0", with_candle(image_edit_caps()));
    let (claimed, decision) = store
        .claim_portable_routed("worker-candle", false)
        .expect("candle claim ok");
    assert!(claimed.is_none(), "candle declines the unported model");
    assert!(
        decision.is_none(),
        "an unported image model is routing-neutral (no gpu_route_decision)"
    );
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn z_image_edit_routes_to_mlx() {
    // epic 3529 / sc-3923: z_image_edit (and z_image_turbo edit_image) img2img-edit now runs
    // on the in-process Rust MLX worker — the engine's `Conditioning::Reference` img2img path.
    for model in ["z_image_edit", "z_image_turbo"] {
        let store = store(&format!("mlx-routing-z-image-edit-{model}"));
        register_gpu_worker(&store, "worker-mlx", "mlx", image_edit_caps());
        let job = store
            .create_job(image_edit_job_with(
                json!({
                    "model": model,
                    "mode": "edit_image",
                    "sourceAssetId": "asset_1",
                    "prompt": "make it a watercolor painting"
                }),
                "auto",
            ))
            .expect("job creates");

        let (claimed, decision) = store
            .claim_portable_routed("worker-mlx", false)
            .expect("mlx claim ok");
        assert_eq!(claimed.expect("mlx claims it").id, job.id, "{model}");
        let decision = decision.expect("routing decision present");
        assert_eq!(decision.decision, "claimed_by_mlx", "{model}");
        assert_eq!(decision.gpu_id, "mlx", "{model}");
    }
}

#[test]
fn explicit_gpu_image_job_is_not_deferred_to_mlx_worker() {
    let store = store("mlx-routing-explicit-gpu");
    register_gpu_worker(&store, "worker-candle", "0", with_candle(image_caps()));
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // The user pins the MLX-eligible job to the candle GPU; the idle mlx worker does not take it.
    let job = store
        .create_job(image_job_with(
            json!({ "model": "z_image_turbo", "prompt": "p" }),
            "0",
        ))
        .expect("job creates");

    let claimed = store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .expect("candle claims the explicit-gpu job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("0"));
}

// --- Training routing (epic 3039, sc-3043/3049) ---

fn training_caps() -> Vec<WorkerCapability> {
    vec![
        WorkerCapability::Gpu,
        WorkerCapability::LoraTrain,
        WorkerCapability::LoraTrainExecute,
    ]
}

fn mlx_training_job(
    kernel: &str,
    base_model: &str,
    network_type: &str,
    dry_run: bool,
    requested_gpu: &str,
) -> CreateJob {
    CreateJob {
        job_type: JobType::LoraTrain,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(json!({
            "dryRun": dry_run,
            "plan": {
                "planVersion": 1,
                "target": { "kernel": kernel, "baseModel": base_model },
                "config": { "advanced": { "networkType": network_type } }
            }
        })),
        requested_gpu: requested_gpu.to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

fn caption_caps() -> Vec<WorkerCapability> {
    vec![WorkerCapability::Gpu, WorkerCapability::TrainingCaption]
}

fn joy_caption_job(requested_gpu: &str) -> CreateJob {
    CreateJob {
        job_type: JobType::TrainingCaption,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(json!({
            "provider": "training",
            "kind": "training_caption",
            "captioner": "joy_caption",
            "modelNameOrPath": "fancyfeast/llama-joycaption-beta-one-hf-llava",
            "projectId": "project-1",
            "datasetId": "dataset-1",
            "items": [{
                "itemId": "item_0001",
                "imagePath": "/tmp/item_0001.png",
                "triggerWords": ["miraStyle"]
            }]
        })),
        requested_gpu: requested_gpu.to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

#[test]
fn joy_caption_routes_to_idle_mlx_worker() {
    let store = store("mlx-caption-routing");
    register_gpu_worker(&store, "worker-torch", "mps", caption_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", caption_caps());

    let job = store
        .create_job(joy_caption_job("auto"))
        .expect("caption job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims joy caption");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn joy_caption_falls_back_to_torch_when_no_mlx_worker() {
    let store = store("mlx-caption-fallback");
    register_gpu_worker(
        &store,
        "worker-torch",
        "cuda:0",
        with_candle(caption_caps()),
    );

    let job = store
        .create_job(joy_caption_job("auto"))
        .expect("caption job creates");

    let claimed = store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .expect("torch claims caption job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("cuda:0"));
}

#[test]
fn explicit_gpu_joy_caption_is_not_deferred_to_mlx_worker() {
    let store = store("mlx-caption-explicit-gpu");
    register_gpu_worker(&store, "worker-candle", "0", with_candle(caption_caps()));
    register_gpu_worker(&store, "worker-mlx", "mlx", caption_caps());

    let job = store
        .create_job(joy_caption_job("0"))
        .expect("caption job creates");

    let claimed = store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .expect("candle claims explicit caption job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("0"));
}

#[test]
fn mlx_eligible_training_job_defers_from_torch_worker_to_idle_mlx_worker() {
    let store = store("mlx-training-defer");
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());

    let job = store
        .create_job(mlx_training_job(
            "z_image_lora",
            "z_image_turbo",
            "lora",
            false,
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses the MLX-native job; the idle mlx worker claims it.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    // The mlx worker claims it and trains in-process via mlx-gen.
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the training job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn mlx_eligible_kolors_training_job_defers_from_torch_worker_to_idle_mlx_worker() {
    let store = store("mlx-training-kolors");
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());

    // Kolors gained a native mlx-gen Rust trainer (sc-4568) and routes to the mlx
    // worker (sc-4732), exactly like the other MLX-native training families.
    let job = store
        .create_job(mlx_training_job(
            "kolors_lora",
            "kolors",
            "lora",
            false,
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses the MLX-native job; the idle mlx worker claims it.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    // The mlx worker claims it and trains in-process via mlx-gen's KolorsTrainer.
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the kolors training job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn kolors_lokr_training_job_also_routes_to_the_mlx_worker() {
    // Unlike LoKr-on-Wan (no Kronecker merge in the mlx Wan path), the Kolors trainer
    // supports LoKr (descriptor.supports_lokr = true, sc-4568), so a LoKr kolors job is
    // MLX-eligible too.
    let store = store("mlx-training-kolors-lokr");
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());

    let job = store
        .create_job(mlx_training_job(
            "kolors_lora",
            "kolors",
            "lokr",
            false,
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the kolors lokr training job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn mlx_worker_excluded_from_lokr_wan_training_job() {
    let store = store("mlx-training-lokr-wan");
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());

    // LoKr-on-Wan has no Kronecker merge in the mlx Wan path, so MLX refuses it.
    let job = store
        .create_job(mlx_training_job(
            "wan_moe_lora",
            "wan_2_2_t2v_14b",
            "lokr",
            false,
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .is_none());

    // The candle Wan MoE trainer serves LoKr, so the shipped candle worker claims it.
    register_gpu_worker(&store, "worker-candle", "0", with_candle(training_caps()));
    let claimed = store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .expect("candle claims the LoKr-on-Wan job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("0"));
}

#[test]
fn lokr_z_image_training_stays_mlx_eligible() {
    let store = store("mlx-training-lokr-zimage");
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());

    // LoKr on Z-Image/SDXL/LTX is fine — the Rust engine applies it natively.
    let job = store
        .create_job(mlx_training_job(
            "z_image_lora",
            "z_image_turbo",
            "lokr",
            false,
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the LoKr Z-Image job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn mlx_eligible_training_falls_back_to_torch_when_no_mlx_worker() {
    let store = store("mlx-training-fallback");
    // Legacy compatibility fixture with no mlx worker. Production has no fallback; unsupported
    // work remains queued for a compatible native worker.
    register_gpu_worker(
        &store,
        "worker-torch",
        "cuda:0",
        with_candle(training_caps()),
    );

    let job = store
        .create_job(mlx_training_job("sdxl_lora", "sdxl", "lora", false, "auto"))
        .expect("job creates");

    let claimed = store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .expect("torch claims the training job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("cuda:0"));
}

// ── sc-7817: off-Mac candle training routing (epic 5164) ───────────────────────────────────────
// A candle (Windows/CUDA) worker — a real CUDA gpu_id + the `candle` marker + training caps.
fn candle_training_caps() -> Vec<WorkerCapability> {
    vec![
        WorkerCapability::Gpu,
        WorkerCapability::LoraTrain,
        WorkerCapability::LoraTrainExecute,
        WorkerCapability::Unknown("candle".to_owned()),
    ]
}

#[test]
fn candle_worker_claims_candle_native_training_kernels() {
    // Candle-native families (sdxl / z_image / lens / Krea 2 Raw / LTX / Wan A14B T2V)
    // route to the candle worker off-Mac. `krea_lora` is listed in MLX_ONLY yet candle claims it
    // (sc-8614) — the gate exempts a candle-eligible job from the mlx-only refusal. Each in
    // its own store so the claim is unambiguous.
    let cases: &[(&str, &str, &str)] = &[
        ("sdxl_lora", "sdxl", "lora"),
        ("z_image_lora", "z_image_turbo", "lokr"),
        ("krea_lora", "krea_2_raw", "lokr"),
        ("ltx_mlx_lora", "ltx_2_3", "lora"),
        ("kolors_lora", "kolors", "lokr"),
        ("sd3_lora", "sd3_5_large", "lora"),
        ("sd3_lora", "sd3_5_medium", "lokr"),
        ("wan_lora", "wan_2_2", "lora"),
        ("wan_moe_lora", "wan_2_2_t2v_14b", "lora"),
        ("wan_moe_lora", "wan_2_2_t2v_14b", "lokr"),
        ("wan_moe_lora", "wan_2_2_i2v_14b", "lora"),
        ("anima_lora", "anima_base", "lokr"),
        // sc-24160: the Qwen Image 2.1 Candle trainer, both adapter kinds.
        ("qwen_image_2_1_lora", "qwen_image_2_1", "lora"),
        ("qwen_image_2_1_lora", "qwen_image_2_1", "lokr"),
    ];
    for (kernel, base_model, network_type) in cases {
        let store = store(&format!(
            "candle-training-{kernel}-{base_model}-{network_type}"
        ));
        register_gpu_worker(&store, "worker-candle", "0", candle_training_caps());
        let job = store
            .create_job(mlx_training_job(
                kernel,
                base_model,
                network_type,
                false,
                "auto",
            ))
            .expect("job creates");
        let claimed = store
            .claim_portable("worker-candle")
            .unwrap_or_else(|error| panic!("candle claim ok ({kernel}): {error:?}"))
            .unwrap_or_else(|| panic!("candle should claim {kernel}/{base_model}"));
        assert_eq!(claimed.id, job.id, "kernel={kernel} base={base_model}");
    }
}

#[test]
fn candle_worker_rejects_invalid_training_base_and_network_cross_product() {
    let cases: &[(&str, &str, &str)] = &[
        ("kolors_lora", "not_kolors", "lora"),
        ("sd3_lora", "sd3_5_large_turbo", "lora"),
        ("sd3_lora", "sd3_5_large", "full"),
        ("wan_lora", "wan_2_2", "lokr"),
        ("wan_moe_lora", "wan_2_2_i2v_14b", "lokr"),
        ("wan_moe_lora", "wan_2_2_unknown", "lora"),
        ("anima_lora", "anima_turbo", "lora"),
        // sc-24160: the 2.1 trainer never takes the distinct 2512 bases nor a non-adapter run.
        ("qwen_image_2_1_lora", "qwen_image", "lora"),
        ("qwen_image_2_1_lora", "qwen_image_edit", "lokr"),
        ("qwen_image_2_1_lora", "qwen_image_2_1", "full"),
    ];
    for (kernel, base_model, network_type) in cases {
        let store = store(&format!(
            "candle-refuse-{kernel}-{base_model}-{network_type}"
        ));
        register_gpu_worker(&store, "worker-candle", "0", candle_training_caps());
        store
            .create_job(mlx_training_job(
                kernel,
                base_model,
                network_type,
                false,
                "auto",
            ))
            .expect("job creates");
        assert!(
            store
                .claim_portable("worker-candle")
                .unwrap_or_else(|error| panic!("candle claim ok ({kernel}): {error:?}"))
                .is_none(),
            "candle must refuse unsupported {kernel}/{base_model}/{network_type}"
        );
    }
}

/// sc-24159/sc-24160 (epic 24107 S11/S12): a Qwen Image 2.1 T2I training job is native-only — MLX
/// on a Mac, Candle off-Mac — for both adapter kinds. A generic descriptor still refuses it (there is
/// no generic 2.1 trainer), while BOTH the mlx and the candle worker claim it.
#[test]
fn qwen_image_2_1_training_is_claimable_by_the_native_mlx_and_candle_workers() {
    for (native_worker, gpu_id) in [("worker-mlx", "mlx"), ("worker-candle", "0")] {
        for network_type in ["lora", "lokr"] {
            let store = store(&format!("qwen-2-1-training-{native_worker}-{network_type}"));
            register_gpu_worker(&store, "worker-torch", "cuda:0", training_caps());
            let job = store
                .create_job(mlx_training_job(
                    "qwen_image_2_1_lora",
                    "qwen_image_2_1",
                    network_type,
                    false,
                    "auto",
                ))
                .expect("job creates");
            assert!(
                store
                    .claim_portable("worker-torch")
                    .expect("torch claim ok")
                    .is_none(),
                "a generic worker must refuse qwen_image_2_1_lora/{network_type} — no 2.1 trainer"
            );
            let caps = if gpu_id == "mlx" {
                training_caps()
            } else {
                candle_training_caps()
            };
            register_gpu_worker(&store, native_worker, gpu_id, caps);
            let claimed = store
                .claim_portable(native_worker)
                .unwrap_or_else(|error| panic!("{native_worker} claim ok: {error:?}"))
                .unwrap_or_else(|| {
                    panic!("{native_worker} must claim qwen_image_2_1_lora/{network_type}")
                });
            assert_eq!(claimed.id, job.id, "{native_worker}/{network_type}");
        }
    }
}

/// sc-24161/sc-24162 (epic 24107 S13/S14): a Qwen Image 2.1 instruction-EDIT training job is
/// claimed by BOTH native workers (the MLX and the Candle 2.1 trainers train edit pairs), for both
/// network types, and never by a generic worker; a forged plan naming another base is refused by
/// the candle exception.
#[test]
fn qwen_image_2_1_edit_training_is_claimable_by_the_native_mlx_and_candle_workers() {
    for (native_worker, gpu_id) in [("worker-mlx", "mlx"), ("worker-candle", "0")] {
        for network_type in ["lora", "lokr"] {
            let store = store(&format!(
                "qwen-2-1-edit-training-{native_worker}-{network_type}"
            ));
            register_gpu_worker(&store, "worker-torch", "cuda:0", training_caps());
            let job = store
                .create_job(mlx_training_job(
                    "qwen_image_2_1_edit_lora",
                    "qwen_image_2_1",
                    network_type,
                    false,
                    "auto",
                ))
                .expect("job creates");
            assert!(
                store
                    .claim_portable("worker-torch")
                    .expect("torch claim ok")
                    .is_none(),
                "a generic worker must refuse qwen_image_2_1_edit_lora/{network_type}"
            );
            let caps = if gpu_id == "mlx" {
                training_caps()
            } else {
                candle_training_caps()
            };
            register_gpu_worker(&store, native_worker, gpu_id, caps);
            let claimed = store
                .claim_portable(native_worker)
                .unwrap_or_else(|error| panic!("{native_worker} claim ok: {error:?}"))
                .unwrap_or_else(|| {
                    panic!("{native_worker} must claim qwen_image_2_1_edit_lora/{network_type}")
                });
            assert_eq!(claimed.id, job.id, "{native_worker}/{network_type}");
        }
    }
    // Base gate: the edit kernel over the 2512 base never reaches the candle 2.1 trainer.
    let store = store("qwen-2-1-edit-training-forged-base");
    register_gpu_worker(&store, "worker-candle", "0", candle_training_caps());
    store
        .create_job(mlx_training_job(
            "qwen_image_2_1_edit_lora",
            "qwen_image",
            "lora",
            false,
            "auto",
        ))
        .expect("job creates");
    assert!(store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .is_none());
}

#[test]
fn ltx_training_runs_on_candle_with_no_torch_fallback() {
    // The stable kernel name is historical: LTX is native-Rust-only and has both MLX and candle
    // trainers. A generic descriptor must defer while a candle worker may claim it.
    let store = store("candle-route-ltx");
    register_gpu_worker(&store, "worker-candle", "0", candle_training_caps());
    register_gpu_worker(&store, "worker-torch", "cuda:0", training_caps());
    let job = store
        .create_job(mlx_training_job(
            "ltx_mlx_lora",
            "ltx_2_3",
            "lora",
            false,
            "auto",
        ))
        .expect("job creates");
    assert!(
        store
            .claim_portable("worker-torch")
            .expect("torch claim ok")
            .is_none(),
        "torch must refuse ltx_mlx_lora (native-only, no torch trainer)"
    );
    let claimed = store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .expect("candle claims LTX training");
    assert_eq!(claimed.id, job.id);
}

#[test]
fn ltx_training_remains_claimable_by_the_mlx_worker() {
    let store = store("mlx-training-ltx-only");
    // sc-3049 retired the Python MLX LTX trainer, so `ltx_mlx_lora` is native-only: a generic
    // worker must NOT claim it — it stays queued for the mlx worker.
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    let job = store
        .create_job(mlx_training_job(
            "ltx_mlx_lora",
            "ltx_2_3",
            "lora",
            false,
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());

    // MLX routing remains intact on Mac.
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the LTX training job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn krea_training_has_no_torch_fallback_but_runs_on_either_rust_backend() {
    let store = store("training-krea-no-torch");
    // Krea 2 (epic 7565) trains on a native Rust trainer, so — like LTX — a generic worker must NOT
    // claim a `krea_lora` job. Like LTX, it runs on BOTH native backends:
    // the mlx worker (Mac) and the candle worker (off-Mac).
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    let job = store
        .create_job(mlx_training_job(
            "krea_lora",
            "krea_2_raw",
            "lora",
            false,
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses Krea because it has no matching native trainer.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());

    // The candle worker claims it off-Mac (sc-8614), so Krea is native on both Rust backends.
    register_gpu_worker(&store, "worker-candle", "0", candle_training_caps());
    let claimed = store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .expect("candle claims the Krea training job");
    assert_eq!(claimed.id, job.id);
}

/// A ControlNet Training Studio job (epic 10159, sc-10162): the `control_training` job type carrying a
/// resolved `krea_control` plan. Mirrors `mlx_training_job` but with no dry-run mode (the studio job
/// always renders + trains).
fn control_training_job(requested_gpu: &str) -> CreateJob {
    CreateJob {
        job_type: JobType::ControlTraining,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(json!({
            "outputName": "my pose control",
            "plan": {
                "planVersion": 1,
                "target": { "kernel": "krea_control", "baseModel": "krea_2_raw" },
                "config": { "advanced": { "controlType": "pose" } }
            }
        })),
        requested_gpu: requested_gpu.to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

#[test]
fn control_training_routes_to_candle_only() {
    // The Krea pose-ControlNet trainer is candle-only (epic 10159): it has no MLX trainer (the MLX
    // control lane is B5/sc-10177), so a generic or mlx descriptor refuses `control_training`;
    // only the candle worker claims it.
    let store = store("control-training-candle-only");
    register_gpu_worker(&store, "worker-torch", "cuda:0", training_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());
    let job = store
        .create_job(control_training_job("auto"))
        .expect("job creates");

    // The synthetic generic descriptor refuses because it has no native control trainer.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    // MLX refuses (no MLX control trainer yet).
    assert!(store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .is_none());

    // The candle worker is the only home for it.
    register_gpu_worker(&store, "worker-candle", "0", candle_training_caps());
    let claimed = store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .expect("candle claims the control training job");
    assert_eq!(claimed.id, job.id);
}

#[test]
fn krea_training_runs_on_the_mlx_worker() {
    let store = store("mlx-training-krea");
    // On Mac the mlx worker is Krea's home (the off-Mac candle path is covered separately).
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    let job = store
        .create_job(mlx_training_job(
            "krea_lora",
            "krea_2_raw",
            "lora",
            false,
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());

    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the Krea training job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn lokr_krea_training_stays_mlx_eligible() {
    let store = store("mlx-training-krea-lokr");
    // Unlike Wan (no MLX Kronecker merge), Krea's native trainer + Turbo inference seam both
    // handle LoKr, so a LoKr `krea_lora` job stays MLX-eligible.
    register_gpu_worker(&store, "worker-torch", "mps", training_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", training_caps());
    let job = store
        .create_job(mlx_training_job(
            "krea_lora",
            "krea_2_raw",
            "lokr",
            false,
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses Krea; the mlx worker claims the LoKr job.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the Krea LoKr training job");
    assert_eq!(claimed.id, job.id);
}

// --- Video routing (epic 3018, sc-3036) ---

fn video_caps() -> Vec<WorkerCapability> {
    vec![
        WorkerCapability::Gpu,
        WorkerCapability::VideoGenerate,
        // The macOS MLX worker also advertises the clip-conditioning job types (sc-3522)
        // and replace_person → Wan-VACE (sc-3521).
        WorkerCapability::VideoExtend,
        WorkerCapability::VideoBridge,
        WorkerCapability::PersonReplace,
    ]
}

fn video_job_with(payload: Value, requested_gpu: &str) -> CreateJob {
    video_job_typed(JobType::VideoGenerate, payload, requested_gpu)
}

fn video_job_typed(job_type: JobType, payload: Value, requested_gpu: &str) -> CreateJob {
    CreateJob {
        job_type,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(payload),
        requested_gpu: requested_gpu.to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

/// sc-26691, the upgrade window: a MiniMax-H3 job queued before `referenceImageResizeMode`
/// existed carries no key, and the worker that claims it renders the engine default `match`. The
/// claim stamps exactly that onto the PERSISTED job, so its later replay reproduces what ran
/// rather than reading the absence as a pre-upgrade (`diffusers`) render.
#[test]
fn claiming_an_unstamped_h3_job_stamps_the_resize_mode_it_renders() {
    let store = store("h3-claim-resize-stamp");
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());
    let legacy = store
        .create_job(video_job_with(
            json!({
                "model": "minimax_h3",
                "mode": "text_to_video",
                "prompt": "a lighthouse",
                "advanced": { "referenceImageShortEdge": 1536 }
            }),
            "auto",
        ))
        .expect("job creates");
    assert!(legacy.payload["advanced"]
        .get("referenceImageResizeMode")
        .is_none());

    let claimed = store
        .claim_portable("worker-mlx")
        .expect("claim ok")
        .expect("the mlx worker claims the H3 job");
    assert_eq!(claimed.id, legacy.id);
    assert_eq!(
        claimed.payload["advanced"]["referenceImageResizeMode"],
        json!("match")
    );
    assert_eq!(
        claimed.payload["advanced"]["referenceImageShortEdge"],
        json!(1536)
    );
    let persisted = store.get_job(&legacy.id).expect("job reads");
    assert_eq!(
        persisted.payload["advanced"]["referenceImageResizeMode"],
        json!("match"),
        "the stamp is durable, not only in the claim response"
    );
}

#[test]
fn mlx_eligible_video_job_defers_from_torch_worker_to_idle_mlx_worker() {
    let store = store("mlx-video-routing-defer");
    register_gpu_worker(&store, "worker-torch", "mps", video_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

    let job = store
        .create_job(video_job_with(
            json!({ "model": "wan_2_2", "mode": "text_to_video", "prompt": "a misty fjord" }),
            "auto",
        ))
        .expect("job creates");

    // The synthetic generic descriptor refuses the MLX-eligible job; the idle mlx worker claims it.
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn mlx_worker_excluded_from_advanced_mode_video_job() {
    let store = store("mlx-video-routing-exclude");
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

    // extend_clip / video_bridge are refused on engines with no keyframe path — the 14B Wan MoE
    // here (sc-3522 / sc-3357: LTX + Wan TI2V-5B serve them on MLX, the MoE engines do not); no
    // native worker claims this one, so production leaves it queued.
    let job = store
        .create_job(video_job_with(
            json!({ "model": "wan_2_2_t2v_14b", "mode": "extend_clip" }),
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .is_none());

    register_gpu_worker(&store, "worker-candle", "0", with_candle(video_caps()));
    assert!(store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .is_none());
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn replace_person_job_defers_from_torch_worker_to_idle_mlx_worker() {
    // sc-3521 cutover: replace_person → native Wan-VACE is MLX-eligible on the replace-capable
    // models, so the generic test descriptor refuses it and an idle mlx worker claims it.
    let store = store("mlx-video-routing-replace");
    register_gpu_worker(&store, "worker-torch", "mps", video_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

    let job = store
        .create_job(video_job_typed(
            JobType::PersonReplace,
            json!({
                "model": "wan_2_2", "mode": "replace_person",
                "sourceClipAssetId": "clip", "personTrackId": "track_1", "characterId": "char_1"
            }),
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the replace_person job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn flf_video_job_defers_from_torch_worker_to_idle_mlx_worker() {
    // sc-3055 cutover: first_last_frame is MLX-eligible on the FLF-capable engines (LTX +
    // Wan TI2V-5B `wan_2_2`), so the generic test descriptor refuses it and mlx claims it.
    for model in ["ltx_2_3", "wan_2_2"] {
        let store = store(&format!("mlx-video-routing-flf-{model}"));
        register_gpu_worker(&store, "worker-torch", "mps", video_caps());
        register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

        let job = store
            .create_job(video_job_with(
                json!({
                    "model": model, "mode": "first_last_frame",
                    "sourceAssetId": "a", "lastFrameAssetId": "b"
                }),
                "auto",
            ))
            .expect("job creates");

        assert!(
            store
                .claim_portable("worker-torch")
                .expect("torch claim ok")
                .is_none(),
            "{model}: torch defers FLF to the idle mlx worker"
        );
        let claimed = store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .expect("mlx claims the FLF job");
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
    }
}

#[test]
fn flf_video_job_stays_queued_for_non_flf_capable_wan_moe() {
    // FLF on the 14B Wan MoE engines has no native engine Keyframe path and remains queued.
    let store = store("mlx-video-routing-flf-moe");
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

    let job = store
        .create_job(video_job_with(
            json!({ "model": "wan_2_2_t2v_14b", "mode": "first_last_frame" }),
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .is_none());

    register_gpu_worker(&store, "worker-candle", "0", with_candle(video_caps()));
    assert!(store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .is_none());
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn clip_conditioning_video_job_defers_from_torch_worker_to_idle_mlx_worker() {
    // sc-3522 / sc-3357 cutover: extend_clip / video_bridge are MLX-eligible on the LTX IC-LoRA
    // path and Wan TI2V-5B (`wan_2_2`, boundary-keyframe conditioning), so the generic test
    // descriptor refuses the dedicated job types and an idle mlx worker claims them.
    for (job_type, mode) in [
        (JobType::VideoExtend, "extend_clip"),
        (JobType::VideoBridge, "video_bridge"),
    ] {
        for model in ["ltx_2_3", "ltx_2_3_eros", "wan_2_2"] {
            let store = store(&format!("mlx-video-routing-clip-{mode}-{model}"));
            register_gpu_worker(&store, "worker-torch", "mps", video_caps());
            register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

            let loras = model
                .starts_with("ltx_")
                .then(|| json!([{ "conditioningRole": "ic_lora" }]));
            let job = store
                .create_job(video_job_typed(
                    job_type.clone(),
                    json!({
                        "model": model, "mode": mode,
                        "sourceClipAssetId": "left", "bridgeRightClipAssetId": "right",
                        "loras": loras,
                    }),
                    "auto",
                ))
                .expect("job creates");

            assert!(
                store
                    .claim_portable("worker-torch")
                    .expect("torch claim ok")
                    .is_none(),
                "{model}/{mode}: torch defers the clip job to the idle mlx worker"
            );
            let claimed = store
                .claim_portable("worker-mlx")
                .expect("mlx claim ok")
                .expect("mlx claims the clip job");
            assert_eq!(claimed.id, job.id);
            assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
        }
    }
}

#[test]
fn clip_conditioning_video_job_stays_off_mlx_for_wan_moe_engines() {
    // extend_clip / video_bridge have no MLX `Keyframe` path on the 14B Wan MoE engines, so the
    // mlx worker refuses them even though it advertises VideoExtend/VideoBridge. (Wan TI2V-5B
    // `wan_2_2` IS MLX-eligible — sc-3357 — and is covered by the defer test above.) The candle
    // Wan-VACE lane serves both modes for the MoE model (sc-5494), so the candle worker claims them.
    for (job_type, mode) in [
        (JobType::VideoExtend, "extend_clip"),
        (JobType::VideoBridge, "video_bridge"),
    ] {
        let store = store(&format!("mlx-video-routing-clip-wan-moe-{mode}"));
        register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

        let job = store
            .create_job(video_job_typed(
                job_type.clone(),
                json!({
                    "model": "wan_2_2_t2v_14b", "mode": mode,
                    "sourceClipAssetId": "left", "bridgeRightClipAssetId": "right",
                }),
                "auto",
            ))
            .expect("job creates");

        assert!(
            store
                .claim_portable("worker-mlx")
                .expect("mlx claim ok")
                .is_none(),
            "{mode}: mlx worker must not claim a 14B Wan MoE clip job"
        );

        register_gpu_worker(&store, "worker-candle", "0", with_candle(video_caps()));
        let claimed = store
            .claim_portable("worker-candle")
            .expect("candle claim ok")
            .expect("candle claims the Wan clip job");
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("0"));
    }
}

#[test]
fn mlx_eligible_video_job_falls_back_to_torch_when_no_mlx_worker() {
    let store = store("mlx-video-routing-fallback");
    register_gpu_worker(&store, "worker-torch", "cuda:0", with_candle(video_caps()));

    let job = store
        .create_job(video_job_with(
            json!({ "model": "ltx_2_3", "mode": "text_to_video", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");

    let claimed = store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .expect("torch claims the job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("cuda:0"));
}

#[test]
fn explicit_gpu_video_job_is_not_deferred_to_mlx_worker() {
    let store = store("mlx-video-routing-explicit-gpu");
    register_gpu_worker(&store, "worker-candle", "0", with_candle(video_caps()));
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

    let job = store
        .create_job(video_job_with(
            json!({ "model": "wan_2_2", "mode": "text_to_video", "prompt": "p" }),
            "0",
        ))
        .expect("job creates");

    let claimed = store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .expect("candle claims the explicit-gpu job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("0"));
}

#[test]
fn lokr_on_wan_video_routes_to_mlx() {
    let store = store("mlx-video-lokr-wan");
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

    // LoKr-on-Wan now routes to MLX (epic 3641 / sc-3644): the Wan engine merges the Kronecker
    // delta in-place (merge_one_lokr, sc-2393) — the old gate was a routing caution, not an engine
    // limit. Wan LoKr training is a separate native-support decision.
    let job = store
        .create_job(video_job_with(
            json!({
                "model": "wan_2_2_t2v_14b",
                "mode": "text_to_video",
                "loras": [{ "path": "a.safetensors", "networkType": "lokr" }]
            }),
            "auto",
        ))
        .expect("job creates");

    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the LoKr-on-Wan video job");
    assert_eq!(claimed.id, job.id);
}

#[test]
fn lokr_on_ltx_video_routes_to_mlx_worker() {
    let store = store("mlx-video-lokr-ltx");
    register_gpu_worker(&store, "worker-torch", "mps", video_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", video_caps());

    // LoKr-on-LTX stays MLX; the Rust engine applies it natively.
    let job = store
        .create_job(video_job_with(
            json!({
                "model": "ltx_2_3",
                "mode": "text_to_video",
                "loras": [{ "path": "a.safetensors", "networkType": "lokr" }]
            }),
            "auto",
        ))
        .expect("job creates");

    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims the LoKr-on-LTX job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn flux_schnell_txt2img_routes_to_mlx_worker() {
    let store = store("mlx-routing-flux");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // FLUX.1 txt2img (sc-3023) is MLX-eligible → defers to the idle mlx worker.
    let job = store
        .create_job(image_job_with(
            json!({ "model": "flux_schnell", "prompt": "a red fox" }),
            "auto",
        ))
        .expect("job creates");
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims flux txt2img");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn kolors_txt2img_routes_to_mlx_worker() {
    let store = store("mlx-routing-kolors");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // Kolors plain T2I (sc-3875) is MLX-eligible → defers to the idle mlx worker.
    let job = store
        .create_job(image_job_with(
            json!({ "model": "kolors", "prompt": "a red fox" }),
            "auto",
        ))
        .expect("job creates");
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims kolors txt2img");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn kolors_advanced_modes_route_to_mlx() {
    // epic 3090: kolors runs its full surface on MLX — img2img (sc-4765, `edit_image` +
    // `sourceAssetId`), the IP-Adapter-Plus reference (sc-4767, `referenceAssetId`) and the
    // strict-pose tier (sc-4766 / engine sc-5012, `advanced.poses` + a reference) — all defer to the
    // idle mlx worker.
    for (index, payload) in [
        json!({
            "model": "kolors",
            "mode": "edit_image",
            "sourceAssetId": "asset_1",
            "prompt": "p"
        }),
        json!({
            "model": "kolors",
            "mode": "character_image",
            "referenceAssetId": "asset_1",
            "prompt": "p"
        }),
        json!({
            "model": "kolors",
            "mode": "character_image",
            "referenceAssetId": "asset_1",
            "advanced": { "poses": [{ "keypoints": [] }] },
            "prompt": "p"
        }),
    ]
    .into_iter()
    .enumerate()
    {
        let store = store(&format!("mlx-routing-kolors-advanced-{index}"));
        register_gpu_worker(&store, "worker-torch", "mps", image_edit_caps());
        register_gpu_worker(&store, "worker-mlx", "mlx", image_edit_caps());
        let job = store
            .create_job(image_edit_job_with(payload, "auto"))
            .expect("job creates");
        assert!(store
            .claim_portable("worker-torch")
            .expect("torch claim ok")
            .is_none());
        let claimed = store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .expect("mlx claims kolors advanced job");
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
    }
}

#[test]
fn flux_reference_job_routes_to_mlx() {
    let store = store("mlx-routing-flux-reference");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // FLUX.1 reference/IP-Adapter (epic 3621) runs natively on Rust/MLX; the synthetic generic
    // descriptor refuses it and mlx claims it.
    let job = store
        .create_job(image_job_with(
            json!({ "model": "flux_dev", "prompt": "p", "referenceAssetId": "asset_1" }),
            "auto",
        ))
        .expect("job creates");
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims flux reference job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn qwen_txt2img_and_strict_pose_route_to_mlx() {
    let store = store("mlx-routing-qwen");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // Plain qwen txt2img → MLX worker.
    let txt2img = store
        .create_job(image_job_with(
            json!({ "model": "qwen_image", "prompt": "a red fox" }),
            "auto",
        ))
        .expect("txt2img job creates");
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims qwen txt2img");
    assert_eq!(claimed.id, txt2img.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
    store
        .update_job_progress(
            &claimed.id,
            ProgressUpdate {
                status: JobStatus::Completed,
                stage: ProgressStage::Completed,
                progress: 1.0,
                message: "Done".to_owned(),
                error: None,
                result: Some(object(json!({ "assetIds": ["asset-qwen"] }))),
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id: Some("worker-mlx".to_owned()),
            },
        )
        .expect("txt2img job completes");

    // A strict-pose qwen job routes to the MLX ControlNet path (epic 3401 / sc-3575).
    let pose = store
        .create_job(image_job_with(
            json!({
                "model": "qwen_image",
                "prompt": "a red fox",
                "advanced": { "poses": [{ "id": "p1" }] }
            }),
            "auto",
        ))
        .expect("pose job creates");
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims qwen pose job");
    assert_eq!(claimed.id, pose.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn flux2_klein_variants_route_to_mlx_worker() {
    let store = store("mlx-routing-flux2");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // All three FLUX.2-klein txt2img variants + FLUX.2-dev route to the MLX worker on Mac; the
    // corresponding Candle/CUDA routes own them off-Mac.
    for model in [
        "flux2_klein_9b",
        "flux2_klein_9b_kv",
        "flux2_klein_9b_true_v2",
        "flux2_dev",
    ] {
        let job = store
            .create_job(image_job_with(
                json!({ "model": model, "prompt": "a red fox" }),
                "auto",
            ))
            .unwrap_or_else(|_| panic!("{model} job creates"));
        assert!(
            store
                .claim_portable("worker-torch")
                .expect("torch claim ok")
                .is_none(),
            "{model} should defer off the torch worker"
        );
        let claimed = store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .unwrap_or_else(|| panic!("mlx claims {model}"));
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
        // Completing the job returns the mlx worker to idle (the deferral only fires
        // toward an *idle* mlx worker), so the next variant defers to it too.
        store
            .update_job_progress(
                &claimed.id,
                ProgressUpdate {
                    status: JobStatus::Completed,
                    stage: ProgressStage::Completed,
                    progress: 1.0,
                    message: "done".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("worker-mlx".to_owned()),
                },
            )
            .expect("complete job");
    }
}

#[test]
fn flux2_edit_reference_job_routes_to_mlx_worker() {
    let store = store("mlx-routing-flux2-edit");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // A FLUX.2 edit/reference job (sc-3029) routes to the MLX worker on Mac; the native Candle edit
    // lane owns the same shape off-Mac (sc-3025 originally kept these on Python).
    let job = store
        .create_job(image_job_with(
            json!({
                "model": "flux2_klein_9b_kv",
                "mode": "edit_image",
                "prompt": "make it golden hour",
                "sourceAssetId": "asset_1"
            }),
            "auto",
        ))
        .expect("job creates");
    assert!(store
        .claim_portable("worker-torch")
        .expect("torch claim ok")
        .is_none());
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims flux2 edit job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn sdxl_and_realvisxl_route_to_mlx_worker() {
    let store = store("mlx-routing-sdxl");
    register_gpu_worker(&store, "worker-torch", "mps", image_caps());
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // `realvisxl_lightning` (sc-6075) is a txt2img-only few-step sibling on the same `sdxl`
    // engine, so a plain text-to-image job routes to MLX just like the base ids.
    for model in ["sdxl", "realvisxl", "realvisxl_lightning"] {
        let job = store
            .create_job(image_job_with(
                json!({ "model": model, "prompt": "a red fox" }),
                "auto",
            ))
            .unwrap_or_else(|_| panic!("{model} job creates"));
        assert!(
            store
                .claim_portable("worker-torch")
                .expect("torch claim ok")
                .is_none(),
            "{model} should defer off the torch worker"
        );
        let claimed = store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .unwrap_or_else(|| panic!("mlx claims {model}"));
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
        store
            .update_job_progress(
                &claimed.id,
                ProgressUpdate {
                    status: JobStatus::Completed,
                    stage: ProgressStage::Completed,
                    progress: 1.0,
                    message: "done".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("worker-mlx".to_owned()),
                },
            )
            .expect("complete job");
    }

    // sc-3060: SDXL reference/IP-Adapter + edit_image (inpaint/outpaint) now run on the Rust
    // engine, so the generic test descriptor refuses them and they route to the mlx worker.
    for payload in [
        json!({ "model": "sdxl", "prompt": "p", "referenceAssetId": "asset_1" }),
        json!({ "model": "sdxl", "prompt": "p", "mode": "edit_image", "sourceAssetId": "src_1" }),
        json!({ "model": "sdxl", "prompt": "p", "mode": "edit_image",
                "sourceAssetId": "src_1", "maskAssetId": "mask_1" }),
    ] {
        let job = store
            .create_job(image_job_with(payload, "auto"))
            .expect("advanced job creates");
        assert!(
            store
                .claim_portable("worker-torch")
                .expect("torch claim ok")
                .is_none(),
            "sdxl advanced should defer off the torch worker"
        );
        let claimed = store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .expect("mlx claims sdxl advanced job");
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
        store
            .update_job_progress(
                &claimed.id,
                ProgressUpdate {
                    status: JobStatus::Completed,
                    stage: ProgressStage::Completed,
                    progress: 1.0,
                    message: "done".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("worker-mlx".to_owned()),
                },
            )
            .expect("complete job");
    }

    // A third-party LyCORIS LoRA now applies on the SDXL merge path (epic 3641, sc-3671) → MLX.
    let lycoris = store
        .create_job(image_job_with(
            json!({ "model": "sdxl", "prompt": "p", "loras": [{ "networkType": "lycoris" }] }),
            "auto",
        ))
        .expect("lycoris job creates");
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims sdxl lycoris job");
    assert_eq!(claimed.id, lycoris.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

#[test]
fn realvisxl_lightning_conditioning_stays_off_mlx() {
    // sc-6075: RealVisXL Lightning is txt2img-only — the engine's few-step `lightning` sampler
    // rejects reference/img2img conditioning. A reference or edit_image job is therefore NOT
    // MLX-eligible (`realvisxl_lightning_mlx_eligible`). No native lane serves the shape, so the
    // shipped candle worker declines it too and production leaves it queued.
    for (label, payload) in [
        (
            "reference",
            json!({ "model": "realvisxl_lightning", "prompt": "p", "referenceAssetId": "asset_1" }),
        ),
        (
            "edit",
            json!({ "model": "realvisxl_lightning", "prompt": "p", "mode": "edit_image",
                    "sourceAssetId": "src_1" }),
        ),
    ] {
        let store = store(&format!("mlx-routing-realvisxl-lightning-{label}"));
        register_gpu_worker(&store, "worker-candle", "0", with_candle(image_caps()));
        register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());
        let job = store
            .create_job(image_job_with(payload, "auto"))
            .expect("lightning conditioned job creates");
        assert!(
            store
                .claim_portable("worker-mlx")
                .expect("mlx claim ok")
                .is_none(),
            "{label}: txt2img-only lightning conditioning must not route to the mlx worker"
        );
        assert!(
            store
                .claim_portable("worker-candle")
                .expect("candle claim ok")
                .is_none(),
            "{label}: no native lane serves lightning conditioning"
        );
        assert_eq!(
            store.get_job(&job.id).expect("job loads").status,
            JobStatus::Queued,
            "{label}"
        );
    }
}

#[test]
fn image_detail_routes_to_mlx_worker() {
    // sc-3060: the tile-ControlNet detail refine (`image_detail`) now runs on the Rust
    // engine for SDXL-family backbones, so the generic test descriptor refuses it and it routes to
    // the `mlx` worker; a third-party LyCORIS LoRA also runs on MLX now (epic 3641, sc-3671).
    let store = store("mlx-routing-detail");
    let caps = vec![
        WorkerCapability::Gpu,
        WorkerCapability::ImageGenerate,
        WorkerCapability::ImageDetail,
    ];
    register_gpu_worker(&store, "worker-torch", "mps", caps.clone());
    register_gpu_worker(&store, "worker-mlx", "mlx", caps);

    let detail_job = |payload: Value| CreateJob {
        job_type: JobType::ImageDetail,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(payload),
        requested_gpu: "auto".to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    };

    for model in [
        "sdxl",
        "realvisxl",
        "illustrious_xl_v1",
        "illustrious_xl_v2",
    ] {
        let job = store
            .create_job(detail_job(
                json!({ "model": model, "sourceAssetId": "asset_src" }),
            ))
            .unwrap_or_else(|_| panic!("{model} detail job creates"));
        assert!(
            store
                .claim_portable("worker-torch")
                .expect("torch claim ok")
                .is_none(),
            "{model} detail should defer off the torch worker"
        );
        let claimed = store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .unwrap_or_else(|| panic!("mlx claims {model} detail"));
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
        store
            .update_job_progress(
                &claimed.id,
                ProgressUpdate {
                    status: JobStatus::Completed,
                    stage: ProgressStage::Completed,
                    progress: 1.0,
                    message: "done".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("worker-mlx".to_owned()),
                },
            )
            .expect("complete detail job");
    }

    // A LyCORIS detail job now applies on the SDXL merge path (epic 3641) → MLX.
    let lycoris = store
        .create_job(detail_job(json!({
            "model": "realvisxl",
            "sourceAssetId": "asset_src",
            "loras": [{ "networkType": "lycoris" }]
        })))
        .expect("lycoris detail job creates");
    let claimed = store
        .claim_portable("worker-mlx")
        .expect("mlx claim ok")
        .expect("mlx claims lycoris detail job");
    assert_eq!(claimed.id, lycoris.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

/// DLSS 5 needs a set-up card, so only a worker that advertises it may claim the job, however many
/// other candle GPUs are idle.
#[test]
fn only_a_worker_set_up_for_dlss5_claims_the_job() {
    let store = store("dlss5-routing");
    let candle = WorkerCapability::Unknown("candle".to_owned());
    register_gpu_worker(
        &store,
        "worker-plain",
        "0",
        vec![
            WorkerCapability::Gpu,
            WorkerCapability::ImageDepth,
            candle.clone(),
        ],
    );
    let job = store
        .create_job(CreateJob {
            job_type: JobType::ImageDlss5,
            project_id: Some("project-1".to_owned()),
            project_name: Some("Project 1".to_owned()),
            payload: object(json!({ "projectId": "project-1", "sourceAssetId": "asset_src" })),
            requested_gpu: "auto".to_owned(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("DLSS 5 job creates");
    assert!(store
        .claim_portable("worker-plain")
        .expect("claim ok")
        .is_none());

    register_gpu_worker(
        &store,
        "worker-dlss5",
        "1",
        vec![WorkerCapability::Gpu, WorkerCapability::ImageDlss5, candle],
    );
    let claimed = store
        .claim_portable("worker-dlss5")
        .expect("claim ok")
        .expect("the set-up worker claims it");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("1"));
}

#[test]
fn native_candle_utility_capabilities_dispatch_supported_shapes_only() {
    let store = store("candle-routing-native-utilities");
    register_gpu_worker(
        &store,
        "worker-candle",
        "0",
        vec![
            WorkerCapability::Gpu,
            WorkerCapability::ImageDetail,
            WorkerCapability::ImageSegment,
            WorkerCapability::ImageDepth,
            WorkerCapability::DatasetAnalysis,
            WorkerCapability::Unknown("candle".to_owned()),
        ],
    );

    let utility_job = |job_type, payload: Value| CreateJob {
        job_type,
        project_id: Some("project-1".to_owned()),
        project_name: Some("Project 1".to_owned()),
        payload: object(payload),
        requested_gpu: "auto".to_owned(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    };

    for (label, job_type, payload) in [
        (
            "SDXL detail",
            JobType::ImageDetail,
            json!({ "model": "illustrious_xl_v2", "sourceAssetId": "asset_src" }),
        ),
        (
            "SAM3 box segment",
            JobType::ImageSegment,
            json!({ "sourceAssetId": "asset_src", "box": [8, 12, 64, 80] }),
        ),
        (
            "Iris depth",
            JobType::ImageDepth,
            json!({ "sourceAssetId": "asset_src", "resolution": { "mode": "capped", "maxSide": 1024 } }),
        ),
        (
            "CLIP dataset analysis",
            JobType::DatasetAnalysis,
            json!({ "datasetId": "dataset-1", "items": [] }),
        ),
    ] {
        let job = store
            .create_job(utility_job(job_type, payload))
            .unwrap_or_else(|_| panic!("{label} job creates"));
        let claimed = store
            .claim_portable("worker-candle")
            .expect("candle claim succeeds")
            .unwrap_or_else(|| panic!("candle claims {label}"));
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.assigned_gpu.as_deref(), Some("0"));
        store
            .update_job_progress(
                &claimed.id,
                ProgressUpdate {
                    status: JobStatus::Completed,
                    stage: ProgressStage::Completed,
                    progress: 1.0,
                    message: "done".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("worker-candle".to_owned()),
                },
            )
            .expect("complete native utility job");
    }

    let unsupported = store
        .create_job(utility_job(
            JobType::ImageDetail,
            json!({ "model": "flux2_dev", "sourceAssetId": "asset_src" }),
        ))
        .expect("unsupported detail job creates");
    assert!(
        store
            .claim_portable("worker-candle")
            .expect("candle decline succeeds")
            .is_none(),
        "a coarse image_detail advertisement must not claim a non-SDXL request"
    );
    assert_eq!(
        store.get_job(&unsupported.id).expect("job remains").status,
        JobStatus::Queued
    );
}

#[test]
fn non_mlx_model_image_job_is_not_routed_to_mlx_worker() {
    let store = store("mlx-routing-non-mlx-model");
    register_gpu_worker(&store, "worker-candle", "0", with_candle(image_caps()));
    register_gpu_worker(&store, "worker-mlx", "mlx", image_caps());

    // An unsupported image model shape with no mlx-gen engine (`pulid_flux_dev` plain txt2img) is
    // refused by the mlx worker. Production has no Python fallback and the candle lane has no
    // route for it either; the shape remains queued.
    let job = store
        .create_job(image_job_with(
            json!({ "model": "pulid_flux_dev", "prompt": "p" }),
            "auto",
        ))
        .expect("job creates");

    assert!(
        store
            .claim_portable("worker-mlx")
            .expect("mlx claim ok")
            .is_none(),
        "the mlx worker must not claim the non-MLX-model job"
    );
    assert!(store
        .claim_portable("worker-candle")
        .expect("candle claim ok")
        .is_none());
    assert_eq!(
        store.get_job(&job.id).expect("job loads").status,
        JobStatus::Queued
    );
}

#[test]
fn mlx_worker_claims_eligible_job_with_idle_mps_worker_present() {
    // Regression for the auto-GPU deferral deadlock (sc-3289): an Apple-Silicon
    // mlx worker reports no utilization (the real `gpu_utilization("mlx")` probes
    // nvidia-smi and finds nothing -> None), while an idle synthetic MPS descriptor does
    // report utilization. A queued auto MLX-eligible job (here flux2_klein_9b_kv
    // text_to_image) must be claimed by the mlx worker; the mps worker must defer
    // it. Before the fix, `dispatch_score` scored the no-utilization mlx worker as
    // a GPU with 0 MB free, so `should_defer_auto_gpu_claim` made the mlx worker
    // defer to the "healthier" mps worker, which deferred the same job back to the
    // mlx worker -> the job sat on "Waiting for an available worker" forever.
    let store = store("mlx-claims-with-mps-present");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "mlx-worker".to_owned(),
            gpu_id: "mlx".to_owned(),
            gpu_name: Some("Apple Silicon (MLX)".to_owned()),
            capabilities: vec![
                WorkerCapability::Gpu,
                WorkerCapability::ImageGenerate,
                WorkerCapability::ImageDetail,
                WorkerCapability::VideoGenerate,
                WorkerCapability::LoraTrain,
                WorkerCapability::LoraTrainExecute,
            ],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("mlx worker registers");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "mps-worker".to_owned(),
            gpu_id: "mps".to_owned(),
            gpu_name: Some("Apple GPU (unified)".to_owned()),
            capabilities: vec![
                WorkerCapability::Gpu,
                WorkerCapability::ImageGenerate,
                WorkerCapability::ImageEdit,
                WorkerCapability::VideoGenerate,
                WorkerCapability::LoraTrain,
                WorkerCapability::LoraTrainExecute,
            ],
            loaded_models: Vec::new(),
            utilization: Some(WorkerUtilizationSnapshot {
                memory_total_mb: Some(131_072),
                memory_used_mb: Some(1_318),
                memory_free_mb: Some(129_754),
                gpu_load_percent: Some(28.0),
            }),
        })
        .expect("mps worker registers");

    let job = store
        .create_job(image_job(object(json!({
            "model": "flux2_klein_9b_kv",
            "mode": "text_to_image",
            "loras": [],
            "advanced": { "resolution": "1024x1024" },
        }))))
        .expect("job creates");

    // The synthetic MPS descriptor must defer because an idle mlx worker can run it.
    assert!(
        store
            .claim_portable("mps-worker")
            .expect("mps claim ok")
            .is_none(),
        "mps worker should defer the flux2 job to the mlx worker"
    );

    // The mlx worker must claim it.
    let claimed = store
        .claim_portable("mlx-worker")
        .expect("mlx claim ok")
        .expect("mlx worker should claim the flux2 t2i job");
    assert_eq!(claimed.id, job.id);
    assert_eq!(claimed.assigned_gpu.as_deref(), Some("mlx"));
}

/// sc-3448 — multiple workers claiming the same database concurrently must never
/// surface `database is locked`, and every job must be claimed exactly once.
///
/// Each thread uses its *own* `JobsStore` on the *same* db file, so the per-instance
/// `Mutex` no longer serializes them and claims genuinely race at the SQLite layer —
/// the cross-process contention the `busy_timeout` + `BEGIN IMMEDIATE` fix targets.
/// IMMEDIATE makes each claimer read the queued set only after holding the write lock,
/// so two claimers can't both see one job as `queued` (the old DEFERRED path raced the
/// read→write upgrade, which SQLite fails immediately as `database is locked`).
///
/// SW-7283: the racing stores wait up to 60 s for the write lock instead of the
/// production 5 s. SQLite's busy handler polls instead of queueing, so on an
/// oversubscribed host four back-to-back writers can keep one waiter off the lock
/// for the whole 5 s. Reproduced with ~4x CPU oversubscription: the failing claims
/// had waited 5.9-6.1 s, and successful ones up to 5.7 s. A host-speed timeout is
/// not the regression this test guards. A DEFERRED claim still fails at once,
/// because SQLite returns BUSY on a read->write upgrade without calling the busy
/// handler, so the longer wait does not weaken that guard.
#[test]
fn concurrent_claims_never_lock_and_stay_exactly_once() {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex as StdMutex};
    use std::thread;
    use std::time::Duration;

    const WORKERS: usize = 4;
    const JOBS: usize = 60;

    let db = temp_db("concurrent-claim");
    let path = db.path();
    let primary = JobsStore::new(path.clone());
    primary.initialize().expect("store initializes");

    for w in 0..WORKERS {
        primary
            .register_portable_worker(RegisterWorker {
                worker_id: format!("worker-{w}"),
                gpu_id: format!("gpu-{w}"),
                gpu_name: Some(format!("GPU {w}")),
                capabilities: vec![
                    WorkerCapability::ImageGenerate,
                    WorkerCapability::Unknown("candle".to_owned()),
                ],
                loaded_models: Vec::new(),
                utilization: None,
            })
            .expect("worker registers");
    }
    for j in 0..JOBS {
        primary
            .create_job(image_job(object(json!({ "prompt": format!("p{j}") }))))
            .expect("job creates");
    }
    // Bind every carrier before the race. Otherwise all four claimers race to bind
    // the same 60 rows first, and the contention under test stops being claims.
    primary
        .upgrade_historical_carriers()
        .expect("carriers bind before the race");

    let claimed: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let remaining = Arc::new(AtomicUsize::new(JOBS));
    let first_claim_start = Arc::new(Barrier::new(WORKERS));

    let mut handles = Vec::new();
    for w in 0..WORKERS {
        let path = path.clone();
        let claimed = Arc::clone(&claimed);
        let errors = Arc::clone(&errors);
        let remaining = Arc::clone(&remaining);
        let first_claim_start = Arc::clone(&first_claim_start);
        handles.push(thread::spawn(move || {
            let store = JobsStore::new(path).with_busy_timeout(Duration::from_secs(60));
            let worker_id = format!("worker-{w}");
            // Make the first claim a real SQLite race. Without this rendezvous a
            // fast first thread can drain enough rows that the test only exercises
            // sequential claims and falsely appears to prove contention safety.
            first_claim_start.wait();
            while remaining.load(Ordering::SeqCst) > 0 {
                match store.claim_portable(&worker_id) {
                    Ok(Some(job)) => {
                        claimed.lock().unwrap().push(job.id.clone());
                        remaining.fetch_sub(1, Ordering::SeqCst);
                        if let Err(error) = store.heartbeat_worker(WorkerHeartbeat {
                            worker_id: worker_id.clone(),
                            status: WorkerStatus::Busy,
                            current_job_id: Some(job.id.clone()),
                            loaded_models: Vec::new(),
                            utilization: None,
                            status_reason: None,
                        }) {
                            errors.lock().unwrap().push(format!(
                                "heartbeat_worker worker={worker_id} job={}: {error:?}",
                                job.id
                            ));
                        }
                        // Free the worker so it keeps claiming and the queue drains.
                        if let Err(error) = store.update_job_progress(
                            &job.id,
                            ProgressUpdate {
                                status: JobStatus::Completed,
                                stage: ProgressStage::Completed,
                                progress: 1.0,
                                message: "done".to_owned(),
                                error: None,
                                result: None,
                                eta_seconds: None,
                                peak_gpu_memory_pct: None,
                                peak_gpu_load_pct: None,
                                backend: None,
                                worker_id: Some(worker_id.clone()),
                            },
                        ) {
                            errors.lock().unwrap().push(format!(
                                "update_job_progress worker={worker_id} job={}: {error:?}",
                                job.id
                            ));
                        }
                    }
                    Ok(None) => thread::sleep(Duration::from_millis(1)),
                    Err(error) => errors
                        .lock()
                        .unwrap()
                        .push(format!("claim_next_job worker={worker_id}: {error:?}")),
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("claimer thread joins");
    }

    let errors = errors.lock().unwrap();
    assert!(
        errors.is_empty(),
        "claims/updates must never error under contention; saw: {errors:?}"
    );
    let claimed = claimed.lock().unwrap();
    let unique: HashSet<&String> = claimed.iter().collect();
    assert_eq!(claimed.len(), JOBS, "every job claimed (count)");
    assert_eq!(unique.len(), JOBS, "no job claimed twice");
    for job_id in claimed.iter() {
        assert_eq!(
            primary.get_job(job_id).expect("claimed job reloads").status,
            JobStatus::Completed,
            "the overlapping heartbeat must not overwrite terminal progress"
        );
    }
    for worker in 0..WORKERS {
        let snapshot = primary
            .get_worker(&format!("worker-{worker}"))
            .expect("worker reloads");
        assert_eq!(snapshot.status, WorkerStatus::Idle);
        assert_eq!(snapshot.current_job_id, None);
    }
}

/// sc-8950 / F-148 — read-only methods (list_jobs/get_job/list_workers/
/// get_worker/queue_summary) no longer take the process-wide write mutex; they
/// rely on WAL reader isolation instead. This pins the property the change
/// depends on: a reader returns correct, committed data promptly even while a
/// writer is mid-transaction holding the SQLite write lock — it takes the WAL
/// snapshot rather than blocking until the writer commits.
#[test]
fn reads_proceed_while_a_writer_holds_the_write_lock() {
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    let db = temp_db("read-during-write");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().expect("store initializes");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(object(json!({ "prompt": "committed" }))))
        .expect("job creates");
    // The committed message right after create — the reader must observe this,
    // never the writer's uncommitted overwrite below.
    let committed_message = created.message.clone();

    // A separate connection opens a BEGIN IMMEDIATE transaction (acquiring the
    // SQLite write lock) and holds it open for a beat WITHOUT committing, so its
    // pending mutation is invisible to snapshots. This models a real in-flight
    // writer; crucially it does NOT touch our JobsStore mutex, so a mutex-taking
    // reader could only stall on the SQLite lock — which WAL lets a reader skip.
    let (holding_tx, holding_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let writer_path = path.clone();
    let writer_job_id = created.id.clone();
    let writer = thread::spawn(move || {
        let connection = Connection::open(&writer_path).expect("writer db opens");
        connection
            .busy_timeout(Duration::from_millis(5000))
            .expect("busy timeout set");
        connection
            .execute_batch("begin immediate")
            .expect("write lock acquired");
        connection
            .execute(
                "update jobs set message = 'uncommitted' where id = ?1",
                params![writer_job_id],
            )
            .expect("uncommitted write applied");
        holding_tx.send(()).expect("signal holding");
        // Hold the write lock until the reader has finished.
        release_rx.recv().expect("await release");
        connection.execute_batch("rollback").expect("rollback");
    });

    holding_rx.recv().expect("writer holds the lock");

    // The read must return the COMMITTED snapshot (original message), quickly,
    // without waiting on the writer to release. A generous bound catches a
    // regression where a reader serializes behind the writer.
    let started = Instant::now();
    let loaded = store
        .get_job(&created.id)
        .expect("read while write in flight");
    let jobs = store
        .list_jobs(None, None, 100)
        .expect("list while write in flight");
    let summary = store
        .queue_summary()
        .expect("summary while write in flight");
    let elapsed = started.elapsed();

    release_tx.send(()).expect("release writer");
    writer.join().expect("writer thread joins");

    assert_eq!(
        loaded.message, committed_message,
        "reader must see the committed snapshot, not the writer's uncommitted change"
    );
    assert_ne!(
        loaded.message, "uncommitted",
        "reader must never observe the writer's uncommitted overwrite"
    );
    assert_eq!(
        jobs.len(),
        1,
        "the one committed job is visible to the reader"
    );
    assert!(
        summary.active_jobs.iter().any(|job| job.id == created.id),
        "queue summary reflects the committed job"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "reads must not block for the writer's full hold; took {elapsed:?}"
    );
}

/// sc-4172 — a zombie worker's late progress report must not resurrect a job
/// the stale sweep marked `interrupted`; terminal statuses are immutable and
/// even same-status no-op retries still require the stored owner.
#[test]
fn progress_cannot_resurrect_terminal_jobs() {
    fn report(status: JobStatus, stage: ProgressStage, worker_id: Option<&str>) -> ProgressUpdate {
        ProgressUpdate {
            status,
            stage,
            progress: 0.9,
            message: "late report".to_owned(),
            error: None,
            result: None,
            eta_seconds: None,
            peak_gpu_memory_pct: None,
            peak_gpu_load_pct: None,
            backend: None,
            worker_id: worker_id.map(str::to_owned),
        }
    }

    let store = store("terminal-immutable");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    // Age the worker out and sweep its job to interrupted (worker_id cleared).
    let connection = Connection::open(store.db_path()).expect("db opens");
    connection
        .execute(
            "update workers set last_seen_at = '2000-01-01T00:00:00Z' where id = ?1",
            params!["worker-1"],
        )
        .expect("worker timestamp updates");
    store
        .mark_stale_workers_interrupted(1)
        .expect("sweep succeeds");

    // The zombie's "running" report must be rejected, not resurrect the job.
    let error = store
        .update_job_progress(
            &created.id,
            report(JobStatus::Running, ProgressStage::Running, Some("worker-1")),
        )
        .expect_err("terminal job rejects an active-status report");
    assert!(matches!(
        error,
        JobsStoreError::TerminalJobImmutable { ref status, .. } if status == "interrupted"
    ));

    // Its late "completed" report must not flip the terminal status either.
    let error = store
        .update_job_progress(
            &created.id,
            report(
                JobStatus::Completed,
                ProgressStage::Completed,
                Some("worker-1"),
            ),
        )
        .expect_err("terminal job rejects a different terminal status");
    assert!(matches!(error, JobsStoreError::TerminalJobImmutable { .. }));

    // The sweep deliberately cleared ownership, so even an idempotent
    // same-terminal retry from the zombie is unauthorized.
    let error = store
        .update_job_progress(
            &created.id,
            report(
                JobStatus::Interrupted,
                ProgressStage::Interrupted,
                Some("worker-1"),
            ),
        )
        .expect_err("ownerless terminal row rejects same-status retry");
    assert!(matches!(error, JobsStoreError::NotJobOwner { .. }));

    let job = store.get_job(&created.id).expect("job loads");
    assert_eq!(job.status, JobStatus::Interrupted);
    assert_eq!(job.worker_id, None);
    assert_eq!(job.message, "Lost contact with the worker.");
}

/// sc-4172 / sc-5751 — progress reports must name the claimed job's owner.
#[test]
fn progress_from_non_owner_worker_is_rejected() {
    fn running(worker_id: Option<&str>) -> ProgressUpdate {
        ProgressUpdate {
            status: JobStatus::Running,
            stage: ProgressStage::Running,
            progress: 0.5,
            message: "running".to_owned(),
            error: None,
            result: None,
            eta_seconds: None,
            peak_gpu_memory_pct: None,
            peak_gpu_load_pct: None,
            backend: None,
            worker_id: worker_id.map(str::to_owned),
        }
    }

    let store = store("non-owner-progress");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");

    let error = store
        .update_job_progress(&created.id, running(Some("worker-2")))
        .expect_err("non-owner report is rejected");
    assert!(matches!(error, JobsStoreError::NotJobOwner { .. }));
    let job = store.get_job(&created.id).expect("job loads");
    assert_eq!(
        job.status,
        JobStatus::Preparing,
        "rejected write must not land"
    );

    let job = store
        .update_job_progress(&created.id, running(Some("worker-1")))
        .expect("owner report lands");
    assert_eq!(job.status, JobStatus::Running);

    let error = store
        .update_job_progress(&created.id, running(None))
        .expect_err("ownerless report on an owned job is rejected");
    assert!(matches!(error, JobsStoreError::NotJobOwner { .. }));
}

#[test]
fn ownerless_progress_is_rejected_for_an_unclaimed_job_without_mutation() {
    let store = store("ownerless-unclaimed-progress");
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");

    let error = store
        .update_job_progress(
            &created.id,
            ProgressUpdate {
                status: JobStatus::Completed,
                stage: ProgressStage::Completed,
                progress: 1.0,
                message: "completed without a claim".to_owned(),
                error: None,
                result: Some(object(json!({ "assetId": "must-not-land" }))),
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id: None,
            },
        )
        .expect_err("an ownerless report cannot mutate an unclaimed job");
    assert!(matches!(error, JobsStoreError::NotJobOwner { .. }));

    let unchanged = store.get_job(&created.id).expect("job reloads");
    assert_eq!(unchanged.status, JobStatus::Queued);
    assert_eq!(unchanged.stage, ProgressStage::Queued);
    assert!(unchanged.result.is_empty());
}

#[test]
fn terminal_side_effect_handoff_is_resumable_only_by_the_original_owner() {
    let store = store("terminal-side-effect-owner");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    let completion = |worker_id: &str| ProgressUpdate {
        status: JobStatus::Completed,
        stage: ProgressStage::Completed,
        progress: 1.0,
        message: "done".to_owned(),
        error: None,
        result: Some(object(json!({ "assetWrites": [] }))),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: None,
        worker_id: Some(worker_id.to_owned()),
    };

    let accepted = store
        .update_job_progress_with_outcome(&created.id, completion("worker-1"))
        .expect("terminal progress is accepted");
    assert!(accepted.applied);
    assert!(accepted.side_effects_pending);
    assert_eq!(
        store
            .pending_terminal_progress_side_effect_job_ids(128)
            .expect("recovery queue scans"),
        vec![created.id.clone()],
        "the production recovery drain must discover the accepted handoff"
    );

    let error = store
        .update_job_progress_with_outcome(&created.id, completion("worker-2"))
        .expect_err("a stale reporter cannot resume pending side effects");
    assert!(matches!(error, JobsStoreError::NotJobOwner { .. }));
    assert!(
        store
            .pending_terminal_progress_side_effects(
                &created.id,
                Some("worker-1"),
                JobStatus::Completed,
            )
            .expect("pending state reads")
            .is_some()
    );

    let retry = store
        .update_job_progress_with_outcome(&created.id, completion("worker-1"))
        .expect("the owner may retry the same terminal state");
    assert!(!retry.applied);
    assert!(retry.side_effects_pending);
}

/// Pin the durable retry schedule that keeps a poison side-effect handoff from
/// monopolizing the recovery batch: a fresh handoff is due immediately, each
/// failure defers it by an exponentially growing delay, and the count backing
/// that growth survives a process restart.
///
/// The rust-api fairness test
/// (`terminal_side_effect_recovery_backoff_prevents_poison_batch_starvation`)
/// covers the batch-rotation behavior, but is deliberately written to hold for
/// *any* positive delay so it cannot race the wall clock. The delays themselves
/// are therefore pinned here, next to the code that computes them (sc-17640).
#[test]
fn terminal_side_effect_retry_backoff_doubles_and_survives_restart() {
    // Keep the GUARD alive, not just the path: `store()` wipes the file, and this test reopens the
    // same database below. `temp_db` hands back a `TempDb` whose `Drop` removes the directory, so
    // holding only `db.path()` would delete the database out from under the reopen.
    let db = temp_db("terminal-side-effect-backoff");
    let store = JobsStore::new(db.path());
    store.initialize().expect("store initializes");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    store
        .update_job_progress_with_outcome(
            &created.id,
            ProgressUpdate {
                status: JobStatus::Completed,
                stage: ProgressStage::Completed,
                progress: 1.0,
                message: "done".to_owned(),
                error: None,
                result: Some(object(json!({ "assetWrites": [] }))),
                eta_seconds: None,
                peak_gpu_memory_pct: None,
                peak_gpu_load_pct: None,
                backend: None,
                worker_id: Some("worker-1".to_owned()),
            },
        )
        .expect("terminal progress is accepted");

    // An accepted handoff carries no backoff at all: its deadline is 0. That
    // exactly-known deadline is what lets the scan's boundary be pinned to the
    // second — a row is due once its deadline has ARRIVED (`<=`), not only
    // strictly after it (`<`), so a one-second-late retry cannot creep in.
    let due_as_of = |store: &JobsStore, as_of: i64| {
        store
            .pending_terminal_progress_side_effect_job_ids_as_of(as_of, 128)
            .expect("recovery queue scans")
    };
    assert_eq!(
        due_as_of(&store, 0),
        vec![created.id.clone()],
        "a row is due AT its deadline, not one second later"
    );
    assert!(
        due_as_of(&store, -1).is_empty(),
        "and is not due before its deadline"
    );

    // Each failed attempt brackets the row's new deadline. `defer` stamps
    // `now + delay` at some instant in `before..=after`, so the deadline lands
    // in `before + delay ..= after + delay`: it is never due at
    // `before + delay - 1`, and always due at `after + delay`. Both bounds hold
    // for any machine speed, so this cannot flake; together they pin `delay`
    // whenever the two reads fall in the same second, which is the norm for a
    // single sub-millisecond write.
    let defer_and_bracket = |store: &JobsStore, delay: i64, what: &str| {
        let before = now_unix_seconds();
        assert!(
            store
                .defer_pending_terminal_progress_side_effects(&created.id)
                .expect("a pending row defers"),
            "{what}: the row is still pending, so it defers"
        );
        let after = now_unix_seconds();
        assert!(
            due_as_of(store, before + delay - 1).is_empty(),
            "{what}: must not be due before {delay}s have passed"
        );
        assert_eq!(
            due_as_of(store, after + delay),
            vec![created.id.clone()],
            "{what}: must be due once {delay}s have passed"
        );
    };

    defer_and_bracket(&store, 5, "first failure");
    defer_and_bracket(&store, 10, "second failure doubles the delay");

    // Reopen the same database: the retry COUNT is durable, not process state,
    // so the third failure continues the progression at 20s rather than
    // restarting it at the 5s base. A worker that crash-loops the API cannot
    // reset its own backoff.
    drop(store);
    let restarted = JobsStore::new(db.path());
    restarted.initialize().expect("restarted store initializes");
    defer_and_bracket(&restarted, 20, "third failure after restart");
}

#[test]
fn cleared_terminal_same_status_retry_still_requires_the_stored_owner() {
    let store = store("cleared-terminal-owner");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    let completion = |worker_id: Option<&str>| ProgressUpdate {
        status: JobStatus::Completed,
        stage: ProgressStage::Completed,
        progress: 1.0,
        message: "done".to_owned(),
        error: None,
        result: Some(object(json!({ "assetWrites": [] }))),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: None,
        worker_id: worker_id.map(str::to_owned),
    };

    store
        .update_job_progress(&created.id, completion(Some("worker-1")))
        .expect("terminal progress lands");
    store.clear_job(&created.id).expect("terminal job clears");

    for reporter in [Some("worker-2"), None] {
        let error = store
            .update_job_progress(&created.id, completion(reporter))
            .expect_err("a non-owner cannot retry a cleared terminal row");
        assert!(matches!(error, JobsStoreError::NotJobOwner { .. }));
    }
    let retry = store
        .update_job_progress(&created.id, completion(Some("worker-1")))
        .expect("the stored owner retains idempotent retry semantics");
    assert_eq!(retry.status, JobStatus::Completed);
    assert!(
        store
            .list_jobs(None, None, 100)
            .expect("queue list reads")
            .is_empty(),
        "the accepted no-op must not un-clear the row"
    );
}

#[test]
fn post_progress_result_cas_never_overwrites_a_competing_update() {
    let store = store("progress-result-cas");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");
    store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("job claimed");
    let progress = |result: Value| ProgressUpdate {
        status: JobStatus::Running,
        stage: ProgressStage::Running,
        progress: 0.5,
        message: "running".to_owned(),
        error: None,
        result: Some(object(result)),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: None,
        worker_id: Some("worker-1".to_owned()),
    };

    let accepted = store
        .update_job_progress_with_outcome(&created.id, progress(json!({ "version": "first" })))
        .expect("first progress lands");
    let first_result = accepted.job.result.clone();
    store
        .update_job_progress(&created.id, progress(json!({ "version": "competing" })))
        .expect("competing progress lands");

    let mut augmented = first_result.clone();
    augmented.insert("sidecar".to_owned(), json!(true));
    let current = store
        .replace_job_result_after_progress(
            &created.id,
            Some("worker-1"),
            JobStatus::Running,
            &first_result,
            &augmented,
            false,
        )
        .expect("CAS returns the current row");
    assert_eq!(current.result["version"], "competing");
    assert_eq!(current.result.get("sidecar"), None);
    assert_eq!(
        store.get_job(&created.id).expect("job reloads").result,
        current.result,
        "a stale augmentation must not overwrite the competing result"
    );
}

/// Regression for the Anima routing gap (epic 10512 / sc-10523): `anima_base`/`anima_aesthetic`/
/// `anima_turbo` shipped as `mlx_routed = true` rows in `IMAGE_MODEL_CAPS`, but
/// `image_request_mlx_eligible` had no dispatch arm for them, so they fell through to `_ => false`.
/// The mlx worker then refused to claim them (`worker_supports_job`), and because Anima advertises
/// no candle lane (`candle_routed = false`, macOnly) NOTHING could claim the job — every
/// Anima generation sat on "Waiting for an available worker." forever.
#[test]
fn mlx_worker_claims_anima_text_to_image_jobs() {
    for model in ["anima_base", "anima_aesthetic", "anima_turbo"] {
        // A fresh store + worker per model: a worker that claims a job goes `busy` and holds a
        // `current_job_id`, so it cannot claim a second job in the same store.
        let store = store(&format!("anima-claim-{model}"));
        store
            .register_portable_worker(RegisterWorker {
                worker_id: "mlx-worker".to_owned(),
                gpu_id: "mlx".to_owned(),
                gpu_name: Some("Apple Silicon (MLX)".to_owned()),
                capabilities: vec![
                    WorkerCapability::Gpu,
                    WorkerCapability::ImageGenerate,
                    WorkerCapability::ImageDetail,
                ],
                loaded_models: Vec::new(),
                utilization: None,
            })
            .expect("mlx worker registers");

        let mut payload = Map::new();
        payload.insert("model".to_owned(), Value::String(model.to_owned()));
        payload.insert("mode".to_owned(), Value::String("text_to_image".to_owned()));
        let job = store.create_job(image_job(payload)).expect("job created");

        let claimed = store
            .claim_portable("mlx-worker")
            .expect("claim ok")
            .unwrap_or_else(|| {
                panic!(
                    "{model}: mlx worker must claim the Anima job, but nothing claimed it \
                     (job {} sits on 'Waiting for an available worker.')",
                    job.id
                )
            });
        assert_eq!(claimed.id, job.id, "{model}: claimed the wrong job");
        assert_eq!(
            claimed.assigned_gpu.as_deref(),
            Some("mlx"),
            "{model}: Anima must land on the mlx worker"
        );
    }
}

/// Anima has no edit path (`capabilities: ["text_to_image"]`), so an `edit_image` request must NOT
/// be MLX-eligible — the defensive shape SANA / SD3.5 / Krea / Lens use.
#[test]
fn mlx_worker_refuses_anima_edit_image_jobs() {
    let store = store("anima-refuses-edit");
    store
        .register_portable_worker(RegisterWorker {
            worker_id: "mlx-worker".to_owned(),
            gpu_id: "mlx".to_owned(),
            gpu_name: Some("Apple Silicon (MLX)".to_owned()),
            capabilities: vec![WorkerCapability::Gpu, WorkerCapability::ImageGenerate],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("mlx worker registers");

    let mut payload = Map::new();
    payload.insert("model".to_owned(), Value::String("anima_base".to_owned()));
    payload.insert("mode".to_owned(), Value::String("edit_image".to_owned()));
    payload.insert(
        "sourceAssetId".to_owned(),
        Value::String("asset-1".to_owned()),
    );
    store.create_job(image_job(payload)).expect("job created");

    assert!(
        store
            .claim_portable("mlx-worker")
            .expect("claim ok")
            .is_none(),
        "an Anima edit_image job must not be claimed by the mlx worker"
    );
}

/// sc-11202 / F-025 — the store now keeps ONE long-lived write connection behind
/// its mutex instead of opening a fresh one per op. This drives many sequential
/// claim → heartbeat → progress round-trips through that single connection and
/// asserts every op stays correct (jobs claimed once, progressed, and completed;
/// the worker returns to idle). It also confirms WAL is established on the shared
/// db file (a fresh reader sees `journal_mode = wal`), proving the long-lived
/// connection preserves the concurrency contract the per-op opener guaranteed.
#[test]
fn long_lived_connection_survives_many_sequential_ops() {
    let db = temp_db("long-lived-sequential");
    let path = db.path();
    let store = JobsStore::new(path.clone());
    store.initialize().expect("store initializes");
    register_image_worker(&store);

    const OPS: usize = 40;
    for i in 0..OPS {
        let job = store
            .create_job(image_job(object(json!({ "prompt": format!("seq-{i}") }))))
            .expect("job creates");

        let claimed = store
            .claim_portable("worker-1")
            .expect("claim ok")
            .expect("worker claims the queued job");
        assert_eq!(
            claimed.id, job.id,
            "op {i}: the just-created job is claimed"
        );

        // Heartbeat mid-run (a hot-path write on the long-lived connection).
        store
            .heartbeat_worker(WorkerHeartbeat {
                worker_id: "worker-1".to_owned(),
                status: WorkerStatus::Busy,
                current_job_id: Some(job.id.clone()),
                loaded_models: Vec::new(),
                utilization: None,
                status_reason: None,
            })
            .expect("heartbeat ok");

        // A running progress update, then terminal completion.
        let running = store
            .update_job_progress(
                &job.id,
                ProgressUpdate {
                    status: JobStatus::Running,
                    stage: ProgressStage::Running,
                    progress: 0.5,
                    message: "halfway".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("worker-1".to_owned()),
                },
            )
            .expect("running progress ok");
        assert_eq!(running.status, JobStatus::Running, "op {i}: job is running");

        let done = store
            .update_job_progress(
                &job.id,
                ProgressUpdate {
                    status: JobStatus::Completed,
                    stage: ProgressStage::Completed,
                    progress: 1.0,
                    message: "done".to_owned(),
                    error: None,
                    result: None,
                    eta_seconds: None,
                    peak_gpu_memory_pct: None,
                    peak_gpu_load_pct: None,
                    backend: None,
                    worker_id: Some("worker-1".to_owned()),
                },
            )
            .expect("completion ok");
        assert_eq!(done.status, JobStatus::Completed, "op {i}: job completed");
    }

    // Every job ran exactly once and finished: no queued/running leftovers, and
    // the worker is idle again.
    let summary = store.queue_summary().expect("queue summary");
    assert!(
        summary.active_jobs.is_empty(),
        "no active jobs remain after {OPS} sequential round-trips: {:?}",
        summary.active_jobs
    );
    let worker = store.get_worker("worker-1").expect("worker read");
    assert_eq!(worker.status, WorkerStatus::Idle, "worker idle at the end");
    assert!(
        worker.current_job_id.is_none(),
        "worker holds no job at the end"
    );

    // WAL is established on the shared db file — a fresh independent reader sees it.
    let reader = Connection::open(&path).expect("reader opens");
    let journal_mode: String = reader
        .pragma_query_value(None, "journal_mode", |row| row.get(0))
        .expect("journal_mode reads");
    assert_eq!(
        journal_mode, "wal",
        "WAL journal mode persisted on the db file"
    );
}

// ---------------------------------------------------------------------------
// sc-16260: `unhealthy` is a first-class worker state, persisted with its remedy.
// ---------------------------------------------------------------------------

/// The status half end-to-end through the store: an `unhealthy` heartbeat persists BOTH the status
/// and the host-side reason, that worker is then routed nothing, and a later healthy heartbeat
/// clears the reason so a repaired host stops advertising a fix it no longer needs (AC 4).
///
/// `register_image_worker` advertises `image_generate`, so the claim below is genuinely eligible on
/// capability alone — which is what makes the refusal attributable to the status.
#[test]
fn an_unhealthy_heartbeat_persists_its_reason_stops_claims_and_clears_on_recovery() {
    let store = store("unhealthy-worker");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(Map::new()))
        .expect("job creates");

    const REASON: &str =
        "The NVIDIA kernel driver and the CUDA driver library on this machine are \
                          different versions — reboot, then reopen SceneWorks.";
    let worker = store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Unhealthy,
            current_job_id: None,
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: Some(REASON.to_owned()),
        })
        .expect("unhealthy heartbeat succeeds")
        .worker;
    assert_eq!(worker.status, WorkerStatus::Unhealthy);
    assert_eq!(
        worker.status_reason.as_deref(),
        Some(REASON),
        "the remedy must reach the snapshot the Queue screen renders"
    );

    assert!(
        store
            .claim_portable("worker-1")
            .expect("claim query succeeds")
            .is_none(),
        "an unhealthy worker must not be handed a job it is certain to fail"
    );
    assert_eq!(
        store.get_job(&created.id).expect("job loads").status,
        JobStatus::Queued,
        "the job must remain QUEUED for a host that gets fixed, not be claimed and failed"
    );

    // Recovery: a plain idle heartbeat retires the reason, and the same job becomes claimable.
    let worker = store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Idle,
            current_job_id: None,
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: None,
        })
        .expect("idle heartbeat succeeds")
        .worker;
    assert_eq!(worker.status, WorkerStatus::Idle);
    assert_eq!(
        worker.status_reason, None,
        "a recovered worker must not keep telling operators to fix an already-fixed host"
    );
    let claimed = store
        .claim_portable("worker-1")
        .expect("claim succeeds")
        .expect("the recovered worker claims the still-queued job");
    assert_eq!(claimed.id, created.id);
}

/// Re-registration is the recovery path the worker actually takes (`recheck_gpu_health` re-runs
/// `discover_gpu` and re-registers with the full capability set), so it must retire the stored
/// reason too — otherwise a worker that recovered across a restart would advertise everything while
/// still displaying the old remedy.
#[test]
fn registering_retires_a_previous_unhealthy_reason() {
    let store = store("unhealthy-reregister");
    register_image_worker(&store);
    store
        .heartbeat_worker(WorkerHeartbeat {
            worker_id: "worker-1".to_owned(),
            status: WorkerStatus::Unhealthy,
            current_job_id: None,
            loaded_models: Vec::new(),
            utilization: None,
            status_reason: Some("reboot onto the staged driver".to_owned()),
        })
        .expect("unhealthy heartbeat succeeds");

    register_image_worker(&store);
    let worker = store.get_worker("worker-1").expect("worker loads");
    assert_eq!(worker.status, WorkerStatus::Idle);
    assert_eq!(
        worker.status_reason, None,
        "re-registering re-advertises what the worker can serve, so the old remedy must be retired"
    );
}

/// sc-25785: a worker reports `resumeCheckpointStep` only when it changes, so the latest value
/// must survive later results that omit it and a store-side interrupt (backend restart) that never
/// goes through a progress report — the Queue's Resume offer reads it from the interrupted row.
#[test]
fn resume_checkpoint_step_survives_later_results_and_an_interrupt() {
    let store = store("resume-checkpoint-carry-forward");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(object(json!({ "prompt": "p" }))))
        .expect("job creates");
    store.claim_portable("worker-1").expect("claim ok");
    let report = |result: serde_json::Value| ProgressUpdate {
        status: JobStatus::Running,
        stage: ProgressStage::Running,
        progress: 0.5,
        message: "running".to_owned(),
        error: None,
        result: Some(object(result)),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: None,
        worker_id: Some("worker-1".to_owned()),
    };
    store
        .update_job_progress(&created.id, report(json!({ "resumeCheckpointStep": 50 })))
        .expect("progress");
    store
        .update_job_progress(&created.id, report(json!({ "resumeCheckpointStep": 100 })))
        .expect("progress");
    store
        .update_job_progress(&created.id, report(json!({ "other": true })))
        .expect("progress");
    // The worker died with the job: its row no longer names the job, so startup recovery
    // interrupts it (an exactly-owned job would be preserved for the live worker instead).
    Connection::open(store.db_path())
        .expect("db opens")
        .execute(
            "update workers set status = 'offline', current_job_id = null",
            [],
        )
        .expect("worker fixture updates");
    store
        .mark_interrupted_on_startup()
        .expect("startup interrupt succeeds");

    let job = store.get_job(&created.id).expect("job loads");
    assert_eq!(job.status, JobStatus::Interrupted);
    assert_eq!(job.result.get("resumeCheckpointStep"), Some(&json!(100)));
    assert_eq!(job.result.get("other"), Some(&json!(true)));
}

/// sc-8953 follow-through (2026-10-27): the image worker posts a SLIM result on every denoise
/// step (`image_jobs::slim_step_result`) — the accumulated `assetWrites`/`generationSet`/
/// `prefixKvCache` fact sets ride only the per-image and terminal posts, or the per-step SSE
/// fan-out OOM-kills the WebView2 renderer mid-batch. The result column is replaced wholesale,
/// so a slim tick omitting them must not blank them off the durable row:
/// `merge_progress_result_accumulations` restores each from the stored value.
///
/// *Mutation that reds this:* posting `Some(object(json!({})))` (an empty result) instead of the
/// slim shape, or dropping the merge from `update_job_progress_internal`.
#[test]
fn slim_step_progress_results_keep_the_accumulated_fact_sets() {
    let store = store("slim-step-keeps-accumulations");
    register_image_worker(&store);
    let created = store
        .create_job(image_job(object(json!({ "prompt": "p" }))))
        .expect("job creates");
    store.claim_portable("worker-1").expect("claim ok");
    let report = |result: serde_json::Value| ProgressUpdate {
        status: JobStatus::Running,
        stage: ProgressStage::Running,
        progress: 0.5,
        message: "running".to_owned(),
        error: None,
        result: Some(object(result)),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: None,
        worker_id: Some("worker-1".to_owned()),
    };
    // A full post first (the first finished image): the fact set lands on the row.
    store
        .update_job_progress(
            &created.id,
            report(json!({
                "generationSetId": "genset-1",
                "generationSet": { "id": "genset-1", "count": 260 },
                "assetWrites": [{ "id": "asset-1" }],
                "prefixKvCache": [{ "cache": "hit" }],
            })),
        )
        .expect("full progress");
    // API-owned augmentation replaces raw writes with published assets.
    let current = store.get_job(&created.id).unwrap();
    let published = object(json!({"generationSetId":"genset-1",
        "assets":[{"id":"asset-1","mediaPath":"assets/images/one.png"}],
        "assetIds":["asset-1"],"prefixKvCache":[{"cache":"hit"}],
        "generationSet":{"id":"genset-1","count":260},"assetWrites":[{"id":"asset-1"}]}));
    store
        .replace_job_result_after_progress(
            &created.id,
            Some("worker-1"),
            JobStatus::Running,
            &current.result,
            &published,
            false,
        )
        .unwrap();
    // Then a slim STEP tick: the accumulations are absent ON PURPOSE.
    store
        .update_job_progress(
            &created.id,
            report(json!({ "generationSetId": "genset-1", "expectedCount": 260 })),
        )
        .expect("slim progress");
    let job = store.get_job(&created.id).expect("job loads");
    // The durable row keeps every accumulation the slim tick omitted...
    assert_eq!(
        job.result.get("generationSet"),
        Some(&json!({ "id": "genset-1", "count": 260 }))
    );
    assert_eq!(
        job.result.get("assetWrites"),
        Some(&json!([{ "id": "asset-1" }]))
    );
    assert_eq!(
        job.result.get("prefixKvCache"),
        Some(&json!([{ "cache": "hit" }]))
    );
    assert_eq!(job.result.get("assets"), published.get("assets"));
    assert_eq!(job.result.get("assetIds"), published.get("assetIds"));
    // ...and carries the slim tick's own keys verbatim.
    assert_eq!(job.result.get("expectedCount"), Some(&json!(260)));

    // A full post that DOES carry an accumulation REPLACES the stored one (the
    // worker is the authority; the merge is absence-only, never sticky).
    store
        .update_job_progress(
            &created.id,
            report(json!({
                "generationSetId": "genset-1",
                "assetWrites": [{ "id": "asset-1" }, { "id": "asset-2" }],
            })),
        )
        .expect("second full progress");
    let job = store.get_job(&created.id).expect("job loads");
    assert_eq!(
        job.result.get("assetWrites"),
        Some(&json!([{ "id": "asset-1" }, { "id": "asset-2" }]))
    );
    // `generationSet`/`prefixKvCache` absent from that post: still restored.
    assert_eq!(
        job.result.get("generationSet"),
        Some(&json!({ "id": "genset-1", "count": 260 }))
    );
    assert_eq!(
        job.result.get("prefixKvCache"),
        Some(&json!([{ "cache": "hit" }]))
    );
    let mut terminal = report(
        json!({"generationSetId":"genset-1", "assetWrites":[{"id":"asset-1"},{"id":"asset-2"}]}),
    );
    terminal.status = JobStatus::Completed;
    terminal.stage = ProgressStage::Completed;
    let accepted = store
        .update_job_progress_with_outcome(&created.id, terminal)
        .unwrap();
    assert!(accepted.side_effects_pending);
    assert_eq!(accepted.job.result.get("assets"), published.get("assets"));
    assert_eq!(
        accepted.job.result.get("assetIds"),
        published.get("assetIds")
    );
}

/// sc-25907 (epic 25899 E3): a Qwen Image 2.1 TURBO image job — plain text-to-image and an ordered
/// reference edit — is claimed by an MLX worker and by a Candle worker, through the store's real
/// claim path, exactly as a base 2.1 job is.
///
/// *Mutation that reds this:* dropping `qwen_image_2_1_turbo` from `IMAGE_MODEL_CAPS` (both lanes
/// stop claiming), from the MLX match arm (the MLX claim fails), or from the Candle
/// `QwenImage21Edit` route (the conditioned Candle claim fails).
#[test]
fn qwen_image_2_1_turbo_image_jobs_are_claimed_by_the_mlx_and_the_candle_worker() {
    let payloads = [
        json!({ "model": "qwen_image_2_1_turbo", "prompt": "a lighthouse at dusk" }),
        json!({
            "model": "qwen_image_2_1_turbo",
            "mode": "edit_image",
            "prompt": "make the sky violet",
            "sourceAssetId": "asset_source",
            "referenceAssetIds": ["asset_source", "asset_style"]
        }),
    ];
    for (index, payload) in payloads.iter().enumerate() {
        for native in ["mlx", "candle"] {
            let store = store(&format!("qwen-2-1-turbo-claim-{native}-{index}"));
            let job = store
                .create_job(image_job_with(payload.clone(), "auto"))
                .expect("job creates");
            let worker = format!("worker-{native}");
            if native == "mlx" {
                register_gpu_worker(&store, &worker, "mlx", image_caps());
            } else {
                register_candle_worker(&store, &worker);
            }
            let claimed = store
                .claim_portable(&worker)
                .unwrap_or_else(|error| panic!("{worker} claim ok: {error:?}"))
                .unwrap_or_else(|| panic!("{worker} must claim Turbo job {index}"));
            assert_eq!(claimed.id, job.id, "{worker}/{index}");
        }
    }
}

/// SW-7426 (AC3 / D13): when the desktop app terminates ONLY the MLX worker process after
/// critical memory pressure persists past the grace period, `fail_worker_jobs_terminated_with_oom`
/// fails the active job with the exact same typed `OutOfMemoryFailure` error text and structured
/// `result.outOfMemory` payload as an in-process cooperative stop, and releases the worker slot so
/// the restarted worker can claim the next job.
#[test]
fn sw7426_fail_worker_jobs_terminated_with_oom_persists_same_typed_error_and_releases_worker() {
    use sceneworks_core::memory_guard::{OutOfMemoryFailure, OUT_OF_MEMORY_RESULT_KEY};

    let gib = 1_u64 << 30;
    let store = store("sw7426-oom-terminated");
    register_gpu_worker(&store, "mlx-worker-local", "mlx", image_caps());
    let job1 = store
        .create_job(image_job(object(json!({ "prompt": "oom run" }))))
        .expect("job1 creates");
    let claimed1 = store
        .claim_portable("mlx-worker-local")
        .expect("claim ok")
        .expect("claims job1");
    assert_eq!(claimed1.id, job1.id);

    let oom = OutOfMemoryFailure::new("mlx", 92 * gib, Some(80 * gib), Some(64 * gib))
        .with_worker_restarted(true);
    let failed = store
        .fail_worker_jobs_terminated_with_oom("mlx-worker-local", Some(9), None, None, Some(&oom))
        .expect("termination persists");
    assert_eq!(failed.len(), 1);
    let failed_job = &failed[0];
    assert_eq!(failed_job.id, job1.id);
    assert_eq!(failed_job.status, JobStatus::Failed);
    assert_eq!(failed_job.message, oom.summary_message());
    assert_eq!(failed_job.error.as_deref(), Some(oom.to_string().as_str()));
    let stored_oom: OutOfMemoryFailure = serde_json::from_value(
        failed_job
            .result
            .get(OUT_OF_MEMORY_RESULT_KEY)
            .cloned()
            .expect("result.outOfMemory populated"),
    )
    .expect("valid OutOfMemoryFailure");
    assert_eq!(stored_oom, oom);

    // Restarted worker re-registers and claims the next queued job cleanly.
    register_gpu_worker(&store, "mlx-worker-local", "mlx", image_caps());
    let job2 = store
        .create_job(image_job(object(json!({ "prompt": "after restart" }))))
        .expect("job2 creates");
    let claimed2 = store
        .claim_portable("mlx-worker-local")
        .expect("claim2 ok")
        .expect("restarted worker claims job2");
    assert_eq!(claimed2.id, job2.id);
}

/// SW-7505: a failure that records a typed refusal (`admissionRefusal`, `validationRefusal`) adds
/// it to the stored result; every key the worker reported during the run stays. A failure that
/// posts any other result still replaces it.
#[test]
fn a_refusal_failure_adds_its_refusal_to_the_stored_result() {
    let store = store("refusal-failure-merges-result");
    register_image_worker(&store);
    let update = |failed: bool, result: serde_json::Value| ProgressUpdate {
        status: if failed {
            JobStatus::Failed
        } else {
            JobStatus::Running
        },
        stage: if failed {
            ProgressStage::Failed
        } else {
            ProgressStage::Running
        },
        progress: if failed { 1.0 } else { 0.5 },
        message: "update".to_owned(),
        error: failed.then(|| "refused".to_owned()),
        result: Some(object(result)),
        eta_seconds: None,
        peak_gpu_memory_pct: None,
        peak_gpu_load_pct: None,
        backend: None,
        worker_id: Some("worker-1".to_owned()),
    };
    let refusal = json!({ "reasonCode": "insufficient_memory", "domain": "device_vram",
        "neededBytes": 9, "availableBytes": 4 });
    for key in ["admissionRefusal", "validationRefusal"] {
        let created = store
            .create_job(image_job(object(json!({ "prompt": "p" }))))
            .expect("job creates");
        store.claim_portable("worker-1").expect("claim ok");
        store
            .update_job_progress(
                &created.id,
                update(false, json!({ "seed": 7, "phase": "denoise" })),
            )
            .expect("mid-run progress");
        store
            .update_job_progress(&created.id, update(true, json!({ key: refusal.clone() })))
            .expect("refusal failure");
        let job = store.get_job(&created.id).expect("job loads");
        assert_eq!(job.status, JobStatus::Failed, "{key}");
        assert_eq!(job.result.get(key), Some(&refusal), "{key}");
        assert_eq!(job.result.get("seed"), Some(&json!(7)), "{key}");
        assert_eq!(job.result.get("phase"), Some(&json!("denoise")), "{key}");
    }

    // Any other failure result keeps replacing the stored one.
    let created = store
        .create_job(image_job(object(json!({ "prompt": "p" }))))
        .expect("job creates");
    store.claim_portable("worker-1").expect("claim ok");
    store
        .update_job_progress(&created.id, update(false, json!({ "seed": 7 })))
        .expect("mid-run progress");
    store
        .update_job_progress(&created.id, update(true, json!({ "partial": true })))
        .expect("plain failure");
    let job = store.get_job(&created.id).expect("job loads");
    assert_eq!(job.result.get("seed"), None);
    assert_eq!(job.result.get("partial"), Some(&json!(true)));
}
