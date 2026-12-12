//! Every idle worker polls the claim transaction continuously, under the jobs-store write lock.
//! Its candidate scan must cost the queued rows' compact routing headers only: the routing
//! columns sit after `payload_json` / `result_json` in `jobs`, so a scan of the table itself
//! walks each queued record's overflow chain (MBs for a batch of queued image edits). These
//! tests pin that the scan and its stale-facts probe never open the `jobs` b-tree, and that the
//! trigger-maintained `job_claim_routes` side table they read stays in step with every write.
use super::portable_binding_tests::binding;
use super::*;
use serde_json::json;

/// The plans do not depend on the bound values; bind NULL for every claim parameter.
fn null_params(
    statement: &rusqlite::Statement<'_>,
) -> rusqlite::ParamsFromIter<std::iter::RepeatN<rusqlite::types::Null>> {
    rusqlite::params_from_iter(std::iter::repeat_n(
        rusqlite::types::Null,
        statement.parameter_count(),
    ))
}

fn plan(connection: &Connection, sql: &str) -> String {
    let mut statement = connection
        .prepare(&format!("explain query plan {sql}"))
        .expect("plan prepares");
    statement
        .query_map(null_params(&statement), |row| row.get::<_, String>(3))
        .expect("plan runs")
        .collect::<Result<Vec<_>, _>>()
        .expect("plan rows decode")
        .join(" | ")
}

/// Root pages the statement's bytecode opens a read or write cursor on.
fn opened_root_pages(connection: &Connection, sql: &str) -> Vec<i64> {
    let mut statement = connection
        .prepare(&format!("explain {sql}"))
        .expect("bytecode prepares");
    statement
        .query_map(null_params(&statement), |row| {
            Ok((row.get::<_, String>(1)?, row.get::<_, i64>(3)?))
        })
        .expect("bytecode runs")
        .collect::<Result<Vec<_>, _>>()
        .expect("bytecode rows decode")
        .into_iter()
        .filter(|(opcode, _)| matches!(opcode.as_str(), "OpenRead" | "OpenWrite"))
        .map(|(_, root)| root)
        .collect()
}

fn root_page(connection: &Connection, name: &str) -> i64 {
    connection
        .query_row(
            "select rootpage from sqlite_schema where name = ?1",
            params![name],
            |row| row.get(0),
        )
        .expect("schema object exists")
}

fn download_request(padding: usize) -> CreateJob {
    let mut payload = json!({"model":"example", "repo":"fixture/model", "files":["weights"]});
    if padding > 0 {
        payload["padding"] = json!("x".repeat(padding));
    }
    CreateJob {
        job_type: JobType::ModelDownload,
        project_id: None,
        project_name: None,
        payload: payload.as_object().unwrap().clone(),
        requested_gpu: "auto".into(),
        source_job_id: None,
        duplicate_of_job_id: None,
        attempts: 1,
        initial_status: None,
        memory_warning: None,
    }
}

type RouteRow = (Option<String>, i64, Option<String>);

fn route_row(store: &JobsStore, job_id: &str) -> Option<RouteRow> {
    let connection = store.open_connection().expect("read connection");
    connection
        .query_row(
            "select route_keys_json, exact_replay, replay_worker_id
               from job_claim_routes where job_id = ?1",
            params![job_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .expect("route row reads")
}

fn execute(store: &JobsStore, sql: &str, job_id: &str) {
    let mut guard = store.lock.lock();
    store
        .write_connection(&mut guard)
        .expect("write connection")
        .execute(sql, params![job_id])
        .expect("statement runs");
}

#[test]
fn claim_scan_and_stale_probe_never_open_the_jobs_table() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = JobsStore::new(dir.path().join("jobs.db"));
    store.initialize().expect("store initializes");
    let connection = store.open_connection().expect("read connection");
    let jobs_root = root_page(&connection, "jobs");

    for sql in [claim_candidates_sql(), stale_claim_facts_probe_sql()] {
        let query_plan = plan(&connection, sql);
        assert!(
            query_plan.contains(&format!("USING COVERING INDEX {CLAIM_HEADER_INDEX}")),
            "the queued scan must be served by the covering header index: {query_plan}"
        );
        // The bytecode is the hard guarantee: no cursor on the `jobs` b-tree means no queued
        // record, and so no payload/result overflow page, can be read however deep the queue.
        let roots = opened_root_pages(&connection, sql);
        assert!(
            !roots.contains(&jobs_root),
            "the statement opens the jobs table (root {jobs_root}); roots {roots:?}, plan {query_plan}"
        );
    }
    let claim_plan = plan(&connection, claim_candidates_sql());
    assert!(
        claim_plan.contains("SEARCH routes USING PRIMARY KEY"),
        "route facts are a keyed lookup, not a scan: {claim_plan}"
    );
}

#[test]
fn claim_skips_any_number_of_incompatible_bound_rows_from_their_headers() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = JobsStore::new(dir.path().join("jobs.db"));
    store.initialize().expect("store initializes");
    let frozen = binding();
    // A deep prefix of bound rows with large records. The worker below has no portable route,
    // so none of them is claimable; the route filter must reject each from job_claim_routes.
    for _ in 0..64 {
        store
            .create_job_with_portable_binding(
                download_request(64 * 1024),
                None,
                None,
                Some(&frozen),
            )
            .expect("bound job creates");
    }
    // No row cap (sc-1630): the model-free job behind the prefix is still found.
    let reachable = store
        .create_job(download_request(0))
        .expect("unbound job creates");
    store
        .register_worker(RegisterWorker {
            worker_id: "versionless".into(),
            gpu_id: "gpu-0".into(),
            gpu_name: None,
            capabilities: vec![crate::contracts::WorkerCapability::ModelDownload],
            loaded_models: Vec::new(),
            utilization: None,
        })
        .expect("worker registers");

    let claimed = store.claim_next_job("versionless").expect("claim runs");
    assert_eq!(claimed.map(|job| job.id), Some(reachable.id));
    assert_eq!(
        store.last_claim_hydration().candidate_rows_scanned,
        1,
        "the bound prefix is filtered by the indexed route facts, before candidate decoding"
    );
    assert_eq!(
        store.claim_next_job("versionless").expect("claim runs"),
        None
    );
    assert_eq!(store.last_claim_hydration().candidate_rows_scanned, 0);
}

#[test]
fn claim_route_facts_follow_every_write_path() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = JobsStore::new(dir.path().join("jobs.db"));
    store.initialize().expect("store initializes");
    let frozen = binding();
    let route_key = frozen["routes"]
        .as_object()
        .and_then(|routes| routes.keys().next().cloned())
        .expect("fixture binding has a route");

    // Enqueue: a bound job carries its route keys; an unbound replay-free job needs no row.
    let bound = store
        .create_job_with_portable_binding(download_request(0), None, None, Some(&frozen))
        .expect("bound job creates");
    let expected_keys = Some(serde_json::to_string(&[&route_key]).unwrap());
    assert_eq!(
        route_row(&store, &bound.id),
        Some((expected_keys.clone(), 0, None))
    );
    let unbound = store
        .create_job(download_request(0))
        .expect("unbound job creates");
    assert_eq!(route_row(&store, &unbound.id), None);

    // Rebind (including out-of-band SQL): clearing and restoring the binding tracks it.
    execute(
        &store,
        "update jobs set portable_model_binding_json = null where id = ?1",
        &bound.id,
    );
    assert_eq!(route_row(&store, &bound.id), None);
    {
        let mut guard = store.lock.lock();
        store
            .write_connection(&mut guard)
            .unwrap()
            .execute(
                "update jobs set portable_model_binding_json = ?1 where id = ?2",
                params![dumps(&frozen).unwrap(), bound.id],
            )
            .unwrap();
    }
    assert_eq!(
        route_row(&store, &bound.id),
        Some((expected_keys.clone(), 0, None))
    );

    // Exact replay pins the job to one worker; a malformed record is unclaimable, not an error.
    execute(
        &store,
        r#"update jobs set exact_replay_expected_json = '{"workerId":"w1"}' where id = ?1"#,
        &unbound.id,
    );
    assert_eq!(
        route_row(&store, &unbound.id),
        Some((None, 1, Some("w1".into())))
    );
    execute(
        &store,
        "update jobs set exact_replay_expected_json = 'not json' where id = ?1",
        &unbound.id,
    );
    assert_eq!(route_row(&store, &unbound.id), Some((None, 1, None)));
    execute(
        &store,
        "update jobs set portable_model_binding_json = 'not json' where id = ?1",
        &unbound.id,
    );
    assert_eq!(
        route_row(&store, &unbound.id),
        Some((Some("[]".into()), 1, None))
    );

    // Leaving the queue (claim, terminal) drops the row; a requeue restores it.
    execute(
        &store,
        "update jobs set status = 'running' where id = ?1",
        &bound.id,
    );
    assert_eq!(route_row(&store, &bound.id), None);
    execute(
        &store,
        "update jobs set status = 'queued' where id = ?1",
        &bound.id,
    );
    assert_eq!(
        route_row(&store, &bound.id),
        Some((expected_keys.clone(), 0, None))
    );
    store.cancel_job(&bound.id).expect("job cancels");
    assert_eq!(route_row(&store, &bound.id), None);

    // Delete drops it, and startup rebuilds a table that drifted out of band.
    execute(&store, "delete from jobs where id = ?1", &unbound.id);
    assert_eq!(route_row(&store, &unbound.id), None);
    let requeued = store
        .create_job_with_portable_binding(download_request(0), None, None, Some(&frozen))
        .expect("bound job creates");
    {
        let mut guard = store.lock.lock();
        store
            .write_connection(&mut guard)
            .unwrap()
            .execute_batch(
                "delete from job_claim_routes;
                 insert into job_claim_routes (job_id, route_keys_json, exact_replay)
                 values ('ghost', '[]', 0);",
            )
            .unwrap();
    }
    store.initialize().expect("store re-initializes");
    assert_eq!(
        route_row(&store, &requeued.id),
        Some((expected_keys, 0, None))
    );
    assert_eq!(route_row(&store, "ghost"), None);
}
