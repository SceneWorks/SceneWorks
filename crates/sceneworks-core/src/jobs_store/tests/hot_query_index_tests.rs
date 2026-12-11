//! Hot `jobs.db` queries must search the index written for them. Columns such as
//! `cleared_at`, `completed_at` and `type` sit after the payload/result JSON, so a query that
//! only orders by an index and tests them row by row walks every row's overflow pages; on a
//! 30k-job queue that made each of these 75-380 ms. SQLite keeps no statistics for this
//! database, so these heuristic plans are the plans production runs.
use super::*;

fn plan(connection: &Connection, sql: &str) -> String {
    let mut statement = connection
        .prepare(&format!("explain query plan {sql}"))
        .expect("plan prepares");
    statement
        // Plans do not depend on the values; rusqlite only insists that each is bound.
        .query_map(
            params_from_iter(vec![rusqlite::types::Null; statement.parameter_count()]),
            |row| row.get::<_, String>(3),
        )
        .expect("plan runs")
        .collect::<Result<Vec<_>, _>>()
        .expect("plan rows decode")
        .join(" | ")
}

fn initialized_store(dir: &tempfile::TempDir) -> JobsStore {
    let store = JobsStore::new(dir.path().join("jobs.db"));
    store.initialize().expect("store initializes");
    store
}

#[test]
fn queue_lists_walk_indexes_of_uncleared_rows_in_order() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = initialized_store(&dir);
    let connection = store.open_connection().expect("read connection");

    let all = plan(&connection, &list_jobs_sql(false, false));
    assert!(all.contains("idx_jobs_uncleared_created"), "{all}");
    for (by_status, label) in [(false, "project"), (true, "project + status")] {
        let project = plan(&connection, &list_jobs_sql(true, by_status));
        assert!(
            project.contains("idx_jobs_uncleared_project_created"),
            "{label}: {project}"
        );
        assert!(!project.contains("TEMP B-TREE"), "{label}: {project}");
    }
    assert!(!all.contains("TEMP B-TREE"), "{all}");
    let status = plan(&connection, &list_jobs_sql(false, true));
    // Status-only callers ask for one active status at a time: a few rows, searched directly.
    assert!(status.contains("(status=?)"), "{status}");
    assert!(!status.contains("TEMP B-TREE"), "{status}");

    let reconnect = plan(&connection, RECENTLY_UPDATED_JOBS_SQL);
    assert!(
        reconnect.contains("idx_jobs_uncleared_updated"),
        "{reconnect}"
    );
    assert!(!reconnect.contains("TEMP B-TREE"), "{reconnect}");
}

#[test]
fn training_and_batch_describe_pages_search_by_project_and_type() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = initialized_store(&dir);
    let connection = store.open_connection().expect("read connection");

    let saved = plan(&connection, &saved_lora_runs_sql());
    assert!(saved.contains("idx_jobs_project_type_created"), "{saved}");
    for unfinished in [false, true] {
        let batch = plan(&connection, &dataset_batch_describe_jobs_sql(unfinished));
        assert!(
            batch.contains("idx_jobs_project_type_created"),
            "unfinished={unfinished}: {batch}"
        );
    }
}

#[test]
fn project_wide_clear_and_cancel_narrow_by_status_not_project() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = initialized_store(&dir);
    let connection = store.open_connection().expect("read connection");

    for filter in [
        uncleared_terminal_jobs_filter_sql(true),
        pending_jobs_filter_sql(true),
    ] {
        for sql in [
            format!("select id from jobs where {filter} order by created_at desc"),
            format!("update jobs set cleared_at = ? where {filter}"),
        ] {
            let plan = plan(&connection, &sql);
            assert!(plan.contains("SEARCH jobs USING"), "{sql}: {plan}");
            assert!(!plan.contains("project"), "{sql}: {plan}");
        }
    }
}

fn completed_job(store: &JobsStore, completed_at: &str) -> String {
    let job = store
        .create_job(CreateJob {
            job_type: JobType::ImageDetail,
            project_id: Some("project-1".into()),
            project_name: Some("Project 1".into()),
            payload: serde_json::json!({ "prompt": completed_at })
                .as_object()
                .unwrap()
                .clone(),
            requested_gpu: "auto".into(),
            source_job_id: None,
            duplicate_of_job_id: None,
            attempts: 1,
            initial_status: None,
            memory_warning: None,
        })
        .expect("job creates");
    let mut guard = store.lock.lock();
    let connection = store
        .write_connection(&mut guard)
        .expect("write connection");
    connection
        .execute(
            "update jobs set status = 'completed', completed_at = ?2 where id = ?1",
            params![job.id, completed_at],
        )
        .unwrap();
    job.id
}

/// The purge compares `completed_at` as text (so the index can serve it). That must keep the
/// chronological cut: older rows go, the row ON the cutoff and newer rows stay.
#[test]
fn retention_purge_keeps_its_cutoff_through_the_completed_at_index() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = initialized_store(&dir);
    let older = completed_job(&store, "2026-03-31T23:59:59Z");
    let on_cutoff = completed_job(&store, "2026-04-01T00:00:00Z");
    let newer = completed_job(&store, "2026-04-01T00:00:01Z");

    assert_eq!(
        store
            .purge_terminal_jobs_completed_before("2026-04-01T00:00:00Z")
            .unwrap(),
        1
    );
    let mut kept = store
        .list_jobs(None, None, 10)
        .unwrap()
        .into_iter()
        .map(|job| job.id)
        .collect::<Vec<_>>();
    kept.sort();
    let mut expected = vec![on_cutoff, newer];
    expected.sort();
    assert_eq!(kept, expected);
    assert!(store.get_job(&older).is_err());
}

/// Nearly every queue, worker and claim request runs the stale-worker sweep. When nothing is
/// stale it must answer without the write lock, so it never queues behind a slow writer.
#[test]
fn stale_worker_sweep_with_nothing_stale_skips_the_write_lock() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = std::sync::Arc::new(initialized_store(&dir));
    let held = store.lock.lock();
    let (sender, receiver) = std::sync::mpsc::channel();
    let sweeping = std::sync::Arc::clone(&store);
    let sweep = std::thread::spawn(move || {
        sender
            .send(
                sweeping
                    .mark_stale_workers_interrupted(30)
                    .map(|sweep| (sweep.workers.len(), sweep.jobs.len())),
            )
            .unwrap();
    });
    let result = receiver
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("the sweep finished while another writer held the lock");
    drop(held);
    sweep.join().unwrap();
    assert_eq!(result.unwrap(), (0, 0));
}

/// Heartbeats republish the same (megabyte-sized) claim set; an unchanged set must not be
/// rewritten.
#[test]
fn unchanged_source_claims_are_not_rewritten() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = initialized_store(&dir);
    let mut guard = store.lock.lock();
    let connection = store
        .write_connection(&mut guard)
        .expect("write connection");
    put_worker_source_claims(connection, "worker-1", "[\"a\"]").unwrap();
    assert_eq!(connection.changes(), 1);
    put_worker_source_claims(connection, "worker-1", "[\"a\"]").unwrap();
    assert_eq!(connection.changes(), 0, "unchanged set left in place");
    put_worker_source_claims(connection, "worker-1", "[\"b\"]").unwrap();
    assert_eq!(connection.changes(), 1);
    let stored: String = connection
        .query_row(
            "select claims_json from worker_source_claims where worker_id = 'worker-1'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(stored, "[\"b\"]");
}
