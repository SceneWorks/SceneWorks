
/// sc-5516 — `begin_video_cancel` trips the engine cancel flag and posts the
/// cancel acknowledgement as a NON-terminal `running` "Cancelling…" update. The
/// terminal `Canceled` (which frees the worker row) is posted by `generate_video`
/// only after the blocking generation actually stops, so the next queued job waits
/// until the GPU is genuinely free.
#[cfg(native_lane)]
#[tokio::test]
async fn begin_video_cancel_trips_flag_and_stays_non_terminal() {
    let (base_url, posts) = spawn_progress_capture_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let cancel = gen_core::CancelFlag::new();
    crate::video_jobs::wan::begin_video_cancel(&api, "job-1", &cancel, "mlx").await;
    assert!(
        cancel.is_cancelled(),
        "begin_video_cancel must trip the engine cancel flag"
    );
    let posts = posts.lock().expect("posts lock");
    assert_eq!(
        posts.len(),
        1,
        "exactly one acknowledgement update is posted"
    );
    assert_eq!(
        posts[0]["status"], "running",
        "the cancel acknowledgement must stay NON-terminal — the terminal Canceled is \
         deferred to actual-stop (sc-5516)"
    );
    assert!(
        posts[0]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("Cancelling"),
        "the acknowledgement message should read as Cancelling…"
    );
}

/// sc-24109 — the IMAGE sibling of the two cancel-acknowledgement tests around it, exercised on
/// the lane Qwen-Image 2.1 renders on off-Mac (`backend = "candle"`).
///
/// `begin_image_cancel` is what `consume_gen_events` calls the moment it observes a user cancel or
/// a shutdown, for every image family on both backends. It must do two things and exactly two: trip
/// the engine flag so the in-flight denoise actually stops, and acknowledge NON-terminally so the
/// worker row is not freed while the GPU is still busy. The terminal `canceled` is posted by
/// `consume_gen_events` after the blocking task joins, which is what makes "Cancelling…" honest.
///
/// The discriminator is `status`: a `canceled` here would free the worker row and let the next
/// queued job claim the GPU underneath a denoise that is still running.
#[cfg(native_lane)]
#[tokio::test]
async fn begin_image_cancel_acknowledges_a_candle_qwen_image_2_1_job_non_terminally() {
    let (base_url, posts) = spawn_progress_capture_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let cancel = gen_core::CancelFlag::new();

    let request = sceneworks_core::image_request::ImageRequest::from_payload(
        serde_json::json!({
            "projectId": "project_1",
            "model": "qwen_image_2_1",
            "prompt": "a lighthouse",
            "count": 2
        })
        .as_object()
        .expect("payload object"),
    );
    let plan = crate::image_jobs::ImagePlan::with_count(&request, 2, None);

    crate::image_jobs::begin_image_cancel(&api, "job-1", &cancel, &plan, &[], "candle").await;

    assert!(
        cancel.is_cancelled(),
        "begin_image_cancel must trip the engine cancel flag so the denoise stops"
    );
    let posts = posts.lock().expect("posts lock");
    assert_eq!(posts.len(), 1, "exactly one acknowledgement update is posted");
    assert_eq!(
        posts[0]["status"], "running",
        "the image cancel acknowledgement must stay NON-terminal — the terminal canceled is \
         deferred until the blocking generation actually stops"
    );
    assert!(
        posts[0]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("Cancelling"),
        "the acknowledgement message should read as Cancelling…"
    );
    assert_eq!(
        posts[0]["result"]["model"], "qwen_image_2_1",
        "the streamed result must keep naming the model being cancelled"
    );
    assert_eq!(
        posts[0]["result"]["expectedCount"], 2,
        "and the batch total, so the gallery does not renumber mid-cancel"
    );
}

/// sc-24110 — the same acknowledgement for an EDIT-shaped request.
///
/// ⚠️ **Lane-agnostic, and named so.** `begin_image_cancel`'s `backend` argument is a LABEL that
/// rides the streamed result; it selects no code path, so running this twice with "mlx" and
/// "candle" would exercise one implementation and claim two. Both values are still passed, because
/// the label is part of the payload a client reads, but the coverage this gives is "the
/// acknowledgement is correct for an edit-shaped request", not "both backends were exercised". The
/// per-lane behaviour that IS distinct — which route claims the job — is pinned by
/// `resolve_candle_image_route_*` and the core lane table.
///
/// Worth stating separately from the text-to-image sibling above rather than trusting the carrier
/// is shape-agnostic: an edit request costs far more per step than a t2i one (ten references are
/// ~41k prefix tokens re-encoded EVERY step, with no KV cache), so it is precisely the shape a user
/// is most likely to cancel and the one where freeing the worker row early would hurt most — the
/// next queued job would claim a GPU still grinding through a 10-reference prefix.
///
/// Both conditioned modes are exercised, because `ImagePlan` and the acknowledgement payload are
/// built from the request and a mode that failed to carry the model or the batch total would
/// renumber the gallery mid-cancel. PROGRESS on the edit route is covered separately, by
/// `image_jobs::tests::qwen_image_2_1_edit_reports_generating_progress_then_acknowledges_a_cancel`.
#[cfg(native_lane)]
#[tokio::test]
async fn begin_image_cancel_acknowledges_a_qwen_image_2_1_edit_non_terminally() {
    for (backend, mode, payload) in [
        (
            "mlx",
            "edit_image",
            serde_json::json!({
                "projectId": "project_1",
                "model": "qwen_image_2_1",
                "mode": "edit_image",
                "prompt": "put the subject on a beach",
                "sourceAssetId": "src_1",
                "referenceAssetIds": ["ref_1", "ref_2"],
                "count": 2
            }),
        ),
        (
            "candle",
            "character_image",
            serde_json::json!({
                "projectId": "project_1",
                "model": "qwen_image_2_1",
                "mode": "character_image",
                "prompt": "the same person, three-quarter view",
                "referenceAssetId": "ref_1",
                "count": 2
            }),
        ),
    ] {
        let (base_url, posts) = spawn_progress_capture_stub().await;
        let mut settings = test_settings(base_url.clone(), None);
        settings.api_url = base_url;
        let api = ApiClient::new(&settings);
        let cancel = gen_core::CancelFlag::new();

        let request = sceneworks_core::image_request::ImageRequest::from_payload(
            payload.as_object().expect("payload object"),
        );
        let plan = crate::image_jobs::ImagePlan::with_count(&request, 2, None);

        crate::image_jobs::begin_image_cancel(&api, "job-1", &cancel, &plan, &[], backend).await;

        assert!(
            cancel.is_cancelled(),
            "{backend}/{mode}: the engine cancel flag must be tripped so the denoise stops"
        );
        let posts = posts.lock().expect("posts lock");
        assert_eq!(posts.len(), 1, "{backend}/{mode}: one acknowledgement");
        assert_eq!(
            posts[0]["status"], "running",
            "{backend}/{mode}: the acknowledgement must stay NON-terminal — freeing the worker row \
             here would hand the GPU to the next job while a 10-reference prefix is still encoding"
        );
        assert!(
            posts[0]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("Cancelling"),
            "{backend}/{mode}: the message should read as Cancelling…"
        );
        assert_eq!(
            posts[0]["result"]["model"], "qwen_image_2_1",
            "{backend}/{mode}: the streamed result keeps naming the model"
        );
        assert_eq!(
            posts[0]["result"]["expectedCount"], 2,
            "{backend}/{mode}: and the batch total"
        );
    }
}

/// sc-5516 — the training sibling of the above: `begin_training_cancel` trips the
/// flag and acknowledges with a NON-terminal `running` update; the terminal
/// `Canceled` is posted by `consume_training_events` after training stops. Compiled on the macOS MLX
/// path AND the off-Mac candle training lane (sc-7817), where `begin_training_cancel` is also linked.
#[cfg(native_lane)]
#[tokio::test]
async fn begin_training_cancel_trips_flag_and_stays_non_terminal() {
    let (base_url, posts) = spawn_progress_capture_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let cancel = gen_core::CancelFlag::new();
    crate::training_jobs::begin_training_cancel(&api, "job-1", &cancel, "mlx").await;
    assert!(
        cancel.is_cancelled(),
        "begin_training_cancel must trip the engine cancel flag"
    );
    let posts = posts.lock().expect("posts lock");
    assert_eq!(
        posts.len(),
        1,
        "exactly one acknowledgement update is posted"
    );
    assert_eq!(
        posts[0]["status"], "running",
        "the cancel acknowledgement must stay NON-terminal (sc-5516)"
    );
    assert!(
        posts[0]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("Cancelling"),
        "the acknowledgement message should read as Cancelling…"
    );
}

// sc-9646 (sc-9595 follow-up) — the streaming SeedVR2 upscale writes the whole upscaled PNG sequence
// to a scratch dir before the final encode, so its disk footprint is unbounded after the sc-8829
// host-RAM cap was removed. `check_seedvr2_scratch_disk` is a fail-loud-before-decode preflight that
// mirrors the removed RAM guard: estimate the output footprint, compare against a generous fraction
// of the scratch volume's free space, and reject a clip that would fill the disk.

#[test]
fn seedvr2_output_bytes_scales_with_frames_and_pixels() {
    // Raw RGB8 upper bound: 1 frame at 100×100 = 100·100·3 = 30_000 bytes.
    assert_eq!(
        crate::video_jobs::seedvr2::seedvr2_estimated_output_bytes(1, 100, 100),
        30_000
    );
    // Linear in frame count and in each dimension.
    assert_eq!(
        crate::video_jobs::seedvr2::seedvr2_estimated_output_bytes(10, 100, 100),
        300_000
    );
    assert_eq!(
        crate::video_jobs::seedvr2::seedvr2_estimated_output_bytes(1, 200, 100),
        60_000
    );
    // A degenerate zero dimension / frame count yields zero (the guard treats that as "unknown").
    assert_eq!(
        crate::video_jobs::seedvr2::seedvr2_estimated_output_bytes(0, 3840, 2160),
        0
    );
    assert_eq!(
        crate::video_jobs::seedvr2::seedvr2_estimated_output_bytes(100, 0, 2160),
        0
    );
}

#[cfg(native_lane)]
#[test]
fn seedvr2_disk_guard_passes_a_tiny_clip_and_is_noop_when_unknown() {
    let dir = tempdir().expect("tempdir");
    // A few small frames fit any real scratch volume — must pass.
    crate::video_jobs::seedvr2::check_seedvr2_scratch_disk(dir.path(), 8, 64, 64, 64, 64)
        .expect("a tiny output footprint fits available disk");
    // Unknown frame count / dims short-circuit to Ok (the guard defers to the real count).
    crate::video_jobs::seedvr2::check_seedvr2_scratch_disk(dir.path(), 0, 1920, 1080, 3840, 2160)
        .expect("zero frames is a no-op guard");
    crate::video_jobs::seedvr2::check_seedvr2_scratch_disk(dir.path(), 1_000, 1920, 1080, 0, 0)
        .expect("zero dims is a no-op guard");
}

#[cfg(native_lane)]
#[test]
fn seedvr2_disk_guard_rejects_an_impossibly_large_clip() {
    let dir = tempdir().expect("tempdir");
    // The source plus upscaled PNG sequence is petabyte-scale. The native filesystem probe
    // must work in this regression, so an unavailable probe cannot turn refusal coverage green.
    crate::video_jobs::seedvr2::available_disk_bytes(dir.path())
        .expect("the native test scratch volume must report available bytes");
    let error = crate::video_jobs::seedvr2::check_seedvr2_scratch_disk(
        dir.path(),
        100_000_000,
        1920,
        1080,
        4096,
        4096,
    )
    .expect_err("a petabyte-scale scratch footprint must be rejected");
    let message = error.to_string();
    assert!(
        message.contains("Not enough disk space"),
        "the error names the disk-space limit: {message}"
    );
    assert!(
        message.contains("Trim the clip"),
        "the error is actionable (suggests trimming): {message}"
    );
}

// sc-8917 (F-115) — the shared batched-analysis scaffold DEFERS the terminal `Canceled` to
// actual-stop, exactly like the training/video pollers. A cancel observed on the heartbeat-tick
// poll must only trip the engine flag (so the still-running embed loop bails at its next per-item
// check); the terminal `Canceled` is posted only AFTER the blocking task has stopped, so the worker
// row isn't freed — and the scheduler isn't told a busy worker is free — while the GPU is still
// finishing the current embed. Regression: the old scaffold called `check_cancel` on the tick, which
// posted the terminal `Canceled` at acknowledgement time.

/// A capture stub for the analysis scaffold: the job GET/heartbeat report a user cancel (so the
/// interval-tick poll trips), every progress POST body is recorded, and the heartbeat route answers.
#[cfg(native_lane)]
pub(crate) async fn spawn_analysis_cancel_stub() -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
    use std::sync::{Arc, Mutex};
    type Posts = Arc<Mutex<Vec<Value>>>;
    async fn job_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        // Report the user cancel so `cancel_requested_peek` on the first (immediate) interval tick
        // trips the flag.
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    async fn progress_route(
        State(posts): State<Posts>,
        axum::extract::Path(job_id): axum::extract::Path<String>,
        Json(body): Json<Value>,
    ) -> Response {
        posts.lock().expect("posts lock").push(body);
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    async fn heartbeat_route(
        axum::extract::Path(worker_id): axum::extract::Path<String>,
    ) -> Response {
        Json(worker_snapshot_json(&worker_id)).into_response()
    }
    let posts: Posts = Arc::new(Mutex::new(Vec::new()));
    let app = crate::test_api_stub::job_progress_heartbeat_routes(job_route, progress_route, heartbeat_route)
        .with_state(posts.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    (format!("http://{address}"), posts)
}

#[cfg(native_lane)]
#[tokio::test]
async fn batched_analysis_defers_terminal_canceled_until_the_task_stops() {
    let (base_url, posts) = spawn_analysis_cancel_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    // A short heartbeat so the interval fires promptly; the first `interval.tick()` resolves
    // immediately regardless, which is what drives the cancel poll here.
    settings.heartbeat_seconds = 5;
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(job_snapshot_json("job-1", true))
        .expect("job snapshot deserializes");

    let cancel = gen_core::CancelFlag::new();
    let (tx, rx) = tokio::sync::mpsc::channel::<usize>(4);
    // The blocking task models a real embed loop: it sends NO item (so `rx.recv()` stays pending and
    // the immediate interval tick wins the `select!`), waits for the flag, and — once tripped —
    // returns `Canceled` exactly as the CLIP/face loops do at their per-item `is_cancelled()` check.
    let task_cancel = cancel.clone();
    let blocking = tokio::task::spawn_blocking(move || -> super::WorkerResult<Vec<u32>> {
        // Keep `tx` alive until we bail so the channel isn't closed early (which would also break the
        // loop, but via the `None` arm rather than the cancel path we want to exercise).
        let _tx = tx;
        for _ in 0..2_000 {
            if task_cancel.is_cancelled() {
                return Err(WorkerError::Canceled(
                    "Analysis canceled by user.".to_owned(),
                ));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(vec![1, 2, 3])
    });

    let cfg = super::AnalysisJobConfig {
        endpoint_suffix: "analysis-embeddings",
        space: "clip-vit-l14",
        cancel_message: "Analysis canceled by user.",
        saving_message: "Saving embeddings.",
        join_error_label: "analysis task join",
        item_message: &|index, total| format!("Analyzed image {} of {}.", index + 1, total),
        post_chunk_bytes: None,
    };
    let mut records_payload_calls = 0usize;
    let result = super::run_batched_analysis_job(
        &api,
        &settings,
        &job,
        &cfg,
        3,
        "mlx",
        cancel,
        rx,
        blocking,
        |records: &[u32]| {
            records_payload_calls += 1;
            records.iter().map(|r| json!(r)).collect()
        },
        |_records, _stored| unreachable!("a canceled job must not build a completed update"),
    )
    .await;

    assert!(
        matches!(result, Err(WorkerError::Canceled(_))),
        "a canceled analysis job returns WorkerError::Canceled, got {result:?}"
    );
    assert_eq!(
        records_payload_calls, 0,
        "the records → sidecar payload must never be built on cancel (no embeddings are POSTed)"
    );
    let posts = posts.lock().expect("posts lock");
    // Exactly one terminal `canceled`, and it is the FINAL post — never a mid-run acknowledgement.
    let canceled: Vec<&Value> = posts.iter().filter(|p| p["status"] == "canceled").collect();
    assert_eq!(
        canceled.len(),
        1,
        "exactly one terminal canceled is posted, got posts: {posts:?}"
    );
    assert_eq!(
        posts.last().map(|p| &p["status"]),
        Some(&json!("canceled")),
        "the terminal canceled must be the LAST post (deferred to after the task stopped)"
    );
    // The scaffold never reached the saving stage (the records POST) on the cancel path.
    assert!(
        posts.iter().all(|p| p["status"] != "saving"),
        "a canceled job must not post the Saving stage: {posts:?}"
    );
}

/// sc-2126 review: with `post_chunk_bytes` set, the batched scaffold POSTs the records to the
/// sidecar in several bounded requests — every record exactly once, in order, no body over the
/// budget — and hands `completed` every response in POST order.
#[cfg(native_lane)]
#[tokio::test]
async fn batched_analysis_posts_records_in_bounded_chunks() {
    use std::sync::{Arc, Mutex};
    type Bodies = Arc<Mutex<Vec<Value>>>;
    async fn job_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        Json(job_snapshot_json(&job_id, false)).into_response()
    }
    async fn progress_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        Json(job_snapshot_json(&job_id, false)).into_response()
    }
    async fn heartbeat_route(
        axum::extract::Path(worker_id): axum::extract::Path<String>,
    ) -> Response {
        Json(worker_snapshot_json(&worker_id)).into_response()
    }
    async fn sidecar_route(State(bodies): State<Bodies>, body: String) -> Response {
        let value: Value = serde_json::from_str(&body).expect("sidecar body is JSON");
        let count = value["items"].as_array().expect("items").len();
        bodies
            .lock()
            .expect("bodies lock")
            .push(json!({ "bytes": body.len(), "body": value }));
        Json(json!({ "stored": count })).into_response()
    }
    let bodies: Bodies = Arc::new(Mutex::new(Vec::new()));
    let app = crate::test_api_stub::job_progress_heartbeat_routes(job_route, progress_route, heartbeat_route)
        .route(
            "/api/v1/projects/p1/training/datasets/d1/subject-masks",
            post(sidecar_route),
        )
        .with_state(bodies.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let base_url = format!("http://{}", listener.local_addr().expect("address"));
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });

    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.heartbeat_seconds = 5;
    let api = ApiClient::new(&settings);
    let mut snapshot = job_snapshot_json("job-1", false);
    snapshot["payload"] = json!({ "projectId": "p1", "datasetId": "d1" });
    let job: JobSnapshot = serde_json::from_value(snapshot).expect("job snapshot deserializes");

    let (tx, rx) = tokio::sync::mpsc::channel::<usize>(4);
    drop(tx);
    let records: Vec<String> = (0..7).map(|i| format!("{i}{}", "m".repeat(99))).collect();
    let produced = records.clone();
    let blocking = tokio::task::spawn_blocking(move || -> super::WorkerResult<Vec<String>> {
        Ok(produced)
    });
    // Each item encodes to 103 bytes (`"<100 chars>"` + separator): a 250-byte budget fits two.
    let cfg = super::AnalysisJobConfig {
        endpoint_suffix: "subject-masks",
        space: "sam3-person",
        cancel_message: "canceled",
        saving_message: "Saving.",
        join_error_label: "task join",
        item_message: &|index, total| format!("{} of {}", index + 1, total),
        post_chunk_bytes: Some(250),
    };
    let mut seen_responses = Vec::new();
    super::run_batched_analysis_job(
        &api,
        &settings,
        &job,
        &cfg,
        records.len(),
        "mlx",
        gen_core::CancelFlag::new(),
        rx,
        blocking,
        |records: &[String]| records.iter().map(|r| json!(r)).collect(),
        |_records, responses| {
            seen_responses = responses;
            Ok(super::analysis_progress(
                super::JobStatus::Completed,
                super::ProgressStage::Completed,
                1.0,
                "done",
                None,
                "mlx",
            ))
        },
    )
    .await
    .expect("job completes");

    let bodies = bodies.lock().expect("bodies lock");
    let sizes: Vec<usize> = bodies
        .iter()
        .map(|b| b["body"]["items"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, vec![2, 2, 2, 1], "7 records in 250-byte chunks");
    let posted: Vec<Value> = bodies
        .iter()
        .flat_map(|b| b["body"]["items"].as_array().unwrap().clone())
        .collect();
    assert_eq!(
        posted,
        records.iter().map(|r| json!(r)).collect::<Vec<_>>(),
        "every record exactly once, in order"
    );
    assert!(bodies.iter().all(|b| b["body"]["space"] == "sam3-person"));
    assert_eq!(
        seen_responses,
        vec![
            json!({ "stored": 2 }),
            json!({ "stored": 2 }),
            json!({ "stored": 2 }),
            json!({ "stored": 1 })
        ],
        "completed sees every chunk's response in POST order"
    );
}

// sc-8804 (F-003) — the shared cancel-and-join guard. Every streaming job consumer binds its
// blocking GPU/training task to its `CancelFlag` through `CancelJoinGuard`; on any early return
// (a transient progress/heartbeat POST failure or a 409 stale-sweep reclaim propagating through
// `?`) the guard must trip the flag AND abort the task, so the GPU work stops instead of leaking
// alongside the next claimed job. The happy path reclaims the handle via `into_handle`, disarming
// the guard so a clean completion never aborts.

/// Dropping the guard early (the `?`-return shape) trips the engine cancel flag and aborts the
/// still-running task — the core F-003 defect, tested in isolation.
#[tokio::test]
async fn cancel_join_guard_trips_flag_and_aborts_on_early_drop() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let cancel = gen_core::CancelFlag::new();
    // A task that would run "forever" unless aborted; it flips `ran_to_completion` only if it ever
    // reaches its end. We hold a cancel-flag clone the task polls so a cooperative bail is possible,
    // but the guard's abort is what must stop a task that never checks.
    let completed = Arc::new(AtomicBool::new(false));
    let task_completed = completed.clone();
    let task_cancel = cancel.clone();
    let handle = tokio::task::spawn(async move {
        for _ in 0..1_000 {
            if task_cancel.is_cancelled() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        task_completed.store(true, Ordering::SeqCst);
    });

    {
        let _guard: crate::CancelJoinGuard<gen_core::CancelFlag, ()> =
            crate::CancelJoinGuard::new(cancel.clone(), handle);
        // Simulate the early `?` return: the guard goes out of scope here without `into_handle`.
    }

    assert!(
        cancel.is_cancelled(),
        "dropping the guard early must trip the engine cancel flag"
    );
    // The abort tears the task down; give the runtime a tick to reap it, then confirm it never
    // ran to completion (i.e. it was stopped, not left running).
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !completed.load(Ordering::SeqCst),
        "the guard must abort the task on early drop — it must not run to completion"
    );
}

/// Reclaiming the handle via `into_handle` disarms the guard: a clean completion neither cancels
/// nor aborts, and the task's value is returned intact.
#[tokio::test]
async fn cancel_join_guard_into_handle_disarms_the_guard() {
    let cancel = gen_core::CancelFlag::new();
    let handle = tokio::task::spawn(async { 42_u32 });
    let guard: crate::CancelJoinGuard<gen_core::CancelFlag, u32> =
        crate::CancelJoinGuard::new(cancel.clone(), handle);
    let value = guard.into_handle().await.expect("task joins cleanly");
    assert_eq!(value, 42, "the reclaimed handle yields the task's value");
    assert!(
        !cancel.is_cancelled(),
        "a disarmed guard must never trip the cancel flag on the success path"
    );
}

/// A stub whose worker-heartbeat POST fails (a 409/stale-sweep-class error), while its job GET
/// reports no cancel. `run_blocking_with_heartbeat` posts a `Busy` heartbeat every interval; the
/// failing POST propagates through `?`, which must trip the cancel flag and abort the long task
/// via the guard rather than returning while the task keeps running (sc-8804, F-003).
async fn spawn_failing_heartbeat_stub() -> String {
    async fn job_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        Json(job_snapshot_json(&job_id, false)).into_response()
    }
    async fn progress_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        Json(job_snapshot_json(&job_id, false)).into_response()
    }
    async fn heartbeat_route() -> Response {
        // Mimic a 409 the stale-sweep produces once the job is reclaimed — a non-transport API
        // error that heartbeat() propagates (it swallows only transport errors).
        (AxumStatusCode::CONFLICT, "stub heartbeat conflict").into_response()
    }
    let app = crate::test_api_stub::job_progress_heartbeat_routes(job_route, progress_route, heartbeat_route)
        .with_state(());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    format!("http://{address}")
}

#[tokio::test]
async fn run_blocking_with_heartbeat_aborts_task_when_heartbeat_post_fails() {
    let base_url = spawn_failing_heartbeat_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    // Shortest interval the clamp allows, so the failing heartbeat fires quickly.
    settings.heartbeat_seconds = 5;
    let api = ApiClient::new(&settings);

    let cancel = gen_core::CancelFlag::new();
    let task_cancel = cancel.clone();
    // A long "GPU" task that only stops if its cancel flag is tripped — modeling a denoise/training
    // run that would otherwise keep burning the device after the consumer returns.
    let task = tokio::task::spawn(async move {
        for _ in 0..600 {
            if task_cancel.is_cancelled() {
                return Ok::<(), WorkerError>(());
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok(())
    });

    let result = crate::run_blocking_with_heartbeat(
        &api,
        &settings,
        "job-1",
        Some(cancel.clone()),
        "canceled",
        "f003 test task",
        crate::no_cancel_ack(),
        task,
    )
    .await;

    assert!(
        result.is_err(),
        "the failing heartbeat POST must propagate as an error"
    );
    assert!(
        cancel.is_cancelled(),
        "on the POST-failure early return the guard must trip the task's cancel flag (sc-8804)"
    );
}

/// sc-8804 (F-003) — the CORE bounded-join assertion, in the real `spawn_blocking` shape the
/// converted consumers use. `JoinHandle::abort()` is INERT on an already-running blocking task, so
/// a drop-and-run teardown (trip flag, abort, return immediately) would return BEFORE the blocking
/// GPU task observes the flag and winds down — and the worker would claim the next job with the
/// device still busy. The fix's `cancel_and_join` must AWAIT the task, so by the time
/// `run_blocking_with_heartbeat` returns the blocking task has ALREADY wound down.
///
/// Discriminator (mutation check): this test asserts `wound_down == true` AT RETURN TIME. Under the
/// old drop-and-run behavior (abort-only, no awaited join) the flag is tripped but the consumer
/// returns before the `spawn_blocking` thread reaches its next cancel poll, so `wound_down` is still
/// `false` at return — the assertion fails. Only an awaited bounded-join makes it pass. The prior
/// test above used `tokio::task::spawn` (where `abort()` DOES stop the task), which is exactly why
/// it could not catch the blocking-task gap.
#[tokio::test]
async fn run_blocking_with_heartbeat_waits_for_blocking_task_winddown_on_post_failure() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let base_url = spawn_failing_heartbeat_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.heartbeat_seconds = 5;
    let api = ApiClient::new(&settings);

    let cancel = gen_core::CancelFlag::new();
    let task_cancel = cancel.clone();
    // Set by the blocking task ONLY when it observes the cancel flag and winds down. The consumer
    // must not return until this is true.
    let wound_down = Arc::new(AtomicBool::new(false));
    let task_wound_down = wound_down.clone();
    // A genuine `spawn_blocking` task (a synchronous busy loop, like a denoise/detect thread) that
    // polls its cancel flag between "steps". `abort()` cannot stop it — only the flag can — so an
    // awaited join is the only way the consumer can observe its wind-down before returning.
    let task = tokio::task::spawn_blocking(move || {
        for _ in 0..2_000 {
            if task_cancel.is_cancelled() {
                task_wound_down.store(true, Ordering::SeqCst);
                return Ok::<(), WorkerError>(());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        // Reached only if never canceled: still mark wound-down so a hang is distinguishable.
        task_wound_down.store(true, Ordering::SeqCst);
        Ok(())
    });

    let result = crate::run_blocking_with_heartbeat(
        &api,
        &settings,
        "job-1",
        Some(cancel.clone()),
        "canceled",
        "f003 blocking winddown task",
        crate::no_cancel_ack(),
        task,
    )
    .await;

    assert!(
        result.is_err(),
        "the failing heartbeat POST must propagate as an error"
    );
    assert!(
        cancel.is_cancelled(),
        "the teardown must trip the blocking task's cancel flag (sc-8804)"
    );
    // The load-bearing assertion: the consumer AWAITED the bounded join, so the blocking task has
    // already wound down by the time we get here. A drop-and-run teardown fails this.
    assert!(
        wound_down.load(Ordering::SeqCst),
        "run_blocking_with_heartbeat must bounded-join the blocking task — it must NOT return \
         while the task is still running (sc-8804 F-003); the task had not wound down at return"
    );
}

/// sc-8908 (F-106) — the smart-select SAM3 image ops (box/points) pass `None` for `cancel` by
/// explicit per-engine decision: each is one bounded SAM3 forward pass on one image with no
/// per-step loop for a flag to poll, so there is no seam a `Some(flag)` could interrupt. This test
/// locks the `None`-path contract the decision relies on: a bounded single-shot blocking task run
/// with `cancel = None` resolves to its value, and (unlike the `Some(flag)` paths) the consumer
/// never consults the cancel poll — so no "canceled" is ever posted even mid-run. If someone
/// re-adds a `Some(flag)` that the SAM3 engine can't read, this stays green but the flag is a no-op
/// (the F-106 finding); the guard against that is the documented `None`-caller list at the
/// `run_blocking_with_heartbeat` definition, kept in sync with this call site.
#[tokio::test]
async fn run_blocking_with_heartbeat_none_cancel_returns_single_shot_value() {
    let (base_url, posts) = spawn_no_user_cancel_capture_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.heartbeat_seconds = 5;
    let api = ApiClient::new(&settings);

    // A bounded single-shot blocking task, the smart-select SAM3 shape: one forward pass, returns a
    // value, no cancel flag consulted.
    let task = tokio::task::spawn_blocking(|| Ok::<u32, WorkerError>(42));
    let result = crate::run_blocking_with_heartbeat(
        &api,
        &settings,
        "job-1",
        None,
        "",
        "smart-select none-cancel test task",
        crate::no_cancel_ack(),
        task,
    )
    .await;

    assert_eq!(
        result.expect("the None-cancel single-shot task resolves to its value"),
        42
    );
    // No terminal "canceled" progress was posted — the None path never consults the cancel poll.
    let posted = posts.lock().expect("posts lock");
    assert!(
        posted.iter().all(|body| body
            .get("status")
            .and_then(Value::as_str)
            .is_none_or(|s| s != "canceled")),
        "the None-cancel path must never post a terminal canceled status"
    );
}

/// sc-8804 (F-003) — the child-process leg: `run_ffmpeg` (media_jobs) builds its
/// `tokio::process::Command` with `kill_on_drop(true)` so a heartbeat/cancel `?` early return reaps
/// the child instead of leaving ffmpeg writing partial files. A tokio child is NOT reaped on drop by
/// default; this test locks the mechanism the fix relies on — a `kill_on_drop(true)` child is torn
/// down when its handle is dropped.
#[cfg(unix)]
#[tokio::test]
async fn kill_on_drop_reaps_a_dropped_child() {
    use tokio::process::Command;
    // A child that would run for a minute unless killed. Capture its PID, drop the handle, then
    // confirm the OS no longer has it (kill(pid, 0) fails with ESRCH once reaped).
    let child = Command::new("sleep")
        .arg("60")
        .kill_on_drop(true)
        .spawn()
        .expect("spawn sleep");
    let pid = child.id().expect("child has a pid");
    drop(child);
    // Give the runtime a moment to send the kill and reap the zombie.
    tokio::time::sleep(Duration::from_millis(200)).await;
    // `kill -0` probes existence without signaling; a reaped/gone process yields a non-zero status.
    let alive = std::process::Command::new("kill")
        .arg("-0")
        .arg(pid.to_string())
        .status()
        .expect("run kill -0")
        .success();
    assert!(
        !alive,
        "a kill_on_drop(true) child must be reaped when its handle is dropped (pid {pid} still alive)"
    );
}

/// sc-5516 / sc-8805 — the detail sibling: `begin_detail_cancel` trips the engine flag
/// (which the interval-armed detail event loop now reaches within one ~2s poll even while
/// the model is cold-loading or a tile is mid-refine) and acknowledges with a NON-terminal
/// `running` update; the terminal `Canceled` is posted by `run_image_detail_job` only after
/// the blocking refinement actually stops. macOS-only because `image_jobs/detail.rs` is the
/// macOS MLX route (off-Mac `run_image_detail_job` is a hard error stub).
#[cfg(target_os = "macos")]
#[tokio::test]
async fn begin_detail_cancel_trips_flag_and_stays_non_terminal() {
    let (base_url, posts) = spawn_progress_capture_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let cancel = gen_core::CancelFlag::new();
    crate::image_jobs::begin_detail_cancel(&api, "job-1", &cancel, "mlx").await;
    assert!(
        cancel.is_cancelled(),
        "begin_detail_cancel must trip the engine cancel flag"
    );
    let posts = posts.lock().expect("posts lock");
    assert_eq!(
        posts.len(),
        1,
        "exactly one acknowledgement update is posted"
    );
    assert_eq!(
        posts[0]["status"], "running",
        "the cancel acknowledgement must stay NON-terminal (sc-5516)"
    );
    assert!(
        posts[0]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("Cancelling"),
        "the acknowledgement message should read as Cancelling…"
    );
}

/// sc-4176 — on macOS an MLX-routed model whose weights don't resolve must
/// fail loudly with a precise re-download error instead of silently completing
/// with procedural stub output; non-engine model ids keep the stub path.
#[cfg(target_os = "macos")]
mod stub_fallback_gate {
    use super::*;
    use crate::image_jobs::mlx_weights_gap;
    use crate::video_jobs::wan::ensure_video_engine_weights;
    use sceneworks_core::image_request::ImageRequest;
    use sceneworks_core::video_request::VideoRequest;
    use serde_json::Map;

    fn settings_with_empty_data_dir() -> (tempfile::TempDir, Settings, crate::test_env::EnvVars) {
        let dir = tempdir().expect("tempdir");
        // An empty data_dir alone still sees installed HF snapshots and the Wan override.
        // Hold the existing process-wide lock through each synchronous test. With all three
        // HF vars absent, hf_home resolves only <data_dir>/cache/huggingface/hub.
        let environment = crate::test_env::EnvVars::set(&[
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
            ("SCENEWORKS_MLX_WAN14B_I2V_DIR", ""),
        ]);
        let mut settings = test_settings("http://127.0.0.1:1".to_owned(), None);
        settings.data_dir = dir.path().to_path_buf();
        (dir, settings, environment)
    }

    fn object(value: serde_json::Value) -> Map<String, serde_json::Value> {
        value.as_object().expect("object").clone()
    }

    fn image_request(payload: &Map<String, serde_json::Value>) -> ImageRequest {
        ImageRequest::from_resolved(payload, payload).expect("resolved image request")
    }

    fn video_request(payload: &Map<String, serde_json::Value>) -> VideoRequest {
        VideoRequest::from_resolved(payload, payload).expect("resolved video request")
    }

    #[test]
    fn image_engine_model_without_weights_is_a_precise_error_not_a_stub() {
        let (_dir, settings, _environment) = settings_with_empty_data_dir();
        let request = image_request(&object(json!({ "model": "z_image_turbo" })));
        let gap = mlx_weights_gap(&request, &settings).expect("missing weights flagged");
        assert!(gap.contains("z_image_turbo"), "{gap}");
        assert!(gap.contains("Re-download"), "{gap}");
    }

    #[test]
    fn image_non_engine_model_keeps_the_stub_path() {
        let (_dir, settings, _environment) = settings_with_empty_data_dir();
        let request = image_request(&object(json!({ "model": "base-model" })));
        assert_eq!(mlx_weights_gap(&request, &settings), None);
    }

    #[test]
    fn image_explicit_model_path_resolves_and_passes_the_gate() {
        let (dir, settings, _environment) = settings_with_empty_data_dir();
        let request = image_request(&object(json!({
            "model": "z_image_turbo",
            "advanced": { "modelPath": dir.path().to_string_lossy() },
        })));
        assert_eq!(mlx_weights_gap(&request, &settings), None);
    }

    #[test]
    fn image_explicit_model_path_outside_data_dir_is_rejected() {
        let (_dir, settings, _environment) = settings_with_empty_data_dir();
        let outside = tempdir().expect("outside tempdir");
        let request = image_request(&object(json!({
            "model": "z_image_turbo",
            "advanced": { "modelPath": outside.path().to_string_lossy() },
        })));
        let gap = mlx_weights_gap(&request, &settings).expect("unsafe modelPath rejected");
        assert!(gap.contains("Image modelPath"), "{gap}");
        assert!(gap.contains("app-managed"), "{gap}");
    }

    #[test]
    fn video_engine_model_without_weights_is_a_precise_error_not_a_stub() {
        let (_dir, settings, _environment) = settings_with_empty_data_dir();
        let request = video_request(&object(json!({ "model": "wan_2_2_i2v_14b" })));
        let error = ensure_video_engine_weights(&request, &settings)
            .expect_err("missing Wan weights flagged");
        assert!(
            error.to_string().contains("no MLX weights found"),
            "{error}"
        );
    }

    #[test]
    fn video_svd_without_source_asset_is_an_invalid_payload_error() {
        let (_dir, settings, _environment) = settings_with_empty_data_dir();
        let request = video_request(&object(json!({ "model": "svd" })));
        let error = ensure_video_engine_weights(&request, &settings)
            .expect_err("svd without a source image flagged");
        assert!(error.to_string().contains("source image"), "{error}");
    }

    #[test]
    fn video_non_engine_model_keeps_the_stub_path() {
        let (_dir, settings, _environment) = settings_with_empty_data_dir();
        let request = video_request(&object(json!({ "model": "stub-model" })));
        ensure_video_engine_weights(&request, &settings).expect("non-engine model passes");
    }
}

// ---------------------------------------------------------------------------
// sc-8807: the shared blocking keepalive (`run_blocking_with_heartbeat`) is the seam the
// SAM2/SAM3 propagate steps now run through. These tests pin the three behaviors the segment
// wiring relies on, with a stand-in blocking task in place of the real (weights-requiring)
// propagate: (a) the worker heartbeat is pinged while the task runs, (b) the API cancel poll
// trips the threaded `CancelFlag`, and (c) the terminal `Canceled` is posted whether the task
// honors the flag itself or completes before the flag is tripped.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct KeepaliveStubState {
    heartbeats: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    progress: std::sync::Arc<std::sync::Mutex<Vec<Value>>>,
}

impl KeepaliveStubState {
    fn new() -> Self {
        Self {
            heartbeats: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            progress: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
}

/// A stub API that always reports `cancel_requested: true`, counts worker heartbeats, and records
/// every job-progress post (so the terminal `Canceled` write is observable).
async fn spawn_keepalive_stub(state: KeepaliveStubState) -> String {
    async fn heartbeat_route(State(state): State<KeepaliveStubState>) -> Response {
        state
            .heartbeats
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // The body does not parse as a WorkerSnapshot; `heartbeat()` tolerates the decode
        // failure as a transport error, so the ping still counts without modeling the snapshot.
        Json(json!({})).into_response()
    }
    async fn job_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    async fn progress_route(
        State(state): State<KeepaliveStubState>,
        axum::extract::Path(job_id): axum::extract::Path<String>,
        Json(payload): Json<Value>,
    ) -> Response {
        state.progress.lock().unwrap().push(payload);
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    let app = Router::new()
        .route(
            "/api/v1/workers/:worker_id/heartbeat",
            post(heartbeat_route),
        )
        .merge(crate::test_api_stub::job_progress_routes(job_route, progress_route))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    format!("http://{address}")
}

/// The MLX lane: the keepalive trips the flag, the engine honors it between propagated frames and
/// surfaces `WorkerError::Canceled` from inside the task — the terminal `Canceled` must be posted
/// and the error propagated (never a dangling non-terminal job).
#[tokio::test]
async fn keepalive_posts_terminal_canceled_when_the_task_honors_the_flag() {
    let state = KeepaliveStubState::new();
    let base = spawn_keepalive_stub(state.clone()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);

    let flag = gen_core::CancelFlag::new();
    let task_flag = flag.clone();
    let task = tokio::task::spawn_blocking(move || -> super::WorkerResult<u32> {
        let start = std::time::Instant::now();
        while !task_flag.is_cancelled() {
            if start.elapsed() > Duration::from_secs(30) {
                return Err(WorkerError::Engine("cancel flag never tripped".to_owned()));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // The engine's per-frame cancel contract (gen-core d8038beb) surfaces Canceled itself.
        Err(WorkerError::Canceled(
            "Person segmentation canceled by user.".to_owned(),
        ))
    });
    let result = super::run_blocking_with_heartbeat(
        &api,
        &settings,
        "job-8807-mlx",
        Some(flag),
        "Person tracking canceled during segmentation.",
        "sam propagate stand-in",
        crate::no_cancel_ack(),
        task,
    )
    .await;

    assert!(
        matches!(result, Err(WorkerError::Canceled(ref m)) if m == "Person segmentation canceled by user."),
        "expected the task's Canceled to propagate, got {result:?}"
    );
    assert!(
        state.heartbeats.load(std::sync::atomic::Ordering::SeqCst) >= 1,
        "Busy heartbeat pinged during the blocking task"
    );
    let posts = state.progress.lock().unwrap();
    assert!(
        posts.iter().any(|p| p["status"] == "canceled"),
        "terminal Canceled posted to the job, got {posts:?}"
    );
}

/// A task that completes before the flag is observed: the compute finishes and returns `Ok`
/// before it sees the tripped flag — the keepalive still posts the terminal `Canceled` with
/// its own cancel copy and returns `WorkerError::Canceled`.
#[tokio::test]
async fn keepalive_cancels_the_job_even_when_the_task_cannot_observe_the_flag() {
    let state = KeepaliveStubState::new();
    let base = spawn_keepalive_stub(state.clone()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);

    let flag = gen_core::CancelFlag::new();
    let wait_flag = flag.clone();
    let task = tokio::task::spawn_blocking(move || -> super::WorkerResult<u32> {
        // Wait until the keepalive has tripped the flag (so `canceled` is set before we return),
        // then finish successfully — the completes-before-observing-the-flag shape.
        let start = std::time::Instant::now();
        while !wait_flag.is_cancelled() && start.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(7)
    });
    let result = super::run_blocking_with_heartbeat(
        &api,
        &settings,
        "job-8807-candle",
        Some(flag),
        "Person tracking canceled during segmentation.",
        "candle propagate stand-in",
        crate::no_cancel_ack(),
        task,
    )
    .await;

    assert!(
        matches!(result, Err(WorkerError::Canceled(ref m)) if m == "Person tracking canceled during segmentation."),
        "expected the keepalive's Canceled, got {result:?}"
    );
    let posts = state.progress.lock().unwrap();
    assert!(
        posts.iter().any(|p| p["status"] == "canceled"),
        "terminal Canceled posted to the job, got {posts:?}"
    );
}

/// A keepalive stub whose FIRST worker heartbeat releases the blocking task and returns only once
/// that task has resolved, while every job GET reports `cancel_requested: true`. The watcher's
/// first tick therefore always observes the cancel AFTER the task finished — the race sc-22999 hit
/// (the task resolves while the tick arm awaits its heartbeat POST and cancel peek), forced on
/// every run instead of left to the scheduler.
#[derive(Clone)]
struct FinishingHeartbeatStub {
    #[allow(clippy::type_complexity)]
    release: std::sync::Arc<
        std::sync::Mutex<Option<(std::sync::mpsc::Sender<()>, tokio::task::AbortHandle)>>,
    >,
    progress: std::sync::Arc<std::sync::Mutex<Vec<Value>>>,
}

async fn spawn_finishing_heartbeat_stub(state: FinishingHeartbeatStub) -> String {
    async fn heartbeat_route(State(state): State<FinishingHeartbeatStub>) -> Response {
        let pending = state.release.lock().unwrap().take();
        if let Some((release, task)) = pending {
            let _ = release.send(());
            let start = std::time::Instant::now();
            while !task.is_finished() && start.elapsed() < Duration::from_secs(30) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
        Json(worker_snapshot_json("test-worker")).into_response()
    }
    async fn job_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    async fn progress_route(
        State(state): State<FinishingHeartbeatStub>,
        axum::extract::Path(job_id): axum::extract::Path<String>,
        Json(payload): Json<Value>,
    ) -> Response {
        state.progress.lock().unwrap().push(payload);
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    let app = Router::new()
        .route(
            "/api/v1/workers/:worker_id/heartbeat",
            post(heartbeat_route),
        )
        .merge(crate::test_api_stub::job_progress_routes(job_route, progress_route))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    format!("http://{address}")
}

/// sc-22999 — a cancel the watcher observes only AFTER the blocking task already resolved must not
/// discard the finished result: the task's value is returned, no terminal `Canceled` is posted and
/// the (moot) engine flag is never tripped. Before the fix the tick arm tripped the flag and set
/// `canceled`, and the next iteration turned the `Ok` into `Canceled` — a YuE2 job then ended
/// canceled with its run already published and owned by no job. Deterministic: the stub releases
/// the task from inside the first heartbeat and waits for it to resolve before the cancel peek.
/// Mutation that reds this: drop the `is_finished()` check in the tick arm.
#[tokio::test]
async fn keepalive_returns_a_task_that_resolved_before_the_cancel_was_observed() {
    let state = FinishingHeartbeatStub {
        release: Default::default(),
        progress: Default::default(),
    };
    let base = spawn_finishing_heartbeat_stub(state.clone()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);

    let (release, released) = std::sync::mpsc::channel::<()>();
    let task = tokio::task::spawn_blocking(move || -> super::WorkerResult<u32> {
        released
            .recv_timeout(Duration::from_secs(30))
            .map_err(|_| WorkerError::Engine("the first heartbeat never released".to_owned()))?;
        Ok(7)
    });
    *state.release.lock().unwrap() = Some((release, task.abort_handle()));
    let flag = gen_core::CancelFlag::new();
    let result = super::run_blocking_with_heartbeat(
        &api,
        &settings,
        "job-22999",
        Some(flag.clone()),
        "canceled",
        "finished-before-cancel stand-in",
        crate::no_cancel_ack(),
        task,
    )
    .await;

    assert!(
        matches!(result, Ok(7)),
        "the finished task's value wins over a cancel that raced it, got {result:?}"
    );
    let posts = state.progress.lock().unwrap();
    assert!(
        !posts.iter().any(|p| p["status"] == "canceled"),
        "no terminal Canceled is posted for a task that had already finished, got {posts:?}"
    );
    assert!(!flag.is_cancelled(), "a finished task's flag is never tripped");
}

/// sc-22999 — the committed-`Ok` policy (YuE2: the engine publishes its run before returning).
/// Same interleaving as `keepalive_cancels_the_job_even_when_the_task_cannot_observe_the_flag`
/// (the cancel is observed and the flag tripped while the task runs, then the task returns `Ok`),
/// but `run_blocking_with_heartbeat_keeping_ok` returns the value and posts no terminal `Canceled`.
/// Mutation that reds this: pass `false` for `keep_ok_after_cancel` from the keeping wrapper (and
/// passing `true` from the default wrapper reds the sibling test above, which pins the default).
#[tokio::test]
async fn keepalive_keeping_ok_returns_a_task_that_finished_after_the_cancel() {
    let state = KeepaliveStubState::new();
    let base = spawn_keepalive_stub(state.clone()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);

    let flag = gen_core::CancelFlag::new();
    let wait_flag = flag.clone();
    let task = tokio::task::spawn_blocking(move || -> super::WorkerResult<u32> {
        let start = std::time::Instant::now();
        while !wait_flag.is_cancelled() {
            if start.elapsed() > Duration::from_secs(30) {
                return Err(WorkerError::Engine("cancel flag never tripped".to_owned()));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(7)
    });
    let result = super::run_blocking_with_heartbeat_keeping_ok(
        &api,
        &settings,
        "job-22999-keep",
        Some(flag),
        "canceled",
        "published-run stand-in",
        crate::no_cancel_ack(),
        task,
    )
    .await;

    assert!(
        matches!(result, Ok(7)),
        "a committed Ok is returned, got {result:?}"
    );
    let posts = state.progress.lock().unwrap();
    assert!(
        !posts.iter().any(|p| p["status"] == "canceled"),
        "no terminal Canceled is posted over a committed Ok, got {posts:?}"
    );
}

/// sc-11184 (F-014) — the Windows stdin-close latch must survive a zero-receiver window.
///
/// `wait_for_parent_stdin_close` (the `#[cfg(not(unix))]` graceful-shutdown signal) fans a single
/// stdin-EOF over a `tokio::sync::watch` channel whose `Sender` lives in a process-lifetime
/// `OnceLock`; receivers exist ONLY while a caller is polling the wait future. Between the poll-phase
/// `select!` and the run_job `select!` `receiver_count()` is 0, and the dedicated reader is
/// single-shot (it breaks on EOF, latches once, exits). The reader originally used
/// `watch::Sender::send`, which returns `Err` WITHOUT storing the value when there is no receiver —
/// so an EOF landing in that window was lost forever and every later waiter blocked on `changed()`
/// indefinitely, defeating F-014's graceful shutdown. The fix trips the latch with `send_replace`,
/// which stores the value unconditionally.
///
/// This asserts the semantics directly (the reader task itself is `#[cfg(not(unix))]` and can't be
/// driven on the macOS/Linux test host): construct the channel EXACTLY as the reader does, drop the
/// initial receiver so `receiver_count() == 0`, trip via `send_replace`, THEN subscribe (mirroring
/// `sender.subscribe()` in the wait fn) and assert the fresh receiver observes `true` immediately via
/// `borrow_and_update()` (the wait fn's entry-borrow), so its wait future is ready with no `changed()`
/// await. It also documents that plain `send` would have failed this scenario.
#[tokio::test]
async fn stdin_close_latch_retained_across_zero_receiver_window() {
    use tokio::sync::watch;

    // Same construction the reader uses: initial `_rx` is dropped, so no receiver is subscribed.
    let (tx, rx) = watch::channel(false);
    drop(rx);
    assert_eq!(
        tx.receiver_count(),
        0,
        "precondition: the zero-receiver window (initial rx dropped, no waiter polling)"
    );

    // Regression guard: the OLD `send` drops the value in this window (returns Err, latch stays
    // false) — this is exactly the missed-wakeup the fix removes.
    assert!(
        tx.send(true).is_err(),
        "watch::Sender::send returns Err with zero receivers — proves the pre-fix bug"
    );
    assert!(
        !*tx.borrow(),
        "and `send` left the latched value UNCHANGED (false) — the lost graceful-shutdown request"
    );

    // The fix: `send_replace` stores the value unconditionally, even with zero receivers.
    tx.send_replace(true);
    assert!(
        *tx.borrow(),
        "send_replace latches `true` regardless of receiver_count"
    );

    // A waiter that subscribes AFTER the trip (the run_job select!'s fresh `subscribe()`) must see
    // the latched value immediately via the entry-borrow, never blocking on `changed()`.
    let mut receiver = tx.subscribe();
    assert!(
        *receiver.borrow_and_update(),
        "a receiver created after the trip observes shutdown immediately (entry-borrow), not a hang"
    );
}

/// sc-13856 / GitHub #1690 — a post-download verify/finalize pass that outlasts the heartbeat
/// interval (in production a multi-GB SHA-256 or blob copy that runs past the 90s stale-worker
/// timeout) must keep the worker heartbeating for its whole duration, so the stale sweep does NOT
/// mark the still-healthy import `interrupted`. Before the `heartbeat_while_blocking` keepalive,
/// the hash ran with no heartbeat between the download loop's last tick and the next file, and a
/// slow hash tripped the sweep — the "No heartbeat from the worker for 90s" freeze in the issue.
/// The heartbeat interval floors at 5s (`progress_report_interval`), so a task that runs just past
/// it must produce at least one heartbeat; a discriminator that a no-op await could not satisfy.
#[tokio::test]
async fn heartbeat_while_blocking_keeps_worker_live_through_a_long_pass() {
    let (base_url, beats) = spawn_heartbeat_counting_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.heartbeat_seconds = 5; // progress_report_interval floor

    let api = ApiClient::new(&settings);

    // A bounded blocking pass that runs past one heartbeat interval (~5s), standing in for a
    // multi-GB hash/copy. `std::thread::sleep` on the blocking pool keeps it off the runtime,
    // exactly like the real hash loop.
    let task = tokio::task::spawn_blocking(|| {
        std::thread::sleep(Duration::from_millis(5_400));
        Ok::<(), WorkerError>(())
    });

    let started = std::time::Instant::now();
    heartbeat_while_blocking(&api, &settings, "job-1", "test blocking pass", task)
        .await
        .expect("the bounded task's Ok result is returned once it finishes");

    assert!(
        started.elapsed() >= Duration::from_millis(5_300),
        "the wrapper must await the WHOLE blocking pass, not return early"
    );
    assert!(
        beats.load(Ordering::SeqCst) >= 1,
        "at least one heartbeat must fire while a >interval pass runs (got {})",
        beats.load(Ordering::SeqCst)
    );
}

/// A resumed multi-shard download verifies each already-present shard with its own
/// `heartbeat_while_blocking` call, back to back. Each shard of a Wan2.2 14B snapshot hashed in ~3s,
/// under the 5-15s heartbeat interval; when every call restarted its own clock and skipped the
/// immediate tick, none of them ever fired, so the job posted "Verifying ... integrity" progress
/// every 3s while sending no heartbeat, and the stale sweep interrupted it exactly 90s after its
/// claim (job_85aafcb0..., 4 attempts). The cadence must carry across calls: a run of sub-interval
/// tasks that together outlast one interval has to heartbeat.
#[tokio::test]
async fn heartbeat_while_blocking_keeps_cadence_across_back_to_back_short_tasks() {
    let (base_url, beats) = spawn_heartbeat_counting_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.heartbeat_seconds = 5; // progress_report_interval floor
    // The last-sent clock is process-wide per worker id; keep this test's clock its own.
    settings.worker_id = "worker-back-to-back-verify".to_owned();
    let api = ApiClient::new(&settings);

    // The worker's own heartbeat (claim / last progress tick) starts the cadence.
    crate::heartbeat(
        &api,
        &settings,
        sceneworks_core::contracts::WorkerStatus::Busy,
        Some("job-1"),
    )
        .await
        .expect("seed heartbeat posts");
    let seeded = beats.load(Ordering::SeqCst);

    // Five ~1.3s shard hashes: each is well under the 5s interval, together ~6.5s.
    for _ in 0..5 {
        let task = tokio::task::spawn_blocking(|| {
            std::thread::sleep(Duration::from_millis(1_300));
            Ok::<(), WorkerError>(())
        });
        heartbeat_while_blocking(&api, &settings, "job-1", "test shard verify", task)
            .await
            .expect("each shard verify returns its Ok result");
    }

    assert!(
        beats.load(Ordering::SeqCst) > seeded,
        "a run of sub-interval verifies outlasting one interval must heartbeat (got {} after the \
         seed's {seeded})",
        beats.load(Ordering::SeqCst)
    );
}

/// A managed model import's staging copy is one checkpoint-sized await with no progress of its own.
/// Run under `with_job_heartbeat`, a region that outlasts one heartbeat interval must still beat:
/// the H3 terminal campaign's ~2 minute copy was swept to `interrupted` without it.
#[tokio::test]
async fn with_job_heartbeat_keeps_worker_live_through_a_long_staging_copy() {
    let (base_url, beats) = spawn_heartbeat_counting_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.heartbeat_seconds = 5; // progress_report_interval floor
    let api = ApiClient::new(&settings);

    // The region outlasts the interval by running until the stub has counted a beat,
    // rather than sleeping a fixed 5.4 s against the 5 s interval: under full-suite
    // load the first beat's HTTP round trip can land after a fixed deadline. The bound
    // turns a missing heartbeat into a failure instead of a hang.
    let region_beats = beats.clone();
    let copied = with_job_heartbeat(&api, &settings, "job-1", async move {
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while region_beats.load(Ordering::SeqCst) == 0 {
            if std::time::Instant::now() >= deadline {
                return Err(WorkerError::Engine(
                    "no heartbeat fired within 60 s while the region ran".into(),
                ));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok::<_, WorkerError>("staged")
    })
    .await
    .expect("a heartbeat fires while a >interval region runs");

    assert_eq!(copied, "staged");
    assert!(beats.load(Ordering::SeqCst) >= 1);
}

/// A terminal commit the API is slow to acknowledge must not silence the worker. The API promotes
/// and indexes a job's assets before it answers, and redelivery retries up to five 30s timeouts;
/// with no heartbeat meanwhile the 90s stale sweep marked both GPU workers offline mid-commit, and
/// the stranded-candle sweep then failed every queued edit with `candle_unavailable`. The stub
/// holds the terminal POST open until it has counted a heartbeat, so the commit only returns a
/// heartbeat-observed answer when one fired while it waited.
#[tokio::test]
async fn terminal_commit_keeps_worker_live_while_the_api_is_slow_to_answer() {
    use std::sync::atomic::AtomicUsize;
    type Beats = Arc<AtomicUsize>;
    async fn heartbeat_route(
        State(beats): State<Beats>,
        axum::extract::Path(worker_id): axum::extract::Path<String>,
    ) -> Response {
        beats.fetch_add(1, Ordering::SeqCst);
        Json(worker_snapshot_json(&worker_id)).into_response()
    }
    async fn progress_route(State(beats): State<Beats>) -> Response {
        // Bounded so a missing heartbeat fails the test instead of hanging it.
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while beats.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let mut snapshot = serde_json::to_value(placeholder_job_snapshot()).unwrap();
        snapshot["status"] = json!("completed");
        snapshot["message"] = json!(format!("beats={}", beats.load(Ordering::SeqCst)));
        Json(snapshot).into_response()
    }
    let beats: Beats = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route(
            "/api/v1/workers/:worker_id/heartbeat",
            post(heartbeat_route),
        )
        .route("/api/v1/jobs/:job_id/progress", post(progress_route))
        .with_state(beats.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    let base_url = format!("http://{address}");
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.heartbeat_seconds = 5; // progress_report_interval floor
    settings.worker_id = "worker-slow-terminal-commit".to_owned();
    let api = ApiClient::new(&settings);

    let payload = crate::progress::progress_payload(
        sceneworks_core::contracts::JobStatus::Completed,
        sceneworks_core::contracts::ProgressStage::Completed,
        1.0,
        "Done",
        None,
        None,
        None,
    );
    let committed = crate::progress::with_job_settings(
        settings.clone(),
        crate::progress::update_job_terminal_with_redelivery(&api, "job-1", payload),
    )
    .await
    .expect("the terminal commit is acknowledged");

    assert_ne!(
        committed.message, "beats=0",
        "a heartbeat must fire while the API holds the terminal commit open"
    );
    assert!(beats.load(Ordering::SeqCst) >= 1);
}

/// F-005/F-035: arbitrary lane events, the independent progress cadence, and heartbeat cadence
/// share one supervisor. A completed producer's buffered events are drained before returning.
#[tokio::test]
async fn stream_supervisor_drains_events_and_preserves_both_timers() {
    let (base, beats) = spawn_heartbeat_counting_stub().await;
    let mut settings = test_settings(base.clone(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);
    let cancel = gen_core::CancelFlag::new();
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let (release, ready) = tokio::sync::oneshot::channel();
    let mut release = Some(release);
    let task = crate::load_progress::spawn(async move {
        ready.await.expect("timers observed");
        tx.send("first").await.expect("first event");
        tx.send("last").await.expect("last event");
        42
    });
    let mut supervisor = crate::StreamSupervisor::new(
        cancel.clone(), task, Duration::from_millis(5), Some(Duration::from_millis(3)),
    );
    let mut events = Vec::new();
    let mut progress_ticks = 0;
    loop {
        match supervisor.next(&api, &settings, "job-1", Some(&mut rx)).await.expect("supervised event") {
            crate::StreamSignal::Event(event) => events.push(event),
            crate::StreamSignal::ProgressTick => {
                progress_ticks += 1;
                if beats.load(Ordering::SeqCst) > 0 {
                    if let Some(release) = release.take() {
                        release.send(()).expect("release task");
                    }
                }
            }
            crate::StreamSignal::CancelRequested => panic!("control run canceled"),
            crate::StreamSignal::Finished => break,
        }
    }
    let (canceled, output) = supervisor.finish_stream(Ok(()), &mut rx).await.expect("finish");
    assert!(!canceled);
    assert!(!cancel.is_cancelled());
    assert_eq!(output.expect("task joined"), 42);
    assert_eq!(events, ["first", "last"]);
    assert!(progress_ticks > 0);
    assert!(beats.load(Ordering::SeqCst) > 0);
}

/// A cancellation acknowledgment is only safe after the producer has stopped. This fake native
/// task deliberately takes time to wind down after seeing its flag; no model work executes.
#[tokio::test]
async fn stream_supervisor_joins_before_cancel_acknowledgment() {
    let (base, posts) = spawn_no_user_cancel_capture_stub().await;
    let mut settings = test_settings(base.clone(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);
    let cancel = gen_core::CancelFlag::new();
    let task_cancel = cancel.clone();
    let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let task_stopped = stopped.clone();
    let (release, ready) = std::sync::mpsc::channel();
    let task = crate::load_progress::spawn_blocking(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !task_cancel.is_cancelled() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(task_cancel.is_cancelled(), "supervisor must cancel producer");
        ready.recv_timeout(Duration::from_secs(5)).expect("release canceled task");
        task_stopped.store(true, Ordering::SeqCst);
    });
    let shutdown = gen_core::CancelFlag::new();
    shutdown.cancel();
    let mut supervisor = crate::StreamSupervisor::new(cancel, task, Duration::from_millis(5), None);
    crate::with_shutdown_flag(shutdown, async {
        assert!(super::progress::shutdown_requested(), "shutdown scope is active");
        loop {
            match tokio::time::timeout(Duration::from_secs(5), supervisor.next::<()>(&api, &settings, "job-1", None)).await.expect("timely signal").expect("signal") {
                crate::StreamSignal::CancelRequested => {
                    assert!(!stopped.load(Ordering::SeqCst));
                    release.send(()).expect("release task");
                    assert!(posts.lock().expect("posts").is_empty());
                }
                crate::StreamSignal::Finished => break,
                _ => {}
            }
        }
    }).await;
    let (canceled, result) = supervisor.finish(Ok(())).await.expect("finish");
    result.expect("task joined");
    assert!(canceled);
    assert!(stopped.load(Ordering::SeqCst));
    super::mark_job_canceled(&api, "job-1", "test canceled").await.expect("terminal acknowledgment");
    assert_eq!(posts.lock().expect("posts")[0]["status"], "canceled");
}

/// An API failure must cancel and join a producer that may be blocked on a full progress channel.
#[tokio::test]
async fn stream_supervisor_error_closes_channel_and_joins_producer() {
    let base = spawn_failing_heartbeat_stub().await;
    let mut settings = test_settings(base.clone(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);
    let cancel = gen_core::CancelFlag::new();
    let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let task_stopped = stopped.clone();
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let task = crate::load_progress::spawn_blocking(move || {
        while tx.blocking_send(1).is_ok() {}
        task_stopped.store(true, Ordering::SeqCst);
    });
    let mut supervisor = crate::StreamSupervisor::new(cancel.clone(), task, Duration::from_millis(1), None);
    let handling = async {
        loop {
            if matches!(supervisor.next(&api, &settings, "job-1", Some(&mut rx)).await?, crate::StreamSignal::Finished) {
                break;
            }
        }
        Ok(())
    }.await;
    assert!(handling.is_err());
    assert!(supervisor.finish_stream(handling, &mut rx).await.is_err());
    assert!(cancel.is_cancelled());
    assert!(stopped.load(Ordering::SeqCst));
}

/// The generic task-only driver preserves the established sc-22999 completed-result policy even
/// when an HTTP heartbeat/cancel read races the native task's completion.
#[tokio::test]
async fn stream_supervisor_keeps_result_completed_during_cancel_poll() {
    let state = FinishingHeartbeatStub {
        release: Default::default(),
        progress: Default::default(),
    };
    let base = spawn_finishing_heartbeat_stub(state.clone()).await;
    let mut settings = test_settings(base.clone(), None);
    settings.api_url = base;
    let api = ApiClient::new(&settings);
    let (release, ready) = std::sync::mpsc::channel();
    let task = crate::load_progress::spawn_blocking(move || {
        ready.recv_timeout(Duration::from_secs(5)).expect("heartbeat releases producer");
        7
    });
    *state.release.lock().expect("release") = Some((release, task.abort_handle()));
    let cancel = gen_core::CancelFlag::new();
    let (canceled, result) = crate::StreamSupervisor::new(cancel.clone(), task, Duration::from_millis(5), None)
        .wait(&api, &settings, "job-1").await.expect("supervised completion");
    assert!(!canceled);
    assert!(!cancel.is_cancelled());
    assert_eq!(result.expect("task joined"), 7);
    assert!(state.progress.lock().expect("progress").is_empty());
}

/// A restarted API refuses a keyed heartbeat that omits claims with
/// `PORTABLE_SOURCE_CLAIMS_REQUIRED_CODE`. The worker must republish its WHOLE current claim vector
/// in the same heartbeat (an empty one included, and even though it already acknowledged that
/// inventory generation) rather than surfacing an error or waiting for the inventory to change.
#[tokio::test]
async fn heartbeat_republishes_the_full_inventory_when_the_api_requires_it() {
    use sceneworks_core::model_artifacts::portable_binding::PORTABLE_SOURCE_CLAIMS_REQUIRED_CODE;
    type Bodies = std::sync::Arc<std::sync::Mutex<Vec<Value>>>;
    async fn heartbeat_route(State(bodies): State<Bodies>, Json(body): Json<Value>) -> Response {
        let first = {
            let mut bodies = bodies.lock().unwrap();
            bodies.push(body);
            bodies.len() == 1
        };
        if first {
            (
                AxumStatusCode::CONFLICT,
                Json(json!({
                    "detail": "Worker source claims must be republished to this API process",
                    "code": PORTABLE_SOURCE_CLAIMS_REQUIRED_CODE
                })),
            )
                .into_response()
        } else {
            Json(worker_snapshot_json("republish-worker")).into_response()
        }
    }
    let bodies: Bodies = Default::default();
    let app = Router::new()
        .route(
            "/api/v1/workers/:worker_id/heartbeat",
            post(heartbeat_route),
        )
        .with_state(bodies.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    let base_url = format!("http://{address}");
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.worker_id = "republish-worker".to_owned();
    let api = ApiClient::new(&settings);
    // The worker already published and acknowledged its current inventory generation.
    let (generation, _) =
        crate::portable_source_claims::inventory_claims_for_republication(&settings.worker_id);
    crate::portable_source_claims::mark_inventory_published(&settings.worker_id, generation);

    crate::heartbeat(&api, &settings, sceneworks_core::contracts::WorkerStatus::Idle, None)
        .await
        .expect("the heartbeat succeeds after republishing");

    let bodies = bodies.lock().unwrap();
    assert_eq!(bodies.len(), 2, "one refusal, one republication: {bodies:?}");
    assert!(
        bodies[0]
            .get("portableSourceClaims")
            .is_none_or(Value::is_null),
        "the acknowledged generation is not resent unprompted: {}",
        bodies[0]
    );
    assert!(
        bodies[1]["portableSourceClaims"].is_array(),
        "the republication carries the whole claim vector: {}",
        bodies[1]
    );
}
