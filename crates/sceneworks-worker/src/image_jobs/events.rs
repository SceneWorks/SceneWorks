//! Compatibility facade routing image generation streams onto the shared `StreamSupervisor`-backed
//! consumer in [`crate::generation_lane::consumer`] (`SW-7057` / `LANE-4`).

use super::memory::AutoTierStreamingDisclosure;
#[cfg(test)]
use super::prompt_upsampling;
use super::stream::GenEvent;
use super::CancelFlag;
use super::ImagePlan;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::Settings;
use crate::Value;
#[cfg(test)]
use crate::WorkerError;
use crate::WorkerResult;
#[cfg(test)]
use serde_json::json;

#[cfg(test)]
pub(super) use crate::generation_lane::consumer::encode_preview_data_url;
#[cfg(test)]
pub(super) use crate::generation_lane::consumer::{
    consumer_failure_after_join, record_prompt_enhancement_report, PromptEnhancementReports,
};

#[cfg(test)]
pub(super) fn take_prompt_enhancement_fact(
    reports: &mut PromptEnhancementReports,
    index: usize,
    model: &str,
) -> WorkerResult<Value> {
    let (expected_prompt, report) = reports.remove(&index).ok_or_else(|| {
        WorkerError::Engine(format!(
            "provider emitted no prompt-enhancement report for image {index}"
        ))
    })?;
    prompt_upsampling::prompt_enhancement_fact_for_model(report, &expected_prompt, model)
}

/// Latest per-step preview frame for the in-flight image (epic 16624, sc-16904).
#[cfg(test)]
pub(super) struct PreviewSlot {
    pub(super) index: usize,
    pub(super) current: u32,
    pub(super) total: u32,
    pub(super) data_url: String,
}

/// [`slim_step_result`] plus the current preview frame, when one is live.
#[cfg(test)]
pub(super) fn slim_step_result_with_preview(
    plan: &ImagePlan,
    preview: Option<&PreviewSlot>,
) -> JsonObject {
    let mut result = crate::image_jobs::slim_step_result(plan);
    if let Some(slot) = preview {
        result.insert(
            "previewFrame".to_owned(),
            json!({
                "imageIndex": slot.index,
                "current": slot.current,
                "total": slot.total,
                "dataUrl": slot.data_url,
            }),
        );
    }
    result
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn consume_gen_events(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    adapter_label: &str,
    raw_settings: &JsonObject,
    total: usize,
    rx: tokio::sync::mpsc::Receiver<GenEvent>,
    cancel: CancelFlag,
    blocking: tokio::task::JoinHandle<WorkerResult<()>>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    consume_gen_events_with_disclosure(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter_label,
        raw_settings,
        None,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn consume_gen_events_with_disclosure(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    adapter_label: &str,
    raw_settings: &JsonObject,
    auto_tier_streaming: Option<&AutoTierStreamingDisclosure>,
    total: usize,
    rx: tokio::sync::mpsc::Receiver<GenEvent>,
    cancel: CancelFlag,
    blocking: tokio::task::JoinHandle<WorkerResult<()>>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    crate::generation_lane::image_adapter::consume_image_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter_label,
        raw_settings,
        auto_tier_streaming,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

#[cfg(all(test, native_lane))]
mod tests {
    use super::super::ImageRequest;
    use super::*;
    use crate::Duration;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn bounded_join_uses_only_a_fault_latched_during_this_consumer() {
        let recovery = crate::mlx_worker_recovery::MlxWorkerRecovery::new();
        let before = recovery.process_fault_detail();
        recovery.observe_process_fault("owner device lost");
        let error = consumer_failure_after_join(
            WorkerError::Engine("progress post failed".into()),
            None,
            before.as_deref(),
            &recovery,
        );
        assert!(
            matches!(error, WorkerError::ProcessPoisoned(ref detail) if detail == "owner device lost")
        );

        let before = recovery.process_fault_detail();
        let error = consumer_failure_after_join(
            WorkerError::Engine("unrelated progress post failed".into()),
            None,
            before.as_deref(),
            &recovery,
        );
        assert!(
            matches!(error, WorkerError::Engine(ref detail) if detail == "unrelated progress post failed")
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn process_fault_after_progress_post_failure_survives_bounded_teardown() {
        use axum::extract::{Path as AxumPath, State};
        use axum::http::StatusCode;
        use axum::Json;

        async fn job_route(AxumPath(id): AxumPath<String>) -> Json<Value> {
            Json(crate::tests::job_snapshot_json(&id, false))
        }
        async fn progress_route(State(posts): State<Arc<AtomicUsize>>) -> StatusCode {
            posts.fetch_add(1, Ordering::SeqCst);
            StatusCode::SERVICE_UNAVAILABLE
        }
        async fn heartbeat_route(AxumPath(id): AxumPath<String>) -> Json<Value> {
            Json(crate::tests::worker_snapshot_json(&id))
        }

        let posts = Arc::new(AtomicUsize::new(0));
        let app = crate::test_api_stub::job_progress_heartbeat_routes(
            job_route,
            progress_route,
            heartbeat_route,
        )
        .with_state(posts.clone());
        let url = crate::test_api_stub::serve(app).await;
        let mut settings = crate::tests::test_settings(url.clone(), None);
        settings.api_url = url;
        let api = ApiClient::new(&settings);
        let job: JobSnapshot =
            serde_json::from_value(crate::tests::job_snapshot_json("job-1", false)).unwrap();
        let request = ImageRequest::from_payload(
            serde_json::json!({
                "projectId": "p", "model": "flux_schnell", "mode": "text_to_image",
                "prompt": "a fox", "count": 1
            })
            .as_object()
            .unwrap(),
        );
        let plan = ImagePlan::with_count(&request, 1, None);
        let dir = tempfile::tempdir().unwrap();
        let cancel = CancelFlag::new();
        let producer_cancel = cancel.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let blocking = crate::load_progress::spawn(async move {
            tx.send(GenEvent::Step {
                index: 0,
                current: 1,
                total: 2,
            })
            .await
            .unwrap();
            while !producer_cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            Err(WorkerError::ProcessPoisoned("owner device lost".into()))
        });
        let mut assets = Vec::new();
        let result = tokio::time::timeout(
            Duration::from_secs(8),
            consume_gen_events(
                &api,
                &settings,
                &job,
                &plan,
                dir.path(),
                "mlx",
                "flux1",
                &request.advanced,
                1,
                rx,
                cancel.clone(),
                blocking,
                &mut assets,
            ),
        )
        .await
        .expect("the failing progress write and task teardown complete");
        assert_eq!(posts.load(Ordering::SeqCst), 1);
        assert!(cancel.is_cancelled(), "teardown canceled the backend task");
        assert!(
            matches!(&result, Err(WorkerError::ProcessPoisoned(detail)) if detail == "owner device lost"),
            "{result:?}"
        );
        assert!(assets.is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn process_fault_after_cancel_reaches_terminal_failure_reconciliation() {
        let dir = tempfile::tempdir().unwrap();
        let request = ImageRequest::from_payload(
            serde_json::json!({
                "projectId": "p", "model": "flux_schnell", "mode": "text_to_image",
                "prompt": "a fox", "count": 1
            })
            .as_object()
            .unwrap(),
        );
        let plan = ImagePlan::with_count(&request, 1, None);
        let (url, posts) = crate::tests::spawn_analysis_cancel_stub().await;
        let mut settings = crate::tests::test_settings(url.clone(), None);
        settings.api_url = url;
        let api = ApiClient::new(&settings);
        let job: JobSnapshot =
            serde_json::from_value(crate::tests::job_snapshot_json("job-1", false)).unwrap();
        let cancel = CancelFlag::new();
        let producer_cancel = cancel.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let blocking = crate::load_progress::spawn(async move {
            while !producer_cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            drop(tx);
            Err(WorkerError::ProcessPoisoned("owner device lost".into()))
        });
        let mut assets = Vec::new();
        let result = tokio::time::timeout(
            Duration::from_secs(8),
            consume_gen_events(
                &api,
                &settings,
                &job,
                &plan,
                dir.path(),
                "mlx",
                "flux1",
                &request.advanced,
                1,
                rx,
                cancel.clone(),
                blocking,
                &mut assets,
            ),
        )
        .await
        .expect("cancel poll completes");
        assert!(cancel.is_cancelled(), "the user cancellation was observed");
        assert!(
            matches!(&result, Err(WorkerError::ProcessPoisoned(detail)) if detail == "owner device lost"),
            "{result:?}"
        );
        assert!(assets.is_empty());
        let posts = posts.lock().unwrap();
        assert!(
            posts
                .iter()
                .any(|post| post["message"] == "Cancelling — finishing the current image…"),
            "the cancel acknowledgement must precede the fault"
        );
        assert!(
            !posts.iter().any(|post| post["status"] == "canceled"),
            "the supervisor must own the fatal terminal write"
        );
    }
}
