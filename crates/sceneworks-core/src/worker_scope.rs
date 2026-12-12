//! Shared worker entry-thread sizing and utility-scope predicates.
//!
//! Pure constants and string predicates shared between `sceneworks-rust-api` (both API-only and
//! desktop worker-embedded profiles) and `sceneworks-worker`.

/// Stack size for the worker entry thread and the API Tokio runtime threads that may poll the
/// in-process utility dispatch future.
pub const WORKER_ENTRY_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Canonical name of the worker entry thread.
pub const WORKER_ENTRY_THREAD_NAME: &str = "sceneworks-worker-entry";

/// Preserve the existing trim/"0" parser and all legacy truthy values. The one
/// explicit preparation scope is narrower, never a way to enable GPU work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UtilityJobScope {
    Disabled,
    All,
    ModelDownload,
}

pub fn utility_job_scope(value: Option<&str>) -> UtilityJobScope {
    match value.map(str::trim) {
        Some("0") => UtilityJobScope::Disabled,
        Some("model_download") => UtilityJobScope::ModelDownload,
        _ => UtilityJobScope::All,
    }
}

/// Settings and the API's in-process override already trim/default the id. Keep
/// the exact CPU identity used by discovery and utilization (not case-folding).
pub fn is_cpu_worker(gpu_id: &str) -> bool {
    gpu_id == "cpu"
}

/// The API can admit a private image job during worker startup as long as its configured
/// in-process loop will register this capability. Remote and download-only pools cannot.
pub fn api_utility_supports_image_analysis(gpu_id: &str, utility_scope: Option<&str>) -> bool {
    is_cpu_worker(gpu_id) && utility_job_scope(utility_scope) == UtilityJobScope::All
}
