//! Process-lifecycle surface of the rust-api crate: the `Settings` config
//! struct, the shared `AppState` handed to every axum handler, and the two
//! binary entrypoints (`run` for the HTTP API, `run_worker` for the standalone
//! GPU-worker mode).
//!
//! Extracted from the crate-root grab-bag (sc-9736, the deferred remainder of
//! sc-8890 / F-088). Behavior-preserving: `lib.rs` re-exports these four items
//! (`pub use server::{run, run_worker, AppState, Settings}`) so every external
//! reference — `main.rs`, the handler modules'
//! `use super::*`, and `tests.rs`'s `use super::{Settings, ...}` — keeps
//! resolving unchanged. The startup helpers (`create_app`,
//! `spawn_inprocess_utility_worker`, `shutdown_signal`, `should_warn_open_bind`,
//! `open_bind_override_enabled`, `parent_death`, `parent_pid_to_watch`,
//! `env_string`, `env_path_or`) and the config constants stay in `lib.rs`; this
//! module reaches them through `crate::`.

use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::{Json, Router};
use parking_lot::Mutex;
use serde_json::json;
use tokio::sync::{Mutex as AsyncMutex, Semaphore};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use sceneworks_core::jobs_store::JobsStore;
use sceneworks_core::project_store::ProjectStore;

use crate::auth::{cors_layer, AuthThrottle};
use crate::catalog_scan_supervisor::CatalogScanSupervisor;
use crate::events::EventHub;
use crate::external_base_models::ExternalBaseModelCache;
use crate::external_loras::ExternalLoraCache;
use crate::film_harness::FilmControllerShutdown;
use crate::manifest::ManifestCache;
use crate::models::{ModelCatalogCache, ModelSizeCache};
use crate::startup::{
    StartupCriticality, StartupMaintenance, StartupPhaseTimer, BACKGROUND_MAINTENANCE_TIMEOUT,
};
use crate::tickets::TicketStore;
use crate::{
    create_app_with_pending_startup_maintenance_with_shutdowns, env_path_or, env_string,
    open_bind_override_enabled, seed_mode_for_config_dir, should_warn_open_bind, shutdown_signal,
    DEFAULT_API_HOST, DEFAULT_CORS_ORIGINS,
};
#[cfg(feature = "worker")]
use crate::{parent_death, parent_pid_to_watch, spawn_inprocess_utility_worker};

#[derive(Clone)]
pub struct Settings {
    pub app_version: String,
    pub host: String,
    pub port: u16,
    pub data_dir: PathBuf,
    /// Finite, disabled-by-default app-owned resolved-model cache policy shared with workers.
    pub resolved_cache: sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy,
    pub config_dir: PathBuf,
    /// Directory holding the `credentials.json` store (sc-16540). Resolved by
    /// [`sceneworks_core::credentials::credentials_dir`] and deliberately independent
    /// of `config_dir`, which is pointed at the repo checkout in dev — see that
    /// function for the precedence and why a plaintext token must not live there.
    pub credentials_dir: PathBuf,
    pub access_token: String,
    pub cors_origins: Vec<String>,
    pub worker_timeout_seconds: u64,
    pub jobs_db_path: PathBuf,
    /// Terminal job history retention. Zero preserves all history.
    pub jobs_retention_days: u32,
    pub run_utility_inprocess: bool,
    /// Epic 3482 — macOS "MLX-required" mode. When set (the desktop sets it on macOS,
    /// where it spawns the in-process `mlx` worker), any non-MLX GPU descriptor never claims an
    /// MLX-eligible job: it defers unconditionally to the `mlx` worker, and a job no live
    /// `mlx` worker takes within the grace window fails terminal with `mlx_unavailable`
    /// instead of remaining queued indefinitely (sc-3483). Absent on Windows/Linux/Docker
    /// (no `mlx` worker). Ships default OFF (observe); the
    /// final cutover (sc-3492) flips it on for the packaged Mac build.
    pub mlx_required: bool,
    /// Epic 3482 / sc-3484 — when MLX-required, what to do with a job the Rust/MLX flow can't
    /// run (`mac_rust_supported` returns `Err`). **false = warn-only** (default): log a
    /// structured `mlx_unsupported` gap event at claim time but still run the job on the
    /// normal capability routing; without a capable native worker the job remains queued. Flipping
    /// `mlx_required` on for observation materializes the gap list. **true = enforce**: fail the job terminal with
    /// `mlx_unsupported`. Read from `SCENEWORKS_MLX_UNSUPPORTED_MODE` (`enforce` vs anything
    /// else). Irrelevant unless `mlx_required`.
    pub mlx_enforce_unsupported: bool,
    /// Epic 5483 (sc-5502) — the off-Mac (Windows/Linux/Docker) twin of `mlx_required`. When set,
    /// the candle (CUDA) worker is the only GPU backend: a candle-eligible job no live candle
    /// worker takes within the grace window fails terminal with `candle_unavailable` instead of
    /// waiting forever, and (under `candle_enforce_unsupported`) a job the candle/CUDA flow can't
    /// serve (`candle_supported` returns `Err`) fails with `candle_unsupported` instead of remaining
    /// queued without a capable native worker. Ships default OFF; flip it on per-deployment when
    /// terminal gap reporting is desired. Read from
    /// `SCENEWORKS_CANDLE_REQUIRED`. Absent on macOS (the `mlx_required` path governs there).
    pub candle_required: bool,
    /// Epic 5483 (sc-5502) — the candle twin of `mlx_enforce_unsupported`. **false = warn-only**
    /// (default): log a structured `candle_unsupported` gap event if an unsupported job is claimed;
    /// otherwise normal capability routing leaves it queued. Flipping `candle_required` on for
    /// observation materializes the off-Mac gap list. **true = enforce**: fail the
    /// job terminal with `candle_unsupported`. Read from `SCENEWORKS_CANDLE_UNSUPPORTED_MODE`
    /// (`enforce` vs anything else). Irrelevant unless `candle_required`.
    pub candle_enforce_unsupported: bool,
    /// Epic 4484 — trust loopback peers to bypass the access token. When LAN remote
    /// access binds `0.0.0.0` with the password as `access_token`, the embedded desktop
    /// UI and the local GPU worker(s) still reach the API over loopback with no password;
    /// trusting `127.0.0.1`/`::1` peers keeps local use password-free while LAN callers
    /// (other source IPs) stay gated. The desktop sets `SCENEWORKS_TRUST_LOOPBACK`;
    /// Docker/server never does, so a reverse-proxied deployment stays fail-closed.
    pub trust_loopback: bool,
    /// sc-19570 — the API host's OS (`std::env::consts::OS` in production), threaded through
    /// `Settings` rather than read at each use site so the OFF-MAC branch of the per-mode
    /// reachability sweep can be exercised on a Mac. macOS structurally cannot detect that class of
    /// defect by running on itself: the sweep fails only what no Windows/Linux lane will claim, and
    /// on a Mac that branch never executes, so an untestable `std::env::consts::OS` call inside
    /// `JobsStore::fail_platform_unreachable_jobs`'s callers would ship a guard whose only proof is
    /// its own doc comment.
    ///
    /// It decides a job's EXECUTION outcome, never an HTTP status code: `POST /api/v1/video/jobs`
    /// answers `201` for the same body on every platform, and this field only determines whether
    /// the job it creates is `queued` or terminal `failed`. A read of this field that changes a
    /// response code is a bug — that shape was ruled out.
    ///
    /// Values are the `std::env::consts::OS` vocabulary (`"macos"` / `"windows"` / `"linux"`).
    pub host_os: String,
    /// Epic 10231 (sc-10233) — base URL the embedded MCP server's thin API client
    /// uses to call back into this API's `/api/v1/*` routes (the MCP tools are a
    /// thin HTTP client over the existing surface, mirroring the Rust worker — no
    /// direct engine/DB path). Read from `SCENEWORKS_API_URL` (the same variable
    /// the worker uses); defaults to loopback on this API's own port. The client
    /// sends `access_token` as `X-SceneWorks-Token`, so the self-calls pass the
    /// access-control gate whether or not loopback trust is enabled.
    pub mcp_api_url: String,
    /// Epic 10231 (sc-10277) — poll cadence for the MCP blocking job tools
    /// (`generate_image`): how often they re-poll `GET /api/v1/jobs/:id` while
    /// waiting for a terminal status. Read from `SCENEWORKS_MCP_JOB_POLL_INTERVAL`
    /// (whole seconds); defaults to the `JobWaitConfig` default. Clamped non-zero
    /// at the mount point.
    pub mcp_job_poll_interval: Duration,
    /// Epic 10231 (sc-10277) — overall deadline for the MCP blocking job tools:
    /// after this long without a terminal status the tool returns a clear timeout
    /// error (the job itself is NOT canceled). Read from
    /// `SCENEWORKS_MCP_JOB_TIMEOUT` (whole seconds); defaults to the
    /// `JobWaitConfig` default (30 min). Clamped to ≥ the poll interval.
    pub mcp_job_timeout: Duration,
    /// Epic 10451 (sc-10452) — operator-configured directories outside the app data dir
    /// that hold model weights the user already has, typically a ComfyUI `models/` tree.
    /// The API scans each root's `loras/` subdirectory to surface those adapters in the
    /// LoRA catalog (read in place, never copied); the worker holds the same list and
    /// admits it in its adapter-path confinement. Read from
    /// `SCENEWORKS_EXTERNAL_MODEL_ROOTS`; empty (feature off) by default and always empty
    /// on macOS — see `sceneworks_core::external_roots`.
    pub external_model_roots: Vec<PathBuf>,
    /// Additional allowed HTTP authorities for API and MCP, read from
    /// SCENEWORKS_MCP_ALLOWED_HOSTS. Loopback and concrete bind addresses always
    /// remain allowed; wildcard listeners also enumerate interface addresses.
    /// Configure proxy/LAN hostnames here. An empty override never disables checks.
    pub mcp_allowed_hosts_extra: Vec<String>,
    /// How long a job-creating request waits for its model-file verification before it creates the
    /// job in `pending_verification` and finishes verifying in the background (SW-7527).
    pub model_verification_inline_wait: Duration,
}

/// The default [`Settings::model_verification_inline_wait`]: verified records answer in well
/// under a second, so only a first hash of large weights waits this long before going to the
/// background.
pub const DEFAULT_MODEL_VERIFICATION_INLINE_WAIT: Duration = Duration::from_secs(10);

const API_CONNECTION_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServerDrainOutcome {
    Drained,
    Forced,
}

/// Axum's graceful shutdown stops accepting new connections but deliberately waits without a
/// deadline for every existing connection. Browser `EventSource` connections are long lived, and
/// a buggy or third-party streaming response must not hold the API process past the desktop
/// helper's termination window. App-owned streams receive the cancellation token as well; this
/// deadline is the fail-closed backstop for any connection that does not cooperate.
async fn bounded_server_drain<F>(
    server: F,
    shutdown: CancellationToken,
    timeout: Duration,
) -> Result<ServerDrainOutcome, std::io::Error>
where
    F: Future<Output = Result<(), std::io::Error>>,
{
    tokio::pin!(server);
    tokio::select! {
        result = &mut server => result.map(|()| ServerDrainOutcome::Drained),
        () = shutdown.cancelled() => {
            match tokio::time::timeout(timeout, &mut server).await {
                Ok(result) => result.map(|()| ServerDrainOutcome::Drained),
                Err(_) => {
                    tracing::warn!(
                        event = "api_connection_drain_forced",
                        timeout_ms = timeout.as_millis(),
                        "API connection drain exceeded its deadline; dropping remaining connections"
                    );
                    Ok(ServerDrainOutcome::Forced)
                }
            }
        }
    }
}

/// A redacting view prevents accidental secret formatting without changing the
/// public settings construction contract used by API embedders.
struct RedactedSecret<'a>(&'a str);
impl std::fmt::Debug for RedactedSecret<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let _ = self.0;
        f.write_str("[REDACTED]")
    }
}
impl std::fmt::Debug for Settings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Settings")
            .field("app_version", &self.app_version)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("data_dir", &self.data_dir)
            .field("resolved_cache", &self.resolved_cache)
            .field("config_dir", &self.config_dir)
            .field("credentials_dir", &self.credentials_dir)
            .field("access_token", &RedactedSecret(&self.access_token))
            .field("cors_origins", &self.cors_origins)
            .field("worker_timeout_seconds", &self.worker_timeout_seconds)
            .field("jobs_db_path", &self.jobs_db_path)
            .field("jobs_retention_days", &self.jobs_retention_days)
            .field("run_utility_inprocess", &self.run_utility_inprocess)
            .field("mlx_required", &self.mlx_required)
            .field("mlx_enforce_unsupported", &self.mlx_enforce_unsupported)
            .field("candle_required", &self.candle_required)
            .field(
                "candle_enforce_unsupported",
                &self.candle_enforce_unsupported,
            )
            .field("trust_loopback", &self.trust_loopback)
            .field("host_os", &self.host_os)
            .field("mcp_api_url", &self.mcp_api_url)
            .field("mcp_job_poll_interval", &self.mcp_job_poll_interval)
            .field("mcp_job_timeout", &self.mcp_job_timeout)
            .field("external_model_roots", &self.external_model_roots)
            .field("mcp_allowed_hosts_extra", &self.mcp_allowed_hosts_extra)
            .field(
                "model_verification_inline_wait",
                &self.model_verification_inline_wait,
            )
            .finish()
    }
}

impl Settings {
    pub fn from_env() -> Result<Self, String> {
        let defaults = sceneworks_core::app_paths::AppPaths::platform_default();
        let data_dir = env_path_or("SCENEWORKS_DATA_DIR", &defaults.data_dir);
        let jobs_db_path = std::env::var("SCENEWORKS_JOBS_DB_PATH")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("cache").join("jobs.db"));
        let port = u16::try_from(sceneworks_core::env_util::env_u64_any(
            &["SCENEWORKS_API_PORT"],
            8000,
            false,
        )?)
        .map_err(|_| {
            tracing::warn!(
                event = "invalid_env",
                key = "SCENEWORKS_API_PORT",
                "port is out of range"
            );
            "SCENEWORKS_API_PORT must be in the range 0..=65535".to_owned()
        })?;
        let host = env_string("SCENEWORKS_API_HOST", DEFAULT_API_HOST);
        let config_dir = env_path_or("SCENEWORKS_CONFIG_DIR", &defaults.config_dir);
        let credentials_dir = sceneworks_core::credentials::credentials_dir(&config_dir);
        Ok(Self {
            app_version: env_string("SCENEWORKS_APP_VERSION", "0.2.0"),
            host: host.clone(),
            port,
            data_dir,
            resolved_cache:
                sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy::from_env_or_safe_default(),
            config_dir,
            credentials_dir,
            access_token: std::env::var("SCENEWORKS_ACCESS_TOKEN")
                .unwrap_or_default()
                .trim()
                .to_owned(),
            cors_origins: env_string("SCENEWORKS_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect(),
            worker_timeout_seconds: sceneworks_core::env_util::env_u64_any(&["SCENEWORKS_WORKER_TIMEOUT_SECONDS"], 90, false)?,
            jobs_db_path,
            jobs_retention_days: u32::try_from(sceneworks_core::env_util::env_u64_any(&["SCENEWORKS_JOBS_RETENTION_DAYS"], 90, true)?).map_err(|_| { tracing::warn!(event = "invalid_env", key = "SCENEWORKS_JOBS_RETENTION_DAYS", "retention is out of range"); "SCENEWORKS_JOBS_RETENTION_DAYS exceeds the supported range".to_owned() })?,
            run_utility_inprocess: sceneworks_core::env_util::env_flag("SCENEWORKS_RUN_UTILITY_INPROCESS", false),
            mlx_required: sceneworks_core::env_util::env_flag("SCENEWORKS_MLX_REQUIRED", false),
            mlx_enforce_unsupported: std::env::var("SCENEWORKS_MLX_UNSUPPORTED_MODE")
                .map(|value| value.trim().eq_ignore_ascii_case("enforce"))
                .unwrap_or(false),
            candle_required: sceneworks_core::env_util::env_flag("SCENEWORKS_CANDLE_REQUIRED", false),
            candle_enforce_unsupported: std::env::var("SCENEWORKS_CANDLE_UNSUPPORTED_MODE")
                .map(|value| value.trim().eq_ignore_ascii_case("enforce"))
                .unwrap_or(false),
            trust_loopback: sceneworks_core::env_util::env_flag("SCENEWORKS_TRUST_LOOPBACK", false),
            // Always the real host OS in production — never an env override. The field exists to
            // be substitutable in a test, not configurable in a deployment: a deployment that
            // could claim to be Windows would re-open the exact hang sc-19570 closes.
            host_os: std::env::consts::OS.to_owned(),
            // The MCP self-calls originate on this machine; derive a base URL that
            // resolves to an interface this API actually binds (sc-10260).
            // `SCENEWORKS_API_URL` still overrides for reverse-proxy/container setups.
            mcp_api_url: env_string("SCENEWORKS_API_URL", &default_mcp_api_url(&host, port)),
            // MCP blocking-job wait knobs (sc-10277); whole seconds, default from
            // JobWaitConfig. Invariants are enforced by JobWaitConfig::clamped at
            // the mount point, so an out-of-range value here can't misbehave.
            mcp_job_poll_interval: env_secs(
                "SCENEWORKS_MCP_JOB_POLL_INTERVAL",
                sceneworks_mcp::JobWaitConfig::default().poll_interval,
            )?,
            mcp_job_timeout: env_secs(
                "SCENEWORKS_MCP_JOB_TIMEOUT",
                sceneworks_mcp::JobWaitConfig::default().timeout,
            )?,
            external_model_roots: sceneworks_core::external_roots::external_model_roots_from_env(),
            // F-040: extra Host authorities for the /mcp DNS-rebinding allow-list.
            mcp_allowed_hosts_extra: env_string("SCENEWORKS_MCP_ALLOWED_HOSTS", "")
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect(),
            model_verification_inline_wait: DEFAULT_MODEL_VERIFICATION_INLINE_WAIT,
        })
    }

    pub fn projects_dir(&self) -> PathBuf {
        self.data_dir.join("projects")
    }
}

/// The self-call base URL the embedded MCP client uses when `SCENEWORKS_API_URL`
/// is unset (sc-10260). The MCP tools call back into THIS process's `/api/v1/*`,
/// so the URL must resolve to an interface this API is actually listening on:
///   - a wildcard bind (`0.0.0.0`/`::`) or an explicit loopback host → dial
///     loopback (`127.0.0.1`), which a wildcard socket also accepts;
///   - a specific interface IP (e.g. `192.168.4.97`) → dial THAT host, because a
///     socket bound only to it never accepts a `127.0.0.1` connection (the old
///     hardcoded loopback default failed every catalog tool call in that setup).
fn default_mcp_api_url(host: &str, port: u16) -> String {
    let host = host.trim();
    let is_wildcard_or_loopback = host.is_empty()
        || host == "0.0.0.0"
        || host == "::"
        || host == "[::]"
        || host == "127.0.0.1"
        || host == "::1"
        || host == "[::1]"
        || host.eq_ignore_ascii_case("localhost");
    let dial_host = if is_wildcard_or_loopback {
        "127.0.0.1".to_owned()
    } else if host.contains(':') && !host.starts_with('[') {
        // Bare IPv6 literal (e.g. `fe80::1`) needs bracketing in a URL authority.
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    format!("http://{dial_host}:{port}")
}

/// Resolve the API base used by this process's own HTTP clients after the
/// listener has bound. Port `0` asks the OS for an available port, so the
/// pre-bind value in [`Settings`] is not dialable. An explicit API URL remains
/// authoritative for reverse-proxy and container deployments.
fn mcp_api_url_for_bound_listener(
    host: &str,
    bound_port: u16,
    explicit_api_url: Option<&str>,
) -> String {
    explicit_api_url
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| default_mcp_api_url(host, bound_port))
}

/// Parse whole seconds; only an absent variable uses the caller's default.
fn env_secs(name: &str, default: Duration) -> Result<Duration, String> {
    sceneworks_core::env_util::env_u64_any(&[name], default.as_secs(), true)
        .map(Duration::from_secs)
}

#[derive(Clone)]
pub struct AppState {
    pub(crate) settings: Settings,
    pub(crate) jobs_store: Arc<JobsStore>,
    /// Private, short-lived exact-byte probes for app-managed utility model paths.
    pub(crate) portable_source_challenges:
        Arc<Mutex<HashMap<String, crate::portable_admission::PortableSourceChallenge>>>,
    /// Separate from the user-facing API token; only a worker can read a pending private proof.
    pub(crate) portable_worker_proof_master: Arc<String>,
    pub(crate) authenticated_worker_claims:
        Arc<AsyncMutex<HashMap<String, crate::workers::AuthenticatedWorkerClaims>>>,
    pub(crate) portable_source_probe_slots: Arc<Semaphore>,
    /// Running Dataset Doctor checks, for the progress route.
    pub(crate) readiness_passes: crate::training::ReadinessPasses,
    pub(crate) project_store: Arc<ProjectStore>,
    pub(crate) events: Arc<EventHub>,
    /// Serializes authoritative SSE snapshots with queue publications. A
    /// reconnect subscribes while holding this lock, so a queue mutation is
    /// represented either in the initial snapshot or by a later live event,
    /// never by a buffered event that can be replayed behind a newer snapshot.
    pub(crate) queue_snapshot_lock: Arc<AsyncMutex<()>>,
    /// Coalesces `queue.updated` rebuilds into one background publish per interval
    /// (see `queue_publisher`); mutations request, they never rebuild inline.
    pub(crate) queue_publisher: Arc<crate::queue_publisher::QueuePublisher>,
    pub(crate) event_tickets: Arc<TicketStore>,
    pub(crate) media_tickets: Arc<TicketStore>,
    /// Bounds CPU and memory consumed by on-demand Library thumbnail backfills.
    pub(crate) thumbnail_generation_slots: Arc<Semaphore>,
    /// Bounds memory consumed by `?stripWorkflow=true` downloads (sc-15953).
    ///
    /// The sibling of `thumbnail_generation_slots`, deliberately: they are the two derived
    /// representations of the same route, and both read a whole file into memory. A strip holds
    /// the source buffer for as long as the response body is being written, so without a gate the
    /// ceiling is "however many clients ask at once" times the file size.
    pub(crate) workflow_strip_slots: Arc<Semaphore>,
    // sc-8870 (F-068): per-peer-IP failed-token throttle for the auth oracle.
    pub(crate) auth_throttle: Arc<AuthThrottle>,
    pub(crate) allowed_hosts: Arc<Vec<String>>,
    /// The ONE resolved-model cache session this API process holds (sc-19711).
    ///
    /// `ResolvedCacheStore::open` takes a session slot — a `sessions/<id>/` directory plus its own
    /// exclusive lock file — and the store's design is that a slot belongs to a PROCESS for that
    /// process's lifetime, with dead processes' slots reclaimed by a later `recover()`. Opening a
    /// store per HTTP request would therefore leave a fresh, permanently-held slot behind on every
    /// pin, preview and removal the UI performs, and nothing would clear them until a worker next
    /// recovered. The handle is created lazily on the first mutating request so that a deployment
    /// which only ever reads status never materializes the cache root as a side effect.
    pub(crate) resolved_cache_session: Arc<
        AsyncMutex<Option<sceneworks_core::model_artifacts::resolved_cache::ResolvedCacheStore>>,
    >,
    pub(crate) manifest_cache: Arc<Mutex<ManifestCache>>,
    pub(crate) manifest_write_locks: Arc<Mutex<HashMap<PathBuf, Arc<AsyncMutex<()>>>>>,
    /// One generation-keyed install-state snapshot shared by `/models`, recipe
    /// preset reads, and request-scoped job validation. The cache serializes a
    /// cold build so concurrent callers join the same filesystem sweep; model
    /// lifecycle completion and model-manifest writes advance its generation.
    pub(crate) model_catalog_cache: Arc<ModelCatalogCache>,
    pub(crate) model_size_cache: Arc<Mutex<ModelSizeCache>>,
    #[cfg(test)]
    pub(crate) test_hooks: Arc<crate::test_hooks::TestHooks>,

    /// sc-10452 — memoized family detection for adapters scanned out of the operator's
    /// external model roots, keyed by each file's size + mtime. `lora_catalog` runs on
    /// every job-create; without this, every generation would re-parse every ComfyUI
    /// adapter's safetensors header.
    pub(crate) external_lora_cache: Arc<Mutex<ExternalLoraCache>>,
    /// sc-10667 — memoized base-weight detection for the transformer/encoder/VAE
    /// files scanned out of the external roots' base subtrees, keyed by size +
    /// mtime. `model_catalog` runs on every job-create; without this, every
    /// generation would re-parse every ComfyUI base file's safetensors header.
    pub(crate) external_base_model_cache: Arc<Mutex<ExternalBaseModelCache>>,
    pub(crate) http_client: reqwest::Client,
    pub(crate) planner_http_client: reqwest::Client,
    pub(crate) interrupted_jobs_on_startup: usize,
    /// Safe, path-free status for bounded stale-upload cleanup that starts
    /// after the listener is bound and readiness-critical initialization ends.
    pub(crate) startup_maintenance: StartupMaintenance,
    /// Serializes the durable terminal-progress handoff from the jobs DB to
    /// idempotent catalog/project writes. A retry re-checks the DB after taking
    /// this lock, so two overlapping terminal reports cannot duplicate work.
    pub(crate) progress_side_effects_lock: Arc<AsyncMutex<()>>,
    /// In-flight terminal-commit tails (side effects + completion publication), keyed by job id.
    /// Each tail runs as a detached task so a client that disconnects mid-commit cannot cancel
    /// promotion part-way, and a redelivery of the same terminal report joins the running tail
    /// instead of starting the side effects over (`jobs::run_terminal_commit_tail`).
    pub(crate) terminal_commit_tails: Arc<Mutex<HashMap<String, crate::jobs::TerminalCommitTail>>>,
    /// Owns, deduplicates, cancels, and drains background catalog scans.
    pub(crate) catalog_scan_supervisor: Arc<CatalogScanSupervisor>,
    /// Preserves only active Film controller ownership across this API process's graceful exit.
    /// Every process receives a fresh instance, so shutdown state never crosses a restart.
    pub(crate) film_controller_shutdown: FilmControllerShutdown,
    /// Process-local cancellation for long-lived HTTP response streams. The process-shutdown path
    /// trips it before Axum begins draining so an open editor cannot hold exit indefinitely.
    pub(crate) api_shutdown: CancellationToken,
    /// Catalog ids for which this AppState has already published an invalid
    /// persisted recovery plan. Valid scheduled recoveries remain retryable if
    /// their generation later exits incomplete.
    pub(crate) catalog_scan_invalid_recovery_reported:
        Arc<AsyncMutex<std::collections::HashSet<String>>>,
    /// Caps filesystem/Parquet metadata validation before it reaches Tokio's
    /// shared blocking pool, preserving capacity for catalog DB operations.
    pub(crate) catalog_scan_preflight_slots: Arc<Semaphore>,
    /// Separately caps long-running scanner startup and row passes. Tasks wait
    /// asynchronously before entering Tokio's shared blocking pool, reserving
    /// capacity for status/query database work even when many catalogs run.
    pub(crate) catalog_scan_work_slots: Arc<Semaphore>,
}

#[derive(Clone)]
struct BootstrapState {
    settings: Settings,
    ready_app: Arc<OnceLock<Router>>,
    startup_maintenance: StartupMaintenance,
}

/// Self-refreshing holding page served to browser navigations that arrive before
/// readiness-critical startup finishes (sc-15591). The SPA lives at `/` on the
/// ready router, so until that router is installed a navigation lands on the
/// fallback below — and rendering the raw `api_initializing` JSON leaves the tab
/// permanently parked on machine-readable text that never re-navigates itself.
/// The `<meta http-equiv="refresh">` costs nothing while starting and turns into
/// the app on the first poll after `api_ready`.
const INITIALIZING_PAGE: &str = r#"<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <meta http-equiv="refresh" content="2" />
    <title>Starting SceneWorks…</title>
    <style>
      :root { color-scheme: dark; font-family: -apple-system, "Segoe UI", system-ui, sans-serif; }
      html, body { margin: 0; height: 100%; }
      body { display: grid; place-items: center; background: #0f1117; color: #e7e9ee; }
      main { width: min(32rem, 88vw); padding: 2rem; text-align: center; }
      h1 { margin: 0 0 0.5rem; font-size: 1.5rem; letter-spacing: -0.01em; font-weight: 600; }
      p { margin: 0; color: #9aa1ad; font-size: 0.95rem; line-height: 1.5; }
      .spinner {
        width: 1.4rem; height: 1.4rem; margin: 0 auto 1.25rem;
        border: 2px solid #2a2f3a; border-top-color: #6c8cff; border-radius: 50%;
        animation: spin 0.8s linear infinite;
      }
      @keyframes spin { to { transform: rotate(360deg); } }
      @media (prefers-reduced-motion: reduce) { .spinner { animation: none; } }
    </style>
  </head>
  <body>
    <main>
      <div class="spinner"></div>
      <h1>Starting SceneWorks…</h1>
      <p>Preparing your library. This page loads the app automatically when startup finishes.</p>
    </main>
  </body>
</html>
"#;

/// Whether the caller is a browser navigating to a page rather than an API client
/// reading JSON. Only an explicit `text/html` in `Accept` counts: a `*/*`-only
/// client (curl, the worker, a health probe) keeps the machine-readable 503.
fn accepts_html(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|accept| {
            accept.split(',').any(|entry| {
                entry
                    .split(';')
                    .next()
                    .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/html"))
            })
        })
}

/// `pub(crate)` so the startup tests can drive the pre-readiness surface directly
/// (an empty `ready_app` is exactly the window this router exists to cover).
pub(crate) fn bootstrap_router(
    settings: Settings,
    ready_app: Arc<OnceLock<Router>>,
    startup_maintenance: StartupMaintenance,
) -> Router {
    let cors = cors_layer(&settings);
    Router::new()
        .fallback(bootstrap_dispatch)
        .with_state(BootstrapState {
            settings,
            ready_app,
            startup_maintenance,
        })
        // Keep the browser-visible readiness surface usable while the real
        // application router is still performing readiness-critical startup.
        // The same configured policy is retained after the ready router is
        // installed; duplicate allow-origin insertion is idempotent.
        .layer(cors)
}

async fn bootstrap_dispatch(
    State(state): State<BootstrapState>,
    request: Request<Body>,
) -> Response {
    if let Some(app) = state.ready_app.get() {
        return match app.clone().oneshot(request).await {
            Ok(response) => response,
            Err(error) => match error {},
        };
    }

    match request.uri().path() {
        "/api/v1/health" => {
            let token_configured = !state.settings.access_token.is_empty();
            Json(json!({
                "status": "starting",
                "service": "sceneworks-api",
                "runtime": "rust",
                "version": state.settings.app_version,
                "authRequired": token_configured,
                "directories": if token_configured {
                    None
                } else {
                    Some(json!({
                        "data": state.settings.data_dir.display().to_string(),
                        "config": state.settings.config_dir.display().to_string(),
                        "projects": state.settings.projects_dir().display().to_string(),
                        "jobsDb": state.settings.jobs_db_path.display().to_string(),
                    }))
                },
                "interruptedJobsOnStartup": 0,
                "readiness": {
                    "status": "initializing",
                    "criticality": "readiness-critical",
                },
                "startupMaintenance": state.startup_maintenance.snapshot(),
            }))
            .into_response()
        }
        "/api/v1/access" => Json(json!({
            "authRequired": !state.settings.access_token.is_empty(),
            "tokenHeader": "X-SceneWorks-Token",
        }))
        .into_response(),
        // Everything else — including `/`, where the SPA lives once the ready
        // router is installed. A browser gets the self-refreshing holding page so
        // the tab becomes the app on its own; API clients get the unchanged
        // machine-readable 503 with `retry-after`.
        _ if accepts_html(request.headers()) => (
            StatusCode::SERVICE_UNAVAILABLE,
            // `no-store`: the holding page must never be what a later navigation
            // replays from cache once the app is up. `Html` sets the content type.
            [("retry-after", "1"), ("cache-control", "no-store")],
            Html(INITIALIZING_PAGE),
        )
            .into_response(),
        _ => (
            StatusCode::SERVICE_UNAVAILABLE,
            [("retry-after", "1")],
            Json(json!({
                "detail": "SceneWorks API readiness-critical startup is still running",
                "code": "api_initializing",
            })),
        )
            .into_response(),
    }
}

pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
    // Install the tracing backbone first so every line below (and every request)
    // flows through the format-adaptive subscriber. The buffer variant also feeds
    // this process's own ring buffer, served by `GET /api/v1/logs` (sc-3453).
    sceneworks_core::observability::init_logging_with_buffer(crate::logs::api_session_log());
    // Host mode (no HF cache env set): default HF_HOME to the shared ~/.cache/
    // huggingface so the catalog and downloads agree on the OS cache rather than
    // the private data dir (sc-1904 follow-up). Desktop/Compose already inject it.
    if let Some(home) = sceneworks_core::hf_home::ensure_default_huggingface_home() {
        tracing::info!(
            event = "hf_home_defaulted",
            home = %home.display(),
            "SceneWorks API defaulting HF_HOME"
        );
    }
    let explicit_mcp_api_url = std::env::var("SCENEWORKS_API_URL").ok();
    let mut settings = Settings::from_env()?;
    // A populated builtin catalog is mandatory — model->file resolution depends on
    // it. The desktop wrapper and the Compose bind mount normally provide it; seed
    // any missing manifests here so launching the API binary directly works too,
    // and fail loudly rather than serving an empty catalog if seeding can't finish.
    //
    // Seed mode by config-dir origin (sc-10212, sc-15504): an EXPLICIT `SCENEWORKS_CONFIG_DIR`
    // marks an operator-owned dir — a repo checkout, a Compose bind mount, or a RunPod
    // persistent volume — so seed `SyncFromEmbedded`: refresh each builtin manifest that
    // is missing or has DRIFTED from the binary's embedded copy, while leaving a
    // byte-identical file untouched so a matching checkout is never dirtied. That stops a
    // directly-launched API binary from serving a STALE seeded catalog after an upgrade —
    // the failure that hid the sc-10193 img2img flag and the Krea Turbo memory-ladder curves
    // (a persisted `builtin.models.jsonc` without `turboFit` made a 24 GB card wrongly reject
    // a q4/1024² render). A deployment that intentionally ships its OWN `builtin.*.jsonc` and
    // wants it used verbatim opts out with a truthy `SCENEWORKS_OWN_MANIFESTS` (→ `IfMissing`:
    // fill gaps only, never self-heal). When `SCENEWORKS_CONFIG_DIR` is unset, `config_dir`
    // is the platform default app-owned dir (the same one the desktop seeds `Overwrite`), so
    // refresh unconditionally on launch. Builtin manifests are app-managed; operator
    // customizations live in the separate `user.*.jsonc` files, which seeding never touches.
    let seed_mode = seed_mode_for_config_dir(
        std::env::var("SCENEWORKS_CONFIG_DIR").ok().as_deref(),
        std::env::var("SCENEWORKS_OWN_MANIFESTS").ok().as_deref(),
    );
    {
        let _phase =
            StartupPhaseTimer::start("builtin_manifest_seed", StartupCriticality::BindCritical);
        if let Err(error) = sceneworks_core::builtin_manifests::seed_builtin_manifests(
            &settings.config_dir,
            seed_mode,
        ) {
            return Err(format!(
                "failed to seed builtin manifests into {}: {error}",
                settings.config_dir.join("manifests").display()
            )
            .into());
        }
    }
    let address: SocketAddr = format!("{}:{}", settings.host, settings.port).parse()?;
    // sc-4201 (F-API-1) / sc-5720 (API-001): a non-loopback bind with no access token
    // serves every endpoint — file reads, credential writes, job creation, large
    // uploads — to the whole network without authentication. The default is loopback;
    // refuse to start on an open bind without a token unless the operator explicitly
    // opts in with SCENEWORKS_ALLOW_OPEN_BIND=1 (then warn loudly instead).
    if should_warn_open_bind(&settings.access_token, address.ip()) {
        let override_raw = std::env::var("SCENEWORKS_ALLOW_OPEN_BIND").unwrap_or_default();
        if open_bind_override_enabled(&override_raw) {
            tracing::warn!(
                event = "open_bind_without_token",
                address = %address,
                "SceneWorks API is binding with no SCENEWORKS_ACCESS_TOKEN set — every endpoint is \
                 reachable without authentication from the network. Proceeding because \
                 SCENEWORKS_ALLOW_OPEN_BIND is set; ensure this host is on a trusted network."
            );
        } else {
            return Err(format!(
                "Refusing to bind to {address} with no SCENEWORKS_ACCESS_TOKEN set: every endpoint \
                 would be reachable without authentication from the network. Set \
                 SCENEWORKS_ACCESS_TOKEN, bind to 127.0.0.1, or set SCENEWORKS_ALLOW_OPEN_BIND=1 to \
                 override (only on a trusted network)."
            )
            .into());
        }
    }
    // The credential store is created 0600 and the API never returns tokens over
    // HTTP, but a sysadmin or restore could leave the on-disk file group/world
    // readable. Warn (don't fail) at startup so the secret's only at-rest
    // protection — its file mode — is visibly broken instead of silently so.
    // Move a pre-sc-16540 store out of the config dir before anything reads it. The
    // API is the file's sole writer, so this is the one place it can happen without a
    // race. A failure here is logged, not fatal: the worker still falls back to the
    // legacy path, so an un-migrated install keeps working.
    match sceneworks_core::credentials::migrate_legacy_store(
        &settings.config_dir,
        &settings.credentials_dir,
    ) {
        Ok(sceneworks_core::credentials::LegacyMigration::Migrated(from)) => {
            tracing::info!(
                event = "credentials_store_migrated",
                from = %from.display(),
                to = %settings.credentials_dir.display(),
                "moved the credential store out of the config dir (sc-16540)",
            );
        }
        Ok(sceneworks_core::credentials::LegacyMigration::BothPresent(legacy)) => {
            tracing::warn!(
                event = "credentials_store_duplicate",
                legacy = %legacy.display(),
                active = %settings.credentials_dir.display(),
                "a credential store exists at BOTH the old and new locations; the new one is \
                 authoritative. Delete the old file — it still holds tokens in plaintext.",
            );
        }
        Ok(sceneworks_core::credentials::LegacyMigration::NotNeeded) => {}
        Err(error) => {
            tracing::warn!(
                event = "credentials_store_migration_failed",
                error = %error,
                "could not migrate the credential store out of the config dir; leaving it in \
                 place (readers fall back to the old path)",
            );
        }
    }
    #[cfg(unix)]
    {
        let creds_path = settings
            .credentials_dir
            .join(sceneworks_core::credentials::CREDENTIALS_FILENAME);
        if let Some(mode) = sceneworks_core::credentials::loose_credentials_mode(&creds_path) {
            tracing::warn!(
                event = "credentials_file_loose_mode",
                path = %creds_path.display(),
                mode = format!("{mode:o}"),
                "credentials file is group/world accessible — it holds download tokens that should \
                 be owner-only. Run `chmod 600` on it to restrict access."
            );
        }
    }
    let run_utility_inprocess = settings.run_utility_inprocess;
    #[cfg(not(feature = "worker"))]
    if run_utility_inprocess {
        return Err(
            "SCENEWORKS_RUN_UTILITY_INPROCESS=true requires an embedded worker build \
             (`worker` feature); this binary was compiled API-only."
                .into(),
        );
    }
    #[cfg(feature = "worker")]
    let utility_data_dir = settings.data_dir.clone();
    // Bind before any readiness-critical filesystem/SQLite initialization and
    // before background-safe network-volume sweeps. The socket can accept as
    // soon as the router is ready; stale upload cleanup can never hold the port
    // closed indefinitely.
    let listener = {
        let _phase = StartupPhaseTimer::start("listener_bind", StartupCriticality::BindCritical);
        tokio::net::TcpListener::bind(address).await?
    };
    // Use the actual bound address so port 0 (OS-assigned) is reported and the
    // in-process worker connects to the real port. `api_listening` now means the
    // bootstrap health/access surface is accepting; `api_ready` below means all
    // readiness-critical invariants are complete.
    let bound = listener.local_addr()?;
    let port = bound.port();
    settings.mcp_api_url =
        mcp_api_url_for_bound_listener(&settings.host, port, explicit_mcp_api_url.as_deref());
    let ready_app = Arc::new(OnceLock::new());
    let bootstrap_maintenance = StartupMaintenance::pending();
    let bootstrap = bootstrap_router(
        settings.clone(),
        ready_app.clone(),
        bootstrap_maintenance.clone(),
    );
    tracing::info!(
        event = "api_listening",
        address = %bound,
        "SceneWorks API bootstrap health/access surface listening"
    );

    // `into_make_service_with_connect_info` exposes the peer `SocketAddr` to
    // both the bootstrap dispatcher and, once installed, the real router's auth
    // middleware. Poll this server while readiness-critical filesystem/SQLite
    // work builds the real router on the blocking pool.
    let film_controller_shutdown = FilmControllerShutdown::default();
    let api_shutdown = CancellationToken::new();
    let serve_shutdown = film_controller_shutdown.clone();
    let signal_shutdown = api_shutdown.clone();
    let serve = bounded_server_drain(
        crate::http_boundary::serve(
            listener,
            bootstrap,
            shutdown_signal(serve_shutdown, signal_shutdown),
        ),
        api_shutdown.clone(),
        API_CONNECTION_DRAIN_TIMEOUT,
    );
    tokio::pin!(serve);
    let mut build = tokio::task::spawn_blocking(move || {
        create_app_with_pending_startup_maintenance_with_shutdowns(
            settings,
            film_controller_shutdown,
            api_shutdown,
        )
    });
    let build_result = tokio::select! {
        result = &mut build => result?,
        result = &mut serve => {
            bootstrap_maintenance.cancel();
            build.abort();
            result?;
            return Ok(());
        }
    };
    let (app, state) = build_result?;
    // SW-7059: reclaim orphaned per-attempt staging directories BEFORE `ready_app.set(app)`
    // exposes `/api/v1/jobs/claim` (after `mark_interrupted_on_startup` inside `build`), so no
    // live claim can race with startup orphan reclamation. `reclaim_orphaned_attempt_staging_once`
    // also re-verifies attempt liveness directly against `jobs_store` right before deleting any
    // candidate staging directory.
    let reclaim_result = tokio::select! {
        result = crate::jobs::reclaim_orphaned_attempt_staging_once(&state) => result,
        result = &mut serve => {
            bootstrap_maintenance.cancel();
            result?;
            return Ok(());
        }
    };
    match reclaim_result {
        Ok(0) => {}
        Ok(reclaimed) => tracing::info!(
            event = "attempt_staging_reclaimed",
            reclaimed,
            "reclaimed orphaned attempt staging directories"
        ),
        Err(error) => tracing::warn!(
            event = "attempt_staging_reclaim_failed",
            detail = %error.detail,
            "could not sweep orphaned attempt staging directories"
        ),
    }
    state.startup_maintenance.start(
        state.settings.data_dir.clone(),
        state.jobs_store.clone(),
        BACKGROUND_MAINTENANCE_TIMEOUT,
    );
    ready_app
        .set(app)
        .map_err(|_| "SceneWorks API router was initialized more than once")?;
    let film_reconciliation =
        crate::film_lifecycle::spawn_film_startup_reconciliation(state.clone());
    let film_planning_reconciliation =
        crate::film_planning::spawn_film_planning_startup_reconciliation(state.clone());
    tracing::info!(
        event = "api_ready",
        address = %bound,
        "SceneWorks API readiness-critical startup completed"
    );
    let progress_side_effect_recovery =
        crate::jobs::spawn_terminal_progress_side_effect_recovery(state.clone());
    // SW-6056: reclaim RefMod leftovers from an interrupted publish or delete (background, non-fatal).
    tokio::spawn({
        let state = state.clone();
        async move {
            match crate::refmods::sweep_refmod_artifacts_once(
                &state,
                crate::refmods::REFMOD_SWEEP_MIN_AGE,
            )
            .await
            {
                Ok(report) => tracing::info!(
                    event = "refmod_artifact_sweep",
                    partial_files = report.partial_files,
                    tombstones = report.tombstones,
                    orphan_dirs = report.orphan_dirs,
                    "swept RefMod artifact leftovers"
                ),
                Err(error) => tracing::warn!(
                    event = "refmod_artifact_sweep_failed",
                    detail = %error.detail,
                    "could not sweep RefMod artifact leftovers"
                ),
            }
        }
    });
    let jobs_wal_checkpoints = crate::spawn_jobs_wal_checkpoints(state.clone());
    let long_video_recovery = crate::long_video::spawn_workspace_recovery(state.clone());

    // Conversion recovery is readiness-critical for the utility worker, not for
    // HTTP. Keep polling the already-ready server while the worker initializes.
    #[cfg(feature = "worker")]
    let utility_worker = if run_utility_inprocess {
        tokio::select! {
            worker = spawn_inprocess_utility_worker(port, utility_data_dir) => Some(worker?),
            result = &mut serve => {
                state.startup_maintenance.cancel();
                progress_side_effect_recovery.abort();
                jobs_wal_checkpoints.abort();
                long_video_recovery.abort();
                shutdown_catalog_scans(&state).await;
                result?;
                return Ok(());
            }
        }
    } else {
        None
    };

    let serve_result = serve.await;
    state.startup_maintenance.cancel();
    progress_side_effect_recovery.abort();
    jobs_wal_checkpoints.abort();
    long_video_recovery.abort();
    film_reconciliation.abort();
    film_planning_reconciliation.abort();
    shutdown_catalog_scans(&state).await;
    serve_result?;

    #[cfg(feature = "worker")]
    if let Some(worker) = utility_worker {
        worker.shutdown().await;
    }
    Ok(())
}

async fn shutdown_catalog_scans(state: &AppState) {
    let result = state.catalog_scan_supervisor.shutdown().await;
    if result.requested > 0 {
        tracing::info!(
            event = "catalog_scan_shutdown_complete",
            requested = result.requested,
            joined = result.joined,
            "catalog scans drained during graceful shutdown"
        );
    }
}

/// Dispatched from `main` when `SCENEWORKS_WORKER_ONLY=1`; the desktop app uses
/// it to launch the Apple-Silicon MLX GPU worker (`SCENEWORKS_GPU_ID=mlx`,
/// sc-3289) as a crash-isolated sibling of the API process — reusing this binary
/// because it already links the mlx-gen engine.
///
/// Delegates to [`sceneworks_worker::run`] (which reads `SCENEWORKS_GPU_ID` +
/// `SCENEWORKS_API_URL` and, for a non-`auto`/non-`cpu` id, runs a single worker
/// loop), raced against the same parent-death watchdog the API uses: the desktop
/// sets `SCENEWORKS_PARENT_PID` to its own PID, and a force-quit/crash skips the
/// shell's graceful teardown — so without this a worker would orphan to launchd
/// with its multi-GB MLX model resident.
pub async fn run_worker() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(not(feature = "worker"))]
    {
        Err(
            "SCENEWORKS_WORKER_ONLY=1 requires an embedded worker build (`worker` feature); \
             this binary was compiled API-only."
                .into(),
        )
    }
    #[cfg(feature = "worker")]
    {
        // GPU-worker path of the shared binary (SCENEWORKS_WORKER_ONLY=1): no in-process
        // log buffer — its stdout is captured by the desktop wrapper / Docker.
        sceneworks_core::observability::init_logging();
        if let Some(home) = sceneworks_core::hf_home::ensure_default_huggingface_home() {
            tracing::info!(
                event = "hf_home_defaulted",
                home = %home.display(),
                "SceneWorks Rust worker defaulting HF_HOME"
            );
        }
        // Race the worker against the parent-death watchdog on every platform. The
        // desktop sets SCENEWORKS_PARENT_PID to its own PID; a force-quit/crash skips
        // the shell's graceful teardown, and a graceful quit on Windows TerminateProcess-
        // kills only the `auto` supervisor — never its per-GPU/CPU children. Without this
        // watchdog those children orphan, holding multi-GB CUDA contexts and a jobs.db
        // handle until the next launch reaps them (and the reap only knows the supervisor
        // PID, so the children accumulated unbounded). Unset (server/Docker) -> the
        // watchdog future stays pending and never fires.
        tokio::select! {
            result = sceneworks_worker::run() => result?,
            _ = parent_death(parent_pid_to_watch()) => {
                tracing::info!(
                    event = "worker_parent_gone",
                    "SceneWorks Rust worker: watched parent process gone, exiting"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod server_tests {
    use super::{
        bootstrap_router, bounded_server_drain, default_mcp_api_url, env_secs,
        mcp_api_url_for_bound_listener, ServerDrainOutcome,
    };
    use crate::film_harness::FilmControllerShutdown;
    use crate::startup::StartupMaintenance;
    use crate::tests::support::test_settings;
    use std::future::IntoFuture;
    use std::sync::{Arc, OnceLock};
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    #[test]
    fn env_secs_parses_whole_seconds_and_falls_back() {
        // A unique name so this never collides with a real SCENEWORKS_* var.
        let name = "SCENEWORKS_TEST_ENV_SECS_SC10277";
        let default = Duration::from_secs(1800);
        let _env = sceneworks_core::test_env::EnvVars::set(&[(name, "")]);

        std::env::remove_var(name);
        assert_eq!(env_secs(name, default).unwrap(), default, "unset → default");

        std::env::set_var(name, "42");
        assert_eq!(env_secs(name, default).unwrap(), Duration::from_secs(42));

        std::env::set_var(name, "  7  ");
        assert_eq!(
            env_secs(name, default).unwrap(),
            Duration::from_secs(7),
            "trimmed"
        );

        std::env::set_var(name, "notanumber");
        assert!(env_secs(name, default).unwrap_err().contains(name));

        std::env::remove_var(name);
    }

    #[test]
    fn settings_refuse_invalid_numeric_environment_values() {
        use sceneworks_core::test_env::EnvVars;
        let keys = [
            "SCENEWORKS_API_PORT",
            "SCENEWORKS_WORKER_TIMEOUT_SECONDS",
            "SCENEWORKS_JOBS_RETENTION_DAYS",
            "SCENEWORKS_MCP_JOB_POLL_INTERVAL",
            "SCENEWORKS_MCP_JOB_TIMEOUT",
        ];
        for invalid in keys {
            let entries: Vec<_> = keys
                .iter()
                .map(|key| (*key, if *key == invalid { "bad" } else { "" }))
                .collect();
            let _env = EnvVars::set(&entries);
            let error = match super::Settings::from_env() {
                Ok(_) => panic!("invalid setting accepted"),
                Err(error) => error,
            };
            assert!(error.contains(invalid), "{error}");
        }
        let _env = EnvVars::set(&[("SCENEWORKS_API_PORT", "65536")]);
        let error = match super::Settings::from_env() {
            Ok(_) => panic!("out-of-range port accepted"),
            Err(error) => error,
        };
        assert!(error.contains("SCENEWORKS_API_PORT"));
        drop(_env);
        let _env = EnvVars::set(&[("SCENEWORKS_JOBS_RETENTION_DAYS", "4294967296")]);
        let error = match super::Settings::from_env() {
            Ok(_) => panic!("out-of-range retention accepted"),
            Err(error) => error,
        };
        assert!(error.contains("SCENEWORKS_JOBS_RETENTION_DAYS"));
    }

    #[tokio::test]
    async fn bootstrap_listener_serves_health_and_access_before_readiness() {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let settings = test_settings(&temp_dir);
        let ready_app = Arc::new(OnceLock::new());
        let bootstrap = bootstrap_router(
            settings.clone(),
            ready_app.clone(),
            StartupMaintenance::pending(),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener binds");
        let address = listener.local_addr().expect("bound address reads");
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                bootstrap.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await
        });
        let client = reqwest::Client::new();

        let bootstrap_started = std::time::Instant::now();
        let health_response = client
            .get(format!("http://{address}/api/v1/health"))
            .header("origin", "http://localhost:5173")
            .send()
            .await
            .expect("bootstrap health responds");
        assert_eq!(
            health_response
                .headers()
                .get("access-control-allow-origin")
                .and_then(|value| value.to_str().ok()),
            Some("http://localhost:5173")
        );
        let health = health_response
            .json::<serde_json::Value>()
            .await
            .expect("bootstrap health parses");
        assert_eq!(health["status"], "starting");
        assert_eq!(health["readiness"]["status"], "initializing");
        let access = client
            .get(format!("http://{address}/api/v1/access"))
            .header("origin", "http://localhost:5173")
            .send()
            .await
            .expect("bootstrap access responds");
        assert_eq!(access.status(), reqwest::StatusCode::OK);
        assert_eq!(
            access
                .headers()
                .get("access-control-allow-origin")
                .and_then(|value| value.to_str().ok()),
            Some("http://localhost:5173")
        );
        let preflight = client
            .request(
                reqwest::Method::OPTIONS,
                format!("http://{address}/api/v1/access"),
            )
            .header("origin", "http://localhost:5173")
            .header("access-control-request-method", "GET")
            .send()
            .await
            .expect("bootstrap preflight responds");
        assert_eq!(preflight.status(), reqwest::StatusCode::OK);
        assert_eq!(
            preflight
                .headers()
                .get("access-control-allow-origin")
                .and_then(|value| value.to_str().ok()),
            Some("http://localhost:5173")
        );
        eprintln!(
            "SC-14788 socket readiness timing: bootstrap /health + /access={:?}",
            bootstrap_started.elapsed()
        );
        let unavailable = client
            .get(format!("http://{address}/api/v1/projects"))
            .send()
            .await
            .expect("bootstrap non-readiness route responds");
        assert_eq!(
            unavailable.status(),
            reqwest::StatusCode::SERVICE_UNAVAILABLE
        );

        let (app, _) = crate::create_app_with_state(settings).expect("ready app creates");
        ready_app.set(app).expect("ready app installs once");
        let ready = client
            .get(format!("http://{address}/api/v1/health"))
            .send()
            .await
            .expect("ready health responds")
            .json::<serde_json::Value>()
            .await
            .expect("ready health parses");
        assert_eq!(ready["status"], "ok");
        assert_eq!(ready["readiness"]["status"], "ready");
        server.abort();
    }

    #[tokio::test]
    async fn api_shutdown_ends_an_open_editor_event_stream_and_drains_normally() {
        let temp_dir = tempfile::tempdir().expect("temp dir creates");
        let shutdown = CancellationToken::new();
        let (app, _) = crate::create_app_with_pending_startup_maintenance_with_shutdowns(
            test_settings(&temp_dir),
            FilmControllerShutdown::default(),
            shutdown.clone(),
        )
        .expect("app creates");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener binds");
        let address = listener.local_addr().expect("bound address reads");
        let graceful_shutdown = shutdown.clone();
        let drain_shutdown = shutdown.clone();
        let server = tokio::spawn(async move {
            bounded_server_drain(
                axum::serve(
                    listener,
                    app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
                )
                .with_graceful_shutdown(graceful_shutdown.cancelled_owned())
                .into_future(),
                drain_shutdown,
                Duration::from_secs(1),
            )
            .await
        });

        let mut open_editor_stream = reqwest::Client::new()
            .get(format!("http://{address}/api/v1/jobs/events"))
            .send()
            .await
            .expect("editor event stream connects");
        assert_eq!(open_editor_stream.status(), reqwest::StatusCode::OK);
        let first_chunk = tokio::time::timeout(Duration::from_secs(1), open_editor_stream.chunk())
            .await
            .expect("ready event arrives before timeout")
            .expect("ready event reads")
            .expect("ready event has a body chunk");
        assert!(
            String::from_utf8_lossy(&first_chunk).contains("event: ready"),
            "the held request must be the real editor SSE stream"
        );

        shutdown.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .expect("cooperative event stream lets the API drain promptly")
            .expect("server task joins")
            .expect("server exits successfully");
        assert_eq!(outcome, ServerDrainOutcome::Drained);
        // The authoritative jobs/queue snapshots may already be buffered behind `ready` when
        // shutdown closes the stream. They remain legal response bytes after the server task has
        // drained; consume that finite buffer and require an actual EOF rather than assuming the
        // very next chunk is empty.
        tokio::time::timeout(Duration::from_secs(1), async {
            while open_editor_stream
                .chunk()
                .await
                .expect("closed event stream reads cleanly")
                .is_some()
            {}
        })
        .await
        .expect("the browser stream reaches EOF after its buffered snapshots");
    }

    #[tokio::test]
    async fn api_shutdown_forces_a_noncooperative_stream_after_the_finite_deadline() {
        use axum::response::sse::{Event, Sse};
        use axum::routing::get;
        use axum::Router;
        use std::convert::Infallible;

        let app = Router::new().route(
            "/events",
            get(|| async {
                let stream = futures_util::stream::unfold(true, |send_ready| async move {
                    if send_ready {
                        Some((
                            Ok::<_, Infallible>(Event::default().event("ready").data("{}")),
                            false,
                        ))
                    } else {
                        std::future::pending().await
                    }
                });
                Sse::new(stream)
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("listener binds");
        let address = listener.local_addr().expect("bound address reads");
        let shutdown = CancellationToken::new();
        let graceful_shutdown = shutdown.clone();
        let drain_shutdown = shutdown.clone();
        let server = tokio::spawn(async move {
            bounded_server_drain(
                axum::serve(listener, app)
                    .with_graceful_shutdown(graceful_shutdown.cancelled_owned())
                    .into_future(),
                drain_shutdown,
                Duration::from_millis(50),
            )
            .await
        });
        let mut noncooperative_stream = reqwest::Client::new()
            .get(format!("http://{address}/events"))
            .send()
            .await
            .expect("noncooperative stream connects");
        assert!(
            noncooperative_stream
                .chunk()
                .await
                .expect("ready event reads")
                .is_some(),
            "the response must be open before shutdown"
        );

        shutdown.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .expect("hard drain deadline bounds a noncooperative connection")
            .expect("server task joins")
            .expect("forced drain is a clean API shutdown");
        assert_eq!(outcome, ServerDrainOutcome::Forced);
    }

    #[test]
    fn default_mcp_api_url_dials_loopback_for_wildcard_and_loopback_hosts() {
        for host in [
            "0.0.0.0",
            "::",
            "[::]",
            "127.0.0.1",
            "::1",
            "[::1]",
            "localhost",
            "LocalHost",
            "",
        ] {
            assert_eq!(
                default_mcp_api_url(host, 8000),
                "http://127.0.0.1:8000",
                "host {host:?} should self-dial loopback"
            );
        }
    }

    #[test]
    fn default_mcp_api_url_dials_a_specific_interface_ip() {
        // A socket bound only to this IP never accepts a 127.0.0.1 connection, so
        // the self-call must target the bound interface (sc-10260).
        assert_eq!(
            default_mcp_api_url("192.168.4.97", 8000),
            "http://192.168.4.97:8000"
        );
        assert_eq!(
            default_mcp_api_url("  10.0.0.5  ", 9001),
            "http://10.0.0.5:9001",
            "surrounding whitespace is trimmed"
        );
    }

    #[test]
    fn default_mcp_api_url_brackets_a_bare_ipv6_literal() {
        assert_eq!(
            default_mcp_api_url("fe80::1", 8000),
            "http://[fe80::1]:8000"
        );
        // An already-bracketed literal is left as-is.
        assert_eq!(
            default_mcp_api_url("[fe80::1]", 8000),
            "http://[fe80::1]:8000"
        );
    }

    #[test]
    fn bound_listener_url_uses_ephemeral_port_unless_explicitly_overridden() {
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").expect("ephemeral localhost listener binds");
        let bound_port = listener
            .local_addr()
            .expect("bound localhost address reads")
            .port();
        assert_ne!(bound_port, 0, "the OS must assign a dialable port");

        assert_eq!(
            mcp_api_url_for_bound_listener("localhost", bound_port, None),
            format!("http://127.0.0.1:{bound_port}"),
            "an implicit self-call URL must follow the actual listener port"
        );
        assert_eq!(
            mcp_api_url_for_bound_listener("localhost", bound_port, Some("  ")),
            format!("http://127.0.0.1:{bound_port}"),
            "a blank override has the same meaning as an unset override"
        );
        assert_eq!(
            mcp_api_url_for_bound_listener(
                "localhost",
                bound_port,
                Some("https://api.internal.example/base")
            ),
            "https://api.internal.example/base",
            "an explicit proxy/container URL remains authoritative"
        );
    }
}

#[cfg(test)]
mod secret_debug_tests {
    use super::*;
    #[test]
    fn settings_debug_redacts_access_token_and_retains_useful_fields() {
        let mut settings = Settings::from_env().expect("valid API settings");
        settings.access_token = "never-log-this-token".to_owned();
        let debug = format!("{settings:?}");
        assert!(!debug.contains("never-log-this-token"));
        assert!(debug.contains("[REDACTED]"));
        assert!(debug.contains("data_dir"));
    }
}
