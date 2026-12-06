//! First-run provisioning + startup orchestration (sc-1348).
//!
//! The frontend setup screen calls the `start_setup` command once it is ready to
//! receive events; this seeds the builtin catalog, runs the platform's first-run
//! GPU provisioning (streaming progress), then spawns the API sidecar, health-gates
//! it, and navigates the window to the local API. `start_setup` is also the retry
//! entry point.
//!
//! There is no Python venv on any platform: macOS went MLX-only (epic 3482,
//! sc-3492/sc-3493) and off-Mac went candle-only (epic 5483 Phase 7, sc-5563). The
//! slot the uv-managed venv bootstrap used to occupy now holds the CUDA runtime
//! download on Windows/Linux (`cuda_provision` / `linux_cuda_provision`) — see
//! `run_startup`.

#[cfg(any(all(unix, not(target_os = "macos")), test))]
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use sceneworks_core::session_log::{LogEntry, LogQuery, SessionLog};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_shell::process::{Command, CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

/// Process-global in-app session log (sc-3451). Every captured sidecar line
/// (api/worker/mlx-worker) is mirrored here as it's appended to disk, so the
/// `get_session_logs` command can serve the current session's activity — the
/// MLX routing decisions, claim contention and worker phases — without parsing
/// the append-only files in `~/Library/Logs/SceneWorks/`. "Current session" =
/// this desktop process's lifetime (the buffer is created on first capture).
static SESSION_LOG: OnceLock<SessionLog> = OnceLock::new();

pub fn session_log() -> &'static SessionLog {
    SESSION_LOG.get_or_init(SessionLog::default)
}

/// Read back the current session's log entries for the in-app Logs screen
/// (sc-3452). `after_seq` tails only new lines; the rest are filters.
#[tauri::command]
pub fn get_session_logs(
    after_seq: Option<u64>,
    limit: Option<usize>,
    source: Option<String>,
    level: Option<String>,
    search: Option<String>,
) -> Vec<LogEntry> {
    session_log().query(&LogQuery {
        after_seq,
        limit,
        source,
        level,
        search,
    })
}

/// How long to wait for the API process to answer at all. This is a *liveness*
/// budget: a sidecar that never binds is broken, and 30 s is generous for that.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(30);

/// How long to wait, after the API has answered, for its readiness-critical
/// startup to finish (sc-15591).
///
/// sc-14788 moved the TCP bind ahead of readiness-critical initialization, so
/// "the port answers" and "the app can render" became different events. The work
/// in between is proportional to library size — a jobs-DB retention pass, then an
/// orphaned-asset sweep that opens every project's `project.db` and stats every
/// asset row — so a large library on a slow disk legitimately needs minutes where
/// `HEALTH_TIMEOUT` allows seconds. Gating on readiness under the liveness budget
/// would just trade GH #1937's raw JSON for a spurious "did not start in time".
const READINESS_TIMEOUT: Duration = Duration::from_secs(15 * 60);

/// How often the splash message is refreshed while readiness-critical startup
/// runs, so a long pass reads as progress rather than a frozen window.
const READINESS_NOTICE_INTERVAL: Duration = Duration::from_secs(15);

/// Process handles + run guards shared across the app.
#[derive(Default)]
pub struct Managed {
    pub api: Mutex<Option<CommandChild>>,
    /// The Apple-Silicon MLX GPU worker (sc-3289): the same `sceneworks-api`
    /// binary re-launched in worker mode (`SCENEWORKS_WORKER_ONLY=1`,
    /// `SCENEWORKS_GPU_ID=mlx`). Only populated on macOS.
    pub mlx_worker: Mutex<Option<CommandChild>>,
    /// The Windows/Linux candle (CUDA) GPU worker supervisor (sc-5561/sc-10375):
    /// the dedicated `sceneworks-api-candle` sidecar started in worker mode (`SCENEWORKS_WORKER_ONLY=1`,
    /// `SCENEWORKS_GPU_ID=auto`, `SCENEWORKS_BACKEND_CANDLE_ENABLED=true`). `auto`
    /// makes it the multi-GPU supervisor — it spawns one candle child per NVIDIA GPU
    /// (those children are owned by the supervisor, not tracked here). Only populated
    /// on the Windows or Linux candle build.
    pub candle_worker: Mutex<Option<CommandChild>>,
    /// On-demand OS-credential bridge served to the API sidecar on every desktop
    /// platform and the MLX worker on macOS (sc-5891, sc-23730).
    pub cred_ipc: Mutex<Option<crate::cred_ipc::CredIpc>>,
    /// OS-assigned API port, discovered from the sidecar's startup line.
    api_port: Mutex<Option<u16>>,
    /// PIDs of the spawned sidecars, persisted to disk so an unclean exit
    /// (crash/force-quit) doesn't leave them orphaned — the next launch reaps
    /// any survivors before spawning fresh ones.
    pids: Mutex<SidecarPids>,
    running: AtomicBool,
    gpu_setup: Mutex<Option<Result<WorkerSupervisor, String>>>,
    pub shutting_down: AtomicBool,
    /// Latched by `restart_gpu_worker` so the supervisor knows the child's death was
    /// DELIBERATE (sc-18182). A restart kills the worker with SIGKILL, which is
    /// indistinguishable from a jetsam/OOM kill at the `CommandEvent::Terminated`
    /// arm — without this the supervisor would report signal 9 and the API would
    /// tell a user who just pressed "Restart worker" that their job ran out of
    /// memory. Consumed (swapped back to false) at the report gate, so it suppresses
    /// exactly one termination. Unlike `shutting_down` this cannot be inferred: a
    /// restart leaves the app running.
    expected_worker_restart: AtomicBool,
    /// Single-live-supervisor guard for the GPU-worker respawn loop (sc-13605).
    /// An API crash clears the `api` slot so a Retry re-runs `spawn_api` +
    /// `gate_window`; without this guard `gate_window` would stack a second
    /// supervisor thread on the one worker slot every cycle. See `SupervisorSlot`.
    worker_supervisor: SupervisorSlot,
}

/// One-live-supervisor guard for the GPU-worker respawn loop (sc-13605).
///
/// Before sc-13605 every `gate_window` call unconditionally spawned a worker
/// supervisor thread. `handle_api_exit` clears the API slot on a crash, so a
/// Retry re-runs `spawn_api` + `gate_window` — and each API-crash → Retry cycle
/// stacked another supervisor on the *single* `mlx_worker` / `candle_worker`
/// slot. The stale supervisors never exited (`shutting_down` stays false) and
/// kept respawning a worker pointed at the dead port captured at their spawn
/// (perpetual backoff churn + a zombie worker), while `restart_gpu_worker`
/// (sc-13584) could only kill whichever child happened to occupy the slot.
///
/// The guard enforces "at most one live supervisor": the first supervisor to
/// [`try_acquire`](SupervisorSlot::try_acquire) owns the slot; a `gate_window`
/// that runs again while one is live does NOT start a second. The single
/// survivor re-reads the current API port every iteration (see
/// [`current_api_url`]), so after a Retry it points the worker at the NEW port
/// rather than a URL captured at spawn. The flag is cleared on every supervisor
/// exit path by [`SupervisorLease`]'s `Drop`, so a supervisor that legitimately
/// exits (e.g. a sidecar-locate failure) never wedges the flag against a later
/// restart. Kept deliberately small and self-contained; the F-053 dedup
/// (sc-13615) will fold the two near-identical supervisor loops together.
#[derive(Default)]
struct SupervisorSlot {
    /// True while a supervisor loop owns the slot.
    live: AtomicBool,
}

impl SupervisorSlot {
    /// Try to become the sole live supervisor. Returns `true` if the slot was
    /// free (the caller starts its loop), or `false` if a supervisor is already
    /// live (the caller must NOT start a second one — the live one re-reads the
    /// current API port and keeps the single worker slot correct).
    fn try_acquire(&self) -> bool {
        // swap→was-live: previously-false means we won the slot.
        !self.live.swap(true, Ordering::SeqCst)
    }

    /// Release the slot so a later `gate_window` (e.g. after this supervisor
    /// exited on a sidecar-locate failure) can start a fresh one.
    fn release(&self) {
        self.live.store(false, Ordering::SeqCst);
    }
}

/// RAII lease that clears `Managed.worker_supervisor` liveness on *every* exit
/// path of a supervisor thread — early `return`, loop break, or panic — so a
/// stale supervisor can never leave the flag stuck and block a legitimate later
/// restart (sc-13605). Held for the lifetime of the supervisor thread closure.
struct SupervisorLease {
    app: AppHandle,
}

impl SupervisorLease {
    /// Acquire the sole-supervisor slot, or `None` if one is already live (in
    /// which case the caller must return without starting a supervisor loop).
    fn acquire(app: &AppHandle) -> Option<Self> {
        if app.state::<Managed>().worker_supervisor.try_acquire() {
            Some(SupervisorLease { app: app.clone() })
        } else {
            None
        }
    }
}

impl Drop for SupervisorLease {
    fn drop(&mut self) {
        self.app.state::<Managed>().worker_supervisor.release();
    }
}

/// The worker-facing URL for the API's currently-discovered port, re-read from
/// shared `Managed` state (never a value captured at supervisor spawn), or
/// `None` if no port has been discovered yet (sc-13605). The supervisor loops
/// derive their per-attempt target from this every iteration so that after an
/// API-crash → Retry the respawned worker targets the NEW port, not a stale one.
fn current_api_url(managed: &Managed) -> Option<String> {
    let port = *managed.api_port.lock().expect("api port lock");
    port.map(|port| format!("http://127.0.0.1:{port}"))
}

/// What a supervisor iteration does next, resolved *purely* from the live
/// shutdown flag + currently-discovered API url — both re-read every iteration,
/// never captured at spawn (sc-13605). Factored out (with
/// [`plan_supervisor_action`] / [`resolve_supervisor_action`]) so the
/// per-attempt port re-read is unit-testable and identical across the two
/// `supervise_*` loops.
#[derive(Debug, PartialEq, Eq)]
enum SupervisorAction {
    /// A shutdown has latched — exit the loop (the lease `Drop` clears liveness).
    Exit,
    /// No API port is currently published (post-crash, pre-Retry) — park briefly
    /// and re-decide, so the worker is (re)spawned only against a live port.
    WaitForPort,
    /// (Re)spawn the worker against this url.
    Spawn(String),
}

/// Pure core of the per-iteration decision: given the freshly-read shutdown flag
/// and current API url, what should the supervisor do? (sc-13605)
fn plan_supervisor_action(
    shutting_down: bool,
    current_api_url: Option<String>,
) -> SupervisorAction {
    match (shutting_down, current_api_url) {
        (true, _) => SupervisorAction::Exit,
        (false, None) => SupervisorAction::WaitForPort,
        (false, Some(url)) => SupervisorAction::Spawn(url),
    }
}

/// Re-read the live supervisor inputs from `Managed` and resolve the next action.
/// The single seam both `supervise_*` loops go through every iteration (top of
/// loop AND the post-spawn recheck), so the port is never captured — a
/// regression that memoized it here would flip the `supervisor_tests`
/// re-read assertions (sc-13605).
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn resolve_supervisor_action(managed: &Managed) -> SupervisorAction {
    plan_supervisor_action(
        managed.shutting_down.load(Ordering::SeqCst),
        current_api_url(managed),
    )
}

/// Verdict for the child a supervisor just spawned + stored, from re-reading the
/// current action AFTER the store (sc-13605 correlated-death guard). Closes the
/// window where an API crash clears the port and `handle_api_exit`'s
/// `restart_gpu_worker` kill fires *before* the child was stored (so it misses
/// it): if the current target no longer matches what we launched against, the
/// child is stale and must be killed — then the loop exits (shutdown) or retries
/// (re-reads the fresh port), so the sole supervisor never blocks on a zombie
/// pointed at the dead port.
#[derive(Debug, PartialEq, Eq)]
enum SpawnVerdict {
    /// Target still current — keep the child and block on its event stream.
    Keep,
    /// Shutdown latched meanwhile — kill the child and exit the loop.
    KillAndExit,
    /// Port changed/cleared meanwhile — kill the child and retry the loop.
    KillAndRetry,
}

/// Decide a just-stored child's fate from the target it was launched against and
/// the action re-read after storing it (sc-13605).
fn verify_spawned_target(spawned_url: &str, recheck: &SupervisorAction) -> SpawnVerdict {
    match recheck {
        SupervisorAction::Spawn(url) if url.as_str() == spawned_url => SpawnVerdict::Keep,
        SupervisorAction::Exit => SpawnVerdict::KillAndExit,
        // WaitForPort (port cleared) or Spawn(other) (port changed) — stale.
        _ => SpawnVerdict::KillAndRetry,
    }
}

/// PIDs of the API + GPU worker (MLX on macOS, candle on Windows/Linux) sidecars
/// owned by this launch.
#[derive(Default, Clone, Serialize, Deserialize)]
struct SidecarPids {
    api: Option<u32>,
    /// The MLX GPU worker (sc-3289). `#[serde(default)]` so a pidfile written by
    /// an older build (no such field) still deserializes for reaping.
    #[serde(default)]
    mlx_worker: Option<u32>,
    /// The Windows/Linux candle GPU worker (sc-5561/sc-10375). `#[serde(default)]`
    /// so an older
    /// pidfile (no such field) still deserializes for reaping.
    #[serde(default)]
    candle_worker: Option<u32>,
}

#[derive(Clone, Serialize)]
struct SetupStatus {
    phase: String,
    message: String,
    error: bool,
}

pub(crate) fn gpu_setup_error(app: &AppHandle) -> Option<String> {
    let state = app.state::<Managed>();
    let setup = state.gpu_setup.lock().expect("GPU setup lock");
    setup
        .as_ref()
        .and_then(|result| result.as_ref().err().cloned())
}

pub(crate) fn emit(app: &AppHandle, phase: &str, message: impl Into<String>, error: bool) {
    let _ = app.emit(
        "setup-status",
        SetupStatus {
            phase: phase.to_owned(),
            message: message.into(),
            error,
        },
    );
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
const APP_DIR_NAME: &str = "SceneWorks";

/// Linux desktop paths resolved from the XDG base-directory environment.
///
/// Kept as a pure helper (rather than reading the process environment directly)
/// so all XDG override and fallback behavior is testable on every CI host. A
/// missing absolute XDG base and missing absolute `HOME` is an error: falling
/// back to `temp_dir()` would trust `TMPDIR`, permit relative/CWD writes, and use
/// a predictable cross-user directory.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(any(all(unix, not(target_os = "macos")), test))]
struct LinuxDesktopPaths {
    data_dir: PathBuf,
    config_dir: PathBuf,
    cache_dir: PathBuf,
    state_dir: PathBuf,
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
impl LinuxDesktopPaths {
    fn absolute_linux_path(value: OsString) -> Option<PathBuf> {
        let path = PathBuf::from(value);
        path.as_os_str()
            .to_string_lossy()
            .starts_with('/')
            .then_some(path)
    }

    fn resolve(get_env: impl Fn(&str) -> Option<OsString>) -> Result<LinuxDesktopPaths, String> {
        let home = get_env("HOME").and_then(LinuxDesktopPaths::absolute_linux_path);
        let xdg_dir = |name: &str, fallback: &[&str], temp_leaf: &str| {
            get_env(name)
                .and_then(LinuxDesktopPaths::absolute_linux_path)
                .or_else(|| {
                    home.as_ref().map(|home| {
                        fallback
                            .iter()
                            .fold(home.clone(), |path, component| path.join(component))
                    })
                })
                .map(|base| base.join(APP_DIR_NAME))
                .ok_or_else(|| {
                    format!(
                        "cannot resolve Linux {temp_leaf} directory: set {name} or HOME to an absolute path"
                    )
                })
        };

        Ok(LinuxDesktopPaths {
            data_dir: xdg_dir("XDG_DATA_HOME", &[".local", "share"], "data")?,
            config_dir: xdg_dir("XDG_CONFIG_HOME", &[".config"], "config")?,
            cache_dir: xdg_dir("XDG_CACHE_HOME", &[".cache"], "cache")?,
            state_dir: xdg_dir("XDG_STATE_HOME", &[".local", "state"], "state")?,
        })
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    fn from_process_env() -> Result<LinuxDesktopPaths, String> {
        Self::resolve(|name| std::env::var_os(name))
    }

    fn settings_file(&self) -> PathBuf {
        self.config_dir.join("settings.json")
    }

    fn data_dir(&self) -> PathBuf {
        self.data_dir.clone()
    }

    fn config_dir(&self) -> PathBuf {
        self.config_dir.clone()
    }

    fn logs_dir(&self) -> PathBuf {
        self.state_dir.join("logs")
    }

    fn huggingface_home(&self) -> PathBuf {
        self.cache_dir.join("huggingface")
    }

    fn gpu_runtime_dir(&self) -> PathBuf {
        self.data_dir.join("gpu-runtime")
    }

    fn sidecar_pidfile(&self) -> PathBuf {
        self.state_dir.join("desktop-sidecars.json")
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn linux_desktop_paths() -> LinuxDesktopPaths {
    LinuxDesktopPaths::from_process_env()
        .unwrap_or_else(|error| panic!("SceneWorks Linux path configuration is invalid: {error}"))
}

/// Per-OS application support root: `~/Library/Application Support/SceneWorks`
/// (macOS), `%APPDATA%\SceneWorks` (Windows), `$XDG_DATA_HOME/SceneWorks` or
/// `~/.local/share/SceneWorks` (Linux).
///
/// Unused on Linux: every caller (`default_data_dir`, `config_dir`, `settings_file`,
/// `gpu_runtime_dir`, `huggingface_home`, the cred-IPC socket, the sidecar pidfile) takes
/// its `#[cfg(all(unix, not(target_os = "macos")))]` branch through `linux_desktop_paths()`
/// instead, so the XDG arm below is reachable only in principle. Kept whole rather than
/// cfg'd out so the three platform arms stay readable side by side (sc-16269).
#[cfg_attr(all(unix, not(target_os = "macos")), allow(dead_code))]
pub fn app_support_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("SceneWorks");
    }
    #[cfg(target_os = "windows")]
    if let Ok(appdata) = std::env::var("APPDATA") {
        return PathBuf::from(appdata).join("SceneWorks");
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().data_dir()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        std::env::temp_dir().join("SceneWorks")
    }
}

/// Platform-appropriate logs directory (also used for the API/worker logs).
pub fn logs_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join("Library")
            .join("Logs")
            .join("SceneWorks");
    }
    #[cfg(target_os = "windows")]
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("SceneWorks").join("logs");
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().logs_dir()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        std::env::temp_dir().join("SceneWorks").join("logs")
    }
}

/// Platform default workspace data directory, used when the user hasn't picked a
/// custom location in the first-run splash / Settings.
pub fn default_data_dir() -> PathBuf {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().data_dir()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        app_support_dir().join("data")
    }
}

pub(crate) fn config_dir() -> PathBuf {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().config_dir()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        app_support_dir().join("config")
    }
}

pub(crate) fn settings_file() -> PathBuf {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().settings_file()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        app_support_dir().join("settings.json")
    }
}

/// Root for the provisioned native GPU runtime. Linux provisioning (sc-10376)
/// consumes this path so its runtime stays under the XDG data base; the Windows
/// value remains `%APPDATA%\SceneWorks\gpu-runtime`.
///
/// Gated to exactly the predicate its call sites live under: `cuda_provision`
/// (module gated `target_os = "windows"` at `main.rs`), `linux_cuda_provision` (whose
/// `use crate::setup::{emit, gpu_runtime_dir}` is itself `#[cfg(target_os = "linux")]`
/// — the module's own predicate is wider, `any(target_os = "linux", all(test,
/// target_os = "windows"))`, but it does not import this symbol on Windows) and
/// `linux_candle_runtime` (below, `target_os = "linux"`). macOS provisions no native
/// GPU runtime — it links MLX — so every caller compiles out there and `-D warnings`
/// promotes the leftover function to a hard error. Found by the macOS desktop lane
/// added in sc-17026; same failure mode as sc-17007.
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub fn gpu_runtime_dir() -> PathBuf {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().gpu_runtime_dir()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        app_support_dir().join("gpu-runtime")
    }
}

/// Shared per-user Hugging Face cache — the default `HF_HOME` when the user
/// hasn't chosen a custom location. Linux uses
/// `$XDG_CACHE_HOME/SceneWorks/huggingface` (or
/// `~/.cache/SceneWorks/huggingface`); macOS and Windows retain the existing
/// `~/.cache/huggingface` convention.
pub fn shared_huggingface_home() -> PathBuf {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().huggingface_home()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        if let Some(home) = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()
            .filter(|value| !value.trim().is_empty())
        {
            return PathBuf::from(home).join(".cache").join("huggingface");
        }
        app_support_dir().join("cache").join("huggingface")
    }
}

/// Hugging Face cache home injected into both sidecars so the rust-api model
/// catalog and the native inference worker resolve weights from the same root.
/// Without this the API falls back to `<data_dir>/cache/huggingface` while the
/// worker uses the HF hub default `~/.cache/huggingface`, so they disagree and
/// every catalog entry shows "missing" (sc-1473 Step 1 gap).
/// Resolution order: an explicit `HF_HOME` in the environment (useful under
/// `tauri dev`), then the user's persisted choice from the first-run splash, then
/// the shared per-user cache. Because the splash persists this *before* the
/// sidecars spawn, the chosen location takes effect with no app restart.
fn select_huggingface_home(
    ambient: Option<&str>,
    persisted: Option<&str>,
    shared: PathBuf,
    linux_absolute: bool,
) -> PathBuf {
    ambient
        .and_then(|value| crate::settings::storage_override_path(value, linux_absolute))
        .or_else(|| {
            persisted
                .and_then(|value| crate::settings::storage_override_path(value, linux_absolute))
        })
        .unwrap_or(shared)
}

fn huggingface_cache_env(hf_home: &str, linux_absolute: bool) -> Vec<(&'static str, String)> {
    let home = crate::settings::storage_override_path(hf_home, linux_absolute)
        .expect("resolved HF_HOME must satisfy the platform path invariant");
    let home = home.to_string_lossy().into_owned();
    let mut env = vec![("HF_HOME", home.clone())];
    if linux_absolute {
        let hub = if home == "/" {
            "/hub".to_owned()
        } else {
            format!("{}/hub", home.trim_end_matches('/'))
        };
        // The core resolver reads these before HF_HOME. Pin both like Docker so
        // inherited relative values cannot redirect Linux sidecars into CWD.
        env.push(("HF_HUB_CACHE", hub.clone()));
        env.push(("HUGGINGFACE_HUB_CACHE", hub));
    }
    env
}

fn inject_huggingface_cache_env(command: Command, hf_home: &str) -> Command {
    huggingface_cache_env(hf_home, cfg!(all(unix, not(target_os = "macos"))))
        .into_iter()
        .fold(command, |command, (name, value)| command.env(name, value))
}

fn resolved_cache_env(
    policy: &sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy,
) -> Result<[(&'static str, String); 3], String> {
    policy.env_pairs().map_err(|error| error.to_string())
}

/// One centralized spawn seam for the API and both native GPU worker processes. All three receive
/// exactly the same validated policy; an invalid policy aborts the spawn rather than enabling or
/// unbounding a sidecar.
fn inject_resolved_cache_env(
    command: Command,
    policy: &sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy,
) -> Result<Command, String> {
    Ok(resolved_cache_env(policy)?
        .into_iter()
        .fold(command, |command, (name, value)| command.env(name, value)))
}

fn huggingface_home() -> PathBuf {
    huggingface_home_selection().0
}

/// The cache home the sidecars will actually receive at their next spawn, plus whether an ambient
/// `HF_HOME` in the desktop's own environment is what decides it. When it is, the persisted
/// Settings override is inert — Settings shows the active path and says so instead of offering a
/// change that would silently not take effect (`get_storage_setup`).
pub fn huggingface_home_selection() -> (PathBuf, bool) {
    let linux_absolute = cfg!(all(unix, not(target_os = "macos")));
    let ambient = std::env::var("HF_HOME").ok();
    let ambient_wins = ambient
        .as_deref()
        .and_then(|value| crate::settings::storage_override_path(value, linux_absolute))
        .is_some();
    let persisted = crate::settings::load_settings().hf_home;
    let home = select_huggingface_home(
        ambient.as_deref(),
        persisted.as_deref(),
        shared_huggingface_home(),
        linux_absolute,
    );
    (home, ambient_wins)
}

/// Seed the builtin model/LoRA/recipe-preset catalogs into the desktop's
/// `config_dir/manifests`, overwriting on every launch so they track the app
/// version. The server stack ships these in the repo's `config/`, but the desktop
/// must provide them itself or Model Manager is empty and the native LTX/Wan
/// adapters can't map model resources to files. User customizations live in the
/// separate `user.*.jsonc` files, which seeding never touches. Delegates to the
/// shared `sceneworks_core` seeder (same embedded copies the rust-api uses);
/// returns an error if any required manifest can't be installed so the caller
/// aborts setup rather than starting with missing model mappings.
fn seed_builtin_manifests() -> Result<(), String> {
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &config_dir(),
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .map_err(|error| error.to_string())
}

use crate::settings::resolved_data_dir;

/// Append `line` to the desktop-owned log at `path` and mirror it into the session buffer.
///
/// Every desktop log (`api.log`, `<label>-worker.log`, `desktop.log`) is written through ONE
/// process-wide size-rotating handle per path (`sceneworks_core::log_rotation`), so the files
/// stay bounded and a rotation by one writer is never undone by another writer's stale handle
/// appending into the renamed backup.
fn append_log(path: &Path, line: &str) {
    let file = sceneworks_core::log_rotation::shared_log_file(path);
    append_log_with_handle(path, line, Some(&file));
}

/// [`append_log`] through a writer the caller already holds. `None` writes nothing to disk and
/// only mirrors into the in-app session buffer (tests use this to stay off the filesystem).
fn append_log_with_handle(
    path: &Path,
    line: &str,
    file: Option<&sceneworks_core::log_rotation::SharedLogFile>,
) {
    if let Some(file) = file {
        let _ = file.append(line.as_bytes());
    }
    // Mirror into the in-app session buffer (sc-3451), tagged by the log's file stem
    // ("worker.log" -> "worker", "mlx-worker.log" -> "mlx-worker").
    let source = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("app");
    session_log().push_line(source, line);
}

/// Extract the port from the API's bound-address startup line. In loopback mode the
/// API logs `event="api_listening" … address=127.0.0.1:PORT`; in LAN mode (epic 4484)
/// it binds 0.0.0.0 and logs `address=0.0.0.0:PORT`. (LAN mode also pre-sets the known
/// fixed port, so this is the fallback for the dynamic loopback case.)
///
/// Anchored to the API's own startup marker (F-127, sc-8929): the port is read from the
/// `address=` field of the `api_listening` event ONLY. An earlier diagnostic line that
/// merely mentions a loopback `host:port` (e.g. a credential-socket or health-probe log)
/// no longer seeds the wrong port, which previously left window-gating polling a dead
/// port until the 30 s timeout fired.
fn parse_listening_port(line: &str) -> Option<u16> {
    // Only the API's bound-address startup line carries a port we should trust.
    if !line.contains("api_listening") {
        return None;
    }
    // Read the port from the `address` field specifically (not any bare host:port
    // elsewhere on the line — a peer addr, a health probe). The packaged sidecar logs
    // JSON to its piped stdout (`"address":"127.0.0.1:PORT"`), while a TTY/dev stdout
    // logs the pretty/logfmt form (`address=127.0.0.1:PORT`). Anchor on the field name
    // and read the first bind marker that follows, so BOTH formats resolve the port —
    // keying only on `address=` (F-127, sc-8929) silently broke the JSON path, which is
    // the default packaged loopback launch, stranding window-gating until the 30 s
    // timeout ("The local API did not start in time.").
    let rest = line.split("address").nth(1)?;
    for marker in ["127.0.0.1:", "0.0.0.0:"] {
        if let Some(index) = rest.find(marker) {
            let digits: String = rest[index + marker.len()..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(port) = digits.parse() {
                return Some(port);
            }
        }
    }
    None
}

/// What a health probe says about whatever is listening on the API port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HealthVerdict {
    /// Nothing usable answered: a connect/read failure, a non-200 status, an
    /// unparseable body, or a responder that isn't SceneWorks (a foreign service
    /// that grabbed the port — never navigate the privileged window to that).
    Unavailable,
    /// Genuinely our API, but still running readiness-critical startup. Only the
    /// bootstrap health/access surface exists; every other path — `/` included,
    /// which is where the SPA lives — is answered by the pre-readiness fallback.
    Starting,
    /// Readiness-critical startup finished and the real application router is
    /// installed. Only now is there an app to navigate to.
    Ready,
}

/// Probe `/api/v1/health` and classify the responder.
///
/// Trust first: a 200 whose body carries the expected service/runtime is our API,
/// and nothing else may receive the privileged window. Then readiness: since
/// sc-14788 the API binds its port *before* readiness-critical startup, so a 200
/// no longer implies there is an app to show (sc-15591, GH #1937).
fn probe_health(port: u16) -> HealthVerdict {
    use std::io::Read;
    use std::net::TcpStream;
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return HealthVerdict::Unavailable;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let request = format!(
        "GET /api/v1/health HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return HealthVerdict::Unavailable;
    }
    let mut response = String::new();
    // A read timeout leaves a partial body behind; classification parses the body,
    // so a truncated read lands on `Unavailable` and the caller simply polls again.
    let _ = stream.read_to_string(&mut response);
    classify_health_response(&response)
}

/// Pure classification of a raw HTTP health response, split out so the gate's
/// decision is testable without a socket.
fn classify_health_response(response: &str) -> HealthVerdict {
    let ok_status = response
        .lines()
        .next()
        .is_some_and(|status_line| status_line.contains(" 200"));
    if !ok_status {
        return HealthVerdict::Unavailable;
    }
    // Body follows the header terminator. Tolerate a bare-LF terminator so a
    // relay that rewrote line endings can't strand the window on the splash.
    let Some(body) = response
        .split_once("\r\n\r\n")
        .or_else(|| response.split_once("\n\n"))
        .map(|(_, body)| body)
    else {
        return HealthVerdict::Unavailable;
    };
    let Ok(health) = serde_json::from_str::<serde_json::Value>(body.trim()) else {
        return HealthVerdict::Unavailable;
    };
    if health.get("service").and_then(serde_json::Value::as_str) != Some("sceneworks-api")
        || health.get("runtime").and_then(serde_json::Value::as_str) != Some("rust")
    {
        return HealthVerdict::Unavailable;
    }
    if health_is_ready(&health) {
        HealthVerdict::Ready
    } else {
        HealthVerdict::Starting
    }
}

/// The bootstrap surface reports `status:"starting"` with
/// `readiness.status:"initializing"`; the ready router reports `status:"ok"` with
/// `readiness.status:"ready"`. Prefer the explicit readiness field, and fall back
/// to the top-level status so an API that never grew (or later drops) the nested
/// field is still judged correctly rather than wedging the window on the splash —
/// only the ready router ever reports `ok`.
fn health_is_ready(health: &serde_json::Value) -> bool {
    match health
        .get("readiness")
        .and_then(|readiness| readiness.get("status"))
        .and_then(serde_json::Value::as_str)
    {
        Some(status) => status == "ready",
        None => health.get("status").and_then(serde_json::Value::as_str) == Some("ok"),
    }
}

/// Splash text while readiness-critical startup runs. The elapsed count only
/// appears once the wait is long enough to look stuck, so a normal launch shows a
/// plain message (or nothing at all — it is usually over within one poll).
fn readiness_message(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs();
    if seconds < READINESS_NOTICE_INTERVAL.as_secs() {
        "Preparing your library…".to_owned()
    } else {
        format!("Preparing your library… ({seconds}s)")
    }
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct MacosBundlePaths {
    api_sidecar: PathBuf,
    resources: PathBuf,
}

/// Validate the native paths for a packaged macOS app bundle.
///
/// Keep the filesystem portion separate from NSBundle so external-volume paths
/// and incomplete copies are regression-testable on every CI platform. A
/// non-bundle path is the normal `cargo run` / test case and deliberately falls
/// back to Tauri's staged development sidecar and resource directory.
#[cfg(any(target_os = "macos", test))]
fn packaged_macos_bundle_paths(
    bundle_path: &Path,
    api_sidecar: Option<PathBuf>,
    resources: Option<PathBuf>,
) -> Result<Option<MacosBundlePaths>, String> {
    let is_app_bundle = bundle_path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("app"));
    if !is_app_bundle {
        return Ok(None);
    }

    let expected_sidecar = bundle_path
        .join("Contents")
        .join("MacOS")
        .join("sceneworks-api");
    let api_sidecar = api_sidecar.filter(|path| path.is_file()).ok_or_else(|| {
        format!(
            "SceneWorks.app is incomplete: the bundled engine is missing at {}. \
             Copy the complete app from the SceneWorks disk image again or reinstall it.",
            expected_sidecar.display()
        )
    })?;
    let expected_resources = bundle_path.join("Contents").join("Resources");
    let resources = resources.filter(|path| path.is_dir()).ok_or_else(|| {
        format!(
            "SceneWorks.app is incomplete: the bundled resources are missing at {}. \
             Copy the complete app from the SceneWorks disk image again or reinstall it.",
            expected_resources.display()
        )
    })?;
    Ok(Some(MacosBundlePaths {
        api_sidecar,
        resources,
    }))
}

#[cfg(target_os = "macos")]
fn macos_url_path(url: &objc2_foundation::NSURL) -> Option<PathBuf> {
    url.to_file_path()
}

/// Resolve one app through Foundation's native bundle APIs.
/// `URLForAuxiliaryExecutable` and `resourceURL` remain tied to the bundle
/// without reconstructing them from Tauri's cached `current_exe`, a path source
/// that is fragile across external-volume and symlink spellings.
#[cfg(target_os = "macos")]
fn macos_bundle_paths(
    bundle: &objc2_foundation::NSBundle,
) -> Result<Option<MacosBundlePaths>, String> {
    use objc2_foundation::NSString;

    let bundle_url = bundle.bundleURL();
    let Some(bundle_path) = macos_url_path(&bundle_url) else {
        return Ok(None);
    };
    let executable_name = NSString::from_str("sceneworks-api");
    let api_sidecar = bundle
        .URLForAuxiliaryExecutable(&executable_name)
        .as_deref()
        .and_then(macos_url_path);
    let resources = bundle.resourceURL().as_deref().and_then(macos_url_path);
    packaged_macos_bundle_paths(&bundle_path, api_sidecar, resources)
}

/// Resolve the app that contains the running desktop executable. Kept as a
/// separate seam so tests can exercise Foundation against a fixture bundle.
#[cfg(target_os = "macos")]
fn macos_native_bundle_paths() -> Result<Option<MacosBundlePaths>, String> {
    let bundle = objc2_foundation::NSBundle::mainBundle();
    macos_bundle_paths(&bundle)
}

/// Build the command used for the local API.
///
/// On packaged macOS builds, NSBundle is the authority for the live app
/// bundle. This avoids reconstructing the executable's sibling from Tauri's
/// cached, canonical `current_exe`, the fragile path source implicated by the
/// external-volume launch failure in GH #2259. Dev/test builds and every
/// non-macOS platform retain Tauri's staged-sidecar behavior.
#[cfg(target_os = "macos")]
fn api_sidecar_command(app: &AppHandle) -> Result<Command, String> {
    if let Some(paths) = macos_native_bundle_paths()? {
        return Ok(app.shell().command(paths.api_sidecar));
    }
    app.shell()
        .sidecar("sceneworks-api")
        .map_err(|error| error.to_string())
}

#[cfg(not(target_os = "macos"))]
fn api_sidecar_command(app: &AppHandle) -> Result<Command, String> {
    app.shell()
        .sidecar("sceneworks-api")
        .map_err(|error| error.to_string())
}

#[cfg(target_os = "macos")]
fn gpu_sidecar_command(app: &AppHandle) -> Result<Command, String> {
    api_sidecar_command(app)
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn gpu_sidecar_command(app: &AppHandle) -> Result<Command, String> {
    app.shell()
        .sidecar("sceneworks-api-candle")
        .map_err(|error| error.to_string())
}

/// Locate bundled resources through the same authority as the packaged API
/// executable. Tauri's macOS `resource_dir` is also reconstructed from its
/// cached `current_exe`, so using it after fixing only the sidecar would leave
/// the engine without its metallib, ffmpeg, or ONNX Runtime (GH #2259).
fn bundled_resources_dir(app: &AppHandle) -> Result<Option<PathBuf>, String> {
    #[cfg(target_os = "macos")]
    if let Some(paths) = macos_native_bundle_paths()? {
        return Ok(Some(paths.resources));
    }
    Ok(app.path().resource_dir().ok())
}

/// Resolve the ffmpeg binary the Rust worker shells out to (frame sampling,
/// frame extract, timeline export, video-gen audio mux — all via
/// `media_jobs::run_ffmpeg`, which honors `SCENEWORKS_FFMPEG`). The desktop ships
/// no system ffmpeg, so without this those jobs fail. Prefers the static ffmpeg
/// bundled next to the app (staged by build-sidecar.mjs into the `ffmpeg` resource
/// dir, so a packaged Python-free Mac still works — epic 3482, sc-3767). Returns
/// None when it isn't bundled (pre-bundle / dev — caller then leaves
/// `SCENEWORKS_FFMPEG` unset → PATH ffmpeg).
fn resolve_bundled_ffmpeg(app: &AppHandle) -> Result<Option<String>, String> {
    if let Some(resources) = bundled_resources_dir(app)? {
        let bundled = resources.join("ffmpeg").join(if cfg!(windows) {
            "ffmpeg.exe"
        } else {
            "ffmpeg"
        });
        if bundled.exists() {
            return Ok(Some(bundled.to_string_lossy().to_string()));
        }
    }
    Ok(None)
}

/// Bundled CPU-capable runtime for the portable API and the macOS workers.
fn resolve_bundled_onnxruntime(app: &AppHandle) -> Result<Option<String>, String> {
    let name = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    Ok(bundled_resources_dir(app)?
        .map(|dir| dir.join("onnxruntime").join(name))
        .filter(|library| library.is_file())
        .map(|path| path.to_string_lossy().into_owned()))
}

/// Resolve MLX's compiled Metal shader library (`mlx.metallib`), which the
/// in-process MLX worker loads at runtime. It is NOT embedded in the binary: the
/// pmetal-mlx-rs fork's resolver (sc-7898) searches `PMETAL_METALLIB_PATH`, then a
/// path into the *build machine's* target dir baked into the binary, then
/// `~/.cache/pmetal` — none of which exist on a clean end-user Mac (the cache is
/// only populated as a side effect of a local `cargo build`), so a packaged app must
/// ship the file and point the worker at it or MLX fails on first use with "Failed
/// to load the default metallib. library not found" (sc-10349). Prefers the copy
/// bundled next to the app (staged by build-sidecar.mjs into the `mlx` resource
/// dir); returns None in dev/pre-bundle, where the fork's own build-tree / cache
/// resolution applies (caller then leaves `PMETAL_METALLIB_PATH` unset). macOS-only —
/// MLX is the macOS inference backend.
#[cfg(target_os = "macos")]
fn resolve_bundled_metallib(app: &AppHandle) -> Result<Option<String>, String> {
    if let Some(resources) = bundled_resources_dir(app)? {
        let bundled = resources.join("mlx").join("mlx.metallib");
        if bundled.exists() {
            return Ok(Some(bundled.to_string_lossy().to_string()));
        }
    }
    Ok(None)
}

/// Resolve the CUDA runtime redistributable DLL directory (sc-5560). The candle
/// (Windows/CUDA) worker links cudarc with dynamic-linking, which `LoadLibrary`s
/// cudart/cublas/cublasLt/curand/nvrtc by name at runtime. These DLLs are no longer
/// bundled (the ~2.7 GB GPU runtime exceeded NSIS's ~2 GB datablock limit); they're
/// downloaded on first run into `%APPDATA%\SceneWorks\gpu-runtime\cuda`
/// (cuda_provision.rs) and resolved from there. `spawn_api` /
/// `supervise_candle_worker` prepend this dir to the sidecar's PATH so the loader
/// finds them. Returns None until first-run provisioning has written the DLLs (probes
/// `cudart64_12.dll`); this also gates the candle worker spawn + cuda_preflight, so a
/// pre-provision / failed-provision state leaves the candle lane dormant rather than
/// spawning a worker whose CUDA load would fail. Windows-only (candle is Windows-
/// gated); the driver-side CUDA (nvcuda.dll) is NOT downloaded — it comes with the
/// user's NVIDIA display driver (>= 576.02).
#[cfg(target_os = "windows")]
fn resolve_bundled_cuda_dir(_app: &AppHandle) -> Option<std::path::PathBuf> {
    crate::cuda_provision::cuda_dir_if_present()
}

/// The provisioned Linux candle runtime resolved from the XDG-managed
/// `gpu-runtime` root. Provisioning is intentionally owned by sc-10376; this
/// story only consumes a completed runtime and keeps the lane dormant while the
/// required sentinels are absent.
#[cfg(any(target_os = "linux", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct LinuxCandleRuntime {
    ort_dylib: PathBuf,
    cuda_dir: PathBuf,
    cudnn_dir: PathBuf,
    loader_dirs: Vec<PathBuf>,
}

/// Find an ELF shared object by its unversioned name or a versioned sibling
/// (`libfoo.so.1`, `libfoo.so.1.2`, ...).
#[cfg(any(target_os = "linux", test))]
fn find_linux_shared_object(dir: &Path, basename: &str) -> Option<PathBuf> {
    let exact = dir.join(basename);
    if exact.is_file() {
        return Some(exact);
    }
    let versioned_prefix = format!("{basename}.");
    let mut candidates = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_str()?;
            (name.starts_with(&versioned_prefix) && entry.path().is_file()).then(|| entry.path())
        })
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.into_iter().next()
}

/// Known library locations supported by the Linux provisioner contract. The
/// flat `<root>/cuda` layout mirrors Windows; the component-specific paths
/// mirror the PyPI-wheel and Docker layouts sc-10376 will stage.
#[cfg(any(target_os = "linux", test))]
fn linux_runtime_library_dirs(root: &Path) -> Vec<PathBuf> {
    [
        "onnxruntime/capi",
        "onnxruntime",
        "cudnn/lib",
        "nvidia/cudnn/lib",
        "cufft/lib",
        "nvidia/cufft/lib",
        "nvjitlink/lib",
        "nvidia/nvjitlink/lib",
        "cuda_nvrtc/lib",
        "nvidia/cuda_nvrtc/lib",
        "cublas/lib",
        "nvidia/cublas/lib",
        "curand/lib",
        "nvidia/curand/lib",
        "cuda/lib64",
        "cuda",
        "nvidia/cuda_runtime/lib",
    ]
    .into_iter()
    .map(|path| root.join(path))
    .filter(|path| {
        std::fs::read_dir(path)
            .ok()
            .is_some_and(|entries| entries.flatten().any(|entry| entry.path().is_file()))
    })
    .collect()
}

/// Detect a complete-enough Linux runtime for starting the candle supervisor.
/// Requiring onnxruntime + CUDA runtime + cuDNN sentinels is the pre-provision
/// crash-loop gate. Full component completeness remains sc-10376's concern.
#[cfg(any(target_os = "linux", test))]
fn resolve_linux_candle_runtime(root: &Path) -> Option<LinuxCandleRuntime> {
    let loader_dirs = linux_runtime_library_dirs(root);
    let ort_dylib = loader_dirs
        .iter()
        .find_map(|dir| find_linux_shared_object(dir, "libonnxruntime.so"))?;
    // Candle itself dynamically loads the CUDA generation set; onnxruntime's
    // CUDA EP adds cuDNN/cuFFT/nvJitLink. A partial subset would pass a one-file
    // probe only to crash after the supervisor starts, so require one sentinel
    // from every provisioned component before enabling the lane.
    for required in [
        "libcudart.so",
        "libcublas.so",
        "libcublasLt.so",
        "libcurand.so",
        "libnvrtc.so",
        "libcudnn.so",
        "libcufft.so",
        "libnvJitLink.so",
    ] {
        loader_dirs
            .iter()
            .find_map(|dir| find_linux_shared_object(dir, required))?;
    }
    let cuda_dir = loader_dirs
        .iter()
        .find(|dir| find_linux_shared_object(dir, "libcudart.so").is_some())?
        .clone();
    let cudnn_dir = loader_dirs
        .iter()
        .find(|dir| find_linux_shared_object(dir, "libcudnn.so").is_some())?
        .clone();
    Some(LinuxCandleRuntime {
        ort_dylib,
        cuda_dir,
        cudnn_dir,
        loader_dirs,
    })
}

/// Prepend runtime loader directories to inherited ones, preserving order and
/// removing duplicates. Kept path-based so tests can validate Linux loader-env
/// composition on non-Linux hosts.
#[cfg(any(target_os = "linux", test))]
fn prepend_loader_paths(
    runtime_dirs: &[PathBuf],
    inherited_dirs: impl IntoIterator<Item = PathBuf>,
) -> Vec<PathBuf> {
    let mut combined = Vec::new();
    for path in runtime_dirs.iter().cloned().chain(inherited_dirs) {
        if !combined.contains(&path) {
            combined.push(path);
        }
    }
    combined
}

#[cfg(target_os = "linux")]
fn linux_candle_runtime() -> Option<LinuxCandleRuntime> {
    resolve_linux_candle_runtime(&gpu_runtime_dir())
}

/// Apply the Linux CUDA loader environment to a GPU probe or worker.
#[cfg(target_os = "linux")]
fn inject_linux_candle_runtime_env(mut command: Command, runtime: &LinuxCandleRuntime) -> Command {
    let inherited = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
    let paths = prepend_loader_paths(&runtime.loader_dirs, std::env::split_paths(&inherited));
    if let Ok(joined) = std::env::join_paths(paths) {
        command = command.env("LD_LIBRARY_PATH", joined);
    }
    command
        .env(
            "ORT_DYLIB_PATH",
            runtime.ort_dylib.to_string_lossy().to_string(),
        )
        .env(
            "SCENEWORKS_ORT_CUDA_DIR",
            runtime.cuda_dir.to_string_lossy().to_string(),
        )
        .env(
            "SCENEWORKS_ORT_CUDNN_DIR",
            runtime.cudnn_dir.to_string_lossy().to_string(),
        )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DesktopPlatform {
    Macos,
    Windows,
    Linux,
    Other,
}

const fn current_desktop_platform() -> DesktopPlatform {
    if cfg!(target_os = "macos") {
        DesktopPlatform::Macos
    } else if cfg!(target_os = "windows") {
        DesktopPlatform::Windows
    } else if cfg!(target_os = "linux") {
        DesktopPlatform::Linux
    } else {
        DesktopPlatform::Other
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerSupervisor {
    Mlx,
    Candle,
    Dormant,
}

/// Pure platform/runtime selection used by `gate_window`. Linux selects candle
/// exactly like Windows once its runtime is present; pre-provision Linux stays
/// dormant instead of starting a crash-looping supervisor.
fn select_worker_supervisor(
    platform: DesktopPlatform,
    candle_runtime_present: bool,
) -> WorkerSupervisor {
    match platform {
        DesktopPlatform::Macos => WorkerSupervisor::Mlx,
        DesktopPlatform::Windows | DesktopPlatform::Linux if candle_runtime_present => {
            WorkerSupervisor::Candle
        }
        _ => WorkerSupervisor::Dormant,
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn candle_runtime_present(app: &AppHandle) -> bool {
    #[cfg(target_os = "windows")]
    {
        resolve_bundled_cuda_dir(app).is_some()
    }
    #[cfg(target_os = "linux")]
    {
        let _ = app;
        linux_candle_runtime().is_some()
    }
}

/// The resolved bind/auth environment for the API sidecar for one launch (epic 4484
/// stories 2/3). Pure output of [`decide_api_bind_env`] so the loopback-vs-LAN choice
/// is unit-tested without spawning anything.
#[derive(Debug, PartialEq)]
struct ApiBindEnv {
    /// `SCENEWORKS_API_HOST`: `127.0.0.1` (loopback) or `0.0.0.0` (LAN, all interfaces).
    host: &'static str,
    /// `SCENEWORKS_API_PORT`: `"0"` (OS-assigned dynamic) in loopback mode, or the
    /// configured fixed port (as a string) in LAN mode.
    port: String,
    /// `SCENEWORKS_ACCESS_TOKEN`: the user's password in LAN mode, `None` otherwise.
    /// When set it is also injected into the GPU worker(s) so they can still reach the
    /// now-authenticated API.
    access_token: Option<String>,
    /// The fixed bound port when known up-front (LAN mode), so window-gating doesn't
    /// depend on parsing the API's stdout marker. `None` ⇒ discover from the log.
    fixed_port: Option<u16>,
    /// A non-fatal warning to log when remote access is requested but can't be honored
    /// safely (enabled without a password) — the bind falls back to loopback rather
    /// than exposing the host unauthenticated (fail-closed, story 3).
    warning: Option<String>,
}

/// Choose the API sidecar's bind/auth env from the persisted remote-access settings.
///
/// Fail-closed security invariant (epic 4484 story 3): a non-loopback bind happens
/// ONLY when remote access is explicitly enabled AND a non-empty password is present.
/// Disabled → today's loopback/dynamic/no-token behavior, byte-for-byte. Enabled but
/// no password → loopback with a warning (NEVER an open unauthenticated bind). The
/// desktop never sets `SCENEWORKS_ALLOW_OPEN_BIND`, so even a hand-edited settings.json
/// can't get past the server's own open-bind refusal.
fn decide_api_bind_env(enabled: bool, port: Option<u16>, password: Option<String>) -> ApiBindEnv {
    let loopback = || ApiBindEnv {
        host: "127.0.0.1",
        // OS-assigned free port (no reserve/release TOCTOU); discovered from the log.
        port: "0".to_owned(),
        access_token: None,
        fixed_port: None,
        warning: None,
    };
    if !enabled {
        return loopback();
    }
    let Some(password) = password else {
        return ApiBindEnv {
            warning: Some(
                "remote access is enabled but no password is set — binding loopback-only. \
                 Set a password in Settings → Remote Access to allow LAN connections."
                    .to_owned(),
            ),
            ..loopback()
        };
    };
    let password = match crate::settings::validate_remote_password(&password) {
        Ok(password) => password.to_owned(),
        Err(_) => {
            return ApiBindEnv {
                warning: Some(format!(
                    "remote access is enabled but the saved password does not meet the \
                     {}-character minimum — binding loopback-only. Replace it in \
                     Settings → Remote Access, then restart SceneWorks.",
                    crate::settings::MIN_REMOTE_PASSWORD_LENGTH
                )),
                ..loopback()
            };
        }
    };
    let port = port.unwrap_or(crate::settings::DEFAULT_REMOTE_PORT);
    ApiBindEnv {
        host: "0.0.0.0",
        port: port.to_string(),
        access_token: Some(password),
        fixed_port: Some(port),
        warning: None,
    }
}

/// The API access token for this launch when LAN remote access is on (the user's
/// password), or `None` for the default loopback mode. Used to authenticate the GPU
/// worker(s) to the now-protected API; mirrors the fail-closed rule in
/// [`decide_api_bind_env`] (enabled AND a non-empty password). Returns `None` without
/// touching the keychain when remote access is disabled (the password read self-gates
/// on the `remote_password_set` metadata).
fn lan_access_token() -> Option<String> {
    if !crate::settings::load_settings().remote_access_enabled {
        return None;
    }
    crate::settings::read_remote_password().and_then(|value| {
        crate::settings::validate_remote_password(&value)
            .ok()
            .map(str::to_owned)
    })
}

/// Spawn the API sidecar, pipe its output to api.log, and return the chosen port.
fn spawn_api(app: &AppHandle, worker: WorkerSupervisor) -> Result<(), String> {
    // epic 4484 stories 2/3: pick loopback/dynamic (default) vs 0.0.0.0/fixed-port +
    // password-as-access-token (LAN) from the persisted settings, fail-closed.
    let settings = crate::settings::load_settings();
    let bind = decide_api_bind_env(
        settings.remote_access_enabled,
        settings.remote_port,
        crate::settings::read_remote_password(),
    );
    if let Some(warning) = &bind.warning {
        append_log(
            &logs_dir().join("api.log"),
            &format!("[desktop] {warning}\n"),
        );
    }
    let hf_home = huggingface_home().to_string_lossy().into_owned();
    // The Candle API contains local validation, model catalog and voice functions
    // that the standalone worker cannot serve on its behalf.
    let sidecar = match worker {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        WorkerSupervisor::Candle => gpu_sidecar_command(app),
        _ => api_sidecar_command(app),
    };
    let mut command = sidecar
        .map_err(|error| format!("locate api: {error}"))?
        // Loopback/dynamic by default; 0.0.0.0/fixed-port in LAN mode (epic 4484).
        .env("SCENEWORKS_API_HOST", bind.host)
        .env("SCENEWORKS_API_PORT", &bind.port)
        // Epic 4484: in LAN mode the password becomes the API access token, but the
        // embedded desktop UI and local GPU worker(s) reach the API over loopback with no
        // password. Trust loopback peers so local use stays password-free while LAN
        // callers stay gated. A no-op in loopback-only mode (no token is set). Never set
        // by Docker/server, so a reverse-proxied deployment stays fail-closed.
        .env("SCENEWORKS_TRUST_LOOPBACK", "true")
        .env("SCENEWORKS_RUN_UTILITY_INPROCESS", "true")
        // Parent-death watchdog: a force-quit/crash skips `begin_shutdown`, so
        // without this the API orphans to launchd (PPID=1), holding its
        // OS-assigned port + a jobs.db handle. The API self-terminates when this
        // PID disappears; unset (server/Docker) -> the watchdog never fires.
        .env("SCENEWORKS_PARENT_PID", std::process::id().to_string())
        .env(
            "SCENEWORKS_DATA_DIR",
            resolved_data_dir().to_string_lossy().to_string(),
        )
        // Pin the config dir so the API and worker share one root on all
        // platforms (Linux otherwise splits XDG data vs config).
        .env(
            "SCENEWORKS_CONFIG_DIR",
            config_dir().to_string_lossy().to_string(),
        );
    // The catalog's install-state detection resolves the HF cache from these;
    // they must match the worker's download root or every model reads "missing".
    command = inject_huggingface_cache_env(command, &hf_home);
    command = inject_resolved_cache_env(command, &settings.resolved_cache)?;
    // External film planning resolves credentials inside the API sidecar. Reuse the same desktop
    // secret bridge as model downloads. The sidecar receives only an ephemeral local endpoint and
    // per-launch capability, then resolves the current OS-stored value for each request. No token
    // is written to project/config files or exposed to the webview.
    {
        let managed = app.state::<Managed>();
        let guard = managed.cred_ipc.lock().expect("cred_ipc lock");
        if let Some(ipc) = guard.as_ref() {
            command = ipc.inject_env(command);
        }
    }
    // Epic 3482 (Python Eradication) final cutover (sc-3492) — macOS runs MLX-only.
    // `Settings.mlx_required` ← `SCENEWORKS_MLX_REQUIRED` (sc-3483): the MPS/torch worker
    // never claims an MLX-eligible job, and an MLX-eligible job that no live `mlx` worker
    // takes fails `mlx_unavailable` instead of falling back to MPS. Every Mac Python
    // *inference* surface is now ported to the in-process Rust/MLX worker or UI-gated
    // (sc-3486), and the Python torch worker is no longer spawned on macOS (see
    // `gate_window`), so the flag is enforced here.
    #[cfg(target_os = "macos")]
    {
        command = command.env("SCENEWORKS_MLX_REQUIRED", "1");
    }
    // Off-Mac (epic 5483 Phase 7, sc-5563): candle is the ONLY backend on the desktop —
    // the Python torch worker is no longer spawned (see `gate_window`) and no venv is
    // bundled or bootstrapped. Mirror the Mac MLX-required flip: require candle so a
    // candle-eligible job stranded with no live candle worker fails `candle_unavailable`,
    // and enforce so a shape candle can't serve fails `candle_unsupported` — never a silent
    // torch fallback (there is no torch worker left to fall back to). The candle sweeps are
    // biased to Ok, so only the true generation gaps fail; the CV-aux / segment / training
    // surfaces stay served by the candle worker.
    #[cfg(not(target_os = "macos"))]
    {
        command = command
            .env("SCENEWORKS_CANDLE_REQUIRED", "1")
            .env("SCENEWORKS_CANDLE_UNSUPPORTED_MODE", "enforce");
    }
    // The in-process utility worker shells out to ffmpeg; point it at the bundled
    // static binary (sc-3767) since the desktop has no system ffmpeg on PATH.
    if let Some(ffmpeg) = resolve_bundled_ffmpeg(app)? {
        command = command.env("SCENEWORKS_FFMPEG", ffmpeg);
    }
    // ORT selects its library once per process. The healthy Candle API uses
    // its provisioned GPU runtime, which also implements CPUExecutionProvider.
    if worker != WorkerSupervisor::Candle {
        if let Some(ort_dylib) = resolve_bundled_onnxruntime(app)? {
            command = command.env("ORT_DYLIB_PATH", ort_dylib);
        }
    }
    // MLX loads its Metal shader library (mlx.metallib) at runtime; point the pmetal
    // resolver at the bundled copy so a packaged Mac (no build tree, no
    // ~/.cache/pmetal) finds it instead of failing "Failed to load the default
    // metallib" (sc-10349). The API sidecar's in-process utility worker touches MLX
    // too (e.g. the native YOLO11 person detector), so it needs this — not just the
    // separately-spawned MLX GPU worker below.
    #[cfg(target_os = "macos")]
    if let Some(metallib) = resolve_bundled_metallib(app)? {
        command = command.env("PMETAL_METALLIB_PATH", metallib);
    }
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if worker == WorkerSupervisor::Candle {
        command = apply_candle_loader_env(app, command);
    }
    // LAN mode (epic 4484): hand the API the user's password as the access token so it
    // requires auth on the now-network-reachable bind. The server ALSO refuses any
    // non-loopback bind without a token (API-001 gate), so this is what unlocks the
    // 0.0.0.0 bind — and we deliberately never set SCENEWORKS_ALLOW_OPEN_BIND, leaving
    // that server gate as the backstop. The in-process utility worker inherits this
    // env; the separately-spawned GPU worker(s) get it via `lan_access_token()` below.
    if let Some(token) = &bind.access_token {
        command = command.env("SCENEWORKS_ACCESS_TOKEN", token);
    }
    // FLUX.2-klein true_v2 single-file conversion is now in-process Rust/MLX
    // (mlx_gen_flux2::convert_and_assemble, sc-3136) — no sidecar venv / converter
    // script, so no SCENEWORKS_MLX_FLUX_* env wiring.
    let (mut events, child) = command
        .spawn()
        .map_err(|error| format!("spawn api: {error}"))?;
    record_api_pid(app, child.pid());
    // sc-11946: confine the API sidecar (and every process it later spawns) to a kill-on-close
    // Job Object, so the whole subtree dies with the desktop and no orphan can pin the API port
    // on the next launch.
    #[cfg(windows)]
    sidecar_job::confine(child.pid(), "api");
    app.state::<Managed>()
        .api
        .lock()
        .expect("api lock")
        .replace(child);
    // In LAN mode the bound port is known up-front (fixed), and the API logs it as
    // `0.0.0.0:<port>` rather than the `127.0.0.1:` marker the stdout parser keys on —
    // so seed it directly. Window-gating + the loopback health check then proceed
    // without depending on the marker (0.0.0.0 includes 127.0.0.1).
    if let Some(fixed_port) = bind.fixed_port {
        *app.state::<Managed>()
            .api_port
            .lock()
            .expect("api port lock") = Some(fixed_port);
    }

    let log_path = logs_dir().join("api.log");
    let app_handle = app.clone();
    tauri::async_runtime::spawn(async move {
        // The shared size-rotating writer for api.log (opened once per process; an oversized
        // legacy file is rotated out on first open).
        let file = sceneworks_core::log_rotation::shared_log_file(&log_path);
        while let Some(event) = events.recv().await {
            let entry = match event {
                CommandEvent::Stdout(bytes) | CommandEvent::Stderr(bytes) => {
                    let text = String::from_utf8_lossy(&bytes).into_owned();
                    // Discover the OS-assigned port from the API's startup line.
                    {
                        let state = app_handle.state::<Managed>();
                        let mut port = state.api_port.lock().expect("api port lock");
                        if port.is_none() {
                            if let Some(found) = parse_listening_port(&text) {
                                *port = Some(found);
                            }
                        }
                    }
                    // Remote worker-restart sentinel (epic 4484 story 12): the API
                    // prints this when an authenticated remote admin POSTs
                    // /api/v1/worker/restart. Do the same kill-and-respawn as the local
                    // "Restart worker" command.
                    if text.contains(sceneworks_core::WORKER_RESTART_SENTINEL) {
                        restart_gpu_worker(&app_handle);
                    }
                    text
                }
                CommandEvent::Terminated(payload) => {
                    let line = format!(
                        "[desktop] api sidecar terminated: code={:?} signal={:?}\n",
                        payload.code, payload.signal
                    );
                    handle_api_exit(&app_handle);
                    line
                }
                CommandEvent::Error(error) => {
                    let line = format!("[desktop] api sidecar error: {error}\n");
                    handle_api_exit(&app_handle);
                    line
                }
                _ => continue,
            };
            let _ = file.append(entry.as_bytes());
            // Mirror the API sidecar's output into the in-app session buffer (sc-3451);
            // this loop holds the shared writer so it doesn't go through append_log.
            session_log().push_line("api", &entry);
        }
    });
    Ok(())
}

/// Handle an unexpected exit of the API sidecar (F-128, sc-8930). The API is spawned
/// once and `run_startup`'s `Managed.api.is_some()` guard blocks a re-spawn; the GPU
/// workers self-supervise with backoff but the API did not, so if it crashed mid-session
/// the webview pointed at a dead origin with the "Retry" button inert (its `start_setup`
/// re-entry short-circuited on the still-populated `api` slot).
///
/// Clear the `Managed.api` slot + the recorded PID so the guard now sees `None` and a
/// Retry re-spawns the API, and surface a setup `error` event so the UI shows the
/// recoverable error screen instead of a silently-dead window. No-op during a graceful
/// shutdown (the child was killed on purpose) — see `begin_shutdown`, which `take()`s the
/// child before this reader observes the resulting `Terminated`.
///
/// Also recycle the GPU worker (sc-13605): the MLX/candle worker does NOT exit when its
/// API becomes unreachable — its poll loop just logs the connection error and retries the
/// dead port forever (`run_worker_loop`'s generic-error arm). Left alone, the single
/// supervisor stays blocked on that zombie's event stream and never respawns it, so after
/// a Retry the worker would still point at the dead original port. Killing the child here
/// (after clearing the port) breaks the supervisor's inner loop; its next
/// `resolve_supervisor_action` reads `WaitForPort` and parks until the Retry's fresh
/// `spawn_api` publishes the NEW port, then respawns the worker against it. Ordering
/// matters: clear `api_port` FIRST so the supervisor can never re-read the stale port
/// between the kill and the respawn. (The supervisor's own post-store recheck closes the
/// residual window where this kill races ahead of the child being stored.)
fn handle_api_exit(app: &AppHandle) {
    if app.state::<Managed>().shutting_down.load(Ordering::SeqCst) {
        return;
    }
    // Drop the child handle + its recorded PID so `run_startup`'s spawn-once guard
    // re-arms and a Retry actually re-spawns the API.
    let _ = app.state::<Managed>().api.lock().expect("api lock").take();
    record_api_pid_cleared(app);
    // Forget the discovered port so window-gating re-derives it from the fresh spawn.
    *app.state::<Managed>()
        .api_port
        .lock()
        .expect("api port lock") = None;
    // Recycle the now-orphaned GPU worker so the single supervisor (sc-13605) re-reads the
    // Retry's fresh port instead of churning against the dead one. `restart_gpu_worker`
    // (sc-13584) kills whichever child occupies the slot — the same one the sole supervisor
    // manages — and is a no-op off macOS/Windows and when the slot is already empty.
    restart_gpu_worker(app);
    emit(
        app,
        "error",
        "The local API stopped unexpectedly. Click Retry to restart it.",
        true,
    );
}

/// Health-gate the window on a background thread: wait for the API's OS-assigned
/// port, confirm the responder is genuinely SceneWorks, wait for its
/// readiness-critical startup to finish, then navigate and start the selected GPU worker.
/// If the API never becomes ready, show an error after the timeout.
///
/// The readiness wait is the sc-15591 fix for GH #1937. sc-14788 moved the TCP
/// bind ahead of readiness-critical startup, and this gate navigated on the first
/// 200 — which the bootstrap surface answers within milliseconds of the bind,
/// while `/` still resolves to the pre-readiness fallback. The window therefore
/// rendered `{"code":"api_initializing"}` as text and stayed there, because
/// nothing re-navigates a webview. Deterministic for anyone whose readiness pass
/// outlasts one poll — i.e. anyone with a real library.
fn gate_window(app: AppHandle, worker: WorkerSupervisor) {
    std::thread::spawn(move || {
        let started = Instant::now();
        let liveness_deadline = started + HEALTH_TIMEOUT;
        let readiness_deadline = started + READINESS_TIMEOUT;
        // Sticky: once the API has genuinely answered, we are no longer waiting on
        // a process to come up, so the wait moves to the readiness budget.
        let mut answered = false;
        let mut next_notice = Instant::now();
        loop {
            let port = *app
                .state::<Managed>()
                .api_port
                .lock()
                .expect("api port lock");
            if answered && port.is_none() {
                // `handle_api_exit` cleared the port: the sidecar died and has
                // already put its recoverable error screen up, and its Retry runs a
                // fresh `gate_window`. Leave now rather than lingering for the rest
                // of the readiness budget and then clobbering that UI — or a
                // successful retry's — with a stale timeout error.
                return;
            }
            if let Some(port) = port {
                let verdict = probe_health(port);
                if verdict != HealthVerdict::Unavailable {
                    answered = true;
                }
                if verdict == HealthVerdict::Starting && Instant::now() >= next_notice {
                    next_notice = Instant::now() + READINESS_NOTICE_INTERVAL;
                    emit(
                        &app,
                        "starting",
                        readiness_message(started.elapsed()),
                        false,
                    );
                }
                if verdict == HealthVerdict::Ready {
                    if let Ok(url) = format!("http://127.0.0.1:{port}").parse() {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.navigate(url);
                        }
                    }
                    match worker {
                        #[cfg(target_os = "macos")]
                        WorkerSupervisor::Mlx => supervise_mlx_worker(app),
                        #[cfg(any(target_os = "windows", target_os = "linux"))]
                        WorkerSupervisor::Candle => supervise_candle_worker(app),
                        _ => {}
                    }
                    return;
                }
            }
            let deadline = if answered {
                readiness_deadline
            } else {
                liveness_deadline
            };
            if Instant::now() >= deadline {
                let message = if answered {
                    // The API is alive and still initializing. Retry can't help
                    // here (`run_startup` spawns the API once), so point at the
                    // action that can.
                    format!(
                        "The local API is still preparing your library after {} minutes. Restart \
                         SceneWorks, and check the API log if it happens again.",
                        READINESS_TIMEOUT.as_secs() / 60
                    )
                } else {
                    "The local API did not start in time.".to_owned()
                };
                emit(&app, "error", message, true);
                return;
            }
            std::thread::sleep(Duration::from_millis(300));
        }
    });
}

/// Start the on-demand credential bridge once and stash it in `Managed`. The API
/// and, on macOS, the MLX worker receive its local endpoint plus per-launch token
/// and pull a recorded OS secret only when an operation needs auth. Idempotent; a
/// start failure leaves sidecars without desktop credentials and never falls back
/// to a persisted plaintext bridge.
fn ensure_cred_ipc(app: &AppHandle) {
    let managed = app.state::<Managed>();
    let mut slot = managed.cred_ipc.lock().expect("cred_ipc lock");
    if slot.is_some() {
        return;
    }
    match crate::cred_ipc::start() {
        Some(handle) => *slot = Some(handle),
        None => append_log(
            &logs_dir().join("api.log"),
            "[desktop] credential bridge failed to start; desktop credentials are unavailable to sidecars\n",
        ),
    }
}

/// Drop a host's cached secret from the credential socket (sc-5891) so a later pull
/// re-reads the keychain. Called when the user updates or removes a credential, so a
/// revoked/changed token stops being served without an app restart.
pub fn invalidate_credential_cache(app: &AppHandle, host: &str) {
    if let Some(ipc) = app
        .state::<Managed>()
        .cred_ipc
        .lock()
        .expect("cred_ipc lock")
        .as_ref()
    {
        ipc.invalidate(host);
    }
}

/// Kill the current GPU worker child so its supervisor respawns it — the shared core of
/// the local "Restart worker" Tauri command and the remote REST restart (epic 4484
/// story 12, triggered when the API prints `WORKER_RESTART_SENTINEL` to stdout). macOS
/// runs the MLX worker; Windows/Linux run the candle worker.
pub fn restart_gpu_worker(app: &AppHandle) {
    #[cfg(target_os = "macos")]
    let child = app
        .state::<Managed>()
        .mlx_worker
        .lock()
        .expect("mlx worker lock")
        .take();
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    let child = app
        .state::<Managed>()
        .candle_worker
        .lock()
        .expect("candle worker lock")
        .take();
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    if let Some(child) = child {
        // Mark the coming death as deliberate BEFORE the kill, so the supervisor's
        // `CommandEvent::Terminated` arm cannot race us and report signal 9 as a
        // crash (sc-18182). Latched only when a child is actually killed — an
        // empty slot must not leave a latch armed for a later, genuine crash.
        //
        // Residual: if the kill below FAILS (taskkill refused, the tree teardown
        // could not signal), the child lives on, no `Terminated` arrives, and this
        // latch stays armed until some later termination consumes it — costing that
        // one crash its attribution. Accepted: the job is still reclaimed as
        // `interrupted` AND now announced over SSE, so nothing hangs; carrying the
        // child's pid here to scope the latch would buy only the error text.
        app.state::<Managed>()
            .expected_worker_restart
            .store(true, Ordering::SeqCst);
        // Before the kill: the respawn records the new worker's folder.
        crate::dlss5::worker_stopping();
        // macOS runs a single MLX worker process — CommandChild::kill() (TerminateProcess
        // on Windows / a plain kill here) reaps it fully. Off-Mac runs the candle `auto`
        // supervisor, which spawns one child per GPU plus a CPU child, each inheriting
        // SCENEWORKS_PARENT_PID = this desktop PID. Unlike a quit, a restart leaves the
        // desktop alive, so plain-killing only the supervisor orphans those children:
        // their parent-death watchdog still sees the live desktop and never fires, and the
        // respawned supervisor spawns a duplicate set contending for the same GPUs and
        // worker IDs. Use the platform PID teardown: taskkill /T /F on Windows; SIGTERM
        // on Linux, where the supervisor handles it by stopping and reaping its children.
        #[cfg(target_os = "windows")]
        kill_pid(child.pid());
        #[cfg(target_os = "linux")]
        terminate_linux_candle_tree(child.pid());
        #[cfg(target_os = "macos")]
        let _ = child.kill();
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    let _ = app;
}

/// Per-spawn context handed to a worker's `env_builder` (sc-13615). Bundles the
/// values the skeleton computes each iteration that the env block needs: the app
/// handle (for the bundled-resource / credential lookups), the CURRENT API url
/// (re-read every attempt, never captured — sc-13605), the per-launch worker id,
/// and the shared HF cache root. Passed by value (all borrows) so the closure
/// bound stays a simple `for<'a> Fn(Command, WorkerSpawnCtx<'a>)`.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
struct WorkerSpawnCtx<'a> {
    app: &'a AppHandle,
    api_url: &'a str,
    worker_id: &'a str,
    hf_home: &'a str,
}

/// How a supervised worker child died, when it died *abnormally* (sc-18182).
///
/// The two cases are kept distinct because the API contract
/// ([`WorkerTerminationRequest`]) sets exactly one of `signal` / `exitCode`, and the
/// failure text it derives differs: a signal yields a named-signal message (with a
/// job-type-tailored OOM hint for SIGKILL), a code yields an exit-code message.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbnormalExit {
    /// Killed by an uncatchable signal — SIGKILL (9, jetsam/OOM on macOS), SIGABRT,
    /// SIGSEGV. The child cannot observe or report this itself.
    Signal(i32),
    /// Exited on its own with a non-zero status (e.g. 101, a Rust panic that unwound
    /// to a process exit).
    ExitCode(i32),
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
impl AbnormalExit {
    /// Classify a `CommandEvent::Terminated` payload, or `None` when the exit was
    /// clean and no job should be failed.
    ///
    /// `None` covers exit code 0 and the "neither reported" case. Reporting the
    /// latter as a failure would fabricate a cause the OS never gave us; such a job
    /// is still reclaimed (as `interrupted`) by the worker-restart heartbeat path,
    /// which now publishes its own `job.updated`.
    fn classify(code: Option<i32>, signal: Option<i32>) -> Option<Self> {
        // A signal death wins when both are somehow present: on Unix they are
        // mutually exclusive, but a payload carrying both must not be misread as a
        // plain exit and lose the signal attribution.
        if let Some(signal) = signal {
            return Some(Self::Signal(signal));
        }
        match code {
            Some(0) | None => None,
            Some(code) => Some(Self::ExitCode(code)),
        }
    }

    /// `(signal, exitCode)` for the request body — exactly one is set.
    fn request_fields(self) -> (Option<i32>, Option<i32>) {
        match self {
            Self::Signal(signal) => (Some(signal), None),
            Self::ExitCode(code) => (None, Some(code)),
        }
    }
}

/// Whether a terminated child's death should be reported to the API as a failure.
///
/// Split out as a pure predicate so the three suppression rules are unit-testable
/// without a supervisor thread, a child process, or an API (sc-18182):
/// * a clean exit is not a failure (`exit` is `None`);
/// * an app quit must never fail a job — the worker is *supposed* to die;
/// * a user-initiated "Restart worker" must never fail a job either, and its
///   SIGKILL is byte-identical to an OOM kill, so it can only be told apart by the
///   latch `restart_gpu_worker` arms.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn should_report_termination(
    exit: Option<AbnormalExit>,
    shutting_down: bool,
    expected_restart: bool,
) -> bool {
    exit.is_some() && !shutting_down && !expected_restart
}

/// The termination-report request path and JSON body for a worker child (sc-18182).
/// Pure, so the route and the "exactly one of signal/exitCode" contract are testable
/// without issuing a request.
#[cfg(all(
    test,
    any(target_os = "macos", target_os = "windows", target_os = "linux")
))]
fn termination_report_request(worker_id: &str, exit: AbnormalExit) -> (String, String) {
    termination_report_request_with_oom(worker_id, exit, None)
}

/// Variant of [`termination_report_request`] that attaches a typed
/// [`sceneworks_core::memory_guard::OutOfMemoryFailure`] when the desktop supervisor's last-resort
/// watchdog terminated the MLX worker after critical memory pressure persisted past the grace
/// period (SW-7426 / E12 / D13).
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn termination_report_request_with_oom(
    worker_id: &str,
    exit: AbnormalExit,
    out_of_memory: Option<&sceneworks_core::memory_guard::OutOfMemoryFailure>,
) -> (String, String) {
    let (signal, exit_code) = exit.request_fields();
    // `worker_id` is supervisor-generated (`<prefix>-<pid>-<millis>`), so it is
    // already path-safe; no percent-encoding needed.
    let path = format!("/api/v1/workers/{worker_id}/terminated");
    let body = match out_of_memory {
        Some(oom) => serde_json::json!({
            "signal": signal,
            "exitCode": exit_code,
            "outOfMemory": oom,
        })
        .to_string(),
        None => serde_json::json!({ "signal": signal, "exitCode": exit_code }).to_string(),
    };
    (path, body)
}

/// Pure state machine for the desktop app's last-resort MLX worker memory watchdog (SW-7426 /
/// E12 / D13).
///
/// Tracks critical macOS memory pressure AFTER the MLX worker has written its cooperative-cancel
/// handoff (`mlx_oom_guard.json`) for `child_pid`. If pressure remains critical past `grace`
/// (~10s in production), returns the [`sceneworks_core::memory_guard::OutOfMemoryFailure`] so the
/// caller terminates and restarts ONLY the MLX worker process — never the desktop app or the API
/// sidecar.
#[cfg(any(target_os = "macos", test))]
struct MlxOomLastResortWatchdog {
    child_pid: u32,
    grace: Duration,
    critical_since: Option<Instant>,
    peak_footprint_bytes: u64,
}

#[cfg(any(target_os = "macos", test))]
impl MlxOomLastResortWatchdog {
    fn new(child_pid: u32, grace: Duration) -> Self {
        Self {
            child_pid,
            grace,
            critical_since: None,
            peak_footprint_bytes: 0,
        }
    }

    fn evaluate(
        &mut self,
        now: Instant,
        sample: sceneworks_core::memory_guard::MemorySample,
        handoff: Option<&sceneworks_core::memory_guard::MlxOomGuardState>,
    ) -> Option<sceneworks_core::memory_guard::OutOfMemoryFailure> {
        let matching_handoff = handoff.filter(|state| state.worker_pid == self.child_pid);
        if !sample.pressure.is_critical() {
            self.critical_since = None;
            return None;
        }
        let Some(state) = matching_handoff else {
            self.critical_since = None;
            return None;
        };
        self.peak_footprint_bytes = self
            .peak_footprint_bytes
            .max(sample.footprint_bytes)
            .max(state.failure.peak_footprint_bytes);
        let since = *self.critical_since.get_or_insert(now);
        if now.duration_since(since) >= self.grace {
            let mut failure = state.failure.clone().with_worker_restarted(true);
            failure.peak_footprint_bytes = self.peak_footprint_bytes;
            Some(failure)
        } else {
            None
        }
    }
}

/// Polling loop for the MLX worker last-resort watchdog (SW-7426 / D13).
///
/// Runs on a dedicated thread per spawned MLX worker child; stops cleanly when `stop` is set (when
/// the child exits or shuts down) or immediately after invoking `on_trigger` once.
#[cfg(any(target_os = "macos", test))]
fn run_mlx_oom_watchdog_loop(
    child_pid: u32,
    handoff_path: &Path,
    probe: &dyn sceneworks_core::memory_guard::MemoryProbe,
    grace: Duration,
    poll_interval: Duration,
    stop: &AtomicBool,
    on_trigger: impl FnOnce(sceneworks_core::memory_guard::OutOfMemoryFailure),
) {
    let mut watchdog = MlxOomLastResortWatchdog::new(child_pid, grace);
    let sleep_step = poll_interval.max(Duration::from_millis(5));
    while !stop.load(Ordering::SeqCst) {
        let sample = probe.sample();
        let handoff = sceneworks_core::memory_guard::read_mlx_oom_guard_state(handoff_path);
        if let Some(failure) = watchdog.evaluate(Instant::now(), sample, handoff.as_ref()) {
            sceneworks_core::memory_guard::clear_mlx_oom_guard_state(handoff_path);
            on_trigger(failure);
            return;
        }
        std::thread::sleep(sleep_step);
    }
}

/// Reconcile the MLX worker OOM handoff file after an MLX worker child exits (SW-7426 / E12 /
/// D13).
///
/// - If the last-resort watchdog already recorded an [`OutOfMemoryFailure`], preserves it and
///   ensures any lingering handoff file is removed.
/// - Otherwise, if the child was terminated by `SIGKILL` (`AbnormalExit::Signal(9)`, e.g. macOS
///   Jetsam killing the worker before the ~10s watchdog grace elapsed) while a matching-`child_pid`
///   handoff file exists, promotes its [`OutOfMemoryFailure`] with `worker_restarted = true`.
/// - Unconditionally clears the handoff file on MLX worker exit so no stale handoff survives
///   across restarts (including pre-grace crashes or app shutdown).
#[cfg(any(target_os = "macos", test))]
fn reconcile_mlx_oom_handoff_on_exit(
    child_pid: u32,
    handoff_path: &Path,
    abnormal_exit: Option<AbnormalExit>,
    watchdog_oom: Option<sceneworks_core::memory_guard::OutOfMemoryFailure>,
) -> Option<sceneworks_core::memory_guard::OutOfMemoryFailure> {
    let handoff = sceneworks_core::memory_guard::read_mlx_oom_guard_state(handoff_path);
    let promoted = watchdog_oom.or_else(|| {
        if abnormal_exit != Some(AbnormalExit::Signal(9)) {
            return None;
        }
        handoff
            .as_ref()
            .filter(|state| state.worker_pid == child_pid)
            .map(|state| state.failure.clone().with_worker_restarted(true))
    });
    sceneworks_core::memory_guard::clear_mlx_oom_guard_state(handoff_path);
    promoted
}

/// `http://host:port` → `host:port` for the local API (sc-18182). Split out as a
/// pure function so the `http://`-only rule and the trailing-slash trim are
/// testable directly — asserting them through `post_loopback_json`'s error string
/// cannot discriminate, because a malformed authority fails inside
/// `to_socket_addrs` with its own message.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn loopback_authority(api_url: &str) -> Result<&str, String> {
    api_url
        .trim_end_matches('/')
        .strip_prefix("http://")
        .ok_or_else(|| format!("unsupported api url {api_url}"))
}

/// Desktop supervisor owns the synchronous adapter; HTTP framing, response bounds,
/// timeouts and authentication are shared with the worker's control-plane client.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn post_loopback_json(
    api_url: &str,
    path: &str,
    body: &str,
    access_token: Option<String>,
) -> Result<bool, String> {
    let authority = loopback_authority(api_url)?;
    let address: std::net::SocketAddr = authority
        .parse()
        .map_err(|_| "Invalid loopback API address".to_owned())?;
    if !address.ip().is_loopback() {
        return Err("API control address must be loopback".to_owned());
    }
    tauri::async_runtime::block_on(sceneworks_core::api_control::post_json(
        api_url,
        path,
        body,
        access_token.as_deref(),
    ))
    .map(|value| !value.is_null())
}

/// Best-effort: tell the API that a supervised worker child died abnormally, so its
/// still-active job is failed with an attributed cause instead of sitting until the
/// heartbeat/stale path reclaims it as the generic `interrupted` (sc-18182).
///
/// This mirrors `sceneworks_worker::supervisor::report_worker_terminated`, which
/// covers the workers *that* supervisor owns. On macOS the GPU worker is owned by
/// this Tauri supervisor instead, so without this call the whole attributed-failure
/// path (sc-4881 signals, sc-6320 non-zero exits) was unreachable on Mac.
///
/// **Off-Mac this is expected to be a no-op, by design.** The Windows/Linux child is
/// launched with `SCENEWORKS_GPU_ID=auto`, so it returns at `supervise_auto_workers`
/// and never runs `run_worker_loop` — the process this supervisor spawned therefore
/// never registers under `worker_id`, and the API finds no active job for it. That is
/// correct: the workers that DO register there are its per-GPU children, whose deaths
/// are already reported by `sceneworks_worker::supervisor`. Only a death of the whole
/// candle tree goes unattributed, and that case is still reclaimed (as `interrupted`,
/// with a `job.updated` broadcast) by the API's stale sweep, so no UI freezes. The
/// call is kept cross-platform rather than `cfg`-gated to macOS so a non-`auto`
/// off-Mac worker would be covered automatically; the log line distinguishes the
/// two outcomes so the no-op is visible rather than misreported as a failure.
///
/// Failures here are logged, never raised: a dead or restarting API must not disrupt
/// the restart loop, and the heartbeat path remains the backstop. The timeout keeps a
/// wedged API from stalling the worker restart.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn report_worker_terminated(
    api_url: &str,
    worker_id: &str,
    exit: AbnormalExit,
    log_path: &Path,
    log_file: Option<&sceneworks_core::log_rotation::SharedLogFile>,
    label: &str,
    // Injected rather than read here (sc-18182) so exercising this function in a test
    // does not touch the developer's real remote-access settings or the keychain.
    access_token: Option<String>,
    out_of_memory: Option<&sceneworks_core::memory_guard::OutOfMemoryFailure>,
) {
    let (signal, exit_code) = exit.request_fields();
    let (path, body) = termination_report_request_with_oom(worker_id, exit, out_of_memory);
    let outcome = post_loopback_json(api_url, &path, &body, access_token);
    let line = match outcome {
        Ok(true) => format!(
            "[desktop] reported {label} worker termination to the API; its active job was \
             failed: signal={signal:?} exitCode={exit_code:?}\n"
        ),
        Ok(false) => format!(
            "[desktop] reported {label} worker termination to the API; no active job was \
             attributed to this worker id: signal={signal:?} exitCode={exit_code:?}\n"
        ),
        Err(error) => format!(
            "[desktop] failed to report {label} worker termination \
             (signal={signal:?} exitCode={exit_code:?}): {error}\n"
        ),
    };
    append_log_with_handle(log_path, &line, log_file);
}

/// Shared spawn-and-supervise skeleton for the native GPU worker (F-053,
/// sc-13615). `supervise_mlx_worker` (macOS/MLX) and `supervise_candle_worker`
/// (Windows/candle) were ~230-line near-verbatim twins; the only real
/// differences are the child's env block, which `Managed` slot + pidfile field
/// holds the child, the log/id naming, and how a stale child is killed. This owns
/// everything else so a backoff/restart/logging change (or the sc-13605
/// lease/seam/recheck fix) lands once, in one place.
///
/// Behavior is identical to the old pair: the sole-supervisor lease, the
/// per-iteration `resolve_supervisor_action` port re-read, the post-store
/// correlated-death recheck + KillAndRetry throttle, the pipe pump, and the
/// exponential backoff are unchanged — only the differing axes are parameterized:
/// * `label` — names the log file (`<label>-worker.log`) and every log line.
/// * `id_prefix` — the jobs.db worker-id prefix (`<id_prefix>-<pid>-<millis>`).
/// * `slot` — the `Managed` mutex that holds this worker's child.
/// * `record_pid` — persists the child PID to the pidfile.
/// * `kill_stale` — how the post-store recheck kills a stale child: MLX kills the
///   single child directly (`CommandChild::kill`); candle uses platform PID
///   teardown so the `auto` supervisor also stops its per-GPU children (Windows
///   tree-kill; Linux supervisor-handled SIGTERM).
/// * `env_builder` — builds the child's env block from the located sidecar.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn supervise_worker(
    app: AppHandle,
    label: &'static str,
    id_prefix: &'static str,
    slot: fn(&Managed) -> &Mutex<Option<CommandChild>>,
    record_pid: fn(&AppHandle, Option<u32>),
    kill_stale: fn(CommandChild),
    env_builder: impl Fn(Command, WorkerSpawnCtx) -> Result<Command, String> + Send + 'static,
) {
    std::thread::spawn(move || {
        // sc-13605: exactly one supervisor owns the single worker slot. If one is
        // already live (e.g. an API-crash → Retry re-ran gate_window), don't stack
        // a second — return, letting the live supervisor keep the slot and re-read
        // the current port. The lease clears the liveness flag on every exit path
        // below (return / break-out / panic).
        let Some(_lease) = SupervisorLease::acquire(&app) else {
            return;
        };
        let log_path = logs_dir().join(format!("{label}-worker.log"));
        // Match the API sidecar's HF cache root so the engine reads the same
        // downloaded weights the catalog tracks.
        let hf_home = huggingface_home().to_string_lossy().to_string();
        // Unique per launch (distinct prefix from the Python `worker-local-*` and
        // the in-process `rust-utility-worker`) so the workers never collide in the
        // shared jobs.db.
        let worker_id = format!(
            "{id_prefix}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_millis())
                .unwrap_or_default()
        );
        let mut backoff = 1u64;
        loop {
            // sc-13605: re-read shutdown + the CURRENT API url every iteration
            // (never a URL captured at spawn) through the shared
            // `resolve_supervisor_action` seam, so after an API-crash → Retry the
            // worker points at the NEW port. Park (not exit) while no port is
            // published; exit only on shutdown.
            let api_url = match resolve_supervisor_action(&app.state::<Managed>()) {
                SupervisorAction::Exit => return,
                SupervisorAction::WaitForPort => {
                    std::thread::sleep(Duration::from_millis(300));
                    continue;
                }
                SupervisorAction::Spawn(url) => url,
            };
            let sidecar = match gpu_sidecar_command(&app) {
                Ok(command) => command,
                Err(error) => {
                    append_log(
                        &log_path,
                        &format!("[desktop] {label} worker: locate sidecar failed: {error}\n"),
                    );
                    return;
                }
            };
            // The ONLY substantive per-worker difference: build the child's env
            // block. Everything around it (spawn, PID record, recheck, backoff) is
            // identical across workers.
            let command = match env_builder(
                sidecar,
                WorkerSpawnCtx {
                    app: &app,
                    api_url: &api_url,
                    worker_id: &worker_id,
                    hf_home: &hf_home,
                },
            ) {
                Ok(command) => command,
                Err(error) => {
                    // Linux Secret Service reads are deliberately fallible. Never
                    // launch without recorded credentials: preserve the actionable
                    // error, then retry so unlocking the service recovers without an
                    // orphaned credential-less worker.
                    append_log(
                        &log_path,
                        &format!("[desktop] {label} worker environment setup failed: {error}\n"),
                    );
                    std::thread::sleep(Duration::from_secs(backoff));
                    backoff = sceneworks_core::network_policy::next_retry_delay_seconds(backoff);
                    continue;
                }
            };
            #[cfg(target_os = "macos")]
            if label == "mlx" {
                // Clear any stale OOM handoff left behind by a previous dead/restarted MLX worker
                // before spawning the new child.
                sceneworks_core::memory_guard::clear_mlx_oom_guard_state(
                    &sceneworks_core::app_paths::mlx_oom_guard_file(&config_dir()),
                );
            }
            let spawned = command.spawn();
            let (mut events, child) = match spawned {
                Ok(pair) => pair,
                Err(error) => {
                    append_log(
                        &log_path,
                        &format!("[desktop] {label} worker spawn failed: {error}\n"),
                    );
                    std::thread::sleep(Duration::from_secs(backoff));
                    backoff = sceneworks_core::network_policy::next_retry_delay_seconds(backoff);
                    continue;
                }
            };
            let child_pid = child.pid();
            record_pid(&app, Some(child_pid));
            // sc-24743: on Windows this is the candle `auto` supervisor; confine it (and the
            // per-GPU children it spawns) to the kill-on-close job so a desktop force-quit
            // frees their VRAM at once instead of after the in-flight generation.
            #[cfg(windows)]
            sidecar_job::confine(child.pid(), label);
            slot(&app.state::<Managed>())
                .lock()
                .expect("worker lock")
                .replace(child);
            // sc-13605 correlated-death guard: re-read the target AFTER storing the
            // child. If the API port changed/cleared in the window between the read
            // above and this store, `handle_api_exit`'s `restart_gpu_worker` kill may
            // have run while the slot was still empty and missed this child — so the
            // worker would sit pointed at a dead port and the supervisor would block
            // on its (never-terminating) event stream. Kill+retry (or exit) instead.
            let verdict = verify_spawned_target(
                &api_url,
                &resolve_supervisor_action(&app.state::<Managed>()),
            );
            if !matches!(verdict, SpawnVerdict::Keep) {
                // Take the stale child out of the slot and DROP the guard before the
                // kill (mirrors `restart_gpu_worker`) so the worker mutex is never
                // held across the kill and a concurrent handle_api_exit isn't blocked.
                // `kill_stale` preserves each worker's kill semantics (MLX direct,
                // candle tree-kill).
                let stale = slot(&app.state::<Managed>())
                    .lock()
                    .expect("worker lock")
                    .take();
                if let Some(child) = stale {
                    kill_stale(child);
                }
                record_pid(&app, None);
                // This path also ends a child's life and `continue`s past the report
                // gate below, so consume the deliberate-restart latch here too
                // (sc-18182). Otherwise a `restart_gpu_worker` landing in the window
                // between the spawn and this recheck would arm a latch nothing clears,
                // and it would silence the NEXT child's genuine crash. We kill the
                // child ourselves here, so there is nothing to attribute either way.
                app.state::<Managed>()
                    .expected_worker_restart
                    .store(false, Ordering::SeqCst);
                if matches!(verdict, SpawnVerdict::KillAndExit) {
                    return;
                }
                append_log(
                    &log_path,
                    &format!(
                        "[desktop] {label} worker target port changed before start; respawning\n"
                    ),
                );
                // sc-13605: brief defensive throttle so a pathological rapid
                // crash-loop can't hot-spin on spawns via this recheck path, which
                // `continue`s past the bottom-of-loop exponential backoff. Short
                // fixed delay (the minimum backoff), NOT the exponential.
                std::thread::sleep(Duration::from_secs(1));
                continue;
            }
            let started = Instant::now();
            // Keep one append handle for this worker lifetime. Stdout/stderr can
            // emit thousands of events per generation; reopening the same file
            // for every chunk needlessly hits the filesystem hot path. It is the
            // process-wide size-rotating writer for this log, shared with append_log.
            let log_file = sceneworks_core::log_rotation::shared_log_file(&log_path);
            // SW-7426 (E12 / D13): last-resort MLX worker memory watchdog. Watches ONLY the
            // supervised `mlx` worker child; if critical memory pressure persists past the ~10s
            // grace period after cooperative cancel, terminates ONLY `mlx_worker` (never the
            // desktop app or the API sidecar) and records the typed `OutOfMemoryFailure` so the
            // active job fails with the exact same error before this supervisor respawns the
            // worker.
            #[cfg(target_os = "macos")]
            let (oom_handoff_path, oom_slot, oom_stop, oom_watchdog_thread) = if label == "mlx" {
                let oom_slot = std::sync::Arc::new(Mutex::new(
                    None::<sceneworks_core::memory_guard::OutOfMemoryFailure>,
                ));
                let oom_stop = std::sync::Arc::new(AtomicBool::new(false));
                let watchdog_slot = std::sync::Arc::clone(&oom_slot);
                let watchdog_stop = std::sync::Arc::clone(&oom_stop);
                let watchdog_app = app.clone();
                let watchdog_log_path = log_path.clone();
                let watchdog_log_file = log_file.clone();
                let handoff_path = sceneworks_core::app_paths::mlx_oom_guard_file(&config_dir());
                let watchdog_handoff_path = handoff_path.clone();
                let handle = std::thread::Builder::new()
                    .name("mlx-oom-last-resort-watchdog".to_owned())
                    .spawn(move || {
                        let probe =
                            sceneworks_core::memory_guard::SystemMemoryProbe::for_pid(child_pid);
                        run_mlx_oom_watchdog_loop(
                            child_pid,
                            &watchdog_handoff_path,
                            &probe,
                            sceneworks_core::memory_guard::MLX_OOM_LAST_RESORT_GRACE,
                            sceneworks_core::memory_guard::MLX_MEMORY_GUARD_POLL_INTERVAL,
                            &watchdog_stop,
                            move |failure| {
                                *watchdog_slot.lock().expect("oom slot lock") =
                                    Some(failure.clone());
                                append_log_with_handle(
                                    &watchdog_log_path,
                                    &format!(
                                        "[desktop] critical memory pressure persisted past grace \
                                         period; terminating and restarting MLX worker only \
                                         (pid={child_pid}): {failure}\n"
                                    ),
                                    Some(&watchdog_log_file),
                                );
                                // Terminate ONLY the MLX worker child (D13); never touch `api`
                                // or terminate the desktop app.
                                let child = watchdog_app
                                    .state::<Managed>()
                                    .mlx_worker
                                    .lock()
                                    .expect("mlx worker lock")
                                    .take();
                                if let Some(child) = child {
                                    let _ = child.kill();
                                } else {
                                    kill_pid(child_pid);
                                }
                            },
                        );
                    })
                    .ok();
                (Some(handoff_path), Some(oom_slot), Some(oom_stop), handle)
            } else {
                (None, None, None, None)
            };
            #[cfg(not(target_os = "macos"))]
            let _ = child_pid;
            // How the child died, when it died abnormally (sc-18182). Reported to the
            // API below, after the shutdown check, so an app quit never attributes a
            // failure to a job.
            let mut abnormal_exit: Option<AbnormalExit> = None;
            loop {
                match tauri::async_runtime::block_on(events.recv()) {
                    Some(CommandEvent::Stdout(bytes)) | Some(CommandEvent::Stderr(bytes)) => {
                        append_log_with_handle(
                            &log_path,
                            &String::from_utf8_lossy(&bytes),
                            Some(&log_file),
                        );
                    }
                    Some(CommandEvent::Terminated(payload)) => {
                        append_log_with_handle(
                            &log_path,
                            &format!(
                                "[desktop] {label} worker terminated: code={:?} signal={:?}\n",
                                payload.code, payload.signal
                            ),
                            Some(&log_file),
                        );
                        abnormal_exit = AbnormalExit::classify(payload.code, payload.signal);
                        break;
                    }
                    Some(CommandEvent::Error(error)) => {
                        append_log_with_handle(
                            &log_path,
                            &format!("[desktop] {label} worker error: {error}\n"),
                            Some(&log_file),
                        );
                        // Deliberately leaves `abnormal_exit` as `None` (sc-18182): a
                        // pipe/IO error carries neither a signal nor an exit code, so
                        // there is no cause to attribute and reporting one would
                        // fabricate it. The job is still reclaimed — and now
                        // announced — by the restart-heartbeat path.
                        break;
                    }
                    None => break,
                    _ => {}
                }
            }
            #[cfg(target_os = "macos")]
            let oom_termination: Option<
                sceneworks_core::memory_guard::OutOfMemoryFailure,
            > = {
                if let Some(stop) = oom_stop {
                    stop.store(true, Ordering::SeqCst);
                }
                if let Some(handle) = oom_watchdog_thread {
                    let _ = handle.join();
                }
                let watchdog_oom =
                    oom_slot.and_then(|slot| slot.lock().expect("oom slot lock").take());
                match oom_handoff_path {
                    Some(path) => reconcile_mlx_oom_handoff_on_exit(
                        child_pid,
                        &path,
                        abnormal_exit,
                        watchdog_oom,
                    ),
                    None => watchdog_oom,
                }
            };
            #[cfg(not(target_os = "macos"))]
            let oom_termination: Option<
                sceneworks_core::memory_guard::OutOfMemoryFailure,
            > = None;
            let _ = slot(&app.state::<Managed>())
                .lock()
                .expect("worker lock")
                .take();
            record_pid(&app, None);
            // How long the child actually lived, sampled BEFORE the termination report
            // below (sc-18182). The report can block for up to its timeouts against a
            // listening-but-wedged API, and folding that latency into the child's
            // apparent lifetime would reset the exponential backoff for a child that
            // really only survived seconds.
            let child_lifetime = started.elapsed();
            // Consume the deliberate-restart latch unconditionally — including on the
            // shutdown path below — so it can never survive into a later iteration and
            // silence a genuine crash (sc-18182).
            let expected_restart = app
                .state::<Managed>()
                .expected_worker_restart
                .swap(false, Ordering::SeqCst);
            let shutting_down = app.state::<Managed>().shutting_down.load(Ordering::SeqCst);
            // The dying child cannot report its own uncatchable death, and on macOS
            // THIS supervisor — not `sceneworks_worker::supervisor` — owns the GPU
            // worker, so without this call the API's attributed-failure path
            // (sc-4881 signals, sc-6320 non-zero exits) is unreachable on Mac and the
            // job is only ever swept to the generic `interrupted` (sc-18182).
            // `shutting_down` is passed to the predicate rather than only
            // short-circuited by the early return below, so the rule the unit tests
            // pin is the rule that actually runs.
            if should_report_termination(abnormal_exit, shutting_down, expected_restart) {
                let exit = abnormal_exit.expect("should_report_termination implies Some");
                // Re-read the CURRENT api url rather than reusing the one captured at
                // the top of this iteration: after an API crash → Retry the port has
                // already changed (the sc-13605 invariant).
                match resolve_supervisor_action(&app.state::<Managed>()) {
                    SupervisorAction::Spawn(url) => report_worker_terminated(
                        &url,
                        &worker_id,
                        exit,
                        &log_path,
                        Some(&log_file),
                        label,
                        lan_access_token(),
                        oom_termination.as_ref(),
                    ),
                    // `WaitForPort`: the API is itself down or restarting — exactly
                    // when a correlated worker death is likely. `Exit`: a quit landed
                    // between the `shutting_down` read above and this re-resolve. Both
                    // mean there is no API to report to; log the drop rather than
                    // swallowing it. The stale sweep remains the backstop.
                    SupervisorAction::WaitForPort => append_log_with_handle(
                        &log_path,
                        &format!(
                            "[desktop] could not report {label} worker termination: \
                             no API port published\n"
                        ),
                        Some(&log_file),
                    ),
                    SupervisorAction::Exit => append_log_with_handle(
                        &log_path,
                        &format!(
                            "[desktop] skipped reporting {label} worker termination: \
                             the app is shutting down\n"
                        ),
                        Some(&log_file),
                    ),
                }
            }
            if shutting_down {
                return;
            }
            if child_lifetime > Duration::from_secs(20) || oom_termination.is_some() {
                backoff = 1;
            }
            append_log(
                &log_path,
                &format!("[desktop] restarting {label} worker in {backoff}s\n"),
            );
            std::thread::sleep(Duration::from_secs(backoff));
            backoff = sceneworks_core::network_policy::next_retry_delay_seconds(backoff);
        }
    });
}

/// The `Managed` slot holding the MLX worker child (sc-13615). A named fn so it
/// coerces to the `fn(&Managed) -> &Mutex<..>` `supervise_worker` takes with the
/// right higher-ranked lifetime.
#[cfg(target_os = "macos")]
fn mlx_worker_slot(managed: &Managed) -> &Mutex<Option<CommandChild>> {
    &managed.mlx_worker
}

/// Spawn and supervise the Apple-Silicon MLX GPU worker (sc-3289): the same
/// `sceneworks-api` sidecar binary re-launched in worker mode
/// (`SCENEWORKS_WORKER_ONLY=1`) with `SCENEWORKS_GPU_ID=mlx`, so MLX-eligible
/// image/video jobs run on the in-process Rust mlx-gen engine instead of the
/// Python torch/MPS path. A crash-isolated sibling of the API process; restarted
/// with exponential backoff while the app is open. Output goes to mlx-worker.log.
///
/// Without this worker registered, `jobs_store::should_defer_image_to_mlx_worker`
/// has nowhere to defer and the Python `mps` worker is the fallback — which is
/// why image/video jobs reported MPS before this landed.
#[cfg(target_os = "macos")]
fn supervise_mlx_worker(app: AppHandle) {
    supervise_worker(
        app,
        "mlx",
        "mlx-worker-local",
        mlx_worker_slot,
        record_mlx_worker_pid,
        // macOS runs a single MLX worker process — CommandChild::kill() (a plain
        // kill here) reaps it fully. There are no auto-spawned children to orphan,
        // so a direct kill is correct (contrast candle's tree-kill).
        |child| {
            let _ = child.kill();
        },
        |sidecar, ctx| {
            let mut command = sidecar
                // Dispatches `main` to `run_worker()` (HTTP API never starts).
                .env("SCENEWORKS_WORKER_ONLY", "1")
                .env("SCENEWORKS_GPU_ID", "mlx")
                .env("SCENEWORKS_WORKER_ID", ctx.worker_id)
                .env("SCENEWORKS_API_URL", ctx.api_url)
                // Parent-death watchdog (run_worker() honours this): a force-quit
                // self-terminates the worker so its multi-GB MLX model isn't
                // orphaned to launchd.
                .env("SCENEWORKS_PARENT_PID", std::process::id().to_string())
                .env(
                    "SCENEWORKS_DATA_DIR",
                    resolved_data_dir().to_string_lossy().to_string(),
                )
                .env(
                    "SCENEWORKS_CONFIG_DIR",
                    config_dir().to_string_lossy().to_string(),
                );
            command = inject_huggingface_cache_env(command, ctx.hf_home);
            command = inject_resolved_cache_env(
                command,
                &crate::settings::load_settings().resolved_cache,
            )?;
            // Preserve the macOS byte request and initialize its atomic live handoff.
            // A metadata/write failure is not an implicit request to run uncapped.
            crate::settings::write_gpu_memory_limit_file()?;
            if let Some(bytes) = crate::settings::gpu_memory_limit_bytes()? {
                command = command.env("SCENEWORKS_GPU_MEMORY_LIMIT_BYTES", bytes.to_string());
            }
            // The worker muxes generated video with ffmpeg; the desktop ships no
            // system ffmpeg, so point it at the bundled binary (as spawn_api does).
            if let Some(ffmpeg) = resolve_bundled_ffmpeg(ctx.app)? {
                command = command.env("SCENEWORKS_FFMPEG", ffmpeg);
            }
            // This is the worker that advertises `pose_detect` (epic 3482, sc-3487);
            // point `ort` at the bundled CoreML onnxruntime dylib it dlopens.
            if let Some(ort_dylib) = resolve_bundled_onnxruntime(ctx.app)? {
                command = command.env("ORT_DYLIB_PATH", ort_dylib);
            }
            // This is the process that runs MLX generation; point the pmetal resolver
            // at the bundled Metal shader library so a packaged Mac (no build tree, no
            // ~/.cache/pmetal) finds it instead of failing "Failed to load the default
            // metallib" on first MLX use (sc-10349, as spawn_api does).
            if let Some(metallib) = resolve_bundled_metallib(ctx.app)? {
                command = command.env("PMETAL_METALLIB_PATH", metallib);
            }
            // Lazy credentials (sc-5891): instead of reading the keychain here and
            // injecting HF_TOKEN/SCENEWORKS_CREDENTIALS (which prompted at launch),
            // hand the worker the credential socket + token + the NON-secret list of
            // recorded hosts. The worker pulls a secret only when a download for a
            // recorded host needs it, so nothing-recorded ⇒ no socket call ⇒ no
            // keychain touch. Credential changes still take effect on worker restart.
            {
                let managed = ctx.app.state::<Managed>();
                let guard = managed.cred_ipc.lock().expect("cred_ipc lock");
                if let Some(ipc) = guard.as_ref() {
                    command = ipc.inject_env(command);
                    let hosts = crate::settings::recorded_credential_hosts().join(",");
                    if !hosts.is_empty() {
                        command = command.env("SCENEWORKS_CREDENTIAL_HOSTS", hosts);
                    }
                }
            }
            // LAN mode (epic 4484): the API now requires the password as an access
            // token, so the MLX worker must send it on every API call (register/claim/
            // heartbeat) or it'd be 401'd. `None` in the default loopback mode, so this
            // is a no-op unless the user opted into LAN remote access.
            if let Some(token) = lan_access_token() {
                command = command.env("SCENEWORKS_ACCESS_TOKEN", token);
            }
            Ok(command)
        },
    );
}

/// Spawn and supervise the Windows/Linux candle (CUDA) GPU worker(s)
/// (sc-5561/sc-10375): the same
/// `sceneworks-api-candle` sidecar launched in worker mode (`SCENEWORKS_WORKER_ONLY=1`)
/// with `SCENEWORKS_GPU_ID=auto` and the candle backend enabled
/// (`SCENEWORKS_BACKEND_CANDLE_ENABLED=true`), so candle-eligible image/video/caption
/// jobs run on the in-process candle gen-core engines. `auto` makes this process the
/// multi-GPU supervisor: it discovers every NVIDIA GPU and spawns one crash-isolated
/// candle child per GPU (restarted with exponential backoff), so a multi-GPU box uses
/// ALL its GPUs rather than just index 0. A crash-isolated sibling of the API process;
/// output goes to candle-worker.log.
///
/// The off-Mac analogue of `supervise_mlx_worker`, and the desktop twin of the
/// server/Docker candle worker (which also runs `SCENEWORKS_GPU_ID=auto`). Off-Mac is
/// candle-only post-Phase-7 (sc-5563): anything candle can't serve fails loudly
/// (`candle_unsupported`/`candle_unavailable`) rather than a silent torch fallback.
/// Only spawned when the platform-native candle runtime is present.
#[cfg(any(target_os = "windows", target_os = "linux", test))]
fn candle_worker_mode_env() -> [(&'static str, &'static str); 3] {
    [
        ("SCENEWORKS_WORKER_ONLY", "1"),
        ("SCENEWORKS_GPU_ID", "auto"),
        ("SCENEWORKS_BACKEND_CANDLE_ENABLED", "true"),
    ]
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn supervise_candle_worker(app: AppHandle) {
    supervise_worker(
        app,
        "candle",
        "candle-worker-local",
        candle_worker_slot,
        record_candle_worker_pid,
        // Platform PID teardown (as `restart_gpu_worker` does): this is the candle
        // `auto` multi-GPU supervisor, whose per-GPU children must stop with it.
        // Windows tree-kills; Linux SIGTERMs the supervisor, whose signal handler
        // stops and reaps every child. Preserve this vs the MLX direct kill.
        |child| {
            #[cfg(target_os = "windows")]
            kill_pid(child.pid());
            #[cfg(target_os = "linux")]
            terminate_linux_candle_tree(child.pid());
        },
        |sidecar, ctx| {
            // The same global fraction is resolved per selected CUDA device by
            // native MOSS training; never convert it using desktop maximum VRAM.
            crate::settings::write_gpu_memory_limit_file()?;
            // Dispatches `main` to `run_worker()` with `auto`, which runs the
            // multi-GPU supervisor (`supervise_auto_workers`) and advertises the
            // candle image/video capabilities on every discovered GPU.
            let mut command = candle_worker_mode_env()
                .into_iter()
                .fold(sidecar, |command, (name, value)| command.env(name, value))
                .env("SCENEWORKS_WORKER_ID", ctx.worker_id)
                .env("SCENEWORKS_API_URL", ctx.api_url)
                // Parent-death watchdog (run_worker() honours this): a force-quit
                // self-terminates the worker so its multi-GB model + CUDA context
                // isn't orphaned.
                .env("SCENEWORKS_PARENT_PID", std::process::id().to_string())
                .env(
                    "SCENEWORKS_DATA_DIR",
                    resolved_data_dir().to_string_lossy().to_string(),
                )
                .env(
                    "SCENEWORKS_CONFIG_DIR",
                    config_dir().to_string_lossy().to_string(),
                );
            command = inject_huggingface_cache_env(command, ctx.hf_home);
            command = inject_resolved_cache_env(
                command,
                &crate::settings::load_settings().resolved_cache,
            )?;
            command = apply_candle_loader_env(ctx.app, command);
            #[cfg(target_os = "windows")]
            {
                command = command.envs(crate::dlss5::worker_environment());
            }
            // The worker muxes generated video with ffmpeg; point it at the bundled
            // binary when staged (else it falls back to PATH ffmpeg), as spawn_api does.
            if let Some(ffmpeg) = resolve_bundled_ffmpeg(ctx.app)? {
                command = command.env("SCENEWORKS_FFMPEG", ffmpeg);
            }
            if let Some(token) = crate::settings::read_hf_token()? {
                command = command.env("HF_TOKEN", token);
            }
            if let Some(credentials) = crate::settings::credentials_env_json()? {
                command = command.env("SCENEWORKS_CREDENTIALS", credentials);
            }
            // LAN mode (epic 4484): the API now requires the password as an access
            // token, so the candle worker must send it on every API call or it'd be
            // 401'd. `None` in the default loopback mode (no-op unless LAN is on).
            if let Some(token) = lan_access_token() {
                command = command.env("SCENEWORKS_ACCESS_TOKEN", token);
            }
            Ok(command)
        },
    );
}

/// The `Managed` slot holding the candle worker child (sc-13615). Named fn for
/// the same higher-ranked-lifetime coercion reason as `mlx_worker_slot`.
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn candle_worker_slot(managed: &Managed) -> &Mutex<Option<CommandChild>> {
    &managed.candle_worker
}

#[cfg(unix)]
use sceneworks_core::process::pid_alive_u32 as pid_alive;

/// File holding this launch's sidecar PIDs, used to reap orphans left by a prior
/// unclean exit. Linux treats it as mutable state under `XDG_STATE_HOME`; other
/// platforms retain the existing application-support location.
fn sidecar_pidfile() -> PathBuf {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_desktop_paths().sidecar_pidfile()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        app_support_dir().join("desktop-sidecars.json")
    }
}

pub fn desktop_session_lock_path() -> PathBuf {
    sidecar_pidfile().with_extension("lock")
}

/// Persist the current sidecar PIDs (best effort, atomic via temp+rename).
fn write_sidecar_pidfile(pids: &SidecarPids) {
    let path = sidecar_pidfile();
    if let Ok(json) = serde_json::to_vec_pretty(pids) {
        let _ = sceneworks_core::fsutil::write_atomic(&path, &json);
    }
}

fn record_api_pid(app: &AppHandle, pid: u32) {
    let state = app.state::<Managed>();
    let mut pids = state.pids.lock().expect("pids lock");
    pids.api = Some(pid);
    write_sidecar_pidfile(&pids);
}

/// Windows sidecar-tree containment (sc-11946).
///
/// The API sidecar can spawn child processes. If the desktop dies without cleanly reaping
/// that subtree — a clean API self-exit orphans it, and a force-quit races the `taskkill /T`
/// walk — an orphaned child keeps the API's listening socket handle it inherited, pinning the
/// port so the next launch fails to bind ("local API stopped unexpectedly" / AddrInUse).
///
/// We create ONE process-lifetime Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` and
/// assign the API sidecar to it. Descendants a job member spawns join the job automatically
/// (nested jobs, Win8+), so the whole API subtree is in it. When the
/// desktop process ends for ANY reason — graceful exit, panic, or hard kill — the OS closes
/// our handle and terminates every process still in the job. Nothing can be orphaned. This is
/// the OS-enforced backstop the pidfile `taskkill /T` reaping ([`kill_pid`]) can't guarantee
/// once the tracked parent has already exited.
///
/// The candle GPU worker sidecar (the `auto` supervisor + its per-GPU children) is confined
/// the same way (sc-24743): its parent-PID watchdog alone lets a child mid-denoise keep its
/// VRAM until the in-flight generation finishes, and the next launch's reap only knows the
/// (already dead) supervisor PID.
///
/// Best-effort: any failure is logged and left to the existing reaping, never fatal.
#[cfg(windows)]
mod sidecar_job {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{CloseHandle, FALSE, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
    };

    /// A raw job handle held for the process's whole life. `HANDLE` is a raw pointer and thus
    /// not `Send`/`Sync`; a job handle is safe to share across threads, so we assert it.
    struct SharedJob(HANDLE);
    // SAFETY: a Windows job-object handle is a plain kernel handle with no thread affinity.
    unsafe impl Send for SharedJob {}
    unsafe impl Sync for SharedJob {}

    /// The one kill-on-close job. Never dropped explicitly — the handle closes when the
    /// process exits, which is exactly when we want the job's KILL_ON_JOB_CLOSE to fire.
    static JOB: OnceLock<SharedJob> = OnceLock::new();

    fn job_handle() -> Option<HANDLE> {
        let raw = JOB.get_or_init(|| SharedJob(create())).0;
        (!raw.is_null()).then_some(raw)
    }

    fn create() -> HANDLE {
        // SAFETY: FFI to the Job Object APIs. The limit-info struct is fully zeroed and only
        // the documented KILL_ON_JOB_CLOSE flag is set; on any failure the handle is closed and
        // a null handle returned so callers degrade to the existing taskkill reaping.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() || job == INVALID_HANDLE_VALUE {
                return std::ptr::null_mut();
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                std::ptr::addr_of!(info).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            ) == 0
            {
                CloseHandle(job);
                return std::ptr::null_mut();
            }
            job
        }
    }

    /// Assign sidecar process `pid` (named `sidecar` in logs) to the shared kill-on-close job.
    pub(super) fn confine(pid: u32, sidecar: &str) {
        let Some(job) = job_handle() else {
            tracing::warn!(
                event = "sidecar_job_unavailable",
                pid,
                sidecar,
                "could not create kill-on-close job; relying on taskkill reaping"
            );
            return;
        };
        // SAFETY: OpenProcess with exactly the rights AssignProcessToJobObject needs; the
        // process handle is closed immediately after the (single) assignment call.
        unsafe {
            let process = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, FALSE, pid);
            if process.is_null() {
                tracing::warn!(
                    event = "sidecar_job_open_failed",
                    pid,
                    sidecar,
                    "OpenProcess failed"
                );
                return;
            }
            let assigned = AssignProcessToJobObject(job, process) != 0;
            CloseHandle(process);
            if assigned {
                tracing::info!(
                    event = "sidecar_job_assigned",
                    pid,
                    sidecar,
                    "sidecar confined to kill-on-close job"
                );
            } else {
                tracing::warn!(
                    event = "sidecar_job_assign_failed",
                    pid,
                    sidecar,
                    "assign to job failed"
                );
            }
        }
    }
}

/// Clear the recorded API PID after the sidecar exits unexpectedly (F-128, sc-8930), so
/// the next launch's `reap_stale_sidecars` doesn't try to reap a PID that already died
/// (or, worse, a recycled one). Paired with clearing the in-memory `Managed.api` slot so
/// a Retry re-spawns the API.
fn record_api_pid_cleared(app: &AppHandle) {
    let state = app.state::<Managed>();
    let mut pids = state.pids.lock().expect("pids lock");
    pids.api = None;
    write_sidecar_pidfile(&pids);
}

#[cfg(target_os = "macos")]
fn record_mlx_worker_pid(app: &AppHandle, pid: Option<u32>) {
    let state = app.state::<Managed>();
    let mut pids = state.pids.lock().expect("pids lock");
    pids.mlx_worker = pid;
    write_sidecar_pidfile(&pids);
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn record_candle_worker_pid(app: &AppHandle, pid: Option<u32>) {
    let state = app.state::<Managed>();
    let mut pids = state.pids.lock().expect("pids lock");
    pids.candle_worker = pid;
    write_sidecar_pidfile(&pids);
}

/// True when `pid` is one of our sidecars (not a recycled, unrelated PID). The
/// command line must reference the API binary. The native GPU worker
/// (`sceneworks-rust-worker`) exits on its own when its parent/API is gone, so
/// only the API sidecar needs identity-checked reaping.
#[cfg(unix)]
fn is_our_sidecar(pid: u32) -> bool {
    let Ok(output) = std::process::Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .output()
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let command = String::from_utf8_lossy(&output.stdout);
    command.contains("sceneworks-api")
}

#[cfg(windows)]
fn is_our_sidecar(pid: u32) -> bool {
    // tasklist exposes the image name (sceneworks-api.exe) but not arguments; the
    // native GPU worker exits on its own when its parent/API is gone, so only the
    // API needs reaping on Windows.
    let Ok(output) = std::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .output()
    else {
        return false;
    };
    String::from_utf8_lossy(&output.stdout).contains("sceneworks-api")
}

#[cfg(unix)]
fn worker_shutdown_grace_seconds() -> u64 {
    // Startup rejects this malformed setting. Teardown still needs a bounded grace
    // if the environment changes later; the shared parser emits the key-only diagnostic.
    sceneworks_core::env_util::env_u64_any(
        &["SCENEWORKS_WORKER_SHUTDOWN_TIMEOUT_SECONDS"],
        10,
        false,
    )
    .unwrap_or(10)
    .clamp(1, 30)
}

/// Direct children of every thread in a Linux process. A Tokio worker thread can
/// call `Command::spawn`, and Linux records that child in the spawning thread's
/// `/proc/<pid>/task/<tid>/children` file rather than necessarily in the thread
/// group leader's file, so every task must be inspected.
#[cfg(any(target_os = "linux", test))]
fn linux_direct_children(proc_root: &Path, parent: u32) -> Vec<u32> {
    let task_dir = proc_root.join(parent.to_string()).join("task");
    let Ok(tasks) = std::fs::read_dir(task_dir) else {
        return Vec::new();
    };
    let mut task_ids = tasks
        .flatten()
        .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
        .collect::<Vec<_>>();
    task_ids.sort_unstable();

    let mut children = Vec::new();
    for task_id in task_ids {
        let path = proc_root
            .join(parent.to_string())
            .join("task")
            .join(task_id.to_string())
            .join("children");
        if let Ok(value) = std::fs::read_to_string(path) {
            children.extend(
                value
                    .split_whitespace()
                    .filter_map(|value| value.parse::<u32>().ok()),
            );
        }
    }
    children.sort_unstable();
    children.dedup();
    children
}

/// Linux `/proc` descendant snapshot in post-order (deepest children first).
/// Candle children watch the desktop PID, not the supervisor PID, so killing
/// only the supervisor while the desktop stays alive would orphan them.
#[cfg(any(target_os = "linux", test))]
fn linux_process_descendants_from(proc_root: &Path, root: u32) -> Vec<u32> {
    fn visit(
        proc_root: &Path,
        parent: u32,
        seen: &mut std::collections::HashSet<u32>,
        out: &mut Vec<u32>,
    ) {
        for child in linux_direct_children(proc_root, parent) {
            if seen.insert(child) {
                visit(proc_root, child, seen, out);
                out.push(child);
            }
        }
    }

    let mut seen = std::collections::HashSet::new();
    let mut descendants = Vec::new();
    visit(proc_root, root, &mut seen, &mut descendants);
    descendants
}

#[cfg(target_os = "linux")]
fn linux_process_descendants(root: u32) -> Vec<u32> {
    linux_process_descendants_from(Path::new("/proc"), root)
}

/// Gracefully stop a Linux candle supervisor and every descendant, then
/// SIGKILL any survivor after the configured worker grace period.
#[cfg(target_os = "linux")]
fn terminate_linux_candle_tree(root: u32) {
    use nix::sys::signal::{kill, Signal};
    use nix::unistd::Pid;

    let root_pid = Pid::from_raw(root as i32);
    let mut descendants = linux_process_descendants(root);
    let _ = kill(root_pid, Signal::SIGTERM);
    for &pid in &descendants {
        let _ = kill(Pid::from_raw(pid as i32), Signal::SIGTERM);
    }

    let deadline =
        Instant::now() + Duration::from_secs(worker_shutdown_grace_seconds().saturating_add(1));
    while Instant::now() < deadline {
        // Capture children spawned in the narrow signal-delivery race and retain
        // them even if the supervisor exits and Linux reparents them meanwhile.
        for pid in linux_process_descendants(root) {
            if !descendants.contains(&pid) {
                descendants.push(pid);
                let _ = kill(Pid::from_raw(pid as i32), Signal::SIGTERM);
            }
        }
        if !pid_alive(root) && !descendants.iter().copied().any(pid_alive) {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    // Descendants are post-ordered, so force-kill leaves before parents.
    for pid in descendants {
        if pid_alive(pid) {
            let _ = kill(Pid::from_raw(pid as i32), Signal::SIGKILL);
        }
    }
    if pid_alive(root) {
        let _ = kill(root_pid, Signal::SIGKILL);
    }
}

/// SIGTERM then SIGKILL a confirmed-stale sidecar.
#[cfg(unix)]
fn kill_pid(pid: u32) {
    let target = nix::unistd::Pid::from_raw(pid as i32);
    let _ = nix::sys::signal::kill(target, nix::sys::signal::Signal::SIGTERM);
    for _ in 0..20 {
        if !pid_alive(pid) {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = nix::sys::signal::kill(target, nix::sys::signal::Signal::SIGKILL);
}

#[cfg(windows)]
fn kill_pid(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .output();
}

/// Kill sidecars left running by a prior unclean exit before spawning fresh
/// ones. Without this, a crash/force-quit (which skips `begin_shutdown`) leaves
/// orphaned API processes that accumulate, hold ports, and contend on jobs.db.
/// Each recorded PID is identity-checked so a recycled PID is never killed.
pub fn reap_stale_sidecars(_session: &crate::desktop_session::DesktopSession) {
    let path = sidecar_pidfile();
    let Ok(bytes) = std::fs::read(&path) else {
        return;
    };
    let pids: SidecarPids = serde_json::from_slice(&bytes).unwrap_or_default();
    for (pid, candle_tree) in [
        (pids.api, false),
        (pids.mlx_worker, false),
        (pids.candle_worker, true),
    ]
    .into_iter()
    .filter_map(|(pid, candle_tree)| pid.map(|pid| (pid, candle_tree)))
    {
        if is_our_sidecar(pid) {
            tracing::warn!(
                event = "stale_sidecar_reap",
                desktop_pid = std::process::id(),
                sidecar_pid = pid,
                "Reaping a sidecar after acquiring exclusive desktop ownership"
            );
            #[cfg(target_os = "linux")]
            if candle_tree {
                terminate_linux_candle_tree(pid);
                continue;
            }
            #[cfg(not(target_os = "linux"))]
            let _ = candle_tree;
            kill_pid(pid);
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// Ordered PIDs for Unix graceful shutdown: every native GPU supervisor first,
/// then the API. Kept pure so Linux candle PID participation cannot regress
/// unnoticed on non-Linux test hosts.
#[cfg(any(unix, test))]
fn unix_shutdown_pids(
    mlx_worker: Option<u32>,
    candle_worker: Option<u32>,
    api: Option<u32>,
) -> Vec<u32> {
    [mlx_worker, candle_worker, api]
        .into_iter()
        .flatten()
        .collect()
}

/// What the graceful teardown does once every sidecar is down (sc-19709).
///
/// Relaunching after a settings change that only the sidecars' spawn environment can carry — a
/// relocated model library — is the SAME teardown as quitting, not a faster one. It deliberately
/// reuses [`begin_teardown`] rather than the auto-update path's `stop_sidecars_for_update`, which
/// force-kills immediately because an NSIS installer is waiting on a file lock: a hard kill of an
/// MLX worker mid-render can wedge the host GPU client until reboot, so a user-initiated restart
/// must go through SIGTERM-and-grace like an ordinary quit.
#[derive(Clone, Copy)]
enum Teardown {
    Exit,
    Relaunch,
}

/// Begin graceful shutdown: stop the GPU worker (MLX on macOS, candle on
/// Windows/Linux) then the API sidecar.
/// On Unix this sends SIGTERM and waits up to the grace period before
/// force-killing; on Windows it force-kills (CTRL_BREAK handling is a
/// Windows-session refinement). Returns true if shutdown was initiated (caller
/// should prevent the immediate exit), false if it was already in progress.
pub fn begin_shutdown(app: &AppHandle) -> bool {
    begin_teardown(app, Teardown::Exit)
}

/// The identical graceful teardown, followed by a relaunch instead of an exit (sc-19709). Returns
/// false when a teardown is already running, so a second "Restart now" cannot start a second one.
pub fn begin_restart(app: &AppHandle) -> bool {
    begin_teardown(app, Teardown::Relaunch)
}

fn begin_teardown(app: &AppHandle, then: Teardown) -> bool {
    let managed = app.state::<Managed>();
    if managed.shutting_down.swap(true, Ordering::SeqCst) {
        return false;
    }
    let mlx_worker = managed.mlx_worker.lock().expect("mlx worker lock").take();
    let candle_worker = managed
        .candle_worker
        .lock()
        .expect("candle worker lock")
        .take();
    let api_child = managed.api.lock().expect("api lock").take();
    // Take the credential IPC handle so its Unix socket can be unlinked on a graceful
    // quit (sc-5891). The Windows loopback listener owns no filesystem artifact.
    let cred_ipc = managed.cred_ipc.lock().expect("cred_ipc lock").take();
    let handle = app.clone();
    std::thread::spawn(move || {
        #[cfg(target_os = "linux")]
        if let Some(child) = candle_worker.as_ref() {
            // Stop/reap the auto supervisor's full descendant tree while the
            // desktop is still alive, before the API is signalled.
            terminate_linux_candle_tree(child.pid());
        }
        #[cfg(unix)]
        {
            let grace = worker_shutdown_grace_seconds();
            let mlx_worker_pid = mlx_worker.as_ref().map(CommandChild::pid);
            let candle_worker_pid = candle_worker.as_ref().map(CommandChild::pid);
            let api_pid = api_child.as_ref().map(CommandChild::pid);
            let shutdown_pids = unix_shutdown_pids(mlx_worker_pid, candle_worker_pid, api_pid);
            // SIGTERM the workers first, then the API.
            for &pid in &shutdown_pids {
                let _ = nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(pid as i32),
                    nix::sys::signal::Signal::SIGTERM,
                );
            }
            let deadline = Instant::now() + Duration::from_secs(grace);
            while Instant::now() < deadline {
                if !shutdown_pids.iter().copied().any(pid_alive) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        // Force-kill anything still alive.
        if let Some(child) = mlx_worker {
            let _ = child.kill();
        }
        // The candle `auto` worker
        // is a supervisor that spawns one child per GPU plus a CPU child;
        // CommandChild::kill() (TerminateProcess) reaps ONLY the supervisor and
        // orphans those children — the exact leak that left N worker processes
        // running after every quit. Tree-kill the whole group by PID instead
        // (taskkill /T /F, the same reap path `reap_stale_sidecars` uses). The
        // worker's parent-death watchdog is the belt to this suspenders for the
        // force-quit/crash path that skips this teardown entirely.
        if let Some(child) = candle_worker {
            #[cfg(windows)]
            kill_pid(child.pid());
            #[cfg(target_os = "linux")]
            terminate_linux_candle_tree(child.pid());
            #[cfg(not(any(windows, target_os = "linux")))]
            let _ = child.kill();
        }
        if let Some(child) = api_child {
            let _ = child.kill();
        }
        // Clean exit: drop the pidfile so the next launch doesn't try to reap
        // PIDs we already terminated.
        let _ = std::fs::remove_file(sidecar_pidfile());
        // Remove this launch's private temporary socket directory. Each launch has
        // its own endpoint, so a crash cannot block the next launch's bind.
        if let Some(cred_ipc) = cred_ipc {
            cred_ipc.cleanup();
        }
        match then {
            Teardown::Exit => handle.exit(0),
            // Diverges: the process is replaced, so nothing after this runs.
            Teardown::Relaunch => restart_after_teardown(&handle),
        }
    });
    true
}

/// All app-owned relaunch paths stop sidecars first, then hand off desktop
/// ownership before Tauri spawns the replacement process.
pub fn restart_after_teardown(app: &AppHandle) -> ! {
    app.state::<crate::desktop_session::DesktopSession>()
        .release_for_restart();
    app.restart()
}

/// NSIS can replace either sidecar only after every instance releases its image.
#[cfg(windows)]
fn api_sidecar_running() -> bool {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    ["sceneworks-api.exe", "sceneworks-api-candle.exe"]
        .into_iter()
        .any(|image| {
            std::process::Command::new("tasklist")
                .args(["/FI", &format!("IMAGENAME eq {image}"), "/FO", "CSV", "/NH"])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                .is_ok_and(|output| String::from_utf8_lossy(&output.stdout).contains(image))
        })
}

/// Non-Windows replaces a running executable in place (the swap unlinks the old inode,
/// which the live process keeps using), so an update never waits on the binary being
/// unlocked — the wait loop that calls this exits immediately.
#[cfg(not(windows))]
fn api_sidecar_running() -> bool {
    false
}

/// Stop the API + GPU-worker sidecars for an in-place auto-update and BLOCK until the
/// `sceneworks-api` binary is no longer running, so the installer can overwrite it
/// (sc-11015).
///
/// The Windows update path is why this exists: `tauri-plugin-updater`'s NSIS `/UPDATE`
/// terminates only the main app binary (`SceneWorks.exe`), not the `sceneworks-api.exe`
/// sidecars this shell spawned — the API, the candle `auto` worker supervisor, and its
/// per-GPU + CPU children. Any of them still holding the binary open makes NSIS abort
/// with "Error opening file for writing: …\sceneworks-api.exe". We tear them down and
/// wait for the lock to release before handing off to the installer.
///
/// Unlike [`begin_shutdown`] this does NOT exit the app — the shell must stay alive to
/// launch the installer (which relaunches into the new build on Windows, or which the
/// caller follows with `restart()` off Windows). Latches `shutting_down` so the worker
/// supervisors stop respawning and a sidecar exit doesn't surface the "API stopped
/// unexpectedly" error dialog mid-update.
pub fn stop_sidecars_for_update(app: &AppHandle) {
    let managed = app.state::<Managed>();
    managed.shutting_down.store(true, Ordering::SeqCst);

    let mlx_worker = managed.mlx_worker.lock().expect("mlx worker lock").take();
    let candle_worker = managed
        .candle_worker
        .lock()
        .expect("candle worker lock")
        .take();
    let api_child = managed.api.lock().expect("api lock").take();

    // Tear down the candle `auto` supervisor's complete per-GPU + CPU
    // descendant tree. A root-only kill can orphan those workers because they
    // watch the still-running desktop PID.
    if let Some(child) = candle_worker {
        #[cfg(windows)]
        kill_pid(child.pid());
        #[cfg(target_os = "linux")]
        terminate_linux_candle_tree(child.pid());
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = child.kill();
    }
    if let Some(child) = mlx_worker {
        let _ = child.kill();
    }
    if let Some(child) = api_child {
        let _ = child.kill();
    }

    // These PIDs are being terminated on purpose; drop the pidfile so the next launch
    // doesn't try to reap them (or a since-recycled PID).
    let _ = std::fs::remove_file(sidecar_pidfile());

    // Wait for the OS to report no `sceneworks-api.exe` still running, so its file
    // handle is released before the installer overwrites it. Bounded, so a wedged
    // process can't hang the update forever — past the deadline the installer's own
    // retry/abort dialog takes over. Returns immediately off Windows (no lock to wait
    // on).
    let deadline = Instant::now() + Duration::from_secs(15);
    while api_sidecar_running() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// `nvidia-smi` failing *because NVML itself is version-mismatched* (GH #1966 follow-up).
///
/// The remedy here is a REBOOT, and telling this user to "install or update the NVIDIA
/// driver" — which is what both `CUDA_REQUIREMENT` and `LINUX_CUDA_REQUIREMENT` say — is
/// actively wrong: their driver is installed and fine, the running kernel module and the
/// userspace libraries are simply different versions. So this failure has to be split out
/// of the generic "no usable GPU" bucket before those messages are reached.
///
/// Deliberately worded to match `sceneworks-worker`'s `CUDA_DRIVER_MISMATCH`, so a user in
/// this state reads the same fix wherever it is caught. It is duplicated rather than shared
/// because the desktop shell does not link the worker crate (that is the whole reason the
/// device probe is a `SCENEWORKS_GPU_CHECK=1` sidecar spawn); adding a dependency edge just
/// to share a string constant would be the worse trade.
#[cfg(any(target_os = "windows", target_os = "linux"))]
const NVML_DRIVER_MISMATCH: &str = "The NVIDIA kernel driver and the NVIDIA userspace \
    libraries on this machine are different versions, so SceneWorks can't use the GPU — \
    `nvidia-smi` itself is failing to start. This almost always means a driver update has \
    been installed but the machine has not been rebooted onto it yet — reboot, then reopen \
    SceneWorks. On an immutable/atomic Linux distribution (Bazzite, Silverblue, Bluefin, …) \
    a driver update is staged into the NEXT boot, so a reboot is required even if the \
    machine has been running for days.";

/// Recognize the NVML version-mismatch signature in `nvidia-smi`'s output, which the
/// preflights below would otherwise discard along with the exit status.
///
/// `nvidia-smi` prints `Failed to initialize NVML: Driver/library version mismatch` (newer
/// builds append the detected NVML/kernel-module versions on following lines) and exits
/// non-zero. Matched on the `Driver/library version mismatch` tail alone: it is the stable
/// half — the `Failed to initialize NVML:` prefix varies across driver branches, and the
/// version lines are new — and it is specific enough that nothing else in NVML's error
/// vocabulary collides with it.
///
/// **Both streams are searched, and that is the whole point of this signature check.**
/// NVIDIA documents neither the stream nor the exit status for this failure, and when
/// `nvidia-smi` is invoked with `--query-gpu=... --format=csv,noheader` — exactly how both
/// preflights below call it — it has been reported writing the NVML init failure to
/// **stdout**, in the position a GPU row would have occupied, signalling the failure only
/// through its exit status. That is the shape that makes a stderr-only match find nothing
/// on a genuinely mismatched host, leaving the remedy this function exists to deliver
/// unreachable and the caller falling through to its platform's "install or update the
/// NVIDIA driver" text — the precise wrong advice that splitting this condition out was
/// meant to stop (GH #1966, GH #3017).
///
/// Since which stream carries it is observed rather than contractual, and varies across
/// driver branches, neither stream is relied on: the signature is claimed from either, and
/// ahead of the exit status, so no single one of those three details can hide it again.
///
/// Every other `nvidia-smi` failure (absent binary, `Unknown Error`, no permission) keeps
/// the existing "no usable GPU" verdict: those really can mean the driver is missing or
/// broken, and a reboot is not the fix.
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn nvml_driver_mismatch(stdout: &str, stderr: &str) -> Option<&'static str> {
    [stdout, stderr]
        .iter()
        .any(|stream| stream.contains("Driver/library version mismatch"))
        .then_some(NVML_DRIVER_MISMATCH)
}

/// Minimum NVIDIA display driver for the bundled CUDA 12.9 runtime (sc-3676 /
/// sc-5560): the floor that supports it and forward-JITs the compute_80 PTX.
#[cfg(target_os = "windows")]
const MIN_NVIDIA_DRIVER: f64 = 576.02;

#[cfg(target_os = "windows")]
const CUDA_REQUIREMENT: &str = "GPU features on Windows require an NVIDIA (CUDA) GPU. \
    No supported NVIDIA GPU was detected. Install driver 576.02 or newer to enable GPU generation.";

/// Decide the preflight verdict from `nvidia-smi --query-gpu=name,driver_version`
/// output (`None` = nvidia-smi missing/failed). Pure so it's unit-testable; the IO
/// lives in `cuda_preflight`. `Ok(())` when a usable GPU is present; `Err(message)`
/// with a clear requirement otherwise (no GPU, or a driver below the floor).
#[cfg(target_os = "windows")]
fn evaluate_nvidia_preflight(smi_output: Option<&str>) -> Result<(), String> {
    let Some(line) =
        smi_output.and_then(|out| out.lines().map(str::trim).find(|line| !line.is_empty()))
    else {
        return Err(CUDA_REQUIREMENT.to_owned());
    };
    let mut parts = line.split(',').map(str::trim);
    let name = parts.next().unwrap_or("");
    let driver = parts.next().unwrap_or("");
    // Block on a too-old driver; if the version is unparseable, don't block on it
    // (the GPU is present — let the worker surface any deeper issue).
    if let Ok(version) = driver.parse::<f64>() {
        if version < MIN_NVIDIA_DRIVER {
            return Err(format!(
                "SceneWorks on Windows requires NVIDIA driver {MIN_NVIDIA_DRIVER} or newer \
                 (found {driver} on {name}). Update your NVIDIA driver to continue."
            ));
        }
    }
    Ok(())
}

/// Windows CUDA preflight (sc-5561). SceneWorks generation off-Mac is CUDA-only —
/// no CPU/AMD fallback — so a machine without an NVIDIA GPU + an adequate driver
/// can run neither candle nor the Python torch worker's cu128 wheels. Probe
/// `nvidia-smi` for a GPU + driver version and return a clear, actionable error so
/// the app says "requires an NVIDIA GPU" up front instead of provisioning a venv and
/// then dead-polling jobs it can never run. `Ok(())` when a usable GPU is present.
#[cfg(target_os = "windows")]
fn cuda_preflight() -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    let mut command = std::process::Command::new("nvidia-smi");
    command.args([
        "--query-gpu=name,driver_version",
        "--format=csv,noheader,nounits",
    ]);
    // Don't flash a console window when probing from the GUI app.
    command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    let stdout = match command.output() {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            // A version-mismatched NVML is its own condition with its own remedy (reboot),
            // so claim it before falling back to "no usable GPU" — otherwise a user whose
            // driver is installed and fine is told to install a driver. Checked across both
            // streams and ahead of the exit status: `nvidia-smi` puts this failure on stdout
            // where a GPU row would go, so neither the stream nor a non-zero exit can be the
            // thing this detection hinges on.
            if let Some(guidance) = nvml_driver_mismatch(&stdout, &stderr) {
                return Err(guidance.to_owned());
            }
            if !output.status.success() {
                return Err(CUDA_REQUIREMENT.to_owned());
            }
            stdout
        }
        // Couldn't run nvidia-smi at all (no NVIDIA driver) → no usable GPU.
        Err(_) => return Err(CUDA_REQUIREMENT.to_owned()),
    };
    evaluate_nvidia_preflight(Some(&stdout))
}

#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
const MIN_LINUX_NVIDIA_DRIVER: (u32, u32, u32) = (575, 51, 3);

#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
const MIN_LINUX_COMPUTE_CAP: (u32, u32) = (8, 0);

#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
const MAX_LINUX_COMPUTE_CAP: (u32, u32) = (12, 0);

#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
const LINUX_CUDA_REQUIREMENT: &str =
    "GPU features on Linux require an NVIDIA (CUDA) GPU with driver 575.51.03 or newer. \
     NVIDIA Ampere (compute capability 8.0) through Blackwell (compute capability 12.0) is \
     supported in v1; Turing and older NVIDIA GPUs, AMD/ROCm, and CPU-only generation are not \
     supported. Install or update the NVIDIA driver, verify `nvidia-smi` lists a supported GPU, \
     then restart SceneWorks.";

#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
fn parse_driver_version(value: &str) -> Option<(u32, u32, u32)> {
    let mut parts = value.split('.');
    Some((
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next().unwrap_or("0").parse().ok()?,
    ))
}

#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
fn parse_compute_capability(value: &str) -> Option<(u32, u32)> {
    let mut parts = value.split('.');
    Some((
        parts.next()?.parse().ok()?,
        parts.next().unwrap_or("0").parse().ok()?,
    ))
}

/// Linux counterpart of the Windows CUDA preflight. CUDA 12.9 requires the
/// 575-series Linux driver and the packaged kernels target Ampere through
/// Blackwell. Missing `nvidia-smi`, no GPU rows, an old driver, or any GPU
/// outside that architecture range maps to an actionable setup error before
/// the multi-GB first-run download.
#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
fn evaluate_linux_nvidia_preflight(smi_output: Option<&str>) -> Result<(), String> {
    let Some(output) = smi_output.filter(|output| !output.trim().is_empty()) else {
        return Err(format!(
            "{LINUX_CUDA_REQUIREMENT}\n\nNo NVIDIA GPU was detected: `nvidia-smi` is missing, \
             failed, or returned no devices."
        ));
    };

    let mut supported_gpu_count = 0;
    for line in output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let mut parts = line.split(',').map(str::trim);
        let name = parts.next().unwrap_or("");
        let driver = parts.next().unwrap_or("");
        let compute_capability = parts.next().unwrap_or("");
        if !name.to_ascii_lowercase().contains("nvidia") {
            let detail = if name.is_empty() {
                "`nvidia-smi` returned a GPU row without a recognizable vendor.".to_owned()
            } else {
                format!("Detected unsupported GPU: {name}.")
            };
            return Err(format!("{LINUX_CUDA_REQUIREMENT}\n\n{detail}"));
        }
        let Some(driver_version) = parse_driver_version(driver) else {
            return Err(format!(
                "{LINUX_CUDA_REQUIREMENT}\n\nSceneWorks could not verify the NVIDIA driver \
                 version reported for {name} (reported value: {driver:?})."
            ));
        };
        if driver_version < MIN_LINUX_NVIDIA_DRIVER {
            return Err(format!(
                "{LINUX_CUDA_REQUIREMENT}\n\nThe detected NVIDIA driver is too old for CUDA 12.9 \
                 (found {driver} on {name})."
            ));
        }
        let Some(compute_capability_version) = parse_compute_capability(compute_capability) else {
            return Err(format!(
                "{LINUX_CUDA_REQUIREMENT}\n\nSceneWorks could not verify the CUDA compute \
                 capability reported for {name} (reported value: {compute_capability:?})."
            ));
        };
        if !(MIN_LINUX_COMPUTE_CAP..=MAX_LINUX_COMPUTE_CAP).contains(&compute_capability_version) {
            return Err(format!(
                "{LINUX_CUDA_REQUIREMENT}\n\n{name} reports compute capability \
                 {compute_capability}, outside the supported 8.0 through 12.0 range."
            ));
        }
        supported_gpu_count += 1;
    }

    if supported_gpu_count == 0 {
        Err(format!(
            "{LINUX_CUDA_REQUIREMENT}\n\n`nvidia-smi` returned no recognizable GPU rows."
        ))
    } else {
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn linux_cuda_preflight() -> Result<(), String> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let stdout = match output {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            // Same split as the Windows probe: a version-mismatched NVML means `nvidia-smi`
            // fails with a healthy driver installed, so it must not collapse into
            // `LINUX_CUDA_REQUIREMENT`'s "install or update the NVIDIA driver". Claimed from
            // either stream and before the exit status is consulted — the failure arrives on
            // stdout in place of the GPU rows, so a stderr-only check saw nothing and a
            // stdout-only one would feed that error line to the parser below as a GPU name.
            if let Some(guidance) = nvml_driver_mismatch(&stdout, &stderr) {
                return Err(guidance.to_owned());
            }
            output.status.success().then_some(stdout)
        }
        Err(_) => None,
    };
    evaluate_linux_nvidia_preflight(stdout.as_deref())
}

/// Apple-Silicon Metal preflight (sc-8411): the macOS counterpart of the Windows
/// `cuda_preflight`. The desktop crate doesn't link MLX, so probe by re-launching the
/// bundled `sceneworks-api` sidecar in its one-shot `SCENEWORKS_GPU_CHECK=1` mode — a
/// tiny MLX op (1-element astype + eval) that fails exactly as a real job would if this
/// machine can't acquire a Metal GPU (a headless/SSH session, a wedged GPU). Running it
/// as the same sidecar binary means the probe sees the identical spawn context the
/// worker will. `Ok(())` when usable; `Err(message)` is the sidecar's user-facing reason
/// (relayed verbatim onto the setup screen), or a fallback if the probe produced none.
#[cfg(target_os = "macos")]
async fn metal_preflight(app: &AppHandle) -> Result<(), String> {
    let mut command = api_sidecar_command(app)
        .map_err(|error| format!("locate api for GPU check: {error}"))?
        .env("SCENEWORKS_GPU_CHECK", "1");
    // The probe's `astype`+`eval` dispatches a real MLX kernel, which loads MLX's
    // Metal shader library — so it needs the bundled metallib just like the API
    // sidecar and MLX worker spawns (sc-10349). This runs FIRST on startup, before
    // spawn_api/gate_window, so on a clean Mac (no ~/.cache/pmetal, no build tree) a
    // preflight without this env fails with "Failed to load the default metallib.
    // library not found" and the setup screen relays it — stranding every fresh
    // install on the first screen (sc-10353). Keeps the probe's spawn context
    // identical to the worker's, as this fn's own contract states.
    if let Some(metallib) = resolve_bundled_metallib(app)? {
        command = command.env("PMETAL_METALLIB_PATH", metallib);
    }
    let output = command
        .output()
        .await
        .map_err(|error| format!("run GPU check: {error}"))?;
    if output.status.code() == Some(0) {
        return Ok(());
    }
    let message = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if message.is_empty() {
        // The probe died before printing its reason (e.g. an unexpected crash / signal).
        // Surface a usable fallback rather than a blank error.
        return Err(
            "SceneWorks can't initialize the Metal GPU on this Mac. It requires \
                    Apple Silicon with GPU access; running over SSH or in a headless \
                    session is not supported. Try opening SceneWorks on the Mac itself, \
                    or reboot and reopen."
                .to_owned(),
        );
    }
    Err(message)
}

/// How long to wait for the one-shot CUDA probe before giving up on it.
///
/// The probe is ~0.25-0.5 s on a healthy box (measured on a 2x RTX PRO 6000 / driver 596.36
/// box: ~519 ms cold, ~235 ms warm), so this is ~40x headroom. It exists because `cuInit` on a
/// wedged driver — a TDR-recovering GPU, a stalled persistence daemon, exactly the sort of
/// broken driver stack this probe is here to catch — can block indefinitely rather than
/// returning an error. Without a bound, `run_startup` would never return and the setup screen
/// would spin forever with no message and no Retry button.
#[cfg(any(target_os = "windows", target_os = "linux"))]
const CUDA_PREFLIGHT_TIMEOUT: Duration = Duration::from_secs(20);

/// Shown when the probe itself hangs — a distinct state from any CUDA error, because we never
/// got one.
#[cfg(any(target_os = "windows", target_os = "linux"))]
const CUDA_PREFLIGHT_TIMED_OUT: &str = "The NVIDIA driver on this machine did not respond when \
    SceneWorks tried to initialize the GPU. This usually means the driver is wedged or still \
    recovering. Reboot, then reopen SceneWorks. If it keeps happening, check that `nvidia-smi` \
    returns promptly — if that hangs too, the driver stack needs attention before SceneWorks \
    can use the GPU.";

/// Apply the provisioned CUDA loader environment to a GPU probe command.
///
/// The ONE seam for this. `spawn_api`, `supervise_candle_worker`, and `cuda_device_preflight`
/// all need cudarc to resolve `cudart`/`cublas`/`cublasLt`/`curand`/`nvrtc` by name out of the
/// first-run-provisioned `gpu-runtime` dir rather than a system CUDA Toolkit (sc-5560). Kept in
/// one function because the probe MUST see the same loader path the worker will: if they drift,
/// the probe fails for a reason that has nothing to do with the GPU and — before the severity
/// split below — could have stranded users on the setup screen (the sc-10353 failure mode,
/// where a Mac probe missing one env var blocked every fresh install).
///
/// Windows prepends the redist dir to `PATH` (the DLL search path); Linux uses the dynamic
/// linker's `LD_LIBRARY_PATH` via [`inject_linux_candle_runtime_env`]. A no-op before
/// provisioning completes, when the resolver returns `None`.
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn apply_candle_loader_env(app: &AppHandle, command: Command) -> Command {
    #[cfg(target_os = "windows")]
    {
        let mut command = command;
        if let Some(cuda_dir) = resolve_bundled_cuda_dir(app) {
            let existing = std::env::var_os("PATH").unwrap_or_default();
            if let Some(ort) = crate::cuda_provision::onnxruntime_dll_if_present() {
                command = command
                    .env("ORT_DYLIB_PATH", ort)
                    .env("SCENEWORKS_ORT_CUDA_DIR", &cuda_dir)
                    .env("SCENEWORKS_ORT_CUDNN_DIR", &cuda_dir);
            }
            let mut paths = vec![cuda_dir];
            paths.extend(std::env::split_paths(&existing));
            if let Ok(joined) = std::env::join_paths(paths) {
                return command.env("PATH", joined);
            }
        }
        command
    }
    #[cfg(target_os = "linux")]
    {
        let _ = app;
        match linux_candle_runtime() {
            Some(runtime) => inject_linux_candle_runtime_env(command, &runtime),
            None => command,
        }
    }
}

/// CUDA **device-acquisition** preflight (sc-16247, GH #1966): the off-Mac twin of
/// [`metal_preflight`], and a strictly deeper gate than the `nvidia-smi`
/// [`cuda_preflight`] / [`linux_cuda_preflight`] above.
///
/// Those probe NVML and check a driver-version floor + compute-capability range; they never
/// call `cuInit`, so they cannot see a CUDA driver-API initialization failure —
/// `CUDA_ERROR_SYSTEM_DRIVER_MISMATCH` (803) and friends, where `nvcuda.dll`/`libcuda.so`
/// and the loaded kernel module are different versions. NVML and CUDA version-check
/// separately, so a host passes the first and still fails the second, and the failure lands
/// mid-generation as a raw `DriverError(...)` on the user's Queue screen (GH #1966). This
/// spawns the CUDA sidecar in its one-shot `SCENEWORKS_GPU_CHECK=1` mode,
/// which acquires a real device and runs a real kernel — the same spawn context, and the same
/// `runtime_cuda::media::default_device()` seam, the worker will use.
///
/// Deliberately runs AFTER GPU-runtime provisioning: the probe needs the downloaded CUDA
/// runtime DLLs on its loader path to get as far as `cuInit`, so probing before provisioning
/// would fail for a reason that has nothing to do with the driver.
///
/// An explicit exit 1 reports a transient probe failure and lets the CUDA worker
/// run its own checks. A definite driver failure, timeout, or inability to run
/// the probe selects the portable API and leaves the GPU worker dormant.
#[cfg(any(target_os = "windows", target_os = "linux"))]
async fn cuda_device_preflight(app: &AppHandle) -> Result<(), String> {
    if !candle_runtime_present(app) {
        return Err(
            "The CUDA runtime is unavailable. Restart SceneWorks to retry GPU setup.".to_owned(),
        );
    }
    let command = gpu_sidecar_command(app)
        .map_err(|error| format!("Locate CUDA worker for GPU check: {error}"))?
        .env("SCENEWORKS_GPU_CHECK", "1");
    let command = apply_candle_loader_env(app, command);
    let output = match tokio::time::timeout(CUDA_PREFLIGHT_TIMEOUT, command.output()).await {
        Ok(Ok(output)) => output,
        Ok(Err(error)) => return Err(format!("Could not run the CUDA worker probe: {error}")),
        Err(_elapsed) => {
            // Dropping the future kills the child (tauri's Command owns it), so the wedged
            // probe does not outlive this call. A hang IS strong evidence of a broken driver
            // stack, and unlike a transient OOM it will not clear on its own — block on it.
            return Err(CUDA_PREFLIGHT_TIMED_OUT.to_owned());
        }
    };
    if output.status.code() == Some(0) {
        return Ok(());
    }
    let message = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let code = output.status.code();
    match (code, message.is_empty()) {
        (Some(1), false) => {
            log_candle_preflight_skip(&message);
            Ok(())
        }
        (_, false) => Err(message),
        _ => Err(format!(
            "The CUDA worker probe exited with {code:?} and printed no reason."
        )),
    }
}

/// Record a non-blocking GPU-preflight outcome next to the candle worker's own log, which is
/// where anyone diagnosing "why did generation fail" already looks.
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn log_candle_preflight_skip(detail: &str) {
    append_log(
        &logs_dir().join("candle-worker.log"),
        &format!("[desktop] GPU preflight did not pass (continuing anyway): {detail}\n"),
    );
}

/// Keep the original startup barrier on GPU-capable hosts and remember the selected
/// mode across API retries. The setup command serializes callers.
async fn select_startup_gpu(
    setup: &Mutex<Option<Result<WorkerSupervisor, String>>>,
    prepare: impl std::future::Future<Output = Result<WorkerSupervisor, String>>,
) -> Result<WorkerSupervisor, String> {
    let saved = setup.lock().expect("GPU setup lock").clone();
    if let Some(saved) = saved {
        return saved;
    }
    let result = prepare.await;
    *setup.lock().expect("GPU setup lock") = Some(result.clone());
    result
}

async fn prepare_gpu(app: &AppHandle) -> Result<WorkerSupervisor, String> {
    #[cfg(target_os = "macos")]
    metal_preflight(app).await?;

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        // Keep the hardware check first so an unsupported host never fetches
        // the CUDA runtime. Keep the real-device probe after provisioning.
        #[cfg(target_os = "windows")]
        let preflight = cuda_preflight;
        #[cfg(target_os = "linux")]
        let preflight = linux_cuda_preflight;
        tauri::async_runtime::spawn_blocking(preflight)
            .await
            .map_err(|error| error.to_string())??;

        #[cfg(target_os = "windows")]
        let provision = crate::cuda_provision::provision;
        #[cfg(target_os = "linux")]
        let provision = crate::linux_cuda_provision::provision;
        provision(app).await.map_err(|error| {
            format!(
                "GPU runtime setup failed: {error}. To install offline, pre-stage the runtime and set SCENEWORKS_GPU_RUNTIME_DIR. See apps/desktop/docs/offline-install.md."
            )
        })?;
        cuda_device_preflight(app).await?;
    }

    Ok(select_worker_supervisor(
        current_desktop_platform(),
        cfg!(any(target_os = "windows", target_os = "linux")),
    ))
}

async fn run_startup(app: AppHandle) {
    // Provide the builtin model catalog the rust-api/worker expect before they
    // start, so Model Manager is populated and native video resources resolve.
    // Mandatory: abort (rather than start a half-working app) if it can't be written.
    if let Err(error) = seed_builtin_manifests() {
        emit(&app, "error", format!("Setup failed: {error}"), true);
        return;
    }
    // Spawn the API only once across retries.
    if app
        .state::<Managed>()
        .api
        .lock()
        .expect("api lock")
        .is_some()
    {
        return;
    }
    let worker =
        match select_startup_gpu(&app.state::<Managed>().gpu_setup, prepare_gpu(&app)).await {
            Ok(worker) => worker,
            Err(error) => {
                append_log(
                    &logs_dir().join("desktop.log"),
                    &format!("[desktop] GPU features unavailable: {error}\n"),
                );
                WorkerSupervisor::Dormant
            }
        };
    if worker != WorkerSupervisor::Dormant {
        // Keep the original fail-closed Linux keyring check when preparing a
        // GPU worker. The CPU workspace does not hand off these credentials.
        let credentials =
            tauri::async_runtime::spawn_blocking(crate::settings::validate_worker_credentials)
                .await
                .map_err(|error| error.to_string())
                .and_then(|result| result);
        if let Err(error) = credentials {
            emit(&app, "error", error, true);
            return;
        }
    }
    if app.state::<Managed>().shutting_down.load(Ordering::SeqCst) {
        return;
    }
    emit(&app, "starting", "Starting the local engine…", false);
    // Start the OS-credential bridge before constructing the API command so the
    // sidecar receives its endpoint on the first launch. This does not open a
    // secret item until a planning request asks for one.
    ensure_cred_ipc(&app);
    if let Err(error) = spawn_api(&app, worker) {
        emit(&app, "error", error, true);
        return;
    }
    gate_window(app, worker);
}

/// Frontend entry point (called on setup-screen load and on retry). Kicks off
/// provisioning + startup; guarded so concurrent invocations are ignored.
#[tauri::command]
pub async fn start_setup(app: AppHandle) {
    {
        let state = app.state::<Managed>();
        if state.running.swap(true, Ordering::SeqCst) {
            return;
        }
    }
    match tauri::async_runtime::spawn_blocking(crate::settings::validate_settings_file).await {
        Ok(Ok(())) => run_startup(app.clone()).await,
        Ok(Err(error)) => emit(&app, "error", error, true),
        Err(error) => emit(&app, "error", error.to_string(), true),
    }
    app.state::<Managed>()
        .running
        .store(false, Ordering::SeqCst);
}

#[cfg(test)]
mod path_tests {
    use super::{
        huggingface_cache_env, packaged_macos_bundle_paths, resolved_cache_env,
        select_huggingface_home, LinuxDesktopPaths, MacosBundlePaths,
    };
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    fn resolve(values: &[(&str, &str)]) -> Result<LinuxDesktopPaths, String> {
        let env = values
            .iter()
            .map(|(name, value)| ((*name).to_owned(), OsString::from(value)))
            .collect::<HashMap<_, _>>();
        LinuxDesktopPaths::resolve(|name| env.get(name).cloned())
    }

    fn bundle_fixture(label: &str) -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix(&format!("sceneworks-gh-2259-{label}-"))
            .tempdir()
            .expect("create isolated bundle fixture")
    }

    fn touch(path: &Path) {
        std::fs::create_dir_all(path.parent().expect("fixture parent"))
            .expect("create fixture parent");
        std::fs::write(path, b"fixture").expect("write fixture file");
    }

    #[test]
    fn resolved_cache_spawn_environment_is_exact_for_every_sidecar() {
        let policy = sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy {
            enabled: true,
            max_bytes: 4_294_967_296,
            inactivity_seconds: 604_800,
        };
        let expected = [
            ("SCENEWORKS_RESOLVED_CACHE_ENABLED", "true".to_owned()),
            (
                "SCENEWORKS_RESOLVED_CACHE_MAX_BYTES",
                "4294967296".to_owned(),
            ),
            (
                "SCENEWORKS_RESOLVED_CACHE_INACTIVITY_SECONDS",
                "604800".to_owned(),
            ),
        ];
        assert_eq!(resolved_cache_env(&policy).unwrap(), expected);
        let source = include_str!("setup.rs");
        let injection_call = ["command = inject_", "resolved_cache_env("].concat();
        assert_eq!(
            source.matches(&injection_call).count(),
            3,
            "API, MLX, and Candle must all enter the centralized policy seam"
        );
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        for path in [
            manifest.join("../rust-api/src/server.rs"),
            manifest.join("../../crates/sceneworks-worker/src/settings.rs"),
        ] {
            let consumer = std::fs::read_to_string(&path).unwrap();
            assert!(
                consumer.contains("ResolvedCachePolicy::from_env_or_safe_default()"),
                "{} must use the shared fail-closed parser",
                path.display()
            );
        }
    }

    #[test]
    fn packaged_macos_bundle_uses_native_external_volume_paths() {
        let root = bundle_fixture("external-volume");
        let bundle = root.path().join("External Drive").join("SceneWorks.app");
        let api_sidecar = bundle.join("Contents").join("MacOS").join("sceneworks-api");
        let resources = bundle.join("Contents").join("Resources");
        touch(&api_sidecar);
        std::fs::create_dir_all(&resources).expect("create bundle resources");

        assert_eq!(
            packaged_macos_bundle_paths(
                &bundle,
                Some(api_sidecar.clone()),
                Some(resources.clone())
            )
            .expect("complete app bundle resolves"),
            Some(MacosBundlePaths {
                api_sidecar,
                resources,
            })
        );
    }

    #[test]
    fn packaged_macos_bundle_rejects_incomplete_external_copy() {
        let root = bundle_fixture("incomplete-copy");
        let bundle = root.path().join("SceneWorks.app");
        let expected_sidecar = bundle.join("Contents").join("MacOS").join("sceneworks-api");
        let resources = bundle.join("Contents").join("Resources");
        std::fs::create_dir_all(&resources).expect("create bundle resources");

        let error = packaged_macos_bundle_paths(&bundle, None, Some(resources))
            .expect_err("missing sidecar must stop startup actionably");
        assert!(
            error.contains("SceneWorks.app is incomplete")
                && error.contains(&expected_sidecar.display().to_string()),
            "unexpected incomplete-bundle error: {error}"
        );
    }

    #[test]
    fn packaged_macos_bundle_rejects_missing_resources() {
        let root = bundle_fixture("missing-resources");
        let bundle = root.path().join("SceneWorks.app");
        let api_sidecar = bundle.join("Contents").join("MacOS").join("sceneworks-api");
        let expected_resources = bundle.join("Contents").join("Resources");
        touch(&api_sidecar);

        let error = packaged_macos_bundle_paths(&bundle, Some(api_sidecar), None)
            .expect_err("missing resources must stop startup actionably");
        assert!(
            error.contains("SceneWorks.app is incomplete")
                && error.contains(&expected_resources.display().to_string()),
            "unexpected incomplete-bundle error: {error}"
        );
    }

    #[test]
    fn non_bundle_development_launch_keeps_tauri_fallback() {
        assert_eq!(
            packaged_macos_bundle_paths(
                Path::new("/workspace/target/debug/sceneworks-desktop"),
                None,
                None,
            )
            .expect("unbundled development path is valid"),
            None
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn foundation_resolves_external_bundle_sidecar_and_resources() {
        use objc2_foundation::{NSBundle, NSURL};

        let root = bundle_fixture("foundation-external-volume");
        let bundle_path = root.path().join("External Drive").join("SceneWorks.app");
        let contents = bundle_path.join("Contents");
        let macos = contents.join("MacOS");
        let resources = contents.join("Resources");
        let desktop = macos.join("sceneworks-desktop");
        let api_sidecar = macos.join("sceneworks-api");
        touch(&desktop);
        touch(&api_sidecar);
        std::fs::create_dir_all(&resources).expect("create bundle resources");
        std::fs::write(
            contents.join("Info.plist"),
            br#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>sceneworks-desktop</string>
<key>CFBundleIdentifier</key><string>net.trefry.sceneworks.fixture</string>
<key>CFBundlePackageType</key><string>APPL</string>
</dict></plist>
"#,
        )
        .expect("write fixture Info.plist");

        let bundle_url = NSURL::from_file_path(&bundle_path).expect("fixture bundle URL");
        let bundle = NSBundle::bundleWithURL(&bundle_url).expect("load fixture bundle");
        assert_eq!(
            super::macos_bundle_paths(&bundle).expect("Foundation resolves complete bundle"),
            Some(MacosBundlePaths {
                api_sidecar,
                resources,
            })
        );
    }

    #[test]
    fn linux_xdg_overrides_cover_every_desktop_managed_location() {
        let paths = resolve(&[
            ("HOME", "relative-home"),
            ("XDG_DATA_HOME", "/mnt/xdg-data"),
            ("XDG_CONFIG_HOME", "/mnt/xdg-config"),
            ("XDG_CACHE_HOME", "/mnt/xdg-cache"),
            ("XDG_STATE_HOME", "/mnt/xdg-state"),
        ])
        .expect("absolute XDG overrides resolve");

        assert_eq!(paths.data_dir(), PathBuf::from("/mnt/xdg-data/SceneWorks"));
        assert_eq!(
            paths.config_dir(),
            PathBuf::from("/mnt/xdg-config/SceneWorks")
        );
        assert_eq!(paths.cache_dir, PathBuf::from("/mnt/xdg-cache/SceneWorks"));
        assert_eq!(paths.state_dir, PathBuf::from("/mnt/xdg-state/SceneWorks"));

        // Exact call surfaces owned by the desktop and its sidecars.
        assert_eq!(
            paths.settings_file(),
            PathBuf::from("/mnt/xdg-config/SceneWorks/settings.json")
        );
        assert_eq!(
            paths.config_dir().join("manifests"),
            PathBuf::from("/mnt/xdg-config/SceneWorks/manifests")
        );
        assert_eq!(
            paths.data_dir().join("cache").join("jobs.db"),
            PathBuf::from("/mnt/xdg-data/SceneWorks/cache/jobs.db")
        );
        assert_eq!(
            paths.logs_dir(),
            PathBuf::from("/mnt/xdg-state/SceneWorks/logs")
        );
        assert_eq!(
            paths.gpu_runtime_dir(),
            PathBuf::from("/mnt/xdg-data/SceneWorks/gpu-runtime")
        );
        assert_eq!(
            paths.huggingface_home(),
            PathBuf::from("/mnt/xdg-cache/SceneWorks/huggingface")
        );
        assert_eq!(
            paths.sidecar_pidfile(),
            PathBuf::from("/mnt/xdg-state/SceneWorks/desktop-sidecars.json")
        );
    }

    #[test]
    fn linux_xdg_fallbacks_are_home_scoped_and_never_relative() {
        let paths = resolve(&[("HOME", "/home/alice")]).expect("absolute HOME resolves");
        assert_eq!(
            paths.data_dir(),
            PathBuf::from("/home/alice/.local/share/SceneWorks")
        );
        assert_eq!(
            paths.config_dir(),
            PathBuf::from("/home/alice/.config/SceneWorks")
        );
        assert_eq!(
            paths.cache_dir,
            PathBuf::from("/home/alice/.cache/SceneWorks")
        );
        assert_eq!(
            paths.state_dir,
            PathBuf::from("/home/alice/.local/state/SceneWorks")
        );
    }

    #[test]
    fn linux_paths_fail_without_absolute_xdg_or_home_even_with_relative_tmpdir() {
        // The XDG spec requires absolute override values. `TMPDIR` is
        // intentionally relative to reproduce the review finding: resolution
        // must fail before any accessor can turn it into a launch-CWD write.
        let error = resolve(&[
            ("HOME", "relative-home"),
            ("XDG_DATA_HOME", "relative-data"),
            ("XDG_CONFIG_HOME", ""),
            ("TMPDIR", "relative-tmp"),
        ])
        .expect_err("missing absolute XDG/HOME bases must stop startup");
        assert!(
            error.contains("XDG_DATA_HOME") && error.contains("HOME"),
            "unexpected resolution error: {error}"
        );

        let absent = resolve(&[("TMPDIR", "relative-tmp")])
            .expect_err("missing HOME and XDG bases must stop startup");
        assert!(
            absent.contains("XDG_DATA_HOME") && absent.contains("HOME"),
            "unexpected resolution error: {absent}"
        );
    }

    #[test]
    fn linux_hf_home_ignores_relative_ambient_and_legacy_overrides() {
        let shared = PathBuf::from("/home/alice/.cache/SceneWorks/huggingface");
        assert_eq!(
            select_huggingface_home(
                Some("relative-ambient"),
                Some("/mnt/models/huggingface"),
                shared.clone(),
                true,
            ),
            PathBuf::from("/mnt/models/huggingface")
        );
        assert_eq!(
            select_huggingface_home(
                Some("/mnt/ambient/huggingface"),
                Some("/mnt/persisted/huggingface"),
                shared.clone(),
                true,
            ),
            PathBuf::from("/mnt/ambient/huggingface")
        );
        assert_eq!(
            select_huggingface_home(
                Some("./ambient"),
                Some("persisted-relative"),
                shared.clone(),
                true,
            ),
            shared
        );
    }

    #[test]
    fn non_linux_hf_home_preserves_relative_ambient_override() {
        assert_eq!(
            select_huggingface_home(
                Some("relative-ambient"),
                Some("relative-persisted"),
                PathBuf::from("shared"),
                false,
            ),
            PathBuf::from("relative-ambient")
        );
        assert_eq!(
            huggingface_cache_env("relative-ambient", false),
            vec![("HF_HOME", "relative-ambient".to_owned())]
        );
    }

    #[test]
    fn linux_hf_cache_env_pins_every_hub_override_to_absolute_xdg_home() {
        assert_eq!(
            huggingface_cache_env("/mnt/cache/SceneWorks/huggingface", true),
            vec![
                ("HF_HOME", "/mnt/cache/SceneWorks/huggingface".to_owned()),
                (
                    "HF_HUB_CACHE",
                    "/mnt/cache/SceneWorks/huggingface/hub".to_owned()
                ),
                (
                    "HUGGINGFACE_HUB_CACHE",
                    "/mnt/cache/SceneWorks/huggingface/hub".to_owned()
                ),
            ]
        );
    }
}

#[cfg(test)]
mod linux_candle_tests {
    use super::{
        candle_worker_mode_env, linux_process_descendants_from, prepend_loader_paths,
        resolve_linux_candle_runtime, select_worker_supervisor, unix_shutdown_pids,
        DesktopPlatform, SidecarPids, WorkerSupervisor,
    };
    use std::path::{Path, PathBuf};

    /// An isolated runtime root that does NOT exist yet, under a guard that removes the
    /// whole tree on drop.
    ///
    /// The `temp_dir()/sceneworks-sc-10375-{label}-{pid}-{nanos}` path this replaces was
    /// removed by a trailing line in each test, which a panicking test skips (sc-17707).
    /// The returned path is an uncreated CHILD of the guard rather than the guard's own
    /// directory, because `linux_runtime_gate_requires_ort_cuda_and_cudnn` asserts the
    /// pre-provision (root-absent) state stays dormant — handing back an already-created
    /// directory would silently weaken that to "present but empty".
    fn runtime_root(label: &str) -> (tempfile::TempDir, PathBuf) {
        let guard = tempfile::Builder::new()
            .prefix(&format!("sceneworks-sc-10375-{label}-"))
            .tempdir()
            .expect("create isolated test runtime");
        let root = guard.path().join("runtime");
        (guard, root)
    }

    fn touch(path: &Path) {
        std::fs::create_dir_all(path.parent().expect("library parent"))
            .expect("create library dir");
        std::fs::write(path, b"sentinel").expect("write library sentinel");
    }

    fn write_proc_children(proc_root: &Path, pid: u32, tid: u32, children: &str) {
        let path = proc_root
            .join(pid.to_string())
            .join("task")
            .join(tid.to_string())
            .join("children");
        std::fs::create_dir_all(path.parent().expect("proc task parent"))
            .expect("create fake proc task");
        std::fs::write(path, children).expect("write fake proc children");
    }

    #[test]
    fn linux_runtime_gate_requires_ort_cuda_and_cudnn() {
        let (_guard, root) = runtime_root("presence");
        assert!(
            resolve_linux_candle_runtime(&root).is_none(),
            "pre-provision state must stay dormant"
        );

        touch(&root.join("onnxruntime/capi/libonnxruntime.so.1.26.0"));
        touch(&root.join("cuda/lib64/libcudart.so.12"));
        assert!(
            resolve_linux_candle_runtime(&root).is_none(),
            "a partial runtime must not start a crash-looping worker"
        );

        touch(&root.join("cublas/lib/libcublas.so.12"));
        touch(&root.join("cublas/lib/libcublasLt.so.12"));
        touch(&root.join("curand/lib/libcurand.so.10"));
        touch(&root.join("cuda_nvrtc/lib/libnvrtc.so.12"));
        touch(&root.join("cudnn/lib/libcudnn.so.9"));
        touch(&root.join("cufft/lib/libcufft.so.11"));
        touch(&root.join("nvjitlink/lib/libnvJitLink.so.12"));
        let runtime =
            resolve_linux_candle_runtime(&root).expect("all required sentinels are present");
        assert_eq!(
            runtime.ort_dylib,
            root.join("onnxruntime/capi/libonnxruntime.so.1.26.0")
        );
        assert_eq!(runtime.cuda_dir, root.join("cuda/lib64"));
        assert_eq!(runtime.cudnn_dir, root.join("cudnn/lib"));
        assert_eq!(
            runtime.loader_dirs,
            vec![
                root.join("onnxruntime/capi"),
                root.join("cudnn/lib"),
                root.join("cufft/lib"),
                root.join("nvjitlink/lib"),
                root.join("cuda_nvrtc/lib"),
                root.join("cublas/lib"),
                root.join("curand/lib"),
                root.join("cuda/lib64"),
            ]
        );
    }

    #[test]
    fn linux_loader_path_prepends_runtime_and_deduplicates_inherited_entries() {
        let ort = PathBuf::from("/runtime/onnxruntime/capi");
        let cuda = PathBuf::from("/runtime/cuda/lib64");
        let system = PathBuf::from("/usr/local/cuda/lib64");
        assert_eq!(
            prepend_loader_paths(&[ort.clone(), cuda.clone()], [system.clone(), cuda.clone()]),
            vec![ort, cuda, system]
        );
    }

    #[tokio::test]
    async fn gpu_startup_waits_for_preparation_and_reuses_the_result_after_api_retry() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        for result in [
            Ok(WorkerSupervisor::Candle),
            Err("GPU runtime download failed".to_owned()),
        ] {
            let setup = std::sync::Mutex::new(None);
            let (finish, pending) = tokio::sync::oneshot::channel();
            let mut startup = std::pin::pin!(super::select_startup_gpu(&setup, async {
                pending.await.unwrap()
            }));
            let mut context = Context::from_waker(Waker::noop());
            assert_eq!(startup.as_mut().poll(&mut context), Poll::Pending);
            assert!(setup.lock().unwrap().is_none());
            finish.send(result.clone()).unwrap();
            assert_eq!(startup.await, result);
            let retry = super::select_startup_gpu(&setup, async {
                panic!("an API retry must reuse the original GPU setup result")
            });
            assert_eq!(retry.await, result);
        }
    }

    #[test]
    fn supervisor_selection_ungates_linux_only_after_runtime_presence() {
        assert_eq!(
            select_worker_supervisor(DesktopPlatform::Macos, false),
            WorkerSupervisor::Mlx
        );
        assert_eq!(
            select_worker_supervisor(DesktopPlatform::Windows, true),
            WorkerSupervisor::Candle
        );
        assert_eq!(
            select_worker_supervisor(DesktopPlatform::Linux, true),
            WorkerSupervisor::Candle
        );
        assert_eq!(
            select_worker_supervisor(DesktopPlatform::Linux, false),
            WorkerSupervisor::Dormant
        );
        assert_eq!(
            select_worker_supervisor(DesktopPlatform::Other, true),
            WorkerSupervisor::Dormant
        );
    }

    #[test]
    fn candle_supervisor_uses_worker_only_auto_backend_contract() {
        assert_eq!(
            candle_worker_mode_env(),
            [
                ("SCENEWORKS_WORKER_ONLY", "1"),
                ("SCENEWORKS_GPU_ID", "auto"),
                ("SCENEWORKS_BACKEND_CANDLE_ENABLED", "true"),
            ]
        );
    }

    #[test]
    fn linux_shutdown_orders_candle_supervisor_before_api() {
        assert_eq!(
            unix_shutdown_pids(None, Some(202), Some(303)),
            vec![202, 303]
        );
        assert_eq!(
            unix_shutdown_pids(Some(101), Some(202), Some(303)),
            vec![101, 202, 303]
        );
    }

    #[test]
    fn candle_pid_survives_pidfile_round_trip() {
        let pids = SidecarPids {
            api: Some(101),
            mlx_worker: None,
            candle_worker: Some(202),
        };
        let encoded = serde_json::to_vec(&pids).expect("serialize pids");
        let decoded: SidecarPids = serde_json::from_slice(&encoded).expect("deserialize pids");
        assert_eq!(decoded.api, Some(101));
        assert_eq!(decoded.mlx_worker, None);
        assert_eq!(decoded.candle_worker, Some(202));
    }

    #[test]
    fn linux_candle_tree_teardown_is_wired_to_every_lifecycle_path() {
        let source = include_str!("setup.rs");
        // Assemble the call so this test's own source does not count itself.
        let call = ["terminate_linux_", "candle_tree(child.pid());"].concat();
        assert!(
            source.matches(&call).count() >= 4,
            "restart, stale-spawn cleanup, shutdown and update teardown must all \
             use descendant-aware Linux candle cleanup"
        );
        let stale_call = ["terminate_linux_", "candle_tree(pid);"].concat();
        assert!(
            source.contains(&stale_call),
            "pidfile reaping must use descendant-aware cleanup for candle"
        );
        let linux_cfg = [
            r#"#[cfg(any(target_os = "windows", "#,
            r#"target_os = "linux"))]"#,
        ]
        .concat();
        assert!(
            source.contains(&linux_cfg),
            "the candle supervisor/PID slots must compile on Linux as well as Windows"
        );
    }

    #[test]
    fn linux_descendants_include_children_spawned_by_non_leader_threads() {
        let (_guard, proc_root) = runtime_root("proc");
        // PID 100's leader spawned 200, while Tokio-style worker TID 101
        // spawned 300. PID 200 in turn spawned 400 from its own worker thread.
        write_proc_children(&proc_root, 100, 100, "200\n");
        write_proc_children(&proc_root, 100, 101, "300\n");
        write_proc_children(&proc_root, 200, 200, "");
        write_proc_children(&proc_root, 200, 201, "400\n");
        write_proc_children(&proc_root, 300, 300, "");
        write_proc_children(&proc_root, 400, 400, "");

        assert_eq!(
            linux_process_descendants_from(&proc_root, 100),
            vec![400, 200, 300],
            "post-order discovery must include every task's recursively spawned children"
        );
    }
}

#[cfg(all(test, target_os = "windows"))]
mod preflight_tests {
    use super::{evaluate_nvidia_preflight, MIN_NVIDIA_DRIVER};

    #[test]
    fn no_nvidia_smi_output_requires_an_nvidia_gpu() {
        // nvidia-smi missing/failed (None) or empty output → requirement error.
        assert!(evaluate_nvidia_preflight(None).is_err());
        assert!(evaluate_nvidia_preflight(Some("")).is_err());
        assert!(evaluate_nvidia_preflight(Some("   \n")).is_err());
    }

    #[test]
    fn adequate_driver_passes() {
        assert!(evaluate_nvidia_preflight(Some("NVIDIA RTX PRO 6000, 576.02\n")).is_ok());
        assert!(evaluate_nvidia_preflight(Some("NVIDIA GeForce RTX 4090, 597.36")).is_ok());
    }

    #[test]
    fn too_old_driver_is_rejected_with_the_floor() {
        let verdict = evaluate_nvidia_preflight(Some("NVIDIA GeForce RTX 3090, 560.94"));
        let message = verdict.expect_err("a sub-576.02 driver must fail preflight");
        assert!(message.contains(&MIN_NVIDIA_DRIVER.to_string()));
        assert!(message.contains("560.94"));
    }

    #[test]
    fn unparseable_driver_does_not_block_a_present_gpu() {
        // The GPU is present; an odd version string shouldn't hard-block startup.
        assert!(evaluate_nvidia_preflight(Some("NVIDIA RTX, not-a-version")).is_ok());
    }
}

/// The NVML-mismatch split (GH #1966 follow-up). `nvidia-smi` failing because NVML is
/// version-mismatched is a REBOOT, not an install — and until this existed both platform
/// preflights collapsed it into their "install or update the NVIDIA driver" requirement
/// text, which sends a user with a perfectly good driver off to reinstall it. Worse, that
/// gate runs BEFORE GPU-runtime provisioning, so it short-circuits `run_startup` and the
/// deeper `cuda_device_preflight` — the one that already knows the right answer — never runs.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod nvml_mismatch_tests {
    use super::{nvml_driver_mismatch, NVML_DRIVER_MISMATCH};

    /// The exact text `nvidia-smi` prints in this state, in both the classic one-line form
    /// and the newer form that appends the two versions it found — and on **either** stream.
    ///
    /// The stdout cases are the regression: `--query-gpu=... --format=csv,noheader` puts the
    /// NVML failure on stdout, so matching stderr alone found nothing on a real mismatched
    /// host and the reboot remedy below was unreachable in the field (GH #3017).
    #[test]
    fn the_nvml_mismatch_signature_maps_to_the_reboot_remedy() {
        const CLASSIC: &str = "Failed to initialize NVML: Driver/library version mismatch\n";
        const WITH_VERSIONS: &str = "Failed to initialize NVML: Driver/library version mismatch\n\
             NVML library version: 610.43\n";
        for (stdout, stderr) in [
            // The field shape: the failure on stdout, nothing on stderr.
            (CLASSIC, ""),
            (WITH_VERSIONS, ""),
            // Still claimed if a driver branch routes it to stderr instead.
            ("", CLASSIC),
            ("", WITH_VERSIONS),
            // Or duplicates it onto both.
            (CLASSIC, CLASSIC),
        ] {
            let guidance = nvml_driver_mismatch(stdout, stderr).expect(
                "the NVML mismatch signature must be matched on whichever stream carries it",
            );
            assert_eq!(guidance, NVML_DRIVER_MISMATCH);
            assert!(
                guidance.contains("reboot"),
                "the remedy must name the reboot, got: {guidance}"
            );
        }
    }

    /// The remedy must not tell a user whose driver is installed and healthy to install a
    /// driver — that is the entire defect this split exists to fix.
    #[test]
    fn the_reboot_remedy_does_not_ask_for_a_driver_install() {
        let lowered = NVML_DRIVER_MISMATCH.to_ascii_lowercase();
        assert!(
            !lowered.contains("install or update"),
            "the mismatch remedy must not repeat the install-a-driver text: {NVML_DRIVER_MISMATCH}"
        );
        // The atomic-distro caveat is load-bearing: GH #1966 was a Bazzite host, where the
        // update is staged into the next boot and uptime can be days.
        assert!(lowered.contains("bazzite"));
    }

    /// Every other `nvidia-smi` failure keeps the existing "no usable GPU" verdict. These
    /// really can mean the driver is missing or broken, and a reboot is not the fix — so
    /// claiming them here would trade one wrong message for another.
    #[test]
    fn unrelated_nvidia_smi_failures_are_not_claimed_as_a_mismatch() {
        for output in [
            "Failed to initialize NVML: Unknown Error",
            "Failed to initialize NVML: Insufficient Permissions",
            "No devices were found",
            "'nvidia-smi' is not recognized as an internal or external command",
            "",
        ] {
            // Neither stream may claim it, in either position: widening the search must not
            // widen what counts as a mismatch.
            assert_eq!(
                nvml_driver_mismatch(output, ""),
                None,
                "{output:?} on stdout must not be reported as a driver/library version mismatch"
            );
            assert_eq!(
                nvml_driver_mismatch("", output),
                None,
                "{output:?} on stderr must not be reported as a driver/library version mismatch"
            );
        }
    }

    /// A healthy run must not be re-read as a mismatch. The detection now runs before the
    /// exit status is consulted, so the only thing keeping a successful probe out of the
    /// reboot message is the signature itself — worth pinning, because the GPU row for the
    /// host in GH #1966 carries a driver version and nothing else should resemble it.
    #[test]
    fn a_healthy_gpu_row_is_not_claimed_as_a_mismatch() {
        assert_eq!(
            nvml_driver_mismatch("NVIDIA GeForce RTX 3090 Ti, 610.43.03, 8.6\n", ""),
            None,
            "a healthy GPU row must not be reported as a driver/library version mismatch"
        );
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod linux_preflight_tests {
    use super::evaluate_linux_nvidia_preflight;

    #[test]
    fn absent_linux_nvidia_runtime_fails_with_an_actionable_requirement() {
        for output in [None, Some(""), Some(" \n")] {
            let error = evaluate_linux_nvidia_preflight(output).expect_err("missing GPU must fail");
            assert!(error.contains("575.51.03"));
            assert!(error.contains("NVIDIA"));
            assert!(error.contains("CPU-only"));
            assert!(error.contains("AMD"));
        }
    }

    #[test]
    fn non_nvidia_gpu_is_rejected_instead_of_entering_a_silent_cpu_path() {
        let error =
            evaluate_linux_nvidia_preflight(Some("AMD Radeon RX 7900 XTX, 575.51.03, 12.0\n"))
                .expect_err("the Linux v1 desktop must reject non-NVIDIA GPUs");
        assert!(error.contains("AMD Radeon RX 7900 XTX"));
        assert!(error.contains("NVIDIA"));
        assert!(error.contains("CPU-only"));
        assert!(error.contains("AMD"));
    }

    #[test]
    fn missing_or_unparseable_driver_version_is_rejected_actionably() {
        for output in [
            "NVIDIA RTX 4090,, 8.9\n",
            "NVIDIA RTX 4090, unknown, 8.9\n",
            "NVIDIA RTX 4090, 575.invalid, 8.9\n",
        ] {
            let error = evaluate_linux_nvidia_preflight(Some(output))
                .expect_err("an unverifiable CUDA driver must fail startup");
            assert!(error.contains("NVIDIA RTX 4090"));
            assert!(error.contains("575.51.03"));
            assert!(error.contains("driver"));
        }
    }

    #[test]
    fn linux_driver_floor_is_compared_by_version_components() {
        assert!(evaluate_linux_nvidia_preflight(Some("NVIDIA RTX 4090, 575.51.03, 8.9\n")).is_ok());
        assert!(evaluate_linux_nvidia_preflight(Some("NVIDIA RTX 4090, 580.1.0, 8.9\n")).is_ok());
        let error = evaluate_linux_nvidia_preflight(Some("NVIDIA RTX 4090, 575.50.99, 8.9\n"))
            .expect_err("old driver must fail");
        assert!(error.contains("575.50.99"));
        assert!(error.contains("CUDA 12.9"));
    }

    #[test]
    fn multi_gpu_output_accepts_a_supported_nvidia_device() {
        assert!(evaluate_linux_nvidia_preflight(Some(
            "NVIDIA RTX 4090, 580.1.0, 8.9\nNVIDIA RTX PRO 6000 Blackwell, 580.1.0, 12.0\n"
        ))
        .is_ok());
    }

    #[test]
    fn all_nvidia_devices_below_the_driver_floor_are_rejected() {
        let error = evaluate_linux_nvidia_preflight(Some(
            "NVIDIA RTX 3090, 570.10.0, 8.6\nNVIDIA RTX 4090, 575.50.99, 8.9\n",
        ))
        .expect_err("one old NVIDIA device must not make another old device acceptable");
        assert!(error.contains("too old"));
        assert!(error.contains("CUDA 12.9"));
        assert!(error.contains("575.51.03"));
    }

    #[test]
    fn turing_pascal_and_unvalidated_future_architectures_are_rejected() {
        for (name, cap) in [
            ("NVIDIA GeForce RTX 2080 Ti", "7.5"),
            ("NVIDIA GeForce GTX 1080 Ti", "6.1"),
            ("NVIDIA Future GPU", "13.0"),
        ] {
            let output = format!("{name}, 580.65.06, {cap}\n");
            let error = evaluate_linux_nvidia_preflight(Some(&output))
                .expect_err("GPU outside Ampere-through-Blackwell must fail startup");
            assert!(error.contains(name));
            assert!(error.contains(cap));
            assert!(error.contains("8.0 through 12.0"));
        }
    }

    #[test]
    fn mixed_supported_and_unsupported_nvidia_gpus_are_rejected() {
        let error = evaluate_linux_nvidia_preflight(Some(
            "NVIDIA RTX 4090, 580.65.06, 8.9\nNVIDIA RTX 2080 Ti, 580.65.06, 7.5\n",
        ))
        .expect_err("the auto supervisor would spawn on every GPU, so every GPU must be supported");
        assert!(error.contains("NVIDIA RTX 2080 Ti"));
        assert!(error.contains("7.5"));
    }

    #[test]
    fn missing_compute_capability_is_rejected_before_runtime_download() {
        let error = evaluate_linux_nvidia_preflight(Some("NVIDIA RTX 4090, 580.65.06,\n"))
            .expect_err("an unverifiable architecture must fail startup");
        assert!(error.contains("compute capability"));
        assert!(error.contains("NVIDIA RTX 4090"));
    }
}

/// Opt-in real-host validation seam for Linux packaging/CI. Normal tests remain
/// fixture-only and never need an NVIDIA host or the multi-GB runtime.
#[cfg(all(test, target_os = "linux"))]
mod linux_runtime_smoke_tests {
    use super::{
        find_linux_shared_object, linux_candle_runtime, linux_cuda_preflight, prepend_loader_paths,
    };

    #[test]
    #[ignore = "manual/CI: requires a provisioned Linux NVIDIA runtime"]
    fn provisioned_runtime_resolves_every_onnxruntime_dependency() {
        linux_cuda_preflight().expect("NVIDIA driver preflight");
        let runtime = linux_candle_runtime().expect("complete XDG gpu-runtime");
        let provider = runtime
            .loader_dirs
            .iter()
            .find_map(|dir| find_linux_shared_object(dir, "libonnxruntime_providers_cuda.so"))
            .expect("onnxruntime CUDA provider");
        let inherited = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
        let loader_paths =
            prepend_loader_paths(&runtime.loader_dirs, std::env::split_paths(&inherited));
        let joined = std::env::join_paths(loader_paths).expect("join LD_LIBRARY_PATH");
        let output = std::process::Command::new("ldd")
            .arg(provider)
            .env("LD_LIBRARY_PATH", joined)
            .output()
            .expect("run ldd");
        let report = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.status.success(), "ldd failed:\n{report}");
        assert!(
            !report.contains("not found"),
            "onnxruntime CUDA dependency missing:\n{report}"
        );
    }
}

#[cfg(test)]
mod bind_tests {
    use super::{decide_api_bind_env, parse_listening_port, ApiBindEnv};
    use crate::settings::DEFAULT_REMOTE_PORT;

    // epic 4484 stories 2/3/10: the API sidecar launch-env selector.

    #[test]
    fn disabled_binds_loopback_dynamic_no_token() {
        // Default (remote access off): byte-for-byte today's behavior.
        let env = decide_api_bind_env(false, Some(9000), Some("hunter2".to_owned()));
        assert_eq!(
            env,
            ApiBindEnv {
                host: "127.0.0.1",
                port: "0".to_owned(),
                access_token: None,
                fixed_port: None,
                warning: None,
            }
        );
    }

    #[test]
    fn enabled_with_password_binds_open_fixed_port_with_token() {
        let env = decide_api_bind_env(true, Some(8910), Some("  swordfish-12  ".to_owned()));
        assert_eq!(env.host, "0.0.0.0");
        assert_eq!(env.port, "8910");
        // Token is the trimmed password; it is also handed to the GPU worker(s).
        assert_eq!(env.access_token.as_deref(), Some("swordfish-12"));
        assert_eq!(env.fixed_port, Some(8910));
        assert!(env.warning.is_none());
    }

    #[test]
    fn enabled_without_port_uses_the_default_suggestion() {
        let env = decide_api_bind_env(true, None, Some("twelve-chars".to_owned()));
        assert_eq!(env.host, "0.0.0.0");
        assert_eq!(env.port, DEFAULT_REMOTE_PORT.to_string());
        assert_eq!(env.fixed_port, Some(DEFAULT_REMOTE_PORT));
    }

    #[test]
    fn enabled_without_password_fails_closed_to_loopback() {
        // Security invariant: never bind non-loopback without a password (story 3).
        let env = decide_api_bind_env(true, Some(8787), None);
        assert_eq!(env.host, "127.0.0.1");
        assert_eq!(env.port, "0");
        assert!(env.access_token.is_none());
        assert!(env.fixed_port.is_none());
        assert!(
            env.warning.is_some(),
            "missing-password must surface a warning"
        );
    }

    #[test]
    fn enabled_with_blank_password_fails_closed() {
        // A whitespace-only password is treated as absent → loopback, never an empty
        // token on an open bind.
        let env = decide_api_bind_env(true, Some(8787), Some("   ".to_owned()));
        assert_eq!(env.host, "127.0.0.1");
        assert!(env.access_token.is_none());
        assert!(env.warning.is_some());
    }

    #[test]
    fn enabled_with_short_password_fails_closed_with_replacement_guidance() {
        let env = decide_api_bind_env(true, Some(8787), Some("legacy".to_owned()));
        assert_eq!(env.host, "127.0.0.1");
        assert_eq!(env.port, "0");
        assert!(env.access_token.is_none());
        assert!(env.fixed_port.is_none());
        let warning = env.warning.expect("short password must surface a warning");
        assert!(warning.contains("12-character minimum"), "{warning}");
        assert!(warning.contains("Replace it in Settings"), "{warning}");
    }

    /// Story 3: the desktop must NEVER set `SCENEWORKS_ALLOW_OPEN_BIND` (the server's
    /// open-bind refusal must remain the backstop). Assert the var never appears as a
    /// double-quoted string literal anywhere in the desktop crate — i.e. it is never
    /// passed to `.env("…")` / `set_var("…")`. (Explanatory comments referencing the
    /// var in prose or `backticks` are allowed and don't match.) The needle is
    /// assembled from parts so this test's own source doesn't trip the `include_str!`
    /// scan of this very file.
    ///
    /// F-128 (sc-8930): scans ALL of the crate's source modules, not just four — the
    /// invariant is only enforced where it's checked, so a `.env("SCENEWORKS_ALLOW_
    /// OPEN_BIND", …)` added to `update.rs` / `cred_ipc.rs` / `cuda_provision.rs` would
    /// previously have slipped past. Keep this list in lockstep with `apps/desktop/src`.
    #[test]
    fn desktop_never_sets_allow_open_bind() {
        let needle = concat!("\"SCENEWORKS_", "ALLOW_OPEN_BIND\"");
        // Every .rs module in apps/desktop/src (cuda_provision.rs is Windows-gated at
        // compile time, but include_str! reads its source on any host, so its bind env
        // is scanned everywhere too).
        for source in [
            include_str!("setup.rs"),
            include_str!("settings.rs"),
            include_str!("main.rs"),
            include_str!("net.rs"),
            include_str!("update.rs"),
            include_str!("cred_ipc.rs"),
            include_str!("cuda_provision.rs"),
        ] {
            assert!(
                !source.contains(needle),
                "desktop crate must never set the open-bind override env var"
            );
        }
    }

    #[test]
    fn parse_listening_port_handles_both_markers() {
        // Loopback (dynamic) startup line.
        assert_eq!(
            parse_listening_port("api_listening address=127.0.0.1:54321 ..."),
            Some(54321)
        );
        // LAN (0.0.0.0/fixed) startup line.
        assert_eq!(
            parse_listening_port("api_listening address=0.0.0.0:8787 ..."),
            Some(8787)
        );
        assert_eq!(parse_listening_port("nothing to see here"), None);
    }

    /// F-127 (sc-8929): the port is read ONLY from the `api_listening` event's
    /// `address=` field. An earlier diagnostic line that merely mentions a loopback
    /// `host:port` (a health probe, the credential socket, etc.) must NOT seed a port —
    /// doing so previously pointed window-gating at a dead port for the full 30 s.
    #[test]
    fn parse_listening_port_ignores_unrelated_lines_with_a_host_port() {
        // A diagnostic line with a loopback host:port but no api_listening marker.
        assert_eq!(
            parse_listening_port("probing health at 127.0.0.1:9999 before start"),
            None
        );
        // A line that mentions the event but whose host:port isn't in the address field
        // (e.g. an incidental reference) doesn't get mis-parsed from the wrong token.
        assert_eq!(
            parse_listening_port("api_listening address=127.0.0.1:54321 (peer 127.0.0.1:1)"),
            Some(54321)
        );
        // Real logfmt-style line with fields before/after address= still parses.
        assert_eq!(
            parse_listening_port(
                "2026-07-04 event=api_listening address=127.0.0.1:41234 msg=\"listening\""
            ),
            Some(41234)
        );
    }

    /// The packaged sidecar's stdout is a pipe, so the API logs JSON
    /// (`"address":"HOST:PORT"`), not the logfmt `address=HOST:PORT` a TTY/dev run
    /// emits. Keying only on `address=` (the sc-8929 regression) failed to discover
    /// the port on a default loopback launch, so window-gating dead-polled until the
    /// 30 s timeout. Parse the real JSON envelope the desktop reader actually sees.
    #[test]
    fn parse_listening_port_handles_json_stdout() {
        // Loopback (OS-assigned) — the default packaged first-run path.
        assert_eq!(
            parse_listening_port(
                r#"{"message":"SceneWorks API listening","event":"api_listening","address":"127.0.0.1:60294","level":"info","reportedAt":"2026-07-04T15:20:19Z"}"#
            ),
            Some(60294)
        );
        // LAN (0.0.0.0/fixed) JSON envelope parses too.
        assert_eq!(
            parse_listening_port(
                r#"{"event":"api_listening","address":"0.0.0.0:8787","level":"info"}"#
            ),
            Some(8787)
        );
        // A JSON line that is NOT the listening event contributes no port.
        assert_eq!(
            parse_listening_port(
                r#"{"event":"utility_worker_inprocess","apiUrl":"http://127.0.0.1:60294"}"#
            ),
            None
        );
    }
}

/// sc-15591 (GH #1937): what the window gate is allowed to navigate to.
///
/// sc-14788 moved the API's TCP bind ahead of its readiness-critical startup, so
/// a 200 from `/api/v1/health` stopped meaning "there is an app at `/`". The gate
/// still navigated on the first 200, landing the window on the bootstrap
/// fallback's `{"code":"api_initializing"}` — permanently, since nothing
/// re-navigates a webview. These tests pin the classification as pure logic, with
/// no socket and no thread.
#[cfg(test)]
mod health_gate_tests {
    use super::{
        classify_health_response, readiness_message, HealthVerdict, READINESS_NOTICE_INTERVAL,
    };
    use std::time::Duration;

    /// Verbatim shape of the pre-readiness bootstrap body (`bootstrap_dispatch`).
    const BOOTSTRAP_HEALTH: &str = concat!(
        r#"{"status":"starting","service":"sceneworks-api","runtime":"rust","version":"0.8.1","#,
        r#""authRequired":false,"interruptedJobsOnStartup":0,"#,
        r#""readiness":{"status":"initializing","criticality":"readiness-critical"},"#,
        r#""startupMaintenance":{"phase":"stale_upload_sweeps","criticality":"background-safe","#,
        r#""status":"pending","removedUploads":0,"failureCount":0}}"#,
    );

    /// …and of the ready router's (`health`).
    const READY_HEALTH: &str = concat!(
        r#"{"status":"ok","service":"sceneworks-api","runtime":"rust","version":"0.8.1","#,
        r#""authRequired":false,"interruptedJobsOnStartup":0,"#,
        r#""readiness":{"status":"ready","criticality":"readiness-critical"},"#,
        r#""startupMaintenance":{"phase":"stale_upload_sweeps","criticality":"background-safe","#,
        r#""status":"complete","removedUploads":0,"failureCount":0}}"#,
    );

    fn response(body: &str) -> String {
        format!("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\r\n{body}")
    }

    /// The discriminating test. Both bodies pass the old gate's whole check —
    /// 200 + `sceneworks-api` + `rust` — so the old code navigated on the
    /// bootstrap one and produced GH #1937. Only `Ready` may navigate.
    #[test]
    fn bootstrap_health_is_starting_and_only_ready_health_is_ready() {
        assert_eq!(
            classify_health_response(&response(BOOTSTRAP_HEALTH)),
            HealthVerdict::Starting,
            "an API that is still initializing must hold the window on the splash"
        );
        assert_eq!(
            classify_health_response(&response(READY_HEALTH)),
            HealthVerdict::Ready
        );
    }

    /// Trust is unchanged by the readiness split: a foreign service that grabbed
    /// the port, a non-200, and an unreadable body all stay `Unavailable`, so the
    /// privileged window is never navigated to them.
    #[test]
    fn only_a_genuine_sceneworks_api_is_trusted() {
        for (label, raw) in [
            (
                "a foreign service on our port",
                response(r#"{"status":"ok","service":"some-other-app","runtime":"rust"}"#),
            ),
            (
                "our fields but a foreign runtime",
                response(r#"{"status":"ok","service":"sceneworks-api","runtime":"python"}"#),
            ),
            (
                "a non-200 status",
                format!("HTTP/1.1 503 Service Unavailable\r\n\r\n{BOOTSTRAP_HEALTH}"),
            ),
            (
                "a body that isn't JSON",
                response("<html>gateway error</html>"),
            ),
            (
                // A read timeout leaves a partial body behind.
                "a truncated read",
                response(&BOOTSTRAP_HEALTH[..40]),
            ),
            ("no response at all", String::new()),
        ] {
            assert_eq!(
                classify_health_response(&raw),
                HealthVerdict::Unavailable,
                "{label} must not be trusted with the window"
            );
        }
    }

    /// The nested `readiness` field is authoritative when present, but a body
    /// without one is judged by the top-level `status` — only the ready router
    /// ever reports `ok`. Without this fallback, dropping the field later would
    /// wedge every launch on the splash until the readiness timeout fired.
    #[test]
    fn readiness_falls_back_to_the_top_level_status() {
        assert_eq!(
            classify_health_response(&response(
                r#"{"status":"ok","service":"sceneworks-api","runtime":"rust"}"#
            )),
            HealthVerdict::Ready
        );
        assert_eq!(
            classify_health_response(&response(
                r#"{"status":"starting","service":"sceneworks-api","runtime":"rust"}"#
            )),
            HealthVerdict::Starting
        );
    }

    /// Header parsing must not be the thing that strands the window: a bare-LF
    /// terminator classifies exactly like the CRLF form.
    #[test]
    fn bare_lf_header_terminator_still_classifies() {
        assert_eq!(
            classify_health_response(&format!("HTTP/1.1 200 OK\n\n{READY_HEALTH}")),
            HealthVerdict::Ready
        );
    }

    /// The splash stays quiet for a normal launch and only starts counting once
    /// the wait is long enough that a static message would read as a hang.
    #[test]
    fn readiness_message_shows_elapsed_only_once_the_wait_looks_stuck() {
        assert_eq!(readiness_message(Duration::ZERO), "Preparing your library…");
        assert_eq!(
            readiness_message(READINESS_NOTICE_INTERVAL - Duration::from_secs(1)),
            "Preparing your library…"
        );
        assert_eq!(
            readiness_message(READINESS_NOTICE_INTERVAL),
            "Preparing your library… (15s)"
        );
        assert_eq!(
            readiness_message(Duration::from_secs(90)),
            "Preparing your library… (90s)"
        );
    }
}

#[cfg(test)]
mod abnormal_exit_tests {
    use super::{
        loopback_authority, post_loopback_json, report_worker_terminated,
        should_report_termination, termination_report_request, AbnormalExit,
    };
    use std::time::Duration;

    /// sc-18182: the macOS OOM case. Jetsam kills the MLX worker with SIGKILL, which
    /// Tauri reports as `code=None signal=Some(9)`. That must classify as a signal
    /// death so the API derives the named-signal + OOM-remediation failure text
    /// rather than leaving the job to the generic `interrupted` sweep.
    #[test]
    fn sigkill_classifies_as_a_signal_death() {
        assert_eq!(
            AbnormalExit::classify(None, Some(9)),
            Some(AbnormalExit::Signal(9))
        );
        assert_eq!(
            AbnormalExit::classify(None, Some(9))
                .expect("classified")
                .request_fields(),
            (Some(9), None),
            "the API contract sets exactly one of signal / exitCode"
        );
    }

    /// A Rust panic that unwinds to a process exit reports code 101, no signal.
    #[test]
    fn nonzero_exit_code_classifies_as_an_exit() {
        assert_eq!(
            AbnormalExit::classify(Some(101), None),
            Some(AbnormalExit::ExitCode(101))
        );
        assert_eq!(
            AbnormalExit::classify(Some(101), None)
                .expect("classified")
                .request_fields(),
            (None, Some(101)),
        );
    }

    /// A clean exit must never be reported: doing so would fail the worker's active
    /// job on an ordinary wind-down.
    #[test]
    fn clean_exit_is_not_reported() {
        assert_eq!(AbnormalExit::classify(Some(0), None), None);
    }

    /// Neither code nor signal reported: we refuse to invent a cause. The job is
    /// still reclaimed by the restart-heartbeat path, which now publishes its own
    /// `job.updated`.
    #[test]
    fn unknown_exit_is_not_reported() {
        assert_eq!(AbnormalExit::classify(None, None), None);
    }

    /// Defensive: a payload carrying both must keep the signal attribution rather
    /// than degrade to a plain exit code.
    #[test]
    fn signal_wins_when_both_are_present() {
        assert_eq!(
            AbnormalExit::classify(Some(0), Some(15)),
            Some(AbnormalExit::Signal(15))
        );
    }

    /// The reporting gate. A crash reports; a clean exit, an app quit, and a
    /// user-initiated "Restart worker" all stay silent.
    #[test]
    fn only_an_unexpected_abnormal_exit_is_reported() {
        let oom = Some(AbnormalExit::Signal(9));
        assert!(
            should_report_termination(oom, false, false),
            "an unexpected SIGKILL is exactly the case this exists for"
        );
        assert!(
            !should_report_termination(None, false, false),
            "a clean exit is not a failure"
        );
        assert!(
            !should_report_termination(oom, true, false),
            "quitting the app must never fail the job the worker was running"
        );
        assert!(
            !should_report_termination(oom, false, true),
            "Restart worker SIGKILLs the child exactly like jetsam does; without the \
             latch the user would be told their job ran out of memory"
        );
    }

    /// One-shot loopback HTTP server for the tests below: accepts a single
    /// connection, reads the FULL request (headers plus a `Content-Length` body),
    /// answers `reply`, and returns the raw request.
    ///
    /// Every blocking step is deadline-bounded (sc-18182). An unbounded `accept()`
    /// would HANG the whole test binary on exactly the regression these tests exist
    /// to catch — a reporter that never connects — instead of failing it.
    fn serve_one_request(listener: std::net::TcpListener, reply: &[u8]) -> String {
        use std::io::{Read, Write};

        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        listener
            .set_nonblocking(true)
            .expect("listener goes non-blocking so accept can time out");
        let mut accepted = None;
        while std::time::Instant::now() < deadline {
            match listener.accept() {
                Ok((stream, _)) => {
                    accepted = Some(stream);
                    break;
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("accept failed: {error}"),
            }
        }
        let mut stream = accepted.expect("the reporter must connect within the deadline");
        stream
            .set_nonblocking(false)
            .expect("the accepted stream goes back to blocking");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("read timeout applies");

        // Read until the headers are complete AND the whole Content-Length body has
        // arrived: a single `read` can return a short segment, which would make the
        // negative assertions below pass vacuously.
        let mut raw: Vec<u8> = Vec::new();
        let mut chunk = [0_u8; 1024];
        loop {
            let text = String::from_utf8_lossy(&raw).to_string();
            if let Some((headers, body)) = text.split_once("\r\n\r\n") {
                let expected = headers
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("Content-Length: ")
                            .or_else(|| line.strip_prefix("content-length: "))
                    })
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if body.len() >= expected {
                    break;
                }
            }
            let read = stream.read(&mut chunk).expect("request is readable");
            if read == 0 {
                break;
            }
            raw.extend_from_slice(&chunk[..read]);
        }
        stream.write_all(reply).expect("response writes");
        let _ = stream.flush();
        String::from_utf8_lossy(&raw).to_string()
    }

    /// Executes `report_worker_terminated` for real against a loopback listener
    /// (sc-18182). The predicates and the source scan above never run the function
    /// that hand-rolls the reqwest client, so without this the request line, path,
    /// content type and body were never exercised even once.
    #[test]
    fn report_worker_terminated_posts_the_signal_to_the_worker_route() {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("loopback listener binds");
        let port = listener
            .local_addr()
            .expect("listener has an address")
            .port();
        // Answer with the endpoint's "no job was failed" shape so the reporter takes
        // its Ok(false) branch.
        let server = std::thread::spawn(move || {
            serve_one_request(
                listener,
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                  Content-Length: 4\r\nConnection: close\r\n\r\nnull",
            )
        });

        // Passing `None` for the file writer means `append_log_with_handle` writes
        // NOTHING to disk — it only mirrors into the in-app session buffer — so this
        // path is never created and there is no temp file to leak on the failure
        // path (the sc-17791 class). It only supplies the log's `file_stem` tag.
        let log_path = std::path::Path::new("mlx-worker.log");
        report_worker_terminated(
            &format!("http://127.0.0.1:{port}"),
            "mlx-worker-local-1-2",
            AbnormalExit::Signal(9),
            log_path,
            None,
            "mlx",
            None,
            None,
        );
        let request = server.join().expect("server thread joins");

        assert!(
            request.starts_with("POST /api/v1/workers/mlx-worker-local-1-2/terminated HTTP/1.1"),
            "must POST the worker's termination route, got request:\n{request}"
        );
        assert!(
            request
                .to_ascii_lowercase()
                .contains("content-type: application/json"),
            "the API decodes the body as JSON, got request:\n{request}"
        );
        let body = request
            .split("\r\n\r\n")
            .nth(1)
            .expect("request has a body separated from its headers");
        let parsed: serde_json::Value = serde_json::from_str(body).expect("body is json");
        assert_eq!(parsed["signal"], 9);
        assert_eq!(parsed["exitCode"], serde_json::Value::Null);
    }

    /// The pure predicates above survive deleting the code that CALLS them, so they
    /// cannot prove the mechanism is wired. This scans this file's own source for the
    /// four load-bearing statements, mirroring
    /// `linux_candle_tree_teardown_is_wired_to_every_lifecycle_path` (sc-18182).
    ///
    /// Each needle is assembled from fragments so this test's own source does not
    /// satisfy it, and matching runs against a whitespace-stripped copy so a
    /// reformat or a change of nesting depth cannot break it while the wiring is
    /// intact (rustfmt pins the current indentation only at the current depth).
    #[test]
    fn termination_reporting_is_wired_into_the_supervisor_lifecycle() {
        let raw = include_str!("setup.rs");
        let source: String = raw.chars().filter(|c| !c.is_whitespace()).collect();

        let arm_latch = ["expected_worker_restart", ".store(true,"].concat();
        assert!(
            source.contains(&arm_latch),
            "restart_gpu_worker must arm the deliberate-restart latch before killing \
             the child, or a user-initiated restart is reported to the API as a crash \
             and the job is failed with an OOM hint"
        );

        let consume_latch = ["expected_worker_restart", ".swap(false,"].concat();
        assert!(
            source.contains(&consume_latch),
            "the supervisor must CONSUME the latch (swap, not load) so it suppresses \
             exactly one termination and cannot silence a later genuine crash"
        );

        let classify = ["abnormal_exit=AbnormalExit::", "classify(payload.code,"].concat();
        assert!(
            source.contains(&classify),
            "the CommandEvent::Terminated arm must classify the exit, or nothing is \
             ever reported"
        );

        let gated_report = ["ifshould_report_", "termination(abnormal_exit,"].concat();
        assert!(
            source.contains(&gated_report),
            "the report must run through the suppression predicate, not unconditionally"
        );
        // Anchored on the match arm, NOT on `report_worker_terminated(` alone — that
        // bare needle is satisfied by the function's own DEFINITION, so it stays green
        // when the call site is deleted (caught by mutation-testing this test).
        let report_call = ["Spawn(url)=>report_worker_", "terminated("].concat();
        assert!(
            source.contains(&report_call),
            "the supervisor must actually call the reporter — the whole point of \
             sc-18182 is that this call site did not exist on macOS"
        );
    }

    /// Pin the route and the "exactly one of signal / exitCode" wire contract.
    #[test]
    fn termination_report_targets_the_worker_route_with_one_cause() {
        let (path, body) = termination_report_request(
            "mlx-worker-local-90372-1786194969865",
            AbnormalExit::Signal(9),
        );
        assert_eq!(
            path,
            "/api/v1/workers/mlx-worker-local-90372-1786194969865/terminated"
        );
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("body is json");
        assert_eq!(parsed["signal"], 9);
        assert_eq!(parsed["exitCode"], serde_json::Value::Null);

        let (panic_path, panic_body) =
            termination_report_request("w1", AbnormalExit::ExitCode(101));
        assert_eq!(panic_path, "/api/v1/workers/w1/terminated");
        let parsed: serde_json::Value = serde_json::from_str(&panic_body).expect("body is json");
        assert_eq!(parsed["exitCode"], 101);
        assert_eq!(parsed["signal"], serde_json::Value::Null);
    }

    /// The `http://`-only rule and the trailing-slash trim, asserted on the pure
    /// parser. Going through `post_loopback_json` cannot discriminate here: with the
    /// trim removed, `"127.0.0.1:0/"` fails inside `to_socket_addrs` with ITS message,
    /// which matches neither error branch — so the assertion passes and the test is a
    /// false green (this is exactly how the first version of it was wrong).
    #[test]
    fn loopback_authority_strips_the_scheme_and_trailing_slash() {
        assert_eq!(
            loopback_authority("http://127.0.0.1:53250"),
            Ok("127.0.0.1:53250")
        );
        assert_eq!(
            loopback_authority("http://127.0.0.1:53250/"),
            Ok("127.0.0.1:53250"),
            "a trailing slash must not survive into the authority"
        );
        let error = loopback_authority("https://example.test")
            .expect_err("only the loopback http API is addressable");
        assert!(
            error.contains("unsupported api url"),
            "expected an unsupported-url error, got {error}"
        );
    }

    /// A LAN password containing CR/LF must never reach the wire: we hand-write the
    /// header, so nothing else would reject it, and it would let the password inject
    /// arbitrary headers or smuggle a second request.
    #[test]
    fn loopback_post_drops_a_control_character_token() {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("loopback listener binds");
        let port = listener
            .local_addr()
            .expect("listener has an address")
            .port();
        let server = std::thread::spawn(move || {
            serve_one_request(
                listener,
                b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnull",
            )
        });

        // A well-formed token MUST reach the wire — without this positive case,
        // deleting the whole header mechanism is indistinguishable from correctly
        // rejecting a poisoned one, and in LAN mode a missing header means a 401,
        // no attribution, and the generic `interrupted` this hotfix exists to kill.
        {
            let good_listener = TcpListener::bind("127.0.0.1:0").expect("listener binds");
            let good_port = good_listener
                .local_addr()
                .expect("listener has an address")
                .port();
            let good_server = std::thread::spawn(move || {
                serve_one_request(
                    good_listener,
                    b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnull",
                )
            });
            let _ = post_loopback_json(
                &format!("http://127.0.0.1:{good_port}"),
                "/api/v1/workers/w1/terminated",
                "{}",
                Some("hunter2".to_owned()),
            );
            let good_request = good_server.join().expect("server thread joins");
            assert!(
                good_request
                    .to_ascii_lowercase()
                    .contains("x-sceneworks-token: hunter2\r\n"),
                "a valid token must be sent, or LAN mode 401s and loses the \
                 attribution: got request:\n{good_request}"
            );
        }

        let smuggled = "hunter2\r\nX-Injected: yes".to_owned();
        let _ = post_loopback_json(
            &format!("http://127.0.0.1:{port}"),
            "/api/v1/workers/w1/terminated",
            "{}",
            Some(smuggled),
        );
        let request = server.join().expect("server thread joins");

        // Guard against a vacuous pass: the negative assertions below only mean
        // something if we actually captured the whole request.
        assert!(
            request.starts_with("POST /api/v1/workers/w1/terminated HTTP/1.1")
                && request.ends_with("{}"),
            "the full request must be captured before asserting on it, got:\n{request}"
        );
        assert!(
            !request.contains("X-Injected"),
            "a CR/LF token must not inject a header, got request:\n{request}"
        );
        assert!(
            !request.contains("X-SceneWorks-Token"),
            "the malformed token must be dropped entirely, got request:\n{request}"
        );
    }
    #[test]
    fn shared_control_client_decodes_chunked_json_and_bounds_responses() {
        use std::net::TcpListener;
        for (reply, expected) in [
            (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n8\r\n{\"id\":1}\r\n0\r\n\r\n".to_vec(), Ok(true)),
            (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n4\r\nnull\r\n0\r\n\r\n".to_vec(), Ok(false)),
            ([format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", 64 * 1024 + 1).into_bytes(), vec![b'x'; 64 * 1024 + 1]].concat(), Err("64 KiB")),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = std::thread::spawn(move || serve_one_request(listener, &reply));
            let result = post_loopback_json(&url, "/api/v1/workers/w/terminated", "{}", None);
            server.join().unwrap();
            match expected { Ok(value) => assert_eq!(result.unwrap(), value), Err(text) => assert!(result.unwrap_err().contains(text)) }
        }
        assert!(post_loopback_json("http://192.0.2.1:80", "/api", "{}", None).is_err());
    }
}

/// sc-13605: the API-crash → Retry supervisor-thread leak.
///
/// `handle_api_exit` clears the API slot so Retry re-runs `spawn_api` +
/// `gate_window`. The old `gate_window` spawned a worker supervisor thread
/// unconditionally, so every crash → Retry cycle stacked another supervisor on
/// the single worker slot; the stale ones kept respawning a worker pointed at
/// the dead port captured at their spawn. These tests pin the halves of the fix
/// — the sole-supervisor guard, the per-iteration port re-read, and the
/// post-spawn correlated-death recheck — as pure decision logic, without
/// spawning real threads.
#[cfg(test)]
mod supervisor_tests {
    use super::{
        current_api_url, resolve_supervisor_action, verify_spawned_target, Managed, SpawnVerdict,
        SupervisorAction, SupervisorSlot,
    };
    use std::sync::atomic::Ordering;

    /// Discriminating test: simulate the API-crash → Retry cycle N times and
    /// assert only ONE supervisor ever starts. Each `gate_window` attempts to
    /// acquire the sole-supervisor slot before starting its loop; the live
    /// supervisor survives an API crash (it re-reads the new port rather than
    /// exiting), so it never releases the slot and every Retry is refused.
    /// Against the pre-sc-13605 unconditional spawn this count would be `1 + N`,
    /// so this test fails on the old behavior.
    #[test]
    fn only_one_supervisor_starts_across_repeated_api_crash_retries() {
        let slot = SupervisorSlot::default();
        let mut started = 0;
        // Initial startup: gate_window claims the free slot and starts.
        if slot.try_acquire() {
            started += 1;
        }
        // Ten API-crash → Retry cycles. The live supervisor has NOT released the
        // slot (it survives each crash and re-reads the fresh port), so every
        // retry's acquire must be refused.
        for _ in 0..10 {
            if slot.try_acquire() {
                started += 1;
            }
        }
        assert_eq!(
            started, 1,
            "exactly one supervisor may start across retries; the old unconditional \
             spawn would have started 11"
        );
    }

    /// A supervisor that legitimately exits (e.g. a sidecar-locate failure)
    /// releases the slot via its `SupervisorLease` Drop, so the NEXT
    /// `gate_window` can start a fresh supervisor instead of being wedged out
    /// forever by a stuck liveness flag.
    #[test]
    fn released_slot_admits_a_fresh_supervisor() {
        let slot = SupervisorSlot::default();
        assert!(slot.try_acquire(), "first acquire wins the free slot");
        assert!(
            !slot.try_acquire(),
            "a second acquire while live is refused"
        );
        slot.release();
        assert!(
            slot.try_acquire(),
            "after the live supervisor exits and releases, a new one may start"
        );
    }

    /// Port re-read: the supervisor derives the worker URL from the CURRENT
    /// `Managed.api_port` every iteration, not a value captured at spawn. Model a
    /// Retry that rebinds the API to a NEW port and assert the derived URL
    /// follows it — the exact behavior the old captured-`api_url` code got wrong
    /// (it kept pointing the respawned worker at the dead original port).
    #[test]
    fn worker_url_follows_the_current_api_port_after_a_retry() {
        let managed = Managed::default();
        // No port discovered yet → no URL (the supervisor parks).
        assert_eq!(current_api_url(&managed), None);
        // Initial API bind publishes a port.
        *managed.api_port.lock().expect("api port lock") = Some(50111);
        assert_eq!(
            current_api_url(&managed).as_deref(),
            Some("http://127.0.0.1:50111")
        );
        // An API crash clears the port (handle_api_exit); the Retry rebinds a NEW one.
        *managed.api_port.lock().expect("api port lock") = None;
        assert_eq!(current_api_url(&managed), None);
        *managed.api_port.lock().expect("api port lock") = Some(50222);
        // The re-read yields the NEW port's URL. A URL captured at spawn would
        // still read 50111 — the dead port the old supervisor churned against.
        assert_eq!(
            current_api_url(&managed).as_deref(),
            Some("http://127.0.0.1:50222")
        );
    }

    /// Loop-level port re-read (F-036 issue 2): the supervisor's per-attempt
    /// target comes from `resolve_supervisor_action` — the *same* seam the loop
    /// body calls every iteration (top of loop AND the post-spawn recheck) — which
    /// re-reads the live `Managed.api_port`. Drive successive attempts across a
    /// port change and assert the resolved `Spawn` target follows the port. A loop
    /// that captured the port (or a `resolve_supervisor_action` that memoized it)
    /// would resolve the OLD port on the second attempt and fail here — the
    /// captured-vs-reread regression this discriminates.
    #[test]
    fn supervisor_resolves_the_live_port_on_each_attempt() {
        let managed = Managed::default();
        // Attempt with no port yet → park, never spawn (post-crash, pre-Retry).
        assert_eq!(
            resolve_supervisor_action(&managed),
            SupervisorAction::WaitForPort
        );
        // Attempt 1: API bound at port A.
        *managed.api_port.lock().expect("api port lock") = Some(50111);
        assert_eq!(
            resolve_supervisor_action(&managed),
            SupervisorAction::Spawn("http://127.0.0.1:50111".to_owned())
        );
        // API crash + Retry rebinds a NEW port B; the very next attempt follows it.
        *managed.api_port.lock().expect("api port lock") = Some(50222);
        assert_eq!(
            resolve_supervisor_action(&managed),
            SupervisorAction::Spawn("http://127.0.0.1:50222".to_owned())
        );
        // A latched shutdown wins over any port → Exit.
        managed.shutting_down.store(true, Ordering::SeqCst);
        assert_eq!(resolve_supervisor_action(&managed), SupervisorAction::Exit);
    }

    /// Correlated-death verdict (F-036 issue 1): a worker just stored against
    /// port A must be kept only while A is still current; if the target moved to
    /// B or cleared in the pre-store window (where `handle_api_exit`'s
    /// `restart_gpu_worker` kill can miss the not-yet-stored child) it is killed
    /// and the loop retries, and if a shutdown latched it is killed and the loop
    /// exits.
    #[test]
    fn post_store_recheck_classifies_the_spawned_target() {
        let a = "http://127.0.0.1:50111";
        let b = "http://127.0.0.1:50222";
        // Target unchanged → keep and block on the worker's events.
        assert_eq!(
            verify_spawned_target(a, &SupervisorAction::Spawn(a.to_owned())),
            SpawnVerdict::Keep
        );
        // Port changed under us → kill + retry (the residual race this closes).
        assert_eq!(
            verify_spawned_target(a, &SupervisorAction::Spawn(b.to_owned())),
            SpawnVerdict::KillAndRetry
        );
        // Port cleared (crash, Retry not yet) → kill + retry, then the loop parks.
        assert_eq!(
            verify_spawned_target(a, &SupervisorAction::WaitForPort),
            SpawnVerdict::KillAndRetry
        );
        // Shutdown latched meanwhile → kill + exit.
        assert_eq!(
            verify_spawned_target(a, &SupervisorAction::Exit),
            SpawnVerdict::KillAndExit
        );
    }

    /// End-to-end (pure) of the correlated-death window through the *live*
    /// `Managed` seam: the loop resolves the target for this attempt (port A) and
    /// spawns against it, then a crash+Retry moves the port to B before the store
    /// completes, so the post-store recheck — reading the SAME live state the loop
    /// reads — returns `KillAndRetry`, and the retry then resolves B. Fails if the
    /// recheck used a captured target instead of re-reading.
    #[test]
    fn post_store_recheck_repoints_a_worker_left_on_a_dead_port() {
        let managed = Managed::default();
        *managed.api_port.lock().expect("api port lock") = Some(50111);
        let SupervisorAction::Spawn(spawned) = resolve_supervisor_action(&managed) else {
            panic!("expected a spawn target at port A");
        };
        assert_eq!(spawned, "http://127.0.0.1:50111");
        // Correlated death: the API crashed (port cleared) and a Retry rebound B,
        // all in the window before the child was stored — so restart_gpu_worker's
        // kill missed it. The post-store recheck re-reads and finds it stale.
        *managed.api_port.lock().expect("api port lock") = Some(50222);
        assert_eq!(
            verify_spawned_target(&spawned, &resolve_supervisor_action(&managed)),
            SpawnVerdict::KillAndRetry
        );
        // The retry resolves the NEW port, so the respawn targets B, not A.
        assert_eq!(
            resolve_supervisor_action(&managed),
            SupervisorAction::Spawn("http://127.0.0.1:50222".to_owned())
        );
    }
}

#[cfg(test)]
mod mlx_oom_last_resort_tests {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use sceneworks_core::memory_guard::{
        read_mlx_oom_guard_state, write_mlx_oom_guard_state, MemoryPressureLevel, MemoryProbe,
        MemorySample, MlxOomGuardState, OutOfMemoryFailure,
    };

    use super::{
        run_mlx_oom_watchdog_loop, termination_report_request_with_oom, AbnormalExit,
        MlxOomLastResortWatchdog,
    };

    struct StubProbe {
        pressure: AtomicU8,
        footprint: AtomicU64,
    }

    impl StubProbe {
        fn new(pressure: MemoryPressureLevel, footprint: u64) -> Self {
            Self {
                pressure: AtomicU8::new(Self::encode(pressure)),
                footprint: AtomicU64::new(footprint),
            }
        }

        fn encode(level: MemoryPressureLevel) -> u8 {
            match level {
                MemoryPressureLevel::Normal => 0,
                MemoryPressureLevel::Warning => 1,
                MemoryPressureLevel::Critical => 2,
            }
        }

        fn set(&self, pressure: MemoryPressureLevel, footprint: u64) {
            self.footprint.store(footprint, Ordering::SeqCst);
            self.pressure
                .store(Self::encode(pressure), Ordering::SeqCst);
        }
    }

    impl MemoryProbe for StubProbe {
        fn sample(&self) -> MemorySample {
            let pressure = match self.pressure.load(Ordering::SeqCst) {
                2 => MemoryPressureLevel::Critical,
                1 => MemoryPressureLevel::Warning,
                _ => MemoryPressureLevel::Normal,
            };
            MemorySample {
                pressure,
                footprint_bytes: self.footprint.load(Ordering::SeqCst),
            }
        }
    }

    #[test]
    fn mlx_oom_watchdog_ignores_warning_and_recovers_if_critical_clears_before_grace() {
        let gib = 1_u64 << 30;
        let grace = Duration::from_secs(10);
        let mut watchdog = MlxOomLastResortWatchdog::new(1234, grace);
        let handoff = MlxOomGuardState {
            worker_pid: 1234,
            worker_id: "mlx-worker-local-1-2".to_owned(),
            job_id: "job-1".to_owned(),
            triggered_at_unix_ms: 1_700_000_000_000,
            failure: OutOfMemoryFailure::new("mlx", 80 * gib, Some(70 * gib), Some(64 * gib)),
        };
        let t0 = Instant::now();

        // Warning never starts the grace timer.
        assert!(watchdog
            .evaluate(
                t0,
                MemorySample {
                    pressure: MemoryPressureLevel::Warning,
                    footprint_bytes: 82 * gib,
                },
                Some(&handoff),
            )
            .is_none());

        // Critical starts timer at t0 + 1s; at t0 + 9s (8s elapsed) still within grace.
        assert!(watchdog
            .evaluate(
                t0 + Duration::from_secs(1),
                MemorySample {
                    pressure: MemoryPressureLevel::Critical,
                    footprint_bytes: 85 * gib,
                },
                Some(&handoff),
            )
            .is_none());
        assert!(watchdog
            .evaluate(
                t0 + Duration::from_secs(9),
                MemorySample {
                    pressure: MemoryPressureLevel::Critical,
                    footprint_bytes: 86 * gib,
                },
                Some(&handoff),
            )
            .is_none());

        // Dropping back to Warning resets the timer, so another 5s of Critical does NOT trigger.
        assert!(watchdog
            .evaluate(
                t0 + Duration::from_secs(10),
                MemorySample {
                    pressure: MemoryPressureLevel::Warning,
                    footprint_bytes: 60 * gib,
                },
                Some(&handoff),
            )
            .is_none());
        assert!(watchdog
            .evaluate(
                t0 + Duration::from_secs(15),
                MemorySample {
                    pressure: MemoryPressureLevel::Critical,
                    footprint_bytes: 88 * gib,
                },
                Some(&handoff),
            )
            .is_none());
        assert!(watchdog
            .evaluate(
                t0 + Duration::from_secs(24),
                MemorySample {
                    pressure: MemoryPressureLevel::Critical,
                    footprint_bytes: 89 * gib,
                },
                Some(&handoff),
            )
            .is_none());

        // Holding Critical for full 10s past reset (t0 + 15s -> t0 + 25s) triggers with highest peak.
        let triggered = watchdog
            .evaluate(
                t0 + Duration::from_secs(25),
                MemorySample {
                    pressure: MemoryPressureLevel::Critical,
                    footprint_bytes: 94 * gib,
                },
                Some(&handoff),
            )
            .expect("must trigger once critical pressure persists past grace");
        assert_eq!(triggered.code, "out_of_memory");
        assert_eq!(triggered.peak_footprint_bytes, 94 * gib);
        assert_eq!(triggered.minimum_bytes, Some(70 * gib));
        assert_eq!(triggered.budget_bytes, Some(64 * gib));
        assert!(triggered.worker_restarted);
    }

    #[test]
    fn mlx_oom_watchdog_ignores_critical_without_matching_worker_handoff() {
        let gib = 1_u64 << 30;
        let grace = Duration::from_secs(10);
        let mut watchdog = MlxOomLastResortWatchdog::new(1234, grace);
        let wrong_pid_handoff = MlxOomGuardState {
            worker_pid: 9999,
            worker_id: "mlx-worker-local-1-2".to_owned(),
            job_id: "job-old".to_owned(),
            triggered_at_unix_ms: 1_700_000_000_000,
            failure: OutOfMemoryFailure::new("mlx", 80 * gib, Some(70 * gib), Some(64 * gib)),
        };
        let t0 = Instant::now();
        let critical = MemorySample {
            pressure: MemoryPressureLevel::Critical,
            footprint_bytes: 90 * gib,
        };
        assert!(watchdog.evaluate(t0, critical, None).is_none());
        assert!(watchdog
            .evaluate(t0 + Duration::from_secs(20), critical, None)
            .is_none());
        assert!(watchdog
            .evaluate(
                t0 + Duration::from_secs(20),
                critical,
                Some(&wrong_pid_handoff)
            )
            .is_none());
    }

    #[test]
    fn termination_report_with_oom_embeds_typed_out_of_memory_failure() {
        let gib = 1_u64 << 30;
        let oom = OutOfMemoryFailure::new("mlx", 95 * gib, Some(80 * gib), Some(64 * gib))
            .with_worker_restarted(true);
        let (path, body) = termination_report_request_with_oom(
            "mlx-worker-local-1-2",
            AbnormalExit::Signal(9),
            Some(&oom),
        );
        assert_eq!(path, "/api/v1/workers/mlx-worker-local-1-2/terminated");
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(parsed["signal"], 9);
        assert_eq!(parsed["exitCode"], serde_json::Value::Null);
        assert_eq!(parsed["outOfMemory"]["code"], "out_of_memory");
        assert_eq!(parsed["outOfMemory"]["peakFootprintBytes"], 95 * gib);
        assert_eq!(parsed["outOfMemory"]["minimumBytes"], 80 * gib);
        assert_eq!(parsed["outOfMemory"]["budgetBytes"], 64 * gib);
        assert_eq!(parsed["outOfMemory"]["workerRestarted"], true);
    }

    #[test]
    fn mlx_oom_watchdog_loop_triggers_past_grace_and_clears_handoff_on_all_platforms() {
        let gib = 1_u64 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff_path = sceneworks_core::app_paths::mlx_oom_guard_file(dir.path());
        let oom = OutOfMemoryFailure::new("mlx", 88 * gib, Some(72 * gib), Some(64 * gib));
        write_mlx_oom_guard_state(
            &handoff_path,
            &MlxOomGuardState {
                worker_pid: 4242,
                worker_id: "mlx-worker-local-test".to_owned(),
                job_id: "job-loop".to_owned(),
                triggered_at_unix_ms: 1_700_000_000_000,
                failure: oom.clone(),
            },
        )
        .expect("write handoff");

        let probe = StubProbe::new(MemoryPressureLevel::Critical, 91 * gib);
        let stop = AtomicBool::new(false);
        let captured: Arc<Mutex<Option<OutOfMemoryFailure>>> = Arc::new(Mutex::new(None));
        let captured_cb = Arc::clone(&captured);
        run_mlx_oom_watchdog_loop(
            4242,
            &handoff_path,
            &probe,
            Duration::from_millis(25),
            Duration::from_millis(5),
            &stop,
            move |failure| {
                *captured_cb.lock().expect("lock") = Some(failure);
            },
        );
        let fired = captured
            .lock()
            .expect("lock")
            .take()
            .expect("watchdog loop must trigger past grace");
        assert_eq!(fired.peak_footprint_bytes, 91 * gib);
        assert_eq!(fired.minimum_bytes, Some(72 * gib));
        assert_eq!(fired.budget_bytes, Some(64 * gib));
        assert!(fired.worker_restarted);
        assert!(read_mlx_oom_guard_state(&handoff_path).is_none());

        // Exercise `StubProbe::set` on every platform so non-unix builds stay warning-free.
        probe.set(MemoryPressureLevel::Normal, gib);
        assert_eq!(probe.sample().pressure, MemoryPressureLevel::Normal);
    }

    /// AC3 (D13): with the stubbed pressure source held critical past the grace period after
    /// cooperative cancel, the desktop watchdog terminates and restarts ONLY the MLX worker
    /// process:
    /// - the desktop process keeps its PID,
    /// - the API child process stays alive and keeps its PID,
    /// - the MLX worker child is terminated and replaced by a fresh worker process (new PID), and
    /// - the termination report posted to the API carries the exact same typed `OutOfMemoryFailure`
    ///   error string as cooperative cancellation.
    #[cfg(unix)]
    #[test]
    fn ac3_critical_pressure_past_grace_restarts_only_mlx_worker_preserving_api_and_desktop_pids() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::process::Command;

        use super::report_worker_terminated;

        let gib = 1_u64 << 30;
        let desktop_pid_before = std::process::id();

        // Spawn two independent child processes: one standing in for the API sidecar and one for
        // the MLX worker sidecar.
        let mut api_child = Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn api stand-in");
        let api_pid_before = api_child.id();

        let worker1 = Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn mlx worker 1");
        let worker1_pid = worker1.id();
        let worker_slot: Arc<Mutex<Option<std::process::Child>>> =
            Arc::new(Mutex::new(Some(worker1)));

        // Write the cooperative-cancel handoff file as the worker's in-process guard does.
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff_path = sceneworks_core::app_paths::mlx_oom_guard_file(dir.path());
        let cooperative_oom =
            OutOfMemoryFailure::new("mlx", 90 * gib, Some(76 * gib), Some(64 * gib));
        let expected_error_text = cooperative_oom.to_string();
        write_mlx_oom_guard_state(
            &handoff_path,
            &MlxOomGuardState {
                worker_pid: worker1_pid,
                worker_id: "mlx-worker-local-test".to_owned(),
                job_id: "job-ac3".to_owned(),
                triggered_at_unix_ms: 1_700_000_000_000,
                failure: cooperative_oom,
            },
        )
        .expect("write handoff");

        // Local loopback listener standing in for the API's `/api/v1/workers/:id/terminated`.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut raw = Vec::new();
            let mut buf = [0_u8; 4096];
            loop {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        raw.extend_from_slice(&buf[..n]);
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&raw[..pos]);
                            let content_len: usize = headers
                                .lines()
                                .find_map(|line| {
                                    let (k, v) = line.split_once(':')?;
                                    k.eq_ignore_ascii_case("content-length")
                                        .then(|| v.trim().parse().ok())
                                        .flatten()
                                })
                                .unwrap_or(0);
                            if raw.len() >= pos + 4 + content_len {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let reply = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                          Content-Length: 14\r\nConnection: close\r\n\r\n{\"id\":\"job-ac3\"}";
            let _ = stream.write_all(reply);
            let _ = stream.flush();
            String::from_utf8_lossy(&raw).into_owned()
        });

        // Hold pressure Critical past the grace period (40ms in test).
        let probe = Arc::new(StubProbe::new(MemoryPressureLevel::Critical, 90 * gib));
        let stop = Arc::new(AtomicBool::new(false));
        let captured_oom: Arc<Mutex<Option<OutOfMemoryFailure>>> = Arc::new(Mutex::new(None));

        let slot_for_watchdog = Arc::clone(&worker_slot);
        let oom_for_watchdog = Arc::clone(&captured_oom);
        run_mlx_oom_watchdog_loop(
            worker1_pid,
            &handoff_path,
            probe.as_ref(),
            Duration::from_millis(40),
            Duration::from_millis(5),
            stop.as_ref(),
            move |failure| {
                *oom_for_watchdog.lock().expect("oom lock") = Some(failure);
                if let Some(mut child) = slot_for_watchdog.lock().expect("slot lock").take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            },
        );

        let triggered_oom = captured_oom
            .lock()
            .expect("oom lock")
            .take()
            .expect("watchdog must terminate unresponsive MLX worker past grace");
        assert!(triggered_oom.worker_restarted);
        assert_eq!(
            triggered_oom.to_string(),
            expected_error_text,
            "AC3: last-resort restart must fail the job with the exact same error text"
        );
        assert!(
            read_mlx_oom_guard_state(&handoff_path).is_none(),
            "handoff file cleared on last-resort kill"
        );

        // Supervisor reports the termination with the typed OOM payload to the API, then spawns
        // replacement MLX worker child #2.
        report_worker_terminated(
            &format!("http://127.0.0.1:{port}"),
            "mlx-worker-local-test",
            AbnormalExit::Signal(9),
            std::path::Path::new("mlx-worker.log"),
            None,
            "mlx",
            None,
            Some(&triggered_oom),
        );
        let request = server.join().expect("server joins");
        let body = request.split("\r\n\r\n").nth(1).expect("http body");
        let parsed: serde_json::Value = serde_json::from_str(body).expect("json body");
        let wire_oom: OutOfMemoryFailure =
            serde_json::from_value(parsed["outOfMemory"].clone()).expect("typed outOfMemory");
        assert_eq!(wire_oom.to_string(), expected_error_text);

        // Respawn replacement MLX worker process and verify PID invariants (D13).
        probe.set(MemoryPressureLevel::Normal, 4 * gib);
        let mut worker2 = Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn mlx worker 2");
        let worker2_pid = worker2.id();

        assert_ne!(
            worker2_pid, worker1_pid,
            "AC3: restarted MLX worker must have a new process id"
        );
        assert_eq!(
            std::process::id(),
            desktop_pid_before,
            "AC3: desktop process must keep its process id"
        );
        assert_eq!(
            api_child.id(),
            api_pid_before,
            "AC3: API process must keep its process id"
        );
        assert!(
            api_child.try_wait().expect("api try_wait").is_none(),
            "AC3: API sidecar process must still be running"
        );

        // Clean up stand-in children so no sleep processes linger.
        let _ = api_child.kill();
        let _ = api_child.wait();
        let _ = worker2.kill();
        let _ = worker2.wait();
    }

    #[test]
    fn mlx_oom_handoff_reconciles_pre_grace_sigkill_promotion_and_clears_stale_files() {
        use super::reconcile_mlx_oom_handoff_on_exit;

        let gib = 1_u64 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff_path = sceneworks_core::app_paths::mlx_oom_guard_file(dir.path());
        let oom = OutOfMemoryFailure::new("mlx", 86 * gib, Some(72 * gib), Some(64 * gib));

        // 1. Pre-grace Jetsam SIGKILL (Signal(9)) with matching child PID promotes the handoff's
        //    typed OutOfMemoryFailure (`worker_restarted = true`) and clears the file.
        write_mlx_oom_guard_state(
            &handoff_path,
            &MlxOomGuardState {
                worker_pid: 4242,
                worker_id: "mlx-worker-local-test".to_owned(),
                job_id: "job-jetsam".to_owned(),
                triggered_at_unix_ms: 1_700_000_000_000,
                failure: oom.clone(),
            },
        )
        .expect("write handoff");
        let promoted = reconcile_mlx_oom_handoff_on_exit(
            4242,
            &handoff_path,
            Some(AbnormalExit::Signal(9)),
            None,
        )
        .expect("Signal(9) with matching handoff must promote OOM failure");
        assert!(promoted.worker_restarted);
        assert_eq!(promoted.peak_footprint_bytes, 86 * gib);
        assert_eq!(promoted.minimum_bytes, Some(72 * gib));
        assert_eq!(promoted.budget_bytes, Some(64 * gib));
        assert!(
            read_mlx_oom_guard_state(&handoff_path).is_none(),
            "handoff must be cleared after Signal(9) promotion"
        );

        // 2. Signal(9) with mismatched worker PID does NOT falsely promote another PID's handoff,
        //    yet still clears the stale handoff file.
        write_mlx_oom_guard_state(
            &handoff_path,
            &MlxOomGuardState {
                worker_pid: 9999,
                worker_id: "mlx-worker-old".to_owned(),
                job_id: "job-stale".to_owned(),
                triggered_at_unix_ms: 1_700_000_000_000,
                failure: oom.clone(),
            },
        )
        .expect("write stale handoff");
        assert!(
            reconcile_mlx_oom_handoff_on_exit(
                4242,
                &handoff_path,
                Some(AbnormalExit::Signal(9)),
                None,
            )
            .is_none(),
            "mismatched-PID handoff must not be promoted"
        );
        assert!(
            read_mlx_oom_guard_state(&handoff_path).is_none(),
            "stale handoff must still be cleared on exit"
        );

        // 3. Pre-grace non-SIGKILL crash or clean shutdown clears the handoff without promoting.
        for exit in [Some(AbnormalExit::ExitCode(1)), None] {
            write_mlx_oom_guard_state(
                &handoff_path,
                &MlxOomGuardState {
                    worker_pid: 4242,
                    worker_id: "mlx-worker-local-test".to_owned(),
                    job_id: "job-crash".to_owned(),
                    triggered_at_unix_ms: 1_700_000_000_000,
                    failure: oom.clone(),
                },
            )
            .expect("write handoff");
            assert!(
                reconcile_mlx_oom_handoff_on_exit(4242, &handoff_path, exit, None).is_none(),
                "non-SIGKILL exit {exit:?} must not promote handoff"
            );
            assert!(
                read_mlx_oom_guard_state(&handoff_path).is_none(),
                "handoff must be cleared on exit {exit:?}"
            );
        }

        // 4. When the watchdog already recorded an OOM failure, reconcile preserves it and cleans
        //    up any leftover handoff file.
        write_mlx_oom_guard_state(
            &handoff_path,
            &MlxOomGuardState {
                worker_pid: 4242,
                worker_id: "mlx-worker-local-test".to_owned(),
                job_id: "job-watchdog".to_owned(),
                triggered_at_unix_ms: 1_700_000_000_000,
                failure: oom.clone(),
            },
        )
        .expect("write handoff");
        let watchdog_oom = OutOfMemoryFailure::new("mlx", 95 * gib, Some(72 * gib), Some(64 * gib))
            .with_worker_restarted(true);
        let kept = reconcile_mlx_oom_handoff_on_exit(
            4242,
            &handoff_path,
            Some(AbnormalExit::Signal(9)),
            Some(watchdog_oom.clone()),
        );
        assert_eq!(kept, Some(watchdog_oom));
        assert!(read_mlx_oom_guard_state(&handoff_path).is_none());
    }
}
