// Hide the extra console window on Windows in release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

// On-demand OS-credential bridge for the API sidecar on every desktop platform
// and the MLX worker on macOS (sc-5891, sc-23730).
mod cred_ipc;
mod desktop_session;
// The user's own DLSS 5 tool: its folder, its setup check and the worker's spawn environment (SW-F396).
mod dlss5;
// First-run CUDA/onnxruntime redist downloader (Windows candle build): the heavy GPU
// runtime DLLs are no longer bundled (NSIS ~2 GB limit) — they're fetched on first
// run into %APPDATA%\SceneWorks\gpu-runtime and resolved from there.
#[cfg(target_os = "windows")]
mod cuda_provision;
#[cfg(any(target_os = "linux", all(test, target_os = "windows")))]
mod linux_cuda_provision;
// Shared Windows/Linux download, verification, markers and archive extraction.
// Offline shared fixtures run on every host; shipping Mac startup does not use it.
mod cuda_provision_check;
// Likely-LAN-address discovery for the remote-access URL (epic 4484, story 5).
mod net;
mod settings;
mod setup;
// Source-level guard keeping this crate's test fixtures off the shared temp root (sc-17707).
// Test-only, and deliberately un-`cfg`-gated by platform: it READS the Windows/Linux provisioner
// sources, which no macOS build ever compiles.
#[cfg(test)]
mod temp_fixture_guard;
// In-app cross-platform auto-updater (sc-1355): startup check against the GitHub
// "latest release" pointer, user-prompted download + install + restart.
mod update;
#[cfg(any(target_os = "linux", test))]
mod webkitgtk;
// WebView2 renderer-death recovery (Windows): the COM wiring is cfg(windows); the
// decision logic is pure and compiled in tests on every host.
#[cfg(any(windows, test))]
mod webview_resilience;

#[cfg(windows)]
use tauri::Manager;
use tauri::RunEvent;

fn main() {
    #[cfg(target_os = "linux")]
    webkitgtk::configure_environment();

    // Windows/WebView2: opening a native file dialog (or any window that takes the
    // foreground) makes Chromium's native window-occlusion tracker mark the webview
    // occluded and stop compositing to save power; on the return trip it fails to
    // re-rasterize the workspace's promoted GPU layer, leaving the app painted blank
    // until something forces a repaint. Disabling the `CalculateNativeWinOcclusion`
    // feature keeps the webview compositing while the dialog is open, killing the
    // blank outright. Set via the WebView2 env var (which appends) rather than
    // Tauri's `additionalBrowserArgs` (which replaces its defaults, including the
    // draggable-region flag, and can itself blank the window).
    #[cfg(windows)]
    std::env::set_var(
        "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
        "--disable-features=CalculateNativeWinOcclusion",
    );

    // Install the tracing backbone for the desktop shell's own logs. The sidecars
    // are separate processes; their stdout is captured into the multi-source ring
    // buffer in `setup.rs` (and re-classified there), independent of this subscriber.
    // On Windows the GUI build (`windows_subsystem = "windows`) has no console —
    // stdout is a discarded handle — so the shell ALSO writes to a log file or its
    // lines vanish (2026-10 incidents: the WebView2 resilience handler's kill /
    // reload diagnostics were all silently lost, leaving the recurring white
    // screen undiagnosable).
    let desktop_log_path = setup::logs_dir().join("desktop.log");
    if let Some(parent) = desktop_log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    sceneworks_core::observability::init_logging_with_file(&desktop_log_path);

    // Acquire before orphan recovery: a second launch must never treat the
    // first desktop's API and in-flight training workers as stale sidecars.
    let desktop_session =
        match desktop_session::DesktopSession::try_acquire(&setup::desktop_session_lock_path()) {
            Ok(Some(session)) => session,
            Ok(None) => {
                tracing::info!(
                    event = "desktop_already_running",
                    desktop_pid = std::process::id(),
                    "SceneWorks is already running; leaving its API and workers untouched"
                );
                return;
            }
            Err(error) => {
                tracing::error!(
                    event = "desktop_session_lock_failed",
                    %error,
                    "Cannot establish exclusive desktop ownership; refusing sidecar recovery"
                );
                return;
            }
        };
    tracing::info!(
        event = "desktop_session_started",
        desktop_pid = std::process::id(),
        "Acquired exclusive desktop runtime ownership"
    );

    // Kill any sidecars orphaned by a prior crash/force-quit before spawning
    // fresh ones, so API processes don't accumulate and contend on jobs.db.
    setup::reap_stale_sidecars(&desktop_session);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            // Kick off the auto-update check once the app is initialized (no-op in
            // debug builds). Fail-soft: never blocks launch (sc-1355).
            update::spawn_startup_check(app.handle());
            Ok(())
        })
        .manage(setup::Managed::default())
        .manage(desktop_session)
        .manage(update::UpdateState::default())
        .invoke_handler(tauri::generate_handler![
            update::get_update_status,
            // On-demand check from Settings (sc-8663).
            update::check_for_app_update,
            update::download_app_update,
            update::install_app_update,
            update::discard_app_update,
            setup::start_setup,
            setup::get_session_logs,
            settings::get_app_settings,
            settings::get_storage_setup,
            settings::get_model_library_filesystem_notice,
            settings::save_storage_setup,
            settings::complete_setup,
            settings::reset_setup,
            settings::choose_folder,
            settings::set_data_dir,
            settings::choose_data_dir,
            // Relocating an unavailable model library (sc-19709).
            settings::set_model_library,
            settings::restart_app,
            settings::reveal_in_os,
            // Save an asset to a user-chosen destination + resolve an asset's
            // project-relative path to its absolute on-disk path (sc-8726).
            settings::save_asset_as,
            settings::begin_image_export,
            settings::save_image_export,
            settings::finish_image_export,
            settings::cancel_image_export,
            settings::resolve_asset_path,
            settings::list_credentials,
            settings::set_credential,
            settings::delete_credential,
            settings::restart_worker,
            settings::get_gpu_info,
            dlss5::get_dlss5_status,
            dlss5::choose_dlss5_folder,
            dlss5::clear_dlss5_folder,
            dlss5::check_dlss5,
            // GPU memory cap (epic 7819).
            settings::set_gpu_memory_limit,
            settings::set_resolved_cache_policy,
            // Live MLX memory telemetry for the Settings readout (epic 7819, sc-7825).
            settings::get_gpu_telemetry,
            // LAN remote access (epic 4484, stories 4/5).
            settings::get_remote_access,
            settings::set_remote_access,
            settings::set_remote_access_password,
            settings::clear_remote_access_password,
            net::get_lan_address,
        ])
        .build(tauri::generate_context!())
        .expect("error while building the SceneWorks desktop shell");

    // Windows/WebView2: if Chromium kills the webview's render process (OOM under
    // commit pressure, hang watchdog, crash), the window would otherwise paint
    // white for the rest of the session while jobs keep running blind. Reload
    // the webview instead (2026-10-22 incident; see webview_resilience.rs).
    #[cfg(windows)]
    if let Some(window) = app.get_webview_window("main") {
        webview_resilience::install_process_failed_recovery(&window);
    }

    app.run(|app_handle, event| {
        // Stop the Python worker then the API sidecar gracefully, holding the
        // app open until they exit (or the grace period elapses).
        if let RunEvent::ExitRequested { api, .. } = event {
            if setup::begin_shutdown(app_handle) {
                api.prevent_exit();
            }
        }
    });
}
