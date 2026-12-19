fn main() {
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().commands(&[
            "get_update_status",
            "check_for_app_update",
            "download_app_update",
            "install_app_update",
            "discard_app_update",
            "start_setup",
            "get_session_logs",
            "get_app_settings",
            "get_storage_setup",
            "get_model_library_filesystem_notice",
            "save_storage_setup",
            "complete_setup",
            "reset_setup",
            "choose_folder",
            "set_data_dir",
            "choose_data_dir",
            // Relocating an unavailable model library (sc-19709).
            "set_model_library",
            "restart_app",
            "reveal_in_os",
            "resolve_asset_path",
            "save_asset_as",
            "begin_image_export",
            "save_image_export",
            "finish_image_export",
            "cancel_image_export",
            "list_credentials",
            "set_credential",
            "delete_credential",
            "restart_worker",
            "get_gpu_info",
            // The user's own DLSS 5 tool (SW-F396).
            "get_dlss5_status",
            "choose_dlss5_folder",
            "clear_dlss5_folder",
            "check_dlss5",
            // GPU memory cap + live telemetry (epic 7819, sc-7825).
            "set_gpu_memory_limit",
            "set_resolved_cache_policy",
            "get_gpu_telemetry",
            // LAN remote access (epic 4484, stories 4/5).
            "get_remote_access",
            "set_remote_access",
            "set_remote_access_password",
            "clear_remote_access_password",
            "get_lan_address",
        ]),
    ))
    .expect("failed to run Tauri build script");
}
