use super::*;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/api/v1/poses", post(create_poses))
        .route(
            "/api/v1/poses/sources",
            // sc-8812 (F-010): multipart pose-source image upload; large per-route limit.
            post(create_pose_sources).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(
            "/api/v1/poses/preview/:job_id/:file_name",
            get(get_pose_preview),
        )
        .route("/api/v1/keypoints", post(create_keypoint))
        .route(
            "/api/v1/keypoints/sources",
            // sc-8812 (F-010): multipart keypoint-source image upload; large per-route limit.
            post(create_keypoint_sources).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route("/api/v1/keypoints/presets", get(list_keypoint_presets))
        .route(
            "/api/v1/keypoints/collections",
            get(list_keypoint_collections).post(upsert_keypoint_collection),
        )
        .route(
            "/api/v1/keypoints/collections/:collection_id",
            delete(delete_keypoint_collection),
        )
        .route(
            "/api/v1/keypoints/collections/:collection_id/default",
            put(set_default_keypoint_collection),
        )
        .route("/api/v1/control-overlays", get(list_control_overlays))
        .route("/api/v1/ref-mods", get(list_ref_mods))
        .route(
            "/api/v1/ref-mods/import",
            post(import_ref_mods).layer(DefaultBodyLimit::max(MAX_REFMOD_IMPORT_BODY_BYTES)),
        )
        .route(
            "/api/v1/ref-mods/:ref_mod_id",
            get(get_ref_mod)
                .patch(update_ref_mod)
                .delete(delete_ref_mod),
        )
        .route("/api/v1/ref-mods/:ref_mod_id/inspect", get(inspect_ref_mod))
        .route("/api/v1/ref-mods/:ref_mod_id/export", get(export_ref_mod))
        .route(
            "/api/v1/ref-mods/:ref_mod_id/relink",
            post(relink_ref_mod).layer(DefaultBodyLimit::max(MAX_REFMOD_IMPORT_BODY_BYTES)),
        )
        .route(
            "/api/v1/projects/:project_id/ref-mods/preview",
            post(preview_ref_mod),
        )
        .route(
            "/api/v1/projects/:project_id/ref-mods/jobs",
            post(create_ref_mod_job),
        )
        .route(
            "/api/v1/projects/:project_id/ref-mods/batch/preview",
            post(preview_ref_mod_batch),
        )
        .route(
            "/api/v1/projects/:project_id/ref-mods/batch/jobs",
            post(create_ref_mod_batch_job),
        )
        .route("/api/v1/ref-mod-options", get(ref_mod_options))
        .route(
            "/api/v1/ref-mod-presets",
            get(list_ref_mod_presets).post(create_ref_mod_preset),
        )
        .route(
            "/api/v1/ref-mod-presets/:preset_id",
            get(get_ref_mod_preset)
                .patch(update_ref_mod_preset)
                .delete(delete_ref_mod_preset),
        )
        .route("/api/v1/styles", get(list_styles))
        .route("/api/v1/appearance", get(list_appearance))
        .route("/api/v1/loras", get(list_loras))
        .route(
            "/api/v1/loras/:lora_id",
            delete(delete_lora).patch(update_lora),
        )
        .route(
            "/api/v1/loras/:lora_id/promote",
            post(crate::scope_transfers::promote_lora),
        )
        .route(
            "/api/v1/loras/:lora_id/embedded-tags",
            get(lora_embedded_tags),
        )
        .route(
            "/api/v1/loras/:lora_id/download",
            post(create_lora_download_job),
        )
        .route(
            "/api/v1/loras/import",
            post(create_lora_import_job)
                .layer(DefaultBodyLimit::max(MAX_LORA_MULTIPART_BODY_BYTES)),
        )
        .route(
            "/api/v1/recipe-presets",
            get(list_recipe_presets).post(create_recipe_preset),
        )
        .route(
            "/api/v1/recipe-presets/:preset_id",
            get(get_recipe_preset)
                .patch(update_recipe_preset)
                .delete(delete_recipe_preset),
        )
        .route(
            "/api/v1/recipe-presets/:preset_id/duplicate",
            post(duplicate_recipe_preset),
        )
        .route(
            "/api/v1/prompt-batches",
            get(list_prompt_batches).post(create_prompt_batch),
        )
        .route(
            "/api/v1/prompt-batches/:batch_id",
            get(get_prompt_batch)
                .patch(update_prompt_batch)
                .delete(delete_prompt_batch),
        )
        .route(
            "/api/v1/prompt-batches/:batch_id/duplicate",
            post(duplicate_prompt_batch),
        )
        // SW-7477: saved Prompt Builder builds, listed in the Preset Manager.
        .route(
            "/api/v1/prompt-builds",
            get(list_prompt_builds).post(create_prompt_build),
        )
        .route(
            "/api/v1/prompt-builds/:build_id",
            get(get_prompt_build)
                .patch(update_prompt_build)
                .delete(delete_prompt_build),
        )
}
