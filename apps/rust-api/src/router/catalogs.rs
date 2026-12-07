use super::*;
use crate::catalogs::image_shortlist::{materialize_image_shortlist, preview_image_shortlist};
use crate::catalogs::local_videos::{
    build_video_dataset, cancel_video_quality, catalog_record_video, edit_video_shot,
    get_video_caption, get_video_quality, preview_video_dataset, queue_motion_caption,
    start_video_quality, update_video_caption,
};
use crate::catalogs::{bulk_review_catalog_records, undo_catalog_record_reviews};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/api/v1/catalogs", get(list_catalogs).post(create_catalog))
        .route("/api/v1/catalogs/attach", post(attach_catalog))
        .route(
            "/api/v1/catalogs/:catalog_id",
            get(get_catalog).delete(detach_catalog),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/status",
            get(get_catalog_status),
        )
        .route("/api/v1/catalogs/:catalog_id/query", post(query_catalog))
        .route(
            "/api/v1/catalogs/:catalog_id/curation/query",
            post(curate_catalog),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/curation/facets",
            post(catalog_curation_facets),
        )
        .route("/api/v1/catalogs/:catalog_id/facets", post(catalog_facets))
        .route(
            "/api/v1/catalogs/:catalog_id/saved-views",
            get(list_catalog_saved_views).post(create_catalog_saved_view),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/saved-views/:view_id",
            put(update_catalog_saved_view).delete(delete_catalog_saved_view),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/records/:record_id/review",
            put(review_catalog_record),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/reviews/bulk",
            post(bulk_review_catalog_records),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/reviews/undo",
            post(undo_catalog_record_reviews),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/records/:record_id/thumbnail",
            get(catalog_record_thumbnail),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/records/:record_id/video",
            get(catalog_record_video),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/video-shots",
            post(edit_video_shot),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/video-quality",
            get(get_video_quality)
                .post(start_video_quality)
                .delete(cancel_video_quality),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/records/:record_id/video-caption",
            get(get_video_caption)
                .put(update_video_caption)
                .post(queue_motion_caption),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/video-dataset/preview",
            post(preview_video_dataset),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/video-dataset/build",
            post(build_video_dataset),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/analyzer-config",
            put(update_catalog_analyzer_config),
        )
        .route("/api/v1/catalogs/:catalog_id/pause", post(pause_catalog))
        .route("/api/v1/catalogs/:catalog_id/resume", post(resume_catalog))
        .route(
            "/api/v1/catalogs/:catalog_id/analyze",
            post(run_catalog_analysis),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/on-disk",
            delete(delete_catalog_on_disk),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/image-shortlist/preview",
            post(preview_image_shortlist),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/image-shortlist/materialize",
            post(materialize_image_shortlist),
        )
        .route(
            "/api/v1/catalogs/:catalog_id/materialize",
            post(materialize_catalog_results),
        )
}
