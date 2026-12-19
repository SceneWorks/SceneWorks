pub mod admission;
pub mod admission_geometry;
pub mod angle_kps;
pub mod api_control;
pub mod app_paths;
pub mod asset_index;
pub mod attempt_staging;
pub mod base_weights;
pub mod builtin_manifests;
pub mod catalog_local_sources;
pub mod catalog_store;
pub mod character_store;
pub mod checkpoint_derivative;
pub mod checkpoint_import;
pub mod checkpoint_ingest;
pub mod checkpoint_inspector;
pub mod checkpoint_loader;
pub mod checkpoint_plan_store;
pub mod checkpoint_weight_facts;
pub mod contracts;
pub mod control_weights;
pub mod converted_artifacts;
pub mod credentials;
pub mod dataset_batch_describe;
pub mod dataset_quality;
pub mod decoder_support;
pub mod depth_map;
pub mod disk;
pub mod display_util;
pub mod dlss5;
pub mod download_receipt;
pub mod env_util;
pub mod execution_receipt;
pub mod external_base_models;
pub mod external_loras;
pub mod external_roots;
pub mod file_lock;
pub mod film_compile;
pub mod film_plan;
pub mod film_planner;
pub mod film_review;
pub mod film_timeline;
pub mod film_workspace;
pub mod fsutil;
pub mod h3_keyframes;
pub mod h3_sequence;
mod h3_veda;
pub mod hashing;
pub mod hf_home;
pub mod hf_repo_id;
pub mod hf_repo_renames;
pub mod hf_revision_supersessions;
pub mod host_capacity;
pub mod ideogram_caption;
pub mod ids;
pub mod image_ai_analysis;
pub mod image_decode;
pub mod image_limits;
pub mod image_request;
pub mod image_restoration;
// SW-6132: `advanced.lossyAttention` on the standalone (engine-named) job types.
pub mod image_sampling_controls;
pub mod inference_provenance;
pub mod job_classification;
pub mod jobs_store;
pub mod jsonc;
pub mod kandinsky_imagesr;
pub mod license_acknowledgments;
pub mod limits;
pub mod log_rotation;
pub mod loop_utility;
pub mod lora_family;
pub mod lora_url;
pub mod lossy_attention;
pub mod managed_checkpoint_variants;
pub mod managed_file;
pub mod media_convert;
pub mod media_process;
pub mod memory_anchor;
pub mod memory_calibration;
pub mod memory_contracts;
pub mod memory_guard;
pub mod memory_guidance;
pub mod minimax_h3_codec;
pub mod minimax_h3_import;
pub mod minimax_h3_load;
pub mod minimax_h3_turbo;
pub mod mlx_tier_completeness;
pub mod model_artifacts;
pub mod model_facts;
pub mod model_family;
pub mod model_manifest_version;
pub mod model_usage_policy;
pub mod moss_image;
pub mod moss_image_advanced;
pub mod observability;
pub mod payload_util;
pub mod portable_aux_bindings;
pub mod portable_convert_sources;
pub mod portable_sources;
pub mod preview_support;
pub mod process;
pub mod project_store;
pub mod quantization_cache;
pub mod refmod;
pub mod registry;
pub mod resolved_options;
pub use sceneworks_options as options;
pub mod options_context;
pub mod safe_path;
pub mod safetensors;
pub mod session_log;
pub mod sga_capabilities;
pub mod slug;
pub mod step_cache;
pub mod store_util;
pub mod style_composer;
pub mod supra2;
pub mod tensor_artifact;
pub mod time;
pub mod training;
pub mod training_store;
pub mod training_subject_masks;
pub mod verification_progress;
pub mod verified_source_cache;
pub mod video_memory_curves;
pub mod video_request;
pub mod voice_store;
pub mod workflow_mp4;
pub mod workflow_parameters;
pub mod workflow_png;
pub mod workflow_resolution;
pub mod workflow_share;
pub mod yue2_score;

pub const API_PREFIX: &str = "/api/v1";
pub const HEALTH_ROUTE: &str = "/health";

/// sc-8884 (F-082): the char cap the API applies to every free-text prompt field (`prompt` and
/// `negativePrompt`). Both are persisted into jobs.db and re-broadcast over SSE on every
/// `job.updated`, so an uncapped field bloats the row and every subscriber's payload.
///
/// It lives here rather than in rust-api because pre-dispatch validators outside that crate
/// (`film_plan`, sc-22710) must refuse a prompt the enqueue route would refuse; a hand-copied
/// number turns an actionable pre-flight diagnostic into a 400 at enqueue when the two drift.
pub use sceneworks_options::{image_prompt_char_limit, MAX_IMAGE_PROMPT_CHARS, MAX_PROMPT_CHARS};

/// Stdout sentinel for remote worker-restart (epic 4484 story 12). The API process
/// doesn't supervise the desktop's GPU worker, so `POST /api/v1/worker/restart` prints
/// this exact line to stdout; the desktop shell — which already reads the API sidecar's
/// stdout — matches it and performs the same kill-and-respawn as its local "Restart
/// worker" button. Shared here so the emitter (rust-api) and matcher (desktop) can
/// never drift. Deliberately unique/unlikely to appear in ordinary log output.
pub const WORKER_RESTART_SENTINEL: &str = "__SCENEWORKS_WORKER_RESTART_REQUESTED__";

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct HealthContract {
    route: &'static str,
    service: &'static str,
}

impl HealthContract {
    pub const fn new(route: &'static str, service: &'static str) -> Self {
        Self { route, service }
    }

    pub const fn route(&self) -> &'static str {
        self.route
    }

    pub const fn service(&self) -> &'static str {
        self.service
    }

    pub fn absolute_path(&self) -> String {
        format!("{API_PREFIX}{}", self.route)
    }
}

impl Default for HealthContract {
    fn default() -> Self {
        Self::new(HEALTH_ROUTE, "sceneworks-api")
    }
}

#[cfg(test)]
mod tests {
    use super::{HealthContract, API_PREFIX, HEALTH_ROUTE};

    #[test]
    fn health_contract_matches_python_route_prefix() {
        let contract = HealthContract::default();

        assert_eq!(API_PREFIX, "/api/v1");
        assert_eq!(contract.route(), HEALTH_ROUTE);
        assert_eq!(contract.absolute_path(), "/api/v1/health");
        assert_eq!(contract.service(), "sceneworks-api");
    }
}

pub mod network_policy;
#[cfg(any(test, feature = "test-support"))]
pub mod test_env;

pub mod appearance;
pub mod catalog_image_fetch;
pub mod catalog_parquet_scanner;
pub mod hf_snapshot;
pub mod iris_curricula;
pub mod iris_restore;
pub mod iris_task_training;
pub mod iris_training;
pub mod minimax_h3_image;
#[cfg(any(test, feature = "test-support"))]
pub mod minimax_h3_import_fixture;
pub mod parquet_row;
pub mod produced_artifacts;
pub mod public_source_fetch;
pub mod text_encoder_selection;
pub mod training_continuation;
pub mod training_engine;
pub mod training_paths;
pub mod vector_asset;
pub mod worker_proof;
pub mod worker_scope;

pub mod generation_contracts;
#[cfg(test)]
mod option_carrier_upgrade_tests;
pub mod request_validation;
pub mod source_precision;
