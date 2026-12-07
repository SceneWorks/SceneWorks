//! Worker-side seams of Iris-3B curricula, REPA, holdout validation and fp16 (story sc-25689, epic
//! sc-25678). Everything here reads the ENGINE's own contract (`gen_core_iris::train` at the
//! pinned inference revision), so SceneWorks never re-derives what the trainer decides:
//!
//! * [`iris_stage_presets`] — the four official stages (`stage1_256 → stage2_512 → stage3_1024 →
//!   sft_1024`) translated by `upstream::stage_preset_config` and normalized onto the SceneWorks
//!   offered surface (`sceneworks_core::training::iris::curricula`): editable, carrying their stage,
//!   parent stage and data-shaping identity;
//! * [`resolve_iris_plan`] — `IrisTrainPlan::resolve` of a SceneWorks plan against the installed
//!   backbone's `config.yaml`: the engine's typed refusals (an invalid mesh, a global-batch mismatch,
//!   a REPA capture block outside the trunk, a shape policy the patch cannot tile, …) before
//!   anything loads, and the resolved receipts (data identity, topology, shape policy) recorded on
//!   the run;
//! * the REPA teacher TRAINING resource — `facebook/dinov2-base` at the engine's pinned revision,
//!   installed separately in the Model Manager, checked (exact size + sha256) before every run and
//!   staged as the `repa_teacher` load component ([`repa_teacher_component`]); never downloaded at
//!   training time and never part of an inference closure;
//! * fp16 — the Iris trainers run accelerate's dynamic loss scaling, so `mixedPrecision: fp16`
//!   reaches the engine verbatim ([`apply_iris_train_dtype`]) instead of the shared f32 fallback.

use std::path::Path;

use sceneworks_core::training::iris::curricula::{
    IRIS_REPA_TEACHER_FILE, IRIS_REPA_TEACHER_REPO, IRIS_REPA_TEACHER_REVISION,
};
use sceneworks_core::training::iris::is_iris_training_kernel;
#[cfg(test)]
use sceneworks_core::training::iris::{curricula::IRIS_REPA_TEACHER_SIZE_BYTES, IRIS_OPTIONS_KEY};
use sceneworks_core::training::TrainingPlan;
#[cfg(test)]
use serde_json::{json, Map, Value};

pub use sceneworks_core::iris_curricula::{
    dist_error_kind, installed_repa_teacher, iris_stage_presets, verify_repa_teacher_file,
    IrisPlanRefusal, ResolvedIrisPlan,
};
#[cfg(test)]
pub(crate) use sceneworks_core::iris_curricula::{
    normalize_preset_options, test_teacher_integrity,
};

/// The `repa_teacher` load component of an Iris run that trains with REPA: the verified pinned
/// teacher snapshot, or a typed refusal naming the Model Manager install. `None` for any other run.
#[cfg(native_lane)]
pub(crate) fn repa_teacher_component(
    settings: &crate::settings::Settings,
    plan: &TrainingPlan,
) -> crate::error::WorkerResult<Option<gen_core::WeightsSource>> {
    if !is_iris_training_kernel(&plan.target.kernel) {
        return Ok(None);
    }
    let options = sceneworks_core::resolved_options::TrainingExecutionOptions::for_config(
        &plan.config,
        &plan.target.kernel,
        &plan.target.base_model,
    )
    .map_err(crate::error::WorkerError::InvalidPayload)?;
    if !options.iris.repa_enabled() {
        return Ok(None);
    }
    let dir = installed_repa_teacher(&settings.data_dir).ok_or_else(|| {
        crate::error::WorkerError::InvalidPayload(format!(
            "REPA needs the DINOv2 teacher ({IRIS_REPA_TEACHER_REPO} @ {IRIS_REPA_TEACHER_REVISION}) \
             — install \"Iris REPA Teacher — DINOv2-B/14\" in the Model Manager first. Nothing is \
             downloaded during training."
        ))
    })?;
    verify_repa_teacher_file(
        &sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(
            &settings.data_dir,
        ),
        &dir.join(IRIS_REPA_TEACHER_FILE),
    )
    .map_err(crate::error::WorkerError::InvalidPayload)?;
    Ok(Some(gen_core::WeightsSource::Dir(dir)))
}

/// Resolve a SceneWorks Iris plan with the engine (`IrisTrainPlan::resolve`) against the backbone
/// in `backbone_dir`. Adapter targets are not resolved (that needs the weights); everything else the
/// trainer refuses from the request alone is refused here, typed.
#[cfg(native_lane)]
pub fn resolve_iris_plan(
    backbone_dir: &Path,
    plan: &TrainingPlan,
) -> Result<ResolvedIrisPlan, IrisPlanRefusal> {
    sceneworks_core::iris_curricula::resolve_iris_plan(
        backbone_dir,
        plan,
        cfg!(all(not(target_os = "macos"), feature = "backend-candle")),
    )
}

/// [`resolve_iris_plan`] for a bare SceneWorks config (the Studio's pre-launch check, before a
/// dataset or a plan exists): the same engine config mapping, no items.
#[cfg(native_lane)]
pub fn resolve_iris_config(
    backbone_dir: &Path,
    config: &sceneworks_core::training::TrainingConfig,
) -> Result<ResolvedIrisPlan, IrisPlanRefusal> {
    sceneworks_core::iris_curricula::resolve_iris_config(backbone_dir, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_core::training::iris::curricula as core;

    /// The SceneWorks mirror of the engine's closed sets is the engine's, value for value.
    #[test]
    fn the_core_mirror_matches_the_engine_contract() {
        use gen_core_iris::train::{ac, holdout, repa, shapes};
        assert_eq!(core::BUCKET_TABLES, shapes::BUCKET_TABLES);
        let mut policies = core::AC_POLICIES.to_vec();
        let mut engine = ac::POLICIES.to_vec();
        policies.sort_unstable();
        engine.sort_unstable();
        assert_eq!(policies, engine);
        assert_eq!(core::ITEM_SPLIT_KEY, holdout::ITEM_SPLIT_KEY);
        assert_eq!(core::IRIS_REPA_TEACHER_REPO, repa::DINOV2_BASE_HF_REPO);
        assert_eq!(
            core::IRIS_REPA_TEACHER_REVISION,
            repa::DINOV2_BASE_HF_REVISION
        );
        assert_eq!(core::IRIS_REPA_TEACHER_FILE, repa::TEACHER_WEIGHTS_FILE);
        assert_eq!(core::IRIS_REPA_TEACHER_ENTRYPOINT, repa::DEFAULT_TEACHER);
        assert_eq!(
            core::DEFAULT_DIST_TIMEOUT_SECS,
            gen_core_iris::train::dist::DEFAULT_TIMEOUT_SECS
        );
        let stages: Vec<(&str, Option<&str>)> = gen_core_iris::train::upstream::STAGE_PRESETS
            .iter()
            .map(|preset| (preset.id, preset.parent))
            .collect();
        assert_eq!(stages, core::IRIS_STAGES.to_vec());
        for shape in core::SHAPE_POLICIES {
            assert!(
                shapes::ShapePolicy::build(shape, 512, 16, "shared21-512", 32, 4.0).is_ok(),
                "{shape}"
            );
        }
    }

    /// Every offered key is one the engine's option parser accepts, and every engine key SceneWorks
    /// leaves out is named as deliberately unoffered — so a new engine key cannot slip by unnoticed.
    #[test]
    fn every_offered_key_is_an_engine_key() {
        let mut config = gen_core::TrainingConfig::default();
        for key in core::IRIS_CURRICULA_OPTION_KEYS
            .iter()
            .chain(sceneworks_core::training::iris::IRIS_CLIENT_OPTION_KEYS.iter())
        {
            let mut bag = Map::new();
            bag.insert((*key).to_owned(), Value::Null);
            config
                .model_options
                .insert(IRIS_OPTIONS_KEY.to_owned(), Value::Object(bag));
            gen_core_iris::train::IrisTrainOptions::from_config(&config)
                .unwrap_or_else(|error| panic!("{key} is not an engine option: {error}"));
        }
        let mut bag = Map::new();
        bag.insert("not_an_option".to_owned(), Value::Null);
        config
            .model_options
            .insert(IRIS_OPTIONS_KEY.to_owned(), Value::Object(bag));
        assert!(gen_core_iris::train::IrisTrainOptions::from_config(&config).is_err());
    }

    #[test]
    fn the_stage_presets_are_the_engines_translated_and_validate_on_the_offered_surface() {
        let presets = iris_stage_presets().expect("the four official stages translate");
        let ids: Vec<&str> = presets.iter().map(|p| p["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["stage1_256", "stage2_512", "stage3_1024", "sft_1024"]);
        let target = sceneworks_core::training::iris::iris_generation_target();
        for preset in &presets {
            let config: sceneworks_core::training::TrainingConfig =
                serde_json::from_value(preset["config"].clone()).unwrap();
            let iris = &config.advanced["iris"];
            assert_eq!(iris["stage"], preset["id"]);
            assert_eq!(iris["parent_stage"], preset["parentStage"]);
            assert_eq!(config.advanced["networkType"], json!("full"));
            // Upstream's 64-GPU recipe: an expected global batch and an fsdp2 mesh the user edits.
            assert!(iris["expected_global_batch"].as_u64().unwrap() >= 512);
            assert_eq!(iris["dist"]["strategy"], json!("fsdp2"));
            assert!(iris["perf"]
                .as_object()
                .unwrap()
                .keys()
                .all(|k| k == "lazy_sync"));
            assert!(iris.get("data_type").is_none());
            // Applied verbatim on one host the preset is refused, typed (its 8-rank hybrid mesh
            // and 64-GPU global batch do not fit one rank) — the Studio shows that before launch;
            // with the topology edited it validates.
            let mut verbatim = config.clone();
            if preset["parentStage"].is_string() {
                // A continuing stage names its parent run (the API resolves it to the checkpoint).
                verbatim
                    .advanced
                    .insert("resumeFromJobId".to_owned(), json!("job_parent"));
            }
            let refused =
                sceneworks_core::training::validate_training_config_for_target(&target, &verbatim)
                    .expect_err("the 64-GPU recipe does not fit one rank");
            let refused = format!("{refused}");
            assert!(
                refused.contains("mesh") || refused.contains("global batch"),
                "{refused}"
            );
            let mut edited = config.clone();
            let bag = edited
                .advanced
                .get_mut("iris")
                .and_then(Value::as_object_mut)
                .unwrap();
            bag.remove("expected_global_batch");
            bag.insert(
                "dist".to_owned(),
                json!({"strategy": "fsdp2", "sharding": "full"}),
            );
            if preset["parentStage"].is_string() {
                edited
                    .advanced
                    .insert("resumeFromJobId".to_owned(), json!("job_parent"));
            }
            sceneworks_core::training::validate_training_config_for_target(&target, &edited)
                .unwrap_or_else(|error| panic!("{}: {error}", preset["id"]));
        }
        // Stage 1 trains with REPA on the square RoPE law; stage 2 drops REPA, buckets at 512 and
        // continues stage 1 as a new phase.
        let s1 = &presets[0]["config"]["advanced"]["iris"];
        assert_eq!(s1["repa"]["weight"], json!(0.5));
        assert!(s1["repa"].get("teacher").is_none());
        assert_eq!(s1["rope_aspect"], json!("square"));
        assert!(s1.get("resume_data_policy").is_none());
        let s2 = &presets[1]["config"]["advanced"]["iris"];
        assert!(s2.get("repa").is_none());
        assert_eq!(s2["shape_policy"], json!("bucket"));
        assert_eq!(s2["aspect_ratio_bucket"], json!("shared21-512"));
        assert_eq!(s2["resume_data_policy"], json!("new_phase"));
        assert_eq!(presets[1]["config"]["resolution"], json!(512));
    }

    #[test]
    fn a_preset_naming_an_unprovisioned_teacher_is_refused() {
        let bag = json!({"repa": {"weight": 0.5, "teacher": "dinov2_vitl14"}});
        let error = normalize_preset_options(bag.as_object().unwrap().clone(), false)
            .expect_err("only the provisioned teacher");
        assert!(error.contains("teacher"), "{error}");
        let ok = json!({"repa": {"weight": 0.5, "teacher": "dinov2_vitb14", "teacher_dim": 768,
                                  "spatial_norm_gamma": 1.0, "variant": "repa"},
                        "shape_policy": "fixed", "aspect_ratio_bucket": "shared21-512",
                        "perf": {"compile": true, "lazy_sync": false},
                        "dist": {"strategy": "ddp", "sharding": "full", "ddp": {}}});
        let normalized = normalize_preset_options(ok.as_object().unwrap().clone(), false).unwrap();
        assert_eq!(
            normalized["repa"],
            json!({"weight": 0.5, "variant": "repa"})
        );
        assert!(normalized.get("aspect_ratio_bucket").is_none());
        assert_eq!(normalized["perf"], json!({"lazy_sync": false}));
        assert_eq!(normalized["dist"], json!({"strategy": "ddp"}));
    }

    #[test]
    fn the_teacher_integrity_check_reads_size_then_sha256() {
        let _real_pin = test_teacher_integrity(None);
        let dir = tempfile::tempdir().unwrap();
        let store = sceneworks_core::verified_source_cache::VerifiedSourceCache::new(
            dir.path().join("verified"),
        );
        let file = dir.path().join(IRIS_REPA_TEACHER_FILE);
        std::fs::write(&file, b"not the teacher").unwrap();
        let error = verify_repa_teacher_file(&store, &file).expect_err("wrong size");
        assert!(error.contains("bytes"), "{error}");
        // Right size, wrong bytes: the sha256 refuses (sparse file, never a real 346 MB write).
        let handle = std::fs::OpenOptions::new().write(true).open(&file).unwrap();
        handle.set_len(IRIS_REPA_TEACHER_SIZE_BYTES).unwrap();
        drop(handle);
        let error = verify_repa_teacher_file(&store, &file).expect_err("wrong bytes");
        assert!(error.contains("sha256"), "{error}");
    }

    /// Every run still checks the teacher, but an unchanged teacher is read once per host; a
    /// same-size rewrite that restores the old mtime is read again and refused.
    #[test]
    fn an_unchanged_teacher_is_read_once_per_host() {
        use sceneworks_core::verified_source_cache::{SourceVerification, VerifiedSourceCache};
        let _pin = test_teacher_integrity(Some(b"teacher weights"));
        let dir = tempfile::tempdir().unwrap();
        let store = VerifiedSourceCache::new(dir.path().join("verified"));
        let file = dir.path().join(IRIS_REPA_TEACHER_FILE);
        std::fs::write(&file, b"teacher weights").unwrap();
        let settle = |ago_secs: u64| {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&file)
                .unwrap()
                .set_modified(
                    std::time::SystemTime::now() - std::time::Duration::from_secs(ago_secs),
                )
                .unwrap();
        };
        settle(20);
        assert_eq!(
            verify_repa_teacher_file(&store, &file),
            Ok(SourceVerification::Hashed)
        );
        assert_eq!(
            verify_repa_teacher_file(&store, &file),
            Ok(SourceVerification::Reused)
        );
        // Windows can give two rapid writes the same change-time tick. This
        // fixture tests a changed ctime with a restored mtime, beyond that tick.
        #[cfg(windows)]
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&file, b"TEACHER WEIGHTS").unwrap();
        settle(5);
        let error = verify_repa_teacher_file(&store, &file).expect_err("rewritten teacher");
        assert!(error.contains("sha256"), "{error}");
    }
}
