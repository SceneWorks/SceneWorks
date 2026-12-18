//! Native job-kind adapter for the portable static option policy.
use crate::contracts::JsonObject;
use std::borrow::Cow;

pub mod shape;
pub use sceneworks_options::request_validation::{
    model_id_for_request, validate_shape, ResolvedRequest, ValidationRefusal,
    VALIDATOR_SCHEMA_VERSION,
};

/// The same refusal is used for current requests and stored carriers from older releases.
pub fn reject_retired_model_identity(field: &str, identity: &str) -> Result<(), ValidationRefusal> {
    let Some(detail) = crate::model_family::retired_model_detail(identity) else {
        return Ok(());
    };
    Err(retired_refusal(field, identity, detail))
}

/// A request in a Video Studio mode only retired models served gets the retired-model refusal.
pub fn reject_retired_video_mode(mode: &str) -> Result<(), ValidationRefusal> {
    let Some(detail) = crate::model_family::retired_video_mode_detail(mode) else {
        return Ok(());
    };
    Err(retired_refusal("mode", mode, detail))
}

fn retired_refusal(field: &str, identity: &str, detail: String) -> ValidationRefusal {
    let mut refusal = ValidationRefusal::new(field, detail);
    refusal.code = "retired_model";
    refusal.context = Box::new(serde_json::json!({ "identity": identity, "field": field }));
    refusal
}

pub fn reject_retired_model_entry(entry: &JsonObject) -> Result<(), ValidationRefusal> {
    if let Some(identity) = crate::model_family::retired_model_entry(entry) {
        reject_retired_model_identity("model", identity)?;
    }
    Ok(())
}

/// Refuse a new, retried, replayed, duplicated or recovered job that names a retired model, engine,
/// adapter, LoRA family or video mode. Every enqueue and recovery path shares this one check.
pub fn reject_retired_model_job(
    job_type: &crate::contracts::JobType,
    payload: &JsonObject,
) -> Result<(), ValidationRefusal> {
    use crate::contracts::JobType::*;
    use serde_json::Value;
    let fields: &[&str] = match job_type {
        ImageGenerate | ImageEdit | ImageDetail | ImageInterleave | ImageVqa | PromptRefine => {
            &["model", "checkpointModelId"]
        }
        ImageUpscale | VideoUpscale => &["model", "engine"],
        VideoGenerate | VideoExtend | VideoBridge | PersonReplace => {
            &["model", "checkpointModelId"]
        }
        VectorGenerate => &["model", "rasterModel"],
        ModelDownload | ModelConvert | ModelImport | LoraImport => {
            &["modelId", "family", "baseModel"]
        }
        LoraTrain | ControlTraining => &["baseModel", "targetId", "kernel"],
        _ => return Ok(()),
    };
    if matches!(
        job_type,
        VideoGenerate | VideoExtend | VideoBridge | PersonReplace
    ) {
        if let Some(mode) = payload.get("mode").and_then(Value::as_str) {
            reject_retired_video_mode(mode)?;
        }
    }
    // An image job can carry an inline finish upscale (`upscale.engine`); a retired engine there
    // (AuraSR) is refused here too, so it never reaches the worker or another engine.
    if matches!(job_type, ImageGenerate | ImageEdit | ImageDetail) {
        if let Some(engine) = payload
            .get("upscale")
            .and_then(|upscale| upscale.get("engine"))
            .and_then(Value::as_str)
        {
            reject_retired_model_identity("upscale.engine", engine)?;
        }
    }
    for field in fields {
        if let Some(identity) = payload.get(*field).and_then(Value::as_str) {
            reject_retired_model_identity(field, identity)?;
        }
        if let Some(plan) = payload.get("plan") {
            let identity = plan.get(*field).or_else(|| plan.get("target")?.get(*field));
            if let Some(identity) = identity.and_then(Value::as_str) {
                reject_retired_model_identity(field, identity)?;
            }
        }
    }
    for key in ["modelManifestEntry", "baseModelManifestEntry"] {
        if let Some(entry) = payload.get(key).and_then(Value::as_object) {
            reject_retired_model_entry(entry)?;
        }
    }
    if let Some(entries) = payload
        .get("modelManifestEntries")
        .and_then(Value::as_array)
    {
        for entry in entries.iter().filter_map(Value::as_object) {
            reject_retired_model_entry(entry)?;
        }
    }
    if let Some(loras) = payload.get("loras").and_then(Value::as_array) {
        for lora in loras {
            if let Some(identity) = crate::lora_family::retired_lora_identity(lora) {
                reject_retired_model_identity("loras", &identity)?;
            }
        }
    }
    Ok(())
}

fn precision_facts(entry: &JsonObject) -> Cow<'_, JsonObject> {
    if crate::source_precision::SourcePrecision::for_entry(entry).is_none()
        && !entry.contains_key("sourcePrecision")
    {
        return Cow::Borrowed(entry);
    }
    let mut projected = entry.clone();
    crate::source_precision::SourcePrecision::project(&mut projected);
    Cow::Owned(projected)
}

pub fn validate(
    kind: &str,
    payload: &JsonObject,
    entry: &JsonObject,
) -> Result<(), ValidationRefusal> {
    sceneworks_options::request_validation::validate(kind, payload, &precision_facts(entry))?;
    admit_standalone_lossy_attention(kind, payload)
}

/// SW-6132: the shared validation picks the lossy-attention admission source by job type — the
/// model capability (inside the portable validator) for generation, the engine for a standalone
/// job (video upscale names SeedVR2, not a generation model). Image upscale has no validation
/// kind; the API's enqueue guard runs the same engine rule for it.
fn admit_standalone_lossy_attention(
    kind: &str,
    payload: &JsonObject,
) -> Result<(), ValidationRefusal> {
    if sceneworks_options::lossy_attention::is_standalone_validation_kind(kind) {
        crate::lossy_attention::standalone_lossy_attention(
            &crate::contracts::JobType::VideoUpscale,
            payload,
        )?;
    }
    Ok(())
}

pub fn resolve(
    kind: &str,
    payload: &JsonObject,
    entry: &JsonObject,
) -> Result<JsonObject, ValidationRefusal> {
    let resolved =
        sceneworks_options::request_validation::resolve(kind, payload, &precision_facts(entry))?;
    admit_standalone_lossy_attention(kind, payload)?;
    Ok(resolved)
}

pub fn resolve_request(
    kind: &str,
    payload: &JsonObject,
    entry: &JsonObject,
) -> Result<ResolvedRequest, ValidationRefusal> {
    let resolved = sceneworks_options::request_validation::resolve_request(
        kind,
        payload,
        &precision_facts(entry),
    )?;
    admit_standalone_lossy_attention(kind, payload)?;
    Ok(resolved)
}
pub fn kind_for_job(job_type: &crate::contracts::JobType) -> Option<&'static str> {
    use crate::contracts::JobType::*;
    match job_type {
        ImageGenerate | ImageEdit => Some("image"),
        ImageDetail => Some("imageDetail"),
        ModelConvert | DatasetAnalysis | TrainingCaption => Some("utility"),
        VideoGenerate | VideoExtend | VideoBridge | PersonReplace => Some("video"),
        AudioGenerate => Some("audio"),
        LoraTrain => Some("lora_train"),
        ControlTraining => Some("control_training"),
        VectorGenerate => Some("vector"),
        VideoUpscale => Some("videoUpscale"),
        PromptRefine => Some("promptRefine"),
        PersonDetect => Some("personDetect"),
        PersonTrack => Some("personTrack"),
        ImageVqa => Some("vqa"),
        ImageInterleave => Some("interleave"),
        _ => None,
    }
}

pub use sceneworks_options::prompt_enhancement;

pub use sceneworks_options::utility_validation;

/// A server-created training plan carries checkpoint paths derived from previously validated
/// job ids. Revalidate its client controls without presenting those server-owned paths as new
/// client input. Call only after the plan has crossed the typed API admission boundary; keep the
/// original plan for engine execution.
pub fn trusted_training_plan_validation_view(
    payload: &crate::contracts::JsonObject,
) -> crate::contracts::JsonObject {
    let mut view = payload.clone();
    if let Some(advanced) = view
        .get_mut("plan")
        .and_then(|plan| plan.get_mut("config"))
        .and_then(|config| config.get_mut("advanced"))
        .and_then(serde_json::Value::as_object_mut)
    {
        for key in ["iris", "iris_restore"] {
            if let Some(options) = advanced
                .get_mut(key)
                .and_then(serde_json::Value::as_object_mut)
            {
                options.remove("resume_from");
                options.remove("load_from");
            }
        }
    }
    view
}

/// Authoritative catalog facts for training jobs are native metadata; callers never trust a
/// submitted plan's limit declarations. Generation keeps its already-resolved ModelSpec entry.
pub fn facts_for_job(
    job_type: &crate::contracts::JobType,
    payload: &crate::contracts::JsonObject,
) -> crate::contracts::JsonObject {
    if matches!(
        job_type,
        crate::contracts::JobType::LoraTrain | crate::contracts::JobType::ControlTraining
    ) {
        serde_json::to_value(crate::training::effective_training_targets_for_candle(
            !cfg!(target_os = "macos"),
        ))
        .expect("training catalog")
        .as_object()
        .unwrap()
        .clone()
    } else {
        let mut entry = payload
            .get("modelManifestEntry")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        crate::registry::project_option_route_facts(&mut entry);
        if let Some(object) = entry.as_object_mut() {
            let backend = if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            };
            crate::registry::project_backend_low_res_start(object, backend);
        }
        entry.as_object().cloned().unwrap_or_default()
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::*;
    use crate::contracts::JobType;

    #[test]
    fn vector_replay_refuses_a_retired_frozen_raster_checkpoint() {
        let payload = serde_json::json!({
            "model": "vtracer",
            "modelManifestEntries": [{"id": "old-checkpoint", "family": "mage-flow"}],
        });
        let refused =
            reject_retired_model_job(&JobType::VectorGenerate, payload.as_object().unwrap())
                .unwrap_err();
        assert_eq!(refused.code, "retired_model");
        assert_eq!(refused.context["identity"], "mage-flow");

        let retained = serde_json::json!({
            "model": "vtracer",
            "modelManifestEntries": [{"id": "flux_dev", "family": "flux"}],
        });
        assert!(
            reject_retired_model_job(&JobType::VectorGenerate, retained.as_object().unwrap())
                .is_ok()
        );
    }

    fn refusal(job_type: JobType, payload: serde_json::Value) -> Option<ValidationRefusal> {
        reject_retired_model_job(&job_type, payload.as_object().unwrap()).err()
    }

    /// SW-7541: every retired video and utility identity — catalog id, engine id and adapter alias —
    /// is refused with the retired-model code before enqueue, on every job type that can name it.
    #[test]
    fn retired_video_and_utility_identities_are_refused() {
        for model in [
            "bernini",
            "bernini_image",
            "mlx_bernini",
            "candle_bernini",
            "krea_realtime_14b",
            "krea-realtime",
            "svd",
            "svd_xt",
            "aura_sr_v2",
        ] {
            for (job_type, payload) in [
                (
                    JobType::VideoGenerate,
                    serde_json::json!({"model": model, "mode": "text_to_video", "prompt": "p"}),
                ),
                (
                    JobType::ImageGenerate,
                    serde_json::json!({"model": model, "prompt": "p"}),
                ),
                (
                    JobType::ModelDownload,
                    serde_json::json!({"modelId": model}),
                ),
            ] {
                let refused = refusal(job_type.clone(), payload)
                    .unwrap_or_else(|| panic!("{model} must be refused on {job_type:?}"));
                assert_eq!(refused.code, "retired_model", "{model} {job_type:?}");
                assert!(
                    refused.detail.contains("no longer supported"),
                    "{model}: {}",
                    refused.detail
                );
            }
        }
        // AuraSR's engine id on an image upscale, and on its catalog id.
        for engine in ["aura-sr", "aura_sr_v2"] {
            let refused = refusal(
                JobType::ImageUpscale,
                serde_json::json!({"sourceAssetId": "a", "engine": engine}),
            )
            .unwrap_or_else(|| panic!("{engine} must be refused"));
            assert_eq!(refused.code, "retired_model");
            assert_eq!(refused.field, "engine");
        }
        // An inline finish upscale on an image job is refused the same way.
        for job_type in [JobType::ImageGenerate, JobType::ImageEdit] {
            let refused = refusal(
                job_type.clone(),
                serde_json::json!({"model": "flux_dev", "prompt": "p", "upscale": {"engine": "aura-sr"}}),
            )
            .unwrap_or_else(|| panic!("inline aura-sr must be refused on {job_type:?}"));
            assert_eq!(refused.code, "retired_model");
            assert_eq!(refused.field, "upscale.engine");
        }
        assert!(refusal(
            JobType::ImageGenerate,
            serde_json::json!({"model": "flux_dev", "prompt": "p", "upscale": {"engine": "real-esrgan"}}),
        )
        .is_none());
        // A saved recipe or replay that carries the retired manifest entry is refused too.
        let replay = refusal(
            JobType::VideoGenerate,
            serde_json::json!({
                "model": "custom",
                "mode": "text_to_video",
                "modelManifestEntry": {"id": "custom", "family": "bernini"},
            }),
        )
        .expect("a replayed retired manifest entry is refused");
        assert_eq!(replay.code, "retired_model");
    }

    /// SW-7541: the four Video Studio modes only retired models served are refused on every video
    /// job type, whatever model is named — never remapped onto a retained one.
    #[test]
    fn retired_video_modes_are_refused_without_substitution() {
        for mode in [
            "video_to_video",
            "reference_video_to_video",
            "multi_video_to_video",
            "ads2v",
        ] {
            for job_type in [
                JobType::VideoGenerate,
                JobType::VideoExtend,
                JobType::VideoBridge,
                JobType::PersonReplace,
            ] {
                let refused = refusal(
                    job_type.clone(),
                    serde_json::json!({"model": "wan_2_2", "mode": mode, "prompt": "p"}),
                )
                .unwrap_or_else(|| panic!("{mode} must be refused on {job_type:?}"));
                assert_eq!(refused.code, "retired_model");
                assert_eq!(refused.field, "mode");
                assert_eq!(refused.context["identity"], mode);
            }
            // The portable shape gate gives the same refusal, not "Unsupported video mode".
            let shape = validate_shape(
                "video",
                serde_json::json!({"projectId": "p", "model": "wan_2_2", "mode": mode, "prompt": "p"})
                    .as_object()
                    .unwrap(),
            )
            .unwrap_err();
            assert_eq!(shape.code, "retired_model", "{mode}: {shape:?}");
            assert_eq!(shape.field, "mode");
        }
    }

    /// SW-7546: Chroma (every variant and alias) and the SenseNova-U1 8B / Infographic V2 catalog ids
    /// are refused on every job type that can name them — never remapped to V3 or to FLUX.1.
    #[test]
    fn retired_chroma_and_sensenova_v1_v2_are_refused_on_every_image_job_type() {
        for model in [
            "chroma1_hd",
            "chroma1_base",
            "chroma1_flash",
            "chroma",
            "mlx_chroma",
            "candle_chroma",
            "sensenova_u1_8b",
            "sensenova_u1_8b_fast",
            "sensenova_u1_8b_infographic_v2",
            "sensenova_u1_8b_infographic_v2_fast",
        ] {
            for (job_type, payload) in [
                (
                    JobType::ImageGenerate,
                    serde_json::json!({"model": model, "prompt": "p"}),
                ),
                (
                    JobType::ImageEdit,
                    serde_json::json!({"model": model, "prompt": "p"}),
                ),
                (
                    JobType::ImageInterleave,
                    serde_json::json!({"model": model, "prompt": "p"}),
                ),
                (
                    JobType::ImageVqa,
                    serde_json::json!({"model": model, "sourceAssetId": "a", "question": "?"}),
                ),
                (
                    JobType::ModelDownload,
                    serde_json::json!({"modelId": model}),
                ),
                (JobType::LoraImport, serde_json::json!({"baseModel": model})),
            ] {
                let refused = refusal(job_type.clone(), payload)
                    .unwrap_or_else(|| panic!("{model} must be refused on {job_type:?}"));
                assert_eq!(refused.code, "retired_model", "{model} {job_type:?}");
                assert_eq!(refused.context["identity"], model, "no silent remap");
            }
        }
        // A replayed manifest entry carrying the Chroma family or adapter is refused.
        for entry in [
            serde_json::json!({"id": "custom", "family": "chroma"}),
            serde_json::json!({"id": "custom", "adapter": "chroma_diffusers"}),
            serde_json::json!({"id": "sensenova_u1_8b_infographic_v2", "family": "sensenova-u1"}),
        ] {
            let refused = refusal(
                JobType::ImageGenerate,
                serde_json::json!({"model": "custom", "prompt": "p", "modelManifestEntry": entry}),
            )
            .unwrap_or_else(|| panic!("{entry} must be refused"));
            assert_eq!(refused.code, "retired_model");
        }
    }

    /// SW-7546: Infographic V3 / V3 fast ride the retained `sensenova_u1_8b` / `sensenova_u1_8b_fast`
    /// ENGINE ids, family `sensenova-u1` and adapter `sensenova_u1`; none of those identities may trip
    /// the exact-catalog-id SenseNova retirement.
    #[test]
    fn sensenova_infographic_v3_and_its_engine_identities_are_admitted() {
        for (model, engine) in [
            ("sensenova_u1_8b_infographic_v3", "sensenova_u1_8b"),
            (
                "sensenova_u1_8b_infographic_v3_fast",
                "sensenova_u1_8b_fast",
            ),
        ] {
            let entry = serde_json::json!({
                "id": model,
                "family": "sensenova-u1",
                "adapter": "sensenova_u1",
                "engineModel": engine,
                "providerModel": engine,
            });
            for (job_type, payload) in [
                (
                    JobType::ImageGenerate,
                    serde_json::json!({"model": model, "prompt": "p", "modelManifestEntry": entry}),
                ),
                (
                    JobType::ImageEdit,
                    serde_json::json!({"model": model, "prompt": "p", "modelManifestEntry": entry}),
                ),
                (
                    JobType::ImageInterleave,
                    serde_json::json!({"model": model, "prompt": "p", "modelManifestEntry": entry}),
                ),
                (
                    JobType::ImageVqa,
                    serde_json::json!({"model": model, "sourceAssetId": "a", "question": "?"}),
                ),
                (
                    JobType::ModelDownload,
                    serde_json::json!({"modelId": model, "family": "sensenova-u1"}),
                ),
            ] {
                assert!(
                    refusal(job_type.clone(), payload).is_none(),
                    "{model} must not be refused on {job_type:?}"
                );
            }
            assert!(reject_retired_model_entry(entry.as_object().unwrap()).is_ok());
        }
    }

    /// The guard is not a blanket refusal: retained video and image models pass it.
    #[test]
    fn retained_video_and_image_models_are_still_admitted() {
        for (model, mode) in [
            ("wan_2_2", "text_to_video"),
            ("ltx_2_3", "image_to_video"),
            ("minimax_h3_ref", "reference_to_video"),
        ] {
            assert!(
                refusal(
                    JobType::VideoGenerate,
                    serde_json::json!({"model": model, "mode": mode, "prompt": "p"}),
                )
                .is_none(),
                "{model} {mode}"
            );
        }
        for model in ["flux_dev", "z_image_turbo", "krea_2_raw"] {
            assert!(
                refusal(
                    JobType::ImageGenerate,
                    serde_json::json!({"model": model, "prompt": "p"}),
                )
                .is_none(),
                "{model}"
            );
        }
        assert!(refusal(
            JobType::ImageUpscale,
            serde_json::json!({"sourceAssetId": "a", "engine": "real-esrgan"}),
        )
        .is_none());
        assert!(validate_shape(
            "video",
            serde_json::json!({"projectId": "p", "model": "wan_2_2", "mode": "text_to_video", "prompt": "p"})
                .as_object()
                .unwrap(),
        )
        .is_ok());
    }
}
