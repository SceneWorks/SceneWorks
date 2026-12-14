//! Native job-kind adapter for the portable static option policy.
use crate::contracts::JsonObject;
use std::borrow::Cow;

pub mod shape;
pub use sceneworks_options::request_validation::{
    model_id_for_request, validate_shape, ResolvedRequest, ValidationRefusal,
    VALIDATOR_SCHEMA_VERSION,
};

/// The same refusal is used for current requests and stored carriers from older releases.
pub fn reject_retired_image_identity(field: &str, identity: &str) -> Result<(), ValidationRefusal> {
    let Some(detail) = crate::model_family::retired_image_detail(identity) else {
        return Ok(());
    };
    let mut refusal = ValidationRefusal::new(field, detail);
    refusal.code = "retired_model";
    refusal.context = Box::new(serde_json::json!({ "identity": identity, "field": field }));
    Err(refusal)
}

pub fn reject_retired_image_entry(entry: &JsonObject) -> Result<(), ValidationRefusal> {
    if let Some(identity) = crate::model_family::retired_image_entry(entry) {
        reject_retired_image_identity("model", identity)?;
    }
    Ok(())
}

pub fn reject_retired_image_job(
    job_type: &crate::contracts::JobType,
    payload: &JsonObject,
) -> Result<(), ValidationRefusal> {
    use crate::contracts::JobType::*;
    use serde_json::Value;
    let fields: &[&str] = match job_type {
        ImageGenerate | ImageEdit | ImageDetail | ImageUpscale | ImageInterleave | PromptRefine => {
            &["model", "checkpointModelId"]
        }
        VectorGenerate => &["model", "rasterModel"],
        ModelDownload | ModelConvert | ModelImport | LoraImport => {
            &["modelId", "family", "baseModel"]
        }
        LoraTrain | ControlTraining => &["baseModel", "targetId", "kernel"],
        _ => return Ok(()),
    };
    for field in fields {
        if let Some(identity) = payload.get(*field).and_then(Value::as_str) {
            reject_retired_image_identity(field, identity)?;
        }
        if let Some(plan) = payload.get("plan") {
            let identity = plan.get(*field).or_else(|| plan.get("target")?.get(*field));
            if let Some(identity) = identity.and_then(Value::as_str) {
                reject_retired_image_identity(field, identity)?;
            }
        }
    }
    for key in ["modelManifestEntry", "baseModelManifestEntry"] {
        if let Some(entry) = payload.get(key).and_then(Value::as_object) {
            reject_retired_image_entry(entry)?;
        }
    }
    if let Some(entries) = payload
        .get("modelManifestEntries")
        .and_then(Value::as_array)
    {
        for entry in entries.iter().filter_map(Value::as_object) {
            reject_retired_image_entry(entry)?;
        }
    }
    if let Some(loras) = payload.get("loras").and_then(Value::as_array) {
        for lora in loras {
            if let Some(identity) = crate::lora_family::retired_lora_identity(lora) {
                reject_retired_image_identity("loras", &identity)?;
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
            reject_retired_image_job(&JobType::VectorGenerate, payload.as_object().unwrap())
                .unwrap_err();
        assert_eq!(refused.code, "retired_model");
        assert_eq!(refused.context["identity"], "mage-flow");

        let retained = serde_json::json!({
            "model": "vtracer",
            "modelManifestEntries": [{"id": "flux_dev", "family": "flux"}],
        });
        assert!(
            reject_retired_image_job(&JobType::VectorGenerate, retained.as_object().unwrap())
                .is_ok()
        );
    }
}
