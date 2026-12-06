//! Backend-neutral Iris-3B curricula, stage presets, REPA teacher verification, and engine plan
//! resolution shared between `sceneworks-rust-api` and `sceneworks-worker`.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hf_snapshot::huggingface_pinned_snapshot_dir;
use crate::training::iris::curricula::{
    self, IRIS_REPA_TEACHER_FILE, IRIS_REPA_TEACHER_REPO, IRIS_REPA_TEACHER_REVISION,
    IRIS_REPA_TEACHER_SHA256, IRIS_REPA_TEACHER_SIZE_BYTES,
};
use crate::training::iris::IRIS_OPTIONS_KEY;
use crate::training::{TrainingConfig, TrainingPlan};
use crate::training_engine::{engine_training_config_for_backend, map_training_config};
use crate::verified_source_cache::{SourceVerification, VerifiedSourceCache};

fn pinned_teacher_integrity() -> (u64, String) {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(pin) = TEST_TEACHER_PIN.lock().unwrap().clone() {
        return pin;
    }
    (
        IRIS_REPA_TEACHER_SIZE_BYTES,
        IRIS_REPA_TEACHER_SHA256.to_owned(),
    )
}

#[cfg(any(test, feature = "test-support"))]
static TEST_TEACHER_PIN: std::sync::Mutex<Option<(u64, String)>> = std::sync::Mutex::new(None);
#[cfg(any(test, feature = "test-support"))]
static TEST_TEACHER_PIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(any(test, feature = "test-support"))]
pub fn test_teacher_integrity(bytes: Option<&[u8]>) -> TestTeacherPin {
    use sha2::{Digest, Sha256};
    let lock = TEST_TEACHER_PIN_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *TEST_TEACHER_PIN.lock().unwrap() =
        bytes.map(|bytes| (bytes.len() as u64, format!("{:x}", Sha256::digest(bytes))));
    TestTeacherPin { _lock: lock }
}

#[cfg(any(test, feature = "test-support"))]
pub struct TestTeacherPin {
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for TestTeacherPin {
    fn drop(&mut self) {
        *TEST_TEACHER_PIN.lock().unwrap() = None;
    }
}

/// The pinned snapshot directory of the REPA teacher in the app's model source library, when its
/// weights file is present at the exact pinned size.
pub fn installed_repa_teacher(data_dir: &Path) -> Option<PathBuf> {
    let dir = huggingface_pinned_snapshot_dir(
        data_dir,
        IRIS_REPA_TEACHER_REPO,
        IRIS_REPA_TEACHER_REVISION,
    )?;
    let size = std::fs::metadata(dir.join(IRIS_REPA_TEACHER_FILE))
        .ok()
        .map(|meta| meta.len())?;
    (size == pinned_teacher_integrity().0).then_some(dir)
}

pub fn verify_repa_teacher_file(
    store: &VerifiedSourceCache,
    path: &Path,
) -> Result<SourceVerification, String> {
    let (pinned_size, pinned_sha256) = pinned_teacher_integrity();
    let size = std::fs::metadata(path)
        .map_err(|error| format!("the REPA teacher {} is unreadable: {error}", path.display()))?
        .len();
    if size != pinned_size {
        return Err(format!(
            "the REPA teacher {} is {size} bytes, not the pinned {pinned_size} \
             ({IRIS_REPA_TEACHER_REPO} @ {IRIS_REPA_TEACHER_REVISION}); reinstall it in the Model \
             Manager",
            path.display()
        ));
    }
    let real = std::fs::canonicalize(path)
        .map_err(|error| format!("the REPA teacher {} is unreadable: {error}", path.display()))?;
    match store.verify(&real, &format!("sha256:{pinned_sha256}"), &|| Ok(())) {
        Ok(verification) => Ok(verification),
        Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
            let mut file = std::fs::File::open(path).map_err(|error| {
                format!("the REPA teacher {} is unreadable: {error}", path.display())
            })?;
            let digest = crate::hashing::sha256_reader(&mut file)
                .map_err(|error| format!("reading the REPA teacher failed: {error}"))?
                .0;
            Err(format!(
                "the REPA teacher {} has sha256 {digest}, not the pinned {pinned_sha256}; \
                 reinstall it in the Model Manager",
                path.display()
            ))
        }
        Err(error) => Err(format!("reading the REPA teacher failed: {error}")),
    }
}

/// A typed refusal of an Iris plan by the engine's own resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct IrisPlanRefusal {
    pub kind: String,
    pub message: String,
}

impl IrisPlanRefusal {
    pub fn message(&self) -> String {
        self.message.clone()
    }

    pub fn to_json(&self) -> Value {
        json!({ "kind": self.kind, "message": self.message })
    }
}

fn training_config_refusal(message: String) -> IrisPlanRefusal {
    IrisPlanRefusal {
        kind: "invalid".to_owned(),
        message,
    }
}

/// The engine-resolved receipts of an Iris plan.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedIrisPlan(Value);

impl ResolvedIrisPlan {
    pub fn to_json(&self) -> Value {
        self.0.clone()
    }
}

pub fn dist_error_kind(error: &gen_core_iris::train::dist::DistError) -> &'static str {
    use gen_core_iris::train::dist::DistError;
    match error {
        DistError::InvalidMesh(_) => "invalid_mesh",
        DistError::GlobalBatchMismatch { .. } => "global_batch_mismatch",
        DistError::SplitWorld(_) => "split_world",
        DistError::RankLost { .. } => "rank_lost",
        DistError::Desync { .. } => "desync",
        DistError::Unsupported(_) => "unsupported",
    }
}

pub fn resolve_iris_plan(
    backbone_dir: &Path,
    plan: &TrainingPlan,
    candle_backend: bool,
) -> Result<ResolvedIrisPlan, IrisPlanRefusal> {
    let request = gen_core::TrainingRequest {
        items: plan
            .dataset
            .items
            .iter()
            .map(|item| gen_core::TrainingItem {
                image_path: PathBuf::from(&item.image_path),
                caption: item.caption.clone(),
                control_image_path: None,
                model_options: item
                    .extra
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
                reference_image_paths: Vec::new(),
                subject_mask_path: None,
            })
            .collect(),
        config: engine_training_config_for_backend(plan, candle_backend)
            .map_err(training_config_refusal)?,
        output_dir: PathBuf::from(&plan.output.output_dir),
        file_name: plan.output.file_name.clone(),
        trigger_words: plan.output.trigger_words.clone(),
        cancel: gen_core::CancelFlag::new(),
    };
    resolve_iris_request(backbone_dir, &request)
}

pub fn resolve_iris_config(
    backbone_dir: &Path,
    config: &TrainingConfig,
) -> Result<ResolvedIrisPlan, IrisPlanRefusal> {
    let mut engine = map_training_config(config).map_err(training_config_refusal)?;
    let options = crate::resolved_options::TrainingExecutionOptions::for_config(
        config,
        crate::training::iris::IRIS_TRAINING_KERNEL,
        "",
    )
    .map_err(training_config_refusal)?;
    engine.train_dtype = options.common.train_dtype;
    let request = gen_core::TrainingRequest {
        items: Vec::new(),
        config: engine,
        output_dir: PathBuf::new(),
        file_name: "plan-check.safetensors".to_owned(),
        trigger_words: Vec::new(),
        cancel: gen_core::CancelFlag::new(),
    };
    resolve_iris_request(backbone_dir, &request)
}

fn resolve_iris_request(
    backbone_dir: &Path,
    request: &gen_core::TrainingRequest,
) -> Result<ResolvedIrisPlan, IrisPlanRefusal> {
    use gen_core_iris::train::{IrisTrainPlan, TrainFlowDefaults};
    let refuse = |error: gen_core::Error| {
        let kind = gen_core_iris::train::dist::dist_error(&error)
            .map(dist_error_kind)
            .unwrap_or("invalid");
        IrisPlanRefusal {
            kind: kind.to_owned(),
            message: format!("Iris 3B training refused this configuration: {error}"),
        }
    };
    let config = gen_core_iris::IrisConfig::from_dir(backbone_dir).map_err(refuse)?;
    let flow = TrainFlowDefaults::from_dir(backbone_dir).map_err(refuse)?;
    let resolved = IrisTrainPlan::resolve(request, &config, &flow, &[]).map_err(refuse)?;
    let (train, holdout) =
        gen_core_iris::train::holdout::split_items(&request.items).map_err(refuse)?;
    let global_batch = resolved.batch_size * resolved.dist.world.world_size * resolved.grad_accum;
    let mut dist = resolved.dist.identity();
    if let Some(object) = dist.as_object_mut() {
        object.insert("summary".to_owned(), json!(resolved.dist.summary()));
        object.insert(
            "shareDevice".to_owned(),
            json!(resolved.dist.world.share_device),
        );
        object.insert(
            "timeoutSecs".to_owned(),
            json!(resolved.dist.world.timeout.as_secs()),
        );
    }
    Ok(ResolvedIrisPlan(json!({
        "stage": resolved.stage,
        "parentStage": resolved.parent_stage,
        "runName": resolved.run_name,
        "globalBatch": global_batch,
        "expectedGlobalBatch": resolved.expected_global_batch,
        "batchSize": resolved.batch_size,
        "gradientAccumulation": resolved.grad_accum,
        "worldSize": resolved.dist.world.world_size,
        "dist": dist,
        "shapePolicy": resolved.shape_policy_id,
        "ropeAspect": resolved.rope_aspect,
        "repa": resolved.repa.as_ref().map(|repa| json!({
            "weight": repa.weight,
            "variant": repa.variant.as_str(),
            "layer": repa.layer,
            "teacher": repa.teacher.entrypoint,
            "projector": repa.projector_identity(),
        })),
        "activationCheckpointing": resolved.ac.name(),
        "holdout": {
            "everySteps": resolved.holdout.every,
            "samples": resolved.holdout.samples,
            "items": holdout.len(),
            "trainItems": train.len(),
        },
        "mixedPrecision": format!("{:?}", resolved.mixed_precision).to_ascii_lowercase(),
        "dataIdentity": resolved.data_identity(),
        "stateIdentity": resolved.state_identity(),
        "lazySync": resolved.lazy_sync,
        "scaleWarmupByWorld": resolved.scale_warmup_by_world,
    })))
}

const REPA_FIXED_KEYS: [(&str, &str); 4] = [
    ("teacher_source", "hub"),
    ("teacher_hub", "facebookresearch/dinov2"),
    ("teacher", curricula::IRIS_REPA_TEACHER_ENTRYPOINT),
    ("teacher_weights", ""),
];

fn round_f32(value: f32) -> f64 {
    format!("{value}")
        .parse::<f64>()
        .unwrap_or(f64::from(value))
}

pub fn normalize_preset_options(
    mut bag: Map<String, Value>,
    has_parent: bool,
) -> Result<Map<String, Value>, String> {
    let multiscale = bag.get("data_type").and_then(Value::as_str) == Some("pixel_multiscale");
    if bag
        .get("shape_policy")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        bag.insert(
            "shape_policy".to_owned(),
            json!(if multiscale { "bucket" } else { "fixed" }),
        );
    }
    for key in curricula::IRIS_CURRICULA_UNOFFERED_KEYS {
        match (key, bag.remove(key)) {
            (_, None) | (_, Some(Value::Null)) => {}
            ("data_type", Some(Value::String(kind))) if kind.starts_with("pixel") => {}
            (key, Some(value)) => {
                return Err(format!(
                    "the preset sets {key} = {value}, which SceneWorks does not offer"
                ))
            }
        }
    }
    if let Some(tracking) = bag.get_mut("tracking").and_then(Value::as_object_mut) {
        tracking.remove("report_to");
        tracking.retain(|_, value| !value.is_null());
    }
    if let Some(perf) = bag.get_mut("perf").and_then(Value::as_object_mut) {
        perf.retain(|key, _| key == "lazy_sync");
    }
    if let Some(dist) = bag.get_mut("dist").and_then(Value::as_object_mut) {
        dist.remove("ddp");
        if dist.get("checkpoint_io").and_then(Value::as_str) == Some("per_node") {
            dist.insert("checkpoint_io".to_owned(), json!("rank0"));
        }
        if dist.get("strategy").and_then(Value::as_str) != Some("fsdp2") {
            for key in ["sharding", "mesh", "param_dtype", "reshard_after_forward"] {
                dist.remove(key);
            }
        }
    }
    let repa_on = bag
        .get("repa")
        .and_then(|repa| repa.get("weight"))
        .and_then(Value::as_f64)
        .is_some_and(|weight| weight > 0.0);
    if !repa_on {
        bag.remove("repa");
    } else if let Some(repa) = bag.get_mut("repa").and_then(Value::as_object_mut) {
        for (key, fixed) in REPA_FIXED_KEYS {
            match repa.remove(key) {
                None | Some(Value::Null) => {}
                Some(Value::String(value)) if value == fixed => {}
                Some(other) => {
                    return Err(format!(
                        "the preset's REPA teacher {key} = {other} is not the provisioned \
                         {IRIS_REPA_TEACHER_REPO} teacher"
                    ))
                }
            }
        }
        for (key, fixed) in [("teacher_dim", 768), ("teacher_patch_size", 14)] {
            match repa.remove(key) {
                None | Some(Value::Null) => {}
                Some(value) if value.as_u64() == Some(fixed) => {}
                Some(other) => {
                    return Err(format!(
                        "the preset's REPA {key} = {other} does not match the provisioned teacher"
                    ))
                }
            }
        }
        if repa.get("variant").and_then(Value::as_str) != Some("irepa") {
            repa.remove("spatial_norm_gamma");
        }
    }
    match bag
        .get("shape_policy")
        .and_then(Value::as_str)
        .unwrap_or("fixed")
    {
        "bucket" => {
            bag.remove("shape_align");
            bag.remove("shape_max_ratio");
        }
        "area" => {
            bag.remove("aspect_ratio_bucket");
        }
        _ => {
            bag.remove("aspect_ratio_bucket");
            bag.remove("shape_align");
            bag.remove("shape_max_ratio");
        }
    }
    if bag.get("activation_checkpointing").and_then(Value::as_str) != Some("selective_layer") {
        bag.remove("ac_selective_every");
    }
    if bag
        .get("val_every_steps")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        == 0
    {
        bag.remove("val_every_steps");
        bag.remove("val_samples");
    }
    if !has_parent {
        for key in [
            "resume_data_policy",
            "override_lr_on_resume",
            "resume_optimizer",
        ] {
            bag.remove(key);
        }
    }
    if bag.get("shape_policy").and_then(Value::as_str) == Some("fixed") {
        bag.remove("shape_policy");
    }
    bag.retain(|_, value| !value.is_null());
    Ok(bag)
}

pub fn iris_stage_presets() -> Result<Vec<Value>, String> {
    use gen_core_iris::train::upstream::{stage_preset_config, STAGE_PRESETS};
    let target = crate::training::iris::iris_generation_target();
    STAGE_PRESETS
        .iter()
        .map(|preset| {
            let engine = stage_preset_config(preset.id, gen_core::TrainingConfig::default())
                .map_err(|error| format!("stage preset {}: {error}", preset.id))?;
            let translated = engine
                .model_options
                .get(IRIS_OPTIONS_KEY)
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let translated = normalize_preset_options(translated, preset.parent.is_some())
                .map_err(|error| format!("stage preset {}: {error}", preset.id))?;
            let mut config = target.defaults.clone();
            config.learning_rate =
                crate::contracts::ContractNumber::from_f64(round_f32(engine.learning_rate))
                    .ok_or_else(|| format!("stage preset {}: a non-finite LR", preset.id))?;
            config.steps = engine.steps;
            config.batch_size = engine.batch_size;
            config.gradient_accumulation = engine.gradient_accumulation;
            config.resolution = engine.resolution;
            config.save_every = engine.save_every;
            config.seed = i64::try_from(engine.seed).unwrap_or(i64::MAX);
            config.optimizer = engine.optimizer.clone();
            let advanced = &mut config.advanced;
            let dtype = match engine.train_dtype.as_str() {
                "no" | "f32" | "fp32" => "f32",
                other => other,
            };
            advanced.insert("mixedPrecision".to_owned(), json!(dtype));
            advanced.insert(
                "networkType".to_owned(),
                json!(if engine.full_finetune { "full" } else { "lora" }),
            );
            advanced.insert(
                "lrScheduler".to_owned(),
                json!(match engine.lr_scheduler {
                    gen_core::LrSchedule::Cosine => "cosine",
                    _ => "constant",
                }),
            );
            advanced.insert("lrWarmupSteps".to_owned(), json!(engine.lr_warmup_steps));
            advanced.insert(
                "weightDecay".to_owned(),
                json!(round_f32(engine.weight_decay)),
            );
            advanced.insert("timestepType".to_owned(), json!(engine.timestep_type));
            advanced.insert("sampleEvery".to_owned(), json!(engine.sample_every));
            advanced.insert("sampleSteps".to_owned(), json!(engine.sample_steps));
            advanced.insert(
                "sampleGuidanceScale".to_owned(),
                json!(round_f32(engine.sample_guidance_scale)),
            );
            advanced.remove("sampleCount");
            advanced.insert("samplePrompts".to_owned(), json!([]));
            let mut bag = advanced
                .get(IRIS_OPTIONS_KEY)
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            bag.extend(translated);
            advanced.insert(IRIS_OPTIONS_KEY.to_owned(), Value::Object(bag));
            Ok(json!({
                "id": preset.id,
                "parentStage": preset.parent,
                "config": config,
            }))
        })
        .collect()
}
