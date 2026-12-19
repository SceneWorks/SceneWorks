//! Backend-neutral Iris-3B depth and restoration training preflight, sidecar checks, and
//! dataset reports shared between `sceneworks-rust-api` and `sceneworks-worker`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::{TrainingConfig, TrainingItem, TrainingRequest, WeightsSource};
use gen_core_iris::downstream::{TaskExport, EMPTY_PROMPT_FILE};
use gen_core_iris::restoration::RestorationResources;
use gen_core_iris::restoration_train::{
    self as restore_train, TrainingResource, TRAINING_RESOURCES,
};
use gen_core_iris::train::depth as depth_train;
use gen_core_iris::{
    IrisConfig, IrisTask, BACKBONE_CONFIG_FILE, BACKBONE_WEIGHTS_FILE, UPSTREAM_WEIGHTS_REPO,
    UPSTREAM_WEIGHTS_REVISION,
};
use serde_json::{json, Map, Value};

use crate::builtin_manifests::builtin_model_entry;
use crate::hf_snapshot::huggingface_pinned_snapshot_dir;
use crate::training::iris::depth::{
    depth_init, DEPTH_INIT_PARENT, ITEM_DEPTH_KEY as SW_ITEM_DEPTH_KEY,
};
use crate::training::iris::restore::{
    ITEM_DEGRADED_KEY as SW_ITEM_DEGRADED_KEY, RESTORE_TRAINING_RESOURCE_MODELS,
};
use crate::training::iris::IrisObjective;

const DEPTH_SUBDIR: &str = "depth";
const RESTORE_SUBDIR: &str = "upscaler";
const EXPORT_FILES: [&str; 3] = [
    BACKBONE_CONFIG_FILE,
    BACKBONE_WEIGHTS_FILE,
    EMPTY_PROMPT_FILE,
];

/// The objective of a downstream-task Iris plan (depth / restoration), `None` for generation and
/// every other kernel.
pub fn task_objective(kernel: &str, base_model: &str) -> Option<IrisObjective> {
    if !crate::training::iris::is_iris_training_kernel(kernel) {
        return None;
    }
    match IrisObjective::from_base_model(base_model)? {
        IrisObjective::Generation => None,
        objective => Some(objective),
    }
}

fn pinned_snapshot(data_dir: &Path, repo: &str, revision: &str) -> Option<PathBuf> {
    huggingface_pinned_snapshot_dir(data_dir, repo, revision)
}

fn installed_export(data_dir: &Path, subdir: &str) -> Option<PathBuf> {
    let dir =
        pinned_snapshot(data_dir, UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION)?.join(subdir);
    EXPORT_FILES
        .iter()
        .all(|file| dir.join(file).is_file())
        .then_some(dir)
}

pub fn iris_depth_parent_export_dir(data_dir: &Path) -> Option<PathBuf> {
    installed_export(data_dir, DEPTH_SUBDIR)
}

fn installed_backbone(data_dir: &Path) -> Option<PathBuf> {
    let dir = pinned_snapshot(data_dir, UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION)?;
    [BACKBONE_CONFIG_FILE, BACKBONE_WEIGHTS_FILE]
        .iter()
        .all(|file| dir.join(file).is_file())
        .then_some(dir)
}

pub fn installed_generation_text_encoder(data_dir: &Path) -> Option<PathBuf> {
    let entry = builtin_model_entry("iris_3b")?;
    let download = entry
        .get("downloads")?
        .as_array()?
        .iter()
        .find(|download| {
            download.get("componentId").and_then(Value::as_str)
                == Some(gen_core_iris::TEXT_ENCODER_COMPONENT)
        })?;
    let snapshot = pinned_snapshot(
        data_dir,
        download.get("repo")?.as_str()?,
        download.get("revision")?.as_str()?,
    )?;
    let files = download.get("files")?.as_array()?;
    files
        .iter()
        .filter_map(Value::as_str)
        .all(|pattern| snapshot_has(&snapshot, pattern))
        .then_some(snapshot)
}

fn snapshot_has(snapshot: &Path, pattern: &str) -> bool {
    let Some((prefix, suffix)) = pattern.split_once('*') else {
        return snapshot.join(pattern).is_file();
    };
    let (dir, prefix) = match prefix.rsplit_once('/') {
        Some((dir, prefix)) => (snapshot.join(dir), prefix),
        None => (snapshot.to_path_buf(), prefix),
    };
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.filter_map(Result::ok).any(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.len() >= prefix.len() + suffix.len()
                && name.starts_with(prefix)
                && name.ends_with(suffix)
                && entry.path().is_file()
        })
    })
}

pub fn restore_training_resources() -> Vec<TrainingResource> {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(resources) = TEST_TRAINING_RESOURCES.lock().unwrap().clone() {
        return resources;
    }
    TRAINING_RESOURCES.to_vec()
}

#[cfg(any(test, feature = "test-support"))]
pub static TEST_TRAINING_RESOURCES: std::sync::Mutex<Option<Vec<TrainingResource>>> =
    std::sync::Mutex::new(None);

fn installed_resource(data_dir: &Path, resource: &TrainingResource) -> Option<PathBuf> {
    let path = pinned_snapshot(data_dir, resource.repo, resource.revision)?.join(resource.file);
    path.is_file().then_some(path)
}

pub fn catalog_id_for(component: &str) -> &'static str {
    RESTORE_TRAINING_RESOURCE_MODELS
        .iter()
        .find(|(_, candidate)| *candidate == component)
        .map(|(model, _)| *model)
        .unwrap_or("iris_restore_train_resources")
}

#[cfg_attr(not(any(test, feature = "test-support")), allow(dead_code))]
pub fn sw_config_to_engine(
    config: &crate::training::TrainingConfig,
    objective: IrisObjective,
) -> TrainingConfig {
    let options = crate::resolved_options::TrainingExecutionOptions::for_config(
        config,
        crate::training::iris::IRIS_TRAINING_KERNEL,
        objective.base_model(),
    )
    .expect("Iris task config is validated before native mapping");
    let common = &options.common;
    TrainingConfig {
        rank: config.rank,
        alpha: crate::training::training_alpha_f32(&config.alpha)
            .expect("training target preflight validates alpha before native mapping"),
        learning_rate: config.learning_rate.as_f64().unwrap_or(1e-5) as f32,
        steps: config.steps,
        batch_size: config.batch_size,
        gradient_accumulation: config.gradient_accumulation,
        resolution: config.resolution,
        save_every: config.save_every,
        seed: config.seed.max(0) as u64,
        optimizer: config.optimizer.clone(),
        weight_decay: common.weight_decay,
        lr_scheduler: gen_core::LrSchedule::parse(&common.lr_scheduler),
        lr_warmup_steps: common.lr_warmup_steps,
        network_type: gen_core::NetworkType::parse(&common.network_type),
        full_finetune: common.full_finetune,
        loss_type: common.loss_type.clone(),
        sample_every: common.sample_every,
        ..TrainingConfig::default()
    }
}

pub fn restore_init_is_parent(config: &crate::training::TrainingConfig) -> bool {
    crate::resolved_options::TrainingExecutionOptions::for_config(
        config,
        crate::training::iris::IRIS_TRAINING_KERNEL,
        IrisObjective::Restoration.base_model(),
    )
    .ok()
    .and_then(|options| options.iris.restore_init.map(|value| value.value))
    .as_deref()
        == Some("parent")
}

pub fn shape_task_config_resolved(
    config: TrainingConfig,
    objective: IrisObjective,
    wire: &crate::resolved_options::ValidatedModelOptionsWire,
) -> TrainingConfig {
    shape_task_config_with_bag(config, objective, wire.for_iris_task(objective))
}

#[cfg(any(test, feature = "test-support"))]
pub fn shape_task_config(config: TrainingConfig, objective: IrisObjective) -> TrainingConfig {
    let key = objective.options_key();
    let bag = config
        .model_options
        .get(key)
        .cloned()
        .filter(Value::is_object)
        .unwrap_or_else(|| Value::Object(Map::new()));
    shape_task_config_with_bag(config, objective, Map::from_iter([(key.to_owned(), bag)]))
}

pub fn shape_task_config_with_bag(
    mut config: TrainingConfig,
    objective: IrisObjective,
    model_options: Map<String, Value>,
) -> TrainingConfig {
    config.model_options = model_options;
    config.sample_prompts.clear();
    config.trigger_word = None;
    config.control_type = None;
    if objective == IrisObjective::Depth {
        config.lora_target_modules.clear();
        config.loss_type = "l1".to_owned();
    }
    config
}

fn resolve_under(root: &Path, relative: &str, label: &str) -> Result<PathBuf, String> {
    if crate::safe_path::relative_normal_components(relative).is_err() {
        return Err(format!(
            "{label} {relative:?} is not a dataset-relative path."
        ));
    }
    crate::safe_path::resolve_local_file(root, relative)
        .map_err(|error| format!("{label} {relative:?} is not a confined dataset file: {error}"))
}

pub fn task_item(
    objective: IrisObjective,
    dataset_root: &Path,
    image_path: PathBuf,
    extra: &crate::contracts::ExtraFields,
) -> Result<TrainingItem, String> {
    let mut item = TrainingItem::captioned(image_path, String::new());
    match objective {
        IrisObjective::Depth => {
            let depth = extra
                .get(SW_ITEM_DEPTH_KEY)
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    format!(
                        "dataset item {} has no depth target",
                        item.image_path.display()
                    )
                })?;
            let mut engine = Map::new();
            let path = depth
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            engine.insert(
                "path".to_owned(),
                json!(resolve_under(dataset_root, path, "Depth map")?),
            );
            if let Some(mask) = depth.get("maskPath").and_then(Value::as_str) {
                engine.insert(
                    "mask_path".to_owned(),
                    json!(resolve_under(dataset_root, mask, "Depth mask")?),
                );
            }
            for (from, to) in [
                ("scale", "scale"),
                ("minDepth", "min_depth"),
                ("maxDepth", "max_depth"),
            ] {
                if let Some(number) = depth.get(from).filter(|value| value.is_number()) {
                    engine.insert(to.to_owned(), number.clone());
                }
            }
            item.model_options.insert(
                depth_train::ITEM_DEPTH_KEY.to_owned(),
                Value::Object(engine),
            );
        }
        IrisObjective::Restoration => {
            if let Some(degraded) = extra.get(SW_ITEM_DEGRADED_KEY).and_then(Value::as_str) {
                item.model_options.insert(
                    restore_train::ITEM_DEGRADED_KEY.to_owned(),
                    json!(resolve_under(dataset_root, degraded, "Degraded image")?),
                );
            }
        }
        IrisObjective::Generation => {}
    }
    Ok(item)
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskLoadInputs {
    pub weights: PathBuf,
    pub components: BTreeMap<String, WeightsSource>,
}

/// A typed install refusal of an Iris training run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrisInstallRefusal {
    pub kind: &'static str,
    pub message: String,
}

impl IrisInstallRefusal {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

pub fn iris_generation_backbone_dir(data_dir: &Path) -> Option<PathBuf> {
    installed_backbone(data_dir)
}

/// The current depth task's alternative initialization is admitted by this same probe in the
/// catalog and at training submission. Its resources are not the depth export alone.
pub fn iris_depth_parent_install_refusal(data_dir: &Path) -> Option<IrisInstallRefusal> {
    if installed_backbone(data_dir).is_none() {
        return Some(IrisInstallRefusal::new(
            "missing_backbone",
            "A depth run from the generation backbone (depthInit: parent) needs \"Iris \
             3B\" (the generation install) — install it in Models.",
        ));
    }
    if installed_export(data_dir, DEPTH_SUBDIR).is_none()
        && installed_generation_text_encoder(data_dir).is_none()
    {
        return Some(IrisInstallRefusal::new(
            "missing_text_encoder",
            "A depth run from the generation backbone needs the empty-prompt \
             conditioning: install \"Iris 3B Depth\" (its empty_prompt.safetensors) or \
             the Iris 3B text encoder.",
        ));
    }
    None
}

pub fn iris_training_install_refusal(
    data_dir: &Path,
    objective: IrisObjective,
    config: &crate::training::TrainingConfig,
) -> Option<IrisInstallRefusal> {
    match objective {
        IrisObjective::Generation => {
            if installed_backbone(data_dir).is_none() {
                return Some(IrisInstallRefusal::new(
                    "missing_backbone",
                    format!(
                        "Iris 3B is not installed: training needs its generation backbone \
                         (config.yaml + model.safetensors of {UPSTREAM_WEIGHTS_REPO} at \
                         {UPSTREAM_WEIGHTS_REVISION}) — install \"Iris 3B\" in Models. A depth or \
                         restoration install does not provide it."
                    ),
                ));
            }
            installed_generation_text_encoder(data_dir)
                .is_none()
                .then(|| {
                    IrisInstallRefusal::new(
                        "missing_text_encoder",
                        "Iris 3B training encodes its captions with the Qwen3-VL text encoder, which \
                         is not installed — repair \"Iris 3B\" in Models (its text encoder \
                         co-requisite). Nothing is downloaded during training.",
                    )
                })
        }
        IrisObjective::Depth => {
            let parent = depth_init(config).ok() == Some(DEPTH_INIT_PARENT);
            if parent {
                iris_depth_parent_install_refusal(data_dir)
            } else {
                installed_export(data_dir, DEPTH_SUBDIR).is_none().then(|| {
                    IrisInstallRefusal::new(
                        "missing_export",
                        "Iris 3B Depth is not installed. Install \"Iris 3B Depth\" in Models — a \
                         depth run fine-tunes its depth/ export (or choose depthInit: parent to \
                         start from the generation backbone).",
                    )
                })
            }
        }
        IrisObjective::Restoration => {
            if installed_export(data_dir, RESTORE_SUBDIR).is_none() {
                return Some(IrisInstallRefusal::new(
                    "missing_export",
                    "Iris 3B Restoration is not installed. Install \"Iris 3B Restoration\" in \
                     Models — a restoration run fine-tunes its upscaler/ export.",
                ));
            }
            let missing: Vec<String> = restore_training_resources()
                .iter()
                .filter(|resource| installed_resource(data_dir, resource).is_none())
                .map(|resource| {
                    format!("{} ({})", catalog_id_for(resource.component), resource.name)
                })
                .collect();
            if !missing.is_empty() {
                return Some(IrisInstallRefusal::new(
                    "missing_training_resources",
                    format!(
                        "Restoration training needs its training-only resources installed in \
                         Models: {}. They are never used for restoration itself.",
                        missing.join(", ")
                    ),
                ));
            }
            let parent = restore_init_is_parent(config);
            (parent && installed_backbone(data_dir).is_none()).then(|| {
                IrisInstallRefusal::new(
                    "missing_backbone",
                    "init: parent starts the restorer from the generation backbone — install \
                     \"Iris 3B\" in Models.",
                )
            })
        }
    }
}

pub fn iris_task_training_unavailable(
    data_dir: &Path,
    objective: IrisObjective,
    config: &crate::training::TrainingConfig,
) -> Option<String> {
    iris_training_install_refusal(data_dir, objective, config).map(|refusal| refusal.message)
}

pub fn trained_task_export_dir(
    data_dir: &Path,
    model_id: &str,
    task: IrisTask,
) -> Result<PathBuf, String> {
    let label = match task {
        IrisTask::Depth => "depth",
        _ => "restoration",
    };
    if !crate::image_restoration::is_plain_model_id(model_id) {
        return Err(format!(
            "{model_id:?} is not a trained Iris {label} model id"
        ));
    }
    let run = data_dir.join("models").join("finetunes").join(model_id);
    let run = std::fs::canonicalize(&run).map_err(|_| {
        format!(
            "the trained {label} model {model_id} is not installed (its training output is \
             missing) — pick another model or retrain it"
        )
    })?;
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&run)
        .map_err(|error| format!("read {}: {error}", run.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir() && EXPORT_FILES.iter().all(|file| path.join(file).is_file()))
        .collect();
    candidates.sort();
    let mut last_error = None;
    for dir in candidates {
        let Ok(canonical) = std::fs::canonicalize(&dir) else {
            continue;
        };
        if !canonical.starts_with(&run) {
            continue;
        }
        let checked = match task {
            IrisTask::Depth => {
                TaskExport::from_dir(&canonical, IrisTask::Depth, depth_train::DEPTH_TRAINER_ID)
                    .map(drop)
            }
            _ => RestorationResources::from_dir(&canonical, restore_train::TRAINER_ID).map(drop),
        };
        match checked {
            Ok(()) => return Ok(canonical),
            Err(error) => last_error = Some(error.to_string()),
        }
    }
    Err(match last_error {
        Some(error) => {
            format!("the trained model {model_id} is not an Iris {label} export: {error}")
        }
        None => format!(
            "the trained {label} model {model_id} has no complete export (config.yaml, \
             model.safetensors, empty_prompt.safetensors)"
        ),
    })
}

pub fn check_depth_sidecar(path: &Path, image: &Path) -> Result<(usize, usize), String> {
    let plane = depth_train::read_plane(path).map_err(|error| error.to_string())?;
    let (width, height) = image::image_dimensions(image)
        .map_err(|error| format!("the item's image is not readable: {error}"))?;
    if (plane.width, plane.height) != (width as usize, height as usize) {
        return Err(format!(
            "the plane is {}×{} but the item's image is {width}×{height} — RGB, depth and mask must \
             be aligned pixel for pixel",
            plane.width, plane.height
        ));
    }
    Ok((plane.width, plane.height))
}

pub fn check_degraded_sidecar(path: &Path, image: &Path) -> Result<u32, String> {
    let (lw, lh) = image::image_dimensions(path)
        .map_err(|error| format!("the degraded image is not readable: {error}"))?;
    let (w, h) = image::image_dimensions(image)
        .map_err(|error| format!("the item's image is not readable: {error}"))?;
    if lw == 0 || lh == 0 || w % lw != 0 || h % lh != 0 || w / lw != h / lh {
        return Err(format!(
            "the clean image ({w}×{h}) and the degraded image ({lw}×{lh}) are not an aligned \
             integer-scale pair"
        ));
    }
    Ok(w / lw)
}

pub fn check_restore_degradation(degradation: &Value, crop: u32) -> Result<(), String> {
    let config = restore_train::parse_degradation(Some(degradation)).map_err(|e| e.to_string())?;
    config.check_crop(crop as usize).map_err(|e| e.to_string())
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetCheckItem {
    pub item_id: String,
    pub display_name: String,
    pub status: &'static str,
    pub reason: Option<String>,
}

pub fn iris_task_dataset_report(
    data_dir: &Path,
    objective: IrisObjective,
    config: &crate::training::TrainingConfig,
    dataset: &crate::training::TrainingDataset,
    dataset_root: &Path,
) -> Value {
    let engine_config = sw_config_to_engine(config, objective);
    let model_options = crate::resolved_options::TrainingExecutionOptions::for_config(
        config,
        crate::training::iris::IRIS_TRAINING_KERNEL,
        objective.base_model(),
    )
    .map(|options| options.model_options_wire.for_iris_task(objective))
    .unwrap_or_else(|_| Map::from_iter([(objective.options_key().to_owned(), json!({}))]));
    let engine_config = shape_task_config_with_bag(engine_config, objective, model_options);
    let mut items = Vec::with_capacity(dataset.items.len());
    let mut engine_items = Vec::with_capacity(dataset.items.len());
    for item in &dataset.items {
        match resolve_under(dataset_root, &item.path, "image")
            .and_then(|image| task_item(objective, dataset_root, image, &item.extra))
        {
            Ok(engine_item) => engine_items.push(Some(engine_item)),
            Err(reason) => {
                items.push(DatasetCheckItem {
                    item_id: item.id.clone(),
                    display_name: item.display_name.clone(),
                    status: "error",
                    reason: Some(reason),
                });
                engine_items.push(None);
            }
        }
    }
    let request = TrainingRequest {
        items: engine_items.iter().flatten().cloned().collect(),
        config: engine_config,
        output_dir: PathBuf::new(),
        file_name: "check.safetensors".to_owned(),
        trigger_words: Vec::new(),
        cancel: gen_core::CancelFlag::new(),
    };
    let mut policy = Value::Null;
    let mut config_error: Option<String> = None;
    match objective {
        IrisObjective::Depth => {
            let model_config = installed_export(data_dir, DEPTH_SUBDIR)
                .and_then(|dir| {
                    TaskExport::from_dir(&dir, IrisTask::Depth, depth_train::DEPTH_TRAINER_ID).ok()
                })
                .map(|export| export.config)
                .or_else(|| {
                    installed_backbone(data_dir)
                        .and_then(|dir| {
                            std::fs::read_to_string(dir.join(BACKBONE_CONFIG_FILE)).ok()
                        })
                        .and_then(|text| IrisConfig::parse(&text).ok())
                });
            match model_config
                .ok_or_else(|| {
                    "Install Iris 3B Depth (or Iris 3B) to check a depth dataset.".to_owned()
                })
                .and_then(|model| {
                    depth_train::DepthTrainPlan::resolve(&request, &model)
                        .map_err(|error| error.to_string())
                }) {
                Ok(plan) => {
                    policy = json!(match plan.invalid {
                        depth_train::InvalidPolicy::Reject => "reject",
                        depth_train::InvalidPolicy::Skip => "skip",
                    });
                    let mut engine = request.items.iter();
                    for (index, slot) in engine_items.iter().enumerate() {
                        let Some(_) = slot else { continue };
                        let engine_item = engine.next().expect("one engine item per slot");
                        let source = &dataset.items[index];
                        let (status, reason) = match depth_train::load_depth_sample(engine_item)
                            .map_err(|error| error.to_string())
                            .and_then(|sample| {
                                depth_train::covered_size(
                                    sample.height,
                                    sample.width,
                                    &plan.augment,
                                )
                                .map_err(|error| error.to_string())?;
                                Ok(sample)
                            }) {
                            Err(reason) => ("error", Some(reason)),
                            Ok(sample) => match depth_train::invalid_reason(
                                &sample,
                                &plan.loss,
                                plan.min_valid_pixels,
                            ) {
                                None => ("ok", None),
                                Some(reason) => ("invalid", Some(reason)),
                            },
                        };
                        items.push(DatasetCheckItem {
                            item_id: source.id.clone(),
                            display_name: source.display_name.clone(),
                            status,
                            reason,
                        });
                    }
                }
                Err(error) => config_error = Some(error),
            }
        }
        IrisObjective::Restoration => {
            match installed_export(data_dir, RESTORE_SUBDIR)
                .ok_or_else(|| {
                    "Install Iris 3B Restoration to check a restoration dataset.".to_owned()
                })
                .and_then(|dir| {
                    RestorationResources::from_dir(&dir, restore_train::TRAINER_ID)
                        .map_err(|error| error.to_string())
                })
                .and_then(|export| {
                    let has_parent = restore_init_is_parent(config);
                    restore_train::RestoreTrainPlan::resolve(&request, &export, &[], has_parent)
                        .map_err(|error| error.to_string())
                }) {
                Ok(plan) => {
                    policy = json!(match plan.source {
                        restore_train::PairSource::Paired { .. } => "pairs",
                        restore_train::PairSource::Synthetic(_) => "synthetic",
                    });
                    let mut engine = request.items.iter();
                    for (index, slot) in engine_items.iter().enumerate() {
                        let Some(_) = slot else { continue };
                        let engine_item = engine.next().expect("one engine item per slot");
                        let source = &dataset.items[index];
                        let (status, reason) =
                            match restore_train::validate_item(engine_item, &plan) {
                                Ok(()) => ("ok", None),
                                Err(error) => ("error", Some(error.to_string())),
                            };
                        items.push(DatasetCheckItem {
                            item_id: source.id.clone(),
                            display_name: source.display_name.clone(),
                            status,
                            reason,
                        });
                    }
                }
                Err(error) => config_error = Some(error),
            }
        }
        IrisObjective::Generation => {}
    }
    let count = |status: &str| items.iter().filter(|item| item.status == status).count();
    let (ok, invalid, errors) = (count("ok"), count("invalid"), count("error"));
    let trainable = match policy.as_str() {
        Some("skip") => errors == 0 && ok > 0,
        _ => config_error.is_none() && errors == 0 && invalid == 0 && ok > 0,
    };
    json!({
        "objective": objective.task(),
        "policy": policy,
        "configError": config_error,
        "ok": ok,
        "invalid": invalid,
        "errors": errors,
        "trainable": trainable && config_error.is_none(),
        "items": items,
    })
}
