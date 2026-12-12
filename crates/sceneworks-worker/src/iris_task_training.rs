//! Worker seams of Iris-3B DEPTH (S9 sc-25687) and RESTORATION (S10 sc-25688) training (epic
//! sc-25678).
//!
//! Both run through the generic native training executor (`training_jobs`) on the `iris_train`
//! kernel, exactly like the generation trainer; this module carries what that executor cannot know:
//!
//! * the **request shape** — a task item is an RGB image plus its sidecar(s), resolved under the
//!   dataset root into the engine's per-item `model_options` (`depth` / `degraded_image`); the
//!   engine options bag is the ONLY `model_options` key (both trainers refuse any other); captions
//!   are not read (the tasks run on the empty prompt / no prompt);
//! * the **load inputs** — the task export the run fine-tunes (cache-only, pinned), the empty-prompt
//!   source of a depth run from the generation backbone (the installed depth export's
//!   `empty_prompt.safetensors`, else the generation install's text encoder, encoded once), and the
//!   three pinned TRAINING-ONLY resources of a restoration run, each integrity-checked
//!   (`verify_resource`: size + sha256) before anything loads — nothing downloads at training time;
//! * the **pre-launch views** the API serves: install availability, sidecar format/alignment checks
//!   and a per-item dataset report under the run's invalid-example policy — all through the engine's
//!   own readers (`gen_core_iris::train::depth`, `gen_core_iris::restoration_train`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[cfg(test)]
use gen_core::TrainingConfig;
use gen_core::WeightsSource;
use gen_core_iris::downstream::EMPTY_PROMPT_FILE;
#[cfg(test)]
use gen_core_iris::restoration_train::TRAINING_RESOURCES;
use gen_core_iris::restoration_train::{self as restore_train, TrainingResource};
use gen_core_iris::train::depth as depth_train;
#[cfg(test)]
use gen_core_iris::{IrisTask, UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION};
use sceneworks_core::training::iris::depth::{depth_init, DEPTH_INIT_PARENT};
#[cfg(test)]
use sceneworks_core::training::iris::restore::RESTORE_TRAINING_RESOURCE_MODELS;
use sceneworks_core::training::iris::IrisObjective;
use serde_json::Value;
#[cfg(test)]
use serde_json::{json, Map};

#[cfg(all(test, native_lane))]
pub(crate) use sceneworks_core::iris_task_training::TEST_TRAINING_RESOURCES;
pub(crate) use sceneworks_core::iris_task_training::{
    catalog_id_for, installed_generation_text_encoder, restore_init_is_parent,
    restore_training_resources,
};
pub use sceneworks_core::iris_task_training::{
    check_degraded_sidecar, check_depth_sidecar, check_restore_degradation,
    iris_generation_backbone_dir, iris_task_dataset_report, iris_task_training_unavailable,
    iris_training_install_refusal, task_objective, IrisInstallRefusal, TaskLoadInputs,
};
#[cfg(native_lane)]
pub(crate) use sceneworks_core::iris_task_training::{
    iris_depth_parent_export_dir, shape_task_config_resolved,
};
#[cfg(test)]
pub(crate) use sceneworks_core::iris_task_training::{shape_task_config, sw_config_to_engine};
#[cfg(any(native_lane, test))]
pub(crate) use sceneworks_core::iris_task_training::{task_item, trained_task_export_dir};

const DEPTH_SUBDIR: &str = "depth";
const RESTORE_SUBDIR: &str = "upscaler";
const EXPORT_FILES: [&str; 3] = [
    gen_core_iris::BACKBONE_CONFIG_FILE,
    gen_core_iris::BACKBONE_WEIGHTS_FILE,
    EMPTY_PROMPT_FILE,
];

fn pinned_snapshot(data_dir: &Path, repo: &str, revision: &str) -> Option<PathBuf> {
    crate::model_jobs::huggingface_pinned_snapshot_dir(data_dir, repo, revision)
}

fn installed_export(data_dir: &Path, subdir: &str) -> Option<PathBuf> {
    let dir = pinned_snapshot(
        data_dir,
        gen_core_iris::UPSTREAM_WEIGHTS_REPO,
        gen_core_iris::UPSTREAM_WEIGHTS_REVISION,
    )?
    .join(subdir);
    EXPORT_FILES
        .iter()
        .all(|file| dir.join(file).is_file())
        .then_some(dir)
}

fn installed_backbone(data_dir: &Path) -> Option<PathBuf> {
    iris_generation_backbone_dir(data_dir)
}

fn installed_resource(data_dir: &Path, resource: &TrainingResource) -> Option<PathBuf> {
    let path = pinned_snapshot(data_dir, resource.repo, resource.revision)?.join(resource.file);
    path.is_file().then_some(path)
}

/// Resolve (and integrity-check) what a task trainer loads. Blocking: a restoration run hashes the
/// three training resources against their pins.
#[cfg(test)]
pub(crate) fn task_load_inputs(
    settings: &crate::Settings,
    objective: IrisObjective,
    config: &sceneworks_core::training::TrainingConfig,
) -> Result<TaskLoadInputs, String> {
    task_load_inputs_bound(settings, objective, config, None)
}

fn bound_depth_parent_conditioning(paths: &Value) -> Result<(String, WeightsSource), String> {
    let path = paths
        .get("iris_depth_parent")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or("portable Iris depth parent conditioning is not bound")?;
    if path.join(EMPTY_PROMPT_FILE).is_file() {
        Ok((
            depth_train::EMPTY_PROMPT_COMPONENT.to_owned(),
            WeightsSource::File(path.join(EMPTY_PROMPT_FILE)),
        ))
    } else if path.join("config.json").is_file() {
        Ok((
            gen_core_iris::TEXT_ENCODER_COMPONENT.to_owned(),
            WeightsSource::Dir(path),
        ))
    } else {
        Err("portable Iris depth parent conditioning has no recognized frozen source".to_owned())
    }
}

pub(crate) fn task_load_inputs_bound(
    settings: &crate::Settings,
    objective: IrisObjective,
    config: &sceneworks_core::training::TrainingConfig,
    bound_aux_paths: Option<&Value>,
) -> Result<TaskLoadInputs, String> {
    let data_dir = &settings.data_dir;
    if let Some(refusal) = iris_task_training_unavailable(data_dir, objective, config) {
        return Err(refusal);
    }
    let mut components = BTreeMap::new();
    let weights = match objective {
        IrisObjective::Generation => return Err("not a task objective".to_owned()),
        IrisObjective::Depth => {
            if depth_init(config).ok() == Some(DEPTH_INIT_PARENT) {
                let backbone = installed_backbone(data_dir).expect("checked above");
                if let Some(paths) = bound_aux_paths {
                    let (component_id, source) = bound_depth_parent_conditioning(paths)?;
                    components.insert(component_id, source);
                } else {
                    match installed_export(data_dir, DEPTH_SUBDIR) {
                        // Prefer the shipped conditioning: no text encoder at all.
                        Some(export) => {
                            components.insert(
                                depth_train::EMPTY_PROMPT_COMPONENT.to_owned(),
                                WeightsSource::File(export.join(EMPTY_PROMPT_FILE)),
                            );
                        }
                        // Else encode `""` once with the generation install's text encoder.
                        None => {
                            let encoder =
                                installed_generation_text_encoder(data_dir).expect("checked above");
                            components.insert(
                                gen_core_iris::TEXT_ENCODER_COMPONENT.to_owned(),
                                WeightsSource::Dir(encoder),
                            );
                        }
                    }
                }
                backbone
            } else {
                installed_export(data_dir, DEPTH_SUBDIR).expect("checked above")
            }
        }
        IrisObjective::Restoration => {
            for resource in restore_training_resources().iter() {
                let path = installed_resource(data_dir, resource).expect("checked above");
                restore_train::verify_resource(&path, resource).map_err(|error| {
                    format!(
                        "{error}. Delete and re-install \"{}\" in Models.",
                        catalog_id_for(resource.component)
                    )
                })?;
                components.insert(resource.component.to_owned(), WeightsSource::File(path));
            }
            let parent = restore_init_is_parent(config);
            if parent {
                components.insert(
                    restore_train::PARENT_COMPONENT.to_owned(),
                    WeightsSource::Dir(installed_backbone(data_dir).expect("checked above")),
                );
            }
            installed_export(data_dir, RESTORE_SUBDIR).expect("checked above")
        }
    };
    Ok(TaskLoadInputs {
        weights,
        components,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_depth_parent_conditioning_selects_only_its_bound_directory() {
        let temp = tempfile::tempdir().unwrap();
        let export = temp.path().join("depth");
        let encoder = temp.path().join("encoder");
        std::fs::create_dir_all(&export).unwrap();
        std::fs::create_dir_all(&encoder).unwrap();
        std::fs::write(export.join(EMPTY_PROMPT_FILE), b"states").unwrap();
        std::fs::write(encoder.join("config.json"), b"{}").unwrap();
        let (id, source) =
            bound_depth_parent_conditioning(&json!({"iris_depth_parent":export})).unwrap();
        assert_eq!(id, depth_train::EMPTY_PROMPT_COMPONENT);
        assert!(matches!(source, WeightsSource::File(_)));
        let (id, source) =
            bound_depth_parent_conditioning(&json!({"iris_depth_parent":encoder})).unwrap();
        assert_eq!(id, gen_core_iris::TEXT_ENCODER_COMPONENT);
        assert!(matches!(source, WeightsSource::Dir(_)));
        assert!(bound_depth_parent_conditioning(&json!({})).is_err());
    }

    fn write_npy(path: &Path, h: usize, w: usize, f: impl Fn(usize, usize) -> f32) {
        let mut header =
            format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({h}, {w}), }}")
                .into_bytes();
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(b' ');
        }
        header.push(b'\n');
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&header);
        for y in 0..h {
            for x in 0..w {
                bytes.extend_from_slice(&f(y, x).to_le_bytes());
            }
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn sidecars_are_checked_by_the_engine_readers_for_format_and_alignment() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("rgb.png");
        image::RgbImage::new(32, 16).save(&image).unwrap();
        // .npy at the image size: aligned.
        let npy = dir.path().join("d.npy");
        write_npy(&npy, 16, 32, |y, _| 1.0 + y as f32);
        assert_eq!(check_depth_sidecar(&npy, &image).unwrap(), (32, 16));
        // 16-bit grayscale PNG: aligned.
        let png16 = dir.path().join("d16.png");
        image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_pixel(32, 16, image::Luma([1000]))
            .save(&png16)
            .unwrap();
        check_depth_sidecar(&png16, &image).unwrap();
        // 8-bit mask PNG.
        let mask = dir.path().join("m.png");
        image::GrayImage::from_pixel(32, 16, image::Luma([255]))
            .save(&mask)
            .unwrap();
        check_depth_sidecar(&mask, &image).unwrap();
        // Misaligned and colour planes are refused.
        let small = dir.path().join("small.npy");
        write_npy(&small, 8, 16, |_, _| 1.0);
        assert!(check_depth_sidecar(&small, &image)
            .unwrap_err()
            .contains("aligned pixel for pixel"));
        let rgb_plane = dir.path().join("rgb_plane.png");
        image::RgbImage::new(32, 16).save(&rgb_plane).unwrap();
        assert!(check_depth_sidecar(&rgb_plane, &image).is_err());

        // A ×4 aligned pair, and a misaligned one.
        let lq = dir.path().join("lq.png");
        image::RgbImage::new(8, 4).save(&lq).unwrap();
        assert_eq!(check_degraded_sidecar(&lq, &image).unwrap(), 4);
        let skewed = dir.path().join("skewed.png");
        image::RgbImage::new(8, 8).save(&skewed).unwrap();
        assert!(check_degraded_sidecar(&skewed, &image).is_err());
    }

    #[test]
    fn task_items_resolve_sidecars_under_the_dataset_root_into_the_engine_shape() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("sidecars")).unwrap();
        for file in [
            "sidecars/a.depth.npy",
            "sidecars/a.mask.png",
            "sidecars/a.degraded.png",
        ] {
            std::fs::write(root.path().join(file), b"x").unwrap();
        }
        let image = root.path().join("images/a.png");
        let extra: sceneworks_core::contracts::ExtraFields = serde_json::from_value(json!({
            "irisDepth": {"path": "sidecars/a.depth.npy", "maskPath": "sidecars/a.mask.png",
                          "scale": 0.001, "maxDepth": 80.0},
            "irisDegradedImage": "sidecars/a.degraded.png",
            "captions": {"short": "ignored"}
        }))
        .unwrap();
        let item = task_item(IrisObjective::Depth, root.path(), image.clone(), &extra).unwrap();
        assert_eq!(item.caption, "");
        assert_eq!(item.model_options.len(), 1, "only the depth target travels");
        let depth = &item.model_options["depth"];
        assert_eq!(
            depth["path"],
            json!(root
                .path()
                .join("sidecars")
                .join("a.depth.npy")
                .canonicalize()
                .unwrap())
        );
        assert_eq!(
            depth["mask_path"],
            json!(root
                .path()
                .join("sidecars")
                .join("a.mask.png")
                .canonicalize()
                .unwrap())
        );
        assert_eq!(depth["scale"], json!(0.001));
        assert_eq!(depth["max_depth"], json!(80.0));
        assert!(depth.get("min_depth").is_none());

        let pair = task_item(
            IrisObjective::Restoration,
            root.path(),
            image.clone(),
            &extra,
        )
        .unwrap();
        assert_eq!(pair.model_options.len(), 1);
        assert_eq!(
            pair.model_options["degraded_image"],
            json!(root
                .path()
                .join("sidecars")
                .join("a.degraded.png")
                .canonicalize()
                .unwrap())
        );
        let clean = task_item(
            IrisObjective::Restoration,
            root.path(),
            image.clone(),
            &Default::default(),
        )
        .unwrap();
        assert!(
            clean.model_options.is_empty(),
            "a clean image degrades synthetically"
        );

        // A traversal or a missing file is refused.
        let escape: sceneworks_core::contracts::ExtraFields =
            serde_json::from_value(json!({"irisDepth": {"path": "../x.npy"}})).unwrap();
        assert!(task_item(IrisObjective::Depth, root.path(), image.clone(), &escape).is_err());
        let native_separator: sceneworks_core::contracts::ExtraFields =
            serde_json::from_value(json!({"irisDepth": {"path": "sidecars\\a.depth.npy"}}))
                .unwrap();
        assert!(task_item(
            IrisObjective::Depth,
            root.path(),
            image.clone(),
            &native_separator
        )
        .is_err());
        let gone: sceneworks_core::contracts::ExtraFields =
            serde_json::from_value(json!({"irisDepth": {"path": "sidecars/none.npy"}})).unwrap();
        assert!(task_item(IrisObjective::Depth, root.path(), image, &gone).is_err());
    }

    #[test]
    fn the_task_config_carries_only_its_options_bag() {
        let config = TrainingConfig {
            model_options: serde_json::from_value(json!({
                "iris": {"invalid_examples": "skip"},
                "networkType": "full",
                "sampleEvery": 64,
                "depthInit": "export"
            }))
            .unwrap(),
            sample_prompts: vec!["x".into()],
            ..TrainingConfig::default()
        };
        let shaped = shape_task_config(config, IrisObjective::Depth);
        assert_eq!(
            Value::Object(shaped.model_options.clone()),
            json!({"iris": {"invalid_examples": "skip"}})
        );
        assert!(shaped.sample_prompts.is_empty());
        assert_eq!(shaped.loss_type, "l1");

        let restore = TrainingConfig {
            model_options: serde_json::from_value(
                json!({"iris_restore": {"crop": "center"}, "x": 1}),
            )
            .unwrap(),
            ..TrainingConfig::default()
        };
        let shaped = shape_task_config(restore, IrisObjective::Restoration);
        assert_eq!(
            Value::Object(shaped.model_options),
            json!({"iris_restore": {"crop": "center"}})
        );
    }

    #[test]
    fn the_pinned_restoration_resources_are_the_engines_three() {
        let components: Vec<&str> = TRAINING_RESOURCES.iter().map(|r| r.component).collect();
        let catalog: Vec<&str> = RESTORE_TRAINING_RESOURCE_MODELS
            .iter()
            .map(|(_, component)| *component)
            .collect();
        assert_eq!(components, catalog);
    }

    const DEPTH_CONFIG: &str = include_str!("iris_restore/fixtures/depth_config.yaml");
    const UPSCALER_CONFIG: &str = include_str!("iris_restore/fixtures/upscaler_config.yaml");

    fn isolate() -> crate::test_env::EnvVars {
        crate::test_env::EnvVars::set(&[
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ])
    }

    fn stage_export_dir(dir: &Path, config: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.yaml"), config).unwrap();
        let task = if config == DEPTH_CONFIG {
            IrisTask::Depth
        } else {
            IrisTask::Restoration
        };
        let weights = crate::iris_test_weights::task_weights(task);
        for file in ["model.safetensors", "empty_prompt.safetensors"] {
            std::fs::write(dir.join(file), &weights).unwrap();
        }
    }

    fn pinned_export(data: &Path, subdir: &str) -> PathBuf {
        sceneworks_core::hf_home::huggingface_repo_cache_path(data, UPSTREAM_WEIGHTS_REPO)
            .unwrap()
            .join("snapshots")
            .join(UPSTREAM_WEIGHTS_REVISION)
            .join(subdir)
    }

    /// A trained model is selected by id and confined to its own run directory; its export must be
    /// the asked-for task (a restoration model is never a depth model), and an id is one component.
    #[test]
    fn trained_task_exports_resolve_by_id_with_their_task_checked() {
        let data = tempfile::tempdir().unwrap();
        let run = data.path().join("models/finetunes/finetune_depth1");
        stage_export_dir(&run.join("my_depth"), DEPTH_CONFIG);
        // The run's checkpoints and previews sit beside the export and are never candidates.
        std::fs::create_dir_all(run.join("my_depth.checkpoints/step_00000002")).unwrap();
        let found =
            trained_task_export_dir(data.path(), "finetune_depth1", IrisTask::Depth).unwrap();
        assert!(found.ends_with("my_depth"), "{}", found.display());
        let wrong = trained_task_export_dir(data.path(), "finetune_depth1", IrisTask::Restoration)
            .expect_err("a depth export is not a restoration model");
        assert!(wrong.contains("not an Iris restoration export"), "{wrong}");
        let restore_run = data.path().join("models/finetunes/finetune_restore1");
        stage_export_dir(&restore_run.join("r"), UPSCALER_CONFIG);
        trained_task_export_dir(data.path(), "finetune_restore1", IrisTask::Restoration).unwrap();
        assert!(trained_task_export_dir(data.path(), "../escape", IrisTask::Depth).is_err());
        assert_eq!(
            trained_task_export_dir(data.path(), "finetune_none", IrisTask::Depth).unwrap_err(),
            "the trained depth model finetune_none is not installed (its training output is \
             missing) — pick another model or retrain it"
        );
        std::fs::remove_file(run.join("my_depth/empty_prompt.safetensors")).unwrap();
        assert_eq!(
            trained_task_export_dir(data.path(), "finetune_depth1", IrisTask::Depth).unwrap_err(),
            "the trained depth model finetune_depth1 has no complete export (config.yaml, \
             model.safetensors, empty_prompt.safetensors)"
        );
    }

    fn depth_dataset(
        root: &Path,
        items: &[(&str, Value)],
    ) -> sceneworks_core::training::TrainingDataset {
        let entries: Vec<Value> = items
            .iter()
            .map(|(id, depth)| {
                json!({
                    "id": id, "path": format!("images/{id}.png"), "displayName": id,
                    "caption": {"text": "", "source": "manual", "triggerWords": []},
                    "addedAt": "2026-10-11T00:00:00Z", "irisDepth": depth
                })
            })
            .collect();
        let _ = root;
        serde_json::from_value(json!({
            "schemaVersion": 1, "id": "ds", "version": 1, "projectId": "p", "name": "ds",
            "modality": "image", "status": "ready", "createdAt": "2026-10-11T00:00:00Z",
            "updatedAt": "2026-10-11T00:00:00Z", "items": entries
        }))
        .unwrap()
    }

    /// The pre-launch depth report runs the trainer's own per-item pass: an aligned ramp is ok, a
    /// constant plane (no relative normalization) is INVALID — what the run's explicit policy decides
    /// — and a misaligned map is an ERROR either way; a validity mask removes pixels from the count.
    #[test]
    fn the_depth_dataset_report_applies_the_invalid_example_policy() {
        let _env = isolate();
        let data = tempfile::tempdir().unwrap();
        stage_export_dir(&pinned_export(data.path(), "depth"), DEPTH_CONFIG);
        let root = data.path().join("ds");
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::create_dir_all(root.join("sidecars")).unwrap();
        for id in ["ramp", "flat", "skewed", "masked", "void", "unmasked"] {
            image::RgbImage::new(64, 48)
                .save(root.join(format!("images/{id}.png")))
                .unwrap();
        }
        write_npy(&root.join("sidecars/ramp.npy"), 48, 64, |y, _| {
            1.0 + y as f32
        });
        write_npy(&root.join("sidecars/flat.npy"), 48, 64, |_, _| 3.0);
        write_npy(&root.join("sidecars/skewed.npy"), 32, 64, |y, _| {
            1.0 + y as f32
        });
        write_npy(&root.join("sidecars/masked.npy"), 48, 64, |y, _| {
            1.0 + y as f32
        });
        // NO valid depth pixel at all (sc-25690): a plane of zeros, and a usable ramp whose mask
        // excludes every pixel.
        write_npy(&root.join("sidecars/void.npy"), 48, 64, |_, _| 0.0);
        write_npy(&root.join("sidecars/unmasked.npy"), 48, 64, |y, _| {
            1.0 + y as f32
        });
        image::GrayImage::new(64, 48)
            .save(root.join("sidecars/unmasked.mask.png"))
            .unwrap();
        // A mask leaving a single valid pixel: under the default min_valid_pixels (2) — invalid.
        image::GrayImage::from_fn(64, 48, |x, y| {
            image::Luma([u8::from(x == 0 && y == 0) * 255])
        })
        .save(root.join("sidecars/masked.mask.png"))
        .unwrap();
        let dataset = depth_dataset(
            &root,
            &[
                ("ramp", json!({"path": "sidecars/ramp.npy"})),
                ("flat", json!({"path": "sidecars/flat.npy"})),
                ("skewed", json!({"path": "sidecars/skewed.npy"})),
                (
                    "masked",
                    json!({"path": "sidecars/masked.npy", "maskPath": "sidecars/masked.mask.png"}),
                ),
                ("void", json!({"path": "sidecars/void.npy"})),
                (
                    "unmasked",
                    json!({"path": "sidecars/unmasked.npy", "maskPath": "sidecars/unmasked.mask.png"}),
                ),
            ],
        );
        let mut config = sceneworks_core::training::iris::depth::iris_depth_target().defaults;
        config.advanced["iris"]["depth_size"] = json!([32, 32]);
        config.resolution = 32;
        let report =
            iris_task_dataset_report(data.path(), IrisObjective::Depth, &config, &dataset, &root);
        assert_eq!(report["policy"], "reject", "{report:#}");
        assert_eq!(report["configError"], Value::Null, "{report:#}");
        let status = |id: &str| {
            report["items"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["itemId"] == id)
                .map(|item| item["status"].clone())
                .unwrap()
        };
        assert_eq!(status("ramp"), "ok");
        assert_eq!(status("flat"), "invalid");
        assert_eq!(status("skewed"), "error");
        assert_eq!(status("masked"), "invalid");
        for id in ["void", "unmasked"] {
            let item = report["items"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["itemId"] == id)
                .unwrap();
            assert_eq!(item["status"], "invalid", "{item:#}");
            assert_eq!(
                item["reason"], "0 valid depth pixels (min_valid_pixels = 2)",
                "{item:#}"
            );
        }
        assert_eq!(
            (report["ok"].as_u64(), report["invalid"].as_u64()),
            (Some(1), Some(4))
        );
        // A dataset of nothing but no-valid-pixel items is not trainable under either policy.
        let void_only = depth_dataset(
            &root,
            &[
                ("void", json!({"path": "sidecars/void.npy"})),
                (
                    "unmasked",
                    json!({"path": "sidecars/unmasked.npy", "maskPath": "sidecars/unmasked.mask.png"}),
                ),
            ],
        );
        for policy in ["reject", "skip"] {
            let mut config = config.clone();
            config.advanced["iris"]["invalid_examples"] = json!(policy);
            let report = iris_task_dataset_report(
                data.path(),
                IrisObjective::Depth,
                &config,
                &void_only,
                &root,
            );
            assert_eq!(
                (report["ok"].as_u64(), report["invalid"].as_u64()),
                (Some(0), Some(2)),
                "{policy}: {report:#}"
            );
            assert_eq!(report["trainable"], false, "{policy}: {report:#}");
        }
        assert_eq!(report["trainable"], false);

        // `skip` drops the invalid items — but a misaligned one is still refused.
        config.advanced["iris"]["invalid_examples"] = json!("skip");
        let skip =
            iris_task_dataset_report(data.path(), IrisObjective::Depth, &config, &dataset, &root);
        assert_eq!(skip["policy"], "skip");
        assert_eq!(skip["trainable"], false, "{skip:#}");
        let aligned = depth_dataset(
            &root,
            &[
                ("ramp", json!({"path": "sidecars/ramp.npy"})),
                ("flat", json!({"path": "sidecars/flat.npy"})),
            ],
        );
        let skip =
            iris_task_dataset_report(data.path(), IrisObjective::Depth, &config, &aligned, &root);
        assert_eq!(skip["trainable"], true, "{skip:#}");
        config.advanced["iris"]["invalid_examples"] = json!("reject");
        let reject =
            iris_task_dataset_report(data.path(), IrisObjective::Depth, &config, &aligned, &root);
        assert_eq!(
            reject["trainable"], false,
            "reject refuses the flat item: {reject:#}"
        );
    }

    /// The restoration report: aligned ×4 pairs pass the engine's pair rule; a misaligned pair is an
    /// error; without the restoration install the check says what to install.
    #[test]
    fn the_restoration_dataset_report_checks_pairs_with_the_engine_rule() {
        let _env = isolate();
        let data = tempfile::tempdir().unwrap();
        let root = data.path().join("ds");
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::create_dir_all(root.join("sidecars")).unwrap();
        for id in ["a", "b"] {
            image::RgbImage::new(256, 256)
                .save(root.join(format!("images/{id}.png")))
                .unwrap();
        }
        image::RgbImage::new(64, 64)
            .save(root.join("sidecars/a.png"))
            .unwrap();
        image::RgbImage::new(60, 64)
            .save(root.join("sidecars/b.png"))
            .unwrap();
        let dataset: sceneworks_core::training::TrainingDataset = serde_json::from_value(json!({
            "schemaVersion": 1, "id": "ds", "version": 1, "projectId": "p", "name": "ds",
            "modality": "image", "status": "ready", "createdAt": "2026-10-11T00:00:00Z",
            "updatedAt": "2026-10-11T00:00:00Z", "items": [
                {"id": "a", "path": "images/a.png", "displayName": "a",
                 "caption": {"text": "", "source": "manual", "triggerWords": []},
                 "addedAt": "2026-10-11T00:00:00Z", "irisDegradedImage": "sidecars/a.png"},
                {"id": "b", "path": "images/b.png", "displayName": "b",
                 "caption": {"text": "", "source": "manual", "triggerWords": []},
                 "addedAt": "2026-10-11T00:00:00Z", "irisDegradedImage": "sidecars/b.png"}
            ]
        }))
        .unwrap();
        let mut config = sceneworks_core::training::iris::restore::iris_restore_target().defaults;
        config.resolution = 256;
        let missing = iris_task_dataset_report(
            data.path(),
            IrisObjective::Restoration,
            &config,
            &dataset,
            &root,
        );
        assert!(missing["configError"]
            .as_str()
            .unwrap()
            .contains("Install Iris 3B Restoration"));
        stage_export_dir(&pinned_export(data.path(), "upscaler"), UPSCALER_CONFIG);
        let report = iris_task_dataset_report(
            data.path(),
            IrisObjective::Restoration,
            &config,
            &dataset,
            &root,
        );
        assert_eq!(report["policy"], "pairs", "{report:#}");
        assert_eq!(report["items"][0]["status"], "ok", "{report:#}");
        assert_eq!(report["items"][1]["status"], "error", "{report:#}");
        assert_eq!(report["trainable"], false);

        // The Training Studio's fixture IS this report (only the engine's reason wording, which
        // carries temp paths, is normalized): the web summary is tested against the real shape.
        let normalized = |mut value: Value| {
            for item in value["items"].as_array_mut().unwrap() {
                if !item["reason"].is_null() {
                    item["reason"] = json!("<reason>");
                }
            }
            value
        };
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../apps/web/src/training/irisDatasetReport.fixture.json"
        ))
        .unwrap();
        assert_eq!(normalized(report), normalized(fixture));
    }

    /// The upload-time pair check agrees with the engine's own per-item pass (`validate_item`, run by
    /// the dataset report) on every crop-compatible pair: aligned ×1/×2/×4 pairs pass both, a skewed
    /// or non-integer pair fails both. (Whether a ×f pair also holds the run's crop depends on the
    /// run config, so only the report — which has it — judges that.)
    #[test]
    fn the_upload_pair_check_agrees_with_the_engine_item_check() {
        let _env = isolate();
        let data = tempfile::tempdir().unwrap();
        stage_export_dir(&pinned_export(data.path(), "upscaler"), UPSCALER_CONFIG);
        let root = data.path().join("ds");
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::create_dir_all(root.join("sidecars")).unwrap();
        let cases: [((u32, u32), (u32, u32)); 8] = [
            ((256, 256), (256, 256)),
            ((256, 256), (128, 128)),
            ((256, 256), (64, 64)),
            ((512, 256), (128, 64)),
            ((256, 256), (60, 64)),
            ((256, 256), (128, 64)),
            ((512, 256), (128, 128)),
            ((256, 256), (96, 96)),
        ];
        let mut items = Vec::new();
        let mut upload = Vec::new();
        for (index, ((w, h), (lw, lh))) in cases.iter().enumerate() {
            let id = format!("p{index}");
            image::RgbImage::new(*w, *h)
                .save(root.join(format!("images/{id}.png")))
                .unwrap();
            image::RgbImage::new(*lw, *lh)
                .save(root.join(format!("sidecars/{id}.png")))
                .unwrap();
            upload.push(
                check_degraded_sidecar(
                    &root.join(format!("sidecars/{id}.png")),
                    &root.join(format!("images/{id}.png")),
                )
                .is_ok(),
            );
            items.push(json!({
                "id": id, "path": format!("images/{id}.png"), "displayName": id,
                "caption": {"text": "", "source": "manual", "triggerWords": []},
                "addedAt": "2026-10-11T00:00:00Z", "irisDegradedImage": format!("sidecars/{id}.png")
            }));
        }
        let dataset: sceneworks_core::training::TrainingDataset = serde_json::from_value(json!({
            "schemaVersion": 1, "id": "ds", "version": 1, "projectId": "p", "name": "ds",
            "modality": "image", "status": "ready", "createdAt": "2026-10-11T00:00:00Z",
            "updatedAt": "2026-10-11T00:00:00Z", "items": items
        }))
        .unwrap();
        let mut config = sceneworks_core::training::iris::restore::iris_restore_target().defaults;
        config.resolution = 256;
        let report = iris_task_dataset_report(
            data.path(),
            IrisObjective::Restoration,
            &config,
            &dataset,
            &root,
        );
        assert_eq!(report["policy"], "pairs", "{report:#}");
        let engine: Vec<bool> = report["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["status"] == "ok")
            .collect();
        assert_eq!(
            upload,
            [true, true, true, true, false, false, false, false],
            "{report:#}"
        );
        assert_eq!(upload, engine, "{report:#}");
    }

    /// The restoration target's defaults ARE the engine's published recipe, read back through the
    /// worker's own SceneWorks → engine config translation, and its options bag carries the engine's
    /// recipe constants.
    #[test]
    fn restoration_defaults_are_the_engine_recipe() {
        let target = sceneworks_core::training::iris::restore::iris_restore_target();
        let engine = sw_config_to_engine(&target.defaults, IrisObjective::Restoration);
        let recipe = restore_train::recipe_training_config();
        assert_eq!(engine.learning_rate, restore_train::RECIPE_LR);
        assert_eq!(engine.learning_rate, recipe.learning_rate);
        assert_eq!(engine.weight_decay, restore_train::RECIPE_WEIGHT_DECAY);
        assert_eq!(engine.weight_decay, recipe.weight_decay);
        assert_eq!(engine.resolution, restore_train::RECIPE_RESOLUTION);
        assert_eq!(
            sceneworks_core::training::iris::restore::RECIPE_RESOLUTION,
            restore_train::RECIPE_RESOLUTION
        );
        assert_eq!(target.defaults.advanced["networkType"], json!("full"));
        assert!(engine.full_finetune && recipe.full_finetune);
        assert_eq!(engine.lr_scheduler, recipe.lr_scheduler);
        assert_eq!(engine.lr_scheduler, gen_core::LrSchedule::Constant);
        assert_eq!(engine.lr_warmup_steps, recipe.lr_warmup_steps);
        assert_eq!(engine.lr_warmup_steps, 0);
        assert_eq!(engine.optimizer, recipe.optimizer);
        assert_eq!(engine.optimizer, "adamw");
        let bag = &target.defaults.advanced["iris_restore"];
        let weights = restore_train::RECIPE_LOSS_WEIGHTS;
        assert_eq!(bag["loss_l2"], json!(weights.l2));
        assert_eq!(bag["loss_lpips"], json!(weights.lpips));
        assert_eq!(bag["loss_gan"], json!(weights.gan));
        assert_eq!(bag["gan_real_label"], json!(restore_train::GAN_REAL_LABEL));
        let (b1, b2) = restore_train::RECIPE_BETAS;
        assert_eq!(bag["betas"], json!([b1, b2]));
        assert_eq!(bag["gradient_clip"], json!(restore_train::RECIPE_CLIP));
        assert_eq!(
            bag["critic_gradient_clip"],
            json!(restore_train::RECIPE_CLIP)
        );
        assert_eq!(bag["ema_decay"], json!(restore_train::RECIPE_EMA_DECAY));
    }

    /// Legacy task targets retain integral alpha semantics after the product surface moved to a
    /// JSON number for MOSS fractions. Mutation: round or drop the checked bridge ⇒ red.
    #[test]
    fn task_alpha_maps_integral_contract_numbers_exactly() {
        let mut config = sceneworks_core::training::iris::restore::iris_restore_target().defaults;
        config.alpha = serde_json::Number::from(7);
        assert_eq!(
            sw_config_to_engine(&config, IrisObjective::Restoration).alpha,
            7.0
        );
    }

    /// The depth target's defaults ARE the engine's paper recipe (`apply_paper_recipe`): the global
    /// batch and optimizer-step count survive the batch × accumulation split.
    #[test]
    fn depth_defaults_are_the_engine_paper_recipe() {
        use sceneworks_core::training::iris::depth as sw_depth;
        let target = sw_depth::iris_depth_target();
        let defaults = &target.defaults;
        let engine = shape_task_config(
            sw_config_to_engine(defaults, IrisObjective::Depth),
            IrisObjective::Depth,
        );
        let mut recipe = TrainingConfig::default();
        depth_train::apply_paper_recipe(&mut recipe);
        assert_eq!(engine.learning_rate, depth_train::PAPER_LEARNING_RATE);
        assert_eq!(engine.learning_rate, recipe.learning_rate);
        assert_eq!(engine.weight_decay, depth_train::PAPER_WEIGHT_DECAY);
        assert_eq!(engine.weight_decay, recipe.weight_decay);
        assert_eq!(engine.lr_scheduler, recipe.lr_scheduler);
        assert_eq!(engine.lr_warmup_steps, recipe.lr_warmup_steps);
        assert_eq!(engine.optimizer, recipe.optimizer);
        assert!(engine.full_finetune && recipe.full_finetune);
        assert_eq!(defaults.advanced["lossType"], json!(recipe.loss_type));
        assert_eq!(engine.loss_type, recipe.loss_type);
        assert_eq!(
            defaults.batch_size * defaults.gradient_accumulation,
            depth_train::PAPER_GLOBAL_BATCH
        );
        assert_eq!(
            recipe.batch_size * recipe.gradient_accumulation,
            depth_train::PAPER_GLOBAL_BATCH
        );
        assert_eq!(defaults.steps % defaults.gradient_accumulation, 0);
        assert_eq!(
            defaults.steps / defaults.gradient_accumulation,
            depth_train::PAPER_STEPS
        );
        assert_eq!(recipe.steps, depth_train::PAPER_STEPS);
        assert_eq!(
            sw_depth::PAPER_GLOBAL_BATCH,
            depth_train::PAPER_GLOBAL_BATCH
        );
        assert_eq!(sw_depth::PAPER_OPTIMIZER_STEPS, depth_train::PAPER_STEPS);
        let bag = &defaults.advanced["iris"];
        assert_eq!(
            bag["gradient_weight"],
            json!(depth_train::DEFAULT_GRADIENT_WEIGHT)
        );
        assert_eq!(
            bag["low_percentile"],
            json!(depth_train::DEFAULT_LOW_PERCENTILE)
        );
        assert_eq!(
            bag["high_percentile"],
            json!(depth_train::DEFAULT_HIGH_PERCENTILE)
        );
        let (b1, b2) = depth_train::DEFAULT_BETAS;
        assert_eq!(bag["betas"], json!([b1, b2]));
        assert_eq!(
            bag["gradient_clip"],
            json!(depth_train::DEFAULT_GRADIENT_CLIP)
        );
        assert_eq!(bag["hflip_prob"], json!(depth_train::DEFAULT_HFLIP_PROB));
        assert_eq!(
            bag["min_valid_pixels"],
            json!(depth_train::MIN_VALID_PIXELS_FLOOR)
        );
        assert_eq!(
            bag["preview_items"],
            json!(depth_train::DEFAULT_PREVIEW_ITEMS)
        );
    }

    /// The client allow-lists are the engines' option keys minus the path options SceneWorks resolves
    /// from a trusted previous job — as SETS, so a key added to (or dropped from) either side fails.
    #[test]
    fn the_client_option_allow_lists_are_the_engines_keys() {
        use std::collections::BTreeSet;
        let client: BTreeSet<&str> =
            sceneworks_core::training::iris::depth::DEPTH_CLIENT_OPTION_KEYS
                .iter()
                .copied()
                .chain(["load_from", "resume_from"])
                .collect();
        let engine: BTreeSet<&str> = depth_train::DEPTH_OPTION_KEYS.iter().copied().collect();
        assert_eq!(client, engine);

        // The restoration engine keeps its list private: it must ACCEPT every client key, and its
        // refusal of an unknown key names the full list, which must be the client keys + resume_from.
        let restore_client = sceneworks_core::training::iris::restore::RESTORE_CLIENT_OPTION_KEYS;
        let bag = |keys: &[&str]| TrainingConfig {
            model_options: Map::from_iter([(
                restore_train::OPTIONS_KEY.to_owned(),
                Value::Object(
                    keys.iter()
                        .map(|key| ((*key).to_owned(), Value::Null))
                        .collect(),
                ),
            )]),
            ..TrainingConfig::default()
        };
        restore_train::RestoreOptions::from_config(&bag(&restore_client))
            .expect("the engine accepts every client restoration key");
        let refusal = restore_train::RestoreOptions::from_config(&bag(&["not_an_option"]))
            .expect_err("an unknown key is refused")
            .to_string();
        let known = refusal
            .split_once("(known: ")
            .and_then(|(_, rest)| rest.strip_suffix(')'))
            .unwrap_or_else(|| panic!("the refusal names the known keys: {refusal}"));
        let engine: BTreeSet<&str> = known.split(", ").collect();
        let client: BTreeSet<&str> = restore_client
            .iter()
            .copied()
            .chain(["resume_from"])
            .collect();
        assert_eq!(client, engine);
    }

    /// Each training-only resource's Model Manager entry downloads exactly the engine's pinned file:
    /// the worker stages it by the ENGINE's repo/revision, so a drifted catalog entry would install
    /// a file the run then cannot find.
    #[test]
    fn the_training_resource_catalog_entries_are_the_engines_pins() {
        for (catalog_id, component) in RESTORE_TRAINING_RESOURCE_MODELS {
            let resource = TRAINING_RESOURCES
                .iter()
                .find(|resource| resource.component == component)
                .unwrap_or_else(|| panic!("{component} is an engine training resource"));
            let entry = crate::training_jobs::builtin_model_manifest_entry(catalog_id)
                .unwrap_or_else(|| panic!("{catalog_id} is in the builtin catalog"));
            assert_eq!(entry["componentOnly"], json!(true), "{catalog_id}");
            let downloads = entry["downloads"].as_array().unwrap();
            assert_eq!(downloads.len(), 1, "{catalog_id}");
            let download = &downloads[0];
            assert_eq!(download["repo"], json!(resource.repo), "{catalog_id}");
            assert_eq!(
                download["revision"],
                json!(resource.revision),
                "{catalog_id}"
            );
            assert_eq!(download["files"], json!([resource.file]), "{catalog_id}");
            assert_eq!(
                download["estimatedSizeBytes"],
                json!(resource.bytes),
                "{catalog_id}"
            );
        }
    }

    /// The engine's degradation parser judges the synthetic-degradation overrides.
    #[test]
    fn degradation_overrides_go_through_the_engine_parser() {
        check_restore_degradation(&json!({"use_hflip": false}), 1024).unwrap();
        assert!(check_restore_degradation(&json!({"not_a_key": 1}), 1024).is_err());
        assert!(check_restore_degradation(&json!({"resize_back": false}), 1024).is_err());
    }
}
