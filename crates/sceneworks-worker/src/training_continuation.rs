//! Fork a completed trainer's recovery state into a new output namespace.
//! Tensor bytes, optimizer moments, update counters and dataset identities stay unchanged;
//! only the explicitly extended schedule horizon changes in the copied metadata.
#[cfg(test)]
use std::fs;
use std::path::Path;

use crate::{WorkerError, WorkerResult};
#[cfg(test)]
use serde_json::{json, Value};

/// Both directories must be server-owned and confined before calling. `destination` must
/// not exist. Publication is atomic; failures leave the original and destination untouched.
pub fn fork_completed_training_checkpoint(
    source: &Path,
    destination: &Path,
    file_name: &str,
    completed_steps: u32,
    total_steps: u32,
) -> WorkerResult<()> {
    sceneworks_core::training_continuation::fork_completed_training_checkpoint(
        source,
        destination,
        file_name,
        completed_steps,
        total_steps,
    )
    .map_err(|error| match error {
        sceneworks_core::training_continuation::TrainingContinuationError::Invalid(detail) => {
            WorkerError::InvalidPayload(detail)
        }
        sceneworks_core::training_continuation::TrainingContinuationError::Io(error) => {
            WorkerError::Io(error)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_snapshot(path: &Path, metadata: Value) -> Vec<u8> {
        let header = json!({"__metadata__":metadata,
            "factor.test":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
            "optim.test":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}});
        let mut encoded = serde_json::to_vec(&header).unwrap();
        encoded.resize(encoded.len().next_multiple_of(8), b' ');
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        bytes.extend([1.25f32.to_le_bytes(), 0.75f32.to_le_bytes()].concat());
        fs::write(path, &bytes).unwrap();
        bytes
    }

    fn moss_fixture(
        root: &Path,
        accumulation: u32,
    ) -> (gen_core::train::TrainingRequest, std::path::PathBuf) {
        use gen_core_moss_image::moss_image_training::recovery::{self, bundle, DataPlan};
        let image = root.join("data.png");
        image::RgbImage::from_pixel(32, 32, image::Rgb([11, 27, 53]))
            .save(&image)
            .unwrap();
        let request = gen_core::train::TrainingRequest {
            items: vec![gen_core::train::TrainingItem::captioned(
                image,
                "fixture".into(),
            )],
            config: gen_core::train::TrainingConfig {
                steps: 6,
                resolution: 32,
                batch_size: 1,
                gradient_accumulation: accumulation,
                train_dtype: "bf16".into(),
                ..Default::default()
            },
            output_dir: root.join("original"),
            file_name: "style.safetensors".into(),
            trigger_words: Vec::new(),
            cancel: gen_core::CancelFlag::new(),
        };
        let plan = DataPlan::from_request_budget(&request, 1024 * 1024 * 1024).unwrap();
        let identity = recovery::effective_identity(&request, "fixture-parent", &plan).unwrap();
        let state = recovery::RunState::after_step(
            &request,
            &plan,
            &identity,
            6,
            6 / accumulation,
            0,
            0.25,
        )
        .unwrap();
        let bundle = bundle::publish(&request.output_dir, "style", &state, |path| {
            let mut metadata: Value =
                serde_json::from_slice(&fs::read(path.join("run.json")).unwrap()).unwrap();
            metadata["backendRecoveryExtension"] = json!({"format":"fixture-v1","token":173});
            fs::write(
                path.join("run.json"),
                serde_json::to_vec(&metadata).unwrap(),
            )
            .unwrap();
            write_snapshot(&path.join("tensors.safetensors"), json!({}));
            write_snapshot(&path.join("optimizer.safetensors"), json!({}));
            Ok(())
        })
        .unwrap();
        (request, bundle)
    }

    #[test]
    fn moss_continuation_preserves_state_and_passes_native_resume_validation() {
        use gen_core_moss_image::moss_image_training::recovery::{self, bundle};
        let temp = tempfile::tempdir().unwrap();
        let (request, source_bundle) = moss_fixture(temp.path(), 2);
        let original = bundle::read(&source_bundle).unwrap();
        let original_files: Vec<_> = [
            "complete.json",
            "run.json",
            "tensors.safetensors",
            "optimizer.safetensors",
        ]
        .into_iter()
        .map(|name| (name, fs::read(source_bundle.join(name)).unwrap()))
        .collect();
        for total_steps in [10, 12] {
            let destination = temp.path().join(format!("continued-{total_steps}"));
            fork_completed_training_checkpoint(
                &request.output_dir,
                &destination,
                &request.file_name,
                6,
                total_steps,
            )
            .unwrap();
            let mut continued = request.clone();
            continued.output_dir = destination;
            continued.config.steps = total_steps;
            continued.config.resume = true;
            // Native trainers supply a host budget; this fixture must not probe the CI host.
            let resume_plan =
                recovery::DataPlan::from_request_budget(&continued, 1024 * 1024 * 1024).unwrap();
            recovery::validate_resume_plan(&continued, "fixture-parent", &resume_plan).unwrap();
            let mut changed = continued.clone();
            changed.items[0].caption.push_str(" changed");
            let changed_plan =
                recovery::DataPlan::from_request_budget(&changed, 1024 * 1024 * 1024).unwrap();
            assert!(
                recovery::validate_resume_plan(&changed, "fixture-parent", &changed_plan).is_err()
            );
            assert!(
                recovery::validate_resume_plan(&continued, "different-parent", &resume_plan)
                    .is_err()
            );
            let copied_bundle =
                recovery::resume_bundle_path(&continued.output_dir, &continued.file_name, 6)
                    .unwrap();
            let mut copied = bundle::read(&copied_bundle).unwrap();
            let metadata: Value =
                serde_json::from_slice(&fs::read(copied_bundle.join("run.json")).unwrap()).unwrap();
            assert_eq!(
                metadata["backendRecoveryExtension"],
                json!({"format":"fixture-v1","token":173})
            );
            assert_ne!(
                copied.effective_identity.digest,
                original.effective_identity.digest
            );
            copied.effective_identity = original.effective_identity.clone();
            assert_eq!(copied, original);
            for (name, bytes) in &original_files {
                assert_eq!(fs::read(source_bundle.join(name)).unwrap(), *bytes);
                if name.ends_with(".safetensors") {
                    assert_eq!(fs::read(copied_bundle.join(name)).unwrap(), *bytes);
                }
            }
            assert!(!continued.output_dir.join(&request.file_name).exists());
            assert!(fork_completed_training_checkpoint(
                &request.output_dir,
                &continued.output_dir,
                &request.file_name,
                6,
                total_steps
            )
            .is_err());
        }
    }

    #[test]
    fn moss_continuation_refuses_corrupt_incomplete_and_mismatched_bundles() {
        for failure in 0..5 {
            let temp = tempfile::tempdir().unwrap();
            let (request, source_bundle) =
                moss_fixture(temp.path(), if failure == 4 { 4 } else { 2 });
            let destination = temp.path().join("continued");
            match failure {
                0 => {
                    fs::remove_file(source_bundle.join("optimizer.safetensors")).unwrap();
                }
                1 => {
                    fs::write(source_bundle.join("tensors.safetensors"), b"changed").unwrap();
                }
                2 => {
                    fs::write(source_bundle.join("run.json"), b"changed").unwrap();
                }
                3 => {
                    fs::rename(
                        &source_bundle,
                        request.output_dir.join("style-step000005.moss-state"),
                    )
                    .unwrap();
                }
                _ => {}
            }
            assert!(fork_completed_training_checkpoint(
                &request.output_dir,
                &destination,
                &request.file_name,
                if failure == 3 { 5 } else { 6 },
                10
            )
            .is_err());
            assert!(!destination.exists());
        }
    }

    #[test]
    fn continuation_forks_only_the_horizon_and_preserves_original_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("original");
        fs::create_dir(&source).unwrap();
        let snapshot = source.join("style-step003000.resume.safetensors");
        let original = write_snapshot(
            &snapshot,
            json!({"format":"candle-gen-resume-v1",
            "step":"3000","update_idx":"3000", "optimizer":"adamw",
            "training_config":"steps=3000;accum=1;scheduler=Cosine;execution_profile=fixture",
            "request_fingerprint":"same-dataset"}),
        );
        for total in [4000, 5000] {
            let destination = temp.path().join(total.to_string());
            fork_completed_training_checkpoint(
                &source,
                &destination,
                "style.safetensors",
                3000,
                total,
            )
            .unwrap();
            let fork = fs::read(destination.join(snapshot.file_name().unwrap())).unwrap();
            assert_eq!(&fork[fork.len() - 8..], &original[original.len() - 8..]);
            let header = sceneworks_core::lora_family::read_safetensors_header(
                &destination.join(snapshot.file_name().unwrap()),
            )
            .unwrap();
            assert_eq!(
                header["__metadata__"]["training_config"],
                format!("steps={total};accum=1;scheduler=Cosine;execution_profile=fixture")
            );
            assert_eq!(header["__metadata__"]["update_idx"], "3000");
            assert_eq!(
                header["__metadata__"]["request_fingerprint"],
                "same-dataset"
            );
            assert_eq!(fs::read(&snapshot).unwrap(), original);
            assert!(fork_completed_training_checkpoint(
                &source,
                &destination,
                "style.safetensors",
                3000,
                total
            )
            .is_err());
        }
    }

    #[test]
    fn mlx_continuation_copies_its_optimizer_companion_without_changing_state() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("original");
        fs::create_dir(&source).unwrap();
        let snapshot_name = "style-step003000.resume.safetensors";
        let optimizer_name = "style-step003000.optim.safetensors";
        let original = write_snapshot(
            &source.join(snapshot_name),
            json!({"step":"3000", "update_idx":"3000", "optimizer":"adamw"}),
        );
        let optimizer = write_snapshot(&source.join(optimizer_name), json!({}));
        let destination = temp.path().join("continued");
        fork_completed_training_checkpoint(&source, &destination, "style.safetensors", 3000, 4000)
            .unwrap();
        assert_eq!(fs::read(destination.join(snapshot_name)).unwrap(), original);
        assert_eq!(
            fs::read(destination.join(optimizer_name)).unwrap(),
            optimizer
        );
        assert_eq!(fs::read(source.join(snapshot_name)).unwrap(), original);
        assert_eq!(fs::read(source.join(optimizer_name)).unwrap(), optimizer);
    }

    #[test]
    fn incomplete_or_mismatched_state_never_publishes_an_output() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("original");
        fs::create_dir(&source).unwrap();
        let destination = temp.path().join("continued");
        let snapshot = source.join("style-step003000.resume.safetensors");
        for metadata in [
            json!({}),
            json!({"step":"2999", "update_idx":"2999"}),
            json!({"step":"3000", "update_idx":"3000", "optimizer":"adamw"}),
            json!({"step":"3000", "update_idx":"3000", "format":"unknown"}),
            json!({"step":"3000", "update_idx":"3000", "format":"candle-gen-resume-v1", "training_config":"steps=1000;accum=1;"}),
        ] {
            write_snapshot(&snapshot, metadata);
            assert!(fork_completed_training_checkpoint(
                &source,
                &destination,
                "style.safetensors",
                3000,
                4000
            )
            .is_err());
            assert!(!destination.exists());
        }
        assert!(fork_completed_training_checkpoint(
            &source,
            &destination,
            "../style.safetensors",
            3000,
            4000
        )
        .is_err());
        assert!(fork_completed_training_checkpoint(
            &source,
            &destination,
            "style.safetensors",
            3000,
            3000
        )
        .is_err());
    }
}
