//! Training Studio targets served by the registered native Ideogram 4.6 Dev trainer.

use std::path::{Path, PathBuf};

use serde_json::json;

use super::{
    object, ContractNumber, ExtraFields, TrainingConfig, TrainingModality, TrainingOutputKind,
    TrainingTarget, MAX_REFERENCE_IMAGES_LIMIT,
};

pub const BASE_ID: &str = "ideogram_4_6_dev";
pub const BASE_REPO: &str = "ideogram-ai/Ideogram-4.6-dev";
pub const BASE_REVISION: &str = "3293483fef40536b15b2edbb9696ecb870432493";
pub const CAPTIONED_KERNEL: &str = "ideogram_4_6_dev_lora";
pub const EDIT_KERNEL: &str = "ideogram_4_6_dev_edit_lora";
pub const KERNELS: &[&str] = &[CAPTIONED_KERNEL, EDIT_KERNEL];

/// Both targets train from the publisher's dense BF16 snapshot.
pub fn base_snapshot(data_dir: &Path) -> Option<PathBuf> {
    crate::hf_snapshot::huggingface_pinned_snapshot_dir(data_dir, BASE_REPO, BASE_REVISION)
}

/// Cheap readiness check for the exact publisher snapshot. The native provider authenticates and
/// validates its components before loading the tensors.
pub fn snapshot_has_training_files(root: &Path) -> bool {
    [
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    .iter()
    .all(|file| root.join(file).is_file())
}

pub fn item_caption_or_control_error(
    kernel: &str,
    caption: &str,
    has_control: bool,
) -> Option<&'static str> {
    if !KERNELS.contains(&kernel) {
        return None;
    }
    if has_control {
        return Some(
            "remove the control image. This target trains captioned images or reference edits.",
        );
    }
    if caption.trim().is_empty() {
        return Some(if kernel == EDIT_KERNEL {
            "add a caption describing how to edit the reference image."
        } else {
            "add a caption describing the target image."
        });
    }
    None
}

pub fn target(edit: bool) -> TrainingTarget {
    let (id, name, description) = if edit {
        (
            EDIT_KERNEL,
            "Ideogram 4.6 Dev Edit LoRA",
            "Train from a target image, one reference image, and a caption describing the edit.",
        )
    } else {
        (
            CAPTIONED_KERNEL,
            "Ideogram 4.6 Dev LoRA",
            "Train from captioned target images for text-to-image generation.",
        )
    };
    let mut limits = object(json!({
        "rank": [1, 256],
        "alpha": [1, 256],
        "steps": [1, 10000],
        "resolutions": [256, 512, 768, 1024, 1536, 2048],
        "batchSize": [1, 1],
        "optimizers": ["adamw"],
        "networkTypes": ["lora"],
        "lrSchedulers": ["constant"],
        "timestepTypes": ["sigmoid"],
        "timestepBiases": ["balanced"],
        "lossTypes": ["mse"],
        "mixedPrecisions": ["bf16"],
        "outputScopes": ["project", "global"],
    }));
    if edit {
        limits.insert(MAX_REFERENCE_IMAGES_LIMIT.to_owned(), json!(1));
    }
    TrainingTarget {
        id: id.to_owned(),
        name: name.to_owned(),
        modality: TrainingModality::Image,
        output_kind: TrainingOutputKind::Lora,
        family: crate::model_family::IDEOGRAM_4_6_DEV.to_owned(),
        base_model: BASE_ID.to_owned(),
        base_model_repo: Some(BASE_REPO.to_owned()),
        kernel: id.to_owned(),
        defaults: TrainingConfig {
            rank: 16,
            alpha: ContractNumber::from(16),
            learning_rate: ContractNumber::from_f64(1e-5).expect("finite learning rate"),
            steps: 2500,
            batch_size: 1,
            gradient_accumulation: 1,
            resolution: 1024,
            save_every: 500,
            seed: 0,
            optimizer: "adamw".to_owned(),
            trigger_word: None,
            advanced: object(json!({
                "mixedPrecision": "bf16",
                "cacheLatents": true,
                "cacheTextEmbeddings": true,
                "gradientCheckpointing": true,
                "networkType": "lora",
                "timestepType": "sigmoid",
                "timestepBias": "balanced",
                "lossType": "mse",
                "weightDecay": 0.0,
                "lrScheduler": "constant",
                "outputScope": "project",
                "requestedGpu": "auto",
            })),
            extra: ExtraFields::new(),
        },
        limits,
        ui: object(json!({
            "label": name,
            "description": description,
            "datasetModality": "image",
            "recommendedFor": if edit { &["edit"][..] } else { &["character", "style"][..] },
            "license": "Ideogram 4.6 Model License",
            "licenseUrl": "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/3293483fef40536b15b2edbb9696ecb870432493/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL",
            "licenseNotice": "The Ideogram 4.6 Model License applies to trained adapters.",
            "requiresLicenseAcknowledgment": true,
        })),
        extra: ExtraFields::new(),
    }
}
