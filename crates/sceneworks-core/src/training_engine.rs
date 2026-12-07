//! Backend-neutral training engine id mapping, auxiliary model install checks, engine
//! `TrainingConfig` mapping, and CPU-only FLUX 3 training config witness.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::{
    CancelFlag, LrSchedule, NetworkType, TrainingConfig as EngineTrainingConfig, TrainingItem,
    TrainingRequest,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::hf_snapshot::huggingface_pinned_snapshot_dir;
use crate::produced_artifacts::flux3_snapshot_member;
use crate::resolved_options::TrainingExecutionOptions;
use crate::training::depth_anchoring::AuxTrainingModel;
use crate::training::{
    training_alpha_f32, ResolutionBucketConfig, TrainingConfig, TrainingPlan, TRAINING_PLAN_VERSION,
};

/// Pure production mapping used by both dispatch and matching-platform capability facts.
pub fn engine_trainer_id_for(kernel: &str, base_model: &str) -> Option<&'static str> {
    match kernel {
        "moss_image_lora" => match base_model {
            "moss_image_base" => Some("moss_image_base"),
            "moss_image_sft" => Some("moss_image_sft"),
            _ => None,
        },
        "z_image_lora" => Some("z_image_turbo"),
        "sdxl_lora" => Some("sdxl"),
        "kolors_lora" => (base_model == "kolors").then_some("kolors"),
        "krea_lora" => Some("krea_2_raw"),
        "krea_control" => Some("krea_2_control"),
        "sd3_lora" => match base_model {
            "sd3_5_large" => Some("sd3_5_large"),
            "sd3_5_medium" => Some("sd3_5_medium"),
            _ => None,
        },
        "ltx_mlx_lora" => match base_model {
            "ltx_2_3" | "ltx_2_3_eros" => Some("ltx_2_3"),
            "ltx_2_5" => Some(ltx_2_5_trainer_id()),
            _ => None,
        },
        "wan_lora" => (base_model == "wan_2_2").then_some("wan2_2_ti2v_5b"),
        "wan_moe_lora" => match base_model {
            "wan_2_2_t2v_14b" => Some("wan2_2_t2v_14b"),
            "wan_2_2_i2v_14b" => Some("wan2_2_i2v_14b"),
            _ => None,
        },
        "anima_lora" => match base_model {
            "anima_base" => Some("anima_base"),
            _ => None,
        },
        "iris_train" => match base_model {
            "iris_3b" => Some(gen_core_iris::train::TRAINER_ID),
            "iris_3b_depth" => Some(gen_core_iris::train::depth::DEPTH_TRAINER_ID),
            "iris_3b_restore" => Some(gen_core_iris::restoration_train::TRAINER_ID),
            _ => None,
        },
        "flux3_klein_lora" | "flux3_klein_edit_lora" => {
            (base_model == "flux3_klein_base").then_some("flux3_klein_base")
        }
        "qwen_image_2_1_lora" => (base_model == "qwen_image_2_1").then_some("qwen_image_2_1"),
        "qwen_image_2_1_edit_lora" => (base_model == "qwen_image_2_1").then_some("qwen_image_2_1"),
        "minimax_h3_image_lora" | "minimax_h3_image_edit_lora" => {
            (base_model == "minimax_h3_image").then_some(gen_core_train::h3_image::TRAINER_ID)
        }
        _ => None,
    }
}

fn ltx_2_5_trainer_id() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "ltx_2_5"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "ltx_2_5_distilled"
    }
}

/// The installed snapshot directory of an auxiliary training model — the pinned `repo@revision`
/// snapshot that actually holds `model.file` — or `None`.
pub fn installed_aux_training_model_dir(
    data_dir: &Path,
    model: &AuxTrainingModel,
) -> Option<PathBuf> {
    huggingface_pinned_snapshot_dir(data_dir, model.repo, model.revision)
        .filter(|dir| dir.join(model.file).is_file())
}

pub fn map_training_config(config: &TrainingConfig) -> Result<EngineTrainingConfig, String> {
    let options = TrainingExecutionOptions::for_config(config, "", "")?;
    map_training_config_resolved(config, &options)
}

pub fn map_training_config_resolved(
    config: &TrainingConfig,
    options: &TrainingExecutionOptions,
) -> Result<EngineTrainingConfig, String> {
    let resolved = &options.common;
    Ok(EngineTrainingConfig {
        rank: config.rank,
        alpha: training_alpha_f32(&config.alpha).map_err(|error| error.to_string())?,
        learning_rate: config
            .learning_rate
            .as_f64()
            .expect("validated learning rate") as f32,
        steps: config.steps,
        batch_size: config.batch_size,
        gradient_accumulation: config.gradient_accumulation,
        resolution: config.resolution,
        save_every: config.save_every,
        seed: config.seed.max(0) as u64,
        optimizer: config.optimizer.clone(),
        lr_scheduler: LrSchedule::parse(&resolved.lr_scheduler),
        network_type: NetworkType::parse(&resolved.network_type),
        trigger_word: config.trigger_word.clone(),
        model_options: options.model_options_wire.as_json_for_engine().clone(),
        resolution_buckets: map_resolution_buckets(options.buckets.as_ref()),
        aspect_ratio_buckets: map_aspect_ratio_buckets(options.buckets.as_ref()),
        depth_anchoring: Default::default(),
        perceptual_decoder_dir: None,
        body_losses: Default::default(),
        identity_loss: Default::default(),
        face_landmark_loss: Default::default(),
        face_analysis_dir: None,
        subject_mask_loss: None,
        vae_anchor: Default::default(),
        latent_lpips: Default::default(),
        training_adapter: None,
        weight_decay: resolved.weight_decay,
        lr_warmup_steps: resolved.lr_warmup_steps,
        decompose_factor: resolved.decompose_factor,
        lora_target_modules: resolved.lora_target_modules.clone(),
        timestep_type: resolved.timestep_type.clone(),
        timestep_bias: resolved.timestep_bias.clone(),
        loss_type: resolved.loss_type.clone(),
        train_dtype: resolved.train_dtype.clone(),
        gradient_checkpointing: resolved.gradient_checkpointing,
        full_finetune: resolved.full_finetune,
        sample_every: resolved.sample_every,
        sample_steps: resolved.sample_steps,
        sample_guidance_scale: resolved.sample_guidance_scale,
        resume: resolved.resume,
        weight_noise_sigma: resolved.weight_noise_sigma,
        gradient_noise_eta: resolved.gradient_noise_eta,
        gradient_noise_gamma: resolved.gradient_noise_gamma,
        cache_latents: resolved.cache_latents,
        cache_text_embeddings: resolved.cache_text_embeddings,
        memory_limit_bytes: resolved.memory_limit_bytes,
        memory_limit_fraction: resolved.memory_limit_fraction,
        block_residency: Default::default(),
        qlora_quantized_base: resolved.qlora_quantized_base,
        optimizer_precision: map_optimizer_precision(&resolved.optimizer_precision)?,
        control_type: resolved.control_type.clone(),
        sample_prompts: resolved.sample_prompts.clone(),
    })
}

/// Map the validated `optimizerPrecision` string (`"fp32"` default | `"int8"`) onto the engine's
/// typed [`gen_core::OptimizerPrecision`] (`SW-7436` / `OPT-9`, explicit user opt-in only).
fn map_optimizer_precision(value: &str) -> Result<gen_core::OptimizerPrecision, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(crate::training::OPTIMIZER_PRECISION_FP32)
    {
        Ok(gen_core::OptimizerPrecision::Fp32)
    } else if trimmed.eq_ignore_ascii_case(crate::training::OPTIMIZER_PRECISION_INT8) {
        Ok(gen_core::OptimizerPrecision::Int8)
    } else {
        Err(format!(
            "optimizerPrecision {trimmed:?} is unsupported (use \"fp32\" or \"int8\")."
        ))
    }
}

fn map_resolution_buckets(
    buckets: Option<&ResolutionBucketConfig>,
) -> Vec<gen_core::ResolutionBucket> {
    match buckets {
        None | Some(ResolutionBucketConfig::AspectRatio(_)) => Vec::new(),
        Some(ResolutionBucketConfig::Legacy(buckets)) => buckets
            .iter()
            .map(|bucket| gen_core::ResolutionBucket {
                resolution: bucket.resolution,
                repeats: bucket.repeats,
            })
            .collect(),
    }
}

fn map_aspect_ratio_buckets(
    buckets: Option<&ResolutionBucketConfig>,
) -> Vec<gen_core::AspectRatioBucket> {
    match buckets {
        None | Some(ResolutionBucketConfig::Legacy(_)) => Vec::new(),
        Some(ResolutionBucketConfig::AspectRatio(buckets)) => buckets
            .iter()
            .map(|bucket| gen_core::AspectRatioBucket {
                width: bucket.width,
                height: bucket.height,
                repeats: bucket.repeats,
            })
            .collect(),
    }
}

pub fn candle_requires_gradient_checkpointing(plan: &TrainingPlan) -> bool {
    match plan.target.kernel.as_str() {
        "z_image_lora" => true,
        "krea_lora" => true,
        "krea_control" => true,
        // Both LTX-2.3 aliases use its old dense backward; LTX-2.5 AV refuses whole-block checkpointing.
        "ltx_mlx_lora" => {
            engine_trainer_id_for(&plan.target.kernel, &plan.target.base_model) == Some("ltx_2_3")
        }
        "wan_moe_lora" => matches!(
            plan.target.base_model.as_str(),
            "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b"
        ),
        "qwen_image_2_1_lora" | "qwen_image_2_1_edit_lora" => true,
        _ => false,
    }
}

pub fn finalize_training_config_for_backend(
    mut config: EngineTrainingConfig,
    plan: &TrainingPlan,
    candle_backend: bool,
) -> EngineTrainingConfig {
    if candle_backend {
        if candle_requires_gradient_checkpointing(plan) && !config.gradient_checkpointing {
            tracing::info!(
                event = "candle_training_force_gradient_checkpointing",
                kernel = %plan.target.kernel,
                base_model = %plan.target.base_model,
                "candle big-DiT training family requires gradient checkpointing; overriding the plan's \
                 gradientCheckpointing=false to avoid a dense-backward CUDA OOM"
            );
            config.gradient_checkpointing = true;
        }
        if plan.target.kernel == "ltx_mlx_lora" {
            config.train_dtype = "f32".to_owned();
        }
    }
    config
}

pub fn engine_training_config_for_backend(
    plan: &TrainingPlan,
    candle_backend: bool,
) -> Result<EngineTrainingConfig, String> {
    let options = TrainingExecutionOptions::for_config(
        &plan.config,
        &plan.target.kernel,
        &plan.target.base_model,
    )?;
    let mapped = map_training_config_resolved(&plan.config, &options)?;
    Ok(finalize_training_config_for_backend(
        mapped,
        plan,
        candle_backend,
    ))
}

/// Model-less terminal witness. Uses the exact production config mapper and pure contracts;
/// reads ONLY the frozen config JSON, never weights, tensors, registries or devices.
pub fn flux3_training_config_witness(
    plan: &TrainingPlan,
    candle_backend: bool,
) -> Result<Value, String> {
    use crate::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION, KERNELS};
    if plan.schema_version != 1
        || plan.plan_version != TRAINING_PLAN_VERSION
        || plan.target.family != "flux3"
        || !KERNELS.contains(&plan.target.kernel.as_str())
        || plan.target.base_model != BASE_ID
        || plan.target.base_model_repo.as_deref() != Some(BASE_REPO)
    {
        return Err("witness requires the frozen dense base target".to_owned());
    }
    let base = Path::new(&plan.target.base_model_path);
    if base.file_name().and_then(|v| v.to_str()) != Some(BASE_REVISION) {
        return Err("witness requires the exact pinned base snapshot".to_owned());
    }
    let target = crate::training::flux3::target(plan.target.kernel == "flux3_klein_edit_lora");
    crate::training::flux3::validate(&target, &plan.config)
        .map_err(|_| "witness config refused".to_owned())?;
    flux3_snapshot_member(base, &base.join("config.json"), false)?;
    if std::fs::metadata(base.join("config.json"))
        .map_err(|_| "witness config is unavailable".to_owned())?
        .len()
        > 1024 * 1024
    {
        return Err("witness config exceeds bound".to_owned());
    }
    let cfg = gen_core_flux3::Flux3MetadataConfig::from_dir(base)
        .and_then(|metadata| metadata.for_model(BASE_ID))
        .map_err(|_| "witness config JSON refused".to_owned())?;
    cfg.validate_supported()
        .map_err(|_| "witness release format refused".to_owned())?;
    gen_core_flux3::training::identity::validate_release_config(&cfg)
        .map_err(|_| "witness requires canonical undistilled graph".to_owned())?;
    let mut normalized = engine_training_config_for_backend(plan, candle_backend)?;
    normalized.resume = false;
    let config_sha256 = format!(
        "{:x}",
        Sha256::digest(
            format!(
                "{normalized:?}|trigger_words={:?}",
                plan.output.trigger_words
            )
            .as_bytes()
        )
    );
    let targets = gen_core_flux3::training::lora_targets(&cfg.dit, &normalized.lora_target_modules)
        .map_err(|_| "witness factor selection refused".to_owned())?;
    let mut factors = BTreeMap::new();
    for target in targets {
        factors.insert(
            format!("{}.lora_A.weight", target.native),
            vec![normalized.rank as usize, target.input],
        );
        factors.insert(
            format!("{}.lora_B.weight", target.native),
            vec![target.output, normalized.rank as usize],
        );
    }
    let request = TrainingRequest {
        items: plan
            .dataset
            .items
            .iter()
            .map(|item| TrainingItem {
                image_path: PathBuf::from(&item.image_path),
                caption: item.caption.clone(),
                control_image_path: item.control_image_path.as_ref().map(PathBuf::from),
                reference_image_paths: item
                    .reference_image_paths
                    .iter()
                    .map(PathBuf::from)
                    .collect(),
                subject_mask_path: None,
                model_options: Default::default(),
            })
            .collect(),
        config: normalized.clone(),
        output_dir: PathBuf::from(&plan.output.output_dir),
        file_name: plan.output.file_name.clone(),
        trigger_words: plan.output.trigger_words.clone(),
        cancel: CancelFlag::new(),
    };
    let options = gen_core_flux3::training::options::TrainingOptions::parse(&request)
        .map_err(|_| "witness source options refused".to_owned())?;
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle-cuda"
    };
    let active_factor_keys: Vec<_> = factors
        .keys()
        .filter(|name| options.workflow.trains(name.as_str()))
        .cloned()
        .collect();
    let configuration = json!({
        "optimizer": "adamw",
        "learning_rate": format!("{:?}", normalized.learning_rate),
        "rank": normalized.rank.to_string(),
        "alpha": format!("{:?}", normalized.alpha as f64),
        "scaling": "alpha/rank",
        "precision": options.precision.name(),
        "backend": format!("{backend};os={};arch={}", std::env::consts::OS, std::env::consts::ARCH),
        "scheduler": format!("{:?};warmup={};cycles={};power={}", options.scheduler, normalized.lr_warmup_steps, options.cycles, options.power),
        "accumulation": normalized.gradient_accumulation.to_string(),
        "accumulation_scaling": "loss/configured_N_before_backward; epoch-tail flush",
        "rng": gen_core_flux3::training::rng::RNG_ALGORITHM,
        "config_sha256": config_sha256
    });
    Ok(json!({
        "formatVersion": 1,
        "configSha256": config_sha256,
        "configuration": configuration,
        "factors": factors,
        "activeFactorKeys": active_factor_keys,
        "trainingReference": gen_core_flux3::training::TRAINING_REFERENCE_REVISION,
        "rngAlgorithm": gen_core_flux3::training::rng::RNG_ALGORITHM,
        "baseRepository": BASE_REPO,
        "baseRevision": BASE_REVISION,
        "rank": normalized.rank,
        "alpha": normalized.alpha,
        "learningRate": normalized.learning_rate,
        "seed": normalized.seed,
        "accumulation": normalized.gradient_accumulation,
        "resolution": normalized.resolution,
        "steps": normalized.steps
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_config_only_forces_whole_block_checkpointing_for_ltx_2_3() {
        let registry = crate::training::builtin_training_targets();
        for (target_id, base_model, forced_on_candle) in [
            ("ltx_video_lora", "ltx_2_3", true),
            ("ltx_video_lora", "ltx_2_3_eros", true),
            ("ltx_2_5_video_lora", "ltx_2_5", false),
        ] {
            let target = registry
                .targets
                .iter()
                .find(|target| target.id == target_id)
                .unwrap();
            let mut config = target.defaults.clone();
            config
                .advanced
                .insert("gradientCheckpointing".to_owned(), json!(false));
            let plan: TrainingPlan = serde_json::from_value(json!({
                "schemaVersion": 1, "planVersion": TRAINING_PLAN_VERSION, "jobId": "job",
                "target": {"targetId": target_id, "kernel": target.kernel, "family": target.family,
                    "modality": target.modality, "outputKind": target.output_kind,
                    "baseModel": base_model, "baseModelPath": "model"},
                "dataset": {"datasetId": "ds", "datasetVersion": 1, "rootPath": "data", "items": []},
                "config": config,
                "output": {"loraId": "lora", "outputDir": "output", "fileName": "test.safetensors",
                    "format": "safetensors", "triggerWords": []},
                "provenance": {"datasetId": "ds", "datasetVersion": 1, "targetId": target_id,
                    "baseModel": base_model, "configSnapshot": {}, "outputLoraId": "lora",
                    "sourceJobId": "job", "createdAt": "now"}
            })).unwrap();
            for candle_backend in [false, true] {
                let mapped = engine_training_config_for_backend(&plan, candle_backend).unwrap();
                assert_eq!(
                    mapped.gradient_checkpointing,
                    candle_backend && forced_on_candle,
                    "{base_model}, Candle: {candle_backend}"
                );
            }
        }
    }
}
