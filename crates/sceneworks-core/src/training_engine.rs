//! Backend-neutral training engine id mapping, auxiliary model install checks, engine
//! `TrainingConfig` mapping, and CPU-only FLUX 3 training config witness.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::{
    CancelFlag, LrSchedule, NetworkType, OptimizerPrecision,
    TrainingConfig as EngineTrainingConfig, TrainingItem, TrainingRequest,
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
        kernel if crate::training::ideogram::KERNELS.contains(&kernel) => (base_model
            == crate::training::ideogram::BASE_ID)
            .then_some(crate::training::ideogram::BASE_ID),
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

/// A resumed run keeps the optimizer-state precision its saved state was written with (SW-7507).
/// Before SW-7507 an `adamw8bit` run trained with full-precision moments, so a run started then and
/// resumed now must not switch to 8-bit moments: the engine would refuse the saved state. Both
/// engines record the optimizer that wrote a resume bundle in its `optimizer` metadata
/// (`adamw_8bit` / `adam_8bit` for 8-bit moments); a bundle without that record holds
/// full-precision state. A fresh run, or a resume with no bundle yet, keeps the requested precision.
pub fn keep_saved_optimizer_precision(
    config: &mut EngineTrainingConfig,
    output_dir: &Path,
    file_name: &str,
) -> Result<(), String> {
    if !config.resume || !config.optimizer_precision.is_int8() {
        return Ok(());
    }
    let stem = crate::training_paths::training_resume_stem(file_name);
    let Some((bundle, _)) = crate::training_paths::latest_training_resume_bundle(output_dir, stem)
    else {
        return Ok(());
    };
    let header = crate::safetensors::read_file_header(
        &bundle,
        crate::safetensors::MAX_ADAPTER_HEADER_BYTES,
        crate::safetensors::HeaderJsonPolicy::Standard,
    )
    .map_err(|error| {
        format!(
            "Training resume checkpoint {} is unreadable: {error}",
            bundle.display()
        )
    })?;
    let saved = header
        .value
        .get("__metadata__")
        .and_then(|metadata| metadata.get("optimizer"))
        .and_then(Value::as_str);
    if !matches!(saved, Some("adamw_8bit" | "adam_8bit")) {
        config.optimizer_precision = OptimizerPrecision::Fp32;
    }
    Ok(())
}

/// The optimizer state precision a Studio optimizer choice asks for (SW-7507). The engine parses
/// `adamw8bit` as plain AdamW and keeps 8-bit moments for an explicit
/// `TrainingConfig::optimizer_precision`, so the 8-bit choice must also travel there or it trains
/// at full precision.
fn optimizer_precision_for(optimizer: &str) -> OptimizerPrecision {
    let name: String = optimizer
        .to_ascii_lowercase()
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect();
    if name == "adamw8bit" {
        OptimizerPrecision::Int8
    } else {
        OptimizerPrecision::Fp32
    }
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
        optimizer_precision: match map_optimizer_precision(&resolved.optimizer_precision)? {
            OptimizerPrecision::Int8 => OptimizerPrecision::Int8,
            OptimizerPrecision::Fp32 => optimizer_precision_for(&config.optimizer),
        },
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

    /// SW-7507: a Prodigy run's `optimizerDCoef` reaches the engine's `model_options`, where the
    /// shared optimizer builders read it, on a target whose wire forwards the advanced bag and on
    /// MOSS, whose wire otherwise carries only its own options bag.
    ///
    /// *Mutation that reds this:* the MOSS branch of `training_model_options_wire` returning
    /// `moss_model_options(advanced)` alone.
    #[test]
    fn the_prodigy_d_coef_reaches_the_engine_model_options() {
        let registry = crate::training::builtin_training_targets();
        for target_id in ["z_image_turbo_lora", "moss_image_base_lora"] {
            let target = registry
                .targets
                .iter()
                .find(|target| target.id == target_id)
                .unwrap();
            let mut config = target.defaults.clone();
            config.optimizer = "prodigyopt".to_owned();
            config
                .advanced
                .insert("optimizerDCoef".to_owned(), json!(0.5));
            let options =
                TrainingExecutionOptions::for_config(&config, &target.kernel, &target.base_model)
                    .unwrap();
            let mapped = map_training_config_resolved(&config, &options).unwrap();
            assert_eq!(
                mapped.model_options.get("optimizerDCoef"),
                Some(&json!(0.5)),
                "{target_id}"
            );
        }
    }

    /// SW-7507: the engine config SceneWorks builds for an `adamw8bit` run resolves, through the
    /// engine's own resolver (the one both shared optimizer builders call), to 8-bit moments; every
    /// other choice stays FP32 (Prodigy would refuse Int8).
    ///
    /// *Mutation that reds this:* mapping `optimizer_precision` back to `Default::default()`.
    #[test]
    fn the_adamw8bit_choice_reaches_the_engine_as_8_bit_optimizer_state() {
        let registry = crate::training::builtin_training_targets();
        let target = registry
            .targets
            .iter()
            .find(|target| target.id == "z_image_turbo_lora")
            .unwrap();
        for (optimizer, expected) in [
            ("adamw8bit", OptimizerPrecision::Int8),
            ("adamw", OptimizerPrecision::Fp32),
            ("adam", OptimizerPrecision::Fp32),
            ("prodigyopt", OptimizerPrecision::Fp32),
            ("rose", OptimizerPrecision::Fp32),
        ] {
            let mut config = target.defaults.clone();
            config.optimizer = optimizer.to_owned();
            let mapped = map_training_config(&config).unwrap();
            assert_eq!(mapped.optimizer, optimizer);
            assert_eq!(
                gen_core_train::optimizer_precision_from_config(&mapped).unwrap(),
                expected,
                "{optimizer}"
            );
        }
    }

    /// A resume bundle named `name` carrying the engine's `optimizer` record (`None` writes a bundle
    /// without one).
    fn write_resume_bundle(dir: &Path, name: &str, optimizer: Option<&str>) {
        let mut metadata = json!({"step": "4", "update_idx": "4"});
        if let Some(optimizer) = optimizer {
            metadata["optimizer"] = json!(optimizer);
        }
        let header = serde_json::to_vec(&json!({
            "__metadata__": metadata,
            "factor": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
        }))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(0f32.to_le_bytes());
        std::fs::write(dir.join(name), bytes).unwrap();
    }

    /// SW-7507: a resumed `adamw8bit` run keeps the precision its saved state was written with. A
    /// run started before SW-7507 saved full-precision AdamW state (`optimizer` = `adamw`), so its
    /// resume resolves, through the engine's own resolver, to FP32 moments and to the config
    /// fingerprint that run recorded; 8-bit saved state stays 8-bit, and a fresh run keeps 8-bit.
    ///
    /// *Mutations that red this:* `keep_saved_optimizer_precision` returning before it reads the
    /// bundle (every resume then asks for 8-bit moments), or dropping to FP32 whatever the record
    /// says (8-bit state would then resume at FP32).
    #[test]
    fn a_resumed_adamw8bit_run_keeps_the_precision_its_state_was_saved_with() {
        let registry = crate::training::builtin_training_targets();
        let target = registry
            .targets
            .iter()
            .find(|target| target.id == "z_image_turbo_lora")
            .unwrap();
        let mut config = target.defaults.clone();
        config.optimizer = "adamw8bit".to_owned();
        let fresh = map_training_config(&config).unwrap();
        assert_eq!(fresh.optimizer_precision, OptimizerPrecision::Int8);
        let resolved = |resume: bool, bundles: &[(&str, Option<&str>)]| {
            let dir = tempfile::tempdir().unwrap();
            for (name, optimizer) in bundles {
                write_resume_bundle(dir.path(), name, *optimizer);
            }
            let mut engine = fresh.clone();
            engine.resume = resume;
            keep_saved_optimizer_precision(&mut engine, dir.path(), "style.safetensors")
                .map(|()| engine)
        };
        let precision = |engine: &EngineTrainingConfig| {
            gen_core_train::optimizer_precision_from_config(engine).unwrap()
        };

        // Full-precision saved state (the pre-SW-7507 adamw8bit run), and a bundle with no record.
        for optimizer in [Some("adamw"), None] {
            let engine =
                resolved(true, &[("style-step000004.resume.safetensors", optimizer)]).unwrap();
            assert_eq!(
                precision(&engine),
                OptimizerPrecision::Fp32,
                "{optimizer:?}"
            );
            let mut saved_run = fresh.clone();
            saved_run.resume = true;
            saved_run.optimizer_precision = OptimizerPrecision::Fp32;
            assert_eq!(
                gen_core_train::resume::training_config_fingerprint(&engine),
                gen_core_train::resume::training_config_fingerprint(&saved_run),
                "the fingerprint the saved run recorded"
            );
        }
        // The latest bundle decides: 8-bit state saved after an older full-precision one.
        let engine = resolved(
            true,
            &[
                ("style-step000002.resume.safetensors", Some("adamw")),
                ("style-step000004.resume.safetensors", Some("adamw_8bit")),
            ],
        )
        .unwrap();
        assert_eq!(precision(&engine), OptimizerPrecision::Int8);
        // A Wan MoE expert's bundle counts too.
        let engine = resolved(
            true,
            &[(
                "style-high_noise-step000004.resume.safetensors",
                Some("adamw"),
            )],
        )
        .unwrap();
        assert_eq!(precision(&engine), OptimizerPrecision::Fp32);
        // A resume with no saved state yet, and a fresh run beside old state, keep 8-bit.
        assert_eq!(
            precision(&resolved(true, &[]).unwrap()),
            OptimizerPrecision::Int8
        );
        let engine = resolved(
            false,
            &[("style-step000004.resume.safetensors", Some("adamw"))],
        )
        .unwrap();
        assert_eq!(precision(&engine), OptimizerPrecision::Int8);
        // An unreadable bundle is refused, not read as full precision.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("style-step000004.resume.safetensors"), b"x").unwrap();
        let mut engine = fresh.clone();
        engine.resume = true;
        assert!(
            keep_saved_optimizer_precision(&mut engine, dir.path(), "style.safetensors").is_err()
        );
    }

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
