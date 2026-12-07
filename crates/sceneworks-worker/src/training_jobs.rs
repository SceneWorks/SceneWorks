//! Native Rust adapter/control/full-base training jobs (epic 3039) — the training analog of
//! [`image_jobs`](crate::image_jobs)/[`video_jobs`](crate::video_jobs).
//!
//! Parses a `lora_train` job into the Rust-resolved [`TrainingPlan`], then either
//! validates it (dry run) or maps it onto a [`gen_core::TrainingRequest`] and drives
//! `crate::inference_runtime::load_trainer(id, &LoadSpec).train(req, on_progress)` — exactly as the
//! image path maps `ImageRequest` → `GenerationRequest` and calls `Generator::generate`.
//! The engine writes the requested artifact to the plan's `output.outputDir`; the API registers an
//! adapter, control overlay, or full model from the plan's `outputKind`, staged `manifestEntry`, and
//! files on disk, so the streamed `result` here is informational/UI only.
//!
//! Routing (sc-3049, sc-7817): the API sends native-trainable families
//! (`z_image_lora`/`sdxl_lora`/`kolors_lora`/`lens_lora`/`krea_lora`/`sd3_lora`/`wan_lora`/
//! `wan_moe_lora`/`ltx_mlx_lora`/`anima_lora`/`mage_flow_lora`/`qwen_image_2_1_lora`)
//! here (`jobs_store::training_job_is_mlx_eligible` on Mac, `…_is_candle_eligible` off-Mac).
//! `kolors_lora` joined the native trainers in sc-4732 (engine trainer sc-4568); `lens_lora` in
//! sc-5180; `krea_lora` in sc-7577/7578; `sd3_lora` (Large + MMDiT-X Medium training bases) in
//! sc-7884 (engine trainer sc-7883/7885). The dry-run validator is cross-platform. Real runs execute
//! in-process on MLX/macOS or Candle/Windows+Linux. At the sc-18479 inference pin the two registries
//! cover every advertised target; routing still checks the exact base/network cross-product and
//! unsupported combinations remain queued. There is no Python/torch training fallback.

use super::*;
use sceneworks_core::contracts::ExtraFields;
use sceneworks_core::file_lock::FileLock;
use sceneworks_core::training::body_losses::{body_loss_combination_refusal_resolved, BodyLoss};
use sceneworks_core::training::depth_anchoring::{
    depth_anchoring_combination_refusal_resolved, x0_decoder_for_trainer,
    DEPTH_ANCHORING_WEIGHT_KEY,
};
use sceneworks_core::training::face_losses::{
    face_loss_combination_refusal_resolved, FACE_LANDMARK_LOSS_WEIGHT_KEY, IDENTITY_LOSS_WEIGHT_KEY,
};
use sceneworks_core::training::latent_perceptual::{
    latent_loss_combination_refusal_resolved, latent_lpips_model_for_trainer, LATENT_LPIPS,
    VAE_ANCHOR,
};
use sceneworks_core::training::{
    ResolutionBucketConfig, TrainingPlan, GRADIENT_NOISE_ETA_KEY, RESOLUTION_BUCKETS_KEY,
    SUBJECT_MASK_LOSS_KEY, TRAINING_PLAN_VERSION, WEIGHT_NOISE_SIGMA_KEY,
};
#[cfg(all(test, native_lane))]
use sceneworks_core::training::{
    GRADIENT_NOISE_ETA_MAX, GRADIENT_NOISE_GAMMA_KEY, GRADIENT_NOISE_GAMMA_MAX,
};
use sceneworks_core::training_subject_masks::{
    lookup_subject_mask_for_image, read_subject_mask_index_at, subject_mask_relative_path,
    SubjectMaskLookup,
};
#[cfg(any(native_lane, test))]
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;

// epic 3720 (sc-3724): the backend-neutral training contract types come from `gen_core`, which is
// tensor-free and links on every target. The import is gated to the backends that actually run a
// trainer — macOS (mlx-gen) OR the candle Windows/CUDA + Linux/NVIDIA lane (sc-7817) — only so the
// non-training default build doesn't carry an unused-import warning.
#[cfg(native_lane)]
use gen_core::{
    CancelFlag, LoadSpec, LrSchedule, NetworkType, Precision, TrainingConfig, TrainingItem,
    TrainingOutput, TrainingProgress, TrainingRequest, WeightsSource,
};

/// Model-less terminal witness. Uses the exact production config mapper and pure contracts;
/// reads ONLY the frozen config JSON, never weights, tensors, registries or devices.
pub fn flux3_training_config_witness(plan: &TrainingPlan) -> Result<Value, String> {
    #[cfg(not(native_lane))]
    {
        let _ = plan;
        Err("unsupported: native training contracts are not enabled".to_owned())
    }
    #[cfg(native_lane)]
    {
        use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION, KERNELS};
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
        let target =
            sceneworks_core::training::flux3::target(plan.target.kernel == "flux3_klein_edit_lora");
        sceneworks_core::training::flux3::validate(&target, &plan.config)
            .map_err(|_| "witness config refused".to_owned())?;
        crate::flux3_snapshot_member(base, &base.join("config.json"), false)?;
        if std::fs::metadata(base.join("config.json"))
            .map_err(|_| "witness config is unavailable".to_owned())?
            .len()
            > 1024 * 1024
        {
            return Err("witness config exceeds bound".to_owned());
        }
        // Pre-download PLANNING witness: config-only metadata (no header/tensor reads), bound to
        // the catalog base model. Checkpoint identity is the post-download header resolution.
        let cfg = gen_core_flux3::Flux3MetadataConfig::from_dir(base)
            .and_then(|metadata| metadata.for_model(BASE_ID))
            .map_err(|_| "witness config JSON refused".to_owned())?;
        cfg.validate_supported()
            .map_err(|_| "witness release format refused".to_owned())?;
        gen_core_flux3::training::identity::validate_release_config(&cfg)
            .map_err(|_| "witness requires canonical undistilled graph".to_owned())?;
        let mut normalized = engine_training_config(plan).map_err(|error| error.to_string())?;
        normalized.resume = false;
        // Byte-identical to gen_core_flux3::training::identity::build; not a JS approximation.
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
        let targets =
            gen_core_flux3::training::lora_targets(&cfg.dit, &normalized.lora_target_modules)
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
}

/// Run a `lora_train` job: parse the resolved plan, then either validate it
/// (dry run, the default) or execute real training. The dry-run/execute split was
/// ported from the retired Python worker's `run_lora_train_job`.
pub(crate) async fn run_lora_train_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    admission: crate::admission::training::TrainingExecutionAdmission,
) -> WorkerResult<()> {
    let plan = parse_plan(&job.payload)?;
    let dry_run = job
        .payload
        .get("dryRun")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if dry_run {
        run_training_dry_run(api, settings, job, &plan).await
    } else {
        run_training_execution_with_admission(api, settings, job, &plan, admission).await
    }
}

/// Deserialize the Rust-resolved plan stamped into the job payload at submit time
/// (apps/rust-api training.rs). The plan round-trips through `TrainingPlan`, so a
/// payload missing/garbling it is a hard error (never a silent no-op).
pub(crate) fn parse_plan(payload: &JsonObject) -> WorkerResult<TrainingPlan> {
    let facts = serde_json::to_value(
        sceneworks_core::training::effective_training_targets_for_candle(!cfg!(
            target_os = "macos"
        )),
    )
    .expect("training catalog serializes");
    let validation_view =
        sceneworks_core::request_validation::trusted_training_plan_validation_view(payload);
    sceneworks_core::training::validate(
        "lora_train",
        &validation_view,
        facts.as_object().expect("catalog object"),
    )
    .map_err(WorkerError::Validation)?;

    let plan = payload.get("plan").ok_or_else(|| {
        WorkerError::InvalidPayload("Training job payload is missing a resolved plan.".to_owned())
    })?;
    serde_json::from_value(plan.clone())
        .map_err(|error| WorkerError::InvalidPayload(format!("Invalid training plan: {error}")))
}

/// Bind archived plans through the same catalog-backed portable policy as a submitted job.
/// Callers with only a `TrainingPlan` (rank processes and pre-launch checks) reconstruct its
/// envelope here, so native execution receives owner-resolved option facts once per preflight.
fn resolved_plan_options(
    plan: &TrainingPlan,
) -> WorkerResult<sceneworks_core::resolved_options::TrainingExecutionOptions> {
    let envelope = serde_json::json!({ "plan": plan });
    let authored = envelope
        .as_object()
        .expect("training envelope is an object");
    let control = plan.target.kernel == "krea_control";
    let job_type = if control {
        JobType::ControlTraining
    } else {
        JobType::LoraTrain
    };
    let facts = sceneworks_core::request_validation::facts_for_job(&job_type, authored);
    let kind = if control {
        "control_training"
    } else {
        "lora_train"
    };
    let validation_view =
        sceneworks_core::request_validation::trusted_training_plan_validation_view(authored);
    let resolved =
        sceneworks_core::request_validation::resolve_request(kind, &validation_view, &facts)
            .map_err(WorkerError::Validation)?;
    // Bind from the original plan so the engine still receives the API-derived checkpoint path.
    sceneworks_core::resolved_options::TrainingExecutionOptions::bind(authored, &resolved)
        .map_err(WorkerError::InvalidPayload)
}

/// Validate a resolved plan the way the Python `validate_training_plan` does:
/// reject an unknown plan version, an empty dataset, or missing dataset images.
/// Shared by the dry-run validator and the real run so both reject the same inputs.
pub(crate) fn validate_training_plan(settings: &Settings, plan: &TrainingPlan) -> WorkerResult<()> {
    if plan.plan_version != TRAINING_PLAN_VERSION {
        return Err(WorkerError::InvalidPayload(format!(
            "Unsupported training plan version {}; this worker understands version {}.",
            plan.plan_version, TRAINING_PLAN_VERSION
        )));
    }
    if plan.dataset.items.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Training plan dataset has no items to train on.".to_owned(),
        ));
    }
    normalize_app_managed_model_path(
        settings,
        &plan.target.base_model_path,
        "Training baseModelPath",
    )?;
    resolve_training_output_dir(settings, &plan.output.output_dir, "Training outputDir")?;
    // sc-8878 (F-076): the client-supplied `output.file_name` is joined under the confined
    // `output_dir` by the engine trainer (`TrainingRequest.file_name`), but only the preview-sample
    // stem was ever sanitized — a `../…`/absolute `file_name` would escape the confined output dir
    // and write the adapter anywhere the worker can. Confine it to a single plain path component
    // (no separators, no `..`, not absolute) with the same primitive the strict-control lanes use
    // for payload-supplied weight filenames (`safe_weight_filename`). Shared by the dry run and the
    // real run (both call this), so both reject the same forged filename before any join.
    safe_weight_filename(&plan.output.file_name, "Training fileName")?;
    // sc-24161: the T2I and edit kernels share one engine trainer (cap 10), so the engine floor
    // alone cannot tell an edit adapter trained under the T2I target from the intended one. The
    // kernel decides: an edit kernel needs references on every item, any other kernel on none.
    if let Some(message) = sceneworks_core::training::edit_pair_kernel_shape_error(
        &plan.target.kernel,
        plan.dataset
            .items
            .iter()
            .map(|item| item.reference_image_paths.len()),
    ) {
        return Err(WorkerError::InvalidPayload(message));
    }
    let mut missing = Vec::new();
    for item in &plan.dataset.items {
        let image_path = resolve_dataset_item_path(
            settings,
            &plan.dataset.root_path,
            &item.image_path,
            "Training dataset imagePath",
        )?;
        if !image_path.exists() {
            missing.push(image_path.display().to_string());
        }
        // An instruction-edit pair's ordered references (sc-24161) are dataset images too: confined
        // under the dataset root and required on disk, exactly like the target.
        for reference in &item.reference_image_paths {
            let reference_path = resolve_dataset_item_path(
                settings,
                &plan.dataset.root_path,
                reference,
                "Training dataset referenceImagePaths",
            )?;
            if !reference_path.exists() {
                missing.push(reference_path.display().to_string());
            }
        }
        // Resolve and validate the prepared-bundle contract here, but do not hash the source.
        // `preflight_training_run` materializes each distinct bundle exactly once into a private
        // verified snapshot and both dry-run validation and real training consume that snapshot.
        resolve_prepared_bundle_contract(settings, &plan.dataset.root_path, &item.extra)?;
    }
    if !missing.is_empty() {
        let preview = missing
            .iter()
            .take(3)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(WorkerError::InvalidPayload(format!(
            "{} dataset image(s) are missing on the worker, e.g. {preview}.",
            missing.len()
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PreparedBundleKey {
    source_path: PathBuf,
    expected_size: u64,
    expected_sha256: String,
}

#[derive(Clone, Debug)]
struct PreparedBundleContract {
    key: PreparedBundleKey,
}

/// Resolve the source path and stored receipt without reading the bundle. The source is confined
/// to the dataset root; the one content read happens later while copying into the private snapshot.
fn resolve_prepared_bundle_contract(
    settings: &Settings,
    dataset_root: &str,
    options: &ExtraFields,
) -> WorkerResult<Option<PreparedBundleContract>> {
    let Some(value) = options.get("ltxPreparedBundlePath") else {
        return Ok(None);
    };
    let raw = value.as_str().ok_or_else(|| {
        WorkerError::InvalidPayload(
            "Training item ltxPreparedBundlePath must be a string.".to_owned(),
        )
    })?;
    let source_path = resolve_dataset_item_path(
        settings,
        dataset_root,
        raw,
        "Training item ltxPreparedBundlePath",
    )?;
    if !source_path.is_file() {
        return Err(WorkerError::InvalidPayload(format!(
            "Training item ltxPreparedBundlePath must resolve to a regular safetensors file: {}.",
            source_path.display()
        )));
    }
    let expected_size = options
        .get("ltxPreparedBundleSize")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "Training item ltxPreparedBundleSize must be an unsigned integer.".to_owned(),
            )
        })?;
    let expected_sha256 = options
        .get("ltxPreparedBundleSha256")
        .and_then(Value::as_str)
        .filter(|digest| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        })
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "Training item ltxPreparedBundleSha256 must be a lowercase SHA-256 digest."
                    .to_owned(),
            )
        })?;
    Ok(Some(PreparedBundleContract {
        key: PreparedBundleKey {
            source_path,
            expected_size,
            expected_sha256: expected_sha256.to_owned(),
        },
    }))
}

#[cfg(test)]
type PreparedBundlePublishHook = dyn FnMut(&Path, &Path) -> std::io::Result<()> + Send + 'static;

const PREPARED_BUNDLE_DIRECTORY_PREFIX: &str = "prepared-bundles-";
const PREPARED_BUNDLE_OWNER_LOCK: &str = ".owner.lock";
const PREPARED_BUNDLE_COORDINATOR_LOCK: &str = ".prepared-bundles.lock";

/// Owns every verified prepared-bundle snapshot used by one preflight/run. Request paths point
/// inside `directory`; keeping this guard alive therefore keeps the exact verified copies alive.
#[derive(Default)]
pub(crate) struct PreparedTrainingInputs {
    directory: Option<tempfile::TempDir>,
    ownership_lock: Option<FileLock>,
    snapshots: BTreeMap<PreparedBundleKey, PathBuf>,
    cancel: Option<gen_core::CancelFlag>,
    #[cfg(test)]
    copy_checkpoint: Option<Box<dyn FnMut(PreparedBundleCheckpoint) -> WorkerResult<()> + Send>>,
    #[cfg(test)]
    materialization_count: usize,
    #[cfg(test)]
    after_publish: Option<Box<PreparedBundlePublishHook>>,
}

impl std::fmt::Debug for PreparedTrainingInputs {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedTrainingInputs")
            .field(
                "directory",
                &self.directory.as_ref().map(tempfile::TempDir::path),
            )
            .field("ownership_lock", &self.ownership_lock.is_some())
            .field("snapshots", &self.snapshots)
            .finish_non_exhaustive()
    }
}

fn owner_only_lock_file(path: &Path) -> WorkerResult<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let file = options.open(path).map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not open training input snapshot lock {}: {error}",
                path.display()
            ),
        ))
    })?;
    #[cfg(unix)]
    file.set_permissions(
        <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o600),
    )
    .map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not make training input snapshot lock owner-only {}: {error}",
                path.display()
            ),
        ))
    })?;
    Ok(file)
}

fn enforce_owner_only_directory(path: &Path) -> WorkerResult<()> {
    #[cfg(unix)]
    std::fs::set_permissions(
        path,
        <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700),
    )
    .map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not make training input snapshot directory owner-only {}: {error}",
                path.display()
            ),
        ))
    })?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Remove only crash leftovers that follow this module's naming/locking protocol. The caller holds
/// the parent coordinator lock, so a new set cannot be observed between directory creation and owner
/// lock acquisition. A contended owner lock identifies a live set and is always left alone.
fn reclaim_abandoned_prepared_bundle_sets(parent: &Path) -> WorkerResult<()> {
    for entry in std::fs::read_dir(parent).map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not inspect training input snapshot directory {}: {error}",
                parent.display()
            ),
        ))
    })? {
        let entry = entry?;
        if !entry.file_type()?.is_dir()
            || !entry
                .file_name()
                .to_string_lossy()
                .starts_with(PREPARED_BUNDLE_DIRECTORY_PREFIX)
        {
            continue;
        }
        let path = entry.path();
        let lock = match owner_only_lock_file(&path.join(PREPARED_BUNDLE_OWNER_LOCK)) {
            Ok(lock) => lock,
            // The active owner may have completed and removed its set after `read_dir` returned
            // this entry. That is a successful cleanup race, not a reclamation failure.
            Err(WorkerError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        match FileLock::try_exclusive(lock) {
            Ok(lock) => {
                // Windows will not remove a directory containing this open handle. Dropping the
                // acquired stale-set lock before deletion is therefore part of the contract; the
                // guard also releases with an explicit `LOCK_UN` (sc-22738).
                drop(lock);
                std::fs::remove_dir_all(&path).map_err(|error| {
                    WorkerError::Io(std::io::Error::new(
                        error.kind(),
                        format!(
                            "Could not reclaim abandoned training input snapshot {}: {error}",
                            path.display()
                        ),
                    ))
                })?;
            }
            Err(error) if sceneworks_core::file_lock::is_contended(&error) => {}
            Err(error) => {
                return Err(WorkerError::Io(std::io::Error::new(
                    error.kind(),
                    format!(
                        "Could not lock training input snapshot {} for reclamation: {error}",
                        path.display()
                    ),
                )));
            }
        }
    }
    Ok(())
}

fn create_prepared_bundle_directory(
    settings: &Settings,
) -> WorkerResult<(tempfile::TempDir, FileLock)> {
    let parent = settings.data_dir.join("cache").join("training-inputs");
    std::fs::create_dir_all(&parent).map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not create training input snapshot directory {}: {error}",
                parent.display()
            ),
        ))
    })?;
    enforce_owner_only_directory(&parent)?;

    let coordinator = owner_only_lock_file(&parent.join(PREPARED_BUNDLE_COORDINATOR_LOCK))?;
    let coordinator = FileLock::exclusive(coordinator).map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not coordinate training input snapshot creation under {}: {error}",
                parent.display()
            ),
        ))
    })?;
    reclaim_abandoned_prepared_bundle_sets(&parent)?;

    let mut builder = tempfile::Builder::new();
    builder.prefix(PREPARED_BUNDLE_DIRECTORY_PREFIX);
    #[cfg(unix)]
    builder
        .permissions(<std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700));
    let directory = builder.tempdir_in(&parent).map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not create private training input snapshot under {}: {error}",
                parent.display()
            ),
        ))
    })?;
    let ownership_lock =
        match owner_only_lock_file(&directory.path().join(PREPARED_BUNDLE_OWNER_LOCK)) {
            Ok(lock) => lock,
            Err(error) => {
                return finish_prepared_input_operation(
                    Err(error),
                    PreparedTrainingInputs {
                        directory: Some(directory),
                        ..PreparedTrainingInputs::default()
                    },
                );
            }
        };
    let ownership_lock = match FileLock::try_exclusive(ownership_lock) {
        Ok(lock) => lock,
        Err(error) => {
            let error = WorkerError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "Could not claim training input snapshot {}: {error}",
                    directory.path().display()
                ),
            ));
            return finish_prepared_input_operation(
                Err(error),
                PreparedTrainingInputs {
                    directory: Some(directory),
                    ..PreparedTrainingInputs::default()
                },
            );
        }
    };
    drop(coordinator);
    Ok((directory, ownership_lock))
}

impl PreparedTrainingInputs {
    fn resolve_model_options(
        &mut self,
        settings: &Settings,
        dataset_root: &str,
        options: &ExtraFields,
    ) -> WorkerResult<JsonObject> {
        let mut resolved = options
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<JsonObject>();
        let Some(contract) = resolve_prepared_bundle_contract(settings, dataset_root, options)?
        else {
            return Ok(resolved);
        };
        let snapshot_path = if let Some(path) = self.snapshots.get(&contract.key) {
            path.clone()
        } else {
            let path = self.materialize(settings, &contract)?;
            self.snapshots.insert(contract.key, path.clone());
            path
        };
        resolved.insert(
            "ltxPreparedBundlePath".to_owned(),
            Value::String(snapshot_path.display().to_string()),
        );
        Ok(resolved)
    }

    fn materialize(
        &mut self,
        settings: &Settings,
        contract: &PreparedBundleContract,
    ) -> WorkerResult<PathBuf> {
        if self.directory.is_none() {
            let (directory, ownership_lock) = create_prepared_bundle_directory(settings)?;
            self.directory = Some(directory);
            self.ownership_lock = Some(ownership_lock);
        }
        let directory = self.directory.as_ref().expect("directory created above");
        let ordinal = self.snapshots.len();
        let staged = directory.path().join(format!("{ordinal:06}.partial"));
        let final_path = directory.path().join(format!(
            "{ordinal:06}-{}.safetensors",
            contract.key.expected_sha256
        ));
        let cancel = self.cancel.as_ref();
        copy_and_verify_prepared_bundle(&contract.key, &staged, |checkpoint| {
            check_prepared_input_cancel(cancel)?;
            #[cfg(test)]
            if let Some(hook) = &mut self.copy_checkpoint {
                hook(checkpoint)?;
            }
            #[cfg(not(test))]
            let _ = checkpoint;
            check_prepared_input_cancel(cancel)
        })?;
        std::fs::rename(&staged, &final_path).map_err(|error| {
            WorkerError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "Could not atomically publish verified LTX prepared bundle {}: {error}",
                    final_path.display()
                ),
            ))
        })?;
        #[cfg(test)]
        {
            self.materialization_count += 1;
            if let Some(hook) = &mut self.after_publish {
                hook(&contract.key.source_path, &final_path).map_err(|error| {
                    WorkerError::Io(std::io::Error::new(
                        error.kind(),
                        format!("Prepared-bundle publish test hook failed: {error}"),
                    ))
                })?;
            }
        }
        Ok(final_path)
    }

    fn close(mut self) -> WorkerResult<()> {
        let Some(directory) = self.directory.take() else {
            return Ok(());
        };
        let path = directory.path().to_owned();
        let coordinator = owner_only_lock_file(
            &path
                .parent()
                .expect("tempdir_in always has its requested parent")
                .join(PREPARED_BUNDLE_COORDINATOR_LOCK),
        )
        .and_then(|lock| {
            FileLock::exclusive(lock).map_err(|error| {
                WorkerError::Io(std::io::Error::new(
                    error.kind(),
                    format!(
                        "Could not coordinate training input snapshot cleanup for {}: {error}",
                        path.display()
                    ),
                ))
            })
        });
        // The request/trainer is dropped by the caller; release our own lock handle as well before
        // attempting directory removal so Windows cannot reject deletion because of an open file.
        drop(self.ownership_lock.take());
        let removal = directory.close().map_err(|error| {
            WorkerError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "Could not remove private training input snapshot {}: {error}",
                    path.display()
                ),
            ))
        });
        match (coordinator, removal) {
            (Ok(lock), Ok(())) => {
                drop(lock);
                Ok(())
            }
            (Ok(lock), Err(error)) => {
                drop(lock);
                Err(error)
            }
            (Err(error), Ok(())) => Err(error),
            (Err(error), Err(removal)) => Err(training_error_with_prepared_cleanup(error, removal)),
        }
    }

    #[cfg(all(test, native_lane))]
    fn with_after_publish(
        hook: impl FnMut(&Path, &Path) -> std::io::Result<()> + Send + 'static,
    ) -> Self {
        Self {
            after_publish: Some(Box::new(hook)),
            ..Self::default()
        }
    }

    #[cfg(test)]
    fn root_path(&self) -> Option<&Path> {
        self.directory.as_ref().map(tempfile::TempDir::path)
    }
}

const PREPARED_INPUT_CANCEL_MESSAGE: &str = "LoRA training canceled before it started.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreparedBundleCheckpoint {
    Copy,
    Verify,
}

fn check_prepared_input_cancel(cancel: Option<&gen_core::CancelFlag>) -> WorkerResult<()> {
    if cancel.is_some_and(gen_core::CancelFlag::is_cancelled) {
        return Err(WorkerError::Canceled(
            PREPARED_INPUT_CANCEL_MESSAGE.to_owned(),
        ));
    }
    Ok(())
}

fn copy_and_verify_prepared_bundle(
    key: &PreparedBundleKey,
    staged_path: &Path,
    mut checkpoint: impl FnMut(PreparedBundleCheckpoint) -> WorkerResult<()>,
) -> WorkerResult<()> {
    let mut source = std::fs::File::open(&key.source_path).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "Could not read LTX prepared bundle {}: {error}.",
            key.source_path.display()
        ))
    })?;
    if !source.metadata()?.is_file() {
        return Err(WorkerError::InvalidPayload(format!(
            "Training item ltxPreparedBundlePath must resolve to a regular safetensors file: {}.",
            key.source_path.display()
        )));
    }
    let mut snapshot_options = std::fs::OpenOptions::new();
    snapshot_options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut snapshot_options, 0o600);
    let mut snapshot = snapshot_options.open(staged_path).map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not create staged LTX prepared bundle {}: {error}",
                staged_path.display()
            ),
        ))
    })?;
    let (actual_sha256, size) = sceneworks_core::hashing::try_sha256_reader_with(
        &mut source,
        |size, event| {
            if let sceneworks_core::hashing::ReadEvent::Before = event {
                checkpoint(PreparedBundleCheckpoint::Copy)?;
            }
            if let sceneworks_core::hashing::ReadEvent::After(chunk) = event {
                if chunk.is_empty() {
                    return Ok(());
                }
                let next = size.checked_add(chunk.len() as u64).ok_or_else(|| {
                    WorkerError::InvalidPayload(format!(
                        "Training item LTX prepared bundle byte count overflowed: {}.",
                        key.source_path.display()
                    ))
                })?;
                if next > key.expected_size {
                    return Err(WorkerError::InvalidPayload(format!(
                        "Training item LTX prepared bundle failed its stored size/SHA-256 integrity check: {}.",
                        key.source_path.display()
                    )));
                }
                snapshot.write_all(chunk).map_err(|error| {
                    WorkerError::Io(std::io::Error::new(
                        error.kind(),
                        format!(
                            "Could not write staged LTX prepared bundle {}: {error}",
                            staged_path.display()
                        ),
                    ))
                })?;
            }
            Ok(())
        },
        |error| {
            WorkerError::InvalidPayload(format!(
                "Could not read LTX prepared bundle {}: {error}.",
                key.source_path.display()
            ))
        },
    )?;
    snapshot.sync_all().map_err(|error| {
        WorkerError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "Could not sync staged LTX prepared bundle {}: {error}",
                staged_path.display()
            ),
        ))
    })?;
    checkpoint(PreparedBundleCheckpoint::Verify)?;
    if size != key.expected_size || actual_sha256 != key.expected_sha256 {
        return Err(WorkerError::InvalidPayload(format!(
            "Training item LTX prepared bundle failed its stored size/SHA-256 integrity check: {}.",
            key.source_path.display()
        )));
    }
    let metadata = snapshot.metadata()?;
    if !metadata.is_file() || metadata.len() != size {
        return Err(WorkerError::InvalidPayload(format!(
            "Verified LTX prepared bundle snapshot is not the expected regular file: {}.",
            staged_path.display()
        )));
    }
    drop(snapshot);
    Ok(())
}

fn training_error_with_prepared_cleanup(error: WorkerError, cleanup: WorkerError) -> WorkerError {
    let cleanup = cleanup.to_string();
    tracing::error!(cleanup = %cleanup, "Training input snapshot cleanup failed");
    let suffix =
        |detail: String| format!("{detail} Training input snapshot cleanup also failed: {cleanup}");
    match error {
        WorkerError::Io(error) => {
            WorkerError::Io(std::io::Error::new(error.kind(), suffix(error.to_string())))
        }
        WorkerError::Api {
            status,
            detail,
            code,
        } => WorkerError::Api {
            status,
            detail: suffix(detail),
            code,
        },
        WorkerError::InvalidPayload(detail) => WorkerError::InvalidPayload(suffix(detail)),
        WorkerError::ExternalLibraryUnavailable(detail) => {
            WorkerError::ExternalLibraryUnavailable(suffix(detail))
        }
        WorkerError::Engine(detail) => WorkerError::Engine(suffix(detail)),
        WorkerError::Canceled(detail) => WorkerError::Canceled(suffix(detail)),
        // These wrapped errors cannot be rebuilt with additional context. Keep the primary typed
        // error while the structured log above makes the cleanup failure independently observable.
        other => other,
    }
}

pub(crate) fn finish_prepared_input_operation<T>(
    operation: WorkerResult<T>,
    prepared_inputs: PreparedTrainingInputs,
) -> WorkerResult<T> {
    crate::combine_outcomes(
        operation,
        prepared_inputs.close(),
        training_error_with_prepared_cleanup,
    )
}

/// A fully mapped, weights-free training request. Both dry-run and real execution obtain this from
/// [`preflight_training_run`], so path resolution and plan-to-engine config mapping cannot drift.
#[cfg(native_lane)]
#[derive(Debug)]
pub(crate) struct PreparedTrainingRun {
    pub(crate) engine_id: &'static str,
    pub(crate) request: TrainingRequest,
    pub(crate) prepared_inputs: PreparedTrainingInputs,
}

#[cfg(native_lane)]
impl PreparedTrainingRun {
    /// Explicit dry-run cleanup so a Windows deletion failure is surfaced instead of being hidden
    /// by `TempDir`'s best-effort `Drop` cleanup.
    fn close(self) -> WorkerResult<()> {
        self.finish(Ok(()))
    }

    /// Drop the typed request before snapshot cleanup, preserving a primary operation error if the
    /// cleanup independently fails.
    pub(crate) fn finish<T>(self, operation: WorkerResult<T>) -> WorkerResult<T> {
        let Self {
            request,
            prepared_inputs,
            ..
        } = self;
        drop(request);
        finish_prepared_input_operation(operation, prepared_inputs)
    }
}

/// Fully owned, weights-free result. The no-backend build only validates and closes inputs.
#[cfg(native_lane)]
type TrainingPreflight = PreparedTrainingRun;
#[cfg(not(native_lane))]
type TrainingPreflight = ();

/// Synchronous entry point for native rank processes and metadata-only contract tests.
#[cfg(native_lane)]
pub(crate) fn preflight_training_run(
    settings: &Settings,
    plan: &TrainingPlan,
    masks_pending: bool,
) -> WorkerResult<TrainingPreflight> {
    preflight_training_run_with_inputs(
        settings,
        plan,
        masks_pending,
        PreparedTrainingInputs::default(),
    )
}

fn preflight_training_run_with_inputs(
    settings: &Settings,
    plan: &TrainingPlan,
    masks_pending: bool,
    mut prepared_inputs: PreparedTrainingInputs,
) -> WorkerResult<TrainingPreflight> {
    #[cfg(native_lane)]
    {
        validate_training_plan(settings, plan)?;
        let options = resolved_plan_options(plan)?;
        let engine_id = validate_training_target_config_resolved(plan, &options)?;
        let request = match training_request_from_plan_resolved(
            settings,
            plan,
            &mut prepared_inputs,
            masks_pending,
            &options,
        ) {
            Ok(request) => request,
            Err(error) => return finish_prepared_input_operation(Err(error), prepared_inputs),
        };
        if let Err(error) = validate_weights_free_training_request(plan, engine_id, &request) {
            drop(request);
            return finish_prepared_input_operation(Err(error), prepared_inputs);
        }
        Ok(PreparedTrainingRun {
            engine_id,
            request,
            prepared_inputs,
        })
    }
    #[cfg(not(native_lane))]
    {
        validate_training_plan(settings, plan)?;
        let options = resolved_plan_options(plan)?;
        validate_training_target_config_resolved(plan, &options)?;
        preflight_subject_mask_paths_resolved(settings, plan, masks_pending, &options)?;
        // This build cannot construct a typed engine request, but it still verifies each stored
        // prepared-bundle receipt exactly once before accepting a dry-run plan.
        let operation = (|| {
            for item in &plan.dataset.items {
                prepared_inputs.resolve_model_options(
                    settings,
                    &plan.dataset.root_path,
                    &item.extra,
                )?;
            }
            Ok(())
        })();
        finish_prepared_input_operation(operation, prepared_inputs)
    }
}

fn finish_training_preflight<T>(
    prepared: TrainingPreflight,
    operation: WorkerResult<T>,
) -> WorkerResult<T> {
    #[cfg(native_lane)]
    {
        prepared.finish(operation)
    }
    #[cfg(not(native_lane))]
    {
        let () = prepared;
        operation
    }
}

/// Own the completed snapshots separately from the heartbeat task's unit result.
/// Its error/cancel teardown discards task outputs. Keeping ownership here lets
/// the async caller explicitly merge cleanup errors with its primary failure.
/// If that caller is dropped, the last owner cleans any unclaimed completed set.
#[derive(Default)]
struct TrainingPreflightHandoff(std::sync::Mutex<Option<TrainingPreflight>>);
impl TrainingPreflightHandoff {
    fn take(&self) -> Option<TrainingPreflight> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}
impl Drop for TrainingPreflightHandoff {
    fn drop(&mut self) {
        if let Some(prepared) = self
            .0
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            if let Err(error) = finish_training_preflight(prepared, Ok(())) {
                tracing::error!(event = "training_preflight_abandoned_cleanup_failed", %error,
                    "could not remove unclaimed training input snapshots");
            }
        }
    }
}

async fn preflight_training_run_async(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    plan: &TrainingPlan,
    masks_pending: bool,
) -> WorkerResult<TrainingPreflight> {
    let owned_settings = settings.clone();
    let owned_plan = plan.clone();
    preflight_training_run_async_using(api, settings, job_id, move |cancel| {
        preflight_training_run_with_inputs(
            &owned_settings,
            &owned_plan,
            masks_pending,
            PreparedTrainingInputs {
                cancel: Some(cancel),
                ..Default::default()
            },
        )
    })
    .await
}

async fn preflight_training_run_async_using(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    prepare: impl FnOnce(gen_core::CancelFlag) -> WorkerResult<TrainingPreflight> + Send + 'static,
) -> WorkerResult<TrainingPreflight> {
    let cancel = gen_core::CancelFlag::new();
    let handoff = std::sync::Arc::new(TrainingPreflightHandoff::default());
    let task_handoff = handoff.clone();
    let task_cancel = cancel.clone();
    let task = crate::load_progress::spawn_blocking(move || {
        prepare(task_cancel.clone()).and_then(|prepared| {
            if let Err(error) = check_prepared_input_cancel(Some(&task_cancel)) {
                return finish_training_preflight(prepared, Err(error));
            }
            #[cfg(native_lane)]
            let prepared = {
                let mut prepared = prepared;
                prepared.request.cancel = task_cancel;
                prepared
            };
            *task_handoff
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(prepared);
            Ok(())
        })
    });
    let outcome = run_blocking_with_heartbeat(
        api,
        settings,
        job_id,
        Some(cancel.clone()),
        PREPARED_INPUT_CANCEL_MESSAGE,
        "Training input preflight",
        no_cancel_ack(),
        task,
    )
    .await;
    match (outcome, handoff.take()) {
        (Ok(()), Some(prepared)) => match check_prepared_input_cancel(Some(&cancel)) {
            Ok(()) => Ok(prepared),
            Err(error) => finish_training_preflight(prepared, Err(error)),
        },
        (Err(error), Some(prepared)) => finish_training_preflight(prepared, Err(error)),
        (Err(error), None) => Err(error),
        (Ok(()), None) => Err(WorkerError::Engine(
            "Training input preflight returned no result.".to_owned(),
        )),
    }
}

#[cfg(test)]
fn validate_training_target_config(plan: &TrainingPlan) -> WorkerResult<&'static str> {
    let options = test_plan_options(plan)?;
    validate_training_target_config_resolved(plan, &options)
}

fn validate_training_target_config_resolved(
    plan: &TrainingPlan,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<&'static str> {
    let common = &options.common;
    let ltx_workflow = options
        .ltx_workflow
        .as_ref()
        .map(|field| field.value.as_str());
    // Keep the f64 JSON contract and native f32 execution boundary explicit: values
    // that would overflow or underflow during conversion refuse before a request is built.
    sceneworks_core::training::training_alpha_f32(&plan.config.alpha)
        .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    if sceneworks_core::training::flux3::KERNELS.contains(&plan.target.kernel.as_str()) {
        let target =
            sceneworks_core::training::flux3::target(plan.target.kernel == "flux3_klein_edit_lora");
        if plan.target.base_model != target.base_model
            || plan.target.base_model_repo != target.base_model_repo
        {
            return Err(WorkerError::InvalidPayload(
                "FLUX.3 training requires the publisher base identity.".to_owned(),
            ));
        }
        sceneworks_core::training::validate_training_config_for_target(&target, &plan.config)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    }
    if plan.target.kernel == "moss_image_lora" {
        let target = sceneworks_core::training::builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| {
                target.kernel == plan.target.kernel && target.base_model == plan.target.base_model
            })
            .ok_or_else(|| {
                WorkerError::InvalidPayload("MOSS training target is not registered.".to_owned())
            })?;
        sceneworks_core::training::validate_training_config_for_target(&target, &plan.config)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    }
    let engine_id = engine_trainer_id_for(&plan.target.kernel, &plan.target.base_model)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "No native trainer for kernel '{}' (base model '{}').",
                plan.target.kernel, plan.target.base_model
            ))
        })?;
    let descriptor = crate::inference_runtime::trainer_descriptor(engine_id).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "Native trainer '{engine_id}' is not registered in this worker runtime."
        ))
    })?;
    if plan.target.kernel == "moss_image_lora" {
        sceneworks_core::training::moss_training_seed(plan.config.seed)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    }
    let base_model = plan.target.base_model.as_str();
    let network_type = common.network_type.to_ascii_lowercase();
    let supported = match network_type.as_str() {
        "lora" => descriptor.supports_lora,
        "lokr" => descriptor.supports_lokr,
        "control" => descriptor.supports_control,
        "full" => descriptor.supports_full_finetune,
        _ => false,
    };
    if !supported {
        return Err(WorkerError::InvalidPayload(format!(
            "Native trainer '{engine_id}' does not support networkType '{network_type}'."
        )));
    }

    // Epic 2123 weight noising (sc-24826): perturbs adapter factors only, so it is refused for a
    // full base fine-tune (E5), and refused for any trainer whose descriptor does not declare it
    // (E3) — before any load, on both the dry and the real path.
    let weight_noise_sigma = common.weight_noise_sigma;
    if weight_noise_sigma > 0.0 {
        if network_type == "full" {
            return Err(WorkerError::InvalidPayload(format!(
                "Weight noise ({WEIGHT_NOISE_SIGMA_KEY}) perturbs adapter weights only and cannot \
                 be combined with networkType 'full'."
            )));
        }
        if !descriptor.techniques.weight_noise {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not support weight noise \
                 ({WEIGHT_NOISE_SIGMA_KEY})."
            )));
        }
    }

    // Epic 2123 gradient noise (sc-24827): same contract — adapter gradients only (refused for a
    // full base fine-tune, E5) and only on a trainer that declares it (E3). Gamma is read strictly
    // even while eta is off, so a malformed value never silently maps to the default.
    let gradient_noise_eta = common.gradient_noise_eta;
    if gradient_noise_eta > 0.0 {
        if network_type == "full" {
            return Err(WorkerError::InvalidPayload(format!(
                "Gradient noise ({GRADIENT_NOISE_ETA_KEY}) perturbs adapter gradients only and \
                 cannot be combined with networkType 'full'."
            )));
        }
        if !descriptor.techniques.gradient_noise {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not support gradient noise \
                 ({GRADIENT_NOISE_ETA_KEY})."
            )));
        }
    }

    // Epic 2123 depth anchoring (sc-2125): strictly parsed (the same parser the API validates
    // with), refused for any trainer whose descriptor does not declare it (E3) or whose latent
    // family has no cataloged tiny x0 decoder — before any load, on both the dry and the real path.
    // Whether the auxiliary weights are installed is checked where the request is built
    // (`apply_depth_anchoring`), which has the data dir.
    if options.depth_anchoring.is_some() {
        if !descriptor.techniques.depth_anchoring {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not support depth anchoring \
                 ({DEPTH_ANCHORING_WEIGHT_KEY})."
            )));
        }
        if x0_decoder_for_trainer(engine_id).is_none() {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' has no x0 decoder for depth anchoring \
                 ({DEPTH_ANCHORING_WEIGHT_KEY})."
            )));
        }
        if let Some(reason) = depth_anchoring_combination_refusal_resolved(
            base_model,
            common.full_finetune,
            ltx_workflow,
        ) {
            return Err(combination_refused(DEPTH_ANCHORING_WEIGHT_KEY, reason));
        }
    }

    // Epic 2123 body losses (sc-24832): strictly parsed (the API's parser); each enabled loss is
    // refused for a trainer whose descriptor does not declare it (E3), whose latent family has no
    // cataloged tiny x0 decoder, or whose frozen model is not cataloged — before any load, on both
    // the dry and the real path. Installation is checked where the request is built
    // (`apply_body_losses`).
    let body = &options.body_losses;
    for loss in BodyLoss::ALL {
        if body.schedule(loss).is_none() {
            continue;
        }
        let key = loss.weight_key();
        let declared = match loss {
            BodyLoss::Proportion => descriptor.techniques.body_proportion_loss,
            BodyLoss::Shape => descriptor.techniques.body_shape_loss,
            BodyLoss::Normal => descriptor.techniques.normal_loss,
        };
        if !declared {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not support the {} ({key}).",
                loss.label()
            )));
        }
        if x0_decoder_for_trainer(engine_id).is_none() {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' has no tiny x0 decoder for the {} ({key}).",
                loss.label()
            )));
        }
        if !loss.weights_cataloged() {
            return Err(WorkerError::InvalidPayload(format!(
                "The {} ({key}) needs a frozen model that is not in the model catalog yet.",
                loss.label()
            )));
        }
        if let Some(reason) =
            body_loss_combination_refusal_resolved(base_model, common.full_finetune, ltx_workflow)
        {
            return Err(combination_refused(&key, reason));
        }
    }
    // Epic 2123 face losses (sc-24831): the ArcFace identity and FaceMesh landmark losses ride the
    // same decoded-x0 path as depth anchoring, so they are refused the same way — strictly parsed
    // (the API's parser), refused for a trainer that does not declare them (E3) or whose latent
    // family has no cataloged tiny x0 decoder. Installation is checked by `apply_face_losses`.
    let identity = &options.identity_loss;
    let landmark = &options.face_landmark_loss;
    for (enabled, declared, name, label, key) in [
        (
            identity.is_some(),
            descriptor.techniques.identity_loss,
            "the identity loss",
            "The identity loss",
            IDENTITY_LOSS_WEIGHT_KEY,
        ),
        (
            landmark.is_some(),
            descriptor.techniques.face_landmark_loss,
            "the face-landmark loss",
            "The face-landmark loss",
            FACE_LANDMARK_LOSS_WEIGHT_KEY,
        ),
    ] {
        if !enabled {
            continue;
        }
        if !declared {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not support {name} ({key})."
            )));
        }
        if x0_decoder_for_trainer(engine_id).is_none() {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' has no x0 decoder for {name} ({key})."
            )));
        }
        if let Some(reason) = face_loss_combination_refusal_resolved(
            base_model,
            common.full_finetune,
            ltx_workflow,
            label,
        ) {
            return Err(combination_refused(key, reason));
        }
    }
    // Epic 2123 latent-space perceptual losses (sc-24833): strictly parsed (the API's parser),
    // refused for a trainer whose descriptor does not declare the technique (E3), and — VAE anchor
    // — for a family with no cataloged tiny x0 decoder / — E-LatentLPIPS — for a family with no
    // published weights. Installed weights are checked in `apply_latent_perceptual`.
    preflight_latent_perceptual(plan, engine_id, &descriptor.techniques, options)?;

    // Epic 2123 multi-resolution buckets (sc-2127): a malformed list is a typed payload error (never
    // a silent single-resolution run), and a trainer whose descriptor does not declare bucket support
    // refuses it (E3) — before any load, on both the dry and the real path.
    let buckets = &options.buckets;
    if matches!(buckets, Some(ResolutionBucketConfig::AspectRatio(_)))
        && plan.target.kernel != "moss_image_lora"
    {
        return Err(WorkerError::InvalidPayload(
            "Width/height buckets require a MOSS training target; this trainer supports square buckets only."
                .to_owned(),
        ));
    }
    if buckets.is_some() && !descriptor.techniques.resolution_buckets {
        return Err(WorkerError::InvalidPayload(format!(
            "Native trainer '{engine_id}' does not support multi-resolution buckets \
             ({RESOLUTION_BUCKETS_KEY})."
        )));
    }

    // Epic 2123 subject-masked loss (sc-24828): malformed weights are refused here exactly as at
    // submit time (one shared reader), and a trainer whose descriptor does not declare the
    // technique is refused before any load (E3). Per-image mask coverage is checked by
    // `preflight_subject_mask_paths`, which needs the dataset on disk.
    if options.subject_mask_loss_weights.is_some() && !descriptor.techniques.subject_mask_loss {
        return Err(WorkerError::InvalidPayload(format!(
            "Native trainer '{engine_id}' does not support subject-masked loss \
             ({SUBJECT_MASK_LOSS_KEY})."
        )));
    }

    if descriptor.backend != "candle" {
        return Ok(engine_id);
    }
    let kernel = plan.target.kernel.as_str();
    if !matches!(
        kernel,
        "anima_lora" | "kolors_lora" | "sd3_lora" | "wan_lora" | "wan_moe_lora"
    ) {
        return Ok(engine_id);
    }
    let dtype = common.train_dtype.to_ascii_lowercase();
    if !matches!(dtype.as_str(), "bf16" | "f32") {
        return Err(WorkerError::InvalidPayload(format!(
            "Candle trainer '{engine_id}' supports mixedPrecision bf16 or f32, not '{dtype}'."
        )));
    }
    let checkpointing = common.gradient_checkpointing;
    let resume = common.resume;
    let sample_every = common.sample_every;
    if resume {
        return Err(WorkerError::InvalidPayload(format!(
            "Candle trainer '{engine_id}' does not support resume."
        )));
    }
    if matches!(kernel, "anima_lora" | "kolors_lora" | "sd3_lora") && checkpointing {
        return Err(WorkerError::InvalidPayload(format!(
            "Candle trainer '{engine_id}' does not support gradient checkpointing."
        )));
    }
    let preview_supported = kernel == "wan_moe_lora" && plan.target.base_model == "wan_2_2_t2v_14b";
    if sample_every > 0 && !preview_supported {
        return Err(WorkerError::InvalidPayload(format!(
            "Candle trainer '{engine_id}' does not support in-training previews."
        )));
    }
    if kernel == "anima_lora" && dtype != "bf16" {
        return Err(WorkerError::InvalidPayload(
            "Candle Anima training requires mixedPrecision=bf16.".to_owned(),
        ));
    }
    Ok(engine_id)
}

#[cfg(all(native_lane, test))]
fn training_request_from_plan(
    settings: &Settings,
    plan: &TrainingPlan,
    prepared_inputs: &mut PreparedTrainingInputs,
    masks_pending: bool,
) -> WorkerResult<TrainingRequest> {
    let options = test_plan_options(plan)?;
    training_request_from_plan_resolved(settings, plan, prepared_inputs, masks_pending, &options)
}

#[cfg(native_lane)]
fn training_request_from_plan_resolved(
    settings: &Settings,
    plan: &TrainingPlan,
    prepared_inputs: &mut PreparedTrainingInputs,
    masks_pending: bool,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<TrainingRequest> {
    let moss_seed = if plan.target.kernel == "moss_image_lora" {
        Some(
            sceneworks_core::training::moss_training_seed(plan.config.seed)
                .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?,
        )
    } else {
        None
    };
    // Iris depth / restoration (sc-25687 / sc-25688): an item is an image plus its task sidecar(s),
    // resolved under the dataset root; the engine options bag is the only `model_options` key.
    if let Some(objective) =
        crate::iris_task_training::task_objective(&plan.target.kernel, &plan.target.base_model)
    {
        let root = PathBuf::from(&plan.dataset.root_path);
        let items = plan
            .dataset
            .items
            .iter()
            .map(|item| {
                let image = resolve_dataset_item_path(
                    settings,
                    &plan.dataset.root_path,
                    &item.image_path,
                    "Training dataset imagePath",
                )?;
                crate::iris_task_training::task_item(objective, &root, image, &item.extra)
                    .map_err(WorkerError::InvalidPayload)
            })
            .collect::<WorkerResult<Vec<_>>>()?;
        return Ok(TrainingRequest {
            items,
            config: crate::iris_task_training::shape_task_config_resolved(
                finalize_training_config(
                    map_training_config_resolved(&plan.config, options)?,
                    plan,
                ),
                objective,
                &options.model_options_wire,
            ),
            output_dir: resolve_training_output_dir(
                settings,
                &plan.output.output_dir,
                "Training outputDir",
            )?,
            file_name: plan.output.file_name.clone(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        });
    }
    // Subject-masked loss (sc-24828): one mask path per item when on (refused here, naming the
    // images, when any lacks a non-empty mask); `None` keeps every item mask-free.
    let mask_paths = preflight_subject_mask_paths_resolved(settings, plan, masks_pending, options)?;
    let items = plan
        .dataset
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            Ok(TrainingItem {
                subject_mask_path: mask_paths.as_ref().map(|paths| paths[index].clone()),
                image_path: resolve_dataset_item_path(
                    settings,
                    &plan.dataset.root_path,
                    &item.image_path,
                    "Training dataset imagePath",
                )?,
                caption: item.caption.clone(),
                control_image_path: item
                    .control_image_path
                    .as_ref()
                    .map(|path| {
                        resolve_dataset_item_path(
                            settings,
                            &plan.dataset.root_path,
                            path,
                            "Training dataset controlImagePath",
                        )
                    })
                    .transpose()?,
                model_options: prepared_inputs.resolve_model_options(
                    settings,
                    &plan.dataset.root_path,
                    &item.extra,
                )?,
                // Instruction-edit pairs (sc-24161): the ORDERED references resolve under the
                // dataset root exactly like the target image, in plan order — the engine numbers
                // them, so the order is semantic. Empty for every captioned/control item.
                reference_image_paths: item
                    .reference_image_paths
                    .iter()
                    .map(|path| {
                        resolve_dataset_item_path(
                            settings,
                            &plan.dataset.root_path,
                            path,
                            "Training dataset referenceImagePaths",
                        )
                    })
                    .collect::<WorkerResult<Vec<_>>>()?,
            })
        })
        .collect::<WorkerResult<Vec<_>>>()?;
    let mut config = engine_training_config_resolved(plan, options)?;
    if let Some(seed) = moss_seed {
        config.seed = seed;
        match settings.requested_gpu_memory_limit()? {
            sceneworks_core::app_paths::GpuMemoryLimitRequest::Bytes(bytes) => {
                config.memory_limit_bytes = (bytes != 0).then_some(bytes);
                config.memory_limit_fraction = None;
            }
            sceneworks_core::app_paths::GpuMemoryLimitRequest::Fraction(fraction) => {
                config.memory_limit_bytes = None;
                config.memory_limit_fraction = Some(fraction);
            }
        }
    }
    apply_depth_anchoring_resolved(settings, plan, &mut config, options)?;
    apply_body_losses_resolved(settings, plan, &mut config, options)?;
    apply_face_losses_resolved(settings, plan, &mut config, options)?;
    apply_latent_perceptual_resolved(settings, plan, &mut config, options)?;
    apply_training_adapter_resolved(settings, &mut config, options)?;
    // The weights were validated by `validate_training_target_config` (same reader), so a
    // malformed value is already refused; this propagates rather than defaulting regardless.
    config.subject_mask_loss = options
        .subject_mask_loss_weights
        .map(|(background, subject)| gen_core::SubjectMaskLoss {
            background_weight: background as f32,
            subject_weight: subject as f32,
        });
    Ok(TrainingRequest {
        items,
        config,
        output_dir: resolve_training_output_dir(
            settings,
            &plan.output.output_dir,
            "Training outputDir",
        )?,
        file_name: plan.output.file_name.clone(),
        trigger_words: plan.output.trigger_words.clone(),
        cancel: CancelFlag::new(),
    })
}

/// Map a trainer `validate` failure to a worker error class by WHAT failed, not by which call hit
/// it. Every trainer loads its base lazily (MLX `LazyTrainer`, sc-2124; candle, sc-7817), so a
/// base-load failure — a backend/device error, a missing tensor, an I/O error — can surface from
/// `validate` (custom `lora_target_modules` validate on the loaded base) as well as from `train`,
/// and it is an engine failure (`Engine`, as `train` maps it), never a rejected plan. Only the
/// plan-refusal variants (`Unsupported`, `GeometryRefused`, and the floors' contextual `Msg`) are
/// `InvalidPayload`.
#[cfg(native_lane)]
fn trainer_validate_error(engine_id: &str, error: gen_core::Error) -> WorkerError {
    match error {
        gen_core::Error::Unsupported(_)
        | gen_core::Error::GeometryRefused { .. }
        | gen_core::Error::WholeJobWorkRefused(_)
        | gen_core::Error::Msg(_) => crate::provider_error(error, |error| {
            WorkerError::InvalidPayload(format!("{engine_id} trainer rejected the plan: {error}"))
        }),
        gen_core::Error::Backend(_)
        | gen_core::Error::MissingTensor(_)
        | gen_core::Error::Io(_)
        | gen_core::Error::ProviderPoisoned(_) => {
            crate::generation_error(&format!("{engine_id} trainer load failed"), error)
        }
        gen_core::Error::ProcessPoisoned(detail) => WorkerError::ProcessPoisoned(detail),
        gen_core::Error::Canceled => crate::generation_error("training failed", error),
    }
}

#[cfg(native_lane)]
fn validate_weights_free_training_request(
    plan: &TrainingPlan,
    engine_id: &str,
    request: &TrainingRequest,
) -> WorkerResult<()> {
    let descriptor = crate::inference_runtime::trainer_descriptor(engine_id).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "Native trainer '{engine_id}' is not registered in this worker runtime."
        ))
    })?;
    if engine_id == "flux3_klein_base" {
        gen_core_flux3::training::options::TrainingOptions::parse(request).map_err(|error| {
            crate::provider_error(error, |error| {
                WorkerError::InvalidPayload(error.to_string())
            })
        })?;
    }
    gen_core_train::validate_control_request(&descriptor, request).map_err(|error| {
        crate::provider_error(error, |error| {
            WorkerError::InvalidPayload(format!("{engine_id} trainer rejected the plan: {error}"))
        })
    })?;
    gen_core_train::validate_full_finetune_request(&descriptor, request).map_err(|error| {
        crate::provider_error(error, |error| {
            WorkerError::InvalidPayload(format!("{engine_id} trainer rejected the plan: {error}"))
        })
    })?;
    // Epic 2123: the engine's own technique floor over the fully mapped request (weight / gradient
    // noise, schedule shape, declared support, aux model directories present), so the worker
    // refuses exactly what the trainer would — before any model load.
    gen_core_train::validate_training_techniques(&descriptor, request).map_err(|error| {
        crate::provider_error(error, |error| {
            WorkerError::InvalidPayload(format!("{engine_id} trainer rejected the plan: {error}"))
        })
    })?;
    // Instruction-edit pairs (sc-24161): a trainer that cannot take references refuses an edit
    // dataset typed, and an edit trainer refuses mixed/over-cap/control+edit items — before load.
    gen_core_train::validate_edit_request(&descriptor, request).map_err(|error| {
        crate::provider_error(error, |error| {
            WorkerError::InvalidPayload(format!("{engine_id} trainer rejected the plan: {error}"))
        })
    })?;

    if plan.target.base_model == "ltx_2_5" {
        #[cfg(target_os = "macos")]
        runtime_macos::converters::ltx::training::validate_ltx25_training_request(request)
            .map_err(|error| {
                crate::provider_error(error, |error| {
                    WorkerError::InvalidPayload(format!(
                        "{engine_id} trainer rejected the LTX-2.5 plan before model load: {error}"
                    ))
                })
            })?;
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        runtime_cuda::converters::ltx::training::validate_ltx25_training_request(request).map_err(
            |error| {
                crate::provider_error(error, |error| {
                    WorkerError::InvalidPayload(format!(
                        "{engine_id} trainer rejected the LTX-2.5 plan before model load: {error}"
                    ))
                })
            },
        )?;
    }

    validate_new_family_request(plan, engine_id, request)?;
    Ok(())
}

/// Normalize a free-form training config string through the linked runtime bundle's shared
/// training vocabulary helper (macOS MLX or Candle CUDA).
#[cfg(native_lane)]
fn normalize_training_cfg(value: &str) -> String {
    #[cfg(target_os = "macos")]
    {
        runtime_macos::media::train::vocab::normalize_cfg(value)
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        runtime_cuda::media::train::flow_match::normalize_cfg(value)
    }
}

/// Validate the exact weights-free contract shared by the new native families through the linked
/// runtime bundle's shared training validator (`runtime_macos::media::train::vocab` on macOS,
/// `runtime_cuda::media::train::flow_match` on CUDA). SD3 deliberately extends only the
/// timestep-type set with `default`/`logit_normal`; all other flow families use the shared
/// four-value set.
#[cfg(native_lane)]
fn validate_new_family_request(
    plan: &TrainingPlan,
    engine_id: &str,
    request: &TrainingRequest,
) -> WorkerResult<()> {
    if !matches!(
        plan.target.kernel.as_str(),
        "anima_lora" | "kolors_lora" | "sd3_lora" | "wan_lora" | "wan_moe_lora"
    ) {
        return Ok(());
    }
    // The owner-resolved training options were bound before this engine request was built.
    // Present wrong-type values are refused at that boundary, including legacy plans.
    if request
        .items
        .iter()
        .any(|item| item.control_image_path.is_some())
    {
        return Err(WorkerError::InvalidPayload(format!(
            "Native trainer '{engine_id}' does not consume per-item control/source images."
        )));
    }

    if plan.target.kernel == "kolors_lora" {
        let timestep = normalize_training_cfg(&request.config.timestep_type);
        let bias = normalize_training_cfg(&request.config.timestep_bias);
        let loss = normalize_training_cfg(&request.config.loss_type);
        if timestep != "sigmoid" || bias != "high_noise" || !matches!(loss.as_str(), "mse" | "l2") {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' uses its fixed sigmoid/high_noise DDPM schedule and \
                 MSE objective; timestepType '{}', timestepBias '{}', lossType '{}' are not consumed.",
                request.config.timestep_type,
                request.config.timestep_bias,
                request.config.loss_type
            )));
        }
    }

    let mut normalized = request.clone();
    if normalized.config.full_finetune && normalized.config.rank == 0 {
        // Mage full tuning has no adapter rank; its provider applies this same normalization before
        // running the otherwise-identical flow config validator.
        normalized.config.rank = 1;
    }
    if plan.target.kernel == "sd3_lora" {
        let timestep = normalize_training_cfg(&normalized.config.timestep_type);
        if !matches!(
            timestep.as_str(),
            "default" | "logit_normal" | "sigmoid" | "linear" | "uniform" | "weighted"
        ) {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not recognize timestepType '{}'.",
                request.config.timestep_type
            )));
        }
        // The pinned shared validator owns optimizer/bias/loss and the common timestep set. Map
        // SD3's two intentional extensions onto a common value only after validating the original.
        normalized.config.timestep_type = "sigmoid".to_owned();
    }
    let label = format!("{engine_id} trainer");
    #[cfg(target_os = "macos")]
    {
        runtime_macos::media::train::vocab::validate_common_request(&label, &normalized)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        runtime_cuda::media::train::flow_match::validate_flow_match_request(&normalized, &label)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))
    }
}

#[cfg(all(test, native_lane))]
fn preflight_string(advanced: &JsonObject, key: &str, default: &str) -> WorkerResult<String> {
    sceneworks_core::training::preflight_string(advanced, key, default)
        .map_err(|error| WorkerError::InvalidPayload(error.detail))
}

#[cfg(all(test, native_lane))]
fn preflight_bool(advanced: &JsonObject, key: &str, default: bool) -> WorkerResult<bool> {
    sceneworks_core::training::preflight_bool(advanced, key, default)
        .map_err(|error| WorkerError::InvalidPayload(error.detail))
}

#[cfg(all(test, native_lane))]
fn preflight_u32(advanced: &JsonObject, key: &str, default: u32) -> WorkerResult<u32> {
    sceneworks_core::training::preflight_u32(advanced, key, default)
        .map_err(|error| WorkerError::InvalidPayload(error.detail))
}

#[cfg(all(test, native_lane))]
fn preflight_f32(advanced: &JsonObject, key: &str, default: f32) -> WorkerResult<f32> {
    sceneworks_core::training::preflight_f32(advanced, key, default)
        .map_err(|error| WorkerError::InvalidPayload(error.detail))
}

#[cfg(all(test, native_lane))]
fn preflight_i32(advanced: &JsonObject, key: &str, default: i32) -> WorkerResult<i32> {
    sceneworks_core::training::preflight_i32(advanced, key, default)
        .map_err(|error| WorkerError::InvalidPayload(error.detail))
}

/// Epic 2123 depth anchoring (sc-2125): map the strictly parsed `advanced.depthAnchoring*` keys onto
/// the engine's typed [`gen_core::DepthAnchoringConfig`] and resolve the two auxiliary checkpoints
/// it loads — the trainer family's x0 decoder (its cataloged tiny decoder, e.g. TAEF1 for Z-Image,
/// TAESDXL for SDXL, TAEW2.1 for Wan/Krea/Anima — or, for a family with none, no directory: the
/// trainer decodes through its own base-model VAE; sc-24830) and the selected Depth-Anything-V2 —
/// from the installed model library. A missing checkpoint is refused, naming the catalog model to
/// install; nothing is downloaded mid-job. Off (the default) leaves the config untouched, so a
/// legacy plan maps exactly as before.
#[cfg(native_lane)]
fn apply_depth_anchoring_resolved(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<()> {
    use sceneworks_core::training::depth_anchoring::depth_anything_v2_model;

    let Some(depth) = &options.depth_anchoring else {
        return Ok(());
    };
    let engine_id = engine_trainer_id_for(&plan.target.kernel, &plan.target.base_model)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "No native trainer for kernel '{}' (base model '{}').",
                plan.target.kernel, plan.target.base_model
            ))
        })?;
    let da2 = depth_anything_v2_model(depth.model).ok_or_else(|| {
        WorkerError::InvalidPayload(format!("Unknown Depth Anything V2 size '{}'.", depth.model))
    })?;
    config.perceptual_decoder_dir = perceptual_decoder_dir(settings, engine_id, "Depth anchoring")?;
    config.depth_anchoring = gen_core::DepthAnchoringConfig {
        schedule: gen_core::AuxLossSchedule {
            weight: depth.weight as f32,
            t_min: depth.min_t as f32,
            t_max: depth.max_t as f32,
            every_n: depth.every,
        },
        model_size: gen_core::DepthModelSize::parse(depth.model).ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Unknown Depth Anything V2 size '{}'.",
                depth.model
            ))
        })?,
        model_dir: Some(installed_aux_model_dir(settings, da2, "Depth anchoring")?),
    };
    Ok(())
}

/// Epic 2123 body losses (sc-24832): map the strictly parsed `advanced` body-loss keys onto the
/// engine's typed [`gen_core::BodyLossesConfig`] and resolve every checkpoint the enabled losses
/// load — the trainer family's tiny x0 decoder, ViTPose+ (the proportion encoder and every body
/// loss's person detector), and the shape/normal loss's own model — from the installed model
/// library. A missing or uncataloged checkpoint is refused naming the model; nothing is downloaded
/// mid-job. All off (the default) leaves the config untouched.
#[cfg(native_lane)]
fn apply_body_losses_resolved(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<()> {
    use sceneworks_core::training::body_losses::VITPOSE_PLUS_BASE_MODEL;

    let body = &options.body_losses;
    if !body.any_enabled() {
        return Ok(());
    }
    const PURPOSE: &str = "The body losses";
    let engine_id = engine_trainer_id_for(&plan.target.kernel, &plan.target.base_model)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "No native trainer for kernel '{}' (base model '{}').",
                plan.target.kernel, plan.target.base_model
            ))
        })?;
    config.perceptual_decoder_dir = perceptual_decoder_dir(settings, engine_id, PURPOSE)?;
    let schedule = |loss: BodyLoss| {
        body.schedule(loss)
            .map(|s| gen_core::AuxLossSchedule {
                weight: s.weight as f32,
                t_min: s.min_t as f32,
                t_max: s.max_t as f32,
                every_n: s.every,
            })
            .unwrap_or_default()
    };
    let own_dir = |loss: BodyLoss| -> WorkerResult<Option<PathBuf>> {
        if body.schedule(loss).is_none() {
            return Ok(None);
        }
        let model = loss.own_model().ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "The {} needs a frozen model that is not in the model catalog yet.",
                loss.label()
            ))
        })?;
        installed_aux_model_dir(settings, model, PURPOSE).map(Some)
    };
    config.body_losses = gen_core::BodyLossesConfig {
        proportion: schedule(BodyLoss::Proportion),
        include_head: body.include_head,
        shape: schedule(BodyLoss::Shape),
        shape_min_cos: body.shape_min_cos as f32,
        normal: schedule(BodyLoss::Normal),
        normal_restrict_to_subject: body.normal_restrict_to_subject,
        pose_model_dir: Some(installed_aux_model_dir(
            settings,
            &VITPOSE_PLUS_BASE_MODEL,
            PURPOSE,
        )?),
        shape_model_dir: own_dir(BodyLoss::Shape)?,
        normal_model_dir: own_dir(BodyLoss::Normal)?,
    };
    Ok(())
}

/// The x0 decoder directory every decoded-x0 perceptual loss (depth anchoring, the identity and
/// face-landmark losses, the body losses) hands the trainer as `perceptual_decoder_dir` — ONE resolution for all of
/// them, so a family's decoder is wired once (sc-24830's [`X0DecoderSource`] mapping). `None` for
/// a trainer that decodes through its own base-model VAE ([`X0DecoderSource::BaseModelVae`],
/// which declares `techniques.builtin_x0_decoder`): the engine floor does not
/// ask for a directory and the trainer never reads one. `technique` labels the refusal.
#[cfg(native_lane)]
fn perceptual_decoder_dir(
    settings: &Settings,
    engine_id: &str,
    technique: &str,
) -> WorkerResult<Option<PathBuf>> {
    use sceneworks_core::training::depth_anchoring::X0DecoderSource;
    let decoder = x0_decoder_for_trainer(engine_id).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "Native trainer '{engine_id}' has no x0 decoder for {}.",
            technique.to_lowercase()
        ))
    })?;
    match decoder {
        X0DecoderSource::Catalog(model) => {
            installed_aux_model_dir(settings, model, technique).map(Some)
        }
        // The trainer decodes through its own VAE (from the base model it loads), so there is no
        // decoder directory to hand it.
        X0DecoderSource::BaseModelVae => Ok(None),
    }
}

/// Epic 2123 latent-space perceptual losses (sc-24833), the shared dry/real preflight half: each
/// technique strictly parsed, refused unless the trainer's descriptor declares it, and refused when
/// its catalog dependency cannot exist for the trainer's family (the VAE anchor's tiny x0 decoder,
/// E-LatentLPIPS's family weights).
fn preflight_latent_perceptual(
    plan: &TrainingPlan,
    engine_id: &str,
    techniques: &gen_core::TrainingTechniques,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<()> {
    let refused = |spec| {
        latent_loss_combination_refusal_resolved(
            spec,
            &plan.target.base_model,
            options.common.full_finetune,
            options
                .ltx_workflow
                .as_ref()
                .map(|field| field.value.as_str()),
        )
        .map_or(Ok(()), |reason| {
            Err(combination_refused(spec.weight_key, reason))
        })
    };
    if options.vae_anchor.is_some() {
        if !techniques.vae_anchor_loss {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not support the VAE anchor loss ({}).",
                VAE_ANCHOR.weight_key
            )));
        }
        if x0_decoder_for_trainer(engine_id).is_none() {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' has no x0 decoder for the VAE anchor loss ({}).",
                VAE_ANCHOR.weight_key
            )));
        }
        refused(&VAE_ANCHOR)?;
    }
    if options.latent_lpips.is_some() {
        if !techniques.latent_lpips_loss {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' does not support the E-LatentLPIPS loss ({}).",
                LATENT_LPIPS.weight_key
            )));
        }
        if latent_lpips_model_for_trainer(engine_id).is_none() {
            return Err(WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' has no E-LatentLPIPS weights for its latent family \
                 ({}).",
                LATENT_LPIPS.weight_key
            )));
        }
        refused(&LATENT_LPIPS)?;
    }
    Ok(())
}

/// Epic 2123 latent-space perceptual losses (sc-24833): map the strictly parsed `advanced.vaeAnchor*`
/// / `advanced.latentLpips*` keys onto the engine's typed configs and resolve the checkpoints they
/// load from the installed model library — the VAE anchor's tiny x0 decoder (shared with depth
/// anchoring) and FLUX.2 VAE (the `flux2_vae` component, or any installed FLUX.2 [dev] tier at the
/// same pinned revision), E-LatentLPIPS's family weights. A missing checkpoint is refused naming
/// the catalog model to install; nothing is downloaded mid-job. Off (the default) leaves the
/// config untouched.
/// The installed FLUX.2 VAE the VAE anchor loads: the `flux2_vae` component or any FLUX.2 [dev]
/// tier's `vae/`, which is the same float VAE in every tier. The MLX re-host's tiers are probed at
/// its pinned revision (the component install, and any MLX tier already on disk); SW-7285 adds the
/// packed q8/q4 tiers this OS installs from the Candle-native GGML twin — byte-identical `vae/` at
/// the twin row's own pin — so a twin-only FLUX.2 [dev] install off-Mac satisfies the anchor
/// instead of failing closed on the MLX re-host it never downloaded.
#[cfg(native_lane)]
fn installed_flux2_vae_dir(data_dir: &std::path::Path, os: &str) -> Option<PathBuf> {
    use sceneworks_core::training::latent_perceptual::{FLUX2_VAE_MODEL, FLUX2_VAE_TIER_DIRS};
    const WEIGHTS: &str = "diffusion_pytorch_model.safetensors";
    let mlx = crate::model_jobs::huggingface_pinned_snapshot_dir(
        data_dir,
        FLUX2_VAE_MODEL.repo,
        FLUX2_VAE_MODEL.revision,
    );
    let roots = crate::platform_tier_roots::TierRoots::for_builtin(
        data_dir,
        "flux2_dev",
        os,
        FLUX2_VAE_MODEL.repo,
        mlx.clone(),
    );
    let mlx_dirs = mlx
        .iter()
        .flat_map(|snapshot| {
            FLUX2_VAE_TIER_DIRS
                .iter()
                .map(move |dir| snapshot.join(dir))
        })
        .collect::<Vec<_>>();
    let twin_dirs = sceneworks_core::model_artifacts::platform_tiers::PLATFORM_SPLIT_TIERS
        .iter()
        .filter_map(|tier| roots.dir(tier, tier).map(|dir| dir.join("vae")));
    mlx_dirs
        .into_iter()
        .chain(twin_dirs)
        .find(|dir| dir.join(WEIGHTS).is_file())
}

#[cfg(native_lane)]
fn apply_latent_perceptual_resolved(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<()> {
    use sceneworks_core::training::latent_perceptual::{LatentLossSettings, FLUX2_VAE_MODEL};
    let (vae_anchor, latent_lpips) = (&options.vae_anchor, &options.latent_lpips);
    if vae_anchor.is_none() && latent_lpips.is_none() {
        return Ok(());
    }
    let engine_id = engine_trainer_id_for(&plan.target.kernel, &plan.target.base_model)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "No native trainer for kernel '{}' (base model '{}').",
                plan.target.kernel, plan.target.base_model
            ))
        })?;
    let schedule = |s: &LatentLossSettings| gen_core::AuxLossSchedule {
        weight: s.weight as f32,
        t_min: s.min_t as f32,
        t_max: s.max_t as f32,
        every_n: s.every,
    };
    if let Some(va) = &vae_anchor {
        // The same decoder resolution as every decoded-x0 loss (a shared field): a cataloged tiny
        // decoder, or none for a trainer that decodes through its own VAE.
        config.perceptual_decoder_dir =
            perceptual_decoder_dir(settings, engine_id, "The VAE anchor loss")?;
        let vae_dir = if let Some(paths) = plan.extra.get("__portableAuxPaths") {
            let path = paths
                .get(FLUX2_VAE_MODEL.id)
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .ok_or_else(|| {
                    WorkerError::InvalidPayload(
                        "portable FLUX.2 VAE anchor is not bound".to_owned(),
                    )
                })?;
            if !path.join("diffusion_pytorch_model.safetensors").is_file() {
                return Err(WorkerError::InvalidPayload(
                    "portable FLUX.2 VAE anchor has no weight file".to_owned(),
                ));
            }
            path
        } else {
            installed_flux2_vae_dir(&settings.data_dir, crate::platform_tier_roots::worker_os())
                .ok_or_else(|| not_installed(&FLUX2_VAE_MODEL, "The VAE anchor loss"))?
        };
        config.vae_anchor = gen_core::VaeAnchorConfig {
            schedule: schedule(va),
            model_dir: Some(vae_dir),
        };
    }
    if let Some(lp) = &latent_lpips {
        let weights = latent_lpips_model_for_trainer(engine_id).ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Native trainer '{engine_id}' has no E-LatentLPIPS weights for its latent family."
            ))
        })?;
        config.latent_lpips = gen_core::LatentLpipsConfig {
            schedule: schedule(lp),
            model_dir: Some(installed_aux_model_dir(
                settings,
                weights,
                "The E-LatentLPIPS loss",
            )?),
        };
    }
    Ok(())
}

/// The installed snapshot directory of an auxiliary training model (its pinned revision with the
/// weight file present), installed through the Model Manager into the app-managed Hugging Face
/// cache — never a job-time side cache (epic 17625 AC9). Otherwise a typed refusal naming the
/// model and the `technique` that needs it.
#[cfg(native_lane)]
fn installed_aux_model_dir(
    settings: &Settings,
    model: &sceneworks_core::training::depth_anchoring::AuxTrainingModel,
    technique: &str,
) -> WorkerResult<PathBuf> {
    installed_aux_training_model_dir(&settings.data_dir, model)
        .ok_or_else(|| not_installed(model, technique))
}

/// The installed snapshot directory of an auxiliary training model — the pinned `repo@revision`
/// snapshot that actually holds `model.file` — or `None`. The ONE install check the worker's
/// resolution ([`installed_aux_model_dir`]) and the API's submit-time refusal (sc-25213) share, so
/// the two cannot disagree about what "installed" means.
pub fn installed_aux_training_model_dir(
    data_dir: &Path,
    model: &sceneworks_core::training::depth_anchoring::AuxTrainingModel,
) -> Option<PathBuf> {
    crate::model_jobs::huggingface_pinned_snapshot_dir(data_dir, model.repo, model.revision)
        .filter(|dir| dir.join(model.file).is_file())
}

/// The typed refusal for an auxiliary training model that is not installed, naming the catalog
/// entry to install and the `technique` that needs it.
#[cfg(native_lane)]
fn not_installed(
    model: &sceneworks_core::training::depth_anchoring::AuxTrainingModel,
    technique: &str,
) -> WorkerError {
    WorkerError::InvalidPayload(format!(
        "{technique} needs the '{}' model ({}), which is not installed. Install it from the \
         Models screen.",
        model.label, model.id
    ))
}

/// The de-distill training adapter (sc-25213, SW-F369): resolve the plan's `trainingAdapterRepo` /
/// `trainingAdapterVersion` (Z-Image-Turbo: `v1`, `v2`, or the presets' `v2-default`;
/// MiniMax-H3-Image: `v1`) to the installed adapter `.safetensors` and hand the trainer its path
/// (`TrainingConfig::training_adapter`). A missing file
/// is refused naming the catalog model to install — never a silent bare-base run; nothing is
/// downloaded mid-job. No adapter keys (the default) leaves the config untouched.
#[cfg(native_lane)]
fn apply_training_adapter_resolved(
    settings: &Settings,
    config: &mut TrainingConfig,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<()> {
    let Some(model) = options.training_adapter else {
        return Ok(());
    };
    let dir = installed_aux_model_dir(settings, model, "The de-distill training adapter")?;
    config.training_adapter = Some(dir.join(model.file));
    Ok(())
}

/// Epic 2123 face losses (sc-24831): map the strictly parsed `advanced.identityLoss*` /
/// `advanced.faceLandmarkLoss*` keys onto the engine's typed [`gen_core::IdentityLossConfig`] /
/// [`gen_core::FaceLandmarkLossConfig`] and resolve what they load from the installed model library:
/// the trainer family's x0 decoder (the same [`perceptual_decoder_dir`] depth anchoring uses), the
/// `instantid_face_stack` bundle (its SCRFD detector for both losses; its glintr100 ArcFace for the
/// identity loss — the shipped ArcFace, in place of upstream's buffalo_l `w600k_r50`, see
/// `sceneworks_core::training::face_losses`) and, for the landmark loss, the rehosted FaceMesh-v2.
/// A missing checkpoint is refused naming the catalog model; off leaves the config untouched.
#[cfg(native_lane)]
fn apply_face_losses_resolved(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<()> {
    use sceneworks_core::training::face_losses::{
        FaceLossSchedule, FACEMESH_V2_MODEL, FACE_STACK_ARCFACE, FACE_STACK_SCRFD,
    };

    let identity = &options.identity_loss;
    let landmark = &options.face_landmark_loss;
    if identity.is_none() && landmark.is_none() {
        return Ok(());
    }
    let engine_id = engine_trainer_id_for(&plan.target.kernel, &plan.target.base_model)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "No native trainer for kernel '{}' (base model '{}').",
                plan.target.kernel, plan.target.base_model
            ))
        })?;
    let technique = if identity.is_some() {
        "The identity loss"
    } else {
        "The face-landmark loss"
    };
    let schedule = |s: &FaceLossSchedule| gen_core::AuxLossSchedule {
        weight: s.weight as f32,
        t_min: s.min_t as f32,
        t_max: s.max_t as f32,
        every_n: s.every,
    };
    config.perceptual_decoder_dir = perceptual_decoder_dir(settings, engine_id, technique)?;
    config.face_analysis_dir = Some(installed_aux_model_dir(
        settings,
        &FACE_STACK_SCRFD,
        technique,
    )?);
    if let Some(id) = identity {
        // The ArcFace lives in the same pinned bundle snapshot; require its file too.
        installed_aux_model_dir(settings, &FACE_STACK_ARCFACE, "The identity loss")?;
        config.identity_loss = gen_core::IdentityLossConfig {
            schedule: schedule(&id.schedule),
            min_cos: id.min_cos as f32,
            reference_mode: gen_core::IdentityReferenceMode::parse(id.reference).ok_or_else(
                || {
                    WorkerError::InvalidPayload(format!(
                        "Unknown identity reference mode '{}'.",
                        id.reference
                    ))
                },
            )?,
        };
    }
    if let Some(lm) = landmark {
        config.face_landmark_loss = gen_core::FaceLandmarkLossConfig {
            schedule: schedule(lm),
            model_dir: Some(installed_aux_model_dir(
                settings,
                &FACEMESH_V2_MODEL,
                "The face-landmark loss",
            )?),
        };
    }
    Ok(())
}

/// Most images a missing-subject-mask refusal names before summarising the rest as "and N more".
const MISSING_SUBJECT_MASK_NAME_CAP: usize = 10;

/// Subject-masked loss preflight (epic 2123, sc-24828), shared by the dry and real paths: `None`
/// when the plan does not turn masked loss on (no file is read); otherwise each dataset image's
/// stored subject mask, in plan order. Every image must carry a **non-empty** mask — an all-black
/// "no subject found" mask counts as missing, because with a zero background weight it would
/// silently drop the image from the loss — else the job is refused with a payload error naming the
/// images (the first [`MISSING_SUBJECT_MASK_NAME_CAP`], then "and N more"). Masks are matched by
/// the SHA-256 of each image's current bytes (the key the mask job stored them under).
#[cfg(test)]
fn preflight_subject_mask_paths(
    settings: &Settings,
    plan: &TrainingPlan,
    masks_pending: bool,
) -> WorkerResult<Option<Vec<PathBuf>>> {
    let options = test_plan_options(plan)?;
    preflight_subject_mask_paths_resolved(settings, plan, masks_pending, &options)
}

fn preflight_subject_mask_paths_resolved(
    settings: &Settings,
    plan: &TrainingPlan,
    masks_pending: bool,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<Option<Vec<PathBuf>>> {
    let masked_loss = options.subject_mask_loss_weights.is_some();
    // sc-24832: the normal loss restricted to the subject reads the same per-image masks.
    let body = &options.body_losses;
    let restricted_normals = body.normal.is_some() && body.normal_restrict_to_subject;
    if !masked_loss && !restricted_normals {
        return Ok(None);
    }
    let root = normalize_app_managed_path(settings, &plan.dataset.root_path, "Dataset root")?;
    let index = read_subject_mask_index_at(&root).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "Could not read the dataset's subject mask index: {error}"
        ))
    })?;
    let mut paths = Vec::with_capacity(plan.dataset.items.len());
    let mut missing = Vec::new();
    for item in &plan.dataset.items {
        let image_path = resolve_dataset_item_path(
            settings,
            &plan.dataset.root_path,
            &item.image_path,
            "Training dataset imagePath",
        )?;
        let name = image_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| image_path.display().to_string());
        match lookup_subject_mask_for_image(&root, &index, &image_path) {
            Ok(SubjectMaskLookup::Present(path)) => paths.push(path),
            Ok(SubjectMaskLookup::Empty) => missing.push(format!("{name} (no subject found)")),
            // A dry run of a job whose missing masks the real run generates first (sc-2124):
            // validate against the path the generated mask is stored at.
            Ok(SubjectMaskLookup::Missing) if masks_pending => {
                paths.push(root.join(subject_mask_relative_path(
                    &sceneworks_core::media_convert::file_content_hash(&image_path).map_err(
                        |error| {
                            WorkerError::InvalidPayload(format!(
                                "Could not read training image {name} to match its subject \
                                 mask: {error}"
                            ))
                        },
                    )?,
                )))
            }
            Ok(SubjectMaskLookup::Missing) => missing.push(name),
            Err(error) => {
                return Err(WorkerError::InvalidPayload(format!(
                    "Could not read training image {name} to match its subject mask: {error}"
                )))
            }
        }
    }
    if missing.is_empty() {
        return Ok(Some(paths));
    }
    let shown = missing.len().min(MISSING_SUBJECT_MASK_NAME_CAP);
    let mut names = missing[..shown].join(", ");
    if missing.len() > shown {
        names.push_str(&format!(" and {} more", missing.len() - shown));
    }
    let technique = if masked_loss {
        "Subject-masked loss"
    } else {
        "The subject-restricted normal loss"
    };
    Err(WorkerError::InvalidPayload(format!(
        "{technique} needs a subject mask on every dataset image, but {} of {} have none: \
         {names}. Generate subject masks for the dataset (or replace the empty ones), then retry.",
        missing.len(),
        plan.dataset.items.len()
    )))
}

/// The payload error for a decoded-x0 / latent aux loss whose target + config combination the
/// engine refuses (a full base fine-tune, a no-video LTX-2.5 workflow) — the reason comes from the
/// same core `*_combination_refusal` helper submit-time validation uses, so a plan that bypassed
/// the API is refused here before any load with the identical reason.
fn combination_refused(key: &str, reason: String) -> WorkerError {
    WorkerError::InvalidPayload(format!("{reason} ({key})"))
}

/// Dry-run: validate the plan and active trainer descriptor, then report what a real run would
/// produce, with no model load or training. Cross-platform: the shared preflight touches only the
/// registry, plan, and dataset images. Mirrors the Python `_run_lora_train_dry_run`.
async fn run_training_dry_run(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
) -> WorkerResult<()> {
    let backend = backend_label(&settings.gpu_id);
    // sc-2124: images the API queued for subject-mask generation (`subjectMaskPrepass`) have no
    // mask yet; a dry run generates nothing, so it validates them as the masks the real run writes.
    let masks_pending = job.payload.contains_key("subjectMaskPrepass");
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        training_progress(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.1,
            "Validating training plan.",
            None,
            backend,
        ),
    )
    .await?;
    #[cfg(native_lane)]
    preflight_training_run_async(api, settings, &job.id, plan, masks_pending)
        .await?
        .close()?;
    #[cfg(not(native_lane))]
    preflight_training_run_async(api, settings, &job.id, plan, masks_pending).await?;
    let item_count = plan.dataset.items.len();
    update_job(
        api,
        &job.id,
        training_progress(
            JobStatus::Running,
            ProgressStage::Running,
            0.5,
            &format!("Checked {item_count} dataset item(s)."),
            None,
            backend,
        ),
    )
    .await?;
    update_job(
        api,
        &job.id,
        training_progress(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            &format!("Dry run validated {item_count} dataset item(s); training plan is ready."),
            Some(dry_run_summary(settings, plan)),
            backend,
        ),
    )
    .await?;
    Ok(())
}

/// The dry-run completion summary (keys mirror the Python `dry_run_training_summary`
/// so the Training Studio reads an identical shape regardless of which worker runs it).
fn dry_run_summary(settings: &Settings, plan: &TrainingPlan) -> JsonObject {
    // MiniMax-H3-Image (SW-7103) trains over the installed tier the catalog rows resolve, not the
    // bf16 snapshot `baseModelPath` names, so its readiness is the trainer's own resolution.
    let base_model_installed =
        if sceneworks_core::training::is_minimax_h3_image_training_kernel(&plan.target.kernel) {
            crate::minimax_h3_image_training_install_refusal(&settings.data_dir, &plan.config)
                .is_none()
        } else {
            normalize_app_managed_model_path(
                settings,
                &plan.target.base_model_path,
                "Training baseModelPath",
            )
            .is_ok_and(|path| path.exists())
        };
    let mut summary = JsonObject::new();
    summary.insert("mode".to_owned(), json!("dry_run"));
    summary.insert("validated".to_owned(), json!(true));
    summary.insert("dryRun".to_owned(), json!(true));
    summary.insert(
        "datasetItemCount".to_owned(),
        json!(plan.dataset.items.len()),
    );
    summary.insert("datasetId".to_owned(), json!(plan.dataset.dataset_id));
    summary.insert(
        "datasetVersion".to_owned(),
        json!(plan.dataset.dataset_version),
    );
    summary.insert("targetId".to_owned(), json!(plan.target.target_id));
    summary.insert("kernel".to_owned(), json!(plan.target.kernel));
    summary.insert("loraId".to_owned(), json!(plan.output.lora_id));
    summary.insert("outputDir".to_owned(), json!(plan.output.output_dir));
    summary.insert("fileName".to_owned(), json!(plan.output.file_name));
    summary.insert("baseModel".to_owned(), json!(plan.target.base_model));
    summary.insert(
        "baseModelRepo".to_owned(),
        json!(plan.target.base_model_repo),
    );
    summary.insert(
        "baseModelPath".to_owned(),
        json!(plan.target.base_model_path),
    );
    summary.insert("baseModelInstalled".to_owned(), json!(base_model_installed));
    summary.insert("planVersion".to_owned(), json!(plan.plan_version));
    summary
}

/// A `lora_train` progress update with the worker's backend label (mirrors
/// `image_jobs::image_progress`). LoRA training keeps `status: running` across the
/// caching/training/checkpointing/saving stages; only the final update is `completed`.
pub(crate) fn training_progress(
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
    result: Option<JsonObject>,
    backend: &str,
) -> ProgressRequest {
    progress_payload_for_backend(status, stage, progress, message, result, backend)
}

// --------------------------------------------------------------------------- #
// Real training — the in-process native engine: macOS / Apple-Silicon (mlx-gen) OR the candle
// Windows/CUDA + Linux/NVIDIA lane (sc-7817). The whole section is backend-neutral (it drives the
// `gen_core::Trainer` contract via `load_trainer`), so it compiles on whichever backend is linked;
// the registry resolves the trainer by id. The capability is advertised only when a backend with a
// registered trainer is enabled, so on a build with neither this section is cfg'd out and the stub
// at the bottom fails loudly.
// --------------------------------------------------------------------------- #

/// Map a resolved plan's `(kernel, baseModel)` onto the trainer registry id (the trainer id matches
/// the generator id of the same base model). Backend-neutral: the registry resolves it to the mlx
/// trainer on macOS or the candle trainer off-Mac. Wan splits by the base model variant: the dense
/// TI2V-5B (`wan_lora`) vs the two A14B MoE variants (`wan_moe_lora` + the T2V/I2V base model).
/// `None` for an unknown base/family combination: routing is the first gate, but execution repeats
/// the identity check here so a forged or stale plan cannot load a sibling trainer. Both native
/// registries serve the advertised product targets at the pinned inference revision; Candle also
/// preserves the Krea ControlNet and Wan T2V LoKr lanes.
#[cfg(native_lane)]
#[cfg(test)]
fn engine_trainer_id(plan: &TrainingPlan) -> Option<&'static str> {
    engine_trainer_id_for(&plan.target.kernel, &plan.target.base_model)
}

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
        // Kolors is an SDXL U-Net under a ChatGLM3-6B encoder; the engine registers its
        // LoRA/LoKr trainer under the same id as its generator (`"kolors"`), sc-4568.
        "kolors_lora" => (base_model == "kolors").then_some("kolors"),
        // Krea trains the undistilled `krea/Krea-2-Raw` DiT; the engine registers its LoRA/LoKr
        // trainer under the base id `"krea_2_raw"` (arch-identical to krea_2_turbo), sc-7577/7578.
        "krea_lora" => Some("krea_2_raw"),
        // Krea pose-ControlNet: trains a control branch on the frozen Krea base; the engine registers
        // its control trainer under `"krea_2_control"` (candle-gen-krea, sc-10163 / epic 10159 B2).
        "krea_control" => Some("krea_2_control"),
        // SD3.5 (epic 7841, T3 sc-7884): the engine registers its LoRA/LoKr trainer under the same
        // id as the inference generator of the training base — `sd3_5_large` (T2 sc-7883) and the
        // MMDiT-X `sd3_5_medium` (T4 sc-7885). The trained adapter records `family: sd3` and applies
        // back at that base (Large also covers the family-arch-identical `sd3_5_large_turbo`) via the
        // `apply_sd3_adapters` seam — no base-model gating (family-match, like Krea Raw→Turbo).
        "sd3_lora" => match base_model {
            "sd3_5_large" => Some("sd3_5_large"),
            "sd3_5_medium" => Some("sd3_5_medium"),
            _ => None,
        },
        // LTX-2.3 and 2.5 share the routed kernel but not a trainer identity. The 2.5 engine path
        // has a stricter adapter contract and a Gemma-4/self-contained base layout.
        "ltx_mlx_lora" => match base_model {
            "ltx_2_3" | "ltx_2_3_eros" => Some("ltx_2_3"),
            "ltx_2_5" => Some(ltx_2_5_trainer_id()),
            _ => None,
        },
        // Dense Wan2.2-TI2V-5B.
        "wan_lora" => (base_model == "wan_2_2").then_some("wan2_2_ti2v_5b"),
        // A14B dual-expert MoE; the T2V/I2V base model picks the trainer.
        "wan_moe_lora" => match base_model {
            "wan_2_2_t2v_14b" => Some("wan2_2_t2v_14b"),
            "wan_2_2_i2v_14b" => Some("wan2_2_i2v_14b"),
            _ => None,
        },
        // Anima adapters train on the undistilled Base checkpoint and apply across the family. The
        // product target does not advertise Aesthetic/Turbo as training bases, and Candle registers
        // only the Base trainer, so reject sibling and unknown identities here as a second gate.
        "anima_lora" => match base_model {
            "anima_base" => Some("anima_base"),
            _ => None,
        },
        // Iris-3B generation (sc-25685 MLX / sc-25686 Candle): both backends register ONE trainer
        // under the generation install's id (`gen_core_iris::train::TRAINER_ID`), serving LoRA, LoKr
        // and the full (weights- or random-init) run; the network type travels in the config. The
        // depth/restoration exports are different task installs and are never a training base here.
        // The depth (S9 sc-25687) and restoration (S10 sc-25688) task trainers ride the same kernel,
        // keyed on the task install they fine-tune.
        "iris_train" => match base_model {
            "iris_3b" => Some(gen_core_iris::train::TRAINER_ID),
            "iris_3b_depth" => Some(gen_core_iris::train::depth::DEPTH_TRAINER_ID),
            "iris_3b_restore" => Some(gen_core_iris::restoration_train::TRAINER_ID),
            _ => None,
        },
        // Both FLUX.3 workflows share the native trainer, but never the distilled generation base.
        "flux3_klein_lora" | "flux3_klein_edit_lora" => {
            (base_model == "flux3_klein_base").then_some("flux3_klein_base")
        }
        // Qwen Image 2.1 T2I LoRA/LoKr (epic 24107 S11, sc-24159): the engine registers its trainer
        // under the inference-generator id of the training base, `qwen_image_2_1`. Base-gated so a
        // forged plan naming the distinct 2512 `qwen_image` (or the 2512 Edit model) can never load
        // the 2.1 trainer over a different architecture.
        "qwen_image_2_1_lora" => (base_model == "qwen_image_2_1").then_some("qwen_image_2_1"),
        // Qwen Image 2.1 instruction-edit LoRA/LoKr (epic 24107 S13, sc-24161): the SAME engine
        // trainer — it trains edit mode when the items carry ordered references. Base-gated like
        // the T2I kernel so no other base can load the 2.1 trainer.
        "qwen_image_2_1_edit_lora" => (base_model == "qwen_image_2_1").then_some("qwen_image_2_1"),
        // MiniMax-H3-Image T2I + edit-pair LoRA/LoKr (SW-7103): both kernels reach the one engine
        // trainer registered under the generator id (`gen_core_train::h3_image::TRAINER_ID`, MLX
        // SW-7097 / Candle SW-7098), which trains edit mode when the items carry references.
        // Base-gated so no other base (MiniMax-H3 video included) can load it.
        "minimax_h3_image_lora" | "minimax_h3_image_edit_lora" => {
            (base_model == "minimax_h3_image").then_some(gen_core_train::h3_image::TRAINER_ID)
        }
        _ => None,
    }
}

/// The registered backend-local identity for LTX-2.5 training.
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

/// Source-load precision, separate from the requested training compute dtype. Qwen Image 2.1
/// and MOSS Base/SFT authenticate their official BF16 source and use `TrainingConfig.train_dtype`
/// for FP32 compute after loading; sending Fp32 to those factories rejects an otherwise valid run.
/// Other trainers (e.g. Lens) still load directly at their requested compute precision.
#[cfg(native_lane)]
fn training_load_precision(engine_id: &str, train_dtype: &str) -> Precision {
    if !matches!(
        engine_id,
        "qwen_image_2_1" | "moss_image_base" | "moss_image_sft" | "minimax_h3_image"
    ) && train_dtype.trim().eq_ignore_ascii_case("f32")
    {
        Precision::Fp32
    } else {
        Precision::Bf16
    }
}

/// Normalize the advanced `mixedPrecision` string onto the engine's `train_dtype`
/// domain, which is exactly `{"bf16", "f32"}` (sc-4887). Only an explicit `"bf16"`
/// (case-insensitive) selects bf16; every other value — `"fp16"`, `"no"`, empty,
/// anything unrecognized — falls back to full-precision `"f32"`, matching the
/// engine's own "unrecognized ⇒ f32" rule. The *absent*-key default is applied by
/// the caller (`"bf16"`), so a plan that omits the key keeps the OOM fix on.
#[cfg(all(native_lane, test))]
fn normalize_train_dtype(value: &str) -> String {
    sceneworks_core::training::normalize_train_dtype(value)
}

/// Map the SceneWorks `TrainingConfig` (plan `config` + its free-form `advanced`
/// bag) onto the engine's typed [`gen_core::TrainingConfig`]. The optimizer string is
/// passed verbatim — the engine normalizes aliases (`adamw8bit`→`adamw`,
/// `prodigyopt`→`prodigy`). An empty `loraTargetModules` lets the family trainer use
/// its default target set.
#[cfg(native_lane)]
fn map_training_config(
    config: &sceneworks_core::training::TrainingConfig,
) -> WorkerResult<TrainingConfig> {
    let options =
        sceneworks_core::resolved_options::TrainingExecutionOptions::for_config(config, "", "")
            .map_err(WorkerError::InvalidPayload)?;
    map_training_config_resolved(config, &options)
}

#[cfg(native_lane)]
fn map_training_config_resolved(
    config: &sceneworks_core::training::TrainingConfig,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<TrainingConfig> {
    let resolved = &options.common;
    Ok(TrainingConfig {
        rank: config.rank,
        alpha: sceneworks_core::training::training_alpha_f32(&config.alpha)
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?,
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
        // The portable owner validates this opaque engine ABI before native execution.
        model_options: options.model_options_wire.as_json_for_engine().clone(),
        resolution_buckets: map_resolution_buckets(options.buckets.as_ref()),
        aspect_ratio_buckets: map_aspect_ratio_buckets(options.buckets.as_ref()),
        // Installed auxiliary models and provider-native structures remain local.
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
#[cfg(native_lane)]
fn map_optimizer_precision(value: &str) -> WorkerResult<gen_core::OptimizerPrecision> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(sceneworks_core::training::OPTIMIZER_PRECISION_FP32)
    {
        Ok(gen_core::OptimizerPrecision::Fp32)
    } else if trimmed.eq_ignore_ascii_case(sceneworks_core::training::OPTIMIZER_PRECISION_INT8) {
        Ok(gen_core::OptimizerPrecision::Int8)
    } else {
        Err(WorkerError::InvalidPayload(format!(
            "optimizerPrecision {trimmed:?} is unsupported (use \"fp32\" or \"int8\")."
        )))
    }
}

/// Map the owner's validated square buckets onto the engine ABI.
#[cfg(native_lane)]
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

/// Keep the additive rectangular list separate from the legacy square list.
#[cfg(native_lane)]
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

/// Whether the candle (Windows/CUDA + Linux/NVIDIA) backend MUST run this family with gradient
/// checkpointing, because a dense backward over its base DiT OOMs. UNLIKE MLX/torch, candle's matmul
/// backward materializes a gradient for the FROZEN base weight too, so a dense backward over a
/// multi-billion-parameter DiT OOMs even alone on a 96 GB card (epic 5164: the candle Z-Image trainer
/// got checkpointing in sc-5246, and the Wan A14B trainer needs it too). Scoped to exactly the
/// candle-trainable big-DiT families: Z-Image, LTX-2.3, both Wan A14B MoE variants, and Qwen Image
/// 2.1 (sc-24160). The dense
/// Wan TI2V-5B trainer can honor the submitted value and is not forced. Krea 2 Raw is a 12B DiT
/// (epic 7565 P4, sc-8614) —
/// the same dense-backward OOM class, so it is forced too (the sc-7900 big-DiT backstop). SDXL's
/// smaller U-Net fits a dense backward (the `candle_sdxl_real_weights` smoke trains it with
/// checkpointing off) and Lens is small, so neither is forced — both honor the plan's value.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_requires_gradient_checkpointing(plan: &TrainingPlan) -> bool {
    match plan.target.kernel.as_str() {
        "z_image_lora" => true,
        // Krea 2 Raw is a 12B DiT — a dense backward materializes ~another model of frozen-weight
        // grads on candle and OOMs, so force checkpointing on (sc-8614 / sc-7900 backstop).
        "krea_lora" => true,
        // Krea pose-ControlNet trains a control branch on the same frozen 12B DiT — same OOM risk,
        // so force checkpointing on (sc-10163).
        "krea_control" => true,
        // LTX-2.3 is a 22B DiT. Its candle trainer supports packed-q4 bases, but a dense backward
        // still materializes frozen-weight gradients unless checkpointing is forced.
        "ltx_mlx_lora" => true,
        "wan_moe_lora" => matches!(
            plan.target.base_model.as_str(),
            "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b"
        ),
        // Qwen Image 2.1 (sc-24160) trains LoRA/LoKr over its dense bf16 multi-billion-parameter
        // MMDiT — the same frozen-weight-gradient OOM class, so force checkpointing on.
        // sc-24162: the instruction-edit kernel trains the same MMDiT (plus reference tokens).
        "qwen_image_2_1_lora" | "qwen_image_2_1_edit_lora" => true,
        _ => false,
    }
}

/// Apply backend-specific safety overrides to the mapped engine [`TrainingConfig`] before it reaches
/// the trainer. On candle, force gradient checkpointing on for the big-DiT families that can't do a
/// dense backward (see [`candle_requires_gradient_checkpointing`]): every preset already defaults the
/// cross-platform "Gradient Checkpointing" UI box ON, but the user can turn it OFF — harmless on the
/// macOS MLX path (bf16 alone fits) yet a guaranteed OOM on candle for these families — and a thin /
/// legacy submit that omits the key leaves the worker's `map_training_config` default (`false`) in
/// force. Forcing it here makes a real off-Mac Z-Image / Krea Raw / Wan A14B run impossible to configure
/// into a dense-backward OOM. Those safety overrides are Candle-only. Both backends receive the
/// same owner-resolved MOSS options bag and adapter-training sampler default.
#[cfg(native_lane)]
fn finalize_training_config(config: TrainingConfig, plan: &TrainingPlan) -> TrainingConfig {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        let mut config = config;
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
        // The Candle LTX trainer intentionally uses f32; the shared MLX default stays bf16.
        if plan.target.kernel == "ltx_mlx_lora" {
            config.train_dtype = "f32".to_owned();
        }
        config
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
    {
        let _ = plan;
        config
    }
}

/// The shared plan-to-engine config mapping of a bare SceneWorks config (no backend finalization):
/// the Iris pre-launch plan check (sc-25689) resolves exactly what [`map_training_config`] sends.
#[cfg(native_lane)]
pub(crate) fn map_engine_config(
    config: &sceneworks_core::training::TrainingConfig,
) -> WorkerResult<TrainingConfig> {
    map_training_config(config)
}

/// The engine [`TrainingConfig`] a plan trains with: the shared mapping, the backend finalization
/// and the Iris dtype passthrough. The one source for the real request, the Iris plan resolution and
/// every rank process (sc-25689).
#[cfg(native_lane)]
pub(crate) fn engine_training_config(plan: &TrainingPlan) -> WorkerResult<TrainingConfig> {
    let options = resolved_plan_options(plan)?;
    engine_training_config_resolved(plan, &options)
}

#[cfg(native_lane)]
fn engine_training_config_resolved(
    plan: &TrainingPlan,
    options: &sceneworks_core::resolved_options::TrainingExecutionOptions,
) -> WorkerResult<TrainingConfig> {
    let mapped = map_training_config_resolved(&plan.config, options)?;
    Ok(finalize_training_config(mapped, plan))
}

/// One progress event streamed from the blocking training thread to the async side.
#[cfg(native_lane)]
pub(crate) enum TrainEvent {
    Progress(TrainingProgress),
    Done(TrainingOutput),
}

/// LTX-2.3 uses a separate Gemma-3 text encoder. Resolve the operator override or bundled
/// sibling first, then use the pinned catalog co-requisite for the split Candle install.
/// LTX-2.5 keeps its self-contained Gemma-4 encoder in the selected Dev tier.
#[cfg(native_lane)]
fn training_text_encoder(
    engine_id: &str,
    weights_dir: &std::path::Path,
    data_dir: Option<&std::path::Path>,
) -> Option<WeightsSource> {
    if engine_id == "ltx_2_3" {
        return crate::video_jobs::ltx::resolve_ltx_training_gemma_dir(weights_dir, data_dir)
            .map(WeightsSource::Dir);
    }
    None
}

/// The shipped builtin entry for `model_id`, as the shared embedded catalog projects it — the
/// source of truth for a base model's pinned `coRequisite` downloads (the app seeds its live catalog
/// from the same projection). The training plan carries the base model id, not its manifest entry,
/// so the trainer resolves components off this. `None` when the id is not a builtin model.
///
/// Compiled on every build (not just the macOS/candle trainer lanes): the pre-loader model-source
/// guard resolves a plan-backed imported checkpoint's resident base model off this too
/// (sc-22329), and the guard runs everywhere. The core accessor memoizes its parse, so this per-job
/// call does not re-parse the catalog.
pub(crate) fn builtin_model_manifest_entry(model_id: &str) -> Option<serde_json::Value> {
    // The shared, memoized production projection: product row plus its typed memory and download
    // evidence (`config/manifests/registry/evidence.json`). The raw jsonc bytes no longer carry
    // measured memory facts or download footprints (SW-7031), so reading them here would hand a
    // consumer an entry with those facts silently missing.
    sceneworks_core::builtin_manifests::builtin_model_entry(model_id)
        .cloned()
        .map(serde_json::Value::Object)
}

/// Resolve a trainer's caller-staged components (epic 13657, sc-13682) from the base model's pinned
/// `coRequisite` downloads, so the [`LoadSpec`] handed to [`crate::inference_runtime::load_trainer`]
/// carries them for the engine's load-time `require_component` gate. Driven by the registered GENERATOR
/// descriptor's `required_components`: SDXL's candle trainer consumes exactly the SAME three ids its
/// generator advertises (the CLIP-L/bigG tokenizers + fp16-fix VAE, inference sc-13663), so the generator
/// descriptor is the correct driver at this pin. Empty for every engine that advertises none — INCLUDING
/// the self-contained macOS MLX SDXL trainer (descriptor `&[]`), so this never reads the manifest on
/// macOS. All-or-nothing: a missing component fails the job with an actionable error BEFORE the trainer
/// load (never a mid-train hub fetch).
///
/// Caller-staged shared components resolve from the DENSE `bf16` tier (sc-14056 / sc-14980).
/// LTX is not handled here: its packed q4 base and sibling Gemma travel through `weights_dir` and
/// `LoadSpec::text_encoder`, and its descriptor advertises no co-requisite component ids. For a model
/// that does advertise components, a mirror whose
/// split per tier declares one `coRequisite` row *per tier* for the same `componentId`, so the
/// tier-agnostic [`crate::model_jobs::resolve_co_requisites`] has more than one candidate and
/// deliberately REFUSES rather than guessing. `bf16` is the only right answer here, not a
/// preference: `tiered_turnkey_train_dir` already pins the training base to `bf16/`, the
/// `TrainingTierMissing` pre-flight keys off the same tier, and a gradient path needs dense
/// projections — `quantize` is a no-op over already-packed weights, so a q4/q8 tier would train
/// silently WRONG rather than fail.
///
/// [`crate::model_jobs::resolve_co_requisites_for_tier`] is what must be called, not merely a
/// tier-filtered manifest: it also carries the glob-vs-literal guard (Mage declares
/// `files: ["bf16/text_encoder/*"]`, and a single GLOB must take the directory arm — joined
/// verbatim it is not a file and a correctly-installed component reports missing) and the `subdir`
/// narrowing (the shared components mirror hosts every tier AND both components in ONE repo, so the
/// provider must be handed `<snapshot>/bf16/text_encoder`, not the snapshot root).
#[cfg(native_lane)]
fn resolve_trainer_components(
    engine_id: &str,
    base_model_id: &str,
    settings: &Settings,
    bound_aux_paths: Option<&Value>,
) -> WorkerResult<std::collections::BTreeMap<String, WeightsSource>> {
    // Seed any component the portable guard already verified and staged into
    // `__portableAuxPaths` BEFORE consulting the HF cache (SW-7030, reviews
    // 4533688101 & 4533885136): Iris rank processes construct fresh settings
    // and do not inherit the coordinator's process-global overlay, so
    // disconnecting or mutating the original HF library after staging must
    // neither fail rank startup nor substitute unverified bytes.
    let mut prebound = std::collections::BTreeMap::new();
    if let Some(paths) = bound_aux_paths.and_then(Value::as_object) {
        if let Some(descriptor) = crate::inference_runtime::media_descriptor(engine_id) {
            for &component_id in descriptor.required_components {
                if let Some(source) = paths
                    .get(component_id)
                    .and_then(Value::as_str)
                    .map(PathBuf::from)
                    .map(bound_component_weights_source)
                {
                    prebound.insert(component_id.to_owned(), source);
                }
            }
        }
        if !prebound.contains_key("text_encoder") {
            if let Some(source) = paths
                .get("text_encoder")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .map(bound_component_weights_source)
            {
                prebound.insert("text_encoder".to_owned(), source);
            }
        }
    }
    let Some(descriptor) = crate::inference_runtime::media_descriptor(engine_id) else {
        return Ok(prebound);
    };
    if descriptor.required_components.is_empty() {
        return Ok(prebound);
    }
    if descriptor
        .required_components
        .iter()
        .all(|component_id| prebound.contains_key(*component_id))
    {
        return Ok(prebound);
    }
    let manifest_entry = builtin_model_manifest_entry(base_model_id).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "training base model '{base_model_id}' has no builtin catalog entry to resolve its \
             '{engine_id}' components from"
        ))
    })?;
    crate::model_jobs::resolve_co_requisites_for_tier_with_prebound(
        &descriptor,
        &manifest_entry,
        settings,
        Some(TRAINING_COMPONENT_TIER),
        &prebound,
    )
}

#[cfg(native_lane)]
fn bound_component_weights_source(path: PathBuf) -> WeightsSource {
    if path.is_file() {
        WeightsSource::File(path)
    } else {
        WeightsSource::Dir(path)
    }
}

/// Everything a trainer's [`LoadSpec`] is built from, resolved from the plan before any weights
/// load: the base weights directory, LTX-2.3's bundled Gemma-3 text encoder, and the caller-staged
/// components (the base model's pinned `coRequisite`s and, for an Iris REPA run, the integrity-checked
/// DINOv2 teacher TRAINING resource). Shared by the in-process trainer and every Iris rank process
/// (sc-25689), so they can never load different inputs.
/// Resolved FLUX.3 training base: either the dense pinned publisher snapshot, or — ONLY when
/// `allow_quantized_base = true` (`SW-7436` / `OPT-9`) — a catalog-pinned locally-derived `q4`/`q8`
/// package paired with the `text_encoder` and `autoencoder` staged from the verified publisher
/// snapshot.
#[cfg(native_lane)]
#[derive(Debug, PartialEq, Eq)]
enum Flux3TrustedTrainingBase {
    PublisherDense(PathBuf),
    DerivedPacked {
        publisher_root: PathBuf,
        quantize: gen_core::Quant,
        package_dir: PathBuf,
        text_encoder_dir: PathBuf,
        autoencoder_file: PathBuf,
    },
}

#[cfg(native_lane)]
fn flux3_trusted_training_base(
    settings: &Settings,
    weights_dir: &Path,
    allow_quantized_base: bool,
    requested_tier: Option<&str>,
    manifest_override: Option<&JsonObject>,
    platform: &str,
) -> WorkerResult<Flux3TrustedTrainingBase> {
    use sceneworks_core::image_request::Flux3Tier;
    use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
    let trusted = settings
        .verified_revision_source(BASE_ID, BASE_REPO, BASE_REVISION)
        .map(Path::to_path_buf)
        .or_else(|| {
            crate::flux3_receipted_snapshot(&settings.data_dir, BASE_REPO, BASE_REVISION, BASE_ID)
        })
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "FLUX.3 training requires the installed receipt-backed publisher base or a verified portable source at its pinned revision.".to_owned(),
            )
        })?;
    let actual = std::fs::canonicalize(weights_dir)
        .map_err(|error| WorkerError::InvalidPayload(format!("FLUX.3 baseModelPath: {error}")))?;
    let expected = std::fs::canonicalize(&trusted)
        .map_err(|error| WorkerError::InvalidPayload(format!("FLUX.3 publisher base: {error}")))?;
    if actual == expected {
        return Ok(Flux3TrustedTrainingBase::PublisherDense(trusted));
    }
    if !allow_quantized_base {
        return Err(WorkerError::InvalidPayload(
            "FLUX.3 baseModelPath does not name the pinned publisher training base.".to_owned(),
        ));
    }
    // Explicit user opt-in QLoRA (`allow_quantized_base = true`): allow a verified catalog-pinned
    // locally-derived q4/q8 package while still requiring the verified publisher snapshot for its
    // external text encoder and autoencoder.
    let builtin_entry;
    let manifest_entry = match manifest_override {
        Some(entry) => entry,
        None => {
            builtin_entry = builtin_model_manifest_entry(BASE_ID).ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "FLUX.3 base model is missing from the builtin catalog.".to_owned(),
                )
            })?;
            builtin_entry.as_object().ok_or_else(|| {
                WorkerError::InvalidPayload("FLUX.3 builtin catalog entry is malformed.".to_owned())
            })?
        }
    };
    let candidates: &[Flux3Tier] = match requested_tier {
        Some(tier) if tier.eq_ignore_ascii_case("q8") => &[Flux3Tier::Q8],
        Some(tier) if tier.eq_ignore_ascii_case("q4") => &[Flux3Tier::Q4],
        None => &[Flux3Tier::Q8, Flux3Tier::Q4],
        Some(_) => &[],
    };
    for &tier in candidates {
        let Ok(derived_dir) = crate::image_jobs::flux3_precision::flux3_derived_tier_dir(
            &settings.data_dir,
            manifest_entry,
            tier,
            platform,
        ) else {
            continue;
        };
        if std::fs::canonicalize(&derived_dir).ok() != Some(actual.clone()) {
            continue;
        }
        let (package_dir, text_encoder_dir, autoencoder_file) =
            crate::image_jobs::flux3_precision::resolve_flux3_package(
                tier,
                &trusted,
                &derived_dir,
            )?;
        let quantize = match tier {
            Flux3Tier::Q4 => gen_core::Quant::Q4,
            Flux3Tier::Q8 => gen_core::Quant::Q8,
            _ => unreachable!("FLUX.3 QLoRA derived candidates are q4/q8 only"),
        };
        return Ok(Flux3TrustedTrainingBase::DerivedPacked {
            publisher_root: trusted,
            quantize,
            package_dir,
            text_encoder_dir,
            autoencoder_file,
        });
    }
    Err(WorkerError::InvalidPayload(
        "FLUX.3 QLoRA baseModelPath does not name the pinned publisher base or a verified derived q4/q8 package.".to_owned(),
    ))
}

#[cfg(native_lane)]
pub(crate) struct TrainerLoadInputs {
    weights_dir: PathBuf,
    text_encoder: Option<WeightsSource>,
    components: std::collections::BTreeMap<String, WeightsSource>,
    /// The staged tier's load quant (MiniMax-H3-Image's packed q8/q4 DiT, SW-7103, or FLUX.3
    /// QLoRA's derived q8/q4 package, SW-7436); `None` for every dense base.
    quantize: Option<gen_core::Quant>,
    /// Explicit user opt-in QLoRA flag (`SW-7436` / `OPT-9`): allows loading a packed Q4/Q8 frozen
    /// base on supported large DiT trainers. Always `false` by default and never auto-enabled.
    allow_quantized_base: bool,
}

#[cfg(native_lane)]
impl TrainerLoadInputs {
    pub(crate) fn resolve(
        settings: &Settings,
        plan: &TrainingPlan,
        engine_id: &str,
    ) -> WorkerResult<Self> {
        Self::resolve_inner(settings, plan, engine_id, None, std::env::consts::OS)
    }

    fn resolve_inner(
        settings: &Settings,
        plan: &TrainingPlan,
        engine_id: &str,
        flux3_manifest_override: Option<&JsonObject>,
        platform: &str,
    ) -> WorkerResult<Self> {
        // Defense-in-depth gate (SW-7436 / OPT-9): require BOTH explicit user opt-in AND a
        // target in the supported large-DiT QLoRA allowlist so raw/persisted plans for unsupported
        // targets can never leak `allow_quantized_base = true`.
        let allow_quantized_base =
            sceneworks_core::resolved_options::TrainingExecutionOptions::for_config(
                &plan.config,
                &plan.target.kernel,
                &plan.target.base_model,
            )
            .map_err(WorkerError::InvalidPayload)?
            .common
            .qlora_quantized_base
                && sceneworks_core::training::supports_qlora_quantized_base(
                    &plan.target.kernel,
                    &plan.target.base_model,
                );
        // MiniMax-H3-Image (SW-7103): the base is a tier the catalog rows resolve — the upstream
        // snapshot root for bf16, the re-host's `{tier}/` for q8/q4 — plus MiniMax-H3's text encoder
        // at that tier, staged exactly as a render of the same tier stages them. The plan's
        // `baseModelPath` only names the bf16 snapshot, so the trainer resolves from the catalog.
        if engine_id == gen_core_train::h3_image::TRAINER_ID {
            let tier = sceneworks_core::training::minimax_h3_image_base_tier(&plan.config.advanced)
                .map_err(WorkerError::InvalidPayload)?;
            let spec =
                crate::image_jobs::minimax_h3_image::training_load_spec(&settings.data_dir, tier)?;
            let WeightsSource::Dir(weights_dir) = spec.weights else {
                return Err(WorkerError::InvalidPayload(format!(
                    "{engine_id} training resolved a single-file base; expected its snapshot root"
                )));
            };
            return Ok(Self {
                weights_dir,
                text_encoder: None,
                components: spec.components,
                quantize: spec.quantize,
                allow_quantized_base: false,
            });
        }
        let mut weights_dir = resolve_app_managed_model_dir(
            settings,
            &plan.target.base_model_path,
            "Training baseModelPath",
        )?;
        let mut quantize = None;
        let mut flux3_staged_components: Option<(PathBuf, PathBuf)> = None;
        if engine_id == "flux3_klein_base" {
            let requested_tier = if allow_quantized_base {
                sceneworks_core::training::qlora_base_tier(&plan.config.advanced)
                    .map_err(WorkerError::InvalidPayload)?
            } else {
                None
            };
            match flux3_trusted_training_base(
                settings,
                &weights_dir,
                allow_quantized_base,
                requested_tier,
                flux3_manifest_override,
                platform,
            )? {
                Flux3TrustedTrainingBase::PublisherDense(trusted) => {
                    crate::flux3_runtime_bundle_check(
                        &trusted,
                        sceneworks_core::training::flux3::BASE_ID,
                    )
                    .map_err(WorkerError::InvalidPayload)?;
                }
                Flux3TrustedTrainingBase::DerivedPacked {
                    publisher_root,
                    quantize: derived_quant,
                    package_dir,
                    text_encoder_dir,
                    autoencoder_file,
                } => {
                    crate::flux3_runtime_bundle_check(
                        &publisher_root,
                        sceneworks_core::training::flux3::BASE_ID,
                    )
                    .map_err(WorkerError::InvalidPayload)?;
                    weights_dir = package_dir;
                    quantize = Some(derived_quant);
                    flux3_staged_components = Some((text_encoder_dir, autoencoder_file));
                }
            }
        }
        // LTX-2.3's Gemma-3 text encoder lives OUTSIDE `weights_dir` — thread the bundled sibling onto
        // the trainer `LoadSpec` so a self-contained install trains without a separate gemma download
        // (sc-9989).
        let text_encoder =
            if engine_id == "ltx_2_3" && plan.extra.contains_key("__portableAuxPaths") {
                let path = plan
                    .extra
                    .get("__portableAuxPaths")
                    .and_then(|paths| paths.get("ltx_training_text_encoder"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        WorkerError::InvalidPayload(
                            "portable LTX training text encoder is not bound".to_owned(),
                        )
                    })?;
                Some(WeightsSource::Dir(PathBuf::from(path)))
            } else {
                training_text_encoder(engine_id, &weights_dir, Some(&settings.data_dir))
            };
        // Caller-staged model components (epic 13657, sc-13682): the base model's pinned
        // `coRequisite` downloads the trainer's engine consumes — SDXL's CLIP-L/bigG tokenizers +
        // fp16-fix VAE on candle, Iris' Qwen3-VL text encoder. A missing one fails the job with an
        // actionable error naming the component id + repo.
        let mut components = resolve_trainer_components(
            engine_id,
            &plan.target.base_model,
            settings,
            plan.extra.get("__portableAuxPaths"),
        )?;
        if sceneworks_core::training::moss_training_preview_dmd(
            &plan.config,
            &plan.target.base_model,
        )
        .map_err(WorkerError::InvalidPayload)?
        {
            let entry = builtin_model_manifest_entry(&plan.target.base_model).ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "MOSS training model is missing from the catalog".into(),
                )
            })?;
            let entry = Value::Object(
                sceneworks_core::moss_image::selected_components_for_purpose(
                    entry.as_object().expect("builtin model object"),
                    Some("moss_dmd_unmerged_bf16"),
                )
                .map_err(WorkerError::InvalidPayload)?,
            );
            for id in ["moss-dmd-lora", "moss-dmd-time", "moss-dmd-dataspace"] {
                let source = if let Some(paths) = plan.extra.get("__portableAuxPaths") {
                    let path = paths.get(id).and_then(Value::as_str).ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "portable MOSS preview component {id} is not bound"
                        ))
                    })?;
                    bound_component_weights_source(PathBuf::from(path))
                } else {
                    crate::model_jobs::resolve_optional_component(&entry, id, settings)
                        .ok_or_else(|| WorkerError::InvalidPayload(format!("MOSS preview component {id} missing; install the 8-step DMD package in Models")))?
                };
                components.insert(id.into(), source);
            }
        }
        // Iris REPA (sc-25689): the frozen teacher is a separately installed TRAINING resource,
        // re-verified (size + sha256) before every run and never downloaded here.
        let bound_teacher = plan
            .extra
            .get("__portableAuxPaths")
            .and_then(|paths| paths.get("repa_teacher"))
            .and_then(Value::as_str)
            .map(PathBuf::from);
        if plan.extra.contains_key("__portableAuxPaths")
            && sceneworks_core::training::iris::is_iris_training_kernel(&plan.target.kernel)
            && sceneworks_core::training::iris::curricula::iris_repa_enabled(
                &sceneworks_core::training::iris::iris_options(&plan.config)
                    .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?,
            )
            && bound_teacher.is_none()
        {
            return Err(WorkerError::InvalidPayload(
                "portable Iris REPA teacher is not bound".to_owned(),
            ));
        }
        let teacher = if let Some(path) = bound_teacher {
            let dir = if path.is_file() {
                path.parent()
                    .ok_or_else(|| {
                        WorkerError::InvalidPayload(
                            "portable REPA teacher path has no parent".to_owned(),
                        )
                    })?
                    .to_path_buf()
            } else {
                path
            };
            crate::iris_curricula::verify_repa_teacher_file(
                &sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(
                    &settings.data_dir,
                ),
                &dir.join(sceneworks_core::training::iris::curricula::IRIS_REPA_TEACHER_FILE),
            )
            .map_err(WorkerError::InvalidPayload)?;
            Some(WeightsSource::Dir(dir))
        } else {
            crate::iris_curricula::repa_teacher_component(settings, plan)?
        };
        if let Some((text_encoder_dir, autoencoder_file)) = flux3_staged_components {
            components.insert(
                gen_core_flux3::TEXT_ENCODER_COMPONENT.to_owned(),
                WeightsSource::Dir(text_encoder_dir),
            );
            components.insert(
                gen_core_flux3::AUTOENCODER_COMPONENT.to_owned(),
                WeightsSource::File(autoencoder_file),
            );
        }
        if let Some(teacher) = teacher {
            components.insert(
                gen_core_iris::train::repa::TEACHER_COMPONENT.to_owned(),
                teacher,
            );
        }
        Ok(Self {
            weights_dir,
            text_encoder,
            components,
            quantize,
            allow_quantized_base,
        })
    }

    /// The inputs of an Iris depth / restoration task run (sc-25687 / sc-25688): its resolved task
    /// export and staged components.
    pub(crate) fn from_task(
        engine_id: &str,
        weights_dir: PathBuf,
        components: std::collections::BTreeMap<String, WeightsSource>,
    ) -> Self {
        Self {
            text_encoder: training_text_encoder(engine_id, &weights_dir, None),
            weights_dir,
            components,
            quantize: None,
            allow_quantized_base: false,
        }
    }

    /// The trainer `LoadSpec`. Load precision tracks the requested `train_dtype` (advanced
    /// `mixedPrecision`, default bf16). The MLX Lens trainer loads its DiT at this precision and
    /// enforces `train_dtype` against it (sc-5148), so f32 training must load at Fp32; the
    /// cast-based MLX trainers (z-image/kolors/sdxl/wan/ltx) load dense and ignore `precision`, so
    /// this is inert for them — the default bf16 path is byte-identical to before. The candle
    /// trainers are lazy (sc-7817): they build the frozen base inside `train()` at the request's
    /// `train_dtype`, so `LoadSpec.precision` is likewise inert for them and this mapping stays
    /// harmless.
    pub(crate) fn load_spec(self, engine_id: &str, train_dtype: &str) -> LoadSpec {
        let load_precision = training_load_precision(engine_id, train_dtype);
        let mut spec = LoadSpec::new(WeightsSource::Dir(self.weights_dir))
            .with_allow_quantized_base(self.allow_quantized_base);
        spec.precision = load_precision;
        spec.quantize = self.quantize;
        // LTX-2.3's bundled Gemma-3 TE (sc-9989); `None` for every other family.
        spec.text_encoder = self.text_encoder;
        self.components
            .into_iter()
            .fold(spec, |spec, (id, source)| spec.with_component(id, source))
    }
}

/// The tier a training run resolves its base + shared components from. Dense by definition: the
/// gradient path needs unpacked projections, and the app's `TrainingTierMissing` pre-flight plus the
/// engine's own packed-weight refusal both key off this same tier.
#[cfg(native_lane)]
const TRAINING_COMPONENT_TIER: &str = "bf16";

/// Execute a real training run on the in-process native engine (mlx-gen on macOS, candle-gen
/// off-Mac via `backend-candle`, sc-7817). Loads the (frozen) base model via a [`LoadSpec`] (exactly
/// as inference's `load_engine`), runs the family trainer on a blocking thread, streams staged
/// progress, honors cancellation via the engine's [`CancelFlag`], and reports the produced adapter.
/// The adapter is written by the engine into the plan's `output.outputDir`; the API registers it
/// from the staged manifest entry. Backend-neutral: `load_trainer(engine_id, …)` resolves whichever
/// backend's trainer is registered under `engine_id`.
/// A real run's preparation up to its weights-free preflight (sc-2124): first the subject-mask
/// prepass generates the masks the API found missing (`subjectMaskPrepass`; a no-op without it),
/// posting progress in `0.01..=0.04`; then "Preparing LoRA training." at 0.05, so progress only
/// moves forward; then the strict preflight against the masks now stored. `make_segmenter` is the
/// prepass's segmenter factory ([`crate::subject_mask_jobs::installed_sam3_segmenter`] in
/// production).
#[cfg(native_lane)]
async fn prepare_training_run<M>(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    make_segmenter: M,
) -> WorkerResult<PreparedTrainingRun>
where
    M: FnOnce(gen_core::CancelFlag) -> WorkerResult<crate::subject_mask_jobs::SegmentBatch>,
{
    crate::subject_mask_jobs::run_training_subject_mask_prepass_with(
        api,
        settings,
        job,
        make_segmenter,
    )
    .await?;
    update_job(
        api,
        &job.id,
        training_progress(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.05,
            "Preparing LoRA training.",
            None,
            backend_label(&settings.gpu_id),
        ),
    )
    .await?;
    preflight_training_run_async(api, settings, &job.id, plan, false).await
}

#[cfg(all(test, native_lane))]
pub(crate) async fn run_training_execution(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
) -> WorkerResult<()> {
    run_training_execution_with_admission(
        api,
        settings,
        job,
        plan,
        crate::admission::training::TrainingExecutionAdmission::default(),
    )
    .await
}

#[cfg(native_lane)]
pub(crate) async fn run_training_execution_with_admission(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    admission: crate::admission::training::TrainingExecutionAdmission,
) -> WorkerResult<()> {
    run_training_execution_drive_observing_cancel(
        api,
        settings,
        job,
        plan,
        admission,
        crate::inference_runtime::load_trainer,
        std::sync::Arc::new(crate::iris_dist::CurrentExeLauncher),
        |_| {},
    )
    .await
}

/// [`run_training_execution`] with the trainer loader supplied by the caller — the training twin of
/// the image lane's `generate_stream_using` seam. Every pre-load decision (plan preflight, the Iris
/// memory floor + data walk, base/component resolution), the blocking drive, the progress/cancel
/// consumer and the completion result are the production code; only the engine is injectable, so a
/// test pins exactly what reaches `Trainer::train` and what the job API sees, without weights.
#[cfg(native_lane)]
pub(crate) async fn run_training_execution_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    load_trainer: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn gen_core::Trainer>>
        + Send
        + 'static,
) -> WorkerResult<()> {
    run_training_execution_drive(
        api,
        settings,
        job,
        plan,
        load_trainer,
        std::sync::Arc::new(crate::iris_dist::CurrentExeLauncher),
    )
    .await
}

/// [`run_training_execution_using`] with the multi-rank launcher supplied too (sc-25689): an Iris
/// run that asks for more than one rank never loads a trainer in this process — the worker becomes
/// the coordinator of `world_size` rank processes ([`crate::iris_dist::drive_rank_fleet`]) whose
/// rank-0 events feed the very same consumer below. Tests inject fake rank processes here.
#[cfg(native_lane)]
pub(crate) async fn run_training_execution_drive(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    load_trainer: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn gen_core::Trainer>>
        + Send
        + 'static,
    launcher: std::sync::Arc<dyn crate::iris_dist::RankLauncher>,
) -> WorkerResult<()> {
    run_training_execution_drive_observing_cancel(
        api,
        settings,
        job,
        plan,
        crate::admission::training::TrainingExecutionAdmission::default(),
        load_trainer,
        launcher,
        |_| {},
    )
    .await
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_training_execution_drive_observing_cancel(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    admission: crate::admission::training::TrainingExecutionAdmission,
    load_trainer: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn gen_core::Trainer>>
        + Send
        + 'static,
    launcher: std::sync::Arc<dyn crate::iris_dist::RankLauncher>,
    observe_request: impl FnOnce(&TrainingRequest) + Send + 'static,
) -> WorkerResult<()> {
    let backend = backend_label(&settings.gpu_id);
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    let mut prepared_run = prepare_training_run(
        api,
        settings,
        job,
        plan,
        crate::subject_mask_jobs::installed_sam3_segmenter(settings),
    )
    .await?;

    // Iris-3B (sc-25685/sc-25686): the declared memory floor refuses an undersized host BEFORE the
    // model loads, and the trainer's unused-tail condition (it prints it on stderr only) is put in
    // the job — progress message, structured log event and the result.
    // Under SW-7422 (D4/E5): when pre-guard already admitted the job at or above its measured
    // minimum (`admission.admitted_at_minimum`), `iris_training_preflight` honors D4 and never
    // refuses on the legacy floor table; instead it engages the optimized composition.
    let (run_notes, d4_overrode_legacy_floor) =
        if sceneworks_core::training::iris::is_iris_training_kernel(&plan.target.kernel) {
            match iris_training_preflight(
                api,
                settings,
                job,
                plan,
                &prepared_run.request,
                backend,
                admission,
            )
            .await
            {
                Ok(preflight) => preflight,
                Err(error) => return prepared_run.finish(Err(error)),
            }
        } else {
            (JsonObject::new(), false)
        };

    // SW-7422 (MMA-6 / D4, E5, E6): engage the optimized composition whenever the claiming
    // worker's pre-guard selection chose `Optimized` (including jobs admitted at/above minimum
    // below resident peak with no warning, and D4 overrides) — never keyed on `job.memory_warning`
    // (which would miss Fits-below-resident runs and misfire on stale submit warnings).
    let effective_composition = if d4_overrode_legacy_floor {
        crate::admission::training::TrainingCompositionSelection::Optimized
    } else {
        admission.composition
    };
    let engage_optimized = effective_composition
        == crate::admission::training::TrainingCompositionSelection::Optimized;
    if engage_optimized
        && crate::admission::training::apply_optimized_training_composition(
            &mut prepared_run.request.config,
            plan,
            crate::iris_training::training_lane(),
        )
    {
        tracing::info!(
            event = "training_selected_optimized_composition",
            job_id = %job.id,
            kernel = %plan.target.kernel,
            base_model = %plan.target.base_model,
            admitted_at_minimum = admission.admitted_at_minimum,
            d4_overrode_legacy_floor,
            "training job selected optimized memory composition"
        );
    }

    let engine_id = prepared_run.engine_id;
    // The trainer's load inputs (the base weights, LTX-2.3's bundled TE, the caller-staged
    // components incl. the Iris REPA teacher) — resolved BEFORE the blocking thread so a missing one
    // fails the job with an actionable error. A multi-rank run resolves them here too (each rank
    // re-resolves its own), so a missing resource is refused before any rank process starts.
    // Iris depth / restoration (sc-25687 / sc-25688): the task export the run fine-tunes and its
    // caller-staged components (empty-prompt source, the integrity-checked training resources),
    // resolved cache-only — nothing downloads at training time.
    let load_inputs = match crate::iris_task_training::task_objective(
        &plan.target.kernel,
        &plan.target.base_model,
    ) {
        Some(objective) => {
            let task_settings = settings.clone();
            let config = plan.config.clone();
            let bound_aux_paths = plan.extra.get("__portableAuxPaths").cloned();
            let resolved = crate::load_progress::spawn_blocking(move || {
                crate::iris_task_training::task_load_inputs_bound(
                    &task_settings,
                    objective,
                    &config,
                    bound_aux_paths.as_ref(),
                )
            })
            .await
            .map_err(|error| task_join_error("Iris training resource check", error))
            .and_then(|resolved| resolved.map_err(WorkerError::InvalidPayload));
            match resolved {
                Ok(inputs) => {
                    TrainerLoadInputs::from_task(engine_id, inputs.weights, inputs.components)
                }
                Err(error) => return prepared_run.finish(Err(error)),
            }
        }
        None => match TrainerLoadInputs::resolve(settings, plan, engine_id) {
            Ok(inputs) => inputs,
            Err(error) => return prepared_run.finish(Err(error)),
        },
    };

    if let Err(error) = tokio::fs::create_dir_all(&prepared_run.request.output_dir).await {
        return prepared_run.finish(Err(error.into()));
    }
    // sc-25785: a step-0 run clears an earlier run's resume bundles; a resume run reports the
    // checkpoint it continues from, so the job records it from its first progress update.
    let prepare_resume = if plan.target.kernel == "moss_image_lora" {
        prepare_moss_training_resume_dir
    } else {
        prepare_training_resume_dir
    };
    let resume_checkpoint_step = match prepare_resume(
        prepared_run.request.config.resume,
        &prepared_run.request.output_dir,
        &prepared_run.request.file_name,
    ) {
        Ok(step) => step,
        Err(error) => return prepared_run.finish(Err(error)),
    };
    // sc-14056: the interim `networkType == "full"` rejection that used to sit here is gone. It
    // existed because this worker pinned a sceneworks-gen-core without `TrainingConfig.full_finetune`
    // and `mage_flow_lora` was in no routed training set, so a full request would have been mapped
    // onto a LoRA adapter and trained the WRONG thing. Both causes are fixed in this change (the pin
    // advanced past the full-tune engine wiring, and the kernel joined `MLX_ROUTED_TRAINING_KERNELS`),
    // and `map_training_config` now threads `full_finetune` through explicitly. A trainer that cannot
    // serve a full request rejects it itself, typed, via gen-core's `validate_full_finetune_request`
    // floor — so the guard is no longer this layer's job.
    //
    // Apply backend-specific safety overrides before the config reaches the engine: candle can't run
    // a dense backward over the big-DiT families without a CUDA OOM, so `finalize_training_config`
    // forces gradient checkpointing on for them (see `candle_requires_gradient_checkpointing`)
    // regardless of the plan value.
    // On macOS this is the identity. See its doc comment for the why.
    let sample_config = prepared_run.request.config.clone();
    let total_steps = prepared_run.request.config.steps;

    if let Err(error) =
        check_cancel(api, &job.id, "LoRA training canceled before it started.").await
    {
        return prepared_run.finish(Err(error));
    }

    // Trainers own a separate model, including when the generation cache holds the same family.
    // Release this worker's idle engines before the trainer measures its live memory budget.
    // Iris already does this in its earlier, model-specific preflight.
    if !sceneworks_core::training::iris::is_iris_training_kernel(&plan.target.kernel) {
        if let Err(error) = evict_training_resident_engines(&job.id).await {
            return prepared_run.finish(Err(error));
        }
    }

    let PreparedTrainingRun {
        engine_id,
        request,
        prepared_inputs,
    } = prepared_run;

    let cancel = request.cancel.clone();
    let (tx, rx) = tokio::sync::mpsc::channel::<TrainEvent>(64);

    // Multi-rank Iris (sc-25689): this process coordinates the rank processes; it loads no trainer.
    let fleet_world = crate::iris_dist::fleet_world_size(plan);
    if fleet_world > 1 {
        drop(load_inputs);
        drop(request);
        finish_prepared_input_operation(Ok(()), prepared_inputs)?;
        let mut run_notes = run_notes;
        run_notes.insert(
            "irisDistributed".to_owned(),
            crate::iris_dist::fleet_receipt(plan, fleet_world),
        );
        let fleet_settings = settings.clone();
        let fleet_job_id = job.id.clone();
        let fleet_plan = plan.clone();
        let fleet_cancel = cancel.clone();
        let blocking = crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
            crate::iris_dist::drive_rank_fleet(
                &fleet_settings,
                &fleet_job_id,
                &fleet_plan,
                engage_optimized,
                launcher.as_ref(),
                &tx,
                &fleet_cancel,
            )
        });
        return consume_training_events(
            api,
            settings,
            job,
            plan,
            sample_config,
            backend,
            total_steps,
            resume_checkpoint_step,
            rx,
            cancel,
            blocking,
            run_notes,
        )
        .await;
    }
    drop(launcher);

    let blocking = {
        crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
            // Every trainer is lazy: the candle trainers build the frozen base inside `train()`
            // (sc-7817) and the MLX trainers (`mlx_gen::train::lazy::LazyTrainer`, sc-2124) load it
            // on first need — in `train()`, or in `validate()` when custom `lora_target_modules`
            // need the loaded model. So `load_trainer` reads no weights, and a base-load failure
            // surfaces from `validate`/`train` instead (see `trainer_validate_error`).
            // Production supplies a no-op. The opt-in test bridge may inspect the
            // exact prepared request and clone its flag; it never replaces or resets it.
            observe_request(&request);
            let spec = load_inputs.load_spec(engine_id, &request.config.train_dtype);
            let operation = (|| {
                // A typed fault classified mid-run must not let the trainer's destructor touch the
                // poisoned device when this closure drops it.
                let mut trainer =
                    crate::DeviceOwned::new(load_trainer(engine_id, &spec).map_err(|error| {
                        crate::generation_error(&format!("{engine_id} trainer load failed"), error)
                    })?);
                trainer
                    .validate(&request)
                    .map_err(|error| trainer_validate_error(engine_id, error))?;
                // If the consumer loop has returned early (a POST failure / 409 dropped `rx`), the
                // channel is closed. Detect that here and trip the engine cancel flag so the trainer
                // bails at its next cooperative check instead of silently running to completion on a
                // job nobody is listening to (sc-8804, F-003 — the swallowed-closed-channel leak). The
                // `progress_cancel` clone is the same flag threaded into the `TrainingRequest`.
                let progress_cancel = request.cancel.clone();
                let mut on_progress = |progress: TrainingProgress| {
                    crate::load_progress::training_progress(&progress);
                    if tx.blocking_send(TrainEvent::Progress(progress)).is_err() {
                        progress_cancel.cancel();
                    }
                };
                trainer
                    .train(&request, &mut on_progress)
                    .map_err(|error| crate::generation_error("training failed", error))
            })();
            // The operation closure owns and drops the trainer on success, validation failure,
            // load failure, training failure, or cancellation. Drop the request next, then release
            // the owner lock and remove the snapshot set explicitly on every one of those paths.
            drop(request);
            let output = finish_prepared_input_operation(operation, prepared_inputs)?;
            let _ = tx.blocking_send(TrainEvent::Done(output));
            Ok(())
        })
    };

    consume_training_events(
        api,
        settings,
        job,
        plan,
        sample_config,
        backend,
        total_steps,
        resume_checkpoint_step,
        rx,
        cancel,
        blocking,
        run_notes,
    )
    .await
}

/// Release only this worker's resident inference engines. A trainer measures its budget after
/// this boundary and owns its own weights; generation residency cannot be reused or credited.
#[cfg(native_lane)]
async fn evict_training_resident_engines(job_id: &str) -> WorkerResult<()> {
    let generator = crate::generator_cache::evict_cached_generator().await?;
    let transform = crate::transform_cache::evict_resident_transform().await?;
    if generator || transform {
        tracing::info!(
            event = "training_evicted_resident_engines",
            job_id,
            generator,
            transform
        );
    }
    Ok(())
}

/// Pure pre-load gate shared by [`iris_training_preflight`] and unit tests: validates device
/// topology and backend-specific optimizer-offload compatibility before evaluating the legacy
/// memory floor, and ensures `InvalidPlan` refusals (`invalid_pricing_plan`) are never swallowed
/// by the D4 `admitted_at_minimum` memory-floor override.
#[cfg(any(test, native_lane))]
fn evaluate_iris_preflight_gate(
    lane: &'static str,
    base_model: &str,
    config: &sceneworks_core::training::TrainingConfig,
    devices: u64,
    capacity: Option<f64>,
    admitted_at_minimum: bool,
    job_id: &str,
) -> WorkerResult<bool> {
    if let Some(refusal) = sceneworks_core::training::iris::curricula::iris_topology_refusal(
        config,
        devices,
        crate::iris_training::device_noun(lane),
    ) {
        return Err(WorkerError::InvalidPayload(refusal));
    }
    if let Some(objective) =
        sceneworks_core::training::iris::IrisObjective::from_base_model(base_model)
    {
        if let Some(refusal) =
            sceneworks_core::training::iris::iris_optimizer_offload_refusal(objective, lane, config)
        {
            return Err(WorkerError::InvalidPayload(refusal));
        }
    }
    let mut d4_overrode_legacy_floor = false;
    if let crate::admission::AdmissionDecision::Refuse(refusal) =
        crate::admission::training::admit_iris_training_worker(
            lane, base_model, config, devices, capacity,
        )
    {
        if admitted_at_minimum && refusal.reason_code != "invalid_pricing_plan" {
            // D4 / E5: live budget already covered the measured/derived minimum before the source
            // guard, so no memory refusal happens at any phase; engage the optimized composition.
            d4_overrode_legacy_floor = true;
            tracing::info!(
                event = "iris_training_preflight_d4_admitted_at_minimum",
                job_id = %job_id,
                base_model = %base_model,
                lane,
                legacy_refusal = %refusal.message,
                "Iris training admitted at/above minimum (D4); skipping legacy floor refusal and engaging optimized composition"
            );
        } else {
            return Err(crate::admission::refusal_to_worker_error(refusal));
        }
    }
    Ok(d4_overrode_legacy_floor)
}

/// The Iris-only pre-load gate of [`run_training_execution_using`]: refuse a host under the
/// declared memory floor (never admitted unbounded unless pre-guard already admitted at/above a
/// measured minimum per `D4`), and report the trainer's unused-tail condition. Returns `(notes,
/// d4_overrode_legacy_floor)` folded into the completion result (`dataWalk`, `warnings`) and
/// composition selection.
#[cfg(native_lane)]
async fn iris_training_preflight(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    request: &TrainingRequest,
    backend: &str,
    admission: crate::admission::training::TrainingExecutionAdmission,
) -> WorkerResult<(JsonObject, bool)> {
    let lane = crate::iris_training::training_lane();
    #[cfg(target_os = "macos")]
    let capacity = {
        let _ = settings;
        crate::iris_training::mlx_training_capacity_gb()
    };
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let capacity = Some(
        crate::iris_training::candle_training_capacity_gb(&settings.gpu_id)
            .await
            .map_err(WorkerError::InvalidPayload)?,
    );
    // sc-25689: the topology this worker can host (its own device(s); more ranks than devices need
    // the explicit `share_device` opt-in), then the declared floor of the busiest device — one
    // rank's floor (+ the REPA teacher) times the ranks sharing it.
    let devices = crate::iris_dist::visible_training_devices(settings);
    let d4_overrode_legacy_floor = evaluate_iris_preflight_gate(
        lane,
        &plan.target.base_model,
        &plan.config,
        devices,
        capacity,
        admission.admitted_at_minimum,
        &job.id,
    )?;
    // S7: a generation run needs the pinned root backbone AND the Qwen3-VL text encoder — repeated
    // here (cache-only, nothing downloads) so a job enqueued before an uninstall is refused with
    // the same words before anything loads. (Depth / restoration repeat theirs in
    // `task_load_inputs`.)
    if sceneworks_core::training::iris::IrisObjective::from_base_model(&plan.target.base_model)
        == Some(sceneworks_core::training::iris::IrisObjective::Generation)
    {
        if let Some(refusal) = crate::iris_task_training::iris_training_install_refusal(
            &settings.data_dir,
            sceneworks_core::training::iris::IrisObjective::Generation,
            &plan.config,
        ) {
            return Err(WorkerError::InvalidPayload(refusal.message));
        }
    }
    // S11: one resident Iris engine at a time. The trainer loads its own copy of the backbone, so a
    // warm generator (an `iris_3b` render keeps 15–22 GB resident for the idle window) or a resident
    // restoration transform leaves first — the declared floor above is judged against the whole
    // capacity and does not see them. Depth jobs do the same before their estimator loads.
    evict_training_resident_engines(&job.id).await?;
    // The engine's own request resolution (stage lineage aside, which needs the checkpoint): every
    // typed refusal — an invalid mesh, a global-batch mismatch, a REPA layer outside the trunk, a
    // shape policy the backbone's patch cannot tile — before anything loads.
    // (The generation objective's plan; the depth / restoration task trainers resolve their own.)
    let mut notes = JsonObject::new();
    if sceneworks_core::training::iris::IrisObjective::from_base_model(&plan.target.base_model)
        == Some(sceneworks_core::training::iris::IrisObjective::Generation)
    {
        let backbone = resolve_app_managed_model_dir(
            settings,
            &plan.target.base_model_path,
            "Training baseModelPath",
        )?;
        let resolved = crate::iris_curricula::resolve_iris_plan(&backbone, plan)
            .map_err(|refusal| WorkerError::InvalidPayload(refusal.message()))?;
        notes.insert("irisPlan".to_owned(), resolved.to_json());
    }
    let Some(report) = crate::iris_training::iris_data_walk_report(
        request.items.len(),
        request.config.batch_size.max(1) as usize,
    ) else {
        return Ok((notes, d4_overrode_legacy_floor));
    };
    notes.insert(
        "dataWalk".to_owned(),
        serde_json::to_value(&report).unwrap_or(Value::Null),
    );
    if let Some(warning) = &report.warning {
        tracing::warn!(
            event = "iris_training_unused_tail",
            job_id = %job.id,
            items = report.items,
            covered = report.covered,
            unused_items = report.unused_items,
            "{warning}"
        );
        notes.insert("warnings".to_owned(), json!([warning]));
        update_job(
            api,
            &job.id,
            training_progress(
                JobStatus::Preparing,
                ProgressStage::Preparing,
                0.05,
                warning,
                None,
                backend,
            ),
        )
        .await?;
    }
    Ok((notes, d4_overrode_legacy_floor))
}

/// First-detection handling for the in-loop training cancel poller (sc-5516): trip the engine
/// `CancelFlag` and post a NON-terminal "Cancelling…" update (indeterminate progress bar —
/// `running` + fraction 0.0 renders the "Working" animation, not a backward jump). The terminal
/// `Canceled` is posted only after the blocking training actually stops (see
/// `consume_training_events`), so the worker row — and therefore the next queued job — is not freed
/// until the GPU is genuinely idle, and the UI honestly shows "Cancelling…" until completion.
/// Best-effort: a failed status update here is non-fatal because the post-run terminal write is
/// what ultimately frees the worker. Mirrors the image path's `begin_image_cancel` (sc-5515).
#[cfg(native_lane)]
pub(crate) async fn begin_training_cancel(
    api: &ApiClient,
    job_id: &str,
    cancel: &CancelFlag,
    backend: &str,
) {
    cancel.cancel();
    let _ = crate::progress::update_job_cancelling(
        api,
        job_id,
        training_progress(
            JobStatus::Running,
            ProgressStage::Training,
            0.0,
            "Cancelling — finishing the current step…",
            None,
            backend,
        ),
    )
    .await;
}

/// The preview-sample plumbing (sc-5637), lifted out of [`consume_training_events`] into one cohesive
/// unit (sc-8921, F-119): the resolved sample config + output/project/stem paths, plus the accumulated
/// cumulative (`all_samples`) and this-cadence (`latest_samples`) record lists the Training Studio
/// renders. The engine streams `TrainingProgress::Sample` events carrying a decoded RGB bitmap; each is
/// persisted as a PNG project asset off the async thread and the updated lists are streamed live. All
/// best-effort — a persistence hiccup logs and is skipped, never failing the run. Owning this state
/// here shrinks the event loop to `persister.persist(...)` and keeps the Done handler's final-result
/// fold reading the same accumulated samples.
#[cfg(native_lane)]
struct SamplePersister {
    cfg: TrainingConfig,
    /// Directory holding this run's `step-NNNNNN/` preview folders — NOT always under
    /// `output_dir`; see [`resolve_sample_root`].
    sample_root: Option<PathBuf>,
    project_root: Option<PathBuf>,
    stem: String,
    all_samples: Vec<Value>,
    latest_step: u32,
    latest_samples: Vec<Value>,
}

#[cfg(native_lane)]
impl SamplePersister {
    /// Resolve the sample config + destination paths for a run. `output_dir`/`project_root` are
    /// resolved leniently (already validated upstream in `run_training_execution`); if either is
    /// unavailable, samples simply don't render but training is unaffected.
    fn new(
        settings: &Settings,
        job: &JobSnapshot,
        plan: &TrainingPlan,
        cfg: TrainingConfig,
    ) -> Self {
        let output_dir =
            resolve_training_output_dir(settings, &plan.output.output_dir, "Training outputDir")
                .ok();
        let project_root = job.project_id.as_ref().and_then(|project_id| {
            ProjectStore::new(settings.data_dir.clone(), "worker")
                .get_project(project_id)
                .ok()
                // Canonicalize the project root with the SAME normalization the output
                // path went through (`resolve_training_output_dir` -> `normalize_app_managed_path`
                // -> `normalize_existing_or_absolute`). The project store persists `path`
                // lexically (`data_dir.join(...).display()`), so on macOS it stays `/var/...`
                // while `output_dir` resolves to `/private/var/...`; without this, the
                // `strip_prefix(project_root)` in `write_training_sample` fails and every
                // sample record silently loses its `relativePath` (sc-9812 / F-075 follow-up).
                // The project dir always exists here (`find_project_path` requires it), so
                // this canonicalizes fully; fall back to the lexical path if resolution fails.
                .map(|project| {
                    let lexical = PathBuf::from(project.path);
                    normalize_existing_or_absolute(&lexical).unwrap_or(lexical)
                })
        });
        let stem = Path::new(&plan.output.file_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("lora")
            .to_owned();
        let sample_root = resolve_sample_root(
            output_dir.as_deref(),
            project_root.as_deref(),
            &plan.output.lora_id,
        );
        Self {
            cfg,
            sample_root,
            project_root,
            stem,
            all_samples: Vec::new(),
            latest_step: 0,
            latest_samples: Vec::new(),
        }
    }

    /// Persist one `TrainingProgress::Sample` preview and stream the updated cumulative + this-cadence
    /// lists. The PNG encode + atomic rename are blocking, so the owned `image` (no buffer clone) +
    /// owned path/stem/prompt move into a `spawn_blocking` (sc-8909 / F-107). A write failure logs and
    /// is skipped — the run continues.
    #[allow(clippy::too_many_arguments)]
    async fn persist(
        &mut self,
        api: &ApiClient,
        job: &JobSnapshot,
        backend: &str,
        total_steps: u32,
        step: u32,
        index: u32,
        total: u32,
        prompt: String,
        image: gen_core::Image,
    ) -> WorkerResult<()> {
        let sample_root = self.sample_root.clone();
        let project_root = self.project_root.clone();
        let stem = self.stem.clone();
        let sample_steps = self.cfg.sample_steps;
        let sample_guidance_scale = self.cfg.sample_guidance_scale;
        let persisted = crate::load_progress::spawn_blocking(move || {
            write_training_sample(
                sample_root.as_deref(),
                project_root.as_deref(),
                &stem,
                step,
                index,
                &prompt,
                image,
                sample_steps,
                sample_guidance_scale,
            )
        })
        .await
        .map_err(|error| task_join_error("training preview persist task", error))?;
        match persisted {
            Ok(record) => {
                let record = Value::Object(record);
                if step != self.latest_step {
                    self.latest_step = step;
                    self.latest_samples.clear();
                }
                self.all_samples.push(record.clone());
                self.latest_samples.push(record);
                let result = training_samples_result(
                    &self.all_samples,
                    &self.latest_samples,
                    &self.cfg.sample_prompts,
                    self.cfg.sample_steps,
                    self.cfg.sample_guidance_scale,
                );
                update_job(
                    api,
                    &job.id,
                    training_progress(
                        JobStatus::Running,
                        ProgressStage::Training,
                        train_fraction(step, total_steps.max(step)),
                        &format!("Rendered preview {index}/{total} at step {step}."),
                        Some(result),
                        backend,
                    ),
                )
                .await?;
            }
            Err(error) => tracing::warn!(
                event = "training_preview_persist_failed",
                step,
                index,
                error = %error,
                "worker failed to persist training preview — skipping, training continues"
            ),
        }
        Ok(())
    }
}

/// Pick the directory that holds a run's `step-NNNNNN/` preview folders.
///
/// A preview is only *renderable* when its record carries a project-root-relative `relativePath`:
/// the Training Studio's `trainingSampleToAsset` drops any record that has only an absolute `path`,
/// and the API serves media exclusively from `GET /api/v1/projects/:project_id/files/*relative_path`.
/// So the sample root has to sit inside the owning project's tree or the preview is invisible.
///
/// Project-scope runs — the default — already satisfy that: `output_dir` is
/// `<project>/loras/<lora_id>`, so previews go beside the adapter in `<output_dir>/samples/` and
/// strip cleanly. A GLOBAL-scope run (`advanced.outputScope: "global"`, offered on every training
/// target in `sceneworks-core::training`) puts `output_dir` at `<data>/loras/<lora_id>` — OUTSIDE the
/// project tree — so `strip_prefix(project_root)` in [`write_training_sample`] always failed, every
/// record lost its `relativePath`, and the Studio rendered nothing while the PNGs piled up on disk.
/// The sc-9812 / F-075 canonicalization fixed a `/var` vs `/private/var` mismatch on this same
/// `strip_prefix`, but only for output dirs already nested under the project; global scope was never
/// covered, and the unit test's fixture nests the output dir, so it stayed green over the hole.
///
/// Previews are ephemeral render artifacts, not the trained adapter, so a global-scope run keeps its
/// adapter in `<data>/loras/<lora_id>` and parks its previews under the owning project instead:
/// `<project>/training/samples/<lora_id>/`. `delete_lora` sweeps that directory when the LoRA is
/// deleted (see `lora_preview_sample_paths` in apps/rust-api/src/loras.rs) so the relocation doesn't
/// orphan them.
#[cfg(native_lane)]
fn resolve_sample_root(
    output_dir: Option<&Path>,
    project_root: Option<&Path>,
    lora_id: &str,
) -> Option<PathBuf> {
    let output_dir = output_dir?;
    let beside_adapter = output_dir.join("samples");
    // No owning project (or the store lookup failed) — nothing can serve the previews from
    // anywhere, so keep them beside the adapter rather than inventing a home for them.
    let Some(project_root) = project_root else {
        return Some(beside_adapter);
    };
    if output_dir.starts_with(project_root) {
        return Some(beside_adapter);
    }
    // `lora_id` comes off the job payload and is about to be joined as a directory component, so
    // confine it to a single plain component with the same primitive `output.file_name` goes
    // through in `validate_training_plan` — a forged `../…` must not walk previews out of the
    // project tree. A rejected id falls back to the (unservable) adapter-side directory: previews
    // won't render, but nothing escapes and training is unaffected.
    match safe_weight_filename(lora_id, "Training loraId") {
        Ok(component) => Some(
            project_root
                .join("training")
                .join("samples")
                .join(component),
        ),
        Err(error) => {
            tracing::warn!(
                event = "training_preview_sample_root_rejected",
                lora_id,
                error = %error,
                "training loraId is not a plain path component — previews stay beside the adapter \
                 and will not render in the Training Studio"
            );
            Some(beside_adapter)
        }
    }
}

/// Bundle verification reads tensor hashes, so keep it off the async executor. This
/// is also used after cancellation has drained and joined the owned trainer task.
#[cfg(native_lane)]
async fn verified_moss_resume_step(
    settings: &Settings,
    plan: &TrainingPlan,
) -> WorkerResult<Option<u32>> {
    let output_dir =
        resolve_training_output_dir(settings, &plan.output.output_dir, "Training outputDir")?;
    let file_name = plan.output.file_name.clone();
    crate::load_progress::spawn_blocking(move || {
        latest_moss_training_resume_step(&output_dir, &file_name)
    })
    .await
    .map_err(|error| task_join_error("MOSS checkpoint verification", error))?
}

/// Consume training events from the blocking thread: stream staged progress, poll
/// cancel ~every 2s (draining after a cancel so the blocking sender never blocks),
/// and on the final `Done` event report completion with the result the UI shows.
/// Mirrors `image_jobs::consume_gen_events`.
///
/// Lane-specific training event handling on the shared stream supervisor. Preview persistence,
/// checkpoint verification, non-terminal cancellation and durable Iris exports stay here.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn consume_training_events(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &TrainingPlan,
    sample_config: TrainingConfig,
    backend: &str,
    total_steps: u32,
    mut resume_checkpoint_step: Option<u32>,
    mut rx: tokio::sync::mpsc::Receiver<TrainEvent>,
    cancel: CancelFlag,
    blocking: tokio::task::JoinHandle<WorkerResult<()>>,
    run_notes: JsonObject,
) -> WorkerResult<()> {
    let mut supervisor = StreamSupervisor::new(
        cancel.clone(),
        blocking,
        progress_report_interval(settings),
        None,
    );
    let mut canceled = false;
    let mut last_cancel_check = Instant::now();
    let mut checkpoints: Vec<Value> = Vec::new();
    // A trainer that honours a cancel by finishing durably (Iris: a cancel after the first optimizer
    // step publishes the checkpoint AND the export, then returns `Ok`) still reports `Done` after the
    // cancel was requested. Keep that output so the terminal `Canceled` carries — and the API
    // registers — what the trainer published, instead of dropping it with the drained events.
    let mut canceled_output: Option<TrainingOutput> = None;
    let mut reported_resume_step: Option<u32> = None;

    // sc-5637 — preview-sample plumbing, now owned by `SamplePersister` (sc-8921): the resolved sample
    // config + destination paths + the accumulated cumulative/this-cadence record lists. The event
    // loop's `Sample` arm delegates to `samples.persist(...)` and the `Done` arm reads
    // `samples.all_samples` / `samples.cfg` for the final result fold.
    let mut samples = SamplePersister::new(settings, job, plan, sample_config);

    let handling: WorkerResult<()> = async {
        loop {
            let event = match supervisor.next(api, settings, &job.id, Some(&mut rx)).await? {
                StreamSignal::Event(event) => event,
                StreamSignal::Finished => break,
                StreamSignal::ProgressTick => continue,
                StreamSignal::CancelRequested => {
                    begin_training_cancel(api, &job.id, &cancel, backend).await;
                    canceled = true;
                    continue;
                }
            };
            if canceled {
                // Only Iris finishes a cancel durably; every other trainer's post-cancel `Ok`
                // (e.g. SDXL saving a partial adapter) stays a plain, result-less cancel (E8).
                if let TrainEvent::Done(output) = event {
                    if sceneworks_core::training::iris::is_iris_training_kernel(
                        &plan.target.kernel,
                    ) {
                        canceled_output = Some(output);
                    }
                }
                continue; // drain remaining events so the blocking sender never blocks.
            }
            match event {
                TrainEvent::Progress(progress) => {
                    // Poll cancel on the long training band only (cheap stages fly by). A process
                    // shutdown (sc-9618) short-circuits the throttle + API poll so a quit stops on the
                    // very next training step, not just at the heartbeat-tick gap above.
                    if matches!(progress, TrainingProgress::Training { .. })
                        && (crate::progress::shutdown_requested()
                            || shutdown_requested()
                            || (last_cancel_check.elapsed() >= Duration::from_secs(2) && {
                                last_cancel_check = Instant::now();
                                cancel_requested_peek(api, &job.id).await
                            }))
                    {
                        supervisor.request_cancel();
                        begin_training_cancel(api, &job.id, &cancel, backend).await;
                        canceled = true;
                        continue;
                    }
                    if let TrainingProgress::Checkpoint { step } = progress {
                        checkpoints.push(json!({ "step": step }));
                        // An Iris checkpoint is not a generic resume bundle: the run resumes from
                        // the Training Studio (`resumeFromJobId`), so the Queue's retry-resume
                        // (sc-25785) is never offered for it.
                        if plan.target.kernel == "moss_image_lora" {
                            resume_checkpoint_step = verified_moss_resume_step(settings, plan).await?;
                            if resume_checkpoint_step.is_none() {
                                return Err(WorkerError::InvalidPayload(
                                    "MOSS reported a checkpoint without a verified recovery bundle.".to_owned(),
                                ));
                            }
                        } else if !sceneworks_core::training::iris::is_iris_training_kernel(
                            &plan.target.kernel,
                        ) {
                            resume_checkpoint_step = Some(step);
                        }
                    }
                    // sc-5637 — a preview sample: persist it + stream the updated cumulative/this-cadence
                    // lists so Training Studio shows it live. Handled here (not in `map_training_progress`)
                    // because it writes a file + carries a result payload; delegated to `SamplePersister`
                    // (sc-8921). Best-effort: a write failure logs and is skipped, never failing the run.
                    if let TrainingProgress::Sample {
                        step,
                        index,
                        total,
                        prompt,
                        image,
                    } = progress
                    {
                        samples
                            .persist(
                                api,
                                job,
                                backend,
                                total_steps,
                                step,
                                index,
                                total,
                                prompt,
                                image,
                            )
                            .await?;
                        continue;
                    }
                    let (status, stage, fraction, message) =
                        map_training_progress(progress, total_steps);
                    // sc-25785: record the latest resume checkpoint whenever it changes, so a run
                    // that stops by ANY path — cancel, failure, or a crash the API later marks
                    // interrupted — still offers Resume. The jobs store carries it forward.
                    let result = (resume_checkpoint_step != reported_resume_step).then(|| {
                        reported_resume_step = resume_checkpoint_step;
                        let mut result = JsonObject::new();
                        result.insert(
                            "resumeCheckpointStep".to_owned(),
                            json!(resume_checkpoint_step),
                        );
                        result
                    });
                    update_job(
                        api,
                        &job.id,
                        training_progress(status, stage, fraction, &message, result, backend),
                    )
                    .await?;
                    // The shared supervisor heartbeats on its independent 5–15 s interval. Posting
                    // progress does not refresh last_seen; a heartbeat per event would double API
                    // round-trips and throttle stepping to API latency (sc-8917, F-115).
                }
                TrainEvent::Done(output) => {
                    let mut result = training_result(
                        plan,
                        &output,
                        &checkpoints,
                        &samples.all_samples,
                        &samples.cfg.sample_prompts,
                        samples.cfg.sample_steps,
                        samples.cfg.sample_guidance_scale,
                        backend,
                    )?;
                    result.extend(run_notes.clone());
                    if plan.target.kernel == "moss_image_lora" {
                        result.insert(
                            "resumeCheckpointStep".to_owned(),
                            json!(verified_moss_resume_step(settings, plan).await?),
                        );
                    }
                    let artifact = match &plan.target.output_kind {
                        sceneworks_core::training::TrainingOutputKind::BaseCheckpoint => {
                            "Full base checkpoint"
                        }
                        sceneworks_core::training::TrainingOutputKind::ControlBranch => {
                            "Control branch"
                        }
                        _ => "Trained adapter",
                    };
                    update_job(
                        api,
                        &job.id,
                        training_progress(
                            JobStatus::Completed,
                            ProgressStage::Completed,
                            1.0,
                            &format!("{artifact} saved as {}.", plan.output.file_name),
                            Some(result),
                            backend,
                        ),
                    )
                    .await?;
                }
            }
        }
        Ok(())
    }
    .await;
    let (_, task_result) = supervisor.finish_stream(handling, &mut rx).await?;
    let task_result = task_result.map_err(|error| task_join_error("training task join", error))?;
    // A poisoned process outranks the user's cancel: a cancel-shaped terminal would skip the
    // quarantine, terminal persistence and recycle `handle_job_failure` gives `ProcessPoisoned`,
    // leaving the worker free to claim another GPU job on poisoned state.
    if matches!(task_result, Err(WorkerError::ProcessPoisoned(_))) {
        return task_result;
    }
    if canceled {
        // Training has actually stopped now, so post the TERMINAL Canceled here (not at the
        // earlier cancel poll, which only tripped the flag + showed "Cancelling…"). This terminal
        // write is what frees the worker row (`jobs_store::update_job_progress`), so it lands as
        // the worker returns to its claim loop — the next queued job waits only until the GPU is
        // genuinely free (sc-5516; mirrors the image path sc-5515).
        // A cancel the trainer honoured BEFORE its first optimizer step publishes nothing (the
        // engine returns its typed cancellation). One honoured after it may have published a
        // durable checkpoint + an export (Iris); report it as such so the API registers the export
        // (`trainedArtifactExported`) and the run stays resumable from the checkpoint.
        let (message, result) = match canceled_output.filter(|_| task_result.is_ok()) {
            Some(output) => {
                let mut result = training_result(
                    plan,
                    &output,
                    &checkpoints,
                    &samples.all_samples,
                    &samples.cfg.sample_prompts,
                    samples.cfg.sample_steps,
                    samples.cfg.sample_guidance_scale,
                    backend,
                )?;
                result.extend(run_notes);
                result.insert("trainedArtifactExported".to_owned(), Value::Bool(true));
                (
                    format!(
                        "Training canceled by user at step {}; the checkpoint and the export \
                         were saved.",
                        output.steps
                    ),
                    Some(result),
                )
            }
            None => {
                let result = if plan.target.kernel == "moss_image_lora" {
                    let mut result = JsonObject::new();
                    result.insert(
                        "resumeCheckpointStep".to_owned(),
                        json!(verified_moss_resume_step(settings, plan).await?),
                    );
                    Some(result)
                } else {
                    None
                };
                ("LoRA training canceled by user.".to_owned(), result)
            }
        };
        update_job(
            api,
            &job.id,
            training_progress(
                JobStatus::Canceled,
                ProgressStage::Canceled,
                1.0,
                &message,
                result,
                backend,
            ),
        )
        .await?;
        return Err(WorkerError::Canceled(message));
    }
    task_result
}

/// Map an engine [`TrainingProgress`] event onto a job `(status, stage, fraction,
/// message)`. The fractions follow the kernel's bands (prepare 0–.08, load .08–.18,
/// cache .18–.32, train/checkpoint .32–.92, save .92–1.0) so the UI's existing
/// `caching_latents`/`training`/`checkpointing`/`saving` stages light up unchanged.
#[cfg(native_lane)]
pub(crate) fn map_training_progress(
    progress: TrainingProgress,
    total_steps: u32,
) -> (JobStatus, ProgressStage, f64, String) {
    match progress {
        TrainingProgress::Preparing => (
            JobStatus::Running,
            ProgressStage::Preparing,
            0.06,
            "Preparing dataset.".to_owned(),
        ),
        TrainingProgress::LoadingModel => (
            JobStatus::Running,
            ProgressStage::LoadingModel,
            0.12,
            crate::load_progress::PREPARING_MODEL.to_owned(),
        ),
        TrainingProgress::Caching { current, total } => {
            let span = if total == 0 {
                0.0
            } else {
                0.14 * (current as f64 / total as f64)
            };
            (
                JobStatus::Running,
                ProgressStage::CachingLatents,
                0.18 + span,
                format!("Caching training data ({current}/{total})."),
            )
        }
        TrainingProgress::Training { step, total, loss } => (
            JobStatus::Running,
            ProgressStage::Training,
            train_fraction(step, total),
            format!("Training step {step} of {total} (loss {loss:.4})."),
        ),
        TrainingProgress::Checkpoint { step } => (
            JobStatus::Running,
            ProgressStage::Checkpointing,
            train_fraction(step, total_steps.max(step)),
            format!("Saved checkpoint at step {step}."),
        ),
        // sc-5637 — Sample events are intercepted in `consume_training_events` (they write a project
        // asset + stream the sample list) and never reach this mapper; the arm exists only to keep the
        // match exhaustive against the additive contract variant.
        TrainingProgress::Sample { .. } => {
            unreachable!("TrainingProgress::Sample is handled before map_training_progress")
        }
        TrainingProgress::Saving => (
            JobStatus::Running,
            ProgressStage::Saving,
            0.94,
            "Saving adapter.".to_owned(),
        ),
    }
}

/// Scale a training micro-step into the 0.32–0.92 training band.
#[cfg(native_lane)]
fn train_fraction(step: u32, total: u32) -> f64 {
    if total == 0 {
        return 0.32;
    }
    0.32 + 0.60 * (step as f64 / total as f64).clamp(0.0, 1.0)
}

/// Build the completion `result` the Training Studio reads (keys mirror the Python
/// trainer's `_result`). LoRA registration is driven by the staged `manifestEntry` +
/// the on-disk adapter (apps/rust-api `register_trained_lora`), not this result, so
/// this is informational/UI metadata.
/// Build the `result` payload carrying the accumulated preview samples (sc-5637). Streamed on each
/// rendered preview and folded into the final completion result, in the exact shape the Training
/// Studio reads: `trainingSamples` (cumulative), `latestTrainingSamples` (this cadence),
/// `samplePrompts` (for labels), and `sampleSettings` (steps + guidance + source). Mirrors the
/// Python trainer's `_result` sample keys.
#[cfg(native_lane)]
fn training_samples_result(
    all_samples: &[Value],
    latest_samples: &[Value],
    sample_prompts: &[String],
    sample_steps: u32,
    sample_guidance_scale: f32,
) -> JsonObject {
    let mut result = JsonObject::new();
    result.insert("trainingSamples".to_owned(), json!(all_samples));
    result.insert("latestTrainingSamples".to_owned(), json!(latest_samples));
    result.insert("samplePrompts".to_owned(), json!(sample_prompts));
    result.insert(
        "sampleSettings".to_owned(),
        json!({
            "numInferenceSteps": sample_steps,
            "guidanceScale": sample_guidance_scale,
            "sampleSource": "live_adapter",
        }),
    );
    result
}

/// Persist one preview sample (sc-5637) as a PNG project asset and return the record the Training
/// Studio renders. The on-disk layout mirrors the Python trainer:
/// `<sample_root>/step-NNNNNN/<stem>-stepNNNNNN-<index>.png`, where `sample_root` is
/// [`resolve_sample_root`]'s pick — `<output_dir>/samples` for a project-scope run, or
/// `<project>/training/samples/<lora_id>` for a global-scope one whose output dir sits outside the
/// project tree. `relativePath` is project-root-relative (the UI resolves it as
/// `/api/v1/projects/<id>/files/<relativePath>`); it is omitted when the project root is unknown (the
/// absolute `path` is still recorded for debugging). PNG encoding + the atomic temp-then-rename
/// mirror `image_jobs::write_image_asset`.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
fn write_training_sample(
    sample_root: Option<&Path>,
    project_root: Option<&Path>,
    stem: &str,
    step: u32,
    index: u32,
    prompt: &str,
    image: gen_core::Image,
    sample_steps: u32,
    sample_guidance_scale: f32,
) -> WorkerResult<JsonObject> {
    let sample_root = sample_root.ok_or_else(|| {
        WorkerError::Engine("training preview: sample directory is unavailable".to_owned())
    })?;
    let dir = sample_root.join(format!("step-{step:06}"));
    std::fs::create_dir_all(&dir)?;
    let filename = format!("{stem}-step{step:06}-{index}.png");
    let path = dir.join(&filename);
    // Take `image` by value (sc-8909 / F-107) — the caller no longer needs the buffer, so the full
    // RGB `pixels.clone()` is dropped and the raw buffer is moved straight into the encoder.
    let rgb =
        image::RgbImage::from_raw(image.width, image.height, image.pixels).ok_or_else(|| {
            WorkerError::Engine("training preview: image buffer size mismatch".into())
        })?;
    let temp_path = path.with_extension("tmp.png");
    rgb.save_with_format(&temp_path, image::ImageFormat::Png)
        .map_err(|error| WorkerError::Io(std::io::Error::other(error)))?;
    std::fs::rename(&temp_path, &path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp_path);
    })?;

    let mut record = JsonObject::new();
    record.insert("step".to_owned(), json!(step));
    record.insert("prompt".to_owned(), json!(prompt));
    record.insert("path".to_owned(), json!(path.display().to_string()));
    if let Some(relative) = project_root.and_then(|root| path.strip_prefix(root).ok()) {
        record.insert(
            "relativePath".to_owned(),
            json!(relative.to_string_lossy().replace('\\', "/")),
        );
    }
    record.insert("sampleSource".to_owned(), json!("live_adapter"));
    record.insert("numInferenceSteps".to_owned(), json!(sample_steps));
    record.insert("guidanceScale".to_owned(), json!(sample_guidance_scale));
    record.insert("createdAt".to_owned(), json!(now_rfc3339()));
    Ok(record)
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
fn training_result(
    plan: &TrainingPlan,
    output: &TrainingOutput,
    checkpoints: &[Value],
    all_samples: &[Value],
    sample_prompts: &[String],
    sample_steps: u32,
    sample_guidance_scale: f32,
    backend: &str,
) -> WorkerResult<JsonObject> {
    let options = sceneworks_core::resolved_options::TrainingExecutionOptions::for_config(
        &plan.config,
        &plan.target.kernel,
        &plan.target.base_model,
    )
    .map_err(WorkerError::InvalidPayload)?;
    let mut result = JsonObject::new();
    result.insert("mode".to_owned(), json!("train"));
    result.insert("kernel".to_owned(), json!(plan.target.kernel));
    result.insert("outputKind".to_owned(), json!(plan.target.output_kind));
    result.insert("networkType".to_owned(), json!(options.common.network_type));
    result.insert("loraId".to_owned(), json!(plan.output.lora_id));
    result.insert("outputId".to_owned(), json!(plan.output.lora_id));
    result.insert("outputDir".to_owned(), json!(plan.output.output_dir));
    result.insert("fileName".to_owned(), json!(plan.output.file_name));
    result.insert(
        "outputPath".to_owned(),
        json!(output.adapter_path.display().to_string()),
    );
    result.insert("format".to_owned(), json!(plan.output.format));
    result.insert("datasetId".to_owned(), json!(plan.dataset.dataset_id));
    result.insert(
        "datasetVersion".to_owned(),
        json!(plan.dataset.dataset_version),
    );
    result.insert(
        "datasetItemCount".to_owned(),
        json!(plan.dataset.items.len()),
    );
    result.insert("targetId".to_owned(), json!(plan.target.target_id));
    result.insert("baseModel".to_owned(), json!(plan.target.base_model));
    result.insert("steps".to_owned(), json!(plan.config.steps));
    result.insert("stepsCompleted".to_owned(), json!(output.steps));
    result.insert("finalLoss".to_owned(), json!(output.final_loss));
    result.insert("checkpoints".to_owned(), json!(checkpoints));
    result.insert("rank".to_owned(), json!(plan.config.rank));
    result.insert("alpha".to_owned(), json!(plan.config.alpha));
    result.insert("resolution".to_owned(), json!(plan.config.resolution));
    // Keep the validated wire form and row order in provenance: legacy squares train every
    // item at every row, whereas MOSS rectangles assign each item to one geometry.
    if let Some(buckets) = &options.buckets {
        let rows = match buckets {
            ResolutionBucketConfig::Legacy(buckets) => buckets
                .iter()
                .map(|bucket| json!({ "resolution": bucket.resolution, "repeats": bucket.repeats }))
                .collect::<Vec<_>>(),
            ResolutionBucketConfig::AspectRatio(buckets) => buckets
                .iter()
                .map(|bucket| json!({ "width": bucket.width, "height": bucket.height, "repeats": bucket.repeats }))
                .collect::<Vec<_>>(),
        };
        result.insert(RESOLUTION_BUCKETS_KEY.to_owned(), json!(rows));
    }
    result.insert("triggerWords".to_owned(), json!(plan.output.trigger_words));
    result.insert("planVersion".to_owned(), json!(plan.plan_version));
    // Record the REAL backend that ran the training (mlx on macOS, candle off-Mac, cpu fallback),
    // not a hardcoded "mlx" — off-Mac candle runs otherwise stamped the wrong provenance (sc-8916,
    // F-114).
    result.insert("backend".to_owned(), json!(backend));
    // sc-5637 — fold the preview samples into the final result so they persist on the completed job
    // (the streamed updates are transient). `latestTrainingSamples` is left empty on completion (the
    // UI unions `trainingSamples` + `latestTrainingSamples`, so the cumulative list is sufficient).
    for (key, value) in training_samples_result(
        all_samples,
        &[],
        sample_prompts,
        sample_steps,
        sample_guidance_scale,
    ) {
        result.insert(key, value);
    }
    Ok(result)
}

/// With no native trainer backend linked (not macOS/mlx-gen, and `backend-candle` off) the
/// `lora_train_execute` capability is never advertised, so a real run can never be claimed here.
/// Fail loudly if one is. Off-Mac with `backend-candle` the real `run_training_execution` above is
/// compiled instead (sc-7817).
#[cfg(not(native_lane))]
async fn run_training_execution_with_admission(
    _api: &ApiClient,
    _settings: &Settings,
    _job: &JobSnapshot,
    _plan: &TrainingPlan,
    _admission: crate::admission::training::TrainingExecutionAdmission,
) -> WorkerResult<()> {
    Err(WorkerError::InvalidPayload(
        "Native LoRA training requires the macOS MLX engine or a `backend-candle` build; this \
         worker has neither linked and cannot execute it."
            .to_owned(),
    ))
}

// Direct unit fixtures still exercise the plan-shaped entrypoints. Production binds the
// owner-issued options once in preflight and calls the resolved variants above.
#[cfg(test)]
fn test_plan_options(
    plan: &TrainingPlan,
) -> WorkerResult<sceneworks_core::resolved_options::TrainingExecutionOptions> {
    sceneworks_core::resolved_options::TrainingExecutionOptions::for_config(
        &plan.config,
        &plan.target.kernel,
        &plan.target.base_model,
    )
    .map_err(WorkerError::InvalidPayload)
}

#[cfg(all(test, native_lane))]
fn apply_depth_anchoring(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
) -> WorkerResult<()> {
    apply_depth_anchoring_resolved(settings, plan, config, &test_plan_options(plan)?)
}

#[cfg(all(test, native_lane))]
fn apply_body_losses(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
) -> WorkerResult<()> {
    apply_body_losses_resolved(settings, plan, config, &test_plan_options(plan)?)
}

#[cfg(all(test, native_lane))]
fn apply_training_adapter(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
) -> WorkerResult<()> {
    apply_training_adapter_resolved(settings, config, &test_plan_options(plan)?)
}

#[cfg(all(test, native_lane))]
fn apply_face_losses(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
) -> WorkerResult<()> {
    apply_face_losses_resolved(settings, plan, config, &test_plan_options(plan)?)
}

#[cfg(all(test, native_lane))]
fn apply_latent_perceptual(
    settings: &Settings,
    plan: &TrainingPlan,
    config: &mut TrainingConfig,
) -> WorkerResult<()> {
    apply_latent_perceptual_resolved(settings, plan, config, &test_plan_options(plan)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(native_lane)]
    #[test]
    fn strict_training_readers_refuse_malformed_and_overflow_without_coercion() {
        for value in [
            json!(true),
            json!(null),
            json!(-1),
            json!(1.5),
            json!(2.0),
            json!(u64::MAX),
            json!("4294967296"),
            json!("1.5"),
        ] {
            let advanced = JsonObject::from_iter([("key".into(), value)]);
            assert!(preflight_u32(&advanced, "key", 7).is_err());
        }
        for value in [
            json!(false),
            json!(null),
            json!(2147483648_i64),
            json!(-2147483649_i64),
            json!(2.5),
        ] {
            let advanced = JsonObject::from_iter([("key".into(), value)]);
            assert!(preflight_i32(&advanced, "key", -1).is_err());
        }
        for value in [
            json!(true),
            json!(null),
            json!("NaN"),
            json!("inf"),
            json!(1e100),
            json!(1e-100),
            json!("not-a-number"),
        ] {
            let advanced = JsonObject::from_iter([("key".into(), value)]);
            assert!(preflight_f32(&advanced, "key", 7.0).is_err());
        }
        let advanced = json!({"count":" 4294967295 ","signed":" -2147483648 ","fraction":" 0.125 ","flag":" TRUE ","name":" value "}).as_object().unwrap().clone();
        assert_eq!(preflight_u32(&advanced, "count", 7).unwrap(), u32::MAX);
        assert_eq!(preflight_i32(&advanced, "signed", 7).unwrap(), i32::MIN);
        assert_eq!(preflight_f32(&advanced, "fraction", 7.0).unwrap(), 0.125);
        assert!(preflight_bool(&advanced, "flag", false).unwrap());
        assert_eq!(
            preflight_string(&advanced, "name", "default").unwrap(),
            "value"
        );
        assert_eq!(preflight_u32(&advanced, "absent", 7).unwrap(), 7);
        assert_eq!(
            preflight_string(&advanced, "absent", "default").unwrap(),
            "default"
        );
        assert!(preflight_string(&advanced, "count", "default").is_ok());
        assert!(preflight_bool(&advanced, "count", false).is_err());
    }

    #[cfg(native_lane)]
    #[test]
    fn strict_training_mapper_uses_preflight_types_and_preserves_valid_fractions() {
        let mut config = sceneworks_core::training::flux3::target(false).defaults;
        config.advanced.clear();
        config.alpha = serde_json::Number::from_f64(0.5).unwrap();
        config.seed = 9_007_199_254_740_993;
        config
            .advanced
            .insert("sampleGuidanceScale".into(), json!(0.125));
        config.advanced.insert("weightDecay".into(), json!(0.03125));
        config.advanced.insert("sampleSteps".into(), json!(" 20 "));
        let mapped = map_training_config(&config).unwrap();
        assert_eq!(mapped.sample_guidance_scale, 0.125);
        assert_eq!(mapped.weight_decay, 0.03125);
        assert_eq!(mapped.sample_steps, 20);
        assert_eq!(mapped.alpha, 0.5);
        assert_eq!(mapped.seed, 9_007_199_254_740_993);
        for (key, value) in [
            ("sampleSteps", json!(4294967296_u64)),
            ("weightDecay", json!(false)),
            ("networkType", json!(7)),
            ("resume", json!("yes")),
            ("decomposeFactor", json!(2147483648_i64)),
        ] {
            let mut invalid = config.clone();
            invalid.advanced.insert(key.into(), value);
            assert!(map_training_config(&invalid).is_err(), "{key}");
        }
        for key in [
            WEIGHT_NOISE_SIGMA_KEY,
            GRADIENT_NOISE_ETA_KEY,
            GRADIENT_NOISE_GAMMA_KEY,
        ] {
            config.advanced.insert(key.into(), Value::Null);
        }
        assert!(
            map_training_config(&config).is_ok(),
            "technique nulls retain absence semantics"
        );
    }

    #[test]
    fn moss_field_shapes_worker_and_submission_have_identical_refusals() {
        let targets = sceneworks_core::training::builtin_training_targets();
        let targets: Vec<_> = targets
            .targets
            .iter()
            .filter(|t| t.kernel == "moss_image_lora")
            .collect();
        assert_eq!(targets.len(), 2, "both MOSS checkpoints must be covered");
        let native_runtime = cfg!(native_lane);
        for target in targets {
            let engine_id = engine_trainer_id_for(&target.kernel, &target.base_model).unwrap();
            assert_eq!(
                crate::inference_runtime::trainer_descriptor(engine_id).is_some(),
                native_runtime,
                "MOSS registration must match this runtime's backend availability"
            );
            let unavailable =
                format!("Native trainer '{engine_id}' is not registered in this worker runtime.");
            let assert_worker_acceptance = |plan: &TrainingPlan| {
                let worker = validate_training_target_config(plan);
                if native_runtime {
                    assert_eq!(worker.unwrap(), engine_id);
                } else {
                    assert!(
                        matches!(worker, Err(WorkerError::InvalidPayload(message)) if message == unavailable)
                    );
                }
            };
            for network in ["lora", "lokr"] {
                let mut value = plan_json(
                    Path::new("/unused-moss-shape-test"),
                    &target.kernel,
                    &target.base_model,
                    network,
                    &[],
                );
                value["config"] = serde_json::to_value(&target.defaults).unwrap();
                value["config"]["advanced"]["networkType"] = json!(network);
                let plan = parse(value.clone());
                sceneworks_core::training::validate_training_config_for_target(
                    target,
                    &plan.config,
                )
                .unwrap();
                sceneworks_core::training::validate_moss_training_field_shapes(
                    &plan.config.advanced,
                )
                .unwrap();
                assert_worker_acceptance(&plan);
                for (field, invalid, early_worker_refusal) in [
                    ("cacheLatents", json!("false"), None),
                    (
                        "cacheTextEmbeddings",
                        json!(0),
                        Some("Training config field 'cacheTextEmbeddings' must be a boolean."),
                    ),
                    ("loraTargetModules", json!([7]), None),
                    ("modelOptions", json!({"vae_posterior":"sample"}), None),
                    ("decomposeFactor", json!(0), None),
                ] {
                    let mut refused = value.clone();
                    refused["config"]["advanced"][field] = invalid;
                    let plan = parse(refused);
                    let submission =
                        sceneworks_core::training::validate_training_config_for_target(
                            target,
                            &plan.config,
                        )
                        .unwrap_err();
                    let shape = sceneworks_core::training::validate_moss_training_field_shapes(
                        &plan.config.advanced,
                    )
                    .unwrap_err();
                    assert_eq!(shape.to_string(), submission.to_string(), "{field}");
                    let worker = validate_training_target_config(&plan).unwrap_err();
                    // Generic type and MOSS field-shape refusals both precede registration.
                    // Neither-backend builds must preserve the same field refusal.
                    let expected = early_worker_refusal.unwrap_or(field);
                    assert!(
                        matches!(&worker, WorkerError::InvalidPayload(message) if
                            message.contains(expected)),
                        "{field}: worker={worker:?}, expected={expected}"
                    );
                }
                // Omission and empty/native-valid bags retain the same defaults, with no IO/load.
                for key in [
                    "cacheLatents",
                    "cacheTextEmbeddings",
                    "loraTargetModules",
                    "decomposeFactor",
                    "modelOptions",
                ] {
                    value["config"]["advanced"]
                        .as_object_mut()
                        .unwrap()
                        .remove(key);
                }
                for options in [
                    None,
                    Some(json!({})),
                    Some(json!({"vae_posterior":"posterior_mean_v1"})),
                ] {
                    if let Some(options) = options {
                        value["config"]["advanced"]["modelOptions"] = options;
                    }
                    let plan = parse(value.clone());
                    sceneworks_core::training::validate_training_config_for_target(
                        target,
                        &plan.config,
                    )
                    .unwrap();
                    sceneworks_core::training::validate_moss_training_field_shapes(
                        &plan.config.advanced,
                    )
                    .unwrap();
                    assert_worker_acceptance(&plan);
                }
            }
        }
    }

    // Every test that mutates the process-global `HF_HUB_CACHE` goes through the crate-wide env
    // seam. This module used to own a module-level mutex, on the reasoning that per-function
    // `static`s are distinct locks that do not serialize against each other (the intermittent "must
    // be inside an app-managed directory" flake on the macOS nax-worker lane). That reasoning was
    // right and simply did not go far enough: the whole crate's tests share ONE process, so a
    // per-MODULE lock is distinct from `video_jobs`' and `image_jobs`' in exactly the same way, and
    // those modules write `HF_HUB_CACHE` too (sc-12380).
    use crate::test_env::EnvVars;

    #[cfg(native_lane)]
    #[test]
    fn training_releases_resident_inference_engines_before_measuring_its_budget() {
        let _env = EnvVars::set(&[]);
        let weights = tempfile::tempdir().unwrap();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            for generator in [true, false] {
                if generator {
                    crate::generator_cache::load_stub_into_global_cache(weights.path())
                        .await
                        .unwrap();
                    assert!(crate::generator_cache::global_generator_resident()
                        .await
                        .is_some());
                } else {
                    crate::transform_cache::load_stub_into_global_cache(weights.path())
                        .await
                        .unwrap();
                    assert!(crate::transform_cache::global_transform_resident().await);
                }
                evict_training_resident_engines("moss-training-budget")
                    .await
                    .unwrap();
                assert!(crate::generator_cache::global_generator_resident()
                    .await
                    .is_none());
                assert!(!crate::transform_cache::global_transform_resident().await);
            }
            evict_training_resident_engines("empty-training-cache")
                .await
                .unwrap();
        });
    }

    /// A lazily loaded base can fail from `validate`: those load-class errors are `Engine`, while
    /// the plan-refusal variants stay `InvalidPayload`. Mutation: map `Backend | MissingTensor |
    /// Io` back to `InvalidPayload` (the pre-lazy mapping) ⇒ the first loop fails.
    #[cfg(native_lane)]
    #[test]
    fn trainer_validate_error_maps_load_failures_to_engine() {
        let load_failures = [
            gen_core::Error::backend(std::io::Error::other("metal device lost")),
            gen_core::Error::MissingTensor("transformer.blocks.0.attn.q.weight".to_owned()),
            gen_core::Error::Io(std::io::Error::other("no such file")),
        ];
        for error in load_failures {
            let mapped = trainer_validate_error("z_image_turbo", error);
            assert!(
                matches!(&mapped, WorkerError::Engine(message) if message.contains("trainer load failed")),
                "{mapped:?}"
            );
        }
        let refusals = [
            gen_core::Error::Unsupported("weight noise".to_owned()),
            gen_core::Error::Msg("lora_rank must be at least 1".to_owned()),
            gen_core::Error::GeometryRefused {
                reason: "too large".to_owned(),
                requested_width: 4096,
                requested_height: 4096,
                alternative: None,
            },
        ];
        for error in refusals {
            let mapped = trainer_validate_error("z_image_turbo", error);
            assert!(
                matches!(&mapped, WorkerError::InvalidPayload(message) if message.contains("rejected the plan")),
                "{mapped:?}"
            );
        }
    }

    /// sc-9989/sc-13870: only LTX-2.3 gets a trainer `LoadSpec::text_encoder` override, on both
    /// native backends, and only from the
    /// complete bundled sibling `gemma/` (the self-contained turnkey install). Every other family's
    /// TE lives inside the weights dir → `None`. A complete operator `$LTX_GEMMA_DIR` override wins
    /// and is threaded onto the spec by the shared resolver.
    #[cfg(native_lane)]
    #[test]
    fn training_text_encoder_gates_on_engine_and_bundle() {
        let root_guard = tempfile::Builder::new()
            .prefix("sw_ltx_train_te_")
            .tempdir()
            .expect("temp dir");
        let root = root_guard.path();
        let hub = root.join("hub");
        let unset_override = root.join("no-operator-override");
        let _env = crate::test_env::EnvVars::set(&[
            ("HF_HUB_CACHE", hub.to_str().unwrap()),
            ("LTX_GEMMA_DIR", unset_override.to_str().unwrap()),
        ]);
        let (tier, gemma) = (root.join("q4"), root.join("gemma"));
        std::fs::create_dir_all(&tier).unwrap();
        std::fs::create_dir_all(&gemma).unwrap();
        std::fs::write(
            gemma.join("config.json"),
            br#"{"model_type":"gemma3_text"}"#,
        )
        .unwrap();
        std::fs::write(gemma.join("tokenizer.json"), br#"{"model":{"type":"BPE"}}"#).unwrap();
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend_from_slice(header);
        weights.push(0);
        std::fs::write(gemma.join("model.safetensors"), weights).unwrap();

        // Non-LTX engines never resolve an external TE (theirs lives inside the weights dir).
        assert!(training_text_encoder("kolors", &tier, None).is_none());
        assert!(training_text_encoder("sdxl", &tier, None).is_none());

        // An incomplete operator override still lets the complete bundled sibling win.
        let te = training_text_encoder("ltx_2_3", &tier, None);
        assert!(
            matches!(&te, Some(WeightsSource::Dir(path)) if *path == gemma),
            "expected the bundled gemma sibling to be threaded onto the trainer LoadSpec"
        );

        // LTX with no `gemma/` sibling → `None` (the required-slot error remains actionable).
        let bare = root.join("no_sibling").join("q4");
        std::fs::create_dir_all(&bare).unwrap();
        assert!(training_text_encoder("ltx_2_3", &bare, None).is_none());
        assert!(training_text_encoder("ltx_2_5", &tier, None).is_none());

        // An installed Candle tier has no sibling encoder. Resolve it from the older Gemma-only
        // catalog snapshot through the same training LoadSpec input used by real jobs.
        let older = hub
            .join("models--SceneWorks--ltx-2.3-mlx")
            .join("snapshots")
            .join("254989c3ca7ee691187647f350b112c0c448789d");
        std::fs::create_dir_all(&older).unwrap();
        let encoder = older.join("gemma");
        std::fs::rename(&gemma, &encoder).unwrap();
        assert!(
            matches!(training_text_encoder("ltx_2_3", &bare, Some(root)), Some(WeightsSource::Dir(path)) if path == encoder),
        );
    }

    /// sc-22738: a released snapshot ownership lock must be free IMMEDIATELY, even while a
    /// descriptor this process handed to a child still references the same open file description.
    /// `flock(2)` locks live on the open file description, so a close-only release only takes
    /// effect once every such reference is gone — and training forks trainers and converters
    /// constantly, which would make reclamation read a finished set as still owned and leave it on
    /// disk.
    #[test]
    fn a_released_ownership_lock_is_free_even_while_an_inherited_descriptor_survives() {
        use fs2::FileExt as _;

        let data_dir = tempfile::tempdir().expect("data tempdir");
        let settings = test_settings(data_dir.path());
        let (directory, ownership_lock) =
            create_prepared_bundle_directory(&settings).expect("create snapshot set");
        let lock_path = directory.path().join(PREPARED_BUNDLE_OWNER_LOCK);

        let inherited = ownership_lock
            .inherited_descriptor()
            .expect("descriptor duplicates");
        drop(ownership_lock);

        let probe = owner_only_lock_file(&lock_path).expect("probe opens lock file");
        assert!(
            probe.try_lock_exclusive().is_ok(),
            "an ownership lock released by its owner must not stay held by an inherited descriptor"
        );
        drop(inherited);
    }

    pub(super) fn test_settings(data_dir: &Path) -> Settings {
        Settings {
            api_url: "http://127.0.0.1".to_owned(),
            config_dir: data_dir.join("config"),
            worker_id: "test-worker".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            huggingface_base_url: DEFAULT_HUGGINGFACE_BASE_URL.to_owned(),
            max_lora_url_bytes: DEFAULT_MAX_LORA_URL_BYTES,
            max_model_url_bytes: DEFAULT_MAX_MODEL_URL_BYTES,
            backend_mlx_enabled: true,
            ..crate::Settings::for_test(data_dir.to_path_buf())
        }
    }

    #[test]
    fn ltx_prepared_bundle_path_is_resolved_under_the_dataset_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let dataset_root = data_dir.join("datasets").join("ds-1");
        let prepared_dir = dataset_root.join("prepared");
        std::fs::create_dir_all(&prepared_dir).expect("create prepared dir");
        let bundle = prepared_dir.join("item-0001.safetensors");
        std::fs::write(&bundle, b"stub").expect("write prepared bundle");
        let mut options = ExtraFields::new();
        options.insert(
            "ltxPreparedBundlePath".to_owned(),
            json!("prepared/item-0001.safetensors"),
        );
        options.insert("ltxPreparedBundleSize".to_owned(), json!(4));
        options.insert(
            "ltxPreparedBundleSha256".to_owned(),
            json!(format!("{:x}", Sha256::digest(b"stub"))),
        );
        options.insert("workflowMetadata".to_owned(), json!({ "kind": "video" }));

        let mut prepared_inputs = PreparedTrainingInputs::default();
        let resolved = prepared_inputs
            .resolve_model_options(&settings, &dataset_root.display().to_string(), &options)
            .expect("resolve confined prepared bundle");
        let canonical_bundle = bundle.canonicalize().expect("canonical prepared bundle");
        let snapshot = PathBuf::from(
            resolved
                .get("ltxPreparedBundlePath")
                .and_then(Value::as_str)
                .expect("snapshot path"),
        );
        assert_ne!(
            snapshot, canonical_bundle,
            "the request must not retain the source path"
        );
        assert!(
            snapshot.starts_with(prepared_inputs.root_path().expect("snapshot root")),
            "snapshot must stay in the per-run private directory"
        );
        assert_eq!(std::fs::read(&snapshot).expect("read snapshot"), b"stub");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let snapshot_root = prepared_inputs.root_path().expect("snapshot root");
            let snapshot_parent = snapshot_root.parent().expect("snapshot parent");
            for (path, expected_mode) in [
                (snapshot_parent, 0o700),
                (snapshot_root, 0o700),
                (&snapshot, 0o600),
                (&snapshot_root.join(PREPARED_BUNDLE_OWNER_LOCK), 0o600),
            ] {
                let mode = std::fs::metadata(path)
                    .expect("snapshot permissions")
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, expected_mode, "{} must be owner-only", path.display());
            }
        }
        assert_eq!(
            resolved.get("workflowMetadata"),
            Some(&json!({ "kind": "video" })),
            "non-path metadata must be forwarded losslessly"
        );
        let snapshot_root = prepared_inputs
            .root_path()
            .expect("snapshot root")
            .to_owned();
        drop(resolved);
        prepared_inputs.close().expect("remove snapshot");
        assert!(
            !snapshot_root.exists(),
            "snapshot guard must clean on close"
        );

        std::fs::write(&bundle, b"evil").expect("same-size tamper prepared bundle");
        let error = PreparedTrainingInputs::default()
            .resolve_model_options(&settings, &dataset_root.display().to_string(), &options)
            .expect_err("tampered prepared bundle must be rejected");
        assert!(
            error.to_string().contains("integrity check"),
            "got: {error}"
        );
        let snapshot_parent = data_dir.join("cache").join("training-inputs");
        assert_eq!(
            std::fs::read_dir(&snapshot_parent)
                .expect("snapshot parent")
                .filter_map(Result::ok)
                .filter(|entry| {
                    entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(PREPARED_BUNDLE_DIRECTORY_PREFIX)
                })
                .count(),
            0,
            "a failed integrity check must drop its partial private snapshot"
        );
        std::fs::write(&bundle, b"stub").expect("restore prepared bundle");

        options.insert(
            "ltxPreparedBundlePath".to_owned(),
            json!("../../outside.safetensors"),
        );
        let error = PreparedTrainingInputs::default()
            .resolve_model_options(&settings, &dataset_root.display().to_string(), &options)
            .expect_err("prepared bundle traversal must be rejected");
        assert!(
            error
                .to_string()
                .contains("must be inside an app-managed directory"),
            "got: {error}"
        );
    }

    #[test]
    fn prepared_bundle_reclamation_skips_active_set_and_removes_lockable_crash_leftover() {
        let data_dir = tempfile::tempdir().expect("data tempdir");
        let settings = test_settings(data_dir.path());
        let (active_directory, active_lock) =
            create_prepared_bundle_directory(&settings).expect("create active snapshot set");
        let active_path = active_directory.path().to_owned();
        let parent = active_path.parent().expect("snapshot parent");

        let stale_path = parent.join(format!("{PREPARED_BUNDLE_DIRECTORY_PREFIX}stale"));
        std::fs::create_dir(&stale_path).expect("create stale snapshot set");
        enforce_owner_only_directory(&stale_path).expect("secure stale set");
        drop(
            owner_only_lock_file(&stale_path.join(PREPARED_BUNDLE_OWNER_LOCK))
                .expect("create stale owner lock"),
        );
        std::fs::write(stale_path.join("000000-dead.safetensors"), b"stale")
            .expect("write stale snapshot");

        let unrelated = parent.join("unrelated-cache-entry");
        std::fs::create_dir(&unrelated).expect("create unrelated cache entry");

        let (next_directory, next_lock) =
            create_prepared_bundle_directory(&settings).expect("create next snapshot set");
        assert!(active_path.is_dir(), "a contended active set must survive");
        assert!(
            !stale_path.exists(),
            "a prefix-matched set with an acquirable lock must be reclaimed"
        );
        assert!(
            unrelated.is_dir(),
            "reclamation must not touch non-prefix cache entries"
        );

        PreparedTrainingInputs {
            directory: Some(next_directory),
            ownership_lock: Some(next_lock),
            ..PreparedTrainingInputs::default()
        }
        .close()
        .expect("close next set");
        PreparedTrainingInputs {
            directory: Some(active_directory),
            ownership_lock: Some(active_lock),
            ..PreparedTrainingInputs::default()
        }
        .close()
        .expect("close active set");
    }

    #[test]
    fn prepared_bundle_error_cleanup_removes_set_and_preserves_primary_error() {
        let data_dir = tempfile::tempdir().expect("data tempdir");
        let settings = test_settings(data_dir.path());
        let (directory, ownership_lock) =
            create_prepared_bundle_directory(&settings).expect("create snapshot set");
        let path = directory.path().to_owned();
        let prepared_inputs = PreparedTrainingInputs {
            directory: Some(directory),
            ownership_lock: Some(ownership_lock),
            ..PreparedTrainingInputs::default()
        };
        let error = finish_prepared_input_operation::<()>(
            Err(WorkerError::Canceled("primary cancellation".to_owned())),
            prepared_inputs,
        )
        .expect_err("the primary operation must remain failed");
        assert!(
            !path.exists(),
            "the error path must explicitly remove its set"
        );
        assert!(
            matches!(error, WorkerError::Canceled(ref detail) if detail == "primary cancellation"),
            "successful cleanup must preserve the primary error unchanged: {error}"
        );

        let combined = training_error_with_prepared_cleanup(
            WorkerError::Canceled("primary cancellation".to_owned()),
            WorkerError::Io(std::io::Error::other("secondary cleanup failure")),
        );
        assert!(
            matches!(combined, WorkerError::Canceled(ref detail)
                if detail.contains("primary cancellation")
                    && detail.contains("secondary cleanup failure")),
            "cleanup detail must be surfaced without changing cancellation classification: {combined}"
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn prepared_bundle_snapshot_survives_same_size_source_swap_deduplicates_and_cleans() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let dataset_root = data_dir.join("datasets").join("ds-1");
        let prepared_dir = dataset_root.join("prepared");
        std::fs::create_dir_all(&prepared_dir).expect("create prepared dir");
        let bundle = prepared_dir.join("shared.safetensors");
        let replacement = prepared_dir.join("replacement.safetensors");
        let original = vec![0x5a; 128 * 1024];
        let swapped = vec![0xa5; original.len()];
        std::fs::write(&bundle, &original).expect("write original");
        std::fs::write(&replacement, &swapped).expect("stage same-size replacement");

        let mut options = ExtraFields::new();
        options.insert(
            "ltxPreparedBundlePath".to_owned(),
            json!("prepared/shared.safetensors"),
        );
        options.insert(
            "ltxPreparedBundleSize".to_owned(),
            json!(original.len() as u64),
        );
        options.insert(
            "ltxPreparedBundleSha256".to_owned(),
            json!(format!("{:x}", Sha256::digest(&original))),
        );

        let first_image = dataset_root.join("first.png");
        let second_image = dataset_root.join("second.png");
        std::fs::write(&first_image, b"png-1").expect("write first image");
        std::fs::write(&second_image, b"png-2").expect("write second image");
        let mut value = plan_json(
            &data_dir,
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[
                &first_image.display().to_string(),
                &second_image.display().to_string(),
            ],
        );
        for item in value["dataset"]["items"]
            .as_array_mut()
            .expect("plan items")
        {
            for (key, value) in &options {
                item[key] = value.clone();
            }
        }
        let plan = parse(value);

        let expected_source = bundle.canonicalize().expect("canonical source");
        let hook_source = expected_source.clone();
        let mut prepared_inputs = PreparedTrainingInputs::with_after_publish({
            let replacement = replacement.clone();
            move |source, snapshot| {
                assert_eq!(source, hook_source);
                assert!(
                    snapshot.is_file(),
                    "snapshot must be published before the hook"
                );
                std::fs::rename(&replacement, source)
            }
        });
        let request = training_request_from_plan(&settings, &plan, &mut prepared_inputs, false)
            .expect("map request through verified snapshot");
        assert!(
            request
                .items
                .iter()
                .all(|item| item.reference_image_paths.is_empty()),
            "captioned training plans must remain captioned under the M4 edit-pair contract"
        );
        assert_eq!(
            std::fs::read(&bundle).expect("read swapped source"),
            swapped,
            "the original pathname must now name the replacement bytes"
        );
        let first_path = PathBuf::from(
            request.items[0]
                .model_options
                .get("ltxPreparedBundlePath")
                .and_then(Value::as_str)
                .expect("first snapshot path"),
        );
        let second_path = PathBuf::from(
            request.items[1]
                .model_options
                .get("ltxPreparedBundlePath")
                .and_then(Value::as_str)
                .expect("second snapshot path"),
        );
        assert_eq!(first_path, second_path, "shared bundles must deduplicate");
        assert_eq!(prepared_inputs.materialization_count, 1);
        // Model the inference validator and trainer reopening the request path independently.
        assert_eq!(
            std::fs::read(&first_path).expect("validation read"),
            original
        );
        assert_eq!(
            std::fs::read(&second_path).expect("training read"),
            original
        );

        let snapshot_root = prepared_inputs
            .root_path()
            .expect("snapshot root")
            .to_owned();
        drop(request);
        prepared_inputs.close().expect("remove snapshot set");
        assert!(
            !snapshot_root.exists(),
            "snapshot set must be removed after use"
        );
    }

    /// sc-24161: the worker maps a plan's instruction-edit items onto engine `TrainingItem`s whose
    /// `reference_image_paths` carry the references IN PLAN ORDER (resolved under the dataset root,
    /// target = item image, instruction = caption), and a plain plan still builds items with no
    /// references at all. A reference escaping the dataset root is refused, like the target.
    #[cfg(native_lane)]
    #[test]
    fn training_request_carries_edit_references_in_order_and_plain_items_carry_none() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let dataset_root = data_dir.join("datasets").join("ds-1");
        let refs_dir = dataset_root.join("images").join("refs");
        std::fs::create_dir_all(&refs_dir).expect("create refs dir");
        let target = dataset_root.join("images").join("item_0001.png");
        std::fs::write(&target, b"target").expect("write target");
        // Deliberately NOT lexical order: the stored order is semantic and must survive verbatim.
        let ordered = [
            "item_0001_ref3.png",
            "item_0001_ref1.png",
            "item_0001_ref2.png",
        ];
        for name in ordered {
            std::fs::write(refs_dir.join(name), name.as_bytes()).expect("write reference");
        }

        let mut value = plan_json(
            &data_dir,
            "qwen_image_2_1_edit_lora",
            "qwen_image_2_1",
            "lora",
            &[&target.display().to_string()],
        );
        value["dataset"]["items"][0]["caption"] = json!("put the hat from image 2 on image 1");
        value["dataset"]["items"][0]["referenceImagePaths"] = json!(ordered
            .iter()
            .map(|name| format!("images/refs/{name}"))
            .collect::<Vec<_>>());
        let plan = parse(value);
        validate_training_plan(&settings, &plan).expect("edit plan validates");
        let mut prepared_inputs = PreparedTrainingInputs::default();
        let request = training_request_from_plan(&settings, &plan, &mut prepared_inputs, false)
            .expect("edit plan maps to a request");
        let item = &request.items[0];
        assert!(item.is_edit_pair());
        assert_eq!(item.image_path, target.canonicalize().unwrap());
        assert_eq!(item.caption, "put the hat from image 2 on image 1");
        assert_eq!(
            item.reference_image_paths,
            ordered
                .iter()
                .map(|name| refs_dir.join(name).canonicalize().unwrap())
                .collect::<Vec<_>>(),
            "references must reach the engine in plan order"
        );
        assert_eq!(item.control_image_path, None);

        // A plain T2I plan builds captioned items with NO references.
        let plain = parse(plan_json(
            &data_dir,
            "qwen_image_2_1_lora",
            "qwen_image_2_1",
            "lora",
            &[&target.display().to_string()],
        ));
        let request = training_request_from_plan(&settings, &plain, &mut prepared_inputs, false)
            .expect("plain plan maps to a request");
        assert!(request.items.iter().all(|item| !item.is_edit_pair()));
        assert!(request.items[0].reference_image_paths.is_empty());

        // A missing reference is reported like a missing target image, and one escaping the dataset
        // root is refused outright.
        let mut missing = plan.clone();
        missing.dataset.items[0]
            .reference_image_paths
            .push("images/refs/absent.png".to_owned());
        let error = validate_training_plan(&settings, &missing)
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing"), "{error}");
        let mut escaping = plan.clone();
        let outside = data_dir.join("outside.png");
        std::fs::write(&outside, b"outside").expect("write outside");
        escaping.dataset.items[0].reference_image_paths = vec![outside.display().to_string()];
        assert!(
            training_request_from_plan(&settings, &escaping, &mut prepared_inputs, false).is_err()
        );
        prepared_inputs.close().expect("close prepared inputs");
    }

    /// sc-24161 review: both 2.1 kernels map to the one `qwen_image_2_1` engine trainer, so the
    /// worker itself refuses a plan whose edit shape contradicts its KERNEL — references under the
    /// T2I kernel (would train an edit adapter as a T2I target) and a reference-less item under the
    /// edit kernel (would train T2I as an edit target) — whatever route queued it.
    #[test]
    fn worker_refuses_plans_whose_edit_shape_contradicts_the_kernel() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let image = data_dir.join("datasets").join("ds-1").join("a.png");
        let plan_for = |kernel: &str, refs: &[Value]| {
            let mut value = plan_json(
                &data_dir,
                kernel,
                "qwen_image_2_1",
                "lora",
                &[&image.display().to_string(), &image.display().to_string()],
            );
            value["dataset"]["items"][1]["referenceImagePaths"] = json!(refs);
            parse(value)
        };
        let error = validate_training_plan(
            &settings,
            &plan_for("qwen_image_2_1_lora", &[json!("images/refs/r.png")]),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("qwen_image_2_1_lora") && error.contains("captioned images only"),
            "{error}"
        );
        // Item 0 has no references under the edit kernel (item 1 does): mixed is refused too.
        let error = validate_training_plan(
            &settings,
            &plan_for("qwen_image_2_1_edit_lora", &[json!("images/refs/r.png")]),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("qwen_image_2_1_edit_lora") && error.contains("item 0"),
            "{error}"
        );
        // A plain T2I plan passes the shape floor (it then reports the missing images instead).
        let error = validate_training_plan(&settings, &plan_for("qwen_image_2_1_lora", &[]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing"), "{error}");
    }

    /// A complete resolved plan as the API serializes it, parameterized by the
    /// fields the worker glue reads. `baseModelPath` is a path that does not exist,
    /// so `baseModelInstalled` is false unless a test overrides it.
    pub(super) fn plan_json(
        data_dir: &Path,
        kernel: &str,
        base_model: &str,
        network_type: &str,
        image_paths: &[&str],
    ) -> Value {
        let target = sceneworks_core::training::builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| target.kernel == kernel && target.base_model == base_model);
        let target_id = target
            .as_ref()
            .map(|target| target.id.clone())
            .unwrap_or_else(|| format!("{kernel}_target"));
        let family = target
            .as_ref()
            .map_or("test", |target| target.family.as_str());
        let modality = target
            .as_ref()
            .map(|target| json!(target.modality))
            .unwrap_or_else(|| json!("image"));
        let output_kind = target
            .as_ref()
            .map(|target| json!(target.output_kind))
            .unwrap_or_else(|| json!("lora"));
        let dataset_root = data_dir.join("datasets").join("ds-1");
        let items: Vec<Value> = image_paths
            .iter()
            .map(|path| json!({ "imagePath": path, "caption": "a photo of mychar" }))
            .collect();
        json!({
            "schemaVersion": 1,
            "planVersion": 1,
            "jobId": "job-1",
            "target": {
                "targetId": target_id,
                "kernel": kernel,
                "family": family,
                "modality": modality,
                "outputKind": output_kind,
                "baseModel": base_model,
                "baseModelPath": data_dir.join("models").join("base-missing").display().to_string()
            },
            "dataset": {
                "datasetId": "ds-1",
                "datasetVersion": 1,
                "rootPath": dataset_root.display().to_string(),
                "items": items
            },
            "config": {
                "rank": 16,
                "alpha": 32,
                "learningRate": 0.0001,
                "steps": 1000,
                "batchSize": 1,
                "gradientAccumulation": 2,
                "resolution": 1024,
                "saveEvery": 250,
                "seed": 42,
                "optimizer": "adamw8bit",
                "advanced": {
                    "networkType": network_type,
                    "lrScheduler": "cosine",
                    "lrWarmupSteps": 50,
                    "weightDecay": 0.01,
                    "decomposeFactor": 8,
                    "loraTargetModules": ["to_q", "to_k"],
                    "timestepType": "sigmoid",
                    "timestepBias": "high_noise",
                    "lossType": "mse"
                }
            },
            "output": {
                "loraId": "lora-1",
                "outputDir": data_dir.join("loras").join("lora-1").display().to_string(),
                "fileName": "lora.safetensors",
                "format": "safetensors",
                "triggerWords": ["mychar"]
            },
            "provenance": {
                "datasetId": "ds-1",
                "datasetVersion": 1,
                "targetId": format!("{kernel}_target"),
                "baseModel": base_model,
                "configSnapshot": {},
                "outputLoraId": "lora-1",
                "sourceJobId": "job-1",
                "createdAt": "2026-06-06T00:00:00Z"
            }
        })
    }

    fn parse(value: Value) -> TrainingPlan {
        serde_json::from_value(value).expect("plan deserializes")
    }

    #[test]
    fn api_derived_iris_checkpoint_paths_survive_worker_validation_and_parse() {
        let target = sceneworks_core::training::iris::iris_generation_target();
        let dir = tempfile::tempdir().unwrap();
        let mut plan = plan_json(dir.path(), &target.kernel, &target.base_model, "lora", &[]);
        plan["config"] = serde_json::to_value(&target.defaults).unwrap();
        for (key, path) in [
            ("resume_from", "/managed/jobs/previous/checkpoint"),
            ("load_from", "/managed/jobs/base/checkpoint"),
        ] {
            plan["config"]["advanced"]["iris"][key] = json!(path);
        }
        let payload = json!({ "plan": plan });
        let payload = payload.as_object().unwrap();
        crate::utility_dispatch::validate_static_job_options(&JobType::LoraTrain, payload)
            .expect("trusted plan passes worker admission");
        let parsed = super::parse_plan(payload).expect("trusted plan parses");
        let iris = &parsed.config.advanced["iris"];
        assert_eq!(iris["resume_from"], "/managed/jobs/previous/checkpoint");
        assert_eq!(iris["load_from"], "/managed/jobs/base/checkpoint");
    }

    #[cfg(native_lane)]
    #[test]
    fn flux3_pure_config_witness_needs_no_weights_and_binds_mapper_options() {
        use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join(BASE_REVISION);
        std::fs::create_dir(&base).unwrap();
        let config = json!({
            // Real released base key structure (1469d27c): same `model` as distilled, NO
            // `dit.flow_map` key (absent = false), CFG sampler defaults.
            "format_version":1,"model":"flux-3-image-klein","quantization":null,
            "torch_dtype":"bfloat16",
            "dit":{"hidden":3072,"heads":24,"depth":5,"depth_single":28,
                "mlp_ratio":3.0,"axes_dim":[32,32,32,32],"theta":10000,
                "in_channels":{"image":128,"image_cond":128,"text":20480},
                "out_modes":["image"],"vec_in_dim":null,"image_rope_scale":0.5},
            "text_encoder":{"path":"text_encoder","tokenizer":"text_encoder",
                "layers":[4,8,12,16,20,24,28,32],"pad_multiple":80,
                "max_tokens":8192,"dtype":"bfloat16"},
            "vae":{"path":"ae.safetensors","dtype":"float32"},
            "sampler":{"steps":50,"guidance":3.5,"alpha":6.93,"size":[1024,1024]}
        });
        std::fs::write(base.join("config.json"), config.to_string()).unwrap();
        let mut value = plan_json(
            temp.path(),
            "flux3_klein_lora",
            BASE_ID,
            "lora",
            &["absent.png"],
        );
        value["target"]["family"] = json!("flux3");
        value["target"]["baseModelRepo"] = json!(BASE_REPO);
        value["target"]["baseModelPath"] = json!(base);
        value["config"] =
            serde_json::to_value(sceneworks_core::training::flux3::target(false).defaults).unwrap();
        let mut plan = parse(value);
        let before = flux3_training_config_witness(&plan).unwrap();
        assert!(before["factors"].as_object().is_some_and(|f| !f.is_empty()));
        let active = before["activeFactorKeys"].as_array().unwrap();
        assert!(!active.is_empty());
        assert!(active.iter().all(|key| {
            !key.as_str()
                .unwrap()
                .starts_with("content_mode_blocks.image_cond.")
                && before["factors"].get(key.as_str().unwrap()).is_some()
        }));
        plan.config.advanced.get_mut("flux3").unwrap()["caption_dropout"] = json!(0.25);
        let changed = flux3_training_config_witness(&plan).unwrap();
        assert_ne!(before["configSha256"], changed["configSha256"]);
        plan.config.advanced.insert("resume".into(), json!(true));
        assert_eq!(
            changed["configSha256"],
            flux3_training_config_witness(&plan).unwrap()["configSha256"]
        );
        assert_eq!(
            std::fs::read_dir(&base).unwrap().count(),
            1,
            "only config exists: no weight, tokenizer or dataset reads"
        );
        // Compare the witness with the actual native identity builder, not another
        // independently restated Debug/shape formula. Only a declared tiny byte fixture
        // is read by request_fingerprint; no weights, preprocessing, tensors or device.
        let bytes_file = temp.path().join("declared-fingerprint-fixture.bin");
        std::fs::write(&bytes_file, b"DECLARED_SYNTHETIC_DATASET_BYTES").unwrap();
        let cfg = gen_core_flux3::Flux3MetadataConfig::from_dir(&base)
            .and_then(|metadata| metadata.for_model(BASE_ID))
            .unwrap();
        for rank in [4, 8] {
            plan.config.rank = rank;
            let witness = flux3_training_config_witness(&plan).unwrap();
            let request = TrainingRequest {
                items: vec![TrainingItem {
                    image_path: bytes_file.clone(),
                    caption: "declared private fixture caption".into(),
                    control_image_path: None,
                    reference_image_paths: Vec::new(),
                    subject_mask_path: None,
                    model_options: Default::default(),
                }],
                config: engine_training_config(&plan).expect("valid mapped training config"),
                output_dir: temp.path().join("never-written"),
                file_name: "never-written.safetensors".into(),
                trigger_words: plan.output.trigger_words.clone(),
                cancel: CancelFlag::new(),
            };
            let options =
                gen_core_flux3::training::options::TrainingOptions::parse(&request).unwrap();
            let targets = gen_core_flux3::training::lora_targets(
                &cfg.dit,
                &request.config.lora_target_modules,
            )
            .unwrap();
            let backend = if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle-cuda"
            };
            let mut native = gen_core_flux3::training::identity::build(
                &request,
                &cfg,
                &options,
                BTreeMap::from([("DECLARED_FIXTURE_ONLY".into(), "d".repeat(64))]),
                &targets,
                &[],
                backend,
            )
            .unwrap();
            assert_eq!(
                witness["configSha256"],
                json!(native.configuration["config_sha256"])
            );
            assert_eq!(
                witness["factors"],
                serde_json::to_value(&native.factors).unwrap()
            );
            native.configuration.remove("recipe_sha256");
            assert_eq!(
                witness["configuration"],
                serde_json::to_value(&native.configuration).unwrap()
            );
            assert!(!temp.path().join("never-written").exists());
        }
        plan.target.base_model = "flux3_klein".into();
        assert!(flux3_training_config_witness(&plan).is_err());
    }

    #[cfg(not(native_lane))]
    #[test]
    fn flux3_witness_neither_backend_is_typed_unsupported_without_io() {
        let plan = parse(plan_json(
            Path::new("absent"),
            "flux3_klein_lora",
            "flux3_klein_base",
            "lora",
            &[],
        ));
        assert!(flux3_training_config_witness(&plan)
            .unwrap_err()
            .starts_with("unsupported:"));
    }

    /// A dataset of `count` distinct images `img00.png…` under `<data>/datasets/ds-1/images`, with
    /// a stored subject mask for each index in `masked` (all-black when also in `empty`) — the
    /// on-disk state the sc-2126 mask job leaves (content-hash keyed PNG + index record).
    fn subject_mask_dataset(
        data_dir: &Path,
        count: usize,
        masked: &[usize],
        empty: &[usize],
    ) -> Vec<String> {
        use sceneworks_core::training_subject_masks::{
            subject_mask_relative_path, DatasetSubjectMasks, SubjectMaskRecord, SubjectMaskSource,
            SUBJECT_MASK_INDEX_NAME,
        };
        let root = data_dir.join("datasets").join("ds-1");
        std::fs::create_dir_all(root.join("images")).expect("images dir");
        std::fs::create_dir_all(root.join("masks")).expect("masks dir");
        let mut index = DatasetSubjectMasks::default();
        let mut paths = Vec::new();
        for i in 0..count {
            let path = root.join("images").join(format!("img{i:02}.png"));
            image::RgbImage::from_pixel(8, 8, image::Rgb([i as u8, 7, 9]))
                .save(&path)
                .expect("write image");
            if masked.contains(&i) {
                let hash = sceneworks_core::media_convert::file_content_hash(&path).expect("hash");
                let is_empty = empty.contains(&i);
                image::GrayImage::from_pixel(8, 8, image::Luma([if is_empty { 0 } else { 255 }]))
                    .save(root.join(subject_mask_relative_path(&hash)))
                    .expect("write mask");
                index.masks.insert(
                    hash,
                    SubjectMaskRecord {
                        source: SubjectMaskSource::Auto,
                        empty: is_empty,
                        width: 8,
                        height: 8,
                        updated_at: "2026-10-04T00:00:00Z".to_owned(),
                        revision: String::new(),
                    },
                );
            }
            paths.push(path.display().to_string());
        }
        std::fs::write(
            root.join(SUBJECT_MASK_INDEX_NAME),
            serde_json::to_vec(&index).expect("index json"),
        )
        .expect("write index");
        paths
    }

    fn masked_plan(data_dir: &Path, images: &[String], on: bool) -> TrainingPlan {
        let refs: Vec<&str> = images.iter().map(String::as_str).collect();
        let mut value = plan_json(data_dir, "z_image_lora", "z_image_turbo", "lora", &refs);
        value["config"]["advanced"]["subjectMaskLoss"] = json!(on);
        value["config"]["advanced"]["subjectMaskBackgroundWeight"] = json!(0);
        value["config"]["advanced"]["subjectMaskSubjectWeight"] = json!(1);
        parse(value)
    }

    /// sc-24832: the subject-restricted normal loss reads the same per-image masks, so worker
    /// preflight resolves them (and refuses a dataset missing any, naming it) even with masked loss
    /// off; unrestricted normals read none. Mutation: drop `restricted_normals` from the preflight's
    /// gate ⇒ no masks resolved, no refusal ⇒ red.
    #[test]
    fn subject_mask_preflight_covers_the_restricted_normal_loss() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let plan_for = |images: &[String], restrict: bool| {
            let mut plan = masked_plan(&data_dir, images, false);
            plan.config
                .advanced
                .insert("normalWeight".to_owned(), json!(0.1));
            plan.config
                .advanced
                .insert("normalRestrictToSubject".to_owned(), json!(restrict));
            plan
        };
        let partial = subject_mask_dataset(&data_dir, 3, &[0], &[]);
        match preflight_subject_mask_paths(&settings, &plan_for(&partial, true), false) {
            Err(WorkerError::InvalidPayload(message)) => {
                assert!(
                    message.contains("subject-restricted normal loss"),
                    "{message}"
                );
                assert!(message.contains("img01.png"), "{message}");
            }
            other => panic!("expected a payload refusal, got {other:?}"),
        }
        assert!(
            preflight_subject_mask_paths(&settings, &plan_for(&partial, false), false)
                .unwrap()
                .is_none()
        );
        let dir2 = tempfile::tempdir().expect("tempdir");
        let data_dir2 = dir2.path().canonicalize().expect("canonical data root");
        let settings2 = test_settings(&data_dir2);
        let full = subject_mask_dataset(&data_dir2, 2, &[0, 1], &[]);
        let mut full_plan = masked_plan(&data_dir2, &full, false);
        full_plan
            .config
            .advanced
            .insert("normalWeight".to_owned(), json!(0.1));
        full_plan
            .config
            .advanced
            .insert("normalRestrictToSubject".to_owned(), json!(true));
        let paths = preflight_subject_mask_paths(&settings2, &full_plan, false)
            .unwrap()
            .expect("masks resolved for restricted normals");
        assert_eq!(paths.len(), 2);
    }

    /// What the stub API saw during a training run's subject-mask prepass (sc-2124).
    #[cfg(native_lane)]
    #[derive(Clone, Default)]
    struct PrepassApi {
        progress: std::sync::Arc<std::sync::Mutex<Vec<f64>>>,
        posted: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        dataset_root: std::sync::Arc<std::sync::Mutex<PathBuf>>,
    }

    #[cfg(native_lane)]
    fn prepass_job_value(payload: Value) -> Value {
        json!({
            "id": "train-job", "type": "lora_train", "status": "running",
            "projectId": "proj", "projectName": null, "payload": payload, "result": {},
            "requestedGpu": "auto", "assignedGpu": null, "workerId": "test-worker",
            "progress": 0.0, "stage": "queued", "message": "queued", "error": null,
            "etaSeconds": null, "elapsedSeconds": null, "attempts": 1,
            "sourceJobId": null, "duplicateOfJobId": null, "cancelRequested": false,
            "createdAt": "2026-10-10T00:00:00Z", "updatedAt": "2026-10-10T00:00:00Z",
            "startedAt": null, "completedAt": null, "canceledAt": null, "lastHeartbeatAt": null
        })
    }

    /// A stub rust-api: progress/heartbeat/job routes, and a `/subject-masks` route that stores
    /// each POSTed mask the way the store does (PNG at its content-hash path + an index record), so
    /// the preflight that follows the prepass reads them.
    #[cfg(native_lane)]
    async fn spawn_prepass_api(dataset_root: PathBuf) -> (String, PrepassApi) {
        use axum::{
            extract::{Path as AxumPath, State},
            response::{IntoResponse, Response},
            routing::post,
            Json,
        };
        use base64::Engine as _;
        async fn masks_route(
            State(state): State<PrepassApi>,
            AxumPath((_project, _dataset)): AxumPath<(String, String)>,
            Json(body): Json<Value>,
        ) -> Response {
            use sceneworks_core::training_subject_masks::{
                subject_mask_relative_path, SubjectMaskRecord, SubjectMaskSource,
                SUBJECT_MASK_INDEX_NAME,
            };
            let root = state.dataset_root.lock().unwrap().clone();
            let mut index = read_subject_mask_index_at(&root).unwrap();
            let items = body["items"].as_array().unwrap();
            for item in items {
                let hash = item["contentHash"].as_str().unwrap().to_owned();
                let png = base64::engine::general_purpose::STANDARD
                    .decode(item["maskPng"].as_str().unwrap())
                    .unwrap();
                std::fs::write(root.join(subject_mask_relative_path(&hash)), png).unwrap();
                index.masks.insert(
                    hash.clone(),
                    SubjectMaskRecord {
                        source: SubjectMaskSource::Auto,
                        empty: false,
                        width: 8,
                        height: 8,
                        updated_at: "2026-10-10T00:00:00Z".to_owned(),
                        revision: String::new(),
                    },
                );
                state.posted.lock().unwrap().push(hash);
            }
            std::fs::write(
                root.join(SUBJECT_MASK_INDEX_NAME),
                serde_json::to_vec(&index).unwrap(),
            )
            .unwrap();
            Json(json!({ "stored": items.len() })).into_response()
        }
        let state = PrepassApi::default();
        *state.dataset_root.lock().unwrap() = dataset_root;
        let app = crate::test_api_stub::routes(
            |_: &PrepassApi, _, _| prepass_job_value(json!({})),
            |state, _, body| {
                if let Some(progress) = body["progress"].as_f64() {
                    state.progress.lock().unwrap().push(progress);
                }
            },
            |_, _| json!({}),
        )
        .route(
            "/api/v1/projects/:project_id/training/datasets/:dataset_id/subject-masks",
            post(masks_route),
        )
        .with_state(state.clone());
        (crate::test_api_stub::serve(app).await, state)
    }

    /// A stub segmenter: a full-white mask per image, counting the images it was asked to segment.
    #[cfg(native_lane)]
    fn white_mask_segmenter(
        seen: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> impl FnOnce(gen_core::CancelFlag) -> WorkerResult<crate::subject_mask_jobs::SegmentBatch>
    {
        move |_cancel| {
            Ok(Box::new(move |count, mut load, mut finish| {
                seen.fetch_add(count, std::sync::atomic::Ordering::SeqCst);
                (0..count)
                    .map(|index| {
                        let image = load(index)?;
                        let (w, h) = image.dimensions();
                        finish(index, &image, vec![vec![255u8; (w * h) as usize]])
                    })
                    .collect()
            }))
        }
    }

    /// The `subjectMaskPrepass` the API stamps for `images` (every image, as at submit time).
    #[cfg(native_lane)]
    fn prepass_payload(data_dir: &Path, images: &[String]) -> Value {
        let root = data_dir.join("datasets").join("ds-1");
        json!({ "subjectMaskPrepass": {
            "projectId": "proj",
            "datasetId": "ds-1",
            "datasetRoot": root.display().to_string(),
            "items": images.iter().enumerate().map(|(i, image)| json!({
                "itemId": format!("item_{i}"),
                "imagePath": image,
                "contentHash": sceneworks_core::media_convert::file_content_hash(Path::new(image)).unwrap(),
            })).collect::<Vec<_>>(),
        } })
    }

    /// sc-2124 review: a real run's preparation generates the subject masks the API found missing
    /// BEFORE its strict preflight — a masked run on a dataset with unmasked images is prepared with
    /// a mask path on every item — and progress only moves forward (prepass in 0.01..=0.04, then
    /// 0.05). Mutation: skip the prepass in `prepare_training_run` ⇒ the preflight refuses ⇒ red;
    /// post 0.05 first ⇒ the progress check ⇒ red.
    #[cfg(native_lane)]
    #[tokio::test]
    async fn real_run_preparation_generates_missing_masks_before_the_strict_preflight() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let images = subject_mask_dataset(&data_dir, 2, &[], &[]);
        let (url, api_state) = spawn_prepass_api(data_dir.join("datasets").join("ds-1")).await;
        let mut settings = test_settings(&data_dir);
        settings.api_url = url;
        let api = ApiClient::new(&settings);
        let job: JobSnapshot =
            serde_json::from_value(prepass_job_value(prepass_payload(&data_dir, &images))).unwrap();
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let prepared = prepare_training_run(
            &api,
            &settings,
            &job,
            &masked_plan(&data_dir, &images, true),
            white_mask_segmenter(seen.clone()),
        )
        .await
        .expect("masks generated, then the strict preflight passes");
        assert_eq!(seen.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(prepared.request.items.iter().all(|item| item
            .subject_mask_path
            .as_ref()
            .is_some_and(|path| path.is_file())));
        let progress = api_state.progress.lock().unwrap().clone();
        assert!(
            progress.windows(2).all(|pair| pair[0] <= pair[1]),
            "progress went backwards: {progress:?}"
        );
        assert_eq!(progress.last(), Some(&0.05), "{progress:?}");
        assert!(
            progress.first().is_some_and(|first| *first < 0.05),
            "{progress:?}"
        );
        prepared.close().expect("close");
    }

    /// sc-2124 review: the prepass's image list is a submit-time snapshot; at run time only images
    /// that STILL have no mask are segmented, so an existing mask — here a user upload — is never
    /// re-segmented nor overwritten (and a fully masked dataset segments nothing). Mutation: drop the
    /// run-time re-read ⇒ the uploaded image is segmented and POSTed ⇒ red.
    #[cfg(native_lane)]
    #[tokio::test]
    async fn prepass_segments_only_images_still_without_a_mask_and_never_overwrites_an_upload() {
        use sceneworks_core::training_subject_masks::{
            subject_mask_relative_path, SubjectMaskSource, SUBJECT_MASK_INDEX_NAME,
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let _cache = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
            data_dir.clone(),
            data_dir.join("cache/source-library"),
        );
        let images = subject_mask_dataset(&data_dir, 3, &[0], &[]);
        let root = data_dir.join("datasets").join("ds-1");
        // Image 0's mask is a user upload made after submit.
        let mut index = read_subject_mask_index_at(&root).unwrap();
        let uploaded =
            sceneworks_core::media_convert::file_content_hash(Path::new(&images[0])).unwrap();
        index.masks.get_mut(&uploaded).unwrap().source = SubjectMaskSource::Upload;
        std::fs::write(
            root.join(SUBJECT_MASK_INDEX_NAME),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        let uploaded_bytes =
            std::fs::read(root.join(subject_mask_relative_path(&uploaded))).unwrap();

        let (url, api_state) = spawn_prepass_api(root.clone()).await;
        let mut settings = test_settings(&data_dir);
        settings.api_url = url;
        let api = ApiClient::new(&settings);
        let job: JobSnapshot =
            serde_json::from_value(prepass_job_value(prepass_payload(&data_dir, &images))).unwrap();
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        crate::subject_mask_jobs::run_training_subject_mask_prepass_with(
            &api,
            &settings,
            &job,
            white_mask_segmenter(seen.clone()),
        )
        .await
        .expect("prepass");
        assert_eq!(
            seen.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "only the unmasked images"
        );
        let posted = api_state.posted.lock().unwrap().clone();
        assert_eq!(posted.len(), 2);
        assert!(
            !posted.contains(&uploaded),
            "the uploaded mask was overwritten"
        );
        assert_eq!(
            std::fs::read(root.join(subject_mask_relative_path(&uploaded))).unwrap(),
            uploaded_bytes
        );
        let index = read_subject_mask_index_at(&root).unwrap();
        assert_eq!(index.masks[&uploaded].source, SubjectMaskSource::Upload);

        // Every image masked now: a retry segments and posts nothing.
        crate::subject_mask_jobs::run_training_subject_mask_prepass_with(
            &api,
            &settings,
            &job,
            white_mask_segmenter(seen.clone()),
        )
        .await
        .expect("retry");
        assert_eq!(seen.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(api_state.posted.lock().unwrap().len(), 2);
    }

    /// sc-2124: a dry run of a job whose missing masks the real run generates first
    /// (`subjectMaskPrepass`) validates each ungenerated image against the path its generated mask
    /// is stored at, instead of refusing it — but an empty ("no subject found") mask still refuses,
    /// since generating again finds no subject either. Mutation: ignore `masks_pending` ⇒ the
    /// pending case refuses ⇒ red; treat Empty as pending ⇒ the empty case passes ⇒ red.
    #[test]
    fn pending_subject_masks_validate_against_their_generated_path_but_empty_still_refuses() {
        use sceneworks_core::training_subject_masks::subject_mask_relative_path;
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let images = subject_mask_dataset(&data_dir, 3, &[0], &[]);
        let root = data_dir.join("datasets").join("ds-1");
        let paths =
            preflight_subject_mask_paths(&settings, &masked_plan(&data_dir, &images, true), true)
                .expect("pending masks validate")
                .expect("masked loss on");
        let expected: Vec<PathBuf> = images
            .iter()
            .map(|image| {
                let hash = sceneworks_core::media_convert::file_content_hash(Path::new(image))
                    .expect("hash");
                root.join(subject_mask_relative_path(&hash))
            })
            .collect();
        assert_eq!(paths, expected);
        // Not pending (the real run, after the prepass): the same dataset refuses.
        assert!(matches!(
            preflight_subject_mask_paths(&settings, &masked_plan(&data_dir, &images, true), false),
            Err(WorkerError::InvalidPayload(message)) if message.contains("2 of 3 have none")
        ));
        let with_empty = subject_mask_dataset(&data_dir, 2, &[0, 1], &[1]);
        assert!(matches!(
            preflight_subject_mask_paths(&settings, &masked_plan(&data_dir, &with_empty, true), true),
            Err(WorkerError::InvalidPayload(message)) if message.contains("img01.png (no subject found)")
        ));
    }

    /// sc-24828 AC: a masked-loss job on a dataset missing any mask is refused at worker preflight,
    /// and the error names the missing images — an all-black ("no subject") mask counts as
    /// missing, and the list is capped at ten names plus "and N more".
    #[test]
    fn subject_mask_preflight_names_the_images_missing_a_mask() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let images = subject_mask_dataset(&data_dir, 13, &[0, 1], &[1]);
        let message = match preflight_subject_mask_paths(
            &settings,
            &masked_plan(&data_dir, &images, true),
            false,
        ) {
            Err(WorkerError::InvalidPayload(message)) => message,
            other => panic!("expected a payload refusal, got {other:?}"),
        };
        assert!(message.contains("12 of 13 have none"), "{message}");
        assert!(
            message.contains("img01.png (no subject found), img02.png"),
            "{message}"
        );
        assert!(message.contains("img10.png and 2 more"), "{message}");
        assert!(
            !message.contains("img00.png"),
            "masked image named: {message}"
        );
        assert!(!message.contains("img11.png"), "past the cap: {message}");

        // Off ⇒ nothing is read and nothing is refused.
        assert_eq!(
            preflight_subject_mask_paths(&settings, &masked_plan(&data_dir, &images, false), false)
                .expect("off"),
            None
        );
    }

    /// sc-24828 (epic 2123 E3): the shared dry/real preflight admits subject-masked loss where the
    /// active trainer declares it (Z-Image, on either backend) and refuses it where it does not
    /// (LTX-2.5 trains from prepared latent bundles, which no image mask can align with) — and a
    /// malformed weight is refused rather than defaulted.
    #[cfg(native_lane)]
    #[test]
    fn preflight_refuses_subject_mask_loss_the_trainer_cannot_honor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, advanced: &[(&str, Value)]| {
            let mut value = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            for (key, entry) in advanced {
                value["config"]["advanced"][*key] = entry.clone();
            }
            parse(value)
        };
        let on = [("subjectMaskLoss", json!(true))];
        assert!(
            crate::inference_runtime::trainer_descriptor("z_image_turbo")
                .expect("z_image_turbo trainer registered")
                .techniques
                .subject_mask_loss
        );
        validate_training_target_config(&plan("z_image_lora", "z_image_turbo", &on))
            .expect("Z-Image admits subject-masked loss");
        match validate_training_target_config(&plan("ltx_mlx_lora", "ltx_2_5", &on)) {
            Err(WorkerError::InvalidPayload(message)) => assert!(
                message.contains("does not support subject-masked loss"),
                "{message}"
            ),
            other => panic!("LTX-2.5 must refuse subject-masked loss, got {other:?}"),
        }
        match validate_training_target_config(&plan(
            "z_image_lora",
            "z_image_turbo",
            &[
                ("subjectMaskLoss", json!(true)),
                ("subjectMaskSubjectWeight", json!(0)),
            ],
        )) {
            Err(WorkerError::InvalidPayload(message)) => {
                assert!(message.contains("subjectMaskSubjectWeight"), "{message}")
            }
            other => panic!("a zero subject weight must be refused, got {other:?}"),
        }
    }

    /// Epic 2123 feature review (E3): the shared dry/real preflight refuses every decoded-x0 aux
    /// section on the combinations the engine refuses — a Mage full base fine-tune and a no-video
    /// LTX-2.5 workflow — through the same core `*_combination_refusal` helpers submit-time
    /// validation uses, so a plan that bypassed the API never reaches a load. The same section on a
    /// Mage LoRA run is admitted, so the refusal is the combination. Mutation: drop any one
    /// section's `*_combination_refusal` call from `validate_training_target_config` ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn preflight_refuses_aux_losses_on_engine_refused_combinations() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, network: &str, advanced: &[(&str, Value)]| {
            let mut value = plan_json(dir.path(), kernel, base, network, &[&image]);
            for (key, entry) in advanced {
                value["config"]["advanced"][*key] = entry.clone();
            }
            parse(value)
        };
        let refused =
            |result: WorkerResult<&'static str>, key: &str, why: &str, case: &str| match result {
                Err(WorkerError::InvalidPayload(message)) => assert!(
                    message.contains(why) && message.contains(&format!("({key})")),
                    "{key} {case}: {message}"
                ),
                other => panic!("{key} {case}: expected a refusal, got {other:?}"),
            };
        // LTX-2.5 does not advertise E-LatentLPIPS, so its support check refuses that loss first.
        for key in [
            "depthAnchoringWeight",
            "bodyProportionWeight",
            "bodyShapeWeight",
            "normalWeight",
            "identityLossWeight",
            "faceLandmarkLossWeight",
            "vaeAnchorWeight",
        ] {
            let on = (key, json!(0.05));
            validate_training_target_config(&plan(
                "z_image_lora",
                "z_image_turbo",
                "lora",
                std::slice::from_ref(&on),
            ))
            .unwrap_or_else(|error| panic!("{key}: Z-Image LoRA admits it, got {error:?}"));
            refused(
                validate_training_target_config(&plan(
                    "ltx_mlx_lora",
                    "ltx_2_5",
                    "lora",
                    &[on, ("ltxWorkflow", json!("t2a_lora"))],
                )),
                key,
                "generates none",
                "ltx-2.5 t2a",
            );
        }
    }

    /// Epic 2123 JSON-null policy: the worker preflight reads a JSON `null` on every technique key as
    /// absent — exactly what submit-time validation admitted. Mutation: read the noise keys with
    /// `advanced.get` in `preflight_bounded_f64` ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn preflight_treats_null_technique_keys_as_absent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        for key in sceneworks_core::training::TECHNIQUE_KEYS {
            value["config"]["advanced"][key] = Value::Null;
        }
        validate_training_target_config(&parse(value))
            .expect("null technique keys mean absent in the worker too");
    }

    /// sc-24828: full coverage resolves one mask per image, in plan order.
    #[test]
    fn subject_mask_preflight_resolves_every_mask_in_plan_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let images = subject_mask_dataset(&data_dir, 3, &[0, 1, 2], &[]);
        let paths =
            preflight_subject_mask_paths(&settings, &masked_plan(&data_dir, &images, true), false)
                .expect("full coverage")
                .expect("on");
        assert_eq!(paths.len(), 3);
        for (path, image) in paths.iter().zip(&images) {
            let hash =
                sceneworks_core::media_convert::file_content_hash(Path::new(image)).expect("hash");
            assert_eq!(
                path,
                &data_dir
                    .join("datasets")
                    .join("ds-1")
                    .join("masks")
                    .join(format!("{hash}.png"))
            );
        }
    }

    /// sc-24828: the typed request carries the engine `subject_mask_loss` weights and each item's
    /// mask path when on — and neither when off, so a legacy plan maps exactly as before.
    #[cfg(native_lane)]
    #[test]
    fn training_request_carries_subject_mask_loss_and_paths() {
        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().canonicalize().expect("canonical data root");
        let settings = test_settings(&data_dir);
        let images = subject_mask_dataset(&data_dir, 2, &[0, 1], &[]);

        let mut prepared = PreparedTrainingInputs::default();
        let on = training_request_from_plan(
            &settings,
            &masked_plan(&data_dir, &images, true),
            &mut prepared,
            false,
        )
        .expect("on");
        assert_eq!(
            on.config.subject_mask_loss,
            Some(gen_core::SubjectMaskLoss {
                background_weight: 0.0,
                subject_weight: 1.0
            })
        );
        assert!(on
            .items
            .iter()
            .all(|item| item.subject_mask_path.as_ref().is_some_and(|p| p.is_file())));

        let mut prepared = PreparedTrainingInputs::default();
        let off = training_request_from_plan(
            &settings,
            &masked_plan(&data_dir, &images, false),
            &mut prepared,
            false,
        )
        .expect("off");
        assert_eq!(off.config.subject_mask_loss, None);
        assert!(off
            .items
            .iter()
            .all(|item| item.subject_mask_path.is_none()));

        // A missing mask refuses the request build (the real and dry paths share it).
        std::fs::remove_dir_all(data_dir.join("datasets").join("ds-1").join("masks"))
            .expect("drop masks");
        let mut prepared = PreparedTrainingInputs::default();
        assert!(matches!(
            training_request_from_plan(
                &settings,
                &masked_plan(&data_dir, &images, true),
                &mut prepared,
                false
            ),
            Err(WorkerError::InvalidPayload(message)) if message.contains("img00.png, img01.png")
        ));
    }

    /// sc-4887: only an explicit bf16 selects bf16; every other value (incl. the
    /// engine-unsupported fp16, "no", empty) falls back to full-precision f32.
    #[cfg(native_lane)]
    #[test]
    fn normalize_train_dtype_only_bf16_selects_bf16() {
        assert_eq!(normalize_train_dtype("bf16"), "bf16");
        assert_eq!(normalize_train_dtype("BF16"), "bf16");
        assert_eq!(normalize_train_dtype("  bf16 "), "bf16");
        assert_eq!(normalize_train_dtype("fp16"), "f32");
        assert_eq!(normalize_train_dtype("no"), "f32");
        assert_eq!(normalize_train_dtype(""), "f32");
    }

    /// sc-4881 / sc-4887: the two OOM-fix levers must reach the engine config. The
    /// mapping builds it field-by-field (no `..Default::default()`), so a dropped
    /// field silently reverts to the wrong value — exactly the bug this story fixes.
    #[cfg(native_lane)]
    #[test]
    fn map_training_config_wires_train_dtype_and_gradient_checkpointing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();

        // Absent keys: the OOM fix stays on (bf16) and checkpointing stays off, so a
        // legacy plan that omits both still trains under the safe default.
        let default_plan = parse(plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        ));
        let mapped =
            map_training_config(&default_plan.config).expect("valid mapped training config");
        assert_eq!(mapped.train_dtype, "bf16");
        assert!(!mapped.gradient_checkpointing);

        // Explicit values flow through; a non-bf16 precision normalizes to f32.
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        value["config"]["advanced"]["mixedPrecision"] = json!("fp16");
        value["config"]["advanced"]["gradientCheckpointing"] = json!(true);
        let mapped =
            map_training_config(&parse(value).config).expect("valid mapped training config");
        assert_eq!(mapped.train_dtype, "f32");
        assert!(mapped.gradient_checkpointing);
    }

    /// sc-24828 review: the catalog's static `supportsSubjectMaskLoss` flag (which gates the web
    /// toggle and submit-time validation) must equal the linked trainer descriptor's
    /// `techniques.subject_mask_loss` for every target this runtime can train — MLX on macOS,
    /// Candle off-Mac, with no projection on either. The targets that do not support it are pinned
    /// exactly, so a trainer gaining or losing the technique without the catalog following fails.
    #[cfg(native_lane)]
    #[test]
    fn catalog_subject_mask_loss_flag_matches_the_linked_trainer_descriptors() {
        let mut checked = 0;
        let mut unsupported = Vec::new();
        for target in sceneworks_core::training::builtin_training_targets().targets {
            let Some(engine_id) = engine_trainer_id_for(&target.kernel, &target.base_model) else {
                continue;
            };
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue;
            };
            let advertised = sceneworks_core::training::target_supports_subject_mask_loss(&target);
            assert_eq!(
                advertised, descriptor.techniques.subject_mask_loss,
                "{} ({engine_id}): catalog supportsSubjectMaskLoss disagrees with the trainer \
                 descriptor",
                target.id
            );
            if !advertised {
                unsupported.push(target.id.clone());
            }
            checked += 1;
        }
        assert!(
            checked > 10,
            "only {checked} builtin targets resolved to a linked trainer"
        );
        // LTX-2.5 refuses on both backends; the Krea ControlNet trainer exists only on Candle; the
        // Iris-3B trainers declare no epic 2123 technique on either backend; the MiniMax-H3-Image
        // trainer (SW-7103) declares adapter noise and resolution buckets only.
        let expected: &[&str] = if cfg!(target_os = "macos") {
            &[
                "minimax_h3_image_lora",
                "minimax_h3_image_edit_lora",
                "flux3_klein_lora",
                "flux3_klein_edit_lora",
                "ltx_2_5_video_lora",
                "iris_3b_generation",
                "iris_3b_depth",
                "iris_3b_restore",
            ]
        } else {
            &[
                "krea_2_control",
                "minimax_h3_image_lora",
                "minimax_h3_image_edit_lora",
                "flux3_klein_lora",
                "flux3_klein_edit_lora",
                "ltx_2_5_video_lora",
                "iris_3b_generation",
                "iris_3b_depth",
                "iris_3b_restore",
            ]
        };
        assert_eq!(unsupported, expected);
    }

    /// sc-24826 review, extended by sc-24827: the catalog's `supportsWeightNoise` and
    /// `supportsGradientNoise` flags (which gate the web toggles and submit-time validation) must
    /// equal the linked trainer descriptor's `techniques.weight_noise` / `techniques.gradient_noise`
    /// for every target this runtime can train. The builtin catalog is served unprojected on both
    /// platforms (every LoRA/LoKr trainer declares both techniques on MLX and Candle), so this runs
    /// against the MLX descriptors on macOS and the Candle descriptors off-Mac. Flip either side and
    /// this fails.
    #[cfg(native_lane)]
    #[test]
    fn catalog_technique_flags_match_the_linked_trainer_descriptors() {
        let mut checked = 0;
        for target in sceneworks_core::training::builtin_training_targets().targets {
            let Some(engine_id) = engine_trainer_id_for(&target.kernel, &target.base_model) else {
                continue;
            };
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue;
            };
            assert_eq!(
                sceneworks_core::training::target_supports_weight_noise(&target),
                descriptor.techniques.weight_noise,
                "{} ({engine_id}): catalog supportsWeightNoise disagrees with the trainer descriptor",
                target.id
            );
            assert_eq!(
                sceneworks_core::training::target_supports_gradient_noise(&target),
                descriptor.techniques.gradient_noise,
                "{} ({engine_id}): catalog supportsGradientNoise disagrees with the trainer \
                 descriptor",
                target.id
            );
            // sc-25213: the de-distill training adapter flag. MiniMax-H3-Image already honors
            // `TrainingConfig::training_adapter` in inference ahead of its product-catalog adapter row,
            // while no target may claim `supportsTrainingAdapter` without engine support.
            let catalog_supports_training_adapter =
                sceneworks_core::training::training_adapter::target_supports_training_adapter(
                    &target,
                );
            if matches!(
                target.id.as_str(),
                "minimax_h3_image_lora" | "minimax_h3_image_edit_lora"
            ) {
                assert!(
                    descriptor.techniques.training_adapter || !catalog_supports_training_adapter,
                    "{} ({engine_id}): catalog supportsTrainingAdapter disagrees with the trainer \
                     descriptor",
                    target.id
                );
            } else {
                assert_eq!(
                    catalog_supports_training_adapter, descriptor.techniques.training_adapter,
                    "{} ({engine_id}): catalog supportsTrainingAdapter disagrees with the trainer \
                     descriptor",
                    target.id
                );
            }
            checked += 1;
        }
        assert!(
            checked > 0,
            "no builtin target resolved to a linked trainer"
        );
    }

    /// sc-2125 / sc-24830: the catalog's `supportsDepthAnchoring` flag (which gates the web toggle
    /// and submit-time validation) must equal the linked trainer descriptor's
    /// `techniques.depth_anchoring` for every target this runtime can train — the builtin catalog
    /// (served identically on both platforms) against the MLX descriptors on macOS and the Candle
    /// descriptors off-Mac — and every declaring trainer must have an x0 decoder source. Mutation:
    /// drop the flag from one target (or mark the Krea ControlNet target) ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn catalog_depth_anchoring_flag_matches_the_linked_trainer_descriptors() {
        let mut checked = 0;
        for target in sceneworks_core::training::builtin_training_targets().targets {
            let Some(engine_id) = engine_trainer_id_for(&target.kernel, &target.base_model) else {
                continue;
            };
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue;
            };
            if descriptor.techniques.depth_anchoring {
                assert!(
                    x0_decoder_for_trainer(engine_id).is_some(),
                    "{} ({engine_id}) declares depth anchoring but has no x0 decoder source",
                    target.id
                );
            }
            assert_eq!(
                sceneworks_core::training::depth_anchoring::target_supports_depth_anchoring(
                    &target
                ),
                descriptor.techniques.depth_anchoring,
                "{} ({engine_id}): catalog supportsDepthAnchoring disagrees with the trainer \
                 descriptor",
                target.id
            );
            checked += 1;
        }
        assert!(
            checked > 0,
            "no builtin target resolved to a linked trainer"
        );
    }

    /// sc-24832: each body loss's catalog flag (`supportsBodyProportionLoss` / `…ShapeLoss` /
    /// `…NormalLoss`, which gate the web toggles and submit-time validation) must equal "the linked
    /// trainer descriptor declares it AND it has an x0 decoder AND its frozen models are cataloged"
    /// for every target this
    /// runtime can train (the flags are static per target, identical on both platforms).
    /// Mutation: drop `supportsBodyProportionLoss` from the Z-Image target ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn catalog_body_loss_flags_match_the_linked_trainer_descriptors() {
        use sceneworks_core::training::body_losses::{target_supports, BodyLoss};
        let mut checked = 0;
        for target in sceneworks_core::training::builtin_training_targets().targets {
            let Some(engine_id) = engine_trainer_id_for(&target.kernel, &target.base_model) else {
                continue;
            };
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue;
            };
            for loss in BodyLoss::ALL {
                let declared = match loss {
                    BodyLoss::Proportion => descriptor.techniques.body_proportion_loss,
                    BodyLoss::Shape => descriptor.techniques.body_shape_loss,
                    BodyLoss::Normal => descriptor.techniques.normal_loss,
                };
                assert_eq!(
                    target_supports(&target, loss),
                    declared
                        && x0_decoder_for_trainer(engine_id).is_some()
                        && loss.weights_cataloged(),
                    "{} ({engine_id}): catalog {} disagrees with the trainer descriptor / \
                     cataloged weights",
                    target.id,
                    loss.support_limit()
                );
            }
            checked += 1;
        }
        assert!(
            checked > 0,
            "no builtin target resolved to a linked trainer"
        );
    }

    /// sc-2127 review: the catalog's `supportsResolutionBuckets` flag (which gates the web toggle
    /// and submit-time validation) must equal the linked trainer descriptor's
    /// `techniques.resolution_buckets` for every target this runtime can train — the builtin
    /// catalog (served unprojected on both platforms since sc-24827) against the MLX descriptors on
    /// macOS and the Candle descriptors off-Mac. Flip either side and this fails.
    #[cfg(native_lane)]
    #[test]
    fn catalog_resolution_buckets_flag_matches_the_linked_trainer_descriptors() {
        let mut checked = 0;
        let mut withheld = Vec::new();
        for target in sceneworks_core::training::builtin_training_targets().targets {
            let Some(engine_id) = engine_trainer_id_for(&target.kernel, &target.base_model) else {
                continue;
            };
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue;
            };
            let advertised = sceneworks_core::training::target_supports_resolution_buckets(&target);
            assert_eq!(
                advertised, descriptor.techniques.resolution_buckets,
                "{} ({engine_id}): catalog supportsResolutionBuckets disagrees with the trainer \
                 descriptor",
                target.id
            );
            if !advertised {
                withheld.push(target.id.clone());
            }
            checked += 1;
        }
        assert!(
            checked > 0,
            "no builtin target resolved to a linked trainer"
        );
        // The refusal side is exercised, not just the agreeing side.
        assert_eq!(
            withheld,
            [
                "flux3_klein_lora",
                "flux3_klein_edit_lora",
                "ltx_2_5_video_lora",
                "iris_3b_generation",
                "iris_3b_depth",
                "iris_3b_restore"
            ]
        );
    }

    /// sc-24826/sc-24827 (epic 2123): `advanced.weightNoiseSigma` / `gradientNoiseEta` /
    /// `gradientNoiseGamma` reach the engine's typed fields; absent stays off (eta 0, sigma 0, gamma
    /// the upstream 0.55), so a legacy plan maps exactly as before.
    #[cfg(native_lane)]
    #[test]
    fn map_training_config_wires_adapter_noise_fields() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        let legacy = map_training_config(&parse(value.clone()).config)
            .expect("valid mapped training config");
        assert_eq!(legacy.weight_noise_sigma, 0.0);
        assert_eq!(legacy.gradient_noise_eta, 0.0);
        assert_eq!(legacy.gradient_noise_gamma, 0.55);

        let mut noisy = value;
        noisy["config"]["advanced"]["weightNoiseSigma"] = json!(0.0125);
        noisy["config"]["advanced"]["gradientNoiseEta"] = json!(0.02);
        noisy["config"]["advanced"]["gradientNoiseGamma"] = json!(0.75);
        let mapped =
            map_training_config(&parse(noisy).config).expect("valid mapped training config");
        assert_eq!(mapped.weight_noise_sigma, 0.0125);
        assert_eq!(mapped.gradient_noise_eta, 0.02);
        assert_eq!(mapped.gradient_noise_gamma, 0.75);
    }

    #[test]
    fn iris_generation_training_routes_by_kernel() {
        let iris = sceneworks_core::training::iris::iris_generation_target();
        assert_eq!(iris.kernel, "iris_train");
        assert_eq!(
            engine_trainer_id_for(&iris.kernel, &iris.base_model),
            Some("iris_3b")
        );
        assert_eq!(engine_trainer_id_for(&iris.id, &iris.base_model), None);
    }

    /// sc-24826/sc-24827 (epic 2123 E3/E5): the shared dry/real preflight admits weight noise and
    /// gradient noise on every target that advertises them and whose trainer is registered on this
    /// backend, refuses them on the Krea control-branch trainer, refuses them with a full base
    /// fine-tune, and refuses out-of-range / malformed values.
    #[cfg(native_lane)]
    #[test]
    fn preflight_gates_adapter_noise_on_the_trainer_descriptor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, network: &str, key: &str, value: Value| {
            let mut plan = plan_json(dir.path(), kernel, base, network, &[&image]);
            plan["config"]["advanced"][key] = value;
            parse(plan)
        };
        let err = |plan: TrainingPlan| match validate_training_target_config(&plan) {
            Err(WorkerError::InvalidPayload(message)) => message,
            other => panic!("expected an InvalidPayload refusal, got {other:?}"),
        };
        let techniques = [
            (WEIGHT_NOISE_SIGMA_KEY, json!(0.0125), "weight noise"),
            (GRADIENT_NOISE_ETA_KEY, json!(0.01), "gradient noise"),
        ];

        let mut admitted = 0;
        let mut refused = 0;
        for target in sceneworks_core::training::builtin_training_targets()
            .targets
            .into_iter()
            .filter(|target| {
                sceneworks_core::training::target_supports_weight_noise(target)
                    || sceneworks_core::training::target_supports_gradient_noise(target)
                    || target.output_kind
                        == sceneworks_core::training::TrainingOutputKind::ControlBranch
            })
        {
            let kernel = target.kernel.as_str();
            let base = target.base_model.as_str();
            let engine_id = engine_trainer_id_for(kernel, base).expect("routed kernel");
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue; // not registered on this backend (e.g. the candle-only Krea control trainer)
            };
            // The target defaults as this backend's API serves them: a Candle host projects them
            // onto what its trainer executes (no checkpointing or previews for the dense trainers).
            let mut defaults = target.defaults.clone();
            if descriptor.backend == "candle" {
                sceneworks_core::training::apply_candle_training_defaults(kernel, &mut defaults);
            }
            let target_plan = |network: &str, key: &str, technique_value: Value| {
                let mut value = plan_json(dir.path(), kernel, base, network, &[&image]);
                value["target"]["targetId"] = json!(target.id);
                value["target"]["baseModelRepo"] = json!(target.base_model_repo);
                value["config"] = serde_json::to_value(&defaults).expect("target defaults");
                value["config"]["advanced"]["networkType"] = json!(network);
                value["config"]["advanced"][key] = technique_value;
                parse(value)
            };
            let network = if descriptor.supports_lora {
                "lora"
            } else {
                "control"
            };
            // Off is always admitted — the gate must not refuse a plan that does not ask for it.
            for (key, _, _) in techniques.clone() {
                validate_training_target_config(&target_plan(network, key, json!(0)))
                    .unwrap_or_else(|e| panic!("{kernel}/{base}: {key}=0 refused: {e}"));
            }
            let adapter_trainer = sceneworks_core::training::target_supports_weight_noise(&target)
                && sceneworks_core::training::target_supports_gradient_noise(&target);
            assert_eq!(
                descriptor.techniques.weight_noise, adapter_trainer,
                "{engine_id}: trainer weight-noise capability disagrees with the target"
            );
            assert_eq!(
                descriptor.techniques.gradient_noise, adapter_trainer,
                "{engine_id}: trainer gradient-noise capability disagrees with the target"
            );
            for (key, on, name) in techniques.clone() {
                let request = target_plan(network, key, on);
                if adapter_trainer {
                    validate_training_target_config(&request)
                        .unwrap_or_else(|e| panic!("{kernel}/{base}: {name} refused: {e}"));
                    admitted += 1;
                } else {
                    assert!(
                        err(request).contains(&format!("does not support {name}")),
                        "{kernel}/{base}: {name}"
                    );
                    refused += 1;
                }
            }
        }
        assert!(admitted > 0, "at least one adapter trainer is registered");
        if cfg!(not(target_os = "macos")) {
            assert!(
                refused > 0,
                "the candle Krea control trainer must be probed"
            );
        }

        let iris = sceneworks_core::training::iris::iris_generation_target();
        let mut full = plan_json(
            dir.path(),
            &iris.kernel,
            &iris.base_model,
            "full",
            &[&image],
        );
        full["target"]["outputKind"] = json!("base_checkpoint");
        full["target"]["baseModelRepo"] = json!(iris.base_model_repo);
        full["config"] = serde_json::to_value(&iris.defaults).expect("Iris target defaults");
        full["config"]["advanced"]["networkType"] = json!("full");
        validate_training_target_config(&parse(full.clone()))
            .expect("the registered Iris trainer admits a full plan without adapter noise");
        for (key, on, _) in techniques.clone() {
            let mut noisy = full.clone();
            noisy["config"]["advanced"][key] = on;
            let message = err(parse(noisy));
            assert!(
                message.contains(key)
                    && message.contains("cannot be combined with networkType 'full'"),
                "{message}"
            );
        }

        // Out of range / malformed never silently maps to the default.
        for (key, bad) in [
            (WEIGHT_NOISE_SIGMA_KEY, json!(-0.01)),
            (WEIGHT_NOISE_SIGMA_KEY, json!(0.5)),
            (WEIGHT_NOISE_SIGMA_KEY, json!("0.0125")),
            (GRADIENT_NOISE_ETA_KEY, json!(-0.01)),
            (
                GRADIENT_NOISE_ETA_KEY,
                json!(GRADIENT_NOISE_ETA_MAX + 0.001),
            ),
            (GRADIENT_NOISE_ETA_KEY, json!("0.01")),
            (GRADIENT_NOISE_GAMMA_KEY, json!(-0.5)),
            (
                GRADIENT_NOISE_GAMMA_KEY,
                json!(GRADIENT_NOISE_GAMMA_MAX + 0.001),
            ),
            (GRADIENT_NOISE_GAMMA_KEY, json!("0.55")),
        ] {
            assert!(
                err(plan(
                    "z_image_lora",
                    "z_image_turbo",
                    "lora",
                    key,
                    bad.clone()
                ))
                .contains("must be a number between"),
                "{key}={bad}"
            );
        }
    }

    /// sc-2127 (epic 2123): `advanced.resolutionBuckets` reaches the engine's typed
    /// `resolution_buckets` row-for-row; absent stays empty (off), so a legacy plan maps exactly as
    /// before; a malformed list maps fail-closed to a bucket the engine floor refuses.
    #[cfg(native_lane)]
    #[test]
    fn map_training_config_wires_resolution_buckets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        assert!(map_training_config(&parse(value.clone()).config)
            .expect("valid mapped training config")
            .resolution_buckets
            .is_empty());

        let mut bucketed = value;
        bucketed["config"]["advanced"]["resolutionBuckets"] = json!([
            { "resolution": 512, "repeats": 16 },
            { "resolution": 768, "repeats": 4 },
            { "resolution": 1024, "repeats": 1 },
        ]);
        let rb = |resolution, repeats| gen_core::ResolutionBucket {
            resolution,
            repeats,
        };
        assert_eq!(
            map_training_config(&parse(bucketed.clone()).config)
                .expect("valid mapped training config")
                .resolution_buckets,
            vec![rb(512, 16), rb(768, 4), rb(1024, 1)]
        );

        let mut malformed = bucketed;
        malformed["config"]["advanced"]["resolutionBuckets"] =
            json!([{ "resolution": 512, "repeats": 0 }]);
        assert!(map_training_config(&parse(malformed).config).is_err());
        // The worker cap is the engine cap.
        assert_eq!(
            sceneworks_core::training::RESOLUTION_BUCKETS_MAX,
            gen_core::MAX_RESOLUTION_BUCKETS
        );
    }

    // CI_IMPACT: pure plan-to-config mapping, with no files, model load, training, or device work.
    #[cfg(native_lane)]
    #[test]
    fn map_training_config_preserves_cache_geometry_and_memory_limits() {
        let mut config = parse(plan_json(
            Path::new("unused-training-fixture"),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[],
        ))
        .config;
        let defaults = map_training_config(&config).expect("valid mapped training config");
        assert!(defaults.aspect_ratio_buckets.is_empty());
        assert!(defaults.cache_latents);
        assert!(defaults.cache_text_embeddings);
        assert_eq!(defaults.memory_limit_bytes, None);
        assert_eq!(defaults.memory_limit_fraction, None);

        config.advanced.extend(
            json!({
                "aspectRatioBuckets": [
                    { "width": 768, "height": 1024, "repeats": 3 },
                    { "width": 1024, "height": 768, "repeats": 5 }
                ],
                "cacheLatents": false,
                "cacheTextEmbeddings": false,
                "memoryLimitBytes": 9_876_543_210u64,
                "memoryLimitFraction": 0.75
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        let explicit = map_training_config(&config).expect("valid mapped training config");
        assert_eq!(
            explicit.aspect_ratio_buckets,
            vec![
                gen_core::AspectRatioBucket {
                    width: 768,
                    height: 1024,
                    repeats: 3
                },
                gen_core::AspectRatioBucket {
                    width: 1024,
                    height: 768,
                    repeats: 5
                },
            ]
        );
        assert!(!explicit.cache_latents);
        assert!(!explicit.cache_text_embeddings);
        assert_eq!(explicit.memory_limit_bytes, Some(9_876_543_210));
        assert_eq!(explicit.memory_limit_fraction, Some(0.75));
        assert_eq!(explicit.model_options, config.advanced);

        // CI_IMPACT: pure merge compatibility regression; both geometry keys must not silently
        // override one another. The canonical rectangle parser remains covered independently.
        config.advanced.insert(
            "resolutionBuckets".into(),
            json!([{ "width": 512, "height": 768, "repeats": 1 }]),
        );
        assert!(map_training_config(&config).is_err());
        config.advanced.remove("resolutionBuckets");

        config
            .advanced
            .insert("memoryLimitFraction".into(), json!("0.75"));
        assert_eq!(
            map_training_config(&config)
                .expect("valid mapped training config")
                .memory_limit_fraction,
            Some(0.75)
        );
        for value in [json!(1.00000001), json!("1.00000001")] {
            config.advanced.insert("memoryLimitFraction".into(), value);
            assert!(map_training_config(&config)
                .unwrap_err()
                .to_string()
                .contains("memoryLimitFraction"));
        }

        config
            .advanced
            .insert("memoryLimitFraction".into(), json!(0.75));
        config
            .advanced
            .insert("memoryLimitBytes".into(), json!("9876543210"));
        assert_eq!(
            map_training_config(&config)
                .expect("valid mapped training config")
                .memory_limit_bytes,
            Some(9_876_543_210)
        );
        config
            .advanced
            .insert("aspectRatioBuckets".into(), json!([{ "width": "invalid" }]));
        config.advanced.insert("memoryLimitBytes".into(), json!(-1));
        config
            .advanced
            .insert("memoryLimitFraction".into(), json!("invalid"));
        assert!(map_training_config(&config)
            .unwrap_err()
            .to_string()
            .contains("memoryLimitBytes"));
    }

    /// sc-2127 (epic 2123 E3): the shared dry/real preflight refuses a malformed bucket list, and
    /// refuses a well-formed one exactly when the active trainer's descriptor does not declare
    /// `techniques.resolution_buckets` (admitted where it does).
    #[cfg(native_lane)]
    #[test]
    fn preflight_refuses_resolution_buckets_the_trainer_cannot_honor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, buckets: Value| {
            let mut value = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            value["config"]["advanced"]["resolutionBuckets"] = buckets;
            parse(value)
        };
        let err = |plan: TrainingPlan| match validate_training_target_config(&plan) {
            Err(WorkerError::InvalidPayload(message)) => message,
            other => panic!("expected an InvalidPayload refusal, got {other:?}"),
        };
        let good = json!([
            { "resolution": 512, "repeats": 2 },
            { "resolution": 1024, "repeats": 1 },
        ]);
        // Image LoRA trainers declare buckets on both backends; LTX-2.5 trains on prepared latent
        // packs with no spatial edge, so it declares none and must refuse.
        for (kernel, base, expected) in [
            ("z_image_lora", "z_image_turbo", true),
            ("sdxl_lora", "sdxl", true),
            ("ltx_mlx_lora", "ltx_2_5", false),
        ] {
            let declared = crate::inference_runtime::trainer_descriptor(
                engine_trainer_id_for(kernel, base).expect("native trainer"),
            )
            .expect("trainer registered")
            .techniques
            .resolution_buckets;
            assert_eq!(declared, expected, "{base} bucket declaration");
            let bucketed = plan(kernel, base, good.clone());
            if declared {
                validate_training_target_config(&bucketed)
                    .unwrap_or_else(|e| panic!("{base} declares buckets but refused them: {e:?}"));
            } else {
                assert!(
                    err(bucketed).contains("does not support multi-resolution buckets"),
                    "{base}"
                );
            }
        }

        // Malformed lists never silently map to a single-resolution run.
        for bad in [
            json!([]),
            json!([{ "resolution": 512, "repeats": 0 }]),
            json!([{ "resolution": 512, "repeats": -1 }]),
            json!([{ "resolution": 500, "repeats": 1 }]),
            json!("512"),
        ] {
            assert!(
                err(plan("z_image_lora", "z_image_turbo", bad.clone()))
                    .contains("resolutionBuckets"),
                "{bad}"
            );
        }
    }

    /// sc-2125 / sc-24830 (epic 2123 E3): the shared dry/real preflight refuses depth anchoring on a
    /// trainer whose descriptor does not declare it (the Krea ControlNet branch), refuses malformed
    /// values naming the key, and admits it where the active runtime's trainer declares it — SDXL,
    /// Z-Image and Mage on both backends. Mutation: drop the `descriptor.techniques.depth_anchoring`
    /// check ⇒ the Krea ControlNet refusal no longer names unsupported depth anchoring ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn preflight_refuses_depth_anchoring_the_trainer_cannot_honor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, extra: &[(&str, Value)]| {
            let mut value = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            for (key, v) in extra {
                value["config"]["advanced"][*key] = v.clone();
            }
            parse(value)
        };
        let err = |plan: TrainingPlan| match validate_training_target_config(&plan) {
            Err(WorkerError::InvalidPayload(message)) => message,
            other => panic!("expected an InvalidPayload refusal, got {other:?}"),
        };
        let on = [("depthAnchoringWeight", json!(0.1))];

        // Off is always admitted.
        assert!(validate_training_target_config(&plan("sdxl_lora", "sdxl", &[])).is_ok());
        assert!(validate_training_target_config(&plan(
            "sdxl_lora",
            "sdxl",
            &[("depthAnchoringWeight", json!(0))]
        ))
        .is_ok());

        // The Krea ControlNet branch trains no x0-decodable LoRA. It is a Candle-only trainer (not
        // registered in the MLX runtime); where it is registered its control request is refused.
        let control_on = [
            ("depthAnchoringWeight", json!(0.1)),
            ("networkType", json!("control")),
        ];
        let control = err(plan("krea_control", "krea_2_raw", &control_on));
        if crate::inference_runtime::trainer_descriptor("krea_2_control").is_some() {
            assert!(
                control.contains("does not support depth anchoring"),
                "{control}"
            );
            assert!(validate_training_target_config(&plan(
                "krea_control",
                "krea_2_raw",
                &[("networkType", json!("control"))]
            ))
            .is_ok());
        } else {
            assert!(control.contains("not registered"), "{control}");
        }

        // Every LoRA trainer declares it on both backends (sc-24830): SDXL (TAESDXL), Z-Image
        // (TAEF1) are admitted on the active runtime.
        for (kernel, base) in [("sdxl_lora", "sdxl"), ("z_image_lora", "z_image_turbo")] {
            validate_training_target_config(&plan(kernel, base, &on))
                .unwrap_or_else(|e| panic!("{kernel}: {e:?}"));
        }

        // Malformed values never silently map to off — each is refused naming its key.
        for (key, bad) in [
            ("depthAnchoringWeight", json!(-0.1)),
            ("depthAnchoringWeight", json!("0.1")),
            ("depthAnchoringModel", json!("giant")),
            ("depthAnchoringMaxT", json!(1.5)),
            ("depthAnchoringEvery", json!(0)),
        ] {
            let message = err(plan("z_image_lora", "z_image_turbo", &[(key, bad.clone())]));
            assert!(message.contains(key), "{key}={bad}: {message}");
        }
    }

    /// Lay down a fake installed HF snapshot file (`models--<org>--<name>/snapshots/<rev>/<file>`)
    /// under `hub` and return the snapshot directory.
    #[cfg(native_lane)]
    fn fake_snapshot(hub: &Path, repo: &str, revision: &str, file: &str) -> PathBuf {
        let snapshot = hub
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(snapshot.join(file).parent().unwrap()).unwrap();
        std::fs::write(snapshot.join(file), b"weights").unwrap();
        snapshot
    }

    /// sc-24830: each family's depth-anchoring plan hands the trainer ITS x0 decoder — the
    /// installed snapshot of the family's tiny decoder at the pinned revision (a decoder file in a
    /// repo subdirectory included), or, for Mage-Flow (no tiny decoder, decodes through its own
    /// VAE), no directory at all. A missing decoder is refused naming it.
    /// Mutation: map every trainer to TAEF1 in `x0_decoder_for_trainer` ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn depth_anchoring_resolves_each_familys_x0_decoder() {
        use sceneworks_core::training::depth_anchoring::{
            DEPTH_ANYTHING_V2_MODELS, TAELTX2_3_MODEL, TAEQI2_1_MODEL, TAESD3_MODEL, TAESDXL_MODEL,
            TAEW2_1_MODEL, TAEW2_2_MODEL,
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let settings = test_settings(dir.path());
        let small = &DEPTH_ANYTHING_V2_MODELS[0];
        fake_snapshot(&hub, small.repo, small.revision, small.file);
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str| {
            let mut value = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            value["config"]["advanced"]["depthAnchoringWeight"] = json!(0.1);
            parse(value)
        };
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        for (kernel, base, model) in [
            ("sdxl_lora", "sdxl", &TAESDXL_MODEL),
            ("sd3_lora", "sd3_5_large", &TAESD3_MODEL),
            ("wan_moe_lora", "wan_2_2_t2v_14b", &TAEW2_1_MODEL),
            ("wan_lora", "wan_2_2", &TAEW2_2_MODEL),
            ("ltx_mlx_lora", "ltx_2_3", &TAELTX2_3_MODEL),
            ("qwen_image_2_1_lora", "qwen_image_2_1", &TAEQI2_1_MODEL),
        ] {
            let plan = plan(kernel, base);
            let mut config =
                map_training_config(&plan.config).expect("valid mapped training config");
            match apply_depth_anchoring(&settings, &plan, &mut config) {
                Err(WorkerError::InvalidPayload(message)) => {
                    assert!(message.contains(model.id), "{kernel}: {message}")
                }
                other => panic!("{kernel}: expected a not-installed refusal, got {other:?}"),
            }
            let snapshot = fake_snapshot(&hub, model.repo, model.revision, model.file);
            let mut config =
                map_training_config(&plan.config).expect("valid mapped training config");
            apply_depth_anchoring(&settings, &plan, &mut config).unwrap();
            assert_eq!(
                canon(config.perceptual_decoder_dir.as_ref().unwrap()),
                canon(&snapshot),
                "{kernel}"
            );
        }
    }

    /// sc-25213 (d): the plan's `trainingAdapterVersion` maps to the right installed adapter file —
    /// `v1` → `…_v1.safetensors`; `v2`, the presets' `v2-default` and blank → `…_v2.safetensors` —
    /// handed to the trainer as `training_adapter`; a missing file is refused naming the catalog
    /// model to install; an unknown version is refused naming the field; no adapter keys leave
    /// the config untouched. Mutations: map `v2-default` to v1 ⇒ red; resolve the directory without
    /// the file check ⇒ the missing-file case resolves ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn training_adapter_version_maps_to_the_installed_file() {
        use sceneworks_core::training::training_adapter::{
            ZIMAGE_TURBO_TRAINING_ADAPTER_V1 as V1, ZIMAGE_TURBO_TRAINING_ADAPTER_V2 as V2,
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |version: Option<&str>| {
            let mut value = plan_json(
                dir.path(),
                "z_image_lora",
                "z_image_turbo",
                "lora",
                &[&image],
            );
            let advanced = &mut value["config"]["advanced"];
            advanced["trainingAdapterRepo"] = json!("ostris/zimage_turbo_training_adapter");
            if let Some(version) = version {
                advanced["trainingAdapterVersion"] = json!(version);
            }
            parse(value)
        };
        let resolve = |plan: &TrainingPlan| {
            let mut config = map_training_config(&plan.config)?;
            apply_training_adapter(&settings, plan, &mut config).map(|()| config.training_adapter)
        };

        // Nothing installed yet: a named refusal, never a bare-base run.
        match resolve(&plan(Some("v2-default"))) {
            Err(WorkerError::InvalidPayload(message)) => {
                assert!(
                    message.contains(V2.id) && message.contains("not installed"),
                    "{message}"
                )
            }
            other => panic!("expected a not-installed refusal, got {other:?}"),
        }
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        let v1 = fake_snapshot(&hub, V1.repo, V1.revision, V1.file).join(V1.file);
        // Same snapshot dir: v2's file is still missing ⇒ still refused.
        assert!(resolve(&plan(Some("v2"))).is_err());
        let v2 = fake_snapshot(&hub, V2.repo, V2.revision, V2.file).join(V2.file);
        for (version, want) in [
            (Some("v1"), &v1),
            (Some("V1"), &v1),
            (Some("v2"), &v2),
            (Some("v2-default"), &v2),
            (Some(""), &v2),
            (None, &v2),
        ] {
            let got = resolve(&plan(version))
                .unwrap()
                .expect("an adapter plan sets the path");
            assert_eq!(canon(&got), canon(want), "{version:?}");
        }

        match resolve(&plan(Some("v3"))) {
            Err(WorkerError::InvalidPayload(message)) => {
                assert!(message.contains("trainingAdapterVersion"), "{message}")
            }
            other => panic!("expected an unknown-version refusal, got {other:?}"),
        }

        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        value["config"]["advanced"]
            .as_object_mut()
            .unwrap()
            .retain(|key, _| !key.starts_with("trainingAdapter"));
        let off = parse(value);
        assert_eq!(resolve(&off).unwrap(), None);
    }

    /// SW-F369: a MiniMax-H3-Image plan's adapter — ostris' (the presets' default) or Fizgig's —
    /// (`v1`, or blank: each repo's only version) maps to its installed `.safetensors` and is
    /// handed to the trainer as `training_adapter`; missing, it is refused naming the catalog model
    /// to install; `v2` (a Z-Image version) is refused naming the field. Mutation: drop either H3
    /// family from `TRAINING_ADAPTER_FAMILIES` ⇒ its resolves are field errors ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn minimax_h3_image_training_adapter_maps_to_the_installed_file() {
        use sceneworks_core::training::training_adapter::{
            MINIMAX_H3_IMAGE_OSTRIS_TRAINING_ADAPTER_V1, MINIMAX_H3_IMAGE_TRAINING_ADAPTER_V1,
        };
        for h3 in [
            MINIMAX_H3_IMAGE_OSTRIS_TRAINING_ADAPTER_V1,
            MINIMAX_H3_IMAGE_TRAINING_ADAPTER_V1,
        ] {
            minimax_h3_image_training_adapter_maps(h3);
        }
    }

    #[cfg(native_lane)]
    fn minimax_h3_image_training_adapter_maps(
        h3: sceneworks_core::training::depth_anchoring::AuxTrainingModel,
    ) {
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |version: Option<&str>| {
            let mut value = plan_json(
                dir.path(),
                "minimax_h3_image_lora",
                "minimax_h3_image",
                "lora",
                &[&image],
            );
            let advanced = &mut value["config"]["advanced"];
            advanced["trainingAdapterRepo"] = json!(h3.repo);
            if let Some(version) = version {
                advanced["trainingAdapterVersion"] = json!(version);
            }
            parse(value)
        };
        let resolve = |plan: &TrainingPlan| {
            let mut config = map_training_config(&plan.config)?;
            apply_training_adapter(&settings, plan, &mut config).map(|()| config.training_adapter)
        };
        match resolve(&plan(Some("v1"))) {
            Err(WorkerError::InvalidPayload(message)) => {
                assert!(
                    message.contains(h3.id) && message.contains("not installed"),
                    "{message}"
                )
            }
            other => panic!("expected a not-installed refusal, got {other:?}"),
        }
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        let want = fake_snapshot(&hub, h3.repo, h3.revision, h3.file).join(h3.file);
        for version in [Some("v1"), Some(""), None] {
            let got = resolve(&plan(version))
                .unwrap()
                .expect("an adapter plan sets the path");
            assert_eq!(canon(&got), canon(&want), "{version:?}");
        }
        match resolve(&plan(Some("v2"))) {
            Err(WorkerError::InvalidPayload(message)) => {
                assert!(message.contains("trainingAdapterVersion"), "{message}")
            }
            other => panic!("expected an unknown-version refusal, got {other:?}"),
        }
    }

    /// sc-2125: an enabled depth-anchoring plan maps onto the engine's typed config — schedule,
    /// model size — and resolves the TAEF1 decoder and the selected Depth-Anything-V2 from the
    /// installed library at their pinned revisions; a missing (or wrong-revision) checkpoint is
    /// refused naming the catalog model to install; off leaves the config untouched. Mutation:
    /// resolve with the unpinned `huggingface_snapshot_dir` ⇒ the wrong-revision case resolves ⇒
    /// red.
    #[cfg(native_lane)]
    #[test]
    fn depth_anchoring_maps_the_schedule_and_resolves_installed_aux_models() {
        use sceneworks_core::training::depth_anchoring::{DEPTH_ANYTHING_V2_MODELS, TAEF1_MODEL};
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        let off_plan = parse(value.clone());
        for (key, v) in [
            ("depthAnchoringWeight", json!(0.05)),
            ("depthAnchoringModel", json!("base")),
            ("depthAnchoringMinT", json!(0.2)),
            ("depthAnchoringMaxT", json!(0.9)),
            ("depthAnchoringEvery", json!(3)),
        ] {
            value["config"]["advanced"][key] = v;
        }
        let plan = parse(value);
        let refusal = |plan: &TrainingPlan| {
            let mut config =
                map_training_config(&plan.config).expect("valid mapped training config");
            match apply_depth_anchoring(&settings, plan, &mut config) {
                Err(WorkerError::InvalidPayload(message)) => message,
                other => panic!("expected a not-installed refusal, got {other:?}"),
            }
        };

        // Off: untouched, and nothing needs to be installed.
        let mut config =
            map_training_config(&off_plan.config).expect("valid mapped training config");
        apply_depth_anchoring(&settings, &off_plan, &mut config).unwrap();
        assert!(!config.depth_anchoring.schedule.is_enabled());
        assert_eq!(config.perceptual_decoder_dir, None);
        assert_eq!(config.depth_anchoring.model_dir, None);

        // Nothing installed ⇒ the decoder is named first.
        assert!(refusal(&plan).contains(TAEF1_MODEL.id));
        let taef1 = fake_snapshot(
            &hub,
            TAEF1_MODEL.repo,
            TAEF1_MODEL.revision,
            TAEF1_MODEL.file,
        );
        let base = &DEPTH_ANYTHING_V2_MODELS[1];
        assert!(refusal(&plan).contains(base.id));
        // The wrong revision of the right repo does not count as installed.
        fake_snapshot(
            &hub,
            base.repo,
            "0123456789abcdef0123456789abcdef01234567",
            base.file,
        );
        assert!(refusal(&plan).contains(base.id));
        let da2 = fake_snapshot(&hub, base.repo, base.revision, base.file);

        let mut config = map_training_config(&plan.config).expect("valid mapped training config");
        apply_depth_anchoring(&settings, &plan, &mut config).unwrap();
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        assert_eq!(
            canon(config.perceptual_decoder_dir.as_ref().unwrap()),
            canon(&taef1)
        );
        assert_eq!(
            canon(config.depth_anchoring.model_dir.as_ref().unwrap()),
            canon(&da2)
        );
        assert_eq!(
            config.depth_anchoring.model_size,
            gen_core::DepthModelSize::Base
        );
        assert_eq!(
            config.depth_anchoring.schedule,
            gen_core::AuxLossSchedule {
                weight: 0.05,
                t_min: 0.2,
                t_max: 0.9,
                every_n: 3,
            }
        );

        // DA2 Small resolves through the same pinned catalog install (no job-time side cache).
        let mut small = plan.clone();
        small
            .config
            .advanced
            .insert("depthAnchoringModel".to_owned(), json!("small"));
        let small_model = &DEPTH_ANYTHING_V2_MODELS[0];
        assert!(refusal(&small).contains(small_model.id));
        let small_dir = fake_snapshot(
            &hub,
            small_model.repo,
            small_model.revision,
            small_model.file,
        );
        let mut config = map_training_config(&small.config).expect("valid mapped training config");
        apply_depth_anchoring(&settings, &small, &mut config).unwrap();
        assert_eq!(
            canon(config.depth_anchoring.model_dir.as_ref().unwrap()),
            canon(&small_dir)
        );
    }

    /// sc-24832: the worker preflight refuses an enabled body loss on a trainer whose descriptor
    /// does not declare it, a loss whose frozen model is not cataloged, and malformed values
    /// (naming the key); it admits the proportion loss where the active runtime's trainer declares
    /// it (Z-Image on MLX). Mutation: drop the per-loss `declared` check ⇒ the SDXL case is
    /// admitted ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn preflight_refuses_body_losses_the_trainer_cannot_honor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, extra: &[(&str, Value)]| {
            let mut value = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            for (key, v) in extra {
                value["config"]["advanced"][*key] = v.clone();
            }
            parse(value)
        };
        let err = |plan: TrainingPlan| match validate_training_target_config(&plan) {
            Err(WorkerError::InvalidPayload(message)) => message,
            other => panic!("expected an InvalidPayload refusal, got {other:?}"),
        };
        let on = [("bodyProportionWeight", json!(0.1))];
        assert!(validate_training_target_config(&plan(
            "sdxl_lora",
            "sdxl",
            &[("bodyProportionWeight", json!(0))]
        ))
        .is_ok());
        let sdxl_declares = crate::inference_runtime::trainer_descriptor("sdxl")
            .map(|d| d.techniques.body_proportion_loss)
            .unwrap_or(false);
        if !sdxl_declares {
            assert!(err(plan("sdxl_lora", "sdxl", &on))
                .contains("does not support the body proportion loss"));
        }
        let declared = crate::inference_runtime::trainer_descriptor("z_image_turbo")
            .expect("z_image_turbo trainer registered")
            .techniques;
        let z_image = plan("z_image_lora", "z_image_turbo", &on);
        if declared.body_proportion_loss {
            validate_training_target_config(&z_image).expect("a declaring Z-Image admits it");
        } else {
            assert!(err(z_image).contains("does not support the body proportion loss"));
        }
        // Shape/normal follow the descriptor too (their models are cataloged).
        for (key, declared) in [
            ("bodyShapeWeight", declared.body_shape_loss),
            ("normalWeight", declared.normal_loss),
        ] {
            let p = plan("z_image_lora", "z_image_turbo", &[(key, json!(0.1))]);
            if declared {
                validate_training_target_config(&p).unwrap_or_else(|e| panic!("{key}: {e:?}"));
            } else {
                assert!(err(p).contains("does not support the"), "{key}");
            }
        }
        for (key, bad) in [
            ("bodyProportionWeight", json!(-0.1)),
            ("bodyShapeMaxT", json!(1.5)),
            ("normalEvery", json!(0)),
            ("bodyShapeMinCos", json!("x")),
        ] {
            let message = err(plan("z_image_lora", "z_image_turbo", &[(key, bad.clone())]));
            assert!(message.contains(key), "{key}={bad}: {message}");
        }
    }
    /// sc-24831 (S1 mechanism): the catalog's `supportsIdentityLoss` / `supportsFaceLandmarkLoss`
    /// flags equal the linked trainer descriptor's `techniques.identity_loss` /
    /// `techniques.face_landmark_loss` for every target this runtime trains — the static builtin
    /// catalog against the active platform's descriptors — and a declaring trainer always resolves
    /// an x0 decoder source. Mutations: stop deriving either flag from depth anchoring ⇒ red; set it
    /// on a target whose trainer does not declare it ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn catalog_face_loss_flags_match_the_linked_trainer_descriptors() {
        use sceneworks_core::training::face_losses::{
            target_supports_face_landmark_loss, target_supports_identity_loss,
        };
        let mut checked = 0;
        for target in sceneworks_core::training::builtin_training_targets().targets {
            let Some(engine_id) = engine_trainer_id_for(&target.kernel, &target.base_model) else {
                continue;
            };
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue;
            };
            if descriptor.techniques.identity_loss || descriptor.techniques.face_landmark_loss {
                assert!(
                    x0_decoder_for_trainer(engine_id).is_some(),
                    "{} ({engine_id}) declares a face loss but has no x0 decoder source",
                    target.id
                );
            }
            assert_eq!(
                target_supports_identity_loss(&target),
                descriptor.techniques.identity_loss,
                "{} ({engine_id}): catalog supportsIdentityLoss disagrees with the trainer \
                 descriptor",
                target.id
            );
            assert_eq!(
                target_supports_face_landmark_loss(&target),
                descriptor.techniques.face_landmark_loss,
                "{} ({engine_id}): catalog supportsFaceLandmarkLoss disagrees with the trainer \
                 descriptor",
                target.id
            );
            checked += 1;
        }
        assert!(
            checked > 0,
            "no builtin target resolved to a linked trainer"
        );
    }
    /// sc-24833 (S1 mechanism): the catalog's `supportsVaeAnchorLoss` / `supportsLatentLpipsLoss`
    /// flags must equal the linked trainer descriptor's `techniques.vae_anchor_loss` /
    /// `techniques.latent_lpips_loss` for every target this runtime can train (static per-target
    /// flags, identical on both platforms, compared with the active platform's descriptors); and a
    /// target advertising the decoded-x0 VAE anchor must have an x0 decoder. Mutation: drop a target
    /// from `VAE_ANCHOR_TARGETS` / `LATENT_LPIPS_TARGETS` (or add `krea_2_control`) ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn catalog_latent_perceptual_flags_match_the_linked_trainer_descriptors() {
        use sceneworks_core::training::latent_perceptual::target_supports;
        let mut checked = 0;
        for target in sceneworks_core::training::builtin_training_targets().targets {
            let Some(engine_id) = engine_trainer_id_for(&target.kernel, &target.base_model) else {
                continue;
            };
            let Some(descriptor) = crate::inference_runtime::trainer_descriptor(engine_id) else {
                continue;
            };
            if target_supports(&VAE_ANCHOR, &target) {
                assert!(
                    x0_decoder_for_trainer(engine_id).is_some(),
                    "{} ({engine_id}) advertises the VAE anchor without an x0 decoder",
                    target.id
                );
            }
            for (spec, declared) in [
                (&VAE_ANCHOR, descriptor.techniques.vae_anchor_loss),
                (&LATENT_LPIPS, descriptor.techniques.latent_lpips_loss),
            ] {
                assert_eq!(
                    target_supports(spec, &target),
                    declared,
                    "{} ({engine_id}): catalog {} disagrees with the trainer descriptor",
                    target.id,
                    spec.support_limit
                );
            }
            checked += 1;
        }
        assert!(
            checked > 0,
            "no builtin target resolved to a linked trainer"
        );
    }

    /// sc-24831 (E3): the shared dry/real preflight refuses a face loss on a trainer whose
    /// descriptor does not declare it (the Krea ControlNet branch, where registered), refuses
    /// malformed values naming the key, and admits both losses on every LoRA trainer the active
    /// runtime registers (SDXL, Z-Image, Mage). Mutation: drop the `declared` check ⇒ the control
    /// case is admitted ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn preflight_refuses_face_losses_the_trainer_cannot_honor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, extra: &[(&str, Value)]| {
            let mut value = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            for (key, v) in extra {
                value["config"]["advanced"][*key] = v.clone();
            }
            parse(value)
        };
        let err = |plan: TrainingPlan| match validate_training_target_config(&plan) {
            Err(WorkerError::InvalidPayload(message)) => message,
            other => panic!("expected an InvalidPayload refusal, got {other:?}"),
        };
        let identity = [("identityLossWeight", json!(0.1))];
        let landmark = [("faceLandmarkLossWeight", json!(0.1))];

        assert!(validate_training_target_config(&plan(
            "sdxl_lora",
            "sdxl",
            &[("identityLossWeight", json!(0))]
        ))
        .is_ok());
        for (key, name) in [
            ("identityLossWeight", "the identity loss"),
            ("faceLandmarkLossWeight", "the face-landmark loss"),
        ] {
            let control_on = [(key, json!(0.1)), ("networkType", json!("control"))];
            let control = err(plan("krea_control", "krea_2_raw", &control_on));
            if crate::inference_runtime::trainer_descriptor("krea_2_control").is_some() {
                assert!(
                    control.contains(&format!("does not support {name}")),
                    "{control}"
                );
            } else {
                assert!(control.contains("not registered"), "{control}");
            }
        }
        for (kernel, base) in [("sdxl_lora", "sdxl"), ("z_image_lora", "z_image_turbo")] {
            for on in [&identity, &landmark] {
                validate_training_target_config(&plan(kernel, base, on))
                    .unwrap_or_else(|e| panic!("{kernel}: {e:?}"));
            }
        }

        for (key, bad) in [
            ("identityLossWeight", json!(-0.1)),
            ("identityLossWeight", json!(1.5)),
            ("identityLossMinCos", json!(1.5)),
            ("identityLossReference", json!("random")),
            ("identityLossMaxT", json!(2)),
            ("identityLossEvery", json!(0)),
            ("faceLandmarkLossWeight", json!("0.1")),
            ("faceLandmarkLossEvery", json!(17)),
        ] {
            let message = err(plan("z_image_lora", "z_image_turbo", &[(key, bad.clone())]));
            assert!(message.contains(key), "{key}={bad}: {message}");
        }
    }

    /// sc-24832: an enabled body-loss plan maps onto the engine's typed `BodyLossesConfig` — per-loss
    /// schedules with upstream's default windows, the knobs — and resolves the tiny decoder and
    /// ViTPose+ from the installed library at their pinned revisions; a missing (or wrong-revision)
    /// checkpoint is refused naming the catalog model; an enabled loss whose model is not cataloged
    /// is refused; off leaves the config untouched. Mutation: drop `pose_model_dir` resolution
    /// (`None`) ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn body_losses_map_the_schedules_and_resolve_installed_aux_models() {
        use sceneworks_core::training::body_losses::VITPOSE_PLUS_BASE_MODEL;
        use sceneworks_core::training::depth_anchoring::TAEF1_MODEL;
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        let off_plan = parse(value.clone());
        for (key, v) in [
            ("bodyProportionWeight", json!(0.15)),
            ("bodyProportionIncludeHead", json!(true)),
            ("bodyProportionEvery", json!(1)),
        ] {
            value["config"]["advanced"][key] = v;
        }
        let plan = parse(value);
        let refusal = |plan: &TrainingPlan| {
            let mut config =
                map_training_config(&plan.config).expect("valid mapped training config");
            match apply_body_losses(&settings, plan, &mut config) {
                Err(WorkerError::InvalidPayload(message)) => message,
                other => panic!("expected a refusal, got {other:?}"),
            }
        };

        let mut config =
            map_training_config(&off_plan.config).expect("valid mapped training config");
        apply_body_losses(&settings, &off_plan, &mut config).unwrap();
        assert!(!config.body_losses.any_enabled());
        assert_eq!(config.body_losses.pose_model_dir, None);
        assert_eq!(config.perceptual_decoder_dir, None);

        assert!(refusal(&plan).contains(TAEF1_MODEL.id));
        let taef1 = fake_snapshot(
            &hub,
            TAEF1_MODEL.repo,
            TAEF1_MODEL.revision,
            TAEF1_MODEL.file,
        );
        assert!(refusal(&plan).contains(VITPOSE_PLUS_BASE_MODEL.id));
        fake_snapshot(
            &hub,
            VITPOSE_PLUS_BASE_MODEL.repo,
            "0123456789abcdef0123456789abcdef01234567",
            VITPOSE_PLUS_BASE_MODEL.file,
        );
        assert!(refusal(&plan).contains(VITPOSE_PLUS_BASE_MODEL.id));
        let vitpose = fake_snapshot(
            &hub,
            VITPOSE_PLUS_BASE_MODEL.repo,
            VITPOSE_PLUS_BASE_MODEL.revision,
            VITPOSE_PLUS_BASE_MODEL.file,
        );

        let mut config = map_training_config(&plan.config).expect("valid mapped training config");
        apply_body_losses(&settings, &plan, &mut config).unwrap();
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        assert_eq!(
            canon(config.perceptual_decoder_dir.as_ref().unwrap()),
            canon(&taef1)
        );
        let body = &config.body_losses;
        assert_eq!(
            canon(body.pose_model_dir.as_ref().unwrap()),
            canon(&vitpose)
        );
        assert_eq!(
            body.proportion,
            gen_core::AuxLossSchedule {
                weight: 0.15,
                t_min: 0.0,
                t_max: 0.5,
                every_n: 1,
            }
        );
        assert!(body.include_head);
        assert!(!body.shape.is_enabled() && !body.normal.is_enabled());
        assert_eq!(body.shape_model_dir, None);
        assert_eq!(body.normal_model_dir, None);

        // Shape + normal resolve their own models at the pinned revisions (missing ⇒ named).
        use sceneworks_core::training::body_losses::{
            HYBRIK_RESNET34_MODEL, SAPIENS_NORMAL_0_3B_MODEL,
        };
        let mut all = plan.clone();
        for (key, v) in [
            ("bodyShapeWeight", json!(0.2)),
            ("bodyShapeMinCos", json!(0.5)),
            ("normalWeight", json!(0.3)),
            ("normalRestrictToSubject", json!(true)),
        ] {
            all.config.advanced.insert(key.to_owned(), v);
        }
        assert!(refusal(&all).contains(HYBRIK_RESNET34_MODEL.id));
        let hybrik = fake_snapshot(
            &hub,
            HYBRIK_RESNET34_MODEL.repo,
            HYBRIK_RESNET34_MODEL.revision,
            HYBRIK_RESNET34_MODEL.file,
        );
        assert!(refusal(&all).contains(SAPIENS_NORMAL_0_3B_MODEL.id));
        let sapiens = fake_snapshot(
            &hub,
            SAPIENS_NORMAL_0_3B_MODEL.repo,
            SAPIENS_NORMAL_0_3B_MODEL.revision,
            SAPIENS_NORMAL_0_3B_MODEL.file,
        );
        let mut config = map_training_config(&all.config).expect("valid mapped training config");
        apply_body_losses(&settings, &all, &mut config).unwrap();
        let body = &config.body_losses;
        assert_eq!(
            canon(body.shape_model_dir.as_ref().unwrap()),
            canon(&hybrik)
        );
        assert_eq!(
            canon(body.normal_model_dir.as_ref().unwrap()),
            canon(&sapiens)
        );
        assert_eq!(
            (body.shape.weight, body.shape.t_min, body.shape.t_max),
            (0.2, 0.4, 0.8)
        );
        assert_eq!(body.shape_min_cos, 0.5);
        assert_eq!(body.normal.weight, 0.3);
        assert!(body.normal_restrict_to_subject);
    }
    /// sc-24831: an enabled identity loss maps onto the engine's typed config (schedule, gate,
    /// reference mode) and resolves the TAEF1 decoder and the `instantid_face_stack` bundle from the
    /// installed library at its pinned revision, requiring BOTH files; a missing / wrong-revision /
    /// half-installed bundle is refused naming the catalog model; an enabled landmark loss maps its
    /// schedule and resolves the pinned FaceMesh-v2 (refused naming it until installed); off leaves
    /// the config untouched. Mutations: skip the ArcFace file check ⇒ the half-installed case
    /// resolves ⇒ red; drop the `min_cos` mapping ⇒ red; resolve the landmark model from the face
    /// stack ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn identity_loss_maps_the_schedule_and_resolves_the_installed_face_stack() {
        use sceneworks_core::training::depth_anchoring::TAEF1_MODEL;
        use sceneworks_core::training::face_losses::{FACE_STACK_ARCFACE, FACE_STACK_SCRFD};
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        let off_plan = parse(value.clone());
        for (key, v) in [
            ("identityLossWeight", json!(0.05)),
            ("identityLossMinT", json!(0.1)),
            ("identityLossMaxT", json!(0.8)),
            ("identityLossEvery", json!(1)),
            ("identityLossMinCos", json!(0.35)),
            ("identityLossReference", json!("per_image")),
        ] {
            value["config"]["advanced"][key] = v;
        }
        let plan = parse(value.clone());
        let refusal = |plan: &TrainingPlan| {
            let mut config =
                map_training_config(&plan.config).expect("valid mapped training config");
            match apply_face_losses(&settings, plan, &mut config) {
                Err(WorkerError::InvalidPayload(message)) => message,
                other => panic!("expected a refusal, got {other:?}"),
            }
        };

        let mut config =
            map_training_config(&off_plan.config).expect("valid mapped training config");
        apply_face_losses(&settings, &off_plan, &mut config).unwrap();
        assert!(!config.identity_loss.schedule.is_enabled());
        assert_eq!(config.face_analysis_dir, None);

        assert!(refusal(&plan).contains(TAEF1_MODEL.id));
        fake_snapshot(
            &hub,
            TAEF1_MODEL.repo,
            TAEF1_MODEL.revision,
            TAEF1_MODEL.file,
        );
        assert!(refusal(&plan).contains(FACE_STACK_SCRFD.id));
        fake_snapshot(
            &hub,
            FACE_STACK_SCRFD.repo,
            "0123456789abcdef0123456789abcdef01234567",
            FACE_STACK_SCRFD.file,
        );
        assert!(refusal(&plan).contains(FACE_STACK_SCRFD.id));
        let stack = fake_snapshot(
            &hub,
            FACE_STACK_SCRFD.repo,
            FACE_STACK_SCRFD.revision,
            FACE_STACK_SCRFD.file,
        );
        // Half installed (no ArcFace file) is not installed.
        assert!(refusal(&plan).contains(FACE_STACK_ARCFACE.id));
        std::fs::write(stack.join(FACE_STACK_ARCFACE.file), b"weights").unwrap();

        let mut config = map_training_config(&plan.config).expect("valid mapped training config");
        apply_face_losses(&settings, &plan, &mut config).unwrap();
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        assert_eq!(
            canon(config.face_analysis_dir.as_ref().unwrap()),
            canon(&stack)
        );
        assert!(config.perceptual_decoder_dir.is_some());
        assert_eq!(
            config.identity_loss,
            gen_core::IdentityLossConfig {
                schedule: gen_core::AuxLossSchedule {
                    weight: 0.05,
                    t_min: 0.1,
                    t_max: 0.8,
                    every_n: 1,
                },
                min_cos: 0.35,
                reference_mode: gen_core::IdentityReferenceMode::PerImage,
            }
        );

        // Landmark loss on top: refused naming FaceMesh-v2 until it is installed, then mapped.
        use sceneworks_core::training::face_losses::FACEMESH_V2_MODEL;
        value["config"]["advanced"]["faceLandmarkLossWeight"] = json!(0.2);
        value["config"]["advanced"]["faceLandmarkLossEvery"] = json!(4);
        let both = parse(value);
        assert!(refusal(&both).contains(FACEMESH_V2_MODEL.id));
        let mesh = fake_snapshot(
            &hub,
            FACEMESH_V2_MODEL.repo,
            FACEMESH_V2_MODEL.revision,
            FACEMESH_V2_MODEL.file,
        );
        let mut config = map_training_config(&both.config).expect("valid mapped training config");
        apply_face_losses(&settings, &both, &mut config).unwrap();
        assert_eq!(
            canon(config.face_landmark_loss.model_dir.as_ref().unwrap()),
            canon(&mesh)
        );
        assert_eq!(
            config.face_landmark_loss.schedule,
            gen_core::AuxLossSchedule {
                weight: 0.2,
                t_min: 0.0,
                t_max: 0.5,
                every_n: 4,
            }
        );
        assert_eq!(
            canon(config.face_analysis_dir.as_ref().unwrap()),
            canon(&stack)
        );
    }
    /// sc-24833 (epic 2123 E3): the shared dry/real preflight refuses each latent-perceptual loss on
    /// a trainer whose descriptor does not declare it, refuses malformed values naming the key, and
    /// admits it where the trainer declares it (Z-Image both; Krea-2 the VAE anchor only, having no
    /// E-LatentLPIPS weights). Mutation: drop the `techniques.latent_lpips_loss` check ⇒ the Krea
    /// E-LatentLPIPS case is admitted ⇒ red.
    #[cfg(native_lane)]
    #[test]
    fn preflight_refuses_latent_perceptual_losses_the_trainer_cannot_honor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let plan = |kernel: &str, base: &str, extra: &[(&str, Value)]| {
            let mut value = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            for (key, v) in extra {
                value["config"]["advanced"][*key] = v.clone();
            }
            parse(value)
        };
        let err = |plan: TrainingPlan| match validate_training_target_config(&plan) {
            Err(WorkerError::InvalidPayload(message)) => message,
            other => panic!("expected an InvalidPayload refusal, got {other:?}"),
        };
        let z = crate::inference_runtime::trainer_descriptor("z_image_turbo")
            .expect("z_image_turbo trainer registered")
            .techniques;
        for (spec, label, declared) in [
            (&VAE_ANCHOR, "VAE anchor", z.vae_anchor_loss),
            (&LATENT_LPIPS, "E-LatentLPIPS", z.latent_lpips_loss),
        ] {
            let on = [(spec.weight_key, json!(0.5))];
            assert!(validate_training_target_config(&plan(
                "krea_lora",
                "krea_2_raw",
                &[(spec.weight_key, json!(0))]
            ))
            .is_ok());
            // Krea-2 (TAEW2.1 decoder) declares the VAE anchor but has no E-LatentLPIPS weights.
            let krea = plan("krea_lora", "krea_2_raw", &on);
            if spec.weight_key == VAE_ANCHOR.weight_key {
                validate_training_target_config(&krea)
                    .unwrap_or_else(|e| panic!("Krea-2 admits the VAE anchor: {e:?}"));
            } else {
                assert!(
                    err(krea).contains(&format!("does not support the {label} loss")),
                    "{label}"
                );
            }
            assert!(
                declared,
                "Z-Image declares the {label} loss on both platforms"
            );
            validate_training_target_config(&plan("z_image_lora", "z_image_turbo", &on))
                .unwrap_or_else(|e| panic!("Z-Image admits the {label} loss: {e:?}"));
            for (key, bad) in [
                (spec.weight_key, json!(-0.1)),
                (spec.weight_key, json!("0.5")),
                (spec.max_t_key, json!(1.5)),
                (spec.every_key, json!(0)),
            ] {
                let message = err(plan("z_image_lora", "z_image_turbo", &[(key, bad.clone())]));
                assert!(message.contains(key), "{key}={bad}: {message}");
            }
        }
    }

    /// sc-24833: enabled latent-perceptual losses map onto the engine's typed configs — schedules
    /// with upstream's defaults — and resolve their checkpoints from the installed library at the
    /// pinned revisions: the VAE anchor takes the TAEF1 decoder plus the FLUX.2 VAE from whichever
    /// FLUX.2 [dev] tier is installed (the `flux2_vae` component installs `bf16/vae`, a q4 install
    /// serves too); E-LatentLPIPS takes the Z-Image (FLUX.1) family weights. Missing / wrong-revision
    /// checkpoints are refused naming the model; off leaves the config untouched. Mutations: resolve
    /// the VAE with the unpinned revision ⇒ the wrong-revision case resolves ⇒ red; map Z-Image to
    /// the SDXL weights ⇒ the resolution names the wrong model ⇒ red.
    /// SW-7285: off-Mac a FLUX.2 [dev] install may hold only the Candle-native GGML twin's packed
    /// tier; its byte-identical `vae/` serves the VAE anchor at the twin row's pin. macOS never reads
    /// the twin, and the MLX re-host (component or tier) is still preferred where it is installed.
    #[cfg(all(native_lane, not(target_os = "macos")))]
    #[test]
    fn flux2_vae_anchor_reads_the_candle_twin_tier_off_mac() {
        use sceneworks_core::training::latent_perceptual::FLUX2_VAE_MODEL;
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[
            ("HF_HUB_CACHE", hub.to_str().unwrap()),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ]);
        let settings = test_settings(dir.path());
        let os = crate::platform_tier_roots::worker_os();
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        let twin = sceneworks_core::model_artifacts::platform_tiers::builtin_platform_tier_source(
            "flux2_dev",
            "q4",
            os,
            FLUX2_VAE_MODEL.repo,
        )
        .expect("flux2_dev q4 is twinned off-Mac");
        assert_eq!(twin.repo, "SceneWorks/flux2-dev-candle");
        assert_eq!(installed_flux2_vae_dir(&settings.data_dir, os), None);
        // A twin snapshot at any other revision is not the installed row.
        fake_snapshot(
            &hub,
            &twin.repo,
            "0123456789abcdef0123456789abcdef01234567",
            "q4/vae/diffusion_pytorch_model.safetensors",
        );
        assert_eq!(installed_flux2_vae_dir(&settings.data_dir, os), None);

        let twin_snapshot = fake_snapshot(
            &hub,
            &twin.repo,
            &twin.revision,
            "q4/vae/diffusion_pytorch_model.safetensors",
        );
        assert_eq!(
            installed_flux2_vae_dir(&settings.data_dir, os).map(|dir| canon(&dir)),
            Some(canon(&twin_snapshot.join("q4").join("vae")))
        );
        assert_eq!(installed_flux2_vae_dir(&settings.data_dir, "macos"), None);

        let mlx = fake_snapshot(
            &hub,
            FLUX2_VAE_MODEL.repo,
            FLUX2_VAE_MODEL.revision,
            "bf16/vae/diffusion_pytorch_model.safetensors",
        );
        assert_eq!(
            installed_flux2_vae_dir(&settings.data_dir, os).map(|dir| canon(&dir)),
            Some(canon(&mlx.join("bf16").join("vae")))
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn latent_perceptual_losses_map_schedules_and_resolve_installed_aux_models() {
        use sceneworks_core::training::depth_anchoring::TAEF1_MODEL;
        use sceneworks_core::training::latent_perceptual::{ELATENTLPIPS_MODELS, FLUX2_VAE_MODEL};
        let dir = tempfile::tempdir().expect("tempdir");
        let hub = dir.path().join("cache").join("huggingface").join("hub");
        let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        let off_plan = parse(value.clone());
        for (key, v) in [
            ("vaeAnchorWeight", json!(0.5)),
            ("vaeAnchorEvery", json!(2)),
            ("latentLpipsWeight", json!(2.0)),
            ("latentLpipsMinT", json!(0.1)),
        ] {
            value["config"]["advanced"][key] = v;
        }
        let plan = parse(value);
        let refusal = |plan: &TrainingPlan| {
            let mut config =
                map_training_config(&plan.config).expect("valid mapped training config");
            match apply_latent_perceptual(&settings, plan, &mut config) {
                Err(WorkerError::InvalidPayload(message)) => message,
                other => panic!("expected a not-installed refusal, got {other:?}"),
            }
        };

        let mut config =
            map_training_config(&off_plan.config).expect("valid mapped training config");
        apply_latent_perceptual(&settings, &off_plan, &mut config).unwrap();
        assert!(!config.vae_anchor.schedule.is_enabled());
        assert!(!config.latent_lpips.schedule.is_enabled());
        assert_eq!(config.perceptual_decoder_dir, None);
        assert_eq!(config.vae_anchor.model_dir, None);
        assert_eq!(config.latent_lpips.model_dir, None);

        assert!(refusal(&plan).contains(TAEF1_MODEL.id));
        let taef1 = fake_snapshot(
            &hub,
            TAEF1_MODEL.repo,
            TAEF1_MODEL.revision,
            TAEF1_MODEL.file,
        );
        assert!(refusal(&plan).contains(FLUX2_VAE_MODEL.id));
        fake_snapshot(
            &hub,
            FLUX2_VAE_MODEL.repo,
            "0123456789abcdef0123456789abcdef01234567",
            "q4/vae/diffusion_pytorch_model.safetensors",
        );
        assert!(
            refusal(&plan).contains(FLUX2_VAE_MODEL.id),
            "wrong revision"
        );
        let flux2 = fake_snapshot(
            &hub,
            FLUX2_VAE_MODEL.repo,
            FLUX2_VAE_MODEL.revision,
            "q4/vae/diffusion_pytorch_model.safetensors",
        );
        let flux = &ELATENTLPIPS_MODELS[2];
        assert!(refusal(&plan).contains(flux.id));
        let sdxl = &ELATENTLPIPS_MODELS[0];
        fake_snapshot(&hub, sdxl.repo, sdxl.revision, sdxl.file);
        assert!(
            refusal(&plan).contains(flux.id),
            "SDXL weights do not serve Z-Image"
        );
        let lpips = fake_snapshot(&hub, flux.repo, flux.revision, flux.file);

        let mut config = map_training_config(&plan.config).expect("valid mapped training config");
        apply_latent_perceptual(&settings, &plan, &mut config).unwrap();
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap();
        assert_eq!(
            canon(config.perceptual_decoder_dir.as_ref().unwrap()),
            canon(&taef1)
        );
        assert_eq!(
            canon(config.vae_anchor.model_dir.as_ref().unwrap()),
            canon(&flux2.join("q4").join("vae"))
        );
        assert_eq!(
            canon(config.latent_lpips.model_dir.as_ref().unwrap()),
            canon(&lpips)
        );
        assert_eq!(
            config.vae_anchor.schedule,
            gen_core::AuxLossSchedule {
                weight: 0.5,
                t_min: 0.0,
                t_max: 0.5,
                every_n: 2,
            }
        );
        assert_eq!(
            config.latent_lpips.schedule,
            gen_core::AuxLossSchedule {
                weight: 2.0,
                t_min: 0.1,
                t_max: 0.5,
                every_n: 1,
            }
        );
        // The bf16 component install is preferred when present.
        std::fs::create_dir_all(flux2.join("bf16").join("vae")).unwrap();
        std::fs::write(flux2.join(FLUX2_VAE_MODEL.file), b"weights").unwrap();
        let mut config = map_training_config(&plan.config).expect("valid mapped training config");
        apply_latent_perceptual(&settings, &plan, &mut config).unwrap();
        assert_eq!(
            canon(config.vae_anchor.model_dir.as_ref().unwrap()),
            canon(&flux2.join("bf16").join("vae"))
        );
    }

    /// sc-7817 follow-up: the candle backend OOMs on a dense backward over the big-DiT training
    /// families (Z-Image, LTX-2.3, and both Wan A14B variants), so `finalize_training_config` must force gradient
    /// checkpointing on for them even when the resolved plan turns it off — a user un-checking the
    /// cross-platform "Gradient Checkpointing" UI box, or a thin submit that omits the key (the
    /// worker default is `false`). SDXL's smaller U-Net fits a dense backward, so its plan value is
    /// honored. Candle-only (the override is a candle-backend invariant); run with
    /// `cargo test -p sceneworks-worker --lib --features backend-candle`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    fn finalize_training_config_forces_checkpointing_for_candle_big_dit_families() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let image = image.display().to_string();

        // Map + finalize a plan with `gradientCheckpointing` explicitly OFF, and report whether the
        // engine config the worker would actually send has checkpointing on.
        let finalized_checkpointing = |kernel: &str, base_model: &str| -> bool {
            let mut value = plan_json(dir.path(), kernel, base_model, "lora", &[&image]);
            value["config"]["advanced"]["gradientCheckpointing"] = json!(false);
            let plan = parse(value);
            finalize_training_config(
                map_training_config(&plan.config).expect("valid mapped training config"),
                &plan,
            )
            .gradient_checkpointing
        };

        // The candle-eligible big DiTs are forced on despite the plan's `false`, so a real off-Mac
        // run can't be configured into a dense-backward OOM.
        assert!(
            finalized_checkpointing("z_image_lora", "z_image_turbo"),
            "z-image forces gradient checkpointing on candle"
        );
        assert!(
            finalized_checkpointing("wan_moe_lora", "wan_2_2_t2v_14b"),
            "wan A14B T2V forces gradient checkpointing on candle"
        );
        assert!(
            finalized_checkpointing("wan_moe_lora", "wan_2_2_i2v_14b"),
            "wan A14B I2V forces gradient checkpointing on candle"
        );
        assert!(
            !finalized_checkpointing("wan_lora", "wan_2_2"),
            "Wan TI2V-5B honors the submitted checkpointing value"
        );
        assert!(
            finalized_checkpointing("ltx_mlx_lora", "ltx_2_3"),
            "LTX-2.3 22B forces gradient checkpointing on candle"
        );
        assert!(
            finalized_checkpointing("ltx_mlx_lora", "ltx_2_5"),
            "LTX-2.5 22B forces gradient checkpointing on candle"
        );
        let ltx_plan = parse(plan_json(
            dir.path(),
            "ltx_mlx_lora",
            "ltx_2_3",
            "lora",
            &[&image],
        ));
        let ltx = finalize_training_config(
            map_training_config(&ltx_plan.config).expect("valid mapped training config"),
            &ltx_plan,
        );
        assert_eq!(ltx.train_dtype, "f32", "candle LTX training requires f32");
        // sc-24160: Qwen Image 2.1 is a big dense MMDiT trained on its bf16 base — the same
        // dense-backward OOM class, so both adapter kinds are forced on. Its bf16 compute dtype is
        // left alone (unlike LTX's f32 normalization).
        // sc-24162: the instruction-edit kernel is forced too.
        for (kernel, network_type) in [
            ("qwen_image_2_1_lora", "lora"),
            ("qwen_image_2_1_lora", "lokr"),
            ("qwen_image_2_1_edit_lora", "lora"),
            ("qwen_image_2_1_edit_lora", "lokr"),
        ] {
            let mut value = plan_json(
                dir.path(),
                kernel,
                "qwen_image_2_1",
                network_type,
                &[&image],
            );
            value["config"]["advanced"]["gradientCheckpointing"] = json!(false);
            value["config"]["advanced"]["mixedPrecision"] = json!("bf16");
            let plan = parse(value);
            let config = finalize_training_config(
                map_training_config(&plan.config).expect("valid mapped training config"),
                &plan,
            );
            assert!(
                config.gradient_checkpointing,
                "{kernel} {network_type} forces gradient checkpointing on candle"
            );
            assert_eq!(config.train_dtype, "bf16", "{kernel}/{network_type}");
        }
        // SDXL fits a dense backward, so its plan value (off) is honored — never forced on.
        assert!(
            !finalized_checkpointing("sdxl_lora", "sdxl"),
            "sdxl honors the plan (its U-Net fits dense)"
        );

        // A plan that already requests checkpointing is unchanged (the override only flips false→true).
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image],
        );
        value["config"]["advanced"]["gradientCheckpointing"] = json!(true);
        let plan = parse(value);
        assert!(
            finalize_training_config(
                map_training_config(&plan.config).expect("valid mapped training config"),
                &plan
            )
            .gradient_checkpointing,
            "an explicit gradientCheckpointing=true is preserved"
        );
    }

    #[test]
    fn validate_rejects_unknown_plan_version() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        value["planVersion"] = json!(999);
        let error = validate_training_plan(&settings, &parse(value))
            .expect_err("version mismatch rejected");
        assert!(error
            .to_string()
            .contains("Unsupported training plan version"));
    }

    #[test]
    fn validate_rejects_empty_dataset() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let plan = parse(plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[],
        ));
        let error = validate_training_plan(&settings, &plan).expect_err("empty dataset rejected");
        assert!(error.to_string().contains("no items"));
    }

    #[test]
    fn validate_rejects_missing_image() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("missing.png");
        let plan = parse(plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        ));
        let error = validate_training_plan(&settings, &plan).expect_err("missing image rejected");
        assert!(error.to_string().contains("missing on the worker"));
    }

    #[test]
    fn validate_accepts_present_images() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        let image = dataset_root.join("image.png");
        std::fs::write(&image, b"png").expect("image");
        let plan = parse(plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        ));
        assert!(validate_training_plan(&settings, &plan).is_ok());
    }

    #[test]
    fn validate_rejects_image_outside_dataset_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let image = dir.path().join("other").join("image.png");
        let plan = parse(plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        ));
        let error = validate_training_plan(&settings, &plan).expect_err("outside image rejected");
        assert!(error.to_string().contains("Training dataset imagePath"));
    }

    #[test]
    fn validate_rejects_base_model_outside_data_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("image.png");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        value["target"]["baseModelPath"] = json!("/tmp/sceneworks-outside-base");
        let error = validate_training_plan(&settings, &parse(value))
            .expect_err("outside base model rejected");
        assert!(error.to_string().contains("Training baseModelPath"));
    }

    /// The base model is a read-only weights source the rust-api resolves from the
    /// shared Hugging Face hub cache, which the desktop points outside `data_dir`
    /// via `HF_HOME`. Such a path must be accepted even though it is not under the
    /// app data dir (regression for the z_image_turbo "must be inside an
    /// app-managed directory" training failure). Serialized so the `HF_HUB_CACHE`
    /// mutation can't race other env-reading tests.
    #[test]
    fn validate_accepts_base_model_in_hf_cache_outside_data_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let hf_cache = tempfile::tempdir().expect("hf cache tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        let image = dataset_root.join("image.png");
        std::fs::write(&image, b"png").expect("image");

        // The base model lives under the HF hub cache (outside data_dir), exactly
        // as `resolve_base_model_path` returns for an HF-cache-resident model.
        let base_model = hf_cache
            .path()
            .join("models--Tongyi-MAI--Z-Image-Turbo")
            .join("snapshots")
            .join("abc123");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        value["target"]["baseModelPath"] = json!(base_model.display().to_string());

        let result = {
            let _env = EnvVars::set(&[("HF_HUB_CACHE", hf_cache.path().to_str().expect("utf-8"))]);
            validate_training_plan(&settings, &parse(value))
        };

        assert!(
            result.is_ok(),
            "HF-cache base model should validate: {result:?}"
        );
    }

    /// The REAL training run (`run_training_execution`) resolves the base model
    /// weights via `resolve_app_managed_model_dir`, a path separate from the
    /// dry-run validator. It must also accept an HF-cache-resident model dir, or
    /// the dry run passes while the real run fails with "must be inside an
    /// app-managed directory" (the z_image_turbo regression: dry run completed,
    /// real run rejected the same `~/.cache/huggingface` snapshot).
    #[test]
    fn resolve_app_managed_model_dir_accepts_hf_cache_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let hf_cache = tempfile::tempdir().expect("hf cache tempdir");
        let settings = test_settings(dir.path());

        // A real, existing snapshot dir under the HF hub cache (outside data_dir),
        // exactly what `resolve_base_model_path` hands the worker.
        let snapshot = hf_cache
            .path()
            .join("models--Tongyi-MAI--Z-Image-Turbo")
            .join("snapshots")
            .join("abc123");
        std::fs::create_dir_all(&snapshot).expect("snapshot dir");

        let resolved = {
            let _env = EnvVars::set(&[("HF_HUB_CACHE", hf_cache.path().to_str().expect("utf-8"))]);
            resolve_app_managed_model_dir(
                &settings,
                &snapshot.display().to_string(),
                "Training baseModelPath",
            )
        };

        assert!(
            resolved.is_ok(),
            "HF-cache model dir should resolve for the real run: {resolved:?}"
        );
    }

    /// sc-8878 (F-076): a forged `output.file_name` carrying a path separator / `..` / an absolute
    /// path must be rejected before the engine joins it under the confined output dir — otherwise the
    /// adapter write escapes the app-managed output root. The plan is otherwise valid (present dataset
    /// image, in-root output dir), so only the malicious file name trips the guard.
    #[test]
    fn validate_rejects_traversal_file_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        let image = dataset_root.join("image.png");
        std::fs::write(&image, b"png").expect("image");
        for bad in [
            "../evil.safetensors",
            "../../etc/passwd",
            "sub/evil.safetensors",
            "/tmp/evil.safetensors",
            "..",
        ] {
            let mut value = plan_json(
                dir.path(),
                "z_image_lora",
                "z_image_turbo",
                "lora",
                &[&image.display().to_string()],
            );
            value["output"]["fileName"] = json!(bad);
            let error = validate_training_plan(&settings, &parse(value))
                .expect_err(&format!("traversal file name '{bad}' must be rejected"));
            assert!(
                error.to_string().contains("Training fileName"),
                "rejection for '{bad}' should name the field: {error}"
            );
        }
        // A plain single-component file name still validates.
        let mut ok = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        ok["output"]["fileName"] = json!("my_style.safetensors");
        assert!(
            validate_training_plan(&settings, &parse(ok)).is_ok(),
            "a plain file name should validate"
        );
    }

    #[test]
    fn validate_rejects_output_dir_outside_app_lora_or_model_roots() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("image.png");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        value["output"]["outputDir"] =
            json!(dir.path().join("tmp").join("lora-1").display().to_string());
        let error = validate_training_plan(&settings, &parse(value))
            .expect_err("outside output dir rejected");
        assert!(error.to_string().contains("Training outputDir"));
    }

    /// Project-scoped training (the default) writes to the owning project's tree,
    /// `<data>/projects/<slug>.sceneworks/loras/<lora_id>`, which is under the app
    /// data dir but not under `<data>/loras` or `<data>/models`. The worker must
    /// accept it (regression for the "Training outputDir must be inside an
    /// app-managed directory" failure on project-scoped runs).
    #[test]
    fn validate_accepts_project_scoped_output_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        let image = dataset_root.join("image.png");
        std::fs::write(&image, b"png").expect("image");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        value["output"]["outputDir"] = json!(dir
            .path()
            .join("projects")
            .join("my-character.sceneworks")
            .join("loras")
            .join("lora-1")
            .display()
            .to_string());
        assert!(
            validate_training_plan(&settings, &parse(value)).is_ok(),
            "project-scoped output dir should validate"
        );
    }

    #[test]
    fn dry_run_summary_carries_plan_facts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let image_a = dir.path().join("datasets").join("ds-1").join("a.png");
        let image_b = dir.path().join("datasets").join("ds-1").join("b.png");
        let plan = parse(plan_json(
            dir.path(),
            "sdxl_lora",
            "sdxl",
            "lora",
            &[
                &image_a.display().to_string(),
                &image_b.display().to_string(),
            ],
        ));
        let summary = dry_run_summary(&settings, &plan);
        assert_eq!(summary.get("mode").unwrap(), "dry_run");
        assert_eq!(summary.get("kernel").unwrap(), "sdxl_lora");
        assert_eq!(summary.get("datasetItemCount").unwrap(), 2);
        assert_eq!(summary.get("loraId").unwrap(), "lora-1");
        assert_eq!(summary.get("fileName").unwrap(), "lora.safetensors");
        // The placeholder base path does not exist.
        assert_eq!(summary.get("baseModelInstalled").unwrap(), false);
    }

    #[cfg(native_lane)]
    #[test]
    fn moss_shared_finalization_defaults_strict_options_and_preserves_explicit_sampler() {
        let dir = tempfile::tempdir().unwrap();
        let targets = sceneworks_core::training::builtin_training_targets();
        for base in ["moss_image_base", "moss_image_sft"] {
            let target = targets
                .targets
                .iter()
                .find(|target| target.base_model == base)
                .unwrap();
            let mut value = plan_json(dir.path(), &target.kernel, base, "lora", &["item.png"]);
            value["target"]["targetId"] = json!(target.id);
            value["target"]["family"] = json!(target.family);
            value["config"] = serde_json::to_value(&target.defaults).unwrap();
            let advanced = value["config"]["advanced"].as_object_mut().unwrap();
            advanced.remove("timestepType");
            advanced.remove("modelOptions");
            let config = engine_training_config(&parse(value.clone()))
                .expect("valid mapped training config");
            assert_eq!(config.timestep_type, "moss_stage3_v1");
            assert_eq!(
                json!(config.model_options),
                json!({"vae_posterior":"posterior_mean_v1"})
            );
            assert_eq!(
                json!(config.lora_target_modules),
                target.defaults.advanced["loraTargetModules"]
            );
            assert_eq!(config.decompose_factor, -1);
            for blank in ["", "   "] {
                let mut unspecified = value.clone();
                unspecified["config"]["advanced"]["timestepType"] = json!(blank);
                let config = engine_training_config(&parse(unspecified))
                    .expect("valid mapped training config");
                assert_eq!(config.timestep_type, "moss_stage3_v1", "{base}: {blank:?}");
            }
            value["config"]["advanced"]["timestepType"] = json!("uniform");
            value["config"]["advanced"]["modelOptions"] =
                json!({"vae_posterior":"posterior_mean_v1"});
            let config =
                engine_training_config(&parse(value)).expect("valid mapped training config");
            assert_eq!(config.timestep_type, "uniform");
            assert_eq!(
                json!(config.model_options),
                json!({"vae_posterior":"posterior_mean_v1"})
            );
        }
    }

    #[cfg(native_lane)]
    #[test]
    fn moss_request_reads_live_global_budget_with_one_immutable_worker_settings() {
        let dir = tempfile::tempdir().unwrap();
        let mut settings = Settings::for_test(dir.path().to_path_buf());
        settings.config_dir = dir.path().join("config");
        settings.gpu_memory_limit_bytes = 128 * 1024 * 1024;
        std::fs::create_dir_all(&settings.config_dir).unwrap();
        let settings = settings;
        let image = dir.path().join("datasets/ds-1/image.png");
        std::fs::create_dir_all(image.parent().unwrap()).unwrap();
        image::RgbImage::from_pixel(32, 32, image::Rgb([9, 17, 31]))
            .save(&image)
            .unwrap();
        let target = sceneworks_core::training::builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| target.id == "moss_image_base_lora")
            .unwrap();
        let mut value = plan_json(
            dir.path(),
            &target.kernel,
            &target.base_model,
            "lora",
            &[image.to_str().unwrap()],
        );
        value["target"]["targetId"] = json!(target.id);
        value["target"]["family"] = json!(target.family);
        value["config"] = serde_json::to_value(&target.defaults).unwrap();
        let plan = parse(value);
        let path = sceneworks_core::app_paths::gpu_memory_limit_file(&settings.config_dir);
        for (raw, bytes, fraction) in [
            ("64", Some(64), None),
            (r#"{"fraction":0.5}"#, None, Some(0.5)),
            (r#"{"fraction":0.75}"#, None, Some(0.75)),
            ("0", None, None),
        ] {
            std::fs::write(&path, raw).unwrap();
            let request = training_request_from_plan(
                &settings,
                &plan,
                &mut PreparedTrainingInputs::default(),
                false,
            )
            .unwrap();
            assert_eq!(request.config.memory_limit_bytes, bytes);
            assert_eq!(request.config.memory_limit_fraction, fraction);
        }
        assert_eq!(settings.gpu_memory_limit_bytes, 128 * 1024 * 1024);
        for seed in [0, 42, i64::MAX] {
            let mut literal = plan.clone();
            literal.config.seed = seed;
            validate_training_target_config(&literal).unwrap();
            let request = training_request_from_plan(
                &settings,
                &literal,
                &mut PreparedTrainingInputs::default(),
                false,
            )
            .unwrap();
            assert_eq!(request.config.seed, u64::try_from(seed).unwrap());
        }
        for seed in [-1, i64::MIN] {
            let mut invalid = plan.clone();
            invalid.config.seed = seed;
            assert!(validate_training_target_config(&invalid)
                .unwrap_err()
                .to_string()
                .contains("seed"));
            assert!(training_request_from_plan(
                &settings,
                &invalid,
                &mut PreparedTrainingInputs::default(),
                false
            )
            .err()
            .unwrap()
            .to_string()
            .contains("seed"));
        }
        std::fs::write(&path, r#"{"fraction":"off"}"#).unwrap();
        assert!(training_request_from_plan(
            &settings,
            &plan,
            &mut PreparedTrainingInputs::default(),
            false
        )
        .is_err());
    }

    #[cfg(native_lane)]
    #[test]
    fn moss_requests_preserve_independent_caches_rectangles_and_global_cap() {
        let dir = tempfile::tempdir().unwrap();
        let mut settings = Settings::for_test(dir.path().to_path_buf());
        let root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&root).unwrap();
        let image = root.join("moss.png");
        image::RgbImage::from_pixel(32, 32, image::Rgb([9, 17, 31]))
            .save(&image)
            .unwrap();
        let targets = sceneworks_core::training::builtin_training_targets();
        for base in ["moss_image_base", "moss_image_sft"] {
            let target = targets
                .targets
                .iter()
                .find(|target| target.base_model == base)
                .unwrap();
            for network in ["lora", "lokr"] {
                for (cache_latents, cache_text) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    let mut value = plan_json(
                        dir.path(),
                        &target.kernel,
                        base,
                        network,
                        &[image.to_str().unwrap()],
                    );
                    value["target"]["targetId"] = json!(target.id);
                    value["target"]["family"] = json!(target.family);
                    value["config"] = serde_json::to_value(&target.defaults).unwrap();
                    value["config"]["advanced"]["networkType"] = json!(network);
                    value["config"]["advanced"]["cacheLatents"] = json!(cache_latents);
                    value["config"]["advanced"]["cacheTextEmbeddings"] = json!(cache_text);
                    value["config"]["advanced"]["resolutionBuckets"] = json!([
                        {"width": 768, "height": 1024, "repeats": 2},
                        {"width": 1024, "height": 768, "repeats": 1}
                    ]);
                    let plan = parse(value);
                    validate_training_target_config(&plan).unwrap();
                    for cap in [0, 1_048_576] {
                        settings.gpu_memory_limit_bytes = cap;
                        let request = training_request_from_plan(
                            &settings,
                            &plan,
                            &mut PreparedTrainingInputs::default(),
                            false,
                        )
                        .unwrap();
                        assert_eq!(request.config.cache_latents, cache_latents);
                        assert_eq!(request.config.cache_text_embeddings, cache_text);
                        assert_eq!(request.config.memory_limit_bytes, (cap != 0).then_some(cap));
                        assert!(request.config.resolution_buckets.is_empty());
                        let geometry = request
                            .config
                            .aspect_ratio_buckets
                            .iter()
                            .map(|bucket| (bucket.width, bucket.height, bucket.repeats))
                            .collect::<Vec<_>>();
                        assert_eq!(geometry, [(768, 1024, 2), (1024, 768, 1)]);
                    }
                }
            }
        }
    }

    #[cfg(native_lane)]
    #[test]
    fn moss_native_requests_keep_official_bf16_source_and_requested_compute_for_both_methods() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = Settings::for_test(dir.path().to_path_buf());
        let root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&root).unwrap();
        let image = root.join("moss.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([9, 17, 31]))
            .save(&image)
            .unwrap();
        let targets = sceneworks_core::training::builtin_training_targets();
        for base in ["moss_image_base", "moss_image_sft"] {
            let target = targets
                .targets
                .iter()
                .find(|t| t.base_model == base && t.kernel == "moss_image_lora")
                .expect("MOSS target");
            for network in ["lora", "lokr"] {
                for dtype in ["bf16", "f32"] {
                    let mut value = plan_json(
                        dir.path(),
                        &target.kernel,
                        base,
                        network,
                        &[image.to_str().unwrap()],
                    );
                    value["target"]["targetId"] = json!(target.id);
                    value["target"]["family"] = json!(target.family);
                    value["config"] = serde_json::to_value(&target.defaults).unwrap();
                    value["config"]["rank"] = json!(2);
                    value["config"]["alpha"] = json!(0.5);
                    value["config"]["triggerWord"] = json!("sksmoss");
                    value["config"]["advanced"]["networkType"] = json!(network);
                    value["config"]["advanced"]["mixedPrecision"] = json!(dtype);
                    value["config"]["advanced"]["loraTargetModules"] = json!(["q", "ffn_up_gate"]);
                    value["config"]["advanced"]["decomposeFactor"] = json!(4);
                    value["dataset"]["items"][0]["caption"] =
                        json!("日本語 caption {\"layout\":\"left\"}");
                    value["output"]["triggerWords"] = json!(["sksmoss"]);
                    // Generic signed-i32 parsing precedes MOSS field-domain validation.
                    // Overflow refuses there; zero and numeric strings reach MOSS-specific checks.
                    for (field, invalid, expected) in [
                        ("loraTargetModules", json!("q"), "only strings"),
                        ("loraTargetModules", json!(["q", 7]), "only strings"),
                        (
                            "decomposeFactor",
                            json!(4_294_967_295_i64),
                            "must be a signed 32-bit integer",
                        ),
                        ("decomposeFactor", json!(0), "positive i32"),
                        ("decomposeFactor", json!("4"), "must be an integer"),
                    ] {
                        let mut refused = value.clone();
                        refused["config"]["advanced"][field] = invalid;
                        let error = validate_training_target_config(&parse(refused))
                            .expect_err("invalid MOSS mapping input must fail before loading");
                        assert!(
                            matches!(&error, WorkerError::InvalidPayload(message) if message.contains(field) && message.contains(expected)),
                            "{base}/{network}/{dtype}/{field}: {error:?}, expected={expected}"
                        );
                    }
                    let plan = parse(value);
                    let engine = validate_training_target_config(&plan)
                        .expect("actual registered MOSS trainer accepts offered method");
                    assert_eq!(engine, base);
                    let request = training_request_from_plan(
                        &settings,
                        &plan,
                        &mut PreparedTrainingInputs::default(),
                        false,
                    )
                    .unwrap();
                    assert_eq!(
                        request.config.train_dtype, dtype,
                        "compute choice was demoted"
                    );
                    assert_eq!(
                        json!(request.config.timestep_type),
                        target.defaults.advanced["timestepType"]
                    );
                    assert_eq!(request.config.trigger_word.as_deref(), Some("sksmoss"));
                    assert_eq!(
                        request.config.network_type,
                        if network == "lora" {
                            NetworkType::Lora
                        } else {
                            NetworkType::Lokr
                        }
                    );
                    assert_eq!((request.config.rank, request.config.alpha), (2, 0.5));
                    assert_eq!(request.config.lora_target_modules, vec!["q", "ffn_up_gate"]);
                    assert_eq!(request.config.decompose_factor, 4);
                    assert_eq!(
                        request.config.model_options.get("vae_posterior"),
                        Some(&json!("posterior_mean_v1"))
                    );
                    assert_eq!(
                        json!(request.config.model_options),
                        target.defaults.advanced["modelOptions"],
                        "common controls leaked into strict MOSS options"
                    );
                    assert_eq!(
                        request.items[0].image_path,
                        std::fs::canonicalize(&image).unwrap()
                    );
                    assert_eq!(
                        request.items[0].caption,
                        "日本語 caption {\"layout\":\"left\"}"
                    );
                    assert_eq!(request.trigger_words, vec!["sksmoss"]);
                    let source = dir.path().join("models").join(base);
                    let shared = dir.path().join("models").join("moss-shared");
                    let inputs = TrainerLoadInputs {
                        weights_dir: source.clone(),
                        text_encoder: None,
                        components: std::collections::BTreeMap::from([(
                            "moss-shared-snapshot".into(),
                            WeightsSource::Dir(shared.clone()),
                        )]),
                        quantize: None,
                        allow_quantized_base: false,
                    };
                    let spec = inputs.load_spec(engine, &request.config.train_dtype);
                    assert!(
                        matches!(spec.precision, Precision::Bf16),
                        "{base}/{network}/{dtype}: official source precision changed"
                    );
                    assert!(matches!(&spec.weights,WeightsSource::Dir(path) if path==&source));
                    assert!(
                        matches!(spec.components.get("moss-shared-snapshot"),Some(WeightsSource::Dir(path)) if path==&shared)
                    );
                    assert!(spec.quantize.is_none());
                    assert!(spec.text_encoder.is_none());
                    let output = TrainingOutput {
                        adapter_path: PathBuf::from(&plan.output.output_dir)
                            .join(&plan.output.file_name),
                        steps: 3,
                        final_loss: 0.25,
                    };
                    let backend = crate::inference_runtime::trainer_descriptor(engine)
                        .expect("actual selected native trainer")
                        .backend;
                    let result =
                        training_result(&plan, &output, &[], &[], &[], 0, 0., backend).unwrap();
                    assert_eq!(result["backend"], json!(backend));
                    assert_eq!(result["baseModel"], json!(base));
                    assert_eq!(result["networkType"], json!(network));
                    assert_eq!(result["triggerWords"], json!(["sksmoss"]));
                    assert_eq!(result["datasetItemCount"], json!(1));
                }
            }
        }
    }

    #[cfg(native_lane)]
    #[test]
    fn training_load_precision_keeps_qwen_image_2_1_at_bf16() {
        // sc-24159: the 2.1 trainer refuses any LoadSpec precision but Bf16; f32 compute rides on
        // train_dtype alone, so even an f32 (or free-text → f32) run loads at Bf16. SW-7103: the
        // MiniMax-H3-Image trainer has the same contract on both backends.
        for engine in ["qwen_image_2_1", "minimax_h3_image"] {
            for dtype in ["f32", "F32", "bf16"] {
                assert!(
                    matches!(training_load_precision(engine, dtype), Precision::Bf16),
                    "{engine}/{dtype}"
                );
            }
        }
        // Trainers without a fixed BF16 source contract keep tracking train_dtype.
        assert!(matches!(
            training_load_precision("z_image_turbo", "f32"),
            Precision::Fp32
        ));
        assert!(matches!(
            training_load_precision("z_image_turbo", "bf16"),
            Precision::Bf16
        ));
    }

    #[cfg(native_lane)]
    #[test]
    fn engine_trainer_id_maps_native_families_and_rejects_the_rest() {
        let ltx_2_5_trainer = if cfg!(target_os = "macos") {
            "ltx_2_5"
        } else {
            "ltx_2_5_distilled"
        };
        let cases: &[(&str, &str, Option<&str>)] = &[
            ("z_image_lora", "z_image_turbo", Some("z_image_turbo")),
            ("sdxl_lora", "sdxl", Some("sdxl")),
            // Illustrious v1.0/v2.0 (epic 10609) share the `sdxl_lora` kernel — vanilla SDXL —
            // so both base models resolve to the `sdxl` engine trainer with no branch here,
            // unlike `sd3_lora`/`anima_lora` which split on base_model. Pin that.
            ("sdxl_lora", "illustrious_xl_v1", Some("sdxl")),
            ("sdxl_lora", "illustrious_xl_v2", Some("sdxl")),
            ("ltx_mlx_lora", "ltx_2_3", Some("ltx_2_3")),
            ("ltx_mlx_lora", "ltx_2_5", Some(ltx_2_5_trainer)),
            ("ltx_mlx_lora", "ltx_2_3_eros", Some("ltx_2_3")),
            ("wan_lora", "wan_2_2", Some("wan2_2_ti2v_5b")),
            ("wan_moe_lora", "wan_2_2_t2v_14b", Some("wan2_2_t2v_14b")),
            ("wan_moe_lora", "wan_2_2_i2v_14b", Some("wan2_2_i2v_14b")),
            // Kolors gained a native mlx-gen trainer (sc-4568) and now routes here (sc-4732);
            // the trainer registers under the generator id `"kolors"`.
            ("kolors_lora", "kolors", Some("kolors")),
            ("kolors_lora", "not_kolors", None),
            // Krea trains the undistilled Raw DiT; the engine trainer registers under the base id
            // `"krea_2_raw"` (sc-7577/7578).
            ("krea_lora", "krea_2_raw", Some("krea_2_raw")),
            // SD3.5 (sc-7884): the `sd3_lora` kernel splits by training base — the engine trainer
            // registers under the inference-generator id of each base.
            ("sd3_lora", "sd3_5_large", Some("sd3_5_large")),
            ("sd3_lora", "sd3_5_medium", Some("sd3_5_medium")),
            // Anima trains only the undistilled Base checkpoint. Its sibling generation variants
            // accept the resulting family adapter but are not product training bases.
            ("anima_lora", "anima_base", Some("anima_base")),
            ("anima_lora", "anima_aesthetic", None),
            ("anima_lora", "anima_turbo", None),
            ("anima_lora", "anima_unknown", None),
            // Qwen Image 2.1 (sc-24159): the trainer registers under the base generator id.
            // The distinct 2512 `qwen_image` / Edit models never resolve to it.
            (
                "qwen_image_2_1_lora",
                "qwen_image_2_1",
                Some("qwen_image_2_1"),
            ),
            ("qwen_image_2_1_lora", "qwen_image", None),
            ("qwen_image_2_1_lora", "qwen_image_edit", None),
            // Qwen Image 2.1 instruction-edit (sc-24161): the SAME engine trainer in edit mode,
            // base-gated the same way.
            (
                "qwen_image_2_1_edit_lora",
                "qwen_image_2_1",
                Some("qwen_image_2_1"),
            ),
            ("qwen_image_2_1_edit_lora", "qwen_image", None),
            ("qwen_image_2_1_edit_lora", "qwen_image_edit", None),
            // MiniMax-H3-Image (SW-7103): both kernels reach the one `minimax_h3_image` trainer,
            // base-gated so the MiniMax-H3 video base (or any other) never loads it.
            (
                "minimax_h3_image_lora",
                "minimax_h3_image",
                Some("minimax_h3_image"),
            ),
            (
                "minimax_h3_image_edit_lora",
                "minimax_h3_image",
                Some("minimax_h3_image"),
            ),
            ("minimax_h3_image_lora", "minimax_h3", None),
            ("minimax_h3_image_edit_lora", "qwen_image_2_1", None),
            // Unknown SD3.5 base model variant (e.g. Turbo is NOT a training base).
            ("sd3_lora", "sd3_5_large_turbo", None),
            // Unknown A14B base model variant.
            ("wan_moe_lora", "wan_2_2_mystery", None),
            ("wan_lora", "wan_2_2_mystery", None),
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        for (kernel, base_model, expected) in cases {
            let plan = parse(plan_json(
                dir.path(),
                kernel,
                base_model,
                "lora",
                &[&image.display().to_string()],
            ));
            assert_eq!(
                engine_trainer_id(&plan),
                *expected,
                "kernel={kernel} base_model={base_model}"
            );
        }
    }

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    fn sc18479_claims_map_to_exact_candle_trainer_capabilities() {
        use sceneworks_core::training::builtin_training_targets;

        let cells = [
            ("anima_base_lora", "lora", "anima_base"),
            ("anima_base_lora", "lokr", "anima_base"),
            ("kolors_lora", "lora", "kolors"),
            ("kolors_lora", "lokr", "kolors"),
            ("sd3_5_large_lora", "lora", "sd3_5_large"),
            ("sd3_5_large_lora", "lokr", "sd3_5_large"),
            ("sd3_5_medium_lora", "lora", "sd3_5_medium"),
            ("sd3_5_medium_lora", "lokr", "sd3_5_medium"),
            ("wan_lora", "lora", "wan2_2_ti2v_5b"),
            ("wan_i2v_14b_lora", "lora", "wan2_2_i2v_14b"),
        ];
        assert_eq!(cells.len(), 10, "ten reconciled retained route cells");

        let targets = builtin_training_targets();
        let registry = crate::inference_runtime::media();
        for (target_id, network_type, expected_engine) in cells {
            let target = targets
                .targets
                .iter()
                .find(|target| target.id == target_id)
                .unwrap_or_else(|| panic!("missing target {target_id}"));
            assert!(
                target.limits["networkTypes"]
                    .as_array()
                    .is_some_and(|values| values.iter().any(|value| value == network_type)),
                "{target_id} does not advertise {network_type}"
            );
            assert_eq!(
                engine_trainer_id_for(&target.kernel, &target.base_model),
                Some(expected_engine),
                "{target_id}/{network_type} mapping"
            );
            let descriptor = registry
                .trainers()
                .map(|registration| (registration.descriptor)())
                .find(|descriptor| descriptor.id == expected_engine)
                .unwrap_or_else(|| panic!("missing Candle trainer {expected_engine}"));
            assert_eq!(descriptor.backend, "candle", "{target_id}/{network_type}");
            let supported = match network_type {
                "lora" => descriptor.supports_lora,
                "lokr" => descriptor.supports_lokr,
                "full" => descriptor.supports_full_finetune,
                _ => false,
            };
            assert!(supported, "{target_id}/{network_type} is not implemented");
        }
    }

    /// The pinned inference checkout's Qwen-Image 2.1 tiny snapshot (configs, tokenizer and
    /// header-sized synthetic safetensors — no real weights). Located through `cargo metadata`
    /// because a git dependency's source directory is not exposed at compile time; the fixture
    /// lives in the same inference checkout as the pinned `sceneworks-gen-core` crate.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    fn pinned_qwen_image_2_1_tiny_snapshot() -> PathBuf {
        // Filtered to this build's own target (exported by build.rs) so cargo needs only the
        // packages this build already fetched (an unfiltered resolve would want the macOS-only
        // graph's sources too).
        const HOST: &str = env!("SW_HOST_TARGET");
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| env!("CARGO").to_owned());
        let output = std::process::Command::new(cargo)
            .args(["metadata", "--format-version", "1", "--offline", "--locked"])
            .args(["--filter-platform", HOST])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("cargo metadata runs");
        assert!(
            output.status.success(),
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let metadata: Value = serde_json::from_slice(&output.stdout).expect("metadata is JSON");
        let gen_core_manifest = metadata["packages"]
            .as_array()
            .expect("metadata packages")
            .iter()
            .find(|package| {
                package["name"] == "sceneworks-gen-core"
                    && package["source"]
                        .as_str()
                        .is_some_and(|source| source.starts_with("git+"))
            })
            .and_then(|package| package["manifest_path"].as_str())
            .expect("the pinned sceneworks-gen-core git package");
        // <checkout>/crates/contracts/gen-core/Cargo.toml -> <checkout>
        let checkout = Path::new(gen_core_manifest)
            .ancestors()
            .nth(4)
            .expect("inference checkout root");
        let snapshot = checkout
            .join("crates/media/mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/tiny-snapshot");
        assert!(
            snapshot.join("transformer").join("config.json").is_file(),
            "pinned Qwen-Image 2.1 tiny snapshot missing at {}",
            snapshot.display()
        );
        snapshot
    }

    /// sc-24163: SceneWorks' advanced map for `qwen_image_2_1_lora` — the target's own defaults and
    /// every shipped preset, for each advertised network type — is accepted END TO END by the
    /// pinned Candle 2.1 trainer: the plan goes through the real `map_training_config` +
    /// `finalize_training_config` (via the shared dry/real preflight, which also runs the
    /// registry-descriptor floors), and the resulting request then passes the engine trainer's
    /// own `validate`, loaded through the engine registry from a weights-free tiny snapshot.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    fn qwen_image_2_1_builtin_configs_pass_the_pinned_candle_trainer_validate() {
        use sceneworks_core::training::{builtin_training_presets, builtin_training_targets};

        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        let image = dataset_root.join("x.png");
        std::fs::write(&image, b"png").expect("image");
        let image = image.display().to_string();

        let target = builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| target.id == "qwen_image_2_1_lora")
            .expect("qwen_image_2_1_lora ships");
        let mut configs = vec![("defaults".to_owned(), target.defaults.clone())];
        configs.extend(
            builtin_training_presets()
                .presets
                .into_iter()
                .filter(|preset| preset.target_id == target.id)
                .map(|preset| (preset.id, preset.config)),
        );
        assert!(configs.len() > 1, "the 2.1 target ships presets");
        let network_types: Vec<String> = target.limits["networkTypes"]
            .as_array()
            .expect("networkTypes")
            .iter()
            .map(|value| value.as_str().expect("network type").to_owned())
            .collect();
        assert_eq!(network_types, ["lora", "lokr"]);

        let mut spec = LoadSpec::new(WeightsSource::Dir(pinned_qwen_image_2_1_tiny_snapshot()));
        spec.precision = training_load_precision("qwen_image_2_1", "bf16");
        let trainer = crate::inference_runtime::load_trainer("qwen_image_2_1", &spec)
            .expect("the pinned Candle 2.1 trainer loads weights-free from the tiny snapshot");
        assert_eq!(trainer.descriptor().backend, "candle");

        let mut checked = 0;
        for (label, config) in &configs {
            for network_type in &network_types {
                let mut serialized = plan_json(
                    dir.path(),
                    &target.kernel,
                    &target.base_model,
                    network_type,
                    &[&image],
                );
                serialized["target"]["targetId"] = json!(target.id);
                serialized["target"]["family"] = json!(target.family);
                let mut config = serde_json::to_value(config).expect("config serializes");
                config["advanced"]["networkType"] = json!(network_type);
                serialized["config"] = config;
                let plan = parse(serialized);
                let prepared =
                    preflight_training_run(&settings, &plan, false).unwrap_or_else(|error| {
                        panic!("{label}/{network_type}: SceneWorks preflight refused: {error}")
                    });
                assert_eq!(prepared.engine_id, "qwen_image_2_1");
                trainer.validate(&prepared.request).unwrap_or_else(|error| {
                    panic!("{label}/{network_type}: pinned Candle 2.1 trainer refused: {error}")
                });
                prepared.close().expect("preflight cleanup");
                checked += 1;
            }
        }
        assert_eq!(checked, configs.len() * network_types.len());
    }

    /// sc-24161/sc-24162: the instruction-EDIT target's defaults and every shipped edit preset, for
    /// each network type, with an EDIT-PAIR plan (ordered references + target + instruction), pass
    /// the shared preflight AND the pinned Candle 2.1 trainer's own weights-free `validate` — the
    /// references reach the engine in plan order, with the shipped preview cadence (sc-24163: the
    /// engine renders edit previews conditioned on the first item's references). Its negative
    /// twins: the same request with the references stripped is accepted by the engine as T2I and
    /// refused by the SceneWorks kernel floor; with more references than the trainer's cap it is
    /// refused naming the cap.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    fn qwen_image_2_1_edit_configs_pass_the_pinned_candle_trainer_validate() {
        use sceneworks_core::training::{builtin_training_presets, builtin_training_targets};

        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        let refs_dir = dataset_root.join("images").join("refs");
        std::fs::create_dir_all(&refs_dir).expect("refs dir");
        let image = dataset_root.join("x.png");
        std::fs::write(&image, b"png").expect("image");
        let image = image.display().to_string();
        let ref_names: Vec<String> = (1..=11).map(|index| format!("x_ref{index}.png")).collect();
        for name in &ref_names {
            std::fs::write(refs_dir.join(name), b"png").expect("reference");
        }
        let refs = |count: usize| -> Vec<String> {
            ref_names[..count]
                .iter()
                .rev()
                .map(|name| format!("images/refs/{name}"))
                .collect()
        };

        let target = builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| target.id == "qwen_image_2_1_edit_lora")
            .expect("qwen_image_2_1_edit_lora ships");
        let mut configs = vec![("defaults".to_owned(), target.defaults.clone())];
        configs.extend(
            builtin_training_presets()
                .presets
                .into_iter()
                .filter(|preset| preset.target_id == target.id)
                .map(|preset| (preset.id, preset.config)),
        );
        assert!(configs.len() > 1, "the 2.1 edit target ships presets");

        let mut spec = LoadSpec::new(WeightsSource::Dir(pinned_qwen_image_2_1_tiny_snapshot()));
        spec.precision = training_load_precision("qwen_image_2_1", "bf16");
        let trainer = crate::inference_runtime::load_trainer("qwen_image_2_1", &spec)
            .expect("the pinned Candle 2.1 trainer loads weights-free from the tiny snapshot");
        assert_eq!(trainer.descriptor().backend, "candle");
        assert_eq!(trainer.descriptor().max_reference_images, 10);

        let plan_for = |config: &sceneworks_core::training::TrainingConfig,
                        network_type: &str,
                        references: Vec<String>| {
            let mut serialized = plan_json(
                dir.path(),
                &target.kernel,
                &target.base_model,
                network_type,
                &[&image],
            );
            serialized["target"]["targetId"] = json!(target.id);
            serialized["target"]["family"] = json!(target.family);
            serialized["dataset"]["items"][0]["caption"] =
                json!("put the hat from image 2 on image 1");
            serialized["dataset"]["items"][0]["referenceImagePaths"] = json!(references);
            let mut config = serde_json::to_value(config).expect("config serializes");
            config["advanced"]["networkType"] = json!(network_type);
            // The UI always submits a prompt pool (prefilled from the trigger phrase).
            config["advanced"]["samplePrompts"] = json!(["make the hat red"]);
            serialized["config"] = config;
            parse(serialized)
        };

        let mut checked = 0;
        for (label, config) in &configs {
            for network_type in ["lora", "lokr"] {
                let plan = plan_for(config, network_type, refs(3));
                let prepared =
                    preflight_training_run(&settings, &plan, false).unwrap_or_else(|error| {
                        panic!("{label}/{network_type}: SceneWorks preflight refused: {error}")
                    });
                assert_eq!(prepared.engine_id, "qwen_image_2_1");
                let item = &prepared.request.items[0];
                assert_eq!(
                    item.reference_image_paths
                        .iter()
                        .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
                        .collect::<Vec<_>>(),
                    ["x_ref3.png", "x_ref2.png", "x_ref1.png"],
                    "{label}/{network_type}: references reach the engine in plan order"
                );
                // Previews ON with the T2I cadence (sc-24163), reaching the engine request.
                assert_eq!(
                    (
                        prepared.request.config.sample_every,
                        prepared.request.config.sample_prompts.as_slice(),
                    ),
                    (500, ["make the hat red".to_owned()].as_slice()),
                    "{label}/{network_type}: edit previews reach the engine"
                );
                trainer.validate(&prepared.request).unwrap_or_else(|error| {
                    panic!("{label}/{network_type}: pinned Candle 2.1 trainer refused: {error}")
                });

                // Negative twins against the same pinned engine floor.
                let mut stripped = prepared.request.clone();
                stripped.items[0].reference_image_paths.clear();
                assert!(
                    gen_core_train::validate_edit_request(trainer.descriptor(), &stripped).is_ok(),
                    "a plain request is a T2I request to the engine — the KERNEL floor refuses it"
                );
                let mut over = prepared.request.clone();
                over.items[0].reference_image_paths = (1..=11)
                    .map(|index| refs_dir.join(format!("x_ref{index}.png")))
                    .collect();
                let error = trainer.validate(&over).unwrap_err().to_string();
                assert!(
                    error.contains("at most 10"),
                    "{label}/{network_type}: {error}"
                );
                prepared.close().expect("preflight cleanup");
                checked += 1;
            }
        }
        assert_eq!(checked, configs.len() * 2);

        // The kernel floor: the edit kernel refuses the reference-less plan the engine would accept.
        let error = preflight_training_run(
            &settings,
            &plan_for(&target.defaults, "lora", Vec::new()),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("qwen_image_2_1_edit_lora"), "{error}");
    }

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    fn shared_dry_and_real_preflight_rejects_forged_new_candle_configs_before_load() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        let image = dataset_root.join("x.png");
        std::fs::write(&image, b"png").expect("image");
        let image = image.display().to_string();

        let cases = [
            (
                "anima_lora",
                "anima_base",
                "lora",
                "mixedPrecision",
                json!("f32"),
            ),
            (
                "kolors_lora",
                "kolors",
                "lora",
                "gradientCheckpointing",
                json!(true),
            ),
            ("sd3_lora", "sd3_5_large", "lora", "sampleEvery", json!(1)),
            ("wan_lora", "wan_2_2", "lora", "sampleEvery", json!(1)),
            (
                "wan_moe_lora",
                "wan_2_2_i2v_14b",
                "lora",
                "sampleEvery",
                json!(1),
            ),
        ];
        for (kernel, base, network, field, value) in cases {
            let mut serialized = plan_json(dir.path(), kernel, base, network, &[&image]);
            if kernel.starts_with("wan_") {
                serialized["config"]["resolution"] = json!(512);
            }
            serialized["config"]["advanced"][field] = value;
            let error = preflight_training_run(&settings, &parse(serialized), false)
                .expect_err("dry and real execution share this rejection before load");
            assert!(
                matches!(error, WorkerError::InvalidPayload(_)),
                "{kernel}/{base}/{field}: {error:?}"
            );
        }

        let mut forged = plan_json(dir.path(), "kolors_lora", "kolors", "lora", &[&image]);
        let kolors = sceneworks_core::training::builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| target.kernel == "kolors_lora" && target.base_model == "kolors")
            .expect("Kolors training target ships");
        forged["config"] = serde_json::to_value(&kolors.defaults).unwrap();
        forged["target"]["baseModel"] = json!("anima_base");
        let error = preflight_training_run(&settings, &parse(forged), false)
            .expect_err("a forged kernel/base pairing must fail");
        match error {
            WorkerError::Validation(refusal) => {
                assert_eq!(refusal.field, "target.baseModel");
                assert!(refusal.detail.contains("authoritative target"), "{refusal}");
            }
            other => panic!("expected authoritative target refusal: {other}"),
        }

        let mut unsupported_network =
            plan_json(dir.path(), "wan_lora", "wan_2_2", "lokr", &[&image]);
        unsupported_network["config"]["resolution"] = json!(512);
        let unsupported_network = parse(unsupported_network);
        assert!(
            preflight_training_run(&settings, &unsupported_network, false)
                .expect_err("Wan TI2V-5B does not advertise LoKr")
                .to_string()
                .contains("does not support networkType")
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn shared_dry_and_real_preflight_covers_native_recipe_enums_and_item_sources() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        let image = dataset_root.join("x.png");
        let control = dataset_root.join("control.png");
        std::fs::write(&image, b"png").expect("image");
        std::fs::write(&control, b"png").expect("control");
        let image = image.display().to_string();

        for (kernel, base, field, value) in [
            (
                "anima_lora",
                "anima_base",
                "timestepType",
                json!("logit_normal"),
            ),
            ("kolors_lora", "kolors", "timestepType", json!("linear")),
            ("wan_lora", "wan_2_2", "optimizer", json!("lion")),
            ("sd3_lora", "sd3_5_large", "timestepBias", json!("middle")),
            (
                "wan_moe_lora",
                "wan_2_2_i2v_14b",
                "lossType",
                json!("huber"),
            ),
        ] {
            let mut serialized = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            if kernel.starts_with("wan") {
                serialized["config"]["resolution"] = json!(768);
            }
            if field == "optimizer" {
                serialized["config"][field] = value;
            } else {
                serialized["config"]["advanced"][field] = value;
            }
            let error = preflight_training_run(&settings, &parse(serialized), false)
                .expect_err("the shared dry/real recipe preflight must reject before load");
            assert!(
                matches!(
                    error,
                    WorkerError::InvalidPayload(_) | WorkerError::Validation(_)
                ),
                "{kernel}/{field}: {error:?}"
            );
        }

        // SD3 is the sole extension: logit-normal remains a valid, weights-free request.
        let mut sd3 = plan_json(dir.path(), "sd3_lora", "sd3_5_large", "lora", &[&image]);
        sd3["config"]["advanced"]["timestepType"] = json!("logit_normal");
        assert!(preflight_training_run(&settings, &parse(sd3), false).is_ok());

        for (kernel, base) in [
            ("anima_lora", "anima_base"),
            ("kolors_lora", "kolors"),
            ("sd3_lora", "sd3_5_medium"),
            ("wan_lora", "wan_2_2"),
            ("wan_moe_lora", "wan_2_2_i2v_14b"),
        ] {
            let mut serialized = plan_json(dir.path(), kernel, base, "lora", &[&image]);
            if kernel.starts_with("wan") {
                serialized["config"]["resolution"] = json!(768);
            }
            serialized["dataset"]["items"][0]["controlImagePath"] = json!("control.png");
            let error = preflight_training_run(&settings, &parse(serialized), false)
                .expect_err("adapter item source/control images must fail before load");
            assert!(
                error.to_string().contains("control/source"),
                "{kernel}: {error}"
            );
        }
    }

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    fn candle_registry_preserves_krea_control_and_wan_t2v_lokr() {
        use sceneworks_core::training::builtin_training_targets;

        let targets = builtin_training_targets();
        let registry = crate::inference_runtime::media();
        for (target_id, network_type, expected_engine) in [
            ("krea_2_control", "control", "krea_2_control"),
            ("wan_t2v_14b_lora", "lokr", "wan2_2_t2v_14b"),
        ] {
            let target = targets
                .targets
                .iter()
                .find(|target| target.id == target_id)
                .unwrap_or_else(|| panic!("missing preserved target {target_id}"));
            assert_eq!(
                engine_trainer_id_for(&target.kernel, &target.base_model),
                Some(expected_engine)
            );
            let descriptor = registry
                .trainers()
                .map(|registration| (registration.descriptor)())
                .find(|descriptor| descriptor.id == expected_engine)
                .unwrap_or_else(|| panic!("missing preserved trainer {expected_engine}"));
            assert_eq!(descriptor.backend, "candle");
            assert!(match network_type {
                "control" => descriptor.supports_control,
                "lokr" => descriptor.supports_lokr,
                _ => false,
            });
        }
    }

    /// sc-15277 — THE CLASS GUARD. The case table above is a hand-written list, and that is exactly
    /// how `mage_flow_lora` shipped broken: sc-14056 added the kernel to
    /// `MLX_ROUTED_TRAINING_KERNELS` (so the mlx worker claims a Mage training job) without adding
    /// the `engine_trainer_id` arm (so `run_training_execution` fails it ~2s later with "No native
    /// trainer for kernel …"), and because the kernel appeared nowhere in the table, nothing went
    /// red on either side. Claiming is not executing.
    ///
    /// This test is DERIVED from the routed set and the shipped target registry instead of restating
    /// them, so the next family added to `MLX_ROUTED_TRAINING_KERNELS` cannot repeat it: every
    /// built-in training target whose kernel the mlx worker will claim must resolve to a trainer id
    /// for EVERY network type the target offers. A routed-but-unmapped target is always a
    /// claim-then-fail, never anything else.
    ///
    /// The second half is what keeps the first half honest: a routed kernel that no built-in target
    /// uses would make the derivation vacuous, so every routed kernel must be reachable from at
    /// least one target.
    #[cfg(native_lane)]
    #[test]
    fn every_mlx_routed_training_kernel_resolves_to_a_trainer_for_every_offered_network_type() {
        use sceneworks_core::jobs_store::MLX_ROUTED_TRAINING_KERNELS;
        use sceneworks_core::training::builtin_training_targets;
        use std::collections::BTreeSet;

        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let registry = builtin_training_targets();

        let mut covered: BTreeSet<&str> = BTreeSet::new();
        for target in &registry.targets {
            let kernel = target.kernel.as_str();
            if !MLX_ROUTED_TRAINING_KERNELS.contains(kernel) {
                continue;
            }
            covered.insert(kernel);
            // Every network type the Training Studio will offer for this target. The picker is built
            // from `limits.networkTypes`, so this is the real submittable surface.
            let network_types: Vec<String> = target
                .limits
                .get("networkTypes")
                .and_then(Value::as_array)
                .map(|types| {
                    types
                        .iter()
                        .filter_map(|entry| entry.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_else(|| vec!["lora".to_owned()]);
            assert!(
                !network_types.is_empty(),
                "target {} advertises an empty networkTypes list",
                target.id
            );
            for network_type in &network_types {
                let plan = parse(plan_json(
                    dir.path(),
                    kernel,
                    &target.base_model,
                    network_type,
                    &[&image.display().to_string()],
                ));
                assert!(
                    engine_trainer_id(&plan).is_some(),
                    "training target '{}' (kernel '{kernel}', base model '{}', networkType \
                     '{network_type}') is routed to the mlx worker by \
                     MLX_ROUTED_TRAINING_KERNELS but engine_trainer_id resolves no trainer — the \
                     worker will CLAIM the job and then immediately fail it (sc-15277). Either add \
                     the mapping arm, or stop advertising/routing the target.",
                    target.id,
                    target.base_model,
                );
            }
        }

        let routed: BTreeSet<&str> = MLX_ROUTED_TRAINING_KERNELS
            .iter()
            .map(String::as_str)
            .collect();
        assert_eq!(
            covered, routed,
            "every MLX-routed training kernel must be reachable from at least one built-in \
             training target, otherwise the resolution check above is vacuous for it"
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn map_training_config_reads_advanced_and_passes_optimizer_verbatim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lokr",
            &[&image.display().to_string()],
        );
        value["config"]["advanced"]["ltxWorkflow"] = json!("t2v_lora");
        value["config"]["advanced"]["ltxValidation"] = json!({
            "width": 960,
            "height": 544,
            "frames": 89,
            "fps": 24,
            "steps": 30
        });
        let plan = parse(value);
        let cfg = map_training_config(&plan.config).expect("valid mapped training config");
        assert_eq!(cfg.rank, 16);
        assert_eq!(cfg.alpha, 32.0, "legacy integral alpha must map exactly");
        assert_eq!(cfg.steps, 1000);
        assert_eq!(cfg.gradient_accumulation, 2);
        assert_eq!(cfg.seed, 42);
        // The optimizer alias is passed verbatim; the engine normalizes it.
        assert_eq!(cfg.optimizer, "adamw8bit");
        assert!((cfg.weight_decay - 0.01).abs() < 1e-6);
        assert!((cfg.learning_rate - 0.0001).abs() < 1e-6);
        assert_eq!(cfg.lr_warmup_steps, 50);
        assert_eq!(cfg.decompose_factor, 8);
        assert!(matches!(cfg.network_type, NetworkType::Lokr));
        assert!(matches!(cfg.lr_scheduler, LrSchedule::Cosine));
        assert_eq!(
            cfg.lora_target_modules,
            vec!["to_q".to_owned(), "to_k".to_owned()]
        );
        assert_eq!(cfg.timestep_bias, "high_noise");
        assert_eq!(cfg.trigger_word, None);
        assert_eq!(
            cfg.model_options.get("ltxWorkflow"),
            Some(&json!("t2v_lora"))
        );
        assert_eq!(
            cfg.model_options
                .get("ltxValidation")
                .and_then(|value| value.get("frames")),
            Some(&json!(89))
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn flux3_training_accepts_only_exact_guard_verified_publisher_path() {
        use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("models/portable-attempts/base");
        let other = temp.path().join("models/portable-attempts/other");
        std::fs::create_dir_all(&path).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let mut settings = test_settings(temp.path());
        assert!(flux3_trusted_training_base(&settings, &path, false, None, None, "macos").is_err());
        settings.verified_revision_sources.push(
            crate::external_library_runtime::VerifiedRevisionSource {
                model_id: BASE_ID.to_owned(),
                repository: BASE_REPO.to_owned(),
                revision: BASE_REVISION.to_owned(),
                path: path.clone(),
            },
        );
        assert_eq!(
            flux3_trusted_training_base(&settings, &path, false, None, None, "macos").unwrap(),
            Flux3TrustedTrainingBase::PublisherDense(path.clone())
        );
        assert!(
            flux3_trusted_training_base(&settings, &other, false, None, None, "macos").is_err()
        );
        settings.verified_revision_sources[0].revision = "wrong-revision".to_owned();
        assert!(flux3_trusted_training_base(&settings, &path, false, None, None, "macos").is_err());
    }

    /// SW-7436 (OPT-9 / B3): FLUX.3 QLoRA accepts a catalog-pinned locally-derived `q4`/`q8`
    /// package ONLY when `allow_quantized_base = true`, staging `text_encoder` and `autoencoder`
    /// from the verified publisher snapshot onto `LoadSpec`. When `allow_quantized_base = false`
    /// (the default), the exact same verified derived package is refused cleanly.
    #[cfg(native_lane)]
    #[test]
    fn sw7436_flux3_qlora_accepts_verified_derived_tier_only_when_allow_quantized_base_is_true() {
        use sceneworks_core::training::flux3::{BASE_ID, BASE_REPO, BASE_REVISION};
        use sha2::{Digest, Sha256};

        let temp = tempfile::tempdir().unwrap();
        let publisher = temp.path().join("models/portable-attempts/flux3-publisher");
        let te = publisher.join(gen_core_flux3::TEXT_ENCODER_COMPONENT);
        std::fs::create_dir_all(&te).unwrap();
        std::fs::write(publisher.join("config.json"), b"{}").unwrap();
        std::fs::write(publisher.join("model.safetensors"), b"dense").unwrap();
        std::fs::write(publisher.join("ae.safetensors"), b"ae").unwrap();
        for name in gen_core_flux3::TEXT_ENCODER_REQUIRED_FILES {
            std::fs::write(te.join(name), b"{}").unwrap();
        }
        std::fs::write(te.join("model.safetensors"), b"te").unwrap();

        let weights_bytes = b"packed-q4-fixture";
        let weights_sha = format!("{:x}", Sha256::digest(weights_bytes));
        let conversion = if cfg!(target_os = "macos") {
            "flux3-mlx-affine-q4-g64-v1"
        } else {
            "flux3-candle-ggml-q4_1-v1"
        };
        let platform = std::env::consts::OS;
        let derived = temp
            .path()
            .join("models/derived")
            .join(BASE_ID)
            .join("q4")
            .join(conversion);
        std::fs::create_dir_all(&derived).unwrap();
        std::fs::write(
            derived.join("config.json"),
            serde_json::to_vec(&json!({
                "quantization": { "format": conversion },
                "text_encoder": { "path": gen_core_flux3::TEXT_ENCODER_COMPONENT },
                "vae": { "path": "ae.safetensors" }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(derived.join("model.safetensors"), weights_bytes).unwrap();

        let manifest: JsonObject = json!({
            "id": BASE_ID,
            "downloads": [
                { "variant": "bf16" },
                {
                    "variant": "q4",
                    "platforms": [platform],
                    "localDerivation": {
                        "fromVariant": "bf16",
                        "conversion": conversion,
                        "weightsFile": "model.safetensors",
                        "weightsBytes": weights_bytes.len() as u64,
                        "weightsSha256": weights_sha,
                        "reason": "synthetic unit test pin"
                    }
                }
            ]
        })
        .as_object()
        .unwrap()
        .clone();

        let mut settings = test_settings(temp.path());
        settings.verified_revision_sources.push(
            crate::external_library_runtime::VerifiedRevisionSource {
                model_id: BASE_ID.to_owned(),
                repository: BASE_REPO.to_owned(),
                revision: BASE_REVISION.to_owned(),
                path: publisher.clone(),
            },
        );
        let image = temp.path().join("datasets/ds-1/x.png");

        // 1. Default (`qloraQuantizedBase = false`): verified derived q4 package is REFUSED.
        let mut default_val = plan_json(
            temp.path(),
            "flux3_klein_lora",
            BASE_ID,
            "lora",
            &[&image.display().to_string()],
        );
        default_val["target"]["baseModelPath"] = json!(derived.display().to_string());
        let default_plan = parse(default_val.clone());
        let err = TrainerLoadInputs::resolve_inner(
            &settings,
            &default_plan,
            BASE_ID,
            Some(&manifest),
            platform,
        )
        .err()
        .expect("default FLUX.3 training must refuse derived q4 package");
        assert!(
            matches!(err, WorkerError::InvalidPayload(ref message) if message.contains("pinned publisher training base")),
            "unexpected error: {err:?}"
        );

        // 2. Explicit opt-in (`qloraQuantizedBase = true`, `baseTier = "q4"`): ACCEPTED,
        //    staging text_encoder and autoencoder from the verified publisher snapshot.
        let mut opt_in_val = default_val;
        opt_in_val["config"]["advanced"]["qloraQuantizedBase"] = json!(true);
        opt_in_val["config"]["advanced"]["baseTier"] = json!("q4");
        let opt_in_plan = parse(opt_in_val);
        let inputs = TrainerLoadInputs::resolve_inner(
            &settings,
            &opt_in_plan,
            BASE_ID,
            Some(&manifest),
            platform,
        )
        .expect("explicit QLoRA opt-in accepts verified derived FLUX.3 q4 package");
        let spec = inputs.load_spec(BASE_ID, "bf16");
        assert!(spec.allow_quantized_base);
        assert_eq!(spec.quantize, Some(gen_core::Quant::Q4));
        assert_eq!(
            spec.weights,
            WeightsSource::Dir(std::fs::canonicalize(&derived).unwrap())
        );
        assert_eq!(
            spec.components.get(gen_core_flux3::TEXT_ENCODER_COMPONENT),
            Some(&WeightsSource::Dir(std::fs::canonicalize(&te).unwrap()))
        );
        assert_eq!(
            spec.components.get(gen_core_flux3::AUTOENCODER_COMPONENT),
            Some(&WeightsSource::File(
                std::fs::canonicalize(publisher.join("ae.safetensors")).unwrap()
            ))
        );

        // 3. Tampered derived weights fail verification even with allow_quantized_base = true.
        std::fs::write(derived.join("model.safetensors"), b"tampered").unwrap();
        assert!(
            TrainerLoadInputs::resolve_inner(
                &settings,
                &opt_in_plan,
                BASE_ID,
                Some(&manifest),
                platform,
            )
            .is_err(),
            "tampered derived FLUX.3 package must be refused even under QLoRA opt-in"
        );
    }

    /// SW-7435 (NB1): MLX `optimizer_offload = "cpu"` is always refused by the Iris pre-load gate
    /// even when `admitted_at_minimum == true` (D4 only overrides legacy memory-floor refusals,
    /// never invalid-plan / unsupported-backend-option refusals).
    #[test]
    fn sw7435_iris_preflight_gate_refuses_mlx_optimizer_offload_even_under_d4_override() {
        let targets = sceneworks_core::training::builtin_training_targets().targets;
        let iris = targets
            .iter()
            .find(|t| t.id == "iris_3b_generation")
            .expect("iris_3b_generation target");

        let mut offload_cfg = iris.defaults.clone();
        offload_cfg
            .advanced
            .insert("networkType".into(), json!("full"));
        offload_cfg.advanced["iris"]["optimizer_offload"] = json!("cpu");

        // MLX + optimizer_offload = "cpu" must refuse even with admitted_at_minimum = true and huge capacity.
        let err = evaluate_iris_preflight_gate(
            "mlx",
            "iris_3b",
            &offload_cfg,
            1,
            Some(256.0),
            true,
            "job_nb1_mlx",
        )
        .expect_err("MLX optimizer_offload=cpu must never be bypassed by D4");
        assert!(
            matches!(err, WorkerError::InvalidPayload(ref msg) if msg.contains("optimizer_offload")),
            "unexpected error: {err:?}"
        );

        // Positive control: a genuine memory-floor shortfall on MLX (without optimizer_offload=cpu)
        // still honors the D4 override when admitted_at_minimum = true, and refuses when false.
        let mut valid_cfg = iris.defaults.clone();
        valid_cfg
            .advanced
            .insert("networkType".into(), json!("full"));
        assert!(
            evaluate_iris_preflight_gate(
                "mlx",
                "iris_3b",
                &valid_cfg,
                1,
                Some(8.0),
                false,
                "job_nb1_refuse"
            )
            .is_err(),
            "undersized MLX run without D4 must refuse"
        );
        assert_eq!(
            evaluate_iris_preflight_gate(
                "mlx",
                "iris_3b",
                &valid_cfg,
                1,
                Some(8.0),
                true,
                "job_nb1_d4"
            )
            .expect("D4 admitted_at_minimum overrides genuine memory-floor refusal"),
            true
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn trainer_load_inputs_prefer_the_bound_portable_text_encoder() {
        // SW-7030 (review 4533688101): a caller-staged text encoder in the
        // serialized portable aux paths wins over reopening the HF library, so
        // Iris rank processes (which re-resolve with fresh settings) load the
        // exact verified bytes the coordinator staged.
        let dir = tempfile::tempdir().unwrap();
        let settings = test_settings(dir.path());
        let base = dir.path().join("models/base-installed");
        std::fs::create_dir_all(&base).unwrap();
        let staged = dir
            .path()
            .join("models/portable-attempts/route/text_encoder");
        std::fs::create_dir_all(&staged).unwrap();
        // Real descriptor with `required_components: ["text_encoder"]` (`iris_3b`),
        // empty HF cache: without pre-seeding, `resolve_co_requisites_for_tier`
        // fails before the bound path is ever consulted (review 4533885136).
        let _env = crate::test_env::EnvVars::set(&[
            ("HF_HOME", ""),
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
        ]);
        let mut value = plan_json(dir.path(), "iris_train", "iris_3b", "lora", &[]);
        value["__portableAuxPaths"] = json!({"text_encoder": staged.display().to_string()});
        let mut plan = parse(value);
        plan.target.base_model_path = base.display().to_string();

        let inputs = TrainerLoadInputs::resolve(&settings, &plan, "iris_3b").unwrap();
        assert_eq!(
            inputs.components.get("text_encoder"),
            Some(&WeightsSource::Dir(staged)),
            "the bound staged encoder satisfies iris_3b's required_components without the HF cache"
        );

        let mut unbound = plan.clone();
        unbound.extra.remove("__portableAuxPaths");
        assert!(
            TrainerLoadInputs::resolve(&settings, &unbound, "iris_3b").is_err(),
            "without a bound path an uninstalled required component still fails"
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn flux3_native_request_keeps_options_paths_resume_and_exact_base() {
        use gen_core_flux3::training::{
            checkpoint::{publish_bytes, ResumePolicy, TrainingCursor},
            controller, identity, rng,
        };
        use gen_core_flux3::{DitConfig, Flux3Config, SamplerConfig, TextEncoderConfig, VaeConfig};
        use sha2::Digest;
        // A metadata/admission fixture, NOT loaded weights or a native optimizer execution.
        fn observed_identity(
            request: &TrainingRequest,
        ) -> gen_core_flux3::training::ResumeIdentity {
            let config = Flux3Config {
                format_version: 1,
                model: "declared synthetic identity fixture".into(),
                quantization: None,
                torch_dtype: "bf16".into(),
                dit: DitConfig {
                    hidden: 3072,
                    heads: 24,
                    depth: 5,
                    depth_single: 28,
                    mlp_ratio: 3.0,
                    axes_dim: vec![32, 32, 32, 32],
                    theta: 10000.0,
                    image_in_channels: 128,
                    image_cond_in_channels: 128,
                    text_in_channels: 20480,
                    out_modes: vec!["image".into()],
                    vec_in_dim: None,
                    image_rope_scale: 0.5,
                    flow_map: false,
                },
                text_encoder: TextEncoderConfig {
                    path: "text_encoder".into(),
                    tokenizer: "text_encoder".into(),
                    layers: vec![4, 8, 12, 16, 20, 24, 28, 32],
                    pad_multiple: 80,
                    max_tokens: 8192,
                    dtype: "bf16".into(),
                },
                vae: VaeConfig {
                    path: "ae.safetensors".into(),
                    dtype: "bf16".into(),
                },
                sampler: SamplerConfig {
                    steps: 50,
                    guidance: Some(3.5),
                    alpha: 1.0,
                    size: [512, 512],
                },
            };
            identity::validate_release_config(&config).unwrap();
            let options =
                gen_core_flux3::training::options::TrainingOptions::parse(request).unwrap();
            let targets = gen_core_flux3::training::lora_targets(
                &config.dit,
                &request.config.lora_target_modules,
            )
            .unwrap();
            let artifacts = std::collections::BTreeMap::from([(
                "declared synthetic artifact".into(),
                format!(
                    "{:x}",
                    sha2::Sha256::digest(b"synthetic bytes, not a production artifact pin")
                ),
            )]);
            identity::build(
                request,
                &config,
                &options,
                artifacts,
                &targets,
                &[],
                "synthetic-admission-only",
            )
            .unwrap()
        }
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let reference = image.with_file_name("ref.png");
        std::fs::create_dir_all(image.parent().unwrap()).unwrap();
        std::fs::write(&image, b"synthetic path fixture").unwrap();
        std::fs::write(&reference, b"synthetic reference fixture").unwrap();
        let _env = crate::test_env::EnvVars::set(&[
            ("HF_HOME", ""),
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
        ]);
        let settings = test_settings(dir.path());
        let placeholder = dir.path().join("models").join("flux3_klein_base");
        std::fs::create_dir_all(&placeholder).unwrap();
        std::fs::write(placeholder.join("config.json"), "{}").unwrap();
        for edit in [false, true] {
            let target = sceneworks_core::training::flux3::target(edit);
            let mut value = plan_json(
                dir.path(),
                &target.kernel,
                &target.base_model,
                "lora",
                &[&image.display().to_string()],
            );
            value["config"] = serde_json::to_value(&target.defaults).unwrap();
            value["target"]["baseModelRepo"] = json!(target.base_model_repo);
            value["config"]["advanced"]["flux3"]["caption_dropout"] = json!(0.37);
            value["config"]["advanced"]["resume"] = json!(true);
            value["config"]["rank"] = json!(8);
            value["config"]["alpha"] = json!(12);
            value["config"]["gradientAccumulation"] = json!(2);
            if edit {
                value["dataset"]["items"][0]["referenceImagePaths"] =
                    json!([reference.display().to_string()]);
            }
            let mut plan = parse(value);
            let mut missing_receipt = plan.clone();
            missing_receipt.target.base_model_path = placeholder.display().to_string();
            let error = TrainerLoadInputs::resolve(&settings, &missing_receipt, "flux3_klein_base")
                .err()
                .expect("a dry-plan placeholder must never load as an installed base");
            assert!(
                matches!(error, WorkerError::InvalidPayload(message) if message.contains("receipt-backed"))
            );
            let mut omitted = plan.clone();
            for key in ["timestepType", "weightDecay", "flux3"] {
                omitted.config.advanced.remove(key);
            }
            let legacy = engine_training_config(&omitted).expect("valid mapped training config");
            assert_eq!(legacy.timestep_type, "uniform");
            assert!((legacy.weight_decay - 0.0001).abs() < f32::EPSILON);
            assert_eq!(
                legacy.model_options["flux3"]["mode"],
                json!(if edit { "edit" } else { "captioned" })
            );
            std::fs::create_dir_all(&plan.output.output_dir).unwrap();
            let mut prepared = PreparedTrainingInputs::default();
            let mut request =
                training_request_from_plan(&settings, &plan, &mut prepared, false).unwrap();
            for choice in target.limits["timestepTypes"].as_array().unwrap() {
                let mut choice_plan = plan.clone();
                choice_plan
                    .config
                    .advanced
                    .insert("timestepType".into(), choice.clone());
                let choice_request =
                    training_request_from_plan(&settings, &choice_plan, &mut prepared, false)
                        .unwrap();
                let name = choice.as_str().unwrap();
                assert_eq!(choice_request.config.timestep_type, name);
                let expected = match name {
                    "uniform" | "linear" => gen_core_flux3::training::Weighting::None,
                    "sigmoid" | "logit_normal" => gen_core_flux3::training::Weighting::LogitNormal,
                    "mode" => gen_core_flux3::training::Weighting::Mode,
                    "cosmap" => gen_core_flux3::training::Weighting::Cosmap,
                    "sigma_sqrt" => gen_core_flux3::training::Weighting::SigmaSqrt,
                    _ => panic!("unimplemented advertised timestep {name}"),
                };
                assert_eq!(
                    gen_core_flux3::training::options::TrainingOptions::parse(&choice_request)
                        .unwrap()
                        .weighting,
                    expected
                );
            }
            assert_eq!(engine_trainer_id(&plan), Some("flux3_klein_base"));
            assert!(request.config.resume);
            assert_eq!(request.config.rank, 8);
            assert_eq!(request.config.alpha, 12.0);
            assert_eq!(
                request.config.model_options["flux3"]["caption_dropout"],
                json!(0.37)
            );
            assert_eq!(
                request.items[0].reference_image_paths,
                if edit {
                    vec![std::fs::canonicalize(&reference).unwrap()]
                } else {
                    Vec::new()
                }
            );
            assert_eq!(
                request.items[0].image_path,
                std::fs::canonicalize(&image).unwrap()
            );
            assert_eq!(
                request.output_dir,
                std::fs::canonicalize(&plan.output.output_dir).unwrap()
            );
            assert_eq!(request.file_name, plan.output.file_name);
            gen_core_flux3::training::options::TrainingOptions::parse(&request).unwrap();
            assert_eq!(
                request
                    .config
                    .model_options
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["flux3"]
            );
            // Simulate the product retry: same stored plan/output/dataset; only advanced.resume
            // changes. Use the real native identity builder, not a host approximation of its hash.
            let resumed_identity = observed_identity(&request);
            plan.config.advanced.insert("resume".into(), json!(false));
            let original =
                training_request_from_plan(&settings, &plan, &mut prepared, false).unwrap();
            resumed_identity
                .ensure_matches(&observed_identity(&original))
                .unwrap();
            let cursor = TrainingCursor {
                micro_step: 1,
                update_step: 0,
                accumulation_count: 1,
                sampler_epoch: 0,
                sampler_cursor: 1,
                rng_state: rng::state_record(request.config.seed, 1),
                last_loss_bits: Some(0.5f32.to_bits()),
            };
            let policy = ResumePolicy {
                total_micro_steps: request.config.steps as u64,
                accumulation: 2,
                sampler_len: 1,
            };
            cursor
                .validate(
                    policy.total_micro_steps,
                    policy.accumulation,
                    policy.sampler_len,
                )
                .unwrap();
            let metadata = json!({"__metadata__": {
                "format":"flux3-native-training-resume-v1", "identity":resumed_identity.to_metadata().unwrap(),
                "policy":policy.fingerprint(), "cursor":cursor.to_metadata().unwrap()
            }, "synthetic.optimizer.exp_avg":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
               "synthetic.pending_gradient":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}});
            let header = serde_json::to_vec(&metadata).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(0.25f32.to_le_bytes());
            bytes.extend(0.75f32.to_le_bytes());
            std::fs::create_dir_all(&request.output_dir).unwrap();
            let stem = controller::output_stem(&request.file_name).unwrap();
            let saved = publish_bytes(
                &request.output_dir,
                &controller::checkpoint_name(stem, 1, true),
                &bytes,
                &request.cancel,
            )
            .unwrap();
            let admit = |identity: &gen_core_flux3::training::ResumeIdentity| {
                controller::find_resume(
                    &request.output_dir,
                    stem,
                    identity,
                    policy,
                    "flux3-native-training-resume-v1",
                    request.config.seed,
                    &request.cancel,
                )
            };
            assert_eq!(admit(&resumed_identity).unwrap(), Some(saved.clone()));
            assert_eq!(std::fs::read(&saved).unwrap(),bytes,"optimizer and pending-gradient payload must not be rewritten by retry mapping/admission");
            let read = gen_core::weightsmeta::safetensors_file_metadata(&saved).unwrap();
            assert_eq!(
                TrainingCursor::from_metadata(&read["cursor"]).unwrap(),
                cursor
            );
            // A product duplicate forwards a FRESH checkpoint namespace and resume=false. Even
            // native checkpoint lookup/owned restart cleanup there cannot touch the source bundle.
            let mut duplicate_plan = plan.clone();
            duplicate_plan.output.lora_id = format!("lora_duplicate_{edit}");
            duplicate_plan.output.output_dir = dir
                .path()
                .join("loras")
                .join(&duplicate_plan.output.lora_id)
                .display()
                .to_string();
            duplicate_plan
                .config
                .advanced
                .insert("resume".into(), json!(false));
            std::fs::create_dir_all(&duplicate_plan.output.output_dir).unwrap();
            let duplicate =
                training_request_from_plan(&settings, &duplicate_plan, &mut prepared, false)
                    .unwrap();
            assert!(!duplicate.config.resume);
            assert_eq!(
                duplicate.output_dir,
                std::fs::canonicalize(&duplicate_plan.output.output_dir).unwrap()
            );
            assert_ne!(duplicate.output_dir, request.output_dir);
            assert_eq!(duplicate.file_name, request.file_name);
            assert_eq!(
                duplicate.config.model_options,
                original.config.model_options
            );
            assert_eq!(
                controller::find_resume(
                    &duplicate.output_dir,
                    stem,
                    &observed_identity(&duplicate),
                    policy,
                    "flux3-native-training-resume-v1",
                    duplicate.config.seed,
                    &duplicate.cancel
                )
                .unwrap(),
                None
            );
            assert_eq!(
                crate::paths::remove_training_resume_bundles(&duplicate.output_dir, stem).unwrap(),
                0
            );
            assert_eq!(std::fs::read(&saved).unwrap(), bytes);
            assert_eq!(admit(&resumed_identity).unwrap(), Some(saved.clone()));
            let mut wrong_model = resumed_identity.clone();
            wrong_model.base_revision = "f".repeat(40);
            assert!(matches!(
                admit(&wrong_model),
                Err(gen_core::Error::Unsupported(_))
            ));
            request
                .config
                .model_options
                .get_mut("flux3")
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("caption_dropout".into(), json!(0.6));
            let changed_options = observed_identity(&request);
            assert!(matches!(
                admit(&changed_options),
                Err(gen_core::Error::Unsupported(_))
            ));
            request
                .config
                .model_options
                .get_mut("flux3")
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("caption_dropout".into(), json!(0.37));
            std::fs::write(&image, b"changed dataset bytes").unwrap();
            let changed_data = observed_identity(&request);
            assert!(matches!(
                admit(&changed_data),
                Err(gen_core::Error::Unsupported(_))
            ));
            std::fs::write(&image, b"synthetic path fixture").unwrap();
            std::fs::remove_file(saved).unwrap();
            plan.target.base_model = "flux3_klein".to_owned();
            assert!(engine_trainer_id(&plan).is_none());
            assert!(validate_training_target_config(&plan).is_err());
        }
    }

    /// sc-14056 — the full-base-fine-tune signal and submitted checkpointing intent must both reach
    /// the engine config unchanged. Unsupported combinations are rejected by the shared preflight.
    ///
    /// `map_training_config` builds the engine config field-by-field with no `..Default`, so a
    /// dropped field is silent. And `NetworkType::parse("full")` returns `Lora` — it maps every
    /// unknown string to Lora — so a `"full"` plan whose `full_finetune` is not threaded would train
    /// a LoRA adapter AND REPORT SUCCESS. That is the F-055 class this test exists to catch.
    ///
    /// It discriminates in both directions: the LoRA plan maps to `full_finetune == false`, while
    /// the full plan differs only in `networkType` and maps to `full_finetune == true`.
    #[cfg(native_lane)]
    #[test]
    fn map_training_config_threads_full_finetune_and_checkpointing_without_override() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mapped = |network_type: &str| {
            let mut value = plan_json(
                dir.path(),
                "iris_train",
                "iris_3b",
                network_type,
                &[&image.display().to_string()],
            );
            value["config"]["advanced"]["gradientCheckpointing"] = json!(true);
            map_training_config(&parse(value).config).expect("valid mapped training config")
        };

        let lora = mapped("lora");
        assert!(
            !lora.full_finetune,
            "an adapter plan must NOT set full_finetune"
        );
        assert!(
            lora.gradient_checkpointing,
            "the LoRA path still honors the checkbox — this change must not regress it"
        );

        let full = mapped("full");
        assert!(
            full.full_finetune,
            "networkType \"full\" must reach the engine as full_finetune — NetworkType::parse maps \
             it to Lora, so without this the run silently trains an adapter and reports success"
        );
        assert!(
            full.gradient_checkpointing,
            "mapping must preserve explicit intent; preflight owns unsupported-combination errors"
        );
        // The adapter parameterization stays Lora — `full` is not a NetworkType variant (gen-core
        // deliberately kept that enum closed), so the two signals are independent by design.
        assert!(matches!(full.network_type, NetworkType::Lora));

        // Case/whitespace tolerance, matching the rust-api submit predicate.
        assert!(mapped("  FULL ").full_finetune);

        // sc-14055 LoKr, offered from the picker in sc-14056. The failure mode that made `full`
        // dangerous — `NetworkType::parse` mapping every unrecognized string to `Lora`, so the run
        // trains the WRONG network and reports success — applies verbatim to `lokr` if the enum ever
        // loses that arm. Assert the third value THREADS rather than falling back, and that it does
        // not accidentally trip the full-tune flag.
        let lokr = mapped("lokr");
        assert!(
            matches!(lokr.network_type, NetworkType::Lokr),
            "networkType \"lokr\" must reach the engine as NetworkType::Lokr — a silent fallback to \
             Lora would train a plain adapter and report success"
        );
        assert!(
            !lokr.full_finetune,
            "a LoKr adapter run is not a full base fine-tune"
        );
        assert!(
            lokr.gradient_checkpointing,
            "LoKr is an adapter path, so it keeps honoring the checkbox like LoRA"
        );
        assert!(matches!(mapped("  LoKr ").network_type, NetworkType::Lokr));
        // …and the three values are genuinely distinct at the engine boundary: exactly one selects
        // Lokr, exactly one selects the full path, and they are not the same one.
        assert!(matches!(lora.network_type, NetworkType::Lora));
    }

    #[cfg(native_lane)]
    #[test]
    fn training_result_preserves_full_checkpoint_identity_and_network_type() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mut value = plan_json(
            dir.path(),
            "iris_train",
            "iris_3b",
            "full",
            &[&image.display().to_string()],
        );
        value["target"]["outputKind"] = json!("base_checkpoint");
        value["output"]["loraId"] = json!("finetune_iris");
        let plan = parse(value);
        let output = TrainingOutput {
            adapter_path: dir.path().join("models/finetunes/finetune_iris"),
            steps: 1,
            final_loss: 0.25,
        };
        let result = training_result(&plan, &output, &[], &[], &[], 0, 0.0, "candle").unwrap();

        assert_eq!(result["outputKind"], json!("base_checkpoint"));
        assert_eq!(result["networkType"], json!("full"));
        assert_eq!(result["outputId"], json!("finetune_iris"));
        assert_eq!(result["backend"], json!("candle"));
        // sc-2127: a single-resolution run records no bucket rows...
        assert!(!result.contains_key("resolutionBuckets"));

        // ...and a bucketed run records the rows it trained on next to `resolution`.
        let mut bucketed = plan.clone();
        bucketed.config.advanced.insert(
            "resolutionBuckets".to_owned(),
            json!([{ "resolution": 512, "repeats": 16 }, { "resolution": 1024, "repeats": 1 }]),
        );
        let result = training_result(&bucketed, &output, &[], &[], &[], 0, 0.0, "candle").unwrap();
        assert_eq!(
            result["resolutionBuckets"],
            json!([{ "resolution": 512, "repeats": 16 }, { "resolution": 1024, "repeats": 1 }])
        );
        assert_eq!(result["resolution"], json!(bucketed.config.resolution));
    }

    #[cfg(native_lane)]
    #[test]
    fn map_training_config_defaults_when_advanced_is_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mut value = plan_json(
            dir.path(),
            "sdxl_lora",
            "sdxl",
            "lora",
            &[&image.display().to_string()],
        );
        value["config"]["advanced"] = json!({});
        let plan = parse(value);
        let cfg = map_training_config(&plan.config).expect("valid mapped training config");
        assert!(matches!(cfg.network_type, NetworkType::Lora));
        assert!(matches!(cfg.lr_scheduler, LrSchedule::Constant));
        assert_eq!(cfg.lr_warmup_steps, 0);
        assert_eq!(cfg.decompose_factor, -1);
        assert!(cfg.lora_target_modules.is_empty());
        assert_eq!(cfg.timestep_type, "sigmoid");
        assert_eq!(cfg.loss_type, "mse");
        // sc-5637 — absent sample keys ⇒ sampling OFF (sample_every 0), so a legacy plan that omits
        // them trains exactly as before (no previews) rather than erroring.
        assert_eq!(cfg.sample_every, 0);
        assert!(cfg.sample_prompts.is_empty());
        // SW-7436 (OPT-9 / E11): QLoRA is OFF and optimizer precision is FP32 by default.
        assert!(!cfg.qlora_quantized_base);
        assert_eq!(cfg.optimizer_precision, gen_core::OptimizerPrecision::Fp32);
    }

    #[cfg(native_lane)]
    #[test]
    fn sw7436_opt9_qlora_and_optimizer_precision_require_explicit_opt_in_and_thread_to_engine() {
        let dir = tempfile::tempdir().expect("tempdir");
        let models_dir = dir.path().join("models").join("qwen_image_2_1");
        std::fs::create_dir_all(&models_dir).unwrap();
        let settings = test_settings(dir.path());
        let image = dir.path().join("datasets").join("ds-1").join("x.png");

        // 1. Default (no opt-in): qlora_quantized_base = false, allow_quantized_base = false,
        //    optimizer_precision = Fp32.
        let mut default_val = plan_json(
            dir.path(),
            "qwen_image_2_1_lora",
            "qwen_image_2_1",
            "lora",
            &[&image.display().to_string()],
        );
        default_val["target"]["baseModelPath"] = json!(models_dir.display().to_string());
        let default_plan = parse(default_val.clone());
        let default_cfg = engine_training_config(&default_plan).unwrap();
        assert!(!default_cfg.qlora_quantized_base);
        assert_eq!(
            default_cfg.optimizer_precision,
            gen_core::OptimizerPrecision::Fp32
        );
        let default_spec = TrainerLoadInputs::resolve(&settings, &default_plan, "qwen_image_2_1")
            .unwrap()
            .load_spec("qwen_image_2_1", &default_cfg.train_dtype);
        assert!(!default_spec.allow_quantized_base);

        // 2. Explicit user opt-in: qloraQuantizedBase = true + optimizerPrecision = "int8" ->
        //    sets TrainingConfig::qlora_quantized_base = true, LoadSpec::allow_quantized_base = true,
        //    and TrainingConfig::optimizer_precision = OptimizerPrecision::Int8.
        let mut opt_in_val = default_val.clone();
        opt_in_val["config"]["advanced"]["qloraQuantizedBase"] = json!(true);
        opt_in_val["config"]["advanced"]["optimizerPrecision"] = json!("int8");
        let opt_in_plan = parse(opt_in_val);
        let opt_in_cfg = engine_training_config(&opt_in_plan).unwrap();
        assert!(opt_in_cfg.qlora_quantized_base);
        assert_eq!(
            opt_in_cfg.optimizer_precision,
            gen_core::OptimizerPrecision::Int8
        );
        let opt_in_spec = TrainerLoadInputs::resolve(&settings, &opt_in_plan, "qwen_image_2_1")
            .unwrap()
            .load_spec("qwen_image_2_1", &opt_in_cfg.train_dtype);
        assert!(opt_in_spec.allow_quantized_base);

        // 3. Snake-case wire aliases also map identically.
        let mut snake_val = default_val.clone();
        snake_val["config"]["advanced"]["qlora_quantized_base"] = json!(true);
        snake_val["config"]["advanced"]["optimizer_precision"] = json!("int8");
        let snake_plan = parse(snake_val);
        let snake_cfg = engine_training_config(&snake_plan).unwrap();
        assert!(snake_cfg.qlora_quantized_base);
        assert_eq!(
            snake_cfg.optimizer_precision,
            gen_core::OptimizerPrecision::Int8
        );

        // 4. Iris-3B nested `iris.optimizer_precision = "int8"` resolves onto
        //    `TrainingConfig::optimizer_precision = Int8` AND stays consistent with
        //    `gen_core_iris::train::resolve_optimizer_precision`.
        let targets = sceneworks_core::training::builtin_training_targets().targets;
        let find_target = |id: &str| {
            targets
                .iter()
                .find(|t| t.id == id)
                .unwrap_or_else(|| panic!("missing builtin target {id}"))
        };
        let mut iris_val = plan_json(
            dir.path(),
            "iris_train",
            "iris_3b",
            "full",
            &[&image.display().to_string()],
        );
        iris_val["target"]["targetId"] = json!("iris_3b_generation");
        let mut iris_defaults = find_target("iris_3b_generation").defaults.clone();
        iris_defaults
            .advanced
            .insert("networkType".into(), json!("full"));
        iris_defaults.advanced["iris"]["optimizer_precision"] = json!("int8");
        iris_val["config"] = serde_json::to_value(iris_defaults).unwrap();
        let iris_plan = parse(iris_val);
        let iris_cfg = engine_training_config(&iris_plan).unwrap();
        assert_eq!(
            iris_cfg.optimizer_precision,
            gen_core::OptimizerPrecision::Int8
        );
        assert_eq!(
            gen_core_iris::train::resolve_optimizer_precision(
                "iris training",
                iris_cfg.optimizer_precision,
                iris_cfg.model_options["iris"]["optimizer_precision"].as_str(),
            )
            .unwrap(),
            gen_core::OptimizerPrecision::Int8
        );

        // 5. CRITICAL E11 INVARIANT: optimized composition NEVER auto-enables
        //    `qlora_quantized_base` or `optimizer_precision = Int8` for ANY target or lane.
        for lane in ["candle", "mlx"] {
            for target_id in [
                "qwen_image_2_1_lora",
                "wan_t2v_14b_lora",
                "sd3_5_large_lora",
                "krea_2_raw_lora",
                "z_image_turbo_lora",
                "flux3_klein_lora",
                "iris_3b_generation",
                "iris_3b_depth",
                "iris_3b_restore",
            ] {
                let target = find_target(target_id);
                let mut val = plan_json(
                    dir.path(),
                    &target.kernel,
                    &target.base_model,
                    "lora",
                    &[&image.display().to_string()],
                );
                val["target"]["targetId"] = json!(target.id);
                let mut defaults = target.defaults.clone();
                if target.id == "iris_3b_generation" {
                    defaults
                        .advanced
                        .insert("networkType".into(), json!("full"));
                    defaults.advanced["iris"]["repa"] = json!({ "weight": 0.5 });
                }
                val["config"] = serde_json::to_value(defaults).unwrap();
                let plan = parse(val);
                let mut cfg = engine_training_config(&plan).unwrap();
                let _ = crate::admission::training::apply_optimized_training_composition(
                    &mut cfg, &plan, lane,
                );
                assert!(
                    !cfg.qlora_quantized_base,
                    "E11 violation: {target_id} on {lane} auto-enabled qlora_quantized_base"
                );
                assert_eq!(
                    cfg.optimizer_precision,
                    gen_core::OptimizerPrecision::Fp32,
                    "E11 violation: {target_id} on {lane} auto-enabled int8 optimizer"
                );
            }
        }

        // 6. NB2 defense-in-depth: raw/persisted plans for unsupported targets (e.g. SDXL) can
        //    never leak `allow_quantized_base = true` onto `LoadSpec`.
        let sdxl_dir = dir.path().join("models").join("sdxl");
        std::fs::create_dir_all(&sdxl_dir).unwrap();
        let mut sdxl_val = plan_json(
            dir.path(),
            "sdxl_lora",
            "sdxl",
            "lora",
            &[&image.display().to_string()],
        );
        sdxl_val["target"]["baseModelPath"] = json!(sdxl_dir.display().to_string());
        sdxl_val["config"]["advanced"]["qloraQuantizedBase"] = json!(true);
        let sdxl_plan = parse(sdxl_val);
        if let Ok(inputs) = TrainerLoadInputs::resolve(&settings, &sdxl_plan, "sdxl") {
            assert!(
                !inputs.load_spec("sdxl", "bf16").allow_quantized_base,
                "unsupported target must never resolve allow_quantized_base = true"
            );
        }
    }

    #[cfg(native_lane)]
    #[test]
    fn map_training_config_preserves_explicit_resume_intent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mut value = plan_json(
            dir.path(),
            "wan_lora",
            "wan_2_2",
            "lora",
            &[&image.display().to_string()],
        );
        value["config"]["advanced"]["resume"] = json!(true);
        assert!(
            map_training_config(&parse(value).config)
                .expect("valid mapped training config")
                .resume,
            "the worker must not hardcode resume=false; provider preflight decides support"
        );
    }

    /// sc-5637 — the preview-sample config must reach the engine. The mapping builds the engine config
    /// field-by-field (no `..Default`), so a dropped sample field silently disables previews — exactly
    /// the gap this story fixes. Asserts `sampleEvery`/`sampleSteps`/`sampleGuidanceScale`/`samplePrompts`
    /// flow through from the plan's `advanced` bag.
    #[cfg(native_lane)]
    #[test]
    fn map_training_config_wires_sample_fields() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        value["config"]["advanced"]["sampleEvery"] = json!(250);
        value["config"]["advanced"]["sampleSteps"] = json!(8);
        value["config"]["advanced"]["sampleGuidanceScale"] = json!(1.5);
        value["config"]["advanced"]["samplePrompts"] =
            json!(["mychar, studio portrait", "mychar, full body"]);
        let cfg = map_training_config(&parse(value).config).expect("valid mapped training config");
        assert_eq!(cfg.sample_every, 250);
        assert_eq!(cfg.sample_steps, 8);
        assert!((cfg.sample_guidance_scale - 1.5).abs() < 1e-6);
        assert_eq!(
            cfg.sample_prompts,
            vec![
                "mychar, studio portrait".to_owned(),
                "mychar, full body".to_owned()
            ]
        );
    }

    /// sc-8671 — `sampleCount` caps how many previews render (one per prompt, truncated, never padded).
    /// A count below the pool size truncates; a count at/above it leaves the pool intact.
    #[cfg(native_lane)]
    #[test]
    fn map_training_config_caps_sample_prompts_at_count() {
        let dir = tempfile::tempdir().expect("tempdir");
        let image = dir.path().join("datasets").join("ds-1").join("x.png");
        let mut value = plan_json(
            dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image.display().to_string()],
        );
        value["config"]["advanced"]["samplePrompts"] = json!(["p1", "p2", "p3"]);
        value["config"]["advanced"]["sampleCount"] = json!(2);
        let capped = map_training_config(&parse(value.clone()).config)
            .expect("valid mapped training config");
        assert_eq!(
            capped.sample_prompts,
            vec!["p1".to_owned(), "p2".to_owned()]
        );

        // Count >= pool size leaves every prompt (no padding/duplication).
        value["config"]["advanced"]["sampleCount"] = json!(9);
        let uncapped =
            map_training_config(&parse(value).config).expect("valid mapped training config");
        assert_eq!(
            uncapped.sample_prompts,
            vec!["p1".to_owned(), "p2".to_owned(), "p3".to_owned()]
        );
    }

    /// sc-5637 — `write_training_sample` must persist the PNG under
    /// `<sample_root>/step-NNNNNN/<stem>-stepNNNNNN-<index>.png` and return a record carrying
    /// the exact shape the Training Studio reads (`step`/`prompt`/`relativePath`/`numInferenceSteps`/
    /// `guidanceScale`/`sampleSource`), with `relativePath` resolved against the project root. Validates
    /// the worker persistence deterministically (no model weights), so the chain engine→worker→UI shape
    /// is covered without a real-weight run.
    #[cfg(native_lane)]
    #[test]
    fn write_training_sample_writes_png_and_project_relative_record() {
        let project_root = tempfile::tempdir().expect("project root tempdir");
        let output_dir = project_root
            .path()
            .join("training")
            .join("loras")
            .join("lora-1");
        // A 4×2 solid-red RGB bitmap (pixels.len() == 4*2*3).
        let image = gen_core::Image {
            width: 4,
            height: 2,
            pixels: vec![255u8, 0, 0]
                .into_iter()
                .cycle()
                .take(4 * 2 * 3)
                .collect(),
        };
        let sample_root = output_dir.join("samples");
        let record = write_training_sample(
            Some(sample_root.as_path()),
            Some(project_root.path()),
            "mychar",
            250,
            2,
            "mychar, studio portrait",
            image,
            8,
            1.5,
        )
        .expect("sample persists");

        let png = sample_root
            .join("step-000250")
            .join("mychar-step000250-2.png");
        assert!(png.exists(), "preview PNG written to {}", png.display());
        assert_eq!(record.get("step").unwrap(), 250);
        assert_eq!(record.get("prompt").unwrap(), "mychar, studio portrait");
        assert_eq!(record.get("sampleSource").unwrap(), "live_adapter");
        assert_eq!(record.get("numInferenceSteps").unwrap(), 8);
        assert!((record.get("guidanceScale").unwrap().as_f64().unwrap() - 1.5).abs() < 1e-6);
        assert_eq!(
            record.get("relativePath").unwrap(),
            "training/loras/lora-1/samples/step-000250/mychar-step000250-2.png"
        );
        // The PNG must decode back to the source dimensions.
        let decoded = image::open(&png).expect("re-open png").to_rgb8();
        assert_eq!((decoded.width(), decoded.height()), (4, 2));
    }

    /// sc-9812 (F-075 follow-up) — INTEGRATION-level guard for the caller-symmetry regression the
    /// unit test above cannot catch. `SamplePersister::new` derives its two `strip_prefix` operands
    /// from DIFFERENT provenance: `output_dir` from `resolve_training_output_dir`
    /// (`normalize_app_managed_path` -> `normalize_existing_or_absolute`, canonicalized) and
    /// `project_root` from the project store (`get_project(...).path`, persisted LEXICALLY as
    /// `data_dir.join(...).display()`). On macOS the app data dir under `/var/...` canonicalizes to
    /// `/private/var/...`, so before the fix the two forms diverged and `write_training_sample`'s
    /// `strip_prefix` dropped `relativePath` from every project-scoped sample record. We build the
    /// project root the way `project_store` does (a real `create_project`), NOT a hand-matched
    /// lexical pair, and assert the record's `relativePath` is populated and correct. This FAILS
    /// before the `SamplePersister::new` canonicalization and PASSES after.
    #[cfg(native_lane)]
    #[test]
    fn sample_persister_populates_relative_path_for_project_store_provisioned_root() {
        let data_dir = tempfile::tempdir().expect("data dir tempdir");
        let settings = test_settings(data_dir.path());

        // Provision the project exactly as production does: the store persists `path`
        // lexically (`project_path.display().to_string()`), which on macOS keeps the
        // `/var/...` form even though the real path resolves under `/private/var/...`.
        let store = ProjectStore::new(settings.data_dir.to_path_buf(), "test");
        let project = store
            .create_project("Char Studio")
            .expect("project provisions");

        // Project-scoped output lives under the owning project's tree, the default scope.
        // `resolve_training_output_dir` (via `normalize_app_managed_path`) canonicalizes it,
        // so this is the operand whose form diverges from the lexical `project.path`.
        let output_dir = PathBuf::from(&project.path).join("loras").join("lora-1");

        let mut plan_value = plan_json(
            data_dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &["x.png"],
        );
        plan_value["output"]["outputDir"] = json!(output_dir.display().to_string());
        plan_value["output"]["fileName"] = json!("mychar.safetensors");
        let plan = parse(plan_value);

        let job: JobSnapshot = serde_json::from_value(json!({
            "id": "job-1",
            "type": "train_lora",
            "status": "running",
            "projectId": project.id,
            "projectName": "Char Studio",
            "payload": {},
            "result": {},
            "requestedGpu": "auto",
            "assignedGpu": null,
            "workerId": "test-worker",
            "progress": 0.0,
            "stage": "queued",
            "message": "queued",
            "error": null,
            "etaSeconds": null,
            "elapsedSeconds": null,
            "attempts": 1,
            "sourceJobId": null,
            "duplicateOfJobId": null,
            "cancelRequested": false,
            "createdAt": "2026-07-04T00:00:00Z",
            "updatedAt": "2026-07-04T00:00:00Z",
            "startedAt": null,
            "completedAt": null,
            "canceledAt": null,
            "lastHeartbeatAt": null
        }))
        .expect("job snapshot deserializes");

        // Drive the REAL provenance — this is where the two operands are resolved.
        let mut finalized_config = finalize_training_config(
            map_training_config(&plan.config).expect("valid mapped training config"),
            &plan,
        );
        // Deliberately differ from the raw-plan mapping to model a backend finalize override.
        // The persister must receive the exact config handed to the trainer, not remap the plan.
        finalized_config.sample_steps = 37;
        let persister = SamplePersister::new(&settings, &job, &plan, finalized_config.clone());
        assert_eq!(
            persister.cfg.sample_steps, finalized_config.sample_steps,
            "preview persistence uses the trainer's finalized config"
        );
        let resolved_sample_root = persister
            .sample_root
            .clone()
            .expect("sample root resolves under the projects tree");
        let resolved_project_root = persister
            .project_root
            .clone()
            .expect("project root resolves from the store");

        let image = gen_core::Image {
            width: 4,
            height: 2,
            pixels: vec![255u8, 0, 0]
                .into_iter()
                .cycle()
                .take(4 * 2 * 3)
                .collect(),
        };
        let record = write_training_sample(
            Some(resolved_sample_root.as_path()),
            Some(resolved_project_root.as_path()),
            &persister.stem,
            250,
            2,
            "mychar, studio portrait",
            image,
            8,
            1.5,
        )
        .expect("sample persists");

        // The regression: before the fix, `strip_prefix(project_root)` fails on macOS and this
        // key is absent. It must be present and project-root-relative (the shape the Training
        // Studio resolves as `/api/v1/projects/<id>/files/<relativePath>`).
        let relative = record
            .get("relativePath")
            .and_then(|value| value.as_str())
            .expect("relativePath is populated for a project-scoped sample");
        assert!(
            !relative.is_empty(),
            "relativePath must be non-empty, got {relative:?}"
        );
        assert_eq!(
            relative, "loras/lora-1/samples/step-000250/mychar-step000250-2.png",
            "relativePath must be project-root-relative"
        );
    }

    /// The global-scope hole the two tests above cannot catch: both nest `output_dir` INSIDE the
    /// project root, so `strip_prefix(project_root)` succeeds no matter what `resolve_sample_root`
    /// does. A run with `advanced.outputScope: "global"` — offered on every training target — puts
    /// `output_dir` at `<data>/loras/<lora_id>`, outside the project tree entirely. Before the fix
    /// the strip failed, every record carried only an absolute `path`, `trainingSampleToAsset`
    /// returned `null` for all of them, and the Training Studio rendered nothing while the PNGs
    /// accumulated on disk. Drives the REAL provenance (`SamplePersister::new` against a
    /// store-provisioned project) and asserts previews land under the owning project with a
    /// populated, correct `relativePath`.
    #[cfg(native_lane)]
    #[test]
    fn sample_persister_parks_global_scope_previews_under_the_owning_project() {
        let data_dir = tempfile::tempdir().expect("data dir tempdir");
        let settings = test_settings(data_dir.path());
        let store = ProjectStore::new(settings.data_dir.to_path_buf(), "test");
        let project = store
            .create_project("Char Studio")
            .expect("project provisions");

        // `plan_json` already points `output.outputDir` at `<data>/loras/<lora_id>` — the
        // global-scope layout, outside the project tree.
        let mut plan_value = plan_json(
            data_dir.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &["x.png"],
        );
        plan_value["output"]["fileName"] = json!("mychar.safetensors");
        let plan = parse(plan_value);
        assert!(
            !PathBuf::from(&plan.output.output_dir).starts_with(&project.path),
            "fixture must model GLOBAL scope: output dir outside the project tree"
        );

        let job: JobSnapshot = serde_json::from_value(json!({
            "id": "job-1",
            "type": "train_lora",
            "status": "running",
            "projectId": project.id,
            "projectName": "Char Studio",
            "payload": {},
            "result": {},
            "requestedGpu": "auto",
            "assignedGpu": null,
            "workerId": "test-worker",
            "progress": 0.0,
            "stage": "queued",
            "message": "queued",
            "error": null,
            "etaSeconds": null,
            "elapsedSeconds": null,
            "attempts": 1,
            "sourceJobId": null,
            "duplicateOfJobId": null,
            "cancelRequested": false,
            "createdAt": "2026-07-26T00:00:00Z",
            "updatedAt": "2026-07-26T00:00:00Z",
            "startedAt": null,
            "completedAt": null,
            "canceledAt": null,
            "lastHeartbeatAt": null
        }))
        .expect("job snapshot deserializes");

        let finalized_config = finalize_training_config(
            map_training_config(&plan.config).expect("valid mapped training config"),
            &plan,
        );
        let persister = SamplePersister::new(&settings, &job, &plan, finalized_config);
        let sample_root = persister
            .sample_root
            .clone()
            .expect("sample root resolves for a global-scope run");
        let project_root = persister
            .project_root
            .clone()
            .expect("project root resolves from the store");
        assert!(
            sample_root.starts_with(&project_root),
            "global-scope previews must be parked under the owning project, got {}",
            sample_root.display()
        );

        let image = gen_core::Image {
            width: 4,
            height: 2,
            pixels: vec![255u8, 0, 0]
                .into_iter()
                .cycle()
                .take(4 * 2 * 3)
                .collect(),
        };
        let record = write_training_sample(
            Some(sample_root.as_path()),
            Some(project_root.as_path()),
            &persister.stem,
            250,
            2,
            "mychar, studio portrait",
            image,
            8,
            1.5,
        )
        .expect("sample persists");

        let relative = record
            .get("relativePath")
            .and_then(|value| value.as_str())
            .expect("relativePath is populated for a global-scope sample");
        assert_eq!(
            relative, "training/samples/lora-1/step-000250/mychar-step000250-2.png",
            "relativePath must be project-root-relative so the Studio can resolve it"
        );
        // The record must point at a PNG that actually exists at the relative location the UI
        // will request — not just carry a well-formed string.
        let served = project_root.join(relative);
        assert!(
            served.exists(),
            "the served path must resolve to the written PNG: {}",
            served.display()
        );
    }

    /// A forged `output.loraId` must not walk previews out of the project tree. `lora_id` is joined
    /// as a directory component by `resolve_sample_root`, so a `../…` id is rejected and the run
    /// falls back to the (unservable) adapter-side directory rather than escaping.
    #[cfg(native_lane)]
    #[test]
    fn resolve_sample_root_rejects_traversing_lora_id() {
        let project_root = PathBuf::from("/data/projects/char.sceneworks");
        let output_dir = PathBuf::from("/data/loras/lora-1");

        assert_eq!(
            resolve_sample_root(Some(&output_dir), Some(&project_root), "lora-1"),
            Some(project_root.join("training").join("samples").join("lora-1")),
            "a plain id parks previews under the project"
        );
        for forged in ["../../escape", "/etc", "..", "a/b"] {
            assert_eq!(
                resolve_sample_root(Some(&output_dir), Some(&project_root), forged),
                Some(output_dir.join("samples")),
                "forged loraId {forged:?} must fall back beside the adapter, never escape"
            );
        }
        // No owning project: previews stay beside the adapter (nothing can serve them anyway).
        assert_eq!(
            resolve_sample_root(Some(&output_dir), None, "lora-1"),
            Some(output_dir.join("samples"))
        );
        // Project-scope runs keep the pre-existing layout, byte for byte.
        let nested = project_root.join("loras").join("lora-1");
        assert_eq!(
            resolve_sample_root(Some(&nested), Some(&project_root), "lora-1"),
            Some(nested.join("samples")),
            "project-scope layout must be unchanged"
        );
    }

    /// Real-weights smoke (sc-4732 + sc-4764): load the Kolors trainer from the installed
    /// `Kwai-Kolors/Kolors-diffusers` snapshot and run two LoRA micro-steps on a one-image dataset.
    /// Proves the worker links `mlx-gen-kolors` (the `load_trainer("kolors", …)` registration), the
    /// snapshot's overlaid `tokenizer/tokenizer.json` (sc-4764) lets the trainer construct, and a
    /// real step runs (finite loss) + writes an adapter on the Mac GPU. The trainer loads the base
    /// at **f32** (engine choice for clean autograd), so this is memory-heavy. Run on demand:
    /// `cargo test -p sceneworks-worker --lib -- --ignored kolors_real_weights_trains --nocapture`.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs real Kolors weights (+ tokenizer.json overlay) + Metal device; f32 base is heavy"]
    fn kolors_real_weights_trains_a_lora_step() {
        let home = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME set"));
        let snapshot = std::fs::read_dir(
            home.join(".cache/huggingface/hub/models--Kwai-Kolors--Kolors-diffusers/snapshots"),
        )
        .expect("kolors snapshots dir")
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.is_dir())
        .expect("a kolors snapshot dir");
        assert!(
            snapshot.join("tokenizer").join("tokenizer.json").exists(),
            "kolors snapshot is missing the overlaid tokenizer.json (sc-4764)"
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let image_path = tmp.path().join("swatch.png");
        image::RgbImage::from_fn(512, 512, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        })
        .save(&image_path)
        .expect("write test image");
        let output_dir = tmp.path().join("out");
        std::fs::create_dir_all(&output_dir).unwrap();

        let config = TrainingConfig {
            rank: 4,
            alpha: 4.0,
            learning_rate: 1e-4,
            steps: 2,
            batch_size: 1,
            gradient_accumulation: 1,
            gradient_checkpointing: false,
            // sc-14056: LoRA-path harness; the full base fine-tune is opt-in.
            full_finetune: false,
            train_dtype: "bf16".to_owned(),
            resolution: 512,
            save_every: 0,
            seed: 42,
            optimizer: "adamw".to_owned(),
            weight_decay: 0.0,
            lr_scheduler: LrSchedule::parse("constant"),
            lr_warmup_steps: 0,
            network_type: NetworkType::parse("lora"),
            decompose_factor: -1,
            lora_target_modules: Vec::new(),
            timestep_type: "sigmoid".to_owned(),
            timestep_bias: "balanced".to_owned(),
            loss_type: "mse".to_owned(),
            trigger_word: None,
            sample_every: 0,
            sample_prompts: Vec::new(),
            sample_steps: 20,
            sample_guidance_scale: 1.0,
            resume: false,
            control_type: None,
            model_options: Default::default(),
            // epic 2123 technique knobs (inference pin advance) stay at their off defaults.
            ..Default::default()
        };
        let request = TrainingRequest {
            items: vec![TrainingItem {
                reference_image_paths: Vec::new(),
                image_path,
                caption: "a colorful test swatch".to_owned(),
                control_image_path: None,
                subject_mask_path: None,
                model_options: Default::default(),
            }],
            config,
            output_dir: output_dir.clone(),
            file_name: "kolors_smoke.safetensors".to_owned(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };

        let mut trainer = crate::inference_runtime::load_trainer(
            "kolors",
            &LoadSpec::new(WeightsSource::Dir(snapshot)),
        )
        .expect("kolors trainer loads (tokenizer.json present)");
        trainer
            .validate(&request)
            .expect("trainer accepts the plan");
        let mut last_loss = f32::NAN;
        let output = trainer
            .train(&request, &mut |progress| {
                if let TrainingProgress::Training { loss, .. } = progress {
                    last_loss = loss;
                }
            })
            .expect("training runs a step");

        eprintln!(
            "[kolors-train-smoke] steps={} final_loss={} last_step_loss={} adapter={}",
            output.steps,
            output.final_loss,
            last_loss,
            output.adapter_path.display()
        );
        assert!(output.steps >= 1, "expected at least one micro-step");
        assert!(output.final_loss.is_finite(), "final loss must be finite");
        assert!(last_loss.is_finite(), "a training-step loss was observed");
        assert!(
            output_dir.join("kolors_smoke.safetensors").exists(),
            "trained adapter was written"
        );
    }

    /// Real-weights production-scale smoke (sc-4881 / sc-4874+4886+4887, Part A4): load the
    /// z-image trainer from the installed `Tongyi-MAI/Z-Image-Turbo` snapshot and run two LoRA
    /// micro-steps **at resolution 1024 with `train_dtype="bf16"`** — the exact configuration
    /// that SIGKILL-OOM'd the worker before this fix (the 1024² first step materialized ~135 GB,
    /// over the 128 GB unified-memory budget). The image *count* doesn't change the first-step peak (batch 1;
    /// the peak is the per-step forward graph), so a one-image dataset faithfully reproduces the
    /// memory profile of the 221-image production run. Passing step 1 with a finite loss proves
    /// bf16 brings the peak under budget through the **full worker path** (`map_training_config`
    /// → `load_trainer` → `train`), not just the engine isolation tests. `gradient_checkpointing`
    /// stays off here to prove bf16 alone is sufficient. Run on demand:
    /// `cargo test -p sceneworks-worker --lib -- --ignored z_image_1024_bf16 --nocapture`.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs real Z-Image-Turbo weights + Metal device; loads the full model and peaks ~44 GB at 1024"]
    fn z_image_1024_bf16_trains_past_the_first_step() {
        let home = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME set"));
        let snapshot = std::fs::read_dir(
            home.join(".cache/huggingface/hub/models--Tongyi-MAI--Z-Image-Turbo/snapshots"),
        )
        .expect("z-image snapshots dir")
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.is_dir())
        .expect("a z-image snapshot dir");

        let tmp = tempfile::tempdir().expect("tempdir");
        let image_path = tmp.path().join("swatch.png");
        image::RgbImage::from_fn(1024, 1024, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        })
        .save(&image_path)
        .expect("write test image");
        let output_dir = tmp.path().join("out");
        std::fs::create_dir_all(&output_dir).unwrap();

        let config = TrainingConfig {
            rank: 4,
            alpha: 4.0,
            learning_rate: 1e-4,
            steps: 2,
            batch_size: 1,
            gradient_accumulation: 1,
            // The fix under test: bf16 forward, checkpointing OFF — bf16 alone must suffice.
            gradient_checkpointing: false,
            // sc-14056: LoRA-path harness; the full base fine-tune is opt-in.
            full_finetune: false,
            train_dtype: "bf16".to_owned(),
            resolution: 1024,
            save_every: 0,
            seed: 42,
            optimizer: "adamw".to_owned(),
            weight_decay: 0.0,
            lr_scheduler: LrSchedule::parse("constant"),
            lr_warmup_steps: 0,
            network_type: NetworkType::parse("lora"),
            decompose_factor: -1,
            lora_target_modules: Vec::new(),
            timestep_type: "sigmoid".to_owned(),
            timestep_bias: "balanced".to_owned(),
            loss_type: "mse".to_owned(),
            trigger_word: None,
            sample_every: 0,
            sample_prompts: Vec::new(),
            sample_steps: 20,
            sample_guidance_scale: 1.0,
            resume: false,
            control_type: None,
            model_options: Default::default(),
            // epic 2123 technique knobs (inference pin advance) stay at their off defaults.
            ..Default::default()
        };
        let request = TrainingRequest {
            items: vec![TrainingItem {
                reference_image_paths: Vec::new(),
                image_path,
                caption: "a colorful test swatch".to_owned(),
                control_image_path: None,
                subject_mask_path: None,
                model_options: Default::default(),
            }],
            config,
            output_dir: output_dir.clone(),
            file_name: "z_image_1024_smoke.safetensors".to_owned(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };

        let mut trainer = crate::inference_runtime::load_trainer(
            "z_image_turbo",
            &LoadSpec::new(WeightsSource::Dir(snapshot)),
        )
        .expect("z-image trainer loads");
        trainer
            .validate(&request)
            .expect("trainer accepts the plan");
        let mut last_loss = f32::NAN;
        let output = trainer
            .train(&request, &mut |progress| {
                if let TrainingProgress::Training { loss, .. } = progress {
                    last_loss = loss;
                }
            })
            .expect("training survives the 1024 first step (no OOM)");

        eprintln!(
            "[z-image-1024-bf16-smoke] steps={} final_loss={} last_step_loss={} adapter={}",
            output.steps,
            output.final_loss,
            last_loss,
            output.adapter_path.display()
        );
        assert!(
            output.steps >= 1,
            "expected at least one micro-step past step 1"
        );
        assert!(output.final_loss.is_finite(), "final loss must be finite");
        assert!(last_loss.is_finite(), "a training-step loss was observed");
        assert!(
            output_dir.join("z_image_1024_smoke.safetensors").exists(),
            "trained adapter was written"
        );
    }

    // ── sc-7817: candle (Windows/CUDA + Linux/NVIDIA) real-weight training smokes ──────────────────
    // The off-Mac twins of the macOS real-weight smokes above. They prove the CUDA bundle explicitly
    // includes each candle trainer, resolves it via `crate::inference_runtime::load_trainer(id, …)`,
    // and runs a real step on the CUDA GPU through
    // the full worker path. Release build only (the GPU smokes hit the debug_assert dup-id panic in
    // debug, per the candle CI-gap note).

    /// Resolve a snapshot directory for an HF repo from the local Hugging Face hub cache, the way
    /// `resolve_base_model_path` hands the worker a base model dir. Honors `HF_HUB_CACHE`, then
    /// `HF_HOME/hub`, then `%USERPROFILE%\.cache\huggingface\hub` (the Windows default). `repo_dir`
    /// is the hub's `models--<org>--<name>` directory; `require` (when non-empty) filters snapshots
    /// to one containing that child, so a partial download is skipped.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    fn candle_hf_snapshot(repo_dir: &str, require: &str) -> std::path::PathBuf {
        let hub = std::env::var_os("HF_HUB_CACHE")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HF_HOME").map(|h| std::path::PathBuf::from(h).join("hub"))
            })
            .or_else(|| {
                std::env::var_os("USERPROFILE").map(|p| {
                    std::path::PathBuf::from(p)
                        .join(".cache")
                        .join("huggingface")
                        .join("hub")
                })
            })
            .expect("an HF hub cache (HF_HUB_CACHE / HF_HOME / %USERPROFILE%) must be resolvable");
        let snapshots = hub.join(repo_dir).join("snapshots");
        std::fs::read_dir(&snapshots)
            .unwrap_or_else(|error| panic!("read {}: {error}", snapshots.display()))
            .flatten()
            .map(|entry| entry.path())
            .find(|path| path.is_dir() && (require.is_empty() || path.join(require).exists()))
            .unwrap_or_else(|| {
                panic!(
                    "no snapshot under {} containing {require:?}",
                    snapshots.display()
                )
            })
    }

    /// Shared body for the candle real-weight training smokes: two LoRA micro-steps on a one-image
    /// swatch dataset, asserting a finite loss and a written adapter — the candle twin of the macOS
    /// `z_image_1024_bf16_trains_past_the_first_step` / `kolors_real_weights_*` smokes.
    ///
    /// `gradient_checkpointing` matters per-family on candle: UNLIKE MLX/torch, candle's matmul
    /// backward materializes a gradient for the FROZEN base weight too, so a dense backward over a
    /// multi-billion-param DiT (Z-Image, Krea Raw 12B, LTX 22B, Wan) OOMs even at 512² on a 96 GB card — checkpointing
    /// (sc-5246) recomputes activations and avoids retaining those frozen-weight grads. SDXL's smaller
    /// U-Net fits dense; Z-Image needs checkpointing on. (A real training job carries this from its
    /// preset; the smoke sets it explicitly per family.)
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    fn candle_real_weights_smoke(
        engine_id: &str,
        snapshot: &std::path::Path,
        resolution: u32,
        gradient_checkpointing: bool,
        file_name: &str,
    ) {
        let tmp = tempfile::tempdir().expect("tempdir");
        let image_path = tmp.path().join("swatch.png");
        image::RgbImage::from_fn(resolution, resolution, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        })
        .save(&image_path)
        .expect("write test image");
        let output_dir = tmp.path().join("out");
        std::fs::create_dir_all(&output_dir).unwrap();

        let config = TrainingConfig {
            rank: 4,
            alpha: 4.0,
            learning_rate: 1e-4,
            steps: 2,
            batch_size: 1,
            gradient_accumulation: 1,
            gradient_checkpointing,
            // This shared CUDA adapter harness exercises SDXL-family adapters only. Mage full-base
            // coverage has its own production-registry smoke and checkpoint contract.
            full_finetune: false,
            train_dtype: "bf16".to_owned(),
            resolution,
            save_every: 0,
            seed: 42,
            optimizer: "adamw".to_owned(),
            weight_decay: 0.0,
            lr_scheduler: LrSchedule::parse("constant"),
            lr_warmup_steps: 0,
            network_type: NetworkType::parse("lora"),
            decompose_factor: -1,
            lora_target_modules: Vec::new(),
            timestep_type: "sigmoid".to_owned(),
            timestep_bias: "balanced".to_owned(),
            loss_type: "mse".to_owned(),
            trigger_word: None,
            sample_every: 0,
            sample_prompts: Vec::new(),
            sample_steps: 20,
            sample_guidance_scale: 1.0,
            resume: false,
            control_type: None,
            model_options: Default::default(),
            // epic 2123 technique knobs (inference pin advance) stay at their off defaults.
            ..Default::default()
        };
        let request = TrainingRequest {
            items: vec![TrainingItem {
                reference_image_paths: Vec::new(),
                image_path,
                caption: "a colorful test swatch".to_owned(),
                control_image_path: None,
                subject_mask_path: None,
                model_options: Default::default(),
            }],
            config,
            output_dir: output_dir.clone(),
            file_name: file_name.to_owned(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };

        let mut trainer = crate::inference_runtime::load_trainer(
            engine_id,
            &LoadSpec::new(WeightsSource::Dir(snapshot.to_path_buf())),
        )
        .unwrap_or_else(|error| {
            panic!("candle {engine_id} trainer loads from the runtime catalog: {error}")
        });
        trainer
            .validate(&request)
            .expect("trainer accepts the plan");
        let mut last_loss = f32::NAN;
        let output = trainer
            .train(&request, &mut |progress| {
                if let TrainingProgress::Training { loss, .. } = progress {
                    last_loss = loss;
                }
            })
            .expect("training runs a step");

        eprintln!(
            "[candle-train-smoke {engine_id}] steps={} final_loss={} last_step_loss={} adapter={}",
            output.steps,
            output.final_loss,
            last_loss,
            output.adapter_path.display()
        );
        assert!(output.steps >= 1, "expected at least one micro-step");
        assert!(output.final_loss.is_finite(), "final loss must be finite");
        assert!(last_loss.is_finite(), "a training-step loss was observed");
        // Assert on the path the trainer actually wrote (`output.adapter_path`), not
        // `output_dir.join(file_name)` — the Wan MoE trainer emits a `{stem}.high_noise` /
        // `{stem}.low_noise` PAIR (adapter_path points at the high-noise expert), so a bare `file_name`
        // check is wrong for it; the single-adapter families write exactly `file_name`.
        assert!(
            output.adapter_path.exists(),
            "trained adapter was written at {}",
            output.adapter_path.display()
        );
    }

    /// sc-7817 — the candle SDXL training smoke. Loads `load_trainer("sdxl", …)` from the installed
    /// `stabilityai/stable-diffusion-xl-base-1.0` diffusers snapshot (`text_encoder/ text_encoder_2/
    /// unet/`) and trains two LoRA micro-steps; the smaller U-Net fits a dense backward (no
    /// checkpointing). GPU-validated on RTX PRO 6000 (2 steps, finite loss ~0.02, adapter written).
    /// Run on demand on the RTX box (one smoke per GPU — two full models at once OOM):
    /// `cargo test -p sceneworks-worker --lib --features backend-candle -- --ignored candle_sdxl_real_weights --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs real SDXL weights + a CUDA device; run one smoke per GPU (two full models OOM)"]
    fn candle_sdxl_real_weights_trains_a_lora_step() {
        let snapshot =
            candle_hf_snapshot("models--stabilityai--stable-diffusion-xl-base-1.0", "unet");
        candle_real_weights_smoke(
            "sdxl",
            &snapshot,
            512,
            false,
            "candle_sdxl_smoke.safetensors",
        );
    }

    /// sc-10618 — the candle (CUDA) twin of the macOS Illustrious train smoke. Points the config-blind
    /// `load_trainer("sdxl", …)` at an Illustrious turnkey's dense `bf16/` tier (the tier
    /// `resolve_base_model_path` trains from) and runs a LoRA micro-step, proving the candle SDXL trainer
    /// trains the Illustrious base on CUDA exactly as it trains stock SDXL — Illustrious differs only in
    /// its base weights (the gen crates are config-blind). Upstream ships a single-file LDM (no plain
    /// diffusers repo), so point `ILL_CANDLE_BF16_DIR` at the turnkey's `bf16/` tier on the RTX box:
    /// `ILL_CANDLE_BF16_DIR=/hfcache/models--SceneWorks--illustrious-xl-v1-mlx/snapshots/<rev>/bf16 \
    ///   cargo test -p sceneworks-worker --lib --features backend-candle --release -- \
    ///   --ignored candle_illustrious_real_weights --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs an Illustrious turnkey bf16 tier + a CUDA device; set ILL_CANDLE_BF16_DIR"]
    fn candle_illustrious_real_weights_trains_a_lora_step() {
        let Some(dir) = std::env::var_os("ILL_CANDLE_BF16_DIR")
            .map(std::path::PathBuf::from)
            .filter(|p| p.join("unet").is_dir())
        else {
            eprintln!(
                "ILL_CANDLE_BF16_DIR unset or missing unet/ — skipping candle Illustrious smoke"
            );
            return;
        };
        candle_real_weights_smoke(
            "sdxl",
            &dir,
            512,
            false,
            "candle_illustrious_lora.safetensors",
        );
    }

    /// sc-7817 — the candle Z-Image training smoke. Loads `load_trainer("z_image_turbo", …)` from the
    /// installed `Tongyi-MAI/Z-Image-Turbo` snapshot and trains two LoRA micro-steps with
    /// **gradient checkpointing ON** — REQUIRED on candle: the Z-Image DiT's dense backward OOMs even
    /// at 512² on a 96 GB card because candle materializes a grad for the frozen base weight too
    /// (sc-5246; the Wan-14B finding). Run on demand on the RTX box (one smoke per GPU):
    /// `cargo test -p sceneworks-worker --lib --features backend-candle -- --ignored candle_z_image_real_weights --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs real Z-Image-Turbo weights + a CUDA device; run one smoke per GPU (two full models OOM)"]
    fn candle_z_image_real_weights_trains_a_lora_step() {
        let snapshot = candle_hf_snapshot("models--Tongyi-MAI--Z-Image-Turbo", "");
        candle_real_weights_smoke(
            "z_image_turbo",
            &snapshot,
            512,
            true,
            "candle_z_image_smoke.safetensors",
        );
    }

    /// sc-8671 GPU-VAL — proves `sampleCount` caps the rendered previews end-to-end on the candle
    /// path: a 3-prompt pool with `sampleCount=2` must (a) reach the engine as exactly 2 prompts via
    /// the real `map_training_config` mapping, and (b) render exactly 2 preview PNGs per sample step
    /// (the engine renders one image per prompt), which `write_training_sample` persists to
    /// `<out>/samples/step-NNNNNN/`. Trains Z-Image-Turbo (checkpointing ON, required on candle) with
    /// `sampleEvery=1`, `sampleSteps=4` (fast preview). Needs candle-gen ≥ #1008 (the preview-sample
    /// emission). Run on the RTX box:
    /// `HF_HUB_CACHE=D:\hfcache CUDA_VISIBLE_DEVICES=0 cargo test -p sceneworks-worker --lib --features backend-candle --release -- --ignored candle_sample_count_caps_previews --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs real Z-Image-Turbo weights + a CUDA device; GPU-val for sc-8671 sampleCount cap"]
    fn candle_sample_count_caps_previews() {
        let snapshot = candle_hf_snapshot("models--Tongyi-MAI--Z-Image-Turbo", "");
        let tmp = tempfile::tempdir().expect("tempdir");
        let image_path = tmp.path().join("swatch.png");
        image::RgbImage::from_fn(512, 512, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        })
        .save(&image_path)
        .expect("write test image");
        let output_dir = tmp.path().join("out");
        std::fs::create_dir_all(&output_dir).unwrap();

        // Drive the REAL merged mapping: a 3-prompt pool capped at sampleCount=2 must map to exactly
        // 2 engine prompts (one preview per prompt), proving training_jobs::resolve_sample_prompts.
        let pool = ["alpha portrait", "beta full body", "gamma outdoors"];
        let mut value = plan_json(
            tmp.path(),
            "z_image_lora",
            "z_image_turbo",
            "lora",
            &[&image_path.display().to_string()],
        );
        value["config"]["advanced"]["sampleEvery"] = json!(1);
        value["config"]["advanced"]["sampleSteps"] = json!(4);
        value["config"]["advanced"]["sampleGuidanceScale"] = json!(1.0);
        value["config"]["advanced"]["sampleCount"] = json!(2);
        value["config"]["advanced"]["samplePrompts"] = json!(pool);
        value["config"]["advanced"]["gradientCheckpointing"] = json!(true);
        let mut config =
            map_training_config(&parse(value).config).expect("valid mapped training config");
        assert_eq!(
            config.sample_prompts,
            vec!["alpha portrait".to_owned(), "beta full body".to_owned()],
            "sampleCount=2 must cap the 3-prompt pool to the first 2 prompts"
        );
        // Speed overrides for the smoke — keep the mapped sample_* fields (the thing under test).
        // steps=2 (not 1): the engine skips sampling on the final step, so a single step never previews.
        config.steps = 2;
        config.rank = 4;
        config.alpha = 4.0;
        config.batch_size = 1;
        config.resolution = 512;
        config.train_dtype = "bf16".to_owned();

        let stem = "zimage_sample_cap";
        // Capture the preview params before `config` moves into the request.
        let preview_steps = config.sample_steps;
        let preview_guidance = config.sample_guidance_scale;
        let request = TrainingRequest {
            items: vec![TrainingItem {
                reference_image_paths: Vec::new(),
                image_path,
                caption: "a colorful test swatch".to_owned(),
                control_image_path: None,
                subject_mask_path: None,
                model_options: Default::default(),
            }],
            config,
            output_dir: output_dir.clone(),
            file_name: format!("{stem}.safetensors"),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };

        let mut trainer = crate::inference_runtime::load_trainer(
            "z_image_turbo",
            &LoadSpec::new(WeightsSource::Dir(snapshot.to_path_buf())),
        )
        .expect("candle z_image trainer loads");
        trainer
            .validate(&request)
            .expect("trainer accepts the plan");

        // Persist each preview exactly as the worker does, recording (step, prompt) for assertions.
        let mut rendered: Vec<(u32, u32, String)> = Vec::new();
        trainer
            .train(&request, &mut |progress| {
                if let TrainingProgress::Sample {
                    step,
                    index,
                    prompt,
                    image,
                    ..
                } = progress
                {
                    write_training_sample(
                        // This smoke drives the engine directly, with no owning project, so it
                        // uses the adapter-side sample root `resolve_sample_root` picks for a
                        // project-less run.
                        Some(&output_dir.join("samples")),
                        None,
                        stem,
                        step,
                        index,
                        &prompt,
                        image,
                        preview_steps,
                        preview_guidance,
                    )
                    .expect("preview PNG persists");
                    rendered.push((step, index, prompt));
                }
            })
            .expect("training + sampling runs");

        eprintln!("[sc-8671 GPU-val] rendered previews: {rendered:?}");
        assert!(
            !rendered.is_empty(),
            "at least one sample step must render (sampleEvery=1)"
        );
        // Per sample step: exactly 2 previews (== sampleCount), never 3 — and only the first 2 prompts.
        use std::collections::BTreeMap;
        let mut per_step: BTreeMap<u32, Vec<String>> = BTreeMap::new();
        for (step, _index, prompt) in &rendered {
            per_step.entry(*step).or_default().push(prompt.clone());
        }
        for (step, prompts) in &per_step {
            assert_eq!(
                prompts.len(),
                2,
                "step {step} must render exactly sampleCount=2 previews, got {prompts:?}"
            );
            assert!(
                prompts.contains(&"alpha portrait".to_owned())
                    && prompts.contains(&"beta full body".to_owned()),
                "step {step} must use the first 2 pool prompts, got {prompts:?}"
            );
            assert!(
                !prompts.contains(&"gamma outdoors".to_owned()),
                "the 3rd pool prompt must be capped out at step {step}"
            );
        }
        // Each rendered preview must exist on disk in the worker's layout. The engine numbers samples
        // 1-based within a step, so check the indices actually emitted rather than assuming 0-based.
        for (step, index, _prompt) in &rendered {
            let png = output_dir
                .join("samples")
                .join(format!("step-{step:06}"))
                .join(format!("{stem}-step{step:06}-{index}.png"));
            assert!(png.exists(), "preview PNG missing: {}", png.display());
        }
    }

    /// sc-7817 — the candle Wan A14B **T2V** training smoke. Loads `load_trainer("wan2_2_t2v_14b", …)`
    /// from the installed `Wan-AI/Wan2.2-T2V-A14B-Diffusers` snapshot (`tokenizer/ text_encoder/
    /// transformer/ transformer_2/ vae/`) and trains two LoRA micro-steps — the MoE alternates one
    /// high-noise expert step + one low-noise. Gradient checkpointing is REQUIRED: the two 14B experts
    /// are the working set (~56 GB bf16), so a dense backward materializes ~another model of
    /// frozen-weight grads on candle and OOMs (the Wan-14B finding). Run on demand (one smoke per GPU):
    /// `cargo test -p sceneworks-worker --lib --features backend-candle -- --ignored candle_wan_real_weights --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs real Wan2.2-T2V-A14B weights + a CUDA device; run one smoke per GPU (two 14B experts)"]
    fn candle_wan_real_weights_trains_a_lora_step() {
        let snapshot =
            candle_hf_snapshot("models--Wan-AI--Wan2.2-T2V-A14B-Diffusers", "transformer_2");
        candle_real_weights_smoke(
            "wan2_2_t2v_14b",
            &snapshot,
            256,
            true,
            "candle_wan_smoke.safetensors",
        );
    }

    /// sc-8614 — the candle Krea 2 training smoke. Loads `load_trainer("krea_2_raw", …)` from the
    /// installed `krea/Krea-2-Raw` diffusers snapshot (`transformer/ text_encoder/ vae/`) and trains
    /// two LoRA micro-steps at 256² with **gradient checkpointing ON** — REQUIRED on candle: the Raw
    /// 12B DiT's dense backward OOMs because candle materializes a grad for the frozen base weight too
    /// (the Z-Image/Wan-14B finding). The adapter records `family: krea_2` and applies at Krea 2 Turbo
    /// inference (family match, no base-model gating). Needs the `krea/Krea-2-Raw` base model
    /// installed (the sibling catalog story sc-8613 ships the off-Mac download). Run on demand on the
    /// RTX box (one smoke per GPU):
    /// `cargo test -p sceneworks-worker --lib --features backend-candle -- --ignored candle_krea_real_weights --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs real krea/Krea-2-Raw weights + a CUDA device; run one smoke per GPU (12B DiT)"]
    fn candle_krea_real_weights_trains_a_lora_step() {
        let snapshot = candle_hf_snapshot("models--krea--Krea-2-Raw", "transformer");
        candle_real_weights_smoke(
            "krea_2_raw",
            &snapshot,
            256,
            true,
            "candle_krea_smoke.safetensors",
        );
    }

    /// sc-13870 — Windows/Linux CUDA walking skeleton for the actual SceneWorks LTX training seam.
    /// Unlike the shared direct-trainer smoke, this starts from a resolved SceneWorks plan and uses
    /// `engine_trainer_id`, `map_training_config` + `finalize_training_config`, and
    /// `training_text_encoder` to build the exact `LoadSpec` the worker execution path uses. It then
    /// trains one 64px step, requires cache + training progress, inspects the saved PEFT A/B factors
    /// and requires a non-zero trained B, then drops the trainer and renders the candle inference
    /// generator with and without that adapter at the same seed. The unequal frames are the
    /// cross-repo usability proof: the output is not merely a non-empty file accepted by the loader;
    /// it carries a learned residual that changes production inference.
    ///
    /// Run on the RTX box:
    /// `SCENEWORKS_LTX_Q4_DIR=E:\huggingface\hub\models--SceneWorks--ltx-2.3-mlx\snapshots\<rev>\q4 \
    ///  CUDA_VISIBLE_DEVICES=0 cargo test -p sceneworks-worker --lib --features backend-candle \
    ///  --release -- --ignored candle_ltx_worker_path_trains_and_applies_adapter --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs the real SceneWorks LTX q4+Gemma turnkey and a CUDA device"]
    fn candle_ltx_worker_path_trains_and_applies_adapter() {
        let q4 = std::env::var_os("SCENEWORKS_LTX_Q4_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                candle_hf_snapshot("models--SceneWorks--ltx-2.3-mlx", "q4").join("q4")
            });
        assert!(
            q4.join("transformer.safetensors").is_file(),
            "q4 transformer"
        );
        assert!(q4.join("quantize_config.json").is_file(), "q4 quant config");

        let tmp = tempfile::tempdir().expect("tempdir");
        let dataset = tmp.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset).expect("dataset");
        let image_path = dataset.join("swatch.png");
        image::RgbImage::from_fn(64, 64, |x, y| {
            image::Rgb([(x * 4) as u8, (y * 4) as u8, 128])
        })
        .save(&image_path)
        .expect("training image");

        let image_string = image_path.display().to_string();
        let mut value = plan_json(
            tmp.path(),
            "ltx_mlx_lora",
            "ltx_2_3",
            "lora",
            &[&image_string],
        );
        value["target"]["modality"] = json!("video");
        value["target"]["family"] = json!("ltx-video");
        value["target"]["baseModelPath"] = json!(q4.display().to_string());
        value["config"]["rank"] = json!(4);
        value["config"]["alpha"] = json!(4);
        value["config"]["steps"] = json!(1);
        value["config"]["gradientAccumulation"] = json!(1);
        value["config"]["resolution"] = json!(64);
        value["config"]["saveEvery"] = json!(0);
        value["config"]["optimizer"] = json!("adamw");
        value["config"]["advanced"]["mixedPrecision"] = json!("bf16");
        value["config"]["advanced"]["gradientCheckpointing"] = json!(false);
        value["config"]["advanced"]["loraTargetModules"] =
            json!(["to_q", "to_k", "to_v", "to_out.0"]);
        value["config"]["advanced"]["sampleEvery"] = json!(0);
        value["output"]["outputDir"] = json!(tmp.path().join("out").display().to_string());
        value["output"]["fileName"] = json!("ltx-worker-e2e.safetensors");
        let plan = parse(value);

        let engine_id = engine_trainer_id(&plan).expect("worker maps LTX trainer id");
        assert_eq!(engine_id, "ltx_2_3");
        let config = finalize_training_config(
            map_training_config(&plan.config).expect("valid mapped training config"),
            &plan,
        );
        assert!(
            config.gradient_checkpointing,
            "22B LTX must checkpoint on candle"
        );
        assert_eq!(
            config.train_dtype, "f32",
            "candle LTX's validated train dtype"
        );

        let text_encoder = training_text_encoder(engine_id, &q4, None)
            .expect("worker resolves bundled sibling Gemma");
        let gemma = match &text_encoder {
            WeightsSource::Dir(path) => path,
            WeightsSource::File(_) => panic!("Gemma must resolve as a directory"),
        };
        assert_eq!(gemma, &q4.parent().expect("snapshot root").join("gemma"));

        let output_dir = tmp.path().join("out");
        std::fs::create_dir_all(&output_dir).expect("output");
        let request = TrainingRequest {
            items: vec![TrainingItem {
                reference_image_paths: Vec::new(),
                image_path,
                caption: "a colorful test swatch".to_owned(),
                control_image_path: None,
                subject_mask_path: None,
                model_options: Default::default(),
            }],
            config,
            output_dir,
            file_name: "ltx-worker-e2e.safetensors".to_owned(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };
        let mut spec = LoadSpec::new(WeightsSource::Dir(q4.clone()));
        spec.text_encoder = Some(text_encoder.clone());
        let mut trainer = crate::inference_runtime::load_trainer(engine_id, &spec)
            .expect("runtime catalog exposes LTX trainer");
        trainer
            .validate(&request)
            .expect("mapped worker request validates");
        let mut saw_caching = false;
        let mut saw_training = false;
        let output = trainer
            .train(&request, &mut |progress| match progress {
                TrainingProgress::Caching { .. } => saw_caching = true,
                TrainingProgress::Training { .. } => saw_training = true,
                _ => {}
            })
            .expect("worker-mapped LTX training runs");
        drop(trainer);

        assert!(saw_caching, "worker receives caching progress");
        assert!(saw_training, "worker receives training progress");
        let bytes = std::fs::metadata(&output.adapter_path)
            .expect("adapter metadata")
            .len();
        assert!(bytes > 8, "adapter is non-empty: {bytes} bytes");

        let tensors = runtime_cuda::media::candle_core::safetensors::load(
            &output.adapter_path,
            &runtime_cuda::media::candle_core::Device::Cpu,
        )
        .expect("saved adapter is valid safetensors");
        let a_count = tensors
            .keys()
            .filter(|key| key.ends_with(".lora_A.weight"))
            .count();
        let b_factors: Vec<_> = tensors
            .iter()
            .filter(|(key, _)| key.ends_with(".lora_B.weight"))
            .collect();
        assert!(a_count > 0, "saved adapter must contain LoRA A factors");
        assert_eq!(
            a_count,
            b_factors.len(),
            "every saved LoRA A factor must have a matching B factor"
        );
        assert!(
            b_factors.iter().any(|(_, tensor)| {
                tensor
                    .to_dtype(runtime_cuda::media::candle_core::DType::F32)
                    .and_then(|tensor| tensor.abs())
                    .and_then(|tensor| tensor.max_all())
                    .and_then(|tensor| tensor.to_scalar::<f32>())
                    .is_ok_and(|value| value > 0.0)
            }),
            "one optimizer step must update at least one LoRA B factor"
        );

        let render = |adapter: Option<std::path::PathBuf>| {
            let adapters = adapter
                .map(|path| {
                    vec![gen_core::AdapterSpec::new(
                        path,
                        16.0,
                        gen_core::AdapterKind::Lora,
                    )]
                })
                .unwrap_or_default();
            let mut inference_spec =
                LoadSpec::new(WeightsSource::Dir(q4.clone())).with_adapters(adapters);
            inference_spec.text_encoder = Some(text_encoder.clone());
            assert!(
                inference_spec.quantize.is_none(),
                "the pre-packed q4 tier must reach the provider with quantize=None"
            );
            let generator = crate::inference_runtime::load("ltx_2_3_distilled", &inference_spec)
                .expect("candle LTX inference load");
            assert_eq!(generator.descriptor().id, "ltx_2_3_distilled");
            let generation = gen_core::GenerationRequest {
                prompt: "a colorful test swatch".to_owned(),
                width: 256,
                height: 256,
                frames: Some(1),
                steps: Some(8),
                seed: Some(11),
                ..Default::default()
            };
            let output = generator
                .generate(&generation, &mut |_| {})
                .expect("candle LTX inference render");
            let gen_core::GenerationOutput::Video { frames, .. } = output else {
                panic!("expected LTX video output");
            };
            assert_eq!(frames.len(), 1);
            assert_eq!((frames[0].width, frames[0].height), (256, 256));
            assert!(
                frames[0].pixels.iter().any(|&value| value != 0),
                "rendered frame must not be all black"
            );
            frames.into_iter().next().expect("one frame").pixels
        };
        let base_pixels = render(None);
        let adapted_pixels = render(Some(output.adapter_path));
        assert_ne!(
            base_pixels, adapted_pixels,
            "the trained adapter must have an observable production inference effect"
        );
    }

    /// sc-10163 (epic 10159 B2) — the candle Krea pose-**ControlNet** training smoke. Drives the exact
    /// studio path — `crate::inference_runtime::load_trainer("krea_2_control", …).train(req)` — over real (target, pose
    /// skeleton, caption) triples from the COCO-pose dataset, proving the control trainer is reachable
    /// through the worker's registry, trains a control branch end-to-end on the frozen 12B Krea base
    /// (checkpointing forced on), and emits an overlay whose meta `kind` is derived from `control_type`
    /// (sc-10722). Uses the S0-validated Krea-2-Turbo base. Run on demand on the RTX box (one per GPU):
    /// `CONTROL_DATA=D:\sceneworks-pose-controlnet\spike cargo test -p sceneworks-worker --lib \
    ///    --features backend-candle --release -- --ignored candle_krea_control_real_weights --nocapture`
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs real Krea-2-Turbo weights + the COCO-pose dataset + a CUDA device (12B DiT). Set CONTROL_DATA"]
    fn candle_krea_control_real_weights_trains_a_branch_step() {
        let snapshot = candle_hf_snapshot("models--krea--Krea-2-Turbo", "transformer");
        let data = std::path::PathBuf::from(
            std::env::var("CONTROL_DATA").expect("set CONTROL_DATA to the pose dataset dir"),
        );
        let steps = std::env::var("KC_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8u32);
        let max_items = std::env::var("KC_ITEMS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32usize);

        // Read the control manifest → (target, control image, caption) triples. The A2 folder-ingest
        // pipeline (sc-10161) emits the canonical `control` key + `kind`; the older COCO-pose spike
        // datasets keyed the condition as `pose`, so accept `control` first and fall back to `pose`.
        let manifest =
            std::fs::read_to_string(data.join("manifest.jsonl")).expect("read manifest.jsonl");
        let items: Vec<TrainingItem> = manifest
            .lines()
            .filter(|l| !l.trim().is_empty())
            .take(max_items)
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).expect("manifest row");
                let field = |k: &str| {
                    v.get(k)
                        .and_then(|s| s.as_str())
                        .unwrap_or_else(|| panic!("manifest row missing {k}"))
                        .to_string()
                };
                let control = v
                    .get("control")
                    .or_else(|| v.get("pose"))
                    .and_then(|s| s.as_str())
                    .unwrap_or_else(|| panic!("manifest row missing control/pose"))
                    .to_string();
                TrainingItem::with_control(
                    data.join(field("target")),
                    field("caption"),
                    data.join(control),
                )
            })
            .collect();
        assert!(!items.is_empty(), "no items in {}", data.display());
        eprintln!("krea_control smoke: {} items, {steps} steps", items.len());

        let output_dir_guard = tempfile::Builder::new()
            .prefix("krea-control-smoke-")
            .tempdir()
            .expect("temp dir");
        let output_dir = output_dir_guard.path();
        let config = TrainingConfig {
            steps,
            resolution: 512,
            gradient_accumulation: 1,
            gradient_checkpointing: true,
            train_dtype: "bf16".to_owned(),
            control_type: Some("pose".to_owned()),
            save_every: 0,
            seed: 42,
            ..Default::default()
        };
        let request = TrainingRequest {
            items,
            config,
            output_dir: output_dir.to_path_buf(),
            file_name: "krea_pose_control.safetensors".to_owned(),
            trigger_words: Vec::new(),
            cancel: CancelFlag::new(),
        };

        let mut trainer = crate::inference_runtime::load_trainer(
            "krea_2_control",
            &LoadSpec::new(WeightsSource::Dir(snapshot)),
        )
        .expect("candle krea_2_control trainer loads (candle_gen_krea linked)");
        trainer
            .validate(&request)
            .expect("control trainer accepts the request");

        let mut last_loss = f32::NAN;
        let out = trainer
            .train(&request, &mut |progress| match progress {
                TrainingProgress::Caching { current, total }
                    if current == 1 || current == total =>
                {
                    eprintln!("caching {current}/{total}");
                }
                TrainingProgress::Training { step, total, loss } => {
                    last_loss = loss;
                    eprintln!("step {step}/{total} loss {loss:.5}");
                }
                _ => {}
            })
            .expect("control training runs");

        eprintln!(
            "DONE overlay={} steps={} final_loss={} (last {last_loss:.5})",
            out.adapter_path.display(),
            out.steps,
            out.final_loss
        );
        assert!(out.adapter_path.exists(), "overlay written");
        assert!(out.final_loss.is_finite(), "final loss finite");
        // The overlay meta records the control `kind` derived from control_type (sc-10722).
        let meta = std::fs::read_to_string(out.adapter_path.with_extension("json"))
            .expect("overlay meta sidecar");
        assert!(
            meta.contains("pose_control_branch"),
            "overlay kind must derive from control_type: {meta}"
        );
    }
}

#[cfg(test)]
#[path = "training_jobs/prepared_async_tests.rs"]
mod prepared_async_tests;
