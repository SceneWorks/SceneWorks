//! Fork a completed trainer's recovery state into a new output namespace.
//! Tensor bytes, optimizer moments, update counters and dataset identities stay unchanged;
//! only the explicitly extended schedule horizon changes in the copied metadata.

use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    path::Path,
};

use serde_json::{json, Value};

use crate::training_paths::{safe_weight_filename, training_resume_stem};

#[derive(Debug)]
pub enum TrainingContinuationError {
    Invalid(String),
    Io(std::io::Error),
}

impl std::fmt::Display for TrainingContinuationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(detail) => formatter.write_str(detail),
            Self::Io(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for TrainingContinuationError {}

impl From<std::io::Error> for TrainingContinuationError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

fn refused(message: impl Into<String>) -> TrainingContinuationError {
    TrainingContinuationError::Invalid(message.into())
}

/// Both directories must be server-owned and confined before calling. `destination` must
/// not exist. Publication is atomic; failures leave the original and destination untouched.
pub fn fork_completed_training_checkpoint(
    source: &Path,
    destination: &Path,
    file_name: &str,
    completed_steps: u32,
    total_steps: u32,
) -> Result<(), TrainingContinuationError> {
    if completed_steps == 0 || total_steps <= completed_steps {
        return Err(refused("Additional training steps must be positive."));
    }
    let file_name = safe_weight_filename(file_name, "Training fileName").map_err(refused)?;
    let stem = training_resume_stem(&file_name);
    let source = source.canonicalize()?;
    let moss_bundle = source.join(format!("{stem}-step{completed_steps:06}.moss-state"));
    match fs::symlink_metadata(&moss_bundle) {
        Ok(_) => {
            return fork_moss_checkpoint(
                &moss_bundle,
                destination,
                stem,
                completed_steps,
                total_steps,
            );
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let snapshot_name = format!("{stem}-step{completed_steps:06}.resume.safetensors");
    let snapshot = source.join(&snapshot_name).canonicalize().map_err(|_| refused(
        "This run has no recovery checkpoint at its completed step. Its exported LoRA is preserved, but cannot be continued with optimizer state."
    ))?;
    if !snapshot.starts_with(&source) || !snapshot.is_file() {
        return Err(refused("Training checkpoint escapes the source run."));
    }
    if !crate::safetensors::file_is_structurally_valid(&snapshot) {
        return Err(refused("Training checkpoint is truncated or malformed."));
    }
    let mut input = fs::File::open(&snapshot)?;
    let source_metadata = input.metadata()?;
    let descriptor = crate::safetensors::read_header(
        &mut input,
        source_metadata.len(),
        crate::safetensors::MAX_ADAPTER_HEADER_BYTES,
        crate::safetensors::HeaderJsonPolicy::RejectDuplicateKeys,
    )
    .map_err(|error| refused(format!("Invalid training checkpoint: {error}")))?;
    let mut header = descriptor.value;
    let meta = header
        .get_mut("__metadata__")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| refused("Training checkpoint is missing recovery metadata."))?;
    if meta
        .get("step")
        .and_then(Value::as_str)
        .and_then(|n| n.parse::<u32>().ok())
        != Some(completed_steps)
        || meta
            .get("update_idx")
            .and_then(Value::as_str)
            .and_then(|n| n.parse::<u32>().ok())
            .is_none()
    {
        return Err(refused(
            "Training checkpoint does not match the completed step.",
        ));
    }
    let candle = meta.get("format").and_then(Value::as_str) == Some("candle-gen-resume-v1");
    let mlx =
        !meta.contains_key("format") && meta.get("optimizer").and_then(Value::as_str).is_some();
    if !candle && !mlx {
        return Err(refused(
            "This trainer's checkpoint format does not support continuation yet.",
        ));
    }
    if let Some(identity) = meta.get("training_config").and_then(Value::as_str) {
        let prefix = format!("steps={completed_steps};");
        let remainder = identity
            .strip_prefix(&prefix)
            .ok_or_else(|| refused("Checkpoint schedule does not match the completed run."))?;
        meta.insert(
            "training_config".into(),
            json!(format!("steps={total_steps};{remainder}")),
        );
    } else if candle {
        return Err(refused(
            "Training checkpoint is missing its configuration identity.",
        ));
    }
    let parent = destination
        .parent()
        .ok_or_else(|| refused("Invalid continuation output directory."))?;
    fs::create_dir_all(parent)?;
    if destination.exists() {
        return Err(refused("Continuation output directory already exists."));
    }
    let staging = tempfile::Builder::new()
        .prefix(".continue-")
        .tempdir_in(parent)?;
    if mlx {
        let name = snapshot_name.replace(".resume.safetensors", ".optim.safetensors");
        let optimizer = source
            .join(&name)
            .canonicalize()
            .map_err(|_| refused("Training checkpoint is missing its optimizer state."))?;
        if !optimizer.starts_with(&source) || !optimizer.is_file() {
            return Err(refused("Training optimizer state escapes the source run."));
        }
        if !crate::safetensors::file_is_structurally_valid(&optimizer) {
            return Err(refused(
                "Training optimizer checkpoint is truncated or malformed.",
            ));
        }
        fs::copy(optimizer, staging.path().join(name))?;
    }
    input.seek(SeekFrom::Start(descriptor.data_start))?;
    let mut encoded = serde_json::to_vec(&header).map_err(|error| refused(error.to_string()))?;
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(staging.path().join(snapshot_name))?;
    output.write_all(&(encoded.len() as u64).to_le_bytes())?;
    output.write_all(&encoded)?;
    std::io::copy(&mut input, &mut output)?;
    let after = input.metadata()?;
    if after.len() != source_metadata.len()
        || after.modified().ok() != source_metadata.modified().ok()
    {
        return Err(refused(
            "Source checkpoint changed during the copy; wait for its writer to stop.",
        ));
    }
    output.sync_all()?;
    drop(output);
    fs::rename(staging.path(), destination)?;
    Ok(())
}

fn fork_moss_checkpoint(
    source: &Path,
    destination: &Path,
    stem: &str,
    completed_steps: u32,
    total_steps: u32,
) -> Result<(), TrainingContinuationError> {
    use gen_core_moss_image::moss_image_training::recovery::{self, bundle};
    use sha2::{Digest, Sha256};

    let invalid = |error| {
        refused(format!(
            "MOSS continuation checkpoint verification failed: {error}"
        ))
    };
    let mut state = bundle::read(source).map_err(invalid)?;
    let original_state = state.clone();
    let original_metadata: Value = serde_json::from_slice(&fs::read(source.join("run.json"))?)
        .map_err(|error| refused(error.to_string()))?;
    if state.version != recovery::STATE_VERSION || state.stream_version != recovery::STREAM_VERSION
    {
        return Err(refused("Unsupported MOSS continuation checkpoint version."));
    }
    let mut controls: std::collections::BTreeMap<String, Value> =
        serde_json::from_str(&state.effective_identity.effective_config)
            .map_err(|error| refused(format!("Invalid MOSS effective controls: {error}")))?;
    let accumulation = controls
        .get("gradient_accumulation")
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or_else(|| refused("Invalid MOSS checkpoint accumulation."))?;
    if controls.get("format").and_then(Value::as_str) != Some("moss-effective-controls-v2")
        || controls
            .get("original_horizon_steps")
            .and_then(Value::as_u64)
            != Some(u64::from(completed_steps))
        || state.step != completed_steps
        || u64::from(state.step) % accumulation != 0
        || u64::from(state.update) != u64::from(state.step) / accumulation
        || state.accumulated_tokens != 0
    {
        return Err(refused(
            "MOSS checkpoint does not match the completed run's optimizer boundary and schedule.",
        ));
    }
    let identity_digest = |controls: &str| {
        format!(
            "{:x}",
            Sha256::digest(format!(
                "{}:{}:{}:{}:{}:{}",
                recovery::STATE_VERSION,
                recovery::STREAM_VERSION,
                state.effective_identity.source_checkpoint,
                state.effective_identity.dataset_fingerprint,
                state.plan_identity,
                controls
            ))
        )
    };
    if identity_digest(&state.effective_identity.effective_config)
        != state.effective_identity.digest
    {
        return Err(refused(
            "MOSS checkpoint configuration identity is inconsistent.",
        ));
    }
    controls.insert("original_horizon_steps".into(), json!(total_steps));
    let effective_config =
        serde_json::to_string(&controls).map_err(|error| refused(error.to_string()))?;
    state.effective_identity.digest = identity_digest(&effective_config);
    state.effective_identity.effective_config = effective_config;
    let mut continued_metadata = original_metadata.clone();
    continued_metadata
        .as_object_mut()
        .ok_or_else(|| refused("MOSS checkpoint metadata must be an object."))?
        .insert("effective_identity".into(), json!(state.effective_identity));

    let parent = destination
        .parent()
        .ok_or_else(|| refused("Invalid continuation output directory."))?;
    if destination.exists() {
        return Err(refused("Continuation output directory already exists."));
    }
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".continue-")
        .tempdir_in(parent)?;
    let copied = staging.path().join("source");
    fs::create_dir(&copied)?;
    for name in [
        "complete.json",
        "run.json",
        "tensors.safetensors",
        "optimizer.safetensors",
    ] {
        let file = source.join(name);
        if !fs::symlink_metadata(&file)?.file_type().is_file() {
            return Err(refused(
                "MOSS checkpoint files must be regular owned files.",
            ));
        }
        fs::copy(file, copied.join(name))?;
    }
    let original = bundle::read(&copied).map_err(invalid)?;
    let copied_metadata: Value = serde_json::from_slice(&fs::read(copied.join("run.json"))?)
        .map_err(|error| refused(error.to_string()))?;
    if original != original_state || copied_metadata != original_metadata {
        return Err(refused(
            "Source checkpoint changed during the copy; wait for its writer to stop.",
        ));
    }
    let output = staging.path().join("output");
    bundle::publish(&output, stem, &state, |path| {
        fs::write(
            path.join("run.json"),
            serde_json::to_vec(&continued_metadata)
                .map_err(|error| gen_core::Error::Msg(error.to_string()))?,
        )?;
        for name in ["tensors.safetensors", "optimizer.safetensors"] {
            fs::rename(copied.join(name), path.join(name))?;
        }
        Ok(())
    })
    .map_err(invalid)?;
    fs::rename(output, destination)?;
    Ok(())
}
