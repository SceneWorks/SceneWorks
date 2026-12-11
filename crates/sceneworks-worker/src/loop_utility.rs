//! Resolve the selected Loop-9B tier from the same server-owned manifest as portable admission.
use crate::{JsonObject, Settings, WorkerError, WorkerResult};
use sceneworks_core::loop_utility;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The optional, catalog-pinned predictor uses the shared companion-head admission and fallback.
/// Its snapshot may also contain BF16 target shards; the engine opens only `mtp.safetensors`.
pub(crate) fn installed_mtp_head(data_dir: &Path, payload: &JsonObject) -> Option<PathBuf> {
    let entry = manifest_entry(payload)?;
    let row = entry.get("downloads")?.as_array()?.iter().find(|row| {
        row.get("componentId").and_then(Value::as_str) == Some("mtp_head")
            && row.get("coRequisite").and_then(Value::as_bool) == Some(true)
    })?;
    let snapshot = crate::huggingface_pinned_snapshot_dir(
        data_dir,
        row.get("repo")?.as_str()?,
        row.get("revision")?.as_str()?,
    )?;
    loop_utility::missing_snapshot_files(row, &snapshot)?
        .is_empty()
        .then_some(snapshot)
}

/// Loop's refine-cache load from `weights_dir`: batch describe's load
/// ([`describer_load`](crate::batch_describe_jobs::describer_load)) naming the job's installed MTP
/// head, so every Loop feature shares one resident model (SW-F394).
pub(crate) fn load(
    weights_dir: &Path,
    data_dir: &Path,
    payload: &JsonObject,
) -> (
    gen_core::core_llm::LoadSpec,
    gen_core::core_llm::ModelRequirements,
) {
    crate::batch_describe_jobs::describer_load(
        crate::batch_describe_jobs::DescribeModel::Loop,
        weights_dir,
        None,
        installed_mtp_head(data_dir, payload).map(|dir| dir.to_string_lossy().into_owned()),
    )
}

/// All Loop utility paths use the same vision-capable provider and resident snapshot. Only JSON
/// tasks apply a constraint to the decoding request itself.
pub(crate) fn requirements() -> gen_core::core_llm::ModelRequirements {
    use gen_core::core_llm::{Constraint, ModelRequirements};
    ModelRequirements::default()
        .with_vision()
        .with_constraint(Constraint::Json)
}

/// The Loop tier a job selects: its `variant`, or the default tier when it names none.
pub(crate) fn job_tier(payload: &JsonObject) -> WorkerResult<&'static str> {
    loop_utility::tier(payload.get("variant").and_then(Value::as_str))
        .map_err(WorkerError::InvalidPayload)
}

/// The selected tier and its installed weights directory, read from the job's catalog row and the
/// pinned snapshot. Checks nothing about memory.
pub(crate) fn installed_weights(
    settings: &Settings,
    payload: &JsonObject,
) -> WorkerResult<(&'static str, PathBuf)> {
    let tier = job_tier(payload)?;
    let missing = || {
        WorkerError::InvalidPayload(format!(
        "The {tier} tier of {} is unavailable or incomplete. Download that exact tier in the Model Manager.",
        loop_utility::MODEL_NAME
    ))
    };
    let entry = manifest_entry(payload).ok_or_else(missing)?;
    let row = loop_utility::download(entry, std::env::consts::OS, tier).ok_or_else(missing)?;
    let repo = row
        .get("repo")
        .and_then(Value::as_str)
        .ok_or_else(missing)?;
    let revision = row
        .get("revision")
        .and_then(Value::as_str)
        .ok_or_else(missing)?;
    let snapshot = crate::huggingface_pinned_snapshot_dir(&settings.data_dir, repo, revision)
        .ok_or_else(missing)?;
    let weights = weights_directory(row, &snapshot).ok_or_else(missing)?;
    Ok((tier, weights))
}

/// The tier's memory floor on this platform's lane (`mlx` on macOS, `candle` elsewhere), from the
/// catalog entry the API attached to the job. `None` when the entry names none.
pub(crate) fn tier_floor_gb(payload: &JsonObject, tier: &str) -> Option<f64> {
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    manifest_entry(payload)?
        .get(backend)?
        .get("minMemoryGbByTier")?
        .get(tier)?
        .as_f64()
}

/// Refuse a tier whose floor exceeds what this worker has, with the two numbers. A missing floor or
/// budget refuses nothing.
pub(crate) fn fit_refusal(
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
) -> WorkerResult<()> {
    if let crate::fit_gate::FitDecision::TooBig {
        needed_gb,
        available_gb,
    } = crate::fit_gate::fit_decision(needed_gb, available_gb)
    {
        let domain = if cfg!(target_os = "macos") {
            crate::admission::BudgetDomain::UnifiedMemory
        } else {
            crate::admission::BudgetDomain::DeviceVram
        };
        return Err(crate::admission::memory_refusal_gb(
            domain,
            "loop_tier_floor",
            needed_gb,
            available_gb,
            format!(
                "{} {tier} needs {needed_gb:.1} GB of memory, but this worker has {available_gb:.1} GB available. Select a smaller installed tier.",
                loop_utility::MODEL_NAME
            ),
        ));
    }
    Ok(())
}

pub(crate) async fn weights_dir(
    settings: &Settings,
    payload: &JsonObject,
) -> WorkerResult<PathBuf> {
    let (tier, weights) = installed_weights(settings, payload)?;
    let Some(needed) = tier_floor_gb(payload, tier) else {
        return Ok(weights);
    };
    #[cfg(target_os = "macos")]
    let available = crate::fit_gate::unified_total_gb();
    #[cfg(not(target_os = "macos"))]
    let available = {
        let (spec, requirements) = load(&weights, &settings.data_dir, payload);
        let (access, free) = crate::refine_model_cache::candle_refiner_budget(
            &spec,
            &requirements,
            &settings.gpu_id,
            None,
        )
        .await?;
        if access == crate::cache_thread::CacheAccess::Warm {
            return Ok(weights);
        }
        free
    };
    fit_refusal(tier, Some(needed), available)?;
    Ok(weights)
}

fn manifest_entry(payload: &JsonObject) -> Option<&Value> {
    payload
        .get("modelManifestEntries")?
        .as_array()?
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(loop_utility::MODEL_ID))
}

fn weights_directory(row: &Value, snapshot: &Path) -> Option<PathBuf> {
    let files = loop_utility::enumerated_files(row)?;
    if !loop_utility::missing_snapshot_files(row, snapshot)?.is_empty() {
        return None;
    }
    let mut configs = files.into_iter().filter(|file| {
        Path::new(file).file_name().and_then(|name| name.to_str()) == Some("config.json")
    });
    let config = configs.next()?;
    if configs.next().is_some() {
        return None;
    }
    let weights = crate::paths::safe_join(snapshot, config)
        .ok()?
        .parent()?
        .to_path_buf();
    Some(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_job_without_a_declared_head_stays_target_only() {
        let temp = tempfile::tempdir().unwrap();
        let payload = serde_json::json!({"modelManifestEntries":[{"id":loop_utility::MODEL_ID,"downloads":[]}]}).as_object().unwrap().clone();
        let (spec, _) = load(Path::new("fixture"), temp.path(), &payload);
        assert!(spec.mtp_head_source.is_none());
    }

    #[test]
    fn head_requires_complete_files_at_the_jobs_frozen_revision() {
        let temp = tempfile::tempdir().unwrap();
        let hub = temp.path().join("hub");
        let _cache = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
            temp.path().to_path_buf(),
            hub.clone(),
        );
        let revision = "1111111111111111111111111111111111111111";
        let snapshots = hub.join("models--fixture--loop-head/snapshots");
        let snapshot = snapshots.join(revision);
        let other = snapshots.join("2222222222222222222222222222222222222222");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        for directory in [&snapshot, &other] {
            std::fs::write(directory.join("config.json"), b"{}").unwrap();
        }
        std::fs::write(other.join("mtp.safetensors"), b"other revision").unwrap();
        let mut payload = json!({"modelManifestEntries":[{
            "id":loop_utility::MODEL_ID,
            "downloads":[{
                "componentId":"mtp_head", "coRequisite":true,
                "repo":"fixture/loop-head", "revision":revision,
                "files":["config.json", "mtp.safetensors"]
            }]
        }]})
        .as_object()
        .unwrap()
        .clone();
        assert!(installed_mtp_head(temp.path(), &payload).is_none());
        std::fs::write(snapshot.join("mtp.safetensors"), b"").unwrap();
        assert!(installed_mtp_head(temp.path(), &payload).is_none());
        std::fs::write(snapshot.join("mtp.safetensors"), b"selected head").unwrap();
        assert_eq!(installed_mtp_head(temp.path(), &payload), Some(snapshot));

        // A later catalog install cannot supply a head omitted by this saved job.
        payload["modelManifestEntries"][0]["downloads"] = json!([]);
        assert!(installed_mtp_head(temp.path(), &payload).is_none());
    }

    #[test]
    fn tier_folder_requires_every_file_in_its_own_snapshot() {
        let temp = tempfile::tempdir().unwrap();
        let row = json!({"files": ["q4/config.json", "q4/model.safetensors"]});
        let selected = temp.path().join("q4");
        std::fs::create_dir(&selected).unwrap();
        std::fs::write(selected.join("config.json"), b"{}").unwrap();
        std::fs::write(temp.path().join("model.safetensors"), b"other tier").unwrap();
        assert_eq!(weights_directory(&row, temp.path()), None);
        std::fs::write(selected.join("model.safetensors"), b"fixture").unwrap();
        assert_eq!(weights_directory(&row, temp.path()), Some(selected));
    }
}
