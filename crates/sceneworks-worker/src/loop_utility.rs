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

/// Apply minimum-aware admission composition (`SW-7421`, `SW-7428` / `OPT-1`) to a Loop
/// `LoadSpec`: drops the optional MTP head when `!composition.allow_mtp_head` and sets
/// `layer_residency` (`Sequential` in optimized composition, `Resident` when the resident anchor
/// fits).
pub(crate) fn apply_composition(
    mut spec: gen_core::core_llm::LoadSpec,
    composition: &crate::admission::utility::LlmVlmComposition,
) -> gen_core::core_llm::LoadSpec {
    if !composition.allow_mtp_head {
        spec.mtp_head_source = None;
    }
    crate::admission::utility::apply_llm_layer_residency(spec, composition.layer_residency)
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

/// Refuse a tier whose floor exceeds what this worker has, routed through [`AdmissionPipeline`]
/// (`SW-7421` / `MMA-5`). A missing floor or budget refuses nothing.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn fit_refusal(
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
) -> WorkerResult<()> {
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let decision = crate::admission::with_refusal_message(
        crate::admission::utility::admit_loop_utility(backend, tier, needed_gb, available_gb),
        |_| {
            crate::admission::utility::format_loop_refusal(
                tier,
                needed_gb.unwrap_or(0.0),
                available_gb.unwrap_or(0.0),
            )
        },
    );
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(()),
    }
}

/// Evaluate Loop admission and composition selection through [`AdmissionPipeline`] (`SW-7421` /
/// `MMA-5`, `D4`, `D8`, `E5`, `E6`).
///
/// Pure and weights-free so tests can verify `minimum + 1`, `minimum`, and `minimum - 1` without
/// weights or a live GPU.
pub(crate) fn admit_loop_plan(
    job_type: &sceneworks_core::contracts::JobType,
    payload: &JsonObject,
    backend: &'static str,
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
) -> WorkerResult<crate::admission::utility::LlmVlmAdmitted> {
    let registry = crate::admission::MinimumRegistry::default_providers();
    let ctx = crate::admission::MinimumLookupContext::new(job_type, payload, backend, store);
    let minimum = registry.compute(&ctx).resolved().cloned();
    let explicit_kv_off = payload
        .get(crate::llm_kv_cache::KV_COMPRESSION_PAYLOAD_KEY)
        .and_then(Value::as_str)
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("off"));
    let default_kv = crate::llm_kv_cache::job_policy(payload)
        .unwrap_or(gen_core::core_llm::KvCompressionPolicy::Off);
    let live_budget_bytes = match (minimum.as_ref(), available_gb) {
        (Some(min), Some(avail)) => {
            let avail_bytes = crate::admission::budget::gib_to_bytes_rounded(avail);
            let default_reserve = if backend == "mlx" {
                crate::admission::budget::mlx_unified_reserve_bytes(avail)
            } else {
                crate::admission::budget::candle_vram_reserve_bytes()
            };
            let reserve = min.reserve_rule.resolve_reserve_bytes(default_reserve);
            Some(avail_bytes.saturating_sub(reserve))
        }
        (None, Some(avail)) => Some(crate::admission::budget::gib_to_bytes_rounded(avail)),
        _ => None,
    };
    let legacy_refusal = match crate::admission::with_refusal_message(
        crate::admission::utility::admit_loop_utility(backend, tier, needed_gb, available_gb),
        |_| {
            crate::admission::utility::format_loop_refusal(
                tier,
                needed_gb.unwrap_or(0.0),
                available_gb.unwrap_or(0.0),
            )
        },
    ) {
        crate::admission::AdmissionDecision::Refuse(refusal) => Some(refusal),
        _ => None,
    };
    let resident_peak_bytes =
        crate::admission::utility::llm_vlm_resident_peak_bytes(minimum.as_ref(), store);
    crate::admission::utility::select_llm_vlm_admission(
        crate::admission::utility::LlmVlmAdmissionInputs {
            route_id: "sensenova_loop_9b",
            stage_id: "sensenova_loop_load",
            backend,
            tier,
            minimum: minimum.as_ref(),
            resident_peak_bytes,
            live_budget_bytes,
            implements_optimization: true,
            default_kv_compression: default_kv,
            explicit_kv_off,
            legacy_refusal,
            warning_phase: crate::admission::MemoryWarningPhase::Run,
        },
    )
    .map_err(crate::admission::refusal_to_worker_error)
}

pub(crate) async fn weights_dir_with_admission(
    settings: &Settings,
    job_type: &sceneworks_core::contracts::JobType,
    payload: &JsonObject,
) -> WorkerResult<(PathBuf, crate::admission::utility::LlmVlmAdmitted)> {
    let (tier, weights) = installed_weights(settings, payload)?;
    let needed = tier_floor_gb(payload, tier);
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    #[cfg(target_os = "macos")]
    let available = crate::admission::budget::probe_mlx_total_unified_gib().ok();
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
            let admitted = admit_loop_plan(
                job_type,
                payload,
                backend,
                tier,
                None,
                None,
                sceneworks_core::memory_anchor::packaged_memory_anchors(),
            )?;
            return Ok((weights, admitted));
        }
        free
    };
    let admitted = admit_loop_plan(
        job_type,
        payload,
        backend,
        tier,
        needed,
        available,
        sceneworks_core::memory_anchor::packaged_memory_anchors(),
    )?;
    Ok((weights, admitted))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn weights_dir(
    settings: &Settings,
    payload: &JsonObject,
) -> WorkerResult<PathBuf> {
    weights_dir_with_admission(
        settings,
        &sceneworks_core::contracts::JobType::DatasetBatchDescribe,
        payload,
    )
    .await
    .map(|(weights, _)| weights)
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

    #[test]
    fn loop_admission_runs_through_pipeline_and_selects_optimized_at_minimum() {
        use sceneworks_core::admission::{EvidenceBasis, MEMORY_STRATEGY_KEY};
        use sceneworks_core::contracts::JobType;

        let entry = crate::test_env::shipped_catalog_entry(loop_utility::MODEL_ID);
        let payload = json!({
            "model": loop_utility::MODEL_REPO,
            "variant": "q4",
            "modelManifestEntries": [entry],
        })
        .as_object()
        .cloned()
        .unwrap();
        let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

        for (backend, floor_gb) in [("mlx", 20.0f64), ("candle", 10.0f64)] {
            // At exact minimum -> admitted in optimized composition, dropping optional MTP head.
            let at_min = admit_loop_plan(
                &JobType::DatasetBatchDescribe,
                &payload,
                backend,
                "q4",
                Some(floor_gb),
                Some(floor_gb),
                store,
            )
            .expect("Loop at exact minimum must be admitted");
            assert!(at_min.composition.optimized);
            assert!(!at_min.composition.allow_mtp_head);
            assert_eq!(
                at_min.composition.layer_residency,
                gen_core::core_llm::LayerResidency::Sequential
            );
            assert_eq!(at_min.plan.rung_key(), "bounded_attention");
            assert_eq!(at_min.plan.minimum_basis, Some(EvidenceBasis::Floor));

            // Apply composition to LoadSpec: optimized selects Sequential & drops MTP head.
            let mut base_spec = gen_core::core_llm::LoadSpec::dense("/hub/loop-q4");
            base_spec.mtp_head_source = Some("/hub/loop-mtp".to_owned());
            let opt_spec = apply_composition(base_spec.clone(), &at_min.composition);
            assert_eq!(
                opt_spec.layer_residency,
                gen_core::core_llm::LayerResidency::Sequential
            );
            assert_eq!(opt_spec.mtp_head_source, None);

            // Ample headroom above floor -> resident composition keeps LayerResidency::Resident.
            let ample = admit_loop_plan(
                &JobType::DatasetBatchDescribe,
                &payload,
                backend,
                "q4",
                Some(floor_gb),
                Some(floor_gb + 4.0),
                store,
            )
            .expect("Loop with ample headroom must be admitted");
            assert!(!ample.composition.optimized);
            assert!(ample.composition.allow_mtp_head);
            assert_eq!(
                ample.composition.layer_residency,
                gen_core::core_llm::LayerResidency::Resident
            );
            let res_spec = apply_composition(base_spec, &ample.composition);
            assert_eq!(
                res_spec.layer_residency,
                gen_core::core_llm::LayerResidency::Resident
            );
            assert_eq!(res_spec.mtp_head_source.as_deref(), Some("/hub/loop-mtp"));

            let mut stamped = JsonObject::new();
            sceneworks_core::admission::stamp_memory_decision(&mut stamped, &at_min.plan);
            assert_eq!(
                stamped[MEMORY_STRATEGY_KEY]["selectedFeatureId"],
                json!(crate::admission::utility::LLM_OPTIMIZED_COMPOSITION_FEATURE_ID)
            );

            // Below minimum -> refused through AdmissionPipeline.
            let err = admit_loop_plan(
                &JobType::DatasetBatchDescribe,
                &payload,
                backend,
                "q4",
                Some(floor_gb),
                Some(floor_gb - 1.0),
                store,
            )
            .expect_err("Loop below minimum must refuse");
            assert!(err.to_string().contains(loop_utility::MODEL_NAME), "{err}");

            // Reserve-rule alignment for measured anchors (`MinimumReserveRule::BackendDefault`):
            // budget = measured_gib + reserve covers minimum (D4 admits in optimized composition
            // even below the legacy floor), while budget = measured_gib falls below minimum once
            // the backend reserve is subtracted and refuses via the legacy rule.
            use sceneworks_core::memory_anchor::{
                AnchorBackend, AnchorRole, LlmVlmAnchor, LlmVlmAnchorGeometry,
                LlmVlmArchitectureFacts,
            };
            const GIB: u64 = 1024 * 1024 * 1024;
            let measured_gib = (floor_gb as u64) - 3;
            let reserve_gb = if backend == "mlx" {
                crate::admission::budget::bytes_to_gib(
                    crate::admission::budget::mlx_unified_reserve_bytes(floor_gb),
                )
            } else {
                crate::admission::budget::bytes_to_gib(
                    crate::admission::budget::candle_vram_reserve_bytes(),
                )
            };
            let mut anchored_store = store.expect("packaged store").clone();
            anchored_store.llm_vlm_anchors.push(LlmVlmAnchor {
                id: format!("{}:{backend}:q4:optimized", loop_utility::MODEL_ID),
                model_quant_id: Some(format!("{}:{backend}:q4", loop_utility::MODEL_ID)),
                model_id: loop_utility::MODEL_ID.to_owned(),
                backend: if backend == "mlx" {
                    AnchorBackend::Mlx
                } else {
                    AnchorBackend::Candle
                },
                tier: "q4".to_owned(),
                anchor_role: AnchorRole::Optimized,
                geometry: LlmVlmAnchorGeometry::new(512, 1024, 576, 1),
                architecture_facts: LlmVlmArchitectureFacts {
                    num_layers: 36,
                    num_kv_layers: None,
                    num_kv_heads: 4,
                    head_dim: 128,
                    kv_dtype_bytes: 2,
                    hidden_size: Some(4096),
                    vision_activation_bytes_per_token: None,
                },
                peak_bytes: measured_gib * GIB,
                weights_bytes: Some((measured_gib - 2) * GIB),
                kv_compression_engaged: true,
                speculative_draft_engaged: false,
                source_capture: None,
            });
            let d4_at_reserve_boundary = admit_loop_plan(
                &JobType::DatasetBatchDescribe,
                &payload,
                backend,
                "q4",
                Some(floor_gb),
                Some(measured_gib as f64 + reserve_gb),
                Some(&anchored_store),
            )
            .expect("D4: measured_gib + reserve must admit in optimized composition");
            assert!(d4_at_reserve_boundary.warning.is_none());
            assert!(d4_at_reserve_boundary.composition.optimized);
            assert!(!d4_at_reserve_boundary.composition.allow_mtp_head);
            assert_eq!(
                d4_at_reserve_boundary.plan.selected_feature_id.as_deref(),
                Some(crate::admission::utility::LLM_OPTIMIZED_COMPOSITION_FEATURE_ID)
            );
            assert_eq!(
                d4_at_reserve_boundary.plan.minimum_basis,
                Some(EvidenceBasis::Measured)
            );

            let below_reserve_err = admit_loop_plan(
                &JobType::DatasetBatchDescribe,
                &payload,
                backend,
                "q4",
                Some(floor_gb),
                Some(measured_gib as f64 + reserve_gb - 0.5),
                Some(&anchored_store),
            )
            .expect_err("below measured_gib + reserve must refuse once BackendDefault reserve is subtracted");
            assert!(
                below_reserve_err
                    .to_string()
                    .contains(loop_utility::MODEL_NAME),
                "{below_reserve_err}"
            );
        }
    }
}
