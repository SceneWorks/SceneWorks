//! Admission for bespoke Candle image routes that load one base model outside
//! `generate_candle_stream` (sc-16093).
//!
//! Built-in tiered models use the catalog's per-tier `candle.vramGbByTier` and
//! `candle.sequentialPeakGb` rows. Imported and ComfyUI checkpoints have no stable
//! catalog tier, so they use an explicitly weaker on-disk weights floor. Both checks
//! run before the handler hands control to `start_*_gen_stream`.

use super::nvfp4_host_eligible;
use super::nvfp4_selected;
use super::quantization::gate_tier_key_resolved;
use super::ImageRequest;
use super::LoadSpec;
#[cfg(test)]
use super::WeightsSource;
use super::NVFP4_TIER;
use crate::fit_gate::BYTES_PER_GIB;
use crate::vram_gate::LoadPlan;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;

/// Sum the exact files/directories a bespoke load consumes without double-counting a
/// file already covered by a recursively scanned directory.
fn distinct_weight_bytes(paths: &[&Path]) -> u64 {
    let mut ordered = paths.to_vec();
    ordered.sort_by_key(|path| path.as_os_str().len());
    let mut kept: Vec<&Path> = Vec::with_capacity(ordered.len());
    for path in ordered {
        if kept.iter().any(|parent| path.starts_with(parent)) {
            continue;
        }
        kept.push(path);
    }
    kept.into_iter().fold(0_u64, |total, path| {
        total.saturating_add(crate::weights_source::path_weight_bytes(path))
    })
}

/// Count only selected tensor subtrees from every safetensors file below `dir`.
/// Header failures fall back to the whole file so admission never underprices a
/// checkpoint merely because its metadata cannot be inspected.
pub(super) fn safetensors_tensor_bytes_with_prefixes(dir: &Path, prefixes: &[&str]) -> u64 {
    fn tensor_bytes(path: &Path, metadata: &std::fs::Metadata, prefixes: &[&str]) -> u64 {
        let Ok(header) = sceneworks_core::lora_family::read_safetensors_header(path) else {
            return metadata.len();
        };
        header.as_object().map_or(0, |entries| {
            entries.iter().fold(0_u64, |total, (name, tensor)| {
                if !prefixes.iter().any(|prefix| name.starts_with(prefix)) {
                    return total;
                }
                let Some(offsets) = tensor.get("data_offsets").and_then(Value::as_array) else {
                    return total;
                };
                let Some(start) = offsets.first().and_then(Value::as_u64) else {
                    return total;
                };
                let Some(end) = offsets.get(1).and_then(Value::as_u64) else {
                    return total;
                };
                total.saturating_add(end.saturating_sub(start))
            })
        })
    }

    fn visit(
        dir: &Path,
        prefixes: &[&str],
        visited_dirs: &mut std::collections::HashSet<PathBuf>,
    ) -> u64 {
        // Follow HF shard symlinks, but canonicalize directory identities so an
        // operator-provided junction/symlink cycle cannot recurse forever.
        let Ok(canonical_dir) = std::fs::canonicalize(dir) else {
            return 0;
        };
        if !visited_dirs.insert(canonical_dir.clone()) {
            return 0;
        }
        let Ok(entries) = std::fs::read_dir(canonical_dir) else {
            return 0;
        };
        entries.flatten().fold(0_u64, |total, entry| {
            let path = entry.path();
            let Ok(metadata) = std::fs::metadata(&path) else {
                return total;
            };
            if metadata.is_dir() {
                return total.saturating_add(visit(&path, prefixes, visited_dirs));
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.ends_with(".safetensors") || name.starts_with("._") {
                return total;
            }
            total.saturating_add(tensor_bytes(&path, &metadata, prefixes))
        })
    }

    visit(dir, prefixes, &mut std::collections::HashSet::new())
}

fn reject_message(
    model: &str,
    lane: &str,
    tier: Option<&str>,
    needed_gb: f64,
    available_gb: f64,
    gpu_id: &str,
    catalog_evidence: bool,
) -> WorkerError {
    let tier = tier.map_or_else(String::new, |tier| format!(" at the {tier} tier"));
    let evidence = if catalog_evidence {
        "the per-tier catalog peak (including headroom)"
    } else {
        "a floor from the uncataloged load's on-disk weights plus headroom (activations are not \
         measured)"
    };
    crate::admission::memory_refusal_gb(crate::admission::BudgetDomain::DeviceVram, "load_peak", needed_gb, available_gb, format!(
        "{model}{tier} cannot run through the {lane} lane: {evidence} needs ~{} GB of VRAM, but GPU \
         {gpu_id} has ~{} GB available. Select a smaller checkpoint/tier or use a GPU with more VRAM.",
        needed_gb.round() as i64,
        available_gb.round() as i64,
    ))
}

pub(super) fn has_candle_tier_peak_row(entry: &JsonObject, tier: &str) -> bool {
    let rows = entry
        .get("candle")
        .and_then(|candle| candle.get("vramGbByTier"))
        .and_then(Value::as_object);
    let numeric = |key: &str| rows.and_then(|rows| rows.get(key)).and_then(Value::as_f64);
    numeric(tier).is_some() || (tier == NVFP4_TIER && numeric("q8").is_some())
}

/// Gate one built-in bespoke route on the catalog peak for the tier that its resolved
/// directory actually names. Returns the residency policy the caller must carry into
/// its `LoadSpec`; direct resident-only providers pass `sequential_capable = false` and
/// ignore the returned (necessarily resident) value.
pub(super) enum CandleBaseEvidence {
    Catalog,
    Ungateable(&'static str),
}

pub(super) async fn admit_candle_base(
    request: &ImageRequest,
    settings: &Settings,
    resolved_dir: &Path,
    lane: &'static str,
    evidence: CandleBaseEvidence,
    adapter_resident_bytes: u64,
    sequential_capable: bool,
) -> WorkerResult<(
    gen_core::OffloadPolicy,
    Option<sceneworks_core::admission::MemoryWarning>,
)> {
    let (evidence_entry, unmeasured_reason) = match evidence {
        CandleBaseEvidence::Catalog => (&request.model_manifest_entry, None),
        CandleBaseEvidence::Ungateable(reason) => (&request.model_manifest_entry, Some(reason)),
    };
    let tier = gate_tier_key_resolved(
        false,
        resolved_dir,
        request,
        nvfp4_selected(request, nvfp4_host_eligible(), Some(resolved_dir)),
    );
    if !has_candle_tier_peak_row(evidence_entry, tier) {
        if let Some(reason) = unmeasured_reason {
            tracing::warn!(
                model = %request.model,
                lane,
                tier,
                reason,
                "candle base admission: explicitly un-gateable for this request; admitting without a \
                 per-tier catalog peak (sc-16093)"
            );
            return Ok((gen_core::OffloadPolicy::Resident, None));
        }
        return Err(WorkerError::InvalidPayload(format!(
            "{model} cannot run through the {lane} lane because its resolved {tier} tier has no \
             candle.vramGbByTier catalog peak. This is a model-catalog error; reinstall or update \
             SceneWorks before retrying.",
            model = request.model,
        )));
    }
    let needed = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
        evidence_entry,
        tier,
        adapter_resident_bytes,
    );
    let resident_peak_gb = needed.expect("a resident tier catalog row predicts a peak");
    let sequential_needed = sequential_capable
        .then(|| {
            crate::vram_gate::predicted_sequential_peak_gb_with_adapter_bytes(
                evidence_entry,
                tier,
                adapter_resident_bytes,
            )
        })
        .flatten();
    if sequential_capable && sequential_needed.is_none() {
        tracing::warn!(
            model = %request.model,
            lane,
            tier,
            "candle base admission: resident peak is cataloged but this sequential-capable tier has no \
             candle.sequentialPeakGb row; resident overflow will stage best-effort (sc-16093)"
        );
    }

    let exact_replay_pin = request.exact_replay_memory_pin();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "candle",
        tier,
        request.width,
        request.height,
        request.execution_batch(),
        0,
        adapter_resident_bytes,
        &request.mode,
        exact_replay_pin.is_some(),
    );
    let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    let ((plan, warning), budget) = crate::admission::budget::probe_candle_vram_with_evict_reclaim(
        &settings.gpu_id,
        raw_budget,
        |budget| {
            let live_budget_bytes = budget.map(|b| {
                let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
                let default_res = crate::admission::budget::candle_vram_reserve_bytes();
                let res = cell_minimum.as_ref().map_or(default_res, |m| {
                    m.reserve_rule.resolve_reserve_bytes(default_res)
                });
                free_b.saturating_sub(res)
            });
            let resolved = crate::admission::image::admit_candle_base_load_with_minimum(
                &request.model,
                tier,
                needed,
                sequential_needed,
                sequential_capable,
                budget.map(|b| b.free_gb),
                live_budget_bytes,
                crate::admission::EvidenceBasis::Measured,
                cell_minimum.as_ref(),
                exact_replay_pin.as_ref(),
            );
            let plan = match resolved.decision {
                crate::admission::AdmissionDecision::Admit(admitted) => {
                    if sequential_capable && admitted.strategy.is_optimized() {
                        LoadPlan::Sequential
                    } else {
                        LoadPlan::Resident
                    }
                }
                crate::admission::AdmissionDecision::Refuse(_) => LoadPlan::Reject,
                crate::admission::AdmissionDecision::NotRouted { .. } => LoadPlan::Resident,
            };
            (plan, resolved.warning)
        },
        |(raw, _), (reclaimed, _)| raw != reclaimed,
        crate::generator_cache::evict_cached_generator,
    )
    .await?;
    let available_gb = budget.map_or(0.0, |budget| budget.free_gb);

    match plan {
        LoadPlan::Resident => Ok((gen_core::OffloadPolicy::Resident, warning)),
        LoadPlan::Sequential => {
            tracing::info!(
                model = %request.model,
                lane,
                tier,
                available_gb,
                "candle base admission: selected sequential component residency (sc-16093)"
            );
            Ok((gen_core::OffloadPolicy::Sequential, warning))
        }
        LoadPlan::Reject => {
            let rejected_peak = crate::vram_gate::sequential_overflow_gb(sequential_needed, budget)
                .unwrap_or(resident_peak_gb);
            Err(reject_message(
                &request.model,
                lane,
                Some(tier),
                rejected_peak,
                available_gb,
                &settings.gpu_id,
                true,
            ))
        }
    }
}

fn candle_base_floor_gb(paths: &[&Path], resident_overlay_bytes: u64) -> Option<f64> {
    let bytes = distinct_weight_bytes(paths).saturating_add(resident_overlay_bytes);
    (bytes > 0).then(|| bytes as f64 / BYTES_PER_GIB + crate::vram_gate::HEADROOM_GB)
}

/// Gate an uncataloged base on its on-disk weights plus any independently resident overlay bytes.
/// This is intentionally a floor: it can reject only when that load-time surface alone cannot fit.
pub(super) async fn admit_candle_base_floor_with_resident_overlay(
    model: &str,
    lane: &'static str,
    settings: &Settings,
    paths: &[&Path],
    resident_overlay_bytes: u64,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> WorkerResult<Option<sceneworks_core::admission::MemoryWarning>> {
    let needed = candle_base_floor_gb(paths, resident_overlay_bytes);
    let Some(floor_gb) = needed else {
        tracing::warn!(
            model,
            lane,
            "candle base admission: explicitly un-gateable because the uncataloged load paths contain \
             no countable weights; admitting without a floor (sc-16093)"
        );
        return Ok(None);
    };
    let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    let ((plan, warning), budget) = crate::admission::budget::probe_candle_vram_with_evict_reclaim(
        &settings.gpu_id,
        raw_budget,
        |budget| {
            let live_budget_bytes = budget.map(|b| {
                let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
                let default_res = crate::admission::budget::candle_vram_reserve_bytes();
                let res = minimum.map_or(default_res, |m| {
                    m.reserve_rule.resolve_reserve_bytes(default_res)
                });
                free_b.saturating_sub(res)
            });
            let resolved = crate::admission::image::admit_candle_base_load_with_minimum(
                model,
                "floor",
                needed,
                None,
                false,
                budget.map(|b| b.free_gb),
                live_budget_bytes,
                crate::admission::EvidenceBasis::Floor,
                minimum,
                exact_replay,
            );
            let plan = match resolved.decision {
                crate::admission::AdmissionDecision::Refuse(_) => LoadPlan::Reject,
                _ => LoadPlan::Resident,
            };
            (plan, resolved.warning)
        },
        |(raw, _), (reclaimed, _)| raw != reclaimed,
        crate::generator_cache::evict_cached_generator,
    )
    .await?;
    match plan {
        LoadPlan::Resident => {
            tracing::info!(
                model,
                lane,
                floor_gb,
                "candle base admission: uncataloged load admitted on its on-disk weights floor; \
                 activation peaks remain unmeasured (sc-16093)"
            );
            Ok(warning)
        }
        LoadPlan::Sequential => unreachable!("a floor-only route is never sequential-capable"),
        LoadPlan::Reject => Err(reject_message(
            model,
            lane,
            None,
            floor_gb,
            budget.map_or(0.0, |budget| budget.free_gb),
            &settings.gpu_id,
            false,
        )),
    }
}

/// A live-VRAM floor bound to a registered generator cache miss.
///
/// The runtime handle is captured on the async route before the closure crosses to the dedicated
/// cache thread. [`Self::admit`] can then query `nvidia-smi` only when the cache reports a real miss,
/// while the old different-key entry is still resident and the raw free-VRAM reading is meaningful.
pub(super) struct CachedCandleBaseFloorAdmission {
    model: String,
    lane: &'static str,
    gpu_id: String,
    source_weight_bytes: u64,
    auxiliary_source_bytes: u64,
    phase_adapter_extra_bytes: u64,
    pag_workspace_bytes: u64,
    hires_workspace_bytes: u64,
    materialized_hires_weight_bytes: Option<u64>,
    minimum: Option<crate::admission::ComputedMinimum>,
    exact_replay: Option<sceneworks_core::admission::ExactReplayPin>,
    warning_reporter: Option<(crate::ApiClient, Settings, String)>,
    runtime: tokio::runtime::Handle,
}

impl CachedCandleBaseFloorAdmission {
    #[cfg_attr(not(feature = "backend-candle"), allow(dead_code))]
    pub(super) fn with_minimum(
        mut self,
        minimum: Option<crate::admission::ComputedMinimum>,
    ) -> Self {
        self.minimum = minimum;
        self
    }

    #[cfg_attr(not(feature = "backend-candle"), allow(dead_code))]
    pub(super) fn with_exact_replay(
        mut self,
        exact_replay: Option<sceneworks_core::admission::ExactReplayPin>,
    ) -> Self {
        self.exact_replay = exact_replay;
        self
    }

    #[cfg_attr(not(feature = "backend-candle"), allow(dead_code))]
    pub(super) fn with_warning_reporter(
        mut self,
        api: &crate::ApiClient,
        settings: &Settings,
        job_id: &str,
    ) -> Self {
        self.warning_reporter = Some((api.clone(), settings.clone(), job_id.to_owned()));
        self
    }

    pub(super) fn with_pag_workspace(mut self, bytes: u64) -> Self {
        self.pag_workspace_bytes = bytes;
        self
    }

    pub(super) fn with_hires_workspace(
        mut self,
        materialized_weights: u64,
        workspace: u64,
    ) -> Self {
        self.materialized_hires_weight_bytes = Some(materialized_weights);
        self.hires_workspace_bytes = workspace;
        self
    }

    pub(super) fn with_hires_workspace_bytes(mut self, workspace: u64) -> Self {
        self.hires_workspace_bytes = workspace;
        self
    }

    fn request_peak_floor_bytes(&self) -> u64 {
        self.materialized_hires_weight_bytes
            .unwrap_or(self.source_weight_bytes)
            .saturating_add(self.phase_adapter_extra_bytes)
            .saturating_add(self.pag_workspace_bytes)
            .saturating_add(self.hires_workspace_bytes)
    }

    /// The source floor already counts each adapter file once. Charge any additional resident
    /// factors and phase workspace to this load, without turning the extra bound into eviction
    /// credit for a future cache entry.
    pub(super) fn with_phase_adapter_peak(
        mut self,
        spec: &LoadSpec,
        peak: u64,
    ) -> WorkerResult<Self> {
        self.phase_adapter_extra_bytes = peak.saturating_sub(prepared_adapter_source_bytes(spec)?);
        Ok(self)
    }

    /// Exact conservative source-weight bytes to bind to the generator if this admission succeeds.
    /// The transient headroom added to the incoming floor is deliberately excluded: evicting a
    /// resident generator cannot promise to reclaim that allowance.
    pub(super) fn reclaimable_weight_bytes(&self) -> u64 {
        self.source_weight_bytes
            .saturating_sub(self.auxiliary_source_bytes)
    }

    /// Auxiliary file bytes are priced in the incoming floor, but do not prove GPU occupancy.
    pub(super) fn without_auxiliary_reclaim_credit(mut self, auxiliary_source_bytes: u64) -> Self {
        self.auxiliary_source_bytes = auxiliary_source_bytes;
        self
    }

    #[cfg(test)]
    pub(super) fn source_floor_bytes(&self) -> u64 {
        self.source_weight_bytes
    }

    /// Admit one cold load. `resident_reclaimable_weight_bytes` comes from the exact different-key
    /// cache entry that remains alive until this gate succeeds. A historical process-global peak is
    /// not valid credit: after large -> small, it can describe memory already returned to the driver.
    ///
    /// Residency high-water recording is owned by `generator_cache` once the cold load actually
    /// succeeds (`SW-7060` / `LANE-3`), so a failed load never pollutes the reclaimable pool.
    pub(super) fn admit(self, resident_reclaimable_weight_bytes: u64) -> WorkerResult<()> {
        let floor_bytes = self.request_peak_floor_bytes();
        let Some(floor_gb) = (floor_bytes > 0)
            .then(|| floor_bytes as f64 / BYTES_PER_GIB + crate::vram_gate::HEADROOM_GB)
        else {
            tracing::warn!(
                model = self.model,
                lane = self.lane,
                "candle base admission: explicitly un-gateable because the external checkpoint paths contain \
                 no countable weights; admitting cold load without a floor (sc-16093/sc-18306)"
            );
            return Ok(());
        };
        let raw_budget = self.runtime.block_on(async {
            crate::admission::budget::probe_candle_vram_budget(&self.gpu_id)
                .await
                .ok()
        });
        let reclaimable_gb = resident_reclaimable_weight_bytes as f64 / BYTES_PER_GIB;
        let budget = cached_floor_budget(raw_budget, resident_reclaimable_weight_bytes);
        let needed = Some(floor_gb);
        let live_budget_bytes = budget.map(|b| {
            let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
            let default_res = crate::admission::budget::candle_vram_reserve_bytes();
            let res = self.minimum.as_ref().map_or(default_res, |m| {
                m.reserve_rule.resolve_reserve_bytes(default_res)
            });
            free_b.saturating_sub(res)
        });
        let resolved = crate::admission::image::admit_candle_base_load_with_minimum(
            &self.model,
            "cached_floor",
            needed,
            None,
            false,
            budget.map(|b| b.free_gb),
            live_budget_bytes,
            crate::admission::EvidenceBasis::Floor,
            self.minimum.as_ref(),
            self.exact_replay.as_ref(),
        );
        let load_plan = match resolved.decision {
            crate::admission::AdmissionDecision::Refuse(_) => LoadPlan::Reject,
            _ => LoadPlan::Resident,
        };
        match load_plan {
            LoadPlan::Resident => {
                if let (Some(warning), Some((api, settings, job_id))) =
                    (resolved.warning, self.warning_reporter.as_ref())
                {
                    crate::progress::spawn_report_memory_warning(
                        &self.runtime,
                        api.clone(),
                        settings.clone(),
                        job_id.clone(),
                        warning,
                    );
                }
                tracing::info!(
                    model = self.model,
                    lane = self.lane,
                    floor_gb,
                    phase_adapter_extra_bytes = self.phase_adapter_extra_bytes,
                    pag_workspace_bytes = self.pag_workspace_bytes,
                    hires_workspace_bytes = self.hires_workspace_bytes,
                    replacing_resident = resident_reclaimable_weight_bytes > 0,
                    reclaimable_gb,
                    "candle cached-base admission: cold external checkpoint admitted on its on-disk \
                     weights floor; activation peaks remain unmeasured (sc-18306)"
                );
                Ok(())
            }
            LoadPlan::Sequential => {
                unreachable!("a floor-only route is never sequential-capable")
            }
            LoadPlan::Reject => Err(reject_message(
                &self.model,
                self.lane,
                None,
                floor_gb,
                budget.map_or(0.0, |budget| budget.free_gb),
                &self.gpu_id,
                false,
            )),
        }
    }
}

pub(super) fn prepared_adapter_source_bytes(spec: &LoadSpec) -> WorkerResult<u64> {
    let mut adapter_sources = std::collections::BTreeMap::new();
    for adapter in &spec.adapters {
        let pin = spec
            .prepared_file_pin_for(&adapter.path)
            .map_err(|error| crate::classify_engine_error("Krea adapter admission failed", error))?
            .ok_or_else(|| {
                WorkerError::Engine("Krea adapter admission requires a prepared source".to_owned())
            })?;
        adapter_sources.insert(pin.loader_path(), pin.target_fingerprint().size);
    }
    Ok(adapter_sources
        .into_values()
        .fold(0_u64, u64::saturating_add))
}

/// Prepare the cheap, immutable portion of a cached imported/ComfyUI floor. No GPU query or gate is
/// performed here; those happen only from the cache's cold-load hook.
pub(super) fn prepare_cached_candle_base_floor(
    model: &str,
    lane: &'static str,
    settings: &Settings,
    spec: &LoadSpec,
    companion_dirs: &[&Path],
) -> WorkerResult<CachedCandleBaseFloorAdmission> {
    let bytes = prepared_floor_weight_bytes(lane, spec, companion_dirs)?;
    Ok(CachedCandleBaseFloorAdmission {
        model: model.to_owned(),
        lane,
        gpu_id: settings.gpu_id.clone(),
        source_weight_bytes: bytes,
        auxiliary_source_bytes: 0,
        phase_adapter_extra_bytes: 0,
        pag_workspace_bytes: 0,
        hires_workspace_bytes: 0,
        materialized_hires_weight_bytes: None,
        minimum: None,
        exact_replay: None,
        warning_reporter: None,
        runtime: tokio::runtime::Handle::current(),
    })
}

fn cached_floor_budget(
    raw_budget: Option<crate::vram_gate::VramBudget>,
    resident_reclaimable_weight_bytes: u64,
) -> Option<crate::vram_gate::VramBudget> {
    let reclaimable_gb = resident_reclaimable_weight_bytes as f64 / BYTES_PER_GIB;
    raw_budget.map(|budget| crate::vram_gate::with_reclaimable(budget, reclaimable_gb))
}

fn prepared_floor_weight_bytes(
    lane: &str,
    spec: &LoadSpec,
    companion_dirs: &[&Path],
) -> WorkerResult<u64> {
    if !spec.prepared_file_pins().is_prepared() {
        return Err(WorkerError::Engine(format!(
            "{lane} admission requires a finalized prepared LoadSpec"
        )));
    }
    spec.validate_prepared_file_pins().map_err(|error| {
        crate::classify_engine_error(&format!("{lane} source validation failed"), error)
    })?;
    // File bytes come from the exact target fingerprints captured during lexical pinning. This
    // deliberately does not call metadata on File slots; companion directories remain recursive
    // because directory snapshots are outside gen-core's single-file token model.
    let file_bytes = spec
        .prepared_file_pins()
        .iter()
        .fold(0_u64, |total, (_, pin)| {
            total.saturating_add(pin.target_fingerprint().size)
        });
    Ok(file_bytes.saturating_add(distinct_weight_bytes(companion_dirs)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn imported_file_floor_excludes_the_replaced_snapshot_transformer() {
        let temp = tempfile::tempdir().expect("tempdir");
        let imported = temp.path().join("imported.safetensors");
        let base = temp.path().join("base");
        let text_encoder = base.join("text_encoder");
        let vae = base.join("vae");
        let replaced_transformer = base.join("transformer");
        std::fs::create_dir_all(&text_encoder).expect("text encoder dir");
        std::fs::create_dir_all(&vae).expect("vae dir");
        std::fs::create_dir_all(&replaced_transformer).expect("transformer dir");
        std::fs::write(&imported, vec![0_u8; 11]).expect("imported weights");
        std::fs::write(text_encoder.join("model.safetensors"), vec![0_u8; 13])
            .expect("text encoder weights");
        std::fs::write(vae.join("model.safetensors"), vec![0_u8; 17]).expect("vae weights");
        std::fs::write(
            replaced_transformer.join("model.safetensors"),
            vec![0_u8; 19],
        )
        .expect("snapshot transformer weights");

        let consumed =
            distinct_weight_bytes(&[imported.as_path(), text_encoder.as_path(), vae.as_path()]);
        let recursively_priced = distinct_weight_bytes(&[imported.as_path(), base.as_path()]);
        assert_eq!(consumed, 11 + 13 + 17);
        assert_eq!(recursively_priced, consumed + 19);
        assert!(
            consumed < recursively_priced,
            "the companion snapshot's replaced transformer must stay outside the imported-file floor"
        );
    }

    #[test]
    fn prepared_floor_uses_token_target_size_and_propagates_stale_source_errors() {
        let temp = tempfile::tempdir().expect("tempdir");
        let imported = temp.path().join("imported.safetensors");
        let companion = temp.path().join("text_encoder");
        std::fs::create_dir_all(&companion).expect("companion creates");
        std::fs::write(&imported, vec![0_u8; 11]).expect("imported weights");
        std::fs::write(companion.join("model.safetensors"), vec![0_u8; 13])
            .expect("companion weights");

        let pin = gen_core::PinnedWeightsFile::pin(&imported).expect("primary pins");
        assert_eq!(pin.target_fingerprint().size, 11);
        let mut spec = LoadSpec::new(WeightsSource::File(imported.clone()));
        spec.prepare_with_file_pins([pin]).expect("spec prepares");
        assert_eq!(
            prepared_floor_weight_bytes("fixture", &spec, &[companion.as_path()])
                .expect("prepared floor accounts"),
            24,
            "File bytes come from the prepared target fingerprint and companions remain recursive"
        );

        std::fs::write(&imported, vec![1_u8; 17]).expect("primary replacement writes");
        let error = prepared_floor_weight_bytes("fixture", &spec, &[companion.as_path()])
            .expect_err("stale prepared sources propagate instead of being restatted/swallowed");
        assert!(
            error.to_string().contains("source validation failed")
                || error.to_string().contains("changed after load"),
            "unexpected stale-source error: {error}"
        );
    }

    #[test]
    fn cached_floor_credits_only_the_exact_current_resident_source_bytes() {
        // Large -> small -> medium on a 24 GiB card. Raw free is 4 GiB while the current small
        // resident occupies a conservative 4 GiB of source weights. A stale 20 GiB historical peak
        // would clamp the budget to 24 GiB and admit the 12 GiB incoming floor even though evicting
        // the small resident can produce only 8 GiB. Cache-bound credit must therefore reject.
        let raw = crate::vram_gate::VramBudget {
            free_gb: 4.0,
            total_gb: 24.0,
        };
        let current_small_bytes = (4.0 * BYTES_PER_GIB) as u64;
        let exact = cached_floor_budget(Some(raw), current_small_bytes).expect("budget");
        assert_eq!(exact.free_gb, 8.0);
        assert_eq!(
            crate::vram_gate::load_plan(Some(12.0), None, Some(exact), false),
            LoadPlan::Reject,
            "the medium load must not receive credit for an older large resident"
        );

        let stale_historical = crate::vram_gate::with_reclaimable(raw, 20.0);
        assert_eq!(stale_historical.free_gb, 24.0);
        assert_eq!(
            crate::vram_gate::load_plan(Some(12.0), None, Some(stale_historical), false),
            LoadPlan::Resident,
            "precondition: the stale global high-water would have over-admitted"
        );
    }

    #[test]
    fn phase_peak_reuses_the_pinned_adapter_floor_without_extending_cache_credit() {
        let directory = tempfile::tempdir().unwrap();
        let adapter = directory.path().join("adapter.safetensors");
        std::fs::write(&adapter, [0_u8; 13]).unwrap();
        let duplicate = gen_core::AdapterSpec::new(adapter, 0.5, gen_core::AdapterKind::Lora);
        let mut spec = LoadSpec::new(WeightsSource::Dir(directory.path().to_path_buf()))
            .with_adapters(vec![duplicate.clone(), duplicate]);
        spec.prepare_file_sources().unwrap();

        let runtime = tokio::runtime::Runtime::new().unwrap();
        let floor = CachedCandleBaseFloorAdmission {
            model: "krea_2_raw".into(),
            lane: "Krea imported",
            gpu_id: "unused".into(),
            source_weight_bytes: 1_000,
            auxiliary_source_bytes: 0,
            phase_adapter_extra_bytes: 0,
            pag_workspace_bytes: 0,
            hires_workspace_bytes: 0,
            materialized_hires_weight_bytes: None,
            minimum: None,
            exact_replay: None,
            warning_reporter: None,
            runtime: runtime.handle().clone(),
        }
        .without_auxiliary_reclaim_credit(170)
        .with_phase_adapter_peak(&spec, 100)
        .unwrap()
        .with_pag_workspace(25)
        .with_hires_workspace(1_200, 15);
        assert_eq!(floor.phase_adapter_extra_bytes, 87);
        assert_eq!(floor.request_peak_floor_bytes(), 1_327);
        assert_eq!(floor.reclaimable_weight_bytes(), 830);
    }

    #[test]
    fn cached_admission_hands_reclaimable_weights_to_cache_residency_owner() {
        let _residency_guard = crate::admission::budget::cached_residency_test_lock();
        // SW-7060 / LANE-3: cold floor admission no longer mutates the process-global reclaimable
        // pool directly before the generator load succeeds. Instead, it exposes exact weight bytes
        // (`reclaimable_weight_bytes`, headroom excluded) to `generator_cache`, which records
        // observed residency into `admission::budget` after the load completes.
        let _env = crate::test_env::EnvVars::set(&[(crate::vram_gate::CUDA_VRAM_CAP_ENV, "24")]);
        let runtime = tokio::runtime::Runtime::new().expect("runtime builds");
        let gpu_id = "base-admission-cached-note-gpu";
        let admission = CachedCandleBaseFloorAdmission {
            model: "kreamania_fixture".to_owned(),
            lane: "Krea imported",
            gpu_id: gpu_id.to_owned(),
            source_weight_bytes: (6.0 * BYTES_PER_GIB) as u64,
            auxiliary_source_bytes: 0,
            phase_adapter_extra_bytes: (1.0 * BYTES_PER_GIB) as u64,
            pag_workspace_bytes: 0,
            hires_workspace_bytes: 0,
            materialized_hires_weight_bytes: None,
            minimum: None,
            exact_replay: None,
            warning_reporter: None,
            runtime: runtime.handle().clone(),
        };
        let reclaimable_bytes = admission.reclaimable_weight_bytes();
        assert_eq!(reclaimable_bytes, (6.0 * BYTES_PER_GIB) as u64);
        admission.admit(0).expect("floor admission admits");
        assert_eq!(
            crate::vram_gate::reclaimable_pool_gb(gpu_id),
            0.0,
            "pre-load admission must not manually pollute reclaimable_pool before load succeeds"
        );
        assert_eq!(
            crate::admission::budget::reclaimable_pool_gb_with_cached_bytes(
                gpu_id,
                reclaimable_bytes
            ),
            6.0,
            "cache-owned residency bytes seed the reclaimable pool once load succeeds"
        );

        // The un-gateable zero-weight branch admits without a floor and exposes zero reclaimable bytes.
        let empty_gpu = "base-admission-cached-note-empty-gpu";
        let admission = CachedCandleBaseFloorAdmission {
            model: "kreamania_fixture".to_owned(),
            lane: "Krea imported",
            gpu_id: empty_gpu.to_owned(),
            source_weight_bytes: 0,
            auxiliary_source_bytes: 0,
            phase_adapter_extra_bytes: 0,
            pag_workspace_bytes: 0,
            hires_workspace_bytes: 0,
            materialized_hires_weight_bytes: None,
            minimum: None,
            exact_replay: None,
            warning_reporter: None,
            runtime: runtime.handle().clone(),
        };
        assert_eq!(admission.reclaimable_weight_bytes(), 0);
        admission.admit(0).expect("un-gateable admission admits");
        assert_eq!(crate::vram_gate::reclaimable_pool_gb(empty_gpu), 0.0);
    }

    #[test]
    fn cataloged_reject_message_is_the_full_grammatical_sentence() {
        let error = reject_message("bernini_image", "candle", Some("q4"), 84.0, 77.0, "0", true);
        assert_eq!(
            error.to_string(),
            "bernini_image at the q4 tier cannot run through the candle lane: the per-tier catalog \
             peak (including headroom) needs ~84 GB of VRAM, but GPU 0 has ~77 GB available. Select \
             a smaller checkpoint/tier or use a GPU with more VRAM."
        );
    }

    #[test]
    fn uncataloged_reject_message_is_the_full_grammatical_sentence() {
        let error = reject_message("bernini_image", "candle", None, 84.0, 77.0, "0", false);
        assert_eq!(
            error.to_string(),
            "bernini_image cannot run through the candle lane: a floor from the uncataloged load's \
             on-disk weights plus headroom (activations are not measured) needs ~84 GB of VRAM, but \
             GPU 0 has ~77 GB available. Select a smaller checkpoint/tier or use a GPU with more \
             VRAM."
        );
    }

    #[test]
    fn catalog_evidence_requires_a_per_tier_row_not_the_static_minimum() {
        let static_only = json!({ "candle": { "minMemoryGb": 24 } })
            .as_object()
            .unwrap()
            .clone();
        assert!(!has_candle_tier_peak_row(&static_only, "q4"));

        let evidenced = json!({
            "candle": { "vramGbByTier": { "q4": 18.0, "q8": 24.0 } }
        })
        .as_object()
        .unwrap()
        .clone();
        assert!(has_candle_tier_peak_row(&evidenced, "q4"));
        assert!(
            has_candle_tier_peak_row(&evidenced, NVFP4_TIER),
            "NVFP4 conservatively reuses the catalog q8 row, matching predicted_peak_gb"
        );
        assert!(!has_candle_tier_peak_row(&evidenced, "bf16"));
    }

    #[test]
    fn uncataloged_floor_adds_independently_resident_overlay_bytes() {
        let root = tempfile::tempdir().unwrap();
        let base = root.path().join("base.safetensors");
        std::fs::write(&base, vec![0_u8; 8192]).unwrap();
        let plain = candle_base_floor_gb(&[base.as_path()], 0).unwrap();
        let adapted = candle_base_floor_gb(&[base.as_path()], 4096).unwrap();
        assert!((adapted - plain - 4096.0 / BYTES_PER_GIB).abs() < f64::EPSILON);
    }

    #[test]
    fn floor_deduplicates_nested_paths_and_counts_files() {
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("model");
        std::fs::create_dir_all(&model).unwrap();
        let shard = model.join("model.safetensors");
        std::fs::write(&shard, vec![0_u8; 17]).unwrap();
        let external = root.path().join("external.safetensors");
        std::fs::write(&external, vec![0_u8; 23]).unwrap();
        assert_eq!(
            distinct_weight_bytes(&[&model, &shard, &external]),
            40,
            "the shard inside model/ is counted once; the external file is additive"
        );
    }

    #[test]
    fn tensor_prefix_accounting_counts_only_selected_subtrees() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("model.safetensors");
        let header = json!({
            "visual.block.weight": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] },
            "language_model.weight": { "dtype": "F32", "shape": [4], "data_offsets": [8, 24] },
            "encoder.conv.weight": { "dtype": "F32", "shape": [3], "data_offsets": [24, 36] },
            "decoder.conv.weight": { "dtype": "F32", "shape": [5], "data_offsets": [36, 56] }
        });
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&encoded);
        bytes.extend_from_slice(&[0_u8; 56]);
        std::fs::write(file, bytes).unwrap();

        assert_eq!(
            safetensors_tensor_bytes_with_prefixes(root.path(), &["visual.", "encoder."]),
            20,
            "language-model and decoder tensors are not charged to edit-only residency"
        );
    }
}
