use super::adapters::resolve_adapters;
#[cfg(not(target_os = "macos"))]
use super::admit_candle_base;
use super::artifact_resolution::model_repo;
use super::artifact_resolution::resolve_weights_dir;
#[cfg(target_os = "macos")]
use super::artifact_resolution::resolved_mlx_artifact_tier;
use super::conditioning::resolve_text_style_gain;
use super::conditioning::ResolvedImageExecution;
use super::events::consume_gen_events;
use super::krea_turbo_raw::request_carries_img2img_reference;
use super::krea_turbo_raw::KREA_RAW_MODEL_ID;
use super::load_spec::attach_manifest_text_encoder;
use super::load_spec::attach_required_components;
use super::load_spec::attach_selected_decoder;
#[cfg(not(target_os = "macos"))]
use super::load_spec::candle_certified_load_spec;
use super::load_spec::load_spec;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_resolved_tier_key;
#[cfg(not(target_os = "macos"))]
use super::memory::optimized_shared_memory_context;
use super::mlx_model;
#[cfg(target_os = "macos")]
use super::quantization::mlx_load_quant_for_resolved_artifact;
use super::quantization::resolve_quant;
use super::resolve_seed;
use super::sampling::resolve_guidance;
use super::stream::drive_gen_items;
use super::stream::start_cached_gen_stream_with_request_state;
use super::CancelFlag;
#[cfg(not(target_os = "macos"))]
use super::CandleBaseEvidence;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::ImageOutputTarget;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use super::Quant;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
// ---------------------------------------------------------------------------
// Krea 2 multi-phase denoise (epic 13879 S4, sc-13884): a `krea_2_raw` t2i job
// carrying an explicit `advanced.phases` list rendered through the new multi-phase engine
// primitive (inference PR #199 on MLX; PR #204 brought the candle sibling, sc-13887). ONE Raw
// denoise trajectory over ONE global sigma schedule,
// where each PHASE owns a contiguous step slice with its own guidance (per-phase true-CFG
// on/off) AND its own active subset of the job's load-time LoRA stack (per-phase toggling).
// The canonical workflow is "N steps Raw with true-CFG on, then M steps Raw + turbo-LoRA with
// CFG off", but the lane is general over any ordered phase list. Routed here from
// `ImageRoute::KreaMultiPhase`.
//
// # The phase list references the job's OWN LoRAs by index
//
// The gen-core contract (`GenerationRequest.phases`) references the load-time adapter stack
// (`LoadSpec::adapters`) by INDEX: a `PhaseAdapter { adapter: usize, weight }` names which of the
// already-loaded adapters this phase activates. The worker builds that stack from `request.loras`
// via `resolve_adapters`, which emits exactly one `AdapterSpec` per lora entry, IN ORDER — so
// `request.loras[i]` maps 1:1 to `LoadSpec::adapters[i]`. The client-supplied `advanced.phases`
// therefore selects a phase's adapters by index into the SAME `loras` array the job already loads;
// [`parse_multiphase_specs`] bounds-checks each index against `request.loras.len()` and
// [`build_generation_phases`] maps it straight to `PhaseAdapter.adapter`.
//
// # Engine surface + what this lane rejects
//
// Multi-phase is the Raw t2i variant only: it renders from PURE NOISE, so the engine
// (`mlx-gen-krea`'s `validate_phases`) rejects phases combined with reference/edit conditioning
// or the PiD decoder, and rejects an empty list / a 0-step phase. This lane mirrors THOSE rejects
// early on the SceneWorks side ([`ensure_multiphase_job_shape`] + [`parse_multiphase_specs`]) so a
// bad shape fails fast with a clear error BEFORE the heavy load, rather than deep in the engine.
//
// NOT mirrored here: the engine ALSO loud-rejects a multi-phase request on a model loaded with a
// ComfyUI `.diff`/`.diff_b` diff-patch adapter (that delta folds irreversibly into the base and
// cannot be toggled off for a base-only phase). That reject is ENGINE-enforced only — it fires LATE,
// after the adapters load, in the engine's `ensure_multiphase_allowed_for` (which sniffs the adapter
// file headers). There is deliberately no early SceneWorks-side probe: the engine already rejects it
// loudly, and the canonical workflow uses the ALLOWED low-rank turbo LoRA/LoKr (which toggles cleanly),
// so an early header sniff here would be redundant work on the happy path.
//
// The lane loads the `krea_2_raw` ENGINE (unlike S3's turbo-on-Raw, which swaps to the `krea_2_turbo`
// engine): multi-phase is a Raw-trajectory decomposition, and the engine keys the driver on the
// `krea_2_raw` descriptor id. This composes with — and takes PRECEDENCE over — the S3 whole-job
// turbo-on-Raw regime: an explicit `advanced.phases` is the finer-grained control, so the router
// checks this lane first (see `resolve_image_route` / `resolve_candle_image_route`).
//
// The whole file is backend-neutral and `include!`d on BOTH the macOS (MLX) build AND the candle
// build (sc-13887, like `krea_turbo_raw.rs`): the shape-detection, the `advanced.phases`
// parse/validate → `GenerationRequest::phases`, and the engine invocation all go through the shared
// registry harness + the backend-agnostic gen-core `phases` contract, so nothing here is
// MLX-specific and nothing needs a per-item cfg. The candle Krea engine honors `phases` too
// (inference PR #204).
// ---------------------------------------------------------------------------

/// Sanity cap on the number of phases in one multi-phase render. The engine imposes none, but a
/// legitimate Raw→Raw+turbo-LoRA workflow is 2–3 phases; a generous cap rejects an obviously
/// malformed / abusive list without constraining any real split. Not a creative limit — a guardrail.
const MAX_MULTIPHASE_PHASES: usize = 8;

/// Sanity cap on the TOTAL denoise-step budget (the sum of every phase's steps, which is the length
/// of the ONE global schedule). Single-phase Raw is 52 steps; a multi-phase split is typically well
/// under that. A generous ceiling catches a runaway/typo total (e.g. a phase asking for thousands of
/// steps) before it becomes a multi-minute render. Not a creative limit — a guardrail.
const MAX_MULTIPHASE_TOTAL_STEPS: u32 = 150;

/// One phase parsed from a job's `advanced.phases` — the SceneWorks-side mirror of gen-core's
/// [`gen_core::GenerationPhase`]. `loras` reference the job's OWN LoRA stack by index (which maps
/// 1:1 to `LoadSpec::adapters`); an EMPTY `loras` is a base-only phase (the common phase-1 case).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct MultiPhaseSpec {
    /// Contiguous denoise steps this phase runs (≥ 1). The sum across phases is the total budget.
    pub(super) steps: u32,
    /// Per-phase guidance: `Some(g > 0)` = true-CFG, `Some(0.0)` = CFG off, `None` inherits the
    /// request/Raw default.
    pub(super) guidance: Option<f32>,
    /// The load-time adapters this phase activates, referencing `request.loras` (== `LoadSpec::adapters`)
    /// by index. Empty = base-only.
    pub(super) loras: Vec<PhaseLoraRef>,
}

/// One adapter a phase activates: an index into the job's `loras` array (== `LoadSpec::adapters`,
/// since `resolve_adapters` emits one spec per lora in order) plus an optional per-phase weight
/// override (`None` uses the adapter's load-time scale).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PhaseLoraRef {
    pub(super) index: usize,
    pub(super) weight: Option<f32>,
}

/// True when a job carries an explicit `advanced.phases` (a present, non-null value). Cheap presence
/// check for the router gate — the shape is fully parsed + validated later by [`parse_multiphase_specs`],
/// so a malformed `phases` still routes HERE and fails loudly rather than being silently dropped by
/// falling through to another lane.
pub(super) fn request_has_multiphase(request: &ImageRequest) -> bool {
    request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved")
        .phases
        .is_some()
}

/// True when this is a Krea 2 **Raw** job carrying an explicit `advanced.phases` list and its Raw
/// weights resolve locally — the multi-phase denoise lane (S4). Keyed on model `krea_2_raw` + a present
/// `advanced.phases`, so EVERY job without `advanced.phases` is byte-for-byte unaffected. Placed FIRST
/// among the `krea_2_raw` lanes in [`prepare_image_route`] so an explicit phase list takes precedence
/// over the S3 whole-job turbo-on-Raw regime and the generic Raw t2i. The lane itself rejects
/// edit/pose/reference/PiD shapes loudly (multi-phase renders from pure noise), so the gate claims the
/// job and surfaces a clear error rather than diverting a conflicting shape elsewhere.
pub(super) fn krea_multiphase_available(request: &ImageRequest, settings: &Settings) -> bool {
    request.model == KREA_RAW_MODEL_ID
        && request_has_multiphase(request)
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

/// Reject the job SHAPES the multi-phase engine rejects, loudly and BEFORE the heavy load (mirrors
/// `mlx-gen-krea`'s `validate_phases`): multi-phase renders from pure noise, so edit mode, strict-pose
/// conditioning, an img2img reference, and the PiD decoder are all unsupported in v1. Surfacing these
/// here keeps a conflicting request from being silently rendered as bare-noise multi-phase (dropping
/// the reference/pose/edit the user asked for) — the router sends any `krea_2_raw` + `advanced.phases`
/// job to this lane, so this is where the conflict is caught.
///
/// AUTHORITATIVE guard, not a convenience: [`generate_krea_multiphase_stream`] builds a t2i-only
/// `GenerationRequest` (empty `conditioning`, no `use_pid`), so the engine's own conditioning backstop
/// (`validate_phases`' `!req.conditioning.is_empty()` / `use_pid` rejects) can NEVER fire — the engine
/// only ever sees a clean t2i request from this lane. That makes THESE checks the sole protection
/// against silently dropping a Raw conditioning source. Any future Raw conditioning entry point
/// (a new img2img/edit/mask/reference shape that reaches multi-phase) MUST add its reject here, or it
/// will be dropped with no error.
pub(super) fn ensure_multiphase_job_shape(execution: &ResolvedImageExecution) -> WorkerResult<()> {
    let request: &ImageRequest = execution;
    if request.mode == "edit_image" {
        return Err(WorkerError::InvalidPayload(
            "Krea multi-phase denoise renders from pure noise — edit mode (edit_image) is not \
             supported (sc-13884). Remove advanced.phases to run an edit."
                .to_owned(),
        ));
    }
    if execution.pose_source_count() > 0 {
        return Err(WorkerError::InvalidPayload(
            "Krea multi-phase denoise renders from pure noise — strict-pose conditioning is not \
             supported (sc-13884)."
                .to_owned(),
        ));
    }
    if request_carries_img2img_reference(request) {
        return Err(WorkerError::InvalidPayload(
            "Krea multi-phase denoise renders from pure noise — an img2img reference is not \
             supported (sc-13884)."
                .to_owned(),
        ));
    }
    if request.advanced_bool("usePid").unwrap_or(false) {
        return Err(WorkerError::InvalidPayload(
            "Krea multi-phase denoise does not support the PiD decoder yet (sc-13884 follow-on)."
                .to_owned(),
        ));
    }
    Ok(())
}

/// Parse + validate `advanced.phases` into the SceneWorks-side [`MultiPhaseSpec`] plan, bounds-checking
/// each phase's lora index against the job's own `loras` stack (== `LoadSpec::adapters`).
///
/// Rejects, loudly, exactly what the engine would (so the failure is early + clear, not deep in the
/// driver): a non-array / empty `phases`, more than [`MAX_MULTIPHASE_PHASES`] phases, a phase that is
/// not an object, a missing / 0-step `steps`, a non-finite or negative `guidance`, a `loras` that is
/// not an array, a lora entry missing `index`, a lora `index` out of range of the job's loras, a
/// non-finite lora `weight`, or a total step budget over [`MAX_MULTIPHASE_TOTAL_STEPS`]. `steps` and
/// numeric fields accept a JSON number or a numeric string (matching the rest of the `advanced` knobs).
pub(super) fn parse_multiphase_specs(request: &ImageRequest) -> WorkerResult<Vec<MultiPhaseSpec>> {
    let list = request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved")
        .phases
        .as_ref()
        .map(|bound| &bound.value)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "Krea multi-phase job is missing 'advanced.phases'.".to_owned(),
            )
        })?;
    if list.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "'advanced.phases' must contain at least one phase.".to_owned(),
        ));
    }
    if list.len() > MAX_MULTIPHASE_PHASES {
        return Err(WorkerError::InvalidPayload(format!(
            "'advanced.phases' has {} phases; at most {MAX_MULTIPHASE_PHASES} are supported.",
            list.len()
        )));
    }

    let lora_count = request.loras.len();
    let mut specs = Vec::with_capacity(list.len());
    let mut total_steps: u64 = 0;

    for (i, entry) in list.iter().enumerate() {
        let obj = entry.as_object().ok_or_else(|| {
            WorkerError::InvalidPayload(format!("phase {i}: each phase must be a JSON object."))
        })?;

        // steps: required, ≥ 1.
        let steps_raw = obj
            .get("steps")
            .and_then(|value| {
                value
                    .as_u64()
                    .or_else(|| value.as_str()?.trim().parse().ok())
            })
            .ok_or_else(|| {
                WorkerError::InvalidPayload(format!(
                    "phase {i}: 'steps' is required (a positive integer)."
                ))
            })?;
        if steps_raw == 0 {
            return Err(WorkerError::InvalidPayload(format!(
                "phase {i}: 'steps' must be at least 1."
            )));
        }
        // Clamp the cast; the total-budget cap below rejects any abusive value regardless.
        let steps = steps_raw.min(u64::from(u32::MAX)) as u32;
        total_steps += u64::from(steps);

        // guidance: optional; finite and ≥ 0 when present (0 = CFG off, > 0 = CFG on).
        let guidance = match obj.get("guidance") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let g = value
                    .as_f64()
                    .or_else(|| value.as_str()?.trim().parse().ok())
                    .ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "phase {i}: 'guidance' must be a number."
                        ))
                    })? as f32;
                if !g.is_finite() || g < 0.0 {
                    return Err(WorkerError::InvalidPayload(format!(
                        "phase {i}: 'guidance' must be a finite value >= 0 (0 = CFG off, > 0 = CFG on)."
                    )));
                }
                Some(g)
            }
        };

        // loras: optional array; empty / absent = a base-only phase.
        let loras = match obj.get("loras") {
            None | Some(Value::Null) => Vec::new(),
            Some(value) => {
                let arr = value.as_array().ok_or_else(|| {
                    WorkerError::InvalidPayload(format!(
                        "phase {i}: 'loras' must be an array of {{ index, weight? }} entries."
                    ))
                })?;
                let mut refs = Vec::with_capacity(arr.len());
                for (m, lora) in arr.iter().enumerate() {
                    let lora_obj = lora.as_object().ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "phase {i} lora {m}: each entry must be a JSON object."
                        ))
                    })?;
                    let index = lora_obj
                        .get("index")
                        .and_then(|value| {
                            value.as_u64().or_else(|| value.as_str()?.trim().parse().ok())
                        })
                        .ok_or_else(|| {
                            WorkerError::InvalidPayload(format!(
                                "phase {i} lora {m}: 'index' is required (an index into the job's loras)."
                            ))
                        })? as usize;
                    if index >= lora_count {
                        return Err(WorkerError::InvalidPayload(format!(
                            "phase {i} lora {m}: index {index} is out of range — the job loads \
                             {lora_count} LoRA(s) (valid indices 0..{}).",
                            lora_count.saturating_sub(1)
                        )));
                    }
                    let weight = match lora_obj.get("weight") {
                        None | Some(Value::Null) => None,
                        Some(value) => {
                            let w = value
                                .as_f64()
                                .or_else(|| value.as_str()?.trim().parse().ok())
                                .ok_or_else(|| {
                                    WorkerError::InvalidPayload(format!(
                                        "phase {i} lora {m}: 'weight' must be a number."
                                    ))
                                })? as f32;
                            if !w.is_finite() {
                                return Err(WorkerError::InvalidPayload(format!(
                                    "phase {i} lora {m}: 'weight' must be finite."
                                )));
                            }
                            Some(w)
                        }
                    };
                    refs.push(PhaseLoraRef { index, weight });
                }
                refs
            }
        };

        specs.push(MultiPhaseSpec {
            steps,
            guidance,
            loras,
        });
    }

    if total_steps > u64::from(MAX_MULTIPHASE_TOTAL_STEPS) {
        return Err(WorkerError::InvalidPayload(format!(
            "multi-phase total step budget is {total_steps}; at most {MAX_MULTIPHASE_TOTAL_STEPS} \
             are supported."
        )));
    }

    Ok(specs)
}

/// Map the parsed [`MultiPhaseSpec`] plan to the gen-core `phases` a `GenerationRequest` carries. Each
/// phase's lora `index` becomes `PhaseAdapter.adapter` VERBATIM — the index into `LoadSpec::adapters`
/// the engine bounds-checks against the loaded stack (which the worker builds from the same
/// `request.loras`, in order). `steps`/`guidance`/`weight` pass through unchanged.
pub(super) fn build_generation_phases(specs: &[MultiPhaseSpec]) -> Vec<gen_core::GenerationPhase> {
    specs
        .iter()
        .map(|phase| gen_core::GenerationPhase {
            steps: phase.steps,
            guidance: phase.guidance,
            adapters: phase
                .loras
                .iter()
                .map(|lora| gen_core::PhaseAdapter {
                    adapter: lora.index,
                    weight: lora.weight,
                })
                .collect(),
        })
        .collect()
}

/// Flat telemetry for a multi-phase generation (parity with [`krea_turbo_on_raw_raw_settings`] /
/// [`mlx_raw_settings`]). Records the Raw repo/tier that loaded, the TOTAL step budget (the sum of the
/// phases' steps — the flat `numInferenceSteps`), a null job-level `guidanceScale` (per-phase guidance
/// drives CFG), a `samplingRegime` marker, a `multiPhase` flag, and a compact replay-friendly summary
/// of the resolved phase plan.
fn krea_multiphase_raw_settings(
    request: &ImageRequest,
    repo: &str,
    total_steps: u32,
    quant_bits: Option<i64>,
    specs: &[MultiPhaseSpec],
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    // The engine ignores the flat `steps` when phases are present; record the SUM it actually runs.
    raw.insert("numInferenceSteps".to_owned(), json!(total_steps));
    // No single job-level guidance scale — each phase carries its own (CFG on/off).
    raw.insert("guidanceScale".to_owned(), Value::Null);
    raw.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(|bits| json!(bits)).unwrap_or(Value::Null),
    );
    raw.insert(
        "samplingRegime".to_owned(),
        Value::String(format!("{KREA_RAW_MODEL_ID}_multiphase")),
    );
    raw.insert("multiPhase".to_owned(), Value::Bool(true));
    // Replace the raw input `phases` with the resolved/normalized plan (indices + weights + steps) for
    // lineage / replay.
    let phases: Vec<Value> = specs
        .iter()
        .map(|phase| {
            json!({
                "steps": phase.steps,
                "guidance": phase.guidance,
                "loras": phase
                    .loras
                    .iter()
                    .map(|lora| json!({ "index": lora.index, "weight": lora.weight }))
                    .collect::<Vec<_>>(),
            })
        })
        .collect();
    raw.insert("phases".to_owned(), Value::Array(phases));
    raw
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) async fn candle_phase_adapter_memory(
    spec: &gen_core::LoadSpec,
    phases: &[gen_core::GenerationPhase],
) -> WorkerResult<crate::inference_runtime::cuda::converters::krea::PhaseAdapterMemory> {
    let bound =
        crate::inference_runtime::cuda::converters::krea::phase_adapter_memory(spec, phases)
            .map_err(|error| super::render::preload_plan_error(KREA_RAW_MODEL_ID, error))?;
    if bound.host_bytes > 0 {
        check_candle_phase_host_memory_with_minimum(
            bound.host_bytes,
            crate::admission::budget::probe_host_available_bytes().await,
            None,
            None,
        )?;
    }
    Ok(bound)
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
#[cfg_attr(not(test), allow(dead_code))]
fn check_candle_phase_host_memory(needed_bytes: u64, available: Option<u64>) -> WorkerResult<()> {
    check_candle_phase_host_memory_with_minimum(needed_bytes, available, None, None).map(|_| ())
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
fn check_candle_phase_host_memory_with_minimum(
    needed_bytes: u64,
    available: Option<u64>,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> WorkerResult<Option<sceneworks_core::admission::MemoryWarning>> {
    let resolved = crate::admission::image::admit_imported_phase_host_ram_with_minimum(
        "krea_multiphase",
        needed_bytes,
        available,
        minimum,
        exact_replay,
    );
    let decision = crate::admission::with_refusal_message(resolved.decision, |refusal| {
        format!(
            "Krea multi-phase adapters need {needed_bytes} host bytes, but only {} are available",
            refusal.available_bytes
        )
    });
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(resolved.warning),
    }
}

/// An imported generator may be a warm hit, where its resident factors are already paid for but
/// its next request workspace has never been allocated. Check the incremental device bytes against
/// current free VRAM without granting reclaim credit for the generator we are about to use.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) async fn admit_warm_candle_krea_workspace(
    label: &str,
    gpu_id: &str,
    needed_bytes: u64,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> WorkerResult<Option<sceneworks_core::admission::MemoryWarning>> {
    if needed_bytes == 0 {
        return Ok(None);
    }
    let budget = crate::admission::budget::probe_candle_vram_budget(gpu_id)
        .await
        .ok();
    check_warm_candle_krea_budget_with_minimum(
        label,
        gpu_id,
        needed_bytes,
        budget,
        minimum,
        exact_replay,
    )
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
#[cfg_attr(not(test), allow(dead_code))]
fn check_warm_candle_krea_budget(
    label: &str,
    gpu_id: &str,
    needed_bytes: u64,
    budget: Option<crate::fit_gate::VramBudget>,
) -> WorkerResult<()> {
    check_warm_candle_krea_budget_with_minimum(label, gpu_id, needed_bytes, budget, None, None)
        .map(|_| ())
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
fn check_warm_candle_krea_budget_with_minimum(
    label: &str,
    gpu_id: &str,
    needed_bytes: u64,
    budget: Option<crate::fit_gate::VramBudget>,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> WorkerResult<Option<sceneworks_core::admission::MemoryWarning>> {
    let live_budget_bytes = budget.map(|b| {
        let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
        let default_res = crate::admission::budget::candle_vram_reserve_bytes();
        let res = minimum.map_or(default_res, |m| {
            m.reserve_rule.resolve_reserve_bytes(default_res)
        });
        free_b.saturating_sub(res)
    });
    let resolved = crate::admission::image::admit_imported_warm_workspace_with_minimum(
        label,
        needed_bytes,
        budget.map(|b| b.free_gb),
        live_budget_bytes,
        minimum,
        exact_replay,
    );
    let decision = crate::admission::with_refusal_message(resolved.decision, |_| {
        format!("{label} workspace needs {needed_bytes} additional device bytes on GPU {gpu_id}")
    });
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(resolved.warning),
    }
}

#[cfg(test)]
#[test]
fn phased_candle_host_and_warm_device_allowances_use_available_bytes() {
    assert!(check_candle_phase_host_memory(1024, Some(1024)).is_ok());
    assert!(matches!(
        check_candle_phase_host_memory(1024, Some(1023)),
        Err(WorkerError::AdmissionRefused(refusal)) if refusal.message.contains("host bytes")
    ));
    assert!(check_candle_phase_host_memory(1024, None).is_ok());

    let budget = Some(crate::fit_gate::VramBudget {
        total_gb: 16.0,
        free_gb: 2.0,
    });
    let available = 2_u64 << 30;
    assert!(check_warm_candle_krea_budget("Krea multi-phase", "gpu", available, budget).is_ok());
    assert!(matches!(
        check_warm_candle_krea_budget("Krea multi-phase", "gpu", available + 1, budget),
        Err(WorkerError::AdmissionRefused(refusal)) if refusal.message.contains("device bytes")
    ));
}

#[cfg(target_os = "macos")]
pub(super) fn mlx_phase_adapter_workspace(
    spec: &gen_core::LoadSpec,
    request: &GenerationRequest,
) -> WorkerResult<u64> {
    crate::inference_runtime::mlx::converters::krea::multiphase::adapter_phase_additional_bytes(
        spec, request,
    )
    .map_err(|error| super::render::preload_plan_error(KREA_RAW_MODEL_ID, error))
}

/// A single image's phased trajectory, compiled against the selected load specification before
/// either native lane can materialize the generator.
pub(super) struct PreparedKreaMultiphase {
    request: GenerationRequest,
    plan: gen_core::RenderPlan,
    spec: std::sync::Arc<gen_core::LoadSpec>,
}

pub(super) fn prepare_multiphase_work(
    engine_id: &str,
    spec: &gen_core::LoadSpec,
    template: GenerationRequest,
    work: Vec<(i64, String)>,
) -> WorkerResult<Vec<(i64, PreparedKreaMultiphase)>> {
    let registry = crate::inference_runtime::media();
    let spec = std::sync::Arc::new(spec.clone());
    work.into_iter()
        .map(|(seed, prompt)| {
            let request = GenerationRequest {
                prompt,
                count: 1,
                seed: Some(seed as u64),
                ..template.clone()
            };
            let plan =
                super::render::compile_required_render_plan(registry, engine_id, &spec, &request)?;
            Ok((
                seed,
                PreparedKreaMultiphase {
                    request,
                    plan,
                    spec: spec.clone(),
                },
            ))
        })
        .collect()
}

pub(super) fn multiphase_pag_workspace(
    work: &[(i64, PreparedKreaMultiphase)],
    capability: Option<&gen_core::PagCapability>,
) -> u64 {
    work.iter()
        .map(|(_, item)| {
            let (width, height) = item.plan.output_size();
            crate::execution_planner::pag_workspace_bytes_for_prefix(
                width,
                height,
                1,
                item.plan.executed_steps() as u32,
                (item.plan.sigmas().len() - 1) as u32,
                capability,
                item.request.features.pag.as_ref(),
            )
        })
        .max()
        .unwrap_or(0)
}

/// Reflect the placement selected by the cold loader or observed on a warm hit. These fields
/// change where the same model is held; the request and every source remain those compiled before
/// loading. A proposed request policy cannot change the plan's load binding.
pub(super) fn loaded_krea_spec(
    spec: &gen_core::LoadSpec,
    placement: crate::generator_cache::ExecutionPolicy,
) -> Option<gen_core::LoadSpec> {
    if crate::generator_cache::ExecutionPolicy::from_load_spec(spec) == placement {
        return None;
    }
    let mut spec = spec.clone();
    spec.offload_policy = placement.offload_policy;
    spec.load_shape = placement.load_shape;
    spec.load_shape_declaration_result = placement.load_shape_declaration_result;
    Some(spec)
}

#[cfg(test)]
#[test]
fn multiphase_load_binding_preserves_sources_when_cache_placement_changes() {
    use gen_core::render::RenderLoadBinding;
    use gen_core::{AdapterKind, AdapterSpec, LoadShape, LoadShapeDeclarationResult, LoadSpec};
    use gen_core::{OffloadPolicy, WeightsSource};

    let requested = LoadSpec::new(WeightsSource::File("imported.safetensors".into()))
        .with_component(
            gen_core::BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir("base".into()),
        )
        .with_adapters(vec![AdapterSpec::new(
            "adapter.safetensors".into(),
            0.25,
            AdapterKind::Lora,
        )]);
    let requested_placement = crate::generator_cache::ExecutionPolicy::from_load_spec(&requested);
    assert!(loaded_krea_spec(&requested, requested_placement).is_none());

    let loaded_placement = crate::generator_cache::ExecutionPolicy {
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::DeferredMaterialization,
        load_shape_declaration_result: LoadShapeDeclarationResult::Eligible,
    };
    let actual = loaded_krea_spec(&requested, loaded_placement).unwrap();
    assert_eq!(
        crate::generator_cache::ExecutionPolicy::from_load_spec(&actual),
        loaded_placement
    );

    let restored = loaded_krea_spec(&actual, requested_placement).unwrap();
    assert_eq!(
        RenderLoadBinding::from_spec(&restored),
        RenderLoadBinding::from_spec(&requested)
    );
}

impl PreparedKreaMultiphase {
    pub(super) fn with_loaded_placement(
        mut self,
        placement: crate::generator_cache::ExecutionPolicy,
    ) -> WorkerResult<Self> {
        if let Some(spec) = loaded_krea_spec(&self.spec, placement) {
            self.plan = self.plan.rebind_load_placement(&spec).map_err(|error| {
                crate::generation_error(
                    "Krea multi-phase load placement did not match the plan",
                    error,
                )
            })?;
        }
        Ok(self)
    }

    pub(super) fn generate(
        mut self,
        generator: &dyn Generator,
        memory: Option<gen_core::GenerationMemory>,
        memory_strategy_context: Option<&gen_core::MemoryRunContext>,
        preview: gen_core::PreviewSink,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<super::render::GuidedPixels> {
        self.request.memory = memory;
        self.request.preview = preview;
        self.request.cancel = cancel.clone();
        let report = crate::memory_strategy::generate_with_scope_report_planned(
            generator,
            &mut self.request,
            &self.plan,
            memory_strategy_context,
            on_progress,
        )
        .map_err(|error| crate::generation_error("Krea multi-phase generation failed", error))?;
        let reports = super::render::GuidanceReports {
            pag: report.pag,
            nag: report.nag,
            low_res_start: report.low_res_start,
        };
        match report.output {
            Some(GenerationOutput::Images(mut images)) => {
                let image = images.pop().ok_or_else(|| {
                    WorkerError::Engine("Krea multi-phase generator produced no image".to_owned())
                })?;
                Ok((image.width, image.height, image.pixels, reports))
            }
            _ => Err(WorkerError::Engine(
                "Krea multi-phase generator returned non-image output".to_owned(),
            )),
        }
    }
}

/// The `LoadSpec::quantize` this lane hands the engine, per backend.
///
/// A named function rather than an inline `cfg` split because the two arms silently diverged once
/// already: the candle arm used to hardcode `None`, dropping the job's requested tier on the floor
/// where the sibling `krea_edit.rs` candle arm forwards it. Tier is a whole-pipeline contract — q4
/// means q4 for every segment — so the lane must not decide the tier behind the engine's back.
///
/// * **macOS/MLX** delegates to [`mlx_load_quant_for_resolved_artifact`], which maps the request to
///   what the RESOLVED per-tier artifact actually needs (the MLX turnkeys ship pre-quantized, so a
///   packed tier resolves to a `None` load quant on purpose).
/// * **Candle** forwards the request unchanged, matching `krea_edit.rs`. At pin 931366f62,
///   `candle-gen-krea`'s `actual_quant_tier` ignores `spec.quantize` entirely for a
///   `WeightsSource::Dir` spec (the builtin per-tier turnkey — the tier IS the staged directory), so
///   this is inert for the catalog path. It is load-bearing for an imported `WeightsSource::File`
///   native checkpoint: there, `(companion = Some(tier), requested = None)` is a hard
///   `Unsupported` — "no quant request, but its companion snapshot is packed" — so hardcoding `None`
///   made a legitimate matching-tier multi-phase request unrunnable while telling the user to
///   "request the matching tier" they had already requested. `spec.quantize` Q4/Q8 is documented
///   ACCEPTED by that provider (inference sc-9607).
pub(super) fn multiphase_load_quant(engine_id: &str, quant: Option<Quant>) -> Option<Quant> {
    #[cfg(target_os = "macos")]
    {
        mlx_load_quant_for_resolved_artifact(engine_id, quant)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = engine_id;
        quant
    }
}

/// Real multi-phase generation (epic 13879 S4, sc-13884): validate the job shape + phase list, resolve
/// the RAW weights + tier + the job's LoRA stack (the SAME stack the phases reference by index), load
/// the `krea_2_raw` ENGINE (the multi-phase driver keys on its descriptor id), and drive one output per
/// requested count through the phase plan. Mirrors [`generate_krea_turbo_on_raw_stream`]'s
/// blocking-thread + streamed-events shape and reuses [`consume_gen_events`]; differs in loading the Raw
/// (not Turbo) engine and passing `phases: Some(..)`.
pub(super) async fn generate_krea_multiphase_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    execution: &ResolvedImageExecution,
    target: ImageOutputTarget<'_>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let ImageOutputTarget {
        project_path,
        backend,
    } = target;
    let request = &plan.request;
    let _ = super::sampling::resolve_bespoke_pag(request)?;

    // Reject shapes the engine will reject (edit / pose / img2img reference / PiD), loudly, before any
    // heavy work — the router sends every `krea_2_raw` + `advanced.phases` job here, so this is the
    // single place a conflicting shape is caught rather than silently rendered from bare noise.
    ensure_multiphase_job_shape(execution)?;
    // Parse + validate the phase list against the job's own LoRA stack (indices bounds-checked here).
    let specs = execution
        .phases()
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "Krea multi-phase job is missing 'advanced.phases'.".to_owned(),
            )
        })?
        .to_vec();

    let raw_model = mlx_model(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not an MLX-backed model".to_owned()))?;
    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("Krea 2 Raw weights not found".to_owned()))?;
    // The `krea_2_raw` engine IS the multi-phase driver — its descriptor id (`krea_2_raw`) is what the
    // engine's `validate_phases` requires (multi-phase is the Raw t2i variant only). Distinct from the
    // S3 turbo-on-Raw lane, which swaps to the `krea_2_turbo` engine.
    let engine_id = raw_model.engine_id();

    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    // The SAME adapter stack the phases reference by index: `resolve_adapters` emits one `AdapterSpec`
    // per `request.loras` entry, in order, so `LoadSpec::adapters[i]` is `request.loras[i]` and a
    // phase's lora `index` selects it directly.
    let adapters = resolve_adapters(request, settings)?;
    let phases = build_generation_phases(&specs);
    let total_steps: u32 = specs.iter().map(|phase| phase.steps).sum();
    let repo = model_repo(request, &raw_model);
    let adapter_label = raw_model.adapter_label();
    let text_style_gain = resolve_text_style_gain(request);
    // Request-level default guidance for any phase that omits its own (the engine inherits
    // `req.guidance.unwrap_or(DEFAULT_RAW_GUIDANCE)`) — the same Raw default the single-phase path uses.
    let guidance = resolve_guidance(request, &raw_model);
    let mut sampling_controls = super::sampling::explicit_sampling_request(request);
    sampling_controls.features.nag = request
        .resolved_nag_with_capability(raw_model.descriptor.capabilities.nag.as_ref(), guidance)
        .map_err(WorkerError::InvalidPayload)?;
    let negative_prompt =
        (!request.negative_prompt.trim().is_empty()).then(|| request.negative_prompt.clone());

    // Plain per-image work: `request.count` renders, each its own seed + the base prompt.
    let work: Vec<(i64, String)> = (0..request.count as usize)
        .map(|index| (resolve_seed(request, index), request.prompt.clone()))
        .collect();
    let total = work.len();
    let raw_settings =
        krea_multiphase_raw_settings(request, &repo, total_steps, quant_bits, &specs);

    let (width, height) = (request.width, request.height);
    let adapter_count = adapters.len();
    let load_quant = multiphase_load_quant(engine_id, quant);
    let mut spec = attach_selected_decoder(
        load_spec(weights_dir.clone(), load_quant, adapters, None)
            .with_resolved_route(request.model.clone()),
        engine_id,
        request,
        settings,
    )?;
    spec = attach_required_components(spec, engine_id, &request.model_manifest_entry, settings)?;
    let unattached_spec = spec;
    let attached_spec =
        attach_manifest_text_encoder(unattached_spec, engine_id, request, settings)?;
    let mut spec = attached_spec.into_load_spec();
    if !spec.adapters.is_empty() && !spec.prepared_file_pins().is_prepared() {
        spec.prepare_file_sources()
            .map_err(|error| super::render::preload_plan_error(engine_id, error))?;
    }
    #[cfg(target_os = "macos")]
    let spec = {
        let resolved_tier = resolved_mlx_artifact_tier(&weights_dir, quant_bits);
        let route_mode = crate::memory_route_registry::MemoryRouteMode::TextToImage;
        let shaped = crate::memory_route_registry::evaluate_declared_mlx_load_shape_for_request(
            engine_id,
            resolved_tier,
            Some(route_mode),
            &request.model_manifest_entry,
            spec,
            crate::memory_route_registry::MemoryRouteRequestContext {
                mode: route_mode,
                reference_count: 0,
                use_pid: false,
                has_phases: true,
            },
        );
        if let Some(warning) =
            crate::memory_route_registry::mlx_load_shape_declaration_warning(&shaped)
        {
            tracing::warn!(
                event = "mlx_load_shape_declaration_warning",
                provider = engine_id,
                ?warning,
                "provider refused deferred materialization; retaining the safe eager multi-phase load path"
            );
        }
        shaped
    };
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let adapter_device_bytes = candle_phase_adapter_memory(&spec, &phases)
        .await?
        .device_bytes;

    let mut phase_request = GenerationRequest {
        negative_prompt,
        width,
        height,
        guidance,
        ..sampling_controls
    };
    if let Some(gain) = text_style_gain {
        phase_request.extensions.krea_mut().text_style_gain = Some(gain);
    }
    phase_request.features.phases = Some(phases);
    #[cfg(target_os = "macos")]
    let phase_adapter_workspace = mlx_phase_adapter_workspace(&spec, &phase_request)?;
    let work = prepare_multiphase_work(engine_id, &spec, phase_request, work)?;
    let pag_workspace_bytes =
        multiphase_pag_workspace(&work, raw_model.descriptor.capabilities.pag.as_ref())
            .saturating_add(crate::execution_planner::request_nag_workspace_bytes(
                request, width, height, 1,
            ));

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let (offload_policy, base_warning) = admit_candle_base(
        request,
        settings,
        &weights_dir,
        "Krea multi-phase",
        CandleBaseEvidence::Catalog,
        adapter_device_bytes.saturating_add(pag_workspace_bytes),
        crate::mlx_fit_gate::engine_supports_sequential(engine_id),
    )
    .await?;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    if let Some(warning) = base_warning {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let spec = spec.with_offload_policy(offload_policy);

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let (generation_memory, memory_strategy_context) = {
        let tier = candle_resolved_tier_key(request, &weights_dir, false);
        // Fresh post-evict VRAM probe (SW-7060): `admit_candle_base` above may have evicted the
        // resident generator and cleared `reclaimable_pool_gb` to `0`, so bypass the 1s
        // `nvidia-smi` heartbeat cache to observe the actual reclaimed free VRAM.
        let raw_budget = crate::admission::budget::probe_candle_vram_budget_fresh(&settings.gpu_id)
            .await
            .ok();
        let reclaimable_gb = crate::vram_gate::reclaimable_pool_gb(&settings.gpu_id);
        let budget =
            raw_budget.map(|budget| crate::vram_gate::with_reclaimable(budget, reclaimable_gb));
        let predicted_peak_gb = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
            &request.model_manifest_entry,
            tier,
            adapter_device_bytes,
        );
        let exact_replay_pin = request.exact_replay_memory_pin();
        let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
            &request.model,
            &request.model_manifest_entry,
            "candle",
            tier,
            width,
            height,
            1,
            0,
            adapter_device_bytes.saturating_add(pag_workspace_bytes),
            "text_to_image",
            exact_replay_pin.is_some(),
        );
        let reserve_gb = raw_budget.map_or(0.0, crate::vram_gate::ladder_reserve_gb);
        let evaluation =
            crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag_and_minimum(
                engine_id,
                &request.model,
                &spec,
                candle_certified_load_spec(
                    engine_id,
                    settings,
                    &spec,
                    &request.model_manifest_entry,
                    tier,
                ),
                &request.model_manifest_entry,
                tier,
                "text_to_image",
                (adapter_count > 0).then_some("lora"),
                gen_core::MemoryGeometry {
                    width,
                    height,
                    batch: 1,
                    frames: 1,
                    reference_count: 0,
                },
                false,
                false,
                false,
                true,
                budget,
                reserve_gb,
                predicted_peak_gb,
                adapter_device_bytes,
                if reclaimable_gb > 0.0 {
                    gen_core::MemoryCacheState::Warm
                } else {
                    gen_core::MemoryCacheState::Cold
                },
                None,
                None,
                pag_workspace_bytes,
                None,
                cell_minimum.as_ref(),
            )?;
        (
            evaluation.as_ref().and_then(|evaluation| evaluation.memory),
            evaluation.and_then(|evaluation| {
                optimized_shared_memory_context(engine_id, evaluation.context)
            }),
        )
    };
    #[cfg(target_os = "macos")]
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
        engine_id,
        &request.model,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    )
    .with_request_workspace(phase_adapter_workspace)
    .with_resolved_artifact_tier(resolved_mlx_artifact_tier(&weights_dir, quant_bits))?;
    #[cfg(target_os = "macos")]
    let memory_inputs = crate::mlx_fit_gate::MlxRequestInputs {
        native_batch: 1,
        conditioning_windows: None,
        width,
        height,
        count: request.count,
        mode: request.mode.clone(),
        overlay: (adapter_count > 0).then(|| format!("adapters:{adapter_count}")),
        has_reference: false,
        reference_count: 0,
        use_pid: false,
        has_phases: true,
        negative_branch: false,
        prefix_kv_cache_eligible: false,
        reference_resources: None,
        pag_workspace_bytes,
    };

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state(
        job.id.clone(),
        engine_id,
        adapter_count,
        spec,
        format!("{engine_id} load failed"),
        move |generator, _, loaded_policy, warm_policy, _, tx, cancel| {
            warm_policy
                .decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
            let facts_tx = tx.clone();
            drive_gen_items(
                tx,
                work,
                move |index, (seed, render), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let (out_w, out_h, pixels, reports) =
                        render.with_loaded_placement(loaded_policy)?.generate(
                            generator,
                            generation_memory,
                            memory_strategy_context.as_ref(),
                            preview,
                            &cancel,
                            on_progress,
                        )?;
                    let mut facts = crate::JsonObject::new();
                    reports.record(&mut facts);
                    if !facts.is_empty() {
                        let _ = facts_tx
                            .blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    }
                    Ok(Some((seed, out_w, out_h, pixels)))
                },
            )
        },
    );
    #[cfg(target_os = "macos")]
    let exact_replay_pin = request.exact_replay_memory_pin();
    #[cfg(target_os = "macos")]
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    #[cfg(target_os = "macos")]
    let tier_label = memory_plan.tier_label();
    #[cfg(target_os = "macos")]
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "mlx",
        tier_label,
        width,
        height,
        1,
        0,
        overlay_bytes,
        "text_to_image",
        exact_replay_pin.is_some(),
    );
    #[cfg(target_os = "macos")]
    let run_warning_runtime = tokio::runtime::Handle::current();
    #[cfg(target_os = "macos")]
    let run_warning_api = api.clone();
    #[cfg(target_os = "macos")]
    let run_warning_settings = settings.clone();
    #[cfg(target_os = "macos")]
    let run_warning_job_id = job.id.clone();
    #[cfg(target_os = "macos")]
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state(
        job.id.clone(),
        engine_id,
        adapter_count,
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone()),
        format!("{engine_id} load failed"),
        move |generator,
              cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              tx,
              cancel| {
            let mut request_cache_state = cache_state;
            // sc-18317: ONE warm hit is ONE decision, but this lane evaluates the request once per
            // item. Hand the real proposal to the first evaluation and an inert one to the rest, so a
            // multi-image job settles exactly one decision and emits exactly one event.
            let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
            let facts_tx = tx.clone();
            drive_gen_items(
                tx,
                work,
                move |index, (seed, render), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let memory_evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                        generator,
                        &memory_plan,
                        &memory_inputs,
                        request_cache_state,
                        loaded_policy.offload_policy,
                        warm_policy.take(),
                        external_committed_bytes,
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    )?;
                    if let Some(warning) =
                        crate::admission::image::below_minimum_warning_for_mlx_evaluation(
                            &memory_evaluation,
                            cell_minimum.as_ref(),
                            exact_replay_pin.as_ref(),
                        )
                    {
                        crate::progress::spawn_report_memory_warning(
                            &run_warning_runtime,
                            run_warning_api.clone(),
                            run_warning_settings.clone(),
                            run_warning_job_id.clone(),
                            warning,
                        );
                    }
                    request_cache_state = gen_core::MemoryCacheState::Warm;
                    let _request_memory_limit = memory_evaluation
                        .process_limit_bytes
                        .and_then(crate::generator_cache::apply_request_gpu_memory_limit);
                    let (out_w, out_h, pixels, reports) =
                        render.with_loaded_placement(loaded_policy)?.generate(
                            generator,
                            Some(memory_evaluation.memory),
                            Some(&memory_evaluation.context),
                            preview,
                            &cancel,
                            on_progress,
                        )?;
                    let mut facts = crate::JsonObject::new();
                    reports.record(&mut facts);
                    if !facts.is_empty() {
                        let _ = facts_tx
                            .blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    }
                    Ok(Some((seed, out_w, out_h, pixels)))
                },
            )
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter_label,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}
