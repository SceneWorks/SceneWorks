use super::adapters::resolve_adapters;
use super::artifact_resolution::model_repo;
use super::artifact_resolution::resolve_weights_dir;
use super::artifact_resolution::resolved_mlx_artifact_tier_for_model;
use super::conditioning::augment_prompt_for_angle;
use super::conditioning::edit_reference_ids;
use super::conditioning::load_reference_image;
use super::conditioning::pose_entries;
use super::conditioning::resolve_control_identity_source;
use super::conditioning::resolve_identity_init;
use super::conditioning::stage_likeness;
use super::conditioning::EditGrouping;
use super::conditioning::PoseInput;
use super::events::consume_gen_events;
use super::geometry::fit_engine_image;
use super::is_dense_te_tier;
use super::load_policy::release_declared_sequential_for_request;
use super::load_spec::attach_manifest_text_encoder;
use super::load_spec::attach_required_components;
use super::load_spec::attach_selected_decoder;
#[cfg(test)]
use super::load_spec::load_control_engine;
use super::load_spec::load_spec;
use super::mlx_model;
use super::pid::pid_effective_dims;
use super::pid::pid_output_tier;
use super::pid::pid_requested;
use super::pid::resolve_pid_weights;
use super::quantization::dense_te_requested_tier_bits;
use super::quantization::fixed_mlx_artifact_quant;
use super::quantization::mlx_load_quant_for_resolved_artifact;
use super::quantization::reconcile_resolved_tier_quant;
use super::quantization::resolve_quant;
use super::resolve_seed;
use super::routing::mlx_flux_strict_control_engine_id;
use super::sampling::resolve_guidance;
use super::sampling::resolve_steps;
use super::stream::drive_gen_items_scored;
use super::stream::drive_gen_items_scored_reported;
use super::stream::start_cached_gen_stream_with_request_state;
use super::strict_control::build_control_conditioning;
use super::strict_control::ensure_depth_estimator_dir;
use super::strict_control::preprocess_control_entry;
use super::strict_control::requested_control_kind;
use super::strict_control::resolve_control_source;
use super::strict_control::resolve_user_control_map;
use super::strict_control::strict_control_default_repo;
use super::strict_control::trusted_control_weight_revision;
use super::strict_control::validate_control_kind;
use super::zimage::augment_prompt_for_pose;
use super::zimage::CHARACTER_ANGLE_SET_ORDER;
use super::AdapterSpec;
use super::CancelFlag;
use super::Conditioning;
use super::ControlKind;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImageOutputTarget;
use super::ImagePlan;
use super::ImageRequest;
use super::LoadSpec;
use super::Progress;
use super::PromptEnhance;
use super::Quant;
use super::ResolvedModel;
use super::WeightsSource;
use crate::safe_weight_filename;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
// `EditGrouping` / `edit_grouping` moved to base.rs (sc-8946, F-144): they are the SHARED grouping for
// the FLUX.2 / Qwen-Edit / SenseNova-U1 edit lanes, not FLUX.2-specific, so navigation lands in base.rs.

/// The per-iteration plan shared by every native edit stream (FLUX.2 / Qwen-Edit / SenseNova-U1,
/// F-024 sc-8826): the `(seeds, prompts, pose_inputs)` grouping expansion, the
/// `angleSet`/`poseLibrary` raw-settings stamping, and the identity-likeness gate. Built once by
/// [`plan_edit_batch`] and consumed by all three lanes so a change to the plain-With-Character gate
/// (sc-4411) lands in exactly one place.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(super) struct EditBatch {
    /// Per-iteration seed (shared across an angle/pose set, per-image on the plain path).
    pub(super) seeds: Vec<i64>,
    /// Per-iteration prompt (angle/pose augment on the set paths, the base prompt on plain).
    pub(super) prompts: Vec<String>,
    /// Full `PoseInput`s (keypoints + hands + face) for the pose tier; `None` for angles/plain.
    pub(super) pose_inputs: Option<Vec<PoseInput>>,
    /// The lane's base raw settings with `angleSet`/`poseLibrary` stamped per grouping.
    pub(super) raw_settings: JsonObject,
    /// Whether this generation is identity-likeness scored (epic 4406): a Character-Studio angle
    /// set, a pose-library set, OR a plain With-Character `character_image` job (sc-4411). Drives
    /// the [`stage_likeness`] call each lane makes with `references[0]` as the scored source.
    pub(super) score_likeness: bool,
}

/// Build the [`EditBatch`] for a native edit stream from its resolved `grouping` and its
/// lane-specific `raw_settings` (the per-lane `*_edit_raw_settings` output — the ONLY per-stream
/// input, so the grouping/stamping/gating logic stays identical across FLUX.2 / Qwen / SenseNova).
///
/// Grouping expansion (parity with the `Mlx*Adapter` decision):
/// - `Poses(n)`: shared seed, one `augment_prompt_for_pose` prompt per pose, full `PoseInput`s kept
///   so whole-body poses thread hand/face articulation into the skeleton (sc-6702 / sc-6599).
/// - `Angles`: shared seed so noise-derived attributes (hair, lighting) stay constant across angles
///   — only the head pose changes (sc-2050 InstantID strategy) — with a per-angle prompt augment.
/// - `Plain`: `count` independent per-image seeds, the base prompt each.
///
/// Likeness gate (epic 4406, sc-4409 angles / sc-4410 poses / sc-4411 plain With-Character): the
/// generator-agnostic post-pass applies to EVERY character_image generation. `character_set` covers
/// the angle + pose sets; `plain_with_character` is a `character_image` job (so NOT an `edit_image`,
/// whose `Plain` grouping also lands here but carries a `sourceAssetId`, not an identity reference)
/// whose `Plain` grouping is the general subject-variation case — for that lane the scored reference
/// is `references[0]`, which for a `character_image` job IS the `referenceAssetId` (first in the
/// lane's `*_edit_reference_ids`). `score_likeness` covers all three.
#[cfg(target_os = "macos")]
pub(super) fn plan_edit_batch(
    request: &ImageRequest,
    execution: &super::conditioning::ResolvedImageExecution,
    grouping: &EditGrouping,
    mut raw_settings: JsonObject,
) -> EditBatch {
    let set_seed = resolve_seed(request, 0);
    let (seeds, prompts, pose_inputs): (Vec<i64>, Vec<String>, Option<Vec<PoseInput>>) =
        match grouping {
            EditGrouping::Poses(count) => {
                let poses = execution.poses().to_vec();
                let prompts = vec![augment_prompt_for_pose(&request.prompt); *count];
                (vec![set_seed; *count], prompts, Some(poses))
            }
            EditGrouping::Angles => {
                let prompts = CHARACTER_ANGLE_SET_ORDER
                    .iter()
                    .map(|angle| augment_prompt_for_angle(&request.prompt, angle))
                    .collect();
                (
                    vec![set_seed; CHARACTER_ANGLE_SET_ORDER.len()],
                    prompts,
                    None,
                )
            }
            EditGrouping::Plain => {
                let count = request.count as usize;
                let seeds = (0..count)
                    .map(|index| resolve_seed(request, index))
                    .collect();
                (seeds, vec![request.prompt.clone(); count], None)
            }
        };

    match grouping {
        EditGrouping::Angles => {
            raw_settings.insert("angleSet".to_owned(), Value::Bool(true));
        }
        EditGrouping::Poses(_) => {
            raw_settings.insert("poseLibrary".to_owned(), Value::Bool(true));
        }
        EditGrouping::Plain => {}
    }

    let character_set = matches!(grouping, EditGrouping::Angles | EditGrouping::Poses(_));
    let plain_with_character =
        matches!(grouping, EditGrouping::Plain) && request.mode == "character_image";
    let score_likeness = character_set || plain_with_character;

    EditBatch {
        seeds,
        prompts,
        pose_inputs,
        raw_settings,
        score_likeness,
    }
}

/// Pre-fit every resolved edit reference — the character `referenceAssetId`, the multi-image
/// `referenceAssetIds`, or the Image-Edit `sourceAssetId` alike — to the conditioning `width`×
/// `height` before it reaches the engine, unless the fit mode is `stretch` (which keeps the legacy
/// non-aspect resize). Mirrors the candle edit lane (`load_flux2_edit_references`), which fits every
/// reference the same way.
///
/// Unlike [`should_fit_edit_source`] — the edit-*source* gate that deliberately excludes character
/// references — this fits the character reference too. sc-8253: a non-square character reference was
/// previously left at native aspect and squished into the square (e.g. 1024²) latent by the
/// klein/qwen/sensenova edit engines, distorting face geometry and losing identity (measured on
/// klein: a 2400×1744 landscape reference → ArcFace 0.47 vs a square crop of the same photo → 0.60,
/// ≈ −0.13). Crop/pad-fitting the reference to the output aspect (cover+center-crop for `crop`,
/// letterbox for `pad`/`outpaint`) lets the engine's 1:1 latent mapping preserve the face.
pub(super) fn fit_edit_references(
    references: Vec<Image>,
    request: &ImageRequest,
    width: u32,
    height: u32,
) -> WorkerResult<Vec<Image>> {
    if request.fit_mode == "stretch" {
        return Ok(references);
    }
    references
        .into_iter()
        .map(|reference| fit_engine_image(reference, width, height, &request.fit_mode))
        .collect()
}

// `contain_box` / `fit_rgb` / `fit_engine_image` moved to image_jobs/base.rs (sc-6231) so they
// resolve on the candle lane too (video_jobs.rs + the candle edit handlers call `fit_engine_image`).

// ---------------------------------------------------------------------------
// FLUX.2-klein edit / reference (macOS MLX, sc-3029): the `flux2_klein_9b_edit` and
// `flux2_klein_9b_kv_edit` variants. This is the MLX implementation; the native Candle/CUDA sibling
// runs off-Mac and there is no Python fallback. One output per requested count, each
// conditioned on the shared reference image(s); the -kv variant auto-engages the
// reference-K/V cache (~2.4× edit speedup).
// ---------------------------------------------------------------------------

/// The engine edit-variant id for a FLUX.2 SceneWorks model, or `None` if the model
/// has no edit variant. The base 9b + true_v2 share `flux2_klein_9b_edit`; the -kv
/// distill uses `flux2_klein_9b_kv_edit` (reference-K/V cache); dev uses the
/// `flux2_dev_edit` variant (sc-5919) — the same dev snapshot, edit conditioning via
/// the DiT token concat (Reference / MultiReference), embedded guidance, no -kv cache.
pub(crate) fn flux2_edit_engine_id(model: &str) -> Option<&'static str> {
    match model {
        "flux2_klein_9b" | "flux2_klein_9b_true_v2" => Some("flux2_klein_9b_edit"),
        "flux2_klein_9b_kv" => Some("flux2_klein_9b_kv_edit"),
        "flux2_dev" => Some("flux2_dev_edit"),
        _ => None,
    }
}

/// Whether the edit provider owns its request-time memory safety instead of flowing through the
/// generic MLX estimate selector. FLUX.2 Dev has a calibrated multi-reference safety contract;
/// the Klein edit variants do not use that provider-specific branch.
pub(crate) fn flux2_edit_uses_provider_memory_safety(engine_id: &str) -> bool {
    engine_id == "flux2_dev_edit"
}

pub(super) const MAX_KLEIN_EDIT_REFERENCES: usize = 8;

/// Refuse an `advanced.usePid` opt-in on a FLUX.2 **Dev** route (sc-20799).
///
/// The memory-route registry declares `pid: [false]` for all three Dev providers (`flux2_dev`,
/// `flux2_dev_edit`, `flux2_dev_control`), and neither the Dev edit engine nor the
/// Fun-Controlnet-Union engine wires a PiD decode path — so the request-scoped declaration, the fit
/// plan, and the render would all be built for a decode the user did not get. Both lanes previously
/// discarded the flag with no diagnostic: the job succeeded and quietly produced base-resolution
/// output. `pid_backbone_for("flux2_dev")` DOES resolve (`"flux2"`), so this is reachable from the
/// ordinary Studio flow simply by leaving the toggle on while switching model or mode.
///
/// Deliberately scoped to the Dev routes by the caller: the Klein edit variants declare and
/// implement PiD, and must keep resolving it.
fn refuse_pid_on_flux2_dev_route(route_label: &str, request: &ImageRequest) -> WorkerResult<()> {
    if pid_requested(request) {
        return Err(WorkerError::InvalidPayload(format!(
            "{route_label} does not implement the PiD decoder. Clear advanced.usePid, or choose a \
             model whose route implements it."
        )));
    }
    Ok(())
}

pub(super) fn flux2_edit_reference_ids(
    request: &ImageRequest,
    engine_id: &str,
) -> WorkerResult<Vec<String>> {
    if engine_id == "flux2_dev_edit" {
        return Ok(edit_reference_ids(request));
    }
    let ids = if !request.reference_asset_ids.is_empty() {
        request.reference_asset_ids.clone()
    } else if let Some(id) = request
        .reference_asset_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
    {
        vec![id.to_owned()]
    } else if request.mode == "edit_image" {
        request
            .source_asset_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(|id| vec![id.to_owned()])
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    if engine_id != "flux2_dev_edit" && !(1..=MAX_KLEIN_EDIT_REFERENCES).contains(&ids.len()) {
        return Err(WorkerError::InvalidPayload(format!(
            "FLUX.2 Klein edit requires between 1 and {MAX_KLEIN_EDIT_REFERENCES} reference images."
        )));
    }
    Ok(ids)
}

// `MAX_EDIT_REFERENCES` / `edit_reference_ids` moved to base.rs (sc-8946, F-144): shared by the
// FLUX.2 / SenseNova-via-grouping edit lanes, so they live with the other shared edit helpers.

/// True when this is a FLUX.2 edit job whose base weights resolve. Klein edit modes always belong
/// to the bespoke route, including malformed 0/9+ reference requests: the stream preflight rejects
/// their exact cardinality instead of letting the generic MLX lane silently discard conditioning.
/// FLUX.2 Dev preserves its established reference-gated routing.
pub(super) fn flux2_edit_available(request: &ImageRequest, settings: &Settings) -> bool {
    let Some(engine_id) = flux2_edit_engine_id(&request.model) else {
        return false;
    };
    let edit_mode = flux2_edit_route_mode(engine_id, &request.mode);
    let references_available = engine_id != "flux2_dev_edit"
        || flux2_edit_reference_ids(request, engine_id).is_ok_and(|ids| !ids.is_empty());
    edit_mode
        && references_available
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

pub(super) fn flux2_edit_route_mode(engine_id: &str, mode: &str) -> bool {
    engine_id == "flux2_dev_edit"
        || matches!(mode, "edit_image" | "character_image" | "style_variations")
}

/// One `Reference` (single) or one `MultiReference` (N) edit conditioning from the
/// resolved reference images (cloned per output).
pub(super) fn build_edit_conditioning(references: &[Image]) -> Vec<Conditioning> {
    if references.len() == 1 {
        vec![Conditioning::Reference {
            image: references[0].clone(),
            strength: None,
        }]
    } else {
        vec![Conditioning::MultiReference {
            images: references.to_vec(),
        }]
    }
}

pub(super) fn flux2_edit_conditioning_reference_count(
    user_references: usize,
    has_pose: bool,
) -> u32 {
    let references = if has_pose { 2 } else { user_references };
    u32::try_from(references).unwrap_or(u32::MAX)
}

/// Realism-safe default image-guidance scale for the klein/dev edit identity lever (sc-8273 A/B:
/// ≥2.0 over-smooths skin / "clay"; 1.5 holds identity with natural texture).
const DEFAULT_EDIT_IMAGE_GUIDANCE: f32 = 1.5;

/// Image-guidance scale (the "Identity strength" lever) for the FLUX.2 klein/dev EDIT path
/// (sc-8278), threaded onto `GenerationRequest.image_guidance`. The engine extrapolates the
/// reference condition (`v = v_img0 + s·(v_ref − v_img0)`) so a strong scene prompt no longer
/// drowns the reference identity (sc-8234: ArcFace 0.60 → 0.38 without it). Reads the shared
/// identity-strength slider value `advanced.ipAdapterScale` (the "Identity strength" knob the web
/// already sends for character refs; klein's catalog entry sets its range to ~1.0–2.5 / default
/// 1.5). `≤1.0` = off. Defaults to the realism-safe validated value 1.5 (sc-8273) when a character
/// reference is present and the knob is unspecified; `None` outside `character_image` mode or with
/// no reference (off = byte-identical render).
pub(super) fn flux2_edit_image_guidance(engine_id: &str, request: &ImageRequest) -> Option<f32> {
    if engine_id == "flux2_klein_9b_kv_edit" {
        return None;
    }
    if request.mode != "character_image" {
        return None;
    }
    let has_reference = request
        .reference_asset_id
        .as_deref()
        .is_some_and(|id| !id.trim().is_empty())
        || !request.reference_asset_ids.is_empty();
    if !has_reference {
        return None;
    }
    let scale = request
        .advanced_f64("ipAdapterScale")
        .map(|value| value as f32)
        .unwrap_or(DEFAULT_EDIT_IMAGE_GUIDANCE)
        .clamp(1.0, 2.5);
    (scale > 1.0).then_some(scale)
}

/// Effective text guidance for FLUX.2 reference/edit paths. Character/Image Studio's variation
/// slider emits `trueCfgScale`; `guidanceScale` remains the direct-request/legacy fallback.
pub(super) fn flux2_edit_text_guidance(
    request: &ImageRequest,
    model: &ResolvedModel,
) -> Option<f32> {
    if !model.supports_guidance() {
        return None;
    }
    request
        .authored_advanced_f64("trueCfgScale")
        .or_else(|| request.authored_advanced_f64("guidanceScale"))
        .map(|value| value as f32)
        .or_else(|| resolve_guidance(request, model))
}

/// Resolve the numeric tier the FLUX.2 edit provider will actually load. Standard tier resolution
/// may fall through q4 → q8 → bf16 when the requested directory is absent, so the request-derived
/// tier must be reconciled against the resolved directory before it enters either `LoadSpec` or the
/// provider safety context. Keeping those two identities equal but wrong would bypass tier-sensitive
/// memory admission.
pub(super) fn flux2_edit_resolved_quant(
    request: &ImageRequest,
    weights_dir: &Path,
    model_id: &str,
    job_id: &str,
    backend: &str,
) -> (Option<Quant>, Option<i64>) {
    if let Some(fixed) = fixed_mlx_artifact_quant(model_id) {
        // The converted artifact is a single dense BF16 transformer. Ignore stale/crafted tier
        // preferences so declaration, fit, recipe, and provider identities all name the bytes that
        // actually load.
        return fixed;
    }
    let requested = resolve_quant(request, Some(weights_dir));
    let dense_text_encoder = is_dense_te_tier(request);
    let requested_for_reconcile = if dense_text_encoder {
        (None, dense_te_requested_tier_bits(request))
    } else {
        requested
    };
    reconcile_resolved_tier_quant(
        requested_for_reconcile,
        weights_dir,
        &request.model_manifest_entry,
        !dense_text_encoder,
        model_id,
        job_id,
        backend,
    )
}

/// Measured activation/transient allowance on top of the sc-6211 chunked request peak. This is NOT the
/// shared-pool OS/foreign reserve: it is submitted as the provider context's typed reserved headroom,
/// keeping the two quantities separate while preserving the original 12 GiB fit boundary exactly.
const FLUX2_DEV_EDIT_ACTIVATION_TRANSIENT_GB: f64 = 12.0;
/// Build the calibrated request context consumed by the FLUX.2 provider's `safety_check`. The worker
/// owns the live unified-memory reading and request facts; the provider owns the calibrated formula,
/// numeric-tier enforcement, and final accept/reject decision.
///
/// `None` here is NOT "run unadmitted" (sc-20799). The calibrated contract genuinely covers only the
/// multi-reference route — its route gate refuses `reference_count < 2` outright — so a
/// single-reference request is admitted by the request-scoped declared path instead
/// (`Flux2EditMemoryAuthority::RequestScopedAdmissionOnly`). An unavailable live-memory probe still
/// yields no context and therefore no provider decision.
pub(super) fn flux2_dev_edit_memory_context(
    contract: &gen_core::MemoryProviderContract,
    quant: Option<gen_core::Quant>,
    reference_count: usize,
    width: u32,
    height: u32,
    total_gb: Option<f64>,
) -> WorkerResult<Option<gen_core::MemoryRunContext>> {
    if reference_count < 2 {
        return Ok(None);
    }
    let Some(total_gb) = total_gb else {
        return Ok(None);
    };
    let calibration = contract.calibration.as_ref().ok_or_else(|| {
        WorkerError::Engine(
            "FLUX.2-dev edit provider has no memory calibration identity".to_owned(),
        )
    })?;
    let bytes = |gb: f64| {
        (gb * 1024.0 * 1024.0 * 1024.0)
            .round()
            .clamp(0.0, u64::MAX as f64) as u64
    };
    Ok(Some(gen_core::MemoryRunContext {
        // The provider's resident request path itself auto-engages the long-sequence activation
        // bound. This context admits that real path; it does not invent a separately selectable rung.
        selection: gen_core::MemorySelection {
            strategy: gen_core::MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: gen_core::MemoryNumericTier {
                precision: gen_core::Precision::Bf16,
                quant,
                component_precision_floors: &[],
            },
        },
        optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
        calibration_abi: calibration.abi,
        calibration_fingerprint: calibration.fingerprint.clone(),
        load_shape: calibration.load_shape,
        mode: gen_core::MemoryMode::Edit,
        has_reference: true,
        use_pid: false,
        has_phases: false,
        geometry: gen_core::MemoryGeometry {
            width,
            height,
            batch: 1,
            frames: 1,
            reference_count: u32::try_from(reference_count).unwrap_or(u32::MAX),
        },
        // Multi-reference is request geometry, not a distinct overlay identity. Encoding the count
        // here would violate the provider's opaque identity-axis contract; the provider reads the
        // exact count from `geometry.reference_count`.
        reference_resources: None,
        overlay: None,
        budget: gen_core::MemoryBudget {
            total_bytes: bytes(total_gb),
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: bytes(FLUX2_DEV_EDIT_ACTIVATION_TRANSIENT_GB),
        },
        // The provider recomputes this from geometry/reference count/tier and ignores caller input.
        predicted_peak_bytes: 0,
        cache_state: gen_core::MemoryCacheState::Cold,
        evidence_revision: "provider-owned-flux2-dev-edit-fit".to_owned(),
        low_res_start: None,
    }))
}

/// Which memory-run context governs ONE FLUX.2 edit request (sc-20799).
///
/// The FLUX.2-dev edit provider owns a CALIBRATED contract
/// (`sc-16593-flux2-dev-edit-evidence-v2`) whose route gate — `mlx_gen_flux2::memory_strategy::
/// safety_check` at the pinned engine revision — accepts a context only when
/// `mode == Edit && has_reference && geometry.reference_count >= 2`. So the two authorities are not
/// interchangeable, and which one wins is a property of the request, not of call order:
///
/// * `>= 2` references: the calibrated provider contract is the authority. Handing it the declared
///   request-scoped context instead would replace a measured multi-reference decision with the
///   generic one.
/// * `< 2` references on the dev edit provider: the provider's own gate would REFUSE any context at
///   all, so the request-scoped evaluation admits the request (`mlx_fit_gate::evaluate_request`
///   returns a typed `InvalidPayload` when nothing fits) and then hands the provider no context.
///   Before sc-20799 this route had NO evaluation and NO context — it ran completely unadmitted.
/// * Klein edit variants: no provider-owned branch at all; the declared path is the authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flux2EditMemoryAuthority {
    /// The FLUX.2-dev edit provider's calibrated multi-reference contract decides.
    ProviderCalibrated,
    /// The declared request-scoped evaluation decides, and its context reaches the provider.
    RequestScoped,
    /// The declared request-scoped evaluation ADMITS the request, but its context is not offered to
    /// the provider (whose calibrated gate covers only the multi-reference route).
    RequestScopedAdmissionOnly,
}

/// Resolve [`Flux2EditMemoryAuthority`] for one concrete conditioning set. `reference_count` is the
/// count the engine will actually receive (the pose tier's `[skeleton, reference]` pair included),
/// not the number of user-selected references.
fn flux2_edit_memory_authority(
    use_provider_memory_safety: bool,
    reference_count: usize,
) -> Flux2EditMemoryAuthority {
    if !use_provider_memory_safety {
        return Flux2EditMemoryAuthority::RequestScoped;
    }
    if reference_count >= 2 {
        Flux2EditMemoryAuthority::ProviderCalibrated
    } else {
        Flux2EditMemoryAuthority::RequestScopedAdmissionOnly
    }
}

/// The `MemoryRunContext` that reaches `memory_strategy::generate_with_scope` — and therefore the
/// provider's own `memory_strategy_safety_check` — for one FLUX.2 edit render.
///
/// This is deliberately a function of the resolved [`Flux2EditMemoryAuthority`] alone, not of which
/// of the two candidate contexts happens to be populated. The previous
/// `evaluation.or(provider_context)` expression silently depended on the dev edit lane producing no
/// evaluation at all; now that it does produce one, that ordering would have handed the calibrated
/// multi-reference route a generic context, and handed the single-reference route a context whose
/// `reference_count = 1` the provider's route gate refuses outright.
fn flux2_edit_memory_run_context<'a>(
    authority: Flux2EditMemoryAuthority,
    memory_evaluation: Option<&'a crate::mlx_fit_gate::MlxRequestEvaluation>,
    provider_memory_context: Option<&'a gen_core::MemoryRunContext>,
) -> Option<&'a gen_core::MemoryRunContext> {
    match authority {
        Flux2EditMemoryAuthority::ProviderCalibrated => provider_memory_context,
        Flux2EditMemoryAuthority::RequestScoped => {
            memory_evaluation.map(|evaluation| &evaluation.context)
        }
        // The request has ALREADY been admitted by `mlx_fit_gate::evaluate_request` — this is not
        // the old fail-open. Offering the declared context here would refuse every
        // single-reference FLUX.2-dev edit at the provider's calibrated route gate.
        Flux2EditMemoryAuthority::RequestScopedAdmissionOnly => None,
    }
}

/// Provider execution receipts collected from a single FLUX.2 edit or control render.
pub(super) struct Flux2RenderReports {
    pub(super) pag: Option<gen_core::PagExecutionReport>,
    pub(super) step_cache: Option<gen_core::StepCacheTelemetry>,
}

/// Generate one FLUX.2 edit image conditioned on `conditioning` (the reference set).
/// Distilled klein: guidance 1.0, no negative prompt.
#[allow(clippy::too_many_arguments)]
pub(super) fn flux2_edit_generate_one(
    generator: &dyn Generator,
    sampling: &GenerationRequest,
    use_provider_memory_safety: bool,
    use_pid: bool,
    memory_evaluation: Option<&crate::mlx_fit_gate::MlxRequestEvaluation>,
    total_unified_memory_gb: Option<f64>,
    quant: Option<gen_core::Quant>,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    image_guidance: Option<f32>,
    conditioning: Vec<Conditioning>,
    enhance: &PromptEnhance,
    prompt_enhancement: gen_core::PromptEnhancementSink,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(u32, u32, Vec<u8>, Flux2RenderReports)> {
    let reference_count = conditioning
        .iter()
        .map(|conditioning| match conditioning {
            Conditioning::Reference { .. } => 1,
            Conditioning::MultiReference { images } => images.len(),
            _ => 0,
        })
        .sum();
    let authority = flux2_edit_memory_authority(use_provider_memory_safety, reference_count);
    // The selected rung's execution knobs are applied ONLY when that same selection also governs
    // the provider request scope. On the dev edit lane the declared selection admits the request
    // but never opens a provider scope, so engaging its rung here would run an optimized shape the
    // provider was never told about.
    let selected_memory = matches!(authority, Flux2EditMemoryAuthority::RequestScoped)
        .then(|| memory_evaluation.map(|evaluation| evaluation.memory))
        .flatten();
    let mut request = GenerationRequest {
        prompt: prompt.to_owned(),
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance,
        image_guidance,
        conditioning,
        memory: selected_memory,
        step_cache: sampling.step_cache,
        preview,
        cancel: cancel.clone(),
        sampler: sampling.sampler.clone(),
        scheduler: sampling.scheduler.clone(),
        scheduler_shift: sampling.scheduler_shift,
        ..Default::default()
    };
    if use_pid {
        request.features.pid = Some(gen_core::PidParams::enabled());
    }
    request.features.pag = sampling.features.pag.clone();
    enhance.apply(&mut request, prompt_enhancement);
    let provider_memory_context = if use_provider_memory_safety {
        let contract = generator.memory_strategy_contract().ok_or_else(|| {
            WorkerError::Engine(
                "FLUX.2-dev edit provider did not expose its memory-safety contract".to_owned(),
            )
        })?;
        flux2_dev_edit_memory_context(
            contract,
            quant,
            reference_count,
            width,
            height,
            total_unified_memory_gb,
        )?
    } else {
        None
    };
    let memory_context = flux2_edit_memory_run_context(
        authority,
        memory_evaluation,
        provider_memory_context.as_ref(),
    );
    let report = crate::memory_strategy::generate_with_scope_report(
        generator,
        &mut request,
        memory_context,
        on_progress,
    )
    .map_err(|error| match error {
        gen_core::Error::Unsupported(reason) if memory_context.is_some() => {
            WorkerError::InvalidPayload(reason)
        }
        error => crate::generation_error("edit generation failed", error),
    })?;
    let reports = Flux2RenderReports {
        pag: report.pag,
        step_cache: report.step_cache,
    };
    match report.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("edit generator produced no image".to_owned())
            })?;
            Ok((image.width, image.height, image.pixels, reports))
        }
        _ => Err(WorkerError::Engine(
            "edit generator returned non-image output".to_owned(),
        )),
    }
}

/// Real FLUX.2 edit generation: load the edit variant once, then `count` outputs each
/// conditioned on the shared reference set. Mirrors [`generate_stream`]'s blocking-
/// thread + streamed-events shape and reuses [`consume_gen_events`].
pub(super) async fn generate_flux2_edit_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    execution: &super::conditioning::ResolvedImageExecution,
    target: ImageOutputTarget<'_>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let ImageOutputTarget {
        project_path,
        backend,
    } = target;
    let request = &plan.request;
    request
        .reject_chained_denoise_passes("FLUX.2 edit")
        .map_err(WorkerError::InvalidPayload)?;
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let _ = super::sampling::resolve_bespoke_step_cache(request)?;
    let sampling = super::sampling::explicit_sampling_request(request);
    let model = mlx_model(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not an MLX-backed model".to_owned()))?;
    let engine_id = flux2_edit_engine_id(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not a FLUX.2 edit model".to_owned()))?;
    // Claiming the bespoke route is independent of cardinality so malformed Klein edit requests
    // cannot fall through to generic MLX. Reject the exact 1..=8 contract before resolving weights,
    // adapters, PiD, or any reference bytes.
    let reference_ids = flux2_edit_reference_ids(request, engine_id)?;
    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("FLUX.2 weights not found".to_owned()))?;
    let (quant, quant_bits) =
        flux2_edit_resolved_quant(request, &weights_dir, &request.model, &job.id, backend);
    let steps = resolve_steps(request, &model);
    let guidance = flux2_edit_text_guidance(request, &model);
    // Identity strength (sc-8278): map the UI `referenceStrength` slider onto the engine's
    // image-guidance CFG so a strong prompt doesn't drop the reference identity (sc-8234).
    let image_guidance = flux2_edit_image_guidance(engine_id, request);
    let adapters = resolve_adapters(request, settings)?;
    let pid_weights = if engine_id == "flux2_dev_edit" {
        // sc-20799: refuse the opt-in instead of dropping it. Klein edit keeps its real PiD route.
        refuse_pid_on_flux2_dev_route("FLUX.2-dev edit", request)?;
        None
    } else {
        resolve_pid_weights(request, &settings.data_dir, &request.model)?
    };
    let use_pid = pid_weights.is_some();
    let (width, height) = pid_effective_dims(
        request.width,
        request.height,
        use_pid,
        pid_output_tier(request),
    );
    let repo = model_repo(request, &model);
    let adapter_label = model.adapter_label();

    // Resolve the reference image(s) on the async side (decode → Send Image moved in).
    let mut references = Vec::with_capacity(reference_ids.len());
    for id in &reference_ids {
        references.push(load_reference_image(
            &settings.data_dir,
            &request.project_id,
            id,
            project_path,
        )?);
    }
    if references.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "FLUX.2 edit requires a reference image".to_owned(),
        ));
    }
    // sc-3030 / sc-8253 fit_image: pre-fit every reference (the Image-Edit source AND the
    // Character-Studio character reference) to the output W×H (crop / pad / outpaint→pad) so an
    // off-aspect reference isn't squished into the square latent. `stretch` keeps the legacy resize.
    references = fit_edit_references(references, request, width, height)?;

    // The provider owns the final multi-reference memory-safety decision. Resolve the worker-owned
    // live total once on the async side; each concrete conditioning set below supplies its actual
    // reference count (including the pose skeleton + identity-reference pair).
    let use_provider_memory_safety = flux2_edit_uses_provider_memory_safety(engine_id);
    let total_unified_memory_gb = if use_provider_memory_safety {
        crate::admission::budget::probe_mlx_total_unified_gib().ok()
    } else {
        None
    };

    // sc-3030 per-iteration grouping: a Character-Studio angle set (11 shared-seed,
    // per-angle prompt) / best-effort pose tier (one per pose, shared seed, each a
    // `[skeleton, reference]` set) / else the plain per-image reference path. The grouping
    // expansion, angleSet/poseLibrary stamping, and the identity-likeness gate (incl. the sc-4411
    // plain-With-Character case) are the shared `plan_edit_batch` builder (F-024 sc-8826). The
    // whole-body pose PoseInputs thread their hand/face articulation into the skeleton below
    // (sc-6702). Identity-likeness scoring (epic 4406, sc-4409 angles / sc-4410 poses / sc-4411
    // plain With-Character) applies to EVERY character_image generation on this FLUX.2 edit lane,
    // which produces the FINAL image directly (no face-restore pass), so scoring the generated
    // image scores what the user sees.
    let grouping = super::conditioning::edit_grouping_resolved(execution);
    let EditBatch {
        seeds,
        prompts,
        pose_inputs,
        raw_settings,
        score_likeness,
    } = plan_edit_batch(
        request,
        execution,
        &grouping,
        super::sampling::edit_raw_settings(
            request,
            &repo,
            steps,
            guidance,
            Some(quant_bits),
            engine_id,
            Some(references.len()),
        ),
    );
    let total = seeds.len();

    // Stage the antelopev2 face stack (same bundle InstantID uses; a no-op if already cached) and
    // capture the source identity reference + its asset id; the `!Send` scorer is built ONCE inside
    // the generator-worker closure below and reused across all outputs. Staging is non-fatal (a
    // failure → no scorer → scores omitted, the generation still renders). The scored reference is
    // `references[0]` — for a character_image job that IS the `referenceAssetId` (first in
    // `edit_reference_ids`).
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        score_likeness,
        "character_image face-stack staging failed; likeness scores omitted",
    )
    .await;
    let likeness_source =
        (score_likeness && face_stack_dir.is_some()).then(|| references[0].clone());
    let likeness_source_ref = reference_ids.first().cloned();

    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    let adapter_count = adapters.len();
    // sc-6135: FLUX.2-dev caption upsampling — image-conditioned on the reference for the edit path.
    // Gated to dev by the engine + the manifest `ui.promptEnhance` toggle; off for klein.
    let enhance = PromptEnhance::from_resolved(request)?;
    #[cfg(target_os = "macos")]
    let load_quant = mlx_load_quant_for_resolved_artifact(engine_id, quant);
    #[cfg(not(target_os = "macos"))]
    let load_quant = quant;
    let mut spec = load_spec(weights_dir.clone(), load_quant, adapters, None);
    if engine_id != "flux2_dev_edit" {
        // macOS: the MLX provider crate maps the catalog model onto this route (`product_load`),
        // refusing a model the route does not serve rather than recording it as resolved.
        #[cfg(target_os = "macos")]
        let resolved_route =
            crate::inference_runtime::mlx::converters::flux2::product_load::resolved_route(
                engine_id,
                &request.model,
            )
            .map_err(|error| {
                crate::classify_engine_error("FLUX.2 edit resolved route", error.into())
            })?;
        #[cfg(not(target_os = "macos"))]
        let resolved_route = request.model.as_str();
        spec = spec.with_resolved_route(resolved_route);
        if let Some(pid) = pid_weights {
            spec = spec.with_pid(pid.checkpoint, pid.gemma);
        }
        spec =
            attach_required_components(spec, engine_id, &request.model_manifest_entry, settings)?;
        spec = attach_selected_decoder(spec, engine_id, request, settings)?;
    }
    let unattached_spec = spec;
    let attached_spec =
        attach_manifest_text_encoder(unattached_spec, engine_id, request, settings)?;
    let mut spec = attached_spec.into_load_spec();
    let resolved_tier =
        resolved_mlx_artifact_tier_for_model(&request.model, &weights_dir, quant_bits);
    let route_mode = crate::memory_route_registry::MemoryRouteMode::from_request(&request.mode)
        .ok_or_else(|| WorkerError::InvalidPayload("unsupported FLUX.2 edit mode".to_owned()))?;
    // Pose rendering replaces the public reference set with the exact provider conditioning pair
    // `[skeleton, primary reference]`. Bind declaration, fit, and request scope to that concrete
    // pair rather than the number of user references that happened to select the pose lane.
    let provider_reference_count =
        flux2_edit_conditioning_reference_count(references.len(), pose_inputs.is_some());
    let declaration_context = crate::memory_route_registry::MemoryRouteRequestContext {
        mode: route_mode,
        reference_count: provider_reference_count,
        use_pid,
        has_phases: false,
    };
    // sc-20799: `flux2_dev_edit` is a declared MLX route exactly like its Klein siblings — the
    // registry carries its own rule (FLUX2_DEV_EDIT_MODES / PLAIN / bf16-q4-q8) and the manifest
    // carries its request-context rows. Gating this whole block on the engine id meant the dev edit
    // lane never reached request-scoped evaluation at all, so a single-reference dev edit — which
    // the provider's calibrated ≥2-reference contract does not cover — ran with NO admission.
    let pre_policy_spec = spec.clone();
    spec = crate::memory_route_registry::evaluate_declared_mlx_load_shape_for_request(
        engine_id,
        resolved_tier,
        Some(route_mode),
        &request.model_manifest_entry,
        spec,
        declaration_context,
    );
    spec = crate::memory_route_registry::apply_declared_mlx_load_policy_for_request(
        engine_id,
        resolved_tier,
        Some(route_mode),
        &request.model_manifest_entry,
        spec,
        declaration_context,
    );
    if let Some(warning) = crate::memory_route_registry::mlx_load_shape_declaration_warning(&spec) {
        tracing::warn!(
            event = "mlx_load_shape_declaration_warning",
            provider = engine_id,
            ?warning,
            "provider refused deferred materialization; retaining the safe eager FLUX.2 edit load path"
        );
    }
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
        engine_id,
        &request.model,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    )
    .with_resolved_artifact_tier(resolved_tier)?;
    let provider_overlay = crate::mlx_fit_gate::provider_overlay_for_load_spec(
        engine_id,
        &spec,
        (adapter_count > 0).then(|| format!("adapters:{adapter_count}")),
    );
    let memory_inputs = crate::mlx_fit_gate::MlxRequestInputs {
        native_batch: 1,
        conditioning_windows: None,
        width,
        height,
        count: 1,
        // The dev edit provider's behavior identity is the EDIT route whatever public Studio mode
        // selected it (`character_image`, `style_variations`, `image_to_image`, `edit_image`), and
        // its calibration corpus is keyed under that identity. `mlx_fit_gate::provider_request_mode`
        // has arms for the Klein edit variants but none for `flux2_dev_edit`, so the public mode
        // would otherwise leak into the evidence key as `image_to_image`. Klein keeps the public
        // coordinate it was calibrated under.
        mode: if engine_id == "flux2_dev_edit" {
            "edit_image".to_owned()
        } else {
            request.mode.clone()
        },
        overlay: provider_overlay,
        has_reference: true,
        reference_count: provider_reference_count,
        use_pid,
        has_phases: false,
        negative_branch: false,
        prefix_kv_cache_eligible: false,
        reference_resources: None,
        pag_workspace_bytes: crate::execution_planner::pag_workspace_bytes(
            width,
            height,
            1,
            steps,
            model.descriptor.capabilities.pag.as_ref(),
            sampling.features.pag.as_ref(),
        ),
    };
    let (spec, memory_plan) = release_declared_sequential_for_request(
        engine_id,
        &request.model,
        &pre_policy_spec,
        spec,
        memory_plan,
        &memory_inputs,
        |spec| {
            crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
                engine_id,
                &request.model,
                spec,
                Some(&request.model_manifest_entry),
                None,
            )
            .with_resolved_artifact_tier(resolved_tier)
        },
    )
    .await?;
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    let tier_label = memory_plan.tier_label();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "mlx",
        tier_label,
        width,
        height,
        1,
        memory_inputs.reference_count,
        overlay_bytes,
        &memory_inputs.mode,
        exact_replay_pin.is_some(),
    );
    let run_warning_runtime = tokio::runtime::Handle::current();
    let run_warning_api = api.clone();
    let run_warning_settings = settings.clone();
    let run_warning_job_id = job.id.clone();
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
            // Build the per-job identity-likeness scorer ONCE here (on the generator-worker thread
            // where the `!Send` face stack is allowed), embedding the source identity face a single
            // time and reusing it across every angle / pose (sc-4409/sc-4410 caching AC). `None` ⇒ not
            // a character set, or non-fatal construction failure ⇒ scores omitted; the set still renders.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some(source)) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let mut request_cache_state = cache_state;
            // sc-18317: one warm hit is one decision, but this lane evaluates the request once per
            // item. Hand the real proposal to the first evaluation and an inert one to the rest.
            let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
            drive_gen_items_scored_reported(
                tx,
                seeds.into_iter().zip(prompts),
                move |index, (seed, prompt), preview, prompt_enhancement, on_progress| {
                    // Pose tier: pair this pose's DWPose whole-body skeleton (body + hands
                    // 21x2 + face 68 when the pose carries them — sc-6702) with the reference
                    // as a `[skeleton, reference]` multi-image set; else the plain reference
                    // set. A real-weight A/B confirmed the hand/gesture detail transfers
                    // (wave → open palm vs fist; point → raised finger vs loose hand) with
                    // identity intact; body-only poses render identically to the old path
                    // (draw_wholebody with no hands/face == draw_bodypose).
                    let conditioning = match &pose_inputs {
                        Some(poses) => {
                            let pose = &poses[index];
                            let skeleton = crate::openpose_skeleton::draw_wholebody(
                                width,
                                height,
                                &pose.keypoints,
                                pose.hands.as_deref(),
                                pose.face.as_deref(),
                                stickwidth,
                            );
                            vec![Conditioning::MultiReference {
                                images: vec![
                                    Image {
                                        width,
                                        height,
                                        pixels: skeleton.into_raw(),
                                    },
                                    references[0].clone(),
                                ],
                            }]
                        }
                        None => build_edit_conditioning(&references),
                    };
                    // sc-20799: every FLUX.2 edit engine — Klein AND dev — is evaluated here now, so
                    // there is no "route has no request-scoped memory" arm left to settle: the real
                    // proposal reaches the first item and an inert one every later item.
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
                    let (out_w, out_h, pixels, reports) = flux2_edit_generate_one(
                        generator,
                        &sampling,
                        use_provider_memory_safety,
                        use_pid,
                        Some(&memory_evaluation),
                        total_unified_memory_gb,
                        quant,
                        &prompt,
                        width,
                        height,
                        seed,
                        steps,
                        guidance,
                        image_guidance,
                        conditioning,
                        &enhance,
                        prompt_enhancement.for_prompt(&prompt),
                        preview,
                        &cancel,
                        on_progress,
                    )?;
                    let mut facts = crate::JsonObject::new();
                    super::lane_controls::record_pag_execution_report(
                        &mut facts,
                        reports.pag.as_ref(),
                    );
                    super::lane_controls::record_step_cache_execution_report(
                        &mut facts,
                        reports.step_cache.as_ref(),
                    );
                    if !facts.is_empty() {
                        prompt_enhancement.send_image_facts(facts);
                    }
                    // Score this finished image against the cached source embedding (sc-4409 angles /
                    // sc-4410 poses / sc-4411 plain With-Character). The Image build + pixel clone is paid
                    // ONLY when a scorer exists (a character_image generation) — a plain `edit_image` job
                    // has no scorer, so this is a no-op with no clone. Profile / up / down / full-body →
                    // honest detected:false N/A; `None` scorer ⇒ field omitted.
                    let face_likeness = scorer
                        .as_ref()
                        .map(|scorer| {
                            crate::face_likeness::score_generated_image(
                                Some(scorer),
                                &Image {
                                    width: out_w,
                                    height: out_h,
                                    pixels: pixels.clone(),
                                },
                                likeness_source_ref.as_deref(),
                            )
                        })
                        .transpose()?
                        .flatten();
                    Ok(Some((seed, out_w, out_h, pixels, face_likeness)))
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

// ---------------------------------------------------------------------------
// FLUX.2-dev strict-pose Fun-Controlnet-Union (macOS, sc-6055 / engine sc-2292):
// the `flux2_dev_control` registry generator — a VACE ControlNet on the dev base.
// One image per library pose, each conditioned on a DWPose skeleton fed to the
// `alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union` branch (TRUE pose lock, not the
// best-effort `[skeleton, reference]` tier above). This is the MLX strict-pose implementation;
// Candle/CUDA owns the corresponding off-Mac `Flux2Control` lane. Mirrors the Z-Image MLX control
// path (`generate_zimage_control_stream`).
// ---------------------------------------------------------------------------

/// The engine registry id for the FLUX.2-dev Fun-Controlnet-Union variant (sc-2292).
pub(super) const FLUX2_DEV_CONTROL_ENGINE_ID: &str = "flux2_dev_control";
/// Default Fun-Controlnet-Union control-weights filename — the `-2602` CFG-distilled variant (the
/// recommended one — the previous version lost CFG distillation after control training). The default
/// *repo* is the shared strict-control table (single source of truth — `STRICT_CONTROL_ENGINES`).
pub(super) const FLUX2_CONTROL_FILE: &str = "FLUX.2-dev-Fun-Controlnet-Union-2602.safetensors";
/// Pinned revision for the default `alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union` control-weights repo
/// (sc-9879, F-077 follow-up). Fetching the mutable `main` branch means a re-push (or a compromised token)
/// could silently swap the ControlNet checkpoint we load; pin the exact commit for defense-in-depth
/// (mirrors sc-8879/sc-9682). Registered overlays carry their own catalog-authorized immutable
/// revision. HF's tree API still reports the file's `lfs.oid`, which `ensure_hf_cached_file` verifies
/// the downloaded content against.
#[cfg(test)]
pub(super) const FLUX2_CONTROL_REVISION: &str = "b3dcd7836a0e926248dac3ccba8fc0853495764b";
/// The asset `adapter` id recorded on FLUX.2-dev strict-pose assets (the dev base MLX label).
const FLUX2_CONTROL_ADAPTER_LABEL: &str = "mlx_flux2";

/// True when this is a FLUX.2-dev strict-pose job (`flux2_dev` + ≥1 pose, not edit mode) whose base
/// weights resolve — routed to the Fun-Controlnet-Union control path rather than the best-effort edit
/// pose tier or plain txt2img. Gated to `flux2_dev` (klein has no control checkpoint). Control-weights
/// presence is NOT part of the gate: they are fetched on first use in the stream (a missing checkpoint
/// downloads, then errors loudly only on a real failure — never silently drops the poses).
pub(super) fn flux2_dev_control_available(request: &ImageRequest, settings: &Settings) -> bool {
    flux2_dev_control_available_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn flux2_dev_control_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    flux2_dev_control_available_with_pose_count(execution, settings, execution.pose_source_count())
}

fn flux2_dev_control_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    mlx_flux_strict_control_engine_id(&request.model) == Some(FLUX2_DEV_CONTROL_ENGINE_ID)
        && request.mode != "edit_image"
        && pose_count > 0
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

/// The (repo, filename) of the FLUX.2-dev control weights — `advanced.controlWeights.{repo,filename}`
/// overrides, else the `-2602` Fun-Controlnet-Union default (parity with the Z-Image resolver).
/// The payload filename must be a plain component (sc-8821 / F-019).
pub(super) fn flux2_control_repo_file(request: &ImageRequest) -> WorkerResult<(String, String)> {
    let cw = super::strict_control::resolved_control_weights(request);
    let pick = |key: &str, default: &str| {
        cw.and_then(|fields| match key {
            "repo" => fields.repo.valid_trimmed(),
            "filename" => fields.filename.valid_trimmed(),
            _ => None,
        })
        .unwrap_or(default)
        .to_owned()
    };
    let repo = pick(
        "repo",
        strict_control_default_repo(FLUX2_DEV_CONTROL_ENGINE_ID),
    );
    let file = safe_weight_filename(
        &pick("filename", FLUX2_CONTROL_FILE),
        "advanced.controlWeights.filename",
    )?;
    trusted_control_weight_revision(request, FLUX2_DEV_CONTROL_ENGINE_ID, &repo, &file)?;
    Ok((
        // Default repo from the shared strict-control table (single source of truth); the file stays
        // engine-specific.
        repo, file,
    ))
}

/// Resolve the Fun-Controlnet-Union checkpoint the engine loads, downloading on first use. Order: an
/// env-pinned file (`SCENEWORKS_CONTROLNET_FLUX2`) → a whole-repo HF cache snapshot → download into the
/// app cache. Mirrors the candle `ensure_zimage_control_weights` / `ensure_kolors_control_weights`. The
/// 8.2 GB control checkpoint is lazy-fetched only on the first pose job (vs bloating the base download).
async fn ensure_flux2_control_weights(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &ImageRequest,
) -> WorkerResult<PathBuf> {
    if request.portable_aux.has_paths() {
        return request
            .portable_aux
            .path("strict_control")
            .map(std::path::Path::to_path_buf)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "portable strict control source is not bound".to_owned(),
                )
            });
    }
    let (repo, file) = flux2_control_repo_file(request)?;
    if let Ok(p) = std::env::var("SCENEWORKS_CONTROLNET_FLUX2") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let revision =
        trusted_control_weight_revision(request, FLUX2_DEV_CONTROL_ENGINE_ID, &repo, &file)?;
    if let Some(snapshot) =
        crate::model_jobs::huggingface_pinned_snapshot_dir(&settings.data_dir, &repo, &revision)
    {
        let f = snapshot.join(&file);
        if f.is_file() {
            return Ok(f);
        }
    }
    let client = crate::downloads::streaming_download_client();
    let context = crate::downloads::DownloadContext {
        api,
        client: &client,
        settings,
        job_id: &job.id,
        cancel_message:
            "FLUX.2-dev strict-pose generation canceled while fetching control weights.",
        fresh_download: false,
    };
    let dst = settings
        .data_dir
        .join("cache")
        .join("controlnet-flux2")
        .join(&file);
    // Pin the exact commit for the default table control repo so `main` moving under us can't swap the
    // ControlNet checkpoint (sc-9879). Registered overlays carry their own immutable pin.
    crate::downloads::ensure_hf_cached_file(&context, &repo, &revision, &file, &dst).await
}

/// Pose ControlNet lock strength for FLUX.2-dev: `advanced.controlScale` (default 0.75, clamp [0,2]).
/// The Fun-Controlnet-Union README recommends 0.65–0.80 for the dev branch, so the default sits at the
/// mid-point (Z-Image's strict-pose default is 0.9; the dev branch over-locks above ~0.8).
pub(super) fn flux2_control_scale(request: &ImageRequest) -> f32 {
    super::sampling::resolved_f32_clamped(request, "controlScale", 0.75, 0.0..=2.0)
}

/// Generate one FLUX.2-dev strict-pose image: the pre-built `conditioning` (the required `Control` plus an
/// optional identity `Reference`, assembled by the shared [`build_control_conditioning`] driver) drives the
/// Fun-Controlnet-Union branch. dev is guidance-distilled (embedded scalar) — `guidance` rides the
/// transformer's guidance embedder (no true-CFG).
#[allow(clippy::too_many_arguments)]
pub(super) fn flux2_control_generate_one_scoped(
    generator: &dyn Generator,
    sampling: &GenerationRequest,
    memory_evaluation: Option<&crate::mlx_fit_gate::MlxRequestEvaluation>,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    conditioning: Vec<Conditioning>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(u32, u32, Vec<u8>, Flux2RenderReports)> {
    let mut request = GenerationRequest {
        prompt: prompt.to_owned(),
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance,
        conditioning,
        memory: memory_evaluation.map(|evaluation| evaluation.memory),
        step_cache: sampling.step_cache,
        preview,
        cancel: cancel.clone(),
        sampler: sampling.sampler.clone(),
        scheduler: sampling.scheduler.clone(),
        scheduler_shift: sampling.scheduler_shift,
        ..Default::default()
    };
    request.features.pag = sampling.features.pag.clone();
    // sc-20799: this lane used to call `generator.generate` directly — no request scope, no
    // provider safety decision, no admission of any kind. Route it through the shared scope like
    // every other admitted MLX control lane so the uncalibrated dev-control contract gets its
    // route/tier/budget decision before MLX's process-terminating allocation path is entered.
    let memory_context = memory_evaluation.map(|evaluation| &evaluation.context);
    let report = crate::memory_strategy::generate_with_scope_report(
        generator,
        &mut request,
        memory_context,
        on_progress,
    )
    .map_err(|error| match error {
        gen_core::Error::Unsupported(reason) if memory_context.is_some() => {
            WorkerError::InvalidPayload(reason)
        }
        error => crate::generation_error("FLUX.2-dev control generation failed", error),
    })?;
    let reports = Flux2RenderReports {
        pag: report.pag,
        step_cache: report.step_cache,
    };
    match report.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("FLUX.2-dev control generator produced no image".to_owned())
            })?;
            Ok((image.width, image.height, image.pixels, reports))
        }
        _ => Err(WorkerError::Engine(
            "FLUX.2-dev control generator returned non-image output".to_owned(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn flux2_control_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: Option<f32>,
    control_scale: f32,
    pose_count: usize,
) -> JsonObject {
    super::tier_resolver::control_raw_settings(
        request,
        repo,
        steps,
        control_scale,
        pose_count,
        super::tier_resolver::ControlBackend::Mlx(quant_bits),
        guidance,
        Some(FLUX2_DEV_CONTROL_ENGINE_ID),
    )
}

// sc-8946 (F-144): the FLUX.2-dev identity gate (`flux2_identity_strength`) and its init resolver
// (`resolve_identity_init`) were line-for-line copies of the Z-Image pair. Both now share the
// single [`identity_strength`] / [`resolve_identity_init`] in base.rs — the FLUX.2-dev control stream
// calls those directly.

/// Build the FLUX.2-dev control LoadSpec: the base dev snapshot + the Fun-Controlnet-Union overlay
/// (+ quant + adapters). The dev base loads manifest-aware (a pre-quantized Q4 snapshot loads packed);
/// the bf16 control overlay loads dense and quantizes in place under `with_quant`.
fn flux2_control_spec(
    weights_dir: PathBuf,
    control_weights: PathBuf,
    quant: Option<Quant>,
    adapters: Vec<AdapterSpec>,
) -> LoadSpec {
    let mut spec = LoadSpec::new(WeightsSource::Dir(weights_dir))
        .with_control(WeightsSource::File(control_weights));
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    if !adapters.is_empty() {
        spec = spec.with_adapters(adapters);
    }
    spec
}

#[cfg(all(target_os = "macos", test))]
pub(super) fn flux2_control_load(
    weights_dir: PathBuf,
    control_weights: PathBuf,
    quant: Option<Quant>,
    adapters: Vec<AdapterSpec>,
) -> WorkerResult<Box<dyn Generator>> {
    let spec = flux2_control_spec(weights_dir, control_weights, quant, adapters);
    load_control_engine(FLUX2_DEV_CONTROL_ENGINE_ID, &spec)
}

/// Real FLUX.2-dev strict-pose generation: one image per pose, each conditioned on a DWPose skeleton
/// locked by the Fun-Controlnet-Union branch (sc-6055; engine sc-2292). Mirrors
/// [`generate_zimage_control_stream`] — the control checkpoint is fetched on first use, then the dev
/// control engine loads once on the blocking thread and renders one image per pose (shared seed so
/// only the pose changes across the set). dev keeps its embedded guidance (no CFG).
pub(super) async fn generate_flux2_dev_control_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    execution: &super::conditioning::ResolvedImageExecution,
    target: ImageOutputTarget<'_>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let ImageOutputTarget {
        project_path,
        backend,
    } = target;
    let request = &plan.request;
    request
        .reject_chained_denoise_passes("FLUX.2-dev strict-control")
        .map_err(WorkerError::InvalidPayload)?;
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let _ = super::sampling::resolve_bespoke_step_cache(request)?;
    let sampling = super::sampling::explicit_sampling_request(request);
    // sc-20799: this lane wires no PiD decode path at all, so `advanced.usePid` was discarded here
    // with no diagnostic. Refuse it before any weights are fetched.
    refuse_pid_on_flux2_dev_route("FLUX.2-dev strict-control", request)?;
    // Optional identity img2img-init (opt-in, off by default — `referenceStrength`-gated), shared
    // across the pose set. `None` → the pose-only tier (the validated sc-2292 default).
    let identity_init = resolve_identity_init(request, settings, project_path)?;

    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("FLUX.2-dev weights not found".to_owned()))?;
    let control_weights = ensure_flux2_control_weights(api, settings, job, request).await?;
    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    let model = mlx_model("flux2_dev")
        .ok_or_else(|| WorkerError::InvalidPayload("flux2_dev model row missing".to_owned()))?;
    let steps = resolve_steps(request, &model);
    let guidance = resolve_guidance(request, &model);
    let control_scale = flux2_control_scale(request);
    let adapters = resolve_adapters(request, settings)?;
    let repo = model_repo(request, &model);
    // Shared strict-control driver: validate the requested ControlKind against the engine's
    // supported_kinds (flux2_dev_control = {Pose, Canny, Depth}) + resolve an optional user-supplied
    // control-map passthrough. The current (pose-only) job sets no `controlMode`, so `kind == Pose` and the
    // skeleton preprocessor runs exactly as before.
    let control_kind = requested_control_kind(request)?;
    validate_control_kind(FLUX2_DEV_CONTROL_ENGINE_ID, &control_kind)?;
    let user_control = resolve_user_control_map(request, settings, project_path)?;
    // sc-8248 source threading: for canny/depth WITHOUT a user-supplied control map, the control map is
    // auto-derived from the input image (canny edges / Depth-Anything-V2). The pose tier never needs a
    // source (the skeleton is synthetic).
    let control_source = resolve_control_source(request, settings, project_path)?;
    // Auto depth-estimator weights: provisioned only when this is a depth job WITHOUT a user-supplied
    // depth map (the passthrough short-circuits estimation). Shared across the set; fetched once on the
    // first depth job (sc-8242).
    let depth_weights_dir = if control_kind == ControlKind::Depth && user_control.is_none() {
        Some(ensure_depth_estimator_dir(api, settings, job, &request.portable_aux).await?)
    } else {
        None
    };
    let poses = execution.poses().to_vec();
    let count = poses.len();
    let raw_settings = flux2_control_raw_settings(
        request,
        &repo,
        steps,
        quant_bits,
        guidance,
        control_scale,
        count,
    );
    // Strict pose shares one seed across the set so noise-derived attributes (hair, wardrobe,
    // lighting) stay constant while only the pose changes (Z-Image parity).
    let seed = resolve_seed(request, 0);

    // Identity-likeness scoring (epic 4406, sc-4410): a FLUX.2-dev strict-control pose set is a
    // Character-Studio pose-library job; when it carries a character identity `referenceAssetId`, score
    // every finished pose against that source identity face through the SHARED seam. Source decode +
    // face-stack staging are non-fatal (missing reference / failure → no scorer → scores omitted, the
    // set still renders). The `!Send` scorer is built ONCE in the closure (source embedded once, reused
    // across all poses).
    let likeness_source = resolve_control_identity_source(request, settings, project_path);
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        likeness_source.is_some(),
        "pose-set face-stack staging failed; likeness scores omitted",
    )
    .await;

    let prompt = request.prompt.clone();
    let (width, height) = (request.width, request.height);
    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    let adapter_count = adapters.len();
    let resolved_tier = resolved_mlx_artifact_tier_for_model("flux2_dev", &weights_dir, quant_bits);
    let attached_spec = attach_manifest_text_encoder(
        flux2_control_spec(weights_dir, control_weights, quant, adapters),
        FLUX2_DEV_CONTROL_ENGINE_ID,
        request,
        settings,
    )?;
    let mut spec = attached_spec.into_load_spec();
    // sc-20799 request-scoped admission, mirroring the FLUX.1-dev strict-control lane.
    //
    // The declared route coordinate is `TextToImage` with exactly ONE reference — NOT the public
    // Studio mode this pose job arrived under. That is the registry's own declaration
    // (`flux2_dev_control` carries `modes: TEXT_ONLY`, `load_profiles: SINGLE_CONTROL`, and
    // `expected_provider_mode` maps it to `text_to_image` at `reference_count == 1`) and it matches
    // the provider gate at the pinned engine revision: `dev_control_safety_check` requires
    // `mode == TextToImage`, `has_reference`, `reference_count == 1`, `overlay == Some("control")`,
    // no PiD, no phases, and the explicit EMPTY calibration handshake (the control route has no
    // calibration evidence at all). The single "reference" is the control map itself.
    const CONTROL_ROUTE_MODE: crate::memory_route_registry::MemoryRouteMode =
        crate::memory_route_registry::MemoryRouteMode::TextToImage;
    let route_context = crate::memory_route_registry::MemoryRouteRequestContext {
        mode: CONTROL_ROUTE_MODE,
        reference_count: 1,
        use_pid: false,
        has_phases: false,
    };
    let pre_policy_spec = spec.clone();
    spec = crate::memory_route_registry::evaluate_declared_mlx_load_shape_for_request(
        FLUX2_DEV_CONTROL_ENGINE_ID,
        resolved_tier,
        Some(CONTROL_ROUTE_MODE),
        &request.model_manifest_entry,
        spec,
        route_context,
    );
    spec = crate::memory_route_registry::apply_declared_mlx_load_policy_for_request(
        FLUX2_DEV_CONTROL_ENGINE_ID,
        resolved_tier,
        Some(CONTROL_ROUTE_MODE),
        &request.model_manifest_entry,
        spec,
        route_context,
    );
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
        FLUX2_DEV_CONTROL_ENGINE_ID,
        &request.model,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    );
    let memory_plan = match resolved_tier {
        Some(tier) => memory_plan.with_resolved_artifact_tier(Some(tier))?,
        None => memory_plan,
    };
    let memory_inputs = crate::mlx_fit_gate::MlxRequestInputs {
        native_batch: 1,
        conditioning_windows: None,
        width,
        height,
        count: 1,
        // See CONTROL_ROUTE_MODE: `mlx_fit_gate::provider_request_mode` has no `flux2_dev_control`
        // arm, so the public pose-job mode would otherwise reach the provider as `ImageToImage` or
        // `CharacterImage` and the control route gate would refuse every render.
        mode: "text_to_image".to_owned(),
        // `provider_overlay_for_load_spec` passes the public overlay through for this provider (it
        // rewrites only the Krea / FLUX.1 / FLUX.2-Klein families), so this is the exact
        // `DEV_CONTROL_OVERLAY` identity the provider gate compares against.
        overlay: crate::mlx_fit_gate::provider_overlay_for_load_spec(
            FLUX2_DEV_CONTROL_ENGINE_ID,
            &spec,
            Some("control".to_owned()),
        ),
        has_reference: true,
        reference_count: 1,
        use_pid: false,
        has_phases: false,
        negative_branch: false,
        prefix_kv_cache_eligible: false,
        reference_resources: None,
        pag_workspace_bytes: crate::execution_planner::pag_workspace_bytes(
            width,
            height,
            1,
            steps,
            model.descriptor.capabilities.pag.as_ref(),
            sampling.features.pag.as_ref(),
        ),
    };
    let (spec, memory_plan) = release_declared_sequential_for_request(
        FLUX2_DEV_CONTROL_ENGINE_ID,
        &request.model,
        &pre_policy_spec,
        spec,
        memory_plan,
        &memory_inputs,
        |spec| {
            let plan = crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
                FLUX2_DEV_CONTROL_ENGINE_ID,
                &request.model,
                spec,
                Some(&request.model_manifest_entry),
                None,
            );
            match resolved_tier {
                Some(tier) => plan.with_resolved_artifact_tier(Some(tier)),
                None => Ok(plan),
            }
        },
    )
    .await?;
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    let tier_label = memory_plan.tier_label();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "mlx",
        tier_label,
        width,
        height,
        1,
        1,
        overlay_bytes,
        &memory_inputs.mode,
        exact_replay_pin.is_some(),
    );
    let run_warning_runtime = tokio::runtime::Handle::current();
    let run_warning_api = api.clone();
    let run_warning_settings = settings.clone();
    let run_warning_job_id = job.id.clone();
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state(
        job.id.clone(),
        FLUX2_DEV_CONTROL_ENGINE_ID,
        adapter_count,
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone()),
        "FLUX.2-dev control load failed".to_owned(),
        move |generator,
              initial_cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              tx,
              cancel| {
            let identity_init = identity_init.as_ref();
            let user_control = user_control.as_ref();
            let control_source = control_source.as_ref();
            let depth_weights_dir = depth_weights_dir.as_deref();
            // Per-job identity-likeness scorer built ONCE; source embedded once, reused across every
            // pose (sc-4410). `None` ⇒ no identity reference / non-fatal construction failure.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());
            let mut cache_state = initial_cache_state;
            // sc-18317: ONE warm hit is ONE decision, but this lane evaluates the request once per
            // pose. The real proposal reaches the first evaluation, an inert one the rest.
            let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
            let report_tx = tx.clone();
            drive_gen_items_scored(tx, poses, move |index, pose, preview, on_progress| {
                let control = preprocess_control_entry(
                    &control_kind,
                    user_control,
                    Some(&pose),
                    control_source,
                    width,
                    height,
                    stickwidth,
                    depth_weights_dir,
                )?;
                let conditioning = build_control_conditioning(
                    control,
                    control_kind.clone(),
                    control_scale,
                    identity_init,
                );
                let memory_evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                    generator,
                    &memory_plan,
                    &memory_inputs,
                    cache_state,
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
                cache_state = gen_core::MemoryCacheState::Warm;
                let _request_memory_limit = memory_evaluation
                    .process_limit_bytes
                    .and_then(crate::generator_cache::apply_request_gpu_memory_limit);
                let (out_w, out_h, pixels, reports) = flux2_control_generate_one_scoped(
                    generator,
                    &sampling,
                    Some(&memory_evaluation),
                    &prompt,
                    width,
                    height,
                    seed,
                    steps,
                    guidance,
                    conditioning,
                    preview,
                    &cancel,
                    on_progress,
                )?;
                let mut facts = crate::JsonObject::new();
                super::lane_controls::record_pag_execution_report(&mut facts, reports.pag.as_ref());
                super::lane_controls::record_step_cache_execution_report(
                    &mut facts,
                    reports.step_cache.as_ref(),
                );
                if !facts.is_empty() {
                    let _ = report_tx
                        .blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                }
                // Score this finished pose against the cached source embedding (sc-4410). The strict-
                // control lane produces the FINAL image directly (no face-restore pass), so this scores
                // what the user sees. Clone paid ONLY when a scorer exists; a full-body / turned pose
                // with no reliable frontal face → honest detected:false N/A.
                let face_likeness = scorer
                    .as_ref()
                    .map(|scorer| {
                        crate::face_likeness::score_generated_image(
                            Some(scorer),
                            &Image {
                                width: out_w,
                                height: out_h,
                                pixels: pixels.clone(),
                            },
                            likeness_source_ref.as_deref(),
                        )
                    })
                    .transpose()?
                    .flatten();
                Ok(Some((seed, out_w, out_h, pixels, face_likeness)))
            })
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        FLUX2_CONTROL_ADAPTER_LABEL,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

#[cfg(all(target_os = "macos", test))]
mod flux2_dev_admission_tests {
    use super::*;
    use serde_json::json;

    fn advanced_request(advanced: Value) -> ImageRequest {
        let value = json!({ "model": "flux2_dev", "advanced": advanced });
        let authored = value.as_object().unwrap();
        let mut effective = authored.clone();
        if let Some("true") = effective
            .get("advanced")
            .and_then(|value| value.get("usePid"))
            .and_then(Value::as_str)
        {
            effective
                .get_mut("advanced")
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("usePid".to_owned(), Value::Bool(true));
        }
        ImageRequest::from_resolved(authored, &effective).unwrap()
    }

    /// The exact edit contract shape the pinned engine builds
    /// (`mlx_gen_flux2::memory_strategy::build_contract_for_spec`): a calibrated identity bound to
    /// the eager load. Only the calibration handshake matters to the helper under test.
    fn dev_edit_contract() -> gen_core::MemoryProviderContract {
        let mut contract = gen_core::MemoryProviderContract::compatibility_default(
            "flux2_dev_edit",
            gen_core::MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: false,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        contract.load_shape = gen_core::LoadShape::EagerMaterialization;
        contract.calibration = Some(gen_core::MemoryCalibrationIdentity::new(
            "sc-16593-flux2-dev-edit-evidence-v2",
            gen_core::LoadShape::EagerMaterialization,
        ));
        contract
    }

    /// The body of one `fn` in this file, by its declaration prefix. Used by the routing assertions
    /// below: the edit/control streams are `async fn`s that load real MLX weights, so their WIRING
    /// is what can be asserted without a GPU, not their behavior.
    fn function_body(source: &'static str, declaration: &str) -> &'static str {
        let start = source
            .find(declaration)
            .unwrap_or_else(|| panic!("flux2.rs no longer declares {declaration}"));
        let body = &source[start..];
        let open = body.find('{').expect("function has no body");
        let mut depth = 0_usize;
        for (offset, byte) in body.bytes().enumerate().skip(open) {
            match byte {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &body[..=offset];
                    }
                }
                _ => {}
            }
        }
        panic!("unbalanced body for {declaration}");
    }

    #[test]
    fn the_calibrated_provider_owns_multi_reference_and_the_declared_path_owns_single_reference() {
        // `flux2_dev_edit`, >= 2 references: the provider's calibrated contract decides. Its route
        // gate at the pinned engine rev accepts only this range.
        assert_eq!(
            flux2_edit_memory_authority(true, 2),
            Flux2EditMemoryAuthority::ProviderCalibrated
        );
        assert_eq!(
            flux2_edit_memory_authority(true, MAX_KLEIN_EDIT_REFERENCES),
            Flux2EditMemoryAuthority::ProviderCalibrated
        );
        // `flux2_dev_edit`, one reference: BELOW the calibrated floor. The declared request-scoped
        // path admits it, and the provider is handed no context it would refuse. This is the arm
        // that used to be "no evaluation and no context at all".
        assert_eq!(
            flux2_edit_memory_authority(true, 1),
            Flux2EditMemoryAuthority::RequestScopedAdmissionOnly
        );
        assert_eq!(
            flux2_edit_memory_authority(true, 0),
            Flux2EditMemoryAuthority::RequestScopedAdmissionOnly
        );
        // Klein edit variants have no provider-owned branch; the declared context reaches them.
        for references in 1..=MAX_KLEIN_EDIT_REFERENCES {
            assert_eq!(
                flux2_edit_memory_authority(false, references),
                Flux2EditMemoryAuthority::RequestScoped,
                "klein edit with {references} reference(s) must use the declared context"
            );
        }
    }

    #[test]
    fn the_provider_calibrated_context_covers_only_the_multi_reference_edit_route() {
        let contract = dev_edit_contract();
        // One reference is outside the calibrated contract, so the helper declines — and because it
        // declines, `flux2_edit_memory_authority` must NOT report `ProviderCalibrated` there (the
        // assertion above), or the request would run with no admission at all.
        assert!(flux2_dev_edit_memory_context(
            &contract,
            Some(gen_core::Quant::Q4),
            1,
            1024,
            1024,
            Some(128.0),
        )
        .unwrap()
        .is_none());
        let context = flux2_dev_edit_memory_context(
            &contract,
            Some(gen_core::Quant::Q4),
            2,
            1024,
            1024,
            Some(128.0),
        )
        .unwrap()
        .expect("two references are inside the calibrated contract");
        // The exact facts `mlx_gen_flux2::memory_strategy::safety_check` gates on.
        assert_eq!(context.mode, gen_core::MemoryMode::Edit);
        assert!(context.has_reference);
        assert_eq!(context.geometry.reference_count, 2);
        assert!(!context.use_pid);
        assert_eq!(context.overlay, None);
        assert_eq!(
            context.calibration_fingerprint,
            "sc-16593-flux2-dev-edit-evidence-v2"
        );
    }

    /// A distinguishable declared-path evaluation. Only the fields the assertions read are
    /// meaningful; `evidence_revision` is the marker that tells the two contexts apart.
    fn declared_evaluation(
        context: gen_core::MemoryRunContext,
    ) -> crate::mlx_fit_gate::MlxRequestEvaluation {
        let admitted_peak_bytes = context.predicted_peak_bytes;
        crate::mlx_fit_gate::MlxRequestEvaluation {
            memory: gen_core::GenerationMemory::default(),
            context,
            admitted_peak_bytes,
            decode_quality_decisions: Vec::new(),
            process_limit_bytes: None,
            prefix_kv_cache: None,
            equivalent_candidates: Vec::new(),
        }
    }

    #[test]
    fn the_context_handed_to_the_provider_follows_the_authority_not_the_call_order() {
        let contract = dev_edit_contract();
        let provider_context = flux2_dev_edit_memory_context(
            &contract,
            Some(gen_core::Quant::Q4),
            2,
            1024,
            1024,
            Some(128.0),
        )
        .unwrap()
        .expect("calibrated context");
        let mut declared_context = provider_context.clone();
        declared_context.evidence_revision = "declared-request-scope".to_owned();
        let evaluation = declared_evaluation(declared_context);

        // Multi-reference: the calibrated provider context wins even though a declared evaluation
        // now exists for this lane. The old `evaluation.or(provider)` ordering returned the wrong
        // one here the moment the dev edit lane started producing evaluations.
        assert_eq!(
            flux2_edit_memory_run_context(
                Flux2EditMemoryAuthority::ProviderCalibrated,
                Some(&evaluation),
                Some(&provider_context),
            )
            .map(|context| context.evidence_revision.as_str()),
            Some("provider-owned-flux2-dev-edit-fit")
        );
        // Klein: the declared context is the only one there is, and it reaches the provider.
        assert_eq!(
            flux2_edit_memory_run_context(
                Flux2EditMemoryAuthority::RequestScoped,
                Some(&evaluation),
                None,
            )
            .map(|context| context.evidence_revision.as_str()),
            Some("declared-request-scope")
        );
        // Single-reference dev edit: admitted by `evaluate_request`, but NO context is offered —
        // `mlx_gen_flux2::memory_strategy::safety_check` refuses `reference_count < 2` outright, so
        // handing it the declared context would turn every single-reference dev edit into an error.
        assert!(flux2_edit_memory_run_context(
            Flux2EditMemoryAuthority::RequestScopedAdmissionOnly,
            Some(&evaluation),
            None,
        )
        .is_none());
    }

    #[test]
    fn a_pid_opt_in_on_a_flux2_dev_route_is_refused_rather_than_dropped() {
        for advanced in [json!({ "usePid": true }), json!({ "usePid": "true" })] {
            let error =
                refuse_pid_on_flux2_dev_route("FLUX.2-dev edit", &advanced_request(advanced))
                    .expect_err("a PiD opt-in on a Dev route must not be silently ignored");
            assert!(
                matches!(error, WorkerError::InvalidPayload(_)),
                "expected a typed InvalidPayload refusal, got {error:?}"
            );
        }
        for advanced in [json!({}), json!({ "usePid": false })] {
            assert!(
                refuse_pid_on_flux2_dev_route("FLUX.2-dev edit", &advanced_request(advanced))
                    .is_ok()
            );
        }
    }

    #[test]
    fn the_dev_edit_lane_is_not_gated_out_of_request_scoped_evaluation() {
        let body = function_body(
            include_str!("flux2.rs"),
            "async fn generate_flux2_edit_stream(",
        );
        let declaration = body
            .find("evaluate_declared_mlx_load_shape_for_request(")
            .expect("the edit lane lost its declared load-shape evaluation");
        let evaluation = body
            .find("crate::mlx_fit_gate::evaluate_request_with_minimum(")
            .or_else(|| body.find("crate::mlx_fit_gate::evaluate_request("))
            .expect("the edit lane lost its request-scoped evaluation");
        assert!(declaration < evaluation);
        // The whole defect was `engine_id != "flux2_dev_edit"` guards wrapped around the declared
        // evaluation, the load-policy application, and the fit plan — three of them, which left the
        // Dev edit lane with no request-scoped evaluation at all. Exactly ONE such guard may remain
        // in this stream: the Klein-only route/PiD/component/decoder attachment on the LoadSpec.
        assert_eq!(
            body.matches("engine_id != \"flux2_dev_edit\"").count(),
            1,
            "the Dev edit engine is gated out of request-scoped admission again"
        );
        assert!(
            body[declaration..evaluation].contains("MlxRequestPlan::for_spec_and_manifest("),
            "the edit lane lost its unconditional MLX request plan"
        );
    }

    #[test]
    fn the_dev_control_lane_admits_its_request_before_generating() {
        let body = function_body(
            include_str!("flux2.rs"),
            "async fn generate_flux2_dev_control_stream(",
        );
        for marker in [
            "refuse_pid_on_flux2_dev_route(",
            "evaluate_declared_mlx_load_shape_for_request(",
            "apply_declared_mlx_load_policy_for_request(",
            "MlxRequestPlan::for_spec_and_manifest(",
            "start_cached_gen_stream_with_request_state(",
            "crate::mlx_fit_gate::evaluate_request_with_minimum(",
            "flux2_control_generate_one_scoped(",
            "Some(&memory_evaluation),",
        ] {
            assert!(
                body.contains(marker),
                "the FLUX.2-dev control lane lost {marker}"
            );
        }
        // The declared control coordinate the pinned `dev_control_safety_check` gates on: a
        // text-to-image route carrying exactly one control image under the `control` overlay.
        assert!(body.contains("mode: \"text_to_image\".to_owned(),"));
        assert!(body.contains("has_reference: true,"));
        assert!(body.contains("Some(\"control\".to_owned()),"));
        // BOTH request identities — the registry declaration context and the fit-gate inputs — must
        // name the single control map, and neither may be left behind when the other is edited.
        assert_eq!(
            body.matches("reference_count: 1,").count(),
            2,
            "the declared route context and the fit-gate inputs must both carry exactly one \
             control image (the pinned dev_control_safety_check refuses any other cardinality)"
        );
        assert_eq!(
            body.matches("reference_count:").count(),
            2,
            "an unexpected reference cardinality appeared on the control route"
        );
        assert!(
            !body.contains("start_cached_gen_stream(\n"),
            "the control lane must not fall back to the unadmitted stream starter"
        );
    }

    #[test]
    fn the_dev_control_render_goes_through_the_provider_request_scope() {
        let body = function_body(
            include_str!("flux2.rs"),
            "fn flux2_control_generate_one_scoped(",
        );
        assert!(
            body.contains("crate::memory_strategy::generate_with_scope_report(")
                || body.contains("crate::memory_strategy::generate_with_scope("),
            "the control render bypassed the provider memory-strategy scope again"
        );
        assert!(
            !body.contains("generator.generate("),
            "the control render still calls the generator directly, skipping its safety check"
        );
    }
}

// ---------------------------------------------------------------------------
// Qwen-Image strict-pose ControlNet (macOS, epic 3401 / sc-3575): the InstantX
// `Qwen-Image-ControlNet-Union` variant registered in mlx-gen as `qwen_image_control`.
// One image per library pose, shared seed, true CFG + character LoRA on the base Qwen model.
// ---------------------------------------------------------------------------
