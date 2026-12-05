use super::adapters::resolve_adapters;
use super::artifact_resolution::dense_tier_subdir;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::conditioning::load_reference_image;
use super::conditioning::non_empty;
use super::events::consume_gen_events;
use super::geometry::fit_engine_image;
use super::load_spec::resolve_sdxl_components;
use super::memory::admit_sdxl_bespoke_memory;
use super::pid::pid_effective_dims;
use super::pid::pid_output_tier;
use super::pid::resolve_pid_weights;
use super::resolve_seed;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32;
use super::stream::drive_gen_items;
use super::stream::start_gen_stream;
use super::uses_standard_tier_layout;
use super::GenerationOutput;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::SdxlEdit;
use super::SdxlEditPaths;
use super::SdxlEditRequest;
use crate::huggingface_snapshot_dir;
use crate::resolve_app_managed_model_dir;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;

// Candle (Windows/CUDA) SDXL img2img / inpaint / outpaint edit route (sc-5487, epic 5480) — pixel-
// conditioned editing on SDXL/RealVisXL off-Mac via `runtime_cuda::providers::sdxl::SdxlEdit`. The edit sibling of the
// candle SDXL IP-Adapter lane (sdxl_ipadapter.rs): the same SDXL base resolution + stream plumbing, but
// a SOURCE (and optional mask) instead of a reference, across the three edit sub-modes.
//
// **Candle-only.** macOS keeps the MLX SDXL advanced path (sdxl.rs `SdxlSubMode::{Edit,Inpaint,Outpaint}`);
// the candle `SdxlEdit` is a bespoke provider, so this whole file is gated to the Windows/CUDA candle
// build (the module declaration in image_jobs.rs carries the cfg). It is a child module of the `image_jobs`
// module, so it shares that module's imports (ImageRequest/Settings/WorkerResult/`advanced`/
// `load_reference_image`/`huggingface_snapshot_dir`/`resolve_app_managed_model_dir`/`resolve_seed`/
// `start_gen_stream`/`drive_gen_items`/`consume_gen_events`/`non_empty`/`gen_core`/… all in scope).

/// img2img strength for a plain SDXL edit (torch `SdxlDiffusersAdapter` default 0.6).
const SDXL_EDIT_CANDLE_EDIT_STRENGTH: f32 = 0.6;
/// Strength for masked inpaint / outpaint (torch default 0.85 — the repaint region is mostly regenerated).
const SDXL_EDIT_CANDLE_INPAINT_STRENGTH: f32 = 0.85;
/// Denoise steps default (SDXL production).
const SDXL_EDIT_CANDLE_DEFAULT_STEPS: u32 = 30;
/// CFG default — base SDXL uses ~7; 5.0 matches the candle SDXL reference-conditioned envelope.
const SDXL_EDIT_CANDLE_DEFAULT_GUIDANCE: f32 = 5.0;
/// The adapter/engine id recorded on candle SDXL edit assets + telemetry (distinct from the txt2img
/// `candle_sdxl` and the `candle_sdxl_ipadapter` lanes).
pub(super) const SDXL_EDIT_CANDLE_ENGINE: &str = "candle_sdxl_edit";

/// SDXL model ids the candle edit route accepts (the txt2img-eligible SDXL family). Must stay in
/// lockstep with `jobs_store::routing::candle::image_request_candle_lane`'s `sdxl_edit_candle_eligible`
/// guard — a model the router sends here but this rejects lands in a lane that then refuses it.
fn is_sdxl_edit_candle_model(model: &str) -> bool {
    matches!(
        model,
        "sdxl" | "realvisxl" | "illustrious_xl_v1" | "illustrious_xl_v2"
    )
}

/// Default SDXL base repo for a model id when the manifest omits `repo` — which, in production, is
/// ALWAYS (sc-14463). The edit-lane twin of `sdxl_ipadapter_default_repo`; see that fn for why the
/// old hardcoded upstream repos were a live defect rather than a fallback.
fn sdxl_edit_candle_default_repo(model: &str) -> &'static str {
    // Every id `is_sdxl_edit_candle_model` admits has a MODEL_TABLE row; the SDXL base turnkey is a
    // defensive floor rather than a reachable case.
    crate::engines::default_repo_for(model).unwrap_or("SceneWorks/sdxl-base-mlx")
}

/// Which SDXL edit sub-mode a request maps onto — the candle subset of the macOS `sdxl_sub_mode` (the
/// IP-Adapter case is the separate sdxl_ipadapter lane). `None` = not a candle SDXL edit job.
#[derive(Clone, Copy)]
enum SdxlEditCandleMode {
    /// Plain img2img (source init only).
    Edit,
    /// Masked inpaint (source init + mask).
    Inpaint,
    /// Outpaint = inpaint with a worker-built border mask (+ optional user-mask union).
    Outpaint,
}

/// Classify a candle SDXL edit job: an `edit_image` job with a source. Outpaint wins over a plain mask
/// when `fit_mode == "outpaint"` (matching the torch path); a mask without outpaint is inpaint; neither
/// is a plain img2img edit. Mirrors the macOS `sdxl_sub_mode` (minus the `Ip` case).
fn sdxl_edit_candle_mode(request: &ImageRequest) -> Option<SdxlEditCandleMode> {
    if request.mode != "edit_image" || !non_empty(&request.source_asset_id) {
        return None;
    }
    if request.fit_mode == "outpaint" {
        return Some(SdxlEditCandleMode::Outpaint);
    }
    if non_empty(&request.mask_asset_id) {
        return Some(SdxlEditCandleMode::Inpaint);
    }
    Some(SdxlEditCandleMode::Edit)
}

/// Resolve the SDXL base snapshot for the edit route: an explicit `modelPath` dir (advanced or manifest)
/// wins, else the HF cache snapshot for the manifest `repo` (default by model id). `None` means the base
/// is not present locally, so the candle lane refuses the job and no fallback is attempted. Mirrors
/// `resolve_sdxl_ipadapter_base`.
fn resolve_sdxl_edit_candle_base(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    if let Some(path) = request
        .advanced_text("modelPath")
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .or_else(|| {
            request
                .model_manifest_entry
                .get("modelPath")
                .and_then(crate::payload::trimmed_value_str)
        })
        .map(str::to_owned)
    {
        return resolve_app_managed_model_dir(settings, &path, "SDXL edit modelPath").map(Some);
    }
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| sdxl_edit_candle_default_repo(&request.model));
    // sc-10813: a standard-tier turnkey (`mlx.standardTierLayout`, e.g. `SceneWorks/sdxl-base-mlx`)
    // descends into the request's packed q4/q8 tier (or bf16) via `standard_tier_subdir` — the SAME
    // resolver the txt2img lane uses (base.rs `resolve_base_model_dir`) — now that `load_instantid_unet`
    // packed-detects the tier. A flat upstream diffusers snapshot (no q4/q8/bf16 subdirs) has no present
    // tier, so `standard_tier_subdir` returns its root untouched; a NON-standard tiered turnkey keeps the
    // dense `bf16/` descent (sc-10614). Both fall through `dense_tier_subdir` on the non-standard branch.
    let root = huggingface_snapshot_dir(&settings.data_dir, repo);
    Ok(if uses_standard_tier_layout(request) {
        standard_tier_dir_for_repo(settings, request, repo, root)
    } else {
        root.map(dense_tier_subdir)
    })
}

/// True when this is a candle-eligible SDXL edit job: an sdxl-family `edit_image` job with a source (an
/// img2img / inpaint / outpaint shape, NOT a pure reference — that is the sdxl_ipadapter lane) whose base
/// resolves locally. Mirrors `jobs_store::sdxl_edit_candle_eligible` so the worker and router agree.
pub(super) fn sdxl_edit_candle_available(request: &ImageRequest, settings: &Settings) -> bool {
    is_sdxl_edit_candle_model(&request.model)
        && sdxl_edit_candle_mode(request).is_some()
        && matches!(
            resolve_sdxl_edit_candle_base(request, settings),
            Ok(Some(_))
        )
}

/// Resolve denoise steps: `advanced.steps` (clamped 1..=80) → manifest `steps` → default (30).
fn sdxl_edit_candle_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32(request, "steps", SDXL_EDIT_CANDLE_DEFAULT_STEPS, 1..=80)
}

/// Resolve guidance: `advanced.guidanceScale` → manifest `guidanceScale` → default (5.0), clamped.
fn sdxl_edit_candle_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(
        request,
        "guidanceScale",
        SDXL_EDIT_CANDLE_DEFAULT_GUIDANCE,
        0.0..=30.0,
    )
}

// Fit/letterbox geometry is the SHARED `fit_engine_image` (base.rs) — the same helper the macOS
// SDXL edit lane and the candle Z-Image edit lane use — rather than a per-lane twin (sc-8824). Its
// pad/outpaint arm and `gen_core::imageops::outpaint_border_mask` both call
// `gen_core::imageops::contain_box`, so the letterboxed source and the outpaint mask stay pixel-
// aligned with no per-lane rounding drift.

/// Flat telemetry recorded on candle SDXL edit assets (the sub-mode + strength that drove it; parity with
/// the macOS SDXL advanced recipe keys).
fn sdxl_edit_candle_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    guidance: f32,
    strength: f32,
    mode_tag: &str,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert("guidanceScale".to_owned(), json!(guidance));
    raw.insert("strength".to_owned(), json!(strength));
    raw.insert("editMode".to_owned(), Value::String(mode_tag.to_owned()));
    raw.insert(
        "editEngine".to_owned(),
        Value::String(SDXL_EDIT_CANDLE_ENGINE.to_owned()),
    );
    raw
}

/// Load the SDXL edit source asset (the `sourceAssetId` is required for every edit sub-mode) as an engine
/// [`Image`].
fn load_sdxl_edit_source(
    request: &ImageRequest,
    project_path: &Path,
    settings: &Settings,
) -> WorkerResult<Image> {
    let source_id = request
        .source_asset_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("SDXL edit requires a source image".to_owned())
        })?;
    load_reference_image(
        &settings.data_dir,
        &request.project_id,
        source_id,
        project_path,
    )
}

/// Real candle SDXL edit generation: resolve the source (+ mask) + base on the async side, build the
/// sub-mode's `(source, mask)` (img2img: a fitted source; inpaint: fitted source + mask; outpaint: the
/// padded canvas + the border mask, unioned with any user mask), then load `SdxlEdit` once + generate
/// each image on the blocking thread. `request.count` images, each its own seed. `generate` takes `&self`
/// (no per-call UNet mutation), so the per-item closure needs no `mut`. Reuses [`consume_gen_events`].
pub(super) async fn generate_candle_sdxl_edit_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    let adapters = resolve_adapters(request, settings)?;
    let sdxl_base = resolve_sdxl_edit_candle_base(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload("SDXL edit base (SDXL/RealVisXL) not found".to_owned())
    })?;
    let mode = sdxl_edit_candle_mode(request).ok_or_else(|| {
        WorkerError::InvalidPayload(
            "SDXL edit requires edit_image mode + a source image".to_owned(),
        )
    })?;
    // Per-generation PiD decode (epic 7840, sc-8044) + output tier (sc-10054), resolved BEFORE the
    // source/mask fit so a 2K tier sizes the effective base and the edit source + mask are fit to THAT
    // base (source, mask, and latent stay aligned). `use_pid`/`with_pid` stay paired at the load below.
    let pid_weights = resolve_pid_weights(request, &settings.data_dir, &request.model)?;
    let use_pid = pid_weights.is_some();
    let (width, height) = pid_effective_dims(
        request.width,
        request.height,
        use_pid,
        pid_output_tier(request),
    );
    let source = load_sdxl_edit_source(request, project_path, settings)?;

    let is_inpaint = matches!(
        mode,
        SdxlEditCandleMode::Inpaint | SdxlEditCandleMode::Outpaint
    );
    let strength = super::sampling::resolved_f32_clamped(
        request,
        "strength",
        if is_inpaint {
            SDXL_EDIT_CANDLE_INPAINT_STRENGTH
        } else {
            SDXL_EDIT_CANDLE_EDIT_STRENGTH
        },
        0.0..=1.0,
    );

    // Build the sub-mode's (source, optional mask) at the render geometry. The provider re-resizes
    // internally, so the source/mask only need to be at `width`×`height` with aligned geometry.
    let (gen_source, gen_mask, mode_tag): (Image, Option<Image>, &str) = match mode {
        SdxlEditCandleMode::Edit => (
            fit_engine_image(source, width, height, &request.fit_mode)?,
            None,
            "edit",
        ),
        SdxlEditCandleMode::Inpaint => {
            let src = fit_engine_image(source, width, height, &request.fit_mode)?;
            let mask_id = request
                .mask_asset_id
                .as_deref()
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("SDXL inpaint requires a mask image".to_owned())
                })?;
            let mask = load_reference_image(
                &settings.data_dir,
                &request.project_id,
                mask_id,
                project_path,
            )?;
            let mask = fit_engine_image(mask, width, height, &request.fit_mode)?;
            (src, Some(mask), "inpaint")
        }
        SdxlEditCandleMode::Outpaint => {
            // Pad the source onto the render canvas; the white border is the region to regenerate.
            // Fit + mask MUST share `gen_core::imageops::contain_box` (sc-8824): `fit_engine_image`'s
            // "outpaint"/pad arm and `outpaint_border_mask` both call it, so the kept rect and the
            // mask's keep rect are pixel-identical.
            let (src_w, src_h) = (source.width, source.height);
            let canvas = fit_engine_image(source, width, height, "outpaint")?;
            // White = regenerate (the padded border), black = keep (the centered source).
            let mut mask = gen_core::imageops::outpaint_border_mask(src_w, src_h, width, height);
            if non_empty(&request.mask_asset_id) {
                // Union any user edit region into the border (white wins) — pad-fit the user mask onto
                // the same contained geometry first.
                let mask_id = request.mask_asset_id.as_deref().unwrap().trim();
                let user_mask = load_reference_image(
                    &settings.data_dir,
                    &request.project_id,
                    mask_id,
                    project_path,
                )?;
                let user_mask = fit_engine_image(user_mask, width, height, "pad")?;
                mask = gen_core::imageops::union_masks(&mask, &user_mask).map_err(|error| {
                    crate::generation_error("SDXL outpaint mask union failed", error)
                })?;
            }
            (canvas, Some(mask), "outpaint")
        }
    };

    let steps = sdxl_edit_candle_steps(request);
    let guidance = sdxl_edit_candle_guidance(request);
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| sdxl_edit_candle_default_repo(&request.model))
        .to_owned();
    // `pid_weights`/`use_pid`/`width`/`height` were resolved above (ahead of the source+mask fit) so the
    // PiD output tier (sc-10054) could size the effective base. SDXL edit composes the SDXL VAE, so it
    // shares the one `sdxl` student; the inpaint/outpaint mask blend ends in a single decode, so PiD sees
    // the same final latent as the VAE path — the output is just the tier's 2K/4K.
    let mut raw_settings =
        sdxl_edit_candle_raw_settings(request, &repo, steps, guidance, strength, mode_tag);
    // Mark PiD output on the sidecar (epic 7840): the NSCLv1 non-commercial restriction flows to PiD-
    // decoded output. Record whether PiD ACTUALLY ran (not merely whether it was requested) — a request
    // that opted in but has no cached snapshots decodes on the native VAE.
    raw_settings.insert("usePid".to_owned(), Value::Bool(use_pid));

    // Per-image work items: (seed, prompt) — `request.count` edits of the same source.
    let work: Vec<(i64, String)> = (0..request.count as usize)
        .map(|index| (resolve_seed(request, index), request.prompt.clone()))
        .collect();
    let total = work.len();
    let negative = request.negative_prompt.clone();

    // SDXL's three caller-staged components (epic 13657, sc-13682): the CLIP-L/bigG tokenizers + fp16-fix
    // VAE the candle `SdxlEdit` provider now REQUIRES (inference sc-13663 deleted its `hf_get` self-fetch).
    // Resolved here — before the engine load inside the blocking closure — so a missing one fails fast with
    // an actionable error naming the component id + repo, then moved into the closure beside `sdxl_base`.
    let (tokenizer_clip_l, tokenizer_clip_bigg, vae_fp16_fix) =
        resolve_sdxl_components(&request.model_manifest_entry, settings)?;

    let mut provider_spec =
        gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(sdxl_base.clone()))
            .with_resolved_route(request.model.clone())
            .with_component("tokenizer_clip_l", tokenizer_clip_l.clone())
            .with_component("tokenizer_clip_bigg", tokenizer_clip_bigg.clone())
            .with_component("vae_fp16_fix", vae_fp16_fix.clone())
            .with_adapters(adapters.clone());
    if let Some(pid) = &pid_weights {
        provider_spec = provider_spec.with_pid(pid.checkpoint.clone(), pid.gemma.clone());
    }
    let memory_mode = if is_inpaint {
        "image_inpaint"
    } else {
        "edit_image"
    };
    let (memory_evaluation, provider_spec) = admit_sdxl_bespoke_memory(
        request,
        settings,
        provider_spec,
        memory_mode,
        width,
        height,
        1,
        use_pid,
        true,
    )
    .await?;
    sceneworks_core::admission::stamp_memory_strategy_rung(
        &mut raw_settings,
        memory_evaluation.context.selection.strategy,
        "candle",
        None,
        Some(memory_evaluation.context.predicted_peak_bytes),
    );
    raw_settings.insert(
        "memoryEvidenceRevision".to_owned(),
        Value::String(memory_evaluation.context.evidence_revision.clone()),
    );
    let memory_context = memory_evaluation.context;

    // Admitted `LaneHooks` compatibility bridge (`SW-7058`): pending `inference` adding
    // `memory_strategy_contract()` / admitted `load_with_memory_context` to `SdxlEditGenerator`,
    // execute through `SdxlEdit::load_admitted` so `StagedResidency`, `decode_tiling`, and
    // `enter_attention_memory` remain enforced.
    let (cancel, rx, blocking) = start_gen_stream(
        job.id.clone(),
        "sdxl_edit",
        0,
        move || {
            let paths = SdxlEditPaths {
                sdxl_base,
                tokenizer_clip_l,
                tokenizer_clip_bigg,
                vae_fp16_fix,
                adapters,
            };
            let model = SdxlEdit::load_admitted(&paths, &provider_spec, memory_context)
                .map_err(|error| crate::generation_error("SDXL edit load failed", error))?;
            // Attach the optional PiD decoder (sc-8044): `Some` only when this generation opted in AND the
            // snapshots are cached, so a native-VAE edit is a no-op here.
            let model = match &pid_weights {
                Some(pid) => model.with_pid(pid).map_err(|error| {
                    crate::generation_error("SDXL edit PiD decoder load failed", error)
                })?,
                None => model,
            };
            Ok((model, gen_source, gen_mask))
        },
        move |(model, source, mask), tx, cancel| {
            // A typed fault classified mid-run must not let the model destructor touch the device.
            let model = crate::DeviceOwned::new(model);
            drive_gen_items(
                tx.clone(),
                work,
                move |index, (seed, prompt), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let req = SdxlEditRequest {
                        prompt,
                        negative: negative.clone(),
                        width,
                        height,
                        steps: steps as usize,
                        guidance,
                        strength,
                        seed: seed as u64,
                        // PiD opt-in (sc-8044): in lockstep with the `with_pid` load above — the engine errors
                        // if set without a loaded student, so `use_pid` is `pid_weights.is_some()`.
                        use_pid,
                        preview,
                        cancel: cancel.clone(),
                    };
                    let result = match &mask {
                        Some(mask) => model.generate_masked_with_execution_report(
                            &req,
                            &source,
                            mask,
                            &mut *on_progress,
                        ),
                        None => {
                            model.generate_with_execution_report(&req, &source, &mut *on_progress)
                        }
                    };
                    let completed = match result {
                        Ok(completed) => completed,
                        // A poisoned process keeps its fatal class even when cancellation raced it.
                        Err(error @ gen_core::Error::ProcessPoisoned(_)) => {
                            return Err(super::render::generation_error(
                                "SDXL edit generation failed",
                                error,
                            ));
                        }
                        Err(_) if cancel.is_cancelled() => return Ok(None),
                        Err(error) => {
                            return Err(crate::generation_error(
                                "SDXL edit generation failed",
                                error,
                            ));
                        }
                    };
                    let out = match completed.generation.output {
                        Some(GenerationOutput::Images(mut images)) if images.len() == 1 => {
                            images.remove(0)
                        }
                        _ => {
                            return Err(WorkerError::Engine(
                                "SDXL edit returned an incomplete image".into(),
                            ))
                        }
                    };
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(completed.execution).map_err(WorkerError::Json)?,
                    );
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    Ok(Some((seed, out.width, out.height, out.pixels)))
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
        SDXL_EDIT_CANDLE_ENGINE,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

#[cfg(test)]
mod sdxl_edit_candle_repo_tests {
    use super::*;

    /// sc-14463 regression guard — the edit-lane twin of the IP-Adapter test. Same reasoning: the
    /// `assert_ne!`s name the pre-fix constants so this FAILS against the old code.
    #[test]
    fn edit_default_repo_is_the_installed_turnkey_not_the_upstream_source() {
        assert_eq!(
            sdxl_edit_candle_default_repo("realvisxl"),
            "SceneWorks/realvisxl-mlx"
        );
        assert_ne!(
            sdxl_edit_candle_default_repo("realvisxl"),
            "SG161222/RealVisXL_V5.0",
            "the installer has not staged the flat upstream since the Group-B cutover (sc-8746)"
        );
        assert_eq!(
            sdxl_edit_candle_default_repo("sdxl"),
            "SceneWorks/sdxl-base-mlx"
        );
        assert_ne!(
            sdxl_edit_candle_default_repo("sdxl"),
            "stabilityai/stable-diffusion-xl-base-1.0",
            "same cutover moved the SDXL base to its turnkey"
        );
        assert_eq!(
            sdxl_edit_candle_default_repo("illustrious_xl_v1"),
            "SceneWorks/illustrious-xl-v1-mlx"
        );
        assert_eq!(
            sdxl_edit_candle_default_repo("illustrious_xl_v2"),
            "SceneWorks/illustrious-xl-v2-mlx"
        );
    }

    /// The two conditioning lanes must not drift from each other again — they load the same backbone
    /// for the same id, and a divergence is exactly the defect sc-14463 fixed.
    #[test]
    fn edit_and_ipadapter_lanes_agree_on_the_backbone() {
        for model in [
            "sdxl",
            "realvisxl",
            "illustrious_xl_v1",
            "illustrious_xl_v2",
        ] {
            assert_eq!(
                sdxl_edit_candle_default_repo(model),
                crate::image_jobs::sdxl_ipadapter::sdxl_ipadapter_default_repo(model),
                "{model}: edit and IP-Adapter lanes must resolve one backbone"
            );
        }
    }
}
