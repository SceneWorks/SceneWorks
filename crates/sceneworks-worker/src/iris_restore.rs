//! Iris-3B restoration / tiled scaling (sc-25683, epic 25678).
//!
//! The restoration task of `speridlabs/iris-3b` is the registered [`gen_core::Transform`]
//! `iris_3b_restore`: a one-step model that bicubically upsamples the (optionally budget-fitted) input
//! to `floor(input · scale)`, then restores it tile by tile (1024-px tiles, 50 % overlap) with the
//! shipped empty-prompt conditioning — no text encoder, no generation backbone (E4). SceneWorks
//! serves it as the `iris` engine of the existing image-upscale surfaces (the standalone
//! `image_upscale` job behind the Image Editor and Library actions, and the Image Studio inline
//! post-processing pass), so every existing upscaler keeps its behaviour.
//!
//! This module owns the Iris-specific pieces those surfaces share:
//!
//! * **the plan** ([`preview_restore_plan`]) — the engine's own pure planner
//!   (`gen_core_iris::restoration::plan`) run with no weights, so the UI can show the real
//!   processing and output dimensions BEFORE submission, labelled honestly when the input budget
//!   downscaled the source ([`plan_summary`]); the job records the same plan on its result;
//! * **the install** ([`resolve_restore_export_dir`]) — cache-only resolution of the task's own
//!   `upscaler/` export at the pinned revision, with typed missing / incomplete / wrong-task
//!   refusals before anything loads;
//! * **admission** ([`admission_error`]) — a declared, unmeasured (`measured: false`) per-lane floor
//!   plus the host-side output canvas on unified memory; it refuses honestly and never changes the
//!   scale or the budget mode;
//! * **the run** ([`restore_image_using`]) — the cached transform (see [`crate::transform_cache`]),
//!   per-tile progress, and cancel between tiles (no image, so no partial asset).

#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;

#[cfg(test)]
use gen_core::TargetSize;
use gen_core::{CancelFlag, InputSizing, TransformRequest};
#[cfg(all(test, native_lane))]
use gen_core_iris::restoration;
#[cfg(test)]
use gen_core_iris::restoration::TileGeometry;
use gen_core_iris::restoration::{RestorationPlan, RestorationResources};
use sceneworks_core::image_restoration::IrisRestoreParams;
#[cfg(test)]
use sceneworks_core::image_restoration::RestoreInputSizing;

use crate::{Settings, WorkerError, WorkerResult};

pub use sceneworks_core::iris_restore::{
    decode_oriented, format_scale, input_sizing, oriented_image_dimensions, plan_restore,
    plan_summary, preview_restore_plan, preview_restore_plan_with, restore_plan_geometry,
    restore_subdir, target_size, DimsView, PlanGeometry, RestorePlanView, IRIS_RESTORE_MODEL_ID,
    IRIS_RESTORE_REPO, IRIS_RESTORE_REVISION, MAX_RESTORE_PIXELS, MAX_RESTORE_SIDE,
    RESTORE_EXPORT_FILES,
};

/// The engine request for one restoration. Only the three Iris controls are set: seed / strength /
/// steps are refused by the engine by name, and nothing here sets them.
pub(crate) fn transform_request(
    image: gen_core::Image,
    params: &IrisRestoreParams,
    cancel: CancelFlag,
) -> TransformRequest {
    TransformRequest {
        image,
        target: target_size(params),
        input_sizing: input_sizing(params),
        color_fix: params.color_fix,
        cancel,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------------------------
// Install resolution
// ---------------------------------------------------------------------------------------------

/// The restoration task's `upscaler/` export dir from the pinned `speridlabs/iris-3b` snapshot the
/// `iris_3b_restore` Model Manager entry installs — **cache-only**: there is no download half, so a
/// restore never fetches mid-job. Typed refusals, before anything is evicted or loaded:
///
/// * nothing installed → "not installed", naming the Model Manager entry;
/// * some export files present but not all → "incomplete", naming the missing files (the generation
///   task's root files never satisfy this — the export lives in its own folder);
/// * a folder whose `config.yaml` is another task's (depth, generation) → the engine's own
///   wrong-task refusal (`RestorationResources::from_dir`), surfaced as user-facing.
///
/// Returns the export dir and its validated resources (whose tile geometry plans the job exactly as
/// the engine will).
pub(crate) fn resolve_restore_export_dir(
    settings: &Settings,
) -> WorkerResult<(PathBuf, RestorationResources)> {
    let snapshot = crate::model_jobs::huggingface_pinned_snapshot_dir(
        &settings.data_dir,
        IRIS_RESTORE_REPO,
        IRIS_RESTORE_REVISION,
    );
    let dir = snapshot.map(|snapshot| snapshot.join(restore_subdir()));
    let missing: Vec<&str> = match &dir {
        Some(dir) => RESTORE_EXPORT_FILES
            .iter()
            .copied()
            .filter(|file| !dir.join(file).is_file())
            .collect(),
        None => RESTORE_EXPORT_FILES.to_vec(),
    };
    let dir = match dir {
        Some(dir) if missing.is_empty() => dir,
        Some(_) if missing.len() < RESTORE_EXPORT_FILES.len() => {
            return Err(WorkerError::InvalidPayload(format!(
                "The Iris restoration install is incomplete: {} is missing from the `{}/` export \
                 of {IRIS_RESTORE_REPO}@{IRIS_RESTORE_REVISION}. Repair \"Iris 3B Restoration\" in \
                 the Model Manager.",
                missing.join(", "),
                restore_subdir(),
            )))
        }
        _ => {
            return Err(WorkerError::InvalidPayload(format!(
                "Iris restoration is not installed. Install \"Iris 3B Restoration\" from the Model \
                 Manager (the `{}/` export of {IRIS_RESTORE_REPO}, ~12 GB; it does not need the Iris \
                 text encoder).",
                restore_subdir(),
            )))
        }
    };
    let resources =
        RestorationResources::from_dir(&dir, IRIS_RESTORE_MODEL_ID).map_err(|error| {
            crate::provider_error(error, |error| {
                WorkerError::InvalidPayload(format!("Iris restoration: {error}"))
            })
        })?;
    Ok((dir, resources))
}

// ---------------------------------------------------------------------------------------------
// Admission
// ---------------------------------------------------------------------------------------------

/// The lane a restoration runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestoreLane {
    /// Apple Silicon unified memory.
    Mlx,
    /// A dedicated NVIDIA card.
    Candle,
}

impl RestoreLane {
    pub(crate) const fn this_build() -> Self {
        if cfg!(target_os = "macos") {
            Self::Mlx
        } else {
            Self::Candle
        }
    }
}

/// DECLARED conservative per-lane floor (GiB) of a restoration up to the reference geometry —
/// `measured: false`, no calibration campaign (S6 owns measured values). The existing real-weight
/// evidence for a 512×384 → 2048×1536 restore (6 tiles) peaked at 11.7 GB on MLX and 10.1 GB
/// (nvidia-smi) on CUDA; the floors round those up by ~20 %. Tiles are 1024 px, so the model working
/// set is per-tile bounded; what grows with the request is the host-side output canvas
/// ([`CANVAS_BYTES_PER_PIXEL`]).
pub(crate) const MLX_FLOOR_GB: f64 = 14.0;
pub(crate) const CANDLE_FLOOR_GB: f64 = 12.0;
/// The reserve each lane's gate keeps free on top of the floor (the legacy unified foreign-resident
/// reserve on MLX, the dedicated-VRAM allocator slack on CUDA — both 2 GiB in this worker).
pub(crate) const MLX_RESERVE_GB: f64 = crate::fit_gate::LEGACY_UNIFIED_FALLBACK_RESERVE_GB;
pub(crate) const CANDLE_RESERVE_GB: f64 = crate::fit_gate::dedicated_vram_reserve().gb;
/// Peak host bytes per pixel of the patch-padded processing canvas: the f32 bicubic reference, the
/// padded model input, the fused output and its weight plane during tiling, then the colour fix's
/// per-channel wavelet planes and the restored planes after it — 96 B/px is a conservative bound.
pub(crate) const CANVAS_BYTES_PER_PIXEL: u64 = 96;
/// The processing canvas the floors' evidence covered (2048×1536).
pub(crate) const REFERENCE_CANVAS_PIXELS: u64 = 2048 * 1536;
const BYTES_PER_GIB: f64 = crate::fit_gate::BYTES_PER_GIB;

/// Predicted peak (GiB) of `plan` on `lane`. On unified memory the output canvas beyond the
/// reference geometry is added on top of the floor (host buffers draw from the same pool as the
/// model). On a dedicated card the canvas lives in host RAM and the VRAM working set is per-tile
/// bounded, so the floor alone is the VRAM prediction.
pub(crate) fn needed_gb(lane: RestoreLane, plan: &RestorationPlan) -> f64 {
    match lane {
        RestoreLane::Mlx => {
            let canvas = u64::from(plan.padded.width) * u64::from(plan.padded.height);
            let extra = canvas.saturating_sub(REFERENCE_CANVAS_PIXELS) * CANVAS_BYTES_PER_PIXEL;
            MLX_FLOOR_GB + extra as f64 / BYTES_PER_GIB
        }
        RestoreLane::Candle => CANDLE_FLOOR_GB,
    }
}

/// The admission decision for `plan` on `lane` against the host's total memory (unified total on
/// MLX, physical card VRAM on CUDA — this gate establishes a hardware boundary, not a transient
/// working-set threshold, exactly like the other fit gates). `None` admits; no budget signal admits (the
/// worker-wide convention: no invented signal means no refusal). A refusal names what the request
/// needs and the levers that actually move it; it never changes the scale or budget mode itself.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn admission_error(
    lane: RestoreLane,
    plan: &RestorationPlan,
    total_gb: Option<f64>,
) -> Option<WorkerError> {
    admission_with_minimum(lane, plan, total_gb, None, None).err()
}

/// Minimum-aware Iris restoration admission (`SW-7419` / `MMA-3`, `D4`, `D8`, `E5`).
///
/// Returns `Ok(Some(warning))` when the live budget is strictly below the cell minimum yet today's
/// rule admits, `Ok(None)` when admitted cleanly, or `Err(WorkerError)` when refused below the
/// minimum.
pub(crate) fn admission_with_minimum(
    lane: RestoreLane,
    plan: &RestorationPlan,
    total_gb: Option<f64>,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> Result<Option<sceneworks_core::admission::MemoryWarning>, WorkerError> {
    let (backend, reserve) = match lane {
        RestoreLane::Mlx => ("mlx", MLX_RESERVE_GB),
        RestoreLane::Candle => ("candle", CANDLE_RESERVE_GB),
    };
    let needed = needed_gb(lane, plan);
    let resolved = crate::admission::utility::admit_iris_restoration_with_minimum(
        backend,
        needed,
        reserve,
        total_gb,
        None,
        minimum,
        exact_replay,
    );
    let crate::admission::AdmissionDecision::Refuse(refusal) = resolved.decision else {
        return Ok(resolved.warning);
    };
    let total_gb = total_gb.unwrap_or(0.0);
    let (memory, device) = match lane {
        RestoreLane::Mlx => ("unified memory", "this Mac"),
        RestoreLane::Candle => ("VRAM", "this GPU"),
    };
    let lever = match (lane, plan.input_sizing) {
        (RestoreLane::Mlx, InputSizing::Original) => {
            " Use a smaller scale or the budgeted input to shrink the output canvas, or run on a \
             Mac with more memory."
        }
        (RestoreLane::Mlx, InputSizing::Budgeted) => {
            " Use a smaller scale to shrink the output canvas, or run on a Mac with more memory."
        }
        (RestoreLane::Candle, _) => {
            " Restoration tiles are a fixed 1024 px, so neither the scale nor the input sizing \
             lowers this; run on a card with more VRAM."
        }
    };
    let message = format!(
        "Iris restoration ({}) needs ~{:.0} GB of {memory} plus a {reserve:.0} GB reserve, but \
         {device} has ~{total_gb:.0} GB.{lever}",
        plan_summary(plan),
        needed.ceil(),
    );
    Err(crate::admission::refusal_to_worker_error(
        refusal.with_message(message),
    ))
}

/// The total memory this worker's lane admits against: the unified total on a Mac and the physical
/// (or capped) VRAM of this worker's card on CUDA. Both honour the existing small-device emulation
/// caps (`SCENEWORKS_MLX_MEMORY_CAP_GB` / `SCENEWORKS_CUDA_VRAM_CAP_GB`).
#[cfg(target_os = "macos")]
pub(crate) async fn live_total_gb(settings: &Settings) -> Option<f64> {
    crate::admission::budget::probe_lane_total_gb(&settings.gpu_id)
        .await
        .ok()
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn live_total_gb(settings: &Settings) -> Option<f64> {
    crate::admission::budget::probe_lane_total_gb(&settings.gpu_id)
        .await
        .ok()
}

#[cfg(not(native_lane))]
pub(crate) async fn live_total_gb(_settings: &Settings) -> Option<f64> {
    None
}

// ---------------------------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------------------------

/// The loader seam: production loads through the registry
/// ([`crate::inference_runtime::load_transform`]); a test injects a stub transform.
pub(crate) type TransformLoader =
    fn(&str, &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Transform>>;

/// Production loader.
pub(crate) fn registry_transform_loader(
    id: &str,
    spec: &gen_core::LoadSpec,
) -> gen_core::Result<Box<dyn gen_core::Transform>> {
    crate::inference_runtime::load_transform(id, spec)
}

/// One finished restoration: the restored pixels and the plan that produced them.
#[derive(Debug)]
pub(crate) struct RestoreOutcome {
    pub image: image::RgbImage,
    pub plan: RestorationPlan,
    pub execution: gen_core::generator::ExecutionIdentity,
}

/// Restore `source` (already upright) through the cached `iris_3b_restore` transform loaded from
/// `export_dir` by `loader`. `on_tile(current, total)` receives each finished tile from the cache
/// thread (forward it to the job API from async code). A cancel between tiles is
/// [`WorkerError::Canceled`] and returns no image. The returned image is checked against the plan's
/// output geometry, so a disagreement between the preview planner and the engine fails loudly
/// instead of shipping a differently sized result.
pub(crate) async fn restore_image_using(
    loader: TransformLoader,
    export_dir: PathBuf,
    plan: RestorationPlan,
    source: image::RgbImage,
    params: IrisRestoreParams,
    cancel: CancelFlag,
    on_tile: impl FnMut(u32, u32) + Send + 'static,
) -> WorkerResult<RestoreOutcome> {
    let (width, height) = (source.width(), source.height());
    let request = transform_request(
        gen_core::Image {
            width,
            height,
            pixels: source.into_raw(),
        },
        &params,
        cancel,
    );
    let mut on_tile = on_tile;
    let completed = crate::transform_cache::with_cached_transform_using(
        IRIS_RESTORE_MODEL_ID,
        gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(export_dir)),
        "Iris restoration load",
        loader,
        move |transform| {
            transform.validate(&request).map_err(|error| {
                crate::classify_engine_error("Iris restoration refused the request", error)
            })?;
            transform
                .apply_with_execution_report(&request, &mut |progress| {
                    if let gen_core::Progress::Step { current, total } = progress {
                        on_tile(current, total);
                    }
                })
                .map_err(|error| match error {
                    gen_core::Error::Canceled => {
                        WorkerError::Canceled("Iris restoration canceled by user.".to_owned())
                    }
                    other => crate::classify_engine_error("Iris restoration failed", other),
                })
        },
    )
    .await?;
    let gen_core::CompletedTransform { image, execution } = completed;
    if (image.width, image.height) != (plan.output.width, plan.output.height) {
        return Err(WorkerError::Engine(format!(
            "Iris restoration returned {}x{} but the plan promised {}x{}",
            image.width, image.height, plan.output.width, plan.output.height
        )));
    }
    let image = image::RgbImage::from_raw(image.width, image.height, image.pixels)
        .ok_or_else(|| WorkerError::Engine("Iris restoration buffer size mismatch".to_owned()))?;
    Ok(RestoreOutcome {
        image,
        plan,
        execution,
    })
}

/// The applied-settings record a restored asset carries (`rawAdapterSettings.upscale`), which the
/// Image Studio / Editor read back to reopen the exact request. Everything here is the APPLIED value
/// (the resolved scale and colour fix, the plan the engine ran).
///
/// `trained_model` is the trained restoration model the job ran (sc-25688), `None` for the release
/// export: the record names it as `model` and as `irisModel` (the control a reopen selects it by).
pub(crate) fn applied_settings_record(
    plan: &RestorationPlan,
    trained_model: Option<&str>,
) -> serde_json::Value {
    let mut record = serde_json::json!({
        "enabled": true,
        "engine": sceneworks_core::image_restoration::IRIS_RESTORE_ENGINE,
        "model": trained_model.unwrap_or(IRIS_RESTORE_MODEL_ID),
        "scale": plan.scale,
        "inputSizing": match plan.input_sizing {
            InputSizing::Budgeted => "budgeted",
            InputSizing::Original => "original",
        },
        "colorFix": plan.color_fix,
        "sourceWidth": plan.source.width,
        "sourceHeight": plan.source.height,
        "width": plan.output.width,
        "height": plan.output.height,
        "plan": RestorePlanView::from_plan(plan),
    });
    if let Some(model) = trained_model {
        record["irisModel"] = serde_json::json!(model);
    }
    record
}

/// The filename tag of a restored variant. A budget-downscaled restore is NOT `scale×` of the source,
/// so it never carries the `iris{scale}x` tag — it names the budgeted output geometry instead (E6).
pub(crate) fn file_tag(plan: &RestorationPlan) -> String {
    if plan.budget_applied {
        format!("iris_budgeted_{}x{}", plan.output.width, plan.output.height)
    } else {
        format!("iris{}x", format_scale(plan.scale))
    }
}

/// A display-name suffix that cannot overstate the result: a budget-downscaled restore names the
/// budgeted input it scaled.
pub(crate) fn display_suffix(plan: &RestorationPlan) -> String {
    if plan.budget_applied {
        format!(
            "Iris restored, budgeted {}x{} → {}x{}",
            plan.input.width, plan.input.height, plan.output.width, plan.output.height
        )
    } else {
        format!("Iris restored {}×", format_scale(plan.scale))
    }
}

#[cfg(test)]
#[path = "iris_restore/tests.rs"]
pub(crate) mod tests;
