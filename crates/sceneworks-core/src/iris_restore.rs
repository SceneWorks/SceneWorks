//! Backend-neutral Iris-3B restoration planning and EXIF-oriented image geometry shared between
//! `sceneworks-rust-api` and `sceneworks-worker`.

use std::path::Path;

use gen_core::{InputSizing, TargetSize, TransformRequest};
use gen_core_iris::restoration::{
    self, Dims, RestorationOptions, RestorationPlan, RestorationResources, TileGeometry,
};
use serde::Serialize;

use crate::image_restoration::{IrisRestoreParams, RestoreInputSizing, IRIS_RESTORE_ENGINE};
use crate::iris_task_training::trained_task_export_dir;

/// The registered transform id (and catalog entry id).
pub const IRIS_RESTORE_MODEL_ID: &str = restoration::MODEL_ID;
pub const IRIS_RESTORE_REPO: &str = gen_core_iris::UPSTREAM_WEIGHTS_REPO;
pub const IRIS_RESTORE_REVISION: &str = gen_core_iris::UPSTREAM_WEIGHTS_REVISION;

pub fn restore_subdir() -> &'static str {
    gen_core_iris::IrisTask::Restoration.backbone_subdir()
}

pub const RESTORE_EXPORT_FILES: [&str; 3] = [
    gen_core_iris::BACKBONE_CONFIG_FILE,
    gen_core_iris::BACKBONE_WEIGHTS_FILE,
    restoration::EMPTY_PROMPT_FILE,
];

pub const MAX_RESTORE_SIDE: u32 = 8192;
pub const MAX_RESTORE_PIXELS: u64 = MAX_RESTORE_SIDE as u64 * MAX_RESTORE_SIDE as u64;

pub fn target_size(params: &IrisRestoreParams) -> TargetSize {
    match params.scale {
        Some(scale) => TargetSize::Scale(scale as f32),
        None => TargetSize::ModelDefault,
    }
}

pub fn input_sizing(params: &IrisRestoreParams) -> InputSizing {
    match params.input_sizing {
        RestoreInputSizing::Budgeted => InputSizing::Budgeted,
        RestoreInputSizing::Original => InputSizing::Original,
    }
}

fn restoration_options(params: &IrisRestoreParams) -> Result<RestorationOptions, String> {
    let probe = TransformRequest {
        target: target_size(params),
        input_sizing: input_sizing(params),
        color_fix: params.color_fix,
        ..Default::default()
    };
    RestorationOptions::from_request(&probe, IRIS_RESTORE_MODEL_ID).map_err(|e| e.to_string())
}

pub fn plan_restore(
    width: u32,
    height: u32,
    params: &IrisRestoreParams,
    geometry: TileGeometry,
) -> Result<RestorationPlan, String> {
    let options = restoration_options(params)?;
    let plan = restoration::plan(
        Dims::new(width, height),
        &options,
        geometry,
        IRIS_RESTORE_MODEL_ID,
    )
    .map_err(|e| e.to_string())?;
    check_plan_bounds(&plan)?;
    Ok(plan)
}

fn check_plan_bounds(plan: &RestorationPlan) -> Result<(), String> {
    for (stage, dims) in [("output", plan.output), ("processing canvas", plan.padded)] {
        let pixels = u64::from(dims.width) * u64::from(dims.height);
        if dims.width > MAX_RESTORE_SIDE
            || dims.height > MAX_RESTORE_SIDE
            || pixels > MAX_RESTORE_PIXELS
        {
            return Err(format!(
                "Iris restoration of a {}x{} image at {}× ({} input {}x{}) needs a {}x{} {stage}, \
                 over the {MAX_RESTORE_SIDE}px-per-side limit. Pick a smaller scale{}.",
                plan.source.width,
                plan.source.height,
                format_scale(plan.scale),
                sizing_label(plan),
                plan.input.width,
                plan.input.height,
                dims.width,
                dims.height,
                if plan.input_sizing == InputSizing::Original {
                    " or the budgeted input"
                } else {
                    ""
                },
            ));
        }
    }
    Ok(())
}

fn sizing_label(plan: &RestorationPlan) -> &'static str {
    if plan.budget_applied {
        "budgeted"
    } else if plan.input_sizing == InputSizing::Original {
        "original"
    } else {
        "within-budget"
    }
}

pub fn format_scale(scale: f64) -> String {
    let text = format!("{scale:.4}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

pub fn plan_summary(plan: &RestorationPlan) -> String {
    let (input, output) = (plan.input, plan.output);
    let tiles = plan.forward_count();
    let tiles = if tiles == 1 {
        "1 tile".to_owned()
    } else {
        format!("{tiles} tiles")
    };
    let scale = format_scale(plan.scale);
    let processing = format!(
        "processed at {}x{} in {tiles}",
        plan.padded.width, plan.padded.height
    );
    if plan.budget_applied {
        format!(
            "budgeted: {}x{} input → {}x{} ({scale}× of the budgeted input; source {}x{}, {processing})",
            input.width,
            input.height,
            output.width,
            output.height,
            plan.source.width,
            plan.source.height,
        )
    } else if (plan.scale - 1.0).abs() < f64::EPSILON {
        format!(
            "1× restore: {}x{} → {}x{} ({processing})",
            input.width, input.height, output.width, output.height
        )
    } else {
        format!(
            "{scale}×: {}x{} → {}x{} ({processing})",
            input.width, input.height, output.width, output.height
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DimsView {
    pub width: u32,
    pub height: u32,
}

impl From<Dims> for DimsView {
    fn from(dims: Dims) -> Self {
        Self {
            width: dims.width,
            height: dims.height,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RestorePlanView {
    pub engine: &'static str,
    pub model: &'static str,
    pub source: DimsView,
    pub input_sizing: &'static str,
    pub input: DimsView,
    pub budget_applied: bool,
    pub scale: f64,
    pub output: DimsView,
    pub processing: DimsView,
    pub enlarged: bool,
    pub padded: DimsView,
    pub tile: u32,
    pub tile_rows: usize,
    pub tile_cols: usize,
    pub tile_count: usize,
    pub color_fix: bool,
    pub summary: String,
}

impl RestorePlanView {
    pub fn from_plan(plan: &RestorationPlan) -> Self {
        Self {
            engine: IRIS_RESTORE_ENGINE,
            model: IRIS_RESTORE_MODEL_ID,
            source: plan.source.into(),
            input_sizing: match plan.input_sizing {
                InputSizing::Budgeted => "budgeted",
                InputSizing::Original => "original",
            },
            input: plan.input.into(),
            budget_applied: plan.budget_applied,
            scale: plan.scale,
            output: plan.output.into(),
            processing: plan.processing.into(),
            enlarged: plan.enlarged,
            padded: plan.padded.into(),
            tile: plan.tile,
            tile_rows: plan.tile_rows.len().max(1),
            tile_cols: plan.tile_cols.len().max(1),
            tile_count: plan.forward_count(),
            color_fix: plan.color_fix,
            summary: plan_summary(plan),
        }
    }
}

pub fn preview_restore_plan(
    width: u32,
    height: u32,
    params: &IrisRestoreParams,
) -> Result<RestorePlanView, String> {
    preview_restore_plan_with(width, height, params, TileGeometry::RELEASE)
}

pub type PlanGeometry = TileGeometry;

pub fn preview_restore_plan_with(
    width: u32,
    height: u32,
    params: &IrisRestoreParams,
    geometry: TileGeometry,
) -> Result<RestorePlanView, String> {
    plan_restore(width, height, params, geometry).map(|plan| RestorePlanView::from_plan(&plan))
}

pub fn restore_plan_geometry(
    data_dir: &Path,
    trained_model: Option<&str>,
) -> Result<TileGeometry, String> {
    let Some(model) = trained_model else {
        return Ok(TileGeometry::RELEASE);
    };
    let dir = trained_task_export_dir(data_dir, model, gen_core_iris::IrisTask::Restoration)
        .map_err(|detail| format!("Iris restoration: {detail}"))?;
    let resources = RestorationResources::from_dir(&dir, IRIS_RESTORE_MODEL_ID)
        .map_err(|error| format!("Iris restoration: {error}"))?;
    Ok(resources.settings.geometry(resources.config()))
}

pub fn oriented_image_dimensions(path: &Path) -> Option<(u32, u32)> {
    use image::ImageDecoder;
    let native = || -> image::ImageResult<(u32, u32)> {
        let mut decoder = image::ImageReader::open(path)?
            .with_guessed_format()?
            .into_decoder()?;
        let (width, height) = decoder.dimensions();
        let orientation = decoder.orientation()?;
        Ok(if orientation_swaps_axes(orientation) {
            (height, width)
        } else {
            (width, height)
        })
    };
    native().ok().or_else(|| {
        crate::image_decode::decode_image_any(path)
            .ok()
            .map(|image| (image.width(), image.height()))
    })
}

pub fn orientation_swaps_axes(orientation: image::metadata::Orientation) -> bool {
    use image::metadata::Orientation::*;
    matches!(
        orientation,
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH
    )
}

pub fn decode_oriented(path: &Path) -> image::ImageResult<image::DynamicImage> {
    use image::ImageDecoder;
    let native = || -> image::ImageResult<image::DynamicImage> {
        let mut decoder = image::ImageReader::open(path)?
            .with_guessed_format()?
            .into_decoder()?;
        let orientation = decoder.orientation()?;
        let mut image = image::DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        Ok(image)
    };
    native().or_else(|_| crate::image_decode::decode_image_any(path))
}
