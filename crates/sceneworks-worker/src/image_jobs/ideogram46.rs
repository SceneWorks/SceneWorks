//! Resolve the exact installed package and the canonical companion snapshot before provider load.
use super::{ImageRequest, Settings, WorkerError, WorkerResult};
use gen_core::{LoadSpec, WeightsSource};
use serde_json::Value;
use std::path::PathBuf;

const ID: &str = sceneworks_core::image_request::ideogram46::ID;

pub(super) fn tier(request: &ImageRequest) -> WorkerResult<&'static str> {
    let bits = request.resolved_quant_bits();
    let by_bits = match bits {
        None => None,
        Some(0) => Some("bf16"),
        Some(4) => Some("q4"),
        Some(8) => Some("q8"),
        Some(n) => {
            return Err(WorkerError::InvalidPayload(format!(
                "{ID}: unsupported affine bit width {n}"
            )))
        }
    };
    let named = request.advanced_text("quantTier");
    if let (Some(bits), Some(name)) = (by_bits, named) {
        if bits != name {
            return Err(WorkerError::InvalidPayload(format!(
                "{ID}: conflicting {bits} and {name} package requests"
            )));
        }
    }
    match named.or(by_bits).unwrap_or("bf16") {
        "bf16" => Ok("bf16"),
        "q4" => Ok("q4"),
        "q8" => Ok("q8"),
        "int8-convrot" if cfg!(not(target_os = "macos")) => Ok("int8-convrot"),
        "fp8" if cfg!(not(target_os = "macos")) => Ok("fp8"),
        "nf4" if cfg!(not(target_os = "macos")) => Ok("nf4"),
        other => Err(WorkerError::InvalidPayload(format!(
            "{ID}: unsupported native package {other} on this backend"
        ))),
    }
}

fn downloads() -> Option<&'static Value> {
    sceneworks_core::registry::builtin_model_spec(ID)?
        .product
        .fields
        .get("downloads")
}

pub(crate) fn snapshot_row(tier: &str, companion: bool) -> Option<&'static Value> {
    use sceneworks_core::model_artifacts::{artifact_selection, platform_tiers};
    downloads()?.as_array()?.iter().find(|row| {
        row.get("variant").and_then(Value::as_str) == Some(tier)
            && artifact_selection::is_co_requisite_download(row) == companion
            && artifact_selection::is_supported_model_download(row)
            && !artifact_selection::is_pending_artifact_download(row)
            && platform_tiers::download_visible_on_os(row, std::env::consts::OS)
    })
}

fn snapshot(settings: &Settings, tier: &str, companion: bool) -> WorkerResult<PathBuf> {
    let row = snapshot_row(tier, companion).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "{ID}: {tier} has no declared {} package",
            if companion { "companion" } else { "primary" }
        ))
    })?;
    sceneworks_core::model_artifacts::artifact_selection::ideogram46_snapshot_dir(
        &settings.data_dir,
        row,
    )
    .map_err(WorkerError::InvalidPayload)
}

pub(super) fn weights_dir(request: &ImageRequest, settings: &Settings) -> WorkerResult<PathBuf> {
    let tier = tier(request)?;
    let affine = matches!(tier, "q4" | "q8");
    let dir = if affine {
        snapshot(settings, "bf16", false)?
    } else {
        snapshot(settings, tier, tier != "bf16")?
    };
    if let Some(path) = super::artifact_resolution::model_path_override(request) {
        let candidate =
            crate::paths::resolve_app_managed_model_dir(settings, &path, "Image modelPath")?;
        let candidate = candidate.canonicalize()?;
        if candidate != dir.canonicalize()? {
            let selected = if affine {
                affine_root(settings, tier)?
            } else if tier == "bf16" {
                dir.clone()
            } else {
                snapshot(settings, tier, false)?
            };
            if candidate != selected.canonicalize()? {
                return Err(WorkerError::InvalidPayload(format!(
                    "{ID}: modelPath differs from the installed package"
                )));
            }
        }
    }
    Ok(dir)
}

fn affine_root(settings: &Settings, tier: &str) -> WorkerResult<PathBuf> {
    sceneworks_core::produced_artifacts::verified_derived_tier_dir(
        &settings.data_dir,
        downloads(),
        ID,
        tier,
        std::env::consts::OS,
    )
    .map_err(WorkerError::InvalidPayload)
}

pub(super) fn attach_tier(
    mut spec: LoadSpec,
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<LoadSpec> {
    if request.model != ID {
        return Ok(spec);
    }
    let tier = tier(request)?;
    let key = match tier {
        "fp8" => "ideogram_4_6_fp8_snapshot",
        "nf4" => "ideogram_4_6_nf4_snapshot",
        "int8-convrot" => "ideogram_4_6_convrot_snapshot",
        "q4" | "q8" => {
            let root = affine_root(settings, tier)?;
            spec.quantize = Some(if tier == "q4" {
                gen_core::Quant::Q4
            } else {
                gen_core::Quant::Q8
            });
            for component in ["transformer", "text_encoder"] {
                let path = root.join(tier).join(component);
                sceneworks_core::produced_artifacts::flux3_snapshot_member(&root, &path, true)
                    .map_err(WorkerError::InvalidPayload)?;
                spec = spec.with_component(component, WeightsSource::Dir(path));
            }
            return Ok(spec.with_component("ideogram_4_6_affine_pack", WeightsSource::Dir(root)));
        }
        _ => {
            spec.quantize = None;
            return Ok(spec);
        }
    };
    spec.quantize = None;
    Ok(spec.with_component(key, WeightsSource::Dir(snapshot(settings, tier, false)?)))
}
