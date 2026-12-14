//! Portable Low-Resolution Start (`advanced.lowResStart`) parsing, capability-driven validation,
//! and quantized two-phase trajectory resolution (SW-6942: `FEAT-1`, `PIPE-2`, `E5`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contracts::JsonObject;
use crate::request_validation::ValidationRefusal;

pub const LOW_RES_START_KEY: &str = "lowResStart";
pub const LOW_RES_START_REPORT_KEY: &str = "lowResStartExecutionReport";
pub const LOW_RES_START_REPORT_SNAKE_KEY: &str = "low_res_start_execution_report";
pub const LOW_RES_START_VERSION: u32 = 1;
pub const LOW_RES_START_MIN_SCALE: f64 = 0.25;
pub const LOW_RES_START_MAX_SCALE: f64 = 0.9;
pub const LOW_RES_START_QUANTUM: u32 = 16;
pub const LOW_RES_START_MIN_DIM: u32 = 256;

/// Authored `advanced.lowResStart` wire object (`{ version: 1, k, scale }`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LowResStartWireConfig {
    pub version: u32,
    pub k: u32,
    pub scale: f64,
}

/// Validated and quantized two-phase low-resolution start resolution for a concrete request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowResStartResolved {
    pub version: u32,
    pub k: u32,
    pub scale: f32,
    pub executed_steps: u32,
    pub low_width: u32,
    pub low_height: u32,
    pub full_width: u32,
    pub full_height: u32,
}

/// Krea 2 starts low-res from noise only, and must reach full size by the middle of its schedule: a
/// later switch leaves a ghost outline. The engine refuses the same requests.
fn is_krea_2(entry: &JsonObject) -> bool {
    entry.get("family").and_then(Value::as_str) == Some("krea_2")
}

/// Whether Low Res Start on this model excludes plain img2img and chained denoise passes.
pub fn low_res_start_is_text_to_image_only(entry: &JsonObject) -> bool {
    is_krea_2(entry)
}

/// The latest step at which a render of `executed_steps` may switch to full size.
pub fn low_res_start_max_k(entry: &JsonObject, executed_steps: u32) -> u32 {
    if is_krea_2(entry) {
        executed_steps / 2
    } else {
        executed_steps.saturating_sub(1)
    }
}

/// Refuse a `k` outside `1..=max` for this model without clamping.
pub fn validate_low_res_start_k(
    entry: &JsonObject,
    k: u32,
    executed_steps: u32,
) -> Result<(), ValidationRefusal> {
    let max_k = low_res_start_max_k(entry, executed_steps);
    if k >= 1 && k <= max_k {
        return Ok(());
    }
    let detail = if is_krea_2(entry) {
        format!(
            "advanced.lowResStart.k must be at most half of the executed steps on Krea 2 (got k={k}, executed_steps={executed_steps})"
        )
    } else {
        format!(
            "advanced.lowResStart.k must satisfy 1 <= k < executed_steps (got k={k}, executed_steps={executed_steps})"
        )
    };
    Err(ValidationRefusal::new("advanced.lowResStart.k", detail))
}

fn normalize_serde_path(raw_path: &str, detail: &str) -> String {
    if let Some(missing) = detail
        .strip_prefix("missing field `")
        .and_then(|rest| rest.split('`').next())
    {
        return match missing {
            "version" => "advanced.lowResStart.version".to_owned(),
            "k" => "advanced.lowResStart.k".to_owned(),
            "scale" => "advanced.lowResStart.scale".to_owned(),
            _ => "advanced.lowResStart".to_owned(),
        };
    }
    let trimmed = raw_path.trim_matches('.');
    if trimmed.is_empty() {
        return "advanced.lowResStart".to_owned();
    }
    let head = trimmed.split(['.', '[']).next().unwrap_or_default();
    match head {
        "version" => "advanced.lowResStart.version".to_owned(),
        "k" => "advanced.lowResStart.k".to_owned(),
        "scale" => "advanced.lowResStart.scale".to_owned(),
        _ => "advanced.lowResStart".to_owned(),
    }
}

/// Strictly decode and range-check a raw JSON value as [`LowResStartWireConfig`], rejecting unknown
/// fields, unsupported versions, non-positive `k`, or out-of-range `scale` without clamping.
pub fn parse_low_res_start_wire_value(
    value: &Value,
) -> Result<LowResStartWireConfig, ValidationRefusal> {
    if !value.is_object() {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart",
            format!("advanced.lowResStart must be an object, got {value}"),
        ));
    }
    let wire = serde_path_to_error::deserialize::<_, LowResStartWireConfig>(value.clone())
        .map_err(|error| {
            let inner = error.inner().to_string();
            let field = normalize_serde_path(&error.path().to_string(), &inner);
            ValidationRefusal::new(field, format!("advanced.lowResStart: {inner}"))
        })?;
    wire.validate_bounds()?;
    Ok(wire)
}

impl LowResStartWireConfig {
    pub fn validate_bounds(&self) -> Result<(), ValidationRefusal> {
        if self.version != LOW_RES_START_VERSION {
            return Err(ValidationRefusal::new(
                "advanced.lowResStart.version",
                format!(
                    "advanced.lowResStart.version must be {LOW_RES_START_VERSION} (got {})",
                    self.version
                ),
            ));
        }
        if self.k == 0 {
            return Err(ValidationRefusal::new(
                "advanced.lowResStart.k",
                "advanced.lowResStart.k must be >= 1",
            ));
        }
        let narrowed = self.scale as f32;
        if !self.scale.is_finite()
            || !narrowed.is_finite()
            || !(LOW_RES_START_MIN_SCALE..=LOW_RES_START_MAX_SCALE).contains(&self.scale)
        {
            return Err(ValidationRefusal::new(
                "advanced.lowResStart.scale",
                format!(
                    "advanced.lowResStart.scale must be in [{LOW_RES_START_MIN_SCALE}, {LOW_RES_START_MAX_SCALE}] without clamping (got {})",
                    self.scale
                ),
            ));
        }
        Ok(())
    }
}

/// Quantize `(full_width, full_height)` by `scale` onto `legal_quantum` (`floor((full * scale) / q) * q`)
/// and enforce `low_w >= min_dim`, `low_h >= min_dim`, `low_w < full_width`, `low_h < full_height`
/// without clamping.
pub fn quantize_low_res_dimensions(
    full_width: u32,
    full_height: u32,
    scale: f64,
    legal_quantum: u32,
    min_dim: u32,
) -> Result<(u32, u32), ValidationRefusal> {
    if legal_quantum == 0
        || !full_width.is_multiple_of(legal_quantum)
        || !full_height.is_multiple_of(legal_quantum)
    {
        return Err(ValidationRefusal::new(
            "width",
            format!(
                "target resolution {full_width}x{full_height} must be a multiple of {legal_quantum} for Low Res Start"
            ),
        ));
    }
    let scale_f32 = scale as f32;
    let q_f32 = legal_quantum as f32;
    let low_w = (((full_width as f32 * scale_f32) / q_f32).floor() as u32) * legal_quantum;
    let low_h = (((full_height as f32 * scale_f32) / q_f32).floor() as u32) * legal_quantum;
    if low_w < min_dim || low_h < min_dim {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart.scale",
            format!(
                "advanced.lowResStart.scale {scale} quantizes {full_width}x{full_height} to {low_w}x{low_h}, below minimum dimension {min_dim}x{min_dim}"
            ),
        ));
    }
    if low_w >= full_width || low_h >= full_height {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart.scale",
            format!(
                "advanced.lowResStart.scale {scale} quantizes {full_width}x{full_height} to {low_w}x{low_h}, which must be strictly smaller than {full_width}x{full_height}"
            ),
        ));
    }
    Ok((low_w, low_h))
}

/// PiD super-resolves the sampler latent by a FIXED 4x (`mlx_gen_pid` `sr_scale`, baked into every
/// released student), so the *output* image is always `effective_base * 4`. `advanced.pidTarget`
/// picks which tier that `base * 4` lands on (`SW-7221`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PidOutputTier {
    /// ~2048-px-ceiling output: the effective base long side is capped to 512 (`* 4 = 2048`).
    Res2k,
    /// `base * 4` at the requested base, untouched — the default behavior.
    Res4k,
}

const PID_SR_SCALE: u32 = 4;
const PID_DIM_MULTIPLE: u32 = 32;

/// Map a SceneWorks image model id to its PiD latent-space backbone, or `None` when the model has
/// no PiD backbone (`SW-7221`).
pub fn pid_backbone_for(model: &str) -> Option<&'static str> {
    match model {
        "qwen_image"
        | "qwen_image_edit"
        | "qwen_image_edit_2509"
        | "qwen_image_edit_2511"
        | "qwen_image_edit_2511_lightning"
        | "krea_2_turbo"
        | "krea_2_raw" => Some("qwenimage"),
        "flux_dev" | "flux_schnell" | "pulid_flux_dev" | "chroma1_hd" | "chroma1_base"
        | "chroma1_flash" | "z_image_turbo" | "z_image_edit" => Some("flux"),
        "flux2_dev"
        | "flux2_klein_9b"
        | "flux2_klein_9b_kv"
        | "flux2_klein_9b_true_v2"
        | "ideogram_4"
        | "ideogram_4_turbo" => Some("flux2"),
        "sdxl"
        | "realvisxl"
        | "realvisxl_lightning"
        | "kolors"
        | "instantid_realvisxl"
        | "illustrious_xl_v1"
        | "illustrious_xl_v2" => Some("sdxl"),
        _ => None,
    }
}

/// Resolve the requested PiD output tier from an optional `advanced.pidTarget` string (`SW-7221`).
/// Default + any unrecognized value => `PidOutputTier::Res4k`; only an explicit `"2k"` opts down.
pub fn pid_output_tier_from_str(target: Option<&str>) -> PidOutputTier {
    match target.map(str::trim) {
        Some(tier) if tier.eq_ignore_ascii_case("2k") => PidOutputTier::Res2k,
        _ => PidOutputTier::Res4k,
    }
}

/// The effective base (pre-super-resolve) dimensions to hand the engine so PiD's `base * 4` output
/// lands on `tier` (`SW-7221`). Shared across Studio/API validation (`sceneworks-options`), core
/// request resolution (`sceneworks-core`), and worker execution (`sceneworks-worker`).
pub fn pid_effective_dims(
    width: u32,
    height: u32,
    use_pid: bool,
    tier: PidOutputTier,
) -> (u32, u32) {
    if !use_pid || tier == PidOutputTier::Res4k {
        return (width, height);
    }
    let base_cap = 2048 / PID_SR_SCALE;
    let longest = width.max(height);
    if longest <= base_cap {
        return (width, height);
    }
    let scale = f64::from(base_cap) / f64::from(longest);
    let snap = |v: u32| {
        let scaled = (f64::from(v) * scale).round();
        let rounded = (scaled / f64::from(PID_DIM_MULTIPLE)).round() as u32 * PID_DIM_MULTIPLE;
        rounded.max(256)
    };
    (snap(width), snap(height))
}

/// Whether `advanced` or `entry` proves that PiD decode weights are bound or active for this
/// payload (`SW-7221`). When PiD checkpoint or Gemma snapshots are absent on disk, the worker's
/// `resolve_pid_weights` returns `None` and execution falls back to the native VAE at the
/// requested base dimensions; static pre-weight-resolution validation therefore reduces base
/// dimensions only when PiD activation is confirmed (bound portable aux paths or an explicit
/// `pidActive` fact, or via [`requested_low_res_start_with_pid_active`]).
pub fn pid_bound_in_payload(advanced: &JsonObject, entry: &JsonObject) -> bool {
    let bound_in_aux = advanced
        .get("__portableAuxPaths")
        .and_then(Value::as_object)
        .is_some_and(|aux| {
            aux.get("pid_checkpoint")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
                && aux
                    .get("pid_gemma")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
        });
    let active_in_entry = entry.get("pidActive").and_then(Value::as_bool) == Some(true)
        || entry
            .get("optionRouteFacts")
            .and_then(|facts| facts.get("pidActive"))
            .and_then(Value::as_bool)
            == Some(true);
    bound_in_aux || active_in_entry
}

/// Resolve the effective base dimensions `(width, height)` for `lowResStart` validation on a raw
/// option map, accounting for PiD base reduction when `usePid` is requested and PiD is effectively
/// active (`pid_active`) on a PiD-eligible model (`SW-7221`).
pub fn effective_base_dimensions_for_low_res_start(
    model: &str,
    width: u32,
    height: u32,
    advanced: &JsonObject,
    pid_active: bool,
) -> (u32, u32) {
    let use_pid = pid_active
        && pid_backbone_for(model).is_some()
        && advanced.get("usePid").is_some_and(crate::legacy_image_flag);
    let tier = pid_output_tier_from_str(advanced.get("pidTarget").and_then(Value::as_str));
    pid_effective_dims(width, height, use_pid, tier)
}

/// Validate a parsed img2img `strength` value (finite number in `[0.0, 1.0]`, without clamping)
/// (`SW-7220`).
pub fn validate_img2img_strength_value(
    strength: f64,
    field: &'static str,
) -> Result<f64, ValidationRefusal> {
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(ValidationRefusal::new(
            field,
            format!(
                "{field} must be in [0.0, 1.0] without clamping when Low Res Start is active (got {strength})"
            ),
        ));
    }
    Ok(strength)
}

/// Resolve the raw img2img strength carrier across `advanced.strength` (preferred) and top-level
/// `strength` (`SW-7220`).
pub fn resolve_raw_img2img_strength(
    payload: &JsonObject,
    advanced: &JsonObject,
) -> Result<Option<f64>, ValidationRefusal> {
    let Some(v) = advanced
        .get("strength")
        .filter(|v| !v.is_null())
        .or_else(|| payload.get("strength").filter(|v| !v.is_null()))
    else {
        return Ok(None);
    };
    let strength = v
        .as_f64()
        .or_else(|| v.as_str()?.trim().parse::<f64>().ok())
        .ok_or_else(|| {
            ValidationRefusal::new(
                "advanced.strength",
                "advanced.strength must be a finite number in [0.0, 1.0]",
            )
        })?;
    validate_img2img_strength_value(strength, "advanced.strength").map(Some)
}

/// Compute the executed step count `M` after img2img strength truncation (`§6.13`, `SW-7220`).
pub fn executed_steps_after_img2img_strength(
    num_steps: u32,
    has_source: bool,
    authored_strength: Option<f64>,
) -> u32 {
    if has_source {
        let s = authored_strength.unwrap_or(0.5) as f32;
        let init_time_step = if s > 0.0 {
            ((num_steps as f32 * s) as u32).max(1)
        } else {
            0
        };
        num_steps.saturating_sub(init_time_step)
    } else {
        num_steps
    }
}

/// Resolve the executed step count `M` after img2img strength truncation (`§6.13`, `SW-7220`).
pub fn resolve_executed_steps(
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<u32, ValidationRefusal> {
    let default_steps = entry
        .get("defaults")
        .and_then(|d| d.get("steps"))
        .and_then(Value::as_u64)
        .or_else(|| {
            entry
                .get("feature_details")
                .and_then(|d| d.pointer("/low_res_start/parameter_schema/k/default_executed_steps"))
                .and_then(Value::as_u64)
        })
        .and_then(|steps| u32::try_from(steps).ok())
        .unwrap_or(match model {
            "flux_schnell" | "flux1_schnell" => 4,
            _ => 28,
        });
    let first_chained_pass = advanced
        .get(crate::chained_denoise_passes::CHAINED_DENOISE_PASSES_KEY)
        .filter(|v| !v.is_null())
        .and_then(|v| v.get("passes"))
        .and_then(Value::as_array)
        .and_then(|passes| passes.first())
        .and_then(Value::as_object);
    let first_chained_pass_steps = first_chained_pass
        .and_then(|pass| pass.get("steps"))
        .and_then(Value::as_u64)
        .filter(|steps| *steps > 0)
        .and_then(|steps| u32::try_from(steps).ok());
    let num_steps = first_chained_pass_steps
        .or_else(|| crate::limits::requested_steps(advanced))
        .unwrap_or(default_steps);

    let has_source = (has_nonempty_str(payload, "sourceAssetId")
        && route_admits_source_asset_for_plain_img2img(model))
        || (has_nonempty_str(payload, "referenceAssetId")
            && route_uses_reference_asset_for_plain_img2img(model, payload, advanced, entry));
    let authored_strength = resolve_raw_img2img_strength(payload, advanced)?;
    if first_chained_pass.is_some() {
        // Under chained_denoise_passes, pass 0 executes `pass.steps` (or the request/default
        // steps when pass 0 omits `steps`) via ComfyUI fresh-schedule expansion rather than
        // truncating `num_steps` by top-level img2img `strength`.
        return Ok(num_steps);
    }
    Ok(executed_steps_after_img2img_strength(
        num_steps,
        has_source,
        authored_strength,
    ))
}

/// Whether `model` supports ordinary single-source img2img (`§6.13`) via `sourceAssetId` in
/// `text_to_image` / `image_generation` mode on the worker generic lane.
pub fn route_admits_source_asset_for_plain_img2img(model: &str) -> bool {
    matches!(
        model,
        "flux_schnell"
            | "flux_dev"
            | "flux2_dev"
            | "flux2_klein_9b"
            | "flux2_klein_9b_kv"
            | "flux2_klein_9b_true_v2"
            | "sd3_5_large"
            | "sd3_5_large_turbo"
            | "sd3_5_medium"
            | "sana_1600m"
            | "z_image"
            | "z_image_turbo"
            | "kolors"
            | "sdxl"
            | "realvisxl"
            | "illustrious_xl_v1"
            | "illustrious_xl_v2"
    )
}

/// Whether a single `referenceAssetId` on `model` represents a plain img2img initial source image
/// rather than pass-0 reference, IP-Adapter, identity, or multi-source conditioning (`SW-6946`).
pub fn route_admits_reference_asset_for_plain_img2img(
    model: &str,
    entry: &JsonObject,
    has_source_asset_id: bool,
    has_ip_adapter_repo: bool,
    reference_strength: Option<f64>,
) -> bool {
    let family = entry
        .get("family")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if family == "flux"
        || matches!(
            model,
            "flux_dev"
                | "flux_schnell"
                | "flux1_dev"
                | "flux1_schnell"
                | "flux2_dev"
                | "pulid_flux_dev"
        )
        || model.starts_with("flux1_")
        || model.starts_with("flux3")
        || model.contains("ip_adapter")
        || model.contains("kontext")
        || model.contains("edit")
        || model.contains("fill")
        || model.contains("redux")
        || model.contains("inpaint")
        || has_ip_adapter_repo
        || has_source_asset_id
        || reference_strength.is_some_and(|strength| !strength.is_finite() || strength > 0.0)
    {
        return false;
    }
    if let Some(ui_img2img) = entry
        .get("ui")
        .and_then(|ui| ui.get("img2img"))
        .and_then(Value::as_bool)
    {
        return ui_img2img;
    }
    matches!(
        model,
        "sd3_5_medium"
            | "sd3_5_large"
            | "sd3_5_large_turbo"
            | "flux2_klein_4b"
            | "flux2_klein_9b"
            | "flux2_klein_9b_kv"
            | "flux2_klein_9b_true_v2"
            | "z_image_turbo"
            | "z_image"
            | "sana_1600m"
            | "sana_1_6b"
            | "sana_sprint_1600m"
            | "sana_sprint_1_6b"
            | "krea_2_turbo"
            | "krea_2_raw"
    )
}

fn parse_reference_strength(advanced: &JsonObject) -> Option<f64> {
    let raw = advanced.get("referenceStrength").filter(|v| !v.is_null())?;
    Some(
        raw.as_f64()
            .or_else(|| raw.as_str()?.trim().parse::<f64>().ok())
            .unwrap_or(f64::NAN),
    )
}

fn route_uses_reference_asset_for_plain_img2img(
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> bool {
    route_admits_reference_asset_for_plain_img2img(
        model,
        entry,
        has_nonempty_str(payload, "sourceAssetId"),
        has_nonempty_str(advanced, "ipAdapterRepo"),
        parse_reference_strength(advanced),
    )
}

fn has_nonempty_str(map: &JsonObject, key: &str) -> bool {
    map.get(key)
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
}

fn has_nonempty_array(map: &JsonObject, key: &str) -> bool {
    map.get(key)
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
}

fn has_nonnull(map: &JsonObject, key: &str) -> bool {
    map.get(key).is_some_and(|v| !v.is_null())
}

/// Validate `advanced.lowResStart` on a request payload against `entry["features"]["low_res_start"]`,
/// executed step count `M` (after img2img strength truncation), target geometry, and pass-0
/// conditioning exclusions (`FEAT-1`, `PIPE-2`, `E5`).
///
/// Static validation before weight resolution only applies PiD 2K base-dimension reduction when
/// PiD activation is bound/confirmed in `advanced` or `entry` ([`pid_bound_in_payload`]); callers
/// that have resolved whether PiD weights are present on disk use
/// [`requested_low_res_start_with_pid_active`] (`SW-7221`).
pub fn requested_low_res_start(
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<LowResStartResolved>, ValidationRefusal> {
    requested_low_res_start_with_pid_active(
        model,
        payload,
        advanced,
        entry,
        pid_bound_in_payload(advanced, entry),
    )
}

/// Validate `advanced.lowResStart` with an explicit effective PiD activation flag (`pid_active`)
/// shared with worker weight resolution (`resolve_pid_weights`) (`SW-7221`).
pub fn requested_low_res_start_with_pid_active(
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
    pid_active: bool,
) -> Result<Option<LowResStartResolved>, ValidationRefusal> {
    let Some(raw) = advanced
        .get(LOW_RES_START_KEY)
        .filter(|v| !v.is_null() && *v != &Value::Bool(false))
    else {
        return Ok(None);
    };
    let route_supports = entry
        .get("features")
        .and_then(|f| f.get("low_res_start"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !route_supports {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart",
            "The selected model route does not support Low Res Start.",
        ));
    }
    let wire = parse_low_res_start_wire_value(raw)?;

    if advanced
        .get("phases")
        .is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()))
    {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart",
            "Low Res Start cannot be combined with multi-phase sampling (advanced.phases).",
        ));
    }

    let mode = payload
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("text_to_image");
    if !matches!(mode, "text_to_image" | "image_generation") {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart",
            format!(
                "Low Res Start is only supported for text-to-image or ordinary single-source img2img, not mode '{mode}'."
            ),
        ));
    }

    let disallow_source_asset_id = has_nonempty_str(payload, "sourceAssetId")
        && !route_admits_source_asset_for_plain_img2img(model);
    let disallow_reference_asset_id = has_nonempty_str(payload, "referenceAssetId")
        && !route_uses_reference_asset_for_plain_img2img(model, payload, advanced, entry);
    let has_forbidden_conditioning = disallow_source_asset_id
        || disallow_reference_asset_id
        || has_nonempty_array(payload, "referenceAssetIds")
        || has_nonempty_array(payload, "sourceAssetIds")
        || has_nonempty_str(payload, "maskAssetId")
        || has_nonempty_str(payload, "characterId")
        || has_nonempty_str(payload, "characterLookId")
        || has_nonempty_array(payload, "controls")
        || has_nonempty_array(payload, "controlnets")
        || has_nonempty_array(advanced, "poses")
        || has_nonempty_str(advanced, "controlImage")
        || has_nonempty_str(advanced, "controlMode")
        || has_nonnull(advanced, "controlWeights")
        || has_nonempty_str(advanced, "ipAdapterRepo");
    if has_forbidden_conditioning {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart",
            "Low Res Start cannot be combined with pass-0 edit, reference, IP-Adapter, identity, or control conditioning.",
        ));
    }

    if low_res_start_is_text_to_image_only(entry)
        && (has_nonempty_str(payload, "sourceAssetId")
            || has_nonempty_str(payload, "referenceAssetId")
            || has_nonnull(
                advanced,
                crate::chained_denoise_passes::CHAINED_DENOISE_PASSES_KEY,
            ))
    {
        return Err(ValidationRefusal::new(
            "advanced.lowResStart",
            "Low Res Start on Krea 2 cannot be combined with a reference image or chained denoise passes.",
        ));
    }

    let executed_steps = resolve_executed_steps(model, payload, advanced, entry)?;
    validate_low_res_start_k(entry, wire.k, executed_steps)?;

    let (def_w, def_h) = crate::image_request::default_resolution(entry).unwrap_or((1024, 1024));
    let authored_width = crate::image_request::unsigned_or(payload.get("width"), def_w);
    let authored_height = crate::image_request::unsigned_or(payload.get("height"), def_h);
    let (full_width, full_height) = effective_base_dimensions_for_low_res_start(
        model,
        authored_width,
        authored_height,
        advanced,
        pid_active,
    );
    let (low_width, low_height) = quantize_low_res_dimensions(
        full_width,
        full_height,
        wire.scale,
        LOW_RES_START_QUANTUM,
        LOW_RES_START_MIN_DIM,
    )?;

    Ok(Some(LowResStartResolved {
        version: wire.version,
        k: wire.k,
        scale: wire.scale as f32,
        executed_steps,
        low_width,
        low_height,
        full_width,
        full_height,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn flux_dev_entry() -> JsonObject {
        json!({
            "id": "flux_dev",
            "family": "flux",
            "defaults": {
                "steps": 28,
                "resolution": "1024x1024"
            },
            "features": {
                "low_res_start": true
            }
        })
        .as_object()
        .unwrap()
        .clone()
    }

    #[test]
    fn krea_2_switches_by_the_middle_and_is_text_to_image_only() {
        let entry = json!({
            "id": "imported_krea",
            "family": "krea_2",
            "ui": { "img2img": true },
            "defaults": { "steps": 8, "resolution": "1664x2496" },
            "features": { "low_res_start": true }
        });
        let entry = entry.as_object().unwrap();
        let resolve = |steps: u32, k: u32, extra: Value| {
            let mut payload = json!({
                "mode": "text_to_image",
                "advanced": {
                    "steps": steps,
                    "lowResStart": { "version": 1, "k": k, "scale": 0.5 }
                }
            });
            for (key, value) in extra.as_object().unwrap() {
                payload[key] = value.clone();
            }
            let payload = payload.as_object().unwrap().clone();
            let advanced = payload["advanced"].as_object().unwrap().clone();
            requested_low_res_start("imported_krea", &payload, &advanced, entry)
        };
        for (steps, k, accepted) in [(8, 4, true), (8, 5, false), (10, 5, true), (10, 6, false)] {
            let result = resolve(steps, k, json!({}));
            assert_eq!(result.is_ok(), accepted, "switch at {k} of {steps}");
            if let Err(error) = result {
                assert_eq!(error.field, "advanced.lowResStart.k");
            }
        }
        for source in ["sourceAssetId", "referenceAssetId"] {
            let error = resolve(8, 2, json!({ source: "asset" })).unwrap_err();
            assert_eq!(error.field, "advanced.lowResStart", "{source}");
        }
    }

    #[test]
    fn validates_wire_bounds_and_quantization_without_clamping() {
        let entry = flux_dev_entry();
        let payload = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 8,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let adv = payload["advanced"].as_object().unwrap();
        let resolved = requested_low_res_start("flux_dev", &payload, adv, &entry)
            .expect("valid lowResStart")
            .expect("present");
        assert_eq!(resolved.k, 3);
        assert_eq!(resolved.executed_steps, 8);
        assert_eq!((resolved.low_width, resolved.low_height), (512, 512));
        assert_eq!((resolved.full_width, resolved.full_height), (1024, 1024));

        // Non-power-of-two scale quantizes via floor((full * scale) / 16) * 16:
        // floor((1024 * 0.35) / 16) * 16 = floor(358.4 / 16) * 16 = 22 * 16 = 352.
        let (lw, lh) = quantize_low_res_dimensions(1024, 1024, 0.35, 16, 256).unwrap();
        assert_eq!((lw, lh), (352, 352));

        // Scale out of [0.25, 0.9] is refused, never clamped.
        for bad_scale in [0.2, 0.249, 0.91, 1.0] {
            let err = parse_low_res_start_wire_value(
                &json!({ "version": 1, "k": 2, "scale": bad_scale }),
            )
            .unwrap_err();
            assert_eq!(err.field, "advanced.lowResStart.scale");
        }

        // Quantized dimension below 256 is refused (e.g. 512 * 0.45 = 230.4 -> 224 < 256).
        let err = quantize_low_res_dimensions(512, 512, 0.45, 16, 256).unwrap_err();
        assert_eq!(err.field, "advanced.lowResStart.scale");

        // k >= M is refused.
        let bad_k_payload = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 4,
                "lowResStart": { "version": 1, "k": 4, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let err = requested_low_res_start(
            "flux_dev",
            &bad_k_payload,
            bad_k_payload["advanced"].as_object().unwrap(),
            &entry,
        )
        .unwrap_err();
        assert_eq!(err.field, "advanced.lowResStart.k");
    }

    #[test]
    fn img2img_strength_truncates_executed_steps_m_and_refuses_k_at_or_above_m() {
        let entry = flux_dev_entry();
        // 8 steps with strength 0.5 -> init_time_step = 4 -> M = 4 executed steps.
        // k = 3 is valid (1 <= 3 < 4), k = 4 is refused.
        let valid_img2img = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "sourceAssetId": "src_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 8,
                "strength": 0.5,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let resolved = requested_low_res_start(
            "flux_dev",
            &valid_img2img,
            valid_img2img["advanced"].as_object().unwrap(),
            &entry,
        )
        .expect("valid img2img lowResStart")
        .expect("present");
        assert_eq!(resolved.executed_steps, 4);
        assert_eq!(resolved.k, 3);

        let invalid_img2img = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "sourceAssetId": "src_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 8,
                "strength": 0.5,
                "lowResStart": { "version": 1, "k": 4, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let err = requested_low_res_start(
            "flux_dev",
            &invalid_img2img,
            invalid_img2img["advanced"].as_object().unwrap(),
            &entry,
        )
        .unwrap_err();
        assert_eq!(err.field, "advanced.lowResStart.k");
    }

    #[test]
    fn refuses_phases_and_pass0_reference_or_control_conditioning() {
        let entry = flux_dev_entry();
        for (label, extra_top, extra_adv) in [
            ("phases", json!({}), json!({ "phases": [{ "steps": 4 }] })),
            (
                "referenceAssetId",
                json!({ "referenceAssetId": "ref_1" }),
                json!({}),
            ),
            (
                "referenceAssetIds",
                json!({ "referenceAssetIds": ["ref_1"] }),
                json!({}),
            ),
            ("maskAssetId", json!({ "maskAssetId": "mask_1" }), json!({})),
            ("characterId", json!({ "characterId": "char_1" }), json!({})),
            ("poses", json!({}), json!({ "poses": [{}] })),
            (
                "controlImage",
                json!({}),
                json!({ "controlImage": "ctrl_1" }),
            ),
            ("controlMode", json!({}), json!({ "controlMode": "canny" })),
            (
                "controlWeights",
                json!({}),
                json!({ "controlWeights": { "overlayId": "ov_1" } }),
            ),
            (
                "ipAdapterRepo",
                json!({}),
                json!({ "ipAdapterRepo": "XLabs-AI/flux-ip-adapter" }),
            ),
            (
                "edit_image mode",
                json!({ "mode": "edit_image", "sourceAssetId": "src_1" }),
                json!({}),
            ),
            (
                "character_image mode",
                json!({ "mode": "character_image" }),
                json!({}),
            ),
        ] {
            let mut payload = json!({
                "model": "flux_dev",
                "mode": "text_to_image",
                "width": 1024,
                "height": 1024,
                "advanced": {
                    "steps": 8,
                    "lowResStart": { "version": 1, "k": 2, "scale": 0.5 }
                }
            });
            for (k, v) in extra_top.as_object().unwrap() {
                payload[k] = v.clone();
            }
            for (k, v) in extra_adv.as_object().unwrap() {
                payload["advanced"][k] = v.clone();
            }
            let obj = payload.as_object().unwrap();
            let err = requested_low_res_start(
                "flux_dev",
                obj,
                obj["advanced"].as_object().unwrap(),
                &entry,
            )
            .expect_err(label);
            assert_eq!(err.field, "advanced.lowResStart", "{label}");
        }

        // Catalog-backed request with both defaults.steps=28 and feature_details.low_res_start.parameter_schema.k.default_executed_steps=25
        // prefers defaults.steps=28 when advanced.steps is omitted, accepting K=27:
        let mut catalog_entry = flux_dev_entry();
        catalog_entry.insert(
            "feature_details".into(),
            json!({
                "low_res_start": {
                    "parameter_schema": {
                        "k": {
                            "default_executed_steps": 25
                        }
                    }
                }
            }),
        );
        let k27_payload = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "lowResStart": { "version": 1, "k": 27, "scale": 0.5 }
            }
        });
        let k27_obj = k27_payload.as_object().unwrap();
        let resolved_k27 = requested_low_res_start(
            "flux_dev",
            k27_obj,
            k27_obj["advanced"].as_object().unwrap(),
            &catalog_entry,
        )
        .expect("K=27 with no step override must succeed against defaults.steps=28")
        .expect("low_res_start active");
        assert_eq!(resolved_k27.k, 27);
        assert_eq!(resolved_k27.executed_steps, 28);
    }

    #[test]
    fn sw_7220_top_level_strength_resolves_identically_to_advanced_strength() {
        let entry = flux_dev_entry();
        // 8 steps, top-level strength 0.25 -> init_time_step = 2 -> executed_steps = 6 -> K=5 is valid!
        let top_level_payload = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "sourceAssetId": "src_1",
            "strength": 0.25,
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 8,
                "lowResStart": { "version": 1, "k": 5, "scale": 0.5 }
            }
        });
        let top_obj = top_level_payload.as_object().unwrap();
        let resolved_top = requested_low_res_start(
            "flux_dev",
            top_obj,
            top_obj["advanced"].as_object().unwrap(),
            &entry,
        )
        .expect("top-level strength 0.25 with 8 steps and K=5 must be valid")
        .expect("present");
        assert_eq!(resolved_top.executed_steps, 6);
        assert_eq!(resolved_top.k, 5);
    }

    #[test]
    fn sw_7221_use_pid_2k_validates_low_res_start_against_pid_effective_base_dimensions() {
        let entry = flux_dev_entry();
        // 1024x1024 with usePid: true and pidTarget: "2k" reduces effective base to 512x512 when PiD is active.
        // At scale 0.25, 512 * 0.25 = 128 < 256 -> refused when PiD is active!
        let pid_2k_too_small = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 8,
                "usePid": true,
                "pidTarget": "2k",
                "lowResStart": { "version": 1, "k": 3, "scale": 0.25 }
            }
        });
        let obj = pid_2k_too_small.as_object().unwrap();
        let err = requested_low_res_start_with_pid_active(
            "flux_dev",
            obj,
            obj["advanced"].as_object().unwrap(),
            &entry,
            true,
        )
        .expect_err("1024x1024 with active PiD 2k and scale=0.25 must be refused");
        assert_eq!(err.field, "advanced.lowResStart.scale");
        assert!(
            err.detail.contains("512x512 to 128x128"),
            "unexpected detail: {}",
            err.detail
        );

        // When PiD weights are absent (pid_active = false, or unbound static payload), execution
        // falls back to native VAE at 1024x1024 -> scale 0.25 produces a valid 256x256 grid:
        let fallback_resolved = requested_low_res_start(
            "flux_dev",
            obj,
            obj["advanced"].as_object().unwrap(),
            &entry,
        )
        .expect("missing-checkpoint fallback to native VAE at 1024x1024 must remain valid")
        .expect("present");
        assert_eq!(
            (fallback_resolved.low_width, fallback_resolved.low_height),
            (256, 256)
        );
        assert_eq!(
            (fallback_resolved.full_width, fallback_resolved.full_height),
            (1024, 1024)
        );

        // When portable aux paths bind pid_checkpoint + pid_gemma, static requested_low_res_start
        // also recognizes PiD as active and refuses 128x128:
        let mut bound_payload = pid_2k_too_small.clone();
        bound_payload["advanced"]["__portableAuxPaths"] = json!({
            "pid_checkpoint": "/tmp/pid_flux",
            "pid_gemma": "/tmp/gemma"
        });
        let bound_obj = bound_payload.as_object().unwrap();
        let bound_err = requested_low_res_start(
            "flux_dev",
            bound_obj,
            bound_obj["advanced"].as_object().unwrap(),
            &entry,
        )
        .expect_err("bound PiD 2k with scale=0.25 must be refused");
        assert!(bound_err.detail.contains("512x512 to 128x128"));

        // At scale 0.5 with active PiD, 512 * 0.5 = 256 >= 256 -> accepted with 256x256 -> 512x512!
        let pid_2k_valid = json!({
            "model": "flux_dev",
            "mode": "text_to_image",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 8,
                "usePid": true,
                "pidTarget": "2k",
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        });
        let valid_obj = pid_2k_valid.as_object().unwrap();
        let resolved = requested_low_res_start_with_pid_active(
            "flux_dev",
            valid_obj,
            valid_obj["advanced"].as_object().unwrap(),
            &entry,
            true,
        )
        .expect("scale 0.5 on 512x512 PiD 2k base is valid")
        .expect("present");
        assert_eq!((resolved.low_width, resolved.low_height), (256, 256));
        assert_eq!((resolved.full_width, resolved.full_height), (512, 512));
    }

    #[test]
    fn sw_6946_plain_img2img_reference_asset_id_truncates_executed_steps_on_sd3_5_and_flux2() {
        for (model, family) in [
            ("sd3_5_medium", "sd3"),
            ("sd3_5_large", "sd3"),
            ("sd3_5_large_turbo", "sd3"),
            ("flux2_klein_9b", "flux2"),
        ] {
            let entry = json!({
                "id": model,
                "family": family,
                "defaults": {
                    "steps": 28,
                    "resolution": "1024x1024"
                },
                "ui": {
                    "img2img": true
                },
                "features": {
                    "low_res_start": true
                }
            })
            .as_object()
            .unwrap()
            .clone();

            // M3 non-square strength fixture: 1200x700 source -> 1024x768 full target,
            // steps=10, strength=0.4 => start_step=4, M=6, K=3, scale=0.5 => phase-0 512x384.
            let m3_payload = json!({
                "model": model,
                "mode": "text_to_image",
                "referenceAssetId": "src_1200x700",
                "width": 1024,
                "height": 768,
                "advanced": {
                    "steps": 10,
                    "strength": 0.4,
                    "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
                }
            })
            .as_object()
            .unwrap()
            .clone();
            let resolved = requested_low_res_start(
                model,
                &m3_payload,
                m3_payload["advanced"].as_object().unwrap(),
                &entry,
            )
            .expect("M3 plain single-reference img2img lowResStart must succeed")
            .expect("present");
            assert_eq!(resolved.executed_steps, 6, "{model}");
            assert_eq!(resolved.k, 3, "{model}");
            assert_eq!(
                (resolved.low_width, resolved.low_height),
                (512, 384),
                "{model}"
            );
            assert_eq!(
                (resolved.full_width, resolved.full_height),
                (1024, 768),
                "{model}"
            );

            // k >= M (e.g. k = 6 when M = 6 after strength truncation) must be refused:
            let mut k_too_large = m3_payload.clone();
            k_too_large["advanced"]["lowResStart"]["k"] = json!(6);
            let err = requested_low_res_start(
                model,
                &k_too_large,
                k_too_large["advanced"].as_object().unwrap(),
                &entry,
            )
            .expect_err("k == M must be refused after referenceAssetId strength truncation");
            assert_eq!(err.field, "advanced.lowResStart.k", "{model}");

            // Multi-reference array or combined sourceAssetId + referenceAssetId must still be refused:
            let mut multi_ref = m3_payload.clone();
            multi_ref.remove("referenceAssetId");
            multi_ref.insert("referenceAssetIds".into(), json!(["ref_1", "ref_2"]));
            let err = requested_low_res_start(
                model,
                &multi_ref,
                multi_ref["advanced"].as_object().unwrap(),
                &entry,
            )
            .expect_err("referenceAssetIds must be refused");
            assert_eq!(err.field, "advanced.lowResStart", "{model}");

            let mut dual_source = m3_payload.clone();
            dual_source.insert("sourceAssetId".into(), json!("src_other"));
            let err = requested_low_res_start(
                model,
                &dual_source,
                dual_source["advanced"].as_object().unwrap(),
                &entry,
            )
            .expect_err("combined sourceAssetId + referenceAssetId must be refused");
            assert_eq!(err.field, "advanced.lowResStart", "{model}");

            // Positive referenceStrength activates Character Studio identity initialization, which must be refused:
            let mut identity_init = m3_payload.clone();
            identity_init["advanced"]["referenceStrength"] = json!(0.6);
            let err = requested_low_res_start(
                model,
                &identity_init,
                identity_init["advanced"].as_object().unwrap(),
                &entry,
            )
            .expect_err("positive referenceStrength must be refused as identity conditioning");
            assert_eq!(err.field, "advanced.lowResStart", "{model}");
        }

        // Kolors does not set ui.img2img: true; referenceAssetId in text_to_image mode activates
        // IP-Adapter-Plus image prompt conditioning and must be refused with lowResStart:
        let kolors_entry = json!({
            "id": "kolors",
            "family": "kolors",
            "defaults": {
                "steps": 28,
                "resolution": "1024x1024"
            },
            "features": {
                "low_res_start": true
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let kolors_payload = json!({
            "model": "kolors",
            "mode": "text_to_image",
            "referenceAssetId": "ref_ip_adapter",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 10,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let err = requested_low_res_start(
            "kolors",
            &kolors_payload,
            kolors_payload["advanced"].as_object().unwrap(),
            &kolors_entry,
        )
        .expect_err("kolors referenceAssetId activates IP-Adapter-Plus and must be refused");
        assert_eq!(err.field, "advanced.lowResStart");

        // z_image_turbo admits plain referenceAssetId when referenceStrength is absent or 0.0,
        // and refuses it when referenceStrength > 0.0 (Character Studio identity init):
        let z_image_entry = json!({
            "id": "z_image_turbo",
            "family": "z-image",
            "defaults": {
                "steps": 8,
                "resolution": "1024x1024"
            },
            "ui": {
                "img2img": true
            },
            "features": {
                "low_res_start": true
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let z_plain_payload = json!({
            "model": "z_image_turbo",
            "mode": "text_to_image",
            "referenceAssetId": "src_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 8,
                "strength": 0.5,
                "referenceStrength": 0.0,
                "lowResStart": { "version": 1, "k": 2, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let z_resolved = requested_low_res_start(
            "z_image_turbo",
            &z_plain_payload,
            z_plain_payload["advanced"].as_object().unwrap(),
            &z_image_entry,
        )
        .expect("z_image_turbo with referenceStrength 0.0 is plain img2img")
        .expect("present");
        assert_eq!(z_resolved.executed_steps, 4);

        let mut z_identity_payload = z_plain_payload.clone();
        z_identity_payload["advanced"]["referenceStrength"] = json!(0.6);
        let err = requested_low_res_start(
            "z_image_turbo",
            &z_identity_payload,
            z_identity_payload["advanced"].as_object().unwrap(),
            &z_image_entry,
        )
        .expect_err("z_image_turbo with referenceStrength > 0 must be refused");
        assert_eq!(err.field, "advanced.lowResStart");

        // SDXL-family T2I requests omit ui.img2img and use referenceAssetId for IP-Adapter
        // conditioning, while ordinary img2img uses sourceAssetId:
        let sdxl_entry = json!({
            "id": "sdxl",
            "family": "sdxl",
            "defaults": {
                "steps": 25,
                "resolution": "1024x1024"
            },
            "features": {
                "low_res_start": true
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let sdxl_ref_payload = json!({
            "model": "sdxl",
            "mode": "text_to_image",
            "referenceAssetId": "src_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 10,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let err = requested_low_res_start(
            "sdxl",
            &sdxl_ref_payload,
            sdxl_ref_payload["advanced"].as_object().unwrap(),
            &sdxl_entry,
        )
        .expect_err("sdxl T2I referenceAssetId is IP-Adapter conditioning and must be refused");
        assert_eq!(err.field, "advanced.lowResStart");

        let sdxl_source_payload = json!({
            "model": "sdxl",
            "mode": "text_to_image",
            "sourceAssetId": "src_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 10,
                "strength": 0.4,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let sdxl_resolved = requested_low_res_start(
            "sdxl",
            &sdxl_source_payload,
            sdxl_source_payload["advanced"].as_object().unwrap(),
            &sdxl_entry,
        )
        .expect("sdxl sourceAssetId plain img2img remains admitted")
        .expect("present");
        assert_eq!(sdxl_resolved.executed_steps, 6);

        // FLUX.2 Dev routes referenceAssetId to the bespoke flux2_dev_edit token-concatenated
        // edit lane, so referenceAssetId + lowResStart must be refused while sourceAssetId remains
        // admitted for ordinary img2img:
        let flux2_dev_entry = json!({
            "id": "flux2_dev",
            "family": "flux2",
            "defaults": {
                "steps": 28,
                "resolution": "1024x1024"
            },
            "features": {
                "low_res_start": true
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let flux2_dev_ref_payload = json!({
            "model": "flux2_dev",
            "mode": "text_to_image",
            "referenceAssetId": "ref_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 10,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let err = requested_low_res_start(
            "flux2_dev",
            &flux2_dev_ref_payload,
            flux2_dev_ref_payload["advanced"].as_object().unwrap(),
            &flux2_dev_entry,
        )
        .expect_err("flux2_dev referenceAssetId routes to flux2_dev_edit and must be refused");
        assert_eq!(err.field, "advanced.lowResStart");

        let flux2_dev_src_payload = json!({
            "model": "flux2_dev",
            "mode": "text_to_image",
            "sourceAssetId": "src_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 10,
                "strength": 0.4,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let flux2_dev_resolved = requested_low_res_start(
            "flux2_dev",
            &flux2_dev_src_payload,
            flux2_dev_src_payload["advanced"].as_object().unwrap(),
            &flux2_dev_entry,
        )
        .expect("flux2_dev sourceAssetId ordinary img2img remains admitted")
        .expect("present");
        assert_eq!(flux2_dev_resolved.executed_steps, 6);

        // Pure text-to-image routes without ordinary img2img source resolution (e.g. chroma1_hd)
        // must refuse sourceAssetId + lowResStart instead of silently dropping the source:
        let chroma_entry = json!({
            "id": "chroma1_hd",
            "family": "chroma",
            "defaults": {
                "steps": 28,
                "resolution": "1024x1024"
            },
            "features": {
                "low_res_start": true
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let chroma_src_payload = json!({
            "model": "chroma1_hd",
            "mode": "text_to_image",
            "sourceAssetId": "src_1",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 10,
                "strength": 0.4,
                "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let err = requested_low_res_start(
            "chroma1_hd",
            &chroma_src_payload,
            chroma_src_payload["advanced"].as_object().unwrap(),
            &chroma_entry,
        )
        .expect_err(
            "chroma1_hd does not resolve sourceAssetId img2img and must refuse lowResStart",
        );
        assert_eq!(err.field, "advanced.lowResStart");
    }
}
