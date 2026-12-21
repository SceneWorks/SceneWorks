//! Shared, weight-free protocol helpers for the SceneWorks memory adapters (`SW-7068`, `SW-7069`).
//!
//! Backend binaries deliberately return `gated` until every required measurement and lifecycle
//! scenario has actually executed. A successful model call is not silently promoted into a complete
//! calibration record.

mod adapter_common;
pub use adapter_common::*;
pub mod generic_runner;
pub mod native_boundary;
mod protocol_fields;
pub use protocol_fields::*;
pub mod registered_route;

use serde_json::{json, Map, Value};
use std::io::{self, Read};
use std::path::Path;
use std::sync::Mutex;

pub use sceneworks_core::inference_provenance::INFERENCE_REVISION as INFERENCE_PIN;
pub const COMPARISON_OUTPUT_BIAS_PARAMETER: &str = "comparisonOutputBias";
pub const LOAD_SHAPE_EAGER: &str = "eager_materialization";
pub const LOAD_SHAPE_DEFERRED: &str = "deferred_materialization";

pub fn validate_lowercase_sha256(value: &str, label: &str) -> Result<(), String> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(format!("{label} must be 64 lowercase hex characters"));
    }
    Ok(())
}

fn validate_exact_revision(revision: &str) -> Result<(), String> {
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err("artifact revision must be an exact lowercase 40-hex commit".to_owned());
    }
    Ok(())
}

/// Keep the probe's cumulative load+generate peak rather than reconstructing an overall value from
/// independently sampled phase windows.
pub fn validated_cumulative_peak(
    cumulative_overall: u64,
    phase_peaks: [u64; 3],
) -> Result<u64, String> {
    let phase_max = phase_peaks.into_iter().max().unwrap_or(0);
    if cumulative_overall == 0 || cumulative_overall < phase_max {
        return Err(format!(
            "cumulative peak {cumulative_overall} cannot be smaller than phase maximum {phase_max}"
        ));
    }
    Ok(cumulative_overall)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferencePhase {
    Conditioning,
    Denoise,
    Decode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferenceBoundary {
    RendererLoad,
    FirstDenoiseStep,
    Decoding,
}

/// Return the next measurable Candle reference phase for provider progress paths that differ by
/// strategy. Resident exposes only Step/Decoding; staged exposes Renderer/Decoding; higher rungs
/// expose two Renderer boundaries. All three sequences must converge on the same phase lifecycle.
pub fn next_reference_phase(
    phase: ReferencePhase,
    boundary: ReferenceBoundary,
) -> Option<ReferencePhase> {
    match (phase, boundary) {
        (
            ReferencePhase::Conditioning,
            ReferenceBoundary::RendererLoad | ReferenceBoundary::FirstDenoiseStep,
        ) => Some(ReferencePhase::Denoise),
        (
            ReferencePhase::Denoise,
            ReferenceBoundary::RendererLoad | ReferenceBoundary::Decoding,
        ) => Some(ReferencePhase::Decode),
        _ => None,
    }
}

pub fn request_from_stdin() -> Result<Value, String> {
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .map_err(|error| format!("read provider request: {error}"))?;
    serde_json::from_str(&input).map_err(|error| format!("parse provider request JSON: {error}"))
}

/// CPU-only campaign provisioning. Run before constructing a runtime catalog or probing a device.
pub fn provision_ideogram46_affine(request: &Value) -> Result<Value, String> {
    use sceneworks_core::image_request::ideogram46_artifacts::AffineTier;
    use sceneworks_core::model_artifacts::artifact_selection::prepare_ideogram46_affine_pack;
    let tier = match request.get("tier").and_then(Value::as_str) {
        Some("q4") => AffineTier::Q4,
        Some("q8") => AffineTier::Q8,
        _ => return Err("Ideogram affine provisioning requires q4 or q8".to_owned()),
    };
    let directory = |field: &str| {
        let path = request
            .get(field)
            .and_then(Value::as_str)
            .map(std::path::Path::new)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| {
                format!("Ideogram affine provisioning requires an absolute {field} path")
            })?;
        Ok::<_, String>(path)
    };
    prepare_ideogram46_affine_pack(directory("source")?, directory("destination")?, tier)?;
    Ok(json!({ "tier": tier.label(), "verified": true }))
}

/// Prepare Supra2's pinned native bundle with the same converter and digest
/// checks used at install, without constructing a provider or touching a GPU.
pub fn provision_supra2_native(request: &Value) -> Result<Value, String> {
    use gen_core_checkpoint::supra2::{
        convert_pinned_checkpoint, read_pinned_bundle, BundleCheck, FLAN_T5_BASE, SD_VAE,
        SUPRA2_SOURCE,
    };
    use std::path::Path;

    if request.get("tier").and_then(Value::as_str) != Some("bf16") {
        return Err("Supra2 provisioning requires bf16".to_owned());
    }
    let directory = |field: &str| {
        request
            .get(field)
            .and_then(Value::as_str)
            .map(Path::new)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| format!("Supra2 provisioning requires an absolute {field} path"))
    };
    let source = directory("source")?;
    let text_encoder = directory("textEncoder")?;
    let vae = directory("vae")?;
    let destination = directory("destination")?;
    if destination.exists() {
        return Err("Supra2 provisioning requires a new destination".to_owned());
    }
    FLAN_T5_BASE
        .verify(text_encoder)
        .map_err(|error| error.to_string())?;
    SD_VAE.verify(vae).map_err(|error| error.to_string())?;
    convert_pinned_checkpoint(&source.join(SUPRA2_SOURCE.files[0].path), destination)
        .map_err(|error| error.to_string())?;
    read_pinned_bundle(destination, BundleCheck::Digests).map_err(|error| error.to_string())?;
    Ok(json!({ "tier": "bf16", "verified": true }))
}

/// Assemble the dense Candle VACE-Fun artifact using the exact source
/// components named by its native source receipt. Keep directory entries real
/// because the sealed inventory rejects directory symlinks.
pub fn provision_candle_vace_fun(request: &Value) -> Result<Value, String> {
    use std::path::{Path, PathBuf};

    let directory = |field: &str| {
        request
            .get(field)
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| format!("missing absolute {field}"))
    };
    let source = directory("source")?;
    let base = directory("base")?;
    let tokenizer = directory("tokenizer")?;
    let destination = directory("destination")?;
    if !source.ends_with("models--linoyts--Wan2.2-VACE-Fun-14B-diffusers/snapshots/1abfb95801b7bd8f952083ebf80b93448ddb0ce4")
        || !base.ends_with("models--Wan-AI--Wan2.1-T2V-14B-Diffusers/snapshots/38ec498cb3208fb688890f8cc7e94ede2cbd7f68")
        || !tokenizer.ends_with("models--google--umt5-xxl/snapshots/66cb9e7e85526fe440a945569e42c72fb6cbc0ad")
        || destination.exists() {
        return Err("VACE-Fun Candle assembly requires exact pinned components and a new destination".into());
    }
    fn link_file(input: &Path, output: &Path) -> std::io::Result<()> {
        let input = std::fs::canonicalize(input)?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(input, output)?;
        #[cfg(windows)]
        if std::os::windows::fs::symlink_file(&input, output).is_err() {
            std::fs::copy(input, output)?;
        }
        Ok(())
    }
    fn link_directory(input: &Path, output: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(output)?;
        for entry in std::fs::read_dir(input)? {
            let entry = entry?;
            let source = entry.path();
            let target = output.join(entry.file_name());
            if source.is_dir() {
                link_directory(&source, &target)?;
            } else {
                link_file(&source, &target)?;
            }
        }
        Ok(())
    }
    for (root, component) in [
        (&source, "transformer"),
        (&source, "transformer_2"),
        (&base, "text_encoder"),
        (&base, "vae"),
    ] {
        link_directory(&root.join(component), &destination.join(component))
            .map_err(|error| error.to_string())?;
    }
    std::fs::create_dir_all(destination.join("tokenizer")).map_err(|error| error.to_string())?;
    link_file(
        &tokenizer.join("tokenizer.json"),
        &destination.join("tokenizer/tokenizer.json"),
    )
    .map_err(|error| error.to_string())?;
    gen_core_memory_wan::ensure_wan_vace_fun_source_receipt(
        &destination,
        gen_core_memory_wan::WanI2vBackend::Candle,
    )
    .map_err(|error| error.to_string())?;
    Ok(serde_json::json!({ "tier": "assembled", "verified": true }))
}

pub use sceneworks_core::image_request::instantid::instantid_load_spec_fingerprint as instantid_artifact_fingerprint;

/// Provision one native FLUX 3 package through the production converter. The
/// manifest's pinned output bytes and SHA are checked against the conversion receipt.
pub fn provision_flux3_native(
    request: &Value,
    convert: impl FnOnce(
        &gen_core_flux3::native_convert::ConversionSource,
        u32,
        &std::path::Path,
    ) -> Result<gen_core_flux3::conversion::ConversionReceipt, String>,
) -> Result<Value, String> {
    let string = |field: &str| {
        request
            .get(field)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("missing {field}"))
    };
    let source = std::path::PathBuf::from(string("source")?);
    let destination = std::path::PathBuf::from(string("destination")?);
    if !source.is_absolute() || !destination.is_absolute() || destination.exists() {
        return Err(
            "native FLUX 3 conversion requires a new absolute destination and absolute source"
                .into(),
        );
    }
    let tier = string("tier")?;
    let bits = match tier {
        "q4" => 4,
        "q8" => 8,
        _ => return Err("FLUX 3 native conversion requires q4 or q8".into()),
    };
    let source = gen_core_flux3::native_convert::ConversionSource {
        root: source,
        repository: string("repository")?.to_owned(),
        revision: string("revision")?.to_owned(),
    };
    let receipt = convert(&source, bits, &destination)?;
    receipt.validate().map_err(|error| error.to_string())?;
    let output = receipt
        .components
        .iter()
        .find(|component| {
            component.role == gen_core_flux3::conversion::ComponentRole::Dit
                && component.placement == gen_core_flux3::conversion::ComponentPlacement::Owned
        })
        .and_then(|component| component.files.get("model.safetensors"))
        .ok_or_else(|| "FLUX 3 conversion has no owned transformer output receipt".to_owned())?;
    if request.get("weightsBytes").and_then(Value::as_u64) != Some(output.bytes)
        || request.get("weightsSha256").and_then(Value::as_str) != Some(output.sha256.as_str())
    {
        return Err("native FLUX 3 output differs from its pinned manifest identity".into());
    }
    Ok(json!({ "tier": tier, "verified": true }))
}

/// Every scalar quality metric a record can carry, in the order the harness names them.
const QUALITY_METRICS: [&str; 6] = [
    "maximumError",
    "meanError",
    "rootMeanSquareError",
    "maximumErrorThreshold",
    "meanErrorThreshold",
    "rootMeanSquareErrorThreshold",
];

fn required_quality_metrics(status: &str) -> &'static [&'static str] {
    const COMPLETE: [&str; 4] = [
        "maximumError",
        "meanError",
        "maximumErrorThreshold",
        "meanErrorThreshold",
    ];
    match status {
        "runtime_complete" => &QUALITY_METRICS,
        "complete" => &COMPLETE,
        _ => &[],
    }
}

/// Refuse a record whose quality metrics are absent or non-finite before it is filed.
pub fn validate_quality_metrics(response: &Value) -> Result<(), String> {
    let Some(quality) = response.get("quality").and_then(Value::as_object) else {
        return Ok(());
    };
    let status = response
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let required = if quality.get("warmPasses").and_then(Value::as_u64) == Some(0) {
        &[][..]
    } else {
        required_quality_metrics(status)
    };
    for metric in QUALITY_METRICS {
        let Some(value) = quality.get(metric) else {
            if required.contains(&metric) {
                return Err(format!(
                    "a {status} record must carry quality.{metric}; the harness reads it and \
                     refuses the record without it"
                ));
            }
            continue;
        };
        let number = value.as_f64().ok_or_else(|| {
            format!(
                "quality.{metric} must be a nonnegative finite number, got {value} \
                 (a non-finite comparison result serializes to null)"
            )
        })?;
        if !number.is_finite() || number < 0.0 {
            return Err(format!(
                "quality.{metric} must be a nonnegative finite number, got {number}"
            ));
        }
    }
    Ok(())
}

pub fn write_response(response: &Value) -> Result<(), String> {
    validate_quality_metrics(response)?;
    serde_json::to_writer(io::stdout(), response)
        .map_err(|error| format!("write provider response JSON: {error}"))
}

pub fn action(request: &Value) -> Result<&str, String> {
    request
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "provider request.action must be a string".to_owned())
}

pub fn planned(request: &Value) -> Result<&Value, String> {
    request
        .get("planned")
        .ok_or_else(|| "run request is missing planned".to_owned())
}

pub fn strategy_parameters(request: &Value) -> Result<&Map<String, Value>, String> {
    planned(request)?
        .pointer("/strategy/parameters")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.strategy.parameters must be an object".to_owned())
}

pub fn parameter(request: &Value, name: &str) -> Result<u32, String> {
    let value = strategy_parameters(request)?
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("planned.strategy.parameters.{name} must be an integer"))?;
    u32::try_from(value).map_err(|_| format!("planned.strategy.parameters.{name} exceeds u32"))
}

pub fn optional_parameter(request: &Value, name: &str) -> Result<Option<u32>, String> {
    strategy_parameters(request)?
        .get(name)
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| format!("planned.strategy.parameters.{name} must be an integer"))
                .and_then(|value| {
                    u32::try_from(value)
                        .map_err(|_| format!("planned.strategy.parameters.{name} exceeds u32"))
                })
        })
        .transpose()
}

pub fn planned_rung(request: &Value) -> Result<&str, String> {
    planned_str(request, "/strategy/rung")
}

/// One exact parameter tuple as a sweep: every numeric parameter is an axis of one tested value,
/// and a non-numeric one stays in the case without being promoted to an axis.
pub fn exact_tuple_sweep(request: &Value, result: &str) -> Result<Value, String> {
    let parameters = strategy_parameters(request)?;
    let axes = parameters
        .iter()
        .filter_map(|(name, value)| value.as_u64().map(|value| (name, value)))
        .map(|(name, value)| json!({ "parameter": name, "testedValues": [value] }))
        .collect::<Vec<_>>();
    Ok(json!({
        "axes": axes,
        "cases": [{ "parameters": parameters, "result": result }],
        "rangeVerified": false,
    }))
}

pub fn reference_sweep(request: &Value, result: &str) -> Result<Value, String> {
    let parameters = strategy_parameters(request)?;
    let mut numeric = Vec::new();
    for (name, value) in parameters {
        if name == "transformerWindowComponent" {
            match value.as_str() {
                Some("dit" | "text_encoder" | "both") => continue,
                _ => {
                    return Err(
                        "fresh-reference strategy parameter transformerWindowComponent must be dit|text_encoder|both"
                            .to_owned(),
                    );
                }
            }
        }
        let int_value = value.as_u64().ok_or_else(|| {
            format!("fresh-reference strategy parameter {name} must be an unsigned integer")
        })?;
        numeric.push((name, int_value));
    }
    let (axes, cases) = if numeric.is_empty() && parameters.is_empty() {
        (
            Vec::<Value>::new(),
            vec![json!({ "parameters": {}, "result": result })],
        )
    } else {
        (
            numeric
                .iter()
                .map(|(name, value)| json!({ "parameter": name, "testedValues": [value] }))
                .collect(),
            vec![json!({ "parameters": parameters, "result": result })],
        )
    };
    Ok(json!({
        "axes": axes,
        "cases": cases,
        "rangeVerified": false,
    }))
}

pub fn comparison_output_bias(
    parameters: &Map<String, Value>,
    expected_failure: bool,
) -> Result<Option<f64>, String> {
    let bias = parameters
        .get(COMPARISON_OUTPUT_BIAS_PARAMETER)
        .map(|value| {
            value.as_f64().ok_or_else(|| {
                format!(
                    "planned.strategy.parameters.{COMPARISON_OUTPUT_BIAS_PARAMETER} must be a number"
                )
            })
        })
        .transpose()?;
    match (expected_failure, bias) {
        (false, None) => Ok(None),
        (false, Some(_)) => Err(format!(
            "{COMPARISON_OUTPUT_BIAS_PARAMETER} is reserved for an expected-failure case"
        )),
        (true, None) => Err(format!(
            "expected-failure case must declare {COMPARISON_OUTPUT_BIAS_PARAMETER}"
        )),
        (true, Some(value)) if value.is_finite() && value > 0.0 => Ok(Some(value)),
        (true, Some(_)) => Err(format!(
            "planned.strategy.parameters.{COMPARISON_OUTPUT_BIAS_PARAMETER} must be finite and greater than zero"
        )),
    }
}

pub fn max_mean_abs(
    left: &[f32],
    right: &[f32],
    comparison_output_bias: Option<f64>,
) -> Result<(f64, f64), String> {
    if left.len() != right.len() || left.is_empty() {
        return Err(format!(
            "decode output length mismatch: baseline={} tiled={}",
            left.len(),
            right.len()
        ));
    }
    if comparison_output_bias.is_some_and(|bias| !bias.is_finite() || bias <= 0.0) {
        return Err("comparison output bias must be finite and greater than zero".to_owned());
    }
    let mut maximum = 0.0_f64;
    let mut sum = 0.0_f64;
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        if !left.is_finite() || !right.is_finite() {
            return Err(format!(
                "decode output contains a non-finite sample at index {index}"
            ));
        }
        let baseline = f64::from(*left);
        let tiled = f64::from(*right);
        let compared = comparison_output_bias.map_or(tiled, |bias| {
            if tiled >= baseline {
                tiled + bias
            } else {
                tiled - bias
            }
        });
        let difference = (baseline - compared).abs();
        if !compared.is_finite() || !difference.is_finite() {
            return Err(format!(
                "decode comparison produced a non-finite result at index {index}"
            ));
        }
        maximum = maximum.max(difference);
        sum += difference;
        if !sum.is_finite() {
            return Err("decode comparison mean accumulator became non-finite".to_owned());
        }
    }
    let mean = sum / left.len() as f64;
    if !maximum.is_finite() || !mean.is_finite() {
        return Err("decode comparison metrics must be finite".to_owned());
    }
    Ok((maximum, mean))
}

pub fn validate_comparison_shapes(left: &[i32], right: &[i32]) -> Result<(), String> {
    if left != right {
        return Err(format!(
            "decode output shape mismatch: baseline={left:?} tiled={right:?}"
        ));
    }
    Ok(())
}

pub fn expected_failure(request: &Value) -> bool {
    planned(request)
        .ok()
        .and_then(|planned| planned.get("expectedResult").and_then(Value::as_str))
        == Some("failed")
}

pub fn target_geometry(request: &Value) -> Result<(u32, u32), String> {
    let geometry = planned(request)?
        .pointer("/target/geometry")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.target.geometry must be an object".to_owned())?;
    let dimension = |name: &str| {
        geometry
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| format!("planned.target.geometry.{name} must fit u32"))
    };
    Ok((dimension("width")?, dimension("height")?))
}

/// Refuse a non-still geometry before an image route does environment or weight work.
pub fn validate_still_geometry(request: &Value, calibration_label: &str) -> Result<(), String> {
    let geometry = planned(request)?
        .pointer("/target/geometry")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.target.geometry must be an object".to_owned())?;
    for (axis, expected) in [("batch", 1_u64), ("frames", 1_u64)] {
        let actual = geometry
            .get(axis)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("planned.target.geometry.{axis} must be an integer"))?;
        if actual != expected {
            return Err(format!(
                "{calibration_label} requires geometry.{axis} == {expected}, got {actual}"
            ));
        }
    }
    Ok(())
}

// ==== capture lane: how many renders one capture runs (sc-22738) ====================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureLane {
    Image,
    Video,
}

pub const IMAGE_WARM_PASSES: u32 = 2;
pub const VIDEO_WARM_PASSES: u32 = 0;

pub const VIDEO_WARM_PASSES_NOT_RUN: &str = "sc-22738 (2026-09-08): a video capture is ONE \
    measured render; the clean warm control and warm repeat are not run on the video lane. The \
    anchor's phase peaks come from the first render, and the two warm passes cost 2x the render on \
    video (witnessed: scail2_14b:bf16:mlx 8,709 s per three-render capture, wan_2_2_t2v_14b:bf16:mlx \
    13,411 s, wan_2_2_t2v_14b:q4:mlx unfinished at 16,200 s). Output determinism, the warm-peak \
    bound and post-cleanup retention are therefore NOT MEASURED for this record; nothing here is a \
    zero";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturePolicy {
    pub lane: CaptureLane,
    pub warm_passes: u32,
}

impl CapturePolicy {
    pub const fn for_lane(lane: CaptureLane) -> Self {
        Self {
            lane,
            warm_passes: match lane {
                CaptureLane::Image => IMAGE_WARM_PASSES,
                CaptureLane::Video => VIDEO_WARM_PASSES,
            },
        }
    }

    pub const fn renders(self) -> u32 {
        1 + self.warm_passes
    }

    pub fn require_video(self, arm_label: &str) -> Result<Self, String> {
        if self.lane != CaptureLane::Video {
            return Err(format!(
                "{arm_label} is a video arm; the plan declares a single-frame geometry, which is \
                 the image lane"
            ));
        }
        Ok(self)
    }

    pub fn not_run_quality(
        self,
        contract: &str,
        thresholds: (f64, f64, f64),
    ) -> Result<Value, String> {
        if self.warm_passes != 0 {
            return Err(format!(
                "a {:?} capture runs {} warm passes and measures its quality; only a zero-warm-pass \
                 capture may file quality as not_run",
                self.lane, self.warm_passes
            ));
        }
        let (maximum, mean, rms) = thresholds;
        Ok(json!({
            "contract": format!("{contract}; NOT MEASURED: {VIDEO_WARM_PASSES_NOT_RUN}"),
            "result": "not_run",
            "warmPasses": self.warm_passes,
            "maximumErrorThreshold": maximum,
            "meanErrorThreshold": mean,
            "rootMeanSquareErrorThreshold": rms,
        }))
    }

    pub fn not_run_warm_repeat_scenario(self) -> Result<Value, String> {
        if self.warm_passes != 0 {
            return Err(format!(
                "a {:?} capture runs {} warm passes; its warm_repeat scenario is measured, not \
                 not_run",
                self.lane, self.warm_passes
            ));
        }
        Ok(
            json!({ "name": "warm_repeat", "result": "not_run", "reason": VIDEO_WARM_PASSES_NOT_RUN }),
        )
    }
}

pub fn capture_lane(request: &Value) -> Result<CaptureLane, String> {
    let frames = planned(request)?
        .pointer("/target/geometry/frames")
        .and_then(Value::as_u64)
        .ok_or_else(|| "planned.target.geometry.frames must be an integer".to_owned())?;
    if frames == 0 {
        return Err("planned.target.geometry.frames must be positive".to_owned());
    }
    Ok(if frames > 1 {
        CaptureLane::Video
    } else {
        CaptureLane::Image
    })
}

pub fn capture_policy(request: &Value) -> Result<CapturePolicy, String> {
    Ok(CapturePolicy::for_lane(capture_lane(request)?))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderRole {
    Measured,
    Warm(u32),
}

pub fn drive_renders<T, E>(
    policy: CapturePolicy,
    mut render: impl FnMut(RenderRole) -> Result<T, E>,
) -> Result<(T, Vec<T>), E> {
    let measured = render(RenderRole::Measured)?;
    let mut warm = Vec::with_capacity(policy.warm_passes as usize);
    for pass in 1..=policy.warm_passes {
        warm.push(render(RenderRole::Warm(pass))?);
    }
    Ok((measured, warm))
}

pub fn target_overlay(request: &Value) -> Result<String, String> {
    planned(request)?
        .pointer("/target/overlay")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| "planned.target.overlay must be a string".to_owned())
}

pub fn validate_plain_overlay_target(request: &Value, execution_path: &str) -> Result<(), String> {
    let overlay = target_overlay(request)?;
    if overlay == "none" {
        return Ok(());
    }
    Err(format!(
        "calibration target declares overlay {overlay:?}, but {execution_path} only executes the \
         base target; refusing rather than recording false overlay coverage"
    ))
}

pub fn validate_exact_overlay_target(
    request: &Value,
    expected_overlay: &str,
    execution_path: &str,
) -> Result<(), String> {
    let overlay = target_overlay(request)?;
    if overlay == expected_overlay {
        return Ok(());
    }
    Err(format!(
        "calibration target declares overlay {overlay:?}, but {execution_path} executes exactly \
         {expected_overlay:?}; refusing to record the exercised overlay under a different target"
    ))
}

pub fn settle_plain_overlay_scenario(
    request: &Value,
    fragment: &mut Value,
    execution_path: &str,
) -> Result<(), String> {
    validate_plain_overlay_target(request, execution_path)?;
    let scenarios = fragment
        .get_mut("scenarios")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "provider fragment.scenarios must be an array".to_owned())?;
    let overlay_index = scenarios
        .iter()
        .position(|scenario| scenario.get("name").and_then(Value::as_str) == Some("overlay"))
        .ok_or_else(|| "provider fragment is missing the required overlay scenario".to_owned())?;
    scenarios[overlay_index] = json!({
        "name": "overlay",
        "result": "not_applicable",
        "reason": format!(
            "the calibration target declares overlay \"none\"; {execution_path} executes no overlay, so this record has no second resident network to measure"
        ),
    });
    Ok(())
}

pub fn settle_exact_overlay_scenario(
    request: &Value,
    fragment: &mut Value,
    expected_overlay: &str,
    execution_path: &str,
    reason: &str,
) -> Result<(), String> {
    validate_exact_overlay_target(request, expected_overlay, execution_path)?;
    let scenarios = fragment
        .get_mut("scenarios")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "provider fragment.scenarios must be an array".to_owned())?;
    let overlay_index = scenarios
        .iter()
        .position(|scenario| scenario.get("name").and_then(Value::as_str) == Some("overlay"))
        .ok_or_else(|| "provider fragment is missing the required overlay scenario".to_owned())?;
    scenarios[overlay_index] = json!({ "name": "overlay", "result": "passed", "reason": reason });
    Ok(())
}

/// Deterministic RGB gradient at `width x height` for synthetic reference conditioning.
pub fn synthetic_reference_rgb(width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width.max(1) as u64, height.max(1) as u64);
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push((x * 255 / w.max(2).saturating_sub(1).max(1)).min(255) as u8);
            pixels.push((y * 255 / h.max(2).saturating_sub(1).max(1)).min(255) as u8);
            pixels.push((((x + y) * 255) / (w + h).saturating_sub(2).max(1)).min(255) as u8);
        }
    }
    pixels
}

pub fn required_env(name: &str) -> Result<String, String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| format!("required environment variable {name} is not set"))
}

fn catalog_candle_twins() -> &'static std::collections::BTreeSet<(String, String)> {
    static TWINS: std::sync::OnceLock<std::collections::BTreeSet<(String, String)>> =
        std::sync::OnceLock::new();
    TWINS.get_or_init(|| {
        sceneworks_core::registry::builtin_model_specs()
            .filter_map(|spec| {
                let downloads = spec.product.fields.get("downloads")?;
                Some(
                    sceneworks_core::model_artifacts::platform_tiers::candle_twin_repo_pairs(
                        &json!({ "downloads": downloads }),
                    ),
                )
            })
            .flatten()
            .collect()
    })
}

pub fn is_catalog_candle_twin(repository: &str, mlx_repository: &str) -> bool {
    catalog_candle_twins().contains(&(mlx_repository.to_owned(), repository.to_owned()))
}

pub fn host_tier_repository(mlx_repository: &str, tier: &str) -> String {
    host_tier_repository_on(mlx_repository, tier, std::env::consts::OS)
}

pub fn host_tier_repository_on(mlx_repository: &str, tier: &str, os: &str) -> String {
    let packed = sceneworks_core::model_artifacts::platform_tiers::PLATFORM_SPLIT_TIERS
        .contains(&tier.trim().to_ascii_lowercase().as_str());
    if !packed || os == "macos" {
        return mlx_repository.to_owned();
    }
    catalog_candle_twins()
        .iter()
        .find(|(mlx, _)| mlx == mlx_repository)
        .map_or_else(|| mlx_repository.to_owned(), |(_, candle)| candle.clone())
}

fn twin_bound_repository(
    repository: &str,
    expected_repository: &str,
    tier: &str,
) -> Result<String, String> {
    if repository == expected_repository {
        return Ok(expected_repository.to_owned());
    }
    let host = host_tier_repository(expected_repository, tier);
    if repository != host {
        return Err(format!(
            "artifact repository for the {tier} tier on this host must be {expected_repository} or \
             its Candle twin {host}, not {repository}"
        ));
    }
    Ok(host)
}

pub fn validate_artifact_identity(
    repository: &str,
    revision: &str,
    expected_repository: &str,
) -> Result<(), String> {
    let host_twin =
        std::env::consts::OS != "macos" && is_catalog_candle_twin(repository, expected_repository);
    if repository != expected_repository && !host_twin {
        return Err(format!(
            "artifact repository must be the fixed {expected_repository} calibration artifact, \
             not {repository}"
        ));
    }
    validate_exact_revision(revision)
}

pub fn validate_huggingface_snapshot_root(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    variant: &str,
    expected_repository: &str,
) -> Result<(), String> {
    validate_snapshot_suffix(
        canonical_root,
        repository,
        revision,
        Some(variant),
        expected_repository,
    )
}

pub fn validate_huggingface_revision_root(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    expected_repository: &str,
) -> Result<(), String> {
    validate_snapshot_suffix(
        canonical_root,
        repository,
        revision,
        None,
        expected_repository,
    )
}

pub fn validate_huggingface_snapshot_subpath(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    subpath: &[&str],
    expected_repository: &str,
) -> Result<(), String> {
    validate_artifact_identity(repository, revision, expected_repository)?;
    if subpath.is_empty()
        || subpath.iter().any(|component| {
            component.is_empty() || component.contains('/') || component.contains('\\')
        })
    {
        return Err("artifact snapshot subpath must contain plain non-empty components".to_owned());
    }
    let expected_repository = twin_bound_repository(
        repository,
        expected_repository,
        subpath.last().copied().unwrap_or_default(),
    )?;
    let repository_component = format!("models--{}", expected_repository.replace('/', "--"));
    let mut expected = vec![repository_component.as_str(), "snapshots", revision];
    expected.extend(subpath.iter().copied());
    let components = canonical_root
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .collect::<Vec<_>>();
    if !components.ends_with(&expected) {
        return Err(format!(
            "artifact root must end with /{repository_component}/snapshots/{revision}/{}",
            subpath.join("/")
        ));
    }
    Ok(())
}

fn validate_snapshot_suffix(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    variant: Option<&str>,
    expected_repository: &str,
) -> Result<(), String> {
    validate_artifact_identity(repository, revision, expected_repository)?;
    let expected_repository = match variant {
        Some(tier) => twin_bound_repository(repository, expected_repository, tier)?,
        None => expected_repository.to_owned(),
    };
    let repository_component = format!("models--{}", expected_repository.replace('/', "--"));
    let mut expected = vec![repository_component.as_str(), "snapshots", revision];
    expected.extend(variant);
    let components = canonical_root
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .collect::<Vec<_>>();
    if !components.ends_with(&expected) {
        let suffix = variant
            .map(|variant| format!("/{variant}"))
            .unwrap_or_default();
        return Err(format!(
            "artifact root must end with /{repository_component}/snapshots/{revision}{suffix}"
        ));
    }
    Ok(())
}

pub fn not_run_scenarios(blocker: &str) -> Value {
    Value::Array(
        [
            "exact_fit",
            "unknown_budget",
            "stale_evidence",
            "warm_repeat",
            "cancel",
            "error",
            "loadability",
            "overlay",
        ]
        .into_iter()
        .map(|name| json!({ "name": name, "result": "not_run", "reason": blocker }))
        .collect(),
    )
}

pub fn diagnostics(
    adapter: &str,
    execution: &str,
    blockers: impl IntoIterator<Item = String>,
    measurements: impl IntoIterator<Item = (&'static str, &'static str, u64)>,
) -> Value {
    json!({
        "adapter": adapter,
        "execution": execution,
        "blockers": blockers.into_iter().collect::<Vec<_>>(),
        "measurements": measurements
            .into_iter()
            .map(|(name, unit, value)| json!({ "name": name, "unit": unit, "value": value }))
            .collect::<Vec<_>>(),
    })
}

pub use sceneworks_core::time::utc_now as captured_at;

pub struct PlainGatedFragment<'a> {
    pub artifact: Value,
    pub sweep: Value,
    pub blocker: &'a str,
    pub quality: Value,
    pub negative_mutation: Value,
    pub loadability: Value,
    pub diagnostics: Value,
}

pub fn plain_gated_fragment(
    request: &Value,
    execution_path: &str,
    parts: PlainGatedFragment<'_>,
) -> Result<Value, String> {
    validate_plain_overlay_target(request, execution_path)?;
    let mut fragment = gated_fragment_body(parts);
    settle_plain_overlay_scenario(request, &mut fragment, execution_path)?;
    Ok(fragment)
}

pub fn overlay_gated_fragment(
    request: &Value,
    expected_overlay: &str,
    execution_path: &str,
    overlay_reason: &str,
    parts: PlainGatedFragment<'_>,
) -> Result<Value, String> {
    validate_exact_overlay_target(request, expected_overlay, execution_path)?;
    let mut fragment = gated_fragment_body(parts);
    let scenarios = fragment
        .get_mut("scenarios")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "provider fragment.scenarios must be an array".to_owned())?;
    let overlay_index = scenarios
        .iter()
        .position(|scenario| scenario.get("name").and_then(Value::as_str) == Some("overlay"))
        .ok_or_else(|| "provider fragment is missing the required overlay scenario".to_owned())?;
    scenarios[overlay_index] = json!({
        "name": "overlay",
        "result": "passed",
        "reason": overlay_reason,
    });
    Ok(fragment)
}

fn gated_fragment_body(parts: PlainGatedFragment<'_>) -> Value {
    json!({
        "status": "gated",
        "artifact": parts.artifact,
        "sweep": parts.sweep,
        "scenarios": not_run_scenarios(parts.blocker),
        "predictedPeakBytes": null,
        "observedMemory": null,
        "quality": parts.quality,
        "negativeMutation": parts.negative_mutation,
        "loadability": parts.loadability,
        "diagnostics": parts.diagnostics,
        "capturedAt": captured_at(),
    })
}

pub fn fail(message: impl AsRef<str>) -> ! {
    eprintln!("memory-strategy provider adapter: {}", message.as_ref());
    flush_deferred_notes();
    std::process::exit(1);
}

static DEFERRED_NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub fn defer_note(note: impl Into<String>) {
    if let Ok(mut notes) = DEFERRED_NOTES.lock() {
        notes.push(note.into());
    }
}

pub fn flush_deferred_notes() {
    let notes = match DEFERRED_NOTES.lock() {
        Ok(mut notes) => std::mem::take(&mut *notes),
        Err(_) => Vec::new(),
    };
    for note in notes {
        eprintln!("memory-strategy provider adapter: note: {note}");
    }
}

pub trait ResidencyCounters {
    fn clear_cache(&mut self);
    fn reset_peak(&mut self);
    fn active(&self) -> u64;
    fn cache(&self) -> u64;
    fn peak(&self) -> u64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentWindowOpening {
    pub resident_active: u64,
    pub resident_cache: u64,
    pub peak_after_reset: u64,
}

pub fn open_resident_phase_window<C: ResidencyCounters>(
    counters: &mut C,
    materialize_resident_set: impl FnOnce() -> Result<(), String>,
) -> Result<ResidentWindowOpening, String> {
    materialize_resident_set()?;
    counters.clear_cache();
    counters.reset_peak();
    let opening = ResidentWindowOpening {
        resident_active: counters.active(),
        resident_cache: counters.cache(),
        peak_after_reset: counters.peak(),
    };
    if opening.resident_active == 0 {
        return Err(
            "the MLX active counter reports zero live bytes after the resident set was \
             materialized; a phase window opened here would measure activations without their \
             weights, which the anchor derivation law cannot decompose"
                .to_owned(),
        );
    }
    Ok(opening)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supra2_provision_refuses_wrong_tier_existing_output_and_missing_component() {
        let temp = tempfile::tempdir().unwrap();
        let destination = temp.path().join("bundle");
        let mut request = json!({
            "tier": "q4",
            "source": temp.path(),
            "textEncoder": temp.path(),
            "vae": temp.path(),
            "destination": destination,
        });
        assert!(provision_supra2_native(&request)
            .unwrap_err()
            .contains("bf16"));
        request["tier"] = json!("bf16");
        std::fs::create_dir(&destination).unwrap();
        assert!(provision_supra2_native(&request)
            .unwrap_err()
            .contains("new destination"));
        std::fs::remove_dir(&destination).unwrap();
        assert!(provision_supra2_native(&request).is_err());
        assert!(!destination.exists());
    }

    #[test]
    fn native_flux3_provision_verifies_the_owned_dit_component_identity() {
        use gen_core_flux3::conversion::{
            ComponentInventory, ComponentPlacement, ComponentRole, ConversionReceipt, OutputFile,
        };
        use std::collections::BTreeMap;

        let repository = gen_core_flux3::DISTILLED_WEIGHTS_REPO;
        let revision = gen_core_flux3::DISTILLED_WEIGHTS_REVISION;
        let hash = "a".repeat(64);
        let file = OutputFile {
            bytes: 42,
            sha256: hash.clone(),
        };
        let source_artifacts = BTreeMap::from([("model.safetensors".to_owned(), hash.clone())]);
        let files = |names: &[&str]| {
            names
                .iter()
                .map(|name| ((*name).to_owned(), file.clone()))
                .collect()
        };
        let component = |role, placement, names: &[&str]| ComponentInventory {
            role,
            placement,
            source_repository: repository.to_owned(),
            source_revision: revision.to_owned(),
            source_artifacts: source_artifacts.clone(),
            representation: "fixture".to_owned(),
            files: files(names),
            quantized_targets: Vec::new(),
            dense_targets: Vec::new(),
        };
        let receipt = ConversionReceipt {
            source_repository: repository.to_owned(),
            source_revision: revision.to_owned(),
            source_artifacts: source_artifacts.clone(),
            algorithm: "ggml-q4_1".to_owned(),
            algorithm_version: 1,
            bits: Some(4),
            group_size: Some(32),
            components: vec![
                component(
                    ComponentRole::Dit,
                    ComponentPlacement::Owned,
                    &["model.safetensors"],
                ),
                component(
                    ComponentRole::TextEncoder,
                    ComponentPlacement::External,
                    &[
                        "text_encoder/config.json",
                        "text_encoder/tokenizer.json",
                        "text_encoder/tokenizer_config.json",
                        "text_encoder/model.safetensors",
                    ],
                ),
                component(
                    ComponentRole::Autoencoder,
                    ComponentPlacement::External,
                    &["ae.safetensors"],
                ),
            ],
            package_files: files(&["config.json", "LICENSE.md", "NOTICE.md"]),
        };
        let scratch = tempfile::tempdir().expect("private fixture directory");
        let mut request = json!({
            "source": scratch.path(), "destination": scratch.path().join("derived"),
            "tier": "q4", "repository": repository, "revision": revision,
            "weightsBytes": file.bytes, "weightsSha256": hash,
        });
        assert_eq!(
            provision_flux3_native(&request, |_, _, _| Ok(receipt.clone())).unwrap(),
            json!({"tier": "q4", "verified": true})
        );
        request["weightsSha256"] = json!("b".repeat(64));
        assert!(provision_flux3_native(&request, |_, _, _| Ok(receipt))
            .unwrap_err()
            .contains("differs from its pinned manifest identity"));
    }

    #[derive(Default)]
    struct FakeState {
        log: Vec<&'static str>,
        active: u64,
        cache: u64,
        peak: u64,
    }

    #[derive(Clone, Default)]
    struct FakeCounters(std::rc::Rc<std::cell::RefCell<FakeState>>);

    impl ResidencyCounters for FakeCounters {
        fn clear_cache(&mut self) {
            let mut state = self.0.borrow_mut();
            state.log.push("clear_cache");
            state.cache = 0;
        }
        fn reset_peak(&mut self) {
            let mut state = self.0.borrow_mut();
            state.log.push("reset_peak");
            state.peak = 0;
        }
        fn active(&self) -> u64 {
            self.0.borrow().active
        }
        fn cache(&self) -> u64 {
            self.0.borrow().cache
        }
        fn peak(&self) -> u64 {
            self.0.borrow().peak
        }
    }

    #[test]
    fn a_resident_phase_window_materializes_the_weights_before_it_rebaselines() {
        let mut counters = FakeCounters::default();
        let shared = counters.clone();
        let opening = open_resident_phase_window(&mut counters, || {
            let mut state = shared.0.borrow_mut();
            state.log.push("materialize");
            state.active = 5_833_351_792;
            state.cache = 4_846_009_704;
            state.peak = 9_910_632_828;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            counters.0.borrow().log,
            ["materialize", "clear_cache", "reset_peak"]
        );
        assert_eq!(
            opening,
            ResidentWindowOpening {
                resident_active: 5_833_351_792,
                resident_cache: 0,
                peak_after_reset: 0,
            }
        );
    }

    #[test]
    fn a_resident_phase_window_refuses_a_resident_set_the_counters_did_not_see() {
        let mut counters = FakeCounters::default();
        let error = open_resident_phase_window(&mut counters, || Ok(())).unwrap_err();
        assert!(error.contains("zero live bytes"), "{error}");
        assert_eq!(counters.0.borrow().log, ["clear_cache", "reset_peak"]);
    }

    #[test]
    fn a_resident_phase_window_does_not_rebaseline_when_materialization_fails() {
        let mut counters = FakeCounters::default();
        let error = open_resident_phase_window(&mut counters, || Err("render failed".to_owned()))
            .unwrap_err();
        assert_eq!(error, "render failed");
        assert!(counters.0.borrow().log.is_empty());
    }

    #[test]
    fn an_exact_tuple_sweep_promotes_only_numeric_parameters() {
        let request = json!({
            "planned": {
                "strategy": {
                    "parameters": {
                        "transformerWindowSize": 4,
                        "transformerWindowComponent": "both",
                        "stageResidency": true
                    }
                }
            }
        });
        let sweep = exact_tuple_sweep(&request, "passed").unwrap();
        assert_eq!(
            sweep["axes"],
            json!([{ "parameter": "transformerWindowSize", "testedValues": [4] }])
        );
        assert_eq!(sweep["cases"][0]["result"], "passed");
    }

    #[test]
    fn cumulative_peak_is_not_reconstructed_from_phase_maxima() {
        assert_eq!(
            validated_cumulative_peak(900, [500, 600, 700]).unwrap(),
            900
        );
        assert!(validated_cumulative_peak(699, [500, 600, 700]).is_err());
        assert!(validated_cumulative_peak(0, [0, 0, 0]).is_err());
    }

    #[test]
    fn unix_epoch_formats_as_rfc3339() {
        assert_eq!(
            sceneworks_core::time::format_unix_seconds(0),
            "1970-01-01T00:00:00Z"
        );
        assert!(captured_at().ends_with('Z'));
    }

    #[test]
    fn parameter_rejects_missing_or_non_integer_values() {
        let request = json!({
            "planned": { "strategy": { "parameters": { "decodeTileEdge": 512 } } }
        });
        assert_eq!(parameter(&request, "decodeTileEdge").unwrap(), 512);
        assert!(parameter(&request, "decodeOverlap").is_err());
    }

    #[test]
    fn plain_adapter_settles_a_none_overlay_truthfully() {
        let request = json!({ "planned": { "target": { "overlay": "none" } } });
        let mut fragment = json!({
            "scenarios": [
                { "name": "loadability", "result": "passed" },
                { "name": "overlay", "result": "not_run", "reason": "unsettled" }
            ]
        });

        settle_plain_overlay_scenario(&request, &mut fragment, "the generic path").unwrap();

        assert_eq!(fragment["scenarios"][1]["result"], "not_applicable");
    }

    #[test]
    fn plain_adapter_fails_closed_for_every_material_overlay() {
        for overlay in ["lora", "identity", "control", "control:1"] {
            let request = json!({ "planned": { "target": { "overlay": overlay } } });
            let mut fragment = json!({
                "scenarios": [
                    { "name": "overlay", "result": "not_run", "reason": "unsettled" }
                ]
            });
            let before = fragment.clone();
            let error = settle_plain_overlay_scenario(&request, &mut fragment, "the generic path")
                .unwrap_err();
            assert!(error.contains(overlay));
            assert_eq!(fragment, before);
        }
    }

    #[test]
    fn an_overlay_gated_fragment_settles_only_the_overlay_its_target_declares() {
        let parts = || PlainGatedFragment {
            artifact: json!({}),
            sweep: json!({}),
            blocker: "gated",
            quality: json!({ "result": "not_run" }),
            negative_mutation: Value::Null,
            loadability: json!({ "result": "passed" }),
            diagnostics: json!({}),
        };
        let request = json!({ "planned": { "target": { "overlay": "lora" } } });
        let fragment = overlay_gated_fragment(
            &request,
            "lora",
            "the edit path",
            "the overlay ran",
            parts(),
        )
        .unwrap();
        assert_eq!(fragment["status"], "gated");
        for declared in ["none", "identity", "control:1"] {
            let request = json!({ "planned": { "target": { "overlay": declared } } });
            assert!(
                overlay_gated_fragment(&request, "lora", "the edit path", "r", parts()).is_err()
            );
        }
    }

    #[test]
    fn quality_metrics_validator_enforces_finiteness_and_required_fields() {
        let valid = json!({
            "status": "runtime_complete",
            "quality": {
                "maximumError": 0.0,
                "meanError": 0.0,
                "rootMeanSquareError": 0.0,
                "maximumErrorThreshold": 0.02,
                "meanErrorThreshold": 0.01,
                "rootMeanSquareErrorThreshold": 0.01,
            }
        });
        assert!(validate_quality_metrics(&valid).is_ok());
        let missing = json!({
            "status": "runtime_complete",
            "quality": { "maximumError": 0.0 }
        });
        assert!(validate_quality_metrics(&missing).is_err());
        let video_zero_warm = json!({
            "status": "runtime_complete",
            "quality": {
                "warmPasses": 0,
                "maximumErrorThreshold": 0.02,
                "meanErrorThreshold": 0.01,
                "rootMeanSquareErrorThreshold": 0.01,
            }
        });
        assert!(validate_quality_metrics(&video_zero_warm).is_ok());
    }
}
