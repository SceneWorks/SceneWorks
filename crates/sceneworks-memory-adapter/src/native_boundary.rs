//! Generic zero-budget native-boundary self-test and owned-process memory accounting transport
//! (`SW-7069`).
//!
//! Replaces the legacy FLUX3-specific `flux3_boundary_self_test.rs` and
//! `flux3_owned_process_memory.rs` modules with a backend- and model-agnostic implementation that
//! carries zero per-family model constants or loader arms.

use gen_core::flux3::layouts::{Layout, ReferenceBinding};
use gen_core::{
    AdapterKind, AdapterSpec, Capabilities, Conditioning, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, MemoryBudget, MemoryCacheState, MemoryCalibrationIdentity,
    MemoryGeometry, MemoryMode, MemoryNumericTier, MemoryProviderContract,
    MemoryReferenceResourceFacts, MemoryRunContext, MemoryRunHandle, MemoryRunOutcome,
    MemorySelection, MemoryStrategy, MemoryStrategyParameters, MemoryStrategySupport, Modality,
    ModelDescriptor, PhaseObserver, Precision, PreparedMemoryExecution, Progress, RenderPlan,
    RequestExecutionGuard, RgbaImage, WeightsSource,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Generic action name for the zero-budget native-boundary self-test.
pub const SELF_TEST_ACTION: &str = "native_boundary_self_test";
/// Legacy action alias retained for existing self-test callers.
pub const LEGACY_FLUX3_SELF_TEST_ACTION: &str = "flux3_native_boundary_self_test";

/// Generic environment guard for the hidden CPU self-test mode.
pub const SELF_TEST_ENV: &str = "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST";
/// Legacy environment guard alias retained for existing self-test callers.
pub const LEGACY_FLUX3_SELF_TEST_ENV: &str = "SCENEWORKS_FLUX3_BOUNDARY_SELF_TEST";

/// Generic environment variable carrying a single-use production resource permit binding.
pub const RESOURCE_INVOCATION_ENV: &str = "SCENEWORKS_RESOURCE_INVOCATION";
/// Legacy FLUX3 environment variable alias for the single-use production resource permit binding.
pub const LEGACY_FLUX3_INVOCATION_ENV: &str = "SCENEWORKS_FLUX3_INVOCATION";
/// Generic Node executable binding for the production inner-generate reservation transport.
pub const RESOURCE_BUDGET_NODE_ENV: &str = "SCENEWORKS_RESOURCE_BUDGET_NODE";
/// Legacy FLUX3 Node executable binding alias for the production reservation transport.
pub const LEGACY_FLUX3_BUDGET_NODE_ENV: &str = "SCENEWORKS_FLUX3_BUDGET_NODE";
/// Generic local input root for caller-provisioned supplemental resource inputs.
pub const RESOURCE_INPUT_ROOT_ENV: &str = "SCENEWORKS_RESOURCE_INPUT_ROOT";
/// Legacy FLUX3 local input root alias for caller-provisioned supplemental resource inputs.
pub const LEGACY_FLUX3_RESOURCE_INPUT_ROOT_ENV: &str = "SCENEWORKS_FLUX3_RESOURCE_INPUT_ROOT";
/// Canonical resource-anchor prompt shared with `scripts/lib/flux3-resource-contract.mjs`.
pub const RESOURCE_ANCHOR_PROMPT: &str =
    "a portrait of a person in a sunlit studio, editorial photograph";
/// Typed measurement kind for sampled Windows WDDM owned-process accounting.
pub const OWNED_ACCOUNTING_KIND: &str = "windows-owned-process-accounting-v1";
/// Payload `kind` discriminator emitted by `scripts/flux3-owned-process-memory.mjs`.
pub const OWNED_PROCESS_MEMORY_KIND: &str = "flux3_owned_process_memory_accounting_v1";

const MAX_SAFE_JSON_INTEGER: u64 = 9_007_199_254_740_991;
const DEFAULT_RESOURCE_SEED: u64 = 26_243;
const MAX_RESOURCE_REFERENCES: usize = 10;
const SINGLE_REF_MAX_PIXELS: u64 = 4 * 1024 * 1024;
const MULTI_REF_MAX_PIXELS: u64 = 1024 * 1024;
const REF_GRID: u32 = 16;
const REF_MIN_SIDE: u32 = 64;
const REF_MAX_SIDE: u32 = 4096;

/// Present on production resource runs; never allowed in self-test mode.
const PRODUCTION_ENV: [&str; 4] = [
    RESOURCE_INVOCATION_ENV,
    LEGACY_FLUX3_INVOCATION_ENV,
    LEGACY_FLUX3_BUDGET_NODE_ENV,
    "SCENEWORKS_FLUX3_KLEIN_ROOT",
];

/// Return the raw JSON resource invocation binding when a production resource permit is active.
pub fn active_invocation_env(env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    env(RESOURCE_INVOCATION_ENV)
        .or_else(|| env(LEGACY_FLUX3_INVOCATION_ENV))
        .filter(|value| !value.trim().is_empty())
}

/// Return true when a run request explicitly demands guarded resource execution.
pub fn request_requires_resource_permit(request: &Value) -> bool {
    request.get("resourceEnvelope") == Some(&Value::Bool(true))
        || request.get("resourceCase").is_some()
}

fn blocked(detail: impl std::fmt::Display) -> String {
    format!("BLOCKED: native-boundary: {detail}")
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Canonical JSON byte encoding matching the shared Node canonical serializer.
pub fn canonical_bytes(value: &Value) -> Result<Vec<u8>, String> {
    fn write(value: &Value, out: &mut String) -> Result<(), String> {
        match value {
            Value::Object(object) => {
                out.push('{');
                for (index, (key, value)) in object
                    .iter()
                    .collect::<BTreeMap<_, _>>()
                    .into_iter()
                    .enumerate()
                {
                    if index != 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(key).map_err(blocked)?);
                    out.push(':');
                    write(value, out)?;
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index != 0 {
                        out.push(',');
                    }
                    write(item, out)?;
                }
                out.push(']');
            }
            Value::Number(number) => {
                if let Some(n) = number.as_i64() {
                    if n.unsigned_abs() > 9_007_199_254_740_991 {
                        return Err(blocked("canonical integer exceeds shared safe range"));
                    }
                    out.push_str(&n.to_string());
                } else if let Some(n) = number.as_u64() {
                    if n > 9_007_199_254_740_991 {
                        return Err(blocked("canonical integer exceeds shared safe range"));
                    }
                    out.push_str(&n.to_string());
                } else {
                    let n = number
                        .as_f64()
                        .ok_or_else(|| blocked("nonfinite canonical number"))?;
                    if n == 0.0 {
                        out.push('0');
                    } else if n.abs() < 1e-6 || n.abs() >= 1e21 {
                        let s = format!("{n:e}");
                        let (mantissa, exponent) = s
                            .split_once('e')
                            .ok_or_else(|| blocked("canonical exponent"))?;
                        let exponent: i32 = exponent.parse().map_err(blocked)?;
                        out.push_str(mantissa);
                        out.push('e');
                        if exponent >= 0 {
                            out.push('+');
                        }
                        out.push_str(&exponent.to_string());
                    } else {
                        out.push_str(&n.to_string());
                    }
                }
            }
            _ => out.push_str(&serde_json::to_string(value).map_err(blocked)?),
        }
        Ok(())
    }
    let mut out = String::new();
    write(value, &mut out)?;
    Ok(out.into_bytes())
}

/// Domain-separated SHA-256 over canonical JSON bytes.
pub fn json_digest(domain: &[u8], value: &Value) -> Result<String, String> {
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(canonical_bytes(value)?);
    Ok(format!("{:x}", hash.finalize()))
}

// ---------------------------------------------------------------------------------------------
// Shared supplemental & anchor resource-case binding, digests, and capture envelopes
// ---------------------------------------------------------------------------------------------

/// Validated, caller-bound supplemental resource case applied to both `GenerationRequest` and
/// `LoadSpec` before model loading and permit reservation.
#[derive(Clone, Debug)]
pub struct BoundResourceCase {
    pub case_id: String,
    pub normalized_value: Value,
    pub request_sha256: String,
    pub input_inventory: Vec<Value>,
    pub generation_request: GenerationRequest,
    pub adapters: Vec<AdapterSpec>,
    pub components: Vec<(String, WeightsSource)>,
    pub reference_resources: Option<MemoryReferenceResourceFacts>,
}

fn allowed_keys(value: &Value, allowed: &[&str], label: &str) -> Result<(), String> {
    let object = value
        .as_object()
        .ok_or_else(|| blocked(format!("{label} must be an object")))?;
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(blocked(format!("unknown {label}.{key}")));
    }
    Ok(())
}

fn nonempty_str<'a>(value: &'a Value, key: &str, label: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| blocked(format!("{label}.{key} must be a nonempty string")))
}

fn confined_local_path(root: &Path, raw: &str) -> Result<PathBuf, String> {
    if raw.contains("://") || raw.starts_with("//") || raw.starts_with("\\\\") {
        return Err(blocked(
            "only caller-provided local paths are allowed for resource inputs",
        ));
    }
    let resolved = std::fs::canonicalize(root.join(raw)).map_err(blocked)?;
    if !resolved.starts_with(root) {
        return Err(blocked("resource input escaped caller-provided root"));
    }
    Ok(resolved)
}

fn hash_local_file(path: &Path) -> Result<(u64, String), String> {
    let mut file = std::fs::File::open(path).map_err(blocked)?;
    let meta = file.metadata().map_err(blocked)?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(blocked(format!(
            "resource input {} must be a nonempty regular file",
            path.display()
        )));
    }
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut buf = [0_u8; 65_536];
    loop {
        let n = file.read(&mut buf).map_err(blocked)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    let after = file.metadata().map_err(blocked)?;
    if after.len() != total || after.len() != meta.len() {
        return Err(blocked(format!(
            "resource input {} changed while hashing",
            path.display()
        )));
    }
    Ok((total, format!("{:x}", hasher.finalize())))
}

fn bind_local_file(root: &Path, entry: &Value, label: &str) -> Result<(PathBuf, Value), String> {
    let raw_path = nonempty_str(entry, "path", label)?;
    let expected_sha = nonempty_str(entry, "sha256", label)?;
    crate::validate_lowercase_sha256(expected_sha, &format!("{label}.sha256")).map_err(blocked)?;
    let path = confined_local_path(root, raw_path)?;
    let (actual_bytes, actual_sha) = hash_local_file(&path)?;
    if actual_sha != expected_sha
        || entry
            .get("bytes")
            .and_then(Value::as_u64)
            .is_some_and(|expected_bytes| expected_bytes != actual_bytes)
    {
        return Err(blocked(format!(
            "{label} bytes/checksum differ from declared inventory"
        )));
    }
    let inventory = json!({
        "path": path,
        "bytes": actual_bytes,
        "sha256": actual_sha,
    });
    Ok((path, inventory))
}

fn collect_component_file_names(
    root: &Path,
    prefix: &Path,
    names: &mut BTreeSet<String>,
) -> Result<(), String> {
    for entry in std::fs::read_dir(root.join(prefix)).map_err(blocked)? {
        let entry = entry.map_err(blocked)?;
        let relative = prefix.join(entry.file_name());
        let ty = entry.file_type().map_err(blocked)?;
        if ty.is_dir() {
            collect_component_file_names(root, &relative, names)?;
        } else {
            let rel_str = relative
                .to_str()
                .ok_or_else(|| blocked("non-UTF8 component inventory path"))?;
            let resolved = confined_local_path(root, rel_str)?;
            if !resolved.is_file() {
                return Err(blocked("directory links are not component inventory files"));
            }
            names.insert(relative.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

fn decode_local_reference_file(path: &Path) -> Result<(Conditioning, (u32, u32)), String> {
    use image::ImageDecoder;
    let mut file = std::fs::File::open(path).map_err(blocked)?;
    let mut header = Vec::with_capacity(26);
    Read::by_ref(&mut file)
        .take(26)
        .read_to_end(&mut header)
        .map_err(blocked)?;
    file.rewind().map_err(blocked)?;
    let png = if header.len() == 26
        && header.starts_with(b"\x89PNG\r\n\x1a\n")
        && &header[12..16] == b"IHDR"
    {
        Some((header[24], header[25]))
    } else {
        None
    };
    let reader = image::ImageReader::new(BufReader::new(file))
        .with_guessed_format()
        .map_err(blocked)?;
    let mut decoder = reader.into_decoder().map_err(blocked)?;
    let orientation = decoder.orientation().map_err(blocked)?;
    let mut decoded = image::DynamicImage::from_decoder(decoder).map_err(blocked)?;
    decoded.apply_orientation(orientation);
    let (width, height) = (decoded.width(), decoded.height());
    if width == 0 || height == 0 {
        return Err(blocked("reference image has zero dimensions"));
    }
    let rgb = |pixels: Vec<u8>| {
        (
            Conditioning::Reference {
                image: Image {
                    width,
                    height,
                    pixels,
                },
                strength: None,
            },
            (width, height),
        )
    };
    let rgba = |pixels: Vec<u8>| {
        (
            Conditioning::ReferenceRgba {
                image: RgbaImage {
                    width,
                    height,
                    pixels,
                },
                strength: None,
            },
            (width, height),
        )
    };
    match png {
        Some((16, 0)) => {
            return Ok(rgb(decoded
                .to_luma16()
                .into_raw()
                .into_iter()
                .flat_map(|v| [v.min(255) as u8; 3])
                .collect()));
        }
        Some((16, 2)) => {
            return Ok(rgb(decoded
                .to_rgb16()
                .into_raw()
                .into_iter()
                .map(|v| (v >> 8) as u8)
                .collect()));
        }
        Some((16, 4 | 6)) => {
            return Ok(rgba(
                decoded
                    .to_rgba16()
                    .into_raw()
                    .into_iter()
                    .map(|v| (v >> 8) as u8)
                    .collect(),
            ));
        }
        _ => {}
    }
    if !matches!(
        decoded.color(),
        image::ColorType::L8
            | image::ColorType::La8
            | image::ColorType::Rgb8
            | image::ColorType::Rgba8
    ) {
        return Err(blocked(format!(
            "reference {} uses unsupported {:?} pixels",
            path.display(),
            decoded.color()
        )));
    }
    let keep_alpha = decoded.color().has_alpha() && !matches!(png, Some((_, 0 | 2)));
    Ok(if keep_alpha {
        rgba(decoded.to_rgba8().into_raw())
    } else {
        rgb(decoded.to_rgb8().into_raw())
    })
}

fn reference_canvas_dims(width: u32, height: u32, multi: bool) -> Result<(u32, u32), String> {
    if width == 0 || height == 0 {
        return Err(blocked("empty reference dimensions"));
    }
    if multi {
        let fit = if u64::from(width) * u64::from(height) > MULTI_REF_MAX_PIXELS {
            let scale =
                (MULTI_REF_MAX_PIXELS as f64 / (f64::from(width) * f64::from(height))).sqrt();
            (
                (f64::from(width) * scale) as u32,
                (f64::from(height) * scale) as u32,
            )
        } else {
            (width, height)
        };
        let (w, h) = (fit.0 / REF_GRID * REF_GRID, fit.1 / REF_GRID * REF_GRID);
        if w == 0 || h == 0 {
            return Err(blocked("multi-reference becomes empty on 16px grid"));
        }
        return Ok((w, h));
    }
    let mut scale = 1.0_f64
        .min((SINGLE_REF_MAX_PIXELS as f64 / (f64::from(width) * f64::from(height))).sqrt())
        .min(f64::from(REF_MAX_SIDE) / f64::from(width.max(height)));
    loop {
        let fit = (
            (f64::from(width) * scale).round_ties_even().max(1.0) as u32,
            (f64::from(height) * scale).round_ties_even().max(1.0) as u32,
        );
        let canvas = (
            fit.0
                .div_ceil(REF_GRID)
                .saturating_mul(REF_GRID)
                .clamp(REF_MIN_SIDE, REF_MAX_SIDE),
            fit.1
                .div_ceil(REF_GRID)
                .saturating_mul(REF_GRID)
                .clamp(REF_MIN_SIDE, REF_MAX_SIDE),
        );
        if u64::from(canvas.0) * u64::from(canvas.1) <= SINGLE_REF_MAX_PIXELS {
            return Ok(canvas);
        }
        scale *= 0.995;
    }
}

fn plan_reference_resources(
    dimensions: &[(u32, u32)],
) -> Result<Option<MemoryReferenceResourceFacts>, String> {
    if dimensions.is_empty() {
        return Ok(None);
    }
    let multi = dimensions.len() > 1;
    let mut canvases = Vec::with_capacity(dimensions.len());
    let mut tokens: u64 = 0;
    for &(w, h) in dimensions {
        let (cw, ch) = reference_canvas_dims(w, h, multi)?;
        canvases.push((cw, ch));
        let ref_tokens = u64::from(cw / REF_GRID) * u64::from(ch / REF_GRID);
        tokens = tokens
            .checked_add(ref_tokens)
            .ok_or_else(|| blocked("reference token sum overflow"))?;
    }
    Ok(Some(MemoryReferenceResourceFacts {
        conditioning_tokens: tokens,
        prepared_canvases: canvases,
    }))
}

fn validate_layout_reference_ids(node: &Value, instances: &BTreeSet<String>) -> Result<(), String> {
    match node {
        Value::Array(items) => {
            for item in items {
                validate_layout_reference_ids(item, instances)?;
            }
        }
        Value::Object(map) => {
            if let Some(reference_id) = map.get("reference_id") {
                let id = reference_id
                    .as_str()
                    .ok_or_else(|| blocked("layout reference_id must be a string"))?;
                if !instances.contains(id) {
                    return Err(blocked(
                        "layout reference_id must bind a request instanceId",
                    ));
                }
            }
            for child in map.values() {
                validate_layout_reference_ids(child, instances)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Bind and normalize a supplemental `request.resourceCase` payload into concrete
/// `GenerationRequest` inputs, `LoadSpec` adapters/components, canonical `requestSha256`, and
/// verified local file inventory.
#[allow(clippy::too_many_arguments)]
pub fn bind_resource_case(
    case: &Value,
    expected_backend: &str,
    expected_model_id: &str,
    expected_provider: &str,
    expected_tier: &str,
    supports_guidance: bool,
    default_steps: Option<u32>,
    default_guidance: Option<f32>,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<BoundResourceCase, String> {
    allowed_keys(
        case,
        &[
            "schemaVersion",
            "caseId",
            "backend",
            "modelId",
            "tier",
            "scenario",
            "generation",
            "references",
            "adapters",
            "components",
        ],
        "resourceCase",
    )?;
    if case.get("schemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err(blocked("resourceCase.schemaVersion must be 1"));
    }
    let backend = nonempty_str(case, "backend", "resourceCase")?;
    let case_model_id = nonempty_str(case, "modelId", "resourceCase")?;
    let tier = nonempty_str(case, "tier", "resourceCase")?;
    if backend != expected_backend
        || (case_model_id != expected_model_id && case_model_id != expected_provider)
        || tier != expected_tier
    {
        return Err(blocked(
            "resourceCase backend/modelId/tier differs from planned target",
        ));
    }
    let scenario = nonempty_str(case, "scenario", "resourceCase")?;
    let mut scenario_bytes = scenario.bytes();
    let scenario_valid = scenario_bytes
        .next()
        .is_some_and(|b| b.is_ascii_lowercase())
        && scenario_bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if !scenario_valid {
        return Err(blocked(
            "resourceCase.scenario must match ^[a-z][a-z0-9_]*$",
        ));
    }
    let case_id = nonempty_str(case, "caseId", "resourceCase")?.to_owned();

    let generation = case
        .get("generation")
        .ok_or_else(|| blocked("resourceCase.generation must be an object"))?;
    allowed_keys(
        generation,
        &[
            "prompt",
            "negativePrompt",
            "width",
            "height",
            "seed",
            "steps",
            "guidance",
            "pup",
            "layout",
        ],
        "resourceCase.generation",
    )?;
    let prompt = nonempty_str(generation, "prompt", "resourceCase.generation")?.to_owned();
    let negative_prompt = match generation.get("negativePrompt") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => {
            return Err(blocked(
                "resourceCase.generation.negativePrompt must be a string",
            ));
        }
    };
    let parse_axis = |axis: &str| -> Result<u32, String> {
        let value = generation
            .get(axis)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| blocked(format!("resourceCase.generation.{axis} must be u32")))?;
        if value < REF_MIN_SIDE || !value.is_multiple_of(REF_GRID) {
            return Err(blocked(format!(
                "resourceCase.generation.{axis} must be >= {REF_MIN_SIDE} and a multiple of {REF_GRID}"
            )));
        }
        Ok(value)
    };
    let width = parse_axis("width")?;
    let height = parse_axis("height")?;
    let seed = match generation.get("seed") {
        None => DEFAULT_RESOURCE_SEED,
        Some(val) => {
            let n = val.as_u64().ok_or_else(|| {
                blocked("resourceCase.generation.seed must be a non-negative integer")
            })?;
            if n > MAX_SAFE_JSON_INTEGER {
                return Err(blocked(
                    "resourceCase.generation.seed exceeds safe integer range",
                ));
            }
            n
        }
    };
    let steps = match generation.get("steps") {
        None => {
            default_steps.ok_or_else(|| blocked("resourceCase.generation.steps is required"))?
        }
        Some(val) => val
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| blocked("resourceCase.generation.steps must be a positive integer"))?,
    };
    if steps == 0 {
        return Err(blocked("resourceCase.generation.steps must be positive"));
    }
    let (guidance, normalized_guidance_json): (Option<f32>, Option<Value>) = match generation
        .get("guidance")
    {
        None => {
            if supports_guidance {
                match default_guidance {
                    Some(default_g) => (Some(default_g), Some(json!(f64::from(default_g)))),
                    None => (None, None),
                }
            } else {
                (None, None)
            }
        }
        Some(val) => {
            if !supports_guidance {
                return Err(blocked(
                        "resourceCase.generation.guidance must be omitted for routes without guidance support",
                    ));
            }
            let g = val
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| {
                    blocked("resourceCase.generation.guidance must be a finite non-negative number")
                })?;
            (Some(g as f32), Some(val.clone()))
        }
    };
    let pup = match generation.get("pup") {
        None => false,
        Some(val) => val
            .as_bool()
            .ok_or_else(|| blocked("resourceCase.generation.pup must be a boolean"))?,
    };
    let layout_json = generation.get("layout").cloned();

    let empty_vec = Vec::new();
    let references = match case.get("references") {
        None => empty_vec.as_slice(),
        Some(val) => val
            .as_array()
            .ok_or_else(|| blocked("resourceCase.references must be an array"))?
            .as_slice(),
    };
    if references.len() > MAX_RESOURCE_REFERENCES {
        return Err(blocked(
            "resourceCase.references supports at most 10 entries",
        ));
    }
    let mut instance_ids = BTreeSet::new();
    for (index, reference) in references.iter().enumerate() {
        allowed_keys(
            reference,
            &["instanceId", "assetId", "index", "path", "sha256"],
            "resourceCase.reference",
        )?;
        if reference.get("index").and_then(Value::as_u64) != Some(index as u64) {
            return Err(blocked(
                "resourceCase.reference index must preserve request order",
            ));
        }
        let id = nonempty_str(reference, "instanceId", "resourceCase.reference")?;
        if !instance_ids.insert(id.to_owned()) {
            return Err(blocked("duplicate resourceCase.reference instanceId"));
        }
        nonempty_str(reference, "assetId", "resourceCase.reference")?;
        nonempty_str(reference, "path", "resourceCase.reference")?;
        let sha = nonempty_str(reference, "sha256", "resourceCase.reference")?;
        crate::validate_lowercase_sha256(sha, "resourceCase.reference.sha256").map_err(blocked)?;
    }

    let parsed_layout = if let Some(layout_val) = &layout_json {
        validate_layout_reference_ids(layout_val, &instance_ids)?;
        Some(Layout::from_json(layout_val.clone()).map_err(blocked)?)
    } else {
        None
    };

    let adapters_raw = match case.get("adapters") {
        None => empty_vec.as_slice(),
        Some(val) => val
            .as_array()
            .ok_or_else(|| blocked("resourceCase.adapters must be an array"))?
            .as_slice(),
    };
    for adapter in adapters_raw {
        allowed_keys(
            adapter,
            &["path", "sha256", "scale"],
            "resourceCase.adapter",
        )?;
        nonempty_str(adapter, "path", "resourceCase.adapter")?;
        let sha = nonempty_str(adapter, "sha256", "resourceCase.adapter")?;
        crate::validate_lowercase_sha256(sha, "resourceCase.adapter.sha256").map_err(blocked)?;
        let scale = adapter
            .get("scale")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .ok_or_else(|| blocked("resourceCase.adapter.scale must be a finite number"))?;
        if !(scale as f32).is_finite() {
            return Err(blocked("resourceCase.adapter.scale overflows f32"));
        }
    }

    let empty_components = Map::new();
    let components_map = match case.get("components") {
        None => &empty_components,
        Some(val) => {
            allowed_keys(val, &["prompt_upsampler"], "resourceCase.components")?;
            val.as_object()
                .ok_or_else(|| blocked("resourceCase.components must be an object"))?
        }
    };
    let has_pup_component = components_map.contains_key("prompt_upsampler");
    if pup != has_pup_component {
        return Err(blocked(
            "resourceCase.generation.pup requires components.prompt_upsampler iff true",
        ));
    }
    if let Some(pup_comp) = components_map.get("prompt_upsampler") {
        allowed_keys(
            pup_comp,
            &["root", "repository", "resolvedRevision", "inventory"],
            "resourceCase.components.prompt_upsampler",
        )?;
        nonempty_str(pup_comp, "root", "prompt_upsampler")?;
        nonempty_str(pup_comp, "repository", "prompt_upsampler")?;
        nonempty_str(pup_comp, "resolvedRevision", "prompt_upsampler")?;
        let inventory = pup_comp
            .get("inventory")
            .and_then(Value::as_array)
            .filter(|items| !items.is_empty())
            .ok_or_else(|| blocked("prompt_upsampler.inventory must be a nonempty array"))?;
        let mut names = BTreeSet::new();
        for file in inventory {
            allowed_keys(file, &["path", "bytes", "sha256"], "prompt_upsampler.file")?;
            let path_str = nonempty_str(file, "path", "prompt_upsampler.file")?;
            if !names.insert(path_str.to_owned()) {
                return Err(blocked("duplicate prompt_upsampler.inventory path"));
            }
            let bytes = file
                .get("bytes")
                .and_then(Value::as_u64)
                .filter(|b| *b > 0 && *b <= MAX_SAFE_JSON_INTEGER)
                .ok_or_else(|| blocked("prompt_upsampler.file.bytes must be a positive integer"))?;
            let _ = bytes;
            let sha = nonempty_str(file, "sha256", "prompt_upsampler.file")?;
            crate::validate_lowercase_sha256(sha, "prompt_upsampler.file.sha256")
                .map_err(blocked)?;
        }
    }

    let mut norm_gen = Map::new();
    norm_gen.insert("prompt".to_owned(), json!(prompt));
    if let Some(neg) = &negative_prompt {
        norm_gen.insert("negativePrompt".to_owned(), json!(neg));
    }
    norm_gen.insert("width".to_owned(), json!(width));
    norm_gen.insert("height".to_owned(), json!(height));
    norm_gen.insert("seed".to_owned(), json!(seed));
    norm_gen.insert("steps".to_owned(), json!(steps));
    if let Some(g_val) = normalized_guidance_json {
        norm_gen.insert("guidance".to_owned(), g_val);
    }
    norm_gen.insert("pup".to_owned(), json!(pup));
    if let Some(layout_val) = &layout_json {
        norm_gen.insert("layout".to_owned(), layout_val.clone());
    }

    let normalized_value = json!({
        "schemaVersion": 1,
        "caseId": case_id,
        "backend": backend,
        "modelId": case_model_id,
        "tier": tier,
        "scenario": scenario,
        "generation": Value::Object(norm_gen),
        "references": Value::Array(references.to_vec()),
        "adapters": Value::Array(adapters_raw.to_vec()),
        "components": Value::Object(components_map.clone()),
    });
    let request_sha256 = json_digest(
        b"sceneworks-flux3-supplemental-request-v1\0",
        &normalized_value,
    )?;

    let mut generation_request = GenerationRequest {
        prompt,
        negative_prompt,
        width,
        height,
        count: 1,
        seed: Some(seed),
        steps: Some(steps),
        guidance,
        enhance_prompt: pup,
        ..Default::default()
    };
    if let Some(layout) = parsed_layout {
        generation_request.extensions.flux3_mut().layout = Some(layout);
    }

    let mut input_inventory = Vec::new();
    let mut bound_adapters = Vec::new();
    let mut bound_components = Vec::new();
    let mut ref_dimensions = Vec::new();

    if !references.is_empty() || !adapters_raw.is_empty() || has_pup_component {
        let raw_root = env(RESOURCE_INPUT_ROOT_ENV)
            .or_else(|| env(LEGACY_FLUX3_RESOURCE_INPUT_ROOT_ENV))
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| {
                blocked(format!(
                    "supplemental resource inputs require {RESOURCE_INPUT_ROOT_ENV} or {LEGACY_FLUX3_RESOURCE_INPUT_ROOT_ENV}"
                ))
            })?;
        let canonical_root = std::fs::canonicalize(&raw_root).map_err(blocked)?;

        for (index, reference) in references.iter().enumerate() {
            let instance_id = nonempty_str(reference, "instanceId", "resourceCase.reference")?;
            let (path, mut inventory) =
                bind_local_file(&canonical_root, reference, "resourceCase.reference")?;
            let (conditioning, size) = decode_local_reference_file(&path)?;
            ref_dimensions.push(size);
            if layout_json.is_some() {
                generation_request
                    .extensions
                    .flux3_mut()
                    .layout_bindings
                    .push(ReferenceBinding::oriented(instance_id, size));
            }
            let carrier = reference_carrier(&conditioning)
                .ok_or_else(|| blocked("missing decoded reference carrier"))?;
            inventory["decodedCarrier"] = carrier;
            inventory["role"] = json!("reference");
            inventory["instanceId"] = json!(instance_id);
            inventory["assetId"] = reference["assetId"].clone();
            inventory["index"] = json!(index);
            generation_request.conditioning.push(conditioning);
            input_inventory.push(inventory);
        }

        for (index, adapter) in adapters_raw.iter().enumerate() {
            let (path, mut inventory) =
                bind_local_file(&canonical_root, adapter, "resourceCase.adapter")?;
            let scale = adapter["scale"].as_f64().unwrap_or(1.0) as f32;
            bound_adapters.push(AdapterSpec::new(path, scale, AdapterKind::Lora));
            inventory["role"] = json!("adapter");
            inventory["index"] = json!(index);
            inventory["scale"] = adapter["scale"].clone();
            input_inventory.push(inventory);
        }

        if let Some(pup_comp) = components_map.get("prompt_upsampler") {
            let comp_root = confined_local_path(
                &canonical_root,
                nonempty_str(pup_comp, "root", "prompt_upsampler")?,
            )?;
            let inventory_entries = pup_comp["inventory"]
                .as_array()
                .ok_or_else(|| blocked("prompt_upsampler.inventory must be an array"))?;
            let mut declared_names = BTreeSet::new();
            for file in inventory_entries {
                let rel_path = nonempty_str(file, "path", "prompt_upsampler.file")?;
                declared_names.insert(rel_path.to_owned());
                let (_, mut inv) = bind_local_file(&comp_root, file, "prompt_upsampler.file")?;
                inv["role"] = json!("prompt_upsampler");
                input_inventory.push(inv);
            }
            let mut actual_names = BTreeSet::new();
            collect_component_file_names(&comp_root, Path::new(""), &mut actual_names)?;
            if actual_names != declared_names {
                return Err(blocked(
                    "prompt_upsampler.inventory does not cover complete actual directory",
                ));
            }
            bound_components.push(("prompt_upsampler".to_owned(), WeightsSource::Dir(comp_root)));
        }
    }

    let reference_resources = plan_reference_resources(&ref_dimensions)?;

    Ok(BoundResourceCase {
        case_id,
        normalized_value,
        request_sha256,
        input_inventory,
        generation_request,
        adapters: bound_adapters,
        components: bound_components,
        reference_resources,
    })
}

/// Canonical digest over a normalized resource-anchor `GenerationRequest`, matching
/// `flux3AnchorRequestDigest` in `scripts/lib/flux3-resource-contract.mjs`.
pub fn anchor_request_digest(
    backend: &str,
    provider_id: &str,
    tier: &str,
    request: &GenerationRequest,
) -> Result<String, String> {
    let value = json!({
        "backend": backend,
        "provider": provider_id,
        "tier": tier,
        "prompt": request.prompt,
        "width": request.width,
        "height": request.height,
        "count": request.count,
        "seed": request.seed,
        "steps": request.steps,
        "guidance": request.guidance,
        "enhancePrompt": request.enhance_prompt,
    });
    json_digest(b"sceneworks-flux3-anchor-request-v1\0", &value)
}

fn reference_carrier(value: &Conditioning) -> Option<Value> {
    let (kind, width, height, pixels) = match value {
        Conditioning::Reference { image, .. } => {
            ("RGB8", image.width, image.height, image.pixels.as_slice())
        }
        Conditioning::ReferenceRgba { image, .. } => {
            ("RGBA8", image.width, image.height, image.pixels.as_slice())
        }
        _ => return None,
    };
    let mut hash = Sha256::new();
    hash.update(b"flux3_native_reference_carrier_v1\0");
    hash.update(kind.as_bytes());
    hash.update([0]);
    hash.update(width.to_le_bytes());
    hash.update(height.to_le_bytes());
    hash.update((pixels.len() as u64).to_le_bytes());
    hash.update(pixels);
    Some(json!({
        "kind": kind,
        "width": width,
        "height": height,
        "bytes": pixels.len(),
        "sha256": format!("{:x}", hash.finalize()),
    }))
}

/// Exact observation of the executed `GenerationRequest` attached to `nativeOutput` and checked
/// immediately before permit consumption so memory execution cannot alter approved inputs.
pub fn actual_request_observation(request: &GenerationRequest) -> Value {
    json!({
        "prompt": request.prompt,
        "negativePrompt": request.negative_prompt,
        "width": request.width,
        "height": request.height,
        "count": request.count,
        "seed": request.seed,
        "steps": request.steps,
        "guidance": request.guidance,
        "trueCfg": request.true_cfg,
        "sampler": request.sampler,
        "scheduler": request.scheduler,
        "schedulerShift": request.scheduler_shift,
        "enhancePrompt": request.enhance_prompt,
        "layout": request
            .extensions
            .flux3
            .as_ref()
            .and_then(|flux3| flux3.layout.as_ref())
            .map(|layout| layout.to_json()),
        "layoutBindings": request
            .extensions
            .flux3
            .as_ref()
            .map(|flux3| flux3.layout_bindings.as_slice())
            .unwrap_or(&[])
            .iter()
            .map(|binding| {
                json!({
                    "instanceId": binding.id,
                    "originalSize": binding.original_size,
                    "orientation": binding.orientation,
                })
            })
            .collect::<Vec<_>>(),
        "referenceCarriers": request
            .conditioning
            .iter()
            .filter_map(reference_carrier)
            .collect::<Vec<_>>(),
        "conditioningCount": request.conditioning.len(),
    })
}

/// Snapshot the borrowed `LoadSpec` immediately before `registry.load`, matching
/// `verifyNativeResourceCapture`'s `actualLoadSpec` contract.
pub fn actual_load_spec_observation(
    backend: &str,
    provider_id: &str,
    tier: &str,
    spec: &LoadSpec,
) -> Result<Value, String> {
    fn source_json(value: &WeightsSource) -> Value {
        match value {
            WeightsSource::Dir(path) => json!({ "kind": "Dir", "path": path }),
            WeightsSource::File(path) => json!({ "kind": "File", "path": path }),
        }
    }
    let components = spec
        .components
        .iter()
        .map(|(name, value)| (name.clone(), source_json(value)))
        .collect::<Map<_, _>>();
    let adapters: Vec<Value> = spec
        .adapters
        .iter()
        .map(|adapter| {
            json!({
                "path": adapter.path,
                "scale": adapter.scale,
                "kind": format!("{:?}", adapter.kind),
                "passScales": adapter.pass_scales,
                "moeExpert": format!("{:?}", adapter.moe_expert),
            })
        })
        .collect();
    let mut value = json!({
        "schemaVersion": 1,
        "provenanceKind": "actual_borrowed_load_spec_before_catalog_load",
        "backend": backend,
        "provider": provider_id,
        "tier": tier,
        "weights": source_json(&spec.weights),
        "components": components,
        "adapters": adapters,
        "precision": format!("{:?}", spec.precision),
        "quantization": format!("{:?}", spec.quantize),
        "offloadPolicy": format!("{:?}", spec.offload_policy),
        "loadShape": format!("{:?}", spec.load_shape),
        "nativeDebugFormatVersion": 1,
        "nativeDebugSha256": format!("{:x}", Sha256::digest(format!("{spec:?}").as_bytes())),
    });
    value["sha256"] = json!(json_digest(b"flux3_actual_load_spec_v1\0", &value)?);
    Ok(value)
}

/// Build the `nativeOutput` receipt binding the actual returned RGB8 carrier, the executed
/// `GenerationRequest`, optional retained image metadata, and the immutable reservation event.
pub fn build_native_output_receipt(
    output: Option<&GenerationOutput>,
    executed_request: &GenerationRequest,
    reservation: Value,
    retained_output: Option<&Value>,
) -> Result<Value, String> {
    let Some(GenerationOutput::Images(images)) = output else {
        return Err(blocked("resource capture did not return an image carrier"));
    };
    if images.len() != 1 {
        return Err(blocked(
            "resource capture did not return exactly one real image",
        ));
    }
    let image = &images[0];
    let expected = u64::from(executed_request.width)
        .checked_mul(u64::from(executed_request.height))
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| blocked("resource RGB8 byte length overflow"))?;
    if image.width != executed_request.width
        || image.height != executed_request.height
        || image.pixels.len() as u64 != expected
    {
        return Err(blocked(
            "resource capture image geometry/byte length differs from executed request",
        ));
    }
    let mut hash = Sha256::new();
    hash.update(b"flux3_native_output_v1\0Images\0RGB8\0interleaved_host_u8\0");
    hash.update(image.width.to_le_bytes());
    hash.update(image.height.to_le_bytes());
    hash.update(expected.to_le_bytes());
    hash.update(&image.pixels);
    let mut receipt = json!({
        "schemaVersion": 1,
        "kind": "Images",
        "width": image.width,
        "height": image.height,
        "format": "RGB8",
        "representation": "interleaved_host_u8",
        "bytes": expected,
        "sha256": format!("{:x}", hash.finalize()),
        "identityDomain": "flux3_native_output_v1",
        "reservation": reservation,
        "actualGenerationRequest": actual_request_observation(executed_request),
    });
    if let Some(retained) = retained_output {
        receipt["retainedOutput"] = retained.clone();
    }
    Ok(receipt)
}

/// Apply typed Windows WDDM owned-process accounting to a capture fragment or envelope,
/// removing any legacy `observedMemory` alias so consumers never treat process accounting as
/// physical residency or CUDA allocator telemetry.
pub fn apply_typed_process_accounting(
    target: &mut Value,
    owned_memory: &Value,
) -> Result<(), String> {
    if owned_memory["kind"] != OWNED_PROCESS_MEMORY_KIND
        || owned_memory["physicalResidencyClaim"] != false
        || owned_memory["allocatorActivityClaim"] != false
    {
        return Err(blocked("owned collector typed accounting evidence missing"));
    }
    if let Some(object) = target.as_object_mut() {
        object.remove("observedMemory");
    }
    target["measurementKind"] = json!(OWNED_ACCOUNTING_KIND);
    target["ownedProcessMemory"] = owned_memory.clone();
    Ok(())
}

fn attach_owned_operating_conditions(envelope: &mut Value) -> Result<(), String> {
    let output = &envelope["nativeOutput"];
    let hardware = &output["reservation"]["hardwareObservation"];
    let proof = &hardware["proof"];
    if proof["sharedPolicy"]["sharingMode"] != "bounded-shared" {
        return Err(blocked(
            "owned accounting requires explicit bounded-shared producer policy",
        ));
    }
    let conditions = json!({
        "schemaVersion": 1,
        "sharingMode": "bounded-shared",
        "physicalGpuId": proof["physicalGpuId"],
        "gpuUuid": proof["gpuUuid"],
        "pciBusId": proof["pciBusId"],
        "observedAt": hardware["observedAt"],
        "totalDeviceBytes": proof["gpuHeadroom"]["totalBytes"],
        "freeDeviceBytes": proof["gpuHeadroom"]["freeBytes"],
        "foreignDedicatedBytes": proof["foreignGraphics"]["totalBytes"],
        "foreignProcessCount": proof["foreignGraphics"]["processes"],
        "foreignMaxProcessBytes": proof["foreignGraphics"]["maxProcessBytes"],
        "foreignProcessLimitBytes": proof["foreignGraphics"]["processLimitBytes"],
        "foreignTotalLimitBytes": proof["foreignGraphics"]["totalLimitBytes"],
        "observationScope": "producer-reservation-admission",
        "fitAuthorization": false,
        "exclusiveThroughputClaim": false,
        "physicalResidencyClaim": false,
    });
    for field in [
        "totalDeviceBytes",
        "freeDeviceBytes",
        "foreignDedicatedBytes",
        "foreignProcessCount",
        "foreignMaxProcessBytes",
        "foreignProcessLimitBytes",
        "foreignTotalLimitBytes",
    ] {
        if conditions[field].as_u64().is_none() {
            return Err(blocked(format!(
                "owned accounting operating condition {field} missing"
            )));
        }
    }
    let strategy = envelope
        .get("anchorFragment")
        .map(|value| &value["strategy"])
        .unwrap_or(&envelope["strategy"]);
    if !strategy.is_object() {
        return Err(blocked("owned accounting measured strategy missing"));
    }
    let recipe = json!({
        "schemaVersion": 1,
        "backend": "candle",
        "provider": envelope["actualLoadSpec"]["provider"],
        "tier": envelope["actualLoadSpec"]["tier"],
        "actualLoadSpecSha256": envelope["actualLoadSpec"]["sha256"],
        "actualGenerationRequestSha256": json_digest(
            b"flux3_observed_generation_request_v1\0",
            &output["actualGenerationRequest"],
        )?,
        "measuredStrategySha256": json_digest(b"flux3_observed_memory_strategy_v1\0", strategy)?,
        "invocationRequestSha256": output["reservation"]["requestSha256"],
    });
    let recipe_digest = json_digest(b"flux3_observed_execution_recipe_v1\0", &recipe)?;
    envelope["observedOperatingConditions"] = conditions.clone();
    envelope["observedExecutionRecipe"] = recipe.clone();
    envelope["observedExecutionRecipeSha256"] = json!(recipe_digest);
    if envelope.get("anchorFragment").is_some() {
        envelope["anchorFragment"]["observedOperatingConditions"] = conditions;
        envelope["anchorFragment"]["observedExecutionRecipe"] = recipe;
        envelope["anchorFragment"]["observedExecutionRecipeSha256"] =
            envelope["observedExecutionRecipeSha256"].clone();
        envelope["anchorFragmentSha256"] = json!(json_digest(
            b"flux3_canonical_anchor_fragment_v1\0",
            &envelope["anchorFragment"],
        )?);
    }
    Ok(())
}

/// Assemble the signed resource capture envelope verified by `verifyNativeResourceCapture` in
/// `scripts/lib/flux3-resource-contract.mjs` (for both `resource_anchor` and
/// `resource_supplemental` captures).
#[allow(clippy::too_many_arguments)]
pub fn assemble_resource_capture_envelope(
    request: &Value,
    bound_case: Option<&BoundResourceCase>,
    anchor_fragment: Value,
    executed_request: &GenerationRequest,
    native_output: Value,
    actual_load_spec: Value,
    generator: &dyn Generator,
) -> Result<Value, String> {
    let invocation_id = native_output
        .pointer("/reservation/invocationId")
        .and_then(Value::as_str)
        .ok_or_else(|| blocked("resource capture reservation missing invocationId"))?
        .to_owned();
    let case_id = native_output
        .pointer("/reservation/caseId")
        .and_then(Value::as_str)
        .ok_or_else(|| blocked("resource capture reservation missing caseId"))?
        .to_owned();
    let request_sha256 = native_output
        .pointer("/reservation/requestSha256")
        .and_then(Value::as_str)
        .ok_or_else(|| blocked("resource capture reservation missing requestSha256"))?
        .to_owned();
    let loaded_generator = json!({
        "provider": generator.descriptor().id,
        "backend": generator.descriptor().backend,
    });
    let owned_accounting = (anchor_fragment
        .get("measurementKind")
        .and_then(Value::as_str)
        == Some(OWNED_ACCOUNTING_KIND))
    .then(|| anchor_fragment.get("ownedProcessMemory").cloned())
    .flatten();

    let mut envelope = if let Some(bound) = bound_case {
        if case_id != bound.case_id || request_sha256 != bound.request_sha256 {
            return Err(blocked(
                "supplemental resource capture reservation identity differs from bound case",
            ));
        }
        let mut observation = json!({
            "schemaVersion": 1,
            "evidenceKind": "flux3_supplemental_resource_observation_v1",
            "anchorEligible": false,
            "captureId": invocation_id,
            "caseId": bound.case_id,
            "status": "OBSERVED",
            "resourceCase": bound.normalized_value,
            "requestSha256": bound.request_sha256,
            "inputInventory": bound.input_inventory,
            "nativeOutput": native_output,
            "actualRequest": {
                "prompt": executed_request.prompt,
                "negativePrompt": executed_request.negative_prompt,
                "width": executed_request.width,
                "height": executed_request.height,
                "count": executed_request.count,
                "seed": executed_request.seed,
                "steps": executed_request.steps,
                "guidance": executed_request.guidance,
                "enhancePrompt": executed_request.enhance_prompt,
                "referenceCount": executed_request.image_reference_count(),
                "layout": bound
                    .normalized_value
                    .pointer("/generation/layout")
                    .cloned()
                    .unwrap_or(Value::Null),
                "adapters": bound.normalized_value["adapters"].clone(),
            },
            "actualLoadSpec": actual_load_spec,
            "loadedGenerator": loaded_generator,
            "artifact": anchor_fragment["artifact"].clone(),
            "observedMemory": anchor_fragment["observedMemory"].clone(),
            "strategy": anchor_fragment["strategy"].clone(),
            "diagnostics": anchor_fragment["diagnostics"].clone(),
            "captureRequest": request,
            "inferencePin": crate::INFERENCE_PIN,
            "capturedAt": anchor_fragment["capturedAt"].clone(),
            "notAttested": [
                "saved product assets",
                "quality acceptance",
                "canonical calibration anchor",
                "warm repeat/cancellation/error scenarios",
            ],
        });
        if let Some(owned) = &owned_accounting {
            apply_typed_process_accounting(&mut observation, owned)?;
            attach_owned_operating_conditions(&mut observation)?;
        }
        observation
    } else {
        let anchor_fragment_sha256 =
            json_digest(b"flux3_canonical_anchor_fragment_v1\0", &anchor_fragment)?;
        let mut anchor_envelope = json!({
            "schemaVersion": 1,
            "evidenceKind": "flux3_native_resource_capture_envelope_v1",
            "anchorEligible": false,
            "captureId": invocation_id,
            "caseId": case_id,
            "requestSha256": request_sha256,
            "anchorFragmentSha256": anchor_fragment_sha256,
            "anchorFragment": anchor_fragment,
            "nativeOutput": native_output,
            "actualLoadSpec": actual_load_spec,
            "loadedGenerator": loaded_generator,
        });
        if let Some(owned) = &owned_accounting {
            apply_typed_process_accounting(&mut anchor_envelope, owned)?;
            attach_owned_operating_conditions(&mut anchor_envelope)?;
        }
        anchor_envelope
    };

    envelope["captureBindingSha256"] = json!(json_digest(
        b"flux3_native_capture_binding_v1\0",
        &envelope,
    )?);
    Ok(envelope)
}

/// Refuse unless an explicit self-test guard is set, the device is hidden, and no production
/// invocation/provider environment exists.
pub fn guard(env: &dyn Fn(&str) -> Option<String>) -> Result<(), String> {
    let enabled = env(SELF_TEST_ENV).as_deref() == Some("1")
        || env(LEGACY_FLUX3_SELF_TEST_ENV).as_deref() == Some("1");
    if !enabled {
        return Err(format!(
            "BLOCKED: native-boundary self-test is unreachable without {SELF_TEST_ENV}=1 (or {LEGACY_FLUX3_SELF_TEST_ENV}=1)"
        ));
    }
    if env("CUDA_VISIBLE_DEVICES").as_deref() != Some("-1") {
        return Err("BLOCKED: native-boundary self-test requires CUDA_VISIBLE_DEVICES=-1".into());
    }
    for key in PRODUCTION_ENV {
        if env(key).is_some() {
            return Err(format!(
                "BLOCKED: native-boundary self-test refused: production environment {key} is present"
            ));
        }
    }
    if env("SCENEWORKS_GPU_ID").is_some_and(|gpu| gpu != "cpu") {
        return Err("BLOCKED: native-boundary self-test refused: a GPU is selected".into());
    }
    Ok(())
}

fn current_exe_sha256() -> Result<String, String> {
    let path = std::env::current_exe().map_err(|e| format!("current executable: {e}"))?;
    let bytes = std::fs::read(&path).map_err(|e| format!("read current executable: {e}"))?;
    Ok(sha256_hex(&bytes))
}

fn exact_keys(value: &Value, keys: &[&str], label: &str) -> Result<(), String> {
    let mut actual: Vec<&str> = value
        .as_object()
        .ok_or_else(|| format!("{label} must be an object"))?
        .keys()
        .map(String::as_str)
        .collect();
    actual.sort_unstable();
    let mut expected = keys.to_vec();
    expected.sort_unstable();
    if actual != expected {
        return Err(format!("{label} must carry exactly {expected:?}"));
    }
    Ok(())
}

fn required_text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("{key} must be a non-empty string"))
}

struct GenericBoundaryPlan {
    lane: String,
    case_id: String,
    kind: String,
    request_sha256: String,
    width: u32,
    height: u32,
    calibration_fingerprint: String,
}

fn parse_boundary_case(case: &Value, lane: &str) -> Result<GenericBoundaryPlan, String> {
    exact_keys(
        case,
        &["invocationId", "caseId", "kind", "requestSha256", "request"],
        "self-test case",
    )?;
    let case_id = required_text(case, "caseId")?.to_owned();
    let kind = required_text(case, "kind")?.to_owned();
    let request_sha256 = required_text(case, "requestSha256")?.to_owned();
    crate::validate_lowercase_sha256(&request_sha256, "case.requestSha256")?;
    let inner_request = case
        .get("request")
        .ok_or_else(|| "self-test case.request must be an object".to_owned())?;
    let planned = crate::planned(inner_request)?;
    let backend = planned
        .get("backend")
        .and_then(Value::as_str)
        .ok_or_else(|| "self-test case.request.planned.backend must be a string".to_owned())?;
    if backend != lane {
        return Err(format!(
            "BLOCKED: self-test case {case_id} targets backend {backend:?}, expected {lane:?}"
        ));
    }
    let (width, height) = crate::target_geometry(inner_request).unwrap_or((512, 512));
    let calibration_fingerprint = planned
        .get("calibrationFingerprint")
        .and_then(Value::as_str)
        .unwrap_or("native-boundary-self-test-v1")
        .to_owned();
    Ok(GenericBoundaryPlan {
        lane: lane.to_owned(),
        case_id,
        kind,
        request_sha256,
        width,
        height,
        calibration_fingerprint,
    })
}

/// Counting, tensor-neutral generator stub used exclusively inside the zero-budget CPU self-test.
struct CountingGenerator {
    descriptor: ModelDescriptor,
    log: Rc<RefCell<Vec<&'static str>>>,
    generate_calls: Cell<usize>,
}

impl CountingGenerator {
    fn new(log: Rc<RefCell<Vec<&'static str>>>) -> Self {
        Self {
            descriptor: ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                id: "native-boundary-self-test",
                family: "generic-self-test",
                backend: "self-test",
                modality: Modality::Image,
                capabilities: Capabilities::default(),
                required_components: &[],
                control_kinds: None,
            },
            log,
            generate_calls: Cell::new(0),
        }
    }
}

struct CountingGuard;

impl RequestExecutionGuard for CountingGuard {
    fn finish(&mut self, _: MemoryRunOutcome) -> gen_core::Result<()> {
        Ok(())
    }
}

impl Generator for CountingGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
        Ok(())
    }

    fn prepare_memory_execution(
        &self,
        _: &GenerationRequest,
        context: &MemoryRunContext,
        _: Option<&RenderPlan>,
    ) -> gen_core::Result<Option<MemoryRunHandle<'_>>> {
        let mut contract = MemoryProviderContract::compatibility_default(
            self.descriptor.id,
            gen_core::MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        for capability in &mut contract.strategies {
            capability.support = MemoryStrategySupport::Implemented;
        }
        contract.calibration = Some(MemoryCalibrationIdentity::new(
            context.calibration_fingerprint.clone(),
            context.load_shape,
        ));
        let execution = PreparedMemoryExecution::from_contract(&contract, context)?;
        Ok(Some(MemoryRunHandle::new(execution, CountingGuard)))
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_calls.set(self.generate_calls.get() + 1);
        self.log.borrow_mut().push("generate");
        let total = request.steps.unwrap_or(1).max(1);
        progress(Progress::ConditioningComplete);
        progress(Progress::Step { current: 1, total });
        progress(Progress::Decoding);
        Ok(GenerationOutput::Images(vec![Image {
            width: request.width,
            height: request.height,
            pixels: vec![0; request.width as usize * request.height as usize * 3],
        }]))
    }
}

const RESERVATION_REQUIRED_KEYS: [&str; 12] = [
    "approvalFile",
    "admissionFile",
    "sourceSha",
    "binarySha256",
    "ledgerRoot",
    "ledgerId",
    "approvedPlanSha256",
    "invocationId",
    "backend",
    "caseId",
    "kind",
    "requestSha256",
];

const RESERVATION_ALLOWED_KEYS: [&str; 13] = [
    "approvalFile",
    "admissionFile",
    "adapterPid",
    "sourceSha",
    "binarySha256",
    "ledgerRoot",
    "ledgerId",
    "approvedPlanSha256",
    "invocationId",
    "backend",
    "caseId",
    "kind",
    "requestSha256",
];

/// Shared production + self-test reservation input validator: rejects unknown or missing fields,
/// checks backend/case/kind/digest bindings, and stamps the current adapter PID.
pub fn parse_production_reservation_input(
    invocation: &str,
    expected_backend: &str,
    expected_case_id: Option<&str>,
    expected_kind: Option<&str>,
    expected_request_sha256: Option<&str>,
) -> Result<Value, String> {
    let mut input: Value = serde_json::from_str(invocation).map_err(blocked)?;
    let object = input
        .as_object()
        .ok_or_else(|| blocked("reservation invocation must be an object"))?;
    for key in object.keys() {
        if !RESERVATION_ALLOWED_KEYS.contains(&key.as_str()) {
            return Err(blocked(format!(
                "unknown reservation invocation field {key}"
            )));
        }
    }
    for key in RESERVATION_REQUIRED_KEYS {
        required_text(&input, key).map_err(blocked)?;
    }
    let kind = input["kind"].as_str().unwrap_or_default();
    if !matches!(kind, "resource_anchor" | "resource_supplemental") {
        return Err(blocked(format!(
            "unsupported reservation kind {kind:?}; expected resource_anchor or resource_supplemental"
        )));
    }
    let request_sha = input["requestSha256"].as_str().unwrap_or_default();
    crate::validate_lowercase_sha256(request_sha, "reservation.requestSha256").map_err(blocked)?;
    if input["backend"].as_str() != Some(expected_backend) {
        return Err(blocked(
            "reservation target backend differs from actual native invocation",
        ));
    }
    if let Some(case_id) = expected_case_id {
        if input["caseId"].as_str() != Some(case_id) {
            return Err(blocked(
                "reservation target/request differs from actual native invocation",
            ));
        }
    }
    if let Some(expected_kind) = expected_kind {
        if kind != expected_kind {
            return Err(blocked(
                "reservation target/request differs from actual native invocation",
            ));
        }
    }
    if let Some(expected_sha) = expected_request_sha256 {
        if request_sha != expected_sha {
            return Err(blocked(
                "reservation target/request differs from actual native invocation",
            ));
        }
    }
    input["adapterPid"] = json!(std::process::id());
    Ok(input)
}

fn validate_reservation_input(
    plan: &GenericBoundaryPlan,
    invocation: &str,
) -> Result<Value, String> {
    parse_production_reservation_input(
        invocation,
        &plan.lane,
        Some(&plan.case_id),
        Some(&plan.kind),
        Some(&plan.request_sha256),
    )
}

/// Shared production + self-test reservation transport wrapper: invokes the ledger transport and
/// verifies every returned identity and hardware/build/PID observation field.
pub fn spawn_reservation(
    input: Value,
    transport: impl FnOnce(&Value) -> Result<Value, String>,
) -> Result<Value, String> {
    let event = transport(&input)?;
    for field in [
        "ledgerId",
        "approvedPlanSha256",
        "invocationId",
        "backend",
        "caseId",
        "kind",
        "requestSha256",
    ] {
        if event[field] != input[field] {
            return Err(blocked("reservation response identity mismatch"));
        }
    }
    required_text(&event, "eventSha256")?;
    for field in [
        "adapterPid",
        "sourceSha",
        "binarySha256",
        "approvedPlanSha256",
        "invocationId",
        "caseId",
        "requestSha256",
    ] {
        if event["hardwareObservation"][field] != input[field] {
            return Err(blocked("observed hardware/build/PID binding mismatch"));
        }
    }
    Ok(event)
}

/// Production single-use permit reservation transport backed by `scripts/flux3-resource-reserve.mjs`.
pub fn reserve_with_node_script(
    input: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Value, String> {
    let node = env(RESOURCE_BUDGET_NODE_ENV)
        .or_else(|| env(LEGACY_FLUX3_BUDGET_NODE_ENV))
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            blocked(format!(
                "missing required Node executable binding ({RESOURCE_BUDGET_NODE_ENV} or {LEGACY_FLUX3_BUDGET_NODE_ENV})"
            ))
        })?;
    let script = env("SCENEWORKS_RESOURCE_RESERVE_SCRIPT")
        .filter(|value| !value.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/flux3-resource-reserve.mjs")
        });
    let mut child = Command::new(node)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(blocked)?;
    let write = child
        .stdin
        .take()
        .ok_or_else(|| blocked("reservation stdin unavailable"))?
        .write_all(&serde_json::to_vec(input).map_err(blocked)?);
    let result = child.wait_with_output().map_err(blocked)?;
    write.map_err(blocked)?;
    if !result.status.success() {
        return Err(blocked(String::from_utf8_lossy(&result.stderr).trim()));
    }
    serde_json::from_slice(&result.stdout).map_err(blocked)
}

fn scripted_ledger(permits: &RefCell<BTreeSet<String>>, input: &Value) -> Result<Value, String> {
    let id = input["invocationId"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    if !permits.borrow_mut().remove(&id) {
        return Err("BLOCKED: scripted permit missing or already spent".into());
    }
    let mut event = input.clone();
    let canonical = serde_json::to_vec(input).map_err(|e| e.to_string())?;
    event["eventSha256"] = json!(sha256_hex(&canonical));
    event["selfTest"] = json!(true);
    event["hardwareObservation"] = json!({
        "adapterPid": input["adapterPid"],
        "sourceSha": input["sourceSha"],
        "binarySha256": input["binarySha256"],
        "approvedPlanSha256": input["approvedPlanSha256"],
        "invocationId": input["invocationId"],
        "caseId": input["caseId"],
        "requestSha256": input["requestSha256"],
        "selfTest": true,
    });
    Ok(event)
}

fn render_guarded(
    plan: &GenericBoundaryPlan,
    generator: &dyn Generator,
    reserve: &mut dyn FnMut() -> Result<Value, String>,
) -> Result<Value, String> {
    let mut request = GenerationRequest {
        prompt: "native boundary self-test".to_owned(),
        width: plan.width,
        height: plan.height,
        count: 1,
        seed: Some(1),
        steps: Some(1),
        ..Default::default()
    };
    let context = MemoryRunContext {
        selection: MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: MemoryStrategyParameters::default(),
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
        },
        optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
        calibration_abi: 1,
        calibration_fingerprint: plan.calibration_fingerprint.clone(),
        load_shape: gen_core::LoadShape::EagerMaterialization,
        mode: MemoryMode::TextToImage,
        has_reference: false,
        use_pid: false,
        has_phases: false,
        geometry: MemoryGeometry {
            width: plan.width,
            height: plan.height,
            batch: 1,
            frames: 1,
            reference_count: 0,
        },
        reference_resources: None,
        overlay: None,
        budget: MemoryBudget {
            total_bytes: 1_u64 << 34,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 1,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: format!("native-boundary-self-test@{}", crate::INFERENCE_PIN),
        low_res_start: None,
    };
    let mut handle = generator
        .prepare_memory_execution(&request, &context, None)
        .map_err(|e| format!("prepare memory execution: {e}"))?
        .ok_or_else(|| "generator returned no memory run handle".to_owned())?;
    handle
        .apply_to_request(&mut request)
        .map_err(|e| format!("apply memory execution: {e}"))?;
    let (execution, mut guard) = handle.into_parts();
    let mut observer = execution.observer();
    let phase_identity = gen_core::render::RenderPhaseIdentity {
        pass: 0,
        phase: 0,
        geometry: execution.geometry,
    };
    // Reserve MUST precede `Generator::generate` unconditionally.
    let reservation = match reserve() {
        Ok(event) => event,
        Err(error) => {
            let _ = guard.finish(MemoryRunOutcome::Error {
                message: error.clone(),
            });
            return Err(error);
        }
    };
    observer
        .on_enter_phase(gen_core::MemoryPhase::Conditioning, &phase_identity)
        .map_err(|e| e.to_string())?;
    let outcome = generator.generate(&request, &mut |_| {});
    let _ = observer.on_leave_phase(gen_core::MemoryPhase::Conditioning);
    let run_outcome = match &outcome {
        Ok(_) => MemoryRunOutcome::Complete,
        Err(error) => MemoryRunOutcome::Error {
            message: error.to_string(),
        },
    };
    guard.finish(run_outcome).map_err(|e| e.to_string())?;
    outcome.map_err(|e| e.to_string())?;
    Ok(reservation)
}

struct AttemptOutcome {
    ok: bool,
    reserve_calls: usize,
    generate_calls: usize,
    order: Vec<&'static str>,
}

fn attempt(
    plan: &GenericBoundaryPlan,
    permits: &RefCell<BTreeSet<String>>,
    invocation: &str,
) -> AttemptOutcome {
    let log = Rc::new(RefCell::new(Vec::new()));
    let generator = CountingGenerator::new(log.clone());
    let reserve_calls = Cell::new(0usize);
    let mut reserve = || -> Result<Value, String> {
        reserve_calls.set(reserve_calls.get() + 1);
        log.borrow_mut().push("reserve");
        let input = validate_reservation_input(plan, invocation)?;
        spawn_reservation(input, |input| scripted_ledger(permits, input))
    };
    let ok = render_guarded(plan, &generator, &mut reserve).is_ok();
    let order = log.borrow().clone();
    AttemptOutcome {
        ok,
        reserve_calls: reserve_calls.get(),
        generate_calls: generator.generate_calls.get(),
        order,
    }
}

/// Execute the zero-budget CPU native-boundary self-test for any registered backend binary.
pub fn native_boundary_self_test(request: &Value, lane: &str) -> Result<Value, String> {
    guard(&|key| std::env::var(key).ok())?;
    run_self_test_with_sha(request, lane, &current_exe_sha256()?)
}

/// Deterministic unit-testable entry point taking an explicit `binary_sha`.
pub fn run_self_test_with_sha(
    request: &Value,
    lane: &str,
    binary_sha: &str,
) -> Result<Value, String> {
    exact_keys(
        request,
        &[
            "action",
            "lane",
            "expectedBinarySha256",
            "buildReceiptSha256",
            "buildReceiptBinarySha256",
            "sourceSha",
            "inferenceMainSha",
            "cases",
        ],
        "self-test request",
    )?;
    let action = required_text(request, "action")?;
    if (action != SELF_TEST_ACTION && action != LEGACY_FLUX3_SELF_TEST_ACTION)
        || required_text(request, "lane")? != lane
    {
        return Err("BLOCKED: self-test action/lane differs from this sealed binary".into());
    }
    let expected = required_text(request, "expectedBinarySha256")?;
    if expected != binary_sha || required_text(request, "buildReceiptBinarySha256")? != binary_sha {
        return Err(
            "BLOCKED: sealed binary hash mismatch: this executable is not the approved build"
                .into(),
        );
    }
    let build_receipt = required_text(request, "buildReceiptSha256")?;
    let source = required_text(request, "sourceSha")?;
    if required_text(request, "inferenceMainSha")? != crate::INFERENCE_PIN {
        return Err("BLOCKED: self-test inference identity differs from this binary's pin".into());
    }
    let cases = request["cases"]
        .as_array()
        .filter(|cases| !cases.is_empty())
        .ok_or_else(|| "self-test requires at least one resource case".to_owned())?;
    let mut seen = BTreeSet::new();
    let mut proofs = Vec::new();
    for case in cases {
        let plan = parse_boundary_case(case, lane)?;
        let invocation_id = required_text(case, "invocationId")?.to_owned();
        if !seen.insert(invocation_id.clone()) {
            return Err("BLOCKED: duplicate self-test invocation".into());
        }
        let binding = |request_sha: &str, case_id: &str| {
            json!({
                "approvalFile": "SELF-TEST-NO-APPROVAL-FILE",
                "admissionFile": "SELF-TEST-NO-ADMISSION-FILE",
                "adapterPid": 0,
                "sourceSha": source,
                "binarySha256": binary_sha,
                "ledgerRoot": "SELF-TEST-SCRIPTED-LEDGER",
                "ledgerId": "SELF-TEST-SCRIPTED-LEDGER",
                "approvedPlanSha256": "SELF-TEST-NOT-A-CAMPAIGN-PLAN",
                "invocationId": invocation_id,
                "backend": lane,
                "caseId": case_id,
                "kind": plan.kind,
                "requestSha256": request_sha,
            })
            .to_string()
        };
        let valid = binding(&plan.request_sha256, &plan.case_id);
        let fresh = || RefCell::new(BTreeSet::from([invocation_id.clone()]));

        let ledger = fresh();
        let first = attempt(&plan, &ledger, &valid);
        if !first.ok
            || first.reserve_calls != 1
            || first.generate_calls != 1
            || first.order != ["reserve", "generate"]
        {
            return Err(format!(
                "BLOCKED: {}: expected one reservation before exactly one generate, observed ok={} reserve={} generate={} order={:?}",
                plan.case_id, first.ok, first.reserve_calls, first.generate_calls, first.order
            ));
        }
        let reused = attempt(&plan, &ledger, &valid);
        let missing = attempt(&plan, &RefCell::new(BTreeSet::new()), &valid);
        let wrong_digest = attempt(&plan, &fresh(), &binding(&"0".repeat(64), &plan.case_id));
        let wrong_case = attempt(
            &plan,
            &fresh(),
            &binding(&plan.request_sha256, "not-this-case"),
        );
        for (label, outcome) in [
            ("reused", &reused),
            ("missing", &missing),
            ("mismatched-digest", &wrong_digest),
            ("mismatched-case", &wrong_case),
        ] {
            if outcome.ok || outcome.generate_calls != 0 {
                return Err(format!(
                    "BLOCKED: {}: {label} permit must refuse before any generate (generate={})",
                    plan.case_id, outcome.generate_calls
                ));
            }
        }
        proofs.push(json!({
            "invocationId": invocation_id,
            "caseId": plan.case_id,
            "kind": plan.kind,
            "requestSha256": plan.request_sha256,
            "valid": { "reserveCalls": 1, "generateCalls": 1, "order": ["reserve", "generate"] },
            "reused": { "refused": true, "generateCalls": 0 },
            "missing": { "refused": true, "generateCalls": 0 },
            "mismatchedDigest": { "refused": true, "generateCalls": 0 },
            "mismatchedCase": { "refused": true, "generateCalls": 0 },
        }));
    }
    let kind = if action == LEGACY_FLUX3_SELF_TEST_ACTION {
        "flux3-native-boundary-self-test-receipt"
    } else {
        "native-boundary-self-test-receipt"
    };
    Ok(json!({
        "schemaVersion": 1,
        "kind": kind,
        "mode": "zero-budget-cpu-self-test: generic permit/render/reservation path, counting generator, scripted single-use ledger; no weights, device or provider",
        "lane": lane,
        "binarySha256": binary_sha,
        "buildReceiptSha256": build_receipt,
        "sourceSha": source,
        "inferenceMainSha": crate::INFERENCE_PIN,
        "campaignPermitsConsumed": 0,
        "cases": proofs,
    }))
}

// ---------------------------------------------------------------------------------------------
// Generic owned-process memory accounting transport (Windows WDDM)
// ---------------------------------------------------------------------------------------------

pub fn bounded_remaining(
    deadline_ms: u64,
    timeout_seconds: u64,
    now_ms: u64,
) -> Result<Duration, String> {
    if !(60..=10800).contains(&timeout_seconds) {
        return Err("owned collector fixed timeout is invalid".to_owned());
    }
    let remaining = deadline_ms
        .checked_sub(now_ms)
        .filter(|remaining| *remaining > 0 && *remaining <= timeout_seconds * 1000)
        .ok_or("owned collector fixed deadline expired or extended")?;
    Ok(Duration::from_millis(remaining))
}

fn fixed_admission_deadline() -> Result<(u64, Instant), String> {
    let raw_invocation = std::env::var("SCENEWORKS_RESOURCE_INVOCATION")
        .or_else(|_| std::env::var("SCENEWORKS_FLUX3_INVOCATION"))
        .map_err(|_| "owned collector invocation binding missing")?;
    let invocation: Value = serde_json::from_str(&raw_invocation)
        .map_err(|_| "owned collector invocation binding invalid")?;
    let file = invocation["admissionFile"]
        .as_str()
        .ok_or("owned collector admission path missing")?;
    let admission: Value = serde_json::from_slice(
        &std::fs::read(file).map_err(|_| "owned collector admission unreadable")?,
    )
    .map_err(|_| "owned collector admission invalid")?;
    let deadline_ms = admission["runDeadline"]
        .as_u64()
        .ok_or("owned collector fixed deadline missing")?;
    let timeout_seconds = admission["timeoutSeconds"]
        .as_u64()
        .ok_or("owned collector fixed timeout missing")?;
    let origin = Instant::now();
    let now_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "owned collector wall clock invalid")?
            .as_millis(),
    )
    .map_err(|_| "owned collector wall clock overflow")?;
    let remaining = bounded_remaining(deadline_ms, timeout_seconds, now_ms)?;
    let deadline = origin
        .checked_add(remaining)
        .ok_or("owned collector deadline overflow")?;
    Ok((deadline_ms, deadline))
}

pub fn safe_protocol_refusal(response: &Value) -> String {
    let code = match response["failureCode"].as_str() {
        Some("OWNED_MEMORY_CAPTURE_REFUSED") => "OWNED_MEMORY_CAPTURE_REFUSED",
        Some("FLUX3_OWNED_MEMORY_CAPTURE_REFUSED") => "FLUX3_OWNED_MEMORY_CAPTURE_REFUSED",
        _ => "INVALID_OWNED_COLLECTOR_FAILURE",
    };
    let phase = response["phase"]
        .as_str()
        .filter(|value| {
            [
                "startup",
                "capture",
                "hardware_monitor",
                "counter_sampler",
                "terminal_guard",
            ]
            .contains(value)
        })
        .unwrap_or("capture");
    let class = response["errorClass"]
        .as_str()
        .filter(|value| {
            [
                "Error",
                "AssertionError",
                "AbortError",
                "TypeError",
                "SyntaxError",
            ]
            .contains(value)
        })
        .unwrap_or("Error");
    format!("owned memory accounting refused: code={code} phase={phase} class={class}")
}

/// Return true when a Candle capture should use Windows WDDM owned-process memory accounting
/// instead of device-delta `VramProbe` telemetry.
pub fn should_use_owned_process_accounting(
    is_windows: bool,
    request: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> bool {
    if !is_windows || request.get("endpoint").is_some() || request.get("sdxlEndpoint").is_some() {
        return false;
    }
    request_requires_resource_permit(request) || active_invocation_env(env).is_some()
}

/// Pure phase-transition state machine for Windows owned-process memory accounting.
///
/// Tracks `promptUpsampling` (when requested), `conditioning`, `denoise`, and `decode` boundaries
/// from `gen_core::Progress` events so both `memory-candle-adapter` on Windows and portable CPU
/// unit tests enforce the exact same fail-closed boundary protocol.
#[derive(Debug, Clone)]
pub struct OwnedProcessPhaseTracker {
    pup_enabled: bool,
    pup_pending: bool,
    pup_complete: bool,
    current_phase: gen_core::MemoryPhase,
}

impl OwnedProcessPhaseTracker {
    pub fn new(pup_enabled: bool) -> Self {
        Self {
            pup_enabled,
            pup_pending: pup_enabled,
            pup_complete: false,
            current_phase: gen_core::MemoryPhase::Conditioning,
        }
    }

    pub fn begin_phase_window(&mut self) -> &'static str {
        self.current_phase = gen_core::MemoryPhase::Conditioning;
        self.pup_pending = self.pup_enabled;
        self.pup_complete = false;
        if self.pup_enabled {
            "promptUpsampling"
        } else {
            "conditioning"
        }
    }

    pub fn on_progress(&mut self, progress: Progress) -> Result<Option<&'static str>, String> {
        if matches!(progress, Progress::PromptUpsamplingComplete) {
            if self.pup_pending {
                self.pup_pending = false;
                self.pup_complete = true;
                return Ok(Some("conditioning"));
            }
            if !self.pup_complete {
                return Err("unexpected_phase_boundary: PUP bypass emitted completion".to_owned());
            }
            return Ok(None);
        }
        if self.pup_pending
            && matches!(
                progress,
                Progress::Loading(gen_core::LoadPhase::TextEncoder)
                    | Progress::ConditioningComplete
                    | Progress::Step { .. }
                    | Progress::Decoding
            )
        {
            return Err(
                "missing_phase_boundary: PromptUpsamplingComplete required before text conditioning"
                    .to_owned(),
            );
        }
        if let Some(next) =
            crate::generic_runner::next_telemetry_phase(self.current_phase, progress)
        {
            self.current_phase = next;
            return Ok(Some(match next {
                gen_core::MemoryPhase::Conditioning => "conditioning",
                gen_core::MemoryPhase::Denoise => "denoise",
                gen_core::MemoryPhase::Decode => "decode",
            }));
        }
        Ok(None)
    }

    pub fn finish_phase_window(&self) -> Result<(), String> {
        if self.current_phase != gen_core::MemoryPhase::Decode {
            return Err("owned memory accounting omitted a measured phase boundary".to_owned());
        }
        Ok(())
    }
}

/// Generic Windows owned-process memory accounting transport.
pub struct OwnedProcessMemory {
    child: Child,
    input: ChildStdin,
    responses: Receiver<Result<Value, String>>,
    sequence: u64,
    finished: bool,
    run_deadline: Instant,
}

impl OwnedProcessMemory {
    pub fn start(collector_script: &Path) -> Result<Self, String> {
        if !cfg!(target_os = "windows") {
            return Err("owned-process accounting requires Windows WDDM".to_owned());
        }
        let (deadline_ms, run_deadline) = fixed_admission_deadline()?;
        let node = std::env::var("SCENEWORKS_RESOURCE_BUDGET_NODE")
            .or_else(|_| std::env::var("SCENEWORKS_FLUX3_BUDGET_NODE"))
            .map_err(|error| format!("owned sampler Node binding: {error}"))?;
        let mut child = Command::new(node)
            .arg(collector_script)
            .arg(std::process::id().to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("start owned memory collector: {error}"))?;
        let input = child.stdin.take().ok_or("owned collector stdin missing")?;
        let output = child
            .stdout
            .take()
            .ok_or("owned collector stdout missing")?;
        let (sender, responses) = mpsc::sync_channel(2);
        std::thread::spawn(move || {
            let mut reader = BufReader::new(output);
            loop {
                let mut bytes = Vec::new();
                let response = match reader
                    .by_ref()
                    .take(1024 * 1024 + 1)
                    .read_until(b'\n', &mut bytes)
                {
                    Ok(0) => break,
                    Ok(_) if bytes.len() > 1024 * 1024 || bytes.last() != Some(&b'\n') => {
                        Err("owned collector response bound/truncation".to_owned())
                    }
                    Ok(_) => serde_json::from_slice(&bytes)
                        .map_err(|error| format!("owned collector invalid response: {error}")),
                    Err(error) => Err(format!("owned collector read: {error}")),
                };
                let failed = response.is_err();
                if sender.send(response).is_err() || failed {
                    break;
                }
            }
        });
        let mut collector = Self {
            child,
            input,
            responses,
            sequence: 0,
            finished: false,
            run_deadline,
        };
        let startup_wait = collector.remaining_wait()?.min(Duration::from_secs(45));
        let ready = collector.receive(startup_wait)?;
        if ready["ready"] != true
            || ready["identity"]["pid"] != std::process::id()
            || ready["runDeadline"] != deadline_ms
        {
            return Err("owned collector READY/PID/deadline mismatch".to_owned());
        }
        collector.boundary(Some("load"))?;
        Ok(collector)
    }

    fn remaining_wait(&self) -> Result<Duration, String> {
        self.run_deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| "owned collector fixed deadline expired".to_owned())
    }

    fn receive(&mut self, timeout: Duration) -> Result<Value, String> {
        let response = self
            .responses
            .recv_timeout(timeout)
            .map_err(|error| format!("owned collector missing response: {error}"))??;
        if response["ok"] != true {
            return Err(safe_protocol_refusal(&response));
        }
        Ok(response)
    }

    pub fn check_health(&mut self) -> Result<(), String> {
        match self.responses.try_recv() {
            Err(mpsc::TryRecvError::Empty) => Ok(()),
            Err(mpsc::TryRecvError::Disconnected) => Err("owned collector disconnected".to_owned()),
            Ok(Err(error)) => Err(error),
            Ok(Ok(response)) => Err(safe_protocol_refusal(&response)),
        }
    }

    pub fn boundary(&mut self, phase: Option<&str>) -> Result<Value, String> {
        if self.finished {
            return Err("owned collector already finished".to_owned());
        }
        self.sequence += 1;
        let command = json!({ "op": "boundary", "phase": phase, "id": self.sequence });
        serde_json::to_writer(&mut self.input, &command)
            .map_err(|error| format!("owned collector command: {error}"))?;
        self.input
            .write_all(b"\n")
            .and_then(|()| self.input.flush())
            .map_err(|error| format!("owned collector stdin: {error}"))?;
        let remaining = self.remaining_wait()?;
        let timeout = if phase.is_none() {
            remaining
        } else {
            remaining.min(Duration::from_secs(10))
        };
        let response = self.receive(timeout)?;
        if response["id"] != self.sequence {
            return Err("owned collector boundary identity mismatch".to_owned());
        }
        Ok(response)
    }

    pub fn finish(mut self) -> Result<Value, String> {
        let response = self.boundary(None)?;
        let evidence = response["evidence"].clone();
        if evidence["kind"] != OWNED_PROCESS_MEMORY_KIND
            || evidence["physicalResidencyClaim"] != false
            || evidence["allocatorActivityClaim"] != false
        {
            return Err("owned collector typed accounting evidence missing".to_owned());
        }
        self.finished = true;
        Ok(evidence)
    }
}

impl Drop for OwnedProcessMemory {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_accepts_generic_and_legacy_self_test_env_and_refuses_production() {
        let base = |key: &str| match key {
            "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            _ => None,
        };
        assert!(guard(&base).is_ok());

        let legacy = |key: &str| match key {
            "SCENEWORKS_FLUX3_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            _ => None,
        };
        assert!(guard(&legacy).is_ok());

        let missing_guard = |key: &str| match key {
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            _ => None,
        };
        assert!(guard(&missing_guard).is_err());

        let with_gpu = |key: &str| match key {
            "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("0".to_owned()),
            _ => None,
        };
        assert!(guard(&with_gpu).is_err());

        let with_prod = |key: &str| match key {
            "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            "SCENEWORKS_FLUX3_INVOCATION" => Some("{}".to_owned()),
            _ => None,
        };
        assert!(guard(&with_prod).is_err());
    }

    #[test]
    fn self_test_proves_permit_before_generate_for_both_generic_and_legacy_actions() {
        let sha = "a".repeat(64);
        let receipt_sha = "b".repeat(64);
        let req_sha = "c".repeat(64);
        for (action, expected_kind) in [
            (SELF_TEST_ACTION, "native-boundary-self-test-receipt"),
            (
                LEGACY_FLUX3_SELF_TEST_ACTION,
                "flux3-native-boundary-self-test-receipt",
            ),
        ] {
            let request = json!({
                "action": action,
                "lane": "mlx",
                "expectedBinarySha256": sha,
                "buildReceiptSha256": receipt_sha,
                "buildReceiptBinarySha256": sha,
                "sourceSha": "1".repeat(40),
                "inferenceMainSha": crate::INFERENCE_PIN,
                "cases": [{
                    "invocationId": "inv-1",
                    "caseId": "mlx.generic.case.bf16",
                    "kind": "resource_anchor",
                    "requestSha256": req_sha,
                    "request": {
                        "action": "run",
                        "planned": {
                            "backend": "mlx",
                            "calibrationFingerprint": "fp-v1",
                            "target": {
                                "geometry": { "width": 64, "height": 64, "batch": 1, "frames": 1 }
                            }
                        }
                    }
                }]
            });
            let receipt = run_self_test_with_sha(&request, "mlx", &sha).unwrap();
            assert_eq!(receipt["kind"], expected_kind);
            assert_eq!(receipt["campaignPermitsConsumed"], 0);
            assert_eq!(
                receipt["cases"][0]["valid"]["order"],
                json!(["reserve", "generate"])
            );
            assert_eq!(receipt["cases"][0]["reused"]["generateCalls"], 0);
            assert_eq!(receipt["cases"][0]["missing"]["generateCalls"], 0);
            assert_eq!(receipt["cases"][0]["mismatchedDigest"]["generateCalls"], 0);
            assert_eq!(receipt["cases"][0]["mismatchedCase"]["generateCalls"], 0);
        }
    }

    #[test]
    fn fixed_deadline_wait_never_extends_the_approved_timeout() {
        assert_eq!(
            bounded_remaining(61000, 60, 1000).unwrap(),
            Duration::from_secs(60)
        );
        assert_eq!(
            bounded_remaining(61000, 60, 56000).unwrap(),
            Duration::from_secs(5)
        );
        for (deadline, timeout, now) in [
            (0, 60, 1000),
            (1000, 60, 1000),
            (999, 60, 1000),
            (61001, 60, 1000),
            (61000, 0, 1000),
            (61000, 59, 1000),
            (61000, 10801, 1000),
            (u64::MAX, 60, 1000),
        ] {
            assert!(bounded_remaining(deadline, timeout, now).is_err());
        }
    }

    #[test]
    fn protocol_failures_retain_safe_diagnosis_without_raw_data() {
        let response = json!({
            "ok": false,
            "failureCode": "FLUX3_OWNED_MEMORY_CAPTURE_REFUSED",
            "phase": "hardware_monitor",
            "errorClass": "AssertionError",
            "error": "DECLARED_PRIVATE_SENTINEL"
        });
        let message = safe_protocol_refusal(&response);
        assert!(message.contains("FLUX3_OWNED_MEMORY_CAPTURE_REFUSED"));
        assert!(message.contains("hardware_monitor"));
        assert!(message.contains("AssertionError"));
        assert!(!message.contains("DECLARED_PRIVATE_SENTINEL"));
        let hostile = json!({
            "failureCode": "DECLARED_PRIVATE_SENTINEL",
            "phase": "DECLARED_PRIVATE_SENTINEL",
            "errorClass": "DECLARED_PRIVATE_SENTINEL"
        });
        assert!(!safe_protocol_refusal(&hostile).contains("DECLARED_PRIVATE_SENTINEL"));
    }

    #[test]
    fn owned_process_accounting_selection_and_phase_tracker_enforce_contract() {
        let empty_env = |_: &str| None;
        let active_env = |key: &str| {
            (key == LEGACY_FLUX3_INVOCATION_ENV).then(|| "{\"invocationId\":\"inv-1\"}".to_owned())
        };
        let plain = json!({ "action": "run", "planned": { "backend": "candle" } });
        let anchor = json!({
            "action": "run",
            "resourceEnvelope": true,
            "planned": { "backend": "candle" },
        });
        let supplemental = json!({
            "action": "run",
            "resourceCase": { "caseId": "case-1" },
            "planned": { "backend": "candle" },
        });
        let endpoint = json!({
            "action": "endpoint_capture",
            "endpoint": "resident",
            "resourceEnvelope": true,
        });

        assert!(!should_use_owned_process_accounting(
            true, &plain, &empty_env
        ));
        assert!(should_use_owned_process_accounting(
            true,
            &plain,
            &active_env
        ));
        assert!(should_use_owned_process_accounting(
            true, &anchor, &empty_env
        ));
        assert!(should_use_owned_process_accounting(
            true,
            &supplemental,
            &empty_env
        ));
        assert!(!should_use_owned_process_accounting(
            false,
            &anchor,
            &active_env
        ));
        assert!(!should_use_owned_process_accounting(
            true,
            &endpoint,
            &active_env
        ));

        // Standard (non-PUP) phase tracker transitions cleanly across conditioning -> denoise -> decode.
        let mut tracker = OwnedProcessPhaseTracker::new(false);
        assert_eq!(tracker.begin_phase_window(), "conditioning");
        assert_eq!(
            tracker.on_progress(Progress::ConditioningComplete).unwrap(),
            Some("denoise")
        );
        assert_eq!(
            tracker.on_progress(Progress::Decoding).unwrap(),
            Some("decode")
        );
        assert!(tracker.finish_phase_window().is_ok());

        // Bypass PUP emitting PromptUpsamplingComplete must fail closed.
        let mut bypass = OwnedProcessPhaseTracker::new(false);
        assert_eq!(bypass.begin_phase_window(), "conditioning");
        assert!(bypass
            .on_progress(Progress::PromptUpsamplingComplete)
            .is_err());

        // PUP-enabled tracker requires PromptUpsamplingComplete before conditioning/denoise/decode.
        let mut pup = OwnedProcessPhaseTracker::new(true);
        assert_eq!(pup.begin_phase_window(), "promptUpsampling");
        assert_eq!(
            pup.on_progress(Progress::PromptUpsamplingComplete).unwrap(),
            Some("conditioning")
        );
        assert_eq!(
            pup.on_progress(Progress::Step {
                current: 1,
                total: 4
            })
            .unwrap(),
            Some("denoise")
        );
        assert_eq!(pup.on_progress(Progress::Decoding).unwrap(), Some("decode"));
        assert!(pup.finish_phase_window().is_ok());

        // Missing PromptUpsamplingComplete before text encoder/conditioning fails closed.
        let mut missing_pup = OwnedProcessPhaseTracker::new(true);
        assert_eq!(missing_pup.begin_phase_window(), "promptUpsampling");
        assert!(missing_pup
            .on_progress(Progress::ConditioningComplete)
            .is_err());

        // Omitting Decode fails closed on finish.
        let mut missing_decode = OwnedProcessPhaseTracker::new(false);
        assert_eq!(missing_decode.begin_phase_window(), "conditioning");
        assert_eq!(
            missing_decode
                .on_progress(Progress::ConditioningComplete)
                .unwrap(),
            Some("denoise")
        );
        assert!(missing_decode.finish_phase_window().is_err());
    }
}
