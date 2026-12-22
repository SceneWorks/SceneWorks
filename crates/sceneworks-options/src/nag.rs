//! Portable NAG wire adapters; the inference policy owns numeric and CFG semantics.
use crate::contracts::JsonObject;
use crate::request_validation::ValidationRefusal;
pub use gen_core_nag_policy::{
    resolve_nag, NagCapability, NagConfig, NagExecutionReport, NagGuidance, NagPolicyError,
    NagVideoRows, NagWorkspace,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const NAG_KEY: &str = "nag";
/// `model["nagModes"]`: a video model's NAG capability per video mode (`text_to_video`,
/// `image_to_video`, ...), present only for modes every engine serving them declares NAG on. A
/// video request is validated against the capability of its own mode; a mode missing here
/// refuses NAG. Image entries carry only [`NAG_KEY`].
pub const NAG_MODES_KEY: &str = "nagModes";
/// `model["nagVariants"]` ([`NagCheckpointVariants`]): the NAG facts of each checkpoint variant
/// the model's engines declare (`routes.<id>.checkpoint_variants` in the capability export). When
/// present, a request is validated against the facts of the variant it selects, never the entry's
/// top-level `nag` / `nagModes` (which mirror the default variant for consumers that do not read
/// variants).
pub const NAG_VARIANTS_KEY: &str = "nagVariants";

/// The `advanced` options that select a checkpoint variant, one per export axis
/// (`checkpoint_variants.axis`, snake_case, selected by its camelCase option). The registry build
/// refuses an exported axis that does not name one of these, so a new engine axis is reviewed
/// (and registered as an option) before any NAG decision reads it.
pub const CHECKPOINT_VARIANT_FIELDS: &[&str] = &["transformerVariant"];

/// The registered `advanced` option selecting an exported checkpoint-variant `axis`
/// (`transformer_variant` -> `transformerVariant`), `None` for an axis SceneWorks has not
/// registered.
pub fn checkpoint_variant_field(axis: &str) -> Option<&'static str> {
    let mut camel = String::with_capacity(axis.len());
    let mut upper = false;
    for ch in axis.chars() {
        if ch == '_' {
            upper = true;
        } else if upper {
            camel.extend(ch.to_uppercase());
            upper = false;
        } else {
            camel.push(ch);
        }
    }
    CHECKPOINT_VARIANT_FIELDS
        .iter()
        .copied()
        .find(|field| *field == camel)
}

/// A model's NAG facts per checkpoint variant (`model["nagVariants"]`), projected from the
/// engines' exported `checkpoint_variants`: `field` is the `advanced` option selecting the variant
/// ([`checkpoint_variant_field`]), `default` the variant loaded when the request selects none, and
/// each variant's facts are the `nag` / `nagModes` a request selecting it validates against (empty
/// when the variant declares no NAG).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NagCheckpointVariants {
    pub field: String,
    pub default: String,
    pub variants: BTreeMap<String, NagVariantFacts>,
}

/// One checkpoint variant's NAG facts, in the entry's own shape (`nag`, `nagModes`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NagVariantFacts {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nag: Option<NagCapability>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nag_modes: BTreeMap<String, NagCapability>,
}

impl NagVariantFacts {
    /// Whether the variant offers NAG on any route.
    pub fn declares_nag(&self) -> bool {
        self.nag.is_some() || !self.nag_modes.is_empty()
    }
}

/// The checkpoint variant `advanced` authors on the registered option `field`, `None` when the
/// option is absent or null (the declared default then applies). A non-string value is kept as its
/// JSON text, which names no declared variant.
pub fn authored_checkpoint_variant(advanced: &JsonObject, field: &str) -> Option<String> {
    // One arm per `CHECKPOINT_VARIANT_FIELDS` entry, read by name (the table test pins the two).
    let authored = match field {
        "transformerVariant" => advanced.get("transformerVariant"),
        _ => None,
    };
    match authored {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.trim().to_owned()),
        Some(other) => Some(other.to_string()),
    }
}

/// The checkpoint variant a request selects on an entry that declares NAG per variant.
#[derive(Clone, Debug, PartialEq)]
pub struct NagVariantSelection<'a> {
    /// The registered `advanced` option selecting the variant.
    pub field: &'static str,
    /// The selected variant (the authored value or the declared default).
    pub value: String,
    /// The selected variant's facts (`nag` / `nagModes`), `None` for a value the entry does not
    /// declare.
    pub facts: Option<&'a JsonObject>,
}

impl NagVariantSelection<'_> {
    /// Whether the selected variant offers NAG on any route.
    pub fn declares_nag(&self) -> bool {
        self.facts.is_some_and(|facts| {
            facts.get(NAG_KEY).is_some_and(|nag| !nag.is_null())
                || facts
                    .get(NAG_MODES_KEY)
                    .and_then(Value::as_object)
                    .is_some_and(|modes| !modes.is_empty())
        })
    }
}

/// The request's checkpoint variant on an entry that declares `nagVariants`, `Ok(None)` on an entry
/// without variants. A malformed declaration is a typed refusal on `nagVariants`.
pub fn nag_variant_selection<'a>(
    entry: &'a JsonObject,
    advanced: &JsonObject,
) -> Result<Option<NagVariantSelection<'a>>, ValidationRefusal> {
    nag_variant_selection_with(entry, |field| authored_checkpoint_variant(advanced, field))
}

/// [`nag_variant_selection`] with the authored value of the selecting option supplied by the
/// caller (`None` when the request selects none), for an execution host that reads its typed
/// option binding rather than the raw `advanced` map.
pub fn nag_variant_selection_with<'a>(
    entry: &'a JsonObject,
    authored: impl FnOnce(&'static str) -> Option<String>,
) -> Result<Option<NagVariantSelection<'a>>, ValidationRefusal> {
    let Some(raw) = entry.get(NAG_VARIANTS_KEY).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let invalid = |detail: &str| ValidationRefusal::new(NAG_VARIANTS_KEY, detail);
    let field = raw
        .get("field")
        .and_then(Value::as_str)
        .and_then(|field| {
            CHECKPOINT_VARIANT_FIELDS
                .iter()
                .copied()
                .find(|f| *f == field)
        })
        .ok_or_else(|| {
            invalid("nagVariants.field must name a registered checkpoint-variant option")
        })?;
    let default = raw
        .get("default")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("nagVariants.default must be a string"))?;
    let variants = raw
        .get("variants")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("nagVariants.variants must be an object"))?;
    let value = authored(field).unwrap_or_else(|| default.to_owned());
    let facts = match variants.get(&value) {
        None => None,
        Some(facts) => Some(
            facts
                .as_object()
                .ok_or_else(|| invalid("nagVariants.variants entries must be objects"))?,
        ),
    };
    Ok(Some(NagVariantSelection {
        field,
        value,
        facts,
    }))
}

/// The facts (`nag` / `nagModes`) a request is validated against: the selected checkpoint
/// variant's on an entry declaring variants (`None` for an undeclared variant), else the entry's.
fn scoped_facts<'a>(
    entry: &'a JsonObject,
    selection: Option<&NagVariantSelection<'a>>,
) -> Option<&'a JsonObject> {
    match selection {
        None => Some(entry),
        Some(selection) => selection.facts,
    }
}
pub const NAG_REPORT_KEY: &str = "nagExecutionReport";
pub const NAG_REPORT_SNAKE_KEY: &str = "nag_execution_report";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "NagWireRaw")]
pub struct NagWireConfig {
    #[serde(rename = "negativePrompt")]
    pub negative_prompt: String,
    pub phi: f64,
    pub tau: f64,
    pub alpha: f64,
}
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct NagWireRaw {
    #[serde(rename = "negativePrompt", deserialize_with = "authored_prompt")]
    negative_prompt: Option<String>,
    #[serde(rename = "negative_prompt", deserialize_with = "authored_prompt")]
    legacy_negative_prompt: Option<String>,
    phi: f64,
    tau: f64,
    alpha: f64,
}
// Missing fields take the defaults, while an explicitly authored null is still invalid.
fn authored_prompt<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    String::deserialize(deserializer).map(Some)
}

impl Default for NagWireRaw {
    fn default() -> Self {
        let value = NagWireConfig::default();
        Self {
            negative_prompt: None,
            legacy_negative_prompt: None,
            phi: value.phi,
            tau: value.tau,
            alpha: value.alpha,
        }
    }
}
impl TryFrom<NagWireRaw> for NagWireConfig {
    type Error = String;
    fn try_from(raw: NagWireRaw) -> Result<Self, Self::Error> {
        let negative_prompt = match (raw.negative_prompt, raw.legacy_negative_prompt) {
            (Some(canonical), Some(legacy)) if canonical != legacy => {
                return Err("conflicting negativePrompt and negative_prompt values".into());
            }
            (Some(value), _) | (None, Some(value)) => value,
            (None, None) => String::new(),
        };
        let wire = Self {
            negative_prompt,
            phi: raw.phi,
            tau: raw.tau,
            alpha: raw.alpha,
        };
        wire.to_policy_config().map_err(|error| error.detail)?;
        Ok(wire)
    }
}
impl Default for NagWireConfig {
    fn default() -> Self {
        Self {
            negative_prompt: String::new(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        }
    }
}
impl NagWireConfig {
    pub fn to_policy_config(&self) -> Result<NagConfig, ValidationRefusal> {
        NagConfig::from_authored(self.negative_prompt.clone(), self.phi, self.tau, self.alpha)
            .map_err(map_policy_error)
    }
}

pub fn map_policy_error(error: NagPolicyError) -> ValidationRefusal {
    let detail = error.to_string();
    let field = if detail.contains("nag.phi") {
        "advanced.nag.phi"
    } else if detail.contains("nag.tau") {
        "advanced.nag.tau"
    } else if detail.contains("nag.alpha") {
        "advanced.nag.alpha"
    } else if detail.contains("negative prompt") {
        "advanced.nag.negativePrompt"
    } else {
        "advanced.nag"
    };
    ValidationRefusal::new(field, detail)
}
pub fn parse_nag_wire_value(value: &Value) -> Result<NagWireConfig, ValidationRefusal> {
    if !value.is_object() {
        return Err(ValidationRefusal::new(
            "advanced.nag",
            "advanced.nag must be an object",
        ));
    }
    serde_path_to_error::deserialize::<_, NagWireConfig>(value.clone()).map_err(|error| {
        let path = error.path().to_string();
        let field = if path.is_empty() || path == "." {
            "advanced.nag".to_owned()
        } else {
            format!("advanced.nag.{path}")
        };
        ValidationRefusal::new(field, error.inner().to_string())
    })
}
pub fn validate_standalone_nag_value(value: &Value) -> Result<NagConfig, ValidationRefusal> {
    parse_nag_wire_value(value)?.to_policy_config()
}

/// Parse the authored config, treating an absent or neutral config as NAG off.
pub(crate) fn authored_active_nag(
    advanced: &JsonObject,
) -> Result<Option<NagConfig>, ValidationRefusal> {
    let Some(raw) = advanced.get(NAG_KEY).filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let config = validate_standalone_nag_value(raw)?;
    Ok(config.is_active().then_some(config))
}

pub fn capability_from_entry(
    entry: &JsonObject,
) -> Result<Option<NagCapability>, ValidationRefusal> {
    let Some(raw) = entry.get(NAG_KEY).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    parse_capability(NAG_KEY, raw).map(Some)
}

fn parse_capability(field: &str, raw: &Value) -> Result<NagCapability, ValidationRefusal> {
    let capability: NagCapability = serde_json::from_value(raw.clone())
        .map_err(|e| ValidationRefusal::new(field, format!("Invalid NAG capability: {e}")))?;
    if !capability.default_guidance.is_finite() || !capability.cfg_off_guidance.is_finite() {
        return Err(ValidationRefusal::new(
            field,
            "NAG guidance capability must be finite",
        ));
    }
    Ok(capability)
}

/// The NAG capability of one video `mode` from `entry["nagModes"]`, `Ok(None)` when the entry
/// declares per-mode facts but not this mode (NAG is refused there).
pub fn capability_for_mode(
    entry: &JsonObject,
    mode: &str,
) -> Result<Option<NagCapability>, ValidationRefusal> {
    let Some(modes) = entry.get(NAG_MODES_KEY).filter(|v| !v.is_null()) else {
        return capability_from_entry(entry);
    };
    let modes = modes
        .as_object()
        .ok_or_else(|| ValidationRefusal::new(NAG_MODES_KEY, "nagModes must be an object"))?;
    modes
        .get(mode)
        .filter(|v| !v.is_null())
        .map(|raw| parse_capability(&format!("{NAG_MODES_KEY}.{mode}"), raw))
        .transpose()
}

/// The video mode a request runs: its authored `mode`, else the video wire default.
fn video_mode(payload: &JsonObject) -> String {
    payload
        .get("mode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|mode| !mode.is_empty())
        .map(str::to_owned)
        .or_else(|| crate::generation_contracts::default_mode_for("video"))
        .unwrap_or_default()
}

/// [`capability_for_mode`] scoped to the selected checkpoint variant: on an entry that declares
/// `nagVariants`, the per-mode capability of the variant `authored` names (the declared default
/// when it names none; `Ok(None)` for a variant declaring no NAG or not declared at all);
/// otherwise the entry's own. `authored` returns the request's value of the selecting option.
pub fn capability_for_mode_and_variant(
    entry: &JsonObject,
    mode: &str,
    authored: impl FnOnce(&'static str) -> Option<String>,
) -> Result<Option<NagCapability>, ValidationRefusal> {
    let selection = nag_variant_selection_with(entry, authored)?;
    match scoped_facts(entry, selection.as_ref()) {
        Some(facts) => capability_for_mode(facts, mode),
        None => Ok(None),
    }
}

/// The capability a request is validated against, from the entry's declared facts alone: those of
/// the checkpoint variant `advanced` selects when the entry declares `nagVariants`, then a video
/// entry's per-mode capability for the request's mode, otherwise the entry's `nag` capability.
/// `Err` carries the typed refusal for a malformed declaration.
pub fn capability_for_request(
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<NagCapability>, ValidationRefusal> {
    let selection = nag_variant_selection(entry, advanced)?;
    let Some(facts) = scoped_facts(entry, selection.as_ref()) else {
        return Ok(None);
    };
    if facts.get(NAG_MODES_KEY).is_none_or(Value::is_null) {
        return capability_from_entry(facts);
    }
    capability_for_mode(facts, &video_mode(payload))
}

/// The typed refusal for active NAG on a checkpoint variant that declares none: `advanced.nag`,
/// naming the selecting option and value in the detail and in `context.checkpointVariant`.
fn checkpoint_variant_refusal(
    model: &str,
    selection: &NagVariantSelection<'_>,
) -> ValidationRefusal {
    let field = format!("advanced.{}", selection.field);
    ValidationRefusal::with_code(
        "invalid_generation_option",
        "advanced.nag",
        format!(
            "{model}: {} with {field} {:?}; turn NAG off or select a checkpoint variant that declares it",
            NagPolicyError::Unsupported,
            selection.value
        ),
        serde_json::json!({ "checkpointVariant": { "field": field, "value": selection.value } }),
    )
}

/// Whether the request runs the entry's declared accelerator regime: the model declares an
/// `acceleration` LoRA type, the request selects an accelerator-role LoRA, and the job is a plain
/// text-to-image render (no reference or source image). That regime samples with classifier-free
/// guidance off by default (the accelerator role's sampling contract), so NAG is admissible there
/// without an authored guidance. Every input is declared data; no model id is consulted.
pub fn declared_accelerator_regime(payload: &JsonObject, entry: &JsonObject) -> bool {
    let declares = entry
        .get("loraCompatibility")
        .and_then(|v| v.get("types"))
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("acceleration")));
    declares
        && payload
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("text_to_image")
            == "text_to_image"
        && ["referenceAssetId", "sourceAssetId"].iter().all(|key| {
            payload
                .get(*key)
                .and_then(Value::as_str)
                .is_none_or(|s| s.trim().is_empty())
        })
        && payload
            .get("loras")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(lora_declares_accelerator_role))
}
fn number(value: &Value) -> Option<f32> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse::<f64>().ok())
        .map(|v| v as f32)
}

/// The authored CFG-scale carriers in the precedence a reference-edit route that honours the legacy
/// aliases reads them (SW-7523 review): `guidanceScale`, else `trueCfgScale`, else
/// `imageGuidanceScale`. Enqueue validation ([`requested_nag`]) and the executing lanes (the Candle
/// and MLX Qwen-Edit workers) both resolve through [`cfg_scale_by_precedence`], so the CFG scale NAG
/// is validated against is the one the lane runs.
pub const CFG_SCALE_ALIAS_PRECEDENCE: [&str; 3] =
    ["guidanceScale", "trueCfgScale", "imageGuidanceScale"];

/// The routes whose executed CFG scale falls back from `guidanceScale` to the legacy aliases: a
/// reference-edit request (`edit_image` / `character_image`) on a model the registry declares in the
/// `qwen-image` family. That is the same declaration that makes `trueCfgScale` and
/// `imageGuidanceScale` apply to the model (`advanced.rs`), and those requests run the Qwen-Edit lane,
/// which reads the aliases as its guidance. Everywhere else the aliases mean something other than the
/// CFG scale NAG turns off (SenseNova's image-conditioning CFG, FLUX.2's embedded guidance, the
/// Qwen-Image text-to-image `true_cfg`), so only `guidanceScale` is read. Evaluated over the entry's
/// declared facts and the request mode; no model id decides it.
pub const CFG_SCALE_ALIAS_ROUTE: crate::Predicate = crate::Predicate::All(&[
    crate::Predicate::Family("qwen-image"),
    crate::Predicate::Any(&[
        crate::Predicate::Operation("edit_image"),
        crate::Predicate::Operation("character_image"),
    ]),
]);

/// The first authored CFG scale in [`CFG_SCALE_ALIAS_PRECEDENCE`], read through `lookup` (which
/// returns `None` for an absent carrier). The ONE precedence the enqueue gate and the alias-honouring
/// lanes share.
pub fn cfg_scale_by_precedence(lookup: impl Fn(&'static str) -> Option<f64>) -> Option<f64> {
    CFG_SCALE_ALIAS_PRECEDENCE.into_iter().find_map(lookup)
}

/// The authored CFG scale the request's route executes, as enqueue validation reads it:
/// [`cfg_scale_by_precedence`] on a [`CFG_SCALE_ALIAS_ROUTE`] request, else `guidanceScale` alone.
/// `None` leaves the declared default to decide.
pub fn authored_cfg_scale(
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Option<f32> {
    let read = |key: &'static str| {
        advanced
            .get(key)
            .filter(|value| !value.is_null())
            .and_then(number)
            .map(f64::from)
    };
    let model = Value::Object(entry.clone());
    let route = crate::OptionContext {
        operation: payload
            .get("mode")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("text_to_image"),
        model: &model,
        features: &Value::Null,
        target: &Value::Null,
    };
    let scale = if CFG_SCALE_ALIAS_ROUTE.matches(&route) {
        cfg_scale_by_precedence(read)
    } else {
        read("guidanceScale")
    };
    scale.map(|value| value as f32)
}

/// The same role marker selects the existing worker acceleration route.
pub fn lora_declares_accelerator_role(value: &Value) -> bool {
    value
        .get("role")
        .and_then(Value::as_str)
        .is_some_and(|v| v.trim().to_lowercase().replace('-', "_") == "accelerator")
}
/// The strict-control carriers, in the order a refusal names them. These are the same carriers the
/// worker reads as strict control. `controlMode`, `controlImage` and `controlWeights` always send an
/// image request to a dedicated control lane (the SDXL, Kolors, Z-Image, Qwen-Image, FLUX.1, FLUX.2
/// and Krea control routes), whose typed provider request carries no NAG config, so the worker
/// refuses active NAG there after enqueue (`CandleImageRoute::forwards_nag` and the macOS route
/// gate).
///
/// A non-empty `poses` set is refused on EVERY model by design, including the one pose shape that
/// does not reach a ControlNet lane: a Qwen-Edit `character_image` with one identity reference plus
/// poses renders each pose as an identity-plus-skeleton reference edit on the NAG-forwarding edit
/// lane. No declared capability distinguishes that skeleton-reference edit from a ControlNet pose
/// lane (the route's declared conditioning names no pose input), so admitting it would need a
/// model-id special case, and the worker's shared NAG pricing counts only the reference images the
/// request carries, not the synthesized skeleton reference each pose render adds. The refusal is
/// therefore intentional and recorded as such in `tests/fixtures/nag_route_cases.json`; lifting it
/// needs a declared pose-edit capability exported by the engine, not a change here.
pub const NAG_BLOCKING_CONDITIONING: [&str; 4] =
    ["poses", "controlMode", "controlImage", "controlWeights"];

/// The `advanced` carrier that makes this request strict control, which NAG cannot run beside, or
/// `None`. Decided from the request shape alone, never the model: a non-empty (or malformed)
/// `poses`, a non-blank (or malformed) `controlMode`, or any non-null `controlImage` /
/// `controlWeights`. A blank `controlMode`, an empty pose list, a bare `controlScale` and every
/// reference / identity / img2img carrier leave the route to the model's declared capability.
///
/// Image Studio evaluates the same rule (`apps/web/src/nagControls.js` `nagBlockingConditioning`);
/// both are checked against `tests/fixtures/nag_route_cases.json`.
pub fn nag_blocking_conditioning(advanced: &JsonObject) -> Option<&'static str> {
    NAG_BLOCKING_CONDITIONING.into_iter().find(|key| {
        advanced
            .get(*key)
            .filter(|value| !value.is_null())
            .is_some_and(|value| match *key {
                "poses" => value.as_array().is_none_or(|poses| !poses.is_empty()),
                "controlMode" => value.as_str().is_none_or(|mode| !mode.trim().is_empty()),
                _ => true,
            })
    })
}

/// The typed refusal for active NAG beside strict control: `advanced.nag`, naming the blocking
/// carrier in the detail and in `context.blockingConditioning`.
fn strict_control_refusal(model: &str, carrier: &str) -> ValidationRefusal {
    ValidationRefusal::with_code(
        "invalid_generation_option",
        "advanced.nag",
        format!(
            "{model}: {} with strict control conditioning (advanced.{carrier}); turn NAG off or remove the control input",
            NagPolicyError::Unsupported
        ),
        serde_json::json!({ "blockingConditioning": format!("advanced.{carrier}") }),
    )
}

/// The request kinds whose routes carry a declared NAG capability: image and video generation.
/// Every other kind (SenseNova interleave and VQA, detail, utility, ...) runs a route the
/// capability does not describe, so an active config there is refused rather than ignored.
pub const NAG_REQUEST_KINDS: [&str; 2] = ["image", "video"];

/// [`requested_nag`] behind the request-kind gate (SW-7523): an image or video request is decided
/// by the entry's declared capability; any other kind refuses an active config with the typed
/// `Unsupported` reason naming the kind (an inactive one is NAG off, as everywhere).
pub fn requested_nag_for_kind(
    kind: &str,
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<NagConfig>, ValidationRefusal> {
    if NAG_REQUEST_KINDS.contains(&kind) {
        return requested_nag(model, payload, advanced, entry);
    }
    if authored_active_nag(advanced)?.is_none() {
        return Ok(None);
    }
    Err(ValidationRefusal::new(
        "advanced.nag",
        format!(
            "{model}: {} for {kind} requests",
            NagPolicyError::Unsupported
        ),
    ))
}

/// Validate against the executed regime, retaining authored guidance over implicit defaults.
///
/// Every decision derives from the entry's declared facts: its `nag` capability (or, for a video
/// entry, `nagModes[mode]`), scoped to the checkpoint variant the request selects when the entry
/// declares `nagVariants`, its declared LoRA acceleration type, and the request. A model without
/// a declared capability for the request's route refuses an active config with the policy's typed
/// `Unsupported` reason; an inactive config (`phi = 0` or `alpha = 0`) is NAG off everywhere.
/// Strict-control conditioning ([`nag_blocking_conditioning`]) refuses first, naming the carrier:
/// its dedicated control lanes carry no NAG on any model, and a pose set is refused on every model
/// (see [`NAG_BLOCKING_CONDITIONING`] for the intentional Qwen-Edit pose-edit refusal).
pub fn requested_nag(
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<NagConfig>, ValidationRefusal> {
    let Some(cfg) = authored_active_nag(advanced)? else {
        return Ok(None);
    };
    if advanced.contains_key(crate::video_windows::VIDEO_WINDOWS_KEY) {
        return Err(ValidationRefusal::new(
            "advanced.nag",
            crate::video_windows::VIDEO_WINDOWS_NAG_REFUSAL,
        ));
    }
    if let Some(carrier) = nag_blocking_conditioning(advanced) {
        return Err(strict_control_refusal(model, carrier));
    }
    let mut cap = capability_for_request(payload, advanced, entry)?;
    if cap.is_none() {
        // A selected checkpoint variant that declares no NAG anywhere is named as the reason.
        let selection = nag_variant_selection(entry, advanced)?;
        if let Some(selection) = selection.as_ref().filter(|s| !s.declares_nag()) {
            return Err(checkpoint_variant_refusal(model, selection));
        }
        let facts = scoped_facts(entry, selection.as_ref()).unwrap_or(entry);
        let route = if facts.get(NAG_MODES_KEY).is_some_and(Value::is_object) {
            format!(" in {} mode", video_mode(payload))
        } else {
            String::new()
        };
        return Err(ValidationRefusal::new(
            "advanced.nag",
            format!("{model}: {}{route}", NagPolicyError::Unsupported),
        ));
    }
    if payload
        .get("negativePrompt")
        .and_then(Value::as_str)
        .is_some_and(|v| !v.trim().is_empty())
    {
        return Err(ValidationRefusal::new("negativePrompt", "NAG uses advanced.nag.negativePrompt at CFG off; clear the ordinary CFG negative prompt"));
    }
    if let Some(cap) = cap.as_mut() {
        let phases = advanced.get("phases").and_then(Value::as_array);
        if phases.is_none_or(Vec::is_empty) && declared_accelerator_regime(payload, entry) {
            cap.default_guidance = cap.cfg_off_guidance;
        }
        // MOSS's 4-step, 8-step and DMD2 LoRAs run CFG 1 (off) when the request sets no guidance,
        // in text to image and edit alike, so a blank guidance under them is CFG off.
        if advanced.contains_key("mossImage")
            && crate::moss_validation::options(advanced).is_ok_and(|options| {
                options.acceleration.default_guidance() == cap.cfg_off_guidance
            })
        {
            cap.default_guidance = cap.cfg_off_guidance;
        }
        if cap.workspace.is_none_or(|w| !w.is_valid()) {
            return Err(ValidationRefusal::new(
                "advanced.nag",
                "NAG route memory dimensions are unavailable",
            ));
        }
        if payload.get("hiresFix").is_some_and(|hires| {
            hires.get("enabled").and_then(Value::as_bool) == Some(true)
                && hires
                    .get("cfgScale")
                    .and_then(number)
                    .is_some_and(|g| g != cap.cfg_off_guidance)
        }) {
            return Err(ValidationRefusal::new(
                "advanced.nag",
                "NAG requires CFG off in the Hires.fix refinement",
            ));
        }
    }
    // The CFG scale the route executes, with the lane's own alias precedence (SW-7523 review).
    let guidance = authored_cfg_scale(payload, advanced, entry);
    let phases: Vec<_> = advanced
        .get("phases")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|phase| phase.get("guidance").and_then(number))
        .collect();
    let pag_active = advanced
        .get("pag")
        .and_then(|v| v.get("scale"))
        .and_then(number)
        .is_some_and(|v| v != 0.0);
    resolve_nag(cap.as_ref(), Some(&cfg), guidance, &phases, pag_active).map_err(|error| {
        let mut refusal = map_policy_error(error);
        refusal.detail = format!("{model}: {}", refusal.detail);
        refusal
    })?;
    Ok(Some(cfg))
}
pub fn sanitize_share_nag(value: &Value) -> Option<Value> {
    let wire = parse_nag_wire_value(value).ok()?;
    wire.to_policy_config().ok()?;
    serde_json::to_value(wire).ok()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NagExecutionReportWire {
    pub phi: f64,
    pub tau: f64,
    pub alpha: f64,
    #[serde(rename = "activeSteps", alias = "active_steps")]
    pub active_steps: u32,
}
fn clean(value: f32) -> f64 {
    value
        .to_string()
        .parse()
        .unwrap_or_else(|_| f64::from(value))
}
impl From<&NagExecutionReport> for NagExecutionReportWire {
    fn from(value: &NagExecutionReport) -> Self {
        Self {
            phi: clean(value.phi),
            tau: clean(value.tau),
            alpha: clean(value.alpha),
            active_steps: value.active_steps,
        }
    }
}
pub fn sanitize_share_nag_report(value: &Value) -> Option<Value> {
    let report: NagExecutionReportWire = serde_json::from_value(value.clone()).ok()?;
    let cfg =
        NagConfig::from_authored("receipt".into(), report.phi, report.tau, report.alpha).ok()?;
    if !cfg.is_active() || report.active_steps == 0 {
        return None;
    }
    serde_json::to_value(report).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn entry() -> JsonObject {
        json!({"nag":{"defaultGuidance":0,"cfgOffGuidance":0,"workspace":{"hiddenSize":8,"intermediateSize":16,"textEmbeddingWidth":4,"maxTextTokens":8,"maxEditTextTokens":8,"activationElementBytes":4,"imagePatchEdge":16}},"defaults":{"guidanceScale":0}})
            .as_object()
            .unwrap()
            .clone()
    }
    #[test]
    fn authored_numbers_and_bypass_use_the_portable_policy() {
        for value in [
            json!({"negativePrompt":"glasses","phi":20.0000001}),
            json!({"negativePrompt":"glasses","phi":-1e-50}),
            json!({"negativePrompt":"glasses","phi":1e-50}),
            json!({"negativePrompt":"glasses","tau":0.00999999999}),
        ] {
            assert!(validate_standalone_nag_value(&value).is_err());
        }
        let advanced = json!({"nag":{"phi":0},"guidanceScale":4,"pag":{"scale":1}})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            requested_nag("model", &JsonObject::new(), &advanced, &JsonObject::new()).unwrap(),
            None
        );
    }
    #[test]
    fn active_conditioning_is_independent_and_rejects_incompatible_guidance() {
        let mut advanced = json!({"nag":{"negativePrompt":"glasses"}})
            .as_object()
            .unwrap()
            .clone();
        assert!(
            requested_nag("model", &JsonObject::new(), &advanced, &entry())
                .unwrap()
                .is_some()
        );
        advanced.insert("guidanceScale".into(), json!(1));
        assert!(requested_nag("model", &JsonObject::new(), &advanced, &entry()).is_err());
        advanced.insert("guidanceScale".into(), json!(0));
        advanced.insert("phases".into(), json!([{"guidance":0},{"guidance":1}]));
        assert!(requested_nag("model", &JsonObject::new(), &advanced, &entry()).is_err());
    }
    #[test]
    fn moss_flow_accelerations_default_to_cfg_off_for_nag() {
        let mut model = entry();
        model["nag"]["defaultGuidance"] = json!(3);
        model["nag"]["cfgOffGuidance"] = json!(1);
        for mode in ["edit_image", "text_to_image"] {
            let payload = json!({"model":"moss_image_sft","mode":mode})
                .as_object()
                .unwrap()
                .clone();
            for acceleration in ["turbo4_bf16", "turbo8_fp32", "dmd2_bf16"] {
                // A preset or request that leaves guidance blank runs the LoRA's CFG 1.
                let advanced = json!({"nag":{"negativePrompt":"blur"},"mossImage":{"acceleration":acceleration}})
                    .as_object()
                    .unwrap()
                    .clone();
                assert!(requested_nag("moss_image_sft", &payload, &advanced, &model)
                    .unwrap()
                    .is_some());
            }
            // Ordinary MOSS keeps its CFG default, which NAG cannot run beside.
            let off = json!({"nag":{"negativePrompt":"blur"},"mossImage":{"acceleration":"off"}})
                .as_object()
                .unwrap()
                .clone();
            assert!(requested_nag("moss_image_sft", &payload, &off, &model).is_err());
        }
    }
    #[test]
    fn nag_uses_provider_defaults_and_only_the_actual_acceleration_route() {
        let mut model = entry();
        model["nag"]["defaultGuidance"] = json!(3.5);
        model.insert(
            "loraCompatibility".into(),
            json!({"types":["acceleration"]}),
        );
        let mut payload = json!({"model":"krea_2_raw","loras":[{"role":"accelerator"}]})
            .as_object()
            .unwrap()
            .clone();
        let mut advanced = json!({"nag":{"negativePrompt":"eyeglasses"}})
            .as_object()
            .unwrap()
            .clone();
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model)
            .unwrap()
            .is_some());
        // The regime is the entry's declared data, not its id: any model declaring the same
        // acceleration type and NAG capability validates identically...
        assert!(requested_nag("other", &payload, &advanced, &model)
            .unwrap()
            .is_some());
        // ...and the same id without the declared acceleration type runs its CFG default.
        let mut undeclared = model.clone();
        undeclared.remove("loraCompatibility");
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &undeclared).is_err());
        let mut no_accelerator = payload.clone();
        no_accelerator.insert("loras".into(), json!([{"role":"style"}]));
        assert!(requested_nag("krea_2_raw", &no_accelerator, &advanced, &model).is_err());
        payload.insert("referenceAssetId".into(), json!("warm-start"));
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_err());
        advanced.insert("guidanceScale".into(), json!(0));
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_ok());
        payload.insert("negativePrompt".into(), json!("stale CFG input"));
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_err());
        payload.remove("negativePrompt");
        advanced.insert("phases".into(), json!([{"guidance":0},{"guidance":0}]));
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_ok());
        advanced.insert("pag".into(), json!({"scale":1}));
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_err());
        advanced.remove("pag");
        advanced.insert("poses".into(), json!([{"assetId":"pose"}]));
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_err());
        advanced.remove("poses");
        payload.insert("hiresFix".into(), json!({"enabled":true,"cfgScale":1}));
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_err());
        model["nag"].as_object_mut().unwrap().remove("workspace");
        payload.remove("hiresFix");
        assert!(requested_nag("krea_2_raw", &payload, &advanced, &model).is_err());
        advanced.insert("nag".into(), json!({"alpha":0}));
        assert_eq!(
            requested_nag("krea_2_raw", &payload, &advanced, &model).unwrap(),
            None
        );
    }
    #[test]
    fn kinds_outside_image_and_video_generation_refuse_active_nag() {
        let advanced = json!({"nag":{"negativePrompt":"eyeglasses"}})
            .as_object()
            .unwrap()
            .clone();
        let payload = JsonObject::new();
        let image = requested_nag_for_kind("image", "m", &payload, &advanced, &entry());
        assert!(image.unwrap().is_some());
        // The same declared entry on an interleave (or any other) route refuses, naming the kind.
        let refusal =
            requested_nag_for_kind("interleave", "m", &payload, &advanced, &entry()).unwrap_err();
        assert_eq!(refusal.field, "advanced.nag");
        assert_eq!(
            refusal.detail,
            "m: Normalized Attention Guidance (NAG) is unsupported on this route for interleave requests"
        );
        let off = json!({"nag":{"phi":0}}).as_object().unwrap().clone();
        assert_eq!(
            requested_nag_for_kind("interleave", "m", &payload, &off, &entry()).unwrap(),
            None
        );
        let malformed = json!({"nag":{"phi":"x"}}).as_object().unwrap().clone();
        assert!(requested_nag_for_kind("vqa", "m", &payload, &malformed, &entry()).is_err());
    }

    #[test]
    fn a_model_without_a_declared_capability_refuses_active_nag_with_the_typed_reason() {
        let advanced = json!({"nag":{"negativePrompt":"glasses"},"guidanceScale":0})
            .as_object()
            .unwrap()
            .clone();
        let refusal =
            requested_nag("plain", &JsonObject::new(), &advanced, &JsonObject::new()).unwrap_err();
        assert_eq!(refusal.field, "advanced.nag");
        assert_eq!(
            refusal.detail,
            format!("plain: {}", NagPolicyError::Unsupported)
        );
        // The unsupported route is named before the ordinary negative prompt is questioned.
        let payload = json!({"negativePrompt":"blurry"})
            .as_object()
            .unwrap()
            .clone();
        let refusal = requested_nag("plain", &payload, &advanced, &JsonObject::new()).unwrap_err();
        assert_eq!(refusal.field, "advanced.nag");
    }

    fn video_entry() -> JsonObject {
        let capability = |default: f32| json!({"defaultGuidance":default,"cfgOffGuidance":1,"workspace":{"hiddenSize":8,"intermediateSize":16,"textEmbeddingWidth":4,"maxTextTokens":8,"maxEditTextTokens":8,"activationElementBytes":4,"imagePatchEdge":16},"video":{"frameStride":4,"temporalPatch":1}});
        json!({
            "type": "video",
            "nag": capability(1.0),
            "nagModes": {"text_to_video": capability(1.0), "image_to_video": capability(5.0)}
        })
        .as_object()
        .unwrap()
        .clone()
    }

    #[test]
    fn video_requests_validate_against_their_own_modes_capability() {
        let entry = video_entry();
        let advanced = json!({"nag":{"negativePrompt":"flicker"}})
            .as_object()
            .unwrap()
            .clone();
        let payload = |mode: Option<&str>| {
            let mut payload = JsonObject::new();
            if let Some(mode) = mode {
                payload.insert("mode".into(), json!(mode));
            }
            payload
        };
        // text_to_video defaults to CFG off: NAG runs without an authored guidance.
        assert!(
            requested_nag("video", &payload(Some("text_to_video")), &advanced, &entry)
                .unwrap()
                .is_some()
        );
        // image_to_video (also the wire default mode) defaults to CFG on and needs CFG off.
        for mode in [Some("image_to_video"), None] {
            let refusal = requested_nag("video", &payload(mode), &advanced, &entry).unwrap_err();
            assert!(refusal.detail.contains("CFG off"), "{}", refusal.detail);
            let mut cfg_off = advanced.clone();
            cfg_off.insert("guidanceScale".into(), json!(1));
            assert!(requested_nag("video", &payload(mode), &cfg_off, &entry)
                .unwrap()
                .is_some());
        }
        // A mode the entry does not declare refuses with the typed reason naming the mode, even
        // though the entry has a representative top-level capability.
        let refusal =
            requested_nag("video", &payload(Some("extend_clip")), &advanced, &entry).unwrap_err();
        assert_eq!(refusal.field, "advanced.nag");
        assert_eq!(
            refusal.detail,
            format!("video: {} in extend_clip mode", NagPolicyError::Unsupported)
        );
        assert_eq!(
            capability_for_mode(&entry, "image_to_video")
                .unwrap()
                .unwrap()
                .default_guidance,
            5.0
        );
        assert!(capability_for_mode(&entry, "extend_clip")
            .unwrap()
            .is_none());
        // An inactive config is NAG off in every mode.
        let off = json!({"nag":{"phi":0}}).as_object().unwrap().clone();
        assert_eq!(
            requested_nag("video", &payload(Some("extend_clip")), &off, &entry).unwrap(),
            None
        );
    }

    /// A video entry whose engines declare NAG per checkpoint variant: the default variant declares
    /// it (and the top level mirrors it), the other declares none.
    fn variant_entry() -> JsonObject {
        let mut entry = video_entry();
        let declared = json!({"nag": entry["nag"].clone(), "nagModes": entry["nagModes"].clone()});
        entry.insert(
            NAG_VARIANTS_KEY.into(),
            json!({"field":"transformerVariant","default":"guided","variants":{"guided":declared,"plain":{}}}),
        );
        entry
    }

    #[test]
    fn checkpoint_variant_axes_map_only_to_registered_options() {
        assert_eq!(
            checkpoint_variant_field("transformer_variant"),
            Some("transformerVariant")
        );
        assert_eq!(checkpoint_variant_field("decoder_variant"), None);
        assert_eq!(
            checkpoint_variant_field("transformerVariant"),
            Some("transformerVariant")
        );
        // Every selecting option is a registered `advanced` option that the request reader reads.
        for field in CHECKPOINT_VARIANT_FIELDS {
            assert!(crate::by_wire("advanced", field).is_some(), "{field}");
            let authored = serde_json::Map::from_iter([(field.to_string(), json!("x"))]);
            assert_eq!(
                authored_checkpoint_variant(&authored, field).as_deref(),
                Some("x"),
                "{field}"
            );
        }
        let advanced = json!({"transformerVariant":" plain "})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            authored_checkpoint_variant(&advanced, "transformerVariant").as_deref(),
            Some("plain")
        );
        assert_eq!(
            authored_checkpoint_variant(&JsonObject::new(), "transformerVariant"),
            None
        );
        let null = json!({"transformerVariant":null})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            authored_checkpoint_variant(&null, "transformerVariant"),
            None
        );
        let number = json!({"transformerVariant":2}).as_object().unwrap().clone();
        assert_eq!(
            authored_checkpoint_variant(&number, "transformerVariant").as_deref(),
            Some("2")
        );
        // An unregistered option is never read.
        assert_eq!(authored_checkpoint_variant(&advanced, "otherVariant"), None);
        let facts: NagCheckpointVariants =
            serde_json::from_value(variant_entry()[NAG_VARIANTS_KEY].clone()).unwrap();
        assert!(facts.variants["guided"].declares_nag());
        assert!(!facts.variants["plain"].declares_nag());
    }

    #[test]
    fn a_selected_checkpoint_variant_without_nag_refuses_from_the_declared_data() {
        let entry = variant_entry();
        let payload = json!({"mode":"text_to_video"}).as_object().unwrap().clone();
        let advanced = |variant: Option<&str>| {
            let mut advanced = json!({"nag":{"negativePrompt":"flicker"}})
                .as_object()
                .unwrap()
                .clone();
            if let Some(variant) = variant {
                advanced.insert("transformerVariant".into(), json!(variant));
            }
            advanced
        };
        // The default variant (absent option) and the explicit one declare NAG.
        for variant in [None, Some("guided")] {
            assert!(requested_nag("m", &payload, &advanced(variant), &entry)
                .unwrap()
                .is_some());
        }
        // The variant declaring none refuses before enqueue, naming the option and value; the
        // entry's top-level `nag` / `nagModes` (the default variant's) never admit it.
        for model in ["m", "another_model"] {
            let refusal =
                requested_nag(model, &payload, &advanced(Some("plain")), &entry).unwrap_err();
            assert_eq!(refusal.field, "advanced.nag");
            assert_eq!(
                refusal.detail,
                format!(
                    "{model}: {} with advanced.transformerVariant \"plain\"; turn NAG off or select a checkpoint variant that declares it",
                    NagPolicyError::Unsupported
                )
            );
            assert_eq!(
                refusal.context["checkpointVariant"],
                json!({"field":"advanced.transformerVariant","value":"plain"})
            );
        }
        // A value the entry does not declare offers no NAG either.
        assert!(requested_nag("m", &payload, &advanced(Some("other")), &entry).is_err());
        // NAG off is admitted on every variant.
        let mut off = advanced(Some("plain"));
        off.insert("nag".into(), json!({"phi":0}));
        assert_eq!(requested_nag("m", &payload, &off, &entry).unwrap(), None);
        // The selected variant's own modes still decide per mode.
        let extend = json!({"mode":"extend_clip"}).as_object().unwrap().clone();
        let refusal = requested_nag("m", &extend, &advanced(None), &entry).unwrap_err();
        assert_eq!(
            refusal.detail,
            format!("m: {} in extend_clip mode", NagPolicyError::Unsupported)
        );
        // A host reading its typed option binding selects the same way.
        assert!(
            capability_for_mode_and_variant(&entry, "text_to_video", |_| None)
                .unwrap()
                .is_some()
        );
        assert!(
            capability_for_mode_and_variant(&entry, "text_to_video", |field| {
                assert_eq!(field, "transformerVariant");
                Some("plain".to_owned())
            })
            .unwrap()
            .is_none()
        );
        // An entry without variants is unchanged by the option.
        let plain_entry = video_entry();
        assert!(
            requested_nag("m", &payload, &advanced(Some("plain")), &plain_entry)
                .unwrap()
                .is_some()
        );
        // A declaration naming an unregistered option is malformed, never guessed at.
        let mut forged = variant_entry();
        forged[NAG_VARIANTS_KEY]["field"] = json!("decoder");
        assert_eq!(
            requested_nag("m", &payload, &advanced(None), &forged)
                .unwrap_err()
                .field,
            NAG_VARIANTS_KEY
        );
    }

    #[test]
    fn standalone_wire_aliases_agree_or_refuse_and_serialize_canonically() {
        let both = json!({"negativePrompt":"glasses","negative_prompt":"glasses"});
        let parsed = parse_nag_wire_value(&both).unwrap();
        assert_eq!(parsed.negative_prompt, "glasses");
        let serialized = serde_json::to_value(parsed).unwrap();
        assert_eq!(serialized["negativePrompt"], "glasses");
        assert!(serialized.get("negative_prompt").is_none());
        let conflict = json!({"negativePrompt":"glasses","negative_prompt":"hats"});
        assert!(parse_nag_wire_value(&conflict)
            .unwrap_err()
            .detail
            .contains("conflicting negativePrompt and negative_prompt"));
        assert!(parse_nag_wire_value(&json!({"negativePrompt":null,"phi":0})).is_err());
    }

    #[test]
    fn share_adapters_canonicalize_and_drop_invalid_receipts() {
        assert_eq!(
            sanitize_share_nag(&json!({"negative_prompt":"glasses"})).unwrap()["negativePrompt"],
            "glasses"
        );
        assert!(sanitize_share_nag_report(
            &json!({"phi":4,"tau":2.5,"alpha":0.25,"activeSteps":0})
        )
        .is_none());
        assert!(sanitize_share_nag_report(
            &json!({"phi":4,"tau":2.5,"alpha":0.25,"activeSteps":8})
        )
        .is_some());
        assert!(sanitize_share_nag(&json!({"negativePrompt":"glasses","unknown":true})).is_none());
    }
}
