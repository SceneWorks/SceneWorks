//! Portable NAG wire adapters; the inference policy owns numeric and CFG semantics.
use crate::contracts::JsonObject;
use crate::request_validation::ValidationRefusal;
pub use gen_core_nag_policy::{
    resolve_nag, NagCapability, NagConfig, NagExecutionReport, NagGuidance, NagPolicyError,
    NagVideoRows, NagWorkspace,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

pub const NAG_KEY: &str = "nag";
/// `model["nagModes"]`: a video model's NAG capability per video mode (`text_to_video`,
/// `image_to_video`, ...), present only for modes every engine serving them declares NAG on. A
/// video request is validated against the capability of its own mode; a mode missing here
/// refuses NAG. Image entries carry only [`NAG_KEY`].
pub const NAG_MODES_KEY: &str = "nagModes";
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

/// The capability a request is validated against, from the entry's declared facts alone: a video
/// entry's per-mode capability for the request's mode, otherwise the entry's `nag` capability.
/// `Err` carries the typed refusal for a video mode the model does not offer NAG on.
pub fn capability_for_request(
    payload: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<NagCapability>, ValidationRefusal> {
    if entry.get(NAG_MODES_KEY).is_none_or(Value::is_null) {
        return capability_from_entry(entry);
    }
    capability_for_mode(entry, &video_mode(payload))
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

/// The same role marker selects the existing worker acceleration route.
pub fn lora_declares_accelerator_role(value: &Value) -> bool {
    value
        .get("role")
        .and_then(Value::as_str)
        .is_some_and(|v| v.trim().to_lowercase().replace('-', "_") == "accelerator")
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
    let Some(raw) = advanced.get(NAG_KEY).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if !validate_standalone_nag_value(raw)?.is_active() {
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
/// entry, `nagModes[mode]`), its declared LoRA acceleration type, and the request. A model without
/// a declared capability for the request's route refuses an active config with the policy's typed
/// `Unsupported` reason; an inactive config (`phi = 0` or `alpha = 0`) is NAG off everywhere.
pub fn requested_nag(
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<NagConfig>, ValidationRefusal> {
    let Some(raw) = advanced.get(NAG_KEY).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let cfg = validate_standalone_nag_value(raw)?;
    if !cfg.is_active() {
        return Ok(None);
    }
    if advanced
        .get("poses")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
        || advanced
            .get("controlImage")
            .and_then(Value::as_str)
            .is_some_and(|v| !v.trim().is_empty())
        || advanced.get("controlWeights").is_some_and(|v| !v.is_null())
    {
        return Err(ValidationRefusal::new(
            "advanced.nag",
            "NAG is unsupported on dedicated control/pose routes",
        ));
    }
    let mut cap = capability_for_request(payload, entry)?;
    if cap.is_none() {
        let route = if entry.get(NAG_MODES_KEY).is_some_and(Value::is_object) {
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
    let guidance = advanced.get("guidanceScale").and_then(number);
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
    Ok(cfg.is_active().then_some(cfg))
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
