//! Portable NAG wire adapters; the inference policy owns numeric and CFG semantics.
use crate::contracts::JsonObject;
use crate::request_validation::ValidationRefusal;
pub use gen_core_nag_policy::{
    resolve_nag, NagCapability, NagConfig, NagExecutionReport, NagPolicyError,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

pub const NAG_KEY: &str = "nag";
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
    let capability: NagCapability = serde_json::from_value(raw.clone())
        .map_err(|e| ValidationRefusal::new("nag", format!("Invalid NAG capability: {e}")))?;
    if !capability.default_guidance.is_finite() || !capability.cfg_off_guidance.is_finite() {
        return Err(ValidationRefusal::new(
            "nag",
            "NAG guidance capability must be finite",
        ));
    }
    Ok(Some(capability))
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
fn plain_accelerated_request(model: &str, payload: &JsonObject, entry: &JsonObject) -> bool {
    let declares = entry
        .get("loraCompatibility")
        .and_then(|v| v.get("types"))
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("acceleration")));
    model == "krea_2_raw"
        && declares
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
/// Validate against the executed regime, retaining authored guidance over implicit defaults.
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
    if payload
        .get("negativePrompt")
        .and_then(Value::as_str)
        .is_some_and(|v| !v.trim().is_empty())
    {
        return Err(ValidationRefusal::new("negativePrompt", "NAG uses advanced.nag.negativePrompt at CFG off; clear the ordinary CFG negative prompt"));
    }
    let mut cap = capability_from_entry(entry)?;
    if let Some(cap) = cap.as_mut() {
        let phases = advanced.get("phases").and_then(Value::as_array);
        if phases.is_none_or(Vec::is_empty) && plain_accelerated_request(model, payload, entry) {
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
        assert!(requested_nag("other", &payload, &advanced, &model).is_err());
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
