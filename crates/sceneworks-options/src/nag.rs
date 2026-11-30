//! Portable NAG wire adapters; the inference policy owns numeric and CFG semantics.
use crate::contracts::JsonObject;
use crate::request_validation::ValidationRefusal;
pub use gen_core_nag_policy::{
    resolve_nag, NagCapability, NagConfig, NagExecutionReport, NagPolicyError,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const NAG_KEY: &str = "nag";
pub const NAG_REPORT_KEY: &str = "nagExecutionReport";
pub const NAG_REPORT_SNAKE_KEY: &str = "nag_execution_report";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "NagWireRaw")]
pub struct NagWireConfig {
    #[serde(rename = "negativePrompt", alias = "negative_prompt")]
    pub negative_prompt: String,
    pub phi: f64,
    pub tau: f64,
    pub alpha: f64,
}
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct NagWireRaw {
    #[serde(rename = "negativePrompt", alias = "negative_prompt")]
    negative_prompt: String,
    phi: f64,
    tau: f64,
    alpha: f64,
}
impl Default for NagWireRaw {
    fn default() -> Self {
        let value = NagWireConfig::default();
        Self {
            negative_prompt: value.negative_prompt,
            phi: value.phi,
            tau: value.tau,
            alpha: value.alpha,
        }
    }
}
impl TryFrom<NagWireRaw> for NagWireConfig {
    type Error = String;
    fn try_from(raw: NagWireRaw) -> Result<Self, Self::Error> {
        let wire = Self {
            negative_prompt: raw.negative_prompt,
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
pub fn plain_accelerated_request(payload: &JsonObject, entry: &JsonObject) -> bool {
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
    let mut cap = capability_from_entry(entry)?;
    if let Some(cap) = cap.as_mut() {
        cap.default_guidance = if plain_accelerated_request(payload, entry) {
            cap.cfg_off_guidance
        } else {
            entry
                .get("defaults")
                .and_then(|v| v.get("guidanceScale"))
                .and_then(number)
                .unwrap_or(cap.default_guidance)
        };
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
        json!({"nag":{"defaultGuidance":0,"cfgOffGuidance":0},"defaults":{"guidanceScale":0}})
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
