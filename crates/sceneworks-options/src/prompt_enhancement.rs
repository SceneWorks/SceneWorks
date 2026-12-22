//! Static prompt-enhancement policy. Backend availability and edit-route asset checks stay native.
use crate::{contracts::JsonObject, request_validation::ValidationRefusal};
use serde_json::Value;

pub const FACT_KEY: &str = "promptEnhancement";
pub const MAX_TEMPERATURE: f64 = 2.0;

/// The widest token budget of any enhancer (MOSS's).
const WIDEST_MAX_TOKENS: u64 = 32_768;

/// The pinned SDK's model ceilings, guarded against its exported policy by worker tests.
/// Keeping this tiny data projection here avoids importing native engines into WASM.
fn declared_max_tokens(model: &str) -> Option<u64> {
    match model {
        "flux2_dev" => Some(2_048),
        "flux3_klein" | "flux3_klein_base" => Some(3_584),
        "ideogram_4_6_dev" => Some(4_096),
        // MOSS's in-job enhancer generates on its own Qwen3.5-9B text encoder (default 4096).
        "moss_image_base" | "moss_image_sft" => Some(WIDEST_MAX_TOKENS),
        _ => None,
    }
}

pub fn max_tokens(model: &str) -> u64 {
    declared_max_tokens(model).unwrap_or(2_048)
}

/// The model whose enhancer a request runs. An imported MOSS checkpoint keeps its own id but
/// encodes prompts with its bound base's text encoder, so it runs that base's enhancer. Imports of
/// other families render without an enhancer and keep their own id, which [`validate`] refuses.
pub fn enhancer_model<'a>(model: &'a str, entry: &'a JsonObject) -> &'a str {
    entry
        .get("policyModel")
        .and_then(Value::as_str)
        .filter(|policy| crate::is_moss_image(policy))
        .unwrap_or(model)
}

/// [`fields`] before the catalog entry is known. An id this module does not name may be an import,
/// so only the widest budget applies here; [`validate`] applies the bound base's own afterwards.
/// Returns whether the request turns enhancement on.
pub fn shape_fields(model: &str, advanced: &JsonObject) -> Result<bool, ValidationRefusal> {
    let limit = declared_max_tokens(model).unwrap_or(WIDEST_MAX_TOKENS);
    fields_within(limit, advanced).map(|(enabled, _, _)| enabled)
}

/// `model` is the [`enhancer_model`], not an import's own id.
pub fn fields(
    model: &str,
    advanced: &JsonObject,
) -> Result<(bool, Option<f32>, Option<u32>), ValidationRefusal> {
    fields_within(max_tokens(model), advanced)
}

fn fields_within(
    limit: u64,
    advanced: &JsonObject,
) -> Result<(bool, Option<f32>, Option<u32>), ValidationRefusal> {
    let fail =
        |key: &str, detail: String| ValidationRefusal::new(format!("advanced.{key}"), detail);
    if advanced.contains_key(FACT_KEY) {
        return Err(fail(
            FACT_KEY,
            format!("advanced.{FACT_KEY} is worker-owned and cannot be supplied by a client"),
        ));
    }
    let enabled = match advanced.get("enhancePrompt") {
        None => false,
        Some(Value::Bool(enabled)) => *enabled,
        Some(_) => {
            return Err(fail(
                "enhancePrompt",
                "advanced.enhancePrompt must be a boolean".into(),
            ))
        }
    };
    let temperature = advanced
        .get("enhanceTemperature")
        .map(|value| {
            let value = value
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    fail(
                        "enhanceTemperature",
                        "advanced.enhanceTemperature must be a finite number".into(),
                    )
                })?;
            if !(0.0..=MAX_TEMPERATURE).contains(&value) {
                return Err(fail(
                    "enhanceTemperature",
                    format!("advanced.enhanceTemperature must be between 0 and {MAX_TEMPERATURE}"),
                ));
            }
            if !enabled {
                return Err(fail(
                    "enhanceTemperature",
                    "advanced.enhanceTemperature requires advanced.enhancePrompt=true".into(),
                ));
            }
            Ok(value as f32)
        })
        .transpose()?;
    let tokens = advanced
        .get("enhanceMaxTokens")
        .map(|value| {
            let value = value.as_u64().ok_or_else(|| {
                fail(
                    "enhanceMaxTokens",
                    "advanced.enhanceMaxTokens must be an integer".into(),
                )
            })?;
            if !(1..=limit).contains(&value) {
                return Err(fail(
                    "enhanceMaxTokens",
                    format!("advanced.enhanceMaxTokens must be between 1 and {limit}"),
                ));
            }
            if !enabled {
                return Err(fail(
                    "enhanceMaxTokens",
                    "advanced.enhanceMaxTokens requires advanced.enhancePrompt=true".into(),
                ));
            }
            Ok(value as u32)
        })
        .transpose()?;
    Ok((enabled, temperature, tokens))
}

/// `model` is the [`enhancer_model`], not an import's own id.
pub fn validate(model: &str, advanced: &JsonObject) -> Result<bool, ValidationRefusal> {
    let (enabled, _, _) = fields(model, advanced)?;
    if !enabled {
        return Ok(false);
    }
    if !matches!(
        model,
        "flux2_dev"
            | "flux3_klein"
            | "flux3_klein_base"
            | "ideogram_4_6_dev"
            | "moss_image_base"
            | "moss_image_sft"
    ) {
        return Err(ValidationRefusal::new("advanced.enhancePrompt", "advanced.enhancePrompt is supported only by FLUX.2-dev, FLUX 3 Image Klein, Ideogram 4.6 Dev and MOSS-Image; FLUX.2-Klein and other models reject it"));
    }
    let strict_control = advanced
        .get("poses")
        .and_then(Value::as_array)
        .is_some_and(|poses| !poses.is_empty())
        || ["controlWeights", "controlImage", "controlMode"]
            .iter()
            .any(|key| advanced.contains_key(*key));
    if strict_control {
        return Err(ValidationRefusal::new(
            "advanced.enhancePrompt",
            "advanced.enhancePrompt cannot be combined with strict control",
        ));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn object(value: Value) -> JsonObject {
        value.as_object().unwrap().clone()
    }

    /// An import keeps its own id in the request; its entry names the base it runs on.
    #[test]
    fn a_moss_import_runs_the_enhancer_of_its_bound_base() {
        for base in ["moss_image_base", "moss_image_sft"] {
            let entry = object(json!({"id":"serenity","policyModel":base}));
            assert_eq!(enhancer_model("serenity", &entry), base);
            for (tokens, accepted) in [(1, true), (32_768, true), (32_769, false)] {
                let advanced = object(json!({"enhancePrompt":true,"enhanceMaxTokens":tokens}));
                assert_eq!(
                    validate(enhancer_model("serenity", &entry), &advanced).is_ok(),
                    accepted,
                    "{base}: {tokens}"
                );
            }
        }
        let on = object(json!({"enhancePrompt":true}));
        for entry in [
            json!({"id":"mine"}),
            json!({"id":"mine","policyModel":"krea_2_raw"}),
            json!({"id":"mine","policyModel":"flux2_dev"}),
        ] {
            let entry = object(entry);
            assert_eq!(enhancer_model("mine", &entry), "mine");
            assert!(validate(enhancer_model("mine", &entry), &on).is_err());
        }
    }

    /// Shape runs before the entry is known: an unknown id gets the widest budget there, and the
    /// models this module names keep their own.
    #[test]
    fn the_shape_check_leaves_an_unknown_id_to_the_entry_aware_check() {
        let tokens = |tokens: u64| object(json!({"enhancePrompt":true,"enhanceMaxTokens":tokens}));
        assert!(shape_fields("serenity", &tokens(32_768)).is_ok());
        assert!(shape_fields("serenity", &tokens(32_769)).is_err());
        assert!(shape_fields("flux2_dev", &tokens(2_049)).is_err());
        let unbound = object(json!({"id":"serenity"}));
        assert!(validate(enhancer_model("serenity", &unbound), &tokens(2_049)).is_err());
    }
}
