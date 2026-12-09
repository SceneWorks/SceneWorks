//! Ideogram 4.6 request syntax. Actual reference dimensions are resolved from project assets.
use crate::contracts::JsonObject;
use serde_json::Value;

pub const ID: &str = "ideogram_4_6_dev";

/// The scheduler and worker discovery agree on these format-specific capabilities.
pub const CANDLE_FORMATS: &[(&str, &str, f32)] = &[
    ("fp8", "ideogram_4_6_fp8", 8.9),
    ("nf4", "ideogram_4_6_nf4", 8.0),
    ("int8-convrot", "ideogram_4_6_convrot", 8.9),
];

pub fn reference_ids(payload: &JsonObject) -> Result<Vec<String>, String> {
    super::ordered_reference_slots("Ideogram 4.6 Dev", payload)
}

/// A missing pair and a 0 × 0 pair both select the first reference's exact dimensions.
pub fn requested_size(payload: &JsonObject) -> Result<Option<(u32, u32)>, String> {
    let read = |key| match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("{ID}: {key} must be an unsigned integer")),
    };
    match (read("width")?, read("height")?) {
        (None, None) | (Some(0), Some(0)) => Ok(None),
        (Some(w), Some(h)) if w > 0 && h > 0 => Ok(Some((w, h))),
        _ => Err(format!("{ID}: specify both width and height or omit both")),
    }
}

pub fn validate(payload: &JsonObject) -> Result<(), String> {
    let refs = reference_ids(payload)?;
    let mode = payload
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("text_to_image");
    if !matches!(mode, "text_to_image" | "edit_image") || (mode == "edit_image" && refs.is_empty())
    {
        return Err(format!(
            "{ID}: use text_to_image or edit_image with at least one ordered reference"
        ));
    }
    let size = requested_size(payload)?;
    if refs.is_empty() && size.is_none() && payload.get("width").and_then(Value::as_u64) == Some(0)
    {
        return Err(format!(
            "{ID}: first-reference sizing requires a reference image"
        ));
    }
    if let Some((w, h)) = size {
        if w.min(h) < 256
            || w.max(h) > 8192
            || !w.is_multiple_of(16)
            || !h.is_multiple_of(16)
            || u64::from(w) * u64::from(h) > 4096 * 4096
            || w.max(h) > 6 * w.min(h)
        {
            return Err(format!("{ID}: explicit dimensions must use a 16-pixel grid, sides from 256 to 8192, at most 4096² pixels and a maximum 6:1 aspect ratio"));
        }
    }
    if payload
        .get("advanced")
        .and_then(|v| v.get("ideogram46"))
        .and_then(|v| v.get("std"))
        .and_then(Value::as_f64)
        .is_some_and(|std| std <= 0.0)
    {
        return Err(format!(
            "{ID}: logit-normal standard deviation must be positive"
        ));
    }
    for key in [
        "strength",
        "referenceStrength",
        "denoisingStrength",
        "imageStrength",
        "ipAdapterScale",
        "schedulerShift",
        "usePid",
    ] {
        if payload
            .get(key)
            .or_else(|| payload.get("advanced")?.get(key))
            .is_some_and(|v| !v.is_null() && v != &Value::Bool(false))
        {
            return Err(format!("{ID}: {key} is unsupported"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn omitted_size_preserves_duplicate_reference_slots() {
        let request = json!({"model": ID, "mode":"edit_image", "sourceAssetId":"a", "referenceAssetIds":["a", "b"], "referenceAssetId":"a", "width":0, "height":0});
        let payload = request.as_object().unwrap();
        assert_eq!(reference_ids(payload).unwrap(), ["a", "a", "b", "a"]);
        assert_eq!(requested_size(payload).unwrap(), None);
        assert!(validate(payload).is_ok());
    }

    #[test]
    fn invalid_sizes_and_foreign_controls_are_refused() {
        for value in [
            json!({"width":0,"height":512,"referenceAssetIds":["a"]}),
            json!({"width":512}),
            json!({"width":0,"height":0}),
            json!({"width":8192,"height":512}),
            json!({"width":520,"height":512}),
            json!({"advanced":{"schedulerShift":2}}),
            json!({"maskAssetId":"a"}),
        ] {
            assert!(validate(value.as_object().unwrap()).is_err(), "{value}");
        }
    }
}
