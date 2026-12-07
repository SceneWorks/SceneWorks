//! Explicit user opt-in diffusion step caching (`advanced.stepCache`, SW-7444 / OPT-17).
//!
//! Supports First-Block Cache (WaveSpeed-style) and TeaCache relative-L1 residual skipping for
//! supported multi-step image and video DiTs (`Wan 2.2`, `LTX`, `Flux2-Dev`, `Qwen-Image-2.1`,
//! `SD3.5`, `Ideogram-4`, `Mochi`).
//!
//! # Contract invariants (E11 / SW-7444)
//! 1. **OFF by default**: absent / `null` / `{}` / `{ enabled: false }` resolves to `None`.
//! 2. **Explicit user opt-in only**: never auto-selected by admission, optimized composition, or
//!    memory strategy.
//! 3. **Exact zero-skip floor**: `threshold == 0.0` is valid and forwards to the engine so zero
//!    steps are skipped and telemetry records `skippedSteps: 0`. Negative or non-finite thresholds
//!    are rejected.
//! 4. **Multi-step DiT routes only**: unsupported models and distilled/few-step routes (turbo,
//!    klein, Wan 2.2 Lightning 4-step, LTX-2.5 distilled, LTX distilled pipeline, lightning/lcm/
//!    hyper samplers) are refused cleanly with typed [`ValidationRefusal`].

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contracts::JsonObject;
use crate::request_validation::ValidationRefusal;

/// Canonical `advanced.stepCache` request option key.
pub const STEP_CACHE_KEY: &str = "stepCache";
/// Accepted snake_case alias `advanced.step_cache`.
pub const STEP_CACHE_SNAKE_KEY: &str = "step_cache";
/// Worker-owned per-asset/job telemetry receipt key (`rawAdapterSettings.stepCacheExecutionReport`).
pub const STEP_CACHE_REPORT_KEY: &str = "stepCacheExecutionReport";
/// Legacy/snake_case receipt key scrubbed on replay/share.
pub const STEP_CACHE_REPORT_SNAKE_KEY: &str = "step_cache_execution_report";

/// Mirrors `gen_core::DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP`.
pub const DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP: usize = 1;
/// Mirrors `gen_core::DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP`.
pub const DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP: usize = 1;
/// Mirrors `gen_core::DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS`.
pub const DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS: usize = 2;

/// Multi-step image DiT catalog model IDs that implement `gen_core::StepCacheConfig`.
pub const SUPPORTED_IMAGE_MODELS: &[&str] = &[
    "flux2_dev",
    "qwen_image_2_1",
    "sd3_5_large",
    "sd3_5_medium",
    "ideogram_4",
];

/// Multi-step video DiT catalog model IDs that implement `gen_core::StepCacheConfig`.
pub const SUPPORTED_VIDEO_MODELS: &[&str] = &[
    "wan_2_2",
    "wan_2_2_t2v_14b",
    "wan_2_2_i2v_14b",
    "wan_2_2_vace_fun_14b",
    "ltx_2_3",
    "ltx_2_3_eros",
    "ltx_2_5",
    "mochi_1",
];

/// Whether `model` is one of the multi-step image or video DiTs that ship step caching.
pub fn supports_step_cache_model(model: &str) -> bool {
    SUPPORTED_IMAGE_MODELS.contains(&model) || SUPPORTED_VIDEO_MODELS.contains(&model)
}

/// Distilled/few-step siblings of the supported DiT families; named for clearer refusal copy.
pub fn is_distilled_sibling_model(model: &str) -> bool {
    matches!(
        model,
        "flux2_klein_9b"
            | "flux2_klein_9b_kv"
            | "flux2_klein_9b_true_v2"
            | "qwen_image_2_1_turbo"
            | "sd3_5_large_turbo"
            | "ideogram_4_turbo"
    )
}

fn clean_f32_as_f64(value: f32) -> f64 {
    value
        .to_string()
        .parse::<f64>()
        .unwrap_or_else(|_| f64::from(value))
}

/// Wire strategy matching `gen_core::StepCacheStrategy` (`first_block_cache` | `tea_cache`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepCacheStrategyWire {
    /// First-Block Cache (WaveSpeed-style anchor residual comparison).
    #[default]
    FirstBlockCache,
    /// TeaCache (accumulated step-to-step relative-L1 residual distance).
    TeaCache,
}

impl StepCacheStrategyWire {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirstBlockCache => "first_block_cache",
            Self::TeaCache => "tea_cache",
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepCacheWireRaw {
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    strategy: Option<StepCacheStrategyWire>,
    #[serde(default)]
    threshold: Option<f64>,
    #[serde(default, rename = "firstStepsToKeep")]
    first_steps_to_keep_camel: Option<u32>,
    #[serde(default, rename = "first_steps_to_keep")]
    first_steps_to_keep_snake: Option<u32>,
    #[serde(default, rename = "lastStepsToKeep")]
    last_steps_to_keep_camel: Option<u32>,
    #[serde(default, rename = "last_steps_to_keep")]
    last_steps_to_keep_snake: Option<u32>,
    #[serde(default, rename = "maxConsecutiveSkips")]
    max_consecutive_skips_camel: Option<u32>,
    #[serde(default, rename = "max_consecutive_skips")]
    max_consecutive_skips_snake: Option<u32>,
}

fn merge_u32_alias(
    camel: Option<u32>,
    snake: Option<u32>,
    conflict_msg: &'static str,
) -> Result<Option<u32>, &'static str> {
    match (camel, snake) {
        (Some(a), Some(b)) if a != b => Err(conflict_msg),
        (Some(a), _) | (None, Some(a)) => Ok(Some(a)),
        (None, None) => Ok(None),
    }
}

/// Authored `advanced.stepCache` wire object (`camelCase`, accepting `snake_case` field aliases
/// on read and failing closed on unknown keys or conflicting alias values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "StepCacheWireRaw")]
pub struct StepCacheWire {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<StepCacheStrategyWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    #[serde(rename = "firstStepsToKeep", skip_serializing_if = "Option::is_none")]
    pub first_steps_to_keep: Option<u32>,
    #[serde(rename = "lastStepsToKeep", skip_serializing_if = "Option::is_none")]
    pub last_steps_to_keep: Option<u32>,
    #[serde(
        rename = "maxConsecutiveSkips",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_consecutive_skips: Option<u32>,
}

impl TryFrom<StepCacheWireRaw> for StepCacheWire {
    type Error = &'static str;

    fn try_from(raw: StepCacheWireRaw) -> Result<Self, Self::Error> {
        let first_steps_to_keep = merge_u32_alias(
            raw.first_steps_to_keep_camel,
            raw.first_steps_to_keep_snake,
            "conflicting firstStepsToKeep and first_steps_to_keep values",
        )?;
        let last_steps_to_keep = merge_u32_alias(
            raw.last_steps_to_keep_camel,
            raw.last_steps_to_keep_snake,
            "conflicting lastStepsToKeep and last_steps_to_keep values",
        )?;
        let max_consecutive_skips = merge_u32_alias(
            raw.max_consecutive_skips_camel,
            raw.max_consecutive_skips_snake,
            "conflicting maxConsecutiveSkips and max_consecutive_skips values",
        )?;
        Ok(Self {
            enabled: raw.enabled,
            strategy: raw.strategy,
            threshold: raw.threshold,
            first_steps_to_keep,
            last_steps_to_keep,
            max_consecutive_skips,
        })
    }
}

impl StepCacheWire {
    /// Whether this wire object actively opts into step caching.
    ///
    /// - `enabled: Some(false)` -> `false` (explicit opt-out).
    /// - Empty `{}` (all fields `None`) -> `false` (inert, consistent with `lossyAttention: {}`).
    /// - Any explicit opt-in (`enabled: Some(true)` or any configured strategy/threshold/bound) ->
    ///   `true`. Note that `threshold: Some(0.0)` is active and forwards to the engine as the
    ///   exact zero-skip floor.
    pub fn is_active(&self) -> bool {
        if self.enabled == Some(false) {
            return false;
        }
        self.enabled == Some(true)
            || self.strategy.is_some()
            || self.threshold.is_some()
            || self.first_steps_to_keep.is_some()
            || self.last_steps_to_keep.is_some()
            || self.max_consecutive_skips.is_some()
    }

    pub fn strategy(&self) -> StepCacheStrategyWire {
        self.strategy.unwrap_or_default()
    }

    pub fn threshold_f32(&self) -> f32 {
        self.threshold.unwrap_or(0.0) as f32
    }

    pub fn first_steps_to_keep(&self) -> usize {
        self.first_steps_to_keep
            .map_or(DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP, |v| v as usize)
    }

    pub fn last_steps_to_keep(&self) -> usize {
        self.last_steps_to_keep
            .map_or(DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP, |v| v as usize)
    }

    pub fn max_consecutive_skips(&self) -> usize {
        self.max_consecutive_skips
            .map_or(DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS, |v| v as usize)
    }

    /// Range-check authored fields, matching `gen_core::StepCacheConfig::validate`.
    /// Accepts `threshold == 0.0`; rejects negative, NaN, infinite, or f32-overflow thresholds.
    pub fn validate(&self) -> Result<(), ValidationRefusal> {
        if let Some(threshold) = self.threshold {
            let narrowed = threshold as f32;
            if !threshold.is_finite() || !narrowed.is_finite() {
                return Err(ValidationRefusal::new(
                    "advanced.stepCache.threshold",
                    format!("advanced.stepCache.threshold must be finite (got {threshold})"),
                ));
            }
            if threshold < 0.0 || narrowed < 0.0 {
                return Err(ValidationRefusal::new(
                    "advanced.stepCache.threshold",
                    format!("advanced.stepCache.threshold must be >= 0.0 (got {threshold})"),
                ));
            }
        }
        Ok(())
    }
}

/// Completed provider step-cache execution receipt (`rawAdapterSettings.stepCacheExecutionReport`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepCacheExecutionReportWire {
    pub strategy: StepCacheStrategyWire,
    pub threshold: f64,
    #[serde(rename = "skippedSteps", alias = "skipped_steps")]
    pub skipped_steps: u32,
    #[serde(rename = "evaluatedSteps", alias = "evaluated_steps")]
    pub evaluated_steps: u32,
}

impl StepCacheExecutionReportWire {
    pub fn from_parts(
        strategy: StepCacheStrategyWire,
        threshold: f32,
        skipped_steps: u32,
        evaluated_steps: u32,
    ) -> Self {
        Self {
            strategy,
            threshold: clean_f32_as_f64(threshold),
            skipped_steps,
            evaluated_steps,
        }
    }
}

fn normalize_serde_path(raw_path: &str, detail: &str) -> String {
    if detail.contains("conflicting firstStepsToKeep and first_steps_to_keep") {
        return "advanced.stepCache.firstStepsToKeep".to_owned();
    }
    if detail.contains("conflicting lastStepsToKeep and last_steps_to_keep") {
        return "advanced.stepCache.lastStepsToKeep".to_owned();
    }
    if detail.contains("conflicting maxConsecutiveSkips and max_consecutive_skips") {
        return "advanced.stepCache.maxConsecutiveSkips".to_owned();
    }
    let trimmed = raw_path.trim_matches('.');
    if trimmed.is_empty() {
        return "advanced.stepCache".to_owned();
    }
    let head = trimmed.split(['.', '[']).next().unwrap_or_default();
    match head {
        "enabled" => "advanced.stepCache.enabled".to_owned(),
        "strategy" => "advanced.stepCache.strategy".to_owned(),
        "threshold" => "advanced.stepCache.threshold".to_owned(),
        "firstStepsToKeep" | "first_steps_to_keep" => {
            "advanced.stepCache.firstStepsToKeep".to_owned()
        }
        "lastStepsToKeep" | "last_steps_to_keep" => "advanced.stepCache.lastStepsToKeep".to_owned(),
        "maxConsecutiveSkips" | "max_consecutive_skips" => {
            "advanced.stepCache.maxConsecutiveSkips".to_owned()
        }
        _ => "advanced.stepCache".to_owned(),
    }
}

/// Read `advanced.stepCache` or its snake_case alias `advanced.step_cache`, rejecting conflicting
/// non-null values when both are present.
pub fn raw_step_cache_value(advanced: &JsonObject) -> Result<Option<&Value>, ValidationRefusal> {
    let camel = advanced
        .get(STEP_CACHE_KEY)
        .filter(|value| !value.is_null());
    let snake = advanced
        .get(STEP_CACHE_SNAKE_KEY)
        .filter(|value| !value.is_null());
    match (camel, snake) {
        (Some(a), Some(b)) if a != b => Err(ValidationRefusal::new(
            "advanced.stepCache",
            "conflicting advanced.stepCache and advanced.step_cache values",
        )),
        (Some(value), _) | (None, Some(value)) => Ok(Some(value)),
        (None, None) => Ok(None),
    }
}

/// Strictly decode and range-check a raw `advanced.stepCache` value (shape validation).
pub fn parse_step_cache_wire_value(value: &Value) -> Result<StepCacheWire, ValidationRefusal> {
    if !value.is_object() {
        return Err(ValidationRefusal::new(
            "advanced.stepCache",
            format!("advanced.stepCache must be an object, got {value}"),
        ));
    }
    let wire: StepCacheWire = serde_path_to_error::deserialize(value.clone()).map_err(|error| {
        let inner = error.inner().to_string();
        let field = normalize_serde_path(&error.path().to_string(), &inner);
        ValidationRefusal::new(field, format!("advanced.stepCache: {inner}"))
    })?;
    wire.validate()?;
    Ok(wire)
}

/// Validate that a typed, active step-cache selection is supported on `model` and its current
/// route/mode (rejecting unsupported models and distilled few-step routes).
pub fn validate_step_cache_route(
    model: &str,
    lightning: Option<bool>,
    transformer_variant: Option<&str>,
    ltx_pipeline: Option<&str>,
    sampler: Option<&str>,
    entry: &JsonObject,
) -> Result<(), ValidationRefusal> {
    if !supports_step_cache_model(model) {
        let detail = if is_distilled_sibling_model(model) {
            format!(
                "{model} is a distilled/few-step variant and does not support diffusion step \
                 caching (advanced.stepCache applies only to multi-step image and video DiTs)"
            )
        } else {
            format!(
                "{model} does not support diffusion step caching (advanced.stepCache is supported \
                 only on multi-step Wan 2.2, LTX, FLUX.2-dev, Qwen-Image-2.1, SD3.5, Ideogram-4, \
                 and Mochi routes)"
            )
        };
        return Err(ValidationRefusal::new("advanced.stepCache", detail));
    }

    if matches!(model, "wan_2_2_t2v_14b" | "wan_2_2_i2v_14b") {
        let default_lightning = entry
            .get("video")
            .and_then(|video| video.get("supportsLightning"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if lightning.unwrap_or(default_lightning) {
            return Err(ValidationRefusal::new(
                "advanced.stepCache",
                format!(
                    "{model}: advanced.stepCache is not supported with 4-step Lightning distilled \
                     mode; set advanced.lightning to false for multi-step denoising"
                ),
            ));
        }
    }

    if model == "ltx_2_5" {
        let variant = transformer_variant
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .unwrap_or("distilled");
        if variant.eq_ignore_ascii_case("distilled") {
            return Err(ValidationRefusal::new(
                "advanced.stepCache",
                "ltx_2_5: advanced.stepCache is not supported with the distilled transformer \
                 variant; set advanced.transformerVariant to \"dev\" for multi-step denoising",
            ));
        }
    }

    if matches!(model, "ltx_2_3" | "ltx_2_3_eros")
        && ltx_pipeline
            .map(str::trim)
            .is_some_and(|pipeline| pipeline.eq_ignore_ascii_case("distilled"))
    {
        return Err(ValidationRefusal::new(
            "advanced.stepCache",
            format!("{model}: advanced.stepCache is not supported with the distilled LTX pipeline"),
        ));
    }

    if sampler.map(str::trim).is_some_and(|name| {
        name.eq_ignore_ascii_case("lightning")
            || name.eq_ignore_ascii_case("lcm")
            || name.eq_ignore_ascii_case("hyper")
    }) {
        return Err(ValidationRefusal::new(
            "advanced.stepCache",
            format!(
                "{model}: advanced.stepCache is not supported with distilled few-step samplers \
                 (lightning/lcm/hyper)"
            ),
        ));
    }

    Ok(())
}

/// Model- and route-aware validation of `advanced.stepCache` on a request payload.
///
/// Returns `Ok(None)` when absent, `null`, `{}`, or `{ enabled: false }`.
pub fn requested_step_cache(
    model: &str,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<StepCacheWire>, ValidationRefusal> {
    let Some(raw) = raw_step_cache_value(advanced)? else {
        return Ok(None);
    };
    let wire = parse_step_cache_wire_value(raw)?;
    if !wire.is_active() {
        return Ok(None);
    }
    let lightning = advanced.get("lightning").and_then(Value::as_bool);
    let transformer_variant = advanced.get("transformerVariant").and_then(Value::as_str);
    let ltx_pipeline = advanced.get("ltxPipeline").and_then(Value::as_str);
    let sampler = advanced.get("sampler").and_then(Value::as_str);
    validate_step_cache_route(
        model,
        lightning,
        transformer_variant,
        ltx_pipeline,
        sampler,
        entry,
    )?;
    Ok(Some(wire))
}

/// Sanitize `advanced.stepCache` for workflow-share envelopes: drops malformed, unknown-field, or
/// inactive blocks, and canonicalizes field names to `camelCase`.
pub fn sanitize_share_step_cache(value: &Value) -> Option<Value> {
    let wire = parse_step_cache_wire_value(value).ok()?;
    if !wire.is_active() {
        return None;
    }
    serde_json::to_value(wire).ok()
}

/// Sanitize `advanced.stepCacheExecutionReport` for workflow-share envelopes.
pub fn sanitize_share_step_cache_report(value: &Value) -> Option<Value> {
    let report: StepCacheExecutionReportWire = serde_json::from_value(value.clone()).ok()?;
    let narrowed = report.threshold as f32;
    if !report.threshold.is_finite() || !narrowed.is_finite() || report.threshold < 0.0 {
        return None;
    }
    if report.skipped_steps == 0 && report.evaluated_steps == 0 {
        return None;
    }
    serde_json::to_value(report).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(value: Value) -> JsonObject {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn default_absent_null_empty_and_disabled_resolve_to_none() {
        let entry = JsonObject::new();
        for advanced in [
            json!({}),
            json!({ "stepCache": null }),
            json!({ "step_cache": null }),
            json!({ "stepCache": {} }),
            json!({ "stepCache": { "enabled": false } }),
            json!({ "stepCache": { "enabled": false, "strategy": "tea_cache", "threshold": 0.15 } }),
        ] {
            // Inactive/disabled must resolve to None even on an unsupported model.
            assert_eq!(
                requested_step_cache("sdxl", &obj(advanced.clone()), &entry).unwrap(),
                None,
                "{advanced}"
            );
        }
    }

    #[test]
    fn parses_canonical_and_snake_case_aliases_and_rejects_conflicts() {
        let entry = JsonObject::new();
        let snake = obj(json!({
            "step_cache": {
                "strategy": "tea_cache",
                "threshold": 0.15,
                "first_steps_to_keep": 2,
                "last_steps_to_keep": 3,
                "max_consecutive_skips": 4
            }
        }));
        let wire = requested_step_cache("flux2_dev", &snake, &entry)
            .unwrap()
            .expect("active step cache");
        assert!(wire.is_active());
        assert_eq!(wire.strategy(), StepCacheStrategyWire::TeaCache);
        assert_eq!(wire.threshold_f32(), 0.15_f32);
        assert_eq!(wire.first_steps_to_keep(), 2);
        assert_eq!(wire.last_steps_to_keep(), 3);
        assert_eq!(wire.max_consecutive_skips(), 4);

        // Canonical camelCase serialization
        let canonical = serde_json::to_value(wire).unwrap();
        assert_eq!(
            canonical,
            json!({
                "strategy": "tea_cache",
                "threshold": 0.15,
                "firstStepsToKeep": 2,
                "lastStepsToKeep": 3,
                "maxConsecutiveSkips": 4
            })
        );

        // Zero threshold is valid (exact zero-skip floor)
        let zero = obj(json!({ "stepCache": { "threshold": 0.0 } }));
        let zero_wire = requested_step_cache("sd3_5_large", &zero, &entry)
            .unwrap()
            .expect("zero-threshold floor must forward");
        assert_eq!(zero_wire.strategy(), StepCacheStrategyWire::FirstBlockCache);
        assert_eq!(zero_wire.threshold_f32(), 0.0);
        assert_eq!(
            zero_wire.first_steps_to_keep(),
            DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP
        );
        assert_eq!(
            zero_wire.last_steps_to_keep(),
            DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP
        );
        assert_eq!(
            zero_wire.max_consecutive_skips(),
            DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS
        );

        // Conflicting top-level aliases rejected
        let top_conflict = obj(json!({
            "stepCache": { "threshold": 0.1 },
            "step_cache": { "threshold": 0.2 }
        }));
        let err = requested_step_cache("flux2_dev", &top_conflict, &entry).unwrap_err();
        assert_eq!(err.field, "advanced.stepCache");

        // Conflicting nested field aliases rejected with exact field path
        for (bad, expected_field) in [
            (
                json!({ "threshold": 0.1, "firstStepsToKeep": 1, "first_steps_to_keep": 2 }),
                "advanced.stepCache.firstStepsToKeep",
            ),
            (
                json!({ "threshold": 0.1, "lastStepsToKeep": 1, "last_steps_to_keep": 2 }),
                "advanced.stepCache.lastStepsToKeep",
            ),
            (
                json!({ "threshold": 0.1, "maxConsecutiveSkips": 2, "max_consecutive_skips": 3 }),
                "advanced.stepCache.maxConsecutiveSkips",
            ),
        ] {
            let err = parse_step_cache_wire_value(&bad).unwrap_err();
            assert_eq!(err.field, expected_field, "{bad}: {err:?}");
        }
    }

    #[test]
    fn rejects_invalid_thresholds_strategies_unknown_fields_and_shapes() {
        for (bad, expected_field) in [
            (json!(true), "advanced.stepCache"),
            (json!("tea_cache"), "advanced.stepCache"),
            (
                json!({ "threshold": -0.01 }),
                "advanced.stepCache.threshold",
            ),
            (
                json!({ "threshold": 1e300 }),
                "advanced.stepCache.threshold",
            ),
            (
                json!({ "threshold": "0.15" }),
                "advanced.stepCache.threshold",
            ),
            (
                json!({ "enabled": false, "threshold": -1.0 }),
                "advanced.stepCache.threshold",
            ),
            (
                json!({ "strategy": "magic_cache", "threshold": 0.1 }),
                "advanced.stepCache.strategy",
            ),
            (
                json!({ "firstStepsToKeep": -1 }),
                "advanced.stepCache.firstStepsToKeep",
            ),
            (
                json!({ "threshold": 0.1, "unknownField": true }),
                "advanced.stepCache",
            ),
        ] {
            let err = parse_step_cache_wire_value(&bad).unwrap_err();
            assert_eq!(err.field, expected_field, "{bad}: {err:?}");
        }

        // Direct non-finite f64 checks (JSON cannot represent NaN/Inf, Rust structs can)
        for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let wire = StepCacheWire {
                threshold: Some(nonfinite),
                ..Default::default()
            };
            let err = wire.validate().unwrap_err();
            assert_eq!(err.field, "advanced.stepCache.threshold");
        }
    }

    #[test]
    fn admits_supported_multistep_models_and_rejects_unsupported_and_distilled_routes() {
        let entry = JsonObject::new();
        let active = obj(json!({
            "stepCache": { "strategy": "tea_cache", "threshold": 0.15 }
        }));

        for model in [
            "flux2_dev",
            "qwen_image_2_1",
            "sd3_5_large",
            "sd3_5_medium",
            "ideogram_4",
            "wan_2_2",
            "wan_2_2_vace_fun_14b",
            "ltx_2_3",
            "ltx_2_3_eros",
            "mochi_1",
        ] {
            assert!(
                requested_step_cache(model, &active, &entry)
                    .unwrap()
                    .is_some(),
                "{model} should admit stepCache"
            );
        }

        // Wan 2.2 A14B: rejected with Lightning (default or explicit true), admitted when lightning=false
        let wan_entry = obj(json!({ "video": { "supportsLightning": true } }));
        for model in ["wan_2_2_t2v_14b", "wan_2_2_i2v_14b"] {
            let err = requested_step_cache(model, &active, &wan_entry).unwrap_err();
            assert_eq!(err.field, "advanced.stepCache");
            assert!(err.detail.contains("Lightning"), "{err}");

            let mut explicit_on = active.clone();
            explicit_on.insert("lightning".into(), json!(true));
            assert!(requested_step_cache(model, &explicit_on, &wan_entry).is_err());

            let mut multistep = active.clone();
            multistep.insert("lightning".into(), json!(false));
            assert!(requested_step_cache(model, &multistep, &wan_entry)
                .unwrap()
                .is_some());
        }

        // LTX-2.5: rejected with distilled (default or explicit), admitted with transformerVariant="dev"
        let err = requested_step_cache("ltx_2_5", &active, &entry).unwrap_err();
        assert_eq!(err.field, "advanced.stepCache");
        assert!(err.detail.contains("dev"), "{err}");

        let mut ltx_dev = active.clone();
        ltx_dev.insert("transformerVariant".into(), json!("dev"));
        assert!(requested_step_cache("ltx_2_5", &ltx_dev, &entry)
            .unwrap()
            .is_some());

        // LTX-2.3 explicit distilled pipeline rejected
        let mut ltx_distilled = active.clone();
        ltx_distilled.insert("ltxPipeline".into(), json!("distilled"));
        assert!(requested_step_cache("ltx_2_3", &ltx_distilled, &entry).is_err());

        // Distilled few-step sibling models rejected cleanly
        for distilled in [
            "flux2_klein_9b",
            "flux2_klein_9b_kv",
            "flux2_klein_9b_true_v2",
            "qwen_image_2_1_turbo",
            "sd3_5_large_turbo",
            "ideogram_4_turbo",
        ] {
            let err = requested_step_cache(distilled, &active, &entry).unwrap_err();
            assert_eq!(err.field, "advanced.stepCache", "{distilled}");
            assert!(err.detail.contains("distilled"), "{distilled}: {err}");
        }

        // Unsupported models rejected cleanly
        for unsupported in [
            "sdxl",
            "flux_dev",
            "flux_schnell",
            "realvisxl",
            "z_image_turbo",
            "minimax_h3",
            "moss_image_sft",
            "supra2_img",
            "svd",
            "krea_realtime_14b",
            "scail2_14b",
        ] {
            let err = requested_step_cache(unsupported, &active, &entry).unwrap_err();
            assert_eq!(err.field, "advanced.stepCache", "{unsupported}");
        }

        // Distilled sampler rejected on image model
        let mut bad_sampler = active.clone();
        bad_sampler.insert("sampler".into(), json!("lightning"));
        assert!(requested_step_cache("flux2_dev", &bad_sampler, &entry).is_err());
    }

    #[test]
    fn share_sanitizers_canonicalize_and_drop_invalid_values() {
        assert_eq!(
            sanitize_share_step_cache(&json!({
                "strategy": "tea_cache",
                "threshold": 0.12,
                "first_steps_to_keep": 2
            })),
            Some(json!({
                "strategy": "tea_cache",
                "threshold": 0.12,
                "firstStepsToKeep": 2
            }))
        );
        assert_eq!(sanitize_share_step_cache(&json!({})), None);
        assert_eq!(
            sanitize_share_step_cache(&json!({ "enabled": false, "threshold": 0.1 })),
            None
        );
        assert_eq!(
            sanitize_share_step_cache(&json!({ "threshold": 0.1, "localPath": "/tmp" })),
            None
        );

        assert_eq!(
            sanitize_share_step_cache_report(&json!({
                "strategy": "first_block_cache",
                "threshold": 0.12,
                "skipped_steps": 8,
                "evaluated_steps": 20
            })),
            Some(json!({
                "strategy": "first_block_cache",
                "threshold": 0.12,
                "skippedSteps": 8,
                "evaluatedSteps": 20
            }))
        );
        assert_eq!(
            sanitize_share_step_cache_report(&json!({
                "strategy": "first_block_cache",
                "threshold": -0.1,
                "skippedSteps": 0,
                "evaluatedSteps": 20
            })),
            None
        );
        assert_eq!(
            sanitize_share_step_cache_report(&json!({
                "strategy": "first_block_cache",
                "threshold": 0.0,
                "skippedSteps": 0,
                "evaluatedSteps": 0
            })),
            None
        );
    }
}
