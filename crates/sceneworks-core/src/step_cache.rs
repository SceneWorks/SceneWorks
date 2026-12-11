//! Bridge between SceneWorks' portable `advanced.stepCache` wire contract
//! ([`sceneworks_options::step_cache`]) and `gen_core`'s [`gen_core::StepCacheConfig`] /
//! [`gen_core::StepCacheTelemetry`] (`SW-7444` / `OPT-17`).
//!
//! Enforces E11's invariant that diffusion step caching is explicit user opt-in only, OFF by
//! default (`None`), and completely separate from memory strategy / admission.

use sceneworks_options::step_cache::{
    StepCacheExecutionReportWire, StepCacheStrategyWire, StepCacheWire,
};

/// Convert wire strategy enum to `gen_core::StepCacheStrategy`.
pub const fn to_gen_core_strategy(strategy: StepCacheStrategyWire) -> gen_core::StepCacheStrategy {
    match strategy {
        StepCacheStrategyWire::FirstBlockCache => gen_core::StepCacheStrategy::FirstBlockCache,
        StepCacheStrategyWire::TeaCache => gen_core::StepCacheStrategy::TeaCache,
    }
}

/// Convert `gen_core::StepCacheStrategy` to wire strategy enum.
pub const fn from_gen_core_strategy(
    strategy: gen_core::StepCacheStrategy,
) -> StepCacheStrategyWire {
    match strategy {
        gen_core::StepCacheStrategy::FirstBlockCache => StepCacheStrategyWire::FirstBlockCache,
        gen_core::StepCacheStrategy::TeaCache => StepCacheStrategyWire::TeaCache,
    }
}

/// Convert a validated [`StepCacheWire`] into `Option<gen_core::StepCacheConfig>`.
///
/// Returns `Ok(None)` when the wire object is inactive (`enabled: false` or `{}`).
/// Validates bounds against both SceneWorks and `gen_core::StepCacheConfig::validate`.
pub fn to_gen_core_config(
    wire: &StepCacheWire,
) -> Result<Option<gen_core::StepCacheConfig>, String> {
    wire.validate().map_err(|err| err.detail)?;
    if !wire.is_active() {
        return Ok(None);
    }
    let config = gen_core::StepCacheConfig {
        threshold: wire.threshold_f32(),
        strategy: to_gen_core_strategy(wire.strategy()),
        first_steps_to_keep: wire.first_steps_to_keep(),
        last_steps_to_keep: wire.last_steps_to_keep(),
        max_consecutive_skips: wire.max_consecutive_skips(),
    };
    config.validate().map_err(|err| err.to_string())?;
    Ok(Some(config))
}

/// Convert engine [`gen_core::StepCacheTelemetry`] into the canonical wire receipt.
pub fn telemetry_to_wire(telemetry: &gen_core::StepCacheTelemetry) -> StepCacheExecutionReportWire {
    StepCacheExecutionReportWire::from_parts(
        from_gen_core_strategy(telemetry.strategy),
        telemetry.threshold,
        telemetry.skipped_steps,
        telemetry.evaluated_steps,
    )
}

/// Serialize engine [`gen_core::StepCacheTelemetry`] to JSON (`{ strategy, threshold,
/// skippedSteps, evaluatedSteps }`).
pub fn telemetry_to_json(telemetry: &gen_core::StepCacheTelemetry) -> serde_json::Value {
    serde_json::to_value(telemetry_to_wire(telemetry))
        .expect("StepCacheExecutionReportWire serializes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_options::step_cache::{
        DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP, DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP,
        DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS,
    };
    use serde_json::json;

    #[test]
    fn wire_default_constants_match_gen_core() {
        assert_eq!(
            DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP,
            gen_core::DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP
        );
        assert_eq!(
            DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP,
            gen_core::DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP
        );
        assert_eq!(
            DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS,
            gen_core::DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS
        );
    }

    #[test]
    fn converts_active_wire_to_gen_core_config_and_leaves_inactive_none() {
        assert_eq!(to_gen_core_config(&StepCacheWire::default()).unwrap(), None);
        assert_eq!(
            to_gen_core_config(&StepCacheWire {
                enabled: Some(false),
                strategy: Some(StepCacheStrategyWire::TeaCache),
                threshold: Some(0.15),
                ..Default::default()
            })
            .unwrap(),
            None
        );

        let zero = to_gen_core_config(&StepCacheWire {
            threshold: Some(0.0),
            ..Default::default()
        })
        .unwrap()
        .expect("zero-threshold floor forwards");
        assert_eq!(zero, gen_core::StepCacheConfig::first_block_cache(0.0));
        assert!(!zero.is_enabled());

        let tea = to_gen_core_config(&StepCacheWire {
            enabled: Some(true),
            strategy: Some(StepCacheStrategyWire::TeaCache),
            threshold: Some(0.15),
            first_steps_to_keep: Some(2),
            last_steps_to_keep: Some(1),
            max_consecutive_skips: Some(3),
        })
        .unwrap()
        .expect("active TeaCache config");
        assert_eq!(
            tea,
            gen_core::StepCacheConfig {
                threshold: 0.15,
                strategy: gen_core::StepCacheStrategy::TeaCache,
                first_steps_to_keep: 2,
                last_steps_to_keep: 1,
                max_consecutive_skips: 3,
            }
        );
        assert!(tea.is_enabled());

        for bad in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            let wire = StepCacheWire {
                threshold: Some(bad),
                ..Default::default()
            };
            assert!(to_gen_core_config(&wire).is_err(), "threshold={bad}");
        }
    }

    #[test]
    fn telemetry_serializes_with_canonical_camel_case_fields() {
        let telemetry = gen_core::StepCacheTelemetry {
            strategy: gen_core::StepCacheStrategy::TeaCache,
            threshold: 0.15,
            skipped_steps: 9,
            evaluated_steps: 19,
        };
        assert_eq!(
            telemetry_to_json(&telemetry),
            json!({
                "strategy": "tea_cache",
                "threshold": 0.15,
                "skippedSteps": 9,
                "evaluatedSteps": 19
            })
        );
    }
}
