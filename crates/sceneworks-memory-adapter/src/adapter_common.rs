//! Backend-neutral capture inputs and plan checks. Backend registries supply their own identity,
//! mode, and tier policy; these helpers never infer a route from a family name.
use super::*;
use gen_core::{LoadShape, MemoryStrategy};

pub fn strategy_name(strategy: MemoryStrategy) -> &'static str {
    match strategy {
        MemoryStrategy::Resident => "resident",
        MemoryStrategy::StagedResidency => "staged_residency",
        MemoryStrategy::BoundedDecode => "bounded_decode",
        MemoryStrategy::BoundedAttention => "bounded_attention",
        MemoryStrategy::BoundedTransformerResidency => "bounded_transformer_residency",
    }
}

/// Persisted spelling of the materialization shape a run actually executed under. Derived from the
/// same `LoadShape` handed to the `LoadSpec` (or, better, from the LOADED provider's calibration
/// identity) — never from the plan, which only declares what it expects (sc-16482).
pub fn load_shape_key(load_shape: LoadShape) -> &'static str {
    match load_shape {
        LoadShape::EagerMaterialization => crate::LOAD_SHAPE_EAGER,
        LoadShape::DeferredMaterialization => crate::LOAD_SHAPE_DEFERRED,
    }
}

pub fn planned_memory_strategy(request: &Value, lane: &str) -> Result<MemoryStrategy, String> {
    match crate::planned_rung(request)? {
        "resident" => Ok(MemoryStrategy::Resident),
        "staged_residency" => Ok(MemoryStrategy::StagedResidency),
        "bounded_decode" => Ok(MemoryStrategy::BoundedDecode),
        "bounded_attention" => Ok(MemoryStrategy::BoundedAttention),
        "bounded_transformer_residency" => Ok(MemoryStrategy::BoundedTransformerResidency),
        other => Err(format!("unsupported {lane} fresh-reference rung {other:?}")),
    }
}

pub fn elapsed_millis(start: std::time::Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_memory_strategy_round_trips_all_five_rungs() {
        for rung in [
            "resident",
            "staged_residency",
            "bounded_decode",
            "bounded_attention",
            "bounded_transformer_residency",
        ] {
            let request = json!({ "planned": { "strategy": { "rung": rung } } });
            assert_eq!(
                strategy_name(planned_memory_strategy(&request, "MLX").unwrap()),
                rung
            );
            assert_eq!(
                strategy_name(planned_memory_strategy(&request, "Candle").unwrap()),
                rung
            );
        }
        let request = json!({ "planned": { "strategy": { "rung": "unknown" } } });
        assert_eq!(
            planned_memory_strategy(&request, "MLX").unwrap_err(),
            "unsupported MLX fresh-reference rung \"unknown\""
        );
        assert_eq!(
            planned_memory_strategy(&request, "Candle").unwrap_err(),
            "unsupported Candle fresh-reference rung \"unknown\""
        );
    }
}
