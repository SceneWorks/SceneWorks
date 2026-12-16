//! Kandinsky ImageSR 2.0 upscale request contract (epic SW-F380, story SW-7281).
//!
//! Kandinsky ImageSR 2.0 rides the existing image-upscale surfaces as the
//! `engine: "kandinsky-imagesr"` upscaler — standalone `image_upscale` jobs (Image Editor +
//! Library single/batch) and the Image Studio inline `upscale` post-processing block.
//!
//! It uses discrete `factor` (`2` or `4`) plus a calibrated `creativity` preset (`0..=8`,
//! default `4`) — or, at the API/worker layer, an optional raw baked timestep `oneStepT`
//! (mutually exclusive with `creativity`), `overlap` (`[0.0, 0.5]`), `tileBatchSize` (`>= 1`),
//! and `tileSize` (must equal the checkpoint's baked `1024` when specified).
//!
//! This module is the single shared parser and cross-engine refusal owner for API validation,
//! `ImageUpscaleRequest::validate`, workflow-share reduction, and worker execution.

use serde_json::{Map, Value};

/// The `engine` id the upscale surfaces use for Kandinsky ImageSR 2.0.
pub const KANDINSKY_IMAGESR_ENGINE: &str = "kandinsky-imagesr";

/// The catalog entry (and registered transform id) Kandinsky ImageSR 2.0 installs and runs from.
pub const KANDINSKY_IMAGESR_MODEL_ID: &str = "kandinsky_imagesr_2";

/// Default calibrated creativity preset (`0..=8`).
pub const DEFAULT_CREATIVITY: u8 = 4;

/// Maximum calibrated creativity preset (`0..=8`).
pub const MAX_CREATIVITY: u8 = 8;

/// Maximum product tile overlap fraction (`[0.0, 0.5]`, default `0.25`).
///
/// Bounding overlap at `0.5` prevents quadratic tile-count blow-ups (where `overlap -> 1.0`
/// collapses stride to `1 px` and multiplies tiles by ~250,000x).
pub const MAX_OVERLAP: f64 = 0.5;

/// Fixed high-resolution tile size baked into `kandinskylab/Kandinsky-ImageSR-2.0` (`128 * 8`).
pub const REQUIRED_TILE_SIZE: u32 = 1024;

/// Tolerance used to match a requested flow timestep against [`BAKED_TIMESTEPS`].
pub const TIMESTEP_MATCH_TOLERANCE: f32 = 1e-6;

/// Exact 26 flow timesteps baked into `kandinskylab/Kandinsky-ImageSR-2.0`
/// (verified by worker test against `gen_core_kandinsky_imagesr::BAKED_TIMESTEPS`).
pub const BAKED_TIMESTEPS: [f32; 26] = [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18,
    0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
];

/// Payload keys honoured only by the Kandinsky ImageSR engine. Any other engine refuses them by
/// name rather than silently ignoring them.
pub const KANDINSKY_ONLY_KEYS: [&str; 5] = [
    "creativity",
    "oneStepT",
    "overlap",
    "tileBatchSize",
    "tileSize",
];

/// Is this (raw, un-normalized) engine string the Kandinsky ImageSR 2.0 engine?
pub fn is_kandinsky_imagesr_engine(engine: &str) -> bool {
    engine.trim().eq_ignore_ascii_case(KANDINSKY_IMAGESR_ENGINE)
}

/// Whether `t` is finite and matches one of the 26 baked timesteps within
/// [`TIMESTEP_MATCH_TOLERANCE`].
pub fn is_baked_timestep(t: f32) -> bool {
    t.is_finite()
        && BAKED_TIMESTEPS
            .iter()
            .any(|&baked| (t - baked).abs() <= TIMESTEP_MATCH_TOLERANCE)
}

/// Parsed Kandinsky ImageSR 2.0 controls of one request.
///
/// Absent fields defer to the checkpoint's declared defaults (`creativity = 4`,
/// `overlap = 0.25`, `tile_batch_size = 1`, `tile_size = 1024`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KandinskyImageSrParams {
    pub creativity: Option<u8>,
    pub one_step_t: Option<f32>,
    pub overlap: Option<f32>,
    pub tile_batch_size: Option<u32>,
    pub tile_size: Option<u32>,
}

/// Parse and validate Kandinsky ImageSR 2.0 controls from a payload object (a standalone
/// `image_upscale` payload or an Image Studio `upscale` block).
///
/// Every malformed or conflicting value produces a typed error naming the offending field.
pub fn parse_kandinsky_imagesr_params(
    object: &Map<String, Value>,
) -> Result<KandinskyImageSrParams, String> {
    let creativity = match object.get("creativity") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let raw = value
                .as_u64()
                .ok_or_else(|| format!("creativity must be an integer in 0..={MAX_CREATIVITY}"))?;
            if raw > u64::from(MAX_CREATIVITY) {
                return Err(format!(
                    "creativity must be an integer in 0..={MAX_CREATIVITY} (got {raw})"
                ));
            }
            Some(raw as u8)
        }
    };

    let one_step_t = match object.get("oneStepT") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let raw = value
                .as_f64()
                .ok_or_else(|| "oneStepT must be a finite number in (0, 1)".to_owned())?;
            if !(raw.is_finite() && raw > 0.0 && raw < 1.0) {
                return Err(format!(
                    "oneStepT must be a finite number in (0, 1) (got {raw})"
                ));
            }
            let t = raw as f32;
            if !is_baked_timestep(t) {
                return Err(format!(
                    "oneStepT ({raw}) is not one of Kandinsky ImageSR 2.0's baked timesteps"
                ));
            }
            Some(t)
        }
    };

    if creativity.is_some() && one_step_t.is_some() {
        return Err("creativity and oneStepT are mutually exclusive".to_owned());
    }

    let overlap = match object.get("overlap") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let raw = value
                .as_f64()
                .ok_or_else(|| format!("overlap must be a finite number in [0, {MAX_OVERLAP}]"))?;
            if !(raw.is_finite() && (0.0..=MAX_OVERLAP).contains(&raw)) {
                return Err(format!(
                    "overlap must be a finite number in [0, {MAX_OVERLAP}] (got {raw})"
                ));
            }
            Some(raw as f32)
        }
    };

    let tile_batch_size = match object.get("tileBatchSize") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let raw = value
                .as_u64()
                .ok_or_else(|| "tileBatchSize must be an integer >= 1".to_owned())?;
            let batch = u32::try_from(raw)
                .ok()
                .filter(|&v| v >= 1)
                .ok_or_else(|| format!("tileBatchSize must be an integer >= 1 (got {raw})"))?;
            Some(batch)
        }
    };

    let tile_size = match object.get("tileSize") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let raw = value.as_u64().ok_or_else(|| {
                format!(
                    "tileSize must be the integer {REQUIRED_TILE_SIZE} for Kandinsky ImageSR 2.0"
                )
            })?;
            if raw != u64::from(REQUIRED_TILE_SIZE) {
                return Err(format!(
                    "tileSize must be {REQUIRED_TILE_SIZE} for Kandinsky ImageSR 2.0 (got {raw})"
                ));
            }
            Some(REQUIRED_TILE_SIZE)
        }
    };

    Ok(KandinskyImageSrParams {
        creativity,
        one_step_t,
        overlap,
        tile_batch_size,
        tile_size,
    })
}

/// Refuse Kandinsky-only keys on a payload for any other engine so controls are never silently
/// ignored.
pub fn reject_kandinsky_only_keys(object: &Map<String, Value>, engine: &str) -> Result<(), String> {
    if is_kandinsky_imagesr_engine(engine) {
        return Ok(());
    }
    match KANDINSKY_ONLY_KEYS
        .iter()
        .find(|key| object.get(**key).is_some_and(|value| !value.is_null()))
    {
        Some(key) => Err(format!(
            "{key} is a control of the Kandinsky ImageSR engine only; the {engine} upscaler does \
             not honour it"
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap()
    }

    #[test]
    fn defaults_are_absent_until_resolved() {
        let params = parse_kandinsky_imagesr_params(&obj(json!({}))).unwrap();
        assert_eq!(params, KandinskyImageSrParams::default());
    }

    #[test]
    fn parses_creativity_and_raw_controls() {
        let with_creativity = parse_kandinsky_imagesr_params(&obj(json!({
            "creativity": 6,
            "overlap": 0.5,
            "tileBatchSize": 2,
            "tileSize": 1024,
        })))
        .unwrap();
        assert_eq!(with_creativity.creativity, Some(6));
        assert_eq!(with_creativity.one_step_t, None);
        assert_eq!(with_creativity.overlap, Some(0.5));
        assert_eq!(with_creativity.tile_batch_size, Some(2));
        assert_eq!(with_creativity.tile_size, Some(1024));

        let with_raw_t = parse_kandinsky_imagesr_params(&obj(json!({
            "oneStepT": 0.15,
            "overlap": 0.0,
            "tileBatchSize": 1,
        })))
        .unwrap();
        assert_eq!(with_raw_t.creativity, None);
        assert_eq!(with_raw_t.one_step_t, Some(0.15));
        assert_eq!(with_raw_t.overlap, Some(0.0));
        assert_eq!(with_raw_t.tile_batch_size, Some(1));
        assert_eq!(with_raw_t.tile_size, None);
    }

    #[test]
    fn refuses_malformed_or_conflicting_controls() {
        for (payload, field) in [
            (json!({ "creativity": 9 }), "creativity"),
            (json!({ "creativity": -1 }), "creativity"),
            (json!({ "creativity": 4.5 }), "creativity"),
            (json!({ "creativity": "4" }), "creativity"),
            (json!({ "oneStepT": 0.0 }), "oneStepT"),
            (json!({ "oneStepT": 1.0 }), "oneStepT"),
            (json!({ "oneStepT": 0.1234 }), "oneStepT"),
            (json!({ "oneStepT": "0.15" }), "oneStepT"),
            (
                json!({ "creativity": 4, "oneStepT": 0.15 }),
                "mutually exclusive",
            ),
            (json!({ "overlap": -0.1 }), "overlap"),
            (json!({ "overlap": 0.51 }), "overlap"),
            (json!({ "overlap": 0.99 }), "overlap"),
            (json!({ "overlap": 1.0 }), "overlap"),
            (json!({ "overlap": "0.25" }), "overlap"),
            (json!({ "tileBatchSize": 0 }), "tileBatchSize"),
            (json!({ "tileBatchSize": -2 }), "tileBatchSize"),
            (json!({ "tileBatchSize": 1.5 }), "tileBatchSize"),
            (json!({ "tileSize": 512 }), "tileSize"),
            (json!({ "tileSize": 0 }), "tileSize"),
            (json!({ "tileSize": 2048 }), "tileSize"),
            (json!({ "tileSize": "1024" }), "tileSize"),
            (json!({ "tileSize": 1024.5 }), "tileSize"),
        ] {
            let err = parse_kandinsky_imagesr_params(&obj(payload.clone())).unwrap_err();
            assert!(err.contains(field), "{payload}: {err}");
        }
    }

    #[test]
    fn other_engines_refuse_kandinsky_only_keys() {
        for key in KANDINSKY_ONLY_KEYS {
            let payload = obj(json!({ key: 1 }));
            assert!(reject_kandinsky_only_keys(&payload, "kandinsky-imagesr").is_ok());
            for engine in ["real-esrgan", "seedvr2", "iris"] {
                let err = reject_kandinsky_only_keys(&payload, engine).unwrap_err();
                assert!(
                    err.contains(key) && err.contains(engine),
                    "{engine}/{key}: {err}"
                );
            }
        }
        // Explicit null is treated as absent.
        assert!(reject_kandinsky_only_keys(&obj(json!({ "creativity": null })), "seedvr2").is_ok());
    }

    #[test]
    fn engine_matching() {
        for engine in [
            "kandinsky-imagesr",
            "KANDINSKY-IMAGESR",
            " kandinsky-imagesr ",
        ] {
            assert!(is_kandinsky_imagesr_engine(engine), "{engine}");
        }
        assert!(!is_kandinsky_imagesr_engine("kandinsky_imagesr_2"));
        assert!(!is_kandinsky_imagesr_engine("real-esrgan"));
        assert!(!is_kandinsky_imagesr_engine("seedvr2"));
        assert!(!is_kandinsky_imagesr_engine("iris"));
    }
}
