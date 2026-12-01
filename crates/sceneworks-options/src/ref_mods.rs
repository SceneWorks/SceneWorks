//! MiniMax-H3 RefMod selections on a video request (SW-F281, SW-6056).
//!
//! A video request names saved RefMods as `refModIds: [{ id, strength }]`. The list is pure
//! request data: the API resolves each id against the RefMod catalog and validates the file
//! before execution, and the worker maps each selection to engine conditioning. This module owns
//! the request-side rules every layer shares — the wire shape, the strength range and the
//! per-model admission (`limits.maxRefMods`).

use crate::contracts::JsonObject;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Payload-sanity ceiling on RefMods per request, checked before the model is known so an absurd
/// list is refused before any catalog lookup. It is NOT the admission cap: that is each model's
/// declared `limits.maxRefMods` ([`ref_mod_limit_error`]), so a model may declare any count up to
/// this bound without a code change.
pub const MAX_VIDEO_REF_MODS: usize = 64;
/// Strength applied when a selection omits it.
pub const DEFAULT_REF_MOD_STRENGTH: f64 = 1.0;
/// The RefMod cap a model gets when it declares no `limits.maxRefMods`: zero, so the field is
/// inert for every family that cannot consume a RefMod rather than accepted-and-dropped.
pub const DEFAULT_MAX_REF_MODS: usize = 0;

fn default_strength() -> f64 {
    DEFAULT_REF_MOD_STRENGTH
}

/// One selected RefMod: a catalog id and a strength in `0..=1` (0 removes its contribution).
///
/// `artifactSha256` (SW-6058/SW-6059) is SERVER-PINNED: the API resolves the selection against the
/// job's project and the global catalog, verifies the artifact (installed, unchanged, engine-valid)
/// and records the verified digest here, so the worker reads exactly that file and never the
/// catalog. A client-supplied value is replaced at submission.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModSelection {
    pub id: String,
    #[serde(default = "default_strength")]
    pub strength: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_sha256: Option<String>,
}

impl RefModSelection {
    pub fn new(id: impl Into<String>, strength: f64) -> Self {
        Self {
            id: id.into(),
            strength,
            artifact_sha256: None,
        }
    }
}

/// Whether `value` is a SHA-256 digest as the API pins it (64 lowercase or uppercase hex digits).
pub fn is_artifact_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// The shared rule for a typed selection list: non-blank, untrimmed-free, unique ids; finite
/// strengths in `0..=1`; at most [`MAX_VIDEO_REF_MODS`] entries.
pub fn ref_mod_selections_error(selections: &[RefModSelection]) -> Option<String> {
    if selections.len() > MAX_VIDEO_REF_MODS {
        return Some(format!(
            "refModIds must contain at most {MAX_VIDEO_REF_MODS} RefMods"
        ));
    }
    for (index, selection) in selections.iter().enumerate() {
        if let Some(message) = ref_mod_id_error(&selection.id) {
            return Some(message);
        }
        if selections[..index]
            .iter()
            .any(|earlier| earlier.id == selection.id)
        {
            return Some(format!(
                "refModIds lists RefMod '{}' more than once; select each RefMod once and set its \
                 strength",
                selection.id
            ));
        }
        if selection
            .artifact_sha256
            .as_deref()
            .is_some_and(|sha| !is_artifact_sha256(sha))
        {
            return Some(format!(
                "refModIds[{index}].artifactSha256 must be a 64-digit hex SHA-256 digest"
            ));
        }
        if !selection.strength.is_finite() || !(0.0..=1.0).contains(&selection.strength) {
            return Some(format!(
                "refModIds[{index}].strength must be between 0 and 1 (0 removes the RefMod's \
                 contribution), got {}",
                selection.strength
            ));
        }
    }
    None
}

fn ref_mod_id_error(id: &str) -> Option<String> {
    if id.trim().is_empty() {
        return Some("refModIds must not contain blank ids".to_owned());
    }
    if id != id.trim() {
        return Some("refModIds ids must not contain leading or trailing whitespace".to_owned());
    }
    None
}

/// Whether a selected RefMod contributes to a render. The engine carries strength as `f32` and drops
/// a block whose strength is `0` (inference `resolve_composition`), so a zero-strength selection is
/// no reference at all: it must not choose the reference partition, satisfy "at least one visual
/// reference", or pair with an audio reference.
pub fn ref_mod_contributes(strength: f64) -> bool {
    (strength as f32) > 0.0
}

/// How many selections contribute ([`ref_mod_contributes`]) — the count every layer hands the shared
/// reference-set verdict (`classify_reference_set_with_ref_mods`).
pub fn contributing_ref_mod_count(selections: &[RefModSelection]) -> usize {
    selections
        .iter()
        .filter(|selection| ref_mod_contributes(selection.strength))
        .count()
}

/// The same rule over an authored (untyped) `refModIds` value, for raw payload validation.
pub fn raw_ref_mod_ids_error(value: &Value) -> Option<String> {
    let Value::Array(entries) = value else {
        return Some("refModIds must be a list of { id, strength } objects".to_owned());
    };
    let mut selections = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        match serde_json::from_value::<RefModSelection>(entry.clone()) {
            Ok(selection) => selections.push(selection),
            Err(_) => {
                return Some(format!(
                    "refModIds[{index}] must be an object {{ id: string, strength?: number }}"
                ))
            }
        }
    }
    ref_mod_selections_error(&selections)
}

/// `limits.maxRefMods` for a resolved manifest entry ([`DEFAULT_MAX_REF_MODS`] when undeclared or
/// not a non-negative integer).
pub fn max_ref_mods(model_manifest_entry: &JsonObject) -> usize {
    model_manifest_entry
        .get("limits")
        .and_then(|limits| limits.get("maxRefMods"))
        .and_then(Value::as_u64)
        .and_then(|cap| usize::try_from(cap).ok())
        .unwrap_or(DEFAULT_MAX_REF_MODS)
}

/// The actionable refusal for a request carrying more RefMods than the model declares, or `None`
/// to admit. House message convention: name the model, what was asked, the cap and the lever.
pub fn ref_mod_limit_error(
    model: &str,
    count: usize,
    model_manifest_entry: &JsonObject,
) -> Option<String> {
    let cap = max_ref_mods(model_manifest_entry);
    (count > cap).then(|| {
        if cap == 0 {
            format!(
                "{model} takes no RefMods, but this request supplies {count}. Remove refModIds, \
                 or choose MiniMax-H3 (minimax_h3) or MiniMax-H3 References (minimax_h3_ref)."
            )
        } else {
            format!(
                "{model} takes up to {cap} RefMods, but this request supplies {count}. Reduce \
                 refModIds to {cap} or fewer."
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn selection(id: &str, strength: f64) -> RefModSelection {
        RefModSelection {
            artifact_sha256: None,
            id: id.to_owned(),
            strength,
        }
    }

    #[test]
    fn strength_defaults_to_one_and_unknown_fields_are_refused() {
        let parsed: RefModSelection = serde_json::from_value(json!({"id": "refmod_a"})).unwrap();
        assert_eq!(parsed.strength, 1.0);
        assert!(
            serde_json::from_value::<RefModSelection>(json!({"id": "a", "weight": 1})).is_err()
        );
    }

    #[test]
    fn selections_are_bounded_unique_and_in_range() {
        assert_eq!(
            ref_mod_selections_error(&[selection("refmod_a", 0.0)]),
            None
        );
        assert_eq!(
            ref_mod_selections_error(&[selection("refmod_a", 1.0)]),
            None
        );
        for (selections, expected) in [
            (vec![selection(" ", 1.0)], "blank ids"),
            (vec![selection(" refmod_a", 1.0)], "whitespace"),
            (vec![selection("refmod_a", 1.5)], "between 0 and 1"),
            (vec![selection("refmod_a", -0.1)], "between 0 and 1"),
            (vec![selection("refmod_a", f64::NAN)], "between 0 and 1"),
            (
                vec![selection("refmod_a", 1.0), selection("refmod_a", 0.5)],
                "more than once",
            ),
            (
                (0..=MAX_VIDEO_REF_MODS)
                    .map(|index| selection(&format!("refmod_{index}"), 1.0))
                    .collect(),
                "at most",
            ),
        ] {
            let message = ref_mod_selections_error(&selections).unwrap();
            assert!(message.contains(expected), "{message}");
        }
    }

    #[test]
    fn raw_values_get_the_same_rule() {
        assert_eq!(
            raw_ref_mod_ids_error(&json!([{"id": "refmod_a", "strength": 0.5}])),
            None
        );
        assert!(raw_ref_mod_ids_error(&json!("refmod_a")).is_some());
        assert!(raw_ref_mod_ids_error(&json!(["refmod_a"])).is_some());
        assert!(raw_ref_mod_ids_error(&json!([{"id": "refmod_a", "strength": "1"}])).is_some());
        assert!(
            raw_ref_mod_ids_error(&json!([{"id": "refmod_a", "strength": 2}]))
                .unwrap()
                .contains("between 0 and 1")
        );
    }

    #[test]
    fn only_selections_the_engine_keeps_count_as_references() {
        assert!(ref_mod_contributes(1.0));
        assert!(ref_mod_contributes(0.01));
        assert!(!ref_mod_contributes(0.0));
        // Below f32's smallest subnormal the engine sees 0.
        assert!(!ref_mod_contributes(1e-50));
        assert_eq!(
            contributing_ref_mod_count(&[
                selection("refmod_a", 0.0),
                selection("refmod_b", 0.5),
                selection("refmod_c", 0.0),
            ]),
            1
        );
    }

    /// The API/MCP shape gate agrees with the engine (SW-6060): a zero-strength RefMod is no
    /// reference, so beside audio it leaves an audio-only set (refused) — while alone it is a plain
    /// text render on the reference checkpoint, which the reference entry admits for zero-strength
    /// comparisons. Other reference-to-video models still need a visual reference.
    #[test]
    fn zero_strength_ref_mods_are_not_a_reference_set() {
        let shape = |model: &str, ref_mods: Value, audio: Value| {
            let payload = json!({
                "projectId": "p", "model": model, "mode": "reference_to_video",
                "prompt": "p", "refModIds": ref_mods, "referenceAudioAssetIds": audio,
            });
            crate::request_validation::validate_shape("video", payload.as_object().unwrap())
        };
        let zero = json!([{"id": "refmod_a", "strength": 0}]);
        let refusal = shape("minimax_h3_ref", zero.clone(), json!(["a1"])).unwrap_err();
        assert!(
            refusal
                .detail
                .contains("at least one reference image or video clip"),
            "{refusal:?}"
        );
        shape("minimax_h3_ref", zero.clone(), json!([]))
            .expect("text-only on the reference checkpoint is admitted");
        assert!(shape("bernini", zero, json!([])).is_err());
    }

    #[test]
    fn only_a_model_declaring_max_ref_mods_admits_them() {
        let none = JsonObject::new();
        let message = ref_mod_limit_error("wan_2_2", 1, &none).unwrap();
        assert!(message.contains("wan_2_2 takes no RefMods"), "{message}");
        assert!(message.contains("minimax_h3_ref"), "{message}");
        assert_eq!(ref_mod_limit_error("wan_2_2", 0, &none), None);
        let ref2va = json!({"limits": {"maxRefMods": 8}});
        let ref2va = ref2va.as_object().unwrap();
        assert_eq!(ref_mod_limit_error("minimax_h3_ref", 8, ref2va), None);
        assert!(ref_mod_limit_error("minimax_h3_ref", 9, ref2va)
            .unwrap()
            .contains("up to 8"));
    }
}
