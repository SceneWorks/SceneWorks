//! MiniMax-H3 RefMod selections on a video (SW-F281, SW-6056) or H3-Image (SW-F389, SW-7367)
//! request.
//!
//! A request names saved RefMods as `refModIds: [{ id, strength, options?,
//! artifactSha256?, name?, latentSha256? }]`
//! and may carry a request-level `refModComposition` (SW-6059). The list is pure request data: the
//! API resolves each id against the RefMod catalog, validates the file, pins its `artifactSha256`
//! and resolves the composition through the engine before execution, and the worker maps each
//! selection to engine conditioning. This module owns the request-side rules every layer shares —
//! the wire shape, the strength range, the per-model admission (`limits.maxRefMods`) and which
//! rows contribute at all.
//!
//! # Composition is typed by the engine, not here
//!
//! `options` (`{ copies?, axis?: { axis, side }, frameCurve? }`) and `refModComposition`
//! (`{ retention?, axes?, scrambleSeed?, stepCurve? }`) are the engine's own serde types
//! (`gen_core::refmod::RefModEntryOptions` / `RefModComposition`). This crate is engine-free
//! (it also builds the browser validator), so it carries them as JSON objects and checks only that
//! they are objects; `sceneworks_core::refmod::compose` parses them into the engine types and runs
//! the engine resolver for every typed rule, so no layer re-implements the composition math.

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

/// One selected RefMod: a catalog id, a strength in `0..=1` (0 removes its contribution), the
/// per-RefMod composition options and the artifact identity the API resolved it to.
///
/// `artifactSha256` (SW-6058/SW-6059) is SERVER-PINNED: the API resolves the selection against the
/// job's project and the global catalog, verifies the artifact (installed, unchanged, engine-valid)
/// and records the verified digest here, so the worker reads exactly that file and never the
/// catalog. A pin the request already carries (a saved, retried or replayed request) must match the
/// verified digest or the request is refused, so a replay renders the artifact it named or nothing.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModSelection {
    pub id: String,
    #[serde(default = "default_strength")]
    pub strength: f64,
    /// Per-RefMod composition options (SW-6059): the engine's `RefModEntryOptions` wire object
    /// `{ copies?, axis?: { axis, side }, frameCurve? }`, NESTED here (never flattened into the
    /// selection). `None` is the identity row: one copy, no axis, a flat frame curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<JsonObject>,
    /// The verified SHA-256 of the RefMod file (see the type docs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_sha256: Option<String>,
    /// The RefMod's name when the request was accepted, recorded by the API beside the digest
    /// (SW-7369). A label only, never a lookup key: it is how a replay names a RefMod that has
    /// since been removed from the catalog.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The digest of the RefMod's latent, recorded by the API beside the file digest (SW-7369).
    /// Exporting and importing rewrite the file but not the latent, so a shared recipe finds its
    /// RefMod on another install by this. The API replaces whatever a request carries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_sha256: Option<String>,
}

impl RefModSelection {
    /// A selection with only an id and a strength (identity options, no pinned artifact).
    pub fn new(id: impl Into<String>, strength: f64) -> Self {
        Self {
            id: id.into(),
            strength,
            options: None,
            artifact_sha256: None,
            name: None,
            latent_sha256: None,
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

/// The request-level composition key on a video or image payload (SW-6059).
pub const REF_MOD_COMPOSITION_FIELD: &str = "refModComposition";

/// The portable shape rule for an authored `refModComposition`: absent, `null` or a JSON object.
/// Its fields are typed by the engine (`sceneworks_core::refmod::compose`).
pub fn raw_ref_mod_composition_error(value: &Value) -> Option<String> {
    (!matches!(value, Value::Null | Value::Object(_))).then(|| {
        "refModComposition must be an object { retention?, axes?, scrambleSeed?, stepCurve? }"
            .to_owned()
    })
}

/// Upstream's master-retention presets (`fully_preserved` … `weak_reference`), accepted by name on
/// read exactly as the engine's `RefModComposition` accepts them. Mirrors
/// `gen_core::refmod::RETENTION_PRESETS`; `sceneworks-core` pins the two tables equal.
pub const RETENTION_PRESETS: [(&str, f32); 4] = [
    ("fully_preserved", 1.0),
    ("partially_preserved", 0.7),
    ("attribute_transfer", 0.4),
    ("weak_reference", 0.15),
];

/// The engine's axis dead zone (`gen_core::refmod::REFMOD_AXIS_DEAD_ZONE`): `|value| < 1e-6`
/// selects neither side.
pub const REF_MOD_AXIS_DEAD_ZONE: f32 = 1e-6;

fn composition_object(composition: Option<&Value>) -> Option<&JsonObject> {
    composition.and_then(Value::as_object)
}

/// The composition's master retention as the engine reads it (a number or a preset name; absent →
/// 1). An unreadable value reads as 1: the typed validation refuses that request before it runs.
fn composition_retention(composition: Option<&Value>) -> f32 {
    match composition_object(composition).and_then(|c| c.get("retention")) {
        Some(Value::Number(number)) => number.as_f64().map_or(1.0, |v| v as f32),
        Some(Value::String(name)) => RETENTION_PRESETS
            .iter()
            .find(|(preset, _)| preset == name)
            .map_or(1.0, |&(_, value)| value),
        _ => 1.0,
    }
}

/// The value of axis `id` in the composition, when it defines one.
fn composition_axis_value(composition: Option<&Value>, id: &str) -> Option<f32> {
    composition_object(composition)?
        .get("axes")?
        .as_array()?
        .iter()
        .find(|axis| axis.get("id").and_then(Value::as_str) == Some(id))?
        .get("value")?
        .as_f64()
        .map(|v| v as f32)
}

/// Whether one selection injects at least one block under the request's composition — the
/// engine resolver's row rule (`gen_core::refmod::resolve_composition` steps 1 and 3): strength
/// above zero, the axis side its axis value selects (magnitude multiplied in), and a non-zero
/// master retention. Scrambling never empties a non-empty set (it keeps at least one entry), so
/// "does any row contribute" is exact without it. `sceneworks-core` pins this against the engine
/// resolver over the shared fixture table.
pub fn ref_mod_row_contributes(selection: &RefModSelection, composition: Option<&Value>) -> bool {
    if !ref_mod_contributes(selection.strength) {
        return false;
    }
    let mut row = f64::from(selection.strength as f32);
    let membership = selection
        .options
        .as_ref()
        .and_then(|options| options.get("axis"))
        .and_then(Value::as_object);
    if let Some(membership) = membership {
        let (Some(axis), Some(side)) = (
            membership.get("axis").and_then(Value::as_str),
            membership.get("side").and_then(Value::as_str),
        ) else {
            return false;
        };
        let Some(value) = composition_axis_value(composition, axis) else {
            return false;
        };
        let selected = if value.abs() < REF_MOD_AXIS_DEAD_ZONE {
            None
        } else if value > 0.0 {
            Some("b")
        } else {
            Some("a")
        };
        if selected != Some(side) {
            return false;
        }
        row *= f64::from(value.abs()).min(1.0);
    }
    row > 0.0 && (row * f64::from(composition_retention(composition))).clamp(0.0, 1.0) > 0.0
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

/// How many selections contribute under the request's composition ([`ref_mod_row_contributes`]) —
/// the count every layer hands the shared reference-set verdict
/// (`classify_reference_set_with_ref_mods`). Only zero versus non-zero is load-bearing there.
pub fn contributing_ref_mod_count(
    selections: &[RefModSelection],
    composition: Option<&Value>,
) -> usize {
    selections
        .iter()
        .filter(|selection| ref_mod_row_contributes(selection, composition))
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
                    "refModIds[{index}] must be an object {{ id: string, strength?: number, \
                     options?: object, artifactSha256?: string }}"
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

/// The models that take RefMods, for the refusals on a model that takes none.
const REF_MOD_MODELS: &str = "choose a model that takes them: MiniMax-H3 (minimax_h3) or \
                              MiniMax-H3 References (minimax_h3_ref) for video, MiniMax-H3-Image \
                              (minimax_h3_image) for images";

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
                 or {REF_MOD_MODELS}."
            )
        } else {
            format!(
                "{model} takes up to {cap} RefMods, but this request supplies {count}. Reduce \
                 refModIds to {cap} or fewer."
            )
        }
    })
}

/// The refusal for a `refModComposition` on a model that takes no RefMods (`limits.maxRefMods`
/// undeclared or 0), or `None` to admit. Composition only exists on the H3 entries; anywhere
/// else it would be accepted and silently dropped.
pub fn ref_mod_composition_limit_error(
    model: &str,
    composition: Option<&Value>,
    model_manifest_entry: &JsonObject,
) -> Option<String> {
    let present = composition.is_some_and(|value| !value.is_null());
    (present && max_ref_mods(model_manifest_entry) == 0).then(|| {
        format!(
            "{model} takes no RefMods, so it has no RefMod composition. Remove refModComposition, \
             or {REF_MOD_MODELS}."
        )
    })
}

/// Both per-model refusals of a payload's typed RefMod fields, with the field each belongs to: the
/// one admission submission, replay, MCP and the workers run for every video and image model.
pub fn ref_mod_admission_error(
    model: &str,
    count: usize,
    composition: Option<&Value>,
    model_manifest_entry: &JsonObject,
) -> Option<(&'static str, String)> {
    ref_mod_limit_error(model, count, model_manifest_entry)
        .map(|message| ("refModIds", message))
        .or_else(|| {
            ref_mod_composition_limit_error(model, composition, model_manifest_entry)
                .map(|message| (REF_MOD_COMPOSITION_FIELD, message))
        })
}

/// The typed shape rule both `validate_video_job` and `validate_image_job` run over a request's
/// RefMod fields, before the model is known.
pub fn ref_mod_shape_error(
    selections: &[RefModSelection],
    composition: Option<&Value>,
) -> Option<(&'static str, String)> {
    ref_mod_selections_error(selections)
        .map(|message| ("refModIds", message))
        .or_else(|| {
            composition
                .and_then(raw_ref_mod_composition_error)
                .map(|message| (REF_MOD_COMPOSITION_FIELD, message))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn selection(id: &str, strength: f64) -> RefModSelection {
        RefModSelection::new(id, strength)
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
            contributing_ref_mod_count(
                &[
                    selection("refmod_a", 0.0),
                    selection("refmod_b", 0.5),
                    selection("refmod_c", 0.0),
                ],
                None
            ),
            1
        );
    }

    #[test]
    fn options_and_artifact_pins_are_carried_and_checked() {
        let parsed: RefModSelection = serde_json::from_value(json!({
            "id": "refmod_a",
            "strength": 0.5,
            "options": {"copies": 2, "axis": {"axis": "mood", "side": "a"}},
            "artifactSha256": "ab".repeat(32),
        }))
        .unwrap();
        assert_eq!(parsed.options.as_ref().unwrap()["copies"], json!(2));
        assert_eq!(
            ref_mod_selections_error(std::slice::from_ref(&parsed)),
            None
        );
        // Round trip keeps the nested options and the pin; an identity selection stays bare.
        let back = serde_json::to_value(&parsed).unwrap();
        assert_eq!(back["options"]["axis"]["side"], json!("a"));
        assert_eq!(
            serde_json::to_value(selection("refmod_b", 1.0)).unwrap(),
            json!({"id": "refmod_b", "strength": 1.0})
        );
        let mut bad = parsed.clone();
        bad.artifact_sha256 = Some("ABC".to_owned());
        assert!(ref_mod_selections_error(&[bad])
            .unwrap()
            .contains("artifactSha256"));
        // A flattened option is an unknown selection field, never silently dropped.
        assert!(raw_ref_mod_ids_error(&json!([{"id": "refmod_a", "copies": 2}])).is_some());
        assert!(raw_ref_mod_ids_error(&json!([{"id": "refmod_a", "options": 2}])).is_some());
        assert_eq!(
            raw_ref_mod_composition_error(&json!({"retention": 0.5})),
            None
        );
        assert_eq!(raw_ref_mod_composition_error(&Value::Null), None);
        assert!(raw_ref_mod_composition_error(&json!([1])).is_some());
    }

    #[test]
    fn composition_decides_which_rows_contribute() {
        let on_axis = |side: &str, strength: f64| {
            let mut s = selection("refmod_a", strength);
            s.options = json!({"axis": {"axis": "mood", "side": side}})
                .as_object()
                .cloned();
            s
        };
        let axis = |value: f64| json!({"axes": [{"id": "mood", "value": value}]});
        assert!(ref_mod_row_contributes(
            &on_axis("b", 1.0),
            Some(&axis(0.5))
        ));
        assert!(!ref_mod_row_contributes(
            &on_axis("a", 1.0),
            Some(&axis(0.5))
        ));
        assert!(ref_mod_row_contributes(
            &on_axis("a", 1.0),
            Some(&axis(-0.5))
        ));
        assert!(!ref_mod_row_contributes(
            &on_axis("a", 1.0),
            Some(&axis(0.0))
        ));
        assert!(!ref_mod_row_contributes(
            &on_axis("b", 1.0),
            Some(&axis(1e-7))
        ));
        // An axis the composition does not define is refused by the typed check; never a row.
        assert!(!ref_mod_row_contributes(&on_axis("b", 1.0), None));
        let plain = selection("refmod_b", 0.5);
        assert!(ref_mod_row_contributes(&plain, None));
        assert!(!ref_mod_row_contributes(
            &plain,
            Some(&json!({"retention": 0}))
        ));
        assert!(ref_mod_row_contributes(
            &plain,
            Some(&json!({"retention": "weak_reference"}))
        ));
        assert_eq!(
            contributing_ref_mod_count(
                &[on_axis("a", 1.0), on_axis("b", 1.0), plain],
                Some(&axis(-1.0))
            ),
            2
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
        let composition = json!({"retention": 0.5});
        assert!(
            ref_mod_composition_limit_error("wan_2_2", Some(&composition), &none)
                .unwrap()
                .contains("no RefMod composition")
        );
        assert_eq!(
            ref_mod_composition_limit_error("wan_2_2", Some(&Value::Null), &none),
            None
        );
        assert_eq!(
            ref_mod_composition_limit_error("minimax_h3_ref", Some(&composition), ref2va),
            None
        );
    }
}
