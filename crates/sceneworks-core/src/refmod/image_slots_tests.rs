//! SW-7367: the geometry-only H3-Image slot rule against the engine's, which reads loaded latents.

use super::*;
use crate::refmod::compose::{request_composition, resolve_ref_mods};
use crate::refmod::{RefModRequest, RefModSelection};
use gen_core::refmod::{RefModLatentTensor, RefModSourceDtype};
use gen_core::{Conditioning, Image};
use serde_json::{json, Value};

const MODEL: &str = "minimax_h3_image";
const CAP: usize = gen_core::h3_image::MAX_REFERENCES;

fn selections(value: &Value) -> Vec<RefModSelection> {
    serde_json::from_value(value.clone()).unwrap()
}

/// This module's answer for `selections` over `geometries`, RefMod `i` named `Ref {i}`.
fn ours(
    selections: &[RefModSelection],
    geometries: &[RefModGeometry],
    composition: &Value,
    native: usize,
) -> Result<Vec<usize>, String> {
    let resolved = resolve_ref_mods(selections, geometries, composition.as_object())?;
    let labels: Vec<String> = (0..geometries.len())
        .map(|i| format!("“Ref {i}”"))
        .collect();
    image_ref_mod_slots(MODEL, &resolved, geometries, &labels, native, CAP)
        .map(|slots| slots.per_ref_mod)
}

/// The engine's answer for the same request, from latents of the same shape.
fn engines(
    selections: &[RefModSelection],
    geometries: &[RefModGeometry],
    composition: &Value,
    native: usize,
) -> Result<Vec<usize>, String> {
    let mut conditioning = Vec::new();
    if native > 0 {
        conditioning.push(Conditioning::MultiReference {
            images: vec![
                Image {
                    width: 64,
                    height: 64,
                    pixels: vec![0; 64 * 64 * 3],
                };
                native
            ],
        });
    }
    for (index, (selection, g)) in selections.iter().zip(geometries).enumerate() {
        conditioning.push(Conditioning::RefModLatent {
            latent: RefModLatentTensor::new(
                [24, g.frames, g.height, g.width],
                vec![0.5; 24 * g.frames * g.height * g.width],
                RefModSourceDtype::F16,
            )
            .unwrap(),
            strength: selection.strength as f32,
            options: crate::refmod::compose::entry_options(index, selection)?,
        });
    }
    let composition = request_composition(composition.as_object())?;
    let slots = gen_core_h3::h3_image_refmod::image_slots(&conditioning, composition.as_ref())
        .map_err(|error| error.to_string())?;
    let mut per_ref_mod = vec![0; selections.len()];
    for slot in slots.refmods() {
        per_ref_mod[slot.refmod] += 1;
    }
    Ok(per_ref_mod)
}

fn agree(
    name: &str,
    ref_mods: &Value,
    geometries: &[RefModGeometry],
    composition: &Value,
    native: usize,
) -> Result<Vec<usize>, String> {
    let selections = selections(ref_mods);
    let ours = ours(&selections, geometries, composition, native);
    let engines = engines(&selections, geometries, composition, native);
    assert_eq!(
        ours.is_ok(),
        engines.is_ok(),
        "{name}: {ours:?} / {engines:?}"
    );
    if let (Ok(ours), Ok(engines)) = (&ours, &engines) {
        assert_eq!(ours, engines, "{name}");
    }
    ours
}

/// Every case of the shared composition table that resolves packs the same H3-Image slots here and
/// in the engine (copies, axes, scrambles, retention, per-frame curves, step curves).
#[test]
fn the_shared_composition_table_packs_the_engines_slots() {
    let table: Value = serde_json::from_str(include_str!(
        "../../../sceneworks-options/tests/fixtures/ref_mod_composition_cases.json"
    ))
    .unwrap();
    let mut packed = 0;
    for case in table["cases"].as_array().unwrap() {
        if case["expect"]["ok"] != json!(true) {
            continue;
        }
        let geometries: Vec<RefModGeometry> = selections(&case["refModIds"])
            .iter()
            .map(|selection| {
                let shape = &table["geometries"][&selection.id];
                let axis = |i: usize| shape[i].as_u64().unwrap() as usize;
                RefModGeometry {
                    frames: axis(0),
                    height: axis(1),
                    width: axis(2),
                }
            })
            .collect();
        let slots = agree(
            case["name"].as_str().unwrap(),
            &case["refModIds"],
            &geometries,
            &case
                .get("refModComposition")
                .cloned()
                .unwrap_or(Value::Null),
            2,
        );
        packed += usize::from(slots.is_ok_and(|slots| slots.iter().sum::<usize>() > 0));
    }
    assert!(packed >= 5, "only {packed} cases packed a slot");
}

/// The rules the shared table does not reach: zero strength takes no slot, a frame curve that is
/// zero everywhere removes even a one-frame RefMod, and the cap counts native references.
#[test]
fn slots_count_frames_and_copies_after_the_native_references() {
    let frames = |frames: &[usize]| -> Vec<RefModGeometry> {
        frames
            .iter()
            .map(|&frames| RefModGeometry {
                frames,
                height: 4,
                width: 4,
            })
            .collect()
    };
    let zero_curve = json!({"frameCurve": {"type": "perFrame", "values": [0.0]}});
    for (name, ref_mods, t, native, want) in [
        (
            "a video RefMod, an image RefMod with copies and an off RefMod",
            json!([{"id": "refmod_a"}, {"id": "refmod_b", "options": {"copies": 3}},
                   {"id": "refmod_c", "strength": 0}]),
            vec![7, 1, 9],
            6,
            Some(vec![7, 3, 0]),
        ),
        (
            "a zero curve on one frame",
            json!([{"id": "refmod_a", "options": zero_curve}, {"id": "refmod_b"}]),
            vec![1, 2],
            0,
            Some(vec![0, 2]),
        ),
        (
            "no native reference, full",
            json!([{"id": "refmod_a"}]),
            vec![16],
            0,
            Some(vec![16]),
        ),
        (
            "one frame too many",
            json!([{"id": "refmod_a"}]),
            vec![17],
            0,
            None,
        ),
        (
            "the natives leave too few",
            json!([{"id": "refmod_a"}]),
            vec![5],
            12,
            None,
        ),
    ] {
        assert_eq!(
            agree(name, &ref_mods, &frames(&t), &Value::Null, native).ok(),
            want,
            "{name}"
        );
    }
}

/// The overflow names the RefMod the user knows, the slots it needs and the slots already taken.
#[test]
fn the_overflow_names_the_ref_mod_and_the_slots() {
    let geometry = |frames| RefModGeometry {
        frames,
        height: 4,
        width: 4,
    };
    let error = ours(
        &selections(&json!([{"id": "refmod_a"}, {"id": "refmod_b", "options": {"copies": 2}}])),
        &[geometry(5), geometry(4)],
        &Value::Null,
        4,
    )
    .unwrap_err();
    // 4 native + 5 + 4 = 13; the second copy of `Ref 1` goes over.
    for part in [
        "“Ref 1”",
        "needs 4 of",
        "16 reference slots",
        "13 are already taken",
        "4 by reference images",
        "9 by RefMods",
    ] {
        assert!(error.contains(part), "{part}: {error}");
    }
}

/// A denoising-step curve is refused with or without RefMods; a flat one is no curve. The refusal
/// and every other artifact-free rule are one function.
#[test]
fn a_step_curve_is_refused_and_a_flat_one_is_not() {
    let entry = json!({"id": MODEL, "limits": {"maxRefMods": 16, "maxReferenceAssets": 16}});
    let other = json!({"id": "flux_dev"});
    let error = |model: &str, entry: &Value, ref_mods: Value, composition: Value| {
        image_ref_mod_request_error(RefModRequest {
            model,
            model_manifest_entry: entry.as_object().unwrap(),
            selections: &selections(&ref_mods),
            selections_error: None,
            composition: composition.as_object(),
        })
    };
    let fade =
        json!({"stepCurve": {"direction": "concept_at_start", "shape": "linear", "value": 0.5}});
    let one = json!([{"id": "refmod_a"}]);
    let curve = error(MODEL, &entry, json!([]), fade.clone());
    let curve = curve.expect("a step curve is refused");
    assert!(
        curve.contains("stepCurve") && curve.contains(MODEL),
        "{curve}"
    );
    assert_eq!(error(MODEL, &entry, one.clone(), fade), Some(curve));
    let flat = json!({"stepCurve": {"direction": "constant", "shape": "linear", "value": 1.0},
                      "retention": 0.4});
    assert_eq!(error(MODEL, &entry, one.clone(), flat), None);
    assert!(error("flux_dev", &other, one, Value::Null)
        .unwrap()
        .contains("flux_dev takes no RefMods"));
    assert!(
        error("flux_dev", &other, json!([]), json!({"retention": 0.4}))
            .unwrap()
            .contains("no RefMod composition")
    );
    assert_eq!(error("flux_dev", &other, json!([]), Value::Null), None);
}
