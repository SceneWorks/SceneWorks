//! SW-7367, SW-7368: the H3-Image slots SceneWorks shows and refuses by, against the slots the engine
//! packs from loaded latents, and the composition preview built on them.

use super::*;
use crate::refmod::compose::{request_composition, resolve_ref_mods};
use crate::refmod::RefModSelection;
use gen_core::refmod::{RefModLatentTensor, RefModSourceDtype};
use gen_core::{Conditioning, Image};
use serde_json::{json, Value};

const MODEL: &str = "minimax_h3_image";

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
    image_ref_mod_slots(MODEL, selections, &resolved, geometries, &labels, native)
        .map(|slots| per_ref_mod(&slots, selections.len()))
}

fn per_ref_mod(slots: &H3ImageSlots, entries: usize) -> Vec<usize> {
    let mut per_ref_mod = vec![0; entries];
    for slot in slots.refmods() {
        per_ref_mod[slot.refmod] += 1;
    }
    per_ref_mod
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
    Ok(per_ref_mod(&slots, selections.len()))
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

/// The catalog's reference limit is the engine's, so the reference picker, submission's native limit
/// and the combined slot refusal count to the same number.
#[test]
fn the_catalog_declares_the_engines_reference_slots() {
    let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let entry = manifest["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == MODEL)
        .unwrap();
    assert_eq!(entry["limits"]["maxReferenceAssets"], json!(MAX_REFERENCES));
}

fn preview(
    ref_mods: &Value,
    frames: &[usize],
    composition: &Value,
    native: usize,
    scheduler: Option<&str>,
) -> Result<RefModCompositionPreview, String> {
    let selections = selections(ref_mods);
    let geometries: Vec<RefModGeometry> = frames
        .iter()
        .map(|&frames| RefModGeometry {
            frames,
            height: 4,
            width: 6,
        })
        .collect();
    let sources: Vec<RefModHintSource> = (0..frames.len())
        .map(|i| RefModHintSource {
            name: format!("Ref {i}"),
            concept_type: "character".to_owned(),
            description: format!("person {i}"),
        })
        .collect();
    let labels: Vec<String> = sources.iter().map(|s| format!("“{}”", s.name)).collect();
    preview_image_composition(ImageCompositionDraft {
        model: MODEL,
        selections: &selections,
        geometries: &geometries,
        sources: &sources,
        labels: &labels,
        composition: composition.as_object(),
        native,
        native_tokens: Some(1024 * native as u64),
        scheduler,
    })
}

/// The preview reports what the image packs: native slots, each RefMod's frames times copies at its
/// own grid, and nothing for a RefMod the engine removes (no slot, block, token or prompt hint).
#[test]
fn the_preview_reports_the_slots_tokens_and_rows_the_image_packs() {
    let preview = preview(
        &json!([
            {"id": "refmod_a", "options": {"copies": 2, "axis": {"axis": "mix", "side": "a"}}},
            {"id": "refmod_b", "options": {"axis": {"axis": "mix", "side": "b"}}},
            {"id": "refmod_c", "options": {"frameCurve": {"type": "perFrame", "values": [0.0]}}},
            {"id": "refmod_d", "options": {"frameCurve": {"type": "perFrame", "values": [0.0, 1.0]}}}
        ]),
        &[3, 5, 1, 2],
        &json!({"axes": [{"id": "mix", "value": -1.0}], "scrambleSeed": 7}),
        2,
        None,
    )
    .unwrap();
    let slots = preview.image_slots.as_ref().unwrap();
    // 2 native + 3 frames x 2 copies of A + 2 frames of D. Axis -1 turns B off.
    assert_eq!(
        (slots.total, slots.cap, slots.native),
        (10, MAX_REFERENCES, 2)
    );
    assert_eq!(slots.per_ref_mod, vec![6, 0, 0, 2]);
    assert_eq!(slots.step_mixes, None);
    // Each 4x6 latent frame is 2x3 rows.
    assert_eq!(preview.ref_mod_tokens, 8 * 6);
    assert_eq!(preview.total_tokens, 8 * 6 + 2048);
    let entries: std::collections::BTreeSet<usize> =
        preview.blocks.iter().map(|block| block.entry).collect();
    assert_eq!(entries, [0, 3].into());
    assert_eq!(preview.blocks.len(), 3);
    assert_eq!(
        preview
            .prompt_hint_rows
            .iter()
            .map(|r| r.entry)
            .collect::<Vec<_>>(),
        vec![0, 3]
    );
    assert!(!preview.prompt_hint.contains("person 2"));
}

/// The denoising-step curve gives one mix per step of the request's own schedule, with RefMods or
/// with native references alone, and nothing without a slot to re-mix.
#[test]
fn the_step_curve_previews_the_mix_of_every_denoising_step() {
    let fade = |direction: &str| json!({"stepCurve": {"direction": direction, "shape": "linear", "value": 1.0}});
    let one = json!([{"id": "refmod_a"}]);
    let mixes = |ref_mods: &Value, frames: &[usize], curve: &str, native, scheduler| {
        preview(ref_mods, frames, &fade(curve), native, scheduler)
            .unwrap()
            .image_slots
            .unwrap()
            .step_mixes
    };
    let steps = gen_core::h3_image::FIXED_STEPS as usize;
    let end = mixes(&one, &[1], "concept_at_end", 0, None).unwrap();
    let start = mixes(&one, &[1], "concept_at_start", 0, None).unwrap();
    assert_eq!(end.len(), steps);
    assert!(end.windows(2).all(|w| w[1] < w[0]), "{end:?}");
    assert!(start.windows(2).all(|w| w[1] > w[0]), "{start:?}");
    // The mixes are the ones the engine packs at each step's 1 - sigma.
    let schedule = SigmaSchedule::h3_image(Default::default()).unwrap();
    for (mix, t) in end.iter().zip(schedule.timesteps()) {
        assert!((mix - (1.0 - t)).abs() < 1e-5, "{mix} at {t}");
    }
    let native = mixes(&json!([]), &[], "concept_at_end", 2, None);
    assert_eq!(native.as_ref(), Some(&end), "native references alone");
    // The worker reads a blank name as absent and ignores surrounding spaces, so the preview does.
    for unset in ["default", "", "  ", " default "] {
        assert_eq!(
            mixes(&one, &[1], "concept_at_end", 0, Some(unset)),
            Some(end.clone()),
            "{unset:?}"
        );
    }
    let beta = mixes(&one, &[1], "concept_at_end", 0, Some("beta"));
    assert_ne!(beta, Some(end));
    assert_eq!(mixes(&one, &[1], "concept_at_end", 0, Some(" beta ")), beta);
    assert!(preview(&one, &[1], &fade("concept_at_end"), 0, Some("nope")).is_err());

    let none = preview(&json!([]), &[], &fade("concept_at_end"), 0, None).unwrap();
    assert_eq!(none.image_slots.unwrap().step_mixes, None);
    assert_eq!(none.step_curve, None);
}
