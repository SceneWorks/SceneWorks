//! SW-6059 composition tests: the shared parity table through the engine-typed resolver, the
//! portable contribution rule against the engine, curve presets and native reference pricing.

use super::*;
use serde_json::json;

const CASES: &str =
    include_str!("../../../sceneworks-options/tests/fixtures/ref_mod_composition_cases.json");

fn table() -> Value {
    serde_json::from_str(CASES).expect("the parity table is JSON")
}

fn geometry_of(table: &Value, id: &str) -> RefModGeometry {
    let shape = table["geometries"][id].as_array().expect("known RefMod");
    let axis = |i: usize| shape[i].as_u64().unwrap() as usize;
    RefModGeometry {
        frames: axis(0),
        height: axis(1),
        width: axis(2),
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

/// Every case of the shared table resolves through the engine exactly as the table derives it by
/// hand: zero contribution removed, fractional strengths, copies, axis sides, seeded scrambles
/// (CPython's generator), curve endpoints and every typed refusal.
#[test]
fn the_parity_table_resolves_through_the_engine() {
    let table = table();
    for case in table["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let expect = &case["expect"];
        let selections: Result<Vec<RefModSelection>, _> =
            serde_json::from_value(case["refModIds"].clone());
        let composition = case.get("refModComposition");
        let shape_ok = expect["shapeOk"].as_bool().unwrap();
        let typed = selections
            .map_err(|error| error.to_string())
            .and_then(|selections| {
                let mut payload = JsonObject::new();
                if let Some(composition) = composition {
                    payload.insert("refModComposition".into(), composition.clone());
                }
                payload_composition(&payload)?;
                let geometries: Vec<_> = selections
                    .iter()
                    .map(|selection| geometry_of(&table, &selection.id))
                    .collect();
                let sources = vec![RefModHintSource::default(); selections.len()];
                preview_composition(
                    &selections,
                    &geometries,
                    &sources,
                    composition.and_then(Value::as_object),
                    None,
                )
                .map(|preview| (selections, preview))
            });
        if !expect["ok"].as_bool().unwrap() {
            let error = typed.expect_err(name);
            let wanted = expect["error"].as_str().unwrap();
            if shape_ok {
                assert!(error.contains(wanted), "{name}: {error}");
            }
            continue;
        }
        let (selections, preview) = typed.unwrap_or_else(|error| panic!("{name}: {error}"));
        let blocks: Vec<(usize, u32, f32)> = preview
            .blocks
            .iter()
            .map(|block| (block.entry, block.copy, block.strength))
            .collect();
        let wanted = expect["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), wanted.len(), "{name}: {blocks:?}");
        for (got, want) in blocks.iter().zip(wanted) {
            assert_eq!(got.0 as u64, want[0].as_u64().unwrap(), "{name}");
            assert_eq!(u64::from(got.1), want[1].as_u64().unwrap(), "{name}");
            assert!(
                close(f64::from(got.2), want[2].as_f64().unwrap()),
                "{name}: {got:?}"
            );
        }
        assert_eq!(
            preview.ref_mod_tokens as u64,
            expect["refModTokens"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            json!(preview.active_entries),
            expect["activeEntries"],
            "{name}"
        );
        assert_eq!(
            preview.expanded_entries as u64,
            expect["expandedEntries"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(json!(preview.scrambled), expect["scrambled"], "{name}");
        if let Some(per_frame) = expect.get("perFrame") {
            for (block, want) in preview.blocks.iter().zip(per_frame.as_array().unwrap()) {
                let RefModPreviewMix::PerFrame { strengths } = &block.mix else {
                    panic!("{name}: expected a per-frame mix, got {:?}", block.mix);
                };
                let want: Vec<f64> = want
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                assert_eq!(strengths.len(), want.len(), "{name}");
                for (got, want) in strengths.iter().zip(&want) {
                    assert!(close(f64::from(*got), *want), "{name}: {strengths:?}");
                }
            }
        } else {
            assert!(
                preview
                    .blocks
                    .iter()
                    .all(|block| matches!(block.mix, RefModPreviewMix::Uniform { .. })),
                "{name}"
            );
        }
        if let Some(ends) = expect.get("stepCurveEnds") {
            let points = preview.step_curve.as_ref().expect("a step curve preview");
            assert!(close(f64::from(points[0].y), ends[0].as_f64().unwrap()));
            assert!(close(
                f64::from(points.last().unwrap().y),
                ends[1].as_f64().unwrap()
            ));
        }
        if let Some(effective) = expect.get("effectiveComposition") {
            // Through the wire text (f32 serializes shortest-round-trip, as the API sends it).
            let wire: Value =
                serde_json::from_str(&serde_json::to_string(&preview.composition).unwrap())
                    .unwrap();
            assert_eq!(&wire, effective, "{name}");
        }
        // The portable contribution rule (engine-free, used by every shape gate and scheduler
        // claim) agrees with the engine about whether anything is packed at all.
        let contributes = crate::refmod::contributing_ref_mod_count(&selections, composition) > 0;
        assert_eq!(contributes, !preview.blocks.is_empty(), "{name}");
        assert_eq!(
            json!(contributes),
            expect["contributes"],
            "{name}: the table's contribution verdict"
        );
    }
}

/// The portable crate's mirrors of engine constants stay equal to the engine's.
#[test]
fn portable_mirrors_match_the_engine_constants() {
    assert_eq!(
        sceneworks_options::ref_mods::RETENTION_PRESETS,
        RETENTION_PRESETS
    );
    assert_eq!(
        sceneworks_options::ref_mods::REF_MOD_AXIS_DEAD_ZONE,
        engine::REFMOD_AXIS_DEAD_ZONE
    );
}

/// The table's scrambled orders are the engine's `scramble_order` (bit-exact CPython MT19937).
#[test]
fn seeded_scrambles_are_the_engine_order() {
    assert_eq!(engine::scramble_order(4, 42), vec![2, 1]);
    assert_eq!(engine::scramble_order(4, 7), vec![3, 1, 0, 2]);
    assert_eq!(engine::scramble_order(3, 0), vec![0]);
    assert_eq!(engine::scramble_order(5, 2_147_483_647), vec![4, 1, 3, 0]);
}

#[test]
fn the_preview_reports_hints_curves_and_totals() {
    let selections: Vec<RefModSelection> = serde_json::from_value(json!([
        {"id": "refmod_a", "strength": 1, "options": {"copies": 2}},
        {"id": "refmod_b", "strength": 1, "options": {"frameCurve": {"type": "envelope", "direction": "concept_at_middle", "shape": "linear", "value": 1}}},
        {"id": "refmod_c", "strength": 0}
    ]))
    .unwrap();
    let geometries = [
        RefModGeometry {
            frames: 1,
            height: 4,
            width: 4,
        },
        RefModGeometry {
            frames: 3,
            height: 4,
            width: 6,
        },
        RefModGeometry {
            frames: 1,
            height: 8,
            width: 8,
        },
    ];
    let sources = [
        RefModHintSource {
            name: "Ada".into(),
            concept_type: "character".into(),
            description: "a red-haired cellist".into(),
        },
        RefModHintSource {
            name: "Rain".into(),
            concept_type: "style".into(),
            description: String::new(),
        },
        RefModHintSource {
            name: "Roof".into(),
            concept_type: "place".into(),
            description: "a rooftop".into(),
        },
    ];
    let preview =
        preview_composition(&selections, &geometries, &sources, None, Some(1024)).unwrap();
    // Two copies of A (4 tokens each) and B (18); C is zero strength.
    assert_eq!(preview.ref_mod_tokens, 26);
    assert_eq!(preview.total_tokens, 26 + 1024);
    // Upstream's hint: active rows with a description, in stack order — never C (inactive) and
    // never B (no description).
    assert_eq!(preview.prompt_hint, "character: a red-haired cellist");
    assert_eq!(preview.prompt_hint_rows.len(), 1);
    assert_eq!(preview.prompt_hint_rows[0].ref_mod_id, "refmod_a");
    let curve = &preview.frame_curves[0];
    assert_eq!((curve.entry, curve.frames, curve.applies), (1, 3, true));
    let ys: Vec<f32> = curve.points.iter().map(|p| p.y).collect();
    assert_eq!(ys, vec![0.0, 1.0, 0.0]);
    assert!(preview.step_curve.is_none());
    assert_eq!(preview.options[0].copies, 2);
}

#[test]
fn sequential_resolutions_share_no_state() {
    let first: Vec<RefModSelection> =
        serde_json::from_value(json!([{"id": "refmod_a", "options": {"copies": 4}}])).unwrap();
    let geometry = [RefModGeometry {
        frames: 1,
        height: 4,
        width: 4,
    }];
    let retained = json!({"retention": 0.5, "scrambleSeed": 3})
        .as_object()
        .cloned();
    let a = resolve_ref_mods(&first, &geometry, retained.as_ref()).unwrap();
    assert_eq!(a.resolution.expanded_entries, 4);
    let second: Vec<RefModSelection> = serde_json::from_value(json!([{"id": "refmod_a"}])).unwrap();
    let b = resolve_ref_mods(&second, &geometry, None).unwrap();
    assert_eq!(b.options, vec![RefModEntryOptions::default()]);
    assert_eq!(b.composition, None);
    assert_eq!(b.resolution.blocks.len(), 1);
    assert_eq!(b.resolution.blocks[0].strength, 1.0);
}

#[test]
fn curve_presets_round_trip_through_json_png_and_legacy_names() {
    let curve = RefModCurveEnvelope {
        direction: RefModCurveDirection::ConceptAtEnd,
        shape: RefModCurveShape::Ease,
        value: 0.75,
    };
    let json_text = export_curve_preset_json(&curve).unwrap();
    assert_eq!(
        json_text,
        r#"{"direction": "concept_at_end", "shape": "ease", "value": 0.75}"#
    );
    assert_eq!(
        import_curve_preset(json_text.as_bytes()).unwrap(),
        (curve, CurvePresetSource::Json)
    );
    let png = export_curve_preset_png(&curve).unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    // The PNG is a real, decodable graph image.
    let decoded = image::load_from_memory(&png).unwrap();
    assert_eq!(
        (decoded.width(), decoded.height()),
        (GRAPH_WIDTH, GRAPH_HEIGHT)
    );
    assert_eq!(
        import_curve_preset(&png).unwrap(),
        (curve, CurvePresetSource::Png)
    );
    // An upstream-written preset (Python json.dumps) imports; value defaults to 1.0.
    assert_eq!(
        import_curve_preset(br#"{"direction": "constant", "shape": "dip"}"#)
            .unwrap()
            .0,
        RefModCurveEnvelope {
            direction: RefModCurveDirection::Constant,
            shape: RefModCurveShape::Dip,
            value: 1.0,
        }
    );
    for name in LEGACY_CURVE_NAMES {
        let legacy = import_legacy_curve(name).unwrap();
        // A legacy curve re-exports as a current preset that imports back to itself.
        let exported = export_curve_preset_json(&legacy).unwrap();
        assert_eq!(import_curve_preset(exported.as_bytes()).unwrap().0, legacy);
    }
    assert_eq!(
        import_legacy_curve("fade_in").unwrap(),
        RefModCurveEnvelope {
            direction: RefModCurveDirection::ConceptAtStart,
            shape: RefModCurveShape::Linear,
            value: 1.0,
        }
    );
    assert!(import_legacy_curve("wobble")
        .unwrap_err()
        .contains("legacy"));
    // An ordinary PNG is not a preset; a legacy alias is not valid in a preset file.
    let mut plain = Vec::new();
    image::DynamicImage::new_rgb8(2, 2)
        .write_to(
            &mut std::io::Cursor::new(&mut plain),
            image::ImageFormat::Png,
        )
        .unwrap();
    assert!(import_curve_preset(&plain).unwrap_err().contains("graph"));
    assert!(import_curve_preset(br#"{"direction": "increase", "shape": "linear"}"#).is_err());
    // A PNG of thousands of empty chunks is refused before the engine gathers them.
    let mut flood = plain[..33].to_vec();
    for _ in 0..=MAX_CURVE_PRESET_PNG_CHUNKS {
        flood.extend_from_slice(&[0, 0, 0, 0, b't', b'E', b'X', b't', 0, 0, 0, 0]);
    }
    assert!(import_curve_preset(&flood).unwrap_err().contains("chunks"));
    assert!(export_curve_preset_json(&RefModCurveEnvelope {
        value: 2.0,
        ..curve
    })
    .is_err());
}

/// Native references are priced by the engine's H3 layout envelope. Hand-derived: a 1024² still on
/// a 768x1344 canvas under `match` scales by sqrt(1032192/1048576) and rounds to 1024² on the
/// 32-pixel lattice → 32x32 = 1024 tokens; a 1280x720 clip on a 124-frame render packs
/// 37 latent frames x 25 x 44 (the clip canvas rule) = 40 700 tokens.
#[test]
fn native_condition_tokens_come_from_the_engine_layout() {
    let canvas = ReferenceCanvas {
        width: 768,
        height: 1344,
        frames: 124,
        reference_image_short_edge: None,
        reference_image_resize_mode: None,
    };
    let tokens = native_condition_tokens(
        canvas,
        &[
            NativeCondition::Image {
                width: 1024,
                height: 1024,
            },
            NativeCondition::Clip {
                width: 1280,
                height: 720,
            },
        ],
    )
    .unwrap();
    assert_eq!(tokens, vec![1024, 40_700]);
    assert!(native_condition_tokens(canvas, &[]).unwrap().is_empty());
    // A first/last keyframe packs one latent frame of the 768x1344 canvas: 1 x 42 x 24 = 1008. A
    // 22-frame continuation guide keeps 22 frames = 7 latent frames: 7 x 42 x 24 = 7056.
    let conditions = native_condition_tokens(
        canvas,
        &[
            NativeCondition::Keyframe,
            NativeCondition::GuideClip { frames: 22 },
        ],
    )
    .unwrap();
    assert_eq!(conditions, vec![1008, 7056]);
    // A reference the engine refuses (aspect beyond 4:1) is refused here too.
    assert!(native_condition_tokens(
        canvas,
        &[NativeCondition::Image {
            width: 5000,
            height: 100
        }]
    )
    .is_err());
}

/// SW-6062 (E7): the RefMod token ceiling is the engine's request-level constant (429 408 = three
/// full reference clips of the longest legal render on the largest canvas, each frame priced by the
/// engine's own H3 layout); the engine's own `TooManyTokens` refusal is reported with the same
/// actionable message, naming the total and the limit.
#[test]
fn the_ref_mod_token_ceiling_is_the_engines_and_its_refusal_is_actionable() {
    use gen_core_h3::h3_memory::{CANVAS_MAX_PIXELS, CANVAS_SHORT_EDGE, MAX_FRAMES};
    assert_eq!(ref_mod_token_ceiling(), engine::REFMOD_MAX_EXPANDED_TOKENS);
    let long_edge = CANVAS_MAX_PIXELS / CANVAS_SHORT_EDGE;
    let (grid, _) =
        gen_core_h3::veda::workspace::h3_visual_grids(gen_core::veda::workspace::Request {
            veda: None,
            width: long_edge,
            height: CANVAS_SHORT_EDGE,
            frames: MAX_FRAMES,
            count: 1,
            prompt: "",
            conditioning: &[],
            reference_image_short_edge: None,
            reference_image_resize_mode: None,
            refmods: None,
            checkpoint: None,
            trailing_scene: false,
            nag_negative_prompt: None,
        })
        .expect("the engine prices its largest legal render");
    assert_eq!(
        ref_mod_token_ceiling() as u64,
        3 * grid.iter().product::<u64>()
    );
    assert_eq!(ref_mod_token_ceiling(), 429_408);
    assert_eq!(ref_mod_token_ceiling_error(429_408), None);
    let error = ref_mod_token_ceiling_error(429_409).expect("refused");
    assert!(
        error.contains("expand to 429409 tokens") && error.contains("the limit is 429408 tokens"),
        "{error}"
    );
    // Through the engine resolver: 7 copies of a 16x128x128 latent (65 536 tokens each).
    let selections = vec![RefModSelection {
        id: "rm".to_owned(),
        strength: 1.0,
        options: Some(json!({"copies": 7}).as_object().unwrap().clone()),
        artifact_sha256: None,
        name: None,
        latent_sha256: None,
    }];
    let geometry = RefModGeometry {
        frames: 16,
        height: 128,
        width: 128,
    };
    let error = resolve_ref_mods(&selections, &[geometry], None).unwrap_err();
    assert!(
        error.contains("expand to 458752 tokens") && error.contains("the limit is 429408 tokens"),
        "{error}"
    );
}
