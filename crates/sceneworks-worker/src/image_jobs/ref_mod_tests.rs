//! SW-7367: the RefMods of a MiniMax-H3-Image request, from the job payload to the engine request,
//! the memory charge and the saved fact. No generator runs.

use super::render::{build_render_request, LaneRgbaSurface};
use super::*;
use crate::ref_mod_conditioning::load_image_ref_mods;
use crate::ref_mod_conditioning::test_support::{pinned_ref_mod, write_test_ref_mod};
use gen_core::Conditioning;
use serde_json::json;

fn request(model: &str, extra: Value) -> ImageRequest {
    let mut payload = json!({
        "projectId": "p", "model": model, "prompt": "a fox", "count": 1,
        "width": 1024, "height": 1024, "seed": 7,
        "modelManifestEntry": { "limits": { "maxReferenceAssets": 16 } },
    });
    if model == "minimax_h3_image" {
        payload["modelManifestEntry"]["limits"]["maxRefMods"] = json!(16);
    }
    payload
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let payload = payload.as_object().unwrap();
    ImageRequest::from_resolved(payload, payload).unwrap()
}

fn h3(extra: Value) -> ImageRequest {
    request("minimax_h3_image", extra)
}

/// The engine request the MLX and Candle lanes both build for `natives` and `surface`.
fn engine_request(natives: &[Image], surface: &LaneRgbaSurface<'_>) -> gen_core::GenerationRequest {
    build_render_request(
        "a fox",
        1024,
        768,
        7,
        4,
        None,
        None,
        None,
        natives,
        None,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
        &PromptEnhance::default(),
        gen_core::PromptEnhancementSink::default(),
        gen_core::PreviewSink::default(),
        surface,
        &CancelFlag::new(),
    )
    .unwrap()
}

fn message(result: WorkerResult<impl std::fmt::Debug>) -> String {
    match result.unwrap_err() {
        WorkerError::InvalidPayload(message) => message,
        other => panic!("expected a payload refusal, got {other:?}"),
    }
}

/// Native references first, then each RefMod in request order with its stored latent and strength,
/// from the project library and the global one, with the composition on the H3 extension. The
/// engine's own slot rule sees the count the worker charges.
#[test]
fn ref_mods_follow_the_native_references_and_carry_the_composition() {
    let data = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let video = write_test_ref_mod(project.path(), "refmod_video", 3, 0.5);
    let still = write_test_ref_mod(data.path(), "refmod_still", 1, -0.5);
    let mut first = pinned_ref_mod(project.path(), "refmod_video", Some(0.25));
    first["options"] = json!({ "copies": 2 });
    let request = h3(json!({
        "refModIds": [first, pinned_ref_mod(data.path(), "refmod_still", None)],
        "refModComposition": { "retention": 0.5, "scrambleSeed": 12 },
    }));
    ref_mod_preflight(&request).unwrap();
    let ref_mods = load_image_ref_mods(data.path(), project.path(), &request, 2)
        .unwrap()
        .expect("two RefMods contribute");
    // Three frames twice, then one; each 2x4 latent frame is two rows.
    assert_eq!((ref_mods.slots, ref_mods.tokens), (7, 14));
    assert_eq!(
        ref_mods.workspace_bytes() % ref_mods.tokens as u64,
        0,
        "the charge is per row"
    );
    assert!(ref_mods.workspace_bytes() > 0);

    let native = Image {
        width: 64,
        height: 64,
        pixels: vec![7; 64 * 64 * 3],
    };
    let built = engine_request(
        &[native.clone(), native],
        &LaneRgbaSurface {
            ref_mods: Some(&ref_mods),
            ..Default::default()
        },
    );
    assert!(
        matches!(&built.conditioning[0], Conditioning::MultiReference { images } if images.len() == 2)
    );
    let carried: Vec<_> = built.conditioning[1..]
        .iter()
        .map(|conditioning| match conditioning {
            Conditioning::RefModLatent {
                latent,
                strength,
                options,
            } => (latent.clone(), *strength, options.copies),
            other => panic!("expected RefMod conditioning, got {:?}", other.kind()),
        })
        .collect();
    assert_eq!(carried, vec![(video, 0.25, 2), (still, 1.0, 1)]);
    let composition = built.extensions.h3.as_ref().unwrap().refmods.as_ref();
    assert_eq!(composition, ref_mods.composition.as_ref());
    assert!(composition.is_some());
    // The request keeps its own output size.
    assert_eq!((built.width, built.height), (1024, 768));

    // Without a native reference the RefMods stand alone.
    let alone = engine_request(
        &[],
        &LaneRgbaSurface {
            ref_mods: Some(&ref_mods),
            ..Default::default()
        },
    );
    assert_eq!(alone.conditioning.len(), 2);
}

/// Strength 0 is exactly text-to-image: nothing is read, conditioned or charged.
#[test]
fn zero_strength_ref_mods_are_text_to_image() {
    let data = tempfile::tempdir().unwrap();
    let request = h3(json!({ "refModIds": [{ "id": "refmod_gone", "strength": 0 }] }));
    ref_mod_preflight(&request).unwrap();
    assert!(load_image_ref_mods(data.path(), data.path(), &request, 0)
        .unwrap()
        .is_none());
    let built = engine_request(&[], &LaneRgbaSurface::default());
    assert!(built.conditioning.is_empty());
    assert!(built.extensions.h3.is_none());
}

/// Every artifact is checked before anything loads: the combined slots by the RefMod's name, then a
/// missing, replaced or never-verified file.
#[test]
fn ref_mods_that_do_not_fit_or_changed_are_refused_before_a_load() {
    let data = tempfile::tempdir().unwrap();
    write_test_ref_mod(data.path(), "refmod_long", 13, 0.5);
    let pinned = pinned_ref_mod(data.path(), "refmod_long", None);
    let long = h3(json!({ "refModIds": [pinned] }));
    let load = |request: &ImageRequest, native| {
        load_image_ref_mods(data.path(), data.path(), request, native)
    };
    assert_eq!(load(&long, 3).unwrap().unwrap().slots, 13);
    let over = message(load(&long, 4));
    assert!(
        over.contains("refmod_long") && over.contains("needs 13 of minimax_h3_image's 16"),
        "{over}"
    );
    assert!(!over.contains("refModIds["), "named, not indexed: {over}");

    let unpinned = message(load(
        &h3(json!({ "refModIds": [{ "id": "refmod_long" }] })),
        0,
    ));
    assert!(
        unpinned.contains("no verified artifact digest"),
        "{unpinned}"
    );

    write_test_ref_mod(data.path(), "refmod_long", 13, -0.5);
    let changed = message(load(&long, 0));
    assert!(changed.contains("RefMod refmod_long"), "{changed}");

    let path = sceneworks_core::refmod::refmod_artifact_path(data.path(), "refmod_long").unwrap();
    std::fs::remove_file(path).unwrap();
    let missing = message(load(&long, 0));
    assert!(missing.contains("missing its file"), "{missing}");
}

/// The gate every image job passes, whichever path queued it.
#[test]
fn the_job_gate_refuses_other_models_and_the_step_curve() {
    let selection = json!([{ "id": "refmod_a" }]);
    for model in ["z_image_turbo", "qwen_image_edit", "flux2_dev"] {
        let refused = message(ref_mod_preflight(&request(
            model,
            json!({ "refModIds": selection }),
        )));
        assert!(
            refused.contains(model) && refused.contains("RefMod"),
            "{refused}"
        );
        ref_mod_preflight(&request(model, json!({}))).unwrap();
    }
    let curve = message(ref_mod_preflight(&h3(json!({
        "refModIds": selection,
        "refModComposition": { "stepCurve": {
            "direction": "concept_at_start", "shape": "linear", "value": 1
        } },
    }))));
    assert!(curve.contains("refModComposition.stepCurve"), "{curve}");
}

/// Both lanes read the RefMods, charge them and hand them to the render surface. The Candle lane is
/// not compiled on macOS, so its source is read.
#[test]
fn both_lanes_load_charge_and_render_ref_mods() {
    for (lane, source) in [
        ("mlx", include_str!("mlx.rs")),
        ("candle", include_str!("candle.rs")),
    ] {
        let load = source.find("load_image_ref_mods(").expect(lane);
        let charge = source.find("ImageRefMods::workspace_bytes").expect(lane);
        let render = source.find("ref_mods: ref_mods.as_ref()").expect(lane);
        assert!(load < charge && charge < render, "{lane}");
    }
}

/// The saved fact records the RefMods and composition exactly as the job ran them, and an image
/// without any gains no keys.
#[test]
fn the_saved_image_fact_records_the_ref_mods() {
    let project = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(project.path().join("assets/images")).unwrap();
    let fact = |request: &ImageRequest| {
        write_image_asset(
            &ImagePlan::new(request),
            0,
            7,
            request.width,
            request.height,
            stub_rgb8(request.width, request.height, 7),
            STUB_ADAPTER,
            stub_raw_settings(request),
            project.path(),
        )
        .unwrap()
    };
    let plain = fact(&h3(json!({})));
    assert!(!plain.contains_key("refModIds") && !plain.contains_key("refModComposition"));

    let selections = json!([{
        "id": "refmod_a", "strength": 0.5, "artifactSha256": "ab".repeat(32),
        "options": { "copies": 2 }
    }]);
    let composition = json!({ "retention": 0.7 });
    let saved = fact(&h3(json!({
        "refModIds": selections, "refModComposition": composition,
    })));
    assert_eq!(saved["refModIds"], selections);
    assert_eq!(saved["refModComposition"], composition);
}
