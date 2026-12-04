//! SW-7367, SW-7368: the RefMods and composition of a MiniMax-H3-Image request, from the job payload to the engine request,
//! the memory charge and the saved fact. No generator runs.

use super::render::{build_render_request, LaneRgbaSurface};
use super::*;
use crate::ref_mod_conditioning::test_support::{pinned_ref_mod, write_test_ref_mod};
use crate::ref_mod_conditioning::{
    condition_on_ref_mods, load_image_ref_mods, minimax_h3_ref_mod_composition,
};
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

/// `count` native reference images of 1024x1024, 32 x 32 rows each.
fn natives(count: usize) -> Vec<Image> {
    vec![
        Image {
            width: 1024,
            height: 1024,
            pixels: vec![7; 1024 * 1024 * 3],
        };
        count
    ]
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
    let (ref_mods, charged) =
        load_image_ref_mods(data.path(), project.path(), &request, &natives(2)).unwrap();
    let ref_mods = ref_mods.expect("two RefMods contribute");
    // Three frames twice, then one; each 2x4 latent frame is two rows of 253,824 bytes.
    assert_eq!(ref_mods.slots, 7);
    assert_eq!(charged, 14 * 253_824);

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
    let authored = minimax_h3_ref_mod_composition(&request).unwrap();
    assert!(authored.is_some());
    assert_eq!(composition, authored.as_ref());
    // The request keeps its own output size.
    assert_eq!((built.width, built.height), (1024, 768));

    // The shared function both lanes use returns the same list and composition.
    let shared = condition_on_ref_mods(
        vec![Conditioning::MultiReference { images: Vec::new() }],
        Some(&ref_mods),
    );
    assert!(matches!(
        shared.conditioning.as_slice(),
        [
            Conditioning::MultiReference { .. },
            Conditioning::RefModLatent { .. },
            Conditioning::RefModLatent { .. }
        ]
    ));
    assert_eq!(shared.composition.as_ref(), composition);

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

/// SW-7369: a shared recipe finds its RefMod on another install by latent alone, so nothing else the
/// file records may change what a render conditions on or is charged.
#[test]
fn only_the_latent_of_a_ref_mod_file_reaches_the_render() {
    let data = tempfile::tempdir().unwrap();
    write_test_ref_mod(data.path(), "refmod_sent", 3, 0.5);
    let path = |id: &str| sceneworks_core::refmod::refmod_artifact_path(data.path(), id).unwrap();
    let mut artifact =
        sceneworks_core::refmod::read_refmod_artifact(&std::fs::read(path("refmod_sent")).unwrap())
            .unwrap();
    let sent = sceneworks_core::refmod::refmod_latent_sha256(&artifact);
    artifact.meta.name = "Another name".to_owned();
    artifact.meta.mode = "training".to_owned();
    artifact.meta.concept_type = "style".to_owned();
    artifact.meta.description = "another description".to_owned();
    artifact.meta.source = "another source".to_owned();
    artifact.meta.pool = "8x8".to_owned();
    artifact.meta.optimize_steps = 50;
    artifact.meta.tags = vec!["another".to_owned()];
    assert_eq!(
        sceneworks_core::refmod::refmod_latent_sha256(&artifact),
        sent
    );
    std::fs::create_dir_all(path("refmod_received").parent().unwrap()).unwrap();
    std::fs::write(path("refmod_received"), artifact.to_safetensors_bytes()).unwrap();

    let rendered = |id: &str| {
        let pinned = pinned_ref_mod(data.path(), id, Some(0.25));
        let sha = pinned["artifactSha256"].clone();
        let request = h3(json!({ "refModIds": [pinned] }));
        let (ref_mods, charged) =
            load_image_ref_mods(data.path(), data.path(), &request, &[]).unwrap();
        let built = engine_request(
            &[],
            &LaneRgbaSurface {
                ref_mods: ref_mods.as_ref(),
                ..Default::default()
            },
        );
        let [Conditioning::RefModLatent {
            latent,
            strength,
            options,
        }] = built.conditioning.as_slice()
        else {
            panic!("one RefMod");
        };
        (sha, (latent.clone(), *strength, options.clone(), charged))
    };
    let (sent, received) = (rendered("refmod_sent"), rendered("refmod_received"));
    assert_ne!(sent.0, received.0, "the files differ");
    assert_eq!(sent.1, received.1);
}

/// Strength 0 is exactly text-to-image: nothing is read, conditioned or charged.
#[test]
fn zero_strength_ref_mods_are_text_to_image() {
    let data = tempfile::tempdir().unwrap();
    let request = h3(json!({ "refModIds": [{ "id": "refmod_gone", "strength": 0 }] }));
    ref_mod_preflight(&request).unwrap();
    let (ref_mods, charged) = load_image_ref_mods(data.path(), data.path(), &request, &[]).unwrap();
    assert!(ref_mods.is_none());
    assert_eq!(charged, 0);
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
        load_image_ref_mods(data.path(), data.path(), request, &natives(native))
    };
    assert_eq!(load(&long, 3).unwrap().0.unwrap().slots, 13);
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
    assert!(
        missing.contains("refmod_long.safetensors does not exist"),
        "{missing}"
    );
    assert!(
        !missing.contains(&*data.path().to_string_lossy()),
        "{missing}"
    );
}

/// The gate every image job passes, whichever path queued it.
#[test]
fn the_job_gate_refuses_other_models_and_admits_the_step_curve() {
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
    let curve = json!({ "stepCurve": {
        "direction": "concept_at_start", "shape": "linear", "value": 1
    } });
    ref_mod_preflight(&h3(json!({ "refModComposition": curve }))).unwrap();
    message(ref_mod_preflight(&request(
        "flux2_dev",
        json!({ "refModComposition": curve }),
    )));
}

/// SW-7368: the step curve reaches the engine request beside RefMods and over native references
/// alone, with the rows it holds charged; without a slot to re-mix it is text-to-image.
#[test]
fn the_step_curve_reaches_the_engine_with_or_without_ref_mods() {
    let data = tempfile::tempdir().unwrap();
    write_test_ref_mod(data.path(), "refmod_still", 1, 0.5);
    let pinned = pinned_ref_mod(data.path(), "refmod_still", None);
    let fade = |value: f64| {
        json!({ "stepCurve": {
            "direction": "concept_at_end", "shape": "linear", "value": value
        } })
    };
    let load = |extra: Value, native| {
        load_image_ref_mods(data.path(), data.path(), &h3(extra), &natives(native)).unwrap()
    };
    // Five f32 copies of every reference row, and one of the 64 x 64 generated rows the engine's
    // canvas has, 96 values each.
    let held = |rows: u64| (5 * rows + 64 * 64) * 96 * 4;

    let (curve_only, charged) = load(json!({ "refModComposition": fade(1.0) }), 2);
    let curve_only = curve_only.expect("the curve re-mixes the native references");
    assert_eq!(curve_only.slots, 0);
    assert_eq!(charged, held(2 * 1024));
    let built = engine_request(
        &natives(2),
        &LaneRgbaSurface {
            ref_mods: Some(&curve_only),
            ..Default::default()
        },
    );
    assert_eq!(built.conditioning.len(), 1);
    let slots = gen_core_h3::h3_image_refmod::request_image_slots(&built).unwrap();
    assert!(slots.step_curve().is_some() && slots.native() == 2);

    let both = json!({ "refModIds": [pinned], "refModComposition": fade(1.0) });
    let (ref_mods, charged) = load(both, 1);
    assert_eq!(ref_mods.unwrap().slots, 1);
    assert_eq!(charged, 2 * 253_824 + held(1024 + 2));

    for (nothing, native) in [
        (json!({ "refModComposition": fade(1.0) }), 0),
        (
            json!({ "refModComposition": { "stepCurve": {
                "direction": "constant", "shape": "linear", "value": 1
            } } }),
            2,
        ),
        (json!({ "refModComposition": { "retention": 0.5 } }), 2),
    ] {
        let (ref_mods, charged) = load(nothing, native);
        assert!(ref_mods.is_none() && charged == 0);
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
