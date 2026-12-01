//! SW-6056 B2: the worker RefMod engine's pure seams — VAE resolution, the engine request and
//! recipe, progress and error mapping, the extraction plan and memory admission. No VAE is loaded
//! and no model runs.

use super::*;
use sceneworks_core::refmod::{RefModExtractSource, RefModRecipe, RefModVaeIdentity};
use serde_json::json;

fn request(
    sources: &[(&str, u32, u32)],
    vae_snapshot_dir: Option<PathBuf>,
) -> RefModExtractRequest {
    RefModExtractRequest {
        sources: sources
            .iter()
            .map(|&(asset_id, width, height)| RefModExtractSource {
                asset_id: asset_id.to_owned(),
                path: PathBuf::from(format!("/project/{asset_id}.png")),
                sha256: "0".repeat(64),
                width,
                height,
            })
            .collect(),
        recipe: RefModRecipe {
            name: "Ada".to_owned(),
            ..RefModRecipe::identity_preset()
        },
        vae: RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "939557dc".to_owned(),
        },
        vae_snapshot_dir,
        backend: "mlx".to_owned(),
        provenance: json!({}),
    }
}

#[test]
fn the_vae_root_is_the_admitted_revision_with_its_vae_config() {
    let error = refmod_vae_root(&request(&[("a", 64, 64)], None)).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("MiniMaxAI/MiniMax-H3@939557dc"),
        "{message}"
    );
    assert!(message.contains("Model Manager"), "{message}");

    let snapshot = tempfile::tempdir().unwrap();
    let without_vae = request(&[("a", 64, 64)], Some(snapshot.path().to_path_buf()));
    assert!(refmod_vae_root(&without_vae).is_err());
    std::fs::create_dir_all(snapshot.path().join("vae")).unwrap();
    std::fs::write(snapshot.path().join("vae/config.json"), b"{}").unwrap();
    assert_eq!(refmod_vae_root(&without_vae).unwrap(), snapshot.path());
}

#[test]
fn the_engine_request_keeps_source_order_labels_and_the_mapped_recipe() {
    let request = request(&[("asset_b", 2, 2), ("asset_a", 2, 2)], None);
    let image = |tag: u8| gen_core::Image {
        width: 2,
        height: 2,
        pixels: vec![tag; 12],
    };
    let recipe = sceneworks_core::refmod::engine_recipe(&request.recipe).unwrap();
    let cancel = gen_core::CancelFlag::default();
    let engine = engine_extract_request(
        &request,
        vec![image(1), image(2)],
        recipe.clone(),
        cancel.clone(),
    );
    let labels: Vec<&str> = engine.sources.iter().map(|s| s.label.as_str()).collect();
    assert_eq!(labels, ["asset_b", "asset_a"]);
    assert_eq!(engine.sources[0].frames()[0].pixels[0], 1);
    assert_eq!(engine.sources[1].frames()[0].pixels[0], 2);
    assert!(engine.mask.is_none());
    assert_eq!(engine.recipe, recipe);
    // The hooks' cancel flag is the one the provider polls.
    cancel.cancel();
    assert!(engine.cancel.is_cancelled());
}

#[test]
fn provider_progress_and_errors_map_onto_the_job() {
    let (fraction, message) = progress_report(
        &gen_core::Progress::Step {
            current: 1,
            total: 2,
        },
        2,
    )
    .expect("a finished source moves the job");
    assert!((fraction - 0.475).abs() < 1e-6, "{fraction}");
    assert_eq!(message, "Encoded image 1 of 2.");
    let (done, _) = progress_report(
        &gen_core::Progress::Step {
            current: 2,
            total: 2,
        },
        2,
    )
    .unwrap();
    let (assembling, _) = progress_report(&gen_core::Progress::PostProcessing, 2).unwrap();
    assert!(done < assembling && assembling < 1.0);
    assert!(progress_report(&gen_core::Progress::Decoding, 2).is_none());

    assert_eq!(
        extraction_error(gen_core::Error::Canceled),
        RefModEngineError::Canceled
    );
    let RefModEngineError::Extraction(message) = extraction_error(gen_core::Error::Msg(
        "vae/config.json is missing".to_owned(),
    )) else {
        panic!("a provider failure is an extraction error");
    };
    assert!(message.contains("vae/config.json is missing"), "{message}");
}

#[test]
fn the_plan_puts_every_still_on_the_shared_encode_canvas() {
    let pixels = planned_source_pixels(&request(
        &[("a", 4000, 3000), ("b", 1200, 1600), ("c", 640, 640)],
        None,
    ))
    .unwrap();
    assert_eq!(pixels.len(), 3);
    assert!(pixels.iter().all(|p| *p == pixels[0]), "{pixels:?}");
    let [width, height] = pixels[0];
    assert_eq!(width.min(height), 1024, "{pixels:?}");
    assert!(
        width.is_multiple_of(32) && height.is_multiple_of(32),
        "{pixels:?}"
    );
}

#[test]
fn the_encode_working_set_grows_with_the_planned_sources() {
    let facts = gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts::default();
    let one_small = encode_workspace_bytes(&[[512, 512]], &facts).unwrap();
    let one_large = encode_workspace_bytes(&[[1024, 1024]], &facts).unwrap();
    let three_large = encode_workspace_bytes(&[[1024, 1024]; 3], &facts).unwrap();
    assert!(one_small > 0);
    assert!(one_large > one_small, "{one_large} vs {one_small}");
    assert!(three_large >= one_large, "{three_large} vs {one_large}");
}

#[test]
fn admission_refuses_an_unknown_budget_and_an_oversized_extraction() {
    const GIB: u64 = 1 << 30;
    assert!(admission_decision(4 * GIB, Some(8.0)).is_ok());
    let message = admission_decision(12 * GIB, Some(8.0)).unwrap_err();
    assert!(message.contains("about 12.0 GB"), "{message}");
    assert!(message.contains("8.0 GB is available"), "{message}");
    assert!(admission_decision(GIB, None)
        .unwrap_err()
        .contains("budget is unavailable"));
}

/// The linked platform catalog carries the VAE-only extractor at the id the worker loads.
#[cfg(native_lane)]
#[test]
fn the_platform_catalog_registers_the_refmod_extractor() {
    let ids: Vec<&str> = crate::inference_runtime::media()
        .refmod_extractors()
        .map(|registration| (registration.descriptor)().id)
        .collect();
    assert!(ids.contains(&REFMOD_EXTRACTOR_ID), "{ids:?}");
}

#[test]
fn the_worker_engine_validates_through_the_shared_reader() {
    let engine = worker_refmod_engine();
    let error = engine.validate_artifact(b"not a refmod").unwrap_err();
    assert!(matches!(error, RefModEngineError::InvalidArtifact(_)));
    #[cfg(native_lane)]
    engine.ensure_available().unwrap();
    #[cfg(not(native_lane))]
    assert!(engine.ensure_available().is_err());
}

#[test]
fn decoded_sources_are_priced_in_the_pool_they_occupy() {
    // 64 x 12 MP stills decode to ~2.1 GB of RGB8 before any resize.
    let sources: Vec<(&str, u32, u32)> = (0..64).map(|_| ("a", 4000, 3000)).collect();
    let decoded = decoded_source_bytes(&request(&sources, None));
    assert_eq!(decoded, 64 * 4000 * 3000 * 3);
    // Unified memory: one pool, so the decoded sources add to the device demand.
    assert_eq!(
        extraction_demand(1_000, decoded, true),
        (1_000 + decoded, 0)
    );
    // Discrete GPU: the decoded sources are host RAM, checked on their own.
    assert_eq!(extraction_demand(1_000, decoded, false), (1_000, decoded));
    host_admission_decision(decoded, Some(decoded)).expect("exactly enough host RAM fits");
    let message = host_admission_decision(decoded, Some(decoded / 2)).unwrap_err();
    assert!(message.contains("host RAM"), "{message}");
    assert!(host_admission_decision(decoded, None)
        .unwrap_err()
        .contains("could not be read"));
    host_admission_decision(0, None).expect("nothing to decode needs no host probe");
}

/// The encode envelope tiles on the provider's own VAE tile; the published facts' defaults (the
/// Candle fallback) must stay equal to it.
#[cfg(target_os = "macos")]
#[test]
fn the_encode_tile_is_the_providers_and_matches_the_published_default() {
    let defaults = gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts::default();
    assert_eq!(vae_tile(), (defaults.tile_edge, defaults.tile_overlap));
    assert_eq!(vae_tile(), (256, 64));
}
