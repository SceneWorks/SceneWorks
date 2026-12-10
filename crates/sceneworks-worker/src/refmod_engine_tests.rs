//! SW-6056 B2 / SW-6057: the worker RefMod engine's pure seams — VAE resolution, the engine request
//! over decoded media, progress and error mapping, and memory admission for stills and video clips.
//! No VAE is loaded and no model runs.

use super::*;
use gen_core::refmod::{RefModMaskLayout, RefModPlanInput, RefModSourceInfo};
use sceneworks_core::refmod::{
    plan_refmod, RefModExtractSource, RefModMediaGeometry, RefModProbe, RefModRecipe,
    RefModSourceFormat, RefModSourceOrigin, RefModVaeIdentity,
};
use serde_json::json;

/// `(label, width, height, frames)`; `frames > 1` is a video probed at that decoded geometry.
fn probed(label: &str, width: u32, height: u32, frames: usize) -> RefModExtractSource {
    let video = frames > 1;
    let info = RefModSourceInfo {
        label: label.to_owned(),
        kind: if video {
            RefModMediaKind::Video
        } else {
            RefModMediaKind::Image
        },
        width,
        height,
        frames,
        fps: video.then_some(24.0),
    };
    RefModExtractSource {
        label: label.to_owned(),
        origin: RefModSourceOrigin::Asset {
            asset_id: label.to_owned(),
        },
        path: PathBuf::from(format!("/project/{label}")),
        sha256: "0".repeat(64),
        format: if video {
            RefModSourceFormat::Video
        } else {
            RefModSourceFormat::Image
        },
        probe: RefModProbe {
            original: RefModMediaGeometry {
                width,
                height,
                frames,
                fps: info.fps,
            },
            frames_estimated: video,
            frame_indices: (0..frames).collect(),
            decode_width: width,
            decode_height: height,
            info,
        },
    }
}

fn request_with(
    sources: Vec<RefModExtractSource>,
    recipe: RefModRecipe,
    vae_snapshot_dir: Option<PathBuf>,
) -> RefModExtractRequest {
    let inputs: Vec<RefModPlanInput> = sources
        .iter()
        .map(|source| RefModPlanInput::Media(source.probe.info.clone()))
        .collect();
    let plan = plan_refmod(&inputs, RefModMaskLayout::None, &recipe).unwrap();
    RefModExtractRequest {
        sources,
        mask: None,
        recipe,
        plan,
        vae: RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "939557dc".to_owned(),
        },
        encoder: RefModEncoder {
            model: sceneworks_core::refmod::REFMOD_MODEL_ID.to_owned(),
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "939557dc".to_owned(),
        },
        vae_snapshot_dir,
        backend: "mlx".to_owned(),
        provenance: json!({}),
    }
}

fn request(
    sources: &[(&str, u32, u32)],
    vae_snapshot_dir: Option<PathBuf>,
) -> RefModExtractRequest {
    request_with(
        sources
            .iter()
            .map(|&(label, width, height)| probed(label, width, height, 1))
            .collect(),
        RefModRecipe::identity("Ada"),
        vae_snapshot_dir,
    )
}

fn image(width: u32, height: u32, tag: u8) -> gen_core::Image {
    gen_core::Image {
        width,
        height,
        pixels: vec![tag; (width * height * 3) as usize],
    }
}

#[test]
fn the_vae_root_is_the_admitted_revision_with_a_vae_config() {
    let error = refmod_vae_root(&request(&[("a", 64, 64)], None)).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("MiniMaxAI/MiniMax-H3@939557dc"),
        "{message}"
    );
    assert!(message.contains("Model Manager"), "{message}");
    assert!(
        message.contains("MiniMax-H3 References or MiniMax-H3-Image"),
        "{message}"
    );

    let snapshot = tempfile::tempdir().unwrap();
    let without_vae = request(&[("a", 64, 64)], Some(snapshot.path().to_path_buf()));
    assert!(refmod_vae_root(&without_vae).is_err());
    std::fs::create_dir_all(snapshot.path().join("vae")).unwrap();
    std::fs::write(snapshot.path().join("vae/config.json"), b"{}").unwrap();
    assert_eq!(refmod_vae_root(&without_vae).unwrap(), snapshot.path());

    // SW-7370: a MiniMax-H3-Image snapshot holds the encoder in `vae_diffusers/`.
    let image = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(image.path().join("vae_diffusers")).unwrap();
    let mut request = request(&[("a", 64, 64)], Some(image.path().to_path_buf()));
    request.encoder = RefModEncoder {
        model: "minimax_h3_image".to_owned(),
        repo: "MiniMaxAI/MiniMax-H3-Image".to_owned(),
        revision: "492fd8c4".to_owned(),
    };
    // The error names the encoder the job loads, not the video VAE the RefMod records.
    let message = refmod_vae_root(&request).unwrap_err().to_string();
    assert!(
        message.contains("MiniMaxAI/MiniMax-H3-Image@492fd8c4"),
        "{message}"
    );
    assert!(!message.contains("939557dc"), "{message}");
    std::fs::write(image.path().join("vae_diffusers/config.json"), b"{}").unwrap();
    assert_eq!(refmod_vae_root(&request).unwrap(), image.path());
    assert_eq!(
        refmod_vae_folder(image.path()),
        Some(image.path().join("vae_diffusers"))
    );
}

/// The published MiniMax-H3 VAE config of `class` with the fields its parser reads.
#[cfg(native_lane)]
fn vae_config(class: &str, fields: serde_json::Value) -> String {
    let mut config = serde_json::json!({
        "_class_name": class,
        "in_channels": 3,
        "out_channels": 3,
        "latent_channels": 24,
        "block_out_channels": [128, 256, 256, 512, 512, 1024],
        "layers_per_block": 2,
        "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
        "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
        "norm_num_groups": 32,
        "norm_eps": 1e-06,
        "spatial_padding_mode": "reflect",
        "decoder_attention_head_dim": 64,
        "decoder_num_register_tokens": 4,
        "decoder_ffn_mult": 4,
        "decoder_rope_theta": 100.0,
        "decoder_norm_eps": 1e-05,
        "latents_mean": vec![0.0; 24],
        "latents_std": vec![1.0; 24],
    });
    config
        .as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    config.to_string()
}

/// SW-7370: admission prices the same encode from either model's VAE — MiniMax-H3-Image's config
/// carries no clip plan, and the RefMod one is used — plus the weights of the folder that is loaded.
#[cfg(native_lane)]
#[test]
fn admission_prices_the_same_encode_from_either_vae_folder() {
    let video = vae_config(
        "AutoencoderKLMiniMaxH3",
        serde_json::json!({"clip_length": 17, "token_drop": 3, "decoder_num_layers": 36,
            "decoder_num_attention_heads": 32, "decoder_rope_dim_ratio": 0.75}),
    );
    let image = vae_config(
        "AutoencoderKLMiniMaxH3Image",
        serde_json::json!({"decoder_num_layers": 24, "decoder_num_attention_heads": 16,
            "decoder_rope_dim_ratio": 0.5}),
    );
    for unified in [true, false] {
        assert_eq!(
            format!("{:?}", vae_encode_facts(&image, unified).unwrap()),
            format!("{:?}", vae_encode_facts(&video, unified).unwrap())
        );
    }
}

/// The engine request over decoded media keeps the source order, labels, masks and recipe, and
/// the engine's own plan over the decoded frames is the plan the job was admitted with.
#[test]
fn the_engine_request_over_decoded_media_replans_to_the_admitted_geometry() {
    let recipe = RefModRecipe {
        multiplier: 2,
        background_retention: 0.25,
        ..RefModRecipe::identity("Ada")
    };
    let mut request = request_with(
        vec![
            probed("still.png", 640, 480, 1),
            probed("walk.mp4", 320, 240, 40),
        ],
        recipe.clone(),
        None,
    );
    request.plan = plan_refmod(
        &request
            .sources
            .iter()
            .map(|source| RefModPlanInput::Media(source.probe.info.clone()))
            .collect::<Vec<_>>(),
        RefModMaskLayout::Broadcast,
        &recipe,
    )
    .unwrap();
    let mask = gen_core::refmod::RefModMask {
        width: 4,
        height: 4,
        values: vec![1.0; 16],
    };
    let media = RefModDecodedMedia {
        sources: vec![
            gen_core::refmod::RefModSource::image("still.png", image(640, 480, 1)),
            gen_core::refmod::RefModSource::video(
                "walk.mp4",
                (0..40).map(|frame| image(320, 240, frame as u8)).collect(),
                24.0,
            ),
        ],
        mask: Some(gen_core::refmod::RefModMaskInput::Broadcast(mask.clone())),
    };
    let cancel = gen_core::CancelFlag::default();
    let (engine, plan) = planned_engine_request(&request, media, cancel.clone()).unwrap();
    let labels: Vec<&str> = engine.sources.iter().map(|s| s.label.as_str()).collect();
    assert_eq!(labels, ["still.png", "walk.mp4"]);
    assert_eq!(engine.sources[1].frames().len(), 40);
    assert_eq!(
        engine.mask,
        Some(gen_core::refmod::RefModMaskInput::Broadcast(mask))
    );
    assert_eq!(engine.recipe, recipe);
    assert_eq!(plan.latent_shape, request.plan.latent_shape);
    assert_eq!(plan.estimated_tokens, request.plan.estimated_tokens);
    assert_eq!(plan.tags, request.plan.tags);
    for (decoded, admitted) in plan.sources.iter().zip(&request.plan.sources) {
        assert_eq!(decoded.frame_indices, admitted.frame_indices);
        assert_eq!(decoded.crop, admitted.crop);
        assert_eq!(
            (decoded.pixel_width, decoded.pixel_height),
            (admitted.pixel_width, admitted.pixel_height)
        );
        assert_eq!(decoded.stored_latent, admitted.stored_latent);
    }
    // The hooks' cancel flag is the one the provider polls.
    cancel.cancel();
    assert!(engine.cancel.is_cancelled());
    // A decode that lost a source is refused before the engine sees it.
    let short = RefModDecodedMedia {
        sources: vec![gen_core::refmod::RefModSource::image(
            "still.png",
            image(640, 480, 1),
        )],
        mask: None,
    };
    assert!(planned_engine_request(&request, short, gen_core::CancelFlag::default()).is_err());
}

#[test]
fn provider_progress_and_errors_map_onto_the_job() {
    // SW-6062: `total` counts the plan's work units (encoder clips plus refinement steps), which
    // may exceed the sources; the fraction and message follow the engine's own total.
    let (fraction, message) = progress_report(&gen_core::Progress::Step {
        current: 1,
        total: 2,
    })
    .expect("a finished clip moves the job");
    assert!((fraction - 0.475).abs() < 1e-6, "{fraction}");
    assert_eq!(message, "Extracting the RefMod: step 1 of 2.");
    let (fraction, message) = progress_report(&gen_core::Progress::Step {
        current: 3,
        total: 7,
    })
    .unwrap();
    assert!(
        (fraction - (0.05 + 0.85 * 3.0 / 7.0)).abs() < 1e-6,
        "{fraction}"
    );
    assert_eq!(message, "Extracting the RefMod: step 3 of 7.");
    let (done, _) = progress_report(&gen_core::Progress::Step {
        current: 2,
        total: 2,
    })
    .unwrap();
    let (assembling, _) = progress_report(&gen_core::Progress::PostProcessing).unwrap();
    assert!(done < assembling && assembling < 1.0);
    assert!(progress_report(&gen_core::Progress::Decoding).is_none());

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

/// SW-6062: a typed process fault keeps its class through the RefMod engine, is latched on the
/// extracting thread, and makes that thread's device cleanup unsafe (the session is forgotten).
#[test]
fn a_process_fault_stays_a_process_fault_and_is_latched_where_it_is_classified() {
    std::thread::spawn(|| {
        assert!(crate::owner_device_cleanup_allowed());
        assert_eq!(
            extraction_error(gen_core::Error::ProcessPoisoned(
                "sw6062 engine fixture: device lost".to_owned()
            )),
            RefModEngineError::ProcessPoisoned("sw6062 engine fixture: device lost".to_owned())
        );
        assert!(
            !crate::owner_device_cleanup_allowed(),
            "the extracting thread must not drop device state after a fault"
        );
        assert_eq!(
            crate::latched_process_fault().as_deref(),
            Some("sw6062 engine fixture: device lost")
        );
    })
    .join()
    .unwrap();
    assert!(crate::error::test_latched_process_faults()
        .lock()
        .unwrap()
        .iter()
        .any(|detail| detail == "sw6062 engine fixture: device lost"));
}

#[test]
fn the_plan_puts_every_still_on_the_shared_encode_canvas() {
    let planned = planned_encodes(&request(
        &[("a", 4000, 3000), ("b", 1200, 1600), ("c", 640, 640)],
        None,
    ));
    assert_eq!(planned.len(), 3);
    assert!(planned.iter().all(|p| *p == planned[0]), "{planned:?}");
    let PlannedEncode {
        width,
        height,
        frames,
        ..
    } = planned[0];
    assert_eq!(frames, 1);
    assert_eq!(width.min(height), 1024, "{planned:?}");
    assert!(
        width.is_multiple_of(32) && height.is_multiple_of(32),
        "{planned:?}"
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

/// A video is priced as one 17-frame encoder clip at its planned size — more than a still at the
/// same size, independent of the clip's length (the extractor streams clips), and growing with
/// area past the envelope canvas.
#[test]
fn a_video_source_is_priced_as_one_encoder_clip() {
    let facts = gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts::default();
    let still = encode_workspace_bytes(&[[1024, 576]], &facts).unwrap();
    let clip = clip_workspace_bytes(1024, 576, &facts).unwrap();
    assert!(clip > still, "{clip} vs {still}");
    let larger = clip_workspace_bytes(2048, 1152, &facts).unwrap();
    assert!(larger > clip, "{larger} vs {clip}");
    let encode = |frames: usize| PlannedEncode {
        width: 1024,
        height: 576,
        frames,
        encoded_latent: [1, 36, 64],
    };
    let short = planned_encode_bytes(&[encode(17)], &facts).unwrap();
    let long = planned_encode_bytes(&[encode(400)], &facts).unwrap();
    assert_eq!(short, long, "one clip is live whatever the clip's length");
    assert_eq!(short, clip);
    let mixed = planned_encode_bytes(&[encode(1), encode(17)], &facts).unwrap();
    assert_eq!(mixed, clip.max(still));
}

/// Host bytes count every decoded frame at its decode size, one prepared clip, masks and the
/// training-mode refinement state.
#[test]
fn host_bytes_price_decoded_frames_masks_and_refinement() {
    let encode = request(&[("a", 1024, 1024)], None);
    let still_bytes = extraction_host_bytes(&encode);
    assert!(still_bytes >= 1024 * 1024 * 3 * 2, "{still_bytes}");
    let video = request_with(
        vec![probed("walk.mp4", 640, 360, 240)],
        RefModRecipe::identity("Ada"),
        None,
    );
    let video_bytes = extraction_host_bytes(&video);
    assert!(video_bytes >= 240 * 640 * 360 * 3, "{video_bytes}");
    // Refinement holds the full encode latent and its optimizer state on the host.
    let refined = request_with(
        vec![probed("walk.mp4", 640, 360, 240)],
        RefModRecipe::refined("Ada"),
        None,
    );
    let pooled = request_with(
        vec![probed("walk.mp4", 640, 360, 240)],
        RefModRecipe::pooled("Ada"),
        None,
    );
    assert!(extraction_host_bytes(&refined) > extraction_host_bytes(&pooled));
    // Masks add their weights.
    let mut masked = request(&[("a", 1024, 1024)], None);
    masked.mask = Some(sceneworks_core::refmod::RefModExtractMask {
        spec: sceneworks_core::refmod::RefModMaskSpec::Broadcast {
            asset_id: "m".to_owned(),
        },
        images: vec![sceneworks_core::refmod::RefModExtractMaskImage {
            origin: sceneworks_core::refmod::RefModMaskOrigin::Asset {
                asset_id: "m".to_owned(),
            },
            path: Some(PathBuf::from("/m.png")),
            sha256: None,
            width: 512,
            height: 512,
        }],
    });
    assert!(extraction_host_bytes(&masked) >= still_bytes + 512 * 512 * 4);
}

/// SW-6062: a still or GIF is decoded at its stored size before `maxEdge` shrinks it, so admission
/// charges that decode, the encoded file and the resize — once, for the largest source.
#[test]
fn host_bytes_price_the_full_resolution_decode_of_a_downscaled_source() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("huge.png");
    std::fs::write(&file, vec![0u8; 1 << 20]).unwrap();
    let stored = |count: usize, format: RefModSourceFormat, kind: RefModMediaKind| {
        let names: Vec<String> = (0..count).map(|index| format!("s{index}")).collect();
        let sources: Vec<(&str, u32, u32)> = names
            .iter()
            .map(|name| (name.as_str(), 1024, 768))
            .collect();
        let mut request = request(&sources, None);
        let small = extraction_host_bytes(&request);
        for source in &mut request.sources {
            source.path = file.clone();
            source.format = format;
            source.probe.info.kind = kind;
            source.probe.original.width = 12_000;
            source.probe.original.height = 9_000;
        }
        (small, extraction_host_bytes(&request))
    };
    let pixels = 12_000u64 * 9_000;
    let resize =
        gen_core::imageops::resize_lanczos_u8_host_bytes(9_000, 12_000, 768, 1024).unwrap();
    let decode = pixels * 11 + (1 << 20) + resize;
    let kept = 1024 * 768 * 3;
    for (format, kind) in [
        (RefModSourceFormat::Image, RefModMediaKind::Image),
        (RefModSourceFormat::Gif, RefModMediaKind::Video),
    ] {
        let (small, one) = stored(1, format, kind);
        assert!(small < decode, "{small}");
        assert_eq!(one, kept + decode, "{format:?}");
        // Sources decode one at a time: a second one adds only the frame it keeps.
        assert_eq!(stored(2, format, kind).1, one + kept, "{format:?}");
    }
    // ffmpeg hands over a video's frames already at the decode size.
    let (small, video) = stored(1, RefModSourceFormat::Video, RefModMediaKind::Video);
    assert!(video <= small + kept, "{video} vs {small}");
}

#[test]
fn admission_refuses_an_unknown_budget_and_an_oversized_extraction() {
    const GIB: u64 = 1 << 30;
    assert!(admission_decision(4 * GIB, Some(8.0)).is_ok());
    let message = admission_decision(12 * GIB, Some(8.0)).unwrap_err().message;
    assert!(message.contains("about 12.0 GB"), "{message}");
    assert!(message.contains("8.0 GB is available"), "{message}");
    assert!(admission_decision(GIB, None)
        .unwrap_err()
        .message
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
fn host_bytes_are_priced_in_the_pool_they_occupy() {
    let decoded = 64 * 4000 * 3000 * 3;
    // Unified memory: one pool, so the host-side bytes add to the device demand.
    assert_eq!(
        extraction_demand(1_000, decoded, true),
        (1_000 + decoded, 0)
    );
    // Discrete GPU: the host-side bytes are host RAM, checked on their own.
    assert_eq!(extraction_demand(1_000, decoded, false), (1_000, decoded));
    host_admission_decision(decoded, Some(decoded)).expect("exactly enough host RAM fits");
    let message = host_admission_decision(decoded, Some(decoded / 2))
        .unwrap_err()
        .message;
    assert!(message.contains("host RAM"), "{message}");
    assert!(host_admission_decision(decoded, None)
        .unwrap_err()
        .message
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

/// SW-6061: a batch is admitted against one budget at the resident VAE plus each item's own
/// working set — the items share the VAE and run one at a time, so their sum is never charged —
/// and an item that cannot fit is refused alone with a capacity error.
#[test]
fn a_batch_charges_the_resident_vae_once_and_refuses_only_the_item_that_cannot_fit() {
    const GIB: u64 = 1 << 30;
    let price = |working: u64, host: u64| ExtractionPrice {
        resident: 10 * GIB,
        working: working * GIB,
        host: host * GIB,
    };
    // Unified memory (one pool): 30 GB. Three 4 GB items need 14 GB each (their sum would be 42).
    let unified = ExtractionBudget {
        available_gb: Some(30.0),
        host_available: None,
        unified_memory: true,
    };
    let prices = [price(4, 1), price(4, 1), price(25, 1), price(4, 1)];
    let decisions = admit_batch(&prices, &unified);
    assert!(decisions[0].is_ok() && decisions[1].is_ok() && decisions[3].is_ok());
    let refused = decisions[2].as_ref().unwrap_err();
    assert!(refused.contains("about 36.0 GB"), "{refused}");
    assert!(refused.contains("30.0 GB is available"), "{refused}");
    // A discrete GPU: the decoded sources are checked against host RAM, the VAE against VRAM.
    let discrete = ExtractionBudget {
        available_gb: Some(16.0),
        host_available: Some(2 * GIB),
        unified_memory: false,
    };
    let decisions = admit_batch(&[price(4, 1), price(4, 3)], &discrete);
    assert!(decisions[0].is_ok());
    assert!(decisions[1].as_ref().unwrap_err().contains("of host RAM"));
    // An unreadable budget refuses every item rather than running unbounded.
    let unknown = ExtractionBudget {
        available_gb: None,
        host_available: None,
        unified_memory: true,
    };
    assert!(admit_batch(&[price(1, 0)], &unknown)[0].is_err());
}

/// SW-6062: once an extractor reported the VAE's measured resident bytes, admission charges those
/// instead of the header estimate — for that snapshot and backend only.
#[test]
fn admission_charges_the_measured_resident_vae_once_one_was_reported() {
    let key = |backend: &str| sceneworks_core::refmod::RefModSessionKey {
        encoder: RefModEncoder {
            model: sceneworks_core::refmod::REFMOD_MODEL_ID.to_owned(),
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "sw6062-measured-fixture".to_owned(),
        },
        vae_snapshot_dir: Some(std::path::PathBuf::from("/sw6062/measured")),
        backend: backend.to_owned(),
    };
    assert_eq!(resident_term(&key("mlx"), 900), 900, "no measurement yet");
    record_measured_vae_resident(&key("mlx"), 0);
    assert_eq!(
        resident_term(&key("mlx"), 900),
        900,
        "nothing resident records nothing"
    );
    record_measured_vae_resident(&key("mlx"), 600);
    assert_eq!(resident_term(&key("mlx"), 900), 600);
    assert_eq!(resident_term(&key("candle"), 900), 900, "per backend");
}
