use super::*;
use serde_json::json;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[cfg(unix)]
#[test]
fn symlinked_refmod_directories_are_never_written_through() {
    let data = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    // A symlinked `<data>/refmods` root.
    std::os::unix::fs::symlink(elsewhere.path(), data.path().join("refmods")).unwrap();
    let error =
        publish_refmod_artifact(&FakeEngine, data.path(), "refmod_link", b"RMOD", &|| false)
            .unwrap_err();
    assert!(
        matches!(error, RefModPublishError::UnsafePath(_)),
        "{error}"
    );
    assert!(error.to_string().contains("symbolic link"));
    assert_eq!(std::fs::read_dir(elsewhere.path()).unwrap().count(), 0);
    assert!(discard_refmod_artifact(data.path(), "refmod_link").is_err());

    // A symlinked `<data>/refmods/<id>` directory.
    let data = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(data.path().join("refmods")).unwrap();
    std::os::unix::fs::symlink(elsewhere.path(), data.path().join("refmods/refmod_link")).unwrap();
    assert!(matches!(
        publish_refmod_artifact(&FakeEngine, data.path(), "refmod_link", b"RMOD", &|| false),
        Err(RefModPublishError::UnsafePath(_))
    ));
    assert!(matches!(
        tombstone_refmod_artifact(data.path(), "refmod_link"),
        Err(RefModPublishError::UnsafePath(_))
    ));
    assert!(matches!(
        load_refmod_artifact(&FakeEngine, data.path(), "refmod_link"),
        Err(RefModPublishError::UnsafePath(_))
    ));
    assert_eq!(std::fs::read_dir(elsewhere.path()).unwrap().count(), 0);
}

#[test]
fn a_tombstoned_delete_can_be_restored_or_purged() {
    let data = tempfile::tempdir().unwrap();
    let id = "refmod_tomb";
    publish_refmod_artifact(&FakeEngine, data.path(), id, b"RMOD", &|| false).unwrap();
    let tombstone = tombstone_refmod_artifact(data.path(), id).unwrap().unwrap();
    assert!(!refmod_artifact_dir(data.path(), id).unwrap().exists());
    restore_refmod_tombstone(data.path(), id, &tombstone).unwrap();
    assert_eq!(
        std::fs::read(refmod_artifact_path(data.path(), id).unwrap()).unwrap(),
        b"RMOD"
    );
    let tombstone = tombstone_refmod_artifact(data.path(), id).unwrap().unwrap();
    purge_refmod_tombstone(&tombstone).unwrap();
    assert!(!tombstone.exists());
    assert_eq!(tombstone_refmod_artifact(data.path(), id).unwrap(), None);
}

#[test]
fn the_sweep_reclaims_only_unowned_stale_leftovers() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().join("refmods");
    for id in ["refmod_catalogued", "refmod_owned", "refmod_orphan"] {
        publish_refmod_artifact(&FakeEngine, data.path(), id, b"RMOD", &|| false).unwrap();
    }
    std::fs::write(root.join("refmod_catalogued/.refmod-abc.partial"), b"x").unwrap();
    std::fs::create_dir_all(root.join(".deleting-refmod_gone-1")).unwrap();
    std::fs::create_dir_all(root.join("not_a_refmod")).unwrap();
    let catalog: HashSet<String> = ["refmod_catalogued".to_owned()].into();
    let owned: HashSet<String> = ["refmod_owned".to_owned()].into();

    // Fresh leftovers are left alone (an in-flight publish may own them).
    let report =
        sweep_refmod_artifacts(data.path(), &catalog, &owned, Duration::from_secs(3600)).unwrap();
    assert_eq!(report, RefModSweepReport::default());

    let report = sweep_refmod_artifacts(data.path(), &catalog, &owned, Duration::ZERO).unwrap();
    assert_eq!(
        report,
        RefModSweepReport {
            partial_files: 1,
            tombstones: 1,
            orphan_dirs: 1
        }
    );
    assert!(root
        .join("refmod_catalogued/refmod_catalogued.safetensors")
        .exists());
    assert!(!root.join("refmod_catalogued/.refmod-abc.partial").exists());
    assert!(root.join("refmod_owned").exists());
    assert!(!root.join("refmod_orphan").exists());
    assert!(!root.join(".deleting-refmod_gone-1").exists());
    assert!(
        root.join("not_a_refmod").exists(),
        "non-RefMod entries are never touched"
    );
    // An absent root is an empty sweep.
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(
        sweep_refmod_artifacts(empty.path(), &catalog, &owned, Duration::ZERO).unwrap(),
        RefModSweepReport::default()
    );
}

/// A fake engine standing in for the inference validator: accepts bytes starting with `RMOD`.
struct FakeEngine;

fn fake_facts() -> RefModArtifactFacts {
    RefModArtifactFacts {
        kind: RefModKind::Video,
        latent_t: 2,
        latent_h: 64,
        latent_w: 64,
        token_count: 2048,
        mode: "encode".to_owned(),
        concept_type: "identity".to_owned(),
        name: "fixture".to_owned(),
    }
}

impl RefModEngine for FakeEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        if bytes.starts_with(b"RMOD") {
            Ok(fake_facts())
        } else {
            Err(RefModEngineError::InvalidArtifact(
                "tensor 'latent' is missing".to_owned(),
            ))
        }
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("publication tests never extract")
    }
}

// SPEC §6 test vectors (`test_vectors.json`: resize_target_short_edge_1024, ensure_min_size,
// token_count, fit_token_budget), transcribed as (input, expected) pairs.
#[test]
fn resize_target_matches_upstream_vectors() {
    // (src_h, src_w) -> (target_w, target_h)
    for ((h, w), (tw, th)) in [
        ((512, 512), (512, 512)),
        ((1080, 1920), (1824, 1024)),
        ((2000, 1500), (1024, 1376)),
        ((4000, 3000), (1024, 1376)),
        ((1024, 1024), (1024, 1024)),
        ((1023, 1023), (1024, 1024)),
        ((100, 200), (192, 96)),
        ((3000, 1000), (992, 3008)),
    ] {
        assert_eq!(resize_target(w, h, 1024), (tw, th), "src {h}x{w}");
    }
}

#[test]
fn ensure_min_size_matches_upstream_vectors() {
    // (h, w) -> (out_w, out_h)
    for ((h, w), (ow, oh)) in [
        ((256, 512), (640, 320)),
        ((320, 320), (320, 320)),
        ((100, 50), (320, 640)),
    ] {
        assert_eq!(ensure_min_size(w, h), (ow, oh), "hw {h}x{w}");
    }
}

#[test]
fn token_count_matches_upstream_vectors() {
    for (t, h, w, tokens) in [
        (1, 4, 4, 4),
        (1, 64, 64, 1024),
        (8, 64, 64, 8192),
        (22, 32, 32, 5632),
        (21, 22, 22, 2541),
        (44, 16, 16, 2816),
    ] {
        assert_eq!(refmod_token_count(t, h, w), tokens);
    }
}

#[test]
fn fitted_frame_count_matches_upstream_budget_fit() {
    // 26 frames at 64x64 (1024 tok/frame): budget 8192 keeps 8, budget 5120 keeps 5.
    assert_eq!(fitted_frame_count(26, 1024, 8192), 8);
    assert_eq!(fitted_frame_count(26, 1024, 5120), 5);
    // Under budget: untouched.
    assert_eq!(fitted_frame_count(22, 256, 8192), 22);
    // One frame over budget: keeps one frame (upstream only warns).
    assert_eq!(fitted_frame_count(1, 10_000, 100), 1);
    // Budget 0 disables the fit.
    assert_eq!(fitted_frame_count(26, 1024, 0), 26);
}

#[test]
fn preview_uses_the_first_source_canvas_and_the_identity_budget() {
    let recipe = RefModRecipe::identity_preset();
    // 26 square 1024 px stills: 64x64 latent, 1024 tokens per frame, fitted to 8 frames = 8192.
    let sources = vec![
        RefModSourceGeometry {
            width: 1024,
            height: 1024
        };
        26
    ];
    let preview = preview_refmod_tokens(&sources, &recipe).unwrap();
    assert_eq!((preview.frame_width, preview.frame_height), (1024, 1024));
    assert_eq!((preview.latent_width, preview.latent_height), (64, 64));
    assert_eq!(preview.tokens_per_frame, 1024);
    assert_eq!(preview.frames, 26);
    assert_eq!(preview.fitted_frames, 8);
    assert_eq!(preview.expected_tokens, 8192);
    assert!(preview.budget_applied);
    assert!(!preview.single_frame_over_budget);

    // A portrait first source sets the canvas for every later landscape source.
    let mixed = [
        RefModSourceGeometry {
            width: 1500,
            height: 2000,
        },
        RefModSourceGeometry {
            width: 1920,
            height: 1080,
        },
    ];
    let preview = preview_refmod_tokens(&mixed, &recipe).unwrap();
    assert_eq!((preview.frame_width, preview.frame_height), (1024, 1376));
    assert_eq!(preview.tokens_per_frame, (86 / 2) * (64 / 2));
    assert_eq!(preview.expected_tokens, 2 * 43 * 32);
    assert!(!preview.budget_applied);

    // A tiny image is upscaled to the 320 px floor before encoding.
    let tiny = [RefModSourceGeometry {
        width: 200,
        height: 100,
    }];
    let preview = preview_refmod_tokens(&tiny, &recipe).unwrap();
    // resize 192x96 -> min-size floor 640x320 -> latent 40x20 -> 20*10 tokens.
    assert_eq!((preview.frame_width, preview.frame_height), (640, 320));
    assert_eq!(preview.expected_tokens, 200);
}

#[test]
fn preview_rejects_empty_oversized_and_unreadable_sources() {
    let recipe = RefModRecipe::identity_preset();
    assert_eq!(
        preview_refmod_tokens(&[], &recipe).unwrap_err().field,
        "sourceAssetIds"
    );
    let too_many = vec![
        RefModSourceGeometry {
            width: 64,
            height: 64
        };
        REFMOD_MAX_SOURCE_ASSETS + 1
    ];
    assert!(preview_refmod_tokens(&too_many, &recipe).is_err());
    let zero = [RefModSourceGeometry {
        width: 0,
        height: 64,
    }];
    assert!(preview_refmod_tokens(&zero, &recipe)
        .unwrap_err()
        .message
        .contains("source image 1"));
    // Geometry fields are validated even though a preview needs no name.
    let bad_edge = RefModRecipe {
        short_edge: 1000,
        ..RefModRecipe::identity_preset()
    };
    let one = [RefModSourceGeometry {
        width: 64,
        height: 64,
    }];
    assert_eq!(
        preview_refmod_tokens(&one, &bad_edge).unwrap_err().field,
        "recipe.shortEdge"
    );
}

#[test]
fn recipe_defaults_to_the_identity_preset_and_normalizes() {
    let recipe: RefModRecipe =
        serde_json::from_value(json!({ "name": "  Ada / Lovelace  " })).unwrap();
    assert_eq!(recipe.mode, "encode");
    assert_eq!(recipe.short_edge, 1024);
    assert_eq!(recipe.max_tokens, 8192);
    assert_eq!(recipe.concept_type, "identity");
    let normalized = RefModRecipe {
        tags: vec![" face ".into(), "face".into(), "".into(), "studio".into()],
        description: "  portrait set ".into(),
        ..recipe
    }
    .normalized()
    .unwrap();
    assert_eq!(normalized.name, "Ada _ Lovelace");
    assert_eq!(
        normalized.tags,
        vec!["face".to_owned(), "studio".to_owned()]
    );
    assert_eq!(normalized.description, "portrait set");
}

#[test]
fn recipe_rejects_out_of_contract_values_by_field() {
    let base = RefModRecipe {
        name: "ok".into(),
        ..RefModRecipe::identity_preset()
    };
    let cases = [
        (
            RefModRecipe {
                mode: "training".into(),
                ..base.clone()
            },
            "recipe.mode",
        ),
        (
            RefModRecipe {
                short_edge: 128,
                ..base.clone()
            },
            "recipe.shortEdge",
        ),
        (
            RefModRecipe {
                max_tokens: 70_000,
                ..base.clone()
            },
            "recipe.maxTokens",
        ),
        (
            RefModRecipe {
                name: "   ".into(),
                ..base.clone()
            },
            "recipe.name",
        ),
        (
            RefModRecipe {
                concept_type: "general".into(),
                ..base.clone()
            },
            "recipe.conceptType",
        ),
        (
            RefModRecipe {
                tags: vec!["x".repeat(REFMOD_MAX_TAG_CHARS + 1)],
                ..base.clone()
            },
            "recipe.tags",
        ),
    ];
    for (index, (recipe, field)) in cases.into_iter().enumerate() {
        assert_eq!(
            recipe.normalized().unwrap_err().field,
            field,
            "case {index}"
        );
    }
    // Unknown recipe fields are refused rather than silently dropped.
    assert!(serde_json::from_value::<RefModRecipe>(json!({ "name": "a", "pool": 16 })).is_err());
}

#[test]
fn refmod_ids_are_confined_path_components() {
    let id = new_refmod_id();
    validate_refmod_id(&id).unwrap();
    for bad in [
        "",
        "refmod_",
        "lora_abc",
        "refmod_../x",
        "refmod_A",
        "refmod_a/b",
        "refmod_a.b",
    ] {
        assert!(validate_refmod_id(bad).is_err(), "{bad}");
    }
    let data = Path::new("/data");
    assert_eq!(
        refmod_artifact_path(data, "refmod_abc").unwrap(),
        Path::new("/data/refmods/refmod_abc/refmod_abc.safetensors")
    );
    assert_eq!(
        refmod_artifact_relative_path("refmod_abc").unwrap(),
        "refmods/refmod_abc/refmod_abc.safetensors"
    );
    assert!(refmod_artifact_path(data, "../etc").is_err());
}

#[test]
fn vae_identity_reads_the_video_vae_corequisite_row() {
    let entry = json!({
        "downloads": [
            { "repo": "SceneWorks/minimax-h3-mlx", "revision": "a" },
            { "repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc", "componentId": "video_vae" }
        ]
    });
    assert_eq!(
        refmod_vae_identity_from_manifest_entry(&entry),
        Some(RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".into(),
            revision: "939557dc".into()
        })
    );
    assert_eq!(refmod_vae_identity_from_manifest_entry(&json!({})), None);
}

// ---- the linked inference engine (SW-6056 B2) -------------------------------------------------

const LATENT_SHAPE: [usize; 4] = [24, 1, 2, 4];

fn engine_meta(name: &str) -> gen_core::refmod::RefModMeta {
    let object = json!({
        "name": name,
        "kind": "image",
        "mode": "encode",
        "concept_type": "identity",
        "description": "fixture",
    });
    gen_core::refmod::RefModMeta::from_json_object(
        object.as_object().unwrap(),
        "fixture",
        [LATENT_SHAPE[1], LATENT_SHAPE[2], LATENT_SHAPE[3]],
    )
    .unwrap()
}

fn engine_artifact(name: &str) -> gen_core::refmod::RefModArtifact {
    let elements = LATENT_SHAPE.iter().product::<usize>();
    let latent = gen_core::refmod::RefModLatentTensor::new(
        LATENT_SHAPE,
        (0..elements).map(|i| i as f32 / 64.0 - 1.0).collect(),
        gen_core::refmod::RefModSourceDtype::F16,
    )
    .unwrap();
    gen_core::refmod::RefModArtifact::new(latent, engine_meta(name)).unwrap()
}

/// A hand-built safetensors file: one tensor `name` with `dtype`/`shape` over `payload`, plus an
/// optional `refmod_meta` header string.
fn raw_safetensors(
    name: &str,
    dtype: &str,
    shape: &[usize],
    payload: &[u8],
    meta: Option<String>,
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if let Some(meta) = meta {
        header.insert("__metadata__".into(), json!({ "refmod_meta": meta }));
    }
    header.insert(
        name.into(),
        json!({ "dtype": dtype, "shape": shape, "data_offsets": [0, payload.len()] }),
    );
    let mut header = serde_json::to_vec(&header).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header);
    out.extend_from_slice(payload);
    out
}

fn meta_json() -> String {
    json!({"name": "fixture", "kind": "image", "latent_t": 1, "latent_h": 2, "latent_w": 4})
        .to_string()
}

fn invalid_message(bytes: &[u8]) -> String {
    match linked_refmod_engine().validate_artifact(bytes) {
        Err(RefModEngineError::InvalidArtifact(message)) => message,
        other => panic!("expected an InvalidArtifact refusal, got {other:?}"),
    }
}

#[test]
fn the_linked_engine_is_available_and_reads_facts_from_a_real_artifact() {
    let engine = linked_refmod_engine();
    engine.ensure_available().unwrap();
    let bytes = engine_artifact("Ada").to_safetensors_bytes();
    let facts = engine.validate_artifact(&bytes).unwrap();
    assert_eq!(
        facts,
        RefModArtifactFacts {
            kind: RefModKind::Image,
            latent_t: 1,
            latent_h: 2,
            latent_w: 4,
            token_count: 2,
            mode: "encode".to_owned(),
            concept_type: "identity".to_owned(),
            name: "Ada".to_owned(),
        }
    );
    // The stored latent comes back exactly as the conditioning carries it.
    let read = read_refmod_artifact(&bytes).unwrap();
    assert_eq!(read.latent.shape(), LATENT_SHAPE);
    assert_eq!(
        read.latent,
        engine_artifact("Ada")
            .latent
            .rounded_to(gen_core::refmod::RefModSourceDtype::F16)
            .unwrap()
    );
}

#[test]
fn the_linked_engine_refuses_untrusted_files_with_actionable_errors() {
    // Not a safetensors file at all.
    assert!(invalid_message(b"RMOD").contains("not a usable RefMod"));
    // A safetensors file that is something else (a LoRA-like tensor, no `latent`).
    let unrelated = raw_safetensors("lora_up.weight", "F16", &[2, 2], &[0; 8], None);
    let message = invalid_message(&unrelated);
    assert!(message.contains("no `latent` tensor"), "{message}");
    // A `latent` in an unsupported dtype.
    let ints = raw_safetensors("latent", "I32", &[1, 24, 1, 2, 4], &[0; 4 * 192], None);
    let message = invalid_message(&ints);
    assert!(message.contains("only F16, BF16 and F32"), "{message}");
    // The wrong channel count for the H3 video VAE.
    let channels = raw_safetensors(
        "latent",
        "F32",
        &[1, 23, 1, 2, 4],
        &[0; 4 * 184],
        Some(meta_json()),
    );
    let message = invalid_message(&channels);
    assert!(message.contains("[1, 24, T, H, W]"), "{message}");
    // A non-finite value.
    let mut payload = vec![0u8; 4 * 192];
    payload[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let nan = raw_safetensors(
        "latent",
        "F32",
        &[1, 24, 1, 2, 4],
        &payload,
        Some(meta_json()),
    );
    let message = invalid_message(&nan);
    assert!(message.contains("must be finite"), "{message}");
    // A valid latent without RefMod metadata.
    let bare = raw_safetensors("latent", "F32", &[1, 24, 1, 2, 4], &[0; 4 * 192], None);
    let message = invalid_message(&bare);
    assert!(message.contains("no RefMod metadata"), "{message}");
}

#[test]
fn the_linked_engine_does_not_extract_outside_a_worker() {
    let request = extract_request();
    let cancel = gen_core::CancelFlag::default();
    let error = linked_refmod_engine()
        .extract(
            &request,
            &RefModExtractHooks {
                cancel: &cancel,
                progress: &|_, _| {},
            },
        )
        .unwrap_err();
    assert!(matches!(error, RefModEngineError::EngineUnavailable(_)));
    assert!(error.to_string().contains("only in a SceneWorks worker"));
}

#[test]
fn the_sceneworks_recipe_maps_one_to_one_onto_the_engine_recipe() {
    let recipe = RefModRecipe {
        mode: "encode".to_owned(),
        short_edge: 768,
        max_tokens: 4096,
        name: "Ada".to_owned(),
        description: "the captain".to_owned(),
        concept_type: "clothing".to_owned(),
        tags: vec!["coat".to_owned()],
    };
    let engine = engine_recipe(&recipe).unwrap();
    assert_eq!(engine.mode, gen_core::refmod::RefModMode::Encode);
    assert_eq!(engine.short_edge, 768);
    assert_eq!(engine.max_tokens, 4096);
    assert_eq!(engine.name, "Ada");
    assert_eq!(engine.description, "the captain");
    assert_eq!(
        engine.concept_type,
        gen_core::refmod::RefModConcept::Clothing
    );
    assert_eq!(engine.tags, vec!["coat".to_owned()]);
    // Every control SceneWorks does not store yet keeps the inference identity preset.
    let preset = gen_core::refmod::RefModRecipe::identity("Ada");
    assert_eq!(engine.canvas, preset.canvas);
    assert_eq!(engine.crop, preset.crop);
    assert_eq!(engine.refine_steps, preset.refine_steps);
    assert_eq!(engine.multiplier, preset.multiplier);
    assert_eq!(engine.dedup_threshold, preset.dedup_threshold);
    // The SceneWorks identity preset is the engine identity preset.
    let identity = engine_recipe(&RefModRecipe {
        name: "Ada".to_owned(),
        ..RefModRecipe::identity_preset()
    })
    .unwrap();
    assert_eq!(identity, preset);
    // The engine recipe round-trips through its stable wire form (what provenance stores).
    let wire = serde_json::to_value(&engine).unwrap();
    assert_eq!(wire["shortEdge"], 768);
    assert_eq!(wire["conceptType"], "clothing");
    let back: gen_core::refmod::RefModRecipe = serde_json::from_value(wire).unwrap();
    assert_eq!(back, engine);
    // A value the engine does not know is refused, never defaulted.
    let unknown = RefModRecipe {
        concept_type: "mood".to_owned(),
        ..recipe
    };
    assert!(matches!(
        engine_recipe(&unknown),
        Err(RefModEngineError::Extraction(_))
    ));
}

fn extract_request() -> RefModExtractRequest {
    RefModExtractRequest {
        sources: vec![RefModExtractSource {
            asset_id: "asset_a".to_owned(),
            path: std::path::PathBuf::from("/data/a.png"),
            sha256: "a".repeat(64),
            width: 64,
            height: 32,
        }],
        recipe: RefModRecipe {
            name: "Ada".to_owned(),
            ..RefModRecipe::identity_preset()
        },
        vae: RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "939557dc".to_owned(),
        },
        vae_snapshot_dir: None,
        backend: "mlx".to_owned(),
        provenance: json!({
            "sourceProjectId": "project_1",
            "sourceAssets": [{"assetId": "asset_a"}],
            "backend": "ignored-duplicate",
        }),
    }
}

#[test]
fn finished_extractions_carry_sceneworks_provenance_and_validate() {
    let request = extract_request();
    let recipe = engine_recipe(&request.recipe).unwrap();
    let mut artifact = engine_artifact("Ada");
    let record = gen_core::refmod::RefModExtractionRecord {
        latent_shape: LATENT_SHAPE.to_vec(),
        tokens: 2,
        sources: 1,
        stacked_frames: 1,
        kept_frames: vec![0],
    };
    artifact.meta.provenance = Some(gen_core::refmod::RefModProvenance {
        backend: Some("mlx".to_owned()),
        extraction: Some(record.clone()),
        ..Default::default()
    });
    let finished = finish_extraction(&request, &recipe, artifact).unwrap();
    assert_eq!(finished.facts.token_count, 2);
    let read = read_refmod_artifact(&finished.artifact).unwrap();
    let provenance = read.meta.provenance.expect("provenance is stamped");
    assert_eq!(provenance.source_fingerprints, vec!["a".repeat(64)]);
    assert_eq!(
        provenance.vae,
        Some(gen_core::refmod::RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "939557dc".to_owned(),
        })
    );
    assert_eq!(
        provenance.engine_revision.as_deref(),
        Some(crate::inference_provenance::INFERENCE_REVISION)
    );
    assert_eq!(provenance.backend.as_deref(), Some("mlx"));
    assert_eq!(provenance.extraction, Some(record));
    assert_eq!(
        provenance.recipe,
        Some(serde_json::to_value(&recipe).unwrap())
    );
    assert_eq!(provenance.extra["sourceProjectId"], "project_1");
    assert!(!provenance.extra.contains_key("backend"));
}

#[test]
fn publication_renames_only_a_validated_artifact() {
    let data = tempfile::tempdir().unwrap();
    let id = "refmod_publish";
    let published =
        publish_refmod_artifact(&FakeEngine, data.path(), id, b"RMOD-bytes", &|| false).unwrap();
    let path = refmod_artifact_path(data.path(), id).unwrap();
    assert_eq!(published.path, path);
    assert_eq!(std::fs::read(&path).unwrap(), b"RMOD-bytes");
    assert_eq!(
        published.sha256,
        crate::hashing::sha256_bytes(b"RMOD-bytes")
    );
    assert_eq!(published.bytes, 10);
    assert_eq!(published.facts, fake_facts());
    // Only the final file remains: no temporary is left beside it.
    let entries: Vec<_> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(
        entries,
        vec![std::ffi::OsString::from("refmod_publish.safetensors")]
    );

    // Idempotent re-publication (a retried job) replaces the bytes at the same path.
    let again =
        publish_refmod_artifact(&FakeEngine, data.path(), id, b"RMOD-retry", &|| false).unwrap();
    assert_eq!(std::fs::read(&again.path).unwrap(), b"RMOD-retry");
}

#[test]
fn invalid_artifact_publishes_nothing() {
    let data = tempfile::tempdir().unwrap();
    let error =
        publish_refmod_artifact(&FakeEngine, data.path(), "refmod_bad", b"garbage", &|| {
            false
        })
        .unwrap_err();
    assert!(matches!(
        error,
        RefModPublishError::Invalid(RefModEngineError::InvalidArtifact(_))
    ));
    assert!(error.to_string().contains("tensor 'latent' is missing"));
    assert!(!data.path().join("refmods/refmod_bad").exists());
}

#[test]
fn cancel_before_rename_publishes_nothing() {
    let data = tempfile::tempdir().unwrap();
    let canceled = AtomicBool::new(true);
    let error =
        publish_refmod_artifact(&FakeEngine, data.path(), "refmod_cancel", b"RMOD", &|| {
            canceled.load(Ordering::Relaxed)
        })
        .unwrap_err();
    assert!(matches!(error, RefModPublishError::Canceled));
    assert!(!data.path().join("refmods/refmod_cancel").exists());
}

#[test]
fn failed_republication_keeps_the_previous_artifact() {
    let data = tempfile::tempdir().unwrap();
    let id = "refmod_keep";
    publish_refmod_artifact(&FakeEngine, data.path(), id, b"RMOD-v1", &|| false).unwrap();
    assert!(publish_refmod_artifact(&FakeEngine, data.path(), id, b"bad", &|| false).is_err());
    let path = refmod_artifact_path(data.path(), id).unwrap();
    assert_eq!(std::fs::read(path).unwrap(), b"RMOD-v1");
}

#[test]
fn load_reads_back_and_validates_a_published_artifact() {
    let data = tempfile::tempdir().unwrap();
    publish_refmod_artifact(&FakeEngine, data.path(), "refmod_ok", b"RMOD-ok", &|| false).unwrap();
    let loaded = load_refmod_artifact(&FakeEngine, data.path(), "refmod_ok").unwrap();
    assert_eq!(loaded.bytes, b"RMOD-ok");
    assert_eq!(loaded.facts, fake_facts());
    assert_eq!(
        loaded.path,
        refmod_artifact_path(data.path(), "refmod_ok").unwrap()
    );
    assert!(matches!(
        load_refmod_artifact(&FakeEngine, data.path(), "refmod_absent"),
        Err(RefModPublishError::Io(_))
    ));
    assert!(matches!(
        load_refmod_artifact(&FakeEngine, data.path(), "../x"),
        Err(RefModPublishError::InvalidId(_))
    ));
    // A file tampered after publication is refused by the same validator.
    std::fs::write(
        refmod_artifact_path(data.path(), "refmod_ok").unwrap(),
        b"garbage",
    )
    .unwrap();
    assert!(matches!(
        load_refmod_artifact(&FakeEngine, data.path(), "refmod_ok"),
        Err(RefModPublishError::Invalid(
            RefModEngineError::InvalidArtifact(_)
        ))
    ));
}

#[test]
fn discard_removes_the_artifact_directory_and_tolerates_absence() {
    let data = tempfile::tempdir().unwrap();
    let id = "refmod_gone";
    publish_refmod_artifact(&FakeEngine, data.path(), id, b"RMOD", &|| false).unwrap();
    discard_refmod_artifact(data.path(), id).unwrap();
    assert!(!data.path().join("refmods").join(id).exists());
    discard_refmod_artifact(data.path(), id).unwrap();
    assert!(discard_refmod_artifact(data.path(), "../x").is_err());
}
