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

/// SW-6062: re-publishing an already-published RefMod stages the new bytes beside it; the artifact
/// changes only when the registrar's digest is committed, and a refused staging is discarded.
#[test]
fn a_republish_is_staged_until_committed() {
    let data = tempfile::tempdir().unwrap();
    let id = "refmod_staged";
    let path = refmod_artifact_path(data.path(), id).unwrap();
    // The first publication of an id is in place.
    let first =
        publish_refmod_artifact_staged(&FakeEngine, data.path(), id, b"RMOD-a", &|| false).unwrap();
    assert!(!first.staged);
    assert_eq!(first.path, path);
    // A second one leaves the artifact as it is.
    let second =
        publish_refmod_artifact_staged(&FakeEngine, data.path(), id, b"RMOD-b", &|| false).unwrap();
    assert!(second.staged);
    assert_eq!(
        second.path,
        refmod_staged_artifact_path(data.path(), id).unwrap()
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"RMOD-a");
    // A commit must name the staged digest.
    assert!(commit_staged_refmod_artifact(data.path(), id, &first.sha256).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"RMOD-a");
    commit_staged_refmod_artifact(data.path(), id, &second.sha256).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"RMOD-b");
    assert!(!second.path.exists());
    // A refused staging is discarded; the artifact is untouched.
    publish_refmod_artifact_staged(&FakeEngine, data.path(), id, b"RMOD-c", &|| false).unwrap();
    discard_staged_refmod_artifact(data.path(), id).unwrap();
    discard_staged_refmod_artifact(data.path(), id).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"RMOD-b");
    assert!(!refmod_staged_artifact_path(data.path(), id)
        .unwrap()
        .exists());
}

/// SW-6062: a crash after the record was stored but before the staged swap leaves the catalog
/// naming the staged bytes; the sweep completes the swap at any age, so the RefMod is installed
/// with matching bytes. A staged file the catalog does not name is still reclaimed when stale.
#[test]
fn the_sweep_rolls_forward_a_swap_a_crash_interrupted() {
    let data = tempfile::tempdir().unwrap();
    let (id, other) = ("refmod_rollforward", "refmod_unrecorded");
    for id in [id, other] {
        publish_refmod_artifact(&FakeEngine, data.path(), id, b"RMOD-old", &|| false).unwrap();
    }
    let staged =
        publish_refmod_artifact_staged(&FakeEngine, data.path(), id, b"RMOD-new", &|| false)
            .unwrap();
    publish_refmod_artifact_staged(&FakeEngine, data.path(), other, b"RMOD-x", &|| false).unwrap();
    let old_sha = crate::hashing::sha256_bytes(b"RMOD-old");
    let catalog: std::collections::HashMap<String, String> = [
        (id.to_owned(), staged.sha256.clone()),
        (other.to_owned(), old_sha),
    ]
    .into();
    // Fresh (an hour's age guard): the swap still completes; nothing stale is removed.
    let report = sweep_refmod_artifacts(
        data.path(),
        &catalog,
        &HashSet::new(),
        Duration::from_secs(3600),
    )
    .unwrap();
    assert_eq!(report.rolled_forward, 1);
    assert_eq!(report.partial_files, 0);
    let artifact = refmod_artifact_path(data.path(), id).unwrap();
    assert_eq!(std::fs::read(&artifact).unwrap(), b"RMOD-new");
    assert_eq!(
        crate::hashing::sha256_file(&artifact).unwrap(),
        staged.sha256
    );
    assert!(!refmod_staged_artifact_path(data.path(), id)
        .unwrap()
        .exists());
    // The unrecorded staging is an ordinary stale partial.
    let report =
        sweep_refmod_artifacts(data.path(), &catalog, &HashSet::new(), Duration::ZERO).unwrap();
    assert_eq!(report.rolled_forward, 0);
    assert_eq!(report.partial_files, 1);
    assert!(!refmod_staged_artifact_path(data.path(), other)
        .unwrap()
        .exists());
    assert_eq!(
        std::fs::read(refmod_artifact_path(data.path(), other).unwrap()).unwrap(),
        b"RMOD-old"
    );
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
    let catalog: std::collections::HashMap<String, String> =
        [("refmod_catalogued".to_owned(), String::new())].into();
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
            orphan_dirs: 1,
            rolled_forward: 0,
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
        extraction: None,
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
        _media: RefModDecodedMedia,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("publication tests never extract")
    }
}

// ---- the creation recipe (SW-6057) ------------------------------------------------------------

use gen_core::refmod::{
    RefModCanvas, RefModConcept, RefModCrop, RefModFrameSnap, RefModMediaKind, RefModMode,
    RefModPlanInput, RefModSourceInfo,
};

/// A recipe with every field moved off both the identity preset and the engine defaults.
fn every_field_recipe() -> RefModRecipe {
    RefModRecipe {
        name: "Ada".to_owned(),
        description: "the captain".to_owned(),
        concept_type: RefModConcept::Clothing,
        tags: vec!["coat".to_owned(), "red".to_owned()],
        mode: RefModMode::Encode,
        short_edge: 768,
        canvas: RefModCanvas::Fixed {
            width: 1024,
            height: 576,
        },
        crop: RefModCrop::Stretch,
        pool_h: 8,
        pool_w: 12,
        latent_frames: 9,
        frame_snap: RefModFrameSnap::Clip17k5,
        refine_steps: 0,
        refine_lr: 0.05,
        multiplier: 3,
        max_tokens: 4096,
        dedup_threshold: 0.1,
        background_retention: 0.25,
    }
}

#[test]
fn omitted_recipe_fields_take_the_identity_preset() {
    assert_eq!(recipe_from_value(None).unwrap(), RefModRecipe::identity(""));
    assert_eq!(
        recipe_from_value(Some(&Value::Null)).unwrap(),
        RefModRecipe::identity("")
    );
    assert_eq!(
        recipe_from_value(Some(&json!({"name": "Ada"}))).unwrap(),
        RefModRecipe::identity("Ada")
    );
    // A SW-6056 recipe (the identity-preset subset) reads as that preset with its fields replaced.
    let legacy = recipe_from_value(Some(&json!({
        "mode": "encode", "shortEdge": 768, "maxTokens": 4096, "name": "Ada",
        "description": "d", "conceptType": "clothing", "tags": ["coat"],
    })))
    .unwrap();
    assert_eq!(
        legacy,
        RefModRecipe {
            short_edge: 768,
            max_tokens: 4096,
            description: "d".to_owned(),
            concept_type: RefModConcept::Clothing,
            tags: vec!["coat".to_owned()],
            ..RefModRecipe::identity("Ada")
        }
    );
    // An empty concept reads as `generic`, as artifact metadata does; upstream mode aliases read.
    let aliased = recipe_from_value(Some(&json!({"conceptType": "", "mode": "pooled"}))).unwrap();
    assert_eq!(aliased.concept_type, RefModConcept::Generic);
    assert_eq!(aliased.mode, RefModMode::Training);
    assert_eq!(
        recipe_from_value(Some(&json!({"mode": "full"})))
            .unwrap()
            .mode,
        RefModMode::Encode
    );
}

#[test]
fn every_recipe_field_round_trips_losslessly_through_the_stored_shape() {
    for recipe in [
        every_field_recipe(),
        RefModRecipe::identity("Ada"),
        RefModRecipe::pooled("Ada"),
        RefModRecipe::refined("Ada"),
    ] {
        let wire = serde_json::to_value(&recipe).unwrap();
        // Every engine field is in the stored object under its stable camelCase name.
        for field in [
            "name",
            "description",
            "conceptType",
            "tags",
            "mode",
            "shortEdge",
            "canvas",
            "crop",
            "poolH",
            "poolW",
            "latentFrames",
            "frameSnap",
            "refineSteps",
            "refineLr",
            "multiplier",
            "maxTokens",
            "dedupThreshold",
            "backgroundRetention",
        ] {
            assert!(wire.get(field).is_some(), "{field} missing from {wire}");
        }
        assert_eq!(recipe_from_value(Some(&wire)).unwrap(), recipe);
        assert_eq!(normalize_recipe(&recipe).unwrap(), recipe);
    }
    let wire = serde_json::to_value(every_field_recipe()).unwrap();
    assert_eq!(
        wire["canvas"],
        json!({"kind": "fixed", "width": 1024, "height": 576})
    );
    assert_eq!(wire["frameSnap"], "clip17k5");
    assert_eq!(wire["crop"], "stretch");
    // An unknown or mistyped field is refused, never dropped or defaulted.
    for bad in [
        json!({"name": "a", "pool": 16}),
        json!({"name": "a", "conceptType": "mood"}),
        json!({"name": "a", "shortEdge": "1024"}),
        json!("encode"),
    ] {
        let error = recipe_from_value(Some(&bad)).unwrap_err();
        assert_eq!(error.field, "recipe", "{bad}");
    }
}

#[test]
fn normalization_sanitizes_text_and_applies_every_engine_bound() {
    let normalized = normalize_recipe(&RefModRecipe {
        tags: vec![" face ".into(), "face".into(), "".into(), "studio".into()],
        description: "  portrait set ".into(),
        ..RefModRecipe::identity("  Ada / Lovelace  ")
    })
    .unwrap();
    assert_eq!(normalized.name, "Ada _ Lovelace");
    assert_eq!(
        normalized.tags,
        vec!["face".to_owned(), "studio".to_owned()]
    );
    assert_eq!(normalized.description, "portrait set");
    let base = RefModRecipe::identity("ok");
    let cases = [
        (
            RefModRecipe {
                name: "   ".into(),
                ..base.clone()
            },
            "recipe.name",
            "required",
        ),
        (
            RefModRecipe {
                name: "x".repeat(REFMOD_MAX_NAME_CHARS + 1),
                ..base.clone()
            },
            "recipe.name",
            "at most",
        ),
        (
            RefModRecipe {
                short_edge: 1000,
                ..base.clone()
            },
            "recipe",
            "shortEdge",
        ),
        (
            RefModRecipe {
                max_tokens: 70_000,
                ..base.clone()
            },
            "recipe",
            "maxTokens",
        ),
        (
            RefModRecipe {
                pool_h: 3,
                ..base.clone()
            },
            "recipe",
            "poolH",
        ),
        (
            RefModRecipe {
                latent_frames: 0,
                ..base.clone()
            },
            "recipe",
            "latentFrames",
        ),
        (
            RefModRecipe {
                refine_lr: 0.0,
                ..base.clone()
            },
            "recipe",
            "refineLr",
        ),
        (
            RefModRecipe {
                multiplier: 11,
                ..base.clone()
            },
            "recipe",
            "multiplier",
        ),
        (
            RefModRecipe {
                background_retention: 1.5,
                ..base.clone()
            },
            "recipe",
            "backgroundRetention",
        ),
        (
            RefModRecipe {
                mode: RefModMode::Training,
                canvas: RefModCanvas::Fixed {
                    width: 512,
                    height: 512,
                },
                ..base.clone()
            },
            "recipe",
            "fixed canvas",
        ),
        (
            RefModRecipe {
                tags: vec!["x".repeat(65)],
                ..base.clone()
            },
            "recipe",
            "longer than",
        ),
    ];
    for (index, (recipe, field, needle)) in cases.into_iter().enumerate() {
        let error = normalize_recipe(&recipe).unwrap_err();
        assert_eq!(error.field, field, "case {index}: {}", error.message);
        assert!(
            error.message.contains(needle),
            "case {index}: {}",
            error.message
        );
    }
    // A preview or saved preset may be unnamed; every other bound still applies.
    assert_eq!(
        preview_recipe(&RefModRecipe::identity("")).unwrap().name,
        ""
    );
    assert!(preview_recipe(&RefModRecipe {
        short_edge: 100,
        ..RefModRecipe::identity("")
    })
    .is_err());
}

#[test]
fn built_in_presets_and_concepts_come_from_the_engine() {
    let presets = builtin_refmod_presets();
    let ids: Vec<&str> = presets.iter().map(|preset| preset.id).collect();
    assert_eq!(
        ids,
        ["builtin_identity", "builtin_pooled", "builtin_refined"]
    );
    assert_eq!(presets[0].recipe, RefModRecipe::identity(""));
    assert_eq!(presets[1].recipe, RefModRecipe::pooled(""));
    assert_eq!(presets[2].recipe, RefModRecipe::refined(""));
    assert_eq!(presets[0].recipe.short_edge, 1024);
    assert_eq!(presets[0].recipe.max_tokens, 8192);
    let concepts = refmod_concepts();
    assert_eq!(concepts.len(), RefModConcept::ALL.len());
    for (entry, concept) in concepts.iter().zip(RefModConcept::ALL) {
        assert_eq!(entry["id"], concept.as_str());
        assert_eq!(entry["description"], concept.upstream_description());
        assert_eq!(
            entry["id"]
                .as_str()
                .unwrap()
                .parse::<RefModConcept>()
                .unwrap(),
            concept
        );
    }
    assert_eq!(
        concepts[1]["description"],
        "a specific person/character — use mode=\"encode\" for this"
    );
}

// ---- inputs and the plan (SW-6057) ------------------------------------------------------------

fn still(label: &str, width: u32, height: u32) -> RefModPlanInput {
    RefModPlanInput::Media(RefModSourceInfo {
        label: label.to_owned(),
        kind: RefModMediaKind::Image,
        width,
        height,
        frames: 1,
        fps: None,
    })
}

fn clip(label: &str, width: u32, height: u32, frames: usize) -> RefModPlanInput {
    RefModPlanInput::Media(RefModSourceInfo {
        label: label.to_owned(),
        kind: RefModMediaKind::Video,
        width,
        height,
        frames,
        fps: Some(24.0),
    })
}

#[test]
fn the_plan_reports_exclusions_frame_decisions_and_tokens_without_a_model() {
    let inputs = vec![
        still("a.png", 1024, 1024),
        RefModPlanInput::Unreadable {
            label: "broken.mp4".to_owned(),
            reason: "no video stream".to_owned(),
        },
        clip("walk.mp4", 1920, 1080, 120),
    ];
    let recipe = RefModRecipe::identity("Ada");
    let plan = plan_refmod(&inputs, gen_core::refmod::RefModMaskLayout::None, &recipe).unwrap();
    assert_eq!(plan.sources.len(), 2);
    assert_eq!(plan.excluded.len(), 1);
    assert_eq!(plan.excluded[0].input_index, 1);
    assert!(plan.excluded[0].reason.contains("no video stream"));
    // Encode mode samples `latentFrames` (16) frames from the clip and centre-crops it onto the
    // first source's canvas.
    let walk = &plan.sources[1];
    assert_eq!(walk.kind, RefModMediaKind::Video);
    assert!(walk.frame_indices.len() <= 16);
    assert!(walk.crop.is_some());
    assert_eq!(plan.image_count, 1);
    assert_eq!(plan.video_count, 1);
    assert!(plan.estimated_tokens > 0);
    assert!(plan.estimated_tokens <= 8192);
    assert_eq!(plan.latent_shape[0], 24);
    // Training mode pools to the aspect grid of source 0.
    let pooled = plan_refmod(
        &inputs,
        gen_core::refmod::RefModMaskLayout::None,
        &RefModRecipe::pooled("Ada"),
    )
    .unwrap();
    assert_eq!(pooled.pool_grid, Some([16, 16]));
    // Oversize and empty inputs are refused by the engine bound, naming the source.
    let oversize = plan_refmod(
        &[still("huge.png", 20_000, 10)],
        gen_core::refmod::RefModMaskLayout::None,
        &recipe,
    )
    .unwrap_err();
    assert!(
        oversize.message.contains("huge.png"),
        "{}",
        oversize.message
    );
    let all_unreadable = plan_refmod(
        &[RefModPlanInput::Unreadable {
            label: "x".to_owned(),
            reason: "gone".to_owned(),
        }],
        gen_core::refmod::RefModMaskLayout::None,
        &recipe,
    )
    .unwrap_err();
    assert!(all_unreadable.message.contains("could be read"));
    // A per-source mask list must match the included sources.
    let masks = plan_refmod(
        &inputs,
        gen_core::refmod::RefModMaskLayout::PerSource { count: 3 },
        &recipe,
    )
    .unwrap_err();
    assert!(
        masks.message.contains("3 masks for 2 sources"),
        "{}",
        masks.message
    );
}

#[test]
fn the_sources_spec_is_checked_before_any_filesystem_access() {
    let spec = |value: Value| serde_json::from_value::<RefModSourcesSpec>(value);
    let ok = spec(json!({
        "inputs": [
            {"kind": "asset", "assetId": "asset_a"},
            {"kind": "dataset", "datasetId": "ds_1"},
            {"kind": "dataset", "datasetId": "ds_2", "itemIds": ["item_3", "item_1"]},
            {"kind": "folder", "path": "refs/ada"},
        ],
        "mask": {"kind": "perSource", "assetIds": ["m1", "m2"]},
        "load": {"maxFrames": 48, "gifFrames": "all"},
    }))
    .unwrap();
    ok.validate().unwrap();
    assert_eq!(ok.load.max_frames, 48);
    assert_eq!(ok.load.max_items, 32);
    assert_eq!(
        ok.mask.as_ref().unwrap().layout(2),
        gen_core::refmod::RefModMaskLayout::PerSource { count: 2 }
    );
    // Dataset subject masks take no ids: one mask per readable source.
    let subject = spec(json!({
        "inputs": [{"kind": "dataset", "datasetId": "ds_1"}],
        "mask": {"kind": "datasetSubjectMasks"},
    }))
    .unwrap();
    subject.validate().unwrap();
    assert_eq!(
        subject.mask.as_ref().unwrap().layout(5),
        gen_core::refmod::RefModMaskLayout::PerSource { count: 5 }
    );
    assert!(spec(json!({
        "inputs": [{"kind": "dataset", "datasetId": "ds_1"}],
        "mask": {"kind": "datasetSubjectMasks", "assetIds": ["m"]},
    }))
    .is_err());
    // Unknown fields and kinds are refused.
    assert!(spec(json!({"inputs": [{"kind": "url", "url": "http://x"}]})).is_err());
    assert!(spec(json!({"inputs": [{"kind": "asset", "assetId": "a", "x": 1}]})).is_err());
    assert!(spec(json!({"inputs": [], "extra": true})).is_err());
    for (value, field) in [
        (json!({"inputs": []}), "inputs"),
        (
            json!({"inputs": [{"kind": "asset", "assetId": " "}]}),
            "inputs",
        ),
        // No chosen item is not "every item"; a repeated one would not be encoded twice.
        (
            json!({"inputs": [{"kind": "dataset", "datasetId": "ds_1", "itemIds": []}]}),
            "inputs",
        ),
        (
            json!({"inputs": [{"kind": "dataset", "datasetId": "ds_1", "itemIds": [" "]}]}),
            "inputs",
        ),
        (
            json!({"inputs": [{"kind": "dataset", "datasetId": "ds_1", "itemIds": ["a", "a"]}]}),
            "inputs",
        ),
        (
            json!({"inputs": [{"kind": "folder", "path": "../outside"}]}),
            "inputs",
        ),
        (
            json!({"inputs": [{"kind": "folder", "path": "/abs"}]}),
            "inputs",
        ),
        (
            json!({"inputs": [{"kind": "folder", "path": ".hidden/x"}]}),
            "inputs",
        ),
        (
            json!({"inputs": [{"kind": "asset", "assetId": "a"}], "mask": {"kind": "perSource", "assetIds": []}}),
            "mask",
        ),
        (
            json!({"inputs": [{"kind": "asset", "assetId": "a"}], "load": {"maxEdge": 1000}}),
            "load",
        ),
        (
            json!({"inputs": [{"kind": "asset", "assetId": "a"}], "load": {"maxItems": 0}}),
            "load",
        ),
    ] {
        let parsed = spec(value.clone()).unwrap();
        assert_eq!(parsed.validate().unwrap_err().field, field, "{value}");
    }
    let too_many = RefModSourcesSpec {
        inputs: (0..=gen_core::refmod::REFMOD_MAX_SOURCES)
            .map(|index| RefModInput::Asset {
                asset_id: format!("asset_{index}"),
            })
            .collect(),
        mask: None,
        load: Default::default(),
    };
    assert!(too_many.validate().is_err());
}

#[test]
fn source_formats_follow_mime_type_and_upstream_extensions() {
    use RefModSourceFormat::*;
    for (asset, format) in [
        (json!({"file": {"mimeType": "image/png"}}), Some(Image)),
        (json!({"file": {"mimeType": "image/gif"}}), Some(Gif)),
        (json!({"file": {"mimeType": "video/mp4"}}), Some(Video)),
        (json!({"type": "frame"}), Some(Image)),
        (json!({"type": "video"}), Some(Video)),
        (json!({"file": {"path": "a/b.WEBM"}}), Some(Video)),
        (
            json!({"file": {"mimeType": "audio/wav"}, "type": "audio"}),
            None,
        ),
    ] {
        assert_eq!(RefModSourceFormat::from_asset(&asset), format, "{asset}");
    }
    assert_eq!(RefModSourceFormat::from_name("x.JPEG"), Some(Image));
    assert_eq!(RefModSourceFormat::from_name("x.txt"), None);
    let all = gen_core::refmod::RefModFolderOptions {
        gif_frames: gen_core::refmod::RefModGifFrames::All,
        ..Default::default()
    };
    assert!(Gif.decodes_frames(&all));
    assert!(!Gif.decodes_frames(&Default::default()));
    assert!(Video.decodes_frames(&Default::default()));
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

/// SW-7370: RefMods record the H3 video VAE whichever model's encoder made them. That holds only for
/// the two revisions whose encoder tensors were compared byte for byte (118 tensors, 721,351,552
/// bytes, aggregate sha256 3625ad766d2c…b239e90 on both sides). A pin that moves needs the comparison
/// again: the inference proof `real_weight_refmod_extraction_is_identical_from_the_h3_image_encoder`.
#[test]
fn the_catalog_pins_the_two_encoders_that_were_compared() {
    let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let compared = [
        (
            "MiniMaxAI/MiniMax-H3",
            "939557dc319dd91227e30195a763f272ba7f8765",
        ),
        (
            "MiniMaxAI/MiniMax-H3-Image",
            "492fd8c4eca666f1085f57e30738c1e0d86b3439",
        ),
    ];
    for (source, (repo, revision)) in REFMOD_ENCODER_SOURCES.iter().zip(compared) {
        let entry = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == source.model_id)
            .unwrap();
        let rows: Vec<_> = entry["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["componentId"] == source.component_id)
            .collect();
        assert!(!rows.is_empty(), "{}", source.model_id);
        for row in rows {
            assert_eq!(row["repo"], repo, "{}", source.model_id);
            assert_eq!(
                row["revision"], revision,
                "{}: compare the encoder tensors of the new revision before moving this pin",
                source.model_id
            );
        }
    }
}

/// SW-7370: a payload without `encoder` loads the H3 video VAE itself (every job queued before this
/// choice existed); an `encoder` must be one of the catalog's encoder sources.
#[test]
fn the_payload_names_the_encoder_it_loads() {
    let vae = RefModVaeIdentity {
        repo: "MiniMaxAI/MiniMax-H3".into(),
        revision: "939557dc".into(),
    };
    let encoder = |payload: Value| refmod_encoder_from_payload(payload.as_object().unwrap(), &vae);
    let video = RefModEncoder {
        model: REFMOD_MODEL_ID.into(),
        repo: vae.repo.clone(),
        revision: vae.revision.clone(),
    };
    assert_eq!(encoder(json!({})).unwrap(), video);
    assert_eq!(encoder(json!({"encoder": null})).unwrap(), video);
    let image = RefModEncoder {
        model: "minimax_h3_image".into(),
        repo: "MiniMaxAI/MiniMax-H3-Image".into(),
        revision: "492fd8c4".into(),
    };
    assert_eq!(encoder(json!({"encoder": image})).unwrap(), image);
    for refused in [
        json!({"encoder": {"model": "krea_2_turbo", "repo": "a/b", "revision": "c"}}),
        json!({"encoder": {"model": "minimax_h3_image"}}),
        json!({"encoder": "minimax_h3_image"}),
    ] {
        assert_eq!(encoder(refused).unwrap_err().field, "encoder");
    }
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
            extraction: None,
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
            RefModDecodedMedia {
                sources: Vec::new(),
                mask: None,
            },
            &RefModExtractHooks {
                cancel: &cancel,
                progress: &|_, _| {},
            },
        )
        .unwrap_err();
    assert!(matches!(error, RefModEngineError::EngineUnavailable(_)));
    assert!(error.to_string().contains("only in a SceneWorks worker"));
}

fn extract_request() -> RefModExtractRequest {
    let recipe = RefModRecipe::identity("Ada");
    let info = RefModSourceInfo {
        label: "a.png".to_owned(),
        kind: RefModMediaKind::Image,
        width: 64,
        height: 32,
        frames: 1,
        fps: None,
    };
    let plan = plan_refmod(
        &[RefModPlanInput::Media(info.clone())],
        gen_core::refmod::RefModMaskLayout::None,
        &recipe,
    )
    .unwrap();
    RefModExtractRequest {
        sources: vec![RefModExtractSource {
            label: "a.png".to_owned(),
            origin: RefModSourceOrigin::Asset {
                asset_id: "asset_a".to_owned(),
            },
            path: std::path::PathBuf::from("/data/a.png"),
            sha256: "a".repeat(64),
            format: RefModSourceFormat::Image,
            probe: RefModProbe {
                original: RefModMediaGeometry {
                    width: 64,
                    height: 32,
                    frames: 1,
                    fps: None,
                },
                frames_estimated: false,
                frame_indices: vec![0],
                decode_width: 64,
                decode_height: 32,
                info,
            },
        }],
        mask: None,
        recipe,
        plan,
        vae: RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "939557dc".to_owned(),
        },
        encoder: RefModEncoder {
            model: REFMOD_MODEL_ID.to_owned(),
            repo: "MiniMaxAI/MiniMax-H3".to_owned(),
            revision: "939557dc".to_owned(),
        },
        vae_snapshot_dir: None,
        backend: "mlx".to_owned(),
        provenance: json!({
            "sourceProjectId": "project_1",
            "sources": [{"label": "a.png"}],
            "backend": "ignored-duplicate",
        }),
    }
}

#[test]
fn finished_extractions_carry_sceneworks_provenance_and_validate() {
    let request = extract_request();
    let recipe = request.recipe.clone();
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
    let finished = finish_extraction(&request, artifact).unwrap();
    // The facts carry the extractor's record of the actual geometry and tokens.
    assert_eq!(finished.facts.extraction, Some(record.clone()));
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
