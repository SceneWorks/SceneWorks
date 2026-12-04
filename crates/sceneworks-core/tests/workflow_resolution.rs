//! Contract tests for the cross-install resolution report (sc-15950, epic 15945).
//!
//! The load-bearing ones are [`a_catalog_known_but_absent_model_is_installable_not_missing`]
//! (the actionable middle case the story is built around), [`nothing_is_ever_substituted`] (a
//! requirement that does not resolve is NEVER swapped for something that does), and
//! [`an_omitted_collection_withholds_one_click_replay`] (a recipe whose `loras` were dropped is
//! not a recipe with no LoRAs).

use sceneworks_core::project_store::IMPORTED_WORKFLOW_KEY;
use sceneworks_core::workflow_resolution::{
    build_resolution_report, CatalogEntry, InstallAction, LoraMatchedBy, RequirementState,
    StaticCatalogs, StyleField, INERT_STYLE_PRESETS,
};
use sceneworks_core::workflow_share::{
    parse_workflow_share, parse_workflow_share_json, WorkflowShare, OMITTED_LORAS, OMITTED_POSES,
};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A parsed envelope built from `overrides` merged onto a minimal valid body, so every test
/// exercises the SAME reduction the reader applies to a stranger's PNG rather than a hand-built
/// struct the parser would have rejected.
fn envelope(overrides: Value) -> WorkflowShare {
    let mut body = json!({
        "sceneworksWorkflow": "image",
        "schemaVersion": 1,
        "producer": { "name": "SceneWorks", "url": "https://example.invalid", "version": "0.8.1" },
        "mode": "text_to_image",
        "model": "krea_2_turbo",
        "prompt": "a lighthouse in heavy fog",
    });
    let object = body.as_object_mut().expect("fixture body is an object");
    for (key, value) in overrides
        .as_object()
        .expect("overrides is an object")
        .clone()
    {
        object.insert(key, value);
    }
    parse_workflow_share(&body).expect("the fixture envelope parses")
}

/// A catalog in which the fixture model is installed and nothing else is known.
fn model_installed() -> StaticCatalogs {
    StaticCatalogs {
        models: vec![CatalogEntry::new("krea_2_turbo")
            .with_name("Krea 2 Turbo")
            .installed()],
        ..StaticCatalogs::default()
    }
}

fn download_action(path: &str) -> InstallAction {
    InstallAction {
        method: "POST".to_owned(),
        path: path.to_owned(),
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

#[test]
fn an_installed_catalog_model_resolves() {
    let report = build_resolution_report(&envelope(json!({})), &model_installed());
    assert_eq!(report.model.state, RequirementState::Resolved);
    assert_eq!(report.model.slug, "krea_2_turbo");
    assert_eq!(report.model.catalog_id.as_deref(), Some("krea_2_turbo"));
    assert_eq!(report.model.name.as_deref(), Some("Krea 2 Turbo"));
    assert!(report.model.install.is_none(), "nothing to install");
    assert!(report.runnable, "a fully resolved recipe runs here");
    assert_eq!(report.input_images_required, 0);
    assert!(
        report.one_click_replayable(),
        "a resolved, input-free recipe replays in one click"
    );
}

#[test]
fn a_catalog_known_but_absent_model_is_installable_not_missing() {
    // The middle case the story is built around: a cache-only resolver never auto-downloads, so
    // "in the catalog" and "on disk" are different answers — and the middle one must be ACTIONABLE.
    let catalogs = StaticCatalogs {
        models: vec![CatalogEntry::new("krea_2_turbo")
            .with_name("Krea 2 Turbo")
            .with_install(download_action("/api/v1/models/krea_2_turbo/download"))],
        ..StaticCatalogs::default()
    };
    let report = build_resolution_report(&envelope(json!({})), &catalogs);
    assert_eq!(report.model.state, RequirementState::Installable);
    assert_ne!(
        report.model.state,
        RequirementState::Missing,
        "a model the catalog knows is not missing"
    );
    assert_eq!(
        report
            .model
            .install
            .as_ref()
            .map(|action| action.path.as_str()),
        Some("/api/v1/models/krea_2_turbo/download"),
        "the actionable middle case must name the flow that fetches it"
    );
    assert!(
        !report.runnable,
        "a model that is not on disk cannot be run here"
    );
    assert!(!report.one_click_replayable());
}

#[test]
fn a_model_the_catalog_does_not_know_is_missing_and_names_the_slug() {
    let report = build_resolution_report(&envelope(json!({})), &StaticCatalogs::default());
    assert_eq!(report.model.state, RequirementState::Missing);
    assert_eq!(report.model.slug, "krea_2_turbo");
    assert!(report.model.catalog_id.is_none());
    assert!(report.model.install.is_none());
    assert!(
        report.model.detail.contains("krea_2_turbo"),
        "the sentence must name what could not be resolved: {}",
        report.model.detail
    );
}

#[test]
fn a_catalog_known_model_with_no_install_flow_is_missing_rather_than_falsely_actionable() {
    // An entry the catalog knows but cannot fetch (a `downloadable: false` row, an external
    // ComfyUI base that vanished). Reporting it as installable would offer a button that
    // cannot work, which is its own kind of silent substitution.
    let catalogs = StaticCatalogs {
        models: vec![CatalogEntry::new("krea_2_turbo").with_name("Krea 2 Turbo")],
        ..StaticCatalogs::default()
    };
    let report = build_resolution_report(&envelope(json!({})), &catalogs);
    assert_eq!(report.model.state, RequirementState::Missing);
    assert!(report.model.install.is_none());
    assert_eq!(
        report.model.catalog_id.as_deref(),
        Some("krea_2_turbo"),
        "the catalog match is still reported, only the action is not"
    );
}

#[test]
fn nothing_is_ever_substituted() {
    // One model in the catalog, installed, and it is NOT the one the envelope names. The report
    // must not reach for it — no default model, no nearest match, no quiet success.
    let catalogs = StaticCatalogs {
        models: vec![CatalogEntry::new("z_image_turbo")
            .with_name("Z-Image Turbo")
            .installed()],
        loras: vec![CatalogEntry::new("film_grain")
            .with_name("Film Grain")
            .installed()],
        styles: vec![CatalogEntry::new("ghibli-style")],
        ..StaticCatalogs::default()
    };
    let share = envelope(json!({
        "loras": [{ "name": "Aurora Portrait", "weight": 0.8 }],
        "styleId": "akira-style",
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.model.state, RequirementState::Missing);
    assert_eq!(report.model.slug, "krea_2_turbo");
    assert!(report.model.catalog_id.is_none());
    assert_eq!(report.loras.len(), 1);
    assert_eq!(report.loras[0].state, RequirementState::Missing);
    assert!(report.loras[0].catalog_id.is_none());
    assert!(report.loras[0].matched_by.is_none());
    assert_eq!(report.styles.len(), 1);
    assert_eq!(report.styles[0].state, RequirementState::Missing);
    assert!(!report.runnable);
}

// ---------------------------------------------------------------------------
// LoRAs
// ---------------------------------------------------------------------------

#[test]
fn a_lora_matches_by_hugging_face_repo_id() {
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain")
            .with_name("Film Grain (local rename)")
            .with_repo("acme/film-grain")
            .installed()],
        ..model_installed()
    };
    let share = envelope(json!({
        "loras": [{ "name": "Whatever the sender called it", "repo": "acme/film-grain", "weight": 0.6 }],
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras.len(), 1);
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert_eq!(report.loras[0].matched_by, Some(LoraMatchedBy::Repo));
    assert_eq!(report.loras[0].catalog_id.as_deref(), Some("film_grain"));
    assert_eq!(report.loras[0].weight, Some(0.6));
    assert!(report.runnable);
}

#[test]
fn a_lora_matches_by_name_when_the_envelope_carried_no_repo() {
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain")
            .with_name("Film Grain")
            .installed()],
        ..model_installed()
    };
    let share = envelope(json!({ "loras": [{ "name": "Film Grain" }] }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert_eq!(report.loras[0].matched_by, Some(LoraMatchedBy::Name));
    assert_eq!(report.loras[0].catalog_id.as_deref(), Some("film_grain"));
}

#[test]
fn a_lora_hash_matches_exact_bytes_before_repo_or_name() {
    let hash = "1111111111111111111111111111111111111111111111111111111111111111";
    let catalogs = StaticCatalogs {
        loras: vec![
            CatalogEntry::new("wrong-name-match")
                .with_name("Film Grain")
                .with_repo("acme/film-grain")
                .installed(),
            CatalogEntry::new("exact-bytes")
                .with_name("Renamed identical file")
                .with_hash(hash)
                .installed(),
        ],
        ..model_installed()
    };
    let share = envelope(json!({
        "loras": [{
            "name": "Film Grain",
            "repo": "acme/film-grain",
            "weight": 0.6,
            "hash": hash
        }]
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert_eq!(report.loras[0].matched_by, Some(LoraMatchedBy::Hash));
    assert_eq!(report.loras[0].catalog_id.as_deref(), Some("exact-bytes"));
}

#[test]
fn an_unknown_lora_hash_never_falls_back_to_a_same_named_file() {
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("different-bytes")
            .with_name("Film Grain")
            .with_repo("acme/film-grain")
            .with_hash("2222222222222222222222222222222222222222222222222222222222222222")
            .installed()],
        ..model_installed()
    };
    let share = envelope(json!({
        "loras": [{
            "name": "Film Grain",
            "repo": "acme/film-grain",
            "weight": 0.6,
            "hash": "3333333333333333333333333333333333333333333333333333333333333333"
        }]
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras[0].state, RequirementState::Missing);
    assert_eq!(report.loras[0].matched_by, None);
    assert_eq!(report.loras[0].catalog_id, None);
    assert!(report.loras[0].detail.contains("stays unresolved"));
    assert!(!report.runnable);
}

#[test]
fn a_name_match_ignores_case_and_separators() {
    // "Film Grain" / "film-grain" / "film_grain" are one name — a display name typed on one
    // install and a catalog id slugged on another are the same LoRA, and refusing to see that
    // would report a resolvable LoRA as user-trained.
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain")
            .with_name("Film  Grain")
            .installed()],
        ..model_installed()
    };
    for sent in ["film-grain", "FILM GRAIN", "Film_Grain", "film grain"] {
        let share = envelope(json!({ "loras": [{ "name": sent }] }));
        let report = build_resolution_report(&share, &catalogs);
        assert_eq!(
            report.loras[0].state,
            RequirementState::Resolved,
            "`{sent}` must match the catalog name"
        );
    }
}

#[test]
fn a_name_match_also_accepts_the_catalog_id() {
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain").installed()],
        ..model_installed()
    };
    let share = envelope(json!({ "loras": [{ "name": "film_grain" }] }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert_eq!(report.loras[0].matched_by, Some(LoraMatchedBy::Name));
}

#[test]
fn a_repo_match_wins_over_a_name_match() {
    // A repo id is unambiguous and a display name is not, so the repo is tried first.
    let catalogs = StaticCatalogs {
        loras: vec![
            CatalogEntry::new("by_name")
                .with_name("Film Grain")
                .installed(),
            CatalogEntry::new("by_repo")
                .with_name("Something else entirely")
                .with_repo("acme/film-grain")
                .installed(),
        ],
        ..model_installed()
    };
    let share = envelope(json!({
        "loras": [{ "name": "Film Grain", "repo": "acme/film-grain" }],
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras[0].catalog_id.as_deref(), Some("by_repo"));
    assert_eq!(report.loras[0].matched_by, Some(LoraMatchedBy::Repo));
}

fn two_adapters_off_one_pack() -> Vec<CatalogEntry> {
    vec![
        CatalogEntry::new("pack_union")
            .with_name("Union")
            .with_repo("acme/pack")
            .installed(),
        CatalogEntry::new("pack_hdr")
            .with_name("HDR")
            .with_repo("acme/pack")
            .installed(),
    ]
}

#[test]
fn a_repo_two_local_adapters_share_lets_the_name_say_which_of_those_two() {
    // sc-15952. `loras[].source.file` does not travel, so an envelope naming a repo that TWO
    // locally-installed adapters came out of cannot say which the sender used FROM THE REPO ALONE.
    // But both parties installing the same multi-adapter pack is the ordinary way a repo becomes
    // ambiguous, and it is precisely the case where the two installs' display names agree — so the
    // name breaks the tie among those two rows, and the recipe the envelope named exactly is
    // replayed exactly.
    let catalogs = StaticCatalogs {
        loras: two_adapters_off_one_pack(),
        ..model_installed()
    };
    let share = envelope(json!({
        "loras": [{ "name": "Union", "repo": "acme/pack", "weight": 0.8 }],
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras.len(), 1, "the entry is listed, never dropped");
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert_eq!(report.loras[0].catalog_id.as_deref(), Some("pack_union"));
    assert_eq!(report.loras[0].matched_by, Some(LoraMatchedBy::Name));
    assert!(report.runnable);
}

#[test]
fn a_repo_two_local_adapters_share_confines_the_name_pass_to_those_two() {
    // The half that must NOT loosen. The repo narrowed the answer to the pack's own rows; a name
    // matching none of them may not reach across the catalog for a row from another repo, because
    // that is the weaker key overruling the stronger one. Unresolved and NAMED, never guessed.
    let mut loras = two_adapters_off_one_pack();
    loras.push(
        CatalogEntry::new("film_grain")
            .with_name("Film Grain")
            .with_repo("other/pack")
            .installed(),
    );
    let catalogs = StaticCatalogs {
        loras,
        ..model_installed()
    };
    let share = envelope(json!({
        "loras": [{ "name": "Film Grain", "repo": "acme/pack", "weight": 0.8 }],
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras.len(), 1, "the entry is listed, never dropped");
    assert_eq!(report.loras[0].state, RequirementState::Missing);
    assert!(
        report.loras[0].catalog_id.is_none(),
        "no adapter may be presented as the answer: {:?}",
        report.loras[0]
    );
    assert!(report.loras[0].matched_by.is_none());
    assert!(
        report.loras[0].detail.contains("acme/pack"),
        "the sentence must name the repo: {}",
        report.loras[0].detail
    );
    assert!(!report.runnable);
}

#[test]
fn a_repo_nothing_here_carries_still_falls_through_to_the_name_pass() {
    // The guard above is scoped to AMBIGUITY. A repo this install simply does not know must still
    // let a display-name match resolve — that is how a locally-imported copy of a shared LoRA is
    // found at all, and narrowing it would report half the resolvable LoRAs as user-trained.
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain")
            .with_name("Film Grain")
            .installed()],
        ..model_installed()
    };
    let share = envelope(json!({
        "loras": [{ "name": "Film Grain", "repo": "acme/never-heard-of-it" }],
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert_eq!(report.loras[0].matched_by, Some(LoraMatchedBy::Name));
    assert_eq!(report.loras[0].catalog_id.as_deref(), Some("film_grain"));
}

#[test]
fn an_unresolvable_lora_is_listed_rather_than_dropped() {
    // A user-trained LoRA is the EXPECTED unresolvable case. Dropping the entry would make the
    // report claim a recipe with no LoRAs, which is the silent-loss failure this epic exists for.
    let share = envelope(json!({
        "loras": [
            { "name": "Aurora Portrait v3", "weight": 0.9 },
            { "repo": "someone/private-style" },
        ],
    }));
    let report = build_resolution_report(&share, &model_installed());
    assert_eq!(
        report.loras.len(),
        2,
        "both entries survive into the report"
    );
    assert!(report
        .loras
        .iter()
        .all(|lora| lora.state == RequirementState::Missing));
    assert!(
        report.loras[0].detail.contains("Aurora Portrait v3"),
        "the sentence names the LoRA: {}",
        report.loras[0].detail
    );
    assert!(
        report.loras[1].detail.contains("someone/private-style"),
        "a repo-only entry is named by its repo: {}",
        report.loras[1].detail
    );
    assert!(!report.runnable);
}

#[test]
fn a_catalog_known_but_uninstalled_lora_is_installable() {
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain")
            .with_name("Film Grain")
            .with_repo("acme/film-grain")
            .with_install(download_action("/api/v1/loras/film_grain/download"))],
        ..model_installed()
    };
    let share = envelope(json!({ "loras": [{ "repo": "acme/film-grain" }] }));
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.loras[0].state, RequirementState::Installable);
    assert_eq!(
        report.loras[0]
            .install
            .as_ref()
            .map(|action| action.path.as_str()),
        Some("/api/v1/loras/film_grain/download")
    );
}

// ---------------------------------------------------------------------------
// Ambiguity resolves to NOTHING
// ---------------------------------------------------------------------------

#[test]
fn a_name_that_is_another_rows_id_resolves_to_the_row_actually_called_that() {
    // The reviewer's reproduction, verbatim. Row A's ID is row B's NAME, both installed. A single
    // `name || id` predicate evaluated by `Iterator::find` returned row A — so an envelope naming
    // "Film Grain" resolved to `film_grain`/"Vintage Filmstock", reported it as installed, and
    // offered a one-click replay with an adapter the file never named.
    let catalogs = StaticCatalogs {
        loras: vec![
            CatalogEntry::new("film_grain")
                .with_name("Vintage Filmstock")
                .installed(),
            CatalogEntry::new("vintage_1")
                .with_name("Film Grain")
                .installed(),
        ],
        ..model_installed()
    };
    let report = build_resolution_report(
        &envelope(json!({ "loras": [{ "name": "Film Grain" }] })),
        &catalogs,
    );
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert_eq!(
        report.loras[0].catalog_id.as_deref(),
        Some("vintage_1"),
        "the display-name pass runs first, so the row CALLED `Film Grain` wins"
    );
    assert!(
        !report.loras[0].detail.contains("Vintage Filmstock"),
        "the sentence must not name an adapter the envelope never did: {}",
        report.loras[0].detail
    );
}

#[test]
fn a_name_two_installed_rows_both_claim_is_reported_missing_rather_than_guessed() {
    // Two rows are genuinely called the same thing. There is no honest way to pick one, so the
    // entry is NAMED as unresolved instead of resolved to a coin flip.
    let catalogs = StaticCatalogs {
        loras: vec![
            CatalogEntry::new("film_grain_v1")
                .with_name("Film Grain")
                .installed(),
            CatalogEntry::new("film_grain_v2")
                .with_name("film-grain")
                .installed(),
        ],
        ..model_installed()
    };
    let report = build_resolution_report(
        &envelope(json!({ "loras": [{ "name": "Film Grain", "weight": 0.7 }] })),
        &catalogs,
    );
    assert_eq!(report.loras.len(), 1, "the entry is listed, never dropped");
    assert_eq!(report.loras[0].state, RequirementState::Missing);
    assert!(report.loras[0].catalog_id.is_none());
    assert!(report.loras[0].matched_by.is_none());
    assert_eq!(
        report.loras[0].weight,
        Some(0.7),
        "the entry keeps its facts"
    );
    assert!(
        report.loras[0].detail.contains("Film Grain"),
        "the sentence names what did not resolve: {}",
        report.loras[0].detail
    );
    assert!(!report.runnable);
}

#[test]
fn an_ambiguous_name_does_not_fall_through_to_a_row_whose_id_matches() {
    // Two rows CALLED "Film Grain" plus a third whose ID is `film_grain`. Falling through to the
    // id pass would let the weaker key break a tie the stronger one could not.
    let catalogs = StaticCatalogs {
        loras: vec![
            CatalogEntry::new("a").with_name("Film Grain").installed(),
            CatalogEntry::new("b").with_name("Film Grain").installed(),
            CatalogEntry::new("film_grain").installed(),
        ],
        ..model_installed()
    };
    let report = build_resolution_report(
        &envelope(json!({ "loras": [{ "name": "film grain" }] })),
        &catalogs,
    );
    assert_eq!(report.loras[0].state, RequirementState::Missing);
    assert!(report.loras[0].catalog_id.is_none());
}

#[test]
fn a_blank_model_slug_never_matches_a_catalog_row_that_lost_its_id() {
    // `workflow_share` scrubs a path-shaped `model` to `""`, and an id-less catalog row used to be
    // carried as `id: ""`. The two matched, and the report said a model the envelope never named
    // was "installed on this machine".
    let catalogs = StaticCatalogs {
        models: vec![CatalogEntry::new("")
            .with_name("Some Other Model")
            .installed()],
        ..StaticCatalogs::default()
    };
    let share = envelope(json!({ "model": "C:\\models\\secret\\weights.safetensors" }));
    assert_eq!(share.model, "", "the parser scrubs a path-shaped model");
    let report = build_resolution_report(&share, &catalogs);
    assert_eq!(report.model.state, RequirementState::Missing);
    assert!(report.model.catalog_id.is_none());
    assert!(report.model.name.is_none());
    assert!(
        !report.model.detail.contains("Some Other Model"),
        "detail: {}",
        report.model.detail
    );
    assert!(!report.runnable);
}

#[test]
fn a_blank_lora_label_matches_nothing() {
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("").with_name("").installed()],
        ..model_installed()
    };
    // A name of only separators normalizes to the empty label; a blank repo is filtered before the
    // lookup. Neither may reach for the id-less row.
    let report = build_resolution_report(
        &envelope(json!({ "loras": [{ "name": "---" }, { "repo": "   " }] })),
        &catalogs,
    );
    assert!(report
        .loras
        .iter()
        .all(|lora| lora.state == RequirementState::Missing && lora.catalog_id.is_none()));
}

#[test]
fn an_envelope_that_names_no_model_says_so_rather_than_quoting_an_empty_slug() {
    // The user-facing half of the blank-slug guard. There is no slug to have missed with, so the
    // generic sentence would render "No model matching `` is in this install's catalog" — which
    // reads to a person as a bug in the reader rather than as a fact about the file.
    let report = build_resolution_report(
        &envelope(json!({ "model": "C:\\models\\theirs\\weights.safetensors" })),
        &StaticCatalogs::default(),
    );
    assert_eq!(
        report.model.slug, "",
        "the parser scrubs a path-shaped model"
    );
    assert_eq!(report.model.state, RequirementState::Missing);
    assert!(
        !report.model.detail.contains("``"),
        "an empty slug must not be quoted back at the user: {}",
        report.model.detail
    );
    assert!(
        report
            .model
            .detail
            .starts_with("This image does not name a model."),
        "detail: {}",
        report.model.detail
    );
    // A slug that IS present keeps the sentence that names it.
    let named = build_resolution_report(
        &envelope(json!({ "model": "krea_2_turbo" })),
        &StaticCatalogs::default(),
    );
    assert!(
        named.model.detail.contains("`krea_2_turbo`"),
        "detail: {}",
        named.model.detail
    );
}

#[test]
fn nothing_resolves_to_something_the_envelope_did_not_name() {
    // The substitution sweep, in one place: every near-miss shape that could plausibly tempt a
    // match. A resolved requirement must carry a `catalogId` the envelope's own label maps to,
    // and never one belonging to a neighbouring row.
    let catalogs = StaticCatalogs {
        models: vec![
            CatalogEntry::new("krea_2_turbo")
                .with_name("Krea 2 Turbo")
                .installed(),
            CatalogEntry::new("").with_name("Id-less Model").installed(),
        ],
        loras: vec![
            CatalogEntry::new("film_grain")
                .with_name("Vintage Filmstock")
                .installed(),
            CatalogEntry::new("vintage_1")
                .with_name("Film Grain")
                .with_repo("acme/vintage")
                .installed(),
        ],
        styles: vec![CatalogEntry::new("ghibli-style").with_name("Ghibli Style")],
        recipe_presets: vec![CatalogEntry::new("preset_noir").with_name("Ghibli Style")],
        conditional_components: vec![],
        ref_mods: vec![],
    };

    // A model slug differing only in case or separator is a DIFFERENT slug: the catalogs are
    // keyed by exact id, and folding them here would resolve `Krea-2-Turbo` to a row the sender
    // may not have meant.
    for slug in ["KREA_2_TURBO", "krea-2-turbo", "krea 2 turbo", ""] {
        let report = build_resolution_report(&envelope(json!({ "model": slug })), &catalogs);
        assert_eq!(
            report.model.state,
            RequirementState::Missing,
            "`{slug}` must not resolve to `krea_2_turbo`"
        );
        assert!(report.model.catalog_id.is_none(), "slug: {slug}");
    }

    // A LoRA whose NAME matches one row while a DIFFERENT row matches by repo: the repo wins (it
    // is the unambiguous key), and the name row is not reached for.
    let by_repo = build_resolution_report(
        &envelope(json!({ "loras": [{ "name": "Vintage Filmstock", "repo": "acme/vintage" }] })),
        &catalogs,
    );
    assert_eq!(by_repo.loras[0].catalog_id.as_deref(), Some("vintage_1"));
    assert_eq!(by_repo.loras[0].matched_by, Some(LoraMatchedBy::Repo));

    // A style id that is a PRESET's display name resolves against neither: `styleId` is only ever
    // looked up in the Style catalog, and a preset's name is not an id in it.
    let crossed = build_resolution_report(
        &envelope(json!({ "styleId": "Ghibli Style", "stylePreset": "Ghibli Style" })),
        &catalogs,
    );
    assert!(crossed
        .styles
        .iter()
        .all(|style| style.state == RequirementState::Missing));

    // And the two axes never borrow each other's catalog.
    let swapped = build_resolution_report(
        &envelope(json!({ "styleId": "preset_noir", "stylePreset": "ghibli-style" })),
        &catalogs,
    );
    assert!(swapped
        .styles
        .iter()
        .all(|style| style.state == RequirementState::Missing));
}

// ---------------------------------------------------------------------------
// Style
// ---------------------------------------------------------------------------

#[test]
fn a_style_id_resolves_against_the_style_catalog() {
    let catalogs = StaticCatalogs {
        styles: vec![CatalogEntry::new("ghibli-style").with_name("Ghibli Style")],
        ..model_installed()
    };
    let report =
        build_resolution_report(&envelope(json!({ "styleId": "ghibli-style" })), &catalogs);
    assert_eq!(report.styles.len(), 1);
    assert_eq!(report.styles[0].field, StyleField::StyleId);
    assert_eq!(report.styles[0].state, RequirementState::Resolved);
    assert_eq!(report.styles[0].name.as_deref(), Some("Ghibli Style"));
    assert!(report.runnable);

    let unknown =
        build_resolution_report(&envelope(json!({ "styleId": "not-a-style" })), &catalogs);
    assert_eq!(unknown.styles[0].state, RequirementState::Missing);
    assert!(
        unknown.styles[0].install.is_none(),
        "a style is not something this install can fetch"
    );
    assert!(!unknown.runnable);
}

#[test]
fn a_style_preset_resolves_against_the_merged_recipe_preset_catalog() {
    let catalogs = StaticCatalogs {
        recipe_presets: vec![CatalogEntry::new("preset_noir").with_name("Noir")],
        ..model_installed()
    };
    let report = build_resolution_report(
        &envelope(json!({ "stylePreset": "preset_noir" })),
        &catalogs,
    );
    assert_eq!(report.styles.len(), 1);
    assert_eq!(report.styles[0].field, StyleField::StylePreset);
    assert_eq!(report.styles[0].state, RequirementState::Resolved);
    assert!(report.runnable);

    let unknown = build_resolution_report(
        &envelope(json!({ "stylePreset": "preset_from_their_install" })),
        &catalogs,
    );
    assert_eq!(unknown.styles[0].state, RequirementState::Missing);
    assert!(!unknown.runnable);
}

#[test]
fn the_inert_style_preset_defaults_are_not_requirements() {
    // `stylePreset` is only a preset id when a recipe preset actually ran; otherwise it is the
    // wire default that `ImageRequest::from_payload` fills in, which EVERY generated envelope
    // carries. Treating that as an unresolved preset would mark every shared image unreplayable.
    for inert in INERT_STYLE_PRESETS {
        let report = build_resolution_report(
            &envelope(json!({ "stylePreset": inert })),
            &model_installed(),
        );
        assert!(
            report.styles.is_empty(),
            "`{inert}` names no preset, so it is not a requirement"
        );
        assert!(report.runnable, "`{inert}` must not block replay");
    }
}

#[test]
fn both_style_axes_are_reported_with_the_live_one_first() {
    let catalogs = StaticCatalogs {
        styles: vec![CatalogEntry::new("ghibli-style")],
        recipe_presets: vec![CatalogEntry::new("preset_noir")],
        ..model_installed()
    };
    let share = envelope(json!({ "styleId": "ghibli-style", "stylePreset": "preset_noir" }));
    let report = build_resolution_report(&share, &catalogs);
    let fields: Vec<StyleField> = report.styles.iter().map(|style| style.field).collect();
    assert_eq!(fields, vec![StyleField::StyleId, StyleField::StylePreset]);
}

// ---------------------------------------------------------------------------
// Input images
// ---------------------------------------------------------------------------

#[test]
fn input_images_are_user_supplied_and_named_by_shape() {
    let share = envelope(json!({
        "mode": "edit_image",
        "inputs": [
            { "kind": "source", "count": 1 },
            { "kind": "reference", "count": 2 },
            { "kind": "mask", "count": 1 },
            { "kind": "control", "count": 1, "controlMode": "canny" },
        ],
    }));
    let report = build_resolution_report(&share, &model_installed());
    let details: Vec<&str> = report
        .inputs
        .iter()
        .map(|input| input.detail.as_str())
        .collect();
    assert_eq!(
        details,
        vec![
            "Needs a source image.",
            "Needs 2 reference images.",
            "Needs a mask.",
            "Needs a canny control image.",
        ]
    );
    assert!(report
        .inputs
        .iter()
        .all(|input| input.state == RequirementState::UserSupplied));
    // Issue 7: an `edit_image` share whose model IS installed is RUNNABLE — the user simply has
    // to hand it the images first. The old single boolean called this identical to "cannot
    // reproduce this at all", which is the conflation these two fields exist to undo.
    assert!(
        report.runnable,
        "the model resolved and nothing was omitted, so this install can run it"
    );
    assert_eq!(
        report.input_images_required, 5,
        "1 source + 2 reference + 1 mask + 1 control"
    );
    assert!(
        !report.one_click_replayable(),
        "an input image the user must pick is not a one-click replay"
    );
}

// ---------------------------------------------------------------------------
// RefMods (SW-7369)
// ---------------------------------------------------------------------------

fn ref_mod(id: &str, digit: &str) -> CatalogEntry {
    CatalogEntry::new(id)
        .with_name(format!("{id} name"))
        .with_hash(digit.repeat(64))
        .installed()
}

#[test]
fn ref_mods_resolve_by_content_and_keep_their_settings() {
    for kind in ["image", "video"] {
        let share = envelope(json!({
            "sceneworksWorkflow": kind,
            "inputs": [{"kind": "refMod", "count": 2}],
            "refMods": [
                {"artifactSha256": "a".repeat(64), "strength": 0.4, "options": {"copies": 2}},
                {"artifactSha256": "c".repeat(64), "strength": 1.0},
            ],
        }));
        let mut catalogs = model_installed();
        catalogs.ref_mods = vec![
            ref_mod("other", "b"),
            ref_mod("local", "a"),
            // The right file, but no longer on disk.
            CatalogEntry {
                installed: false,
                ..ref_mod("gone", "c")
            },
        ];
        let report = build_resolution_report(&share, &catalogs);
        let [found, missing] = report.ref_mods.as_slice() else {
            panic!("{:?}", report.ref_mods)
        };
        assert_eq!(found.state, RequirementState::Resolved);
        assert_eq!(found.catalog_id.as_deref(), Some("local"));
        assert_eq!(found.name.as_deref(), Some("local name"));
        assert_eq!(found.strength, Some(0.4));
        assert_eq!(found.options, Some(json!({"copies": 2})));
        assert_eq!(missing.state, RequirementState::Missing);
        assert_eq!(missing.catalog_id, None, "nothing is substituted");
        assert!(missing
            .detail
            .contains("RefMod 2 of 2 (file cccccccccccc…)"));
        assert!(!report.runnable);
        assert_eq!(report.unresolved(), vec![missing.detail.as_str()]);
        // A RefMod is not an image the user has to supply.
        assert_eq!(report.input_images_required, 0);
        assert!(report.inputs.is_empty());

        catalogs.ref_mods[2].installed = true;
        let report = build_resolution_report(&share, &catalogs);
        assert!(report.one_click_replayable(), "{report:?}");
    }
}

#[test]
fn ref_mods_fall_back_to_the_latent_and_leave_exact_files_to_their_own_entry() {
    let share = envelope(json!({
        "refMods": [
            {"artifactSha256": "a".repeat(64), "latentSha256": "e".repeat(64), "strength": 0.4},
            {"artifactSha256": "b".repeat(64), "latentSha256": "e".repeat(64), "strength": 1.0},
            {"artifactSha256": "c".repeat(64), "latentSha256": "f".repeat(64), "strength": 1.0},
        ],
    }));
    let with_latent = |id: &str, file: &str, latent: &str| CatalogEntry {
        latent_hash: Some(latent.repeat(64)),
        ..ref_mod(id, file)
    };
    let mut catalogs = model_installed();
    catalogs.ref_mods = vec![
        // Listed first and the same latent as entry 1, but exactly entry 2's file.
        with_latent("exact", "b", "e"),
        with_latent("imported", "d", "e"),
        // A file digest is never compared with a latent digest.
        ref_mod("unrelated", "f"),
    ];
    let report = build_resolution_report(&share, &catalogs);
    let found = |index: usize| {
        let entry = &report.ref_mods[index];
        (entry.catalog_id.as_deref(), entry.catalog_sha256.clone())
    };
    assert_eq!(found(0), (Some("imported"), Some("d".repeat(64))));
    assert_eq!(found(1), (Some("exact"), Some("b".repeat(64))));
    assert_eq!(found(2), (None, None));
    assert_eq!(report.ref_mods[0].artifact_sha256, Some("a".repeat(64)));
    assert!(report.ref_mods[2]
        .detail
        .contains("is not saved on this install"));
}

#[test]
fn identical_ref_mod_files_answer_for_one_entry_each() {
    let twice = envelope(json!({
        "refMods": [
            {"artifactSha256": "a".repeat(64), "strength": 1.0},
            {"artifactSha256": "a".repeat(64), "strength": 0.5},
        ],
    }));
    let mut catalogs = model_installed();
    catalogs.ref_mods = vec![ref_mod("first", "a")];
    let ids = |catalogs: &StaticCatalogs| {
        build_resolution_report(&twice, catalogs)
            .ref_mods
            .into_iter()
            .map(|entry| entry.catalog_id)
            .collect::<Vec<_>>()
    };
    // A request may list each RefMod once, so one row cannot stand in for both.
    assert_eq!(ids(&catalogs), vec![Some("first".to_owned()), None]);
    let detail = &build_resolution_report(&twice, &catalogs).ref_mods[1].detail;
    assert!(
        detail.contains("“first name”") && detail.contains("second copy"),
        "{detail}"
    );
    assert!(!detail.contains("not saved"), "{detail}");
    catalogs.ref_mods.push(ref_mod("second", "a"));
    assert_eq!(
        ids(&catalogs),
        vec![Some("first".to_owned()), Some("second".to_owned())]
    );
}

#[test]
fn ref_mods_an_older_file_only_counted_are_reported_missing() {
    let counted = |extra: Value| {
        let mut body = json!({"inputs": [{"kind": "refMod", "count": 2}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        build_resolution_report(&envelope(body), &model_installed())
    };
    let report = counted(json!({}));
    assert_eq!(report.ref_mods.len(), 2);
    assert!(report
        .ref_mods
        .iter()
        .all(|entry| entry.state == RequirementState::Missing));
    assert!(!report.runnable);
    // A dropped list says so through its marker instead.
    let report = counted(json!({"omitted": ["refMods"]}));
    assert!(report.ref_mods.is_empty());
    assert_eq!(report.omitted.len(), 1);
}

#[test]
fn an_edit_share_this_install_can_run_says_so_and_counts_the_images_separately() {
    // Issue 7. `inputs` is never empty for an `edit_image`/img2img share, so a single boolean that
    // folded them in was permanently false for EVERY such share — reading identically to "the
    // model is missing" even with the model and every LoRA installed and the source image in hand.
    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain")
            .with_name("Film Grain")
            .installed()],
        ..model_installed()
    };
    let share = envelope(json!({
        "mode": "edit_image",
        "loras": [{ "name": "Film Grain", "weight": 0.5 }],
        "inputs": [{ "kind": "source", "count": 1 }],
    }));
    let report = build_resolution_report(&share, &catalogs);
    assert!(
        report.runnable,
        "every requirement resolved and nothing was omitted"
    );
    assert_eq!(report.input_images_required, 1);
    assert!(
        !report.one_click_replayable(),
        "one image still has to be supplied"
    );

    // The contrast that used to be invisible: the SAME share against an install that does not have
    // the model. Both were `replayable: false`; only one of them is unreproducible.
    let elsewhere = build_resolution_report(&share, &StaticCatalogs::default());
    assert!(!elsewhere.runnable);
    assert_eq!(elsewhere.input_images_required, 1);
    assert_ne!(
        (report.runnable, report.input_images_required),
        (elsewhere.runnable, elsewhere.input_images_required),
        "the two answers must be distinguishable"
    );
}

#[test]
fn the_image_count_is_the_sum_over_every_input_shape() {
    let share = envelope(json!({
        "inputs": [
            { "kind": "reference", "count": 3 },
            { "kind": "control", "count": 2, "controlMode": "depth" },
        ],
    }));
    let report = build_resolution_report(&share, &model_installed());
    assert_eq!(report.input_images_required, 5);
    // A zero/absent count is floored at one by `classify_input`'s own sentence ("Needs a … ."), so
    // the total agrees with what the reader is being shown rather than claiming zero images.
    let floored = build_resolution_report(
        &envelope(json!({ "inputs": [{ "kind": "source", "count": 0 }] })),
        &model_installed(),
    );
    assert_eq!(floored.inputs[0].detail, "Needs a source image.");
    assert_eq!(floored.input_images_required, 1);
}

#[test]
fn a_control_input_without_a_mode_still_reads_as_a_control_image() {
    let share = envelope(json!({ "inputs": [{ "kind": "control", "count": 1 }] }));
    let report = build_resolution_report(&share, &model_installed());
    assert_eq!(report.inputs[0].detail, "Needs a control image.");
    assert!(report.inputs[0].control_mode.is_none());
}

// ---------------------------------------------------------------------------
// The "name what does not resolve" roll-up
// ---------------------------------------------------------------------------

#[test]
fn unresolved_collects_every_sentence_a_reader_has_to_show() {
    let share = envelope(json!({
        "loras": [{ "name": "Aurora Portrait" }],
        "styleId": "not-a-style",
        "inputs": [{ "kind": "source", "count": 1 }],
        "omitted": [OMITTED_POSES],
    }));
    // Model resolved, everything else not: the roll-up must carry four sentences and not the
    // model's.
    let report = build_resolution_report(&share, &model_installed());
    let unresolved = report.unresolved();
    assert_eq!(unresolved.len(), 4, "got {unresolved:?}");
    assert!(unresolved
        .iter()
        .any(|line| line.contains("Aurora Portrait")));
    assert!(unresolved.iter().any(|line| line.contains("not-a-style")));
    assert!(unresolved.contains(&"Needs a source image."));
    assert!(unresolved.iter().any(|line| line.contains("pose-free")));
    assert!(!unresolved
        .iter()
        .any(|line| line.contains("krea_2_turbo") || line.contains("Krea 2 Turbo")));
}

#[test]
fn a_fully_resolved_report_has_nothing_to_name() {
    assert!(
        build_resolution_report(&envelope(json!({})), &model_installed())
            .unresolved()
            .is_empty()
    );
}

// ---------------------------------------------------------------------------
// Omitted collections
// ---------------------------------------------------------------------------

#[test]
fn an_omitted_collection_withholds_one_click_replay() {
    // A recipe whose `loras` were omitted is NOT a recipe with no LoRAs — the envelope says so
    // and the report has to pass that on, or sc-15952 offers a replay that silently drops five
    // LoRAs.
    let share = envelope(json!({ "omitted": [OMITTED_LORAS, OMITTED_POSES] }));
    let report = build_resolution_report(&share, &model_installed());
    assert!(report.loras.is_empty(), "there were none to classify");
    let fields: Vec<&str> = report
        .omitted
        .iter()
        .map(|entry| entry.field.as_str())
        .collect();
    // The envelope's `omitted` is a sorted SET (`reduce_omitted`), so the report preserves that
    // order rather than inventing one.
    assert_eq!(fields, vec![OMITTED_POSES, OMITTED_LORAS]);
    assert!(
        report.omitted.iter().all(|entry| !entry.detail.is_empty()),
        "each omission carries a sentence"
    );
    assert!(
        report
            .omitted
            .iter()
            .any(|entry| entry.field == OMITTED_LORAS && entry.detail.contains("NOT")),
        "the LoRA omission has to say what the absence does not mean"
    );
    assert!(
        !report.runnable,
        "an omitted collection withholds one-click replay"
    );
}

#[test]
fn an_envelope_with_nothing_omitted_reports_no_omissions() {
    let report = build_resolution_report(&envelope(json!({})), &model_installed());
    assert!(report.omitted.is_empty());
    assert!(report.runnable);
}

// ---------------------------------------------------------------------------
// The whole report
// ---------------------------------------------------------------------------

#[test]
fn the_report_reads_an_imported_assets_stored_envelope() {
    // sc-15949 stores the envelope at `extra.importedWorkflow`. The report must work on THAT
    // value, not only on one freshly read out of a PNG, because sc-15951/sc-15952 read the
    // asset row.
    let share = envelope(json!({ "loras": [{ "repo": "acme/film-grain" }] }));
    let stored =
        json!({ "extra": { IMPORTED_WORKFLOW_KEY: serde_json::to_value(&share).unwrap() } });
    let round_tripped = parse_workflow_share(&stored["extra"][IMPORTED_WORKFLOW_KEY])
        .expect("the stored envelope re-parses");
    assert_eq!(round_tripped, share);

    let catalogs = StaticCatalogs {
        loras: vec![CatalogEntry::new("film_grain")
            .with_repo("acme/film-grain")
            .installed()],
        ..model_installed()
    };
    let report = build_resolution_report(&round_tripped, &catalogs);
    assert_eq!(report.loras[0].state, RequirementState::Resolved);
    assert!(report.runnable);
}

#[test]
fn the_report_serializes_as_camel_case_json_for_the_web() {
    let catalogs = StaticCatalogs {
        models: vec![CatalogEntry::new("krea_2_turbo")
            .with_install(download_action("/api/v1/models/krea_2_turbo/download"))],
        ..StaticCatalogs::default()
    };
    let share = envelope(json!({ "inputs": [{ "kind": "source", "count": 1 }] }));
    let report = build_resolution_report(&share, &catalogs);
    let value = serde_json::to_value(&report).expect("the report serializes");
    assert_eq!(value["model"]["state"], json!("installable"));
    assert_eq!(value["model"]["slug"], json!("krea_2_turbo"));
    assert_eq!(value["model"]["install"]["method"], json!("POST"));
    assert_eq!(value["inputs"][0]["state"], json!("userSupplied"));
    assert_eq!(value["inputs"][0]["kind"], json!("source"));
    // The model is `installable` — known but not on disk — so this install cannot run it yet, and
    // the recipe additionally needs one image from the user. Two facts, two fields.
    assert_eq!(value["runnable"], json!(false), "value: {value}");
    assert_eq!(value["inputImagesRequired"], json!(1));
    // Every declared key is present even when empty, so a reader never has to distinguish
    // "absent" from "none".
    for key in [
        "model",
        "loras",
        "styles",
        "inputs",
        "omitted",
        "runnable",
        "inputImagesRequired",
    ] {
        assert!(value.get(key).is_some(), "`{key}` must be serialized");
    }
}

#[test]
fn a_report_round_trips_through_json() {
    let report = build_resolution_report(
        &envelope(json!({ "loras": [{ "name": "Aurora" }], "styleId": "ghibli-style" })),
        &model_installed(),
    );
    let text = serde_json::to_string(&report).expect("serializes");
    let parsed: sceneworks_core::workflow_resolution::ResolutionReport =
        serde_json::from_str(&text).expect("deserializes");
    assert_eq!(parsed, report);
}

#[test]
fn every_omitted_field_the_envelope_can_carry_has_a_sentence() {
    // The closed vocabulary is `workflow_share::OMITTED_FIELDS`; a member with no sentence here
    // would reach the user as a bare field name.
    for field in sceneworks_core::workflow_share::OMITTED_FIELDS {
        let share = envelope(json!({ "omitted": [field] }));
        let report = build_resolution_report(&share, &model_installed());
        assert_eq!(report.omitted.len(), 1, "`{field}` survives the parse");
        let detail = &report.omitted[0].detail;
        assert!(
            !detail.is_empty() && !detail.contains("was declared but not recorded"),
            "`{field}` needs its own sentence, got: {detail}"
        );
    }
}

#[test]
fn a_share_read_out_of_json_text_is_reportable_end_to_end() {
    // The shape sc-15951 hands us: a chunk's text straight off a dropped file.
    let share = parse_workflow_share_json(
        r#"{
            "sceneworksWorkflow": "image",
            "schemaVersion": 1,
            "producer": { "name": "SceneWorks", "url": "https://example.invalid", "version": "0.8.1" },
            "mode": "text_to_image",
            "model": "z_image_turbo",
            "prompt": "a fox in the snow",
            "loras": [{ "name": "Aurora Portrait", "weight": 0.7 }]
        }"#,
    )
    .expect("the envelope parses");
    let report = build_resolution_report(&share, &StaticCatalogs::default());
    assert_eq!(report.model.slug, "z_image_turbo");
    assert_eq!(report.model.state, RequirementState::Missing);
    assert_eq!(report.loras.len(), 1);
    assert_eq!(report.loras[0].name.as_deref(), Some("Aurora Portrait"));
}
