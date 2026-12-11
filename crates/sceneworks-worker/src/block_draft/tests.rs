//! Request construction, admission fallback and record fields of the describers' block drafter
//! (SW-7204). No model runs: the snapshots are empty files in a private hub cache.

use std::path::{Path, PathBuf};

use gen_core::core_llm::{
    recommended_block_draft_verify, recommended_draft_lm_head_quantize, BlockDraftFamily,
    BlockDraftFormat, DecodeBackend, DecodeDraft, DecodeReport, DraftReport, LoadReport, LoadSpec,
    ProposerKind, Quantize, Speculative, SpeculativeVerify, TreeVerifyReport,
    AUTO_BLOCK_DRAFT_NOT_ADMITTED, BATCH_SPECULATIVE_NOT_ADMITTED,
};
use sceneworks_core::dataset_batch_describe::{
    block_draft_rows, QWEN38_27B_BLOCK_DRAFT_REPOS, QWEN38_27B_DESCRIBER,
    QWEN38_27B_DESCRIBER_MODEL_ID, QWEN4_35B_A3B_DESCRIBER,
};

use super::*;

const DFLASH2: &str = QWEN38_27B_BLOCK_DRAFT_REPOS[0];
const DSPINE: &str = QWEN38_27B_BLOCK_DRAFT_REPOS[1];

/// A data directory whose Hugging Face cache is private to the test.
fn isolated() -> (
    tempfile::TempDir,
    sceneworks_core::hf_home::test_support::CacheRootGuard,
) {
    let data = tempfile::tempdir().unwrap();
    let guard = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        data.path().to_path_buf(),
        data.path().join("hub"),
    );
    (data, guard)
}

/// Write `repo`'s catalog draft snapshot at its pinned revision, every file its row names except
/// `skip`.
fn install(data: &Path, repo: &str, skip: Option<&str>) -> PathBuf {
    let row = [QWEN38_27B_DESCRIBER, QWEN4_35B_A3B_DESCRIBER]
        .iter()
        .flat_map(|describer| block_draft_rows(describer.model_id))
        .find(|row| row.repo == repo)
        .expect("the describer ships the draft");
    let dir = crate::huggingface_hub_cache_dir(data)
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(&row.revision);
    std::fs::create_dir_all(&dir).unwrap();
    let architecture = if repo == DSPINE {
        BlockDraftFormat::DSpine
    } else {
        BlockDraftFormat::DFlash2
    }
    .architecture();
    for file in row.files.iter().filter(|file| Some(file.as_str()) != skip) {
        let body = if file == "config.json" {
            format!(r#"{{"architectures": ["{architecture}"]}}"#)
        } else {
            "x".to_owned()
        };
        std::fs::write(dir.join(file), body).unwrap();
    }
    dir
}

#[test]
fn no_installed_draft_names_none_and_says_so() {
    let (data, _guard) = isolated();
    assert_eq!(
        installed_block_draft(data.path(), QWEN38_27B_DESCRIBER_MODEL_ID, Some("q8")),
        None
    );
    assert_eq!(
        draft_fallback(None, None, None).as_deref(),
        Some(NO_DRAFT_INSTALLED)
    );
}

#[test]
fn a_partial_draft_snapshot_is_not_installed() {
    let (data, _guard) = isolated();
    install(data.path(), DFLASH2, Some("model.safetensors"));
    assert_eq!(
        installed_block_draft(data.path(), QWEN38_27B_DESCRIBER_MODEL_ID, None),
        None
    );
}

#[test]
fn dflash2_is_preferred_and_the_tier_sets_the_draft_precision() {
    let (data, _guard) = isolated();
    let dspine = install(data.path(), DSPINE, None);
    let only_dspine =
        installed_block_draft(data.path(), QWEN38_27B_DESCRIBER_MODEL_ID, Some("q4")).unwrap();
    assert_eq!(only_dspine.repo, DSPINE);
    assert_eq!(only_dspine.dir, dspine);
    assert_eq!(only_dspine.precision, "q4");

    let dflash2 = install(data.path(), DFLASH2, None);
    for (model_id, tier, precision) in [
        (QWEN38_27B_DESCRIBER_MODEL_ID, Some("q8"), "q8"),
        (QWEN38_27B_DESCRIBER_MODEL_ID, Some("bf16"), "q8"),
        (
            sceneworks_core::contracts::MINIMAX_H3_IMAGE_PE_MODEL_ID,
            Some("q4"),
            "q4",
        ),
        (
            sceneworks_core::contracts::MINIMAX_H3_IMAGE_PE_MODEL_ID,
            None,
            "q8",
        ),
    ] {
        let draft = installed_block_draft(data.path(), model_id, tier).unwrap();
        assert_eq!(draft.repo, DFLASH2, "{model_id} {tier:?}");
        assert_eq!(draft.dir, dflash2);
        assert_eq!(draft.precision, precision, "{model_id} {tier:?}");
        assert_eq!(draft.revision.len(), 40);
    }
}

fn choice(precision: &'static str) -> BlockDraftChoice {
    BlockDraftChoice {
        repo: DFLASH2.to_owned(),
        revision: "7e2ad844c0abefffd6f84340c7ed7bb654f4df3e".to_owned(),
        dir: PathBuf::from("/hub/dflash2"),
        precision,
        lm_head_precision: None,
        decided_for: format!("Mlx {precision}"),
        auto_keeps_mtp: None,
        verify: SpeculativeVerify::Linear,
    }
}

/// [`choice`] where `auto` keeps MTP (Candle/CUDA).
fn kept(precision: &'static str) -> BlockDraftChoice {
    BlockDraftChoice {
        decided_for: format!("CandleCuda {precision}"),
        auto_keeps_mtp: Some(format!(
            "block draft: auto keeps MTP on CandleCuda {precision} (measured slower)"
        )),
        ..choice(precision)
    }
}

#[test]
fn the_load_names_the_draft_at_its_precision() {
    let base = LoadSpec {
        source: "/hub/tier".to_owned(),
        ..Default::default()
    };
    let plain = with_block_draft(base.clone(), None);
    assert_eq!(plain.draft_source, None);
    assert_eq!(plain.draft_quantize, None);
    for (precision, quantize) in [("q8", Quantize::Q8), ("q4", Quantize::Q4)] {
        let spec = with_block_draft(base.clone(), Some(&choice(precision)));
        assert_eq!(spec.source, "/hub/tier", "the target is unchanged");
        assert_eq!(spec.draft_source.as_deref(), Some("/hub/dflash2"));
        assert_eq!(spec.draft_quantize, Some(quantize));
        // A draft `auto` keeps MTP over is neither loaded nor priced.
        let left_out = with_block_draft(base.clone(), Some(&kept(precision)));
        assert_eq!(left_out.draft_source, None);
        assert_eq!(left_out.draft_quantize, None);
    }
}

/// What `auto` ran a resident block draft as: one linear pass per anchor.
fn linear_draft_report(precision: &str) -> DecodeReport {
    DecodeReport {
        proposer: ProposerKind::BlockDraft,
        draft: Some(DecodeDraft {
            source: "/hub/dflash2".to_owned(),
            format: "dflash2".to_owned(),
            precision: precision.to_owned(),
        }),
        verify_steps: 10,
        proposed_tokens: 40,
        accepted_tokens: 18,
        ..Default::default()
    }
}

fn tree_report() -> DecodeReport {
    DecodeReport {
        proposer: ProposerKind::BlockDraft,
        draft: Some(DecodeDraft {
            source: "/hub/dflash2".to_owned(),
            format: "dflash2".to_owned(),
            precision: "q4".to_owned(),
        }),
        tree_verify: Some(TreeVerifyReport {
            max_rows: 16,
            passes: 10,
            tree_passes: 8,
            rows_verified: 120,
            accepted_tokens: 35,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[test]
fn the_record_names_the_proposer_draft_precision_and_per_pass_counts() {
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/dflash2")),
        ..Default::default()
    };
    let draft = choice("q4");
    let mut tally = DecodeTally::default();
    tally.note(Some(&tree_report()), Some(&load), Some(&draft));
    tally.note(Some(&tree_report()), Some(&load), Some(&draft));
    let record = tally.record();
    assert_eq!(record["generations"], 2);
    assert_eq!(record["proposer"], "block_draft");
    assert_eq!(record["verify"], "tree");
    assert_eq!(record["draft"]["repo"], DFLASH2);
    assert_eq!(
        record["draft"]["revision"],
        "7e2ad844c0abefffd6f84340c7ed7bb654f4df3e"
    );
    assert_eq!(record["draft"]["format"], "dflash2");
    assert_eq!(record["draft"]["precision"], "q4");
    assert_eq!(record["targetPasses"], 20);
    assert_eq!(record["treePasses"], 16);
    assert_eq!(record["rowsChecked"], 240);
    assert_eq!(record["rowsCheckedPerPass"], 12.0);
    assert_eq!(record["acceptedTokens"], 70);
    assert_eq!(record["acceptedTokensPerPass"], 3.5);
    assert_eq!(record["draftFallback"], Value::Null);
}

#[test]
fn a_draft_refused_at_load_is_recorded_with_the_engines_reason() {
    let reason = "draft model: its load needs an estimated 2000 bytes beside the target's 9000, \
                  but only 10000 bytes are available";
    let load = LoadReport {
        draft: Some(DraftReport::refused("/hub/dflash2", reason)),
        ..Default::default()
    };
    // The target ran alone: its native MTP head under `auto`, checked linearly.
    let decode = DecodeReport {
        proposer: ProposerKind::Mtp,
        verify_steps: 10,
        proposed_tokens: 30,
        accepted_tokens: 12,
        speculative_demoted_at: Some(40),
        fallbacks: vec!["speculative: demoted".to_owned()],
        ..Default::default()
    };
    let record = decode_record(Some(&decode), Some(&load), Some(&choice("q8")));
    assert_eq!(record["proposer"], "mtp");
    assert_eq!(record["draft"], Value::Null);
    assert_eq!(record["verify"], "linear");
    assert_eq!(record["targetPasses"], 10);
    assert_eq!(record["rowsChecked"], 40);
    assert_eq!(record["acceptedTokensPerPass"], 1.2);
    assert_eq!(record["demotions"], 1);
    assert_eq!(record["draftFallback"], reason);
    assert_eq!(record["fallbacks"], json!(["speculative: demoted"]));

    let none = decode_record(None, None, None);
    assert_eq!(none["draftFallback"], NO_DRAFT_INSTALLED);
    assert_eq!(none["acceptedTokensPerPass"], Value::Null);
}

#[test]
fn the_smoke_modes_parse_and_record_is_the_default() {
    assert_eq!(SmokeDraftCheck::parse(""), Ok(SmokeDraftCheck::Record));
    assert_eq!(
        SmokeDraftCheck::parse("record"),
        Ok(SmokeDraftCheck::Record)
    );
    assert_eq!(SmokeDraftCheck::parse(" on "), Ok(SmokeDraftCheck::On));
    assert_eq!(SmokeDraftCheck::parse("no_fit"), Ok(SmokeDraftCheck::NoFit));
    assert!(SmokeDraftCheck::parse("yes").is_err());
}

/// `on` where `auto` prefers the draft: the record must name the draft at the tier's precision,
/// checked linearly, with more than one accepted token per target pass and no fallback.
#[test]
fn the_on_check_needs_the_draft_its_precision_linear_checking_and_more_than_one_token_per_pass() {
    let draft = choice("q4");
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/dflash2")),
        ..Default::default()
    };
    let ran = decode_record(Some(&linear_draft_report("q4")), Some(&load), Some(&draft));
    assert_eq!(ran["proposer"], "block_draft");
    assert_eq!(ran["verify"], "linear");
    assert_eq!(ran["targetPasses"], 10);
    assert_eq!(ran["rowsChecked"], 50);
    assert_eq!(ran["acceptedTokensPerPass"], 1.8);
    assert_eq!(SmokeDraftCheck::On.check(&ran, Some(&draft)), Ok(()));
    assert_eq!(SmokeDraftCheck::Record.check(&Value::Null, None), Ok(()));
    // An 8-bit draft is not the 4-bit tier's.
    assert!(SmokeDraftCheck::On
        .check(&ran, Some(&choice("q8")))
        .is_err());
    // Tree checking is never requested, so a tree record fails `on`.
    let tree = decode_record(Some(&tree_report()), Some(&load), Some(&draft));
    assert!(SmokeDraftCheck::On.check(&tree, Some(&draft)).is_err());
    // One accepted token per pass or fewer is no speed-up to show.
    let mut slow = linear_draft_report("q4");
    slow.accepted_tokens = 10;
    let slow = decode_record(Some(&slow), Some(&load), Some(&draft));
    assert!(SmokeDraftCheck::On.check(&slow, Some(&draft)).is_err());
    // A draft that did not fit fails `on` and passes `no_fit`.
    let refused = LoadReport {
        draft: Some(DraftReport::refused(
            "/hub/dflash2",
            "draft model: its load needs an estimated 2 bytes beside the target's 9, but only \
             10 bytes are available",
        )),
        ..Default::default()
    };
    let alone = DecodeReport {
        proposer: ProposerKind::Mtp,
        verify_steps: 4,
        accepted_tokens: 6,
        ..Default::default()
    };
    let fell_back = decode_record(Some(&alone), Some(&refused), Some(&draft));
    assert!(SmokeDraftCheck::On.check(&fell_back, Some(&draft)).is_err());
    assert_eq!(
        SmokeDraftCheck::NoFit.check(&fell_back, Some(&draft)),
        Ok(())
    );
    assert!(SmokeDraftCheck::NoFit.check(&ran, Some(&draft)).is_err());
}

/// `on` where `auto` keeps MTP (Candle/CUDA, an unmeasured tier): the load leaves the draft out,
/// the target checks linearly and the record says why the draft did not run.
#[test]
fn the_on_check_requires_mtp_and_its_reason_where_auto_does_not_prefer_the_draft() {
    let draft = kept("q8");
    let mtp = DecodeReport {
        proposer: ProposerKind::Mtp,
        verify_steps: 10,
        proposed_tokens: 20,
        accepted_tokens: 15,
        ..Default::default()
    };
    // No draft in the load report: the load never named it.
    let kept_mtp = decode_record(Some(&mtp), Some(&LoadReport::default()), Some(&draft));
    assert_eq!(
        kept_mtp["draftFallback"].as_str(),
        draft.auto_keeps_mtp.as_deref()
    );
    assert_eq!(SmokeDraftCheck::On.check(&kept_mtp, Some(&draft)), Ok(()));
    // `no_fit` passes too: the job ran without the draft and says why.
    assert_eq!(
        SmokeDraftCheck::NoFit.check(&kept_mtp, Some(&draft)),
        Ok(())
    );
    let ran = decode_record(
        Some(&linear_draft_report("q8")),
        Some(&LoadReport::default()),
        Some(&draft),
    );
    let error = SmokeDraftCheck::On.check(&ran, Some(&draft)).unwrap_err();
    assert!(error.contains("auto decided for CandleCuda q8"), "{error}");
    // Where `auto` prefers the draft, an MTP run fails `on`.
    assert!(SmokeDraftCheck::On
        .check(&kept_mtp, Some(&choice("q8")))
        .is_err());
    // Even if a non-preferred draft carries a Tree verify layout, `auto` keeps MTP and checks
    // linearly, so `SmokeDraftCheck::On` must expect `"linear"` and reject `"tree"`.
    let mut kept_with_tree = kept("q8");
    kept_with_tree.verify = SpeculativeVerify::Tree { max_rows: 16 };
    assert_eq!(
        SmokeDraftCheck::On.check(&kept_mtp, Some(&kept_with_tree)),
        Ok(())
    );
    let mut tree_mtp = kept_mtp;
    tree_mtp["verify"] = json!("tree");
    assert!(SmokeDraftCheck::On
        .check(&tree_mtp, Some(&kept_with_tree))
        .is_err());
}

/// When a request's own memory withdraws `auto`'s block draft, the engine resolves `auto` again
/// without it and names why; the record's `draftFallback` carries that reason.
#[test]
fn a_draft_auto_withdrew_for_the_requests_memory_is_recorded_with_the_engines_reason() {
    let draft = choice("q4");
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/dflash2")),
        ..Default::default()
    };
    let withdrawn = DecodeReport {
        proposer: ProposerKind::Mtp,
        verify_steps: 10,
        proposed_tokens: 20,
        accepted_tokens: 14,
        fallbacks: vec![AUTO_BLOCK_DRAFT_NOT_ADMITTED.to_owned()],
        ..Default::default()
    };
    let record = decode_record(Some(&withdrawn), Some(&load), Some(&draft));
    assert_eq!(record["proposer"], "mtp");
    assert_eq!(record["draft"], Value::Null);
    assert_eq!(record["draftFallback"], AUTO_BLOCK_DRAFT_NOT_ADMITTED);
    assert_eq!(record["fallbacks"], json!([AUTO_BLOCK_DRAFT_NOT_ADMITTED]));
    assert!(SmokeDraftCheck::On.check(&record, Some(&draft)).is_err());
}

/// `auto_keeps_mtp` follows core-llm's recorded decision (`auto_block_draft_decision`): MLX
/// prefers a DFlash2 draft on q4, q8, and bf16 (SW-7430, run 47707031105) and keeps MTP on DSpine
/// bf16; Candle/CUDA prefers DFlash2 on the unquantized `bf16` tier (SW-F391, run 47280977455) and
/// keeps MTP on q4/q8 and DSpine; an unmeasured tier, an unnamed tier or a config naming no
/// block-draft format keeps MTP too.
#[test]
fn auto_keeps_mtp_except_where_the_engine_recorded_the_draft_faster() {
    let dflash2 = Some(BlockDraftFormat::DFlash2);
    let auto_keeps_mtp =
        |backend, format, tier| auto_keeps_mtp(&QWEN38_27B_DESCRIBER, backend, format, tier);
    // Qwen4 has its own rows: its draft is preferred on every backend and tier.
    for backend in [DecodeBackend::Mlx, DecodeBackend::CandleCuda] {
        for tier in ["q4", "q8", "bf16"] {
            assert_eq!(
                super::auto_keeps_mtp(&QWEN4_35B_A3B_DESCRIBER, backend, dflash2, Some(tier)),
                None,
                "{backend:?} {tier}"
            );
        }
    }
    assert_eq!(
        auto_keeps_mtp(DecodeBackend::Mlx, dflash2, Some("q4")),
        None
    );
    assert_eq!(
        auto_keeps_mtp(DecodeBackend::Mlx, dflash2, Some("q8")),
        None
    );
    // SW-7430 (OPT-3): MLX Qwen3.8-27B DFlash2 bf16 is settled with `prefer: true` and
    // `draft_lm_head_quantize: Some(Q8)`; MLX DSpine bf16 keeps MTP.
    assert_eq!(
        auto_keeps_mtp(DecodeBackend::Mlx, dflash2, Some("bf16")),
        None
    );
    let mlx_bf16_dspine = auto_keeps_mtp(
        DecodeBackend::Mlx,
        Some(BlockDraftFormat::DSpine),
        Some("bf16"),
    )
    .unwrap();
    assert!(
        mlx_bf16_dspine.contains("auto keeps MTP on Mlx bf16"),
        "{mlx_bf16_dspine}"
    );
    assert_eq!(
        auto_keeps_mtp(DecodeBackend::CandleCuda, dflash2, Some("bf16")),
        None
    );
    let cuda_bf16_dspine = auto_keeps_mtp(
        DecodeBackend::CandleCuda,
        Some(BlockDraftFormat::DSpine),
        Some("bf16"),
    )
    .unwrap();
    assert!(
        cuda_bf16_dspine.contains("auto keeps MTP on CandleCuda bf16"),
        "{cuda_bf16_dspine}"
    );
    for tier in ["q4", "q8"] {
        let cuda = auto_keeps_mtp(DecodeBackend::CandleCuda, dflash2, Some(tier)).unwrap();
        assert!(
            cuda.contains(&format!("auto keeps MTP on CandleCuda {tier}")),
            "{cuda}"
        );
    }
    assert!(auto_keeps_mtp(DecodeBackend::Mlx, dflash2, None).is_some());
    assert!(auto_keeps_mtp(DecodeBackend::Mlx, None, Some("q4")).is_some());
}

/// Every tiered describer maps to an engine family, and a family string the engine has no rows for
/// keeps MTP instead of borrowing another model's decision.
#[test]
fn every_describer_has_a_draft_family_and_an_unknown_one_borrows_none() {
    use super::draft_family;
    use sceneworks_core::dataset_batch_describe::{TieredDescriber, TIERED_DESCRIBERS};
    for describer in TIERED_DESCRIBERS {
        assert!(draft_family(describer).is_some(), "{}", describer.family);
    }
    let unknown = TieredDescriber {
        family: "Qwen9",
        ..QWEN4_35B_A3B_DESCRIBER
    };
    assert_eq!(draft_family(&unknown), None);
    for backend in [DecodeBackend::Mlx, DecodeBackend::CandleCuda] {
        let reason = auto_keeps_mtp(
            &unknown,
            backend,
            Some(BlockDraftFormat::DFlash2),
            Some("q4"),
        );
        assert!(reason.is_some(), "{backend:?}");
    }
}

/// Qwen4's draft was measured faster than MTP on every backend and tier, so `auto` runs it where
/// Qwen3.8-27B keeps MTP (Candle/CUDA q4 and q8) as well as where both run it, and the load names it
/// at q8.
#[test]
fn qwen4_runs_its_draft_on_every_backend_and_tier() {
    let (data, _guard) = isolated();
    let qwen4 = QWEN4_35B_A3B_DESCRIBER;
    let repo = qwen4.block_draft_repos[0];
    let dir = install(data.path(), repo, None);
    install(data.path(), DFLASH2, None);
    for backend in [DecodeBackend::Mlx, DecodeBackend::CandleCuda] {
        for tier in ["q4", "q8", "bf16"] {
            let draft =
                installed_block_draft_on(backend, data.path(), qwen4.model_id, Some(tier)).unwrap();
            assert_eq!((draft.repo.as_str(), &draft.dir), (repo, &dir));
            assert!(
                draft.auto_runs(),
                "{backend:?} {tier}: {:?}",
                draft.auto_keeps_mtp
            );
            assert_eq!(draft.precision, "q8", "{backend:?} {tier}");
            let spec = with_block_draft(LoadSpec::default(), Some(&draft));
            assert_eq!(spec.draft_source.as_deref(), dir.to_str());
        }
    }
    // Qwen3.8-27B's own decisions are unchanged: CUDA q4 still keeps MTP.
    let qwen38 = installed_block_draft_on(
        DecodeBackend::CandleCuda,
        data.path(),
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some("q4"),
    )
    .unwrap();
    assert!(!qwen38.auto_runs());
}

/// The installed draft carries `auto`'s decision for the backend, read from its config's format:
/// MLX q4 and Candle/CUDA bf16 name it at load; Candle/CUDA q4 leaves it out and records why.
#[test]
fn the_installed_draft_carries_autos_decision_for_the_backend() {
    let (data, _guard) = isolated();
    install(data.path(), DFLASH2, None);
    let mlx = installed_block_draft_on(
        DecodeBackend::Mlx,
        data.path(),
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some("q4"),
    )
    .unwrap();
    assert!(mlx.auto_runs());
    assert_eq!(mlx.decided_for, "Mlx q4");
    let spec = with_block_draft(LoadSpec::default(), Some(&mlx));
    assert!(spec.draft_source.is_some());
    let cuda_bf16 = installed_block_draft_on(
        DecodeBackend::CandleCuda,
        data.path(),
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some("bf16"),
    )
    .unwrap();
    assert!(cuda_bf16.auto_runs());
    assert_eq!(cuda_bf16.decided_for, "CandleCuda bf16");
    assert_eq!(cuda_bf16.precision, "q8");
    let cuda_bf16_spec = with_block_draft(LoadSpec::default(), Some(&cuda_bf16));
    assert!(cuda_bf16_spec.draft_source.is_some());
    assert_eq!(cuda_bf16_spec.draft_quantize, Some(Quantize::Q8));
    let cuda = installed_block_draft_on(
        DecodeBackend::CandleCuda,
        data.path(),
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some("q4"),
    )
    .unwrap();
    assert!(!cuda.auto_runs());
    assert_eq!(cuda.decided_for, "CandleCuda q4");
    assert_eq!(
        with_block_draft(LoadSpec::default(), Some(&cuda)).draft_source,
        None
    );
    assert_eq!(
        draft_fallback(Some(&cuda), None, None),
        cuda.auto_keeps_mtp.clone()
    );
}

/// A phase whose generations differ keeps the draft once any ran it and its first fallback, so its
/// record never contradicts itself, in either order.
#[test]
fn a_phase_keeps_its_first_fallback_and_the_draft_any_generation_ran() {
    let draft = choice("q4");
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/dflash2")),
        ..Default::default()
    };
    let withdrawn = DecodeReport {
        proposer: ProposerKind::Mtp,
        verify_steps: 4,
        accepted_tokens: 6,
        fallbacks: vec![AUTO_BLOCK_DRAFT_NOT_ADMITTED.to_owned()],
        ..Default::default()
    };
    let ran = linear_draft_report("q4");
    for order in [[&ran, &withdrawn], [&withdrawn, &ran]] {
        let mut tally = DecodeTally::default();
        for decode in order {
            tally.note(Some(decode), Some(&load), Some(&draft));
        }
        let record = tally.record();
        assert_eq!(record["proposer"], "mixed");
        assert_eq!(record["draft"]["repo"], DFLASH2, "{record}");
        assert_eq!(
            record["draftFallback"], AUTO_BLOCK_DRAFT_NOT_ADMITTED,
            "{record}"
        );
    }
}

/// Describe and condense get their own decode blocks: their generations are never blended.
#[test]
fn describe_and_condense_are_recorded_as_separate_blocks() {
    let draft = choice("q4");
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/dflash2")),
        ..Default::default()
    };
    let describe = DecodeReport {
        proposer: ProposerKind::BlockDraft,
        verify_steps: 8,
        proposed_tokens: 32,
        accepted_tokens: 12,
        ..Default::default()
    };
    let mut job = DescribeDecode::default();
    job.note(
        DecodePhase::Describe,
        Some(&describe),
        Some(&load),
        Some(&draft),
    );
    job.note(
        DecodePhase::Condense,
        Some(&linear_draft_report("q4")),
        Some(&load),
        Some(&draft),
    );
    let record = job.record();
    assert_eq!(record["describe"]["verify"], "linear");
    assert_eq!(record["describe"]["targetPasses"], 8);
    assert_eq!(record["describe"]["acceptedTokensPerPass"], 1.5);
    assert_eq!(record["condense"]["verify"], "linear");
    assert_eq!(record["condense"]["targetPasses"], 10);
    assert_eq!(record["condense"]["acceptedTokensPerPass"], 1.8);
    assert_eq!(record["condense"]["draft"]["precision"], "q4");

    // A phase whose generations differ says so rather than keeping the last one.
    let mut mixed = DecodeTally::default();
    mixed.note(Some(&describe), Some(&load), Some(&draft));
    let mtp = DecodeReport {
        proposer: ProposerKind::Mtp,
        tree_verify: Some(TreeVerifyReport::default()),
        ..Default::default()
    };
    mixed.note(Some(&mtp), Some(&load), Some(&draft));
    let mixed = mixed.record();
    assert_eq!(mixed["proposer"], "mixed");
    assert_eq!(mixed["proposers"], json!(["block_draft", "mtp"]));
    assert_eq!(mixed["verify"], "mixed");
}

#[test]
fn a_describer_without_an_installed_draft_records_its_own_rows_reason() {
    let shared = DescribeDecode::shared("block draft: this describer has none");
    let mut job = shared.lock().expect("tally");
    for (phase, key) in [
        (DecodePhase::Describe, "describe"),
        (DecodePhase::Condense, "condense"),
    ] {
        job.note(phase, Some(&linear_draft_report("q8")), None, None);
        assert_eq!(
            job.record()[key]["draftFallback"],
            "block draft: this describer has none"
        );
    }
}

/// SW-F394 AT3: each phase records its decode speed over its timed generations only.
#[test]
fn each_phase_records_its_decode_speed() {
    let mut job = DescribeDecode::default();
    assert_eq!(
        job.record()["describe"]["decodeTokensPerSecond"],
        Value::Null
    );
    job.note_speed(DecodePhase::Describe, 300, Some(2.0));
    job.note_speed(DecodePhase::Describe, 100, Some(2.0));
    // A generation without a timing (a batched generate) counts its tokens but not in the speed.
    job.note_speed(DecodePhase::Describe, 500, None);
    job.note_speed(DecodePhase::Condense, 90, Some(1.5));
    let record = job.record();
    assert_eq!(record["describe"]["generatedTokens"], 900);
    assert_eq!(record["describe"]["timedTokens"], 400);
    assert_eq!(record["describe"]["untimedGenerations"], 1);
    assert_eq!(record["describe"]["decodeSeconds"], 4.0);
    assert_eq!(record["describe"]["decodeTokensPerSecond"], 100.0);
    assert_eq!(record["condense"]["decodeTokensPerSecond"], 60.0);
}

/// A batch whose generations all came back untimed records their tokens and a null speed, not
/// zero tokens.
#[test]
fn an_untimed_batch_records_its_tokens_and_no_speed() {
    let mut job = DescribeDecode::default();
    for tokens in [120, 80, 200] {
        job.note_speed(DecodePhase::Describe, tokens, None);
    }
    let record = &job.record()["describe"];
    assert_eq!(record["generatedTokens"], 400);
    assert_eq!(record["timedTokens"], 0);
    assert_eq!(record["untimedGenerations"], 3);
    assert_eq!(record["decodeTokensPerSecond"], Value::Null);
}

#[test]
fn the_no_fit_probe_reads_the_targets_load_estimate() {
    let error = "Qwen3.8 27B describer load failed: invalid request: load admission: loading \
                 this model requires an estimated 31234567890 bytes of resident weights and \
                 load-time conversions but only 1 bytes are available; free memory";
    assert_eq!(refused_load_estimate(error), Some(31_234_567_890));
    assert_eq!(refused_load_estimate("out of memory"), None);
}

/// SW-7430 (OPT-3): dense `bf16` targets receive `draft_lm_head_quantize = Some(Q8)` when the
/// engine's measured table prefers the draft with a quantized shadow head, quantized `q4`/`q8`
/// tiers leave `draft_lm_head_quantize = None`, and non-preferred drafts never attach a shadow
/// head.
#[test]
fn bf16_targets_get_recommended_shadow_lm_head_and_quantized_tiers_leave_it_none() {
    let (data, _guard) = isolated();
    install(data.path(), DFLASH2, None);

    let mlx_bf16 = installed_block_draft_on(
        DecodeBackend::Mlx,
        data.path(),
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some("bf16"),
    )
    .unwrap();
    assert!(mlx_bf16.auto_runs());
    assert_eq!(
        mlx_bf16.lm_head_quantize(),
        recommended_draft_lm_head_quantize(
            DecodeBackend::Mlx,
            BlockDraftFamily::Qwen35,
            BlockDraftFormat::DFlash2,
            "bf16",
        )
    );
    assert_eq!(mlx_bf16.lm_head_quantize(), Some(Quantize::Q8));
    assert_eq!(
        mlx_bf16.verify,
        recommended_block_draft_verify(
            DecodeBackend::Mlx,
            BlockDraftFamily::Qwen35,
            BlockDraftFormat::DFlash2,
            "bf16",
        )
    );
    let mlx_bf16_spec = with_block_draft(LoadSpec::default(), Some(&mlx_bf16));
    assert!(mlx_bf16_spec.draft_source.is_some());
    assert_eq!(mlx_bf16_spec.draft_quantize, Some(Quantize::Q8));
    assert_eq!(mlx_bf16_spec.draft_lm_head_quantize, Some(Quantize::Q8));

    // Quantized tiers (`q4`/`q8`) always leave `draft_lm_head_quantize = None`.
    for tier in ["q4", "q8"] {
        for backend in [DecodeBackend::Mlx, DecodeBackend::CandleCuda] {
            let draft = installed_block_draft_on(
                backend,
                data.path(),
                QWEN38_27B_DESCRIBER_MODEL_ID,
                Some(tier),
            )
            .unwrap();
            assert_eq!(draft.lm_head_quantize(), None, "{backend:?} {tier}");
            let spec = with_block_draft(LoadSpec::default(), Some(&draft));
            assert_eq!(spec.draft_lm_head_quantize, None, "{backend:?} {tier}");
        }
    }

    // DSpine on MLX/Candle bf16 has `prefer: false` even though its row records `Some(Q8)`:
    // `with_block_draft` leaves the draft and shadow head completely unset.
    let (dspine_data, _dspine_guard) = isolated();
    install(dspine_data.path(), DSPINE, None);
    for backend in [DecodeBackend::Mlx, DecodeBackend::CandleCuda] {
        let dspine_bf16 = installed_block_draft_on(
            backend,
            dspine_data.path(),
            QWEN38_27B_DESCRIBER_MODEL_ID,
            Some("bf16"),
        )
        .unwrap();
        assert!(!dspine_bf16.auto_runs(), "{backend:?} DSpine bf16");
        let spec = with_block_draft(LoadSpec::default(), Some(&dspine_bf16));
        assert_eq!(spec.draft_source, None);
        assert_eq!(spec.draft_quantize, None);
        assert_eq!(spec.draft_lm_head_quantize, None);
    }
}

/// SW-7430 (OPT-3 / E11): optimized composition drops block draft, draft quantization, and
/// shadow LM head cleanly so the target runs at minimum memory.
#[test]
fn optimized_composition_drops_block_draft_and_shadow_lm_head_cleanly() {
    let mut bf16_draft = choice("q8");
    bf16_draft.decided_for = "Mlx bf16".to_owned();
    bf16_draft.lm_head_precision = Some("q8");

    let resident =
        with_block_draft_for_composition(LoadSpec::dense("/hub/bf16"), Some(&bf16_draft), true);
    assert_eq!(resident.draft_source.as_deref(), Some("/hub/dflash2"));
    assert_eq!(resident.draft_quantize, Some(Quantize::Q8));
    assert_eq!(resident.draft_lm_head_quantize, Some(Quantize::Q8));

    // Starting either from a clean spec or one that already carried draft fields, optimized
    // composition (`allow_block_draft = false`) strips all three cleanly.
    for base in [LoadSpec::dense("/hub/bf16"), resident] {
        let optimized = with_block_draft_for_composition(base, Some(&bf16_draft), false);
        assert_eq!(optimized.draft_source, None);
        assert_eq!(optimized.draft_quantize, None);
        assert_eq!(optimized.draft_lm_head_quantize, None);
    }
}

/// SW-7430 (OPT-3): `request_speculation` selects `SpeculativeVerify` from the engine's measured
/// decision table (`draft.verify` / `recommended_block_draft_verify`) and drops speculation &
/// tree workspace cleanly in optimized composition.
#[test]
fn request_speculation_follows_decision_table_and_drops_in_optimized_composition() {
    let (data, _guard) = isolated();
    install(data.path(), DFLASH2, None);
    let mlx_bf16 = installed_block_draft_on(
        DecodeBackend::Mlx,
        data.path(),
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some("bf16"),
    )
    .unwrap();
    let expected_verify = recommended_block_draft_verify(
        DecodeBackend::Mlx,
        BlockDraftFamily::Qwen35,
        BlockDraftFormat::DFlash2,
        "bf16",
    );
    assert_eq!(
        request_speculation(Some(Speculative::Auto), Some(&mlx_bf16), true),
        (Some(Speculative::Auto), expected_verify)
    );
    assert_eq!(
        expansion_speculation(Some(&mlx_bf16), true),
        (Some(Speculative::Auto), expected_verify)
    );

    // When a measured decision table row selects Tree verification, `request_speculation`
    // forwards it rather than hardcoding Linear; a non-preferred draft keeps Linear.
    let tree_verify = SpeculativeVerify::Tree { max_rows: 16 };
    let mut tree_choice = choice("q8");
    tree_choice.verify = tree_verify;
    assert_eq!(
        request_speculation(Some(Speculative::Auto), Some(&tree_choice), true),
        (Some(Speculative::Auto), tree_verify)
    );
    let mut non_preferred_tree = kept("q8");
    non_preferred_tree.verify = tree_verify;
    assert_eq!(
        request_speculation(Some(Speculative::Auto), Some(&non_preferred_tree), true),
        (Some(Speculative::Auto), SpeculativeVerify::Linear)
    );

    // Optimized composition (`allow_block_draft = false`) drops block draft & tree workspace.
    assert_eq!(
        request_speculation(Some(Speculative::Auto), Some(&tree_choice), false),
        (Some(Speculative::Off), SpeculativeVerify::Linear)
    );
    assert_eq!(
        expansion_speculation(Some(&tree_choice), false),
        (Some(Speculative::Off), SpeculativeVerify::Linear)
    );
    assert_eq!(
        request_speculation(None, Some(&tree_choice), false),
        (None, SpeculativeVerify::Linear)
    );
}

/// SW-7432 (OPT-5): `BATCH_SPECULATIVE_NOT_ADMITTED` from batched continuous decoding surfaces in
/// `draftFallback`, `fallbacks`, and `batchSpeculativeFallbacks`.
#[test]
fn batch_speculative_not_admitted_surfaces_in_decode_tally_and_draft_fallback() {
    let draft = choice("q8");
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/dflash2")),
        ..Default::default()
    };
    let batch_dropped = DecodeReport {
        path: "continuous".to_owned(),
        proposer: ProposerKind::None,
        verify_steps: 12,
        proposed_tokens: 0,
        accepted_tokens: 12,
        fallbacks: vec![BATCH_SPECULATIVE_NOT_ADMITTED.to_owned()],
        ..Default::default()
    };
    let record = decode_record(Some(&batch_dropped), Some(&load), Some(&draft));
    assert_eq!(record["proposer"], "none");
    assert_eq!(record["draftFallback"], BATCH_SPECULATIVE_NOT_ADMITTED);
    assert_eq!(record["fallbacks"], json!([BATCH_SPECULATIVE_NOT_ADMITTED]));
    assert_eq!(record["batchSpeculativeFallbacks"], 1);
    assert_eq!(record["proposedTokens"], 0);
}

/// Write Google's Gemma 4 31B assistant draft snapshot at its catalog-pinned revision.
fn install_gemma4_assistant(data: &Path, skip: Option<&str>) -> PathBuf {
    use sceneworks_core::dataset_batch_describe::GEMMA4_31B_DESCRIBER_MODEL_ID;
    let row = block_draft_rows(GEMMA4_31B_DESCRIBER_MODEL_ID)
        .into_iter()
        .next()
        .expect("Gemma 4 31B ships its assistant draft");
    let dir = crate::huggingface_hub_cache_dir(data)
        .join(format!("models--{}", row.repo.replace('/', "--")))
        .join("snapshots")
        .join(&row.revision);
    std::fs::create_dir_all(&dir).unwrap();
    for file in row.files.iter().filter(|file| Some(file.as_str()) != skip) {
        let body = if file == "config.json" {
            r#"{"architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4_assistant"}"#
                .to_owned()
        } else {
            "x".to_owned()
        };
        std::fs::write(dir.join(file), body).unwrap();
    }
    dir
}

/// SW-7415: Gemma 4 31B loads Google's assistant draft unquantized (`draft_quantize: None`) where
/// `gemma4_31b_draft_preference` prefers `DraftModel` (CUDA q4/q8/bf16 and MLX q4/bf16), and uses
/// `BlockDraft` (DFlash2) as the tie-breaker on MLX q8 when both drafts are installed while still
/// running the assistant unquantized when only the assistant is installed.
#[test]
fn gemma4_31b_assistant_draft_loads_unquantized_when_preferred() {
    use sceneworks_core::dataset_batch_describe::{
        GEMMA4_31B_ASSISTANT_DRAFT_REPO, GEMMA4_31B_DESCRIBER_MODEL_ID,
    };
    let (data, _guard) = isolated();
    // Missing or partial assistant snapshot is not considered installed.
    assert_eq!(
        installed_block_draft_on(
            DecodeBackend::CandleCuda,
            data.path(),
            GEMMA4_31B_DESCRIBER_MODEL_ID,
            Some("q4"),
        ),
        None
    );
    install_gemma4_assistant(data.path(), Some("model.safetensors"));
    assert_eq!(
        installed_block_draft_on(
            DecodeBackend::CandleCuda,
            data.path(),
            GEMMA4_31B_DESCRIBER_MODEL_ID,
            Some("q4"),
        ),
        None
    );

    let dir = install_gemma4_assistant(data.path(), None);
    for (backend, tier) in [
        (DecodeBackend::CandleCuda, "q4"),
        (DecodeBackend::CandleCuda, "q8"),
        (DecodeBackend::CandleCuda, "bf16"),
        (DecodeBackend::Mlx, "q4"),
        (DecodeBackend::Mlx, "bf16"),
    ] {
        let draft = installed_block_draft_on(
            backend,
            data.path(),
            GEMMA4_31B_DESCRIBER_MODEL_ID,
            Some(tier),
        )
        .expect("assistant draft is installed");
        assert_eq!(draft.repo, GEMMA4_31B_ASSISTANT_DRAFT_REPO);
        assert_eq!(draft.dir, dir);
        assert_eq!(draft.precision, "bf16");
        assert!(
            draft.auto_runs(),
            "{backend:?} {tier}: {:?}",
            draft.auto_keeps_mtp
        );
        let spec = with_block_draft(LoadSpec::default(), Some(&draft));
        assert_eq!(spec.draft_source.as_deref(), dir.to_str());
        assert_eq!(
            spec.draft_quantize, None,
            "assistant draft must remain BF16 unquantized on {backend:?} {tier}"
        );
    }

    // MLX q8 prefers BlockDraft (DFlash2) only as a tie-breaker when both drafts are resident.
    // When only the assistant is installed, `auto` still loads it unquantized (matching
    // `core_llm::resolve_auto_candidates`). When both DFlash2 and assistant are installed,
    // `select_preferred_installed_draft` chooses DFlash2 on MLX q8 and assistant on CUDA/MLX q4/bf16.
    let mlx_q8 = installed_block_draft_on(
        DecodeBackend::Mlx,
        data.path(),
        GEMMA4_31B_DESCRIBER_MODEL_ID,
        Some("q8"),
    )
    .expect("assistant draft is installed");
    assert!(mlx_q8.auto_runs(), "{:?}", mlx_q8.auto_keeps_mtp);
    assert_eq!(mlx_q8.precision, "bf16");
    let spec = with_block_draft(LoadSpec::default(), Some(&mlx_q8));
    assert_eq!(spec.draft_source.as_deref(), dir.to_str());
    assert_eq!(spec.draft_quantize, None);

    let dflash_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dflash_dir.path().join("config.json"),
        format!(
            r#"{{"architectures": ["{}"]}}"#,
            BlockDraftFormat::DFlash2.architecture()
        ),
    )
    .unwrap();
    let dflash_mlx_q8 = evaluate_installed_draft(
        &sceneworks_core::dataset_batch_describe::GEMMA4_31B_DESCRIBER,
        DecodeBackend::Mlx,
        Some("q8"),
        "RedHatAI/gemma-4-31B-it-speculator.dflash2".to_owned(),
        "b0cd01b4918aae6b6388272950c4f9851734674b".to_owned(),
        dflash_dir.path().to_path_buf(),
    );
    let selected = select_preferred_installed_draft(
        &sceneworks_core::dataset_batch_describe::GEMMA4_31B_DESCRIBER,
        DecodeBackend::Mlx,
        Some("q8"),
        vec![mlx_q8, dflash_mlx_q8],
    )
    .expect("one draft selected");
    assert_eq!(selected.repo, "RedHatAI/gemma-4-31B-it-speculator.dflash2");
    assert_eq!(selected.precision, "q8");

    // On MLX bf16, assistant draft beats DFlash2 when both are installed (AT3 c1e680d34).
    let assistant_mlx_bf16 = installed_block_draft_on(
        DecodeBackend::Mlx,
        data.path(),
        GEMMA4_31B_DESCRIBER_MODEL_ID,
        Some("bf16"),
    )
    .expect("assistant draft is installed");
    let dflash_mlx_bf16 = evaluate_installed_draft(
        &sceneworks_core::dataset_batch_describe::GEMMA4_31B_DESCRIBER,
        DecodeBackend::Mlx,
        Some("bf16"),
        "RedHatAI/gemma-4-31B-it-speculator.dflash2".to_owned(),
        "b0cd01b4918aae6b6388272950c4f9851734674b".to_owned(),
        dflash_dir.path().to_path_buf(),
    );
    let selected_bf16 = select_preferred_installed_draft(
        &sceneworks_core::dataset_batch_describe::GEMMA4_31B_DESCRIBER,
        DecodeBackend::Mlx,
        Some("bf16"),
        vec![dflash_mlx_bf16, assistant_mlx_bf16],
    )
    .expect("one draft selected");
    assert_eq!(selected_bf16.repo, GEMMA4_31B_ASSISTANT_DRAFT_REPO);
    assert_eq!(selected_bf16.precision, "bf16");
}

/// SW-7415: RedHat's DFlash2 block draft for Gemma 4 31B loads at q8 where `auto_block_draft_decision`
/// prefers it (MLX q8) and falls back cleanly (naming assistant preference, never MTP) on CUDA
/// and MLX q4/bf16.
#[test]
fn gemma4_31b_dflash2_block_draft_respects_engine_decisions_and_never_mentions_mtp() {
    use sceneworks_core::dataset_batch_describe::{GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_DESCRIBER};
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        format!(
            r#"{{"architectures": ["{}"]}}"#,
            BlockDraftFormat::DFlash2.architecture()
        ),
    )
    .unwrap();

    let mlx_q8 = evaluate_installed_draft(
        &GEMMA4_31B_DESCRIBER,
        DecodeBackend::Mlx,
        Some("q8"),
        "RedHatAI/gemma-4-31B-it-speculator.dflash2".to_owned(),
        "b0cd01b4918aae6b6388272950c4f9851734674b".to_owned(),
        dir.path().to_path_buf(),
    );
    assert!(mlx_q8.auto_runs(), "{:?}", mlx_q8.auto_keeps_mtp);
    assert_eq!(mlx_q8.precision, "q8");
    let spec = with_block_draft(LoadSpec::default(), Some(&mlx_q8));
    assert_eq!(spec.draft_source.as_deref(), dir.path().to_str());
    assert_eq!(spec.draft_quantize, Some(Quantize::Q8));

    for (backend, tier) in [
        (DecodeBackend::CandleCuda, "q4"),
        (DecodeBackend::CandleCuda, "q8"),
        (DecodeBackend::CandleCuda, "bf16"),
        (DecodeBackend::Mlx, "q4"),
        (DecodeBackend::Mlx, "bf16"),
    ] {
        let skipped = evaluate_installed_draft(
            &GEMMA4_31B_DESCRIBER,
            backend,
            Some(tier),
            "RedHatAI/gemma-4-31B-it-speculator.dflash2".to_owned(),
            "b0cd01b4918aae6b6388272950c4f9851734674b".to_owned(),
            dir.path().to_path_buf(),
        );
        assert!(!skipped.auto_runs(), "{backend:?} {tier}");
        let reason = skipped.auto_keeps_mtp.as_deref().unwrap();
        assert!(reason.contains("auto prefers assistant draft"), "{reason}");
        assert!(!reason.contains("MTP"), "{reason}");
    }

    // Gemma 4 26B-A4B ships no draft and runs plain decoding.
    let (data, _guard) = isolated();
    assert_eq!(
        installed_block_draft_on(
            DecodeBackend::CandleCuda,
            data.path(),
            GEMMA4_26B_A4B_DESCRIBER.model_id,
            Some("q4"),
        ),
        None
    );
    let moe_skip = auto_keeps_mtp(
        &GEMMA4_26B_A4B_DESCRIBER,
        DecodeBackend::CandleCuda,
        Some(BlockDraftFormat::DFlash2),
        Some("q4"),
    )
    .unwrap();
    assert!(moe_skip.contains("auto runs plain decoding"), "{moe_skip}");
    assert!(!moe_skip.contains("MTP"), "{moe_skip}");
}

/// SW-7415: `DecodeTally` and `draft_fallback` record `proposer: "draft_model"` and handle
/// `AUTO_DRAFT_MODEL_NOT_ADMITTED` cleanly when the assistant draft is withheld by request memory.
#[test]
fn decode_tally_and_fallback_handle_draft_model_proposer() {
    use gen_core::core_llm::AUTO_DRAFT_MODEL_NOT_ADMITTED;
    use sceneworks_core::dataset_batch_describe::GEMMA4_31B_ASSISTANT_DRAFT_REPO;

    let draft = BlockDraftChoice {
        repo: GEMMA4_31B_ASSISTANT_DRAFT_REPO.to_owned(),
        revision: "627c5ec1458b9086b841a91e0512fd31fd2fbbf1".to_owned(),
        dir: PathBuf::from("/hub/gemma4-assistant"),
        precision: "bf16",
        lm_head_precision: None,
        decided_for: "CandleCuda q4".to_owned(),
        auto_keeps_mtp: None,
        verify: SpeculativeVerify::Linear,
    };
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/gemma4-assistant")),
        ..Default::default()
    };
    let decode = DecodeReport {
        proposer: ProposerKind::DraftModel,
        draft: Some(DecodeDraft {
            source: "/hub/gemma4-assistant".to_owned(),
            format: "gemma4_assistant".to_owned(),
            precision: "bf16".to_owned(),
        }),
        verify_steps: 10,
        proposed_tokens: 40,
        accepted_tokens: 25,
        ..Default::default()
    };
    let record = decode_record(Some(&decode), Some(&load), Some(&draft));
    assert_eq!(record["proposer"], "draft_model");
    assert_eq!(record["draft"]["repo"], GEMMA4_31B_ASSISTANT_DRAFT_REPO);
    assert_eq!(record["draft"]["precision"], "bf16");
    assert_eq!(record["acceptedTokensPerPass"], 2.5);
    assert_eq!(record["draftFallback"], Value::Null);
    assert!(SmokeDraftCheck::On.check(&record, Some(&draft)).is_ok());

    // Candle/CUDA currently emits `ProposerKind::DraftModel` with `decode.draft == None`;
    // `DecodeTally::note` must still synthesize `record["draft"]` from `draft` + `load`.
    let candle_decode = DecodeReport {
        proposer: ProposerKind::DraftModel,
        draft: None,
        verify_steps: 10,
        proposed_tokens: 40,
        accepted_tokens: 25,
        ..Default::default()
    };
    let candle_record = decode_record(Some(&candle_decode), Some(&load), Some(&draft));
    assert_eq!(candle_record["proposer"], "draft_model");
    assert_eq!(
        candle_record["draft"]["repo"],
        GEMMA4_31B_ASSISTANT_DRAFT_REPO
    );
    assert_eq!(
        candle_record["draft"]["revision"],
        "627c5ec1458b9086b841a91e0512fd31fd2fbbf1"
    );
    assert_eq!(candle_record["draft"]["source"], "/hub/gemma4-assistant");
    assert_eq!(candle_record["draft"]["format"], "gemma4_assistant");
    assert_eq!(candle_record["draft"]["precision"], "bf16");
    assert_eq!(candle_record["draftFallback"], Value::Null);
    assert!(SmokeDraftCheck::On
        .check(&candle_record, Some(&draft))
        .is_ok());
    assert!(SmokeDraftCheck::NoFit
        .check(&candle_record, Some(&draft))
        .is_err());

    let missing_load_fallback = draft_fallback(Some(&draft), None, Some(&candle_decode)).unwrap();
    assert!(
        missing_load_fallback.starts_with("draft model:"),
        "{missing_load_fallback}"
    );

    let withdrawn = DecodeReport {
        proposer: ProposerKind::None,
        verify_steps: 10,
        accepted_tokens: 10,
        fallbacks: vec![AUTO_DRAFT_MODEL_NOT_ADMITTED.to_owned()],
        ..Default::default()
    };
    let fallback_record = decode_record(Some(&withdrawn), Some(&load), Some(&draft));
    assert_eq!(fallback_record["proposer"], "none");
    assert_eq!(
        fallback_record["draftFallback"],
        AUTO_DRAFT_MODEL_NOT_ADMITTED
    );
}

#[test]
fn decode_tally_accumulates_lookup_cascade_telemetry() {
    use gen_core::core_llm::AdaptiveSpeculativeReport;
    let draft = choice("q8");
    let load = LoadReport {
        draft: Some(DraftReport::resident("/hub/dflash2")),
        ..Default::default()
    };
    let mut adaptive1 =
        AdaptiveSpeculativeReport::explicit(ProposerKind::BlockDraft, 7, None, None);
    adaptive1.lookup_cascade_steps = 6;
    adaptive1.lookup_cascade_accepted = 31;
    let gen1 = DecodeReport {
        proposer: ProposerKind::BlockDraft,
        verify_steps: 20,
        proposed_tokens: 140,
        accepted_tokens: 72,
        adaptive_speculative: Some(adaptive1),
        ..Default::default()
    };
    let mut adaptive2 =
        AdaptiveSpeculativeReport::explicit(ProposerKind::BlockDraft, 7, None, None);
    adaptive2.lookup_cascade_steps = 4;
    adaptive2.lookup_cascade_accepted = 19;
    let gen2 = DecodeReport {
        proposer: ProposerKind::BlockDraft,
        verify_steps: 15,
        proposed_tokens: 105,
        accepted_tokens: 54,
        adaptive_speculative: Some(adaptive2),
        ..Default::default()
    };
    let mut tally = DecodeTally::default();
    tally.note(Some(&gen1), Some(&load), Some(&draft));
    tally.note(Some(&gen2), Some(&load), Some(&draft));
    let record = tally.record();
    assert_eq!(record["lookupCascadeSteps"], 10);
    assert_eq!(record["lookupCascadeAccepted"], 50);
}

#[test]
fn with_block_draft_propagates_recommended_draft_lm_head_quantize() {
    let base = LoadSpec {
        source: "/hub/bf16".to_owned(),
        ..Default::default()
    };
    let mut draft = choice("q8");
    draft.lm_head_precision = Some("q8");
    let loaded = with_block_draft(base.clone(), Some(&draft));
    assert_eq!(loaded.draft_quantize, Some(Quantize::Q8));
    assert_eq!(loaded.draft_lm_head_quantize, Some(Quantize::Q8));

    let mut skipped = kept("q8");
    skipped.lm_head_precision = Some("q8");
    let skipped_load = with_block_draft(base, Some(&skipped));
    assert_eq!(skipped_load.draft_source, None);
    assert_eq!(skipped_load.draft_lm_head_quantize, None);
}

#[test]
fn evaluate_installed_draft_populates_recommended_lm_head_precision() {
    let (data, _guard) = isolated();
    let dir = install(data.path(), DFLASH2, None);

    let bf16_mlx = evaluate_installed_draft(
        &QWEN38_27B_DESCRIBER,
        DecodeBackend::Mlx,
        Some("bf16"),
        DFLASH2.to_owned(),
        "7e2ad844c0abefffd6f84340c7ed7bb654f4df3e".to_owned(),
        dir.clone(),
    );
    assert_eq!(
        bf16_mlx.lm_head_precision,
        gen_core::core_llm::recommended_draft_lm_head_quantize(
            DecodeBackend::Mlx,
            gen_core::core_llm::BlockDraftFamily::Qwen35,
            BlockDraftFormat::DFlash2,
            "bf16",
        )
        .and_then(|q| match q {
            Quantize::Q8 => Some("q8"),
            Quantize::Q4 => Some("q4"),
            _ => None,
        })
    );

    let q4_mlx = evaluate_installed_draft(
        &QWEN38_27B_DESCRIBER,
        DecodeBackend::Mlx,
        Some("q4"),
        DFLASH2.to_owned(),
        "7e2ad844c0abefffd6f84340c7ed7bb654f4df3e".to_owned(),
        dir,
    );
    assert_eq!(q4_mlx.lm_head_precision, None);
}
