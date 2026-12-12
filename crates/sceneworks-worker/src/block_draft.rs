//! The block drafter of the tiered describers and the H3 prompt expander (SW-7204, feature SW-F374
//! E1 and E4). Which drafts a describer has is its row in
//! [`sceneworks_core::dataset_batch_describe::TIERED_DESCRIBERS`], and so is whether the engine's
//! speed decisions were measured on that model; the measurements below are Qwen3.8-27B's.
//!
//! Both products load a tier through the refine cache. When one of the catalog entry's block drafts
//! (soft co-requisites, SW-7203) is installed at its pinned revision and `auto` prefers it for this
//! model on this backend and tier ([`auto_keeps_mtp`]), the load names it in
//! [`LoadSpec::draft_source`] at the precision the describer's row gives for the tier. Where `auto`
//! keeps MTP the load leaves the draft out, so it is neither loaded nor priced, and the job record
//! says why. The engine's decisions are keyed by model family: Qwen3.8-27B and Qwen4 each have
//! their own measured rows.
//!
//! Every describe, condense and expansion request sends `speculative: auto`, checked linearly
//! ([`request_speculation`]). Since SW-7200 and SW-F391 the engine's `auto` chooses the proposer
//! from measured decisions (`core_llm::AUTO_BLOCK_DRAFT_DECISIONS`): on MLX it runs a resident
//! block draft ahead of the native MTP head on the q4 and q8 tiers, and on Candle/CUDA it runs
//! DFlash2 ahead of MTP on the unquantized `bf16` tier (RTX PRO 6000 campaign `47280977455`:
//! `60.1 tok/s` linear vs `41.8 tok/s` MTP, beating MTP on every prompt); on Candle/CUDA `q4`/`q8`
//! and unmeasured tiers it keeps MTP. Only `auto` arms the engine's acceptance monitor, which
//! demotes a proposer to plain decoding on a request where it measures slower. Linear checking
//! remains the default: even with SW-F391's fused GDN tree kernels and bucketed CUDA graphs,
//! linear DFlash2 (`60.1 tok/s`) still outperformed adaptive tree verification (`49.1 tok/s`) on
//! RTX PRO 6000 BF16; callers can still opt into adaptive tree checking explicitly where needed.
//!
//! Memory: the engine's own load admission prices the draft beside the target (its weights at
//! that precision and the draft cache) and, when they do not fit, loads the target alone and names
//! the refusal in its load report. The tier is never refused for the draft's sake: the worker's
//! tier floor prices the target only. When a request's own memory refuses `auto`'s block draft, the
//! engine resolves `auto` again without it (MTP) and names
//! [`AUTO_BLOCK_DRAFT_NOT_ADMITTED`](gen_core::core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED). Either way
//! the job record says why the draft did not run.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gen_core::core_llm::{
    auto_block_draft_decision, gemma4_31b_draft_preference, recommended_block_draft_verify,
    recommended_draft_lm_head_quantize, BlockDraftFamily, BlockDraftFormat, DecodeBackend,
    DecodeReport, LoadReport, LoadSpec, Quantize, Speculative, SpeculativeProposer,
    SpeculativeVerify, AUTO_BLOCK_DRAFT_NOT_ADMITTED, AUTO_DRAFT_MODEL_NOT_ADMITTED,
    BATCH_SPECULATIVE_NOT_ADMITTED,
};
use sceneworks_core::dataset_batch_describe::{TieredDescriber, GEMMA4_31B_DESCRIBER_MODEL_ID};
use serde_json::{json, Value};

/// The `draftFallback` reason when no Qwen3.8-27B block draft is installed.
pub(crate) const NO_DRAFT_INSTALLED: &str =
    sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER.no_block_draft;

/// The decode backend this build's describer and expander loads run on: MLX on macOS, Candle/CUDA
/// elsewhere.
const DRAFT_BACKEND: DecodeBackend = if cfg!(target_os = "macos") {
    DecodeBackend::Mlx
} else {
    DecodeBackend::CandleCuda
};

/// An installed block draft of a catalog entry, and whether `auto` runs it here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockDraftChoice {
    /// The draft's repository (`SceneWorks/qwen3.8-27b-dflash2-domain`).
    pub(crate) repo: String,
    /// Its pinned revision.
    pub(crate) revision: String,
    /// The pinned snapshot folder the load reads.
    pub(crate) dir: PathBuf,
    /// The load precision (`q8`, `q4`).
    pub(crate) precision: &'static str,
    /// Optional draft-only shadow `lm_head` quantization precision (`"q8"` / `"q4"`) recommended for
    /// dense BF16 targets (`core_llm::recommended_draft_lm_head_quantize`, SW-7353 / SW-7363).
    pub(crate) lm_head_precision: Option<&'static str>,
    /// The backend and target tier `auto`'s decision was taken for (`Mlx q4`).
    pub(crate) decided_for: String,
    /// `None` when `auto` prefers this draft on [`decided_for`](Self::decided_for), so the load
    /// names it; otherwise why `auto` keeps MTP there, and the load leaves the draft out.
    pub(crate) auto_keeps_mtp: Option<String>,
    /// Recommended verification layout from the engine's measured decision table
    /// (`recommended_block_draft_verify`, `SW-7430` / `OPT-3`).
    pub(crate) verify: SpeculativeVerify,
}

impl BlockDraftChoice {
    /// Load-time draft quantization: `q4` or `q8` for block drafts; `None` for unquantized
    /// assistant draft models (`bf16`, e.g. `google/gemma-4-31B-it-assistant`).
    fn quantize(&self) -> Option<Quantize> {
        match self.precision {
            "q4" => Some(Quantize::Q4),
            "q8" => Some(Quantize::Q8),
            _ => None,
        }
    }

    /// Optional draft-only shadow `lm_head` quantization for dense BF16 targets.
    pub(crate) fn lm_head_quantize(&self) -> Option<Quantize> {
        match self.lm_head_precision {
            Some("q4") => Some(Quantize::Q4),
            Some("q8") => Some(Quantize::Q8),
            _ => None,
        }
    }

    /// Whether this choice is an unquantized assistant draft model (`Gemma4AssistantForCausalLM`,
    /// loaded as `draft_model` at BF16) rather than a quantized block draft (`DFlash2` / `DSpine`).
    pub(crate) fn is_assistant(&self) -> bool {
        self.precision == "bf16"
    }

    /// Whether `auto` runs this draft (the load names it).
    pub(crate) fn auto_runs(&self) -> bool {
        self.auto_keeps_mtp.is_none()
    }
}

/// Whether `describer` is a Gemma 4 model (which has no native MTP head, so fallback reasons
/// describe plain decoding or assistant preference rather than keeping MTP).
fn is_gemma4(describer: &TieredDescriber) -> bool {
    describer.family == "Gemma 4"
}

/// Whether `dir`'s `config.json` declares a KV-shared Gemma 4 assistant draft model
/// (`Gemma4AssistantForCausalLM` / `model_type == "gemma4_assistant"`).
pub(crate) fn is_assistant_draft_dir(dir: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    if config.get("model_type").and_then(Value::as_str) == Some("gemma4_assistant") {
        return true;
    }
    config
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|archs| {
            archs
                .iter()
                .any(|arch| arch.as_str() == Some("Gemma4AssistantForCausalLM"))
        })
}

/// Why `auto` skips a KV-shared assistant draft model beside `describer`'s `tier` on `backend`,
/// or `None` when `gemma4_31b_draft_preference` wants speculative decoding on `(backend, tier)`.
/// In `core_llm::resolve_auto_candidates`, `preferred: BlockDraft` is a tie-breaker when both
/// drafts are resident; when only the assistant is installed, `auto` still runs `DraftModel`.
/// `installed_block_draft_on` handles preference ordering when both drafts are installed.
pub(crate) fn auto_skips_assistant_draft(
    describer: &TieredDescriber,
    backend: DecodeBackend,
    tier: Option<&str>,
) -> Option<String> {
    let Some(tier) = tier else {
        return Some(format!(
            "draft model: auto runs plain decoding on {backend:?} (no target tier named)"
        ));
    };
    if describer.model_id == GEMMA4_31B_DESCRIBER_MODEL_ID {
        return match gemma4_31b_draft_preference(backend, tier) {
            Some(pref)
                if matches!(
                    pref.preferred,
                    SpeculativeProposer::DraftModel | SpeculativeProposer::BlockDraft
                ) =>
            {
                None
            }
            Some(pref) => Some(format!(
                "draft model: auto runs plain decoding on {backend:?} {tier} ({})",
                pref.reason
            )),
            None => Some(format!(
                "draft model: auto runs plain decoding on {backend:?} {tier} (no measured preference)"
            )),
        };
    }
    Some(format!(
        "draft model: auto runs plain decoding on {backend:?} {tier} (not preferred on {} {})",
        describer.family, describer.size
    ))
}

/// Why `auto` keeps MTP (or plain decoding / assistant draft on Gemma 4, which has no MTP head)
/// instead of a resident `format` block draft beside `describer`'s `tier` on `backend`, or `None`
/// when the engine's measured decision (`core_llm::auto_block_draft_decision`, SW-7200) prefers
/// the block draft. The decision is looked up for the describer's [`BlockDraftFamily`], and only
/// for a describer it was measured on
/// ([`block_draft_measured`](TieredDescriber::block_draft_measured)).
pub(crate) fn auto_keeps_mtp(
    describer: &TieredDescriber,
    backend: DecodeBackend,
    format: Option<BlockDraftFormat>,
    tier: Option<&str>,
) -> Option<String> {
    let gemma4 = is_gemma4(describer);
    let Some(format) = format else {
        return Some(if gemma4 {
            "draft: its config.json names neither a block-draft nor assistant format; auto runs plain decoding".to_owned()
        } else {
            "block draft: its config.json names no block-draft format; auto keeps MTP".to_owned()
        });
    };
    let Some(tier) = tier else {
        return Some(if gemma4 {
            format!("block draft: auto runs plain decoding on {backend:?} (no target tier named)")
        } else {
            format!("block draft: auto keeps MTP on {backend:?} (no target tier named)")
        });
    };
    let family = draft_family(describer).filter(|_| describer.block_draft_measured);
    let Some(family) = family else {
        return Some(if gemma4 {
            format!(
                "block draft: auto runs plain decoding on {backend:?} {tier} (not measured on {} {})",
                describer.family, describer.size
            )
        } else {
            format!(
                "block draft: auto keeps MTP on {backend:?} {tier} (not measured on {} {})",
                describer.family, describer.size
            )
        });
    };
    match auto_block_draft_decision(backend, family, format, tier) {
        Some(decision) if decision.prefer => None,
        Some(decision) if gemma4 => {
            let prefers_assistant = describer.model_id == GEMMA4_31B_DESCRIBER_MODEL_ID
                && gemma4_31b_draft_preference(backend, tier)
                    .is_some_and(|pref| pref.preferred == SpeculativeProposer::DraftModel);
            if prefers_assistant {
                Some(format!(
                    "block draft: auto prefers assistant draft on {backend:?} {tier} ({})",
                    decision.reason
                ))
            } else {
                Some(format!(
                    "block draft: auto runs plain decoding on {backend:?} {tier} ({})",
                    decision.reason
                ))
            }
        }
        Some(decision) => Some(format!(
            "block draft: auto keeps MTP on {backend:?} {tier} ({})",
            decision.reason
        )),
        None if gemma4 => Some(format!(
            "block draft: auto runs plain decoding on {backend:?} {tier} (no measured decision)"
        )),
        None => Some(format!(
            "block draft: auto keeps MTP on {backend:?} {tier} (no measured decision)"
        )),
    }
}

/// The engine's measured `auto` decisions for `describer` at `tier` on this build's backend, one
/// per block-draft format: `{format, prefer, reason}`, or `{format, prefer: false, reason: null}`
/// where the engine has no row (then `auto` keeps MTP). The evidence a comparison cites for the
/// proposer each describer's `auto` runs.
#[cfg(test)]
pub(crate) fn auto_decision_rows(describer: &TieredDescriber, tier: &str) -> Vec<Value> {
    let family = draft_family(describer).filter(|_| describer.block_draft_measured);
    BlockDraftFormat::ALL
        .into_iter()
        .map(|format| {
            let row = family
                .and_then(|family| auto_block_draft_decision(DRAFT_BACKEND, family, format, tier));
            json!({
                "backend": format!("{DRAFT_BACKEND:?}"),
                "format": format.label(),
                "prefer": row.is_some_and(|row| row.prefer),
                "reason": row.map(|row| row.reason),
            })
        })
        .collect()
}

/// The engine's block-draft family of `describer`, or `None` for a family the engine has no rows
/// for (`auto` then keeps MTP / plain decoding rather than borrow another model's decision).
fn draft_family(describer: &TieredDescriber) -> Option<BlockDraftFamily> {
    match describer.family {
        "Qwen3.8" => Some(BlockDraftFamily::Qwen35),
        "Qwen4" => Some(BlockDraftFamily::Qwen4),
        "Gemma 4" => Some(BlockDraftFamily::Gemma4),
        _ => None,
    }
}

/// Evaluate one installed draft snapshot directory for `describer` on `backend` at `tier`.
/// Detects both block drafts (`DFlash2` / `DSpine`, loaded with `q4`/`q8` quantization) and
/// KV-shared assistant draft models (`Gemma4AssistantForCausalLM`, loaded unquantized at `bf16`).
pub(crate) fn evaluate_installed_draft(
    describer: &TieredDescriber,
    backend: DecodeBackend,
    tier: Option<&str>,
    repo: String,
    revision: String,
    dir: PathBuf,
) -> BlockDraftChoice {
    let decided_for = format!("{backend:?} {}", tier.unwrap_or("(no tier)"));
    if let Some(format) = BlockDraftFormat::of_dir(&dir) {
        let family = draft_family(describer).filter(|_| describer.block_draft_measured);
        let lm_head_precision = tier.and_then(|tier| {
            family
                .and_then(|family| {
                    recommended_draft_lm_head_quantize(backend, family, format, tier)
                })
                .and_then(|q| match q {
                    Quantize::Q8 => Some("q8"),
                    Quantize::Q4 => Some("q4"),
                    _ => None,
                })
        });
        let verify = match (family, tier) {
            (Some(family), Some(tier)) => {
                recommended_block_draft_verify(backend, family, format, tier)
            }
            _ => SpeculativeVerify::Linear,
        };
        return BlockDraftChoice {
            auto_keeps_mtp: auto_keeps_mtp(describer, backend, Some(format), tier),
            decided_for,
            repo,
            revision,
            dir,
            precision: describer.block_draft_precision(tier),
            lm_head_precision,
            verify,
        };
    }
    if is_assistant_draft_dir(&dir) {
        return BlockDraftChoice {
            auto_keeps_mtp: auto_skips_assistant_draft(describer, backend, tier),
            decided_for,
            repo,
            revision,
            dir,
            precision: "bf16",
            lm_head_precision: None,
            verify: SpeculativeVerify::Linear,
        };
    }
    BlockDraftChoice {
        auto_keeps_mtp: auto_keeps_mtp(describer, backend, None, tier),
        decided_for,
        repo,
        revision,
        dir,
        precision: describer.block_draft_precision(tier),
        lm_head_precision: None,
        verify: SpeculativeVerify::Linear,
    }
}

/// The preferred installed speculative draft of `model_id` (preference order:
/// [`sceneworks_core::dataset_batch_describe::block_draft_rows`]) whose pinned snapshot
/// holds every file its row names, with `auto`'s decision for it on this build's backend.
/// `None` when none is installed.
pub(crate) fn installed_block_draft(
    data_dir: &Path,
    model_id: &str,
    tier: Option<&str>,
) -> Option<BlockDraftChoice> {
    installed_block_draft_on(DRAFT_BACKEND, data_dir, model_id, tier)
}

/// Select the best installed draft from evaluated candidates for `describer` on `(backend, tier)`.
/// When multiple runnable drafts are installed for Gemma 4 31B, prefers the one matching
/// `gemma4_31b_draft_preference(backend, tier)` (e.g., `BlockDraft` over `DraftModel` on MLX
/// `q8` when both are installed, falling back to `DraftModel` when only the assistant is
/// installed). Otherwise returns the first runnable draft, or the first installed draft so
/// `draftFallback` explains why `auto` skipped it.
pub(crate) fn select_preferred_installed_draft(
    describer: &TieredDescriber,
    backend: DecodeBackend,
    tier: Option<&str>,
    candidates: Vec<BlockDraftChoice>,
) -> Option<BlockDraftChoice> {
    let preferred_proposer = if describer.model_id == GEMMA4_31B_DESCRIBER_MODEL_ID {
        tier.and_then(|t| gemma4_31b_draft_preference(backend, t))
            .map(|row| row.preferred)
    } else {
        None
    };
    if let Some(preferred) = preferred_proposer {
        if let Some(idx) = candidates.iter().position(|choice| {
            choice.auto_runs()
                && match preferred {
                    SpeculativeProposer::DraftModel => choice.is_assistant(),
                    SpeculativeProposer::BlockDraft => !choice.is_assistant(),
                    _ => false,
                }
        }) {
            return Some(candidates.into_iter().nth(idx).unwrap());
        }
    }
    let mut first_installed: Option<BlockDraftChoice> = None;
    for choice in candidates {
        if choice.auto_runs() {
            return Some(choice);
        }
        if first_installed.is_none() {
            first_installed = Some(choice);
        }
    }
    first_installed
}

/// [`installed_block_draft`] with `auto`'s decision taken for `backend`. When multiple catalog
/// drafts are installed, prefers the one `auto` prefers on `(backend, tier)`; otherwise returns
/// the first runnable installed draft, or the first installed draft so `draftFallback` explains
/// why `auto` skipped it.
pub(crate) fn installed_block_draft_on(
    backend: DecodeBackend,
    data_dir: &Path,
    model_id: &str,
    tier: Option<&str>,
) -> Option<BlockDraftChoice> {
    use sceneworks_core::dataset_batch_describe::{block_draft_describer, block_draft_rows};
    let describer = block_draft_describer(model_id)?;
    let mut candidates = Vec::new();
    for row in block_draft_rows(model_id) {
        let Some(dir) =
            crate::model_jobs::huggingface_pinned_snapshot_dir(data_dir, &row.repo, &row.revision)
        else {
            continue;
        };
        if !row.files.iter().all(|file| dir.join(file).is_file()) {
            continue;
        }
        candidates.push(evaluate_installed_draft(
            describer,
            backend,
            tier,
            row.repo,
            row.revision,
            dir,
        ));
    }
    select_preferred_installed_draft(describer, backend, tier, candidates)
}

/// `spec` naming `draft` at its precision (and its recommended shadow `lm_head` quantization on
/// dense `bf16` targets, `SW-7430` / `OPT-3`) when there is one and `auto` runs it; a draft `auto`
/// skips is left out of the load, so it is neither loaded nor priced. Assistant draft models
/// (`bf16`) leave `draft_quantize` unset so they stay unquantized.
pub(crate) fn with_block_draft(mut spec: LoadSpec, draft: Option<&BlockDraftChoice>) -> LoadSpec {
    if let Some(draft) = draft.filter(|draft| draft.auto_runs()) {
        spec.draft_source = Some(draft.dir.to_string_lossy().into_owned());
        spec.draft_quantize = draft.quantize();
        spec.draft_lm_head_quantize = draft.lm_head_quantize();
    }
    spec
}

/// Apply `draft` to `spec` only when `allow_block_draft` is true (resident composition, `E11` /
/// `SW-7430`). In optimized composition (`allow_block_draft == false`), drops the block draft and
/// shadow LM head cleanly (`draft_source`, `draft_quantize`, `draft_lm_head_quantize` all `None`)
/// so the target runs at minimum memory.
pub(crate) fn with_block_draft_for_composition(
    mut spec: LoadSpec,
    draft: Option<&BlockDraftChoice>,
    allow_block_draft: bool,
) -> LoadSpec {
    if !allow_block_draft {
        spec.draft_source = None;
        spec.draft_quantize = None;
        spec.draft_lm_head_quantize = None;
        return spec;
    }
    with_block_draft(spec, draft)
}

/// The speculative option and verify layout a describe, condense or expansion request carries
/// (`SW-7430` / `OPT-3`):
/// - When `allow_block_draft` is `false` (optimized composition / tight budget covering only the
///   target minimum), drops speculative block-draft / tree verification cleanly so no extra
///   proposer or tree workspace is allocated (`(Some(Speculative::Off), SpeculativeVerify::Linear)`
///   when `product` asked for speculation, or `(None, SpeculativeVerify::Linear)` when `product`
///   was `None`).
/// - Otherwise keeps `product` (`auto` for every tiered describer and expander request) and
///   selects `SpeculativeVerify` from the engine's measured decision table (`draft.verify`,
///   derived from [`recommended_block_draft_verify`]) when a preferred block draft is active,
///   defaulting to [`SpeculativeVerify::Linear`].
pub(crate) fn request_speculation(
    product: Option<Speculative>,
    draft: Option<&BlockDraftChoice>,
    allow_block_draft: bool,
) -> (Option<Speculative>, SpeculativeVerify) {
    if !allow_block_draft {
        return (product.map(|_| Speculative::Off), SpeculativeVerify::Linear);
    }
    let verify = draft
        .filter(|draft| draft.auto_runs())
        .map_or(SpeculativeVerify::Linear, |draft| draft.verify);
    (product, verify)
}

/// The speculative option a Qwen3.8-27B prompt expansion (MiniMax-H3-Image-PE or the abliterated
/// describer, both Qwen3.8-27B) carries (`SW-7430` / `OPT-3`): `auto` with the engine's measured
/// verify layout from `draft`, or dropped cleanly when `allow_block_draft` is `false`.
pub(crate) fn expansion_speculation(
    draft: Option<&BlockDraftChoice>,
    allow_block_draft: bool,
) -> (Option<Speculative>, SpeculativeVerify) {
    request_speculation(Some(Speculative::Auto), draft, allow_block_draft)
}

/// Why the block draft did not run: none installed, `auto` keeps MTP over it on this backend and
/// tier (so the load left it out), the engine refused it at load (it did not fit beside the
/// target, or its config does not match; from the load report), the request's own memory
/// withdrew `auto`'s block draft ([`AUTO_BLOCK_DRAFT_NOT_ADMITTED`]), or a batched decode dropped
/// speculative verification for memory ([`BATCH_SPECULATIVE_NOT_ADMITTED`]).
pub(crate) fn draft_fallback(
    draft: Option<&BlockDraftChoice>,
    load: Option<&LoadReport>,
    decode: Option<&DecodeReport>,
) -> Option<String> {
    let Some(draft) = draft else {
        return Some(NO_DRAFT_INSTALLED.to_owned());
    };
    if let Some(reason) = &draft.auto_keeps_mtp {
        return Some(reason.clone());
    }
    match load.and_then(|load| load.draft.as_ref()) {
        Some(report) => report.refusal.clone().or_else(|| {
            decode?
                .fallbacks
                .iter()
                .find(|reason| {
                    reason.contains(AUTO_BLOCK_DRAFT_NOT_ADMITTED)
                        || reason.contains(BATCH_SPECULATIVE_NOT_ADMITTED)
                        || reason.contains(AUTO_DRAFT_MODEL_NOT_ADMITTED)
                })
                .cloned()
        }),
        None => Some(if draft.is_assistant() {
            "draft model: the engine reported no draft for this load".to_owned()
        } else {
            "block draft: the engine reported no draft for this load".to_owned()
        }),
    }
}

/// What the generations of one phase of a job (describe, condense, or one expansion) decoded with,
/// summed: one `decode` block (E1).
#[derive(Clone, Debug, Default)]
pub(crate) struct DecodeTally {
    /// Why a generation without an installed draft ran none, for a describer whose drafts are not
    /// Qwen3.8-27B's; absent is [`NO_DRAFT_INSTALLED`].
    no_draft: Option<&'static str>,
    generations: u64,
    proposers: Vec<String>,
    draft: Option<Value>,
    tree_generations: u64,
    linear_generations: u64,
    target_passes: u64,
    tree_passes: u64,
    proposed_tokens: u64,
    rows_checked: u64,
    accepted_tokens: u64,
    /// Zero-latency prompt-lookup cascade hits ahead of block drafting (`SW-7360` / `SW-7363`).
    lookup_cascade_steps: u64,
    lookup_cascade_accepted: u64,
    demotions: u64,
    batch_speculative_fallbacks: u64,
    draft_fallback: Option<String>,
    fallbacks: Vec<String>,
    /// Tokens the phase's timed generations produced, and the decode time they took (prefill
    /// excluded): the phase's decode speed.
    timed_tokens: u64,
    decode_seconds: f64,
    /// Generations the engine reported no timing for (a batched generate), and their tokens:
    /// counted, but kept out of the speed.
    untimed_generations: u64,
    untimed_tokens: u64,
}

/// Which phase of a describe job a generation belongs to: the image describe, or the text-only
/// condense. Each gets its own decode block, since their proposers and checking differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodePhase {
    Describe,
    Condense,
}

/// A describe job's decode blocks, one per phase.
#[derive(Clone, Debug, Default)]
pub(crate) struct DescribeDecode {
    describe: DecodeTally,
    condense: DecodeTally,
}

impl DescribeDecode {
    /// An empty record for a describer whose row gives `no_draft` as the reason no draft ran.
    pub(crate) fn shared(no_draft: &'static str) -> SharedDecodeTally {
        let tally = DecodeTally {
            no_draft: Some(no_draft),
            ..Default::default()
        };
        Arc::new(Mutex::new(Self {
            describe: tally.clone(),
            condense: tally,
        }))
    }

    /// Add one generation of `phase` ([`DecodeTally::note`]).
    pub(crate) fn note(
        &mut self,
        phase: DecodePhase,
        decode: Option<&DecodeReport>,
        load: Option<&LoadReport>,
        draft: Option<&BlockDraftChoice>,
    ) {
        self.phase(phase).note(decode, load, draft);
    }

    /// Add one generation's decode speed to `phase` ([`DecodeTally::note_speed`]).
    pub(crate) fn note_speed(
        &mut self,
        phase: DecodePhase,
        generated_tokens: u32,
        decode_seconds: Option<f64>,
    ) {
        self.phase(phase)
            .note_speed(generated_tokens, decode_seconds);
    }

    fn phase(&mut self, phase: DecodePhase) -> &mut DecodeTally {
        match phase {
            DecodePhase::Describe => &mut self.describe,
            DecodePhase::Condense => &mut self.condense,
        }
    }

    /// The job record's `decode` block: `{describe, condense}`, each a [`DecodeTally::record`].
    pub(crate) fn record(&self) -> Value {
        json!({ "describe": self.describe.record(), "condense": self.condense.record() })
    }
}

/// A job's decode blocks, shared by the describer's describe and condense calls.
pub(crate) type SharedDecodeTally = Arc<Mutex<DescribeDecode>>;

impl DecodeTally {
    /// Add one generation: its decode report, the load report of the model that ran it, and the
    /// block draft the load named.
    pub(crate) fn note(
        &mut self,
        decode: Option<&DecodeReport>,
        load: Option<&LoadReport>,
        draft: Option<&BlockDraftChoice>,
    ) {
        self.generations += 1;
        // The phase's first fallback stays: a later generation never erases why an earlier one ran
        // without the draft.
        if self.draft_fallback.is_none() {
            self.draft_fallback = match self.no_draft {
                Some(reason) if draft.is_none() => Some(reason.to_owned()),
                _ => draft_fallback(draft, load, decode),
            };
        }
        let Some(decode) = decode else {
            return;
        };
        let proposer = decode.proposer.label().to_owned();
        if !self.proposers.contains(&proposer) {
            self.proposers.push(proposer);
        }
        // Once any generation ran the draft, the phase names it. `mlx-llm` populates
        // `decode.draft` for both `block_draft` and `gemma4_assistant`, while `candle-llm`
        // currently sets `decode.draft` only for `block_draft` and reports `ProposerKind::DraftModel`
        // with `decode.draft == None`; synthesize the telemetry entry from `draft`/`load` in that
        // case so CUDA jobs never drop draft metadata.
        if let Some(ran) = &decode.draft {
            self.draft = Some(json!({
                "repo": draft.map(|d| d.repo.as_str()),
                "revision": draft.map(|d| d.revision.as_str()),
                "source": ran.source,
                "format": ran.format,
                "precision": ran.precision,
            }));
        } else if decode.proposer == gen_core::core_llm::ProposerKind::DraftModel {
            if let Some(choice) = draft {
                let source = load
                    .and_then(|l| l.draft.as_ref())
                    .map(|r| r.source.clone())
                    .unwrap_or_else(|| choice.dir.to_string_lossy().into_owned());
                let format = if choice.is_assistant() {
                    "gemma4_assistant"
                } else {
                    "draft_model"
                };
                self.draft = Some(json!({
                    "repo": choice.repo.as_str(),
                    "revision": choice.revision.as_str(),
                    "source": source,
                    "format": format,
                    "precision": choice.precision,
                }));
            }
        }
        match &decode.tree_verify {
            Some(tree) => {
                self.tree_generations += 1;
                self.target_passes += tree.passes;
                self.tree_passes += tree.tree_passes;
                self.proposed_tokens += decode.proposed_tokens;
                self.rows_checked += tree.rows_verified;
                self.accepted_tokens += tree.accepted_tokens;
            }
            None => {
                self.linear_generations += 1;
                self.target_passes += decode.verify_steps;
                self.proposed_tokens += decode.proposed_tokens;
                // A linear pass checks the anchor and the drafts proposed for it.
                self.rows_checked += decode.verify_steps + decode.proposed_tokens;
                self.accepted_tokens += decode.accepted_tokens;
            }
        }
        if let Some(adaptive) = &decode.adaptive_speculative {
            self.lookup_cascade_steps = self
                .lookup_cascade_steps
                .saturating_add(adaptive.lookup_cascade_steps);
            self.lookup_cascade_accepted = self
                .lookup_cascade_accepted
                .saturating_add(adaptive.lookup_cascade_accepted);
        }
        if decode.speculative_demoted_at.is_some() {
            self.demotions += 1;
        }
        if decode
            .fallbacks
            .iter()
            .any(|reason| reason.contains(BATCH_SPECULATIVE_NOT_ADMITTED))
        {
            self.batch_speculative_fallbacks += 1;
        }
        for reason in &decode.fallbacks {
            if !self.fallbacks.contains(reason) {
                self.fallbacks.push(reason.clone());
            }
        }
    }

    /// Add one generation's decode speed: the tokens it produced and its decode time. A generation
    /// whose engine reported no timing (both engines' batched generate) counts its tokens apart, so
    /// they cannot dilute the speed and are not lost from the token count.
    pub(crate) fn note_speed(&mut self, generated_tokens: u32, decode_seconds: Option<f64>) {
        match decode_seconds.filter(|seconds| seconds.is_finite() && *seconds > 0.0) {
            Some(seconds) => {
                self.timed_tokens += u64::from(generated_tokens);
                self.decode_seconds += seconds;
            }
            None => {
                self.untimed_generations += 1;
                self.untimed_tokens += u64::from(generated_tokens);
            }
        }
    }

    /// The `decode` block: proposer, draft (repo, revision, format, precision), verify (`tree`,
    /// `linear`, or `mixed` when the phase's generations differ), target passes, rows checked and
    /// tokens accepted (totals and per pass), demotions, the decode fallbacks, why the draft did
    /// not run when it did not, and the decode speed: `decodeTokensPerSecond` is `timedTokens` over
    /// `decodeSeconds`, both from the timed generations (`null` when none was timed);
    /// `generatedTokens` counts every generation's tokens, and `untimedGenerations` says how many
    /// had no timing. `proposer` is `mixed` when the generations
    /// ran different proposers (all are in `proposers`).
    pub(crate) fn record(&self) -> Value {
        let per_pass =
            |count: u64| (self.target_passes > 0).then(|| count as f64 / self.target_passes as f64);
        let proposer = match self.proposers.as_slice() {
            [] => None,
            [one] => Some(one.as_str()),
            _ => Some("mixed"),
        };
        let verify = match (self.tree_generations, self.linear_generations) {
            (0, 0) => None,
            (_, 0) => Some("tree"),
            (0, _) => Some("linear"),
            _ => Some("mixed"),
        };
        json!({
            "generations": self.generations,
            "proposer": proposer,
            "proposers": self.proposers,
            "draft": self.draft,
            "verify": verify,
            "targetPasses": self.target_passes,
            "treePasses": self.tree_passes,
            "proposedTokens": self.proposed_tokens,
            "rowsChecked": self.rows_checked,
            "rowsCheckedPerPass": per_pass(self.rows_checked),
            "acceptedTokens": self.accepted_tokens,
            "acceptedTokensPerPass": per_pass(self.accepted_tokens),
            "lookupCascadeSteps": self.lookup_cascade_steps,
            "lookupCascadeAccepted": self.lookup_cascade_accepted,
            "demotions": self.demotions,
            "batchSpeculativeFallbacks": self.batch_speculative_fallbacks,
            "draftFallback": self.draft_fallback,
            "fallbacks": self.fallbacks,
            "generatedTokens": self.timed_tokens + self.untimed_tokens,
            "timedTokens": self.timed_tokens,
            "untimedGenerations": self.untimed_generations,
            "decodeSeconds": self.decode_seconds,
            "decodeTokensPerSecond": (self.decode_seconds > 0.0)
                .then(|| self.timed_tokens as f64 / self.decode_seconds),
        })
    }
}

/// One generation's `decode` block.
pub(crate) fn decode_record(
    decode: Option<&DecodeReport>,
    load: Option<&LoadReport>,
    draft: Option<&BlockDraftChoice>,
) -> Value {
    let mut tally = DecodeTally::default();
    tally.note(decode, load, draft);
    tally.record()
}

/// What a real-weight smoke checks about the block drafter (SW-7204):
/// `$SCENEWORKS_QWEN38_BLOCK_DRAFT` = `record` (the default: the decode block is recorded, nothing
/// is asserted about it), `on` (a draft must be installed and the target checked linearly; where
/// `auto` prefers the draft ([`BlockDraftChoice::auto_runs`]) the record must name `block_draft`,
/// the draft and its precision, more than one accepted token per target pass and no fallback, and
/// elsewhere the draft must not run and the record must say why) or `no_fit` (the engine's load
/// budget is capped so the draft cannot fit beside the target: the job must complete without it
/// and its record must say why).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SmokeDraftCheck {
    Record,
    On,
    NoFit,
}

#[cfg(test)]
impl SmokeDraftCheck {
    pub(crate) const ENV: &'static str = "SCENEWORKS_QWEN38_BLOCK_DRAFT";

    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value.trim() {
            "" | "record" => Ok(Self::Record),
            "on" => Ok(Self::On),
            "no_fit" => Ok(Self::NoFit),
            other => Err(format!(
                "${} must be record, on or no_fit, got {other:?}",
                Self::ENV
            )),
        }
    }

    /// `$SCENEWORKS_QWEN38_BLOCK_DRAFT`; an unknown value fails the run.
    pub(crate) fn from_env() -> Self {
        Self::parse(&std::env::var(Self::ENV).unwrap_or_default())
            .unwrap_or_else(|error| panic!("{error}"))
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Record => "record",
            Self::On => "on",
            Self::NoFit => "no_fit",
        }
    }

    /// The installed draft the production path will name; `on` and `no_fit` need one.
    pub(crate) fn installed_draft(
        self,
        data_dir: &Path,
        model_id: &str,
        tier: Option<&str>,
    ) -> Option<BlockDraftChoice> {
        let draft = installed_block_draft(data_dir, model_id, tier);
        assert!(
            self == Self::Record || draft.is_some(),
            "${}={} needs a block draft installed for {model_id} (provision the DFlash2/DSpine \
             co-requisites)",
            Self::ENV,
            self.label()
        );
        draft
    }

    /// Check one phase's `decode` block against this mode; a failure names the backend and tier
    /// `auto`'s decision was taken for.
    pub(crate) fn check(
        self,
        record: &Value,
        draft: Option<&BlockDraftChoice>,
    ) -> Result<(), String> {
        let fail = |what: &str| {
            let decided = draft.map_or("no draft installed", |draft| draft.decided_for.as_str());
            Err(format!("{what} (auto decided for {decided}): {record}"))
        };
        match self {
            Self::Record => Ok(()),
            Self::On => {
                let Some(draft) = draft else {
                    return fail("no block draft is installed");
                };
                let expected_verify = if draft.auto_runs() {
                    match draft.verify {
                        SpeculativeVerify::Linear => "linear",
                        SpeculativeVerify::Tree { .. } => "tree",
                    }
                } else {
                    "linear"
                };
                if record["verify"] != expected_verify {
                    return fail(&format!("the target did not check with {expected_verify}"));
                }
                if !draft.auto_runs() {
                    if matches!(
                        record["proposer"].as_str(),
                        Some("block_draft" | "draft_model")
                    ) || !record["draft"].is_null()
                    {
                        return fail("auto ran the draft where it is skipped");
                    }
                    if record["draftFallback"].is_null() {
                        return fail("the record does not say why the draft did not run");
                    }
                    return Ok(());
                }
                if !record["draftFallback"].is_null() {
                    return fail("the draft fell back");
                }
                let expected_proposer = if draft.is_assistant() {
                    "draft_model"
                } else {
                    "block_draft"
                };
                if record["proposer"] != expected_proposer {
                    return fail(&format!("the proposer is not {expected_proposer}"));
                }
                if record["draft"]["repo"] != draft.repo.as_str()
                    || record["draft"]["revision"] != draft.revision.as_str()
                {
                    return fail("the record names another draft");
                }
                if record["draft"]["precision"] != draft.precision {
                    return fail(&format!("the draft did not run at {}", draft.precision));
                }
                let format_ok = if draft.is_assistant() {
                    matches!(
                        record["draft"]["format"].as_str(),
                        Some("gemma4_assistant" | "draft_model")
                    )
                } else {
                    matches!(
                        record["draft"]["format"].as_str(),
                        Some("dflash2" | "dspine")
                    )
                };
                if !format_ok {
                    return fail("the draft format is not named");
                }
                if !record["acceptedTokensPerPass"]
                    .as_f64()
                    .is_some_and(|per_pass| per_pass > 1.0)
                {
                    return fail("accepted tokens per target pass is not above 1.0");
                }
                Ok(())
            }
            Self::NoFit => {
                if matches!(
                    record["proposer"].as_str(),
                    Some("block_draft" | "draft_model")
                ) || !record["draft"].is_null()
                {
                    return fail("the draft ran although it could not fit");
                }
                // Where `auto` keeps MTP the load never names the draft, so its reason stands in
                // for the load refusal.
                let named = record["draftFallback"].as_str().is_some_and(|why| {
                    why.contains("beside the target")
                        || draft.is_some_and(|draft| !draft.auto_runs())
                });
                if !named {
                    return fail("the record does not say the draft did not fit");
                }
                Ok(())
            }
        }
    }
}

/// `auto`'s decision about the installed draft, for a smoke's evidence (the CI validator branches
/// on `runsDraft`): whether it runs the draft, the backend and tier it decided for, and why it keeps
/// MTP when it does.
#[cfg(test)]
pub(crate) fn auto_evidence(draft: Option<&BlockDraftChoice>) -> Value {
    json!({
        "runsDraft": draft.is_some_and(BlockDraftChoice::auto_runs),
        "decidedFor": draft.map(|draft| draft.decided_for.as_str()),
        "keepsMtp": draft.and_then(|draft| draft.auto_keeps_mtp.as_deref()),
    })
}

/// The target's load estimate an engine load refusal names ("requires an estimated N bytes").
#[cfg(test)]
pub(crate) fn refused_load_estimate(error: &str) -> Option<u64> {
    const MARK: &str = "requires an estimated ";
    let at = error.find(MARK)? + MARK.len();
    error[at..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
}

/// Restores an environment variable on drop.
#[cfg(test)]
pub(crate) struct EnvOverride {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

#[cfg(test)]
impl EnvOverride {
    pub(crate) fn set(key: &'static str, value: &str) -> Self {
        let previous = std::env::var_os(key);
        std::env::set_var(key, value);
        Self { key, previous }
    }
}

#[cfg(test)]
impl Drop for EnvOverride {
    fn drop(&mut self) {
        match &self.previous {
            Some(value) => std::env::set_var(self.key, value),
            None => std::env::remove_var(self.key),
        }
    }
}

/// `no_fit` (smokes only): cap the engine's load budget so the target fits and the draft does
/// not. A probe load of `weights_dir` under a 1-byte budget is refused before any weight is read,
/// naming the target's load estimate `N`; the budget becomes `N + D - 1`, where `D` is the draft's
/// own load bytes at its precision (`BlockDraftConfig::load_bytes`), which both engines' draft
/// estimates are at least. Returns the guard that keeps the cap until it drops.
#[cfg(all(test, native_lane))]
pub(crate) async fn force_draft_no_fit(
    weights_dir: &Path,
    draft: &BlockDraftChoice,
) -> EnvOverride {
    use gen_core::core_llm::{BlockDraftConfig, BlockDraftPrecision, AVAILABLE_MEMORY_OVERRIDE};
    let (spec, requirements) =
        crate::batch_describe_jobs::vision_describer_load(weights_dir, Some(draft));
    let _probe_budget = EnvOverride::set(AVAILABLE_MEMORY_OVERRIDE, "1");
    let probe = crate::refine_model_cache::with_cached_refiner(
        spec,
        requirements,
        "block-draft no-fit probe",
        |_| Ok(()),
    )
    .await;
    drop(_probe_budget);
    let error = match probe {
        Ok(()) => panic!("a 1-byte load budget admitted the target"),
        Err(error) => error.to_string(),
    };
    let target = refused_load_estimate(&error)
        .unwrap_or_else(|| panic!("the probe refusal names no load estimate: {error}"));
    let draft_bytes = if draft.is_assistant() {
        std::fs::read_dir(&draft.dir)
            .unwrap_or_else(|error| panic!("read assistant draft dir: {error}"))
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|ext| ext == "safetensors")
            })
            .map(|entry| entry.metadata().map(|meta| meta.len()).unwrap_or(0))
            .sum::<u64>()
    } else {
        let precision = if draft.precision == "q4" {
            BlockDraftPrecision::Q4
        } else {
            BlockDraftPrecision::Q8
        };
        BlockDraftConfig::read(&draft.dir)
            .unwrap_or_else(|error| panic!("the draft config reads: {error}"))
            .load_bytes(precision)
    };
    let budget = target + draft_bytes.saturating_sub(1);
    eprintln!(
        "BLOCK_DRAFT_NO_FIT target_estimate={target} draft_load_bytes={draft_bytes} \
         budget={budget}"
    );
    EnvOverride::set(AVAILABLE_MEMORY_OVERRIDE, &budget.to_string())
}

#[cfg(test)]
#[path = "block_draft/tests.rs"]
mod tests;
