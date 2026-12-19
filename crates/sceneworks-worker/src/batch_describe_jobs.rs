//! Dataset prompt-batch describe job (SW-7082, feature SW-F362 "Create Prompt Batch from Dataset").
//!
//! The `dataset_batch_describe` job runs a vision-language describer over every image of a training
//! dataset (or a subset of its item ids) and returns, per image in dataset order, seven description
//! fields (`description`, `pose`, `style`, `camera`, `composition`, `lighting`, `environment`) plus
//! the image's pixel width and height. Training Studio assembles the prompt-batch text from those
//! fields in the web app; this job only describes.
//!
//! **Pose.** The Vision Captioner writes `pose` as one object per person (a `label` and the eleven
//! [`POSE_SLOTS`]); this job flattens it into one stored line per person,
//! `<label> — Body line: …; Stance: …; …`, so every stored field is text. JoyCaption writes `pose`
//! as plain text, stored as written.
//!
//! **The describing prompt.** The user edits only the instruction text (the `[SYSTEM]` block of
//! `image_batch_describe_v1.txt` is the default). The fixed JSON output contract (the asset's
//! `[OUTPUT]` block, `[JOYCAPTION_OUTPUT]` for JoyCaption) is ALWAYS appended by this job after the
//! instruction, so no edit (and no preset saved before a field was added) can remove a field the
//! parser reads.
//!
//! **The describer seam.** The model is a payload field (`model`): the Vision Captioner (Qwen3-VL,
//! JSON-constrained decode through the resident refine-model cache, the default) or JoyCaption
//! (SW-7083, the `training_caption` captioner); anything else is refused. Each implements
//! [`BatchDescriber`]; the job loop, progress, cancel and result shape are shared.
//!
//! **JoyCaption.** JoyCaption (LLaVA) takes ONE user prompt beside the image and has no constrained
//! decoding, so it gets the instruction, the output contract and the user line concatenated into
//! that prompt (the contract still follows the instruction, so it stays the last word on shape). Its
//! providers refuse a prompt over 4,000 characters, so its default instruction is the asset's
//! condensed `[JOYCAPTION_SYSTEM]` block and a custom instruction is capped at
//! `MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS` (sceneworks-core). Its reply is parsed leniently (first JSON object found
//! anywhere in the reply), and an image whose reply still does not parse is described again, at most
//! [`JOYCAPTION_PARSE_RETRIES`] more times, before it is flagged.
//!
//! **Failure and cancel.** An image whose output cannot be produced (unreadable image, generation
//! error, reply that is not the description object) is returned flagged `failed` with its error rather
//! than dropped, and the job still completes. A model that cannot load fails the whole job. On cancel
//! the job ends `canceled` and every image already processed stays readable.
//!
//! **Where the items go.** Each finished image is appended, as it finishes, to the job's per-item
//! results (`POST /api/v1/jobs/:job_id/result-items`, stored beside the job row); the progress and
//! terminal posts carry only counts. A cumulative item list in the progress result would grow on
//! every post until a large dataset exceeded the API's JSON body limit (and every `job.updated`
//! event would carry it). One item is bounded too: each field is capped at
//! [`MAX_DESCRIBE_FIELD_CHARS`], and an item whose JSON still exceeded the store's
//! `MAX_JOB_RESULT_ITEM_BYTES` would be replaced by a flagged item without its text.
//!
//! **Fit to (SW-7163).** With a `fitTo` target the Vision Captioner also condenses each described
//! image into one prompt within the target image model's prompt token limit (see
//! [`condense`]); a `condenseOnly` job condenses rows already described (their seven fields ride
//! in the payload) without opening an image or describing again. JoyCaption does not condense.

use super::*;

#[cfg(native_lane)]
#[path = "batch_describe_condense.rs"]
pub(crate) mod condense;
#[cfg(native_lane)]
use condense::{
    condense_fields, condense_fields_batch, CondenseBatchFuture, CondenseBatchInput,
    CondenseFuture, CondenseReply, Condensed, FitTarget,
};

#[cfg(native_lane)]
use futures_util::future::BoxFuture;
#[cfg(native_lane)]
use gen_core::core_llm::CancelFlag;
#[cfg(native_lane)]
pub(crate) use sceneworks_core::dataset_batch_describe::{
    DescribeReviewMode, TieredDescriber, DESCRIBE_FIELDS, JOYCAPTION_REPO, VISION_CAPTIONER_REPO,
};

/// The batch describer prompt asset: `[SYSTEM]` is the default editable instruction, `[OUTPUT]` the
/// fixed JSON output contract appended after any instruction, `[USER]` the user turn.
#[cfg(native_lane)]
const IMAGE_BATCH_DESCRIBE_V1: &str =
    sceneworks_core::dataset_batch_describe::IMAGE_BATCH_DESCRIBE_ASSET;

#[cfg(native_lane)]
const CANCEL_MESSAGE: &str = "Dataset batch describe canceled by user.";

/// Reply budget. Seven fields of detailed prose; a reply that reaches the cap is cut off mid-object
/// and so fails to parse, which flags that image. Mirrors the caption tasks' 4096 ceiling: a reply
/// that has said everything emits EOS far below it.
#[cfg(native_lane)]
const DESCRIBE_MAX_NEW_TOKENS: u32 = 4096;

/// JoyCaption's reply budget: the providers' own ceiling (mlx-gen and candle-gen JoyCaption both
/// advertise `max_new_tokens` 1024). Its default instruction asks for a reply that fits it.
#[cfg(native_lane)]
const JOYCAPTION_MAX_NEW_TOKENS: u32 = 1024;

/// How many more times a JoyCaption image is described when its reply does not parse. JoyCaption
/// samples (temperature 0.6, a fresh seed per call), so a second attempt is a different reply.
#[cfg(native_lane)]
pub(crate) const JOYCAPTION_PARSE_RETRIES: usize = 2;

/// Chunk size for tiered dataset describe when live budget covers batched speculative decoding
/// (`SW-7432` / `OPT-5`, `equiv-speed-droppable`): engaged in the resident composition and
/// dropped cleanly to `1` in optimized composition / tight memory budgets.
#[cfg(native_lane)]
pub(crate) const BATCH_SPECULATIVE_CHUNK_SIZE: usize = 4;

/// Error returned by [`parse_described_fields`] when every field in the parsed JSON object is
/// empty. Matched by [`describe_with_retries_from`] so a retry can explicitly ask the model to
/// populate the visible non-empty fields rather than repeating an all-empty template.
#[cfg(native_lane)]
const EMPTY_DESCRIBER_FIELDS_ERROR: &str =
    "The describer reply has none of the description fields.";

/// Clarifying note appended to the user turn only when retrying after
/// [`EMPTY_DESCRIBER_FIELDS_ERROR`].
#[cfg(native_lane)]
const EMPTY_REPLY_RETRY_NOTE: &str = "Your previous reply left every field empty. Describe the visible scene and its framing or composition in the permitted non-empty JSON fields; do not leave every field empty.";

/// How many more times a Vision Captioner-class image is described when its reply fails
/// [`parse_described_fields`] (for example, an all-empty JSON object permitted by the schema for
/// excluded/inapplicable fields, or a malformed reply in unconstrained Thorough mode). The path
/// samples at temperature 0.4 with a fresh seed per call, and pays zero overhead when attempt 0
/// parses cleanly.
#[cfg(native_lane)]
pub(crate) const VISION_CAPTIONER_PARSE_RETRIES: usize = 2;

/// Longest error kept on a failed item (an engine error can embed a long backtrace).
#[cfg(native_lane)]
const MAX_ITEM_ERROR_CHARS: usize = 1_000;

/// Longest text kept in one description field. The reply budgets (4,096 tokens for the Vision
/// Captioner, 1,024 for JoyCaption) already bound a parsed reply far below this in practice; the cap
/// makes the bound independent of the tokenizer, so seven fields, each JSON-escaped at worst six
/// bytes per character, stay well under the store's per-item limit (`MAX_JOB_RESULT_ITEM_BYTES`).
#[cfg(native_lane)]
pub(crate) const MAX_DESCRIBE_FIELD_CHARS: usize =
    sceneworks_core::dataset_batch_describe::MAX_DESCRIBE_FIELD_CHARS;

/// Which describer the job's `model` field selects.
#[cfg(native_lane)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DescribeModel {
    VisionCaptioner,
    JoyCaption,
    /// A describer that comes in tiers (SW-F365): the Vision Captioner's describing path (same
    /// prompt, output contract and review policy) over a larger model.
    Tiered(&'static TieredDescriber),
    Loop,
}

#[cfg(native_lane)]
impl DescribeModel {
    /// Resolve the payload's `model`. Absent or blank means the Vision Captioner; a value that is
    /// neither describer is refused (the API refuses the same request with a 400 before queuing it).
    pub(crate) fn from_payload(model: Option<&str>) -> WorkerResult<Self> {
        use sceneworks_core::dataset_batch_describe::{tiered_describer, tiered_describer_names};
        if let Some(describer) = tiered_describer(model) {
            return Ok(Self::Tiered(describer));
        }
        match model.map(str::trim).filter(|value| !value.is_empty()) {
            None | Some(VISION_CAPTIONER_REPO) => Ok(Self::VisionCaptioner),
            Some(JOYCAPTION_REPO) => Ok(Self::JoyCaption),
            Some(sceneworks_core::loop_utility::MODEL_REPO) => Ok(Self::Loop),
            Some(other) => Err(WorkerError::InvalidPayload(format!(
                "Dataset batch describe does not support model {other:?}; use the Vision Captioner \
                 ({VISION_CAPTIONER_REPO}), JoyCaption ({JOYCAPTION_REPO}) or {}, or \
                 SenseNova-Loop-9B ({}).",
                tiered_describer_names(),
                sceneworks_core::loop_utility::MODEL_REPO
            ))),
        }
    }

    pub(crate) fn repo(self) -> &'static str {
        match self {
            Self::VisionCaptioner => VISION_CAPTIONER_REPO,
            Self::JoyCaption => JOYCAPTION_REPO,
            Self::Tiered(describer) => describer.repo,
            Self::Loop => sceneworks_core::loop_utility::MODEL_REPO,
        }
    }

    /// The speculative option this model's describe and condense requests carry. A tiered describer
    /// asks for `auto`: for Qwen3.8 27B the engine runs a resident block draft on MLX's q4 and q8
    /// tiers and on Candle/CUDA's unquantized bf16 tier (where SW-7200 and SW-F391 measured DFlash2
    /// faster than MTP) and its native MTP head otherwise, and its monitor demotes either to plain
    /// decoding when it measures slower (on CUDA the q8 tier keeps MTP — t=0.4 + JSON 50.4 vs 39.4
    /// tok/s plain — and the q4 tier drops it under the JSON constraint). Loop also asks for `auto`
    /// with its admitted companion MTP head. `None` keeps the backend's default for the other
    /// describers.
    pub(crate) fn speculative(self) -> Option<gen_core::core_llm::Speculative> {
        match self {
            Self::Tiered(_) | Self::Loop => Some(gen_core::core_llm::Speculative::Auto),
            Self::VisionCaptioner | Self::JoyCaption => None,
        }
    }

    /// The per-image soft-token budget this describer's vision requests carry (SW-F397 D2: `560`
    /// for Gemma 4 31B and 26B-A4B), or `None` for describers without a configurable budget. Never
    /// applied to text-only condense calls.
    pub(crate) fn image_soft_token_budget(
        self,
    ) -> Option<gen_core::core_llm::gemma4::ImageSoftTokenBudget> {
        match self {
            Self::Tiered(describer) => describer.image_soft_token_budget.map(|budget| {
                gen_core::core_llm::gemma4::ImageSoftTokenBudget::try_from(budget)
                    .expect("TIERED_DESCRIBERS.image_soft_token_budget is a valid Gemma 4 budget")
            }),
            Self::VisionCaptioner | Self::JoyCaption | Self::Loop => None,
        }
    }

    /// The name a failure message gives this model.
    pub(crate) fn display_name(self) -> String {
        match self {
            Self::VisionCaptioner => "Vision Captioner".to_owned(),
            Self::JoyCaption => "JoyCaption".to_owned(),
            Self::Tiered(describer) => describer.display_name(),
            Self::Loop => sceneworks_core::loop_utility::MODEL_NAME.to_owned(),
        }
    }

    /// The asset section holding this model's fixed output contract: the Vision Captioner's asks
    /// for pose as named slots, JoyCaption's (shorter, to fit its prompt limit) as plain text. The
    /// tiered describers are Vision Captioner-class describers and use the slot contract.
    pub(crate) fn output_section(self) -> &'static str {
        match self {
            Self::VisionCaptioner | Self::Tiered(_) | Self::Loop => "OUTPUT",
            Self::JoyCaption => "JOYCAPTION_OUTPUT",
        }
    }
}

/// Where a tiered describer's `tier` snapshot lives: the repository this platform's catalog row
/// names. Qwen3.8 27B's full precision (`bf16`) is the upstream repository's snapshot; a quantised
/// tier is a folder of this engine's re-host repository (the one its catalog
/// row's files name, e.g. `q4-full/`): it was quantised ahead of time, so loading it never reads
/// or load-quantises the full-precision files. Either way the snapshot is the exact revision the
/// tier's catalog row pins, never another cached revision of the same repository (an older pin's
/// plain `q4/` folder beside the shipped `q4-full/` one is not this tier).
#[cfg(native_lane)]
pub(crate) fn tiered_describer_weights_dir(
    settings: &Settings,
    describer: &TieredDescriber,
    tier: &str,
) -> WorkerResult<PathBuf> {
    let not_installed = || {
        WorkerError::InvalidPayload(format!(
            "The {tier} tier of the {} is not installed. Download that tier in the Model Manager, \
             or choose a tier that is installed.",
            describer.display_name()
        ))
    };
    let repo = describer
        .tier_repo(std::env::consts::OS, tier)
        .ok_or_else(not_installed)?;
    let revision = describer
        .tier_revision(repo, tier)
        .ok_or_else(not_installed)?;
    let snapshot =
        crate::model_jobs::huggingface_pinned_snapshot_dir(&settings.data_dir, repo, &revision)
            .ok_or_else(not_installed)?;
    // Installed means every file the catalog row pins is in this snapshot, the same rule the API's
    // install state and the job's tier check apply: a cancelled download leaves a folder with
    // some of them, never an install.
    let files = describer.tier_files(repo, tier);
    if files.is_empty()
        || !sceneworks_core::dataset_batch_describe::tier_snapshot_holds(&snapshot, &files)
    {
        return Err(not_installed());
    }
    // A quantised tier loads from the folder its catalog row's files name (`q4-full/`), never a
    // folder guessed from the tier's name.
    Ok(match describer.tier_dir(repo, tier) {
        Some(dir) => snapshot.join(dir),
        None => snapshot,
    })
}

/// The catalog's pinned snapshot of a Qwen3.8 27B tier, as [`tiered_describer_weights_dir`]
/// resolves it on a platform whose quantised tiers come from `rehost_repo`.
#[cfg(all(test, native_lane))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Qwen38PinnedSnapshot {
    pub(crate) repo: String,
    pub(crate) revision: String,
    /// The weights folder relative to the hub cache:
    /// `models--<repo>/snapshots/<revision>`, then the tier's folder for a quantised tier.
    pub(crate) relative_dir: PathBuf,
}

/// Read a tier's pinned snapshot from the catalog `entry`'s download rows: full precision (`bf16`)
/// is the upstream repository's row at its root, a quantised tier is `rehost_repo`'s row for that
/// variant, in the folder its files name. `None` when the catalog has no such row.
#[cfg(all(test, native_lane))]
pub(crate) fn qwen38_pinned_snapshot(
    entry: &JsonObject,
    tier: &str,
    rehost_repo: &str,
) -> Option<Qwen38PinnedSnapshot> {
    let repo = if tier == "bf16" {
        sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER_REPO
    } else {
        rehost_repo
    };
    let row = entry.get("downloads")?.as_array()?.iter().find(|row| {
        row.get("repo").and_then(Value::as_str) == Some(repo)
            && row.get("variant").and_then(Value::as_str) == Some(tier)
    })?;
    let revision = row.get("revision")?.as_str()?.to_owned();
    let mut relative_dir = PathBuf::from(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(&revision);
    // A quantised tier's folder is the one its row's files name (`q4-full/`).
    if let Some((dir, _)) = row
        .get("files")
        .and_then(Value::as_array)
        .and_then(|files| files.first())
        .and_then(Value::as_str)
        .and_then(|file| file.split_once('/'))
    {
        relative_dir.push(dir);
    }
    Some(Qwen38PinnedSnapshot {
        repo: repo.to_owned(),
        revision,
        relative_dir,
    })
}

/// The memory (GB) a tiered describer's `tier` needs on `lane` (`mlx` or `candle`): that lane's
/// `minMemoryGbByTier[tier]` floor in the catalog entry the job carries, else the lane's
/// `minMemoryGb`. `None` when the job carries no such entry or floor (then nothing is refused).
/// The MLX lane reads it; the Candle lane reads its floor through the CUDA fit gate instead.
#[cfg(native_lane)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn describer_tier_floor_gb(
    payload: &JsonObject,
    describer: &TieredDescriber,
    lane: &str,
    tier: &str,
) -> Option<f64> {
    let block = describer_catalog_entry(payload, describer)?.get(lane)?;
    block
        .get("minMemoryGbByTier")
        .and_then(|floors| floors.get(tier))
        .and_then(Value::as_f64)
        .or_else(|| block.get("minMemoryGb").and_then(Value::as_f64))
}

/// The describer's catalog entry the API attached to the job.
#[cfg(native_lane)]
fn describer_catalog_entry<'a>(
    payload: &'a JsonObject,
    describer: &TieredDescriber,
) -> Option<&'a JsonObject> {
    payload
        .get("modelManifestEntries")?
        .as_array()?
        .iter()
        .filter_map(Value::as_object)
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(describer.model_id))
}

/// Refuse a tier whose memory floor exceeds what this worker has, with the two numbers. A missing
/// floor or budget refuses nothing, like every other fit gate.
#[cfg(native_lane)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn describer_fit_refusal(
    describer: &TieredDescriber,
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
) -> WorkerResult<()> {
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let decision = crate::admission::with_refusal_message(
        crate::admission::utility::admit_tiered_describer(
            backend,
            describer,
            tier,
            needed_gb,
            available_gb,
        ),
        |_| {
            let advice = if describer.tiers.first() == Some(&tier) {
                "It is the smallest tier, so choose another describer."
            } else {
                "Choose a smaller tier."
            };
            format!(
                "The {tier} tier of the {} needs {:.1} GB of memory, but this worker has {:.1} GB \
                 for it. {advice}",
                describer.display_name(),
                needed_gb.unwrap_or(0.0),
                available_gb.unwrap_or(0.0)
            )
        },
    );
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(()),
    }
}

/// Refuse a Candle/CUDA BF16 TP=2 load whose per-GPU floor exceeds the lower visible card's
/// available VRAM, routed through the shared `AdmissionPipeline` so structured `AdmissionRefusal`
/// telemetry is preserved (`SW-7363`).
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
fn bf16_tp2_refusal(
    describer: &TieredDescriber,
    per_gpu_needed_gb: f64,
    min_pair_available_gb: f64,
) -> WorkerError {
    let decision = crate::admission::with_refusal_message(
        crate::admission::utility::admit_tiered_describer(
            "candle",
            describer,
            "bf16",
            Some(per_gpu_needed_gb),
            Some(min_pair_available_gb),
        ),
        |_| {
            format!(
                "{} {} (bf16 TP=2) needs about {:.0} GB free VRAM per GPU across two GPUs, \
                 but the lower card has {:.1} GB free. Free VRAM on both GPUs or choose \
                 a smaller tier ({}).",
                describer.family,
                describer.size,
                per_gpu_needed_gb,
                min_pair_available_gb,
                describer.default_tier,
            )
        },
    );
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            crate::admission::refusal_to_worker_error(refusal)
        }
        _ => crate::admission::memory_refusal_gb(
            crate::admission::BudgetDomain::DeviceVram,
            "describer_tensor_parallel",
            per_gpu_needed_gb,
            min_pair_available_gb,
            format!(
                "{} {} (bf16 TP=2) needs about {:.0} GB free VRAM per GPU across two GPUs, \
                 but the lower card has {:.1} GB free.",
                describer.family, describer.size, per_gpu_needed_gb, min_pair_available_gb,
            ),
        ),
    }
}

/// Whether a Candle/CUDA BF16 tiered-describer load runs on a single GPU or splits across two GPUs
/// via `tensor_parallel = 2` (`SW-7362` / `SW-7363`).
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Bf16Tp2Plan {
    /// Stay on one GPU (`tensor_parallel = 1`), preserving single-GPU and q4/q8 fallback behavior.
    SingleGpu,
    /// Shard across two CUDA GPUs (`tensor_parallel = 2`) admitted against the per-GPU BF16 floor.
    TensorParallel2 {
        per_gpu_needed_gb: f64,
        min_pair_available_gb: f64,
    },
}

/// Decide whether a Candle/CUDA load of `describer` at `tier` should run TP=2 across two GPUs.
///
/// Engages TP=2 only for unquantized `bf16` on a model family with a measured TP=2 per-GPU floor
/// (`Qwen3.8-27B` / `Qwen4-35B-A3B`) when two distinct CUDA GPUs are visible and either TP=2 was
/// explicitly requested (`gpu_id = "0,1"` or `SCENEWORKS_CANDLE_TP2=1`) or the single-GPU BF16
/// floor does not fit on the primary card while both cards' total capacity (`pair_total_gb`, or
/// `pair_avail_gb` when totals are not passed separately) satisfies `per_gpu_needed_gb` (so a cold
/// auto-TP=2 load can still evict a cached generator before checking final free VRAM).
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn resolve_bf16_tp2_plan(
    describer: &TieredDescriber,
    tier: &str,
    single_needed_gb: Option<f64>,
    single_avail_gb: Option<f64>,
    pair_avail_gb: Option<[f64; 2]>,
    pair_total_gb: Option<[f64; 2]>,
    explicit_tp2: bool,
) -> Bf16Tp2Plan {
    if tier != "bf16" {
        return Bf16Tp2Plan::SingleGpu;
    }
    let Some(per_gpu_needed_gb) = describer.candle_bf16_tp2_per_gpu_gb() else {
        return Bf16Tp2Plan::SingleGpu;
    };
    let Some([g0_free, g1_free]) = pair_avail_gb else {
        return Bf16Tp2Plan::SingleGpu;
    };
    let min_pair_available_gb = g0_free.min(g1_free);
    let min_pair_total_gb = pair_total_gb.map_or(min_pair_available_gb, |[t0, t1]| t0.min(t1));
    let single_gpu_short = match (single_needed_gb, single_avail_gb) {
        (Some(needed), Some(avail)) => avail < needed,
        _ => false,
    };
    if explicit_tp2 || (single_gpu_short && min_pair_total_gb >= per_gpu_needed_gb) {
        Bf16Tp2Plan::TensorParallel2 {
            per_gpu_needed_gb,
            min_pair_available_gb,
        }
    } else {
        Bf16Tp2Plan::SingleGpu
    }
}

/// Outcome of the shared Candle/CUDA BF16 TP=2 admission resolver.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tp2AdmissionOutcome {
    /// A single-GPU (`tensor_parallel = 1`) load is already warm in the refine cache; keep it.
    WarmSingleGpu,
    /// `spec.tensor_parallel` has been set to `Some(2)` (either warm hit or admitted cold load).
    AdmittedTp2,
    /// Stay on single-GPU admission / load.
    FallThroughSingleGpu,
}

/// Pure post-eviction decision for a Candle/CUDA BF16 TP=2 probe (`SW-7363`).
///
/// When both cards meet `per_gpu_needed_gb`, TP=2 is admitted. Otherwise:
/// - if TP=2 was explicitly requested (`gpu_id = "0,1"` or `SCENEWORKS_CANDLE_TP2=1`), refuse
///   immediately with the TP=2 per-GPU shortfall;
/// - if TP=2 was automatic (`!explicit_tp2`), always fall through to the existing single-GPU
///   admission path so a primary card that now fits after generator eviction (e.g. dual 96 GiB
///   cards where GPU 1 is busy) is admitted on one GPU rather than falsely refused.
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tp2PostProbeDecision {
    AdmitTp2,
    RefuseExplicitTp2,
    FallThroughSingleGpu,
}

#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn decide_tp2_post_probe(
    explicit_tp2: bool,
    per_gpu_needed_gb: f64,
    final_min_free_gb: f64,
) -> Tp2PostProbeDecision {
    if final_min_free_gb >= per_gpu_needed_gb {
        Tp2PostProbeDecision::AdmitTp2
    } else if explicit_tp2 {
        Tp2PostProbeDecision::RefuseExplicitTp2
    } else {
        Tp2PostProbeDecision::FallThroughSingleGpu
    }
}

/// Shared Candle/CUDA BF16 TP=2 resolver used by both [`tiered_describer_memory_admission`] and
/// [`maybe_enable_candle_bf16_tp2`] so warm TP=1 preservation, warm TP=2 cache reuse, TP-aware
/// reclaimable refiner credits capped at `total_gb`, `CUDA_VISIBLE_DEVICES` / `SCENEWORKS_CUDA_VRAM_CAP_GB`
/// pair probes, and generator eviction before cold load stay in one single path (`SW-7363`).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
async fn resolve_candle_bf16_tp2_admission(
    settings: &Settings,
    describer: &TieredDescriber,
    tier: &str,
    single_needed_gb: Option<f64>,
    spec: &mut gen_core::core_llm::LoadSpec,
    requirements: &gen_core::core_llm::ModelRequirements,
) -> WorkerResult<Tp2AdmissionOutcome> {
    if tier != "bf16" || describer.candle_bf16_tp2_per_gpu_gb().is_none() {
        return Ok(Tp2AdmissionOutcome::FallThroughSingleGpu);
    }
    let explicit_tp2 = explicit_candle_tp2_requested(&settings.gpu_id);
    if !explicit_tp2 {
        let (single_access, _) =
            crate::refine_model_cache::refiner_admission_access(spec, requirements).await?;
        if single_access == crate::cache_thread::CacheAccess::Warm {
            return Ok(Tp2AdmissionOutcome::WarmSingleGpu);
        }
    }
    let mut tp2_spec = spec.clone();
    tp2_spec.tensor_parallel = Some(2);
    let (tp2_access, tp2_cached) =
        crate::refine_model_cache::refiner_admission_access(&tp2_spec, requirements).await?;
    if tp2_access == crate::cache_thread::CacheAccess::Warm {
        spec.tensor_parallel = Some(2);
        return Ok(Tp2AdmissionOutcome::AdmittedTp2);
    }
    let pair =
        crate::admission::budget::probe_candle_tp2_pair_budgets_fresh(&settings.gpu_id).await;
    let single_card = crate::refine_model_cache::fresh_card_budget(&settings.gpu_id).await?;
    let (credit_g0, credit_g1) = tp2_cached.as_ref().map_or((0.0, 0.0), |info| {
        crate::refine_model_cache::cached_refiner_gpu_credits_gb(
            crate::refine_model_cache::cached_refiner_weights_gb(&info.source),
            info.tensor_parallel,
        )
    });
    let pair_avail = pair.map(|[a, b]| {
        [
            crate::fit_gate::with_reclaimable(a, credit_g0).free_gb,
            crate::fit_gate::with_reclaimable(b, credit_g1).free_gb,
        ]
    });
    let pair_total = pair.map(|[a, b]| [a.total_gb, b.total_gb]);
    let single_avail = single_card.map(|c| crate::fit_gate::with_reclaimable(c, credit_g0).free_gb);
    if let Bf16Tp2Plan::TensorParallel2 {
        per_gpu_needed_gb,
        min_pair_available_gb,
    } = resolve_bf16_tp2_plan(
        describer,
        tier,
        single_needed_gb,
        single_avail,
        pair_avail,
        pair_total,
        explicit_tp2,
    ) {
        let final_min_free = if min_pair_available_gb < per_gpu_needed_gb {
            if crate::generator_cache::evict_cached_generator().await? {
                tracing::info!(
                    event = "refiner_tp2_admission_evicted_cached_generator",
                    "BF16 TP=2 admission evicted the cached generator before reading fresh pair VRAM"
                );
                crate::admission::budget::probe_candle_tp2_pair_budgets_fresh(&settings.gpu_id)
                    .await
                    .map(|[a, b]| {
                        crate::fit_gate::with_reclaimable(a, credit_g0)
                            .free_gb
                            .min(crate::fit_gate::with_reclaimable(b, credit_g1).free_gb)
                    })
                    .unwrap_or(min_pair_available_gb)
            } else {
                min_pair_available_gb
            }
        } else {
            min_pair_available_gb
        };
        match decide_tp2_post_probe(explicit_tp2, per_gpu_needed_gb, final_min_free) {
            Tp2PostProbeDecision::AdmitTp2 => {
                spec.tensor_parallel = Some(2);
                return Ok(Tp2AdmissionOutcome::AdmittedTp2);
            }
            Tp2PostProbeDecision::RefuseExplicitTp2 => {
                return Err(bf16_tp2_refusal(
                    describer,
                    per_gpu_needed_gb,
                    final_min_free,
                ));
            }
            Tp2PostProbeDecision::FallThroughSingleGpu => {
                return Ok(Tp2AdmissionOutcome::FallThroughSingleGpu);
            }
        }
    }
    Ok(Tp2AdmissionOutcome::FallThroughSingleGpu)
}

/// Read the Candle single-GPU BF16 floor from the job payload's catalog entry (`modelManifestEntry`
/// or `modelManifestEntries`) so `maybe_enable_candle_bf16_tp2` stays in lockstep with the catalog
/// rather than duplicating a hardcoded floor.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_bf16_single_needed_gb(
    payload: &JsonObject,
    describer: &TieredDescriber,
    fallback_gb: Option<f64>,
) -> Option<f64> {
    describer_catalog_entry(payload, describer)
        .or_else(|| payload.get("modelManifestEntry").and_then(Value::as_object))
        .and_then(|entry| crate::vram_gate::predicted_peak_gb(entry, "bf16"))
        .or(fallback_gb)
}

/// Whether `SCENEWORKS_CANDLE_TP2` or an explicit comma-separated GPU pair (`"0,1"`) requests TP=2.
#[cfg(native_lane)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(crate) fn explicit_candle_tp2_requested(gpu_id: &str) -> bool {
    if crate::gpu::explicit_tp2_gpu_pair(gpu_id).is_some() {
        return true;
    }
    std::env::var("SCENEWORKS_CANDLE_TP2")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

/// The Candle decision once the refine cache has answered: a tier already resident there is reused
/// and needs no new VRAM, so only a cold load is checked against the free VRAM it will see (with
/// any other cached refiner's weights credited, since the load drops it first). Pure, so it runs
/// without a GPU.
#[cfg(native_lane)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn describer_cached_fit_refusal(
    access: crate::cache_thread::CacheAccess,
    describer: &TieredDescriber,
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
) -> WorkerResult<()> {
    match access {
        crate::cache_thread::CacheAccess::Warm => Ok(()),
        crate::cache_thread::CacheAccess::Cold => {
            describer_fit_refusal(describer, tier, needed_gb, available_gb)
        }
    }
}

/// Pure, weights-free minimum-aware admission and composition selection for a tiered describer
/// (`SW-7421` / `MMA-5`, `D4`, `D8`, `E5`, `E6`, `E10`, `AC2`).
///
/// Routes through [`AdmissionPipeline`] via [`crate::admission::utility::select_llm_vlm_admission`]:
/// - At or above minimum (`D4`): never refuses; selects resident (with speculative block draft)
///   when live budget has headroom above minimum, and selects the optimized composition
///   (`BoundedAttention` / `llm_optimized_composition`, dropping block draft and enabling
///   `KvCompressionPolicy::Qualified` unless explicitly off) when live budget covers only the
///   minimum (`AC2`).
/// - Below minimum (`D8`): refuses only where today's `admit_tiered_describer` rule refuses,
///   preserving Qwen3.8's `floor` basis until measured (`E10`).
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_tiered_describer_plan(
    job_type: &JobType,
    payload: &JsonObject,
    backend: &'static str,
    describer: &TieredDescriber,
    tier: &str,
    needed_gb: Option<f64>,
    available_gb: Option<f64>,
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
) -> WorkerResult<crate::admission::utility::LlmVlmAdmitted> {
    let labels = crate::admission::utility::describer_admission_labels(describer);
    let registry = crate::admission::MinimumRegistry::default_providers();
    let ctx = crate::admission::MinimumLookupContext::new(job_type, payload, backend, store);
    let minimum = registry.compute(&ctx).resolved().cloned();
    let explicit_kv_off = payload
        .get(crate::llm_kv_cache::KV_COMPRESSION_PAYLOAD_KEY)
        .and_then(Value::as_str)
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("off"));
    let default_kv = crate::llm_kv_cache::job_policy(payload)
        .unwrap_or_else(|_| crate::llm_kv_cache::worker_default_policy());
    let live_budget_bytes = match (minimum.as_ref(), available_gb) {
        (Some(min), Some(avail)) => {
            let avail_bytes = crate::admission::budget::gib_to_bytes_rounded(avail);
            let default_reserve = if backend == "mlx" {
                crate::admission::budget::mlx_unified_reserve_bytes(avail)
            } else {
                crate::admission::budget::candle_vram_reserve_bytes()
            };
            let reserve = min.reserve_rule.resolve_reserve_bytes(default_reserve);
            Some(avail_bytes.saturating_sub(reserve))
        }
        (None, Some(avail)) => Some(crate::admission::budget::gib_to_bytes_rounded(avail)),
        _ => None,
    };
    let legacy_refusal = match crate::admission::with_refusal_message(
        crate::admission::utility::admit_tiered_describer(
            backend,
            describer,
            tier,
            needed_gb,
            available_gb,
        ),
        |_| {
            crate::admission::utility::format_tiered_describer_refusal(
                describer,
                tier,
                needed_gb.unwrap_or(0.0),
                available_gb.unwrap_or(0.0),
            )
        },
    ) {
        crate::admission::AdmissionDecision::Refuse(refusal) => Some(refusal),
        _ => None,
    };
    let resident_peak_bytes =
        crate::admission::utility::llm_vlm_resident_peak_bytes(minimum.as_ref(), store);
    crate::admission::utility::select_llm_vlm_admission(
        crate::admission::utility::LlmVlmAdmissionInputs {
            route_id: labels.route_id,
            stage_id: labels.stage_id,
            backend,
            tier,
            minimum: minimum.as_ref(),
            resident_peak_bytes,
            live_budget_bytes,
            implements_optimization: true,
            default_kv_compression: default_kv,
            explicit_kv_off,
            legacy_refusal,
            warning_phase: crate::admission::MemoryWarningPhase::Run,
        },
    )
    .map_err(crate::admission::refusal_to_worker_error)
}

/// Non-refusing minimum-aware admission helper for LLM/VLM lanes that have no memory refusal today
/// (`VisionCaptioner`, `JoyCaption`, `Rewrite`, `FilmPlan`, `H3 expander`, `Anubis`, etc. — `D8`,
/// `E5`, `E6`).
#[cfg(native_lane)]
pub(crate) async fn admit_non_refusing_llm_vlm_job(
    settings: &Settings,
    job_type: &JobType,
    payload: &JsonObject,
    route_id: &str,
    stage_id: &str,
    implements_optimization: bool,
) -> crate::admission::utility::LlmVlmAdmitted {
    let backend: &'static str = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    let registry = crate::admission::MinimumRegistry::default_providers();
    let ctx = crate::admission::MinimumLookupContext::new(job_type, payload, backend, store);
    let minimum = registry.compute(&ctx).resolved().cloned();
    let tier = minimum
        .as_ref()
        .map_or("default", |m| m.tier.as_str())
        .to_owned();
    let live_budget_bytes = if let Some(min) = minimum.as_ref() {
        let snapshot = if backend == "mlx" {
            crate::admission::budget::probe_mlx_pre_guard_live_snapshot().await
        } else {
            crate::admission::budget::probe_candle_pre_guard_snapshot(&settings.gpu_id).await
        };
        snapshot.ok().and_then(|snap| {
            let domain = snap.domain(min.domain)?;
            let reserve = min.reserve_rule.resolve_reserve_bytes(domain.reserve_bytes);
            Some(
                crate::admission::DomainBudget::new(
                    min.domain,
                    domain.total_bytes,
                    domain.committed_bytes,
                    domain.reclaimable_bytes,
                    reserve,
                )
                .effective_bytes(),
            )
        })
    } else {
        None
    };
    let explicit_kv_off = payload
        .get(crate::llm_kv_cache::KV_COMPRESSION_PAYLOAD_KEY)
        .and_then(Value::as_str)
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("off"));
    let default_kv = crate::llm_kv_cache::job_policy(payload)
        .unwrap_or_else(|_| crate::llm_kv_cache::worker_default_policy());
    let resident_peak_bytes =
        crate::admission::utility::llm_vlm_resident_peak_bytes(minimum.as_ref(), store);
    crate::admission::utility::select_llm_vlm_admission(
        crate::admission::utility::LlmVlmAdmissionInputs {
            route_id,
            stage_id,
            backend,
            tier: &tier,
            minimum: minimum.as_ref(),
            resident_peak_bytes,
            live_budget_bytes,
            implements_optimization,
            default_kv_compression: default_kv,
            explicit_kv_off,
            legacy_refusal: None,
            warning_phase: crate::admission::MemoryWarningPhase::Run,
        },
    )
    .expect("non-refusing LLM/VLM lane never refuses (D8)")
}

/// Whether this worker can hold the job's tier, checked before any image, returning the admitted
/// plan and selected composition (`SW-7421` / `MMA-5`, `D4`, `E5`, `E6`).
///
/// Keeps SW-F394's pre-unload refusal as the Run-phase step on Candle (`refused_before_unloading`).
#[cfg(native_lane)]
pub(crate) async fn tiered_describer_memory_admission_plan(
    settings: &Settings,
    job_type: &JobType,
    payload: &JsonObject,
    describer: &TieredDescriber,
    tier: &str,
    spec: &mut gen_core::core_llm::LoadSpec,
    requirements: &gen_core::core_llm::ModelRequirements,
) -> WorkerResult<crate::admission::utility::LlmVlmAdmitted> {
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();
    #[cfg(target_os = "macos")]
    {
        let _ = (settings, spec, requirements);
        admit_tiered_describer_plan(
            job_type,
            payload,
            "mlx",
            describer,
            tier,
            describer_tier_floor_gb(payload, describer, "mlx", tier),
            crate::admission::budget::probe_mlx_total_unified_gib().ok(),
            store,
        )
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        let needed_gb = describer_catalog_entry(payload, describer)
            .and_then(|entry| crate::vram_gate::predicted_peak_gb(entry, tier));
        match resolve_candle_bf16_tp2_admission(
            settings,
            describer,
            tier,
            needed_gb,
            spec,
            requirements,
        )
        .await?
        {
            Tp2AdmissionOutcome::WarmSingleGpu | Tp2AdmissionOutcome::AdmittedTp2 => {
                return admit_tiered_describer_plan(
                    job_type, payload, "candle", describer, tier, None, None, store,
                );
            }
            Tp2AdmissionOutcome::FallThroughSingleGpu => {}
        }
        let (access, available_gb) = crate::refine_model_cache::candle_refiner_budget(
            spec,
            requirements,
            &settings.gpu_id,
            needed_gb.filter(|_| describer.refused_before_unloading),
        )
        .await?;
        if access == crate::cache_thread::CacheAccess::Warm {
            return admit_tiered_describer_plan(
                job_type, payload, "candle", describer, tier, None, None, store,
            );
        }
        admit_tiered_describer_plan(
            job_type,
            payload,
            "candle",
            describer,
            tier,
            needed_gb,
            available_gb,
            store,
        )
    }
}

/// Whether this worker can hold the job's tier, checked before any image.
#[cfg(native_lane)]
#[allow(dead_code)]
pub(crate) async fn tiered_describer_memory_admission(
    settings: &Settings,
    payload: &JsonObject,
    describer: &TieredDescriber,
    tier: &str,
    spec: &mut gen_core::core_llm::LoadSpec,
    requirements: &gen_core::core_llm::ModelRequirements,
) -> WorkerResult<()> {
    tiered_describer_memory_admission_plan(
        settings,
        &JobType::DatasetBatchDescribe,
        payload,
        describer,
        tier,
        spec,
        requirements,
    )
    .await
    .map(|_| ())
}

/// Optional Candle/CUDA BF16 TP=2 upgrade for Qwen3.8-27B / Qwen4 prompt-refine and prompt-expand
/// loads that do not run [`tiered_describer_memory_admission`] (e.g. `MiniMaxH3ImageExpand` or
/// `ImageDescribe` / `Rewrite` / `FilmPlan` on Qwen3.8-27B BF16).
#[cfg(native_lane)]
pub(crate) async fn maybe_enable_candle_bf16_tp2(
    settings: &Settings,
    payload: &JsonObject,
    describer: &TieredDescriber,
    tier: Option<&str>,
    fallback_single_needed_gb: Option<f64>,
    spec: &mut gen_core::core_llm::LoadSpec,
    requirements: &gen_core::core_llm::ModelRequirements,
) -> WorkerResult<()> {
    #[cfg(target_os = "macos")]
    {
        let _ = (
            settings,
            payload,
            describer,
            tier,
            fallback_single_needed_gb,
            spec,
            requirements,
        );
        Ok(())
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        let Some(tier) = tier else {
            return Ok(());
        };
        let single_needed_gb =
            candle_bf16_single_needed_gb(payload, describer, fallback_single_needed_gb);
        let _ = resolve_candle_bf16_tp2_admission(
            settings,
            describer,
            tier,
            single_needed_gb,
            spec,
            requirements,
        )
        .await?;
        Ok(())
    }
}

/// The describer tier a job's handler checks against this worker's memory before its load.
#[cfg(native_lane)]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EarlyFitCheck {
    /// A tiered describer, checked by [`tiered_describer_memory_admission`].
    Tiered(&'static TieredDescriber, &'static str),
    /// SenseNova-Loop, checked by [`crate::loop_utility::weights_dir`].
    Loop(&'static str),
}

/// The describer and tier a job's handler checks against this worker's memory before its load,
/// read from the payload alone: a batch describe on any tiered describer or on Loop (not a
/// measure-only one, which loads nothing), "Prompt from image" on a tiered describer whose floor it
/// checks, a prompt refinement on Loop, and a training caption on Loop. `None` for every other job,
/// and for a payload the handler would refuse anyway (its own parse reports why).
#[cfg(native_lane)]
#[allow(dead_code)]
pub(crate) fn early_fit_check(job_type: &JobType, payload: &JsonObject) -> Option<EarlyFitCheck> {
    match job_type {
        JobType::DatasetBatchDescribe => {
            if payload.get("measureOnly").and_then(Value::as_bool) == Some(true) {
                return None;
            }
            match DescribeModel::from_payload(payload.get("model").and_then(Value::as_str)).ok()? {
                DescribeModel::Tiered(describer) => {
                    let requested = match payload.get("variant") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(tier)) => Some(tier.as_str()),
                        Some(_) => return None,
                    };
                    let tier = describer.resolve_tier(requested).ok()?;
                    Some(EarlyFitCheck::Tiered(describer, tier))
                }
                DescribeModel::Loop => crate::loop_utility::job_tier(payload)
                    .ok()
                    .map(EarlyFitCheck::Loop),
                _ => None,
            }
        }
        JobType::PromptRefine => crate::prompt_refine_jobs::vision_describer_floor_check(payload)
            .map(|(describer, tier)| EarlyFitCheck::Tiered(describer, tier))
            .or_else(|| {
                crate::prompt_refine_jobs::loop_refine_tier(payload).map(EarlyFitCheck::Loop)
            }),
        JobType::TrainingCaption => {
            crate::caption_jobs::loop_caption_tier(payload).map(EarlyFitCheck::Loop)
        }
        _ => None,
    }
}

/// The folder the handler would load `check`'s tier from, when it is installed. The refine cache
/// keys on it.
#[cfg(native_lane)]
#[allow(dead_code)]
fn early_fit_source(
    settings: &Settings,
    payload: &JsonObject,
    check: EarlyFitCheck,
) -> Option<PathBuf> {
    match check {
        EarlyFitCheck::Tiered(describer, tier) => {
            tiered_describer_weights_dir(settings, describer, tier).ok()
        }
        EarlyFitCheck::Loop(_) => crate::loop_utility::installed_weights(settings, payload)
            .ok()
            .map(|(_, weights)| weights),
    }
}

/// SW-F394 (E7, E11): refuse a describer tier this worker cannot hold BEFORE the dispatcher's
/// source guard hash-verifies its files (or downloads a cold revision), which on a host without a
/// recorded verdict reads the whole tier (34-114 GB for Qwen4). A request that cannot fit is refused
/// at once, never after a full verification. The floor is the catalog entry the API attached to
/// the job, never the files. The refusal is the handler's own message.
///
/// MLX makes the handler's own check: the tier's floor against total unified memory, which nothing
/// resident changes. Candle refuses here only what can never fit: the handler's floor against the
/// card's (capped) total, which bounds the free VRAM the handler reads. A tier the refine cache
/// already holds from the same folder is left to the handler, which reuses a warm one with no check.
/// Free VRAM and evicting the generator stay with the handler after the guard, so a tier that fits
/// the card is admitted exactly as before.
#[cfg(native_lane)]
#[allow(dead_code)]
pub(crate) async fn refuse_unfit_describer_before_verification(
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    let Some(check) = early_fit_check(&job.job_type, &job.payload) else {
        return Ok(());
    };
    let needed_gb = match check {
        #[cfg(target_os = "macos")]
        EarlyFitCheck::Tiered(describer, tier) => {
            describer_tier_floor_gb(&job.payload, describer, "mlx", tier)
        }
        #[cfg(not(target_os = "macos"))]
        EarlyFitCheck::Tiered(describer, tier) => describer_catalog_entry(&job.payload, describer)
            .and_then(|entry| crate::vram_gate::predicted_peak_gb(entry, tier)),
        EarlyFitCheck::Loop(tier) => crate::loop_utility::tier_floor_gb(&job.payload, tier),
    };
    let Some(needed_gb) = needed_gb else {
        return Ok(());
    };
    #[cfg(target_os = "macos")]
    let available_gb = crate::fit_gate::unified_total_gb();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let available_gb = {
        if let Some(source) = early_fit_source(settings, &job.payload, check) {
            if crate::refine_model_cache::refiner_resident_from(&source).await? {
                return Ok(());
            }
        }
        crate::refine_model_cache::fresh_card_budget(&settings.gpu_id)
            .await?
            .map(|card| card.total_gb)
    };
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    if let EarlyFitCheck::Tiered(describer, tier) = check {
        if tier == "bf16" && describer.candle_bf16_tp2_per_gpu_gb().is_some() {
            let explicit_tp2 = explicit_candle_tp2_requested(&settings.gpu_id);
            let pair_totals =
                crate::admission::budget::probe_candle_tp2_pair_budgets_fresh(&settings.gpu_id)
                    .await
                    .map(|[a, b]| [a.total_gb, b.total_gb]);
            if let Bf16Tp2Plan::TensorParallel2 {
                per_gpu_needed_gb,
                min_pair_available_gb,
            } = resolve_bf16_tp2_plan(
                describer,
                tier,
                Some(needed_gb),
                available_gb,
                pair_totals,
                pair_totals,
                explicit_tp2,
            ) {
                if min_pair_available_gb >= per_gpu_needed_gb {
                    return Ok(());
                }
                if explicit_tp2 {
                    return Err(bf16_tp2_refusal(
                        describer,
                        per_gpu_needed_gb,
                        min_pair_available_gb,
                    ));
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    let _ = settings;
    match check {
        EarlyFitCheck::Tiered(describer, tier) => {
            describer_fit_refusal(describer, tier, Some(needed_gb), available_gb)
        }
        EarlyFitCheck::Loop(tier) => {
            crate::loop_utility::fit_refusal(tier, Some(needed_gb), available_gb)
        }
    }
}

/// Without a native lane no describer runs, so there is nothing to refuse.
#[cfg(not(native_lane))]
#[allow(dead_code)]
pub(crate) async fn refuse_unfit_describer_before_verification(
    _settings: &Settings,
    _job: &JobSnapshot,
) -> WorkerResult<()> {
    Ok(())
}

/// The messages one image is described with: the system text is the instruction followed by the
/// fixed output contract; the user turn is the asset's `[USER]` text (the image rides beside it).
#[cfg(native_lane)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DescribePrompt {
    /// The editable describing instruction actually used (the default when the job sent none).
    pub(crate) instruction: String,
    /// The fixed JSON output contract, never editable.
    pub(crate) output_contract: String,
    pub(crate) user: String,
    exclusion_instruction: String,
    compact_exclusion_instruction: String,
    exclusions: Vec<sceneworks_core::options::prompt_content::PromptExclusion>,
    /// Default observation rules must not rewrite an explicit custom instruction's detail level.
    use_default_observation: bool,
    review_mode: DescribeReviewMode,
}

#[cfg(native_lane)]
impl DescribePrompt {
    fn reviews_pose(&self) -> bool {
        self.review_mode == DescribeReviewMode::Thorough && self.use_default_observation
    }

    pub(crate) fn with_exclusions(
        mut self,
        exclusions: &[sceneworks_core::options::prompt_content::PromptExclusion],
    ) -> Self {
        self.exclusions = exclusions.to_vec();
        self.exclusion_instruction =
            sceneworks_core::options::prompt_content::exclusion_instruction(exclusions);
        self.compact_exclusion_instruction =
            sceneworks_core::options::prompt_content::compact_exclusion_instruction(exclusions);
        self
    }

    fn with_empty_reply_retry_note(&self) -> Self {
        let mut retry = self.clone();
        if !retry.user.contains(EMPTY_REPLY_RETRY_NOTE) {
            if !retry.user.is_empty() {
                retry.user.push_str("\n\n");
            }
            retry.user.push_str(EMPTY_REPLY_RETRY_NOTE);
        }
        retry
    }

    /// Build `model`'s prompt for a job's optional instruction. Returns the prompt and whether the
    /// model's default instruction was used.
    pub(crate) fn for_instruction(model: DescribeModel, instruction: Option<&str>) -> (Self, bool) {
        let custom = instruction
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        let is_default = custom.is_none();
        let prompt = Self {
            instruction: custom.unwrap_or_else(|| default_describe_instruction(model)),
            output_contract: crate::prompt_refine_jobs::magic_section_from(
                IMAGE_BATCH_DESCRIBE_V1,
                model.output_section(),
            ),
            user: crate::prompt_refine_jobs::magic_section_from(IMAGE_BATCH_DESCRIBE_V1, "USER"),
            exclusion_instruction: String::new(),
            compact_exclusion_instruction: String::new(),
            exclusions: Vec::new(),
            use_default_observation: is_default,
            review_mode: DescribeReviewMode::default(),
        };
        (prompt, is_default)
    }

    /// Instruction, fixed output contract, then optional exclusions. Exclusions take precedence
    /// over content requests while explicitly preserving the contract's output shape.
    pub(crate) fn system(&self) -> String {
        let instruction = sceneworks_core::options::prompt_content::select_content_sections(
            &self.instruction,
            &self.exclusions,
        );
        let system = format!("{}\n\n{}", instruction, self.output_contract);
        if self.exclusion_instruction.is_empty() {
            system
        } else {
            format!("{system}\n\n{}", self.exclusion_instruction)
        }
    }

    /// JoyCaption's one prompt: instruction, contract, and the user line or compact exclusions.
    pub(crate) fn single_turn(&self) -> String {
        if self.exclusion_instruction.is_empty() {
            format!("{}\n\n{}", self.system(), self.user)
        } else {
            // Compact rules replace the user line, keeping JoyCaption under 4,000 characters
            // even at the maximum instruction size. Other providers use the explicit rules.
            format!(
                "{}\n\n{}\n\n{}",
                sceneworks_core::options::prompt_content::select_content_sections(
                    &self.instruction,
                    &self.exclusions
                ),
                self.output_contract,
                self.compact_exclusion_instruction
            )
        }
    }

    pub(crate) fn user(&self) -> String {
        if self.exclusion_instruction.is_empty() {
            self.user.clone()
        } else {
            format!("{}\n\n{}", self.user, self.exclusion_instruction)
        }
    }
}

/// `model`'s default editable describing instruction: the asset's `[SYSTEM]` block for the Vision
/// Captioner, its condensed `[JOYCAPTION_SYSTEM]` block for JoyCaption (neither holds the output
/// contract — that is the separate `[OUTPUT]` block).
#[cfg(native_lane)]
pub(crate) fn default_describe_instruction(model: DescribeModel) -> String {
    sceneworks_core::dataset_batch_describe::default_describe_instruction(
        IMAGE_BATCH_DESCRIBE_V1,
        Some(model.repo()),
    )
}

/// The parsed fields of one described image, in [`DESCRIBE_FIELDS`] order (each may be empty).
#[cfg(native_lane)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DescribedFields {
    pub(crate) fields: [String; DESCRIBE_FIELDS.len()],
    /// Set when the reply was cut off at the reply budget and only part of it was kept (see
    /// [`recover_cut_off_reply`]): what the cut cost, shown on the image's row.
    pub(crate) notice: Option<String>,
}

/// The named slots of one pose entry, in order: the key the Vision Captioner writes and the label
/// of its clause in the stored line.
#[cfg(native_lane)]
pub(crate) const POSE_SLOTS: [(&str, &str); 11] = [
    ("body_line", "Body line"),
    ("stance", "Stance"),
    ("facing", "Facing"),
    ("torso", "Torso"),
    ("head", "Head"),
    ("left_arm", "Left arm"),
    ("right_arm", "Right arm"),
    ("left_leg", "Left leg"),
    ("right_leg", "Right leg"),
    ("depth", "Depth"),
    ("placement", "Placement"),
];

/// What a pose slot the model left missing or blank is stored as. The prompt tells the model to
/// write "hidden" for a hidden limb; a missing slot is a model error for that slot only, so the
/// image keeps the rest of its pose instead of failing.
#[cfg(native_lane)]
pub(crate) const POSE_SLOT_NOT_STATED: &str = "not stated";

/// The decode schema of a Vision Captioner-class describer reply (the asset's `[OUTPUT]` contract,
/// SW-7403), built from what [`parse_described_fields`] reads: the [`DESCRIBE_FIELDS`] in the
/// contract's order (pose last), each optional because a missing field parses as empty, and `pose`
/// as a list of entries holding an optional `label` and the optional [`POSE_SLOTS`]. Every object
/// is closed: the parser ignores any other key, so the grammar never opens one. Strings carry no
/// minimum length, because an excluded field is written as `""`.
#[cfg(native_lane)]
pub(crate) fn describer_reply_schema() -> Value {
    let closed = |properties: JsonObject| {
        serde_json::json!({
            "type": "object",
            "properties": properties,
            "required": [],
            "additionalProperties": false,
        })
    };
    let text = || serde_json::json!({"type": "string"});
    let entry: JsonObject = std::iter::once("label")
        .chain(POSE_SLOTS.iter().map(|(slot, _)| *slot))
        .map(|key| (key.to_owned(), text()))
        .collect();
    let fields: JsonObject = DESCRIBE_FIELDS
        .iter()
        .filter(|&&name| name != "pose")
        .map(|&name| (name.to_owned(), text()))
        .chain(std::iter::once((
            "pose".to_owned(),
            serde_json::json!({"type": "array", "items": closed(entry)}),
        )))
        .collect();
    closed(fields)
}

/// [`describer_reply_schema`] as the decode constraint every describe request and its content edit
/// send (SW-7403).
#[cfg(native_lane)]
pub(crate) fn describer_reply_constraint() -> gen_core::core_llm::Constraint {
    crate::prompt_refine_jobs::reply_schema_constraint(&describer_reply_schema())
}

/// The describer reply constraint `model` enforces, for its content edit: the reply schema, or
/// plain JSON on a model without schema enforcement.
#[cfg(native_lane)]
fn describer_supported_reply(
    model: &dyn gen_core::core_llm::TextLlm,
) -> Option<gen_core::core_llm::Constraint> {
    crate::prompt_refine_jobs::supported_reply_constraint(
        Some(describer_reply_constraint()),
        &model.descriptor().capabilities,
    )
}

/// Parse a describer reply into the fields: the outermost JSON object (reasoning blocks and code
/// fences stripped). A missing or `null` field is an empty string; `pose` may also be a list of
/// per-person slot objects (see [`flatten_pose`]); a field of any other non-string type, a reply
/// that is not an object, or an object with every field empty is an error (the image is flagged,
/// not dropped).
#[cfg(native_lane)]
pub(crate) fn parse_described_fields(raw: &str) -> Result<DescribedFields, String> {
    let cleaned = crate::prompt_refine_jobs::clean_json_output(raw);
    let value: Value = serde_json::from_str(&cleaned)
        .map_err(|error| format!("The describer reply is not a JSON object ({error})."))?;
    let Value::Object(object) = value else {
        return Err("The describer reply is not a JSON object.".to_owned());
    };
    described_fields_from(|name| object.get(name))
}

/// The lenient parse for a describer without constrained decoding (JoyCaption): reasoning blocks
/// and code fences stripped, then the FIRST complete JSON object anywhere in the reply (leading
/// prose, trailing prose, or a second object after it are ignored), with field names matched
/// ignoring ASCII case. The field rules are the strict parse's: missing or `null` is empty, `pose`
/// may be plain text or slot objects, any other non-string is an error, all empty is an error.
#[cfg(native_lane)]
pub(crate) fn parse_lenient_described_fields(raw: &str) -> Result<DescribedFields, String> {
    let text = crate::text_clean::strip_reasoning_and_fence(raw);
    let object = text
        .match_indices('{')
        .find_map(|(start, _)| {
            match serde_json::Deserializer::from_str(&text[start..])
                .into_iter::<Value>()
                .next()
            {
                Some(Ok(Value::Object(object))) => Some(object),
                _ => None,
            }
        })
        .ok_or_else(|| "The describer reply holds no complete JSON object.".to_owned())?;
    described_fields_from(|name| {
        object.get(name).or_else(|| {
            object
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value)
        })
    })
}

/// The fields of a parsed reply object, each read through `field`.
#[cfg(native_lane)]
fn described_fields_from<'a>(
    field: impl Fn(&str) -> Option<&'a Value>,
) -> Result<DescribedFields, String> {
    let mut fields: [String; DESCRIBE_FIELDS.len()] = Default::default();
    for (slot, name) in fields.iter_mut().zip(DESCRIBE_FIELDS) {
        *slot = match field(name) {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(text)) => bounded_text(text.trim(), MAX_DESCRIBE_FIELD_CHARS),
            Some(value @ (Value::Array(_) | Value::Object(_))) if name == "pose" => {
                bounded_text(&flatten_pose(value)?, MAX_DESCRIBE_FIELD_CHARS)
            }
            Some(other) => {
                return Err(format!(
                    "The describer reply's {name:?} field is not a string ({other})."
                ))
            }
        };
    }
    if fields.iter().all(String::is_empty) {
        return Err(EMPTY_DESCRIBER_FIELDS_ERROR.to_owned());
    }
    Ok(DescribedFields {
        fields,
        notice: None,
    })
}

/// The stored text of a structured `pose`: one line per entry, in reply order. An entry object is
/// `<label> — Body line: …; Stance: …; …` with every [`POSE_SLOTS`] clause (a missing, null or
/// blank slot reads [`POSE_SLOT_NOT_STATED`]); an entry without a label (an animal) is the clauses
/// alone. The list form the contract asks for, a lone entry object, and a map keyed by label
/// (`{"woman_1": {slots…}}`, each key the label of its entry) are all accepted. A text entry is
/// kept as written, and an empty entry is skipped, so an empty list is an empty field.
#[cfg(native_lane)]
pub(crate) fn flatten_pose(value: &Value) -> Result<String, String> {
    let entries: Vec<(Option<&str>, &Value)> = match value {
        Value::Array(entries) => entries.iter().map(|entry| (None, entry)).collect(),
        Value::Object(map) if is_pose_map(map) => map
            .iter()
            .map(|(label, entry)| (Some(label.as_str()), entry))
            .collect(),
        entry => vec![(None, entry)],
    };
    let mut lines = Vec::new();
    for (label, entry) in entries {
        let line = match entry {
            Value::Null => String::new(),
            Value::String(text) => match label.map(one_line).filter(|label| !label.is_empty()) {
                Some(label) if !text.trim().is_empty() => format!("{label} — {}", one_line(text)),
                _ => one_line(text),
            },
            Value::Object(object) => pose_line(object, label),
            other => {
                return Err(format!(
                    "The describer reply's \"pose\" entry is not an object ({other})."
                ))
            }
        };
        if !line.is_empty() {
            lines.push(line);
        }
    }
    Ok(lines.join("\n"))
}

/// Whether a `pose` object is a map keyed by label rather than one entry (see
/// [`is_lone_pose_entry`]).
#[cfg(native_lane)]
fn is_pose_map(map: &JsonObject) -> bool {
    !map.is_empty()
        && !is_lone_pose_entry(
            map.iter()
                .map(|(key, value)| (key.as_str(), Some(value.is_object()))),
        )
}

/// Whether a `pose` object's members make it ONE entry rather than a map keyed by label: it has a
/// `label` member, or a slot-named member whose value is not an object. A map's values are the
/// entries (objects), so a label that happens to be a slot name still reads as a map key. Each
/// member is its key and whether its value is an object (`None` when the value is not known yet,
/// as for a member cut off before its value began).
#[cfg(native_lane)]
fn is_lone_pose_entry<'a>(members: impl IntoIterator<Item = (&'a str, Option<bool>)>) -> bool {
    members.into_iter().any(|(key, is_object)| {
        key.eq_ignore_ascii_case("label")
            || (is_object == Some(false)
                && POSE_SLOTS
                    .iter()
                    .any(|(slot, _)| key.eq_ignore_ascii_case(slot)))
    })
}

/// One person's stored pose line; empty when the entry has no label and no slot text at all.
/// `map_label` is the entry's key when the pose came as a map keyed by label.
#[cfg(native_lane)]
fn pose_line(entry: &JsonObject, map_label: Option<&str>) -> String {
    let text = |key: &str| {
        entry
            .get(key)
            .or_else(|| {
                entry
                    .iter()
                    .find(|(name, _)| name.eq_ignore_ascii_case(key))
                    .map(|(_, value)| value)
            })
            .map(slot_text)
            .unwrap_or_default()
    };
    let slots: Vec<(&str, String)> = POSE_SLOTS
        .iter()
        .map(|(key, name)| (*name, text(key)))
        .collect();
    let mut label = text("label");
    if label.is_empty() {
        label = map_label.map(one_line).unwrap_or_default();
    }
    if label.is_empty() && slots.iter().all(|(_, value)| value.is_empty()) {
        return String::new();
    }
    let clauses = slots
        .iter()
        .map(|(name, value)| {
            let value = if value.is_empty() {
                POSE_SLOT_NOT_STATED
            } else {
                value
            };
            format!("{name}: {value}")
        })
        .collect::<Vec<_>>()
        .join("; ");
    if label.is_empty() {
        clauses
    } else {
        format!("{label} — {clauses}")
    }
}

/// One slot's text: a string as written; a list's items joined with ", "; a nested object as
/// `key: value` clauses joined with ", "; a number or boolean as written. Empty for null or blank.
#[cfg(native_lane)]
fn slot_text(value: &Value) -> String {
    let joined = |parts: Vec<String>| {
        parts
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(", ")
    };
    match value {
        Value::Null => String::new(),
        Value::String(text) => one_line(text),
        Value::Bool(_) | Value::Number(_) => value.to_string(),
        Value::Array(items) => joined(items.iter().map(slot_text).collect()),
        Value::Object(members) => joined(
            members
                .iter()
                .map(|(key, value)| {
                    let text = slot_text(value);
                    if text.is_empty() {
                        text
                    } else {
                        format!("{}: {text}", one_line(&key.replace('_', " ")))
                    }
                })
                .collect(),
        ),
    }
}

/// `text` with every whitespace run (newlines included) collapsed to one space, so a slot can
/// never break the one-line-per-person layout.
#[cfg(native_lane)]
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The error of a reply cut off at the reply budget before its description was complete.
#[cfg(native_lane)]
pub(crate) const CUT_OFF_BEFORE_DESCRIPTION: &str =
    "The reply reached the length limit before the description was complete.";

/// What survives of a reply that did not parse because it was cut off at the reply budget: the
/// JSON object it started ends before it closes. Every complete top-level field is kept, and a cut
/// `pose` keeps only its complete entries (an entry cut part-way is dropped, never half-kept). The
/// image is described, with a [`DescribedFields::notice`] saying what the cut cost; a reply cut
/// before `description` is complete is a failure with [`CUT_OFF_BEFORE_DESCRIPTION`]. `None` when
/// the reply is not a cut-off object (it closes, or is malformed), so its own parse error stands.
#[cfg(native_lane)]
pub(crate) fn recover_cut_off_reply(raw: &str) -> Option<Result<DescribedFields, String>> {
    let text = crate::text_clean::strip_reasoning_and_fence(raw);
    let open = text
        .match_indices('{')
        .find_map(|(start, _)| open_members(&text[start + 1..], true))?;
    let mut object = JsonObject::new();
    for (key, value) in open.complete {
        object.insert(key.unwrap_or_default(), value);
    }
    let has =
        |object: &JsonObject, name: &str| object.keys().any(|key| key.eq_ignore_ascii_case(name));
    // A pose cut part-way keeps its complete entries; `pose_cut` is how many.
    let mut pose_cut: Option<usize> = None;
    if let Some(cut) = open.cut.filter(|cut| {
        cut.key
            .as_deref()
            .is_some_and(|key| key.eq_ignore_ascii_case("pose"))
    }) {
        let partial = cut.partial.trim_start();
        let is_object = partial.starts_with('{');
        let mut entries = if is_object || partial.starts_with('[') {
            open_members(&partial[1..], is_object)
                .map(|inner| {
                    // An object that never closed is either one entry cut part-way (dropped
                    // whole, never half-kept) or a map keyed by label (its complete entries kept,
                    // the cut last one dropped).
                    if is_object {
                        let cut_member = inner.cut.as_ref().and_then(|member| {
                            let started = member.partial.trim_start();
                            member.key.as_deref().map(|key| {
                                (key, (!started.is_empty()).then(|| started.starts_with('{')))
                            })
                        });
                        let members = inner
                            .complete
                            .iter()
                            .map(|(key, value)| {
                                (key.as_deref().unwrap_or_default(), Some(value.is_object()))
                            })
                            .chain(cut_member);
                        if is_lone_pose_entry(members) {
                            return Vec::new();
                        }
                    }
                    inner.complete
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if is_object {
            // A map entry that is not an entry object or text cannot be a person.
            entries.retain(|(_, value)| value.is_object() || value.is_string());
        }
        let is_map = is_object;
        pose_cut = Some(entries.len());
        let value = if is_map {
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key.unwrap_or_default(), value))
                    .collect(),
            )
        } else {
            Value::Array(entries.into_iter().map(|(_, value)| value).collect())
        };
        object.insert("pose".to_owned(), value);
    }
    if !has(&object, "description") {
        return Some(Err(CUT_OFF_BEFORE_DESCRIPTION.to_owned()));
    }
    let mut parts = Vec::new();
    match pose_cut {
        Some(0) => parts.push(
            "the pose was cut off before any person was complete, so it is left out".to_owned(),
        ),
        Some(count) => parts.push(format!(
            "the pose covers only the first {count} {} in this image",
            if count == 1 { "person" } else { "people" }
        )),
        None if !has(&object, "pose") => parts.push("the pose is missing".to_owned()),
        None => {}
    }
    let missing: Vec<&str> = DESCRIBE_FIELDS
        .iter()
        .copied()
        .filter(|field| *field != "pose" && !has(&object, field))
        .collect();
    if missing.is_empty() {
        if !parts.is_empty() {
            parts.push("the other fields are complete".to_owned());
        }
    } else {
        parts.push(format!(
            "{} {} cut off",
            missing.join(", "),
            if missing.len() == 1 { "was" } else { "were" }
        ));
    }
    let notice = (!parts.is_empty())
        .then(|| format!("The reply reached the length limit: {}.", parts.join("; ")));
    Some(
        described_fields_from(|name| {
            object.get(name).or_else(|| {
                object
                    .iter()
                    .find(|(key, _)| key.eq_ignore_ascii_case(name))
                    .map(|(_, value)| value)
            })
        })
        .map(|fields| DescribedFields { notice, ..fields }),
    )
}

/// The members of a JSON container that the text ends inside: every complete member (with its key
/// for an object) and the member cut off part-way, if any.
#[cfg(native_lane)]
struct OpenMembers<'a> {
    complete: Vec<(Option<String>, Value)>,
    cut: Option<CutMember<'a>>,
}

/// A member the text ends inside: its key (when it got that far) and the text of its value so far.
#[cfg(native_lane)]
struct CutMember<'a> {
    key: Option<String>,
    partial: &'a str,
}

/// Read a container from just after its opening bracket (`keyed` for an object). `None` when the
/// container closes or the text is malformed: only a container the text ends inside is cut off.
#[cfg(native_lane)]
fn open_members(text: &str, keyed: bool) -> Option<OpenMembers<'_>> {
    let skip_whitespace = |at: usize| text.len() - text[at..].trim_start().len();
    let mut complete = Vec::new();
    let mut at = 0;
    loop {
        at = skip_whitespace(at);
        let rest = &text[at..];
        if rest.is_empty() {
            return Some(OpenMembers {
                complete,
                cut: None,
            });
        }
        if rest.starts_with(',') {
            at += 1;
            continue;
        }
        if rest.starts_with(['}', ']']) {
            return None;
        }
        let key = if keyed {
            let key = match next_json_value(rest) {
                NextValue::Complete(Value::String(key), length) => {
                    at += length;
                    key
                }
                NextValue::CutOff => {
                    let cut = Some(CutMember {
                        key: None,
                        partial: "",
                    });
                    return Some(OpenMembers { complete, cut });
                }
                _ => return None,
            };
            at = skip_whitespace(at);
            if text[at..].is_empty() {
                let cut = Some(CutMember {
                    key: Some(key),
                    partial: "",
                });
                return Some(OpenMembers { complete, cut });
            }
            if !text[at..].starts_with(':') {
                return None;
            }
            at = skip_whitespace(at + 1);
            Some(key)
        } else {
            None
        };
        match next_json_value(&text[at..]) {
            NextValue::Complete(value, length) => {
                complete.push((key, value));
                at += length;
            }
            NextValue::CutOff => {
                let cut = Some(CutMember {
                    key,
                    partial: &text[at..],
                });
                return Some(OpenMembers { complete, cut });
            }
            NextValue::Malformed => return None,
        }
    }
}

#[cfg(native_lane)]
enum NextValue {
    /// A complete value and the bytes it spans.
    Complete(Value, usize),
    /// The text ends inside (or before) the value.
    CutOff,
    Malformed,
}

/// The JSON value at the start of `text`.
#[cfg(native_lane)]
fn next_json_value(text: &str) -> NextValue {
    let mut stream = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    match stream.next() {
        Some(Ok(value)) => NextValue::Complete(value, stream.byte_offset()),
        None => NextValue::CutOff,
        Some(Err(error)) if error.is_eof() => NextValue::CutOff,
        Some(Err(_)) => NextValue::Malformed,
    }
}

/// What a describer returns for one image. The outer `Err` fails the whole job (the model could not
/// load — every image would fail the same way); the inner `Err` is THIS image's failure, recorded on
/// its item.
#[cfg(native_lane)]
pub(crate) type DescribeFuture = BoxFuture<'static, WorkerResult<Result<String, String>>>;

#[cfg(native_lane)]
pub(crate) type DescribeBatchFuture = BoxFuture<'static, WorkerResult<Vec<Result<String, String>>>>;

/// One image describer behind the batch job (the SW-7083 JoyCaption seam).
#[cfg(native_lane)]
pub(crate) trait BatchDescriber: Send + Sync {
    /// Describe one decoded image with `prompt`, returning the raw reply. The future must stop
    /// promptly once `cancel` is tripped (a describer with its own cancel type bridges it by polling
    /// `cancel.is_cancelled()` from its progress callback).
    fn describe(
        &self,
        image: image::DynamicImage,
        prompt: &DescribePrompt,
        cancel: CancelFlag,
    ) -> DescribeFuture;

    /// Preferred chunk size for [`Self::describe_batch`] and [`Self::condense_batch`] (`SW-7359`).
    /// Production describers keep the default of `1` so each image's result and progress are
    /// published before starting the next image. This also checks cancellation between images
    /// and bounds the memory held for vision and decode.
    fn batch_chunk_size(&self) -> usize {
        1
    }

    /// Describe a chunk of decoded images with `prompt`, returning one raw reply per image in
    /// input order. The default runs [`Self::describe`] sequentially.
    fn describe_batch(
        &self,
        images: Vec<image::DynamicImage>,
        prompt: &DescribePrompt,
        cancel: CancelFlag,
    ) -> DescribeBatchFuture {
        let mut futures = Vec::with_capacity(images.len());
        for image in images {
            futures.push(self.describe(image, prompt, cancel.clone()));
        }
        Box::pin(async move {
            let mut replies = Vec::with_capacity(futures.len());
            for fut in futures {
                replies.push(fut.await?);
            }
            Ok(replies)
        })
    }

    /// Turn a raw reply into the description fields. The default is the strict JSON-object parse the
    /// constrained Vision Captioner needs; a describer without constrained decoding overrides it.
    fn parse(&self, raw: &str) -> Result<DescribedFields, String> {
        parse_described_fields(raw)
    }

    /// How many more times an image is described when its reply does not [`Self::parse`]. A
    /// generation error is never retried. Concrete describers override this when stochastic
    /// sampling can recover from an empty or unparseable reply.
    fn parse_retries(&self) -> usize {
        0
    }

    /// What survives of a reply that still does not parse after the last retry because it was cut
    /// off at the reply budget ([`recover_cut_off_reply`]); `None` keeps the parse error.
    fn recover(&self, raw: &str) -> Option<Result<DescribedFields, String>> {
        recover_cut_off_reply(raw)
    }

    /// Whether this describer runs the "Fit to" condensing step ([`Self::condense`]). JoyCaption
    /// has no text-only path, so its rows are never condensed.
    fn condenses(&self) -> bool {
        false
    }

    /// One text-only generation with the loaded model: `system` is the condensing instruction,
    /// `user` the fields. Only called when [`Self::condenses`].
    fn condense(
        &self,
        _system: String,
        _user: String,
        _source: String,
        _cancel: CancelFlag,
        _exclusions: Vec<sceneworks_core::options::prompt_content::PromptExclusion>,
    ) -> CondenseFuture {
        Box::pin(async { Ok(Err("This describer does not condense.".to_owned())) })
    }

    /// Condense a chunk of items in input order (`SW-7359`). The default runs [`Self::condense`]
    /// sequentially.
    fn condense_batch(
        &self,
        items: Vec<CondenseBatchInput>,
        cancel: CancelFlag,
    ) -> CondenseBatchFuture {
        let mut futures = Vec::with_capacity(items.len());
        for item in items {
            futures.push(self.condense(
                item.system,
                item.user,
                item.source,
                cancel.clone(),
                item.exclusions,
            ));
        }
        Box::pin(async move {
            let mut replies = Vec::with_capacity(futures.len());
            for fut in futures {
                replies.push(fut.await?);
            }
            Ok(replies)
        })
    }

    /// The job record's `decode` block: what the job's generations decoded with (SW-7204). `None`
    /// for a describer that records none.
    fn decode_record(&self) -> Option<Value> {
        None
    }

    /// The job record's `executionIdentity` block: what actually ran. `None` for a describer that
    /// records none.
    fn execution_identity(&self) -> Option<Value> {
        None
    }

    /// The admitted memory plan stamped into `memoryStrategy` via [`stamp_memory_decision`]
    /// (`SW-7421` / `MMA-5`, `ADM-5`, `AC2`).
    fn admitted_memory_plan(&self) -> Option<&crate::admission::AdmittedPlan> {
        None
    }
}

/// Select the batch chunk size for `model` under `composition` (`SW-7432` / `OPT-5`, `E11`):
/// - Tiered describers (`Qwen3.8-27B`, `Qwen4-35B-A3B`) engage batched speculative decoding
///   ([`BATCH_SPECULATIVE_CHUNK_SIZE`]) as a droppable speed rung when live budget covers the
///   resident composition (`composition.allow_batched_speculation`).
/// - In optimized composition or when live budget is near the minimum, drops batch size cleanly to
///   `1` so the job completes within minimum memory without OOM.
/// - Non-tiered describers stay sequential (`1`).
#[cfg(native_lane)]
pub(crate) fn select_describe_batch_chunk_size(
    model: DescribeModel,
    composition: &crate::admission::utility::LlmVlmComposition,
) -> usize {
    match model {
        DescribeModel::Tiered(_) if composition.allow_batched_speculation => {
            BATCH_SPECULATIVE_CHUNK_SIZE
        }
        _ => 1,
    }
}

/// The Vision Captioner (Qwen3-VL) describer: a JSON-constrained decode on the resident refine-model
/// cache, the model loaded once and reused across the dataset's images.
#[cfg(native_lane)]
pub(crate) struct VisionCaptionerDescriber {
    /// Which model is loaded: the Vision Captioner, a tiered describer or Loop. Its name leads the
    /// load and generation failure messages.
    pub(crate) model: DescribeModel,
    pub(crate) weights_dir: PathBuf,
    pub(crate) job_id: String,
    /// The installed block draft a tiered describer's load names (SW-7204); `None` for the other
    /// models and when no draft is installed.
    pub(crate) block_draft: Option<crate::block_draft::BlockDraftChoice>,
    /// The companion declared by this Loop job's frozen manifest; engine admission is optional.
    mtp_head_source: Option<String>,
    /// Optional KV compression policy selected by minimum-aware admission (`E6`).
    kv_compression: Option<gen_core::core_llm::KvCompressionPolicy>,
    /// Decoder-layer residency selected by admission (`SW-7428` / `OPT-1`).
    layer_residency: gen_core::core_llm::LayerResidency,
    /// Whether block-draft / speculative verification is allowed for this run (`SW-7430` / `E11`).
    allow_block_draft: bool,
    /// Whether an optional companion MTP head may ride the load (`false` in optimized composition).
    allow_mtp_head: bool,
    /// Batch chunk size (`1` by default and in optimized composition; `BATCH_SPECULATIVE_CHUNK_SIZE`
    /// for tiered describers in resident composition, `SW-7432` / `OPT-5`).
    batch_chunk_size: usize,
    /// Optional admitted memory plan stamped onto the job result via `stamp_memory_decision`.
    admitted_plan: Option<crate::admission::AdmittedPlan>,
    /// Optional tensor-parallel world size (`Some(2)` for Candle/CUDA BF16 TP=2, `SW-7362`/`SW-7363`).
    tensor_parallel: Option<usize>,
    /// What this job's generations decoded with, for the job record's `decode` block.
    pub(crate) decode: crate::block_draft::SharedDecodeTally,
}

#[cfg(native_lane)]
impl VisionCaptionerDescriber {
    /// A describer of `model` loading `weights_dir` with no block draft.
    pub(crate) fn new(model: DescribeModel, weights_dir: PathBuf, job_id: String) -> Self {
        Self {
            model,
            weights_dir,
            job_id,
            block_draft: None,
            mtp_head_source: None,
            kv_compression: None,
            layer_residency: gen_core::core_llm::LayerResidency::Resident,
            allow_block_draft: true,
            allow_mtp_head: true,
            batch_chunk_size: 1,
            admitted_plan: None,
            tensor_parallel: None,
            decode: match model {
                DescribeModel::Tiered(describer) => {
                    crate::block_draft::DescribeDecode::shared(describer.no_block_draft)
                }
                _ => Default::default(),
            },
        }
    }

    /// The same describer naming `draft` in its load.
    pub(crate) fn with_block_draft(
        mut self,
        draft: Option<crate::block_draft::BlockDraftChoice>,
    ) -> Self {
        self.block_draft = draft;
        self
    }

    /// The same describer naming Loop's installed MTP head `source` in its load.
    pub(crate) fn with_mtp_head_source(mut self, source: Option<String>) -> Self {
        self.mtp_head_source = source;
        self
    }

    /// The same describer requesting `policy` for KV cache compression (`SW-7421`, `E6`).
    #[cfg(test)]
    pub(crate) fn with_kv_compression(
        mut self,
        policy: gen_core::core_llm::KvCompressionPolicy,
    ) -> Self {
        self.kv_compression = Some(policy);
        self
    }

    /// Apply every admitted LLM/VLM composition knob (`SW-7421`, `SW-7428`, `SW-7430`, `SW-7432`)
    /// consistently: KV compression, decoder-layer residency, block-draft enablement, and batched
    /// speculative chunk sizing.
    pub(crate) fn with_composition(
        mut self,
        composition: &crate::admission::utility::LlmVlmComposition,
    ) -> Self {
        self.kv_compression = Some(composition.kv_compression);
        self.layer_residency = composition.layer_residency;
        self.allow_block_draft = composition.allow_block_draft;
        if !composition.allow_block_draft {
            self.block_draft = None;
        }
        self.allow_mtp_head = composition.allow_mtp_head;
        if !composition.allow_mtp_head {
            self.mtp_head_source = None;
        }
        self.batch_chunk_size = select_describe_batch_chunk_size(self.model, composition);
        self
    }

    /// The same describer stamping `plan` via `stamp_memory_decision` (`SW-7421`, `AC2`).
    pub(crate) fn with_admitted_plan(
        mut self,
        plan: Option<crate::admission::AdmittedPlan>,
    ) -> Self {
        self.admitted_plan = plan;
        self
    }

    /// The same describer requesting tensor parallelism (`Some(2)` for Candle/CUDA BF16 TP=2).
    pub(crate) fn with_tensor_parallel(mut self, tensor_parallel: Option<usize>) -> Self {
        self.tensor_parallel = tensor_parallel;
        self
    }
}

/// One `describe_generation_stats` event per generation: what the decode cost and which path it
/// ran (speculative proposer and acceptance, CUDA-graph replays), so a slow batch can be read from
/// the worker log rather than guessed at.
#[cfg(native_lane)]
fn emit_generation_stats(job_id: &str, phase: &str, output: &gen_core::core_llm::TextLlmOutput) {
    let timings = output.timings.as_ref();
    let decode_seconds = timings.map(|t| t.decode.as_secs_f64());
    let generated = output.usage.generated_tokens;
    let decode = output.decode.as_ref();
    let batch_speculative_fallback = decode.is_some_and(|d| {
        d.fallbacks
            .iter()
            .any(|reason| reason.contains(gen_core::core_llm::BATCH_SPECULATIVE_NOT_ADMITTED))
    });
    crate::emit_event(
        "describe_generation_stats",
        json!({
            "jobId": job_id,
            "phase": phase,
            "promptTokens": output.usage.prompt_tokens,
            "generatedTokens": generated,
            "prefillSeconds": timings.map(|t| t.prefill.as_secs_f64()),
            "decodeSeconds": decode_seconds,
            "decodeTokensPerSecond": decode_seconds
                .filter(|seconds| *seconds > 0.0)
                .map(|seconds| f64::from(generated) / seconds),
            "proposer": decode.map(|d| format!("{:?}", d.proposer)),
            "draftTokens": decode.and_then(|d| d.draft_tokens),
            "proposedTokens": decode.map(|d| d.proposed_tokens),
            "acceptedTokens": decode.map(|d| d.accepted_tokens),
            "lookupCascadeSteps": decode
                .and_then(|d| d.adaptive_speculative.as_ref())
                .map(|a| a.lookup_cascade_steps),
            "lookupCascadeAccepted": decode
                .and_then(|d| d.adaptive_speculative.as_ref())
                .map(|a| a.lookup_cascade_accepted),
            "targetForwards": decode.map(|d| d.target_forwards),
            "sampler": decode.map(|d| d.sampler.clone()),
            "cudaGraphsReplayed": decode.map(|d| d.cuda_graphs.replayed),
            "cudaGraphsEager": decode.map(|d| d.cuda_graphs.eager),
            "batchSpeculativeFallback": batch_speculative_fallback,
            "fallbacks": decode.map(|d| d.fallbacks.clone()).unwrap_or_default(),
        }),
    );
}

/// Add one generation on `model` to the job's decode tally (SW-7204), with its decode speed.
#[cfg(native_lane)]
fn note_decode(
    tally: &crate::block_draft::SharedDecodeTally,
    phase: crate::block_draft::DecodePhase,
    model: &dyn gen_core::core_llm::TextLlm,
    output: &gen_core::core_llm::TextLlmOutput,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
) {
    let mut tally = tally
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    tally.note(
        phase,
        output.decode.as_ref(),
        model.load_report().as_ref(),
        block_draft,
    );
    tally.note_speed(
        phase,
        output.usage.generated_tokens,
        output.timings.as_ref().map(|t| t.decode.as_secs_f64()),
    );
}

/// The refine-cache load a Vision Captioner-class describer makes for `weights_dir` (naming a
/// tiered describer's installed block draft, SW-7204): its spec and requirements, which together
/// are the cache key. Shared with the tier memory check so that check asks the cache about exactly
/// the model the describe call loads.
#[cfg(native_lane)]
pub(crate) fn vision_describer_load(
    weights_dir: &Path,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
) -> (
    gen_core::core_llm::LoadSpec,
    gen_core::core_llm::ModelRequirements,
) {
    use gen_core::core_llm::{Constraint, ModelRequirements};
    let spec = crate::block_draft::with_block_draft(
        gen_core::core_llm::LoadSpec {
            source: weights_dir.to_string_lossy().into_owned(),
            // A snapshot directory carries its own projector (see `catalog_semantic_jobs`).
            ..Default::default()
        },
        block_draft,
    );
    // Resolve on the JSON constraint alone, exactly like the `image_caption` task: no provider
    // statically advertises vision + Json for a Qwen-VL snapshot; `mlx-llama`/`candle-llama`
    // flip to vision at load (see `prompt_refine_jobs`).
    (
        spec,
        ModelRequirements::default().with_constraint(Constraint::Json),
    )
}

/// The refine-cache load of `model` from `weights_dir`, with its installed block draft and Loop's
/// MTP head: its spec and requirements, which together are the cache key. Every feature that loads
/// a model batch describe runs through the refine cache (the Vision Captioner, a tiered describer's
/// tier, Loop) builds its load here, so switching between those features reuses the resident model
/// rather than loading a second copy beside it (SW-F394). The requirements only choose the
/// provider; each caller's decode constraint is its own.
#[cfg(native_lane)]
pub(crate) fn describer_load(
    model: DescribeModel,
    weights_dir: &Path,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
    mtp_head_source: Option<String>,
) -> (
    gen_core::core_llm::LoadSpec,
    gen_core::core_llm::ModelRequirements,
) {
    let (mut spec, requirements) = vision_describer_load(weights_dir, block_draft);
    spec.mtp_head_source = mtp_head_source;
    let requirements = if model == DescribeModel::Loop {
        crate::loop_utility::requirements()
    } else {
        requirements
    };
    (spec, requirements)
}

#[cfg(native_lane)]
impl VisionCaptionerDescriber {
    /// The cache key both generations use: the condensing step must hit the model the describe
    /// call loaded, so its spec and requirements are the describe call's exactly. The tier
    /// memory admission asks the refine cache about the same key ([`vision_describer_load`]).
    pub(crate) fn load_key(
        &self,
    ) -> (
        gen_core::core_llm::LoadSpec,
        gen_core::core_llm::ModelRequirements,
    ) {
        let effective_draft = self.block_draft.as_ref().filter(|_| self.allow_block_draft);
        let effective_mtp_head = self
            .mtp_head_source
            .as_ref()
            .filter(|_| self.allow_mtp_head)
            .cloned();
        let (spec, requirements) = describer_load(
            self.model,
            &self.weights_dir,
            effective_draft,
            effective_mtp_head,
        );
        let spec = crate::block_draft::with_block_draft_for_composition(
            spec,
            effective_draft,
            self.allow_block_draft,
        );
        let mut spec =
            crate::admission::utility::apply_llm_layer_residency(spec, self.layer_residency);
        spec.tensor_parallel = self.tensor_parallel;
        (spec, requirements)
    }
}

/// One image describe request: the system and user prompts with the image, the reply schema,
/// reasoning only in thorough mode, and the describer's speculative option (`product`; `auto` on
/// the tiered describers and Loop) with the engine's measured verify layout from `block_draft`
/// (`SW-7430` / `OPT-3`), or dropped cleanly in optimized composition (`allow_block_draft ==
/// false`).
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn describe_request_with_draft(
    product: Option<gen_core::core_llm::Speculative>,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
    allow_block_draft: bool,
    system: String,
    user: String,
    image: gen_core::core_llm::ImageRef,
    capabilities: &gen_core::core_llm::TextLlmCapabilities,
    review_mode: DescribeReviewMode,
    cancel: CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    use gen_core::core_llm::{Content, Message, Role, Sampling, TextLlmRequest, ThinkingMode};
    // Bulk work stays answer-only and JSON-constrained unless the user chooses thorough review.
    // The optional reasoning and final answer share a larger budget only in that mode.
    let reasoning = capabilities.supports_thinking && review_mode == DescribeReviewMode::Thorough;
    let thinking = if reasoning {
        ThinkingMode::Enabled
    } else {
        ThinkingMode::Disabled
    };
    // SW-7403: the describer's reply schema, the same for every Vision Captioner-class model.
    let constraint = crate::prompt_refine_jobs::json_decode_constraint(
        Some(describer_reply_constraint()),
        capabilities,
        thinking,
    );
    let (speculative, speculative_verify) =
        crate::block_draft::request_speculation(product, block_draft, allow_block_draft);
    TextLlmRequest {
        progress: Some(crate::load_progress::text_observer()),
        messages: vec![
            Message::system(system),
            Message {
                role: Role::User,
                content: vec![Content::Image(image), Content::text(user)],
                thinking: None,
                tool_calls: Vec::new(),
            },
        ],
        sampling: Sampling {
            temperature: 0.4,
            top_p: 0.9,
            ..Sampling::default()
        },
        max_new_tokens: if reasoning {
            crate::prompt_refine_jobs::REASONING_DESCRIBE_MAX_NEW_TOKENS
        } else {
            DESCRIBE_MAX_NEW_TOKENS
        },
        constraint,
        cancel,
        thinking,
        speculative,
        speculative_verify,
        kv_compression,
        ..Default::default()
    }
}

/// Convenience wrapper over [`describe_request_with_draft`] with default resident speculation
/// (`allow_block_draft = true`, no custom draft verify override).
#[cfg(all(test, native_lane))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn describe_request(
    product: Option<gen_core::core_llm::Speculative>,
    system: String,
    user: String,
    image: gen_core::core_llm::ImageRef,
    capabilities: &gen_core::core_llm::TextLlmCapabilities,
    review_mode: DescribeReviewMode,
    cancel: CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    describe_request_with_draft(
        product,
        None,
        true,
        system,
        user,
        image,
        capabilities,
        review_mode,
        cancel,
        kv_compression,
    )
}

/// [`describe_request_with_draft`] with `model`'s own speculative option and per-image soft-token
/// budget (`Some(560)` for Gemma 4 31B and 26B-A4B; `None` for every other describer).
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn describe_request_for_model_with_draft(
    model: DescribeModel,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
    allow_block_draft: bool,
    system: String,
    user: String,
    image: gen_core::core_llm::ImageRef,
    capabilities: &gen_core::core_llm::TextLlmCapabilities,
    review_mode: DescribeReviewMode,
    cancel: CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    let mut request = describe_request_with_draft(
        model.speculative(),
        block_draft,
        allow_block_draft,
        system,
        user,
        image,
        capabilities,
        review_mode,
        cancel,
        kv_compression,
    );
    request.image_soft_token_budget = model.image_soft_token_budget();
    request
}

/// [`describe_request`] with `model`'s own speculative option and per-image soft-token budget
/// (`Some(560)` for Gemma 4 31B and 26B-A4B; `None` for every other describer).
#[cfg(native_lane)]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn describe_request_for_model(
    model: DescribeModel,
    system: String,
    user: String,
    image: gen_core::core_llm::ImageRef,
    capabilities: &gen_core::core_llm::TextLlmCapabilities,
    review_mode: DescribeReviewMode,
    cancel: CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    describe_request_for_model_with_draft(
        model,
        None,
        true,
        system,
        user,
        image,
        capabilities,
        review_mode,
        cancel,
        kv_compression,
    )
}

/// One text-only condense request: plain text, thinking off, and the describer's speculative
/// option with the engine's measured verify layout (`SW-7430` / `OPT-3`), or dropped cleanly in
/// optimized composition (`allow_block_draft == false`).
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn condense_request_with_draft(
    product: Option<gen_core::core_llm::Speculative>,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
    allow_block_draft: bool,
    system: String,
    user: String,
    cancel: CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    use gen_core::core_llm::{Message, Sampling, TextLlmRequest, ThinkingMode};
    let (speculative, speculative_verify) =
        crate::block_draft::request_speculation(product, block_draft, allow_block_draft);
    TextLlmRequest {
        progress: Some(crate::load_progress::text_observer()),
        messages: vec![Message::system(system), Message::user(user)],
        sampling: Sampling {
            temperature: 0.4,
            top_p: 0.9,
            ..Sampling::default()
        },
        max_new_tokens: condense::CONDENSE_MAX_NEW_TOKENS,
        constraint: None,
        cancel,
        thinking: ThinkingMode::Disabled,
        speculative,
        speculative_verify,
        kv_compression,
        ..Default::default()
    }
}

/// Convenience wrapper over [`condense_request_with_draft`] with default resident speculation.
#[cfg(all(test, native_lane))]
pub(crate) fn condense_request(
    product: Option<gen_core::core_llm::Speculative>,
    system: String,
    user: String,
    cancel: CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    condense_request_with_draft(product, None, true, system, user, cancel, kv_compression)
}

#[cfg(native_lane)]
fn map_text_generation_error(error: gen_core::core_llm::Error, cancel: &CancelFlag) -> WorkerError {
    if matches!(error, gen_core::core_llm::Error::Canceled) || cancel.is_cancelled() {
        WorkerError::Canceled(CANCEL_MESSAGE.to_owned())
    } else {
        crate::llm_admission_refusal("", &error)
            .unwrap_or_else(|| WorkerError::Engine(error.to_string()))
    }
}

#[cfg(native_lane)]
fn map_checked_generation_result<T, U>(
    name: &str,
    result: WorkerResult<T>,
    map_ok: impl FnOnce(T) -> U,
) -> WorkerResult<Result<U, String>> {
    match result {
        Ok(value) => Ok(Ok(map_ok(value))),
        Err(WorkerError::Canceled(message)) => Err(WorkerError::Canceled(message)),
        Err(error) => Ok(Err(format!("{name} generation failed: {error}"))),
    }
}

#[cfg(native_lane)]
struct VisionGenerationTelemetry<'a> {
    job_id: &'a str,
    phase: &'a str,
    decode_phase: crate::block_draft::DecodePhase,
    tally: &'a crate::block_draft::SharedDecodeTally,
    block_draft: Option<&'a crate::block_draft::BlockDraftChoice>,
}

#[cfg(native_lane)]
fn record_vision_generation_telemetry(
    model: &dyn gen_core::core_llm::TextLlm,
    request: &gen_core::core_llm::TextLlmRequest,
    generation: &gen_core::core_llm::Result<gen_core::core_llm::TextLlmOutput>,
    telemetry: &VisionGenerationTelemetry<'_>,
) {
    crate::llm_kv_cache::KvCacheRecord::of(
        crate::llm_kv_cache::NATIVE_LLM_ENGINE,
        request.kv_compression,
        generation,
        |output| output.kv_cache.as_ref(),
    )
    .emit(telemetry.job_id);
    if let Ok(output) = generation {
        emit_generation_stats(telemetry.job_id, telemetry.phase, output);
        note_decode(
            telemetry.tally,
            telemetry.decode_phase,
            model,
            output,
            telemetry.block_draft,
        );
    }
}

#[cfg(native_lane)]
fn run_vision_text_generation<F: FnMut()>(
    model: &dyn gen_core::core_llm::TextLlm,
    request: &gen_core::core_llm::TextLlmRequest,
    telemetry: &VisionGenerationTelemetry<'_>,
    cache_bound: &mut crate::mlx_decode_cache::DecodeCacheBound<F>,
) -> WorkerResult<gen_core::core_llm::TextLlmOutput> {
    use gen_core::core_llm::StreamEvent;
    let generation = crate::load_progress::generate_text(model, request, &mut |event| {
        if matches!(event, StreamEvent::Token { .. }) {
            cache_bound.note_event();
        }
    });
    record_vision_generation_telemetry(model, request, &generation, telemetry);
    generation.map_err(|error| map_text_generation_error(error, &request.cancel))
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vision_describe_on_model(
    model: &dyn gen_core::core_llm::TextLlm,
    name: &str,
    job_id: &str,
    request: &mut gen_core::core_llm::TextLlmRequest,
    exclusions: &[sceneworks_core::options::prompt_content::PromptExclusion],
    review_pose: bool,
    tally: &crate::block_draft::SharedDecodeTally,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
) -> WorkerResult<Result<String, String>> {
    // sc-24029: bound MLX's process-global freed-buffer cache across the decode.
    let mut cache_bound = crate::mlx_decode_cache::DecodeCacheBound::mlx();
    let telemetry = VisionGenerationTelemetry {
        job_id,
        phase: "describe",
        decode_phase: crate::block_draft::DecodePhase::Describe,
        tally,
        block_draft,
    };
    let reply = describer_supported_reply(model);
    let checked = crate::prompt_content_guard::generate_checked(
        request,
        exclusions,
        job_id,
        review_pose,
        reply.as_ref(),
        |request| run_vision_text_generation(model, request, &telemetry, &mut cache_bound),
    );
    map_checked_generation_result(name, checked, |output| output.text)
}

#[cfg(native_lane)]
fn batch_generation_canceled(
    requests: &[gen_core::core_llm::TextLlmRequest],
    outputs: &[gen_core::core_llm::Result<gen_core::core_llm::TextLlmOutput>],
) -> bool {
    use gen_core::core_llm::{Error as CoreError, FinishReason};
    requests.iter().zip(outputs).any(|(req, res)| {
        req.cancel.is_cancelled()
            || matches!(res, Err(CoreError::Canceled))
            || matches!(
                res,
                Ok(out) if out.finish_reason == Some(FinishReason::Cancelled)
            )
    })
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vision_describe_batch_on_model(
    model: &dyn gen_core::core_llm::TextLlm,
    name: &str,
    job_id: &str,
    requests: &mut [gen_core::core_llm::TextLlmRequest],
    exclusions: &[sceneworks_core::options::prompt_content::PromptExclusion],
    review_pose: bool,
    tally: &crate::block_draft::SharedDecodeTally,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
) -> WorkerResult<Vec<Result<String, String>>> {
    use gen_core::core_llm::{FinishReason, StreamEvent};
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    let mut cache_bound = crate::mlx_decode_cache::DecodeCacheBound::mlx();
    let telemetry = VisionGenerationTelemetry {
        job_id,
        phase: "describe",
        decode_phase: crate::block_draft::DecodePhase::Describe,
        tally,
        block_draft,
    };
    let batch_outputs =
        crate::load_progress::generate_text_batch(model, requests, &mut |_, event| {
            if matches!(event, StreamEvent::Token { .. }) {
                cache_bound.note_event();
            }
        });
    if batch_outputs.len() != requests.len() {
        return Err(WorkerError::Engine(format!(
            "{name} batch generation returned {} result(s) for {} request(s).",
            batch_outputs.len(),
            requests.len()
        )));
    }
    // Check full-batch cancellation before recording telemetry or running per-slot content-guard
    // passes so canceled/partial slots never pollute `SharedDecodeTally` or trigger extra model
    // calls.
    if batch_generation_canceled(requests, &batch_outputs) {
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    let reply = describer_supported_reply(model);
    let mut results = Vec::with_capacity(requests.len());
    for (request, generation) in requests.iter_mut().zip(batch_outputs) {
        record_vision_generation_telemetry(model, request, &generation, &telemetry);
        let initial = generation.map_err(|error| map_text_generation_error(error, &request.cancel));
        let checked = crate::prompt_content_guard::generate_checked_with_initial(
            request,
            exclusions,
            job_id,
            review_pose,
            reply.as_ref(),
            None,
            Some(initial),
            |request| run_vision_text_generation(model, request, &telemetry, &mut cache_bound),
        );
        if request.cancel.is_cancelled()
            || matches!(
                &checked,
                Ok(out) if out.finish_reason == Some(FinishReason::Cancelled)
            )
        {
            return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
        }
        results.push(map_checked_generation_result(name, checked, |output| {
            output.text
        })?);
    }
    Ok(results)
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vision_condense_on_model(
    model: &dyn gen_core::core_llm::TextLlm,
    name: &str,
    job_id: &str,
    request: &mut gen_core::core_llm::TextLlmRequest,
    exclusions: &[sceneworks_core::options::prompt_content::PromptExclusion],
    source: &str,
    tally: &crate::block_draft::SharedDecodeTally,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
) -> WorkerResult<Result<CondenseReply, String>> {
    use gen_core::core_llm::FinishReason;
    let mut cache_bound = crate::mlx_decode_cache::DecodeCacheBound::mlx();
    let telemetry = VisionGenerationTelemetry {
        job_id,
        phase: "condense",
        decode_phase: crate::block_draft::DecodePhase::Condense,
        tally,
        block_draft,
    };
    let generation = crate::prompt_content_guard::generate_checked_with_source(
        request,
        exclusions,
        job_id,
        false,
        None,
        Some(source),
        |request| run_vision_text_generation(model, request, &telemetry, &mut cache_bound),
    );
    map_checked_generation_result(name, generation, |output| CondenseReply {
        generated_tokens: output.usage.generated_tokens as usize,
        cut_off: output.finish_reason == Some(FinishReason::Length),
        text: output.text,
    })
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vision_condense_batch_on_model(
    model: &dyn gen_core::core_llm::TextLlm,
    name: &str,
    job_id: &str,
    requests: &mut [gen_core::core_llm::TextLlmRequest],
    items: &[CondenseBatchInput],
    tally: &crate::block_draft::SharedDecodeTally,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
) -> WorkerResult<Vec<Result<CondenseReply, String>>> {
    use gen_core::core_llm::{FinishReason, StreamEvent};
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    let mut cache_bound = crate::mlx_decode_cache::DecodeCacheBound::mlx();
    let telemetry = VisionGenerationTelemetry {
        job_id,
        phase: "condense",
        decode_phase: crate::block_draft::DecodePhase::Condense,
        tally,
        block_draft,
    };
    let batch_outputs =
        crate::load_progress::generate_text_batch(model, requests, &mut |_, event| {
            if matches!(event, StreamEvent::Token { .. }) {
                cache_bound.note_event();
            }
        });
    if batch_outputs.len() != requests.len() {
        return Err(WorkerError::Engine(format!(
            "{name} batch condense returned {} result(s) for {} request(s).",
            batch_outputs.len(),
            requests.len()
        )));
    }
    if batch_generation_canceled(requests, &batch_outputs) {
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    let mut results = Vec::with_capacity(requests.len());
    for ((request, item), generation) in requests.iter_mut().zip(items).zip(batch_outputs) {
        record_vision_generation_telemetry(model, request, &generation, &telemetry);
        let initial = generation.map_err(|error| map_text_generation_error(error, &request.cancel));
        let checked = crate::prompt_content_guard::generate_checked_with_initial(
            request,
            &item.exclusions,
            job_id,
            false,
            None,
            Some(&item.source),
            Some(initial),
            |request| run_vision_text_generation(model, request, &telemetry, &mut cache_bound),
        );
        if request.cancel.is_cancelled()
            || matches!(
                &checked,
                Ok(out) if out.finish_reason == Some(FinishReason::Cancelled)
            )
        {
            return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
        }
        results.push(map_checked_generation_result(name, checked, |output| {
            CondenseReply {
                generated_tokens: output.usage.generated_tokens as usize,
                cut_off: output.finish_reason == Some(FinishReason::Length),
                text: output.text,
            }
        })?);
    }
    Ok(results)
}

#[cfg(native_lane)]
impl VisionCaptionerDescriber {
    fn describe_inner(
        &self,
        image: image::DynamicImage,
        prompt: &DescribePrompt,
        budget_override: Option<gen_core::core_llm::gemma4::ImageSoftTokenBudget>,
        cancel: CancelFlag,
    ) -> DescribeFuture {
        let (mut spec, requirements) = self.load_key();
        spec.cancel = Some(cancel.clone());
        let system = prompt.system();
        let user = prompt.user();
        let exclusions = prompt.exclusions.clone();
        let review_pose = prompt.reviews_pose();
        let review_mode = prompt.review_mode;
        let job_id = self.job_id.clone();
        let kv_compression = self
            .kv_compression
            .unwrap_or_else(crate::llm_kv_cache::worker_default_policy);
        let name = self.model.display_name();
        let describe_model = self.model;
        let allow_block_draft = self.allow_block_draft;
        let block_draft = self.block_draft.clone().filter(|_| allow_block_draft);
        let tally = self.decode.clone();
        Box::pin(crate::refine_model_cache::with_cached_refiner(
            spec,
            requirements,
            format!("{name} load failed"),
            move |model| -> WorkerResult<Result<String, String>> {
                let image = match crate::prompt_refine_jobs::vision_image_ref(image) {
                    Ok(image) => image,
                    Err(error) => {
                        return Ok(Err(format!("The image could not be prepared: {error}")))
                    }
                };
                let mut request = describe_request_for_model_with_draft(
                    describe_model,
                    block_draft.as_ref(),
                    allow_block_draft,
                    system,
                    user,
                    image,
                    &model.descriptor().capabilities,
                    review_mode,
                    cancel,
                    kv_compression,
                );
                if let Some(budget) = budget_override {
                    request.image_soft_token_budget = Some(budget);
                }
                run_vision_describe_on_model(
                    model,
                    &name,
                    &job_id,
                    &mut request,
                    &exclusions,
                    review_pose,
                    &tally,
                    block_draft.as_ref(),
                )
            },
        ))
    }

    /// Describe one image with an explicit Gemma 4 soft-token budget override on the already-loaded
    /// resident model (SW-F397 AT2 5-image budget subset). Reuses [`Self::load_key`] so no model
    /// reload occurs.
    #[cfg(test)]
    pub(crate) fn describe_with_soft_token_budget(
        &self,
        image: image::DynamicImage,
        prompt: &DescribePrompt,
        budget: gen_core::core_llm::gemma4::ImageSoftTokenBudget,
        cancel: CancelFlag,
    ) -> DescribeFuture {
        self.describe_inner(image, prompt, Some(budget), cancel)
    }
}

#[cfg(native_lane)]
impl BatchDescriber for VisionCaptionerDescriber {
    fn batch_chunk_size(&self) -> usize {
        self.batch_chunk_size.max(1)
    }

    fn describe(
        &self,
        image: image::DynamicImage,
        prompt: &DescribePrompt,
        cancel: CancelFlag,
    ) -> DescribeFuture {
        self.describe_inner(image, prompt, None, cancel)
    }

    fn describe_batch(
        &self,
        images: Vec<image::DynamicImage>,
        prompt: &DescribePrompt,
        cancel: CancelFlag,
    ) -> DescribeBatchFuture {
        if images.is_empty() {
            return Box::pin(async { Ok(Vec::new()) });
        }
        let (mut spec, requirements) = self.load_key();
        spec.cancel = Some(cancel.clone());
        let system = prompt.system();
        let user = prompt.user();
        let exclusions = prompt.exclusions.clone();
        let review_pose = prompt.reviews_pose();
        let review_mode = prompt.review_mode;
        let job_id = self.job_id.clone();
        let kv_compression = self
            .kv_compression
            .unwrap_or_else(crate::llm_kv_cache::worker_default_policy);
        let name = self.model.display_name();
        let describe_model = self.model;
        let allow_block_draft = self.allow_block_draft;
        let block_draft = self.block_draft.clone().filter(|_| allow_block_draft);
        let tally = self.decode.clone();
        Box::pin(crate::refine_model_cache::with_cached_refiner(
            spec,
            requirements,
            format!("{name} load failed"),
            move |model| -> WorkerResult<Vec<Result<String, String>>> {
                let capabilities = &model.descriptor().capabilities;
                let mut outcomes: Vec<Option<Result<String, String>>> = vec![None; images.len()];
                let mut request_slots = Vec::with_capacity(images.len());
                let mut requests = Vec::with_capacity(images.len());
                for (slot, image) in images.into_iter().enumerate() {
                    match crate::prompt_refine_jobs::vision_image_ref(image) {
                        Ok(image_ref) => {
                            request_slots.push(slot);
                            requests.push(describe_request_for_model_with_draft(
                                describe_model,
                                block_draft.as_ref(),
                                allow_block_draft,
                                system.clone(),
                                user.clone(),
                                image_ref,
                                capabilities,
                                review_mode,
                                cancel.clone(),
                                kv_compression,
                            ));
                        }
                        Err(error) => {
                            outcomes[slot] =
                                Some(Err(format!("The image could not be prepared: {error}")));
                        }
                    }
                }
                if !requests.is_empty() {
                    let generated = run_vision_describe_batch_on_model(
                        model,
                        &name,
                        &job_id,
                        &mut requests,
                        &exclusions,
                        review_pose,
                        &tally,
                        block_draft.as_ref(),
                    )?;
                    for (slot, result) in request_slots.into_iter().zip(generated) {
                        outcomes[slot] = Some(result);
                    }
                }
                Ok(outcomes
                    .into_iter()
                    .map(|outcome| outcome.expect("every batch image slot resolved"))
                    .collect())
            },
        ))
    }

    fn parse_retries(&self) -> usize {
        VISION_CAPTIONER_PARSE_RETRIES
    }

    fn condenses(&self) -> bool {
        true
    }

    /// A tiered describer's decode record (SW-7204): one block per phase (describe, condense) with
    /// its proposer, block draft and per-pass counts. The others record none.
    fn decode_record(&self) -> Option<Value> {
        matches!(self.model, DescribeModel::Tiered(_)).then(|| {
            self.decode
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .record()
        })
    }

    /// A tiered describer's executed weights folder (SW-F394): the tier's own folder, the source
    /// its load names. The others record none.
    fn execution_identity(&self) -> Option<Value> {
        matches!(self.model, DescribeModel::Tiered(_))
            .then(|| json!({"weightsDir": self.weights_dir.to_string_lossy()}))
    }

    fn admitted_memory_plan(&self) -> Option<&crate::admission::AdmittedPlan> {
        self.admitted_plan.as_ref()
    }

    /// The text-only rewrite on the model the describe call left resident (same cache key, so no
    /// second load and no new memory admission): plain text, thinking disabled.
    fn condense(
        &self,
        system: String,
        user: String,
        source: String,
        cancel: CancelFlag,
        exclusions: Vec<sceneworks_core::options::prompt_content::PromptExclusion>,
    ) -> CondenseFuture {
        let (mut spec, requirements) = self.load_key();
        spec.cancel = Some(cancel.clone());
        let job_id = self.job_id.clone();
        let kv_compression = self
            .kv_compression
            .unwrap_or_else(crate::llm_kv_cache::worker_default_policy);
        let name = self.model.display_name();
        let product_speculative = self.model.speculative();
        let allow_block_draft = self.allow_block_draft;
        let block_draft = self.block_draft.clone().filter(|_| allow_block_draft);
        let tally = self.decode.clone();
        Box::pin(crate::refine_model_cache::with_cached_refiner(
            spec,
            requirements,
            format!("{name} load failed"),
            move |model| -> WorkerResult<Result<CondenseReply, String>> {
                let mut request = condense_request_with_draft(
                    product_speculative,
                    block_draft.as_ref(),
                    allow_block_draft,
                    system,
                    user,
                    cancel,
                    kv_compression,
                );
                run_vision_condense_on_model(
                    model,
                    &name,
                    &job_id,
                    &mut request,
                    &exclusions,
                    &source,
                    &tally,
                    block_draft.as_ref(),
                )
            },
        ))
    }

    fn condense_batch(
        &self,
        items: Vec<CondenseBatchInput>,
        cancel: CancelFlag,
    ) -> CondenseBatchFuture {
        if items.is_empty() {
            return Box::pin(async { Ok(Vec::new()) });
        }
        let (mut spec, requirements) = self.load_key();
        spec.cancel = Some(cancel.clone());
        let job_id = self.job_id.clone();
        let kv_compression = self
            .kv_compression
            .unwrap_or_else(crate::llm_kv_cache::worker_default_policy);
        let name = self.model.display_name();
        let product_speculative = self.model.speculative();
        let allow_block_draft = self.allow_block_draft;
        let block_draft = self.block_draft.clone().filter(|_| allow_block_draft);
        let tally = self.decode.clone();
        Box::pin(crate::refine_model_cache::with_cached_refiner(
            spec,
            requirements,
            format!("{name} load failed"),
            move |model| -> WorkerResult<Vec<Result<CondenseReply, String>>> {
                let mut requests: Vec<gen_core::core_llm::TextLlmRequest> = items
                    .iter()
                    .map(|item| {
                        condense_request_with_draft(
                            product_speculative,
                            block_draft.as_ref(),
                            allow_block_draft,
                            item.system.clone(),
                            item.user.clone(),
                            cancel.clone(),
                            kv_compression,
                        )
                    })
                    .collect();
                run_vision_condense_batch_on_model(
                    model,
                    &name,
                    &job_id,
                    &mut requests,
                    &items,
                    &tally,
                    block_draft.as_ref(),
                )
            },
        ))
    }
}

/// Loads the JoyCaption captioner: `crate::inference_runtime::load_captioner` in a job, a stub in a
/// test.
#[cfg(native_lane)]
pub(crate) type CaptionerLoader = Box<
    dyn FnOnce(&str, &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Captioner>> + Send,
>;

/// One image for the JoyCaption thread to describe, with where to send the reply.
#[cfg(native_lane)]
struct JoyCaptionCall {
    image: image::DynamicImage,
    prompt: String,
    cancel: CancelFlag,
    reply: tokio::sync::oneshot::Sender<WorkerResult<Result<String, String>>>,
}

/// The JoyCaption describer: the existing `training_caption` captioner (mlx-gen-joycaption on macOS,
/// candle-gen-joycaption off-Mac, loaded through the same `load_captioner` seam). A `Captioner` is
/// not `Send`, so one blocking thread owns it for the whole job: it loads the model on the first
/// image, describes every image the job sends it, and drops the model when the job drops this
/// describer.
#[cfg(native_lane)]
pub(crate) struct JoyCaptionDescriber {
    calls: std::sync::mpsc::Sender<JoyCaptionCall>,
    admitted_plan: Option<crate::admission::AdmittedPlan>,
}

/// Map an admitted LLM/VLM decoder-layer residency (`SW-7428` / `OPT-1`) onto a `gen_core`
/// [`OffloadPolicy`](gen_core::OffloadPolicy) for JoyCaption (`load_captioner`).
#[cfg(native_lane)]
pub(crate) fn joycaption_offload_policy(
    layer_residency: gen_core::core_llm::LayerResidency,
) -> gen_core::OffloadPolicy {
    match layer_residency {
        gen_core::core_llm::LayerResidency::Sequential => gen_core::OffloadPolicy::Sequential,
        gen_core::core_llm::LayerResidency::Resident => gen_core::OffloadPolicy::Resident,
    }
}

/// Build the JoyCaption `gen_core::LoadSpec` honoring the admitted decoder-layer residency
/// (`SW-7428` / `OPT-1`).
#[cfg(native_lane)]
pub(crate) fn joycaption_load_spec(
    weights_dir: PathBuf,
    layer_residency: gen_core::core_llm::LayerResidency,
) -> gen_core::LoadSpec {
    gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(weights_dir))
        .with_offload_policy(joycaption_offload_policy(layer_residency))
}

#[cfg(native_lane)]
impl JoyCaptionDescriber {
    #[cfg(test)]
    pub(crate) fn spawn(
        weights_dir: PathBuf,
        job_id: String,
        backend: String,
        load: CaptionerLoader,
    ) -> Self {
        Self::spawn_with_layer_residency(
            weights_dir,
            job_id,
            backend,
            gen_core::core_llm::LayerResidency::Resident,
            load,
        )
    }

    pub(crate) fn spawn_with_layer_residency(
        weights_dir: PathBuf,
        job_id: String,
        backend: String,
        layer_residency: gen_core::core_llm::LayerResidency,
        load: CaptionerLoader,
    ) -> Self {
        let (calls, receiver) = std::sync::mpsc::channel::<JoyCaptionCall>();
        // Detached: the thread ends when `calls` is dropped (the job finished with this describer).
        drop(crate::load_progress::spawn_blocking(move || {
            joycaption_thread(
                receiver,
                weights_dir,
                job_id,
                backend,
                layer_residency,
                load,
            )
        }));
        Self {
            calls,
            admitted_plan: None,
        }
    }

    pub(crate) fn with_admitted_plan(
        mut self,
        plan: Option<crate::admission::AdmittedPlan>,
    ) -> Self {
        self.admitted_plan = plan;
        self
    }
}

#[cfg(native_lane)]
fn joycaption_thread(
    calls: std::sync::mpsc::Receiver<JoyCaptionCall>,
    weights_dir: PathBuf,
    job_id: String,
    backend: String,
    layer_residency: gen_core::core_llm::LayerResidency,
    load: CaptionerLoader,
) {
    use gen_core::{CaptionOptions, CaptionRequest, CaptionSampling, Image, Progress};
    let backend = backend.to_uppercase();
    let mut load = Some(load);
    let mut captioner: Option<Box<dyn gen_core::Captioner>> = None;
    while let Ok(call) = calls.recv() {
        if let Some(loader) = load.take() {
            emit_event(
                "caption_pipeline_load_start",
                json!({ "jobId": job_id, "engine": JOYCAPTION_REPO }),
            );
            match loader(
                JOYCAPTION_REPO,
                &joycaption_load_spec(weights_dir.clone(), layer_residency),
            ) {
                Ok(model) => {
                    emit_event(
                        "caption_pipeline_load_complete",
                        json!({ "jobId": job_id, "engine": JOYCAPTION_REPO }),
                    );
                    captioner = Some(model);
                }
                Err(error) => {
                    // A model that cannot load fails the whole job; the thread ends with it.
                    let _ = call.reply.send(Err(crate::generation_error(
                        &format!("JoyCaption {backend} load failed"),
                        error,
                    )));
                    return;
                }
            }
        }
        let Some(model) = captioner.as_ref() else {
            return;
        };
        let rgb = call.image.to_rgb8();
        let request = CaptionRequest {
            image: Image {
                width: rgb.width(),
                height: rgb.height(),
                pixels: rgb.into_raw(),
            },
            // The gen-core contract: `custom_prompt` is the source of `prompt`.
            options: CaptionOptions {
                custom_prompt: call.prompt.clone(),
                ..CaptionOptions::default()
            },
            prompt: call.prompt,
            // The training caption job's sampling defaults, with the providers' full reply budget.
            sampling: CaptionSampling {
                temperature: 0.6,
                top_p: 0.9,
                max_new_tokens: JOYCAPTION_MAX_NEW_TOKENS,
                ..CaptionSampling::default()
            },
            cancel: call.cancel,
            ..Default::default()
        };
        // sc-24029: bound MLX's process-global freed-buffer cache across the decode.
        let mut cache_bound = crate::mlx_decode_cache::DecodeCacheBound::mlx();
        let mut on_progress = |_: Progress| {
            cache_bound.note_event();
        };
        let reply = match model.caption(&request, &mut on_progress) {
            Ok(output) => Ok(output.text),
            Err(gen_core::Error::Canceled) => Err("JoyCaption generation canceled.".to_owned()),
            Err(error) => Err(format!("JoyCaption {backend} generation failed: {error}")),
        };
        drop(cache_bound);
        // The job may have stopped waiting (canceled); nothing to do then.
        let _ = call.reply.send(Ok(reply));
    }
}

#[cfg(native_lane)]
impl BatchDescriber for JoyCaptionDescriber {
    fn describe(
        &self,
        image: image::DynamicImage,
        prompt: &DescribePrompt,
        cancel: CancelFlag,
    ) -> DescribeFuture {
        let (reply, answer) = tokio::sync::oneshot::channel();
        let sent = self.calls.send(JoyCaptionCall {
            image,
            prompt: prompt.single_turn(),
            cancel,
            reply,
        });
        Box::pin(async move {
            let stopped =
                || WorkerError::Engine("The JoyCaption describer stopped unexpectedly.".to_owned());
            sent.map_err(|_| stopped())?;
            answer.await.map_err(|_| stopped())?
        })
    }

    fn parse(&self, raw: &str) -> Result<DescribedFields, String> {
        parse_lenient_described_fields(raw)
    }

    fn parse_retries(&self) -> usize {
        JOYCAPTION_PARSE_RETRIES
    }

    fn admitted_memory_plan(&self) -> Option<&crate::admission::AdmittedPlan> {
        self.admitted_plan.as_ref()
    }
}

/// One dataset image to describe, as the API queued it.
#[cfg(native_lane)]
#[derive(Clone, Debug)]
struct DescribeItem {
    item_id: String,
    image_path: PathBuf,
    /// The image's path relative to the dataset root (echoed so the UI can show a thumbnail).
    relative_path: String,
    asset_id: Option<String>,
    /// A condense-only job's row as the dialog holds it: the seven fields (the user may have
    /// edited them) and the image's pixel size. The image itself is never opened.
    given: Option<GivenRow>,
}

/// A condense-only or measure-only row as the dialog holds it.
#[cfg(native_lane)]
#[derive(Clone, Debug)]
struct GivenRow {
    /// The seven fields (the user may have edited them) and the row's cut-off notice, kept.
    fields: DescribedFields,
    size: Option<(u32, u32)>,
    /// Measure-only: the user's edited condensed prompt to re-count.
    edited_text: Option<String>,
}

/// What a job does with its items.
#[cfg(native_lane)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunMode {
    /// Describe each image (and condense it when the job has a target).
    Describe,
    /// Condense the given rows only: no image is opened and nothing is described.
    CondenseOnly,
    /// Re-count the given rows' edited condensed prompts: nothing is generated and no model loads.
    MeasureOnly,
}

/// One item of the job result, in dataset order.
#[cfg(native_lane)]
#[derive(Clone, Debug)]
struct DescribedItem {
    item: DescribeItem,
    size: Option<(u32, u32)>,
    outcome: Result<DescribedFields, String>,
    /// The "Fit to" condensed prompt; absent without a target (the item's shape is then exactly
    /// what it was before the step existed).
    condensed: Option<Condensed>,
}

#[cfg(native_lane)]
impl DescribedItem {
    fn to_json(&self) -> Value {
        let mut object = JsonObject::new();
        object.insert("itemId".to_owned(), json!(self.item.item_id));
        object.insert("imagePath".to_owned(), json!(self.item.relative_path));
        object.insert("assetId".to_owned(), json!(self.item.asset_id));
        object.insert("width".to_owned(), json!(self.size.map(|size| size.0)));
        object.insert("height".to_owned(), json!(self.size.map(|size| size.1)));
        let empty = DescribedFields::default();
        let fields = self.outcome.as_ref().unwrap_or(&empty);
        for (name, text) in DESCRIBE_FIELDS.iter().zip(&fields.fields) {
            object.insert((*name).to_owned(), json!(text));
        }
        object.insert("notice".to_owned(), json!(fields.notice));
        if let Some(condensed) = &self.condensed {
            object.insert("condensed".to_owned(), condensed.to_json());
        }
        object.insert("failed".to_owned(), json!(self.outcome.is_err()));
        object.insert(
            "error".to_owned(),
            json!(self
                .outcome
                .as_ref()
                .err()
                .map(|error| bounded_error(error))),
        );
        Value::Object(object)
    }
}

#[cfg(native_lane)]
pub(crate) fn bounded_error(error: &str) -> String {
    bounded_text(error, MAX_ITEM_ERROR_CHARS)
}

/// `text` cut to at most `max` characters, with an ellipsis marking a cut.
#[cfg(native_lane)]
pub(crate) fn bounded_text(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let mut cut: String = text.chars().take(max).collect();
    cut.push('…');
    cut
}

/// The item object appended to the job's per-item results: `item`'s JSON, or, if that would exceed
/// the store's per-item limit (not reachable with the field caps; kept so the append can never be
/// refused for size), a flagged item that keeps the id and size but no text.
#[cfg(native_lane)]
fn stored_item_json(item: &DescribedItem) -> Value {
    let value = item.to_json();
    if value.to_string().len() <= sceneworks_core::jobs_store::MAX_JOB_RESULT_ITEM_BYTES {
        return value;
    }
    DescribedItem {
        item: DescribeItem {
            relative_path: String::new(),
            ..item.item.clone()
        },
        size: item.size,
        outcome: Err("The description was too large to store.".to_owned()),
        condensed: None,
    }
    .to_json()
}

/// Append one finished image to the job's per-item results, as the worker that owns the job. A 409
/// (the job was canceled, swept or reclaimed) propagates like a rejected progress post.
#[cfg(native_lane)]
///
/// `provisional` marks a checkpoint the job will replace at the same position (an image stored
/// before its condensing step): a reader re-reads that position until it is final. A final item
/// carries no `provisional` key.
async fn append_result_item(
    api: &ApiClient,
    job_id: &str,
    position: usize,
    item: &DescribedItem,
    provisional: bool,
) -> WorkerResult<()> {
    let mut stored = stored_item_json(item);
    if provisional {
        stored["provisional"] = json!(true);
    }
    let _: Value = api
        .post_json(
            &format!("/api/v1/jobs/{job_id}/result-items"),
            &json!({
                "workerId": api.worker_id,
                "items": [{ "position": position, "item": stored }],
            }),
        )
        .await?;
    Ok(())
}

/// The validated job request.
#[cfg(native_lane)]
struct BatchDescribeRequest {
    model: DescribeModel,
    /// The model tier described with: `Some` for a describer with tiers only.
    tier: Option<&'static str>,
    prompt: DescribePrompt,
    default_prompt: bool,
    dataset_id: String,
    dataset_version: Value,
    items: Vec<DescribeItem>,
    /// The "Fit to" target, when the job has one.
    fit: Option<FitTarget>,
    mode: RunMode,
}

/// A condense-only or measure-only item's given row: a `fields` object of the seven text fields (a
/// missing one is empty; an unknown name, a non-string, an over-long value, an over-long row or a
/// row with every field empty is refused), its cut-off `notice`, its `width` and `height`, and for
/// measure-only its `condensedText`.
#[cfg(native_lane)]
fn given_row(
    item: &crate::analysis_jobs_common::DatasetItem<'_>,
    mode: RunMode,
) -> WorkerResult<GivenRow> {
    let invalid = |detail: String| {
        WorkerError::InvalidPayload(format!(
            "Dataset batch describe item {} {detail}",
            item.item_id
        ))
    };
    let object = item
        .object
        .get("fields")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("has no fields to condense.".to_owned()))?;
    if let Some(unknown) = object
        .keys()
        .find(|key| !DESCRIBE_FIELDS.contains(&key.as_str()))
    {
        return Err(invalid(format!("has an unknown field {unknown:?}.")));
    }
    let mut fields: [String; DESCRIBE_FIELDS.len()] = Default::default();
    for (slot, name) in fields.iter_mut().zip(DESCRIBE_FIELDS) {
        *slot = match object.get(name) {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(text)) if text.chars().count() <= MAX_DESCRIBE_FIELD_CHARS => {
                text.trim().to_owned()
            }
            Some(_) => {
                return Err(invalid(format!(
                    "field {name:?} must be text of at most {MAX_DESCRIBE_FIELD_CHARS} characters."
                )))
            }
        };
    }
    let total: usize = fields.iter().map(|field| field.chars().count()).sum();
    if total > sceneworks_core::dataset_batch_describe::MAX_CONDENSE_ROW_CHARS {
        return Err(invalid(format!(
            "has {total} characters across its fields, more than {}.",
            sceneworks_core::dataset_batch_describe::MAX_CONDENSE_ROW_CHARS
        )));
    }
    if fields.iter().all(String::is_empty) {
        return Err(invalid("has no text in any field to condense.".to_owned()));
    }
    let dimension = |key: &str| {
        item.object
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| *value > 0)
    };
    let text = |key: &str| {
        crate::payload::trimmed_string(item.object.get(key))
            .map(|text| bounded_text(text, MAX_DESCRIBE_FIELD_CHARS))
    };
    let edited_text = match mode {
        RunMode::MeasureOnly => Some(
            text("condensedText")
                .ok_or_else(|| invalid("has no condensed prompt to measure.".to_owned()))?,
        ),
        _ => None,
    };
    Ok(GivenRow {
        fields: DescribedFields {
            fields,
            notice: text("notice").map(|notice| bounded_error(&notice)),
        },
        size: dimension("width").zip(dimension("height")),
        edited_text,
    })
}

#[cfg(native_lane)]
fn parse_batch_describe_request(
    settings: &Settings,
    payload: &JsonObject,
) -> WorkerResult<BatchDescribeRequest> {
    let model = DescribeModel::from_payload(payload.get("model").and_then(Value::as_str))?;
    // The tier travels as `variant`, the request vocabulary the model-source seam already reads
    // (`requested_runtime_variant`), so the source a job is admitted against is the tier it loads.
    // A non-string value is refused, never read as "no tier": that would run the default size.
    let requested_tier = match payload.get("variant") {
        None | Some(Value::Null) => None,
        Some(Value::String(tier)) => Some(tier.as_str()),
        Some(other) => {
            return Err(WorkerError::InvalidPayload(format!(
                "Dataset batch describe variant (the model tier) must be a string, got {other}."
            )))
        }
    };
    let tier = sceneworks_core::dataset_batch_describe::resolve_describe_tier(
        Some(model.repo()),
        requested_tier,
    )
    .map_err(WorkerError::InvalidPayload)?;
    let limit =
        sceneworks_core::dataset_batch_describe::max_describe_prompt_chars(Some(model.repo()));
    let instruction = match payload.get("prompt") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) if text.trim().chars().count() > limit => {
            return Err(WorkerError::InvalidPayload(format!(
                "Dataset batch describe prompt is longer than {limit} characters for this model."
            )))
        }
        Some(Value::String(text)) => Some(text.as_str()),
        Some(other) => {
            return Err(WorkerError::InvalidPayload(format!(
                "Dataset batch describe prompt must be a string, got {other}."
            )))
        }
    };
    let (prompt, default_prompt) = DescribePrompt::for_instruction(model, instruction);
    let exclusions: Vec<sceneworks_core::options::prompt_content::PromptExclusion> =
        serde_json::from_value(
            payload
                .get("promptExclusions")
                .cloned()
                .unwrap_or_else(|| json!([])),
        )
        .map_err(|error| {
            WorkerError::InvalidPayload(format!("Invalid prompt exclusions: {error}"))
        })?;
    let mut prompt = prompt.with_exclusions(&exclusions);
    prompt.review_mode = payload
        .get("reviewMode")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| WorkerError::InvalidPayload(format!("Invalid review mode: {error}")))?
        .unwrap_or_default();
    prompt.review_mode = prompt
        .review_mode
        .validate_for_model(model.repo())
        .map_err(WorkerError::InvalidPayload)?;
    let fit = condense::parse_fit_target(payload)?;
    let flag = |key: &str| payload.get(key).and_then(Value::as_bool) == Some(true);
    let mode = match (flag("condenseOnly"), flag("measureOnly")) {
        (false, false) => RunMode::Describe,
        (true, false) => RunMode::CondenseOnly,
        (false, true) => RunMode::MeasureOnly,
        (true, true) => {
            return Err(WorkerError::InvalidPayload(
                "Dataset batch describe is condenseOnly or measureOnly, not both.".to_owned(),
            ))
        }
    };
    let condenses =
        sceneworks_core::dataset_batch_describe::describer_condenses(Some(model.repo()));
    if mode != RunMode::Describe && (fit.is_none() || !condenses) {
        return Err(WorkerError::InvalidPayload(
            "Dataset batch describe condenseOnly and measureOnly need a fitTo target and a \
             describer that condenses."
                .to_owned(),
        ));
    }
    let items = parse_dataset_items(
        settings,
        payload,
        "Batch describe",
        DatasetItemPolicy::Strict,
        |item| {
            Ok(DescribeItem {
                item_id: item.item_id.to_owned(),
                image_path: item.image_path()?,
                relative_path: item
                    .object
                    .get("relativePath")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                asset_id: crate::payload::trimmed_string(item.object.get("assetId"))
                    .map(str::to_owned),
                given: if mode == RunMode::Describe {
                    None
                } else {
                    Some(given_row(&item, mode)?)
                },
            })
        },
    )?;
    if items.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Dataset batch describe job has no images to describe.".to_owned(),
        ));
    }
    Ok(BatchDescribeRequest {
        model,
        tier,
        prompt,
        default_prompt,
        dataset_id: required_payload_string(payload, "datasetId")?.to_owned(),
        dataset_version: payload
            .get("datasetVersion")
            .cloned()
            .unwrap_or(Value::Null),
        items,
        fit,
        mode,
    })
}

/// The job result: the request echo plus counts. The items themselves are the job's per-item
/// results (`/result-items`), never this object, so every post that carries it stays small.
#[cfg(native_lane)]
fn batch_describe_result(
    request: &BatchDescribeRequest,
    described: &[DescribedItem],
    canceled: bool,
) -> JsonObject {
    let failed = described
        .iter()
        .filter(|item| item.outcome.is_err())
        .count();
    let mut result = JsonObject::new();
    result.insert("model".to_owned(), json!(request.model.repo()));
    result.insert("reviewMode".to_owned(), json!(request.prompt.review_mode));
    if let Some(tier) = request.tier {
        result.insert("variant".to_owned(), json!(tier));
    }
    result.insert("datasetId".to_owned(), json!(request.dataset_id));
    result.insert("datasetVersion".to_owned(), request.dataset_version.clone());
    result.insert("prompt".to_owned(), json!(request.prompt.instruction));
    result.insert(
        "promptSource".to_owned(),
        json!(if request.default_prompt {
            "default"
        } else {
            "custom"
        }),
    );
    result.insert("itemCount".to_owned(), json!(request.items.len()));
    result.insert("processedCount".to_owned(), json!(described.len()));
    result.insert("describedCount".to_owned(), json!(described.len() - failed));
    result.insert("failedCount".to_owned(), json!(failed));
    result.insert("canceled".to_owned(), json!(canceled));
    result.insert(
        "fitTo".to_owned(),
        json!(request.fit.as_ref().map(|fit| fit.model_id.as_str())),
    );
    result.insert(
        "condenseOnly".to_owned(),
        json!(request.mode == RunMode::CondenseOnly),
    );
    result.insert(
        "measureOnly".to_owned(),
        json!(request.mode == RunMode::MeasureOnly),
    );
    result
}

/// `result` with the describer's `decode` block (SW-7204), `executionIdentity` (SW-F394), and
/// canonical `memoryStrategy` stamp (SW-7421), when it records them.
#[cfg(native_lane)]
fn with_decode_record(mut result: JsonObject, describer: &dyn BatchDescriber) -> JsonObject {
    if let Some(decode) = describer.decode_record() {
        result.insert("decode".to_owned(), decode);
    }
    if let Some(identity) = describer.execution_identity() {
        result.insert("executionIdentity".to_owned(), identity);
    }
    if let Some(admitted) = describer.admitted_memory_plan() {
        sceneworks_core::admission::stamp_memory_decision(&mut result, admitted);
    }
    result
}

/// Progress before image `index` (0-based) of `total` starts: 0.08 at the first image, 0.96 once
/// every image is done.
#[cfg(native_lane)]
pub(crate) fn image_progress(done: usize, total: usize) -> f64 {
    0.08 + 0.88 * (done as f64 / total.max(1) as f64)
}

#[cfg(native_lane)]
pub(crate) async fn run_dataset_batch_describe_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    let mut request = parse_batch_describe_request(settings, &job.payload)?;
    let condenses =
        sceneworks_core::dataset_batch_describe::describer_condenses(Some(request.model.repo()));
    if let Some(fit) = request.fit.as_mut().filter(|_| condenses) {
        match condense::exact_token_counter(settings, fit) {
            Ok(counter) => fit.counter = Some(counter),
            Err(reason) => fit.estimate_reason = Some(reason),
        }
    }
    if request.mode == RunMode::MeasureOnly {
        // Counting needs only the target's tokenizer: no describer is resolved or loaded.
        return run_batch_describe(api, settings, job, request, &NoDescriber).await;
    }
    let describer: Box<dyn BatchDescriber> = match request.model {
        DescribeModel::VisionCaptioner => {
            let admitted = admit_non_refusing_llm_vlm_job(
                settings,
                &job.job_type,
                &job.payload,
                "vision_caption_qwen3vl_8b",
                "vision_captioner_load",
                true,
            )
            .await;
            if let Some(warning) = admitted.warning.as_ref() {
                crate::progress::report_memory_warning(api, settings, &job.id, warning).await;
            }
            Box::new(
                VisionCaptionerDescriber::new(
                    DescribeModel::VisionCaptioner,
                    resolve_app_managed_model_dir(
                        settings,
                        VISION_CAPTIONER_REPO,
                        "Vision Captioner model path",
                    )?,
                    job.id.clone(),
                )
                .with_composition(&admitted.composition)
                .with_admitted_plan(Some(admitted.plan)),
            )
        }
        DescribeModel::Tiered(tiered) => {
            // Both refusals come before any image: the tier must be installed and fit here.
            let tier = request.tier.unwrap_or(tiered.default_tier);
            let weights_dir = tiered_describer_weights_dir(settings, tiered, tier)?;
            // SW-7204: the installed block draft rides the load where `auto` prefers it; under
            // SW-7421 (E6, E11), SW-7430 (OPT-3), and SW-7432 (OPT-5), the optimized composition
            // drops the optional block draft, shadow LM head, and batched speculation (`B = 1`)
            // and enables sequential layer residency (`OPT-1`) when the live budget covers only
            // the minimum.
            let block_draft = crate::block_draft::installed_block_draft(
                &settings.data_dir,
                tiered.model_id,
                Some(tier),
            );
            let (mut spec, requirements) =
                vision_describer_load(&weights_dir, block_draft.as_ref());
            let admitted = tiered_describer_memory_admission_plan(
                settings,
                &job.job_type,
                &job.payload,
                tiered,
                tier,
                &mut spec,
                &requirements,
            )
            .await?;
            if let Some(warning) = admitted.warning.as_ref() {
                crate::progress::report_memory_warning(api, settings, &job.id, warning).await;
            }
            let effective_block_draft =
                block_draft.filter(|_| admitted.composition.allow_block_draft);
            Box::new(
                VisionCaptionerDescriber::new(request.model, weights_dir, job.id.clone())
                    .with_block_draft(effective_block_draft)
                    .with_composition(&admitted.composition)
                    .with_admitted_plan(Some(admitted.plan))
                    .with_tensor_parallel(spec.tensor_parallel),
            )
        }
        DescribeModel::Loop => {
            let (weights_dir, admitted) = crate::loop_utility::weights_dir_with_admission(
                settings,
                &job.job_type,
                &job.payload,
            )
            .await?;
            if let Some(warning) = admitted.warning.as_ref() {
                crate::progress::report_memory_warning(api, settings, &job.id, warning).await;
            }
            let mtp_head_source = admitted
                .composition
                .allow_mtp_head
                .then(|| {
                    crate::loop_utility::installed_mtp_head(&settings.data_dir, &job.payload)
                        .map(|dir| dir.to_string_lossy().into_owned())
                })
                .flatten();
            Box::new(
                VisionCaptionerDescriber::new(DescribeModel::Loop, weights_dir, job.id.clone())
                    .with_mtp_head_source(mtp_head_source)
                    .with_composition(&admitted.composition)
                    .with_admitted_plan(Some(admitted.plan)),
            )
        }
        DescribeModel::JoyCaption => {
            let admitted = admit_non_refusing_llm_vlm_job(
                settings,
                &job.job_type,
                &job.payload,
                "joycaption_beta_one",
                "joycaption_load",
                true,
            )
            .await;
            if let Some(warning) = admitted.warning.as_ref() {
                crate::progress::report_memory_warning(api, settings, &job.id, warning).await;
            }
            Box::new(
                JoyCaptionDescriber::spawn_with_layer_residency(
                    resolve_app_managed_model_dir(
                        settings,
                        JOYCAPTION_REPO,
                        "JoyCaption model path",
                    )?,
                    job.id.clone(),
                    backend_label(&settings.gpu_id).to_owned(),
                    admitted.composition.layer_residency,
                    Box::new(crate::inference_runtime::load_captioner),
                )
                .with_admitted_plan(Some(admitted.plan)),
            )
        }
    };
    run_batch_describe(api, settings, job, request, describer.as_ref()).await
}

/// The describer of a measure-only job, which never describes or generates.
#[cfg(native_lane)]
struct NoDescriber;

#[cfg(native_lane)]
impl BatchDescriber for NoDescriber {
    fn describe(
        &self,
        _: image::DynamicImage,
        _: &DescribePrompt,
        _: CancelFlag,
    ) -> DescribeFuture {
        Box::pin(async { Ok(Err("A measure-only job describes nothing.".to_owned())) })
    }
}

/// Apply the final exclusion-leak backstop to a condensed prompt (shared by single-item and
/// batched condense paths).
#[cfg(native_lane)]
fn sanitize_condensed(
    mut condensed: Condensed,
    exclusions: &[sceneworks_core::options::prompt_content::PromptExclusion],
) -> Condensed {
    if !crate::prompt_content_guard::known_leaks(&condensed.text, exclusions).is_empty() {
        // Preserve the already checked fields as the existing failure fallback.
        condensed.text.clear();
        condensed.tokens = None;
        condensed.characters = 0;
        condensed.mentions = 0;
        condensed.over = false;
        condensed.failed = true;
        condensed.notice = Some(
            "The condensed prompt included excluded content; use the description fields instead."
                .to_owned(),
        );
    }
    condensed
}

/// The job loop, describer injected so a test drives the real progress/cancel/result path with a
/// stub describer and no model.
#[cfg(native_lane)]
async fn run_batch_describe(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: BatchDescribeRequest,
    describer: &dyn BatchDescriber,
) -> WorkerResult<()> {
    let backend = backend_label(&settings.gpu_id);
    let total = request.items.len();
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        progress_payload_for_backend(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.04,
            "Preparing dataset batch describe.",
            None,
            backend,
        ),
    )
    .await?;

    let mut described: Vec<DescribedItem> = Vec::with_capacity(total);
    let mut canceled = false;
    let chunk_size = if request.mode == RunMode::MeasureOnly {
        1
    } else {
        describer.batch_chunk_size().max(1)
    };
    let condensing = request.fit.as_ref().filter(|_| describer.condenses());
    let verb = match request.mode {
        RunMode::Describe => "Describing",
        RunMode::CondenseOnly => "Condensing",
        RunMode::MeasureOnly => "Measuring",
    };
    let finished = match request.mode {
        RunMode::Describe => "Described",
        RunMode::CondenseOnly => "Condensed",
        RunMode::MeasureOnly => "Measured",
    };

    if chunk_size > 1 && total > 1 {
        for chunk in request.items.chunks(chunk_size) {
            let chunk_start = described.len();
            let chunk_end = chunk_start + chunk.len();
            if cancel_requested_peek(api, &job.id).await {
                canceled = true;
                break;
            }
            let message = if chunk.len() == 1 {
                format!("{verb} image {} of {total}.", chunk_start + 1)
            } else {
                format!("{verb} images {}–{chunk_end} of {total}.", chunk_start + 1)
            };
            update_job(
                api,
                &job.id,
                progress_payload_for_backend(
                    JobStatus::Running,
                    ProgressStage::Running,
                    image_progress(chunk_start, total),
                    &message,
                    None,
                    backend,
                ),
            )
            .await?;

            let mut chunk_outcomes: Vec<DescribedItem> = if request.mode == RunMode::CondenseOnly {
                chunk
                    .iter()
                    .map(|item| {
                        let given = item
                            .given
                            .as_ref()
                            .expect("condense-only items carry given rows");
                        DescribedItem {
                            item: item.clone(),
                            size: given.size,
                            outcome: Ok(given.fields.clone()),
                            condensed: None,
                        }
                    })
                    .collect()
            } else {
                let Some(outcomes) = describe_chunk(
                    api,
                    settings,
                    job,
                    &request,
                    describer,
                    chunk,
                    (chunk_start, total),
                )
                .await?
                else {
                    canceled = true;
                    break;
                };
                outcomes
            };

            if let Some(fit) = condensing {
                let ok_indices: Vec<usize> = chunk_outcomes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, item)| item.outcome.is_ok().then_some(i))
                    .collect();
                if !ok_indices.is_empty() {
                    if request.mode == RunMode::Describe {
                        // Store every described image provisionally before condensing so a model
                        // failure while condensing cannot lose images just described.
                        for (offset, outcome) in chunk_outcomes.iter().enumerate() {
                            append_result_item(
                                api,
                                &job.id,
                                chunk_start + offset,
                                outcome,
                                outcome.outcome.is_ok(),
                            )
                            .await?;
                        }
                        let condense_msg = if chunk.len() == 1 {
                            format!(
                                "Condensing image {} of {total} for {}.",
                                chunk_start + 1,
                                fit.name
                            )
                        } else {
                            format!(
                                "Condensing images {}–{chunk_end} of {total} for {}.",
                                chunk_start + 1,
                                fit.name
                            )
                        };
                        update_job(
                            api,
                            &job.id,
                            progress_payload_for_backend(
                                JobStatus::Running,
                                ProgressStage::Running,
                                image_progress(chunk_start, total),
                                &condense_msg,
                                None,
                                backend,
                            ),
                        )
                        .await?;
                    }
                    let fields_refs: Vec<&[String; DESCRIBE_FIELDS.len()]> = ok_indices
                        .iter()
                        .map(|&i| {
                            &chunk_outcomes[i]
                                .outcome
                                .as_ref()
                                .expect("ok index holds fields")
                                .fields
                        })
                        .collect();
                    match condense_fields_batch(
                        api,
                        settings,
                        job,
                        describer,
                        fit,
                        &fields_refs,
                        &request.prompt.exclusions,
                        (chunk_start, chunk_end, total),
                    )
                    .await?
                    {
                        Some(condensed_list) => {
                            for (i, condensed) in ok_indices.into_iter().zip(condensed_list) {
                                chunk_outcomes[i].condensed =
                                    Some(sanitize_condensed(condensed, &request.prompt.exclusions));
                            }
                        }
                        None => {
                            if request.mode == RunMode::Describe {
                                described.extend(chunk_outcomes);
                            }
                            canceled = true;
                            break;
                        }
                    }
                }
            }

            // Store each final item in exact dataset order before updating processedCount.
            for outcome in chunk_outcomes {
                append_result_item(api, &job.id, described.len(), &outcome, false).await?;
                described.push(outcome);
            }
            let done = described.len();
            update_job(
                api,
                &job.id,
                progress_payload_for_backend(
                    JobStatus::Running,
                    ProgressStage::Running,
                    image_progress(done, total),
                    &format!("{finished} {done} of {total} images."),
                    Some(with_decode_record(
                        batch_describe_result(&request, &described, false),
                        describer,
                    )),
                    backend,
                ),
            )
            .await?;
        }
    } else {
        for (index, item) in request.items.iter().enumerate() {
            // Honour a cancel between images promptly, not only on the supervisor's heartbeat tick.
            if cancel_requested_peek(api, &job.id).await {
                canceled = true;
                break;
            }
            update_job(
                api,
                &job.id,
                progress_payload_for_backend(
                    JobStatus::Running,
                    ProgressStage::Running,
                    image_progress(index, total),
                    &format!("{verb} image {} of {total}.", index + 1),
                    None,
                    backend,
                ),
            )
            .await?;

            let mut outcome = if let Some(given) = &item.given {
                // Condense- or measure-only: the row as the dialog holds it; no image is opened.
                DescribedItem {
                    item: item.clone(),
                    size: given.size,
                    outcome: Ok(given.fields.clone()),
                    condensed: match (&request.fit, &given.edited_text) {
                        (Some(fit), Some(text)) => {
                            Some(condense::measure_edited(fit, text, &given.fields.fields))
                        }
                        _ => None,
                    },
                }
            } else {
                let Some(outcome) = describe_item(
                    api,
                    settings,
                    job,
                    &request,
                    describer,
                    item,
                    (index, total),
                )
                .await?
                else {
                    canceled = true;
                    break;
                };
                outcome
            };
            let condense_now = request.mode != RunMode::MeasureOnly && outcome.outcome.is_ok();
            if let (Some(fit), true) = (condensing, condense_now) {
                if request.mode == RunMode::Describe {
                    // Store the description first: a model that fails while condensing (and so
                    // fails the job) must not lose the image just described. The condensed item
                    // replaces it below (the store keys items by id); until then it is provisional.
                    append_result_item(api, &job.id, described.len(), &outcome, true).await?;
                    update_job(
                        api,
                        &job.id,
                        progress_payload_for_backend(
                            JobStatus::Running,
                            ProgressStage::Running,
                            image_progress(index, total),
                            &format!(
                                "Condensing image {} of {total} for {}.",
                                index + 1,
                                fit.name
                            ),
                            None,
                            backend,
                        ),
                    )
                    .await?;
                }
                let fields = outcome
                    .outcome
                    .as_ref()
                    .map(|fields| fields.fields.clone())
                    .unwrap_or_default();
                match condense_fields(
                    api,
                    settings,
                    job,
                    describer,
                    fit,
                    &fields,
                    &request.prompt.exclusions,
                    (index, total),
                )
                .await?
                {
                    Some(condensed) => {
                        outcome.condensed =
                            Some(sanitize_condensed(condensed, &request.prompt.exclusions));
                    }
                    None => {
                        // Canceled while condensing: a newly described image is already stored
                        // with its fields; a condense-only row is unchanged.
                        if request.mode == RunMode::Describe {
                            described.push(outcome);
                        }
                        canceled = true;
                        break;
                    }
                }
            }
            // Store the item before the post that counts it, so a reader that sees `processedCount`
            // reach N can always read N items.
            append_result_item(api, &job.id, described.len(), &outcome, false).await?;
            described.push(outcome);
            let done = described.len();
            update_job(
                api,
                &job.id,
                progress_payload_for_backend(
                    JobStatus::Running,
                    ProgressStage::Running,
                    image_progress(done, total),
                    &format!("{finished} {done} of {total} images."),
                    Some(with_decode_record(
                        batch_describe_result(&request, &described, false),
                        describer,
                    )),
                    backend,
                ),
            )
            .await?;
        }
    }

    let result = with_decode_record(
        batch_describe_result(&request, &described, canceled),
        describer,
    );
    if canceled {
        update_job(
            api,
            &job.id,
            progress_payload_for_backend(
                JobStatus::Canceled,
                ProgressStage::Canceled,
                1.0,
                CANCEL_MESSAGE,
                Some(result),
                backend,
            ),
        )
        .await?;
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    let failed = described
        .iter()
        .filter(|item| item.outcome.is_err())
        .count();
    let message = if request.mode == RunMode::CondenseOnly {
        format!("Condensed {total} image(s).")
    } else if request.mode == RunMode::MeasureOnly {
        format!("Measured {total} image(s).")
    } else if failed == 0 {
        format!("Described {total} image(s).")
    } else {
        format!(
            "Described {} of {total} image(s); {failed} failed.",
            total - failed
        )
    };
    update_job(
        api,
        &job.id,
        progress_payload_for_backend(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            &message,
            Some(result),
            backend,
        ),
    )
    .await?;
    Ok(())
}

/// Decode a dataset image as a viewer shows it: upright (EXIF orientation applied) and without fully
/// transparent padding. Read raw, a portrait photo stored sideways or padded to a wide canvas reaches
/// the describer that way (the vision models drop alpha, so padding becomes black bars) and its
/// recorded size gives the prompt batch a landscape `[W:H]` line.
#[cfg(native_lane)]
fn decode_describe_image(path: &Path) -> image::ImageResult<image::DynamicImage> {
    sceneworks_core::iris_restore::decode_oriented(path)
        .map(sceneworks_core::image_decode::trim_transparent_edges)
}

/// Decode and describe a chunk of images through [`BatchDescriber::describe_batch`] (`SW-7359`).
/// Unreadable images are isolated as per-item failures without failing healthy images in the
/// chunk; returns `None` if the job was canceled mid-chunk.
#[cfg(native_lane)]
async fn describe_chunk(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &BatchDescribeRequest,
    describer: &dyn BatchDescriber,
    chunk: &[DescribeItem],
    (chunk_start, total): (usize, usize),
) -> WorkerResult<Option<Vec<DescribedItem>>> {
    let retries = describer.parse_retries();
    let mut outcomes: Vec<Option<DescribedItem>> = vec![None; chunk.len()];
    let mut valid_indices = Vec::with_capacity(chunk.len());
    let mut valid_sizes = Vec::with_capacity(chunk.len());
    let mut valid_images = Vec::with_capacity(chunk.len());
    let mut retry_images: Vec<Option<image::DynamicImage>> = Vec::with_capacity(chunk.len());

    for (offset, item) in chunk.iter().enumerate() {
        let path = item.image_path.clone();
        // Record the original pixel dimensions before immediately downscaling to the vision
        // pixel budget so a multi-image chunk never retains full-resolution source buffers in RAM.
        let decoded = crate::load_progress::spawn_blocking(move || {
            decode_describe_image(&path).map(|image| {
                let size = (image.width(), image.height());
                let capped = crate::prompt_refine_jobs::cap_vision_image_to_pixel_budget(image);
                (size, capped)
            })
        })
        .await
        .map_err(|error| task_join_error("batch describe image decode", error))?;
        match decoded {
            Err(error) => {
                outcomes[offset] = Some(DescribedItem {
                    item: item.clone(),
                    size: None,
                    outcome: Err(format!("The image could not be read: {error}")),
                    condensed: None,
                });
            }
            Ok((size, image)) => {
                valid_indices.push(offset);
                valid_sizes.push(size);
                if retries > 0 {
                    retry_images.push(Some(image.clone()));
                } else {
                    retry_images.push(None);
                }
                valid_images.push(image);
            }
        }
    }

    if !valid_images.is_empty() {
        let cancel = CancelFlag::new();
        let generation = describer.describe_batch(valid_images, &request.prompt, cancel.clone());
        let (was_canceled, replies) =
            StreamSupervisor::new(cancel, generation, progress_report_interval(settings), None)
                .wait(api, settings, &job.id)
                .await?;
        if let Some(fatal) = crate::process_fault(&replies) {
            return Err(fatal);
        }
        if was_canceled || matches!(&replies, Err(WorkerError::Canceled(_))) {
            return Ok(None);
        }
        let replies = replies?;
        if replies.len() != valid_indices.len() {
            return Err(WorkerError::Engine(format!(
                "Batch describe returned {} result(s) for {} image(s).",
                replies.len(),
                valid_indices.len()
            )));
        }

        for (((offset, size), retry_image), reply) in valid_indices
            .into_iter()
            .zip(valid_sizes)
            .zip(retry_images)
            .zip(replies)
        {
            let outcome = match reply {
                Err(error) => Err(error),
                Ok(raw) => {
                    let Some(resolved) = describe_with_retries_from(
                        api,
                        settings,
                        job,
                        describer,
                        &request.prompt,
                        retry_image,
                        (chunk_start + offset, total),
                        Some(raw),
                    )
                    .await?
                    else {
                        return Ok(None);
                    };
                    resolved
                }
            };
            outcomes[offset] = Some(DescribedItem {
                item: chunk[offset].clone(),
                size: Some(size),
                outcome,
                condensed: None,
            });
        }
    }

    Ok(Some(
        outcomes
            .into_iter()
            .map(|outcome| outcome.expect("every chunk item resolved"))
            .collect(),
    ))
}

/// Decode and describe one image. `None` when the job was canceled mid-description (the image has
/// no result to return).
#[cfg(native_lane)]
async fn describe_item(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &BatchDescribeRequest,
    describer: &dyn BatchDescriber,
    item: &DescribeItem,
    (index, total): (usize, usize),
) -> WorkerResult<Option<DescribedItem>> {
    let path = item.image_path.clone();
    let decoded = crate::load_progress::spawn_blocking(move || decode_describe_image(&path))
        .await
        .map_err(|error| task_join_error("batch describe image decode", error))?;
    let image = match decoded {
        Err(error) => {
            return Ok(Some(DescribedItem {
                item: item.clone(),
                size: None,
                outcome: Err(format!("The image could not be read: {error}")),
                condensed: None,
            }))
        }
        Ok(image) => image,
    };
    let size = (image.width(), image.height());
    let described = describe_with_retries(
        api,
        settings,
        job,
        describer,
        &request.prompt,
        image,
        (index, total),
    )
    .await?;
    Ok(described.map(|outcome| DescribedItem {
        item: item.clone(),
        size: Some(size),
        outcome,
        condensed: None,
    }))
}

/// Describe one image, describing it again (at most [`BatchDescriber::parse_retries`] more times)
/// while its reply does not parse. A generation error is returned at once, never retried. Returns
/// `None` when the job was canceled during an attempt or before a retry.
#[cfg(native_lane)]
async fn describe_with_retries(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    describer: &dyn BatchDescriber,
    prompt: &DescribePrompt,
    image: image::DynamicImage,
    position: (usize, usize),
) -> WorkerResult<Option<Result<DescribedFields, String>>> {
    describe_with_retries_from(
        api,
        settings,
        job,
        describer,
        prompt,
        Some(image),
        position,
        None,
    )
    .await
}

/// Shared parse, recovery, exclusion-check, and retry loop accepting an optional `initial_raw`
/// reply already produced by attempt 0 (e.g. from [`BatchDescriber::describe_batch`]). Callers
/// that already have `initial_raw` and `parse_retries() == 0` may pass `image = None` so no
/// decoded buffer is retained when no retries can run.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
async fn describe_with_retries_from(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    describer: &dyn BatchDescriber,
    prompt: &DescribePrompt,
    mut image: Option<image::DynamicImage>,
    (index, total): (usize, usize),
    mut initial_raw: Option<String>,
) -> WorkerResult<Option<Result<DescribedFields, String>>> {
    let retries = describer.parse_retries();
    let mut attempt = 0;
    let mut last_error_was_empty = false;
    loop {
        let raw = if attempt == 0 && initial_raw.is_some() {
            initial_raw.take().expect("checked is_some")
        } else {
            // Keep a copy only while another attempt may need the image.
            let input = if attempt < retries {
                image.clone()
            } else {
                image.take()
            }
            .expect("the image is kept until the last attempt");
            let cancel = CancelFlag::new();
            let retry_prompt;
            let attempt_prompt = if last_error_was_empty {
                retry_prompt = prompt.with_empty_reply_retry_note();
                &retry_prompt
            } else {
                prompt
            };
            let generation = describer.describe(input, attempt_prompt, cancel.clone());
            let (was_canceled, reply) =
                StreamSupervisor::new(cancel, generation, progress_report_interval(settings), None)
                    .wait(api, settings, &job.id)
                    .await?;
            if let Some(fatal) = crate::process_fault(&reply) {
                return Err(fatal);
            }
            if was_canceled || matches!(&reply, Err(WorkerError::Canceled(_))) {
                return Ok(None);
            }
            match reply? {
                Ok(raw) => raw,
                Err(error) => return Ok(Some(Err(error))),
            }
        };
        match describer.parse(&raw) {
            Ok(fields) => return Ok(Some(check_described_exclusions(fields, &prompt.exclusions))),
            Err(error) if attempt >= retries => {
                if let Some(recovered) = describer.recover(&raw) {
                    return Ok(Some(recovered.and_then(|fields| {
                        check_described_exclusions(fields, &prompt.exclusions)
                    })));
                }
                return Ok(Some(Err(if attempt == 0 {
                    error
                } else {
                    format!("{error} (after {} attempts)", attempt + 1)
                })));
            }
            Err(error) => {
                last_error_was_empty = error == EMPTY_DESCRIBER_FIELDS_ERROR;
            }
        }
        attempt += 1;
        // Honour a cancel before spending another attempt on this image.
        if cancel_requested_peek(api, &job.id).await {
            return Ok(None);
        }
        update_job(
            api,
            &job.id,
            progress_payload_for_backend(
                JobStatus::Running,
                ProgressStage::Running,
                image_progress(index, total),
                &format!(
                    "Describing image {} of {total} again (attempt {}): the reply was not the \
                     description object.",
                    index + 1,
                    attempt + 1
                ),
                None,
                backend_label(&settings.gpu_id),
            ),
        )
        .await?;
    }
}

/// Check the fields actually stored, including a provider's recovered/truncated reply. This
/// also covers JoyCaption's separate captioner interface without introducing a model load path.
#[cfg(native_lane)]
fn check_described_exclusions(
    fields: DescribedFields,
    exclusions: &[sceneworks_core::options::prompt_content::PromptExclusion],
) -> Result<DescribedFields, String> {
    if !exclusions.is_empty() {
        let object: serde_json::Map<String, Value> = DESCRIBE_FIELDS
            .iter()
            .zip(&fields.fields)
            .map(|(key, value)| ((*key).to_owned(), Value::String(value.clone())))
            .collect();
        if !crate::prompt_content_guard::known_leaks(&Value::Object(object).to_string(), exclusions)
            .is_empty()
        {
            return Err("The describer returned excluded content; try another installed model or revise the request.".to_owned());
        }
    }
    Ok(fields)
}

/// Without a native vision provider (neither the macOS MLX worker nor the candle build) the
/// `prompt_refine` capability this job routes by is never advertised, so the job never arrives here.
#[cfg(not(native_lane))]
pub(crate) async fn run_dataset_batch_describe_job(
    _api: &ApiClient,
    _settings: &Settings,
    _job: &JobSnapshot,
) -> WorkerResult<()> {
    Err(WorkerError::InvalidPayload(
        "Dataset batch describe needs the macOS MLX worker or the candle backend.".to_owned(),
    ))
}

#[cfg(all(test, native_lane))]
#[path = "batch_describe_jobs_tests.rs"]
mod tests;
