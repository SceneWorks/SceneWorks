//! Shared contract of the `dataset_batch_describe` job (SW-7082, SW-7083): the values the API
//! validates a request against, the scheduler routes it by, and the worker describes with, kept in
//! one place so the three cannot drift. With a "Fit to" target the worker also condenses each
//! image's seven fields into one prompt that fits the target image model's prompt token limit; the
//! bounds of that step live here too.

use serde_json::{Map, Value};

/// Bulk descriptions are answer-only by default. Thorough mode opts into the model's
/// reasoning and the default prompt's additional visual review; exclusions apply in both modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum DescribeReviewMode {
    #[default]
    Fast,
    Thorough,
}

impl DescribeReviewMode {
    /// A captioner without a visual-review path cannot honor the thorough option.
    pub fn validate_for_model(self, model: &str) -> Result<Self, String> {
        if self == Self::Thorough && model == JOYCAPTION_REPO {
            return Err("JoyCaption supports Fast mode only; choose a vision-language describer for Thorough review.".to_owned());
        }
        Ok(self)
    }
}

/// The Vision Captioner's repository (catalog id `vision_caption_qwen3vl_8b`). The default `model`.
pub const VISION_CAPTIONER_REPO: &str = "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated";

/// JoyCaption's repository (catalog id `joycaption_beta_one`, the `training_caption` captioner).
pub const JOYCAPTION_REPO: &str = "fancyfeast/llama-joycaption-beta-one-hf-llava";

/// The Qwen3.8 27B describer's upstream repository (SW-F365): an abliterated Qwen3.8-27B that
/// keeps its vision encoder. The request's `model` value for this describer on every tier. Its
/// full-precision tier loads from this repository; the quantised tiers load from the re-host.
pub const QWEN38_27B_DESCRIBER_REPO: &str = "huihui-ai/Huihui-Qwen3.8-27B-abliterated";

/// The Qwen3.8 27B describer's catalog id: the entry whose download rows are its tiers and whose
/// `mlx` / `candle` blocks carry each tier's memory floor.
pub const QWEN38_27B_DESCRIBER_MODEL_ID: &str = "vision_describe_qwen3_8_27b";

/// The repositories the Qwen3.8 27B describer's quantised tiers are served from, one per engine.
/// Each holds snapshot folders quantised ahead of time (the shipped `q4-full/` and `q8-full/`, and
/// the earlier plain `q4/` and `q8/`), so a quantised tier never downloads or load-quantises the
/// 57 GB full-precision files. The catalog row of a tier names the folder it loads from.
pub const QWEN38_27B_DESCRIBER_MLX_REPO: &str = "SceneWorks/qwen3.8-27b-abliterated-mlx";
pub const QWEN38_27B_DESCRIBER_CANDLE_REPO: &str = "SceneWorks/qwen3.8-27b-abliterated-candle";

/// The Qwen3.8 27B describer's tiers, smallest first. `bf16` is full precision.
pub const QWEN38_27B_DESCRIBER_TIERS: [&str; 3] = ["q4", "q8", "bf16"];

/// The tier a Qwen3.8 27B request without a `tier` describes with.
pub const QWEN38_27B_DESCRIBER_DEFAULT_TIER: &str = "q4";

/// The Qwen4 35B-A3B describer's source repository (SW-F394 D1): an uncensored Qwen4-35B-A3B that
/// keeps its vision encoder. The request's `model` value for this describer on every tier and
/// platform. SceneWorks hosts every tier itself, so nothing downloads from this repository.
pub const QWEN4_35B_A3B_DESCRIBER_REPO: &str = "aimeri/Qwen4-35B-A3B-heretic";

/// The Qwen4 35B-A3B describer's catalog id.
pub const QWEN4_35B_A3B_DESCRIBER_MODEL_ID: &str = "vision_describe_qwen4_35b_a3b";

/// The Gemma 4 31B describer's source repository (SW-F397 D1): an abliterated Gemma 4 31B
/// dense vision-language checkpoint. The request's `model` value for this describer on every tier
/// and platform. SceneWorks hosts every tier itself, so nothing downloads from this repository.
pub const GEMMA4_31B_DESCRIBER_REPO: &str = "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2";

/// The Gemma 4 31B describer's catalog id.
pub const GEMMA4_31B_DESCRIBER_MODEL_ID: &str = "vision_describe_gemma4_31b";

/// Google's KV-shared assistant draft model for Gemma 4 31B (Apache-2.0, 0.97 GB BF16).
pub const GEMMA4_31B_ASSISTANT_DRAFT_REPO: &str = "google/gemma-4-31B-it-assistant";

/// The Gemma 4 26B-A4B describer's source repository (SW-F397 D1): an abliterated Gemma 4 26B-A4B
/// mixture-of-experts vision-language checkpoint. The request's `model` value for this describer
/// on every tier and platform. SceneWorks hosts every tier itself.
pub const GEMMA4_26B_A4B_DESCRIBER_REPO: &str = "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated";

/// The Gemma 4 26B-A4B describer's catalog id.
pub const GEMMA4_26B_A4B_DESCRIBER_MODEL_ID: &str = "vision_describe_gemma4_26b_a4b";

/// One describer that comes in tiers. [`TIERED_DESCRIBERS`] is the one table the API validates a
/// request and checks an install against, and the worker loads, admits and drafts from; the web
/// app's `tieredDescribers.js` is the matching list. What a tier downloads (its repository on each
/// platform, revision and files) and the memory it needs on each backend is catalog data, in the
/// entry `model_id` names.
#[derive(Debug, PartialEq, Eq)]
pub struct TieredDescriber {
    /// The catalog id.
    pub model_id: &'static str,
    /// The request's `model` value on every tier and platform: the repository of the weights the
    /// tiers are made from. The API finds the job's catalog entry by it, through this table, so it
    /// need not be one of the repositories the tiers download from.
    pub repo: &'static str,
    /// The model family, as messages name it (`Qwen3.8`).
    pub family: &'static str,
    /// The model size, as messages name it (`27B`).
    pub size: &'static str,
    /// The tiers, smallest first, each a `variant` of the catalog entry.
    pub tiers: &'static [&'static str],
    /// The tier of a request that names none.
    pub default_tier: &'static str,
    /// The per-image soft-token budget sent on vision requests (SW-F397 D2: `Some(560)` for Gemma 4
    /// 31B and 26B-A4B), or `None` for describers without a configurable soft-token budget.
    pub image_soft_token_budget: Option<u32>,
    /// The catalog entry's speculative drafts, most preferred first; empty for a describer without
    /// one.
    pub block_draft_repos: &'static [&'static str],
    /// What the job record says when no speculative draft is installed.
    pub no_block_draft: &'static str,
    /// Whether the engine has measured rows (`core_llm::AUTO_BLOCK_DRAFT_DECISIONS`) for this
    /// describer's family. The rows are keyed by backend, block-draft family, draft format and
    /// tier, so a describer whose family has none must not be answered from another family's
    /// rows: its `auto` runs the model's own MTP head (or plain decoding where none exists).
    pub block_draft_measured: bool,
    /// The tiers beside which a block draft loads at 4-bit; beside every other tier it loads at
    /// 8-bit.
    pub four_bit_draft_tiers: &'static [&'static str],
    /// Whether "Prompt from image" refuses a tier whose catalog memory floor does not fit, as Create
    /// Prompt Batch from Dataset does for every describer. Without it only the engine's own load
    /// check decides there.
    pub floor_checked_from_image: bool,
    /// Whether the floor check on Windows or Linux refuses a tier that needs more than the card's
    /// total memory before it unloads a cached image or video model. Any other tier is checked
    /// against the memory that is free once that model is unloaded.
    pub refused_before_unloading: bool,
}

/// The Qwen3.8 27B describer. Refine prompt, the film planner and the MiniMax-H3-Image expander
/// run this checkpoint too, and name this row.
pub const QWEN38_27B_DESCRIBER: TieredDescriber = TieredDescriber {
    model_id: QWEN38_27B_DESCRIBER_MODEL_ID,
    repo: QWEN38_27B_DESCRIBER_REPO,
    family: "Qwen3.8",
    size: "27B",
    tiers: &QWEN38_27B_DESCRIBER_TIERS,
    default_tier: QWEN38_27B_DESCRIBER_DEFAULT_TIER,
    image_soft_token_budget: None,
    block_draft_repos: &QWEN38_27B_BLOCK_DRAFT_REPOS,
    no_block_draft:
        "block draft: none installed (the DFlash2 and DSpine drafts download with the model's tiers)",
    block_draft_measured: true,
    four_bit_draft_tiers: &["q4"],
    floor_checked_from_image: false,
    refused_before_unloading: false,
};

/// The Qwen4 35B-A3B describer (SW-F394). It describes images only: Refine prompt, the film planner
/// and the MiniMax-H3-Image expander stay on Qwen3.8 (D5). Inference measured DFlash2 faster than
/// MTP and than plain decoding on all six backend and tier pairs (CUDA and MLX; q4, q8, bf16),
/// with the draft loaded at q8. Ships the Apache-2.0 domain-adapted draft
/// (`SceneWorks/qwen4-35b-a3b-dflash2-domain`), LoRA-distilled onto upstream Apache-2.0
/// `RadixArk/Qwen4-35B-A3B-Dflash2`.
pub const QWEN4_35B_A3B_DESCRIBER: TieredDescriber = TieredDescriber {
    model_id: QWEN4_35B_A3B_DESCRIBER_MODEL_ID,
    repo: QWEN4_35B_A3B_DESCRIBER_REPO,
    family: "Qwen4",
    size: "35B-A3B",
    tiers: &["q4", "q8", "bf16"],
    default_tier: "q4",
    image_soft_token_budget: None,
    block_draft_repos: &["SceneWorks/qwen4-35b-a3b-dflash2-domain"],
    no_block_draft:
        "block draft: none installed (the DFlash2 draft downloads with the model's tiers)",
    block_draft_measured: true,
    four_bit_draft_tiers: &[],
    floor_checked_from_image: true,
    refused_before_unloading: true,
};

/// The Gemma 4 31B describer (SW-F397). It describes images only: Refine prompt, the film planner
/// and the MiniMax-H3-Image expander stay on Qwen3.8 (D5). Vision requests send a 560 soft-token
/// image budget (D2). Google's KV-shared assistant draft (`google/gemma-4-31B-it-assistant`) is
/// shipped as a soft co-requisite and runs unquantized (BF16) where `gemma4_31b_draft_preference`
/// prefers `DraftModel`; RedHat's DFlash2 block draft is also supported when installed and
/// preferred.
pub const GEMMA4_31B_DESCRIBER: TieredDescriber = TieredDescriber {
    model_id: GEMMA4_31B_DESCRIBER_MODEL_ID,
    repo: GEMMA4_31B_DESCRIBER_REPO,
    family: "Gemma 4",
    size: "31B",
    tiers: &["q4", "q8", "bf16"],
    default_tier: "q4",
    image_soft_token_budget: Some(560),
    block_draft_repos: &[GEMMA4_31B_ASSISTANT_DRAFT_REPO],
    no_block_draft:
        "draft model: none installed (the Gemma 4 31B assistant draft downloads with the model's tiers)",
    block_draft_measured: true,
    four_bit_draft_tiers: &[],
    floor_checked_from_image: true,
    refused_before_unloading: true,
};

/// The Gemma 4 26B-A4B mixture-of-experts describer (SW-F397). It describes images only: Refine
/// prompt, the film planner and the MiniMax-H3-Image expander stay on Qwen3.8 (D5). Vision
/// requests send a 560 soft-token image budget (D2). Plain decoding outperformed the assistant
/// draft on all three CUDA tiers (AT3), so no draft co-requisite is shipped.
pub const GEMMA4_26B_A4B_DESCRIBER: TieredDescriber = TieredDescriber {
    model_id: GEMMA4_26B_A4B_DESCRIBER_MODEL_ID,
    repo: GEMMA4_26B_A4B_DESCRIBER_REPO,
    family: "Gemma 4",
    size: "26B-A4B",
    tiers: &["q4", "q8", "bf16"],
    default_tier: "q4",
    image_soft_token_budget: Some(560),
    block_draft_repos: &[],
    no_block_draft: "draft model: none shipped (Gemma 4 26B-A4B runs plain decoding)",
    block_draft_measured: false,
    four_bit_draft_tiers: &[],
    floor_checked_from_image: true,
    refused_before_unloading: true,
};

/// Every describer that comes in tiers.
pub const TIERED_DESCRIBERS: &[TieredDescriber] = &[
    QWEN38_27B_DESCRIBER,
    QWEN4_35B_A3B_DESCRIBER,
    GEMMA4_31B_DESCRIBER,
    GEMMA4_26B_A4B_DESCRIBER,
];

/// The tiered describer `model` (a request's `model` value) selects.
pub fn tiered_describer(model: Option<&str>) -> Option<&'static TieredDescriber> {
    let model = model?.trim();
    TIERED_DESCRIBERS
        .iter()
        .find(|describer| describer.repo == model)
}

/// The tiered describer whose catalog id is `model_id`.
pub fn tiered_describer_by_id(model_id: &str) -> Option<&'static TieredDescriber> {
    TIERED_DESCRIBERS
        .iter()
        .find(|describer| describer.model_id == model_id)
}

/// The tiered describers as a refusal lists them: `the Qwen3.8 27B describer (<repo>)`, joined by
/// commas.
pub fn tiered_describer_names() -> String {
    TIERED_DESCRIBERS
        .iter()
        .map(|describer| format!("the {} ({})", describer.display_name(), describer.repo))
        .collect::<Vec<_>>()
        .join(", ")
}

impl TieredDescriber {
    /// The name messages give this describer (`Qwen3.8 27B describer`).
    pub fn display_name(&self) -> String {
        format!("{} {} describer", self.family, self.size)
    }

    /// The tier a request describes with: an absent or blank `tier` is the default and an unknown
    /// one is refused, so a typo never silently runs a different model size.
    pub fn resolve_tier(&self, tier: Option<&str>) -> Result<&'static str, String> {
        let Some(tier) = tier.map(str::trim).filter(|tier| !tier.is_empty()) else {
            return Ok(self.default_tier);
        };
        self.tiers
            .iter()
            .copied()
            .find(|known| *known == tier)
            .ok_or_else(|| {
                format!(
                    "Unsupported describe tier {tier:?}. Use one of {}.",
                    self.tiers.join(", ")
                )
            })
    }

    /// The load precision of a block draft beside `tier` (SW-F374 E3): 4-bit beside the
    /// [`four_bit_draft_tiers`](Self::four_bit_draft_tiers), 8-bit beside every other tier and an
    /// unnamed one.
    pub fn block_draft_precision(&self, tier: Option<&str>) -> &'static str {
        if tier.is_some_and(|tier| self.four_bit_draft_tiers.contains(&tier)) {
            "q4"
        } else {
            "q8"
        }
    }

    /// The shipped catalog rows of `tier`, one per repository it is served from.
    fn tier_rows<'a>(&self, tier: &'a str) -> impl Iterator<Item = &'static Value> + 'a {
        crate::builtin_manifests::builtin_model_entry(self.model_id)
            .and_then(|entry| entry.get("downloads")?.as_array())
            .into_iter()
            .flatten()
            .filter(move |row| row.get("variant").and_then(Value::as_str) == Some(tier))
    }

    /// The shipped catalog row of `tier` served from `repo`.
    fn tier_row(&self, repo: &str, tier: &str) -> Option<&'static Value> {
        self.tier_rows(tier)
            .find(|row| row.get("repo").and_then(Value::as_str) == Some(repo))
    }

    /// The repository `tier` is served from on `platform` (`macos`, `windows`, `linux`): each
    /// engine stores a quantised tier in its own format, in its own repository. `None` when the
    /// shipped catalog has no such row.
    pub fn tier_repo(&self, platform: &str, tier: &str) -> Option<&'static str> {
        self.tier_rows(tier)
            .find(|row| {
                crate::model_artifacts::artifact_selection::download_matches_os(row, platform)
            })?
            .get("repo")?
            .as_str()
    }

    /// The file selectors the shipped catalog row of `tier` served from `repo` names: a quantised
    /// tier's folder files (the MLX folder's one `model.safetensors`, or the Candle folder's shard
    /// index plus its `model-*.safetensors` shard glob), or full precision's named files plus its
    /// shard glob. Empty when the catalog has no such row. The API's install state, the job's tier
    /// check and the worker all require every one of these to be present.
    pub fn tier_files(&self, repo: &str, tier: &str) -> Vec<String> {
        self.tier_row(repo, tier)
            .and_then(|row| row.get("files")?.as_array())
            .into_iter()
            .flatten()
            .filter_map(|file| file.as_str().map(str::to_owned))
            .collect()
    }

    /// The revision the shipped catalog row of `tier` served from `repo` pins: the one snapshot of
    /// `repo` that tier is loaded from, whatever other revisions the cache holds. `None` when the
    /// catalog has no such row or the row pins no revision.
    pub fn tier_revision(&self, repo: &str, tier: &str) -> Option<String> {
        self.tier_row(repo, tier)?
            .get("revision")?
            .as_str()
            .map(str::to_owned)
    }

    /// Per-GPU Candle/CUDA free-VRAM floor (GiB) when running the unquantized `bf16` tier across
    /// two GPUs with tensor parallelism (`tensor_parallel = 2`, `SW-7362` / `SW-7363`), or `None`
    /// for model families that do not support Candle TP=2.
    ///
    /// Measured on 2× RTX PRO 6000 (Candle/CUDA):
    /// - Qwen3.8-27B BF16: ~27.5–30.0 GB/GPU weights+KV (`30.0 GiB` per GPU -> fits dual 32 GB GPUs)
    /// - Qwen4-35B-A3B BF16: ~38.8 / 33.9 GiB per GPU (`40.0 GiB` per GPU -> fits dual 48 GB GPUs)
    pub const fn candle_bf16_tp2_per_gpu_gb(&self) -> Option<f64> {
        match self.model_id.as_bytes() {
            b"vision_describe_qwen3_8_27b" => Some(30.0),
            b"vision_describe_qwen4_35b_a3b" => Some(40.0),
            _ => None,
        }
    }

    /// The folder of the re-host snapshot that holds `tier` served from `repo`: the first path
    /// segment the catalog row's files share (`q4-full/config.json` ⇒ `q4-full`), so the folder a
    /// tier loads from is whatever the catalog pins, not the tier's name. `None` for a row whose
    /// files sit at the snapshot root (full precision) or when the catalog has no such row.
    pub fn tier_dir(&self, repo: &str, tier: &str) -> Option<String> {
        let files = self.tier_files(repo, tier);
        let (head, _) = files.first()?.split_once('/')?;
        files
            .iter()
            .all(|file| file.split_once('/').is_some_and(|(dir, _)| dir == head))
            .then(|| head.to_owned())
    }
}

/// Whether `snapshot` holds every file in `files` (a tier's [`TieredDescriber::tier_files`]). A
/// shard glob (`model-*.safetensors`, or `q4-full/model-*.safetensors`) is satisfied by the shards
/// the `model.safetensors.index.json` in the glob's own folder names, every one of them present in
/// that folder ([`crate::safetensors::missing_indexed_shards`]): one shard on disk never stands for
/// a sharded checkpoint.
pub fn tier_snapshot_holds(snapshot: &std::path::Path, files: &[String]) -> bool {
    files.iter().all(|file| {
        if !file.contains('*') {
            return snapshot.join(file).is_file();
        }
        let folder = match file.rsplit_once('/') {
            Some((folder, _)) if !folder.contains('*') => snapshot.join(folder),
            Some(_) => return false,
            None => snapshot.to_path_buf(),
        };
        // The same index check the API's install state runs: a non-string `weight_map` value, an
        // escaping (`../`) shard name, an empty map or an unreadable index is never a checkpoint.
        crate::safetensors::missing_indexed_shards(
            &folder,
            &folder.join("model.safetensors.index.json"),
        )
        .is_empty()
    })
}

/// The Qwen3.8-27B block drafts (SW-F374 E1, E13; SW-F392 E3), in the order the worker prefers
/// them when more than one is installed: domain-adapted DFlash2 first (distilled on Apache-2.0
/// Qwen3.8-27B describer JSON and H3 prompt-expansion distributions, SW-7361), then DSpine.
/// The describer's and the prompt expander's catalog entries ship both as soft co-requisites; the
/// engine's `auto` decides per backend and tier whether a draft runs.
pub const QWEN38_27B_BLOCK_DRAFT_REPOS: [&str; 2] = [
    "SceneWorks/qwen3.8-27b-dflash2-domain",
    "SceneWorks/qwen3.8-27b-dspine-b16",
];

/// One block-draft co-requisite of a catalog entry: its repository, pinned revision and the files
/// its row names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockDraftRow {
    pub repo: String,
    pub revision: String,
    pub files: Vec<String>,
}

/// The describer whose block drafts the catalog entry `model_id` runs: its own row, or Qwen3.8-27B's
/// for the MiniMax-H3-Image expander, which is a Qwen3.8-27B fine-tune.
pub fn block_draft_describer(model_id: &str) -> Option<&'static TieredDescriber> {
    match model_id {
        crate::contracts::MINIMAX_H3_IMAGE_PE_MODEL_ID => Some(&QWEN38_27B_DESCRIBER),
        _ => tiered_describer_by_id(model_id),
    }
}

/// The block-draft co-requisite rows of the shipped catalog entry `model_id`, in its describer's
/// ([`block_draft_describer`]) [`block_draft_repos`](TieredDescriber::block_draft_repos) preference
/// order. Empty when the entry ships none.
pub fn block_draft_rows(model_id: &str) -> Vec<BlockDraftRow> {
    let (Some(describer), Some(entry)) = (
        block_draft_describer(model_id),
        crate::builtin_manifests::builtin_model_entry(model_id),
    ) else {
        return Vec::new();
    };
    let rows = entry
        .get("downloads")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    describer
        .block_draft_repos
        .iter()
        .filter_map(|repo| {
            let row = rows.iter().find(|row| {
                row.get("coRequisite").and_then(Value::as_bool) == Some(true)
                    && row.get("repo").and_then(Value::as_str) == Some(*repo)
            })?;
            Some(BlockDraftRow {
                repo: (*repo).to_owned(),
                revision: row.get("revision")?.as_str()?.to_owned(),
                files: row
                    .get("files")?
                    .as_array()?
                    .iter()
                    .filter_map(|file| file.as_str().map(str::to_owned))
                    .collect(),
            })
        })
        .collect()
}

/// The tier a request describes with ([`TieredDescriber::resolve_tier`]). For a model without tiers
/// the answer is `None` and naming a tier is refused.
pub fn resolve_describe_tier(
    model: Option<&str>,
    tier: Option<&str>,
) -> Result<Option<&'static str>, String> {
    if model.map(str::trim) == Some(crate::loop_utility::MODEL_REPO) {
        return crate::loop_utility::tier(tier).map(Some);
    }
    if let Some(describer) = tiered_describer(model) {
        return describer.resolve_tier(tier).map(Some);
    }
    match tier.map(str::trim).filter(|tier| !tier.is_empty()) {
        None => Ok(None),
        Some(tier) => Err(format!(
            "Describe tier {tier:?} is not available for this model. The models with tiers are {}.",
            tiered_describer_names()
        )),
    }
}

/// The seven description fields every described image carries, in output-contract order. Each is
/// stored as text: the worker flattens the Vision Captioner's structured `pose` (named slots per
/// person) into one line per person. A result stored before `pose` existed has only the other six.
pub const DESCRIBE_FIELDS: [&str; 7] = [
    "description",
    "pose",
    "style",
    "camera",
    "composition",
    "lighting",
    "environment",
];

/// Longest text kept in, or accepted for, one description field. The worker caps each parsed
/// field at this; a condense-only request (whose rows the user may have edited) is refused above it.
pub const MAX_DESCRIBE_FIELD_CHARS: usize = 16_000;

/// Characters the batch block's `[W:H]` line and its newline take at most (`[21:9]` plus `\n`,
/// with one to spare). The condensed prompt shares the route's character limit with that line.
pub const RATIO_LINE_CHARS: usize = 8;

/// Characters the batch formatter adds around each person label when it wraps it as a `{{label}}`
/// batch variable.
pub const LABEL_WRAP_CHARS: usize = 4;

/// The share of the target model's limit a condensed prompt must stay within when its size is
/// only estimated (counted with the describer's own tokenizer, not the target's): the margin
/// covers the difference between the two tokenizers.
pub const CONDENSE_ESTIMATE_PERCENT: usize = 85;

/// How much stricter the one retry's word target is than the first attempt's, as a percentage.
pub const CONDENSE_RETRY_PERCENT: usize = 85;

/// The room a condensed prompt keeps for each person-label mention (`woman_1`): Image Studio
/// replaces each `{{label}}` with the user's own text before it sends the prompt, so a prompt
/// that only just fits with bare labels would be refused once they are filled in. A prompt fits
/// only when `tokens + mentions × VARIABLE_VALUE_TOKEN_RESERVE <= limit` and `characters +
/// mentions × VARIABLE_VALUE_CHAR_RESERVE <=` the character bound: each filled-in value may be up
/// to about 8 tokens or 40 characters long ("a tall woman in a red coat").
pub const VARIABLE_VALUE_TOKEN_RESERVE: usize = 8;
/// The character room kept per label mention; see [`VARIABLE_VALUE_TOKEN_RESERVE`].
pub const VARIABLE_VALUE_CHAR_RESERVE: usize = 40;

/// The smallest prompt limit a "Fit to" target may declare. The condensing instruction must keep
/// every limb of every person; below about 512 tokens (about 340 words with the variable reserve)
/// that cannot be met for an ordinary image, so most rows would end over the limit.
pub const MIN_FIT_TO_PROMPT_TOKENS: usize = 512;

/// The most characters a condense-only row may carry across its seven fields (each field is
/// also held to [`MAX_DESCRIBE_FIELD_CHARS`]).
pub const MAX_CONDENSE_ROW_CHARS: usize = 32_000;

/// Whether the describer `model` names runs the "Fit to" condensing step: every Vision
/// Captioner-class describer has a text-only generation on its loaded model; JoyCaption (a
/// one-shot captioner) has none. The one place this property is decided.
pub fn describer_condenses(model: Option<&str>) -> bool {
    !is_joycaption_model(model)
}

/// The prompt context, in text-encoder tokens, a catalog entry declares for its image model
/// (`image.maxPromptTokens`); `None` when it declares none. For Krea 2 it is the text-to-image
/// limit (its image edit encodes with a separate, far larger one). The "Fit to" targets are the
/// entries for which this is at least [`MIN_FIT_TO_PROMPT_TOKENS`].
pub fn prompt_token_limit(entry: &Value) -> Option<usize> {
    entry
        .get("image")?
        .get("maxPromptTokens")?
        .as_u64()
        .filter(|tokens| *tokens > 0)
        .and_then(|tokens| usize::try_from(tokens).ok())
}

/// The token count a condensed prompt must not exceed for a model with `limit`: the limit itself
/// when the count is exact (measured with the target model's own tokenizer, template included),
/// [`CONDENSE_ESTIMATE_PERCENT`] of it when the count is an estimate.
pub fn condense_token_bound(limit: usize, exact: bool) -> usize {
    if exact {
        limit
    } else {
        limit * CONDENSE_ESTIMATE_PERCENT / 100
    }
}

/// The character count a condensed prompt's batch block must not exceed: the route's prompt
/// limit less the `[W:H]` line.
pub fn condense_char_bound() -> usize {
    crate::MAX_PROMPT_CHARS - RATIO_LINE_CHARS
}

/// The word count the condensing rewrite is told to stay under for a token and character bound
/// and the expected number of label `mentions` (whose variable-value reserve comes off both
/// bounds first). English prose runs about 4 words to 3 tokens and about 6 characters a word with
/// its space, so the target is the tighter of the two bounds expressed in words, less a 10% margin
/// so a reply that overshoots its word count a little still fits.
pub fn condense_word_target(token_bound: usize, char_bound: usize, mentions: usize) -> usize {
    let tokens = token_bound.saturating_sub(mentions * VARIABLE_VALUE_TOKEN_RESERVE);
    let chars = char_bound.saturating_sub(mentions * VARIABLE_VALUE_CHAR_RESERVE);
    (tokens * 3 / 4).min(chars / 6) * 9 / 10
}

/// Longest describing instruction a Vision Captioner request may carry, in characters. The default
/// instruction is about 9,500 characters; this leaves room for a much longer edit without letting
/// a request push an unbounded system prompt at the model.
pub const MAX_DESCRIBE_PROMPT_CHARS: usize = 32_000;

/// Longest describing instruction a JoyCaption request may carry, in characters. JoyCaption takes
/// one user prompt and its providers (mlx-gen and candle-gen) refuse a prompt over 4,000
/// characters. The worker sends the instruction, the fixed output contract and the user line in
/// that one prompt, which leaves about 3,000 characters for the instruction.
pub const MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS: usize = 3_000;

/// Whether `model` (the request's `model` value) selects JoyCaption. Absent, blank or any other
/// value is the Vision Captioner (or is refused before it is queued).
pub fn is_joycaption_model(model: Option<&str>) -> bool {
    model.map(str::trim) == Some(JOYCAPTION_REPO)
}

/// Whether a queued job payload describes with JoyCaption. A JoyCaption job routes by the
/// `training_caption` capability (the worker that links the JoyCaption captioner), the Vision
/// Captioner job by `prompt_refine`.
pub fn payload_uses_joycaption(payload: &Map<String, Value>) -> bool {
    is_joycaption_model(payload.get("model").and_then(Value::as_str))
}

/// The instruction length limit for `model`.
pub fn max_describe_prompt_chars(model: Option<&str>) -> usize {
    if is_joycaption_model(model) {
        MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS
    } else {
        MAX_DESCRIBE_PROMPT_CHARS
    }
}

/// The shared batch describer prompt asset (`image_batch_describe_v1.txt`): `[SYSTEM]` is the
/// default editable instruction for the Vision Captioner, `[JOYCAPTION_SYSTEM]` for JoyCaption,
/// `[OUTPUT]` / `[JOYCAPTION_OUTPUT]` are the fixed JSON output contracts, and `[USER]` is the
/// user turn.
pub const IMAGE_BATCH_DESCRIBE_ASSET: &str = include_str!("image_batch_describe_v1.txt");

/// The section of the describe prompt asset (`image_batch_describe_v1.txt`)
/// that holds `model`'s default editable instruction: `[SYSTEM]` for the Vision Captioner,
/// `[JOYCAPTION_SYSTEM]` (the same rules condensed to JoyCaption's prompt limit) for JoyCaption.
pub fn default_instruction_section(model: Option<&str>) -> &'static str {
    if is_joycaption_model(model) {
        "JOYCAPTION_SYSTEM"
    } else {
        "SYSTEM"
    }
}

/// Body of one `[NAME]` section of a bracketed-marker prompt asset, trimmed; empty when the
/// section is absent. A marker is a bracketed single word alone on a line, and a section runs to
/// the next marker. The one parser the worker (every prompt asset) and the API (the describing
/// prompt it serves) share, so the default the dialog shows is the text the worker describes with.
pub fn prompt_asset_section(source: &str, name: &str) -> String {
    let mut capturing = false;
    let mut body: Vec<&str> = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim();
        let is_marker = trimmed.len() >= 2
            && trimmed.starts_with('[')
            && trimmed.ends_with(']')
            && !trimmed.contains(' ');
        if is_marker {
            if capturing {
                break;
            }
            capturing = trimmed[1..trimmed.len() - 1].eq_ignore_ascii_case(name);
            continue;
        }
        if capturing {
            body.push(line);
        }
    }
    body.join("\n").trim().to_owned()
}

/// `model`'s default editable describing instruction, read from the describe prompt asset text.
pub fn default_describe_instruction(asset: &str, model: Option<&str>) -> String {
    render_scene_observation(
        &prompt_asset_section(asset, default_instruction_section(model)),
        false,
    )
}

/// Shared visual-grounding rules for single-image and batch prose. The batch's existing
/// no-physical-traits policy removes appearance instructions before the prompt is shown/used.
pub fn render_scene_observation(template: &str, allow_appearance: bool) -> String {
    use crate::options::prompt_content::{select_content_sections, PromptExclusion};
    let exclusions = if allow_appearance {
        vec![]
    } else {
        vec![PromptExclusion::IdentifyingCharacteristics]
    };
    template.replace(
        "{{scene_observation}}",
        &select_content_sections(include_str!("image_scene_observation_v1.txt"), &exclusions),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_stops_at_the_next_marker() {
        let source = "[A]\none\n[B]\ntwo\n  three  \n[C]\nfour";
        assert_eq!(prompt_asset_section(source, "B"), "two\n  three");
        assert_eq!(prompt_asset_section(source, "b"), "two\n  three");
        assert_eq!(prompt_asset_section(source, "missing"), "");
    }

    #[test]
    fn text_exclusion_removes_builtin_transcription_requests() {
        use crate::options::prompt_content::{select_content_sections, PromptExclusion};
        for (asset, section) in [
            (
                include_str!("../../sceneworks-worker/src/image_describe_v1.txt"),
                "SYSTEM",
            ),
            (
                include_str!("../../sceneworks-worker/src/image_describe_tags_v1.txt"),
                "SYSTEM",
            ),
            (IMAGE_BATCH_DESCRIBE_ASSET, "SYSTEM"),
            (IMAGE_BATCH_DESCRIBE_ASSET, "JOYCAPTION_SYSTEM"),
        ] {
            let prompt = render_scene_observation(&prompt_asset_section(asset, section), true);
            assert!(prompt.contains("## TEXT"));
            let selected = select_content_sections(&prompt, &[PromptExclusion::TextAndWatermarks]);
            assert!(!selected.contains("## TEXT"));
            assert!(!selected.contains("legible text"));
            assert!(!selected.contains("legible rendered text"));
            assert!(selected.to_lowercase().contains("pose"), "{section}");
        }
    }

    #[test]
    fn shared_scene_rules_render_and_selected_categories_can_be_removed() {
        use crate::options::prompt_content::{select_content_sections, PromptExclusion::*};
        let single = render_scene_observation("intro\n{{scene_observation}}\n## OTHER\nend", true);
        let batch = render_scene_observation("{{scene_observation}}", false);
        assert!(single.contains("## APPEARANCE"));
        assert!(!batch.contains("## APPEARANCE"));
        let keys = [
            IdentifyingCharacteristics,
            ClothingAndAccessories,
            Style,
            ColorMode,
            TextAndWatermarks,
        ];
        for mask in 0..(1 << keys.len()) {
            let selected: Vec<_> = keys
                .iter()
                .enumerate()
                .filter_map(|(i, k)| (mask & (1 << i) != 0).then_some(*k))
                .collect();
            let rendered = select_content_sections(&single, &selected);
            assert!(!rendered.contains("{{scene_observation}}"));
            for (i, heading) in [
                "## APPEARANCE",
                "## CLOTHING",
                "## STYLE",
                "## COLOR",
                "## TEXT",
            ]
            .iter()
            .enumerate()
            {
                assert_eq!(rendered.contains(heading), mask & (1 << i) == 0);
            }
            for retained in [
                "visible support points",
                "## ENVIRONMENT",
                "## CAMERA",
                "## LIGHTING",
                "## OTHER\nend",
            ] {
                assert!(rendered.contains(retained));
            }
        }
    }

    /// The batch default names the field every content category is written in (Gemma 4 left
    /// clothing out when no field named it), and each `## <CATEGORY> FIELD` assignment is removed
    /// with its content exclusion, so an excluded category is never requested.
    #[test]
    fn batch_field_assignments_follow_their_content_exclusions() {
        use crate::options::prompt_content::{select_content_sections, PromptExclusion::*};
        let instruction = default_describe_instruction(IMAGE_BATCH_DESCRIBE_ASSET, None);
        assert!(instruction.contains("## FIELDS"));
        assert!(instruction.contains(
            "garments, footwear, accessories and worn or carried equipment in description"
        ));
        let assignments = [
            (ClothingAndAccessories, "## CLOTHING FIELD"),
            (Style, "## STYLE FIELD"),
            (ColorMode, "## COLOR FIELD"),
            (TextAndWatermarks, "## TEXT FIELD"),
        ];
        for (exclusion, heading) in assignments {
            assert!(instruction.contains(heading), "{heading}");
            let selected = select_content_sections(&instruction, &[exclusion]);
            assert!(!selected.contains(heading), "{heading}");
            for (_, other) in assignments.iter().filter(|(_, h)| *h != heading) {
                assert!(selected.contains(other), "{heading} removed {other}");
            }
            assert!(selected.contains("## FIELDS") && selected.contains("## OUTPUT ORGANIZATION"));
        }
        let all =
            select_content_sections(&instruction, &assignments.map(|(exclusion, _)| exclusion));
        assert!(!all.contains("in description, right after"));
        assert!(!all.contains("palette in style"));
    }

    #[test]
    fn each_model_reads_its_own_default_section() {
        let asset = "[SYSTEM]\nvision rules\n[JOYCAPTION_SYSTEM]\njoy rules\n[OUTPUT]\n{}";
        assert_eq!(default_describe_instruction(asset, None), "vision rules");
        assert_eq!(
            default_describe_instruction(asset, Some(VISION_CAPTIONER_REPO)),
            "vision rules"
        );
        assert_eq!(
            default_describe_instruction(asset, Some(JOYCAPTION_REPO)),
            "joy rules"
        );
        assert_eq!(max_describe_prompt_chars(Some(JOYCAPTION_REPO)), 3_000);
        assert_eq!(max_describe_prompt_chars(None), 32_000);
    }

    #[test]
    fn only_the_tiered_describers_have_tiers() {
        for repo in [
            QWEN38_27B_DESCRIBER_REPO,
            QWEN4_35B_A3B_DESCRIBER_REPO,
            GEMMA4_31B_DESCRIBER_REPO,
            GEMMA4_26B_A4B_DESCRIBER_REPO,
        ] {
            let big = Some(repo);
            assert_eq!(resolve_describe_tier(big, None), Ok(Some("q4")));
            assert_eq!(resolve_describe_tier(big, Some("  ")), Ok(Some("q4")));
            for tier in ["q4", "q8", "bf16"] {
                assert_eq!(resolve_describe_tier(big, Some(tier)), Ok(Some(tier)));
            }
            assert!(resolve_describe_tier(big, Some("q2")).is_err());
            // Vision Captioner-class describers: full prompt, full limit.
            assert_eq!(max_describe_prompt_chars(big), MAX_DESCRIBE_PROMPT_CHARS);
            assert_eq!(default_instruction_section(big), "SYSTEM");
        }
        assert_eq!(resolve_describe_tier(None, None), Ok(None));
        assert_eq!(resolve_describe_tier(Some(JOYCAPTION_REPO), None), Ok(None));
        assert!(resolve_describe_tier(Some(VISION_CAPTIONER_REPO), Some("q4")).is_err());
    }

    /// Every row of the table is backed by the catalog entry it names: the same tiers, and for each
    /// tier one pinned download per platform, a memory floor per backend, and the block drafts.
    #[test]
    fn every_tiered_describer_matches_its_catalog_entry() {
        for describer in TIERED_DESCRIBERS {
            let id = describer.model_id;
            assert_eq!(tiered_describer_by_id(id), Some(describer), "{id}");
            assert_eq!(tiered_describer(Some(describer.repo)), Some(describer));
            assert!(describer.tiers.contains(&describer.default_tier), "{id}");
            let entry = crate::builtin_manifests::builtin_model_entry(id)
                .unwrap_or_else(|| panic!("{id} is a builtin"));
            let downloads = entry["downloads"].as_array().expect("downloads");
            let variants: std::collections::BTreeSet<_> = downloads
                .iter()
                .filter_map(|row| row.get("variant")?.as_str())
                .collect();
            assert_eq!(variants, describer.tiers.iter().copied().collect(), "{id}");
            for tier in describer.tiers {
                for platform in ["macos", "windows", "linux"] {
                    let repo = describer
                        .tier_repo(platform, tier)
                        .unwrap_or_else(|| panic!("{id} {tier} has no {platform} row"));
                    assert!(!describer.tier_files(repo, tier).is_empty());
                    let revision = describer.tier_revision(repo, tier).expect("revision");
                    assert_eq!(revision.len(), 40, "{id} {tier} {platform}: {revision}");
                }
                for lane in ["mlx", "candle"] {
                    assert!(
                        entry[lane]["minMemoryGbByTier"][*tier].is_number(),
                        "{id} {tier} has no {lane} memory floor"
                    );
                }
            }
            let drafts = block_draft_rows(id);
            assert!(
                drafts
                    .iter()
                    .map(|row| row.repo.as_str())
                    .eq(describer.block_draft_repos.iter().copied()),
                "{id}: {drafts:?}"
            );
        }
    }

    #[test]
    fn a_refusal_names_the_tiered_describers() {
        let names = "the Qwen3.8 27B describer (huihui-ai/Huihui-Qwen3.8-27B-abliterated), \
                     the Qwen4 35B-A3B describer (aimeri/Qwen4-35B-A3B-heretic), \
                     the Gemma 4 31B describer (huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2), \
                     the Gemma 4 26B-A4B describer (huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated)";
        assert_eq!(tiered_describer_names(), names);
        let refusal = resolve_describe_tier(Some(VISION_CAPTIONER_REPO), Some("q4")).unwrap_err();
        assert!(refusal.contains(names), "{refusal}");
        assert_eq!(
            QWEN38_27B_DESCRIBER.resolve_tier(Some("q2")).unwrap_err(),
            "Unsupported describe tier \"q2\". Use one of q4, q8, bf16."
        );
    }

    /// The source a describe job is admitted against is the tier it loads: the catalog row the
    /// model-source seam selects for the job's `variant` is the re-host's tier folder on macOS and
    /// the upstream repository for full precision, never a sibling tier.
    #[test]
    fn each_qwen38_tier_selects_its_own_catalog_download() {
        use crate::model_artifacts::artifact_selection::selected_model_artifact_closure;
        use serde_json::Value;

        let entry = Value::Object(
            crate::builtin_manifests::builtin_model_entry(QWEN38_27B_DESCRIBER_MODEL_ID)
                .expect("the 27B describer is a builtin")
                .clone(),
        );
        let selected = |platform: &str, variant: Option<&str>| {
            let closure = selected_model_artifact_closure(&entry, platform, variant);
            let downloads = closure["downloads"].as_array().expect("downloads").clone();
            assert_eq!(downloads.len(), 1, "{platform} {variant:?}: {downloads:?}");
            (
                downloads[0]["repo"].as_str().expect("repo").to_owned(),
                downloads[0]["files"]
                    .as_array()
                    .expect("files")
                    .iter()
                    .map(|file| file.as_str().expect("file").to_owned())
                    .collect::<Vec<_>>(),
            )
        };
        // Each engine stores a quantised tier in its own format, so each platform selects its
        // engine's re-host: the repository the worker on that platform loads from.
        for (platform, rehost) in [
            ("macos", QWEN38_27B_DESCRIBER_MLX_REPO),
            ("windows", QWEN38_27B_DESCRIBER_CANDLE_REPO),
            ("linux", QWEN38_27B_DESCRIBER_CANDLE_REPO),
        ] {
            for tier in ["q4", "q8"] {
                let (repo, files) = selected(platform, Some(tier));
                assert_eq!(repo, rehost, "{platform} {tier}");
                // The shipped tiers are the fully quantized `q4-full/` and `q8-full/` folders
                // (SW-7202); the plain `q4/` / `q8/` folders stay in the re-host for older pins.
                let folder = QWEN38_27B_DESCRIBER
                    .tier_dir(rehost, tier)
                    .expect("a quantised row names its folder");
                assert_eq!(folder, format!("{tier}-full"), "{platform} {tier}");
                // Every file of the tier's folder, named one by one (never a `<folder>/*` glob,
                // which one file satisfies), the list every install check requires. The MLX
                // folder holds one `model.safetensors`; the Candle folder is sharded like its
                // bf16 source (candle-llm `prepare_snapshot` keeps each source shard), so its row
                // names the index and the shard glob the index is checked against.
                let weights: &[&str] = if rehost == QWEN38_27B_DESCRIBER_MLX_REPO {
                    &["model.safetensors"]
                } else {
                    &["model.safetensors.index.json", "model-*.safetensors"]
                };
                let expected = [
                    "config.json",
                    "generation_config.json",
                    "chat_template.jinja",
                    "tokenizer.json",
                    "tokenizer_config.json",
                ]
                .iter()
                .chain(weights)
                .map(|name| format!("{folder}/{name}"))
                .collect::<Vec<_>>();
                assert_eq!(files, expected, "{platform} {tier}");
                assert_eq!(files, QWEN38_27B_DESCRIBER.tier_files(rehost, tier));
                // Each tier is pinned to one exact revision of its re-host.
                let revision = QWEN38_27B_DESCRIBER
                    .tier_revision(rehost, tier)
                    .expect("a pinned revision");
                assert!(
                    revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit()),
                    "{platform} {tier}: {revision}"
                );
            }
            assert_eq!(
                selected(platform, Some("bf16")).0,
                QWEN38_27B_DESCRIBER_REPO,
                "{platform}"
            );
            // A request without a variant gets the default tier's row, the tier the job
            // defaults to.
            assert!(
                selected(platform, None)
                    .1
                    .iter()
                    .all(|file| file
                        .starts_with(&format!("{QWEN38_27B_DESCRIBER_DEFAULT_TIER}-full/"))),
                "{platform}"
            );
            // Every tier in the request vocabulary has a row.
            for tier in QWEN38_27B_DESCRIBER_TIERS {
                let closure = selected_model_artifact_closure(&entry, platform, Some(tier));
                assert_eq!(closure["downloads"][0]["variant"], tier, "{platform}");
            }
        }
    }

    /// Qwen4 is an image describer only: each of its tiers selects its own folder of the platform's
    /// repository, and its one draft is RadixArk's own repository (it declares no licence, so
    /// SceneWorks must not re-host it).
    #[test]
    fn each_qwen4_tier_selects_its_own_catalog_download() {
        use crate::model_artifacts::artifact_selection::selected_model_artifact_closure;

        let entry = Value::Object(
            crate::builtin_manifests::builtin_model_entry(QWEN4_35B_A3B_DESCRIBER_MODEL_ID)
                .expect("the Qwen4 describer is a builtin")
                .clone(),
        );
        for (platform, repo) in [
            ("macos", "SceneWorks/qwen4-35b-a3b-heretic-mlx"),
            ("windows", "SceneWorks/qwen4-35b-a3b-heretic-candle"),
            ("linux", "SceneWorks/qwen4-35b-a3b-heretic-candle"),
        ] {
            for tier in QWEN4_35B_A3B_DESCRIBER.tiers {
                let closure = selected_model_artifact_closure(&entry, platform, Some(tier));
                let rows = closure["downloads"].as_array().expect("downloads");
                assert_eq!(rows.len(), 1, "{platform} {tier}: {rows:?}");
                assert_eq!(rows[0]["repo"], repo, "{platform} {tier}");
                assert_eq!(rows[0]["variant"], *tier, "{platform} {tier}");
                assert_eq!(
                    QWEN4_35B_A3B_DESCRIBER.tier_dir(repo, tier).as_deref(),
                    Some(*tier),
                    "{platform}: every file of a tier is in that tier's folder"
                );
            }
        }
        let drafts = block_draft_rows(QWEN4_35B_A3B_DESCRIBER_MODEL_ID);
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].repo, "SceneWorks/qwen4-35b-a3b-dflash2-domain");
        assert_eq!(
            drafts[0].revision,
            "8852177e00438f39fcfeffd6f6c391ac6f9a0633"
        );
    }

    /// SW-F397: both Gemma 4 describers select only their own tier folder on each OS, declare a
    /// 560 soft-token image budget (D2), and ship only the 31B assistant soft co-requisite.
    #[test]
    fn each_gemma4_tier_selects_its_own_catalog_download_and_soft_token_budget() {
        use crate::model_artifacts::artifact_selection::selected_model_artifact_closure;

        assert_eq!(QWEN38_27B_DESCRIBER.image_soft_token_budget, None);
        assert_eq!(QWEN4_35B_A3B_DESCRIBER.image_soft_token_budget, None);
        assert_eq!(GEMMA4_31B_DESCRIBER.image_soft_token_budget, Some(560));
        assert_eq!(GEMMA4_26B_A4B_DESCRIBER.image_soft_token_budget, Some(560));

        for (describer, mlx_repo, candle_repo) in [
            (
                &GEMMA4_31B_DESCRIBER,
                "SceneWorks/gemma-4-31b-it-abliterated-v2-mlx",
                "SceneWorks/gemma-4-31b-it-abliterated-v2-candle",
            ),
            (
                &GEMMA4_26B_A4B_DESCRIBER,
                "SceneWorks/gemma-4-26b-a4b-it-abliterated-mlx",
                "SceneWorks/gemma-4-26b-a4b-it-abliterated-candle",
            ),
        ] {
            let entry = Value::Object(
                crate::builtin_manifests::builtin_model_entry(describer.model_id)
                    .unwrap_or_else(|| panic!("{} is a builtin", describer.model_id))
                    .clone(),
            );
            for (platform, repo) in [
                ("macos", mlx_repo),
                ("windows", candle_repo),
                ("linux", candle_repo),
            ] {
                for tier in describer.tiers {
                    let closure = selected_model_artifact_closure(&entry, platform, Some(tier));
                    let rows = closure["downloads"].as_array().expect("downloads");
                    assert_eq!(
                        rows.len(),
                        1,
                        "{} {platform} {tier}: {rows:?}",
                        describer.model_id
                    );
                    assert_eq!(
                        rows[0]["repo"], repo,
                        "{} {platform} {tier}",
                        describer.model_id
                    );
                    assert_eq!(
                        rows[0]["variant"], *tier,
                        "{} {platform} {tier}",
                        describer.model_id
                    );
                    assert_eq!(
                        describer.tier_dir(repo, tier).as_deref(),
                        Some(*tier),
                        "{} {platform}: every file of a tier is in that tier's folder",
                        describer.model_id
                    );
                }
            }
        }
        let drafts_31b = block_draft_rows(GEMMA4_31B_DESCRIBER_MODEL_ID);
        assert_eq!(drafts_31b.len(), 1);
        assert_eq!(drafts_31b[0].repo, GEMMA4_31B_ASSISTANT_DRAFT_REPO);
        assert_eq!(
            drafts_31b[0].revision,
            "627c5ec1458b9086b841a91e0512fd31fd2fbbf1"
        );
        assert!(block_draft_rows(GEMMA4_26B_A4B_DESCRIBER_MODEL_ID).is_empty());
    }

    /// A shard glob is satisfied only by every shard the index in the glob's own folder names:
    /// a torn sharded tier (one shard of two) and a shard beside no index are not installed.
    #[test]
    fn a_sharded_tier_holds_only_when_every_indexed_shard_is_in_its_folder() {
        let snapshot = tempfile::tempdir().expect("snapshot dir");
        let root = snapshot.path();
        let files = [
            "q4-full/config.json",
            "q4-full/model.safetensors.index.json",
            "q4-full/model-*.safetensors",
        ]
        .map(str::to_owned);
        std::fs::create_dir_all(root.join("q4-full")).expect("tier folder");
        std::fs::write(root.join("q4-full/config.json"), "{}").expect("config");
        std::fs::write(root.join("q4-full/model-00001-of-00002.safetensors"), "").expect("shard 1");
        // A shard but no index: not installed.
        assert!(!tier_snapshot_holds(root, &files));
        std::fs::write(
            root.join("q4-full/model.safetensors.index.json"),
            serde_json::json!({ "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }})
            .to_string(),
        )
        .expect("index");
        // The index names a shard that is missing: torn.
        assert!(!tier_snapshot_holds(root, &files));
        // The missing shard at the snapshot root does not count for the folder's index.
        std::fs::write(root.join("model-00002-of-00002.safetensors"), "").expect("stray shard");
        assert!(!tier_snapshot_holds(root, &files));
        std::fs::write(root.join("q4-full/model-00002-of-00002.safetensors"), "").expect("shard 2");
        assert!(tier_snapshot_holds(root, &files));
        let index = |weight_map: serde_json::Value| {
            std::fs::write(
                root.join("q4-full/model.safetensors.index.json"),
                serde_json::json!({ "weight_map": weight_map }).to_string(),
            )
            .expect("index");
        };
        // A non-string `weight_map` value is not a usable index, even beside every real shard.
        index(serde_json::json!({
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
            "c": 7,
        }));
        assert!(!tier_snapshot_holds(root, &files));
        // A shard name that escapes the folder (`../`) is never held, though the file it names
        // exists at the snapshot root.
        index(serde_json::json!({
            "a": "model-00001-of-00002.safetensors",
            "b": "../model-00002-of-00002.safetensors",
        }));
        assert!(!tier_snapshot_holds(root, &files));
        index(serde_json::json!({
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        }));
        assert!(tier_snapshot_holds(root, &files));
        // A named file still has to be present.
        std::fs::remove_file(root.join("q4-full/config.json")).expect("drop config");
        assert!(!tier_snapshot_holds(root, &files));
    }

    #[test]
    fn a_fit_to_limit_is_the_declared_prompt_token_count_only() {
        use serde_json::json;
        let declared = json!({ "image": { "maxPromptTokens": 1024 } });
        assert_eq!(prompt_token_limit(&declared), Some(1024));
        for undeclared in [
            json!({}),
            json!({ "image": {} }),
            json!({ "image": { "maxPromptTokens": 0 } }),
            json!({ "image": { "maxPromptTokens": "1024" } }),
        ] {
            assert_eq!(prompt_token_limit(&undeclared), None, "{undeclared}");
        }
    }

    #[test]
    fn an_estimated_count_keeps_a_margin_and_the_word_target_obeys_both_bounds() {
        assert_eq!(condense_token_bound(1024, true), 1024);
        assert_eq!(condense_token_bound(1024, false), 870);
        assert_eq!(condense_char_bound(), 3_992);
        // Krea 2: the 4,000-character route limit binds before 1,024 tokens of English.
        assert_eq!(condense_word_target(1024, condense_char_bound(), 0), 598);
        // Eight label mentions reserve 320 characters (and 64 tokens) for their filled-in values.
        assert_eq!(condense_word_target(1024, condense_char_bound(), 8), 550);
        // A small token context binds before the character limit.
        assert_eq!(condense_word_target(128, condense_char_bound(), 0), 86);
        assert!(describer_condenses(Some(VISION_CAPTIONER_REPO)));
        assert!(describer_condenses(None));
        // The Qwen3.8 27B is a Vision Captioner-class describer: it condenses on its own model.
        assert!(describer_condenses(Some(QWEN38_27B_DESCRIBER_REPO)));
        assert!(!describer_condenses(Some(JOYCAPTION_REPO)));
    }

    /// SW-7204: both Qwen3.8-27B entries ship the two block drafts at pinned revisions, DFlash2
    /// first; the 4-bit tier runs a 4-bit draft and every other tier an 8-bit one.
    #[test]
    fn both_qwen38_entries_ship_the_block_drafts_in_preference_order() {
        for model_id in [
            QWEN38_27B_DESCRIBER_MODEL_ID,
            crate::contracts::MINIMAX_H3_IMAGE_PE_MODEL_ID,
        ] {
            let rows = block_draft_rows(model_id);
            let repos: Vec<&str> = rows.iter().map(|row| row.repo.as_str()).collect();
            assert_eq!(repos, QWEN38_27B_BLOCK_DRAFT_REPOS, "{model_id}");
            for row in &rows {
                assert_eq!(row.revision.len(), 40, "{model_id} pins {}", row.repo);
                assert!(row.files.iter().any(|file| file == "config.json"));
                assert!(row.files.iter().any(|file| file == "model.safetensors"));
            }
        }
        assert!(block_draft_rows("not_a_model").is_empty());
        let precision = |tier| QWEN38_27B_DESCRIBER.block_draft_precision(tier);
        assert_eq!(precision(Some("q4")), "q4");
        assert_eq!(precision(Some("q8")), "q8");
        assert_eq!(precision(Some("bf16")), "q8");
        assert_eq!(precision(None), "q8");
    }

    #[test]
    fn pose_follows_description_and_the_other_six_keep_their_order() {
        assert_eq!(
            DESCRIBE_FIELDS,
            [
                "description",
                "pose",
                "style",
                "camera",
                "composition",
                "lighting",
                "environment"
            ]
        );
    }
}
