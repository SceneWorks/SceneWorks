//! YuE lyrics2song memory admission (sc-19386, epic 19373).
//!
//! YuE is the first tiered, staged, autoregressive model on the candle audio lane, which until now
//! had no worker-side memory gate at all (its other models carry only the web's advisory
//! `candle.minMemoryGb` blanket). This module prices one render before anything loads and refuses
//! a request that cannot fit with the reason stated. It is deliberately NOT routed through the
//! shared image memory ladder (`memory_strategy` / `candle_memory_strategy`), which is image-lane
//! only by construction.
//!
//! ## The estimate: max over stages, plus what the request asks for
//!
//! `candle-audio-yue` loads one stage at a time and releases it before the next loads (its engine
//! drops stage 1 before stage 2 loads, and both LMs before the codec and vocoders), so the floor is
//! the LARGEST single stage residency, never the sum:
//!
//! * **stage 1** — the 7B Llama at the selected tier, its KV cache and its per-layer attention
//!   workspace ([`stage1_attention_workspace_bytes`]). The cache holds the whole segment history
//!   (prompt blocks + every generated codebook-0 token and each segment's closing `<EOA>`),
//!   batch-of-2 under CFG, sized once to the render bound and capped at the checkpoint's 16 384
//!   positions. So it scales with `n_segments × (max_new_tokens_per_segment + 1)` until that cap —
//!   `n_segments` being what the engine actually renders, `min(requested, lyric sections)`
//!   ([`lyric_section_count`]).
//! * **stage 2** — the 1B Llama at the SAME tier (the manifest's per-tier `stage2` coRequisite)
//!   plus a preallocated static KV cache for a batch of up to four 300-frame chunks.
//! * **codec** — xcodec, both Vocos decoders and the HuBERT branch (the ICL encoder), stored and run
//!   in f32 at every tier (the approved R2 carve-out). The whole `xcodec` component is an upper
//!   bound for each of the codec, vocoder and ICL-encoder stages, which load separately.
//!
//! Weight bytes come from the manifest's per-tier `estimatedSizeBytes` (the pre-quantized on-disk
//! tier IS the resident set: GGML q4/q8 blocks load as stored, bf16 loads as bf16 on the GPU
//! backends, and the xcodec safetensors are already f32). The architecture constants below are the
//! upstream `config.json` of `m-a-p/YuE-s1-7B-anneal-*` and `m-a-p/YuE-s2-1B-general`, and the
//! schedule constants are `candle-audio-yue`'s. The KV element is bf16: candle-llm's compute dtype
//! on CUDA and Metal, the only lanes this gate has a budget for.
//!
//! ## The Metal (unified-memory) envelope — measured, sc-19387
//!
//! The analytic stages above are what a device allocator that frees on drop would hold. On Apple
//! silicon the whole process footprint is the budget, and the epic's terminal campaign measured it
//! through the real API + worker job path (M-series, candle-Metal, inference @ d5b18019b, the kernel's
//! lifetime-max `phys_footprint` of a fresh worker per render; raw captures in the sc-19387 PR). The
//! analytic figure under-priced every measured shape — q4 default 5.7 GiB priced vs 8.5 GiB measured,
//! a 218 s song 7.8 GiB vs 32.2 GiB — for four reasons, each priced on [`YueLane::Unified`] only:
//!
//! * **load transient** — loading a GGML q4/q8 checkpoint holds the host bytes and the Metal copy at
//!   once: the stage-1 load peaks at ~2.01× its weights (bf16 safetensors: ~1.22×; priced 2.05× / 1.25×)
//!   ([`UNIFIED_QUANTIZED_LOAD_FACTOR`], [`UNIFIED_BF16_LOAD_FACTOR`]).
//! * **allocator envelope** — candle's Metal allocator rounds every buffer up to a power of two and
//!   keeps freed buffers pooled until the next command-buffer flush, so a stage's non-weight working
//!   set (KV + attention workspace, incl. the smart-context re-prefill) runs up to ~1.9× the analytic
//!   figure ([`UNIFIED_WORKSPACE_ENVELOPE`]), and a released stage leaves a residue that the next stage
//!   stacks on ([`UNIFIED_STAGE1_RESIDUE`], and the ICL encoder's whole phase).
//! * **ICL encode** — the reference encoder runs over the WHOLE clip (HuBERT attends globally), so its
//!   phase grows with the clip, not the window ([`unified_icl_encoder_bytes`]); the job prices the
//!   window end before it touches the clip and re-prices the decoded clip before any weights load.
//! * **codec decode** — since inference 1744de6e xcodec and both Vocos upsamplers decode in
//!   [`DECODE_CHUNK_FRAMES`]-frame chunks with receptive-field context, so the network activations are
//!   bounded by ONE chunk window, independent of song length; what still grows with the song is the
//!   whole-song host arrays (embeddings, 16 kHz waves, 44.1 kHz stems, the splice) and their pooled
//!   device copies ([`unified_codec_activation_bytes`]). The decode stage now peaks near 2–3 GiB and
//!   no longer binds any request the API admits.
//!
//! [`YueLane::Dedicated`] (CUDA) prices the analytic device residency — cudarc neither rounds to pow2
//! nor holds a host copy in VRAM — with two measured terms: cudarc's caching pool reserves a little
//! above what is live, so each stage's non-weight working set (KV + attention workspace) is priced
//! with [`DEDICATED_POOL_ENVELOPE`]; and stage 2 holds a per-tier non-KV working set (dequantization
//! scratch, pool slack) priced by [`CUDA_STAGE2_NON_KV_WORKING_SET_GIB`]. Calibrated by the sc-19387 CUDA capture (inference#1083, run
//! 36258288357, RTX PRO 6000 Blackwell, `candle-audio-yue/tests/cuda_memory_real_weights.rs`, the
//! Metal campaign's request shapes): the analytic stage-1 / stage-2 / codec figures each cover their
//! phase's pool peak, and the render's floor plus the dedicated-VRAM reserve
//! ([`crate::fit_gate::dedicated_vram_reserve`], 2.0 GB — it covers the ~0.6 GiB CUDA context,
//! cuBLAS and module images that nvidia-smi counts on top of the pool) covers the nvidia-smi peak by
//! ≥ 1.1× in every case (`every_measured_cuda_render_is_covered`). The ICL encoder and codec pools
//! are freed on CUDA before the LM stages run, so the Dedicated lane carries no residue terms.
//!
//! ## How this relates to the engine's own admission
//!
//! candle-llm admits each LM *load* (`LlamaProvider::load`) against LIVE available memory — the
//! weights only; YuE's KV caches and attention workspace are allocated outside `generate`, so the
//! engine never prices them. This gate prices the whole render and runs first:
//!
//! * **Apple silicon** — capacity: the GPU's recommended working set
//!   (`recommendedMaxWorkingSetSize`), not `hw.memsize`. A render that cannot fit it is refused
//!   here, once; one that fits but not the memory free at this moment is admitted here and refused
//!   by the engine's live load check — one refusal either way.
//! * **CUDA** — live free VRAM plus the dedicated-VRAM reserve, with the same evict-then-reclaim
//!   every candle image lane runs (`image_jobs::base::gate_with_evict_reclaim`): when the raw
//!   reading refuses but crediting the cached generator's pool (`vram_gate::reclaimable_pool_gb`,
//!   clamped to the card total like `vram_gate::with_reclaimable`) admits, the cached generator is
//!   evicted and the render admitted. A refusal says which case it is — the card is too small
//!   (floor + reserve > total), or VRAM is held by another process or model right now. Because this
//!   gate prices a superset of the engine's figure against the same free reading, the engine's
//!   weights-only load check never refuses what this gate admitted for capacity.
//!
//! No live budget (no NVIDIA reading, a CPU host) admits: the gate never blocks without evidence,
//! the same contract as [`crate::fit_gate::FitDecision::Unknown`], and the engine's load admission
//! still stands behind it.

use serde_json::Value;

use crate::fit_gate::BYTES_PER_GIB;
use crate::WorkerError;

/// The manifest `family` every YuE entry declares.
pub(crate) const YUE_FAMILY: &str = "yue";

/// Stage-1 `config.json`: `num_hidden_layers`.
const STAGE1_LAYERS: u64 = 32;
/// Stage-1 `config.json`: `num_attention_heads` (query heads).
const STAGE1_HEADS: u64 = 32;
/// Stage-1 `config.json`: `num_key_value_heads` (GQA).
const STAGE1_KV_HEADS: u64 = 4;
/// Stage-1 head dim: `hidden_size / num_attention_heads` = 4096 / 32.
const STAGE1_HEAD_DIM: u64 = 128;
/// Stage-1 `config.json`: `max_position_embeddings` — the smart context never lets the cache
/// outgrow it.
const STAGE1_CONTEXT: u64 = 16_384;
/// candle-llm's eager-attention query tile (`primitives/attention.rs:60`
/// `EAGER_ATTN_QUERY_CHUNK_SIZE`).
const ATTN_QUERY_CHUNK: u64 = 256;
/// candle-audio-yue's stage-1 prefill chunk (`stage1/lm.rs:59` `PREFILL_CHUNK`) — the query width
/// of the CFG additive mask.
const STAGE1_PREFILL_CHUNK: u64 = 512;

/// Stage-2 `config.json`: `num_hidden_layers`.
const STAGE2_LAYERS: u64 = 32;
/// Stage-2 `config.json`: `num_key_value_heads` (no GQA: 16 of 16).
const STAGE2_KV_HEADS: u64 = 16;
/// Stage-2 head dim: 2048 / 16.
const STAGE2_HEAD_DIM: u64 = 128;
/// Stage-2 `config.json`: `num_attention_heads` (16 × 128 = 2048).
const STAGE2_HEADS: u64 = 16;
/// `candle_audio_yue::stage2::CHUNK_FRAMES` — 6 s at 50 frames/s.
const STAGE2_CHUNK_FRAMES: u64 = 300;
/// `candle_audio_yue::stage2::DEFAULT_BATCH_SIZE` — full chunks decoded together.
const STAGE2_BATCH: u64 = 4;
/// Codebooks per frame (`tokens::NUM_CODEBOOKS`).
const NUM_CODEBOOKS: u64 = 8;

/// bf16 KV element (candle-llm's GPU compute dtype).
const KV_ELEMENT_BYTES: u64 = 2;

/// `candle_audio_yue::config::DEFAULT_SEGMENTS`.
const DEFAULT_SEGMENTS: u32 = 2;
/// `DecodeConfig::default().max_new_tokens`.
const DEFAULT_MAX_NEW_TOKENS: u32 = 3_000;
/// Fixed prompt framing (instruction line, `[Genre]` header, SOA/EOA) — an allowance on top of the
/// text bytes.
const PROMPT_HEAD_TOKENS: u64 = 64;
/// Per-segment framing tokens (`[start_of_segment]`, `[end_of_segment]`, SOA/stage markers).
const PROMPT_SEGMENT_TOKENS: u64 = 32;
/// The default ICL window end (upstream `prompt_end_time`, 30 s, whatever the start).
const ICL_DEFAULT_END_SECS: f64 = 30.0;
/// Codebook-0 frames per second per reference track (`tokens::FRAMES_PER_SECOND`); a `dual`
/// reference interleaves two tracks (vocal + instrumental) per frame, a `single` mix one.
const ICL_FRAMES_PER_SEC: f64 = 50.0;

/// xcodec output samples per codec frame: the DAC decoder's upsample rates `[8, 5, 4, 2]`
/// (`candle_audio_yue::codec::DECODER_RATES`), 50 frames/s → 16 kHz.
const CODEC_SAMPLES_PER_FRAME: u64 = 320;
/// Codec frames per second of audio (`tokens::FRAMES_PER_SECOND`).
const CODEC_FRAMES_PER_SEC: f64 = 50.0;
/// Bytes per output sample of the codec decoder's widest activation: 64 channels × f32 at 16 kHz
/// (equivalently 128 ch at 8 kHz) — the last blocks of `DacDecoder(256, 1024, [8, 5, 4, 2])`.
const CODEC_WIDEST_BYTES_PER_SAMPLE: u64 = 64 * 4;

// ---- Metal (unified-memory) envelope, measured by sc-19387 (see the module doc). Each constant covers
// every captured phase with a margin for what one machine/driver cannot show; the captured values
// are pinned against the formula in `every_measured_metal_render_is_covered`.

/// Stage-1 load peak ÷ weights for a GGML q4/q8 checkpoint (measured 2.010 q4, 2.007 q8; ~2% margin
/// because every capture ran on one Mac and one Metal driver).
const UNIFIED_QUANTIZED_LOAD_FACTOR: f64 = 2.05;
/// Stage-1 load peak ÷ weights for the bf16 safetensors shards (measured 1.215; same margin).
const UNIFIED_BF16_LOAD_FACTOR: f64 = 1.25;
/// Measured non-weight stage-1 working set ÷ the analytic KV + attention workspace (max measured
/// 1.89, at the 16 384-position cap with a 12 000-token ICL prefill, q8).
const UNIFIED_WORKSPACE_ENVELOPE: f64 = 2.0;
/// Fraction of the stage-1 weights still pooled when stage 2 runs (measured ≤ 0.55).
const UNIFIED_STAGE1_RESIDUE: f64 = 0.6;
/// ICL encoder phase: a fixed part (xcodec encoder + HuBERT weights and chunk working set) …
const UNIFIED_ICL_ENCODER_BASE_BYTES: f64 = 1.9 * BYTES_PER_GIB;
/// … plus a per-second-of-clip part (HuBERT's global attention keys and the clip's features) —
/// measured 2.49 GiB for a 60 s dual reference, 4.14 GiB for a 218 s one.
const UNIFIED_ICL_ENCODER_BYTES_PER_SEC: f64 = 0.011 * BYTES_PER_GIB;
// ---- Dedicated (CUDA) lane, measured by the sc-19387 CUDA capture (see the module doc).

/// cudarc's caching pool: reserved ÷ used at the render peak was 1.014–1.034 over the 12 CUDA
/// captures; the stage phases' pool peaks sit 0–3% above the analytic KV + workspace. Priced as a
/// 5% envelope on each stage's non-weight working set (the weights load as sized: measured 4.19 /
/// 6.78 / 11.62 GiB pool vs 4.19 / 6.77 / 11.60 GiB q4 / q8 / bf16 files).
const DEDICATED_POOL_ENVELOPE: f64 = 1.05;
/// CUDA stage-2 non-KV working set, per tier (GiB): what the stage-2 phase held above its weights,
/// its static KV cache and the prefill tile — dequantization scratch and cudarc pool slack, not
/// attention. Measured (run 36258288357, the phase's max of nvidia-smi / device − 0.6 GiB context /
/// pool reserved, less weights + KV): up to 0.27 q4, 0.30 q8, 0.13 bf16; priced with the envelope's
/// 5% margin. CUDA-scoped: Metal's stage 2 is priced by its own measured terms.
const CUDA_STAGE2_NON_KV_WORKING_SET_GIB: [(YueTier, f64); 3] = [
    (YueTier::Q4, 0.29),
    (YueTier::Q8, 0.32),
    (YueTier::Bf16, 0.14),
];

// ---- Codec decode (chunked, inference 1744de6e). Everything the decode stage prices lives here and in
// [`unified_codec_activation_bytes`].

/// `candle_audio_yue::codec::DECODE_CHUNK_FRAMES`: codec frames (5 s) per xcodec / Vocos chunk.
const DECODE_CHUNK_FRAMES: u64 = 250;
/// `candle_audio_yue::codec::DECODER_CONTEXT_FRAMES`: xcodec context frames on each side of a chunk.
/// The widest decode activation is xcodec's DAC decoder at 64 ch × 320 samples per frame (f32) over
/// the 250 + 2 × 12 = 274-frame window ≈ 22.4 MB → a 32 MiB buffer. (Vocos' 31-frame context does
/// not matter here: Vocos runs at frame rate, so its activations are small.)
const XCODEC_CONTEXT_FRAMES: u64 = 12;
/// Decode-phase activations, in 32 MiB-bucket units of the widest window. A fit (intercept ≈ 11 over
/// the chunked captures, together with the two terms below), priced at 16 and physically: one k7
/// `conv1d_im2col` buffer on Metal — [87 680 × 448] f32 = 157 MB → the 256 MiB bucket = 8 units —
/// plus ≤ 8 widest-activation buffers of the 274-frame window (input, matmul output, the
/// transpose-contiguous copy, the residual). Raising `DECODE_CHUNK_FRAMES` past ~468 frames pushes
/// that im2col buffer into the 512 MiB bucket, so this constant must be re-derived with it.
const UNIFIED_CODEC_ACTIVATION_TENSORS: u64 = 16;
/// Fraction of the stage-2 weights still pooled while the decode runs (the decode-phase peak rises
/// with the tier: at ~205 s, q8 +0.17 GiB and bf16 +0.63 GiB over q4, i.e. 0.22–0.29 of the extra
/// stage-2 weights); priced at 0.35.
const UNIFIED_STAGE2_RESIDUE: f64 = 0.35;
/// Decode-phase bytes per second of song that still scale with length: the enumerated whole-song
/// host arrays — 2 × 1024-d f32 embeddings (204.8 KB/s each), 2 × 16 kHz f32 waves (64 KB/s each),
/// 2 Vocos stems + 3 splice outputs + 1 splice resample at 44.1 kHz f32 (176.4 KB/s each), 1.52 MiB/s
/// in all — plus their pooled device-side copies. Measured slope of the decode-phase peak across the
/// chunked captures (60 / 63 / 89 / 218 s, q4): ~5.1 MiB/s; priced at 5.6 MiB/s. With the chunk and
/// stage-2 residue terms, every captured decode phase (all 8 chunked re-captures) is covered by
/// ≥ 1.13× measured; the test asserts ≥ 1.1×.
const UNIFIED_CODEC_BYTES_PER_SONG_SEC: u64 = 5_872_026; // 5.6 MiB

/// The LM tier both stage 1 and stage 2 load at (epic R2).
pub(crate) use crate::fit_gate::AudioWeightTier as YueTier;

/// Lyric sections the engine renders at most one segment each: the count of
/// `candle_audio_yue::tokenizer::split_lyrics` matches — the reference `split_lyrics`
/// `re.findall(r"\[(\w+)\](.*?)(?=\[|\Z)", lyrics, re.DOTALL)`, ported there (and here) as
/// `\[([\p{L}\p{N}_]+)\]([^\[]*)` because Python's Unicode `\w` is exactly `[\p{L}\p{N}_]` and a lazy
/// `.*?` up to the next `[` is `[^\[]*`. The engine renders `min(segments, sections)`
/// (`engine.rs`: `prompt.segments.len().min(req.segments)`).
pub(crate) fn lyric_section_count(lyrics: &str) -> usize {
    static SECTION: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    SECTION
        .get_or_init(|| {
            regex::Regex::new(r"\[([\p{L}\p{N}_]+)\]([^\[]*)").expect("section pattern compiles")
        })
        .find_iter(lyrics)
        .count()
}

/// What the audio job resolved for a YuE render — the sc-19384 `AudioRequest` fields and its own
/// tier resolution (`resolve_audio_tier`), passed in rather than re-parsed so the gate prices
/// exactly the render the job will run.
#[derive(Clone, Copy, Debug)]
pub(crate) struct YueRequestFacts<'a> {
    /// The tier `resolve_audio_tier` picked (`None` ⇒ the entry declares no tiers: fail closed).
    pub tier: Option<YueTier>,
    pub segments: Option<u32>,
    pub max_new_tokens: Option<u32>,
    /// The top-level guidance the job sends (`AudioRequest::effective_guidance`): `None` ⇒ the
    /// 1.5 / 1.2 CFG schedule, `<= 1` ⇒ CFG off, `> 1` ⇒ on (the engine's `map_request`).
    pub guidance: Option<f32>,
    pub icl_mode: Option<&'a str>,
    pub icl_start_secs: Option<f32>,
    pub icl_end_secs: Option<f32>,
    /// Length of the decoded ICL reference clip, once the job has decoded it (`None` before: the
    /// window end stands in, the shortest clip the window admits). The encoder runs over the WHOLE
    /// clip, so the second, post-decode pricing uses this.
    pub icl_clip_secs: Option<f64>,
    /// Genre tags.
    pub prompt: &'a str,
    pub lyrics: &'a str,
}

/// The ICL reference block the stage-1 prompt head carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct IclPricing {
    /// 1 for a `single` mix, 2 for a `dual` vocal + instrumental pair (interleaved per frame).
    pub tracks: u64,
    pub start_secs: f64,
    pub end_secs: f64,
    /// The clip the encoder runs over: the decoded clip's length, else the window end.
    pub clip_secs: f64,
    /// Whether `clip_secs` is the decoded clip (the post-decode pricing) rather than the stand-in.
    pub clip_decoded: bool,
}

impl IclPricing {
    fn window_secs(&self) -> f64 {
        (self.end_secs - self.start_secs).max(0.0)
    }

    fn tokens(&self) -> u64 {
        (self.window_secs() * ICL_FRAMES_PER_SEC).ceil() as u64 * self.tracks
    }
}

/// The request facts the estimate depends on.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct YueRenderShape {
    pub tier: YueTier,
    /// Lyric segments the engine will render: `min(requested, lyric sections)`, at least 1.
    pub segments: u32,
    /// Stage-1 token budget per segment.
    pub max_new_tokens: u32,
    /// Classifier-free guidance on ⇒ stage 1 decodes batch-of-2 under an additive mask.
    pub cfg: bool,
    /// Upper bound on the stage-1 prompt tokens (every sentencepiece token covers at least one byte,
    /// so a byte count bounds the token count), including the ICL block.
    pub prompt_tokens: u64,
    /// The ICL reference block, when the job carries an `iclMode`.
    pub icl: Option<IclPricing>,
}

impl YueRenderShape {
    /// Price the render the job resolved. `None` when the tier is unknown (fail closed upstream).
    /// The ICL window is `(iclStartSecs or 0) .. (iclEndSecs or 30)` — an absent end is upstream's
    /// default `prompt_end_time` of 30 s whatever the start (the API refuses start >= end).
    pub(crate) fn new(facts: &YueRequestFacts<'_>) -> Option<Self> {
        let tier = facts.tier?;
        let requested = facts.segments.unwrap_or(DEFAULT_SEGMENTS);
        let sections = u32::try_from(lyric_section_count(facts.lyrics)).unwrap_or(u32::MAX);
        let segments = requested.min(sections).max(1);
        let max_new_tokens = facts.max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);
        let cfg = facts.guidance.is_none_or(|g| g > 1.0);
        let icl = facts
            .icl_mode
            .map(|mode| mode.trim().to_lowercase())
            .filter(|mode| !mode.is_empty())
            .map(|mode| {
                let end_secs = facts.icl_end_secs.map_or(ICL_DEFAULT_END_SECS, f64::from);
                IclPricing {
                    // `single` is one mix track; `dual` (and anything the job refuses anyway) two.
                    tracks: if mode == "single" { 1 } else { 2 },
                    start_secs: f64::from(facts.icl_start_secs.unwrap_or(0.0)).max(0.0),
                    end_secs,
                    clip_secs: facts.icl_clip_secs.unwrap_or(end_secs).max(0.0),
                    clip_decoded: facts.icl_clip_secs.is_some(),
                }
            });
        // The head carries the genre tags, the whole lyric sheet and the ICL block; every segment
        // block repeats its own section's lyrics — so the lyrics count twice.
        let prompt_tokens = PROMPT_HEAD_TOKENS
            + facts.prompt.len() as u64
            + 2 * facts.lyrics.len() as u64
            + PROMPT_SEGMENT_TOKENS * u64::from(segments)
            + icl.map_or(0, |icl| icl.tokens());
        Some(Self {
            tier,
            segments,
            max_new_tokens,
            cfg,
            prompt_tokens,
            icl,
        })
    }
}

/// Which stage binds the floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum YueStage {
    Stage1,
    Stage2,
    Codec,
}

impl YueStage {
    fn label(self) -> &'static str {
        match self {
            Self::Stage1 => "the 7B stage-1 LM",
            Self::Stage2 => "the 1B stage-2 LM",
            Self::Codec => "the xcodec/Vocos decode",
        }
    }
}

/// Which memory the budget describes, and so which envelope the estimate prices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum YueLane {
    /// Apple silicon: the process footprint in unified memory, candle-Metal's allocator envelope
    /// included (measured, sc-19387).
    Unified,
    /// A dedicated-VRAM card (CUDA): the analytic device residency.
    Dedicated,
}

/// The priced render: each stage's residency and the floor (their max). The `unified_*` terms are
/// zero on [`YueLane::Dedicated`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct YueEstimate {
    pub tier: YueTier,
    pub lane: YueLane,
    pub stage1_weights_bytes: u64,
    pub stage1_kv_bytes: u64,
    pub stage1_attention_bytes: u64,
    pub stage2_weights_bytes: u64,
    pub stage2_kv_bytes: u64,
    /// Stage 2's attention workspace: the chunk-prefix prefill's score tiles (tiny — the static
    /// cache's views are narrowed to the filled length, so the prefill attends only the prefix).
    pub stage2_attention_bytes: u64,
    pub codec_bytes: u64,
    /// CUDA: cudarc's pool above the live stage-1 / stage-2 KV + workspace (0 on Metal, whose own
    /// envelope is [`Self::unified_workspace_envelope_bytes`]).
    pub dedicated_pool_stage1_bytes: u64,
    pub dedicated_pool_stage2_bytes: u64,
    /// CUDA: [`CUDA_STAGE2_NON_KV_WORKING_SET_GIB`] for the tier (0 on Metal).
    pub dedicated_stage2_non_kv_bytes: u64,
    /// Stage-1 load peak above its weights (host bytes + Metal copy held at once).
    pub unified_load_transient_bytes: u64,
    /// Stage-1 KV + workspace above the analytic figure (pow2 rounding + pooled buffers).
    pub unified_workspace_envelope_bytes: u64,
    /// The ICL encoder's pool, held while the LM stages run (0 without ICL). The encoder phase itself
    /// is never the floor — stage 1 always carries this pool plus its own weights — so it is not a
    /// stage of its own.
    pub unified_icl_encoder_bytes: u64,
    /// The part of [`Self::unified_icl_encoder_bytes`] the decoded clip adds over its window (0
    /// before the clip is decoded): what a shorter reference clip would give back.
    pub unified_icl_clip_excess_bytes: u64,
    /// Stage-1 weights still pooled while stage 2 runs.
    pub unified_stage1_residue_bytes: u64,
    /// The codec decode's working set for the longest song the request can produce.
    pub unified_codec_activation_bytes: u64,
    /// Stage-2 weights still pooled while the decode runs.
    pub unified_stage2_residue_bytes: u64,
    /// The longest song (seconds) the request can produce — what the codec term prices.
    pub song_secs_bound: f64,
}

impl YueEstimate {
    /// Stage-1 while it runs: weights + KV + attention workspace, grown by the Metal envelope.
    fn stage1_run_bytes(&self) -> u64 {
        self.stage1_weights_bytes
            + self.stage1_kv_bytes
            + self.stage1_attention_bytes
            + self.unified_workspace_envelope_bytes
            + self.dedicated_pool_stage1_bytes
    }

    /// Stage-1 while it loads (Metal only exceeds the weights).
    fn stage1_load_bytes(&self) -> u64 {
        self.stage1_weights_bytes + self.unified_load_transient_bytes
    }

    pub(crate) fn stage_bytes(&self, stage: YueStage) -> u64 {
        match stage {
            YueStage::Stage1 => {
                self.unified_icl_encoder_bytes
                    + self.stage1_run_bytes().max(self.stage1_load_bytes())
            }
            YueStage::Stage2 => {
                self.unified_icl_encoder_bytes
                    + self.unified_stage1_residue_bytes
                    + self.stage2_weights_bytes
                    + self.stage2_kv_bytes
                    + self.stage2_attention_bytes
                    + self.dedicated_pool_stage2_bytes
                    + self.dedicated_stage2_non_kv_bytes
            }
            YueStage::Codec => {
                self.codec_bytes
                    + self.unified_stage2_residue_bytes
                    + self.unified_codec_activation_bytes
            }
        }
    }

    /// The binding stage and its residency — the floor. Stages load one at a time, so this is the
    /// max, not the sum (on Metal each stage carries the pooled residue of the ones before it).
    pub(crate) fn floor(&self) -> (YueStage, u64) {
        [YueStage::Stage1, YueStage::Stage2, YueStage::Codec]
            .into_iter()
            .map(|stage| (stage, self.stage_bytes(stage)))
            .max_by_key(|&(_, bytes)| bytes)
            .expect("three stages")
    }
}

/// The longest song (seconds) a request can produce: stage 1 interleaves vocal and instrumental
/// codebook-0 tokens, so each track gets at most half the generated budget as 50 Hz frames.
fn song_frames_bound(shape: &YueRenderShape) -> u64 {
    (u64::from(shape.segments) * u64::from(shape.max_new_tokens) / 2).max(1)
}

/// Metal codec-decode working set for a song of `frames` codec frames per track (above the codec
/// weights): [`UNIFIED_CODEC_ACTIVATION_TENSORS`] widest-activation tensors of one chunk window, each
/// rounded up to a power of two as candle-Metal allocates it (a song shorter than a window decodes
/// in one smaller window), plus [`UNIFIED_CODEC_BYTES_PER_SONG_SEC`] per second of song.
pub(crate) fn unified_codec_activation_bytes(frames: u64) -> u64 {
    let window = frames.min(DECODE_CHUNK_FRAMES + 2 * XCODEC_CONTEXT_FRAMES);
    let widest = window * CODEC_SAMPLES_PER_FRAME * CODEC_WIDEST_BYTES_PER_SAMPLE;
    let chunk = UNIFIED_CODEC_ACTIVATION_TENSORS.saturating_mul(widest.next_power_of_two());
    let song = (frames as f64 / CODEC_FRAMES_PER_SEC * UNIFIED_CODEC_BYTES_PER_SONG_SEC as f64)
        .ceil() as u64;
    chunk.saturating_add(song)
}

/// Metal ICL-encoder phase for a reference clip of `clip_secs`.
pub(crate) fn unified_icl_encoder_bytes(clip_secs: f64) -> u64 {
    (UNIFIED_ICL_ENCODER_BASE_BYTES + UNIFIED_ICL_ENCODER_BYTES_PER_SEC * clip_secs.max(0.0)).ceil()
        as u64
}

fn scale(bytes: u64, factor: f64) -> u64 {
    (bytes as f64 * factor).ceil() as u64
}

/// Stage-1 KV positions — the engine's render bound, which is what it sizes its static KV cache to
/// (inference @ d5b18019b, `candle-audio-yue/src/stage1.rs:53-62` `render_positions`, called by
/// `engine.rs:300`): Σ(segment prompt blocks) + segments × (`max_new_tokens` + 1), the `+ 1` being
/// each segment's closing `<EOA>` (sampled or forced), capped at the checkpoint context
/// (`stage1/lm.rs:402`). `prompt_tokens` is an upper bound on Σ blocks (it also counts the head,
/// which segment 0's block carries).
pub(crate) fn stage1_kv_positions(shape: &YueRenderShape) -> u64 {
    let generated = u64::from(shape.segments) * (u64::from(shape.max_new_tokens) + 1);
    shape
        .prompt_tokens
        .saturating_add(generated)
        .min(STAGE1_CONTEXT)
}

fn stage1_batch(shape: &YueRenderShape) -> u64 {
    if shape.cfg {
        2
    } else {
        1
    }
}

fn stage1_kv_bytes(shape: &YueRenderShape) -> u64 {
    2 * STAGE1_LAYERS
        * STAGE1_KV_HEADS
        * STAGE1_HEAD_DIM
        * KV_ELEMENT_BYTES
        * stage1_batch(shape)
        * stage1_kv_positions(shape)
}

/// The per-layer attention workspace stage 1 holds on top of its KV cache (one layer at a time —
/// each layer's temporaries drop before the next runs), at the full `P` = [`stage1_kv_positions`]
/// keys (inference @ d5b18019b):
///
/// * **scores** — the eager attention tiles `STAGE1_HEADS` × 256 query rows × `P` keys per batch
///   row (`candle-llm/src/primitives/attention.rs:60` `EAGER_ATTN_QUERY_CHUNK_SIZE`, tiled by
///   `sdpa_gqa` at `:576`), and three tile-sized tensors are live at once: the scaled scores, the
///   masked scores and the softmax weights (`attention.rs:590`, `:621`, `:624`).
/// * Both paths attend the static cache's K/V **un-expanded** through `sdpa_gqa`: no `repeat_kv`
///   expansion and no transposed-key copy (`attention.rs:579` — a static cache's `Kᵀ` view is read
///   in place). CFG off decodes batch-1 under `AttnMask::Causal` (`sdpa_gqa_causal`,
///   `attention.rs:476`). CFG (batch-of-2 under an additive mask) runs `forward_cfg` →
///   `CausalLm::decode_logits_masked_gqa` (`candle-audio-yue/src/stage1/lm.rs:345-366`,
///   `candle-llm/src/models/llama.rs:1317`), whose layers take the `sdpa_gqa` arm
///   (`llama.rs:2327-2331`), never the `repeat_kv` fallback (`:2333-2335`).
/// * **CFG masks** — a prefill chunk's `[batch, 1, 512, P]` additive mask, built in f32 and cast to
///   bf16 (`lm.rs:370-392`, 512 = `PREFILL_CHUNK`, `lm.rs:59`), plus the segment's resident
///   `[batch, 1, 1, P]` bf16 step mask, built once per segment before its prefill
///   (`lm.rs:246-259`, `:492`) and only narrowed per decode step (`lm.rs:294-299`).
pub(crate) fn stage1_attention_workspace_bytes(shape: &YueRenderShape) -> u64 {
    let batch = stage1_batch(shape);
    let positions = stage1_kv_positions(shape);
    let scores =
        3 * batch * STAGE1_HEADS * ATTN_QUERY_CHUNK.min(positions) * positions * KV_ELEMENT_BYTES;
    if !shape.cfg {
        return scores;
    }
    let prefill_mask =
        batch * STAGE1_PREFILL_CHUNK.min(positions) * positions * (4 + KV_ELEMENT_BYTES);
    let step_mask = batch * positions * KV_ELEMENT_BYTES;
    scores + prefill_mask + step_mask
}

/// Stage-2 static KV cache for the largest chunk group. Stage 1 interleaves vocal and instrumental
/// codebook-0 tokens, so each track carries half the generated tokens as frames.
fn stage2_kv_bytes(shape: &YueRenderShape) -> u64 {
    let (rows, _, capacity) = stage2_group(shape);
    2 * STAGE2_LAYERS * STAGE2_KV_HEADS * STAGE2_HEAD_DIM * KV_ELEMENT_BYTES * rows * capacity
}

/// The largest stage-2 chunk group: its rows (chunks decoded together), its chunk frames and each
/// row's static-cache capacity.
fn stage2_group(shape: &YueRenderShape) -> (u64, u64, u64) {
    let frames = (u64::from(shape.segments) * u64::from(shape.max_new_tokens) / 2).max(1);
    let rows = frames.div_ceil(STAGE2_CHUNK_FRAMES).clamp(1, STAGE2_BATCH);
    let chunk = frames.min(STAGE2_CHUNK_FRAMES);
    // `stage2::chunk_capacity`: the prefix, then eight tokens per frame, less the last residual.
    (rows, chunk, chunk + 3 + NUM_CODEBOOKS * chunk - 1)
}

/// Stage 2's attention workspace. `decode_group` (candle-audio-yue `stage2.rs`) prefills each
/// group's chunk prompt — `chunk_prefix` (`<SOA> <stage_1> cb0… <stage_2>`, chunk + 3 tokens) plus
/// the first frame's codebook-0 token, chunk + 4 tokens × `rows` — then steps one token at a time.
/// The static cache hands attention views narrowed to the filled length (candle-llm
/// `StaticKvCache::update`), so the widest step is the prefill attending its own prefix: three
/// 256-row score tiles (scaled, masked, softmax) of `min(256, prefix) × prefix` per head — ~0.03 GiB
/// at 4 × 304 tokens, on either lane.
fn stage2_attention_workspace_bytes(shape: &YueRenderShape) -> u64 {
    let (rows, chunk, _) = stage2_group(shape);
    let prefix = chunk + 4;
    3 * rows * STAGE2_HEADS * ATTN_QUERY_CHUNK.min(prefix) * prefix * KV_ELEMENT_BYTES
}

/// The tier's [`CUDA_STAGE2_NON_KV_WORKING_SET_GIB`] row, in bytes.
fn cuda_stage2_non_kv_bytes(tier: YueTier) -> u64 {
    let gib = CUDA_STAGE2_NON_KV_WORKING_SET_GIB
        .iter()
        .find(|(t, _)| *t == tier)
        .map_or(0.0, |&(_, gib)| gib);
    (gib * BYTES_PER_GIB).ceil() as u64
}

fn download_bytes(download: &Value) -> Option<u64> {
    download
        .get("estimatedSizeBytes")
        .and_then(Value::as_u64)
        .or_else(|| download.pointer("/footprint/diskSizeBytes")?.as_u64())
        .filter(|&bytes| bytes > 0)
}

/// Price a render from the manifest entry's per-tier downloads. `Err` names the missing catalog
/// fact (a YuE entry that does not price is a catalog defect, so the caller fails closed). `lane`
/// selects the envelope: the measured Metal terms on [`YueLane::Unified`], none on
/// [`YueLane::Dedicated`].
pub(crate) fn estimate(
    manifest_entry: &Value,
    shape: &YueRenderShape,
    lane: YueLane,
) -> Result<YueEstimate, String> {
    let downloads = manifest_entry
        .get("downloads")
        .and_then(Value::as_array)
        .ok_or("the manifest entry declares no downloads")?;
    let tier = shape.tier.key();
    let find = |component: Option<&str>, variant: Option<&str>| {
        downloads.iter().find(|d| {
            let co = d.get("coRequisite").and_then(Value::as_bool) == Some(true);
            let id = d.get("componentId").and_then(Value::as_str);
            co == component.is_some()
                && (component.is_none() || id == component)
                && (variant.is_none() || d.get("variant").and_then(Value::as_str) == variant)
        })
    };
    let stage1 = find(None, Some(tier))
        .and_then(download_bytes)
        .ok_or_else(|| format!("no sized {tier} stage-1 download"))?;
    let stage2 = find(Some("stage2"), Some(tier))
        .and_then(download_bytes)
        .ok_or_else(|| format!("no sized {tier} stage-2 coRequisite"))?;
    let codec = find(Some("xcodec"), None)
        .and_then(download_bytes)
        .ok_or("no sized xcodec coRequisite")?;
    let kv = stage1_kv_bytes(shape);
    let workspace = stage1_attention_workspace_bytes(shape);
    let frames = song_frames_bound(shape);
    let kv2 = stage2_kv_bytes(shape);
    let workspace2 = stage2_attention_workspace_bytes(shape);
    let unified = lane == YueLane::Unified;
    let metal = |bytes: u64| if unified { bytes } else { 0 };
    let cuda = |bytes: u64| if unified { 0 } else { bytes };
    let load_factor = match shape.tier {
        YueTier::Bf16 => UNIFIED_BF16_LOAD_FACTOR,
        YueTier::Q8 | YueTier::Q4 => UNIFIED_QUANTIZED_LOAD_FACTOR,
    };
    Ok(YueEstimate {
        tier: shape.tier,
        lane,
        stage1_weights_bytes: stage1,
        stage1_kv_bytes: kv,
        stage1_attention_bytes: workspace,
        stage2_weights_bytes: stage2,
        stage2_kv_bytes: kv2,
        stage2_attention_bytes: workspace2,
        codec_bytes: codec,
        dedicated_pool_stage1_bytes: cuda(scale(kv + workspace, DEDICATED_POOL_ENVELOPE - 1.0)),
        dedicated_pool_stage2_bytes: cuda(scale(kv2 + workspace2, DEDICATED_POOL_ENVELOPE - 1.0)),
        dedicated_stage2_non_kv_bytes: cuda(cuda_stage2_non_kv_bytes(shape.tier)),
        unified_load_transient_bytes: metal(scale(stage1, load_factor - 1.0)),
        unified_workspace_envelope_bytes: metal(scale(
            kv + workspace,
            UNIFIED_WORKSPACE_ENVELOPE - 1.0,
        )),
        unified_icl_encoder_bytes: metal(
            shape
                .icl
                .map_or(0, |icl| unified_icl_encoder_bytes(icl.clip_secs)),
        ),
        unified_icl_clip_excess_bytes: metal(shape.icl.map_or(0, |icl| {
            let window_only = unified_icl_encoder_bytes(icl.clip_secs.min(icl.end_secs));
            unified_icl_encoder_bytes(icl.clip_secs).saturating_sub(window_only)
        })),
        unified_stage1_residue_bytes: metal(scale(stage1, UNIFIED_STAGE1_RESIDUE)),
        unified_codec_activation_bytes: metal(unified_codec_activation_bytes(frames)),
        unified_stage2_residue_bytes: metal(scale(stage2, UNIFIED_STAGE2_RESIDUE)),
        song_secs_bound: frames as f64 / CODEC_FRAMES_PER_SEC,
    })
}

/// The pool a budget reading describes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum YueBudget {
    /// Apple silicon: the GPU's recommended working set (bytes the process may keep resident).
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    UnifiedWorkingSet { gb: f64 },
    /// CUDA: live free VRAM on the selected card, its total, and the in-process pool evicting the
    /// cached generator would return (`vram_gate::reclaimable_pool_gb`). The dedicated-VRAM
    /// allocator/context reserve is charged on top of the estimate.
    #[cfg_attr(
        any(target_os = "macos", not(feature = "backend-candle")),
        allow(dead_code)
    )]
    DedicatedVram {
        free_gb: f64,
        total_gb: f64,
        reclaimable_gb: f64,
        gpu_id: String,
    },
}

/// The admission decision.
#[derive(Debug)]
pub(crate) enum YueAdmission {
    Admit,
    /// Fits only once the resident cached generator is evicted and its pool reclaimed — the same
    /// evict-then-reclaim every candle image lane runs (`image_jobs::base::gate_with_evict_reclaim`).
    AdmitAfterEvict,
    Refuse(WorkerError),
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / BYTES_PER_GIB
}

/// Pure decision with an optional measured optimized audio minimum override (`SW-7423`, `D4`, `E6`).
///
/// Under `D4`, when a measured optimized audio anchor exists and the live budget covers its scaled
/// minimum, YuE admits in its staged-residency optimized composition instead of refusing.
pub(crate) fn decide_with_minimum(
    model: &str,
    estimate: &YueEstimate,
    shape: &YueRenderShape,
    budget: Option<&YueBudget>,
    measured_minimum_bytes: Option<u64>,
) -> YueAdmission {
    let decision = decide(model, estimate, shape, budget);
    if !matches!(decision, YueAdmission::Refuse(_)) {
        return decision;
    }
    let (Some(min_bytes), Some(budget)) = (measured_minimum_bytes, budget) else {
        return decision;
    };
    match budget {
        YueBudget::UnifiedWorkingSet { gb } => {
            if crate::admission::budget::gib_to_bytes_rounded(*gb) >= min_bytes {
                YueAdmission::Admit
            } else {
                decision
            }
        }
        YueBudget::DedicatedVram {
            free_gb,
            total_gb,
            reclaimable_gb,
            ..
        } => {
            let reserve_bytes = crate::admission::budget::gib_to_bytes_rounded(
                crate::fit_gate::dedicated_vram_reserve().gb,
            );
            let free_bytes = crate::admission::budget::gib_to_bytes_rounded(*free_gb);
            if free_bytes.saturating_sub(reserve_bytes) >= min_bytes {
                return YueAdmission::Admit;
            }
            if *reclaimable_gb > 0.0 {
                let reclaimed_gb = crate::fit_gate::with_reclaimable(
                    crate::fit_gate::VramBudget {
                        free_gb: *free_gb,
                        total_gb: *total_gb,
                    },
                    *reclaimable_gb,
                )
                .free_gb;
                let reclaimed_bytes = crate::admission::budget::gib_to_bytes_rounded(reclaimed_gb);
                if reclaimed_bytes.saturating_sub(reserve_bytes) >= min_bytes {
                    return YueAdmission::AdmitAfterEvict;
                }
            }
            decision
        }
    }
}

/// The pure admission decision. No budget admits (no evidence ⇒ no block; the engine's own load
/// admission still stands).
pub(crate) fn decide(
    model: &str,
    estimate: &YueEstimate,
    shape: &YueRenderShape,
    budget: Option<&YueBudget>,
) -> YueAdmission {
    let (stage, bytes) = estimate.floor();
    let floor_gb = gib(bytes);
    let reserve_gb = crate::fit_gate::dedicated_vram_reserve().gb;
    let budget_input = budget.map(|b| match b {
        YueBudget::UnifiedWorkingSet { gb } => {
            crate::admission::audio::YueBudgetInput::UnifiedWorkingSet { gb: *gb }
        }
        YueBudget::DedicatedVram {
            free_gb,
            total_gb,
            reclaimable_gb,
            ..
        } => crate::admission::audio::YueBudgetInput::DedicatedVram {
            free_gb: *free_gb,
            total_gb: *total_gb,
            reclaimable_gb: *reclaimable_gb,
        },
    });
    let refusal = match crate::admission::audio::admit_yue_plan(
        model,
        estimate.tier.key(),
        stage.label(),
        floor_gb,
        reserve_gb,
        budget_input,
    ) {
        crate::admission::audio::AudioPlanDecision::Admit(_) => return YueAdmission::Admit,
        crate::admission::audio::AudioPlanDecision::AdmitAfterEvict(_) => {
            return YueAdmission::AdmitAfterEvict
        }
        crate::admission::audio::AudioPlanDecision::Refuse(refusal) => refusal,
    };
    let Some(budget) = budget else {
        return YueAdmission::Admit;
    };
    let fits = |available: f64, needed: f64| available + f64::EPSILON >= needed;
    // Would the render fit if the reference clip were no longer than its window? Only the LM
    // stages carry the encoder's pool, so the codec stage is unchanged by it.
    let floor_without_clip_excess_gb = gib([
        estimate
            .stage_bytes(YueStage::Stage1)
            .saturating_sub(estimate.unified_icl_clip_excess_bytes),
        estimate
            .stage_bytes(YueStage::Stage2)
            .saturating_sub(estimate.unified_icl_clip_excess_bytes),
        estimate.stage_bytes(YueStage::Codec),
    ]
    .into_iter()
    .max()
    .unwrap_or(bytes));
    let mut shorter_clip_fits = false;
    let (needed_gb, shortfall) = match budget {
        YueBudget::UnifiedWorkingSet { gb } => {
            shorter_clip_fits = estimate.unified_icl_clip_excess_bytes > 0
                && fits(*gb, floor_without_clip_excess_gb);
            (
                floor_gb,
                format!("but this Mac's GPU working set is only ~{gb:.1} GB"),
            )
        }
        YueBudget::DedicatedVram {
            free_gb,
            total_gb,
            gpu_id,
            ..
        } => {
            let needed = floor_gb + reserve_gb;
            let shortfall = if fits(*total_gb, needed) {
                format!(
                    "and GPU {gpu_id} has ~{total_gb:.1} GB in total — enough — but only \
                     ~{free_gb:.1} GB is free right now: another process or model is holding \
                     VRAM. Free it and retry"
                )
            } else {
                format!("but GPU {gpu_id} has only ~{total_gb:.1} GB of VRAM in total")
            };
            (needed, shortfall)
        }
    };
    let tier = estimate.tier.key();
    let breakdown = stage_breakdown(estimate, stage);
    let lever = match stage {
        _ if shorter_clip_fits => {
            "Use a shorter reference clip (or trim it to the window): the encoder runs over the \
             whole clip, not just the window, and its memory stays held while the LMs run."
        }
        YueStage::Stage1 if estimate.tier != YueTier::Q4 => {
            "Select a smaller tier (q4 is the lightest), or render fewer segments / fewer tokens \
             per segment to shrink the stage-1 KV cache."
        }
        YueStage::Stage1 => {
            "Render fewer segments or fewer tokens per segment to shrink the stage-1 KV cache, or \
             turn guidance off (it doubles the cache)."
        }
        YueStage::Stage2 if estimate.tier != YueTier::Q4 => {
            "Select a smaller tier (q4 is the lightest)."
        }
        YueStage::Codec => {
            "Render fewer segments or fewer tokens per segment: the decode holds the whole song, \
             so a shorter song needs less memory."
        }
        YueStage::Stage2 => "Run on a machine with more memory.",
    };
    let icl = shape.icl.map_or(String::new(), |icl| {
        let clip = if icl.clip_decoded {
            format!(" of a decoded clip of {:.0} s", icl.clip_secs)
        } else {
            String::new()
        };
        format!(
            ", plus a {tracks}-track ICL reference window of {secs:.1} s ({start:.1}–{end:.1} s){clip}",
            tracks = icl.tracks,
            secs = icl.window_secs(),
            start = icl.start_secs,
            end = icl.end_secs,
        )
    });
    let message = format!(
        "{model} needs ~{needed_gb:.1} GB {shortfall}. YuE loads one stage at a time and the \
         largest is {stage_label} at the {tier} tier: {breakdown} ({segments} segment(s) × \
         {max_new} tokens, guidance {cfg}{icl}). {lever}",
        stage_label = stage.label(),
        segments = shape.segments,
        max_new = shape.max_new_tokens,
        cfg = if shape.cfg { "on" } else { "off" },
    );
    YueAdmission::Refuse(crate::admission::refusal_to_worker_error(
        refusal.with_message(message),
    ))
}

/// The binding stage's parts, in GB, for the refusal message.
fn stage_breakdown(estimate: &YueEstimate, stage: YueStage) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut part = |bytes: u64, what: &str| {
        if bytes > 0 {
            parts.push(format!("~{:.1} GB of {what}", gib(bytes)));
        }
    };
    let icl_residue = "memory held over from the ICL encode";
    match stage {
        YueStage::Stage1 => {
            part(estimate.stage1_weights_bytes, "weights");
            if estimate.stage1_load_bytes() > estimate.stage1_run_bytes() {
                part(estimate.unified_load_transient_bytes, "load transient");
            } else {
                part(estimate.stage1_kv_bytes, "KV cache");
                part(estimate.stage1_attention_bytes, "attention workspace");
                part(
                    estimate.unified_workspace_envelope_bytes,
                    "Metal allocator envelope",
                );
                part(estimate.dedicated_pool_stage1_bytes, "CUDA pool envelope");
            }
            part(estimate.unified_icl_encoder_bytes, icl_residue);
        }
        YueStage::Stage2 => {
            part(estimate.stage2_weights_bytes, "weights");
            part(estimate.stage2_kv_bytes, "KV cache");
            part(estimate.stage2_attention_bytes, "attention workspace");
            part(estimate.dedicated_pool_stage2_bytes, "CUDA pool envelope");
            part(
                estimate.dedicated_stage2_non_kv_bytes,
                "stage-2 non-KV working set (measured, CUDA)",
            );
            part(
                estimate.unified_stage1_residue_bytes,
                "memory held over from stage 1",
            );
            part(estimate.unified_icl_encoder_bytes, icl_residue);
        }
        YueStage::Codec => {
            let activations = format!(
                "decode activations for a song of up to ~{:.0} s",
                estimate.song_secs_bound
            );
            part(estimate.codec_bytes, "weights");
            part(estimate.unified_codec_activation_bytes, &activations);
            part(
                estimate.unified_stage2_residue_bytes,
                "memory held over from stage 2",
            );
        }
    }
    parts.join(" + ")
}

#[cfg(test)]
thread_local! {
    /// Hardware budget probes [`check`] made on this thread (test-only; `check` runs on the
    /// caller's current-thread runtime, so a thread-local is exact under parallel tests).
    static BUDGET_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count a hardware budget probe (a no-op outside tests).
fn note_budget_probe() {
    #[cfg(test)]
    BUDGET_PROBES.with(|probes| probes.set(probes.get() + 1));
}

/// Read this host's budget for the candle audio lane via `admission::budget`.
#[cfg(target_os = "macos")]
pub(crate) async fn live_budget(_gpu_id: &str) -> Option<YueBudget> {
    let gb = crate::admission::budget::probe_mlx_working_set_gb(!cfg!(test)).ok()?;
    Some(YueBudget::UnifiedWorkingSet { gb })
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn live_budget(gpu_id: &str) -> Option<YueBudget> {
    let budget = crate::admission::budget::probe_candle_vram_budget(gpu_id)
        .await
        .ok()?;
    Some(YueBudget::DedicatedVram {
        free_gb: budget.free_gb,
        total_gb: budget.total_gb,
        reclaimable_gb: crate::admission::budget::reclaimable_pool_gb(gpu_id),
        gpu_id: gpu_id.to_owned(),
    })
}

#[cfg(not(native_lane))]
pub(crate) async fn live_budget(_gpu_id: &str) -> Option<YueBudget> {
    None
}

/// Whether a manifest entry is a YuE model (the only family this gate prices).
pub(crate) fn is_yue(manifest_entry: &Value) -> bool {
    manifest_entry.get("family").and_then(Value::as_str) == Some(YUE_FAMILY)
}

/// The pre-load gate the audio job runs: `Ok(())` for a non-YuE model or an admitted render. On
/// CUDA a render that fits only once the cached generator's pool is reclaimed evicts it first.
pub(crate) async fn check(
    model: &str,
    manifest_entry: &Value,
    facts: &YueRequestFacts<'_>,
    gpu_id: &str,
) -> Result<(), WorkerError> {
    if !is_yue(manifest_entry) {
        return Ok(());
    }
    let cannot_price = |why: &str| {
        WorkerError::InvalidPayload(format!(
            "{model}: YuE memory admission cannot price this render ({why}); the installed \
             catalog entry is incomplete — update SceneWorks before retrying."
        ))
    };
    let shape = YueRenderShape::new(facts).ok_or_else(|| cannot_price("no tier resolved"))?;
    // An entry that cannot be priced fails closed BEFORE the hardware is probed (the envelope does
    // not change which catalog facts are required, so either lane answers this).
    estimate(manifest_entry, &shape, YueLane::Dedicated).map_err(|why| cannot_price(&why))?;
    note_budget_probe();
    let budget = live_budget(gpu_id).await;
    let lane = match budget {
        Some(YueBudget::UnifiedWorkingSet { .. }) => YueLane::Unified,
        _ => YueLane::Dedicated,
    };
    let estimate = estimate(manifest_entry, &shape, lane).map_err(|why| cannot_price(&why))?;
    let anchor_backend = match lane {
        YueLane::Unified => sceneworks_core::memory_anchor::AnchorBackend::Mlx,
        YueLane::Dedicated => sceneworks_core::memory_anchor::AnchorBackend::Candle,
    };
    let measured_minimum_bytes = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .and_then(|store| {
            let anchors =
                store.audio_anchors_for(&sceneworks_core::memory_anchor::AudioAnchorKey::new(
                    model,
                    anchor_backend,
                    shape.tier.key(),
                    None,
                ));
            let req = sceneworks_core::memory_anchor::OptimizedAudioScaleRequest::new(
                stage1_kv_positions(&shape),
            )
            .with_batch(stage1_batch(&shape) as u32);
            anchors.optimized?.scale_optimized_peak(&req)
        });
    match decide_with_minimum(
        model,
        &estimate,
        &shape,
        budget.as_ref(),
        measured_minimum_bytes,
    ) {
        YueAdmission::Admit => Ok(()),
        YueAdmission::AdmitAfterEvict => {
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            {
                let evicted = crate::generator_cache::evict_cached_generator().await?;
                tracing::info!(
                    gpu_id,
                    evicted,
                    "YuE admission: evicted the resident generator to reclaim its cudarc pool \
                     (sc-19386)"
                );
            }
            Ok(())
        }
        YueAdmission::Refuse(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GIB: u64 = 1024 * 1024 * 1024;

    /// The SHIPPED `builtin.models.jsonc` entry, so a re-sized or dropped tier download fails here.
    fn builtin(id: &str) -> Value {
        let raw = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
            .iter()
            .find(|(name, _)| *name == "builtin.models.jsonc")
            .map(|(_, contents)| *contents)
            .expect("builtin.models.jsonc present");
        let manifest: Value =
            serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(raw))
                .expect("builtin.models.jsonc parses");
        manifest["models"]
            .as_array()
            .expect("models array")
            .iter()
            .find(|entry| entry.get("id").and_then(Value::as_str) == Some(id))
            .cloned()
            .unwrap_or_else(|| panic!("builtin entry {id} present"))
    }

    fn shape(tier: YueTier, segments: u32, max_new: u32, cfg: bool) -> YueRenderShape {
        YueRenderShape {
            tier,
            segments,
            max_new_tokens: max_new,
            cfg,
            prompt_tokens: 256,
            icl: None,
        }
    }

    fn mac(gb: f64) -> YueBudget {
        YueBudget::UnifiedWorkingSet { gb }
    }

    fn cuda(free_gb: f64, total_gb: f64, reclaimable_gb: f64) -> YueBudget {
        YueBudget::DedicatedVram {
            free_gb,
            total_gb,
            reclaimable_gb,
            gpu_id: "0".to_owned(),
        }
    }

    fn refusal(outcome: YueAdmission) -> String {
        match outcome {
            YueAdmission::Refuse(
                error @ (WorkerError::InvalidPayload(_) | WorkerError::AdmissionRefused(_)),
            ) => error.to_string(),
            other => panic!("expected a user-facing refusal, got {other:?}"),
        }
    }

    /// Four lyric sections, so the requested segment count is what renders (up to 4).
    const FOUR_SECTIONS: &str = "[verse]\na\n[chorus]\nb\n[verse]\nc\n[outro]\nd";

    fn facts<'a>(lyrics: &'a str) -> YueRequestFacts<'a> {
        YueRequestFacts {
            tier: Some(YueTier::Q4),
            segments: None,
            max_new_tokens: None,
            guidance: None,
            icl_mode: None,
            icl_start_secs: None,
            icl_end_secs: None,
            icl_clip_secs: None,
            prompt: "pop",
            lyrics,
        }
    }

    #[test]
    fn every_shipped_yue_entry_prices_every_tier_from_its_manifest() {
        for id in [
            "yue_en_cot",
            "yue_en_icl",
            "yue_zh_cot",
            "yue_zh_icl",
            "yue_jp_kr_cot",
            "yue_jp_kr_icl",
        ] {
            let entry = builtin(id);
            assert_eq!(entry["family"], json!(YUE_FAMILY), "{id}");
            let mut previous = 0;
            for tier in [YueTier::Q4, YueTier::Q8, YueTier::Bf16] {
                let e =
                    estimate(&entry, &shape(tier, 2, 3000, true), YueLane::Dedicated).expect(id);
                // Each tier is priced by ITS OWN download (R2): heavier tier ⇒ heavier stages.
                assert!(e.stage1_weights_bytes > previous, "{id} {tier:?}");
                previous = e.stage1_weights_bytes;
                assert!(
                    e.stage2_weights_bytes < e.stage1_weights_bytes,
                    "{id} {tier:?}"
                );
                // The trimmed xcodec coRequisite (the three files the engine opens), shared by all six.
                assert_eq!(e.codec_bytes, 888_703_120, "{id}: xcodec f32 component");
            }
        }
    }

    #[test]
    fn floor_is_the_max_stage_not_the_sum_and_uses_the_tier_sizes() {
        let entry = builtin("yue_en_cot");
        let e = estimate(
            &entry,
            &shape(YueTier::Q4, 2, 3000, true),
            YueLane::Dedicated,
        )
        .unwrap();
        // The shipped q4 sizes (manifest `estimatedSizeBytes`).
        assert_eq!(e.stage1_weights_bytes, 4_497_628_709);
        assert_eq!(e.stage2_weights_bytes, 1_604_865_100);
        assert_eq!(e.codec_bytes, 888_703_120);
        let (stage, bytes) = e.floor();
        let stages = [
            e.stage_bytes(YueStage::Stage1),
            e.stage_bytes(YueStage::Stage2),
            e.stage_bytes(YueStage::Codec),
        ];
        assert_eq!(bytes, *stages.iter().max().unwrap());
        assert!(bytes < stages.iter().sum::<u64>());
        assert_eq!(stage, YueStage::Stage1);

        let bf16 = estimate(
            &entry,
            &shape(YueTier::Bf16, 2, 3000, true),
            YueLane::Dedicated,
        )
        .unwrap();
        assert_eq!(bf16.stage1_weights_bytes, 12_456_344_476);
        assert_eq!(bf16.stage2_weights_bytes, 3_932_179_917);
    }

    #[test]
    fn stage1_kv_scales_with_segments_times_tokens_under_the_16k_cap() {
        // 2 (K,V) × 32 layers × 4 KV heads × 128 × 2 bytes = 64 KiB per position per batch row.
        let per_position = 2 * 32 * 4 * 128 * 2;
        let one = shape(YueTier::Q4, 1, 1000, false);
        let two = shape(YueTier::Q4, 2, 1000, false);
        // Each segment's budget carries its closing `<EOA>` (the engine's `render_positions`).
        assert_eq!(stage1_kv_bytes(&one), per_position * (256 + 1001));
        assert_eq!(stage1_kv_bytes(&two), per_position * (256 + 2002));
        // CFG doubles it (batch-of-2).
        let cfg = shape(YueTier::Q4, 2, 1000, true);
        assert_eq!(stage1_kv_bytes(&cfg), 2 * stage1_kv_bytes(&two));
        // Past the context the smart context caps the cache at 16 384 positions (~2 GiB at CFG).
        let long = shape(YueTier::Q4, 50, 3000, true);
        assert_eq!(stage1_kv_positions(&long), 16_384);
        assert_eq!(stage1_kv_bytes(&long), 2 * per_position * 16_384);

        // Stage-1 residency = weights + KV + the attention workspace (nonzero) + the CUDA pool
        // envelope on the latter two.
        let entry = builtin("yue_en_cot");
        let e = estimate(&entry, &long, YueLane::Dedicated).unwrap();
        assert!(e.stage1_attention_bytes > 0);
        assert_eq!(
            e.stage_bytes(YueStage::Stage1),
            e.stage1_weights_bytes
                + e.stage1_kv_bytes
                + e.stage1_attention_bytes
                + e.dedicated_pool_stage1_bytes
        );
    }

    #[test]
    fn stage1_attention_workspace_follows_the_engine_attention_path() {
        let p = 16_384u64;
        // CFG: batch 2 under an additive mask ⇒ decode_logits_masked_gqa → sdpa_gqa, K/V read
        // un-expanded (no repeat_kv, no Kᵀ copy). Three 256-row score tiles, the f32→bf16 prefill
        // mask and the resident bf16 step mask.
        let cfg = shape(YueTier::Q4, 50, 3000, true);
        let scores = 3 * 2 * 32 * 256 * p * 2;
        let prefill_mask = 2 * 512 * p * (4 + 2);
        let step_mask = 2 * p * 2;
        assert_eq!(
            stage1_attention_workspace_bytes(&cfg),
            scores + prefill_mask + step_mask
        );
        // CFG off: batch 1, causal ⇒ sdpa_gqa_causal (Kᵀ is a view): the score tiles only.
        let plain = shape(YueTier::Q4, 50, 3000, false);
        assert_eq!(
            stage1_attention_workspace_bytes(&plain),
            3 * 32 * 256 * p * 2
        );
        // A short history tiles fewer than 256 rows.
        let short = YueRenderShape {
            prompt_tokens: 100,
            ..shape(YueTier::Q4, 1, 50, false)
        };
        assert_eq!(
            stage1_attention_workspace_bytes(&short),
            3 * 32 * 151 * 151 * 2
        );
    }

    #[test]
    fn stage2_kv_is_the_preallocated_chunk_group() {
        // A full group: four 300-frame chunks of 2702 positions each, 16 KV heads.
        let full = shape(YueTier::Q4, 2, 3000, true);
        assert_eq!(stage2_kv_bytes(&full), 2 * 32 * 16 * 128 * 2 * 4 * 2702);
        // A sub-chunk track decodes one ragged chunk alone.
        let tiny = shape(YueTier::Q4, 1, 200, true);
        assert_eq!(
            stage2_kv_bytes(&tiny),
            2 * 32 * 16 * 128 * 2 * (100 + 3 + 800 - 1)
        );
    }

    #[test]
    fn over_budget_is_refused_with_the_reason_and_a_fitting_render_is_admitted() {
        let entry = builtin("yue_en_cot");
        let s = shape(YueTier::Q4, 2, 3000, true);
        let e = estimate(&entry, &s, YueLane::Dedicated).unwrap();
        let floor_gb = gib(e.floor().1);

        // Fits exactly at the floor on a Mac working set.
        assert!(matches!(
            decide("yue_en_cot", &e, &s, Some(&mac(floor_gb))),
            YueAdmission::Admit
        ));
        // Just below: refused, naming the binding stage, tier, and figures.
        let message = refusal(decide("yue_en_cot", &e, &s, Some(&mac(floor_gb - 0.01))));
        assert!(message.contains("7B stage-1 LM"), "{message}");
        assert!(message.contains("q4 tier"), "{message}");
        assert!(message.contains("2 segment(s) × 3000 tokens"), "{message}");
        assert!(message.contains("GPU working set"), "{message}");

        // CUDA charges the dedicated-VRAM reserve on top of the floor.
        let reserve = crate::fit_gate::dedicated_vram_reserve().gb;
        assert!(matches!(
            decide(
                "yue_en_cot",
                &e,
                &s,
                Some(&cuda(floor_gb + reserve, 96.0, 0.0))
            ),
            YueAdmission::Admit
        ));
        let message = refusal(decide(
            "yue_en_cot",
            &e,
            &s,
            Some(&cuda(floor_gb + reserve - 0.01, 96.0, 0.0)),
        ));
        assert!(message.contains("GPU 0"), "{message}");

        // No budget reading admits (no evidence ⇒ no block).
        assert!(matches!(
            decide("yue_en_cot", &e, &s, None),
            YueAdmission::Admit
        ));
    }

    #[test]
    fn cuda_reclaims_the_cached_generator_before_refusing_and_says_why_it_refuses() {
        let entry = builtin("yue_en_cot");
        let s = shape(YueTier::Q4, 2, 3000, true);
        let e = estimate(&entry, &s, YueLane::Dedicated).unwrap();
        let floor_gb = gib(e.floor().1);
        let reserve = crate::fit_gate::dedicated_vram_reserve().gb;
        let needed = floor_gb + reserve;

        // Short by 1 GB of free VRAM, but evicting the cached generator returns 5 GB: admit after
        // evicting.
        assert!(matches!(
            decide("yue_en_cot", &e, &s, Some(&cuda(needed - 1.0, 24.0, 5.0))),
            YueAdmission::AdmitAfterEvict
        ));
        // The reclaim credit is clamped to the card total (`with_reclaimable`): a card smaller than
        // the floor never admits on credit.
        let clamped = refusal(decide(
            "yue_en_cot",
            &e,
            &s,
            Some(&cuda(needed - 1.0, needed - 0.5, 5.0)),
        ));
        assert!(clamped.contains("of VRAM in total"), "{clamped}");
        // The card is big enough but something else holds the VRAM: say so, not "too small".
        let busy = refusal(decide(
            "yue_en_cot",
            &e,
            &s,
            Some(&cuda(needed - 1.0, 24.0, 0.0)),
        ));
        assert!(
            busy.contains("another process or model is holding VRAM"),
            "{busy}"
        );
        assert!(!busy.contains("of VRAM in total"), "{busy}");
        // The card itself is too small: capacity wording.
        let small = refusal(decide(
            "yue_en_cot",
            &e,
            &s,
            Some(&cuda(floor_gb - 1.0, needed - 1.0, 0.0)),
        ));
        assert!(small.contains("of VRAM in total"), "{small}");
        assert!(!small.contains("another process"), "{small}");
    }

    #[test]
    fn a_16gb_mac_admits_q4_and_refuses_bf16() {
        let entry = builtin("yue_en_cot");
        let budget = mac(10.5); // ~2/3 of 16 GB: the M-series recommended working set.
        let q4 = shape(YueTier::Q4, 2, 3000, true);
        let bf16 = shape(YueTier::Bf16, 2, 3000, true);
        let e4 = estimate(&entry, &q4, YueLane::Unified).unwrap();
        let e16 = estimate(&entry, &bf16, YueLane::Unified).unwrap();
        assert!(matches!(
            decide("yue_en_cot", &e4, &q4, Some(&budget)),
            YueAdmission::Admit
        ));
        let message = refusal(decide("yue_en_cot", &e16, &bf16, Some(&budget)));
        assert!(message.contains("smaller tier"), "{message}");
    }

    #[test]
    fn the_floor_follows_whichever_stage_is_largest() {
        // Shipped entry, short render: the floor is the largest stage, whichever it is.
        let entry = builtin("yue_en_cot");
        let s = shape(YueTier::Q4, 1, 100, false);
        let e = estimate(&entry, &s, YueLane::Dedicated).unwrap();
        let (stage, bytes) = e.floor();
        assert_eq!(bytes, e.stage_bytes(stage));
        for other in [YueStage::Stage1, YueStage::Stage2, YueStage::Codec] {
            assert!(e.stage_bytes(other) <= bytes);
        }
        // Synthetic entry where stage 2 is the largest resident: the floor must follow it.
        let synthetic = json!({
            "downloads": [
                {"variant": "q4", "estimatedSizeBytes": GIB},
                {"coRequisite": true, "componentId": "stage2", "variant": "q4", "estimatedSizeBytes": 3 * GIB},
                {"coRequisite": true, "componentId": "xcodec", "estimatedSizeBytes": GIB},
            ]
        });
        let e = estimate(&synthetic, &s, YueLane::Dedicated).unwrap();
        assert_eq!(e.floor().0, YueStage::Stage2);
        let message = refusal(decide("x", &e, &s, Some(&mac(1.0))));
        assert!(message.contains("1B stage-2 LM"), "{message}");
    }

    #[test]
    fn the_shape_prices_what_the_job_resolved() {
        let defaults = YueRenderShape::new(&facts(FOUR_SECTIONS)).unwrap();
        assert_eq!(defaults.tier, YueTier::Q4);
        assert_eq!((defaults.segments, defaults.max_new_tokens), (2, 3000));
        assert!(defaults.cfg, "unset guidance ⇒ the 1.5/1.2 schedule");
        assert_eq!(defaults.icl, None, "no iclMode ⇒ no reference block");
        // Head allowance + genre bytes + the lyrics twice + per-segment framing.
        assert_eq!(
            defaults.prompt_tokens,
            64 + 3 + 2 * FOUR_SECTIONS.len() as u64 + 32 * 2
        );

        let custom = YueRenderShape::new(&YueRequestFacts {
            tier: Some(YueTier::Q8),
            segments: Some(3),
            max_new_tokens: Some(800),
            guidance: Some(1.0),
            ..facts(FOUR_SECTIONS)
        })
        .unwrap();
        assert_eq!(custom.tier, YueTier::Q8);
        assert_eq!((custom.segments, custom.max_new_tokens), (3, 800));
        assert!(
            !custom.cfg,
            "guidance <= 1 (incl. the 0.0 guidanceEnabled=false sends) ⇒ off"
        );
        let on = YueRenderShape::new(&YueRequestFacts {
            guidance: Some(3.0),
            ..facts(FOUR_SECTIONS)
        })
        .unwrap();
        assert!(on.cfg, "guidance > 1 keeps CFG on");
        // No tier resolved ⇒ nothing to price (the gate fails closed).
        assert!(YueRenderShape::new(&YueRequestFacts {
            tier: None,
            ..facts(FOUR_SECTIONS)
        })
        .is_none());
    }

    #[test]
    fn segments_are_capped_at_the_lyric_sections_the_engine_renders() {
        let two_sections = "[verse]\nhello\n[chorus]\nworld";
        let eight = YueRenderShape::new(&YueRequestFacts {
            segments: Some(8),
            ..facts(two_sections)
        })
        .unwrap();
        let two = YueRenderShape::new(&YueRequestFacts {
            segments: Some(2),
            ..facts(two_sections)
        })
        .unwrap();
        assert_eq!(eight.segments, 2);
        assert_eq!(stage1_kv_positions(&eight), stage1_kv_positions(&two));
        // Never below one (the engine refuses section-less lyrics itself).
        let none = YueRenderShape::new(&YueRequestFacts {
            segments: Some(4),
            ..facts("no sections here")
        })
        .unwrap();
        assert_eq!(none.segments, 1);
    }

    #[test]
    fn lyric_sections_follow_the_reference_split() {
        // `\w+` labels only: `[verse 1]` is not a section (a space is not `\w`) and ends nothing.
        assert_eq!(lyric_section_count("[verse]\na\n[chorus]\nb"), 2);
        assert_eq!(lyric_section_count("[verse 1]\na\n[chorus]\nb"), 1);
        // Unicode letters and numbers are `\w` (Python's `re` semantics): CJK, digits, underscore.
        assert_eq!(lyric_section_count("[副歌]\n啊\n[verse_2]\nb\n[２]\nc"), 3);
        // Empty label, unclosed bracket, and text before the first section are not sections.
        assert_eq!(lyric_section_count("intro text [] [open\n[outro]\nz"), 1);
        assert_eq!(lyric_section_count(""), 0);
    }

    #[test]
    fn icl_is_priced_by_the_actual_window_and_track_count() {
        let base = YueRenderShape::new(&facts(FOUR_SECTIONS))
            .unwrap()
            .prompt_tokens;
        let icl = |mode: &'static str, start: Option<f32>, end: Option<f32>| {
            YueRenderShape::new(&YueRequestFacts {
                icl_mode: Some(mode),
                icl_start_secs: start,
                icl_end_secs: end,
                ..facts(FOUR_SECTIONS)
            })
            .unwrap()
        };
        let window = |shape: &YueRenderShape| {
            let p = shape.icl.expect("ICL priced");
            (p.tracks, p.start_secs, p.end_secs, p.window_secs())
        };

        // Both ends absent: the upstream 0–30 s default; dual = 2 × 50 tokens/s.
        let default = icl("Dual", None, None);
        assert_eq!(window(&default), (2, 0.0, 30.0, 30.0));
        assert_eq!(default.prompt_tokens, base + 3000);
        // Explicit window, single mix: 20 s × 50 = 1000 tokens.
        let explicit = icl("single", Some(5.0), Some(25.0));
        assert_eq!(window(&explicit), (1, 5.0, 25.0, 20.0));
        assert_eq!(explicit.prompt_tokens, base + 1000);
        // Absent end = the upstream default end of 30 s whatever the start: 30 − 10 = 20 s.
        let open_end = icl("dual", Some(10.0), None);
        assert_eq!(window(&open_end), (2, 10.0, 30.0, 20.0));
        assert_eq!(open_end.prompt_tokens, base + 2000);
        // Absent start = 0: a long explicit end is priced in full (0–90 s dual = 9000 tokens).
        let long_window = icl("dual", None, Some(90.0));
        assert_eq!(window(&long_window), (2, 0.0, 90.0, 90.0));
        assert_eq!(long_window.prompt_tokens, base + 9000);

        // A longer window moves the estimate, and the refusal names the window it priced.
        let entry = builtin("yue_en_icl");
        let short = estimate(&entry, &explicit, YueLane::Dedicated).unwrap();
        let long = estimate(&entry, &long_window, YueLane::Dedicated).unwrap();
        assert!(long.stage1_kv_bytes > short.stage1_kv_bytes);
        let message = refusal(decide("yue_en_icl", &long, &long_window, Some(&mac(1.0))));
        assert!(
            message.contains("2-track ICL reference window of 90.0 s (0.0–90.0 s)"),
            "{message}"
        );
    }

    /// An entry that cannot be priced is refused BEFORE the hardware budget is probed — on every
    /// lane (a CUDA probe shells out to nvidia-smi; a Mac probe reads the unified-memory total).
    #[test]
    fn an_unpriceable_entry_is_refused_before_any_hardware_probe() {
        let mut entry = json!({"downloads": [{"variant": "q4", "estimatedSizeBytes": GIB}]});
        entry["family"] = json!("yue");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let before = BUDGET_PROBES.with(std::cell::Cell::get);
        let err = rt
            .block_on(check("yue_en_cot", &entry, &facts(FOUR_SECTIONS), "0"))
            .unwrap_err();
        assert!(err.to_string().contains("cannot price"), "{err}");
        assert_eq!(
            BUDGET_PROBES.with(std::cell::Cell::get),
            before,
            "the hardware budget was probed before the catalog entry was priced"
        );
        // A priceable entry does probe (so the counter is live, not vacuous).
        let _ = rt.block_on(check(
            "yue_en_cot",
            &builtin("yue_en_cot"),
            &facts(FOUR_SECTIONS),
            "0",
        ));
        assert_eq!(BUDGET_PROBES.with(std::cell::Cell::get), before + 1);
    }

    #[test]
    fn an_incomplete_catalog_entry_fails_closed_with_a_reason() {
        let entry = json!({"downloads": [{"variant": "q4", "estimatedSizeBytes": GIB}]});
        let why = estimate(
            &entry,
            &shape(YueTier::Q4, 2, 3000, true),
            YueLane::Dedicated,
        )
        .unwrap_err();
        assert!(why.contains("stage-2"), "{why}");
        // Timers + IO enabled so a hardware probe (nvidia-smi under a timeout) could run here
        // without panicking: the test must fail on WHAT is checked, not on the runtime.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut yue = entry.clone();
        yue["family"] = json!("yue");
        let err = rt
            .block_on(check("yue_en_cot", &yue, &facts(FOUR_SECTIONS), "0"))
            .unwrap_err();
        assert!(err.to_string().contains("cannot price"), "{err}");
        let untiered = YueRequestFacts {
            tier: None,
            ..facts(FOUR_SECTIONS)
        };
        let err = rt
            .block_on(check("yue_en_cot", &builtin("yue_en_cot"), &untiered, "0"))
            .unwrap_err();
        assert!(err.to_string().contains("no tier resolved"), "{err}");
        // A non-YuE model is never touched by this gate.
        assert!(!is_yue(&json!({"family": "ace"})));
        assert!(rt
            .block_on(check("ace_step", &json!({"family": "ace"}), &untiered, "0"))
            .is_ok());
    }

    #[test]
    fn the_dedicated_lane_prices_analytic_residency_plus_measured_cuda_terms() {
        let entry = builtin("yue_en_icl");
        let s = YueRenderShape::new(&YueRequestFacts {
            icl_mode: Some("dual"),
            icl_clip_secs: Some(240.0),
            ..facts(FOUR_SECTIONS)
        })
        .unwrap();
        let cuda = estimate(&entry, &s, YueLane::Dedicated).unwrap();
        let metal = estimate(&entry, &s, YueLane::Unified).unwrap();
        assert_eq!(cuda.unified_load_transient_bytes, 0);
        assert_eq!(cuda.unified_workspace_envelope_bytes, 0);
        assert_eq!(cuda.unified_icl_encoder_bytes, 0);
        assert_eq!(cuda.unified_stage1_residue_bytes, 0);
        assert_eq!(cuda.unified_codec_activation_bytes, 0);
        assert_eq!(cuda.unified_stage2_residue_bytes, 0);
        // CUDA prices the analytic residency plus cudarc's 5% pool envelope on the non-weight part.
        assert_eq!(
            cuda.stage_bytes(YueStage::Stage1),
            cuda.stage1_weights_bytes
                + cuda.stage1_kv_bytes
                + cuda.stage1_attention_bytes
                + cuda.dedicated_pool_stage1_bytes
        );
        assert_eq!(
            cuda.dedicated_pool_stage1_bytes,
            scale(cuda.stage1_kv_bytes + cuda.stage1_attention_bytes, 0.05)
        );
        assert_eq!(metal.dedicated_pool_stage1_bytes, 0);
        assert_eq!(metal.dedicated_pool_stage2_bytes, 0);
        // The measured CUDA stage-2 allowance is CUDA-scoped: Metal carries none of it.
        assert_eq!(metal.dedicated_stage2_non_kv_bytes, 0);
        assert_eq!(
            cuda.dedicated_stage2_non_kv_bytes,
            cuda_stage2_non_kv_bytes(cuda.tier)
        );
        assert!(cuda.dedicated_stage2_non_kv_bytes > 0);
        // The stage-2 prefill tile is physical and tiny on both lanes (4 × 304 tokens ≈ 0.03 GiB).
        assert_eq!(metal.stage2_attention_bytes, cuda.stage2_attention_bytes);
        assert!(gib(cuda.stage2_attention_bytes) < 0.05);
        // The same render on Metal prices strictly more at every LM/codec stage.
        for stage in [YueStage::Stage1, YueStage::Stage2, YueStage::Codec] {
            assert!(
                metal.stage_bytes(stage) > cuda.stage_bytes(stage),
                "{stage:?}"
            );
        }
    }

    #[test]
    fn metal_codec_decode_is_one_chunk_window_plus_a_small_per_second_term() {
        const MIB: u64 = 1 << 20;
        let per_sec = UNIFIED_CODEC_BYTES_PER_SONG_SEC;
        // The xcodec chunk window (250 + 2 × 12 = 274 frames → 22.4 MB) allocates a 32 MiB buffer per
        // tensor at any song length; only the per-second host term grows.
        let chunk = 16 * 32 * MIB;
        assert_eq!(unified_codec_activation_bytes(3_000), chunk + 60 * per_sec);
        assert_eq!(
            unified_codec_activation_bytes(12_000),
            chunk + 240 * per_sec
        );
        // A song shorter than one window decodes in one smaller window: 100 frames → 8.2 MB → 8 MiB.
        assert_eq!(
            unified_codec_activation_bytes(100),
            16 * 8 * MIB + 2 * per_sec
        );
        // The chunk part is flat in length — a 4× longer song adds only 180 s of the per-second term.
        assert_eq!(
            unified_codec_activation_bytes(12_000) - unified_codec_activation_bytes(3_000),
            180 * per_sec
        );

        // The 8 × 3000 song (240 s bound) no longer binds: stage 1 does.
        let entry = builtin("yue_en_cot");
        let eight = estimate(&entry, &shape(YueTier::Q4, 8, 3000, true), YueLane::Unified).unwrap();
        assert_eq!(eight.song_secs_bound, 240.0);
        assert_eq!(eight.floor().0, YueStage::Stage1);
        assert!(gib(eight.stage_bytes(YueStage::Codec)) < 4.0);
        // Only an extreme budget the API still admits (100 × 16 382 tokens ≈ 4.5 h of song) makes
        // the decode bind; the refusal then says so and names the lever.
        let huge = shape(YueTier::Q4, 100, 16_382, true);
        let e = estimate(&entry, &huge, YueLane::Unified).unwrap();
        assert_eq!(e.floor().0, YueStage::Codec);
        let message = refusal(decide("yue_en_cot", &e, &huge, Some(&mac(64.0))));
        assert!(message.contains("xcodec/Vocos decode"), "{message}");
        assert!(message.contains("shorter song"), "{message}");
    }

    #[test]
    fn a_long_reference_clip_is_refused_with_the_shorter_clip_lever() {
        let entry = builtin("yue_en_icl");
        let facts_with = |clip: Option<f64>| YueRequestFacts {
            icl_mode: Some("dual"),
            icl_clip_secs: clip,
            ..facts(FOUR_SECTIONS)
        };
        let budget = mac(12.0);
        // Before decoding, the window end (30 s) stands in for the clip: admitted.
        let pre = YueRenderShape::new(&facts_with(None)).unwrap();
        let e = estimate(&entry, &pre, YueLane::Unified).unwrap();
        assert!(matches!(
            decide("yue_en_icl", &e, &pre, Some(&budget)),
            YueAdmission::Admit
        ));
        // The decoded clip is 600 s: refused, and the lever is the clip — trimming it would fit.
        let post = YueRenderShape::new(&facts_with(Some(600.0))).unwrap();
        let e = estimate(&entry, &post, YueLane::Unified).unwrap();
        assert!(e.unified_icl_clip_excess_bytes > 0);
        let message = refusal(decide("yue_en_icl", &e, &post, Some(&budget)));
        assert!(message.contains("shorter reference clip"), "{message}");
        assert!(message.contains("decoded clip of 600 s"), "{message}");
        // A render too big even with a window-length clip keeps its own stage lever.
        let message = refusal(decide("yue_en_icl", &e, &post, Some(&mac(8.0))));
        assert!(!message.contains("shorter reference clip"), "{message}");
    }

    #[test]
    fn the_metal_icl_encoder_is_priced_by_the_whole_clip_not_the_window() {
        let entry = builtin("yue_en_icl");
        let icl = |clip: Option<f64>| {
            YueRenderShape::new(&YueRequestFacts {
                icl_mode: Some("dual"),
                icl_clip_secs: clip,
                ..facts(FOUR_SECTIONS)
            })
            .unwrap()
        };
        // Before the clip is decoded, the window end (30 s) stands in for it.
        let pre = icl(None);
        assert_eq!(pre.icl.unwrap().clip_secs, 30.0);
        let long = icl(Some(600.0));
        assert_eq!(long.icl.unwrap().window_secs(), 30.0, "same window");
        let pre = estimate(&entry, &pre, YueLane::Unified).unwrap();
        let long = estimate(&entry, &long, YueLane::Unified).unwrap();
        assert_eq!(
            pre.unified_icl_encoder_bytes,
            unified_icl_encoder_bytes(30.0)
        );
        assert!(long.unified_icl_encoder_bytes > pre.unified_icl_encoder_bytes);
        // The encoder's pool stays with the LM stages that follow it.
        assert!(long.stage_bytes(YueStage::Stage1) > pre.stage_bytes(YueStage::Stage1));
        // No ICL ⇒ no encoder phase.
        let plain = estimate(&entry, &shape(YueTier::Q4, 2, 3000, true), YueLane::Unified).unwrap();
        assert_eq!(plain.unified_icl_encoder_bytes, 0);
    }

    /// The Metal envelope against every render the sc-19387 campaign captured through the API +
    /// worker job path on an M-series Mac (candle-Metal; inference @ d5b18019b, and @ 1744de6e for the
    /// song-length-dependent rows re-captured after the chunked codec decode landed): the kernel's
    /// lifetime-max `phys_footprint` of a fresh worker per render, in GiB. Each row is the exact
    /// request the campaign submitted (genre tags, lyrics, segments, token budget, ICL window, the
    /// decoded clip length). The invariant is coverage — the Metal estimate never prices a captured
    /// render below what it used — plus that the analytic (CUDA) figure under-priced every one,
    /// which is why the Metal terms exist.
    #[test]
    fn every_measured_metal_render_is_covered() {
        const TAGS: &str = "inspiring female uplifting pop airy vocal electronic bright vocal";
        const VERSE: &str = "Morning light is falling on the harbor wall\nEvery gull is calling and I hear it all\nPaper boats are drifting where the river bends\nCarry every promise to the waiting friends";
        const CHORUS: &str = "Hold on, hold on, the tide is turning home\nSing it loud, sing it out, you are not alone\nHold on, hold on, the lights are coming through\nEvery road I wander brings me back to you";
        const BRIDGE: &str = "Quiet in the evening when the lanterns glow\nCounting all the reasons that I never know";
        let two = format!("[verse]\n{VERSE}\n\n[chorus]\n{CHORUS}");
        let three = format!("{two}\n\n[verse]\n{VERSE}");
        let eight = [
            "verse", "chorus", "verse", "chorus", "bridge", "chorus", "verse", "chorus",
        ]
        .iter()
        .map(|label| {
            let text = match *label {
                "verse" => VERSE,
                "chorus" => CHORUS,
                _ => BRIDGE,
            };
            format!("[{label}]\n{text}")
        })
        .collect::<Vec<_>>()
        .join("\n\n");
        struct Capture<'a> {
            name: &'a str,
            model: &'a str,
            tier: YueTier,
            lyrics: &'a str,
            segments: Option<u32>,
            max_new_tokens: Option<u32>,
            /// (window start, window end, decoded clip seconds) of a dual reference.
            icl: Option<(Option<f32>, Option<f32>, f64)>,
            measured_gib: f64,
        }
        let row =
            |name, model, tier, lyrics, segments, max_new_tokens, icl, measured_gib| Capture {
                name,
                model,
                tier,
                lyrics,
                segments,
                max_new_tokens,
                icl,
                measured_gib,
            };
        use YueTier::{Bf16, Q4, Q8};
        let captures = [
            row(
                "en_cot q4 default",
                "yue_en_cot",
                Q4,
                &two,
                None,
                None,
                None,
                8.419,
            ),
            row(
                "en_cot q8 default",
                "yue_en_cot",
                Q8,
                &two,
                None,
                None,
                None,
                13.580,
            ),
            row(
                "en_cot bf16 default",
                "yue_en_cot",
                Bf16,
                &two,
                None,
                None,
                None,
                14.095,
            ),
            row(
                "en_cot q4 10 s",
                "yue_en_cot",
                Q4,
                &two,
                Some(1),
                Some(1000),
                None,
                8.419,
            ),
            row(
                "en_cot q4 2x3500",
                "yue_en_cot",
                Q4,
                &two,
                Some(2),
                Some(3500),
                None,
                8.423,
            ),
            // The song-length-dependent rows (q4 default, 2x3500, this 89 s one and the three
            // 205–218 s songs) were re-captured at inference 1744de6e (chunked decode); stage 1
            // binds each of them now.
            row(
                "en_cot q4 89 s",
                "yue_en_cot",
                Q4,
                &three,
                Some(3),
                None,
                None,
                8.418,
            ),
            row(
                "en_cot q4 218 s",
                "yue_en_cot",
                Q4,
                &eight,
                Some(8),
                None,
                None,
                10.329,
            ),
            row(
                "en_cot q8 205 s",
                "yue_en_cot",
                Q8,
                &eight,
                Some(8),
                None,
                None,
                13.580,
            ),
            row(
                "en_cot bf16 205 s",
                "yue_en_cot",
                Bf16,
                &eight,
                Some(8),
                None,
                None,
                18.077,
            ),
            row(
                "en_icl q8 default",
                "yue_en_icl",
                Q8,
                &two,
                None,
                None,
                Some((None, None, 60.0)),
                15.722,
            ),
            row(
                "en_icl bf16 default",
                "yue_en_icl",
                Bf16,
                &two,
                None,
                None,
                Some((None, None, 60.0)),
                16.706,
            ),
            row(
                "en_icl q4 default",
                "yue_en_icl",
                Q4,
                &two,
                None,
                None,
                Some((None, None, 60.0)),
                10.533,
            ),
            row(
                "en_icl q4 0-120 s",
                "yue_en_icl",
                Q4,
                &two,
                Some(2),
                Some(2000),
                Some((Some(0.0), Some(120.0), 217.68)),
                14.381,
            ),
            row(
                "en_icl q8 0-120 s",
                "yue_en_icl",
                Q8,
                &two,
                Some(2),
                Some(2000),
                Some((Some(0.0), Some(120.0), 217.68)),
                17.239,
            ),
            row(
                "en_icl bf16 0-120 s",
                "yue_en_icl",
                Bf16,
                &two,
                Some(2),
                Some(2000),
                Some((Some(0.0), Some(120.0), 217.68)),
                20.965,
            ),
        ];
        for c in &captures {
            let s = YueRenderShape::new(&YueRequestFacts {
                tier: Some(c.tier),
                segments: c.segments,
                max_new_tokens: c.max_new_tokens,
                guidance: None,
                icl_mode: c.icl.map(|_| "dual"),
                icl_start_secs: c.icl.and_then(|(start, _, _)| start),
                icl_end_secs: c.icl.and_then(|(_, end, _)| end),
                icl_clip_secs: c.icl.map(|(_, _, clip)| clip),
                prompt: TAGS,
                lyrics: c.lyrics,
            })
            .unwrap();
            let entry = builtin(c.model);
            let metal = gib(estimate(&entry, &s, YueLane::Unified).unwrap().floor().1);
            let analytic = gib(estimate(&entry, &s, YueLane::Dedicated).unwrap().floor().1);
            assert!(
                metal >= c.measured_gib,
                "{}: Metal estimate {metal:.2} GiB < measured {:.2} GiB",
                c.name,
                c.measured_gib
            );
            assert!(analytic < c.measured_gib, "{}: {analytic:.2}", c.name);
        }
    }

    /// The chunked decode stage (inference 1744de6e) against its captured phase peaks: the max
    /// `phys_footprint` inside the job's "Decoding audio" interval, in GiB, for all eight chunked
    /// re-captures (CoT; seconds = the song the render produced, `max_new_tokens` the budget the
    /// gate prices). The stage never binds these renders, so the render-level test above cannot see
    /// it; this one asserts the decode term prices each phase at ≥ 1.1× (≥ 1.13× measured).
    #[test]
    fn every_measured_chunked_decode_phase_is_covered_with_margin() {
        use YueTier::{Bf16, Q4, Q8};
        // (model, tier, segments, max_new_tokens, measured decode-phase peak GiB) — all 8 chunked
        // re-captures.
        let phases = [
            ("yue_en_cot", Q4, 2, 3000, 1.913),    // 60.0 s
            ("yue_zh_cot", Q4, 2, 3000, 1.832),    // 60.0 s
            ("yue_jp_kr_cot", Q4, 2, 3000, 1.882), // 60.0 s
            ("yue_en_cot", Q4, 2, 3500, 1.930),    // 63.1 s of a 70 s budget
            ("yue_en_cot", Q4, 3, 3000, 2.069),    // 88.9 s
            ("yue_en_cot", Q4, 8, 3000, 2.702),    // 217.7 s
            ("yue_en_cot", Q8, 8, 3000, 2.800),    // 205.2 s
            ("yue_en_cot", Bf16, 8, 3000, 3.261),  // 205.2 s
        ];
        for (model, tier, segments, max_new, measured) in phases {
            let e = estimate(
                &builtin(model),
                &shape(tier, segments, max_new, true),
                YueLane::Unified,
            )
            .unwrap();
            let priced = gib(e.stage_bytes(YueStage::Codec));
            assert!(
                priced >= 1.1 * measured,
                "{tier:?} {segments}x{max_new}: decode priced {priced:.2} GiB < 1.1 x {measured:.2}"
            );
        }
    }

    /// The Dedicated (CUDA) lane against every render of the sc-19387 CUDA capture (inference#1083,
    /// run 36258288357: RTX PRO 6000 Blackwell, `candle-audio-yue/tests/cuda_memory_real_weights.rs`,
    /// the Metal campaign's genre tags, lyrics and shapes). Each measured value is GiB above the
    /// card's pre-run baseline — so it includes the ~0.6 GiB CUDA context — taken as the max of the
    /// 500 ms nvidia-smi series, the 20 ms device series and the candle pool's reserved high + 0.6
    /// (the 500 ms series under-reads short phases such as the bf16 load). `stage2_load` is not a row:
    /// its window holds stage 1's teardown (`engine.rs:193`), i.e. stage 1's resident set.
    ///
    /// The gate compares floor + the dedicated-VRAM reserve (2.0 GB: context, cuBLAS, modules,
    /// fragmentation) against free VRAM, so that is what each measurement is held to: every phase
    /// is covered by its stage + reserve (≥ 1.0×), and every render's peak by floor + reserve
    /// ≥ 1.1×.
    #[test]
    fn every_measured_cuda_render_is_covered() {
        const TAGS: &str = "inspiring female uplifting pop airy vocal electronic bright vocal";
        const VERSE: &str = "Morning light is falling on the harbor wall\nEvery gull is calling and I hear it all\nPaper boats are drifting where the river bends\nCarry every promise to the waiting friends";
        const CHORUS: &str = "Hold on, hold on, the tide is turning home\nSing it loud, sing it out, you are not alone\nHold on, hold on, the lights are coming through\nEvery road I wander brings me back to you";
        const BRIDGE: &str = "Quiet in the evening when the lanterns glow\nCounting all the reasons that I never know";
        let two = format!("[verse]\n{VERSE}\n\n[chorus]\n{CHORUS}");
        let eight = [
            "verse", "chorus", "verse", "chorus", "bridge", "chorus", "verse", "chorus",
        ]
        .iter()
        .map(|label| {
            let text = match *label {
                "verse" => VERSE,
                "chorus" => CHORUS,
                _ => BRIDGE,
            };
            format!("[{label}]\n{text}")
        })
        .collect::<Vec<_>>()
        .join("\n\n");
        let reserve = crate::fit_gate::dedicated_vram_reserve().gb;
        use YueTier::{Bf16, Q4, Q8};
        // (case, tier, peak, stage1_load, stage1_decode, stage2, decode) — GiB above baseline.
        let rows = [
            ("cot_default", Q4, 5.711, 4.787, 5.711, 4.963, 1.276),
            ("cot_default", Q8, 8.336, 7.381, 8.336, 5.743, 1.307),
            ("cot_default", Bf16, 13.118, 12.225, 13.118, 7.026, 1.245),
            ("icl_default", Q4, 6.346, 4.813, 6.346, 5.003, 1.276),
            ("icl_default", Q8, 8.940, 7.407, 8.940, 5.753, 1.307),
            ("icl_default", Bf16, 13.784, 12.251, 13.784, 7.034, 1.245),
            ("cot_worst", Q4, 8.213, 4.787, 8.213, 4.995, 1.432),
            ("cot_worst", Q8, 10.807, 7.381, 10.807, 5.682, 1.401),
            ("cot_worst", Bf16, 15.618, 12.225, 15.618, 7.026, 1.307),
            ("icl_long", Q4, 8.253, 4.813, 8.253, 5.003, 1.307),
            ("icl_long", Q8, 10.815, 7.407, 10.815, 5.784, 1.338),
            ("icl_long", Bf16, 15.721, 12.251, 15.721, 7.034, 1.213),
        ];
        for (case, tier, peak, load, s1, s2, decode) in rows {
            let (model, lyrics, segments, max_new, icl) = match case {
                "cot_default" => ("yue_en_cot", &two, None, None, None),
                "icl_default" => ("yue_en_icl", &two, None, None, Some((None, None))),
                "cot_worst" => ("yue_en_cot", &eight, Some(8), None, None),
                _ => (
                    "yue_en_icl",
                    &two,
                    Some(2),
                    Some(2000),
                    Some((Some(0.0), Some(120.0))),
                ),
            };
            let shape = YueRenderShape::new(&YueRequestFacts {
                tier: Some(tier),
                segments,
                max_new_tokens: max_new,
                guidance: None,
                icl_mode: icl.map(|_| "dual"),
                icl_start_secs: icl.and_then(|(start, _)| start),
                icl_end_secs: icl.and_then(|(_, end)| end),
                icl_clip_secs: None,
                prompt: TAGS,
                lyrics,
            })
            .unwrap();
            let e = estimate(&builtin(model), &shape, YueLane::Dedicated).unwrap();
            let with_reserve = |bytes: u64| gib(bytes) + reserve;
            for (phase, priced, measured) in [
                ("stage1_load", with_reserve(e.stage1_load_bytes()), load),
                ("stage1_decode", with_reserve(e.stage1_run_bytes()), s1),
                ("stage2", with_reserve(e.stage_bytes(YueStage::Stage2)), s2),
                (
                    "decode",
                    with_reserve(e.stage_bytes(YueStage::Codec)),
                    decode,
                ),
            ] {
                assert!(
                    priced >= measured,
                    "{case} {tier:?} {phase}: priced {priced:.2} < measured {measured:.2} GiB"
                );
            }
            // The stage residencies alone cover each phase's pool (the measurement less the context).
            for (phase, priced, measured) in [
                ("stage1_decode", gib(e.stage1_run_bytes()), s1 - 0.6),
                ("stage2", gib(e.stage_bytes(YueStage::Stage2)), s2 - 0.6),
            ] {
                assert!(
                    priced >= measured,
                    "{case} {tier:?} {phase} pool: priced {priced:.2} < {measured:.2} GiB"
                );
            }
            let floor = with_reserve(e.floor().1);
            assert!(
                floor >= 1.1 * peak,
                "{case} {tier:?}: floor + reserve {floor:.2} < 1.1 x peak {peak:.2} GiB"
            );
        }
    }
}
