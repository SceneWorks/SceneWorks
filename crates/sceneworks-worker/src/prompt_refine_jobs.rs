//! Native prompt refinement (epic 5095): candle on Windows/CUDA (sc-5525) + MLX on macOS (sc-5552).
//!
//! Routes the `prompt_refine` job to a native LLM provider through the unified LLM engine (epic 7153)
//! — a generic `core_llm::TextLlm` resolved model-first via `crate::inference_runtime::load_for_model`
//! (Anubis-Mini-8B, sc-6550), so the dispatch body is one backend-agnostic path: macOS (sc-7158) picks
//! mlx-llm's `mlx-llama`, the Windows/CUDA candle build (sc-7404) picks candle-llm's `candle-llama`.
//! Both retired their bespoke hand-rolled Llama decoders (`mlx-gen-prompt-refine` /
//! `candle-gen-prompt-refine`). Every shipping platform now has a native provider; a build with
//! neither (e.g. a candle-less Linux worker) simply never advertises the `prompt_refine`
//! capability, so the job is never dispatched to it.
//!
//! The `TextLlm` contract is generic (`system` + `prompt` + sampling → text), so the
//! prompt-refinement PRODUCT logic that lived in `prompt_refine.py` moves here caller-side: the
//! rewrite rules + image/video/audio medium switch + guide assembly (`build_refine_system_prompt`, into the
//! request `system`) and the reasoning-block / code-fence / surrounding-quote cleanup
//! (`clean_refine_output`, over the model reply). Sampling matches the Python path (temperature 0.7,
//! top_p 0.9), as does the empty-output → error behavior and the `{originalPrompt, refinedPrompt}`
//! result shape. The output budget no longer does: the Python path's 512 tokens could not cover the
//! `MAX_PROMPT_CHARS` contract once this task began carrying the per-shot film refine (sc-24029) —
//! see `DEFAULT_REFINE_MAX_NEW_TOKENS`.

use super::*;
#[cfg(native_lane)]
#[path = "prompt_refine_parse.rs"]
mod parse;
#[cfg(native_lane)]
use parse::{parse_refine_request, H3Expand, H3ExpandReply, RefineRequest};
#[cfg(native_lane)]
#[path = "prompt_refine_finalize.rs"]
mod finalize;
#[cfg(any(test, native_lane))]
pub(crate) use crate::text_clean::clean_json_output;
#[cfg(any(test, native_lane))]
use crate::text_clean::{first_ci, strip_reasoning_and_fence};
#[cfg(native_lane)]
use finalize::{finalize_refine_job, RefineCompletion};
#[cfg(any(test, native_lane))]
use sceneworks_core::request_validation::utility_validation::{
    VIDEO_MOTION_DESCRIBE_PROMPT, VIDEO_MOTION_DESCRIBE_TASK,
};

// The prompt-refinement / magic-prompt checkpoint — the coherent Anubis-8B (sc-6550 bake-off). It
// serves BOTH the free-text "Refine my prompt" rewrite AND the Ideogram magic-prompt JSON caption:
// the bake-off found the old 3B (and plain Llama-3.1-8B, stock + abliterated) stochastically emit
// SEMANTICALLY-DEGENERATE captions (subject as a `text` element, a reflexive transparent background)
// that placeholder Ideogram 4 at 1024²/48, while Anubis avoids them. Loads on this same config-driven
// Llama seam with no conversion (stock bf16, ~16GB). Overridable per-job via `payload.model`.
#[cfg(native_lane)]
const DEFAULT_REFINE_MODEL: &str = "TheDrummer/Anubis-Mini-8B-v1";
#[cfg(any(test, native_lane))]
const CANCEL_MESSAGE: &str = "Prompt refinement canceled by user.";
// Output-length cap. The two caption tasks (magic-prompt + image_caption) emit a full Ideogram JSON
// caption — multi-element, with bboxes, #RRGGBB palettes and (since sc-8199) optional per-element
// palettes — which truncates well past 2048 tokens on busy images (sc-8210: `EOF while parsing a
// list` mid-`elements`). 4096 ≈ ~11.6k chars of headroom; a well-formed caption emits EOS far below
// the cap, so a higher ceiling only rescues the truncating cases. Callers may still override via the
// `maxNewTokens` payload field.
#[cfg(any(test, native_lane))]
const DEFAULT_CAPTION_MAX_NEW_TOKENS: u32 = 4096;
// The free-text rewrite was budgeted as a one-liner (512 tokens) when its only caller refined a
// single sentence. It is now also the per-shot film refine (`film_planner.rs` sends no `task`, so a
// shot prompt classifies as `Rewrite`), whose output contract is `MAX_PROMPT_CHARS` = 4000 chars of
// multi-field MiniMax-H3 prose.
//
// Sized from MEASUREMENT, not from a nominal ratio: sc-24029's six shot rewrites at the old 512-token
// cap emitted 1584-2922 chars (`a5-image/smoke.log` in that story's evidence dir), i.e. this
// refiner's prose runs ~5.7 chars/token and 512 tokens tops out around 2900 chars — BELOW the
// 4000-char contract, so a rewrite with more to say stopped on `MaxTokens` mid-sentence rather than
// on EOS (a film shot shipped cut at 3026/4000 chars). At that measured ratio the contract needs only
// ~700 tokens; 1536 is a little over twice that, so the contract is reachable with real headroom for
// a denser rewrite. A rewrite that has said what it has to say still emits EOS far below the cap, so
// this only rescues the truncating cases.
//
// `the_rewrite_budget_covers_the_refined_prompt_char_contract` guards it at 2.83 chars/token, which
// is deliberately NOT the prose ratio above: it is the conservative floor the JSON-caption path
// implies (4096 ≈ ~11.6k chars), so the assertion holds even for the densest output this task can
// emit. 1536 clears that floor too (~4350 chars).
#[cfg(any(test, native_lane))]
const DEFAULT_REFINE_MAX_NEW_TOKENS: u32 = 1536;
// Detailed prose needs room for each subject's pose and the full scene, beyond the former
// short-paragraph budget. Tags retain their output contract within the same ceiling.
#[cfg(any(test, native_lane))]
const DEFAULT_DESCRIBE_MAX_NEW_TOKENS: u32 = 2048;
// Visual reasoning and the final scene description share this bounded budget on models that
// support reasoning. The non-reasoning 8B path keeps its existing answer-only ceiling.
#[cfg(native_lane)]
pub(crate) const REASONING_DESCRIBE_MAX_NEW_TOKENS: u32 = 8192;
// A whole shot plan is the longest reply this job ever emits — one JSON object carrying every shot's
// prompt, states, framing and sound (sc-22713). Truncation there is not a degraded plan but an
// unparseable one, so it takes the same generous ceiling the captions take.
#[cfg(any(test, native_lane))]
const DEFAULT_FILM_PLAN_MAX_NEW_TOKENS: u32 = 4096;
// Resolve the output token budget: an explicit positive `maxNewTokens` override wins; otherwise the
// per-task default (the JSON tasks need the larger cap so the object closes; the prose-describe task
// sits in between). Keyed on the task value itself rather than on booleans re-derived per call site.
#[cfg(any(test, native_lane))]
fn resolve_max_new_tokens(
    payload: &serde_json::Map<String, Value>,
    task: RefineTask,
    // sc-24113: the Qwen rewrite's budget is PER REWRITER (the two cards publish different
    // ceilings), and which rewriter applies is a property of the REQUEST, not of the task. `None`
    // for every other task, and for a rewrite it falls back to the smaller of the two — never to
    // the worker's caption ceiling, which is far below either card.
    rewriter: Option<crate::qwen_prompt_rewrite::Rewriter>,
) -> u32 {
    explicit_max_new_tokens(payload).unwrap_or(match task {
        RefineTask::MagicPrompt | RefineTask::ImageCaption => DEFAULT_CAPTION_MAX_NEW_TOKENS,
        RefineTask::FilmPlan => DEFAULT_FILM_PLAN_MAX_NEW_TOKENS,
        RefineTask::QwenImageRewrite => rewriter
            .unwrap_or(crate::qwen_prompt_rewrite::Rewriter::TextToImage)
            .max_new_tokens(),
        RefineTask::MiniMaxH3ImageExpand => DEFAULT_CAPTION_MAX_NEW_TOKENS,
        RefineTask::ImageDescribe | RefineTask::VideoMotionDescribe => {
            DEFAULT_DESCRIBE_MAX_NEW_TOKENS
        }
        RefineTask::Rewrite => DEFAULT_REFINE_MAX_NEW_TOKENS,
    })
}

#[cfg(any(test, native_lane))]
fn explicit_max_new_tokens(payload: &serde_json::Map<String, Value>) -> Option<u32> {
    payload
        .get("maxNewTokens")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 0)
}

/// The engine-built H3 expansion `request` (SW-7102) as the job runs it: the request
/// [`adopt_prepared_request`] makes (the engine's messages, recipe, budget, reasoning knobs and
/// reply schema, with this job's cancel flag, progress observer and KV opt-in), sending `auto`
/// with the measured verify layout from `block_draft` (`SW-7430` / `OPT-3`), or dropping
/// speculation cleanly in optimized composition (`allow_block_draft == false`).
#[cfg(any(test, native_lane))]
pub(crate) fn prepare_expansion_request_with_draft(
    request: gen_core::core_llm::TextLlmRequest,
    cancel: gen_core::core_llm::CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
    allow_block_draft: bool,
) -> gen_core::core_llm::TextLlmRequest {
    let mut request = adopt_prepared_request(request, cancel, kv_compression);
    (request.speculative, request.speculative_verify) =
        crate::block_draft::expansion_speculation(block_draft, allow_block_draft);
    request
}

/// Convenience wrapper over [`prepare_expansion_request_with_draft`] using the default resident
/// expansion speculation (`allow_block_draft = true`, no custom draft verify override).
#[cfg(test)]
pub(crate) fn prepare_expansion_request(
    request: gen_core::core_llm::TextLlmRequest,
    cancel: gen_core::core_llm::CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    prepare_expansion_request_with_draft(request, cancel, kv_compression, None, true)
}

/// Apply the reply's JSON constraint only when it cannot capture a reasoning model inside its
/// thinking channel. Qwen3.6 opens `<think>` in the rendered generation prompt for both `Enabled`
/// and `Auto`; a JSON mask then rejects the `</think>` marker, so the complete JSON value lands in
/// `TextLlmOutput::thinking` and the final-answer text is empty. A no-think request renders a closed
/// reasoning block before generation and remains safe to constrain. Models without a thinking mode
/// (including the default Anubis refiner) also keep the reply constraint in every mode. `reply` is
/// the task's constraint: its reply schema (SW-7403), or `None` for a prose task. It is first
/// narrowed to what the model enforces ([`supported_reply_constraint`]).
#[cfg(any(test, native_lane))]
pub(crate) fn json_decode_constraint(
    reply: Option<gen_core::core_llm::Constraint>,
    capabilities: &gen_core::core_llm::TextLlmCapabilities,
    thinking_mode: gen_core::core_llm::ThinkingMode,
) -> Option<gen_core::core_llm::Constraint> {
    use gen_core::core_llm::ThinkingMode;

    supported_reply_constraint(reply, capabilities).filter(|_| {
        !(capabilities.supports_thinking
            && matches!(thinking_mode, ThinkingMode::Enabled | ThinkingMode::Auto))
    })
}

/// The reply constraint this model can enforce (SW-7403). Model selection requires only plain
/// JSON, so a reply schema on a model that does not advertise schema enforcement falls back to
/// `Constraint::Json` rather than being refused; the parsers still check every reply.
#[cfg(any(test, native_lane))]
pub(crate) fn supported_reply_constraint(
    reply: Option<gen_core::core_llm::Constraint>,
    capabilities: &gen_core::core_llm::TextLlmCapabilities,
) -> Option<gen_core::core_llm::Constraint> {
    use gen_core::core_llm::Constraint;

    match reply {
        Some(schema @ Constraint::JsonSchema(_)) if !capabilities.supports_constraint(&schema) => {
            Some(Constraint::Json)
        }
        reply => reply,
    }
}

/// A reply schema as a decode constraint (SW-7403). Every schema SceneWorks sends is compiled at
/// the pinned inference revision by `reply_schemas_compile_and_accept_a_realistic_reply`, so a
/// failure here is a programming error, not a model or user error.
#[cfg(any(test, native_lane))]
pub(crate) fn reply_schema_constraint(schema: &Value) -> gen_core::core_llm::Constraint {
    gen_core::core_llm::Constraint::JsonSchema(
        gen_core::core_llm::JsonSchema::compile(schema)
            .unwrap_or_else(|error| panic!("a SceneWorks reply schema must compile: {error}")),
    )
}

/// The `prompt_refine` job multiplexed FOUR tasks through five scattered booleans
/// (`is_magic`/`is_image_caption`/`is_image_describe`/`is_vision_task`/`is_caption_task`) re-derived in
/// six ladders — a shape where incoherent combinations were representable and which hid the F-003
/// cancel bug (sc-8921, F-119). This enum makes the task ONE value classified once from the payload's
/// `task` discriminator; every per-task property below is a method on it, so the dispatch body reads a
/// single `match` instead of re-testing booleans. The image and text tasks include:
/// - [`Rewrite`](RefineTask::Rewrite): the default free-text "refine my prompt" rewrite (warmer sampling).
/// - [`MagicPrompt`](RefineTask::MagicPrompt): a text idea → JSON Ideogram caption (sc-5997).
/// - [`ImageCaption`](RefineTask::ImageCaption): a reference image → JSON Ideogram caption (sc-8105).
/// - [`ImageDescribe`](RefineTask::ImageDescribe): a reference image → NL prose/tags description (sc-8204).
#[cfg(any(test, native_lane))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefineTask {
    Rewrite,
    MagicPrompt,
    ImageCaption,
    ImageDescribe,
    /// Ordered frames from one shot → a plain-text caption of the visible motion.
    VideoMotionDescribe,
    /// A brief -> ONE strict JSON shot plan (sc-22713, epic 22708). Text in, JSON out, no image.
    /// Selected by the `task` discriminator like the caption tasks, because a plan is a different
    /// JOB from a prompt rewrite rather than a different target model.
    FilmPlan,
    /// Qwen-Image 2.1's OFFICIAL prompt rewriting (sc-24113, epic 24107): the user's brief or edit
    /// instruction → one strict JSON object carrying a rewritten prompt AND an aspect-ratio
    /// suggestion, produced by whichever of the two published PE checkpoints the request selects.
    ///
    /// It is a task rather than a target-model branch of [`Rewrite`](RefineTask::Rewrite) for the
    /// same reason [`FilmPlan`](RefineTask::FilmPlan) is: it runs a DIFFERENT checkpoint with a
    /// DIFFERENT (vendor-frozen) system prompt and returns a structured document, none of which the
    /// generic medium-keyed rewrite rules describe. See [`crate::qwen_prompt_rewrite`].
    QwenImageRewrite,
    /// MiniMax-H3-Image's prompt expansion (SW-7102): a short prompt, or an edit instruction with
    /// its ordered `<Picture N>` references, → one strict JSON object carrying the expanded caption
    /// and a proposed aspect ratio, from MiniMax-H3-Image-PE. The engine assembles the request from
    /// the model's own verified prompt files and parses the reply
    /// (`core_llm::minimax_h3_image_pe`); see [`crate::minimax_h3_image_prompt_expand`].
    MiniMaxH3ImageExpand,
}

#[cfg(any(test, native_lane))]
impl RefineTask {
    /// Classify the payload's `task` discriminator (case-insensitive). Any unknown/absent value is the
    /// default free-text [`Rewrite`](RefineTask::Rewrite) — the pre-refactor behavior.
    pub(crate) fn from_payload(task: Option<&str>) -> Self {
        match sceneworks_core::request_validation::utility_validation::prompt_refine_task(task) {
            "magic_prompt" => RefineTask::MagicPrompt,
            "image_caption" => RefineTask::ImageCaption,
            "image_describe" => RefineTask::ImageDescribe,
            VIDEO_MOTION_DESCRIBE_TASK => RefineTask::VideoMotionDescribe,
            "film_plan" => RefineTask::FilmPlan,
            "qwen_image_rewrite" => RefineTask::QwenImageRewrite,
            "minimax_h3_image_expand" => RefineTask::MiniMaxH3ImageExpand,
            _ => RefineTask::Rewrite,
        }
    }

    /// A vision task is driven by one or more `Content::Image` blocks.
    pub(crate) fn is_vision(self) -> bool {
        matches!(
            self,
            RefineTask::ImageCaption | RefineTask::ImageDescribe | RefineTask::VideoMotionDescribe
        )
    }

    /// Whether the task READS reference images when the payload carries them.
    ///
    /// A superset of [`is_vision`](RefineTask::is_vision), and the distinction is the point. A
    /// vision task is *driven* by its images: no prompt is required and at least one image must be
    /// present. The Qwen rewrite is driven by the user's TEXT and merely *accepts* images — the
    /// prompt is always required, and zero references is not an error but the signal that selects
    /// the text-to-image rewriter instead of the editing one.
    pub(crate) fn takes_reference_images(self) -> bool {
        self.is_vision()
            || matches!(
                self,
                RefineTask::QwenImageRewrite | RefineTask::MiniMaxH3ImageExpand
            )
    }

    /// A caption task emits a JSON-constrained Ideogram caption (the decode is grammar-masked) and is
    /// validated as a schema-valid caption. `image_describe` is a vision task but NOT a caption task
    /// (it emits unconstrained prose/tags).
    pub(crate) fn is_caption(self) -> bool {
        matches!(self, RefineTask::MagicPrompt | RefineTask::ImageCaption)
    }

    /// Whether the reply is a JSON document rather than prose, and so is cleaned by isolating the
    /// outermost `{ … }` instead of unwrapping surrounding quotes. The caption tasks and the film
    /// plan are; the free-text rewrite and the prose describe are not.
    pub(crate) fn emits_json(self) -> bool {
        self.is_caption()
            || matches!(
                self,
                RefineTask::FilmPlan
                    | RefineTask::QwenImageRewrite
                    | RefineTask::MiniMaxH3ImageExpand
            )
    }

    /// The constraint the task's reply decodes under (SW-7403): its reply schema, so a key can only
    /// be one the parser reads. The MiniMax-H3 expansion runs the engine's own request and schema;
    /// it keeps plain JSON here. The prose tasks are unconstrained. Every JSON task has one
    /// (`emits_json`), and a thinking request still drops it ([`json_decode_constraint`]).
    pub(crate) fn reply_constraint(self) -> Option<gen_core::core_llm::Constraint> {
        use sceneworks_core::{film_planner, ideogram_caption};
        let schema = match self {
            RefineTask::MagicPrompt => ideogram_caption::magic_prompt_reply_schema(),
            RefineTask::ImageCaption => ideogram_caption::caption_reply_schema(),
            RefineTask::FilmPlan => film_planner::planner_reply_schema(),
            RefineTask::QwenImageRewrite => crate::qwen_prompt_rewrite::reply_schema(),
            RefineTask::MiniMaxH3ImageExpand => return Some(gen_core::core_llm::Constraint::Json),
            RefineTask::Rewrite | RefineTask::ImageDescribe | RefineTask::VideoMotionDescribe => {
                return None;
            }
        };
        Some(reply_schema_constraint(&schema))
    }

    /// Sampling temperature: the caption tasks and the prose describe sample cool for a faithful,
    /// steady description; the free-text rewrite stays warmer for creative variation.
    pub(crate) fn temperature(self) -> f32 {
        match self {
            RefineTask::Rewrite => 0.7,
            RefineTask::MagicPrompt
            | RefineTask::ImageCaption
            | RefineTask::ImageDescribe
            | RefineTask::VideoMotionDescribe => 0.4,
            // A plan is a structured document checked field by field, and a repair round costs a
            // whole decode: sample cooler still so field names and menu values come back exactly.
            RefineTask::FilmPlan => 0.3,
            // NOT a SceneWorks choice: 1.0 is the temperature both PE model cards publish, and the
            // rewriters were tuned at it. Frozen with `top_p`/`top_k` in `qwen_prompt_rewrite`.
            RefineTask::QwenImageRewrite => crate::qwen_prompt_rewrite::REWRITE_TEMPERATURE,
            // Informational only: the expansion runs the engine-built request, whose sampling is
            // the published recipe read from the model's `request_params.json` (temperature 1.0).
            RefineTask::MiniMaxH3ImageExpand => 1.0,
        }
    }

    /// The running-progress message shown while the model decodes.
    pub(crate) fn work_message(self) -> &'static str {
        match self {
            RefineTask::ImageCaption => "Captioning image…",
            RefineTask::ImageDescribe => "Describing image…",
            RefineTask::VideoMotionDescribe => "Describing clip motion…",
            RefineTask::MagicPrompt => "Expanding to a caption…",
            RefineTask::FilmPlan => "Planning shots…",
            RefineTask::QwenImageRewrite => "Rewriting prompt…",
            RefineTask::MiniMaxH3ImageExpand => "Expanding prompt…",
            RefineTask::Rewrite => "Refining prompt…",
        }
    }

    /// The terminal completion message.
    pub(crate) fn done_message(self) -> &'static str {
        match self {
            RefineTask::MagicPrompt | RefineTask::ImageCaption => "Caption ready.",
            RefineTask::ImageDescribe => "Description ready.",
            RefineTask::VideoMotionDescribe => "Clip caption ready.",
            RefineTask::FilmPlan => "Shot plan ready.",
            // "Ready to review", not "applied": the rewrite is a suggestion the user edits and
            // accepts. The copy is part of the guarantee that nothing is replaced silently.
            RefineTask::QwenImageRewrite => "Rewritten prompt ready to review.",
            RefineTask::MiniMaxH3ImageExpand => "Expanded prompt ready to review.",
            RefineTask::Rewrite => "Prompt refined.",
        }
    }
}
/// The image-carrier invariant the generate closure asserts, as a named predicate (sc-24113).
///
/// Extracted from the `debug_assert!` so it can be tested directly: the assert itself sits AFTER a
/// provider load, so no test in this lane can reach it, and the bug it hid was a wrong predicate
/// rather than a wrong call site.
///
/// **One-directional.** "Images are present ⇒ the task declares it takes them." The converse is
/// deliberately NOT asserted: a Qwen rewrite with zero references is the legitimate text-to-image
/// case, and it is what selects the T2I rewriter over the editing one.
///
/// This replaced `carries_image == is_vision_task`, which held only while the two VISION tasks were
/// the sole image carriers. The Qwen rewrite carries images with `is_vision()` FALSE — it is driven
/// by the user's text and merely accepts pictures — so the equality panicked every I2I rewrite in a
/// debug build.
#[cfg(any(test, native_lane))]
pub(crate) fn image_carrier_invariant_holds(
    carries_image: bool,
    takes_reference_images: bool,
) -> bool {
    !carries_image || takes_reference_images
}

// Architecture-pill label for the streamed progress (mirrors the candle image/video paths): the MLX
// twin on macOS, candle on the Windows candle build.
#[cfg(target_os = "macos")]
const REFINE_BACKEND: &str = "mlx";
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const REFINE_BACKEND: &str = "candle";

// Coalesced progress-post cadence (sc-8840, F-038). The token callback publishes every token into a
// latest-wins watch channel (never blocking generation); the job loop drains only the newest value on
// this tick, so a 4096-token caption emits at most a handful of `update_job` POSTs per second instead
// of thousands of sequential per-token POSTs. 250 ms keeps the progress bar visibly smooth while
// bounding API load and fully decoupling decode speed from API latency (worse over epic-4484 LAN).
#[cfg(native_lane)]
const PROGRESS_POST_INTERVAL: Duration = Duration::from_millis(250);

// ----------------------------------------------------------------------------------------------
// Product logic (pure, platform-independent) — ported from `prompt_refine.py` so the native worker
// (candle + MLX) owns the prompt assembly + reply cleanup the generic `TextLlm` contract does not.
// Compiled in the default `cargo test` gate (so the unit tests below run on every lane) and on the
// macOS + candle builds.
// ----------------------------------------------------------------------------------------------

/// The base rewrite rules with the `{medium}` placeholders filled (`image` / `video` / `audio`).
/// Image-only photographic guidance is attached only to the image medium; audio adds protection for
/// script/lyric text so a generic rewrite cannot silently change words intended to be spoken or sung.
#[cfg(any(test, native_lane))]
fn base_rules(medium: &str) -> String {
    let mut rules = vec![
        format!("You are a prompt rewriter for a generative {medium} model."),
        format!(
            "Rewrite the user's input into a single, precise {medium} prompt that follows the \
             model's prompt guide below."
        ),
        String::new(),
        "Rules:".to_owned(),
        "- Output exactly one rewritten prompt and nothing else — no explanations, reasoning, \
         commentary, options, or labels."
            .to_owned(),
        "- Preserve the user's intent: do not change the subjects, attributes, actions, \
             relationships, or core setting they described, except details explicitly excluded by \
             the user. Do not invent or alter body support, limb positions, gaze, garments, props \
             or camera specifications. Improve wording while preserving the remaining facts."
            .to_owned(),
        "- If the user's prompt is already detailed and on-guide, make only minimal edits for \
         fluency and the requested exclusions."
            .to_owned(),
        "- Follow the guide's recommended structure, phrasing, and what-to-avoid guidance where \
         compatible with the user's exclusions. Examples in a guide are not facts to add to the scene."
            .to_owned(),
        "- Match the user's language: if their prompt is not in English, respond in the same \
         language."
            .to_owned(),
        "- Do not wrap the output in quotes, markdown, JSON, or code fences unless those are part \
         of the described scene."
            .to_owned(),
    ];
    if medium.eq_ignore_ascii_case("image") {
        // sc-13881 (epic 13879): a refined PHOTOGRAPHIC prompt must keep concrete camera/lens/
        // film-stock specifications. Trim ONLY empty praise; preserve real visual specifications.
        rules.extend([
            "- Keep concrete photographic specifications the user wrote — camera body, lens and focal \
             length, film stock, and aperture (e.g. \"85mm f/1.4\", \"Kodak Portra 400\", \"shot on a \
             50mm lens\"). These carry real visual meaning; do not drop them when trimming."
                .to_owned(),
            "- When trimming for concision, remove ONLY empty praise that adds no visual information \
             (\"masterpiece\", \"stunning\", \"premium\", \"gorgeous\", \"award-winning\", \
             \"ultra-detailed\"), never the concrete camera, lens, film-stock, or lighting details."
                .to_owned(),
        ]);
    } else if medium.eq_ignore_ascii_case("audio") {
        rules.extend([
            "- Treat the selected model guide as authoritative about whether the input is an audio \
             description, a script, or lyrics."
                .to_owned(),
            "- If the input is a script or lyrics intended to be spoken or sung, preserve its words, \
             meaning, section labels, and speaker labels. Make only minimal punctuation or formatting \
             edits unless the guide explicitly asks for another transformation."
                .to_owned(),
            "- If the input describes music or sound, prefer concrete audible attributes such as \
             instrumentation or sound source, performance, rhythm or pacing, space, dynamics, and \
             production character. Do not add visual or camera terminology."
                .to_owned(),
        ]);
    }
    rules.join("\n")
}

/// Build the `system` message for the refiner: the rewrite rules (medium chosen from the workflow)
/// plus the model's prompt guide when one is supplied. Port of the Python `build_system_prompt`.
#[cfg(any(test, native_lane))]
fn build_refine_system_prompt(guide: Option<&str>, workflow: Option<&str>) -> String {
    let medium =
        sceneworks_core::request_validation::utility_validation::prompt_refine_workflow(workflow);
    let rules = base_rules(medium);
    let guide = guide.unwrap_or("").trim();
    if guide.is_empty() {
        rules
    } else {
        format!("{rules}\n\n# Model prompt guide\n\n{guide}")
    }
}

// ----------------------------------------------------------------------------------------------
// MiniMax-H3 tailored rewrite (epic 17137, sc-17162) — the local stand-in for the WITHHELD hosted
// `H3-Context-IR` prompt-understanding component. Same shape as the Ideogram magic-prompt branch
// below: an embedded, model-keyed system prompt driving the SAME `prompt_refine` TextLlm, selected
// instead of the generic rewrite rules. It differs from magic-prompt in what selects it — Ideogram's
// asset is chosen by the payload's `task` discriminator (a caption is a different JOB), while this
// one is still the free-text Rewrite task and is chosen by the payload's `modelId` FAMILY, because
// the product difference is which model consumes the result. Opt-in end to end: nothing rewrites a
// prompt unless the user presses Refine and then Apply (`RefinePromptControl`).
// ----------------------------------------------------------------------------------------------

/// The tailored MiniMax-H3 rewrite system prompt (sc-17162), embedded verbatim and versioned like
/// the Ideogram assets, and parsed for its `[SYSTEM]` block by the same [`magic_section_from`]. Its
/// output shape is `H3-Context-IR`'s own published one — `integrated_multimodal_description:` /
/// `overall_soundscape:` / `non_diegetic_music:` plus `[Shot N] At MM:SS.mmm` timed-shot labels —
/// so the local refiner emits what the withheld hosted component would have. There is no `[USER]`
/// block: like the generic rewrite, the user turn is the user's own prompt.
#[cfg(any(test, native_lane))]
const MINIMAX_H3_REFINE_V1: &str = include_str!("minimax_h3_refine_v1.txt");

/// The seven markers MiniMax declares in H3's `tokenizer_config.json` `additional_special_tokens`
/// and NEVER TRAINED (sc-17143, story activity 18692): they appear in no vocabulary artifact, and
/// the embedding rows `transformers` assigns them are statistically indistinguishable from the
/// checkpoint's unused padding tail. The model card's examples use `<d>[English] …</d>` anyway, so a
/// refiner that has just read the prompt guide can easily reproduce them. Emitting one feeds an
/// untrained vector to the text encoder and spends prompt space for nothing, so the H3 rewrite is
/// both INSTRUCTED not to write them (the embedded asset) and post-filtered so it cannot
/// (`strip_untrained_markers`) — the instruction is advisory, the filter is the guarantee.
#[cfg(any(test, native_lane))]
pub(crate) const MINIMAX_H3_UNTRAINED_MARKERS: [&str; 7] = [
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
];

/// Whether this refine job's TARGET model is a MiniMax-H3 partition, and so takes the tailored
/// rewrite + the marker post-filter. Keyed through `sceneworks_core`'s own family predicate rather
/// than a second copy of the id list, so `minimax_h3` and `minimax_h3_ref` — and any later partition
/// on the same prefix — resolve identically here and in the video request path.
///
/// Deliberately keyed on the model ALONE, not on `(model, task)`: the ban is a property of what the
/// text encoder can represent, so a task added later cannot route around it. Every other model is
/// untouched.
#[cfg(any(test, native_lane))]
fn refines_for_minimax_h3(model_id: Option<&str>) -> bool {
    model_id
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .is_some_and(sceneworks_core::video_request::is_minimax_h3_model)
}

/// Build the `system` message for a MiniMax-H3 rewrite: the embedded asset's `[SYSTEM]` block, plus
/// the model's own prompt guide when the caller supplied one (the web fetches
/// `/prompt-guides/minimax-h3.md` and forwards it, exactly as it does for the generic path). The
/// guide is appended under the SAME `# Model prompt guide` heading [`build_refine_system_prompt`]
/// uses, so the two paths present a guide identically.
#[cfg(any(test, native_lane))]
fn build_minimax_h3_refine_system_prompt(guide: Option<&str>) -> String {
    let rules = magic_section_from(MINIMAX_H3_REFINE_V1, "SYSTEM");
    let guide = guide.unwrap_or("").trim();
    if guide.is_empty() {
        rules
    } else {
        format!("{rules}\n\n# Model prompt guide\n\n{guide}")
    }
}

// ----------------------------------------------------------------------------------------------
// Film plan (epic 22708, sc-22713) — the local filmmaking harness's planner. Same shape as the
// Ideogram magic-prompt branch: an embedded, versioned system prompt driving the SAME `prompt_refine`
// TextLlm, selected by the payload's `task` discriminator because a shot plan is a different JOB from
// a prompt rewrite. Everything film-specific (the brief, its required beats, the approved reference
// roles and the installed model's declared menus) is composed caller-side and arrives as the user
// turn, so this asset carries only the contract every planning request shares.
// ----------------------------------------------------------------------------------------------

/// The film-plan system prompt, embedded verbatim and parsed for its `[SYSTEM]` block by the same
/// [`magic_section_from`] the other assets use. There is no `[USER]` block: the user turn is the
/// request the harness composed.
#[cfg(any(test, native_lane))]
const FILM_PLAN_V1: &str = include_str!("film_plan_v1.txt");

/// The `(system, user)` pair for a film-plan request: the embedded contract, plus the caller's
/// composed brief as the user turn.
#[cfg(any(test, native_lane))]
pub(crate) fn build_film_plan_messages(request: &str) -> (String, String) {
    (
        magic_section_from(FILM_PLAN_V1, "SYSTEM"),
        request.to_owned(),
    )
}

/// Select the rewrite `system` message: the tailored MiniMax-H3 prompt for an H3 target model, the
/// generic medium-keyed rewrite rules for everything else. The generic
/// [`build_refine_system_prompt`] is untouched, so no other model's refinement changes.
#[cfg(any(test, native_lane))]
fn build_rewrite_system_prompt(
    guide: Option<&str>,
    workflow: Option<&str>,
    model_id: Option<&str>,
) -> String {
    if refines_for_minimax_h3(model_id) {
        build_minimax_h3_refine_system_prompt(guide)
    } else {
        build_refine_system_prompt(guide, workflow)
    }
}

/// Remove every [`MINIMAX_H3_UNTRAINED_MARKERS`] occurrence from a refined prompt (case-insensitive
/// — the markers are ASCII, matched without lowercasing the surrounding Unicode text). STRIP rather
/// than reject, which is what this pipeline already does to invalid output: `clean_refine_output`
/// removes reasoning blocks, code fences and stray quotes rather than failing the job over them. A
/// reply that was ONLY markers cleans to empty and then hits the existing empty-output error, so the
/// reject path is still reachable where it should be.
///
/// Each marker becomes a SPACE, not nothing, so `word<d>word` cannot be glued into one token; the
/// runs of spaces that produces are collapsed per line. Text with no marker is returned byte for
/// byte — the collapse never runs on an untouched reply.
#[cfg(any(test, native_lane))]
fn strip_untrained_markers(text: &str) -> String {
    let mut stripped = text.to_owned();
    let mut found = false;
    for marker in MINIMAX_H3_UNTRAINED_MARKERS {
        while let Some(at) = first_ci(&stripped, marker) {
            stripped.replace_range(at..at + marker.len(), " ");
            found = true;
        }
    }
    if !found {
        return stripped;
    }
    stripped
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

/// The whole reply-side cleanup, in one place so it is drivable without an API or real weights: the
/// per-task clean (JSON isolation for a caption task, prose cleanup otherwise), then sc-17162's
/// MiniMax-H3 marker ban when the TARGET model is an H3 partition.
///
/// The ban runs after BOTH clean paths and is keyed on the model alone, so no task can route around
/// it, and it runs BEFORE the caller's empty-output check — a reply that was nothing but markers
/// fails as empty (the pipeline's existing rejection) rather than shipping whitespace. Enforcing it
/// here rather than only asking for it in the system prompt is the point: the refiner has just been
/// handed a prompt guide that quotes `<d>[English] …</d>` verbatim, so an instruction is a request
/// and this is the guarantee.
#[cfg(any(test, native_lane))]
fn finalize_refined_output(raw: &str, emits_json: bool, model_id: Option<&str>) -> String {
    let cleaned = if emits_json {
        clean_json_output(raw)
    } else {
        clean_refine_output(raw)
    };
    if refines_for_minimax_h3(model_id) {
        strip_untrained_markers(&cleaned)
    } else {
        cleaned
    }
}

#[cfg(any(test, native_lane))]
fn prepare_image_caption(refined: String, model: &str) -> WorkerResult<String> {
    let mut caption = serde_json::from_str::<Value>(&refined).map_err(|error| {
        WorkerError::Engine(format!(
            "The image-caption model returned output that is not valid JSON: {error}"
        ))
    })?;
    if !sceneworks_core::ideogram_caption::is_caption(&caption) {
        return Err(WorkerError::Engine(
            "The image-caption model returned JSON that is not a valid Ideogram caption \
             (missing the `compositional_deconstruction` section)."
                .to_owned(),
        ));
    }
    // Loop can emit its explanation in a root _comment field. Keep the caption and its
    // grounded boxes intact, and let Studio validate every other field as usual.
    if model == sceneworks_core::loop_utility::MODEL_REPO
        && caption
            .as_object_mut()
            .and_then(|object| object.remove("_comment"))
            .is_some()
    {
        return Ok(caption.to_string());
    }
    Ok(refined)
}

/// Strip `<think>…</think>` reasoning blocks, a wrapping code fence, and matching surrounding quotes
/// from the model reply. Port of the Python `clean_output` (regex-free: the tags are ASCII, matched
/// case-insensitively without lowercasing the whole — Unicode-safe — string).
#[cfg(any(test, native_lane))]
fn clean_refine_output(text: &str) -> String {
    let mut text = strip_reasoning_and_fence(text);
    // Matching surrounding single/double quotes.
    let chars: Vec<char> = text.chars().collect();
    if chars.len() >= 2 {
        let (first, last) = (chars[0], chars[chars.len() - 1]);
        if first == last && (first == '"' || first == '\'') {
            text = chars[1..chars.len() - 1]
                .iter()
                .collect::<String>()
                .trim()
                .to_owned();
        }
    }
    text
}

// ----------------------------------------------------------------------------------------------
// Magic-prompt expansion (epic 4725, sc-5997) — plain idea → structured JSON caption. Drives the
// SAME `prompt_refine` TextLlm (Anubis-Mini-8B) with Ideogram's open-source magic-prompt system prompt
// (`task: "magic_prompt"`) instead of the rewrite rules. The hosted Ideogram / OpenRouter Sonnet/Opus
// configs in the reference are replaced by the local model (native-first, offline). The caller (web)
// strips the non-schema `aspect_ratio` key + bboxes and validates the result against the sc-5993
// caption contract, so this side stays generic: build messages, run, extract the JSON object.
// ----------------------------------------------------------------------------------------------

/// Ideogram 4's magic-prompt system-prompt file, embedded verbatim. Source (Apache-2.0):
/// github.com/ideogram-oss/ideogram4 `src/ideogram4/magic_prompt_system_prompts/v1.txt`. Parsed for
/// its `[SYSTEM]` + `[USER]` sections at runtime (the `[META]` block is ignored).
#[cfg(any(test, native_lane))]
const MAGIC_PROMPT_V1: &str = include_str!("ideogram_magic_prompt_v1.txt");

/// Ideogram 4's image-grounded caption system prompt (epic 8102, sc-8105), embedded verbatim and
/// versioned like [`MAGIC_PROMPT_V1`]. Drives the SAME `prompt_refine` TextLlm seam — but through the
/// `core_llm` vision path: the model EXAMINES a reference image and emits a schema-valid Ideogram JSON
/// caption (style + grounded composition, bboxes kept) instead of expanding a text idea. Parsed for its
/// `[SYSTEM]` + `[USER]` sections at runtime by the same [`magic_section_from`] parser (the `[META]`
/// block is ignored).
#[cfg(any(test, native_lane))]
const IMAGE_CAPTION_V1: &str = include_str!("ideogram_image_caption_v1.txt");

/// Plain-text PROSE image-description system prompt (epic 8203, sc-8204), embedded verbatim and
/// versioned like [`IMAGE_CAPTION_V1`]. Drives the SAME `prompt_refine` `core_llm` vision path as
/// `image_caption`, but for NON-structured text-to-image models: the model EXAMINES a reference image
/// and emits a detailed natural-language description usable directly as a t2i prompt — NO JSON, NO
/// bboxes, NO output constraint. Parsed for its `[SYSTEM]` + `[USER]` sections by [`magic_section_from`].
#[cfg(any(test, native_lane))]
const IMAGE_DESCRIBE_V1: &str = include_str!("image_describe_v1.txt");

/// TAG-STYLE image-description system prompt (epic 8203, sc-8205), the booru/danbooru variant of
/// [`IMAGE_DESCRIBE_V1`]. Selected when the job payload carries `captionStyle:"tags"` — for anime/booru
/// SDXL checkpoints that consume comma-separated tags rather than prose. Same vision path, same prose
/// cleanup (a flat tag string, no JSON).
#[cfg(any(test, native_lane))]
const IMAGE_DESCRIBE_TAGS_V1: &str = include_str!("image_describe_tags_v1.txt");

/// Multi-image "mood board" PROSE synthesis system prompt (epic 8588, sc-8595) — the N>1 sibling of
/// [`IMAGE_DESCRIBE_V1`]. When a describe job carries MORE THAN ONE reference image, the model examines
/// them together and synthesizes ONE prose prompt capturing the mood/style/composition they SHARE
/// (rather than describing a single picture). Same `core_llm` vision path, same unconstrained-prose
/// cleanup; only the instruction differs. Selected by [`build_image_describe_messages`] when `multi`.
#[cfg(any(test, native_lane))]
const IMAGE_DESCRIBE_MOODBOARD_V1: &str = include_str!("image_describe_moodboard_v1.txt");

/// Multi-image "mood board" TAG-STYLE synthesis system prompt (epic 8588, sc-8595) — the N>1, booru
/// sibling of [`IMAGE_DESCRIBE_TAGS_V1`]. Synthesizes the SHARED style across several references into
/// one comma-separated tag list for an anime/booru SDXL checkpoint. Selected by
/// [`build_image_describe_messages`] when `multi` and the style is [`DescribeStyle::Tags`].
#[cfg(any(test, native_lane))]
const IMAGE_DESCRIBE_MOODBOARD_TAGS_V1: &str = include_str!("image_describe_moodboard_tags_v1.txt");

/// Multi-image "mood board" Ideogram JSON synthesis system prompt (epic 8588, sc-8595) — the N>1
/// sibling of [`IMAGE_CAPTION_V1`]. Grounds `style_description` in the look several references SHARE and
/// composes a coherent NEW scene in that style (the composition is synthesized, like `magic_prompt` from
/// a text idea — so the caption stays schema-valid without per-image grounded bboxes). Same JSON
/// constraint + `is_caption` validation. Selected by [`build_image_caption_messages`] when `multi`.
#[cfg(any(test, native_lane))]
const IMAGE_CAPTION_MOODBOARD_V1: &str = include_str!("ideogram_image_caption_moodboard_v1.txt");

/// Body of a `[NAME]` section in the magic-prompt file (port of the reference `_load_sections`):
/// section markers are a bracketed single word alone on a line. Returns the trimmed body, or empty.
#[cfg(any(test, native_lane))]
fn magic_section(name: &str) -> String {
    magic_section_from(MAGIC_PROMPT_V1, name)
}

/// Body of a `[NAME]` section in ANY bracketed-marker prompt file (the magic-prompt or the
/// image-caption asset). Section markers are a bracketed single word alone on a line. Returns the
/// trimmed body, or empty. Generalized from `magic_section` so the sc-8105 image-caption asset reuses
/// the same parser.
#[cfg(any(test, native_lane))]
pub(crate) fn magic_section_from(source: &str, name: &str) -> String {
    sceneworks_core::dataset_batch_describe::prompt_asset_section(source, name)
}

/// The `(system, user)` chat messages for a magic-prompt expansion: the `[SYSTEM]` block, and the
/// `[USER]` template with `{{aspect_ratio}}` / `{{original_prompt}}` substituted (port of the
/// reference `build_messages`). `aspect_ratio` is `"W:H"`.
#[cfg(any(test, native_lane))]
pub(crate) fn build_magic_prompt_messages(prompt: &str, aspect_ratio: &str) -> (String, String) {
    let system = magic_section("SYSTEM");
    let mut user = magic_section("USER");
    if user.is_empty() {
        user = "TARGET IMAGE ASPECT RATIO: {{aspect_ratio}} (width:height).".to_owned();
    }
    user = user.replace("{{aspect_ratio}}", aspect_ratio);
    user = if user.contains("{{original_prompt}}") {
        user.replace("{{original_prompt}}", prompt)
    } else {
        format!("{user}\n\n{prompt}")
    };
    (system, user)
}

// ----------------------------------------------------------------------------------------------
// Image-grounded caption (epic 8102, sc-8105) — reference image → structured Ideogram JSON caption.
// Drives the SAME `prompt_refine` TextLlm seam (`task: "image_caption"`) through the `core_llm` VISION
// path: the user turn carries a `Content::Image(ImageRef)` alongside the `[USER]` instruction, and the
// `[SYSTEM]` block is the embedded `ideogram_image_caption_v1.txt` (observe-don't-populate, style +
// grounded composition, bboxes kept). The image drives the multimodal path at GENERATE time
// (`mlx-llama`'s loaded Qwen-VL vision tower reads the `Content::Image`). At RESOLUTION time the worker
// must NOT demand vision: core-llm's `select`/`meets` filters on each provider's STATIC descriptor, and
// no linked provider statically advertises BOTH vision and Json for a Qwen-VL snapshot (`mlx-llama` is
// text+Json until it loads; `mlx-joycaption` is vision-but-no-constraints and only serves LLaVA). So the
// worker resolves on the JSON constraint ALONE — that selects `mlx-llama`, which loads the Qwen-VL
// snapshot and flips to vision at load. The reply is cleaned with the SAME `clean_json_output` +
// validated with `sceneworks_core::ideogram_caption::is_caption`; malformed output is handled like
// magic-prompt (the empty/non-caption result errors caller-side).
// ----------------------------------------------------------------------------------------------

/// The `(system, user)` chat text for an image-caption run: the `[SYSTEM]` + `[USER]` blocks of the
/// embedded `ideogram_image_caption_v1.txt`. The reference image is attached to the user turn as a
/// separate `Content::Image` block by the caller (this only supplies the text).
#[cfg(any(test, native_lane))]
pub(crate) fn build_image_caption_messages(multi: bool) -> (String, String) {
    // With more than one reference image the model synthesizes ONE caption for a new image in the
    // aesthetic the board SHARES (mood board, sc-8595); the single-image asset is unchanged for N==1.
    let asset = if multi {
        IMAGE_CAPTION_MOODBOARD_V1
    } else {
        IMAGE_CAPTION_V1
    };
    let system = magic_section_from(asset, "SYSTEM");
    let mut user = magic_section_from(asset, "USER");
    if user.is_empty() {
        user = if multi {
            "Examine the reference images attached to this message as a single mood board and emit \
             the single JSON caption object as specified, grounding the style in the look they share \
             and composing a coherent new scene in that style."
        } else {
            "Examine the reference image attached to this message and emit the single JSON \
             caption object as specified. Describe only what is visible in the image."
        }
        .to_owned();
    }
    (system, user)
}

/// The plain-text describe style selected by the job payload's `captionStyle` field (epic 8203):
/// `Prose` (default — natural-language sentences, sc-8204) or `Tags` (booru/danbooru comma-tags for
/// anime/booru SDXL checkpoints, sc-8205). Any unknown/absent value falls back to `Prose` (defensive).
#[cfg(any(test, native_lane))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DescribeStyle {
    Prose,
    Tags,
}

#[cfg(any(test, native_lane))]
impl DescribeStyle {
    /// Parse the `captionStyle` payload value; only `"tags"` (case-insensitive) selects tags, everything
    /// else — including absent/empty/unknown — is prose.
    pub(crate) fn from_payload(value: Option<&str>) -> Self {
        match sceneworks_core::request_validation::utility_validation::prompt_refine_caption_style(
            value,
        ) {
            "tags" => DescribeStyle::Tags,
            _ => DescribeStyle::Prose,
        }
    }
}

/// The `(system, user)` chat text for an image-DESCRIBE run (epic 8203): the `[SYSTEM]` + `[USER]`
/// blocks of the embedded describe asset for the chosen [`DescribeStyle`] — [`IMAGE_DESCRIBE_V1`]
/// (prose, sc-8204) or [`IMAGE_DESCRIBE_TAGS_V1`] (tags, sc-8205). Like [`build_image_caption_messages`]
/// the reference image is attached to the user turn as a separate `Content::Image` block by the caller;
/// this only supplies the text. Unlike the caption path the model emits plain text (no JSON constraint).
#[cfg(any(test, native_lane))]
pub(crate) fn build_image_describe_messages(style: DescribeStyle, multi: bool) -> (String, String) {
    // With more than one reference image the model synthesizes ONE prompt from the mood/style the board
    // SHARES (mood board, sc-8595) instead of describing a single picture; N==1 keeps the sc-8204/8205
    // single-image assets byte-for-byte.
    let asset = match (style, multi) {
        (DescribeStyle::Prose, false) => IMAGE_DESCRIBE_V1,
        (DescribeStyle::Prose, true) => IMAGE_DESCRIBE_MOODBOARD_V1,
        (DescribeStyle::Tags, false) => IMAGE_DESCRIBE_TAGS_V1,
        (DescribeStyle::Tags, true) => IMAGE_DESCRIBE_MOODBOARD_TAGS_V1,
    };
    let system = sceneworks_core::dataset_batch_describe::render_scene_observation(
        &magic_section_from(asset, "SYSTEM"),
        true,
    );
    let mut user = magic_section_from(asset, "USER");
    if user.is_empty() {
        user = match (style, multi) {
            (DescribeStyle::Prose, false) => {
                "Examine the reference image attached to this message and write the single detailed \
                 plain-text description as specified. Describe only what is visible in the image."
            }
            (DescribeStyle::Prose, true) => {
                "Examine the reference images attached to this message as a single mood board and \
                 write ONE detailed plain-text prompt as specified, capturing the mood, style, \
                 palette, lighting, and composition they share."
            }
            (DescribeStyle::Tags, false) => {
                "Examine the reference image attached to this message and emit the single \
                 comma-separated booru-style tag list as specified. Tag only what is visible in the \
                 image."
            }
            (DescribeStyle::Tags, true) => {
                "Examine the reference images attached to this message as a single mood board and \
                 emit ONE comma-separated booru-style tag list as specified, capturing the style, \
                 mood, palette, and composition they share."
            }
        }
        .to_owned();
    }
    (system, user)
}

#[cfg(any(test, native_lane))]
fn build_video_motion_describe_messages() -> (String, String) {
    let system = "The images are chronological frames from one shot. Write a short caption of \
                  the visible motion in order. Describe how the subject moves or changes and \
                  any apparent camera movement. If the subject or camera stays still, say so \
                  when the frames show it. Use only what is visible, without inferring audio, \
                  intent, or precise timing. Return one plain-text caption without frame labels.";
    (system.to_owned(), VIDEO_MOTION_DESCRIBE_PROMPT.to_owned())
}

/// Pixel-count ceiling for a vision reference image before it reaches the Qwen-VL tower. The ViT runs
/// DENSE `n×n` self-attention over its `n = pixels / patch_size²` patches, so the attention-score
/// tensor grows as `num_heads · n²`: at the provider's smart-resize ceiling (a 16.7-MP / 4096² pixel
/// budget) a large reference image expands to ~65 536 patches and that single tensor is ~272 GB —
/// far past the Metal max-buffer limit, which is exactly the allocation that crashed `image_describe`.
/// 1 MP keeps `n ≈ 4096` (≈1 GB of attention scores) while staying well above the provider's 256²
/// `min_pixels` floor (so it is not upscaled back), and is ample resolution for a VLM to caption or
/// describe a scene (it matches the de-facto Qwen2-VL default budget). We shrink here, aspect-
/// preserving, rather than lean on the provider's ceiling because that ceiling is both too high for
/// dense attention AND hardcoded from `Qwen35ImageProcessor::default()` (provider.rs ignores the
/// model's `preprocessor_config.json`) — fixing that upstream is tracked separately.
const VISION_REFERENCE_MAX_PIXELS: u64 = 1_048_576; // 1024² — safe for the dense ViT attention

/// Shrink `image` (aspect-preserving) so its pixel count does not exceed `max_pixels`; an image already
/// within budget is returned untouched. The target box is the source dimensions scaled by
/// `sqrt(max_pixels / pixels)`, so the result is the largest same-ratio image inside the budget.
fn downscale_to_pixel_budget(image: image::DynamicImage, max_pixels: u64) -> image::DynamicImage {
    let (width, height) = (image.width(), image.height());
    let pixels = u64::from(width) * u64::from(height);
    if pixels <= max_pixels || width == 0 || height == 0 {
        return image;
    }
    let scale = (max_pixels as f64 / pixels as f64).sqrt();
    let target_w = ((width as f64) * scale).floor().max(1.0) as u32;
    let target_h = ((height as f64) * scale).floor().max(1.0) as u32;
    image.resize(target_w, target_h, image::imageops::FilterType::Lanczos3)
}

/// Decode a reference image off disk into a `core_llm::ImageRef` (RGB8), mirroring the JoyCaption
/// `load_caption_image` pattern (`decode_image_any` → `to_rgb8`) but producing the vision contract's
/// tensor-free image type instead of the captioner's `gen_core::Image`. Used by the `image_caption`
/// and `image_describe` tasks to build the `Content::Image` block. The decoded image is capped to
/// [`VISION_REFERENCE_MAX_PIXELS`] BEFORE conversion so a large reference image cannot OOM the dense
/// ViT attention in the vision tower.
pub(crate) fn load_caption_image_ref(path: &Path) -> WorkerResult<gen_core::core_llm::ImageRef> {
    load_vision_reference(path).map(|(image, _)| image)
}

/// [`load_caption_image_ref`] plus the SOURCE pixel size, read before the downscale. MiniMax-H3-
/// Image's edit expansion labels each `<Picture N>` with its original ratio (SW-7102), which the
/// downscaled copy's rounding would change.
pub(crate) fn load_vision_reference(
    path: &Path,
) -> WorkerResult<(gen_core::core_llm::ImageRef, (u32, u32))> {
    let decoded = crate::image_decode::decode_image_any(path).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "image-caption reference image {}: {error}",
            path.display()
        ))
    })?;
    let source_size = (decoded.width(), decoded.height());
    let image = vision_image_ref(decoded).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "image-caption reference image {}: {error}",
            path.display()
        ))
    })?;
    Ok((image, source_size))
}

/// Shrink `image` (aspect-preserving) to [`VISION_REFERENCE_MAX_PIXELS`] (1024²). Shared by
/// [`vision_image_ref`] and chunked batch description so multi-image chunks never retain
/// full-resolution source pixel buffers across slots.
pub(crate) fn cap_vision_image_to_pixel_budget(image: image::DynamicImage) -> image::DynamicImage {
    downscale_to_pixel_budget(image, VISION_REFERENCE_MAX_PIXELS)
}

/// An already-decoded image as the vision contract's `ImageRef` (RGB8), capped to
/// [`VISION_REFERENCE_MAX_PIXELS`] first so it cannot OOM the dense ViT attention. Shared by
/// [`load_caption_image_ref`] and the dataset batch describer (SW-7082), which decodes the image
/// itself because it also reports the image's source pixel size.
pub(crate) fn vision_image_ref(
    decoded: image::DynamicImage,
) -> Result<gen_core::core_llm::ImageRef, String> {
    let decoded = cap_vision_image_to_pixel_budget(decoded).to_rgb8();
    let (width, height) = (decoded.width(), decoded.height());
    gen_core::core_llm::ImageRef::new(width, height, decoded.into_raw())
        .map_err(|error| error.to_string())
}

// ----------------------------------------------------------------------------------------------
// Job handler — native MLX on macOS (sc-5552 / sc-7158) and candle on the Windows candle build
// (sc-5525 / sc-7404). The body is backend-agnostic: `core_llm::load_for_model` resolves whichever
// platform catalog supplies mlx-llama on macOS or candle-llama on the candle build model-first.
// A build with neither native provider never advertises the capability, so the job never arrives.
// ----------------------------------------------------------------------------------------------

/// The refine-cache load a refine job makes: its spec (without the job's cancel flag) and its
/// requirements, which together are the cache key.
///
/// SW-F394: a model batch describe also loads (the Vision Captioner, a tiered describer's tier,
/// Loop) loads exactly as batch describe loads it ([`describer_load`]), so switching between the two
/// features reuses the resident model instead of loading a second copy beside it. The requirements
/// only choose the provider; the decode constraint is the task's own ([`json_decode_constraint`]).
///
/// [`describer_load`]: crate::batch_describe_jobs::describer_load
#[cfg(native_lane)]
pub(crate) fn refine_load(
    weights_dir: &Path,
    block_draft: Option<&crate::block_draft::BlockDraftChoice>,
    describer_load: Option<crate::batch_describe_jobs::DescribeModel>,
    emits_json: bool,
    data_dir: &Path,
    payload: &JsonObject,
) -> (
    gen_core::core_llm::LoadSpec,
    gen_core::core_llm::ModelRequirements,
) {
    use crate::batch_describe_jobs::DescribeModel;
    use gen_core::core_llm::{Constraint, LoadSpec, ModelRequirements};
    match describer_load {
        Some(DescribeModel::Loop) => {
            return crate::loop_utility::load(weights_dir, data_dir, payload);
        }
        Some(describer) => {
            return crate::batch_describe_jobs::describer_load(
                describer,
                weights_dir,
                block_draft,
                None,
            );
        }
        None => {}
    }
    let spec = crate::block_draft::with_block_draft(
        LoadSpec {
            source: weights_dir.to_string_lossy().into_owned(),
            // See `catalog_semantic_jobs`: an explicit projector artifact is only for a separable
            // Prism GGUF load. The refiners (including the vision tasks) load snapshot directories
            // that carry their own projector, so the default `projector_source: None` preserves the
            // existing behaviour; every other load option keeps its default as well.
            ..Default::default()
        },
        // SW-7204: a load of the expander (a Qwen3.8-27B fine-tune) names the installed block
        // draft where `auto` runs it; the engine prices it beside the target and loads the target
        // alone when it does not fit.
        block_draft,
    );
    // Resolution requirements (see the sc-8105 note in `run_prompt_refine_job`): JSON-emitting
    // tasks still select a provider that supports JSON constraints, preserving the existing
    // provider/cache identity. After load, [`json_decode_constraint`] decides whether to apply the
    // mask to this decode: an active thinking channel must first be allowed to close before the
    // final JSON answer begins.
    if emits_json {
        (
            spec,
            ModelRequirements::default().with_constraint(Constraint::Json),
        )
    } else {
        (spec, ModelRequirements::default())
    }
}

/// The tiered describer and tier whose memory floor a "Prompt from image" job checks before its
/// load, decided from the payload alone, as [`parse_refine_request`] decides its `floor_check`: a
/// vision task on a tiered describer whose floor it checks ([`floor_checked_from_image`]). `None`
/// for every other model and task, and for a payload that request's parse refuses.
///
/// [`floor_checked_from_image`]: sceneworks_core::dataset_batch_describe::TieredDescriber::floor_checked_from_image
#[cfg(native_lane)]
#[allow(dead_code)]
pub(crate) fn vision_describer_floor_check(
    payload: &JsonObject,
) -> Option<(
    &'static sceneworks_core::dataset_batch_describe::TieredDescriber,
    &'static str,
)> {
    let payload =
        sceneworks_core::request_validation::resolve("promptRefine", payload, &JsonObject::new())
            .ok()?;
    let task = RefineTask::from_payload(payload.get("task").and_then(Value::as_str));
    if !task.is_vision() {
        return None;
    }
    // A vision task has no expander and no Qwen rewriter, so its model is the payload's or the
    // default refiner.
    let model =
        crate::payload::trimmed_string(payload.get("model")).unwrap_or(DEFAULT_REFINE_MODEL);
    let describer = sceneworks_core::dataset_batch_describe::tiered_describer(Some(model))
        .filter(|describer| describer.floor_checked_from_image)?;
    let requested = match payload.get("variant") {
        None | Some(Value::Null) => None,
        Some(Value::String(tier)) => Some(tier.as_str()),
        Some(_) => return None,
    };
    let tier = describer.resolve_tier(requested).ok()?;
    Some((describer, tier))
}

/// The Loop tier a prompt-refine job loads, read from the payload as [`parse_refine_request`] reads
/// it: a job that names SenseNova-Loop as its model on any task but the MiniMax-H3-Image expansion
/// (which loads its own expander). `None` for every other job, and for a payload the handler
/// refuses anyway.
#[cfg(native_lane)]
#[allow(dead_code)]
pub(crate) fn loop_refine_tier(payload: &JsonObject) -> Option<&'static str> {
    let payload =
        sceneworks_core::request_validation::resolve("promptRefine", payload, &JsonObject::new())
            .ok()?;
    let task = RefineTask::from_payload(payload.get("task").and_then(Value::as_str));
    let model = crate::payload::trimmed_string(payload.get("model"))?;
    if task == RefineTask::MiniMaxH3ImageExpand
        || model != sceneworks_core::loop_utility::MODEL_REPO
        || sceneworks_core::dataset_batch_describe::tiered_describer(Some(model)).is_some()
    {
        return None;
    }
    crate::loop_utility::job_tier(&payload).ok()
}

/// Apply minimum-aware admission composition (`SW-7421`, `SW-7428` / `OPT-1`, `SW-7430` / `OPT-3`)
/// to a prompt-refine / expansion `LoadSpec` and optional `BlockDraftChoice`:
/// - Sets `layer_residency` (`Sequential` in optimized composition on safetensors snapshots without
///   LoRA adapters, `Resident` when the resident anchor fits).
/// - Drops block draft, draft quantization, and shadow LM head cleanly when `!allow_block_draft`.
/// - Drops optional MTP head when `!allow_mtp_head`.
#[cfg(any(test, native_lane))]
pub(crate) fn apply_refine_composition(
    mut spec: gen_core::core_llm::LoadSpec,
    mut block_draft: Option<crate::block_draft::BlockDraftChoice>,
    composition: &crate::admission::utility::LlmVlmComposition,
) -> (
    gen_core::core_llm::LoadSpec,
    Option<crate::block_draft::BlockDraftChoice>,
) {
    if !composition.allow_block_draft {
        block_draft = None;
        spec = crate::block_draft::with_block_draft_for_composition(spec, None, false);
    }
    if !composition.allow_mtp_head {
        spec.mtp_head_source = None;
    }
    spec = crate::admission::utility::apply_llm_layer_residency(spec, composition.layer_residency);
    (spec, block_draft)
}

#[cfg(native_lane)]
pub(crate) async fn run_prompt_refine_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    // The cooperative cancel handle is created here and threaded into the request built inside the
    // blocking task. Both lanes now run through the unified `core_llm` contract, so this is core-llm's
    // CancelFlag (via the gen_core re-export) on both — new()/clone()/cancel()/is_cancelled() — and the
    // dispatch body below is a single backend-agnostic path.
    use gen_core::core_llm::CancelFlag;

    let RefineRequest {
        task,
        original_prompt,
        image_refs,
        image_reference_count,
        qwen_rewriter,
        model,
        target_model_id,
        thinking_mode,
        thinking_mode_name,
        max_new_tokens,
        kv_compression,
        temperature,
        work_message,
        done_message,
        weights_dir,
        system,
        user_message,
        prompt_exclusions,
        h3_expand,
        describer_block_draft,
        describer_load,
        floor_check,
        loop_admitted,
        describer_tier,
    } = parse_refine_request(settings, job).await?;
    // SW-7102: an expansion runs the request the engine assembled; only its reply contract travels
    // on to the completion.
    let (prepared_request, h3_expand_reply, block_draft) = match h3_expand {
        Some(H3Expand {
            request,
            reply,
            block_draft,
        }) => (Some(request), Some(reply), block_draft),
        None => (None, None, describer_block_draft),
    };
    // Attribute the run to the active backend (MLX on macOS, candle off-Mac) on the streamed progress
    // + UI architecture pill (mirrors the image/video paths), not the gpu-id device label.
    let backend = REFINE_BACKEND;

    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        refine_progress(
            JobStatus::LoadingModel,
            ProgressStage::LoadingModel,
            0.1,
            crate::load_progress::PREPARING_MODEL,
            None,
            backend,
        ),
    )
    .await?;
    check_cancel(api, &job.id, CANCEL_MESSAGE).await?;

    let cancel = CancelFlag::new();
    // Coalesced per-token progress (sc-8840, F-038). A native caption decodes up to 4096 tokens; the
    // old path sent EVERY token on a bounded(64) channel and fired a full `update_job` POST per token
    // — thousands of sequential POSTs, with `blocking_send` back-pressuring generation on API latency
    // (worse over epic-4484 LAN). Instead the token callback writes the latest `(current, total)` into
    // a **watch** channel (latest-wins, non-blocking — `send` never blocks the sender and never drops
    // the LATEST value), and the loop below posts only the newest snapshot on a fixed tick. Generation
    // is fully decoupled from API latency, intermediate ticks are coalesced away, and the FINAL token
    // count is always the watch's resident value so the terminal progress is never lost.
    let (progress_tx, progress_rx) = tokio::sync::watch::channel::<(u32, u32)>((0, max_new_tokens));
    let blocking_cancel = cancel.clone();
    let job_id = job.id.clone();
    let prompt = user_message;
    let engine_label = model.clone();
    // Run the load+generate on the shared refine-model cache thread (sc-8840, F-038): a resident model
    // keyed by weights dir is reused across interactive refine clicks instead of cold-loading the
    // ~16 GB snapshot every time, and is idle-evicted so memory stays bounded (mirrors the image/video
    // `generator_cache`). `with_cached_refiner` runs the closure ON that thread, so the `!Send`
    // provider never crosses a thread boundary; only the `String` result comes back. Wrapping it in a
    // The spawned task is joined by the shared stream supervisor, including on cancel/API failure.
    // SW-F394: a tiered describer's result names the folder it loaded (its tier's own folder).
    let describer_weights_dir =
        sceneworks_core::dataset_batch_describe::tiered_describer(Some(&model))
            .map(|_| weights_dir.to_string_lossy().into_owned());
    let (mut refine_spec, refine_reqs) = refine_load(
        &weights_dir,
        block_draft.as_ref(),
        describer_load,
        task.emits_json(),
        &settings.data_dir,
        &job.payload,
    );
    refine_spec.cancel = Some(cancel.clone());
    // SW-7202: an expansion records the source it actually loads, so its result names the tier
    // folder that ran rather than echoing the requested tier.
    let h3_expand_reply = h3_expand_reply.map(|mut reply| {
        reply.weights_source = refine_spec.source.clone();
        reply
    });
    // Whether the decode is constrained to valid JSON (the caption tasks and the film plan, sc-22713)
    // and whether a reference image rides the user turn (the vision tasks) — copied out of the `Copy`
    // `RefineTask` into plain bools so the blocking closure below names no enum, keeping its capture
    // set minimal.
    let emits_json = task.emits_json();
    // The reply's decode constraint (SW-7403): the task's reply schema, built once per job.
    let reply_constraint = task.reply_constraint();
    let is_h3_expand = h3_expand_reply.is_some();
    let expansion_contract = h3_expand_reply.as_ref().map(|reply| {
        (
            reply.workflow,
            reply.allowed_ratios.clone(),
            reply.aspect.clone(),
        )
    });
    // sc-24113: the blocking closure's image invariant is "this task DECLARES it takes reference
    // images", not "this task is a vision task" — the Qwen rewrite carries images while
    // `is_vision()` is false. Copied out as a bool for the same reason `emits_json` is: so the
    // closure's capture set stays minimal and names no enum.
    let takes_reference_images = task.takes_reference_images();
    let admitted_memory = if let Some((describer, tier)) = floor_check {
        crate::batch_describe_jobs::tiered_describer_memory_admission_plan(
            settings,
            &job.job_type,
            &job.payload,
            describer,
            tier,
            &mut refine_spec,
            &refine_reqs,
        )
        .await?
    } else {
        if let Some(ref reply) = h3_expand_reply {
            // SW-7362 / SW-7363: Qwen3.8-27B BF16 prompt expansion (MiniMax-H3-Image-PE or the
            // abliterated describer) also shards across two CUDA GPUs when dual 32+ GB cards are
            // present and single-GPU BF16 does not fit (or TP=2 is explicitly requested), and reuses
            // any warm TP=2 checkpoint already in `refine_model_cache`.
            crate::batch_describe_jobs::maybe_enable_candle_bf16_tp2(
                settings,
                &job.payload,
                &sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER,
                reply.tier,
                Some(61.0),
                &mut refine_spec,
                &refine_reqs,
            )
            .await?;
        } else if let Some((describer, tier)) = describer_tier {
            crate::batch_describe_jobs::maybe_enable_candle_bf16_tp2(
                settings,
                &job.payload,
                describer,
                Some(tier),
                None,
                &mut refine_spec,
                &refine_reqs,
            )
            .await?;
        }
        if let Some(admitted) = loop_admitted {
            admitted
        } else {
            let route_id = crate::admission::resolve_llm_vlm_target(
                &job.job_type,
                &job.payload,
                REFINE_BACKEND,
            )
            .map_or_else(|| model.clone(), |t| t.model_id);
            crate::batch_describe_jobs::admit_non_refusing_llm_vlm_job(
                settings,
                &job.job_type,
                &job.payload,
                &route_id,
                "prompt_refine_load",
                true,
            )
            .await
        }
    };
    if let Some(warning) = admitted_memory.warning.as_ref() {
        crate::progress::report_memory_warning(api, settings, &job.id, warning).await;
    }
    let allow_block_draft = admitted_memory.composition.allow_block_draft;
    let (refine_spec, block_draft) =
        apply_refine_composition(refine_spec, block_draft, &admitted_memory.composition);
    let kv_compression = if admitted_memory.composition.optimized {
        admitted_memory.composition.kv_compression
    } else {
        kv_compression
    };
    let admitted_plan = Some(admitted_memory.plan);
    // SW-7102: render then expand. The MiniMax-H3-Image generator a render just used stays in the
    // generator cache for its idle window, and the 27B expander does not fit beside it on most
    // hosts; a cold expander load stages it out first (the render stages the expander out the
    // other way round, in `image_jobs`).
    #[cfg(native_lane)]
    if task == RefineTask::MiniMaxH3ImageExpand {
        let (probe_spec, probe_reqs) = (refine_spec.clone(), refine_reqs.clone());
        crate::minimax_h3_image_prompt_expand::evict_generator_before_cold_load(
            || async move {
                crate::refine_model_cache::refiner_admission_access(&probe_spec, &probe_reqs)
                    .await
                    .map(|(access, _)| access)
            },
            crate::generator_cache::evict_cached_generator,
        )
        .await?;
    }
    let pose_source = (task == RefineTask::Rewrite
        && prompt_exclusions.contains(
            &sceneworks_core::options::prompt_content::PromptExclusion::ClothingAndAccessories,
        ))
    .then(|| original_prompt.clone());
    let blocking = crate::load_progress::spawn(crate::refine_model_cache::with_cached_refiner(
        refine_spec,
        refine_reqs,
        "prompt-refine load failed",
        move |refiner| -> WorkerResult<(
            gen_core::core_llm::TextLlmOutput,
            Value,
            Value,
            crate::minimax_h3_image_prompt_expand::Recovery,
            gen_core::core_llm::ThinkingMode,
        )> {
            emit_event(
                "prompt_refine_load_start",
                json!({ "jobId": job_id, "engine": engine_label }),
            );

            // Resolve the native provider model-first (no provider id) and stream through the
            // `core_llm::TextLlm` contract. One backend-agnostic path: the bundled provider
            // (mlx-llama on macOS, candle-llama on the Windows candle build) wins resolution. The provider
            // renders the model's own chat template, so the worker supplies only the system + user turns
            // (the product policy stays caller-side).
            //
            // sc-8105 resolution note: `core-llm`'s `select`/`meets` filters on each provider's STATIC
            // (weightless) descriptor BEFORE any `load` runs. `mlx-llama` statically advertises
            // `supports_vision:false` + `[Constraint::Json]` — it loads a Qwen-VL (`qwen3_5`) snapshot and
            // flips `supports_vision` on only at LOAD time (mlx-llm provider.rs:267). `mlx-joycaption`
            // statically advertises vision but NO constraints and only `can_load`s LLaVA (not Qwen-VL).
            // So NO provider statically satisfies BOTH vision AND Json for a Qwen-VL snapshot: demanding
            // `vision:true` at resolution (what `ModelRequirements::from_request` derives from the image
            // block) would make `select` return `Error::Unsupported` and never reach `load`. The image is
            // what drives the multimodal generate path at GENERATE time (LlamaProvider::generate gates on
            // its loaded `vision` tower), NOT what must be matched at resolution. So the image_caption path
            // resolves on the JSON constraint ALONE (no vision filter): that selects `mlx-llama`, which then
            // loads the Qwen-VL snapshot, flips to vision, and examines the `Content::Image`. (The other
            // tasks carry no image, so their `from_request` reqs never set the vision filter anyway.)
            let output = {
                use gen_core::core_llm::{Content, Message, Role, Sampling, StreamEvent};
                // The reply constraint this refiner enforces, for the decode and the content edit.
                let reply_constraint = supported_reply_constraint(
                    reply_constraint,
                    &refiner.descriptor().capabilities,
                );
                // SW-7102: the engine-built expansion request keeps its messages, sampling recipe,
                // budget, reasoning knobs and reply schema; it gains this job's cancel flag,
                // progress observer and KV opt-in, and (SW-7204) `auto` checked linearly.
                let mut request = if let Some(request) = prepared_request {
                    let mut request = prepare_expansion_request_with_draft(
                        request,
                        blocking_cancel.clone(),
                        kv_compression,
                        block_draft.as_ref(),
                        allow_block_draft,
                    );
                    let policy = sceneworks_core::options::prompt_content::exclusion_instruction(
                        &prompt_exclusions,
                    );
                    if !policy.is_empty() {
                        request.messages.push(Message::user(policy));
                    }
                    request
                } else {
                    let mut messages = Vec::with_capacity(2);
                    if !system.trim().is_empty() {
                        messages.push(Message::system(system));
                    }
                    // A vision task (image_caption / image_describe) user turn carries the reference image(s)
                    // as `Content::Image` block(s) BEFORE the instruction text, so the loaded provider examines
                    // the picture(s) at generate time. The provider collects every `Content::Image` in the turn
                    // and expands per-image vision tokens (mlx-llama + candle-llama both loop over all images),
                    // so a mood board of N references (sc-8595) rides one generate call. Every other task is a
                    // plain text user turn.
                    let carries_image = !image_refs.is_empty();
                    if carries_image {
                        let mut content: Vec<Content> =
                            image_refs.into_iter().map(Content::Image).collect();
                        content.push(Content::text(prompt));
                        messages.push(Message {
                            role: Role::User,
                            content,
                            thinking: None,
                            tool_calls: Vec::new(),
                        });
                    } else {
                        messages.push(Message::user(prompt));
                    }
                    // The bespoke prompt-refine samplers were plain temperature/top-p (no repetition
                    // penalty / top-k); core-llm's defaults match (top_k 0, repetition_penalty 1.0).
                    //
                    // sc-24113: the Qwen rewriters are the one task that does NOT take the house
                    // sampler. Their model cards publish the full recipe the checkpoints were tuned
                    // at (temperature 1.0, top_p 0.95, top_k 20), and it is frozen verbatim in
                    // `qwen_prompt_rewrite` beside the template it belongs to.
                    let sampling = match qwen_rewriter {
                        Some(_) => Sampling {
                            temperature,
                            top_p: crate::qwen_prompt_rewrite::REWRITE_TOP_P,
                            top_k: crate::qwen_prompt_rewrite::REWRITE_TOP_K,
                            ..Sampling::default()
                        },
                        None => Sampling {
                            temperature,
                            top_p: 0.9,
                            ..Sampling::default()
                        },
                    };
                    // sc-6585 / sc-8105: a caption task (magic-prompt OR image-caption) must emit a
                    // structurally-valid JSON caption, so constrain its decode to the JSON grammar; the
                    // free-text rewrite is unconstrained. (On the candle lane this constraint actually
                    // steers + masks the decode — the sc-7404 parity gain over `candle-gen-prompt-refine`.)
                    // sc-22713 joins it: a shot plan is parsed field by field, so an unparseable reply
                    // costs a whole repair round this prevents outright.
                    //
                    // SW-7403: each JSON task decodes under its reply schema
                    // (`RefineTask::reply_constraint`), so a key can only be one its parser reads
                    // and a value only the type it expects — plain `Constraint::Json` allowed any
                    // key, and the sc-22713 smoke produced `startState` as an object on every shot.
                    // The parsers still check every reply after the decode.
                    // A reasoning-capable model must be allowed to close its `<think>` block before
                    // emitting the answer. Its final answer is still parsed and validated strictly,
                    // and the planner's existing bounded repair loop handles malformed plans.
                    let constraint = json_decode_constraint(
                        reply_constraint.clone(),
                        &refiner.descriptor().capabilities,
                        thinking_mode,
                    );
                    let mut request = refine_text_request(
                        messages,
                        sampling,
                        max_new_tokens,
                        constraint,
                        blocking_cancel.clone(),
                        thinking_mode,
                        kv_compression,
                    );
                    request.image_soft_token_budget =
                        refine_image_soft_token_budget(&engine_label, carries_image);
                    // The resolution requirements (WITHOUT the auto-vision `from_request` derives from an image
                    // block) were built by the caller and folded into the cache key: only the request's output
                    // constraint — the JSON grammar for a caption task; NONE for the prose `image_describe` task
                    // (sc-8204), which resolves on architecture `can_load` ALONE. A Qwen-VL snapshot has no
                    // statically vision+Json provider, so demanding vision here would fail `select` before
                    // `load`; that still admits `mlx-llama` (the only provider that `can_load`s a Qwen-VL wrapper
                    // — `mlx-joycaption` only loads LLaVA), which loads the snapshot and flips to vision at load.
                    // (`carries_image` is asserted so the unused-binding lint stays satisfied and the intent —
                    // "an image is present, yet we deliberately do NOT set the vision filter" — is explicit.)
                    //
                    // sc-24113 widened this from `carries_image == is_vision_task`. That equality was true
                    // only while the VISION tasks were the sole image carriers; the Qwen rewrite carries
                    // images with `is_vision()` FALSE (it is driven by the user's text and merely accepts
                    // pictures), so the old form panicked every I2I rewrite in a debug build. The invariant
                    // that actually holds — and the one worth asserting — is the one-directional implication:
                    // if images are present, the task must be one that declares it takes them. The converse
                    // is deliberately NOT asserted, because a rewrite with zero references is the legitimate
                    // text-to-image case.
                    debug_assert!(image_carrier_invariant_holds(
                        carries_image,
                        takes_reference_images
                    ));
                    request
                };
                if let Some(speculative) = refine_speculation(&engine_label) {
                    (request.speculative, request.speculative_verify) =
                        crate::block_draft::request_speculation(
                            Some(speculative),
                            block_draft.as_ref(),
                            allow_block_draft,
                        );
                }
                emit_event(
                    "prompt_refine_load_complete",
                    json!({ "jobId": job_id, "engine": engine_label }),
                );
                if blocking_cancel.is_cancelled() {
                    return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
                }
                // Publish the latest `(current, total)` token count into the coalescing watch channel the
                // loop below reads. `send` is non-blocking and latest-wins — generation is NEVER
                // back-pressured by API latency (the F-038 fix), and the terminal count stays resident so
                // the final progress snapshot is never dropped. A send error means every receiver was
                // dropped (the consumer loop returned early on a POST failure / 409): trip the engine flag
                // so generation bails instead of running unheard (sc-8804, F-003 — the swallowed
                // closed-channel leak, preserved verbatim from the old bounded-channel behavior).
                //
                // The same per-token callback carries the sc-24029 MLX cache bound. MLX's freed-buffer
                // cache is PROCESS-GLOBAL, not per-thread; this callback is used because it is the
                // only hook interleaved with the decode itself — every other seam runs before
                // `generate` starts or after it returns, when the cache has already peaked. Side
                // effect of that global scope: up to once per 16 streamed token events (plus once at
                // decode end) this also discards buffers a CONCURRENT image render had cached, which
                // that render then re-allocates. Declared BEFORE `on_event` so it outlives the borrow
                // and its terminal clear fires after the generate below returns or errors.
                let mut cache_bound = crate::mlx_decode_cache::DecodeCacheBound::mlx();
                let mut on_event = |event: StreamEvent| {
                    if let StreamEvent::Token { index, .. } = event {
                        cache_bound.note_event();
                        if progress_tx
                            .send((index as u32 + 1, max_new_tokens))
                            .is_err()
                        {
                            blocking_cancel.cancel();
                        }
                    }
                };
                let mut kv_cache = Value::Null;
                let mut final_thinking = request.thinking;
                let (output, recovery) = generate_refine_checked(
                    &mut request,
                    &prompt_exclusions,
                    &job_id,
                    task == RefineTask::ImageDescribe && image_reference_count == 1,
                    reply_constraint.as_ref(),
                    pose_source.as_deref(),
                    expansion_contract
                        .as_ref()
                        .map(|(workflow, allowed_ratios, aspect)| ExpansionContract {
                            workflow: *workflow,
                            allowed_ratios,
                            aspect,
                        }),
                    |request| {
                        final_thinking = request.thinking;
                        let (output, kv) =
                            generate_refined(refiner, request, &mut on_event, &job_id)?;
                        kv_cache = kv;
                        Ok(output)
                    },
                )?;
                // SW-7204: an expansion records what it decoded with.
                let decode = if is_h3_expand {
                    crate::block_draft::decode_record(
                        output.decode.as_ref(),
                        refiner.load_report().as_ref(),
                        block_draft.as_ref(),
                    )
                } else {
                    Value::Null
                };
                (output, kv_cache, decode, recovery, final_thinking)
            };

            Ok(output)
        },
    ));

    let mut supervisor = StreamSupervisor::new(
        cancel,
        blocking,
        progress_report_interval(settings),
        Some(PROGRESS_POST_INTERVAL),
    );
    let mut last_posted = None;
    let handling: WorkerResult<()> = async {
        loop {
            match supervisor.next::<()>(api, settings, &job.id, None).await? {
                StreamSignal::ProgressTick => {
                    let latest = *progress_rx.borrow();
                    if let Some((current, total)) = next_progress_post(latest, last_posted) {
                        post_refine_progress(api, &job.id, current, total, work_message, backend)
                            .await?;
                        last_posted = Some((current, total));
                    }
                }
                StreamSignal::Finished => break,
                StreamSignal::CancelRequested | StreamSignal::Event(()) => {}
            }
        }
        Ok(())
    }
    .await;
    let (canceled, result) = supervisor.finish(handling).await?;
    if let Some(fatal) = result.as_ref().ok().and_then(crate::process_fault) {
        return Err(fatal);
    }
    if canceled
        || result
            .as_ref()
            .is_ok_and(|inner| matches!(inner, Err(WorkerError::Canceled(_))))
    {
        mark_job_canceled(api, &job.id, CANCEL_MESSAGE).await?;
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    let (output, kv_cache, decode, recovery, final_thinking) =
        result.map_err(|error| task_join_error("prompt refine task join", error))??;
    let thinking_mode_name = if final_thinking == thinking_mode {
        thinking_mode_name
    } else {
        match final_thinking {
            gen_core::core_llm::ThinkingMode::Auto => "auto",
            gen_core::core_llm::ThinkingMode::Enabled => "enabled",
            gen_core::core_llm::ThinkingMode::Disabled => "disabled",
        }
    };
    let h3_expand_reply = h3_expand_reply.map(|mut reply| {
        reply.decode = decode;
        reply.recovery = recovery;
        reply
    });
    // Preserve the terminal coalesced snapshot even when generation finishes between ticks.
    let latest = *progress_rx.borrow();
    if let Some((current, total)) = next_progress_post(latest, last_posted) {
        post_refine_progress(api, &job.id, current, total, work_message, backend).await?;
    }
    finalize_refine_job(
        api,
        job,
        RefineCompletion {
            task,
            original_prompt,
            target_model_id,
            model,
            thinking_mode_name,
            max_new_tokens,
            done_message,
            qwen_rewriter,
            h3_expand: h3_expand_reply,
            describer_weights_dir,
            image_reference_count,
            emits_json,
            output,
            kv_cache,
            admitted_plan,
        },
    )
    .await
}

/// On platforms with no native prompt-refine provider (neither the macOS MLX twin nor the Windows
/// candle build — e.g. a candle-less Linux worker), the `prompt_refine` capability is never
/// advertised, so this arm is unreachable in practice. Kept so the `run_utility_job` dispatch
/// compiles on all targets.
#[cfg(not(native_lane))]
pub(crate) async fn run_prompt_refine_job(
    _api: &ApiClient,
    _settings: &Settings,
    _job: &JobSnapshot,
) -> WorkerResult<()> {
    Err(WorkerError::InvalidPayload(
        "Native prompt refinement needs the macOS MLX worker or the Windows candle backend; it is \
         not supported on this platform."
            .to_owned(),
    ))
}

/// The coalescing decision (sc-8840, F-038): given the LATEST `(current, total)` token count from
/// the watch channel and the value already posted, return `Some(latest)` when it should be posted
/// (it moved) or `None` when it is a redundant repeat (a stalled decode holds the same value between
/// ticks, so we don't re-POST identical progress). Pure so the coalescing invariant — intermediate
/// repeats dropped, every distinct value (including the terminal one) posted exactly once — is unit
/// testable without an API or real weights.
#[cfg(any(test, native_lane))]
fn next_progress_post(latest: (u32, u32), last_posted: Option<(u32, u32)>) -> Option<(u32, u32)> {
    (last_posted != Some(latest)).then_some(latest)
}

/// Post one coalesced running-progress update (sc-8840, F-038). Maps a `(current, total)` token
/// count to the same `0.4 + 0.5 * within` fraction the old per-token loop used, so the only behavior
/// change is HOW OFTEN it fires (coalesced tick vs. per token), not the reported value.
#[cfg(native_lane)]
async fn post_refine_progress(
    api: &ApiClient,
    job_id: &str,
    current: u32,
    total: u32,
    work_message: &str,
    backend: &str,
) -> WorkerResult<()> {
    let within = if total > 0 {
        (f64::from(current) / f64::from(total)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    update_job(
        api,
        job_id,
        refine_progress(
            JobStatus::Running,
            ProgressStage::Running,
            0.4 + 0.5 * within,
            work_message,
            None,
            backend,
        ),
    )
    .await?;
    Ok(())
}

#[cfg(native_lane)]
fn refine_progress(
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
    result: Option<JsonObject>,
    backend: &str,
) -> ProgressRequest {
    progress_payload_for_backend(status, stage, progress, message, result, backend)
}

/// The prompt-refine generation request: the task's turn, sampler, budget and decode constraint,
/// the job's cancel flag and reasoning mode, and its compressed-KV opt-in (sc-20682). Every other
/// field keeps the contract default (no seed, no MTP).
#[cfg(any(test, native_lane))]
fn refine_text_request(
    messages: Vec<gen_core::core_llm::Message>,
    sampling: gen_core::core_llm::Sampling,
    max_new_tokens: u32,
    constraint: Option<gen_core::core_llm::Constraint>,
    cancel: gen_core::core_llm::CancelFlag,
    thinking: gen_core::core_llm::ThinkingMode,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    gen_core::core_llm::TextLlmRequest {
        progress: Some(crate::load_progress::text_observer()),
        messages,
        sampling,
        max_new_tokens,
        seed: None,
        constraint,
        cancel,
        thinking,
        kv_compression,
        ..Default::default()
    }
}

/// The speculative option a refine request on `model` carries: the dataset describer's own choice for
/// that model ([`DescribeModel::speculative`](crate::batch_describe_jobs::DescribeModel::speculative)),
/// and the backend default for a refiner that is not a describer.
#[cfg(native_lane)]
fn refine_speculation(model: &str) -> Option<gen_core::core_llm::Speculative> {
    crate::batch_describe_jobs::DescribeModel::from_payload(Some(model))
        .ok()
        .and_then(|model| model.speculative())
}

/// The per-image soft-token budget a vision prompt-refine request on `model` carries (SW-F397 D2:
/// `Some(560)` for Gemma 4 31B and 26B-A4B when `carries_image` is true; `None` for text-only
/// requests and every other model).
#[cfg(any(test, native_lane))]
pub(crate) fn refine_image_soft_token_budget(
    model: &str,
    carries_image: bool,
) -> Option<gen_core::core_llm::gemma4::ImageSoftTokenBudget> {
    if !carries_image {
        return None;
    }
    sceneworks_core::dataset_batch_describe::tiered_describer(Some(model))
        .and_then(|describer| describer.image_soft_token_budget)
        .map(|budget| {
            gen_core::core_llm::gemma4::ImageSoftTokenBudget::try_from(budget)
                .expect("TIERED_DESCRIBERS.image_soft_token_budget is a valid Gemma 4 budget")
        })
}

/// An engine-built request (SW-7102, the MiniMax-H3-Image expansion) as this job runs it: it gains
/// the job's cancel flag, progress observer and KV opt-in, and keeps everything the engine set —
/// messages, sampling recipe, budget, reasoning knobs AND its decode constraint.
///
/// The constraint is deliberately NOT passed through [`json_decode_constraint`]. That rule drops a
/// plain JSON mask for a thinking request; the expander's constraint is the reply's JSON schema,
/// which the backends apply only once the reasoning block closes (and which keeps the decode from
/// ending inside it). Dropping it left the answer unconstrained: the expander then ended inside its
/// reasoning with no answer, or answered with a bare caption instead of the two-field object, and
/// the job failed.
#[cfg(any(test, native_lane))]
pub(crate) fn adopt_prepared_request(
    mut request: gen_core::core_llm::TextLlmRequest,
    cancel: gen_core::core_llm::CancelFlag,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
) -> gen_core::core_llm::TextLlmRequest {
    request.cancel = cancel;
    request.progress = Some(crate::load_progress::text_observer());
    request.kv_compression = kv_compression;
    request
}

/// The second attempt of an expansion whose reasoning used up the budget: the same engine-built
/// request (messages, recipe, budget, reply schema, cancel flag and progress observer) with
/// reasoning off, so the chat template closes an empty reasoning block and the schema constraint
/// applies from the first token. `reasoning_effort` is a knob of the reasoning and goes with it.
#[cfg(any(test, native_lane))]
pub(crate) fn answer_only_expansion_request(
    request: &gen_core::core_llm::TextLlmRequest,
) -> gen_core::core_llm::TextLlmRequest {
    let mut retry = request.clone();
    retry.thinking = gen_core::core_llm::ThinkingMode::Disabled;
    retry.reasoning_effort = None;
    retry
}

/// The existing expansion contract, borrowed only while budget recovery runs.
#[cfg(any(test, native_lane))]
struct ExpansionContract<'a> {
    workflow: crate::minimax_h3_image_prompt_expand::Workflow,
    allowed_ratios: &'a [String],
    aspect: &'a gen_core::core_llm::minimax_h3_image_pe::AspectSelection,
}

/// Recover an expansion's budget against its original request BEFORE the shared editor can
/// replace the messages or finish reason. Ordinary refinements use the same checked path.
#[cfg(any(test, native_lane))]
#[allow(clippy::too_many_arguments)]
fn generate_refine_checked(
    request: &mut gen_core::core_llm::TextLlmRequest,
    exclusions: &[sceneworks_core::options::prompt_content::PromptExclusion],
    job_id: &str,
    review_pose: bool,
    reply: Option<&gen_core::core_llm::Constraint>,
    source: Option<&str>,
    mut expansion: Option<ExpansionContract<'_>>,
    mut generate: impl FnMut(
        &gen_core::core_llm::TextLlmRequest,
    ) -> WorkerResult<gen_core::core_llm::TextLlmOutput>,
) -> WorkerResult<(
    gen_core::core_llm::TextLlmOutput,
    crate::minimax_h3_image_prompt_expand::Recovery,
)> {
    use crate::minimax_h3_image_prompt_expand as expand;
    use gen_core::core_llm::FinishReason;
    debug_assert!(!review_pose || expansion.is_none());
    let mut recovery = expand::Recovery::None;
    let output = crate::prompt_content_guard::generate_checked_with_source(
        request,
        exclusions,
        job_id,
        review_pose,
        reply,
        source,
        |request| {
            let mut output = generate(request)?;
            // Only the first native call has the original expansion request and its references.
            let Some(contract) = expansion.take() else {
                return Ok(output);
            };
            if output.finish_reason == Some(FinishReason::Length)
                && (!exclusions.is_empty() || expand::needs_answer_only_retry(&output.text))
            {
                if request.cancel.is_cancelled() {
                    return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
                }
                let discarded_usage = output.usage;
                let retry = answer_only_expansion_request(request);
                output = generate(&retry)?;
                recovery = expand::Recovery::AnswerOnlyRetry;
                emit_event(
                    "minimax_h3_image_expansion_budget_recovery",
                    json!({
                        "jobId": job_id, "maxNewTokens": request.max_new_tokens,
                        "discardedPromptTokens": discarded_usage.prompt_tokens,
                        "discardedGeneratedTokens": discarded_usage.generated_tokens,
                        "retryPromptTokens": output.usage.prompt_tokens,
                        "retryGeneratedTokens": output.usage.generated_tokens,
                    }),
                );
            }
            if !exclusions.is_empty() && output.finish_reason == Some(FinishReason::Length) {
                let partial = expand::salvage_truncated_reply(
                    &output.text,
                    contract.workflow,
                    contract.allowed_ratios,
                    contract.aspect,
                )
                .ok_or_else(|| {
                    WorkerError::Engine(expand::truncated_reply_error(request.max_new_tokens))
                })?;
                // Close only the values the existing salvage path actually recovered. Do not invent
                // a missing ratio. The finalizer retains the truncation notice even if editing stops.
                let mut object = serde_json::Map::new();
                object.insert(
                    "expanded_caption".to_owned(),
                    Value::from(partial.expanded_caption),
                );
                if let Some(ratio) = partial.aspect_ratio {
                    let key = match contract.workflow {
                        expand::Workflow::TextToImage => "aspect_ratio",
                        expand::Workflow::Edit => "target_aspect_ratio",
                    };
                    object.insert(key.to_owned(), Value::from(ratio));
                }
                output.text = Value::Object(object).to_string();
                recovery = expand::Recovery::AnswerOnlyRetryWithPartial;
            }
            Ok(output)
        },
    )?;
    Ok((output, recovery))
}

/// Run the refine decode on `refiner` and record the generation's `llm_kv_cache` event whichever
/// way it ends — completed, or refused, canceled or failed by the engine (sc-20682, sc-20688). A
/// completed decode returns its output with the block its result carries: the event's own block.
#[cfg(native_lane)]
fn generate_refined(
    refiner: &dyn gen_core::core_llm::TextLlm,
    request: &gen_core::core_llm::TextLlmRequest,
    on_event: &mut dyn FnMut(gen_core::core_llm::StreamEvent),
    job_id: &str,
) -> WorkerResult<(gen_core::core_llm::TextLlmOutput, Value)> {
    let generation = crate::load_progress::generate_text(refiner, request, on_event);
    let record = crate::llm_kv_cache::KvCacheRecord::of(
        REFINE_BACKEND,
        request.kv_compression,
        &generation,
        |output| output.kv_cache.as_ref(),
    );
    record.emit(job_id);
    let output = generation.map_err(|error| {
        crate::llm_admission_refusal("prompt-refine generation failed", &error).unwrap_or_else(
            || WorkerError::Engine(format!("prompt-refine generation failed: {error}")),
        )
    })?;
    emit_event(
        "prompt_refine_generation",
        json!({
            "jobId": job_id, "thinkingMode": format!("{:?}", request.thinking),
            "maxNewTokens": request.max_new_tokens, "finishReason": finish_reason_name(output.finish_reason),
            "promptTokens": output.usage.prompt_tokens, "generatedTokens": output.usage.generated_tokens,
            "prefillSeconds": output.timings.as_ref().map(|t| t.prefill.as_secs_f64()),
            "decodeSeconds": output.timings.as_ref().map(|t| t.decode.as_secs_f64()),
            "proposer": output.decode.as_ref().map(|d| d.proposer.label()),
            "proposedTokens": output.decode.as_ref().map(|d| d.proposed_tokens),
            "acceptedTokens": output.decode.as_ref().map(|d| d.accepted_tokens),
            "speculativeDemotedAt": output.decode.as_ref().and_then(|d| d.speculative_demoted_at),
        }),
    );
    Ok((output, record.block().clone()))
}

/// How the decode ended, beside the budget it ended against (sc-24029).
///
/// Carried on BOTH the success and the failure result. A `Rewrite` that stops on
/// `FinishReason::Length` is non-empty and therefore a "success" as far as this job is concerned,
/// but its text is truncated mid-sentence — and the caller that cannot tolerate that (the film
/// planner's per-shot rewrite, whose output feeds a compiled request) has no other way to know.
/// Purely additive: no existing key changes shape, so every current reader is unaffected.
///
/// sc-20682 adds `kvCache`: the KV cache the generation asked for and ran on
/// ([`crate::llm_kv_cache::kv_cache_block`]) — whether it ran compressed and, if not, why.
#[cfg(any(test, native_lane))]
fn generation_block(
    finish_reason: Option<gen_core::core_llm::FinishReason>,
    usage: gen_core::core_llm::Usage,
    max_new_tokens: u32,
    kv_cache: Value,
) -> Value {
    json!({
        "finishReason": finish_reason_name(finish_reason),
        "usage": {
            "promptTokens": usage.prompt_tokens,
            "generatedTokens": usage.generated_tokens,
        },
        "maxNewTokens": max_new_tokens,
        "kvCache": kv_cache,
    })
}

/// The `prompt_refine` result payload, parity with the Python `run_prompt_refine_job`.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
fn refine_result(
    original_prompt: &str,
    refined_prompt: &str,
    thinking: Option<&str>,
    model: &str,
    backend: &str,
    thinking_mode: &str,
    finish_reason: Option<gen_core::core_llm::FinishReason>,
    usage: gen_core::core_llm::Usage,
    max_new_tokens: u32,
    kv_cache: Value,
) -> JsonObject {
    let mut result = JsonObject::new();
    result.insert("originalPrompt".to_owned(), json!(original_prompt));
    result.insert("refinedPrompt".to_owned(), json!(refined_prompt));
    if let Some(thinking) = thinking.filter(|value| !value.trim().is_empty()) {
        result.insert("thinking".to_owned(), json!(thinking));
    }
    result.insert(
        "generation".to_owned(),
        generation_block(finish_reason, usage, max_new_tokens, kv_cache),
    );
    result.insert(
        "executionIdentity".to_owned(),
        json!({
            "provider": "native",
            "model": model,
            "backend": backend,
            "thinkingMode": thinking_mode,
        }),
    );
    result
}

#[cfg(any(test, native_lane))]
fn finish_reason_name(reason: Option<gen_core::core_llm::FinishReason>) -> &'static str {
    use gen_core::core_llm::FinishReason;

    match reason {
        Some(FinishReason::Stop) => "stop",
        Some(FinishReason::Length) => "length",
        Some(FinishReason::Cancelled) => "cancelled",
        Some(FinishReason::ContentFilter) => "content_filter",
        None => "unknown",
    }
}

#[cfg(any(test, native_lane))]
fn empty_refine_failure_detail(
    task: RefineTask,
    finish_reason: Option<gen_core::core_llm::FinishReason>,
    generated_tokens: u32,
    max_new_tokens: u32,
) -> String {
    if task == RefineTask::FilmPlan
        && finish_reason == Some(gen_core::core_llm::FinishReason::Length)
    {
        return format!(
            "The prompt-refinement model exhausted its {max_new_tokens}-token output budget before \
             producing a final answer (generated {generated_tokens} tokens). Select Thinking \
             disabled and try again, or continue with manual plan editing."
        );
    }
    "The prompt-refinement model returned an empty prompt.".to_owned()
}

#[cfg(any(test, native_lane))]
#[allow(clippy::too_many_arguments)]
fn refine_failure_result(
    thinking: Option<&str>,
    model: &str,
    backend: &str,
    thinking_mode: &str,
    finish_reason: Option<gen_core::core_llm::FinishReason>,
    usage: gen_core::core_llm::Usage,
    max_new_tokens: u32,
    kv_cache: Value,
) -> JsonObject {
    let mut result = JsonObject::new();
    if let Some(thinking) = thinking.filter(|value| !value.trim().is_empty()) {
        result.insert("thinking".to_owned(), json!(thinking));
    }
    result.insert(
        "generation".to_owned(),
        generation_block(finish_reason, usage, max_new_tokens, kv_cache),
    );
    result.insert(
        "executionIdentity".to_owned(),
        json!({
            "provider": "native",
            "model": model,
            "backend": backend,
            "thinkingMode": thinking_mode,
        }),
    );
    result
}

#[cfg(test)]
#[path = "prompt_refine_jobs_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
mod opt_tests {
    use super::*;
    use crate::admission::utility::LlmVlmComposition;
    use crate::block_draft::BlockDraftChoice;
    use gen_core::core_llm::{
        CancelFlag, KvCompressionPolicy, LayerResidency, LoadSpec, Quantize, Speculative,
        SpeculativeVerify, TextLlmRequest,
    };

    fn bf16_draft_choice(verify: SpeculativeVerify) -> BlockDraftChoice {
        BlockDraftChoice {
            repo: "SceneWorks/qwen3.8-27b-dflash2".to_owned(),
            revision: "9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9".to_owned(),
            dir: PathBuf::from("/hub/dflash2"),
            precision: "q8",
            lm_head_precision: Some("q8"),
            decided_for: "Mlx bf16".to_owned(),
            auto_keeps_mtp: None,
            verify,
        }
    }

    #[test]
    fn apply_refine_composition_toggles_layer_residency_and_drops_draft_in_optimized_mode() {
        let draft = bf16_draft_choice(SpeculativeVerify::Linear);
        let mut base =
            crate::block_draft::with_block_draft(LoadSpec::dense("/hub/qwen38-bf16"), Some(&draft));
        base.mtp_head_source = Some("/hub/mtp".to_owned());

        // Resident composition keeps Resident layer_residency, block draft, shadow LM head, and MTP head.
        let (res_spec, res_draft) = apply_refine_composition(
            base.clone(),
            Some(draft.clone()),
            &LlmVlmComposition::resident(KvCompressionPolicy::Off),
        );
        assert_eq!(res_spec.layer_residency, LayerResidency::Resident);
        assert_eq!(res_spec.draft_source.as_deref(), Some("/hub/dflash2"));
        assert_eq!(res_spec.draft_quantize, Some(Quantize::Q8));
        assert_eq!(res_spec.draft_lm_head_quantize, Some(Quantize::Q8));
        assert_eq!(res_spec.mtp_head_source.as_deref(), Some("/hub/mtp"));
        assert!(res_draft.is_some());

        // Optimized composition selects Sequential layer_residency and drops block draft + shadow head + MTP.
        let (opt_spec, opt_draft) =
            apply_refine_composition(base, Some(draft), &LlmVlmComposition::optimized(false));
        assert_eq!(opt_spec.layer_residency, LayerResidency::Sequential);
        assert_eq!(opt_spec.draft_source, None);
        assert_eq!(opt_spec.draft_quantize, None);
        assert_eq!(opt_spec.draft_lm_head_quantize, None);
        assert_eq!(opt_spec.mtp_head_source, None);
        assert!(opt_draft.is_none());

        // GGUF files keep Resident layer_residency because engines refuse Sequential on GGUF.
        let gguf = LoadSpec::dense("/hub/model.gguf");
        let (gguf_opt, _) =
            apply_refine_composition(gguf, None, &LlmVlmComposition::optimized(false));
        assert_eq!(gguf_opt.layer_residency, LayerResidency::Resident);
    }

    #[test]
    fn prepare_expansion_request_with_draft_honors_decision_table_and_optimized_drop() {
        let tree_verify = SpeculativeVerify::Tree { max_rows: 16 };
        let draft = bf16_draft_choice(tree_verify);

        let resident = prepare_expansion_request_with_draft(
            TextLlmRequest::default(),
            CancelFlag::new(),
            KvCompressionPolicy::Off,
            Some(&draft),
            true,
        );
        assert_eq!(resident.speculative, Some(Speculative::Auto));
        assert_eq!(resident.speculative_verify, tree_verify);

        let optimized = prepare_expansion_request_with_draft(
            TextLlmRequest::default(),
            CancelFlag::new(),
            KvCompressionPolicy::Qualified,
            Some(&draft),
            false,
        );
        assert_eq!(optimized.speculative, Some(Speculative::Off));
        assert_eq!(optimized.speculative_verify, SpeculativeVerify::Linear);
    }
}
