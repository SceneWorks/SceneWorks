//! Historical `advanced` map, including reader-only wire fields and host-owned receipts.
//! Sharing decisions remain with workflow_share: a Context option may be portable or private.
use crate::{
    DefaultRule::*,
    Effect,
    IntentClass::*,
    OptionSpec,
    Predicate::{self, *},
    Shape::*,
};

const IMAGE: Predicate = Modality("image");
const VIDEO: Predicate = Modality("video");
const VISUAL: Predicate = Any(&[IMAGE, VIDEO]);
const STEP_CACHE_FAMILIES: Predicate = Any(&[
    Family("flux2-dev"),
    Family("qwen-image-2-1"),
    Family("sd3"),
    Family("ideogram"),
    Family("wan-video"),
    Family("ltx-video"),
    Family("mochi"),
]);
const STEP_CACHE_EXCLUDED_MODELS: Predicate = Any(&[
    ModelId("qwen_image_2_1_turbo"),
    ModelId("sd3_5_large_turbo"),
    ModelId("ideogram_4_turbo"),
]);
const STEP_CACHE: Predicate = All(&[
    VISUAL,
    STEP_CACHE_FAMILIES,
    Not(&STEP_CACHE_EXCLUDED_MODELS),
]);
const PHASES: Predicate = ModelContains("loraCompatibility.types", "acceleration");
const MOSS: Predicate = Family("moss_image");
const LTX: Predicate = Family("ltx-video");
const LTX25: Predicate = Any(&[Generator("ltx_2_5"), Generator("ltx_2_5_distilled")]);
const H3: Predicate = All(&[VIDEO, Family("minimax-h3")]);
const LTX23: Predicate = All(&[VIDEO, ModelId("ltx_2_3")]);
const PID: Predicate = ModelField("ui.pid");
const POSE: Predicate = ModelField("ui.poseLibrary");
const CONTROL: Predicate = ModelField("ui.controlModes");
const ENHANCER: Predicate = Any(&[
    Family("ideogram-4-6-dev"),
    ModelField("ui.promptEnhance"),
    Feature("supports_prompt_enhancement"),
]);
const INTERLEAVE: Predicate = Capability("interleave");
const DETAIL: Predicate = Capability("image_detail");
const PULID: Predicate = Adapter("pulid_flux");
const CLIP: Predicate = Any(&[Capability("extend_clip"), Capability("video_bridge")]);
const NUMBER_INPUT: &str = "Native numeric readers accept a JSON number or a trimmed numeric string; malformed values use the route fallback. Strict enqueue checks apply first.";
const LEGACY_FLAG: &str = "Legacy image flag accepts true, nonzero numbers and nonempty strings/arrays; strict route checks apply first.";

const fn effect(when: &'static str, action: &'static str, target: &'static str) -> Effect {
    Effect {
        when,
        action,
        target,
    }
}

macro_rules! opt {
    ($key:literal, $shape:expr, $default:expr, $predicate:expr, $intent:expr, $binding:literal) => {
        OptionSpec::new(
            concat!("advanced.", $key),
            "advanced",
            $key,
            $shape,
            $default,
            $intent,
            $binding,
        )
        .applies($predicate)
    };
}
macro_rules! context {
    ($key:literal, $shape:expr, $predicate:expr, $binding:literal) => {
        opt!($key, $shape, Absent, $predicate, Context, $binding).internal()
    };
}

macro_rules! nested {
    ($parent:literal, $key:literal, $shape:expr, $default:expr, $predicate:expr, $intent:expr, $binding:literal) => {
        OptionSpec::new(
            concat!("advanced.", $parent, ".", $key),
            concat!("advanced.", $parent),
            $key,
            $shape,
            $default,
            $intent,
            $binding,
        )
        .applies($predicate)
    };
}

pub(crate) const SPECS: &[OptionSpec] = &[
    opt!("lowResStart", Object("LowResStartV1"), Absent, Feature("low_res_start"), WhatToMake, "versioned low-res recipe params")
        .limits(&["version 1; k positive and below executed steps; scale 0.25..=0.9"])
        .ui("Low-res start", "lowResStart")
        .ui_group("sampling")
        .ui_tooltip("Denoise the first K steps on a reduced latent grid, then resize and re-noise onto the full target resolution for steps K..M.")
        .compat("Active recipe requires outer workflow share v2. Execution requires exported low_res_start support."),
    nested!("lowResStart", "version", Integer, Required, Feature("low_res_start"), Context, "low-res recipe version").limits(&["1"]),
    nested!("lowResStart", "k", Integer, Required, Feature("low_res_start"), WhatToMake, "completed low-res steps").limits(&["1 <= k < executed steps"]),
    nested!("lowResStart", "scale", Number, Required, Feature("low_res_start"), WhatToMake, "spatial scale").limits(&["0.25..=0.9"]),
    opt!("chainedDenoisePasses", Object("ChainedDenoisePassesV1"), Absent, Feature("chained_denoise_passes"), WhatToMake, "GenerationRequest.features.chained_denoise_passes")
        .limits(&["WholeJobWorkLimits::v1; version 1; 1..=16 passes; denoise in (0, 1]; steps >= 1"])
        .effects(&[effect("present", "exclude", "advanced.phases")])
        .ui("Chained denoise passes", "chainedDenoisePasses")
        .ui_group("sampling")
        .ui_tooltip("Run an ordered chain of denoise passes with per-pass steps, sampler, scheduler, denoise fraction, guidance, and boundary transitions.")
        .compat("Active recipe requires outer workflow share v2. Execution requires exported chained_denoise_passes support and checked WholeJobWorkLimits::v1."),
    nested!("chainedDenoisePasses", "version", Integer, Required, Feature("chained_denoise_passes"), Context, "ChainedDenoisePassesSpec.version").limits(&["1"]),
    nested!("chainedDenoisePasses", "passes", List("ChainedDenoisePassEntry"), Required, Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassesSpec.passes").limits(&["1..=16 authored passes; whole-job expanded work limits"]),
    nested!("chainedDenoisePasses.passes[]", "pass_role", Text, Absent, Feature("chained_denoise_passes"), Context, "ChainedDenoisePassEntry.pass_role").limits(&["unique non-empty pass role"]),
    nested!("chainedDenoisePasses.passes[]", "steps", Integer, Inherit("request steps"), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.steps").limits(&[">= 1"]),
    nested!("chainedDenoisePasses.passes[]", "sampler", Text, Inherit("request sampler"), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.sampler"),
    nested!("chainedDenoisePasses.passes[]", "scheduler", Text, Inherit("request scheduler"), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.scheduler"),
    nested!("chainedDenoisePasses.passes[]", "denoise", Number, Literal("1"), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.denoise").limits(&["(0.0, 1.0]"]),
    nested!("chainedDenoisePasses.passes[]", "guidance", Number, Inherit("request guidance"), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.guidance").limits(&["finite"]),
    nested!("chainedDenoisePasses.passes[]", "guidance_operator", OneOf("plain_cfg | cfg_rescale | qwen_channel_l2_norm_rescale | boogu_residual_cfg_negated | apg | cfg_pp | pag | cfg_zero_star"), Absent, Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.guidance_operator"),
    nested!("chainedDenoisePasses.passes[]", "adapters", List("adapter,weight"), Literal("[]"), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.adapters"),
    nested!("chainedDenoisePasses.passes[]", "transition", Object("ChainedDenoiseTransitionMode"), Absent, Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.transition"),
    nested!("chainedDenoisePasses.passes[]", "estimate_source", OneOf("endpoint_evaluation | previous_evaluation"), Literal("\"endpoint_evaluation\""), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.estimate_source"),
    nested!("chainedDenoisePasses.passes[]", "history", OneOf("reset | carry"), Literal("\"reset\""), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.history"),
    nested!("chainedDenoisePasses.passes[]", "seed_policy", Object("ChainedDenoiseSeedPolicy"), Absent, Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.seed_policy").compat("Explicit seeds serialize as decimal strings for >2^53 u64 precision."),
    nested!("chainedDenoisePasses.passes[]", "target_streams", Strings, Literal("[]"), Feature("chained_denoise_passes"), WhatToMake, "ChainedDenoisePassEntry.target_streams"),

    nested!("mossImage", "acceleration", OneOf("off | unmerged_bf16 | full_fp32 | turbo4_bf16 | turbo4_fp32 | turbo8_bf16 | turbo8_fp32 | dmd2_bf16"), Literal("\"off\""), MOSS, WhatToMake, "MossImageOptions.acceleration")
        .effects(&[effect("DMD", "exclude", "advanced.sampler"),effect("DMD", "exclude", "advanced.scheduler"),effect("DMD", "exclude", "advanced.schedulerShift"),effect("DMD", "exclude", "advanced.mossImage.training_shift"),effect("DMD", "exclude", "image.negativePrompt"),effect("DMD", "override", "advanced.steps"),effect("DMD", "override", "advanced.guidanceScale")])
        .limits(&["MossImageResolved::resolve"])
        .ui("Acceleration", "select")
        .ui_group("model"),
    nested!("mossImage", "max_sequence_length", Integer, Literal("4096"), MOSS, WhatToMake, "MossImageOptions.max_sequence_length")
        .limits(&["1..=4096"])
        .ui("Context limit", "number")
        .ui_group("sampling")
        .ui_bounds(Some("1"), Some("4096"), None),
    nested!("mossImage", "uncond_skip_layers", Numbers, Provider("ordinary [22], DMD no skipping"), MOSS, WhatToMake, "MossImageOptions.uncond_skip_layers")
        .limits(&["integer layers 0..=41"])
        .ui("Unconditional skip layers", "mossOrdinary")
        .ui_group("sampling")
        .compat("Null uses default; [] disables skipping."),
    nested!("mossImage", "uncond_skip_start", Number, Literal("0"), MOSS, WhatToMake, "MossImageOptions.uncond_skip_start")
        .limits(&["0 <= start <= stop <= 1"])
        .compat("Omitted with stop: the skip follows the SLG window, else the whole schedule."),
    nested!("mossImage", "uncond_skip_stop", Number, Literal("1"), MOSS, WhatToMake, "MossImageOptions.uncond_skip_stop")
        .limits(&["0 <= start <= stop <= 1"])
        .compat("Omitted with start: the skip follows the SLG window, else the whole schedule. Studio sends 0.5."),
    nested!("mossImage", "training_shift", Number, Literal("1"), MOSS, WhatToMake, "MossImageOptions.training_shift")
        .limits(&["positive finite"])
        .ui("Training shift", "number")
        .ui_group("sampling")
        .ui_bounds(Some("0"), None, Some("any"))
        .compat("Omission and null use frozen grid shift 1."),
    nested!("mossImage", "slg", Object("layers,scale,start,stop"), Absent, MOSS, WhatToMake, "MossSkipLayerGuidance").limits(&["MossImageResolved::resolve"]),
    nested!("mossImage.slg", "layers", Numbers, Required, MOSS, WhatToMake, "MossSkipLayerGuidance.layers").limits(&["integer layers 0..=41"]),
    nested!("mossImage.slg", "scale", Number, Required, MOSS, WhatToMake, "MossSkipLayerGuidance.scale").limits(&["finite >=0"]),
    nested!("mossImage.slg", "start", Number, Required, MOSS, WhatToMake, "MossSkipLayerGuidance.start").limits(&["0 <= start <= stop <= 1"]),
    nested!("mossImage.slg", "stop", Number, Required, MOSS, WhatToMake, "MossSkipLayerGuidance.stop").limits(&["0 <= start <= stop <= 1"]),
    nested!("mossImage", "prompt_enhancer", Object("MossPromptEnhancer"), Absent, MOSS, WhatToMake, "MossImageOptions.prompt_enhancer")
        .limits(&["text_to_image; MossImageResolved::resolve"])
        .effects(&[effect("present", "require", "advanced.enhancePrompt")])
        .ui("Prompt enhancer", "mossPromptEnhancer")
        .ui_group("model")
        .compat("Absent keys use ComfyUI's MOSS TextGenerate defaults; captions replay recorded captions instead of generating."),
    nested!("mossImage.prompt_enhancer", "captions", Strings, Absent, MOSS, WhatToMake, "MossPromptEnhancer.captions").limits(&["one nonempty caption per prompt"]),
    nested!("mossImage.prompt_enhancer", "system_prompt", Text, Provider("MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT"), MOSS, WhatToMake, "MossPromptEnhancer.system_prompt").compat("An empty string sends no system turn."),
    nested!("mossImage.prompt_enhancer", "sampling", Bool, Literal("true"), MOSS, WhatToMake, "MossPromptEnhancer.sampling"),
    nested!("mossImage.prompt_enhancer", "top_k", Integer, Literal("64"), MOSS, WhatToMake, "MossPromptEnhancer.top_k").limits(&["0 disables"]),
    nested!("mossImage.prompt_enhancer", "top_p", Number, Literal("0.95"), MOSS, WhatToMake, "MossPromptEnhancer.top_p").limits(&["0..=1"]),
    nested!("mossImage.prompt_enhancer", "min_p", Number, Literal("0.05"), MOSS, WhatToMake, "MossPromptEnhancer.min_p").limits(&["0..=1"]),
    nested!("mossImage.prompt_enhancer", "repetition_penalty", Number, Literal("1"), MOSS, WhatToMake, "MossPromptEnhancer.repetition_penalty").limits(&["finite > 0"]),
    nested!("mossImage.prompt_enhancer", "presence_penalty", Number, Literal("0"), MOSS, WhatToMake, "MossPromptEnhancer.presence_penalty").limits(&["finite"]),
    nested!("mossImage.prompt_enhancer", "seed", Integer, Inherit("request seed"), MOSS, WhatToMake, "MossPromptEnhancer.seed"),
    nested!("mossImage.prompt_enhancer", "thinking", Bool, Literal("false"), MOSS, WhatToMake, "MossPromptEnhancer.thinking"),
    nested!("mossImage", "pag", Object("PagConfig"), Absent, MOSS, WhatToMake, "MossImageOptions.pag").limits(&["MossImageResolved::resolve"]),
    nested!("mossImage.pag", "scale", Number, Required, MOSS, WhatToMake, "PagConfig.scale").limits(&["0..=15"]),
    nested!("mossImage.pag", "layers", Numbers, Absent, MOSS, WhatToMake, "PagConfig.layers").limits(&["integer layers 0..=41"]),
    nested!("mossImage.pag", "start", Number, Absent, MOSS, WhatToMake, "PagConfig.start").limits(&["0 <= start <= stop <= 1"]),
    nested!("mossImage.pag", "stop", Number, Absent, MOSS, WhatToMake, "PagConfig.stop").limits(&["0 <= start <= stop <= 1"]),
    nested!("mossImage.pag", "adaptive_scale", Number, Absent, MOSS, WhatToMake, "PagConfig.adaptive_scale").limits(&["finite >= 0"]),
    nested!("nag", "negativePrompt", Text, Literal("\"\""), ModelField("nag"), WhatToMake, "NagConfig.negative_prompt").aliases(&["negative_prompt"]),
    nested!("nag", "phi", Number, Literal("4"), ModelField("nag"), WhatToMake, "NagConfig.phi").limits(&["finite 0..=20"]),
    nested!("nag", "tau", Number, Literal("2.5"), ModelField("nag"), WhatToMake, "NagConfig.tau").limits(&["finite 0.01..=20"]),
    nested!("nag", "alpha", Number, Literal("0.25"), ModelField("nag"), WhatToMake, "NagConfig.alpha").limits(&["finite 0..=1"]),
    nested!("pag", "scale", Number, Required, ModelField("pag"), WhatToMake, "PagConfig.scale").limits(&["0..=pag.maxScale"]),
    nested!("pag", "layers", Numbers, Model("pag.defaultLayers"), ModelField("pag"), WhatToMake, "PagConfig.layers").limits(&["integer block indices 0..pag.numBlocks"]),
    nested!("pag", "start", Number, Model("pag.defaultStart"), ModelField("pag"), WhatToMake, "PagConfig.start").limits(&["0 <= start <= stop <= 1"]),
    nested!("pag", "stop", Number, Model("pag.defaultStop"), ModelField("pag"), WhatToMake, "PagConfig.stop").limits(&["0 <= start <= stop <= 1"]),
    nested!("pag", "adaptiveScale", Number, Literal("0"), ModelField("pag"), WhatToMake, "PagConfig.adaptive_scale").aliases(&["adaptive_scale"]).limits(&["finite >= 0"]),
    nested!("mossImageEdit", "reference_max_edge", Integer, Provider("AuthoredEditOptions::resolve"), MOSS, WhatToMake, "MossImageEditInputs.reference_max_edge")
        .limits(&["16..=4096"])
        .ui("Reference maximum edge", "number")
        .ui_group("sampling")
        .ui_bounds(Some("16"), Some("4096"), Some("1"))
        .ui_placeholder("Output size")
        .ui_tooltip("Leave empty to match the output's longer side. Much smaller references can shrink the picture or change the scene."),
    nested!("mossImageEdit", "use_kv_cache", Bool, Literal("true"), MOSS, MachineBudget, "MossImageEditInputs.use_kv_cache")
        .ui("Cache reference K/V", "checkbox")
        .ui_group("sampling"),
    nested!("veda", "enabled", Bool, Literal("false"), H3, WhatToMake, "H3VedaSettings.enabled"),
    nested!("veda", "generated", Text, Literal("\"90%\""), H3, WhatToMake, "H3VedaSettings.generated").limits(&["percentage [0,100) or positive u32 tiles"]),
    nested!("veda", "reference", Text, Literal("\"90%\""), H3, WhatToMake, "H3VedaSettings.reference").limits(&["percentage [0,100) or positive u32 tiles"]),
    nested!("veda", "fullAttentionLayers", Text, Literal("\"\""), H3, WhatToMake, "H3VedaSettings.full_attention_layers").limits(&["h3_veda::indices native layer domain"]),
    nested!("veda", "fullAttentionSteps", Text, Literal("\"\""), H3, WhatToMake, "H3VedaSettings.full_attention_steps").limits(&["h3_veda::indices effective step domain"]),
    nested!("phases[]", "steps", Integer, Required, PHASES, WhatToMake, "MultiPhaseSpec.steps").limits(&["positive; phase sum within request limit"]),
    nested!("phases[]", "guidance", Number, Inherit("request guidance"), PHASES, WhatToMake, "MultiPhaseSpec.guidance").limits(&["finite; >= 0"]),
    nested!("phases[]", "loras", List("index,weight"), Literal("[]"), PHASES, WhatToMake, "MultiPhaseSpec.loras"),
    nested!("phases[].loras[]", "index", Integer, Required, PHASES, WhatToMake, "PhaseLoraRef.index").limits(&["index into request loras"]),
    nested!("phases[].loras[]", "weight", Number, Inherit("adapter load-time scale"), PHASES, WhatToMake, "PhaseLoraRef.weight").limits(&["finite"]),
    nested!("poses[]", "keypoints", List("x,y,confidence coordinates"), Absent, POSE, WhatToMake, "pose body skeleton"),
    nested!("poses[]", "hands", List("hand coordinate arrays"), Absent, POSE, WhatToMake, "pose hand skeleton"),
    nested!("poses[]", "face", List("face coordinate arrays"), Absent, POSE, WhatToMake, "pose face skeleton"),
    nested!("structuredPrompt", "version", Integer, Literal("1"), Family("ideogram"), Context, "structured prompt version"),
    nested!("structuredPrompt", "intent", Text, Literal("\"\""), Family("ideogram"), WhatToMake, "authored high-level description"),
    nested!("structuredPrompt", "caption", Object("Ideogram caption document"), Absent, Family("ideogram"), WhatToMake, "serialized Ideogram structured caption").ui("Structured caption", "ideogramCaption"),

    // Field names and constraints mirror ideogramCaption.js; rendering remains source-owned.
    nested!("structuredPrompt.caption", "high_level_description", Text, Absent, Family("ideogram"), WhatToMake, "Ideogram caption high-level description"),
    nested!("structuredPrompt.caption", "style_description", Object("aesthetics,lighting,photo or art_style,medium,color_palette"), Absent, Family("ideogram"), WhatToMake, "Ideogram caption style").limits(&["ideogramCaption::STYLE_KNOWN_KEYS; exactly one of photo/art_style; canonical key order depends on discriminator"]),
    nested!("structuredPrompt.caption", "compositional_deconstruction", Object("background,elements"), Required, Family("ideogram"), WhatToMake, "Ideogram caption composition").limits(&["ideogramCaption::COMPOSITION_KEY_ORDER; unknown keys rejected"]),
    nested!("structuredPrompt.caption.style_description", "aesthetics", Text, Absent, Family("ideogram"), WhatToMake, "Ideogram caption aesthetics").compat("Missing recommended style keys produce advisory key-order warnings."),
    nested!("structuredPrompt.caption.style_description", "lighting", Text, Absent, Family("ideogram"), WhatToMake, "Ideogram caption lighting"),
    nested!("structuredPrompt.caption.style_description", "medium", Text, Absent, Family("ideogram"), WhatToMake, "Ideogram caption medium"),
    nested!("structuredPrompt.caption.style_description", "photo", Text, Absent, Family("ideogram"), WhatToMake, "Ideogram photographic style discriminator")
        .effects(&[effect("present", "exclude", "advanced.structuredPrompt.caption.style_description.art_style")]),
    nested!("structuredPrompt.caption.style_description", "art_style", Text, Absent, Family("ideogram"), WhatToMake, "Ideogram art style discriminator")
        .effects(&[effect("present", "exclude", "advanced.structuredPrompt.caption.style_description.photo")]),
    nested!("structuredPrompt.caption.style_description", "color_palette", Strings, Absent, Family("ideogram"), WhatToMake, "Ideogram global color palette").limits(&["ideogramCaption::STYLE_PALETTE_MAX = 16; each matches ^#[0-9A-F]{6}$"]),
    nested!("structuredPrompt.caption.compositional_deconstruction", "background", Text, Literal("\"\""), Family("ideogram"), WhatToMake, "Ideogram composition background").compat("Required in a submitted composition; emptyCaption creates an empty string."),
    nested!("structuredPrompt.caption.compositional_deconstruction", "elements", List("type,bbox,text,desc,color_palette"), Literal("[]"), Family("ideogram"), WhatToMake, "Ideogram ordered layout elements").limits(&["ideogramCaption::ELEMENT_KNOWN_KEYS; text field only on text elements"]).compat("Required in a submitted composition; empty list produces advisory warning."),
    nested!("structuredPrompt.caption.compositional_deconstruction.elements[]", "type", OneOf("obj | text"), Required, Family("ideogram"), WhatToMake, "Ideogram element discriminator").limits(&["ideogramCaption::ELEMENT_TYPES"]),
    nested!("structuredPrompt.caption.compositional_deconstruction.elements[]", "bbox", Numbers, Absent, Family("ideogram"), WhatToMake, "Ideogram element bounding box").limits(&["ideogramCaption::BBOX_MIN = 0; BBOX_MAX = 1000; exactly four integers [ymin,xmin,ymax,xmax]; ymin <= ymax and xmin <= xmax"]).compat("Editor rounds/clamps coordinates; submitted caption validator rejects invalid boxes."),
    nested!("structuredPrompt.caption.compositional_deconstruction.elements[]", "text", Text, Literal("\"\""), Family("ideogram"), WhatToMake, "Ideogram rendered text").limits(&["type must be text; absent for obj"]),
    nested!("structuredPrompt.caption.compositional_deconstruction.elements[]", "desc", Text, Literal("\"\""), Family("ideogram"), WhatToMake, "Ideogram element description"),
    nested!("structuredPrompt.caption.compositional_deconstruction.elements[]", "color_palette", Strings, Absent, Family("ideogram"), WhatToMake, "Ideogram element color palette").limits(&["ideogramCaption::ELEMENT_PALETTE_MAX = 5; each matches ^#[0-9A-F]{6}$"]),
    nested!("structuredPrompt", "magicPromptBackend", Text, Absent, Family("ideogram"), Context, "caption author provenance"),
    nested!("structuredPrompt", "edited", Bool, Literal("false"), Family("ideogram"), Context, "caption edit provenance"),
    nested!("structuredPrompt", "runtimePrompt", Text, Literal("\"\""), Family("ideogram"), WhatToMake, "serialized structured prompt"),
    nested!("flux3_layout", "version", Integer, Literal("1"), Family("flux3"), Context, "Layout.version").limits(&["must equal 1"]),
    nested!("flux3_layout", "boxes", List("FLUX.3 placement/edit box"), Required, Family("flux3"), WhatToMake, "Layout.boxes").ui("Layout boxes", "layoutEditor"),
    nested!("flux3_layout.boxes[]", "id", Text, Required, Family("flux3"), Context, "stable box identity").limits(&["distinct nonempty text"]),
    nested!("flux3_layout.boxes[]", "desc", Text, Absent, Family("flux3"), WhatToMake, "box caption"),
    nested!("flux3_layout.boxes[]", "bbox", Numbers, Absent, Family("flux3"), WhatToMake, "placement coordinates").limits(&["flux3::Layout::from_json"]),
    nested!("flux3_layout.boxes[]", "src_bbox", Numbers, Absent, Family("flux3"), WhatToMake, "edit source coordinates").limits(&["flux3::Layout::from_json"]),
    nested!("flux3_layout.boxes[]", "tgt_bbox", Numbers, Absent, Family("flux3"), WhatToMake, "edit target coordinates").limits(&["flux3::Layout::from_json"]),
    nested!("flux3_layout.boxes[]", "bbox_space", Text, Literal("\"normalized\""), Family("flux3"), WhatToMake, "placement coordinate space").limits(&["flux3::layouts::Space"]),
    nested!("flux3_layout.boxes[]", "src_space", Text, Literal("\"normalized\""), Family("flux3"), WhatToMake, "source coordinate space").limits(&["flux3::layouts::Space"]),
    nested!("flux3_layout.boxes[]", "tgt_space", Text, Literal("\"normalized\""), Family("flux3"), WhatToMake, "target coordinate space").limits(&["flux3::layouts::Space"]),
    nested!("flux3_layout.boxes[]", "from", Text, Absent, Family("flux3"), WhatToMake, "layout edit origin").limits(&["flux3::pup::is_row_origin"]),
    nested!("flux3_layout.boxes[]", "reference_id", Text, Absent, Family("flux3"), WhatToMake, "reference attachment identity"),
    nested!("timelineContext", "action", OneOf("extend | replace | bridge"), Absent, VIDEO, Context, "editor generation action").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "timelineId", Text, Absent, VIDEO, Context, "applyTimelineGenerationResult target timeline").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "timelineName", Text, Absent, VIDEO, Context, "editor timeline display name").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "itemId", Text, Absent, VIDEO, Context, "applyTimelineGenerationResult replacement item").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "trackId", Text, Absent, VIDEO, Context, "applyTimelineGenerationResult output track").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "sourceAssetId", Text, Absent, VIDEO, Context, "editor source asset context").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "sourceTimestamp", Number, Absent, VIDEO, Context, "sourceTimestampAtPlayhead source time in seconds").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "timelineStart", Number, Absent, VIDEO, Context, "applyTimelineGenerationResult insertion start in seconds").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("timelineContext", "timelineEnd", Number, Absent, VIDEO, Context, "applyTimelineGenerationResult bridge end in seconds").compat("Optional editor context copied to the video sidecar; omitted fields remain absent."),
    nested!("controlWeights", "overlayId", Text, Absent, CONTROL, WhatToMake, "trained overlay registry identity"),
    nested!("controlWeights", "path", Text, Absent, CONTROL, Context, "resolved local control weights").internal(),
    nested!("pidCheckpoint", "repo", Text, Provider("PID student repository"), PID, WhatToMake, "PiD student repository"),
    nested!("pidCheckpoint", "filename", Text, Provider("PID student filename"), PID, WhatToMake, "PiD student filename").limits(&["pid::safe_weight_filename"]),

    // Sampling: the model's menu and engine fallback remain independent of an explicit override.
    opt!("resolution", Text, Model("defaults.resolution"), VISUAL, WhatToMake, "request width/height and recipe resolution")
        .limits(&["limits.resolutions", "limits.minDimension", "limits.maxDimension", "limits.requiresDimensionsMultipleOf"])
        .ui("Resolution", "aspectResolution")
        .ui_group("model")
        .recorded(),
    opt!("sampler", Text, Model("defaults.sampler"), Any(&[ModelField("limits.samplers"), Feature("samplers")]), WhatToMake, "GenerationRequest.sampler")
        .limits(&["limits.samplers", "generator.samplers"])
        .ui("Sampler", "select")
        .ui_group("sampling")
        .compat("Blank and default mean absent; native route normalizes unsupported historical overrides."),
    opt!("scheduler", Text, Model("defaults.scheduler"), Any(&[ModelField("limits.schedulers"), Feature("schedulers")]), WhatToMake, "GenerationRequest.scheduler")
        .limits(&["limits.schedulers", "generator.schedulers"])
        .ui("Scheduler", "select")
        .ui_group("sampling")
        .compat("Blank and default mean absent; native route normalizes unsupported historical overrides."),
    opt!("schedulerShift", Number, Model("defaults.schedulerShift"), Any(&[ModelField("image.supportsSchedulerShift"), ModelField("video.supportsSchedulerShift"), ModelField("limits.schedulers")]), WhatToMake, "GenerationRequest.scheduler_shift")
        .aliases(&["timestepShift"])
        .limits(&["image_sampling_controls::requested_scheduler_shift"])
        .ui("Schedule shift", "number")
        .ui_group("sampling")
        .ui_bounds(Some("0"), None, Some("any"))
        .ui_placeholder("Model default")
        .compat("Image reads canonical first, then timestepShift (number or numeric string). SenseNova interleave uses timestepShift directly; nonpositive legacy SenseNova edit falls back to 3."),
    opt!("cfgInterval", Numbers, Provider("checkpoint CFG interval"), ModelField("image.supportsCfgInterval"), WhatToMake, "GenerationRequest.cfg_interval")
        .limits(&["0 <= start < end <= 1", "image_sampling_controls::requested_cfg_interval"])
        .effects(&[effect("CFG off", "disable", "advanced.cfgInterval")])
        .ui("Guidance interval", "numberPair")
        .ui_group("sampling")
        .ui_placeholder("0, 1"),
    opt!("captionOverflow", OneOf("warn | error | silent"), Provider("checkpoint caption policy"), ModelField("image.captionOverflowPolicies"), WhatToMake, "GenerationRequest.caption_overflow")
        .limits(&["image.captionOverflowPolicies"])
        .ui("Long prompts", "select")
        .ui_group("sampling"),
    opt!("h3ImageSampler", Object("MiniMax-H3-Image sampler and LCM noise controls"), Absent, ModelField("image.supportsH3ImageSampler"), WhatToMake, "gen_core::h3_image::H3ImageSampler")
        .limits(&["image_sampling_controls::requested_h3_image_sampler"])
        .ui("Sampler", "h3ImageSampler")
        .ui_group("sampling"),
    opt!("nag", Object("Normalized Attention Guidance controls"), Absent, ModelField("nag"), WhatToMake, "gen_core::NagConfig")
        .limits(&["nag::requested_nag"])
        .ui("Normalized Attention Guidance", "nag")
        .ui_group("sampling"),
    opt!("pag", Object("Perturbed-Attention Guidance controls"), Absent, ModelField("pag"), WhatToMake, "gen_core::PagConfig")
        .limits(&["pag::requested_pag"])
        .ui("Perturbed-Attention Guidance", "pag")
        .ui_group("sampling"),
    opt!("steps", Integer, Model("defaults.steps"), VISUAL, WhatToMake, "GenerationRequest.steps")
        .limits(&["limits.hardMinSteps", "limits.hardMaxSteps", "limits.steps", "sampling::max_requested_steps"])
        .ui("Steps", "number")
        .ui_group("sampling")
        .compat(NUMBER_INPUT),
    opt!("guidanceScale", Number, Model("defaults.guidanceScale"), Any(&[All(&[IMAGE, ModelNotFalse("image.supportsGuidance")]), All(&[VIDEO, ModelNotFalse("video.supportsGuidance")]), INTERLEAVE]), WhatToMake, "GenerationRequest.guidance / InterleaveParams.cfg_scale")
        .limits(&["sampling::resolve_guidance", "ltx25_generation_options"])
        .ui("Guidance", "number")
        .ui_group("sampling")
        .ui_bounds(None, None, Some("any"))
        .compat(NUMBER_INPUT),
    opt!("guidanceMethod", Text, Provider("generator default guidance method"), Feature("supported_guidance_methods"), WhatToMake, "GenerationRequest.guidance_method")
        .limits(&["generator.supported_guidance_methods"])
        .ui("Guidance method", "select")
        .ui_group("sampling")
        .compat("Empty/default use native method; CFG is the studio default."),
    opt!("cfgZeroStar", Bool, Literal("false"), Feature("cfg_zero_star"), WhatToMake, "GenerationRequest.features.cfg_zero_star")
        .ui("CFG-Zero* guidance", "checkbox")
        .ui_group("sampling")
        .ui_tooltip("Scale the unconditional prediction by its optimal projection onto the conditional prediction (CFG-Zero*, Fan et al. 2025) before applying guidance.")
        .compat("Omitted when false so schemaVersion: 1 and default payloads stay unchanged. Requires exported cfg_zero_star support."),
    opt!("numInferenceSteps", Integer, Literal("50"), INTERLEAVE, WhatToMake, "InterleaveParams.steps")
        .limits(&["clamp 1..=100"])
        .ui("Steps", "number")
        .ui_group("document")
        .ui_bounds(Some("1"), Some("100"), Some("1"))
        .compat("Interleave accepts numeric strings; image completion also records its measured step count under this name."),
    opt!("enhancePrompt", Bool, Literal("false"), ENHANCER, WhatToMake, "GenerationRequest.enhance_prompt")
        .ui("Enhance prompt", "checkbox")
        .ui_group("model"),
    opt!("enhanceMaxTokens", Integer, Provider("prompt enhancer token budget"), ENHANCER, WhatToMake, "prompt-enhancement sampler max_new_tokens")
        .limits(&["1..=prompt_enhancement_max_tokens(model)"]).effects(&[effect("present", "require", "advanced.enhancePrompt")]),
    opt!("enhanceTemperature", Number, Provider("prompt enhancer sampling temperature"), ENHANCER, WhatToMake, "prompt-enhancement sampler temperature")
        .limits(&["0..=2 finite"]).effects(&[effect("present", "require", "advanced.enhancePrompt")]),
    opt!("transparentBackground", Bool, Literal("false"), Any(&[ModelField("supportsAlphaOutput"), Feature("supports_alpha_output")]), WhatToMake, "GenerationRequest.output_channels (RGBA)")
        .ui("Transparent background (RGBA)", "checkbox")
        .ui_group("finish")
        .ui_tooltip("Keep the model's alpha channel instead of compositing the render onto white, and save the result as an RGBA PNG — so cut-outs, logos and stickers keep real transparency through editing, layering and export. The model has no transparency mode: ASK for a transparent background in the prompt, and use this to keep it."),
    opt!("decoder", Text, Literal("\"native\""), Feature("decoders"), WhatToMake, "GenerationRequest decoder / terminal VAE")
        .limits(&["installed decoder components"])
        .effects(&[effect("nonNative", "clear", "advanced.usePid")])
        .ui("Decoder", "select")
        .ui_group("finish"),
    opt!("usePid", Bool, Literal("false"), PID, WhatToMake, "PiD terminal decode")
        .effects(&[effect("enabled", "selectNative", "advanced.decoder"),effect("enabled", "exclude", "image.hiresFix"),effect("enabled", "exclude", "image.upscale")])
        .ui("PiD decoder", "checkbox")
        .ui_group("finish")
        .ui_tooltip("Decode this generation through NVIDIA's PiD pixel-diffusion decoder instead of the model's VAE: it decodes and super-resolves in one pass to 2K or 4K (pick the tier at right — sharper detail, but slower and more memory). Non-commercial use only — PiD output is licensed for research/evaluation, unlike the rest of the pipeline. Off = the model's native VAE at the selected resolution.")
        .compat(LEGACY_FLAG),
    opt!("pidTarget", OneOf("2k | 4k"), Literal("\"4k\""), PID, WhatToMake, "PiD base-size cap")
        .ui("Output", "select")
        .ui_group("finish")
        .ui_tooltip("PiD super-resolves the base render 4×, so this sets the output size: 4K (~4096px, max detail) or 2K (~2048px, faster and less GPU memory). Both are super-resolved from the model's latent."),
    opt!("pidCheckpoint", Object("PiD checkpoint {repo,filename}"), Model("ui.pid.checkpointId"), PID, WhatToMake, "PiD student artifact")
        .limits(&["pid::safe_weight_filename"]),
    opt!("pidGemma", Text, Provider("PID_GEMMA_REPO"), PID, WhatToMake, "PiD Gemma text encoder"),
    opt!("ipAdapterScale", Number, Model("ui.referenceStrengthDefault"), IMAGE, WhatToMake, "IP-Adapter image conditioning scale")
        .limits(&["ui.variationStrength", "provider IP-Adapter clamp"]).compat(NUMBER_INPUT),
    opt!("controlnetConditioningScale", Number, Model("ui.identityStructure.default"), ModelField("ui.identityStructure"), WhatToMake, "InstantID ControlNet conditioning scale")
        .limits(&["ui.identityStructure.min", "ui.identityStructure.max"]).compat(NUMBER_INPUT),
    opt!("trueCfgScale", Number, Model("ui.variationStrength.default"), Any(&[ModelField("ui.variationStrength"), Family("sensenova-u1"), Family("qwen-image")]), WhatToMake, "GenerationRequest.true_cfg")
        .limits(&["ui.variationStrength.min", "ui.variationStrength.max"]).compat(NUMBER_INPUT),
    opt!("strength", Number, Model("ui.img2imgStrength.default"), Any(&[ModelField("ui.img2img"), Capability("edit_image"), DETAIL]), WhatToMake, "img2img / detail denoising strength")
        .limits(&["ui.img2imgStrength.min", "ui.img2imgStrength.max", "ordered_image_reference_strength_error"]).compat(NUMBER_INPUT),
    opt!("referenceStrength", Number, Model("ui.referenceStrengthDefault"), IMAGE, WhatToMake, "identity-init conditioning strength")
        .limits(&["ordered_image_reference_strength_error","flux3::validate_request"]).compat(NUMBER_INPUT),
    opt!("textStyleGain", Number, Literal("1"), ModelField("ui.textStyleGain"), WhatToMake, "GenerationRequest text style tap gain")
        .limits(&["clamp 0.25..=1.75"])
        .ui("Text style", "range")
        .ui_group("sampling")
        .ui_bounds(Some("0.25"), Some("1.75"), Some("0.05"))
        .compat(NUMBER_INPUT),
    opt!("viewAngle", Text, Absent, ModelField("ui.viewAngles"), WhatToMake, "character view conditioning").limits(&["ui.viewAngles"]),
    opt!("viewAngles", Strings, Absent, ModelField("ui.viewAngles"), WhatToMake, "character view selection / Supra2 unsupported-carrier refusal").limits(&["ui.viewAngles"]),
    opt!("poses", List("pose skeleton: keypoints, hands, face"), Absent, POSE, WhatToMake, "pose ControlNet conditioning")
        .limits(&["image_request::MAX_JOB_POSES","validators::validate_prompt_extras"]).ui("Poses", "poseEditor"),
    opt!("faceRestore", Bool, Literal("false"), POSE, WhatToMake, "character face restoration pass").compat(LEGACY_FLAG),
    opt!("controlMode", Text, Absent, CONTROL, WhatToMake, "ControlNet conditioning mode").limits(&["ui.controlModes"]),
    opt!("controlImage", Text, Absent, CONTROL, WhatToMake, "control conditioning project asset"),
    opt!("controlWeights", Object("overlayId plus resolved artifact identity"), Absent, CONTROL, WhatToMake, "trained ControlNet overlay"),
    opt!("controlScale", Number, Model("ui.controlScale.default"), CONTROL, WhatToMake, "ControlNet conditioning scale")
        .limits(&["ui.controlScale.min","ui.controlScale.max"])
        .ui("Control strength", "range")
        .ui_bounds(Some("0"), Some("2"), Some("0.05"))
        .compat(NUMBER_INPUT),
    opt!("cnScale", Number, Literal("0.7"), DETAIL, WhatToMake, "DetailRequest.cn_scale").limits(&["clamp 0.1..=1.5"]).compat(NUMBER_INPUT),
    opt!("tile", Integer, Literal("1024"), DETAIL, MachineBudget, "DetailRequest.tile").limits(&["clamp 512..=1536"]).compat(NUMBER_INPUT),
    opt!("overlap", Integer, Literal("128"), DETAIL, WhatToMake, "DetailRequest.overlap").limits(&["clamp 0..=512"]).compat(NUMBER_INPUT),
    opt!("prompt", Text, Provider("DETAIL_DEFAULT_PROMPT"), DETAIL, WhatToMake, "DetailRequest.prompt"),
    opt!("negativePrompt", Text, Provider("DETAIL_DEFAULT_NEGATIVE"), DETAIL, WhatToMake, "DetailRequest.negative"),
    opt!("tileControlNetRepo", Text, Provider("detail tile ControlNet repository"), DETAIL, WhatToMake, "detail ControlNet artifact"),
    opt!("ipAdapterRepo", Text, Provider("SDXL IP-Adapter repository"), Family("sdxl"), WhatToMake, "SDXL IP-Adapter snapshot"),
    opt!("idWeight", Number, Literal("1"), PULID, WhatToMake, "PuLID reference id_weight").limits(&["clamp 0..=3"]).compat(NUMBER_INPUT),
    // Continue accepting saved PuLID requests; both production providers use distilled guidance.
    opt!("timestepToStartCfg", Integer, Literal("4"), PULID, WhatToMake, "PuLID timestep_to_start_cfg")
        .limits(&["clamp 0..=20"]).compat(NUMBER_INPUT).ui("Identity start step", "hidden"),
    opt!("openPoseScale", Number, Literal("0.7"), POSE, WhatToMake, "OpenPose conditioning strength").limits(&["clamp 0..=2"]).compat(NUMBER_INPUT),
    opt!("angleSet", Bool, Literal("false"), ModelField("ui.viewAngles"), WhatToMake, "character turnaround batch").compat(LEGACY_FLAG),
    opt!("keypointCollectionId", Text, Inherit("active angle collection"), ModelField("ui.viewAngles"), WhatToMake, "Key Point Library selection"),
    opt!("systemMessage", Text, Provider("INTERLEAVE_SYSTEM_MESSAGE"), INTERLEAVE, WhatToMake, "InterleaveParams.system_message")
        .ui("System prompt", "textarea")
        .ui_group("document"),
    opt!("imageGuidanceScale", Number, Provider("mode-specific image conditioning default"), Any(&[INTERLEAVE, Family("sensenova-u1"), Family("qwen-image")]), WhatToMake, "InterleaveParams.img_cfg_scale / reference conditioning image CFG")
        .ui("Reference guidance", "range")
        .ui_group("document")
        .ui_bounds(Some("0.5"), Some("2.5"), Some("0.1"))
        .compat(NUMBER_INPUT),
    opt!("maxImages", Integer, Literal("6"), INTERLEAVE, WhatToMake, "InterleaveParams.max_images")
        .limits(&["clamp 1..=10"])
        .ui("Max images", "number")
        .ui_group("document")
        .ui_bounds(Some("1"), Some("10"), Some("1"))
        .compat(NUMBER_INPUT),
    opt!("maxNewTokens", Integer, Literal("2048"), INTERLEAVE, WhatToMake, "InterleaveParams.max_new_tokens")
        .limits(&["clamp 64..=8192"])
        .ui("Max new tokens", "number")
        .ui_group("document")
        .ui_bounds(Some("64"), Some("8192"), Some("1"))
        .compat(NUMBER_INPUT),
    opt!("thinkMode", Bool, Literal("false"), INTERLEAVE, WhatToMake, "InterleaveParams.think_mode")
        .ui("Think mode", "checkbox")
        .ui_group("document"),
    opt!("phases", List("steps, guidance, ordered LoRA indices/weights"), Absent, PHASES, WhatToMake, "multi-phase denoise plan")
        .limits(&["image_request phase plan"])
        .effects(&[effect("enabled", "override with phase step sum", "advanced.steps"), effect("enabled", "override with per-phase guidance", "advanced.guidanceScale"), effect("enabled", "exclude", "advanced.usePid"), effect("enabled", "exclude", "image.hiresFix"), effect("enabled", "exclude", "image.sourceAssetId"), effect("enabled", "exclude", "image.referenceAssetIds"), effect("enabled", "exclude", "advanced.poses")])
        .ui("Multi-phase denoise", "phaseEditor")
        .ui_group("sampling"),
    // SW-7276 (SW-F379): candle-gen routes EVERY candle model's attention through one shared
    // FlashAttention-2 dispatch behind a single per-job toggle, so the option is no longer an SDXL
    // fact. The catalog does not carry a per-family candle/MLX flag (the backend is chosen at job
    // routing), so it applies to every image and video model; MLX ignores it and the studios hide the
    // control there. No injected default (absent stays absent, so effective payloads and replay
    // identities are unchanged); the worker treats absent as on. MOSS-Image refuses it.
    opt!("flashAttn", Bool, Absent, All(&[VISUAL, Not(&MOSS)]), MachineBudget, "Shared candle FlashAttention-2 attention toggle (image and video)")
        .ui("Flash attention", "checkbox")
        .ui_group("model")
        .ui_tooltip("FlashAttention-2 for this model's attention on CUDA (candle) — faster and lower VRAM. Calls the kernel can't take (masked text encoders, f32 paths) stay on the standard path."),
    // SW-6132: per-job opt-in for the two lossy CUDA attention kernels (INT8 QK, Sol-Attn), never a
    // default. Offered only where the projected catalog entry advertises `lossyAttention` (derived
    // from inference's SHARED_ATTENTION_ROUTING); MLX refuses it.
    opt!("lossyAttention", Object("LossyAttentionOptIns {int8, sol}"), Absent, All(&[VISUAL, ModelField("lossyAttention")]), MachineBudget, "runtime_cuda::attention::LossyAttentionOptIns")
        .limits(&["lossy_attention::parse_wire_value", "model.lossyAttention", "admit_lossy_attention"])
        .ui("Lossy attention", "lossyAttention")
        .ui_group("model")
        .compat("Lossy and experimental; CUDA (candle) only. Absent is the exact path."),
    nested!("lossyAttention", "int8", Object("Int8AttentionConfig {pvPrecision, kCentering}"), Absent, ModelField("lossyAttention"), MachineBudget, "LossyAttentionOptIns.int8"),
    nested!("lossyAttention.int8", "pvPrecision", OneOf("value_dtype | int8"), Literal("\"value_dtype\""), ModelField("lossyAttention"), MachineBudget, "Int8AttentionConfig.pv"),
    nested!("lossyAttention.int8", "kCentering", OneOf("off | always | adaptive"), Literal("\"adaptive\""), ModelField("lossyAttention"), MachineBudget, "Int8AttentionConfig.k_centering"),
    nested!("lossyAttention", "sol", Object("SolConfig {topkRatio | tau, sinkBlocks, sinkQ, tail, queryChunkBlocks}"), Absent, ModelField("lossyAttention"), MachineBudget, "LossyAttentionOptIns.sol"),
    nested!("lossyAttention.sol", "topkRatio", Number, Absent, ModelField("lossyAttention"), MachineBudget, "SolConfig.selection TopK").limits(&["(0, 1]; exactly one of topkRatio and tau"]),
    nested!("lossyAttention.sol", "tau", Number, Absent, ModelField("lossyAttention"), MachineBudget, "SolConfig.selection Tau").limits(&["finite; exactly one of topkRatio and tau"]),
    nested!("lossyAttention.sol", "sinkBlocks", Numbers, Literal("[0, 0]"), ModelField("lossyAttention"), MachineBudget, "SolConfig.sink_blocks").limits(&["[start, end) u32 pair; end >= start; end <= i32::MAX"]),
    nested!("lossyAttention.sol", "sinkQ", Numbers, Literal("[0, 0]"), ModelField("lossyAttention"), MachineBudget, "SolConfig.sink_q").limits(&["[start, end) u32 pair; end >= start; end <= i32::MAX"]),
    nested!("lossyAttention.sol", "tail", Bool, Literal("true"), ModelField("lossyAttention"), MachineBudget, "SolConfig.tail"),
    nested!("lossyAttention.sol", "queryChunkBlocks", Integer, Literal("0"), ModelField("lossyAttention"), MachineBudget, "SolConfig.query_chunk_blocks").limits(&["u32; 0 runs one window"]),
    // SW-7444 (OPT-17): explicit user opt-in diffusion step caching (First-Block Cache / TeaCache)
    // for multi-step image and video DiTs. Off by default (absent); never auto-selected by admission
    // or memory strategy.
    opt!("stepCache", Object("StepCacheConfig {enabled, strategy, threshold, firstStepsToKeep, lastStepsToKeep, maxConsecutiveSkips}"), Absent, STEP_CACHE, WhatToMake, "GenerationRequest.step_cache")
        .aliases(&["step_cache"])
        .limits(&["step_cache::requested_step_cache"])
        .ui("Diffusion step caching", "stepCache")
        .ui_group("sampling")
        .ui_tooltip("Optional TeaCache / First-Block Cache acceleration for multi-step DiTs. Off by default; skips DiT block evaluations on low-change steps for faster renders with slight output differences.")
        .compat("Explicit user opt-in only; omitted when off. Never auto-selected by admission or memory strategy. Accepts step_cache and snake_case field aliases."),
    nested!("stepCache", "enabled", Bool, Absent, STEP_CACHE, WhatToMake, "StepCacheWire.enabled"),
    nested!("stepCache", "strategy", OneOf("first_block_cache | tea_cache"), Provider("StepCacheStrategy::FirstBlockCache"), STEP_CACHE, WhatToMake, "StepCacheConfig.strategy"),
    nested!("stepCache", "threshold", Number, Provider("0.0 (no-skip exact floor)"), STEP_CACHE, WhatToMake, "StepCacheConfig.threshold").limits(&["finite >= 0.0; 0.0 skips zero steps"]),
    nested!("stepCache", "firstStepsToKeep", Integer, Provider("DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP (1)"), STEP_CACHE, WhatToMake, "StepCacheConfig.first_steps_to_keep").aliases(&["first_steps_to_keep"]).limits(&["u32 >= 0"]),
    nested!("stepCache", "lastStepsToKeep", Integer, Provider("DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP (1)"), STEP_CACHE, WhatToMake, "StepCacheConfig.last_steps_to_keep").aliases(&["last_steps_to_keep"]).limits(&["u32 >= 0"]),
    nested!("stepCache", "maxConsecutiveSkips", Integer, Provider("DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS (2)"), STEP_CACHE, WhatToMake, "StepCacheConfig.max_consecutive_skips").aliases(&["max_consecutive_skips"]).limits(&["u32 >= 0"]),
    opt!("mlxQuantize", Integer, Model("mlx.quantize"), VISUAL, MachineBudget, "model load quantization bits").limits(&["download variants","declared memory routes"]).compat("JSON integer or numeric string. Explicit null blocks portable bound-tier fallback; absent selection is resolved after verified source binding."),
    opt!("mlxQuantizeExplicit", Bool, Literal("false"), VISUAL, MachineBudget, "user tier selection provenance"),
    opt!("convRot", Bool, Literal("false"), IMAGE, MachineBudget, "ConvRot load recipe").limits(&["declared memory routes"]),
    opt!("quantTier", Text, Provider("available checkpoint tiers"), VISUAL, MachineBudget, "artifact tier identity")
        .limits(&["download variants","declared memory routes"])
        .ui("Quant tier", "select")
        .ui_group("model"),
    opt!("quant", Text, Absent, IMAGE, MachineBudget, "legacy Krea tier selector").compat("Used after quantTier on the imported Krea route."),
    opt!("textEncoderModel", Text, Provider("bundled text encoder"), VISUAL, WhatToMake, "text encoder component selection")
        .limits(&["text_encoder_selection"])
        .ui("Text encoder model", "select")
        .ui_group("model"),
    opt!("modelPath", Text, Absent, VISUAL, Context, "confined local model bundle").limits(&["resolve_app_managed_model_dir"]).ui("Model bundle", "localArtifact"),
    // A shape with no engine input is still accounted for when a public boundary reads and
    // refuses it. Naming this explicitly prevents a future validator from silently accepting it.
    opt!("denoisingStrength", Number, Absent, Family("flux3"), WhatToMake, "flux3 reference-strength refusal").internal(),
    opt!("imageStrength", Number, Absent, Family("flux3"), WhatToMake, "flux3 reference-strength refusal").internal(),
    opt!("ip_adapter_scale", Number, Absent, Family("flux3"), WhatToMake, "flux3 reference-strength refusal").internal(),
    opt!("controlnetScale", Number, Absent, MOSS, WhatToMake, "MOSS unsupported control refusal").internal(),
    opt!("guidanceEta", Number, Absent, MOSS, WhatToMake, "MOSS unsupported guidance refusal").internal(),
    opt!("guidanceMomentum", Number, Absent, MOSS, WhatToMake, "MOSS unsupported guidance refusal").internal(),
    opt!("guidanceNormThreshold", Number, Absent, MOSS, WhatToMake, "MOSS unsupported guidance refusal").internal(),
    opt!("appearance", Object("AppearanceSelection"), Absent, VISUAL, WhatToMake, "compose camera, film, looks and lighting").ui("Appearance", "appearanceMenu").recorded(),
    opt!("appearancePrompt", Text, Absent, VISUAL, WhatToMake, "authored text before appearance composition").recorded(),
    opt!("appearanceNegativePrompt", Text, Absent, VISUAL, WhatToMake, "authored negative before appearance composition").recorded(),
    opt!("appearancePromptBatch", Strings, Absent, IMAGE, WhatToMake, "authored prompts before batch composition").ui("Prompt batch", "promptBatch").recorded(),
    opt!("styleId", Text, Absent, VISUAL, WhatToMake, "style catalog selection").recorded(),
    opt!("stylePrompt", Text, Absent, VISUAL, WhatToMake, "authored text before style composition").recorded(),
    opt!("structuredPrompt", Object("Ideogram structured caption recipe"), Absent, Family("ideogram"), WhatToMake, "runtime structured caption").ui("Structured prompt", "ideogramCaption"),
    opt!("ideogram46", Object("Ideogram46Extension"), Absent, Family("ideogram-4-6-dev"), WhatToMake, "Ideogram46Extension"),
    nested!("ideogram46", "snapback", Bool, Absent, Family("ideogram-4-6-dev"), WhatToMake, "Ideogram46Extension.snapback"),
    nested!("ideogram46", "mu", Number, Absent, Family("ideogram-4-6-dev"), WhatToMake, "Ideogram46Extension.mu"),
    nested!("ideogram46", "std", Number, Absent, Family("ideogram-4-6-dev"), WhatToMake, "Ideogram46Extension.std"),
    nested!("ideogram46", "alpha", Number, Absent, Family("ideogram-4-6-dev"), WhatToMake, "Ideogram46Extension.alpha"),
    opt!("flux3_layout", Object("Flux3Layout"), Absent, Family("flux3"), WhatToMake, "FLUX.3 soft layout guidance").limits(&["flux3::validate_request"]).ui("Layout", "layoutEditor"),
    opt!("flux3_reference_ids", Strings, Absent, Family("flux3"), WhatToMake, "FLUX.3 reference attachment ordering").limits(&["unique; one per ordered reference, at most 10"]),
    opt!("mossImage", Object("MossImageOptions"), Provider("MossImageOptions::default"), MOSS, WhatToMake, "GenerationRequest.moss_image").limits(&["MossImageResolved::resolve"]).ui("MOSS generation", "mossImage"),
    opt!("mossImageEdit", Object("EditOptions"), Provider("AuthoredEditOptions::resolve"), MOSS, WhatToMake, "MOSS edit input preparation").limits(&["moss_image::edit_options"]).ui("MOSS references", "mossImageEdit"),
    opt!("mossImageAdvanced", Object("EditAdvanced"), Absent, MOSS, WhatToMake, "MossImageAdvancedInputs").limits(&["moss_image_advanced::options"]).ui("MOSS edit tensors", "mossImageAdvanced"),
    opt!("promptBatch", Strings, Absent, IMAGE, WhatToMake, "ordered native prompt batch").limits(&["image.maxPromptBatchImages"]).ui("Prompt batch", "promptBatch"),
    // LTX-2.3's checkpoint table and LTX-2.5's backend-specific native routes are different declarations.
    opt!("motion", Text, Literal("\"slow push-in\""), VIDEO, WhatToMake, "motion preset in video recipe"),
    opt!("ltxPipeline", Text, Literal("\"auto\""), ModelField("resources.distilledCheckpoint"), WhatToMake, "legacy LTX pipeline selection")
        .ui("LTX pipeline", "select")
        .ui_group("sampling"),
    opt!("distilledVariant", Text, Literal("\"1.1\""), ModelField("resources.distilledCheckpoint"), WhatToMake, "legacy LTX distilled checkpoint")
        .ui("Distilled variant", "select")
        .ui_group("sampling"),
    opt!("precision", Text, Literal("\"fp8\""), ModelField("resources.distilledCheckpoint"), MachineBudget, "legacy LTX weight precision")
        .ui("Precision", "select")
        .ui_group("sampling"),
    opt!("quantization", Text, Literal("\"auto\""), VIDEO, MachineBudget, "video weight quantization")
        .ui("Quantization", "select")
        .ui_group("model"),
    opt!("transformerVariant", OneOf("distilled | dev"), Literal("\"distilled\""), LTX25, WhatToMake, "Ltx25TransformerVariant")
        .effects(&[effect("dev", "require", "advanced.useDistillLora")])
        .ui("Transformer", "select")
        .ui_group("sampling"),
    opt!("vaeDecoder", OneOf("conv | diffusion"), Literal("\"conv\""), LTX25, WhatToMake, "Ltx25GenerationOptions.use_diffusion_decoder")
        .ui("VAE decoder", "select")
        .ui_group("sampling"),
    opt!("autoDuration", Bool, Literal("false"), LTX25, WhatToMake, "Ltx25GenerationOptions.auto_duration")
        .effects(&[effect("enabled", "require", "advanced.autoDurationMinSeconds"),effect("enabled", "require", "advanced.autoDurationMaxSeconds")])
        .ui("Choose duration from the prompt", "checkbox")
        .ui_group("sampling"),
    opt!("autoDurationMinSeconds", Number, Absent, LTX25, WhatToMake, "VideoAutoDurationRange.min_seconds")
        .limits(&["positive finite, <= autoDurationMaxSeconds"])
        .ui("Auto duration minimum (seconds)", "number")
        .ui_group("sampling")
        .ui_bounds(Some("4"), Some("15"), Some("1")),
    opt!("autoDurationMaxSeconds", Number, Absent, LTX25, WhatToMake, "VideoAutoDurationRange.max_seconds")
        .limits(&["positive finite, >= autoDurationMinSeconds"])
        .ui("Auto duration maximum (seconds)", "number")
        .ui_group("sampling")
        .ui_bounds(Some("4"), Some("15"), Some("1")),
    opt!("temporalUpsampleRounds", Integer, Literal("0"), LTX25, WhatToMake, "Ltx25GenerationOptions.temporal_upsample_rounds")
        .limits(&["0..=LTX25_MAX_TEMPORAL_UPSAMPLE_ROUNDS"])
        .ui("Temporal upsampling", "select")
        .ui_group("sampling"),
    opt!("useDistillLora", Bool, Literal("true"), LTX, WhatToMake, "LTX distillation adapter"),
    opt!("distillStage1Strength", Number, Model("mlx.autoDistillLora.stage1Strength"), LTX, WhatToMake, "LTX distillation first-pass scale").limits(&["ltx25 dev fixes pass scales"]).compat(NUMBER_INPUT),
    opt!("distillStage2Strength", Number, Model("mlx.autoDistillLora.stage2Strength"), LTX, WhatToMake, "LTX distillation second-pass scale").limits(&["ltx25 dev fixes pass scales"]).compat(NUMBER_INPUT),
    opt!("useUncensoredEnhancer", Bool, Literal("false"), LTX, WhatToMake, "legacy LTX Gemma enhancer selection").effects(&[effect("true", "require", "advanced.enhancePrompt")]),
    opt!("noAudio", Bool, Literal("false"), LTX, WhatToMake, "VideoGenInput.video_mode=no_audio"),
    opt!("lightning", Bool, Model("video.supportsLightning"), ModelField("video.supportsLightning"), WhatToMake, "Wan Lightning 4-step recipe")
        .effects(&[effect("enabled","override","advanced.steps"),effect("enabled","override","advanced.guidanceScale")])
        .ui("Lightning (fast 4-step)", "checkbox")
        .ui_group("sampling"),
    opt!("videoCfgGuidanceScale", Number, Absent, LTX, WhatToMake, "legacy LTX adapter settings: video CFG")
        .ui("Video CFG", "number")
        .ui_group("sampling")
        .ui_bounds(Some("0"), Some("30"), Some("0.1"))
        .ui_placeholder("4.0"),
    opt!("videoStgGuidanceScale", Number, Absent, LTX, WhatToMake, "legacy LTX adapter settings: video STG")
        .ui("Video STG", "number")
        .ui_group("sampling")
        .ui_bounds(Some("0"), None, Some("0.1"))
        .ui_placeholder("0.0"),
    opt!("videoRescaleScale", Number, Absent, LTX, WhatToMake, "legacy LTX adapter settings: video guidance rescale")
        .ui("Video rescale", "number")
        .ui_group("sampling")
        .ui_bounds(Some("0"), Some("2"), Some("0.05"))
        .ui_placeholder("0.7"),
    opt!("videoConditioningStrength", Number, Literal("1"), CLIP, WhatToMake, "source VideoClip conditioning strength")
        .ui("Clip strength", "number")
        .ui_group("sampling")
        .ui_bounds(Some("0"), Some("1"), Some("0.05"))
        .ui_placeholder("1.0")
        .compat(NUMBER_INPUT),
    opt!("bridgeRightVideoConditioningStrength", Number, Literal("1"), Capability("video_bridge"), WhatToMake, "right VideoClip conditioning strength")
        .ui("Right clip strength", "number")
        .ui_group("sampling")
        .ui_bounds(Some("0"), Some("1"), Some("0.05"))
        .ui_placeholder("1.0")
        .compat(NUMBER_INPUT),
    opt!("imageConditioningStrength", Number, Literal("1"), LTX, WhatToMake, "first reference frame conditioning strength").compat(NUMBER_INPUT),
    opt!("lastFrameConditioningStrength", Number, Literal("1"), LTX, WhatToMake, "last reference frame conditioning strength").compat(NUMBER_INPUT),
    opt!("imageFrameIndex", Integer, Literal("0"), LTX, WhatToMake, "keyframe conditioning frame_idx").compat(NUMBER_INPUT),
    opt!("maskingStrength", Number, Literal("1"), Capability("replace_person"), WhatToMake, "mask conditioning strength").compat(NUMBER_INPUT),
    opt!("conditioningScale", Number, Literal("1"), VIDEO, WhatToMake, "video control scale").compat(NUMBER_INPUT),
    opt!("motionAnchorFrames", Integer, Provider("one third of output frames divided between boundaries"), CLIP, WhatToMake, "VACE retained boundary frames").limits(&["extend_anchor_frames: reserve five generated frames"]).compat(NUMBER_INPUT),
    opt!("trimOverlap", Bool, Literal("true"), All(&[H3, Capability("extend_clip")]), WhatToMake, "GuideClip.trim_overlap").limits(&["h3_composition::minimax_h3_continuation"]),
    opt!("h3Continuity", Object("MiniMax-H3 linked takes, scene protection and end anchors"), Absent, H3, WhatToMake, "GenerationRequest.extensions.h3.continuity and protection")
        .limits(&["h3_continuity::h3_continuity_options"])
        .ui("Linked H3 take", "object")
        .recorded(),
    opt!("ltxContinuity", Object("LTX-2.3 linked takes, appearance and end anchors"), Absent, LTX23, WhatToMake, "GenerationRequest.extensions.ltx.continuity")
        .limits(&["ltx_continuity::ltx_continuity_options"])
        .ui("Linked LTX take", "object")
        .recorded(),
    opt!("videoWindows", Object("Continuous video timing, denoising and window direction"), Absent, Any(&[H3, LTX23]), WhatToMake, "VideoWindowRequest")
        .limits(&["video_windows::video_windows_options"])
        .ui("Continuous video", "object")
        .recorded(),
    opt!("veda", Object("H3VedaSettings"), Absent, H3, WhatToMake, "GenerationRequest.h3_veda")
        .limits(&["h3_veda::requested_h3_veda"])
        .ui("Veda sparse attention", "h3Veda")
        .ui_group("sampling"),
    opt!("referenceImageShortEdge", Integer, Literal("2048"), H3, WhatToMake, "reference-image encoding short edge").limits(&["REFERENCE_IMAGE_SHORT_EDGE_MIN..=REFERENCE_IMAGE_SHORT_EDGE_MAX"]),
    opt!("referenceImageResizeMode", OneOf("match | max | diffusers"), Literal("\"match\""), H3, WhatToMake, "ReferenceImageResizeMode")
        .compat("New omission resolves to match; a historical attempt without a recorded mode replays as diffusers."),
    opt!("segment", Bool, Literal("true"), Operation("personTrack"), WhatToMake, "SAM2 person-track segmentation"),
    opt!("confidence", Number, Literal("0.25"), Any(&[Operation("personTrack"), Operation("personDetect")]), WhatToMake, "person detection/tracking confidence threshold").limits(&["clamp 0.01..=1"]).compat("JSON number or numeric string; whitespace-padded strings are invalid."),
    opt!("timelineAction", OneOf("extend | replace | bridge"), Absent, VIDEO, Context, "timeline operation"),
    opt!("timelineContext", Object("timeline, item and track identities"), Absent, VIDEO, Context, "timeline result placement"),
    // Server/job context and resource bindings. These records remain discoverable to upgrades
    // and receipt inspection but a validator must never treat their presence as user authority.
    context!("durationHint", Text, VIDEO, "catalog duration hint echo"),
    context!("selectedPersonTrack", Object("PersonTrack"), VIDEO, "selection snapshot"),
    context!("replacementModeLabel", Text, VIDEO, "replacement mode display label"),
    context!("imageReference", Object("local image identity and media path"), IMAGE, "reference diagnostics").recorded(),
    context!("recipePresetId", Text, VISUAL, "resolved preset provenance").recorded(),
    context!("recipePresetName", Text, VISUAL, "resolved preset display name"),
    context!("recipePresetPrompt", Text, VISUAL, "resolved preset text"),
    context!("presetMissingLoras", Strings, VISUAL, "preset resolution diagnostics").recorded(),
    context!("mossOrdinarySettings", Object("ordinary studio settings"), MOSS, "restore inactive ordinary controls").recorded(),
    context!("mossImageExecutionReport", Object("MossImageExecutionReport"), MOSS, "MOSS provider receipt").aliases(&["moss_image_execution_report"]),
    context!("mossImageEditExecutionReport", Object("MossImageEditExecutionReport"), MOSS, "MOSS edit receipt").aliases(&["moss_image_edit_execution_report"]),
    context!("nagExecutionReport", Object("NagExecutionReport"), VISUAL,"NAG provider execution receipt").aliases(&["nag_execution_report"]),
    context!("pagExecutionReport", Object("PagExecutionReport"), IMAGE, "PAG provider execution receipt").aliases(&["pag_execution_report"]),
    // SW-7444: worker-owned diffusion step-cache telemetry receipt (`rawAdapterSettings.stepCacheExecutionReport`).
    context!("stepCacheExecutionReport", Object("StepCacheTelemetry"), VISUAL, "GenerationReport.step_cache execution receipt").aliases(&["step_cache_execution_report"]),
    // SW-6132: the worker-owned lossy attention receipt (`rawAdapterSettings.attentionExecution`); a replay drops it.
    context!("attentionExecution", Object("lossy attention execution receipt"), VISUAL, "worker attention path receipt"),
    context!("mossImageSampleIndex", Integer, MOSS, "native batch output ordinal"),
    context!("characterName", Text, IMAGE, "character job snapshot").recorded(),
    context!("characterType", Text, IMAGE, "character job snapshot").recorded(),
    context!("approvedReferenceIds", Strings, IMAGE, "character reference snapshot").recorded(),
    context!("look", Object("character look"), IMAGE, "character job snapshot").recorded(),
    context!("filmHarness", Object("film identity and shot attempt"), VISUAL, "film compilation provenance").recorded(),
    context!("modelRepo", Text, Always, "artifact source attribution").aliases(&["repo"]),
    context!("realModelInference", Bool, Always, "execution receipt"),
    context!("checkpointWeightFacts", Object("checkpoint weight identity"), Always, "weight provenance"),
    context!("memoryStrategy", Object("memory strategy"), Always, "memory execution receipt"),
    context!("memoryEvidenceRevision", Text, Always, "memory evidence provenance"),
    context!("promptEnhancement", Object("prompt enhancement receipt"), IMAGE, "worker-owned enhancement facts"),
    context!("upscale", Object("upscale receipt"), IMAGE, "regeneration strips completed upscale settings"),
    context!("hiresFix", Object("hires fix receipt"), IMAGE, "regeneration strips completed second pass"),
    context!("__portableAuxPaths", Object("worker-bound auxiliary paths"), Always, "portable auxiliary artifact leases"),
    context!("__portableBoundTier", Text, Always, "worker-bound tier identity"),
    context!("__portableFrozenSources", Bool, Always, "worker frozen-source guard"),
    context!("__portableGemmaFiles", List("PortableSourceFile"), Always, "worker-bound Gemma conversion inputs"),
];
