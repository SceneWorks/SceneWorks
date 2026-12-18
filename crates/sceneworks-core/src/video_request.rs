//! The video-generation job request (epic 3018, sc-3033).
//!
//! Parses a job `payload` into a typed request so the native MLX/candle Rust
//! worker reads the same payload the UI already sends (the parse was ported from
//! the retired Python worker's `video_request_from_job`). The
//! `advanced` and `model_manifest_entry` maps pass through verbatim (they carry
//! per-model knobs like steps/guidanceScale/imageConditioningStrength and the
//! resolved manifest entry), so adding a model needs no DTO change.
//!
//! The advanced-mode asset ids (`last_frame` / `source_clip` / `bridge_right_clip`
//! / `person_track`) are parsed and carried so the asset fact + routing layer see
//! them. The MLX video path now consumes them for the cutover modes: `first_last_frame`
//! (two keyframes, sc-3520) and `replace_person` (the `source_clip` + `person_track` +
//! character refs → native Wan-VACE, sc-3521), plus `extend_clip` / `video_bridge` on LTX and Wan
//! TI2V-5B (sc-3522 / sc-3357). Unsupported modes are refused and remain queued. The native-worker
//! routing decision is sc-3036.

use sceneworks_options::video_request::{
    DEFAULT_DIMENSION_MULTIPLE, DEFAULT_HEIGHT, DEFAULT_WIDTH, MAX_DIMENSION, MIN_DIMENSION,
};
use serde_json::Value;

pub use crate::h3_veda::{
    requested_h3_veda, requested_h3_veda_wire, H3VedaBudget, H3VedaSettings, H3VedaWire,
};

use crate::contracts::JsonObject;
use crate::portable_aux_bindings::PortableAuxBindings;
use crate::resolved_options::{BindingError, BindingInput, Bound, Origin};
// Compatibility exports preserve established callers while canonical image/neutral
// request code imports its own owner. No image implementation remains in this module.
pub use crate::image_limits::{
    image_dimension_envelope, image_dimension_error, image_max_reference_assets,
    image_reference_limit_error, image_sampling_knob_error, ImageDimensionEnvelope,
};
pub use crate::limits::{
    allowed_steps, hard_max_steps, hard_min_steps, requested_steps, steps_limit_error,
};
// The memory-ladder rung vocabulary (sc-18814). `sceneworks-core` already owns this enum — the
// worker's `memory_strategy` bridges it to gen-core's `MemoryStrategy` — so the video gate can
// return a selected rung without this crate gaining a gen-core dependency it deliberately does
// not have.
use crate::memory_calibration::StrategyRung;
use crate::payload_util::{
    array_or_empty, clamped_u32, nonempty_string_or, object_or_empty, optional_i64, optional_id,
    string_list,
};

// These are effective controls, lowered once after the portable validator resolves the
// request. None of the reads below supplies a fallback or interprets an authored spelling.
// A missing provider/model default stays absent for the native route to resolve from its
// typed model facts. `Bound` retains whether the value was authored or resolved.
macro_rules! video_option_fields {
    ($($field:ident: $ty:ty => $read:ident($key:literal),)+) => {
        #[derive(Debug, Clone, PartialEq, Default)]
        pub struct VideoOptions {
            $(pub $field: Option<Bound<$ty>>,)+
        }

        impl VideoOptions {
            pub fn bind(input: &BindingInput<'_>) -> Result<Self, BindingError> {
                Ok(Self {
                    $($field: input.$read("advanced", $key)?,)+
                })
            }
        }
    };
}

video_option_fields! {
    steps: i64 => integer("steps"),
    guidance_scale: f64 => number("guidanceScale"),
    scheduler_shift: f64 => number("schedulerShift"),
    sampler: String => text("sampler"),
    scheduler: String => text("scheduler"),
    mlx_quantize: Option<i64> => nullable_integer("mlxQuantize"),
    text_encoder_model: String => text("textEncoderModel"),
    motion: String => text("motion"),
    ltx_pipeline: String => text("ltxPipeline"),
    distilled_variant: String => text("distilledVariant"),
    precision: String => text("precision"),
    quantization: String => text("quantization"),
    transformer_variant: String => text("transformerVariant"),
    vae_decoder: String => text("vaeDecoder"),
    auto_duration: bool => boolean("autoDuration"),
    auto_duration_min_seconds: f64 => number("autoDurationMinSeconds"),
    auto_duration_max_seconds: f64 => number("autoDurationMaxSeconds"),
    temporal_upsample_rounds: i64 => integer("temporalUpsampleRounds"),
    use_distill_lora: bool => boolean("useDistillLora"),
    distill_stage1_strength: f64 => number("distillStage1Strength"),
    distill_stage2_strength: f64 => number("distillStage2Strength"),
    use_uncensored_enhancer: bool => boolean("useUncensoredEnhancer"),
    no_audio: bool => boolean("noAudio"),
    // SW-7276: shared candle FlashAttention-2 toggle; the worker reads the payload at dispatch.
    flash_attn: bool => boolean("flashAttn"),
    // SW-6132: per-job lossy CUDA attention opt-in (INT8 / Sol-Attn); the worker sets it per job.
    lossy_attention: sceneworks_options::lossy_attention::LossyAttentionWire => structured("lossyAttention"),
    // SW-7444: explicit user opt-in diffusion step caching (First-Block Cache / TeaCache).
    step_cache: sceneworks_options::step_cache::StepCacheWire => structured("stepCache"),
    lightning: bool => boolean("lightning"),
    video_cfg_guidance_scale: f64 => number("videoCfgGuidanceScale"),
    video_stg_guidance_scale: f64 => number("videoStgGuidanceScale"),
    video_rescale_scale: f64 => number("videoRescaleScale"),
    video_conditioning_strength: f64 => number("videoConditioningStrength"),
    bridge_right_video_conditioning_strength: f64 => number("bridgeRightVideoConditioningStrength"),
    image_conditioning_strength: f64 => number("imageConditioningStrength"),
    last_frame_conditioning_strength: f64 => number("lastFrameConditioningStrength"),
    image_frame_index: i64 => integer("imageFrameIndex"),
    masking_strength: f64 => number("maskingStrength"),
    conditioning_scale: f64 => number("conditioningScale"),
    motion_anchor_frames: i64 => integer("motionAnchorFrames"),
    // SW-6060: whether an H3 continuation trims its guided overlap from the output.
    trim_overlap: bool => boolean("trimOverlap"),
    h3_continuity: JsonObject => structured("h3Continuity"),
    ltx_continuity: JsonObject => structured("ltxContinuity"),
    video_windows: JsonObject => structured("videoWindows"),
    veda: H3VedaWire => structured("veda"),
    reference_image_short_edge: i64 => integer("referenceImageShortEdge"),
    reference_image_resize_mode: String => text("referenceImageResizeMode"),
    conditioning_fps: i64 => integer("conditioningFps"),
    num_frames: i64 => integer("numFrames"),
    motion_bucket_id: i64 => integer("motionBucketId"),
    noise_aug_strength: f64 => number("noiseAugStrength"),
    decode_chunk_size: i64 => integer("decodeChunkSize"),
    enhance_prompt: bool => boolean("enhancePrompt"),
    enhance_max_tokens: i64 => integer("enhanceMaxTokens"),
    enhance_temperature: f64 => number("enhanceTemperature"),
    timeline_action: String => text("timelineAction"),
    timeline_context: JsonObject => structured("timelineContext"),
}

impl VideoOptions {
    pub fn ltx25_vae_decoder(&self) -> Result<&str, String> {
        let decoder = self
            .vae_decoder
            .as_ref()
            .map(|bound| bound.value.as_str())
            .unwrap_or(LTX25_VAE_DECODER_CONV);
        match decoder {
            LTX25_VAE_DECODER_CONV | LTX25_VAE_DECODER_DIFFUSION => Ok(decoder),
            _ => {
                Err("advanced.vaeDecoder must be \"conv\" or \"diffusion\" when present".to_owned())
            }
        }
    }

    pub fn temporal_upsample_rounds(&self) -> Result<u32, String> {
        let rounds = self
            .temporal_upsample_rounds
            .as_ref()
            .map(|bound| bound.value)
            .unwrap_or(0);
        u32::try_from(rounds)
            .ok()
            .filter(|rounds| *rounds <= LTX25_MAX_TEMPORAL_UPSAMPLE_ROUNDS)
            .ok_or_else(|| format!("advanced.temporalUpsampleRounds must be from 0 to {LTX25_MAX_TEMPORAL_UPSAMPLE_ROUNDS}, got {rounds}"))
    }

    pub fn auto_duration_range(&self) -> Result<Option<VideoAutoDurationRange>, String> {
        if !self.auto_duration.as_ref().is_some_and(|bound| bound.value) {
            return Ok(None);
        }
        let number = |key: &str, bound: &Option<Bound<f64>>| {
            bound
                .as_ref()
                .map(|bound| bound.value as f32)
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    format!("advanced.{key} must be a finite number when auto-duration is enabled")
                })
        };
        let min_seconds = number("autoDurationMinSeconds", &self.auto_duration_min_seconds)?;
        let max_seconds = number("autoDurationMaxSeconds", &self.auto_duration_max_seconds)?;
        if min_seconds <= 0.0 || max_seconds <= 0.0 {
            return Err("advanced auto-duration min/max seconds must both be positive".to_owned());
        }
        if min_seconds > max_seconds {
            return Err(format!("advanced.autoDurationMinSeconds {min_seconds} exceeds advanced.autoDurationMaxSeconds {max_seconds}"));
        }
        Ok(Some(VideoAutoDurationRange {
            min_seconds,
            max_seconds,
        }))
    }

    pub fn requested_reference_image_short_edge(&self) -> Result<Option<u32>, String> {
        let Some(edge) = self.reference_image_short_edge.as_ref() else {
            return Ok(None);
        };
        if !matches!(edge.origin, Origin::Authored { .. }) {
            return Ok(None);
        }
        u32::try_from(edge.value)
            .ok()
            .filter(|edge| (REFERENCE_IMAGE_SHORT_EDGE_MIN..=REFERENCE_IMAGE_SHORT_EDGE_MAX).contains(edge))
            .map(Some)
            .ok_or_else(|| format!("advanced.referenceImageShortEdge must be from {REFERENCE_IMAGE_SHORT_EDGE_MIN} to {REFERENCE_IMAGE_SHORT_EDGE_MAX}, got {}", edge.value))
    }

    pub fn reference_image_resize_mode(&self) -> Result<ReferenceImageResizeMode, String> {
        match self.reference_image_resize_mode.as_ref().map(|bound| bound.value.as_str()) {
            None | Some("match") => Ok(ReferenceImageResizeMode::Match),
            Some("max") => Ok(ReferenceImageResizeMode::Max),
            Some("diffusers") => Ok(ReferenceImageResizeMode::Diffusers),
            Some(_) => Err("advanced.referenceImageResizeMode must be one of \"match\", \"max\" or \"diffusers\"".to_owned()),
        }
    }

    pub fn h3_veda_settings(
        &self,
        model: &str,
        effective_steps: u32,
    ) -> Result<Option<H3VedaSettings>, String> {
        requested_h3_veda_wire(
            model,
            self.veda.as_ref().map(|bound| &bound.value),
            effective_steps,
        )
    }

    /// Resolve and validate `advanced.stepCache` into `Option<gen_core::StepCacheConfig>`
    /// (SW-7444 / OPT-17). Default is `Ok(None)`; never auto-enabled.
    pub fn resolved_step_cache(
        &self,
        model: &str,
        entry: &JsonObject,
    ) -> Result<Option<gen_core::StepCacheConfig>, String> {
        let Some(bound) = self.step_cache.as_ref() else {
            return Ok(None);
        };
        let Some(config) = crate::step_cache::to_gen_core_config(&bound.value)? else {
            return Ok(None);
        };
        let lightning = self.lightning.as_ref().map(|b| b.value);
        let transformer_variant = self.transformer_variant.as_ref().map(|b| b.value.as_str());
        let ltx_pipeline = self.ltx_pipeline.as_ref().map(|b| b.value.as_str());
        let sampler = self.sampler.as_ref().map(|b| b.value.as_str());
        sceneworks_options::step_cache::validate_step_cache_route(
            model,
            lightning,
            transformer_variant,
            ltx_pipeline,
            sampler,
            entry,
        )
        .map_err(|err| err.detail)?;
        Ok(Some(config))
    }
}

/// Every wire mode the video enqueue API admits. Model/backend eligibility is
/// checked separately; MCP reachability compares its emitted modes to this contract.
pub use sceneworks_options::video_request::VIDEO_JOB_MODES;

/// Defaults matching the Python `video_request_from_job` (`.get(key, default)`).
const DEFAULT_MODE: &str = "image_to_video";
const DEFAULT_MODEL: &str = "ltx_2_3";
const DEFAULT_QUALITY: &str = "balanced";
const DEFAULT_REPLACEMENT_MODE: &str = "face_only";

/// SCAIL-2's source-position table has six character slots: the primary reference plus up to
/// five ordered extra references. This is deliberately narrower than the general video-reference
/// payload ceiling; callers must reject rather than silently discard a seventh character.
pub use sceneworks_options::video_request::MAX_SCAIL2_REFERENCE_CHARACTERS;

/// LTX-2.5's user-selectable decoder names on the Video Studio wire contract.
pub use sceneworks_options::video_request::{
    effective_reference_image_resize_mode, effective_reference_image_short_edge,
    payload_is_minimax_h3, replay_reference_image_resize_mode_default, requested_auto_duration,
    requested_ltx25_vae_decoder, requested_reference_image_resize_mode,
    requested_reference_image_short_edge, requested_temporal_upsample_rounds,
    stamp_claimed_reference_image_resize_mode, stamp_reference_image_resize_mode,
    stamp_replayed_reference_image_resize_mode, ReferenceImageResizeMode, VideoAutoDurationRange,
    LTX25_MAX_TEMPORAL_UPSAMPLE_ROUNDS, LTX25_VAE_DECODER_CONV, LTX25_VAE_DECODER_DIFFUSION,
    REFERENCE_IMAGE_RESIZE_MODE_DEFAULT, REFERENCE_IMAGE_RESIZE_MODE_KEY,
    REFERENCE_IMAGE_RESIZE_MODE_LEGACY, REFERENCE_IMAGE_SHORT_EDGE_DEFAULT,
    REFERENCE_IMAGE_SHORT_EDGE_MAX, REFERENCE_IMAGE_SHORT_EDGE_MIN,
};

/// A saved RefMod selected on a video request (SW-6056).
pub use sceneworks_options::ref_mods::RefModSelection;
/// Portable IC-LoRA marker shared by routing and the native video request parser.
pub use sceneworks_options::video_eligibility::{
    lora_looks_like_ltx_ic_lora, loras_contain_ltx_ic_lora,
};

pub use crate::refmod::ref_mod_ids_payload_error;

/// A typed video-generation request, parsed from a job payload. One job produces a
/// single video asset (unlike images, which batch `count`).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoRequest {
    pub project_id: String,
    pub mode: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub model: String,
    /// Clip length in seconds, clamped to 1.0..=30.0 (Python `safe_float`).
    ///
    /// That blanket 30 is a payload-sanity bound, NOT the model's limit: each video model
    /// declares its own `limits.hardMaxDuration` (4–15 s), enforced as a *rejection* by
    /// [`duration_limit_error`] at the API and worker gates rather than clamped here — see
    /// that function for why this parse is the wrong home for it (sc-12297).
    pub duration: f32,
    /// Whether the job payload named `duration`. LTX-2.5's duration predictor is opt-in and an
    /// explicit duration always wins, including for legacy/replayed jobs that bypass the API's
    /// enqueue-time normalization.
    ///
    /// "Named" means exactly what [`resolve_duration`] means by it — the predicate reads through
    /// the same parse, so a numeric **string** (`"7.5"`) counts and a value core cannot read
    /// (`null`, garbage, non-finite) does not. Anything looser desynchronizes the flag from
    /// [`Self::duration`]: the field would say the caller chose a length while the resolver had
    /// silently fallen back to the model default.
    pub duration_was_explicit: bool,
    /// Frames per second, clamped to 1..=60 (Python `safe_int`).
    ///
    /// An **omitted** fps resolves to the model's declared `defaults.fps` rather than the blanket
    /// 25 — see [`resolve_fps`]. That blanket is out of menu for 7 of the 10 shipped video models,
    /// so it silently rendered them off-spec (mochi at 25 instead of 30 plays a 30 fps prior 20%
    /// slow) and would make [`fps_limit_error`] reject requests that name no fps at all.
    ///
    /// A value the caller *did* name is clamped here but never rewritten onto the model's menu:
    /// `limits.fps` is enforced as a *rejection* by [`fps_limit_error`] at the API and worker
    /// gates, because fps multiplies into `frames = duration × fps` and snapping it would silently
    /// change the clip length asked for (sc-12347).
    pub fps: u32,
    /// Output dimensions: clamped to 256..=1920, floored to the model's dimension
    /// granularity — `model_manifest_entry.limits.requiresDimensionsMultipleOf`, default
    /// 32 (Python `normalized_dimensions`) — then fitted into the model's area cap,
    /// `limits.maxPixels`, if it declares one (no cap when absent). Defaults 768x512.
    ///
    /// Each video model declares the stride its engine actually needs, so the advertised
    /// buckets survive the floor: 16 for mochi (sc-11993) and for bernini / the Wan A14B
    /// trio, 64 for ltx and svd. Several engines additionally cap **area** — 921,600 px for the
    /// 14B family (bernini / the Wan A14B trio / scail2) and 901,120 px for the TI2V-5B, each
    /// its own upstream budget (sc-12308). `maxPixels` is what keeps a raw over-cap request
    /// (retry / MCP / preset replay, none of which pass through the UI dropdown) from reaching
    /// them (sc-12294).
    pub width: u32,
    pub height: u32,
    pub quality: String,
    /// Base seed; `None` means derive deterministically from the prompt at run time.
    pub seed: Option<i64>,
    /// LoRA specs, passed through verbatim (shape resolved per family).
    pub loras: Vec<Value>,
    pub character_id: Option<String>,
    pub character_look_id: Option<String>,
    /// Image→video conditioning source (consumed by the MLX I2V path).
    pub source_asset_id: Option<String>,
    /// How the starting image is fitted to the output `width`×`height` before
    /// conditioning — one of crop/pad/outpaint/stretch, default crop (sc-6139).
    /// Mirrors `ImageRequest::fit_mode`; the I2V / first-last resolve paths pass it
    /// to the same `fit_engine_image` helper the image-edit lane uses so a square
    /// source no longer silently stretches into an off-aspect output.
    pub fit_mode: String,
    // --- Advanced-mode fields parsed and carried into the native MLX/candle dispatch paths. ---
    pub person_track_id: Option<String>,
    pub replacement_mode: String,
    pub last_frame_asset_id: Option<String>,
    pub source_clip_asset_id: Option<String>,
    /// Multiple source clips for Bernini's multi-source-video edit mode
    /// (`multi_video_to_video` / mv2v, sc-5425). `generate_bernini` pushes one
    /// `Conditioning::VideoClip` per clip; the single-clip modes use
    /// `source_clip_asset_id` instead.
    pub source_clip_asset_ids: Vec<String>,
    pub bridge_right_clip_asset_id: Option<String>,
    /// Subject reference images for Bernini's reference-driven video modes
    /// (`reference_to_video` / `reference_video_to_video` / `ads2v`, sc-4703 /
    /// sc-5425). Consumed by the MLX `generate_bernini` path as the planner's
    /// `MultiReference` conditioning.
    pub reference_asset_ids: Vec<String>,
    /// The reference *video* slot for Bernini's `ads2v` mode (sc-5425): a second
    /// source video distinct from `source_clip_asset_id`. `generate_bernini` pushes
    /// it as a second `Conditioning::VideoClip` after the source clip.
    pub reference_clip_asset_id: Option<String>,
    /// Reference **audio** clips for a multi-modal reference video mode (sc-17160,
    /// MiniMax-H3 Ref2VA). The audio sibling of [`Self::reference_asset_ids`] (still
    /// images) and [`Self::reference_clip_asset_id`] (a moving reference): the worker
    /// resolves each id through the project-scoped asset guard, decodes the clip, and
    /// pushes one `Conditioning::ReferenceAudio` per entry.
    ///
    /// Inert for every video model shipped before this field existed: the per-model cap
    /// [`reference_caps`] resolves defaults to **0** audio references, so a payload that
    /// carries any is refused at enqueue unless the model declares
    /// `limits.maxReferenceAudioAssets`.
    pub reference_audio_asset_ids: Vec<String>,
    /// Saved MiniMax-H3 RefMods (SW-6056), in request order: catalog id, strength, per-RefMod
    /// composition options and, once the API resolved it, the pinned `artifactSha256` (SW-6059).
    /// The API resolved every id against the job's project library and the global one (SW-6058)
    /// and pinned the verified digest; the worker loads exactly the pinned file and never reads the
    /// catalog. Admitted only by a model declaring `limits.maxRefMods`.
    pub ref_mod_ids: Vec<RefModSelection>,
    /// Why `refModIds` could not be read whole ([`ref_mod_ids_payload_error`]), when it could not:
    /// the worker funnel refuses such a request rather than render without the unreadable RefMods.
    pub ref_mod_ids_error: Option<String>,
    /// The request-level RefMod composition as authored (`refModComposition`, SW-6059), typed by
    /// [`crate::refmod::compose::request_composition`]. `None` is the identity composition.
    pub ref_mod_composition: Option<JsonObject>,
    /// Bound only by the worker after the source guard verifies its private dispatch clone.
    pub portable_aux: PortableAuxBindings,
    /// Effective advanced controls from the shared static resolver. The legacy parser leaves
    /// this absent; execution must construct the request with `from_resolved`.
    pub options: Option<VideoOptions>,
    /// Per-model advanced knobs (steps, guidanceScale, imageConditioningStrength,
    /// timelineContext, …), passed through.
    pub advanced: JsonObject,
    /// The resolved builtin+user model manifest entry (repo/quant/limits/…).
    pub model_manifest_entry: JsonObject,
}

impl VideoRequest {
    pub fn from_resolved(
        authored: &JsonObject,
        effective: &JsonObject,
    ) -> Result<Self, BindingError> {
        let mut request = Self::from_payload(effective);
        request.options = Some(VideoOptions::bind(&BindingInput::new(authored, effective))?);
        request.advanced = object_or_empty(authored, "advanced");
        request.duration_was_explicit = parse_safe_float(authored.get("duration")).is_some();
        if crate::source_precision::SourcePrecision::for_entry(&request.model_manifest_entry)
            .is_none()
        {
            request.bind_admitted_tier(authored, effective);
        }
        Ok(request)
    }

    /// Bind the tier admission and the portable binding select (SW-7185) into
    /// `advanced.mlxQuantize` as its canonical bit count (q4 → 4, q8 → 8, bf16 → 0), so every video
    /// loader, whatever its own bit thresholds, loads the tier the job was admitted with. The
    /// selection is the shared one ([`RouteOptionFacts::requested_runtime_variant`]): the authored
    /// top-level `variant`, then `advanced.quantTier`, then the `advanced.mlxQuantize` bit count (`5..=8` is q8, `>= 9` bf16). A tier with no bit count, or no
    /// selection at all, leaves the options as bound: an absent value still falls back to the
    /// verified binding's frozen tier.
    ///
    /// [`RouteOptionFacts::requested_runtime_variant`]: crate::resolved_options::RouteOptionFacts::requested_runtime_variant
    fn bind_admitted_tier(&mut self, authored: &JsonObject, effective: &JsonObject) {
        use crate::resolved_options::RouteOptionFacts;
        let facts = RouteOptionFacts::from_payload_syntax(effective);
        let variant = optional_id(authored, "variant");
        let Some(bits) = facts
            .requested_runtime_variant(variant.as_deref())
            .and_then(|tier| match tier.as_str() {
                "q4" => Some(4),
                "q8" => Some(8),
                "bf16" => Some(0),
                _ => None,
            })
        else {
            return;
        };
        let options = self
            .options
            .as_mut()
            .expect("video options are bound before the tier");
        let origin = if variant.is_some() {
            Origin::Authored {
                spelling: "variant",
            }
        } else if facts.named_quant_tier().is_some() {
            Origin::Authored {
                spelling: "quantTier",
            }
        } else {
            match &options.mlx_quantize {
                Some(bound) => bound.origin,
                None => return,
            }
        };
        options.mlx_quantize = Some(Bound {
            value: Some(bits),
            origin,
        });
    }

    pub fn options(&self) -> &VideoOptions {
        self.options
            .as_ref()
            .expect("video execution requires resolved advanced options")
    }

    /// Explicit quantization bits (or the verified portable binding's frozen tier), before
    /// model-specific defaults or tier validation.
    pub fn quant_bits(&self) -> Option<i64> {
        crate::payload_util::request_quant_bits(&self.advanced)
    }

    /// Execution tier selection from effective controls and the worker's verified source guard.
    pub fn resolved_quant_bits(&self) -> Option<i64> {
        if crate::source_precision::SourcePrecision::for_entry(&self.model_manifest_entry).is_some()
        {
            return None;
        }
        crate::payload_util::request_quant_bits_typed(
            self.options().mlx_quantize.as_ref(),
            self.portable_aux.bound_tier(),
        )
    }

    /// Parse a job payload (the `payload` object of a `JobSnapshot`). Infallible:
    /// missing fields fall back to the Python defaults and `project_id` may be empty
    /// — the caller validates it is present (the worker rejects an empty project id).
    pub fn from_payload(payload: &JsonObject) -> Self {
        let model_manifest_entry = object_or_empty(payload, "modelManifestEntry");
        let (width, height) = normalized_dimensions(
            payload.get("width"),
            payload.get("height"),
            &model_manifest_entry,
        );
        Self {
            project_id: nonempty_string_or(payload, "projectId", ""),
            mode: payload_video_mode(payload),
            prompt: nonempty_string_or(payload, "prompt", ""),
            negative_prompt: nonempty_string_or(payload, "negativePrompt", ""),
            model: payload_model_id(payload),
            duration: resolve_duration(payload.get("duration"), &model_manifest_entry),
            duration_was_explicit: parse_safe_float(payload.get("duration")).is_some(),
            fps: resolve_fps(payload.get("fps"), &model_manifest_entry),
            width,
            height,
            quality: nonempty_string_or(payload, "quality", DEFAULT_QUALITY),
            seed: optional_i64(payload, "seed"),
            loras: array_or_empty(payload, "loras"),
            character_id: optional_id(payload, "characterId"),
            character_look_id: optional_id(payload, "characterLookId"),
            source_asset_id: optional_id(payload, "sourceAssetId"),
            fit_mode: crate::image_request::normalize_fit_mode(
                payload.get("fitMode").and_then(Value::as_str),
            ),
            person_track_id: optional_id(payload, "personTrackId"),
            replacement_mode: nonempty_string_or(
                payload,
                "replacementMode",
                DEFAULT_REPLACEMENT_MODE,
            ),
            last_frame_asset_id: optional_id(payload, "lastFrameAssetId"),
            source_clip_asset_id: optional_id(payload, "sourceClipAssetId"),
            source_clip_asset_ids: string_list(payload, "sourceClipAssetIds"),
            bridge_right_clip_asset_id: optional_id(payload, "bridgeRightClipAssetId"),
            reference_asset_ids: string_list(payload, "referenceAssetIds"),
            reference_clip_asset_id: optional_id(payload, "referenceClipAssetId"),
            reference_audio_asset_ids: string_list(payload, "referenceAudioAssetIds"),
            ref_mod_ids: crate::refmod::payload_ref_mod_selections(payload),
            ref_mod_ids_error: ref_mod_ids_payload_error(payload),
            ref_mod_composition: crate::refmod::payload_ref_mod_composition(payload),
            portable_aux: PortableAuxBindings::default(),
            options: None,
            advanced: object_or_empty(payload, "advanced"),
            model_manifest_entry,
        }
    }

    /// Shared API/worker controls, bounded by the actual selected H3 schedule.
    pub fn h3_veda_settings(&self) -> Result<Option<H3VedaSettings>, String> {
        let options = self.options();
        if options.veda.is_none() {
            return Ok(None);
        }
        let recipe = crate::minimax_h3_turbo::resolve_turbo_recipe(&self.model, &self.loras)?;
        let steps = options
            .steps
            .as_ref()
            .filter(|steps| matches!(steps.origin, Origin::Authored { .. }))
            .and_then(|steps| u64::try_from(steps.value).ok())
            .map(|steps| steps as u32)
            .or_else(|| recipe.map(|r| r.steps))
            .unwrap_or(50);
        options.h3_veda_settings(&self.model, steps)
    }

    /// Raw frame count from `duration * fps` (Python `round(duration * fps)`), at
    /// least 1. The per-model snap ([`frame_count`](Self::frame_count)) rounds this
    /// to the model's temporal stride.
    pub fn raw_frame_count(&self) -> u32 {
        ((self.duration * self.fps as f32).round() as i64).max(1) as u32
    }

    /// The frame count the model will actually produce: [`raw_frame_count`](Self::raw_frame_count)
    /// snapped to the model's temporal stride by the shared [`video_frame_count`] ladder — the SAME
    /// ladder the worker's generation arms resolve, so what the asset sidecar records can never
    /// drift from what the engine renders (sc-12371). The engine's `validate()` stays authoritative
    /// for the real models (sc-3034 / sc-3035); this is the pre-snap.
    pub fn frame_count(&self) -> u32 {
        if self
            .options
            .as_ref()
            .is_some_and(|options| options.video_windows.is_some())
        {
            if let Ok(Some(windows)) = self.video_windows() {
                return windows.largest_window_frames();
            }
        }
        video_frame_count(&self.model, self.raw_frame_count())
    }

    /// This request's MiniMax-H3 composition (SW-6060) at the frame count it renders, read from
    /// the bound options — the input of the shared
    /// [`sceneworks_options::h3_composition::minimax_h3_composition_error`] rule.
    pub fn minimax_h3_composition(
        &self,
    ) -> sceneworks_options::h3_composition::MinimaxH3Composition {
        let options = self.options();
        sceneworks_options::h3_composition::MinimaxH3Composition {
            model: self.model.clone(),
            mode: self.mode.clone(),
            first_frame: self.source_asset_id.is_some(),
            last_frame: self.last_frame_asset_id.is_some(),
            continuation_clip: self.source_clip_asset_id.is_some(),
            bridge_clip: self.bridge_right_clip_asset_id.is_some(),
            images: self.reference_asset_ids.len(),
            clips: self.source_clip_asset_ids.len(),
            audio: self.reference_audio_asset_ids.len(),
            ref_mods: crate::refmod::contributing_ref_mod_count(
                &self.ref_mod_ids,
                self.ref_mod_composition
                    .as_ref()
                    .map(|composition| Value::Object(composition.clone()))
                    .as_ref(),
            ),
            anchor_frames: options
                .motion_anchor_frames
                .as_ref()
                .map(|bound| Value::from(bound.value)),
            trim_overlap: options
                .trim_overlap
                .as_ref()
                .map(|bound| Value::Bool(bound.value)),
            linked_take: options.h3_continuity.is_some(),
            frames: Some(self.frame_count()),
        }
    }

    pub fn h3_continuity(
        &self,
        render_frames: u32,
    ) -> Result<Option<sceneworks_options::h3_continuity::H3ContinuityOptions>, String> {
        use sceneworks_options::h3_continuity::{resolve_h3_continuity, H3ContinuityContext};
        let options = self.options();
        let Some(bound) = options.h3_continuity.as_ref() else {
            return Ok(None);
        };
        let turbo = crate::minimax_h3_turbo::resolve_turbo_recipe(&self.model, &self.loras)?;
        let steps = options
            .steps
            .as_ref()
            .filter(|bound| turbo.is_none() || matches!(bound.origin, Origin::Authored { .. }))
            .and_then(|bound| u32::try_from(bound.value).ok())
            .or_else(|| turbo.map(|recipe| recipe.steps))
            .unwrap_or(50);
        let veda = options
            .h3_veda_settings(&self.model, steps)?
            .is_some_and(|veda| veda.enabled);
        resolve_h3_continuity(
            &Value::Object(bound.value.clone()),
            H3ContinuityContext {
                model: &self.model,
                mode: &self.mode,
                fps: self.fps,
                imported: self
                    .model_manifest_entry
                    .get("importPlan")
                    .and_then(|plan| plan.get("checkpointId"))
                    .and_then(Value::as_str)
                    .is_some_and(|id| !id.trim().is_empty()),
                has_source: self.source_clip_asset_id.is_some(),
                render_frames: Some(render_frames),
                steps,
                veda,
            },
        )
        .map(Some)
    }

    pub fn ltx_continuity(
        &self,
        render_frames: u32,
    ) -> Result<Option<LtxContinuityOptions>, String> {
        let options = self.options();
        let Some(bound) = options.ltx_continuity.as_ref() else {
            return Ok(None);
        };
        sceneworks_options::ltx_continuity::validate_ltx_continuity_guides(
            &self.mode,
            !self.source_clip_asset_ids.is_empty(),
        )?;
        sceneworks_options::ltx_continuity::resolve_ltx_continuity(
            &Value::Object(bound.value.clone()),
            self.mode == "extend_clip",
            render_frames,
            self.fps,
            !options
                .no_audio
                .as_ref()
                .is_some_and(|setting| setting.value),
        )
        .map(Some)
    }

    pub fn video_windows(&self) -> Result<Option<VideoWindowOptions>, String> {
        use sceneworks_options::video_windows::{
            effective_h3_window_steps, resolve_video_windows_for, VideoWindowFamily,
        };
        let options = self.options();
        let Some(bound) = options.video_windows.as_ref() else {
            return Ok(None);
        };
        let steps = options
            .steps
            .as_ref()
            .and_then(|bound| u32::try_from(bound.value).ok());
        let authored = options
            .steps
            .as_ref()
            .filter(|bound| matches!(bound.origin, Origin::Authored { .. }))
            .and(steps);
        let (family, steps, audio_enabled) = if sceneworks_options::ltx_continuity::is_catalog_ltx23(
            &self.model,
            &self.model_manifest_entry,
        ) {
            (
                VideoWindowFamily::Ltx23,
                steps.unwrap_or(8),
                !options
                    .no_audio
                    .as_ref()
                    .is_some_and(|setting| setting.value),
            )
        } else {
            (
                VideoWindowFamily::H3,
                effective_h3_window_steps(&self.model, &self.loras, authored, steps)?,
                true,
            )
        };
        resolve_video_windows_for(
            &Value::Object(bound.value.clone()),
            steps,
            self.seed.and_then(|seed| u64::try_from(seed).ok()),
            family,
            self.fps,
            audio_enabled,
        )
        .map(Some)
    }

    /// The resolved MiniMax-H3 clip continuation (guide frames and overlap trim), or the refusal.
    pub fn minimax_h3_continuation(
        &self,
    ) -> Result<sceneworks_options::h3_composition::MinimaxH3Continuation, String> {
        let composition = self.minimax_h3_composition();
        sceneworks_options::h3_composition::minimax_h3_continuation(
            composition.anchor_frames.as_ref(),
            composition.trim_overlap.as_ref(),
        )
    }
}

pub use sceneworks_options::ltx_continuity::LtxContinuityOptions;
pub use sceneworks_options::video_windows::{VideoWindowFamily, VideoWindowOptions};

/// Bind a portable plan to the job's authorized storage. The strict native resume assertion
/// belongs to the caller's durable recovery, never to authored options.
pub fn native_video_window_request(
    options: &VideoWindowOptions,
    workspace: std::path::PathBuf,
    checkpoint_byte_limit: Option<u64>,
) -> gen_core::video_windows::VideoWindowRequest {
    use gen_core::video_windows::{VideoWindowBlend, VideoWindowOverride, VideoWindowRequest};
    use sceneworks_options::video_windows::VideoWindowBlend as PortableBlend;
    VideoWindowRequest {
        total_frames: options.total_frames as usize,
        window_frames: options.window_frames as usize,
        overlap_frames: options.overlap_frames as usize,
        handoff_step: options.handoff_step as usize,
        blend: match options.blend {
            PortableBlend::Uniform => VideoWindowBlend::Uniform,
            PortableBlend::Linear => VideoWindowBlend::Linear,
            PortableBlend::Cosine => VideoWindowBlend::Cosine,
        },
        blend_strength: options.blend_strength,
        seed: options.seed,
        windows: options
            .windows
            .iter()
            .map(|window| VideoWindowOverride {
                window: window.window as usize,
                prompt: window.prompt.clone(),
                seed: window.seed,
            })
            .collect(),
        workspace,
        checkpoint_byte_limit,
        pause_after_window: options.pause_after_window.map(|window| window as usize),
        pause_after_blend_step: options.pause_after_blend_step.map(|step| step as usize),
        require_resume_after_blend_step: None,
        preview_on_pause: options.preview_on_pause,
    }
}

/// Continuous scene protection uses the logical timeline's own clean origin at the handoff.
pub fn h3_video_window_protection(
    options: &VideoWindowOptions,
) -> Option<Box<gen_core::h3_protection::H3Protection>> {
    use gen_core::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};
    (options.family == VideoWindowFamily::H3 && options.preserve_scene).then(|| {
        Box::new(H3Protection {
            front: Some(H3SceneAnchor {
                frame: H3SceneFrame::Origin,
                start_step: options.handoff_step as usize,
            }),
            ..H3Protection::default()
        })
    })
}

/// The catalog model id a payload renders under — the value [`VideoRequest::model`] resolves to,
/// available without parsing the whole payload into a throwaway [`VideoRequest`].
///
/// `from_payload` CALLS this rather than repeating the read, so the two cannot drift. That is the
/// point: the worker's video admission funnel (`video_jobs/wan.rs`) needs the id before the
/// request is built, and a hand-rolled `payload.get("model").and_then(as_str).unwrap_or(…)` there
/// diverged for a present-but-empty `model` — it kept `""` while the parse resolved `ltx_2_3`, and
/// the two ids grade different families through `video_admission_surface` (sc-18814 review).
pub fn payload_model_id(payload: &JsonObject) -> String {
    nonempty_string_or(payload, "model", DEFAULT_MODEL)
}

/// The exact mode a payload renders under — the value [`VideoRequest::mode`] resolves to,
/// available to the pre-generation admission funnel without constructing a second request.
pub fn payload_video_mode(payload: &JsonObject) -> String {
    nonempty_string_or(payload, "mode", DEFAULT_MODE)
}

/// The frame count `model` will actually render for `raw_frames` requested, coerced onto that
/// engine's temporal stride: LTX `8k+1`, **Mochi `6k+1`**, **MiniMax-H3 `17n+5` clamped to the
/// supported rungs of [`MINIMAX_H3_LEGAL_FRAME_COUNTS`]**, everything else (Wan and the families
/// built on it) `4k+1`.
///
/// THE ONE LADDER (sc-12371). It has two kinds of caller by design: [`VideoRequest::frame_count`],
/// which is what every asset sidecar records as `frameCount`, and the worker's generation arms,
/// which is what the engine is actually handed. Those were two independent implementations with
/// DIFFERENT fallback arms — the worker's fell through to Wan, this one kept the raw count — and the
/// gap was not theoretical: every arm that drives a Wan engine under a non-Wan model id rendered
/// `wan_frame_count(raw)` (149 at the 6 s x 25 fps default) while its sidecar wrote the unsnapped
/// raw (150). `bernini`, `scail2_14b` and the in-place ComfyUI `external_base_*` ids all did this,
/// on both lanes, and nothing failed loudly — the clip was simply one frame shorter than the asset
/// claimed. A frame count is invisible in the output when it is wrong (epic 1788).
///
/// THE FALLBACK IS WAN, DELIBERATELY — it is not the "unknown model" arm it reads as. Every video
/// model that reaches a real generation arm is a Wan-family renderer unless it is LTX or Mochi
/// (the explicit arms above): `bernini` is a Wan2.2-T2V-A14B renderer, `scail2_14b` a Wan2.1-14B
/// I2V one, `external_base_*` an in-place ComfyUI Wan2.2, and Wan-VACE pins the same stride. That
/// is why an `is_wan_model` arm here would be a bug, not a tidy-up: the ids above are Wan engines
/// that the predicate does not match. SVD is the one video engine off this lattice and it never
/// asks — it takes an explicit `numFrames` burst knob on both its engine input and its sidecar.
///
/// The per-family arms are what sc-11992 bought: the stride used to be an inline
/// `if is_ltx { ltx } else { wan }` binary repeated in each generation path, so Mochi silently
/// inherited the WAN stride. Mochi's AsymmVAE is 6x temporal and its `validate_request` hard-rejects
/// anything but `1 + 6k`, so EVERY default-duration Mochi job died on engine validation.
pub fn video_frame_count(model: &str, raw_frames: u32) -> u32 {
    if is_ltx_model(model) {
        ltx_frame_count(raw_frames)
    } else if is_mochi_model(model) {
        mochi_frame_count(raw_frames)
    } else if is_minimax_h3_model(model) {
        minimax_h3_frame_count(raw_frames)
    } else {
        wan_frame_count(raw_frames)
    }
}

/// Supported MiniMax-H3 frame counts: 124 through 481 on the required `17n + 5` lattice.
/// The range covers at least 20 seconds at 24 fps; bounds derive from this same inventory.
pub use sceneworks_options::video_request::MINIMAX_H3_LEGAL_FRAME_COUNTS;

/// MiniMax-H3's one cadence. Not a menu: the lattice, the duration window and every measured
/// render are all at 24 fps, and `limits.fps` declares `[24]` alone.
pub use sceneworks_options::video_request::MINIMAX_H3_FPS;

/// The shortest renderable MiniMax-H3 clip, in seconds — `124 / 24`, DERIVED from
/// [`MINIMAX_H3_LEGAL_FRAME_COUNTS`] rather than transcribed, so the floor and the lattice cannot
/// drift apart. **Not** the reference's advertised 5.0: 5.0 s has no lattice point.
pub use sceneworks_options::video_request::MINIMAX_H3_MIN_DURATION;

/// Longest supported MiniMax-H3 clip: 481 / 24 seconds (about 20.0417).
pub const MINIMAX_H3_MAX_DURATION: f32 = MINIMAX_H3_LEGAL_FRAME_COUNTS
    [MINIMAX_H3_LEGAL_FRAME_COUNTS.len() - 1] as f32
    / MINIMAX_H3_FPS as f32;

/// MiniMax-H3's temporal snap: frames align UP to the next [`MINIMAX_H3_LEGAL_FRAME_COUNTS`] rung,
/// clamped to the ends of that table — the reference's own `align_num_frames`, which rounds up.
///
/// **Aligning up is not the safety gate**, and must not be mistaken for one: the rejection of an
/// out-of-window clip lives in [`duration_limit_error`], which refuses anything under
/// [`MINIMAX_H3_MIN_DURATION`] or over [`MINIMAX_H3_MAX_DURATION`] rather than clamping it here.
/// This function exists for the same reason the other arms do — the asset sidecar's `frameCount`
/// must equal what the engine renders (sc-12371) — and within the admitted window the reference
/// aligns up too, so the two agree.
///
/// `T = 1` is deliberately unreachable: there is no image lane for this family. `min_duration` is a
/// hardcoded 5.0 upstream, so a single-frame request does not render at all; it floors to 124.
pub fn minimax_h3_frame_count(raw_frames: u32) -> u32 {
    let last = MINIMAX_H3_LEGAL_FRAME_COUNTS[MINIMAX_H3_LEGAL_FRAME_COUNTS.len() - 1];
    MINIMAX_H3_LEGAL_FRAME_COUNTS
        .iter()
        .copied()
        .find(|legal| *legal >= raw_frames)
        .unwrap_or(last)
}

/// Whether `model` is a MiniMax-H3 family id (`minimax_h3`, `minimax_h3_ref`). Both partitions
/// share one DiT geometry, so both ride [`minimax_h3_frame_count`].
pub fn is_minimax_h3_model(model: &str) -> bool {
    crate::model_facts::is_family_with_legacy_prefix(model, "minimax-h3", "minimax_h3")
}

/// LTX-2.3 temporal stride: frames snap to the nearest `8k + 1`, minimum 9. Direct
/// port of the Python `ltx_frame_count`.
pub use sceneworks_options::video_request::ltx_frame_count;

/// Wan2.2 temporal stride: the VAE math `t_lat = (frames − 1) / 4 + 1` requires
/// `frames ≡ 1 (mod 4)`. Frames floor to the largest `4k + 1` at or below `raw`,
/// with a 5-frame minimum — the Python worker's `_run_wan_mlx`
/// `max(5, raw - ((raw - 1) % 4))`.
pub fn wan_frame_count(raw_frames: u32) -> u32 {
    let raw = raw_frames.max(1);
    (raw - ((raw - 1) % 4)).max(5)
}

/// Mochi's 7-frame floor: `6·1 + 1`, the smallest on-lattice count that yields more than
/// one latent frame (`lf = 1 + (frames − 1) / 6`). Mirrors LTX's 9 (`8·1 + 1`) and Wan's
/// 5 (`4·1 + 1`) — one temporal stride above a single still frame.
const MOCHI_MIN_FRAMES: u32 = 7;

/// Mochi 1 temporal stride: the AsymmVAE's 6× temporal ratio makes `t_lat` equal to
/// `1 + (frames − 1) / 6`, so the engine's `validate_request` hard-rejects anything but
/// `frames ≡ 1 (mod 6)`. Frames snap to the NEAREST `6k + 1` (ties → lower), minimum
/// [`MOCHI_MIN_FRAMES`] — the LTX rule, deliberately NOT Wan's floor: flooring the shipped
/// 5s @ 30fps default (150) would give 145, which the runtime happily accepts
/// (`145 % 6 == 1`) while silently rendering 4.83s instead of the requested 5s. Nearest
/// gives 151 (`1 + 6·25`), the frame count the manifest documents for the 5s default.
pub fn mochi_frame_count(raw_frames: u32) -> u32 {
    let frame_count = raw_frames.max(MOCHI_MIN_FRAMES);
    // `frame_count >= 7` ⇒ `lower >= 7`, so the floor needs no second guard.
    let lower = frame_count - ((frame_count - 1) % 6);
    let upper = lower + 6;
    if frame_count - lower <= upper - frame_count {
        lower
    } else {
        upper
    }
}

/// Whether `model` is an LTX-2.3 family id (`ltx_2_3`, `ltx_2_3_eros`, …).
pub fn is_ltx_model(model: &str) -> bool {
    crate::model_facts::is_family_with_legacy_prefix(model, "ltx-video", "ltx")
}

/// Whether `model` is a Wan2.2 family id (`wan_2_2`, `wan_2_2_t2v_14b`, …).
pub fn is_wan_model(model: &str) -> bool {
    crate::model_facts::is_family_with_legacy_prefix(model, "wan-video", "wan")
}

/// Whether `model` is a Mochi 1 family id (`mochi_1`, …). Epic 1788 / sc-11993.
pub fn is_mochi_model(model: &str) -> bool {
    crate::model_facts::is_family_with_legacy_prefix(model, "mochi", "mochi")
}

/// `limits.hardMaxDuration` (seconds) from a resolved manifest entry, or `None` for **no cap**.
///
/// The second constraint key core reads, after B3's [`dimension_multiple_of`] (sc-11993). It had
/// ten declarations and zero readers — in Rust *and* in the web — for as long as it has existed
/// (sc-12297): the word "hard" promised an enforcement that was never written, so every video
/// model accepted any duration the blanket `1..=30` clamp allowed.
///
/// Absent ⇒ no cap, so a model that declares nothing is byte-identical to before this key had a
/// reader. Same never-block-without-evidence posture as `mlx_fit_gate`'s `fit_decision`, and the
/// same typo'd-manifest tolerance as [`max_pixels_of`]: a non-positive or non-finite cap is not a
/// constraint anyone could satisfy (it would reject *every* request, including the model's own
/// `defaults.duration`), so it falls back to no cap rather than bricking the model.
pub use sceneworks_options::video_request::{
    allowed_fps, classify_reference_set, classify_reference_set_with_ref_mods, default_duration,
    default_fps, default_resolution, duration_limit_error, fps_limit_error, hard_max_duration,
    hard_min_duration, reference_caps, reference_limit_error, resolve_duration, resolve_fps,
    ReferenceCaps, ReferenceSetVerdict,
};

/// Clamp + floor dimensions like the Python `normalized_dimensions`: parse (default
/// 768x512), clamp to 256..=1920, floor to the model's dimension multiple, floor of 256.
///
/// The multiple comes from the resolved manifest entry's
/// `limits.requiresDimensionsMultipleOf`, defaulting to [`DEFAULT_DIMENSION_MULTIPLE`].
/// A blanket 32 silently rewrote Mochi's native (and only trained) 848x480 bucket to
/// 832x480 — `848 % 32 == 16` — and the rewrite was invisible because `832 % 16 == 0`
/// satisfies the engine's own ÷16 check (sc-11993). Models opt in by *declaring* the
/// limit; the rest keep 32.
///
/// sc-12294 then swept every video model against its engine's real constraint, and the
/// answer differed per model — the floor is not one number:
///
/// * **16** — bernini and the Wan A14B trio (t2v / i2v / vace-fun) ride a z16 VAE:
///   `patch 2 × vae_stride 8`. The constraint is the engines' own divisibility check —
///   candle `SIZE_MULTIPLE_14B = 16`, enforced via `is_multiple_of`, and mlx's `align_dim`
///   rounding to `patch · vae_stride`. They now declare it, so bernini's own default
///   848x480 stops silently rendering as 832x480. `720 = 45·16` is ON this lattice, so these
///   models advertise **true 720p** (`1280x720`) — see the area note below.
/// * **32** — the dense Wan TI2V-5B (z48 vae22, `vae_stride 16` → candle `SIZE_MULTIPLE =
///   32`) and scail2 (hardcoded `DIM_ALIGN`) genuinely need it. There the *advertisement*
///   was wrong, so their 720p buckets were corrected to the 704 they always rendered (`704 =
///   32·22`; 720 is off a 32 lattice); both keep this default.
/// * **64** — ltx (`validate_request` hard-errors below it: stage-1 runs at `//2//32`) and
///   svd (`SIZE_ALIGN = VAE_SCALE * 8`). A declared 32 was too *loose* for these: it could
///   floor onto a ÷32-but-not-÷64 size the engine then rejects.
///
/// (The descriptors' `min_size` corroborates each stride by convention, but it is NOT the
/// evidence: gen-core checks `req.width < self.min_size` — a lower *bound*, not a lattice.
/// The divisibility constants above are the actual constraint.)
///
/// So a declared value can be looser OR stricter than the default — it is the engine's
/// truth, not a blanket policy.
///
/// The stride is only half the geometry. Some engines also cap **area**, and the stride
/// floor does not imply the cap: a finer stride makes MORE over-cap sizes reachable, not
/// fewer. Models whose engine caps declare `limits.maxPixels`, and the result is fitted
/// into it by [`fit_to_max_pixels`]. A model that declares nothing is uncapped (sc-12294).
fn normalized_dimensions(
    width: Option<&Value>,
    height: Option<&Value>,
    model_manifest_entry: &JsonObject,
) -> (u32, u32) {
    let multiple = dimension_multiple_of(model_manifest_entry);
    // An omitted side takes the model's declared `defaults.resolution`, not the blanket 768×512 —
    // which 8 of the 10 shipped video models do not advertise anywhere, mochi_1's 848×480 native
    // bucket being the case that matters (sc-12400). Each side falls back independently, exactly as
    // the two blanket constants did, so a caller naming only one dimension is unchanged in shape.
    let (default_width, default_height) =
        default_resolution(model_manifest_entry).unwrap_or((DEFAULT_WIDTH, DEFAULT_HEIGHT));
    let w = floor_to_multiple(
        clamped_u32(width, default_width, MIN_DIMENSION, MAX_DIMENSION),
        multiple,
    );
    let h = floor_to_multiple(
        clamped_u32(height, default_height, MIN_DIMENSION, MAX_DIMENSION),
        multiple,
    );
    match max_pixels_of(model_manifest_entry) {
        Some(cap) if (w as u64) * (h as u64) > cap => fit_to_max_pixels(w, h, multiple, cap),
        _ => (w, h),
    }
}

/// The lower bound a [`max_pixels_of`] cap must clear to be honorable: [`floor_to_multiple`]
/// hard-floors every dimension at 256, so a cap under 256×256 could never be satisfied.
const MIN_HONORABLE_MAX_PIXELS: u64 = 256 * 256;

/// `limits.maxPixels` from a resolved manifest entry, or `None` for **no cap** — the
/// default-absent behavior, so every model that does not declare one is byte-identical to
/// before this key existed (sc-12294).
///
/// A cap is declared only where the *engine* enforces one, and it is deliberately not a
/// blanket: ltx / svd / mochi have no area check in either backend, so they get no key.
/// Where the two backends disagree the manifest carries the STRICTER truth, because one
/// manifest serves both — see the per-model notes in `builtin.models.jsonc`.
///
/// Same infallibility posture as [`dimension_multiple_of`]: `from_payload` must survive a
/// typo'd manifest, so a cap the geometry could never honor (zero / negative / non-integer /
/// below the 256×256 floor) falls back to *no cap* rather than emitting a degenerate size.
/// That matches the default-absent behavior instead of inventing a constraint from a typo.
fn max_pixels_of(model_manifest_entry: &JsonObject) -> Option<u64> {
    model_manifest_entry
        .get("limits")
        .and_then(Value::as_object)
        .and_then(|limits| limits.get("maxPixels"))
        .and_then(Value::as_u64)
        .filter(|cap| *cap >= MIN_HONORABLE_MAX_PIXELS)
}

/// The largest `(width, height)` inside `max_pixels` that preserves the input aspect ratio and
/// stays on the `multiple` lattice.
///
/// Keeps the shape of `generate_wan.py`'s `_best_output_size`: derive the ideal `(ow, oh)` from
/// `√(max_area·ratio)`, then try width-first and height-first alignment and keep whichever distorts
/// the ratio less.
///
/// **This is app-layer normalization, not a mirror of engine code (sc-12308).** It was originally
/// ported from mlx's `best_output_size` so the app would agree with the backend that *silently
/// rescaled*. Neither backend does that any more — mlx now rejects an over-cap request exactly as
/// candle always did — so this function's job is to normalize a genuinely over-cap **custom** request
/// into a legal geometry before it ever reaches an engine. It must never fire for an advertised
/// bucket: with each model's cap corrected to its own engine's real budget, every bucket is a fixed
/// point (pinned by `shipped_manifest_matches_each_engines_real_geometry`).
///
/// The `.max(d)` clamps guard against a degenerate area flooring a dimension to 0 (and a subsequent
/// `area / 0` → NaN ratio). They cannot fire for any *shipped* cap, and are kept rather than trimmed.
///
/// The bound comes from the shipped caps, NOT from [`max_pixels_of`]'s filter — that distinction
/// matters if a future cap is added. [`MIN_HONORABLE_MAX_PIXELS`] only guarantees a *square*
/// 256×256 fits; it says nothing about a non-square fit, which drives the minor dimension well
/// below 256 (a cap of exactly 65,536 — which passes the filter — fits 1920×256 to `(688, 80)` at
/// stride 16, violating [`normalized_dimensions`]'s own 256 floor and every engine's `min_size`).
/// What actually rules the clamps out is the reachable minimum: [`normalized_dimensions`] clamps
/// both inputs to `[256, 1920]`, so the aspect ratio cannot exceed `1920/256 = 7.5`, and at the
/// SMALLEST cap the manifest declares (the 5B's 901,120) the smaller ideal dimension is
/// `√(901120/7.5) ≈ 346` — comfortably above every stride, so nothing floors to 0. (The 14B family's
/// 921,600 is larger, so it is slacker still.) A cap below ~491,520 would put an extreme-ratio
/// request back into clamp territory; the manifest's caps are test-pinned.
fn fit_to_max_pixels(width: u32, height: u32, multiple: u32, max_pixels: u64) -> (u32, u32) {
    let (w, h, d) = (width as f64, height as f64, multiple as f64);
    let area = max_pixels as f64;
    let ratio = w / h;
    let ow = (area * ratio).sqrt();
    let oh = area / ow;

    // Option 1: align width first, derive height from the remaining area.
    let ow1 = ((ow / d).floor() * d).max(d);
    let oh1 = ((area / ow1 / d).floor() * d).max(d);
    let ratio1 = ow1 / oh1;

    // Option 2: align height first, derive width.
    let oh2 = ((oh / d).floor() * d).max(d);
    let ow2 = ((area / oh2 / d).floor() * d).max(d);
    let ratio2 = ow2 / oh2;

    let dist1 = (ratio / ratio1).max(ratio1 / ratio);
    let dist2 = (ratio / ratio2).max(ratio2 / ratio);
    if dist1 < dist2 {
        (ow1 as u32, oh1 as u32)
    } else {
        (ow2 as u32, oh2 as u32)
    }
}

/// `limits.requiresDimensionsMultipleOf` from a resolved manifest entry, else
/// [`DEFAULT_DIMENSION_MULTIPLE`]. Read as a plain `u64` (the manifest is machine-authored
/// — same reader as the `engines.rs` manifest checks). `from_payload` is infallible and
/// must survive a typo'd manifest entry, so anything the geometry can't honor falls back
/// to the 32 default rather than panicking or silently emitting an off-lattice dimension.
///
/// Accepted: a positive power of two that divides 256 (1/2/4/8/16/32/64/128/256 — Mochi's
/// declared 16 and every shipped model's 32 are both in the set). Everything else falls
/// back: zero / negative / non-integer (which would panic on `% 0` or fail `as_u64`), and
/// — less obviously — any multiple that does not divide 256. [`floor_to_multiple`] clamps
/// its result up to a hard floor of 256, and that `.max(256)` rescue is only on-lattice
/// when the multiple divides 256. A typo'd `1024` would otherwise yield 256x256 with
/// `256 % 1024 == 256 != 0`, breaking the multiple invariant with no fallback firing; so
/// would an in-range-looking `96` (`256 % 96 == 64`). Divisibility is the real constraint
/// here, not magnitude — a bare upper bound would let `96` through.
fn dimension_multiple_of(model_manifest_entry: &JsonObject) -> u32 {
    model_manifest_entry
        .get("limits")
        .and_then(Value::as_object)
        .and_then(|limits| limits.get("requiresDimensionsMultipleOf"))
        .and_then(Value::as_u64)
        .and_then(|multiple| u32::try_from(multiple).ok())
        .filter(|multiple| *multiple > 0 && 256 % *multiple == 0)
        .unwrap_or(DEFAULT_DIMENSION_MULTIPLE)
}

fn floor_to_multiple(value: u32, multiple: u32) -> u32 {
    (value - (value % multiple)).max(256)
}

/// The *parse* half of [`safe_float`], split out so "did the caller name a readable value?" is
/// answered by the same code that resolves it. `Some` exactly when [`safe_float`] would use the
/// caller's value instead of the default: a JSON number **or** a numeric string (`"7.5"`), finite.
fn parse_safe_float(value: Option<&Value>) -> Option<f32> {
    value
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str()?.trim().parse().ok())
        })
        .map(|value| value as f32)
        .filter(|value| value.is_finite())
}

// ======================================================================================
// Video memory admission (sc-18814, epic 18803)
// ======================================================================================
//
// Until this section existed, a video job could not select ANY memory rung. `mlx_fit_gate::
// evaluate_request` — the only request-geometry-aware call into the ladder selector — is reached
// exclusively from `image_jobs/{base,krea_control,krea_imported}.rs`; nothing under
// `video_jobs/` calls it, and this file borrowed only `mlx_fit_gate::too_big_error`'s message
// convention. Every video request therefore ran with a binary verdict at best (candle's
// `vram_gate` fit errors, MLX's `mochi_fit_check`) and no verdict at all at worst.
//
// **Epic decision 3 (recorded on sc-18814, and unchanged by the epic-19048 convergence decision
// at activity-19060): keep this file as the video gate and have it reach the SHARED selector —
// do not unify it with `mlx_fit_gate`.** `mlx_fit_gate` is MLX-specific in name and content while
// the video lane spans both backends; the genuinely shared seam is the worker's
// `memory_strategy::select_strategy`, which BOTH `mlx_fit_gate` and `candle_memory_strategy`
// already funnel through.
//
// `sceneworks-core` deliberately has no `gen-core` dependency (stated on
// `sceneworks_worker::memory_strategy::load_shape_from_receipt`), and `select_strategy` is
// gen-core-typed and worker-owned. So the selector arrives here as an INJECTED
// [`VideoStrategySelector`] rather than by inverting the crate graph: this file owns the video
// policy (per-family/per-lane surface, the geometry set that must be graded, the refusal
// message), and the worker's `video_admission::LadderVideoSelector` answers each geometry by
// calling `select_strategy`. Ordering, first-fit and margin grading stay in the one shared
// place — nothing about them is re-implemented here.
//
// **No prediction math lives here** (activity-19060): this section never computes a peak. It
// decides WHICH geometries must be graded and WHAT the answer means. sc-18829's frames-aware MLX
// term attaches inside the selector, to a geometry that already carries `frames`.

/// Which backend lane a video admission decision is being made for.
///
/// The two lanes are NOT symmetric, and this gate must never imply they are — see
/// [`video_admission_surface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoLane {
    /// macOS / MLX (`video_mlx_routed`).
    Mlx,
    /// Windows+Linux / candle (`backend-candle`).
    Candle,
}

impl VideoLane {
    /// Stable label for tracing and evidence keys — the same spellings
    /// `memory_calibration::Backend` and the memory matrix use.
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Candle => "candle",
        }
    }
}

/// What this gate claims for one `(family, lane)` pair.
///
/// Stated per family rather than assumed uniform, because the video lane is **not** uniform:
/// `krea_realtime_14b` has no candle engine at all, `scail2_14b` reaches candle only through its
/// own distinct-engine predicates (it is deliberately absent from `CANDLE_VIDEO_*`), and `svd` is
/// candle image→video only. See [`video_admission_surface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoAdmissionSurface {
    /// The family has at least one video route on this lane. `false` ⇒ this gate makes no
    /// decision for it there ([`VideoAdmission::NotRouted`]); it is not a refusal.
    pub routed: bool,
    /// This gate models the family's VAE single-pass write bound, so it can classify a request's
    /// decode regime and place the interior worst case ([`single_pass_decode_frame_cap`]).
    /// `false` ⇒ only the requested geometry is graded, and the gate says so rather than
    /// pretending the envelope was covered.
    pub decode_cap_modelled: bool,
}

/// The per-family, per-lane admission surface — the routing catalog
/// (`jobs_store::routing::catalog::VIDEO_MODEL_CAPS` plus the distinct-engine predicates beside
/// it) is the backend authority here, NOT the manifest's advisory `mlx` / `candle` hint objects.
///
/// The conditionality is real and is spelled out per family instead of collapsed into a default:
///
/// | family | MLX | candle |
/// |---|---|---|
/// | `ltx_2_3` | routed | routed (t2v) |
/// | `ltx_2_3_eros` | routed | **not routed** — exact-head Candle/CUDA acceptance produced unusable undistilled noise (sc-18902) |
/// | `wan_2_2` (TI2V-5B) | routed | routed (t2v + VACE) |
/// | `wan_2_2_t2v_14b` | routed | routed (t2v + VACE) |
/// | `wan_2_2_i2v_14b` | routed | routed (**i2v only** + VACE) |
/// | `wan_2_2_vace_fun_14b` | routed (replace-person, native VACE-Fun) | **no candle engine exists** |
/// | `svd` | routed | routed (**i2v only**, `catalog.rs:894`) |
/// | `bernini` | routed | routed via `bernini_video_candle_eligible` (distinct engine) |
/// | `scail2_14b` | routed | **`candle_video_routed = false`** (`catalog.rs:908`) — reachable only via `scail2_{animate,replace}_candle_eligible`, its own distinct engine |
/// | `krea_realtime_14b` | routed | **no candle engine exists at all** (`catalog.rs:936`) |
///
/// `routed` is answered from those predicates rather than re-derived; the per-family table above
/// is pinned against them by `video_admission_surface_matches_the_routing_catalog`.
///
/// SC-18826 closed the former VACE-Fun disagreement by adding its missing MLX-only
/// `VIDEO_MODEL_CAPS` row. The manifest, native provider, worker dispatch, eligibility predicate and
/// backend-membership table now agree; Candle remains deliberately absent.
pub fn video_admission_surface(model: &str, lane: VideoLane) -> VideoAdmissionSurface {
    VideoAdmissionSurface {
        routed: match lane {
            VideoLane::Mlx => crate::jobs_store::video_model_is_mlx_video_routed(model),
            VideoLane::Candle => crate::jobs_store::video_model_has_candle_video_route(model),
        },
        decode_cap_modelled: vae_full_res_channels(model, lane).is_some(),
    }
}

/// `i32::MAX`, gen-core's `tiling::MAX_WRITABLE_ELEMS`: the widest full-resolution write one VAE
/// decode pass may materialize. Transcribed (this crate has no gen-core dependency) and pinned
/// against the real constant by `sceneworks-worker`'s `video_admission` tests.
const MAX_WRITABLE_ELEMS: u64 = i32::MAX as u64;

/// The full-resolution channel count of a video family's VAE on one backend lane — the divisor in
/// gen-core's
/// `VaeTiling::writable_frame_cap` — or `None` for a family whose VAE this gate does not model.
///
/// Originally transcribed from the historical capture bundle at
/// `b965641e388f4db646e4c60ab3f75219737e2cc8`. This branch compiles the frozen preparation pin
/// `b4a29108e1eaf873bae3aa85262cd0849c24b311`, and `sceneworks-worker`'s `video_admission` tests
/// pin these values against that bundle's `gen_core::VaeTiling`, so a pin bump that moves a channel
/// count is red there rather than silently wrong here:
///
/// * LTX (`VaeTiling::LTX`) — 8. `mlx-gen-ltx/src/vae.rs`, `candle-gen-ltx/src/vae.rs`.
/// * Wan2.2 z48 / `vae22` (`VaeTiling::WAN22`) — 64. Only `wan_2_2` (the dense TI2V-5B) uses it:
///   `mlx-gen-wan/src/pipeline.rs:235` — "The dense TI2V-5B is welded to the z48 `vae22` decode".
/// * Wan2.1 z16 (`VaeTiling::WAN`) — 96. The A14B grid plus every Wan-derived renderer:
///   `mlx-gen-wan/src/model.rs:1482` and `model_vace.rs:242` (A14B / VACE),
///   `mlx-gen-bernini/src/vae_features.rs:1` ("the Wan z16 VAE"),
///   `mlx-gen-scail2/src/generate.rs:49` and `mlx-gen-krea-realtime/src/t2v.rs:287` (both
///   `auto_tiling_budgeted_z16_quality_overlap`).
///
/// **SVD is deliberately lane-specific.** Candle's concrete `SvdVae` owns and consumes
/// `{ spatial_scale: 8, temporal_scale: 1, causal_temporal: false, full_res_channels: 256 }` in
/// both its budget planner and tiled decode driver. The Candle catalog exports that provider-owned
/// authority under `svd_xt`, and `sceneworks-worker` pins this 256 transcription against it. MLX's
/// SVD decoder only splits the clip into temporal `decode_chunk_size` calls; it consumes neither a
/// `VaeTiling` nor the shared spatial planner. The MLX catalog therefore exposes an explicit
/// unmodelled reason and this function returns `None` for `(svd, Mlx)` rather than copying a number
/// no MLX path enforces. Mochi-1 remains frozen and unmodelled on both lanes.
///
/// # The `_ => None` fallthrough, and what it does and does NOT cost
///
/// An id this table does not name reports `decode_cap_modelled: false` and is graded at its
/// requested geometry only — never a wrong cap. That fallthrough is **required** in production:
/// this function is reached for any model string, including the community / user-imported ids of
/// epic 14015, so panicking on an unmapped id (the posture
/// `pinned_engine_geometry::expected_max_pixels` takes) would crash the gate on a legitimate
/// request rather than catch a mistake.
///
/// The mistake it must catch is a **shipped** model silently landing in the fallthrough. That is
/// caught in the tests instead, on the same shipped-manifest-derived list with the same count
/// tripwire `pinned_engine_geometry` uses: `every_shipped_video_family_is_mapped_or_named_unmodelled`
/// (this crate) panics on any `builtin.models.jsonc` video id that is neither mapped here nor
/// explicitly named as unmodelled, and `core_transcribes_the_pinned_vae_write_bounds`
/// (`sceneworks-worker`) drives the channel values off the same list against the real
/// `gen_core::VaeTiling` constants.
///
/// # What the tests pin, and what they do NOT (sc-19117)
///
/// They pin the channel VALUES against gen-core's constants, and that a shipped id is not silently
/// unmapped. The gap was identified at the historical `b965641e` capture pin: no API exposed which
/// `VaeTiling` a provider decodes through, because `budgeted_plan(vae, …)` took it from each
/// engine's private call site. The frozen `b4a29108` bundle adds provider-owned decode profiles
/// consumed by the worker, but these core tests still do **not** independently prove every
/// family→VAE assignment. A mis-assignment (bernini through `WAN22` rather than `WAN`) could agree
/// with itself on both sides and pass. The assignments below therefore remain transcribed from the
/// decode paths, and the citations are the evidence a reviewer can check:
///
/// * `bernini` → `mlx_gen_wan::WanVae` (`mlx-gen-bernini/src/bernini.rs:57`) and
///   `candle_gen_wan::vae16::WanVae16` (`candle-gen-bernini/src/components.rs:11`) — the z16 VAE.
/// * `scail2_14b` → `auto_tiling_budgeted_z16_quality_overlap` (`mlx-gen-scail2/src/generate.rs:49`)
///   and `candle_gen_wan::vae16::WanVae16` (`candle-gen-scail2/src/pipeline.rs:31`).
/// * `krea_realtime_14b` → `auto_tiling_budgeted_z16_quality_overlap`
///   (`mlx-gen-krea-realtime/src/t2v.rs:287`); MLX-only, no candle engine exists.
///
/// SC-19117 owns the provider-side profile authority, and the SC-18946 permanent-pin integration
/// must preserve it. The remaining distinction between profile coverage and a direct assignment
/// proof is explicit here; it is not silently treated as calibration evidence.
pub fn vae_full_res_channels(model: &str, lane: VideoLane) -> Option<u32> {
    if is_ltx_model(model) {
        return Some(8);
    }
    match model {
        // The dense TI2V-5B, and only it, decodes through the z48 vae22.
        "wan_2_2" => Some(64),
        // The Wan2.1 z16 VAE: the A14B grid and every renderer built on it.
        "wan_2_2_t2v_14b"
        | "wan_2_2_i2v_14b"
        | "wan_2_2_vace_fun_14b"
        | "bernini"
        | "scail2_14b"
        | "krea_realtime_14b" => Some(96),
        "svd" => match lane {
            VideoLane::Mlx => None,
            VideoLane::Candle => Some(256),
        },
        _ => None,
    }
}

/// The most **output frames** `model`'s VAE can decode in one pass at `width`×`height` before its
/// widest full-resolution write exceeds [`MAX_WRITABLE_ELEMS`] — gen-core's
/// `VaeTiling::writable_frame_cap`, `MAX_WRITABLE_ELEMS / (full_res_channels * out_h * out_w)`.
/// `None` when the family's VAE is unmodelled (see [`vae_full_res_channels`]).
///
/// This is a **constant-voxel surface**, not a frame count: "297 frames at 0.90 MP" and "682 at
/// 0.39 MP" are the same 268,435,455-output-voxel bound for LTX's 8 channels seen at two areas
/// (sc-18812, activity-19042). It is one-sided machine-independent — no host renders more than
/// this many single-pass frames, while a smaller host tiles earlier because the memory bound in
/// gen-core's `budgeted_plan` fires first.
pub fn single_pass_decode_frame_cap(
    model: &str,
    lane: VideoLane,
    width: u32,
    height: u32,
) -> Option<u32> {
    let channels = u64::from(vae_full_res_channels(model, lane)?);
    let per_frame = channels
        .checked_mul(u64::from(width))?
        .checked_mul(u64::from(height))?;
    if per_frame == 0 {
        return None;
    }
    u32::try_from(MAX_WRITABLE_ELEMS / per_frame).ok()
}

/// The largest number of frames the provider sends through one VAE decode invocation.
///
/// A request-level `decode_chunk_size` bounds each invocation; it does not change the clip's total
/// frame count. Zero is normalized to one exactly as both SVD providers normalize it, and a chunk
/// larger than the clip collapses to the clip. Callers that do not expose a chunk pass `None`,
/// which means the whole clip is the largest known pass.
pub fn largest_decode_pass_frames(frames: u32, decode_chunk_size: Option<u32>) -> u32 {
    frames.min(decode_chunk_size.unwrap_or(frames).max(1))
}

/// Which machine-independent VAE write-cap regime a geometry occupies.
///
/// The write cap is one input to gen-core's `budgeted_plan`: above it spatial tiling is mandatory;
/// at or below it a monolithic pass is legal but the live-memory budget may still choose spatial
/// tiles. The enum deliberately does not claim to predict that budget-dependent choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoDecodePass {
    /// At or under the write cap: a monolithic pass is permitted. The budget may still tile.
    SinglePass,
    /// Past the write cap: the provider's planner must spatially tile this invocation.
    Tiled,
    /// The family's VAE is unmodelled ([`vae_full_res_channels`] is `None`), so this gate does
    /// not claim to know the regime.
    Unmodelled,
}

/// Why a geometry is in the set the gate grades.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoGeometryRole {
    /// The geometry the caller asked for.
    Requested,
    /// The single-pass write cap, which is a **local maximum strictly inside** the decode-pass
    /// frame envelope. See [`video_admission_geometries`].
    SinglePassDecodeCap,
}

/// One geometry an admission decision is graded at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoAdmissionGeometry {
    pub width: u32,
    pub height: u32,
    /// Total frames in the requested output clip. This remains the user-visible quantity in
    /// diagnostics even when the VAE decodes it in smaller temporal chunks.
    pub frames: u32,
    /// Largest number of frames presented to one VAE decode invocation. Write-cap classification
    /// uses this value; request evidence identity remains keyed to [`Self::frames`].
    pub decode_pass_frames: u32,
    /// Always 1 on this lane: a video job produces a single clip (unlike images, which batch
    /// `count`). Carried so the selector's geometry type is total.
    pub batch: u32,
    pub decode_pass: VideoDecodePass,
    pub role: VideoGeometryRole,
}

impl VideoAdmissionGeometry {
    /// Frame coordinate evaluated by the memory selector.
    ///
    /// A requested row keeps the actual output clip length so calibration/evidence identity can
    /// bind an exact planned capture. The synthetic single-pass-cap row instead evaluates the
    /// interior cap whose peak may bind the request. The eventual provider run context still uses
    /// the actual request geometry.
    pub const fn estimate_frames(self) -> u32 {
        match self.role {
            VideoGeometryRole::Requested => self.frames,
            VideoGeometryRole::SinglePassDecodeCap => self.decode_pass_frames,
        }
    }

    /// Total output voxels in the requested clip.
    pub const fn output_voxels(self) -> u64 {
        (self.width as u64) * (self.height as u64) * (self.frames as u64)
    }

    /// Output voxels materialized by the largest actual VAE decode pass — the regressor the
    /// temporal coefficient multiplies and the unit the write bound is expressed in.
    pub const fn decode_pass_voxels(self) -> u64 {
        (self.width as u64) * (self.height as u64) * (self.decode_pass_frames as u64)
    }
}

/// Every geometry whose peak must be graded before admitting `frames` at `width`×`height`.
///
/// **Peak memory is not monotonic in frames, so the envelope's extremes are not its worst case.**
/// gen-core's `budgeted_plan` runs one pass while `out_frames <= writable_frame_cap`, and both of
/// its cost terms grow with frames there. Past the cap it must tile, and the tile term clamps —
/// the largest tile it may pick is itself bounded by the same voxel surface
/// (`full_res_channels * tile_f * tile_h * tile_w > MAX_WRITABLE_ELEMS` is skipped,
/// `gen-core/src/tiling.rs:901`). Measured on LTX at 0.90 MP: single-pass climbs to ~94.3 GB at
/// f297 (the cap) and tiled decode drops to ~63.8 GB at f305 on a 128 GiB host. **The cap, not
/// the maximum, is the most expensive geometry in the envelope.**
///
/// So the set is:
/// * the requested geometry, always, with its regime classified; plus
/// * the cap geometry whenever the request sits **above** the cap — i.e. whenever the cap is a
///   local maximum strictly interior to `[minimum, requested]`. Admitting at the max rung over
///   both is never weaker than grading the request alone.
///
/// Below the cap the request is itself the interior maximum, so one geometry is the whole answer;
/// an unmodelled family likewise gets one geometry, honestly labelled
/// [`VideoDecodePass::Unmodelled`].
pub fn video_admission_geometries(
    model: &str,
    lane: VideoLane,
    width: u32,
    height: u32,
    frames: u32,
    decode_chunk_size: Option<u32>,
) -> Vec<VideoAdmissionGeometry> {
    video_admission_for_decode_pass(
        model,
        lane,
        width,
        height,
        frames,
        largest_decode_pass_frames(frames, decode_chunk_size),
    )
}

/// Grade the actual denoise trajectory and the largest physical decoder invocation. A
/// noncausal codec can decode more frames than the trajectory requests before trimming.
pub fn video_admission_for_decode_pass(
    model: &str,
    lane: VideoLane,
    width: u32,
    height: u32,
    frames: u32,
    decode_pass_frames: u32,
) -> Vec<VideoAdmissionGeometry> {
    let cap = single_pass_decode_frame_cap(model, lane, width, height);
    let requested = VideoAdmissionGeometry {
        width,
        height,
        frames,
        decode_pass_frames,
        batch: 1,
        decode_pass: match cap {
            None => VideoDecodePass::Unmodelled,
            Some(cap) if decode_pass_frames <= cap => VideoDecodePass::SinglePass,
            Some(_) => VideoDecodePass::Tiled,
        },
        role: VideoGeometryRole::Requested,
    };
    let mut geometries = vec![requested];
    if let Some(cap) = cap {
        if cap > 0 && cap < decode_pass_frames {
            geometries.push(VideoAdmissionGeometry {
                width,
                height,
                frames,
                decode_pass_frames: cap,
                batch: 1,
                decode_pass: VideoDecodePass::SinglePass,
                role: VideoGeometryRole::SinglePassDecodeCap,
            });
        }
    }
    geometries
}

/// The shared ladder selector's answer for ONE geometry.
///
/// Deliberately the same three outcomes as `memory_strategy::Selection` — this gate narrows that
/// type rather than introducing a second vocabulary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VideoRungSelection {
    /// The first rung in the normative order whose graded peak fits the live budget.
    Selected {
        rung: StrategyRung,
        needed_gb: f64,
        available_gb: f64,
    },
    /// Every implemented rung was graded and none fits.
    Reject { needed_gb: f64, available_gb: f64 },
    /// Nothing gradable reached the selector (no provider contract, no budget signal, or only
    /// unverified evidence). The house never-block-without-evidence posture applies: this is not
    /// a refusal.
    Undecidable,
}

/// The seam this gate reaches the shared ladder selector through.
///
/// Implemented in `sceneworks-worker` by `video_admission::LadderVideoSelector`, which builds
/// candidates from the loaded provider's own `MemoryProviderContract` and calls
/// `memory_strategy::select_strategy`. The trait exists because `sceneworks-core` has no gen-core
/// dependency, not because the selection is pluggable policy — there is exactly one selector.
///
/// **The seam sc-18829 attaches to.** The frames-aware term is a change to how a peak is computed
/// for a geometry that this trait already hands over complete: clip frames, decode-pass frames,
/// role, and regime are all on [`VideoAdmissionGeometry`]. The worker maps
/// [`VideoAdmissionGeometry::estimate_frames`] into `gen_core::MemoryGeometry.frames`: requested
/// evidence retains exact clip identity, while a synthetic cap row evaluates the interior peak it
/// represents.
pub trait VideoStrategySelector {
    /// Grade one geometry through the shared selector.
    fn select(&mut self, geometry: VideoAdmissionGeometry) -> VideoRungSelection;
}

/// The video gate's verdict.
#[derive(Debug, Clone, PartialEq)]
pub enum VideoAdmission {
    /// The family has no video route on this lane, so no memory decision was made. Distinct from
    /// a refusal on purpose.
    NotRouted,
    /// Nothing gradable reached the selector for any geometry. Never blocks.
    Undecidable,
    /// Run at `rung`. `geometry` is the one that bound the choice.
    Admitted {
        rung: StrategyRung,
        geometry: VideoAdmissionGeometry,
        needed_gb: f64,
        available_gb: f64,
    },
    /// No rung fits. `message` follows the house convention.
    Refused {
        message: String,
        geometry: VideoAdmissionGeometry,
        needed_gb: f64,
        available_gb: f64,
    },
}

/// Route one video request through the shared ladder selector.
///
/// Grades every geometry [`video_admission_geometries`] names and returns the **highest** rung any
/// of them required — a single run executes at one rung, and the binding geometry is the one that
/// needed the most reduction. Any geometry the selector rejects refuses the whole request (the
/// most-needed rejection wins, so the message names the real worst case).
///
/// A geometry the selector cannot decide contributes nothing: with at least one decided geometry
/// the request is admitted at the max over the decided ones, and with none it is
/// [`VideoAdmission::Undecidable`]. That is the same never-block-without-evidence posture
/// `mlx_fit_gate::fit_decision` and [`hard_max_duration`] already take, and it is why turning this
/// gate on cannot refuse a job that runs today.
pub fn video_admission(
    model: &str,
    lane: VideoLane,
    width: u32,
    height: u32,
    frames: u32,
    decode_chunk_size: Option<u32>,
    selector: &mut dyn VideoStrategySelector,
) -> VideoAdmission {
    if !video_admission_surface(model, lane).routed {
        return VideoAdmission::NotRouted;
    }
    video_admission_for_geometries(
        model,
        video_admission_geometries(model, lane, width, height, frames, decode_chunk_size),
        selector,
    )
}

/// Grade a provider-resolved geometry envelope using the same aggregation as catalog routes.
/// A loaded imported provider can establish its own request allocation bound without borrowing
/// a built-in model's identity or silently inheriting its measurements/decoder cap.
pub fn video_admission_for_geometries(
    model: &str,
    geometries: impl IntoIterator<Item = VideoAdmissionGeometry>,
    selector: &mut dyn VideoStrategySelector,
) -> VideoAdmission {
    let mut admitted: Option<(StrategyRung, VideoAdmissionGeometry, f64, f64)> = None;
    let mut rejected: Option<(VideoAdmissionGeometry, f64, f64)> = None;
    for geometry in geometries {
        match selector.select(geometry) {
            VideoRungSelection::Selected {
                rung,
                needed_gb,
                available_gb,
            } => {
                debug_assert!(
                    needed_gb.is_finite() && available_gb.is_finite(),
                    "video selectors must return finite budget values"
                );
                let deeper = match admitted {
                    Some((best, _, best_needed_gb, _)) => {
                        rung > best || (rung == best && needed_gb > best_needed_gb)
                    }
                    None => true,
                };
                if deeper {
                    admitted = Some((rung, geometry, needed_gb, available_gb));
                }
            }
            VideoRungSelection::Reject {
                needed_gb,
                available_gb,
            } => {
                debug_assert!(
                    needed_gb.is_finite() && available_gb.is_finite(),
                    "video selectors must return finite budget values"
                );
                let worse = match rejected {
                    Some((_, worst, _)) => needed_gb > worst,
                    None => true,
                };
                if worse {
                    rejected = Some((geometry, needed_gb, available_gb));
                }
            }
            VideoRungSelection::Undecidable => {}
        }
    }
    // A rejection anywhere in the graded set refuses the request, even when another geometry
    // fitted: the run has to survive every geometry it will execute.
    if let Some((geometry, needed_gb, available_gb)) = rejected {
        return VideoAdmission::Refused {
            message: video_too_big_error(model, geometry, needed_gb, available_gb),
            geometry,
            needed_gb,
            available_gb,
        };
    }
    match admitted {
        Some((rung, geometry, needed_gb, available_gb)) => VideoAdmission::Admitted {
            rung,
            geometry,
            needed_gb,
            available_gb,
        },
        None => VideoAdmission::Undecidable,
    }
}

/// The house refusal message (`mlx_fit_gate::too_big_error`'s convention, the same one
/// [`duration_limit_error`] and [`fps_limit_error`] follow): name the model, state what was asked
/// and what the budget is, and give the lever.
///
/// It also names the geometry that bound the decision, which matters here in a way it does not on
/// the image lane: when the binding geometry is the single-pass write cap
/// ([`VideoGeometryRole::SinglePassDecodeCap`]) it is NOT the frame count the caller typed, and a
/// message that quoted the request would send them to shorten a clip that is not the problem.
pub fn video_too_big_error(
    model: &str,
    geometry: VideoAdmissionGeometry,
    needed_gb: f64,
    available_gb: f64,
) -> String {
    let where_ = match geometry.role {
        VideoGeometryRole::Requested => format!(
            "{}x{} x {} frames",
            geometry.width, geometry.height, geometry.frames
        ),
        VideoGeometryRole::SinglePassDecodeCap => format!(
            "{}x{} at the {}-frame single-pass decode limit inside this clip",
            geometry.width, geometry.height, geometry.decode_pass_frames
        ),
    };
    format!(
        "{model}: {where_} needs about {needed_gb:.1} GB but only about {available_gb:.1} GB is \
         available, at every memory strategy this model implements. Reduce the resolution or the \
         clip length, or free memory and try again."
    )
}

pub use sceneworks_options::video_request::normalize_ltx25_generation_controls;

#[cfg(test)]
pub(crate) mod test_fixtures;

#[cfg(test)]
mod tests {
    use super::test_fixtures::builtin_video_models;
    use super::*;
    use sceneworks_options::video_request::{
        DEFAULT_DURATION, DEFAULT_MAX_REFERENCE_ASSETS, MAX_DURATION, MIN_DURATION,
    };
    use serde_json::json;

    fn payload(value: Value) -> JsonObject {
        value.as_object().cloned().unwrap()
    }

    /// SW-7185: the execution request carries the tier admission and the portable binding select
    /// (`requested_runtime_variant`) as its canonical bit count, so a video loader reading
    /// `resolved_quant_bits` loads that tier whatever its own bit thresholds:
    /// `variant` over `quantTier` over `mlxQuantize`.
    #[test]
    fn the_resolved_tier_is_the_one_admission_selects() {
        use crate::model_artifacts::artifact_selection::requested_runtime_variant;
        // (payload, resolved bits)
        let cases = [
            (
                json!({"variant": "q4", "advanced": {"mlxQuantize": 8}}),
                Some(4),
            ),
            (
                json!({"variant": " BF16 ", "advanced": {"mlxQuantize": 4}}),
                Some(0),
            ),
            (
                json!({"variant": "q8", "advanced": {"mlxQuantize": null}}),
                Some(8),
            ),
            (
                json!({"advanced": {"quantTier": "q8", "mlxQuantize": 4}}),
                Some(8),
            ),
            // No video loader honors the legacy image `quant`, so neither does admission.
            (
                json!({"advanced": {"quant": "q8", "mlxQuantize": 4}}),
                Some(4),
            ),
            (json!({"advanced": {"quantTier": "q4"}}), Some(4)),
            (json!({"advanced": {"mlxQuantize": 16}}), Some(0)),
            (json!({"advanced": {"mlxQuantize": 6}}), Some(8)),
            (json!({"advanced": {"mlxQuantize": 2}}), Some(4)),
            (json!({"advanced": {"mlxQuantize": 8}}), Some(8)),
            (json!({"advanced": {"mlxQuantize": null}}), None),
            (json!({}), None),
        ];
        let tier = |bits: Option<i64>| match bits {
            Some(0) => Some("bf16"),
            Some(4) => Some("q4"),
            Some(8) => Some("q8"),
            _ => None,
        };
        for (fields, bits) in cases {
            let mut value = json!({"projectId": "p", "model": "wan_2_2"});
            for (key, field) in fields.as_object().unwrap() {
                value[key] = field.clone();
            }
            let payload = payload(value);
            let request = VideoRequest::from_resolved(&payload, &payload).unwrap();
            assert_eq!(request.resolved_quant_bits(), bits, "{fields}");
            assert_eq!(
                tier(bits),
                requested_runtime_variant(&payload).as_deref(),
                "{fields}"
            );
            // The caller's authored options are kept as written.
            assert_eq!(request.advanced, object_or_empty(&payload, "advanced"));
        }
        // An explicit `null` still blocks the bound-tier fallback when nothing names a tier.
        let null = payload(json!({"projectId": "p", "advanced": {"mlxQuantize": null}}));
        let request = VideoRequest::from_resolved(&null, &null).unwrap();
        assert_eq!(
            request.options().mlx_quantize,
            Some(Bound {
                value: None,
                origin: Origin::Authored {
                    spelling: "mlxQuantize"
                }
            })
        );
    }

    #[test]
    fn video_options_bind_the_shared_flash_attention_toggle() {
        // SW-7276: `advanced.flashAttn` is accepted on video requests (it was image/SDXL-only).
        let authored = payload(json!({"advanced": {"flashAttn": false}}));
        let options = VideoOptions::bind(&BindingInput::new(&authored, &authored)).unwrap();
        assert!(!options.flash_attn.unwrap().value);
        let absent = payload(json!({"advanced": {}}));
        let options = VideoOptions::bind(&BindingInput::new(&absent, &absent)).unwrap();
        assert!(options.flash_attn.is_none());
        let invalid = payload(json!({"advanced": {"flashAttn": "yes"}}));
        assert!(VideoOptions::bind(&BindingInput::new(&invalid, &invalid)).is_err());
    }

    #[test]
    fn video_options_bind_canonical_values_with_authored_origin() {
        let authored = payload(json!({"advanced": {
            "steps": "8", "guidanceScale": "3.5", "noAudio": true
        }}));
        let effective = payload(json!({"advanced": {
            "steps": 8, "guidanceScale": 3.5, "noAudio": true,
            "referenceImageResizeMode": "match"
        }}));
        let options = VideoOptions::bind(&BindingInput::new(&authored, &effective)).unwrap();
        assert_eq!(options.steps.unwrap().value, 8);
        assert_eq!(options.guidance_scale.unwrap().value, 3.5);
        assert!(options.no_audio.unwrap().value);
        assert_eq!(options.reference_image_resize_mode.unwrap().value, "match");
        assert!(options.vae_decoder.is_none());

        let unresolved = VideoOptions::bind(&BindingInput::new(&authored, &authored));
        assert!(matches!(
            unresolved,
            Err(BindingError::InvalidEffectiveValue {
                id: "advanced.steps",
                ..
            })
        ));
    }

    #[test]
    fn h3_veda_schedule_uses_authored_steps_before_turbo_recipe() {
        let payload = payload(json!({
            "model":"minimax_h3",
            "loras":[{"id":"minimax_h3_turbo_4step_768p"}],
            "advanced":{"veda":{"enabled":true,"fullAttentionSteps":"3"}}
        }));
        let mut request = VideoRequest::from_payload(&payload);
        let wire = serde_json::from_value(json!({
            "enabled":true,"fullAttentionSteps":"3"
        }))
        .unwrap();
        let mut options = VideoOptions {
            veda: Some(Bound {
                value: wire,
                origin: Origin::Authored { spelling: "veda" },
            }),
            steps: Some(Bound {
                value: 2,
                origin: Origin::Default(sceneworks_options::DefaultRule::Absent),
            }),
            ..VideoOptions::default()
        };
        request.options = Some(options.clone());
        assert!(
            request.h3_veda_settings().is_ok(),
            "turbo recipe has four steps"
        );
        options.steps.as_mut().unwrap().origin = Origin::Authored { spelling: "steps" };
        request.options = Some(options);
        assert!(
            request.h3_veda_settings().is_err(),
            "authored two steps exclude index three"
        );
    }

    #[test]
    fn explicit_null_quantization_stays_distinct_from_absence() {
        let authored = payload(json!({"advanced": {"mlxQuantize": null}}));
        let bound = VideoOptions::bind(&BindingInput::new(&authored, &authored)).unwrap();
        assert_eq!(bound.mlx_quantize.unwrap().value, None);
        let absent = payload(json!({"advanced": {}}));
        let bound = VideoOptions::bind(&BindingInput::new(&absent, &absent)).unwrap();
        assert!(bound.mlx_quantize.is_none());
    }

    #[test]
    fn typed_ltx_and_h3_controls_match_effective_values() {
        let effective = payload(json!({"advanced": {
            "vaeDecoder": "diffusion", "temporalUpsampleRounds": 2,
            "autoDuration": true, "autoDurationMinSeconds": 3.0,
            "autoDurationMaxSeconds": 7.0,
            "referenceImageShortEdge": 1536,
            "referenceImageResizeMode": "max"
        }}));
        let options = VideoOptions::bind(&BindingInput::new(&effective, &effective)).unwrap();
        assert_eq!(options.ltx25_vae_decoder().unwrap(), "diffusion");
        assert_eq!(options.temporal_upsample_rounds().unwrap(), 2);
        assert_eq!(
            options.auto_duration_range().unwrap(),
            Some(VideoAutoDurationRange {
                min_seconds: 3.0,
                max_seconds: 7.0,
            })
        );
        assert_eq!(
            options.requested_reference_image_short_edge().unwrap(),
            Some(1536)
        );
        assert_eq!(
            options.reference_image_resize_mode().unwrap(),
            ReferenceImageResizeMode::Max
        );
    }

    #[test]
    fn resolved_video_quantization_uses_only_verified_tier_when_key_absent() {
        let bound_dispatch = payload(json!({"advanced": {
            "__portableFrozenSources": true, "__portableBoundTier": "q4"
        }}));
        let portable_aux = PortableAuxBindings::from_trusted_dispatch(&bound_dispatch).unwrap();
        let absent = payload(json!({"advanced": {}}));
        let mut request = VideoRequest::from_resolved(&absent, &absent).unwrap();
        request.portable_aux = portable_aux.clone();
        assert_eq!(request.resolved_quant_bits(), Some(4));

        let explicit_null = payload(json!({"advanced": {"mlxQuantize": null}}));
        let mut request = VideoRequest::from_resolved(&explicit_null, &explicit_null).unwrap();
        request.portable_aux = portable_aux;
        assert_eq!(request.resolved_quant_bits(), None);
    }

    #[test]
    fn resolved_video_preserves_authored_advanced_for_provenance() {
        let authored = payload(json!({"advanced": {"steps": "8"}}));
        let effective = payload(json!({"advanced": {"steps": 8}}));
        let request = VideoRequest::from_resolved(&authored, &effective).unwrap();
        assert_eq!(request.advanced.get("steps"), Some(&json!("8")));
        assert_eq!(
            request.options().steps.as_ref().map(|bound| bound.value),
            Some(8)
        );
    }

    #[test]
    fn resolved_video_keeps_authored_duration_presence() {
        let effective = payload(json!({"model":"ltx_2_5", "duration":6.0}));
        let absent = payload(json!({"model":"ltx_2_5"}));
        let automatic = VideoRequest::from_resolved(&absent, &effective).unwrap();
        assert_eq!(automatic.duration, 6.0);
        assert!(!automatic.duration_was_explicit);

        let authored = payload(json!({"model":"ltx_2_5", "duration":"7.5"}));
        let effective = payload(json!({"model":"ltx_2_5", "duration":7.5}));
        let fixed = VideoRequest::from_resolved(&authored, &effective).unwrap();
        assert_eq!(fixed.duration, 7.5);
        assert!(fixed.duration_was_explicit);
    }

    // ----------------------------------------------------------------------------------------
    // Image request limits (sc-24113, epic 24107) — the readers Qwen-Image 2.1's control surface
    // needs, each of which must be INERT for a model that declares nothing.
    // ----------------------------------------------------------------------------------------

    #[test]
    fn ltx25_advanced_generation_controls_are_typed_and_fail_closed() {
        assert_eq!(requested_auto_duration(&JsonObject::new()).unwrap(), None);
        assert_eq!(
            requested_auto_duration(&payload(json!({ "autoDuration": false }))).unwrap(),
            None
        );
        assert_eq!(
            requested_auto_duration(&payload(json!({
                "autoDuration": true,
                "autoDurationMinSeconds": 2,
                "autoDurationMaxSeconds": 12.5
            })))
            .unwrap(),
            Some(VideoAutoDurationRange {
                min_seconds: 2.0,
                max_seconds: 12.5,
            })
        );
        for invalid in [
            json!({ "autoDuration": "yes" }),
            json!({ "autoDuration": true }),
            json!({
                "autoDuration": true,
                "autoDurationMinSeconds": 8,
                "autoDurationMaxSeconds": 4
            }),
            json!({
                "autoDuration": true,
                "autoDurationMinSeconds": 0,
                "autoDurationMaxSeconds": 4
            }),
        ] {
            assert!(requested_auto_duration(&payload(invalid)).is_err());
        }

        assert_eq!(
            requested_ltx25_vae_decoder(&JsonObject::new()).unwrap(),
            LTX25_VAE_DECODER_CONV
        );
        assert_eq!(
            requested_ltx25_vae_decoder(&payload(json!({ "vaeDecoder": "diffusion" }))).unwrap(),
            LTX25_VAE_DECODER_DIFFUSION
        );
        assert!(requested_ltx25_vae_decoder(&payload(json!({ "vaeDecoder": "fast" }))).is_err());

        assert_eq!(
            requested_temporal_upsample_rounds(&JsonObject::new()).unwrap(),
            0
        );
        assert_eq!(
            requested_temporal_upsample_rounds(&payload(json!({
                "temporalUpsampleRounds": 2
            })))
            .unwrap(),
            2
        );
        for invalid in [json!(3), json!(1.5), json!("1")] {
            assert!(requested_temporal_upsample_rounds(&payload(json!({
                "temporalUpsampleRounds": invalid
            })))
            .is_err());
        }
    }

    /// sc-26691. The three wire spellings round-trip through serde exactly as gen-core spells them,
    /// absent means `match`, and anything else is refused by name.
    #[test]
    fn reference_image_resize_mode_parses_the_three_spellings_and_defaults_to_match() {
        for mode in ReferenceImageResizeMode::ALL {
            assert_eq!(serde_json::to_value(mode).unwrap(), json!(mode.as_str()));
            assert_eq!(
                serde_json::from_value::<ReferenceImageResizeMode>(json!(mode.as_str())).unwrap(),
                mode
            );
            assert_eq!(
                requested_reference_image_resize_mode(&payload(json!({
                    "referenceImageResizeMode": mode.as_str()
                })))
                .unwrap(),
                Some(mode)
            );
        }
        assert_eq!(
            requested_reference_image_resize_mode(&JsonObject::new()).unwrap(),
            None
        );
        assert_eq!(
            effective_reference_image_resize_mode(None),
            ReferenceImageResizeMode::Match
        );
        assert_eq!(
            REFERENCE_IMAGE_RESIZE_MODE_LEGACY,
            ReferenceImageResizeMode::Diffusers
        );
        for invalid in [json!("MATCH"), json!("crop"), json!(null), json!(2048)] {
            let message = requested_reference_image_resize_mode(&payload(json!({
                "referenceImageResizeMode": invalid.clone()
            })))
            .unwrap_err();
            assert!(
                message.contains("advanced.referenceImageResizeMode"),
                "{invalid}: {message}"
            );
        }
    }

    fn stamped_mode(payload: &JsonObject) -> Option<&str> {
        payload["advanced"]
            .get(REFERENCE_IMAGE_RESIZE_MODE_KEY)
            .and_then(Value::as_str)
    }

    /// sc-26691. A FRESH MiniMax-H3 request is stamped with the engine default (`match`) when it
    /// names no mode, keeps a mode it names, is refused a misspelt one, and another family is
    /// refused the key outright and left otherwise untouched.
    #[test]
    fn a_fresh_h3_request_is_stamped_match_and_other_families_refuse_the_key() {
        let mut fresh = payload(json!({ "model": "minimax_h3_ref", "advanced": {} }));
        stamp_reference_image_resize_mode(&mut fresh, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT).unwrap();
        assert_eq!(stamped_mode(&fresh), Some("match"));

        let mut bare = payload(json!({ "model": "minimax_h3" }));
        stamp_reference_image_resize_mode(&mut bare, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT).unwrap();
        assert_eq!(stamped_mode(&bare), Some("match"), "{bare:?}");

        let mut named = payload(json!({
            "model": "minimax_h3_ref",
            "advanced": { "referenceImageResizeMode": "max", "referenceImageShortEdge": 1536 }
        }));
        stamp_reference_image_resize_mode(&mut named, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT).unwrap();
        assert_eq!(stamped_mode(&named), Some("max"));
        assert_eq!(named["advanced"]["referenceImageShortEdge"], json!(1536));

        let mut typo = payload(json!({
            "model": "minimax_h3_ref",
            "advanced": { "referenceImageResizeMode": "crop" }
        }));
        assert!(
            stamp_reference_image_resize_mode(&mut typo, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT)
                .unwrap_err()
                .contains("referenceImageResizeMode")
        );

        let mut wan = payload(json!({ "model": "wan_i2v", "advanced": { "steps": 30 } }));
        let before = wan.clone();
        stamp_reference_image_resize_mode(&mut wan, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT).unwrap();
        assert_eq!(wan, before, "no other family is stamped");
        let mut wan_with_key = payload(json!({
            "model": "wan_i2v",
            "advanced": { "referenceImageResizeMode": "match" }
        }));
        assert!(stamp_reference_image_resize_mode(
            &mut wan_with_key,
            REFERENCE_IMAGE_RESIZE_MODE_DEFAULT
        )
        .unwrap_err()
        .contains("not supported by wan_i2v"));
    }

    /// sc-26691, legacy replay. A MiniMax-H3 job that RENDERED before the key existed was rendered
    /// under the forced short edge, so its retry/duplicate resolves to `diffusers`; a record written
    /// since carries its own (stamped) mode, which the replay keeps; and a replay that only switched
    /// INTO the family from another model is a new request and takes `match`.
    #[test]
    fn legacy_h3_records_replay_as_diffusers_and_new_records_keep_their_mode() {
        let replay = |persisted: JsonObject, rendered: bool, changes: Value| {
            let changes = payload(changes);
            let mut merged = persisted.clone();
            merged.extend(changes.clone());
            stamp_replayed_reference_image_resize_mode(&mut merged, &persisted, rendered, &changes)
                .unwrap();
            stamped_mode(&merged).map(str::to_owned)
        };

        let legacy = payload(json!({
            "model": "minimax_h3_ref",
            "advanced": { "referenceImageShortEdge": 1536 }
        }));
        assert_eq!(
            replay_reference_image_resize_mode_default(&legacy, true),
            ReferenceImageResizeMode::Diffusers
        );
        assert_eq!(
            replay(legacy.clone(), true, json!({})).as_deref(),
            Some("diffusers")
        );
        assert_eq!(
            replay(legacy.clone(), true, json!({ "seed": 7 })).as_deref(),
            Some("diffusers")
        );
        // A legacy record with no `advanced` at all is still legacy.
        assert_eq!(
            replay(payload(json!({ "model": "minimax_h3" })), true, json!({})).as_deref(),
            Some("diffusers")
        );
        // An explicit mode in the replay's own changes wins over the legacy reading.
        assert_eq!(
            replay(
                legacy,
                true,
                json!({ "advanced": { "referenceImageResizeMode": "match" } })
            )
            .as_deref(),
            Some("match")
        );

        // A record written since: the creation boundary stamped it, and the replay keeps it.
        let mut fresh = payload(json!({ "model": "minimax_h3_ref", "advanced": {} }));
        stamp_reference_image_resize_mode(&mut fresh, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT).unwrap();
        assert_eq!(
            replay_reference_image_resize_mode_default(&fresh, true),
            ReferenceImageResizeMode::Match
        );
        assert_eq!(replay(fresh, true, json!({})).as_deref(), Some("match"));
        let max = payload(json!({
            "model": "minimax_h3_ref",
            "advanced": { "referenceImageResizeMode": "max" }
        }));
        assert_eq!(replay(max, true, json!({})).as_deref(), Some("max"));

        // Switching into the family from another model is a new request, not a legacy H3 record.
        let wan = payload(json!({ "model": "wan_i2v", "advanced": {} }));
        assert_eq!(
            replay(wan, true, json!({ "model": "minimax_h3_ref" })).as_deref(),
            Some("match")
        );

        // Switching OUT of the family drops the inherited mode rather than refusing a key the
        // caller never sent; restating it in `advanced` for another family is still refused.
        let h3 = payload(json!({
            "model": "minimax_h3",
            "advanced": { "referenceImageResizeMode": "match", "steps": 8 }
        }));
        let changes = payload(json!({ "model": "mochi_1" }));
        let mut merged = h3.clone();
        merged.extend(changes.clone());
        stamp_replayed_reference_image_resize_mode(&mut merged, &h3, true, &changes).unwrap();
        assert_eq!(merged["advanced"], json!({ "steps": 8 }));
        let changes = payload(json!({
            "model": "mochi_1",
            "advanced": { "referenceImageResizeMode": "match" }
        }));
        let mut merged = h3.clone();
        merged.extend(changes.clone());
        assert!(
            stamp_replayed_reference_image_resize_mode(&mut merged, &h3, true, &changes)
                .unwrap_err()
                .contains("not supported by mochi_1")
        );
    }

    /// sc-26691. An imported H3 checkpoint carries no `minimax_h3` id prefix; its resolved
    /// `modelManifestEntry` family is what makes it an H3 payload at every resize-mode boundary.
    #[test]
    fn an_imported_h3_checkpoint_is_an_h3_payload_at_every_resize_boundary() {
        let imported = || {
            payload(json!({
                "model": "singularity_fl2va_dense",
                "advanced": {},
                "modelManifestEntry": { "id": "singularity_fl2va_dense", "family": "minimax-h3" }
            }))
        };
        assert!(payload_is_minimax_h3(&imported()));
        let mut fresh = imported();
        stamp_reference_image_resize_mode(&mut fresh, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT).unwrap();
        assert_eq!(stamped_mode(&fresh), Some("match"));
        let mut named = imported();
        named["advanced"]["referenceImageResizeMode"] = json!("max");
        stamp_reference_image_resize_mode(&mut named, REFERENCE_IMAGE_RESIZE_MODE_DEFAULT)
            .expect("an imported H3 checkpoint accepts the key");
        let mut claimed = imported();
        assert!(stamp_claimed_reference_image_resize_mode(&mut claimed));
        assert_eq!(
            replay_reference_image_resize_mode_default(&imported(), true),
            ReferenceImageResizeMode::Diffusers
        );
        let other = payload(json!({
            "model": "singularity_sdxl",
            "modelManifestEntry": { "family": "sdxl" }
        }));
        assert!(!payload_is_minimax_h3(&other));
    }

    /// sc-26691, the upgrade window. A MiniMax-H3 job QUEUED before the upgrade reaches the claim
    /// unstamped; the worker that claims it now renders `match`, so the claim stamps `match` onto
    /// the persisted payload and the replay of that (now completed) job keeps `match` — never the
    /// legacy `diffusers`. An unstamped job that never rendered (failed or canceled before any claim)
    /// is not a legacy render either, and replays as `match`.
    #[test]
    fn a_pre_upgrade_queued_job_rendered_by_the_new_worker_replays_as_what_it_rendered() {
        let mut queued_before_upgrade = payload(json!({
            "model": "minimax_h3_ref",
            "advanced": { "referenceImageShortEdge": 1536 }
        }));
        assert!(stamp_claimed_reference_image_resize_mode(
            &mut queued_before_upgrade
        ));
        assert_eq!(stamped_mode(&queued_before_upgrade), Some("match"));
        assert_eq!(
            queued_before_upgrade["advanced"]["referenceImageShortEdge"],
            json!(1536)
        );
        // Idempotent, and a stamped or caller-named mode is never overwritten.
        assert!(!stamp_claimed_reference_image_resize_mode(
            &mut queued_before_upgrade
        ));
        let mut named = payload(json!({
            "model": "minimax_h3",
            "advanced": { "referenceImageResizeMode": "max" }
        }));
        assert!(!stamp_claimed_reference_image_resize_mode(&mut named));
        assert_eq!(stamped_mode(&named), Some("max"));
        // A bare H3 payload gains an `advanced` block; another family is untouched.
        let mut bare = payload(json!({ "model": "minimax_h3" }));
        assert!(stamp_claimed_reference_image_resize_mode(&mut bare));
        assert_eq!(stamped_mode(&bare), Some("match"));
        let mut wan = payload(json!({ "model": "wan_i2v", "advanced": {} }));
        assert!(!stamp_claimed_reference_image_resize_mode(&mut wan));
        assert_eq!(wan["advanced"], json!({}));

        // The completed, claim-stamped job replays as what it rendered.
        let changes = JsonObject::new();
        let mut merged = queued_before_upgrade.clone();
        stamp_replayed_reference_image_resize_mode(
            &mut merged,
            &queued_before_upgrade,
            true,
            &changes,
        )
        .unwrap();
        assert_eq!(stamped_mode(&merged), Some("match"));

        // An unstamped H3 record that never rendered: nothing to reproduce, today's default.
        let never_rendered = payload(json!({ "model": "minimax_h3_ref", "advanced": {} }));
        assert_eq!(
            replay_reference_image_resize_mode_default(&never_rendered, false),
            ReferenceImageResizeMode::Match
        );
    }

    /// sc-23402. `advanced.referenceImageShortEdge` is admitted over 1024..=2048 INCLUSIVE, refused
    /// (never clamped) outside it naming the field, the range and the value, and absent means the
    /// engine's own default — 2048, the value gen-core's
    /// `effective_reference_image_short_edge` resolves.
    #[test]
    fn reference_image_short_edge_is_admitted_inclusively_and_defaults_to_2048() {
        assert_eq!(REFERENCE_IMAGE_SHORT_EDGE_DEFAULT, 2048);
        assert_eq!(REFERENCE_IMAGE_SHORT_EDGE_MAX, 2048);
        assert_eq!(REFERENCE_IMAGE_SHORT_EDGE_MIN, 1024);
        assert_eq!(effective_reference_image_short_edge(None), 2048);
        assert_eq!(effective_reference_image_short_edge(Some(1024)), 1024);

        assert_eq!(
            requested_reference_image_short_edge(&JsonObject::new()).unwrap(),
            None
        );
        for admitted in [1024, 1536, 2048] {
            assert_eq!(
                requested_reference_image_short_edge(&payload(json!({
                    "referenceImageShortEdge": admitted
                })))
                .unwrap(),
                Some(admitted)
            );
        }
        for invalid in [
            json!(0),
            json!(1023),
            json!(2049),
            json!(1536.5),
            json!("1536"),
        ] {
            let message = requested_reference_image_short_edge(&payload(json!({
                "referenceImageShortEdge": invalid.clone()
            })))
            .expect_err("out of range or wrong type is refused, never clamped");
            assert!(
                message.contains("advanced.referenceImageShortEdge")
                    && message.contains("1024")
                    && message.contains("2048"),
                "{invalid} was refused without naming the field and range: {message}"
            );
        }
    }

    #[test]
    fn ltx_ic_lora_predicate_accepts_metadata_and_canonical_markers_only() {
        for lora in [
            json!({ "icLora": true }),
            json!({ "conditioningRole": "ic-lora" }),
            json!({ "source": { "file": "ltx-2-3-ic-camera.safetensors" } }),
            json!("community_ic_lora_v2"),
        ] {
            assert!(lora_looks_like_ltx_ic_lora(&lora), "{lora}");
        }
        assert!(!loras_contain_ltx_ic_lora(&[json!({
            "id": "ordinary-ltx-style",
            "source": { "file": "cinematic.safetensors" }
        })]));
        assert!(loras_contain_ltx_ic_lora(&[
            json!({ "id": "ordinary-ltx-style" }),
            json!({ "isIcLora": true }),
        ]));
    }

    #[test]
    fn defaults_when_payload_is_minimal() {
        let request = VideoRequest::from_payload(&payload(json!({ "projectId": "proj_1" })));
        assert_eq!(request.project_id, "proj_1");
        assert_eq!(request.mode, "image_to_video");
        assert_eq!(request.model, "ltx_2_3");
        assert_eq!(request.duration, 6.0);
        assert!(!request.duration_was_explicit);
        assert_eq!(request.fps, 25);
        assert_eq!(request.width, 768);
        assert_eq!(request.height, 512);
        assert_eq!(request.quality, "balanced");
        assert_eq!(request.replacement_mode, "face_only");
        assert!(request.seed.is_none());
        assert!(request.loras.is_empty());
        assert!(request.advanced.is_empty());
        assert!(request.source_asset_id.is_none());
        // sc-6139: starting-image fit defaults to crop (never stretch), like images.
        assert_eq!(request.fit_mode, "crop");
    }

    #[test]
    fn video_request_records_whether_duration_was_explicit() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "proj_1",
            "duration": 7.5
        })));
        assert_eq!(request.duration, 7.5);
        assert!(request.duration_was_explicit);
    }

    /// The flag must mean the same thing `resolve_duration` means: a numeric **string** is a
    /// length the caller named (the `safe_float` contract), so the flag has to agree with the
    /// value the parse actually resolved. Reading `as_f64` alone said "not explicit" while
    /// `duration` carried the caller's 7.5 — LTX-2.5 would then re-predict a duration the caller
    /// had chosen.
    #[test]
    fn a_string_duration_is_explicit_and_resolves_to_its_value() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "proj_1",
            "duration": " 7.5 "
        })));
        assert_eq!(request.duration, 7.5);
        assert!(request.duration_was_explicit);
    }

    /// The other direction: a value the parse cannot read falls back to the default, so the flag
    /// must say the caller named nothing. `null` / garbage / non-finite all take the fallback.
    #[test]
    fn an_unreadable_duration_is_not_explicit() {
        for unreadable in [json!(null), json!("banana"), json!("NaN"), json!("inf")] {
            let request = VideoRequest::from_payload(&payload(json!({
                "projectId": "proj_1",
                "duration": unreadable
            })));
            assert_eq!(request.duration, 6.0, "{unreadable} should fall back");
            assert!(
                !request.duration_was_explicit,
                "{unreadable} is not a duration the caller named"
            );
        }
    }

    /// The worker's video admission funnel reads the catalog model id **before** the request is
    /// parsed, so it must resolve exactly what the parse resolves. A present-but-empty `model` is
    /// the case where a hand-rolled `payload.get("model").and_then(as_str).unwrap_or("ltx_2_3")`
    /// diverged: it kept `""` while `from_payload` resolved `ltx_2_3`, and the two ids grade
    /// different families through `video_admission_surface` (sc-18814 review).
    #[test]
    fn the_admission_model_id_resolves_exactly_as_the_parse_does() {
        for raw in [
            json!({ "projectId": "p" }),
            json!({ "projectId": "p", "model": "" }),
            json!({ "projectId": "p", "model": "   " }),
            json!({ "projectId": "p", "model": 7 }),
        ] {
            let payload = payload(raw.clone());
            assert_eq!(
                payload_model_id(&payload),
                DEFAULT_MODEL,
                "an absent / empty / whitespace / non-string model resolves to the default: {raw}"
            );
            assert_eq!(
                payload_model_id(&payload),
                VideoRequest::from_payload(&payload).model,
                "the funnel's id and the parse's id must never differ: {raw}"
            );
        }

        // A real id survives untouched (trimmed), so the assertions above are not satisfied by a
        // function that always returns the default.
        let named = payload(json!({ "projectId": "p", "model": " wan_2_2 " }));
        assert_eq!(payload_model_id(&named), "wan_2_2");
        assert_eq!(
            payload_model_id(&named),
            VideoRequest::from_payload(&named).model
        );
    }

    #[test]
    fn the_admission_mode_resolves_exactly_as_the_parse_does() {
        for raw in [
            json!({ "projectId": "p" }),
            json!({ "projectId": "p", "mode": "" }),
            json!({ "projectId": "p", "mode": "   " }),
            json!({ "projectId": "p", "mode": 7 }),
            json!({ "projectId": "p", "mode": " text_to_video " }),
            json!({ "projectId": "p", "mode": "first_last_frame" }),
        ] {
            let payload = payload(raw.clone());
            assert_eq!(
                payload_video_mode(&payload),
                VideoRequest::from_payload(&payload).mode,
                "the funnel's mode and the parse's mode must never differ: {raw}"
            );
        }
    }

    #[test]
    fn normalizes_fit_mode_like_images() {
        let pad = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "mode": "image_to_video", "fitMode": "pad"
        })));
        assert_eq!(pad.fit_mode, "pad");

        // Case-insensitive, same normalizer as ImageRequest.
        let stretch = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "fitMode": "Stretch"
        })));
        assert_eq!(stretch.fit_mode, "stretch");

        // Unknown / blank coerce back to the crop default.
        let bogus = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "fitMode": "nonsense"
        })));
        assert_eq!(bogus.fit_mode, "crop");
    }

    #[test]
    fn clamps_duration_fps_and_dimensions() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "duration": 99, "fps": 999, "width": 99999, "height": 100
        })));
        assert_eq!(request.duration, 30.0);
        assert_eq!(request.fps, 60);
        // 1920 is already a multiple of 32; 100 clamps to 256.
        assert_eq!(request.width, 1920);
        assert_eq!(request.height, 256);

        let low = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "duration": 0, "fps": 0
        })));
        assert_eq!(low.duration, 1.0);
        assert_eq!(low.fps, 1);
    }

    #[test]
    fn floors_dimensions_to_multiple_of_32_by_default() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "width": 1000, "height": 543
        })));
        // 1000 -> 992 (31*32), 543 -> 512 (16*32).
        assert_eq!(request.width, 992);
        assert_eq!(request.height, 512);

        // A manifest entry that does NOT declare the limit keeps the 32 default. This is
        // still the shipped case for the two models whose engines genuinely need 32 —
        // wan_2_2 (TI2V-5B) and scail2_14b — so the default path stays live and covered.
        // Only models that *declare* `requiresDimensionsMultipleOf` move off it.
        let undeclared = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "wan_2_2", "width": 848, "height": 480,
            "modelManifestEntry": { "family": "wan-video", "limits": { "resolutions": ["832x480"] } }
        })));
        assert_eq!((undeclared.width, undeclared.height), (832, 480));
    }

    /// sc-12305 — the silent failure that justifies rejecting a generation job on the
    /// generic `POST /api/v1/jobs`.
    ///
    /// That route enqueues `type` + payload verbatim, resolving no manifest entry (only the
    /// typed `/api/v1/video/jobs` and `/api/v1/image/jobs` do). With the entry absent,
    /// `dimension_multiple_of` misses `requiresDimensionsMultipleOf` and falls back to 32,
    /// so Mochi's native — and only trained — 848x480 bucket renders as 832x480. The engine
    /// never catches it: `832 % 16 == 0` satisfies its own ÷16 check, so there is no error,
    /// just off-bucket inference.
    ///
    /// This pins the *reason* the API guard exists. It is deliberately asserted here, at the
    /// geometry, rather than only at the route: if a future change ever makes an absent entry
    /// safe (a distinguishable absent-vs-unknown signal — sc-12304), this test goes RED and
    /// the guard can be revisited on evidence instead of belief.
    #[test]
    fn mochi_without_manifest_entry_silently_loses_its_native_bucket() {
        let no_entry = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "width": 848, "height": 480,
        })));
        assert_eq!(
            (no_entry.width, no_entry.height),
            (832, 480),
            "an absent modelManifestEntry must still be the ÷32 fallback — if this changed, \
             the sc-12305 API guard's premise changed with it"
        );
        // Silent, not loud: the engine's own divisibility check passes on the rewritten size.
        assert_eq!(no_entry.width % 16, 0);

        // The same payload through a typed route — which resolves the entry — keeps 848.
        let with_entry = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "width": 848, "height": 480,
            "modelManifestEntry": { "family": "mochi", "limits": { "requiresDimensionsMultipleOf": 16 } }
        })));
        assert_eq!((with_entry.width, with_entry.height), (848, 480));
    }

    #[test]
    fn honors_manifest_dimension_multiple_so_mochi_keeps_848() {
        // 848 % 32 == 16, so the blanket 32 floor silently rewrote Mochi's ONLY trained
        // bucket to 832x480 — and 832 % 16 == 0, so the engine's ÷16 check passed and the
        // off-bucket render went unnoticed. The manifest's `requiresDimensionsMultipleOf: 16`
        // now preserves it.
        let mochi = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "width": 848, "height": 480,
            "modelManifestEntry": { "family": "mochi", "limits": { "requiresDimensionsMultipleOf": 16 } }
        })));
        assert_eq!((mochi.width, mochi.height), (848, 480));

        // The portrait bucket too.
        let portrait = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "width": 480, "height": 848,
            "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 16 } }
        })));
        assert_eq!((portrait.width, portrait.height), (480, 848));

        // An explicitly declared 32 is identical to the default path.
        let declared_32 = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "scail2_14b", "width": 1000, "height": 543,
            "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 32 } }
        })));
        assert_eq!((declared_32.width, declared_32.height), (992, 512));

        // 16 is a smaller floor, not a bypass: off-lattice input still floors.
        let odd = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "width": 855, "height": 489,
            "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 16 } }
        })));
        assert_eq!((odd.width, odd.height), (848, 480));
    }

    /// sc-12294: the floor is per-engine, and a declared value can be looser OR stricter
    /// than the 32 default. Each case below mirrors the stride derived from that engine's
    /// own constraint, so the advertised bucket is what actually renders.
    #[test]
    fn declared_multiple_honors_each_engines_true_stride() {
        // --- 16: bernini renders through a Wan2.2-T2V-A14B snapshot (patch 2 × vae_stride
        // 8). Its OWN default bucket, 848x480, used to floor to 832x480 under the blanket
        // 32 — silently, because 832 % 16 == 0 passed the engine's own check.
        let bernini = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "bernini", "width": 848, "height": 480,
            "modelManifestEntry": { "family": "bernini", "limits": { "requiresDimensionsMultipleOf": 16 } }
        })));
        assert_eq!((bernini.width, bernini.height), (848, 480));

        // The grid-16 14B family (bernini + the Wan trio) renders TRUE 720p: `720 = 45·16` is on
        // its lattice and `1280×720 = 921,600` is exactly its area cap (upstream's own
        // `MAX_AREA_CONFIGS` for t2v/i2v-A14B and vace-14B). It must survive the ÷16 floor AND the
        // area fit untouched. This bucket was previously advertised at 1280x704 — the TI2V-5B's
        // geometry — because the cap wrongly carried the 5B's 901,120 (sc-12308).
        for model in [
            "bernini",
            "wan_2_2_t2v_14b",
            "wan_2_2_i2v_14b",
            "wan_2_2_vace_fun_14b",
        ] {
            let req = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": model, "width": 1280, "height": 720,
                "modelManifestEntry": { "limits": {
                    "requiresDimensionsMultipleOf": 16, "maxPixels": 921_600
                } }
            })));
            assert_eq!(
                (req.width, req.height),
                (1280, 720),
                "{model} must render its canonical 720p as asked, not refit it"
            );
            assert!(
                (req.width as usize) * (req.height as usize) <= 1280 * 720,
                "{model} bucket must fit MAX_AREA_14B"
            );

            // Every A14B advertised bucket is ÷32, so the at-cap check above holds under
            // either floor. What the declared 16 actually buys is a CUSTOM dim below the
            // cap: 848 survives at ÷16 and would be cut to 832 at ÷32. This is the
            // assertion that makes the declaration load-bearing for the Wan trio.
            let custom = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": model, "width": 848, "height": 480,
                "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 16 } }
            })));
            assert_eq!(
                (custom.width, custom.height),
                (848, 480),
                "{model} declares 16, so a custom 848x480 must not be cut to 832"
            );
        }

        // --- 64: ltx hard-errors below ÷64 (stage-1 runs at //2//32) and svd's UNet needs
        // VAE 8× × 8×. A declared 32 was too LOOSE — 736 is ÷32 but the engine rejects it.
        // 64 floors it onto the lattice the engine actually accepts.
        for model in ["ltx_2_3", "ltx_2_3_eros", "ltx_2_5", "svd"] {
            let req = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": model, "width": 1280, "height": 736,
                "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 64 } }
            })));
            assert_eq!(
                (req.width, req.height),
                (1280, 704),
                "{model} must floor 736 -> 704"
            );
            assert_eq!(req.height % 64, 0, "{model} must land on the ÷64 lattice");
        }

        // Each model's advertised buckets are fixed points under its own stride — that is
        // the whole invariant sc-12294 restores: what is advertised is what renders.
        for (model, multiple, buckets) in [
            (
                "bernini",
                16,
                vec![(848, 480), (480, 848), (1280, 704), (704, 1280)],
            ),
            (
                "wan_2_2_t2v_14b",
                16,
                vec![(832, 480), (480, 832), (1280, 704), (704, 1280)],
            ),
            (
                "wan_2_2_i2v_14b",
                16,
                vec![(832, 480), (480, 832), (1280, 704), (704, 1280)],
            ),
            (
                "wan_2_2_vace_fun_14b",
                16,
                vec![(832, 480), (480, 832), (1280, 704), (704, 1280)],
            ),
            (
                "ltx_2_3",
                64,
                vec![(768, 512), (512, 768), (640, 640), (1280, 704), (704, 1280)],
            ),
            (
                "ltx_2_5",
                64,
                vec![(768, 512), (512, 768), (640, 640), (1280, 704), (704, 1280)],
            ),
            ("svd", 64, vec![(1024, 576), (576, 1024)]),
            // Genuinely-32 engines: the advertisement was corrected to the 704 they render.
            ("wan_2_2", 32, vec![(832, 480), (1280, 704), (704, 1280)]),
            (
                "scail2_14b",
                32,
                vec![(832, 480), (480, 832), (1280, 704), (704, 1280)],
            ),
        ] {
            for (w, h) in buckets {
                let req = VideoRequest::from_payload(&payload(json!({
                    "projectId": "p", "model": model, "width": w, "height": h,
                    "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": multiple } }
                })));
                assert_eq!(
                    (req.width, req.height),
                    (w, h),
                    "{model} advertises {w}x{h}; it must render {w}x{h}"
                );
            }
        }
    }

    /// Every video model in the SHIPPED `builtin.models.jsonc`, keyed by id, with the geometry
    /// its ENGINE actually enforces — derived from the runtime source, NOT read back from the
    /// manifest. That independence is the whole point: this table is the expectation, the
    /// manifest is the thing under test, so a manifest edit that drifts from engine truth
    /// fails here instead of shipping.
    ///
    /// `multiple` — the divisibility the engine checks (`is_multiple_of` on candle,
    /// `align_dim` rounding on mlx). `None` = declares nothing, inherits the 32 default.
    /// `max_pixels` — the engine's area cap; `None` = neither backend caps, so the manifest
    /// must NOT invent one.
    ///
    /// **The backends now agree** — sc-12308 reconciled them, so the table is simply each
    /// engine's cap rather than the stricter of two answers. Both measure the same rendered,
    /// lattice-aligned geometry and reject it when it exceeds that cap. The relevant validation
    /// paths are candle's Wan `validate` methods, Bernini's `validate_bernini_geometry`, and
    /// SCAIL-2's `reject_over_area`; mlx validation reaches `reject_over_area`,
    /// `validate_bernini_geometry`, or SCAIL-2's `reject_unrenderable_geometry` →
    /// `reject_over_area_dims`.
    ///
    /// Before that they disagreed three ways on one manifest entry, and the table had to carry
    /// the strictest: mlx T2V/VACE/bernini/scail2 were **uncapped**, mlx I2V/5B **silently
    /// refit** (1280×720 → 1264×704, off every advertised bucket), and candle **hard-errored**
    /// — except candle's own 5B, which had no area check at all and ran to an opaque OOM. The
    /// values themselves were wrong too: the whole 14B family carried the TI2V-5B's 901,120.
    /// * `ltx_2_3` / `ltx_2_3_eros` / `ltx_2_5` / `svd` / `mochi_1` — no
    ///   `maxPixels`-expressible area cap in
    ///   either backend, so no cap is declared. Not literally "no checks": candle-LTX caps
    ///   **latent tokens** through `config::max_latent_tokens` (`t_lat·h_lat·w_lat > 131_072`), which
    ///   is proportional to `frames × w × h`. That is a frames×area constraint and therefore
    ///   outside `maxPixels`' scope — `maxPixels` is a pure per-frame area budget with no frame
    ///   term, so no value of it could express this cap without either under- or over-constraining
    ///   at some duration. It is also unreachable within the advertised duration/fps limits (the
    ///   worst advertised case, 15s at 30fps and 1280×704, is ~25k of the 131,072 tokens), and
    ///   candle-LTX registers `ltx_2_3_distilled` — a different id from these entries. Frame-count
    ///   shaping is the sibling lever (cf. mochi's 6k+1 rule, sc-11993); if an LTX request ever
    ///   needs to honor this cap it belongs there, not in `maxPixels`.
    const ENGINE_GEOMETRY: &[(&str, Option<u32>, Option<u64>)] = &[
        ("ltx_2_3", Some(64), None),
        ("ltx_2_3_eros", Some(64), None),
        ("ltx_2_5", Some(64), None),
        ("svd", Some(64), None),
        // The 5B keeps 901,120 — upstream gives `ti2v-5B` exactly `1280*704` / `704*1280`, and its
        // z48 VAE's 32-px grid is why 704, not 720, is its real 720p.
        ("wan_2_2", None, Some(901_120)),
        // The 14B family carries upstream's own `1280*720` = 921,600 budget (sc-12308). It was
        // 901,120 here only because the engine constant had borrowed the 5B's number.
        ("wan_2_2_t2v_14b", Some(16), Some(921_600)),
        ("wan_2_2_i2v_14b", Some(16), Some(921_600)),
        ("wan_2_2_vace_fun_14b", Some(16), Some(921_600)),
        ("bernini", Some(16), Some(921_600)),
        // SCAIL-2 shares the 14B cap, but its buckets stay 704-tall for an unrelated reason: its
        // own `DIM_ALIGN = 32` tiling grid (mlx-gen-scail2/src/generate.rs:73) — NOT the VAE stride
        // — so 720 is off ITS lattice even though the area now fits.
        ("scail2_14b", None, Some(921_600)),
        // Krea Realtime 14B (epic 8431) renders on the Wan-14B ÷16 lattice — its z16 Wan 2.1 VAE's
        // 8px spatial stride × the DiT's patch 2 (`mlx-gen-krea-realtime/src/t2v.rs` derives the
        // latent size as `pixels / SPATIAL_STRIDE` and then requires the patch to divide it; the
        // descriptor's `min_size: 16` agrees) — but it declares NO area cap: unlike the
        // wan/bernini/scail2 engines it has no `reject_over_area`, and gen-core's
        // `validate_request` has no area term either. Only each EDGE is bounded
        // (`max_size: 1280`). So `None` here is the load-bearing half: the manifest must not
        // borrow the 14B family's 921,600 just because the backbone is a Wan 14B.
        ("krea_realtime_14b", Some(16), None),
        // MiniMax-H3 (epic 17137, sc-17158), both partitions. `SIZE_MULTIPLE = 32` — the VAE's 16x
        // spatial stride times the DiT's width patch 2 — which core's default floor already
        // matches, so `None` here is a DECLARATION that the manifest must stay silent: writing 32
        // into `limits.requiresDimensionsMultipleOf` would read as a per-model choice when it is
        // the blanket (the same reason wan_2_2 and scail2_14b declare nothing).
        //
        // `CANVAS_MAX_PIXELS` = 1,032,192 = 768x1344 IS enforced, and as an AREA budget rather than
        // a per-edge one: `Capabilities::max_size` bounds each edge independently, so before
        // sc-17152 wired the area check a 1344x1344 request passed everything at 1.75x the
        // checkpoint's budget. A cap is declared here because the engine has one.
        ("minimax_h3", None, Some(1_032_192)),
        ("minimax_h3_ref", None, Some(1_032_192)),
    ];

    /// sc-12294 — the invariant this story exists to establish, asserted against the REAL
    /// manifest bytes rather than inline literals: **what a video model advertises is what it
    /// renders, and everything it advertises is legal on its engine.**
    ///
    /// The earlier revision of this suite hardcoded the manifest values it claimed to verify
    /// (`"limits": { "requiresDimensionsMultipleOf": 16 }` written straight into the payload),
    /// so it only re-tested `normalized_dimensions`' arithmetic — reverting bernini's manifest
    /// declaration to 32 (restoring the original sc-12294 bug) left the whole suite GREEN.
    /// This test loads the shipped manifest and checks it against [`ENGINE_GEOMETRY`], so that
    /// mutation is RED.
    #[test]
    fn shipped_manifest_matches_each_engines_real_geometry() {
        let models = builtin_video_models();
        assert_eq!(
            models.len(),
            ENGINE_GEOMETRY.len(),
            "a video model was added/removed; derive its stride + area cap from its engine \
             source and add it to ENGINE_GEOMETRY — do not blanket-apply"
        );

        for (id, want_multiple, want_max_pixels) in ENGINE_GEOMETRY {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))
                .unwrap_or_else(|| panic!("{id} present in builtin.models.jsonc"))
                .as_object()
                .expect("model entry object");
            let limits = entry
                .get("limits")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{id} has limits"));

            // 1. The manifest declares exactly the stride the engine enforces.
            let declared = limits
                .get("requiresDimensionsMultipleOf")
                .and_then(Value::as_u64)
                .map(|m| m as u32);
            assert_eq!(
                declared, *want_multiple,
                "{id}: manifest stride disagrees with its engine's divisibility check"
            );
            // ...and the effective floor is what the geometry will actually apply.
            assert_eq!(
                dimension_multiple_of(entry),
                want_multiple.unwrap_or(DEFAULT_DIMENSION_MULTIPLE),
                "{id}: effective dimension multiple"
            );

            // 2. The manifest declares an area cap exactly where an engine has one. A model
            //    with no engine cap must not invent one.
            assert_eq!(
                limits.get("maxPixels").and_then(Value::as_u64),
                *want_max_pixels,
                "{id}: manifest area cap disagrees with its engine's max-area check"
            );
            assert_eq!(
                max_pixels_of(entry),
                *want_max_pixels,
                "{id}: effective max pixels"
            );

            // 3. Every advertised bucket AND the shipped default is a FIXED POINT of the
            //    geometry — advertise 848x480 and 848x480 is what renders — and fits the cap.
            let buckets = limits
                .get("resolutions")
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("{id} advertises resolutions"));
            let default_res = entry
                .get("defaults")
                .and_then(Value::as_object)
                .and_then(|d| d.get("resolution"))
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{id} has a default resolution"));
            assert!(
                buckets.iter().any(|b| b.as_str() == Some(default_res)),
                "{id}: default {default_res} is not one of its advertised buckets"
            );

            for advertised in buckets
                .iter()
                .map(|b| b.as_str().expect("resolution is a string"))
                .chain(std::iter::once(default_res))
            {
                let (w, h) = advertised
                    .split_once('x')
                    .map(|(w, h)| (w.parse::<u32>().unwrap(), h.parse::<u32>().unwrap()))
                    .unwrap_or_else(|| panic!("{id}: malformed resolution {advertised}"));

                let request = VideoRequest::from_payload(&payload(json!({
                    "projectId": "p", "model": *id, "width": w, "height": h,
                    "modelManifestEntry": Value::Object(entry.clone()),
                })));
                assert_eq!(
                    (request.width, request.height),
                    (w, h),
                    "{id} advertises {advertised}; it must render {advertised}"
                );
                if let Some(cap) = want_max_pixels {
                    assert!(
                        (w as u64) * (h as u64) <= *cap,
                        "{id}: advertised {advertised} exceeds its engine's area cap {cap}"
                    );
                }
            }
        }
    }

    /// sc-12297 — the same invariant as [`shipped_manifest_matches_each_engines_real_geometry`],
    /// on the temporal axis: **what a video model advertises is what it will render.** Asserted
    /// against the REAL manifest bytes, because `hardMaxDuration` spent its whole existence with
    /// ten declarations and zero readers — a suite that hardcoded the caps it claimed to check
    /// would re-test `duration_limit_error`'s `>` and notice nothing.
    ///
    /// The table is derived from the shipped `limits.durations` dropdown, not copied from
    /// `hardMaxDuration` — that independence is what makes the `cap == max(durations)` assertion
    /// below a real check rather than a tautology.
    const DURATION_LIMITS: &[(&str, f32)] = &[
        ("ltx_2_3", 15.0),
        ("ltx_2_3_eros", 15.0),
        ("ltx_2_5", 15.0),
        ("svd", 4.0),
        ("wan_2_2", 8.0),
        ("wan_2_2_t2v_14b", 5.0),
        ("wan_2_2_i2v_14b", 5.0),
        ("wan_2_2_vace_fun_14b", 5.0),
        ("bernini", 5.0),
        ("scail2_14b", 5.0),
        // Krea Realtime's 5 s ceiling is a STABILITY bound, not a memory one: the shipped
        // checkpoint runs `sink_size = 0`, so a bounded-window AR clip drifts as it lengthens
        // (sc-15127). 5 s = 10 AR blocks, just past the reference driver's 9-block example.
        ("krea_realtime_14b", 5.0),
        // H3 exposes 481 frames at 24 fps: the first lattice rung at or above twenty seconds.
        ("minimax_h3", 20.0417),
        ("minimax_h3_ref", 20.0417),
    ];

    #[test]
    fn shipped_manifest_duration_caps_admit_everything_they_advertise() {
        let models = builtin_video_models();
        assert_eq!(
            models.len(),
            DURATION_LIMITS.len(),
            "a video model was added/removed; declare its hardMaxDuration and add it to \
             DURATION_LIMITS — an undeclared cap is silently NO cap"
        );

        for (id, want_cap) in DURATION_LIMITS {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))
                .unwrap_or_else(|| panic!("{id} present in builtin.models.jsonc"))
                .as_object()
                .expect("model entry object");
            let limits = entry
                .get("limits")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{id} has limits"));

            // 1. Every video model DECLARES a cap, and core reads exactly it. `None` here is the
            //    sc-12297 bug itself — an absent key means "no cap", which is how a 30 s request
            //    reached every one of these models.
            assert_eq!(
                hard_max_duration(entry),
                Some(*want_cap),
                "{id}: effective hard max duration"
            );

            let buckets: Vec<f64> = limits
                .get("durations")
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("{id} advertises durations"))
                .iter()
                .map(|d| {
                    d.as_f64()
                        .unwrap_or_else(|| panic!("{id}: non-numeric duration"))
                })
                .collect();
            let default_duration = entry
                .get("defaults")
                .and_then(Value::as_object)
                .and_then(|d| d.get("duration"))
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{id} has a default duration"));

            // 2. THE UI-PARITY INVARIANT, and the reason this change is safe to ship: the cap is
            //    exactly the top of the advertised dropdown, for all ten models. The web UI bounds
            //    duration via `limits.durations` (VideoStudio.jsx:894), so enforcing the cap cannot
            //    reject a single request the studio is capable of sending — it rejects only what
            //    the raw API / MCP / preset-replay paths send past the advertisement. A model whose
            //    cap sat BELOW its own dropdown would start rejecting its own UI, which is what
            //    this assertion exists to catch before it ships.
            let advertised_max = buckets.iter().copied().fold(f64::MIN, f64::max);
            // Compare at the f32 precision the request contract reads, as with the floor below.
            assert_eq!(
                *want_cap, advertised_max as f32,
                "{id}: hardMaxDuration must equal the top of its advertised durations — a lower \
                 cap rejects the model's own dropdown; a higher one advertises less than it allows"
            );

            // 3. FIXED POINT: every advertised bucket and the shipped default are ADMITTED.
            //    Advertise 5s and 5s renders — the cap is `>`, so an at-cap request passes.
            for advertised in buckets
                .iter()
                .copied()
                .chain(std::iter::once(default_duration))
            {
                assert_eq!(
                    duration_limit_error(id, advertised as f32, entry),
                    None,
                    "{id} advertises {advertised}s; the cap must admit it"
                );
            }

            // 4. MUTATION CHECK: the cap actually rejects something. Without this, a cap read as
            //    `None` (the shipped bug) or a neutered `>` passes every assertion above.
            let over = *want_cap + 0.5;
            let message = duration_limit_error(id, over, entry).unwrap_or_else(|| {
                panic!("{id}: {over}s is past the {want_cap}s cap and must be rejected")
            });
            assert!(message.contains(id), "{id}: names the model: {message}");
        }
    }

    /// sc-8444 (epic 8431) — Krea Realtime's advertised fps + durations must land on its
    /// AUTOREGRESSIVE BLOCK lattice, and that is why it ships at 24 fps.
    ///
    /// The engine renders `num_frames_per_block = 3` LATENT frames per autoregressive block, and its
    /// z16 Wan VAE makes a clip's latent count `(frames - 1) / 4 + 1` (core floors an off-lattice
    /// request to `4k + 1` via [`wan_frame_count`]). So a whole number of blocks needs that latent
    /// count to be a multiple of 3.
    ///
    /// At 24 fps — the model's own cadence, per its reference driver's `export_to_video(..., fps=24)`
    /// — `wan_frame_count(24·d) = 24d − 3 = 12·(2d) − 3` for every integer `d`, i.e. exactly `2d`
    /// blocks, with no partial trailing block: 2 s → 45 frames / 4 blocks, 3 s → 69 / 6, 4 s → 93 / 8,
    /// 5 s → 117 / 10.
    ///
    /// DISCRIMINATING, which is the point — the rehost's emitted `config.json` inherits Wan's
    /// `sample_fps: 16`, and adopting it would pass a "does the manifest say something" check while
    /// putting half the dropdown off-lattice (at 16 fps, 4 s → 61 frames → 16 latent frames → 5
    /// blocks plus a 1-frame remainder). This test fails on that value, and on 16 appearing in the
    /// advertised `fps` menu at all.
    #[test]
    fn krea_realtime_durations_are_on_the_ar_block_lattice() {
        /// The engine's `num_frames_per_block` (`mlx-gen-krea-realtime` `config.rs`, from the
        /// reference `modular_model_index.json`). Latent frames per autoregressive block.
        const FRAMES_PER_BLOCK: u32 = 3;

        let models = builtin_video_models();
        let entry = models
            .iter()
            .find(|m| m.get("id").and_then(Value::as_str) == Some("krea_realtime_14b"))
            .expect("krea_realtime_14b present in builtin.models.jsonc")
            .as_object()
            .expect("model entry object");
        let limits = entry
            .get("limits")
            .and_then(Value::as_object)
            .expect("krea_realtime_14b has limits");

        // Exactly one advertised cadence, and it is the model's, not the config's.
        let fps: Vec<u64> = limits
            .get("fps")
            .and_then(Value::as_array)
            .expect("krea_realtime_14b advertises fps")
            .iter()
            .map(|f| f.as_u64().expect("integer fps"))
            .collect();
        assert_eq!(
            fps,
            vec![24],
            "Krea Realtime is a 24 fps model; the rehost's config.json carries Wan's inherited 16 \
             and must NOT be adopted here"
        );
        let default_fps = entry
            .get("defaults")
            .and_then(Value::as_object)
            .and_then(|d| d.get("fps"))
            .and_then(Value::as_u64)
            .expect("krea_realtime_14b has a default fps");
        assert_eq!(
            default_fps, 24,
            "the shipped default must be the one advertised cadence"
        );

        // `limits.fps` is BINDING (the API and worker reject an off-menu request), so this is also
        // the assertion that 16 fps cannot reach the engine.
        assert_eq!(allowed_fps(entry), Some(vec![24]));
        assert!(
            fps_limit_error("krea_realtime_14b", 16, entry).is_some(),
            "16 fps must be rejected — it is Wan's cadence, not Krea Realtime's"
        );
        assert_eq!(fps_limit_error("krea_realtime_14b", 24, entry), None);

        let durations: Vec<f64> = limits
            .get("durations")
            .and_then(Value::as_array)
            .expect("krea_realtime_14b advertises durations")
            .iter()
            .map(|d| d.as_f64().expect("numeric duration"))
            .collect();
        let default_duration = entry
            .get("defaults")
            .and_then(Value::as_object)
            .and_then(|d| d.get("duration"))
            .and_then(Value::as_f64)
            .expect("krea_realtime_14b has a default duration");
        assert!(
            durations.contains(&default_duration),
            "the default duration must be one of the advertised buckets"
        );

        for duration in durations.iter().copied().chain([default_duration]) {
            let raw = (duration * default_fps as f64).round() as u32;
            let frames = wan_frame_count(raw);
            // The z16 VAE lattice core already enforces...
            assert_eq!(
                (frames - 1) % 4,
                0,
                "{duration}s → {frames} frames must satisfy the Wan 4k+1 rule"
            );
            // ...and the AR block lattice this model adds on top of it.
            let latent_frames = (frames - 1) / 4 + 1;
            assert_eq!(
                latent_frames % FRAMES_PER_BLOCK,
                0,
                "{duration}s at {default_fps}fps → {frames} frames → {latent_frames} latent \
                 frames, which is not a whole number of {FRAMES_PER_BLOCK}-frame autoregressive \
                 blocks; the trailing partial block renders frames the clip then trims"
            );
            // The closed form the fps choice rests on: `24d − 3 = 12·(2d) − 3`.
            assert_eq!(frames, 24 * (duration as u32) - 3);
            assert_eq!(latent_frames / FRAMES_PER_BLOCK, 2 * duration as u32);
        }

        // MUTATION CHECK: the lattice is a real constraint, not something every cadence satisfies.
        // At Wan's inherited 16 fps the same dropdown goes off-lattice, so a future edit that
        // "harmonizes" the fps with the sibling Wan entries cannot pass the loop above.
        let off_lattice = durations
            .iter()
            .copied()
            .filter(|duration| {
                let frames = wan_frame_count((duration * 16.0).round() as u32);
                !((frames - 1) / 4 + 1).is_multiple_of(FRAMES_PER_BLOCK)
            })
            .count();
        assert!(
            off_lattice > 0,
            "the 24fps choice must be load-bearing: at 16fps some advertised duration has to fall \
             off the AR block lattice, else this test proves nothing"
        );
    }

    /// Re-derive the supported frame set from H3's temporal lattice and the extended duration policy.
    /// The Wan lattice differs, so a mistaken shared-family fallback is detectable.
    #[test]
    fn minimax_h3_lattice_is_seventeen_n_plus_five_not_four_k_plus_one() {
        let derived: Vec<u32> = (124..=481)
            .filter(|frames| (frames - 5) % 17 == 0)
            .collect();
        assert_eq!(MINIMAX_H3_LEGAL_FRAME_COUNTS.as_slice(), derived.as_slice());
        assert_eq!(derived.len(), 22);
        assert_eq!((derived[0], *derived.last().unwrap()), (124, 481));
        assert!(derived.iter().any(|frames| frames % 4 != 1));
        assert_eq!(MINIMAX_H3_MIN_DURATION, 124.0 / 24.0);
        assert_eq!(MINIMAX_H3_MAX_DURATION, 481.0 / 24.0);
        assert!(f64::from(*derived.last().unwrap()) / 24.0 >= 20.0);
    }

    #[test]
    fn minimax_h3_frame_range_agrees_with_the_pinned_engine() {
        use gen_core_h3::h3_memory as engine;
        assert_eq!(MINIMAX_H3_LEGAL_FRAME_COUNTS[0], engine::MIN_FRAMES);
        assert_eq!(
            *MINIMAX_H3_LEGAL_FRAME_COUNTS.last().unwrap(),
            engine::MAX_FRAMES
        );
        for frames in MINIMAX_H3_LEGAL_FRAME_COUNTS {
            engine::validate_request_geometry(576, 320, u64::from(frames), 1).unwrap();
            assert_eq!(
                engine::align_frames_for_duration(declared_rung_seconds(frames) as f32).unwrap(),
                frames
            );
        }
    }

    /// The snap: frames align UP onto the next rung, clamped to the table's ends — the reference's
    /// `align_num_frames`. This is the sidecar-parity ladder (sc-12371), NOT the rejection gate;
    /// out-of-window requests are refused by [`duration_limit_error`], which
    /// [`minimax_h3_admits_twenty_seconds_and_refuses_out_of_range_requests`] pins.
    #[test]
    fn minimax_h3_frame_count_snaps_up_onto_the_lattice() {
        // Every rung is a FIXED POINT — advertise it and it renders.
        for legal in MINIMAX_H3_LEGAL_FRAME_COUNTS {
            assert_eq!(minimax_h3_frame_count(legal), legal, "{legal} is a rung");
        }
        // Between rungs, align UP. 168 (7 s at 24 fps) is deliberately off-lattice.
        assert_eq!(minimax_h3_frame_count(125), 141);
        assert_eq!(minimax_h3_frame_count(168), 175);
        assert_eq!(minimax_h3_frame_count(344), 345);
        // Below the floor and above the ceiling clamp to the ends; the DURATION gate is what
        // refuses them, so this must not panic or emit an off-lattice count.
        assert_eq!(minimax_h3_frame_count(1), 124, "T=1 does not render");
        assert_eq!(minimax_h3_frame_count(0), 124);
        assert_eq!(minimax_h3_frame_count(362), 362);
        assert_eq!(minimax_h3_frame_count(u32::MAX), 481);

        // Dispatch: both partitions ride this arm, and neither falls through to the Wan 4k+1
        // fallback. 168 discriminates — `wan_frame_count(168) == 165`, which is off `17n + 5`.
        assert_ne!(wan_frame_count(168), minimax_h3_frame_count(168));
        for model in ["minimax_h3", "minimax_h3_ref"] {
            assert!(is_minimax_h3_model(model));
            assert_eq!(video_frame_count(model, 168), 175, "{model}");
        }
        assert!(!is_minimax_h3_model("wan_2_2"));
        assert!(!is_wan_model("minimax_h3"));
        assert!(!is_ltx_model("minimax_h3"));
        assert!(!is_mochi_model("minimax_h3"));
    }

    /// One lattice rung as the manifest DECLARES it: `frames / 24` rounded to 4 dp, which is the
    /// menu sc-17152 published and what the studio dropdown shows.
    ///
    /// The rounding is why the shipped floor is compared against this rather than against
    /// [`MINIMAX_H3_MIN_DURATION`]: `124 / 24` is 5.16666…, so the declared 5.1667 sits 8e-4 of a
    /// frame ABOVE the exact rung. That is deliberate — a request in that sliver is told the exact
    /// renderable value instead of being silently lengthened to it, which is the whole posture of
    /// this gate. The upper bound uses the same four-decimal comparison.
    fn declared_rung_seconds(frames: u32) -> f64 {
        (f64::from(frames) / 24.0 * 10_000.0).round() / 10_000.0
    }

    /// sc-17158 — the manifest's twenty-two-value duration MENU is exactly the lattice, and every
    /// entry round-trips back to its own frame count.
    ///
    /// This is the anti-drift gate between a hand-authored JSONC array and the Rust table: the
    /// expectation is DERIVED from [`MINIMAX_H3_LEGAL_FRAME_COUNTS`], and the manifest is the thing
    /// under test. Advertising a range instead of a menu, or rounding a rung to 3 dp so it snaps to
    /// the neighbouring count, is RED here.
    #[test]
    fn shipped_minimax_h3_duration_menu_is_exactly_the_supported_lattice_rungs() {
        let models = builtin_video_models();
        for id in ["minimax_h3", "minimax_h3_ref"] {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(id))
                .unwrap_or_else(|| panic!("{id} present in builtin.models.jsonc"))
                .as_object()
                .expect("model entry object");
            let limits = entry
                .get("limits")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{id} has limits"));

            let advertised: Vec<f64> = limits
                .get("durations")
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("{id} advertises durations"))
                .iter()
                .map(|d| d.as_f64().expect("numeric duration"))
                .collect();
            let derived: Vec<f64> = MINIMAX_H3_LEGAL_FRAME_COUNTS
                .iter()
                .copied()
                .map(declared_rung_seconds)
                .collect();
            assert_eq!(
                advertised, derived,
                "{id}: the duration menu must be the supported lattice rungs at 4 dp"
            );

            // ROUND TRIP, which is what the 4 dp buys: each advertised second lands back on its own
            // frame count through the SAME f32 path a real request takes, so the studio's dropdown
            // cannot emit a duration the engine then aligns somewhere else.
            for (advertised, frames) in advertised.iter().zip(MINIMAX_H3_LEGAL_FRAME_COUNTS) {
                let request = VideoRequest::from_payload(&payload(json!({
                    "projectId": "p", "model": id, "duration": advertised, "fps": 24,
                    "modelManifestEntry": Value::Object(entry.clone()),
                })));
                assert_eq!(
                    request.raw_frame_count(),
                    frames,
                    "{id}: {advertised}s must round to {frames} raw frames"
                );
                assert_eq!(
                    request.frame_count(),
                    frames,
                    "{id}: {advertised}s is a rung, so the snap must be the identity"
                );
                assert_eq!(
                    duration_limit_error(id, request.duration, entry),
                    None,
                    "{id}: {advertised}s is advertised, so both bounds must admit it"
                );
            }

            // The two bounds are the ENDS of the menu, at the same 4 dp.
            let floor = declared_rung_seconds(MINIMAX_H3_LEGAL_FRAME_COUNTS[0]) as f32;
            let ceiling = declared_rung_seconds(
                MINIMAX_H3_LEGAL_FRAME_COUNTS[MINIMAX_H3_LEGAL_FRAME_COUNTS.len() - 1],
            ) as f32;
            assert_eq!(hard_min_duration(entry), Some(floor));
            assert_eq!(hard_max_duration(entry), Some(ceiling));
            // …and each is the DECLARED rendering of its lattice rung, not an independent number:
            // within half a frame of the exact quotient. Both bounds are declared at four decimals; the floor
            // rounds 5.16666… UP by 8e-4 of a frame, which is the correct 4 dp value and the one
            // sc-17152 published.
            assert!((f64::from(floor) - 124.0 / 24.0).abs() < 0.5 / 24.0);
            assert!((ceiling - MINIMAX_H3_MAX_DURATION).abs() < 0.0001);
            assert!(f64::from(floor) > f64::from(MINIMAX_H3_MIN_DURATION));
            // …and the shipped default is the shortest rung, because the cheapest clip at the
            // default canvas is already a ~2 hour render (sc-17152).
            assert_eq!(default_duration(entry), Some(floor));
            assert_eq!(default_fps(entry), Some(MINIMAX_H3_FPS));
        }
    }

    /// Each shipped video model's declared `limits.hardMinDuration`, TRANSCRIBED from the manifest —
    /// deliberately independent of [`hard_min_duration`], the function under test, for the same
    /// reason [`DEFAULT_RESOLUTIONS`] is transcribed rather than derived.
    ///
    /// `None` is the load-bearing half here: it asserts that a model which declares no floor STILL
    /// declares none, so sc-17158's new key cannot silently acquire a reader-visible value on a
    /// family whose engine pads short clips up rather than refusing them.
    const DURATION_FLOORS: &[(&str, Option<f32>)] = &[
        ("ltx_2_3", None),
        ("ltx_2_3_eros", None),
        ("ltx_2_5", None),
        ("svd", None),
        ("wan_2_2", None),
        ("wan_2_2_t2v_14b", None),
        ("wan_2_2_i2v_14b", None),
        ("wan_2_2_vace_fun_14b", None),
        ("bernini", None),
        ("scail2_14b", None),
        ("krea_realtime_14b", None),
        // 124 / 24. The only family in the catalog whose engine REFUSES below its floor instead of
        // padding up to it — `resolve_geometry` rejects, so the app must too (sc-17152).
        ("minimax_h3", Some(5.1667)),
        ("minimax_h3_ref", Some(5.1667)),
    ];

    /// sc-17158 — the FLOOR half of `shipped_manifest_duration_caps_admit_everything_they_advertise`.
    ///
    /// Same four-part skeleton, against the real manifest bytes: core reads exactly what is
    /// declared, every advertised bucket and the shipped default are admitted, and the floor
    /// actually refuses something.
    #[test]
    fn shipped_manifest_duration_floors_admit_everything_they_advertise() {
        let models = builtin_video_models();
        assert_eq!(
            models.len(),
            DURATION_FLOORS.len(),
            "a video model was added/removed; decide whether its engine REFUSES a too-short clip \
             or pads it up, and add it to DURATION_FLOORS — an undeclared floor is silently NO floor"
        );

        for (id, want_floor) in DURATION_FLOORS {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))
                .unwrap_or_else(|| panic!("{id} present in builtin.models.jsonc"))
                .as_object()
                .expect("model entry object");
            let limits = entry
                .get("limits")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{id} has limits"));

            // 1. Core reads exactly what the manifest declares — including "nothing".
            assert_eq!(
                hard_min_duration(entry),
                *want_floor,
                "{id}: effective hard min duration"
            );

            let buckets: Vec<f64> = limits
                .get("durations")
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("{id} advertises durations"))
                .iter()
                .map(|d| d.as_f64().expect("numeric duration"))
                .collect();
            let default_duration = entry
                .get("defaults")
                .and_then(Value::as_object)
                .and_then(|d| d.get("duration"))
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{id} has a default duration"));

            let Some(floor) = want_floor else {
                continue;
            };

            // 2. UI PARITY, the mirror of the cap assertion: the floor is exactly the BOTTOM of the
            //    advertised dropdown. A higher floor would reject the model's own picker; a lower
            //    one would advertise less than it allows.
            //    Compared in f32 — the width core actually reads — because the shipped rungs are
            //    4 dp decimals with no exact binary form (5.1667 is not representable), so an f64
            //    comparison would fail on the widening alone.
            let advertised_min = buckets.iter().copied().fold(f64::MAX, f64::min);
            assert_eq!(
                *floor, advertised_min as f32,
                "{id}: hardMinDuration must equal the bottom of its advertised durations"
            );

            // 3. FIXED POINT: every advertised bucket and the shipped default are ADMITTED. The
            //    bound is `<`, so an at-floor request passes.
            for advertised in buckets
                .iter()
                .copied()
                .chain(std::iter::once(default_duration))
            {
                assert_eq!(
                    duration_limit_error(id, advertised as f32, entry),
                    None,
                    "{id} advertises {advertised}s; the floor must admit it"
                );
            }

            // 4. MUTATION CHECK: the floor actually refuses something, and names the model.
            let under = floor - 0.5;
            let message = duration_limit_error(id, under, entry).unwrap_or_else(|| {
                panic!("{id}: {under}s is under the {floor}s floor and must be rejected")
            });
            assert!(message.contains(id), "{id}: names the model: {message}");
            assert!(
                message.contains("Lengthen"),
                "{id}: gives the lever: {message}"
            );
        }
    }

    /// Both H3 partitions admit twenty-second requests, aligning upward rather than shortening.
    #[test]
    fn minimax_h3_admits_twenty_seconds_and_refuses_out_of_range_requests() {
        let models = builtin_video_models();
        for id in ["minimax_h3", "minimax_h3_ref"] {
            let entry = models
                .iter()
                .find(|m| m["id"] == id)
                .unwrap()
                .as_object()
                .unwrap();
            for (duration, frames) in [(15.0, 362), (20.0, 481), (20.0417, 481)] {
                assert_eq!(duration_limit_error(id, duration, entry), None);
                let request = VideoRequest::from_payload(&payload(
                    json!({"projectId":"p","model":id,"duration":duration,"fps":24,"modelManifestEntry":entry}),
                ));
                assert_eq!(request.frame_count(), frames);
            }
            for invalid in [3.0, 20.0418, 21.0] {
                assert!(duration_limit_error(id, invalid, entry).is_some());
            }
        }
    }

    /// sc-19574 — the ONE rule the API, the MCP tool and the worker now share about a
    /// `reference_to_video` reference set, asserted as a complete truth table over the three
    /// counts so no caller has to trust a prose restatement of it.
    ///
    /// The rule is upstream's, not ours: diffusers `MiniMaxH3` raises on `set(kinds) == {"audio"}`
    /// (`before_encoder.py`) because an audio reference is encoded by the audio VAE alone and never
    /// reaches the reference conditioner. Before this, four layers held three opinions — the Studio
    /// enabled Generate, `validate_video_job` returned 201, the MCP tool submitted, and only the
    /// worker said no.
    #[test]
    fn an_audio_only_reference_set_is_the_one_shape_no_layer_may_accept() {
        use ReferenceSetVerdict::{AudioOnly, Conditionable, Empty};
        // (images, clips, audio) -> verdict. Exhaustive over "none / some" per list.
        for (images, clips, audio, expected) in [
            (0, 0, 0, Empty),
            (0, 0, 1, AudioOnly),
            (0, 0, 3, AudioOnly),
            (1, 0, 0, Conditionable),
            (0, 1, 0, Conditionable),
            (1, 0, 3, Conditionable),
            (0, 1, 3, Conditionable),
            (1, 1, 0, Conditionable),
            (9, 3, 3, Conditionable),
        ] {
            assert_eq!(
                classify_reference_set(images, clips, audio),
                expected,
                "images={images} clips={clips} audio={audio}"
            );
        }
        // MUTATION CHECK: the two refusing verdicts are distinguishable from each other and from
        // acceptance, so a layer cannot collapse them into one `is_err()` and still be correct
        // about WHICH refusal it is reporting.
        assert_ne!(
            classify_reference_set(0, 0, 1),
            classify_reference_set(0, 0, 0)
        );
        assert_ne!(
            classify_reference_set(0, 0, 1),
            classify_reference_set(1, 0, 1)
        );
        // The rule is about media KIND, not about counts: no number of audio references makes an
        // audio-only set conditionable.
        assert_eq!(classify_reference_set(0, 0, 99), AudioOnly);
    }

    /// sc-17158 — the two partitions are ONE model geometrically and TWO models in what they
    /// condition on. Both halves are asserted here so a future edit cannot drift them apart in the
    /// first sense or collapse them in the second.
    #[test]
    fn both_minimax_h3_partitions_declare_one_geometry_and_split_the_reference_caps() {
        let models = builtin_video_models();
        let limits = |id: &str| {
            models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(id))
                .unwrap_or_else(|| panic!("{id} present"))
                .get("limits")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{id} has limits"))
                .clone()
        };
        let base = limits("minimax_h3");
        let reference = limits("minimax_h3_ref");

        // Same DiT, same VAE, same lattice ⇒ identical geometry on every axis core reads.
        for key in [
            "durations",
            "hardMinDuration",
            "hardMaxDuration",
            "recommendedMaxDuration",
            // One scheduler ⇒ one step floor (sc-19426). It rides here rather than in its own test
            // for the same reason the duration bounds do: the two partitions differ only in what
            // they condition on.
            "hardMinSteps",
            "fps",
            "maxPixels",
            "resolutions",
            "requiresDimensionsMultipleOf",
        ] {
            assert_eq!(
                base.get(key),
                reference.get(key),
                "the two MiniMax-H3 partitions must declare one geometry; {key} differs"
            );
        }

        // …but only `transformer_ref` conditions on references. Ref2VA's caps are 9 images, 3 video
        // clips, 3 audio clips and 12 FILES IN TOTAL — the combined bound is not derivable from the
        // three per-list ones (9 + 3 + 3 is 15), which is why it is its own key (sc-17160).
        let base_entry = models
            .iter()
            .find(|m| m.get("id").and_then(Value::as_str) == Some("minimax_h3"))
            .expect("minimax_h3 present")
            .as_object()
            .expect("object");
        let ref_entry = models
            .iter()
            .find(|m| m.get("id").and_then(Value::as_str) == Some("minimax_h3_ref"))
            .expect("minimax_h3_ref present")
            .as_object()
            .expect("object");

        assert_eq!(
            reference_caps(ref_entry),
            ReferenceCaps {
                images: 9,
                clips: 3,
                audio: 3,
                combined: Some(12),
            }
        );
        assert_eq!(
            reference_limit_error("minimax_h3_ref", 9, 2, 1, ref_entry),
            None
        );
        assert!(
            reference_limit_error("minimax_h3_ref", 9, 3, 3, ref_entry).is_some(),
            "15 files must be refused by the combined cap even though every list fits"
        );

        // The t2va/fl2va partition conditions on `sourceAssetId` / `lastFrameAssetId`, never on the
        // reference LISTS — and it must DECLARE that rather than inherit the historical 8/8/0, or a
        // Ref2VA-shaped request would reach a checkpoint that silently ignores it.
        assert_eq!(
            reference_caps(base_entry),
            ReferenceCaps {
                images: 0,
                clips: 0,
                audio: 0,
                combined: None,
            }
        );
        assert!(
            reference_limit_error("minimax_h3", 1, 0, 0, base_entry).is_some(),
            "the base partition takes no image references"
        );
        assert!(
            reference_limit_error("minimax_h3", 0, 0, 1, base_entry).is_some(),
            "…nor audio references"
        );
    }

    /// sc-17158 — the AREA budget is binding, and the per-edge cap alone would not have caught the
    /// case that motivated it.
    ///
    /// `CANVAS_MAX_PIXELS` is 1,032,192 = 768x1344. `Capabilities::max_size` bounds each edge
    /// INDEPENDENTLY, so 1344x1344 satisfies every per-edge check while sitting at 1.75x the
    /// checkpoint's budget — which is exactly what shipped until sc-17152 wired the area check.
    /// Declaring `limits.maxPixels` is what makes the app refit it before it ever reaches an engine.
    #[test]
    fn minimax_h3_over_cap_canvas_is_refit_onto_the_area_budget() {
        let models = builtin_video_models();
        for id in ["minimax_h3", "minimax_h3_ref"] {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(id))
                .unwrap_or_else(|| panic!("{id} present"));

            // The square that passed every per-edge check.
            let square = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": id, "width": 1344, "height": 1344,
                "modelManifestEntry": entry.clone(),
            })));
            assert!(
                u64::from(square.width) * u64::from(square.height) <= 1_032_192,
                "{id}: 1344x1344 must be refit under the area budget, got {}x{}",
                square.width,
                square.height
            );
            assert_eq!((square.width % 32, square.height % 32), (0, 0));
            assert!(
                (square.width, square.height) != (1344, 1344),
                "{id}: the refit must actually fire, else the cap is decoration"
            );

            // …while the advertised 16:9 bucket sits EXACTLY at the budget and is untouched.
            let widescreen = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": id, "width": 1344, "height": 768,
                "modelManifestEntry": entry.clone(),
            })));
            assert_eq!((widescreen.width, widescreen.height), (1344, 768));
            assert_eq!(1344 * 768, 1_032_192);
        }
    }

    /// The floor's message, held to the same house convention as the cap's: name the model, state
    /// what was asked and what the limit is, and give the lever.
    #[test]
    fn duration_limit_error_names_the_model_the_request_and_the_floor() {
        let h3 =
            payload(json!({ "limits": { "hardMinDuration": 5.1667, "hardMaxDuration": 14.375 } }));
        let message =
            duration_limit_error("minimax_h3", 2.0, &h3).expect("2s is under the 5.1667s floor");
        assert!(message.contains("minimax_h3"), "names the model: {message}");
        assert!(message.contains("5.1667s"), "states the floor: {message}");
        assert!(message.contains("2s"), "states what was asked: {message}");
        assert!(message.contains("Lengthen"), "gives the lever: {message}");

        // The floor is checked FIRST, so a request that is under the floor never reports the cap.
        assert!(
            !message.contains("Shorten"),
            "one lever, not both: {message}"
        );
        // At the floor admits (`<`, matching every other bound in this module being strict).
        assert_eq!(duration_limit_error("minimax_h3", 5.1667, &h3), None);
        // …and the cap still fires at the other end.
        let over = duration_limit_error("minimax_h3", 15.0, &h3).expect("15s is past the cap");
        assert!(
            over.contains("Shorten"),
            "the cap keeps its own lever: {over}"
        );
    }

    /// The infallibility contract [`hard_max_duration`] holds to, applied to the floor: an absent or
    /// unhonorable value is NO floor, so a model that declares nothing — every video model shipped
    /// before sc-17158 — is byte-for-byte unchanged.
    #[test]
    fn absent_or_unhonorable_hard_min_duration_means_no_floor() {
        let bare = payload(json!({}));
        assert_eq!(hard_min_duration(&bare), None);
        assert_eq!(duration_limit_error("bernini", 0.5, &bare), None);

        for bad in [
            json!(0),
            json!(-1),
            json!(f64::NAN),
            json!("5.1667"),
            json!(null),
        ] {
            let entry = payload(json!({ "limits": { "hardMinDuration": bad } }));
            assert_eq!(hard_min_duration(&entry), None, "unhonorable floor {bad}");
            assert_eq!(
                duration_limit_error("some_model", 0.5, &entry),
                None,
                "an unhonorable floor must not brick the model: {bad}"
            );
        }

        // A model that declares ONLY a floor still gets one — the two bounds are independent, and
        // the cap arm must not swallow the floor when `hardMaxDuration` is absent.
        let floor_only = payload(json!({ "limits": { "hardMinDuration": 5.1667 } }));
        assert!(duration_limit_error("floor_only", 3.0, &floor_only).is_some());
        assert_eq!(duration_limit_error("floor_only", 30.0, &floor_only), None);
    }

    /// The house message convention (`mlx_fit_gate::too_big_error_names_model_budget_and_optional_staged`):
    /// name the model, state what was asked and what the limit is, and give the lever. A caller
    /// that hits this has no other signal — the request simply stops — so the message IS the UX.
    #[test]
    fn duration_limit_error_names_the_model_the_request_and_the_cap() {
        let mochi = payload(json!({ "limits": { "hardMaxDuration": 5 } }));
        let message =
            duration_limit_error("mochi_1", 30.0, &mochi).expect("30s is past the 5s cap");
        assert!(message.contains("mochi_1"), "names the model: {message}");
        assert!(message.contains("5s"), "states the cap: {message}");
        assert!(message.contains("30s"), "states what was asked: {message}");
        assert!(message.contains("Shorten"), "gives the lever: {message}");

        // At-cap and under-cap admit: the bound is `>`, matching every advertised bucket being a
        // legal request (`shipped_manifest_duration_caps_admit_everything_they_advertise`).
        assert_eq!(duration_limit_error("mochi_1", 5.0, &mochi), None);
        assert_eq!(duration_limit_error("mochi_1", 1.0, &mochi), None);
        assert!(duration_limit_error("mochi_1", 5.5, &mochi).is_some());
    }

    /// MiniMax-H3's 124-frame floor is 124/24 = 5.16666… s, declared to four decimals as 5.1667.
    /// A request for exactly that floor (5.1666665 as f32, what 124 frames at 24 fps comes to)
    /// must render; the H3 terminal campaign's minimum-length clip was refused as "under" it.
    #[test]
    fn a_floor_declared_to_four_decimals_admits_the_exact_frame_floor() {
        let h3 =
            payload(json!({ "limits": { "hardMinDuration": 5.1667, "hardMaxDuration": 14.375 } }));
        assert_eq!(duration_limit_error("minimax_h3", 124.0 / 24.0, &h3), None);
        assert_eq!(duration_limit_error("minimax_h3", 5.1667, &h3), None);
        assert_eq!(duration_limit_error("minimax_h3", 14.375, &h3), None);
        assert!(duration_limit_error("minimax_h3", 5.1666, &h3).is_some());
        assert!(duration_limit_error("minimax_h3", 3.0, &h3).is_some());
        assert!(duration_limit_error("minimax_h3", 14.3751, &h3).is_some());
    }

    // -----------------------------------------------------------------------
    // Reference-media caps (sc-17160).
    // -----------------------------------------------------------------------

    /// THE regression test for the cap change. Raising the API's image blanket from 8 to 9 for
    /// MiniMax-H3 must not hand a 9th reference to any other video model, and the new audio list
    /// must not become quietly acceptable to a family whose engine cannot consume it.
    ///
    /// This is the "existing video models unaffected" assertion in its purest form: a model that
    /// declares NOTHING (which is every video model shipped before this story — no builtin
    /// declares any of the four keys) keeps 8 / 8 / 0 / no-combined-ceiling. Driven off a matrix
    /// of the shapes a manifest entry actually takes in the wild, including the `{}` an
    /// uncatalogued id resolves to.
    #[test]
    fn an_undeclared_model_keeps_the_pre_sc_17160_reference_caps() {
        for empty in [json!({}), json!({ "limits": {} })] {
            let entry = payload(empty.clone());
            assert_eq!(
                reference_caps(&entry),
                ReferenceCaps {
                    images: 8,
                    clips: 8,
                    audio: 0,
                    combined: None,
                },
                "undeclared entry must keep the historical caps: {empty}"
            );
            // 8 images and 8 clips still admit — the exact pre-story ceiling, unchanged.
            assert_eq!(reference_limit_error("bernini", 8, 8, 0, &entry), None);
            // ...and a 9th image is still refused, one layer down from the raised blanket.
            assert!(
                reference_limit_error("bernini", 9, 0, 0, &entry).is_some(),
                "the raised API blanket must not let a 9th reference through: {empty}"
            );
            // 16 files in total admit: an undeclared model has NO combined ceiling, so the new
            // combined cap cannot retroactively narrow a shape bernini accepts today.
            assert_eq!(reference_limit_error("bernini", 8, 8, 0, &entry), None);
            // A single audio reference is refused outright — the new field is inert here.
            let audio = reference_limit_error("bernini", 0, 0, 1, &entry)
                .expect("an undeclared model takes no audio references");
            assert!(audio.contains("bernini"), "names the model: {audio}");
            assert!(
                audio.contains("takes no audio references"),
                "says the model takes none rather than quoting a cap of 0: {audio}"
            );
            assert!(
                audio.contains("referenceAudioAssetIds"),
                "names the field to remove: {audio}"
            );
        }
    }

    /// The story's acceptance pair, at the layer that owns the decision: 9 images + 3 clips +
    /// 3 audio is 15 files against a declared 12 and must be REFUSED, while 9 + 2 + 1 is 12 and
    /// must be ADMITTED.
    ///
    /// The combined cap is the only bound that can decide either of these — every individual list
    /// in the rejected shape is within its own per-list cap — which is why it is a separate key
    /// rather than something derived from the three.
    #[test]
    fn the_combined_cap_refuses_fifteen_files_and_admits_twelve() {
        let ref2va = payload(json!({
            "limits": {
                "maxReferenceAssets": 9,
                "maxSourceClipAssets": 3,
                "maxReferenceAudioAssets": 3,
                "maxCombinedReferenceAssets": 12,
            }
        }));
        assert_eq!(
            reference_caps(&ref2va),
            ReferenceCaps {
                images: 9,
                clips: 3,
                audio: 3,
                combined: Some(12),
            }
        );

        // Every list is within ITS OWN cap — 9 <= 9, 3 <= 3, 3 <= 3 — so nothing but the combined
        // budget can refuse this. That is the whole point of the assertion.
        assert_eq!(reference_limit_error("minimax_h3", 9, 0, 0, &ref2va), None);
        assert_eq!(reference_limit_error("minimax_h3", 0, 3, 0, &ref2va), None);
        assert_eq!(reference_limit_error("minimax_h3", 0, 0, 3, &ref2va), None);
        let message = reference_limit_error("minimax_h3", 9, 3, 3, &ref2va)
            .expect("15 files is past the 12-file combined cap");
        assert!(message.contains("minimax_h3"), "names the model: {message}");
        assert!(message.contains("12"), "states the cap: {message}");
        assert!(message.contains("15"), "states what was asked: {message}");
        assert!(
            message.contains("Remove 3"),
            "gives the lever, counted: {message}"
        );

        // 9 + 2 + 1 is exactly 12 — at the cap, which admits, matching every other bound in this
        // module being `>` rather than `>=`.
        assert_eq!(reference_limit_error("minimax_h3", 9, 2, 1, &ref2va), None);
        // ...and 13 does not.
        assert!(reference_limit_error("minimax_h3", 9, 3, 1, &ref2va).is_some());
    }

    /// A per-list overage names the list that is over, not the total. A caller told only
    /// "12 files maximum" for a request of 4 images + 9 clips would have to work out which list to
    /// cut; naming `sourceClipAssetIds` and its cap is the actionable form, and it is why the
    /// per-list checks run before the combined one.
    #[test]
    fn a_per_list_overage_names_the_list_rather_than_the_total() {
        let ref2va = payload(json!({
            "limits": {
                "maxReferenceAssets": 9,
                "maxSourceClipAssets": 3,
                "maxReferenceAudioAssets": 3,
                "maxCombinedReferenceAssets": 12,
            }
        }));
        // 4 + 5 + 0 = 9 files, well inside the combined budget, but 5 clips is past the 3 declared.
        let message = reference_limit_error("minimax_h3", 4, 5, 0, &ref2va)
            .expect("5 clips is past the declared 3");
        assert!(
            message.contains("sourceClipAssetIds"),
            "names the offending list: {message}"
        );
        assert!(
            message.contains("up to 3 source clips"),
            "states that list's cap: {message}"
        );
        assert!(
            !message.contains("in total"),
            "must not report this as a combined-budget failure: {message}"
        );
    }

    /// The infallibility contract [`hard_max_duration`] holds to, applied here: a declared cap that
    /// is not a non-negative integer is not a constraint anyone could satisfy, so it falls back to
    /// the default rather than bricking the model. A typo'd `"9"` must not turn a model that takes
    /// nine references into one that takes none.
    #[test]
    fn an_unhonorable_declared_reference_cap_falls_back_to_the_default() {
        for bad in [json!(-1), json!("9"), json!(null), json!(9.5), json!([9])] {
            let entry = payload(json!({ "limits": { "maxReferenceAssets": bad } }));
            assert_eq!(
                reference_caps(&entry).images,
                DEFAULT_MAX_REFERENCE_ASSETS,
                "unhonorable cap {bad} must fall back, not brick the model"
            );
        }
        // A declared 0 IS honorable — "this model takes no references" is a real statement — so it
        // must NOT fall back to 8. This is the case that separates "unparseable" from "zero".
        let none = payload(json!({ "limits": { "maxReferenceAssets": 0 } }));
        assert_eq!(reference_caps(&none).images, 0);
        assert!(reference_limit_error("t2v_only", 1, 0, 0, &none).is_some());
    }

    /// The payload parse: the new list arrives through the same `string_list` filter the two
    /// existing id lists use, so blanks and non-strings are dropped identically and an absent key
    /// yields an empty list rather than a missing one.
    #[test]
    fn from_payload_carries_ref_mod_selections_typed_and_in_order() {
        let payload = json!({
            "model": "minimax_h3_ref",
            "mode": "reference_to_video",
            "refModIds": [
                {"id": "refmod_b", "strength": 0.25},
                {"id": "refmod_a"}
            ]
        });
        let request = VideoRequest::from_payload(payload.as_object().unwrap());
        assert_eq!(
            request.ref_mod_ids,
            vec![
                RefModSelection::new("refmod_b", 0.25),
                RefModSelection::new("refmod_a", 1.0),
            ]
        );
        assert_eq!(request.ref_mod_composition, None);
        let bare = VideoRequest::from_payload(json!({}).as_object().unwrap());
        assert!(bare.ref_mod_ids.is_empty());
        // SW-6059: per-RefMod options, the pinned artifact and the request-level composition
        // arrive exactly as authored.
        let composed = VideoRequest::from_payload(
            json!({
                "refModIds": [{
                    "id": "refmod_a", "strength": 0.5,
                    "options": {"copies": 3, "frameCurve": {"type": "perFrame", "values": [1, 0.5]}},
                    "artifactSha256": "0".repeat(64)
                }],
                "refModComposition": {"retention": 0.4, "scrambleSeed": 7}
            })
            .as_object()
            .unwrap(),
        );
        assert_eq!(
            composed.ref_mod_ids[0].options.as_ref().unwrap()["copies"],
            json!(3)
        );
        assert_eq!(
            composed.ref_mod_ids[0].artifact_sha256.as_deref(),
            Some("0".repeat(64).as_str())
        );
        assert_eq!(
            Value::Object(composed.ref_mod_composition.unwrap()),
            json!({"retention": 0.4, "scrambleSeed": 7})
        );
        assert_eq!(request.ref_mod_ids_error, None);
    }

    /// SW-6062: a `refModIds` entry the typed parse cannot read is never dropped silently — the
    /// request carries an actionable refusal naming the entry, for every reader to refuse.
    #[test]
    fn a_malformed_ref_mod_entry_is_refused_not_dropped() {
        let payload = json!({
            "refModIds": [
                {"id": "refmod_a", "strength": 0.5},
                {"id": "refmod_b", "strength": "high"},
                "refmod_c"
            ]
        });
        let request = VideoRequest::from_payload(payload.as_object().unwrap());
        assert_eq!(
            request.ref_mod_ids.len(),
            1,
            "only well-formed entries are typed"
        );
        let error = request
            .ref_mod_ids_error
            .expect("the payload must be refused");
        assert!(
            error.starts_with("refModIds[1] is not a RefMod selection"),
            "{error}"
        );
        assert!(error.contains("only 1 of 3 entries"), "{error}");
        assert_eq!(
            ref_mod_ids_payload_error(json!({"refModIds": "refmod_a"}).as_object().unwrap())
                .as_deref()
                .map(|error| error.starts_with("refModIds must be a list")),
            Some(true)
        );
        for fine in [
            json!({}),
            json!({"refModIds": null}),
            json!({"refModIds": []}),
            json!({"refModIds": [{"id": "refmod_a"}]}),
        ] {
            assert_eq!(ref_mod_ids_payload_error(fine.as_object().unwrap()), None);
        }
    }

    #[test]
    fn from_payload_parses_reference_audio_asset_ids_like_the_other_id_lists() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p1",
            "referenceAudioAssetIds": ["voice-a", "  ", "music-b", 7]
        })));
        assert_eq!(
            request.reference_audio_asset_ids,
            vec!["voice-a", "music-b"]
        );

        let bare = VideoRequest::from_payload(&payload(json!({ "projectId": "p1" })));
        assert!(bare.reference_audio_asset_ids.is_empty());
    }

    /// A model that declares no cap is UNCONSTRAINED — the default-absent behavior that keeps
    /// every non-declaring model (a user-manifest entry, the stub lane, an uncatalogued id whose
    /// entry resolves to `{}`) byte-identical to before the key had a reader.
    ///
    /// Also the infallibility contract: a cap nobody could satisfy falls back to NO cap rather
    /// than bricking the model. A typo'd `0` or `-1` would otherwise reject every request the
    /// model has — including its own `defaults.duration` — turning a manifest typo into a
    /// completely dead model instead of an unenforced limit.
    #[test]
    fn absent_or_unhonorable_hard_max_duration_means_no_cap() {
        for empty in [json!({}), json!({ "limits": {} })] {
            let entry = payload(empty.clone());
            assert_eq!(hard_max_duration(&entry), None, "no cap declared: {empty}");
            assert_eq!(duration_limit_error("any_model", 30.0, &entry), None);
        }

        for bad in [json!(0), json!(-1), json!("5"), json!(null), json!([5])] {
            let entry = payload(json!({ "limits": { "hardMaxDuration": bad } }));
            assert_eq!(hard_max_duration(&entry), None, "unhonorable cap {bad}");
            assert_eq!(
                duration_limit_error("any_model", 30.0, &entry),
                None,
                "an unsatisfiable cap must not brick the model: {bad}"
            );
        }

        // A fractional cap IS honorable — nothing about the key requires an integer.
        let fractional = payload(json!({ "limits": { "hardMaxDuration": 2.5 } }));
        assert_eq!(hard_max_duration(&fractional), Some(2.5));
        assert!(duration_limit_error("m", 3.0, &fractional).is_some());
        assert_eq!(duration_limit_error("m", 2.5, &fractional), None);
    }

    /// sc-12400 — **the invariant whose absence let sc-12297 ship a regression**, stated in the
    /// general form so it covers every axis at once: *the value the API resolves for an OMITTED
    /// field must be admitted by the gate the API then applies to it.*
    ///
    /// sc-12297's own conformance test asserts `duration_limit_error(id, defaults.duration) == None`
    /// — the manifest's internal fixed point — and that passed. What nothing checked was the
    /// **DTO's blanket** against the caps: 6.0 is past the cap of 7 of the 10 shipped models, and
    /// the DTO serialized it unconditionally, so a payload naming NO duration was refused for
    /// "asking for 6s". The manifest was self-consistent; the API's default simply was not part of
    /// the test.
    ///
    /// So this asserts the resolution ITSELF (`resolve_*(None, entry)`), not a manifest value — the
    /// only form that catches a blanket the model rejects.
    #[test]
    fn what_the_api_resolves_for_an_omitted_field_is_admitted_by_that_models_own_gate() {
        let models = builtin_video_models();

        for (id, ..) in FPS_MENUS {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))
                .unwrap_or_else(|| panic!("{id} present"))
                .as_object()
                .expect("model entry object");

            // A payload naming NOTHING — the MCP `generate_video(model, prompt)` shape.
            let bare = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": id,
                "modelManifestEntry": Value::Object(entry.clone()),
            })));

            assert_eq!(
                duration_limit_error(id, bare.duration, entry),
                None,
                "{id}: the duration resolved for an omitted field ({}s) must be admitted by the \
                 model's own cap — this is sc-12400: the blanket {DEFAULT_DURATION}s was past 7 of \
                 10 caps, so the API rejected requests that named no duration at all",
                bare.duration
            );
            assert_eq!(
                fps_limit_error(id, bare.fps, entry),
                None,
                "{id}: the fps resolved for an omitted field ({}) must be on the model's own menu",
                bare.fps
            );

            // The geometry axis has no gate to be admitted BY — dimensions coerce rather than
            // reject — so the invariant takes its strongest available form: what a size-less
            // request renders must be the model's own advertised default, snapped to its own
            // stride. That is what the web produces from the same request (`VideoStudio.jsx:234`),
            // and the blanket 768x512 is not even in `limits.resolutions` for 8 of these 10.
            //
            // The expectation comes from DEFAULT_RESOLUTIONS, NOT from `default_resolution` — see
            // that table's comment: deriving it from the function under test made this green
            // through the very bug it checks.
            let &(_, declared_w, declared_h) = DEFAULT_RESOLUTIONS
                .iter()
                .find(|(model, ..)| model == id)
                .unwrap_or_else(|| panic!("{id} listed in DEFAULT_RESOLUTIONS"));
            assert_eq!(
                default_resolution(entry),
                Some((declared_w, declared_h)),
                "{id}: core must read the resolution the manifest actually declares"
            );

            let (want_w, want_h) = (declared_w, declared_h);
            let multiple = dimension_multiple_of(entry);
            let (want_w, want_h) = (
                floor_to_multiple(want_w, multiple),
                floor_to_multiple(want_h, multiple),
            );
            let (want_w, want_h) = match max_pixels_of(entry) {
                Some(cap) if u64::from(want_w) * u64::from(want_h) > cap => {
                    fit_to_max_pixels(want_w, want_h, multiple, cap)
                }
                _ => (want_w, want_h),
            };
            assert_eq!(
                (bare.width, bare.height),
                (want_w, want_h),
                "{id}: a size-less request must render the model's declared defaults.resolution, \
                 not the blanket {DEFAULT_WIDTH}x{DEFAULT_HEIGHT}"
            );

            // MUTATION CHECK: the assertions above are only meaningful where the blanket would have
            // FAILED. Pin that this model is one of those, or that it is a known survivor.
            let cap = hard_max_duration(entry).unwrap_or_else(|| panic!("{id} declares a cap"));
            if DEFAULT_DURATION > cap {
                assert!(
                    duration_limit_error(id, DEFAULT_DURATION, entry).is_some(),
                    "{id}: fixture assumes the blanket is over-cap here"
                );
                assert!(
                    bare.duration < DEFAULT_DURATION,
                    "{id}: resolution must have MOVED off the blanket, not merely passed"
                );
            }
        }

        // The blanket duration was over-cap for a MAJORITY of shipped models — the same shape as
        // the fps blanket, and the reason this is a generalized invariant rather than two
        // coincidences. Pinned as a number so reintroducing a blanket default fails here.
        // 7 of 10 as of sc-8444 (krea_realtime_14b joined the 5s-capped group). Still 7 of 12 after
        // sc-17158: MiniMax-H3's 20.0417 s ceiling is well past the blanket, so neither partition
        // joins this set — but both are caught by the FLOOR instead (`hardMinDuration` 5.1667 s is
        // under the blanket 6.0 s, so the blanket is admitted, just off their lattice).
        let over_cap: Vec<&str> = FPS_MENUS
            .iter()
            .filter_map(|(id, ..)| {
                let entry = models
                    .iter()
                    .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))?
                    .as_object()?;
                (hard_max_duration(entry)? < DEFAULT_DURATION).then_some(*id)
            })
            .collect();
        assert_eq!(
            over_cap.len(),
            7,
            "the blanket {DEFAULT_DURATION}s is past the cap of these models: {over_cap:?} — if this \
             count moved, re-read why resolve_duration consults defaults.duration before changing it"
        );

        // …and the geometry blanket is UNADVERTISED — not merely un-declared — for 8 of the 10:
        // 768x512 is absent from their `limits.resolutions` entirely, so the API was rendering a
        // size the model never offered anywhere. Pinned so reintroducing a blanket fails here.
        let unadvertised: Vec<&str> = FPS_MENUS
            .iter()
            .filter_map(|(id, ..)| {
                let entry = models
                    .iter()
                    .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))?
                    .as_object()?;
                let blanket = format!("{DEFAULT_WIDTH}x{DEFAULT_HEIGHT}");
                let advertises = entry
                    .get("limits")?
                    .as_object()?
                    .get("resolutions")?
                    .as_array()?
                    .iter()
                    .any(|r| r.as_str() == Some(blanket.as_str()));
                (!advertises).then_some(*id)
            })
            .collect();
        assert_eq!(
            unadvertised.len(),
            10,
            "the blanket {DEFAULT_WIDTH}x{DEFAULT_HEIGHT} is not advertised by these models: \
             {unadvertised:?}"
        );
    }

    /// [`resolve_duration`] — the duration twin of
    /// `omitted_fps_resolves_to_the_models_declared_default`.
    #[test]
    fn omitted_duration_resolves_to_the_models_declared_default() {
        let mochi = payload(json!({
            "limits": { "hardMaxDuration": 5 }, "defaults": { "duration": 5 }
        }));

        // Omitted / unreadable ⇒ the model's declared default, NOT the blanket 6.0 — which this
        // model's own cap REJECTS, which is the entire bug.
        assert_eq!(resolve_duration(None, &mochi), 5.0);
        assert_eq!(resolve_duration(Some(&json!(null)), &mochi), 5.0);
        assert_eq!(resolve_duration(Some(&json!("nonsense")), &mochi), 5.0);
        assert_eq!(
            duration_limit_error("mochi_1", resolve_duration(None, &mochi), &mochi),
            None,
            "the resolved default must be admitted by the cap that resolved it"
        );
        assert!(
            duration_limit_error("mochi_1", DEFAULT_DURATION, &mochi).is_some(),
            "…and the blanket would NOT have been — sc-12400"
        );

        // A numeric STRING is a value the caller NAMED (the `safe_float` contract). Pinned with 3,
        // which is neither the blanket (6) nor this model's default (5), so falling back to either
        // is RED.
        assert_eq!(resolve_duration(Some(&json!("3")), &mochi), 3.0);
        assert_eq!(resolve_duration(Some(&json!(4.5)), &mochi), 4.5);

        // Named ⇒ honored verbatim, even past the cap. The gate refuses it; resolution does not
        // quietly shorten it — reject, never clamp.
        assert_eq!(resolve_duration(Some(&json!(30)), &mochi), 30.0);
        assert!(duration_limit_error("mochi_1", 30.0, &mochi).is_some());

        // Named-but-nonsense clamps to the sanity bounds (unchanged), then the cap judges.
        assert_eq!(resolve_duration(Some(&json!(999)), &mochi), MAX_DURATION);
        assert_eq!(resolve_duration(Some(&json!(0)), &mochi), MIN_DURATION);

        // No declared default ⇒ the blanket, so a model that declares nothing is unchanged.
        let bare = payload(json!({}));
        assert_eq!(resolve_duration(None, &bare), DEFAULT_DURATION);
        assert_eq!(default_duration(&bare), None);

        // An unhonorable default is not a length anyone meant ⇒ the blanket.
        for bad in [json!(0), json!(-1), json!(31), json!("5"), json!(null)] {
            let entry = payload(json!({ "defaults": { "duration": bad } }));
            assert_eq!(default_duration(&entry), None, "unhonorable default {bad}");
            assert_eq!(resolve_duration(None, &entry), DEFAULT_DURATION);
        }
    }

    /// sc-12347 — the fps axis of the same invariant, derived from the shipped `limits.fps` menus
    /// and the `defaults.fps` each model declares. `THE_BLANKET_FPS` is the value `dto.rs` used to
    /// default to; it is listed here so assertion 5 can prove *why* [`resolve_fps`] must consult
    /// the manifest, rather than that claim living only in a comment.
    const FPS_MENUS: &[(&str, &[u32], u32)] = &[
        ("ltx_2_3", &[24, 25, 30], 25),
        ("ltx_2_3_eros", &[24, 25, 30], 25),
        ("ltx_2_5", &[24, 25, 30], 25),
        ("svd", &[6, 7, 8, 10, 12, 25], 7),
        ("wan_2_2", &[16, 24], 24),
        ("wan_2_2_t2v_14b", &[16], 16),
        ("wan_2_2_i2v_14b", &[16], 16),
        ("wan_2_2_vace_fun_14b", &[16], 16),
        ("bernini", &[16], 16),
        ("scail2_14b", &[16], 16),
        // The one 24-only menu among the Wan-derived engines: Krea Realtime is a 24 fps model, and
        // 24 is also the only cadence that keeps every advertised duration on its 3-latent-frame
        // autoregressive block lattice — see
        // [`krea_realtime_durations_are_on_the_ar_block_lattice`].
        ("krea_realtime_14b", &[24], 24),
        // MiniMax-H3's single cadence. Not a curation choice: the `17n + 5` lattice, the 5–15 s
        // clamp and every measured render are all at 24 fps, and the duration menu is literally
        // `frames / 24`, so any other rate puts the whole dropdown off-lattice.
        ("minimax_h3", &[24], 24),
        ("minimax_h3_ref", &[24], 24),
    ];

    /// The fps the API blanket-defaulted to before sc-12347, kept as a named constant because the
    /// point of assertion 5 is that this number is *wrong for most models* — deleting the constant
    /// would delete the regression guard.
    const THE_BLANKET_FPS: u32 = 25;

    /// Each shipped model's declared `defaults.resolution`, TRANSCRIBED from the manifest — and
    /// deliberately independent of [`default_resolution`], which is the function under test.
    ///
    /// Deriving the expectation by calling `default_resolution` instead made the geometry assertion
    /// a tautology (`f(x) == f(x)`): stubbing the function to `None` moved the expected value AND
    /// the actual value to the blanket together, so the test stayed GREEN through the exact bug it
    /// exists to catch. Only the API's end-to-end test — which hardcodes 848x480 — was red. This
    /// table is what makes the core half a real check.
    const DEFAULT_RESOLUTIONS: &[(&str, u32, u32)] = &[
        ("ltx_2_3", 768, 512),
        ("ltx_2_3_eros", 768, 512),
        ("ltx_2_5", 768, 512),
        ("svd", 1024, 576),
        ("wan_2_2", 832, 480),
        // 720, not 704: sc-12308 (#1581) restored TRUE 720p to the A14B pair by lifting maxPixels
        // to the 14B's real 921,600 (sc-12294 had walked the manifest down to the 5B's 901,120).
        // This table caught that drift in CI when main moved under this branch — which is the
        // table's whole purpose: transcribed from the manifest, so a manifest change forces a
        // conscious update here instead of passing silently.
        ("wan_2_2_t2v_14b", 1280, 720),
        ("wan_2_2_i2v_14b", 1280, 720),
        ("wan_2_2_vace_fun_14b", 832, 480),
        ("bernini", 848, 480),
        ("scail2_14b", 832, 480),
        // The reference bucket: 832x480 is exactly the 52x30 = 1560 tokens/frame the shipped
        // AR config bakes as `frame_seq_length` (the engine still recomputes it per request).
        ("krea_realtime_14b", 832, 480),
        // Upstream's own default canvas: `resolve_canvas_size` yields 1344x768 for a 16:9 request
        // with the 768 shorter side the model card specifies. It is EXACTLY the 1,032,192 px area
        // budget, so it is the largest legal bucket rather than a middle one — which is also why it
        // is a ~2 hour render at the shortest clip (sc-17152).
        ("minimax_h3", 1344, 768),
        ("minimax_h3_ref", 1344, 768),
    ];

    /// sc-12347 — the temporal invariant's other half: **what a video model advertises is what it
    /// renders**, on the axis that actually multiplies into frame count.
    ///
    /// Same four-part skeleton as `shipped_manifest_duration_caps_admit_everything_they_advertise`,
    /// against the REAL manifest bytes for the same reason: `limits.fps` spent its whole existence
    /// with ten declarations and zero Rust readers, so a suite that hardcoded the menus it claims to
    /// check would re-test `Vec::contains` and notice nothing.
    #[test]
    fn shipped_manifest_fps_menus_admit_everything_they_advertise() {
        let models = builtin_video_models();
        assert_eq!(
            models.len(),
            FPS_MENUS.len(),
            "a video model was added/removed; declare its limits.fps + defaults.fps and add it to \
             FPS_MENUS — an undeclared menu is silently NO menu"
        );

        for (id, want_menu, want_default) in FPS_MENUS {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))
                .unwrap_or_else(|| panic!("{id} present in builtin.models.jsonc"))
                .as_object()
                .expect("model entry object");

            // 1. Every video model DECLARES a menu, and core reads exactly it. `None` here is the
            //    sc-12347 bug itself — an absent menu means "any fps", which is how a 60 fps
            //    request reached a model that advertises only 30.
            assert_eq!(
                allowed_fps(entry),
                Some(want_menu.to_vec()),
                "{id}: effective fps menu"
            );

            // 2. FIXED POINT: the model's own declared default is on its own menu. This is the
            //    assertion the story asks for, and it is what makes `resolve_fps` safe — resolving
            //    an omitted fps from `defaults.fps` must never produce a value this gate refuses.
            assert_eq!(
                default_fps(entry),
                Some(*want_default),
                "{id}: effective default fps"
            );
            assert!(
                want_menu.contains(want_default),
                "{id}: defaults.fps {want_default} must be on its own limits.fps menu {want_menu:?}"
            );

            // 3. Every advertised rate is ADMITTED — the menu IS the web's dropdown source
            //    (`VideoStudio.jsx:912`), so anything the picker can emit must pass the gate.
            for advertised in want_menu.iter().copied().chain([*want_default]) {
                assert_eq!(
                    fps_limit_error(id, advertised, entry),
                    None,
                    "{id} advertises {advertised} fps; the menu must admit it"
                );
            }

            // 4. MUTATION CHECK: the menu actually rejects something. Assertions 1-3 all pass if
            //    `allowed_fps` returns `None` (the shipped bug) or the membership test is neutered.
            //    61 is past the blanket sanity bound, so it is off EVERY shipped menu.
            let off_menu = 61;
            assert!(
                !want_menu.contains(&off_menu),
                "{id}: fixture assumes {off_menu} is off-menu"
            );
            let message = fps_limit_error(id, off_menu, entry)
                .unwrap_or_else(|| panic!("{id}: {off_menu} fps is off-menu and must be rejected"));
            assert!(message.contains(id), "{id}: names the model: {message}");

            // 5. THE REASON `resolve_fps` READS THE MANIFEST: a payload that names NO fps must
            //    resolve to a rate this model's own menu admits. Enforcing `limits.fps` while
            //    defaulting to a blanket the menu rejects would 400 the API's own default — which
            //    is exactly what the pre-sc-12347 blanket did on 7 of these 10 models.
            let resolved = resolve_fps(None, entry);
            assert_eq!(
                resolved, *want_default,
                "{id}: omitted fps takes the model's default"
            );
            assert_eq!(
                fps_limit_error(id, resolved, entry),
                None,
                "{id}: an fps-less payload must be ADMITTED, not rejected"
            );
        }

        // The blanket the DTO used to apply is off-menu for a MAJORITY of shipped models — the
        // finding that made "enforce limits.fps" unshippable on its own. Pinned as a number rather
        // than prose so re-introducing a blanket default fails here.
        let rejecting_the_blanket: Vec<&str> = FPS_MENUS
            .iter()
            .filter(|(_, menu, _)| !menu.contains(&THE_BLANKET_FPS))
            .map(|(id, _, _)| *id)
            .collect();
        assert_eq!(
            rejecting_the_blanket.len(),
            9,
            "the blanket {THE_BLANKET_FPS} fps is off-menu for these models: {rejecting_the_blanket:?} \
             — if this count moved, re-read why resolve_fps consults defaults.fps before changing it"
        );
    }

    /// sc-12347 + sc-12297 together — **the frame ceiling the story's Option B would have built
    /// explicitly, obtained for free as a derived property.**
    ///
    /// Neither gate bounds frames alone: the duration cap admits 5s @ 60fps (301 mochi frames), and
    /// the fps menu admits 30fps @ 30s (901). Together they pin `frames ≤ hardMaxDuration ×
    /// max(limits.fps)` for every shipped model, which is exactly B's ceiling — so A subsumes B
    /// rather than trading against it.
    ///
    /// ⚠️ This is a CONTRACT bound, NOT a safety gate. Mochi's 151 is still ~4× past the ~36-frame
    /// correctness ceiling that MLX's `i32::MAX` element limit imposes (sc-12349), and no amount of
    /// honoring the manifest closes that — see `mlx-gen-mochi`'s `MAX_TENSOR_ELEMS`.
    #[test]
    fn the_two_gates_together_bound_frames_at_the_advertised_ceiling() {
        let models = builtin_video_models();

        for (id, menu, _) in FPS_MENUS {
            let entry = models
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(*id))
                .unwrap_or_else(|| panic!("{id} present"))
                .as_object()
                .expect("model entry object");
            let cap = hard_max_duration(entry).unwrap_or_else(|| panic!("{id} declares a cap"));
            let fastest = menu.iter().copied().max().expect("non-empty menu");
            let ceiling = (cap * fastest as f32).round() as u32;

            // Anything BOTH gates admit lands at or under the derived ceiling.
            for fps in menu.iter() {
                let request = VideoRequest::from_payload(&payload(json!({
                    "projectId": "p", "model": id, "duration": cap, "fps": fps,
                    "modelManifestEntry": Value::Object(entry.clone()),
                })));
                assert_eq!(duration_limit_error(id, request.duration, entry), None);
                assert_eq!(fps_limit_error(id, request.fps, entry), None);
                assert!(
                    request.raw_frame_count() <= ceiling,
                    "{id}: {cap}s @ {fps}fps = {} raw frames, past the advertised ceiling {ceiling}",
                    request.raw_frame_count()
                );
            }

            // MUTATION CHECK: the ceiling binds because BOTH gates hold. Drop either one and the
            // frame count blows past it — which is the whole argument for this story existing
            // alongside sc-12297.
            let over_fps = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": id, "duration": cap, "fps": 60,
                "modelManifestEntry": Value::Object(entry.clone()),
            })));
            if fastest < 60 {
                assert!(
                    over_fps.raw_frame_count() > ceiling,
                    "{id}: 60fps must exceed the ceiling for this test to mean anything"
                );
                assert!(
                    fps_limit_error(id, over_fps.fps, entry).is_some(),
                    "{id}: only the FPS gate refuses {cap}s @ 60fps — the duration cap admits it"
                );
                assert_eq!(
                    duration_limit_error(id, over_fps.duration, entry),
                    None,
                    "{id}: the duration cap admits this request; it is legally {cap}s"
                );
            }
        }

        // The concrete case from the story: mochi_1, a *legally 5-second* request at 60fps.
        let mochi = payload(json!({
            "limits": { "hardMaxDuration": 5, "fps": [30] }, "defaults": { "fps": 30 }
        }));
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "duration": 5, "fps": 60,
            "modelManifestEntry": Value::Object(mochi.clone()),
        })));
        assert_eq!(request.raw_frame_count(), 300);
        assert_eq!(
            request.frame_count(),
            301,
            "301 % 6 == 1, so the engine accepts it"
        );
        assert_eq!(
            duration_limit_error("mochi_1", request.duration, &mochi),
            None,
            "the request IS 5 seconds — sc-12297's cap is doing exactly what it says"
        );
        assert!(
            fps_limit_error("mochi_1", request.fps, &mochi).is_some(),
            "301 frames from a legal 5s request is refused only by the fps menu"
        );

        // …and the shipped default is the documented 151.
        let default_request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "duration": 5,
            "modelManifestEntry": Value::Object(mochi),
        })));
        assert_eq!(
            default_request.fps, 30,
            "omitted fps takes mochi's declared 30"
        );
        assert_eq!(default_request.frame_count(), 151);
    }

    /// The house message convention: name the model, state what was asked and what is allowed, and
    /// give the lever. A caller that hits this has no other signal — the request simply stops.
    #[test]
    fn fps_limit_error_names_the_model_the_request_and_the_menu() {
        let mochi = payload(json!({ "limits": { "fps": [30] } }));
        let message = fps_limit_error("mochi_1", 60, &mochi).expect("60 is off mochi's [30] menu");
        assert!(message.contains("mochi_1"), "names the model: {message}");
        assert!(
            message.contains("30 fps"),
            "states what is allowed: {message}"
        );
        assert!(
            message.contains("60 fps"),
            "states what was asked: {message}"
        );
        assert!(message.contains("Set fps to"), "gives the lever: {message}");

        // Every advertised rate admits; anything else is refused — membership, not a range. 24 and
        // 30 bracket 25, so a `>=`/`<=` mutation of the check cannot pass this.
        let ltx = payload(json!({ "limits": { "fps": [24, 25, 30] } }));
        for advertised in [24, 25, 30] {
            assert_eq!(fps_limit_error("ltx_2_3", advertised, &ltx), None);
        }
        for off_menu in [23, 26, 29, 31] {
            assert!(
                fps_limit_error("ltx_2_3", off_menu, &ltx).is_some(),
                "{off_menu} is between/around advertised rates but is not one of them"
            );
        }

        // The menu is humanized per arity: one value, two values, and a long list each read as
        // English rather than as a debug-printed Vec.
        assert!(
            fps_limit_error("m", 1, &payload(json!({ "limits": { "fps": [30] } })))
                .expect("off-menu")
                .contains("renders at 30 fps")
        );
        assert!(
            fps_limit_error("m", 1, &payload(json!({ "limits": { "fps": [16, 24] } })))
                .expect("off-menu")
                .contains("renders at 16 or 24 fps")
        );
        assert!(fps_limit_error(
            "m",
            1,
            &payload(json!({ "limits": { "fps": [6, 7, 8, 10, 12, 25] } }))
        )
        .expect("off-menu")
        .contains("renders at 6, 7, 8, 10, 12, or 25 fps"));
    }

    /// A model that declares no menu is UNCONSTRAINED — the default-absent behavior that keeps
    /// every non-declaring model (a user-manifest entry, the stub lane, an uncatalogued id whose
    /// entry resolves to `{}`) byte-identical to before the key had a reader.
    ///
    /// Also the infallibility contract: a menu nobody could satisfy falls back to NO menu rather
    /// than bricking the model. An empty array, or one whose every entry is unusable, would
    /// otherwise reject every request the model has — including its own `defaults.fps`.
    #[test]
    fn absent_or_unhonorable_limits_fps_means_no_menu() {
        for empty in [json!({}), json!({ "limits": {} })] {
            let entry = payload(empty.clone());
            assert_eq!(allowed_fps(&entry), None, "no menu declared: {empty}");
            assert_eq!(fps_limit_error("any_model", 60, &entry), None);
        }

        for bad in [
            json!([]),
            json!(30),
            json!("30"),
            json!(null),
            json!({ "min": 30 }),
        ] {
            let entry = payload(json!({ "limits": { "fps": bad } }));
            assert_eq!(allowed_fps(&entry), None, "unhonorable menu {bad}");
            assert_eq!(
                fps_limit_error("any_model", 60, &entry),
                None,
                "an unsatisfiable menu must not brick the model: {bad}"
            );
        }

        // A menu whose every entry is out of the sanity bounds is no menu at all — but a menu with
        // ONE usable entry keeps that entry and drops the junk, rather than falling back to
        // unconstrained. Dropping junk is not the same decision as having no menu.
        let all_junk = payload(json!({ "limits": { "fps": [0, 61, "30", null] } }));
        assert_eq!(allowed_fps(&all_junk), None);
        assert_eq!(fps_limit_error("m", 60, &all_junk), None);

        let partly_junk = payload(json!({ "limits": { "fps": [0, 30, 999] } }));
        assert_eq!(allowed_fps(&partly_junk), Some(vec![30]));
        assert_eq!(fps_limit_error("m", 30, &partly_junk), None);
        assert!(fps_limit_error("m", 24, &partly_junk).is_some());
    }

    /// [`resolve_fps`] — resolution, not coercion. An omitted fps takes the model's declared
    /// default; a NAMED fps is never rewritten onto the menu, only clamped to the sanity bounds and
    /// then judged by [`fps_limit_error`].
    ///
    /// The named-value half is the reject-never-clamp rule: silently snapping a 60 fps request onto
    /// mochi's 30 would halve the clip the caller asked for, which is the same silent-coercion class
    /// as the 848→832 rewrite.
    #[test]
    fn omitted_fps_resolves_to_the_models_declared_default() {
        let mochi = payload(json!({ "limits": { "fps": [30] }, "defaults": { "fps": 30 } }));

        // Omitted / unreadable ⇒ the model's declared default, NOT the blanket 25. Asserted
        // against a menu whose default (30) differs from the blanket, so a `resolve_fps` that
        // ignored the manifest would be RED here rather than coincidentally right.
        assert_eq!(resolve_fps(None, &mochi), 30);
        assert_eq!(resolve_fps(Some(&json!(null)), &mochi), 30);
        assert_eq!(resolve_fps(Some(&json!("nonsense")), &mochi), 30);

        // A numeric STRING is a value the caller NAMED, not an omission — the pre-existing
        // `safe_int` contract (`reads_numeric_strings_and_carries_advanced_fields`). Pinned with 24,
        // which is neither the blanket nor this model's default, so falling back to either is RED.
        assert_eq!(resolve_fps(Some(&json!("24")), &mochi), 24);
        assert!(
            fps_limit_error("mochi_1", 24, &mochi).is_some(),
            "and it is then judged by the menu like any named value"
        );

        // Named ⇒ honored verbatim, even when off-menu. The gate refuses it; resolution does not
        // quietly fix it up.
        assert_eq!(resolve_fps(Some(&json!(60)), &mochi), 60);
        assert!(fps_limit_error("mochi_1", 60, &mochi).is_some());

        // Named-but-nonsense clamps to the sanity bounds (unchanged behavior), then the menu judges.
        assert_eq!(resolve_fps(Some(&json!(999)), &mochi), 60);
        assert_eq!(resolve_fps(Some(&json!(0)), &mochi), 1);

        // No declared default ⇒ the blanket, so a model that declares nothing is unchanged.
        let bare = payload(json!({}));
        assert_eq!(resolve_fps(None, &bare), THE_BLANKET_FPS);
        assert_eq!(default_fps(&bare), None);

        // An unhonorable default is not a rate anyone meant ⇒ the blanket, rather than propagating
        // a degenerate value into `frames = duration × fps`.
        for bad in [json!(0), json!(61), json!(-1), json!("30"), json!(null)] {
            let entry = payload(json!({ "defaults": { "fps": bad } }));
            assert_eq!(default_fps(&entry), None, "unhonorable default {bad}");
            assert_eq!(resolve_fps(None, &entry), THE_BLANKET_FPS);
        }

        // The live bug this closes, end to end: mochi at the blanket renders a 30fps prior 20% slow.
        let before = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "duration": 5,
            "modelManifestEntry": json!({ "limits": { "fps": [30] } }),
        })));
        assert_eq!(
            before.fps, THE_BLANKET_FPS,
            "no declared default ⇒ the old behavior"
        );
        assert_eq!(
            before.frame_count(),
            127,
            "5 × 25 = 125 → 127, and 127 % 6 == 1"
        );

        let after = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "duration": 5,
            "modelManifestEntry": Value::Object(mochi),
        })));
        assert_eq!(after.fps, 30, "the declared default is honored");
        assert_eq!(
            after.frame_count(),
            151,
            "the frame count the manifest documents"
        );
    }

    /// sc-12294 BLOCKER — the case the dropdown never produces but every raw path does.
    ///
    /// `1280x720` is the shipped `defaults.resolution` of the A14B T2V/I2V entries, so it is
    /// the single most common stored value. On `main` a blanket ÷32 floored it to 1280x704 by
    /// accident. Declaring ÷16 removes that accidental protection — so each model's cap must be
    /// enforced, or job retry / MCP / `POST /api/v1/jobs` / preset replay would hand an engine a
    /// geometry it rejects.
    ///
    /// sc-12308 changed what "legal" means per model, and this test spans both answers: the ÷16
    /// 14B family now renders 1280x720 as-is (it is exactly at their 921,600 cap), while the ÷32
    /// models (the 5B, scail2) still floor it to 1280x704 on their stride. Same stored value,
    /// two legal outcomes — which is the point of judging against [`ENGINE_GEOMETRY`] per model.
    ///
    /// Driven through the REAL manifest entries, but judged against [`ENGINE_GEOMETRY`] — the
    /// engine's truth, never the manifest's own claim. Reading the cap back out of the entry
    /// would make this vacuous exactly when it matters: delete a `maxPixels` and the area
    /// assertion would simply stop running. Judged independently, a deleted cap is RED here.
    #[test]
    fn stored_720p_is_legal_on_every_video_model() {
        for model in builtin_video_models() {
            let entry = model.as_object().expect("model entry object");
            let id = entry.get("id").and_then(Value::as_str).expect("id");
            let (_, want_multiple, want_max_pixels) = ENGINE_GEOMETRY
                .iter()
                .find(|(known, _, _)| known == &id)
                .unwrap_or_else(|| panic!("{id} covered by ENGINE_GEOMETRY"));

            let request = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": id, "width": 1280, "height": 720,
                "modelManifestEntry": model.clone(),
            })));

            let multiple = want_multiple.unwrap_or(DEFAULT_DIMENSION_MULTIPLE);
            assert_eq!(
                (request.width % multiple, request.height % multiple),
                (0, 0),
                "{id}: stored 1280x720 -> {}x{} is off the ÷{multiple} lattice its engine checks",
                request.width,
                request.height
            );
            if let Some(cap) = want_max_pixels {
                assert!(
                    (request.width as u64) * (request.height as u64) <= *cap,
                    "{id}: stored 1280x720 -> {}x{} = {} px exceeds the engine cap {cap} — \
                     both backends would now reject it",
                    request.width,
                    request.height,
                    (request.width as u64) * (request.height as u64)
                );
            }
        }
    }

    /// The fit normalizes a genuinely over-cap CUSTOM request into a legal geometry, keeping the
    /// shape of the reference's `_best_output_size` (aspect-preserving, grid-aligned, shrink-only).
    ///
    /// **sc-12308 reframed why this exists.** It used to be justified as mirroring mlx's
    /// `best_output_size` so the app "agreed with the backend that silently rescales". Neither
    /// backend rescales any more — both reject over-cap geometry — so this is now *app-layer
    /// normalization*: it is what keeps a custom over-cap request from reaching an engine that would
    /// reject it. It is no longer a mirror of engine code, so it is pinned on its own contract.
    ///
    /// Crucially it must NOT fire for anything advertised: `shipped_manifest_matches_each_engines_real_geometry`
    /// pins every bucket as a fixed point, and the 14B family's `1280x720` is exactly at its cap.
    #[test]
    fn area_fit_normalizes_only_genuinely_over_cap_requests() {
        // 14B family: the canonical 720p sits AT the cap (the check is `>`), so it is untouched.
        // This is the sc-12308 regression — it used to be refit to 1264x704, off every bucket.
        assert_eq!(1280 * 720, 921_600);
        assert_eq!(fit_to_max_pixels(1280, 720, 16, 921_600), (1280, 720));
        let at_cap = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "wan_2_2_i2v_14b", "width": 1280, "height": 720,
            "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 16, "maxPixels": 921_600 } }
        })));
        assert_eq!(
            (at_cap.width, at_cap.height),
            (1280, 720),
            "the 14B family's canonical 720p must survive normalization untouched"
        );

        // A genuinely over-cap custom request IS normalized: aspect-preserving, grid-aligned,
        // shrink-only, and inside the cap.
        let (w, h) = fit_to_max_pixels(1280, 1024, 16, 921_600);
        assert!((w as u64) * (h as u64) <= 921_600, "fits the cap");
        assert_eq!((w % 16, h % 16), (0, 0), "lands on the declared lattice");
        assert!(w <= 1280 && h <= 1024, "never upscales");
        let (orig, fitted) = (1280.0 / 1024.0, w as f64 / h as f64);
        assert!(
            (orig - fitted).abs() / orig < 0.05,
            "aspect preserved within 5%: {orig} vs {fitted}"
        );

        // The 5B keeps its own smaller budget, so ITS 720p is 704-tall and also a fixed point.
        assert_eq!(1280 * 704, 901_120);
        assert_eq!(fit_to_max_pixels(1280, 704, 32, 901_120), (1280, 704));
    }

    /// A model that declares no `maxPixels` is UNCONSTRAINED — the default-absent behavior that
    /// keeps every non-declaring model byte-identical to before the key existed. Also covers the
    /// infallibility contract: a typo'd cap the geometry could never honor falls back to no cap
    /// rather than emitting a degenerate size.
    #[test]
    fn absent_or_unhonorable_max_pixels_means_no_cap() {
        // No `maxPixels` → 1280x720 floors on stride alone and is NOT area-fitted.
        let uncapped = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "width": 1280, "height": 720,
            "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 16 } }
        })));
        assert_eq!((uncapped.width, uncapped.height), (1280, 720));
        assert!((uncapped.width as u64) * (uncapped.height as u64) > 901_120);

        // Same entry + a cap → fitted. This is what makes the assertion above meaningful.
        let capped = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "width": 1280, "height": 720,
            "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 16, "maxPixels": 901_120 } }
        })));
        assert_eq!((capped.width, capped.height), (1264, 704));

        // Unhonorable caps fall back to NO cap (never a degenerate size): the 256 floor means
        // nothing under 256×256 is satisfiable.
        for bad in [
            json!(0),
            json!(-1),
            json!(1.5),
            json!("901120"),
            json!(65_535),
        ] {
            let entry = payload(json!({ "limits": { "maxPixels": bad } }));
            assert_eq!(max_pixels_of(&entry), None, "unhonorable maxPixels {bad}");
        }
        // The smallest honorable cap is exactly the 256x256 floor.
        let floor = payload(json!({ "limits": { "maxPixels": 65_536 } }));
        assert_eq!(max_pixels_of(&floor), Some(65_536));
    }

    #[test]
    fn malformed_dimension_multiple_falls_back_to_32_without_panicking() {
        // `value % 0` panics; `from_payload` is infallible and must never crash on a
        // typo'd/hostile manifest entry. Non-`u64` shapes fall back to the 32 default
        // (the manifest is machine-authored — `as_u64`, matching the engines.rs reader).
        for bogus in [
            json!(0),
            json!(-16),
            json!("16"),
            json!(null),
            json!({}),
            json!(1.5),
        ] {
            let request = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "width": 1000, "height": 543,
                "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": bogus } }
            })));
            assert_eq!((request.width, request.height), (992, 512), "bogus={bogus}");
        }

        // `limits` present but not an object → default.
        let odd = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "width": 1000, "modelManifestEntry": { "limits": 7 }
        })));
        assert_eq!(odd.width, 992);
    }

    #[test]
    fn dimension_multiple_that_cannot_divide_256_falls_back_to_32() {
        // `floor_to_multiple` clamps up to a hard floor of 256, so a multiple that does
        // not divide 256 breaks the very invariant it declares: without this guard,
        // `1024` yielded 256x256 (`256 % 1024 == 256`) and nothing fell back. Magnitude
        // is not the tell — `96` is small and still off-lattice (`256 % 96 == 64`).
        for bogus in [
            json!(1024),
            json!(4096),
            json!(100_000),
            json!(96),
            json!(48),
        ] {
            let request = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "width": 1000, "height": 543,
                "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": bogus } }
            })));
            assert_eq!(
                (request.width, request.height),
                (992, 512),
                "bogus={bogus} must fall back to the 32 default"
            );
        }

        // The accepted set — every power of two dividing 256 — is honored, and the
        // resulting geometry is always on-lattice.
        for good in [1u32, 2, 4, 8, 16, 32, 64, 128, 256] {
            let request = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "width": 1000, "height": 543,
                "modelManifestEntry": {
                    "limits": { "requiresDimensionsMultipleOf": good }
                }
            })));
            assert_eq!(request.width % good, 0, "width off-lattice for {good}");
            assert_eq!(request.height % good, 0, "height off-lattice for {good}");
        }
    }

    #[test]
    fn reads_numeric_strings_and_carries_advanced_fields() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p",
            "duration": "4.5",
            "fps": "30",
            "seed": "42",
            "sourceAssetId": "asset_src",
            "personTrackId": "track_1",
            "lastFrameAssetId": "asset_last",
            "advanced": { "guidanceScale": 4.0, "steps": 20 },
            "modelManifestEntry": { "family": "ltx-video", "repo": "x" },
            "loras": [{ "path": "a.safetensors", "weight": 0.8 }]
        })));
        assert_eq!(request.duration, 4.5);
        assert_eq!(request.fps, 30);
        assert_eq!(request.seed, Some(42));
        assert_eq!(request.source_asset_id.as_deref(), Some("asset_src"));
        assert_eq!(request.person_track_id.as_deref(), Some("track_1"));
        assert_eq!(request.last_frame_asset_id.as_deref(), Some("asset_last"));
        assert_eq!(request.advanced.get("steps"), Some(&json!(20)));
        assert_eq!(
            request.model_manifest_entry.get("family"),
            Some(&json!("ltx-video"))
        );
        assert_eq!(request.loras.len(), 1);
    }

    #[test]
    fn parses_reference_asset_ids_dropping_blanks() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p",
            "mode": "reference_video_to_video",
            "sourceClipAssetId": "clip-a",
            "referenceAssetIds": ["ref-1", "  ", "ref-2", 42]
        })));
        assert_eq!(request.mode, "reference_video_to_video");
        assert_eq!(request.source_clip_asset_id.as_deref(), Some("clip-a"));
        assert_eq!(request.reference_asset_ids, vec!["ref-1", "ref-2"]);

        // Absent → empty, never a panic.
        let bare = VideoRequest::from_payload(&payload(json!({ "projectId": "p" })));
        assert!(bare.reference_asset_ids.is_empty());
    }

    #[test]
    fn parses_mv2v_and_ads2v_multi_source_fields() {
        // mv2v: multiple source clips, blanks/non-strings dropped.
        let mv2v = VideoRequest::from_payload(&payload(json!({
            "projectId": "p",
            "mode": "multi_video_to_video",
            "sourceClipAssetIds": ["clip-a", "  ", "clip-b", 7]
        })));
        assert_eq!(mv2v.source_clip_asset_ids, vec!["clip-a", "clip-b"]);

        // ads2v: source clip + reference clip + reference images.
        let ads2v = VideoRequest::from_payload(&payload(json!({
            "projectId": "p",
            "mode": "ads2v",
            "sourceClipAssetId": "clip-src",
            "referenceClipAssetId": "clip-ref",
            "referenceAssetIds": ["ref-1"]
        })));
        assert_eq!(ads2v.source_clip_asset_id.as_deref(), Some("clip-src"));
        assert_eq!(ads2v.reference_clip_asset_id.as_deref(), Some("clip-ref"));
        assert_eq!(ads2v.reference_asset_ids, vec!["ref-1"]);

        // Absent → empty / None, never a panic.
        let bare = VideoRequest::from_payload(&payload(json!({ "projectId": "p" })));
        assert!(bare.source_clip_asset_ids.is_empty());
        assert!(bare.reference_clip_asset_id.is_none());
    }

    #[test]
    fn raw_frame_count_rounds_duration_times_fps() {
        let request = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "stub", "duration": 2.0, "fps": 24
        })));
        assert_eq!(request.raw_frame_count(), 48);
        // An id off the named families takes the ladder's WAN fallback, NOT the raw count
        // (sc-12371 — see `video_frame_count`: that arm is where the real Wan engines carrying
        // non-Wan ids live, so it cannot be the raw arm it used to be). For a genuinely unknown id
        // like this one the only thing it decides is the procedural stub's placeholder length, and
        // that stays self-consistent either way: `generate_stub_video` renders `frame_count()`
        // frames and `stub_raw_settings` records the very same call.
        assert_eq!(request.frame_count(), wan_frame_count(48));
        assert_eq!(request.frame_count(), 45);
    }

    #[test]
    fn ltx_frame_count_snaps_to_8k_plus_1() {
        // Exact 8k+1 values are unchanged.
        assert_eq!(ltx_frame_count(9), 9);
        assert_eq!(ltx_frame_count(17), 17);
        assert_eq!(ltx_frame_count(121), 121);
        // Below the floor snaps up to 9.
        assert_eq!(ltx_frame_count(1), 9);
        assert_eq!(ltx_frame_count(8), 9);
        // Nearest wins; ties go to the lower 8k+1.
        assert_eq!(ltx_frame_count(13), 9); // |13-9|=4 == |17-13|=4 -> lower
        assert_eq!(ltx_frame_count(14), 17); // closer to 17
                                             // A real default: 6s * 25fps = 150 -> nearest of 145 / 153 -> 153.
        assert_eq!(ltx_frame_count(150), 153);
    }

    /// Every (duration, fps) pair the shipped `ltx_2_3` limits can reach, and the frame count this
    /// ladder produces for it — `limits.durations` x `limits.fps` in
    /// `config/manifests/builtin.models.jsonc`.
    ///
    /// sc-18808 mirrors this exact table into the MLX memory-calibration adapter
    /// (`crates/sceneworks-memory-adapter/src/bin/mlx.rs`,
    /// `ltx_frame_ladder_port_matches_the_transcribed_shipped_ladder`), which PORTS `ltx_frame_count`
    /// rather than calling it — that crate deliberately carries two dependencies and cannot take
    /// `sceneworks-core`'s bundled SQLite and image codecs. The adapter derives its accepted frame
    /// envelope `[97, 449]` from the ends of this table, so a silent change to the ladder here would
    /// move what a real-weight video capture will admit.
    ///
    /// Neither `ltx_frame_count_snaps_to_8k_plus_1` above nor anything else in this crate pinned a
    /// single one of these pairs, so before this test a ladder change reds in NO crate. This one
    /// does, and `sceneworks-core` is a workspace default member, so a plain `cargo test` catches
    /// it. If it reds, the adapter's copy and its `[97, 449]` envelope must move with it.
    #[test]
    fn ltx_frame_count_matches_the_sc_18808_calibration_ladder() {
        for (duration, fps, expected) in [
            (4, 24, 97),
            (4, 25, 97),
            (4, 30, 121),
            (6, 24, 145),
            (6, 25, 153),
            (6, 30, 177),
            (8, 24, 193),
            (8, 25, 201),
            (8, 30, 241),
            (10, 24, 241),
            (10, 25, 249),
            (10, 30, 297),
            (12, 24, 289),
            (12, 25, 297),
            (12, 30, 361),
            (15, 24, 361),
            (15, 25, 377),
            (15, 30, 449),
        ] {
            assert_eq!(
                ltx_frame_count(duration * fps),
                expected,
                "{duration}s at {fps}fps"
            );
            // Every reachable count is on the 1 + 8k lattice the LTX VAE requires.
            assert_eq!(expected % 8, 1, "{duration}s at {fps}fps");
        }
        // The ends the adapter derives its `[97, 449]` envelope from.
        assert_eq!(ltx_frame_count(4 * 24), 97);
        assert_eq!(ltx_frame_count(15 * 30), 449);
    }

    #[test]
    fn wan_frame_count_floors_to_4n_plus_1_min_5() {
        // Exact 1+4k values >= 5 are unchanged.
        assert_eq!(wan_frame_count(5), 5);
        assert_eq!(wan_frame_count(81), 81);
        // Floors to the 1+4k at or below raw (Python `raw - ((raw-1)%4)`).
        assert_eq!(wan_frame_count(48), 45); // 48-(47%4=3)
        assert_eq!(wan_frame_count(83), 81); // 83-(82%4=2)
        assert_eq!(wan_frame_count(8), 5); // 8-(7%4=3)
                                           // 5-frame floor for tiny counts.
        assert_eq!(wan_frame_count(1), 5);
        assert_eq!(wan_frame_count(4), 5);
    }

    #[test]
    fn mochi_frame_count_snaps_to_6k_plus_1_min_7() {
        // Exact 6k+1 values >= 7 are unchanged.
        assert_eq!(mochi_frame_count(7), 7);
        assert_eq!(mochi_frame_count(19), 19);
        assert_eq!(mochi_frame_count(151), 151);
        // Below the floor snaps up to 7 (6·1+1 — the smallest on-lattice count with more
        // than one latent frame, mirroring LTX's 9 = 8·1+1 and Wan's 5 = 4·1+1).
        assert_eq!(mochi_frame_count(1), 7);
        assert_eq!(mochi_frame_count(6), 7);
        // Nearest wins; ties go to the lower 6k+1 (the LTX rule).
        assert_eq!(mochi_frame_count(10), 7); // |10-7|=3 == |13-10|=3 -> lower
        assert_eq!(mochi_frame_count(11), 13); // closer to 13
                                               // The shipped default: 5s * 30fps = 150 -> 151 (1 + 6·25). Wan's FLOOR rule would
                                               // give 145 — accepted by the runtime (145 % 6 == 1) but silently 4.83s, not 5s.
        assert_eq!(mochi_frame_count(150), 151);
        assert_ne!(mochi_frame_count(150), wan_frame_count(150));
        // Every output lands on the runtime's lattice (`validate_request`: frames % 6 == 1)
        // and never rounds down below the 7-frame floor.
        for raw in 1..=400 {
            let frames = mochi_frame_count(raw);
            assert_eq!(
                frames % 6,
                1,
                "raw={raw} -> {frames} is off the 6k+1 lattice"
            );
            assert!(frames >= 7, "raw={raw} -> {frames} below the floor");
        }
    }

    #[test]
    fn frame_count_dispatches_by_model_family() {
        let ltx = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "ltx_2_3", "duration": 6.0, "fps": 25
        })));
        assert_eq!(ltx.frame_count(), ltx_frame_count(150));

        let wan = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "wan_2_2_t2v_14b", "duration": 3.0, "fps": 16
        })));
        assert_eq!(wan.frame_count(), wan_frame_count(48));

        // Mochi's shipped default (5s @ 30fps, the manifest's only fps): 150 -> 151.
        let mochi = VideoRequest::from_payload(&payload(json!({
            "projectId": "p", "model": "mochi_1", "duration": 5.0, "fps": 30
        })));
        assert_eq!(mochi.raw_frame_count(), 150);
        assert_eq!(mochi.frame_count(), 151);
        assert_eq!(mochi.frame_count(), mochi_frame_count(150));

        assert!(is_ltx_model("ltx_2_3_eros"));
        assert!(is_wan_model("wan_2_2"));
        assert!(!is_ltx_model("wan_2_2"));
        // Mochi is its own family — it must not fall through to the Wan floor.
        assert!(is_mochi_model("mochi_1"));
        // Prefix, not an exact id: a future `mochi_1_preview`/`mochi_2` must keep hitting
        // the 6k+1 lattice. Exact-matching `mochi_1` would drop it into `video_frame_count`'s
        // fallback arm -> the WAN 4k+1 stride -> off-lattice frames -> engine hard-reject.
        assert!(is_mochi_model("mochi_1_preview"));
        assert!(is_mochi_model("mochi_2"));
        assert!(!is_mochi_model("wan_2_2"));
        assert!(!is_wan_model("mochi_1"));
        assert!(!is_ltx_model("mochi_1"));
    }

    /// sc-12371: the ladder's fallback arm is the WAN stride, and that is load-bearing — NOT the
    /// "unknown model" default it reads as. `bernini`, `scail2_14b` and the in-place ComfyUI
    /// `external_base_*` ids are all Wan engines that `is_wan_model` does not match, and their
    /// generation arms hand the engine `wan_frame_count(raw)`. Reverting this arm to the raw count
    /// (its pre-sc-12371 shape) makes each one's sidecar record a clip length the rendered file does
    /// not have.
    ///
    /// DISCRIMINATING BY CONSTRUCTION: 150 is deliberately OFF the 4k+1 lattice
    /// (`wan_frame_count(150) == 149`), so a raw fallback is RED here. Probing an already-on-lattice
    /// count (149, 81, ...) would agree with BOTH fallbacks and pin nothing.
    #[test]
    fn video_frame_count_fallback_is_the_wan_stride_not_the_raw_count() {
        assert_ne!(
            wan_frame_count(150),
            150,
            "the probe must discriminate: 150 has to be OFF the 4k+1 lattice or this test \
             passes with the fallback reverted to `raw`"
        );
        for model in ["bernini", "scail2_14b", "external_base_wan22_comfyui"] {
            assert_eq!(
                video_frame_count(model, 150),
                wan_frame_count(150),
                "{model} drives a Wan engine, so the ladder must return the Wan stride its \
                 generation arm hands the engine — not the unsnapped raw count"
            );
        }
        // The named families keep their own strides — the fallback must not swallow them.
        assert_eq!(video_frame_count("ltx_2_3", 150), ltx_frame_count(150));
        assert_eq!(video_frame_count("mochi_1", 150), mochi_frame_count(150));
        assert_eq!(video_frame_count("wan_2_2", 150), wan_frame_count(150));
        // ...and those three strides are mutually distinct at 150, so the arms above are really
        // dispatching rather than all collapsing onto one lattice.
        assert_eq!((ltx_frame_count(150), mochi_frame_count(150)), (153, 151));
    }

    /// sc-12371: `frame_count()` — what every asset sidecar records — must BE the shared ladder, so
    /// it cannot drift from what the worker's arms hand the engine. Pinned on the Wan-engine ids
    /// whose prefixes the family predicates do not match, which is exactly where the two
    /// implementations used to disagree (149 rendered vs 150 recorded).
    #[test]
    fn frame_count_is_the_shared_ladder_for_wan_engines_off_the_prefix() {
        for model in ["bernini", "scail2_14b", "external_base_wan22_comfyui"] {
            let request = VideoRequest::from_payload(&payload(json!({
                "projectId": "p", "model": model, "duration": 6.0, "fps": 25
            })));
            assert_eq!(request.raw_frame_count(), 150);
            assert_eq!(
                request.frame_count(),
                video_frame_count(model, 150),
                "{model}: the sidecar's frame count must resolve through the shared ladder"
            );
            assert_eq!(
                request.frame_count(),
                149,
                "{model}: the Wan engine renders 149 at the 6s x 25fps default, so the asset \
                 must not claim the unsnapped 150"
            );
        }
    }

    // ==================================================================================
    // Video memory admission (sc-18814)
    // ==================================================================================

    /// A selector that answers from a fixed script keyed by frame count, so the gate's own
    /// composition logic is what is under test rather than any real budget.
    struct ScriptedSelector {
        answers: Vec<(u32, VideoRungSelection)>,
        seen: Vec<VideoAdmissionGeometry>,
    }

    impl ScriptedSelector {
        fn new(answers: Vec<(u32, VideoRungSelection)>) -> Self {
            Self {
                answers,
                seen: Vec::new(),
            }
        }
    }

    impl VideoStrategySelector for ScriptedSelector {
        fn select(&mut self, geometry: VideoAdmissionGeometry) -> VideoRungSelection {
            self.seen.push(geometry);
            self.answers
                .iter()
                .find(|(frames, _)| *frames == geometry.estimate_frames())
                .map(|(_, answer)| *answer)
                .unwrap_or(VideoRungSelection::Undecidable)
        }
    }

    fn selected(rung: StrategyRung, needed_gb: f64) -> VideoRungSelection {
        VideoRungSelection::Selected {
            rung,
            needed_gb,
            available_gb: 128.0,
        }
    }

    /// The number of `type: "video"` entries in the shipped `builtin.models.jsonc`.
    ///
    /// The tripwire: a video model added or removed without updating this trips every test driven
    /// by [`shipped_video_model_ids`], so none of them can silently stop covering a model. Same
    /// mechanism, same reason, as `sceneworks-worker`'s `pinned_engine_geometry::EXPECTED_VIDEO_IDS`
    /// count guard (`shipped_video_limits`, sc-12409) — and deliberately not a second hand-written
    /// id list beside it, which is what let `wan_2_2_vace_fun_14b` fall out of this module's
    /// coverage entirely (sc-18814 review).
    /// 13 = the ten pre-17137 families plus the MiniMax-H3 pair (`minimax_h3`,
    /// `minimax_h3_ref`) and LTX-2.5.
    const EXPECTED_SHIPPED_VIDEO_COUNT: usize = 13;

    /// Every video model id plus its declared generation modes in the shipped manifest. Keeping the
    /// modes beside the id is load-bearing for the routing-surface check: probing arbitrary generic
    /// modes let VACE-Fun look reachable through an unsupported t2v path while its only declared
    /// `replace_person` path was still rejected (SC-18826 review).
    fn shipped_video_models() -> Vec<(String, Vec<String>)> {
        let raw = crate::builtin_manifests::BUILTIN_MANIFESTS
            .iter()
            .find(|(name, _)| *name == "builtin.models.jsonc")
            .map(|(_, contents)| *contents)
            .expect("builtin.models.jsonc present in BUILTIN_MANIFESTS");
        let manifest: Value = serde_json::from_str(&crate::jsonc::strip_jsonc_comments(raw))
            .expect("builtin.models.jsonc parses as JSON");
        let models: Vec<(String, Vec<String>)> = manifest
            .get("models")
            .and_then(Value::as_array)
            .expect("builtin.models.jsonc has a models array")
            .iter()
            .filter(|model| model.get("type").and_then(Value::as_str) == Some("video"))
            .map(|model| {
                let id = model
                    .get("id")
                    .and_then(Value::as_str)
                    .expect("every shipped video model declares an id")
                    .to_owned();
                let modes = model
                    .get("capabilities")
                    .and_then(Value::as_array)
                    .expect("every shipped video model declares capabilities")
                    .iter()
                    .map(|mode| {
                        mode.as_str()
                            .expect("every video capability is a string")
                            .to_owned()
                    })
                    .collect();
                (id, modes)
            })
            .collect();
        let ids: Vec<&str> = models.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(
            models.len(),
            EXPECTED_SHIPPED_VIDEO_COUNT,
            "a video model was added/removed in builtin.models.jsonc — update \
             EXPECTED_SHIPPED_VIDEO_COUNT, give it a `vae_full_res_channels` entry (or name it \
             unmodelled), and confirm its routing surface; do not let it go uncovered: {ids:?}"
        );
        models
    }

    /// Every video model id in manifest order. The admission/geometry tests share this projection
    /// with the exact-mode routing check above, so neither can silently lose a shipped entry.
    fn shipped_video_model_ids() -> Vec<String> {
        shipped_video_models()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Every catalog video family this gate answers for: the shipped set, plus `mochi_1`.
    ///
    /// `mochi_1` is the one asymmetry: it has a real `VIDEO_MODEL_CAPS` row (both lanes routed) but
    /// **no shipped manifest entry**, so it
    /// is reachable through the routing predicates and must stay covered by the surface tests even
    /// though the manifest-derived list cannot produce it.
    fn all_video_families() -> Vec<String> {
        let mut families = shipped_video_model_ids();
        families.push("mochi_1".to_owned());
        families
    }

    /// AC 2 — the per-family backend surface is CONDITIONAL, and the gate reads it from the
    /// routing catalog rather than assuming uniformity.
    ///
    /// Anti-vacuity is explicit: the candle column must contain BOTH values, so a
    /// `routed: true`-everywhere regression cannot pass, and each asymmetric family is named.
    #[test]
    fn video_admission_surface_is_conditional_per_family_and_lane() {
        let families = all_video_families();
        let mlx: Vec<bool> = families
            .iter()
            .map(|model| video_admission_surface(model, VideoLane::Mlx).routed)
            .collect();
        let candle: Vec<bool> = families
            .iter()
            .map(|model| video_admission_surface(model, VideoLane::Candle).routed)
            .collect();

        // Every catalog video family is MLX-routed. SC-18826 closed VACE-Fun's missing-row defect,
        // so no exception remains to hide a future omission.
        for (model, routed) in families.iter().zip(&mlx) {
            assert!(
                *routed,
                "{model}: MLX routing surface is not what the catalog states"
            );
        }
        assert!(
            !video_admission_surface("wan_2_2_vace_fun_14b", VideoLane::Candle).routed,
            "wan_2_2_vace_fun_14b is intentionally MLX-only; no Candle provider exists"
        );
        // The candle column is NOT uniform. If it ever becomes so, this test must be re-derived
        // rather than relaxed.
        assert!(
            candle.contains(&true) && candle.contains(&false),
            "the candle video surface must carry both values, else the conditionality this gate \
             exists to express is vacuous: {candle:?}"
        );

        // The two asymmetric families, named.
        assert!(
            !video_admission_surface("krea_realtime_14b", VideoLane::Candle).routed,
            "krea_realtime_14b has no candle engine at all (catalog.rs:936)"
        );
        assert!(
            video_admission_surface("krea_realtime_14b", VideoLane::Mlx).routed,
            "krea_realtime_14b IS MLX-routed, so the candle answer above is a lane difference, \
             not an unknown model"
        );
        assert!(
            video_admission_surface("scail2_14b", VideoLane::Candle).routed,
            "scail2_14b reaches candle through its own distinct engine (sc-6837) even though its \
             candle_video_routed column is false — reading the column alone would be wrong"
        );
    }

    /// The surface is not re-derived: it agrees with the routing predicates the worker actually
    /// dispatches on, driven with realistic payloads over the shipped-manifest-derived family list.
    ///
    /// SC-18826 closed the former VACE-Fun disagreement. The retained empty set is a tripwire: a
    /// future mismatch between table membership and mode eligibility must be explained rather than
    /// absorbed as a new exception.
    #[test]
    fn video_admission_surface_matches_the_routing_catalog() {
        /// The shipped video ids whose catalog answer is internally inconsistent, with the story
        /// that owns the inconsistency. Empty is the goal state, and the current state: the last
        /// row (`minimax_h3_ref`, whose only mode was withheld from `video_mode_is_mlx_eligible`
        /// pending a `MultiReference` conditioning declaration) was deleted by sc-18650, which
        /// aligned the conditioning requirement to the engines' ordered omni-reference surface
        /// and restored the arm.
        const CATALOG_MLX_DISAGREEMENTS: &[&str] = &[];

        let shipped = shipped_video_models();
        let mut observed_disagreements = Vec::new();
        for model in all_video_families() {
            let model = model.as_str();
            let mlx_predicate = if model == "mochi_1" {
                // The sole routed-but-unshipped family is t2v-only by its provider descriptor.
                crate::jobs_store::video_mode_is_mlx_eligible(model, "text_to_video")
            } else {
                let (_, declared_modes) = shipped
                    .iter()
                    .find(|(id, _)| id == model)
                    .unwrap_or_else(|| {
                        panic!("{model}: unexpected routed model outside the manifest")
                    });
                declared_modes
                    .iter()
                    .any(|mode| crate::jobs_store::video_mode_is_mlx_eligible(model, mode))
            };
            let mlx_surface = video_admission_surface(model, VideoLane::Mlx).routed;
            if mlx_surface == mlx_predicate {
                assert!(
                    !CATALOG_MLX_DISAGREEMENTS.contains(&model),
                    "{model} is listed as a known catalog disagreement but the two sides now \
                     AGREE — sc-18826 has been fixed; drop it from CATALOG_MLX_DISAGREEMENTS and \
                     from the `video_admission_surface` doc table"
                );
            } else {
                // Collected rather than panicked here: the after-loop equality against
                // `CATALOG_MLX_DISAGREEMENTS` is what decides whether a disagreement is owned
                // (named with its story above) or a new sc-18826-class gap.
                observed_disagreements.push(model.to_owned());
            }

            let t2v = payload(json!({ "model": model, "mode": "text_to_video" }));
            let i2v = payload(json!({
                "model": model,
                "mode": "image_to_video",
                "sourceAssetId": "asset_1",
            }));
            let animate = payload(json!({
                "model": model,
                "mode": "animate_character",
                "referenceAssetId": "asset_1",
                "sourceClipAssetId": "clip_1",
            }));
            let ref2va = payload(json!({
                "model": model,
                "mode": "reference_to_video",
                "referenceAssetIds": ["asset_1"],
            }));
            let candle_predicate = [&t2v, &i2v, &animate, &ref2va].into_iter().any(|payload| {
                crate::jobs_store::video_request_candle_eligible(model, payload)
                    || crate::jobs_store::scail2_animate_candle_eligible(model, payload)
                    || crate::jobs_store::bernini_video_candle_eligible(model, payload)
            });
            assert_eq!(
                video_admission_surface(model, VideoLane::Candle).routed,
                candle_predicate,
                "{model}: candle surface disagrees with the candle routing predicates"
            );
        }
        assert_eq!(
            observed_disagreements, CATALOG_MLX_DISAGREEMENTS,
            "the set of shipped video ids whose MLX table membership disagrees with \
             video_mode_is_mlx_eligible has changed — a NEW one is an unowned sc-18826-class gap \
             and must not be absorbed silently"
        );
    }

    /// `svd` is candle image→video ONLY (`catalog.rs:894`) — the conditionality is per MODE, not
    /// only per model, and the predicate this surface is pinned against knows it.
    #[test]
    fn svd_is_candle_image_to_video_only() {
        assert!(
            !crate::jobs_store::video_request_candle_eligible(
                "svd",
                &payload(json!({ "model": "svd", "mode": "text_to_video" })),
            ),
            "svd has no candle txt2video route"
        );
        assert!(
            crate::jobs_store::video_request_candle_eligible(
                "svd",
                &payload(json!({
                    "model": "svd",
                    "mode": "image_to_video",
                    "sourceAssetId": "asset_1",
                })),
            ),
            "svd IS candle-routed for image_to_video, so the line above is a mode difference"
        );
    }

    /// The write bound is a CONSTANT-VOXEL surface, not a frame count: the two figures this epic
    /// quotes for LTX are the same bound seen at two areas.
    #[test]
    fn single_pass_decode_frame_cap_is_a_constant_voxel_surface() {
        // 1280x704 = 901,120 px, the shipped 14B/LTX landscape bucket.
        assert_eq!(
            single_pass_decode_frame_cap("ltx_2_3", VideoLane::Mlx, 1280, 704),
            Some(297)
        );
        // 768x512 = 393,216 px, the blanket default geometry.
        assert_eq!(
            single_pass_decode_frame_cap("ltx_2_3", VideoLane::Mlx, 768, 512),
            Some(682)
        );

        // Both caps sit just under the same 268,435,455-output-voxel surface for LTX's 8 channels,
        // and one more frame at either area would cross it.
        for (width, height) in [(1280_u32, 704_u32), (768, 512)] {
            let cap =
                single_pass_decode_frame_cap("ltx_2_3", VideoLane::Mlx, width, height).unwrap();
            let voxels = u64::from(width) * u64::from(height) * u64::from(cap);
            assert!(
                voxels * 8 <= MAX_WRITABLE_ELEMS,
                "{width}x{height} f{cap}: the cap itself must be writable"
            );
            assert!(
                (voxels + u64::from(width) * u64::from(height)) * 8 > MAX_WRITABLE_ELEMS,
                "{width}x{height} f{}: one frame past the cap must NOT be writable, else the cap \
                 is not tight",
                cap + 1
            );
        }

        // A denser VAE caps far earlier at the same area — the bound is per-model, never a
        // hardcoded LTX number.
        assert_eq!(
            single_pass_decode_frame_cap("krea_realtime_14b", VideoLane::Mlx, 768, 512),
            Some(56),
            "the Wan z16 VAE's 96 full-res channels cap 12x earlier than LTX's 8"
        );
    }

    /// AC — the tiling cap is a LOCAL MAXIMUM strictly inside the frame envelope, so a request
    /// above it must not be graded on its own tiled geometry alone.
    #[test]
    fn the_decode_cap_joins_the_graded_set_only_when_it_is_interior() {
        // Below the cap: one geometry, single-pass, and it IS the interior maximum.
        let under = video_admission_geometries("ltx_2_3", VideoLane::Mlx, 1280, 704, 241, None);
        assert_eq!(under.len(), 1);
        assert_eq!(under[0].role, VideoGeometryRole::Requested);
        assert_eq!(under[0].decode_pass, VideoDecodePass::SinglePass);

        // Exactly at the cap: still single-pass, still one geometry.
        let at = video_admission_geometries("ltx_2_3", VideoLane::Mlx, 1280, 704, 297, None);
        assert_eq!(at.len(), 1);
        assert_eq!(at[0].decode_pass, VideoDecodePass::SinglePass);

        // Above the cap: the request is tiled (cheaper), and the cap — the expensive interior
        // maximum — is added.
        let over = video_admission_geometries("ltx_2_3", VideoLane::Mlx, 1280, 704, 305, None);
        assert_eq!(over.len(), 2, "the cap must join the set: {over:?}");
        assert_eq!(over[0].frames, 305);
        assert_eq!(over[0].decode_pass_frames, 305);
        assert_eq!(over[0].estimate_frames(), 305);
        assert_eq!(over[0].decode_pass, VideoDecodePass::Tiled);
        assert_eq!(over[1].frames, 305);
        assert_eq!(over[1].decode_pass_frames, 297);
        assert_eq!(over[1].estimate_frames(), 297);
        assert_eq!(over[1].role, VideoGeometryRole::SinglePassDecodeCap);
        assert_eq!(over[1].decode_pass, VideoDecodePass::SinglePass);
        assert!(
            over[1].decode_pass_voxels() < over[0].decode_pass_voxels(),
            "the cap geometry has FEWER per-pass voxels than the request, which is exactly why \
             grading only the requested decode regime would miss it"
        );
    }

    /// No shipped video model may reach [`vae_full_res_channels`]'s `_ => None` fallthrough by
    /// accident.
    ///
    /// The production function must stay total (a community / user-imported id of epic 14015 is a
    /// legitimate unmapped input and must not panic), so the "adding a model is a deliberate act"
    /// posture `pinned_engine_geometry::expected_max_pixels` enforces with a panic is enforced
    /// HERE instead — on the same shipped-manifest-derived list, with the same count tripwire. A
    /// new shipped video family either gets a channel entry or is named unmodelled with its
    /// reason; falling through silently gives it `decode_cap_modelled: false` and an unstated,
    /// uncovered decode envelope.
    #[test]
    fn every_shipped_video_family_is_mapped_or_named_unmodelled() {
        // MiniMax-H3 is deliberately unmodelled on both lanes. Its Candle base route is real as of
        // sc-20755, but the provider's reference-parity fixed 256/64 spatial tiler does not consume
        // gen-core's writable-element VaeTiling planner; inventing a channel transcription would
        // state a cap the engine does not enforce. MLX remains terminal-campaign-owned, and the
        // Ref2VA joins the same unmodelled Candle set in sc-20756.
        for (lane, deliberately_unmodelled) in [
            (VideoLane::Mlx, &["svd", "minimax_h3", "minimax_h3_ref"][..]),
            (VideoLane::Candle, &["minimax_h3", "minimax_h3_ref"][..]),
        ] {
            let mut modelled = 0_usize;
            for model in shipped_video_model_ids() {
                match vae_full_res_channels(&model, lane) {
                    Some(channels) => {
                        assert!(
                            !deliberately_unmodelled.contains(&model.as_str()),
                            "{lane:?}/{model} is listed as deliberately unmodelled but now \
                             declares {channels} channels — reconcile the list with the table"
                        );
                        assert!(channels > 0, "{lane:?}/{model} declares zero channels");
                        modelled += 1;
                    }
                    None => assert!(
                        deliberately_unmodelled.contains(&model.as_str()),
                        "shipped video model {lane:?}/{model} fell through \
                         vae_full_res_channels' `_ => None` arm"
                    ),
                }
            }
            assert_eq!(
                modelled,
                EXPECTED_SHIPPED_VIDEO_COUNT - deliberately_unmodelled.len()
            );
            assert!(modelled > 0);
        }
    }

    /// SVD is modelled only where a provider-owned write bound is load-bearing, and classification
    /// follows the largest actual decode call rather than the total clip length.
    #[test]
    fn svd_is_lane_specific_and_uses_the_resolved_decode_chunk() {
        assert_eq!(vae_full_res_channels("svd", VideoLane::Mlx), None);
        assert_eq!(vae_full_res_channels("svd", VideoLane::Candle), Some(256));
        assert!(!video_admission_surface("svd", VideoLane::Mlx).decode_cap_modelled);
        assert!(
            video_admission_surface("svd", VideoLane::Candle).decode_cap_modelled,
            "the Candle decoder consumes its exported authority"
        );
        for (width, height) in [(1024, 576), (576, 1024)] {
            assert_eq!(
                single_pass_decode_frame_cap("svd", VideoLane::Candle, width, height),
                Some(14),
                "{width}x{height}"
            );
        }

        let mlx = video_admission_geometries("svd", VideoLane::Mlx, 1024, 576, 25, Some(8));
        assert_eq!(mlx.len(), 1);
        assert_eq!(mlx[0].frames, 25);
        assert_eq!(mlx[0].decode_pass_frames, 8);
        assert_eq!(mlx[0].decode_pass, VideoDecodePass::Unmodelled);

        let product_default =
            video_admission_geometries("svd", VideoLane::Candle, 1024, 576, 25, Some(8));
        assert_eq!(product_default.len(), 1);
        assert_eq!(product_default[0].frames, 25);
        assert_eq!(product_default[0].decode_pass_frames, 8);
        assert_eq!(product_default[0].estimate_frames(), 25);
        assert_eq!(product_default[0].decode_pass, VideoDecodePass::SinglePass);

        let library_default =
            video_admission_geometries("svd", VideoLane::Candle, 1024, 576, 25, None);
        assert_eq!(library_default.len(), 2);
        assert_eq!(library_default[0].decode_pass_frames, 25);
        assert_eq!(library_default[0].estimate_frames(), 25);
        assert_eq!(library_default[0].decode_pass, VideoDecodePass::Tiled);
        assert_eq!(library_default[1].frames, 25);
        assert_eq!(library_default[1].decode_pass_frames, 14);
        assert_eq!(library_default[1].estimate_frames(), 14);
        assert_eq!(library_default[1].decode_pass, VideoDecodePass::SinglePass);

        assert_eq!(largest_decode_pass_frames(25, Some(0)), 1);
        assert_eq!(largest_decode_pass_frames(25, Some(64)), 25);
        assert_eq!(largest_decode_pass_frames(25, None), 25);
    }

    /// The request runs at ONE rung, so the answer is the deepest any graded geometry required.
    #[test]
    fn video_admission_selects_the_deepest_rung_the_graded_set_requires() {
        let mut selector = ScriptedSelector::new(vec![
            (305, selected(StrategyRung::Resident, 40.0)),
            (297, selected(StrategyRung::BoundedDecode, 92.0)),
        ]);
        let verdict = video_admission(
            "ltx_2_3",
            VideoLane::Mlx,
            1280,
            704,
            305,
            None,
            &mut selector,
        );
        let VideoAdmission::Admitted { rung, geometry, .. } = verdict else {
            panic!("expected admission, got {verdict:?}");
        };
        assert_eq!(rung, StrategyRung::BoundedDecode);
        assert_eq!(
            geometry.role,
            VideoGeometryRole::SinglePassDecodeCap,
            "the CAP bound the choice, not the frame count the caller typed"
        );
        assert_eq!(selector.seen.len(), 2);
    }

    #[test]
    fn video_admission_same_rung_is_bound_by_the_higher_peak_geometry() {
        let mut selector = ScriptedSelector::new(vec![
            (305, selected(StrategyRung::StagedResidency, 63.8)),
            (297, selected(StrategyRung::StagedResidency, 94.3)),
        ]);
        let verdict = video_admission(
            "ltx_2_3",
            VideoLane::Mlx,
            1280,
            704,
            305,
            None,
            &mut selector,
        );
        let VideoAdmission::Admitted {
            rung,
            geometry,
            needed_gb,
            ..
        } = verdict
        else {
            panic!("expected admission, got {verdict:?}");
        };
        assert_eq!(rung, StrategyRung::StagedResidency);
        assert_eq!(needed_gb, 94.3);
        assert_eq!(geometry.role, VideoGeometryRole::SinglePassDecodeCap);
    }

    #[test]
    fn video_admission_exact_tie_keeps_the_canonical_first_geometry() {
        let mut selector = ScriptedSelector::new(vec![
            (305, selected(StrategyRung::StagedResidency, 63.8)),
            (297, selected(StrategyRung::StagedResidency, 63.8)),
        ]);
        let verdict = video_admission(
            "ltx_2_3",
            VideoLane::Mlx,
            1280,
            704,
            305,
            None,
            &mut selector,
        );
        let VideoAdmission::Admitted { geometry, .. } = verdict else {
            panic!("expected admission, got {verdict:?}");
        };
        assert_eq!(
            geometry.role,
            VideoGeometryRole::Requested,
            "exact finite ties keep video_admission_geometries' canonical first entry"
        );
    }

    /// The same request graded WITHOUT the cap geometry would have been admitted resident — the
    /// concrete consequence of the non-monotonicity, asserted as a real **counterfactual**.
    ///
    /// Both halves run the production `video_admission` against the identical script and the
    /// identical geometry; the only thing that differs is whether the family's VAE is modelled, so
    /// only one of them puts the cap in the graded set. That is what makes this a counterfactual
    /// rather than a restatement: the earlier version of this test constructed a `ScriptedSelector`
    /// and asserted it returned what it had been seeded with, which exercised no production code
    /// at all (sc-18814 review).
    #[test]
    fn grading_only_the_request_would_have_understated_the_rung() {
        // Identical for both runs: 305 frames answers resident, the 297-frame cap answers
        // bounded-decode. A family whose cap is never graded can therefore only ever see the first.
        let script = || {
            ScriptedSelector::new(vec![
                (305, selected(StrategyRung::Resident, 40.0)),
                (297, selected(StrategyRung::BoundedDecode, 92.0)),
            ])
        };

        // `svd`'s VAE is deliberately unmodelled, so `video_admission_geometries` yields the
        // request alone — the counterfactual "grade only what the caller typed".
        let mut request_only = script();
        let understated = video_admission(
            "svd",
            VideoLane::Mlx,
            1280,
            704,
            305,
            None,
            &mut request_only,
        );
        assert_eq!(request_only.seen.len(), 1, "{:?}", request_only.seen);
        assert_eq!(request_only.seen[0].role, VideoGeometryRole::Requested);
        let VideoAdmission::Admitted { rung, .. } = understated else {
            panic!("expected admission, got {understated:?}");
        };
        assert_eq!(
            rung,
            StrategyRung::Resident,
            "grading the request alone sees only the cheap tiled geometry"
        );

        // LTX at the same geometry DOES model its VAE, so the interior cap joins the set and the
        // answer changes — with nothing else about the request or the selector different.
        let mut with_cap = script();
        let correct = video_admission(
            "ltx_2_3",
            VideoLane::Mlx,
            1280,
            704,
            305,
            None,
            &mut with_cap,
        );
        assert_eq!(with_cap.seen.len(), 2, "{:?}", with_cap.seen);
        let VideoAdmission::Admitted { rung, geometry, .. } = correct else {
            panic!("expected admission, got {correct:?}");
        };
        assert_eq!(rung, StrategyRung::BoundedDecode);
        assert_eq!(geometry.role, VideoGeometryRole::SinglePassDecodeCap);
    }

    #[test]
    fn video_admission_refuses_when_any_graded_geometry_rejects() {
        let mut selector = ScriptedSelector::new(vec![
            (305, selected(StrategyRung::Resident, 40.0)),
            (
                297,
                VideoRungSelection::Reject {
                    needed_gb: 94.3,
                    available_gb: 63.8,
                },
            ),
        ]);
        let verdict = video_admission(
            "ltx_2_3",
            VideoLane::Mlx,
            1280,
            704,
            305,
            None,
            &mut selector,
        );
        let VideoAdmission::Refused {
            message, geometry, ..
        } = verdict
        else {
            panic!("expected refusal, got {verdict:?}");
        };
        assert_eq!(geometry.role, VideoGeometryRole::SinglePassDecodeCap);
        // The house convention: name the model, what was asked, the budget, and the lever.
        assert!(message.starts_with("ltx_2_3: "), "{message}");
        assert!(message.contains("94.3 GB"), "{message}");
        assert!(message.contains("63.8 GB"), "{message}");
        assert!(message.contains("Reduce the resolution"), "{message}");
        // ...and it must NOT quote the caller's 305 frames, which are not the problem.
        assert!(
            message.contains("297-frame single-pass decode limit"),
            "a cap-bound refusal must name the cap: {message}"
        );
        assert!(
            !message.contains("305"),
            "quoting the requested frame count here would send the caller to shorten a clip that \
             is not what bound the decision: {message}"
        );
    }

    /// A requested-geometry refusal quotes the request, so the message above is not simply always
    /// the cap wording.
    #[test]
    fn a_requested_geometry_refusal_quotes_the_request() {
        let mut selector = ScriptedSelector::new(vec![(
            241,
            VideoRungSelection::Reject {
                needed_gb: 80.0,
                available_gb: 60.0,
            },
        )]);
        let verdict = video_admission(
            "ltx_2_3",
            VideoLane::Mlx,
            1280,
            704,
            241,
            None,
            &mut selector,
        );
        let VideoAdmission::Refused { message, .. } = verdict else {
            panic!("expected refusal, got {verdict:?}");
        };
        assert!(message.contains("1280x704 x 241 frames"), "{message}");
        assert!(!message.contains("single-pass decode limit"), "{message}");
    }

    /// Never block without evidence: an ungradable request is not a refusal.
    #[test]
    fn video_admission_is_undecidable_when_nothing_is_gradable() {
        let mut selector = ScriptedSelector::new(Vec::new());
        assert_eq!(
            video_admission(
                "ltx_2_3",
                VideoLane::Mlx,
                1280,
                704,
                241,
                None,
                &mut selector,
            ),
            VideoAdmission::Undecidable
        );
        assert_eq!(selector.seen.len(), 1, "the geometry was still offered");
    }

    /// An undecidable geometry contributes nothing rather than vetoing a decided sibling.
    #[test]
    fn one_undecidable_geometry_does_not_veto_a_decided_one() {
        let mut selector =
            ScriptedSelector::new(vec![(297, selected(StrategyRung::StagedResidency, 70.0))]);
        let verdict = video_admission(
            "ltx_2_3",
            VideoLane::Mlx,
            1280,
            704,
            305,
            None,
            &mut selector,
        );
        let VideoAdmission::Admitted { rung, geometry, .. } = verdict else {
            panic!("expected admission, got {verdict:?}");
        };
        assert_eq!(rung, StrategyRung::StagedResidency);
        assert_eq!(geometry.role, VideoGeometryRole::SinglePassDecodeCap);
    }

    /// A family with no route on the lane gets NO memory decision — distinct from a refusal, and
    /// the selector is never even called.
    #[test]
    fn an_unrouted_family_gets_no_decision_on_that_lane() {
        // 49 frames at 768x512 is under the Wan z16 VAE's 56-frame single-pass cap, so the graded
        // set is one geometry and the selector-call count below is unambiguous.
        let mut selector = ScriptedSelector::new(vec![(49, selected(StrategyRung::Resident, 1.0))]);
        assert_eq!(
            video_admission(
                "krea_realtime_14b",
                VideoLane::Candle,
                768,
                512,
                49,
                None,
                &mut selector,
            ),
            VideoAdmission::NotRouted
        );
        assert!(
            selector.seen.is_empty(),
            "an unrouted family must not reach the selector"
        );
        // The same model on the lane it IS routed on reaches the selector, so the assertion above
        // is about the LANE and not about the model being unknown.
        assert!(matches!(
            video_admission(
                "krea_realtime_14b",
                VideoLane::Mlx,
                768,
                512,
                49,
                None,
                &mut selector,
            ),
            VideoAdmission::Admitted {
                rung: StrategyRung::Resident,
                ..
            }
        ));
        assert_eq!(selector.seen.len(), 1);
    }

    /// The frame count reaching the gate is the one the engine renders, so the gate and the asset
    /// sidecar cannot disagree about which geometry was admitted.
    #[test]
    fn the_graded_frame_count_is_the_engine_snapped_one() {
        let snapped = ltx_frame_count(305);
        assert_eq!(snapped, 305, "305 = 8*38 + 1 is already on the LTX lattice");
        let geometries =
            video_admission_geometries("ltx_2_3", VideoLane::Mlx, 1280, 704, snapped, None);
        assert_eq!(geometries[0].frames, snapped);
        // And the cap itself is on the same lattice, so admitting at it is a geometry the engine
        // could actually be asked for.
        assert_eq!(ltx_frame_count(297), 297);
    }

    #[test]
    fn video_options_step_cache_defaults_off_and_validates_multistep_routes() {
        let entry_for = |id: &str| -> JsonObject {
            if let Some(spec) = crate::registry::builtin_model_spec(id) {
                return spec.project(None).as_object().unwrap().clone();
            }
            json!({
                "id": id,
                "type": "video",
                "capabilities": ["text_to_video"],
                "optionRouteFacts": {
                    "videoMlxRouted": true,
                    "candleVideoRouted": true,
                    "candleVideoI2v": false,
                    "candleVideoVace": true,
                    "candleVideoLora": true
                }
            })
            .as_object()
            .unwrap()
            .clone()
        };
        let wan_entry = entry_for("wan_2_2");
        let wan_14b_entry = entry_for("wan_2_2_t2v_14b");
        let ltx25_entry = entry_for("ltx_2_5");
        let mochi_entry = entry_for("mochi_1");

        let default_payload = json!({
            "projectId": "p",
            "model": "wan_2_2",
            "mode": "text_to_video",
            "prompt": "ocean waves"
        });
        let default_resolved = crate::request_validation::resolve(
            "video",
            default_payload.as_object().unwrap(),
            &wan_entry,
        )
        .expect("default resolves");
        let default_req =
            VideoRequest::from_resolved(default_payload.as_object().unwrap(), &default_resolved)
                .expect("default binds");
        assert!(default_req.options().step_cache.is_none());
        assert_eq!(
            default_req
                .options()
                .resolved_step_cache("wan_2_2", &wan_entry)
                .unwrap(),
            None
        );

        let opt_in_wan = json!({
            "projectId": "p",
            "model": "wan_2_2_t2v_14b",
            "mode": "text_to_video",
            "prompt": "ocean waves",
            "advanced": {
                "lightning": false,
                "stepCache": {
                    "strategy": "first_block_cache",
                    "threshold": 0.12
                }
            }
        });
        let wan_resolved = crate::request_validation::resolve(
            "video",
            opt_in_wan.as_object().unwrap(),
            &wan_14b_entry,
        )
        .expect("wan multistep resolves");
        let wan_req = VideoRequest::from_resolved(opt_in_wan.as_object().unwrap(), &wan_resolved)
            .expect("wan multistep binds");
        assert_eq!(
            wan_req
                .options()
                .resolved_step_cache("wan_2_2_t2v_14b", &wan_14b_entry)
                .unwrap(),
            Some(gen_core::StepCacheConfig::first_block_cache(0.12))
        );

        let ltx25_dev = json!({
            "projectId": "p",
            "model": "ltx_2_5",
            "mode": "text_to_video",
            "prompt": "ocean waves",
            "advanced": {
                "transformerVariant": "dev",
                "step_cache": {
                    "strategy": "tea_cache",
                    "threshold": 0.18,
                    "max_consecutive_skips": 3
                }
            }
        });
        let ltx_resolved = crate::request_validation::resolve(
            "video",
            ltx25_dev.as_object().unwrap(),
            &ltx25_entry,
        )
        .expect("ltx25 dev resolves");
        let ltx_req = VideoRequest::from_resolved(ltx25_dev.as_object().unwrap(), &ltx_resolved)
            .expect("ltx25 dev binds");
        assert_eq!(
            ltx_req
                .options()
                .resolved_step_cache("ltx_2_5", &ltx25_entry)
                .unwrap(),
            Some(gen_core::StepCacheConfig {
                threshold: 0.18,
                strategy: gen_core::StepCacheStrategy::TeaCache,
                first_steps_to_keep: gen_core::DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP,
                last_steps_to_keep: gen_core::DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP,
                max_consecutive_skips: 3,
            })
        );

        let mochi = json!({
            "projectId": "p",
            "model": "mochi_1",
            "mode": "text_to_video",
            "prompt": "ocean waves",
            "advanced": {
                "stepCache": { "threshold": 0.0 }
            }
        });
        let mochi_resolved =
            crate::request_validation::resolve("video", mochi.as_object().unwrap(), &mochi_entry)
                .expect("mochi resolves");
        let mochi_req = VideoRequest::from_resolved(mochi.as_object().unwrap(), &mochi_resolved)
            .expect("mochi binds");
        assert_eq!(
            mochi_req
                .options()
                .resolved_step_cache("mochi_1", &mochi_entry)
                .unwrap(),
            Some(gen_core::StepCacheConfig::first_block_cache(0.0))
        );

        // Distilled Wan Lightning and LTX-2.5 distilled are rejected
        let distilled_wan = json!({
            "projectId": "p",
            "model": "wan_2_2_t2v_14b",
            "mode": "text_to_video",
            "prompt": "ocean waves",
            "advanced": {
                "lightning": true,
                "stepCache": { "threshold": 0.12 }
            }
        });
        assert!(crate::request_validation::resolve_request(
            "video",
            distilled_wan.as_object().unwrap(),
            &wan_14b_entry
        )
        .is_err());

        let distilled_ltx25 = json!({
            "projectId": "p",
            "model": "ltx_2_5",
            "mode": "text_to_video",
            "prompt": "ocean waves",
            "advanced": {
                "stepCache": { "threshold": 0.12 }
            }
        });
        assert!(crate::request_validation::resolve_request(
            "video",
            distilled_ltx25.as_object().unwrap(),
            &ltx25_entry
        )
        .is_err());
    }
}
