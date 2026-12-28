//! The image-generation job request (epic 3018, sc-3020).
//!
//! Parses a job `payload` into a typed request so the native MLX/candle Rust
//! worker reads the same payload the UI already sends (the parse was ported from
//! the retired Python worker's `image_request_from_job`). The `advanced`
//! and `model_manifest_entry` maps pass through verbatim (they carry per-family knobs
//! like steps/guidanceScale/mlxQuantize/poses/angleSet/controlScale/referenceStrength
//! and the resolved model manifest entry), so adding a family needs no DTO change.
//!
//! Geometry is validated at API enqueue and worker dispatch by [`validate_image_request_payload`].
//! Accepted dimensions are preserved verbatim, including declared floors below 256 pixels.
//! The engine remains authoritative for geometry beyond the declared product envelope.

pub mod flux3;
pub mod instantid;
pub use gen_core_family::ideogram_4_6 as ideogram46_native;
pub use gen_core_family::ideogram_4_6::artifacts as ideogram46_artifacts;
pub use gen_core_family::ideogram_4_6::caption::is_authored_json as ideogram46_authored_caption;
pub use gen_core_family::ideogram_4_6::plan_geometry as ideogram46_geometry;

pub fn ideogram46_affine_conversion(id: &str) -> Option<ideogram46_artifacts::AffineTier> {
    use ideogram46_artifacts::AffineTier;
    [AffineTier::Q4, AffineTier::Q8]
        .into_iter()
        .find(|tier| tier.conversion_id() == id)
}
pub use sceneworks_options::image_request::ideogram46;

use serde_json::Value;

use crate::contracts::{HiresFixRequest, ImageUpscaleRequest, JsonObject};
use crate::payload_util::{
    array_or_empty, int_array, nonempty_string_or, object_or_empty, optional_i64, optional_id,
    string_list, string_or,
};
use crate::resolved_options::{BindingError, BindingInput, Bound, Origin};

/// Default model when the payload omits one (matches the Python worker).
const DEFAULT_MODEL: &str = "z_image_turbo";
const DEFAULT_MODE: &str = "text_to_image";
// Shared with the generation wire contract; preserved as a public core import.
pub use sceneworks_options::generation_contracts::DEFAULT_STYLE_PRESET;
/// Default fit mode (epic 2551): never distort, cover the frame. Shared with the
/// video request (sc-6139) so image- and video-conditioned sources normalize identically.
pub(crate) const DEFAULT_FIT_MODE: &str = "crop";
pub(crate) const FIT_MODES: [&str; 4] = ["crop", "pad", "outpaint", "stretch"];

/// The square used when neither the caller nor the model's manifest entry names a size — the
/// historical blanket, kept for models that declare no `defaults.resolution`.
const DEFAULT_DIMENSION: u32 = 1024;

/// The batch size used when neither the caller nor the model's manifest entry names one — the
/// historical blanket, kept for models that declare no `defaults.count`.
const DEFAULT_COUNT: u32 = 4;

pub use sceneworks_options::image_request::authored_quant_tier;
/// The payload-sanity bounds on batch size. NOT a model's limit: that is `limits.count`, which is
/// still unread (sc-12335 — a menu, and a separate question from this default).
/// `pub(crate)` so `workflow_share`'s pose budget can be derived from it rather than restate it:
/// a pose set is the pose lane's batch size (one image per pose), so this is the ceiling it is
/// measured against.
pub use sceneworks_options::image_request::MAX_COUNT;

/// The historical ceiling on `advanced.steps` the generic image lane forwards (raised to a model's
/// own default where that is higher). The worker clamps above it; Image Studio's Steps input
/// mirrors it (`BASE_MAX_STEPS`), and Supra2's request boundary refuses above it (sc-24215).
pub use sceneworks_options::image_request::BASE_MAX_IMAGE_STEPS;

/// The maximum number of strict poses one image-generation job may render.
///
/// A pose set is not ordinary batch metadata: every entry becomes a separate generated image and
/// therefore a separate output artifact. Keep that fan-out finite at eight ordinary maximum-size
/// batches. The resulting 64-pose ceiling still admits the complete shipped 46-pose library plus
/// 18 user-created Key Point Library entries in one run, while preventing an accidentally huge
/// library selection from becoming an effectively unbounded job.
///
/// This is the product/request contract. The workflow-share envelope derives its entry cap from
/// this value, and the web's mechanically pinned twin is checked by a cross-file drift test.
pub use sceneworks_options::MAX_JOB_POSES;

/// `defaults.count` from a resolved manifest entry, or `None` for the blanket `DEFAULT_COUNT`.
///
/// The fifth and last dead `defaults.*` key, and the widest: **29 of the 45** image models declare
/// `defaults.count: 1` while the API blanket-defaulted to **4**, so a caller that named no count got
/// four images from a model that asks for one.
///
/// It matters most on exactly the family sc-12427 just moved: `sensenova_u1_8b` declares
/// `2048x2048` **and** `count: 1`. Honoring only the resolution took a bare
/// `generate_image(model = "sensenova_u1_8b", prompt = …)` from `4 x 1024²` to `4 x 2048²` — **4x
/// the pixels of what shipped before**, where the model's own declaration is `1 x 2048²`, i.e. the
/// original cost at the correct geometry. The two keys are one intent; reading half of it made the
/// bare call more expensive rather than more correct.
///
/// Zero web blast radius, for the same reason as every other key here: the studio always SENDS a
/// count (`ImageStudio.jsx:1950`), so it is a caller that names a value and never reaches this
/// path. That the studio *seeds* its own control with a hardcoded 4 rather than the model's
/// declaration is a separate, user-visible question — it belongs to `limits.count` / sc-12335, not
/// to this default.
///
/// Same never-invent-from-a-typo posture as its siblings: a declared count outside
/// `MIN_COUNT``..=`[`MAX_COUNT`] is not a batch anyone meant, so it falls back to the blanket.
pub use sceneworks_options::image_request::default_count;

/// `defaults.resolution` from a resolved manifest entry as `(width, height)`, or `None` for the
/// blanket `DEFAULT_DIMENSION` square.
///
/// The image half of the dead-`defaults.*` sweep (sc-12400 closed the video lane's fps / duration /
/// resolution). The web honors this key (`ImageStudio.jsx:215`); Rust did not, so a raw API / MCP
/// caller that named no size rendered a blanket 1024x1024 for **5 of the 45** image models that
/// declare something else — the four `sensenova_u1_8b` variants at `2048x2048` (HALF the declared
/// resolution, on the text/infographic family where pixels are the point) and `chroma1_flash` at
/// `768x768`. (Those ids were retired in SW-F408; Infographic V3 / V3 fast still declare `2048x2048`.)
///
/// Same never-invent-from-a-typo posture as its video twin; see [`sceneworks_options::payload_util::declared_resolution`].
pub use sceneworks_options::image_request::default_resolution;

/// The two caller-selectable PiD checkpoint fields; filename confinement remains a native
/// artifact-selection check after binding.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PidCheckpoint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
}

/// A nested control-weight field retains the shape distinction needed by tolerant legacy
/// routes and by SDXL's strict refusal. Malformed content is never used as a path or revision.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ControlWeightField<T> {
    #[default]
    Absent,
    Null,
    Valid(T),
    Invalid,
}

impl<T> ControlWeightField<T> {
    pub fn valid(&self) -> Option<&T> {
        match self {
            Self::Valid(value) => Some(value),
            _ => None,
        }
    }

    pub fn is_invalid(&self) -> bool {
        matches!(self, Self::Invalid)
    }
}

impl ControlWeightField<String> {
    pub fn valid_trimmed(&self) -> Option<&str> {
        self.valid()
            .map(String::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
    }
}

/// Typed view of the resolved control-weight carrier. Parsing never grants trust to `path`,
/// `revision`, or `_catalogAuthorized`; native route checks still confine and authorize them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ControlWeightsFields {
    pub repo: ControlWeightField<String>,
    pub filename: ControlWeightField<String>,
    pub path: ControlWeightField<String>,
    pub revision: ControlWeightField<String>,
    pub overlay_id: ControlWeightField<String>,
    pub catalog_authorized: ControlWeightField<bool>,
}

impl<'de> serde::Deserialize<'de> for ControlWeightsFields {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let map = JsonObject::deserialize(deserializer)?;
        fn text(map: &JsonObject, key: &str) -> ControlWeightField<String> {
            match map.get(key) {
                None => ControlWeightField::Absent,
                Some(Value::Null) => ControlWeightField::Null,
                Some(Value::String(value)) => ControlWeightField::Valid(value.clone()),
                Some(_) => ControlWeightField::Invalid,
            }
        }
        let catalog_authorized = match map.get("_catalogAuthorized") {
            None => ControlWeightField::Absent,
            Some(Value::Null) => ControlWeightField::Null,
            Some(Value::Bool(value)) => ControlWeightField::Valid(*value),
            Some(_) => ControlWeightField::Invalid,
        };
        Ok(Self {
            repo: text(&map, "repo"),
            filename: text(&map, "filename"),
            path: text(&map, "path"),
            revision: text(&map, "revision"),
            overlay_id: text(&map, "overlayId"),
            catalog_authorized,
        })
    }
}

impl serde::Serialize for ControlWeightsFields {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = JsonObject::new();
        fn put<T: serde::Serialize>(
            map: &mut JsonObject,
            key: &str,
            field: &ControlWeightField<T>,
        ) {
            match field {
                ControlWeightField::Valid(value) => {
                    map.insert(
                        key.to_owned(),
                        serde_json::to_value(value).expect("typed field serializes"),
                    );
                }
                ControlWeightField::Null => {
                    map.insert(key.to_owned(), Value::Null);
                }
                ControlWeightField::Absent | ControlWeightField::Invalid => {}
            }
        }
        put(&mut map, "repo", &self.repo);
        put(&mut map, "filename", &self.filename);
        put(&mut map, "path", &self.path);
        put(&mut map, "revision", &self.revision);
        put(&mut map, "overlayId", &self.overlay_id);
        put(&mut map, "_catalogAuthorized", &self.catalog_authorized);
        serde::Serialize::serialize(&map, serializer)
    }
}

/// Image options lowered once from the shared resolver's canonical effective request.
/// Each value retains whether the caller supplied it or the resolver applied a default.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageAdvanced {
    pub sampler: Option<Bound<String>>,
    pub scheduler: Option<Bound<String>>,
    pub scheduler_shift: Option<Bound<f64>>,
    /// SenseNova interleave reads the legacy alias itself, independently of schedulerShift.
    pub interleave_timestep_shift: Option<Bound<f64>>,
    pub steps: Option<Bound<i64>>,
    pub guidance_scale: Option<Bound<f64>>,
    pub guidance_method: Option<Bound<String>>,
    pub cfg_zero_star: Option<Bound<bool>>,
    pub cfg_interval: Option<Bound<Vec<f64>>>,
    pub caption_overflow: Option<Bound<String>>,
    pub num_inference_steps: Option<Bound<i64>>,
    pub enhance_prompt: Option<Bound<bool>>,
    pub enhance_max_tokens: Option<Bound<i64>>,
    pub enhance_temperature: Option<Bound<f64>>,
    pub decoder: Option<Bound<String>>,
    pub use_pid: Option<Bound<bool>>,
    pub pid_target: Option<Bound<String>>,
    pub pid_checkpoint: Option<Bound<PidCheckpoint>>,
    pub pid_gemma: Option<Bound<String>>,
    pub ip_adapter_scale: Option<Bound<f64>>,
    pub ip_adapter_repo: Option<Bound<String>>,
    pub controlnet_conditioning_scale: Option<Bound<f64>>,
    pub true_cfg_scale: Option<Bound<f64>>,
    pub strength: Option<Bound<f64>>,
    pub top_level_strength_malformed: bool,
    pub reference_strength: Option<Bound<f64>>,
    pub denoising_strength: Option<Bound<f64>>,
    pub image_strength: Option<Bound<f64>>,
    pub ip_adapter_scale_legacy: Option<Bound<f64>>,
    pub text_style_gain: Option<Bound<f64>>,
    pub view_angle: Option<Bound<String>>,
    pub view_angles: Option<Bound<Vec<String>>>,
    pub poses: Option<Bound<Vec<Value>>>,
    pub face_restore: Option<Bound<bool>>,
    pub control_mode: Option<Bound<String>>,
    pub control_image: Option<Bound<String>>,
    pub control_weights: Option<Bound<ControlWeightsFields>>,
    pub control_scale: Option<Bound<f64>>,
    pub open_pose_scale: Option<Bound<f64>>,
    pub cn_scale: Option<Bound<f64>>,
    pub tile: Option<Bound<i64>>,
    pub overlap: Option<Bound<i64>>,
    pub prompt: Option<Bound<String>>,
    pub negative_prompt: Option<Bound<String>>,
    pub tile_control_net_repo: Option<Bound<String>>,
    pub id_weight: Option<Bound<f64>>,
    pub timestep_to_start_cfg: Option<Bound<i64>>,
    pub angle_set: Option<Bound<bool>>,
    pub keypoint_collection_id: Option<Bound<String>>,
    pub system_message: Option<Bound<String>>,
    pub image_guidance_scale: Option<Bound<f64>>,
    pub max_images: Option<Bound<i64>>,
    pub max_new_tokens: Option<Bound<i64>>,
    pub think_mode: Option<Bound<bool>>,
    pub phases: Option<Bound<Vec<Value>>>,
    pub flash_attn: Option<Bound<bool>>,
    /// Outer `None` means absent; inner `None` means an authored null that suppresses
    /// fallback to the verified portable bound tier.
    pub mlx_quantize: Option<Bound<Option<i64>>>,
    pub mlx_quantize_explicit: Option<Bound<bool>>,
    pub conv_rot: Option<Bound<bool>>,
    pub quant_tier: Option<Bound<String>>,
    pub quant: Option<Bound<String>>,
    pub model_path: Option<Bound<String>>,
    pub text_encoder_model: Option<Bound<String>>,
    pub transparent_background: Option<Bound<bool>>,
    pub structured_prompt: Option<Bound<JsonObject>>,
    pub ideogram46: Option<Bound<gen_core::Ideogram46Extension>>,
    pub flux3_layout: Option<Bound<JsonObject>>,
    pub flux3_reference_ids: Option<Bound<Vec<String>>>,
    pub moss_image: Option<Bound<gen_core::moss_image::MossImageOptions>>,
    pub moss_image_edit: Option<Bound<crate::moss_image::AuthoredEditOptions>>,
    pub moss_image_advanced: Option<Bound<crate::moss_image_advanced::EditAdvanced>>,
    pub pag: Option<Bound<sceneworks_options::pag::PagWireConfig>>,
    pub nag: Option<Bound<sceneworks_options::nag::NagWireConfig>>,
    /// SW-6132: the per-job lossy CUDA attention opt-in (`advanced.lossyAttention`).
    pub lossy_attention: Option<Bound<sceneworks_options::lossy_attention::LossyAttentionWire>>,
    /// SW-7444: explicit user opt-in diffusion step caching (`advanced.stepCache`).
    pub step_cache: Option<Bound<sceneworks_options::step_cache::StepCacheWire>>,
    pub low_res_start: Option<Bound<sceneworks_options::low_res_start::LowResStartWireConfig>>,
    pub chained_denoise_passes:
        Option<Bound<sceneworks_options::chained_denoise_passes::ChainedDenoisePassesWireConfig>>,
    pub memory_strategy: Option<Bound<crate::resolved_options::RouteMemoryStrategy>>,
}

/// Default for a locally quantizable image model. A model's quality floor may raise the app-wide
/// Q8 default to BF16; explicit requested tiers are handled separately by the caller.
pub fn default_mlx_image_tier(min_quality_tier: Option<&str>) -> &'static str {
    if min_quality_tier == Some("bf16") {
        "bf16"
    } else {
        "q8"
    }
}

/// The `advanced.mlxQuantize` bit count of a standard tier name (`q4`, `q8`, `bf16`).
pub(crate) fn standard_tier_bits(tier: &str) -> Option<i64> {
    match tier {
        "q4" => Some(4),
        "q8" => Some(8),
        "bf16" => Some(0),
        _ => None,
    }
}

/// The explicit manifest default for a standard packed image layout, quality-clamped for an
/// automatic choice. Callers with a request-selected or source-bound tier must honor it first.
pub fn declared_standard_image_default_tier(entry: &JsonObject) -> Option<&'static str> {
    let mlx = entry.get("mlx")?;
    let bits = crate::payload_util::json_integer(mlx.get("quantize")?)?;
    let floor = mlx
        .get("minQualityTier")
        .and_then(Value::as_str)
        .map(str::trim);
    Some(if bits <= 0 || floor == Some("bf16") {
        "bf16"
    } else if bits > 4 || floor == Some("q8") {
        "q8"
    } else {
        "q4"
    })
}

impl ImageAdvanced {
    /// Bind a job's top-level `variant` — the tier selection admission ranks first
    /// (`requested_runtime_variant`) — over the advanced carriers: it becomes the named
    /// `quantTier`, and the bit count becomes the variant's (q4 → 4, q8 → 8, bf16 → 0), or absent
    /// for a tier with no bit count (nvfp4, fp8r, …), since admission reads neither carrier once a
    /// variant is named. The variant also decides ConvRot, as admission does
    /// ([`crate::portable_sources::conv_rot_selected`]): `int8-convrot` turns `convRot` on and any
    /// other variant turns a `convRot: true` off. A blank or absent variant changes nothing.
    pub fn bind_variant(&mut self, variant: Option<&str>) {
        let Some(tier) = variant
            .map(str::trim)
            .filter(|tier| !tier.is_empty())
            .map(str::to_ascii_lowercase)
        else {
            return;
        };
        let origin = Origin::Authored {
            spelling: "variant",
        };
        self.mlx_quantize = standard_tier_bits(&tier).map(|bits| Bound {
            value: Some(bits),
            origin,
        });
        let conv_rot = crate::portable_sources::conv_rot_selected(Some(&tier), false);
        if conv_rot || self.conv_rot.as_ref().is_some_and(|bound| bound.value) {
            self.conv_rot = Some(Bound {
                value: conv_rot,
                origin,
            });
        }
        self.quant_tier = Some(Bound {
            value: tier,
            origin,
        });
    }

    /// Serialize the resolved typed fields at the provider and workflow wire boundary.
    /// This never reads the authored option bag and does not parse a serialized value back.
    pub fn provider_wire(&self) -> JsonObject {
        let mut wire = JsonObject::new();
        macro_rules! put {
            ($field:ident, $key:literal) => {
                if let Some(value) = &self.$field {
                    wire.insert(
                        $key.to_owned(),
                        serde_json::to_value(&value.value).expect("bound image option serializes"),
                    );
                }
            };
        }
        put!(sampler, "sampler");
        put!(scheduler, "scheduler");
        put!(scheduler_shift, "schedulerShift");
        put!(interleave_timestep_shift, "timestepShift");
        put!(steps, "steps");
        put!(guidance_scale, "guidanceScale");
        put!(guidance_method, "guidanceMethod");
        put!(cfg_interval, "cfgInterval");
        put!(caption_overflow, "captionOverflow");
        put!(num_inference_steps, "numInferenceSteps");
        put!(enhance_prompt, "enhancePrompt");
        put!(enhance_max_tokens, "enhanceMaxTokens");
        put!(enhance_temperature, "enhanceTemperature");
        put!(decoder, "decoder");
        put!(use_pid, "usePid");
        put!(pid_target, "pidTarget");
        put!(pid_checkpoint, "pidCheckpoint");
        put!(pid_gemma, "pidGemma");
        put!(ip_adapter_scale, "ipAdapterScale");
        put!(ip_adapter_repo, "ipAdapterRepo");
        put!(controlnet_conditioning_scale, "controlnetConditioningScale");
        put!(true_cfg_scale, "trueCfgScale");
        put!(strength, "strength");
        put!(reference_strength, "referenceStrength");
        put!(denoising_strength, "denoisingStrength");
        put!(image_strength, "imageStrength");
        put!(ip_adapter_scale_legacy, "ip_adapter_scale");
        put!(text_style_gain, "textStyleGain");
        put!(view_angle, "viewAngle");
        put!(view_angles, "viewAngles");
        put!(poses, "poses");
        put!(face_restore, "faceRestore");
        put!(control_mode, "controlMode");
        put!(control_image, "controlImage");
        put!(control_weights, "controlWeights");
        put!(control_scale, "controlScale");
        put!(open_pose_scale, "openPoseScale");
        put!(cn_scale, "cnScale");
        put!(tile, "tile");
        put!(overlap, "overlap");
        put!(prompt, "prompt");
        put!(negative_prompt, "negativePrompt");
        put!(tile_control_net_repo, "tileControlNetRepo");
        put!(id_weight, "idWeight");
        put!(timestep_to_start_cfg, "timestepToStartCfg");
        put!(angle_set, "angleSet");
        put!(keypoint_collection_id, "keypointCollectionId");
        put!(system_message, "systemMessage");
        put!(image_guidance_scale, "imageGuidanceScale");
        put!(max_images, "maxImages");
        put!(max_new_tokens, "maxNewTokens");
        put!(think_mode, "thinkMode");
        put!(phases, "phases");
        put!(flash_attn, "flashAttn");
        put!(mlx_quantize, "mlxQuantize");
        put!(mlx_quantize_explicit, "mlxQuantizeExplicit");
        put!(conv_rot, "convRot");
        put!(quant_tier, "quantTier");
        put!(quant, "quant");
        put!(model_path, "modelPath");
        put!(text_encoder_model, "textEncoderModel");
        put!(transparent_background, "transparentBackground");
        put!(structured_prompt, "structuredPrompt");
        put!(flux3_layout, "flux3_layout");
        put!(ideogram46, "ideogram46");
        put!(flux3_reference_ids, "flux3_reference_ids");
        put!(moss_image, "mossImage");
        put!(moss_image_edit, "mossImageEdit");
        put!(moss_image_advanced, "mossImageAdvanced");
        put!(pag, "pag");
        put!(nag, "nag");
        put!(lossy_attention, "lossyAttention");
        put!(step_cache, "stepCache");
        put!(low_res_start, "lowResStart");
        put!(chained_denoise_passes, "chainedDenoisePasses");
        put!(cfg_zero_star, "cfgZeroStar");
        wire
    }

    pub fn bind(input: &BindingInput<'_>) -> Result<Self, BindingError> {
        let (strength, top_level_strength_malformed) =
            input.number_with_top_level_carrier("advanced", "strength", "strength")?;
        Ok(Self {
            sampler: input.text("advanced", "sampler")?,
            scheduler: input.text("advanced", "scheduler")?,
            scheduler_shift: input.number("advanced", "schedulerShift")?,
            interleave_timestep_shift: input.number_exact_alias("advanced", "timestepShift")?,
            steps: input.integer("advanced", "steps")?,
            guidance_scale: input.number("advanced", "guidanceScale")?,
            guidance_method: input.text("advanced", "guidanceMethod")?,
            cfg_zero_star: input.boolean("advanced", "cfgZeroStar")?,
            cfg_interval: input.structured("advanced", "cfgInterval")?,
            caption_overflow: input.text("advanced", "captionOverflow")?,
            num_inference_steps: input.integer("advanced", "numInferenceSteps")?,
            enhance_prompt: input.boolean("advanced", "enhancePrompt")?,
            enhance_max_tokens: input.integer("advanced", "enhanceMaxTokens")?,
            enhance_temperature: input.number("advanced", "enhanceTemperature")?,
            decoder: input.text("advanced", "decoder")?,
            use_pid: input.boolean("advanced", "usePid")?,
            pid_target: input.text("advanced", "pidTarget")?,
            pid_checkpoint: input.structured("advanced", "pidCheckpoint")?,
            pid_gemma: input.text("advanced", "pidGemma")?,
            ip_adapter_scale: input.number("advanced", "ipAdapterScale")?,
            ip_adapter_repo: input.text("advanced", "ipAdapterRepo")?,
            controlnet_conditioning_scale: input
                .number("advanced", "controlnetConditioningScale")?,
            true_cfg_scale: input.number("advanced", "trueCfgScale")?,
            strength,
            top_level_strength_malformed,
            reference_strength: input.number("advanced", "referenceStrength")?,
            denoising_strength: input.number("advanced", "denoisingStrength")?,
            image_strength: input.number("advanced", "imageStrength")?,
            ip_adapter_scale_legacy: input.number("advanced", "ip_adapter_scale")?,
            text_style_gain: input.number("advanced", "textStyleGain")?,
            view_angle: input.text("advanced", "viewAngle")?,
            view_angles: input.structured("advanced", "viewAngles")?,
            poses: input.structured("advanced", "poses")?,
            face_restore: input.boolean("advanced", "faceRestore")?,
            control_mode: input.text("advanced", "controlMode")?,
            control_image: input.text("advanced", "controlImage")?,
            control_weights: input.structured("advanced", "controlWeights")?,
            control_scale: input.number("advanced", "controlScale")?,
            open_pose_scale: input.number("advanced", "openPoseScale")?,
            cn_scale: input.number("advanced", "cnScale")?,
            tile: input.integer("advanced", "tile")?,
            overlap: input.integer("advanced", "overlap")?,
            prompt: input.text("advanced", "prompt")?,
            negative_prompt: input.text("advanced", "negativePrompt")?,
            tile_control_net_repo: input.text("advanced", "tileControlNetRepo")?,
            id_weight: input.number("advanced", "idWeight")?,
            timestep_to_start_cfg: input.integer("advanced", "timestepToStartCfg")?,
            angle_set: input.boolean("advanced", "angleSet")?,
            keypoint_collection_id: input.text("advanced", "keypointCollectionId")?,
            system_message: input.text("advanced", "systemMessage")?,
            image_guidance_scale: input.number("advanced", "imageGuidanceScale")?,
            max_images: input.integer("advanced", "maxImages")?,
            max_new_tokens: input.integer("advanced", "maxNewTokens")?,
            think_mode: input.boolean("advanced", "thinkMode")?,
            phases: input.structured("advanced", "phases")?,
            flash_attn: input.boolean("advanced", "flashAttn")?,
            mlx_quantize: input.nullable_integer("advanced", "mlxQuantize")?,
            mlx_quantize_explicit: input.boolean("advanced", "mlxQuantizeExplicit")?,
            conv_rot: input.boolean("advanced", "convRot")?,
            quant_tier: input.text("advanced", "quantTier")?,
            quant: input.text("advanced", "quant")?,
            model_path: input.text("advanced", "modelPath")?,
            text_encoder_model: input.text("advanced", "textEncoderModel")?,
            transparent_background: input.boolean("advanced", "transparentBackground")?,
            structured_prompt: input.structured("advanced", "structuredPrompt")?,
            flux3_layout: input.structured("advanced", "flux3_layout")?,
            ideogram46: input.structured("advanced", "ideogram46")?,
            flux3_reference_ids: input.structured("advanced", "flux3_reference_ids")?,
            moss_image: input.structured("advanced", "mossImage")?,
            moss_image_edit: input.structured("advanced", "mossImageEdit")?,
            moss_image_advanced: input.structured("advanced", "mossImageAdvanced")?,
            pag: input.structured("advanced", "pag")?,
            nag: input.structured("advanced", "nag")?,
            lossy_attention: input.structured("advanced", "lossyAttention")?,
            step_cache: input.structured("advanced", "stepCache")?,
            low_res_start: input.structured("advanced", "lowResStart")?,
            chained_denoise_passes: input.structured("advanced", "chainedDenoisePasses")?,
            memory_strategy: input.structured("advanced", "memoryStrategy")?,
        })
    }
}

/// A typed image-generation request, parsed from a job payload.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageRequest {
    pub project_id: String,
    pub mode: String,
    pub prompt: String,
    /// A NATIVE prompt batch (sc-25681, `image.maxPromptBatchImages`): the prompts one engine call
    /// renders together, verbatim. Empty for an ordinary request. When set, `prompt` is `prompts[0]`
    /// (the API enforces it) and image `k` renders `prompts[k % prompts.len()]` — see
    /// [`Self::image_prompt`].
    pub prompts: Vec<String>,
    pub negative_prompt: String,
    pub model: String,
    /// Number of images; validated to 1..=8 before enqueue/load.
    pub count: u32,
    /// Base seed (per-image seeds in `seeds` take precedence).
    pub seed: Option<i64>,
    /// Explicit per-image seeds.
    pub seeds: Vec<i64>,
    /// Output dimensions, preserved verbatim after model-envelope validation.
    pub width: u32,
    pub height: u32,
    pub style_preset: String,
    /// The Style-catalog id the caller selected (sc-13134), a group id or a sub-style id, or
    /// `None`. Dedicated field over the dead `style_preset`: the API resolves it to the catalog
    /// style text and folds it into `prompt` (the `Subject:`/`Style:` splice) before the
    /// worker sees the payload, so the worker mainly records it for lineage/replay. The web sends
    /// the already-composed prompt and omits this top-level id, so a re-parse never double-folds.
    pub style_id: Option<String>,
    /// LoRA specs, passed through verbatim (shape resolved per family).
    pub loras: Vec<Value>,
    pub character_id: Option<String>,
    pub character_look_id: Option<String>,
    pub source_asset_id: Option<String>,
    pub reference_asset_id: Option<String>,
    /// Multiple reference images for a multi-reference edit (sc-6211). Plural companion to the
    /// singular `reference_asset_id`; the FLUX.2-dev multi-image Image-Studio picker sends these.
    /// Empty for every single-reference / character flow (which keeps using `reference_asset_id`).
    pub reference_asset_ids: Vec<String>,
    /// Saved RefMods (SW-7367), in order, as [`crate::video_request::VideoRequest::ref_mod_ids`].
    /// Only MiniMax-H3-Image takes them; every other image model refuses them.
    pub ref_mod_ids: Vec<crate::refmod::RefModSelection>,
    /// Why `refModIds` could not be read whole, when it could not: such a request is refused.
    pub ref_mod_ids_error: Option<String>,
    /// The authored request-level `refModComposition`, when the request carries one.
    pub ref_mod_composition: Option<JsonObject>,
    /// Family-local raw carrier validation and authored dimension intent, captured before tolerant
    /// parsing/defaults can erase malformed slots or make an omitted dimension look explicit.
    pub flux3_reference_request: Option<Result<flux3::ReferenceRequest, String>>,
    pub mask_asset_id: Option<String>,
    /// One of crop/pad/outpaint/stretch (default crop).
    pub fit_mode: String,
    /// The resolved model manifest entry (repo/quant/limits/…), passed through.
    pub model_manifest_entry: JsonObject,
    /// The job's top-level `variant`, as the caller authored it (trimmed; blank is absent). The
    /// API's tier admission (`requested_runtime_variant`) ranks it above `advanced.quantTier` and
    /// `advanced.mlxQuantize`, so a loader that honours an explicit tier reads it first too.
    pub variant: Option<String>,
    /// Per-family advanced knobs (steps, guidanceScale, mlxQuantize, …), passed through.
    pub advanced: JsonObject,
    /// Canonical effective options for execution. `None` denotes a legacy authoring/parser
    /// request that has not crossed the shared resolver boundary.
    pub resolved_advanced: Option<ImageAdvanced>,
    /// Worker-verified local sources. The API never binds client-authored path claims.
    pub portable_aux: crate::portable_aux_bindings::PortableAuxBindings,
    /// Image Studio "Upscale" toggle (sc-8091): when `enabled`, the worker upscales each
    /// generated image with `engine` (`seedvr2` / `real-esrgan`) at `factor` and writes a
    /// second "(Nx upscaled)" asset — mirroring the Python worker. Disabled when omitted.
    pub upscale: ImageUpscaleRequest,
    /// Optional A1111-style two-pass high-resolution refinement. Disabled when omitted.
    pub hires_fix: HiresFixRequest,
}

impl ImageRequest {
    /// Images ONE engine call renders together: the batch memory is priced at. `count` images of an
    /// ordinary request render one after another, so they are one image at a time however many are
    /// asked for. The submit check prices the same number.
    pub fn execution_batch(&self) -> u32 {
        crate::image_sampling_controls::effective_execution_batch(
            self.prompts.len(),
            self.count,
            Some(&self.model_manifest_entry),
        )
    }

    /// The bound base owns sampling policy; the imported id remains the selected model identity.
    pub fn policy_model(&self) -> &str {
        self.model_manifest_entry
            .get("policyModel")
            .and_then(Value::as_str)
            .unwrap_or(&self.model)
    }

    /// The model whose prompt enhancer this request runs: an imported MOSS checkpoint runs its
    /// bound base's.
    pub fn enhancer_model(&self) -> &str {
        crate::request_validation::prompt_enhancement::enhancer_model(
            &self.model,
            &self.model_manifest_entry,
        )
    }

    /// Reuse the selected base model's request policy while retaining this checkpoint's identity.
    /// Ordinary provider requests return `None` and keep the caller's shared sampling builder.
    pub fn native_generation_request(&self) -> Result<Option<gen_core::GenerationRequest>, String> {
        let payload = serde_json::json!({
            "model": self.model, "mode": self.mode, "prompt": self.prompt,
            "prompts": self.prompts, "negativePrompt": self.negative_prompt,
            "width": self.width, "height": self.height, "count": self.count,
            "advanced": self.effective_advanced_wire(),
            "referenceAssetIds": self.reference_asset_ids,
            "referenceAssetId": self.reference_asset_id, "sourceAssetId": self.source_asset_id,
            "maskAssetId": self.mask_asset_id, "characterId": self.character_id,
            "characterLookId": self.character_look_id,
        });
        crate::moss_image::native_request(
            payload.as_object().expect("request object"),
            &self.model_manifest_entry,
        )
    }

    pub fn resolved_flux3_tier(&self) -> Result<Flux3Tier, String> {
        flux3_requested_tier_resolved(
            self.resolved_advanced
                .as_ref()
                .expect("image options must be resolved"),
        )
    }

    pub fn effective_advanced_wire(&self) -> JsonObject {
        self.resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .provider_wire()
    }

    /// Typed `OPT-6` exact-replay rung lock bound once from `advanced.memoryStrategy` during
    /// request resolution (`ImageAdvanced::bind`), with zero raw `advanced` map reads.
    pub fn exact_replay_memory_pin(&self) -> Option<crate::admission::ExactReplayPin> {
        self.resolved_advanced
            .as_ref()
            .and_then(|options| options.memory_strategy.as_ref())
            .and_then(|bound| bound.value.exact_replay_pin())
    }

    /// Access canonical scalar options only after `from_resolved`. A missing binding is a
    /// programming error at an execution boundary, not a reason to reinterpret authored JSON.
    pub fn advanced_bool(&self, key: &'static str) -> Option<bool> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let value = match key {
            "enhancePrompt" => &options.enhance_prompt,
            "usePid" => &options.use_pid,
            "faceRestore" => &options.face_restore,
            "angleSet" => &options.angle_set,
            "thinkMode" => &options.think_mode,
            "flashAttn" => &options.flash_attn,
            "mlxQuantizeExplicit" => &options.mlx_quantize_explicit,
            "convRot" => &options.conv_rot,
            "transparentBackground" => &options.transparent_background,
            _ => panic!("undeclared image boolean accessor: {key}"),
        };
        value.as_ref().map(|bound| bound.value)
    }

    pub fn advanced_i64(&self, key: &'static str) -> Option<i64> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        if key == "mlxQuantize" {
            return options.mlx_quantize.as_ref().and_then(|bound| bound.value);
        }
        let value = match key {
            "steps" => &options.steps,
            "enhanceMaxTokens" => &options.enhance_max_tokens,
            "numInferenceSteps" => &options.num_inference_steps,
            "tile" => &options.tile,
            "overlap" => &options.overlap,
            "timestepToStartCfg" => &options.timestep_to_start_cfg,
            "maxImages" => &options.max_images,
            "maxNewTokens" => &options.max_new_tokens,
            _ => panic!("undeclared image integer accessor: {key}"),
        };
        value.as_ref().map(|bound| bound.value)
    }

    /// A route with its own sampling recipe can ignore another model's materialized step default.
    pub fn authored_advanced_steps(&self) -> Option<i64> {
        self.resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .steps
            .as_ref()
            .filter(|bound| matches!(bound.origin, Origin::Authored { .. }))
            .map(|bound| bound.value)
    }

    pub fn advanced_f64(&self, key: &'static str) -> Option<f64> {
        self.advanced_f64_bound(key).map(|bound| bound.value)
    }

    /// Use an authored override ahead of another option's materialized model default.
    pub fn authored_advanced_f64(&self, key: &'static str) -> Option<f64> {
        self.advanced_f64_bound(key)
            .filter(|bound| matches!(bound.origin, Origin::Authored { .. }))
            .map(|bound| bound.value)
    }

    fn advanced_f64_bound(&self, key: &'static str) -> Option<&Bound<f64>> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let value = match key {
            "schedulerShift" | "timestepShift" => &options.scheduler_shift,
            "guidanceScale" => &options.guidance_scale,
            "enhanceTemperature" => &options.enhance_temperature,
            "ipAdapterScale" => &options.ip_adapter_scale,
            "controlnetConditioningScale" => &options.controlnet_conditioning_scale,
            "trueCfgScale" => &options.true_cfg_scale,
            "strength" => &options.strength,
            "referenceStrength" => &options.reference_strength,
            "denoisingStrength" => &options.denoising_strength,
            "imageStrength" => &options.image_strength,
            "ip_adapter_scale" => &options.ip_adapter_scale_legacy,
            "textStyleGain" => &options.text_style_gain,
            "controlScale" => &options.control_scale,
            "openPoseScale" => &options.open_pose_scale,
            "cnScale" => &options.cn_scale,
            "idWeight" => &options.id_weight,
            "imageGuidanceScale" => &options.image_guidance_scale,
            _ => panic!("undeclared image number accessor: {key}"),
        };
        value.as_ref()
    }

    pub fn advanced_text(&self, key: &'static str) -> Option<&str> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let value = match key {
            "sampler" => &options.sampler,
            "scheduler" => &options.scheduler,
            "guidanceMethod" => &options.guidance_method,
            "captionOverflow" => &options.caption_overflow,
            "decoder" => &options.decoder,
            "pidTarget" => &options.pid_target,
            "pidGemma" => &options.pid_gemma,
            "ipAdapterRepo" => &options.ip_adapter_repo,
            "viewAngle" => &options.view_angle,
            "controlMode" => &options.control_mode,
            "controlImage" => &options.control_image,
            "prompt" => &options.prompt,
            "negativePrompt" => &options.negative_prompt,
            "tileControlNetRepo" => &options.tile_control_net_repo,
            "keypointCollectionId" => &options.keypoint_collection_id,
            "systemMessage" => &options.system_message,
            "quantTier" => &options.quant_tier,
            "quant" => &options.quant,
            "modelPath" => &options.model_path,
            "textEncoderModel" => &options.text_encoder_model,
            _ => panic!("undeclared image text accessor: {key}"),
        };
        value.as_ref().map(|bound| bound.value.as_str())
    }

    /// Bind a request after portable validation has produced `effective`. The legacy parser
    /// remains available to authoring and persistence callers; execution uses these typed fields.
    pub fn from_resolved(
        authored: &JsonObject,
        effective: &JsonObject,
    ) -> Result<Self, BindingError> {
        let mut request = Self::from_payload_internal(effective, false);
        request.resolved_advanced = Some(ImageAdvanced::bind(&BindingInput::new(
            authored, effective,
        ))?);
        if flux3::is_model(&request.model) {
            request.flux3_reference_request = Some(flux3::parse_resolved(
                effective,
                request.resolved_advanced.as_ref().expect("bound above"),
            ));
        }
        // Keep exactly what the caller authored for upgrade and persistence. Execution reads
        // only `resolved_advanced` and other typed fields from the effective request.
        request.advanced = object_or_empty(authored, "advanced");
        // Admission reads the authored job payload's `variant`, so the loader must see that one.
        if crate::source_precision::SourcePrecision::for_entry(&request.model_manifest_entry)
            .is_none()
        {
            request.variant = optional_id(authored, "variant");
        }
        request.bind_admitted_tier();
        Ok(request)
    }

    /// Bind the tier admission selected (`requested_runtime_variant`: the top-level `variant`,
    /// then `advanced.quantTier`, then the legacy `advanced.quant`, then the `advanced.mlxQuantize`
    /// bit count) into the resolved options, so every loader that reads `resolved_quant_bits` or
    /// the named `quantTier` loads the tier the job was admitted and priced with.
    ///
    /// * On an imported image checkpoint, a legacy `quant` without a `quantTier` becomes the named
    ///   `quantTier` (SW-7184): admission reads it in that slot there, as the imported-checkpoint
    ///   loaders always have. Elsewhere no loader or admission reads `quant`.
    /// * A `variant` replaces both carriers ([`ImageAdvanced::bind_variant`]).
    /// * Without one, a q4/q8/bf16 `quantTier`, or a bit count admission reads as another tier
    ///   than the loaders do (`>= 9` is bf16 to admission, q8 to `tier_for_bits`), sets the bit
    ///   count to that tier's. FLUX 3 Klein is left alone here: its resolver reads both carriers
    ///   itself and refuses a conflicting pair.
    fn bind_admitted_tier(&mut self) {
        use crate::model_artifacts::artifact_selection::requested_runtime_variant_typed;
        let options = self
            .resolved_advanced
            .as_mut()
            .expect("image options are bound before the tier");
        if options
            .quant_tier
            .as_ref()
            .is_none_or(|bound| bound.value.trim().is_empty())
            && crate::jobs_store::imported_entry_honors_legacy_quant(&self.model_manifest_entry)
        {
            if let Some(quant) = options
                .quant
                .as_ref()
                .filter(|bound| !bound.value.trim().is_empty())
            {
                options.quant_tier = Some(quant.clone());
            }
        }
        if self.variant.is_some() {
            options.bind_variant(self.variant.as_deref());
            return;
        }
        if FLUX3_TIERED_MODEL_IDS.contains(&self.model.as_str()) {
            return;
        }
        let named = options
            .quant_tier
            .as_ref()
            .map(|bound| bound.value.as_str())
            .filter(|tier| !tier.trim().is_empty());
        let bits = options.mlx_quantize.as_ref().and_then(|bound| bound.value);
        let Some(admitted_bits) = requested_runtime_variant_typed(None, named, bits)
            .as_deref()
            .and_then(standard_tier_bits)
        else {
            return;
        };
        // The tier a loader reads from the bit count (the worker's `tier_for_bits`).
        let loaded = bits.map(|bits| match bits {
            bits if bits <= 0 => 0,
            bits if bits <= 4 => 4,
            _ => 8,
        });
        if loaded == Some(admitted_bits) {
            return;
        }
        let origin = match (named, &options.mlx_quantize) {
            (Some(_), _) => options.quant_tier.as_ref().map_or(
                Origin::Authored {
                    spelling: "quantTier",
                },
                |bound| bound.origin,
            ),
            (None, Some(bound)) => bound.origin,
            (None, None) => return,
        };
        options.mlx_quantize = Some(Bound {
            value: Some(admitted_bits),
            origin,
        });
    }

    /// The resolved `advanced.lossyAttention` opt-in (SW-6132); `None` when absent or null.
    pub fn lossy_attention(
        &self,
    ) -> Option<&sceneworks_options::lossy_attention::LossyAttentionWire> {
        self.resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .lossy_attention
            .as_ref()
            .map(|bound| &bound.value)
    }

    /// The resolved `advanced.stepCache` opt-in (SW-7444); `None` when absent or null.
    pub fn step_cache(&self) -> Option<&sceneworks_options::step_cache::StepCacheWire> {
        self.resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .step_cache
            .as_ref()
            .map(|bound| &bound.value)
    }

    /// Resolve and validate `advanced.stepCache` into `Option<gen_core::StepCacheConfig>`
    /// (SW-7444 / OPT-17). Default is `Ok(None)`; never auto-enabled.
    pub fn resolved_step_cache(&self) -> Result<Option<gen_core::StepCacheConfig>, String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let Some(bound) = options.step_cache.as_ref() else {
            return Ok(None);
        };
        let Some(config) = crate::step_cache::to_gen_core_config(&bound.value)? else {
            return Ok(None);
        };
        let sampler = options.sampler.as_ref().map(|b| b.value.as_str());
        sceneworks_options::step_cache::validate_step_cache_route(
            &self.model,
            None,
            None,
            None,
            sampler,
            &self.model_manifest_entry,
        )
        .map_err(|err| err.detail)?;
        Ok(Some(config))
    }

    /// Validate NAG against the selected provider and the guidance actually sent to it.
    pub fn resolved_nag_with_capability(
        &self,
        capability: Option<&gen_core::NagCapability>,
        guidance: Option<f32>,
    ) -> Result<Option<gen_core::NagConfig>, String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let Some(bound) = options.nag.as_ref() else {
            return Ok(None);
        };
        let cfg = bound
            .value
            .to_policy_config()
            .map_err(|error| error.detail)?;
        if !cfg.is_active() {
            return Ok(None);
        }
        if capability.is_some_and(|cap| {
            self.hires_fix.enabled
                && self
                    .hires_fix
                    .cfg_scale
                    .is_some_and(|v| v as f32 != cap.cfg_off_guidance)
        }) {
            return Err("NAG requires CFG off in the Hires.fix refinement".into());
        }
        let phases: Vec<_> = options
            .phases
            .iter()
            .flat_map(|bound| &bound.value)
            .map(|phase| {
                phase
                    .get("guidance")
                    .and_then(Value::as_f64)
                    .map(|v| v as f32)
            })
            .collect();
        let pag_active = self.resolved_pag()?.is_some_and(|pag| pag.scale > 0.0);
        gen_core::resolve_nag(capability, Some(&cfg), guidance, &phases, pag_active)
            .map_err(|error| format!("{}: {error}", self.model))?;
        if capability.is_some_and(|cap| cap.workspace.is_none_or(|workspace| !workspace.is_valid()))
        {
            return Err(format!(
                "{}: NAG route memory dimensions are unavailable",
                self.model
            ));
        }
        Ok(cfg.is_active().then_some(cfg))
    }
    pub fn reject_active_nag(&self, lane_label: &str) -> Result<(), String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        if let Some(bound) = options.nag.as_ref() {
            let cfg = bound
                .value
                .to_policy_config()
                .map_err(|error| error.detail)?;
            if cfg.is_active() {
                return Err(format!(
                    "{}: Normalized Attention Guidance is unsupported on {lane_label}",
                    self.model
                ));
            }
        }
        Ok(())
    }

    pub fn resolved_pag(&self) -> Result<Option<gen_core::PagConfig>, String> {
        let Some(bound) = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .pag
            .as_ref()
        else {
            return Ok(None);
        };
        let cfg = bound
            .value
            .to_policy_config()
            .map_err(|error| format!("{}: {}", self.model, error.detail))?;
        let capability = sceneworks_options::pag::capability_from_entry(&self.model_manifest_entry)
            .map_err(|error| format!("{}: {}", self.model, error.detail))?
            .or_else(|| {
                crate::registry::builtin_model_spec(&self.model)
                    .and_then(crate::registry::ModelSpec::pag_value)
                    .and_then(|pag| {
                        let mut stub = JsonObject::new();
                        stub.insert(sceneworks_options::pag::PAG_KEY.to_owned(), pag);
                        sceneworks_options::pag::capability_from_entry(&stub)
                            .ok()
                            .flatten()
                    })
            });
        let Some(capability) = capability else {
            return Err(format!(
                "{} does not support Perturbed-Attention Guidance (advanced.pag)",
                self.model
            ));
        };
        capability
            .resolve(Some(&cfg))
            .map_err(|error| format!("{}: {error}", self.model))?;
        Ok(Some(cfg))
    }

    /// Resolve typed `advanced.pag` directly against a linked provider's [`gen_core::PagCapability`].
    pub fn resolved_pag_with_capability(
        &self,
        capability: Option<&gen_core::PagCapability>,
    ) -> Result<Option<gen_core::PagConfig>, String> {
        let Some(bound) = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .pag
            .as_ref()
        else {
            return Ok(None);
        };
        let cfg = bound
            .value
            .to_policy_config()
            .map_err(|error| format!("{}: {}", self.model, error.detail))?;
        let Some(capability) = capability else {
            return Err(format!(
                "{} does not support Perturbed-Attention Guidance (advanced.pag)",
                self.model
            ));
        };
        capability
            .resolve(Some(&cfg))
            .map_err(|error| format!("{}: {error}", self.model))?;
        Ok(Some(cfg))
    }

    /// Refuse active Perturbed-Attention Guidance (`scale > 0.0`) on lanes that cannot execute a
    /// native perturbed-attention pass (external ComfyUI graph execution, SDXL tile detail, or
    /// bespoke pose-control adapters without PAG). `None` or `scale == 0.0` is a valid no-op.
    pub fn reject_active_pag(&self, lane_label: &str) -> Result<(), String> {
        let Some(bound) = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .pag
            .as_ref()
        else {
            return Ok(());
        };
        let cfg = bound
            .value
            .to_policy_config()
            .map_err(|error| format!("{}: {}", self.model, error.detail))?;
        cfg.validate()
            .map_err(|error| format!("{}: {error}", self.model))?;
        if cfg.scale > 0.0 {
            return Err(format!(
                "{}: Perturbed-Attention Guidance (advanced.pag) is not supported on the {lane_label} lane",
                self.model
            ));
        }
        Ok(())
    }

    /// Return the resolved `advanced.lowResStart` wire config when bound on this request.
    pub fn resolved_low_res_start(
        &self,
    ) -> Option<sceneworks_options::low_res_start::LowResStartWireConfig> {
        self.resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .low_res_start
            .as_ref()
            .map(|bound| bound.value.clone())
    }

    /// Resolve typed `advanced.lowResStart` against the linked provider's `supports_low_res_start`
    /// capability and the request's resolved step count (`SW-6942`: `FEAT-1`, `PIPE-2`, `E5`).
    ///
    /// Uses bound portable auxiliary PiD paths (`portable_aux_has_bound_pid`) when no explicit
    /// `pid_active` decision is passed; worker lanes that resolve PiD weights against `data_dir`
    /// call [`Self::resolved_low_res_start_spec_with_pid`] (`SW-7221`).
    pub fn resolved_low_res_start_spec(
        &self,
        supports_low_res_start: bool,
        resolved_steps: u32,
    ) -> Result<Option<gen_core::LowResStartSpec>, String> {
        self.resolved_low_res_start_spec_with_pid(
            supports_low_res_start,
            resolved_steps,
            self.portable_aux_has_bound_pid(),
        )
    }

    /// Resolve typed `advanced.lowResStart` with the effective PiD activation flag (`pid_active`)
    /// from weight resolution (`resolve_pid_weights`) (`SW-7221`).
    pub fn resolved_low_res_start_spec_with_pid(
        &self,
        supports_low_res_start: bool,
        resolved_steps: u32,
        pid_active: bool,
    ) -> Result<Option<gen_core::LowResStartSpec>, String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let Some(bound) = options.low_res_start.as_ref() else {
            return Ok(None);
        };
        if !supports_low_res_start {
            return Err(format!(
                "{}: The selected model route does not support Low Res Start.",
                self.model
            ));
        }
        let wire = &bound.value;
        wire.validate_bounds()
            .map_err(|error| format!("{}: {}", self.model, error.detail))?;
        if options.phases.as_ref().is_some_and(|b| !b.value.is_empty()) {
            return Err(format!(
                "{}: Low Res Start cannot be combined with multi-phase sampling (advanced.phases).",
                self.model
            ));
        }
        if !matches!(self.mode.as_str(), "text_to_image" | "image_generation") {
            return Err(format!(
                "{}: Low Res Start is only supported for text-to-image or ordinary single-source img2img, not mode '{}'.",
                self.model, self.mode
            ));
        }
        let has_source_asset_id = self
            .source_asset_id
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let has_reference_asset_id = self
            .reference_asset_id
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let has_authored_ip_adapter_repo = options.ip_adapter_repo.as_ref().is_some_and(|b| {
            matches!(b.origin, Origin::Authored { .. }) && !b.value.trim().is_empty()
        });
        let plain_img2img_reference_asset = has_reference_asset_id
            && sceneworks_options::low_res_start::route_admits_reference_asset_for_plain_img2img(
                &self.model,
                &self.model_manifest_entry,
                has_source_asset_id,
                has_authored_ip_adapter_repo,
                self.advanced_f64("referenceStrength"),
            );
        let disallow_reference_asset_id = has_reference_asset_id && !plain_img2img_reference_asset;
        let has_forbidden_conditioning = disallow_reference_asset_id
            || !self.reference_asset_ids.is_empty()
            || self
                .mask_asset_id
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self
                .character_id
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self
                .character_look_id
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || options.poses.as_ref().is_some_and(|b| !b.value.is_empty())
            || options
                .control_image
                .as_ref()
                .is_some_and(|b| !b.value.trim().is_empty())
            || options
                .control_mode
                .as_ref()
                .is_some_and(|b| !b.value.trim().is_empty())
            || options.control_weights.is_some()
            || has_authored_ip_adapter_repo;
        if has_forbidden_conditioning {
            return Err(format!(
                "{}: Low Res Start cannot be combined with pass-0 edit, reference, IP-Adapter, identity, or control conditioning.",
                self.model
            ));
        }
        let has_source = has_source_asset_id || plain_img2img_reference_asset;
        if sceneworks_options::low_res_start::low_res_start_is_text_to_image_only(
            &self.model_manifest_entry,
        ) && (has_source || options.chained_denoise_passes.is_some())
        {
            return Err(format!(
                "{}: Low Res Start on Krea 2 cannot be combined with a reference image or chained denoise passes.",
                self.model
            ));
        }
        let authored_strength = self.resolved_authored_img2img_strength()?;
        let executed_steps =
            sceneworks_options::low_res_start::executed_steps_after_img2img_strength(
                resolved_steps,
                has_source,
                authored_strength,
            );
        sceneworks_options::low_res_start::validate_low_res_start_k(wire.k, executed_steps)
            .map_err(|error| format!("{}: {}", self.model, error.detail))?;
        let (eff_width, eff_height) = self.pid_effective_base_dimensions(pid_active);
        sceneworks_options::low_res_start::quantize_low_res_dimensions(
            eff_width,
            eff_height,
            wire.scale,
            sceneworks_options::low_res_start::LOW_RES_START_QUANTUM,
            sceneworks_options::low_res_start::LOW_RES_START_MIN_DIM,
        )
        .map_err(|error| format!("{}: {}", self.model, error.detail))?;
        Ok(Some(gen_core::LowResStartSpec {
            version: wire.version,
            k: wire.k as usize,
            scale: Some(wire.scale as f32),
            estimate_source: gen_core::EstimateSource::EndpointEvaluation,
        }))
    }

    /// Return the authored img2img strength normalized across `advanced.strength` (preferred) and
    /// top-level `strength`, validated to `[0.0, 1.0]` without clamping (`SW-7220`).
    pub fn resolved_authored_img2img_strength(&self) -> Result<Option<f64>, String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        if options.top_level_strength_malformed {
            return Err(format!(
                "{}: advanced.strength must be a finite number in [0.0, 1.0]",
                self.model
            ));
        }
        let Some(strength) = self.authored_advanced_f64("strength") else {
            return Ok(None);
        };
        sceneworks_options::low_res_start::validate_img2img_strength_value(
            strength,
            "advanced.strength",
        )
        .map(Some)
        .map_err(|error| format!("{}: {}", self.model, error.detail))
    }

    /// Whether bound portable auxiliary source paths (`portable_aux`) include both `pid_checkpoint`
    /// and `pid_gemma` (`SW-7221`).
    pub fn portable_aux_has_bound_pid(&self) -> bool {
        self.portable_aux.path("pid_checkpoint").is_some()
            && self.portable_aux.path("pid_gemma").is_some()
    }

    /// Effective base dimensions `(width, height)` for this request after PiD base reduction when
    /// `usePid` is requested and PiD is effectively active (`pid_active`) on a PiD-eligible model
    /// (`SW-7221`).
    pub fn pid_effective_base_dimensions(&self, pid_active: bool) -> (u32, u32) {
        let use_pid = pid_active
            && sceneworks_options::low_res_start::pid_backbone_for(&self.model).is_some()
            && self.advanced_bool("usePid").unwrap_or(false);
        let tier = sceneworks_options::low_res_start::pid_output_tier_from_str(
            self.advanced_text("pidTarget"),
        );
        sceneworks_options::low_res_start::pid_effective_dims(
            self.width,
            self.height,
            use_pid,
            tier,
        )
    }

    /// Refuse active `advanced.lowResStart` on bespoke lanes (ControlNet, IP-Adapter, PuLID,
    /// multi-phase, external ComfyUI, etc.) that cannot execute low-res generation.
    pub fn reject_low_res_start(&self, lane_label: &str) -> Result<(), String> {
        if self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .low_res_start
            .is_some()
        {
            return Err(format!(
                "{}: Low Res Start (advanced.lowResStart) is not supported on the {lane_label} lane",
                self.model
            ));
        }
        Ok(())
    }

    /// Return the resolved `advanced.chainedDenoisePasses` wire config when bound on this request.
    pub fn resolved_chained_denoise_passes(
        &self,
    ) -> Option<sceneworks_options::chained_denoise_passes::ChainedDenoisePassesWireConfig> {
        self.resolved_advanced
            .as_ref()
            .expect("image options must be resolved")
            .chained_denoise_passes
            .as_ref()
            .map(|bound| bound.value.clone())
    }

    /// Lower validated `advanced.chainedDenoisePasses` directly into the engine's canonical
    /// [`gen_core::ChainedDenoisePassesSpec`] without a parallel schema (`SW-7048`: `FEAT-2`,
    /// `§6.15`, `OPT-6`).
    pub fn resolved_chained_denoise_passes_spec(
        &self,
        supports_chained_denoise_passes: bool,
    ) -> Result<Option<gen_core::ChainedDenoisePassesSpec>, String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let Some(bound) = options.chained_denoise_passes.as_ref() else {
            return Ok(None);
        };
        if !supports_chained_denoise_passes {
            return Err(format!(
                "{}: The selected model route does not support chained denoise passes.",
                self.model
            ));
        }
        if options.phases.as_ref().is_some_and(|b| !b.value.is_empty()) {
            return Err(format!(
                "{}: Chained denoise passes cannot be combined with multi-phase sampling (advanced.phases).",
                self.model
            ));
        }
        bound
            .value
            .validate_structure()
            .map_err(|error| format!("{}: {}", self.model, error.detail))?;
        let raw = serde_json::to_value(&bound.value).map_err(|error| {
            format!("{}: invalid chainedDenoisePasses wire: {error}", self.model)
        })?;
        let spec: gen_core::ChainedDenoisePassesSpec =
            serde_json::from_value(raw).map_err(|error| {
                format!("{}: invalid chainedDenoisePasses spec: {error}", self.model)
            })?;
        spec.validate_structure(&self.model)
            .map_err(|error| error.to_string())?;
        Ok(Some(spec))
    }

    /// Resolve `advanced.cfgZeroStar` against route capability (`features.cfg_zero_star`),
    /// failing closed when enabled on an unsupported route or combined with `advanced.phases`.
    pub fn resolved_cfg_zero_star(&self, supports_cfg_zero_star: bool) -> Result<bool, String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        let enabled = options
            .cfg_zero_star
            .as_ref()
            .is_some_and(|bound| bound.value);
        if !enabled {
            return Ok(false);
        }
        if !supports_cfg_zero_star {
            return Err(format!(
                "{}: The selected model route does not support CFG-Zero* guidance (advanced.cfgZeroStar).",
                self.model
            ));
        }
        if options.phases.as_ref().is_some_and(|b| !b.value.is_empty()) {
            return Err(format!(
                "{}: CFG-Zero* guidance (advanced.cfgZeroStar) cannot be combined with multi-phase sampling (advanced.phases).",
                self.model
            ));
        }
        Ok(true)
    }

    /// Refuse active `advanced.chainedDenoisePasses` (and `advanced.cfgZeroStar`) on bespoke lanes
    /// that do not run the shared pass runner.
    pub fn reject_chained_denoise_passes(&self, lane_label: &str) -> Result<(), String> {
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        if options.chained_denoise_passes.is_some() {
            return Err(format!(
                "{}: Chained denoise passes (advanced.chainedDenoisePasses) is not supported on the {lane_label} lane",
                self.model
            ));
        }
        if options.cfg_zero_star.as_ref().is_some_and(|b| b.value) {
            return Err(format!(
                "{}: CFG-Zero* guidance (advanced.cfgZeroStar) is not supported on the {lane_label} lane",
                self.model
            ));
        }
        Ok(())
    }

    /// Legacy authoring/persistence reader. Execution uses [`Self::resolved_quant_bits`].
    /// Explicit quantization bits (or the verified portable binding's frozen tier), before
    /// model-specific defaults or tier validation.
    pub fn quant_bits(&self) -> Option<i64> {
        crate::payload_util::request_quant_bits(&self.advanced)
    }

    /// Precision for native execution, including the verified portable tier only when the
    /// caller left `mlxQuantize` absent. Authored null deliberately suppresses that fallback.
    pub fn resolved_quant_bits(&self) -> Option<i64> {
        if crate::source_precision::SourcePrecision::for_entry(&self.model_manifest_entry).is_some()
        {
            return None;
        }
        let options = self
            .resolved_advanced
            .as_ref()
            .expect("image options must be resolved");
        crate::payload_util::request_quant_bits_typed(
            options.mlx_quantize.as_ref(),
            self.portable_aux.bound_tier(),
        )
    }

    /// The preferred standard packed tier before installed-artifact fallback. An explicit or
    /// verified source-bound choice takes precedence over the model's automatic default.
    pub fn standard_tier_preference(&self) -> Option<&'static str> {
        self.resolved_quant_bits()
            .map(|bits| {
                if bits <= 0 {
                    "bf16"
                } else if bits <= 4 {
                    "q4"
                } else {
                    "q8"
                }
            })
            .or_else(|| declared_standard_image_default_tier(&self.model_manifest_entry))
    }

    /// Probe one exact artifact tier without rewriting the authored request or its verified
    /// source binding. The probe is transient and cannot be persisted as user intent.
    pub fn with_probe_quant_bits(&self, bits: i64) -> Self {
        let mut probe = self.clone();
        probe
            .resolved_advanced
            .as_mut()
            .expect("image options must be resolved")
            .mlx_quantize = Some(Bound {
            value: Some(bits),
            origin: crate::resolved_options::Origin::Internal("artifact tier probe"),
        });
        probe
    }

    /// The prompt image `index` of this job rendered: `prompt` for an ordinary request, and
    /// `prompts[index % prompts.len()]` for a native prompt batch (prompt-minor order — the engine
    /// renders the whole prompt list once per `count` repetition).
    pub fn image_prompt(&self, index: usize) -> &str {
        if self.prompts.is_empty() {
            &self.prompt
        } else {
            &self.prompts[self.image_prompt_index(index)]
        }
    }

    /// Which of the request's prompts image `index` rendered; 0 without a prompt batch.
    pub fn image_prompt_index(&self, index: usize) -> usize {
        // MOSS repeats each prompt's images together (prompt-major); other providers use
        // the historical prompt-minor convention.
        let prompt_index = if crate::moss_image::is_moss(self.policy_model()) {
            index / self.count.max(1) as usize
        } else {
            index
        };
        prompt_index % self.prompts.len().max(1)
    }

    /// The images this request produces: `count`, or `prompts × count` for a native prompt batch.
    pub fn image_count(&self) -> u32 {
        let embedding_batch =
            if crate::moss_image::is_moss(self.policy_model()) && self.mode == "edit_image" {
                self.resolved_advanced
                    .as_ref()
                    .and_then(|options| options.moss_image_advanced.as_ref())
                    .and_then(|bound| bound.value.positive.as_ref())
                    .and_then(|positive| positive.values.metadata.as_ref())
                    .and_then(|metadata| metadata.shape.first())
                    .copied()
                    .filter(|count| *count <= 8)
                    .unwrap_or(1)
            } else {
                1
            };
        self.count.saturating_mul(
            u32::try_from(self.prompts.len().max(embedding_batch).max(1)).unwrap_or(u32::MAX),
        )
    }

    /// Parse a job payload (the `payload` object of a `JobSnapshot`). Infallible:
    /// missing fields fall back to the Python defaults and `project_id` may be empty
    /// — the caller validates it is present (the worker rejects an empty project id).
    pub fn from_payload(payload: &JsonObject) -> Self {
        Self::from_payload_internal(payload, true)
    }

    fn from_payload_internal(payload: &JsonObject, parse_flux3: bool) -> Self {
        // Hoisted above the struct literal because the geometry now depends on it — the same shape
        // `VideoRequest::from_payload` uses, and the reason the field is read here rather than in
        // field order below.
        let model_manifest_entry = object_or_empty(payload, "modelManifestEntry");
        let (default_width, default_height) = default_resolution(&model_manifest_entry)
            .unwrap_or((DEFAULT_DIMENSION, DEFAULT_DIMENSION));
        let (default_width, default_height) = if payload.get("model").and_then(Value::as_str)
            == Some(ideogram46::ID)
            && ideogram46::reference_ids(payload).is_ok_and(|ids| !ids.is_empty())
        {
            (0, 0)
        } else {
            (default_width, default_height)
        };
        let default_count = default_count(&model_manifest_entry).unwrap_or(DEFAULT_COUNT);
        Self {
            project_id: string_or(payload, "projectId", ""),
            mode: nonempty_string_or(payload, "mode", DEFAULT_MODE),
            prompt: string_or(payload, "prompt", ""),
            prompts: payload
                .get(crate::image_sampling_controls::PROMPTS_KEY)
                .and_then(Value::as_array)
                .map(|prompts| {
                    prompts
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
            negative_prompt: string_or(payload, "negativePrompt", ""),
            model: nonempty_string_or(payload, "model", DEFAULT_MODEL),
            count: unsigned_or(payload.get("count"), default_count),
            seed: optional_i64(payload, "seed"),
            seeds: int_array(payload, "seeds"),
            width: unsigned_or(payload.get("width"), default_width),
            height: unsigned_or(payload.get("height"), default_height),
            style_preset: nonempty_string_or(payload, "stylePreset", DEFAULT_STYLE_PRESET),
            style_id: optional_id(payload, "styleId"),
            loras: array_or_empty(payload, "loras"),
            character_id: optional_id(payload, "characterId"),
            character_look_id: optional_id(payload, "characterLookId"),
            source_asset_id: optional_id(payload, "sourceAssetId"),
            reference_asset_id: optional_id(payload, "referenceAssetId"),
            reference_asset_ids: string_list(payload, "referenceAssetIds"),
            ref_mod_ids: crate::refmod::payload_ref_mod_selections(payload),
            ref_mod_ids_error: crate::refmod::ref_mod_ids_payload_error(payload),
            ref_mod_composition: crate::refmod::payload_ref_mod_composition(payload),
            flux3_reference_request: (parse_flux3
                && flux3::is_model(&nonempty_string_or(payload, "model", DEFAULT_MODEL)))
            .then(|| flux3::parse(payload)),
            mask_asset_id: optional_id(payload, "maskAssetId"),
            fit_mode: normalize_fit_mode(payload.get("fitMode").and_then(Value::as_str)),
            model_manifest_entry,
            variant: optional_id(payload, "variant"),
            advanced: object_or_empty(payload, "advanced"),
            resolved_advanced: None,
            portable_aux: Default::default(),
            upscale: parse_upscale(payload),
            hires_fix: parse_hires_fix(payload),
        }
    }
}

/// Parse the optional `upscale` object (the Image Studio "Upscale" toggle). A missing or
/// malformed value falls back to the disabled default for tolerant legacy reads. Execution
/// boundaries call `validate_image_request_payload` first and reject malformed controls.
fn parse_upscale(payload: &JsonObject) -> ImageUpscaleRequest {
    payload
        .get("upscale")
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

/// Parse the optional `hiresFix` object. As with `upscale`, malformed data falls back to the
/// disabled default so older and hand-authored payloads remain compatibility-safe.
fn parse_hires_fix(payload: &JsonObject) -> HiresFixRequest {
    payload
        .get("hiresFix")
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

/// The shared Hires.fix preflight gate (sc-26644): `None` admits, `Some(message)` refuses with a
/// caller-facing message. Hires.fix is a plain text-to-image second pass: existing edit/control
/// inputs, PiD, multi-phase sampling, and the separate post-generation upscaler are intentionally
/// mutually exclusive rather than being silently dropped by a provider.
///
/// Lives in core so the two boundaries that must agree cannot drift: the worker re-applies it
/// before any model load, and the API applies it at image-job enqueue (the typed route used to
/// drop the web's top-level `hiresFix` entirely, so a request for a model that should refuse it
/// returned 201 and the worker-side refusal never fired). `family` is resolved by the caller —
/// the worker falls back to the generators registry on macOS, the API reads the canonicalized
/// manifest entry.
pub fn hires_fix_request_error(request: &ImageRequest, family: &str) -> Option<String> {
    if request.hires_fix.is_disabled() {
        return None;
    }
    if request.mode != "text_to_image" {
        return Some("Hires.fix is only available for text-to-image generation.".to_owned());
    }
    if request.upscale.enabled {
        return Some(
            "Hires.fix and the post-generation Upscale option are mutually exclusive.".to_owned(),
        );
    }
    let options = request
        .resolved_advanced
        .as_ref()
        .expect("Hires.fix execution options must be resolved");
    let advertises_img2img = request
        .model_manifest_entry
        .get("ui")
        .and_then(|ui| ui.get("img2img"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if family != "sdxl" && !advertises_img2img {
        return Some(format!(
            "Hires.fix requires an img2img-capable model; '{}' does not advertise that capability.",
            request.model
        ));
    }
    let has_edit_or_control_input = request.source_asset_id.is_some()
        || request.reference_asset_id.is_some()
        || !request.reference_asset_ids.is_empty()
        || request.mask_asset_id.is_some()
        || request.character_id.is_some()
        || request.character_look_id.is_some()
        || options
            .poses
            .as_ref()
            .is_some_and(|poses| !poses.value.is_empty())
        || options
            .control_image
            .as_ref()
            .is_some_and(|id| !id.value.trim().is_empty());
    if has_edit_or_control_input {
        return Some(
            "Hires.fix cannot be combined with image-edit, reference, character, mask, or strict-control inputs."
                .to_owned(),
        );
    }
    if options.use_pid.as_ref().is_some_and(|value| value.value) {
        return Some("Hires.fix and PiD super-resolution are mutually exclusive.".to_owned());
    }
    if options
        .phases
        .as_ref()
        .is_some_and(|phases| !phases.value.is_empty())
    {
        return Some("Hires.fix cannot be combined with multi-phase sampling.".to_owned());
    }
    let acceleration_sampler = options
        .sampler
        .as_ref()
        .map(|sampler| sampler.value.trim())
        .map(str::to_ascii_lowercase)
        .is_some_and(|sampler| matches!(sampler.as_str(), "lightning" | "lcm" | "hyper"));
    if !model_supports_hires_fix(request) || acceleration_sampler {
        return Some(
            "Hires.fix is not supported by Lightning, LCM, or Hyper acceleration samplers because they do not accept the required img2img second pass."
                .to_owned(),
        );
    }
    let upscale_by = request.hires_fix.effective_upscale_by();
    let target_width = hires_fix_target_dimension(request.width, upscale_by);
    let target_height = hires_fix_target_dimension(request.height, upscale_by);
    if target_width > 4096 || target_height > 4096 {
        return Some(format!(
            "Hires.fix target {}x{} exceeds the 4096px image limit; lower the base resolution or Upscale by value.",
            target_width, target_height
        ));
    }
    None
}

/// The checkpoint's `image.supportsHiresFix` product fact (absent means true). A builtin reads it
/// from its compiled typed spec, which author choices cannot change, so overriding the model's
/// defaults in `user.models.jsonc` can never re-enable a pass the checkpoint cannot run. Any other
/// model reads the manifest entry the request carries.
fn model_supports_hires_fix(request: &ImageRequest) -> bool {
    match crate::registry::builtin_model_spec(&request.model) {
        Some(spec) => spec.product.supports_hires_fix(),
        None => crate::registry::supports_hires_fix(request.model_manifest_entry.get("image")),
    }
}

/// The post-first-pass target side: `dimension × upscale_by`, rounded. Shared by the enqueue
/// gate above and the worker's Hires.fix multi-pass refinement contract.
pub use sceneworks_options::image_request::hires_fix_target_dimension;

pub(crate) fn normalize_fit_mode(value: Option<&str>) -> String {
    let normalized = value
        .unwrap_or(DEFAULT_FIT_MODE)
        .trim()
        .to_ascii_lowercase();
    if FIT_MODES.contains(&normalized.as_str()) {
        normalized
    } else {
        DEFAULT_FIT_MODE.to_owned()
    }
}

/// The ORDERED condition-image asset ids of a one-ordered-list image edit, or `None` when a carrier
/// is malformed. Re-exported from the router so the API validates the EXACT list the worker will
/// render, in the exact order — see `sceneworks_core::jobs_store::qwen_image_2_1_reference_ids` for
/// why the order is semantic rather than bookkeeping.
pub use crate::jobs_store::qwen_image_2_1_reference_ids as ordered_image_reference_ids;

pub use sceneworks_options::image_request::{
    ordered_image_reference_error, ordered_image_reference_ids_for_model,
};

pub use sceneworks_options::image_request::{
    flux3_requested_tier, requests_fp8r_tier, Flux3Tier, FLUX3_PRECISION_CARRIERS,
    FLUX3_TIERED_MODEL_IDS, FP8R_QUANT_TIER,
};

pub use sceneworks_options::image_request::{
    is_w4a8_tier, requests_w4a8_tier, w4a8_tier_refusal, BLOCK_STREAMING_RUNG, W4A8_QUANT_TIER,
    W4A8_TIER_MODEL_ID,
};

pub fn flux3_requested_tier_resolved(options: &ImageAdvanced) -> Result<Flux3Tier, String> {
    let named = options
        .quant_tier
        .as_ref()
        .map(|bound| bound.value.trim())
        .filter(|tier| !tier.is_empty())
        .map(|tier| {
            let key = tier.to_ascii_lowercase();
            match key.as_str() {
                "dense" => Ok(Flux3Tier::Bf16),
                other => Flux3Tier::from_key(other).ok_or_else(|| {
                    format!(
                        "advanced.quantTier {tier:?} is not a FLUX 3 Image Klein package; the \
                         packages are bf16, q4, q8, fp8r and nvfp4"
                    )
                }),
            }
        })
        .transpose()?;
    let bits = options
        .mlx_quantize
        .as_ref()
        .and_then(|bound| bound.value)
        .map(|bits| match bits {
            bits if bits <= 0 => Ok(Flux3Tier::Bf16),
            4 => Ok(Flux3Tier::Q4),
            8 => Ok(Flux3Tier::Q8),
            other => Err(format!(
                "advanced.mlxQuantize {other} is not a FLUX 3 Image Klein package; the bit \
                 tiers are 0 (bf16), 4 and 8"
            )),
        })
        .transpose()?;
    if options.conv_rot.as_ref().is_some_and(|bound| bound.value) {
        return Err("advanced.convRot is not a FLUX 3 Image Klein package".to_owned());
    }
    match (named, bits) {
        (None, None) => Ok(Flux3Tier::Bf16),
        (Some(tier), None) | (None, Some(tier)) => Ok(tier),
        (Some(named), Some(bits)) if named == bits => Ok(named),
        (Some(named), Some(bits)) => Err(format!(
            "advanced.quantTier {:?} and advanced.mlxQuantize ({}) name different FLUX 3 \
             packages; send one",
            named.key(),
            bits.key()
        )),
    }
}

pub use sceneworks_options::image_request::image_quant_tier_refusal;

pub fn image_quant_tier_refusal_resolved(model: &str, options: &ImageAdvanced) -> Option<String> {
    if FLUX3_TIERED_MODEL_IDS.contains(&model) {
        return flux3_requested_tier_resolved(options)
            .err()
            .map(|reason| format!("{model}: {reason}"));
    }
    // SW-6135: the W4A8 tier, judged by the same rule the raw API validation applies. The
    // routing probe carries only precision fields, so pose and memory-rung shape stay with that
    // validation and the worker's own load-time refusals.
    if options
        .quant_tier
        .as_ref()
        .is_some_and(|tier| is_w4a8_tier(&tier.value))
    {
        let has_bits = options
            .mlx_quantize
            .as_ref()
            .is_some_and(|bound| bound.value.is_some());
        let has_poses = options
            .poses
            .as_ref()
            .is_some_and(|poses| !poses.value.is_empty());
        return w4a8_tier_refusal(model, has_bits, has_poses, None);
    }
    options
        .quant_tier
        .as_ref()
        .is_some_and(|tier| tier.value.trim().eq_ignore_ascii_case(FP8R_QUANT_TIER))
        .then(|| {
            format!(
                "advanced.quantTier \"{FP8R_QUANT_TIER}\" selects a publisher FP8 rowwise package, and \
                 {model} ships none (only {FLUX3_TIERED_MODEL_IDS:?} do)"
            )
        })
}

/// Refuse a FLUX 3 package absent from the authoritative catalog. Tier routing is a native
/// capability, not proof that an artifact has verified pins. In particular, base q4/q8 cannot
/// borrow distilled conversion hashes or silently fall through to the default dense row.
/// The API applies this after preset/model canonicalization; workers independently verify the
/// selected package and its conversion pins before loading it.
///
/// `variant` is the job's top-level variant: like admission, it outranks the advanced carriers
/// ([`ImageAdvanced::bind_variant`]).
pub fn flux3_catalog_tier_refusal(
    model: &str,
    variant: Option<&str>,
    advanced: &JsonObject,
    manifest: &Value,
) -> Option<String> {
    if !FLUX3_TIERED_MODEL_IDS.contains(&model) {
        return None;
    }
    let named = if variant.is_some_and(|tier| !tier.trim().is_empty()) {
        let mut options = ImageAdvanced::default();
        options.bind_variant(variant);
        flux3_requested_tier_resolved(&options)
    } else {
        flux3_requested_tier(advanced)
    };
    let tier = match named {
        Ok(tier) => tier,
        Err(reason) => return Some(format!("{model}: {reason}")),
    };
    flux3_catalog_tier_refusal_for_tier(model, tier, manifest)
}

pub fn flux3_catalog_tier_refusal_resolved(
    model: &str,
    options: &ImageAdvanced,
    manifest: &Value,
) -> Option<String> {
    if !FLUX3_TIERED_MODEL_IDS.contains(&model) {
        return None;
    }
    let tier = match flux3_requested_tier_resolved(options) {
        Ok(tier) => tier,
        Err(reason) => return Some(format!("{model}: {reason}")),
    };
    flux3_catalog_tier_refusal_for_tier(model, tier, manifest)
}

fn flux3_catalog_tier_refusal_for_tier(
    model: &str,
    tier: Flux3Tier,
    manifest: &Value,
) -> Option<String> {
    let declared =
        manifest
            .get("downloads")
            .and_then(Value::as_array)
            .is_some_and(|rows| {
                rows.iter().any(|row| {
            row.get("coRequisite").and_then(Value::as_bool) != Some(true)
                && row.get("variant").and_then(Value::as_str) == Some(tier.key())
                && !crate::model_artifacts::artifact_selection::is_pending_artifact_download(row)
                && (!matches!(tier, Flux3Tier::Q4 | Flux3Tier::Q8)
                    || crate::model_artifacts::artifact_selection::local_derivation(row).is_some())
        })
            });
    if declared {
        return None;
    }
    let evidence = if model == "flux3_klein_base" && matches!(tier, Flux3Tier::Q4 | Flux3Tier::Q8) {
        " Verified base conversion output size and SHA-256 pins are required before installation \
         can be offered. Distilled pins cannot be reused."
    } else {
        " Install a catalog-declared package with verified artifact pins."
    };
    Some(format!("{model}: the {} package has no verified catalog artifact.{evidence} No dense fallback is permitted.", tier.key()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn payload(value: Value) -> JsonObject {
        value.as_object().cloned().unwrap()
    }

    /// Memory is priced at the images one engine call holds, not at how many the job asks for.
    #[test]
    fn execution_batch_counts_images_rendered_together() {
        let batch = |value| ImageRequest::from_payload(&payload(value)).execution_batch();
        assert_eq!(batch(json!({"projectId": "p", "count": 4})), 1);
        assert_eq!(
            batch(json!({"projectId": "p", "prompt": "a", "prompts": ["a", "b"], "count": 2})),
            4
        );
        assert_eq!(
            batch(json!({
                "projectId": "p",
                "count": 3,
                "modelManifestEntry": {"image": {"nativeCountBatch": true}}
            })),
            3
        );
    }

    /// SW-7166: execution keeps the AUTHORED top-level `variant` — the field admission ranks
    /// first — even when the resolved payload does not carry it; blank is absent.
    #[test]
    fn a_resolved_request_keeps_the_authored_top_level_variant() {
        let authored = payload(json!({"projectId": "p", "variant": " q4 "}));
        let effective = payload(json!({"projectId": "p"}));
        let request = ImageRequest::from_resolved(&authored, &effective).unwrap();
        assert_eq!(request.variant.as_deref(), Some("q4"));
        let blank = payload(json!({"projectId": "p", "variant": "  "}));
        assert_eq!(
            ImageRequest::from_resolved(&blank, &blank).unwrap().variant,
            None
        );
    }

    /// SW-7183: the execution request carries the tier admission selected
    /// (`requested_runtime_variant`), so a loader reading `resolved_quant_bits` or the named
    /// `quantTier` loads what admission priced: `variant` over `quantTier` over `mlxQuantize`.
    #[test]
    fn the_resolved_tier_is_the_one_admission_selects() {
        use crate::model_artifacts::artifact_selection::requested_runtime_variant;
        let bits_tier = |bits: Option<i64>| match bits {
            Some(bits) if bits <= 0 => Some("bf16"),
            Some(bits) if bits <= 4 => Some("q4"),
            Some(_) => Some("q8"),
            None => None,
        };
        // (payload, resolved bits, resolved named tier)
        let cases = [
            (
                json!({"variant": "q4", "advanced": {"mlxQuantize": 8}}),
                Some(4),
                Some("q4"),
            ),
            (
                json!({"variant": " Q8 ", "advanced": {"quantTier": "q4"}}),
                Some(8),
                Some("q8"),
            ),
            (
                json!({"variant": "bf16", "advanced": {"mlxQuantize": null}}),
                Some(0),
                Some("bf16"),
            ),
            (
                json!({"advanced": {"quantTier": "q4", "mlxQuantize": 8}}),
                Some(4),
                Some("q4"),
            ),
            (
                json!({"advanced": {"quantTier": "q8"}}),
                Some(8),
                Some("q8"),
            ),
            (json!({"advanced": {"mlxQuantize": 16}}), Some(0), None),
            (json!({"advanced": {"mlxQuantize": 6}}), Some(6), None),
            (
                json!({"variant": "nvfp4", "advanced": {"mlxQuantize": null}}),
                None,
                Some("nvfp4"),
            ),
            (
                json!({"advanced": {"quantTier": "nvfp4"}}),
                None,
                Some("nvfp4"),
            ),
            (json!({}), None, None),
        ];
        for (fields, bits, named) in cases {
            let mut value = json!({"projectId": "p", "model": "sdxl"});
            for (key, field) in fields.as_object().unwrap() {
                value[key] = field.clone();
            }
            let payload = payload(value);
            let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
            assert_eq!(request.resolved_quant_bits(), bits, "{fields}");
            assert_eq!(request.advanced_text("quantTier"), named, "{fields}");
            let admitted = requested_runtime_variant(&payload);
            let loaded = named.filter(|tier| *tier == "nvfp4").or(bits_tier(bits));
            assert_eq!(loaded, admitted.as_deref(), "{fields}");
            // The caller's authored options are kept as written.
            assert_eq!(request.advanced, object_or_empty(&payload, "advanced"));
        }

        // FLUX 3 Klein reads the variant through its own package resolver, and still refuses an
        // advanced.quantTier / advanced.mlxQuantize pair that names two packages.
        let flux3 = |fields: Value| {
            let mut value = json!({"projectId": "p", "model": "flux3_klein"});
            for (key, field) in fields.as_object().unwrap() {
                value[key] = field.clone();
            }
            let payload = payload(value);
            ImageRequest::from_resolved(&payload, &payload)
                .unwrap()
                .resolved_flux3_tier()
        };
        assert_eq!(flux3(json!({"variant": "q4"})), Ok(Flux3Tier::Q4));
        assert_eq!(
            flux3(json!({"variant": "q8", "advanced": {"quantTier": "fp8r"}})),
            Ok(Flux3Tier::Q8)
        );
        assert!(flux3(json!({"advanced": {"quantTier": "q4", "mlxQuantize": 8}})).is_err());
    }

    /// SW-7184: the two tier carriers admission and the loaders used to read differently. A
    /// top-level `variant` decides ConvRot (`int8-convrot` on, any other variant off), and the
    /// legacy `advanced.quant` names the tier in `quantTier`'s slot, so the loaders' `convRot`
    /// flag and named tier are the ones admission (`requested_runtime_variant`) priced.
    #[test]
    fn convrot_variant_and_legacy_quant_bind_the_tier_admission_selects() {
        use crate::model_artifacts::artifact_selection::requested_runtime_variant;
        use crate::resolved_options::RouteOptionFacts;
        let imported = json!({
            "id": "imported_krea", "type": "image", "family": "krea_2",
            "importSourceShape": "transformer_file"
        });
        let bind = |fields: Value| {
            let mut value = json!({"projectId": "p", "model": "krea_2_turbo"});
            for (key, field) in fields.as_object().unwrap() {
                value[key] = field.clone();
            }
            let payload = payload(value);
            let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
            (payload, request)
        };
        // (payload, admitted tier, loaded convRot, loaded named tier, loaded bits)
        let cases = [
            (
                json!({"variant": "int8-convrot"}),
                Some("int8-convrot"),
                Some(true),
                Some("int8-convrot"),
                None,
            ),
            (
                json!({"variant": "INT8-ConvRot", "advanced": {"convRot": false, "mlxQuantize": 8}}),
                Some("int8-convrot"),
                Some(true),
                Some("int8-convrot"),
                None,
            ),
            (
                json!({"variant": "q8", "advanced": {"convRot": true}}),
                Some("q8"),
                Some(false),
                Some("q8"),
                Some(8),
            ),
            (
                json!({"advanced": {"convRot": true}}),
                None,
                Some(true),
                None,
                None,
            ),
            (
                json!({"advanced": {"quant": "q8", "mlxQuantize": 4}, "modelManifestEntry": imported.clone()}),
                Some("q8"),
                None,
                Some("q8"),
                Some(8),
            ),
            (
                json!({"advanced": {"quantTier": "q4", "quant": "q8"}, "modelManifestEntry": imported.clone()}),
                Some("q4"),
                None,
                Some("q4"),
                Some(4),
            ),
            (
                json!({"advanced": {"quant": "nvfp4"}, "modelManifestEntry": imported.clone()}),
                Some("nvfp4"),
                None,
                Some("nvfp4"),
                None,
            ),
            // No builtin loader honors `quant`, so neither does admission there.
            (
                json!({"advanced": {"quant": "q8", "mlxQuantize": 4}}),
                Some("q4"),
                None,
                None,
                Some(4),
            ),
        ];
        for (fields, admitted, conv_rot, named, bits) in cases {
            let (payload, request) = bind(fields.clone());
            let facts = RouteOptionFacts::from_payload_syntax(&payload);
            assert_eq!(
                requested_runtime_variant(&payload).as_deref(),
                admitted,
                "{fields}"
            );
            assert_eq!(request.advanced_bool("convRot"), conv_rot, "{fields}");
            assert_eq!(
                facts.conv_rot_selected(),
                conv_rot == Some(true),
                "{fields}: admission's ConvRot choice"
            );
            assert_eq!(request.advanced_text("quantTier"), named, "{fields}");
            assert_eq!(request.resolved_quant_bits(), bits, "{fields}");
        }
    }

    #[test]
    fn resolved_image_options_preserve_effective_values_and_authored_origin() {
        let authored = payload(json!({
            "projectId": "p",
            "advanced": {"steps": "8", "timestepShift": "2.5", "enhancePrompt": true}
        }));
        let effective = payload(json!({
            "projectId": "p",
            "advanced": {"steps": 8, "schedulerShift": 2.5, "enhancePrompt": true, "decoder": "native"}
        }));
        let request = ImageRequest::from_resolved(&authored, &effective).unwrap();
        assert_eq!(request.advanced.get("steps"), Some(&json!("8")));
        assert_eq!(request.advanced_i64("steps"), Some(8));
        assert_eq!(request.advanced_f64("timestepShift"), Some(2.5));
        assert_eq!(request.advanced_bool("enhancePrompt"), Some(true));
        assert_eq!(request.advanced_text("decoder"), Some("native"));
        assert_eq!(
            request.effective_advanced_wire(),
            effective
                .get("advanced")
                .unwrap()
                .as_object()
                .unwrap()
                .clone()
        );
        let options = request.resolved_advanced.unwrap();
        assert_eq!(
            options.scheduler_shift.unwrap().origin,
            crate::resolved_options::Origin::Authored {
                spelling: "timestepShift"
            }
        );
        assert!(matches!(
            options.decoder.unwrap().origin,
            crate::resolved_options::Origin::Default(_)
        ));
    }

    #[test]
    fn resolved_image_options_reject_noncanonical_effective_numbers() {
        let payload = payload(json!({"advanced": {"steps": "8"}}));
        assert!(matches!(
            ImageRequest::from_resolved(&payload, &payload),
            Err(BindingError::InvalidEffectiveValue { .. })
        ));
    }

    #[test]
    fn resolved_image_options_preserve_explicit_null_quantization() {
        let authored = payload(json!({"advanced": {"mlxQuantize": null}}));
        let request = ImageRequest::from_resolved(&authored, &authored).unwrap();
        assert_eq!(request.advanced_i64("mlxQuantize"), None);
        assert_eq!(request.resolved_quant_bits(), None);
        assert_eq!(
            request.effective_advanced_wire().get("mlxQuantize"),
            Some(&Value::Null)
        );
        assert!(matches!(
            request
                .resolved_advanced
                .unwrap()
                .mlx_quantize
                .unwrap()
                .origin,
            crate::resolved_options::Origin::Authored {
                spelling: "mlxQuantize"
            }
        ));
        let absent = payload(json!({"advanced": {}}));
        assert!(ImageRequest::from_resolved(&absent, &absent)
            .unwrap()
            .resolved_advanced
            .unwrap()
            .mlx_quantize
            .is_none());
    }

    #[test]
    fn verified_bound_tier_fills_only_absent_quantization() {
        let trusted = payload(json!({"advanced": {
            "__portableFrozenSources": true,
            "__portableBoundTier": "q4"
        }}));
        let portable_aux =
            crate::portable_aux_bindings::PortableAuxBindings::from_trusted_dispatch(&trusted)
                .unwrap();
        let empty = payload(json!({"advanced": {}}));
        let mut request = ImageRequest::from_resolved(&empty, &empty).unwrap();
        request.portable_aux = portable_aux.clone();
        assert_eq!(request.resolved_quant_bits(), Some(4));

        let explicit = payload(json!({"advanced": {"mlxQuantize": 8}}));
        let mut request = ImageRequest::from_resolved(&explicit, &explicit).unwrap();
        request.portable_aux = portable_aux.clone();
        assert_eq!(request.resolved_quant_bits(), Some(8));

        let null = payload(json!({"advanced": {"mlxQuantize": null}}));
        let mut request = ImageRequest::from_resolved(&null, &null).unwrap();
        request.portable_aux = portable_aux;
        assert_eq!(request.resolved_quant_bits(), None);
    }

    #[test]
    fn artifact_probe_changes_only_typed_quantization() {
        let payload = payload(json!({"advanced": {"mlxQuantize": null}}));
        let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
        let probe = request.with_probe_quant_bits(4);
        assert_eq!(probe.resolved_quant_bits(), Some(4));
        assert_eq!(request.resolved_quant_bits(), None);
        assert_eq!(probe.advanced, request.advanced);
        assert_eq!(
            probe.effective_advanced_wire().get("mlxQuantize"),
            Some(&json!(4))
        );
        assert_eq!(
            probe
                .resolved_advanced
                .unwrap()
                .mlx_quantize
                .unwrap()
                .origin,
            crate::resolved_options::Origin::Internal("artifact tier probe")
        );
    }

    #[test]
    fn typed_flux3_tier_preserves_named_bits_and_conflict() {
        for (advanced, expected) in [
            (json!({}), Ok(Flux3Tier::Bf16)),
            (json!({"quantTier":"Q4"}), Ok(Flux3Tier::Q4)),
            (json!({"mlxQuantize":8}), Ok(Flux3Tier::Q8)),
            (
                json!({"quantTier":"dense","mlxQuantize":0}),
                Ok(Flux3Tier::Bf16),
            ),
            (json!({"quantTier":"q4","mlxQuantize":8}), Err(())),
            (json!({"convRot":true}), Err(())),
        ] {
            let authored = payload(json!({"model": "flux3_klein", "advanced": advanced}));
            let request = ImageRequest::from_resolved(&authored, &authored).unwrap();
            assert_eq!(request.resolved_flux3_tier().map_err(|_| ()), expected);
            assert_eq!(
                request.resolved_flux3_tier(),
                flux3_requested_tier(&request.advanced)
            );
        }
    }

    #[test]
    fn flux3_reference_request_uses_bound_advanced_fields() {
        let valid = payload(json!({
            "model": "flux3_klein", "mode": "edit_image",
            "referenceAssetId": "asset-a",
            "advanced": {"flux3_reference_ids": ["slot-a"]}
        }));
        let request = ImageRequest::from_resolved(&valid, &valid).unwrap();
        let references = request.flux3_reference_request.unwrap().unwrap();
        assert_eq!(references.asset_ids, vec!["asset-a"]);
        assert_eq!(references.reference_ids, Some(vec!["slot-a".to_owned()]));

        let unsupported = payload(json!({
            "model": "flux3_klein", "referenceAssetId": "asset-a",
            "advanced": {"strength": 1.0}
        }));
        let request = ImageRequest::from_resolved(&unsupported, &unsupported).unwrap();
        assert!(request
            .flux3_reference_request
            .unwrap()
            .unwrap_err()
            .contains("strength"));

        let authored =
            payload(json!({"model":"flux3_klein","referenceAssetId":"asset-a","advanced":{}}));
        let effective = payload(
            json!({"model":"flux3_klein","referenceAssetId":"asset-a","advanced":{"strength":0.5}}),
        );
        assert!(ImageRequest::from_resolved(&authored, &effective)
            .unwrap()
            .flux3_reference_request
            .unwrap()
            .is_ok());
    }

    #[test]
    fn pid_checkpoint_binds_named_fields() {
        let payload = payload(json!({"advanced": {"pidCheckpoint": {
            "repo": "SceneWorks/pid-flux", "filename": "student.safetensors"
        }}}));
        let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
        let checkpoint = &request
            .resolved_advanced
            .unwrap()
            .pid_checkpoint
            .unwrap()
            .value;
        assert_eq!(checkpoint.repo.as_deref(), Some("SceneWorks/pid-flux"));
        assert_eq!(checkpoint.filename.as_deref(), Some("student.safetensors"));
    }

    #[test]
    fn control_weights_preserve_nested_shape_for_route_specific_checks() {
        let payload = payload(json!({"advanced": {"controlWeights": {
            "repo": 7, "filename": " ../escape ", "overlayId": " depth ",
            "_catalogAuthorized": "yes", "revision": null
        }}}));
        let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
        let weights = &request
            .resolved_advanced
            .as_ref()
            .unwrap()
            .control_weights
            .as_ref()
            .unwrap()
            .value;
        assert!(weights.repo.is_invalid());
        assert_eq!(weights.filename.valid_trimmed(), Some("../escape"));
        assert_eq!(weights.overlay_id.valid_trimmed(), Some("depth"));
        assert!(weights.catalog_authorized.is_invalid());
        assert_eq!(weights.revision, ControlWeightField::Null);
        assert_eq!(
            request
                .effective_advanced_wire()
                .get("controlWeights")
                .unwrap(),
            &json!({"filename":" ../escape ","overlayId":" depth ","revision":null})
        );
    }

    #[test]
    fn moss_embedding_batch_count_uses_bound_metadata() {
        let request = payload(json!({
            "model": "moss_image_sft",
            "mode": "edit_image",
            "count": 2,
            "advanced": {"mossImageAdvanced": {"positive": {"values": {
                "assetId": "embedding-1", "sha256": "abc",
                "metadata": {"dtype": "f32", "shape": [3, 64], "byteLength": 768, "sha256": "abc"}
            }}}}
        }));
        let bound = ImageRequest::from_resolved(&request, &request).unwrap();
        assert_eq!(bound.image_count(), 6);
    }

    #[test]
    fn typed_and_worker_requests_share_the_no_style_default() {
        use sceneworks_options::generation_contracts::ImageJobRequest;

        for (wire, expected) in [
            (json!({"projectId": "p"}), "none"),
            (
                json!({"projectId": "p", "stylePreset": "preset_noir"}),
                "preset_noir",
            ),
        ] {
            let typed: ImageJobRequest = serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(typed.style_preset, expected);
            assert_eq!(
                ImageRequest::from_payload(&payload(wire)).style_preset,
                expected
            );
        }
    }

    #[test]
    fn defaults_when_payload_is_minimal() {
        let request = ImageRequest::from_payload(&payload(json!({ "projectId": "proj_1" })));
        assert_eq!(request.project_id, "proj_1");
        assert_eq!(request.mode, "text_to_image");
        assert_eq!(request.model, "z_image_turbo");
        assert_eq!(request.count, 4);
        assert_eq!(request.width, 1024);
        assert_eq!(request.height, 1024);
        assert_eq!(request.style_preset, "none");
        assert!(request.style_id.is_none());
        assert_eq!(request.fit_mode, "crop");
        assert_eq!(request.prompt, "");
        assert!(request.seed.is_none());
        assert!(request.seeds.is_empty());
        assert!(request.loras.is_empty());
        assert!(request.advanced.is_empty());
        // No `upscale` object ⇒ the disabled default (the Image Studio toggle is off).
        assert!(request.upscale.is_disabled());
        assert!(request.hires_fix.is_disabled());
    }

    #[test]
    fn parses_inline_upscale_request() {
        let request = ImageRequest::from_payload(&payload(json!({
            "projectId": "p",
            "upscale": { "enabled": true, "engine": "seedvr2", "factor": 4, "softness": 0.5 }
        })));
        assert!(request.upscale.enabled);
        assert_eq!(request.upscale.engine, "seedvr2");
        assert_eq!(request.upscale.factor, 4);
        assert!((request.upscale.softness() - 0.5).abs() < 1e-6);

        // A malformed `upscale` value never aborts parsing — it falls back to disabled.
        let bad = ImageRequest::from_payload(&payload(json!({
            "projectId": "p", "upscale": "yes please"
        })));
        assert!(bad.upscale.is_disabled());
    }

    #[test]
    fn parses_hires_fix_request_and_malformed_payload_defaults_off() {
        let request = ImageRequest::from_payload(&payload(json!({
            "projectId": "p",
            "hiresFix": {
                "enabled": true,
                "steps": 18,
                "denoisingStrength": 0.6,
                "upscaleBy": 2.5,
                "cfgScale": 5.5
            }
        })));
        assert!(request.hires_fix.enabled);
        assert_eq!(request.hires_fix.steps, 18);
        assert_eq!(request.hires_fix.effective_denoising_strength(), 0.6);
        assert_eq!(request.hires_fix.effective_upscale_by(), 2.5);
        assert_eq!(request.hires_fix.cfg_scale, Some(5.5));

        let bad = ImageRequest::from_payload(&payload(json!({
            "projectId": "p", "hiresFix": "yes please"
        })));
        assert!(bad.hires_fix.is_disabled());
    }

    /// RealVisXL Lightning's Hires.fix exclusion is its typed `image.supportsHiresFix: false`
    /// fact, which author choices cannot change: overriding its defaults (or trying to override
    /// the fact itself) in user.models.jsonc still refuses Hires.fix, while a model without the
    /// fact is unaffected.
    #[test]
    fn hires_fix_refusal_follows_the_immutable_supports_hires_fix_fact() {
        let hires = |model: &str, entry: Value| {
            let payload = payload(json!({
                "projectId": "p",
                "model": model,
                "mode": "text_to_image",
                "width": 1024,
                "height": 1024,
                "modelManifestEntry": entry,
                "hiresFix": { "enabled": true, "upscaleBy": 1.5 }
            }));
            ImageRequest::from_resolved(&payload, &payload).unwrap()
        };
        let lightning = crate::registry::builtin_model_spec("realvisxl_lightning").unwrap();
        assert!(!lightning.product.supports_hires_fix());
        let user = json!({
            "defaults": { "steps": 4 },
            "image": { "supportsHiresFix": true },
            "ui": { "label": "My Lightning" }
        });
        let projected = lightning.project(Some(&user));
        assert_eq!(
            projected["defaults"]["steps"],
            json!(4),
            "the author choice applies"
        );
        assert_eq!(
            projected["image"]["supportsHiresFix"],
            json!(false),
            "an author choice cannot change the checkpoint fact"
        );
        let refusal = hires_fix_request_error(&hires("realvisxl_lightning", projected), "sdxl")
            .expect("Hires.fix is refused for RealVisXL Lightning");
        assert!(refusal.contains("Lightning"), "{refusal}");
        // The builtin's compiled fact wins even over a carried entry that omits it.
        assert!(
            hires_fix_request_error(&hires("realvisxl_lightning", json!({})), "sdxl").is_some()
        );

        let realvisxl = crate::registry::builtin_model_spec("realvisxl").unwrap();
        assert!(realvisxl.product.supports_hires_fix());
        assert_eq!(
            hires_fix_request_error(&hires("realvisxl", realvisxl.project(None)), "sdxl"),
            None
        );
        // A non-builtin entry carries its own fact.
        assert!(hires_fix_request_error(
            &hires(
                "user_sdxl",
                json!({ "image": { "supportsHiresFix": false } })
            ),
            "sdxl"
        )
        .is_some());
        assert_eq!(
            hires_fix_request_error(&hires("user_sdxl", json!({})), "sdxl"),
            None
        );
    }

    #[test]
    fn parses_style_id_when_present() {
        let request = ImageRequest::from_payload(&payload(json!({
            "projectId": "p", "styleId": "ghibli-style"
        })));
        assert_eq!(request.style_id.as_deref(), Some("ghibli-style"));

        // A blank id is treated as absent (optional_id trims/filters empties).
        let blank =
            ImageRequest::from_payload(&payload(json!({ "projectId": "p", "styleId": "  " })));
        assert!(blank.style_id.is_none());
    }

    #[test]
    fn preserves_raw_count_and_dimensions_for_explicit_boundary_validation() {
        let raw = payload(json!({"projectId":"p","count":99,"width":10,"height":99999}));
        let request = ImageRequest::from_payload(&raw);
        assert_eq!(
            (request.count, request.width, request.height),
            (99, 10, 99999)
        );
        assert!(validate_image_request_payload(&raw, &JsonObject::new()).is_err());
        let low = payload(json!({"projectId":"p","count":0}));
        assert_eq!(ImageRequest::from_payload(&low).count, 0);
        assert!(validate_image_request_payload(&low, &JsonObject::new()).is_err());
    }

    /// sc-25681: a model's declared `limits.minDimension` below the 256 sanity floor is honoured
    /// (the API admits it, so the worker must not re-size it); a declared floor above 256, or none,
    /// is enforced by the shared boundary, without resizing the parsed value.
    ///
    /// *Mutation that reds this:* clamp to the constant `MIN_DIMENSION` again.
    #[test]
    fn a_declared_floor_below_the_sanity_floor_reaches_the_request() {
        let request = |entry: Value, side: u32| {
            ImageRequest::from_payload(&payload(json!({
                "projectId": "p", "width": side, "height": side, "modelManifestEntry": entry
            })))
        };
        let iris = json!({ "limits": { "minDimension": 16, "maxDimension": 2048 } });
        assert_eq!(request(iris.clone(), 64).width, 64);
        assert_eq!(
            request(iris, 8).height,
            8,
            "parser preserves intent; the shared boundary rejects below-floor requests"
        );
        let high = json!({ "limits": { "minDimension": 512 } });
        assert_eq!(
            request(high, 300).width,
            300,
            "the sanity floor never rises"
        );
        assert_eq!(request(json!({}), 64).width, 64);
    }

    /// sc-25681: a native prompt batch maps image `k` to `prompts[k % len]` (prompt-minor) and
    /// produces `prompts × count` images; an ordinary request is unchanged.
    ///
    /// *Mutation that reds this:* index `prompts[k / count]` (prompt-major).
    #[test]
    fn a_prompt_batch_is_prompt_minor() {
        let batch = ImageRequest::from_payload(&payload(json!({
            "projectId": "p", "prompt": "a", "prompts": ["a", "b", "c"], "count": 2
        })));
        assert_eq!(batch.image_count(), 6);
        let order: Vec<&str> = (0..6).map(|k| batch.image_prompt(k)).collect();
        assert_eq!(order, vec!["a", "b", "c", "a", "b", "c"]);
        let plain = ImageRequest::from_payload(&payload(json!({
            "projectId": "p", "prompt": "solo", "count": 3
        })));
        assert!(plain.prompts.is_empty());
        assert_eq!(plain.image_count(), 3);
        assert_eq!(plain.image_prompt(2), "solo");
    }

    #[test]
    fn reads_numeric_strings_and_seeds() {
        let request = ImageRequest::from_payload(&payload(json!({
            "projectId": "p", "count": "3", "seed": "42", "seeds": [1, "2", null, 3]
        })));
        assert_eq!(request.count, 3);
        assert_eq!(request.seed, Some(42));
        assert_eq!(request.seeds, vec![1, 2, 3]);
    }

    #[test]
    fn normalizes_fit_mode_and_passes_through_maps() {
        let request = ImageRequest::from_payload(&payload(json!({
            "projectId": "p",
            "fitMode": "OUTPAINT",
            "advanced": { "steps": 8, "mlxQuantize": 8 },
            "modelManifestEntry": { "family": "z-image", "repo": "x" },
            "loras": [{ "path": "a.safetensors", "weight": 0.8 }]
        })));
        assert_eq!(request.fit_mode, "outpaint");
        assert_eq!(request.advanced.get("steps"), Some(&json!(8)));
        assert_eq!(
            request.model_manifest_entry.get("family"),
            Some(&json!("z-image"))
        );
        assert_eq!(request.loras.len(), 1);

        let bogus =
            ImageRequest::from_payload(&payload(json!({ "projectId": "p", "fitMode": "weird" })));
        assert_eq!(bogus.fit_mode, "crop");
    }

    /// sc-24114: `image_to_image` is the declared single-reference face of the ordered-list call,
    /// so it is judged exactly like the edit modes — no references is a 400 — and a strength is
    /// refused on EVERY mode that carries references, because the router claims a non-empty list
    /// mode-independently (a `text_to_image` + `referenceAssetId` request is the same engine call).
    #[test]
    fn ordered_reference_shape_gate_covers_image_to_image_and_every_referenced_mode() {
        let entry = payload(json!({ "limits": { "maxReferenceAssets": 10 } }));
        let check =
            |body: Value| ordered_image_reference_error("qwen_image_2_1", &payload(body), &entry);

        let empty = check(json!({ "mode": "image_to_image" }));
        assert!(
            empty
                .as_deref()
                .is_some_and(|m| m.contains("supplies none")),
            "{empty:?}"
        );
        assert_eq!(
            check(json!({ "mode": "image_to_image", "referenceAssetId": "r" })),
            None
        );
        for mode in ["image_to_image", "text_to_image", "image_generation"] {
            let refused = check(json!({
                "mode": mode, "referenceAssetId": "r", "advanced": { "strength": 0.4 }
            }));
            assert!(
                refused
                    .as_deref()
                    .is_some_and(|m| m.contains("no strength")),
                "{mode}: {refused:?}"
            );
        }
        // A plain text-to-image request is untouched.
        assert_eq!(check(json!({ "mode": "text_to_image" })), None);
        assert_eq!(check(json!({ "advanced": { "strength": 0.4 } })), None);
    }
    #[test]
    fn flux3_requested_tier_accepts_each_package_spelling_and_refuses_conflicts() {
        let advanced = |value: Value| value.as_object().cloned().unwrap();
        for (value, tier) in [
            (json!({}), Flux3Tier::Bf16),
            (
                json!({"quantTier": null, "mlxQuantize": null}),
                Flux3Tier::Bf16,
            ),
            (
                json!({"mlxQuantize": 0, "mlxQuantizeExplicit": true}),
                Flux3Tier::Bf16,
            ),
            (json!({"quantTier": " BF16 "}), Flux3Tier::Bf16),
            (json!({"mlxQuantize": 4}), Flux3Tier::Q4),
            (json!({"mlxQuantize": "8"}), Flux3Tier::Q8),
            (json!({"quantTier": "q8", "mlxQuantize": 8}), Flux3Tier::Q8),
            (json!({"quantTier": "fp8r"}), Flux3Tier::Fp8Rowwise),
            (json!({"quantTier": " FP8R "}), Flux3Tier::Fp8Rowwise),
            (
                json!({"quantTier": "nvfp4", "mlxQuantize": null}),
                Flux3Tier::Nvfp4,
            ),
            (json!({"convRot": false}), Flux3Tier::Bf16),
        ] {
            assert_eq!(
                flux3_requested_tier(&advanced(value.clone())),
                Ok(tier),
                "{value}"
            );
        }
        // An absent tier is the dense package, never the app-wide q8 default.
        assert_ne!(
            flux3_requested_tier(&advanced(json!({}))),
            Ok(Flux3Tier::Q8)
        );
        for value in [
            json!({"mlxQuantize": 6}),
            json!({"mlxQuantize": "x"}),
            json!({"quantTier": "int8-convrot"}),
            json!({"quantTier": 8}),
            json!({"convRot": true}),
            json!({"quantTier": "fp8r", "mlxQuantize": 8}),
            json!({"quantTier": "nvfp4", "mlxQuantize": 4}),
            json!({"quantTier": "q4", "mlxQuantize": 8}),
        ] {
            assert!(
                flux3_requested_tier(&advanced(value.clone())).is_err(),
                "{value}"
            );
        }
    }

    #[test]
    fn flux3_tiers_name_their_lane_marker_and_recipe_bits_by_identity() {
        assert_eq!(Flux3Tier::Fp8Rowwise.key(), "fp8r");
        assert_eq!(Flux3Tier::Fp8Rowwise.recipe_bits(), None);
        assert_eq!(Flux3Tier::Nvfp4.recipe_bits(), None);
        assert_eq!(Flux3Tier::Q4.recipe_bits(), Some(4));
        assert_eq!(Flux3Tier::Q8.recipe_bits(), Some(8));
        assert_eq!(
            Flux3Tier::Fp8Rowwise.required_worker_capability(),
            Some("fp8r")
        );
        assert_eq!(
            Flux3Tier::Nvfp4.required_worker_capability(),
            Some("flux3_nvfp4")
        );
        assert_eq!(Flux3Tier::Q8.required_worker_capability(), None);
        let mlx: Vec<_> = Flux3Tier::ALL
            .into_iter()
            .filter(|t| t.served_by_mlx())
            .collect();
        assert_eq!(mlx, [Flux3Tier::Bf16, Flux3Tier::Q4, Flux3Tier::Q8]);
        assert!(Flux3Tier::ALL.into_iter().all(Flux3Tier::served_by_candle));
        for tier in Flux3Tier::ALL {
            assert_eq!(Flux3Tier::from_key(tier.key()), Some(tier));
        }
    }

    #[test]
    fn flux3_catalog_requires_a_real_row_for_the_requested_package() {
        let advanced = |tier| payload(json!({"quantTier":tier}));
        let dense_only = json!({"downloads":[{"variant":"bf16","default":true}]});
        assert!(flux3_catalog_tier_refusal(
            "flux3_klein_base",
            None,
            &advanced("bf16"),
            &dense_only
        )
        .is_none());
        for tier in ["q4", "q8"] {
            let reason =
                flux3_catalog_tier_refusal("flux3_klein_base", None, &advanced(tier), &dense_only)
                    .unwrap();
            assert!(
                reason.contains(tier) && reason.contains("SHA-256") && !reason.contains("403"),
                "{reason}"
            );
            assert!(reason.contains("No dense fallback"), "{reason}");
            let malformed = json!({"downloads":[{"variant":tier,"localDerivation":{}}]});
            assert!(flux3_catalog_tier_refusal(
                "flux3_klein_base",
                None,
                &advanced(tier),
                &malformed
            )
            .is_some());
            // SYNTHETIC pins test the shared path only, never production base weight evidence.
            let pinned = json!({"downloads":[{"variant":tier,"localDerivation":{
                "fromVariant":"bf16","conversion":"fixture-only","weightsFile":"model.safetensors",
                "weightsBytes":1,"weightsSha256":"a".repeat(64)
            }}]});
            assert!(
                flux3_catalog_tier_refusal("flux3_klein_base", None, &advanced(tier), &pinned)
                    .is_none()
            );
        }
        for tier in ["fp8r", "nvfp4"] {
            assert!(flux3_catalog_tier_refusal(
                "flux3_klein_base",
                None,
                &advanced(tier),
                &dense_only
            )
            .is_some());
            let declared = json!({"downloads":[{"variant":tier}]});
            assert!(flux3_catalog_tier_refusal(
                "flux3_klein_base",
                None,
                &advanced(tier),
                &declared
            )
            .is_none());
        }
        // SW-7183: a top-level variant outranks the advanced carriers, as in admission.
        let dense = payload(json!({"quantTier": "bf16", "mlxQuantize": 0}));
        assert!(
            flux3_catalog_tier_refusal("flux3_klein_base", Some("q4"), &dense, &dense_only)
                .is_some_and(|reason| reason.contains("q4"))
        );
        assert!(
            flux3_catalog_tier_refusal("flux3_klein_base", Some(" "), &dense, &dense_only)
                .is_none()
        );
    }

    #[test]
    fn resolved_w4a8_refusal_matches_the_raw_request_rule() {
        let resolve = |model: &str, fields: Value| {
            let payload = payload(json!({"projectId": "p", "model": model, "advanced": fields}));
            let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
            image_quant_tier_refusal_resolved(model, request.resolved_advanced.as_ref().unwrap())
        };
        assert_eq!(resolve("krea_2_turbo", json!({"quantTier": "w4a8"})), None);
        assert!(resolve(
            "krea_2_turbo",
            json!({"quantTier": "w4a8", "mlxQuantize": 8})
        )
        .unwrap()
        .contains("requantized"));
        assert!(resolve("z_image", json!({"quantTier": "w4a8"}))
            .unwrap()
            .contains("z_image"));
        // A top-level variant clears the bits carrier, so it names the tier cleanly.
        let payload = payload(
            json!({"projectId": "p", "model": "krea_2_turbo", "variant": "w4a8",
            "advanced": {"mlxQuantize": 8}}),
        );
        let request = ImageRequest::from_resolved(&payload, &payload).unwrap();
        assert_eq!(
            image_quant_tier_refusal_resolved(
                "krea_2_turbo",
                request.resolved_advanced.as_ref().unwrap()
            ),
            None
        );
    }

    #[test]
    fn image_quant_tier_refusal_is_flux3_shaped_and_fp8r_is_flux3_only() {
        let advanced = |value: Value| value.as_object().cloned().unwrap();
        assert_eq!(
            image_quant_tier_refusal("z_image", &advanced(json!({}))),
            None
        );
        assert_eq!(
            image_quant_tier_refusal("z_image", &advanced(json!({"quantTier": "nvfp4"}))),
            None
        );
        assert_eq!(
            image_quant_tier_refusal("flux3_klein", &advanced(json!({"quantTier": "fp8r"}))),
            None
        );
        assert_eq!(
            image_quant_tier_refusal("flux3_klein_base", &advanced(json!({"quantTier": "fp8r"}))),
            None
        );
        for model in ["flux2_klein_9b", "krea_2_turbo", "z_image"] {
            let reason = image_quant_tier_refusal(model, &advanced(json!({"quantTier": "fp8r"})))
                .expect("non-FLUX3 fp8r must be refused");
            assert!(reason.contains(model), "{reason}");
        }
        let reason = image_quant_tier_refusal(
            "flux3_klein",
            &advanced(json!({"quantTier": "fp8r", "mlxQuantize": 8})),
        )
        .expect("conflict refused");
        assert!(reason.contains("flux3_klein"), "{reason}");
    }

    #[test]
    fn sw_6946_resolved_low_res_start_spec_admits_plain_img2img_reference_asset_and_rejects_identity_or_ip_adapter(
    ) {
        for model in ["sd3_5_medium", "flux2_klein_9b"] {
            let valid = payload(json!({
                "projectId": "p",
                "model": model,
                "mode": "text_to_image",
                "referenceAssetId": "src_1200x700",
                "width": 1024,
                "height": 768,
                "advanced": {
                    "steps": 10,
                    "strength": 0.4,
                    "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
                }
            }));
            let request = ImageRequest::from_resolved(&valid, &valid).unwrap();
            let spec = request
                .resolved_low_res_start_spec_with_pid(true, 10, false)
                .expect("plain img2img reference_asset_id must resolve")
                .expect("lowResStart active");
            assert_eq!(spec.k, 3, "{model}");
            assert_eq!(spec.scale, Some(0.5), "{model}");

            // Strength 0.4 with 10 steps truncates executed_steps M to 6; k=6 must be refused:
            let k_too_large = payload(json!({
                "projectId": "p",
                "model": model,
                "mode": "text_to_image",
                "referenceAssetId": "src_1200x700",
                "width": 1024,
                "height": 768,
                "advanced": {
                    "steps": 10,
                    "strength": 0.4,
                    "lowResStart": { "version": 1, "k": 6, "scale": 0.5 }
                }
            }));
            let err = ImageRequest::from_resolved(&k_too_large, &k_too_large)
                .unwrap()
                .resolved_low_res_start_spec_with_pid(true, 10, false)
                .expect_err("k >= executed_steps after reference_asset_id strength truncation must be refused");
            assert!(
                err.contains("executed_steps=6"),
                "{model}: unexpected error {err}"
            );

            // Combined source_asset_id + reference_asset_id must be refused:
            let dual_source = payload(json!({
                "projectId": "p",
                "model": model,
                "mode": "text_to_image",
                "sourceAssetId": "src_1",
                "referenceAssetId": "ref_1",
                "width": 1024,
                "height": 768,
                "advanced": {
                    "steps": 10,
                    "strength": 0.4,
                    "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
                }
            }));
            let err = ImageRequest::from_resolved(&dual_source, &dual_source)
                .unwrap()
                .resolved_low_res_start_spec_with_pid(true, 10, false)
                .expect_err("combined source_asset_id + reference_asset_id must be refused");
            assert!(
                err.contains("Low Res Start cannot be combined with pass-0"),
                "{model}: unexpected error {err}"
            );

            // Positive referenceStrength activates identity conditioning and must be refused:
            let identity_init = payload(json!({
                "projectId": "p",
                "model": model,
                "mode": "text_to_image",
                "referenceAssetId": "ref_1",
                "width": 1024,
                "height": 768,
                "advanced": {
                    "steps": 10,
                    "referenceStrength": 0.6,
                    "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
                }
            }));
            let err = ImageRequest::from_resolved(&identity_init, &identity_init)
                .unwrap()
                .resolved_low_res_start_spec_with_pid(true, 10, false)
                .expect_err("positive referenceStrength must be refused");
            assert!(
                err.contains("Low Res Start cannot be combined with pass-0"),
                "{model}: unexpected error {err}"
            );
        }

        for forbidden_model in ["flux_dev", "flux2_dev", "kolors", "sdxl"] {
            let payload = payload(json!({
                "projectId": "p",
                "model": forbidden_model,
                "mode": "text_to_image",
                "referenceAssetId": "ref_1",
                "width": 1024,
                "height": 1024,
                "advanced": {
                    "steps": 10,
                    "lowResStart": { "version": 1, "k": 3, "scale": 0.5 }
                }
            }));
            let err = ImageRequest::from_resolved(&payload, &payload)
                .unwrap()
                .resolved_low_res_start_spec_with_pid(true, 10, false)
                .expect_err("flux_dev and kolors must refuse reference_asset_id with lowResStart");
            assert!(
                err.contains("Low Res Start cannot be combined with pass-0"),
                "{forbidden_model}: unexpected error {err}"
            );
        }
    }
}

pub use sceneworks_options::image_request::{image_count_error, unsigned_or};

pub fn validate_image_request_payload(
    payload: &JsonObject,
    entry: &JsonObject,
) -> Result<(), String> {
    sceneworks_options::image_request::validate_image_request_payload(payload, entry)?;
    if payload.get("model").and_then(Value::as_str) == Some(ideogram46::ID) {
        use gen_core_family::ideogram_4_6::caption::{verify_prompts, CaptionIssuePolicy};
        let prompt = payload.get("prompt").and_then(Value::as_str).unwrap_or("");
        verify_prompts(&[prompt], CaptionIssuePolicy::Reject).map_err(|err| err.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod request_validation_tests {
    use super::*;
    use serde_json::json;
    fn check(value: Value, entry: Value) -> Result<(), String> {
        validate_image_request_payload(value.as_object().unwrap(), entry.as_object().unwrap())
    }
    #[test]
    fn rejects_bad_counts_dimensions_and_upscale_without_clamping() {
        for value in [
            json!({"count":0}),
            json!({"count":9}),
            json!({"count":"2"}),
            json!({"width":0}),
            json!({"width":4097}),
            json!({"height":-1}),
            json!({"width":1.5}),
            json!({"upscale":{"enabled":true,"factor":3}}),
        ] {
            assert!(check(value, json!({})).is_err());
        }
        assert!(check(
            json!({"width":1024,"height":768,"count":8,"upscale":{"enabled":true,"factor":4}}),
            json!({})
        )
        .is_ok());
    }
    #[test]
    fn declared_small_geometry_is_preserved_and_enforced() {
        let entry = json!({"limits":{"minDimension":16,"maxDimension":2048,"requiresDimensionsMultipleOf":16}});
        let payload = json!({"width":16,"height":32,"count":1,"modelManifestEntry":entry});
        assert!(check(payload.clone(), entry.clone()).is_ok());
        let parsed = ImageRequest::from_payload(payload.as_object().unwrap());
        assert_eq!((parsed.width, parsed.height), (16, 32));
        assert!(check(json!({"width":17,"height":32}), entry.clone()).is_err());
        assert!(check(json!({"width":16,"height":32}), json!({})).is_err());
        assert!(check(json!({"width":2049,"height":32}), entry).is_err());
    }
    /// SW-7100 (E25): the shipped MiniMax-H3-Image entry admits its 6272 px preset and its 9408 px
    /// ~36 MP row up to the declared 9408 edge; the same sizes stay refused for a model that
    /// declares no `maxDimension` (the 4096 blanket).
    #[test]
    fn minimax_h3_image_declared_edge_is_its_own() {
        let manifest =
            crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").expect("embedded");
        let entry = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == "minimax_h3_image")
            .expect("shipped entry")
            .clone();
        let preset = json!({"model":"minimax_h3_image","width":6272,"height":2688,"count":1});
        assert!(check(preset.clone(), entry.clone()).is_ok());
        // Above the native 16 MP table and up to the declared 24 MP area ceiling (`maxPixels`).
        let above_16mp = json!({"model":"minimax_h3_image","width":7648,"height":3264,"count":1});
        assert!(check(above_16mp, entry.clone()).is_ok());
        // The 9408 edge still admits a long, thin size inside the area ceiling...
        assert!(check(json!({"width":9408,"height":1024}), entry.clone()).is_ok());
        assert!(check(json!({"width":9409,"height":1024}), entry.clone()).is_err());
        // ...but the former ~36 MP presets are refused by area, not shrunk.
        assert!(check(json!({"width":9408,"height":4032}), entry.clone()).is_err());
        assert!(check(json!({"width":6144,"height":6144}), entry.clone()).is_err());
        assert!(check(json!({"width":6272,"height":2688}), json!({})).is_err());
        assert_eq!(
            default_resolution(entry.as_object().unwrap()),
            Some((2048, 2048))
        );
    }
    #[test]
    fn flux3_reference_floor_and_omitted_sides_keep_provider_contract() {
        assert!(check(
            json!({"model":"flux3_klein","referenceAssetId":"a","width":16}),
            json!({"limits":{"minDimension":64}})
        )
        .is_ok());
        assert!(check(
            json!({"model":"flux3_klein","referenceAssetId":"a","width":17}),
            json!({})
        )
        .is_err());
    }

    #[test]
    fn step_cache_opt_in_resolves_only_when_explicitly_requested_on_supported_image_models() {
        let empty = JsonObject::new();
        let default_payload = json!({
            "projectId": "p",
            "model": "flux2_dev",
            "mode": "text_to_image",
            "prompt": "a lighthouse at dusk"
        });
        let default_resolved = crate::request_validation::resolve(
            "image",
            default_payload.as_object().unwrap(),
            &empty,
        )
        .expect("default resolves");
        let default_req =
            ImageRequest::from_resolved(default_payload.as_object().unwrap(), &default_resolved)
                .expect("default binds");
        assert!(default_req.step_cache().is_none());
        assert_eq!(default_req.resolved_step_cache().unwrap(), None);

        let opt_in_payload = json!({
            "projectId": "p",
            "model": "flux2_dev",
            "mode": "text_to_image",
            "prompt": "a lighthouse at dusk",
            "advanced": {
                "step_cache": {
                    "strategy": "tea_cache",
                    "threshold": 0.15,
                    "first_steps_to_keep": 2,
                    "last_steps_to_keep": 1,
                    "max_consecutive_skips": 3
                }
            }
        });
        let opt_in_resolved = crate::request_validation::resolve(
            "image",
            opt_in_payload.as_object().unwrap(),
            &empty,
        )
        .expect("opt-in resolves");
        let opt_in_req =
            ImageRequest::from_resolved(opt_in_payload.as_object().unwrap(), &opt_in_resolved)
                .expect("opt-in binds");
        assert_eq!(
            opt_in_req.resolved_step_cache().unwrap(),
            Some(gen_core::StepCacheConfig {
                threshold: 0.15,
                strategy: gen_core::StepCacheStrategy::TeaCache,
                first_steps_to_keep: 2,
                last_steps_to_keep: 1,
                max_consecutive_skips: 3,
            })
        );

        let distilled_payload = json!({
            "projectId": "p",
            "model": "qwen_image_2_1_turbo",
            "mode": "text_to_image",
            "prompt": "a lighthouse at dusk",
            "advanced": {
                "stepCache": { "strategy": "first_block_cache", "threshold": 0.12 }
            }
        });
        assert!(
            crate::request_validation::resolve_request(
                "image",
                distilled_payload.as_object().unwrap(),
                &empty
            )
            .is_err(),
            "distilled turbo image route must reject stepCache"
        );
    }
}
