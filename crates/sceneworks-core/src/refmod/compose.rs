//! RefMod **composition** (SW-6059): the typed half of a video or H3-Image request's per-RefMod
//! options and request-level composition, every resolution SceneWorks shows or checks, curve
//! previews, portable curve presets and prompt hints.
//!
//! SceneWorks owns none of the composition math. Every rule here is a call into the pinned engine
//! contract (`gen_core::refmod`):
//!
//! * the wire types are the engine's own serde types — [`RefModEntryOptions`] (nested under each
//!   `refModIds[i].options`) and [`RefModComposition`] (`refModComposition`) — so a field the
//!   engine does not know is refused (`deny_unknown_fields`) instead of silently dropped;
//! * [`resolve_ref_mods`] runs the engine resolver ([`gen_core::refmod::resolve_composition`]) —
//!   the same function both engines pack from and admission prices — so the API's submission
//!   check, the preview endpoint and the worker cannot disagree with the render;
//! * curve previews ([`gen_core::refmod::preview_frame_curve`] / [`gen_core::refmod::preview_step_curve`]), presets
//!   ([`import_curve_preset`], [`export_curve_preset_png`]) and prompt hints
//!   ([`gen_core::refmod::prompt_hint`]) are the engine's functions over SceneWorks' data;
//! * the native reference tokens a preview adds to the total come from the engine's own H3 layout
//!   pricer ([`native_condition_tokens`]).
//!
//! The worker keeps no composition state: each job parses its own payload into these types and
//! hands them to the engine unchanged ([`request_entry_options`], [`request_composition`]).

use super::RefModSelection;
use gen_core::refmod as engine;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use gen_core::refmod::{
    RefModAxis, RefModAxisMembership, RefModAxisSide, RefModComposition, RefModCurveDirection,
    RefModCurveEnvelope, RefModCurvePoint, RefModCurveShape, RefModEntryOptions, RefModFrameCurve,
    LEGACY_CURVE_NAMES, REFMOD_MAX_AXES, REFMOD_MAX_COPIES, REFMOD_MAX_CURVE_POINTS,
    REFMOD_MAX_ENTRIES_PER_REQUEST, REFMOD_MAX_SCRAMBLE_SEED, RETENTION_PRESETS,
};

type JsonObject = Map<String, Value>;

/// Samples in a step-curve preview: enough to draw every shape (stair, elastic) without aliasing.
pub const STEP_CURVE_PREVIEW_SAMPLES: usize = 33;

/// The most expanded RefMod tokens (every block's tokens, copies included — the engine
/// resolution's `total_tokens`) one MiniMax-H3 request may pack (SW-6062, E7): the engine's own
/// `gen_core::refmod::REFMOD_MAX_EXPANDED_TOKENS` (429 408 — `MAX_VIDEO_REFERENCES` 3 clips x 142
/// latent frames of the 481-frame maximum x 1 008 tokens per full 768 x 1344 frame; RefMods ride
/// the same condition rows as native reference clips). The engine's `resolve_composition` refuses
/// above it (`RefModComposeError::TooManyTokens`), which [`resolve_ref_mods`] reports with
/// [`ref_mod_token_ceiling_error`], so submission, replay and the preview speak one message.
pub fn ref_mod_token_ceiling() -> usize {
    engine::REFMOD_MAX_EXPANDED_TOKENS
}

/// The actionable refusal for a request whose RefMods expand to more than
/// [`ref_mod_token_ceiling`] tokens, naming the total and the limit; `None` to admit.
pub fn ref_mod_token_ceiling_error(total_tokens: usize) -> Option<String> {
    let limit = ref_mod_token_ceiling();
    (total_tokens > limit).then(|| {
        format!(
            "These RefMods expand to {total_tokens} tokens (copies included); the limit is \
             {limit} tokens for one MiniMax-H3 request. Lower copies, remove a RefMod, or use \
             RefMods created with a smaller maxTokens."
        )
    })
}

/// The per-RefMod options of selection `index`, parsed into the engine type. Absent is the
/// identity row (one copy, no axis, a flat frame curve).
pub fn entry_options(
    index: usize,
    selection: &RefModSelection,
) -> Result<RefModEntryOptions, String> {
    match &selection.options {
        None => Ok(RefModEntryOptions::default()),
        Some(options) => serde_json::from_value(Value::Object(options.clone()))
            .map_err(|error| format!("refModIds[{index}].options: {error}")),
    }
}

/// Every selection's options, in request order.
pub fn request_entry_options(
    selections: &[RefModSelection],
) -> Result<Vec<RefModEntryOptions>, String> {
    selections
        .iter()
        .enumerate()
        .map(|(index, selection)| entry_options(index, selection))
        .collect()
}

/// The authored `refModComposition` parsed into the engine type and structurally validated
/// (retention range, unique axes in `-1..=1`, scramble seed range, step-curve value), or `None`
/// when the request carries none. Legacy retention preset names and the `-1` scramble seed are
/// accepted on read, exactly as the engine reads them.
pub fn request_composition(
    composition: Option<&JsonObject>,
) -> Result<Option<RefModComposition>, String> {
    let Some(composition) = composition else {
        return Ok(None);
    };
    let parsed: RefModComposition = serde_json::from_value(Value::Object(composition.clone()))
        .map_err(|error| format!("refModComposition: {error}"))?;
    parsed
        .validate()
        .map_err(|error| format!("refModComposition: {error}"))?;
    Ok(Some(parsed))
}

/// [`request_composition`] for a raw payload's `refModComposition` (absent or `null` → `None`).
pub fn payload_composition(payload: &JsonObject) -> Result<Option<RefModComposition>, String> {
    match payload.get(super::REF_MOD_COMPOSITION_FIELD) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(composition)) => request_composition(Some(composition)),
        Some(_) => Err(
            "refModComposition must be an object { retention?, axes?, scrambleSeed?, stepCurve? }"
                .to_owned(),
        ),
    }
}

/// One stack entry's latent geometry `[T, H, W]` — all the resolver needs (no latent values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefModGeometry {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

impl From<&super::RefModArtifactFacts> for RefModGeometry {
    fn from(facts: &super::RefModArtifactFacts) -> Self {
        Self {
            frames: facts.latent_t as usize,
            height: facts.latent_h as usize,
            width: facts.latent_w as usize,
        }
    }
}

impl RefModGeometry {
    /// The geometry a catalog entry records (`latent: { t, h, w }`), when it records one.
    pub fn from_catalog_entry(entry: &Value) -> Option<Self> {
        let latent = entry.get("latent")?;
        let axis = |key: &str| {
            latent
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
        };
        Some(Self {
            frames: axis("t")?,
            height: axis("h")?,
            width: axis("w")?,
        })
    }
}

/// A request's RefMods resolved by the engine: the typed per-RefMod options, the typed
/// request-level composition and the engine's resolution (blocks in packed order, expanded token
/// total).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedRefMods {
    pub options: Vec<RefModEntryOptions>,
    pub composition: Option<RefModComposition>,
    pub resolution: engine::RefModResolution,
}

/// The engine's stack over `selections`, with `geometries` and `options` indexed like it.
pub(super) fn stack_entries<'a>(
    selections: &[RefModSelection],
    geometries: &[RefModGeometry],
    options: &'a [RefModEntryOptions],
) -> Vec<engine::RefModStackEntry<'a>> {
    selections
        .iter()
        .zip(geometries)
        .zip(options)
        .map(
            |((selection, geometry), options)| engine::RefModStackEntry {
                frames: geometry.frames,
                height: geometry.height,
                width: geometry.width,
                strength: selection.strength as f32,
                options,
            },
        )
        .collect()
}

/// Parse every selection's options and the request composition, then run the engine resolver over
/// `geometries` (indexed like `selections`). Every typed refusal — copies outside `1..=10`, an
/// axis the composition does not define, a per-frame curve whose length is not the RefMod's `T`,
/// more than 16 stacked rows, an out-of-range strength — is the engine's own message.
pub fn resolve_ref_mods(
    selections: &[RefModSelection],
    geometries: &[RefModGeometry],
    composition: Option<&JsonObject>,
) -> Result<ResolvedRefMods, String> {
    if selections.len() != geometries.len() {
        return Err(format!(
            "refmod composition: {} RefMods but {} geometries",
            selections.len(),
            geometries.len()
        ));
    }
    let options = request_entry_options(selections)?;
    let composition = request_composition(composition)?;
    let entries = stack_entries(selections, geometries, &options);
    let resolution = engine::resolve_composition(
        &entries,
        composition
            .as_ref()
            .unwrap_or(&RefModComposition::default()),
    )
    .map_err(|error| match error {
        engine::RefModComposeError::TooManyTokens { total, .. } => {
            ref_mod_token_ceiling_error(total).unwrap_or_else(|| error.to_string())
        }
        other => other.to_string(),
    })?;
    Ok(ResolvedRefMods {
        options,
        composition,
        resolution,
    })
}

/// What a RefMod's catalog entry contributes to a preview beyond its geometry: its display name
/// and the concept type / description upstream's prompt hint is built from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefModHintSource {
    pub name: String,
    pub concept_type: String,
    pub description: String,
}

impl RefModHintSource {
    /// Read from a catalog entry (`name`, `conceptType`, `description`).
    pub fn from_catalog_entry(entry: &Value) -> Self {
        let text = |key: &str| {
            entry
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        Self {
            name: text("name"),
            concept_type: text("conceptType"),
            description: text("description"),
        }
    }
}

/// How one previewed block mixes its stored latent toward the blur.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum RefModPreviewMix {
    /// One strength for the whole latent.
    Uniform { strength: f32 },
    /// One strength per latent frame (a video RefMod under a non-flat frame curve).
    PerFrame { strengths: Vec<f32> },
}

/// One block the render will pack, in packed order.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModPreviewBlock {
    /// Index of the `refModIds` entry this block comes from.
    pub entry: usize,
    pub ref_mod_id: String,
    /// Which copy of that entry (`0..copies`).
    pub copy: u32,
    /// `clamp(row strength · axis magnitude · retention)`.
    pub strength: f32,
    pub mix: RefModPreviewMix,
    pub tokens: usize,
}

/// A RefMod's reference-frame curve sampled over its own latent frames.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModFrameCurvePreview {
    pub entry: usize,
    pub ref_mod_id: String,
    /// The RefMod's latent frames `T`.
    pub frames: usize,
    /// Whether the curve weights anything: an image RefMod (`T = 1`) ignores its frame curve.
    pub applies: bool,
    pub points: Vec<RefModCurvePoint>,
}

/// One RefMod row the prompt hint describes.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModPromptHintRow {
    pub entry: usize,
    pub ref_mod_id: String,
    pub name: String,
    pub concept_type: String,
    pub description: String,
}

/// The reference slots an H3-Image draft packs (SW-7368), resolved by the engine.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModImageSlotsPreview {
    /// Native reference images and RefMod latent frames together.
    pub total: usize,
    /// The most slots one image can pack.
    pub cap: usize,
    /// The slots native reference images take, one each.
    pub native: usize,
    /// The slots each `refModIds` entry takes; zero when it contributes nothing.
    pub per_ref_mod: Vec<usize>,
    /// The mix the denoising-step curve gives every slot, native images included, at each denoising
    /// step: `1` the unchanged reference, `0` its blur. Absent without an effective curve.
    pub step_mixes: Option<Vec<f32>>,
}

/// Everything a studio shows for a draft composition, resolved by the engine.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModCompositionPreview {
    /// The effective per-RefMod options, in request order (defaults filled in).
    pub options: Vec<RefModEntryOptions>,
    /// The effective request-level composition (preset names resolved to numbers, `-1` scramble
    /// seed read as off); the identity composition when the request carries none.
    pub composition: RefModComposition,
    /// Blocks in packed order — after axes, copies and scrambling, zero contribution removed.
    pub blocks: Vec<RefModPreviewBlock>,
    /// `refModIds` entries that contribute a row, each once.
    pub active_entries: Vec<usize>,
    /// Entries before scrambling (rows × copies).
    pub expanded_entries: usize,
    pub scrambled: bool,
    /// Σ RefMod block tokens (copies included) — what admission charges for RefMods.
    pub ref_mod_tokens: usize,
    /// Tokens the request's native reference images and clips pack (engine H3 layout pricer), or
    /// `None` when their geometry is not known yet.
    pub native_condition_tokens: Option<u64>,
    /// `refModTokens + nativeConditionTokens` (RefMods alone while the native part is unknown).
    pub total_tokens: u64,
    pub frame_curves: Vec<RefModFrameCurvePreview>,
    /// The denoising-step curve sampled over denoise progress, when the composition sets one.
    pub step_curve: Option<Vec<RefModCurvePoint>>,
    /// Upstream's prompt hint over the active rows. Never applied to the prompt by SceneWorks or
    /// the engine: the studio shows it and appends it only on an explicit user action.
    pub prompt_hint: String,
    pub prompt_hint_rows: Vec<RefModPromptHintRow>,
    /// An H3-Image draft's reference slots; absent for video.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_slots: Option<RefModImageSlotsPreview>,
}

/// Resolve a draft composition into a [`RefModCompositionPreview`]. `sources` is indexed like
/// `selections`; `native_condition_tokens` comes from [`native_condition_tokens`] when the caller
/// knows the request's reference geometry.
pub fn preview_composition(
    selections: &[RefModSelection],
    geometries: &[RefModGeometry],
    sources: &[RefModHintSource],
    composition: Option<&JsonObject>,
    native_condition_tokens: Option<u64>,
) -> Result<RefModCompositionPreview, String> {
    let resolved = resolve_ref_mods(selections, geometries, composition)?;
    preview_resolved(
        selections,
        geometries,
        sources,
        resolved,
        native_condition_tokens,
        None,
    )
}

/// [`preview_composition`] over an already resolved draft. `image` is an H3-Image draft's slots:
/// what takes none (a frame curve that is zero everywhere) is left out, as the engine leaves it out.
pub(super) fn preview_resolved(
    selections: &[RefModSelection],
    geometries: &[RefModGeometry],
    sources: &[RefModHintSource],
    mut resolved: ResolvedRefMods,
    native_condition_tokens: Option<u64>,
    image: Option<(&super::image_slots::H3ImageSlots, RefModImageSlotsPreview)>,
) -> Result<RefModCompositionPreview, String> {
    let mut ref_mod_tokens = resolved.resolution.total_tokens;
    if let Some((slots, _)) = &image {
        let packs = |entry: usize| slots.refmods().iter().any(|slot| slot.refmod == entry);
        resolved
            .resolution
            .blocks
            .retain(|block| packs(block.entry));
        resolved
            .resolution
            .active_entries
            .retain(|&entry| packs(entry));
        ref_mod_tokens = slots.refmod_tokens();
    }
    let id = |entry: usize| {
        selections
            .get(entry)
            .map(|selection| selection.id.clone())
            .unwrap_or_default()
    };
    let blocks = resolved
        .resolution
        .blocks
        .iter()
        .map(|block| RefModPreviewBlock {
            entry: block.entry,
            ref_mod_id: id(block.entry),
            copy: block.copy,
            strength: block.strength,
            mix: match &block.mix {
                engine::RefModBlockMix::Uniform(strength) => RefModPreviewMix::Uniform {
                    strength: *strength,
                },
                engine::RefModBlockMix::PerFrame(strengths) => RefModPreviewMix::PerFrame {
                    strengths: strengths.clone(),
                },
            },
            tokens: block.tokens,
        })
        .collect();
    let mut frame_curves = Vec::new();
    for (entry, (options, geometry)) in resolved.options.iter().zip(geometries).enumerate() {
        if let Some(curve) = &options.frame_curve {
            frame_curves.push(RefModFrameCurvePreview {
                entry,
                ref_mod_id: id(entry),
                frames: geometry.frames,
                applies: geometry.frames > 1,
                points: engine::preview_frame_curve(curve, geometry.frames)
                    .map_err(|error| error.to_string())?,
            });
        }
    }
    let composition = resolved.composition.clone().unwrap_or_default();
    let step_curve = composition
        .step_curve
        .as_ref()
        // With no slot to re-mix the curve does nothing: the request is text-to-image.
        .filter(|_| image.as_ref().is_none_or(|(slots, _)| !slots.is_empty()))
        .map(|curve| engine::preview_step_curve(curve, STEP_CURVE_PREVIEW_SAMPLES))
        .transpose()
        .map_err(|error| error.to_string())?;
    let empty = RefModHintSource::default();
    let source = |entry: usize| sources.get(entry).unwrap_or(&empty);
    let prompt_hint =
        engine::prompt_hint(resolved.resolution.active_entries.iter().map(|&entry| {
            (
                source(entry).concept_type.as_str(),
                source(entry).description.as_str(),
            )
        }));
    let prompt_hint_rows = resolved
        .resolution
        .active_entries
        .iter()
        .filter(|&&entry| !source(entry).description.is_empty())
        .map(|&entry| RefModPromptHintRow {
            entry,
            ref_mod_id: id(entry),
            name: source(entry).name.clone(),
            concept_type: source(entry).concept_type.clone(),
            description: source(entry).description.clone(),
        })
        .collect();
    Ok(RefModCompositionPreview {
        options: resolved.options,
        composition,
        blocks,
        active_entries: resolved.resolution.active_entries,
        expanded_entries: resolved.resolution.expanded_entries,
        scrambled: resolved.resolution.scrambled,
        ref_mod_tokens,
        native_condition_tokens,
        total_tokens: (ref_mod_tokens as u64).saturating_add(native_condition_tokens.unwrap_or(0)),
        frame_curves,
        step_curve,
        prompt_hint,
        prompt_hint_rows,
        image_slots: image.map(|(_, preview)| preview),
    })
}

/// A packed condition other than a RefMod, by the geometry its token count depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeCondition {
    /// A native reference still, `width x height`.
    Image { width: u32, height: u32 },
    /// A native reference clip whose frames are `width x height`.
    Clip { width: u32, height: u32 },
    /// A first/last keyframe (packed on the target canvas whatever its own size).
    Keyframe,
    /// A continuation guide clip of `frames` source frames (packed on the target canvas).
    GuideClip { frames: u32 },
}

/// The render geometry native references are priced against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferenceCanvas {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub reference_image_short_edge: Option<u32>,
    pub reference_image_resize_mode: Option<gen_core::ReferenceImageResizeMode>,
}

impl ReferenceCanvas {
    /// The canvas a draft video payload renders at — its width and height, the H3 frame count its
    /// duration and fps resolve to, and `advanced.referenceImageShortEdge` /
    /// `advanced.referenceImageResizeMode` (refused, as at submission, when malformed). `Ok(None)`
    /// while the draft has no canvas yet.
    pub fn from_payload(payload: &JsonObject) -> Result<Option<Self>, String> {
        // The shared resolved-options binding, exactly as execution reads these controls.
        let request = crate::video_request::VideoRequest::from_resolved(payload, payload)
            .map_err(|error| error.to_string())?;
        if request.width == 0 || request.height == 0 {
            return Ok(None);
        }
        let options = request.options();
        let reference_image_short_edge = options.requested_reference_image_short_edge()?;
        let reference_image_resize_mode = Some(match options.reference_image_resize_mode()? {
            crate::video_request::ReferenceImageResizeMode::Match => {
                gen_core::ReferenceImageResizeMode::Match
            }
            crate::video_request::ReferenceImageResizeMode::Max => {
                gen_core::ReferenceImageResizeMode::Max
            }
            crate::video_request::ReferenceImageResizeMode::Diffusers => {
                gen_core::ReferenceImageResizeMode::Diffusers
            }
        });
        Ok(Some(Self {
            width: request.width,
            height: request.height,
            frames: request.frame_count(),
            reference_image_short_edge,
            reference_image_resize_mode,
        }))
    }
}

/// The DiT tokens each native visual reference packs, priced by the engine's own H3 layout
/// envelope (`gen_core_h3::veda::workspace::h3_visual_grids`) — the function admission prices the
/// render with. Only geometry is read, so the stand-in media carry no pixels.
pub fn native_condition_tokens(
    canvas: ReferenceCanvas,
    references: &[NativeCondition],
) -> Result<Vec<u64>, String> {
    if references.is_empty() {
        return Ok(Vec::new());
    }
    let stand_in = |width: u32, height: u32| gen_core::Image {
        width,
        height,
        pixels: Vec::new(),
    };
    let conditioning: Vec<gen_core::Conditioning> = references
        .iter()
        .map(|reference| match *reference {
            NativeCondition::Image { width, height } => gen_core::Conditioning::Reference {
                image: stand_in(width, height),
                strength: None,
            },
            NativeCondition::Clip { width, height } => gen_core::Conditioning::ReferenceVideo {
                frames: vec![stand_in(width, height)],
                fps: 24.0,
                audio: None,
            },
            NativeCondition::Keyframe => gen_core::Conditioning::Keyframe {
                image: stand_in(canvas.width, canvas.height),
                frame_idx: 0,
                strength: 1.0,
            },
            // The layout reads only how many frames the guide carries.
            NativeCondition::GuideClip { frames } => gen_core::Conditioning::GuideClip {
                frames: (0..frames)
                    .map(|_| stand_in(canvas.width, canvas.height))
                    .collect(),
                audio: None,
                frame_idx: 0,
                trim_overlap: true,
            },
        })
        .collect();
    let (_, grids) =
        gen_core_h3::veda::workspace::h3_visual_grids(gen_core::veda::workspace::Request {
            veda: None,
            width: canvas.width,
            height: canvas.height,
            frames: canvas.frames,
            count: 1,
            prompt: "",
            conditioning: &conditioning,
            reference_image_short_edge: canvas.reference_image_short_edge,
            reference_image_resize_mode: canvas.reference_image_resize_mode,
            refmods: None,
            checkpoint: None,
            trailing_scene: false,
            nag_negative_prompt: None,
        })
        .map_err(|error| error.to_string())?;
    Ok(grids
        .iter()
        .map(|grid| grid.iter().product::<u64>())
        .collect())
}

/// Where an imported curve preset came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CurvePresetSource {
    /// A PNG graph carrying the `graph` text chunk (upstream's current format).
    Png,
    /// A `.json` preset file (upstream's legacy file format).
    Json,
    /// A pre-split single-name curve (`flat`, `fade_in`, `fade_out`, `bump`, `dip`).
    LegacyName,
}

/// Import a curve preset from file bytes — a PNG graph or a JSON preset, detected by content.
pub fn import_curve_preset(
    bytes: &[u8],
) -> Result<(RefModCurveEnvelope, CurvePresetSource), String> {
    let source = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        png_chunk_count_within(bytes, MAX_CURVE_PRESET_PNG_CHUNKS)?;
        CurvePresetSource::Png
    } else {
        CurvePresetSource::Json
    };
    engine::import_graph_preset(bytes)
        .map(|curve| (curve, source))
        .map_err(|error| error.to_string())
}

/// The most chunks a curve-preset PNG may carry. A rendered graph has a handful; the engine's
/// reader gathers every chunk before it looks for `graph`, so a file of millions of empty chunks
/// is refused here first, by walking the length fields alone (nothing is collected).
pub const MAX_CURVE_PRESET_PNG_CHUNKS: usize = 4096;

fn png_chunk_count_within(bytes: &[u8], max: usize) -> Result<(), String> {
    let mut at = 8usize;
    let mut count = 0usize;
    while at + 12 <= bytes.len() {
        count += 1;
        if count > max {
            return Err(format!(
                "refmod preset: the PNG has more than {max} chunks; a curve graph has a handful"
            ));
        }
        let len = u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let kind = &bytes[at + 4..at + 8];
        at = match at.checked_add(12).and_then(|n| n.checked_add(len as usize)) {
            Some(next) => next,
            None => break,
        };
        if kind == b"IEND" {
            break;
        }
    }
    Ok(())
}

/// Import a legacy single-name curve.
pub fn import_legacy_curve(name: &str) -> Result<RefModCurveEnvelope, String> {
    engine::import_legacy_curve_name(name).map_err(|error| error.to_string())
}

/// The preset JSON exactly as upstream writes it.
pub fn export_curve_preset_json(curve: &RefModCurveEnvelope) -> Result<String, String> {
    curve
        .validate("curve preset")
        .map_err(|error| error.to_string())?;
    Ok(engine::export_graph_preset_json(curve))
}

/// Graph image size for an exported preset.
const GRAPH_WIDTH: u32 = 512;
const GRAPH_HEIGHT: u32 = 256;
const GRAPH_MARGIN: u32 = 16;

/// The curve rendered as a graph PNG with the preset embedded in its `graph` text chunk —
/// upstream's current preset format, where sharing the picture shares the curve. The graph plots
/// the envelope over progress `0..=1` ([`RefModCurveEnvelope::value_at`]).
pub fn export_curve_preset_png(curve: &RefModCurveEnvelope) -> Result<Vec<u8>, String> {
    curve
        .validate("curve preset")
        .map_err(|error| error.to_string())?;
    let mut image = image::RgbImage::from_pixel(GRAPH_WIDTH, GRAPH_HEIGHT, image::Rgb([255; 3]));
    let plot_w = GRAPH_WIDTH - 2 * GRAPH_MARGIN;
    let plot_h = GRAPH_HEIGHT - 2 * GRAPH_MARGIN;
    let to_pixel = |x: f64, y: f64| -> (i64, i64) {
        (
            i64::from(GRAPH_MARGIN) + (x * f64::from(plot_w)).round() as i64,
            i64::from(GRAPH_MARGIN)
                + ((1.0 - y.clamp(0.0, 1.0)) * f64::from(plot_h)).round() as i64,
        )
    };
    let axis = image::Rgb([160, 160, 160]);
    draw_line(&mut image, to_pixel(0.0, 0.0), to_pixel(1.0, 0.0), axis);
    draw_line(&mut image, to_pixel(0.0, 0.0), to_pixel(0.0, 1.0), axis);
    let ink = image::Rgb([32, 96, 200]);
    let steps = plot_w as usize;
    let mut previous = to_pixel(0.0, f64::from(curve.value_at(0.0)));
    for step in 1..=steps {
        let x = step as f64 / steps as f64;
        let next = to_pixel(x, f64::from(curve.value_at(x)));
        draw_line(&mut image, previous, next, ink);
        previous = next;
    }
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|error| format!("refmod preset: could not encode the graph: {error}"))?;
    engine::export_graph_preset_png(&png, curve).map_err(|error| error.to_string())
}

fn draw_line(image: &mut image::RgbImage, from: (i64, i64), to: (i64, i64), color: image::Rgb<u8>) {
    let (mut x, mut y) = from;
    let (dx, dy) = ((to.0 - x).abs(), -(to.1 - y).abs());
    let (sx, sy) = (if x < to.0 { 1 } else { -1 }, if y < to.1 { 1 } else { -1 });
    let mut error = dx + dy;
    loop {
        if let (Ok(px), Ok(py)) = (u32::try_from(x), u32::try_from(y)) {
            if px < image.width() && py < image.height() {
                image.put_pixel(px, py, color);
            }
        }
        if (x, y) == to {
            break;
        }
        let doubled = 2 * error;
        if doubled >= dy {
            error += dy;
            x += sx;
        }
        if doubled <= dx {
            error += dx;
            y += sy;
        }
    }
}

#[cfg(test)]
#[path = "compose_tests.rs"]
mod tests;
