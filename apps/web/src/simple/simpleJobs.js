import { buildImageJobRequest } from "../imageJobRequest.js";
import { isMossEdit } from "../mossImage.js";
import { composeStyledPrompt } from "../styleComposer.js";
import { serializeLora } from "../presetUtils.js";
import { styleTextForId } from "../data/styleCatalog.js";
import { defaultTierSelection, installedTiers, suggestTier } from "../quantTier.js";
import { readLastTier } from "../lastTierStore.js";
import { readDefaultGenerationQuality } from "../generationQuality.js";

// Job-request builders for the Simple UI (design handoff "Simple UI for creative studios").
//
// The Simple studios expose a REDUCED control surface, not a different generation
// contract: a run submitted from Simple must be the same job the full workspace would
// submit with those same visible settings, defaulted everywhere else. So the image
// path delegates to the SAME pure `buildImageJobRequest` the advanced Image Studio (and
// its batch run) uses — this module only supplies the neutral defaults for the knobs
// Simple doesn't show. That way an advanced knob added later can't silently change
// meaning here: it either keeps its omit-when-default rule (and Simple is unaffected)
// or the shared builder's tests catch the drift.
//
// Video/audio have no extracted builder upstream (their payloads are assembled inline in
// VideoStudio/AudioStudio), so those two are written out here against the same DTOs the
// studios post — kept deliberately small and free of the mode-specific branches Simple
// never reaches.

// Quant tier is the ONE "advanced" knob Simple still has to resolve, because omitting it
// would silently ignore the app-wide "Default quality" setting the Simple Settings screen
// writes. This mirrors the advanced studios' seed effect exactly: the per-(screen,model)
// sticky first, then the global quality setting, then the capability-aware Auto suggestion —
// all clamped to what's actually installed.
export function resolveSimpleTier(model, screen, options = {}) {
  const {
    convRotEligible = false,
    nvfp4Eligible = false,
    fp8rEligible = false,
    w4a8Eligible = false,
    unifiedMemoryGb = null,
    backend = "mlx",
  } = options;
  const tierOptions = { convRotEligible, nvfp4Eligible, fp8rEligible, w4a8Eligible };
  const available = installedTiers(model, tierOptions);
  if (available.length === 0) {
    return { quantTier: "", tierExplicit: false };
  }
  const sticky = readLastTier(screen, model?.id ?? "");
  const quantTier =
    defaultTierSelection(model, sticky, {
      ...tierOptions,
      defaultQuality: readDefaultGenerationQuality(),
      autoTier: suggestTier(model, unifiedMemoryGb, { backend }),
    }) ?? "";
  return {
    quantTier,
    // Only a DELIBERATE prior pick (the sticky) marks the tier explicit, so the worker's
    // capability clamp may still downtier a derived default that doesn't fit (sc-10733).
    tierExplicit: Boolean(quantTier) && sticky === quantTier,
  };
}

// Neutral values for every advanced knob the Simple Image Studio does not render. Each one is
// the value that makes `buildImageJobAdvanced`'s omit-when-default rule drop the key entirely,
// so a Simple payload's `advanced` is exactly `{ resolution }` (+ styleId when a style is picked,
// + mlxQuantize when a tier resolves) — byte-identical to an advanced run with untouched controls.
const IMAGE_DEFAULTS = Object.freeze({
  negativePrompt: "",
  seed: "",
  posePayload: [],
  recipePresetId: null,
  presetPromptResolvedClientSide: false,
  characterId: null,
  characterLookId: null,
  multiReference: false,
  editSecondPair: null,
  controlPreprocessSourceId: null,
  referenceAssetIds: [],
  fitMode: "crop",
  editInpaintCapable: false,
  referenceAssetId: null,
  supportsImg2img: false,
  img2imgReferenceAssetId: null,
  loras: [],
  upscaleEnabled: false,
  upscaleFactor: 2,
  upscaleEngine: "",
  upscaleSoftness: 0,
  sampler: "default",
  scheduler: "default",
  schedulerShift: "",
  stepsOverride: "",
  guidanceOverride: "",
  guidanceMethod: "cfg",
  flashAttn: true,
  promptEnhance: false,
  enhancePrompt: false,


  showTierPicker: false,
  showPidToggle: false,
  usePid: false,
  pidTarget: "4k",
  hideReferenceStrength: false,
  ipAdapterScale: 0,
  identityStructure: false,
  controlnetScale: 0,
  variationStrength: false,
  trueCfgScale: 0,
  img2imgStrength: 0,
  supportsTextStyle: false,
  textStyleGain: 1,
  viewAngles: null,
  viewAngle: "",
  faceRestore: false,
  controlActive: false,
  activeControlMode: "pose",
  controlPassthroughId: null,
  effectiveControlScale: 0,
  controlOverlayId: null,
  multiPhaseActive: false,
  phases: [],
  sendStructured: false,
  submitCaption: null,
  submitBackend: null,
  resolutionOverride: null,
});

/**
 * Parse a "WIDTHxHEIGHT" resolution string into numbers. Returns null when unparseable
 * so callers can refuse to submit rather than post a NaN geometry.
 */
export function parseResolutionPair(resolution) {
  const [width, height] = String(resolution ?? "")
    .toLowerCase()
    .split("x")
    .map((part) => Number.parseInt(part, 10));
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

// The reference strength used when an img2img-capable model has a reference attached but
// the surface shows no slider — which is every Simple run. The model declares its own
// default under `ui.img2imgStrength.default` (every img2img entry in the shipped catalog
// declares 0.5, the same value the advanced slider initializes to); this constant is only
// the fallback for an entry that declares the `ui.img2img` flag but no strength config.
export const DEFAULT_IMG2IMG_STRENGTH = 0.5;

/**
 * The reference strength a Simple run should send for `model`. Reads the model's declared
 * default so a catalog entry that tunes it is honored without a code change here.
 */
export function referenceStrengthFor(model) {
  const declared = model?.ui?.img2imgStrength?.default;
  return Number.isFinite(declared) ? declared : DEFAULT_IMG2IMG_STRENGTH;
}

/**
 * The Image Studio job request for a Simple run.
 *
 * The single armed reference is routed by MODE, because the two modes condition on an
 * image in completely different ways:
 *   - edit_image      → `sourceAssetId`: the image being edited. No strength exists on this
 *                       path; the model's edit pipeline owns it.
 *   - text_to_image   → `img2imgReferenceAssetId` + `advanced.strength`, but ONLY on a model
 *                       that declares `ui.img2img`. buildImageJobRequest drops a
 *                       text-mode `sourceAssetId` on the floor, so routing it there would
 *                       silently ignore the user's reference.
 *
 * @param {object} input
 * @param {string} input.prompt
 * @param {"text_to_image"|"edit_image"} input.mode
 * @param {string} input.model - catalog model id.
 * @param {string} input.resolution - "WIDTHxHEIGHT".
 * @param {number} input.count - variations.
 * @param {string|null} input.styleId - Style Catalog group/sub-style id, or null for "None".
 * @param {string|null} input.referenceAssetId - the armed reference, whichever mode is active.
 * @param {boolean} [input.supportsImg2img] - the selected model's `ui.img2img` flag.
 * @param {number} [input.img2imgStrength] - from referenceStrengthFor(selectedModel).
 * @param {object|null} [input.editLora] - the model's managed `image_edit`-role LoRA catalog entry
 *   (findModelEditLora), auto-applied in edit mode. Null for models needing none.
 * @param {object[]} [input.loras] - already-serialized picker selections (epic 15404). The
 *   Simple LoRA field produces `serializeLora(lora, { weight })` entries, so this is the same
 *   array the advanced studio sends for the same picks.
 * @param {string} [input.quantTier] / @param {boolean} [input.tierExplicit] - from resolveSimpleTier.
 * @returns {object|null} the payload for createImageJob, or null when the resolution is invalid.
 */
export function buildSimpleImageRequest({
  prompt,
  mode,
  model,
  resolution,
  count,
  styleId,
  referenceAssetId,
  supportsImg2img = false,
  img2imgStrength = DEFAULT_IMG2IMG_STRENGTH,
  editLora = null,
  loras: selectedLoras = [],
  quantTier = "",
  tierExplicit = false,
  // sc-24113 — transparency, and the model it is judged against. Simple exposes the model, so it
  // exposes the toggle; the CAPABILITY check happens in `buildImageJobRequest` -> `transparencyAdvanced`,
  // the one place either shell decides whether the request field is emitted.
  selectedModel = null,
  transparentBackground = false,
  // sc-24113 — the controls Simple's advanced fold added. Each defaults to the value that means
  // "untouched", so a caller that passes none produces a byte-identical payload to before.
  referenceAssetIds = [],
  steps = "",
  seed = "",
  negativePrompt = "",
  guidance = "",
  width: widthOverride = null,
  height: heightOverride = null,
  ideogram46,
  mossImageEdit = undefined,
  schedulerShift = null,
  maxSequenceLength = 4096,
  trainingShift = 1,
  mossImageAdvanced,
  mossPromptBatch,
}) {
  const size = parseResolutionPair(resolution);
  if (!size) {
    return null;
  }
  // The free-size override wins per axis when the caller resolved one, mirroring the full studio's
  // `resolutionOverride`. The caller has already validated it against the model's own envelope, so
  // an illegal size never reaches here.
  const width = Number.isFinite(widthOverride) && widthOverride > 0 ? widthOverride : size.width;
  const height =
    Number.isFinite(heightOverride) && heightOverride > 0 ? heightOverride : size.height;
  const editing = mode === "edit_image";
  const mossEdit = isMossEdit(selectedModel ?? model, mode);
  // Only claim img2img on the text path AND on a model that advertises it — the flag is
  // what makes buildImageJobAdvanced emit `advanced.strength`, so claiming it for a model
  // without the capability would send a knob the engine has no use for.
  const armedReferenceId = simpleSentArmedReferenceId({ mode, model, selectedModel, supportsImg2img, referenceAssetId });
  const img2imgActive = !editing && armedReferenceId != null;
  // Krea-style managed image-edit LoRA (epic 10871, sc-11069). Krea 2's edit lane REJECTS a run
  // without an `image_edit`-role LoRA — "without it the source-image conditioning is inert" — so
  // an edit payload that omits it fails in the worker, not the UI. The advanced studio already
  // manages this for the user rather than exposing it in the LoRA picker, which is exactly the
  // Simple behavior; it just has to actually be applied. `serializeLora` round-trips
  // `conditioningRole`, which is what the worker's role check reads.
  //
  // It rides on TOP of the user's picks and is de-duplicated by id, mirroring ImageStudio's
  // `buildLorasPayload`: it is not a picker entry, but it does occupy one of the run's
  // MAX_JOB_LORAS_TOTAL slots — which is exactly why the picker's own cap is the lower
  // MAX_USER_JOB_LORAS.
  const loras = [...selectedLoras];
  if (editing && editLora && !loras.some((entry) => entry.id === editLora.id)) {
    loras.push(serializeLora(editLora));
  }
  return buildImageJobRequest({
    ...IMAGE_DEFAULTS,
    loras,
    sourceAssetId: editing ? armedReferenceId : null,
    supportsImg2img: img2imgActive,
    img2imgReferenceAssetId: img2imgActive ? referenceAssetId : null,
    img2imgStrength,
    promptToSend: prompt,
    submitIntent: prompt,
    resolution,
    width,
    height,
    // sc-24113: the advanced fold's knobs, through the SAME builder the full studio uses
    // (`stepsOverride` / `guidanceOverride` are its names for "" = use the model default).
    referenceAssetIds,
    // SW-7101: an edit on a model with the ordered surface sends that list as the plural
    // `referenceAssetIds` (the armed reference is its first entry), exactly as the full studio's
    // multi-reference picker does; without this the builder sent the armed source alone.
    multiReference: editing && !mossEdit && referenceAssetIds.length > 1,
    ideogram46,
    mossImageEdit,
    mossImage: mossEdit ? { max_sequence_length: maxSequenceLength, training_shift: trainingShift } : undefined,
    mossImageAdvanced: mossEdit ? mossImageAdvanced : undefined,
    mossPromptBatch: mossEdit ? mossPromptBatch : undefined,
    schedulerShift,
    stepsOverride: steps,
    guidanceOverride: guidance,
    negativePrompt,
    seed,
    mode,
    model,
    count,
    // The composer wants the style's free text; the id rides `advanced` so a Simple run
    // replays into the advanced Style picker unchanged (sc-13132).
    styleText: styleId ? styleTextForId(styleId) : null,
    styleId: styleId || null,
    quantTier,
    tierExplicit,
    selectedModel,
    transparentBackground,
  });
}

/**
 * The Video Studio job request for a Simple run. Mirrors VideoStudio.submit()'s payload with
 * every mode-specific channel Simple doesn't expose left at its empty default, so the DTO
 * shape the API deserializes is unchanged.
 */
export function buildSimpleVideoRequest({
  prompt,
  mode,
  model,
  resolution,
  duration,
  styleId,
  sourceAssetId,
  lastFrameAssetId,
  selectedModel,
  // Already-serialized picker selections (epic 15404) — `serializeLora(lora, { weight })`,
  // the same entries VideoStudio posts.
  loras = [],
}) {
  const size = parseResolutionPair(resolution);
  if (!size) {
    return null;
  }
  const styleText = styleId ? styleTextForId(styleId) : null;
  const styleApplied = Boolean(styleText && styleText.trim());
  return {
    mode,
    // The Style Catalog wrap is applied client-side, exactly as VideoStudio does (sc-13136);
    // `presetPromptResolvedClientSide` then tells the server to skip its own fold.
    prompt: styleApplied ? composeStyledPrompt({ styleText, userPrompt: prompt }) : prompt,
    negativePrompt: "",
    model,
    duration: Number(duration),
    // fps is deliberately OMITTED. Simple exposes no frame-rate control, and the route
    // resolves an absent fps from the model's declared `defaults.fps` (sc-12347) — which is
    // exactly what the advanced studio sends when its fps picker is untouched. Sending a
    // value we invented instead is what the DTO's own comment calls out as harmful: a blanket
    // rate "is not a value any model chose", and it makes `limits.fps` unenforceable.
    width: size.width,
    height: size.height,
    quality: "balanced",
    seed: null,
    recipePresetId: null,
    presetPromptResolvedClientSide: styleApplied || undefined,
    characterId: null,
    characterLookId: null,
    sourceAssetId: mode === "image_to_video" ? sourceAssetId || null : null,
    lastFrameAssetId: selectedModel?.id === model && selectedModel?.supportsLastOnlyImageToVideo === true && mode === "image_to_video" ? lastFrameAssetId || null : null,
    sourceClipAssetId: null,
    sourceClipAssetIds: [],
    bridgeRightClipAssetId: null,
    referenceAssetIds: [],
    referenceClipAssetId: null,
    personTrackId: null,
    replacementMode: "face_only",
    loras,
    advanced: {
      resolution,
      ...(styleApplied ? { styleId, stylePrompt: prompt } : {}),
    },
  };
}

/**
 * The Audio Studio job request for a Simple run. Mirrors AudioStudio.submit()'s base payload
 * ({ model, prompt, language, targetDurationSecs, seed }) plus the single mode-specific field
 * Simple surfaces — the Speech voice.
 */
export function buildSimpleAudioRequest({ model, prompt, mode, voice, durationSecs }) {
  const target = Number(durationSecs);
  const payload = {
    model,
    prompt: String(prompt ?? "").trim(),
    // Omitted when the model declares no length cap, so it synthesizes its natural length.
    targetDurationSecs: durationSecs != null && Number.isFinite(target) && target > 0 ? target : undefined,
    seed: null,
  };
  if (mode === "speech" && voice) {
    payload.voice = voice;
  }
  return payload;
}

// The reference list Simple hands Qwen's rewriter (sc-24114): EXACTLY the ordered list the render
// conditions on — the armed reference then the extras, for a model with the ordered surface — so
// the rewrite's `<imageN>` numbering names the pictures actually sent. A model without that surface
// sends at most its one armed reference, and so does the rewriter.
//
// A model without that surface gets the armed reference only when the request actually SENDS it
// ([`simpleSentArmedReferenceId`], the one gate `buildSimpleImageRequest` routes through): a
// reference retained from another model on a model with no img2img (MiniMax-H3-Image) is dropped
// by Generate, so the rewriter must not pick its edit workflow for it either.
//
// The ordered list is sent only on the EDIT tab (`buildSimpleImageRequest` sets `multiReference`
// for `edit_image` alone), so references kept after switching to text-to-image are not the
// rewriter's either: there it sees only what the text request sends (an img2img reference, if any).
export function simpleRewriteReferenceIds({
  supportsOrderedReferences,
  orderedReferenceIds = [],
  referenceAssetId = null,
  mode = "text_to_image",
  model = "",
  selectedModel = null,
  supportsImg2img = false,
}) {
  if (supportsOrderedReferences && mode === "edit_image" && orderedReferenceIds.length) {
    return [...orderedReferenceIds];
  }
  const armed = simpleSentArmedReferenceId({ mode, model, selectedModel, supportsImg2img, referenceAssetId });
  return armed ? [armed] : [];
}

// The ONE armed reference a Simple image request sends, or null: the edit source on the edit tab
// (except a MOSS edit, which sends its references as the ordered list), and on the text tab only
// for a model that advertises img2img. Shared by the request builder and the rewriter's reference
// list so the two cannot disagree about which picture the render conditions on.
export function simpleSentArmedReferenceId({ mode, model, selectedModel = null, supportsImg2img = false, referenceAssetId = null }) {
  if (!referenceAssetId) return null;
  if (mode === "edit_image") return isMossEdit(selectedModel ?? model, mode) ? null : referenceAssetId;
  return supportsImg2img ? referenceAssetId : null;
}

// Does this model get Simple's NATIVE-ENVELOPE surface (sc-24114)? — the model's own variation
// ladder (`limits.count`) and the Advanced fold (steps, seed, negative prompt, guidance, free size,
// ordered references). Keyed on the model declaring the native envelope sc-24113 introduced
// (`hardMinSteps` / `minDimension` / `maxDimension` / `maxReferenceAssets`), so every other model —
// including the existing Qwen entries, which declare `limits.count` but none of these — keeps
// Simple exactly as it was: the historical [1,2,4,6] chips and no fold.
export function simpleNativeControls(model) {
  const limits = model?.limits;
  if (!limits || typeof limits !== "object") return false;
  return ["hardMinSteps", "minDimension", "maxDimension", "maxReferenceAssets"].some(
    (key) => limits[key] != null,
  );
}

// Where Simple lands a rewriter's aspect suggestion (sc-24114). The classic studio applies it
// directly to its resolution control; Simple's chip list can be memory-gated to fewer presets, and
// silently ignoring a suggestion the user accepted is the defect. So: a preset the chips offer is
// selected as a chip; otherwise, on a model with the native free-size surface, it becomes the free
// size (same grid, same envelope check the fold applies). `null` only for an unparseable value or a
// model with neither surface.
export function simpleRewriteResolutionTarget(value, { resolutions = [], nativeControls = false } = {}) {
  if (typeof value !== "string" || !value) return null;
  if (resolutions.includes(value)) return { resolution: value };
  const match = /^(\d+)x(\d+)$/.exec(value.trim());
  if (!match || !nativeControls) return null;
  return { widthOverride: match[1], heightOverride: match[2] };
}
