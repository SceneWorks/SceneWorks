import { ltx25VideoModelId, VIDEO_PRESET_MODES } from "./videoTierHelpers.js";
import { finiteNumberOrUndefined } from "../../presetUtils.js";
import { useSavePreset } from "../../components/generationStudio.jsx";
import { useStudioSettingsWriter } from "../../hooks/useStudioSettings.js";
import { restoreVedaSettings, vedaAdvancedSettings } from "../../vedaControls.js";
import { normalizeRefModSelections } from "../../videoModelLimits.js";
import { editableRefModComposition, normalizeRefModComposition, outgoingRefModComposition } from "../../refModComposition.js";

// A RefMod composition preset names each RefMod by its catalog id with its strength and options,
// never what an accepted request recorded about it (the pinned file, its latent digest, the name it
// had): a preset is reused later, and the API records those again for whatever the id resolves to
// when the job is submitted (SW-6059, SW-7369). Replays keep them; presets do not.
function presetRefModSelections(selections) {
  return selections.map(({ artifactSha256: _pin, latentSha256: _latent, name: _name, ...selection }) => selection);
}

const sameJson = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// Preset-default setters receive an UPDATER (`applyPresetDefault` / `clearPresetDefault` hand
// them `current => next`). Each one below canonicalizes `next`, and keeps the very same object
// when it already is canonical, so "None" can still put the user's earlier value back.
function canonicalSetter(setState, canonical) {
  return (updater) =>
    setState((current) => {
      const next = typeof updater === "function" ? updater(current) : updater;
      if (next === current) return current;
      const value = canonical(next);
      return sameJson(value, next) ? next : value;
    });
}

// One key of the H3 reference-sizing object (`referenceImageShortEdge` / `referenceImageResizeMode`).
function referenceResizeSetter(setReplayReferenceResize, key) {
  return (updater) =>
    setReplayReferenceResize?.((current) => {
      const previous = current?.[key];
      const next = typeof updater === "function" ? updater(previous) : updater;
      if (next === previous) return current;
      const merged = { ...(current ?? {}) };
      if (next === undefined || next === null) delete merged[key];
      else merged[key] = next;
      return Object.keys(merged).length ? merged : null;
    });
}

// Extracted from VideoStudio along its existing concern boundary.
export function useVideoPresetState({
  saved,
  selectedPreset,
  setSelectedPresetId,
  presets,
  mode,
  model,
  selectedLoras,
  effectiveLoraWeight,
  createPreset,
  activeProject,
  setMode,
  setPrompt,
  setNegativePrompt,
  setResolution,
  setDuration,
  setFps,
  setQuality,
  setGuidanceOverride,
  setStepsOverride,
  setVeda,
  setSampler,
  setScheduler,
  setSchedulerShift,
  setPrecision,
  setQuantization,
  setLtxPipeline,
  setDistilledVariant,
  setTransformerVariant,
  setVaeDecoder,
  setAutoDuration,
  setAutoDurationMinSeconds,
  setAutoDurationMaxSeconds,
  setTemporalUpsampleRounds,
  setEnhancePrompt,
  setTextEncoderModel,
  setMotion,
  setLtxVideoCfg,
  setLtxVideoStg,
  setLtxVideoRescale,
  prompt,
  negativePrompt,
  resolution,
  duration,
  fps,
  quality,
  guidanceOverride,
  veda,
  stepsOverride,
  sampler,
  scheduler,
  schedulerShift,
  schedulerShiftExplicit,
  precision,
  quantization,
  ltxPipeline,
  distilledVariant,
  transformerVariant,
  vaeDecoder,
  autoDuration,
  autoDurationMinSeconds,
  autoDurationMaxSeconds,
  temporalUpsampleRounds,
  supportsPromptEnhancement,
  enhancePrompt,
  supportsTextEncoderSelection,
  selectedTextEncoderModel,
  motion,
  showsLegacyLtxGuidanceControls,
  ltxVideoCfg,
  ltxVideoStg,
  ltxVideoRescale,
  styleId,
  appearance,
  textEncoderModel,
  settingsTab,
  selectedLoraIds,
  loraWeights,
  seed,
  selectedPresetId,
  generalStackIds,
  lightning,
  turboSeededModels,
  videoConditioningStrength,
  bridgeRightVideoConditioningStrength,
  fitMode,
  sourceAssetId,
  sourceAssetOrigin,
  expectedImportedModelRef,
  lastFrameAssetId,
  sourceClipAssetId,
  bridgeRightClipAssetId,
  referenceAssetIds,
  referenceAudioAssetIds,
  refModSelections = [],
  setRefModSelections,
  refModComposition = null,
  setRefModComposition,
  showRefMods = false,
  // SW-6059: a restored preset's RefMods are capped at the model's `limits.maxRefMods`, then
  // checked against the catalog once it is loaded (`requestRefModCatalogCheck`).
  refModCap = Infinity,
  requestRefModCatalogCheck,
  // The H3 reference sizing a Reference → Video preset carries (`null` off MiniMax-H3).
  h3ReferenceResize = null,
  setReplayReferenceResize,
  h3AnchorFrames,
  h3TrimOverlap,
  sourceClipAssetIds,
  referenceClipAssetId,
  characterId,
  characterLookId,
  personTrackId,
  replacementMode,
  selectedDetectionId,
  trackName,
  preferencesHydrated,
  videoModels
}) {
  // Save-as-Preset + the preset-default hydrate pass (sc-8937 — shared with the Image
  // studio via useSavePreset). The [key, setter] pairs are restored through the
  // remember/clear snapshot machinery, so switching to None (or another preset) puts
  // the user's prior value back. Only keys the preset carries are applied, so older
  // presets keep working and full-snapshot presets restore the prompt, cfg, sampler,
  // and the native LTX guidance knobs. The model is intentionally absent — presets
  // never switch the model.
  const {
    presetName,
    setPresetName,
    presetScope,
    setPresetScope,
    savingPreset,
    presetSaveMessage,
    setPresetSaveMessage,
    handleSaveAsPreset,
  } = useSavePreset({
    saved,
    selectedPreset,
    setSelectedPresetId,
    presets,
    mode,
    model,
    selectedLoras,
    effectiveLoraWeight,
    createPreset,
    activeProject,
    setMode,
    presetDefaultFields: [
      ["prompt", setPrompt],
      ["negativePrompt", setNegativePrompt],
      ["resolution", setResolution],
      ["duration", setDuration],
      ["fps", setFps],
      ["quality", setQuality],
      ["guidanceScale", setGuidanceOverride],
      ["steps", setStepsOverride],
      ["veda", (value) => setVeda(restoreVedaSettings({ veda: value }))],
      ["sampler", setSampler],
      ["scheduler", setScheduler],
      ["schedulerShift", setSchedulerShift],
      ["precision", setPrecision],
      ["quantization", setQuantization],
      ["ltxPipeline", setLtxPipeline],
      ["distilledVariant", setDistilledVariant],
      ["transformerVariant", setTransformerVariant],
      ["vaeDecoder", setVaeDecoder],
      ["autoDuration", setAutoDuration],
      ["autoDurationMinSeconds", setAutoDurationMinSeconds],
      ["autoDurationMaxSeconds", setAutoDurationMaxSeconds],
      ["temporalUpsampleRounds", setTemporalUpsampleRounds],
      ["enhancePrompt", setEnhancePrompt],
      ["textEncoderModel", setTextEncoderModel],
      ["motion", setMotion],
      ["videoCfgGuidanceScale", setLtxVideoCfg],
      ["videoStgGuidanceScale", setLtxVideoStg],
      ["videoRescaleScale", setLtxVideoRescale],
      // SW-6059: a RefMod composition preset — the RefMods with their per-RefMod options and the
      // request-level composition — restored like every other preset default.
      [
        "refModIds",
        canonicalSetter(setRefModSelections, (value) => {
          requestRefModCatalogCheck?.();
          // Editing form: "None" restores an in-progress edit, unnamed-axis membership included.
          return presetRefModSelections(normalizeRefModSelections(value, refModCap, { editing: true }));
        }),
      ],
      ["refModComposition", canonicalSetter(setRefModComposition, editableRefModComposition)],
      ["referenceImageShortEdge", referenceResizeSetter(setReplayReferenceResize, "referenceImageShortEdge")],
      ["referenceImageResizeMode", referenceResizeSetter(setReplayReferenceResize, "referenceImageResizeMode")],
    ],
    // Restore the saved sub-mode ("type") when it's a generatable video workflow.
    modeIsPresetable: (savedMode) => VIDEO_PRESET_MODES.includes(savedMode),
    // Video gates saving to the presetable modes; blocks the rest with a message.
    extraSaveGuard: () =>
      VIDEO_PRESET_MODES.includes(mode)
        ? null
        : "Switch to Image, Text, First/Last or Reference mode to save a preset.",
    buildDefaults: () => ({
      prompt,
      negativePrompt,
      resolution,
      duration,
      fps,
      quality,
      mode,
      guidanceScale: finiteNumberOrUndefined(guidanceOverride),
      ...vedaAdvancedSettings(veda),
      steps: finiteNumberOrUndefined(stepsOverride),
      sampler,
      scheduler,
      schedulerShift: finiteNumberOrUndefined(schedulerShift),
      precision,
      quantization,
      ltxPipeline,
      distilledVariant,
      transformerVariant,
      ...(model === ltx25VideoModelId
        ? {
            vaeDecoder,
            autoDuration,
            autoDurationMinSeconds,
            autoDurationMaxSeconds,
            temporalUpsampleRounds,
          }
        : {}),
      ...(supportsPromptEnhancement ? { enhancePrompt } : {}),
      // The H3 reference sizing (a replayed recipe's, which a preset keeps reusable); native
      // reference media ids are project-scoped and never saved, like the source frames.
      ...(h3ReferenceResize ?? {}),
      ...(showRefMods && refModSelections.length
        ? { refModIds: presetRefModSelections(normalizeRefModSelections(refModSelections)) }
        : {}),
      ...(showRefMods && outgoingRefModComposition(refModComposition, refModSelections.length)
        ? { refModComposition: outgoingRefModComposition(refModComposition, refModSelections.length) }
        : {}),
      ...(supportsTextEncoderSelection ? { textEncoderModel: selectedTextEncoderModel } : {}),
      motion,
      ...(showsLegacyLtxGuidanceControls
        ? {
            videoCfgGuidanceScale: finiteNumberOrUndefined(ltxVideoCfg),
            videoStgGuidanceScale: finiteNumberOrUndefined(ltxVideoStg),
            videoRescaleScale: finiteNumberOrUndefined(ltxVideoRescale),
          }
        : {}),
    }),
  });

  useStudioSettingsWriter("video", activeProject?.id ?? null, {
    veda,
    motion,
    mode,
    prompt,
    styleId,
    appearance,
    quality,
    ltxPipeline,
    distilledVariant,
    transformerVariant,
    vaeDecoder,
    autoDuration,
    autoDurationMinSeconds,
    autoDurationMaxSeconds,
    temporalUpsampleRounds,
    precision,
    enhancePrompt,
    textEncoderModel,
    quantization,
    // The open settings tab (or null when the strip is closed) — replaced `advancedOpen`; a
    // snapshot that still carries only `advancedOpen` is migrated on read (initialVideoSettingsTab).
    settingsTab,
    selectedLoraIds,
    loraWeights,
    model,
    duration,
    resolution,
    fps,
    seed,
    negativePrompt,
    selectedPresetId,
    generalStackIds,
    sampler,
    scheduler,
    schedulerShift,
    schedulerShiftExplicit,
    steps: stepsOverride,
    guidanceScale: guidanceOverride,
    lightning,
    // The MiniMax-H3 turbo default-on one-shot marker (sc-18727). The SELECTION itself already
    // persists through `selectedLoraIds`; this records only that the seed has fired, so a
    // deliberate "Off" is not re-seeded on the next mount or the next relaunch.
    turboSeededModels,
    videoCfgGuidanceScale: ltxVideoCfg,
    videoStgGuidanceScale: ltxVideoStg,
    videoRescaleScale: ltxVideoRescale,
    videoConditioningStrength,
    bridgeRightVideoConditioningStrength,
    fitMode,
    // User asset/reference/character/person-track selections (sc-11964). These are USER choices,
    // not model defaults, so they persist here and restore across a full restart — kept out of the
    // defaults-reset path. Restore-validation (above) drops any id whose asset/track is gone.
    sourceAssetId,
    // How that first frame was chosen (sc-26687): "ambient" = the app's current selection,
    // adopted on the user's behalf; "explicit" = the user's own pick. Only an explicit one may
    // ride along in an imported last-only request.
    sourceAssetOrigin,
    expectedImportedModelRef,
    lastFrameAssetId,
    sourceClipAssetId,
    bridgeRightClipAssetId,
    referenceAssetIds,
    referenceAudioAssetIds,
    // SW-6056: the selected RefMods ({ id, strength }) persist with the other reference choices.
    refModIds: normalizeRefModSelections(refModSelections),
    // SW-6059: the request-level composition persists with its RefMods.
    refModComposition: normalizeRefModComposition(refModComposition),
    // SW-6060: the MiniMax-H3 continuation guide settings.
    h3MotionAnchorFrames: h3AnchorFrames,
    h3TrimOverlap,
    sourceClipAssetIds,
    referenceClipAssetId,
    characterId,
    characterLookId,
    personTrackId,
    replacementMode,
    selectedDetectionId,
    trackName,
  },
  // Suppress the live writer until the video catalog has loaded (sc-11962), so a transient
  // defaults-reset during the restart-restore/settle window can't overwrite the restored
  // snapshot before the async catalogs settle.
  // Plus ui-preferences hydration (sc-15425) — see the same gate in ImageStudio.
  preferencesHydrated && videoModels.length > 0);
  return { presetName, setPresetName, presetScope, setPresetScope, savingPreset, presetSaveMessage, setPresetSaveMessage, handleSaveAsPreset };
}
