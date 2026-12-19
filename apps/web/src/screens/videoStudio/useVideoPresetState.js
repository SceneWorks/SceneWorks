import { isLtx25VideoModel, VIDEO_PRESET_MODES } from "./videoTierHelpers.js";
import { finiteNumberOrUndefined } from "../../presetUtils.js";
import { useSavePreset } from "../../components/generationStudio.jsx";
import { useStudioSettingsWriter } from "../../hooks/useStudioSettings.js";
import { restoreVedaSettings, vedaAdvancedSettings } from "../../vedaControls.js";
import { normalizeRefModSelections } from "../../videoModelLimits.js";
import { normalizeRefModComposition } from "../../refModComposition.js";
import { refModPresetDefaults } from "../../hooks/useRefModPreset.js";
import { nagFromRecipe } from "../../nagControls.js";
import { useMemo } from "react";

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
  selectedModel,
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
  setTransformerVariant,
  setVaeDecoder,
  setAutoDuration,
  setAutoDurationMinSeconds,
  setAutoDurationMaxSeconds,
  setTemporalUpsampleRounds,
  setEnhancePrompt,
  setTextEncoderModel,
  // SW-7523: the NAG draft, what a preset records (`resolveNag().preset`) and its blocking reason.
  setNag,
  nag,
  presetNag = null,
  nagError = null,
  // The CFG-off guidance an active NAG request carries when Guidance is blank under a recipe that
  // runs CFG off (Wan Lightning); recorded so the saved preset validates and replays CFG off.
  nagGuidanceScale = null,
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
  refModComposition = null,
  showRefMods = false,
  // SW-6059: how a preset's RefMods and composition are restored (`useRefModPreset`).
  refModPresetFields = [],
  // The H3 reference sizing a Reference → Video preset carries (`null` off MiniMax-H3).
  h3ReferenceResize = null,
  setReplayReferenceResize,
  h3AnchorFrames,
  h3TrimOverlap,
  continuityDraft,
  ltxNoAudio,
  ltxGuideAssetIds,
  videoWindowsModel,
  h3SequenceTipId,
  h3AudioFeatherMs,
  videoWindowsDraft,
  videoWindowsJobId,
  sourceClipAssetIds,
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
  //
  // NAG (SW-7523) is the one exception to "only keys the preset carries": like the Image Studio, a
  // preset records the wire block (`{ negativePrompt, phi, tau, alpha }`) and applying one without
  // it turns NAG off, so a preset always reproduces its guidance regime. The block is turned into
  // the control's draft here, before the hydrate pass, so the remember/clear snapshot compares the
  // value it actually stored.
  const hydratedPreset = useMemo(
    () => selectedPreset
      ? { ...selectedPreset, defaults: { ...selectedPreset.defaults, nag: nagFromRecipe(selectedPreset.defaults?.nag) } }
      : selectedPreset,
    [selectedPreset],
  );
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
    selectedPreset: hydratedPreset,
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
      ["transformerVariant", setTransformerVariant],
      ["vaeDecoder", setVaeDecoder],
      ["autoDuration", setAutoDuration],
      ["autoDurationMinSeconds", setAutoDurationMinSeconds],
      ["autoDurationMaxSeconds", setAutoDurationMaxSeconds],
      ["temporalUpsampleRounds", setTemporalUpsampleRounds],
      ["enhancePrompt", setEnhancePrompt],
      ["textEncoderModel", setTextEncoderModel],
      ["nag", setNag],
      // SW-6059: a RefMod composition preset — the RefMods with their per-RefMod options and the
      // request-level composition — restored like every other preset default.
      ...refModPresetFields,
      ["referenceImageShortEdge", referenceResizeSetter(setReplayReferenceResize, "referenceImageShortEdge")],
      ["referenceImageResizeMode", referenceResizeSetter(setReplayReferenceResize, "referenceImageResizeMode")],
    ],
    // Restore the saved sub-mode ("type") when it's a generatable video workflow.
    modeIsPresetable: (savedMode) => VIDEO_PRESET_MODES.includes(savedMode),
    // Video gates saving to the presetable modes; blocks the rest with a message.
    extraSaveGuard: () =>
      VIDEO_PRESET_MODES.includes(mode)
        ? nagError
        : "Switch to Image, Text, First/Last or Reference mode to save a preset.",
    buildDefaults: () => ({
      prompt,
      negativePrompt,
      resolution,
      duration,
      fps,
      quality,
      mode,
      guidanceScale:
        finiteNumberOrUndefined(guidanceOverride) ??
        (presetNag && Number.isFinite(nagGuidanceScale) ? nagGuidanceScale : undefined),
      ...vedaAdvancedSettings(veda),
      steps: finiteNumberOrUndefined(stepsOverride),
      sampler,
      scheduler,
      schedulerShift: finiteNumberOrUndefined(schedulerShift),
      transformerVariant,
      ...(isLtx25VideoModel(selectedModel)
        ? {
            vaeDecoder,
            autoDuration,
            autoDurationMinSeconds,
            autoDurationMaxSeconds,
            temporalUpsampleRounds,
          }
        : {}),
      ...(supportsPromptEnhancement ? { enhancePrompt } : {}),
      ...(presetNag ? { nag: presetNag } : {}),
      // The H3 reference sizing (a replayed recipe's, which a preset keeps reusable); native
      // reference media ids are project-scoped and never saved, like the source frames.
      ...(h3ReferenceResize ?? {}),
      ...(showRefMods ? refModPresetDefaults(refModSelections, refModComposition) : {}),
      ...(supportsTextEncoderSelection ? { textEncoderModel: selectedTextEncoderModel } : {}),
    }),
  });

  const persistedSettings = useMemo(() => ({
    veda,
    nag,
    mode,
    prompt,
    styleId,
    appearance,
    quality,
    transformerVariant,
    vaeDecoder,
    autoDuration,
    autoDurationMinSeconds,
    autoDurationMaxSeconds,
    temporalUpsampleRounds,
    enhancePrompt,
    textEncoderModel,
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
    continuityDraft,
    ltxNoAudio,
    ltxGuideAssetIds,
    videoWindowsModel,
    h3SequenceTipId,
    h3AudioFeatherMs,
    videoWindowsDraft,
    videoWindowsJobId,
    sourceClipAssetIds,
    characterId,
    characterLookId,
    personTrackId,
    replacementMode,
    selectedDetectionId,
    trackName,
  }), [
    veda, nag, mode, prompt, styleId, appearance, quality, transformerVariant,
    vaeDecoder, autoDuration, autoDurationMinSeconds, autoDurationMaxSeconds,
    temporalUpsampleRounds, enhancePrompt, textEncoderModel, settingsTab,
    selectedLoraIds, loraWeights, model, duration, resolution, fps, seed, negativePrompt,
    selectedPresetId, generalStackIds, sampler, scheduler, schedulerShift,
    schedulerShiftExplicit, stepsOverride, guidanceOverride, lightning,
    turboSeededModels, videoConditioningStrength, bridgeRightVideoConditioningStrength,
    fitMode, sourceAssetId, sourceAssetOrigin, expectedImportedModelRef,
    lastFrameAssetId, sourceClipAssetId, bridgeRightClipAssetId, referenceAssetIds,
    referenceAudioAssetIds, refModSelections, refModComposition, h3AnchorFrames,
    h3TrimOverlap, continuityDraft, ltxNoAudio, ltxGuideAssetIds, videoWindowsModel,
    h3SequenceTipId, h3AudioFeatherMs, videoWindowsDraft, videoWindowsJobId,
    sourceClipAssetIds, characterId, characterLookId, personTrackId,
    replacementMode, selectedDetectionId, trackName,
  ]);

  useStudioSettingsWriter("video", activeProject?.id ?? null, persistedSettings,
  // Suppress the live writer until the video catalog has loaded (sc-11962), so a transient
  // defaults-reset during the restart-restore/settle window can't overwrite the restored
  // snapshot before the async catalogs settle.
  // Plus ui-preferences hydration (sc-15425) — see the same gate in ImageStudio.
  preferencesHydrated && videoModels.length > 0);
  return { presetName, setPresetName, presetScope, setPresetScope, savingPreset, presetSaveMessage, setPresetSaveMessage, handleSaveAsPreset };
}
