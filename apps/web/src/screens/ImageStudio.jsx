import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { createPromptComposer, createImageRequestBuilder, createBatchMagicExpand, createBatchExpansion, imageDatasetSourceSettings } from "./imageStudio/imageRequestPlan.js";
import { loopUtilityModel } from "../loopUtility.js";
import { useAppearance } from "../hooks/useAppearance.js";
import { composeNegativePrompt } from "../data/appearanceCatalog.js";
import { useMediaTicket } from "../hooks/useMediaTicket.js";
import { useStudioAdvancedSettings } from "../hooks/useStudioAdvancedSettings.js";
import { useStudioPromptGuide } from "../hooks/useStudioPromptGuide.js";
import { StudioPromptGuide, CharacterLookFields } from "../components/StudioFields.jsx";
import { useSamplerControls } from "../hooks/useSamplerControls.js";
import { preferredOption, preferredResolution } from "../studioDefaults.js";
import { ImagePromptComposer } from "./imageStudio/ImagePromptComposer.jsx";
import { ImageModelSettings } from "./imageStudio/ImageModelSettings.jsx";
import { imageSettingsTabFromSnapshot, imageSettingsTabSummaries } from "./imageStudio/imageSettingsTabs.js";
import { StudioSettingsTabs } from "../components/StudioSettingsTabs.jsx";
import {
  GeneratedOptionControl,
  GeneratedOptionDisclosure,
} from "../optionPanels/GeneratedOptionControl.jsx";
import { GeneratedOptionPanel } from "../optionPanels/GeneratedOptionPanel.jsx";
import { IMAGE_OPTION_REGISTRY } from "../optionPanels/imageSchema.js";
import { buildOptionContext } from "../optionPanels/predicates.js";
import { IMAGE_CUSTOM_RENDERERS } from "./imageStudio/imageOptionRenderers.jsx";
import "./imageStudio/ImageStudioLayout.css";
import { ImageReviewPanel } from "./imageStudio/ImageReviewPanel.jsx";
import { useStructuredPrompt } from "./imageStudio/useStructuredPrompt.js";
import { useMossImageTransition } from "./imageStudio/useMossImageTransition.js";
import { useMossImageState } from "./imageStudio/useMossImageState.js";
import { useImageRecipeReplay } from "./imageStudio/useImageRecipeReplay.js";
import { useImageBatchRun } from "./imageStudio/useImageBatchRun.js";
import { useDatasetBatchState } from "./imageStudio/useDatasetBatchState.js";

import { mossAdvancedIssue, mossPositivePromptIssue } from "../mossImageAdvancedValidation.js";
import { isMossImage, mossDefaults, mossEightStep, mossFlowSampling, mossWireOptions, mossPresetWithOrdinarySettings, mossEditWireOptions, mossEditReferenceIds, mossEditControlsError } from "../mossImage.js";
import { Ideogram46Controls } from "../components/lazyIdeogram46Controls.js";
import { isIdeogram46, ideogram46Defaults } from "../ideogram46.js";
import { MossReferencePicker } from "../components/MossReferencePicker.jsx";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { lazyInteraction, trackedLazy } from "../components/LazyScreen.jsx";
import { ImageEditSourcePickerField } from "../components/AssetPicker.jsx";

import { AssetMedia, assetUrl } from "../components/assetMedia.jsx";
import { Icon } from "../components/Icons.jsx";
import { acceleratorLora, buildTurboFinishPhases, modelSupportsMultiPhase, multiPhaseIssues as computeMultiPhaseIssues, serializePhases } from "../imageMultiPhase.js";
import { WorkPanel } from "../components/WorkPanel.jsx";

import { iterateBatch, leadingResolutionTemplate, linkedGroupIssues, missingKeys, parsePromptResolution, largestResolutionForRatio } from "../promptBatch.js";
import {
  evaluateModelDimensions,
  dimensionConstraintMessage,
  isFlux3ReferenceRequest,
} from "../resolutionOverride.js";
// sc-24113. `minStepsForModel` lives in videoModelLimits.js only because video declared
// `limits.hardMinSteps` first; the reader is model-agnostic and reading it here is what stops this
// screen from offering a step count the enqueue gate will refuse.

import { OrderedReferenceList } from "../components/OrderedReferenceList.jsx";

import { orderedLayoutAssetIds, reconcileLayoutReferences, moveLayoutReference, bindLayoutReferenceIds } from "../flux3Layout.js";
import { maxReferencesForModel, referencePromptToken } from "../imageReferenceLimits.js";
import { applyPromptHint, normalizeRefModComposition } from "../refModComposition.js";
import { normalizeRefModSelections } from "../videoModelLimits.js";
import { usePromptTokenInsertion } from "../hooks/usePromptTokenInsertion.js";
import { pidDecodeHeadsUp } from "../pidDecodeNotice.js";
import { showTransparencyToggle } from "../qwenAlpha.js";
import { promptEnhancementAvailable } from "../promptEnhancement.js";

import {
  DEFAULT_SCENE_PROMPT,
  promptHintFor,
  promptSeedFor,
  seedsNegativeInMode,
} from "../promptSeed.js";
import { emptyCaption, injectStyleIntoCaption, serializeCaption, validateCaption } from "../ideogramCaption.js";
import { composeImageJobPrompt, imageJobReferences, imageRewriteReferenceIds } from "../imageJobRequest.js";
import { imageStrictControlAdvanced } from "../imageJobAdvanced.js";
import { reconcileDecoderSelection } from "../imageDecoderSelection.js";
import { usePoseLibrary, useUserPoseLoader, poseRecordToPayload, WORKFLOW_POSE_CATEGORY } from "../poseLibrary.js";

const PROMPT_SUGGESTION_POOL = [
  "Barista pouring espresso, morning light",
  "Runner cresting a dune at dawn",
  "Dewdrop on a fern, soft bokeh",
  "Watchmaker at her bench, warm tungsten",
  "Cyclist on a wet cobblestone street, neon reflections",
  "Cellist mid-bow, theater spotlight from above",
  "Glassblower shaping a vessel, kiln glow",
  "Fox watching from the edge of a snowy forest",
  "Surfer at golden hour, backlit spray",
  "Quiet kitchen window, herbs in low afternoon light",
  "Vintage typewriter on a roll-top desk, dust motes",
  "Lighthouse beam slicing through coastal fog",
];

// Character (IP-Adapter) variations: the reference image supplies identity, so
// these describe scene / pose / lighting to vary rather than a standalone subject.
const CHARACTER_SUGGESTION_POOL = [
  "studio portrait, soft key light",
  "in a sunlit park, candid",
  "city street at dusk, cinematic",
  "seated at a wooden desk, warm light",
  "walking through a busy market, natural light",
  "close-up, dramatic side lighting",
  "outdoors at golden hour, backlit",
  "neutral grey backdrop, even studio lighting",
];

function pickSuggestions(count, pool = PROMPT_SUGGESTION_POOL) {
  const available = [...pool];
  const result = [];
  for (let index = 0; index < count && available.length; index += 1) {
    const pick = Math.floor(Math.random() * available.length);
    result.push(available.splice(pick, 1)[0]);
  }
  return result;
}

// Seeded into the prompt when entering character mode (only when untouched). The
// character's own notes win if present; otherwise a neutral, type-appropriate
// variation prompt — identity still comes from the reference image, not this text.
function defaultCharacterPrompt(character) {
  const note = (character?.description ?? "").trim();
  if (note) {
    return note;
  }
  switch (character?.type) {
    case "creature":
      return "The creature in a new setting, varied pose, natural lighting";
    case "object":
      return "The object from a fresh angle and setting, studio lighting";
    default:
      return "Portrait of the character, varied pose and expression, natural lighting";
  }
}
import { finiteNumberOrUndefined, findModelEditLora, loraIsInstalled, serializeLora, composePreset } from "../presetUtils.js";
import { useGenerationStudio, useQuantTierPicker, useSavePreset } from "../components/generationStudio.jsx";
import { useAppContext } from "../context/AppContext.js";
import { useBatchPromptState } from "./imageStudio/useBatchPromptState.js";
import {
  chainedDenoisePassesDefaults,
  chainedDenoisePassesFromRecipe,
  h3ImageSamplerDefaults,
  h3ImageSamplerFromRecipe,
  lowResStartDefaults,
  lowResStartFromRecipe,
  nagBlockingConditioning,
  nagCapabilityForModel,
  nagDefaults,
  nagFromRecipe,
  nagGuidanceOff,
  pagDefaults,
  pagFromRecipe,
  resolveCfgInterval,
  resolveChainedDenoisePasses,
  resolveH3ImageSampler,
  resolveLowResStart,
  resolveLowResStartExecutedSteps,
  resolveNag,
  resolvePag,
  supportsChainedDenoisePasses,
  supportsH3ImageSampler,
  supportsLowResStart,
  supportsPag,
} from "./imageStudio/samplingControls.js";
import { usePidState, useStrictControlState } from "./imageStudio/useImageControlState.js";
import { ModelAvailabilityGate } from "../components/ModelAvailabilityGate.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { imageStudioHelp } from "./imageStudio/imageStudio.help.js";
import { imageBatchValidation, imageGenerateValidation, imageDatasetBatchValidation } from "../imageStudioValidation.js";
import { useImageReferenceStatus } from "../hooks/useImageReferenceStatus.js";
import { useDatasetSourceAssets } from "../hooks/useDatasetSourceAssets.js";
import { useImageRefMods } from "./imageStudio/useImageRefMods.js";
import { applyBuiltPrompt, mergeNegativePhrases, PROMPT_FORMAT_DIRECTIVES } from "./promptBuilder/returnPrompt.js";
import { promptBuilderSupportsModel, useLaunchOutsidePromptBuilder, usePromptBuilderLaunch, usePromptBuilderReturn, usePromptBuilderStudioLaunch } from "./promptBuilder/usePromptBuilderLaunch.js";
import { jobPresetId } from "../hooks/useRefModPreset.js";
import { useH3Expander } from "../minimaxH3ImageExpand.js";
import { usePortableBatchFeedback, usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { portableFeedbackBlocks, portableFeedbackStatus } from "../portableFeedbackState.js";
import { useValidation } from "../validation/useValidation.js";
import { ValidationSummary } from "../validation/Validation.jsx";
import { issue, summarize } from "../validation/issues.js";
import {
  downloadOffersFor,
  imageModelUsable,
  supportedControlModes,
  controlOverlayBaseModelFor,
  visionCaptionModelUsable,
} from "../modelEligibility.js";
import { pidToggleVisible } from "../pidEligibility.js";
import { allPossibleTiers, installedTiers, isBelowFloor, modelQualityFloor, nativeTierEligibility, sourcePrecisionLabel, suggestTier, tierPickerOptions } from "../quantTier.js";
import { useHostMemory } from "../hooks/useHostMemory.js";
import { hostMemoryGbForBackend } from "../hostMemory.js";
import { BATCH_EXPAND_MAX, H3_IMAGE_EXPAND_COPY } from "../minimaxH3ImageExpand.js";
import { BATCH_ACTIVE_JOB_LIMIT, BATCH_RENDER_CAP, h3ImageExpanderAppliesTo, PROMPT_REFINE_MODEL_ID, qwenRewriterAppliesTo, QWEN_REWRITE_I2I_MODEL_ID, QWEN_REWRITE_T2I_MODEL_ID, VISION_CAPTION_MODEL_ID } from "../constants.js";
import { parseResolution, pickClosestResolution } from "../resolutionMatch.js";
import { fitResolutionToEnvelope, resolutionEnvelope, resolutionFitsEnvelope, selectedMegapixels } from "../aspectResolution.js";
import { fitsResolutionOptions } from "../resolutionMemory.js";

import {
  DEFAULT_CAPABILITIES,
  activeGatingBackend,
  availableModels as availableModelsForBackend,
  gatingActive,
  hiresFixUnsupported,
  imageModelServesMode as catalogImageModelServesMode,
  isFlux3ImageModel,
  modelFeatureBlock,
  servedBackend,
} from "../modelEligibility.js";
import { loadStudioSettings, useStudioSettingsWriter } from "../hooks/useStudioSettings.js";
import { resolutionUniverseKey, useReferenceAspectSnap } from "../hooks/useReferenceAspectSnap.js";
import { resolveJobResultAssets } from "../jobResultAssets.js";
import { availableUpscaleEngines as upscaleEnginesForPlatform, isOfferedUpscaleEngine, kandinskyControlsFromRecord, upscaleEngineIsRestoration, upscaleFactorsForEngine, useUpscaleEngineFallback } from "../upscaleEngines.js";
import { IRIS_RESTORE_DEFAULTS, irisRestoreControls, restorePlanBodyForRenders } from "../irisRestore.js";

import { FitModeControl, effectiveFitMode } from "../components/FitModeControl.jsx";
import { lossyAttentionPreference, resolveLossyAttention } from "../lossyAttention.js";
import { resolveStepCache, stepCacheDefaults } from "../stepCache.js";
import { styleHintForId, styleTextForId } from "../data/styleCatalog.js";
import { batchClipNotice, fitPromptToLimit, imagePromptCharLimit } from "../imagePromptLimit.js";
import { fixedStepsForModel, guidanceDefaultFromModel, guidanceMethodDefaultFromModel, guidanceMethodOptionsFromModel, negativePromptInertAtGuidance, guidanceIsOff, patchGridHint, nativeResolutionHint, promptTokenLimitHint } from "../samplerOptions.js";

// Fetched when its settings tab is first opened (SW-7367): only MiniMax-H3-Image shows it.
const ImageRefModSettings = trackedLazy(() => import("./imageStudio/ImageRefModSettings.jsx"));

// Load secondary settings when their tab mounts. An active Iris plan still mounts its tab while hidden.
const ImageFinishSettings = lazyInteraction(
  () => import("./imageStudio/ImageFinishSettings.jsx"), "ImageFinishSettings", "Upscale & finish settings",
);
const ImageSamplingSettings = lazyInteraction(
  () => import("./imageStudio/ImageSamplingSettings.jsx"), "ImageSamplingSettings", "Sampling settings",
);
const ImageLoraSettings = lazyInteraction(
  () => import("./imageStudio/ImageLookSettings.jsx"), "ImageLoraSettings", "LoRA settings",
);
const ImageStyleSettings = lazyInteraction(
  () => import("./imageStudio/ImageLookSettings.jsx"), "ImageStyleSettings", "Style & look settings",
);
// Fetched when the Structure prompt tool first opens: the pose library picker and the control
// overlay picker come with it, and most models never offer the tool (SW-F404 route budget).
const ControlPanel = trackedLazy(() => import("../components/ControlPanel.jsx"), "ControlPanel");
// Fetched only when Edit mode is active; keeps template corpus out of the initial Image Studio route chunk.
const EditPromptTemplates = trackedLazy(
  () => import("../components/EditPromptTemplates.jsx"),
  "EditPromptTemplates",
);

// Used only for models that don't declare limits.resolutions (e.g. user-imported).
const DEFAULT_RESOLUTION_OPTIONS = ["768x768", "1024x1024", "1280x720", "720x1280"];
// Screen identity for the per-(screen, model) sticky quant-tier store (sc-10727). Matches this
// studio's `loadStudioSettings`/`useStudioSettingsWriter` key so the sticky namespace is stable and
// distinct from Video/Character studios. Change this and existing users lose their Image sticky.
const TIER_SCREEN = "image";
// Studio sub-modes a saved preset may restore (the "type") — the tabs the mode
// segmented control actually exposes. Edit lives in its own workflow; text and
// character share the text_to_image workflow.
const IMAGE_MODES = ["text_to_image", "edit_image", "character_image"];

// sc-12034: the reference-tuning knobs the fresh-mount declared-defaults resolver owns (see the
// resolver + the recipe disarm below). A recipe or a saved preset that injects any of these must
// disarm that resolver so its injected values survive the async catalog arrival instead of being
// overwritten by the selected model's DECLARED defaults once the catalog resolves.
const REFERENCE_TUNING_PRESET_KEYS = [
  "ipAdapterScale",
  "controlnetScale",
  "trueCfgScale",
  "controlScale",
  "textStyleGain",
];

// The batch render cap and active-job limit are shared with Video and Character Studio
// (constants.js, SW-7479).
// How many resolved batch prompts the length note inspects (it is a note, not a gate).
const BATCH_CLIP_SCAN_LIMIT = 5000;

// Fold any mode the tabs no longer expose (a legacy `style_variations` snapshot,
// an unknown value) back to text_to_image so a restored studio never lands on a
// missing tab. style_variations was a no-op duplicate of text_to_image (sc-5950).
function normalizeImageMode(mode) {
  return IMAGE_MODES.includes(mode) ? mode : "text_to_image";
}

// Greatest common divisor, for reducing a W×H resolution to an aspect ratio (sc-5997).
function gcd(a, b) {
  let x = Math.abs(Math.round(a));
  let y = Math.abs(Math.round(b));
  while (y) {
    [x, y] = [y, x % y];
  }
  return x;
}

function recipeMode(recipe) {
  return normalizeImageMode(recipe?.mode);
}

// Image Studio review slots: images in worker-emitted batch-slot order (sc-8853;
// the generationSetId fallback is the only branch needing an explicit sort).
function jobResultAssets(job, assets) {
  return resolveJobResultAssets(job, assets, { type: job.payload?.advanced?.mossImageAdvanced?.output === "latents" ? "tensor" : "image", sortByBatchIndex: true });
}

function jobExpectedCount(job, completedCount) {
  const expected = Number(job.result?.expectedCount ?? job.result?.count ?? job.payload?.count);
  return Number.isFinite(expected) && expected > 0 ? Math.max(expected, completedCount) : completedCount;
}

export function ImageStudio() {
  useMediaTicket();
  const {
    activeProject,
    assets,
    characters,
    createImageJob,
    createPreset,
    refinePrompt,
    // sc-24113's Qwen 2.1 prompt rewriter. App.jsx has always passed it (it is in the provider's
    // value list beside `refinePrompt`), but this destructure never picked it up, so
    // `qwenRewriteAvailable`'s `typeof qwenRewritePrompt === "function"` guard read an undefined
    // global: a ReferenceError at render in a module that is not in strict-undefined territory only
    // because eslint caught it first. Destructured here, beside the sibling it mirrors.
    qwenRewritePrompt,
    // SW-7102: MiniMax-H3-Image's prompt expander, the same review-and-accept shape.
    h3ImageExpandPrompt,
    magicPrompt,
    imageCaption,
    imageDescribe,
    createModelDownloadJob,
    downloadConditionalComponents,
    createLoraDownloadJob,
    createLoraImportJob,
    deleteAsset,
    purgeAsset,
    gpuOptions,
    imageModels,
    models = [],
    // API token for the Iris restoration plan preview (sc-25683).
    token = "",
    modelCatalogStatus = "ready",
    jobs = [],
    backgroundImageBatch,
    importAsset,
    latestImageAssets,
    recentImageAssets,
    studioLaunch,
    imageLocalJobs = [],
    loras = [],
    jobAction,
    rememberLocalGenerationJob,
    setActiveView,
    openPromptBuilder,
    releasePromptBuilder,
    setPreviewAsset,
    presets = [],
    promptBatches = [],
    createPromptBatch,
    updatePromptBatch,
    deletePromptBatch,
    trainingDatasets = [],
    trainingDatasetsError = "",
    loadingTrainingDatasets = false,
    refreshTrainingDatasets,
    loadTrainingDataset,
    requestedGpu,
    selectedAsset,
    setRequestedGpu,
    updateAssetStatus,
    macCapabilities = DEFAULT_CAPABILITIES,
    // App supplies false until GET /capabilities/mac has returned real platform facts.
    // Legacy/test providers omit the field and already pass authoritative fixtures.
    macCapabilitiesAuthoritative = true,
    macCapabilitiesError = "",
    macCapabilitiesLoading = false,
    refreshMacCapabilities,
    visibleWorkers = [],
    preferencesHydrated,
  } = useAppContext();
  // Prompt-refinement model catalog entry (sc-5605) — drives the "download the
  // refinement model" affordance in RefinePromptControl when Refine fails because the
  // model isn't provisioned on the native worker.
  const refineModel = useMemo(
    () => models.find((entry) => entry.id === PROMPT_REFINE_MODEL_ID),
    [models],
  );
  const loopModel = loopUtilityModel(models);
  // Vision-captioner catalog entry (sc-8107) — drives the reference-image caption flow (sc-8108).
  const visionModel = useMemo(
    () => models.find((entry) => entry.id === VISION_CAPTION_MODEL_ID),
    [models],
  );
  // Reference-image caption gate (sc-8110): the picker + "Generate JSON from image" button only goes
  // live once the vision captioner is present (installed/incomplete) AND usable on this platform
  // (visionCaptionModelUsable respects macOnly + Mac gating). When it's absent the section renders the
  // shared ModelAvailabilityGate download offer instead of a button that would only fail on click —
  // ONE coherent gate, formalizing sc-8108's inline error-driven affordance. `ready` matches the
  // catalog state (hasUsableModelFor counts non-missing models); offers come from downloadOffersFor.
  const visionCaptionReady =
    Boolean(visionModel) &&
    visionModel.installState !== "missing" &&
    visionCaptionModelUsable(visionModel, macCapabilities);
  const visionCaptionOffers = useMemo(
    () => downloadOffersFor(models, visionCaptionModelUsable, macCapabilities),
    [models, macCapabilities],
  );
  // Recent Assets list (sc-2088). When the new context value is available, use
  // the bounded 20-most-recent list; fall back to the legacy single-generation
  // list for test contexts that haven't migrated. The existing useGenerationStudio
  // selectStackedJobs() machinery collapses a completed job out of the stack as
  // soon as its assets surface here, so the worker card disappearing matches the
  // spec ("when the current worker completes its assets are added to recent
  // assets, the worker disappears").
  const latestAssets = useMemo(
    () => (recentImageAssets ?? latestImageAssets).filter((asset) => !asset.status?.trashed),
    [recentImageAssets, latestImageAssets],
  );
  const launchRequest = useLaunchOutsidePromptBuilder(studioLaunch);
  const nonRecipeLaunchIdRef = useRef(null);
  const trackedLocalJobs = imageLocalJobs;
  const onCancelJob = (job) => jobAction(job, "cancel");
  const onLocalJobCreated = (job) => rememberLocalGenerationJob("image", job);
  const onOpenPresets = () => setActiveView("Presets");
  const onOpenQueue = () => setActiveView("Queue");
  const onPreview = setPreviewAsset;
  // Last-used settings for this workspace, restored on mount. The component is keyed
  // by workspace in App.jsx, so this reads the right snapshot per workspace.
  const saved = useMemo(() => loadStudioSettings("image", activeProject?.id ?? null), [activeProject?.id]);
  const [sceneSuggestions] = useState(() => pickSuggestions(4));
  const [characterSuggestions] = useState(() => pickSuggestions(4, CHARACTER_SUGGESTION_POOL));
  const [mode, setMode] = useState(() => normalizeImageMode(saved.mode));
  const [prompt, setPrompt] = useState(saved.prompt ?? DEFAULT_SCENE_PROMPT);
  // sc-13130: the Style Catalog selection, an entry id from styles.json (or null for "None" /
  // pass-through). Lives next to `prompt` and persists via the same studio saved-state mechanism.
  // Kept as a bare id (not the full entry) so the sc-13132 recipe/replay rehydration can extend
  // it cleanly; the payload fold resolves the id → prompt text via styleTextForId at build time.
  const [styleId, setStyleId] = useState(saved.styleId ?? null);
  // True once the user types or picks a suggestion, so the character-mode default
  // prompt never clobbers their own wording. A restored prompt counts as edited so
  // re-entering character mode doesn't overwrite it.
  const promptEdited = useRef(saved.prompt != null);
  // Structured JSON-caption prompt (Ideogram 4, epic 4725). `caption` is the
  // typed model from ideogramCaption.js; `promptMode` selects the builder form,
  // raw-JSON edit, or the plain-text fallback. Only used when the selected model
  // declares `structuredPrompt`; the plain `prompt` state doubles as the
  // plain-text / magic-prompt seed.
  const [caption, setCaption] = useState(() => saved.structuredCaption ?? emptyCaption());
  const [promptMode, setPromptMode] = useState(saved.promptMode ?? "form");
  // SW-7474: set when a Prompt Builder return lands directive lines in the plain-text tab.
  const [builderPlainNotice, setBuilderPlainNotice] = useState(false);
  // The magic-prompt backend (utility model id) that drafted the current caption, recorded in the
  // structured-prompt recipe (sc-5997). Null until the user runs magic-prompt.
  const [magicPromptBackend, setMagicPromptBackend] = useState(saved.magicPromptBackend ?? null);
  // SW-7101: "Insert <Picture N>" lands at the prompt's caret, not always at the end.
  const promptTokenInsertion = usePromptTokenInsertion(prompt, setPrompt);
  const setPromptFromUser = (value) => {
    promptEdited.current = true;
    setPrompt(value);
    // Editing the idea clears a stale auto-expand error (sc-6501).
    setSubmitError("");
  };
  const [count, setCount] = useState(saved.count ?? 4);

  // Text/Character batch templated prompts; Edit batches saved dataset images with one prompt.
  const {
    batchMode, setBatchMode, batchPromptsText, setBatchPromptsText,
    batchTagsText, setBatchTagsText, batchNegativePrompts,
    batchVariableValues, setBatchVariableValues, batchName, setBatchName,
    batchScope, setBatchScope, loadedBatchId, batchError, setBatchError,
    batchBusy, batchRun: localBatchRun, setBatchRun: localSetBatchRun, batchConfirmPending, setBatchConfirmPending,
    batchPrompts, batchVariables, batchJobCount, handleSaveBatch,
    handleLoadBatch, handleDeleteBatch, handleImportBatch, handleNewBatch,
  } = useBatchPromptState({ saved, createPromptBatch, updatePromptBatch, deletePromptBatch });
  const batchRun = backgroundImageBatch?.batchRun ?? localBatchRun;
  const datasetBatchMode = batchMode && mode === "edit_image";
  const datasetBatchState = useDatasetBatchState({
    enabled: datasetBatchMode, projectId: activeProject?.id,
    datasets: trainingDatasets, loadDataset: loadTrainingDataset, savedId: saved.batchDatasetId,
  });
  const setBatchRun = backgroundImageBatch?.replaceBatchRun ?? localSetBatchRun;

  const [model, setModel] = useState(saved.model ?? imageModels[0]?.id ?? "z_image_turbo");
  const [textEncoderSelection, setTextEncoderSelection] = useState({
    modelId: saved.model ?? null,
    id: saved.textEncoderModel ?? null,
  });
  const textEncoderModel =
    textEncoderSelection.modelId === model ? textEncoderSelection.id : null;
  const setTextEncoderModel = (next, modelId = model) =>
    setTextEncoderSelection((current) => {
      const currentId = current.modelId === modelId ? current.id : null;
      return {
        modelId,
        id: typeof next === "function" ? next(currentId) : next,
      };
    });
  const {
    mossImage,
    setMossImage,
    mossImageEdit,
    setMossImageEdit,
    mossImageAdvanced,
    setMossImageAdvanced,
    mossPromptBatch,
    setMossPromptBatch,
    mossDmdSteps,
    setMossDmdSteps,
    mossOrdinarySampling,
    setMossOrdinarySampling,
    mossDownload,
    moss,
    mossEdit,
    mossDmd,
    mossComponents,
    mossDownloadProgress,
    setMossField,
    downloadMossAcceleration,
    mossEditTransition
  } = useMossImageState({
    model,
    saved,
  mode,
  imageModels,
  activeProject,
  token,
  jobs,
  downloadConditionalComponents
  });

  const {
    seed,
    setSeed,
    negativePrompt: negativePromptDraft,
    setNegativePrompt,
    sampler,
    setSampler,
    scheduler,
    setScheduler,
    schedulerShift,
    setSchedulerShift,
    schedulerShiftExplicit,
    stepsOverride,
    setStepsOverride,
    guidanceOverride,
    setGuidanceOverride,
  } = useStudioAdvancedSettings(saved, {
    schedulerShift: mossEdit ? 5 : null,
    steps: mossEdit ? 30 : "",
    guidanceScale: mossEdit ? 4 : "",
    negativePrompt: null,
  });

  const [resolution, setResolution] = useState(saved.resolution ?? (mossEdit ? "512x512" : "1024x1024"));
  const [sourceAssetId, setSourceAssetId] = useState(saved.sourceAssetId ?? selectedAsset?.id ?? "");
  // Multi-image reference set for a multi-reference edit (sc-6211, FLUX.2-dev). Drives the plural
  // `referenceAssetIds` payload when the model declares `ui.multiReference` and the user is in
  // edit_image mode (replaces the single source picker). Empty for every other model/mode.
  const [referenceAssetIds, setReferenceAssetIds] = useState(() =>
    Array.isArray(saved.referenceAssetIds) ? saved.referenceAssetIds : [],
  );
  const [ideogram46, setIdeogram46] = useState(saved.ideogram46 ?? ideogram46Defaults);
  const [flux3Layout, setFlux3Layout] = useState(saved.flux3Layout ?? { version: 1, boxes: [] });
  const [flux3ReferenceSlots, setFlux3ReferenceSlots] = useState(saved.flux3ReferenceSlots ?? []);
  // Explicit ordered ownership survives 2 -> 1 -> 0; length never chooses the character carrier.
  const [orderedCharacterReferences, setOrderedCharacterReferences] = useState(saved.orderedCharacterReferences === true);
  // Optional SECOND source for a Krea-style two-reference edit (epic 10871 P1.3). Any two images —
  // the `sourceAssetId` above is image 1 (required), this is image 2 (optional), a fixed order (the
  // instruction describes how to combine them). Only surfaced when the model declares
  // `ui.editReferences`; empty otherwise. When set, submit sends an ordered
  // `referenceAssetIds: [image1, image2]` pair instead of the single `sourceAssetId`.
  const [editSecondAssetId, setEditSecondAssetId] = useState(saved.editSecondAssetId ?? "");
  // Edit fit mode (epic 2551): how the source is fitted to the output W×H. Never stretch.
  const [fitMode, setFitMode] = useState(saved.fitMode ?? "crop");
  const [characterId, setCharacterId] = useState(saved.characterId ?? "");
  const [characterLookId, setCharacterLookId] = useState(saved.characterLookId ?? "");
  // Character reference (IP-Adapter / InstantID) — the approved reference image whose
  // identity is carried across variations. `ipAdapterScale` rides in `advanced`; for
  // InstantID, `controlnetScale` (IdentityNet landmark lock) rides there too.
  const [referenceAssetId, setReferenceAssetId] = useState(saved.referenceAssetId ?? "");
  const [ipAdapterScale, setIpAdapterScale] = useState(saved.ipAdapterScale ?? 0.6);
  // img2img reference-guided generation (epic 8588 slice A, sc-8593): the reference picked in the
  // "Start from an image" panel (lifted from ReferenceCaptionPicker) drives generation at this
  // strength on an img2img-capable model (Krea 2 Turbo). Distinct from the character `referenceAssetId`
  // above — same picker, different purpose. Default 0.5 (the full-range slider midpoint; the usable
  // band is model-specific, so no clamp beyond the slider's 0–1).
  const [img2imgReferenceAssetId, setImg2imgReferenceAssetId] = useState(saved.img2imgReferenceAssetId ?? "");
  const referenceChangeState = useRef(null);
  const [editAspectPick, setEditAspectPick] = useState(null);
  const requestEditAspectSnap = useCallback((referenceId, { editLaunch = false } = {}) => {
    const current = referenceChangeState.current;
    if (current && (current.mode === "edit_image" || editLaunch)) {
      setEditAspectPick({ referenceId, scopeKey: current.editAspectScope });
    }
  }, []);
  const changeReference = useCallback((field, id, setter, explicit = true) => {
    const current = referenceChangeState.current;
    if (current?.available) {
      // A singular approved choice replaces the ordered set even when its old singular mirror
      // already names that asset. Bind the OLD slots before dropping any attachment occurrence.
      setFlux3Layout((layout) => bindLayoutReferenceIds(layout, current.references));
      if ((field === "referenceAssetId" && current.mode === "character_image") ||
          (field === "sourceAssetId" && current.mode === "edit_image")) {
        const ids = id ? [id] : [];
        setReferenceAssetIds(ids);
        setFlux3ReferenceSlots(reconcileLayoutReferences(current.references, ids));
        if (field === "referenceAssetId") setOrderedCharacterReferences(explicit);
      }
      if (field === "characterId" && current.characterId !== id) {
        setReferenceAssetIds([]);
        setReferenceAssetId("");
        setFlux3ReferenceSlots([]);
        setOrderedCharacterReferences(false);
      }
    }
    setter(id);
    if (field === "sourceAssetId" && explicit) requestEditAspectSnap(id);
  }, [requestEditAspectSnap]);
  const changeReferenceAssetId = useCallback((id, explicit = true) => changeReference("referenceAssetId", id, setReferenceAssetId, explicit), [changeReference]);
  const changeCharacterId = useCallback((id) => changeReference("characterId", id, setCharacterId), [changeReference]);
  const changeSourceAssetId = useCallback((id, explicit = true) => changeReference("sourceAssetId", id, setSourceAssetId, explicit), [changeReference]);
  const changeEditSecondAssetId = useCallback((id) => changeReference("editSecondAssetId", id, setEditSecondAssetId), [changeReference]);
  const changeImg2imgReferenceAssetId = useCallback((id) => changeReference("img2imgReferenceAssetId", id, setImg2imgReferenceAssetId), [changeReference]);
  const [img2imgStrength, setImg2imgStrength] = useState(saved.img2imgStrength ?? 0.5);
  // Krea "text style" tap-reweight gain (sc-11878): the ui.textStyleGain slider (Krea/Qwen-family).
  // 1.0 = no-op; >1 warmer/richer (early Qwen3-VL taps), <1 late-biased. Resets to the model default on
  // model change like the other tuning knobs; emitted to advanced.textStyleGain only when off default.
  const [textStyleGain, setTextStyleGain] = useState(saved.textStyleGain ?? 1.0);
  // Krea 2 multi-phase denoise (epic 13879 S5, sc-13885). `multiPhaseEnabled` opts the job into the
  // multi-phase lane; `multiPhasePhases` is the editor's ordered phase list (LoRA refs stored by
  // stable id — serializePhases resolves them to indices at emit time). The editor sits in the
  // Sampling settings tab's "For this model" group.
  const [multiPhaseEnabled, setMultiPhaseEnabled] = useState(saved.multiPhaseEnabled ?? false);
  const [multiPhasePhases, setMultiPhasePhases] = useState(
    Array.isArray(saved.multiPhasePhases) ? saved.multiPhasePhases : [],
  );
  const [controlnetScale, setControlnetScale] = useState(saved.controlnetScale ?? 0.8);
  // Variation knob for backbones whose CFG is decoupled from IP-Adapter:
  // FLUX (true_cfg_scale alongside ipAdapterScale) and Qwen-Image-Edit (true_cfg_scale
  // *replaces* the IP-Adapter slider because Qwen's edit pipeline doesn't use one).
  // Per-model spec rides in ui.variationStrength; resets to the model default on
  // model change like the other tuning knobs (sc-2017).
  const [trueCfgScale, setTrueCfgScale] = useState(saved.trueCfgScale ?? 4.0);
  // InstantID canonical head angle ("" = match the reference's own angle). Rides advanced.viewAngle.
  const [viewAngle, setViewAngle] = useState(saved.viewAngle ?? "");
  // Pose library: selected pose ids. When non-empty, the job carries advanced.poses
  // (one image per pose) instead of the normal variations count. Save IDs and imported
  // skeleton definitions so navigation can release the page without losing its selections.
  const [selectedPoseIds, setSelectedPoseIds] = useState(saved.selectedPoseIds ?? []);
  const [workflowPoses, setWorkflowPoses] = useState(saved.workflowPoses ?? []);
  const [poseLibraryReplayOpen, setPoseLibraryReplayOpen] = useState(false);
  // Strict-control panel (epic 8236, sc-8245). The selected control type (pose / canny / depth),
  // gated to the backbone's `ui.controlModes`. Pose reuses `selectedPoseIds`; canny/depth use a
  // control-image asset + a preprocess-vs-passthrough toggle. `controlScale` (advanced.controlScale)
  // is the control-lock strength. All reset to the model's defaults on model change (below).
  const {
    controlMode, setControlMode, controlImageAssetId, setControlImageAssetId,
    controlImagePassthrough, setControlImagePassthrough, controlScale,
    setControlScale, controlOverlayId, setControlOverlayId,
  } = useStrictControlState(saved);
  // false = preprocess (worker auto-derives the map from the image → request.sourceAssetId);
  // true = use-as-is (the user-supplied map passes through verbatim → advanced.controlImage).
  // Selected trained ControlNet overlay id (sc-10165 B4) — for backbones whose pose control rides a
  // registered overlay (Krea 2 Turbo). Flows to advanced.controlWeights.overlayId; the API resolves it.
  // Configurable sampler / scheduler (epic 1753). Restored from per-workspace
  // settings; reset to the selected model's manifest defaults whenever the
  // model changes.

  // sc-25681: the CFG interval (two raw inputs, "" = the model's own bound) and the caption-
  // overflow policy ("default" = the checkpoint's own), for a model that declares them (Iris-3B).
  const [cfgInterval, setCfgInterval] = useState(saved.cfgInterval ?? "");
  const [captionOverflow, setCaptionOverflow] = useState(saved.captionOverflow ?? "default");
  // SW-7106: MiniMax-H3-Image's sampler (Euler default, or LCM with its noise-scale ramp + clip).
  const [h3ImageSampler, setH3ImageSampler] = useState(() => ({ ...h3ImageSamplerDefaults(), ...saved.h3ImageSampler }));
  // SW-7181: Perturbed-Attention Guidance (PAG) controls, capability-gated per selectedModel.pag.
  const [pag, setPag] = useState(() => ({ ...pagDefaults(), ...saved.pag }));
  const [nag, setNag] = useState(() => ({ ...nagDefaults(), ...saved.nag }));
  // SW-6942: Two-phase low-resolution start controls, capability-gated per selectedModel.features?.low_res_start.
  const [lowResStart, setLowResStart] = useState(() => ({ ...lowResStartDefaults(), ...saved.lowResStart }));
  // SW-7048: User-configurable chained denoise passes, capability-gated per selectedModel.features?.chained_denoise_passes.
  const [chainedDenoisePasses, setChainedDenoisePasses] = useState(() => ({ ...chainedDenoisePassesDefaults(), ...saved.chainedDenoisePasses }));
  // SW-7444 / OPT-17: Explicit user opt-in diffusion step caching (First-Block Cache / TeaCache).
  // Off by default; never auto-enabled.
  const [stepCache, setStepCache] = useState(stepCacheDefaults);
  // Guidance method (epic 7434). "cfg" is the engine-standard no-op default; the
  // picker only surfaces alternatives a model advertises on the active backend
  // (CFG++ on the SDXL family / MLX). Rides `advanced.guidanceMethod`.
  const [guidanceMethod, setGuidanceMethod] = useState(saved.guidanceMethod ?? "cfg");
  // Steps / guidance: previously worker-only knobs surfaced via this same
  // advanced panel. "" represents "use the model default" so the user can
  // clear the override.

  // Advanced resolution override: a custom Width/Height to experiment beyond the model's
  // pre-declared Aspect options (e.g. Krea 2 up to 4K). "" = "use the Aspect dropdown" for
  // that axis, mirroring the Steps/Guidance overrides. Effective dims are derived below and
  // ride the existing top-level width/height payload; the backend caps each at 256–4096.
  const [widthOverride, setWidthOverride] = useState(saved.widthOverride ?? "");
  const [heightOverride, setHeightOverride] = useState(saved.heightOverride ?? "");
  // Recipe-only optional axes. Never infer authored intent from the actual output dimensions.
  const [referenceDimensionIntent, setReferenceDimensionIntent] = useState(saved.referenceDimensionIntent ?? null);
  const handleResolutionChange = (value) => {
    setReferenceDimensionIntent(null);
    setResolution(value);
  };
  // Flash attention (sc-3674): fused attention on the candle (Windows/CUDA) SDXL backend — faster +
  // less VRAM. Per-payload (sent in `advanced.flashAttn`); the worker honors it only on candle, and
  // ignores it on every other backend. Default on. Sticky pref (persisted), not model-reset.
  const [flashAttn, setFlashAttn] = useState(saved.flashAttn ?? true);
  // SW-6132: per-job opt-in for the lossy CUDA attention kernels (INT8 QK / Sol-Attn). Off by
  // default; offered only on candle for a model whose catalog entry advertises `lossyAttention`.
  // A persisted setting is a sticky preference, never a replayed recipe (`lossyAttentionPreference`):
  // its `recorded` block is dropped and an old `kernel: "both"` becomes one kernel, so it can neither
  // block submission where the control is not offered nor send a kernel the control does not show.
  const [lossyAttention, setLossyAttention] = useState(() => lossyAttentionPreference(saved.lossyAttention));
  // FLUX.2-dev "Enhance prompt" (sc-6135): the model's built-in Mistral3 caption upsampler rewrites
  // the prompt before encoding — text-only for txt2img, reference-aware for edit. Per-payload
  // (`advanced.enhancePrompt`); only flux2_dev acts on it. Sticky pref (persisted), default off.
  const [enhancePrompt, setEnhancePrompt] = useState(saved.enhancePrompt ?? false);
  const [savedRecipeTierRequest, setRecipeTierRequest] = useState(null);
  // Choosing another model starts a new run on that model's own precision settings.
  // Recipe replay uses setModel directly so its exact tier remains authoritative.
  const handleModelChange = (nextModel) => {
    if (nextModel !== model) setRecipeTierRequest(null);
    setModel(nextModel);
  };
  // Transparency / RGBA output (sc-24113): on emits `advanced.transparentBackground: true`, which
  // the worker's `qwen_alpha` adapter turns into a four-channel decode and the sc-24111 egress path
  // writes as a genuinely transparent PNG. Sticky pref, default off; the toggle only RENDERS when
  // the selected model advertises alpha output, so a stale `true` carried over from Qwen 2.1 to a
  // model that cannot serve it is inert — `transparencyAdvanced` re-checks the capability against
  // the CURRENTLY selected model at payload-build time, exactly like `usePid`.
  const [transparentBackground, setTransparentBackground] = useState(
    saved.transparentBackground ?? false,
  );
  // Generation-time quant-tier toggle (sc-8515, epic 8506): for a model with MORE THAN ONE
  // quant tier installed (sc-8508 per-variant install state), the advanced panel renders a
  // picker so the user can A/B a bf16 vs Q8 vs Q4 build. The picked tier rides
  // `advanced.mlxQuantize` (bf16→0, q8→8, q4→4); the worker's resolve_quant + generator cache
  // route to it (reload-always — the cache evicts + reloads on a heavy-tier switch). `quantTier`
  // holds the selected tier key ("" = no picker / not applicable). The user's last EXPLICIT pick is
  // persisted per (screen, model) in `lastTierStore` (epic 10721 / sc-10727) — project-independent,
  // so re-entering a model on this screen restores the tier you last generated with, in any
  // workspace and across app restarts. It seeds the picker as the top rung below a same-session pick
  // and above the model's base default (see the seed effect + `defaultTierSelection`).
  // PiD decoder toggle (epic 7840, sc-7851): off = the model's native VAE decode; on emits
  // `advanced.usePid: true`, routing decode through the optional PiD pixel-diffusion decoder
  // (decode + 2K/4K super-resolve, non-commercial output). Sticky pref, default off; the
  // toggle only renders + emits when the model is PiD-eligible AND its checkpoint is installed
  // (showPidToggle), so a stale `true` on a non-eligible model is inert.
  // PiD output tier (epic 7840, sc-10054): PiD always super-resolves the base latent 4×, so this picks
  // the effective base — "4k" keeps the requested base (~4096 output, the pre-tier behavior), "2k" caps
  // it (~2048 output, faster + less GPU memory). Sticky pref, default "4k". Rides `advanced.pidTarget`
  // (emitted only when the PiD toggle is shown+on AND "2k" is picked — "4k" is the worker default).
  const { usePid, setUsePid, pidTarget, setPidTarget } = usePidState(saved);
  // Experimental alternate terminal decoder. Native is intentionally represented as an omitted
  // request key so the established provider path stays byte-for-byte identical.
  const [decoder, setDecoder] = useState(saved.decoder ?? "native");
  const [faceRestore, setFaceRestore] = useState(saved.faceRestore ?? false);
  // User-created poses (reserved global project) join the built-in library in both
  // the picker and the id→keypoints resolver below, so saved poses can generate.
  const loadUserPoses = useUserPoseLoader();
  const { byId: poseById } = usePoseLibrary({ loadUserPoses, extraPoses: workflowPoses });
  const [upscaleEnabled, setUpscaleEnabled] = useState(saved.upscaleEnabled ?? false);
  const [upscaleFactor, setUpscaleFactor] = useState(saved.upscaleFactor ?? 2);
  const [upscaleEngine, setUpscaleEngine] = useState(saved.upscaleEngine ?? "real-esrgan");
  // SeedVR2 detail/softness knob (0..1, sc-4815) — only used by the seedvr2 engine.
  const [upscaleSoftness, setUpscaleSoftness] = useState(saved.upscaleSoftness ?? 0);
  // Kandinsky ImageSR calibrated creativity preset (0..=8, default 4, SW-7281) plus optional
  // advanced controls (`oneStepT`, `overlap`, `tileBatchSize`, `tileSize`) preserved on replay.
  const [upscaleCreativity, setUpscaleCreativity] = useState(saved.upscaleCreativity ?? 4);
  const [upscaleKandinsky, setUpscaleKandinsky] = useState(() =>
    kandinskyControlsFromRecord(saved.upscaleKandinsky),
  );
  const handleUpscaleCreativityChange = useCallback((v) => {
    setUpscaleCreativity(v);
    setUpscaleKandinsky((p) => (p?.oneStepT == null ? p : kandinskyControlsFromRecord({ ...p, oneStepT: null })));
  }, []);
  // Iris restoration controls (sc-25683) — only used by the `iris` engine, which is sized by `scale`.
  const [upscaleRestore, setUpscaleRestore] = useState(() =>
    irisRestoreControls(saved.upscaleRestore ?? IRIS_RESTORE_DEFAULTS),
  );
  const [restorePlanStatus, setRestorePlanStatus] = useState({ ready: false, blocked: false, error: null });
  const [hiresFixEnabled, setHiresFixEnabled] = useState(saved.hiresFixEnabled ?? false);
  const [hiresFixSteps, setHiresFixSteps] = useState(saved.hiresFixSteps ?? 0);
  const [hiresFixDenoisingStrength, setHiresFixDenoisingStrength] = useState(
    saved.hiresFixDenoisingStrength ?? 0.7,
  );
  const [hiresFixUpscaleBy, setHiresFixUpscaleBy] = useState(saved.hiresFixUpscaleBy ?? 2);
  const [hiresFixCfgScale, setHiresFixCfgScale] = useState(saved.hiresFixCfgScale ?? "");
  const [submitting, setSubmitting] = useState(false);
  // Auto-expand state (sc-6501): when a structured model is in plain-text mode, Generate first
  // expands the idea into a JSON caption via magic-prompt. `expanding` drives the button label;
  // `submitError` surfaces an expansion failure (e.g. the utility model isn't installed) without
  // ever falling back to sending raw plain text.
  const [expanding, setExpanding] = useState(false);
  const [submitError, setSubmitError] = useState("");

  // Prompt tools (epic UI-refinement): which inline assist panel under the prompt box is open —
  // null | "imageReference" | "structure" | "describe" | "refine" | "qwenRewrite" | "h3Expand".
  // Only one panel opens at a time; each tool's button keeps its own availability gate.
  const [promptTool, setPromptTool] = useState(saved.promptTool ?? null);
  const togglePromptTool = useCallback(
    (tool) => setPromptTool((current) => (current === tool ? null : tool)),
    [],
  );
  // The settings tab strip's open tab (studio layout simplification) — "model" | "loras" |
  // "style" | "sampling" | "finish", or null when every tab is closed. Replaces the persisted
  // `advancedOpen`; a snapshot saved before the tab strip existed opens Sampling if it had
  // Advanced open (see imageSettingsTabFromSnapshot).
  const [settingsTab, setSettingsTab] = useState(() => imageSettingsTabFromSnapshot(saved));
  // An incompatible LoRA blocks Generate; reveal the LoRAs tab once when one appears (the
  // generate-errors summary under the prompt box says why) without pinning the strip there.
  const [loraIssueRevealed, setLoraIssueRevealed] = useState(false);
  const revealLoraIssue = useCallback((open) => {
    if (!open) return;
    setLoraIssueRevealed(true);
    setSettingsTab("loras");
  }, []);
  const depthControlAssets = useMemo(
    () =>
      assets.filter(
        (asset) =>
          asset.type === "depth" &&
          asset.projectId === activeProject?.id &&
          !asset.status?.trashed &&
          !asset.status?.rejected,
      ),
    [assets, activeProject?.id],
  );
  const catalogEditImageAssets = useMemo(
    () =>
      assets.filter(
        (asset) =>
          (asset.type === "image" || asset.type === "frame") &&
          asset.projectId === activeProject?.id &&
          !asset.status?.trashed &&
          !asset.status?.rejected,
      ),
    [assets, activeProject?.id],
  );
  const editImageAssets = useDatasetSourceAssets({
    assets: catalogEditImageAssets,
    assetIds: [...referenceAssetIds, sourceAssetId, editSecondAssetId, img2imgReferenceAssetId, referenceAssetId],
    projectId: activeProject?.id,
    token,
  });
  const selectedAssetEditableSourceId = useMemo(
    () =>
      selectedAsset?.id && editImageAssets.some((asset) => asset.id === selectedAsset.id)
        ? selectedAsset.id
        : "",
    [editImageAssets, selectedAsset?.id],
  );

  function handleModeChange(nextMode) {
    if (nextMode === "edit_image") {
      setCount(1);
    } else if (nextMode === "text_to_image" || nextMode === "character_image") {
      setCount(4);
    }
    setMode(nextMode);
  }

  const handleUpscaleEngineChange = useCallback((nextEngine) => {
    setUpscaleEngine(nextEngine);
    const factors = upscaleFactorsForEngine(nextEngine);
    if (!factors.includes(upscaleFactor)) {
      setUpscaleFactor(factors[0]);
    }
  }, [upscaleFactor]);

  // Engines offered in the picker on this platform.
  // Iris restoration (sc-25683) is offered only once its own `iris_3b_restore` task is installed.
  const availableUpscaleEngines = upscaleEnginesForPlatform(macCapabilities, models);
  const irisUpscale = upscaleEnabled && upscaleEngineIsRestoration(upscaleEngine);
  // A saved or replayed engine SceneWorks no longer ships (the retired `aura-sr`, SW-7541) keeps its
  // recorded identity rather than being swapped for another upscaler; the run stays blocked until
  // the user picks a supported engine.
  const retiredUpscaleEngine = upscaleEnabled && !isOfferedUpscaleEngine(upscaleEngine);
  // If a restored/saved shipped engine is gated out on this platform, fall back to the default
  // real-esrgan engine so the user never submits a job the native workers refuse (sc-8853).
  useUpscaleEngineFallback({
    macCapabilities,
    models,
    upscaleEngine,
    setUpscaleEngine,
    upscaleFactor,
    setUpscaleFactor,
  });

  // PiD, post-generation Upscale, and Hires.fix are mutually exclusive super-resolution paths.
  // If restored state carries PiD plus either option, keep the explicit upscale process and drop PiD.
  useEffect(() => {
    if (usePid && (upscaleEnabled || hiresFixEnabled)) {
      setUsePid(false);
    }
    if (upscaleEnabled && hiresFixEnabled) {
      setUpscaleEnabled(false);
    }
  }, [usePid, upscaleEnabled, hiresFixEnabled, setUsePid]);

  useEffect(() => {
    if (mode === "edit_image" && selectedAssetEditableSourceId) {
      changeSourceAssetId(selectedAssetEditableSourceId, false);
    }
  }, [mode, selectedAssetEditableSourceId, changeSourceAssetId]);

  // Derived outside the launch effect so a catalog refresh cannot re-fire the launch. The
  // launch's model can name an id the catalog has not delivered yet: the FLUX.3 reference binding
  // then stays pending (see the effect after the launch effect) and applies only if the model
  // resolves to a FLUX.3 image model.
  const launchTargetId = launchRequest?.model ?? model;
  const launchTargetModel = models.find((entry) => entry.id === launchTargetId);
  const launchTargetsFlux3 = isFlux3ImageModel(launchTargetModel);
  const launchTargetPending = Boolean(launchTargetId) && !launchTargetModel;
  const pendingFlux3Binding = useRef(null);
  useEffect(() => {
    if (launchRequest?.view !== "Image") {
      return;
    }
    if (launchRequest.recipe || launchRequest.promptBatch || launchRequest.refModId) {
      return;
    }
    const freshLaunch = nonRecipeLaunchIdRef.current !== launchRequest.id;
    nonRecipeLaunchIdRef.current = launchRequest.id;
    if (freshLaunch) {
      // A fresh non-recipe launch is a new intent entering this keep-alive studio. Workflow pose
      // records belong to the recipe launch that created them; carrying them into a character/edit
      // launch would silently submit advanced.poses (and its face-restoration opt-in) from the last
      // workflow. The id guard prevents an equivalent context-object rerender from clearing poses
      // the user picked while editing this same launch.
      setSelectedPoseIds([]);
      setWorkflowPoses([]);
      setPoseLibraryReplayOpen(false);
      setFaceRestore(false);
      setFlux3Layout({ version: 1, boxes: [] });
      setFlux3ReferenceSlots([]);
      setOrderedCharacterReferences(false);
      setReferenceDimensionIntent(null);
      setNag(nagDefaults());
    }
    if (launchRequest.characterId) {
      setMode(normalizeImageMode(launchRequest.mode ?? "character_image"));
      setCharacterId(launchRequest.characterId);
      setCharacterLookId(launchRequest.lookId ?? "");
      if (launchRequest.referenceAssetId) {
        setReferenceAssetId(launchRequest.referenceAssetId);
      }
      return;
    }
    if (launchRequest.assetId !== selectedAsset?.id) {
      return;
    }
    setMode(normalizeImageMode(launchRequest.mode));
    // Preselect the family-matched edit model resolved at launch time (App.jsx). It's
    // edit-capable by construction, so the availableModels snap-to-first effect leaves
    // it in place; when absent the snap falls back to the default edit model.
    if (launchRequest.model) {
      setModel(launchRequest.model);
    }
    if (launchRequest.mode === "edit_image" && selectedAssetEditableSourceId) {
      changeSourceAssetId(selectedAssetEditableSourceId, false);
      requestEditAspectSnap(selectedAssetEditableSourceId, { editLaunch: true });
      pendingFlux3Binding.current = null;
      if (launchTargetsFlux3 || isIdeogram46(launchTargetId)) {
        // A launch can switch models in this same commit, before changeSource sees the new model.
        setReferenceAssetIds([selectedAssetEditableSourceId]);
        if (launchTargetsFlux3) {
          setFlux3ReferenceSlots(reconcileLayoutReferences([], [selectedAssetEditableSourceId]));
        }
      } else if (launchTargetPending) {
        pendingFlux3Binding.current = {
          launchId: launchRequest.id, targetId: launchTargetId, sourceId: selectedAssetEditableSourceId,
          mode: normalizeImageMode(launchRequest.mode),
        };
      }
    }
    // launchTargetsFlux3 / launchTargetPending are read at launch time; the pending binding below
    // finishes the loading-catalog case without re-running the launch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launchRequest, selectedAsset?.id, selectedAssetEditableSourceId, changeSourceAssetId, requestEditAspectSnap]);
  useEffect(() => {
    const pending = pendingFlux3Binding.current;
    if (!pending) return;
    // The first model other than the launch's target is the automatic fallback while the target is
    // missing from the catalog; a later different model is the user's choice.
    if (launchTargetPending) {
      if (model === pending.targetId) pending.seenTarget = true;
      else if (pending.seenTarget && pending.snapModel === undefined) pending.snapModel = model;
      return;
    }
    pendingFlux3Binding.current = null;
    if (launchRequest?.id !== pending.launchId || !launchTargetsFlux3) return;
    // A user change of model, mode or source after the launch wins over the deferred binding.
    if ((model !== pending.targetId && model !== pending.snapModel) ||
        mode !== pending.mode || sourceAssetId !== pending.sourceId) return;
    setModel(pending.targetId);
    setReferenceAssetIds([pending.sourceId]);
    setFlux3ReferenceSlots(reconcileLayoutReferences([], [pending.sourceId]));
  }, [launchTargetPending, launchTargetsFlux3, launchRequest?.id, model, mode, sourceAssetId]);

  // Served platform availability: hide models blocked on the active backend. Inert pre-load /
  // observe mode.
  const macImageModels = useMemo(
    () => availableModelsForBackend(imageModels, macCapabilities),
    [imageModels, macCapabilities],
  );
  const platformGating = gatingActive(macCapabilities);
  const imageModelServesMode = useCallback(
    (item, value) => catalogImageModelServesMode(item, value, macCapabilities),
    [macCapabilities],
  );
  const modelsForMode = useCallback(
    (value) => macImageModels.filter((item) => imageModelServesMode(item, value)),
    [imageModelServesMode, macImageModels],
  );
  const availableModels = useMemo(
    () => modelsForMode(mode),
    [mode, modelsForMode],
  );
  const pickerModels = availableModels;
  // Model-availability gate (sc-5947): when the user has no mac-available image model at all,
  // show recommended image-model downloads instead of the studio. `ready` matches the picker
  // across any of its modes; offers come from the full catalog via imageModelUsable,
  // recommended-first. A mode with no compatible installed model stays inside the
  // studio so the user can switch tabs, but renders an empty, actionable picker.
  const modelReady = macImageModels.length > 0;
  const modelOffers = useMemo(
    () => downloadOffersFor(models, imageModelUsable, macCapabilities),
    [models, macCapabilities],
  );
  const modelDownloadJobs = useMemo(
    () => (jobs ?? []).filter((job) => job.type === "model_download"),
    [jobs],
  );
  // When the mode change filters out the current model (e.g. a text-only model is the
  // text default but isn't edit-capable), snap to the first available model so
  // the dropdown's displayed option matches the value actually submitted.
  useEffect(() => {
    // Catalog removal must not silently run saved work on a different model.
    if (model === launchRequest?.recipe?.model && !imageModels.some((item) => item.id === model)) return;
    if (pickerModels.length && !pickerModels.some((item) => item.id === model)) {
      setModel(pickerModels[0].id);
    }
  }, [pickerModels, model, imageModels, launchRequest?.recipe?.model]);
  // Resolve only through the current mode's capability-filtered set. A restored
  // selection can be stale until the snap effect runs; it must never become the
  // effective model for either rendering defaults or submitting a job.
  const selectedModel = availableModels.find((item) => item.id === model);
  // SW-7472: the full-window Prompt Builder returns its prompt into this box (Replace or Append);
  // the studio stays mounted underneath, so every other setting is untouched. Unmounting this
  // studio closes the builder it opened.
  const launchPromptBuilder = usePromptBuilderLaunch({ openPromptBuilder, releasePromptBuilder });
  // An untouched negative draft (null) follows the model's curated default. Authored text,
  // including a deliberately empty or replayed prompt, survives CFG and model changes.
  const defaultNegativeFor = (target) => {
    const text = seedsNegativeInMode(mode) && target?.image?.supportsNegativePrompt !== false ? target?.ui?.defaultNegativePrompt : null;
    return typeof text === "string" ? text : "";
  };
  const negativePrompt = negativePromptDraft ?? defaultNegativeFor(selectedModel);
  // SW-7474: negative phrases are added to the target model's effective negative prompt (sent only
  // where the model takes one) in Replace and Append alike; Replace replaces the positive prompt
  // only. Directive lines for a structured model land in its plain-text tab, which is the box they
  // fill; a structured caption written in the Builder tab stays, and a notice says Generate skips it.
  // SW-7478: a Batch Roulette return carries the prompt batch the builder saved (`batch`). Edit mode
  // ignores it (its batch is a dataset batch with one prompt). Otherwise it becomes the batch list,
  // each prompt keeps its own negative phrases (the batch's `negativePrompts`, SW-7483), which the
  // runner adds to that prompt's job only, leaving the studio's negative box as it was, and it runs
  // (the effect after useImageBatchRun) unless a batch is running or no project is open. The
  // builder turns Generate off in those cases (BatchRoulettePanel); this is the backstop: the list
  // stays as it was and the batch panel says why. A single prompt goes into the prompt box:
  // Text/Character Batch hides that box, so the return ends Batch.
  const [rolledBatchRun, setRolledBatchRun] = useState(0);
  const applyPromptBuilderResult = ({ prompt: built, negative, format, mode: returnMode, batch }, target = selectedModel) => {
    setSubmitError("");
    if (batch) {
      if (mode === "edit_image") return;
      setBatchMode(true);
      if (batchRun?.submitting || !activeProject) return setBatchError("Batch Roulette did not start: a batch is running or no project is open.");
      handleLoadBatch(batch);
      setRolledBatchRun(1);
    } else {
      if (mode !== "edit_image") setBatchMode(false);
      promptEdited.current = true;
      setPrompt((current) => applyBuiltPrompt(current, built, returnMode, format));
      if (format === PROMPT_FORMAT_DIRECTIVES) setPromptMode("plain");
      setBuilderPlainNotice(format === PROMPT_FORMAT_DIRECTIVES);
    }
    if (negative && !batch) setNegativePrompt((draft) => mergeNegativePhrases(draft ?? defaultNegativeFor(target), negative));
  };
  const onPromptBuilderReturn = usePromptBuilderReturn(applyPromptBuilderResult);
  const onOpenPromptBuilder = launchPromptBuilder && promptBuilderSupportsModel(selectedModel)
    ? () => launchPromptBuilder({
      studio: "image",
      studioLabel: "Image Studio",
      model: selectedModel,
      onReturn: onPromptBuilderReturn,
      // Whether this mode runs a Batch Roulette, and the batch list it would replace (batchRoulette.js).
      batch: mode !== "edit_image",
      batchText: batchPromptsText,
    })
    : null;
  // SW-7473: the main-navigation entry's return lands here as a studio launch carrying the model
  // picked with this studio and the builder's result.
  usePromptBuilderStudioLaunch(studioLaunch, "Image", ({ model: launchModel, result }) => {
    if (launchModel) handleModelChange(launchModel);
    applyPromptBuilderResult(result, availableModels.find((item) => item.id === launchModel) ?? selectedModel);
  });
  const selectedModelServesMode = Boolean(selectedModel);
  const tierOptions = useMemo(
    () => nativeTierEligibility(selectedModel, visibleWorkers),
    [selectedModel, visibleWorkers],
  );
  // Qwen-Image 2.1's OFFICIAL prompt rewriters (sc-24113, epic 24107). Two optional, explicitly
  // downloaded checkpoints, and WHICH ONE applies is decided by the request rather than by a
  // picker: references attached ⇒ the editing rewriter, none ⇒ the text-to-image one. The catalog
  // ids mirror `crates/sceneworks-worker/src/qwen_prompt_rewrite.rs`'s `Rewriter::catalog_id`.
  // Name an asset the way the rest of this screen does, for the ordered-reference rail.
  const assetLabelFor = useCallback(
    (id) => editImageAssets.find((asset) => asset.id === id)?.name ?? id,
    [editImageAssets],
  );
  const catalogTextEncoderOptions = selectedModel?.textEncoderOptions ?? [];
  // A replayed/saved authored id remains a real control value even if the refreshed catalog can no
  // longer advertise this surface. Keep it visible and submit it unchanged so the server rejects a
  // stale choice; never make disappearance look like an implicit switch to the model encoder.
  const supportsTextEncoderSelection =
    catalogTextEncoderOptions.length > 0 || Boolean(textEncoderModel);
  const textEncoderOptions =
    catalogTextEncoderOptions.length > 0
      ? catalogTextEncoderOptions
      : [
          {
            id: "default",
            label: "Model encoder (default)",
            description: "Uses the encoder paired with this model.",
            isDefault: true,
          },
        ];
  const defaultTextEncoderId =
    textEncoderOptions.find((option) => option.isDefault)?.id ??
    textEncoderOptions[0]?.id ??
    "default";
  const selectedTextEncoderModel = textEncoderModel ?? defaultTextEncoderId;
  const selectedTextEncoderAvailable = textEncoderOptions.some(
    (option) => option.id === selectedTextEncoderModel,
  );
  const modeLabel =
    mode === "edit_image" ? "Edit" : mode === "character_image" ? "With character" : "Text";
  // Booru-convention prompt hint (sc-10760): non-null for danbooru-tag models (Anima, Illustrious)
  // that declare `ui.promptHint`; rendered under the prompt box with a link into the prompt guide.
  const promptHint = promptHintFor(selectedModel?.ui);
  // Prompt guide for the selected model; fall back to the generic image guide
  // when a model declares none, so the button is always useful (sc-1817).
  const { guideOpen, openGuide, closeGuide, promptGuide } = useStudioPromptGuide(selectedModel, {
    title: "Image Prompt Guide",
    path: "/prompt-guides/generic-image.md",
  });
  // Reference-tuning hints declared by the model (ui.*). InstantID raises the
  // reference-strength default and exposes a second "Identity structure" slider
  // (controlnetConditioningScale); models without these keys (e.g. Kolors) keep the
  // single reference-strength slider at the global default.
  const identityStructure = selectedModel?.ui?.identityStructure;
  // Optional label/range override for the primary reference-strength slider (sc-8278: klein maps it
  // to image-guidance over 1.0–2.5). Absent ⇒ the legacy "Reference strength" 0–1 slider.
  const referenceStrengthCfg = selectedModel?.ui?.referenceStrength;
  // img2img / reference-guided generation (epic 8588 slice A, sc-8593): a `ui.img2img` flag (Krea 2
  // Turbo) — a UI toggle like poseLibrary/multiReference, NOT a `capabilities` value (z-image already
  // uses "image_to_image" for its distinct edit-mode img2img, so a capability gate would collide).
  // Turns the shared "Start from an image" picker double-duty: the same reference can be described into
  // a prompt AND/OR guide the render via a strength slider, without needing the vision captioner.
  // `ui.img2imgStrength` optionally overrides the slider label/range.
  const supportsImg2img = Boolean(selectedModel?.ui?.img2img);
  const img2imgStrengthConfig = selectedModel?.ui?.img2imgStrength ?? null;
  // Krea "text style" control (sc-11878): the `ui.textStyleGain` slider descriptor. Presence gates the
  // control — only Krea (Qwen-Image-family) declares it, so the slider (and advanced.textStyleGain) are
  // Krea-only. Absent ⇒ no slider, no payload key.
  const textStyleGainConfig = selectedModel?.ui?.textStyleGain ?? null;
  const supportsTextStyle = Boolean(textStyleGainConfig);
  // Whether the edit model can outpaint (generate the padded border) — only models that
  // accept an inpaint mask (image_inpaint, SDXL family). Gates the Outpaint fit option.
  const editInpaintCapable = (selectedModel?.capabilities ?? []).includes("image_inpaint");
  // Canonical head angles the model can render from a frontal reference (InstantID).
  const viewAngles = Array.isArray(selectedModel?.ui?.viewAngles) ? selectedModel.ui.viewAngles : null;
  // Whether the model supports the OpenPose pose library (InstantID).
  const poseLibrary = Boolean(selectedModel?.ui?.poseLibrary);
  // Strict-control modes the selected backbone advertises (sc-8245) — canonical-ordered, gated to
  // `ui.controlModes` (the manifest / STRICT_CONTROL_ENGINES `supported_kinds`). Empty ⇒ no strict
  // control ⇒ the panel hides. The control panel surfaces only in text-to-image mode (its conditioning
  // is its own input image / pose, distinct from the edit / character source).
  const controlModes = useMemo(() => supportedControlModes(selectedModel), [selectedModel]);
  const controlScaleConfig = selectedModel?.ui?.controlScale ?? null;
  // Backbones whose pose control rides a registered trained overlay (sc-10165 B4) advertise
  // `ui.controlOverlay` (Krea 2 Turbo); the ControlPanel then shows a self-fetching overlay picker.
  const controlOverlayBaseModel = controlOverlayBaseModelFor(selectedModel);
  // The control type actually in effect: the user's pick when the backbone still supports it, else the
  // first supported mode. Decouples the gating (derived) from the raw state so a backbone switch that
  // strands an unsupported pick degrades gracefully even before the reset effect runs.
  const activeControlMode = controlModes.includes(controlMode) ? controlMode : (controlModes[0] ?? null);
  const showControlPanel = mode === "text_to_image" && controlModes.length > 0;
  const effectiveControlScale =
    typeof controlScale === "number" ? controlScale : controlScaleConfig?.default ?? 0.9;

  // Pose-library + strict-control conditioning, derived once so the single Generate
  // (submit) and the batch run (buildBatchJobRequest) share them (sc-9980). Pose emits one
  // image per selected pose instead of `count` variations; canny/depth carry a control image
  // routed by the preprocess (derive → sourceAssetId) vs passthrough (advanced.controlImage) toggle.
  const usePosePayload =
    (mode === "character_image" && referenceAssetId && poseLibrary) ||
    (showControlPanel && activeControlMode === "pose");
  const posePayload =
    usePosePayload && selectedPoseIds.length
      ? selectedPoseIds
          .map((id) => poseById[id])
          .filter(Boolean)
          .map(poseRecordToPayload)
      : [];
  const controlActive = showControlPanel && Boolean(activeControlMode);
  const controlIsImageMode = controlActive && activeControlMode !== "pose";
  // A saved depth-map asset (Iris-3B, sc-25682) IS a depth control map: it is offered only in depth
  // mode and always rides as the passthrough `advanced.controlImage` — the worker derives the
  // near-bright control image from its raw map (it is never re-estimated as if it were a photo).
  const controlAssetIsDepth =
    activeControlMode === "depth" && depthControlAssets.some((asset) => asset.id === controlImageAssetId);
  const effectiveControlPassthrough = controlImagePassthrough || controlAssetIsDepth;
  const controlPreprocessSourceId =
    controlIsImageMode && !effectiveControlPassthrough && controlImageAssetId ? controlImageAssetId : null;
  const controlPassthroughId =
    controlIsImageMode && effectiveControlPassthrough && controlImageAssetId ? controlImageAssetId : null;

  // Images each resolved-prompt job emits: the pose count when poses are selected (they
  // replace `count` variations), else `count`. Total batch image count feeds the run label
  // and the cardinality cap.
  const batchImagesPerPrompt = posePayload.length || count;
  const batchTotal = datasetBatchMode ? datasetBatchState.items.length : batchJobCount * batchImagesPerPrompt;

  // A pending large-run confirmation is for one specific total — reset it whenever the batch
  // size changes so the user always re-confirms against the current count.
  useEffect(() => {
    setBatchConfirmPending(false);
  }, [batchTotal, setBatchConfirmPending]);
  // Whether the model exposes its built-in prompt upsampler ("Enhance prompt" toggle) — FLUX.2-dev.
  const fixedRecipeSource = Boolean(savedRecipeTierRequest && sourcePrecisionLabel(
    imageModels.find((entry) => entry.id === savedRecipeTierRequest.model),
  ));
  const recipeTierRequest = fixedRecipeSource ? null : savedRecipeTierRequest;
  useEffect(() => {
    if (fixedRecipeSource) setRecipeTierRequest(null);
  }, [fixedRecipeSource]);
  // Quant-tier picker state (sc-8515, generalized). `availableTiers` is the SELECTABLE set — tiers that
  // are installed AND complete on disk, and the ONLY tiers we ever send to the worker (the user's bottom
  // line: never generate off a tier that isn't in the cache). `possibleTiers` is the FULL display set —
  // every tier the model can have, installed or not — so an un-downloaded tier renders disabled rather
  // than silently missing. The picker shows whenever there is MORE THAN ONE possible tier (so a user with
  // one installed tier still sees the others, greyed), provided at least one is actually installed to
  // select.
  const availableTiers = useMemo(
    () => installedTiers(selectedModel, tierOptions),
    [selectedModel, tierOptions],
  );
  // Capability-aware "Auto" default (epic 10721): the highest-fidelity tier that fits this machine's
  // memory. Fed to `defaultTierSelection` as the base when the global quality setting is Auto (the
  // default), so a small model (SANA-Sprint) defaults to bf16 and a heavy one on a small Mac to what
  // fits — instead of a flat q8. `null` memory (probe pending / unavailable) leans to the highest tier;
  // the worker's capability downtier (sc-10733) still clamps a non-explicit pick to what actually fits.
  const hostMemory = useHostMemory();
  const activeBackend = servedBackend(macCapabilities);
  const decoderOptions = useMemo(
    () =>
      macCapabilitiesAuthoritative
        ? (selectedModel?.decoders?.byBackend?.[activeBackend] ?? [])
        : null,
    [selectedModel, activeBackend, macCapabilitiesAuthoritative],
  );
  const showDecoderPicker = Boolean(decoderOptions?.length);
  // A restored alternate selection must survive the window where App still has only its
  // inert fallback. During that window the empty Candle option list is not evidence that the
  // decoder is incompatible, and omitting the selection from a request would silently change
  // the user's run. Native requests remain safe and need not wait for this optional surface.
  const decoderCapabilitiesPending = !macCapabilitiesAuthoritative && decoder !== "native";
  useEffect(() => {
    if (!selectedModel || !macCapabilitiesAuthoritative) return;
    const reconciled = reconcileDecoderSelection(decoder, decoderOptions);
    if (reconciled !== decoder) setDecoder(reconciled);
  }, [decoder, decoderOptions, selectedModel, macCapabilitiesAuthoritative]);
  useEffect(() => {
    if (decoder !== "native" && usePid) {
      setUsePid(false);
    }
  }, [decoder, usePid, setUsePid]);
  // Route-aware prompt enhancement: both native FLUX.2-dev base/edit providers implement it, while
  // Candle's unsupported character/reference aliases, Klein, an unknown backend, and the separate
  // strict-control provider fail closed. `posePayload` is the strict-pose route even when the control
  // panel itself is not open (character recipe replay).
  const promptEnhanceStrictControlActive =
    posePayload.length > 0 ||
    (controlActive && activeControlMode !== "pose") ||
    Boolean(controlPassthroughId || controlOverlayId);
  const promptEnhance = promptEnhancementAvailable({
    model: selectedModel,
    backend: activeBackend,
    mode,
    strictControlActive: promptEnhanceStrictControlActive,
  });
  const unifiedMemoryGb = hostMemoryGbForBackend(hostMemory, activeBackend);
  const autoTier = useMemo(
    () => suggestTier(selectedModel, unifiedMemoryGb, { backend: activeBackend }),
    [selectedModel, unifiedMemoryGb, activeBackend],
  );
  const { quantTier: pickedTier, tierSwitching, handleTierChange: pickTier, tierExplicit: pickedExplicit, tierSuggested, confirmTier } =
    useQuantTierPicker({
      screen: TIER_SCREEN,
      resolvedTier: recipeTierRequest?.tier,
      model,
      selectedModel,
      availableTiers,
      tierOptions,
      autoTier,
      useGenerationQuality: true,
      preferencesHydrated,
    });
  // Keep a replay's exact numeric format, not this user's sticky/default. Unavailable recipes
  // stay blocked until an explicit new pick; no worker or missing artifact can silently change it.
  const quantTier = pickedTier;
  const tierExplicit = Boolean(recipeTierRequest) || pickedExplicit;
  const replayTierUnavailable = recipeTierRequest &&
    (recipeTierRequest.model !== model || !availableTiers.includes(quantTier));
  const handleTierChange = (tier) => {
    if (!availableTiers.includes(tier)) return;
    setRecipeTierRequest(null);
    pickTier(tier);
  };
  const possibleTiers = useMemo(
    () => allPossibleTiers(selectedModel, tierOptions),
    [selectedModel, tierOptions],
  );
  const tierPickerItems = useMemo(
    () => tierPickerOptions(selectedModel, tierOptions),
    [selectedModel, tierOptions],
  );
  const showTierPicker = useMemo(
    () => possibleTiers.length > 1 && availableTiers.length > 0,
    [possibleTiers, availableTiers],
  );
  // Per-model quality floor (sc-10731): the model's minimum-fidelity tier (`minQualityTier`) and whether
  // the CURRENT pick sits below it. The DEFAULT is already clamped up to the floor (defaultTierSelection),
  // so this only fires when the user EXPLICITLY picks a below-floor tier — a deliberate quality/creative
  // choice we HONOR, but flag with a non-blocking advisory (never silently switch their tier).
  const qualityFloor = useMemo(() => modelQualityFloor(selectedModel), [selectedModel]);
  const tierBelowFloor = useMemo(
    () => showTierPicker && isBelowFloor(quantTier, selectedModel),
    [showTierPicker, quantTier, selectedModel],
  );
  // PiD decoder toggle visibility (epic 7840, sc-7851): the model's latent space has a PiD
  // backbone (ui.pid) AND that backbone's PiD checkpoint is installed. Hidden otherwise — for
  // non-eligible models (e.g. SenseNova) and for eligible models whose checkpoint isn't
  // downloaded yet (provisioned by sc-7852), where the worker would no-op to the native VAE.
  const showPidToggle = useMemo(() => pidToggleVisible(selectedModel, models), [selectedModel, models]);
  // Whether the model supports multi-image reference editing (sc-6211) — edit_image mode shows a
  // multi-select reference picker (plural `referenceAssetIds`) instead of the single source picker.
  // FLUX.2-dev only (its DiT sequence-gated chunking keeps the multi-reference edit under 96 GB).
  const multiReference = Boolean(selectedModel?.ui?.multiReference);
  // sc-25908: the model's declared reference cap (`limits.maxReferenceAssets` — 10 for the Qwen
  // Image 2.1 family) on the multi-reference picker, which replaces the source, so the count is
  // exactly the list sent. Null for a model that declares none (FLUX.2-dev): no cap is shown and
  // the enqueue gate stays the only bound, as before.
  // Counted over DISTINCT ids, as the enqueue gate counts them (`qwen_image_2_1_reference_ids`
  // de-duplicates, first occurrence kept) — a restored recipe can carry a repeated id, and blocking a
  // request the API accepts would be a client stricter than the gate.
  const maxStudioReferences = multiReference ? maxReferencesForModel(selectedModel, null) : null;
  let mossEditError = "";
  if (mossEdit) {
    try {
      mossEditWireOptions(mossImageEdit);
      if (!datasetBatchMode) mossEditReferenceIds({ referenceAssetIds });
      mossEditError = mossEditControlsError({ steps: stepsOverride, guidanceScale: guidanceOverride, schedulerShift, max_sequence_length: mossImage.max_sequence_length ?? 4096, training_shift: mossImage.training_shift ?? 1 });
      mossEditError ||= mossAdvancedIssue(mossImageAdvanced, { assets, upscaleEnabled, prompt, prompts: datasetBatchMode ? [] : mossPromptBatch, negativePrompt, count: datasetBatchMode ? 1 : count, width: widthOverride || Number(resolution.split("x")[0]), height: heightOverride || Number(resolution.split("x")[1]), context: mossImage.max_sequence_length ?? 4096 });
      if (!datasetBatchMode && referenceAssetIds.some((id) => !editImageAssets.some((asset) => asset.id === id))) mossEditError = "A MOSS reference is missing from this project. Reacquire that exact slot before editing.";
    } catch (error) { mossEditError = error.message; }
  }
  // Krea-style two-reference edit (epic 10871 P1.3): a model whose `ui.editReferences` adds an optional
  // SECOND source to the single-source edit — any two images, image 1 (required) + image 2 (optional),
  // fixed order. Only in single-source edit mode (never alongside the flat `multiReference`
  // multi-select). Null → the plain single-source edit for every other model/mode.
  const editReferences =
    mode === "edit_image" && !multiReference ? (selectedModel?.ui?.editReferences ?? null) : null;
  // The ordered [image1, image2] pair, sent as `referenceAssetIds` when a second image is chosen;
  // null → the single `sourceAssetId` path. Image 1 is required too (a second image with no first is
  // meaningless).
  const editSecondPair =
    editReferences && sourceAssetId && editSecondAssetId ? [sourceAssetId, editSecondAssetId] : null;
  // Drop a stale second-image selection when the two-reference edit surface goes away (model/mode
  // change), so it can never leak into a payload for a model that doesn't support it.
  useEffect(() => {
    if (!editReferences) {
      setEditSecondAssetId("");
    }
  }, [editReferences]);
  // Served per-model feature gating: disable controls the selected model can't run on the active
  // backend.
  const macEditBlock = modelFeatureBlock(selectedModel, macCapabilities, "edit");
  const macReferenceBlock = modelFeatureBlock(selectedModel, macCapabilities, "reference");
  const macPoseBlock = modelFeatureBlock(selectedModel, macCapabilities, "pose");
  const macActiveModeBlock = (() => {
    if (mode === "edit_image") return macEditBlock;
    if (mode === "character_image") return macReferenceBlock;
    return null;
  })();
  const macModeTabBlock = (value) => {
    if (!platformGating || value === mode || modelsForMode(value).length) return null;
    return {
      blocked: true,
      text:
        activeGatingBackend(macCapabilities) === "candle"
          ? "No available model supports this mode on this platform."
          : "No available Mac model supports this mode.",
    };
  };
  // Variation slider spec (FLUX / Qwen). When declared, the model exposes a
  // trueCfgScale knob alongside (FLUX) or instead of (Qwen, via hideReferenceStrength)
  // the IP-Adapter reference-strength slider (sc-2017).
  const variationStrength = selectedModel?.ui?.variationStrength;
  const hideReferenceStrength = Boolean(selectedModel?.ui?.hideReferenceStrength);
  // Structured JSON-caption surface (Ideogram 4, epic 4725). When the model
  // declares `structuredPrompt`, the prompt hero swaps the plain textarea for the
  // builder and the engine receives the canonically-ordered JSON caption string.
  const structuredPromptModel = Boolean(selectedModel?.structuredPrompt);
  // Booru-tag models (Anima, Illustrious) declare `captionStyle: "tags"` — they are trained on
  // comma-separated tags, and their own promptHint warns that "a plain sentence renders low-effort
  // art". Every Style Catalog entry is a 600–900-char English prose paragraph, so the axis does not
  // fit them and the picker is hidden.
  //
  // The gate is DERIVED, never a state clear. Two reasons:
  //  - The user's pick survives passing through a tag model and comes back when they switch to a
  //    prose model, matching how the picker behaves across every other model change.
  //  - A render-time gate covers the paths a [model]-effect clear cannot: a localStorage restore and
  //    a recipe replay both seed styleId with no model change, and on a fresh mount `selectedModel`
  //    is briefly undefined while the catalog resolves (sc-11962 / sc-12034).
  // Downstream consumers read `effectiveStyleId`, so the axis cannot leak into a submit.
  const tagConventionModel = selectedModel?.captionStyle === "tags";
  const styleAxisAvailable = !tagConventionModel;
  const effectiveStyleId = styleAxisAvailable ? styleId : null;
  const appearance = useAppearance({ model: selectedModel, initial: saved.appearance, enabled: styleAxisAvailable && !structuredPromptModel && !(mossEdit && (mossImageAdvanced?.positive || mossImageAdvanced?.negative || mossImageAdvanced?.negativePrompts?.length)), prompt });
  const { setSelection: setAppearance } = appearance;
  // sc-13366: when a style is selected, replace the generic scene/character suggestion pills with a
  // single hint pill carrying that style's tailored subject prompt (styleThumbnailPrompts.json) — a
  // strong, style-fitting starting point. Falls back to the normal suggestions with no style.
  const styleHint = styleHintForId(effectiveStyleId);
  const suggestions = styleHint
    ? [styleHint]
    : mode === "character_image"
      ? characterSuggestions
      : sceneSuggestions;
  const captionValidation = useMemo(
    () => (structuredPromptModel ? validateCaption(caption, { plainText: prompt }) : null),
    [structuredPromptModel, caption, prompt],
  );
  // Structured mode is active when a structured model is selected and the user
  // isn't in the plain-text fallback tab.
  const structuredActive = structuredPromptModel && promptMode !== "plain";
  // A non-empty caption: at least a high-level description, a background, or one
  // element carrying content — guards Generate against the empty-but-valid skeleton.
  // `captionFilled` reads the caption in any tab (SW-7474's plain-text notice needs it there).
  const captionFilled = useMemo(() => {
    const cd = caption?.compositional_deconstruction ?? {};
    if (String(caption?.high_level_description ?? "").trim()) return true;
    if (String(cd.background ?? "").trim()) return true;
    return (Array.isArray(cd.elements) ? cd.elements : []).some(
      (el) => (el?.desc && String(el.desc).trim()) || (el?.type === "text" && el?.text && String(el.text).trim()),
    );
  }, [caption]);
  const captionHasContent = Boolean(structuredActive) && captionFilled;
  // Reset the reference tuning to the selected model's declared defaults whenever the
  // model changes, so InstantID starts at its tuned 0.8/0.8 and Kolors at 0.6, and the
  // view angle never carries over to a model that doesn't support it.
  //
  // Tracks the PREVIOUS model VALUE rather than a one-shot bool (sc-11962): a one-shot is
  // consumed on the mount pass, so a later async model "snap" (catalog arriving) would be
  // mistaken for a user model change and reset the restored tuning. Keying on the actual
  // value means an async catalog that leaves the model unchanged never fires the reset.
  // Seeded from the model when restoring (so the restored tuning survives mount) and null
  // otherwise (so a fresh mount still gets the model's declared defaults). `skip*` stays
  // for the recipe path, which sets the model AND the tuning together.
  const skipReferenceTuningReset = useRef(false);
  const referenceTuningModel = useRef(saved.ipAdapterScale != null ? model : null);
  // One declared-default policy for a model switch and the first late catalog resolution.
  // The effects retain their distinct ownership/skip gates and model-only transient resets.
  const applyDeclaredReferenceDefaults = useCallback((ui) => {
    setIpAdapterScale(typeof ui.referenceStrengthDefault === "number" ? ui.referenceStrengthDefault : 0.6);
    setControlnetScale(typeof ui.identityStructure?.default === "number" ? ui.identityStructure.default : 0.8);
    setTrueCfgScale(typeof ui.variationStrength?.default === "number" ? ui.variationStrength.default : 4.0);
    setControlScale(typeof ui.controlScale?.default === "number" ? ui.controlScale.default : null);
    setTextStyleGain(typeof ui.textStyleGain?.default === "number" ? ui.textStyleGain.default : 1.0);
  }, [setControlScale]);
  useEffect(() => {
    if (referenceTuningModel.current === model) {
      return;
    }
    referenceTuningModel.current = model;
    if (skipReferenceTuningReset.current) {
      skipReferenceTuningReset.current = false;
      return;
    }
    const ui = imageModels.find((item) => item.id === model)?.ui ?? {};
    applyDeclaredReferenceDefaults(ui);
    setViewAngle("");
    setSelectedPoseIds([]);
    setWorkflowPoses([]);
    setPoseLibraryReplayOpen(false);
    // Re-gate the strict-control panel to the new backbone: snap the control type to a supported mode
    // (an unsupported pick — e.g. canny on a pose-only backbone — resets to the first supported one),
    // reset the control-scale to the model's manifest default, and clear a stale control image.
    const nextModes = supportedControlModes(imageModels.find((item) => item.id === model));
    setControlMode((current) => (nextModes.includes(current) ? current : nextModes[0] ?? "pose"));
    setControlImageAssetId("");
    setControlImagePassthrough(false);
    // Clear a stale overlay pick so an id trained for a different backbone can't leak into a submit
    // (sc-10165 B4); the picker re-fetches for the new backbone.
    setControlOverlayId(null);
    // Model identity owns this reset; a catalog refresh must not erase in-progress tuning.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model]);
  // sc-12034: On a FRESH mount (no restored snapshot) whose model catalog arrives AFTER mount, the
  // reset effect above ran once with an empty `ui` (the catalog hadn't surfaced the model yet) and
  // settled the reference-tuning knobs at the model-agnostic fallbacks (0.6 / 0.8 / 4.0). Because
  // the fallback model id is a valid installed model that never changes, `model` never changes and
  // that effect never re-fires — so the model's DECLARED defaults are never applied. Re-apply them
  // ONCE, the first time the selected model actually resolves in the catalog.
  //
  // Fresh-mount ONLY: a restored snapshot seeds this disarmed (its tuning is authoritative and must
  // survive, mirroring the `referenceTuningModel` seed above), and the recipe path disarms it too
  // (it injects its own tuning). Mirrors the declared-default writes above; the clears
  // (viewAngle / poses / control image) are omitted because on a fresh mount they are already at
  // their initial values and the model never changed, so there is nothing stale to clear.
  const referenceTuningDeclaredArmed = useRef(saved.ipAdapterScale == null);
  useEffect(() => {
    if (!referenceTuningDeclaredArmed.current) {
      return;
    }
    const resolved = imageModels.find((item) => item.id === model);
    if (!resolved) {
      return; // Catalog hasn't surfaced this model yet — wait for it to arrive.
    }
    referenceTuningDeclaredArmed.current = false;
    if (skipReferenceTuningReset.current) {
      // A recipe/preset injection is applying its own tuning in this same commit — don't override it.
      return;
    }
    const ui = resolved.ui ?? {};
    applyDeclaredReferenceDefaults(ui);
  }, [model, imageModels, applyDeclaredReferenceDefaults]);
  // Approved reference images for the selected character (the IP-Adapter identity
  // source). Resolve the full asset from the catalog so thumbnails render even when
  // the character payload only carries assetIds.
  const characterReferences = useMemo(() => {
    const character = characters.find((item) => item.id === characterId);
    return (character?.approvedReferences ?? []).map((reference) => ({
      assetId: reference.assetId,
      role: reference.role ?? null,
      asset: reference.asset ?? assets.find((item) => item.id === reference.assetId) ?? null,
    }));
  }, [characters, characterId, assets]);
  // Keep the selected reference valid: default to the first approved reference when
  // none is chosen or the current one no longer belongs to this character.
  useEffect(() => {
    if (mode !== "character_image" || (isFlux3ImageModel(selectedModel) && orderedCharacterReferences)) {
      return;
    }
    if (characterReferences.some((reference) => reference.assetId === referenceAssetId)) {
      return;
    }
    changeReferenceAssetId(characterReferences[0]?.assetId ?? "", false);
  }, [mode, model, selectedModel, orderedCharacterReferences, characterReferences, referenceAssetId, changeReferenceAssetId]);
  // Seed a character-appropriate default prompt when entering character mode, unless
  // the user has already typed/picked their own. The generic text-to-image default
  // ("neon street at midnight") makes no sense for character variations.
  useEffect(() => {
    if (mode !== "character_image" || !characterId || promptEdited.current) {
      return;
    }
    const character = characters.find((item) => item.id === characterId);
    if (character) {
      setPrompt(defaultCharacterPrompt(character));
    }
  }, [mode, characterId, characters]);
  // Seed the model's booru quality prefix (`ui.defaultPrompt`) into an UNEDITED prompt box in
  // text-to-image (sc-10760). Anima/Illustrious are danbooru-tag models that render low-effort art from a
  // bare sentence; opening with `masterpiece, best quality,` and building on it is what their model cards
  // recommend. Mirrors the character-mode prompt seed: only when `!promptEdited`, so it replaces the
  // throwaway scene default, never the user's own wording. A model WITHOUT a defaultPrompt restores the
  // generic scene default, so a stale prefix never lingers after switching to a non-booru model.
  useEffect(() => {
    if (mode !== "text_to_image" || promptEdited.current) {
      return;
    }
    const ui = imageModels.find((item) => item.id === model)?.ui ?? {};
    setPrompt(promptSeedFor(ui));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, model]);
  // The model's advertised buckets, MEMORY-GATED for this host (sc-13959): a resolution above the
  // historical 1536² ceiling is hidden when its predicted peak won't fit `unifiedMemoryGb` (unified
  // memory on a Mac / GPU VRAM off Mac) on the active backend — so a 48 GB Mac isn't offered a 2048²
  // that OOMs while a 128 GB Mac gets the full range. A no-op for ≤1536²-only models, an unknown
  // memory reading, and models with no declared memory floor (see resolutionMemory.js). The
  // downstream snap/default effects keep the selection valid within the gated list.
  const resolutionOptions = useMemo(() => {
    const ladder = selectedModel?.limits?.resolutions?.length
      ? selectedModel.limits.resolutions
      : DEFAULT_RESOLUTION_OPTIONS;
    // A declared area ceiling (`limits.maxPixels`, which the image API refuses above) also bounds
    // every preset consumer — the reference snap and batch `[WxH]` directives read this list.
    const maxPixels = Number(selectedModel?.limits?.maxPixels);
    const capped = Number.isInteger(maxPixels) && maxPixels > 0
      ? ladder.filter((value) => {
          const size = parseResolution(value);
          return !size || size.width * size.height <= maxPixels;
        })
      : ladder;
    const declared = capped.length > 0 ? capped : ladder;
    const gated = fitsResolutionOptions(selectedModel, declared, unifiedMemoryGb, {
      backend: activeBackend,
      tier: quantTier,
    });
    // Never collapse to an empty picker: if the gate somehow trims everything (it never trims
    // ≤1536², so this is defensive), fall back to the declared list.
    return gated.length > 0 ? gated : declared;
  }, [selectedModel, unifiedMemoryGb, activeBackend, quantTier]);
  // The ratio + megapixel picker's envelope: this model's grid, side bounds and megapixel ceiling,
  // the ceiling being the largest preset it OFFERS on this host (the memory-gated list above).
  const sizeEnvelope = useMemo(
    () => resolutionEnvelope(selectedModel, resolutionOptions),
    [selectedModel, resolutionOptions],
  );
  // The size picker's last request, and the Megapixels it shows: batch `[W:H]` prompts render at it.
  // Saved with the draft: a side-capped `resolution` alone would restore a smaller batch.
  const [sizeRequest, setSizeRequest] = useState(saved.sizeRequest ?? null);
  const batchMegapixels = selectedMegapixels(sizeRequest, resolution, sizeEnvelope);
  // Accepting a size the prompt expander/rewriter proposes. Width/Height overrides outrank the
  // Aspect preset, so a preset must clear them or the accepted size would silently not render; a
  // size that is not a preset lands in the override fields instead (mirrors Simple Studio).
  const handleApplyProposedSize = (value) => {
    if (typeof value !== "string" || !value) return;
    if (resolutionOptions.includes(value) || resolutionFitsEnvelope(value, sizeEnvelope)) {
      handleResolutionChange(value);
      setWidthOverride("");
      setHeightOverride("");
      return;
    }
    const match = /^(\d+)x(\d+)$/.exec(value.trim());
    if (!match) return;
    setReferenceDimensionIntent(null);
    setWidthOverride(match[1]);
    setHeightOverride(match[2]);
    setSettingsTab("sampling");
  };
  // Reference-image auto-preset (sc-8109, epic 8102): when a captioning reference
  // image's natural dimensions become known, snap the resolution picker to whichever
  // option best matches its aspect ratio. The caption's bboxes are normalized 0–1000
  // to the FRAME, so a reference grounded for (say) 4:5 but rendered at 16:9 comes out
  // wrong-shaped — matching the aspect keeps the captured composition valid. This is a
  // plain seam: the reference-image upload handler (the picker UI itself lands in
  // sc-8108) calls onReferenceImageLoaded(width, height) once the image has loaded.
  // setResolution still leaves the picker fully user-overridable.
  const onReferenceImageLoaded = useCallback(
    (referenceWidth, referenceHeight) => {
      const match = pickClosestResolution(referenceWidth, referenceHeight, resolutionOptions);
      if (match) setResolution(match);
      return match;
    },
    [resolutionOptions],
  );
  // The reference snap's dedupe key, shared with the describe picker. It names which model's option
  // UNIVERSE we are in — deliberately the DECLARED buckets, not the memory-gated `resolutionOptions`
  // above. The gate also varies with the picked quant tier (sc-16020), and a tier switch re-snapping
  // over the user's Aspect is the very clobber sc-18255 fixes. If the gate ever trims the selected
  // bucket, the validity effect below re-picks it. A VALUE, not an identity: `selectedModel`'s
  // identity churns on every model-catalog refetch (see useReferenceAspectSnap).
  const resolutionSnapKey = useMemo(
    () => resolutionUniverseKey(selectedModel, DEFAULT_RESOLUTION_OPTIONS),
    [selectedModel],
  );
  // Auto-preset the Aspect from the picked img2img reference (sc-10195), through the same guarded
  // hook the describe picker uses. Gated on the SAME condition that renders the tile (below), because
  // `img2imgReferenceAssetId` is never cleared on a model or mode change: without the gate, a
  // reference armed on Krea would keep steering the Aspect on a model that has no img2img panel at
  // all. This rides `enabled`, NOT an emptied id — an emptied id re-arms the snap, which would
  // re-clobber the Aspect on a mode round-trip (Text → Edit → Text with the reference still armed).
  const img2imgSnapEligible = supportsImg2img && mode === "text_to_image";
  useReferenceAspectSnap({
    referenceId: img2imgReferenceAssetId,
    assets: editImageAssets,
    onReferenceImageLoaded,
    snapKey: resolutionSnapKey,
    enabled: img2imgSnapEligible,
  });
  // Model changes are already keyed by resolutionSnapKey, including a launch that sets
  // its target model and source together. Keep the request valid while that model settles.
  const editAspectScope = JSON.stringify([activeProject?.id, launchRequest?.id]);
  const firstEditImageId = (mossEdit || multiReference ? referenceAssetIds[0] : sourceAssetId) ?? "";
  const onEditImageLoaded = useCallback((referenceWidth, referenceHeight) => {
    if (onReferenceImageLoaded(referenceWidth, referenceHeight)) {
      setWidthOverride("");
      setHeightOverride("");
      setReferenceDimensionIntent(null);
    }
  }, [onReferenceImageLoaded]);
  // Only an explicit first-image selection requests a snap. Restored project/recipe geometry
  // stays authoritative; the shared probe also guards refreshes and superseded selections.
  useReferenceAspectSnap({
    referenceId: editAspectPick?.referenceId ?? "",
    assets: editImageAssets,
    onReferenceImageLoaded: onEditImageLoaded,
    snapKey: `${resolutionSnapKey}|${editAspectPick?.scopeKey ?? ""}`,
    enabled: mode === "edit_image" && !datasetBatchMode &&
      editAspectPick?.scopeKey === editAspectScope && editAspectPick?.referenceId === firstEditImageId,
  });
  // Sampler / scheduler menus declared by the model, gated to the ACTIVE backend
  // (epic 7114 P5): `macGatingActive` is the worker `mlx_required` master switch, so
  // it picks the manifest's `mlx.limits` override on Mac/MLX and the `candle.limits`
  // override on the Windows/Linux candle build (a model exposes the curated menu
  // only on candle; SDXL only on MLX). The advanced panel hides the dropdowns when
  // the menu has fewer than 2 options (epic 1753 §7.4).
  const { samplerOptions, schedulerOptions, samplerDefault, schedulerDefault } = useSamplerControls(selectedModel, activeBackend, { sampler, scheduler, setSampler, setScheduler, emptyValue: "default" });
  // A new 8-step selection starts from Euler on the model's scheduler, whatever ordinary sampling used;
  // leaving 8-step puts the ordinary choices back.
  const selectMossAcceleration = (acceleration) => {
    const wasEightStep = mossEightStep(mossImage);
    const eightStep = mossEightStep({ acceleration });
    if (eightStep && !wasEightStep) {
      setMossOrdinarySampling({ sampler, scheduler });
      setSampler("euler");
      setScheduler(schedulerDefault);
    } else if (wasEightStep && !eightStep && mossOrdinarySampling) {
      setSampler(mossOrdinarySampling.sampler);
      setScheduler(mossOrdinarySampling.scheduler);
      setMossOrdinarySampling(null);
    }
    setMossField("acceleration", acceleration);
  };

  const guidanceMethodOptions = useMemo(
    () => guidanceMethodOptionsFromModel(selectedModel, activeBackend),
    [selectedModel, activeBackend],
  );

  const showGuidanceMethodPicker = guidanceMethodOptions.length > 1;
  // Which generation axes the selected engine actually has, declared in the manifest `image`
  // sub-block (sc-15299) — the image-lane sibling of the `video` block sc-8445 added for Krea
  // Realtime, and of `audio.supportsGuidance` / `audio.supportsNegativePrompt`. Neither an id check
  // nor an engine link: the catalog says it, mirroring the engine descriptor's own
  // `Capabilities { supports_guidance, supports_negative_prompt }` that the worker's
  // `resolve_guidance` / `resolve_negative_prompt` already gate on (image_jobs/base.rs) — a
  // guidance-distilled engine drops both on the floor, so offering them is a knob that does nothing.
  //
  // ⚠️ ABSENT MEANS TRUE, the same polarity as `video` and the OPPOSITE of `audio`. Most image
  // engines take both a CFG scale and a negative prompt and declare nothing, so `!== false` is what
  // keeps them byte-identical to their pre-sc-15299 behaviour; only an engine that genuinely lacks
  // the axis declares it false.
  //
  // HIDDEN, not disabled: the Wan Lightning precedent in Video Studio DISABLES Steps/Guidance
  // because that inertness is TRANSIENT (turn Lightning off and the control works again). A missing
  // axis is permanent for the model, so a forever-dead input is just clutter — Audio Studio hides
  // these two for the same reason (`showGuidance` / `showNegative`).
  const supportsGuidance = selectedModel?.image?.supportsGuidance !== false;
  const supportsNegativePrompt = selectedModel?.image?.supportsNegativePrompt !== false;
  // SW-7100: a fixed step count (hardMinSteps === hardMaxSteps) is no control at all — the Steps field
  // is hidden and a stale override (a replayed recipe, another model's sticky value) is never sent.
  const stepsFixed = fixedStepsForModel(selectedModel) != null;
  // sc-25681: the remaining declared sampling controls. A schedule-shift axis without a scheduler
  // menu shows the Schedule shift control on its own; the CFG interval is disabled (and not sent)
  // while CFG is off, exactly like the CFG-bound negative prompt; the caption-overflow menu only
  // appears for a model that offers policies.
  const supportsSchedulerShift = selectedModel?.image?.supportsSchedulerShift === true;
  // `null` = no explicit value yet (a fresh workspace, or a recipe that recorded none): the model's
  // own default, which for a shift-axis model (Iris-3B) is its checkpoint's flow shift — not the
  // historical blanket 3.0, which would be SENT for it and silently change the schedule.
  // Old drafts stored a blanket shift even when the default scheduler ignored it. Only an
  // explicit edit, a legacy curated scheduler, or the old standalone axis makes that value apply.
  const shiftOverrideApplies = schedulerShiftExplicit || (supportsSchedulerShift && ["iris", "moss_image"].includes(selectedModel?.family)) || Boolean(scheduler && scheduler !== "default");
  const schedulerShiftToSend = selectedModel?.image?.supportsSchedulerShift !== false && shiftOverrideApplies ? schedulerShift ?? selectedModel?.defaults?.schedulerShift : null;
  const effectiveSchedulerShift = schedulerShiftToSend ?? "";
  const showSchedulerShift = true;
  const supportsCfgInterval = supportsGuidance && selectedModel?.image?.supportsCfgInterval;
  const cfgIntervalDisabled = guidanceIsOff(selectedModel, guidanceOverride);
  const { interval: resolvedCfgInterval, error: cfgIntervalError } = resolveCfgInterval({
    model: supportsGuidance ? selectedModel : null,
    text: cfgInterval,
    guidanceOverride,
  });
  const captionOverflowChoices = selectedModel?.image?.captionOverflowPolicies ?? [];
  const showH3ImageSampler = supportsH3ImageSampler(selectedModel);
  const { block: outgoingH3ImageSampler, error: h3ImageSamplerError } = resolveH3ImageSampler({
    model: selectedModel,
    options: h3ImageSampler,
  });
  const { block: outgoingLossyAttention, error: lossyAttentionError } = resolveLossyAttention({
    backend: activeBackend,
    model: selectedModel,
    options: lossyAttention,
  });
  const pagCapability = supportsPag(selectedModel) && !(mossDmd && mossFlowSampling(mossImage)) ? selectedModel.pag : null;
  const { block: outgoingPag, error: pagError } = resolvePag({
    model: pagCapability ? selectedModel : null,
    options: pag,
  });
  const outgoingCaptionOverflow = captionOverflowChoices.includes(captionOverflow)
    ? captionOverflow
    : "default";
  const hiresFixModelCapable = Boolean(
    supportsImg2img || selectedModel?.family === "sdxl",
  );
  const hiresFixAccelerationBlocked =
    hiresFixUnsupported(selectedModel) ||
    ["lightning", "lcm", "hyper"].includes(sampler);
  const hiresFixInputBlocked =
    Boolean(img2imgReferenceAssetId) ||
    posePayload.length > 0 ||
    Boolean(controlPreprocessSourceId) ||
    Boolean(controlPassthroughId) ||
    (multiPhaseEnabled && modelSupportsMultiPhase(selectedModel));
  const hiresFixAvailable =
    mode === "text_to_image" && hiresFixModelCapable && !hiresFixAccelerationBlocked;
  const hiresFixDisabled =
    !hiresFixAvailable || usePid || hiresFixInputBlocked;
  const hiresFixDisabledReason = !hiresFixModelCapable
    ? "The selected model does not support the img2img second pass required by Hires.fix."
    : mode !== "text_to_image"
      ? "Hires.fix is only available for text-to-image generation."
      : hiresFixAccelerationBlocked
        ? "Lightning, LCM, and Hyper samplers do not accept the required img2img second pass."
        : usePid
          ? "Disable PiD before enabling Hires.fix."
          : hiresFixInputBlocked
            ? "Remove the starting image, strict control, or multi-phase denoise before enabling Hires.fix."
            : undefined;
  useEffect(() => {
    // Keep restored state while the model catalog is still loading. Once the selected model is
    // resolved, incompatible modes/samplers/inputs turn the option off instead of submitting a
    // payload the worker must reject.
    if (
      hiresFixEnabled &&
      selectedModel &&
      (!hiresFixAvailable || hiresFixInputBlocked)
    ) {
      setHiresFixEnabled(false);
    }
  }, [
    hiresFixEnabled,
    selectedModel,
    hiresFixAvailable,
    hiresFixInputBlocked,
  ]);
  const advancedDefaultsModel = useRef(model);
  const skipAdvancedDefaultsReset = useRef(false);

  useEffect(() => {
    if (advancedDefaultsModel.current === model) {
      return;
    }
    const previousModel = advancedDefaultsModel.current;
    advancedDefaultsModel.current = model;
    if (skipAdvancedDefaultsReset.current) {
      skipAdvancedDefaultsReset.current = false;
      return;
    }
    if (mossEdit && isMossImage(imageModels.find((entry) => entry.id === previousModel) ?? previousModel)) return;
    setMossImage(mossDefaults());
    setMossDmdSteps(8);
    setMossOrdinarySampling(null);
    setSampler(samplerDefault);
    setScheduler(schedulerDefault);
    setSchedulerShift(mossEdit ? 5 : null);
    setCfgInterval("");
    setCaptionOverflow("default");
    setH3ImageSampler(h3ImageSamplerDefaults());
    setPag(pagDefaults());
    setNag(nagDefaults());
    setLowResStart(lowResStartDefaults());
    setChainedDenoisePasses(chainedDenoisePassesDefaults());
    setGuidanceMethod(
      preferredOption(guidanceMethodDefaultFromModel(selectedModel), guidanceMethodOptions, [], { empty: "default" }),
    );
    setStepsOverride("");
    setGuidanceOverride("");
  }, [model, imageModels, resolutionOptions, samplerOptions, schedulerOptions, samplerDefault, schedulerDefault, guidanceMethodOptions, selectedModel, mossEdit, setMossImage, setMossDmdSteps, setMossOrdinarySampling, setSampler, setScheduler, setSchedulerShift, setStepsOverride, setGuidanceOverride]);
  useMossImageTransition({
    model,
    selectedModel,
    mossEditTransition,
  mossEdit,
  mossImage,
  resolution,
  stepsOverride,
  guidanceOverride,
  schedulerShift,
  negativePrompt,
  widthOverride,
  heightOverride,
  setResolution,
  setStepsOverride,
  setGuidanceOverride,
  setSchedulerShift,
  setWidthOverride,
  setHeightOverride,
  setMossImageEdit,
  setMossImage,
  setNegativePrompt
  });

  // Snap the guidance method back to "cfg" when the current choice isn't honored by
  // the active backend for this model (e.g. switching off the SDXL family drops
  // CFG++) — the N3 guard at the UI layer, so an unsupported method is never sent.
  useEffect(() => {
    if (!selectedModel) {
      return;
    }
    if (guidanceMethodOptions.includes(guidanceMethod)) {
      return;
    }
    setGuidanceMethod(
      preferredOption(guidanceMethodDefaultFromModel(selectedModel), guidanceMethodOptions, [], { empty: "default" }),
    );
  }, [guidanceMethodOptions, guidanceMethod, selectedModel]);
  // A sticky or replayed `true` must not survive a route change that hides the control. This keeps
  // visible state, persisted state, and the submit-time gate aligned instead of silently carrying an
  // old request into a backend/model that will reject it.
  useEffect(() => {
    if (!promptEnhance && enhancePrompt) {
      setEnhancePrompt(false);
    }
  }, [enhancePrompt, promptEnhance]);
  // Preserve resolution across models; if the new model cannot render it (above its megapixel
  // ceiling, outside its side bounds, off its declared grid, or not its one fixed size), keep the
  // aspect ratio and refit the size into the model's envelope instead of resetting the
  // composition to the model default.
  // Guard on a resolved model (sc-11962): before the catalog loads `resolutionOptions`
  // falls back to DEFAULT_RESOLUTION_OPTIONS, so an un-guarded snap would revert a
  // restored model-specific resolution (e.g. 1536x1536) during restart-restore.
  //
  // Exception: a FLUX 3 automatic-reference-sized recipe records the reference plan's
  // resolved canvas (for example 80x64), not a user aspect choice. Snapping that value to
  // the closest bucket would silently change the requested composition, and the automatic
  // intent already owns the emitted axes. Fall back to the model's preferred bucket there.
  useEffect(() => {
    if (!selectedModel) {
      return;
    }
    if (resolutionOptions.includes(resolution)) {
      return;
    }
    const autoReferenceIntent = referenceDimensionIntent?.model === model &&
      referenceDimensionIntent?.mode === mode &&
      (referenceDimensionIntent.width === null || referenceDimensionIntent.height === null);
    // An automatic-reference canvas is never a user size choice, even when it happens to fit.
    if (!autoReferenceIntent && resolutionFitsEnvelope(resolution, sizeEnvelope)) {
      return;
    }
    setResolution(
      (!autoReferenceIntent && fitResolutionToEnvelope(resolution, sizeEnvelope))
        || preferredResolution(selectedModel, resolutionOptions),
    );
  }, [resolutionOptions, sizeEnvelope, resolution, selectedModel, referenceDimensionIntent, model, mode]);
  // Keep the selected quant tier valid for the active model (sc-8515). When the current tier is
  // still installed for this model, leave it; otherwise snap to the model's default selection
  // (sticky-for-this-(screen,model) → declared default → q8 base → q4 → first installed). Clears "" when
  // no tier is installed / the model has no matrix, so a stale tier never leaks into the payload.
  // The sticky rung (sc-10727) is read straight from the persistent per-(screen,model) store, so it
  // survives restarts and is honored above the base default whenever that tier is still installed.
  // Keyed on `model` (not `selectedModel`) plus the installed-tier list so a catalog refresh that
  // newly installs a second tier re-derives the default without churning on every render.
  const {
    availablePresets,
    selectedPreset,
    selectedPresetId,
    setSelectedPresetId,
    availableGeneralPresets,
    generalStack,
    generalStackIds,
    toggleGeneralPreset,
    presetPromptParts,
    presetLoraDetails,
    presetValidationResult,
    localJobs,
    selectedLoraIds,
    setSelectedLoraIds,
    loraWeights,
    setLoraWeights,
    compatibleLoras,
    selectedLoras,
    userSelectedLoraCount,
    selectedLoraValidationResult,
    loraEmptyMessage,
    toggleLora,
    effectiveLoraWeight,
    setLoraWeight,
  } = useGenerationStudio({
    mode,
    presets,
    selectedModel,
    loras,
    models: imageModels,
    model,
    setModel,
    fallbackModelId: "z_image_turbo",
    preserveMissingModel: model === launchRequest?.recipe?.model,
    characters,
    characterId,
    setCharacterId: changeCharacterId,
    setCharacterLookId,
    assets,
    latestAssets,
    trackedLocalJobs,
    initialPresetId: saved.selectedPresetId ?? null,
    advancedOpen: loraIssueRevealed,
    setAdvancedOpen: revealLoraIssue,
    initialSelectedLoraIds: saved.selectedLoraIds ?? [],
    initialLoraWeights: saved.loraWeights ?? {},
    initialGeneralStackIds: saved.generalStackIds ?? [],
    carryRefModPresets: true,
  });
  const incompatibleLoraCount = selectedLoraValidationResult.incompatible.length;
  useEffect(() => {
    if (!incompatibleLoraCount) setLoraIssueRevealed(false);
  }, [incompatibleLoraCount]);

  // The effective generation inputs once the general-preset stack is folded in (epic 11949).
  // The live preview shows exactly this; a client-authoritative submit sends it (Phase 5).
  const composedStack = useMemo(
    () =>
      composePreset({
        base: selectedPreset,
        generalStack,
        userText: prompt,
        userNegative: negativePrompt,
        resolutionOptions,
      }),
    [selectedPreset, generalStack, prompt, negativePrompt, resolutionOptions],
  );
  if (mossEdit && !mossEditError) mossEditError = mossPositivePromptIssue(mossImageAdvanced, {
    prompt, prompts: datasetBatchMode ? [] : mossPromptBatch,
    effectivePrompt: composeImageJobPrompt({ promptToSend: composedStack.prompt, sendStructured: false, styleText: styleTextForId(effectiveStyleId), appearance: appearance.selection, model: selectedModel }).prompt,
  });
  const stackAddsNegative = generalStack.some((preset) => Boolean(preset?.defaults?.negativePrompt));
  const stackAddsCount = generalStack.some((preset) => Number.isFinite(Number(preset?.defaults?.count)));

  // ---- Krea-style image edit LoRA (epic 10871, P4.1) ----
  // The Krea 2 edit surface REQUIRES a dual-conditioning `image_edit` LoRA (R5) that the base
  // can't edit without. We MANAGE it for the user — no manual LoRA picking — rather than leave it
  // in the picker: auto-applied to the payload when installed, or surfaced as a one-click download
  // when not. `findModelEditLora` returns null for edit models that need no such LoRA (Qwen-Image-
  // Edit, FLUX.2), so this whole block is inert for them.
  const editLora = useMemo(
    () => (mode === "edit_image" ? findModelEditLora(loras, selectedModel) : null),
    [mode, loras, selectedModel],
  );
  const editLoraInstalled = loraIsInstalled(editLora);
  // The managed LoRA is applied automatically; hide it from the manual picker so it isn't
  // double-shown or accidentally toggled. Still deduped at payload time in case a saved selection
  // carries it.
  const managedEditLoraId = editLora && editLoraInstalled ? editLora.id : null;
  const editLoraRequiredMissing = Boolean(editLora) && !editLoraInstalled;
  const [editLoraDownloadRequested, setEditLoraDownloadRequested] = useState(false);
  // Clear the transient "requested" state once the download lands (installState flips) or the
  // edit LoRA leaves the picture (model/mode change).
  useEffect(() => {
    if (!editLoraRequiredMissing) {
      setEditLoraDownloadRequested(false);
    }
  }, [editLoraRequiredMissing]);
  const requestEditLoraDownload = useCallback(() => {
    if (!editLora) {
      return;
    }
    setEditLoraDownloadRequested(true);
    createLoraDownloadJob?.(editLora);
  }, [editLora, createLoraDownloadJob]);
  // Serialize the outgoing LoRA payload, appending the auto-applied (managed) edit LoRA unless a
  // saved selection already carries it — the worker's edit lane requires it (R5). Used by both the
  // single-generate and batch submit paths so they stay identical.
  const buildLorasPayload = useCallback(() => {
    const out = selectedLoras.map((lora) => serializeLora(lora, { weight: effectiveLoraWeight(lora) }));
    if (managedEditLoraId && !out.some((lora) => lora.id === managedEditLoraId)) {
      out.push(serializeLora(editLora, { weight: effectiveLoraWeight(editLora) }));
    }
    return out;
  }, [selectedLoras, effectiveLoraWeight, managedEditLoraId, editLora]);
  // The manual LoRA picker hides the managed edit LoRA (it's applied automatically in the source
  // band above), so it can't be double-shown or accidentally toggled off.
  const pickerCompatibleLoras = managedEditLoraId
    ? compatibleLoras.filter((lora) => lora.id !== managedEditLoraId)
    : compatibleLoras;
  const pickerSelectedLoras = managedEditLoraId
    ? selectedLoras.filter((lora) => lora.id !== managedEditLoraId)
    : selectedLoras;
  const pickerSelectedLoraIds = managedEditLoraId
    ? selectedLoraIds.filter((id) => id !== managedEditLoraId)
    : selectedLoraIds;

  // ---- Krea 2 multi-phase denoise (epic 13879 S5, sc-13885) ----
  // Shown only for a model whose `loraCompatibility.types` declares "acceleration" (sc-13882) AND
  // in text-to-image mode (multi-phase renders from pure noise, so edit/pose/reference are
  // rejected). No model id decides it. `multiPhaseActive`
  // additionally requires the editor toggle to be on: only then does `advanced.phases` ride the
  // request, so every other job is byte-for-byte unchanged. The per-phase LoRA toggles reference the
  // job's OWN selected LoRAs (`buildLorasPayload` order == `request.loras` == the worker's
  // `LoadSpec::adapters`); serializePhases resolves each stored LoRA id to its current index there,
  // so the emitted `loras:[{ index, weight? }]` is always valid, reindexed on reorder, pruned on
  // deselect. Weighed against the SAME `selectedLoras` the payload maps, so the indices line up.
  const supportsMultiPhase = modelSupportsMultiPhase(selectedModel);
  const multiPhaseAvailable = supportsMultiPhase && mode === "text_to_image";
  const multiPhaseActive = multiPhaseAvailable && multiPhaseEnabled;
  const serializedPhases = useMemo(
    () => serializePhases(multiPhasePhases, selectedLoras),
    [multiPhasePhases, selectedLoras],
  );
  const multiPhaseValidationIssues = useMemo(
    () => computeMultiPhaseIssues({ enabled: multiPhaseActive, phases: multiPhasePhases }),
    [multiPhaseActive, multiPhasePhases],
  );
  const nagCapability = nagCapabilityForModel(selectedModel);
  const strictConditioning = Boolean(posePayload.length || controlPreprocessSourceId || controlPassthroughId || controlOverlayId);
  // The accelerator role selects the Turbo sampler for ordinary single-phase text-to-image.
  // Edit and starting-image routes retain their own defaults.
  const acceleratorRegime = multiPhaseAvailable && !multiPhaseActive && !strictConditioning &&
    !(supportsImg2img && img2imgReferenceAssetId) && Boolean(acceleratorLora(selectedLoras));
  const guidanceOffValue = selectedModel?.image?.guidanceOffValue ?? 1;
  const samplingGuidanceDefault = acceleratorRegime ? guidanceOffValue : guidanceDefaultFromModel(selectedModel);
  const samplingGuidanceOverrides = multiPhaseActive && serializedPhases.length
    ? serializedPhases.map(({ guidance }) => guidance)
    : [guidanceOverride];
  // SW-7523: NAG is blocked only by the strict-control carriers this request actually emits (the
  // dedicated control lanes carry no NAG); every other mode and reference/identity input is left to
  // the model's declared capability, exactly as the server validates it.
  const nagBlockedBy = nagBlockingConditioning(imageStrictControlAdvanced({
    posePayload, controlActive, activeControlMode, controlPassthroughId, controlOverlayId,
  }));
  const nagRouteSupported = !nagBlockedBy;
  // The accelerator regime's sampler defaults CFG off, so a blank guidance means the CFG-off value.
  const nagCfgOff = samplingGuidanceOverrides.every((value) => nagGuidanceOff(nagCapability, supportsGuidance ? value : "",
    acceleratorRegime ? nagCapability?.cfgOffGuidance : nagCapability?.defaultGuidance));
  const { block: outgoingNag, preset: presetNag, error: nagError } = resolveNag({
    options: nag,
    capability: nagCapability,
    supported: nagRouteSupported,
    blockedBy: nagBlockedBy,
    cfgOff: nagCfgOff,
    pagActive: Boolean(outgoingPag),
  });
  // NAG replaces the CFG negative prompt: while it is on with CFG off, the ordinary field is hidden
  // and sends nothing (the server refuses both together); the typed draft returns with CFG or with
  // NAG off. Models whose negative prompt stays live at CFG off (no `negativePromptRequiresGuidance`)
  // would otherwise carry a seeded default negative into every NAG request.
  const nagEngaged = Boolean(outgoingNag || (nagError && nagCfgOff));
  const showCfgNegativePrompt = supportsNegativePrompt && !nagEngaged && !samplingGuidanceOverrides.every((value) =>
    negativePromptInertAtGuidance(selectedModel, value, { defaultValue: samplingGuidanceDefault }));
  const cfgNegativeEnabled = showCfgNegativePrompt && !mossDmd;
  const applyTurboFinishPreset = useCallback(() => {
    setMultiPhasePhases(buildTurboFinishPhases(selectedLoras));
    setMultiPhaseEnabled(true);
  }, [selectedLoras]);

  // sc-10516: a preset launch (Presets → "Use in Studio"). `availablePresets` filters on
  // mode + model, so the preset only resolves once both match — set them alongside the id.
  // Changing the model otherwise wipes the steps/guidance overrides (the advanced-defaults
  // reset effect above), which would clobber the very defaults the preset is about to
  // apply, so suppress that reset exactly as the recipe path does.
  // Kept separate from the recipe effect below, which clears the preset instead.
  useEffect(() => {
    if (launchRequest?.view !== "Image" || !launchRequest.presetId) {
      return;
    }
    if (IMAGE_MODES.includes(launchRequest.presetMode)) {
      setMode(launchRequest.presetMode);
    }
    if (launchRequest.presetModel && launchRequest.presetModel !== advancedDefaultsModel.current) {
      skipAdvancedDefaultsReset.current = true;
      setModel(launchRequest.presetModel);
    }
    setSelectedPresetId(launchRequest.presetId);
  }, [launchRequest, setSelectedPresetId]);
  // SW-7085: a prompt-batch launch (Training Studio's "Create Prompt Batch from Dataset") loads the
  // saved batch and switches the composer to Batch mode, leaving model and mode as they are.
  useEffect(() => {
    if (launchRequest?.view !== "Image" || !launchRequest.promptBatch) {
      return;
    }
    handleLoadBatch(launchRequest.promptBatch);
    setBatchMode(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launchRequest?.id]);
  // A general-preset launch (epic 11949): toggle it into the stack without touching the model
  // or mode. The chip is available in every studio, so a Video-bound user can re-add it there.
  useEffect(() => {
    if (launchRequest?.view !== "Image" || !launchRequest.presetGeneralId) {
      return;
    }
    if (!generalStackIds.includes(launchRequest.presetGeneralId)) {
      toggleGeneralPreset(launchRequest.presetGeneralId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launchRequest?.id]);
  useImageRecipeReplay({
    model,
    models,
    mode,
    referenceAssetIds,
    launchRequest,
  setRecipeTierRequest,
  setFlux3Layout,
  recipeMode,
  setOrderedCharacterReferences,
  setFlux3ReferenceSlots,
  mossEditTransition,
  setReferenceDimensionIntent,
  setWidthOverride,
  setHeightOverride,
  skipReferenceTuningReset,
  referenceTuningDeclaredArmed,
  setSelectedPresetId,
  generalStackIds,
  toggleGeneralPreset,
  setMode,
  advancedDefaultsModel,
  skipAdvancedDefaultsReset,
  setModel,
  setStyleId,
  setAppearance,
  setPrompt,
  setCaption,
  setPromptMode,
  setMagicPromptBackend,
  promptEdited,
  setNegativePrompt,
  setSeed,
  setCount,
  setResolution,
  setSelectedLoraIds,
  setLoraWeights,
  setMossImage,
  setMossImageEdit,
  setMossImageAdvanced,
  setMossPromptBatch,
  setMossDmdSteps,
  setMossOrdinarySampling,
  setStepsOverride,
  setGuidanceOverride,
  setSampler,
  setScheduler,
  setSchedulerShift,
  setCfgInterval,
  setCaptionOverflow,
  setIdeogram46,
  setH3ImageSampler,
  setPag,
  setNag,
  setLowResStart,
  setChainedDenoisePasses,
  setStepCache,
  setBatchMode,
  setBatchPromptsText,
  setGuidanceMethod,
  setCharacterId,
  setCharacterLookId,
  setReferenceAssetId,
  setReferenceAssetIds,
  setIpAdapterScale,
  ipAdapterScale,
  setControlnetScale,
  controlnetScale,
  setTrueCfgScale,
  trueCfgScale,
  setViewAngle,
  setEnhancePrompt,
  setFlashAttn,
  setLossyAttention,
  setTextEncoderModel,
  setUsePid,
  setPidTarget,
  setDecoder,
  setFaceRestore,
  setImg2imgStrength,
  setImg2imgReferenceAssetId,
  img2imgStrength,
  setTextStyleGain,
  textStyleGain,
  setWorkflowPoses,
  setSelectedPoseIds,
  setPoseLibraryReplayOpen,
  setControlMode,
  setControlScale,
  controlScale,
  setMultiPhasePhases,
  setMultiPhaseEnabled,
  setSourceAssetId,
  setFitMode,
  setUpscaleEnabled,
  setUpscaleFactor,
  handleUpscaleEngineChange,
  setUpscaleSoftness,
  setUpscaleCreativity,
  setUpscaleKandinsky,
  setUpscaleRestore,
  setHiresFixEnabled,
  setHiresFixSteps,
  setHiresFixDenoisingStrength,
  setHiresFixUpscaleBy,
  setHiresFixCfgScale
  });

  const [dropdownWidth, dropdownHeight] = resolution.split("x").map((value) => Number(value));
  // Per-model geometry constraints for the free Width/Height override (sc-14058). Native-resolution
  // families (Mage-Flow) declare a ÷16 stride and a 512–2048 native range; every other model keeps the
  // global 256–4096 envelope with no stride. Drives the override inputs' min/max/step affordance below.
  // Match the references actually emitted by buildImageJobRequest, not hidden/stale picker state.
  const jobReferences = imageJobReferences({ selectedModel, mode, multiReference, orderedCharacterReferences,
    editSecondPair, sourceAssetId, controlPreprocessSourceId, referenceAssetIds, referenceAssetId,
    supportsImg2img, img2imgReferenceAssetId,
    ...(datasetBatchMode && datasetBatchState.items.length
      ? imageDatasetSourceSettings(datasetBatchState.items[0].id) : {}) });
  // The pictures the render will condition on, taken from the SAME canonical references
  // `buildImageJobRequest` emits (`jobReferences`), so a reference retained from another model on a
  // model with no img2img (MiniMax-H3-Image text-to-image) is not offered to the expander either.
  const qwenRewriteReferenceIds = imageRewriteReferenceIds(jobReferences, mode);
  // SW-7367: saved RefMods share MiniMax-H3-Image's reference slots with the same emitted references.
  const refModState = useImageRefMods({
    saved,
    model: selectedModel,
    references: jobReferences,
    previewEnabled: !datasetBatchMode,
    nativeCount: new Set(qwenRewriteReferenceIds).size,
    scheduler,
    token,
    jobs,
    projectId: activeProject?.id ?? "",
    launch: launchRequest,
    installedModels: macImageModels,
    models,
    modelServesMode: imageModelServesMode,
    mode,
    setModel,
    setMode,
    setSettingsTab,
  });
  const refModError = refModState.error;
  // Help sub-view (SW-7499): the open settings tab, Batch and the mode; the open prompt tool is
  // reported by ImagePromptComposer. Nothing is reported while the model gate covers the studio.
  useHelpSubView(imageStudioHelp, modelReady ? {
    dialog: guideOpen ? "guide" : null,
    batch: datasetBatchMode ? "dataset" : batchMode ? "prompts" : null,
    tab: settingsTab === "refmods" && !refModState.available ? null : settingsTab,
    mode,
  } : {});
  const qwenRewriteModel = useMemo(() => {
    if (!qwenRewriterAppliesTo(selectedModel)) return undefined;
    const id = qwenRewriteReferenceIds.length
      ? QWEN_REWRITE_I2I_MODEL_ID
      : QWEN_REWRITE_T2I_MODEL_ID;
    return models.find((entry) => entry.id === id);
  }, [models, selectedModel, qwenRewriteReferenceIds.length]);
  // The tile renders ONLY when the matching rewriter is already installed. This is the acceptance
  // criterion "direct prompting works with neither rewriter installed — no download, no prompt to
  // install, no degraded path": with nothing installed there is no affordance at all, not a
  // disabled button that nags.
  const qwenRewriteAvailable =
    Boolean(qwenRewriteModel) &&
    qwenRewriteModel.installState !== "missing" &&
    typeof qwenRewritePrompt === "function";
  // SW-7102 — MiniMax-H3-Image's optional prompt expander. One checkpoint serves text-to-image and
  // edit (references present, read as `<Picture N>` in the same order the render takes), and the
  // tile renders only when it is installed, exactly like the Qwen rewriter above. SW-7208: it runs
  // the saved model of the two, MiniMax-H3-Image-PE or the abliterated describer.
  const h3Expander = useH3Expander({
    models,
    applies: h3ImageExpanderAppliesTo(selectedModel),
    expandPrompt: h3ImageExpandPrompt,
    downloadConditionalComponents,
  });
  const h3ExpandModel = h3Expander.model;
  const h3ExpandAvailable = h3Expander.available;
  // In batch mode the Expand prompt tool is part of Run batch: every resolved prompt is expanded
  // first, then the images are queued with the expansions (useImageBatchRun). Single-image
  // generation keeps the review-and-apply control. The batch runs the saved expander model; a
  // saved model that cannot run blocks Run batch with the same message the single control shows.
  const h3BatchExpandOn = batchMode && !datasetBatchMode && h3ExpandAvailable && promptTool === "h3Expand";
  const [h3BatchUseSizes, setH3BatchUseSizes] = useState(saved.h3BatchUseSizes ?? false);
  const h3BatchExpandTooMany = !h3BatchExpandOn
    ? ""
    : typeof h3Expander.prompt !== "function"
      ? H3_IMAGE_EXPAND_COPY.missing(false, h3ExpandModel?.name || H3_IMAGE_EXPAND_COPY.defaultModelName)
      : batchJobCount > BATCH_EXPAND_MAX
        ? H3_IMAGE_EXPAND_COPY.batch.tooMany(batchJobCount, BATCH_EXPAND_MAX)
        : "";
  const imageReference = useImageReferenceStatus({
    enabled: mode === "text_to_image" && supportsImg2img,
    assetId: img2imgReferenceAssetId,
    projectId: activeProject?.id,
    assets: editImageAssets,
  });
  const flux3LayoutAvailable = isFlux3ImageModel(selectedModel) && !datasetBatchMode;
  const layoutAssetIds = orderedLayoutAssetIds(jobReferences);
  const layoutReferences = flux3LayoutAvailable
    ? reconcileLayoutReferences(flux3ReferenceSlots, layoutAssetIds) : [];
  // Keep hidden model state intact. Reconcile only the active attachment sequence, without
  // deduplicating it. Updating our own state here avoids an effect/submit identity race.
  if (flux3LayoutAvailable && layoutAssetIds.length &&
      (layoutReferences.length !== flux3ReferenceSlots.length || layoutReferences.some((slot, index) =>
        slot.assetId !== flux3ReferenceSlots[index]?.assetId || slot.id !== flux3ReferenceSlots[index]?.id))) {
    setFlux3ReferenceSlots(layoutReferences);
  }
  // Stable change callbacks read the OLD complete sequence before their setter runs.
  // This snapshot also covers approved-reference fallback effects without changing effect cadence.
  referenceChangeState.current = { available: flux3LayoutAvailable, model, mode, editAspectScope, references: layoutReferences,
    referenceAssetId, characterId, sourceAssetId, editSecondAssetId, img2imgReferenceAssetId };
  const orderedCharacterActive = flux3LayoutAvailable && mode === "character_image" && orderedCharacterReferences;
  const characterReferenceError = orderedCharacterActive && !referenceAssetIds.length
    ? "Select at least one reference image for this character request." : null;
  const requestChangedFirstEditReference = (ids) => {
    if ((ids[0] ?? "") !== (referenceAssetIds[0] ?? "")) requestEditAspectSnap(ids[0] ?? "");
  };
  const changeReferenceAssetIds = (ids) => {
    if (flux3LayoutAvailable) {
      setFlux3Layout(bindLayoutReferenceIds(flux3Layout, layoutReferences));
      setFlux3ReferenceSlots(reconcileLayoutReferences(layoutReferences, ids));
    }
    setReferenceAssetIds(ids);
    requestChangedFirstEditReference(ids);
    if (flux3LayoutAvailable && mode === "character_image") {
      setOrderedCharacterReferences(true);
      setReferenceAssetId(ids[0] ?? "");
    }
  };
  const moveFlux3Reference = (from, to) => {
    setFlux3Layout(bindLayoutReferenceIds(flux3Layout, layoutReferences));
    setFlux3ReferenceSlots(moveLayoutReference(layoutReferences, from, to));
    const ids = moveLayoutReference(referenceAssetIds, from, to);
    setReferenceAssetIds(ids);
    requestChangedFirstEditReference(ids);
    if (orderedCharacterActive) setReferenceAssetId(ids[0] ?? "");
  };
  const removeFlux3Reference = (index) => {
    setFlux3Layout(bindLayoutReferenceIds(flux3Layout, layoutReferences));
    setFlux3ReferenceSlots(layoutReferences.filter((_, slotIndex) => slotIndex !== index));
    const ids = referenceAssetIds.filter((_, slotIndex) => slotIndex !== index);
    setReferenceAssetIds(ids);
    requestChangedFirstEditReference(ids);
    if (orderedCharacterActive) setReferenceAssetId(ids[0] ?? "");
  };
  const flux3ReferenceRequest = isFlux3ReferenceRequest(selectedModel, Object.values(jobReferences).flat());
  const activeDimensionIntent = flux3ReferenceRequest && referenceDimensionIntent?.model === model &&
    referenceDimensionIntent?.mode === mode ? referenceDimensionIntent : null;
  useEffect(() => {
    if (referenceDimensionIntent && (referenceDimensionIntent.model !== model ||
        referenceDimensionIntent.mode !== mode || (selectedModel && !flux3ReferenceRequest))) {
      setReferenceDimensionIntent(null);
    }
  }, [referenceDimensionIntent, model, mode, selectedModel, flux3ReferenceRequest]);
  // A non-empty Width/Height override wins for that axis; empty falls back to the Aspect
  // dropdown. The resulting dims flow through the existing top-level width/height payload,
  // so submit() and the batch builder need no further change. Logic lives in the pure,
  // unit-tested evaluateModelDimensions helper, which layers the model's range + stride on top.
  const dimensionEval = evaluateModelDimensions({
    model: selectedModel,
    resolution,
    widthOverride,
    heightOverride,
    referenceRequest: flux3ReferenceRequest,
    dimensionIntent: activeDimensionIntent,
  });
  const { width, height, constraints: dimensionConstraints } = dimensionEval;
  const showChainedDenoisePasses = supportsChainedDenoisePasses(selectedModel, {
    multiPhaseActive,
  });
  const chainedDenoisePassesResolved = resolveChainedDenoisePasses({
    supported: showChainedDenoisePasses,
    options: chainedDenoisePasses,
  });
  const {
    block: outgoingChainedDenoisePasses,
    error: chainedDenoisePassesError,
  } = chainedDenoisePassesResolved;
  const lowResStartImg2imgActive =
    mode === "text_to_image" && Boolean(supportsImg2img && img2imgReferenceAssetId);
  const showLowResStart = supportsLowResStart(selectedModel, {
    mode,
    multiPhaseActive,
    controlActive: Boolean(controlPreprocessSourceId || controlPassthroughId),
    hasPoses: posePayload.length > 0,
    img2imgActive: lowResStartImg2imgActive,
    chainedPassesActive: Boolean(outgoingChainedDenoisePasses),
  });
  const lowResStartExecutedSteps = resolveLowResStartExecutedSteps({
    model: selectedModel,
    stepsOverride: stepsFixed ? "" : stepsOverride,
    img2imgActive: lowResStartImg2imgActive,
    img2imgStrength,
    chainedPassesActive: Boolean(outgoingChainedDenoisePasses),
    firstChainedPassSteps: outgoingChainedDenoisePasses?.passes?.[0]?.steps ?? null,
  });
  const lowResStartResolved = resolveLowResStart({
    model: selectedModel,
    supported: showLowResStart,
    options: lowResStart,
    executedSteps: lowResStartExecutedSteps,
    width,
    height,
  });
  const { block: outgoingLowResStart, error: lowResStartError } = lowResStartResolved;
  const stepCacheApplicable = IMAGE_OPTION_REGISTRY.matches(
    "advanced.stepCache",
    buildOptionContext({
      operation: mossEdit ? "edit_image" : "text_to_image",
      model: selectedModel ?? { type: "image" },
    }),
  );
  const { block: outgoingStepCache, error: stepCacheError } = resolveStepCache({
    options: stepCache,
    applicable: stepCacheApplicable,
    sampler,
  });
  // A bare native stride is advice for the editable controls, not an API request
  // limit. The portable owner enforces the grid only with a full declared envelope.
  const declaredMinimum = Number(selectedModel?.limits?.minDimension);
  const declaredMaximum = Number(selectedModel?.limits?.maxDimension);
  const uiOnlyDimensionAdvice = dimensionConstraints.step > 1 && !(
    Number.isInteger(declaredMinimum) && declaredMinimum > 0 &&
    Number.isInteger(declaredMaximum) && declaredMaximum > 0
  );
  const dimensionAdvice = uiOnlyDimensionAdvice ? dimensionConstraintMessage(dimensionEval) : null;
  // sc-25681: a model that shows its patch grid below a declared side (Iris-3B, 1024) says so
  // whenever the effective width or height is under it.
  const patchGridNotice = patchGridHint(selectedModel, width, height);
  // sc-24215: a fixed native size and a declared prompt-token budget (Supra2-IMG: 256×256, 128
  // Flan-T5 tokens) are stated where the user picks the size and writes the prompt.
  const nativeResolutionNotice = nativeResolutionHint(selectedModel);
  const promptTokenNotice = promptTokenLimitHint(selectedModel, mode);
  const hiresFixTargetWidth = Math.round(width * hiresFixUpscaleBy);
  const hiresFixTargetHeight = Math.round(height * hiresFixUpscaleBy);
  const hiresFixTargetInvalid =
    hiresFixEnabled && (hiresFixTargetWidth > 4096 || hiresFixTargetHeight > 4096);

  // PiD high-res decode heads-up (sc-10144): PiD super-resolves the base render 4×, so a large base at
  // the default 4K tier is a multi-minute (auto-tiled above 4096², sc-10087) decode that can look hung.
  // Surfaced inline under the PiD output tier so the user knows the long decode is progressing, not
  // stuck. null when PiD is off, on the fast 2K tier, or below the multi-minute threshold.
  const pidDecodeNotice = pidDecodeHeadsUp({ usePid, pidTarget, width, height });

  // Magic-prompt expansion (sc-5997): expand the plain-text idea into an editable caption via the
  // native utility model (same backend as Refine), recording which model drafted it. Returns the
  // cleaned caption (aspect_ratio + bboxes stripped); the builder applies it and switches to the
  // form. Only wired when a structured model is selected.
  const magicModelMissing = refineModel?.installState === "missing";
  const {
    onMagicExpand,
    onImageCaption,
    onImageDescribe
  } = useStructuredPrompt({
    model,
    magicPrompt,
  gcd,
  width,
  height,
  setMagicPromptBackend,
  imageCaption,
  activeProject,
  selectedModel,
  imageDescribe
  });

  // Save-as-Preset + the preset-default hydrate pass (sc-8937 — shared with the Video
  // studio via useSavePreset). The [key, setter] pairs are restored through the
  // remember/clear snapshot machinery, so switching to None (or another preset) puts
  // the user's prior value back. Only keys the preset actually carries are applied, so
  // older presets (which only stored count/resolution/negativePrompt) keep working and
  // full-snapshot presets restore the prompt, cfg, sampler, reference + upscale knobs.
  // The model is intentionally absent — presets never switch the model.
  const normalizedSelectedPreset = useMemo(() => {
    const base = moss ? mossPresetWithOrdinarySettings(selectedPreset) : selectedPreset;
    if (!base) return base;
    const defaults = base.defaults ?? {};
    const hasTopPag = Object.hasOwn(defaults, "pag");
    const hasNestedMossPag = Boolean(defaults.mossImage && Object.hasOwn(defaults.mossImage, "pag"));
    const hasLowResStart = Object.hasOwn(defaults, "lowResStart");
    const hasChainedDenoisePasses = Object.hasOwn(defaults, "chainedDenoisePasses");
    const { pag: nestedMossPag, ...restMossImage } = defaults.mossImage ?? {};
    return {
      ...base,
      defaults: {
        ...defaults,
        nag: nagFromRecipe(defaults.nag),
        ...(hasNestedMossPag ? { mossImage: restMossImage } : {}),
        ...(hasTopPag || hasNestedMossPag
          ? { pag: pagFromRecipe(hasTopPag ? base.defaults.pag : nestedMossPag) }
          : {}),
        ...(hasLowResStart
          ? { lowResStart: lowResStartFromRecipe(base.defaults.lowResStart) }
          : {}),
        ...(hasChainedDenoisePasses
          ? { chainedDenoisePasses: chainedDenoisePassesFromRecipe(base.defaults.chainedDenoisePasses) }
          : {}),
      },
    };
  }, [moss, selectedPreset]);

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
    selectedPreset: normalizedSelectedPreset,
    presetApplicationId: isMossImage(imageModels.find((entry) => entry.id === launchRequest?.presetModel) ?? launchRequest?.presetModel) && launchRequest?.presetId ? launchRequest.id : null,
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
      ["mossImage", setMossImage],
      ["mossImageEdit", setMossImageEdit],
      ["mossImageAdvanced", setMossImageAdvanced],
      ["mossPromptBatch", setMossPromptBatch],
      ["mossDmdSteps", setMossDmdSteps],
      ["mossOrdinarySampling", setMossOrdinarySampling],
      ["prompt", setPrompt],
      ["negativePrompt", setNegativePrompt],
      ["resolution", setResolution],
      ["count", setCount],
      ["guidanceScale", setGuidanceOverride],
      ["steps", setStepsOverride],
      ["sampler", setSampler],
      ["scheduler", setScheduler],
      ["schedulerShift", setSchedulerShift],
      [
        "cfgInterval",
        (value) => setCfgInterval(value?.join?.(", ") ?? ""),
      ],
      ["captionOverflow", setCaptionOverflow],
      // SW-7106: restore the saved MiniMax-H3-Image sampler (absent or Euler ⇒ Euler).
      // The preset machinery applies through a functional update (to snapshot the prior value).
      ["h3ImageSampler", (update) => setH3ImageSampler((current) => h3ImageSamplerFromRecipe(typeof update === "function" ? update(current) : update))],
      ["pag", setPag],
      ["nag", setNag],
      ["lowResStart", setLowResStart],
      ["chainedDenoisePasses", setChainedDenoisePasses],
      ["guidanceMethod", setGuidanceMethod],
      ["textEncoderModel", setTextEncoderModel],
      ["ipAdapterScale", setIpAdapterScale],
      ["img2imgStrength", setImg2imgStrength],
      ["textStyleGain", setTextStyleGain],
      ["controlnetScale", setControlnetScale],
      ["trueCfgScale", setTrueCfgScale],
      ["viewAngle", setViewAngle],
      ["upscaleEnabled", setUpscaleEnabled],
      ["upscaleFactor", setUpscaleFactor],
      ["upscaleEngine", setUpscaleEngine],
      ["upscaleSoftness", setUpscaleSoftness],
      ["upscaleCreativity", setUpscaleCreativity],
      ["upscaleKandinsky", (updater) => setUpscaleKandinsky((current) => {
        const next = typeof updater === "function" ? updater(current) : updater;
        if (next === current) return current;
        const normalized = kandinskyControlsFromRecord(next);
        if (normalized && next && typeof next === "object") {
          const keys = Object.keys(normalized);
          if (Object.keys(next).length === keys.length && keys.every((k) => Object.is(next[k], normalized[k]))) {
            return next;
          }
        }
        return normalized;
      })],
      ["upscaleRestore", (value) => setUpscaleRestore(irisRestoreControls(value))],
      ["hiresFixEnabled", setHiresFixEnabled],
      ["hiresFixSteps", setHiresFixSteps],
      ["hiresFixDenoisingStrength", setHiresFixDenoisingStrength],
      ["hiresFixUpscaleBy", setHiresFixUpscaleBy],
      ["hiresFixCfgScale", setHiresFixCfgScale],
      ...refModState.presetFields,
    ],
    // Restore the saved sub-mode ("type"). Edit presets only surface in edit mode, so
    // this only ever flips between text/character within one workflow.
    modeIsPresetable: (savedMode) => IMAGE_MODES.includes(savedMode),
    onApplyDefaults: (defaults) => {
      // Filling the prompt box counts as a user edit, so character mode's default
      // prompt won't clobber the restored prompt.
      if (Object.prototype.hasOwnProperty.call(defaults, "prompt")) {
        promptEdited.current = true;
      }
      // sc-12034: a saved preset that carries its own reference-tuning (a character-mode preset
      // stores ipAdapterScale / controlnetScale / trueCfgScale — see buildDefaults) must be
      // protected exactly like a recipe (the disarm at the recipe injection below). If the preset
      // resolves in the narrow window BEFORE the model catalog first surfaces the model, disarm the
      // fresh-mount declared-defaults resolver so it can't overwrite the applied preset tuning when
      // the catalog arrives on a later render. Only disarm when the preset actually carries a tuning
      // key — a preset with no tuning must still let the model's DECLARED defaults resolve.
      if (REFERENCE_TUNING_PRESET_KEYS.some((key) => Object.prototype.hasOwnProperty.call(defaults, key))) {
        referenceTuningDeclaredArmed.current = false;
      }
    },
    extraSaveGuard: () => nagError,
    buildDefaults: () => ({
      ...(moss ? { mossImage: mossEdit ? { acceleration: "off", max_sequence_length: mossImage.max_sequence_length ?? 4096, uncond_skip_layers: [] } : mossWireOptions(mossImage), mossDmdSteps,
        mossOrdinarySettings: { options: { ...mossImage, acceleration: "off" }, steps: stepsOverride, guidanceScale: guidanceOverride, negativePrompt, schedulerShift, ...(mossOrdinarySampling ? { sampling: mossOrdinarySampling } : {}) } } : {}),
      ...(mossEdit ? { mossImageEdit, mossImageAdvanced, mossPromptBatch } : {}),
      prompt,
      // Same axis gate as the job payload (sc-15299): a preset saved on an engine with no
      // negative-prompt / guidance axis must not bank a value the studio never showed and the
      // worker never reads — applying that preset later on a guidance-taking model would
      // resurrect a "negative prompt" the user never typed there.
      negativePrompt: showCfgNegativePrompt ? negativePrompt : "",
      resolution,
      count,
      mode,
      guidanceScale: supportsGuidance && !mossDmd ? finiteNumberOrUndefined(guidanceOverride) : undefined,
      steps: mossDmd ? Number(mossDmdSteps) : stepsFixed ? undefined : finiteNumberOrUndefined(stepsOverride),
      sampler,
      scheduler,
      schedulerShift: mossDmd ? undefined : finiteNumberOrUndefined(schedulerShiftToSend),
      ...(resolvedCfgInterval ? { cfgInterval: resolvedCfgInterval } : {}),
      ...(outgoingCaptionOverflow !== "default" ? { captionOverflow: outgoingCaptionOverflow } : {}),
      // SW-7106: a MiniMax-H3-Image preset always records its sampler, Euler included, so applying
      // it restores Euler over a previously chosen LCM instead of leaving that choice in place.
      // An out-of-range LCM value is saved as typed, so the preset save refuses it rather than
      // quietly recording Euler.
      ...(showH3ImageSampler ? {
        h3ImageSampler: outgoingH3ImageSampler ?? { sampler: "lcm", sNoise: Number(h3ImageSampler.sNoise), sNoiseEnd: Number(h3ImageSampler.sNoiseEnd), noiseClipStd: Number(h3ImageSampler.noiseClipStd) },
      } : {}),
      ...(outgoingPag ? { pag: outgoingPag } : {}),
      ...(presetNag ? { nag: presetNag } : {}),
      ...(outgoingLowResStart ? { lowResStart: outgoingLowResStart } : {}),
      ...(outgoingChainedDenoisePasses ? { chainedDenoisePasses: outgoingChainedDenoisePasses } : {}),
      guidanceMethod,
      ...(supportsTextEncoderSelection &&
      selectedTextEncoderModel !== defaultTextEncoderId
        ? { textEncoderModel: selectedTextEncoderModel }
        : {}),
      upscaleEnabled,
      upscaleFactor,
      upscaleEngine,
      upscaleSoftness,
      upscaleCreativity,
      ...(upscaleKandinsky ? { upscaleKandinsky } : {}),
      upscaleRestore,
      hiresFixEnabled,
      hiresFixSteps,
      hiresFixDenoisingStrength,
      hiresFixUpscaleBy,
      hiresFixCfgScale,
      // Reference/identity knobs only matter for the character flow; keep them
      // out of plain text/edit presets so they don't carry irrelevant state.
      ...(mode === "character_image"
        ? { ipAdapterScale, controlnetScale, trueCfgScale, viewAngle }
        : {}),
      ...refModState.presetDefaults,
    }),
  });

  useStudioSettingsWriter("image", activeProject?.id ?? null, {
    mode,
    prompt,
    mossImage,
    mossImageEdit,
    mossImageAdvanced,
    mossPromptBatch,
    mossDmdSteps,
    mossOrdinarySampling,
    styleId,
    appearance: appearance.selection,
    structuredCaption: caption,
    promptMode,
    promptTool,
    magicPromptBackend,
    count,
    settingsTab,
    model,
    textEncoderModel,
    seed,
    negativePrompt: negativePromptDraft,
    resolution,
    sizeRequest,
    widthOverride,
    heightOverride,
    fitMode,
    sourceAssetId,
    editSecondAssetId,
    img2imgReferenceAssetId,
    img2imgStrength,
    faceRestore,
    h3BatchUseSizes,
    selectedPoseIds,
    workflowPoses,
    controlMode,
    controlImageAssetId,
    controlImagePassthrough,
    controlScale,
    controlOverlayId,
    textStyleGain,
    referenceAssetIds,
    referenceDimensionIntent,
    orderedCharacterReferences,
    characterId,
    characterLookId,
    referenceAssetId,
    flux3Layout,
    flux3ReferenceSlots,
    ideogram46,
    ipAdapterScale,
    controlnetScale,
    trueCfgScale,
    viewAngle,
    upscaleEnabled,
    upscaleFactor,
    upscaleEngine,
    upscaleSoftness,
    upscaleCreativity,
    upscaleKandinsky,
    upscaleRestore,
    hiresFixEnabled,
    hiresFixSteps,
    hiresFixDenoisingStrength,
    hiresFixUpscaleBy,
    hiresFixCfgScale,
    selectedLoraIds,
    loraWeights,
    // SW-7367: kept in the draft whichever model is selected; sent only to one that takes RefMods.
    refModIds: normalizeRefModSelections(refModState.selections),
    refModComposition: normalizeRefModComposition(refModState.composition),
    // Krea 2 multi-phase denoise (sc-13885): persist the editor toggle, phase list, and disclosure
    // state alongside the rest of the studio snapshot (LoRA refs are by stable id, so they survive
    // reload regardless of the selected-LoRA list's async hydration).
    multiPhaseEnabled,
    multiPhasePhases,
    selectedPresetId,
    generalStackIds,
    batchMode,
    batchDatasetId: datasetBatchState.datasetId,
    batchPromptsText,
    batchNegativePrompts,
    batchTagsText,
    batchVariableValues,
    batchName,
    batchScope,
    loadedBatchId,
    sampler,
    scheduler,
    schedulerShift,
    schedulerShiftExplicit,
    cfgInterval,
    captionOverflow,
    h3ImageSampler,
    pag,
    nag,
    lowResStart,
    chainedDenoisePasses,
    guidanceMethod,
    steps: stepsOverride,
    guidanceScale: guidanceOverride,
    flashAttn,
    lossyAttention,
    enhancePrompt,

    transparentBackground,
    usePid,
    pidTarget,
    decoder,
  },
  // Suppress the live writer until the model catalog has loaded (sc-11962), so a
  // transient defaults-reset during the restart-restore/settle window can't be
  // persisted over the restored snapshot. When there are no models the studio shows
  // the availability gate (no editable form), so nothing meaningful is lost by waiting.
  // ALSO gated on ui-preferences hydration (sc-15425): before the GET lands the localStorage
  // cache may be empty (a relaunched desktop app has a new origin), and persisting through it
  // would overwrite the durable copy with catalog defaults before anything read it.
  // A restored alternate decoder also waits for authoritative platform facts. Otherwise the
  // pending fallback can reconcile it to native and make that transient loss durable.
  preferencesHydrated && imageModels.length > 0 && !decoderCapabilitiesPending);

  // Each stacked run carries its already-resolved completed assets + the
  // expected count, which the WorkerProgressCard image-grid variant uses to
  // render thumbnails + skeleton cells (sc-2088 — replaces the explicit slot
  // construction the legacy JobProgressCard wrapper needed).
  const localJobGroups = useMemo(
    () =>
      localJobs.map((job) => {
        const completedAssets = jobResultAssets(job, assets);
        const expectedCount = jobExpectedCount(job, completedAssets.length);
        return { job, completedAssets, expectedCount };
      }),
    [assets, localJobs],
  );

  // Both entry points use the same admission checks, then their own prompt/form rules.
  // Layout references and model geometry are derived once above and passed unchanged
  // to the shared request builder; exact replay tiers and MOSS components must be ready.
  function preflightError(kind) {
    if (kind === "batch" && portableBatchRefusal) return portableBatchRefusal.detail;
    if (kind === "batch" && h3BatchExpandTooMany) return h3BatchExpandTooMany;
    if (!mossComponents.ready || mossEditError) return mossEditError || (mossEdit ? "Install or repair the exact MOSS edit adapter before editing." : "Install the selected MOSS acceleration components before generating.");
    if (!selectedModelServesMode) return `Install or select a model that supports ${modeLabel} generation.`;
    if (replayTierUnavailable) return "Recipe tier unavailable. Install it on a supported worker or choose another tier.";
    if (characterReferenceError) return characterReferenceError;
    if (decoderCapabilitiesPending) return "Waiting for engine capabilities before using the restored decoder.";
    if (cfgIntervalError) return cfgIntervalError;
    if (h3ImageSamplerError) return h3ImageSamplerError;
    if (refModError) return refModError;
    if (pagError) return pagError;
    if (lossyAttentionError) return lossyAttentionError;
    if (lowResStartError) return lowResStartError;
    if (chainedDenoisePassesError) return chainedDenoisePassesError;
    if (stepCacheError) return stepCacheError;
    if (macActiveModeBlock) return macActiveModeBlock.text;
    const validity = kind === "batch" ? effectiveBatchValidity : generateValidity;
    if (!validity.ready) return validity.surfaced[0]?.message || "Complete the required fields before generating.";
    if (kind === "single" && structuredActive && !captionValidation?.ok) return "Review the caption before generating.";
    return null;
  }

  async function submit(event) {
    event.preventDefault();
    // Batch mode never routes a stray Enter through single generation.
    if (batchMode) {
      if (datasetBatchMode) runBatch(false);
      return;
    }
    if (submitting || draftError) return;
    const error = preflightError("single");
    if (error) {
      setSubmitError(error);
      return;
    }
    setSubmitError("");
    setSubmitting(true);
    try {
      // posePayload / controlActive / controlPreprocessSourceId / controlPassthroughId are
      // derived at component scope (shared with the batch run, sc-9980).
      // Resolve the prompt + structured-caption payload. Structured models (Ideogram 4) are
      // JSON-caption-only: raw plain text is out-of-distribution and renders the "Image blocked by
      // safety filter" placeholder (sc-6307/sc-6501). So a structured model ALWAYS sends a JSON
      // caption — the builder caption in form/JSON mode, or an auto-expanded caption when the user is
      // in plain-text mode. Plain text is never submitted raw to a structured engine.
      let promptToSend = prompt;
      let sendStructured = false;
      let submitCaption = caption;
      let submitBackend = magicPromptBackend;
      let submitIntent = prompt;
      if (structuredPromptModel) {
        if (structuredActive) {
          sendStructured = true;
          promptToSend = serializeCaption(caption);
        } else {
          // Plain-text mode for a structured model → auto-expand the idea into an editable caption
          // (silent auto-expand, surfaced in the Builder) before generating.
          const idea = prompt.trim();
          if (!idea) {
            return;
          }
          if (typeof magicPrompt !== "function" || magicModelMissing) {
            setSubmitError(
              "Plain text can't be sent to this model. Download the prompt-refiner model to auto-expand your idea into a caption, or build one in the Builder.",
            );
            return;
          }
          let expanded;
          setExpanding(true);
          try {
            expanded = await onMagicExpand(idea);
          } catch (e) {
            setSubmitError(e?.message || "Couldn't expand the prompt into a caption. Try the Builder.");
            return;
          } finally {
            setExpanding(false);
          }
          // Surface the expanded caption editable in the Builder regardless of validity.
          setCaption(expanded);
          setPromptMode("form");
          if (!validateCaption(expanded).ok) {
            setSubmitError("The auto-generated caption needs a tweak — review it in the Builder and generate again.");
            return;
          }
          sendStructured = true;
          submitCaption = expanded;
          submitBackend = PROMPT_REFINE_MODEL_ID;
          submitIntent = idea;
          promptToSend = serializeCaption(expanded);
        }
        setSubmitError("");
      }
      // sc-11219 (F-031): the single Generate payload is built by the shared buildJobRequest so
      // it stays byte-identical to a batch run with the same visible settings. The only per-call
      // difference is the resolved prompt / structured-caption override threaded in here.
      const job = await createImageJob(
        buildJobRequest({
          promptToSend,
          submitIntent,
          sendStructured,
          submitCaption,
          submitBackend,
        }),
      );
      onLocalJobCreated?.(job);
    } catch (error) {
      setSubmitError(error?.message || "Couldn’t submit this image job.");
    } finally {
      setSubmitting(false);
    }
  }

  // sc-11219 (F-031): the single shared image-job-request builder used by BOTH single Generate
  // (submit) and the batch run. It resolves the current studio state into the args the pure
  // buildImageJobRequest assembles, so the two paths emit a byte-identical payload for the same
  // visible settings. The ONLY intended difference is the per-item prompt / structured-caption /
  // per-prompt-resolution override passed in `overrides` (promptToSend / submitIntent /
  // sendStructured / submitCaption / submitBackend / resolutionOverride). This replaced a
  // hand-copied batch twin that had drifted (dropped the img2img reference + pidTarget/img2img
  // advanced knobs), silently ignoring an img2img reference and PiD "2K" tier on batch runs.
  const activeStyleText = styleTextForId(effectiveStyleId);
  const promptComposition = useAppDomainValue({
    generalStack, selectedPreset, resolutionOptions, mossEdit,
    mossPromptBatchCount: datasetBatchMode ? 0 : mossPromptBatch.length, activeStyleText,
    appearance: appearance.selection, selectedModel,
    structuredDev: isIdeogram46(model) && ideogram46.promptMode === "structured",
  });
  const composeJobPrompt = useMemo(() => createPromptComposer(promptComposition), [promptComposition]);
  const promptCharLimit = imagePromptCharLimit(selectedModel);
  const { buildJobRequest, buildBatchJobRequest } = createImageRequestBuilder({
    settings: {
      flux3Layout,
      ideogram46,
      flux3ReferenceIds: layoutReferences.map(({ id }) => id),
      // Shared studio settings (identical for both paths).
      mossImage,
      mossImageEdit,
      mossImageAdvanced,
      mossDmdSteps,
      mossOrdinarySettings: mossDmd ? { options: { ...mossImage, acceleration: "off" }, steps: stepsOverride, guidanceScale: guidanceOverride, negativePrompt, schedulerShift, ...(mossOrdinarySampling ? { sampling: mossOrdinarySampling } : {}) } : undefined,
      resolution,
      mode,
      // An engine with no negative-prompt axis (sc-15299) gets an empty one rather than whatever a
      // preset stack composed or a replayed recipe restored — the field is hidden for it, so
      // sending text the user cannot see or edit (and the worker's `resolve_negative_prompt`
      // discards anyway) would be a ghost input recorded on this job's recipe.
      negativePrompt: cfgNegativeEnabled
        ? generalStack.length > 0
          ? composedStack.negativePrompt
          : negativePrompt
        : "",
      model,
      count: generalStack.length > 0 && composedStack.count != null ? composedStack.count : count,
      seed,
      posePayload,
      width,
      height,
      recipePresetId: jobPresetId(selectedPreset),
      // sc-13130: the selected Style Catalog entry's prompt text (or null for None). The pure
      // builder applies composeStyledPrompt as the LAST wrap — after the preset fold above has
      // produced `promptToSend` — so the style's `Style:` block wraps the already-preset-composed
      // user prompt as `Subject:`. Null → pass-through (prompt sent unchanged). Structured
      // caption models ignore it (the builder skips composition when sendStructured is true).
      styleText: activeStyleText,
      // sc-13132: the opaque style id travels with the recipe so replay can re-select the picker.
      styleId: effectiveStyleId,
      appearance: appearance.selection,
      appearanceModel: selectedModel,
      appearanceNegativeEnabled: cfgNegativeEnabled,
      characterId,
      characterLookId,
      multiReference,
      orderedCharacterReferences,
      editSecondPair,
      sourceAssetId: mossEdit ? undefined : sourceAssetId,
      controlPreprocessSourceId,
      referenceAssetIds,
      fitMode,
      editInpaintCapable,
      referenceAssetId: mossEdit ? undefined : referenceAssetId,
      supportsImg2img,
      img2imgReferenceAssetId,
      imageReferenceDetails: imageReference.details,
      loras: buildLorasPayload(),
      refModIds: refModState.outgoing,
      refModComposition: refModState.outgoingComposition,
      upscaleEnabled,
      upscaleFactor,
      upscaleEngine,
      upscaleSoftness,
      upscaleCreativity,
      ...(upscaleKandinsky ? { upscaleKandinsky } : {}),
      upscaleRestore,
      hiresFixEnabled,
      hiresFixSteps,
      hiresFixDenoisingStrength,
      hiresFixUpscaleBy,
      hiresFixCfgScale: supportsGuidance ? hiresFixCfgScale : "",
      sampler,
      scheduler,
      schedulerShift: schedulerShiftToSend,
      supportsSchedulerShift,
      cfgInterval: resolvedCfgInterval,
      captionOverflow: outgoingCaptionOverflow,
      h3ImageSampler: outgoingH3ImageSampler,
      pag: outgoingPag,
      nag: outgoingNag,
      lowResStart: outgoingLowResStart,
      chainedDenoisePasses: outgoingChainedDenoisePasses,
      stepCache: outgoingStepCache,
      stepsOverride: stepsFixed ? "" : stepsOverride,
      // Same rule for the guidance axis (sc-15299): a CFG-free engine never receives a scale, so
      // the override is blanked before it reaches the builder and `advanced.guidanceScale` is
      // omitted entirely. The model-switch reset already clears it in the ordinary case, but a
      // replayed recipe (and a preset launch) restores model + guidance together with that reset
      // suppressed — which is the path that really leaks a stale scale onto a CFG-free engine.
      guidanceOverride: supportsGuidance ? guidanceOverride : "",
      guidanceMethod,
      supportsTextEncoderSelection,
      textEncoderModel: selectedTextEncoderModel,
      defaultTextEncoderId,
      flashAttn,
      lossyAttention: outgoingLossyAttention,
      promptEnhance,
      enhancePrompt,


      selectedModel,
      transparentBackground,
      showTierPicker,
      // Never send a tier that isn't installed-and-complete. The seed effect keeps `quantTier` clamped to
      // an installed tier, but gate the OUTGOING value on the selectable set as a hard belt so no state —
      // a race, a stale sticky, a torn tier newly reported missing — can leak an uninstalled tier into the
      // payload (the worker would then default/crash against a tier the user never downloaded). Mirrors the
      // guard VideoStudio/Editor already apply. Empty string ⇒ `tierQuantize("")` is null ⇒ no mlxQuantize.
      quantTier: availableTiers.includes(quantTier) ? quantTier : "",
      // sc-10733: the tier is a DELIBERATE pick (not the pure global/base default) when it equals this
      // (screen, model)'s persisted sticky — derived by `useQuantTierPicker`, which the picker also uses
      // to label a non-explicit tier as a suggestion (sc-22246). The worker honors an explicit pick (never
      // silently downtiers it); only a non-explicit default is capability-clamped.
      tierExplicit,
      showPidToggle,
      usePid,
      pidTarget,
      showDecoderPicker,
      decoder,
      hideReferenceStrength,
      ipAdapterScale,
      identityStructure,
      controlnetScale,
      variationStrength,
      trueCfgScale,
      img2imgStrength,
      supportsTextStyle,
      textStyleGain,
      viewAngles,
      viewAngle,
      faceRestore,
      controlActive,
      activeControlMode,
      controlPassthroughId,
      effectiveControlScale,
      controlOverlayId,
      // Krea 2 multi-phase denoise (sc-13885): the resolved gate + the serialized phase list. The
      // advanced builder emits `advanced.phases` only when active + non-empty, so a normal
      // single-phase Raw job (editor off, or any other model/mode) stays byte-for-byte unchanged.
      multiPhaseActive,
      phases: serializedPhases,
    },
    composeJobPrompt, mossEdit, mossPromptBatch,
    stackResolution: generalStack.length > 0 && composedStack.resolution ? parseResolution(composedStack.resolution) : null,
    promptCharLimit, caption, magicPromptBackend,
    batchTagsText, negativePromptEnabled: cfgNegativeEnabled,
  });

  // The Iris post-processing plan covers what the next run renders: the Studio size for a single
  // Generate, every distinct per-prompt [WxH] size (or the Studio size) for a prompt batch (S2).
  const restorePlanBody = useMemo(
    () =>
      restorePlanBodyForRenders({
        width,
        height,
        resolutions: datasetBatchMode
          ? datasetBatchState.items.map((item) => largestResolutionForRatio(Number(item.width), Number(item.height), resolutionOptions))
          : batchMode
          ? batchPrompts.map((line) => parsePromptResolution(line, resolutionOptions, sizeEnvelope, batchMegapixels).resolution)
          : [],
      }),
    [batchMode, datasetBatchMode, datasetBatchState.items, batchPrompts, height, width, resolutionOptions, sizeEnvelope, batchMegapixels],
  );
  const batchMissingKeys = missingKeys(batchPrompts, batchVariables);
  const batchGroupIssues = linkedGroupIssues(batchPrompts);
  let batchDimensionAdvice = null;
  if (uiOnlyDimensionAdvice && batchMode && !datasetBatchMode && batchTotal > 0) {
    for (const { prompt: directive } of iterateBatch(batchPrompts.map(leadingResolutionTemplate), batchVariables)) {
      const { resolution: itemResolution } = parsePromptResolution(directive, resolutionOptions, sizeEnvelope, batchMegapixels);
      const evaluation = evaluateModelDimensions({
        model: selectedModel,
        resolution: `${itemResolution?.width ?? width}x${itemResolution?.height ?? height}`,
        widthOverride: "",
        heightOverride: "",
      });
      if (evaluation.invalid) {
        batchDimensionAdvice = `Width and height must be between ${dimensionConstraints.min} and ${dimensionConstraints.max} and a multiple of ${dimensionConstraints.step}.`;
        break;
      }
    }
  }
  // A structured-caption model can batch, but only if the prompt-refiner is available to
  // auto-write a caption per resolved prompt (sc-9980).
  const batchStructuredExpandBlocked =
    structuredPromptModel && (magicModelMissing || typeof magicPrompt !== "function");
  const styleSelected = typeof activeStyleText === "string" && activeStyleText.trim() !== "";
  const stylePreviewActive = !structuredPromptModel && (styleSelected || appearance.active);
  const appearanceNegativePreview = cfgNegativeEnabled
    ? composeNegativePrompt(generalStack.length ? composedStack.negativePrompt : negativePrompt, appearance.resolved.negative) : "";
  // sc-13224: structured JSON-caption models apply the Style axis by merging into the caption's
  // `style_description.aesthetics` (see imageJobRequest.js), so the outgoing prompt is the injected,
  // re-serialized caption. Compute it here so the budget guard measures the ACTUAL string sent (the
  // caption grows against the 4000-char cap once a style is merged in). Only when a structured model
  // is in caption mode with a style selected; a null/empty style is a pass-through.
  const structuredStyleActive = structuredActive && styleSelected;
  const structuredStyledPrompt = structuredStyleActive
    ? serializeCaption(injectStyleIntoCaption(caption, activeStyleText))
    : null;
  // One summary per CTA (epic 10644): the button's `disabled` and the message it owes the
  // user come from the same issue list and cannot drift. Two independent rule sets — the
  // batch's problems must never disable single-image Generate. The drafts gather the
  // already-computed sub-results the rules turn into issues.
  const batchDraft = useMemo(
    () => ({
      activeProject,
      imageReferenceError: imageReference.error,
      imageReferencePending: imageReference.pending,
      batchStructuredExpandBlocked,
      batchTotal,
      missingKeys: batchMissingKeys,
      groupIssues: batchGroupIssues,
      dimensionAdvice: batchDimensionAdvice,
      nagError,
      refModError,
      decoderCapabilitiesPending,
      restorePlan: irisUpscale ? restorePlanStatus : null,
    }),
    [
      activeProject,
      imageReference.error,
      imageReference.pending,
      batchStructuredExpandBlocked,
      batchTotal,
      batchMissingKeys,
      batchGroupIssues,
      batchDimensionAdvice,
      nagError,
      refModError,
      decoderCapabilitiesPending,
      irisUpscale,
      restorePlanStatus,
    ],
  );
  // sc-13131 / sc-13133: the live composed-prompt preview for the selected Style Catalog entry, and
  // the budget the composed string spends against the backend cap. ANTI-DRIFT: composeJobPrompt is
  // the shared prompt-only primitive used by both this preview and buildJobRequest, so the
  // previewed/measured string is byte-for-byte the prompt that will be sent without rebuilding the
  // entire request on every keystroke (preset stack folds into the prompt FIRST, the style's
  // Subject:/Style: wrap is applied LAST — see imageJobRequest.js). Its memo dependencies track the
  // prompt text, selected style, and active preset stack. Only active for
  // free-text models with a style actually selected: structured-caption models (Ideogram) merge the
  // style into the caption's `aesthetics` instead (sc-13224), so there's no Subject:/Style: prose
  // to preview, and a null/empty styleText is a pass-through with nothing extra to preview and no
  // style-composition budget to guard.
  const styledPreviewPrompt = useMemo(
    () =>
      stylePreviewActive
        ? composeJobPrompt({ promptToSend: prompt }).composedPrompt
        : null,
    [composeJobPrompt, prompt, stylePreviewActive],
  );
  const generateDraft = useMemo(
    () => ({
      activeProject,
      imageReferenceError: imageReference.error,
      imageReferencePending: imageReference.pending,
      structuredActive,
      captionHasContent,
      tensorConditioning: mossEdit && Boolean(mossImageAdvanced.positive),
      prompt,
      dimensionAdvice,
      // sc-13133 / sc-13224: measure the COMPOSED outgoing prompt against the cap, but only when a
      // style is active (styleless behavior unchanged). For prose that is the Subject:/Style:
      // composition; for a structured model it is the style-injected, re-serialized caption. Either
      // string is exactly what the run submits, so the cap is measured on IT.
      styleActive: stylePreviewActive || structuredStyleActive,
      composedPrompt: styledPreviewPrompt ?? structuredStyledPrompt ?? "",
      promptCharLimit,
      mode,
      characterId,
      // Edit needs a source (single) or ≥1 reference (multiReference); a required edit LoRA must be
      // downloaded first. Both silently gate Generate — the empty picker / the source-band download
      // note are the visible affordances.
      editSourceMissing:
        mode === "edit_image" && !datasetBatchMode && (multiReference ? !referenceAssetIds.length : !sourceAssetId),
      editLoraMissing: editLoraRequiredMissing,
      presetMissing: presetValidationResult.missing,
      presetIncompatible: presetValidationResult.incompatible,
      loraIncompatible: selectedLoraValidationResult.incompatible,
      modelName: selectedModel?.name,
      // Multi-phase denoise problems (sc-13885): an enabled-but-broken phase list blocks Generate.
      multiPhaseIssues: multiPhaseValidationIssues,
      nagError,
      refModError,
      decoderCapabilitiesPending,
      restorePlan: irisUpscale ? restorePlanStatus : null,
    }),
    [
      activeProject,
      imageReference.error,
      imageReference.pending,
      structuredActive,
      captionHasContent,
      mossEdit, mossImageAdvanced,
      prompt,
      dimensionAdvice,
      stylePreviewActive,
      structuredStyleActive,
      styledPreviewPrompt,
      promptCharLimit,
      structuredStyledPrompt,
      mode,
      datasetBatchMode,
      characterId,
      multiReference,
      referenceAssetIds,
      sourceAssetId,
      editLoraRequiredMissing,
      presetValidationResult,
      selectedLoraValidationResult,
      selectedModel,
      multiPhaseValidationIssues,
      nagError,
      refModError,
      decoderCapabilitiesPending,
      irisUpscale,
      restorePlanStatus,
    ],
  );
  const batchValidity = useValidation(imageBatchValidation, batchDraft, undefined);
  const generateValidity = useValidation(imageGenerateValidation, generateDraft, undefined);
  const datasetBatchValidity = useValidation(imageDatasetBatchValidation, {
    generateDraft, datasetId: datasetBatchState.datasetId, total: batchTotal,
    batchStructuredExpandBlocked,
    loading: datasetBatchState.loading || loadingTrainingDatasets,
    error: datasetBatchState.error || trainingDatasetsError || mossEditError,
    tensorConditioning: mossEdit && Boolean(mossImageAdvanced.positive),
  });
  const effectiveBatchValidity = datasetBatchMode ? datasetBatchValidity : batchValidity;
  let portableDraft = null;
  let draftError = "";
  // Build the outgoing request even when a separate form requirement is unmet. The portable
  // validator owns option refusals, including model geometry and reference limits.
  if (!batchMode && selectedModel && (!structuredPromptModel || structuredActive)) {
    try {
      portableDraft = buildJobRequest({
        promptToSend: structuredPromptModel ? serializeCaption(caption) : prompt,
        submitIntent: prompt,
        sendStructured: Boolean(structuredPromptModel),
        submitCaption: caption,
        submitBackend: magicPromptBackend,
      });
    } catch (error) { draftError = error.message; }
  }
  const portableFeedback = usePortableFeedback(
    "image", portableDraft, selectedModel,
    Boolean(prompt.trim() || (structuredActive && captionHasContent) || (mossEdit && mossImageAdvanced.positive)),
  );
  const portableRefusal = portableFeedback?.state === "invalid" ? portableFeedback.refusal : null;
  let portableBatchRevision = null;
  if (batchMode && !datasetBatchMode && selectedModel && !structuredPromptModel && batchTotal > 0) {
    try {
      portableBatchRevision = JSON.stringify({
        common: buildBatchJobRequest(""), batchPrompts, batchVariables, resolutionOptions, sizeEnvelope, batchMegapixels,
      });
    } catch { /* The server checks requests built from this draft. */ }
  }
  const portableBatchFeedback = usePortableBatchFeedback(
    "image",
    portableBatchRevision,
    function* batchRequests() {
      for (const { prompt: resolvedPrompt } of iterateBatch(batchPrompts, batchVariables)) {
        const { prompt: cleanPrompt, resolution: itemResolution } =
          parsePromptResolution(resolvedPrompt, resolutionOptions, sizeEnvelope, batchMegapixels);
        yield buildBatchJobRequest(cleanPrompt, { resolution: itemResolution });
      }
    },
    selectedModel,
    Boolean(portableBatchRevision),
  );
  const portableBatchRefusal = portableBatchFeedback?.result.state === "invalid"
    ? portableBatchFeedback.result.refusal : null;
  // The batch items `buildBatchJobRequest` shortens to the model's prompt ceiling: a note beside
  // Run, never a gate. Bounded so a huge inline-alternation product cannot stall a render.
  const batchClipNoticeText = useMemo(() => {
    if (!batchMode || datasetBatchMode || structuredPromptModel || batchTotal === 0) return null;
    const items = [];
    let total = 0;
    let index = 0;
    for (const { prompt: resolvedPrompt } of iterateBatch(batchPrompts, batchVariables)) {
      index += 1;
      if (index > BATCH_CLIP_SCAN_LIMIT) break;
      const { prompt: cleanPrompt } = parsePromptResolution(resolvedPrompt, resolutionOptions);
      const { clipped } = fitPromptToLimit(cleanPrompt, promptCharLimit,
        (candidate) => composeJobPrompt({ promptToSend: candidate }).composedPrompt);
      if (clipped) {
        total += 1;
        if (items.length < 8) items.push(index);
      }
    }
    return batchClipNotice({ items, total, limit: promptCharLimit, modelName: selectedModel?.name });
  }, [batchMode, datasetBatchMode, structuredPromptModel, batchTotal, batchPrompts, batchVariables, resolutionOptions,
    promptCharLimit, composeJobPrompt, selectedModel?.name]);
  // `submitting` is a busy gate, not a rule. `batchTotal === 0` is a requirement (silent),
  // already folded into batchValidity — no need to repeat it here.
  const batchRunDisabled =
    !effectiveBatchValidity.ready || ["invalid", "server-required"].includes(portableBatchFeedback?.result.state) || !selectedModelServesMode || replayTierUnavailable || Boolean(characterReferenceError) || !mossComponents.ready || Boolean(mossEditError) || Boolean(h3BatchExpandTooMany) || Boolean(batchRun?.submitting) || submitting;
  // The two conditions whose message has its own home stay explicit gates: a structured
  // caption's field errors live in the builder, and a Mac block prints its own note.
  const {
    replaceBatchRun,
    runBatch,
    cancelBatchRun,
    batchRunProgress
  } = useImageBatchRun({
    backgroundImageBatch,
    batchRun,
  activeProject,
  jobs,
  jobAction,
  setBatchRun,
  BATCH_ACTIVE_JOB_LIMIT,
  preflightError,
  setBatchError,
  batchTotal,
  BATCH_RENDER_CAP,
  setBatchConfirmPending,
  batchPrompts,
  batchVariables,
  resolutionOptions,
  sizeEnvelope,
  batchMegapixels,
  structuredPromptModel,
  batchJobCount: datasetBatchMode ? datasetBatchState.items.length : batchJobCount,
  datasetBatch: datasetBatchMode ? {
    datasetId: datasetBatchState.datasetId, items: datasetBatchState.items.map(({ id, path }) => ({ id, path })), prompt,
  } : null,
  batchNegativePrompts,
  selectedModel,
  token,
  buildBatchJobRequest,
  onMagicExpand: createBatchMagicExpand({ magicPrompt, width, height, model }),
  batchExpansion: h3BatchExpandOn ? createBatchExpansion({
    expandPrompt: h3ImageExpandPrompt,
    expanderModel: h3ExpandModel,
    modelId: model, referenceAssetIds: qwenRewriteReferenceIds,
    useSizes: h3BatchUseSizes, selectedModel, resolution,
  }) : null,
  createImageJob
  });
  // SW-7478: run a returned batch only on a render whose model defaults have settled. A
  // main-navigation return that also switched the model renders once with the reset effect's
  // values still queued; that render waits (bumping the counter) and the next one runs.
  const rolledBatchModelSettled = advancedDefaultsModel.current === model;
  useEffect(() => {
    if (!rolledBatchRun) return;
    if (!rolledBatchModelSettled) return setRolledBatchRun((count) => count + 1);
    setRolledBatchRun(0);
    runBatch(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rolledBatchRun]);
  const generateDisabled =
    submitting ||
    Boolean(draftError) ||
    portableFeedbackBlocks(portableFeedback) ||
    replayTierUnavailable ||
    Boolean(characterReferenceError) ||
    !mossComponents.ready ||
    Boolean(mossEditError) ||
    !selectedModelServesMode ||
    !generateValidity.ready ||
    (structuredActive && !captionValidation?.ok) ||
    retiredUpscaleEngine ||
    Boolean(macActiveModeBlock);

  // The Structure tool's reveal contract (formerly the ControlPanel disclosure's own): a workflow
  // launch that carries shared poses opens it on that launch, and a reset that clears replayed
  // poses (a model switch, a fresh non-recipe launch) closes it. A restored `promptTool` is left
  // alone on mount.
  const structureRevealToken = showControlPanel && workflowPoses.length ? launchRequest?.id ?? null : null;
  const structureRevealMounted = useRef(false);
  useEffect(() => {
    const mounted = structureRevealMounted.current;
    structureRevealMounted.current = true;
    if (structureRevealToken) {
      setPromptTool("structure");
    } else if (mounted && poseLibraryReplayOpen === false) {
      setPromptTool((current) => (current === "structure" ? null : current));
    }
  }, [structureRevealToken, poseLibraryReplayOpen]);

  // Strict-control panel (epic 8236, sc-8245): pose / canny / depth structure lock for the
  // text-to-image backbones whose `ui.controlModes` advertises it. It is the "Structure" prompt
  // tool's assist panel (studio layout simplification): one panel at a time under the prompt box,
  // beside Image reference — both guide the render from an image. Pose reuses the library picker
  // (one image per pose); canny/depth take an uploaded control image + a preprocess-vs-use-as-is
  // toggle. The request wiring lives in submit() — controlMode / sourceAssetId|advanced.controlImage
  // / advanced.controlScale.
  const structurePanel = showControlPanel ? (
    <React.Suspense fallback={<p className="muted">Loading Structure…</p>}>
      <ControlPanel
        embedded
        supportedModes={controlModes}
        controlMode={activeControlMode}
        onControlModeChange={setControlMode}
        selectedPoseIds={selectedPoseIds}
        onTogglePose={(id) =>
          setSelectedPoseIds((ids) =>
            ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id],
          )
        }
        onClearPoses={() => setSelectedPoseIds([])}
        loadUserPoses={loadUserPoses}
        extraPoses={workflowPoses}
        preferredPoseCategory={workflowPoses.length ? WORKFLOW_POSE_CATEGORY : null}
        poseBlockText={macPoseBlock ? macPoseBlock.text : null}
        controlImageAssetId={controlImageAssetId}
        onControlImageChange={setControlImageAssetId}
        controlImagePassthrough={effectiveControlPassthrough}
        onControlImagePassthroughChange={setControlImagePassthrough}
        controlImageAssets={
          activeControlMode === "depth" ? [...depthControlAssets, ...editImageAssets] : editImageAssets
        }
        importAsset={importAsset}
        projectId={activeProject?.id}
        characters={characters}
        controlScaleConfig={controlScaleConfig}
        controlScale={effectiveControlScale}
        onControlScaleChange={setControlScale}
        controlOverlayBaseModel={controlOverlayBaseModel}
        selectedOverlayId={controlOverlayId}
        onOverlayChange={setControlOverlayId}
      />
    </React.Suspense>
  ) : null;

  const panelValidationIssues = portableRefusal
    ? [...generateValidity.surfaced, issue.error(portableRefusal.field, portableRefusal.detail)]
    : generateValidity.surfaced;
  const panelValidationSummary = summarize(panelValidationIssues);

  // Screen-level status lines, shown with the composer's own directly under the prompt box.
  const composerStatusLines = (
    <>
      {macActiveModeBlock ? <p className="mac-gating-note">{macActiveModeBlock.text}</p> : null}

      {decoderCapabilitiesPending && macCapabilitiesError ? (
        <div className="inline-warning decoder-capability-recovery" role="alert">
          <span>{macCapabilitiesError} The restored decoder has not been changed.</span>
          <div className="decoder-capability-recovery-actions">
            <button
              className="secondary-action"
              disabled={macCapabilitiesLoading || typeof refreshMacCapabilities !== "function"}
              onClick={() => refreshMacCapabilities?.()}
              type="button"
            >
              {macCapabilitiesLoading ? "Retrying…" : "Retry"}
            </button>
            <button
              className="secondary-action"
              onClick={() => setDecoder("native")}
              type="button"
            >
              Use Native VAE
            </button>
          </div>
        </div>
      ) : null}

      {builderPlainNotice && structuredPromptModel && promptMode === "plain" && captionFilled ? (
        <p className="prompt-hint" role="status">
          Generate will use the Prompt Builder prompt in Plain text, not the structured caption in the Builder tab.
        </p>
      ) : null}
      <ValidationSummary issues={panelValidationIssues} label="Generate errors" />
      {portableFeedbackStatus(portableFeedback) ? <p role="status">{portableFeedbackStatus(portableFeedback)}</p> : null}
      {portableFeedbackStatus(portableBatchFeedback?.result) ? <p role="status">{portableFeedbackStatus(portableBatchFeedback.result)}</p> : null}
    </>
  );

  const settingsSummaries = imageSettingsTabSummaries({
    datasetBatchMode,
    selectedModel,
    width,
    height,
    sizeEnvelope,
    count: datasetBatchMode ? 1 : count,
    showTierPicker,
    quantTier,
    userSelectedLoraCount,
    styleAxisAvailable,
    styleId,
    selectedPreset,
    generalStackCount: generalStack.length,
    appearanceActive: appearance.active,
    mossDmd,
    mossDmdSteps,
    stepsOverride,
    guidanceOverride,
    seed,
    upscaleEnabled,
    upscaleFactor,
    hiresFixEnabled,
    hiresFixUpscaleBy,
    usePid: showPidToggle && usePid,
    pidTarget,
    decoder: showDecoderPicker ? decoder : "native",
    transparentBackground: showTransparencyToggle(selectedModel) && transparentBackground,
  });

  return (
    <ModelAvailabilityGate
      ready={modelReady}
      initializing={modelCatalogStatus === "idle" || modelCatalogStatus === "loading"}
      title="Image Studio needs an image model"
      description={refModState.notice ?? (
        <>
          Download a recommended image model to start generating.{" "}
          <HelpLink anchor="getting-an-image-model" topic="image-studio" />
        </>
      )}
      offers={modelOffers}
      downloadJobs={modelDownloadJobs}
      onDownload={createModelDownloadJob}
      onOpenModels={() => setActiveView("Models")}
      onOpenQueue={onOpenQueue}
      onCancelJob={onCancelJob}
    >
    <section className="page-frame image-studio">
      {refModState.notice ? (
        <p className="inline-warning" role="status">
          {refModState.notice}{" "}
          <button className="secondary-action" onClick={() => setActiveView("Models")} type="button">Open Models</button>{" "}
          <button className="secondary-action" onClick={refModState.dismissNotice} type="button">Dismiss</button>
        </p>
      ) : null}
      <form className="studio-shell" onSubmit={submit}>
        <WorkPanel className="studio-work-panel image-compose-panel">
          {isIdeogram46(model) && <Ideogram46Controls options={ideogram46} onChange={setIdeogram46} edit={mode === "edit_image"} />}
          <ImagePromptComposer
            mode={mode}
            handleModeChange={handleModeChange}
            macModeTabBlock={macModeTabBlock}
            batchMode={batchMode}
            datasetBatchMode={datasetBatchMode}
            datasetBatchState={datasetBatchState}
            datasets={trainingDatasets}
            loadingDatasets={loadingTrainingDatasets}
            refreshDatasets={refreshTrainingDatasets}
            setBatchMode={setBatchMode}
            openGuide={openGuide}
            onOpenPresets={onOpenPresets}
            batchPromptsText={batchPromptsText}
            batchTagsText={batchTagsText}
            setBatchTagsText={setBatchTagsText}
            resolutionOptions={resolutionOptions}
            sizeEnvelope={sizeEnvelope}
            batchMegapixels={batchMegapixels}
            setBatchPromptsText={setBatchPromptsText}
            batchVariableValues={batchVariableValues}
            setBatchVariableValues={setBatchVariableValues}
            batchImagesPerPrompt={batchImagesPerPrompt}
            promptBatches={promptBatches}
            activeProject={activeProject}
            batchName={batchName}
            setBatchName={setBatchName}
            batchScope={batchScope}
            setBatchScope={setBatchScope}
            loadedBatchId={loadedBatchId}
            handleSaveBatch={handleSaveBatch}
            handleNewBatch={handleNewBatch}
            handleLoadBatch={handleLoadBatch}
            handleDeleteBatch={handleDeleteBatch}
            handleImportBatch={handleImportBatch}
            batchBusy={batchBusy}
            batchError={batchError}
            batchValidity={effectiveBatchValidity}
            portableBatchRefusal={portableBatchRefusal}
            batchClipNotice={batchClipNoticeText}
            portableBatchRefusalIndex={portableBatchFeedback?.index}
            portableBatchCheckedCount={["valid", "partial"].includes(portableBatchFeedback?.result.state) ? portableBatchFeedback.index : null}
            batchTotal={batchTotal}
            batchRun={batchRun}
            batchRunProgress={batchRunProgress}
            cancelBatchRun={cancelBatchRun}
            replaceBatchRun={replaceBatchRun}
            batchConfirmPending={batchConfirmPending}
            runBatch={runBatch}
            setBatchConfirmPending={setBatchConfirmPending}
            batchRunDisabled={batchRunDisabled}
            structuredPromptModel={structuredPromptModel}
            caption={caption}
            setCaption={setCaption}
            captionValidation={captionValidation}
            promptMode={promptMode}
            setPromptMode={setPromptMode}
            prompt={prompt}
            promptTextareaProps={promptTokenInsertion.textareaProps}
            setPromptFromUser={setPromptFromUser}
            onOpenPromptBuilder={onOpenPromptBuilder}
            magicPrompt={magicPrompt}
            onMagicExpand={onMagicExpand}
            magicModelMissing={magicModelMissing}
            refineModel={refineModel}
            createModelDownloadJob={createModelDownloadJob}
            onReferenceImageLoaded={onReferenceImageLoaded}
            resolutionSnapKey={resolutionSnapKey}
            imageCaption={imageCaption}
            onImageCaption={onImageCaption}
            editImageAssets={editImageAssets}
            characters={characters}
            importAsset={importAsset}
            visionCaptionReady={visionCaptionReady}
            loopModel={loopModel}
            visionCaptionOffers={visionCaptionOffers}
            modelDownloadJobs={modelDownloadJobs}
            setActiveView={setActiveView}
            onOpenQueue={onOpenQueue}
            onCancelJob={onCancelJob}
            generateDisabled={generateDisabled}
            submitting={submitting}
            expanding={expanding}
            replayTierUnavailable={replayTierUnavailable}
            quantTier={quantTier}
            setRecipeTierRequest={setRecipeTierRequest}
            submitError={draftError || submitError}
            promptTokenNotice={promptTokenNotice}
            promptHint={promptHint}
            suggestions={suggestions}
            supportsImg2img={supportsImg2img}
            promptTool={promptTool}
            togglePromptTool={togglePromptTool}
            img2imgReferenceAssetId={img2imgReferenceAssetId}
            imageReference={imageReference}
            changeImg2imgReferenceAssetId={changeImg2imgReferenceAssetId}
            img2imgStrengthConfig={img2imgStrengthConfig}
            setImg2imgStrength={setImg2imgStrength}
            img2imgStrength={img2imgStrength}
            imageDescribe={imageDescribe}
            qwenRewriteAvailable={!datasetBatchMode && qwenRewriteAvailable}
            onImageDescribe={onImageDescribe}
            promptGuide={promptGuide}
            model={model}
            refinePrompt={refinePrompt}
            handleApplyProposedSize={handleApplyProposedSize}
            qwenRewriteReferenceIds={qwenRewriteReferenceIds}
            qwenRewriteModel={qwenRewriteModel}
            qwenRewritePrompt={qwenRewritePrompt}
            h3ExpandAvailable={!datasetBatchMode && h3ExpandAvailable}
            h3BatchExpandOn={h3BatchExpandOn}
            batchJobCount={batchJobCount}
            h3BatchExpandTooMany={h3BatchExpandTooMany}
            h3BatchUseSizes={h3BatchUseSizes}
            setH3BatchUseSizes={setH3BatchUseSizes}
            h3ExpandModel={h3ExpandModel}
            h3ExpandPrompt={h3Expander.prompt}
            h3ExpandPicker={h3Expander.picker}
            resolution={resolution}
            selectedModel={selectedModel}
            structureAvailable={showControlPanel}
            structurePanel={structurePanel}
            statusLines={composerStatusLines}
          />

        {mode === "edit_image" || mode === "character_image" || flux3LayoutAvailable ? (
          <section aria-label="Inputs" className="studio-grid studio-inputs">
            <span className="eyebrow span-full studio-inputs-label">Inputs</span>
            {mode === "edit_image" || orderedCharacterActive ? (
              <>
                {datasetBatchMode ? null : isIdeogram46(model) ? <MossReferencePicker legend="Ordered reference images" max={Infinity} assets={editImageAssets} characters={characters} projectId={activeProject?.id} importAsset={importAsset} assetIds={referenceAssetIds} onChange={changeReferenceAssetIds} reuseDatasetSources /> : mossEdit ? <>
                  <div className="span-full"><MossReferencePicker assets={editImageAssets} characters={characters} projectId={activeProject?.id} importAsset={importAsset} assetIds={referenceAssetIds} onChange={changeReferenceAssetIds} onFirstImageSelected={requestEditAspectSnap} max={maxStudioReferences} reuseDatasetSources /></div>
                  <GeneratedOptionControl
                    binding={{
                      className: "span-full",
                      model: selectedModel,
                      token,
                      jobs,
                      options: mossImageEdit,
                      onChange: setMossImageEdit,
                      mossAdvanced: mossImageAdvanced,
                      onAdvancedChange: setMossImageAdvanced,
                      assets,
                      importAsset,
                      promptBatch: mossPromptBatch,
                      onPromptBatchChange: (batch) => {
                        setMossPromptBatch(batch);
                        if (batch.length) setPrompt(batch[0]);
                      },
                    }}
                    customRenderers={IMAGE_CUSTOM_RENDERERS}
                    spec={IMAGE_OPTION_REGISTRY.require("advanced.mossImageEdit")}
                  />
                  {mossEditError ? <p role="alert">{mossEditError}</p> : null}
                </> : multiReference ? (
                  // sc-6211: FLUX.2-dev multi-reference edit — pick 1–N reference images that the
                  // model combines/edits (Conditioning::MultiReference). Sends the plural
                  // `referenceAssetIds`; a single pick reduces to the normal single-reference edit.
                  <div className="span-2 studio-input-cell"><ImageEditSourcePickerField
                    assets={editImageAssets}
                    buttonLabel="Select images"
                    changeLabel="Edit references"
                    characters={characters}
                    emptyLabel="No reference images selected"
                    importAsset={importAsset}
                    label={
                      maxStudioReferences != null
                        ? `Reference images (up to ${maxStudioReferences}, in order)`
                        : "Reference images"
                    }
                    multiple
                    onChange={changeReferenceAssetIds}
                    projectId={activeProject?.id}
                    values={referenceAssetIds}
                    reuseDatasetSources
                  /></div>
                ) : null}
                {/* sc-24113: the ORDER of these references is part of the request for a model whose
                    template numbers them, so show it and let the user change it. Instance owners
                    keep removal available through the last reference and the explicit empty state. */}
                {datasetBatchMode || mossEdit || isIdeogram46(model) ? null : multiReference ? (
                  <div className="span-2 studio-input-cell"><OrderedReferenceList
                    assetIds={referenceAssetIds}
                    itemKeys={flux3LayoutAvailable ? layoutReferences.map(({ id }) => id) : undefined}
                    onMove={flux3LayoutAvailable ? moveFlux3Reference : undefined}
                    onRemove={flux3LayoutAvailable ? removeFlux3Reference
                      : (index) => changeReferenceAssetIds(referenceAssetIds.filter((_, at) => at !== index))}
                    labelFor={assetLabelFor}
                    onChange={changeReferenceAssetIds}
                    // SW-7101: MiniMax-H3-Image names each reference `<Picture N>` in its prompt.
                    tokenFor={(index) => referencePromptToken(selectedModel, index)}
                    onInsertToken={promptTokenInsertion.insert}
                  /></div>
                ) : (
                  <>
                    <div className="studio-input-cell"><ImageEditSourcePickerField
                      assets={editImageAssets}
                      buttonLabel="Select image"
                      characters={characters}
                      emptyLabel="No source image selected"
                      importAsset={importAsset}
                      label={editReferences ? "Image 1" : "Source image"}
                      onChange={changeSourceAssetId}
                      projectId={activeProject?.id}
                      value={sourceAssetId}
                      reuseDatasetSources
                    /></div>
                    {/* Optional second source for a two-reference edit (epic 10871 P1.3). Any two
                        images in a fixed order: the source above is image 1 (required); this is
                        image 2 (optional). Only rendered when the model declares `ui.editReferences`. */}
                    {editReferences ? (
                      <>
                        <div className="studio-input-cell"><ImageEditSourcePickerField
                          assets={editImageAssets}
                          buttonLabel="Select image"
                          characters={characters}
                          clearable
                          emptyLabel="No second image selected (optional)"
                          importAsset={importAsset}
                          label={editReferences.secondaryLabel ?? "Image 2 (optional)"}
                          onChange={changeEditSecondAssetId}
                          projectId={activeProject?.id}
                          value={editSecondAssetId}
                          reuseDatasetSources
                        /></div>
                        {editReferences.secondaryHint ? (
                          <p className="field-hint span-2">{editReferences.secondaryHint}</p>
                        ) : null}
                      </>
                    ) : null}
                  </>
                )}
                <div className="span-2 studio-input-cell"><FitModeControl
                  value={effectiveFitMode(fitMode, editInpaintCapable)}
                  onChange={setFitMode}
                  inpaintCapable={editInpaintCapable}
                /></div>
                {/* Krea-style edit LoRA (epic 10871, P4.1): managed for the user — no manual
                    picking. Applied automatically once installed; a one-click download when not
                    (the base can't edit without it, R5). Inert for edit models that need none. */}
                {editLora ? (
                  editLoraInstalled ? (
                    <div className="span-2 studio-input-cell edit-lora-managed">
                      <p className="field-hint" role="status">
                        <Icon.Sparkle size={13} /> {editLora.name} is applied automatically for editing.
                      </p>
                      {/* Identity strength (sc-11798): the managed edit LoRA is hidden from the manual
                          picker, so expose its apply weight here. `effectiveLoraWeight`/`setLoraWeight`
                          already back the value, and `buildLorasPayload` serializes it into the edit
                          LoRA's payload `weight` — higher = stronger identity/edit conditioning. */}
                      <div className="lora-slot-weight edit-lora-strength">
                        <label>
                          <span>Identity strength</span>
                          <span className="lora-slot-weight-value">
                            {effectiveLoraWeight(editLora).toFixed(2)}
                          </span>
                        </label>
                        <input
                          aria-label={`${editLora.name} identity strength`}
                          max="2"
                          min="0"
                          onChange={(event) => setLoraWeight(editLora.id, Number(event.target.value))}
                          step="0.05"
                          type="range"
                          value={effectiveLoraWeight(editLora)}
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="inline-warning edit-lora-download span-2">
                      <span>
                        {editLora.name} is required to edit — the base can’t edit without it.
                      </span>
                      <button
                        type="button"
                        className="secondary-action"
                        onClick={requestEditLoraDownload}
                        disabled={editLoraDownloadRequested}
                      >
                        {editLoraDownloadRequested ? "Downloading…" : "Download"}
                      </button>
                    </div>
                  )
                ) : null}
              </>
            ) : null}

            {mode === "character_image" ? (
              <>
                <CharacterLookFields characters={characters} characterId={characterId} lookId={characterLookId}
                  onCharacterChange={changeCharacterId} onLookChange={setCharacterLookId} characterPlaceholder="Select character" />
                {flux3LayoutAvailable && !orderedCharacterReferences ? <button className="studio-input-action" type="button"
                  onClick={() => changeReferenceAssetIds(referenceAssetId ? [referenceAssetId] : [])}>Edit reference images</button> : null}
                {characterReferenceError ? <p className="inline-warning" role="alert">{characterReferenceError}</p> : null}
                {characterId ? (
                  characterReferences.length ? (
                    <div className="character-reference-picker span-full">
                      <span className="reference-picker-label">Reference identity</span>
                      <div className="reference-thumb-row">
                        {characterReferences.map((reference) => (
                          <button
                            aria-label={`Use ${reference.asset?.displayName ?? reference.assetId} as reference`}
                            aria-pressed={reference.assetId === referenceAssetId}
                            className={reference.assetId === referenceAssetId ? "reference-thumb active" : "reference-thumb"}
                            key={reference.assetId}
                            onClick={() => changeReferenceAssetId(reference.assetId)}
                            title={reference.asset?.displayName ?? reference.assetId}
                            type="button"
                          >
                            {reference.asset ? <AssetMedia asset={reference.asset} controls={false} /> : <span>Missing asset</span>}
                          </button>
                        ))}
                      </div>
                      {hideReferenceStrength ? null : (
                        <label className="reference-strength">
                          {referenceStrengthCfg?.label ??
                            (identityStructure ? "Identity strength" : "Reference strength")}
                          <input
                            max={referenceStrengthCfg?.max ?? 1}
                            min={referenceStrengthCfg?.min ?? 0}
                            onChange={(event) => setIpAdapterScale(Number(event.target.value))}
                            step={referenceStrengthCfg?.step ?? 0.05}
                            type="range"
                            value={ipAdapterScale}
                          />
                          <span>{ipAdapterScale.toFixed(2)}</span>
                        </label>
                      )}
                      {identityStructure ? (
                        <label className="reference-strength">
                          {identityStructure.label ?? "Identity structure"}
                          <input
                            max={identityStructure.max ?? 1}
                            min={identityStructure.min ?? 0}
                            onChange={(event) => setControlnetScale(Number(event.target.value))}
                            step={identityStructure.step ?? 0.05}
                            type="range"
                            value={controlnetScale}
                          />
                          <span>{controlnetScale.toFixed(2)}</span>
                        </label>
                      ) : null}
                      {variationStrength ? (
                        <label className="reference-strength">
                          {variationStrength.label ?? "Variation"}
                          <input
                            max={variationStrength.max ?? 10}
                            min={variationStrength.min ?? 1}
                            onChange={(event) => setTrueCfgScale(Number(event.target.value))}
                            step={variationStrength.step ?? 0.5}
                            type="range"
                            value={trueCfgScale}
                          />
                          <span>{trueCfgScale.toFixed(2)}</span>
                        </label>
                      ) : null}
                      {viewAngles ? (
                        <label className="reference-strength">
                          View angle
                          <select onChange={(event) => setViewAngle(event.target.value)} value={viewAngle}>
                            <option value="">Match reference</option>
                            {viewAngles.map((angle) => (
                              <option key={angle.id} value={angle.id}>
                                {angle.label}
                              </option>
                            ))}
                          </select>
                        </label>
                      ) : null}
                      {poseLibrary && macPoseBlock ? (
                        <p className="mac-gating-note">{macPoseBlock.text}</p>
                      ) : poseLibrary ? (
                        <GeneratedOptionDisclosure
                          className="pose-library-details"
                          onToggle={(event) => setPoseLibraryReplayOpen(event.currentTarget.open)}
                          open={poseLibraryReplayOpen || undefined}
                          summary={`Pose library${selectedPoseIds.length ? ` · ${selectedPoseIds.length} selected` : ""}`}
                        >
                          <GeneratedOptionPanel
                            as={React.Fragment}
                            customRenderers={IMAGE_CUSTOM_RENDERERS}
                            items={[
                              {
                                id: "advanced.poses",
                                skipPredicate: true,
                                binding: {
                                  extraPoses: workflowPoses,
                                  loadUserPoses,
                                  onClear: () => setSelectedPoseIds([]),
                                  onToggle: (id) =>
                                    setSelectedPoseIds((ids) =>
                                      ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id],
                                    ),
                                  selectedIds: selectedPoseIds,
                                  preferredCategory: workflowPoses.length ? WORKFLOW_POSE_CATEGORY : null,
                                },
                              },
                              {
                                id: "advanced.faceRestore",
                                skipPredicate: true,
                                binding: {
                                  label: "Restore face (sharper identity; off keeps the raw render)",
                                  value: faceRestore,
                                  onChange: setFaceRestore,
                                },
                              },
                            ]}
                            registry={IMAGE_OPTION_REGISTRY}
                          />
                          <p className="muted">Selecting poses generates one image per pose (overrides Variations).</p>
                        </GeneratedOptionDisclosure>
                      ) : null}
                      <div className="guidance-strip">
                        <strong>Identity from reference</strong>
                        <span>
                          {identityStructure
                            ? "InstantID holds this person's face from the reference while the prompt drives the scene. Identity strength tunes likeness; Identity structure locks face geometry. Set a View angle to rotate the head (profiles, up/down, diagonals) with identity preserved. Raise Variations and leave the seed blank to explore takes."
                            : variationStrength && hideReferenceStrength
                            ? "Qwen's dual-control architecture (semantic + appearance) carries this reference's subject across new scenes and poses. Variation steers prompt-vs-reference balance: higher = more prompt-driven, lower = closer to the reference. Raise Variations and leave the seed blank to explore takes."
                            : variationStrength
                            ? "This reference's identity is carried across every variation. Reference strength tunes how strongly the reference conditions the result; Variation steers prompt adherence (raise for more variety, lower for closer to the reference). Raise Variations and leave the seed blank to explore takes."
                            : "This reference's identity is carried across every variation. Raise Variations and leave the seed blank to explore different takes."}
                        </span>
                      </div>
                    </div>
                  ) : (
                    <div className="guidance-strip span-full">
                      <strong>No approved reference</strong>
                      <span>Approve a reference image for this character in Character Studio to generate identity-preserving variations. Generating now uses the prompt only.</span>
                    </div>
                  )
                ) : (
                  <div className="guidance-strip span-full">
                    <strong>Select a character</strong>
                    <span>Choose a character with an approved reference image to copy its identity across variations.</span>
                  </div>
                )}
              </>
            ) : null}
            {/* Quick edits (Edit mode): the built-in edit instructions. A scene description is not
                an instruction, so Edit swaps the Try: suggestions for these. Free-text models only. */}
            {mode === "edit_image" && !structuredPromptModel ? (
              <div className="span-full studio-quick-edits">
                <React.Suspense fallback={null}>
                  <EditPromptTemplates onApply={setPromptFromUser} variant="studio" />
                </React.Suspense>
              </div>
            ) : null}
            {flux3LayoutAvailable ? (
              <GeneratedOptionControl
                binding={{
                  className: "span-full studio-flux3-layout",
                  value: flux3Layout,
                  onChange: setFlux3Layout,
                  width: width || 1024,
                  height: height || 1024,
                  references: layoutReferences.map((slot) => {
                    const asset = assets.find(({ id }) => id === slot.assetId);
                    return { ...slot, label: asset?.displayName ?? asset?.name ?? slot.assetId,
                      url: asset ? assetUrl(asset) : null, width: asset?.width, height: asset?.height };
                  }),
                }}
                customRenderers={IMAGE_CUSTOM_RENDERERS}
                spec={IMAGE_OPTION_REGISTRY.require("advanced.flux3_layout")}
              />
            ) : null}
          </section>
        ) : null}

          {/* Settings (studio layout simplification): one tab strip along the bottom of the compose
              panel. Each tab names a group and summarises its values; picking a tab opens its panel
              underneath (only the open one is mounted). Must stay the LAST child of the work panel —
              it bleeds to the panel's edges and rounds its bottom corners. */}
          <StudioSettingsTabs
            active={settingsTab}
            className="image-settings-tabs"
            onChange={setSettingsTab}
            tabs={[
              {
                id: "model",
                label: "Model & output",
                summary: settingsSummaries.model,
                attention: Boolean(selectedModel?.updateAvailable),
                attentionLabel: "Model update available",
                content: (
                  <ImageModelSettings
                    datasetBatchMode={datasetBatchMode}
                    selectedModel={selectedModel}
                    setModel={handleModelChange}
                    model={model}
                    pickerModels={pickerModels}
                    modeLabel={modeLabel}
                    setActiveView={setActiveView}
                    createModelDownloadJob={createModelDownloadJob}
                    mossEdit={mossEdit}
                    mossDmd={mossDmd}
                    mossImage={mossImage}
                    selectMossAcceleration={selectMossAcceleration}
                    mossComponents={mossComponents}
                    mossDownload={mossDownload}
                    mossDownloadProgress={mossDownloadProgress}
                    downloadMossAcceleration={downloadMossAcceleration}
                    handleResolutionChange={handleResolutionChange}
                    resolution={resolution}
                    sizeEnvelope={sizeEnvelope}
                    sizeRequest={sizeRequest}
                    setSizeRequest={setSizeRequest}
                    patchGridNotice={patchGridNotice}
                    nativeResolutionNotice={nativeResolutionNotice}
                    setCount={setCount}
                    count={count}
                    showTierPicker={showTierPicker}
                    quantTier={quantTier}
                    handleTierChange={handleTierChange}
                    tierPickerItems={tierPickerItems}
                    tierSwitching={tierSwitching}
                    tierSuggested={tierSuggested}
                    confirmTier={confirmTier}
                    tierBelowFloor={tierBelowFloor}
                    qualityFloor={qualityFloor}
                    tierExplicit={tierExplicit}
                    moss={moss}
                    setRequestedGpu={setRequestedGpu}
                    requestedGpu={requestedGpu}
                    gpuOptions={gpuOptions}
                    supportsTextEncoderSelection={supportsTextEncoderSelection}
                    setTextEncoderModel={setTextEncoderModel}
                    selectedTextEncoderModel={selectedTextEncoderModel}
                    textEncoderOptions={textEncoderOptions}
                    selectedTextEncoderAvailable={selectedTextEncoderAvailable}
                    defaultTextEncoderId={defaultTextEncoderId}
                    activeBackend={activeBackend}
                    flashAttn={flashAttn}
                    setFlashAttn={setFlashAttn}
                    lossyAttention={lossyAttention}
                    setLossyAttention={setLossyAttention}
                    lossyAttentionError={lossyAttentionError}
                    promptEnhance={promptEnhance}
                    enhancePrompt={enhancePrompt}
                    setEnhancePrompt={setEnhancePrompt}
                    validationSummary={panelValidationSummary}
                  />
                ),
              },
              {
                id: "loras",
                label: "LoRAs",
                summary: settingsSummaries.loras,
                changed: settingsSummaries.lorasChanged,
                content: (
                  <ImageLoraSettings
                    selectedModel={selectedModel}
                    pickerSelectedLoras={pickerSelectedLoras}
                    pickerSelectedLoraIds={pickerSelectedLoraIds}
                    pickerCompatibleLoras={pickerCompatibleLoras}
                    userSelectedLoraCount={userSelectedLoraCount}
                    toggleLora={toggleLora}
                    effectiveLoraWeight={effectiveLoraWeight}
                    setLoraWeight={setLoraWeight}
                    loraEmptyMessage={(
                      <>
                        {loraEmptyMessage} <HelpLink anchor="loras" topic="image-studio" />
                      </>
                    )}
                    createLoraDownloadJob={createLoraDownloadJob}
                    activeProject={activeProject}
                    createLoraImportJob={createLoraImportJob}
                    models={models}
                  />
                ),
              },
              refModState.available ? {
                id: "refmods",
                label: "RefMods",
                summary: refModState.summary,
                changed: refModState.changed,
                attention: Boolean(refModError || refModState.presetNotice),
                attentionLabel: "RefMods need attention",
                content: (
                  <React.Suspense fallback={<p className="muted">Loading RefMods…</p>}>
                    <ImageRefModSettings
                      {...refModState}
                      onApplyPromptHint={(hint) => setPromptFromUser(applyPromptHint(prompt, hint))}
                    />
                  </React.Suspense>
                ),
              } : null,
              {
                id: "style",
                label: "Style & look",
                summary: settingsSummaries.style,
                changed: settingsSummaries.styleChanged,
                content: (
                  <ImageStyleSettings
                    selectedModel={selectedModel}
                    appearance={appearance}
                    styleAxisAvailable={styleAxisAvailable}
                    styleId={styleId}
                    setStyleId={setStyleId}
                    selectedPreset={selectedPreset}
                    availablePresets={availablePresets}
                    setSelectedPresetId={setSelectedPresetId}
                    availableGeneralPresets={availableGeneralPresets}
                    generalStackIds={generalStackIds}
                    toggleGeneralPreset={toggleGeneralPreset}
                    presetPromptParts={presetPromptParts}
                    presetLoraDetails={presetLoraDetails}
                    presetName={presetName}
                    setPresetName={setPresetName}
                    savingPreset={savingPreset}
                    presetSaveMessage={presetSaveMessage}
                    setPresetSaveMessage={setPresetSaveMessage}
                    handleSaveAsPreset={handleSaveAsPreset}
                    presetScope={presetScope}
                    setPresetScope={setPresetScope}
                    activeProject={activeProject}
                    stylePreviewActive={stylePreviewActive}
                    styledPreviewPrompt={styledPreviewPrompt}
                    promptCharLimit={promptCharLimit}
                    appearanceNegativePreview={appearanceNegativePreview}
                    generalStack={generalStack}
                    composedStack={composedStack}
                    supportsNegativePrompt={supportsNegativePrompt}
                    stackAddsNegative={stackAddsNegative}
                    stackAddsCount={stackAddsCount}
                  />
                ),
              },
              {
                id: "sampling",
                label: "Sampling",
                summary: settingsSummaries.sampling,
                changed: settingsSummaries.samplingChanged,
                content: (
                  <ImageSamplingSettings
                    datasetBatchMode={datasetBatchMode}
                    mossEdit={mossEdit}
                    mossImageAdvanced={mossImageAdvanced}
                    setSeed={setSeed}
                    seed={seed}
                    dimensionConstraints={dimensionConstraints}
                    setReferenceDimensionIntent={setReferenceDimensionIntent}
                    setWidthOverride={setWidthOverride}
                    activeDimensionIntent={activeDimensionIntent}
                    dropdownWidth={dropdownWidth}
                    widthOverride={widthOverride}
                    setHeightOverride={setHeightOverride}
                    dropdownHeight={dropdownHeight}
                    heightOverride={heightOverride}
                    moss={moss}
                    mossDmd={mossDmd}
                    mossImage={mossImage}
                    setMossField={setMossField}
                    setSampler={setSampler}
                    sampler={sampler}
                    samplerOptions={showH3ImageSampler ? [] : samplerOptions}
                    setScheduler={setScheduler}
                    scheduler={scheduler}
                    schedulerOptions={schedulerOptions}
                    showSchedulerShift={showSchedulerShift}
                    setSchedulerShift={setSchedulerShift}
                    effectiveSchedulerShift={effectiveSchedulerShift}
                    selectedModel={selectedModel}
                    setMossDmdSteps={setMossDmdSteps}
                    setStepsOverride={setStepsOverride}
                    mossDmdSteps={mossDmdSteps}
                    stepsOverride={stepsOverride}
                    supportsGuidance={supportsGuidance}
                    setGuidanceOverride={setGuidanceOverride}
                    guidanceOverride={guidanceOverride}
                    samplingGuidanceDefault={samplingGuidanceDefault}
                    supportsCfgInterval={supportsCfgInterval}
                    cfgIntervalDisabled={cfgIntervalDisabled}
                    setCfgInterval={setCfgInterval}
                    cfgInterval={cfgInterval}
                    cfgIntervalError={cfgIntervalError}
                    captionOverflowChoices={captionOverflowChoices}
                    setCaptionOverflow={setCaptionOverflow}
                    outgoingCaptionOverflow={outgoingCaptionOverflow}
                    showH3ImageSampler={showH3ImageSampler}
                    h3ImageSampler={h3ImageSampler}
                    setH3ImageSampler={setH3ImageSampler}
                    h3ImageSamplerError={h3ImageSamplerError}
                    pagCapability={pagCapability}
                    pag={pag}
                    setPag={setPag}
                    pagError={pagError}
                    showLowResStart={showLowResStart}
                    lowResStart={lowResStart}
                    setLowResStart={setLowResStart}
                    lowResStartResolved={lowResStartResolved}
                    showChainedDenoisePasses={showChainedDenoisePasses}
                    chainedDenoisePasses={chainedDenoisePasses}
                    setChainedDenoisePasses={setChainedDenoisePasses}
                    chainedDenoisePassesResolved={chainedDenoisePassesResolved}
                    stepCache={stepCache}
                    setStepCache={setStepCache}
                    stepCacheError={stepCacheError}
                    supportsTextStyle={supportsTextStyle}
                    textStyleGainConfig={textStyleGainConfig}
                    setTextStyleGain={setTextStyleGain}
                    textStyleGain={textStyleGain}
                    showGuidanceMethodPicker={showGuidanceMethodPicker}
                    setGuidanceMethod={setGuidanceMethod}
                    guidanceMethod={guidanceMethod}
                    guidanceMethodOptions={guidanceMethodOptions}
                    showCfgNegativePrompt={showCfgNegativePrompt}
                    setNegativePrompt={setNegativePrompt}
                    negativePrompt={negativePrompt}
                    showNag={Boolean(nagCapability) || nag.enabled}
                    nag={nag}
                    setNag={setNag}
                    nagCapability={nagCapability}
                    nagSupported={nagRouteSupported}
                    multiPhaseAvailable={multiPhaseAvailable}
                    multiPhaseEnabled={multiPhaseEnabled}
                    applyTurboFinishPreset={applyTurboFinishPreset}
                    setMultiPhasePhases={setMultiPhasePhases}
                    setMultiPhaseEnabled={setMultiPhaseEnabled}
                    multiPhasePhases={multiPhasePhases}
                    selectedLoras={selectedLoras}
                    validationSummary={panelValidationSummary}
                  />
                ),
              },
              {
                id: "finish",
                label: "Upscale & finish",
                summary: settingsSummaries.finish,
                changed: settingsSummaries.finishChanged,
                // Iris restoration plans its output in IrisRestoreControls, and that plan gates
                // Generate. Keep the panel mounted (hidden) while Iris is on, so a restored
                // setting is planned and a size change replans even with this tab closed.
                keepMounted: irisUpscale,
                content: (
                  <ImageFinishSettings
                    selectedModel={selectedModel}
                    supportsGuidance={supportsGuidance}
                    transparentBackground={transparentBackground}
                    setTransparentBackground={setTransparentBackground}
                    prompt={prompt}
                    setPromptFromUser={setPromptFromUser}
                    showPidToggle={showPidToggle}
                    usePid={usePid}
                    upscaleEnabled={upscaleEnabled}
                    hiresFixEnabled={hiresFixEnabled}
                    setUsePid={setUsePid}
                    setDecoder={setDecoder}
                    setPidTarget={setPidTarget}
                    pidTarget={pidTarget}
                    pidDecodeNotice={pidDecodeNotice}
                    showDecoderPicker={showDecoderPicker}
                    decoder={decoder}
                    decoderOptions={decoderOptions}
                    setUpscaleEnabled={setUpscaleEnabled}
                    setHiresFixEnabled={setHiresFixEnabled}
                    upscaleEngine={upscaleEngine}
                    setUpscaleFactor={setUpscaleFactor}
                    upscaleFactor={upscaleFactor}
                    handleUpscaleEngineChange={handleUpscaleEngineChange}
                    availableUpscaleEngines={availableUpscaleEngines}
                    setUpscaleRestore={setUpscaleRestore}
                    setRestorePlanStatus={setRestorePlanStatus}
                    restorePlanBody={restorePlanBody}
                    token={token}
                    upscaleRestore={upscaleRestore}
                    setUpscaleSoftness={setUpscaleSoftness}
                    upscaleSoftness={upscaleSoftness}
                    setUpscaleCreativity={handleUpscaleCreativityChange}
                    upscaleCreativity={upscaleCreativity}
                    hiresFixDisabledReason={hiresFixDisabledReason}
                    hiresFixDisabled={hiresFixDisabled}
                    setHiresFixSteps={setHiresFixSteps}
                    hiresFixSteps={hiresFixSteps}
                    setHiresFixDenoisingStrength={setHiresFixDenoisingStrength}
                    hiresFixDenoisingStrength={hiresFixDenoisingStrength}
                    setHiresFixUpscaleBy={setHiresFixUpscaleBy}
                    hiresFixUpscaleBy={hiresFixUpscaleBy}
                    hiresFixTargetInvalid={hiresFixTargetInvalid}
                    hiresFixTargetWidth={hiresFixTargetWidth}
                    hiresFixTargetHeight={hiresFixTargetHeight}
                    setHiresFixCfgScale={setHiresFixCfgScale}
                    hiresFixCfgScale={hiresFixCfgScale}
                    validationSummary={panelValidationSummary}
                  />
                ),
              },
            ]}
          />
        </WorkPanel>

        <div className="studio-results">
          <ImageReviewPanel
            localJobGroups={localJobGroups}
            onPreview={onPreview}
            onCancelJob={onCancelJob}
            onOpenQueue={onOpenQueue}
            latestAssets={latestAssets}
            deleteAsset={deleteAsset}
            purgeAsset={purgeAsset}
            updateAssetStatus={updateAssetStatus}
          />
        </div>
      </form>
      <StudioPromptGuide open={guideOpen} guide={promptGuide} modelName={selectedModel?.name} onClose={closeGuide} />
    </section>
    </ModelAvailabilityGate>
  );
}
