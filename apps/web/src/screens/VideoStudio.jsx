import { loopUtilityModel } from "../loopUtility.js";
import { useAppearance } from "../hooks/useAppearance.js";
import { composeNegativePrompt } from "../data/appearanceCatalog.js";
import { useStudioAdvancedSettings } from "../hooks/useStudioAdvancedSettings.js";
import { useStudioPromptGuide } from "../hooks/useStudioPromptGuide.js";
import { StudioPromptGuide } from "../components/StudioFields.jsx";
import { VideoSourcePanel } from "./videoStudio/VideoSourcePanel.jsx";
import { VideoPromptComposer } from "./videoStudio/VideoPromptComposer.jsx";
import { VideoModePicker } from "./videoStudio/VideoModePicker.jsx";
import { LinkedSequencePanel } from "./videoStudio/LinkedSequencePanel.jsx";
import { VideoReviewPanel } from "./videoStudio/VideoReviewPanel.jsx";
import { VideoResultsArea } from "./videoStudio/VideoResultsArea.jsx";
import { LongVideoSettings } from "./videoStudio/LongVideoSettings.jsx";
import { sameLtxAdapterStack, useLtxTakeAdapters } from "./videoStudio/useLtxTakeAdapters.js";
import { useLongVideoHistory } from "./videoStudio/useLongVideoHistory.js";
import { LongVideoReviewPanel } from "./videoStudio/LongVideoReviewPanel.jsx";
import { VideoModelOutputSettings } from "./videoStudio/VideoModelOutputSettings.jsx";
import { VideoCharacterLoraSettings } from "./videoStudio/VideoCharacterLoraSettings.jsx";
import { VideoStyleSettings } from "./videoStudio/VideoStyleSettings.jsx";
import { VideoSamplingSettings } from "./videoStudio/VideoSamplingSettings.jsx";
import { initialVideoSettingsTab } from "./videoStudio/videoModeGroups.js";
import { VideoUpscalePanel } from "./VideoUpscalePanel.jsx";
import { RefModPicker } from "../components/RefModPicker.jsx";
import { StudioSettingsTabs } from "../components/StudioSettingsTabs.jsx";
import "./videoStudio/VideoStudioLayout.css";
import { useVideoSubmission } from "./videoStudio/useVideoSubmission.js";
import { useVideoPresetState } from "./videoStudio/useVideoPresetState.js";
import { useVideoTurboControls } from "./videoStudio/useVideoTurboControls.js";
import { useVideoModeSelection } from "./videoStudio/useVideoModeSelection.js";
import { useVideoRecipeReplay } from "./videoStudio/useVideoRecipeReplay.js";
import { useVideoReferences } from "./videoStudio/useVideoReferences.js";
import { useVideoExecutionTier } from "./videoStudio/useVideoExecutionTier.js";
import { useLtx25Controls } from "./videoStudio/useLtx25Controls.js";
import { useVideoModelSelection } from "./videoStudio/useVideoModelSelection.js";
import { isLtx25VideoModel, MAX_SCAIL2_REFERENCE_CHARACTERS } from "./videoStudio/videoTierHelpers.js";

import { useSamplerControls } from "../hooks/useSamplerControls.js";
import { VedaOutcome } from "../components/VedaOutcome.jsx";
import React, { useCallback, useEffect, useMemo, useState } from "react";

import { WorkPanel } from "../components/WorkPanel.jsx";

import { findStyleById, styleTextForId } from "../data/styleCatalog.js";
import { composeStyledPrompt } from "../styleComposer.js";
import { sourcePrecisionLabel, tierLabel } from "../quantTier.js";

import { finiteNumberOrUndefined, composePreset, loraLooksLikeIcLora } from "../presetUtils.js";
import { useGenerationStudio } from "../components/generationStudio.jsx";

import { useAppContext } from "../context/AppContext.js";
import { ModelAvailabilityGate } from "../components/ModelAvailabilityGate.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { videoStudioHelp } from "./videoStudio/videoStudio.help.js";
import { videoGenerateValidation } from "../videoStudioValidation.js";
import { useValidation } from "../validation/useValidation.js";
import { usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { portableFeedbackBlocks, portableFeedbackStatus } from "../portableFeedbackState.js";
import { ValidationSummary } from "../validation/Validation.jsx";
import { isBlocking, issue, summarize } from "../validation/issues.js";
import { isPromptBatchResult, portableBatchRefusal, promptBatchLaunch, usePromptBatchRun } from "../hooks/usePromptBatchRun.js";
import { PromptBatchStatus } from "../components/PromptBatchStatus.jsx";

import { PROMPT_REFINE_MODEL_ID } from "../constants.js";
import {
  DEFAULT_CAPABILITIES,
  VIDEO_MODES,
  activeGatingBackend,
  wanLightningAvailable,
} from "../modelEligibility.js";

import { loadStudioSettings } from "../hooks/useStudioSettings.js";
import { applyBuiltPrompt, mergeNegativePhrases } from "./promptBuilder/returnPrompt.js";
import { promptBuilderSupportsModel, useLaunchOutsidePromptBuilder, usePromptBuilderLaunch, usePromptBuilderReturn, usePromptBuilderStudioLaunch } from "./promptBuilder/usePromptBuilderLaunch.js";

import { stepsMenuFromModel } from "../samplerOptions.js";
import { minStepsForModel, normalizeRefModSelections, referenceCaps } from "../videoModelLimits.js";
import { applyPromptHint, normalizeRefModComposition, outgoingRefModComposition as composeOutgoingRefMods, unnamedAxisRefModMessage } from "../refModComposition.js";
import { useRefModCompositionPreview } from "../hooks/useRefModCompositionPreview.js";
import { useRefModCatalog } from "../hooks/useRefModCatalog.js";
import { useRefModPreset } from "../hooks/useRefModPreset.js";
import { completedRefModJobsKey } from "../refMods.js";
import { isMinimaxH3Entry } from "../minimaxH3ReferenceResize.js";
import {
  contributingRefModCount,
  isMinimaxH3CatalogModel,
  MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES,
  MINIMAX_H3_GUIDE_LENGTHS,
  MINIMAX_H3_NEW_CAPTURE,
  MINIMAX_H3_REFERENCE_MODEL,
  minimaxH3AnchorAssetError,
  minimaxH3CompositionError,
  minimaxH3ContinuationModel,
  minimaxH3FramesForDuration,
  minimaxH3GuideAspectError,
  minimaxH3InitialLinkedSettings,
  minimaxH3LinkedResolution,
  minimaxH3LinkedSourceError,
  minimaxH3LinkedTier,
  minimaxH3SavedContinuity,
} from "../minimaxH3Composition.js";
import {
  authoredVideoWindows, formatVideoWindowDuration, planVideoWindows, videoWindowsAvailable,
} from "../videoWindows.js";
import {
  LTX23_CONTINUITY_MODEL, ltx23GenerationMode, ltxContinuityError, ltxDecodedGuideError, ltxFrameCount,
  ltxInitialCapture, ltxInitialLinkedSettings, ltxLinkedTier, ltxSavedContinuity,
} from "../ltxContinuity.js";
import { linkedContinuationModel, savedLinkedContinuity } from "../linkedVideo.js";
import { pickClosestResolution } from "../resolutionMatch.js";

import { restoreVedaSettings, vedaControlError } from "../vedaControls.js";
import { lossyAttentionDefaults, resolveLossyAttention } from "../lossyAttention.js";
import { resolveStepCache, stepCacheDefaults } from "../stepCache.js";
import { nagCapabilityForModel, nagDefaults, nagGuidanceOff, resolveNag } from "../nagControls.js";
import { declaresNagVariantField, nagVariantBlock, nagVariantSelection, nagVariantUnavailableReason } from "../nagVariants.js";
import { VIDEO_OPTION_REGISTRY } from "../optionPanels/videoSchema.js";
import { buildOptionContext } from "../optionPanels/predicates.js";

// Summary text for a clip length: frame-derived durations like 5.1667 read as "5.17 s".
const formatSeconds = (value) => {
  const seconds = Number(value);
  return Number.isFinite(seconds) ? `${Number(seconds.toFixed(2))} s` : `${value} s`;
};

export function VideoStudio() {
  const {
    activeProject,
    assets,
    backgroundVideoBatch,
    assetCatalogComplete,
    characters,
    createPersonDetectionJob,
    createPersonTrackJob,
    createVideoJob,
    createVideoUpscaleJob,
    createPreset,
    refinePrompt,
    createModelDownloadJob,
    createLoraDownloadJob,
    createLoraImportJob,
    deleteAsset,
    purgeAsset,
    gpuOptions,
    importAsset,
    latestVideoAssets,
    recentVideoAssets,
    studioLaunch,
    loras = [],
    jobs = [],
    videoLocalJobs = [],
    jobAction,
    rememberLocalGenerationJob,
    setActiveView,
    openPromptBuilder,
    releasePromptBuilder,
    setPreviewAsset,
    personTracks = [],
    personReadiness = {},
    presets = [],
    requestedGpu,
    saveTrackCorrections,
    selectedAsset,
    selectedAssetId,
    setRequestedGpu,
    sendAssetRecipeToVideo,
    updateAssetStatus,
    videoModels,
    models = [],
    modelCatalogStatus = "ready",
    macCapabilities = DEFAULT_CAPABILITIES,
    preferencesHydrated,
    token,
  } = useAppContext();
  // Prompt-refinement model catalog entry (sc-5605) — drives the "download the
  // refinement model" affordance in RefinePromptControl when Refine fails because the
  // model isn't provisioned on the native worker.
  const refineModel = useMemo(
    () => models.find((entry) => entry.id === PROMPT_REFINE_MODEL_ID),
    [models],
  );
  // Recent Assets (sc-2089) — 20 most recent video assets in the active
  // project. Falls back to the legacy single-generation list for test
  // contexts that haven't migrated.
  const latestAssets = useMemo(
    () => (recentVideoAssets ?? latestVideoAssets).filter((asset) => !asset.status?.trashed),
    [recentVideoAssets, latestVideoAssets],
  );
  const launchRequest = useLaunchOutsidePromptBuilder(studioLaunch);
  const trackedLocalJobs = videoLocalJobs;
  const onCancelJob = (job) => jobAction(job, "cancel");
  const onLocalJobCreated = (job) => rememberLocalGenerationJob("video", job);
  const onOpenPresets = () => setActiveView("Presets");
  const onOpenQueue = () => setActiveView("Queue");
  const onPreview = setPreviewAsset;
  // Last-used settings for this workspace, restored on mount. The component is keyed
  // by workspace in App.jsx, so this reads the right snapshot per workspace.
  const saved = useMemo(() => loadStudioSettings("video", activeProject?.id ?? null), [activeProject?.id]);
  // SW-7276: shared candle FlashAttention-2 toggle (default on); only meaningful on the candle backend.
  const [flashAttn, setFlashAttn] = useState(true);
  // SW-6132: per-job opt-in for the lossy CUDA attention kernels (INT8 QK / Sol-Attn). Off by
  // default; offered only on candle for a model whose catalog entry advertises `lossyAttention`.
  const [lossyAttention, setLossyAttention] = useState(lossyAttentionDefaults);
  // SW-7444 / OPT-17: explicit user opt-in diffusion step caching (First-Block Cache / TeaCache).
  // Off by default; never auto-enabled.
  const [stepCache, setStepCache] = useState(stepCacheDefaults);
  // SW-7523: Normalized Attention Guidance, offered from the selected model's declared capability
  // (`model.nag`). The draft persists with the workspace snapshot like the Image Studio's.
  const [nag, setNag] = useState(() => ({ ...nagDefaults(), ...saved.nag }));
  // Memoize the per-type catalog splits (sc-8939): both feed a dozen pickers/trays and
  // re-filtering the full catalog on every render (including unrelated state churn) is
  // needless. Recompute only when the catalog changes; stable identities also keep the
  // downstream memoized offers/consumers from thrashing.
  const imageAssets = useMemo(
    () => assets.filter((asset) => asset.type === "image" || asset.type === "frame"),
    [assets],
  );
  const videoAssets = useMemo(() => assets.filter((asset) => asset.type === "video"), [assets]);
  // Library audio tracks the reference-audio picker can offer (sc-17161) — the audio twin of
  // `videoAssets`, type-scoped so the picker never offers a render as a "voice".
  const audioAssets = useMemo(() => assets.filter((asset) => asset.type === "audio"), [assets]);
  // Open on Text→Video for parity with Image Studio's Text→Image default and the
  // launch-request fallback below (sc-5716); the prior image_to_video default was the odd one out.
  // A persisted mode the studio no longer offers (the video-edit modes retired with Bernini and
  // Krea Realtime, SW-7541) is session state, not a recipe: it folds to Text → Video. A replayed
  // recipe's retired mode is kept and named instead (useVideoRecipeReplay).
  const [mode, setMode] = useState(VIDEO_MODES.includes(saved.mode) ? saved.mode : "text_to_video");
  const [prompt, setPrompt] = useState(saved.prompt ?? "Camera slowly pushes in while the scene comes alive");
  // Style Catalog selection (sc-13136): an entry id from styles.json (a group id or a sub-style id)
  // or null for "None"/pass-through. The id is opaque here; styleTextForId resolves it to the
  // composer's free-text at build time. Persisted via saved-state, mirroring the Image Studio.
  const [styleId, setStyleId] = useState(saved.styleId ?? null);
  const [quality, setQuality] = useState(saved.quality ?? "balanced");

  // MLX generation tier (sc-12165).
  // The explicit pick is persisted per (video, model), outside the workspace settings snapshot.
  // The model a replayed recipe asked for, when it isn't available here (sc-12324; retired models,
  // SW-7541). Its settings still restore and the picker keeps the recorded id as an unavailable
  // choice; Generate stays blocked until the user explicitly picks a supported model.
  const [recipeModelNotice, setRecipeModelNotice] = useState("");
  // A recorded native tier is an exact replay request, not a preference. Keep it separate from the
  // picker state so an unavailable/disallowed replay can block instead of being clamped to whatever
  // installed tier the current model would normally seed.
  const [recipeTierRequest, setRecipeTierRequest] = useState(null);
  const [veda, setVeda] = useState(() => restoreVedaSettings(saved));
  // The open settings tab (Model & output / Character & LoRAs / Style & look / Sampling, or null
  // for all closed) replaces the old Advanced disclosure as persisted UI state. A snapshot from
  // before the tab strip carries `advancedOpen`; an open Advanced restores as the Sampling tab.
  const [settingsTab, setSettingsTab] = useState(() => initialVideoSettingsTab(saved));
  // The LoRA auto-open (generationStudio: an incompatible selected LoRA opens the panel that shows
  // the blocking warning) now opens the Character & LoRAs tab — once per incompatibility, so the
  // user can still move to another tab while it stands.
  const [loraWarningSurfaced, setLoraWarningSurfaced] = useState(false);
  const surfaceLoraWarning = useCallback((open) => {
    if (open) {
      setSettingsTab("loras");
      setLoraWarningSurfaced(true);
    }
  }, []);
  const {
    seed,
    setSeed,
    negativePrompt,
    setNegativePrompt,
    sampler,
    setSampler,
    scheduler,
    setScheduler,
    schedulerShift: rawSchedulerShift,
    setSchedulerShift,
    schedulerShiftExplicit,
    stepsOverride,
    setStepsOverride,
    guidanceOverride,
    setGuidanceOverride,
  } = useStudioAdvancedSettings(saved);
  const {
    defaultVideoModelId,
    model,
    setModel,
    preservedRecipeModel,
    expectedImportedModelRef,
    setExpectedImportedModelRef,
    replayReferenceResize,
    setReplayReferenceResize,
    setUserModel,
    macVideoModels,
    selectedModel,
    supportsLastOnly,
    acceptsLastOnly,
    importedLastOnly,
    platformGating,
    modelsForMode,
    modelReady,
    modelOffers,
    modelDownloadJobs
  } = useVideoModelSelection({
    videoModels,
  saved,
  recipeModelNotice,
  setRecipeModelNotice,
  setRecipeTierRequest,
  macCapabilities,
  models,
  jobs
  });

  const {
    transformerVariant,
    setTransformerVariant,
    vaeDecoder,
    setVaeDecoder,
    autoDuration,
    setAutoDuration,
    autoDurationMinSeconds,
    setAutoDurationMinSeconds,
    autoDurationMaxSeconds,
    setAutoDurationMaxSeconds,
    temporalUpsampleRounds,
    setTemporalUpsampleRounds,
    enhancePrompt,
    setEnhancePrompt,
    textEncoderModel,
    setTextEncoderModel,
    ltx25Dev,
    ltx25AutoDurationEnabled,
    textEncoderOptions,
    supportsTextEncoderSelection,
    supportsStockPromptEnhancement,
    supportsPromptEnhancement,
    defaultTextEncoderId,
    selectedTextEncoderModel,
    selectedTextEncoderAvailable,
    videoConditioningStrength,
    setVideoConditioningStrength,
    bridgeRightVideoConditioningStrength,
    setBridgeRightVideoConditioningStrength,
  } = useLtx25Controls({
    saved,
  model,
  selectedModel,
  macCapabilities
  });

  // Multi-reference SCAIL-2 needs a reference/mask pair per character. Keep this source-ready UI
  // behind the descriptor-derived manifest flag: the currently pinned engine descriptor does not
  // advertise the paired contract yet, so a normal catalog remains on the existing single picker
  // until the final inference-main pin makes the capability truthful.
  const scail2MultiReferenceEnabled =
    selectedModel?.family === "scail2" && selectedModel?.type === "video" && selectedModel?.ui?.scail2MultiReference === true;

  // SW-7473: the full-window Prompt Builder writes into this prompt box (Replace or Append); the
  // studio stays mounted underneath, so every other setting is untouched.
  const launchPromptBuilder = usePromptBuilderLaunch({ openPromptBuilder, releasePromptBuilder });
  // SW-7474: negative phrases are added to the negative box (sent only where the model takes one) in
  // Replace and Append alike; Replace replaces the positive prompt only.
  // SW-7479: a Batch Roulette list runs as a batch (`promptBatch`, below) and leaves the boxes as
  // they are: each job's negative prompt is the box plus that entry's own phrases.
  const applyPromptBuilderResult = (result) => {
    if (isPromptBatchResult(result)) return promptBatch.queue(result);
    const { prompt: built, negative, format, mode: returnMode } = result;
    setPrompt((current) => applyBuiltPrompt(current, built, returnMode, format));
    if (negative) setNegativePrompt((current) => mergeNegativePhrases(current, negative));
  };
  // The builder opens only for models that take a prompt, so a promptless model never offers
  // Generate. Video Studio has no prompt-batch list, so Generate saves none (`batchList: false`);
  // settings the option check refuses turn Generate off with its reason (promptBatchLaunch).
  const onPromptBuilderReturn = usePromptBuilderReturn(applyPromptBuilderResult);
  const onOpenPromptBuilder = launchPromptBuilder && promptBuilderSupportsModel(selectedModel)
    ? () => launchPromptBuilder({
      studio: "video",
      studioLabel: "Video Studio",
      model: selectedModel,
      onReturn: onPromptBuilderReturn,
      ...promptBatchLaunch(portableBatchRefusal(portableFeedback)),
    })
    : null;
  usePromptBuilderStudioLaunch(studioLaunch, "Video", ({ model: launchModel, result }) => {
    // Only a different model is a user model change; the same model keeps a replay's state.
    if (launchModel && launchModel !== model) setUserModel(launchModel);
    applyPromptBuilderResult(result);
  });
  const appearance = useAppearance({ model: selectedModel, initial: saved.appearance, enabled: !selectedModel?.promptless && selectedModel?.captionStyle !== "tags", prompt });
  const { setSelection: setAppearance } = appearance;
  // Prompt guide for the selected model; fall back to the generic video guide
  // when a model declares none, so the button is always useful (sc-1817).
  const { guideOpen, openGuide, closeGuide, promptGuide } = useStudioPromptGuide(selectedModel, {
    title: "Video Prompt Guide",
    path: "/prompt-guides/generic-video.md",
  });
  const [duration, setDuration] = useState(saved.duration ?? selectedModel?.defaults?.duration ?? 6);
  const [resolution, setResolution] = useState(saved.resolution ?? selectedModel?.defaults?.resolution ?? "768x512");
  const [fps, setFps] = useState(saved.fps ?? selectedModel?.defaults?.fps ?? 25);

  // Configurable sampler / scheduler (epic 1753). The Wan diffusers (torch)
  // adapter applies these; MLX-backed video paths advertise default-only via
  // mlx.limits and the picker hides itself there.

  // Lightning fast-4-step toggle for Wan2.2 A14B MoE (T2V + I2V) — epic 10043, sc-10048.
  // Default ON: the worker (sc-10047) reads `advanced.lightning` and, when on, derives the
  // 4-step / CFG-off distilled recipe; when off it honors the user's steps/guidance (or the
  // native multi-step CFG default). Only the two A14B engines honor it (see showLightning),
  // so the dense 5B and non-Wan models never see the control. Persisted per-workspace.
  const [lightning, setLightning] = useState(saved.lightning ?? true);

  // Source/reference/character/person-track selections are USER selections, so they persist in
  // the studio snapshot and restore across a full restart (sc-11964). When the snapshot carries a
  // restored source, it WINS at seed time: VideoStudio mounts lazily (keep-alive), usually AFTER
  // App's startup auto-default has already set `selectedAssetId`/`selectedAsset` to the newest
  // asset (App.jsx:1270/768), so seeding from the live `selectedAsset` here would silently clobber
  // the restored source with the newest asset. Only when there is NO restored source at all do we
  // fall back to seeding from the live `selectedAsset` context (the historical behavior). A launch
  // (sendAssetToVideo) still sets the source directly in an effect below, overriding this seed. A
  // one-shot restore-validation effect drops any restored id that no longer resolves once the asset
  // / person-track catalogs land.
  const hasRestoredSource = Boolean(saved.sourceAssetId || saved.sourceClipAssetId || (supportsLastOnly(videoModels.find((entry) => entry.id === saved.model)) && saved.lastFrameAssetId));
  const restoredSourceAssetId = hasRestoredSource ? (saved.sourceAssetId ?? "") : "";
  const ambientSourceAssetId = !hasRestoredSource && ["image", "frame"].includes(selectedAsset?.type) ? selectedAsset.id : "";
  const [sourceAssetId, setSourceAssetId] = useState(restoredSourceAssetId || ambientSourceAssetId);
  // Where the current FIRST frame came from. "ambient" = the studio adopted the app's current
  // asset selection on the user's behalf (the seed above, or the selection sync below);
  // "explicit" = the user picked it here, or a recipe restored it. A last-only-capable IMPORTED
  // model must not condition on a first frame the user never chose: choosing the LAST frame frames
  // the request around it, and an ambient first frame would ride along as an invented first frame
  // (sc-26687 S8). The API accepts a last-only request, so the studio has to be able to send one.
  //
  // It is STATE, not a ref, so it is persisted with the snapshot and can never drift from the value
  // the request is built from. A snapshot written before this field existed restores as "explicit",
  // which is the behaviour that shipped.
  const [sourceAssetOrigin, setSourceAssetOrigin] = useState(
    // A snapshot that records the origin is authoritative. One that does NOT is not proof that the
    // user chose the frame: the studio's ambient seed is the common producer of a saved
    // sourceAssetId, so a snapshot without the origin is read as ambient. That only ever withholds
    // a frame from an IMPORTED last-only request, so no other model is affected — and the import
    // platform ships with this epic, so there is no such legacy state in the wild either.
    saved.sourceAssetOrigin === "explicit"
      ? "explicit"
      : (restoredSourceAssetId ? "ambient" : (ambientSourceAssetId ? "ambient" : "none")),
  );
  // How the starting image is fitted to the output resolution for the image-conditioned
  // modes (sc-6139), mirroring Image Studio Edit. Crop/Pad only — video has no inpaint
  // mask, so Outpaint is hidden (`inpaintCapable={false}`). Default crop = fill, not stretch.
  const [fitMode, setFitMode] = useState(saved.fitMode ?? "crop");
  const [lastFrameAssetId, setLastFrameAssetId] = useState(saved.lastFrameAssetId ?? "");
  const [sourceClipAssetId, setSourceClipAssetId] = useState(
    hasRestoredSource
      ? (saved.sourceClipAssetId ?? "")
      : (selectedAsset?.type === "video" ? selectedAsset.id : ""),
  );
  const [bridgeRightClipAssetId, setBridgeRightClipAssetId] = useState(saved.bridgeRightClipAssetId ?? "");
  // Subject reference images for the reference-driven video mode (reference_to_video, sc-4703)
  // and SCAIL-2 character animation. 1–N images.
  const [referenceAssetIds, setReferenceAssetIds] = useState(saved.referenceAssetIds ?? []);
  // Reference clips for a reference→video model that declares a reference-clip cap (sc-17160).
  const [sourceClipAssetIds, setSourceClipAssetIds] = useState(saved.sourceClipAssetIds ?? []);
  // Reference AUDIO clips for a multi-modal reference mode (sc-17160). Held and replayed here so a
  // re-run rebuilds the same conditioning; the picker that populates it is sc-17161's.
  const [referenceAudioAssetIds, setReferenceAudioAssetIds] = useState(
    saved.referenceAudioAssetIds ?? [],
  );
  // Saved MiniMax-H3 RefMods ([{ id, strength }], SW-6056) — catalog artifacts chosen in their own
  // picker (never the LoRA picker). Held, persisted and replayed like the reference lists above.
  const [refModSelections, setRefModSelections] = useState(
    normalizeRefModSelections(saved.refModIds),
  );
  // SW-6059: the request-level RefMod composition (retention, A/B axes, scramble seed, step
  // curve) as edited; `normalizeRefModComposition` of it is what is sent, saved and replayed.
  const [refModComposition, setRefModComposition] = useState(() =>
    normalizeRefModComposition(saved.refModComposition),
  );
  // SW-6059: the RefMod catalog the composition panel and preset restore read.
  // The global library plus the active project's (SW-6058), as the picker and the API see it.
  const refModCatalog = useRefModCatalog({
    token,
    refreshKey: completedRefModJobsKey(jobs),
    projectId: activeProject?.id ?? "",
  });
  const refModPreset = useRefModPreset({
    catalog: refModCatalog,
    setSelections: setRefModSelections,
    setComposition: setRefModComposition,
  });
  // SW-6060: a MiniMax-H3 continuation's guide length (`advanced.motionAnchorFrames`) and whether
  // its overlap is trimmed from the output (`advanced.trimOverlap`). Persisted and replayed.
  const [h3AnchorFrames, setH3AnchorFrames] = useState(
    MINIMAX_H3_GUIDE_LENGTHS.includes(saved.h3MotionAnchorFrames)
      ? saved.h3MotionAnchorFrames
      : MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES,
  );
  const [h3TrimOverlap, setH3TrimOverlap] = useState(saved.h3TrimOverlap !== false);
  const [continuityDraft, setContinuityDraft] = useState(saved.continuityDraft ?? saved.h3Continuity ?? null);
  const [ltxNoAudio, setLtxNoAudio] = useState(saved.ltxNoAudio === true);
  const [ltxGuideAssetIds, setLtxGuideAssetIds] = useState(saved.ltxGuideAssetIds ?? []);
  const [h3SequenceTipId, setH3SequenceTipId] = useState(saved.h3SequenceTipId ?? "");
  const [h3AudioFeatherMs, setH3AudioFeatherMs] = useState(saved.h3AudioFeatherMs ?? 30);
  const [videoWindowsDraft, setVideoWindowsDraft] = useState(saved.videoWindowsDraft ?? null);
  const [videoWindowsModel, setVideoWindowsModel] = useState(saved.videoWindowsModel ?? null);
  const [videoWindowsJobId, setVideoWindowsJobId] = useState(saved.videoWindowsJobId ?? "");
  const [resultsView, setResultsView] = useState(saved.videoWindowsJobId ? "continuous" : saved.h3SequenceTipId ? "linked" : "batch");
  // SW-6060 review: the geometry "Continue clip" picked to match the source clip, shown beside the
  // continuation controls so the change is the user's to see (and to override).
  const [h3ContinuationNotice, setH3ContinuationNotice] = useState("");
  const [characterId, setCharacterId] = useState(saved.characterId ?? "");
  const [characterLookId, setCharacterLookId] = useState(saved.characterLookId ?? "");
  const [personTrackId, setPersonTrackId] = useState(saved.personTrackId ?? "");
  const [replacementMode, setReplacementMode] = useState(saved.replacementMode ?? "face_only");
  const [selectedDetectionId, setSelectedDetectionId] = useState(saved.selectedDetectionId ?? "");
  const [trackName, setTrackName] = useState(saved.trackName ?? "Selected person");
  const [comparisonMode, setComparisonMode] = useState("side_by_side");
  const [abSide, setAbSide] = useState("replacement");
  const [submitting, setSubmitting] = useState(false);
  // Lightning is only meaningful for the two Wan2.2 A14B MoE engines (T2V + I2V); the dense
  // 5B and every non-Wan engine ignore `advanced.lightning`, so hide the control there
  // (sc-10048, epic 10043). When it's shown and on, the worker governs steps/guidance with the
  // 4-step recipe, so the manual Steps/Guidance inputs are disabled to reflect that.
  const showLightning = wanLightningAvailable(selectedModel);
  const lightningActive = showLightning && lightning;
  // Clip-conditioning strength (`advanced.videoConditioningStrength`). The LTX/Wan IC-LoRA clip
  // modes always honor it, so those two modes show it for whichever model serves them.
  const showClipStrength =
    ["extend_clip", "video_bridge"].includes(mode) && !isMinimaxH3CatalogModel(model);
  // Which generation axes the selected engine actually has, declared in the manifest `video`
  // sub-block (sc-8445) — the video-lane mirror of how Audio Studio reads `audio.supportsGuidance`
  // / `audio.supportsNegativePrompt`. Neither an id check nor an engine link: the catalog says it.
  //
  // ⚠️ ABSENT MEANS TRUE, the opposite polarity to the audio block. Every other video model takes
  // both a CFG scale and a negative prompt and declares nothing, so `!== false` is what keeps them
  // byte-identical to their pre-sc-8445 behaviour; only an engine that genuinely lacks the axis
  // declares it false.
  //
  // HIDDEN, not disabled: the lightning precedent below disables Steps/Guidance because that
  // inertness is TRANSIENT (turn Lightning off and the control works again). A missing axis is
  // permanent for the model, so a forever-dead input is just clutter — Audio Studio hides these two
  // for the same reason (`showGuidance` / `showNegative`).
  // LTX-2.5 keeps guidance provider-owned on both packed variants. Only negative conditioning is
  // variant-specific: the distilled default has no negative branch, while dev consumes one through
  // its fixed native multimodal guider. Other catalog entries retain absent-means-true above.
  const schedulerShift = selectedModel?.video?.supportsSchedulerShift !== false && (schedulerShiftExplicit || Boolean(scheduler && scheduler !== "default"))
    ? rawSchedulerShift ?? selectedModel?.defaults?.schedulerShift ?? "" : "";
  const isLtx25 = isLtx25VideoModel(selectedModel);
  const supportsGuidance = selectedModel?.video?.supportsGuidance !== false;
  // SW-7523: NAG runs with classifier-free guidance off, from the model's declared capability. A
  // blank Guidance takes the route default, except under Lightning, whose 4-step recipe runs CFG off.
  // The capability is the selected mode's (`model.nagModes[mode]`), the one the server validates
  // against; a mode the model does not declare NAG on offers no control. On a model that declares NAG
  // per checkpoint variant (`model.nagVariants`), it is the selected variant's: the checkpoint-variant
  // options this request sends select it (`nagVariantSelection` reads the field the model declares
  // from `outgoingCheckpointVariants`, the same object the submission spreads into `advanced`), and a
  // variant declaring no NAG shows the control disabled with that reason. The variant picker's value
  // is sent on an LTX-2.5 entry (whose picker it is) and on any entry that declares it as its NAG
  // variant axis, so a declared axis is never dropped from the request the offer was judged on.
  const outgoingCheckpointVariants = isLtx25 || declaresNagVariantField(selectedModel, "transformerVariant")
    ? { transformerVariant }
    : {};
  const nagSelectedVariants = nagVariantSelection(selectedModel, outgoingCheckpointVariants);
  const nagCapability = nagCapabilityForModel(selectedModel, mode, nagSelectedVariants);
  const nagBlockedVariant = nagVariantBlock(selectedModel, nagSelectedVariants);
  const nagCfgOff = nagGuidanceOff(nagCapability, supportsGuidance ? guidanceOverride : "",
    lightningActive ? nagCapability?.cfgOffGuidance : nagCapability?.defaultGuidance);
  // The server judges a blank Guidance by the mode's declared default, which knows nothing of the
  // Lightning recipe, so an active NAG request whose CFG-off regime comes from that recipe sends the
  // CFG-off value explicitly (the Lightning sampler honors an explicit guidance).
  const nagGuidanceScale =
    supportsGuidance &&
    nagCapability &&
    (guidanceOverride === "" || guidanceOverride == null) &&
    nagCapability.defaultGuidance !== nagCapability.cfgOffGuidance
      ? nagCapability.cfgOffGuidance
      : null;
  const { block: outgoingNag, preset: presetNag, error: nagBlockMessage } = resolveNag({
    options: nag,
    capability: nagCapability,
    supported: true,
    blockedVariant: nagBlockedVariant,
    cfgOff: nagCfgOff,
    pagActive: false,
  });
  // While NAG is on with CFG off, the ordinary CFG negative prompt is inert, so it is neither shown
  // nor sent (the server refuses both together); its draft returns with CFG or with NAG off.
  const nagEngaged = Boolean(outgoingNag || (nagBlockMessage && nagCfgOff));
  const supportsNegativePrompt =
    !nagEngaged &&
    (isLtx25
      ? ltx25Dev
      : selectedModel?.video?.supportsNegativePrompt !== false);
  // `limits.steps` — the exact set of step counts the model can render (sc-19502). Distilled models
  // bake their sigma waypoints into training: LTX-2.3 runs 8 and nothing else, and BOTH backends now
  // refuse anything off the menu, so an unpinned Steps box here would let the user type a number the
  // enqueue gate 400s on.
  //
  // PINNED (disabled + the value shown), not hidden. The lightning precedent above disables because
  // the inertness is transient, and `supportsGuidance` hides because the axis is missing entirely.
  // This is a third case: the axis is real and the value is worth seeing — the user should know the
  // render is 8 steps — but it is not theirs to move. Hiding it would answer "why is there no Steps
  // control?" with nothing, and leaving it editable would be the silently-ignored knob this story
  // exists to remove.
  const stepsMenu = stepsMenuFromModel(selectedModel);
  const stepsPinnedValue =
    isLtx25
      ? ltx25Dev
        ? 30
        : 8
      : stepsMenu?.length === 1
        ? stepsMenu[0]
        : null;
  const stepsPinned = stepsPinnedValue !== null;
  // A menu with MORE than one entry is a CHOICE, not a pin — but the gate refuses off-menu counts
  // exactly as hard there, so a free-text box would be the same "UI looser than the gate" desync in
  // a different shape. Render the declared set as a picker, the way `fpsOptions` renders `limits.fps`
  // below. No shipped model declares a multi-entry menu today, so this path is latent; it exists
  // because every OTHER reader on this seam is already set-shaped (`allowed_steps` and
  // `humanized_number_menu` in crates/sceneworks-core/src/video_request.rs, `stepsMenuFromModel`,
  // `checkInMenu` in PresetManagerScreen, gen-core's `supported_steps`) and leaving this one
  // singleton-only would make the studio the single seam that silently reopens the defect.
  const stepsChoice =
    !isLtx25 && stepsMenu !== null && stepsMenu.length > 1
      ? stepsMenu
      : null;

  // Whether the override currently held is something the selected model can actually render. A
  // number typed against a PREVIOUS model survives the switch (the same staleness `stepsPinned`
  // suppresses), and a `<select>` whose `value` matches no `<option>` displays its first one — which
  // would quietly assert `limits.steps[0]` is the default. It is not; `defaults.steps` is, and the
  // manifest fixed-point invariant (`shipped_manifest_step_limits_are_what_core_reads`) guarantees
  // that default is itself on the menu. So an off-menu override falls back to the empty
  // "model default" option and, below, is kept out of the payload rather than 400ing.
  const stepsOffMenu =
    stepsChoice !== null && stepsOverride !== "" && !stepsChoice.includes(Number(stepsOverride));
  const implementedMode = [
    "image_to_video",
    "text_to_video",
    "first_last_frame",
    "extend_clip",
    "video_bridge",
    "replace_person",
    "reference_to_video",
    "animate_character",
  ].includes(mode);
  // A replayed recipe keeps its recorded identity until the user explicitly replaces it (SW-7541):
  // a mode the studio no longer offers (the video-edit modes retired with Bernini and Krea
  // Realtime) and a model that is not available here both block Generate with their own reason,
  // never a silent switch to Text → Video or to another model.
  const unsupportedModeMessage = VIDEO_MODES.includes(mode)
    ? null
    : `This clip was made in a mode SceneWorks no longer supports (${mode}). Choose a mode to re-run it.`;
  const unavailableModelMessage = preservedRecipeModel
    ? `${model} is no longer available. Choose a supported model to re-run this clip.`
    : null;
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
    // Recipe replay seeds the picker wholesale rather than toggling one LoRA at a time (sc-12324).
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
    models: videoModels,
    model,
    setModel,
    fallbackModelId: defaultVideoModelId,
    // A replayed recipe's unavailable model keeps its identity until the user picks (SW-7541).
    preserveMissingModel: preservedRecipeModel,
    characters,
    characterId,
    setCharacterId,
    setCharacterLookId,
    assets,
    latestAssets,
    trackedLocalJobs,
    initialPresetId: saved.selectedPresetId ?? null,
    advancedOpen: settingsTab === "loras" || loraWarningSurfaced,
    setAdvancedOpen: surfaceLoraWarning,
    initialSelectedLoraIds: saved.selectedLoraIds ?? [],
    initialLoraWeights: saved.loraWeights ?? {},
    initialGeneralStackIds: saved.generalStackIds ?? [],
    carryRefModPresets: true,
  });
  const loraIncompatibleCount = selectedLoraValidationResult.incompatible.length;
  useEffect(() => {
    if (!loraIncompatibleCount) setLoraWarningSurfaced(false);
  }, [loraIncompatibleCount]);
  const {
    turboSeededModels,
    turboVariants,
    activeTurboVariant,
    showTurbo,
    selectTurboVariant
  } = useVideoTurboControls({
    saved,
  selectedModel,
  compatibleLoras,
  selectedLoraIds,
  model,
  mode,
  setSelectedLoraIds
  });

  const h3Catalog = isMinimaxH3CatalogModel(model);
  const h3Continuing = h3Catalog && mode === "extend_clip";
  const ltxCatalog = model === LTX23_CONTINUITY_MODEL;
  const ltxContinuing = ltxCatalog && mode === "extend_clip";
  const continuityKind = mode === "extend_clip" ? "linked" : "capture";
  const activeContinuity = continuityDraft?.kind === continuityKind ? continuityDraft.settings : null;
  const draftUsesLtx = continuityDraft?.family === "ltx";
  const activeH3Continuity = draftUsesLtx ? null : activeContinuity;
  const activeLtxContinuity = draftUsesLtx ? activeContinuity : null;
  const linkedTake = continuityKind === "linked" && activeContinuity != null;
  const linkedH3 = linkedTake && !draftUsesLtx;
  const linkedLtx = linkedTake && draftUsesLtx;
  const continuedClip = h3Continuing || ltxContinuing || linkedTake
    ? videoAssets.find((item) => item.id === sourceClipAssetId)
    : null;
  const savedContinuity = (linkedLtx || (!linkedTake && ltxContinuing) ? ltxSavedContinuity : minimaxH3SavedContinuity)(continuedClip);
  // The parent supplies exact render geometry and tier. Ordinary output choices survive exit.
  const linkedModel = linkedLtx ? LTX23_CONTINUITY_MODEL : linkedH3 ? minimaxH3ContinuationModel(continuedClip) : null;
  const linkedTier = linkedLtx ? ltxLinkedTier(continuedClip) : linkedH3 ? minimaxH3LinkedTier(continuedClip) : null;
  const linkedResolution = linkedTake ? minimaxH3LinkedResolution(continuedClip) : null;
  const renderResolution = linkedResolution ?? resolution;
  const renderFps = linkedLtx ? (savedContinuity?.fps ?? fps) : fps;

  const {
    activeBackend,
    tierPickerItems,
    showTierPicker,
    quantTier,
    tierSwitching,
    handleExecutionTierChange,
    executionTierBlockMessage,
    canStartNewGenerationFromReplay,
    startNewGenerationLabel,
    handleStartNewGenerationFromReplay,
    selectedTierQuantize,
    tierHasMemoryRisk
  } = useVideoExecutionTier({
  selectedModel,
  model,
  preferencesHydrated,
  recipeTierRequest: linkedTake ? null : recipeTierRequest,
  linkedTier: model === linkedModel ? linkedTier : null,
  ltx23NativeWorkflow: ltxCatalog && (
    Boolean(activeLtxContinuity) || Boolean(videoWindowsDraft && videoWindowsModel === model && videoWindowsAvailable(model, mode))
  ),
  videoModels,
  macVideoModels,
  mode,
  macCapabilities,
  setModel,
  setRecipeTierRequest,
  setRecipeModelNotice,
  });

  const { samplerOptions, schedulerOptions } = useSamplerControls(selectedModel, activeBackend, { sampler, scheduler, setSampler, setScheduler });


  const {
    lastI2vAssetIdRef
  } = useVideoReferences({
    hasRestoredSource,
  preserveLinkedSource: linkedTake,
  selectedAssetId,
  selectedAsset,
  setSourceAssetOrigin,
  setSourceAssetId,
  setSourceClipAssetId,
  launchRequest,
  setMode,
  setModel,
  setSelectedPresetId,
  setCharacterId,
  setCharacterLookId,
  assets,
  assetCatalogComplete,
  setLastFrameAssetId,
  setBridgeRightClipAssetId,
  setReferenceAssetIds,
  setSourceClipAssetIds,
  setRefModSelections,
  setSettingsTab,
  personTracks,
  setPersonTrackId,
  selectedModel,
  setDuration,
  setResolution,
  setFps,
  sourceAssetId,
  lastFrameAssetId,
  mode
  });

  useVideoRecipeReplay({
    launchRequest,
  setRecipeTierRequest,
  setExpectedImportedModelRef,
  setReplayReferenceResize,
  setSelectedPresetId,
  setMode,
  macVideoModels,
  setModel,
  setRecipeModelNotice,
  setStyleId,
  setAppearance,
  setPrompt,
  setNegativePrompt,
  setSeed,
  setResolution,
  setDuration,
  setVideoWindowsDraft,
  setFps,
  setQuality,
  setSelectedLoraIds,
  setLoraWeights,
  setVeda,
  setStepsOverride,
  setGuidanceOverride,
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
  setFlashAttn,
  setLossyAttention,
  setStepCache,
  setNag,
  setTextEncoderModel,
  model,
  setLightning,
  setVideoConditioningStrength,
  setBridgeRightVideoConditioningStrength,
  videoModels,
  setSourceAssetOrigin,
  setSourceAssetId,
  setLastFrameAssetId,
  setSourceClipAssetId,
  setBridgeRightClipAssetId,
  setSourceClipAssetIds,
  setReferenceAssetIds,
  setReferenceAudioAssetIds,
  setRefModSelections,
  setRefModComposition,
  setH3AnchorFrames,
  setH3TrimOverlap,
  setContinuityDraft,
  setLtxNoAudio,
  setLtxGuideAssetIds,
  setVideoWindowsModel,
  setFitMode,
  setCharacterId,
  setCharacterLookId,
  setPersonTrackId,
  setReplacementMode,
  lastI2vAssetIdRef
  });

  useVideoModeSelection({
    selectedModel,
  mode,
  macCapabilities,
  modelsForMode,
  model,
  setModel,
  videoModels,
  preservedRecipeModel
  });

  const {
    presetName,
    setPresetName,
    presetScope,
    setPresetScope,
    savingPreset,
    presetSaveMessage,
    setPresetSaveMessage,
    handleSaveAsPreset
  } = useVideoPresetState({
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
  setNag,
  nag,
  presetNag,
  nagError: nagBlockMessage,
  nagGuidanceScale: outgoingNag ? nagGuidanceScale : null,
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
  appearance: appearance.selection,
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
  refModSelections,
  refModComposition,
  showRefMods: referenceCaps(selectedModel).refMods > 0,
  refModPresetFields: refModPreset.fields,
  h3ReferenceResize: isMinimaxH3Entry(selectedModel) ? replayReferenceResize : null,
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
  });

  useEffect(() => {
    if (mode !== "replace_person") {
      return;
    }
    const firstMatchingTrack = personTracks.find((track) => track.sourceAssetId === sourceClipAssetId);
    if (firstMatchingTrack && !personTracks.some((track) => track.id === personTrackId)) {
      setPersonTrackId(firstMatchingTrack.id);
    }
  }, [mode, personTracks, personTrackId, sourceClipAssetId]);

  const modeOptions = [
    // Text→Video first, mirroring Image Studio (Text → Image first) and the default mode (sc-5716).
    ["text_to_video", "Text → Video"],
    ["image_to_video", "Image → Video"],
    ["first_last_frame", "First → Last"],
    ["extend_clip", "Extend"],
    ["video_bridge", "Bridge"],
    ["replace_person", "Replace person"],
    // Reference-driven video (sc-4703): enabled only on models whose capabilities include it
    // (today: the MiniMax-H3 reference entry), the same per-model gating as Replace person.
    ["reference_to_video", "Reference → Video"],
    // SCAIL-2 character animation (epic 5439 / sc-5449): a reference character image + a driving
    // video → the character animated with the driving motion. Enabled only on the model whose
    // capabilities include it (today: scail2_14b); the same per-model gating as the others.
    ["animate_character", "Animate character"],
  ];
  // Served platform availability: disable mode tabs only under active platform gating when no
  // available model serves the mode. Inert pre-load (before capabilities arrive) and in observe
  // mode so tabs fall back to the manifest declaration alone.
  const modeTabBlocked = (value) =>
    platformGating && modelsForMode(value).length === 0;
  // The tab tooltip names the active gating platform.
  const modeTabBlockedText =
    activeGatingBackend(macCapabilities) === "candle"
      ? "No installed model supports this mode on this platform (macOS/MLX only)."
      : "No installed model supports this mode on macOS.";
  const matchingTracks = useMemo(
    () =>
      mode === "replace_person"
        ? personTracks.filter((track) => track.sourceAssetId === sourceClipAssetId)
        : [],
    [mode, personTracks, sourceClipAssetId],
  );
  const latestDetectionJob = useMemo(() => {
    if (mode !== "replace_person" || !activeProject?.id || !sourceClipAssetId) {
      return null;
    }
    let latest = null;
    for (const job of jobs) {
      if (
        job.type === "person_detect" &&
        job.status === "completed" &&
        job.projectId === activeProject.id &&
        job.payload?.sourceAssetId === sourceClipAssetId &&
        (!latest || job.createdAt.localeCompare(latest.createdAt) > 0)
      ) {
        latest = job;
      }
    }
    return latest;
  }, [activeProject?.id, jobs, mode, sourceClipAssetId]);
  const detectionResult = latestDetectionJob?.result ?? null;
  const representativeFrame = assets.find((asset) => asset.id === detectionResult?.frameAssetId);
  const selectedDetection = detectionResult?.detections?.find((item) => item.id === selectedDetectionId) ?? detectionResult?.detections?.[0];
  const selectedTrack = personTracks.find((track) => track.id === personTrackId);
  const comparisonAsset = latestAssets.find((asset) => asset.recipe?.mode === "replace_person");
  const comparisonSource = assets.find((asset) => asset.id === comparisonAsset?.lineage?.sourceClipAssetId);
  // Per-model reference-media caps (sc-17160), read at the FORM (sc-17161). Before this the four
  // caps had Rust readers only, so an over-selection was submittable and came back as a 400.
  const refCaps = useMemo(() => referenceCaps(selectedModel), [selectedModel]);
  // Which reference pickers a MODE + MODEL pair can actually feed. `reference_to_video` was the
  // only mode serving multi-modal references when MiniMax-H3 Ref2VA arrived; the audio picker keys
  // on the declared cap alone (default 0) because no other model takes audio references, and the
  // clip picker keys on the cap being DECLARED, not merely non-zero — the blanket default is 8, so
  // a value check would offer reference clips on a model whose engine encodes images only.
  // SW-6060: on the MiniMax-H3 reference entry the native references also ride on a clip
  // continuation, and Reference to Video takes optional first/last keyframes beside them (or no
  // reference at all — a text render on the reference checkpoint).
  const h3ReferenceEntry = model === MINIMAX_H3_REFERENCE_MODEL;
  const takesReferences = mode === "reference_to_video" || (h3ReferenceEntry && mode === "extend_clip");
  const h3Keyframes = h3ReferenceEntry && mode === "reference_to_video";
  const supportsVideoWindows = videoWindowsAvailable(model, mode);
  const windowModelMatches = !videoWindowsDraft || (videoWindowsModel ? videoWindowsModel === model : h3Catalog);
  const canUseVideoWindows = supportsVideoWindows && windowModelMatches && !activeContinuity;
  const currentVideoWindows = canUseVideoWindows ? videoWindowsDraft : null;
  const canUseLtxContinuity = ltxCatalog && (ltxContinuing || ltx23GenerationMode(mode));
  const outgoingH3Continuity = h3Catalog && !currentVideoWindows ? activeH3Continuity : null;
  const ltxContinuitySettings = canUseLtxContinuity && !currentVideoWindows ? activeLtxContinuity : null;
  const outgoingLtxContinuity = ltxContinuitySettings && linkedLtx && savedContinuity?.hasAudio === false &&
    ltxContinuitySettings.audioHoldFrames == null
    ? { ...ltxContinuitySettings, audioHoldFrames: 0 }
    : ltxContinuitySettings;
  const parentAsset = linkedLtx && ltxSavedContinuity(continuedClip) && !continuedClip.status?.trashed ? continuedClip : null;
  const parentAdapters = useLtxTakeAdapters(parentAsset, token);
  const renderLoras = linkedLtx
    ? (parentAdapters.stack ?? []).flatMap(({ id, weight }) => {
        const installed = compatibleLoras.find((lora) => lora.id === id);
        return installed ? [{ ...installed, linkedWeight: weight }] : [];
      })
    : selectedLoras;
  const renderLoraWeight = linkedLtx
    ? (lora) => lora.linkedWeight
    : effectiveLoraWeight;
  const missingParentAdapters = parentAdapters.stack?.filter(({ id }) => !renderLoras.some((lora) => lora.id === id)) ?? [];
  const parentAdapterIssue = parentAsset && (
    parentAdapters.loading ? "Loading the source take’s saved adapters." :
    !parentAdapters.stack ? "Could not read the source take’s saved adapters. Reload them in Character & LoRAs or choose another source." :
    missingParentAdapters.length > 0
      ? `Restore the source take’s installed LoRAs in Character & LoRAs: ${missingParentAdapters.map(({ name, id }) => name ?? id).join(", ")}.`
      : null
  );
  const ltxWindowsActive = ltxCatalog && Boolean(currentVideoWindows);
  const ltxNative = Boolean(outgoingLtxContinuity || ltxWindowsActive);
  const fixedLtxSampler = ltxWindowsActive || linkedLtx ||
    Boolean(outgoingLtxContinuity?.endAnchor || outgoingLtxContinuity?.scene?.strength > 0);
  const ltxMuteAvailable = ltxCatalog && (ltxNative || activeBackend === "mlx");
  const outgoingLtxNoAudio = ltxNoAudio && ltxMuteAvailable;
  const showLtxGuides = ltxNative;
  const showDecodedClipStrength = showLtxGuides ? ltxGuideAssetIds.length > 0 : showClipStrength && !linkedLtx;
  const h3UnavailableMessage = activeH3Continuity && (
    recipeModelNotice ? `Install or choose ${recipeModelNotice} to restore this linked recipe, or turn off continuity.` :
    !h3Catalog && !linkedH3 ? "Choose a supported MiniMax-H3 model to restore this take, or turn off continuity." : null
  );
  const showAudioReferences = takesReferences && refCaps.audio > 0;
  const showReferenceClips = takesReferences && refCaps.clipsDeclared && refCaps.clips > 0;
  // The reference media this mode will actually SEND. The gate counts these rather than the raw
  // state so the client refusal and the payload can never disagree about what was selected — the
  // same single-expression rule `videoStudioValidation.js` exists to keep.
  const outgoingReferenceAssetIds = [
    "reference_to_video",
    "animate_character",
  ].includes(mode) || takesReferences
    ? referenceAssetIds
    : [];
  const outgoingSourceClipAssetIds = showLtxGuides ? ltxGuideAssetIds : showReferenceClips ? sourceClipAssetIds : [];
  // The audio references the selected MODEL will carry, gated on its declared
  // `limits.maxReferenceAudioAssets` (default 0) rather than a hardcoded mode list — which modes
  // take audio references is a model fact, which is why the payload slot was never mode-gated.
  // Before this the payload sent the raw state, so a selection made on Ref2VA rode along into a
  // job for a model that declares no audio cap at all.
  const outgoingReferenceAudioAssetIds = refCaps.audio > 0 ? referenceAudioAssetIds : [];
  // RefMods follow the selected model's declared limit, including imported H3 fine-tunes.
  const showRefMods = refCaps.refMods > 0;
  // The help icon opens the section for the open settings tab, the Replace person comparison or
  // the mode (SW-7500). A RefMods tab left open on a model without RefMods shows no panel, so it
  // is not reported; the comparison only while its panel shows.
  useHelpSubView(videoStudioHelp, {
    dialog: guideOpen ? "guide" : null,
    tab: settingsTab === "refmods" && !showRefMods ? null : settingsTab,
    comparison: comparisonAsset?.recipe?.mode === "replace_person" && comparisonSource ? comparisonMode : null,
    mode,
  });
  // The canonical wire form: the editing state's axis indexes and unnamed axes are dropped.
  const outgoingRefModIds = useMemo(
    () => (showRefMods ? normalizeRefModSelections(refModSelections) : []),
    [showRefMods, refModSelections],
  );
  // SW-6059: the composition rides on a model that takes RefMods. Without any RefMod only its step
  // curve does, since that also re-mixes native references and keyframes (SW-6062).
  const outgoingRefModComposition = showRefMods
    ? composeOutgoingRefMods(refModComposition, outgoingRefModIds.length)
    : null;
  // The keyframes and continuation guide this request carries, by the same predicates the payload
  // builder uses, so the composition gate below judges exactly what is sent.
  const outgoingFirstFrame =
    ["image_to_video", "first_last_frame"].includes(mode) || h3Keyframes ? sourceAssetId : "";
  const outgoingLastFrame =
    mode === "first_last_frame" || (acceptsLastOnly && mode === "image_to_video") || h3Keyframes || h3Continuing
      ? lastFrameAssetId
      : "";
  const h3ContinuationAdvanced = h3Continuing && !outgoingH3Continuity
    ? { motionAnchorFrames: Number(h3AnchorFrames), trimOverlap: h3TrimOverlap }
    : null;
  // SW-6060: the shared MiniMax-H3 composition rule, at the frame count this request renders —
  // the same rule the API, the scheduler, the MCP tool and the worker run, so Generate is never
  // enabled for a request they would refuse.
  // The source clip's recorded size, judged against the canvas by the same aspect rule the API and
  // the worker apply (the engine cover-crops the guide, so a mismatch would reframe at the seam).
  const h3RenderFrames = minimaxH3FramesForDuration(duration);
  const effectiveSteps = finiteNumberOrUndefined(stepsOverride) ?? activeTurboVariant?.sampling?.steps ?? selectedModel?.defaults?.steps ?? 50;
  const windowSteps = stepsPinned || stepsOffMenu ? activeTurboVariant?.sampling?.steps ?? selectedModel?.defaults?.steps ?? 50 : effectiveSteps;
  const setLtxMuted = (mute) => {
    setLtxNoAudio(mute);
    if (mute) setContinuityDraft((current) => current?.family === "ltx" ? {
      ...current,
      settings: {
        ...current.settings,
        ...(current.kind === "linked" ? { audioHoldFrames: 0 } : {}),
        ...(current.settings.endAnchor ? { endAnchor: { ...current.settings.endAnchor, audioHoldFrames: 0 } } : {}),
      },
    } : current);
  };
  const windowPlanning = currentVideoWindows ? planVideoWindows(currentVideoWindows, {
    model, steps: windowSteps, fps: Number(renderFps), noAudio: outgoingLtxNoAudio,
  }) : null;
  const ltxRenderFrames = ltxFrameCount(duration, renderFps);
  const continuousGuidePlan = ltxWindowsActive ? windowPlanning?.plan : null;
  // The menu backend falls back to Candle in observe mode. Only an active gate identifies this lane.
  const candleContinuity = outgoingLtxContinuity && activeGatingBackend(macCapabilities) === "candle";
  const ltxGuideShapeIssue = (continuousGuidePlan || candleContinuity) && ltxDecodedGuideError(
    ltxGuideAssetIds.map((id) => videoAssets.find((asset) => asset.id === id)),
    continuousGuidePlan ? Math.min(continuousGuidePlan.windowFrames, continuousGuidePlan.totalFrames) : ltxRenderFrames,
    { continuous: Boolean(continuousGuidePlan) },
  );
  const ltxGuideError = showLtxGuides && ltxGuideAssetIds.length > 0 && (
    ltxGuideAssetIds.length > refCaps.clips
      ? `LTX-2.3 takes up to ${refCaps.clips} decoded clip guides. Remove the extras.`
      : ltxGuideShapeIssue ||
        (!renderLoras.some((lora) => loraLooksLikeIcLora(lora) && Number(renderLoraWeight(lora)) !== 0)
          ? "Decoded clip guides need a compatible IC-LoRA in Character & LoRAs. Remove the guides to continue without them."
          : null)
  );
  const videoWindowsBlockMessage = videoWindowsDraft && (
    activeContinuity ? "Turn off saved continuity before rendering continuous video." :
    !windowModelMatches ? "Restore the model used for this continuous video draft, or turn off continuous video." :
    !canUseVideoWindows ? "Continuous video requires a supported MiniMax-H3 or LTX-2.3 generation mode. Change modes or turn off continuous video." :
    outgoingNag ? "Turn off NAG to generate Continuous video." :
    h3Catalog && veda?.enabled && activeBackend === "candle" ? "Turn off Veda to render continuous video on Candle/CUDA." :
    windowPlanning.error
  );
  const outgoingVideoWindows = currentVideoWindows ? authoredVideoWindows(currentVideoWindows) : null;
  const recipeIdentity = continuityDraft?.recipeIdentity;
  const h3RecipeAssetId = outgoingH3Continuity && recipeIdentity &&
    recipeIdentity.sourceClipAssetId === (linkedH3 ? sourceClipAssetId : null) &&
    recipeIdentity.sceneAssetId === (outgoingH3Continuity.protection?.sceneAssetId ?? null) &&
    recipeIdentity.endAssetId === (outgoingH3Continuity.endAnchor?.assetId ?? null)
    ? recipeIdentity.assetId
    : null;
  const ltxRecipeAssetId = outgoingLtxContinuity && recipeIdentity &&
    recipeIdentity.sourceClipAssetId === (linkedLtx ? sourceClipAssetId : null) &&
    recipeIdentity.sceneAssetId === (outgoingLtxContinuity.scene?.assetId ?? null) &&
    recipeIdentity.endAssetId === (outgoingLtxContinuity.endAnchor?.assetId ?? null)
    ? recipeIdentity.assetId
    : null;
  const [canvasWidth, canvasHeight] = String(resolution ?? "").split("x").map(Number);
  const h3AspectMessage = continuedClip && !linkedH3
    ? minimaxH3GuideAspectError(model, continuedClip.file?.width, continuedClip.file?.height, canvasWidth, canvasHeight)
    : null;
  const h3CompositionMessage = h3Catalog
    ? h3AspectMessage ?? minimaxH3CompositionError(
        {
          model,
          mode,
          fps,
          effectiveSteps,
          sourceAssetId: outgoingFirstFrame,
          lastFrameAssetId: outgoingLastFrame,
          sourceClipAssetId: mode === "extend_clip" ? sourceClipAssetId : "",
          referenceAssetIds: outgoingReferenceAssetIds,
          sourceClipAssetIds: showReferenceClips ? sourceClipAssetIds : [],
          referenceAudioAssetIds: refCaps.audio > 0 ? referenceAudioAssetIds : [],
          refModIds: outgoingRefModIds,
          // An audio reference may pair with a contributing RefMod; whether one contributes depends
          // on the axes and retention, so the rule sees the composition that is sent.
          refModComposition: outgoingRefModComposition,
        },
        h3RenderFrames,
        outgoingH3Continuity ? { h3Continuity: outgoingH3Continuity, veda, nag: outgoingNag } : h3ContinuationAdvanced ?? {},
      )
    : null;
  // SW-6059: the engine refusal of the draft composition, if any — set from the preview below
  // (which resolves the exact request a submit would send).
  const [refModPreviewError, setRefModPreviewError] = useState("");
  // SW-6062: a RefMod on an axis still being named would be sent at full strength (the wire form
  // drops the unnamed axis), so Generate waits until the axis is named or the RefMod leaves it.
  const unnamedAxisMessage = useMemo(
    () =>
      showRefMods
        ? unnamedAxisRefModMessage(
            refModSelections,
            refModComposition,
            new Map(refModCatalog.refMods.map((refMod) => [refMod.id, refMod.name])),
          )
        : "",
    [showRefMods, refModSelections, refModComposition, refModCatalog.refMods],
  );
  const refModBlockMessage =
    outgoingRefModIds.length > refCaps.refMods
      ? `${selectedModel?.name ?? "This model"} takes up to ${refCaps.refMods} RefMods — remove ${outgoingRefModIds.length - refCaps.refMods}.`
      : unnamedAxisMessage ||
        (h3CompositionMessage ??
          (showRefMods && refModPreviewError ? `RefMod composition: ${refModPreviewError}` : null));
  const applyRefModPromptHint = useCallback(
    (hint) => setPrompt((current) => applyPromptHint(current, hint)),
    [],
  );
  // SW-6060: "Continue clip" on a clip a MiniMax-H3 entry rendered — Extend on that same entry
  // (and therefore the same checkpoint), with the clip as the source.
  const continueClip = useCallback((asset, linked = false) => {
    const continuationModel = linkedContinuationModel(asset);
    if (!continuationModel) {
      return;
    }
    setUserModel(continuationModel);
    setMode("extend_clip");
    setVideoWindowsDraft(null);
    setVideoWindowsModel(null);
    setSourceClipAssetId(asset.id);
    const state = savedLinkedContinuity(asset);
    const ltx = continuationModel === LTX23_CONTINUITY_MODEL;
    if (ltx) {
      setLtxNoAudio(false);
      setLtxGuideAssetIds([]);
    }
    setContinuityDraft(linked && state
      ? {
          kind: "linked",
          ...(ltx ? { family: "ltx" } : {}),
          settings: ltx ? ltxInitialLinkedSettings(state, ltxFrameCount(duration, state.fps)) : minimaxH3InitialLinkedSettings(state),
        }
      : null);
    if (linked && state) {
      setH3ContinuationNotice("");
      return;
    }
    // Ordinary Extend can match the aspect using the nearest catalog resolution.
    const target = videoModels.find((item) => item.id === continuationModel);
    const match = pickClosestResolution(asset.file?.width, asset.file?.height, target?.limits?.resolutions);
    if (match) {
      setResolution(match);
      setH3ContinuationNotice(
        `Resolution set to ${match} to match the clip (${asset.file.width}x${asset.file.height}).`,
      );
    } else {
      setH3ContinuationNotice("");
    }
  }, [duration, setUserModel, videoModels]);
  const hasInputs =
    mode === "text_to_video" ||
    (mode === "image_to_video" && (sourceAssetId || (acceptsLastOnly && lastFrameAssetId))) ||
    (mode === "first_last_frame" && sourceAssetId && lastFrameAssetId) ||
    (mode === "extend_clip" && sourceClipAssetId) ||
    (mode === "video_bridge" && sourceClipAssetId && bridgeRightClipAssetId) ||
    (mode === "replace_person" && sourceClipAssetId && personTrackId && characterId) ||
    // `reference_to_video` needs at least one VISUAL reference — an image or a video clip. Audio
    // references ride along and can never be the only one.
    //
    // sc-17159 widened this from images-alone because MiniMax-H3 Ref2VA also takes clips and audio;
    // the clip half was right and the audio half was not. sc-19574 settled it against the reference
    // implementation: diffusers `MiniMaxH3` refuses `set(kinds) == {"audio"}` outright — an audio
    // reference never reaches the conditioner, so an audio-only set leaves the visual stream
    // unconditioned — and the worker refuses it too (sc-19508). Enabling Generate for a shape three
    // layers down rejects is exactly the "the product offers it and then says no" gap this closes;
    // `validate_video_job` now 400s the same shape with the same rule.
    // A saved RefMod (SW-6056) is a stored VISUAL reference, so it conditions the render on its own.
    (mode === "reference_to_video" &&
      (referenceAssetIds.length > 0 ||
        outgoingSourceClipAssetIds.length > 0 ||
        contributingRefModCount({
          refModIds: outgoingRefModIds,
          refModComposition: outgoingRefModComposition,
        }) > 0)) ||
    // SW-6060: the MiniMax-H3 reference entry renders text-only (and zero-strength RefMod)
    // requests on its own checkpoint; the composition rule above refuses an audio-only set.
    (mode === "reference_to_video" && h3ReferenceEntry) ||
    // SCAIL-2 character animation (sc-5449): a driving video + a reference character image.
    // Once the paired multi-reference descriptor is live, its source-position table admits 1–6
    // ordered character images. Keep all seven in state to show a rejection; never truncate one.
    (mode === "animate_character" && sourceClipAssetId && referenceAssetIds.length > 0);
  const scail2ReferenceOverflow =
    mode === "animate_character" &&
    scail2MultiReferenceEnabled &&
    referenceAssetIds.length > MAX_SCAIL2_REFERENCE_CHARACTERS;
  // Don't let Replace Person queue a job the readiness endpoint says no live
  // worker can run — that would sit unclaimable instead of honoring the gate.
  const replaceReady = mode !== "replace_person" || personReadiness?.replace?.ready !== false;
  // Image-conditioned models (a manifest `promptless` flag) take no text prompt;
  // they animate the source image, so don't gate submission on prompt text.
  const promptless = Boolean(selectedModel?.promptless);
  const [width, height] = renderResolution.split("x").map(Number);
  const durationOptions = selectedModel?.limits?.durations ?? [4, 6, 8, 10];
  const resolutionOptions = useMemo(
    () =>
      selectedModel?.limits?.resolutions ?? [
        "768x512",
        "640x640",
        "1280x720",
        "720x1280",
      ],
    [selectedModel?.limits?.resolutions],
  );

  // Effective inputs once the general-preset stack folds in (epic 11949); drives the live
  // preview and (Phase 5) the client-authoritative submit.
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
  const stackActive = generalStack.length > 0;
  const linkedModelMissing = linkedModel && !macVideoModels.some((entry) => entry.id === linkedModel);
  const h3LinkedSourceMessage = h3UnavailableMessage ?? (linkedH3
    ? !continuedClip && assetCatalogComplete === false
      ? "Loading the linked source clip."
      : linkedModelMissing
        ? `Install ${linkedModel === MINIMAX_H3_REFERENCE_MODEL ? "MiniMax-H3 Reference" : "MiniMax-H3"} to continue this take, or turn off linked continuation to use ordinary Extend.`
        : minimaxH3LinkedSourceError({ source: continuedClip, model, settings: activeH3Continuity })
    : null);
  const h3AnchorAssets = outgoingH3Continuity ? videoAssets.filter((asset) => {
    const resolution = stackActive && composedStack.resolution && !linkedH3 ? composedStack.resolution : renderResolution;
    return !asset.status?.trashed && minimaxH3SavedContinuity(asset) &&
      minimaxH3ContinuationModel(asset) === model &&
      minimaxH3LinkedTier(asset) === quantTier &&
      minimaxH3LinkedResolution(asset) === resolution;
  }) : [];
  const h3AnchorMessage = outgoingH3Continuity && minimaxH3AnchorAssetError({
    settings: outgoingH3Continuity, source: linkedH3 ? continuedClip : null,
    compatibleAssets: h3AnchorAssets, videoAssets, steps: effectiveSteps,
  });
  const ltxAnchorAssets = outgoingLtxContinuity ? videoAssets.filter((asset) => {
    const state = ltxSavedContinuity(asset);
    const targetResolution = stackActive && composedStack.resolution && !linkedTake ? composedStack.resolution : renderResolution;
    return !asset.status?.trashed && state && ltxLinkedTier(asset) === quantTier &&
      minimaxH3LinkedResolution(asset) === targetResolution && state.fps === Number(renderFps);
  }) : [];
  const sceneAnchorAsset = outgoingLtxContinuity?.scene?.source === "replace"
    ? ltxAnchorAssets.find((asset) => asset.id === outgoingLtxContinuity.scene.assetId) : null;
  const endAnchorAsset = outgoingLtxContinuity?.endAnchor
    ? ltxAnchorAssets.find((asset) => asset.id === outgoingLtxContinuity.endAnchor.assetId) : null;
  const sceneAdapters = useLtxTakeAdapters(sceneAnchorAsset === parentAsset ? null : sceneAnchorAsset, token);
  const endAdapters = useLtxTakeAdapters(endAnchorAsset === parentAsset || endAnchorAsset === sceneAnchorAsset ? null : endAnchorAsset, token);
  const renderAdapterStack = linkedLtx ? parentAdapters.stack : renderLoras.map((lora) => ({
    id: lora.id, weight: renderLoraWeight(lora),
  }));
  const anchorAdapterIssue = (asset, adapters, role) => {
    if (!asset || !renderAdapterStack) return null;
    if (adapters.loading) return `Loading the ${role} take’s saved adapters.`;
    if (!adapters.stack) return `Could not read the ${role} take’s saved adapters. Choose another ${role} take or clear the selection.`;
    if (sameLtxAdapterStack(adapters.stack, renderAdapterStack)) return null;
    return linkedLtx
      ? `The ${role} take used a different LoRA stack. Choose a ${role} take rendered with the source take’s LoRAs and weights.`
      : `The ${role} take used a different LoRA stack. Match its LoRAs, order and weights in Character & LoRAs, or choose another ${role} take.`;
  };
  const anchorStackIssue =
    anchorAdapterIssue(sceneAnchorAsset, sceneAnchorAsset === parentAsset ? parentAdapters : sceneAdapters, "scene") ??
    anchorAdapterIssue(endAnchorAsset, endAnchorAsset === parentAsset ? parentAdapters : endAnchorAsset === sceneAnchorAsset ? sceneAdapters : endAdapters, "end anchor");
  const ltxUnavailableMessage = activeLtxContinuity && (
    !macVideoModels.some((entry) => entry.id === LTX23_CONTINUITY_MODEL)
      ? "Install LTX-2.3 to restore this linked recipe, or turn off continuity."
      : !outgoingLtxContinuity
        ? "Choose a supported LTX-2.3 mode to restore this take, or turn off continuity."
        : null
  );
  const ltxLinkedSourceMessage = linkedLtx && (
    !continuedClip && assetCatalogComplete === false ? "Loading the linked source clip." :
    continuedClip && (!linkedTier || !linkedResolution || !savedContinuity?.fps)
      ? "The linked take has no recorded LTX-2.3 tier, resolution or frame rate. Choose another take or use ordinary Extend."
      : null
  );
  const ltxAnchorMessage = outgoingLtxContinuity && ltxContinuityError({
    source: continuedClip, linked: linkedLtx, settings: outgoingLtxContinuity, frames: ltxRenderFrames,
    fps: Number(renderFps), noAudio: outgoingLtxNoAudio, compatibleAssets: ltxAnchorAssets, videoAssets,
    hasFirstFrame: Boolean(outgoingFirstFrame),
    hasLastFrame: Boolean(outgoingLastFrame),
  });
  const continuitySourceMessage = h3LinkedSourceMessage || h3AnchorMessage ||
    ltxUnavailableMessage || ltxLinkedSourceMessage || ltxAnchorMessage || parentAdapterIssue || anchorStackIssue || ltxGuideError;

  // Style Catalog axis (sc-13136): mirror the Image Studio's Style picker into the Video Studio.
  // composeStyledPrompt wraps the outgoing prompt LAST — AFTER the general-preset stack fold above —
  // so the style's Subject:/Style: block sits around the already-preset-composed prompt. Video
  // has no structured-caption or batch modes (the two the image lane gates the composer off for), so
  // the exclusions here are a promptless (image-conditioned) model, which sends no text prompt to
  // wrap, and a booru-tag model, whose comma-separated-tag convention the catalog's prose entries do
  // not fit (mirrors the Image Studio gate). No video model declares `captionStyle: "tags"` today, so
  // the tag arm is inert — it is here so a future tag-convention video model inherits the gate rather
  // than silently acquiring a mismatched axis. `stylePromptBase` is the SAME base the styleless submit
  // sends, so the live preview and the submit compose from one string and can never drift.
  const styleAxisAvailable = !promptless && selectedModel?.captionStyle !== "tags";
  const activeStyleText = styleTextForId(styleAxisAvailable ? styleId : null);
  const styleApplied = styleAxisAvailable && ((typeof activeStyleText === "string" && activeStyleText.trim() !== "") || appearance.active);
  const stylePromptBase = stackActive ? composedStack.prompt : prompt;
  const composedStylePrompt = styleApplied
    ? composeStyledPrompt({ styleText: activeStyleText, userPrompt: stylePromptBase, directives: appearance.resolved.directives })
    : null;

  // One summary gates Generate and carries every reason it might be dead, so the button
  // and the messages can't drift — the bug this screen used to embody, where `canSubmit`
  // and `blockedMessage` re-derived the same rules side by side (epic 10644).
  const vedaSteps = effectiveSteps;
  const vedaBlockMessage = vedaControlError(showTurbo, veda);
  const { block: outgoingLossyAttention, error: lossyAttentionBlockMessage } = resolveLossyAttention({
    backend: activeBackend,
    model: selectedModel,
    options: lossyAttention,
  });
  const stepCacheApplicable = !ltxWindowsActive && VIDEO_OPTION_REGISTRY.matches(
    "advanced.stepCache",
    buildOptionContext({
      operation: mode,
      model: selectedModel ?? { type: "video" },
    }),
  );
  const { block: outgoingStepCache, error: stepCacheBlockMessage } = resolveStepCache({
    options: stepCache,
    applicable: stepCacheApplicable,
    lightning: Boolean(showLightning && lightning),
    transformerVariant: isLtx25VideoModel(selectedModel) ? transformerVariant : null,
    sampler,
  });
  const videoDraft = useMemo(
    () => ({
      activeProject,
      promptless,
      prompt,
      // sc-13136: measure the COMPOSED outgoing prompt against the backend cap, but only when a
      // style is active (styleless behavior unchanged). `composedStylePrompt` is the exact string
      // submitted, so the readout and the blocking Generate error can never disagree.
      styleActive: styleApplied,
      composedPrompt: composedStylePrompt ?? "",
      implementedMode,
      unsupportedModeMessage,
      unavailableModelMessage,
      hasInputs,
      replaceReady,
      executionTierBlockMessage,
      vedaBlockMessage,
      lossyAttentionBlockMessage,
      stepCacheBlockMessage,
      nagBlockMessage,
      refModBlockMessage,
      h3LinkedSourceMessage: continuitySourceMessage,
      videoWindowsBlockMessage,
      modelName: selectedModel?.name,
      presetMissing: linkedLtx ? [] : presetValidationResult.missing,
      presetIncompatible: linkedLtx ? [] : presetValidationResult.incompatible,
      loraIncompatible: linkedLtx ? [] : selectedLoraValidationResult.incompatible,
    }),
    [
      activeProject,
      promptless,
      prompt,
      styleApplied,
      composedStylePrompt,
      implementedMode,
      unsupportedModeMessage,
      unavailableModelMessage,
      hasInputs,
      replaceReady,
      executionTierBlockMessage,
      vedaBlockMessage,
      lossyAttentionBlockMessage,
      stepCacheBlockMessage,
      nagBlockMessage,
      refModBlockMessage,
      continuitySourceMessage,
      linkedLtx,
      videoWindowsBlockMessage,
      selectedModel,
      presetValidationResult,
      selectedLoraValidationResult,
    ],
  );
  const videoValidity = useValidation(videoGenerateValidation, videoDraft, undefined);
  const stackAddsNegative = generalStack.some((preset) => Boolean(preset?.defaults?.negativePrompt));
  const stackAddsCount = generalStack.some((preset) => Number.isFinite(Number(preset?.defaults?.count)));
  const fpsOptions = selectedModel?.limits?.fps ?? [24, 25, 30];
  // `limits.hardMinSteps` (sc-19426) had no web reader — the Steps input hardcoded min="1".
  const minSteps = minStepsForModel(selectedModel);
  const durationHint =
    selectedModel?.ui?.durationHint ??
    (selectedModel?.limits?.recommendedMaxDuration ? `Recommended: ${selectedModel.limits.recommendedMaxDuration}s or less.` : "");
  const replacementModeLabels = {
    face_only: "Face Only",
    full_person_keep_outfit: "Full Person, Keep Outfit",
    full_person_replace_outfit: "Full Person, Replace Outfit",
  };

  const {
    submit,
    draft: portableDraft,
    buildRequest,
  } = useVideoSubmission({
    submitting,
    flashAttn,
    lossyAttention: outgoingLossyAttention,
    stepCache: outgoingStepCache,
    nag: outgoingNag,
    nagGuidanceScale: outgoingNag ? nagGuidanceScale : null,
  generationBlocked: !videoValidity.ready,
  setSubmitting,
  stackActive,
  composedStack,
  createVideoJob,
  mode,
  styleApplied,
  composedStylePrompt,
  prompt,
  supportsNegativePrompt,
  negativePrompt,
  model,
  expectedImportedModelRef,
  ltx25AutoDurationEnabled,
  duration,
  fps: renderFps,
  width,
  height,
  quality,
  seed,
  selectedPreset,
  characterId,
  characterLookId,
  importedLastOnly,
  sourceAssetOrigin,
  lastFrameAssetId,
  sourceAssetId,
  fitMode,
  acceptsLastOnly,
  sourceClipAssetId,
  outgoingSourceClipAssetIds,
  bridgeRightClipAssetId,
  outgoingReferenceAssetIds,
  outgoingReferenceAudioAssetIds,
  outgoingRefModIds,
  outgoingRefModComposition,
  h3Keyframes,
  h3Continuing,
  h3ContinuationAdvanced,
  h3Continuity: outgoingH3Continuity,
  h3RecipeAssetId,
  ltxContinuity: outgoingLtxContinuity,
  ltxRecipeAssetId,
  noAudio: outgoingLtxNoAudio,
  videoWindows: outgoingVideoWindows,
  personTrackId,
  replacementMode,
  selectedLoras: renderLoras,
  effectiveLoraWeight: renderLoraWeight,
  veda,
  resolution: renderResolution,
  durationHint,
  selectedTrack,
  replacementModeLabels,
  styleId,
  stylePromptBase,
  appearanceSelection: appearance.selection,
  appearanceActive: appearance.active,
  appearanceNegative: appearance.resolved.negative,
  replayReferenceResize,
  selectedModel,
  checkpointVariants: outgoingCheckpointVariants,
  vaeDecoder,
  autoDuration,
  autoDurationMinSeconds,
  autoDurationMaxSeconds,
  temporalUpsampleRounds,
  supportsPromptEnhancement: supportsPromptEnhancement && !ltxWindowsActive,
  enhancePrompt,
  supportsTextEncoderSelection: supportsTextEncoderSelection && !ltxWindowsActive,
  selectedTextEncoderModel,
  defaultTextEncoderId,
  selectedTierQuantize,
  sampler: fixedLtxSampler ? "euler" : sampler,
  scheduler: ltxWindowsActive ? "default" : scheduler,
  schedulerShift: ltxWindowsActive ? "" : schedulerShift,
  showLightning,
  lightning,
  lightningActive,
  stepsPinned,
  stepsOffMenu,
  stepsOverride,
  supportsGuidance,
  guidanceOverride,
  showClipStrength: showDecodedClipStrength,
  videoConditioningStrength,
  bridgeRightVideoConditioningStrength,
  onLocalJobCreated: (job) => {
    onLocalJobCreated(job);
    if (outgoingVideoWindows && job?.id) {
      setVideoWindowsJobId(job.id);
      setResultsView("continuous");
    }
  }
  });

  // SW-7479 (E18): Batch Roulette. One video job per returned prompt with the studio's current
  // settings; each entry's text goes through the same preset-stack fold and Style wrap as the prompt
  // box (`composedStack`, `composedStylePrompt` above), and its own negative phrases join the
  // negative box where the model takes one. An entry the studio would refuse (a style wrap past the
  // backend cap, missing inputs, a blocked tier) stops the batch before anything queues.
  const composeVideoPrompt = (text, negative) => {
    const stack = composePreset({ base: selectedPreset, generalStack, userText: text, userNegative: negative, resolutionOptions });
    const base = stackActive ? stack.prompt : text;
    return {
      prompt: text,
      negativePrompt: negative,
      composedStack: stack,
      stylePromptBase: base,
      composedStylePrompt: styleApplied
        ? composeStyledPrompt({ styleText: activeStyleText, userPrompt: base, directives: appearance.resolved.directives })
        : null,
    };
  };
  // The request has already been built; form readiness must not hide an option refusal.
  const portableFeedback = usePortableFeedback("video", portableDraft, selectedModel);
  const portableRefusal = portableFeedback?.state === "invalid" ? portableFeedback.refusal : null;
  // The option check Generate obeys gates a Batch Roulette run too.
  const promptBatch = usePromptBatchRun({
    controller: backgroundVideoBatch,
    activeProject,
    settledKey: model,
    portable: portableFeedback,
    prepare: ({ prompts }) => {
      // The studio's settings first (inputs, tier, presets), then each entry's own text.
      const settingsRefusal = videoGenerateValidation({ ...videoDraft, prompt: "-", styleActive: false }).find(isBlocking);
      if (settingsRefusal) return { error: settingsRefusal.message };
      const requests = [];
      for (const [index, entry] of prompts.entries()) {
        const negative = supportsNegativePrompt && entry.negativePrompt ? mergeNegativePhrases(negativePrompt, entry.negativePrompt) : negativePrompt;
        const text = composeVideoPrompt(entry.prompt, negative);
        const refusal = videoGenerateValidation({ ...videoDraft, prompt: entry.prompt, composedPrompt: text.composedStylePrompt ?? "" })
          .find(isBlocking);
        if (refusal) return { error: `prompt ${index + 1}: ${refusal.message}` };
        requests.push(buildRequest(text));
      }
      return { requests, renders: requests.length, createJob: createVideoJob, fallbackError: "Could not enqueue video job.", kind: "video" };
    },
  });

  // SW-6059: the engine-resolved preview (blocks, token totals, curve samples, prompt hint) of
  // the EXACT request a submit would send — its keyframes, continuation guide, native references
  // and `advanced` reference sizing included — so the total matches the render. The prompt is
  // left out (it changes nothing the resolver reports), so typing never re-resolves.
  const { prompt: _previewPrompt, negativePrompt: _previewNegative, ...refModPreviewRequest } = portableDraft;
  const refModCompositionPreview = useRefModCompositionPreview({
    token,
    draft:
      showRefMods && outgoingRefModIds.length
        ? { ...refModPreviewRequest, projectId: activeProject?.id }
        : null,
    refMods: refModCatalog.refMods,
    enabled: showRefMods,
  });
  useEffect(() => {
    setRefModPreviewError(refModCompositionPreview.status === "error" ? refModCompositionPreview.error : "");
  }, [refModCompositionPreview.status, refModCompositionPreview.error]);

  const generateDisabled = submitting || !videoValidity.ready || portableFeedbackBlocks(portableFeedback);
  const renderLabel = currentVideoWindows
    ? (outgoingVideoWindows.pauseAfterWindow != null ? "Render window preview" : "Render continuous video")
    : mode === "replace_person" ? "Replace person" : "Render clip";
  const durationSummary = windowPlanning?.plan ? formatVideoWindowDuration(windowPlanning.plan.totalFrames, windowPlanning.plan.fps)
    : ltx25AutoDurationEnabled ? "auto length" : formatSeconds(duration);

  // One-line value summaries on the settings tabs, so the closed panels still say what will run.
  const ordinaryQuantSummary = sourcePrecisionLabel(selectedModel) ??
    (showTierPicker ? tierLabel(quantTier) : null);
  const quantSummary = linkedTake ? (linkedTier ? tierLabel(linkedTier) : null) : ordinaryQuantSummary;
  const resolutionSummary =
    Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0
      ? `${Math.min(width, height)}p`
      : renderResolution;
  const modelTabSummary = [
    selectedModel?.ui?.label ?? selectedModel?.name,
    resolutionSummary,
    durationSummary,
    quantSummary,
  ].filter(Boolean).join(" · ");
  const selectedCharacter = characters.find((character) => character.id === characterId);
  const loraCount = linkedLtx ? (parentAdapters.stack?.length ?? 0) : selectedLoras.length;
  const lorasTabSummary = [
    selectedCharacter?.name ?? "No character",
    linkedLtx && !parentAdapters.stack ? "Source LoRAs" :
      loraCount === 0 ? "No LoRAs" : loraCount === 1 ? "1 LoRA" : `${loraCount} LoRAs`,
  ].join(" · ");
  const refModTokens = refModCompositionPreview.preview?.totalTokens;
  const refModTabSummary = outgoingRefModIds.length
    ? `${outgoingRefModIds.length} selected${refModTokens === undefined ? "" : ` · ${Number(refModTokens).toLocaleString()} tokens`}`
    : outgoingRefModComposition
      ? "Step curve"
      : "None";
  const styleName = styleAxisAvailable ? findStyleById(styleId)?.name : null;
  const styleTabParts = [
    styleName,
    selectedPreset ? selectedPreset.name ?? selectedPreset.id : null,
    generalStack.length ? `+${generalStack.length} general` : null,
  ].filter(Boolean);
  const samplingOverrides = [
    seed !== "" && seed != null ? `seed ${seed}` : null,
    stepsOverride !== "" && stepsOverride != null && !lightningActive && !stepsPinned ? `${stepsOverride} steps` : null,
    supportsGuidance && guidanceOverride !== "" && guidanceOverride != null ? `cfg ${guidanceOverride}` : null,
    sampler && sampler !== "default" ? sampler : null,
    scheduler && scheduler !== "default" ? scheduler : null,
  ].filter(Boolean);
  const samplingTabSummary = [
    samplingOverrides.length ? samplingOverrides.join(" · ") : "Model defaults",
    showLightning ? (lightning ? "Lightning on" : "Lightning off") : null,
    showTurbo && activeTurboVariant ? "Turbo" : null,
    outgoingNag ? "NAG" : null,
  ].filter(Boolean).join(" · ");
  const samplingChanged =
    samplingOverrides.length > 0 ||
    schedulerShiftExplicit ||
    nag.enabled ||
    (supportsNegativePrompt && Boolean(negativePrompt?.trim()));

  const panelValidationIssues = portableRefusal
    ? [...videoValidity.surfaced, issue.error(portableRefusal.field, portableRefusal.detail)]
    : videoValidity.surfaced;
  const panelValidationSummary = summarize(panelValidationIssues);

  const linkedSequencePanel = activeProject?.id && (h3SequenceTipId || videoAssets.some(savedLinkedContinuity)) ? (
    <LinkedSequencePanel
      projectId={activeProject.id}
      token={token}
      assets={assets}
      jobs={jobs}
      selectedTipId={h3SequenceTipId}
      onSelectTip={setH3SequenceTipId}
      featherMs={h3AudioFeatherMs}
      onChangeFeatherMs={setH3AudioFeatherMs}
      onContinue={modelReady ? (asset) => continueClip(asset, true) : null}
      onUseRecipe={modelReady ? sendAssetRecipeToVideo : null}
      onPreview={onPreview}
      onCancel={onCancelJob}
      onOpenQueue={onOpenQueue}
    />
  ) : null;
  const continuousHistory = useLongVideoHistory(activeProject?.id, token, jobs);
  const continuousVideoPanel = activeProject?.id &&
    (currentVideoWindows || continuousHistory.jobs.length || videoWindowsJobId || continuousHistory.error) ? (
    <LongVideoReviewPanel projectId={activeProject.id} jobs={continuousHistory.jobs} assets={assets}
      selectedJobId={videoWindowsJobId} onSelectJob={setVideoWindowsJobId} history={continuousHistory}
      jobAction={jobAction} onPreview={onPreview} onOpenQueue={onOpenQueue} />
  ) : null;
  return (
    <>
    <ModelAvailabilityGate
      ready={modelReady}
      initializing={modelCatalogStatus === "idle" || modelCatalogStatus === "loading"}
      title="Video Studio needs a video model"
      description={(
        <>
          Download a recommended video model to start generating.{" "}
          <HelpLink anchor="video-studio-needs-a-video-model" topic="video-studio">Which model do I need?</HelpLink>
        </>
      )}
      offers={modelOffers}
      downloadJobs={modelDownloadJobs}
      onDownload={createModelDownloadJob}
      onOpenModels={() => setActiveView("Models")}
      onOpenQueue={onOpenQueue}
      onCancelJob={onCancelJob}
    >
    <section className="page-frame video-studio">
      <form className="studio-shell" onSubmit={submit}>
        <WorkPanel className="studio-work-panel video-compose-panel">
          <VideoModePicker
            modeOptions={modeOptions}
            mode={mode}
            setMode={setMode}
            modeTabBlocked={modeTabBlocked}
            modeTabBlockedText={modeTabBlockedText}
            openGuide={openGuide}
            onOpenPresets={onOpenPresets}
          />

          <VideoPromptComposer
            onOpenPromptBuilder={onOpenPromptBuilder}
            setPrompt={setPrompt}
            promptless={promptless}
            prompt={prompt}
            generateDisabled={generateDisabled}
            submitting={submitting}
            renderLabel={renderLabel}
            promptGuide={promptGuide}
            model={model}
            refinePrompt={refinePrompt}
            refineModel={refineModel}
            loopModel={loopUtilityModel(models)}
            createModelDownloadJob={createModelDownloadJob}
            status={(
              <>
                {/* Every reason Generate is dead — mode/preset/LoRA/worker problems — in one chip
                    row, from the same summary that gates the button (sc-10650). Project, prompt
                    and inputs are silent requirements: their empty fields show it. */}
                <ValidationSummary issues={panelValidationIssues} label="Generate errors" />
                {portableFeedbackStatus(portableFeedback) ? <p className="video-status-line" role="status">{portableFeedbackStatus(portableFeedback)}</p> : null}
                <PromptBatchStatus batch={promptBatch} noun="videos" />
                <VedaOutcome
                  label="Recorded recipe attention"
                  raw={launchRequest?.recipe?.rawAdapterSettings}
                />
                {canStartNewGenerationFromReplay ? (
                  <button
                    className="secondary-action video-start-new"
                    onClick={handleStartNewGenerationFromReplay}
                    type="button"
                  >
                    {startNewGenerationLabel}
                  </button>
                ) : null}
              </>
            )}
          />

          <VideoSourcePanel
            mode={mode}
            imageAssets={imageAssets}
            characters={characters}
            importAsset={importAsset}
            setSourceAssetOrigin={setSourceAssetOrigin}
            setSourceAssetId={setSourceAssetId}
            activeProject={activeProject}
            sourceAssetId={sourceAssetId}
            acceptsLastOnly={acceptsLastOnly}
            setLastFrameAssetId={setLastFrameAssetId}
            importedLastOnly={importedLastOnly}
            sourceAssetOrigin={sourceAssetOrigin}
            lastFrameAssetId={lastFrameAssetId}
            fitMode={fitMode}
            setFitMode={setFitMode}
            videoAssets={videoAssets}
            setSourceClipAssetId={setSourceClipAssetId}
            sourceClipAssetId={sourceClipAssetId}
            setBridgeRightClipAssetId={setBridgeRightClipAssetId}
            bridgeRightClipAssetId={bridgeRightClipAssetId}
            setSourceClipAssetIds={setSourceClipAssetIds}
            sourceClipAssetIds={sourceClipAssetIds}
            setReferenceAssetIds={setReferenceAssetIds}
            referenceAssetIds={referenceAssetIds}
            showReferenceClips={showReferenceClips}
            showLtxGuides={showLtxGuides}
            ltxGuideAssetIds={ltxGuideAssetIds}
            setLtxGuideAssetIds={setLtxGuideAssetIds}
            refCaps={refCaps}
            showAudioReferences={showAudioReferences}
            audioAssets={audioAssets}
            setReferenceAudioAssetIds={setReferenceAudioAssetIds}
            referenceAudioAssetIds={referenceAudioAssetIds}
            h3Keyframes={h3Keyframes}
            h3EndFrame={h3Continuing}
            showReferenceImages={takesReferences}
            continuity={
              !currentVideoWindows && (h3Catalog || canUseLtxContinuity || activeContinuity)
                ? {
                    kind: continuityKind,
                    settings: activeContinuity,
                    ltx: activeContinuity ? draftUsesLtx : ltxCatalog,
                    fps: activeContinuity ? draftUsesLtx ? renderFps : undefined : ltxCatalog ? renderFps : undefined,
                    noAudio: (activeContinuity ? draftUsesLtx : ltxCatalog) && ltxNoAudio,
                    setSettings: (settings) => {
                      setContinuityDraft((current) => settings ? {
                        ...(current?.kind === continuityKind ? current : {}),
                        kind: continuityKind,
                        settings,
                        ...(ltxCatalog ? { family: "ltx" } : {}),
                      } : null);
                      if (!settings && continuityKind === "linked") setRecipeTierRequest(null);
                    },
                    frames: (activeContinuity ? draftUsesLtx : ltxCatalog) ? ltxRenderFrames : h3RenderFrames,
                    source: continuedClip,
                    canLink: Boolean(h3Continuing || ltxContinuing),
                    linkedTier,
                    sceneOrigin: assets.find((asset) => asset.id === savedContinuity?.sceneOriginAssetId),
                    ready: !continuitySourceMessage && !h3CompositionMessage,
                    anchorAssets: draftUsesLtx ? ltxAnchorAssets : h3AnchorAssets,
                    effectiveSteps,
                    replacementAsset: assets.find((asset) => asset.id === activeContinuity?.replacesAssetId),
                    onStartNewScene: (h3Continuing || ltxContinuing) && !ltxUnavailableMessage ? () => {
                      setSourceAssetOrigin("none");
                      setSourceAssetId("");
                      setLastFrameAssetId("");
                      setSourceClipAssetId("");
                      setRecipeTierRequest(null);
                      setMode(h3ReferenceEntry ? "reference_to_video" : "text_to_video");
                      setContinuityDraft(ltxCatalog
                        ? { family: "ltx", kind: "capture", settings: ltxInitialCapture(ltxFrameCount(duration, fps)) }
                        : { kind: "capture", settings: { ...MINIMAX_H3_NEW_CAPTURE } });
                    } : null,
                  }
                : null
            }
            h3Continuation={
              h3Continuing && !outgoingH3Continuity
                ? {
                    anchorFrames: h3AnchorFrames,
                    setAnchorFrames: setH3AnchorFrames,
                    trimOverlap: h3TrimOverlap,
                    setTrimOverlap: setH3TrimOverlap,
                    options: MINIMAX_H3_GUIDE_LENGTHS,
                    notice: h3ContinuationNotice,
                  }
                : null
            }
            scail2MultiReferenceEnabled={scail2MultiReferenceEnabled}
            scail2ReferenceOverflow={scail2ReferenceOverflow}
            createPersonDetectionJob={createPersonDetectionJob}
            createPersonTrackJob={createPersonTrackJob}
            createModelDownloadJob={createModelDownloadJob}
            personReadiness={personReadiness}
            detectionResult={detectionResult}
            matchingTracks={matchingTracks}
            personTrackId={personTrackId}
            replacementMode={replacementMode}
            representativeFrame={representativeFrame}
            saveTrackCorrections={saveTrackCorrections}
            selectedDetection={selectedDetection}
            selectedTrack={selectedTrack}
            setPersonTrackId={setPersonTrackId}
            setReplacementMode={setReplacementMode}
            setSelectedDetectionId={setSelectedDetectionId}
            setTrackName={setTrackName}
            trackName={trackName}
            videoModels={videoModels}
            model={model}
            setUserModel={setUserModel}
          />

          {/* The settings strip MUST stay the work panel's last child: it bleeds to the panel's
              edges and rounds its bottom corners. Only the open tab's panel is mounted. */}
          <StudioSettingsTabs
            active={settingsTab}
            onChange={setSettingsTab}
            tabs={[
              {
                id: "model",
                label: "Model & output",
                summary: modelTabSummary,
                attention: Boolean(selectedModel?.updateAvailable || recipeModelNotice),
                attentionLabel: selectedModel?.updateAvailable ? "Model update available" : "Recipe model not installed",
                content: (
                  <VideoModelOutputSettings
                    selectedModel={selectedModel}
                    setUserModel={setUserModel}
                    model={model}
                    modelsForMode={modelsForMode}
                    mode={mode}
                    macVideoModels={macVideoModels}
                    createModelDownloadJob={createModelDownloadJob}
                    recipeModelNotice={recipeModelNotice}
                    setResolution={setResolution}
                    resolution={renderResolution}
                    resolutionOptions={linkedResolution ? [linkedResolution] : resolutionOptions}
                    resolutionLocked={linkedTake}
                    continuousVideoEnabled={Boolean(currentVideoWindows)}
                    continuousVideoSettings={supportsVideoWindows || videoWindowsDraft ? (
                      <LongVideoSettings settings={videoWindowsDraft} eligible={canUseVideoWindows} model={model}
                        onChange={(options) => {
                          setVideoWindowsDraft(options);
                          setVideoWindowsModel(options ? model : null);
                        }}
                        plan={windowPlanning?.plan} steps={windowSteps} />
                    ) : null}
                    setDuration={setDuration}
                    setAutoDuration={setAutoDuration}
                    duration={duration}
                    durationOptions={durationOptions}
                    durationHint={durationHint}
                    fps={renderFps}
                    setFps={setFps}
                    fpsOptions={linkedLtx ? [renderFps] : fpsOptions}
                    fpsLocked={linkedLtx}
                    showAudioToggle={ltxMuteAvailable}
                    noAudio={ltxNoAudio}
                    setNoAudio={setLtxMuted}
                    showTierPicker={showTierPicker && !linkedTake}
                    quantTier={quantTier}
                    handleExecutionTierChange={handleExecutionTierChange}
                    tierPickerItems={tierPickerItems}
                    tierSwitching={tierSwitching}
                    tierHasMemoryRisk={tierHasMemoryRisk}
                    setRequestedGpu={setRequestedGpu}
                    requestedGpu={requestedGpu}
                    gpuOptions={gpuOptions}
                    activeBackend={activeBackend}
                    flashAttn={flashAttn}
                    setFlashAttn={setFlashAttn}
                    lossyAttention={lossyAttention}
                    setLossyAttention={setLossyAttention}
                    lossyAttentionError={lossyAttentionBlockMessage}
                    supportsPromptEnhancement={supportsPromptEnhancement && !ltxWindowsActive}
                    enhancePrompt={enhancePrompt}
                    setEnhancePrompt={setEnhancePrompt}
                    supportsStockPromptEnhancement={supportsStockPromptEnhancement}
                    supportsTextEncoderSelection={supportsTextEncoderSelection && !ltxWindowsActive}
                    setTextEncoderModel={setTextEncoderModel}
                    selectedTextEncoderModel={selectedTextEncoderModel}
                    textEncoderOptions={textEncoderOptions}
                    selectedTextEncoderAvailable={selectedTextEncoderAvailable}
                    defaultTextEncoderId={defaultTextEncoderId}
                    validationSummary={panelValidationSummary}
                  />
                ),
              },
              {
                id: "loras",
                label: "Character & LoRAs",
                summary: lorasTabSummary,
                changed: Boolean(characterId) || userSelectedLoraCount > 0,
                attention: linkedLtx ? Boolean(parentAdapterIssue && !parentAdapters.loading) : loraIncompatibleCount > 0,
                attentionLabel: linkedLtx ? "Source LoRAs need attention" : "Incompatible LoRA selected",
                content: (
                  <VideoCharacterLoraSettings
                    setCharacterId={setCharacterId}
                    characterId={characterId}
                    characters={characters}
                    setCharacterLookId={setCharacterLookId}
                    characterLookId={characterLookId}
                    selectedModel={selectedModel}
                    selectedLoras={selectedLoras}
                    selectedLoraIds={selectedLoraIds}
                    compatibleLoras={compatibleLoras}
                    lockedAdapters={linkedLtx ? { ...parentAdapters, issue: parentAdapterIssue, missing: missingParentAdapters } : null}
                    userSelectedLoraCount={userSelectedLoraCount}
                    toggleLora={toggleLora}
                    effectiveLoraWeight={effectiveLoraWeight}
                    setLoraWeight={setLoraWeight}
                    loraEmptyMessage={loraEmptyMessage}
                    createLoraDownloadJob={createLoraDownloadJob}
                    activeProject={activeProject}
                    createLoraImportJob={createLoraImportJob}
                    models={models}
                    validationSummary={panelValidationSummary}
                  />
                ),
              },
              {
                // Saved RefMods (SW-6056): their own catalog and picker, never the LoRA picker. Gated on
                // the model's declared `limits.maxRefMods`.
                id: "refmods",
                label: "RefMods",
                summary: refModTabSummary,
                changed: outgoingRefModIds.length > 0 || Boolean(outgoingRefModComposition),
                attention: Boolean(refModBlockMessage || refModPreset.notice),
                attentionLabel: "RefMods need attention",
                content: showRefMods ? (
                  <RefModPicker
                    cap={refCaps.refMods}
                    catalog={refModCatalog}
                    composition={refModComposition}
                    notice={refModPreset.notice}
                    onApplyPromptHint={applyRefModPromptHint}
                    onChange={setRefModSelections}
                    onCompositionChange={setRefModComposition}
                    preview={refModCompositionPreview}
                    selections={refModSelections}
                  />
                ) : null,
              },
              {
                id: "style",
                label: "Style & look",
                summary: styleTabParts.length ? styleTabParts.join(" · ") : "None",
                changed: styleTabParts.length > 0 || Boolean(appearance.active),
                content: (
                  <VideoStyleSettings
                    selectedModel={selectedModel}
                    mode={mode}
                    activeProject={activeProject}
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
                    styleApplied={styleApplied}
                    composedStylePrompt={composedStylePrompt}
                    styledNegativePrompt={appearance.active ? supportsNegativePrompt ? composeNegativePrompt(stackActive ? composedStack.negativePrompt : negativePrompt, appearance.resolved.negative) : "" : undefined}
                    generalStack={generalStack}
                    composedStack={composedStack}
                    stackAddsNegative={supportsNegativePrompt && stackAddsNegative}
                    stackAddsCount={stackAddsCount}
                    validationSummary={panelValidationSummary}
                  />
                ),
              },
              {
                id: "sampling",
                label: "Sampling",
                summary: samplingTabSummary,
                changed: samplingChanged,
                content: (
                  <VideoSamplingSettings
                    showTurbo={showTurbo}
                    veda={veda}
                    setVeda={setVeda}
                    vedaSteps={vedaSteps}
                    showLightning={showLightning}
                    lightning={lightning}
                    setLightning={setLightning}
                    turboVariants={turboVariants}
                    selectTurboVariant={selectTurboVariant}
                    activeTurboVariant={activeTurboVariant}
                    selectedModel={selectedModel}
                    model={model}
                    setTransformerVariant={setTransformerVariant}
                    transformerVariant={transformerVariant}
                    ltx25Dev={ltx25Dev}
                    setVaeDecoder={setVaeDecoder}
                    vaeDecoder={vaeDecoder}
                    autoDuration={autoDuration}
                    setAutoDuration={setAutoDuration}
                    setAutoDurationMinSeconds={setAutoDurationMinSeconds}
                    setAutoDurationMaxSeconds={setAutoDurationMaxSeconds}
                    autoDurationMinSeconds={autoDurationMinSeconds}
                    autoDurationMaxSeconds={autoDurationMaxSeconds}
                    setTemporalUpsampleRounds={setTemporalUpsampleRounds}
                    temporalUpsampleRounds={temporalUpsampleRounds}
                    showClipStrength={showDecodedClipStrength}
                    mode={mode}
                    setVideoConditioningStrength={setVideoConditioningStrength}
                    videoConditioningStrength={videoConditioningStrength}
                    setBridgeRightVideoConditioningStrength={setBridgeRightVideoConditioningStrength}
                    bridgeRightVideoConditioningStrength={bridgeRightVideoConditioningStrength}
                    seed={seed}
                    setSeed={setSeed}
                    sampler={sampler}
                    scheduler={scheduler}
                    samplerOptions={fixedLtxSampler ? ["euler"] : samplerOptions}
                    schedulerOptions={ltxWindowsActive ? ["default"] : schedulerOptions}
                    setSampler={setSampler}
                    setScheduler={setScheduler}
                    setSchedulerShift={setSchedulerShift}
                    schedulerShift={schedulerShift}
                    stepsChoice={stepsChoice}
                    lightningActive={lightningActive}
                    stepsOffMenu={stepsOffMenu}
                    stepsOverride={stepsOverride}
                    stepsPinned={stepsPinned}
                    setStepsOverride={setStepsOverride}
                    minSteps={minSteps}
                    stepsPinnedValue={stepsPinnedValue}
                    supportsGuidance={supportsGuidance}
                    setGuidanceOverride={setGuidanceOverride}
                    guidanceOverride={guidanceOverride}
                    supportsNegativePrompt={supportsNegativePrompt}
                    setNegativePrompt={setNegativePrompt}
                    negativePrompt={negativePrompt}
                    stepCache={stepCache}
                    hideStepCache={ltxWindowsActive}
                    setStepCache={setStepCache}
                    stepCacheError={stepCacheBlockMessage}
                    showNag={Boolean(nagCapability || nagBlockedVariant) || nag.enabled}
                    nag={nag}
                    setNag={setNag}
                    nagCapability={nagCapability}
                    nagUnavailableReason={nagVariantUnavailableReason(nagBlockedVariant)}
                    validationSummary={panelValidationSummary}
                  />
                ),
              },
            ]}
          />
        </WorkPanel>

        <VideoResultsArea
          selectedView={resultsView}
          onSelectView={setResultsView}
          linked={linkedSequencePanel}
          continuous={continuousVideoPanel}
          summary={`${durationSummary} · ${renderResolution.replace("x", " × ")} · ${renderFps} fps`}
          batch={(
            <VideoReviewPanel
              onContinueClip={continueClip}
              onReviewSequence={(asset) => {
                setH3SequenceTipId(asset.id);
                setResultsView("linked");
              }}
              localJobs={localJobs}
              assets={assets}
              onPreview={onPreview}
              onCancelJob={onCancelJob}
              onOpenQueue={onOpenQueue}
              latestAssets={latestAssets}
              deleteAsset={deleteAsset}
              purgeAsset={purgeAsset}
              updateAssetStatus={updateAssetStatus}
              comparisonAsset={comparisonAsset}
              comparisonSource={comparisonSource}
              comparisonMode={comparisonMode}
              setComparisonMode={setComparisonMode}
              abSide={abSide}
              setAbSide={setAbSide}
            />
          )}
          upscale={(
            /* Video upscale (super-resolve an existing clip) — it operates on a selected existing
               asset, independent of the current generation payload, and every control in it is a
               type="button" so it never submits the compose form it sits inside. */
            <VideoUpscalePanel
              characters={characters}
              createVideoUpscaleJob={createVideoUpscaleJob}
              importAsset={importAsset}
              macCapabilities={macCapabilities}
              onSubmitted={(job) => {
                onLocalJobCreated(job);
                onOpenQueue();
              }}
              selectedAsset={selectedAsset}
              projectId={activeProject?.id}
              videoAssets={videoAssets}
            />
          )}
        />
      </form>
      <StudioPromptGuide open={guideOpen} guide={promptGuide} modelName={selectedModel?.name} onClose={closeGuide} />
    </section>
    </ModelAvailabilityGate>
    {!modelReady && (linkedSequencePanel || continuousVideoPanel) ? (
      <section className="page-frame video-studio">{linkedSequencePanel}{continuousVideoPanel}</section>
    ) : null}
    </>
  );
}
