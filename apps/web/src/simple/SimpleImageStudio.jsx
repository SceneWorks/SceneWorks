import { SourcePrecisionField } from "../components/generationStudio.jsx";
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Icon } from "../components/Icons.jsx";
import { mossAdvancedDefaults } from "../mossImageAdvanced.js";
import { composeStyledPrompt } from "../styleComposer.js";
import { styleTextForId } from "../data/styleCatalog.js";
import { mossAdvancedIssue } from "../mossImageAdvancedValidation.js";
import { isMossEdit, mossEditDefaults, mossEditWireOptions, mossEditReferenceIds, mossEditControlsError } from "../mossImage.js";
import { mossComponentState } from "../mossImageComponents.js";
import { MossImageEditControls } from "../components/MossImageEditControls.jsx";
import { isIdeogram46, ideogram46Defaults } from "../ideogram46.js";
import { Ideogram46Controls } from "../components/lazyIdeogram46Controls.js";
import { MossReferencePicker } from "../components/MossReferencePicker.jsx";
import { assetCanRenderAsImage } from "../components/assetMedia.jsx";
import { EditPromptTemplates } from "../components/EditPromptTemplates.jsx";
import { useAppContext } from "../context/AppContext.js";
import { PromptBuilderButton } from "../screens/promptBuilder/PromptBuilderButton.jsx";
import { applyBuiltPrompt, mergeNegativePhrases } from "../screens/promptBuilder/returnPrompt.js";
import {
  promptBuilderSupportsModel,
  usePromptBuilderLaunch,
  usePromptBuilderReturn,
  usePromptBuilderStudioLaunch,
} from "../screens/promptBuilder/usePromptBuilderLaunch.js";
import { usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { isPromptBatchResult, portableBatchRefusal, promptBatchLaunch, usePromptBatchRun } from "../hooks/usePromptBatchRun.js";
import { PromptBatchStatus } from "../components/PromptBatchStatus.jsx";
import { portableFeedbackBlocks, portableFeedbackStatus } from "../portableFeedbackState.js";
import { imageModelServesMode, servedBackend } from "../modelEligibility.js";
import { findModelEditLora, loraIsInstalled } from "../presetUtils.js";
import { fitsResolutionOptions } from "../resolutionMemory.js";
import { parseResolution, pickClosestResolution } from "../resolutionMatch.js";
import { useHostMemory } from "../hooks/useHostMemory.js";
import { hostMemoryGbForBackend } from "../hostMemory.js";
import { resultGridColumns } from "./breakpoint.js";
import { describeResolution, resolutionSummary } from "./aspect.js";
import { preferredResolution } from "../studioDefaults.js";
import {
  buildSimpleImageRequest,
  referenceStrengthFor,
  resolveSimpleTier,
  simpleNativeControls,
  simpleRewriteReferenceIds,
  simpleRewriteResolutionTarget,
} from "./simpleJobs.js";
import { useSimpleRefine } from "./useSimpleRefine.js";
// sc-24113 — Qwen-Image 2.1's controls in the Simple shell. Simple exposes the model, so it gets
// the same transparency toggle and the same rewrite affordance; what it does NOT get is a second,
// simplified version of either, which is why both reuse the advanced modules verbatim.
import { showTransparencyToggle, transparencyPromptSuggestion } from "../qwenAlpha.js";
import { maxReferencesForModel, referencePromptToken } from "../imageReferenceLimits.js";
import { usePromptTokenInsertion } from "../hooks/usePromptTokenInsertion.js";
import { nativeTierEligibility } from "../quantTier.js";
import { OrderedReferenceList } from "../components/OrderedReferenceList.jsx";
import {
  dimensionConstraintMessage,
  evaluateModelDimensions,
  modelDimensionConstraints,
} from "../resolutionOverride.js";
import { minStepsForModel } from "../modelLimits.js";
import {
  fixedStepsForModel,
  maxStepsForModel,
  nativeResolutionHint,
  negativePromptInertAtGuidance,
  patchGridHint,
  promptTokenLimitHint,
} from "../samplerOptions.js";
import { QwenRewritePromptControl } from "../components/QwenRewritePromptControl.jsx";
import {
  h3ImageExpanderAppliesTo,
  qwenRewriterAppliesTo,
  QWEN_REWRITE_I2I_MODEL_ID,
  QWEN_REWRITE_T2I_MODEL_ID,
} from "../constants.js";
import { H3_IMAGE_EXPAND_COPY, h3ImageProposedResolution, useH3Expander } from "../minimaxH3ImageExpand.js";
import { H3ExpanderModelPicker } from "../components/H3ExpanderModelPicker.jsx";
import { useSimpleUi } from "./SimpleUiContext.js";
import { useStudioState } from "./useStudioState.js";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { simpleImageHelp } from "./simpleImageStudio.help.js";
import { useSimpleLoras } from "./useSimpleLoras.js";
import { ModelAttribution } from "../components/ModelAttribution.jsx";
import { SimpleLoraField, promptWithKeyword } from "./SimpleLoraField.jsx";
import { SimpleLoraSheet } from "./SimpleLoraSheet.jsx";
import {
  Chips,
  ModelDescription,
  RefinePanel,
  ReferenceTile,
  SheetSelect,
  StudioResults,
  StudioRunStatus,
  StyleStrip,
  jobIsRunning,
  newestLocalJob,
} from "./studioParts.jsx";
import { GeneratedOptionPanel } from "../optionPanels/GeneratedOptionPanel.jsx";
import { GeneratedOptionDisclosure } from "../optionPanels/GeneratedOptionControl.jsx";
import { SIMPLE_IMAGE_OPTION_REGISTRY } from "../optionPanels/simpleSchema.js";
import { buildOptionContext } from "../optionPanels/predicates.js";
import {
  createMossImageEditRenderer,
  createStructuredRendererRegistry,
} from "../optionPanels/structuredRenderers.jsx";
import { issue, summarize } from "../validation/issues.js";

// The open sheet's help report (SW-7505), as on Simple Video: a sheet mounts it while open, so the
// report lasts exactly as long as the sheet.
function SheetHelpReport({ sheet }) {
  useHelpSubView(simpleImageHelp, { sheet });
  return null;
}

// The settings row's two sheets: Size & aspect carries a title, the model picker does not.
function ImageSheetSelect(props) {
  return <SheetSelect {...props} report={<SheetHelpReport sheet={props.title === "Size & aspect" ? "size" : "model"} />} />;
}

const SIMPLE_IMAGE_COMPONENTS = Object.freeze({ Chips, SheetSelect: ImageSheetSelect });
const SIMPLE_IMAGE_CUSTOM_RENDERERS = createStructuredRendererRegistry({
  mossImageEdit: createMossImageEditRenderer(MossImageEditControls),
});

// Simple Image Studio (design handoff): mode tabs → prompt → tool tiles → settings bar →
// style strip → Generate → results. Every control is backed by the real catalog and the
// real job queue; the reduced surface is which knobs are SHOWN, not what gets submitted
// (see simpleJobs.js — the payload goes through the same builder the full studio uses).

// The fallback variation ladder, for a model that publishes no `limits.count` (sc-24113 made the
// declared ladder win; before that this hardcoded list was the whole story and a model asking for
// 8 could not be given 8).
const DEFAULT_VARIATION_OPTIONS = [1, 2, 4, 6];
const asChipOptions = (values) => values.map((n) => ({ value: n, label: String(n) }));
const DEFAULT_RESOLUTIONS = ["1024x1024", "1344x768", "768x1344", "896x1152", "1152x896", "1216x832"];
const TIER_SCREEN = "image";

// SW-7479: why a Batch Roulette list does not run in MOSS edit, which runs its own ordered prompt list.
const MOSS_EDIT_BATCH = "MOSS edit runs its own prompt list.";

export function SimpleImageStudio() {
  const {
    imageModels = [],
    // The whole catalog (sc-25908): the Qwen rewriters are `type: "utility"` entries, which
    // `imageModels` (generation pickers only) never contains.
    models: catalogModels = [],
    macCapabilities,
    createImageJob,
    rememberLocalGenerationJob,
    imageLocalJobs = [],
    assets = [],
    assetCatalogComplete = true,
    recentImageAssets = [],
    visibleWorkers = [],
    loras = [],
    jobs = [],
    createLoraDownloadJob,
    qwenRewritePrompt,
    h3ImageExpandPrompt,
    downloadConditionalComponents,
    activeProject,
    backgroundSimpleImageBatch,
    characters = [],
    importAsset,
    token,
    openPromptBuilder,
    releasePromptBuilder,
    studioLaunch,
  } = useAppContext();
  const { breakpoint, openSheet, closeSheet, openGuide, toast, referenceRequest, clearReferenceRequest } =
    useSimpleUi();
  const hostMemory = useHostMemory();
  const memoryBackend = servedBackend(macCapabilities);
  const unifiedMemoryGb = hostMemoryGbForBackend(hostMemory, memoryBackend);
  const refine = useSimpleRefine("image");

  // Sticky across navigation (this studio unmounts when you leave it) — everything the user
  // set stays set. `submitting` stays local: it belongs to an in-flight submit, not to the
  // form, and a studio that remounted mid-request must not come back looking busy.
  const [mode, setMode] = useStudioState("image", "mode", "text_to_image");
  const [ideogram46, setIdeogram46] = useStudioState("image", "ideogram46", ideogram46Defaults);
  const [prompt, setPrompt] = useStudioState("image", "prompt", "");
  // SW-7101: "Insert <Picture N>" lands at the prompt's caret, not always at the end.
  const promptTokenInsertion = usePromptTokenInsertion(prompt, setPrompt);
  const [model, setModel] = useStudioState("image", "model", "");
  const [resolution, setResolution] = useStudioState("image", "resolution", "");
  const [variations, setVariations] = useStudioState("image", "variations", 1);
  const [styleId, setStyleId] = useStudioState("image", "styleId", null);
  const [referenceAssetId, setReferenceAssetId] = useStudioState("image", "referenceAssetId", null);
  const [refineOpen, setRefineOpen] = useStudioState("image", "refineOpen", false);
  // Transparency (sc-24113): sticky like every other Simple control, and only RENDERED for a model
  // that advertises four-channel decode — so a value carried over from Qwen 2.1 is inert elsewhere
  // (the payload builder re-checks the capability against the selected model).
  const [transparentBackground, setTransparentBackground] = useStudioState(
    "image",
    "transparentBackground",
    false,
  );
  const [qwenRewriteOpen, setQwenRewriteOpen] = useStudioState("image", "qwenRewriteOpen", false);
  const [h3ExpandOpen, setH3ExpandOpen] = useStudioState("image", "h3ExpandOpen", false);
  // sc-24113 — the controls Simple did not expose. Every one is STICKY like the rest of this shell
  // and lives behind a disclosure that is COLLAPSED by default, so the reduced surface stays
  // reduced for someone who never opens it.
  const [advancedOpen, setAdvancedOpen] = useStudioState("image", "advancedOpen", false);
  const [steps, setSteps] = useStudioState("image", "steps", "");
  const [seed, setSeed] = useStudioState("image", "seed", "");
  const [negativePrompt, setNegativePrompt] = useStudioState("image", "negativePrompt", "");
  const [guidance, setGuidance] = useStudioState("image", "guidance", "");
  const [widthOverride, setWidthOverride] = useStudioState("image", "widthOverride", "");
  const [heightOverride, setHeightOverride] = useStudioState("image", "heightOverride", "");
  const [extraReferenceIds, setExtraReferenceIds] = useStudioState("image", "extraReferenceIds", []);
  const [mossImageEdit, setMossImageEdit] = useStudioState("image", "mossImageEdit", mossEditDefaults());
  const [mossShift, setMossShift] = useStudioState("image", "mossEditShift", 5);
  const [mossContext, setMossContext] = useStudioState("image", "mossEditContext", 4096);
  const [mossTrainingShift, setMossTrainingShift] = useStudioState("image", "mossTrainingShift", 1);
  const [mossImageAdvanced, setMossImageAdvanced] = useStudioState("image", "mossImageAdvanced", mossAdvancedDefaults());
  const [mossPromptBatch, setMossPromptBatch] = useStudioState("image", "mossPromptBatch", []);
  const mossEdit = isMossEdit(imageModels.find((entry) => entry.id === model) ?? model, mode);
  const [submitting, setSubmitting] = useState(false);

  // Models that serve the active tab, under the same capability + Mac-gating predicate
  // the advanced studio uses — never a hardcoded list.
  const models = useMemo(
    () => imageModels.filter((entry) => imageModelServesMode(entry, mode, macCapabilities)),
    [imageModels, mode, macCapabilities],
  );
  const selectedModel = useMemo(
    () => models.find((entry) => entry.id === model) ?? null,
    [models, model],
  );
  const tier = useMemo(
    () =>
      resolveSimpleTier(selectedModel, TIER_SCREEN, {
        ...nativeTierEligibility(selectedModel, visibleWorkers),
        unifiedMemoryGb,
        backend: memoryBackend,
      }),
    [selectedModel, visibleWorkers, unifiedMemoryGb, memoryBackend],
  );

  // Keep the selection valid as the tab (and therefore the eligible set) changes.
  useEffect(() => {
    if (!models.length) {
      return;
    }
    if (!models.some((entry) => entry.id === model)) {
      setModel(models[0].id);
    }
  }, [models, model, setModel]);

  // SW-7473: the full-window Prompt Builder writes into this prompt box (Replace or Append). The
  // studio stays mounted underneath; unmounting it closes the builder it opened.
  const launchPromptBuilder = usePromptBuilderLaunch({ openPromptBuilder, releasePromptBuilder });
  // SW-7474: negative phrases are added to the negative box (sent only where the model takes one) in
  // Replace and Append alike; Replace replaces the positive prompt only. SW-7479: a Batch Roulette
  // list runs as a batch (`promptBatch`, below); this studio has no prompt-batch list, so Generate
  // saves none.
  const applyPromptBuilderResult = (result) => {
    if (isPromptBatchResult(result)) return promptBatch.queue(result);
    const { prompt: built, negative, format, mode: returnMode } = result;
    setPrompt((current) => applyBuiltPrompt(current, built, returnMode, format));
    if (negative) setNegativePrompt((current) => mergeNegativePhrases(current, negative));
  };
  const onPromptBuilderReturn = usePromptBuilderReturn(applyPromptBuilderResult);
  const onOpenPromptBuilder = launchPromptBuilder && promptBuilderSupportsModel(selectedModel)
    ? () => launchPromptBuilder({
      studio: "image",
      studioLabel: "Image Studio",
      model: selectedModel,
      onReturn: onPromptBuilderReturn,
      // MOSS edit runs its own ordered prompt list, so Generate is off there with that reason.
      ...promptBatchLaunch(mossEdit ? MOSS_EDIT_BATCH : portableBatchRefusal(portableFeedback)),
    })
    : null;
  // The main-navigation entry's return, with the model picked alongside this studio.
  usePromptBuilderStudioLaunch(studioLaunch, "image", ({ model: launchModel, result }) => {
    if (launchModel) setModel(launchModel);
    applyPromptBuilderResult(result);
  });

  const resolutions = useMemo(() => {
    const declared = selectedModel?.limits?.resolutions?.length
      ? selectedModel.limits.resolutions
      : DEFAULT_RESOLUTIONS;
    const gated = fitsResolutionOptions(selectedModel, declared, unifiedMemoryGb, {
      backend: memoryBackend,
      tier: tier.quantTier,
    });
    return mossEdit ? [...new Set(["512x512", ...(gated.length ? gated : declared)])] : gated.length ? gated : declared;
  }, [selectedModel, unifiedMemoryGb, memoryBackend, tier.quantTier, mossEdit]);
  const mossModeSnapshot = useRef({ active: mossEdit, ordinary: null });
  useEffect(() => {
    const snapshot = mossModeSnapshot.current;
    if (snapshot.active === mossEdit) return;
    snapshot.active = mossEdit;
    if (mossEdit) {
      snapshot.ordinary = { resolution, steps, guidance, widthOverride, heightOverride };
      setResolution("512x512"); setSteps(30); setGuidance(4); setWidthOverride(""); setHeightOverride("");
      setMossShift(5); setMossImageEdit(mossEditDefaults());
    } else if (snapshot.ordinary) {
      const previous = snapshot.ordinary;
      setResolution(previous.resolution); setSteps(previous.steps); setGuidance(previous.guidance);
      setWidthOverride(previous.widthOverride); setHeightOverride(previous.heightOverride); snapshot.ordinary = null;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mossEdit]);

  // Seed from the model's DECLARED default, not `limits.resolutions[0]` — for 16 shipped
  // image models those differ (z_image declares 1024², its list leads with 768²), so [0]
  // would silently start a Simple run at a lower resolution than the same model in the full
  // workspace.
  useEffect(() => {
    // Guard on a RESOLVED model (mirrors ImageStudio's sc-11962 guard). Before the catalog
    // lands, `resolutions` is the generic fallback list — seeding from it seeds 1024², and
    // because almost every model also allows 1024² the value then STICKS and the model's own
    // declared default is never applied. The guard is what makes the seed above actually bite.
    if (!selectedModel) {
      return;
    }
    if (resolutions.length && !resolutions.includes(resolution)) {
      const dims = parseResolution(resolution);
      setResolution(
        mossEdit
          ? "512x512"
          : (dims && pickClosestResolution(dims.width, dims.height, resolutions))
            || preferredResolution(selectedModel, resolutions),
      );
    }
  }, [resolutions, resolution, selectedModel, setResolution, mossEdit]);

  // Resolved against the FULL catalog, not just the picker's recent-20 list: a reference
  // routed in from the Assets preview ("Use as reference") can be any library asset.
  const referenceAsset = useMemo(
    () => assets.find((asset) => asset.id === referenceAssetId) ?? null,
    [assets, referenceAssetId],
  );

  // A RESTORED reference can name an asset the user has since deleted — the id outlives the
  // library now that the studio's settings are durable. Drop it once, when the catalog has
  // actually loaded: `assets` is empty both before the fetch lands and when the library is
  // genuinely empty, and pruning during that window would strip a perfectly good reference
  // (the sc-11962 guard, in the shape VideoStudio's `restoredAssetsValidatedRef` uses).
  // Without this the tile reads "attach an image" while `needsSource` still sees an id, so
  // edit mode stays submittable and sends a dangling reference the job then fails on.
  const restoredReferenceValidated = useRef(false);
  useEffect(() => {
    // ...and on the WHOLE catalog: a Library slice still being widened would drop a restored
    // Character Studio reference as missing.
    if (mossEdit || restoredReferenceValidated.current || !assets.length || !assetCatalogComplete) {
      return;
    }
    restoredReferenceValidated.current = true;
    setReferenceAssetId((current) =>
      current && !assets.some((asset) => asset.id === current) ? null : current,
    );
  }, [assetCatalogComplete, assets, setReferenceAssetId, mossEdit]);

  // "Use as reference" from an asset preview lands here. Keyed on the request token so a
  // repeat pick of the SAME asset still re-arms after the user cleared it.
  useEffect(() => {
    if (!referenceRequest) {
      return;
    }
    setReferenceAssetId(referenceRequest.id);
    clearReferenceRequest();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [referenceRequest?.token]);

  // Reference-guided generation on the TEXT tab is a per-model capability (`ui.img2img`):
  // Z-Image, Krea 2, SD3.5, SANA, and Ideogram 4 declare it, most models don't. On a
  // model without it the tile stays visible (the design's 2-up tile grid) but disabled and
  // says why, rather than accepting a reference the payload would then drop.
  const supportsImg2img = Boolean(selectedModel?.ui?.img2img);

  // The model's OWN variation ladder (sc-24113). `limits.count` was inert here — Simple offered a
  // hardcoded [1,2,4,6] to every model, so Qwen-Image 2.1, whose engine takes 8, could not be given
  // 8 and every model was offered a 6 that nothing declares. Absent ⇒ the historical ladder, so no
  // other model moves.
  // sc-24114: only for a model with the native-envelope surface (`simpleNativeControls`) — every
  // other model keeps the historical ladder, since `limits.count` was never read here before.
  const nativeControls = simpleNativeControls(selectedModel);
  const variationOptions = useMemo(() => {
    if (!simpleNativeControls(selectedModel)) return asChipOptions(DEFAULT_VARIATION_OPTIONS);
    const declared = selectedModel?.limits?.count;
    const usable = Array.isArray(declared)
      ? declared.filter((value) => Number.isInteger(value) && value > 0)
      : [];
    return asChipOptions(usable.length ? usable : DEFAULT_VARIATION_OPTIONS);
  }, [selectedModel]);
  // Keep the selection legal as the ladder changes with the model, the same shape the resolution
  // seed above uses: an out-of-ladder value would render no chip as active.
  useEffect(() => {
    if (!variationOptions.some((option) => option.value === variations)) {
      setVariations(variationOptions[0].value);
    }
  }, [variationOptions, variations, setVariations]);

  // sc-24113 — Simple's ordered reference list. Simple held ONE `referenceAssetId`, which cannot
  // express the 1-10 ordered list 2.1 takes, so a model whose whole edit surface is that list was
  // reduced to a single image in this shell. The plural list is kept ALONGSIDE the existing single
  // tile rather than replacing it: every other edit model in Simple takes one source image, and the
  // tile is how the design surfaces it.
  const dev = isIdeogram46(selectedModel);
  const maxSimpleReferences = dev ? Infinity : maxReferencesForModel(selectedModel, 1);
  const supportsOrderedReferences = maxSimpleReferences > 1 && Boolean(selectedModel?.ui?.multiReference);
  // Drop extras when the model cannot use them, so the rail never shows what will not be sent.
  useEffect(() => {
    if (!supportsOrderedReferences && extraReferenceIds.length) {
      setExtraReferenceIds([]);
      return;
    }
    if (extraReferenceIds.length > maxSimpleReferences - 1) {
      setExtraReferenceIds((current) => current.slice(0, maxSimpleReferences - 1));
    }
  }, [supportsOrderedReferences, maxSimpleReferences, extraReferenceIds.length, setExtraReferenceIds]);

  // sc-24113 — the sc-15299 generation axes, read the same way the full studio reads them: an
  // ABSENT `image` block means BOTH are supported, so a model that declares nothing keeps both
  // controls. Simple hid them from every model; that was a surface decision, not a capability one.
  const supportsGuidance = selectedModel?.image?.supportsGuidance !== false;
  const supportsNegativePrompt = selectedModel?.image?.supportsNegativePrompt !== false;
  // sc-25679: the negative prompt is the CFG unconditional for a model declaring
  // `image.negativePromptRequiresGuidance` (Iris-3B), whose engine refuses one at guidance 1.0.
  const negativePromptCfgOff = negativePromptInertAtGuidance(selectedModel, guidance);

  // The model's own free-size envelope, shared with the full studio so the two shells cannot
  // disagree about what is legal. For a model that declares nothing this is the blanket
  // 256-4096 with no stride, exactly as before.
  const dimensionConstraints = modelDimensionConstraints(selectedModel);
  // A sticky free size typed on a native-surface model must not ride onto a model without the fold.
  const dimensionEval = evaluateModelDimensions({
    model: selectedModel,
    resolution,
    widthOverride: nativeControls ? widthOverride : "",
    heightOverride: nativeControls ? heightOverride : "",
  });
  const dimensionAdvice = dimensionConstraintMessage(dimensionEval);
  const patchGridNotice = patchGridHint(selectedModel, dimensionEval.width, dimensionEval.height);
  // sc-24215: the same native-size and prompt-token statements Image Studio shows.
  const nativeResolutionNotice = nativeResolutionHint(selectedModel);
  const promptTokenNotice = promptTokenLimitHint(selectedModel, mode);

  // The ORDERED list the render conditions on: the armed reference first (it is the one the tile
  // shows), then the extras in the order the user arranged them.
  const usesReferenceSlots = mossEdit || (dev && mode === "edit_image");
  const orderedReferenceIds = useMemo(() => {
    const hasFirstSlot = usesReferenceSlots ? referenceAssetId != null : Boolean(referenceAssetId);
    return hasFirstSlot ? [referenceAssetId, ...extraReferenceIds] : [...extraReferenceIds];
  }, [referenceAssetId, extraReferenceIds, usesReferenceSlots]);
  // The tile owns the first slot, so a reorder or removal writes back through BOTH pieces of state
  // rather than letting them drift apart.
  const writeOrderedReferences = (next) => {
    const [first, ...rest] = next;
    setReferenceAssetId(first ?? null);
    setExtraReferenceIds(rest);
  };

  // sc-24113 — which Qwen rewriter this request selects, and whether it is installed. Selected by
  // the REQUEST (a reference attached means the editing half) and never by a picker, exactly as in
  // the advanced studio. sc-24114: the rewriter reads the SAME ordered list the render conditions
  // on (up to the model's cap), so its `<imageN>` numbering names the pictures actually sent.
  const qwenRewriteReferenceIds = useMemo(
    () =>
      simpleRewriteReferenceIds({
        supportsOrderedReferences,
        orderedReferenceIds,
        referenceAssetId,
        mode,
        model,
        selectedModel,
        supportsImg2img,
      }),
    [supportsOrderedReferences, orderedReferenceIds, referenceAssetId, mode, model, selectedModel, supportsImg2img],
  );
  const qwenRewriteModel = useMemo(() => {
    if (!qwenRewriterAppliesTo(selectedModel)) return null;
    const id = qwenRewriteReferenceIds.length
      ? QWEN_REWRITE_I2I_MODEL_ID
      : QWEN_REWRITE_T2I_MODEL_ID;
    return catalogModels.find((entry) => entry.id === id) ?? null;
  }, [catalogModels, selectedModel, qwenRewriteReferenceIds.length]);
  const qwenRewriteAvailable =
    Boolean(qwenRewriteModel) &&
    qwenRewriteModel.installState !== "missing" &&
    typeof qwenRewritePrompt === "function";
  // SW-7102 — MiniMax-H3-Image's optional prompt expander, under the same gates as the Qwen
  // rewriter: installed or absent, user-started, reviewed before it replaces the prompt.
  // SW-7208: it runs the saved model of the two, MiniMax-H3-Image-PE or the abliterated describer.
  const h3Expander = useH3Expander({
    models: catalogModels,
    applies: h3ImageExpanderAppliesTo(selectedModel),
    expandPrompt: h3ImageExpandPrompt,
    downloadConditionalComponents,
  });
  const h3ExpandModel = h3Expander.model;
  const h3ExpandAvailable = h3Expander.available;
  // Help sub-view (SW-7499): the open prompt helper, then the Text or Edit tab.
  useHelpSubView(simpleImageHelp, {
    tool: refineOpen ? "refine"
      : qwenRewriteAvailable && qwenRewriteOpen ? "qwenRewrite"
        : h3ExpandAvailable && h3ExpandOpen ? "h3Expand"
          : null,
    mode,
  });
  // Accept a rewriter's or expander's offered size. sc-24114: never silently ignored — a preset the
  // chips offer is selected, anything else lands as the free size in the (opened) Advanced fold,
  // like the classic studio.
  const applySuggestedResolution = (value) => {
    const target = simpleRewriteResolutionTarget(value, { resolutions, nativeControls });
    if (!target) return;
    if (target.resolution) {
      setResolution(target.resolution);
      setWidthOverride("");
      setHeightOverride("");
      return;
    }
    setWidthOverride(target.widthOverride);
    setHeightOverride(target.heightOverride);
    setAdvancedOpen(true);
  };
  const referenceUsable = mode === "edit_image" || supportsImg2img;

  // Krea-style managed image-edit LoRA (epic 10871, sc-11069): Krea 2's edit lane requires an
  // `image_edit`-role LoRA and fails the job without one. Like the advanced studio we MANAGE it
  // rather than exposing a picker — auto-applied when installed, surfaced as a one-click download
  // when not. Null for edit models that need none (Qwen-Image-Edit, FLUX.2), so this is inert
  // for them.
  const editLora = useMemo(
    () => (mode === "edit_image" ? findModelEditLora(loras, selectedModel) : null),
    [mode, loras, selectedModel],
  );
  const editLoraInstalled = loraIsInstalled(editLora);
  const editLoraMissing = Boolean(editLora) && !editLoraInstalled;
  const [editLoraRequested, setEditLoraRequested] = useState(false);
  useEffect(() => {
    if (!editLoraMissing) {
      setEditLoraRequested(false);
    }
  }, [editLoraMissing]);

  // User-picked LoRAs (epic 15404). The managed edit LoRA is excluded from the picker — it is
  // applied automatically above, so offering it here would let the user double-add or toggle
  // off a LoRA the edit lane requires (the advanced studio hides it from its picker too).
  const lora = useSimpleLoras({
    loras,
    selectedModel,
    jobs,
    excludeLoraId: editLoraInstalled ? (editLora?.id ?? null) : null,
    scope: "image",
  });
  const openLoraPicker = () =>
    openSheet({
      title: "Add LoRA",
      report: <SheetHelpReport sheet="lora" />,
      body: (
        <SimpleLoraSheet
          atLimit={lora.atLimit}
          excludeIds={[...lora.selectedLoraIds, ...(editLoraInstalled && editLora ? [editLora.id] : [])]}
          onAdd={(picked) => {
            lora.addLora(picked);
            closeSheet();
          }}
          onImportQueued={lora.noteImportJob}
          selectedModel={lora.loraModel}
        />
      ),
    });

  const latestJob = newestLocalJob(imageLocalJobs);
  const mossComponents = mossEdit ? mossComponentState(selectedModel, null, mode) : { ready: true };
  let mossEditError = "";
  if (mossEdit) {
    try {
      mossEditWireOptions(mossImageEdit); mossEditReferenceIds({ referenceAssetIds: orderedReferenceIds });
      mossEditError = mossEditControlsError({ steps, guidanceScale: guidance, schedulerShift: mossShift, max_sequence_length: mossContext, training_shift: mossTrainingShift });
      mossEditError ||= mossAdvancedIssue(mossImageAdvanced, { assets, prompt, effectivePrompt: composeStyledPrompt({ userPrompt: prompt, styleText: styleTextForId(styleId) }), prompts: mossPromptBatch, negativePrompt, count: variations, width: Number(widthOverride || resolution.split("x")[0]), height: Number(heightOverride || resolution.split("x")[1]), context: mossContext });
      if (orderedReferenceIds.some((id) => !assets.some((asset) => asset.id === id && (assetCanRenderAsImage(asset) || asset.type === "frame")))) mossEditError = "A MOSS reference is missing. Reacquire the exact ordered slot before editing.";
    } catch (error) { mossEditError = error.message; }
  }
  const busy = submitting || jobIsRunning(latestJob);
  const needsSource = mode === "edit_image" && !referenceAssetId;
  const canGenerate =
    (Boolean(prompt.trim()) || (mossEdit && Boolean(mossImageAdvanced.positive))) &&
    Boolean(model) &&
    Boolean(resolution) &&
    !dimensionEval.invalid &&
    !busy &&
    !needsSource &&
    // A required edit LoRA that isn't downloaded blocks the run HERE rather than letting the
    // worker reject it — the job would fail with an error the studio never surfaces.
    !editLoraMissing && mossComponents.ready && !mossEditError;

  // The negative box is sent only where the model takes one (SW-7479: a batch merges each prompt's
  // own negative phrases into it under the same rule).
  const sendsNegative = nativeControls && supportsNegativePrompt && !negativePromptCfgOff;
  // Everything a request carries from this studio's settings except its prompt and negative prompt,
  // shared by Generate and a Batch Roulette run.
  const requestSettings = {
    ideogram46,
    mode,
    model,
    resolution,
    count: variations,
    styleId,
    // One armed reference; simpleJobs routes it by mode (edit source vs img2img
    // reference + advanced.strength) and drops it when the model can't use it.
    referenceAssetId,
    // sc-24113 — the ORDERED list, for a model that takes more than one. Passed only when the
    // model declares the surface, so every other model's payload is byte-identical.
    referenceAssetIds: supportsOrderedReferences ? orderedReferenceIds : [],
    mossImageEdit,
    mossImageAdvanced: mossEdit ? mossImageAdvanced : undefined,
    mossPromptBatch: mossEdit ? mossPromptBatch : undefined,
    trainingShift: mossTrainingShift,
    schedulerShift: mossEdit ? mossShift : null,
    maxSequenceLength: mossContext,
    // The advanced fold's knobs. Empty string means "the model default", exactly as the full
    // studio's overrides do, so an untouched control adds nothing to the payload.
    // Sent only for a model that shows the fold, so a sticky value never leaks elsewhere.
    steps: nativeControls && fixedStepsForModel(selectedModel) == null ? steps : "",
    seed: nativeControls ? seed : "",
    guidance: nativeControls && supportsGuidance ? guidance : "",
    width: dimensionEval.width,
    height: dimensionEval.height,
    supportsImg2img,
    img2imgStrength: referenceStrengthFor(selectedModel),
    // Auto-applied in edit mode; the worker's edit lane rejects the run without it.
    editLora: editLoraInstalled ? editLora : null,
    loras: lora.serializedLoras,
    // sc-24113 — the transparency request. `selectedModel` rides along as the capability
    // source so the builder can re-check it: the toggle is sticky, and a stale `true` must
    // never leak onto a model that would refuse it.
    selectedModel,
    transparentBackground,
    ...tier,
  };
  let portableDraft = null;
  let draftError = "";
  try { portableDraft = buildSimpleImageRequest({
    ...requestSettings,
    prompt: (mossEdit || dev) ? prompt : prompt.trim(),
    negativePrompt: sendsNegative ? negativePrompt : "",
  }); } catch (error) { draftError = error.message; }
  // Pure option feedback still belongs beside its fields when another input is incomplete.
  const portableFeedback = usePortableFeedback("image", portableDraft, selectedModel, Boolean(prompt.trim() || (mossEdit && mossImageAdvanced.positive)));
  const portableRefusal = portableFeedback?.state === "invalid" ? portableFeedback.refusal : null;
  // SW-7479 (E18): one image job per Batch Roulette prompt, with this studio's model, size, count,
  // style, references, LoRAs and advanced knobs, under the same gates as Generate short of the prompt
  // box. MOSS edit runs its own ordered prompt list (the edit controls' prompt batch), so it refuses.
  const promptBatch = usePromptBatchRun({
    controller: backgroundSimpleImageBatch,
    activeProject,
    settledKey: model,
    portable: portableFeedback,
    prepare: ({ prompts }) => {
      if (!model || !resolution) return { error: "choose a model and a size first." };
      if (mossEdit) return { error: MOSS_EDIT_BATCH };
      if (needsSource) return { error: "pick the image you want to edit first." };
      if (dimensionEval.invalid) return { error: "the size isn’t valid for this model." };
      if (editLoraMissing) return { error: `${selectedModel?.name ?? "this model"} needs its image-edit LoRA. Download it first.` };
      const requests = [];
      try {
        for (const entry of prompts) {
          const request = buildSimpleImageRequest({
            ...requestSettings,
            prompt: dev ? entry.prompt : entry.prompt.trim(),
            negativePrompt: sendsNegative ? mergeNegativePhrases(negativePrompt, entry.negativePrompt) : "",
          });
          if (!request) return { error: "that resolution isn’t valid." };
          requests.push(request);
        }
      } catch (error) {
        return { error: error.message };
      }
      const renders = requests.reduce((sum, request) => sum + Math.max(1, Number(request.count) || 1), 0);
      return { requests, renders, createJob: createImageJob, fallbackError: "Could not enqueue image job.", kind: "image" };
    },
  });

  async function generate() {
    if (!canGenerate) {
      return;
    }
    if (!activeProject) {
      toast("Create or open a workspace first");
      return;
    }
    setSubmitting(true);
    try {
      const request = portableDraft;
      if (!request) {
        toast(draftError || "That resolution isn’t valid");
        return;
      }
      const job = await createImageJob(request);
      if (job) {
        rememberLocalGenerationJob?.("image", job);
      }
    } catch (error) {
      toast(error?.message || "Couldn’t submit this image job.");
    } finally {
      setSubmitting(false);
    }
  }

  async function runRefine() {
    const rewritten = await refine.run({
      prompt,
      modelId: model,
      guidePath: selectedModel?.ui?.promptGuide?.path ?? "/prompt-guides/generic-image.md",
    });
    if (rewritten) {
      setPrompt(rewritten);
      setRefineOpen(false);
    }
  }

  const resolutionText = resolution ? resolutionSummary(resolution) : "—";
  const optionContext = buildOptionContext({
    operation: mode,
    model: selectedModel ?? { type: "image" },
  });
  const panelValidationSummary = portableRefusal
    ? summarize([issue.error(portableRefusal.field, portableRefusal.detail)])
    : undefined;

  const settingsRowItems = [
    {
      id: "image.model",
      skipPredicate: true,
      binding: {
        renderer: "sheetSelect",
        onChange: setModel,
        options: models.map((entry) => ({
          value: entry.id,
          label: entry.name ?? entry.id,
          active: entry.id === model,
        })),
        value: selectedModel?.name ?? selectedModel?.id ?? "No image model installed",
      },
    },
    {
      key: "model-meta",
      render: () => (
        <>
          {/* sc-17162 — see the note in `studioParts.jsx`. `ui.description` had one reader in the
              whole app (the advanced Models card), so Simple identified a model by NAME ALONE. */}
          {/* Licence-required attribution (MiniMax-H3-Image §IV.2, SW-7100) — the same manifest
              field Video Studio renders; Simple users must see it too. */}
          <ModelAttribution model={selectedModel} />
          <ModelDescription model={selectedModel} />
          <SourcePrecisionField model={selectedModel} className="su-field" labelClassName="su-field-label" />
        </>
      ),
    },
    {
      id: "advanced.resolution",
      skipPredicate: true,
      binding: {
        renderer: "sheetSelect",
        kind: "grid",
        title: "Size & aspect",
        onChange: setResolution,
        options: resolutions.map((option) => ({
          value: option,
          ...describeResolution(option),
          active: option === resolution,
        })),
        value: resolutionText,
        after: (
          <>
            {/* sc-25681: the same informational patch-grid hint Image Studio shows — never a limit. */}
            {patchGridNotice ? (
              <span className="field-hint patch-grid-hint" role="note">
                {patchGridNotice}
              </span>
            ) : null}
            {nativeResolutionNotice ? (
              <span className="field-hint" role="note">
                {nativeResolutionNotice}
              </span>
            ) : null}
          </>
        ),
      },
    },
  ];

  const settingsBarItems = [
    {
      key: "settings-row",
      render: () => (
        <GeneratedOptionPanel
          className="su-settings-row"
          components={SIMPLE_IMAGE_COMPONENTS}
          context={optionContext}
          items={settingsRowItems}
          registry={SIMPLE_IMAGE_OPTION_REGISTRY}
          validationSummary={panelValidationSummary}
        />
      ),
    },
    {
      id: "image.count",
      skipPredicate: true,
      binding: {
        renderer: "chips",
        onChange: setVariations,
        options: variationOptions,
        value: variations,
      },
    },
    /* sc-24113 — native transparency. Simple exposes the model, so it exposes the toggle; it
       renders only for a model that advertises four-channel decode, so the reduced surface
       stays reduced for every other model in the catalog. */
    {
      id: "advanced.transparentBackground",
      visible: showTransparencyToggle(selectedModel),
      binding: {
        className: "su-checkline su-transparency-toggle",
        tooltip: undefined,
        value: transparentBackground,
        onChange: setTransparentBackground,
        labelNode: <span>Transparent background (RGBA)</span>,
        /* The other half, and the non-obvious one: this model has no transparency MODE — the
           toggle only keeps the alpha channel, and whether it holds a cut-out is decided by the
           PROMPT. Offered as a button that edits the visible prompt, never applied silently; it
           disappears once the prompt already says it. */
        after: transparencyPromptSuggestion(prompt, transparentBackground) ? (
          <button
            className="su-pill-btn su-transparency-hint"
            onClick={() =>
              setPrompt(transparencyPromptSuggestion(prompt, transparentBackground))
            }
            type="button"
          >
            Ask for transparency in the prompt
          </button>
        ) : null,
      },
    },
    /* Last child of the settings bar, so LoRAs read as a peer of Model / Resolution /
       Variations rather than a card of their own (sc-15370's call, applied to Simple). */
    {
      key: "simple-loras",
      render: () => (
        <SimpleLoraField
          atLimit={lora.atLimit}
          availableLoras={lora.availableLoras}
          effectiveLoraWeight={lora.effectiveLoraWeight}
          onAddKeyword={(keyword) => setPrompt((current) => promptWithKeyword(current, keyword))}
          onOpenPicker={openLoraPicker}
          onRemove={lora.removeLora}
          onWeightChange={lora.setLoraWeight}
          pendingImports={lora.pendingImports}
          selectedLoras={lora.selectedLoras}
          selectedModel={selectedModel}
        />
      ),
    },
  ];

  const advancedItems = [
    {
      id: "advanced.mossImage.training_shift",
      visible: Boolean(mossEdit),
      binding: {
        value: mossTrainingShift,
        parse: Number,
        onChange: setMossTrainingShift,
      },
    },
    {
      id: "advanced.schedulerShift",
      visible: Boolean(mossEdit),
      skipPredicate: true,
      binding: {
        value: mossShift,
        parse: Number,
        placeholder: undefined,
        onChange: setMossShift,
      },
    },
    {
      id: "advanced.mossImage.max_sequence_length",
      visible: Boolean(mossEdit),
      binding: {
        value: mossContext,
        parse: Number,
        onChange: setMossContext,
        after: mossEditError ? <p role="alert">{mossEditError}</p> : null,
      },
    },
    {
      key: "ordered-references",
      visible: !mossEdit && !dev && supportsOrderedReferences,
      render: () => (
        <div className="su-field">
          <label htmlFor="su-image-add-reference">
            References (up to {maxSimpleReferences}, in order)
          </label>
          {/* The ORDER is part of the request for this family — the template numbers the images
              and each is visible only to what follows — so the rail shows it and edits it. The
              reference armed on the tile above is always image 1. */}
          <OrderedReferenceList
            assetIds={orderedReferenceIds}
            labelFor={(id) => assets.find((asset) => asset.id === id)?.name ?? id}
            // SW-7101: MiniMax-H3-Image names each reference `<Picture N>` in its prompt.
            tokenFor={(index) => referencePromptToken(selectedModel, index)}
            onInsertToken={promptTokenInsertion.insert}
            onChange={writeOrderedReferences}
            // Removing image 1 promotes image 2 onto the tile, exactly as a reorder would.
            onRemove={(index) =>
              writeOrderedReferences(orderedReferenceIds.filter((_, at) => at !== index))
            }
          />
          <SheetSelect
            kind="grid"
            label="Add a reference"
            onSelect={(id) =>
              setExtraReferenceIds((current) =>
                current.includes(id) || id === referenceAssetId
                  ? current
                  : [...current, id].slice(0, maxSimpleReferences - 1),
              )
            }
            options={recentImageAssets
              .filter(
                (asset) =>
                  asset.id !== referenceAssetId && !extraReferenceIds.includes(asset.id),
              )
              .map((asset) => ({ value: asset.id, label: asset.name ?? asset.id }))}
            title="Add a reference"
            value=""
          />
          {extraReferenceIds.length ? (
            <button
              className="su-pill-btn"
              onClick={() => setExtraReferenceIds([])}
              type="button"
            >
              Clear extra references
            </button>
          ) : null}
        </div>
      ),
    },
    {
      id: "advanced.steps",
      visible: fixedStepsForModel(selectedModel) == null,
      skipPredicate: true,
      binding: {
        layout: "field",
        id: "su-image-steps",
        inputClassName: "su-input",
        // The MODEL's floor, not a hardcoded 1 — the enqueue gate refuses below it.
        min: String(minStepsForModel(selectedModel)),
        max: String(maxStepsForModel(selectedModel)),
        placeholder: String(mossEdit ? 30 : (selectedModel?.defaults?.steps ?? "")),
        value: steps,
        onChange: setSteps,
      },
    },
    {
      id: "image.seed",
      skipPredicate: true,
      binding: {
        layout: "field",
        id: "su-image-seed",
        inputClassName: "su-input",
        placeholder: "Random",
        disabled: mossEdit && Boolean(mossImageAdvanced.noise),
        value: seed,
        onChange: setSeed,
      },
    },
    {
      id: "advanced.guidanceScale",
      visible: supportsGuidance,
      skipPredicate: true,
      binding: {
        layout: "field",
        id: "su-image-guidance",
        inputClassName: "su-input",
        min: "0",
        max: "30",
        step: "0.1",
        placeholder: String(mossEdit ? 4 : (selectedModel?.defaults?.guidanceScale ?? "")),
        value: guidance,
        onChange: setGuidance,
      },
    },
    {
      id: "image.negativePrompt",
      visible: supportsNegativePrompt,
      skipPredicate: true,
      binding: {
        layout: "field",
        id: "su-image-negative",
        inputClassName: "su-textarea",
        disabled: negativePromptCfgOff,
        placeholder: negativePromptCfgOff
          ? "Applies only with guidance above 1.0 for this model"
          : "What must NOT appear",
        value: negativePrompt,
        onChange: setNegativePrompt,
        hint: negativePromptCfgOff ? (
          // The same visible reason Image Studio gives: a disabled box holding text the user
          // typed is otherwise a silent drop.
          <span className="field-hint">
            The negative prompt only applies with guidance above 1.0 for this model.
          </span>
        ) : null,
      },
    },
    {
      key: "custom-size",
      render: () => (
        <div className="su-field su-free-size">
          <label htmlFor="su-image-width">
            Custom size ({dimensionConstraints.min}–{dimensionConstraints.max} px
            {dimensionConstraints.step > 1 ? `, in steps of ${dimensionConstraints.step}` : ""})
          </label>
          <div className="su-free-size-row">
            <input
              aria-label="Custom width"
              className="su-input"
              id="su-image-width"
              max={dimensionConstraints.max}
              min={dimensionConstraints.min}
              onChange={(event) => setWidthOverride(event.target.value)}
              placeholder={String(dimensionEval.width || "")}
              step={dimensionConstraints.step}
              type="number"
              value={widthOverride}
            />
            <input
              aria-label="Custom height"
              className="su-input"
              max={dimensionConstraints.max}
              min={dimensionConstraints.min}
              onChange={(event) => setHeightOverride(event.target.value)}
              placeholder={String(dimensionEval.height || "")}
              step={dimensionConstraints.step}
              type="number"
              value={heightOverride}
            />
          </div>
        </div>
      ),
    },
  ];

  return (
    <div className="su-screen">
      <div className="su-tabs" role="tablist">
        <button
          aria-selected={mode === "text_to_image"}
          className={mode === "text_to_image" ? "su-tab active" : "su-tab"}
          onClick={() => setMode("text_to_image")}
          role="tab"
          type="button"
        >
          Text
        </button>
        <button
          aria-selected={mode === "edit_image"}
          className={mode === "edit_image" ? "su-tab active" : "su-tab"}
          onClick={() => setMode("edit_image")}
          role="tab"
          type="button"
        >
          Edit
        </button>
      </div>

      <div>
        <div className="su-prompt-head">
          <label className="su-field-label" htmlFor="su-image-prompt">
            Prompt
          </label>
          <span className="su-pill-row">
            {onOpenPromptBuilder ? (
              <PromptBuilderButton className="su-pill-btn" iconSize={13} onClick={onOpenPromptBuilder} />
            ) : null}
            <button className="su-pill-btn" onClick={() => openGuide({ report: <SheetHelpReport sheet="guide" /> })} type="button">
              <Icon.Book size={13} />
              Prompt guide
            </button>
          </span>
        </div>
        <textarea
          {...promptTokenInsertion.textareaProps}
          className="su-textarea"
          id="su-image-prompt"
          onChange={(event) => setPrompt(event.target.value)}
          placeholder="Describe the image you want…"
          value={prompt}
        />
        {promptTokenNotice ? (
          <span className="field-hint" role="note">
            {promptTokenNotice}
          </span>
        ) : null}
        {/* Edit tab only: the built-in edit recipes. Text mode has the Style strip for the
            same job; an instruction like "deblur this image" means nothing to text-to-image. */}
        {mode === "edit_image" ? <EditPromptTemplates onApply={setPrompt} variant="simple" /> : null}
        {/* sc-24113 — Qwen-Image 2.1's OFFICIAL rewriter in the Simple shell. It renders the SAME
            advanced control rather than a simplified twin, and that is deliberate: Simple's generic
            refine drops the review step and replaces the prompt outright, which is exactly what this
            story forbids. The rewrite lands in an editable box with Apply / Keep original beside it
            here too. Absent entirely unless the matching rewriter is already installed — direct
            prompting needs neither, with no download and no prompt to install. */}
        {qwenRewriteAvailable && qwenRewriteOpen ? (
          <QwenRewritePromptControl
            modelId={model}
            onApply={setPrompt}
            onApplyResolution={applySuggestedResolution}
            projectId={activeProject?.id ?? ""}
            prompt={prompt}
            referenceAssetIds={qwenRewriteReferenceIds}
            rewriteModel={qwenRewriteModel}
            rewritePrompt={qwenRewritePrompt}
          />
        ) : null}
        {/* SW-7102 — MiniMax-H3-Image's prompt expander: the same review-and-accept control, its
            expansion in an editable box with Apply / Keep original, its proposed size a separate
            offer. Absent unless the expander is installed. */}
        {h3ExpandAvailable && h3ExpandOpen ? <H3ExpanderModelPicker {...h3Expander.picker} /> : null}
        {h3ExpandAvailable && h3ExpandOpen ? (
          <QwenRewritePromptControl
            copy={H3_IMAGE_EXPAND_COPY}
            modelId={model}
            onApply={setPrompt}
            onApplyResolution={applySuggestedResolution}
            projectId={activeProject?.id ?? ""}
            prompt={prompt}
            referenceAssetIds={qwenRewriteReferenceIds}
            rewriteModel={h3ExpandModel}
            rewritePrompt={h3Expander.prompt}
            suggestedResolutionFor={(suggestion) =>
              h3ImageProposedResolution(suggestion?.whRatio, selectedModel, resolution)
            }
          />
        ) : null}
        {refineOpen ? (
          <RefinePanel
            blurb="Rewrite this prompt with richer detail using the Anubis-8B refiner."
            busy={refine.busy}
            error={refine.error}
            modelMissing={refine.modelMissing}
            onDownloadModel={refine.downloadModel}
            onRun={runRefine}
          />
        ) : null}
      </div>

      {dev && <Ideogram46Controls edit={mode === "edit_image"} options={ideogram46} onChange={setIdeogram46} />}
      {dev && mode === "edit_image" && <MossReferencePicker legend="Ordered reference images" assets={assets} characters={characters} projectId={activeProject?.id} importAsset={importAsset} max={Infinity} assetIds={orderedReferenceIds} onChange={writeOrderedReferences} />}
      {mossEdit ? <MossReferencePicker assets={assets} characters={characters} projectId={activeProject?.id} importAsset={importAsset} max={maxSimpleReferences} assetIds={orderedReferenceIds} onChange={([first, ...rest]) => { setReferenceAssetId(first ?? null); setExtraReferenceIds(rest); }} /> : null}

      {mossEdit ? (
        <GeneratedOptionPanel
          as={React.Fragment}
          context={optionContext}
          customRenderers={SIMPLE_IMAGE_CUSTOM_RENDERERS}
          items={[
            {
              id: "advanced.mossImageEdit",
              binding: {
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
              },
            },
          ]}
          registry={SIMPLE_IMAGE_OPTION_REGISTRY}
        />
      ) : null}

      <div className="su-tiles">
        {mossEdit ? null : <ReferenceTile
          asset={referenceAsset}
          assets={recentImageAssets}
          disabled={!referenceUsable}
          hint={
            !referenceUsable
              ? `${selectedModel?.name ?? "This model"} can’t use a reference image — switch model to use one.`
              : mode === "edit_image"
                ? "Required — tap to pick the image to edit"
                : "Tap to attach an image"
          }
          label={mode === "edit_image" ? "Source image" : "Reference"}
          onChange={setReferenceAssetId}
          required={mode === "edit_image"}
        />}
        {h3ExpandAvailable ? (
          <button
            className={h3ExpandOpen ? "su-tile active" : "su-tile"}
            onClick={() => {
              setRefineOpen(false);
              setH3ExpandOpen((open) => !open);
            }}
            type="button"
          >
            <span className="su-tile-head">
              <Icon.Sparkle size={15} />
              Expand prompt
            </span>
            <span className="su-tile-sub">MiniMax-H3-Image's own expander, plus a proposed size</span>
          </button>
        ) : null}
        {qwenRewriteAvailable ? (
          <button
            className={qwenRewriteOpen ? "su-tile active" : "su-tile"}
            onClick={() => {
              setRefineOpen(false);
              setQwenRewriteOpen((open) => !open);
            }}
            type="button"
          >
            <span className="su-tile-head">
              <Icon.Sparkle size={15} />
              Qwen rewriter
            </span>
            <span className="su-tile-sub">Qwen's own rewriter, plus an aspect suggestion</span>
          </button>
        ) : null}
        <button
          className={refineOpen ? "su-tile active" : "su-tile"}
          onClick={() => {
            refine.reset();
            setRefineOpen((open) => !open);
          }}
          type="button"
        >
          <span className="su-tile-head">
            <Icon.Sparkle size={15} />
            Refine
          </span>
          <span className="su-tile-hint">AI-rewrite your prompt</span>
        </button>
      </div>

      <GeneratedOptionPanel
        className="su-settings-bar"
        components={SIMPLE_IMAGE_COMPONENTS}
        context={optionContext}
        items={settingsBarItems}
        registry={SIMPLE_IMAGE_OPTION_REGISTRY}
        validationSummary={panelValidationSummary}
      />

      {/* sc-24113 — the controls Simple was missing, behind a disclosure that is COLLAPSED by
          default. Simple's contract is a reduced SURFACE, not a reduced payload (simpleJobs.js runs
          the same builder the full studio does), so the right shape for "this model declares these
          controls" is one fold rather than eight more rows in the settings bar. */}
      {nativeControls ? (
        <GeneratedOptionDisclosure
          className="su-advanced"
          onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}
          open={advancedOpen}
          summary="Advanced"
          summaryClassName="su-advanced-summary"
        >
          <GeneratedOptionPanel
            className="su-advanced-body"
            components={SIMPLE_IMAGE_COMPONENTS}
            context={optionContext}
            items={advancedItems}
            registry={SIMPLE_IMAGE_OPTION_REGISTRY}
            validationSummary={panelValidationSummary}
          />
        </GeneratedOptionDisclosure>
      ) : null}

      <StyleStrip onChange={setStyleId} value={styleId} />

      <button
        className={busy ? "su-generate busy" : "su-generate"}
        disabled={!canGenerate || Boolean(draftError) || portableFeedbackBlocks(portableFeedback)}
        onClick={generate}
        type="button"
      >
        {busy ? <span aria-hidden="true" className="su-spinner" /> : null}
        {busy ? "Generating…" : `Generate ${variations} image${variations > 1 ? "s" : ""}`}
      </button>
      {draftError || dimensionAdvice || portableRefusal ? <p className="su-error" role="alert">{draftError || dimensionAdvice || portableRefusal.detail}</p> : null}
      {portableFeedbackStatus(portableFeedback) ? <p role="status">{portableFeedbackStatus(portableFeedback)}</p> : null}
      <PromptBatchStatus batch={promptBatch} noun="images" />
      {needsSource ? (
        <p className="su-empty">
          Pick the image you want to edit to start a run.{" "}
          <HelpLink anchor="simple-edit-tab" topic="image-studio" />
        </p>
      ) : null}
      {mossEdit && !mossComponents.ready ? <p role="status">The exact MOSS edit adapter is {mossComponents.state}. Open Advanced to install or repair it before editing.</p> : null}
      {/* The managed edit LoRA isn't downloaded yet. The worker would reject the run outright
          ("the source-image conditioning is inert"), so offer the one-click fetch instead of
          letting the user discover it as a failed job. */}
      {editLoraMissing ? (
        <div className="su-notice" role="status">
          <Icon.Warning size={16} />
          <span>
            {selectedModel?.name ?? "This model"} needs the {editLora.name ?? "image-edit"} LoRA to
            edit.{" "}
            {editLoraRequested ? (
              "Downloading — track it in the Queue, then generate again."
            ) : (
              <button
                className="su-link"
                onClick={() => {
                  setEditLoraRequested(true);
                  createLoraDownloadJob?.(editLora);
                }}
                type="button"
              >
                Download it
              </button>
            )}
          </span>
        </div>
      ) : null}

      {/* Live run strip: progress + Cancel + the outcome, right under Generate. */}
      <StudioRunStatus job={latestJob} />

      <StudioResults
        assets={assets}
        columns={resultGridColumns(variations, breakpoint)}
        job={latestJob}
        meta={
          selectedModel
            ? `${selectedModel.name ?? selectedModel.id} · ${describeResolution(resolution).sub}`
            : null
        }
        pendingCount={variations}
        type="image"
      />
    </div>
  );
}
