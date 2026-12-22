import { isFlux3ImageModel } from "./modelEligibility.js";
import { resolveAppearance, composeNegativePrompt } from "./data/appearanceCatalog.js";
import { mossPositivePromptIssue } from "./mossImageAdvancedValidation.js";
import { buildImageJobAdvanced } from "./imageJobAdvanced.js";
import { effectiveFitMode } from "./fitMode.js";
import { DEFAULT_UPSCALE_CREATIVITY, kandinskyRequestControls, upscaleEngineHasCreativity, upscaleEngineHasSoftness, upscaleEngineIsRestoration } from "./upscaleEngines.js";
import { irisRestoreControls } from "./irisRestore.js";
import { isMossEdit, mossEditReferenceIds } from "./mossImage.js";
import { composeStyledPrompt } from "./styleComposer.js";
import { isIdeogram46, ideogram46Defaults, validateIdeogram46Prompt } from "./ideogram46.js";
import { injectStyleIntoCaption, isCaption, parseCaption, serializeCaption } from "./ideogramCaption.js";

// sc-11219 (F-031): single pure builder for the Image Studio job request, shared by both the
// single "Generate" submit and the batch run. It used to be duplicated — `submit()` held the
// canonical ~105-line createImageJob payload and `buildBatchJobRequest` was a hand-copied
// near-twin that had DRIFTED: the batch copy dropped the top-level `referenceAssetId` img2img
// branch and omitted `pidTarget` + the `supportsImg2img`/`img2imgReferenceAssetId`/
// `img2imgStrength` trio from `advanced`. So a batch on an img2img-capable model (Krea 2 Turbo)
// silently ignored the reference image and a PiD "2K" batch rendered at the 4K default. Extracting
// one builder makes the two paths byte-identical for the same visible settings; the ONLY intended
// difference is the per-item prompt / structured-caption / per-prompt-resolution override, which
// each caller resolves and passes in (promptToSend / submitIntent / sendStructured / submitCaption
// / submitBackend / resolutionOverride).
//
// This is the single-submit payload verbatim (the correct reference), parameterized only by those
// overrides. Every omit-when-default and mode gate is preserved; `advanced` is delegated to the
// already-pure buildImageJobAdvanced so its guards stay in one place.
export function composeImageJobPrompt({ promptToSend, sendStructured, styleText, appearance, model }) {
  const resolved = resolveAppearance(appearance, model);
  if (sendStructured && resolved.entries.length) throw new Error("Appearance recipes require a prose prompt.");
  const appearanceApplied = !sendStructured && resolved.entries.length > 0;
  const hasStyle = typeof styleText === "string" && styleText.trim() !== "";
  const proseStyleApplied = !sendStructured && hasStyle;
  const structuredStyleSelected = sendStructured && hasStyle;
  let prompt = promptToSend;
  let structuredInjected = false;
  if (proseStyleApplied || appearanceApplied) {
    prompt = composeStyledPrompt({ styleText, userPrompt: promptToSend, directives: resolved.directives });
  } else if (structuredStyleSelected) {
    const { caption } = parseCaption(promptToSend);
    if (isCaption(caption)) {
      prompt = serializeCaption(injectStyleIntoCaption(caption, styleText));
      structuredInjected = true;
    }
  }
  return {
    prompt,
    styleApplied: proseStyleApplied || structuredInjected,
    structuredInjected,
    appearanceApplied,
    appearanceNegative: resolved.negative,
  };
}

// Canonical emitted references, also used by Studio geometry eligibility. Hidden picker state
// must never grant a reference-only sizing policy to a request that does not emit that input.
export function imageJobReferences({ selectedModel, mode, multiReference, orderedCharacterReferences = false, editSecondPair,
  sourceAssetId, controlPreprocessSourceId, referenceAssetIds, referenceAssetId,
  supportsImg2img, img2imgReferenceAssetId, mossEdit = false, mossReferences = null }) {
  if (mossEdit) {
    return { sourceAssetId: undefined, referenceAssetIds: mossReferences, referenceAssetId: undefined };
  }
  if (mode === "character_image" && orderedCharacterReferences &&
      isFlux3ImageModel(selectedModel)) {
    return { sourceAssetId: null, referenceAssetIds, referenceAssetId: null };
  }
  const edit = mode === "edit_image";
  return {
    sourceAssetId: edit && !multiReference
      ? editSecondPair ? null : sourceAssetId || null : controlPreprocessSourceId,
    referenceAssetIds: edit && multiReference && referenceAssetIds.length
      ? referenceAssetIds : editSecondPair ?? undefined,
    referenceAssetId: mode === "character_image" ? referenceAssetId || null
      : supportsImg2img ? img2imgReferenceAssetId || null : null,
  };
}

// The ordered pictures a prompt rewriter/expander should be grounded in: exactly the references the
// request emits (`imageJobReferences`), never hidden picker state. A control-preprocess source is
// not an edit reference, so only the edit source counts for `sourceAssetId`.
export function imageRewriteReferenceIds(references, mode) {
  if (mode === "edit_image") {
    if (references.referenceAssetIds?.length) return references.referenceAssetIds;
    return references.sourceAssetId ? [references.sourceAssetId] : [];
  }
  return references.referenceAssetId ? [references.referenceAssetId] : [];
}

export function buildImageJobRequest(state) {
  const dev = isIdeogram46(state.selectedModel ?? state.model);
  const devOptions = state.ideogram46 ?? ideogram46Defaults;
  const structuredDev = dev && devOptions.promptMode === "structured";
  if (dev) validateIdeogram46Prompt(state.promptToSend, devOptions);
  const autoSize = dev && devOptions.matchFirst && state.mode === "edit_image" && !state.resolutionOverride;
  const mossEdit = isMossEdit(state.selectedModel ?? state.model, state.mode);
  const mossReferences = mossEdit ? mossEditReferenceIds(state) : null;
  const {
    // Prompt / resolution overrides — the one legitimate single-vs-batch difference.
    promptToSend,
    submitIntent,
    sendStructured,
    submitCaption,
    submitBackend,
    // A per-prompt [WxH] directive (sc-10063) overrides the studio resolution for a batch job.
    resolutionOverride,
    resolution,
    // Shared studio settings (identical for both paths).
    mode,
    negativePrompt,
    model,
    count,
    seed,
    posePayload,
    width,
    height,
    recipePresetId,
    presetPromptResolvedClientSide,
    // sc-13130: the free-text `prompt` of the catalog style the user picked (styleCatalog.styleTextForId),
    // or null/"" when no style is selected. The caller resolves this from the selected style id; the
    // builder needs the text (not the id) because the composer wraps prose, not a catalog reference.
    styleText,
    // sc-13132: the OPAQUE style id (a group id or a sub-style id) the user picked, or null. The text
    // (styleText) drives composition; the id is what the recipe records so replay can re-select the
    // exact Style picker entry (styleText alone can't be resolved back to a picker selection).
    styleId,
    characterId,
    characterLookId,
    fitMode,
    editInpaintCapable,
    referenceAssetId,
    supportsImg2img,
    img2imgReferenceAssetId,
    loras,
    upscaleEnabled,
    upscaleFactor,
    upscaleEngine,
    upscaleSoftness,
    upscaleCreativity = DEFAULT_UPSCALE_CREATIVITY,
    upscaleKandinsky,
    upscaleRestore,
    hiresFixEnabled,
    hiresFixSteps,
    hiresFixDenoisingStrength,
    hiresFixUpscaleBy,
    hiresFixCfgScale,
    // Advanced knobs (delegated to buildImageJobAdvanced).
    sampler,
    scheduler,
    schedulerShift,
    supportsSchedulerShift,
    cfgInterval,
    captionOverflow,
    h3ImageSampler,
    pag,
    nag,
    lowResStart,
    chainedDenoisePasses,
    stepCache,
    stepsOverride,
    guidanceOverride,
    guidanceMethod,
    supportsTextEncoderSelection,
    textEncoderModel,
    defaultTextEncoderId,
    flashAttn,
    lossyAttention,
    promptEnhance,
    enhancePrompt,


    // sc-24113 — the transparency toggle + the model it is judged against.
    selectedModel,
    transparentBackground,
    showTierPicker,
    quantTier,
    // sc-10733's "this tier is a DELIBERATE pick" marker. ImageStudio computes it (its
    // sticky == the outgoing tier) and buildImageJobAdvanced turns it into
    // `advanced.mlxQuantizeExplicit` — but this layer, extracted in sc-11219, never
    // destructured or forwarded it, so the flag was computed and then silently dropped and
    // `mlxQuantizeExplicit` never reached a payload. A deliberate sticky tier was therefore
    // still capability-downtierable by the worker, which is exactly what the flag exists to
    // prevent. Threaded through here so the marker survives to `advanced`.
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
    // Krea 2 multi-phase denoise (epic 13879 S5, sc-13885) — delegated to buildImageJobAdvanced.
    multiPhaseActive,
    phases,
  } = state;

  // sc-13130 / sc-13224: apply the Style Catalog as the LAST wrap on the outgoing prompt. It is a
  // no-op when no style is selected (empty styleText → promptToSend unchanged). There are two
  // application paths depending on the model:
  //  - PROSE models (sc-13130): composeStyledPrompt wraps the already-preset-composed prompt as the
  //    leading `Subject:` block above the selected style's `Style:` block.
  //  - STRUCTURED JSON-caption models (Ideogram 4, sc-13224): `promptToSend` is a serialized caption,
  //    not prose. Instead of skipping the Style axis, parse the caption and MERGE the style text into
  //    `style_description.aesthetics` (the field common to both photo/non-photo variants, so the
  //    discriminator and key order are preserved), then re-serialize. If the prompt somehow isn't a
  //    caption, fall through unchanged.
  // Either way, when a style IS applied client-side we set presetPromptResolvedClientSide truthy so
  // the server leaves the composed prompt alone (the server's own fold is for headless clients).
  //
  // For STRUCTURED models the client-authoritative flag must reflect whether an injection ACTUALLY
  // happened: a structured prompt that isn't a valid caption falls through unchanged, so setting the
  // flag (and recording styleId) there would tell the server to skip its own fold on a prompt the
  // client never transformed — silently dropping the style. So `structuredInjected` is computed
  // INSIDE the isCaption branch and gates `styleApplied`; a non-caption structured prompt is passed
  // through with no flag/styleId so the server can still handle it.
  const { prompt: composedPrompt, styleApplied, structuredInjected, appearanceApplied, appearanceNegative } = composeImageJobPrompt({
    promptToSend,
    sendStructured,
    styleText: structuredDev ? null : styleText,
    appearance: structuredDev ? null : state.appearance,
    model: state.appearanceModel ?? model,
  });

  const mossPrompts = mossEdit && state.mossPromptBatch?.length
    ? state.mossPromptBatch.map((text) => composeImageJobPrompt({ promptToSend: text, sendStructured: false, styleText, appearance: state.appearance, model: state.appearanceModel ?? model }).prompt)
    : undefined;
  const effectivePrompt = mossPrompts?.[0] ?? composedPrompt;
  if (mossEdit) {
    const issue = mossPositivePromptIssue(state.mossImageAdvanced, { prompt: promptToSend ?? "", prompts: state.mossPromptBatch ?? [], effectivePrompt });
    if (issue) throw new Error(issue);
  }
  return {
    mode,
    prompt: effectivePrompt,
    ...(mossPrompts ? { prompts: mossPrompts } : {}),
    negativePrompt: composeNegativePrompt(negativePrompt, state.appearanceNegativeEnabled === false ? "" : appearanceNegative),
    ...(appearanceApplied ? { appearance: state.appearance } : {}),
    model,
    count: posePayload.length ? 1 : count,
    seed: mossEdit && state.mossImageAdvanced?.noise || seed === "" ? null : Number(seed),
    // A per-prompt [WxH] directive (sc-10063) overrides the studio resolution for this job.
    ...Object.fromEntries([
      ["width", autoSize ? 0 : resolutionOverride?.width ?? width],
      ["height", autoSize ? 0 : resolutionOverride?.height ?? height],
    ].filter(([, side]) => side != null)),
    recipePresetId,
    // The studio seeds a selected preset's LoRAs straight into the visible `loras` above
    // (generationStudio's preset-LoRA seed effect), so the client — not the server — is
    // authoritative for which preset LoRAs apply and at what weight. This flag tells the
    // server to skip its own preset-LoRA merge so an edited or removed preset LoRA sticks.
    // Headless/API clients that send only recipePresetId omit it and keep the server merge.
    presetLorasResolvedClientSide: recipePresetId ? true : undefined,
    // When a general-preset stack is active the studio composes the prompt client-side (base +
    // stacked fragments — the server can't reconstruct a stack from one recipePresetId), so it
    // sends the composed prompt verbatim and this flag tells the server to skip its own
    // prefix/suffix fold (epic 11949, mirrors presetLorasResolvedClientSide).
    presetPromptResolvedClientSide: presetPromptResolvedClientSide || (structuredDev && Boolean(recipePresetId)) || styleApplied || appearanceApplied || (mossEdit && Boolean(mossPrompts || state.mossImageAdvanced?.positive)) || undefined,
    characterId: mode === "character_image" ? characterId || null : null,
    characterLookId: mode === "character_image" ? characterLookId || null : null,
    // edit_image: a single source image, except for a multi-reference model (sc-6211,
    // FLUX.2-dev) whose source picker is replaced by the multi-image reference picker below.
    // text_to_image strict-control (sc-8245): canny/depth in preprocess (derive) mode send the
    // uploaded control image here as the source the worker auto-derives the map FROM
    // (strict_control.rs `resolve_control_source`). Passthrough mode uses `advanced.controlImage`.
    ...imageJobReferences({ ...state, mossEdit, mossReferences }),
    // Multi-reference edit (sc-6211): the plural reference set the FLUX.2-dev edit conditions on.
    // Only sent in edit_image mode for a multiReference model; the worker routes a non-empty list
    // to Conditioning::MultiReference (one image ⇒ a normal single-reference edit). The Krea
    // two-reference edit (epic 10871 P1.3) reuses this channel with the ordered [image1, image2] pair.
    // Edit and Character share the Fit selector. Coerce stale "outpaint" so only an
    // inpaint-capable edit receives it; modes without the selector use the worker default.
    fitMode: (mode === "edit_image" || mode === "character_image") ? effectiveFitMode(fitMode, mode === "edit_image" && editInpaintCapable) : undefined,
    // character_image: the IP-Adapter identity reference. Otherwise, on an img2img-capable model
    // (Krea 2 Turbo, sc-8593), the reference picked in the "Start from an image" panel — sent so the
    // worker's krea arm routes it to img2img latent-init (advanced.strength below).
    loras: mossEdit ? [] : loras,
    // SW-7367, SW-7368: the saved RefMods and their composition, only on a model that takes them (the caller sends none otherwise).
    ...(state.refModIds?.length ? { refModIds: state.refModIds } : {}),
    ...(state.refModComposition ? { refModComposition: state.refModComposition } : {}),
    ...(upscaleEnabled
      ? {
          upscale: upscaleEngineIsRestoration(upscaleEngine)
            ? // Iris restoration (sc-25683) is sized by `scale` (plus input sizing / colour fix) —
              // never `factor`, which the API refuses for it rather than silently ignoring.
              { enabled: true, engine: upscaleEngine, ...irisRestoreControls(upscaleRestore) }
            : {
                enabled: true,
                factor: upscaleFactor,
                engine: upscaleEngine,
                // SeedVR2-only detail/softness knob (sc-4815); omitted for engines that ignore it.
                ...(upscaleEngineHasSoftness(upscaleEngine) ? { softness: upscaleSoftness } : {}),
                // Kandinsky ImageSR-only controls (creativity or raw oneStepT, plus optional
                // overlap/tileBatchSize/tileSize; creativity and oneStepT stay mutually exclusive).
                ...(upscaleEngineHasCreativity(upscaleEngine)
                  ? kandinskyRequestControls(upscaleCreativity, upscaleKandinsky)
                  : {}),
              },
        }
      : {}),
    ...(hiresFixEnabled && !mossEdit
      ? {
          hiresFix: {
            enabled: true,
            steps:
              hiresFixSteps === "" || hiresFixSteps == null ? 0 : Number(hiresFixSteps),
            denoisingStrength: Number(hiresFixDenoisingStrength),
            upscaleBy: Number(hiresFixUpscaleBy),
            ...(hiresFixCfgScale === "" || hiresFixCfgScale == null
              ? {}
              : { cfgScale: Number(hiresFixCfgScale) }),
          },
        }
      : {}),
    // advanced payload (sc-8854, F-052): assembled by the pure buildImageJobAdvanced
    // builder. Every omit-when-default rule (which keeps saved recipes byte-identical)
    // lives in imageJobAdvanced.js and is covered by imageJobAdvanced.test.js.
    advanced: buildImageJobAdvanced({
      model,
      ideogram46: devOptions,
      flux3Layout: state.flux3Layout,
      flux3ReferenceIds: state.flux3ReferenceIds,
      mossImage: state.mossImage,
      mossImageEdit: state.mossImageEdit,
      mossImageAdvanced: mossEdit ? state.mossImageAdvanced : undefined,
      mossPromptBatch: mossPrompts,
      // The text the MOSS enhancer captions; a recorded caption replays only for this exact text.
      mossEnhancedPrompt: effectivePrompt,
      // Set only for a packed native batch, whose other prompts have no recorded caption.
      mossEnhancedPrompts: state.appearancePromptBatch,
      mossDmdSteps: state.mossDmdSteps,
      mossAccelGuidance: state.mossAccelGuidance,
      mossAccelShift: state.mossAccelShift,
      mossOrdinarySettings: state.mossOrdinarySettings,
      resolution: resolutionOverride
        ? `${resolutionOverride.width}x${resolutionOverride.height}`
        : resolution,
      sendStructured,
      submitIntent,
      submitCaption,
      submitBackend,
      sampler,
      scheduler,
      schedulerShift,
      supportsSchedulerShift,
      cfgInterval,
      captionOverflow,
      h3ImageSampler,
      pag,
      nag,
      lowResStart,
      chainedDenoisePasses,
      stepCache,
      stepsOverride,
      guidanceOverride,
      guidanceMethod,
      supportsTextEncoderSelection,
      textEncoderModel,
      defaultTextEncoderId,
      flashAttn,
      lossyAttention,
      promptEnhance,
      enhancePrompt,


      selectedModel,
      transparentBackground,
      showTierPicker,
      quantTier,
      tierExplicit,
      showPidToggle,
      usePid,
      pidTarget,
      showDecoderPicker,
      decoder,
      mode,
      referenceAssetId,
      hideReferenceStrength,
      ipAdapterScale,
      // img2img (sc-8593): emit advanced.strength when an img2img-capable model has a reference.
      supportsImg2img,
      img2imgReferenceAssetId,
      imageReferenceDetails: state.imageReferenceDetails,
      img2imgStrength,
      // Krea "text style" tap-reweight gain (sc-11878).
      supportsTextStyle,
      textStyleGain,
      identityStructure,
      controlnetScale,
      variationStrength,
      trueCfgScale,
      viewAngles,
      viewAngle,
      posePayload,
      faceRestore,
      controlActive,
      activeControlMode,
      controlPassthroughId,
      effectiveControlScale,
      controlOverlayId,
      // sc-13132 / sc-13224: record the picked style id + the RAW pre-style prompt in `advanced` (→
      // rawAdapterSettings) ONLY when a style is applied, so replay restores the picker + reproduces
      // the identical prompt without double-injecting.
      //  - PROSE: `promptToSend` is the pre-style userPrompt the composer wrapped, so it is exactly
      //    the input that reproduces `composedPrompt` on re-submit.
      //  - STRUCTURED: the pre-injection caption is already persisted under `structuredPrompt.caption`
      //    (submitCaption), and replay re-serializes + re-injects from THAT. `stylePrompt` only needs
      //    to be a string so the round-trip re-selects the picker (see ImageStudio replay), so we
      //    store "" — the raw prompt lives in the caption blob, not here.
      appearance: appearanceApplied ? state.appearance : undefined,
      appearanceUserPrompt: promptToSend,
      appearanceUserPromptBatch: mossPrompts ? state.mossPromptBatch : state.appearancePromptBatch,
      appearanceUserNegative: negativePrompt,
      styleId: styleApplied ? styleId : undefined,
      styleUserPrompt: styleApplied ? (mossPrompts ? null : structuredInjected ? "" : promptToSend) : undefined,
      // Krea 2 multi-phase denoise (epic 13879 S5, sc-13885): the resolved gate + the editor's phase
      // list. buildImageJobAdvanced emits `advanced.phases` only when active + non-empty.
      multiPhaseActive,
      phases,
    }),
  };
}
