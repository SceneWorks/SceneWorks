import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { useCallback, useMemo } from "react";
import { assetSeed } from "../assetSeed.js";
import { recipeVideoWindows } from "../videoRecipeFields.js";
import { editModelForAsset, workflowModelType } from "../presetUtils.js";
import { upsertJobNewest } from "../sorters.js";
import { ADVANCED_MODE, SIMPLE_MODE } from "../simple/uiMode.js";
import { modelsApi } from "../api/modelsResources.js";
import { assetsApi } from "../api/assetsResources.js";
import { ensureFullAsset, isSummaryAsset } from "../assetCatalog.js";
import { isMossImage } from "../mossImageIdentity.js";

function guardAction(requestPageExit, action) {
  if (!requestPageExit) return action;
  return (...args) => {
    let result;
    const accepted = requestPageExit(() => { result = action(...args); });
    return accepted && typeof accepted.then === "function"
      ? accepted.then((ok) => ok ? result : null) : accepted ? result : null;
  };
}

function recipeForAsset(asset) {
  return asset?.generationSet?.recipe ?? asset?.recipe ?? null;
}

// F-189: extracted from App along its existing concern boundary.
export function useSendToStudio({
  setSelectedAssetId, setStudioLaunch, setActiveView, imageModels, setEditorLaunch, uiMode, uiModeLocked, setUiModeOverride, activeProjectRef, stableHydrateLaunchDomains, closePreview, token, requestedGpu, models, assets, confirmWorkflowEmbeddingBeforeGeneration, setJobs, requestPageExit
}) {
  const sendAssetToImage = useCallback((asset, mode = null) => {
    if (!asset) {
      return;
    }
    setSelectedAssetId(asset.id);
    if (mode) {
      setStudioLaunch({ id: crypto.randomUUID(), view: "Image", assetId: asset.id, mode });
    }
    setActiveView("Image");
  }, [setActiveView, setSelectedAssetId, setStudioLaunch]);

  // Open Image Studio in edit mode with this image as the source, preselecting the
  // family-matched edit model when possible. sc-8730: this is the model-based path,
  // no longer wired to the preview Edit button — it stays on the context so S4
  // (sc-8729) can offer it as an "Edit in > Image Studio" context-menu item.
  const sendAssetToImageEdit = useCallback((asset) => {
    if (!asset) {
      return;
    }
    setSelectedAssetId(asset.id);
    setStudioLaunch({
      id: crypto.randomUUID(),
      view: "Image",
      assetId: asset.id,
      mode: "edit_image",
      model: editModelForAsset(asset, imageModels),
    });
    setActiveView("Image");
  }, [imageModels, setActiveView, setSelectedAssetId, setStudioLaunch]);

  // sc-8730: "Edit" from the fullscreen preview now opens the Image Editor canvas
  // (crop/upscale/refine) with this asset loaded via the editor's openAsset. This is
  // the model-free path; the model-based Image Studio edit_image path lives in
  // sendAssetToImageEdit above (kept for the S4 "Edit in > Image Studio" menu item).
  const sendAssetToImageEditor = useCallback((asset) => {
    if (!asset) {
      return;
    }
    setSelectedAssetId(asset.id);
    setEditorLaunch({ id: crypto.randomUUID(), assetId: asset.id });
    setActiveView("ImageEditor");
  }, [setActiveView, setEditorLaunch, setSelectedAssetId]);

  // The editor consumes editorLaunch and calls this to drop it, so navigating away
  // and back into the Image Editor without a fresh launch doesn't re-open a stale asset.
  const clearEditorLaunch = useCallback(() => setEditorLaunch(null), [setEditorLaunch]);

  // Replay, re-run and regenerate read the asset's COMPLETE recipe (shared generation-set
  // recipe, LoRAs, adapter settings), which a catalog summary leaves out. Resolve the full
  // envelope first; a full asset runs the action synchronously exactly as before. A project
  // switch while the asset loads drops the action.
  const withFullAsset = useCallback((action) => (asset, ...rest) => {
    if (!isSummaryAsset(asset)) return action(asset, ...rest);
    const projectId = activeProjectRef.current?.id;
    return ensureFullAsset(asset, (assetProjectId, id) => assetsApi.item(assetProjectId, id, token))
      .then((full) => (activeProjectRef.current?.id === projectId ? action(full, ...rest) : null));
  }, [activeProjectRef, token]);
  const sendAssetRecipeToImage = withFullAsset(sendAssetRecipeToImageWithAsset);
  const sendAssetRecipeToStudio = withFullAsset(sendAssetRecipeToStudioWithAsset);
  const sendAssetRecipeToQueue = withFullAsset(sendAssetRecipeToQueueWithAsset);

  // Shared-workflow prefill (sc-15951) lands in the studio named by the envelope kind. Keep the
  // hydration race guard and launch shape shared so a video envelope reaches Video Studio's
  // existing recipe effect instead of silently loading its controls into Image Studio.
  //
  // `assetId` / `sourceAssetId` are null for a launch with no asset behind it, which is exactly
  // the dropped-file case: the studio's edit branch then leaves its source picker empty rather
  // than pointing at an image this install does not have.
  //
  // Returns `{ ok }`, plus a `reason` when it refused, because "the launch went nowhere" and "the
  // launch cannot go anywhere from here" need different answers on the other side: the first is a
  // race the caller should close its panel over, the second is a control the caller must not
  // pretend worked.
  async function launchImageRecipe({
    recipe,
    view = "Image",
    replaySeed = null,
    assetId = null,
    sourceAssetId = null,
  }) {
    if (!recipe) {
      return { ok: false, reason: "no-recipe" };
    }
    // The Simple shell renders its OWN studios and consumes no `studioLaunch`, so from in there
    // `setActiveView(targetView)` alone points the workspace at a screen nobody is looking at: the
    // panel dismisses, nothing visible happens, and the launch sits queued to fire unprompted the
    // next time the user opens the Advanced studio. Flip the shell the way `SimpleShell`'s own
    // `openInAdvanced` does — and refuse for the same reason it does when the viewport has Simple
    // locked on, because there is no Advanced workspace to land in at that width.
    if (uiMode === SIMPLE_MODE) {
      if (uiModeLocked) {
        return {
          ok: false,
          reason: "locked",
          detail: "That opens in the Advanced workspace — switch on a larger screen.",
        };
      }
      setUiModeOverride(ADVANCED_MODE);
    }
    const projectId = activeProjectRef.current?.id;
    setActiveView(view);
    const hydration = await stableHydrateLaunchDomains(view, projectId);
    if (hydration?.ok !== true || activeProjectRef.current?.id !== projectId) {
      return { ok: false, reason: "raced" };
    }
    setStudioLaunch({
      id: crypto.randomUUID(),
      view,
      assetId,
      sourceAssetId,
      recipe,
      replaySeed,
    });
    return { ok: true };
  }

  async function sendAssetRecipeToImageWithAsset(asset, options = {}) {
    const recipe = recipeForAsset(asset);
    if (!asset || !recipe) {
      return;
    }
    const launchProjectId = activeProjectRef.current?.id;
    // Keep-seed replays THIS image's own seed for a byte-for-byte rerun (e.g. to
    // reproduce and upscale with PiD). assetSeed prefers the per-asset recipe over the
    // set's shared base seed, so reuse honors the exact image the user is viewing.
    // Null → Image Studio leaves the seed random (a close variation), the default.
    const seed = assetSeed(asset);
    const replaySeed = options.keepSeed && seed != null && seed !== "" ? seed : null;
    const selectedModel = imageModels.find((entry) => entry.id === recipe.model) ?? recipe.model;
    let replay = { recipe, replaySeed };
    if (isMossImage(selectedModel)) {
      const { mossSeededRecipeReplay } = await import("../mossImageReplay.js");
      if (activeProjectRef.current?.id !== launchProjectId) return;
      replay = mossSeededRecipeReplay(asset, recipe, replaySeed, selectedModel);
    }
    setSelectedAssetId(asset.id);
    closePreview();
    await launchImageRecipe({
      ...replay,
      assetId: asset.id,
      sourceAssetId: asset.lineage?.sourceAssetId ?? null,
    });
  }

  // sc-12324: the video twin of sendAssetRecipeToImage — re-run a generated clip from its own
  // recorded recipe, with or without its seed. Distinct from `sendAssetToVideo` below, which
  // sends an asset as a source clip/frame and replays no settings.
  const sendAssetRecipeToVideoWithAsset = useCallback(async (asset, options = {}) => {
    const linkedTake = Boolean(asset?.h3Continuity || asset?.ltxContinuity);
    const recipe = linkedTake || recipeVideoWindows(asset?.recipe) ? asset.recipe : recipeForAsset(asset);
    if (!asset || !recipe) {
      return;
    }
    const seed = assetSeed(asset);
    const replaySeed = options.keepSeed && seed != null && seed !== "" ? seed : null;
    const projectId = activeProjectRef.current?.id;
    setSelectedAssetId(asset.id);
    closePreview();
    setActiveView("Video");
    const hydration = await stableHydrateLaunchDomains("Video", projectId);
    if (hydration?.ok !== true || activeProjectRef.current?.id !== projectId) {
      return;
    }
    setStudioLaunch({
      id: crypto.randomUUID(),
      view: "Video",
      assetId: asset.id,
      recipe,
      replaySeed,
      ...(recipeVideoWindows(recipe) ? { keepSeed: options.keepSeed === true } : {}),
      ...(asset.ltxContinuity ? {
        ltxRecipeAssetId: asset.id,
        replaceLtxTake: options.replaceLtxTake === true,
      } : linkedTake ? {
        h3RecipeAssetId: asset.id,
        replaceH3Take: options.replaceH3Take === true,
      } : {}),
    });
    return { ok: true };
  }, [activeProjectRef, closePreview, setActiveView, setSelectedAssetId, setStudioLaunch, stableHydrateLaunchDomains]);
  const sendAssetRecipeToVideo = useMemo(
    () => withFullAsset(sendAssetRecipeToVideoWithAsset),
    [withFullAsset, sendAssetRecipeToVideoWithAsset],
  );

  // Route the viewer's "Use this recipe" to the studio that can actually run the asset's recipe.
  // The two studios own different forms, so a video's recipe must not land in the Image Studio.
  function sendAssetRecipeToStudioWithAsset(asset, options = {}) {
    if (asset?.type === "video") {
      sendAssetRecipeToVideo(asset, options);
      return;
    }
    if (asset?.type === "vector") {
      setSelectedAssetId(asset.id);
      closePreview();
      setActiveView("VectorStudio");
      setStudioLaunch({ id: crypto.randomUUID(), view: "VectorStudio", assetId: asset.lineage?.sourceAssetId, recipe: asset.recipe });
      return;
    }
    sendAssetRecipeToImage(asset, options);
  }

  // Re-Generate is a background enqueue: never close the viewer, change pages, or touch a draft.
  async function sendAssetRecipeToQueueWithAsset(asset) {
    const { regenerateImage } = await import("../regenerateImage.js");
    const projectId = activeProjectRef.current?.id;
    return regenerateImage({
      asset,
      projectId,
      projectName: activeProjectRef.current?.name,
      token,
      requestedGpu,
      models,
      assets,
      loadModels: () => modelsApi.list(token),
      loadAsset: (id) => assetsApi.item(projectId, id, token),
      beforeCreate: confirmWorkflowEmbeddingBeforeGeneration,
      isCurrentProject: () => activeProjectRef.current?.id === projectId,
      onCreated: (job) => setJobs((items) => upsertJobNewest(items, job)),
    });
  }

  // sc-10516: launch a saved preset straight into the studio that can run it.
  //
  // The id alone is not enough: a studio only resolves `selectedPresetId` against its
  // `availablePresets`, which is filtered by the current mode AND model
  // (generationStudio.jsx). So the launch carries the preset's model and sub-mode too,
  // and the studio sets all three together. `presetId` and `recipe` are mutually
  // exclusive — a recipe launch keeps clearing the preset.
  const sendPresetToStudio = useCallback(async (preset) => {
    if (!preset?.id) {
      return;
    }
    // General (model-agnostic) presets don't pin a model/mode — they layer onto whatever the
    // studio is on (epic 11949). Launching one just toggles it into the general stack; default
    // to Image Studio, and it stays active if the user switches to Video. Model presets keep
    // carrying model + sub-mode so they resolve in the target studio (sc-10516).
    if (preset.kind === "general") {
      const projectId = activeProjectRef.current?.id;
      setActiveView("Image");
      const hydration = await stableHydrateLaunchDomains("Image", projectId);
      if (hydration?.ok !== true || activeProjectRef.current?.id !== projectId) return;
      setStudioLaunch({ id: crypto.randomUUID(), view: "Image", presetGeneralId: preset.id });
      return;
    }
    const view = workflowModelType(preset.workflow) === "video" ? "Video" : "Image";
    const projectId = activeProjectRef.current?.id;
    setActiveView(view);
    const hydration = await stableHydrateLaunchDomains(view, projectId);
    if (hydration?.ok !== true || activeProjectRef.current?.id !== projectId) return;
    setStudioLaunch({
      id: crypto.randomUUID(),
      view,
      presetId: preset.id,
      presetModel: preset.model ?? null,
      presetMode: preset.defaults?.mode ?? preset.workflow,
    });
  }, [activeProjectRef, setActiveView, setStudioLaunch, stableHydrateLaunchDomains]);

  // SW-7085: open a saved prompt batch in Image Studio's Batch mode (Training Studio's "Create
  // Prompt Batch from Dataset"). The launch carries the batch itself, so the studio loads it
  // without waiting for its prompt-batch list to refresh.
  const sendPromptBatchToImage = useCallback((batch) => {
    if (!batch?.id) {
      return;
    }
    setStudioLaunch({ id: crypto.randomUUID(), view: "Image", promptBatch: batch });
    setActiveView("Image");
  }, [setActiveView, setStudioLaunch]);

  const sendAssetToVideo = useCallback((asset, mode = null) => {
    if (!asset) {
      return;
    }
    setSelectedAssetId(asset.id);
    if (mode) {
      setStudioLaunch({ id: crypto.randomUUID(), view: "Video", assetId: asset.id, mode });
    }
    setActiveView("Video");
  }, [setActiveView, setSelectedAssetId, setStudioLaunch]);

  const sendCharacterToImage = useCallback((character, lookId = null, referenceAssetId = null) => {
    if (!character) {
      return;
    }
    setStudioLaunch({
      id: crypto.randomUUID(),
      view: "Image",
      characterId: character.id,
      lookId,
      referenceAssetId,
      mode: "character_image",
    });
    setActiveView("Image");
  }, [setActiveView, setStudioLaunch]);

  const sendCharacterToVideo = useCallback((character, lookId = null) => {
    if (!character) {
      return;
    }
    setStudioLaunch({ id: crypto.randomUUID(), view: "Video", characterId: character.id, lookId, mode: "text_to_video" });
    setActiveView("Video");
  }, [setActiveView, setStudioLaunch]);

  // SW-6056: "Use in Video Studio" for a saved RefMod — open Video Studio on MiniMax-H3 References
  // (the only model that takes RefMods) in Reference to Video with this RefMod preselected at full
  // strength. Hydrates the Video route's domains first, like a preset launch, so the studio can
  // resolve the model before it consumes the launch.
  const launchRefMod = useCallback(async (view, refMod, launch) => {
    if (!refMod?.id) {
      return;
    }
    const projectId = activeProjectRef.current?.id;
    setActiveView(view);
    const hydration = await stableHydrateLaunchDomains(view, projectId);
    if (hydration?.ok !== true || activeProjectRef.current?.id !== projectId) return;
    setStudioLaunch({ id: crypto.randomUUID(), view, refModId: refMod.id, ...launch });
  }, [activeProjectRef, setActiveView, setStudioLaunch, stableHydrateLaunchDomains]);
  const sendRefModToVideo = useCallback((refMod) => launchRefMod("Video", refMod, {
    model: refMod?.baseModel || "minimax_h3_ref",
    mode: "reference_to_video",
  }), [launchRefMod]);
  // SW-7369: Image Studio picks the model itself (the draft's, when it takes RefMods) and keeps the
  // draft; the name lets it say which RefMod is waiting when no installed model can use one.
  const sendRefModToImage = useCallback((refMod) => launchRefMod("Image", refMod, {
    refModName: refMod?.name,
  }), [launchRefMod]);

  // sc-2022: open a specific dataset in the Dataset editor (Character Studio's
  // "Open" action on an associated dataset). The editor consumes studioLaunch.
  const openDatasetInLibrary = useCallback((datasetId) => {
    if (!datasetId) {
      return;
    }
    setStudioLaunch({ id: crypto.randomUUID(), view: "LibraryDataSets", datasetId });
    setActiveView("LibraryDataSets");
  }, [setActiveView, setStudioLaunch]);

  // SW-6062: open Training Studio on its RefMod action (the studios' "create one" link). The
  // studio consumes the launch once, by id. `recipeOf` is a saved RefMod whose recipe starts the form
  // (the Models page's "Reuse recipe").
  const openRefModCreation = useCallback((recipeOf = null) => {
    setStudioLaunch({ id: crypto.randomUUID(), view: "Train", action: "refmod", recipeOf });
    setActiveView("Train");
  }, [setActiveView, setStudioLaunch]);
  // The Models page on its RefMods tab, where saved RefMods are managed.
  const openRefModLibrary = useCallback(() => {
    setStudioLaunch({ id: crypto.randomUUID(), view: "Models", tab: "refmod" });
    setActiveView("Models");
  }, [setActiveView, setStudioLaunch]);
  const context = useAppDomainValue({
    sendAssetToImage,
    sendAssetToImageEdit,
    sendAssetToImageEditor,
    clearEditorLaunch,
    sendPresetToStudio,
    sendPromptBatchToImage,
    sendAssetToVideo,
    sendAssetRecipeToVideo,
    sendCharacterToImage,
    sendCharacterToVideo,
    sendRefModToVideo,
    sendRefModToImage,
    openDatasetInLibrary,
    openRefModCreation,
    openRefModLibrary
  });
  const guardedContext = useMemo(() => Object.fromEntries(Object.entries(context).map(([key, action]) =>
    [key, key === "clearEditorLaunch" ? action : guardAction(requestPageExit, action)])), [context, requestPageExit]);
  return { ...guardedContext, launchImageRecipe: guardAction(requestPageExit, launchImageRecipe),
    sendAssetRecipeToStudio: guardAction(requestPageExit, sendAssetRecipeToStudio), sendAssetRecipeToQueue, context: guardedContext };
}
