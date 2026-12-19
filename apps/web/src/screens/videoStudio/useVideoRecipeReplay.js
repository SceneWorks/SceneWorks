import { emptyAppearance, normalizeAppearance } from "../../data/appearanceCatalog.js";
import { LTX25_AUTO_DURATION_MIN_SECONDS, LTX25_AUTO_DURATION_MAX_SECONDS, amoralTextEncoderId, clampLtx25AutoDurationSeconds, clampLtx25TemporalUpsampleRounds } from "./videoTierHelpers.js";
import { useEffect } from "react";
import { noPresetId } from "../../presetUtils.js";
import { recipeReferenceResize } from "../../minimaxH3ReferenceResize.js";
import { quantizeTier, sourcePrecisionLabel } from "../../quantTier.js";
import { finiteRecipeNumber, recipeLoraSelection, recipeRequestedResolution } from "../../recipeFields.js";
import { recipeVideoWindows } from "../../videoRecipeFields.js";
import { LTX23_CONTINUITY_MODEL } from "../../ltxContinuity.js";
import { replayVideoWindowSeeds } from "../../videoWindows.js";
import { restoreVedaSettings } from "../../vedaControls.js";
import { lossyAttentionFromRecipe } from "../../lossyAttention.js";
import { stepCacheFromRecipe } from "../../stepCache.js";
import { nagFromRecipe } from "../../nagControls.js";
import { normalizeRefModSelections } from "../../videoModelLimits.js";
import { normalizeRefModComposition } from "../../refModComposition.js";
import { MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES } from "../../minimaxH3Composition.js";

// Extracted from VideoStudio along its existing concern boundary.
export function useVideoRecipeReplay({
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
}) {
  // sc-12324: replay a recorded recipe — the viewer's "Use this recipe" on a video asset. Restores
  // the form field-for-field so a clip can be re-run with or without its original seed.
  //
  // Its OWN effect, keyed on the launch id ALONE, mirroring ImageStudio. The launch effect above
  // also depends on the selected asset, so folding this into it would re-apply the recipe on every
  // selection change and silently overwrite whatever the user had since edited.
  //
  // Absent values reset to their defaults rather than keeping the current form's — a replay must
  // reproduce the recipe, not a hybrid of the recipe and whatever was on screen.
  useEffect(() => {
    if (launchRequest?.view !== "Video" || !launchRequest.recipe) {
      setRecipeTierRequest(null);
      // A non-recipe launch is a new request, not a continuation of the last replay: carrying its
      // original imported identity onto a different selection would be refused as a mismatch.
      if (launchRequest?.view === "Video") {
        setExpectedImportedModelRef(null);
        setReplayReferenceResize(null);
      }
      return;
    }
    const recipe = launchRequest.recipe;
    setExpectedImportedModelRef(recipe.importedModelRef ?? null);
    // How the recorded H3 clip encoded its references (`diffusers` for a pre-sc-26691 asset).
    setReplayReferenceResize(recipeReferenceResize(recipe));
    const settings = recipe.normalizedSettings ?? {};
    const rawSettings = recipe.rawAdapterSettings ?? {};
    const replaySeed = launchRequest.replaySeed;
    const keepSeed = launchRequest.keepSeed ?? (replaySeed != null && replaySeed !== "");
    const recordedVideoWindows = recipeVideoWindows(recipe);
    const videoWindows = recordedVideoWindows ? replayVideoWindowSeeds(recordedVideoWindows, keepSeed) : null;
    setVideoWindowsDraft?.(videoWindows);
    setVideoWindowsModel?.(videoWindows ? (recipe.model ?? null) : null);
    setLtxNoAudio?.((settings.noAudio ?? rawSettings.noAudio) === true);
    const { loraIds, loraWeights: recipeWeights } = recipeLoraSelection(recipe);
    // A recorded mode the tabs no longer expose (the video-edit modes retired with Bernini and
    // Krea Realtime, SW-7541) keeps its identity: the studio names it and refuses to generate until
    // the user picks a supported mode, rather than silently re-running the recipe as Text → Video.
    const nextMode = typeof recipe.mode === "string" && recipe.mode ? recipe.mode : "text_to_video";
    const sourceAssetIdFromRecipe = settings.sourceAssetId ?? "";
    const lastFrameAssetIdFromRecipe = settings.lastFrameAssetId ?? "";

    // A recipe and a preset are mutually exclusive: the recipe already IS the settings, and a
    // lingering preset's hydrate pass would layer its defaults back over them.
    setSelectedPresetId(noPresetId);
    setMode(nextMode);
    // A model that is no longer offered here (uninstalled, unavailable on this backend, or retired
    // like Bernini, SW-7541) keeps the recipe's recorded identity: the picker shows it as
    // unavailable and Generate stays blocked until the user explicitly picks a supported model.
    // Swapping in another model would re-run the recipe on something it never asked for.
    const recipeModelAvailable =
      !recipe.model || macVideoModels.some((item) => item.id === recipe.model);
    if (recipe.model) {
      setModel(recipe.model);
    }
    setRecipeModelNotice(recipeModelAvailable ? "" : (recipe.model ?? ""));

    // Style Catalog round-trip (sc-13136): re-select the picker to the recorded style id ONLY when
    // the raw pre-style prompt was also recorded, and seed the box with THAT raw prompt (not the
    // composed recipe.prompt) so the next submit recomposes the identical Subject:/Style: prompt
    // with no double-wrap. A styleless recipe clears any stale selection and uses recipe.prompt.
    const restoredStyleId = rawSettings.styleId ?? null;
    const hasRawStylePrompt = restoredStyleId != null && typeof rawSettings.stylePrompt === "string";
    setStyleId(hasRawStylePrompt ? restoredStyleId : null);
    const hasRawAppearance = rawSettings.appearance && typeof rawSettings.appearancePrompt === "string";
    setAppearance?.(hasRawAppearance ? normalizeAppearance(rawSettings.appearance) : emptyAppearance());
    setPrompt(hasRawAppearance ? rawSettings.appearancePrompt : hasRawStylePrompt ? rawSettings.stylePrompt : String(recipe.prompt ?? ""));
    setNegativePrompt(String(hasRawAppearance ? rawSettings.appearanceNegativePrompt ?? "" : recipe.negativePrompt ?? ""));
    // Seed stays random by default, so "Use this recipe" makes a close variation; the viewer's
    // "Keep seed" resolves replaySeed to THIS clip's own seed for an exact rerun. Guard with
    // `!= null` so a legitimate seed of 0 replays instead of reading as absent.
    setSeed(videoWindows?.seed == null && replaySeed != null && replaySeed !== "" ? String(replaySeed) : "");

    // The resolution the user PICKED, not the resolved dims — see recipeRequestedResolution. The
    // model-limits snap re-checks it against the model's options, so a stale one still snaps.
    const resolutionFromRecipe = recipeRequestedResolution(recipe);
    if (resolutionFromRecipe) {
      setResolution(resolutionFromRecipe);
    }
    const durationValue = finiteRecipeNumber(settings.duration);
    if (durationValue && !videoWindows) {
      setDuration(durationValue);
    }
    const fpsValue = finiteRecipeNumber(settings.fps);
    if (fpsValue) {
      setFps(fpsValue);
    }
    if (settings.quality) {
      setQuality(settings.quality);
    }
    setSelectedLoraIds(loraIds);
    setLoraWeights(recipeWeights);

    // `advanced` passthrough: every real *_raw_settings builder clones it, so these are the knobs
    // exactly as the client sent them. Steps/guidance record the OVERRIDE — blank means "no
    // override", which correctly replays as blank and lets the engine re-derive its own default.
    setVeda(restoreVedaSettings(rawSettings));
    setStepsOverride(rawSettings.steps ?? "");
    setGuidanceOverride(rawSettings.guidanceScale ?? "");
    setSampler(rawSettings.sampler ?? "default");
    setScheduler(rawSettings.scheduler ?? "default");
    setSchedulerShift(rawSettings.schedulerShift ?? "");
    setTransformerVariant(rawSettings.transformerVariant ?? "distilled");
    setVaeDecoder(rawSettings.vaeDecoder === "diffusion" ? "diffusion" : "conv");
    setAutoDuration(rawSettings.autoDuration === true);
    setAutoDurationMinSeconds(
      clampLtx25AutoDurationSeconds(
        rawSettings.autoDurationMinSeconds,
        LTX25_AUTO_DURATION_MIN_SECONDS,
      ),
    );
    setAutoDurationMaxSeconds(
      clampLtx25AutoDurationSeconds(
        rawSettings.autoDurationMaxSeconds,
        LTX25_AUTO_DURATION_MAX_SECONDS,
      ),
    );
    setTemporalUpsampleRounds(
      clampLtx25TemporalUpsampleRounds(rawSettings.temporalUpsampleRounds),
    );
    setEnhancePrompt(rawSettings.enhancePrompt === true);
    // SW-7276: only an explicit opt-out is recorded; absent means the default, on.
    setFlashAttn?.(rawSettings.flashAttn !== false);
    // SW-6132: the lossy attention opt-in is recorded as requested; absent means off.
    setLossyAttention?.(lossyAttentionFromRecipe(rawSettings.lossyAttention));
    // SW-7444 / OPT-17: diffusion step caching opt-in is restored when present; absent means off.
    setStepCache?.(stepCacheFromRecipe(rawSettings.stepCache ?? rawSettings.step_cache));
    // SW-7523: the recorded NAG request (`advanced.nag`) restores as typed; absent means off.
    setNag?.(nagFromRecipe(rawSettings.nag));
    setTextEncoderModel(
      rawSettings.textEncoderModel ??
        (rawSettings.useUncensoredEnhancer === true ? amoralTextEncoderId : null),
      recipe.model && recipeModelAvailable ? recipe.model : model,
    );
    setLightning(rawSettings.lightning ?? true);
    setVideoConditioningStrength(rawSettings.videoConditioningStrength ?? "");
    setBridgeRightVideoConditioningStrength(rawSettings.bridgeRightVideoConditioningStrength ?? "");

    // The exact native tier the clip was generated at. Record the request against the model this
    // replay will actually activate; the reactive validator above applies it only when that exact
    // tier is selectable on the active backend. It deliberately does NOT write picker state here:
    // same-model q4/q8 SCAIL Candle replays used to escape the narrowed tier set through this setter,
    // then serialize no mlxQuantize and silently run bf16.
    const recipeTier = sourcePrecisionLabel(videoModels.find((item) => item.id === recipe.model))
      ? null : (rawSettings.ltx23Tier ?? quantizeTier(rawSettings.mlxQuantize));
    // An unavailable recipe model blocks Generate on its own until the user picks a replacement,
    // and that pick retires the tier request, so there is no tier to hold for it.
    if (recipeTier && recipeModelAvailable) {
      const recipeTierModelId = recipe.model && recipeModelAvailable ? recipe.model : model;
      setRecipeTierRequest({
        modelId: recipeTierModelId,
        modelName:
          videoModels.find((item) => item.id === recipeTierModelId)?.name ?? recipeTierModelId,
        tier: recipeTier,
      });
    } else {
      setRecipeTierRequest(null);
    }

    // Sources. A deleted asset is left to the existing `hasInputs` + validation machinery to
    // surface — the same path a user hits by clearing a picker, rather than a bespoke gate.
    // A recipe's recorded source is the user's own earlier pick, restored verbatim.
    setSourceAssetOrigin(sourceAssetIdFromRecipe ? "explicit" : "none");
    setSourceAssetId(sourceAssetIdFromRecipe);
    setLastFrameAssetId(lastFrameAssetIdFromRecipe);
    setSourceClipAssetId(settings.sourceClipAssetId ?? "");
    setBridgeRightClipAssetId(settings.bridgeRightClipAssetId ?? "");
    setSourceClipAssetIds(Array.isArray(settings.sourceClipAssetIds) ? settings.sourceClipAssetIds : []);
    setReferenceAssetIds(Array.isArray(settings.referenceAssetIds) ? settings.referenceAssetIds : []);
    setReferenceAudioAssetIds(
      Array.isArray(settings.referenceAudioAssetIds) ? settings.referenceAudioAssetIds : [],
    );
    // SW-6056: the recipe's saved RefMods and their strengths. A RefMod deleted since is left to
    // the picker (which shows it as missing) and the server's catalog check.
    setRefModSelections(normalizeRefModSelections(settings.refModIds));
    // SW-6059: the recipe's composition (retention, axes, scramble seed, step curve). The
    // per-RefMod options and the pinned artifact identities ride in `refModIds` above.
    setRefModComposition?.(normalizeRefModComposition(settings.refModComposition));
    // SW-6060: a MiniMax-H3 continuation's guide length and overlap trim ride `advanced`.
    setH3AnchorFrames?.(
      Number.isInteger(rawSettings.motionAnchorFrames) && rawSettings.motionAnchorFrames > 0
        ? rawSettings.motionAnchorFrames
        : MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES,
    );
    setH3TrimOverlap?.(rawSettings.trimOverlap !== false);
    const ltxContinuity = settings.ltxContinuity ?? rawSettings.ltxContinuity;
    setLtxGuideAssetIds?.(recipe.model === LTX23_CONTINUITY_MODEL && (ltxContinuity || videoWindows) &&
      Array.isArray(settings.sourceClipAssetIds) ? settings.sourceClipAssetIds : []);
    const continuity = ltxContinuity ?? settings.h3Continuity ?? rawSettings.h3Continuity;
    const recipeAssetId = ltxContinuity ? launchRequest.ltxRecipeAssetId : launchRequest.h3RecipeAssetId;
    const replace = ltxContinuity ? launchRequest.replaceLtxTake : launchRequest.replaceH3Take;
    setContinuityDraft?.(continuity && typeof continuity === "object" && !Array.isArray(continuity)
      ? {
          kind: nextMode === "extend_clip" ? "linked" : "capture",
          ...(ltxContinuity ? { family: "ltx" } : {}),
          settings: {
            ...(continuity.captureTailFrames != null ? { captureTailFrames: continuity.captureTailFrames } : {}),
            ...(continuity.overlapFrames != null ? { overlapFrames: continuity.overlapFrames } : {}),
            ...(continuity.regenerateFrames != null ? { regenerateFrames: continuity.regenerateFrames } : {}),
            ...(continuity.audioHoldFrames != null ? { audioHoldFrames: continuity.audioHoldFrames } : {}),
            ...(continuity.captureHeadFrames != null ? { captureHeadFrames: continuity.captureHeadFrames } : {}),
            ...(continuity.protection != null ? { protection: continuity.protection } : {}),
            ...(continuity.endAnchor != null ? { endAnchor: continuity.endAnchor } : {}),
            ...(continuity.scene != null ? { scene: continuity.scene } : {}),
            ...(replace ? { replacesAssetId: launchRequest.assetId } : {}),
          },
          ...(recipeAssetId ? {
            recipeIdentity: {
              assetId: recipeAssetId,
              sourceClipAssetId: settings.sourceClipAssetId ?? null,
              sceneAssetId: continuity.scene?.assetId ?? continuity.protection?.sceneAssetId ?? null,
              endAssetId: continuity.endAnchor?.assetId ?? null,
            },
          } : {}),
        }
      : null);
    setFitMode(settings.fitMode ?? "crop");
    setCharacterId(settings.characterId ?? "");
    setCharacterLookId(settings.characterLookId ?? "");
    setPersonTrackId(settings.personTrackId ?? "");
    setReplacementMode(settings.replacementMode ?? "face_only");

    // The recipe's resolution is authoritative, but seeding a source image would otherwise trip the
    // I2V aspect snap above and overwrite it. Point that snap's ref at the restored id so it reads
    // as "no change" — the same mechanism that preserves a restored snapshot's resolution.
    lastI2vAssetIdRef.current = sourceAssetIdFromRecipe || lastFrameAssetIdFromRecipe;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launchRequest?.id]);
}
