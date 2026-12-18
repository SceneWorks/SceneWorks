import { defaultVideoModelIdFor } from "./videoTierHelpers.js";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  availableModels,
  downloadOffersFor,
  gatingActive,
  videoModelServesMode,
  videoModelUsable,
} from "../../modelEligibility.js";

// Extracted from VideoStudio along its existing concern boundary.
export function useVideoModelSelection({
  videoModels,
  saved,
  recipeModelNotice = "",
  setRecipeModelNotice,
  setRecipeTierRequest,
  macCapabilities,
  models,
  jobs
}) {
  // Prefer the catalog-recommended video model (LTX-2.3 is recommended; LTX-2.5 is opt-in).
  const defaultVideoModelId = defaultVideoModelIdFor(videoModels);

  const [model, setModel] = useState(saved.model ?? defaultVideoModelId);

  const [expectedImportedModelRef, setExpectedImportedModelRef] = useState(saved.expectedImportedModelRef ?? null);

  // sc-26691: the MiniMax-H3 reference-sizing knobs a replayed H3 recipe recorded (the studio has
  // no control for them). Replay-only state, like the imported identity above.
  const [replayReferenceResize, setReplayReferenceResize] = useState(null);

  // Every USER model picker must retire replay-only state. Automatic catalog/mode/recipe snaps use
  // the raw state setter below and preserve the replay while its target model becomes active.
  const setUserModel = useCallback((nextModel) => {
    setRecipeModelNotice("");
    setRecipeTierRequest(null);
    setExpectedImportedModelRef(null);
    setReplayReferenceResize(null);
    setModel(nextModel);
  }, [setRecipeModelNotice, setRecipeTierRequest]);

  // Served platform availability: hide whole models with no lane on the active backend and snap
  // off one if selected. Inert pre-load and in observe mode.
  const macVideoModels = useMemo(
    () => availableModels(videoModels, macCapabilities),
    [videoModels, macCapabilities],
  );

  // A replayed recipe's unavailable model (SW-7541) is the one exception: catalog removal must not
  // silently run saved work on a different model, so it stays until the user picks a replacement.
  const preservedRecipeModel = Boolean(recipeModelNotice) && model === recipeModelNotice;

  useEffect(() => {
    if (preservedRecipeModel) return;
    if (macVideoModels.length && !macVideoModels.some((item) => item.id === model)) {
      setModel(defaultVideoModelIdFor(macVideoModels));
    }
  }, [macVideoModels, model, preservedRecipeModel]);

  const selectedModel =
    videoModels.find((item) => item.id === (model || defaultVideoModelId)) ?? videoModels[0];

  // Imported catalog entries carry their explicit task partition; an id prefix/family alone
  // cannot prove FL2VA support (Ref2VA shares the same architecture).
  // An IMPORTED H3 partition that serves a last-only request (sc-26687). Stock `minimax_h3` is
  // deliberately NOT in this set: an ambient first frame is part of the shipped stock behaviour
  // for that model, and changing it here would alter an existing model rather than fix the
  // import platform this epic is about.
  const importedLastOnlyModel = (entry) => Boolean(
    entry?.family === "minimax-h3" && entry?.baseModel === "minimax_h3" &&
    entry?.importSourceShape === "transformer_directory" &&
    Boolean(entry?.importPlan?.checkpointId?.trim?.()) &&
    ["fl2va", "hybrid"].includes(entry?.minimaxH3Partition) &&
    entry?.capabilities?.includes("image_to_video")
  );

  // The stock partition's verdict is the API-served `supportsLastOnlyImageToVideo`
  // (`h3_keyframes::accepts_last_only_resolved_image_to_video`), not a web id check (SW-7032).
  const supportsLastOnly = (entry) =>
    entry?.supportsLastOnlyImageToVideo === true || importedLastOnlyModel(entry);

  const acceptsLastOnly = supportsLastOnly(selectedModel);

  // Whether an ambient first frame must be withheld from this model's request (sc-26687).
  // IMPORTED H3 partitions only; stock `minimax_h3` keeps its shipped behaviour.
  const importedLastOnly = importedLastOnlyModel(selectedModel);

  // Models gated on the selected tab, not tabs on the selected model (sc-5716). "Serves" is the
  // SHARED `videoModelServesMode` from modelEligibility.js.
  const platformGating = gatingActive(macCapabilities);

  const modelsForMode = (value) =>
    macVideoModels.filter((item) => videoModelServesMode(item, value, macCapabilities));

  // Model-availability gate (sc-5947): when the user has no PLATFORM-available video model at all,
  // show recommended video-model downloads instead of the studio. `ready` matches the picker; offers
  // come from the full catalog via videoModelUsable, recommended-first.
  const modelReady = macVideoModels.length > 0;

  const modelOffers = useMemo(
    () => downloadOffersFor(models, videoModelUsable, macCapabilities),
    [models, macCapabilities],
  );

  const modelDownloadJobs = useMemo(
    () => (jobs ?? []).filter((job) => job.type === "model_download"),
    [jobs],
  );
  return { defaultVideoModelId, model, setModel, preservedRecipeModel, expectedImportedModelRef, setExpectedImportedModelRef, replayReferenceResize, setReplayReferenceResize, setUserModel, macVideoModels, selectedModel, supportsLastOnly, acceptsLastOnly, importedLastOnly, platformGating, modelsForMode, modelReady, modelOffers, modelDownloadJobs };
}
