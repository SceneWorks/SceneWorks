import { useEffect, useRef } from "react";
import { useStudioLaunchOnce } from "../../hooks/useStudioLaunchOnce.js";
import { isFlux3ImageModel } from "../../modelEligibility.js";
import { isIdeogram46 } from "../../ideogram46.js";
import { reconcileLayoutReferences } from "../../flux3Layout.js";
import { normalizeImageMode } from "./imageModes.js";
import { nagDefaults } from "./samplingControls.js";

export function useImageLaunch({
  launchRequest, models, model, mode, preferencesHydrated = true,
  sourceAssetId, selectedAsset, selectedAssetEditableSourceId, changeSourceAssetId,
  requestEditAspectSnap, setSelectedPoseIds, setWorkflowPoses, setPoseLibraryReplayOpen,
  setFaceRestore, setFlux3Layout, setFlux3ReferenceSlots, setOrderedCharacterReferences,
  setReferenceDimensionIntent, setNag, setMode, setCharacterId,
  setCharacterLookId, setReferenceAssetId, setModel, setReferenceAssetIds,
}) {
  // Derived outside the launch effect so a catalog refresh cannot re-fire the launch. The
  // launch's model can name an id the catalog has not delivered yet: the FLUX.3 reference binding
  // then stays pending (see the effect after the launch effect) and applies only if the model
  // resolves to a FLUX.3 image model.
  const launchTargetId = launchRequest?.model ?? model;
  const launchTargetModel = models.find((entry) => entry.id === launchTargetId);
  const launchTargetsFlux3 = isFlux3ImageModel(launchTargetModel);
  const launchTargetPending = Boolean(launchTargetId) && !launchTargetModel;
  const pendingFlux3Binding = useRef(null);
  const isNonRecipeImageLaunch = (launch) => launch.view === "Image" &&
    !launch.recipe && !launch.promptBatch && !launch.refModId;
  useStudioLaunchOnce(launchRequest, isNonRecipeImageLaunch, () => {
    // Workflow pose/layout records belong to the recipe that created them. A different launch
    // clears them once; reselecting an asset or opening Prompt Builder must not erase user edits.
    setSelectedPoseIds([]);
    setWorkflowPoses([]);
    setPoseLibraryReplayOpen(false);
    setFaceRestore(false);
    setFlux3Layout({ version: 1, boxes: [] });
    setFlux3ReferenceSlots([]);
    setOrderedCharacterReferences(false);
    setReferenceDimensionIntent(null);
    setNag(nagDefaults());
    pendingFlux3Binding.current = null;
  }, { consumer: "image-launch-reset", ready: preferencesHydrated });
  const readyToApply = Boolean(launchRequest?.characterId || (
    launchRequest?.assetId && launchRequest.assetId === selectedAsset?.id &&
    (launchRequest.mode !== "edit_image" || selectedAssetEditableSourceId)
  ));
  useStudioLaunchOnce(launchRequest, isNonRecipeImageLaunch, () => {
    if (launchRequest.characterId) {
      setMode(normalizeImageMode(launchRequest.mode ?? "character_image"));
      setCharacterId(launchRequest.characterId);
      setCharacterLookId(launchRequest.lookId ?? "");
      if (launchRequest.referenceAssetId) {
        setReferenceAssetId(launchRequest.referenceAssetId);
      }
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
    // The pending binding below finishes the loading-catalog case without re-running the launch.
  }, { consumer: "image-launch-apply", ready: preferencesHydrated && readyToApply });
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
  }, [launchTargetPending, launchTargetsFlux3, launchRequest?.id, model, mode, sourceAssetId, setModel, setReferenceAssetIds, setFlux3ReferenceSlots]);
}
