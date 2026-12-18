import { useEffect, useRef } from "react";
import { isFlux3ImageModel } from "../../modelEligibility.js";
import { isIdeogram46 } from "../../ideogram46.js";
import { reconcileLayoutReferences } from "../../flux3Layout.js";
import { normalizeImageMode } from "./imageModes.js";
import { nagDefaults } from "./samplingControls.js";

export function useImageLaunch({
  launchRequest, models, model, mode,
  sourceAssetId, selectedAsset, selectedAssetEditableSourceId, changeSourceAssetId,
  requestEditAspectSnap, setSelectedPoseIds, setWorkflowPoses, setPoseLibraryReplayOpen,
  setFaceRestore, setFlux3Layout, setFlux3ReferenceSlots, setOrderedCharacterReferences,
  setReferenceDimensionIntent, setNag, setMode, setCharacterId,
  setCharacterLookId, setReferenceAssetId, setModel, setReferenceAssetIds,
}) {
  const nonRecipeLaunchIdRef = useRef(null);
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
  }, [launchTargetPending, launchTargetsFlux3, launchRequest?.id, model, mode, sourceAssetId, setModel, setReferenceAssetIds, setFlux3ReferenceSlots]);
}
