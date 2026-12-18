import { ltxSavedContinuity, LTX23_CONTINUITY_MODEL } from "./ltxContinuity.js";
import { minimaxH3ContinuationModel, minimaxH3SavedContinuity } from "./minimaxH3Composition.js";

export function savedLinkedContinuity(asset) {
  return ltxSavedContinuity(asset) ?? minimaxH3SavedContinuity(asset);
}

export function linkedContinuationModel(asset) {
  return asset?.type === "video" && ltxSavedContinuity(asset)
    ? LTX23_CONTINUITY_MODEL
    : minimaxH3ContinuationModel(asset);
}
