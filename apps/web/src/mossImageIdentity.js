// Live catalog checks derive strictly from served ModelSpec metadata (`family` / `type` /
// `adapter`), never from model id literals (OPT-2 / APP-3).
export function isMossImageCatalogEntry(model) {
  if (!model || typeof model !== "object") return false;
  if (model.family === "moss_image" && (model.type === undefined || model.type === "image")) {
    return true;
  }
  if (typeof model.adapter === "string" && model.adapter.startsWith("moss_image")) {
    return true;
  }
  return false;
}

// Offline/persisted recipe replay protocol identity when only a recorded model id string or
// bound checkpoint `policyModel` exists without a full live catalog ModelSpec row.
const REPLAY_MOSS_IMAGE_POLICY_IDS = new Set(["moss_image_base", "moss_image_sft"]);

// Imported models preserve their identity while reusing a declared base's request policy.
export const modelPolicyId = (model) =>
  typeof model === "object" && model !== null
    ? model.policyModel ?? model.id
    : model;

export function isMossImageReplayId(model) {
  if (typeof model === "string") return REPLAY_MOSS_IMAGE_POLICY_IDS.has(model);
  if (model && typeof model === "object" && typeof model.policyModel === "string") {
    return REPLAY_MOSS_IMAGE_POLICY_IDS.has(model.policyModel);
  }
  return false;
}

export function isMossImage(model) {
  if (model && typeof model === "object") {
    if (isMossImageCatalogEntry(model)) return true;
    return isMossImageReplayId(model);
  }
  return isMossImageReplayId(model);
}

export const isMossEdit = (model, mode) => isMossImage(model) && mode === "edit_image";
