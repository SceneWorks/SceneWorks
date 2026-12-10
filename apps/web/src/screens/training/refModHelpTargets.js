// The RefMods guide section each RefMod field's (i) links to with "Learn more" (SW-7502), keyed
// like RefModPanel's field help. RefModField passes the target to InfoTip; the help integrity
// test checks that every target here names a real section of docs/refmods.md.
export const REFMOD_HELP_TARGETS = {
  concept: "refmods-guide#concept-description-and-tags",
  description: "refmods-guide#concept-description-and-tags",
  tags: "refmods-guide#concept-description-and-tags",
  method: "refmods-guide#method-encode-pooled-or-refined",
  shortEdge: "refmods-guide#short-edge-canvas-and-fit",
  maxTokens: "refmods-guide#token-budget-and-fitting",
  multiplier: "refmods-guide#repetition",
  latentFrames: "refmods-guide#video-frames",
  frameSnap: "refmods-guide#video-frames",
  dedupThreshold: "refmods-guide#token-budget-and-fitting",
  backgroundRetention: "refmods-guide#subject-masks",
  pool: "refmods-guide#pool-grid-and-refinement-training-mode",
  refineSteps: "refmods-guide#pool-grid-and-refinement-training-mode",
  refineLr: "refmods-guide#pool-grid-and-refinement-training-mode",
  canvas: "refmods-guide#short-edge-canvas-and-fit",
  crop: "refmods-guide#short-edge-canvas-and-fit",
  mask: "refmods-guide#subject-masks",
  preset: "refmods-guide#presets",
  maxItems: "refmods-guide#loading-caps",
  maxFrames: "refmods-guide#loading-caps",
  maxEdge: "refmods-guide#loading-caps",
  gifFrames: "refmods-guide#loading-caps",
};
