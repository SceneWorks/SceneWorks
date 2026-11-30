// MiniMax-H3 RefMods in the web UI (SW-6056): the creation recipe the Training Studio edits, the
// token-preview wording, and the job/catalog predicates both studios share. The server owns every
// rule (crates/sceneworks-core/src/refmod.rs); these mirror its defaults and bounds only so the form
// can show and pre-check them — the API is the authority and refuses anything out of contract.

// Upstream CONCEPT_TYPES, verbatim and in order.
export const REFMOD_CONCEPT_TYPES = [
  ["generic", "Generic"],
  ["identity", "Identity"],
  ["pose_motion", "Pose / motion"],
  ["clothing", "Clothing"],
  ["background", "Background"],
  ["style", "Style"],
];

export const REFMOD_SHORT_EDGE = { min: 256, max: 2048, step: 64 };
export const REFMOD_MAX_TOKENS = { min: 0, max: 65536, step: 512 };
export const REFMOD_MAX_SOURCE_IMAGES = 64;

// The community identity preset: encode mode, identity concept, short edge 1024, 8192 tokens.
export function identityPresetRecipe(name = "", description = "", tags = "") {
  return {
    name,
    description,
    conceptType: "identity",
    tags,
    shortEdge: 1024,
    maxTokens: 8192,
  };
}

// The editable recipe draft → the API recipe. Tags are typed comma-separated.
export function recipeForApi(draft) {
  return {
    mode: "encode",
    name: String(draft.name ?? "").trim(),
    description: String(draft.description ?? "").trim(),
    conceptType: draft.conceptType || "identity",
    tags: String(draft.tags ?? "")
      .split(",")
      .map((tag) => tag.trim())
      .filter(Boolean),
    shortEdge: Number(draft.shortEdge),
    maxTokens: Number(draft.maxTokens),
  };
}

// Client pre-check of the recipe; returns a message or "" (the API re-checks everything).
export function recipeDraftError(draft) {
  const shortEdge = Number(draft.shortEdge);
  if (
    !Number.isInteger(shortEdge) ||
    shortEdge < REFMOD_SHORT_EDGE.min ||
    shortEdge > REFMOD_SHORT_EDGE.max ||
    shortEdge % REFMOD_SHORT_EDGE.step !== 0
  ) {
    return `Short edge must be a multiple of ${REFMOD_SHORT_EDGE.step} between ${REFMOD_SHORT_EDGE.min} and ${REFMOD_SHORT_EDGE.max}.`;
  }
  const maxTokens = Number(draft.maxTokens);
  if (!Number.isInteger(maxTokens) || maxTokens < REFMOD_MAX_TOKENS.min || maxTokens > REFMOD_MAX_TOKENS.max) {
    return `Token budget must be between ${REFMOD_MAX_TOKENS.min} (no budget) and ${REFMOD_MAX_TOKENS.max}.`;
  }
  return "";
}

// One line describing the server's geometry-only token preview.
export function describeTokenPreview(preview) {
  if (!preview) return "";
  const frames =
    preview.fittedFrames < preview.frames
      ? `${preview.fittedFrames} of ${preview.frames} frames`
      : `${preview.frames} frame${preview.frames === 1 ? "" : "s"}`;
  return `≈ ${preview.expectedTokens.toLocaleString()} tokens — ${frames} × ${preview.tokensPerFrame.toLocaleString()} tokens at ${preview.frameWidth}×${preview.frameHeight}`;
}

export function isRefModJob(job) {
  return job?.type === "ref_mod_create";
}

// Changes whenever a RefMod job completes, so catalog views refetch after registration.
export function completedRefModJobsKey(jobs) {
  return (jobs ?? [])
    .filter((job) => isRefModJob(job) && job.status === "completed")
    .map((job) => job.id)
    .sort()
    .join(",");
}
