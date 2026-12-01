// MiniMax-H3 RefMods in the web UI (SW-6056, SW-6057): the full creation recipe the Training
// Studio edits (the inference engine's RefModRecipe, field for field), the ordered inputs, masks and
// load caps, the plan wording, and the job/catalog predicates both studios share. The server owns
// every rule (crates/sceneworks-core/src/refmod/*, the engine recipe); these mirror its defaults and
// bounds only so the form can show and pre-check them — the API is the authority and refuses
// anything out of contract. GET /api/v1/ref-mod-options serves the same concepts and bounds.

// Upstream CONCEPT_TYPES, verbatim and in order, with upstream's own descriptions (the API serves
// the same list from the engine; this copy renders before it loads).
export const REFMOD_CONCEPT_TYPES = [
  { id: "generic", label: "Generic", description: "unspecified / mixed" },
  { id: "identity", label: "Identity", description: "a specific person/character — use mode=\"encode\" for this" },
  { id: "pose_motion", label: "Pose / motion", description: "a pose, dance, gesture, camera move" },
  { id: "clothing", label: "Clothing", description: "an outfit / garment, decoupled from who's wearing it" },
  { id: "background", label: "Background", description: "environment / set / location plate" },
  { id: "style", label: "Style", description: "look/grade/animation style, not a concrete subject" },
];

export const REFMOD_SHORT_EDGE = { min: 256, max: 2048, step: 64 };
export const REFMOD_MAX_TOKENS = { min: 0, max: 65536, step: 512 };
export const REFMOD_CANVAS = { min: 32, max: 4096, step: 32 };
export const REFMOD_POOL = { min: 2, max: 64, step: 2 };
export const REFMOD_LATENT_FRAMES = { min: 1, max: 16 };
export const REFMOD_REFINE_STEPS = { min: 0, max: 2000 };
export const REFMOD_REFINE_LR = { max: 1 };
export const REFMOD_MULTIPLIER = { min: 1, max: 10 };
export const REFMOD_MAX_TAGS = 32;
export const REFMOD_MAX_TAG_CHARS = 64;
export const REFMOD_MAX_INPUTS = 256;
export const REFMOD_LOAD_BOUNDS = {
  maxItems: { min: 1, max: 256 },
  maxFrames: { min: 2, max: 4800 },
  maxEdge: { min: 256, max: 4096, step: 64 },
};

export const REFMOD_METHODS = [
  ["encode", "Encode (full-resolution latent)"],
  ["pooled", "Pooled (training, no refinement)"],
  ["refined", "Refined (training + refinement)"],
];
export const REFMOD_FRAME_SNAPS = [
  ["causal4k1", "Causal 4k+1 (upstream node)"],
  ["none", "None (upstream CLI)"],
  ["clip17k5", "Clip 17k+5 (H3 reference node)"],
];
export const REFMOD_CROPS = [
  ["center", "Center crop"],
  ["stretch", "Stretch"],
];

// Upstream's folder-loader defaults.
export function defaultLoadOptions() {
  return { maxItems: 32, maxFrames: 240, maxEdge: 1024, gifFrames: "first" };
}

// The engine identity preset as an editable draft. Tags are typed comma-separated; the fixed canvas
// keeps its last size while "first source" is selected so switching back restores it.
export function identityPresetRecipe(name = "", description = "", tags = "") {
  return {
    name,
    description,
    conceptType: "identity",
    tags,
    mode: "encode",
    shortEdge: 1024,
    canvasKind: "firstSource",
    canvasWidth: 1024,
    canvasHeight: 1024,
    crop: "center",
    poolH: 16,
    poolW: 16,
    latentFrames: 16,
    frameSnap: "causal4k1",
    refineSteps: 0,
    refineLr: 0.02,
    multiplier: 1,
    maxTokens: 8192,
    dedupThreshold: 0.02,
    backgroundRetention: 0,
  };
}

// An API/engine recipe (a preset or a stored job recipe) as an editable draft.
export function draftFromRecipe(recipe = {}) {
  const base = identityPresetRecipe();
  const canvas = recipe.canvas ?? { kind: "firstSource" };
  return {
    ...base,
    ...Object.fromEntries(Object.entries(recipe).filter(([key]) => key in base)),
    tags: Array.isArray(recipe.tags) ? recipe.tags.join(", ") : base.tags,
    name: recipe.name ?? "",
    description: recipe.description ?? "",
    canvasKind: canvas.kind === "fixed" ? "fixed" : "firstSource",
    canvasWidth: canvas.kind === "fixed" ? canvas.width : base.canvasWidth,
    canvasHeight: canvas.kind === "fixed" ? canvas.height : base.canvasHeight,
  };
}

// The draft → the full engine recipe the API stores (every field, nothing left to a default).
export function recipeForApi(draft) {
  return {
    name: String(draft.name ?? "").trim(),
    description: String(draft.description ?? "").trim(),
    conceptType: draft.conceptType || "identity",
    tags: String(draft.tags ?? "")
      .split(",")
      .map((tag) => tag.trim())
      .filter(Boolean),
    mode: draft.mode === "training" ? "training" : "encode",
    shortEdge: Number(draft.shortEdge),
    canvas:
      draft.canvasKind === "fixed"
        ? { kind: "fixed", width: Number(draft.canvasWidth), height: Number(draft.canvasHeight) }
        : { kind: "firstSource" },
    crop: draft.crop,
    poolH: Number(draft.poolH),
    poolW: Number(draft.poolW),
    latentFrames: Number(draft.latentFrames),
    frameSnap: draft.frameSnap,
    refineSteps: Number(draft.refineSteps),
    refineLr: Number(draft.refineLr),
    multiplier: Number(draft.multiplier),
    maxTokens: Number(draft.maxTokens),
    dedupThreshold: Number(draft.dedupThreshold),
    backgroundRetention: Number(draft.backgroundRetention),
  };
}

// Upstream's three methods: encode, or training mode without ("pooled") / with ("refined") steps.
export function recipeMethod(draft) {
  if (draft.mode !== "training") return "encode";
  return Number(draft.refineSteps) > 0 ? "refined" : "pooled";
}

export function withMethod(draft, method) {
  if (method === "encode") return { ...draft, mode: "encode", refineSteps: 0 };
  if (method === "pooled") return { ...draft, mode: "training", refineSteps: 0, canvasKind: "firstSource" };
  const steps = Number(draft.refineSteps) > 0 ? draft.refineSteps : 500;
  return { ...draft, mode: "training", refineSteps: steps, canvasKind: "firstSource" };
}

function integerIn(value, { min, max, step }) {
  const number = Number(value);
  return Number.isInteger(number) && number >= min && number <= max && (!step || number % step === 0);
}

function unitInterval(value) {
  const number = Number(value);
  return Number.isFinite(number) && number >= 0 && number <= 1;
}

// Client pre-check of the recipe; returns a message or "" (the API re-checks everything).
export function recipeDraftError(draft) {
  if (!integerIn(draft.shortEdge, REFMOD_SHORT_EDGE)) {
    return `Short edge must be a multiple of ${REFMOD_SHORT_EDGE.step} between ${REFMOD_SHORT_EDGE.min} and ${REFMOD_SHORT_EDGE.max}.`;
  }
  if (!integerIn(draft.maxTokens, REFMOD_MAX_TOKENS)) {
    return `Token budget must be between ${REFMOD_MAX_TOKENS.min} (no budget) and ${REFMOD_MAX_TOKENS.max}.`;
  }
  if (draft.canvasKind === "fixed") {
    if (draft.mode === "training") return "A fixed canvas applies to encode mode only.";
    for (const side of [draft.canvasWidth, draft.canvasHeight]) {
      if (!integerIn(side, REFMOD_CANVAS)) {
        return `Canvas sides must be multiples of ${REFMOD_CANVAS.step} between ${REFMOD_CANVAS.min} and ${REFMOD_CANVAS.max}.`;
      }
    }
  }
  for (const [label, value] of [["Pool height", draft.poolH], ["Pool width", draft.poolW]]) {
    if (!integerIn(value, REFMOD_POOL)) {
      return `${label} must be an even number between ${REFMOD_POOL.min} and ${REFMOD_POOL.max}.`;
    }
  }
  if (!integerIn(draft.latentFrames, REFMOD_LATENT_FRAMES)) {
    return `Latent frames must be between ${REFMOD_LATENT_FRAMES.min} and ${REFMOD_LATENT_FRAMES.max}.`;
  }
  if (!integerIn(draft.refineSteps, REFMOD_REFINE_STEPS)) {
    return `Refinement steps must be between ${REFMOD_REFINE_STEPS.min} and ${REFMOD_REFINE_STEPS.max}.`;
  }
  const lr = Number(draft.refineLr);
  if (!Number.isFinite(lr) || lr <= 0 || lr > REFMOD_REFINE_LR.max) {
    return `Refinement learning rate must be above 0 and at most ${REFMOD_REFINE_LR.max}.`;
  }
  if (!integerIn(draft.multiplier, REFMOD_MULTIPLIER)) {
    return `Repetition must be between ${REFMOD_MULTIPLIER.min} and ${REFMOD_MULTIPLIER.max}.`;
  }
  if (!unitInterval(draft.dedupThreshold)) return "Near-duplicate threshold must be between 0 and 1.";
  if (!unitInterval(draft.backgroundRetention)) return "Background retention must be between 0 and 1.";
  const tags = recipeForApi(draft).tags;
  if (tags.length > REFMOD_MAX_TAGS) return `At most ${REFMOD_MAX_TAGS} tags.`;
  if (tags.some((tag) => tag.length > REFMOD_MAX_TAG_CHARS)) {
    return `Each tag must be at most ${REFMOD_MAX_TAG_CHARS} characters.`;
  }
  return "";
}

export function loadForApi(load) {
  return {
    maxItems: Number(load.maxItems),
    maxFrames: Number(load.maxFrames),
    maxEdge: Number(load.maxEdge),
    gifFrames: load.gifFrames === "all" ? "all" : "first",
  };
}

export function loadDraftError(load) {
  if (!integerIn(load.maxItems, REFMOD_LOAD_BOUNDS.maxItems)) return "Folder max items must be between 1 and 256.";
  if (!integerIn(load.maxFrames, REFMOD_LOAD_BOUNDS.maxFrames)) return "Max frames per video must be between 2 and 4800.";
  if (!integerIn(load.maxEdge, REFMOD_LOAD_BOUNDS.maxEdge)) {
    return "Max edge must be a multiple of 64 between 256 and 4096.";
  }
  return "";
}

// One ordered input as the API takes it.
export function inputForApi(input) {
  if (input.kind === "dataset") return { kind: "dataset", datasetId: input.datasetId };
  if (input.kind === "folder") return { kind: "folder", path: input.path };
  return { kind: "asset", assetId: input.assetId };
}

export function maskForApi(mask) {
  if (mask?.kind === "broadcast" && mask.assetId) return { kind: "broadcast", assetId: mask.assetId };
  if (mask?.kind === "perSource" && mask.assetIds?.length) return { kind: "perSource", assetIds: mask.assetIds };
  if (mask?.kind === "datasetSubjectMasks") return { kind: "datasetSubjectMasks" };
  return undefined;
}

// The creation body shared by preview and job submission.
export function creationBody({ inputs, mask, load, draft, scope }) {
  const body = { inputs: inputs.map(inputForApi), load: loadForApi(load), recipe: recipeForApi(draft) };
  const apiMask = maskForApi(mask);
  if (apiMask) body.mask = apiMask;
  // SW-6058: the library the RefMod is saved to; global (the default) is omitted.
  if (scope === "project") body.scope = "project";
  return body;
}

// The preview request: the creation body without the text fields that cannot change the plan (name,
// description, SceneWorks tags), so typing them does not re-probe every source. The plan's written
// tags are then the auto tags; the form appends the typed tags (`writtenTags`).
export function previewBody({ inputs, mask, load, draft }) {
  return creationBody({ inputs, mask, load, draft: { ...draft, name: "", description: "", tags: "" } });
}

// The tags the RefMod will carry: the plan's auto tags, then the typed SceneWorks tags.
export function writtenTags(plan, draft) {
  return [...(plan?.tags ?? []), ...recipeForApi(draft).tags];
}

// One line describing the server's plan.
export function describePlan(plan, { exact = plan?.exact } = {}) {
  if (!plan) return "";
  const [, t, h, w] = plan.latentShape ?? [];
  const frames = `${t} latent frame${t === 1 ? "" : "s"} at ${h}×${w}`;
  const bound = exact ? "" : " (upper bound)";
  return `≈ ${Number(plan.estimatedTokens).toLocaleString()} tokens${bound} — ${frames}, ${Number(
    plan.tokensPerFrame,
  ).toLocaleString()} tokens per frame, budget ${
    Number(plan.recipe?.maxTokens) === 0 ? "off" : Number(plan.tokenBudget).toLocaleString()
  }`;
}

// One line per planned source: what is encoded from it.
export function describePlannedSource(source) {
  const frames = source.frameIndices?.length ?? 1;
  const fit =
    source.fit === "centerCrop" && source.crop
      ? `center-crop ${source.crop.width}×${source.crop.height}`
      : source.fit === "stretch"
        ? "stretched"
        : "own size";
  const upscale = source.minSizeUpscaled ? ", upscaled to the 320 px floor" : "";
  return `${source.kind === "video" ? `${frames} frame${frames === 1 ? "" : "s"}` : "still"} → ${fit} → ${
    source.pixelWidth
  }×${source.pixelHeight}${upscale}; latent ${source.storedLatent?.join("×")}`;
}

// The actual result a completed RefMod records (the extractor's record), else its stored facts.
export function describeRefModResult(refMod) {
  const shape = refMod?.extraction?.latentShape;
  const tokens = refMod?.extraction?.tokens ?? refMod?.tokenCount;
  const parts = [];
  if (Array.isArray(shape)) parts.push(`latent ${shape.slice(1).join("×")}`);
  if (Number.isFinite(tokens)) parts.push(`${tokens.toLocaleString()} tokens`);
  return parts.join(" · ");
}

export function isRefModJob(job) {
  return job?.type === "ref_mod_create" || job?.type === "ref_mod_batch_create";
}

export function isRefModBatchJob(job) {
  return job?.type === "ref_mod_batch_create";
}

// Changes whenever a RefMod creation or download-import job completes — or a batch ends any way
// (a canceled or failed batch keeps the RefMods it finished) — so catalog views refetch after
// registration.
export function completedRefModJobsKey(jobs) {
  return (jobs ?? [])
    .filter(
      (job) =>
        ((isRefModJob(job) || job?.type === "ref_mod_import") && job.status === "completed") ||
        (isRefModBatchJob(job) && ["failed", "canceled", "interrupted"].includes(job.status)),
    )
    .map((job) => job.id)
    .sort()
    .join(",");
}

// ---- batch creation (SW-6061) -----------------------------------------------------------------

export const REFMOD_BATCH_MAX_ITEMS = 64;

// The batch request shared by preview and submission: the selected datasets (each with its own
// name, the dataset's when blank), and the mask, load caps, recipe and library every item shares.
// A per-source mask cannot apply across datasets, so it is never sent.
export function batchBody({ items, mask, load, draft, scope }) {
  const body = {
    items: (items ?? []).map(({ datasetId, name }) => {
      const item = { datasetId };
      if (name?.trim()) item.name = name.trim();
      return item;
    }),
    load: loadForApi(load),
    recipe: { ...recipeForApi(draft), name: "" },
  };
  const apiMask = mask?.kind === "perSource" ? undefined : maskForApi(mask);
  if (apiMask) body.mask = apiMask;
  if (scope === "project") body.scope = "project";
  return body;
}

// The batch preview request: names, description and tags cannot change a plan.
export function batchPreviewBody({ items, mask, load, draft }) {
  return batchBody({
    items: (items ?? []).map(({ datasetId }) => ({ datasetId })),
    mask,
    load,
    draft: { ...draft, description: "", tags: "" },
  });
}

// What a batch can run: every item must plan.
export function batchPreviewError(preview) {
  const refused = (preview?.items ?? []).filter((item) => item.status === "refused");
  if (!refused.length) return "";
  return `${refused.length} dataset${refused.length === 1 ? "" : "s"} cannot be made into a RefMod — remove ${
    refused.length === 1 ? "it" : "them"
  } to continue.`;
}

const BATCH_ITEM_LABELS = {
  pending: "Waiting",
  running: "Running",
  succeeded: "Created",
  failed: "Failed",
  canceled: "Canceled",
  interrupted: "Interrupted",
};

export function describeBatchItemStatus(item) {
  const label = BATCH_ITEM_LABELS[item?.status] ?? item?.status ?? "Waiting";
  if (item?.status === "running" && Number.isFinite(item.progress)) {
    return `${label} · ${Math.round(item.progress * 100)}%`;
  }
  if (item?.status === "succeeded" && item.reused) return `${label} (kept from an earlier attempt)`;
  return label;
}

// The counts a batch's item list shows in its header.
export function batchItemCounts(items) {
  const counts = { total: 0, succeeded: 0, failed: 0, running: 0, pending: 0, canceled: 0 };
  for (const item of items ?? []) {
    counts.total += 1;
    if (item.status === "interrupted") counts.canceled += 1;
    else if (item.status in counts) counts[item.status] += 1;
  }
  return counts;
}

// ---- portable RefMods (SW-6058) ---------------------------------------------------------------

// The engine's RefMod file bound (`REFMOD_MAX_FILE_BYTES`, 32 MiB) and the legacy sidecar bound.
export const REFMOD_MAX_IMPORT_BYTES = 32 * 1024 * 1024;
export const REFMOD_MAX_SIDECAR_BYTES = 1024 * 1024;

const extensionOf = (name) => String(name ?? "").split(".").pop().toLowerCase();
const stemOf = (name) => String(name ?? "").replace(/\.[^.]*$/, "");

// The multipart body of POST /api/v1/ref-mods/import (or …/relink): every `.safetensors` as a
// `file`, each legacy `<stem>.json` as the `sidecar` of its `<stem>.safetensors`. A file over the
// RefMod bound (a ~150 MB RefLoRA bundle, a model) or an unpaired sidecar is refused here, before
// uploading, with the server's reason; the server still validates everything it receives.
export function refModImportForm(files, { name = "", scope = "", projectId = "" } = {}) {
  const list = [...(files ?? [])];
  const refused = [];
  const form = new FormData();
  const stems = new Set(
    list.filter((file) => extensionOf(file.name) === "safetensors").map((file) => stemOf(file.name)),
  );
  let accepted = 0;
  for (const file of list) {
    const extension = extensionOf(file.name);
    if (extension === "safetensors") {
      if (file.size > REFMOD_MAX_IMPORT_BYTES) {
        refused.push({
          fileName: file.name,
          error:
            "Larger than the 32 MiB RefMod bound. A RefMod is a single small latent; a RefLoRA bundle " +
            "(a ~150 MB LoRA plus RefMods) is not one — import its standalone _refmod.safetensors file.",
        });
        continue;
      }
      form.append("file", file, file.name);
      accepted += 1;
    } else if (extension === "json") {
      if (!stems.has(stemOf(file.name))) {
        refused.push({ fileName: file.name, error: "A legacy sidecar needs its <stem>.safetensors in the same import." });
      } else if (file.size > REFMOD_MAX_SIDECAR_BYTES) {
        refused.push({ fileName: file.name, error: "Larger than the 1 MiB bound for RefMod metadata." });
      } else {
        form.append("sidecar", file, file.name);
      }
    } else {
      refused.push({ fileName: file.name, error: "Not a RefMod: choose .safetensors files (and legacy .json sidecars)." });
    }
  }
  if (name.trim() && accepted === 1) form.append("name", name.trim());
  if (scope === "project" && projectId) {
    form.append("scope", "project");
    form.append("projectId", projectId);
  }
  return { form, accepted, refused };
}

// `installState` → what the catalog shows. Only an installed RefMod can be selected or rendered.
export function refModAvailability(refMod) {
  switch (refMod?.installState) {
    case "installed":
      return { usable: true, label: "", message: "" };
    case "stale":
      return {
        usable: false,
        label: "Changed on disk",
        message:
          refMod.artifactState?.message ?? "The saved file changed since it was saved; relink it or remove it.",
      };
    default:
      return {
        usable: false,
        label: "Missing file",
        message:
          refMod?.artifactState?.message ?? "The saved file was removed or moved; relink it or remove it.",
      };
  }
}

export function isRefModUsable(refMod) {
  return refModAvailability(refMod).usable;
}

// `mode`, with the legacy spelling the file was written with (`pooled` → training).
export function describeRefModMode(refMod) {
  if (!refMod?.mode) return "";
  return refMod.modeAlias ? `${refMod.mode} (written as “${refMod.modeAlias}”)` : refMod.mode;
}

// The download name of an export: the server's `exportFileName`, or its legacy sidecar name.
export function refModExportFileName(refMod, { sidecar = false } = {}) {
  const base = refMod?.exportFileName ?? `${refMod?.name || refMod?.id || "refmod"}.safetensors`;
  return sidecar ? base.replace(/\.safetensors$/i, ".json") : base;
}

// The JSON import body for the download sources (SW-6058): explicit files of a Hugging Face repo
// (one per line or comma — never a whole repo) or one URL, into the chosen library.
export function remoteImportBody({ kind, repo = "", revision = "", files = "", url = "", scope = "", projectId = "" }) {
  const source =
    kind === "hf"
      ? {
          repo: repo.trim(),
          files: files
            .split(/[\n,]/)
            .map((file) => file.trim())
            .filter(Boolean),
          ...(revision.trim() ? { revision: revision.trim() } : {}),
        }
      : { sourceUrl: url.trim() };
  const body = { sources: [source] };
  if (scope === "project" && projectId) {
    body.scope = "project";
    body.projectId = projectId;
  }
  return body;
}

// What is wrong with a download-import form before it is sent, or "".
export function remoteImportError({ kind, repo = "", files = "", url = "" }) {
  if (kind === "hf") {
    if (!/^[^/\s]+\/[^/\s]+$/.test(repo.trim())) return "Enter a Hugging Face repo as owner/name.";
    const list = files.split(/[\n,]/).map((file) => file.trim()).filter(Boolean);
    if (!list.length) return "List the repo's .safetensors RefMod files (whole-repo downloads are not supported).";
    const bad = list.find((file) => !file.toLowerCase().endsWith(".safetensors"));
    if (bad) return `${bad} is not a .safetensors file; list RefMod files (sidecars are fetched automatically).`;
    return "";
  }
  if (!/^https?:\/\/\S+\.safetensors(\?\S*)?$/i.test(url.trim())) return "Enter the URL of one .safetensors RefMod file.";
  return "";
}
