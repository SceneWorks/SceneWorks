import { formatTierBytes } from "./formatting.js";
import { irisObjective, IRIS_TRAINING_TARGET_ID } from "./training/irisOptions.js";

// Resolve which tier of a model's catalog entry is its LoRA-TRAINING base (sc-8966). Pure +
// unit-testable, deliberately separate from TrainingStudio.jsx (mirrors quantTier.js) so the
// readiness gate + install offer share one source of truth.
//
// A quant-matrix base can ship MLX *inference* tiers (q4/q8/bf16) AND, independently, a base used for
// LoRA training. The training base is NOT always the same artifact a user installed for generation:
//   1. A dedicated flat-diffusers `training` variant — the LoRA
//      trainer loads THIS, not the packed MLX inference tiers. It tracks its own per-variant install
//      state (sc-8508), so a user can have q4 installed for gen while the training base is absent.
//   2. Otherwise the DENSE `bf16` tier (Krea 2 Raw quant-matrix re-host, epic 9992): generation may
//      have installed only the q8 default, but training needs full-precision weights.
//   3. LTX is the packed-training exception: both native trainers run QLoRA directly from the
//      selected `q4` variant (2.3 uses `q4/` plus sibling `gemma/`; 2.5 trains on `dev/q4/` with
//      its self-contained Gemma-4 encoder).
//   4. Otherwise undefined — a non-matrix base (z-image / sdxl) trains on its single default tier.
export function trainingBaseTier(base) {
  const variants = base?.variants;
  if (!Array.isArray(variants)) {
    return undefined;
  }
  // `training` wins over `bf16`: a base with both trains on the flat-diffusers training base,
  // never the bf16 inference tier.
  if (variants.some((variant) => variant?.variant === "training")) {
    return "training";
  }
  if (base?.family === "ltx-video" && variants.some((variant) => variant?.variant === "q4")) {
    return "q4";
  }
  if (variants.some((variant) => variant?.variant === "bf16")) {
    return "bf16";
  }
  return undefined;
}

// The install state of the tier LoRA training actually needs. For a matrix base whose training tier is
// a `training`/`bf16` variant, this is that tier's OWN per-variant `installState` (sc-8508) — so a model
// with q4 installed but the training base missing correctly reads "missing" rather than the top-level
// default-tier state (the sc-8966 bug: the Training Studio said "ready", then the submit failed
// server-side because the training variant wasn't cached). A non-matrix base falls back to the model-level
// `installState`.
export function trainingBaseState(base) {
  const tier = trainingBaseTier(base);
  if (tier) {
    return (
      base?.variants?.find((variant) => variant?.variant === tier)?.installState ?? "missing"
    );
  }
  return base?.installState;
}

// The currently selected target may have a training-ready source even when the generation
// default is missing, or vice versa. Prefer the API's shared training admission verdict.
export function missingTrainingBase(base, target, requestedTier = "auto") {
  if (!base || !target) return null;
  const variants = base.variants ?? [];
  const selectableTiers = target.limits?.baseTiers ?? [];
  let tier = trainingBaseTier(base);
  if (selectableTiers.length) {
    // Targets such as MiniMax-H3 Image can train over the explicitly chosen or densest installed tier.
    const tiers = ["bf16", "q8", "q4"].filter((key) => selectableTiers.includes(key));
    if (requestedTier && requestedTier !== "auto") {
      tier = requestedTier;
    } else if (variants.some((row) => tiers.includes(row.variant) && row.installState === "installed")) {
      return null;
    } else {
      tier = tiers.find((key) => variants.some((row) => row.variant === key)) ?? tier;
    }
  }
  const variant = variants.find((row) => row.variant === tier);
  const status = base.trainingBaseStatuses?.[target.id];
  const installState = tier ? variant?.installState ?? "missing" : base.installState;
  if (status?.state === "ready" || (!status?.state && installState !== "missing" && installState !== "pending" && installState !== "derivationPending")) {
    return null;
  }
  const name = base.name ?? base.id;
  const installedForGeneration = status?.state === "tierMissing" ||
    (tier && variants.some((row) => row.variant !== tier && row.installState === "installed"));
  const tierLabel = tier ? `the ${tier} tier` : "the base model";
  const message = status?.state === "coRequisiteMissing" ? status.detail
    : installedForGeneration
      ? `${name} is installed for generation. Training needs ${tierLabel}.`
      : `Install ${name}${tier ? ` (${tier} tier)` : ""} before starting training.`;
  const size = variant?.downloadSizeBytes ?? variant?.footprint?.diskSizeBytes;
  return {
    model: {
      ...base,
      ...(Number.isFinite(size) && size > 0 ? { downloadSizeLabel: formatTierBytes(size), downloadSizeEstimated: false } :
        tier ? { downloadSizeLabel: "Size unavailable", downloadSizeEstimated: false } : {}),
    },
    tier,
    message,
    downloadable: installState !== "pending",
  };
}


// Iris depth may start from the generation backbone. The server projects the same alternate
// resource probe that submission uses (the text encoder or an installed empty-prompt export).
export function missingSelectedTrainingBase(models, target, configDraft) {
  const base = models.find((model) => model.id === target?.baseModel);
  if (irisObjective(target) !== "depth" || configDraft.depthInit !== "parent") {
    return missingTrainingBase(base, target, configDraft.baseTier);
  }
  const status = base?.trainingBaseStatuses?.[target.id]?.depthParent;
  if (status?.state === "ready") return null;
  const generation = models.find((model) => model.id === "iris_3b");
  if (!generation) return null;
  if (status) {
    return missingTrainingBase({ ...generation, trainingBaseStatuses: { [target.id]: status } }, target);
  }
  // Older catalogs expose only the generation model's install state.
  return missingTrainingBase(generation, { id: IRIS_TRAINING_TARGET_ID });
}
