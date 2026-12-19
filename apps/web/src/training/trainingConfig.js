// Training target/preset config helpers + label maps (sc-4199). Extracted
// verbatim from TrainingStudio.jsx: the option/label lookup tables, the
// preset selection helpers, and the two pure config builders the screen used to
// bury — configDraftFromTarget (target/preset → form draft) and
// trainingConfigSnapshot (form draft → worker payload). No React, no app state.

import { issue } from "../validation/issues.js";
import { editPairDatasetIssues, trainingTargetReferenceCap } from "./datasetHelpers.js";
import {
  asText,
  compactObject,
  normalizeTrainingAdapterVersion,
  numberFromDraft,
  numericDraft,
} from "./drafts.js";
import {
  irisDraftFromDefaults,
  irisOptionsSnapshot,
  irisRequestKeys,
  irisUpstreamPromptsOn,
  irisObjective,
  irisValidation,
} from "./irisOptions.js";
import {
  IRIS_TASK_BAG_KEYS,
  IRIS_TASK_SPECS,
  irisDepthResolution,
  irisTaskBagOf,
  irisTaskOptionsSnapshot,
  irisTaskRequestKeys,
  irisTaskValidation,
} from "./irisTaskOptions.js";

// Advanced keys a depth / restoration run refuses when present (previews are dataset items, no
// prompt or sampler; the depth run is a full fine-tune).
const IRIS_TASK_UNREAD_KEYS = [
  "samplePrompts", "sampleSteps", "sampleGuidanceScale", "sampleCount", "timestepType", "timestepBias", "loraTargetModules", "captionDropoutRate",
];

export const defaultGpuOptions = ["auto"];
export const defaultOptimizerOptions = ["adamw8bit", "adamw", "adam", "prodigyopt", "rose"];
export const timestepTypeOptions = ["sigmoid", "linear", "uniform", "weighted"];
const sd3TimestepTypeOptions = [...timestepTypeOptions, "default", "logit_normal"];
export const timestepBiasOptions = ["balanced", "high_noise", "low_noise"];
export const lossTypeOptions = ["mse", "mae"];
// Learning-rate schedulers the worker actually honors (constant holds the LR
// fixed; linear/cosine decay it over the run). Distinct from the timestep/noise
// scheduler above. The target's `limits.lrSchedulers` overrides this fallback.
export const lrSchedulerOptions = ["constant", "linear", "cosine"];
// Relative-mode weight noising (epic 2123, sc-24826): after every optimizer update the trainer
// adds N(0,1)·sigma·rms(w) to each adapter tensor. Off (empty/0) by default; enabling it seeds the
// upstream-suggested strength. The max is the API's bound (WEIGHT_NOISE_SIGMA_MAX in
// crates/sceneworks-core/src/training.rs) — a Rust parity test reads this line, keep them equal.
export const weightNoiseSigmaMax = 0.1;
export const weightNoiseSigmaSuggested = 0.0125;
// Annealed gradient noise (epic 2123, sc-24827): on optimizer update t the trainer adds
// N(0,1)·eta/(1+t)^gamma to every adapter gradient (after the norm clip). Off (empty/0) by default;
// enabling it seeds the upstream eta and the paper's gamma. The maxima are the API's bounds
// (GRADIENT_NOISE_ETA_MAX / GRADIENT_NOISE_GAMMA_MAX in crates/sceneworks-core/src/training.rs) — a
// Rust parity test reads these lines, keep them equal.
export const gradientNoiseEtaMax = 0.1;
export const gradientNoiseEtaSuggested = 0.01;
export const gradientNoiseGammaMax = 1;
export const gradientNoiseGammaDefault = 0.55;
// Multi-resolution buckets with per-bucket repeat counts (epic 2123, sc-2127): each dataset image
// trains at every listed resolution, `repeats` times per epoch per row (so 512/768/1024 at 16/4/1
// is a 16:4:1 per-image mix). Off (null draft) by default. These are the API's limits
// (RESOLUTION_BUCKETS_MAX / RESOLUTION_BUCKET_REPEATS_MAX / RESOLUTION_BUCKET_STRIDE in
// crates/sceneworks-core/src/training.rs) — a Rust parity test reads these lines, keep them equal.
export const resolutionBucketsMax = 8;
export const resolutionBucketRepeatsMax = 100;
export const resolutionBucketStride = 32;
// Depth anchoring (epic 2123, sc-2125): an auxiliary loss that decodes the model's prediction with
// a tiny decoder, runs a frozen Depth Anything V2 on it, and pulls its depth toward the training
// image's. Off (empty weight) by default; enabling seeds the upstream DA2-Small weight. These
// bounds are the API's (crates/sceneworks-core/src/training/depth_anchoring.rs) — a Rust parity
// test reads these lines, keep them equal.
export const depthAnchoringWeightMax = 1;
export const depthAnchoringWeightSuggested = 0.1;
export const depthAnchoringEveryMax = 16;
export const depthAnchoringEveryDefault = 2;
// Default noise window [0, 0.5] (sc-2124): near pure noise the decoded prediction is mush.
export const depthAnchoringMaxTDefault = 0.5;
export const depthAnchoringModelOptions = ["small", "base", "large"];
// Latent-space perceptual losses (epic 2123, sc-24833): the VAE anchor (the model's prediction is
// decoded and re-encoded by a frozen FLUX.2 VAE encoder, matched against the training image's
// multi-scale features) and E-LatentLPIPS (a learned perceptual metric on the latent itself). Off
// (empty weight) by default; enabling seeds weight 1 with upstream's window [0, 0.5], added every
// step. These bounds are the API's (crates/sceneworks-core/src/training/latent_perceptual.rs) — a
// Rust parity test reads these lines, keep them equal.
export const vaeAnchorWeightMax = 10;
export const vaeAnchorWeightSuggested = 1;
export const vaeAnchorMaxTDefault = 0.5;
export const vaeAnchorEveryDefault = 1;
export const vaeAnchorEveryMax = 16;
export const latentLpipsWeightMax = 10;
export const latentLpipsWeightSuggested = 1;
export const latentLpipsMaxTDefault = 0.5;
export const latentLpipsEveryDefault = 1;
export const latentLpipsEveryMax = 16;
// One entry per latent-perceptual loss: its `advanced` key prefix, label, support flag and bounds.
export const latentPerceptualLosses = [
  {
    prefix: "vaeAnchor",
    label: "VAE anchor",
    supportLimit: "supportsVaeAnchorLoss",
    weightMax: vaeAnchorWeightMax,
    weightSuggested: vaeAnchorWeightSuggested,
    maxTDefault: vaeAnchorMaxTDefault,
    everyDefault: vaeAnchorEveryDefault,
    everyMax: vaeAnchorEveryMax,
  },
  {
    prefix: "latentLpips",
    label: "E-LatentLPIPS",
    supportLimit: "supportsLatentLpipsLoss",
    weightMax: latentLpipsWeightMax,
    weightSuggested: latentLpipsWeightSuggested,
    maxTDefault: latentLpipsMaxTDefault,
    everyDefault: latentLpipsEveryDefault,
    everyMax: latentLpipsEveryMax,
  },
];
export const depthAnchoringModelLabels = {
  small: "Small (fast)",
  base: "Base",
  large: "Large (much smaller weight)",
};
// Body losses (epic 2123, sc-24832): three auxiliary losses on the same decoded prediction —
// ViTPose bone-length proportions, HybrIK SMPL body shape and Sapiens surface normals; images with
// no detected person are skipped. Each is off (empty weight) by default and has its own weight,
// noise window and alternation period. These bounds are the API's
// (crates/sceneworks-core/src/training/body_losses.rs) — a Rust parity test reads these lines, keep
// them equal.
export const bodyLossWeightMax = 1;
export const bodyLossWeightSuggested = 0.1;
export const bodyLossEveryMax = 16;
export const bodyLossEveryDefault = 2;
// Default noise windows (sc-2124): body proportion [0, 0.5] (upstream [0, 1]); shape and normal
// keep upstream's [0.4, 0.8], which already excludes the top of the noise range.
export const bodyProportionMaxTDefault = 0.5;
export const bodySurfaceWindowDefault = [0.4, 0.8];
export const bodyShapeMinCosDefault = 0.2;
// The three losses: the `advanced` key prefix, the target support flag, the default noise window
// (proportion [0, bodyProportionMaxTDefault], shape/normal bodySurfaceWindowDefault) and the UI label.
export const bodyLosses = [
  { prefix: "bodyProportion", limit: "supportsBodyProportionLoss", window: [0, bodyProportionMaxTDefault], label: "Body proportion" },
  { prefix: "bodyShape", limit: "supportsBodyShapeLoss", window: bodySurfaceWindowDefault, label: "Body shape" },
  { prefix: "normal", limit: "supportsNormalLoss", window: bodySurfaceWindowDefault, label: "Surface normals" },
];

// Face losses (epic 2123, sc-24831): the ArcFace identity loss pulls the decoded prediction's face
// toward the training images' identity; the FaceMesh landmark loss keeps the face shape. Off (empty
// weight) by default; enabling seeds the upstream starting weight. These bounds are the API's
// (crates/sceneworks-core/src/training/face_losses.rs) — a Rust parity test reads these lines, keep
// them equal.
export const faceLossWeightMax = 1;
export const faceLossWeightSuggested = 0.1;
export const faceLossEveryMax = 16;
export const faceLossEveryDefault = 2;
// Default noise window [0, 0.5] for both face losses (sc-2124).
export const faceLossMaxTDefault = 0.5;
export const identityLossMinCosDefault = 0.2;
export const identityLossReferenceOptions = ["dataset_average", "per_image"];
export const identityLossReferenceLabels = {
  dataset_average: "Average of all images",
  per_image: "Each image's own face",
};

// Whether the target's trainer on the serving platform honors the identity / face-landmark loss —
// the API projects the platform-effective `limits.supportsIdentityLoss` /
// `limits.supportsFaceLandmarkLoss` (pinned to the trainer descriptors by a worker test).
export function targetSupportsIdentityLoss(target) {
  return target?.limits?.supportsIdentityLoss === true;
}
export function targetSupportsFaceLandmarkLoss(target) {
  return target?.limits?.supportsFaceLandmarkLoss === true;
}

// Why a face loss (`label`) cannot run for this target + draft even though the target advertises
// it, or null — mirrors the API's `face_loss_combination_refusal` (sc-24831), the same rules as
// depth anchoring's: a full base fine-tune trains no adapter step, and an LTX-2.5 workflow with no
// generated video has nothing to decode.
export function faceLossCombinationRefusal(target, configDraft, label) {
  return adapterLossRefusal(target, configDraft, `${label} trains`, `${label} needs a generated video stream`);
}

// The refusal every decoded-x0 / latent auxiliary loss shares: `adapterOnly` ("X trains") when the
// draft is a full fine-tune, `video` ("X needs a generated video stream") on an LTX-2.5 workflow that
// generates no video (skipped when `video` is empty), else null.
function adapterLossRefusal(target, configDraft, adapterOnly, video) {
  if (isFullFinetuneNetworkType(configDraft?.networkType)) {
    return `${adapterOnly} a LoRA/LoKr adapter only, not a full fine-tune`;
  }
  const workflow = asText(configDraft?.ltxWorkflow).trim();
  if (video && target?.ui?.noVideoLossWorkflows?.includes(workflow)) {
    return `${video}; the LTX-2.5 workflow ${workflow} generates none`;
  }
  return null;
}

// Subject-masked loss weighting (epic 2123, sc-24828): each image's subject mask weights the
// trainer's per-element loss — background cells by the background weight, subject cells by the
// subject weight. Off by default. The bound and defaults are the API's (SUBJECT_MASK_WEIGHT_MAX and
// SUBJECT_MASK_*_WEIGHT_DEFAULT in crates/sceneworks-core/src/training.rs) — a Rust parity test
// reads these lines, keep them equal. Background may be 0 (drop it); subject must be > 0.
export const subjectMaskWeightMax = 1;
export const subjectMaskBackgroundWeightDefault = 0.1;
export const subjectMaskSubjectWeightDefault = 1;

// Mask coverage of a dataset for masked loss, from its /subject-masks report: `usable` images carry
// a non-empty mask (an all-black "no subject" mask counts as missing — the worker refuses it too).
// `null` when no report is loaded (unknown coverage).
export function subjectMaskCoverage(report) {
  if (!report || !Array.isArray(report.items)) {
    return null;
  }
  const total = report.items.length;
  const usable = report.items.filter((item) => item?.hasMask && !item?.empty).length;
  const empty = report.items.filter((item) => item?.hasMask && item?.empty).length;
  // `ungenerated` images have no mask at all — the worker generates those with SAM3 before it trains
  // (sc-2124), so only `empty` ones (SAM3 already found no subject) need the user.
  return {
    total,
    usable,
    empty,
    missing: total - usable,
    ungenerated: total - usable - empty,
    complete: total > 0 && usable === total,
  };
}

// Catalog id of the SAM3 person segmenter that generates missing subject masks before training
// (the API's `SUBJECT_SEGMENTER_MODEL_ID`).
export const SUBJECT_SEGMENTER_MODEL_ID = "sam3_person_segment";

// The field a run's subject-mask requirement is reported on — mirrors the API's
// `subject_mask_consumer`: `subjectMaskLoss` when subject-masked loss is on (even if the restricted
// normal loss is on too), else `normalRestrictToSubject` when the subject-restricted normal loss is
// on, else null (the run reads no mask).
export function subjectMaskConsumerField(configDraft, selectedTarget) {
  if (configDraft?.subjectMaskLoss && targetSupportsSubjectMaskLoss(selectedTarget)) {
    return "subjectMaskLoss";
  }
  const normalOn = bodyLosses.some((loss) => loss.prefix === "normal" && bodyLossEnabled(configDraft ?? {}, loss));
  if (configDraft?.normalRestrictToSubject && normalOn && selectedTarget?.ui?.subjectRestrictedNormalLoss !== false) {
    return "normalRestrictToSubject";
  }
  return null;
}

function subjectMaskTechniqueName(field) {
  return field === "subjectMaskLoss" ? "Subject-masked loss" : "The subject-restricted normal loss";
}

// The Start-blocking issue for the technique on `field` that reads the subject masks, or "" when
// none — the API's submit-time refusals, worded the same:
// - an image whose stored mask is empty (no subject found) cannot be fixed by generating again;
// - images with no mask yet are generated with SAM3 when training starts (sc-2124), so they block
//   only while the SAM3 Person Segmenter is not installed (`segmenterMissing`).
export function subjectMaskCoverageIssue(report, field = "subjectMaskLoss", { segmenterMissing = false } = {}) {
  const coverage = subjectMaskCoverage(report);
  const technique = subjectMaskTechniqueName(field);
  if (coverage?.empty) {
    return `${technique} needs a subject on every dataset image, but subject mask generation found no person in ${coverage.empty} of ${coverage.total} images. Upload a subject mask for those images in Data Sets, remove them from the dataset, or turn off ${technique}.`;
  }
  if (coverage?.ungenerated && segmenterMissing) {
    return `${technique} needs a subject mask on every dataset image; ${coverage.ungenerated} of ${coverage.total} have none, and the SAM3 Person Segmenter that generates them is not installed. Install "SAM3 Person Segmenter" from the Models screen, or generate or upload the masks in Data Sets.`;
  }
  return "";
}

// The target's advertised training resolutions, ascending (empty when it advertises none).
function targetResolutions(target) {
  const values = target?.limits?.resolutions;
  return Array.isArray(values) ? values.map(Number).filter(Number.isFinite).sort((a, b) => a - b) : [];
}

// The resolution-bucket ladder for a base resolution (sc-2124) — the rule the Z-Image character
// presets ship (`z_image_character_bucket_ladder` in sceneworks-core) and the A/B harness measured
// (`scripts/epic-2123-ab.mjs` `bucketLadder`): every resolution the target trains at up to and
// including `resolution`, smallest first, with 2^k repeats (4:2:1 for three edges, 2:1 for two).
// Unlike the harness it never climbs above `resolution`: a bucket larger than the resolution the user
// picked would train (and need memory) above it. Draft rows; null (buckets off) when fewer than two
// allowed resolutions sit at or below `resolution`.
export function bucketLadderDraft(target, resolution) {
  const base = numberFromDraft(resolution);
  const allowed = [...new Set(targetResolutions(target))];
  const edges = allowed.filter((value) => base === null || value <= base);
  if (edges.length < 2) return null;
  return edges.map((value, index) => ({ resolution: String(value), repeats: String(2 ** (edges.length - 1 - index)) }));
}

function sameBucketRows(left, right) {
  return (
    Array.isArray(left) &&
    Array.isArray(right) &&
    left.length === right.length &&
    // Only the legacy square ladder follows a changed base resolution. Rectangular
    // rows are explicit user geometry and must remain untouched.
    left.every(
      (row, index) =>
        Object.hasOwn(row ?? {}, "resolution") &&
        Object.hasOwn(right[index] ?? {}, "resolution") &&
        numberFromDraft(row?.resolution) === numberFromDraft(right[index]?.resolution) &&
        numberFromDraft(row?.repeats) === numberFromDraft(right[index]?.repeats),
    )
  );
}

// The draft after the user sets Resolution to `resolution` (sc-2124): a bucket list that is still
// the ladder of the previous resolution (as a Z-Image character preset seeds it) follows the new
// resolution through `bucketLadderDraft` (off when no ladder fits at or below it, so no bucket
// exceeds the chosen resolution); buckets the user edited — or off — are left alone.
export function draftWithResolution(configDraft, target, resolution) {
  const next = { ...configDraft, resolution };
  const previousLadder = bucketLadderDraft(target, configDraft?.resolution);
  if (previousLadder && sameBucketRows(configDraft?.resolutionBuckets, previousLadder)) {
    next.resolutionBuckets = bucketLadderDraft(target, resolution);
  }
  return next;
}

// Draft rows (string-typed, like every other draft field) from a stored bucket list; null = off.
export function resolutionBucketsDraft(value) {
  return Array.isArray(value) ? value.map((row) => mapResolutionBucket(row, numericDraft)) : null;
}

// Keep every supplied geometry key, even on an invalid mixed row. Dropping a
// conflicting key here would silently turn a refused plan into a different plan.
function mapResolutionBucket(row, convert) {
  const keys = ["resolution", "width", "height"].filter((key) => Object.hasOwn(row ?? {}, key));
  return Object.fromEntries([...keys, "repeats"].map((key) => [key, convert(row?.[key], key)]));
}

// Validate literal whole-number draft text BEFORE Number can round a fraction
// into an integer. Shared by validation and serialization; invalid values stay
// null on the wire, never silently becoming a different, accepted bucket.
function resolutionBucketNumber(value, key) {
  const text = String(value ?? "").trim();
  if (!/^\d+$/.test(text)) return null;
  const number = Number(text);
  const repeats = key === "repeats";
  const max = repeats ? resolutionBucketRepeatsMax : 0xffffffff;
  return Number.isSafeInteger(number) && number >= 1 && number <= max && (repeats || number % resolutionBucketStride === 0)
    ? number
    : null;
}

// MOSS target-module paths are native identifiers, not normalized labels: case and
// dot segments are retained exactly. An empty list explicitly delegates to the
// native "all projections" default.
export function loraTargetModulesDraft(value) {
  return Array.isArray(value)
    ? value.filter((module) => typeof module === "string").join("\n")
    : "";
}

export function loraTargetModulesSnapshot(value) {
  return String(value ?? "")
    .split("\n")
    .map((module) => module.trim())
    .filter(Boolean);
}

// Match the editor's existing Randomize convention. This chooses a concrete
// draft value; it is not an Auto sentinel or a maximum for manually entered seeds.
export function randomTrainingSeed(random = Math.random) {
  return String(Math.floor(random() * 1_000_000_000));
}

// MOSS seeds are literal nonnegative integers. Browser `Number` conversion
// ROUNDS (`42.0000000000000001` → 42, `9007199254740990.5` → 9007199254740990),
// so validate the DRAFT TEXT as exact decimal digits before any conversion.
// Returns the exact safe integer for an accepted seed, NaN when the browser
// cannot represent the text exactly, and null for empty/fractional/negative
// text — an actionable error, never a silently rounded submitted seed.
export function mossSeedDraft(value) {
  const trimmed = String(value ?? "").trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) ? parsed : Number.NaN;
}

// The serialized snapshot mirrors that validated literal: NaN (unrepresentable)
// becomes null — the API type contract rejects it, and validation blocks
// submission — instead of a rounded value. Other families keep their existing
// `numberFromDraft` coercion.
export function mossSeedSnapshot(value) {
  const seed = mossSeedDraft(value);
  return Number.isNaN(seed) ? null : seed;
}

// The rows the "Multi-resolution buckets" toggle seeds: every resolution the target trains at up to
// the current one (or just the current one when the target advertises none), one repeat each, so a
// fresh list trains exactly the sizes the target already offers and the user tunes the mix.
export function seedResolutionBuckets(target, resolution) {
  const current = numberFromDraft(resolution);
  const offered = targetResolutions(target).filter((value) => current === null || value <= current);
  const resolutions = (offered.length ? offered : [current ?? 1024]).slice(-resolutionBucketsMax);
  // Legacy rows train every image at EACH resolution. Equal-aspect rectangular
  // rows instead compete for one closest-aspect assignment (ties pick the first),
  // so an all-square rectangular ladder would train only its smallest row.
  return resolutions.map((value) => ({ resolution: String(value), repeats: "1" }));
}

// Whether the target's trainer honors weight noise / gradient noise — the targets endpoint's
// `limits.supportsWeightNoise` / `limits.supportsGradientNoise` (pinned to the trainer descriptors
// by a worker test). Absent means unsupported.
export function targetSupportsWeightNoise(target) {
  return target?.limits?.supportsWeightNoise === true;
}
export function targetSupportsGradientNoise(target) {
  return target?.limits?.supportsGradientNoise === true;
}

// Whether the target's trainer on the serving platform honors multi-resolution buckets — the
// platform-effective `limits.supportsResolutionBuckets` (pinned to the trainer descriptors by a
// worker test; withheld for LTX-2.5). Absent means unsupported.
export function targetSupportsResolutionBuckets(target) {
  return target?.limits?.supportsResolutionBuckets === true;
}

// Whether the target's trainer on the serving platform honors depth anchoring — the same
// mechanism as weight noise: the API projects the platform-effective `limits.supportsDepthAnchoring`
// (pinned to the trainer descriptors by a worker test). Absent means unsupported.
export function targetSupportsDepthAnchoring(target) {
  return target?.limits?.supportsDepthAnchoring === true;
}

// The install note of a decoded-x0 loss's help text: the target's x0 decoder (the API's
// `limits.x0Decoder`, projected from the same trainer-keyed mapping the worker loads it by) followed
// by the loss's own frozen models. A cataloged tiny decoder is one more model to install; a trainer
// that decodes through its base model's own VAE needs nothing extra, which the note says instead.
export function auxModelsInstallNote(target, models) {
  const decoder = target?.limits?.x0Decoder;
  const label = typeof decoder?.label === "string" ? decoder.label : null;
  const needs = label && decoder.install ? [`the ${label}`, ...models] : models;
  const list = needs.length > 1 ? `${needs.slice(0, -1).join(", ")} and ${needs.at(-1)}` : needs[0];
  const decodedWith = label && !decoder.install ? ` The prediction is decoded through ${label}.` : "";
  return `Needs ${list} installed.${decodedWith}`;
}

// Whether the target's trainer on the serving platform honors the body loss `loss` (an entry of
// `bodyLosses`) — the platform-effective `limits.<loss.limit>` (pinned to the trainer descriptors
// and the cataloged weights by a worker test). Absent means unsupported.
export function targetSupportsBodyLoss(target, loss) {
  return target?.limits?.[loss.limit] === true;
}

// Why the body losses cannot run for this target + draft even though the target advertises them,
// or null — mirrors the API's `body_loss_combination_refusal`: a full base fine-tune trains no
// adapter step, and an LTX-2.5 workflow with no generated video has nothing to decode.
export function bodyLossCombinationRefusal(target, configDraft) {
  return adapterLossRefusal(target, configDraft, "The body losses train", "The body losses need a generated video stream");
}

// Why depth anchoring cannot run for this target + draft even though the target advertises it, or
// null — mirrors the API's `depth_anchoring_combination_refusal` (sc-24830): a full base fine-tune
// trains no adapter step, and an LTX-2.5 workflow with no generated video has nothing to decode.
export function depthAnchoringCombinationRefusal(target, configDraft) {
  return adapterLossRefusal(target, configDraft, "Depth anchoring trains", "Depth anchoring needs a generated video stream");
}

// Whether the target's trainer on the serving platform honors subject-masked loss (sc-24828) — the
// API advertises `limits.supportsSubjectMaskLoss` per target (pinned to the trainer descriptors on
// both platforms by a worker test). Absent means unsupported.
export function targetSupportsSubjectMaskLoss(target) {
  return target?.limits?.supportsSubjectMaskLoss === true;
}
export const optimizerLabels = {
  adam: "Adam",
  adamw: "AdamW",
  adamw8bit: "AdamW 8-bit",
  prodigy: "Prodigy",
  prodigyopt: "Prodigy",
  rose: "Rose",
};
// Adapter network parameterization. `lora` is the universal default; `lokr`
// (LyCORIS Kronecker) is offered only on targets whose `limits.networkTypes`
// advertise it (epic 2193).
// `full` is not an adapter at all (sc-14056): it trains every base weight and writes a fine-tuned
// checkpoint. Targets advertise this through `limits.networkTypes`.
export const networkTypeLabels = {
  lora: "LoRA",
  lokr: "LoKr (LyCORIS Kronecker)",
  full: "Full base fine-tune",
};
// The quality vocabulary the built-in preset registry actually emits. Quality is an
// attribute of a preset rather than a standalone hyperparameter — each tier is a
// sibling preset with its own rank/alpha/LR/steps/resolution (sc-10483).
export const qualityPresetLabels = {
  balanced: "Balanced",
  conservative: "Conservative",
  low_vram: "Low VRAM",
};
// The de-distill training adapters the worker resolves, keyed by repo (sceneworks_core
// training_adapter::TRAINING_ADAPTER_FAMILIES, sc-25213 / SW-F369). Each names its versions →
// catalog model, the version a blank selection means, and the legacy spellings of that default
// (the Z-Image presets' "v2-default"). The API binds each adapter to its own base's targets.
export const ZIMAGE_TURBO_TRAINING_ADAPTER_REPO = "ostris/zimage_turbo_training_adapter";
// MiniMax-H3-Image: ostris' adapter (the one ai-toolkit trains this model with) is the presets'
// default; the Fizgig adapter stays selectable for drafts and presets that name it.
export const MINIMAX_H3_OSTRIS_TRAINING_ADAPTER_REPO = "ostris/minimax_h3_training_adapter";
export const MINIMAX_H3_IMAGE_TRAINING_ADAPTER_REPO = "ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter";
export const trainingAdapters = {
  [ZIMAGE_TURBO_TRAINING_ADAPTER_REPO]: {
    feature: "Z-Image-Turbo LoRA training",
    title:
      "ostris de-distill adapter for the step-distilled Z-Image-Turbo base. Fused in for training, removed at inference. v1 is stable; v2 is a heavier, experimental de-distill.",
    defaultVersion: "v2",
    defaultAliases: ["v2-default"],
    versions: {
      v1: { modelId: "zimage_turbo_training_adapter_v1", label: "v1 — stable (smaller)" },
      v2: { modelId: "zimage_turbo_training_adapter_v2", label: "v2 — experimental (heavier de-distill)" },
    },
  },
  [MINIMAX_H3_OSTRIS_TRAINING_ADAPTER_REPO]: {
    feature: "MiniMax-H3-Image LoRA training",
    title:
      "ostris de-distill adapter for the 6-step distilled MiniMax-H3-Image base — the one ai-toolkit trains this model with. Applied at strength 1.0 for training, removed at inference.",
    defaultVersion: "v1",
    defaultAliases: [],
    versions: {
      v1: { modelId: "minimax_h3_image_ostris_training_adapter_v1", label: "v1 — ostris / ai-toolkit (rank 16)" },
    },
  },
  [MINIMAX_H3_IMAGE_TRAINING_ADAPTER_REPO]: {
    feature: "MiniMax-H3-Image LoRA training",
    title:
      "Fizgig de-distill adapter for the 6-step distilled MiniMax-H3-Image base. Applied at strength 1.0 for training, removed at inference.",
    defaultVersion: "v1",
    defaultAliases: [],
    versions: {
      v1: { modelId: "minimax_h3_image_training_adapter_v1", label: "v1 — Fizgig (rank 16)" },
    },
  },
};

// The adapter a draft's trainingAdapterRepo names, or null (none, or a repo the worker does not
// resolve — the API refuses that as a field error at submit).
export function trainingAdapterFor(configDraft) {
  const repo = asText(configDraft?.trainingAdapterRepo).trim();
  return Object.hasOwn(trainingAdapters, repo) ? trainingAdapters[repo] : null;
}

// The versions the picker offers for the draft's adapter (empty when it names none).
export function trainingAdapterVersionOptions(configDraft) {
  return Object.keys(trainingAdapterFor(configDraft)?.versions ?? {});
}

// The catalog model a draft's de-distill adapter selection needs installed, or null when the draft
// names none. Mirrors the worker's mapping: a listed version → its file; blank or a legacy default
// spelling → the repo's default. An unknown repo/version maps to null here — the API refuses it as
// a field error at submit, so there is nothing to offer for download.
export function trainingAdapterModelId(configDraft) {
  const adapter = trainingAdapterFor(configDraft);
  if (!adapter) return null;
  let version = asText(configDraft?.trainingAdapterVersion).trim().toLowerCase();
  if (version === "" || adapter.defaultAliases.includes(version)) version = adapter.defaultVersion;
  return Object.hasOwn(adapter.versions, version) ? adapter.versions[version].modelId : null;
}

function cloneJson(value) {
  return value == null ? value : JSON.parse(JSON.stringify(value));
}

// The workflow's video/audio plan. Both LTX-2.5 trainers refuse any probability, temporal
// boundary, spatial region or reference scale factor other than the workflow's own (SW-7507), so
// those always come from the plan; only a condition's tensor key (which names the tensor in the
// prepared dataset) carries over from `previousVideo` / `previousAudio`.
export function ltx25WorkflowPlan(target, workflow, previousVideo = null, previousAudio = null) {
  const plans = target?.ui?.ltxWorkflowPlans ?? {};
  const canonical = plans[workflow] ?? plans[target?.defaults?.advanced?.ltxWorkflow];
  if (!canonical) return null;
  const mergeModality = (next, previous) => {
    if (!next) return null;
    return {
      isGenerated: next.isGenerated,
      conditions: next.conditions.map((entry) => {
        const old = previous?.conditions?.find((candidate) => candidate?.type === entry.type);
        return Object.hasOwn(old ?? {}, "tensorKey") ? { ...entry, tensorKey: old.tensorKey } : { ...entry };
      }),
    };
  };
  return {
    video: mergeModality(cloneJson(canonical.video), previousVideo),
    audio: mergeModality(cloneJson(canonical.audio), previousAudio),
  };
}

function ltxValidationSnapshot(value = {}, defaults = {}) {
  const merged = { ...defaults, ...value };
  return {
    width: numberFromDraft(merged.width),
    height: numberFromDraft(merged.height),
    frames: numberFromDraft(merged.frames),
    fps: numberFromDraft(merged.fps),
    steps: numberFromDraft(merged.steps),
    videoCfgScale: numberFromDraft(merged.videoCfgScale),
    audioCfgScale: numberFromDraft(merged.audioCfgScale),
    videoStgScale: numberFromDraft(merged.videoStgScale),
    audioStgScale: numberFromDraft(merged.audioStgScale),
    stgBlocks: Array.isArray(merged.stgBlocks)
      ? merged.stgBlocks.map(Number)
      : String(merged.stgBlocks).split(",").map((item) => Number(item.trim())).filter(Number.isFinite),
    guidanceRescale: numberFromDraft(merged.guidanceRescale),
    videoModalityGuidanceScale: numberFromDraft(merged.videoModalityGuidanceScale),
    audioModalityGuidanceScale: numberFromDraft(merged.audioModalityGuidanceScale),
    generateAudio: Boolean(merged.generateAudio),
  };
}

function validateLtxValidationControls(value, issues, defaults) {
  const validation = ltxValidationSnapshot(value, defaults);
  const integerRange = (field, min, max, label = optionLabel(field)) => {
    const current = validation[field];
    if (!Number.isInteger(current) || current < min || current > max) {
      issues.push(issue.error("ltxValidation", `${label} must be an integer between ${min} and ${max}`));
      return false;
    }
    return true;
  };
  const finiteRange = (field, min, max, label = optionLabel(field)) => {
    const current = validation[field];
    if (!Number.isFinite(current) || current < min || current > max) {
      issues.push(issue.error("ltxValidation", `${label} must be between ${min} and ${max}`));
    }
  };

  for (const field of ["width", "height"]) {
    if (integerRange(field, 32, 4096) && validation[field] % 32 !== 0) {
      issues.push(issue.error("ltxValidation", `${optionLabel(field)} must be aligned to 32 pixels`));
    }
  }
  if (integerRange("frames", 1, 257) && validation.frames % 8 !== 1) {
    issues.push(issue.error("ltxValidation", "Frames must satisfy frames % 8 = 1"));
  }
  integerRange("fps", 1, 120, "FPS");
  integerRange("steps", 1, 100);
  for (const field of [
    "videoCfgScale", "audioCfgScale", "videoStgScale", "audioStgScale",
    "videoModalityGuidanceScale", "audioModalityGuidanceScale",
  ]) {
    finiteRange(field, 0, 20);
  }
  finiteRange("guidanceRescale", 0, 1);

  if (validation.stgBlocks.length !== 1
    || !Number.isInteger(validation.stgBlocks[0])
    || validation.stgBlocks[0] < 0
    || validation.stgBlocks[0] > 47) {
    issues.push(issue.error("ltxValidation", "STG blocks must contain one integer block index between 0 and 47"));
  }
}

function ltxModalitySnapshot(modality) {
  if (!modality) return undefined;
  const spatialRegion = (value) => {
    if (Array.isArray(value)) return value.map(Number);
    const text = String(value ?? "").trim();
    return text ? text.split(",").map((part) => Number(part.trim())).filter(Number.isFinite) : undefined;
  };
  return {
    isGenerated: Boolean(modality.isGenerated),
    conditions: (modality.conditions ?? []).map((entry) => compactObject({
      type: entry.type,
      probability: numberFromDraft(entry.probability),
      temporalBoundary: numberFromDraft(entry.temporalBoundary),
      spatialRegion: spatialRegion(entry.spatialRegion),
      tensorKey: asText(entry.tensorKey).trim(),
      spatialScaleFactor: numberFromDraft(entry.spatialScaleFactor),
      temporalScaleFactor: numberFromDraft(entry.temporalScaleFactor),
    })).map((entry) => (entry.spatialRegion?.length ? entry : compactObject({ ...entry, spatialRegion: undefined }))),
  };
}

export function rangeOptions(limits, key) {
  return Array.isArray(limits?.[key]) ? limits[key] : [];
}

// SW-7103: the base-model tier a MiniMax-H3-Image run trains over (`advanced.baseTier`). Offered
// only on targets that advertise `limits.baseTiers`; "auto" trains the densest installed tier.
export const baseTierLabels = {
  auto: "Auto (densest installed)",
  bf16: "bf16 (full precision)",
  q8: "Q8 (8-bit, frozen)",
  q4: "Q4 (4-bit, frozen)",
};

export function baseTierLabel(value) {
  return baseTierLabels[value] ?? value;
}

// The `advanced.baseTier` a snapshot sends: the draft's choice where the target advertises tiers,
// otherwise nothing (no other target takes the key, and the API refuses it there).
export function baseTierSnapshot(target, draftValue) {
  if (!rangeOptions(target?.limits, "baseTiers").length) return undefined;
  return asText(draftValue).trim() || "auto";
}

// Whether an optimizer name is Prodigy, the only optimizer `optimizerDCoef` applies to (SW-7507).
export function isProdigyOptimizer(value) {
  return ["prodigy", "prodigyopt"].includes(asText(value).trim().toLowerCase().replace(/[^a-z0-9]/g, ""));
}

export function optimizerLabel(value) {
  return optimizerLabels[value] ?? value;
}

// The native SD3 trainers intentionally add diffusers' default/logit-normal schedule to the shared
// flow set. Every other target must stay on the shared set; exposing logit-normal globally created
// plans Anima/Mage rejected only after model load. A recognized target default/current value remains
// selected because it is already in the owning target's exact set—unsupported stale values are not
// smuggled back into the menu.
//
// A target that advertises `limits.timestepTypes` (Iris, sc-25685) gets exactly that list.
export function timestepTypeOptionsForTarget(target) {
  const advertised = choiceOptionsForTarget(target, "timestepTypes", null);
  if (advertised) return advertised;
  return target?.kernel === "sd3_lora" ? sd3TimestepTypeOptions : timestepTypeOptions;
}

// A choice list the target advertises in `limits[key]` (timestepTypes / timestepBiases /
// lossTypes / lrSchedulers / mixedPrecisions — the generic `validate_advertised_advanced_choices`
// set), or `fallback` when it advertises none, so a target without the key keeps today's menu.
export function choiceOptionsForTarget(target, key, fallback) {
  const advertised = target?.limits?.[key];
  return Array.isArray(advertised) && advertised.length ? advertised : fallback;
}

// The training lanes a target's gradient checkpointing is limited to
// (`limits.gradientCheckpointingLanes`, Iris depth / restoration: the lanes whose task trainer
// implements activation checkpointing), or null when the target does not limit it by lane.
export function gradientCheckpointingLanes(target) {
  const lanes = target?.limits?.gradientCheckpointingLanes;
  return Array.isArray(lanes) ? lanes : null;
}

// `limits.gradientCheckpointing: false` — the target's trainer does not implement it at all (Iris
// generation). `limits.gradientCheckpointingLanes` — it is implemented on those lanes only:
// unsupported on a KNOWN lane outside the list. An unknown lane keeps the control; the worker
// refuses it typed before load on a lane that lacks it.
export function gradientCheckpointingUnsupported(target, lane) {
  if (target?.limits?.gradientCheckpointing === false) return true;
  const lanes = gradientCheckpointingLanes(target);
  return Boolean(lanes) && Boolean(lane) && !lanes.includes(lane);
}

export function networkTypeLabel(value) {
  return networkTypeLabels[value] ?? value;
}

export function optionLabel(value) {
  return String(value ?? "")
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function qualityPresetLabel(value) {
  return qualityPresetLabels[value] ?? optionLabel(value);
}

function presetSortValue(preset) {
  const order = Number(preset?.ui?.order);
  return Number.isFinite(order) ? order : 999;
}

// Two presets belong to the same group when they differ only by quality tier. Preset
// ids spell this out as `<target>.<recipe>.<optimizer>.<quality>`, but key off the
// fields rather than the id so a renamed id can't silently regroup the registry.
function presetGroupKey(preset) {
  const recipe = (preset?.recommendedFor ?? []).join("+");
  return `${preset?.targetId ?? ""}|${recipe}|${preset?.optimizer ?? ""}`;
}

// The quality tiers reachable from `preset`, in preset display order. Most groups in
// the built-in registry are single-tier; only a handful offer a real choice, so
// callers should treat a length below 2 as "nothing to pick" (sc-10483).
export function qualityTiersForPreset(presets, preset) {
  if (!preset) {
    return [];
  }
  const key = presetGroupKey(preset);
  return (presets ?? [])
    .filter((item) => presetGroupKey(item) === key)
    .slice()
    .sort((left, right) => presetSortValue(left) - presetSortValue(right));
}

// The sibling preset carrying `tier`, or null when the group doesn't offer it.
export function presetForQualityTier(presets, preset, tier) {
  return qualityTiersForPreset(presets, preset).find((item) => item.qualityPreset === tier) ?? null;
}

export function presetsForTarget(presets, targetId) {
  return (presets ?? [])
    .filter((preset) => preset.targetId === targetId)
    .slice()
    .sort((left, right) => presetSortValue(left) - presetSortValue(right) || left.name.localeCompare(right.name));
}

export function defaultPresetForTarget(presets, targetId) {
  const targetPresets = presetsForTarget(presets, targetId);
  return targetPresets.find((preset) => preset.ui?.default) ?? targetPresets[0] ?? null;
}

// sc-15036: the output kind is a per-RUN property, not a per-target one. The Mage target offers
// `networkType: "full"`, and a full run produces a base checkpoint (a model) rather than an adapter
// — the same `training_output_kind` derivation the Rust plan builder applies. Mirrored here so the
// Studio names what THIS run will produce instead of what the target usually produces.
const FULL_FINETUNE_NETWORK_TYPE = "full";

export function isFullFinetuneNetworkType(networkType) {
  return String(networkType ?? "").trim().toLowerCase() === FULL_FINETUNE_NETWORK_TYPE;
}

export function outputKindLabel(target, networkType) {
  const targetKind = String(target?.outputKind ?? "output").toLowerCase();
  const kind = targetKind === "lora" && isFullFinetuneNetworkType(networkType) ? "base_checkpoint" : targetKind;
  if (kind === "lora") {
    return "LoRA";
  }
  return kind.replaceAll("_", " ");
}

export function configDraftFromTarget(target, dataset, gpuOptions, triggerPhrase = "", preset = null, previousDraft = {}) {
  const defaults = preset?.config ?? target?.defaults ?? {};
  const advanced = defaults.advanced ?? {};
  const firstGpu = gpuOptions[0] ?? "";
  const requestedGpu = asText(advanced.requestedGpu || firstGpu);
  const outputLabel = outputKindLabel(target, advanced.networkType);
  const ltxWorkflow = asText(advanced.ltxWorkflow || target?.defaults?.advanced?.ltxWorkflow);
  const ltxPlan = ltx25WorkflowPlan(target, ltxWorkflow, advanced.ltxVideo, advanced.ltxAudio);
  const objective = irisObjective(target);
  const taskBag = IRIS_TASK_BAG_KEYS[objective];
  return {
    outputName: previousDraft.outputName ?? (dataset?.name ? `${dataset.name} ${outputLabel}` : ""),
    // Depth / restoration take no prompt, so no trigger word.
    triggerWord: taskBag ? "" : triggerPhrase || asText(defaults.triggerWord),
    outputScope: asText(advanced.outputScope),
    qualityPreset: asText(advanced.qualityPreset),
    requestedGpu: gpuOptions.includes(requestedGpu) ? requestedGpu : firstGpu,
    rank: numericDraft(defaults.rank),
    alpha: numericDraft(defaults.alpha),
    networkType: asText(advanced.networkType || "lora"),
    // SW-7103: MiniMax-H3-Image's base tier ("auto" = densest installed); ignored elsewhere.
    baseTier: asText(advanced.baseTier || "auto"),
    // LoKr block-decomposition factor; -1 = auto. Only consumed when networkType
    // is lokr (the worker ignores it otherwise).
    decomposeFactor: numericDraft(advanced.decomposeFactor ?? -1),
    // Line-separated literal native target paths. Empty means the native all-projection
    // default; no aliases or case folding occur in the Studio.
    loraTargetModules: loraTargetModulesDraft(advanced.loraTargetModules),
    captionDropoutRate: numericDraft(advanced.modelOptions?.caption_dropout_rate),
    optimizer: asText(defaults.optimizer),
    // Prodigy's d_coef (SW-7507): empty = the trainer default of 1. A preset may seed it.
    optimizerDCoef: numericDraft(advanced.optimizerDCoef),
    learningRate: numericDraft(defaults.learningRate),
    weightDecay: numericDraft(advanced.weightDecay),
    lrScheduler: asText(advanced.lrScheduler || "constant"),
    lrWarmupSteps: numericDraft(advanced.lrWarmupSteps),
    // Empty = weight noising off (the default); see weightNoiseSigmaSuggested.
    weightNoiseSigma: numericDraft(advanced.weightNoiseSigma),
    // Empty = gradient noise off (the default); the toggle seeds eta + gamma together.
    gradientNoiseEta: numericDraft(advanced.gradientNoiseEta),
    gradientNoiseGamma: numericDraft(advanced.gradientNoiseGamma),
    // null = one resolution (the default); see seedResolutionBuckets.
    resolutionBuckets: resolutionBucketsDraft(advanced.resolutionBuckets),
    // Empty weight = depth anchoring off (the default); see depthAnchoringWeightSuggested. The
    // other knobs only matter (and only reach the job) while it is on.
    // Empty weight = that auxiliary loss off (the default); its knobs only reach the job while it is
    // on. Every loss carries Weight/MinT/MaxT/Every; the extras below are loss-specific.
    ...auxLossesDraft(advanced),
    depthAnchoringModel: asText(advanced.depthAnchoringModel || depthAnchoringModelOptions[0]),
    bodyProportionIncludeHead: advanced.bodyProportionIncludeHead === true,
    bodyShapeMinCos: numericDraft(advanced.bodyShapeMinCos),
    normalRestrictToSubject: advanced.normalRestrictToSubject === true,
    identityLossMinCos: numericDraft(advanced.identityLossMinCos),
    identityLossReference: asText(advanced.identityLossReference || identityLossReferenceOptions[0]),
    // Subject-masked loss: off unless the target/preset turns it on; the weights seed the defaults.
    subjectMaskLoss: advanced.subjectMaskLoss === true,
    subjectMaskBackgroundWeight: numericDraft(
      advanced.subjectMaskBackgroundWeight ?? subjectMaskBackgroundWeightDefault,
    ),
    subjectMaskSubjectWeight: numericDraft(advanced.subjectMaskSubjectWeight ?? subjectMaskSubjectWeightDefault),
    steps: numericDraft(defaults.steps),
    timestepType: asText(advanced.timestepType || "sigmoid"),
    timestepBias: asText(advanced.timestepBias || "balanced"),
    lossType: asText(advanced.lossType || "mse"),
    trainingAdapterRepo: asText(advanced.trainingAdapterRepo),
    trainingAdapterVersion: normalizeTrainingAdapterVersion(advanced.trainingAdapterVersion),
    gradientCheckpointing: !gradientCheckpointingUnsupported(target) && advanced.gradientCheckpointing !== false,
    ...(target?.kernel === "moss_image_lora" ? {
      cacheLatents: advanced.cacheLatents !== false,
      cacheTextEmbeddings: advanced.cacheTextEmbeddings !== false,
    } : {}),
    resolution: numericDraft(defaults.resolution),
    precision: asText(advanced.mixedPrecision),
    saveEvery: numericDraft(defaults.saveEvery),
    sampleEvery: numericDraft(advanced.sampleEvery),
    sampleSteps: numericDraft(advanced.sampleSteps),
    sampleGuidanceScale: numericDraft(advanced.sampleGuidanceScale),
    sampleCount: numericDraft(advanced.sampleCount ?? defaultSampleCount),
    // Prefilled with the preset's prompts when it carries them, otherwise the
    // trigger-derived defaults. The screen keeps this in sync with the trigger
    // phrase until the user edits it (configPromptsFollowTrigger).
    samplePrompts: promptListToLines(
      Array.isArray(advanced.samplePrompts) && advanced.samplePrompts.length
        ? advanced.samplePrompts
        : samplePromptsFromTrigger(triggerPhrase || asText(defaults.triggerWord)),
    ),
    // Batch size and gradient accumulation have inputs in the Advanced grid
    // (sc-10689), so a bad value there is now fixable. The `?? default` floor
    // guarantees the box is never empty: a target/preset whose defaults omit either
    // field would otherwise seed "" and fail the `> 0` rule with no way to clear it.
    batchSize: numericDraft(defaults.batchSize ?? defaultBatchSize),
    gradientAccumulation: numericDraft(defaults.gradientAccumulation ?? defaultGradientAccumulation),
    seed: numericDraft(defaults.seed),
    ...(target?.ui?.ltxWorkflowPlans
      ? {
          ltxWorkflow,
          ltxVideo: ltxPlan.video,
          ltxAudio: ltxPlan.audio,
          ltxValidation: ltxValidationSnapshot(advanced.ltxValidation, target?.defaults?.advanced?.ltxValidation),
        }
      : {}),
    ...(advanced.flux3 !== undefined
      ? { flux3: JSON.stringify(advanced.flux3, null, 2) }
      : {}),
    // The Iris engine options bag (sc-25685) plus the previous-run pickers. Seeded from the
    // preset's bag when it has one, else the target's.
    ...(objective === "generation"
      ? {
          iris: irisDraftFromDefaults(advanced.iris ?? target?.defaults?.advanced?.iris),
          resumeFromJobId: "",
          loadFromJobId: "",
        }
      : {}),
    // Depth / restoration (sc-25687 / sc-25688): the objective's options bag plus the run's start.
    ...(taskBag
      ? {
          irisTask: irisDraftFromDefaults(
            irisTaskBagOf(objective, advanced) ?? irisTaskBagOf(objective, target?.defaults?.advanced),
            IRIS_TASK_SPECS[objective],
          ),
          depthInit: asText(advanced.depthInit || "export"),
          resumeFromJobId: "",
          loadFromJobId: "",
        }
      : {}),
  };
}

// Resolution buckets are optional (null = off). The persisted list is exactly one
// form: legacy square `{resolution,repeats}` rows or rectangular `{width,height,repeats}` rows.
// Rectangles intentionally have no UI-invented resolution ceiling; native admission owns fit.
function validateResolutionBuckets(rows, target, issues) {
  if (!Array.isArray(rows)) return;
  const field = "resolutionBuckets";
  if (!targetSupportsResolutionBuckets(target)) {
    issues.push(issue.error(field, "This target does not support multi-resolution buckets — turn them off or pick a supporting target"));
    return;
  }
  if (!rows.length) {
    issues.push(issue.error(field, "Add at least one resolution bucket, or turn multi-resolution buckets off"));
    return;
  }
  if (rows.length > resolutionBucketsMax) {
    issues.push(issue.error(field, `At most ${resolutionBucketsMax} resolution buckets`));
  }
  const offered = targetResolutions(target);
  let form = null;
  const seen = new Set();
  rows.forEach((row, index) => {
    const n = index + 1;
    const square = Object.hasOwn(row ?? {}, "resolution") && !Object.hasOwn(row ?? {}, "width") && !Object.hasOwn(row ?? {}, "height");
    const rectangular = !Object.hasOwn(row ?? {}, "resolution") && Object.hasOwn(row ?? {}, "width") && Object.hasOwn(row ?? {}, "height");
    if (!square && !rectangular) {
      issues.push(issue.error(field, `Bucket ${n}: use resolution or width and height`));
      return;
    }
    const nextForm = square ? "square" : "rectangular";
    if (rectangular && target?.kernel !== "moss_image_lora") {
      issues.push(issue.error(field, "This target supports square resolution buckets only"));
    }
    if (form && form !== nextForm) {
      issues.push(issue.error(field, "Use square or rectangular buckets, not both"));
      return;
    }
    form = nextForm;
    const dimensions = square ? ["resolution"] : ["width", "height"];
    const values = dimensions.map((key) => resolutionBucketNumber(row?.[key], key));
    const invalidDimensions = dimensions.filter((_, index) => values[index] === null);
    if (invalidDimensions.length) {
      issues.push(issue.error(field, `Bucket ${n}: ${invalidDimensions.join(" and ")} must be whole-number decimal text, positive u32 ${resolutionBucketStride}px multiples`));
    } else if (square && offered.length && !offered.includes(values[0])) {
      issues.push(issue.error(field, `Bucket ${n}: this target trains at ${offered.join(", ")}`));
    } else {
      const key = square ? String(values[0]) : `${values[0]}x${values[1]}`;
      if (seen.has(key)) {
        issues.push(issue.error(field, `Bucket ${n}: geometry ${key} is already listed`));
      }
      seen.add(key);
    }
    const repeats = resolutionBucketNumber(row?.repeats, "repeats");
    if (repeats === null) {
      issues.push(issue.error(field, `Bucket ${n}: repeats must be a whole number from 1 to ${resolutionBucketRepeatsMax}`));
    }
  });
}

// Decide how the config-draft basis effect should react to a basis change (sc-11970).
// The basis is keyed on (targetId, datasetId, defaultPresetId). Distinguishing a genuine
// USER action from an ASYNC catalog load is the whole point (mirrors S3, sc-11962):
//   - target OR dataset changed  → the user switched context → fully re-SEED the draft.
//   - ONLY the default preset id changed (target+dataset stable) → the trainingPresets
//     catalog just resolved async. If the user has already customized fields, MERGE the
//     newly-available preset defaults UNDER their edits rather than wiping them ("merge").
//     With no pending edits it's safe to seed the freshly-resolved preset ("seed").
//   - nothing changed → "noop".
// `prev`/`next` are `{ targetId, datasetId, presetId }` basis records.
export function configReseedDecision(prev, next, customizedFieldCount = 0) {
  const previous = prev ?? {};
  const userChange = previous.targetId !== next.targetId || previous.datasetId !== next.datasetId;
  if (!userChange && previous.presetId === next.presetId) {
    return "noop";
  }
  if (!userChange && customizedFieldCount > 0) {
    return "merge";
  }
  return "seed";
}

// Overlay the user's customized field values onto a freshly-seeded draft (sc-11970). Used
// on the "merge" path above so an async preset-catalog load re-seeds the fields the user
// did NOT touch from the now-available preset while preserving the ones they did.
export function mergeCustomizedConfigDraft(seeded, current = {}, customizedFields = new Set()) {
  const merged = { ...seeded };
  for (const field of customizedFields) {
    if (Object.prototype.hasOwnProperty.call(current, field)) {
      merged[field] = current[field];
    }
  }
  return merged;
}

// The licence a training target's base imposes on what you train from it, or null when the target
// declares none (every target but Qwen Image 2.1 today). Read from the Rust-owned target contract
// (`ui.requiresLicenseAcknowledgment` + `ui.license`/`licenseUrl`/`licenseNotice`, sc-24159) so the
// studio never hardcodes which bases are restricted.
export function trainingTargetLicense(target) {
  const ui = target?.ui;
  if (ui?.requiresLicenseAcknowledgment !== true) {
    return null;
  }
  return {
    name: asText(ui.license).trim() || "base model licence",
    url: asText(ui.licenseUrl).trim(),
    notice: asText(ui.licenseNotice).trim(),
  };
}

// The per-target localStorage key (via `licenseAcknowledgment.js`) the studio persists a training
// licence acceptance under. Namespaced apart from the per-MODEL download acceptance: accepting the
// download terms is not accepting that trained adapters inherit them.
export function trainingLicenseAckKey(targetId) {
  return targetId ? `training:${targetId}` : "";
}

// The training config's rule set, in the shape `useValidation` wants: a pure
// `(draft, ctx) => Issue[]` living beside the draft it validates (epic 10644).
//
// Every issue blocks Start training, but they don't deserve the same screen space. An
// unfilled field is a `requirement` — you can see the empty box, so the screen stays
// quiet and the "Needs input" pill carries it. A number the user cleared or drove
// non-positive is an `error`: nothing on the form explains the dead button, so it earns
// a chip and outlines its input.
//
// sc-10492 dropped both as noise; sc-10501 brought the errors back and this is where
// that distinction became the app's vocabulary rather than one screen's helper.
function flux3Value(text) {
  try { return JSON.parse(text || "{}"); } catch { return text; }
}

export function configValidation(
  configDraft,
  {
    activeDataset,
    selectedTarget,
    datasetNotReady = false,
    missingControlModels = [],
    missingTrainingAdapterModels = [],
    missingTrainingBase = null,
    subjectMaskReport = null,
    subjectSegmenterMissing = false,
    licenseAcknowledged = false,
    models = [],
  } = {},
) {
  const issues = [];
  if (selectedTarget?.family === "flux3") {
    // JSON.parse produces ordinary objects; arrays/scalars are not source-option bags.
    if (flux3Value(configDraft.flux3)?.constructor !== Object) {
      issues.push(issue.requirement("flux3", "JSON object required"));
    }
  }
  // The one field the run's subject-mask requirement is reported on (the API's rule).
  const maskField = subjectMaskConsumerField(configDraft, selectedTarget);
  if (!selectedTarget) {
    issues.push(issue.requirement("target", "Select a training target"));
  }
  // A base whose licence binds what you train from it (Qwen Image 2.1's Qwen RESEARCH licence,
  // epic 24107 E12) must have its notice accepted before the run can start. ConfigureJobPanel
  // renders the notice + checkbox; this is what actually holds Start training, and the API refuses
  // an unacknowledged real run as the backstop. field is null: the fix is the checkbox in the notice.
  const license = trainingTargetLicense(selectedTarget);
  if (license && !licenseAcknowledged) {
    issues.push(issue.error(null, `Accept ${license.name} to train.`));
  }
  if (missingTrainingBase) {
    issues.push(issue.error("targetId", missingTrainingBase.message));
  }
  if (!activeDataset?.id) {
    issues.push(issue.requirement("dataset", "Select a saved dataset"));
  }
  // Instruction-edit pairs (sc-24161): the saved dataset's shape must fit the target — an edit
  // target needs every item to carry 1..cap ordered references, any other target none. Mirrors the
  // API's plan-time refusal so Start training is held for the same reason the server would give.
  if (selectedTarget && activeDataset?.id) {
    issues.push(
      ...editPairDatasetIssues(activeDataset, selectedTarget, trainingTargetReferenceCap(selectedTarget, models)),
    );
  }
  if (!configDraft.outputName?.trim()) {
    issues.push(issue.requirement("outputName", `Name the ${outputKindLabel(selectedTarget, configDraft.networkType)} output`));
  }
  const objective = irisObjective(selectedTarget);
  const irisTask = Boolean(IRIS_TASK_BAG_KEYS[objective]);
  if (!irisTask && !configDraft.triggerWord?.trim()) {
    issues.push(issue.requirement("triggerWord", "Add a trigger phrase"));
  }
  // The field name is the draft key, so `invalidProps` can outline the very input the
  // chip is talking about. Every field below has an input in ConfigureJobPanel — the
  // basic grid (steps, saveEvery) or the Advanced disclosure (the rest, including
  // batchSize and gradientAccumulation as of sc-10689) — so every error names a field
  // the user can reach and clear, which is the epic's premise (10644 R5).
  // Rust checks target-advertised ranges and resolution choices after this draft becomes a request.
  for (const [field, label] of [
    ["rank", "Rank"],
    ["alpha", "Alpha"],
    ["learningRate", "Learning rate"],
    ["steps", "Steps"],
    ["resolution", "Resolution"],
    ["batchSize", "Batch size"],
    ["gradientAccumulation", "Gradient accumulation"],
    ["saveEvery", "Checkpoint cadence"],
  ]) {
    const value = numberFromDraft(configDraft[field]);
    if (!value || value <= 0) {
      issues.push(issue.error(field, `${label} must be greater than zero`));
    } else if (["rank", "steps", "resolution", "batchSize", "gradientAccumulation", "saveEvery"].includes(field) && (!Number.isSafeInteger(value) || value > 0xffffffff)) {
      issues.push(issue.error(field, `${label} must be a whole number no greater than 4294967295`));
    } else if (field === "alpha" && selectedTarget?.kernel === "moss_image_lora") {
      const nativeAlpha = Math.fround(value);
      if (!Number.isFinite(nativeAlpha) || nativeAlpha <= 0) {
        issues.push(issue.error(field, "Alpha must be representable as a positive finite f32"));
      }
    }
  }
  if (selectedTarget?.kernel === "moss_image_lora") {
    const seed = mossSeedDraft(configDraft.seed);
    if (seed === null) {
      issues.push(issue.error("seed", "Seed must be zero or a positive whole number"));
    } else if (Number.isNaN(seed)) {
      issues.push(issue.error("seed", "This browser cannot represent that seed exactly; choose a smaller integer or submit the exact i64 through the API"));
    }
  }
  // Prodigy's d_coef: optional; when set, a positive finite number (the trainer refuses others).
  if (isProdigyOptimizer(configDraft.optimizer) && String(configDraft.optimizerDCoef ?? "").trim()) {
    const dCoef = numberFromDraft(configDraft.optimizerDCoef);
    if (!Number.isFinite(dCoef) || dCoef <= 0 || !Number.isFinite(Math.fround(dCoef))) {
      issues.push(issue.error("optimizerDCoef", "Prodigy d_coef must be a number greater than 0"));
    }
  }
  // Weight noising: optional, but when set it must sit inside the API's bound (same max, E6),
  // and it only perturbs adapter weights, so a full base fine-tune cannot use it (E5).
  if (String(configDraft.weightNoiseSigma ?? "").trim()) {
    const sigma = numberFromDraft(configDraft.weightNoiseSigma);
    if (sigma === null || sigma < 0 || sigma > weightNoiseSigmaMax) {
      issues.push(issue.error("weightNoiseSigma", `Weight noise must be between 0 and ${weightNoiseSigmaMax}`));
    } else if (sigma > 0 && isFullFinetuneNetworkType(configDraft.networkType)) {
      issues.push(issue.error("weightNoiseSigma", "Weight noise only applies to LoRA/LoKr adapters, not a full fine-tune"));
    } else if (sigma > 0 && selectedTarget && !targetSupportsWeightNoise(selectedTarget)) {
      // The toggle is hidden for such a target, so this names no input (field null): the value can
      // only arrive from a carried-over draft, and the API would refuse it anyway.
      issues.push(issue.error(null, "This target does not support weight noise — clear it or pick a supporting target"));
    }
  }
  // Gradient noise (sc-24827): same bounds as the API (E6); eta is adapter-only (E5).
  if (String(configDraft.gradientNoiseEta ?? "").trim()) {
    const eta = numberFromDraft(configDraft.gradientNoiseEta);
    if (eta === null || eta < 0 || eta > gradientNoiseEtaMax) {
      issues.push(issue.error("gradientNoiseEta", `Gradient noise eta must be between 0 and ${gradientNoiseEtaMax}`));
    } else if (eta > 0 && isFullFinetuneNetworkType(configDraft.networkType)) {
      issues.push(issue.error("gradientNoiseEta", "Gradient noise only applies to LoRA/LoKr adapters, not a full fine-tune"));
    } else if (eta > 0 && selectedTarget && !targetSupportsGradientNoise(selectedTarget)) {
      // As for weight noise: the controls are hidden for such a target, so this names no input.
      issues.push(issue.error(null, "This target does not support gradient noise — clear it or pick a supporting target"));
    }
  }
  if (String(configDraft.gradientNoiseGamma ?? "").trim()) {
    const gamma = numberFromDraft(configDraft.gradientNoiseGamma);
    if (gamma === null || gamma < 0 || gamma > gradientNoiseGammaMax) {
      issues.push(issue.error("gradientNoiseGamma", `Gradient noise gamma must be between 0 and ${gradientNoiseGammaMax}`));
    }
  }
  validateResolutionBuckets(configDraft.resolutionBuckets, selectedTarget, issues);
  for (const [field, message] of auxLossesIssues(configDraft, selectedTarget)) {
    issues.push(issue.error(field, message));
  }
  // Subject-masked loss: the weights sit inside the API's bounds (same max, E6); its mask coverage
  // is checked below with the other mask consumer.
  if (configDraft.subjectMaskLoss && selectedTarget && !targetSupportsSubjectMaskLoss(selectedTarget)) {
    // The toggle is hidden for such a target, so a `true` can only be carried over from another
    // target's draft; it must block Start (the API refuses it too).
    issues.push(issue.error(null, "This target does not support subject-masked loss — pick a supporting target"));
  } else if (configDraft.subjectMaskLoss) {
    const background = numberFromDraft(configDraft.subjectMaskBackgroundWeight);
    if (background === null || background < 0 || background > subjectMaskWeightMax) {
      issues.push(
        issue.error("subjectMaskBackgroundWeight", `Background weight must be between 0 and ${subjectMaskWeightMax}`),
      );
    }
    const subject = numberFromDraft(configDraft.subjectMaskSubjectWeight);
    if (subject === null || subject <= 0 || subject > subjectMaskWeightMax) {
      issues.push(
        issue.error(
          "subjectMaskSubjectWeight",
          `Subject weight must be greater than 0 and at most ${subjectMaskWeightMax}`,
        ),
      );
    }
  }
  // Every technique that reads the subject masks shares one coverage requirement, reported — like
  // the API's refusal — once, on the consumer field (subject-masked loss wins over the restricted
  // normal loss when both are on).
  if (maskField) {
    const maskIssue = subjectMaskCoverageIssue(subjectMaskReport, maskField, {
      segmenterMissing: subjectSegmenterMissing,
    });
    if (maskIssue) {
      issues.push(issue.error(maskField, maskIssue));
    }
  }
  // Whether the chosen dataset is trainable is part of "can this job run", so it belongs
  // in the Train button's one validity summary rather than a separate `disabled` term.
  // The screen passes the already-computed gate (trainBlockedByReadiness keeps its
  // bias-to-warn rule in datasetReadiness.js); a `needs_attention` gate is deliberately
  // NOT surfaced here — DatasetDoctorReadout's headline already carries it, and a chip
  // would only repeat it. field is null: the fix is in Data Sets, not an input on this form.
  if (datasetNotReady) {
    issues.push(issue.error(null, "This dataset isn’t ready to train yet — open Data Sets to add or fix images."));
  }
  // A ControlNet run renders its per-image condition with a preprocessor model, and those resolvers
  // are cache-only since epic 17625 — a missing one is a job-time failure, not a mid-run download.
  // So it is part of "can this job run" and belongs in the one validity summary that gates Start,
  // exactly like `datasetNotReady` above, rather than a separate `disabled` term that could drift
  // from what the panel says. field is null: the fix is a download in the panel's notice, not an
  // input on this form — ConfigureJobPanel renders the offer right below the ControlNet note.
  if (missingControlModels.length > 0) {
    const names = missingControlModels.map((model) => model?.name ?? model?.id).filter(Boolean);
    issues.push(
      issue.error(
        null,
        `Install ${names.join(" and ")} to render this run's control condition.`,
      ),
    );
  }
  // Rust checks micro-step alignment and the target's sample-count range after serialization.
  for (const field of selectedTarget?.limits?.microStepFields ?? []) {
    if (String(configDraft[field] ?? "").trim() && numberFromDraft(configDraft[field]) === null) {
      issues.push(issue.error(field, `${optionLabel(field)} must be a number`));
    }
  }
  if (String(configDraft.sampleCount ?? "").trim() && numberFromDraft(configDraft.sampleCount) === null) {
    issues.push(issue.error("sampleCount", "Sample count must be a number"));
  }
  if (objective === "generation") {
    issues.push(...irisValidation(configDraft));
  } else if (irisTask) {
    issues.push(...irisTaskValidation(objective, configDraft));
  }
  // The de-distill training adapter (sc-25213) resolves from the installed library only — a missing
  // one is refused at submit by the API and by the worker, so it gates Start like the preprocessor
  // models above; the panel renders the download offer.
  if (missingTrainingAdapterModels.length > 0) {
    const names = missingTrainingAdapterModels.map((model) => model?.name ?? model?.id).filter(Boolean);
    // Attached to the version picker — the same field the API's submit-time refusal names.
    issues.push(issue.error("trainingAdapterVersion", `Install ${names.join(" and ")} — this run trains with it.`));
  }
  if (selectedTarget?.ui?.ltxWorkflowPlans) {
    const workflows = Array.isArray(selectedTarget?.limits?.ltxWorkflows)
      ? selectedTarget.limits.ltxWorkflows
      : [];
    if (!workflows.includes(configDraft.ltxWorkflow)) {
      issues.push(issue.error("ltxWorkflow", "Choose a supported LTX-2.5 workflow"));
    }
    const clipBuild = activeDataset?.catalogMaterialization;
    const preparesSavedClips =
      activeDataset?.modality === "video" && clipBuild?.mode === "kept-local-videos" &&
      clipBuild?.videoProfile?.target === "ltx25" &&
      ["t2v_lora", "i2v_lora"].includes(configDraft.ltxWorkflow) &&
      ![configDraft.ltxVideo, configDraft.ltxAudio].some((modality) =>
        modality?.conditions?.some((condition) => String(condition?.tensorKey ?? "").trim()),
      );
    const missingPrepared = (activeDataset?.items ?? []).filter((item) =>
      !String(item?.ltxPreparedBundlePath ?? "").trim() &&
      !(preparesSavedClips && item?.videoSource?.hasAudio === true &&
        clipBuild?.selectedRecordIds?.includes(item.id) && item?.contentHash),
    );
    if (missingPrepared.length) {
      issues.push(issue.error(null, `Attach an LTX prepared bundle to all ${missingPrepared.length} unprepared dataset item(s).`));
    }
    // Every other condition value is the workflow's own (ltx25WorkflowPlan); the tensor key is the
    // one the user edits.
    const ltxPlan = ltx25WorkflowPlan(selectedTarget, configDraft.ltxWorkflow, configDraft.ltxVideo, configDraft.ltxAudio);
    for (const modality of [ltxPlan?.video, ltxPlan?.audio].filter(Boolean)) {
      for (const condition of modality.conditions ?? []) {
        if (["mask", "reference"].includes(condition.type) && !String(condition.tensorKey ?? "").trim()) {
          issues.push(issue.error("ltxWorkflow", `${optionLabel(condition.type)} conditions require a tensor key`));
        }
      }
    }
    validateLtxValidationControls(configDraft.ltxValidation, issues, selectedTarget?.defaults?.advanced?.ltxValidation);
  }
  return issues;
}

export function samplePromptsFromTrigger(triggerWord) {
  const trigger = String(triggerWord ?? "").trim() || "the trained subject";
  return [
    `${trigger}, studio portrait, soft key light, detailed face`,
    `${trigger}, full body fashion editorial photo, natural pose`,
    `${trigger}, cinematic outdoor portrait, golden hour`,
    `${trigger}, close-up character portrait, dramatic rim light`,
  ];
}

// Default number of preview images rendered per sample step (sc-8671). Matches
// the four trigger-derived default prompts, so the out-of-the-box behavior is
// unchanged when neither knob is touched. The backends cap the prompt pool at
// this count (one preview per prompt, truncated — never padded).
export const defaultSampleCount = 4;

// Safety-net defaults for the two hyperparameters the panel now exposes (sc-10689).
// Every built-in target/preset already ships explicit values (the Rust `TrainingConfig`
// contract types both as required, so the API can't omit them), and that per-model
// value is what `configDraftFromTarget` uses when present. These only fill the box for
// a source that omits the field — a loosened contract or a user-authored preset — where
// `1` (batch of one, no accumulation) is the universally safe floor: minimum VRAM,
// always fits, and never larger than any advertised `limits.batchSize` range.
export const defaultBatchSize = 1;
export const defaultGradientAccumulation = 1;

// The sample-prompts textarea holds one prompt per line; the worker payload wants
// a string array. These two convert between the draft string and the array.
export function promptLinesToList(text) {
  return String(text ?? "")
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
}

export function promptListToLines(list) {
  return (Array.isArray(list) ? list : []).join("\n");
}

export function trainingConfigSnapshot({ activeDataset, configDraft, selectedPreset, selectedTarget, dryRun = true, trainingLane = null }) {
  const defaults = selectedTarget?.defaults ?? {};
  const networkType = asText(configDraft.networkType).trim() || "lora";
  const isFullFinetune = isFullFinetuneNetworkType(networkType);
  const fullFinetuneConfig = isFullFinetune ? defaults.advanced?.fullFinetuneConfig : null;
  const defaultAdvanced = { ...(defaults.advanced ?? {}) };
  delete defaultAdvanced.fullFinetuneConfig;
  // The user-edited prompt pool, one per line. Empty falls back to the trigger-derived
  // defaults so previews still render (and {trigger} substitution is preserved). The
  // backends cap this pool at sampleCount (one preview per prompt), so the pool can hold
  // more prompts than render.
  const editedPrompts = promptLinesToList(configDraft.samplePrompts);
  const objective = irisObjective(selectedTarget);
  const iris = objective === "generation";
  const taskBag = IRIS_TASK_BAG_KEYS[objective];
  // Iris' upstream validation prompts REPLACE the pool: the trainer renders its seven built-in
  // prompts and refuses a request that also carries user prompts.
  const samplePrompts = iris && irisUpstreamPromptsOn(configDraft)
    ? []
    : editedPrompts.length ? editedPrompts : samplePromptsFromTrigger(configDraft.triggerWord);
  const ltxWorkflow = asText(configDraft.ltxWorkflow).trim();
  const ltxPlan = selectedTarget?.ui?.ltxWorkflowPlans
    ? ltx25WorkflowPlan(selectedTarget, ltxWorkflow, configDraft.ltxVideo, configDraft.ltxAudio)
    : null;
  const advanced = compactObject({
    ...defaultAdvanced,
    ...(selectedTarget?.family === "flux3" ? { flux3: flux3Value(configDraft.flux3) } : {}),
    networkType,
    baseTier: baseTierSnapshot(selectedTarget, configDraft.baseTier),
    // LoKr factor only matters for lokr; omit it otherwise so lora jobs stay clean.
    decomposeFactor: networkType === "lokr" ? numberFromDraft(configDraft.decomposeFactor) : undefined,
    // Explicit edits override preset defaults, including an empty module list (all)
    // and either cache being off. Never resurrect a preset's old selection.
    ...(selectedTarget?.kernel === "moss_image_lora" ? {
      loraTargetModules: loraTargetModulesSnapshot(configDraft.loraTargetModules),
      cacheLatents: configDraft.cacheLatents !== false,
      cacheTextEmbeddings: configDraft.cacheTextEmbeddings !== false,
      modelOptions: {
        ...(defaultAdvanced.modelOptions ?? {}),
        ...(String(configDraft.captionDropoutRate ?? "").trim()
          ? { caption_dropout_rate: numberFromDraft(configDraft.captionDropoutRate) }
          : {}),
      },
    } : {}),
    // Prodigy's d_coef travels only with Prodigy (every other trainer refuses it); empty = default.
    optimizerDCoef: isProdigyOptimizer(configDraft.optimizer) ? numberFromDraft(configDraft.optimizerDCoef) : undefined,
    weightDecay: numberFromDraft(configDraft.weightDecay),
    lrScheduler: asText(configDraft.lrScheduler).trim() || "constant",
    lrWarmupSteps: numberFromDraft(configDraft.lrWarmupSteps),
    // Omitted when off (empty draft), so a default job's snapshot is unchanged.
    weightNoiseSigma: numberFromDraft(configDraft.weightNoiseSigma),
    // Gradient noise: omitted when off; gamma only travels with an eta (it means nothing alone).
    gradientNoiseEta: numberFromDraft(configDraft.gradientNoiseEta),
    gradientNoiseGamma: String(configDraft.gradientNoiseEta ?? "").trim()
      ? numberFromDraft(configDraft.gradientNoiseGamma)
      : undefined,
    // Omitted when off (null draft); an empty "on" list is sent as [] and refused by both sides.
    // Preserve the selected wire form—square rows are never silently expanded into
    // rectangles, and rectangular width/height never collapse into a square edge.
    resolutionBuckets: Array.isArray(configDraft.resolutionBuckets)
      ? configDraft.resolutionBuckets.map((row) => mapResolutionBucket(row, resolutionBucketNumber))
      : undefined,
    ...auxLossesSnapshot(configDraft),
    // Omitted entirely when off, so a default job's snapshot is unchanged.
    subjectMaskLoss: configDraft.subjectMaskLoss ? true : undefined,
    subjectMaskBackgroundWeight: configDraft.subjectMaskLoss
      ? numberFromDraft(configDraft.subjectMaskBackgroundWeight)
      : undefined,
    subjectMaskSubjectWeight: configDraft.subjectMaskLoss
      ? numberFromDraft(configDraft.subjectMaskSubjectWeight)
      : undefined,
    timestepType: asText(configDraft.timestepType).trim(),
    timestepBias: asText(configDraft.timestepBias).trim(),
    lossType: asText(configDraft.lossType).trim(),
    // Preset-only advanced keys (the submit spreads target defaults, not the
    // preset), so carry the de-distill adapter through explicitly — the worker
    // only fuses it when config.advanced.trainingAdapterRepo is present.
    trainingAdapterRepo: asText(configDraft.trainingAdapterRepo).trim(),
    trainingAdapterVersion: asText(configDraft.trainingAdapterVersion).trim(),
    // Platform-effective target metadata carries any backend-specific full-tune requirement. MLX
    // has no override and keeps the submitted draft; Candle Mage advertises f32/no-checkpointing.
    gradientCheckpointing: gradientCheckpointingUnsupported(selectedTarget, trainingLane)
      ? false
      : fullFinetuneConfig?.gradientCheckpointing ?? Boolean(configDraft.gradientCheckpointing),
    mixedPrecision: fullFinetuneConfig?.mixedPrecision ?? asText(configDraft.precision).trim(),
    sampleEvery: numberFromDraft(configDraft.sampleEvery),
    sampleSteps: numberFromDraft(configDraft.sampleSteps),
    sampleGuidanceScale: numberFromDraft(configDraft.sampleGuidanceScale),
    sampleCount: numberFromDraft(configDraft.sampleCount),
    samplePrompts,
    // Provenance only: no backend reads `advanced.qualityPreset`. The tier is carried
    // for real by presetId/presetVersion, which pin the hyperparameters below (sc-10483).
    qualityPreset: configDraft.qualityPreset,
    outputScope: configDraft.outputScope,
    requestedGpu: configDraft.requestedGpu,
    ...(ltxPlan
      ? {
          ltxWorkflow,
          ltxVideo: ltxModalitySnapshot(ltxPlan.video),
          ltxAudio: ltxModalitySnapshot(ltxPlan.audio),
          ltxValidation: ltxValidationSnapshot(configDraft.ltxValidation, selectedTarget?.defaults?.advanced?.ltxValidation),
        }
      : {}),
    // Always the compacted draft bag (never the target's raw default bag spread above), so a
    // key the run does not use is absent rather than defaulted in.
    ...(iris ? { iris: irisOptionsSnapshot(configDraft), ...irisRequestKeys(configDraft) } : {}),
    ...(taskBag
      ? {
          [taskBag]: irisTaskOptionsSnapshot(objective, configDraft),
          ...irisTaskRequestKeys(objective, configDraft),
          // A depth run is always a full fine-tune.
          ...(objective === "depth" ? { networkType: "full" } : {}),
        }
      : {}),
  });
  if (taskBag) {
    for (const key of IRIS_TASK_UNREAD_KEYS) Reflect.deleteProperty(advanced, key);
  }
  return {
    targetId: selectedTarget.id,
    datasetId: activeDataset.id,
    datasetVersion: activeDataset.version,
    outputName: configDraft.outputName.trim(),
    dryRun,
    outputScope: configDraft.outputScope,
    qualityPreset: configDraft.qualityPreset,
    requestedGpu: configDraft.requestedGpu,
    presetId: selectedPreset?.id,
    presetVersion: selectedPreset?.version,
    config: {
      rank: numberFromDraft(configDraft.rank),
      alpha: numberFromDraft(configDraft.alpha),
      learningRate: numberFromDraft(configDraft.learningRate),
      steps: numberFromDraft(configDraft.steps),
      batchSize: numberFromDraft(configDraft.batchSize),
      gradientAccumulation: numberFromDraft(configDraft.gradientAccumulation),
      resolution: objective === "depth" ? irisDepthResolution(configDraft) : numberFromDraft(configDraft.resolution),
      saveEvery: numberFromDraft(configDraft.saveEvery),
      seed: selectedTarget?.kernel === "moss_image_lora"
        ? mossSeedSnapshot(configDraft.seed)
        : numberFromDraft(configDraft.seed),
      optimizer: asText(configDraft.optimizer).trim(),
      triggerWord: taskBag ? "" : asText(configDraft.triggerWord).trim(),
      advanced,
    },
  };
}

// Depth anchoring is on whenever the draft carries a weight (empty = off).
export function depthAnchoringEnabled(configDraft) {
  return auxLossOn(configDraft, "depthAnchoring");
}

// An auxiliary loss is on whenever the draft carries its `<prefix>Weight` (empty = off).
function auxLossOn(configDraft, prefix) {
  return String(configDraft?.[`${prefix}Weight`] ?? "").trim() !== "";
}

const auxLossKnobs = ["Weight", "MinT", "MaxT", "Every"];

// Whether the target's trainer on the serving platform honors a latent-perceptual loss — the same
// mechanism as depth anchoring: the API projects the platform-effective `limits.<supportLimit>`
// (pinned to the trainer descriptors by a worker test). Absent means unsupported.
export function targetSupportsLatentLoss(target, loss) {
  return target?.limits?.[loss.supportLimit] === true;
}

export function targetSupportsVaeAnchorLoss(target) {
  return targetSupportsLatentLoss(target, latentPerceptualLosses[0]);
}

export function targetSupportsLatentLpipsLoss(target) {
  return targetSupportsLatentLoss(target, latentPerceptualLosses[1]);
}

// Why a latent-perceptual loss cannot run for this target + draft even though the target advertises
// it (the API's latent_loss_combination_refusal), or null: no aux loss on a full fine-tune, and the
// decoded-x0 VAE anchor not on an LTX-2.5 workflow that generates no video.
export function latentLossCombinationRefusal(target, configDraft, loss) {
  const subject = `The ${loss.label} loss`;
  return adapterLossRefusal(
    target,
    configDraft,
    `${subject} trains`,
    loss.prefix === "vaeAnchor" && `${subject} decodes the generated video stream`,
  );
}

// A latent-perceptual loss is on whenever the draft carries its weight (empty = off).
export function latentLossEnabled(configDraft, loss) {
  return auxLossOn(configDraft, loss.prefix);
}

// A face loss is on whenever the draft carries its weight (empty = off).
export function identityLossEnabled(configDraft) {
  return auxLossOn(configDraft, "identityLoss");
}
export function faceLandmarkLossEnabled(configDraft) {
  return auxLossOn(configDraft, "faceLandmarkLoss");
}

// A body loss is on whenever the draft carries its weight (empty = off).
export function bodyLossEnabled(configDraft, loss) {
  return auxLossOn(configDraft, loss.prefix);
}

// One spec per decoded-x0 / latent auxiliary loss, in validation order (depth anchoring, the body
// losses, the face losses, the latent-perceptual losses). `name` heads the weight-range message,
// `what` the unsupported-target message; `window` is the API's default noise window; `lenient`
// losses keep checking their other knobs past an out-of-range weight (as the API does for depth
// anchoring and the face losses); `before`/`after` add loss-specific issues around the shared
// window/period checks; `extras` adds loss-specific snapshot keys.
const faceLossSpec = (prefix, name, supported, extra) => ({
  family: "face",
  prefix,
  name,
  what: `the ${name.toLowerCase()}`,
  weightMax: faceLossWeightMax,
  everyMax: faceLossEveryMax,
  window: [0, faceLossMaxTDefault],
  lenient: true,
  supported,
  refusal: (target, configDraft) => faceLossCombinationRefusal(target, configDraft, name),
  ...extra,
});

const auxLossSpecs = [
  {
    family: "depth",
    prefix: "depthAnchoring",
    name: "Depth anchoring",
    what: "depth anchoring",
    weightMax: depthAnchoringWeightMax,
    everyMax: depthAnchoringEveryMax,
    window: [0, depthAnchoringMaxTDefault],
    lenient: true,
    supported: targetSupportsDepthAnchoring,
    refusal: depthAnchoringCombinationRefusal,
    before: (configDraft) =>
      depthAnchoringModelOptions.includes(asText(configDraft.depthAnchoringModel).trim())
        ? []
        : [["depthAnchoringModel", `Depth model must be one of ${depthAnchoringModelOptions.join(", ")}`]],
    extras: (configDraft) => ({ depthAnchoringModel: asText(configDraft.depthAnchoringModel).trim() }),
  },
  ...bodyLosses.map((loss) => ({
    family: "body",
    prefix: loss.prefix,
    name: `${loss.label} loss`,
    what: `the ${loss.label.toLowerCase()} loss`,
    weightMax: bodyLossWeightMax,
    everyMax: bodyLossEveryMax,
    window: loss.window,
    supported: (target) => targetSupportsBodyLoss(target, loss),
    refusal: bodyLossCombinationRefusal,
    after: bodyLossExtraIssues,
    extras: (configDraft) => ({
      bodyProportion: { bodyProportionIncludeHead: configDraft.bodyProportionIncludeHead ? true : undefined },
      bodyShape: { bodyShapeMinCos: numberFromDraft(configDraft.bodyShapeMinCos) },
      normal: { normalRestrictToSubject: configDraft.normalRestrictToSubject ? true : undefined },
    })[loss.prefix],
  })),
  faceLossSpec("identityLoss", "Identity loss", targetSupportsIdentityLoss, {
    after: (configDraft) => {
      const issues = [];
      if (String(configDraft.identityLossMinCos ?? "").trim()) {
        const minCos = numberFromDraft(configDraft.identityLossMinCos);
        if (minCos === null || minCos < -1 || minCos > 1) {
          issues.push(["identityLossMinCos", "Identity gate must be between -1 and 1"]);
        }
      }
      if (!identityLossReferenceOptions.includes(asText(configDraft.identityLossReference).trim())) {
        issues.push(["identityLossReference", `Identity reference must be one of ${identityLossReferenceOptions.join(", ")}`]);
      }
      return issues;
    },
    extras: (configDraft) => ({
      identityLossMinCos: numberFromDraft(configDraft.identityLossMinCos),
      identityLossReference: asText(configDraft.identityLossReference).trim(),
    }),
  }),
  faceLossSpec("faceLandmarkLoss", "Face landmark loss", targetSupportsFaceLandmarkLoss),
  ...latentPerceptualLosses.map((loss) => ({
    family: "latent",
    prefix: loss.prefix,
    name: loss.label,
    what: `the ${loss.label} loss`,
    weightMax: loss.weightMax,
    everyMax: loss.everyMax,
    window: [0, loss.maxTDefault],
    supported: (target) => targetSupportsLatentLoss(target, loss),
    refusal: (target, configDraft) => latentLossCombinationRefusal(target, configDraft, loss),
  })),
];

// The draft fields every auxiliary loss shares, read from a target's `advanced` defaults.
function auxLossesDraft(advanced) {
  const draft = {};
  for (const { prefix } of auxLossSpecs) {
    for (const knob of auxLossKnobs) {
      draft[prefix + knob] = numericDraft(advanced?.[prefix + knob]);
    }
  }
  return draft;
}

// Field issues for one enabled auxiliary loss — the API's bounds (E6): weight in [0, weightMax], a
// [0, 1] noise window with min <= max, and a whole alternation period in [1, everyMax]. A weight on a
// target that does not support the loss names no input (field null): the toggle is hidden there, so
// the value can only arrive from a carried-over draft, and the API refuses it anyway. A refused
// combination (full fine-tune, no-video LTX-2.5 workflow) names the weight key, like the API: the
// toggle stays visible on a supporting target, so the user can untick it there.
function auxLossIssues(configDraft, selectedTarget, spec) {
  const key = (knob) => spec.prefix + knob;
  const issues = [];
  const weight = numberFromDraft(configDraft[key("Weight")]);
  if (weight === null || weight < 0 || weight > spec.weightMax) {
    issues.push([key("Weight"), `${spec.name} weight must be between 0 and ${spec.weightMax}`]);
    if (!spec.lenient) return issues;
  } else if (weight > 0 && selectedTarget) {
    if (!spec.supported(selectedTarget)) {
      return [[null, `This target does not support ${spec.what} — clear it or pick a supporting target`]];
    }
    const refusal = spec.refusal(selectedTarget, configDraft);
    if (refusal) return [[key("Weight"), refusal]];
  }
  issues.push(...(spec.before?.(configDraft) ?? []));
  const bounds = {};
  for (const knob of ["MinT", "MaxT"]) {
    if (!String(configDraft[key(knob)] ?? "").trim()) continue;
    const t = numberFromDraft(configDraft[key(knob)]);
    if (t === null || t < 0 || t > 1) {
      issues.push([key(knob), "Noise window bounds must be between 0 and 1"]);
    } else {
      bounds[knob] = t;
    }
  }
  if ((bounds.MinT ?? spec.window[0]) > (bounds.MaxT ?? spec.window[1])) {
    issues.push([
      key("MaxT"),
      bounds.MaxT === undefined
        ? `Noise window max must be at least its min — it is empty and its default is now ${spec.window[1]}`
        : "Noise window max must be at least its min",
    ]);
  }
  if (String(configDraft[key("Every")] ?? "").trim()) {
    const every = numberFromDraft(configDraft[key("Every")]);
    if (every === null || !Number.isInteger(every) || every < 1 || every > spec.everyMax) {
      issues.push([key("Every"), `Alternation period must be a whole number from 1 to ${spec.everyMax}`]);
    }
  }
  issues.push(...(spec.after?.(configDraft, selectedTarget, spec.prefix) ?? []));
  return issues;
}

// The body losses' own knobs: the subject-restricted normal loss and the shape loss's cosine gate.
function bodyLossExtraIssues(configDraft, selectedTarget, prefix) {
  const issues = [];
  if (prefix === "normal" && configDraft.normalRestrictToSubject) {
    if (selectedTarget?.ui?.subjectRestrictedNormalLoss === false) {
      // Mirrors the API: LTX-2.5's prepared latent bundles carry no image a mask can align with.
      // The toggle is hidden there, so a carried-over `true` names no input.
      issues.push([null, "LTX-2.5 cannot restrict the normal loss to the subject — clear it or pick another target"]);
    }
    // Its subject-mask coverage requirement is checked once in configValidation, on the field the
    // API names (`subjectMaskConsumerField`).
  }
  if (prefix === "bodyShape" && String(configDraft.bodyShapeMinCos ?? "").trim()) {
    const c = numberFromDraft(configDraft.bodyShapeMinCos);
    if (c === null || c < -1 || c > 1) {
      issues.push(["bodyShapeMinCos", "Shape cosine gate must be between -1 and 1"]);
    }
  }
  return issues;
}

// Field issues for every enabled auxiliary loss (of `family` when given), in spec order.
function auxLossesIssues(configDraft, selectedTarget) {
  return auxLossSpecs
    .filter((spec) => auxLossOn(configDraft, spec.prefix))
    .flatMap((spec) => auxLossIssues(configDraft, selectedTarget, spec));
}

// The auxiliary-loss keys a job snapshot carries: none for a loss that is off (a default job's
// snapshot is unchanged); its weight plus every set knob while on (unset knobs take the API
// defaults).
function auxLossesSnapshot(configDraft) {
  const snapshot = {};
  for (const spec of auxLossSpecs) {
    if (!auxLossOn(configDraft, spec.prefix)) continue;
    Object.assign(
      snapshot,
      compactObject({
        ...Object.fromEntries(
          auxLossKnobs.map((knob) => [spec.prefix + knob, numberFromDraft(configDraft[spec.prefix + knob])]),
        ),
        ...spec.extras?.(configDraft),
      }),
    );
  }
  return snapshot;
}
