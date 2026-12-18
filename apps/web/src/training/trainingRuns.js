import { API_BASE_URL } from "../api.js";
import { loraTargetModulesDraft, samplePromptsFromTrigger } from "./trainingConfig.js";
import { IRIS_TRAINING_KERNEL } from "./irisOptions.js";

// Convert a training-sample record into an asset-shaped object that AssetThumbnail
// (via assetUrl) can render. Worker emits {url, relativePath, step, prompt}; we
// translate to either { url } (when relative) or { file: { path } } (when path-
// based) so the shared component renders identically to other thumbnails.
function trainingSampleToAsset(sample, projectId, label, key) {
  if (sample?.url) {
    let relative = sample.url;
    if (sample.url.startsWith(API_BASE_URL)) {
      relative = sample.url.slice(API_BASE_URL.length);
    }
    return { id: key, type: "image", projectId, url: relative, displayName: label };
  }
  if (sample?.relativePath) {
    return {
      id: key,
      type: "image",
      projectId,
      file: { path: sample.relativePath, mimeType: "image/png" },
      displayName: label,
    };
  }
  return null;
}

function trainingSampleIdentity(sample, index) {
  return sample?.relativePath ?? sample?.path ?? sample?.url ?? `${sample?.step ?? "sample"}-${sample?.prompt ?? ""}-${index}`;
}

function allTrainingSamples(job) {
  const samples = Array.isArray(job.result?.trainingSamples) ? job.result.trainingSamples : [];
  const latest = Array.isArray(job.result?.latestTrainingSamples) ? job.result.latestTrainingSamples : [];
  const seen = new Set();
  return [...samples, ...latest].filter((sample, index) => {
    const key = trainingSampleIdentity(sample, index);
    if (seen.has(key)) {
      return false;
    }
    seen.add(key);
    return true;
  });
}

function sampleStepKey(sample, index) {
  const numeric = Number(sample?.step);
  return Number.isFinite(numeric) && numeric > 0 ? `step-${numeric}` : `sample-${index}`;
}

function sampleStepValue(samples, fallbackIndex) {
  const numeric = Number(samples[0]?.step);
  return Number.isFinite(numeric) && numeric > 0 ? numeric : fallbackIndex;
}

// Resolve all training-sample cycles for a job. Each sampling step gets its own
// worker-card section so newer cycles stack above older cycles instead of
// replacing them.
export function trainingSampleGroups(job, projectId) {
  const samples = allTrainingSamples(job);
  const samplePrompts = Array.isArray(job.result?.samplePrompts)
    ? job.result.samplePrompts
    : samplePromptsFromTrigger(job.payload?.plan?.config?.triggerWord);
  const grouped = [];
  const groupsByStep = new Map();
  samples.forEach((sample, index) => {
    const key = sampleStepKey(sample, index);
    if (!groupsByStep.has(key)) {
      const group = { key, firstIndex: index, samples: [] };
      groupsByStep.set(key, group);
      grouped.push(group);
    }
    groupsByStep.get(key).samples.push(sample);
  });

  return grouped
    .map((group, index) => {
      const step = sampleStepValue(group.samples, group.firstIndex);
      return { ...group, chronologicalSampleNumber: index + 1, step };
    })
    .sort((a, b) => b.step - a.step)
    .map((group) => {
      const stepLabel = Number.isFinite(Number(group.samples[0]?.step)) ? ` - Step ${group.samples[0].step}` : "";
      const assets = group.samples.map((sample, index) => {
        const prompt = sample?.prompt ?? samplePrompts[index] ?? `Sample ${index + 1}`;
        return trainingSampleToAsset(
          sample,
          projectId,
          prompt,
          `${job.id}-sample-${group.key}-${trainingSampleIdentity(sample, index)}`,
        );
      }).filter(Boolean);
      return {
        id: `${job.id}-sample-group-${group.key}`,
        label: `Sample #${group.chronologicalSampleNumber}${stepLabel}`,
        assets,
      };
    })
    .filter((group) => group.assets.length);
}

// A stopped Iris run that left a complete checkpoint resumes only through New training's Iris
// resume picker (`resumeFromJobId`): the generic retry refuses a checkpointed Iris run, and Iris
// never takes a retry's `resume`. One stopped before its first checkpoint can only restart from
// step 0, which the retry allows. The saved-runs API reports which (`irisResumable`, from disk).
export function isResumableStoppedIrisRun(job) {
  return job.payload?.plan?.target?.kernel === IRIS_TRAINING_KERNEL &&
    ["canceled", "interrupted"].includes(job.status) && job.irisResumable === true;
}

export function savedRunTargetId(job) {
  return job?.payload?.plan?.target?.targetId ?? job?.payload?.targetId ?? "";
}

export function savedRunDatasetId(job) {
  return job?.payload?.plan?.dataset?.datasetId ?? job?.payload?.datasetId ?? "";
}

// A resume continues the SAME adapter: the API refuses a different network type, and the
// checkpoint's factors fix the rank, alpha, LoKr factor and target modules. Carry them from the
// saved plan into the freshly seeded draft (which holds the target's defaults).
export function savedRunAdapterDraft(job) {
  const config = job?.payload?.plan?.config ?? {};
  const advanced = config.advanced ?? {};
  const fields = { networkType: String(advanced.networkType ?? "").trim() || "lora" };
  if (Number.isFinite(config.rank)) fields.rank = String(config.rank);
  if (Number.isFinite(config.alpha)) fields.alpha = String(config.alpha);
  if (Number.isFinite(advanced.decomposeFactor)) fields.decomposeFactor = String(advanced.decomposeFactor);
  if (Array.isArray(advanced.loraTargetModules)) fields.loraTargetModules = loraTargetModulesDraft(advanced.loraTargetModules);
  return fields;
}
