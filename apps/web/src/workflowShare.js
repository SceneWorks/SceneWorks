// Reading a dropped/imported asset's embedded workflow, and turning it into the recipe shape its
// destination studio can be prefilled with (sc-15951, epic 15945).
//
// The envelope contract is `docs/workflow-share-envelope.md`; the resolution report is
// `crates/sceneworks-core/src/workflow_resolution.rs`. Nothing here re-derives either — this
// module only bridges the two onto the shape the destination studio's existing replay seam accepts
// (`recipe.normalizedSettings` / `recipe.rawAdapterSettings`, read by Image Studio and Video Studio).
//
// # The one rule
//
// **Import what resolves, name what does not, never silently substitute.** Every requirement the
// report had to look up — the model, each LoRA, each style axis — is prefilled ONLY in
// `resolved` state. A requirement in any other state is left out of the recipe entirely and is
// named by the panel instead, because the alternatives are both lies: prefilling a catalog id the
// studio's own pickers filter out (they drop `installState === "missing"` rows) drops it
// silently, and falling back to a default model would reproduce someone else's image with our
// model.
//
// The same rule has a second half, and it is the one this module got wrong first: a knob that
// travels in the envelope but reaches no destination-studio control is ALSO a silent substitution —
// the studio keeps whatever it was already on while the panel says "PiD decoder — On". So
// [`ADVANCED_PREFILL`] below is the single table both halves read: the recipe carries exactly the
// keys the studio applies, and the panel marks exactly the rest as not restored.

// `status` values of `POST /api/v1/workflows/inspect`. Both keys are always present in the body,
// so a reader branches on `status` rather than on the absence of `workflow`.
import { isIdeogram46 } from "./ideogram46.js";
import { isFlux3ImageModel, servedBackend } from "./modelEligibility.js";
import { reacquireMossTensors } from "./mossImageAdvanced.js";
import { outgoingRefModComposition } from "./refModComposition.js";
import { LTX23_CONTINUITY_MODEL } from "./constants.js";
import { lowResStartMaxK } from "./lowResStart.js";
export const WORKFLOW_STATUS_WORKFLOW = "workflow";
export const WORKFLOW_STATUS_NO_WORKFLOW = "no_workflow";
export const WORKFLOW_SHARE_SCHEMA_VERSION = 2;
export const WORKFLOW_SHARE_LEGACY_VERSION = 1;
export const OMITTED_LOW_RES_START = "advanced.lowResStart";
export const OMITTED_CHAINED_DENOISE_PASSES = "advanced.chainedDenoisePasses";

export function isLowResStartActive(lowResStart) {
  return lowResStart !== undefined && lowResStart !== null && lowResStart !== false;
}

export function isChainedDenoisePassesActive(chained) {
  return chained !== undefined && chained !== null && chained !== false;
}

export function workflowShareSchemaVersion(shareOrOptions) {
  const advanced = shareOrOptions?.advanced !== undefined
    ? shareOrOptions.advanced
    : shareOrOptions;
  return (isLowResStartActive(advanced?.lowResStart) || isChainedDenoisePassesActive(advanced?.chainedDenoisePasses))
    ? WORKFLOW_SHARE_SCHEMA_VERSION
    : WORKFLOW_SHARE_LEGACY_VERSION;
}

export function validateLowResStartShare(share) {
  if (!share || typeof share !== "object" || Array.isArray(share)) {
    return { ok: false, code: "NotAnObject", field: "workflow" };
  }
  const schemaVersion = share.schemaVersion;
  if (schemaVersion === undefined || schemaVersion === null) {
    return { ok: false, code: "MissingSchemaVersion", field: "schemaVersion" };
  }
  if (!Number.isInteger(schemaVersion) || schemaVersion < 1) {
    return { ok: false, code: "Malformed", field: "schemaVersion" };
  }
  if (schemaVersion > WORKFLOW_SHARE_SCHEMA_VERSION) {
    return {
      ok: false,
      code: "UnsupportedSchemaVersion",
      field: "schemaVersion",
      file: schemaVersion,
      supported: WORKFLOW_SHARE_SCHEMA_VERSION,
    };
  }
  const lowRes = share.advanced?.lowResStart;
  if (!isLowResStartActive(lowRes)) {
    return { ok: true, schemaVersion };
  }
  if (typeof lowRes !== "object" || Array.isArray(lowRes)) {
    return { ok: false, code: "Malformed", field: "advanced.lowResStart" };
  }
  if (lowRes.version === undefined || lowRes.version === null) {
    return { ok: false, code: "MissingRecipeVersion", field: "advanced.lowResStart.version" };
  }
  if (lowRes.version !== 1) {
    return {
      ok: false,
      code: "UnsupportedSchemaVersion",
      field: "advanced.lowResStart.version",
      version: lowRes.version,
      supported: 1,
    };
  }
  if (schemaVersion < WORKFLOW_SHARE_SCHEMA_VERSION) {
    return {
      ok: false,
      code: "Malformed",
      field: "schemaVersion",
      detail: "active lowResStart requires schemaVersion 2",
    };
  }
  for (const key of Object.keys(lowRes)) {
    if (key !== "version" && key !== "k" && key !== "scale") {
      return { ok: false, code: "Malformed", field: `advanced.lowResStart.${key}` };
    }
  }
  if (!Number.isInteger(lowRes.k) || lowRes.k < 1) {
    return { ok: false, code: "Malformed", field: "advanced.lowResStart.k" };
  }
  if (typeof lowRes.scale !== "number" || !Number.isFinite(lowRes.scale) || lowRes.scale < 0.25 || lowRes.scale > 0.9) {
    return { ok: false, code: "Malformed", field: "advanced.lowResStart.scale" };
  }
  return { ok: true, schemaVersion };
}

const CHAINED_PASS_ALLOWED_KEYS = new Set([
  "pass_role",
  "steps",
  "sampler",
  "scheduler",
  "denoise",
  "guidance",
  "guidance_operator",
  "adapters",
  "transition",
  "estimate_source",
  "history",
  "seed_policy",
  "target_streams",
]);

function isValidU64DecimalString(value) {
  if (typeof value !== "string" || !/^\d+$/.test(value)) return false;
  try {
    const parsed = BigInt(value);
    return parsed >= 0n && parsed <= 18446744073709551615n;
  } catch {
    return false;
  }
}

const CHAINED_TRANSITION_KINDS = new Set([
  "start",
  "continue",
  "renoise",
  "latent_resample",
  "pixel_round_trip",
  "route_supplied",
]);
const CHAINED_SEED_POLICY_KINDS = new Set([
  "absolute_domain_separated",
  "legacy_pass_seed",
  "explicit",
]);
const WHOLE_JOB_LIMITS_V1 = {
  max_authored_passes: 16,
  max_total_passes_per_sample: 32,
  max_expanded_passes: 256,
  max_executed_outer_steps: 16384,
  max_solver_evaluations: 65536,
  max_endpoint_evaluations: 1024,
  max_retained_output_bytes: 4 * 1024 * 1024 * 1024,
  max_fresh_schedule_steps: 16384,
};

function validateChainedPassTransition(transition, passIndex) {
  const field = `advanced.chainedDenoisePasses.passes[${passIndex}].transition`;
  if (transition === undefined || transition === null) {
    return { ok: true, kind: passIndex === 0 ? "start" : "renoise" };
  }
  if (typeof transition !== "object" || Array.isArray(transition)) {
    return { ok: false, code: "Malformed", field };
  }
  const kind = transition.kind;
  if (typeof kind !== "string" || !CHAINED_TRANSITION_KINDS.has(kind)) {
    return { ok: false, code: "Malformed", field };
  }
  const keys = Object.keys(transition);
  if (kind === "start" || kind === "continue" || kind === "renoise") {
    if (keys.some((k) => k !== "kind")) {
      return { ok: false, code: "Malformed", field };
    }
    if (passIndex === 0 && kind === "continue") {
      return { ok: false, code: "Malformed", field };
    }
    if (passIndex > 0 && kind === "start") {
      return { ok: false, code: "Malformed", field };
    }
  } else if (kind === "latent_resample") {
    if (keys.some((k) => k !== "kind" && k !== "spatial_factor" && k !== "temporal_factor")) {
      return { ok: false, code: "Malformed", field };
    }
    const sf = transition.spatial_factor;
    const tf = transition.temporal_factor;
    if (
      !Array.isArray(sf) ||
      sf.length !== 2 ||
      !Number.isInteger(sf[0]) ||
      !Number.isInteger(sf[1]) ||
      sf[0] < 1 ||
      sf[0] > 65535 ||
      sf[1] < 1 ||
      sf[1] > 65535 ||
      !Number.isInteger(tf) ||
      tf < 1 ||
      tf > 65535
    ) {
      return { ok: false, code: "Malformed", field };
    }
  } else if (kind === "pixel_round_trip") {
    if (keys.some((k) => k !== "kind" && k !== "width" && k !== "height")) {
      return { ok: false, code: "Malformed", field };
    }
    const w = transition.width;
    const h = transition.height;
    if (
      !Number.isInteger(w) ||
      !Number.isInteger(h) ||
      w < 1 ||
      w > 4294967295 ||
      h < 1 ||
      h > 4294967295
    ) {
      return { ok: false, code: "Malformed", field };
    }
  } else if (kind === "route_supplied") {
    if (keys.some((k) => k !== "kind" && k !== "route_key")) {
      return { ok: false, code: "Malformed", field };
    }
    if (typeof transition.route_key !== "string" || !transition.route_key.trim()) {
      return { ok: false, code: "Malformed", field };
    }
  }
  return { ok: true, kind };
}

function chainedSolverStages(sampler) {
  switch (String(sampler || "euler").trim().toLowerCase()) {
    case "rk4":
      return 4;
    case "heun":
    case "heunpp2":
    case "dpmpp_sde":
    case "dpmpp_2s":
    case "dpmpp_2s_ancestral":
    case "midpoint":
      return 2;
    default:
      return 1;
  }
}

function chainedPassWithinWholeJobLimits(share, chained, modelEntry) {
  const rawLimits =
    modelEntry?.feature_details?.chained_denoise_passes?.parameter_schema?.passes?.whole_job_limits ??
    modelEntry?.whole_job_work_limits ??
    null;
  const limits = { ...WHOLE_JOB_LIMITS_V1 };
  if (rawLimits && typeof rawLimits === "object") {
    if (rawLimits.version !== 1) return false;
    for (const key of Object.keys(WHOLE_JOB_LIMITS_V1)) {
      if (typeof rawLimits[key] === "number" && Number.isFinite(rawLimits[key])) {
        limits[key] = rawLimits[key];
      }
    }
  }
  const passes = chained.passes;
  if (passes.length > limits.max_authored_passes) return false;
  const batchLen = Array.isArray(share.prompts) && share.prompts.length > 0 ? share.prompts.length : 1;
  const count = Number.isInteger(share.count) && share.count > 0 ? share.count : 1;
  const sampleCount = batchLen * count;
  const totalPasses = passes.length;
  if (totalPasses > limits.max_total_passes_per_sample) return false;
  if (sampleCount * totalPasses > limits.max_expanded_passes) return false;

  const defaultSteps = Number(modelEntry?.defaults?.steps ?? 28) || 28;
  const requestSteps = Number(share.advanced?.steps);
  const reqSteps = Number.isInteger(requestSteps) && requestSteps > 0 ? requestSteps : null;
  const defaultSampler =
    typeof modelEntry?.defaults?.sampler === "string" &&
    modelEntry.defaults.sampler.trim() &&
    modelEntry.defaults.sampler !== "default"
      ? modelEntry.defaults.sampler.trim()
      : "euler";
  const requestSampler =
    typeof share.advanced?.sampler === "string" &&
    share.advanced.sampler.trim() &&
    share.advanced.sampler !== "default"
      ? share.advanced.sampler.trim()
      : null;
  const explicitSg =
    share.sceneworksWorkflow === "audio"
      ? modelEntry?.audio?.supportsGuidance
      : modelEntry?.image?.supportsGuidance;
  const supportsGuidance =
    typeof explicitSg === "boolean"
      ? explicitSg
      : Number(modelEntry?.defaults?.guidanceScale ?? 0) > 0 ||
        modelEntry?.limits?.guidanceScale != null;
  const pagActive = Number(share.advanced?.pag?.scale ?? 0) > 0;
  const reqGuidance =
    typeof share.advanced?.guidanceScale === "number" && Number.isFinite(share.advanced.guidanceScale)
      ? share.advanced.guidanceScale
      : null;

  let perSampleSteps = 0;
  let perSampleEvals = 0;
  let perSampleEndpoints = 0;
  let curW = Number.isInteger(share.width) && share.width > 0 ? share.width : 1024;
  let curH = Number.isInteger(share.height) && share.height > 0 ? share.height : 1024;

  for (let i = 0; i < passes.length; i += 1) {
    const pass = passes[i];
    const steps = pass.steps ?? reqSteps ?? defaultSteps;
    const denoise = pass.denoise ?? 1.0;
    if (denoise <= 0.9999) {
      const expandedSchedule = Math.floor(steps / denoise);
      if (!Number.isFinite(expandedSchedule) || expandedSchedule > limits.max_fresh_schedule_steps) {
        return false;
      }
    }
    const sampler = pass.sampler || requestSampler || defaultSampler;
    const guidance = pass.guidance ?? reqGuidance;
    let guidanceMult = 1;
    if (supportsGuidance) {
      const cfgActive = guidance == null || guidance > 1.0;
      if (pagActive || pass.guidance_operator === "pag") {
        guidanceMult = cfgActive ? 3 : 2;
      } else if (pass.guidance_operator === "cfg_pp") {
        guidanceMult = 2;
      } else {
        guidanceMult = cfgActive ? 2 : 1;
      }
    }
    const evalsPerStep = chainedSolverStages(sampler) * guidanceMult;
    perSampleSteps += steps;
    perSampleEvals += steps * evalsPerStep;

    const t = pass.transition;
    if (t?.kind === "pixel_round_trip") {
      curW = t.width;
      curH = t.height;
    } else if (t?.kind === "latent_resample") {
      curW *= t.spatial_factor[0];
      curH *= t.spatial_factor[1];
    }
    const next = passes[i + 1];
    if (next) {
      const nextKind = next.transition?.kind ?? "renoise";
      if (nextKind === "renoise" || nextKind === "latent_resample" || nextKind === "pixel_round_trip") {
        if (next.estimate_source !== "previous_evaluation") {
          perSampleEndpoints += 1;
        }
      }
    }
  }
  if (sampleCount * perSampleSteps > limits.max_executed_outer_steps) return false;
  if (sampleCount * perSampleEndpoints > limits.max_endpoint_evaluations) return false;
  if (sampleCount * (perSampleEvals + perSampleEndpoints) > limits.max_solver_evaluations) return false;
  if (share.sceneworksWorkflow !== "audio") {
    const channels = share.advanced?.transparentBackground ? 4 : 3;
    const retainedBytes = sampleCount * curW * curH * channels;
    if (!Number.isFinite(retainedBytes) || retainedBytes > limits.max_retained_output_bytes) {
      return false;
    }
  }
  return true;
}

export function validateChainedDenoisePassesShare(share) {
  if (!share || typeof share !== "object" || Array.isArray(share)) {
    return { ok: false, code: "NotAnObject", field: "workflow" };
  }
  const schemaVersion = share.schemaVersion;
  if (schemaVersion === undefined || schemaVersion === null) {
    return { ok: false, code: "MissingSchemaVersion", field: "schemaVersion" };
  }
  if (!Number.isInteger(schemaVersion) || schemaVersion < 1) {
    return { ok: false, code: "Malformed", field: "schemaVersion" };
  }
  if (schemaVersion > WORKFLOW_SHARE_SCHEMA_VERSION) {
    return {
      ok: false,
      code: "UnsupportedSchemaVersion",
      field: "schemaVersion",
      file: schemaVersion,
      supported: WORKFLOW_SHARE_SCHEMA_VERSION,
    };
  }
  const chained = share.advanced?.chainedDenoisePasses;
  if (!isChainedDenoisePassesActive(chained)) {
    return { ok: true, schemaVersion };
  }
  if (typeof chained !== "object" || Array.isArray(chained)) {
    return { ok: false, code: "Malformed", field: "advanced.chainedDenoisePasses" };
  }
  if (chained.version === undefined || chained.version === null) {
    return { ok: false, code: "MissingRecipeVersion", field: "advanced.chainedDenoisePasses.version" };
  }
  if (chained.version !== 1) {
    return {
      ok: false,
      code: "UnsupportedSchemaVersion",
      field: "advanced.chainedDenoisePasses.version",
      version: chained.version,
      supported: 1,
    };
  }
  if (schemaVersion < WORKFLOW_SHARE_SCHEMA_VERSION) {
    return {
      ok: false,
      code: "Malformed",
      field: "schemaVersion",
      detail: "active chainedDenoisePasses requires schemaVersion 2",
    };
  }
  for (const key of Object.keys(chained)) {
    if (key !== "version" && key !== "passes") {
      return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.${key}` };
    }
  }
  if (!Array.isArray(chained.passes) || chained.passes.length === 0 || chained.passes.length > 16) {
    return { ok: false, code: "Malformed", field: "advanced.chainedDenoisePasses.passes" };
  }
  const seenRoles = new Set();
  for (let i = 0; i < chained.passes.length; i += 1) {
    const pass = chained.passes[i];
    if (!pass || typeof pass !== "object" || Array.isArray(pass)) {
      return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}]` };
    }
    for (const key of Object.keys(pass)) {
      if (!CHAINED_PASS_ALLOWED_KEYS.has(key)) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].${key}` };
      }
    }
    if (pass.pass_role !== undefined && pass.pass_role !== null) {
      if (typeof pass.pass_role !== "string" || !pass.pass_role.trim()) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].pass_role` };
      }
    }
    const effectiveRole =
      typeof pass.pass_role === "string" && pass.pass_role.trim()
        ? pass.pass_role.trim()
        : `user_pass_${i}`;
    if (seenRoles.has(effectiveRole)) {
      return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].pass_role` };
    }
    seenRoles.add(effectiveRole);
    if (pass.steps !== undefined && pass.steps !== null) {
      if (!Number.isInteger(pass.steps) || pass.steps < 1) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].steps` };
      }
    }
    if (pass.denoise !== undefined && pass.denoise !== null) {
      if (typeof pass.denoise !== "number" || !Number.isFinite(pass.denoise) || pass.denoise <= 0 || pass.denoise > 1) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].denoise` };
      }
    }
    const transitionCheck = validateChainedPassTransition(pass.transition, i);
    if (!transitionCheck.ok) {
      return transitionCheck;
    }
    if (pass.history !== undefined && pass.history !== null) {
      if (pass.history !== "reset" && pass.history !== "carry") {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].history` };
      }
      if (pass.history === "carry" && (i === 0 || transitionCheck.kind !== "continue")) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].history` };
      }
    }
    if (pass.seed_policy !== undefined && pass.seed_policy !== null) {
      if (typeof pass.seed_policy !== "object" || Array.isArray(pass.seed_policy)) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].seed_policy` };
      }
      const spKind = pass.seed_policy.kind;
      if (typeof spKind !== "string" || !CHAINED_SEED_POLICY_KINDS.has(spKind)) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].seed_policy` };
      }
      const spKeys = Object.keys(pass.seed_policy);
      if (spKind === "explicit") {
        if (spKeys.some((k) => k !== "kind" && k !== "seed") || !isValidU64DecimalString(pass.seed_policy.seed)) {
          return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].seed_policy.seed` };
        }
      } else if (spKeys.some((k) => k !== "kind")) {
        return { ok: false, code: "Malformed", field: `advanced.chainedDenoisePasses.passes[${i}].seed_policy` };
      }
    }
  }
  return { ok: true, schemaVersion };
}

const BUILTIN_LOW_RES_START_MODELS = {
  flux_schnell: {
    id: "flux_schnell",
    features: { low_res_start: true, chained_denoise_passes: true },
    defaults: { steps: 4 },
    resolution: { multipleOf: 16, minDimension: 256 },
  },
  flux_dev: {
    id: "flux_dev",
    features: { low_res_start: true, chained_denoise_passes: true },
    defaults: { steps: 28 },
    resolution: { multipleOf: 16, minDimension: 256 },
  },
};

function resolveLowResStartTargetModel(share, report = null, options = null) {
  const substituteModelId = options?.substituteModelId ?? null;
  const models = options?.models ?? [];
  const modelId = workflowModelId(report) ?? (substituteModelId || share?.model || null);
  if (!modelId) return null;
  const fromCatalog = Array.isArray(models)
    ? models.find((entry) => entry?.id === modelId)
    : null;
  return (
    fromCatalog ??
    BUILTIN_LOW_RES_START_MODELS[modelId] ?? {
      id: modelId,
      features: { low_res_start: false, chained_denoise_passes: false },
    }
  );
}

function concreteAllowed(entry, key) {
  const raw = entry?.limits?.[key];
  if (!Array.isArray(raw)) return null;
  const set = new Set(raw.map((s) => (typeof s === "string" ? s.trim() : "")).filter((s) => s && s !== "default"));
  return set.size ? set : null;
}

function chainedPassCompatibleWithModel(share, chained, entry) {
  const kind = share.sceneworksWorkflow === "audio" ? "audio" : "image";
  const samplers = concreteAllowed(entry, "samplers");
  const schedulers = concreteAllowed(entry, "schedulers");
  const methods = concreteAllowed(entry, "guidanceMethods");
  const limits = entry?.limits;
  const stepMenu = Array.isArray(limits?.steps) ? limits.steps.filter((v) => Number.isInteger(v) && v > 0) : [];
  const explicitSg = kind === "audio" ? entry?.audio?.supportsGuidance : entry?.image?.supportsGuidance;
  const hasGuidance = typeof explicitSg === "boolean"
    ? explicitSg
    : Number(entry?.defaults?.guidanceScale ?? 0) > 0 || limits?.guidanceScale != null;
  const hasPag = Boolean(entry?.pag && typeof entry.pag === "object");
  const czs = share.advanced?.cfgZeroStar === true;
  for (const pass of chained?.passes ?? []) {
    if (pass.steps != null) {
      if (stepMenu.length ? !stepMenu.includes(pass.steps)
        : (limits?.hardMinSteps > 0 && pass.steps < limits.hardMinSteps) || (limits?.hardMaxSteps > 0 && pass.steps > limits.hardMaxSteps)) {
        return false;
      }
    }
    if (!hasGuidance && pass.guidance != null) return false;
    if (pass.sampler && samplers && !samplers.has(pass.sampler.trim())) return false;
    if (pass.scheduler && schedulers && !schedulers.has(pass.scheduler.trim())) return false;
    if (pass.guidance_operator) {
      const op = pass.guidance_operator.trim();
      if (!hasGuidance || (op === "pag" && !hasPag) || (czs && op !== "cfg_zero_star")) return false;
      if ((op === "apg" || op === "cfg_pp") && methods && !methods.has(op)) return false;
    }
    if (kind === "audio" && pass.transition) {
      if (pass.transition.kind === "pixel_round_trip") return false;
      if (pass.transition.kind === "latent_resample" && (pass.transition.spatial_factor?.[0] !== 1 || pass.transition.spatial_factor?.[1] !== 1)) return false;
    }
  }
  return true;
}

function chainedValidationRefusesChainedPasses(v) {
  if (v?.state !== "invalid") return false;
  const f = String(v.refusal?.field ?? "");
  return !f || f === "advanced.chainedDenoisePasses" || f.startsWith("advanced.chainedDenoisePasses.") || f === "advanced.cfgZeroStar";
}

export function revalidatePortableWorkflowShare(share, modelEntry = null, options = null) {
  if (!share || typeof share !== "object") return share;
  const nextShare = structuredClone(share);
  const effectiveModelEntry = modelEntry ?? resolveLowResStartTargetModel(share);
  const omittedSet = new Set(Array.isArray(share.omitted) ? share.omitted : []);

  const lowRes = nextShare.advanced?.lowResStart;
  if (isLowResStartActive(lowRes)) {
    const check = validateLowResStartShare({
      ...share,
      schemaVersion: share.schemaVersion ?? WORKFLOW_SHARE_SCHEMA_VERSION,
    });
    const workflowOk = !share.sceneworksWorkflow || share.sceneworksWorkflow === "image";
    const modeOk = !share.mode || share.mode === "text_to_image";
    const supportsRoute = effectiveModelEntry?.features?.low_res_start === true;
    const firstPassSteps = Number(share.advanced?.chainedDenoisePasses?.passes?.[0]?.steps);
    const steps =
      Number.isInteger(firstPassSteps) && firstPassSteps > 0
        ? firstPassSteps
        : Number(share.advanced?.steps ?? effectiveModelEntry?.defaults?.steps ?? 0);
    const stepsOk =
      !(Number.isFinite(steps) && steps > 0) || lowRes.k <= lowResStartMaxK(steps);
    const hasPhases = Array.isArray(share.advanced?.phases) && share.advanced.phases.length > 0;
    let dimsOk = true;
    if (Number.isFinite(share.width) && Number.isFinite(share.height)) {
      const quantum = Number(effectiveModelEntry?.resolution?.multipleOf ?? 16) || 16;
      const minDim = Number(effectiveModelEntry?.resolution?.minDimension ?? 256) || 256;
      const scale32 = Math.fround(lowRes.scale);
      const lowW = Math.floor((share.width * scale32) / quantum) * quantum;
      const lowH = Math.floor((share.height * scale32) / quantum) * quantum;
      dimsOk =
        share.width % quantum === 0 &&
        share.height % quantum === 0 &&
        lowW >= minDim &&
        lowH >= minDim &&
        lowW < share.width &&
        lowH < share.height;
    }
    if (!check.ok || !workflowOk || !modeOk || !supportsRoute || !stepsOk || hasPhases || !dimsOk) {
      if (nextShare.advanced && typeof nextShare.advanced === "object") {
        delete nextShare.advanced.lowResStart;
      }
      omittedSet.add(OMITTED_LOW_RES_START);
    }
  } else if (nextShare.advanced && typeof nextShare.advanced === "object") {
    delete nextShare.advanced.lowResStart;
  }

  const chained = nextShare.advanced?.chainedDenoisePasses;
  if (isChainedDenoisePassesActive(chained)) {
    const check = validateChainedDenoisePassesShare({
      ...share,
      schemaVersion: share.schemaVersion ?? WORKFLOW_SHARE_SCHEMA_VERSION,
    });
    const workflowOk = !share.sceneworksWorkflow || share.sceneworksWorkflow === "image" || share.sceneworksWorkflow === "audio";
    const supportsRoute = effectiveModelEntry?.features?.chained_denoise_passes === true;
    const hasPhases = Array.isArray(share.advanced?.phases) && share.advanced.phases.length > 0;
    const modelCompatible = check.ok && chainedPassCompatibleWithModel(share, chained, effectiveModelEntry);
    const withinLimits = check.ok && chainedPassWithinWholeJobLimits(share, chained, effectiveModelEntry);
    const refusedBySharedValidator = chainedValidationRefusesChainedPasses(options?.chainedValidation);
    if (
      !check.ok ||
      !workflowOk ||
      !supportsRoute ||
      hasPhases ||
      !modelCompatible ||
      !withinLimits ||
      refusedBySharedValidator
    ) {
      if (nextShare.advanced && typeof nextShare.advanced === "object") {
        delete nextShare.advanced.chainedDenoisePasses;
      }
      omittedSet.add(OMITTED_CHAINED_DENOISE_PASSES);
    }
  } else if (nextShare.advanced && typeof nextShare.advanced === "object") {
    delete nextShare.advanced.chainedDenoisePasses;
  }

  if (omittedSet.size > 0 || Array.isArray(share.omitted)) {
    nextShare.omitted = Array.from(omittedSet).sort();
  }
  nextShare.schemaVersion = workflowShareSchemaVersion(nextShare);
  return nextShare;
}

// The first eight bytes of every PNG (the signature the endpoint's own `NotPng` check reads).
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

// `MAX_WORKFLOW_INSPECT_BYTES` in `apps/rust-api/src/lib.rs`. Mirrored rather than fetched: it
// exists here to stop an upload that is already known to 413, and a client that is one release
// behind the server simply declines a file the server would have accepted, which is the safe way
// for the two to disagree.
export const MAX_WORKFLOW_INSPECT_BYTES = 512 * 1024 * 1024;

// A `Blob`'s bytes, through whichever reader this runtime has.
//
// `Blob.arrayBuffer` is the direct route and is what every shipping shell uses. jsdom's `Blob`
// does not implement it, and neither did some older WebViews — so `FileReader`, which every one
// of them has, is the fallback rather than the feature being unavailable off the browser.
function readBlobBytes(blob) {
  if (typeof blob.arrayBuffer === "function") {
    return blob.arrayBuffer().then((buffer) => new Uint8Array(buffer));
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error ?? new Error("Could not read the dropped file."));
    reader.onload = () => resolve(new Uint8Array(reader.result));
    reader.readAsArrayBuffer(blob);
  });
}

// Whether a blob's first eight bytes are the PNG signature.
//
// A range read (`Blob.slice`), not a load of the file — so it costs the same on an 8 KB icon and
// on a 700 MB scan. Deliberately says nothing about SIZE: "is this a PNG" and "would the server
// accept it" are different questions with different consumers, and the Image Editor
// (`editorSourceWorkflow.js`) needs the first one on files the second one refuses.
//
// Anything that throws (a permission-revoked drag, a runtime with neither `Blob.arrayBuffer` nor
// `FileReader`) answers `false`: a blob nobody can read the head of is not a PNG we can vouch for.
export async function blobIsPng(file) {
  if (!file || typeof file.slice !== "function") {
    return false;
  }
  const size = Number(file.size);
  if (!Number.isFinite(size) || size < PNG_SIGNATURE.length) {
    return false;
  }
  try {
    const bytes = await readBlobBytes(file.slice(0, PNG_SIGNATURE.length));
    return PNG_SIGNATURE.every((byte, index) => bytes[index] === byte);
  } catch {
    return false;
  }
}

// Whether a dropped file is worth sending to `POST /api/v1/workflows/inspect`.
//
// This is the whole reason the drop path does not just POST whatever it was given. The endpoint
// stages the entire body to disk BEFORE it looks at the first byte, and a scan miss is O(file) —
// so dragging a 400 MB TIFF onto the app would upload 400 MB to be told "not a PNG". Two cheap
// local checks close that:
//
// * **The PNG signature** ([`blobIsPng`]). Only a PNG can carry the chunk at all, so anything else
//   is rejected here and the drop stays exactly today's silent swallow.
// * **The server's own cap**, so a file guaranteed to come back 413 is never sent.
//
// A `false` here is NOT "this file has no workflow" — it is "nobody looked". The drop path can
// treat the two the same because its alternative is today's silent swallow; the Image Editor
// cannot, and keeps them apart (`editorSourceWorkflow.js`).
export async function looksLikeWorkflowCandidate(file) {
  const size = Number(file?.size);
  if (!Number.isFinite(size) || size > MAX_WORKFLOW_INSPECT_BYTES) {
    return false;
  }
  if (file?.name?.endsWith(".sceneworks-workflow.json")) return size > 0 && size <= 160 * 1024;
  return blobIsPng(file);
}

// ---- The envelope an already-imported asset is carrying -------------------------------------

// `IMPORTED_WORKFLOW_KEY` in `crates/sceneworks-core/src/project_store/uploads.rs`, mirrored.
//
// Import clears this key unconditionally before writing its own, so what is under it is either the
// envelope THIS install's reader parsed and sanitized, or nothing — a caller-supplied
// `provenance.importedWorkflow` cannot masquerade as one (`docs/workflow-share-envelope.md`, "The
// trust boundary on import").
export const IMPORTED_WORKFLOW_KEY = "importedWorkflow";

// The envelope an imported asset carries, or null.
//
// The one predicate behind "Use this recipe appears on imported assets carrying a workflow, and
// nowhere else". Deliberately not a truthiness check on `extra`: an asset imported from any of the
// billions of PNGs with no SceneWorks chunk in them has an `extra` and no key under it, and that is
// the common case rather than the edge one.
export function assetImportedWorkflow(asset) {
  const stored = asset?.extra?.[IMPORTED_WORKFLOW_KEY];
  return stored && typeof stored === "object" ? stored : null;
}

// ---- Reading the report -------------------------------------------------------------------

function requirementResolved(requirement) {
  return requirement?.state === "resolved";
}

// The local catalog id to prefill for a looked-up requirement, or null.
//
// `catalogId` is set whenever the report MATCHED a row, including one that is merely installable.
// The `resolved` gate on top of it is deliberate: the studio's model list
// (`generationModelsForType`) and its LoRA picker (`compatibleLoras`) both drop rows that are not
// on disk, so seeding an installable id would set a value with no option behind it — a blank
// control, or a selection that vanishes on the next render. Named in the panel instead.
function resolvedCatalogId(requirement) {
  return requirementResolved(requirement) ? (requirement.catalogId ?? null) : null;
}

// The model catalog id to select, or null when this install cannot resolve the envelope's model.
export function workflowModelId(report) {
  return resolvedCatalogId(report?.model);
}

// The `{ id, weight }` list the studio's LoRA picker can seed from — resolved entries only, in
// envelope order.
export function workflowLoras(report) {
  const requirements = Array.isArray(report?.loras) ? report.loras : [];
  return requirements
    .map((requirement) => {
      const id = resolvedCatalogId(requirement);
      if (!id) {
        return null;
      }
      return Number.isFinite(Number(requirement.weight))
        ? { id, weight: Number(requirement.weight) }
        : { id };
    })
    .filter(Boolean);
}

// Whether the live Style-catalog axis (`styleId`) resolved here.
//
// Gates the style round-trip: the studio re-selects its Style picker only when BOTH
// `rawAdapterSettings.styleId` and a string `rawAdapterSettings.stylePrompt` are present, and it
// then seeds the prompt box with the RAW pre-style prompt so submit recomposes. With the style
// absent from this catalog that recomposition cannot happen, so both keys are dropped and the
// already-composed `prompt` is used verbatim — which is the closest this install can get to the
// image that was shared.
function styleIdResolved(report) {
  const styles = Array.isArray(report?.styles) ? report.styles : [];
  const live = styles.find((style) => style.field === "styleId");
  return live ? requirementResolved(live) : false;
}

const APPEARANCE_REPLAY_KEYS = new Set(["appearance", "appearancePrompt", "appearanceNegativePrompt", "appearancePromptBatch"]);
function appearanceNeedsComposedStyle(share, report) {
  return Boolean(share?.advanced?.appearance && (share.styleId || share.advanced.styleId)) && !styleIdResolved(report);
}

// Every requirement that BLOCKS replay, as the sentences the report already wrote. The panel
// renders these; nothing here rewords them.
//
// `inputs` are deliberately absent, mirroring `ResolutionReport::runnable`
// (`crates/sceneworks-core/src/workflow_resolution.rs`), which excludes them for the reason
// written there: nothing on this machine could ever have supplied someone else's source image, so
// an input is a thing the user provides and not a thing this install lacks. Counting them here
// made the verdict read "2 things in this recipe cannot be reproduced on this install" for a
// perfectly runnable edit recipe whose only "problem" was that it starts from an image. The panel
// still renders every input row — the count is what excludes them.
export function workflowUnresolved(report) {
  if (!report) {
    return [];
  }
  const rows = [];
  if (report.model && report.model.state !== "resolved") {
    rows.push({ kind: "model", state: report.model.state, detail: report.model.detail });
  }
  for (const component of report.components ?? []) {
    if (component.state !== "resolved") rows.push({ kind: "component", state: component.state, detail: component.detail });
  }
  for (const lora of report.loras ?? []) {
    if (lora.state !== "resolved") {
      rows.push({ kind: "lora", state: lora.state, detail: lora.detail });
    }
  }
  for (const refMod of report.refMods ?? []) {
    if (refMod.state !== "resolved") {
      rows.push({ kind: "refMod", state: refMod.state, detail: refMod.detail });
    }
  }
  for (const style of report.styles ?? []) {
    if (style.state !== "resolved") {
      rows.push({ kind: "style", state: style.state, detail: style.detail });
    }
  }
  for (const entry of report.omitted ?? []) {
    rows.push({ kind: "omitted", state: "missing", detail: entry.detail });
  }
  return rows;
}

// ---- What the studio actually does with each allow-listed knob ------------------------------

// The three fates an `advanced` key can meet on the way into Image Studio.
export const PREFILL_CONTROL = "control"; // the replay effect sets a control from it
export const PREFILL_PROMPT = "prompt"; // applied, but as prompt text — the panel shows it there
export const PREFILL_NONE = "none"; // it travels, and this studio has nowhere to put it

// **The one table both halves of the panel read.**
//
// The envelope's allow-list is `ADVANCED_KEY_RULES` in `crates/sceneworks-core/src/workflow_share.rs`
// and is pinned to the `advanced-shared` table of `docs/workflow-share-envelope.md`. That list
// answers "may this key leave the machine?". It says nothing about whether the RECEIVING studio has
// a control for it — and those are different questions, because an image envelope carries keys from
// four lanes (the Image Studio, the standalone Detail pass, the Character studio's angle set, the
// interleaved-document lane) while this prefill lands in exactly one of them.
//
// Splitting that judgement across two places is what shipped ten knobs — `enhancePrompt`, `usePid`,
// `pidTarget`, `strength`, `textStyleGain`, `faceRestore`, `controlMode`, `controlScale`, `poses`,
// `phases` — displayed as ordinary "Settings" rows beside "Steps — 28" while none of them reached a
// control. The user was told a recipe replayed faithfully when it had not, which is the exact
// failure epic 15945 exists to prevent.
//
// So there is one table, and two readers of it:
//
// * `recipeFromWorkflowShare` copies across exactly the `control` / `prompt` keys, so the recipe
//   the studio receives contains nothing the studio ignores;
// * `workflowSettingRows` marks exactly the `none` keys as not restored, and
//   `workflowNotRestored` folds them into the panel's verdict.
//
// A key that appears in the envelope and NOT in this table is treated as `none`: rendered, marked
// as not restored, and left out of the recipe. The safe default is "the user is told", never "it
// quietly disappears".
export const ADVANCED_PREFILL = {
  lowResStart: { label: "Low-resolution start", prefill: PREFILL_CONTROL },
  chainedDenoisePasses: { label: "Chained denoise passes", prefill: PREFILL_CONTROL },
  mossImage: { label: "MOSS controls", prefill: PREFILL_CONTROL },
  mossImageEdit: { label: "MOSS edit controls", prefill: PREFILL_CONTROL },
  mossImageAdvanced: { label: "Native edit tensors and output", prefill: PREFILL_CONTROL },
  promptBatch: { label: "Native edit prompt batch", prefill: PREFILL_CONTROL },
  mossImageSampleIndex: { label: "Original batch output ordinal", prefill: PREFILL_NONE, detail: "The original output ordinal is provenance. Replay runs the full authored native batch with its exact inputs." },
  mossImageEditExecutionReport: { label: "MOSS edit execution receipt", prefill: PREFILL_NONE,
    detail: "Recorded provenance belongs to the exported image. A new edit computes its own receipt." },
  mossImageExecutionReport: { label: "MOSS execution receipt", prefill: PREFILL_NONE,
    detail: "Recorded provenance belongs to the exported image. A new generation computes its own receipt." },
  resolution: { label: "Resolution", prefill: PREFILL_CONTROL },
  // sc-15952 reclassified this. It was `PREFILL_PROMPT` on the reading that the panel shows its
  // content in the prompt block above the grid — true of `stylePrompt`, which the studio really
  // does read back (`rawSettings.stylePrompt`), and false of this one. The builder rehydrates from
  // `structuredPrompt.caption`, and the envelope reduces `structuredPrompt` to its SCALAR fields
  // and drops the caption object (`docs/workflow-share-envelope.md`, Shared table) — so a shared
  // structured-caption recipe reaches no builder control at all and replays as the composed prose
  // in the plain prompt box.
  //
  // That prose replay is the DECIDED behaviour, not a stopgap: the top-level `prompt` is the exact
  // string the model received, so it reproduces the image. Rehydrating the builder instead would
  // need a classified sub-schema for the caption in the envelope itself, which is a contract change
  // and belongs to its own story (sc-16197). What this row buys is that the panel says so.
  structuredPrompt: {
    label: "Structured prompt",
    prefill: PREFILL_NONE,
    detail:
      "The caption object does not travel — only its scalar fields do — so the structured builder " +
      "cannot be rehydrated. The prompt is restored as prose, exactly as the model received it.",
  },
  sampler: { label: "Sampler", prefill: PREFILL_CONTROL },
  scheduler: { label: "Scheduler", prefill: PREFILL_CONTROL },
  schedulerShift: { label: "Schedule shift", prefill: PREFILL_CONTROL },
  // sc-25681 — Iris-3B's CFG interval and caption-overflow policy; both restore their controls.
  cfgInterval: { label: "Guidance interval", prefill: PREFILL_CONTROL },
  captionOverflow: { label: "Long prompts", prefill: PREFILL_CONTROL },
  // SW-7106 — MiniMax-H3-Image's sampler block; restores its Sampler control.
  h3ImageSampler: { label: "Sampler (MiniMax-H3-Image)", prefill: PREFILL_CONTROL },
  // SW-7180 — Perturbed-Attention Guidance controls and provider execution receipt.
  pag: { label: "Perturbed-Attention Guidance", prefill: PREFILL_CONTROL },
  nag: { label: "Normalized Attention Guidance", prefill: PREFILL_CONTROL },
  nagExecutionReport: {
    label: "NAG execution receipt",
    prefill: PREFILL_NONE,
    detail: "The receipt describes the exported image or clip. A new generation computes its own receipt.",
  },
  pagExecutionReport: {
    label: "PAG execution receipt",
    prefill: PREFILL_NONE,
    detail: "Recorded provenance belongs to the exported image. A new generation computes its own receipt.",
  },
  // SW-7444 — Explicit user opt-in diffusion step caching and provider execution receipt.
  stepCache: { label: "Diffusion step caching", prefill: PREFILL_CONTROL },
  stepCacheExecutionReport: {
    label: "Step-cache execution receipt",
    prefill: PREFILL_NONE,
    detail: "Recorded provenance belongs to the exported media. A new generation computes its own receipt.",
  },
  steps: { label: "Steps", prefill: PREFILL_CONTROL },
  guidanceScale: { label: "Guidance", prefill: PREFILL_CONTROL },
  guidanceMethod: { label: "Guidance method", prefill: PREFILL_CONTROL },
  enhancePrompt: { label: "Prompt upsampling", prefill: PREFILL_CONTROL },
  ideogram46: { label: "Ideogram 4.6 sampler and Snapback", prefill: PREFILL_CONTROL },
  enhanceMaxTokens: { label: "Magic Prompt maximum new tokens", prefill: PREFILL_CONTROL },
  enhanceTemperature: { label: "Magic Prompt temperature", prefill: PREFILL_CONTROL },
  flux3_layout: { label: "Layout guidance", prefill: PREFILL_CONTROL },
  flux3_reference_ids: { label: "Layout reference attachments", prefill: PREFILL_CONTROL },
  // sc-24113. Restores the toggle, which is the whole of what SceneWorks controls: it keeps the
  // model's alpha channel instead of compositing over white. The prompt that ASKED for a
  // transparent background travels as the prompt, because upstream has no transparency mode — so
  // replaying a shared cut-out restores both halves through their own rows, not this one.
  transparentBackground: { label: "Transparent background", prefill: PREFILL_CONTROL },
  usePid: { label: "PiD decoder", prefill: PREFILL_CONTROL },
  decoder: { label: "Alternate decoder", prefill: PREFILL_CONTROL },
  pidTarget: { label: "PiD output", prefill: PREFILL_CONTROL },
  ipAdapterScale: { label: "Reference strength", prefill: PREFILL_CONTROL },
  controlnetConditioningScale: { label: "Identity structure", prefill: PREFILL_CONTROL },
  trueCfgScale: { label: "Variation strength", prefill: PREFILL_CONTROL },
  strength: { label: "img2img strength", prefill: PREFILL_CONTROL },
  viewAngle: { label: "Head angle", prefill: PREFILL_CONTROL },
  textStyleGain: { label: "Text-style gain", prefill: PREFILL_CONTROL },
  faceRestore: { label: "Face restoration", prefill: PREFILL_CONTROL },
  controlMode: { label: "Control type", prefill: PREFILL_CONTROL },
  controlScale: { label: "Control strength", prefill: PREFILL_CONTROL },
  styleId: { label: "Style", prefill: PREFILL_CONTROL },
  stylePrompt: { label: "Pre-style prompt", prefill: PREFILL_PROMPT },
  appearance: { label: "Appearance", prefill: PREFILL_CONTROL },
  appearancePrompt: { label: "Pre-appearance prompt", prefill: PREFILL_PROMPT },
  appearanceNegativePrompt: { label: "Authored negative prompt", prefill: PREFILL_CONTROL },
  appearancePromptBatch: { label: "Pre-appearance prompt batch", prefill: PREFILL_CONTROL },
  phases: { label: "Multi-phase denoise", prefill: PREFILL_CONTROL },
  // Shared by Image Studio substitutions and the older LTX video selector. Image workflow replay
  // restores the opaque authored id even when this install no longer lists it; Image Studio keeps
  // that unavailable choice visible and the API then fails closed until it is restored or changed.
  textEncoderModel: { label: "Text encoder", prefill: PREFILL_CONTROL },
  // The sparse-attention request belongs to Video Studio. Preserve the complete authored object,
  // including its range/list strings, only when a video envelope is routed there. An image envelope
  // cannot claim this control was restored in Image Studio.
  veda: {
    label: "Veda",
    prefill: PREFILL_CONTROL,
  },
  // The settings that travel and land nowhere. Each names why, because "not restored" without a
  // reason reads like a bug.
  poses: {
    label: "Poses",
    prefill: PREFILL_CONTROL,
  },
  cnScale: {
    label: "Tile ControlNet",
    prefill: PREFILL_NONE,
    detail: "A knob of the standalone Detail pass, which Image Studio does not run.",
  },
  angleSet: {
    label: "Angle set",
    prefill: PREFILL_NONE,
    detail: "A Character Studio turnaround request. Image Studio has no angle-set control.",
  },
  systemMessage: {
    label: "System prompt",
    prefill: PREFILL_NONE,
    detail: "A Document Studio interleave setting. Image Studio has no system prompt.",
  },
  imageGuidanceScale: {
    label: "Reference guidance",
    prefill: PREFILL_NONE,
    detail: "A Document Studio interleave setting. Image Studio has no control for it.",
  },
  // The VIDEO arm (sc-15956). Every one of these travels in a shared MP4 and lands nowhere HERE,
  // for one shared reason: this registry drives Image Studio, and a video recipe
  // replays in Video Studio. That is a different panel and a different story, so the honest thing
  // for this one to say is that the setting arrived and this studio has no control for it —
  // exactly what the four rows above say about the Detail, Character and Document lanes.
  //
  // They are listed individually rather than collapsed because the panel renders a LABEL per key:
  // "transformerVariant arrived" is not a sentence, and a shared clip whose settings show as
  // raw camelCase reads as a bug rather than as a boundary.
  transformerVariant: {
    label: "Transformer variant",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: which LTX 2.5 transformer recipe made the clip.",
  },
  vaeDecoder: {
    label: "VAE decoder",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: which LTX 2.5 reconstruction path made the clip.",
  },
  autoDuration: {
    label: "Automatic duration",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: whether LTX 2.5 predicted the clip duration.",
  },
  autoDurationMinSeconds: {
    label: "Minimum automatic duration",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: the lower bound for LTX 2.5 duration prediction.",
  },
  autoDurationMaxSeconds: {
    label: "Maximum automatic duration",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: the upper bound for LTX 2.5 duration prediction.",
  },
  temporalUpsampleRounds: {
    label: "Temporal refinement",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: how many LTX 2.5 temporal-refinement rounds ran.",
  },
  lightning: {
    label: "Lightning steps",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: the Wan2.2 fast four-step recipe.",
  },
  videoConditioningStrength: {
    label: "Clip strength",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: how strongly the source clip conditioned the result.",
  },
  bridgeRightVideoConditioningStrength: {
    label: "Right-clip strength",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: the second clip strength in a bridge.",
  },
  noAudio: { label: "Mute generated audio", prefill: PREFILL_CONTROL },
  // SW-6060: the MiniMax-H3 continuation guide; replays in Video Studio with the recipe.
  motionAnchorFrames: {
    label: "Motion context",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: how many of the source clip's last frames guided a continuation.",
  },
  trimOverlap: {
    label: "Trim overlap",
    prefill: PREFILL_NONE,
    detail: "A Video Studio setting: whether a continuation dropped its guided overlap from the result.",
  },
  timelineAction: {
    label: "Timeline action",
    prefill: PREFILL_NONE,
    detail:
      "Which timeline operation made the clip. The timeline it belonged to deliberately does " +
      "not travel, so there is nothing here to place it into.",
  },
};

function canRestoreLowResStart(share, report = null, options = null) {
  if (!isLowResStartActive(share?.advanced?.lowResStart)) return false;
  const targetModel = resolveLowResStartTargetModel(share, report, options);
  const revalidated = revalidatePortableWorkflowShare(share, targetModel);
  return isLowResStartActive(revalidated?.advanced?.lowResStart);
}

function canRestoreChainedDenoisePasses(share, report = null, options = null) {
  if (!isChainedDenoisePassesActive(share?.advanced?.chainedDenoisePasses)) return false;
  const targetModel = resolveLowResStartTargetModel(share, report, options);
  const revalidated = revalidatePortableWorkflowShare(share, targetModel, options);
  return isChainedDenoisePassesActive(revalidated?.advanced?.chainedDenoisePasses);
}

function prefillDisposition(key, share, report = null, options = null) {
  if (key === "lowResStart") {
    return canRestoreLowResStart(share, report, options) ? PREFILL_CONTROL : PREFILL_NONE;
  }
  if (key === "chainedDenoisePasses") {
    return canRestoreChainedDenoisePasses(share, report, options) ? PREFILL_CONTROL : PREFILL_NONE;
  }
  if (["ideogram46", "enhanceMaxTokens", "enhanceTemperature"].includes(key) &&
      (share.sceneworksWorkflow !== "image" || !isIdeogram46(share.model))) return PREFILL_NONE;
  if ((key === "flux3_layout" || key === "flux3_reference_ids") &&
      (share.sceneworksWorkflow !== "image" || !/^flux3(?:_|$)/.test(share.model ?? ""))) return PREFILL_NONE;
  // NAG has a control in both generation studios (SW-7523); each restores it from the recipe.
  if (key === "nag" && !["image", "video"].includes(share.sceneworksWorkflow)) return PREFILL_NONE;
  if (key === "noAudio") {
    const modelId = workflowModelId(report) ?? options?.substituteModelId;
    return share.sceneworksWorkflow === "video" && modelId === LTX23_CONTINUITY_MODEL &&
      typeof share.advanced?.noAudio === "boolean" &&
      (!options?.macCapabilities || servedBackend(options.macCapabilities) === "mlx")
      ? PREFILL_CONTROL : PREFILL_NONE;
  }
  return key === "veda" && share.sceneworksWorkflow !== "video"
    ? PREFILL_NONE
    : (ADVANCED_PREFILL[key]?.prefill ?? PREFILL_NONE);
}

// Shared workflows cross a trust boundary before they reach the number-backed controls in a
// studio. Keep the list beside the prefill registry: these are the control values that may safely
// be coerced to a finite number, while every other scalar retains its own meaning and shape.
const NUMERIC_ADVANCED_PREFILL_KEYS = new Set([
  "enhanceMaxTokens", "enhanceTemperature",
  "schedulerShift",
  "steps",
  "guidanceScale",
  "ipAdapterScale",
  "controlnetConditioningScale",
  "trueCfgScale",
  "strength",
  "textStyleGain",
  "controlScale",
]);

function sharedRecipeNumber(value) {
  if (
    (typeof value !== "number" && typeof value !== "string") ||
    (typeof value === "string" && value.trim() === "")
  ) {
    return null;
  }
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

// ---- The adapter --------------------------------------------------------------------------

// The seed of THIS image, as the launch's `replaySeed`.
//
// Passed as a string so a seed of 0 survives the studio's `!= null && !== ""` guard, and so a
// large value is not reformatted by a round trip through Number.
export function workflowReplaySeed(share) {
  const seed = share?.seed;
  return seed === null || seed === undefined || seed === "" ? null : String(seed);
}

// The RefMods this install holds, as `refModIds` (SW-7369). Each is pinned to the matched file here, so
// a RefMod re-created later is refused rather than rendered in its place. The sender's digest is not
// that file's when the RefMod was exported and imported.
function workflowRefMods(report) {
  return (report?.refMods ?? []).filter((refMod) => resolvedCatalogId(refMod)).map((refMod) => ({
    id: refMod.catalogId,
    strength: refMod.strength,
    artifactSha256: refMod.catalogSha256,
    ...(refMod.options ? { options: refMod.options } : {}),
    ...(refMod.name ? { name: refMod.name } : {}),
  }));
}

// A `WorkflowShare` (plus this install's resolution report) as a studio recipe.
//
// The shape is the one `crates/sceneworks-core/src/project_store/asset_sidecars.rs` writes for a generated
// asset, because that is what the ImageStudio injection effect reads — this returns the same
// object the "Use this recipe" path hands it, so there is exactly one prefill path.
//
// `report` is not optional in spirit: with it absent nothing that had to be looked up is
// prefilled, since without a report this module cannot tell a resolvable model from one that
// would leave the studio's picker blank.
//
// `substituteModelId` and `referenceAssetIds` are the two things the user can supply BY HAND in
// the missing-inputs panel (sc-15952), and they are parameters rather than defaults for the reason
// this whole module exists: a model chosen from a picker is the user's decision and a model
// reached for automatically is a substitution. There is no fallback value for either — absent
// means absent, and the panel blocks the launch instead.
export function recipeFromWorkflowShare(
  share,
  report = null,
  {
    substituteModelId = null,
    referenceAssetIds = [],
    sourceAssetId = null,
    tensorPicks = {},
    assets = [],
    models = [],
    chainedValidation = null,
    macCapabilities = null,
  } = {},
) {
  if (!share) {
    return null;
  }
  const lowResOptions = { substituteModelId, models, chainedValidation, macCapabilities };
  const targetLowResModel = resolveLowResStartTargetModel(share, report, lowResOptions);
  const validatedShare =
    isLowResStartActive(share.advanced?.lowResStart) ||
    isChainedDenoisePassesActive(share.advanced?.chainedDenoisePasses)
      ? revalidatePortableWorkflowShare(share, targetLowResModel, lowResOptions)
      : share;
  // The studio-facing copy of the envelope's settings: exactly the keys `ADVANCED_PREFILL` says
  // the replay effect reads, and nothing else. Filtered rather than copied wholesale so the recipe
  // cannot carry a key the studio ignores while the panel presents it as restored — the two now
  // disagree only if someone edits the table, which is the point of there being a table.
  // (Built fresh, never aliased: the panel still renders the envelope and must not see the
  // studio-facing edits below.)
  const rawSettings = {};
  for (const [key, value] of Object.entries(validatedShare.advanced ?? {})) {
    if (
      value !== null &&
      value !== undefined &&
      prefillDisposition(key, validatedShare, report, lowResOptions) !== PREFILL_NONE
    ) {
      if (NUMERIC_ADVANCED_PREFILL_KEYS.has(key)) {
        const number = sharedRecipeNumber(value);
        if (number === null) {
          continue;
        }
        rawSettings[key] = number;
      } else {
        rawSettings[key] = value;
      }
    }
  }
  if (!styleIdResolved(report)) {
    delete rawSettings.styleId;
    delete rawSettings.stylePrompt;
  }
  const appearanceAsText = appearanceNeedsComposedStyle(share, report);
  if (appearanceAsText) {
    // The raw appearance carriers predate the missing style too. Keep the effective
    // positive/negative prompts and native batch, without reapplying either picker.
    for (const key of APPEARANCE_REPLAY_KEYS) delete rawSettings[key];
  }
  if (rawSettings.mossImageAdvanced) rawSettings.mossImageAdvanced = reacquireMossTensors(rawSettings.mossImageAdvanced, report?.tensors ?? [], tensorPicks, assets);
  // The multi-phase schedule, reindexed onto the LoRA stack this install will actually hold.
  const phases = workflowPhases(share, report);
  if (phases) {
    rawSettings.phases = phases;
  } else {
    delete rawSettings.phases;
  }
  // Chained denoise pass adapter overrides, reindexed onto the same compacted LoRA stack.
  if (rawSettings.chainedDenoisePasses) {
    const chainedPasses = workflowChainedDenoisePasses(validatedShare, report);
    if (chainedPasses) {
      rawSettings.chainedDenoisePasses = chainedPasses;
    } else {
      delete rawSettings.chainedDenoisePasses;
    }
  }
  if (share.upscale) {
    rawSettings.upscale = { ...share.upscale };
  }
  if (share.fitMode) {
    rawSettings.fitMode = share.fitMode;
  }
  // The reference images the USER picked for an `inputs[].kind === "reference"` requirement. The
  // envelope carries the SHAPE of the requirement and never an id (`docs/workflow-share-envelope.md`
  // — "Input images travel by shape, not by id"), so nothing here is restored; this is the user's
  // own selection travelling from the panel's pickers to the studio's controls.
  const references = (Array.isArray(referenceAssetIds) ? referenceAssetIds : []).filter(Boolean);
  if (references.length) {
    rawSettings.referenceAssetIds = references;
    // The single-reference control the studio has always read, so one picked image lands whether
    // or not the selected model offers the plural multi-reference picker.
    rawSettings.referenceAssetId = references[0];
  }

  const normalizedSettings = {};
  const width = Number(share.width);
  const height = Number(share.height);
  if (Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0) {
    normalizedSettings.width = width;
    normalizedSettings.height = height;
  }
  // COUNT IS NOT REPLAYED. The envelope's `seed` identifies ONE image while `count` came from the
  // batch the run requested, so replaying both would reproduce the shared image as the first of an
  // N-image batch — N-1 images the user did not ask for, each burning a generation. The recipe
  // therefore always asks for one, and the panel states the file was one of a batch of N so the
  // fact is reported rather than lost.
  normalizedSettings.count = share.advanced?.mossImageAdvanced ? Number(share.count ?? 1) : 1;

  const refModIds = workflowRefMods(report);
  if (refModIds.length) normalizedSettings.refModIds = refModIds;
  // With no RefMod restored, retention, axes and scrambling have nothing to act on, and left in the
  // draft they would change whichever RefMod is added next.
  const refModComposition = outgoingRefModComposition(share.refModComposition, refModIds.length);
  if (refModComposition) normalizedSettings.refModComposition = refModComposition;

  const recipe = {
    mode: share.mode ?? "text_to_image",
    prompt: share.prompt ?? "",
    negativePrompt: share.negativePrompt ?? "",
    seed: share.seed ?? null,
    loras: workflowLoras(report),
    normalizedSettings,
    rawAdapterSettings: rawSettings,
    ...(appearanceAsText ? { uiPreserveComposedPrompt: true } : {}),
  };
  // The model the RECIPE named, when this install resolved it — otherwise the one the user picked
  // in the panel, and otherwise nothing at all. The resolved id wins because it is what the file
  // asked for; the substitute is only ever reached for when there was no resolution, which is the
  // difference between a choice and a fallback.
  const modelId = workflowModelId(report) ?? (substituteModelId || null);
  if (modelId) {
    recipe.model = modelId;
  }
  // A shared reference workflow carries authored OPTIONAL axes, not output geometry. Keep this
  // as UI launch intent: only the worker may write flux3ReferenceEditing provenance/facts.
  // A model the local list has not delivered yet keeps the authored intent; Image Studio applies
  // it only while the live selected model is a FLUX.3 image model.
  const resolvedTarget = models.find((entry) => entry.id === modelId);
  const supportsReferenceSize = resolvedTarget ? isFlux3ImageModel(resolvedTarget) || isIdeogram46(resolvedTarget) : Boolean(modelId);
  if (share.sceneworksWorkflow === "image" && share.inputs?.some(({ kind }) =>
    supportsReferenceSize && (kind === "reference" ? references : kind === "source" ? [sourceAssetId] : [])
      .some((id) => typeof id === "string" && id.trim()))) {
    recipe.uiDimensionIntent = {
      width: Number.isInteger(width) && width > 0 ? width : null,
      height: Number.isInteger(height) && height > 0 ? height : null,
    };
  }
  // `stylePreset` is NOT set here even when it resolved. Nothing in `apps/web/src` reads
  // `recipe.stylePreset` — the studio's preset seam is `launchRequest.presetId`, a different
  // launch shape entirely — so assigning it was a dead write that made the panel's "Style — <name>
  // [Ready]" row a claim about an axis that reaches no control. The row is marked not-restored
  // instead (see `workflowNotRestored`).
  return recipe;
}

// The envelope's multi-phase schedule, reindexed onto the LoRA stack this install will hold — or
// null when there is no schedule to replay.
//
// `advanced.phases[].loras[].index` is a position in the ORIGINAL request's LoRA list. The recipe's
// list is `workflowLoras(report)`, which drops every LoRA this install could not resolve, so those
// positions no longer line up: a 3-LoRA share whose first LoRA is missing would have every phase
// pointing one slot too far right, silently activating the WRONG adapter — worse than not
// replaying at all. So the map is envelope index → position in the resolved subset, and a phase
// reference to a LoRA that did not resolve is dropped rather than repointed. (The dropped LoRA is
// already named by the report, so the loss is visible.)
//
// The output stays in the index shape the recorded-recipe path also uses, so `ImageStudio`'s
// replay effect has ONE thing to deserialize (`imageMultiPhase.deserializePhases`) rather than a
// share-shaped branch beside a recipe-shaped one.
function compactedLoraIndexMap(report = null) {
  const requirements = Array.isArray(report?.loras) ? report.loras : [];
  const compacted = new Map();
  let position = 0;
  requirements.forEach((requirement, index) => {
    if (resolvedCatalogId(requirement)) {
      compacted.set(index, position);
      position += 1;
    }
  });
  return compacted;
}

export function workflowPhases(share, report = null) {
  const phases = share?.advanced?.phases;
  if (!Array.isArray(phases) || phases.length === 0) {
    return null;
  }
  const compacted = compactedLoraIndexMap(report);
  return phases.map((phase) => {
    const steps = Math.trunc(Number(phase?.steps));
    const out = { steps: Number.isFinite(steps) ? steps : 0 };
    const guidance = Number(phase?.guidance);
    if (Number.isFinite(guidance)) {
      out.guidance = guidance;
    }
    out.loras = (Array.isArray(phase?.loras) ? phase.loras : []).flatMap((ref) => {
      const index = compacted.get(Number(ref?.index));
      if (index === undefined) {
        return [];
      }
      const entry = { index };
      const weight = Number(ref?.weight);
      if (ref?.weight != null && ref.weight !== "" && Number.isFinite(weight)) {
        entry.weight = weight;
      }
      return [entry];
    });
    return out;
  });
}

// Chained denoise passes with per-pass adapter indices reindexed onto the restored LoRA stack,
// reusing `compactedLoraIndexMap` so unresolved LoRAs are dropped instead of silently shifting
// overrides onto neighboring adapters (SW-7048 / PR #3604).
export function workflowChainedDenoisePasses(share, report = null) {
  const chained = share?.advanced?.chainedDenoisePasses;
  if (!isChainedDenoisePassesActive(chained)) {
    return null;
  }
  const cloned = structuredClone(chained);
  if (!report || !Array.isArray(cloned.passes)) {
    return cloned;
  }
  const compacted = compactedLoraIndexMap(report);
  cloned.passes = cloned.passes.map((pass) => {
    if (!pass || typeof pass !== "object" || !Array.isArray(pass.adapters)) {
      return pass;
    }
    const remapped = pass.adapters.flatMap((ref) => {
      const adapter = compacted.get(Number(ref?.adapter));
      if (adapter === undefined) {
        return [];
      }
      const entry = { adapter };
      const weight = Number(ref?.weight);
      if (ref?.weight != null && ref.weight !== "" && Number.isFinite(weight)) {
        entry.weight = weight;
      }
      return [entry];
    });
    const nextPass = { ...pass };
    if (remapped.length > 0) {
      nextPass.adapters = remapped;
    } else {
      delete nextPass.adapters;
    }
    return nextPass;
  });
  return cloned;
}

// ---- Display ------------------------------------------------------------------------------

const MODE_LABELS = {
  text_to_image: "Text to image",
  edit_image: "Edit image",
  character_image: "Character image",
  reference_image: "Reference image",
  pose_image: "Pose image",
};

// How long a prose value may run inside a one-line settings row before it is elided. The full
// text is in the file either way; this is a row, not a document viewer.
const PROSE_ROW_MAX_CHARS = 90;

// One row's value, as a string. Collections say how many they are rather than dumping coordinates
// (a 12-pose selection is ~800 numbers), and prose is elided rather than allowed to run the row
// off the panel.
function settingValueLabel(key, value) {
  if (typeof value === "boolean") {
    return value ? "On" : "Off";
  }
  if (Array.isArray(value)) {
    const noun = key === "phases" ? "phase" : key === "poses" ? "pose" : "entry";
    const plural = noun === "entry" ? "entries" : `${noun}s`;
    return `${value.length} ${value.length === 1 ? noun : plural}`;
  }
  if (value && typeof value === "object") {
    return "Recorded";
  }
  const text = String(value);
  return text.length > PROSE_ROW_MAX_CHARS ? `${text.slice(0, PROSE_ROW_MAX_CHARS - 1)}…` : text;
}

export function workflowModeLabel(share) {
  const mode = share?.mode;
  return MODE_LABELS[mode] ?? (typeof mode === "string" && mode ? mode : "Unknown mode");
}

// The allow-listed advanced knobs as `{ key, label, value, restored, detail }` rows fit for a
// definition list — every row carrying whether "Use this workflow" will actually apply it.
//
// `restored` is read from `ADVANCED_PREFILL`, the same table `recipeFromWorkflowShare` filters the
// recipe with, so a row cannot claim an application the prefill does not perform. A key this build
// has no entry for is rendered under its own name and marked NOT restored, because an unrecognized
// knob is one this studio certainly has no control for.
//
// Only the `prompt`-fated keys are omitted — today that is `stylePrompt` alone. It IS applied, and
// the panel already shows its content in the prompt block above the grid, so a second row would be
// a duplicate rather than a disclosure. (`structuredPrompt` used to sit here on the same reasoning
// and did not deserve to; see its `ADVANCED_PREFILL` row.)
//
// `report` is what makes `styleId` honest. It is a `control` key, but the recipe carries it ONLY
// when the style resolved here (see `recipeFromWorkflowShare`) — so with the style absent from this
// catalog the row has to say so rather than inherit the table's optimism.
export function workflowSettingRows(share, report = null, options = null) {
  const settings = share?.advanced;
  if (!settings || typeof settings !== "object") {
    return [];
  }
  const styleResolvedHere = styleIdResolved(report);
  const appearanceAsText = appearanceNeedsComposedStyle(share, report);
  return Object.keys(settings)
    .filter((key) => prefillDisposition(key, share, report, options) !== PREFILL_PROMPT)
    .map((key) => ({ key, value: settings[key] }))
    .filter(
      (row) =>
        row.value !== null &&
        row.value !== undefined &&
        row.value !== "" &&
        !(Array.isArray(row.value) && row.value.length === 0),
    )
    .map((row) => {
      const styleUnavailable = row.key === "styleId" && !styleResolvedHere;
      const appearanceUnavailable = appearanceAsText && APPEARANCE_REPLAY_KEYS.has(row.key);
      const restored =
        prefillDisposition(row.key, share, report, options) === PREFILL_CONTROL &&
        !styleUnavailable &&
        !appearanceUnavailable;
      return {
        key: row.key,
        label: ADVANCED_PREFILL[row.key]?.label ?? row.key,
        value: settingValueLabel(row.key, row.value),
        restored,
        detail: appearanceUnavailable
          ? "The style is unavailable here. Style and appearance text are kept in the composed prompts; appearance picker values are not restored."
          : styleUnavailable
            ? "This install does not have that style, so the prompt is used exactly as it was already composed."
            : row.key === "veda" && share.sceneworksWorkflow !== "video"
              ? "Video Studio only."
              : row.key === "noAudio" && !restored
                ? "Portable video recipes restore mute for LTX-2.3 on MLX. This selection cannot restore it."
                : row.key === "lowResStart" && !restored
                  ? "This recipe requires low-resolution start support on the selected model and backend. This build cannot restore it."
                  : row.key === "chainedDenoisePasses" && !restored
                    ? "This recipe requires chained denoise passes support on the selected model and backend. This build cannot restore it."
                    : (ADVANCED_PREFILL[row.key]?.detail ?? "This build has no control for this setting."),
      };
    });
}

// Everything the panel promises will NOT survive "Use this workflow", as report-shaped rows.
//
// Two sources, one list, because the user's question is one question — "what will I not get?" —
// and answering it in two places is how one of them goes stale:
//
// * the `advanced` knobs that reach no Image Studio control (`workflowSettingRows`, above); and
// * a RESOLVED `stylePreset`. The report says "Ready" for it because the preset is installed here,
//   which is true and beside the point: the recipe seam this prefill uses carries no preset (the
//   studio takes one through `launchRequest.presetId`, a different launch shape), so an installed
//   preset is as unrestored as a missing one. An UNRESOLVED `stylePreset` is left out — it is
//   already a blocking row in the report, and listing it twice would double-count it.
//
// The panel's verdict counts this list, which is what stops successful transport being punished:
// a pose selection DROPPED over the writer's cap lands in `omitted` and forces `runnable: false`,
// so before this existed the only silent case was the one where the poses arrived intact.
export function workflowNotRestored(share, report = null, options = null) {
  const rows = workflowSettingRows(share, report, options)
    .filter((row) => !row.restored)
    .map((row) => ({
      kind: "setting",
      key: row.key,
      title: `${row.label} — ${row.value}`,
      detail: row.detail,
    }));
  for (const style of report?.styles ?? []) {
    if (style.field === "stylePreset" && style.state === "resolved") {
      rows.push({
        kind: "style",
        key: "stylePreset",
        title: `Style preset — ${style.name ?? style.id}`,
        detail:
          "Installed here, but this replay path carries no preset — the studio keeps the preset " +
          "it is already on.",
      });
    }
  }
  return rows;
}

// ---- What the user can actually DO about an unresolved requirement (sc-15952) ----------------

// The requirements this install could fetch, as install-action rows.
//
// Exactly the `installable` state and nothing else, because that is the only state the report
// publishes an action for (`install_for` in `workflow_resolution.rs` clears it for every other
// one). A `missing` row has no button — offering one that cannot work is the lie the report's own
// docs call out — and a `resolved` row needs none.
export function workflowInstallable(report) {
  const rows = [];
  for (const component of report?.components ?? []) {
    if (component.state === "installable") rows.push({ kind: "component", id: `${component.modelId}:${component.purpose}`, modelId: component.modelId, purpose: component.purpose, name: "MOSS Image Edit adapter", detail: component.detail });
  }
  if (report?.model?.state === "installable" && report.model.catalogId) {
    rows.push({
      kind: "model",
      id: report.model.catalogId,
      name: report.model.name ?? report.model.slug,
      detail: report.model.detail,
    });
  }
  for (const lora of report?.loras ?? []) {
    if (lora.state === "installable" && lora.catalogId) {
      rows.push({
        kind: "lora",
        id: lora.catalogId,
        name: lora.name ?? lora.repo ?? lora.catalogId,
        detail: lora.detail,
      });
    }
  }
  return rows;
}

// Whether this install has nothing at all that matches the model the file names.
//
// The one requirement that gets a SUBSTITUTE picker rather than an install button. Not because a
// substitute is a good outcome — it makes a different image — but because the alternative on offer
// is worse: the studio would otherwise keep whatever model it happened to be on and render the
// prompt with it, which is a silent substitution wearing a successful replay's clothes. Picking one
// is at least the user's decision, made in front of the sentence naming what the file asked for.
export function workflowModelUnknown(report) {
  return Boolean(report?.model) && report.model.state === "missing";
}

// The input-image requirements, expanded into ONE SLOT PER IMAGE.
//
// `InputRequirement` is `{ kind, count }` — one row per kind, `reference` carrying a count rather
// than repeating (`docs/workflow-share-envelope.md`). A panel that renders one picker for a
// "2 reference images" requirement quietly asks for half of what the recipe needs, so the count is
// expanded here and both the pickers and the CTA gate read the same list.
//
// `pickable` is whether a chosen image would reach a control. `source` and `reference` are the two
// the launch seam carries (`launchImageRecipe`'s `sourceAssetId`, and `referenceAssetIds` through
// the recipe); a `mask` is supplied with the Image Editor's inpaint brush and a `control` map in
// the studio's own Control panel, neither of which this launch can seed — so those state the
// requirement and offer no picker, rather than offering one whose value goes nowhere.
const PICKABLE_INPUT_KINDS = new Set(["source", "reference"]);

const INPUT_KIND_LABELS = {
  source: "Source image",
  reference: "Reference image",
  mask: "Mask",
  control: "Control image",
};

// Where an unpickable input is actually supplied, so the row is a direction and not a dead end.
//
// Each of these has to name the OUTCOME of proceeding without it, the way every other advisory
// does — "what you will get instead", not "where the control lives". The two are not the same
// warning, and the mask is the case where the difference bites: a mask does not weaken the edit,
// it CHANGES WHICH PIXELS ARE EDITED. `maskAssetId` reaches the worker only from the Image
// Editor's inpaint brush (`ImageEditor.jsx`); Image Studio has no mask control and its Generate
// gate does not know one was wanted. So a user who reads "painted in the Image Editor" as a note
// about where a knob lives, and generates anyway, gets the model rewriting the whole frame and
// nothing on screen says the replay was not faithful. The sentence says so instead.
const INPUT_KIND_ELSEWHERE = {
  mask:
    "Masks are painted on the image in the Image Editor, not chosen here — so generating from " +
    "this panel edits the WHOLE image rather than the masked region, which is a different edit " +
    "from the one you were sent. To reproduce it, load the recipe and then open the image in the " +
    "Image Editor and paint the mask there.",
  control:
    "A pre-made control map is attached in Image Studio's own Control panel once the recipe is " +
    "loaded.",
};

export function workflowInputSlots(report) {
  const slots = [];
  (report?.inputs ?? []).forEach((input, index) => {
    // The report floors an absent/zero count at 1 for its own total
    // (`ResolutionReport::input_images_required`); the same floor is used here so the panel never
    // renders zero pickers for a requirement the report is simultaneously counting.
    const count = Math.max(1, Number(input.count) || 0);
    const pickable = PICKABLE_INPUT_KINDS.has(input.kind);
    for (let slot = 0; slot < count; slot += 1) {
      slots.push({
        key: `${input.kind}-${index}-${slot}`,
        kind: input.kind,
        controlMode: input.controlMode ?? null,
        slot,
        count,
        pickable,
        label:
          count === 1
            ? (INPUT_KIND_LABELS[input.kind] ?? input.kind)
            : `${INPUT_KIND_LABELS[input.kind] ?? input.kind} ${slot + 1} of ${count}`,
        // The report already wrote the sentence ("Needs 2 reference images."); it is shown once
        // per requirement, on the first slot, rather than repeated under every picker.
        detail: slot === 0 ? input.detail : "",
        elsewhere: pickable ? "" : (INPUT_KIND_ELSEWHERE[input.kind] ?? ""),
      });
    }
  });
  return slots;
}

// **Whether the missing-inputs view has anything to render at all.**
//
// The AC this answers is a negative one: a fully-resolvable workflow must show NO missing-inputs
// UI — no empty container, no zero-state line, no stray heading. So the view's own render gate is
// this predicate rather than a truthy `report`, and the three things it counts are the three the
// view can act on. A dropped collection (`omitted`) deliberately does NOT count: it makes the
// report unrunnable and there is nothing anyone can do about it, so it stays a report row.
export function workflowHasMissingInputs(report) {
  return (
    workflowInstallable(report).length > 0 ||
    workflowModelUnknown(report) ||
    workflowInputSlots(report).length > 0 || (report?.tensors?.length ?? 0) > 0
  );
}

// "1024 × 1024", or null when the envelope carried no geometry.
export function workflowResolutionLabel(share) {
  const width = Number(share?.width);
  const height = Number(share?.height);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  return `${width} × ${height}`;
}
