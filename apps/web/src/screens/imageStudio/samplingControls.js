// Image Studio-only sampling controls (sc-25681). Kept out of the shared `samplerOptions` chunk:
// only Image Studio renders them, so they ship inside its own chunk.
import { guidanceIsOff } from "../../samplerOptions.js";

// sc-25681: the caption-overflow menu labels (`image.captionOverflowPolicies`; "default" = the
// checkpoint's own policy).
export const CAPTION_OVERFLOW_LABELS = {
  default: "Default",
  warn: "Truncate + warn",
  error: "Refuse",
  silent: "Truncate",
};

// The CFG interval to send (sc-25681) from the "start, end" input ("" = 0, 1). `interval` is null
// when the model offers none (`image.supportsCfgInterval`), the full [0, 1] is selected, or CFG is
// off (the engine refuses an interval there); `error` when 0 ≤ start < end ≤ 1 fails.
export function resolveCfgInterval({ model, text, guidanceOverride }) {
  const [lo, hi] = (text || "0,1").split(",").map(Number);
  if (!model?.image?.supportsCfgInterval) return { interval: null, error: null };
  if (!(lo >= 0 && lo < hi && hi <= 1)) return { interval: null, error: "Need 0 ≤ start < end ≤ 1." };
  return { interval: guidanceIsOff(model, guidanceOverride) || hi - lo === 1 ? null : [lo, hi], error: null };
}

// SW-7106: MiniMax-H3-Image's sampler (`image.supportsH3ImageSampler`). LCM is the default (decided
// 2026-11-12): ComfyUI's stochastic re-noise step, whose noise scale ramps from `sNoise` (step 0)
// to `sNoiseEnd` (last step), with optional noise clipping. Euler is the released deterministic
// step and stays selectable. SW-7224: Euler ancestral is ComfyUI's rectified-flow ancestral step
// (eta 1, s_noise 1); it has no tunable fields.
export const H3_IMAGE_SAMPLER_LABELS = {
  euler: "Euler (official)",
  euler_ancestral: "Euler ancestral",
  lcm: "LCM (stochastic re-noise)",
};

// The samplers whose block is just `{sampler}`: no LCM noise fields.
const H3_IMAGE_PLAIN_SAMPLERS = ["euler", "euler_ancestral"];

export const H3_IMAGE_LCM_FIELDS = [
  { key: "sNoise", label: "Noise scale start", min: 0.01, max: 2, step: 0.01 },
  { key: "sNoiseEnd", label: "Noise scale end", min: 0, max: 2, step: 0.01 },
  { key: "noiseClipStd", label: "Noise clip (std, 0 = off)", min: 0, max: 4, step: 0.1 },
];

export const h3ImageSamplerDefaults = () => ({ sampler: "lcm", sNoise: 1.1, sNoiseEnd: 0.9, noiseClipStd: 0 });

export const supportsH3ImageSampler = (model) => Boolean(model?.image?.supportsH3ImageSampler);

// The `advanced.h3ImageSampler` block to send: null for a model without the control. Every sampler
// is sent explicitly (the job record shows what ran, and a selected recipe preset's server-side
// expansion can never replace the user's choice). Euler is `{sampler: "euler"}` and Euler ancestral
// `{sampler: "euler_ancestral"}`. `error` names the first LCM field out of range.
// The bounds compare in f32: the worker records each scale as an f32, so a replayed 0.01 comes back
// as 0.009999999776482582 and must still sit inside [0.01, …] — while a truly out-of-range value,
// which differs at f32 precision, is still refused.
const withinF32Bounds = (value, min, max) =>
  Math.fround(value) >= Math.fround(min) && Math.fround(value) <= Math.fround(max);

export function resolveH3ImageSampler({ model, options }) {
  if (!supportsH3ImageSampler(model)) return { block: null, error: null };
  if (H3_IMAGE_PLAIN_SAMPLERS.includes(options?.sampler)) return { block: { sampler: options.sampler }, error: null };
  const block = { sampler: "lcm" };
  for (const { key, label, min, max } of H3_IMAGE_LCM_FIELDS) {
    const raw = options[key];
    const value = raw === "" || raw == null ? Number.NaN : Number(raw);
    if (!(Number.isFinite(value) && withinF32Bounds(value, min, max))) {
      return { block: null, error: `${label} must be between ${min} and ${max}.` };
    }
    block[key] = value;
  }
  return { block, error: null };
}

// A recorded `advanced.h3ImageSampler` (recipe replay, saved preset) as the control state.
// The worker records the EFFECTIVE sampler on every new asset, so a complete block restores as-is.
// A partial block (an older or hand-written recipe) fills each missing field exactly as the worker's
// `requested_h3_image_sampler` does, so replay runs what the original run did: sNoise 1.1; sNoiseEnd
// 0.9 when sNoise is also omitted, else equal to the given sNoise (ComfyUI's constant scale);
// noiseClipStd 0. Only a recipe with NO sampler block at all predates this feature recording it:
// it ran Euler, so it replays as Euler, and the LCM fields keep their defaults (1.1 / 0.9 / 0) for
// when the control is switched to LCM. A recorded Euler ancestral block replays as Euler ancestral.
// Each restored number is shown as the shortest decimal with the same f32 value: the worker
// records the scales as f32, so a UI 0.01 comes back as 0.009999999776482582, which the number
// input's native `min="0.01"` would flag as out of range and the form would refuse to submit.
export function h3ImageSamplerFromRecipe(recorded) {
  const defaults = h3ImageSamplerDefaults();
  if (recorded?.sampler === "euler_ancestral") return { ...defaults, sampler: "euler_ancestral" };
  if (recorded?.sampler !== "lcm") return { ...defaults, sampler: "euler" };
  const sNoise = f32Decimal(recorded.sNoise ?? defaults.sNoise);
  return {
    sampler: "lcm",
    sNoise,
    sNoiseEnd: f32Decimal(recorded.sNoiseEnd ?? (recorded.sNoise == null ? defaults.sNoiseEnd : sNoise)),
    noiseClipStd: f32Decimal(recorded.noiseClipStd ?? defaults.noiseClipStd),
  };
}

// The shortest decimal whose f32 value equals `value`'s; anything that is not a finite number is
// returned unchanged for the resolver to refuse.
function f32Decimal(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return value;
  const target = Math.fround(value);
  for (let digits = 1; digits <= 17; digits += 1) {
    const candidate = Number(value.toPrecision(digits));
    if (Math.fround(candidate) === target) return candidate;
  }
  return value;
}

// SW-7181: Perturbed-Attention Guidance (PAG), capability-driven from `model.pag` projected by
// `ModelSpec::project()`. Scale 0 or blank omits `advanced.pag` (strict no-op).
export const supportsPag = (model) =>
  Boolean(model?.pag && typeof model.pag === "object" && Number.isInteger(model.pag.numBlocks) && model.pag.numBlocks > 0);

export const pagDefaults = () => ({ scale: "", layers: "", start: "", stop: "", adaptiveScale: "" });

const isBlankText = (value) =>
  value === "" || value == null || (typeof value === "string" && value.trim() === "");

function parsePagLayers(rawLayers, numBlocks) {
  if (isBlankText(rawLayers)) return { layers: null, error: null };
  let items;
  if (Array.isArray(rawLayers)) {
    if (rawLayers.length === 0) return { layers: null, error: null };
    items = rawLayers.map((item) => String(item));
  } else if (typeof rawLayers === "string") {
    items = rawLayers.trim().split(/[\s,]+/).filter(Boolean);
    if (items.length === 0) {
      return { layers: null, error: `PAG blocks must be integers between 0 and ${numBlocks - 1}.` };
    }
  } else {
    return { layers: null, error: `PAG blocks must be integers between 0 and ${numBlocks - 1}.` };
  }
  const seen = new Set();
  const parsed = [];
  for (const token of items) {
    if (!/^\d+$/.test(token)) {
      return { layers: null, error: `PAG blocks must be integers between 0 and ${numBlocks - 1}.` };
    }
    const index = Number(token);
    if (!Number.isSafeInteger(index) || index < 0 || index >= numBlocks) {
      return { layers: null, error: `PAG block index ${token} must be between 0 and ${numBlocks - 1}.` };
    }
    if (seen.has(index)) {
      return { layers: null, error: `PAG block index ${index} is duplicated.` };
    }
    seen.add(index);
    parsed.push(index);
  }
  return { layers: parsed, error: null };
}

function parsePagUnit(raw, label) {
  if (isBlankText(raw)) return { value: null, error: null };
  const value = Number(raw);
  if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value)) || !withinF32Bounds(value, 0, 1)) {
    return { value: null, error: `${label} must be between 0 and 1.` };
  }
  return { value, error: null };
}

export function resolvePag({ model, options }) {
  if (!supportsPag(model)) return { block: null, error: null };
  const rawScale = options?.scale;
  if (isBlankText(rawScale)) return { block: null, error: null };
  const scale = Number(rawScale);
  const maxScale = Number(model.pag.maxScale);
  if (!Number.isFinite(scale) || !Number.isFinite(Math.fround(scale)) || !withinF32Bounds(scale, 0, maxScale)) {
    return { block: null, error: `PAG scale must be between 0 and ${model.pag.maxScale}.` };
  }
  if (scale === 0) return { block: null, error: null };

  const { layers, error: layersError } = parsePagLayers(options?.layers, model.pag.numBlocks);
  if (layersError) return { block: null, error: layersError };

  const { value: start, error: startError } = parsePagUnit(options?.start, "PAG window start");
  if (startError) return { block: null, error: startError };

  const { value: stop, error: stopError } = parsePagUnit(options?.stop, "PAG window stop");
  if (stopError) return { block: null, error: stopError };

  const effStart = start ?? Number(model.pag.defaultStart);
  const effStop = stop ?? Number(model.pag.defaultStop);
  if (Math.fround(effStart) > Math.fround(effStop)) {
    return { block: null, error: `PAG window start (${effStart}) must be ≤ stop (${effStop}).` };
  }

  let adaptiveScale = null;
  const rawAdaptive = options?.adaptiveScale;
  if (!isBlankText(rawAdaptive)) {
    const value = Number(rawAdaptive);
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value)) || Math.fround(value) < 0) {
      return { block: null, error: "PAG adaptive scale must be 0 or greater." };
    }
    if (value > 0) adaptiveScale = value;
  }

  return {
    block: {
      scale,
      ...(layers ? { layers } : {}),
      ...(start != null ? { start } : {}),
      ...(stop != null ? { stop } : {}),
      ...(adaptiveScale != null ? { adaptiveScale } : {}),
    },
    error: null,
  };
}

// Rehydrate UI string state from a recorded `rawAdapterSettings.pag` or preset `defaults.pag`,
// ignoring any read-only execution receipt (`pagExecutionReport`).
export function pagFromRecipe(recorded) {
  const defaults = pagDefaults();
  if (!recorded || typeof recorded !== "object") return defaults;
  const rawScale = recorded.scale;
  if (isBlankText(rawScale)) return defaults;
  const numericScale = Number(rawScale);
  if (Number.isFinite(numericScale) && numericScale === 0) return defaults;

  const formatOptionalNumber = (value) => {
    if (isBlankText(value)) return "";
    if (typeof value === "string") return value;
    return Number.isFinite(value) ? String(f32Decimal(value)) : String(value);
  };

  const rawAdaptive = recorded.adaptiveScale ?? recorded.adaptive_scale;
  const numericAdaptive = Number(rawAdaptive);
  const adaptiveScale =
    isBlankText(rawAdaptive) || (Number.isFinite(numericAdaptive) && numericAdaptive === 0)
      ? ""
      : formatOptionalNumber(rawAdaptive);

  const formatLayers = (rawLayers) => {
    const items = Array.isArray(rawLayers)
      ? rawLayers
      : typeof rawLayers === "string"
        ? rawLayers.split(",")
        : [];
    const seen = new Set();
    const deduped = [];
    for (const item of items) {
      const text = String(item ?? "").trim();
      if (!text) continue;
      const normalized = /^\d+$/.test(text) ? String(Number(text)) : text;
      if (seen.has(normalized)) continue;
      seen.add(normalized);
      deduped.push(normalized);
    }
    return deduped.join(", ");
  };

  return {
    scale: formatOptionalNumber(rawScale),
    layers: formatLayers(recorded.layers),
    start: formatOptionalNumber(recorded.start),
    stop: formatOptionalNumber(recorded.stop),
    adaptiveScale,
  };
}

// NAG uses its own negative text and is independent of the ordinary CFG negative prompt.
export const NAG_FIELDS = [
  { key: "phi", label: "Phi", min: 0, max: 20, initial: "4.0" },
  { key: "tau", label: "Tau", min: 0.01, max: 20, initial: "2.5" },
  { key: "alpha", label: "Alpha", min: 0, max: 1, initial: "0.25" },
];

export const nagDefaults = () => ({
  enabled: false,
  negativePrompt: "",
  ...Object.fromEntries(NAG_FIELDS.map(({ key, initial }) => [key, initial])),
});

export function nagCapabilityForModel(model) {
  const capability = model?.nag;
  return Number.isFinite(capability?.defaultGuidance) && Number.isFinite(capability?.cfgOffGuidance)
    ? capability
    : null;
}

// Presets and recipes record wire values. Present f32 round trips as their shortest equivalent
// decimal, including Tau at its lower bound.
export function nagFromRecipe(recorded) {
  const defaults = nagDefaults();
  if (!recorded || typeof recorded !== "object" || Array.isArray(recorded)) return defaults;
  return {
    ...defaults,
    enabled: true,
    negativePrompt: typeof recorded.negativePrompt === "string" ? recorded.negativePrompt : "",
    ...Object.fromEntries(NAG_FIELDS.map(({ key, initial }) => {
      const value = recorded[key];
      if (value == null) return [key, initial];
      const recordedFloat = typeof value === "number" && Math.fround(value) === value;
      return [key, String(recordedFloat ? f32Decimal(value) : value)];
    })),
  };
}

export function resolveNag({ options, capability, supported, cfgOff, pagActive }) {
  const inactive = { block: null, preset: null, error: null };
  if (!options?.enabled) return inactive;
  const invalid = (error) => ({ ...inactive, error });
  const config = { negativePrompt: typeof options.negativePrompt === "string" ? options.negativePrompt : "" };
  for (const { key, label, min, max } of NAG_FIELDS) {
    const raw = options[key];
    const numeric = typeof raw === "string" || typeof raw === "number";
    const value = !numeric || isBlankText(raw) ? Number.NaN : Number(raw);
    if (!Number.isFinite(value) || value < min || value > max) {
      return invalid(`NAG ${label} must be between ${min} and ${max}.`);
    }
    if (value !== 0 && Math.fround(value) === 0) {
      return invalid(`NAG ${label} is too small. Use 0 or a larger value.`);
    }
    config[key] = value;
  }
  if (config.phi === 0 || config.alpha === 0) {
    return { ...inactive, preset: capability && supported ? config : null };
  }
  if (!capability || !supported) {
    return invalid("NAG is unavailable for this model or conditioning mode. Turn NAG off or select a supported route.");
  }
  if (!config.negativePrompt.trim()) return invalid("Enter a NAG negative prompt.");
  if (!cfgOff) return invalid(`NAG requires CFG off. Set all active guidance values to ${capability.cfgOffGuidance} or turn NAG off.`);
  if (pagActive) return invalid("NAG requires PAG off. Set PAG scale to 0 or turn NAG off.");
  return { block: config, preset: config, error: null };
}

// SW-6942: Two-phase Low-Resolution Start trajectory controls, capability-driven from
// `model?.features?.low_res_start === true` and `model?.feature_details?.low_res_start`.
// Available only for T2I or ordinary single-source img2img (`text_to_image` mode, not edit,
// character/reference, strict-control, or multi-phase).
export const LOW_RES_START_DEFAULT_SCALE = 0.5;
export const LOW_RES_START_MIN_SCALE = 0.25;
export const LOW_RES_START_MAX_SCALE = 0.9;
export const LOW_RES_START_QUANTUM = 16;
export const LOW_RES_START_MIN_DIM = 256;

// Krea 2 starts low-res from noise only and must reach full size by the middle of its schedule.
const isKrea2 = (model) => model?.family === "krea_2";

export function supportsLowResStart(
  model,
  {
    mode = "text_to_image",
    multiPhaseActive = false,
    controlActive = false,
    hasPoses = false,
    img2imgActive = false,
    chainedPassesActive = false,
  } = {},
) {
  return Boolean(
    model?.features?.low_res_start === true &&
      mode === "text_to_image" &&
      !multiPhaseActive &&
      !controlActive &&
      !hasPoses &&
      !(isKrea2(model) && (img2imgActive || chainedPassesActive)),
  );
}

export function lowResStartMaxK(model, executedSteps) {
  const m = Number.isFinite(Number(executedSteps)) ? Math.trunc(Number(executedSteps)) : 0;
  return Math.max(0, isKrea2(model) ? Math.floor(m / 2) : m - 1);
}

export function lowResStartDefaults() {
  return {
    version: 1,
    enabled: false,
    k: "",
    scale: LOW_RES_START_DEFAULT_SCALE,
  };
}

// Executed step count `M` after ordinary single-source img2img strength truncation (`§6.13`).
// An imported checkpoint has no `defaults.steps`; its provider's default is in the feature facts.
export function lowResStartDefaultSteps(model) {
  const steps = Number(
    model?.defaults?.steps ??
      model?.feature_details?.low_res_start?.parameter_schema?.k?.default_executed_steps,
  );
  return Number.isInteger(steps) && steps > 0 ? steps : null;
}

export function resolveLowResStartExecutedSteps({
  model,
  stepsOverride,
  img2imgActive = false,
  img2imgStrength = 0.5,
  chainedPassesActive = false,
  firstChainedPassSteps = null,
} = {}) {
  const defaultSteps = lowResStartDefaultSteps(model) ?? (model?.id === "flux_schnell" ? 4 : 25);
  const rawSteps =
    stepsOverride !== "" && stepsOverride != null && Number.isFinite(Number(stepsOverride))
      ? Math.max(1, Math.trunc(Number(stepsOverride)))
      : defaultSteps;
  if (chainedPassesActive) {
    return Number.isInteger(Number(firstChainedPassSteps)) && Number(firstChainedPassSteps) > 0
      ? Math.trunc(Number(firstChainedPassSteps))
      : rawSteps;
  }
  if (!img2imgActive) {
    return rawSteps;
  }
  const strength = Number.isFinite(Number(img2imgStrength)) ? Number(img2imgStrength) : 0.5;
  const initTimeStep = strength > 0 ? Math.max(1, Math.floor(rawSteps * strength)) : 0;
  return Math.max(0, rawSteps - initTimeStep);
}

export function defaultLowResStartK(executedSteps) {
  const m = Number.isFinite(Number(executedSteps)) ? Math.trunc(Number(executedSteps)) : 0;
  if (m < 2) return 1;
  return Math.min(m - 1, Math.max(1, Math.floor(m / 2)));
}

export function resolveLowResStartDimensions({
  width = 1024,
  height = 1024,
  scale = LOW_RES_START_DEFAULT_SCALE,
  quantum = LOW_RES_START_QUANTUM,
  minDim = LOW_RES_START_MIN_DIM,
} = {}) {
  const fullWidth = Number.isFinite(Number(width)) && Number(width) > 0 ? Math.trunc(Number(width)) : 1024;
  const fullHeight = Number.isFinite(Number(height)) && Number(height) > 0 ? Math.trunc(Number(height)) : 1024;
  const numericScale = Number(scale);
  if (!Number.isFinite(numericScale) || numericScale <= 0) {
    return {
      lowWidth: 0,
      lowHeight: 0,
      fullWidth,
      fullHeight,
      valid: false,
      error: `Low-res scale must be between ${LOW_RES_START_MIN_SCALE} and ${LOW_RES_START_MAX_SCALE}.`,
    };
  }
  const q = Number.isInteger(quantum) && quantum > 0 ? quantum : LOW_RES_START_QUANTUM;
  const lowWidth = Math.floor((fullWidth * numericScale) / q) * q;
  const lowHeight = Math.floor((fullHeight * numericScale) / q) * q;
  if (!withinF32Bounds(numericScale, LOW_RES_START_MIN_SCALE, LOW_RES_START_MAX_SCALE)) {
    return {
      lowWidth,
      lowHeight,
      fullWidth,
      fullHeight,
      valid: false,
      error: `Low-res scale must be between ${LOW_RES_START_MIN_SCALE} and ${LOW_RES_START_MAX_SCALE}.`,
    };
  }
  if (lowWidth < minDim || lowHeight < minDim) {
    return {
      lowWidth,
      lowHeight,
      fullWidth,
      fullHeight,
      valid: false,
      error: `Low-res dimensions (${lowWidth}×${lowHeight}) must be at least ${minDim}×${minDim}.`,
    };
  }
  if (lowWidth >= fullWidth || lowHeight >= fullHeight) {
    return {
      lowWidth,
      lowHeight,
      fullWidth,
      fullHeight,
      valid: false,
      error: `Low-res dimensions (${lowWidth}×${lowHeight}) must be strictly smaller than ${fullWidth}×${fullHeight}.`,
    };
  }
  return {
    lowWidth,
    lowHeight,
    fullWidth,
    fullHeight,
    valid: true,
    error: null,
  };
}

export function resolveLowResStart({
  model = null,
  supported = false,
  options,
  executedSteps = 25,
  width = 1024,
  height = 1024,
} = {}) {
  const m = Number.isFinite(Number(executedSteps)) ? Math.max(0, Math.trunc(Number(executedSteps))) : 0;
  const maxK = lowResStartMaxK(model, m);
  const defaultK = defaultLowResStartK(m);
  const rawK = options?.k;
  const effectiveK =
    rawK === "" || rawK == null ? defaultK : Number(rawK);
  const rawScale = options?.scale;
  const effectiveScale =
    rawScale === "" || rawScale == null ? LOW_RES_START_DEFAULT_SCALE : Number(rawScale);
  const dims = resolveLowResStartDimensions({
    width,
    height,
    scale: effectiveScale,
  });

  if (!supported || !options?.enabled) {
    return {
      block: null,
      error: null,
      effectiveK,
      executedSteps: m,
      maxK,
      effectiveScale: Number.isFinite(effectiveScale) ? effectiveScale : LOW_RES_START_DEFAULT_SCALE,
      dimensions: dims,
    };
  }

  if (m < 2) {
    return {
      block: null,
      error: `Low-res start requires at least 2 executed steps (current M = ${m}).`,
      effectiveK,
      executedSteps: m,
      maxK,
      effectiveScale,
      dimensions: dims,
    };
  }

  if (!Number.isInteger(effectiveK) || effectiveK < 1 || effectiveK > maxK) {
    const range = maxK < m - 1 ? `1 ≤ K ≤ ${maxK} (half of ${m} steps)` : `1 ≤ K < ${m}`;
    return {
      block: null,
      error: `Low-res steps K (${rawK === "" || rawK == null ? effectiveK : rawK}) must be an integer with ${range}.`,
      effectiveK,
      executedSteps: m,
      maxK,
      effectiveScale,
      dimensions: dims,
    };
  }

  if (!dims.valid) {
    return {
      block: null,
      error: dims.error,
      effectiveK,
      executedSteps: m,
      maxK,
      effectiveScale,
      dimensions: dims,
    };
  }

  return {
    block: {
      version: 1,
      k: effectiveK,
      scale: f32Decimal(effectiveScale),
    },
    error: null,
    effectiveK,
    executedSteps: m,
    maxK,
    effectiveScale: f32Decimal(effectiveScale),
    dimensions: dims,
  };
}

export function lowResStartFromRecipe(recorded) {
  const defaults = lowResStartDefaults();
  if (!recorded || typeof recorded !== "object") return defaults;
  const k = recorded.k;
  if (k == null || k === "") return defaults;
  const numericK = Number(k);
  if (!Number.isFinite(numericK) || numericK < 1) return defaults;
  const rawScale = recorded.scale;
  const numericScale = Number(rawScale);
  const scale =
    rawScale != null && rawScale !== "" && Number.isFinite(numericScale)
      ? f32Decimal(numericScale)
      : LOW_RES_START_DEFAULT_SCALE;
  return {
    version: 1,
    enabled: true,
    k: Math.trunc(numericK),
    scale,
  };
}

// SW-7048 (ENG-16 / FEAT-2): User-configurable Chained Denoise Passes, capability-driven from
// `model?.features?.chained_denoise_passes === true` and `WholeJobWorkLimits::v1`.
export const CHAINED_DENOISE_PASSES_MAX_AUTHORED = 16;

export function supportsChainedDenoisePasses(
  model,
  { multiPhaseActive = false } = {},
) {
  return Boolean(
    model?.features?.chained_denoise_passes === true && !multiPhaseActive,
  );
}

export function defaultChainedPassEntry(index = 0) {
  return {
    pass_role: `user_pass_${index}`,
    steps: "",
    sampler: "",
    scheduler: "",
    denoise: index === 0 ? "1" : "0.5",
    guidance: "",
    transition: index === 0 ? "start" : "renoise",
    estimate_source: "endpoint_evaluation",
    history: "reset",
    explicit_seed: "",
  };
}

export function chainedDenoisePassesDefaults() {
  return {
    version: 1,
    enabled: false,
    passes: [defaultChainedPassEntry(0), defaultChainedPassEntry(1)],
  };
}

const CHAINED_TRANSITION_PARAM_KEYS = [
  "spatial_factor",
  "temporal_factor",
  "width",
  "height",
  "route_key",
];
const CHAINED_U64_MAX = 18446744073709551615n;

function transitionRequiresCleanEstimate(kind) {
  return (
    kind === "renoise" ||
    kind === "latent_resample" ||
    kind === "pixel_round_trip"
  );
}

export function chainedDenoisePassesFromRecipe(recorded, { adapterIndexMap = null } = {}) {
  const defaults = chainedDenoisePassesDefaults();
  if (!recorded || typeof recorded !== "object" || !Array.isArray(recorded.passes) || recorded.passes.length === 0) {
    return defaults;
  }
  const passes = recorded.passes.map((entry, index) => {
    const rawTransition =
      entry?.transition && typeof entry.transition === "object" && !Array.isArray(entry.transition)
        ? entry.transition
        : null;
    const transitionKind =
      typeof rawTransition?.kind === "string"
        ? rawTransition.kind
        : index === 0
          ? "start"
          : "renoise";
    let transitionParams = null;
    if (rawTransition) {
      for (const key of CHAINED_TRANSITION_PARAM_KEYS) {
        if (rawTransition[key] !== undefined) {
          if (!transitionParams) transitionParams = {};
          transitionParams[key] = structuredClone(rawTransition[key]);
        }
      }
    }
    const explicitSeed =
      entry?.seed_policy?.kind === "explicit" && typeof entry?.seed_policy?.seed === "string"
        ? entry.seed_policy.seed
        : "";
    const seedPolicyKind =
      typeof entry?.seed_policy?.kind === "string" && entry.seed_policy.kind !== "explicit"
        ? entry.seed_policy.kind
        : undefined;
    const hydrated = {
      pass_role: typeof entry?.pass_role === "string" && entry.pass_role.trim()
        ? entry.pass_role
        : `user_pass_${index}`,
      steps: entry?.steps != null ? String(entry.steps) : "",
      sampler: typeof entry?.sampler === "string" ? entry.sampler : "",
      scheduler: typeof entry?.scheduler === "string" ? entry.scheduler : "",
      denoise: entry?.denoise != null ? String(f32Decimal(Number(entry.denoise))) : "1",
      guidance: entry?.guidance != null ? String(f32Decimal(Number(entry.guidance))) : "",
      transition: transitionKind,
      transition_params: transitionParams,
      estimate_source:
        typeof entry?.estimate_source === "string"
          ? entry.estimate_source
          : undefined,
      history: entry?.history === "carry" ? "carry" : "reset",
      explicit_seed: explicitSeed,
    };
    if (seedPolicyKind) hydrated.seed_policy_kind = seedPolicyKind;
    if (typeof entry?.guidance_operator === "string") {
      hydrated.guidance_operator = entry.guidance_operator;
    }
    if (Array.isArray(entry?.adapters) && entry.adapters.length > 0) {
      const remapped = adapterIndexMap instanceof Map
        ? entry.adapters.flatMap((ref) => {
            const nextAdapter = adapterIndexMap.get(Number(ref?.adapter));
            if (nextAdapter === undefined) return [];
            return [{ ...structuredClone(ref), adapter: nextAdapter }];
          })
        : structuredClone(entry.adapters);
      if (remapped.length > 0) {
        hydrated.adapters = remapped;
      }
    }
    if (Array.isArray(entry?.target_streams) && entry.target_streams.length > 0) {
      hydrated.target_streams = structuredClone(entry.target_streams);
    }
    if (typeof entry?.legacy_pass_seed === "boolean") {
      hydrated.legacy_pass_seed = entry.legacy_pass_seed;
    }
    return hydrated;
  });
  return {
    version: 1,
    enabled: true,
    passes,
  };
}

export function resolveChainedDenoisePasses({
  supported = false,
  options,
} = {}) {
  if (!supported || !options?.enabled) {
    return { block: null, error: null, passCount: 0 };
  }
  const rawPasses = Array.isArray(options.passes) ? options.passes : [];
  if (rawPasses.length === 0) {
    return { block: null, error: "Add at least one denoise pass.", passCount: 0 };
  }
  if (rawPasses.length > CHAINED_DENOISE_PASSES_MAX_AUTHORED) {
    return {
      block: null,
      error: `Chained denoise passes cannot exceed ${CHAINED_DENOISE_PASSES_MAX_AUTHORED} passes.`,
      passCount: rawPasses.length,
    };
  }
  const passes = [];
  const seenRoles = new Set();
  for (let i = 0; i < rawPasses.length; i += 1) {
    const raw = rawPasses[i] ?? {};
    const pass = {};
    const role = typeof raw.pass_role === "string" ? raw.pass_role.trim() : "";
    const effectiveRole = role || `user_pass_${i}`;
    if (seenRoles.has(effectiveRole)) {
      return { block: null, error: `Duplicate pass role "${effectiveRole}" at pass ${i + 1}.`, passCount: rawPasses.length };
    }
    seenRoles.add(effectiveRole);
    if (role) pass.pass_role = role;

    if (!isBlankText(raw.steps)) {
      const steps = Number(raw.steps);
      if (!Number.isInteger(steps) || steps < 1) {
        return { block: null, error: `Pass ${i + 1} steps must be an integer >= 1.`, passCount: rawPasses.length };
      }
      pass.steps = steps;
    }
    if (!isBlankText(raw.sampler)) {
      pass.sampler = String(raw.sampler).trim();
    }
    if (!isBlankText(raw.scheduler)) {
      pass.scheduler = String(raw.scheduler).trim();
    }
    if (!isBlankText(raw.denoise)) {
      const denoise = Number(raw.denoise);
      if (!Number.isFinite(denoise) || denoise <= 0 || denoise > 1) {
        return { block: null, error: `Pass ${i + 1} denoise must be in (0, 1].`, passCount: rawPasses.length };
      }
      pass.denoise = f32Decimal(denoise);
    }
    if (!isBlankText(raw.guidance)) {
      const guidance = Number(raw.guidance);
      if (!Number.isFinite(guidance)) {
        return { block: null, error: `Pass ${i + 1} guidance must be finite.`, passCount: rawPasses.length };
      }
      pass.guidance = f32Decimal(guidance);
    }
    if (typeof raw.guidance_operator === "string" && raw.guidance_operator.trim()) {
      pass.guidance_operator = raw.guidance_operator.trim();
    }
    if (Array.isArray(raw.adapters) && raw.adapters.length > 0) {
      pass.adapters = structuredClone(raw.adapters);
    }
    if (Array.isArray(raw.target_streams) && raw.target_streams.length > 0) {
      pass.target_streams = structuredClone(raw.target_streams);
    }
    if (typeof raw.legacy_pass_seed === "boolean") {
      pass.legacy_pass_seed = raw.legacy_pass_seed;
    }
    const transitionKind = raw.transition || (i === 0 ? "start" : "renoise");
    if (i === 0 && transitionKind === "continue") {
      return { block: null, error: "Pass 1 cannot use Continue transition.", passCount: rawPasses.length };
    }
    if (i > 0 && transitionKind === "start") {
      return { block: null, error: `Pass ${i + 1} cannot use Start transition.`, passCount: rawPasses.length };
    }
    const transitionObj = { kind: transitionKind };
    if (raw.transition_params && typeof raw.transition_params === "object") {
      for (const key of CHAINED_TRANSITION_PARAM_KEYS) {
        if (raw.transition_params[key] !== undefined) {
          transitionObj[key] = structuredClone(raw.transition_params[key]);
        }
      }
    }
    pass.transition = transitionObj;
    if (typeof raw.estimate_source === "string" && raw.estimate_source.trim()) {
      if (transitionRequiresCleanEstimate(transitionKind)) {
        pass.estimate_source = raw.estimate_source;
      }
    }
    const history = raw.history === "carry" ? "carry" : "reset";
    if (history === "carry" && (i === 0 || transitionKind !== "continue")) {
      return { block: null, error: `Pass ${i + 1} can only carry solver history across a Continue transition.`, passCount: rawPasses.length };
    }
    pass.history = history;
    if (!isBlankText(raw.explicit_seed)) {
      const seedText = String(raw.explicit_seed).trim();
      if (!/^\d+$/.test(seedText)) {
        return { block: null, error: `Pass ${i + 1} explicit seed must be a non-negative integer.`, passCount: rawPasses.length };
      }
      if (BigInt(seedText) > CHAINED_U64_MAX) {
        return {
          block: null,
          error: `Pass ${i + 1} explicit seed exceeds u64::MAX (18446744073709551615).`,
          passCount: rawPasses.length,
        };
      }
      pass.seed_policy = { kind: "explicit", seed: seedText };
    } else if (typeof raw.seed_policy_kind === "string" && raw.seed_policy_kind.trim()) {
      pass.seed_policy = { kind: raw.seed_policy_kind.trim() };
    }
    passes.push(pass);
  }
  return {
    block: {
      version: 1,
      passes,
    },
    error: null,
    passCount: passes.length,
  };
}
