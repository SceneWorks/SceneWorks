// Shared labels + helpers for the configurable sampler/scheduler controls. The
// curated vocabulary (epic 7114) matches the native mlx-gen / candle-gen gen-core
// Solver / Scheduler registries exactly — the names sent in the job's `advanced`
// block ARE the engine's sampler/scheduler ids. The studios source their dropdown
// contents from each model's per-backend manifest `limits.samplers` /
// `limits.schedulers` arrays (base `limits` overridden by `mlx.limits` /
// `candle.limits` for the active backend) so invalid combos are never selectable.

export const SAMPLER_LABELS = {
  default: "Model default",
  euler: "Euler",
  er_sde: "ER-SDE",
  euler_ancestral: "Euler ancestral",
  heun: "Heun (2nd-order)",
  dpmpp_2m: "DPM++ (2M)",
  dpmpp_sde: "DPM++ SDE",
  uni_pc: "UniPC",
  lcm: "LCM",
  ddim: "DDIM",
};

export const SCHEDULER_LABELS = {
  default: "Model default",
  normal: "Normal",
  moss_training_grid: "MOSS training grid",
  simple: "Simple (uniform)",
  karras: "Karras",
  exponential: "Exponential",
  sgm_uniform: "SGM uniform",
  beta: "Beta",
  // SW-7224: ComfyUI-ppm's `beta_1_1`, the beta scheduler at alpha = beta = 1 (MiniMax-H3-Image).
  beta_1_1: "Beta 1/1 (α = β = 1)",
  ddim_uniform: "DDIM uniform",
};

// Classifier-free-guidance policy (the orthogonal guidance axis, epic 7434). Names
// match gen-core's GuidanceMethod registry exactly. "cfg" is the engine's standard
// guidance (the N1 no-op the studio defaults to); the rest are advertised per-model-
// per-backend only where the linked engine honors them — CFG++ (cfg_pp) is MLX-only
// today (sc-8256), so the picker only appears for the SDXL family on the MLX backend.
export const GUIDANCE_METHOD_LABELS = {
  cfg: "CFG (standard)",
  cfg_rescale: "CFG rescale",
  apg: "APG (adaptive)",
  cfg_pp: "CFG++",
};

const SAMPLER_ORDER = [
  "default",
  "euler",
  "euler_ancestral",
  "heun",
  "dpmpp_2m",
  "dpmpp_sde",
  "uni_pc",
  "lcm",
  "ddim",
];
const SCHEDULER_ORDER = [
  "default",
  "normal",
  "simple",
  "karras",
  "exponential",
  "sgm_uniform",
  "beta",
  "beta_1_1",
  "ddim_uniform",
];
const GUIDANCE_METHOD_ORDER = ["cfg", "cfg_rescale", "apg", "cfg_pp"];

function uniqueOrdered(values, order) {
  const seen = new Set();
  const result = [];
  for (const key of order) {
    if (values.includes(key) && !seen.has(key)) {
      seen.add(key);
      result.push(key);
    }
  }
  // Append any keys not in our canonical ordering (forward-compat).
  for (const value of values) {
    if (typeof value === "string" && !seen.has(value)) {
      seen.add(value);
      result.push(value);
    }
  }
  return result;
}

// The effective `limits` for the active backend: the per-backend `mlx.limits` /
// `candle.limits` override when present, else the base `limits` (epic 7114 P5
// per-model-per-backend gating). `backend` is the active worker's backend
// ("mlx" | "candle"); a null/unknown backend falls back to the base menu.
export function effectiveLimits(model, backend) {
  const override = backend ? model?.[backend]?.limits : null;
  return override ?? model?.limits;
}

// Pull the menu out of a model manifest entry, falling back to default-only.
// When the menu has fewer than 2 entries, the studio hides the dropdown — the
// caller can use `samplerMenu.length > 1` to gate rendering.
export function samplerOptionsFromModel(model, backend) {
  const limits = effectiveLimits(model, backend);
  const values = Array.isArray(limits?.samplers) ? limits.samplers : ["default"];
  return uniqueOrdered(values, SAMPLER_ORDER);
}

export function schedulerOptionsFromModel(model, backend) {
  const limits = effectiveLimits(model, backend);
  const values = Array.isArray(limits?.schedulers) ? limits.schedulers : ["default"];
  return uniqueOrdered(values, SCHEDULER_ORDER);
}

// The guidance-method menu the active backend honors for this model (epic 7434).
// Falls back to the engine's standard ["cfg"] when the model advertises none — the
// studio hides the picker when fewer than 2 methods are offered (length > 1 gate),
// so only models that actually expose an alternative (CFG++ on SDXL/MLX) show it.
export function guidanceMethodOptionsFromModel(model, backend) {
  const limits = effectiveLimits(model, backend);
  const values = Array.isArray(limits?.guidanceMethods) ? limits.guidanceMethods : ["cfg"];
  return uniqueOrdered(values, GUIDANCE_METHOD_ORDER);
}

// Per-model defaults (UI initial values). The worker never reads these — they
// only set the studio form's initial sampler/scheduler choice. Falls back to
// "default" when the manifest doesn't pin one.
export function samplerDefaultFromModel(model) {
  const value = model?.defaults?.sampler;
  return typeof value === "string" && value.length ? value : "default";
}

export function schedulerDefaultFromModel(model) {
  const value = model?.defaults?.scheduler;
  return typeof value === "string" && value.length ? value : "default";
}

// The guidance method the studio selects initially. Defaults to "cfg" (the engine's
// standard guidance, the N1 no-op) so existing recipes are unchanged; a model may
// pin a different default via `defaults.guidanceMethod`.
export function guidanceMethodDefaultFromModel(model) {
  const value = model?.defaults?.guidanceMethod;
  return typeof value === "string" && value.length ? value : "cfg";
}

export function schedulerShiftDefaultFromModel(model) {
  const value = Number(model?.defaults?.schedulerShift);
  return Number.isFinite(value) && value > 0 ? value : 3.0;
}

export function stepsDefaultFromModel(model) {
  const value = Number(model?.defaults?.steps);
  return Number.isFinite(value) && value > 0 ? value : null;
}

// `limits.steps` — the EXACT set of denoise step counts a model can render, or `null` for no menu
// (sc-19502). Distilled models bake their sigma waypoints into training, so LTX-2.3 renders at 8
// steps and nothing else; the API and worker refuse anything off this menu.
//
// Deliberately mirrors `allowed_steps` in crates/sceneworks-core/src/video_request.rs, INCLUDING
// its "unsatisfiable means no menu" fallback: a menu whose entries are all unusable would otherwise
// pin the control to nothing and make the model unusable from the UI. A UI stricter than the gate
// blocks legal requests; a UI looser than it offers a knob the backend will refuse.
//
// ⚠️ Reads the BASE `limits` directly — NOT `effectiveLimits(model, backend)`, unlike every sampler
// helper above. That is load-bearing, not an oversight. `effectiveLimits` REPLACES the whole block
// with `mlx.limits` / `candle.limits` when one exists, so a model carrying a per-backend sampler
// override would read as having no step menu here while the Rust gate — which reads top-level
// `limits.steps` lane-agnostically — still refuses off-menu counts. That is precisely the UI/gate
// desync sc-19502 fixed. The step count is a property of the distilled weights, not of the backend
// (both LTX lanes bake the identical schedule), so there is deliberately no per-lane form of this
// key; `both_ltx_lanes_agree_on_one_legal_step_count` asserts none appears.
export function stepsMenuFromModel(model) {
  const raw = model?.limits?.steps;
  if (!Array.isArray(raw)) return null;
  const menu = raw
    .map((value) => (typeof value === "number" ? value : Number.NaN))
    .filter((value) => Number.isInteger(value) && value > 0);
  return menu.length ? menu : null;
}

export function guidanceDefaultFromModel(model) {
  const value = Number(model?.defaults?.guidanceScale);
  return Number.isFinite(value) ? value : null;
}

// The Steps input's ceiling (sc-25679): the historical 80, raised to the model's own default when
// that is higher — Iris-3B ships 100 steps. Mirrors the worker's `max_requested_steps`, which clamps
// `advanced.steps` to the same bound, so the form never offers a count the worker would cut down.
export const BASE_MAX_STEPS = 80;

export function maxStepsForModel(model) {
  // sc-24215: a declared `limits.hardMaxSteps` is the model's own ceiling (Supra2-IMG).
  const declared = model?.limits?.hardMaxSteps;
  if (Number.isInteger(declared) && declared > 0) return declared;
  return Math.max(BASE_MAX_STEPS, stepsDefaultFromModel(model) ?? 0);
}

// The ONE step count a model runs, or `null` when steps are a real control (SW-7100). A model whose
// declared `limits.hardMinSteps` equals its `limits.hardMaxSteps` has no step choice — MiniMax-H3-
// Image's distilled sampler has one output head per step, so six is the only legal count — and the
// studios hide the Steps control and leave the step count to the model default rather than offer
// a field whose every other value the API refuses.
export function fixedStepsForModel(model) {
  const min = model?.limits?.hardMinSteps;
  const max = model?.limits?.hardMaxSteps;
  return Number.isInteger(min) && min > 0 && min === max ? min : null;
}

// Is the negative prompt inert for this model at this guidance (sc-25679)? A model declaring
// `image.negativePromptRequiresGuidance` treats the negative prompt as the CFG unconditional, so at
// the model's CFG-off guidance its engine refuses one. `guidanceOverride` is the Studio's raw override
// ("" = use the model default). Absent declaration = never inert.
export function negativePromptInertAtGuidance(model, guidanceOverride, guidance) {
  if (model?.image?.negativePromptRequiresGuidance !== true) return false;
  return guidanceIsOff(model, guidanceOverride, guidance);
}

// An explicit override wins over a cleared field's default. Alternate sampling regimes can
// supply their own default and off value without changing the model's ordinary guidance.
export function guidanceIsOff(model, guidanceOverride, {
  defaultValue = guidanceDefaultFromModel(model),
  offValue = model?.image?.guidanceOffValue ?? 1,
} = {}) {
  const override = guidanceOverride === "" || guidanceOverride == null ? Number.NaN : Number(guidanceOverride);
  return (Number.isFinite(override) ? override : defaultValue) === offValue;
}

// sc-24215: a model with ONE native size (`limits.minDimension === limits.maxDimension`,
// Supra2-IMG's 256×256) says so beside the size picker, so the fixed output is never a surprise.
export function nativeResolutionHint(model) {
  const min = model?.limits?.minDimension;
  const max = model?.limits?.maxDimension;
  return Number.isInteger(min) && min > 0 && min === max
    ? `${model.name} renders at its native ${min}×${max} only.`
    : null;
}

// sc-24215: `image.maxPromptTokens` — the engine reads that many prompt tokens for text-to-image.
// What it does with more is `image.promptOverflow` (SW-7163): `truncate` (the default; the image
// records a `prompt_truncated` warning) or `refuse` (Krea 2 fails the render with a length error).
// It is the text-to-image limit only (Krea 2's edit encodes with a far larger one), so no hint in
// another mode.
export function promptTokenLimitHint(model, mode = "text_to_image") {
  const tokens = model?.image?.maxPromptTokens;
  if (!(Number.isInteger(tokens) && tokens > 0) || mode !== "text_to_image") return null;
  return model.image.promptOverflow === "refuse"
    ? `${model.name} reads up to ${tokens.toLocaleString("en-US")} prompt tokens; a longer prompt is refused.`
    : `${model.name} reads up to ${tokens} prompt tokens; anything longer is truncated and the image is flagged.`;
}

// The patch-grid hint (sc-25681): `image.patchGridVisibleBelow` (Iris-3B, 1024) — informational,
// the size is never restricted.
export function patchGridHint(model, width, height) {
  const side = model?.image?.patchGridVisibleBelow;
  return side > 0 && (width < side || height < side)
    ? `Below ${side}px a side, ${model.name} shows a visible patch grid.`
    : null;
}
