// SW-7444 / OPT-17: explicit user opt-in diffusion step caching (First-Block Cache / TeaCache).
//
// Invariants (E11):
// - OFF by default: absent/disabled state resolves to `block: null` and NEVER emits `stepCache`.
// - Explicit user opt-in only: never auto-selected by admission or memory strategy.
// - Zero-skip floor: `threshold: 0` is valid and forwarded to the engine so telemetry records
//   `skippedSteps: 0`. Negative or non-finite thresholds fail closed with an error.

export const STEP_CACHE_STRATEGIES = ["first_block_cache", "tea_cache"];
export const DEFAULT_STEP_CACHE_STRATEGY = "first_block_cache";
export const DEFAULT_STEP_CACHE_THRESHOLD = 0.12;
export const DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP = 1;
export const DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP = 1;
export const DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS = 2;

const DISTILLED_SAMPLERS = new Set(["lightning", "lcm", "hyper"]);

export function stepCacheDefaults() {
  return {
    enabled: false,
    strategy: DEFAULT_STEP_CACHE_STRATEGY,
    threshold: String(DEFAULT_STEP_CACHE_THRESHOLD),
    firstStepsToKeep: "",
    lastStepsToKeep: "",
    maxConsecutiveSkips: "",
  };
}

function parseOptionalNonNegInt(raw, label) {
  if (raw === "" || raw === null || raw === undefined) {
    return { value: null, error: null };
  }
  const num = Number(raw);
  if (!Number.isInteger(num) || num < 0) {
    return { value: null, error: `${label} must be a non-negative integer.` };
  }
  return { value: num, error: null };
}

/**
 * Resolve studio step-cache UI state into the wire `advanced.stepCache` block.
 *
 * Returns `{ block, error }`:
 * - When disabled or not applicable to the selected model, returns `{ block: null, error: null }`
 *   so `stepCache` is NEVER emitted on default/off or unsupported requests.
 * - When enabled on a supported model, validates route compatibility and numeric bounds and
 *   returns the canonical camelCase `StepCacheWire` payload.
 */
export function resolveStepCache({
  options,
  applicable = true,
  lightning = false,
  transformerVariant = null,
  sampler = null,
} = {}) {
  const state = { ...stepCacheDefaults(), ...(options ?? {}) };
  if (!state.enabled || !applicable) {
    return { block: null, error: null };
  }
  if (lightning) {
    return {
      block: null,
      error:
        "Diffusion step caching is not supported with 4-step Lightning mode; turn Lightning off or disable step caching.",
    };
  }
  if (
    typeof transformerVariant === "string" &&
    transformerVariant.trim().toLowerCase() === "distilled"
  ) {
    return {
      block: null,
      error:
        "Diffusion step caching is not supported with the LTX-2.5 distilled transformer; switch to Dev or disable step caching.",
    };
  }
  if (typeof sampler === "string" && DISTILLED_SAMPLERS.has(sampler.trim().toLowerCase())) {
    return {
      block: null,
      error:
        "Diffusion step caching is not supported with distilled few-step samplers (lightning/lcm/hyper).",
    };
  }

  const strategy = STEP_CACHE_STRATEGIES.includes(state.strategy)
    ? state.strategy
    : DEFAULT_STEP_CACHE_STRATEGY;

  let threshold = null;
  if (state.threshold !== "" && state.threshold !== null && state.threshold !== undefined) {
    const num = Number(state.threshold);
    if (!Number.isFinite(num) || num < 0) {
      return {
        block: null,
        error: "Step cache threshold must be a finite number >= 0 (0 skips zero steps).",
      };
    }
    threshold = num;
  }

  const first = parseOptionalNonNegInt(state.firstStepsToKeep, "First steps to keep");
  if (first.error) return { block: null, error: first.error };

  const last = parseOptionalNonNegInt(state.lastStepsToKeep, "Last steps to keep");
  if (last.error) return { block: null, error: last.error };

  const maxSkips = parseOptionalNonNegInt(state.maxConsecutiveSkips, "Max consecutive skips");
  if (maxSkips.error) return { block: null, error: maxSkips.error };

  const block = {
    enabled: true,
    strategy,
    ...(threshold !== null ? { threshold } : {}),
    ...(first.value !== null ? { firstStepsToKeep: first.value } : {}),
    ...(last.value !== null ? { lastStepsToKeep: last.value } : {}),
    ...(maxSkips.value !== null ? { maxConsecutiveSkips: maxSkips.value } : {}),
  };
  return { block, error: null };
}

/**
 * Restore studio step-cache state from a persisted/shared `rawAdapterSettings.stepCache` object.
 * Absent, null, empty `{}`, or `{ enabled: false }` restores to OFF defaults.
 */
export function stepCacheFromRecipe(raw) {
  const defaults = stepCacheDefaults();
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return defaults;
  }
  if (raw.enabled === false) {
    return defaults;
  }
  const hasAnyField =
    raw.enabled === true ||
    raw.strategy !== undefined ||
    raw.threshold !== undefined ||
    raw.firstStepsToKeep !== undefined ||
    raw.first_steps_to_keep !== undefined ||
    raw.lastStepsToKeep !== undefined ||
    raw.last_steps_to_keep !== undefined ||
    raw.maxConsecutiveSkips !== undefined ||
    raw.max_consecutive_skips !== undefined;
  if (!hasAnyField) {
    return defaults;
  }
  const firstSteps = raw.firstStepsToKeep ?? raw.first_steps_to_keep;
  const lastSteps = raw.lastStepsToKeep ?? raw.last_steps_to_keep;
  const maxSkips = raw.maxConsecutiveSkips ?? raw.max_consecutive_skips;
  return {
    enabled: true,
    strategy: STEP_CACHE_STRATEGIES.includes(raw.strategy)
      ? raw.strategy
      : DEFAULT_STEP_CACHE_STRATEGY,
    threshold: raw.threshold !== undefined && raw.threshold !== null ? String(raw.threshold) : "0",
    firstStepsToKeep: firstSteps !== undefined && firstSteps !== null ? String(firstSteps) : "",
    lastStepsToKeep: lastSteps !== undefined && lastSteps !== null ? String(lastSteps) : "",
    maxConsecutiveSkips: maxSkips !== undefined && maxSkips !== null ? String(maxSkips) : "",
  };
}
