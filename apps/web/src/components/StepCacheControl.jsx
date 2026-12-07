import React from "react";
import {
  DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP,
  DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP,
  DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS,
  DEFAULT_STEP_CACHE_THRESHOLD,
  stepCacheDefaults,
} from "../stepCache.js";

// SW-7444 / OPT-17: explicit user opt-in diffusion step caching (First-Block Cache / TeaCache).
// Off by default and collapsed when off (OPT-5). Never auto-selected by admission or memory policy.
export const STEP_CACHE_TOOLTIP =
  "Explicit opt-in: skip redundant DiT denoising blocks using First-Block Cache (WaveSpeed-style) " +
  "or TeaCache when the step residual stays within threshold. Off by default; set threshold to 0 " +
  "for an exact zero-skip baseline.";

const STRATEGY_LABELS = {
  first_block_cache: "First-Block Cache (WaveSpeed)",
  tea_cache: "TeaCache (relative L1 residual)",
};

export function StepCacheControl({
  label = "Diffusion step caching",
  tooltip = STEP_CACHE_TOOLTIP,
  value,
  onChange,
  error = null,
}) {
  const state = { ...stepCacheDefaults(), ...(value ?? {}) };
  const update = (patch) => onChange({ ...state, ...patch });
  return (
    <details className="step-cache-control span-full" open={state.enabled || undefined}>
      <summary title={tooltip}>{label}</summary>
      <label className="checkline" title={tooltip}>
        <input
          aria-label={label}
          checked={Boolean(state.enabled)}
          onChange={(event) => update({ enabled: event.target.checked })}
          type="checkbox"
        />
        {label}
      </label>
      {state.enabled ? (
        <div className="step-cache-fields">
          <label>
            Strategy
            <select
              aria-label="Step cache strategy"
              onChange={(event) => update({ strategy: event.target.value })}
              value={state.strategy}
            >
              {Object.entries(STRATEGY_LABELS).map(([key, optionLabel]) => (
                <option key={key} value={key}>
                  {optionLabel}
                </option>
              ))}
            </select>
          </label>
          <label>
            Threshold
            <input
              aria-label="Step cache threshold"
              min={0}
              onChange={(event) => update({ threshold: event.target.value })}
              placeholder={String(DEFAULT_STEP_CACHE_THRESHOLD)}
              step={0.01}
              type="number"
              value={state.threshold ?? ""}
            />
          </label>
          <label>
            First steps to keep
            <input
              aria-label="First steps to keep"
              min={0}
              onChange={(event) => update({ firstStepsToKeep: event.target.value })}
              placeholder={String(DEFAULT_STEP_CACHE_FIRST_STEPS_TO_KEEP)}
              step={1}
              type="number"
              value={state.firstStepsToKeep ?? ""}
            />
          </label>
          <label>
            Last steps to keep
            <input
              aria-label="Last steps to keep"
              min={0}
              onChange={(event) => update({ lastStepsToKeep: event.target.value })}
              placeholder={String(DEFAULT_STEP_CACHE_LAST_STEPS_TO_KEEP)}
              step={1}
              type="number"
              value={state.lastStepsToKeep ?? ""}
            />
          </label>
          <label>
            Max consecutive skips
            <input
              aria-label="Max consecutive skips"
              min={0}
              onChange={(event) => update({ maxConsecutiveSkips: event.target.value })}
              placeholder={String(DEFAULT_STEP_CACHE_MAX_CONSECUTIVE_SKIPS)}
              step={1}
              type="number"
              value={state.maxConsecutiveSkips ?? ""}
            />
          </label>
          <span className="field-hint">
            Explicit opt-in only (off by default). Set threshold to 0 for an exact zero-skip baseline.
          </span>
          {error ? (
            <span className="field-error" role="alert">
              {error}
            </span>
          ) : null}
        </div>
      ) : null}
    </details>
  );
}
