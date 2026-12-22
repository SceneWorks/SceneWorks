import React from "react";
import { lazyInteraction, trackedLazy } from "../../components/LazyScreen.jsx";
import { GeneratedOptionDisclosure } from "../../optionPanels/GeneratedOptionControl.jsx";
import {
  createIrisRestoreRenderer,
  createLayoutEditorRenderer,
  createMossImageEditRenderer,
  createNumberPairRenderer,
  createPhaseEditorRenderer,
  createPoseEditorRenderer,
  createPromptBatchRenderer,
  createStructuredPromptRenderer,
  createStructuredRendererRegistry,
} from "../../optionPanels/structuredRenderers.jsx";
import { AspectResolutionPicker } from "./AspectResolutionPicker.jsx";
import { LossyAttentionControl } from "../../components/LossyAttentionControl.jsx";
import { IrisRestoreControls } from "../../components/IrisRestoreControls.jsx";
import StructuredPromptBuilder from "../../components/StructuredPromptBuilder.jsx";
import BatchPromptPanel from "../../components/BatchPromptPanel.jsx";

// Only mounted for FLUX.3 layout-enabled models; lazy-loaded with boxGeometry to keep Image Studio under its route budget.
const LazyFlux3LayoutEditor = trackedLazy(() => import("../../components/Flux3LayoutEditor.jsx"), "Flux3LayoutEditor");
// Only mounted when a pose-control drawer is opened; lazy-loaded to keep Image Studio under its route budget.
const LazyPoseLibraryPicker = trackedLazy(() => import("../../components/PoseLibraryPicker.jsx"), "PoseLibraryPicker");
import { StepCacheControl } from "../../components/StepCacheControl.jsx";
import { StyleAxisRow } from "../../components/generationStudio.jsx";
import { InfoTip } from "../../components/InfoTip.jsx";
import { formatMegapixels, megapixelsOf } from "../../aspectResolution.js";
import {
  CHAINED_DENOISE_PASSES_MAX_AUTHORED,
  defaultChainedPassEntry,
  H3_IMAGE_LCM_FIELDS,
  H3_IMAGE_SAMPLER_LABELS,
  LOW_RES_START_MAX_SCALE,
  LOW_RES_START_MIN_SCALE,
} from "./samplingControls.js";
// Shared with Video Studio and only mounted for a model that declares NAG (or a restored NAG draft);
// lazy-loaded to keep Image Studio under its route budget.
const LazyNagControl = trackedLazy(() => import("../../components/NagControl.jsx"), "NagControl");
// Only mounted in Sampling settings for a model whose `loraCompatibility.types` declares
// "acceleration" (Krea 2's multi-phase denoise, text-to-image); lazy-loaded to keep Image Studio
// and its Sampling settings chunk under their budgets.
const LazyMultiPhaseEditor = trackedLazy(() => import("../../components/MultiPhaseEditor.jsx"), "MultiPhaseEditor");
// Only mounted for MOSS-Image models; lazy-loaded to keep Image Studio and its Sampling settings
// chunk under their budgets.
const MossOrdinaryControls = lazyInteraction(
  () => import("./MossOrdinaryControls.jsx"), "MossOrdinaryControls", "MOSS settings", { className: "span-full" },
);
// Only mounted for an enhanced MOSS-Image request; carries the enhancer's long default system prompt.
const MossPromptEnhancerControls = lazyInteraction(
  () => import("./MossPromptEnhancerControls.jsx"), "MossPromptEnhancerControls", "MOSS prompt enhancer", { className: "span-full" },
);
const MossImageEditControls = lazyInteraction(
  () => import("../../components/MossImageEditControls.jsx"), "MossImageEditControls", "MOSS edit settings", { className: "span-full" },
);

function AspectResolutionRenderer({ binding }) {
  return (
    <AspectResolutionPicker
      envelope={binding.envelope}
      info={binding.info}
      onChange={binding.onChange}
      onRequestChange={binding.onRequestChange}
      request={binding.request}
      resolution={binding.value}
    />
  );
}

function LossyAttentionRenderer({ binding, ctx }) {
  return (
    <LossyAttentionControl
      backend={binding.backend}
      error={binding.error}
      model={ctx?.model}
      onChange={binding.onChange}
      value={binding.value}
    />
  );
}

function StepCacheRenderer({ label, tooltip, binding }) {
  return (
    <StepCacheControl
      error={binding.error}
      label={label}
      onChange={binding.onChange}
      tooltip={tooltip}
      value={binding.value}
    />
  );
}

function LowResStartRenderer({ label, tooltip, binding }) {
  const { value: lowResStart, onChange: setLowResStart, resolved: lowResStartResolved } = binding;
  const { lowWidth = 0, lowHeight = 0, fullWidth = 0, fullHeight = 0 } = lowResStartResolved?.dimensions ?? {};
  const lowMegapixels = formatMegapixels(megapixelsOf(lowWidth, lowHeight));
  const fullMegapixels = formatMegapixels(megapixelsOf(fullWidth, fullHeight));
  return (
    <div className="low-res-start-controls span-full">
      <label className="checkline low-res-start-toggle" title={tooltip}>
        <input
          aria-label={label}
          checked={Boolean(lowResStart?.enabled)}
          onChange={(event) =>
            setLowResStart((current) => ({ ...current, enabled: event.target.checked }))
          }
          type="checkbox"
        />
        {label}
      </label>
      {lowResStart?.enabled ? (
        <div className="low-res-start-fields">
          <label>
            Low-res steps (K)
            <input
              aria-label="Low-res steps (K)"
              max={Math.max(1, lowResStartResolved?.maxK ?? 1)}
              min={1}
              onChange={(event) =>
                setLowResStart((current) => ({
                  ...current,
                  k: event.target.value === "" ? "" : Number(event.target.value),
                }))
              }
              step={1}
              type="number"
              value={
                lowResStart?.k === "" || lowResStart?.k == null
                  ? (lowResStartResolved?.effectiveK ?? 1)
                  : lowResStart.k
              }
            />
          </label>
          <label>
            {`Phase split (${lowResStartResolved?.effectiveK ?? 1} / ${lowResStartResolved?.executedSteps ?? 0})`}
            <input
              aria-label="Low-res K / M slider"
              disabled={(lowResStartResolved?.executedSteps ?? 0) < 2}
              max={Math.max(1, lowResStartResolved?.maxK ?? 1)}
              min={1}
              onChange={(event) =>
                setLowResStart((current) => ({
                  ...current,
                  k: Number(event.target.value),
                }))
              }
              step={1}
              type="range"
              value={Math.min(
                Math.max(1, Number(lowResStartResolved?.effectiveK ?? 1)),
                Math.max(1, lowResStartResolved?.maxK ?? 1),
              )}
            />
            <span>{`${lowResStartResolved?.effectiveK ?? 1} / ${lowResStartResolved?.executedSteps ?? 0}`}</span>
          </label>
          <label>
            <span className="field-label">
              Low-res scale
              <InfoTip help="image-model-settings#low-res-start" label="About low-res scale">
                Multiplies the width and the height, not the megapixels: 0.5 halves each side, so the low-res steps run
                at a quarter of the pixels. 0.7 is about half the pixels.
              </InfoTip>
            </span>
            <input
              aria-label="Low-res scale"
              max={LOW_RES_START_MAX_SCALE}
              min={LOW_RES_START_MIN_SCALE}
              onChange={(event) =>
                setLowResStart((current) => ({
                  ...current,
                  scale: event.target.value === "" ? "" : Number(event.target.value),
                }))
              }
              step={0.05}
              type="number"
              value={lowResStart?.scale ?? 0.5}
            />
          </label>
          <span
            className="field-hint low-res-start-dimensions"
            data-testid="low-res-start-dimensions"
            role={lowResStartResolved?.error ? "alert" : "status"}
          >
            {lowResStartResolved?.error ||
              `Resolved grid: ${lowWidth}×${lowHeight} → ${fullWidth}×${fullHeight} (K=${lowResStartResolved?.effectiveK ?? 1} / M=${lowResStartResolved?.executedSteps ?? 0}) · ${lowMegapixels} MP → ${fullMegapixels} MP`}
          </span>
        </div>
      ) : null}
    </div>
  );
}

function ChainedDenoisePassesRenderer({ label, binding }) {
  const {
    value: chain,
    onChange: setChain,
    resolved: chainResolved,
    samplerOptions = [],
    schedulerOptions = [],
  } = binding;
  const passes = Array.isArray(chain?.passes) ? chain.passes : [];
  const updatePass = (index, patch) => {
    setChain((current) => ({
      ...current,
      passes: (current?.passes ?? []).map((entry, idx) => (idx === index ? { ...entry, ...patch } : entry)),
    }));
  };
  const addPass = () => {
    setChain((current) => {
      const existing = Array.isArray(current?.passes) ? current.passes : [];
      if (existing.length >= CHAINED_DENOISE_PASSES_MAX_AUTHORED) return current;
      const usedRoles = new Set(existing.map((entry) => entry?.pass_role).filter(Boolean));
      let nextRoleIdx = existing.length;
      while (usedRoles.has(`user_pass_${nextRoleIdx}`)) {
        nextRoleIdx += 1;
      }
      const nextPass = defaultChainedPassEntry(existing.length);
      nextPass.pass_role = `user_pass_${nextRoleIdx}`;
      return { ...current, passes: [...existing, nextPass] };
    });
  };
  const removePass = (index) => {
    setChain((current) => {
      const existing = Array.isArray(current?.passes) ? current.passes : [];
      if (existing.length <= 1) return current;
      const next = existing.filter((_, idx) => idx !== index);
      if (next.length > 0) {
        next[0] = {
          ...next[0],
          transition: "start",
          transition_params: null,
          history: "reset",
        };
      }
      return { ...current, passes: next };
    });
  };
  return (
    <div className="chained-denoise-passes-controls span-full">
      <label className="checkline chained-denoise-passes-toggle">
        <input
          aria-label={label}
          checked={Boolean(chain?.enabled)}
          onChange={(event) =>
            setChain((current) => ({ ...current, enabled: event.target.checked }))
          }
          type="checkbox"
        />
        {label}
      </label>
      {chain?.enabled ? (
        <div className="chained-denoise-passes-list" data-testid="chained-denoise-passes-editor">
          {passes.map((pass, index) => (
            <div className="chained-denoise-pass-row" key={index}>
              <div className="chained-denoise-pass-header">
                <strong>{`Pass ${index + 1}`}</strong>
                {passes.length > 1 ? (
                  <button
                    aria-label={`Remove pass ${index + 1}`}
                    onClick={() => removePass(index)}
                    type="button"
                  >
                    Remove
                  </button>
                ) : null}
              </div>
              <label>
                Steps
                <input
                  aria-label={`Pass ${index + 1} steps`}
                  min={1}
                  onChange={(event) => updatePass(index, { steps: event.target.value })}
                  placeholder="Inherit"
                  step={1}
                  type="number"
                  value={pass.steps ?? ""}
                />
              </label>
              <label>
                Denoise
                <input
                  aria-label={`Pass ${index + 1} denoise`}
                  max={1}
                  min={0.0001}
                  onChange={(event) => updatePass(index, { denoise: event.target.value })}
                  step="any"
                  type="number"
                  value={pass.denoise ?? "1"}
                />
              </label>
              {index > 0 ? (
                <label>
                  Transition
                  <select
                    aria-label={`Pass ${index + 1} transition`}
                    onChange={(event) => {
                      const nextTransition = event.target.value;
                      const patch = {
                        transition: nextTransition,
                        transition_params: null,
                      };
                      if (nextTransition !== "continue") {
                        patch.history = "reset";
                      }
                      updatePass(index, patch);
                    }}
                    value={pass.transition ?? "renoise"}
                  >
                    <option value="renoise">Re-noise</option>
                    <option value="continue">Continue</option>
                    {pass.transition &&
                    pass.transition !== "renoise" &&
                    pass.transition !== "continue" ? (
                      <option value={pass.transition}>{pass.transition}</option>
                    ) : null}
                  </select>
                </label>
              ) : null}
              <GeneratedOptionDisclosure summary={`Pass ${index + 1} overrides`}>
                <label>
                  Sampler
                  <select
                    aria-label={`Pass ${index + 1} sampler`}
                    onChange={(event) => updatePass(index, { sampler: event.target.value })}
                    value={pass.sampler ?? ""}
                  >
                    <option value="">Inherit</option>
                    {samplerOptions.filter((s) => s !== "default").map((s) => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Scheduler
                  <select
                    aria-label={`Pass ${index + 1} scheduler`}
                    onChange={(event) => updatePass(index, { scheduler: event.target.value })}
                    value={pass.scheduler ?? ""}
                  >
                    <option value="">Inherit</option>
                    {schedulerOptions.filter((s) => s !== "default").map((s) => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Guidance
                  <input
                    aria-label={`Pass ${index + 1} guidance`}
                    onChange={(event) => updatePass(index, { guidance: event.target.value })}
                    placeholder="Inherit"
                    step="any"
                    type="number"
                    value={pass.guidance ?? ""}
                  />
                </label>
                <label>
                  Explicit seed
                  <input
                    aria-label={`Pass ${index + 1} explicit seed`}
                    onChange={(event) => updatePass(index, { explicit_seed: event.target.value })}
                    placeholder="Derived"
                    type="text"
                    value={pass.explicit_seed ?? ""}
                  />
                </label>
              </GeneratedOptionDisclosure>
            </div>
          ))}
          <button
            disabled={passes.length >= CHAINED_DENOISE_PASSES_MAX_AUTHORED}
            onClick={addPass}
            type="button"
          >
            Add pass
          </button>
          <span
            className="field-hint"
            data-testid="chained-denoise-passes-status"
            role={chainResolved?.error ? "alert" : "status"}
          >
            {chainResolved?.error || `${passes.length} chained pass${passes.length === 1 ? "" : "es"} active (v1)`}
          </span>
        </div>
      ) : null}
    </div>
  );
}

function NagRenderer({ label, binding }) {
  return (
    <React.Suspense fallback={null}>
      <LazyNagControl
        capability={binding.capability}
        label={label}
        onChange={binding.onChange}
        supported={binding.supported}
        value={binding.value}
      />
    </React.Suspense>
  );
}

function PagRenderer({ binding }) {
  const { value: pag, onChange: setPag, capability: pagCapability, error: pagError } = binding;
  return (
    <div className="pag-controls span-full">
      <label>
        <span className="field-label">
          PAG scale
          <InfoTip help="image-model-settings#perturbed-attention-guidance" label="About PAG scale">
            {`Recommended: ${pagCapability.recommendedScale} · default blocks [${pagCapability.defaultLayers.join(", ")}] · window [${pagCapability.defaultStart}, ${pagCapability.defaultStop})`}
          </InfoTip>
        </span>
        <input
          aria-label="PAG scale"
          onChange={(event) => setPag((current) => ({ ...current, scale: event.target.value }))}
          placeholder="0 (Off)"
          step="any"
          type="number"
          value={pag.scale}
        />
        {pagError ? <span className="field-hint" role="alert">{pagError}</span> : null}
      </label>
      <GeneratedOptionDisclosure className="pag-advanced" summary="Advanced PAG overrides">
        <div className="pag-advanced-grid">
          <label>
            PAG blocks
            <input
              aria-label="PAG blocks"
              onChange={(event) => setPag((current) => ({ ...current, layers: event.target.value }))}
              placeholder={`Default (${pagCapability.defaultLayers.join(", ")})`}
              type="text"
              value={pag.layers}
            />
            <span className="field-hint">
              {`0..${pagCapability.numBlocks - 1} (${pagCapability.blockDomain})`}
            </span>
          </label>
          <label>
            PAG adaptive scale
            <input
              aria-label="PAG adaptive scale"
              onChange={(event) => setPag((current) => ({ ...current, adaptiveScale: event.target.value }))}
              placeholder="0"
              step="any"
              type="number"
              value={pag.adaptiveScale}
            />
          </label>
          <label>
            PAG window start
            <input
              aria-label="PAG window start"
              onChange={(event) => setPag((current) => ({ ...current, start: event.target.value }))}
              placeholder={String(pagCapability.defaultStart)}
              step="any"
              type="number"
              value={pag.start}
            />
          </label>
          <label>
            PAG window stop
            <input
              aria-label="PAG window stop"
              onChange={(event) => setPag((current) => ({ ...current, stop: event.target.value }))}
              placeholder={String(pagCapability.defaultStop)}
              step="any"
              type="number"
              value={pag.stop}
            />
          </label>
        </div>
      </GeneratedOptionDisclosure>
    </div>
  );
}

function H3ImageSamplerRenderer({ label, binding }) {
  const { value: h3ImageSampler, onChange: setH3ImageSampler, error: h3ImageSamplerError } = binding;
  return (
    <>
      <label>
        {label}
        <select
          aria-label="MiniMax-H3-Image sampler"
          onChange={(event) => setH3ImageSampler((current) => ({ ...current, sampler: event.target.value }))}
          value={h3ImageSampler.sampler}
        >
          {Object.entries(H3_IMAGE_SAMPLER_LABELS).map(([value, optionLabel]) => (
            <option key={value} value={value}>{optionLabel}</option>
          ))}
        </select>
      </label>
      {h3ImageSampler.sampler === "lcm" ? (
        <>
          {H3_IMAGE_LCM_FIELDS.map(({ key, label: fieldLabel, min, max, step }) => (
            <label key={key}>
              {fieldLabel}
              <input
                max={max}
                min={min}
                onChange={(event) => setH3ImageSampler((current) => ({ ...current, [key]: event.target.value }))}
                step={step}
                type="number"
                value={h3ImageSampler[key]}
              />
            </label>
          ))}
          {h3ImageSamplerError ? (
            <span className="field-hint span-full" role="alert">{h3ImageSamplerError}</span>
          ) : null}
        </>
      ) : null}
    </>
  );
}

function MossOrdinaryRenderer({ disabled, binding }) {
  return (
    <MossOrdinaryControls
      disabled={disabled}
      onChange={binding.onChange}
      options={binding.value}
      uncondPlaceholder={binding.uncondPlaceholder}
    />
  );
}

function MossPromptEnhancerRenderer({ disabled, binding }) {
  return (
    <MossPromptEnhancerControls
      disabled={disabled}
      onChange={binding.onChange}
      value={binding.value}
    />
  );
}

function AppearanceMenuRenderer({ binding }) {
  return <StyleAxisRow {...binding.styleAxisProps} />;
}

function SuspendedFlux3LayoutEditor(props) {
  return (
    <React.Suspense fallback={null}>
      <LazyFlux3LayoutEditor {...props} />
    </React.Suspense>
  );
}

function SuspendedMultiPhaseEditor(props) {
  return (
    <React.Suspense fallback={null}>
      <LazyMultiPhaseEditor {...props} />
    </React.Suspense>
  );
}

function SuspendedPoseLibraryPicker(props) {
  return (
    <React.Suspense fallback={null}>
      <LazyPoseLibraryPicker {...props} />
    </React.Suspense>
  );
}

const StructuredPromptRenderer = createStructuredPromptRenderer(StructuredPromptBuilder);

export const IMAGE_CUSTOM_RENDERERS = createStructuredRendererRegistry({
  aspectResolution: AspectResolutionRenderer,
  lossyAttention: LossyAttentionRenderer,
  stepCache: StepCacheRenderer,
  numberPair: createNumberPairRenderer(InfoTip),
  lowResStart: LowResStartRenderer,
  chainedDenoisePasses: ChainedDenoisePassesRenderer,
  nag: NagRenderer,
  pag: PagRenderer,
  h3ImageSampler: H3ImageSamplerRenderer,
  mossOrdinary: MossOrdinaryRenderer,
  mossPromptEnhancer: MossPromptEnhancerRenderer,
  phaseEditor: createPhaseEditorRenderer(SuspendedMultiPhaseEditor, InfoTip),
  poseEditor: createPoseEditorRenderer(SuspendedPoseLibraryPicker),
  layoutEditor: createLayoutEditorRenderer(SuspendedFlux3LayoutEditor),
  structuredPrompt: StructuredPromptRenderer,
  ideogramCaption: StructuredPromptRenderer,
  mossImageEdit: createMossImageEditRenderer(MossImageEditControls),
  promptBatch: createPromptBatchRenderer(BatchPromptPanel),
  irisRestore: createIrisRestoreRenderer(IrisRestoreControls),
  appearanceMenu: AppearanceMenuRenderer,
});
