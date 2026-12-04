import React from "react";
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
import { MossOrdinaryControls } from "./MossOrdinaryControls.jsx";
import { MultiPhaseEditor } from "../../components/MultiPhaseEditor.jsx";
import { IrisRestoreControls } from "../../components/IrisRestoreControls.jsx";
import { MossImageEditControls } from "../../components/MossImageEditControls.jsx";
import StructuredPromptBuilder from "../../components/StructuredPromptBuilder.jsx";
import BatchPromptPanel from "../../components/BatchPromptPanel.jsx";

// Only mounted for FLUX.3 layout-enabled models; lazy-loaded with boxGeometry to keep Image Studio under its route budget.
const LazyFlux3LayoutEditor = React.lazy(() =>
  import("../../components/Flux3LayoutEditor.jsx").then((mod) => ({ default: mod.Flux3LayoutEditor })),
);
// Only mounted when a pose-control drawer is opened; lazy-loaded to keep Image Studio under its route budget.
const LazyPoseLibraryPicker = React.lazy(() =>
  import("../../components/PoseLibraryPicker.jsx").then((mod) => ({ default: mod.PoseLibraryPicker })),
);
import { StyleAxisRow } from "../../components/generationStudio.jsx";
import { InfoTip } from "../../components/InfoTip.jsx";
import {
  H3_IMAGE_LCM_FIELDS,
  H3_IMAGE_SAMPLER_LABELS,
  LOW_RES_START_MAX_SCALE,
  LOW_RES_START_MIN_SCALE,
  NAG_FIELDS,
} from "./samplingControls.js";

function AspectResolutionRenderer({ binding }) {
  return (
    <AspectResolutionPicker
      envelope={binding.envelope}
      info={binding.info}
      onChange={binding.onChange}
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

function LowResStartRenderer({ label, tooltip, binding }) {
  const { value: lowResStart, onChange: setLowResStart, resolved: lowResStartResolved } = binding;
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
              max={Math.max(1, (lowResStartResolved?.executedSteps ?? 2) - 1)}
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
              max={Math.max(1, (lowResStartResolved?.executedSteps ?? 2) - 1)}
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
                Math.max(1, (lowResStartResolved?.executedSteps ?? 2) - 1),
              )}
            />
            <span>{`${lowResStartResolved?.effectiveK ?? 1} / ${lowResStartResolved?.executedSteps ?? 0}`}</span>
          </label>
          <label>
            Low-res scale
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
              `Resolved grid: ${lowResStartResolved?.dimensions?.lowWidth ?? 0}×${lowResStartResolved?.dimensions?.lowHeight ?? 0} → ${lowResStartResolved?.dimensions?.fullWidth ?? 0}×${lowResStartResolved?.dimensions?.fullHeight ?? 0} (K=${lowResStartResolved?.effectiveK ?? 1} / M=${lowResStartResolved?.executedSteps ?? 0})`}
          </span>
        </div>
      ) : null}
    </div>
  );
}

function NagRenderer({ label, binding }) {
  const { value: nag, onChange: setNag } = binding;
  return (
    <div role="group" aria-label={label} className="studio-settings-group">
      <label className="checkline span-full">
        <input
          type="checkbox"
          checked={nag.enabled}
          onChange={(event) => setNag((current) => ({ ...current, enabled: event.target.checked }))}
        />
        Normalized Attention Guidance (NAG)
      </label>
      {nag.enabled ? (
        <>
          <label className="prompt-field span-full">
            NAG negative prompt
            <textarea
              value={nag.negativePrompt}
              onChange={(event) => setNag((current) => ({ ...current, negativePrompt: event.target.value }))}
            />
          </label>
          {NAG_FIELDS.map(({ key, label: fieldLabel, min, max }) => (
            <label key={key}>
              {fieldLabel}
              <input
                type="number"
                min={min}
                max={max}
                step="any"
                value={nag[key]}
                onChange={(event) => setNag((current) => ({ ...current, [key]: event.target.value }))}
              />
            </label>
          ))}
        </>
      ) : null}
    </div>
  );
}

function PagRenderer({ binding }) {
  const { value: pag, onChange: setPag, capability: pagCapability, error: pagError } = binding;
  return (
    <div className="pag-controls span-full">
      <label>
        <span className="field-label">
          PAG scale
          <InfoTip label="About PAG scale">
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
  numberPair: createNumberPairRenderer(InfoTip),
  lowResStart: LowResStartRenderer,
  nag: NagRenderer,
  pag: PagRenderer,
  h3ImageSampler: H3ImageSamplerRenderer,
  mossOrdinary: MossOrdinaryRenderer,
  phaseEditor: createPhaseEditorRenderer(MultiPhaseEditor, InfoTip),
  poseEditor: createPoseEditorRenderer(SuspendedPoseLibraryPicker),
  layoutEditor: createLayoutEditorRenderer(SuspendedFlux3LayoutEditor),
  structuredPrompt: StructuredPromptRenderer,
  ideogramCaption: StructuredPromptRenderer,
  mossImageEdit: createMossImageEditRenderer(MossImageEditControls),
  promptBatch: createPromptBatchRenderer(BatchPromptPanel),
  irisRestore: createIrisRestoreRenderer(IrisRestoreControls),
  appearanceMenu: AppearanceMenuRenderer,
});
