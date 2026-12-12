// Shared enumerated custom renderer adapter factories for OPT-5 structured shapes.
// Pure factory functions accept each route's concrete editor component so heavy editors
// stay strictly inside the lazy chunks that render them — protecting the 200 KB brotli budget.
import React from "react";
import { createCustomRendererRegistry } from "./customRenderers.js";

export const createPhaseEditorRenderer = (MultiPhaseEditor, InfoTip) =>
  function PhaseEditorRenderer({ label, binding }) {
    return (
      <div className="multiphase-section span-full">
        <span className="studio-field-label">
          {label} <span className="badge">Experimental</span>
          {InfoTip ? <InfoTip help="image-model-settings#multi-phase-denoise" label={`About ${label}`}>Split the Raw denoise into phases.</InfoTip> : null}
        </span>
        <MultiPhaseEditor {...binding} />
      </div>
    );
  };

export const createPoseEditorRenderer = (PoseLibraryPicker) =>
  function PoseEditorRenderer({ binding }) {
    return <PoseLibraryPicker {...binding} selectedIds={binding.selectedIds ?? binding.value ?? []} />;
  };

export const createLayoutEditorRenderer = (Flux3LayoutEditor) =>
  function LayoutEditorRenderer({ binding: { className, ...props }, disabled }) {
    const el = <Flux3LayoutEditor {...props} disabled={disabled} />;
    return className ? <div className={className}>{el}</div> : el;
  };

export const createStructuredPromptRenderer = (StructuredPromptBuilder) =>
  function StructuredPromptRenderer({ binding: { className, builderProps } }) {
    const el = <StructuredPromptBuilder {...builderProps} />;
    return className ? <div className={className}>{el}</div> : el;
  };

export const createMossImageEditRenderer = (MossImageEditControls) =>
  function MossImageEditRenderer({ binding: { className, mossAdvanced, advanced, options, value, ...rest } }) {
    const el = <MossImageEditControls {...rest} advanced={mossAdvanced ?? advanced} options={options ?? value} />;
    return className ? <div className={className}>{el}</div> : el;
  };

export const createMossTensorRenderer = (MossTensorControls) =>
  function MossTensorRenderer({ binding }) {
    return <MossTensorControls {...binding} />;
  };

export const createPromptBatchRenderer = (BatchPromptPanel) =>
  function PromptBatchRenderer({ binding }) {
    return <BatchPromptPanel {...binding.batchProps} />;
  };

export const createSampleIndexRenderer = () =>
  function SampleIndexRenderer({ binding }) {
    return (
      <p className={binding.className ?? "workflow-drop-note"}>
        Replay retains the original conditioning batch and count ({Number(binding.batchCount) || 1}) with exact tensor row order. The original output ordinal is {Number(binding.value ?? 0) + 1}.
      </p>
    );
  };

export const createNumberPairRenderer = (InfoTip) =>
  function NumberPairRenderer({ label, disabled, binding, invalidProps }) {
    return (
      <label>
        <span className="field-label">
          {label}
          {binding.error || !InfoTip ? null : (
            <InfoTip label={`About ${label}`}>
              {disabled ? "Needs guidance above 1." : "start, end: guidance runs only between (1 = noise)."}
            </InfoTip>
          )}
        </span>
        <input
          disabled={disabled}
          onChange={(event) => binding.onChange(event.target.value)}
          placeholder={binding.placeholder ?? "0, 1"}
          value={binding.value}
          {...invalidProps}
        />
        {binding.error && !disabled ? <span className="field-hint" role="alert">{binding.error}</span> : null}
      </label>
    );
  };

export const createIrisRestoreRenderer = (IrisRestoreControls) =>
  function IrisRestoreRenderer({ binding: { wrapperClassName, idPrefix = "studio-iris", ...props }, disabled }) {
    const el = <IrisRestoreControls {...props} disabled={disabled} idPrefix={idPrefix} />;
    return wrapperClassName === null ? el : <div className={wrapperClassName ?? "span-full image-finish-restore"}>{el}</div>;
  };

export const createCharacterBuilderRenderer = (CharacterBuilder) =>
  function CharacterBuilderRenderer({ binding }) {
    return <CharacterBuilder {...binding.builderProps} />;
  };

export const createStructuredRendererRegistry = createCustomRendererRegistry;
