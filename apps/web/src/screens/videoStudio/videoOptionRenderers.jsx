import React from "react";
import { createCustomRendererRegistry } from "../../optionPanels/customRenderers.js";
import { LossyAttentionControl } from "../../components/LossyAttentionControl.jsx";
import { StepCacheControl } from "../../components/StepCacheControl.jsx";
import { VedaControls } from "../../components/VedaControls.jsx";
import { StyleAxisRow } from "../../components/generationStudio.jsx";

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

function H3VedaRenderer({ binding }) {
  return (
    <div className="span-full video-veda-controls">
      <VedaControls
        onChange={binding.onChange}
        steps={binding.steps}
        value={binding.value}
      />
    </div>
  );
}

function AppearanceMenuRenderer({ binding }) {
  return (
    <div className="span-full video-settings-style-axis">
      <StyleAxisRow {...binding.styleAxisProps} />
    </div>
  );
}

export const VIDEO_CUSTOM_RENDERERS = createCustomRendererRegistry({
  appearanceMenu: AppearanceMenuRenderer,
  h3Veda: H3VedaRenderer,
  lossyAttention: LossyAttentionRenderer,
  stepCache: StepCacheRenderer,
});
