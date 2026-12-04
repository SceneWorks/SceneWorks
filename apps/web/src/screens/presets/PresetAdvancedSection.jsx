import React from "react";

import { compactModeList } from "../../presetUtils.js";
import { SAMPLER_LABELS, SCHEDULER_LABELS } from "../../samplerOptions.js";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { PRESET_OPTION_REGISTRY } from "../../optionPanels/characterSchema.js";

export function PresetAdvancedSection({
  activeSegment,
  editable,
  form,
  samplerMenu,
  schedulerMenu,
  updateField,
}) {
  const items = [
    {
      id: "image.negativePrompt",
      skipPredicate: true,
      binding: {
        renderer: "text",
        className: "field prompt-field",
        labelNode: <span>Negative prompt</span>,
        disabled: !editable,
        placeholder: "oversaturated, hands, text, watermark",
        value: form.negativePrompt,
        onChange: (value) => updateField("negativePrompt", value),
      },
    },
    {
      id: "advanced.steps",
      skipPredicate: true,
      binding: {
        className: "field",
        labelNode: <span>Steps</span>,
        disabled: !editable,
        min: "1",
        max: "200",
        placeholder: "model default",
        value: form.steps,
        onChange: (value) => updateField("steps", value),
      },
    },
    {
      id: "advanced.guidanceScale",
      skipPredicate: true,
      binding: {
        className: "field",
        labelNode: <span>Guidance</span>,
        disabled: !editable,
        placeholder: "model default",
        step: "any",
        value: form.guidanceScale,
        onChange: (value) => updateField("guidanceScale", value),
      },
    },
    {
      id: "advanced.sampler",
      visible: Array.isArray(samplerMenu) && samplerMenu.length > 0,
      skipPredicate: true,
      binding: {
        className: "field",
        labelNode: <span>Sampler</span>,
        disabled: !editable,
        leadingOptions: <option value="">No default</option>,
        options: samplerMenu ?? [],
        optionLabels: SAMPLER_LABELS,
        value: form.sampler,
        onChange: (value) => updateField("sampler", value),
      },
    },
    {
      id: "advanced.scheduler",
      visible: Array.isArray(schedulerMenu) && schedulerMenu.length > 0,
      skipPredicate: true,
      binding: {
        className: "field",
        labelNode: <span>Scheduler</span>,
        disabled: !editable,
        leadingOptions: <option value="">No default</option>,
        options: schedulerMenu ?? [],
        optionLabels: SCHEDULER_LABELS,
        value: form.scheduler,
        onChange: (value) => updateField("scheduler", value),
      },
    },
    {
      id: "advanced.schedulerShift",
      skipPredicate: true,
      binding: {
        className: "field",
        labelNode: <span>Schedule shift</span>,
        disabled: !editable,
        min: "0",
        step: "any",
        placeholder: "model default",
        value: form.schedulerShift,
        onChange: (value) => updateField("schedulerShift", value),
      },
    },
    {
      id: "preset.order",
      skipPredicate: true,
      binding: {
        className: "field",
        labelNode: <span>Sort order</span>,
        disabled: !editable,
        placeholder: "0",
        value: form.order,
        onChange: (value) => updateField("order", value),
      },
    },
    {
      id: "preset.derivedModes",
      skipPredicate: true,
      binding: {
        className: "field",
        labelNode: <span>Derived modes</span>,
        disabled: true,
        inputProps: { readOnly: true },
        value: compactModeList(activeSegment.workflow),
      },
    },
  ];

  return (
    <GeneratedOptionPanel
      className="advanced-panel"
      items={items}
      registry={PRESET_OPTION_REGISTRY}
    />
  );
}
