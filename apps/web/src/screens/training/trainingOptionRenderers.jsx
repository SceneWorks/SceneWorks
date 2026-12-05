import React from "react";
import { createCustomRendererRegistry } from "../../optionPanels/customRenderers.js";

function NumberPairRenderer({ binding, invalidProps }) {
  const pair = Array.isArray(binding.value) ? binding.value : ["", ""];
  const entries = binding.entries ?? [
    { key: "0", label: `${binding.label ?? ""} 1`.trim(), step: binding.step ?? "any" },
    { key: "1", label: `${binding.label ?? ""} 2`.trim(), step: binding.step ?? "any" },
  ];
  return (
    <>
      {entries.map((entry, index) => (
        <label key={entry.key}>
          {entry.label}
          <input
            max={entry.max ?? binding.max}
            min={entry.min ?? binding.min}
            onChange={(event) => {
              const next = index === 0 ? [event.target.value, pair[1]] : [pair[0], event.target.value];
              binding.onChange?.(next);
            }}
            step={entry.step ?? binding.step ?? "any"}
            type="number"
            value={pair[index] ?? ""}
            {...invalidProps}
          />
        </label>
      ))}
    </>
  );
}

export const TRAINING_CUSTOM_RENDERERS = createCustomRendererRegistry({
  numberPair: NumberPairRenderer,
});
