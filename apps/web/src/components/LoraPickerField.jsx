import React from "react";
import { LoraPickerSection } from "./LoraPickerSection.jsx";
import { serializeLora } from "../presetUtils.js";
import { loraSelectionAtLimit, useLoraSelectionState } from "../hooks/useLoraSelectionState.js";

// Character Angle Set and Pose Library retain their full ten-adapter cap; no
// implicit acceleration adapter needs a reserved slot in these jobs.
export function useLoraSelection(loras, model) {
  const [selectedLoraIds, setSelectedLoraIds] = React.useState([]);
  const [loraWeights, setLoraWeights] = React.useState({});
  const {
    compatibleLoras, selectedLoras, userSelectedLoraCount, toggleLora,
    effectiveLoraWeight: weightFor, setLoraWeight: setWeight,
  } = useLoraSelectionState({ loras, model, selectedLoraIds, setSelectedLoraIds, loraWeights, setLoraWeights });
  const serializedLoras = React.useMemo(() => selectedLoras.map((lora) =>
    serializeLora(lora, { weight: weightFor(lora) })), [selectedLoras, weightFor]);
  return { model, compatibleLoras, selectedLoras, userSelectedLoraCount, selectedLoraIds, toggleLora, weightFor, setWeight, serializedLoras };
}

// Adapt Character/editor selection state to the same picker Image Studio uses.
export function LoraPickerField({ selection, label = "Style LoRAs (optional)", onUpdateLora }) {
  const { model, compatibleLoras, selectedLoras, userSelectedLoraCount, selectedLoraIds, toggleLora, weightFor, setWeight } = selection;
  return (
    <div className="character-lora-picker">
      <LoraPickerSection
        label={label}
        selectedModel={model}
        selectedLoras={selectedLoras}
        selectedLoraIds={selectedLoraIds}
        compatibleLoras={compatibleLoras}
        userSelectedLoraCount={userSelectedLoraCount}
        isLoraDisabled={(lora) => loraSelectionAtLimit(lora, selectedLoraIds.length, userSelectedLoraCount, false)}
        toggleLora={toggleLora}
        effectiveLoraWeight={weightFor}
        setLoraWeight={setWeight}
        loraEmptyMessage={model ? `No installed LoRAs match ${model.name ?? model.id}.` : "No model selected"}
        onUpdateLora={onUpdateLora}
      />
    </div>
  );
}
