import React from "react";
import { CharacterLookFields } from "../../components/StudioFields.jsx";
import { StudioLoraImportPanel } from "../../components/StudioLoraImportPanel.jsx";
import { LoraPickerSection } from "../../components/generationStudio.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { VIDEO_OPTION_REGISTRY } from "../../optionPanels/videoSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";

// Settings tab › Character & LoRAs: the character + look (formerly in Advanced) first, then the
// LoRA picker with its import panel (formerly in the settings bar).
export function VideoCharacterLoraSettings({
  setCharacterId,
  characterId,
  characters,
  setCharacterLookId,
  characterLookId,
  selectedModel,
  selectedLoras,
  selectedLoraIds,
  compatibleLoras,
  lockedAdapters,
  userSelectedLoraCount,
  toggleLora,
  effectiveLoraWeight,
  setLoraWeight,
  loraEmptyMessage,
  createLoraDownloadJob,
  activeProject,
  createLoraImportJob,
  models,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    model: selectedModel ?? { type: "video" },
  });

  const importPanel = (
    <StudioLoraImportPanel activeProject={activeProject} createLoraImportJob={createLoraImportJob} models={models} />
  );
  const items = [
    {
      key: "character-look",
      render: () => (
        <CharacterLookFields
          characters={characters}
          characterId={characterId}
          lookId={characterLookId}
          onCharacterChange={setCharacterId}
          onLookChange={setCharacterLookId}
        />
      ),
    },
    {
      key: "character-reference-strip",
      visible: Boolean(characterId),
      render: () => (
        <div className="guidance-strip span-2">
          <strong>Character reference</strong>
          <span>
            Character and look are saved with the recipe; LTX image conditioning uses IC-LoRA when the selected preset includes one.
          </span>
        </div>
      ),
    },
    {
      key: "lora-picker",
      render: () => (
        <div className="span-full video-settings-lora-picker">
          {lockedAdapters ? (
            <section className="lora-picker" aria-label="Source take LoRAs">
              <p className="field-hint">Linked continuation uses the source take’s LoRAs in their recorded order and at their recorded weights.</p>
              {lockedAdapters.issue ? <p role="status">{lockedAdapters.issue}</p> : null}
              {lockedAdapters.stack?.length ? <ol>
                {lockedAdapters.stack.map(({ id, name, weight }, index) => (
                  <li key={`${id}:${index}`}>{name ?? id} · weight {weight}</li>
                ))}
              </ol> : lockedAdapters.stack ? <p className="field-hint">The source take used no LoRAs.</p> : null}
              {lockedAdapters.retry ? <button className="secondary-action" type="button" onClick={lockedAdapters.retry}>
                Reload saved adapters
              </button> : null}
              {lockedAdapters.missing.length ? importPanel : null}
            </section>
          ) : <LoraPickerSection
            selectedModel={selectedModel}
            selectedLoras={selectedLoras}
            selectedLoraIds={selectedLoraIds}
            compatibleLoras={compatibleLoras}
            userSelectedLoraCount={userSelectedLoraCount}
            toggleLora={toggleLora}
            effectiveLoraWeight={effectiveLoraWeight}
            setLoraWeight={setLoraWeight}
            loraEmptyMessage={loraEmptyMessage}
            onUpdateLora={createLoraDownloadJob}
            importPanel={importPanel}
          />}
        </div>
      ),
    },
  ];

  return (
    <GeneratedOptionPanel
      className="studio-grid video-settings-loras"
      context={optionContext}
      items={items}
      registry={VIDEO_OPTION_REGISTRY}
      validationSummary={validationSummary}
    />
  );
}
