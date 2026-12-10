// Domain registries for Character Studio (`CharacterStudio`, `characterPanels`,
// `CharacterAdvancedOptions`) and Preset Manager (`PresetAdvancedSection`).
// Consumes native `characterTest.*` specs from the generated `characterPanelSchema.json`
// slice and reuses `IMAGE_OPTION_REGISTRY` from `imageSchema.js` so `imagePanelSchema.json`
// has a single importer and neither route pulls the 341 KB full schema.
import { character as CHARACTER_NATIVE_SPECS } from "./characterPanelSchema.json";
import { IMAGE_OPTION_REGISTRY } from "./imageSchema.js";
import { createOptionRegistry } from "./registry.js";
import { CHARACTER_UI_ONLY_SPECS } from "./characterUiSpecs.js";

export { CHARACTER_UI_ONLY_SPECS };

export const PRESET_EXTRA_SPECS = [
  { id: "preset.order", shape: "integer", appliesWhen: "always", ui: { label: "Sort order", renderer: "number", placeholder: "0" } },
  { id: "preset.derivedModes", shape: "text", appliesWhen: "always", ui: { label: "Derived modes", renderer: "text" } },
];

export const CHARACTER_OPTION_REGISTRY = /*#__PURE__*/ createOptionRegistry(
  [CHARACTER_NATIVE_SPECS, CHARACTER_UI_ONLY_SPECS, IMAGE_OPTION_REGISTRY.all()],
  { schemaVersion: IMAGE_OPTION_REGISTRY.schemaVersion, customRenderers: IMAGE_OPTION_REGISTRY.customRenderers },
);

export const PRESET_OPTION_REGISTRY = /*#__PURE__*/ createOptionRegistry(
  [PRESET_EXTRA_SPECS, IMAGE_OPTION_REGISTRY.all()],
  { schemaVersion: IMAGE_OPTION_REGISTRY.schemaVersion, customRenderers: IMAGE_OPTION_REGISTRY.customRenderers },
);
