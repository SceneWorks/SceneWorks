// Domain registries for Character Studio (`CharacterStudio`, `characterPanels`,
// `CharacterAdvancedOptions`) and Preset Manager (`PresetAdvancedSection`).
// Reuses `IMAGE_OPTION_REGISTRY` from `imageSchema.js` so `imagePanelSchema.json`
// has a single importer and neither route pulls the 341 KB full schema.
import { IMAGE_OPTION_REGISTRY } from "./imageSchema.js";
import { createOptionRegistry } from "./registry.js";

const CHARACTER_IDENTITY_SPECS = [
  { id: "character.builder", shape: "object", appliesWhen: "always", ui: { label: "Character identity", renderer: "characterBuilder" } },
  { id: "character.name", shape: "text", appliesWhen: "always", ui: { label: "Name", renderer: "text" } },
  { id: "character.type", shape: "oneOf", appliesWhen: "always", ui: { label: "Type", renderer: "select" } },
  { id: "character.description", shape: "text", appliesWhen: "always", ui: { label: "Notes", renderer: "textarea" } },
  { id: "characterTest.prompt", shape: "text", default: "required", appliesWhen: { modality: "image" }, ui: { label: "Prompt", renderer: "textarea" } },
  { id: "characterTest.lookId", shape: "text", appliesWhen: { modality: "image" }, ui: { label: "Look", renderer: "select" } },
  { id: "characterTest.model", shape: "text", default: { literal: '"z_image_turbo"' }, appliesWhen: { modality: "image" }, ui: { label: "Model", renderer: "select" } },
  { id: "characterTest.count", shape: "integer", default: { literal: "4" }, appliesWhen: { modality: "image" }, ui: { label: "Count", renderer: "number", min: 1, max: 8 } },
  { id: "characterTest.width", shape: "integer", default: { literal: "1024" }, appliesWhen: { modality: "image" }, ui: { label: "Width", renderer: "number" } },
  { id: "characterTest.height", shape: "integer", default: { literal: "1024" }, appliesWhen: { modality: "image" }, ui: { label: "Height", renderer: "number" } },
  { id: "characterTest.resolution", shape: "oneOf", default: { literal: '"1024x1024"' }, appliesWhen: { modality: "image" }, ui: { label: "Resolution", renderer: "select" } },
  { id: "characterTest.requestedGpu", shape: "text", default: { literal: '"auto"' }, appliesWhen: { modality: "image" }, intent: "machineBudget", ui: { label: "GPU", renderer: "text" } },
];

const PRESET_EXTRA_SPECS = [
  { id: "preset.order", shape: "integer", appliesWhen: "always", ui: { label: "Sort order", renderer: "number", placeholder: "0" } },
  { id: "preset.derivedModes", shape: "text", appliesWhen: "always", ui: { label: "Derived modes", renderer: "text" } },
];

export const CHARACTER_OPTION_REGISTRY = /*#__PURE__*/ createOptionRegistry(
  [CHARACTER_IDENTITY_SPECS, IMAGE_OPTION_REGISTRY.all()],
  { schemaVersion: IMAGE_OPTION_REGISTRY.schemaVersion, customRenderers: IMAGE_OPTION_REGISTRY.customRenderers },
);

export const PRESET_OPTION_REGISTRY = /*#__PURE__*/ createOptionRegistry(
  [PRESET_EXTRA_SPECS, IMAGE_OPTION_REGISTRY.all()],
  { schemaVersion: IMAGE_OPTION_REGISTRY.schemaVersion, customRenderers: IMAGE_OPTION_REGISTRY.customRenderers },
);
