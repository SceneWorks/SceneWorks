// Imports the training-domain slice generated from `crates/sceneworks-options` so the lazy
// Training Studio route only bundles `training` options.
import { schemaVersion, customRenderers, training } from "./trainingPanelSchema.json";
import { createOptionRegistry } from "./registry.js";

export const TRAINING_OPTION_REGISTRY = createOptionRegistry([training], {
  schemaVersion,
  customRenderers,
});
