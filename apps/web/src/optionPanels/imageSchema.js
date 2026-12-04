// Imports the image-domain slice generated from `crates/sceneworks-options` so the lazy
// Image Studio route only bundles `shared` + `image` options (never video/audio/training).
import { schemaVersion, customRenderers, shared, image } from "./imagePanelSchema.json";
import { createOptionRegistry } from "./registry.js";

export const IMAGE_OPTION_REGISTRY = createOptionRegistry([shared, image], {
  schemaVersion,
  customRenderers,
});
