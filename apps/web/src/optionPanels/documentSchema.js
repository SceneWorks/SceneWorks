// Imports the document/interleave-domain slice generated from `crates/sceneworks-options` so
// the lazy Document Studio route only bundles `shared` + `interleave` options.
import { schemaVersion, customRenderers, shared, document as documentSpecs } from "./documentPanelSchema.json";
import { createOptionRegistry } from "./registry.js";

export const DOCUMENT_OPTION_REGISTRY = createOptionRegistry([shared, documentSpecs], {
  schemaVersion,
  customRenderers,
});
