// Imports the video-domain slice generated from `crates/sceneworks-options` so the lazy
// Video Studio route only bundles `shared` + `video` options (never image/audio/training).
import { schemaVersion, customRenderers, shared, video } from "./videoPanelSchema.json";
import { createOptionRegistry } from "./registry.js";

export const VIDEO_OPTION_REGISTRY = createOptionRegistry([shared, video], {
  schemaVersion,
  customRenderers,
});
