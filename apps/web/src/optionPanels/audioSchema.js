// Imports the audio-domain slice generated from `crates/sceneworks-options` so the lazy
// Audio Studio / YuE2 Song Lab route only bundles `audio` + `yue2` options.
import { schemaVersion, customRenderers, audio } from "./audioPanelSchema.json";
import { createOptionRegistry } from "./registry.js";

export const AUDIO_OPTION_REGISTRY = createOptionRegistry([audio], {
  schemaVersion,
  customRenderers,
});
