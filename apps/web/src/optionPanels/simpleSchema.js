// Domain registries for the lazy Simple UI shell (`SimpleImageStudio`, `SimpleVideoStudio`,
// `SimpleAudioStudio`). `SimpleImageStudio` shares `IMAGE_OPTION_REGISTRY` without pulling
// video/audio/training schemas into the `ImageStudio` route chunk.
import { schemaVersion, customRenderers, shared, video, audio } from "./optionPanelSchema.json";
import { IMAGE_OPTION_REGISTRY } from "./imageSchema.js";
import { createOptionRegistry } from "./registry.js";

export const SIMPLE_IMAGE_OPTION_REGISTRY = IMAGE_OPTION_REGISTRY;

export const SIMPLE_VIDEO_OPTION_REGISTRY = createOptionRegistry([shared, video], {
  schemaVersion,
  customRenderers,
});

export const SIMPLE_AUDIO_OPTION_REGISTRY = createOptionRegistry([audio], {
  schemaVersion,
  customRenderers,
});
