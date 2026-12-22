// Explicit enumerated registry for structured custom renderers (OPT-5 / IMPLEMENTATION_PLAN §4.2).
// Studios pass concrete components for the custom shapes they render so heavy domain editors
// stay inside their own lazy route chunks.

export const CORE_CUSTOM_RENDERERS = Object.freeze([
  "phaseEditor",
  "poseEditor",
  "layoutEditor",
  "structuredPrompt",
  "h3Veda",
  "mossImage",
  "mossImageEdit",
  "mossImageAdvanced",
  "mossOrdinary",
  "mossPromptEnhancer",
  "mossTensor",
  "promptBatch",
  "sampleIndex",
  "numberPair",
  "yue2Lab",
  "ideogramCaption",
  "characterBuilder",
]);

export const COMPOSITE_CUSTOM_RENDERERS = Object.freeze([
  "appearanceMenu",
  "aspectResolution",
  "chainedDenoisePasses",
  "h3ImageSampler",
  "irisRestore",
  "lossyAttention",
  "lowResStart",
  "nag",
  "pag",
  "stepCache",
]);

export const ENUMERATED_CUSTOM_RENDERERS = Object.freeze(
  new Set([...CORE_CUSTOM_RENDERERS, ...COMPOSITE_CUSTOM_RENDERERS]),
);

export const PRIMITIVE_RENDERERS = Object.freeze(
  new Set(["checkbox", "toggle", "number", "range", "select", "radioGroup", "text", "textarea", "list", "chips", "sheetSelect"]),
);

export function isEnumeratedCustomRenderer(name) {
  return ENUMERATED_CUSTOM_RENDERERS.has(name);
}

export function createCustomRendererRegistry(entries = {}) {
  const registry = Object.create(null);
  for (const [name, component] of Object.entries(entries)) {
    if (!ENUMERATED_CUSTOM_RENDERERS.has(name)) {
      throw new Error(`Unregistered custom renderer "${name}" is not in the enumerated OPT-5 allowlist`);
    }
    registry[name] = component;
  }
  return Object.freeze(registry);
}

export function resolveCustomRenderer(name, registry) {
  if (!name || !registry) return null;
  if (!ENUMERATED_CUSTOM_RENDERERS.has(name)) return null;
  return registry[name] ?? null;
}
