// MOSS-Image's in-job prompt enhancer (inference `MossPromptEnhancer`). The Studio keeps its knobs
// in `mossImage.prompt_enhancer`, together with two UI-only keys: `temperature` / `max_tokens`
// (sent as the shared `advanced.enhanceTemperature` / `enhanceMaxTokens`) and `recorded_prompt`
// (the prompt a replayed caption belongs to). The engine refuses unknown keys, so the wire form
// strips both.

// ComfyUI's MOSS template defaults, the engine's own defaults.
export const MOSS_ENHANCER_DEFAULTS = Object.freeze({
  sampling: true,
  thinking: false,
  temperature: 0.7,
  max_tokens: 4096,
  top_k: 64,
  top_p: 0.95,
  min_p: 0.05,
  repetition_penalty: 1,
  presence_penalty: 0,
});

const UI_KEYS = ["temperature", "max_tokens", "recorded_prompt"];

// Split the Studio state into the request's advanced fields. `prompt` / `prompts` are the final
// texts the request sends: a recorded caption is replayed only for the single prompt it was
// written for, so an edited prompt gets a fresh caption.
export function mossEnhancerWire(state = {}, { prompt = "", prompts = [] } = {}) {
  const wire = { ...state };
  for (const key of UI_KEYS) delete wire[key];
  const replay = Array.isArray(state.captions) && state.captions.length > 0 &&
    prompts.length <= 1 && state.recorded_prompt === (prompts[0] ?? prompt);
  if (!replay) delete wire.captions;
  return {
    promptEnhancer: wire,
    ...(Number.isFinite(state.temperature) ? { enhanceTemperature: state.temperature } : {}),
    ...(Number.isInteger(state.max_tokens) ? { enhanceMaxTokens: state.max_tokens } : {}),
  };
}

// The Studio state that replays a finished image's caption: its sent knobs, the shared
// temperature/token fields, and the caption tied to the prompt it was written for.
export function mossEnhancerFromRecipe(raw = {}) {
  if (raw.enhancePrompt !== true) return undefined;
  const fact = raw.promptEnhancement;
  const sent = raw.mossImage?.prompt_enhancer ?? {};
  const { captions: _captions, ...knobs } = sent;
  return {
    ...knobs,
    ...(Number.isFinite(raw.enhanceTemperature) ? { temperature: raw.enhanceTemperature } : {}),
    ...(Number.isInteger(raw.enhanceMaxTokens) ? { max_tokens: raw.enhanceMaxTokens } : {}),
    ...(fact?.outcome === "enhanced" && typeof fact.effectivePrompt === "string" && fact.effectivePrompt && typeof fact.originalPrompt === "string"
      ? { captions: [fact.effectivePrompt], recorded_prompt: fact.originalPrompt }
      : {}),
  };
}

// The `mossImage` options that replay a finished enhanced MOSS image: they encode the caption it
// recorded instead of writing a new one. Null when there is no caption to replay, including for a
// multi-prompt request, whose other captions a single image does not record.
export function mossReplayOptions(settings = {}, fact, { prompts = [] } = {}) {
  if (settings.enhancePrompt !== true || prompts.length > 1) return null;
  if (fact?.outcome !== "enhanced" || typeof fact.effectivePrompt !== "string" || !fact.effectivePrompt) return null;
  const { mossImage = {} } = settings;
  return { ...mossImage, prompt_enhancer: { ...mossImage.prompt_enhancer, captions: [fact.effectivePrompt] } };
}
