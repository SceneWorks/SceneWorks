import { describe, expect, it } from "vitest";
import { buildImageJobRequest } from "./imageJobRequest.js";
import { mossDefaults } from "./mossImage.js";
import { mossEnhancerFromRecipe, mossEnhancerWire, mossReplayAdvanced } from "./mossPromptEnhancer.js";
import { promptEnhancementAvailable } from "./promptEnhancement.js";
import { imageRecipeRequest } from "./regenerateImage.js";
import { recipeToStudioPatch } from "./screens/imageStudio/recipeToStudioPatch.js";

const sft = { id: "moss_image_sft", family: "moss_image", type: "image", ui: { promptEnhance: true } };
const state = (more = {}) => ({ model: "moss_image_sft", selectedModel: sft, mode: "text_to_image", promptToSend: "a red fox", resolution: "1024x1024", width: 1024, height: 1024, count: 1, seed: "42", posePayload: [], referenceAssetIds: [], loras: [], sampler: "default", scheduler: "default", stepsOverride: 28, guidanceOverride: 4, guidanceMethod: "cfg", negativePrompt: "", flashAttn: true, mossImage: mossDefaults(), ...more });
const caption = "A photograph of a red fox standing in fresh snow at dawn, soft golden light from the left.";
const fact = { outcome: "enhanced", originalPrompt: "a red fox", effectivePrompt: caption, fallbackReason: null, mode: "moss_caption" };

describe("MOSS prompt enhancer availability", () => {
  it("is offered on Candle text-to-image only, and only when the catalog declares it", () => {
    expect(promptEnhancementAvailable({ model: sft, backend: "candle", mode: "text_to_image" })).toBe(true);
    for (const mode of ["edit_image", "image_to_image"]) expect(promptEnhancementAvailable({ model: sft, backend: "candle", mode })).toBe(false);
    expect(promptEnhancementAvailable({ model: sft, backend: "mlx", mode: "text_to_image" })).toBe(false);
    expect(promptEnhancementAvailable({ model: { ...sft, ui: {} }, backend: "candle", mode: "text_to_image" })).toBe(false);
  });
});

describe("MOSS prompt enhancer on an imported fine-tune", () => {
  const serenity = { id: "serenity", family: "moss-image", policyModel: "moss_image_base", type: "image", ui: { promptEnhance: true } };

  it("offers the toggle wherever its base does", () => {
    expect(promptEnhancementAvailable({ model: serenity, backend: "candle", mode: "text_to_image" })).toBe(true);
    expect(promptEnhancementAvailable({ model: serenity, backend: "candle", mode: "edit_image" })).toBe(false);
    expect(promptEnhancementAvailable({ model: serenity, backend: "mlx", mode: "text_to_image" })).toBe(false);
  });

  it("sends the knobs under its own id and replays the recorded caption", () => {
    const request = buildImageJobRequest(state({ model: "serenity", selectedModel: serenity, promptEnhance: true, enhancePrompt: true, mossImage: { ...mossDefaults(), prompt_enhancer: { top_k: 10, max_tokens: 32768 } } }));
    expect(request.model).toBe("serenity");
    expect(request.advanced).toMatchObject({ enhancePrompt: true, enhanceMaxTokens: 32768, mossImage: { prompt_enhancer: { top_k: 10 } } });
    const asset = { id: "img", projectId: "p", type: "image", recipe: { model: "serenity", mode: "text_to_image", prompt: "a red fox", normalizedSettings: { count: 1 }, rawAdapterSettings: { enhancePrompt: true, mossImage: { acceleration: "off" }, promptEnhancement: fact } } };
    expect(imageRecipeRequest(asset, [serenity]).advanced.mossImage.prompt_enhancer).toEqual({ captions: [caption] });
  });
});

describe("MOSS prompt enhancer request", () => {
  it("sends nothing while off, even with knobs set", () => {
    const advanced = buildImageJobRequest(state({ promptEnhance: true, enhancePrompt: false, mossImage: { ...mossDefaults(), prompt_enhancer: { top_k: 10, temperature: 1.2 } } })).advanced;
    expect(advanced).not.toHaveProperty("enhancePrompt");
    expect(advanced).not.toHaveProperty("enhanceTemperature");
    expect(advanced.mossImage).not.toHaveProperty("prompt_enhancer");
  });

  it("sends every edited knob, with temperature and token budget on the shared fields", () => {
    const advanced = buildImageJobRequest(state({ promptEnhance: true, enhancePrompt: true, mossImage: { ...mossDefaults(), prompt_enhancer: { system_prompt: "", sampling: false, top_k: 10, top_p: 0.5, min_p: 0, repetition_penalty: 1.1, presence_penalty: 0.2, seed: 7, thinking: true, temperature: 1.2, max_tokens: 900 } } })).advanced;
    expect(advanced).toMatchObject({ enhancePrompt: true, enhanceTemperature: 1.2, enhanceMaxTokens: 900 });
    expect(advanced.mossImage.prompt_enhancer).toEqual({ system_prompt: "", sampling: false, top_k: 10, top_p: 0.5, min_p: 0, repetition_penalty: 1.1, presence_penalty: 0.2, seed: 7, thinking: true });
  });

  it("omits the knob object when every knob is the engine default", () => {
    const advanced = buildImageJobRequest(state({ promptEnhance: true, enhancePrompt: true })).advanced;
    expect(advanced.enhancePrompt).toBe(true);
    expect(advanced.mossImage).not.toHaveProperty("prompt_enhancer");
  });

  it("replays a recorded caption only for the prompt it was written for", () => {
    const recorded = { captions: [caption], recorded_prompt: "a red fox" };
    const same = buildImageJobRequest(state({ promptEnhance: true, enhancePrompt: true, mossImage: { ...mossDefaults(), prompt_enhancer: recorded } })).advanced;
    expect(same.mossImage.prompt_enhancer).toEqual({ captions: [caption] });
    const edited = buildImageJobRequest(state({ promptToSend: "a grey wolf", promptEnhance: true, enhancePrompt: true, mossImage: { ...mossDefaults(), prompt_enhancer: recorded } })).advanced;
    expect(edited.mossImage).not.toHaveProperty("prompt_enhancer");
    expect(mossEnhancerWire(recorded, { prompt: "a red fox", prompts: ["a", "b"] }).promptEnhancer).toEqual({});
  });
});

describe("MOSS prompt enhancer replay", () => {
  const raw = { enhancePrompt: true, enhanceTemperature: 0.9, mossImage: { acceleration: "off", prompt_enhancer: { top_k: 32, captions: ["stale"] } }, promptEnhancement: fact };

  it("restores the sent knobs and this image's caption into the Studio", () => {
    expect(mossEnhancerFromRecipe(raw)).toEqual({ top_k: 32, temperature: 0.9, captions: [caption], recorded_prompt: "a red fox" });
    expect(mossEnhancerFromRecipe({ ...raw, promptEnhancement: { ...fact, outcome: "fallback", effectivePrompt: "a red fox" } })).toEqual({ top_k: 32, temperature: 0.9 });
    expect(mossEnhancerFromRecipe({ ...raw, enhancePrompt: false })).toBeUndefined();
  });

  it("Use this recipe reopens the caption bound to its prompt", () => {
    const { values } = recipeToStudioPatch({ view: "Image", recipe: { model: "moss_image_sft", mode: "text_to_image", prompt: "a red fox", rawAdapterSettings: raw, normalizedSettings: {} } }, { model: "moss_image_sft", models: [sft], advancedDefaultsModel: "moss_image_sft", mossEditActive: false, recipeMode: (recipe) => recipe.mode ?? "text_to_image", ipAdapterScale: 0.7, controlnetScale: 0.8, trueCfgScale: 4, img2imgStrength: 0.5, textStyleGain: 1, controlScale: 1 });
    expect(values.enhancePrompt).toBe(true);
    expect(values.mossImage.prompt_enhancer).toMatchObject({ captions: [caption], recorded_prompt: "a red fox", top_k: 32 });
  });

  it("regenerate encodes the recorded caption instead of writing a new one", () => {
    const asset = { id: "img", projectId: "p", type: "image", recipe: { model: "moss_image_sft", mode: "text_to_image", prompt: "a red fox", normalizedSettings: { count: 1 }, rawAdapterSettings: raw } };
    const request = imageRecipeRequest(asset, [sft]);
    expect(request.advanced.mossImage.prompt_enhancer).toEqual({ top_k: 32, captions: [caption] });
    expect(request.advanced).not.toHaveProperty("promptEnhancement");
    expect(mossReplayAdvanced(raw, { ...fact, outcome: "fallback" })).toBe(raw);
    expect(mossReplayAdvanced(raw, fact, { prompts: ["a", "b"] })).toBe(raw);
  });
});
