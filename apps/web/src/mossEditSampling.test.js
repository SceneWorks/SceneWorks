import { describe, expect, it } from "vitest";
import { buildImageJobRequest } from "./imageJobRequest.js";
import { buildEditJobBody } from "./imageJobs.js";
import { mossEditDefaults } from "./mossImage.js";
import { mossEditGeneration, mossEditorDefaults, resolveMossEditSampling, withMossEditGeneration } from "./mossEditSampling.js";
import { recipeToStudioPatch } from "./screens/imageStudio/recipeToStudioPatch.js";

const packages = Object.fromEntries(["turbo8_bf16", "turbo8_fp32", "dmd2_bf16", "turbo4_bf16", "turbo4_fp32"].map((id) => [`moss_${id}`, {}]));
const sft = {
  id: "moss_image_sft", family: "moss_image", type: "image", conditionalPurposes: packages,
  capabilities: ["text_to_image", "edit_image"],
  pag: { numBlocks: 42, blockDomain: "layers", defaultLayers: [20], defaultStart: 0, defaultStop: 1, maxScale: 15, recommendedScale: 2.5 },
  nag: { cfgOffGuidance: 1, defaultGuidance: 3 },
};
// An imported fine-tune keeps its own id and declares no full-precision or 4-step package.
const imported = { ...sft, id: "serenity", policyModel: "moss_image_base", conditionalPurposes: { moss_turbo8_bf16: {}, moss_dmd2_bf16: {} } };
const body = (model, changes = {}) => {
  const settings = { ...mossEditorDefaults(), ...changes };
  const { pag, nag } = resolveMossEditSampling(model, settings);
  return buildEditJobBody({
    project: { id: "p", name: "P" }, requestedGpu: "auto", model: model.id, modelEntry: model, prompt: "make it blue", seed: "7",
    referenceAssetIds: ["image"], mossImageEdit: mossEditDefaults(), mossEditSettings: { ...settings, pagBlock: pag, nagBlock: nag },
  });
};
const issue = (model, changes) => resolveMossEditSampling(model, { ...mossEditorDefaults(), ...changes }).error;

describe("Image Editor MOSS edit settings", () => {
  it.each([["built-in", sft], ["imported", imported]])("sends an untouched %s edit as it was before the controls", (_name, model) => {
    expect(body(model).advanced).toEqual({
      resolution: undefined,
      mossImage: { acceleration: "off", max_sequence_length: 4096, training_shift: 1, uncond_skip_layers: [] },
      mossImageEdit: { reference_max_edge: 512, use_kv_cache: true },
      mossImageAdvanced: { output: "images" },
      steps: 30, guidanceScale: 4, schedulerShift: 5,
    });
    expect(issue(model, {})).toBe("");
  });

  it("sends the skip window only with skipped layers", () => {
    expect(body(sft, { uncond_skip_start: 0.1, uncond_skip_stop: 0.9 }).advanced.mossImage).not.toHaveProperty("uncond_skip_start");
    expect(body(sft, { uncond_skip_layers: [22] }).advanced.mossImage).toMatchObject({ uncond_skip_layers: [22], uncond_skip_start: 0, uncond_skip_stop: 0.5 });
  });

  it("sends an accelerated edit's own steps, CFG and shift and keeps the ordinary ones", () => {
    let settings = { ...mossEditorDefaults(), acceleration: "turbo8_bf16" };
    expect(mossEditGeneration(settings)).toMatchObject({ steps: 8, guidanceScale: "", schedulerShift: "" });
    expect(body(sft, settings).advanced).not.toHaveProperty("guidanceScale");
    settings = withMossEditGeneration(settings, { ...mossEditGeneration(settings), steps: 12, guidanceScale: 2, schedulerShift: 3 });
    expect(body(sft, settings).advanced).toMatchObject({ steps: 12, guidanceScale: 2, schedulerShift: 3, mossImage: { acceleration: "turbo8_bf16" } });
    expect(mossEditGeneration({ ...settings, acceleration: "off" })).toMatchObject({ steps: 30, guidanceScale: 4, schedulerShift: 5 });
  });

  it("runs NAG only with CFG off, as Image Studio does", () => {
    const nag = { ...mossEditorDefaults().nag, enabled: true, negativePrompt: "blur" };
    expect(issue(sft, { nag })).toMatch(/requires CFG off/);
    // A cleared Guidance box sends the edit's own 4.
    expect(issue(sft, { nag, guidanceScale: "" })).toMatch(/requires CFG off/);
    // Blank accelerated Guidance is CFG 1.
    expect(issue(sft, { nag, acceleration: "turbo8_bf16" })).toBe("");
    expect(body(sft, { nag, guidanceScale: 1 }).advanced.nag).toEqual({ negativePrompt: "blur", phi: 4, tau: 2.5, alpha: 0.25 });
  });

  it("names what cannot run instead of changing it", () => {
    expect(issue(imported, { acceleration: "turbo4_bf16" })).toBe("This model has no 4-step package. Choose another acceleration or Off.");
    expect(issue(sft, { uncond_skip_layers: "[22" })).toMatch(/Unconditional skip layers must be a list/);
    expect(issue(sft, { slg: { layers: "[2", scale: 1, start: 0, stop: 1 } })).toMatch(/SLG layers must be a list/);
    expect(issue(sft, { pag: { ...mossEditorDefaults().pag, scale: "99" } })).toMatch(/PAG scale/);
    expect(issue(sft, { acceleration: "dmd2_bf16", mossDmdSteps: 0 })).toMatch(/steps/);
  });

  const slg = { layers: [20, 21], scale: 1.5, start: 0.1, stop: 0.8 };
  const pag = { scale: "2.5", layers: "20, 21", start: "0.1", stop: "0.9", adaptiveScale: "" };
  it.each([
    ["ordinary sampling", sft, { sampler: "er_sde", scheduler: "beta", steps: 41, guidanceScale: 3.5, schedulerShift: 6, training_shift: 2, uncond_skip_layers: [22], uncond_skip_start: 0.2, uncond_skip_stop: 0.6, slg, pag, negativePrompt: "blur" }],
    ["DMD2 on an import", imported, { acceleration: "dmd2_bf16", sampler: "lcm", scheduler: "default", mossDmdSteps: 10, mossAccelGuidance: 2, mossAccelShift: 3 }],
    ["4-step full precision", sft, { acceleration: "turbo4_fp32", sampler: "euler", scheduler: "simple", mossDmdSteps: 6 }],
    ["NAG", sft, { guidanceScale: 1, nag: { enabled: true, negativePrompt: "fog", phi: "5", tau: "2", alpha: "0.5" } }],
  ])("replays a finished edit's recipe with the same values: %s", (_name, model, changes) => {
    const sent = body(model, changes);
    const { values } = recipeToStudioPatch(
      { view: "Image", recipe: { model: model.id, mode: "edit_image", prompt: sent.prompt, negativePrompt: sent.negativePrompt, seed: sent.seed, normalizedSettings: { width: sent.width, height: sent.height, count: 1 }, rawAdapterSettings: sent.advanced } },
      { model: model.id, models: [model], recipeMode: () => "edit_image", mossEditActive: true },
    );
    const { pag: replayPag, nag: replayNag } = resolveMossEditSampling(model, {
      ...mossEditorDefaults(), ...values.mossImage, pag: values.pag, nag: values.nag,
      guidanceScale: values.guidanceOverride, mossAccelGuidance: values.mossAccelGuidance, mossDmdSteps: values.mossDmdSteps,
    });
    const replay = buildImageJobRequest({
      ...values, model: model.id, selectedModel: model, mode: "edit_image", promptToSend: sent.prompt, posePayload: [],
      referenceAssetIds: ["image"], loras: [], width: sent.width, height: sent.height, count: 1, pag: replayPag, nag: replayNag,
      // Image Studio resolves these drafts to nothing for a MOSS edit.
      lowResStart: null, chainedDenoisePasses: null, stepCache: null,
    });
    expect(replay.advanced).toEqual({ ...sent.advanced, resolution: replay.advanced.resolution });
  });
});
