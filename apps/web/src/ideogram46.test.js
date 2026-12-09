import { describe, expect, it } from "vitest";
import { buildEditJobBody } from "./imageJobs.js";
import { ideogram46Advanced, ideogram46FromRecipe, ideogram46Defaults, validateIdeogram46Prompt } from "./ideogram46.js";
import { nativeTierEligibility, installedTiers } from "./quantTier.js";
import { recipeToStudioPatch } from "./screens/imageStudio/recipeToStudioPatch.js";
import { buildImageJobRequest } from "./imageJobRequest.js";

const model = "ideogram_4_6_dev";
const prompt = "Move the blue bag";
const studio = { model, selectedModel: { id: model }, mode: "edit_image", multiReference: true,
  promptToSend: prompt, referenceAssetIds: ["same", "same"], seed: "", count: 1,
  posePayload: [], width: 512, height: 512, negativePrompt: "", loras: [] };
const editor = { model, project: { id: "project" }, prompt, sourceAssetId: "same",
  referenceAssetIds: ["same", "same"], width: 512, height: 512 };

describe("Ideogram 4.6 edit requests", () => {
  for (const [name, build] of [
    ["Image Studio", (options) => buildImageJobRequest({ ...studio, ideogram46: options })],
    ["Image Editor", (options) => buildEditJobBody({ ...editor, ideogram46: options })],
  ]) {
    it(name + " defaults to local enhancement and preserves first-reference sizing and duplicate slots", () => {
      const body = build();
      expect([body.width, body.height]).toEqual([0, 0]);
      expect(body.referenceAssetIds).toEqual(["same", "same"]);
      expect(body.sourceAssetId).toBeFalsy();
      expect(body.advanced).toMatchObject(ideogram46Advanced());
      expect(body.prompt).toBe(prompt);
    });
    it(name + " retains raw prompt and explicit size and turns Snapback off", () => {
      const body = build({ ...ideogram46Defaults, promptMode: "raw", snapback: false, matchFirst: false });
      expect([body.width, body.height]).toEqual([512, 512]);
      expect(body.advanced).toMatchObject({ enhancePrompt: false, ideogram46: { snapback: false } });
      expect(body.prompt).toBe(prompt);
    });
  }
  it("retains the authored prompt before presets and style compose the generation prompt", () => {
    const composed = buildImageJobRequest({ ...studio, submitIntent: prompt, promptToSend: "In a garden: " + prompt,
      styleText: "Watercolor" });
    expect(composed.authoredPrompt).toBe(prompt);
    expect(composed.prompt).toContain("In a garden: " + prompt);
    expect(composed.prompt).toContain("Watercolor");
    const caption = '{"compositional_deconstruction":{"background":"garden","elements":[]}}';
    const structured = buildImageJobRequest({ ...studio, submitIntent: caption, promptToSend: caption,
      recipePresetId: "scene", styleText: "Watercolor", ideogram46: { promptMode: "structured" } });
    expect(structured).toMatchObject({ authoredPrompt: caption, prompt: caption, presetPromptResolvedClientSide: true });
    expect(buildEditJobBody(editor)).not.toHaveProperty("authoredPrompt");
  });
  it("replays the original omitted size independently of the delivered image dimensions", () => {
    expect(ideogram46FromRecipe({ prompt, normalizedSettings: { width: 303, height: 265 },
      rawAdapterSettings: { enhancePrompt: true, ideogram46RequestedSize: [0,0], ideogram46: { snapback: false } } }))
      .toEqual({ promptMode: "magic", matchFirst: true, snapback: false });
  });
  it("restores every slot from a reference-conditioned text recipe and the requested custom size", () => {
    const { values } = recipeToStudioPatch({ view: "Image", recipe: { model, prompt,
      normalizedSettings: { mode: "text_to_image", width: 512, height: 512, referenceAssetIds: ["b"] },
      rawAdapterSettings: { referenceAssetIds: ["a", "a", "b"], ideogram46RequestedSize: [768, 512],
        ideogram46: { mu: 1.1, snapback: false } } } }, { model, models: [{ id: model }], recipeMode: () => "text_to_image" });
    expect(values.mode).toBe("edit_image");
    expect(values.referenceAssetIds).toEqual(["a", "a", "b"]);
    expect([values.widthOverride, values.heightOverride]).toEqual([768, 512]);
    expect(values.ideogram46).toMatchObject({ mu: 1.1, snapback: false, matchFirst: false, promptMode: "raw" });
  });
  it("uses separate worker qualification for each official precision package", () => {
    const entry = { id: model, hasVariantMatrix: true,
      variants: ["bf16","fp8","nf4","int8-convrot"].map((variant) => ({ variant, installState: "installed" })) };
    const tiers = (...capabilities) => installedTiers(entry, nativeTierEligibility(entry, [{ capabilities }]));
    expect(tiers("candle", "fp8r","int8_convrot")).toEqual(["bf16"]);
    expect(tiers("ideogram_4_6_nf4")).toContain("nf4");
    expect(tiers("ideogram_4_6_nf4")).not.toContain("fp8");
    expect(buildEditJobBody({ ...editor, ideogram46: { ...ideogram46Defaults, tier: "nf4" } }).variant).toBe("nf4");
  });
  it("requires a caption object in structured mode", () => {
    expect(() => validateIdeogram46Prompt("flowers", { promptMode: "structured" })).toThrow("JSON caption");
    expect(() => validateIdeogram46Prompt('{"compositional_deconstruction":{"background":"flowers","elements":[]}}', { promptMode: "structured" })).not.toThrow();
  });
});
