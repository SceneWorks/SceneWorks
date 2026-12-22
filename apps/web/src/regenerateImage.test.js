import { afterEach, describe, expect, it, vi } from "vitest";
import { apiFetch } from "./api.js";
import { imageRecipeRequest, regenerateImage } from "./regenerateImage.js";

vi.mock("./api.js", () => ({ apiFetch: vi.fn() }));
afterEach(() => vi.restoreAllMocks());

const asset = {
  id: "image-1", projectId: "project-1", type: "image",
  lineage: { jobId: "original", sourceAssetId: "source" },
  recipe: { mode: "edit_image", model: "model", prompt: "Subject: lighthouse\nStyle: cinematic", seed: 123,
    loras: [{ id: "style", weight: 0.7 }],
    normalizedSettings: { width: 1024, height: 768, count: 2 },
    rawAdapterSettings: { steps: 28, guidanceScale: 3.5, referenceAssetIds: ["a", "b"],
      upscale: { enabled: true, factor: 2 }, hiresFix: { enabled: true, upscaleBy: 2 },
      sourceAssetId: "source", maskAssetId: null, fitMode: "crop",
      promptEnhancement: { receipt: true }, mossImageExecutionReport: { receipt: true } } },
};
function options(overrides = {}) {
  return { asset, projectId: "project-1", projectName: "Noir", token: "token", requestedGpu: "auto",
    beforeCreate: vi.fn(async () => true),
    isCurrentProject: () => true, onCreated: vi.fn(), ...overrides };
}

describe("background image regeneration", () => {
  it("duplicates the original job with fresh randomness instead of retaining its seed array", async () => {
    const random = vi.spyOn(crypto, "getRandomValues").mockImplementation((values) => { values[0] = 987; return values; });
    apiFetch.mockResolvedValueOnce({ id: "original", type: "image_edit", projectId: "project-1" })
      .mockResolvedValueOnce({ id: "new-job" });
    const opts = options();
    expect(await regenerateImage(opts)).toEqual({ id: "new-job" });
    expect(random).toHaveBeenCalledOnce();
    expect(JSON.parse(apiFetch.mock.calls[1][2].body)).toEqual({ requestedGpu: "auto", payloadChanges: { seed: 987, seeds: [] } });
    expect(apiFetch.mock.calls[1][0]).toBe("/api/v1/jobs/original/duplicate");
    expect(opts.beforeCreate).toHaveBeenCalledOnce();
    expect(opts.onCreated).toHaveBeenCalledWith({ id: "new-job" });
  });

  it.each([
    ["enhanced", { mossImage: { acceleration: "off", prompt_enhancer: { top_k: 32, captions: ["a red fox, dusk light"] } } }],
    ["fallback", null],
  ])("duplicates a MOSS job whose enhancer outcome was %s with the matching caption change", async (outcome, replayed) => {
    const advanced = { enhancePrompt: true, steps: 28, mossImage: { acceleration: "off", prompt_enhancer: { top_k: 32 } } };
    apiFetch.mockReset()
      .mockResolvedValueOnce({ id: "original", type: "image_generate", projectId: "project-1", payload: { model: "moss_image_sft", mode: "text_to_image", prompt: "a red fox", advanced } })
      .mockResolvedValueOnce({ id: "new-job" });
    await regenerateImage(options({
      models: [{ id: "moss_image_sft", family: "moss_image" }], assets: [],
      asset: { ...asset, recipe: { ...asset.recipe, mode: "text_to_image", model: "moss_image_sft", rawAdapterSettings: { ...advanced, promptEnhancement: { outcome, originalPrompt: "a red fox", effectivePrompt: "a red fox, dusk light" } } } },
    }));
    const { payloadChanges } = JSON.parse(apiFetch.mock.calls[1][2].body);
    expect(payloadChanges).toEqual({ seed: expect.any(Number), seeds: [], ...(replayed ? { advanced: { ...advanced, ...replayed } } : {}) });
  });

  it.each([false, true])("replays recipes when the original job is missing (has job id: %s)", async (hasJobId) => {
    apiFetch.mockReset();
    if (hasJobId) apiFetch.mockRejectedValueOnce(Object.assign(new Error("gone"), { status: 404 }));
    apiFetch.mockResolvedValueOnce({ id: "fallback" });
    const opts = options({ asset: { ...asset, lineage: hasJobId ? asset.lineage : {} } });
    await regenerateImage(opts);
    const [path, , request] = apiFetch.mock.calls.at(-1);
    expect(path).toBe("/api/v1/image/jobs");
    const body = JSON.parse(request.body);
    expect(body).toMatchObject({ seed: null, model: "model", count: 2, width: 1024, height: 768 });
    expect(body).not.toHaveProperty("seeds");
    expect(opts.onCreated).toHaveBeenCalledWith({ id: "fallback" });
  });

  it("preserves recorded inputs and already-composed prompts without output receipts", () => {
    const request = imageRecipeRequest(asset);
    expect(request).toMatchObject({ prompt: asset.recipe.prompt, loras: asset.recipe.loras, sourceAssetId: "source",
      referenceAssetIds: ["a", "b"], upscale: { enabled: true, factor: 2 }, hiresFix: { enabled: true, upscaleBy: 2 },
      advanced: { steps: 28, guidanceScale: 3.5 } });
    expect(request.advanced).not.toHaveProperty("mossImageExecutionReport");
    expect(request.advanced).not.toHaveProperty("promptEnhancement");
    expect(asset.recipe.rawAdapterSettings).toHaveProperty("mossImageExecutionReport");
  });

  it("strips every receipt while preserving nested controls and the original recipes", () => {
    const original = { ...asset, generationSet: { recipe: { ...asset.recipe,
      rawAdapterSettings: { steps: 14, pag: { scale: 1.5, layers: [2, 5] }, mossImage: { acceleration: "off" }, promptBatch: ["cat", "dog"],
        pagExecutionReport: { scale: 1.5, adaptiveScale: 0, layers: [2, 5], start: 0.05, stop: 0.85, activeSteps: 10, totalSteps: 14 },
        checkpointWeightFacts: { receipt: true }, memoryStrategy: "resident",
        memoryEvidenceRevision: "revision", realModelInference: true } } } };
    const before = JSON.stringify(original);
    const request = imageRecipeRequest(original);
    for (const key of ["promptBatch", "upscale", "hiresFix", "mossImageExecutionReport", "pagExecutionReport", "checkpointWeightFacts", "memoryStrategy", "memoryEvidenceRevision", "realModelInference", "promptEnhancement"]) {
      expect(request.advanced).not.toHaveProperty(key);
    }
    expect(request).toMatchObject({ prompts: ["cat", "dog"], upscale: { enabled: true, factor: 2 },
      hiresFix: { enabled: true, upscaleBy: 2 }, advanced: { steps: 28, pag: { scale: 1.5, layers: [2, 5] }, mossImage: { acceleration: "off" } } });
    expect(JSON.stringify(original)).toBe(before);
  });

  it("preserves native prompt batches and their per-prompt count", () => {
    const request = imageRecipeRequest({ ...asset, generationSet: { recipe: { ...asset.recipe,
      rawAdapterSettings: { promptBatch: ["cat", "dog"], mossImage: { acceleration: "off" } } } } });
    expect(request).toMatchObject({ prompt: "cat", prompts: ["cat", "dog"], count: 2, seed: null });
    expect(request.advanced).not.toHaveProperty("promptBatch");
  });

  it("preserves per-asset processing controls on top of shared generation settings", () => {
    const request = imageRecipeRequest({ ...asset, generationSet: { recipe: { ...asset.recipe,
      rawAdapterSettings: { steps: 14 } } } });
    expect(request).toMatchObject({ upscale: { enabled: true, factor: 2 }, advanced: { steps: 28 } });
  });

  it("refuses incomplete historical edit inputs rather than queueing a different image", () => {
    expect(() => imageRecipeRequest({ ...asset, recipe: { ...asset.recipe, rawAdapterSettings: {} } }))
      .toThrow("lacks its complete source/mask settings");
  });

  it("preserves the actual typed-route error, including unavailable inline character LoRAs", async () => {
    apiFetch.mockReset().mockRejectedValueOnce(new Error("LoRA not found: character-adapter"));
    const opts = options({ asset: { ...asset, lineage: {} } });
    await expect(regenerateImage(opts)).rejects.toThrow("LoRA not found: character-adapter");
    expect(opts.onCreated).not.toHaveBeenCalled();
  });

  it("does not enqueue if preflight is canceled or the active project changes", async () => {
    apiFetch.mockReset().mockResolvedValue({ id: "original", projectId: "project-1", type: "image_generate" });
    const opts = options({ beforeCreate: vi.fn(async () => false) });
    expect(await regenerateImage(opts)).toBeNull();
    expect(await regenerateImage(options({ isCurrentProject: () => false }))).toBeNull();
    expect(apiFetch).toHaveBeenCalledTimes(2); // GETs only
  });

  it("propagates failures for the viewer to display without falling back to a studio", async () => {
    apiFetch.mockReset().mockRejectedValue(new Error("Host unavailable"));
    const opts = options();
    await expect(regenerateImage(opts)).rejects.toThrow("Host unavailable");
    expect(opts.onCreated).not.toHaveBeenCalled();
  });
});

const mossModel = { id: "moss_image_base", family: "moss_image", type: "image", conditionalPurposes: { moss_image_edit: { installState: "installed" } } };
const mossRefs = Array.from({ length: 4 }, (_, i) => ({ id: `ref-${i}`, type: "image", projectId: "project-1" }));
const tensor = (id, dtype, shape) => ({ id, type: "tensor", projectId: "project-1", tensor: { dtype, shape, byteLength: shape.reduce((a, b) => a * b, dtype === "float32" ? 4 : 1), sha256: "a".repeat(64) } });
const positive = tensor("positive", "float32", [2, 2, 4096]), mask = tensor("mask", "uint8", [2, 2]), noise = tensor("noise", "float32", [4, 128, 32, 32]);
const ref = (item) => ({ assetId: item.id, sha256: item.tensor.sha256, metadata: item.tensor });
const mossAssets = [...mossRefs, positive, mask, noise];
function mossAsset(output = "images") {
  return { id: "moss-output", projectId: "project-1", type: "image", lineage: { sourceAssetId: "unrelated-output" }, recipe: {
    model: mossModel.id, mode: "edit_image", prompt: "", seed: 999,
    normalizedSettings: { width: 512, height: 512, count: 2 },
    rawAdapterSettings: { referenceAssetIds: ["ref-0", "ref-1", "ref-0", "ref-3"], steps: 30, guidanceScale: 4, schedulerShift: 5,
      mossImage: { acceleration: "off", max_sequence_length: 2, training_shift: 2.5 }, mossImageEdit: { reference_max_edge: 512, use_kv_cache: false },
      mossImageAdvanced: { positive: { values: ref(positive), mask: ref(mask) }, negativePrompts: ["blur", "text"], noise: ref(noise), output },
      mossImageSampleIndex: 3, mossImageEditExecutionReport: { base: { samples: [{ seed: 173 }] } } } } };
}

describe("background MOSS edit regeneration", () => {
  it.each(["catalog", "input"])("abandons replay if the project changes while loading its %s", async (stage) => {
    apiFetch.mockReset();
    let current = true;
    const opts = options({ asset: mossAsset(), models: [], assets: [], isCurrentProject: () => current,
      loadModels: async () => { if (stage === "catalog") current = false; return [mossModel]; },
      loadAsset: async (id) => { current = false; return mossAssets.find((item) => item.id === id); } });
    expect(await regenerateImage(opts)).toBeNull();
    expect(opts.beforeCreate).not.toHaveBeenCalled();
    expect(apiFetch).not.toHaveBeenCalled();
  });
  it.each([false, true])("loads evicted models and missing reference/tensor records only for replay (original: %s)", async (originalAvailable) => {
    const source = mossAsset();
    if (originalAvailable) source.lineage.jobId = "original";
    apiFetch.mockReset();
    if (originalAvailable) apiFetch.mockResolvedValueOnce({ id: "original", type: "image_generate", projectId: "project-1", payload: imageRecipeRequest(source) });
    apiFetch.mockResolvedValueOnce({ id: "replayed" });
    const loadModels = vi.fn(async () => [mossModel]);
    const loadAsset = vi.fn(async (id) => mossAssets.find((item) => item.id === id));
    const outputs = [source];
    expect(await regenerateImage(options({ asset: source, models: [], assets: outputs, loadModels, loadAsset }))).toEqual({ id: "replayed" });
    expect(loadModels).toHaveBeenCalledOnce();
    expect(loadAsset.mock.calls.map(([id]) => id)).toEqual(["ref-0", "ref-1", "ref-3", "positive", "mask", "noise"]);
    expect(outputs).toEqual([source]);
  });
  it("checks a finetune's bound MOSS component requirements before enqueue", async () => {
    const source = { ...mossAsset(), recipe: { ...mossAsset().recipe, model: "serenity", mode: "text_to_image", prompt: "a pine forest", rawAdapterSettings: { mossImage: { acceleration: "unmerged_bf16" } } } };
    apiFetch.mockReset();
    const opts = options({ asset: source, models: [{ id: "serenity", policyModel: "moss_image_base", conditionalPurposes: {} }] });
    await expect(regenerateImage(opts)).rejects.toThrow("exact selected MOSS component");
    expect(apiFetch).not.toHaveBeenCalled();
  });
  it.each(["images", "latents"])("preserves the complete B2/count2 %s recipe without generic mask fields or output receipts", async (output) => {
    apiFetch.mockReset().mockResolvedValueOnce({ id: "new-moss" });
    const source = mossAsset(output), before = JSON.stringify(source), request = imageRecipeRequest(source);
    const opts = options({ asset: source, models: [mossModel], assets: mossAssets });
    expect(await regenerateImage(opts)).toEqual({ id: "new-moss" });
    const body = JSON.parse(apiFetch.mock.calls[0][2].body);
    expect(body).toMatchObject({ count: 2, seed: null, sourceAssetId: null, referenceAssetIds: ["ref-0", "ref-1", "ref-0", "ref-3"], advanced: { mossImageAdvanced: source.recipe.rawAdapterSettings.mossImageAdvanced, mossImage: { training_shift: 2.5 } } });
    expect(request.advanced).not.toHaveProperty("mossImageSampleIndex");
    expect(request.advanced).not.toHaveProperty("mossImageEditExecutionReport");
    expect(JSON.stringify(source)).toBe(before);
  });

  it("replays every prompt row from a later-row image with per-prompt count", () => {
    const source = mossAsset();source.recipe.prompt = "second row";
    source.recipe.rawAdapterSettings.promptBatch = ["first row", "second row"];
    delete source.recipe.rawAdapterSettings.mossImageAdvanced.positive;
    expect(imageRecipeRequest(source)).toMatchObject({ prompt: "first row", prompts: ["first row", "second row"], count: 2, seed: null });
  });

  it.each([true, false])("keeps supplied-noise seed null for the actual original-job duplicate (noise: %s)", async (withNoise) => {
    const source = mossAsset();source.lineage.jobId = "original";
    if (!withNoise) delete source.recipe.rawAdapterSettings.mossImageAdvanced.noise;
    const payload = imageRecipeRequest(source);
    apiFetch.mockReset().mockResolvedValueOnce({ id: "original", type: "image_generate", projectId: "project-1", payload }).mockResolvedValueOnce({ id: "new-moss" });
    await regenerateImage(options({ asset: source, models: [mossModel], assets: mossAssets }));
    const changes = JSON.parse(apiFetch.mock.calls[1][2].body).payloadChanges;
    expect(changes.seeds).toEqual([]);
    if (withNoise) expect(changes.seed).toBeNull();else expect(changes.seed).toEqual(expect.any(Number));
  });

  it.each(["missing adapter", "missing reference", "missing noise"])("rejects %s before either duplicate or fallback enqueue", async (issue) => {
    for (const originalAvailable of [true, false]) {
      const source = mossAsset();
      if (originalAvailable) source.lineage.jobId = "original";
      const model = issue === "missing adapter" ? { ...mossModel, conditionalPurposes: {} } : mossModel;
      const assets = mossAssets.filter((item) => item.id !== (issue === "missing reference" ? "ref-0" : issue === "missing noise" ? "noise" : "none"));
      apiFetch.mockReset();
      if (originalAvailable) apiFetch.mockResolvedValueOnce({ id: "original", type: "image_generate", projectId: "project-1", payload: imageRecipeRequest(source) });
      const opts = options({ asset: source, models: [model], assets });
      await expect(regenerateImage(opts)).rejects.toThrow(issue === "missing adapter" ? "exact selected MOSS component" : issue === "missing reference" ? "reference is missing" : "noise tensor is missing");
      expect(apiFetch.mock.calls.filter((call) => call[2]?.method === "POST")).toHaveLength(0);
      expect(opts.onCreated).not.toHaveBeenCalled();
    }
  });

  it("retains fresh-seed behavior while preserving authored lowResStart and stripping machine-specific rung fields (SW-6943)", async () => {
    const lowResAsset = {
      id: "asset-lowres",
      projectId: "project-1",
      type: "image",
      lineage: { jobId: "job-lowres" },
      recipe: {
        mode: "text_to_image",
        model: "z_image_turbo",
        prompt: "mountain sunrise",
        negativePrompt: "",
        seed: 777,
        loras: [],
        normalizedSettings: { width: 1024, height: 1024, count: 1 },
        rawAdapterSettings: {
          steps: 9,
          sampler: "euler",
          lowResStart: { version: 1, k: 3, scale: 0.5 },
          memoryStrategy: { rung: "tiled_vae" },
          memoryEvidenceRevision: 2,
        },
      },
    };
    const request = imageRecipeRequest(lowResAsset);
    expect(request.seed).toBeNull();
    expect(request.advanced.lowResStart).toEqual({ version: 1, k: 3, scale: 0.5 });
    expect(request.advanced).not.toHaveProperty("memoryStrategy");
    expect(request.advanced).not.toHaveProperty("memoryEvidenceRevision");

    apiFetch
      .mockReset()
      .mockResolvedValueOnce({
        id: "job-lowres",
        type: "image_generate",
        projectId: "project-1",
        payload: {
          ...request,
          seed: 777,
          advanced: {
            ...request.advanced,
            memoryStrategy: { rung: "tiled_vae" },
          },
        },
      })
      .mockResolvedValueOnce({ id: "job-lowres-regen" });
    await regenerateImage(
      options({
        asset: lowResAsset,
        models: [{ id: "z_image_turbo", features: { low_res_start: true } }],
        assets: [],
      }),
    );
    const duplicateBody = JSON.parse(apiFetch.mock.calls[1][2].body);
    expect(duplicateBody.payloadChanges.seed).toEqual(expect.any(Number));
    expect(duplicateBody.payloadChanges.seeds).toEqual([]);

    // Fallback recipe replay (when original job is purged) sends the full stripped request with lowResStart preserved.
    const orphanAsset = { ...lowResAsset, lineage: {} };
    apiFetch.mockReset().mockResolvedValueOnce({ id: "job-lowres-fallback" });
    await regenerateImage(
      options({
        asset: orphanAsset,
        models: [{ id: "z_image_turbo", features: { low_res_start: true } }],
        assets: [],
      }),
    );
    const createBody = JSON.parse(apiFetch.mock.calls[0][2].body);
    expect(createBody.seed).toBeNull();
    expect(createBody.advanced.lowResStart).toEqual({
      version: 1,
      k: 3,
      scale: 0.5,
    });
    expect(createBody.advanced).not.toHaveProperty("memoryStrategy");
    expect(createBody.advanced).not.toHaveProperty("memoryEvidenceRevision");
  });
});
