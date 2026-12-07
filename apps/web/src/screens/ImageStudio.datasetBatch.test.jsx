import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { mountRoot, unmountRoot, click, setSelect } from "../testUtils/dom.js";
import { AppContext } from "../context/AppContext.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { resolveDatasetBatchSource } from "./imageStudio/datasetBatch.js";
import { apiFetch, ApiError } from "../api.js";
import { emptyCaption, serializeCaption } from "../ideogramCaption.js";
import { openSettingsTab } from "./imageStudio/studioTestUtils.js";

vi.mock("../api.js", async (original) => ({ ...await original(), apiFetch: vi.fn(async () => ({})) }));
vi.mock("../portableValidation.js", async (original) => ({
  ...await original(),
  validatePortableRequest: vi.fn(async () => ({ state: "valid" })),
  validatePortableRequestNow: vi.fn(() => ({ state: "server-required" })),
  validatePortableBatch: vi.fn(async ({ requests }) => requests.map(() => ({ state: "valid" }))),
}));
vi.mock("./imageStudio/datasetBatch.js", () => ({ resolveDatasetBatchSource: vi.fn() }));

const prompt = "[16:9] Change {{red|blue}} to gold\nKeep the subject";
const items = [{ id: "one", path: "one.png", width: 1000, height: 1000 }, { id: "two", path: "two.png", width: 1000, height: 1000 }];
const model = {
  id: "edit-model", name: "Edit model", type: "image", capabilities: ["text_to_image", "edit_image"],
  defaults: { resolution: "1024x1024" }, limits: { resolutions: ["1024x1024"] }, ui: {}, loraCompatibility: {},
};
let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  window.localStorage.setItem("sceneworks-studio-image-project", JSON.stringify({
    model: model.id, mode: "edit_image", batchMode: true, batchDatasetId: "photos", prompt,
    sourceAssetId: "old-source", referenceAssetIds: ["old-source"], editSecondAssetId: "old-second",
    count: 3, batchPromptsText: "{{unfilled}}", batchTagsText: "edited",
  }));
  vi.mocked(resolveDatasetBatchSource).mockReset().mockImplementation(async ({ datasetId, item }) => ({ id: `dataset-item:${datasetId}:${item.id}`, file: { width: 1000, height: 1000 } }));
  vi.mocked(apiFetch).mockReset().mockResolvedValue({});
  ({ root, container } = mountRoot());
});
afterEach(() => unmountRoot(root, container));

function context(overrides = {}) {
  return {
    activeProject: { id: "project" }, assets: [], characters: [], imageModels: [model], models: [model],
    latestImageAssets: [], recentImageAssets: [], imageLocalJobs: [], jobs: [], presets: [], loras: [], gpuOptions: [],
    token: "token", selectedAsset: null, requestedGpu: "", preferencesHydrated: true,
    createImageJob: vi.fn(async (request) => ({ id: request.sourceAssetId || request.referenceAssetIds[0], status: "queued" })),
    jobAction: vi.fn(), rememberLocalGenerationJob: vi.fn(), setActiveView: vi.fn(), setPreviewAsset: vi.fn(),
    setRequestedGpu: vi.fn(), updateAssetStatus: vi.fn(), importAsset: vi.fn(),
    trainingDatasets: [{ id: "photos", name: "Photos", modality: "image" }, { id: "clips", name: "Clips", modality: "video" }],
    loadTrainingDataset: vi.fn(async (id) => ({ id, items })),
    ...overrides,
  };
}
async function render(value) {
  await act(async () => root.render(<AppContext.Provider value={value}><ImageStudio /></AppContext.Provider>));
}
const generate = () => container.querySelector("button.studio-generate[type='submit']");

it.each([false, true])("edits the dataset with one prompt and one image per job (multi-reference model: %s)", async (multiReference) => {
  const value = context({ imageModels: [{ ...model, ui: { multiReference } }] });
  await render(value);
  expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(prompt);
  expect(container.querySelector('textarea[aria-label="Batch prompts"]')).toBeNull();
  expect(container.querySelector(".asset-picker-field")).toBeNull();
  expect(container.querySelector('select[aria-label="Batch dataset"]').textContent).not.toContain("Clips");
  await vi.waitFor(() => expect(generate().disabled).toBe(false));
  expect(generate().textContent).toContain("Generate · 2");
  await click(generate());
  // Every image is queued without waiting for the first edit to finish.
  await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(2));
  const first = value.createImageJob.mock.calls[0][0];
  expect(first).toMatchObject({ prompt, mode: "edit_image", count: 1, tags: ["edited"], width: 1024, height: 1024 });
  expect(first.sourceAssetId || first.referenceAssetIds[0]).toBe("dataset-item:photos:one");
  expect(JSON.stringify(first)).not.toContain("old-source");
  expect(JSON.stringify(first)).not.toContain("old-second");
  // Dataset images are edited where they live: nothing is copied into Workspace Assets.
  expect(value.importAsset).not.toHaveBeenCalled();
  expect(resolveDatasetBatchSource.mock.calls.map(([call]) => [call.datasetId, call.item.id])).toEqual([["photos", "one"], ["photos", "two"]]);
  await render({ ...value, jobs: [{ id: "dataset-item:photos:one", status: "completed" }] });
  const second = value.createImageJob.mock.calls[1][0];
  expect(second.prompt).toBe(prompt);
  expect(second.sourceAssetId || second.referenceAssetIds[0]).toBe("dataset-item:photos:two");
  await render({ ...value, jobs: [{ id: "dataset-item:photos:two", status: "completed" }] });
  await vi.waitFor(() => expect(container.textContent).toContain("2/2 done"));
});

it("blocks Generate while loading and ignores the late response of an earlier dataset", async () => {
  let finishOld;
  const value = context({
    trainingDatasets: [{ id: "photos", name: "Photos" }, { id: "other", name: "Other" }],
    loadTrainingDataset: vi.fn((id) => id === "photos" ? new Promise((resolve) => { finishOld = resolve; }) : Promise.resolve({ id, items: [] })),
  });
  await render(value);
  expect(generate().disabled).toBe(true);
  expect(container.textContent).toContain("Loading dataset images");
  await act(async () => setSelect(container.querySelector('select[aria-label="Batch dataset"]'), "other"));
  await act(async () => finishOld({ id: "photos", items }));
  expect(generate().textContent).toContain("Generate · 0");
  expect(generate().disabled).toBe(true);
  expect(value.createImageJob).not.toHaveBeenCalled();
});

it.each([false, true])("automatically sizes portrait and landscape edits from their saved files (structured: %s)", async (structuredPrompt) => {
  const caption = { ...emptyCaption(), high_level_description: "Make it gold" };
  const supported = ["1024x1024", "1536x1024", "1664x1152", "1024x1536", "1152x1664", "2048x1024"];
  vi.mocked(resolveDatasetBatchSource).mockImplementation(async ({ datasetId, item }) => ({ id: `dataset-item:${datasetId}:${item.id}`,
    file: item.id === "one" ? { width: 300, height: 200 } : { width: 200, height: 300 },
  }));
  const value = context({ imageModels: [{ ...model, structuredPrompt, limits: { resolutions: supported } }],
    magicPrompt: vi.fn(async () => serializeCaption(caption)),
  });
  await render(value);
  expect(container.textContent).toContain("Auto per image");
  expect(container.textContent).toContain("Largest supported size within 10%");
  await openSettingsTab("Sampling", container);
  expect([...container.querySelectorAll("label")].some((node) => node.textContent.startsWith("Width override"))).toBe(false);
  await vi.waitFor(() => expect(generate().disabled).toBe(false));
  await click(generate());
  await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(2));
  expect(value.createImageJob.mock.calls[0][0]).toMatchObject({ width: 1664, height: 1152 });
  expect(value.createImageJob.mock.calls[1][0]).toMatchObject({ width: 1152, height: 1664 });
  await render({ ...value, jobs: [{ id: "dataset-item:photos:one", status: "completed" }, { id: "dataset-item:photos:two", status: "completed" }] });
  await vi.waitFor(() => expect(container.textContent).toContain("2/2 done"));
});

it("plans Iris post-processing for the per-image output sizes instead of the Studio size", async () => {
  const saved = JSON.parse(window.localStorage.getItem("sceneworks-studio-image-project"));
  window.localStorage.setItem("sceneworks-studio-image-project", JSON.stringify({ ...saved,
    upscaleEnabled: true, upscaleEngine: "iris", upscaleRestore: { scale: 2, inputSizing: "budgeted", colorFix: true },
  }));
  vi.mocked(apiFetch).mockImplementation(async (path) => path === "/api/v1/image-restoration/plan"
    ? { items: [{ plan: { summary: "Ready" } }] } : {});
  const editModel = { ...model, limits: { resolutions: ["1024x1024", "1664x1152", "1152x1664"] } };
  await render(context({ imageModels: [editModel], models: [editModel,
    { id: "iris_3b_restore", type: "upscaler", installState: "installed", capabilities: [] }],
    macCapabilities: { features: { imageUpscaleIris: { supported: true } } },
    loadTrainingDataset: vi.fn(async (id) => ({ id, items: [
      { ...items[0], width: 300, height: 200 }, { ...items[1], width: 200, height: 300 },
    ] })),
  }));
  await vi.waitFor(() => {
    const calls = vi.mocked(apiFetch).mock.calls.filter(([path]) => path === "/api/v1/image-restoration/plan");
    expect(JSON.parse(calls.at(-1)?.[2]?.body || "{}")).toMatchObject({
      sizes: [{ width: 1664, height: 1152 }, { width: 1152, height: 1664 }], scale: 2,
    });
  });
});

it("surfaces dataset load errors and can retry", async () => {
  const value = context({ loadTrainingDataset: vi.fn().mockRejectedValueOnce(new Error("Dataset unavailable")).mockResolvedValue({ id: "photos", items }) });
  await render(value);
  expect(container.textContent).toContain("Dataset unavailable");
  expect(generate().disabled).toBe(true);
  await click([...container.querySelectorAll("button")].find((button) => button.textContent === "Refresh datasets"));
  await vi.waitFor(() => expect(generate().disabled).toBe(false));
});

it("preserves the prompt batch when switching between Text and Edit", async () => {
  await render(context());
  await click([...container.querySelectorAll(".mode-tabs button")].find((button) => button.textContent === "Text"));
  expect(container.querySelector('textarea[aria-label="Batch prompts"]').value).toBe("{{unfilled}}");
  expect(container.querySelector('select[aria-label="Batch dataset"]')).toBeNull();
  await click([...container.querySelectorAll(".mode-tabs button")].find((button) => button.textContent === "Edit"));
  expect(container.querySelector('select[aria-label="Batch dataset"]').value).toBe("photos");
  expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(prompt);
});

it("edits from the visible instruction on a structured model with an initially empty caption", async () => {
  const caption = { ...emptyCaption(), high_level_description: "Make the subject gold" };
  const magicPrompt = vi.fn(async () => serializeCaption(caption));
  const value = context({ imageModels: [{ ...model, structuredPrompt: true }], magicPrompt });
  await render(value);
  expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(prompt);
  await vi.waitFor(() => expect(generate().disabled).toBe(false));
  await click(generate());
  await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(2));
  expect(magicPrompt).toHaveBeenCalledWith(expect.objectContaining({ prompt }));
  expect(value.createImageJob.mock.calls[0][0]).toMatchObject({ prompt: serializeCaption(caption), sourceAssetId: "dataset-item:photos:one" });
  expect(value.createImageJob.mock.calls[1][0]).toMatchObject({ prompt: serializeCaption(caption), sourceAssetId: "dataset-item:photos:two" });
  expect(magicPrompt).toHaveBeenCalledTimes(1);
  await render({ ...value, jobs: [{ id: "dataset-item:photos:one", status: "completed" }, { id: "dataset-item:photos:two", status: "completed" }] });
  await vi.waitFor(() => expect(container.textContent).toContain("2/2 done"));
});

it("keeps selected RefMods without sending dataset item IDs to the asset-backed preview", async () => {
  const refModIds = [{ id: "refmod_ada", strength: 0.6 }];
  const saved = JSON.parse(window.localStorage.getItem("sceneworks-studio-image-project"));
  window.localStorage.setItem("sceneworks-studio-image-project", JSON.stringify({ ...saved, refModIds }));
  vi.mocked(apiFetch).mockImplementation(async (path) => {
    if (String(path).startsWith("/api/v1/ref-mods")) return [{ id: "refmod_ada", name: "Ada", installState: "installed", latent: { t: 1, h: 64, w: 64 } }];
    if (path === "/api/v1/video/ref-mods/compose") throw new ApiError("Dataset item is not a Library asset", { status: 404 });
    return {};
  });
  const value = context({ imageModels: [{ ...model, limits: { ...model.limits, maxRefMods: 4, maxReferenceAssets: 16 } }] });
  await render(value);
  await act(async () => new Promise((resolve) => setTimeout(resolve, 300)));
  expect(vi.mocked(apiFetch).mock.calls.some(([path]) => path === "/api/v1/video/ref-mods/compose")).toBe(false);
  await vi.waitFor(() => expect(generate().disabled).toBe(false));
  await click(generate());
  await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(2));
  expect(value.createImageJob.mock.calls[0][0]).toMatchObject({ sourceAssetId: "dataset-item:photos:one", refModIds });
  expect(value.createImageJob.mock.calls[1][0]).toMatchObject({ sourceAssetId: "dataset-item:photos:two", refModIds });
});
