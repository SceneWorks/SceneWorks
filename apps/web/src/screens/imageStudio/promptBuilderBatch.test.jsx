import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { PROMPT_BUILDER_BATCH } from "../promptBuilder/batchRoulette.js";
import { PROMPT_BUILDER_REPLACE } from "../promptBuilder/returnPrompt.js";

// SW-7478 (E18): Batch Roulette's return in the Advanced Image Studio. The builder button shows in
// Batch mode; a returned batch loads as the Text/Character batch and runs through the existing
// batch runner (render-cap confirmation, active-job limit), one job per prompt. The job API is a
// stub; nothing runs a model.

vi.mock("../../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path) =>
      path === "/api/v1/host-capabilities"
        ? { memoryGb: 128, memoryKind: "unified", platform: "macos" }
        : {},
    ),
  };
});

import { AppContext } from "../../context/AppContext.js";
import { ImageStudio } from "../ImageStudio.jsx";

const HERE = dirname(fileURLToPath(import.meta.url));
const manifestModels = JSON5.parse(readFileSync(resolve(HERE, "../../../../../config/manifests/builtin.models.jsonc"), "utf8")).models;
const Z_IMAGE = { ...manifestModels.find((model) => model.id === "z_image_turbo"), installState: "installed", usable: true };
const QWEN_IMAGE = { ...manifestModels.find((model) => model.id === "qwen_image"), installState: "installed", usable: true };

function context(overrides = {}) {
  let sequence = 0;
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    recentImageAssets: [],
    recentVideoAssets: [],
    jobs: [],
    imageModels: [Z_IMAGE],
    videoModels: [],
    audioModels: [],
    models: [Z_IMAGE],
    loras: [],
    imageLocalJobs: [],
    videoLocalJobs: [],
    audioLocalJobs: [],
    visibleWorkers: [],
    macCapabilities: null,
    gpuOptions: [],
    presets: [],
    promptBatches: [],
    latestImageAssets: [],
    studioLaunch: null,
    theme: "light",
    changeTheme: () => {},
    createImageJob: vi.fn(async (request) => ({ id: `job-${sequence++}`, status: "queued", payload: request })),
    createVideoJob: vi.fn(async () => null),
    createAudioJob: vi.fn(async () => null),
    createModelDownloadJob: vi.fn(async () => null),
    createLoraDownloadJob: vi.fn(async () => null),
    createPreset: vi.fn(async (payload) => ({ id: payload.id })),
    createPromptBatch: vi.fn(async (payload) => ({ id: "saved", ...payload })),
    updatePromptBatch: vi.fn(),
    deletePromptBatch: vi.fn(),
    jobAction: vi.fn(async () => {}),
    rememberLocalGenerationJob: vi.fn(),
    refinePrompt: vi.fn(),
    qwenRewritePrompt: vi.fn(),
    h3ImageExpandPrompt: vi.fn(),
    deleteAsset: vi.fn(),
    purgeAsset: vi.fn(),
    importAsset: vi.fn(),
    updateAssetStatus: vi.fn(),
    setSelectedAssetId: vi.fn(),
    setActiveView: vi.fn(),
    setPreviewAsset: vi.fn(),
    requestedGpu: "",
    selectedAsset: null,
    setRequestedGpu: vi.fn(),
    openPromptBuilder: vi.fn(),
    releasePromptBuilder: vi.fn(),
    ...overrides,
  };
}

// The saved prompt batch the builder hands back (see PROMPT_BUILDER_BATCH in batchRoulette.js).
function batchResult(prompts) {
  return {
    mode: PROMPT_BUILDER_BATCH,
    prompts: prompts.map((prompt) => ({ prompt })),
    batch: { id: "batch-rolled", name: "Batch Roulette 12/9/2026, 10:00:00 AM", scope: "global", prompts, tags: [], variables: [], lastValues: {} },
  };
}

const rolledPrompts = (count) => Array.from({ length: count }, (_, index) => `a lighthouse keeper, pose ${index + 1}, on a basalt headland`);

describe("Batch Roulette in Advanced Image Studio (SW-7478)", () => {
  let container;
  let root;

  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  function saveSettings(settings) {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({ model: "z_image_turbo", count: 1, ...settings }),
    );
  }

  async function settle(rounds = 8) {
    for (let round = 0; round < rounds; round += 1) {
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
    }
  }

  async function render(value) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await settle(2);
  }

  async function openBuilder(value) {
    const button = container.querySelector('button[data-tool="promptBuilder"]');
    expect(button).not.toBeNull();
    await click(button);
    expect(value.openPromptBuilder).toHaveBeenCalledTimes(1);
    return value.openPromptBuilder.mock.calls[0][0];
  }

  it("AC3: Batch mode shows the Prompt Builder button, and it opens the builder with batch Generate on", async () => {
    saveSettings({ batchMode: true, batchPromptsText: "an old line" });
    const value = context();
    await render(value);
    expect(container.querySelector('textarea[aria-label="Batch prompts"]')).not.toBeNull();
    const launch = await openBuilder(value);
    expect(launch).toMatchObject({ studioLabel: "Image Studio", batch: true });
  });

  it("AC3: Edit mode tells the builder its batch cannot take a prompt list, and ignores a returned batch", async () => {
    saveSettings({ mode: "edit_image" });
    const value = context();
    await render(value);
    const launch = await openBuilder(value);
    expect(launch.batch).toBe(false);
    const prompt = container.querySelector('textarea[aria-label="Prompt"]').value;
    await act(async () => launch.onReturn(batchResult(rolledPrompts(2))));
    await settle();
    expect(container.querySelector(".batch-toggle").getAttribute("aria-pressed")).toBe("false");
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(prompt);
    expect(value.createImageJob).not.toHaveBeenCalled();
  });

  it("hands the builder its current batch list so Generate can warn about unsaved changes", async () => {
    saveSettings({ batchMode: true, batchPromptsText: "an old line" });
    const value = context();
    await render(value);
    const launch = await openBuilder(value);
    expect(launch).toMatchObject({ batch: true, batchText: "an old line" });
  });

  it("a batch returned while another is still queueing does not replace the list and says why", async () => {
    saveSettings({ batchMode: true, batchPromptsText: "a fox\na heron" });
    // The job API never answers, so the first batch stays submitting.
    const value = context({ createImageJob: vi.fn(() => new Promise(() => {})) });
    await render(value);
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await settle();
    await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalled());
    const launch = await openBuilder(value);
    // The builder turns Generate off from the app's batch state (BatchRoulettePanel tests); the
    // studio is the backstop: the list stays and the batch panel says why.
    await act(async () => launch.onReturn(batchResult(rolledPrompts(4))));
    await settle();
    expect(container.querySelector('textarea[aria-label="Batch prompts"]').value).toBe("a fox\na heron");
    expect(container.textContent).toContain("Batch Roulette did not start: a batch is running or no project is open.");
  });

  it("AC2: a returned batch loads as the saved batch and queues one job per prompt, each with its own prompt", async () => {
    saveSettings({ batchMode: false });
    const value = context();
    await render(value);
    const launch = await openBuilder(value);
    const prompts = rolledPrompts(4);
    await act(async () => launch.onReturn(batchResult(prompts)));
    await settle();
    // The studio is in Batch mode with the saved batch loaded.
    expect(container.querySelector('textarea[aria-label="Batch prompts"]').value).toBe(prompts.join("\n"));
    expect(container.querySelector('input[aria-label="Batch name"]').value).toBe("Batch Roulette 12/9/2026, 10:00:00 AM");
    // One job per listed prompt, in order, through the studio's own request builder.
    await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(4));
    const requests = value.createImageJob.mock.calls.map(([request]) => request);
    expect(requests.map((request) => request.prompt)).toEqual(prompts);
    expect(requests.every((request) => request.model === "z_image_turbo" && request.count === 1)).toBe(true);
    // The builder saved the batch; the studio does not save it again.
    expect(value.createPromptBatch).not.toHaveBeenCalled();
  });

  it("AC2: a batch over the render cap waits for the large-run confirmation before queueing", async () => {
    saveSettings({ count: 2 });
    const value = context();
    await render(value);
    const launch = await openBuilder(value);
    const prompts = rolledPrompts(51);
    await act(async () => launch.onReturn(batchResult(prompts)));
    await settle();
    const confirm = container.querySelector(".batch-confirm");
    expect(confirm.textContent).toContain("Queue 102 images?");
    expect(value.createImageJob).not.toHaveBeenCalled();
    await click(confirm.querySelector(".prompt-cta"));
    await settle();
    await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(51));
    expect(value.createImageJob.mock.calls.map(([request]) => request.prompt)).toEqual(prompts);
    expect(value.createImageJob.mock.calls.every(([request]) => request.count === 2)).toBe(true);
  });

  // Three rolls: two clean-shaven ones carry "beard, stubble" as their own negative, the bearded one
  // carries none (SW-7483).
  const rolledWithNegatives = () => {
    const prompts = ["a man, a clean-shaven jaw", "a man, a full beard", "a woman, a clean-shaven jaw"];
    const negativePrompts = { [prompts[0]]: "beard, stubble", [prompts[2]]: "beard, stubble" };
    const result = batchResult(prompts);
    result.prompts = prompts.map((prompt) => ({ prompt, negativePrompt: negativePrompts[prompt] ?? "" }));
    result.negative = "beard, stubble";
    result.batch = { ...result.batch, negativePrompts };
    return { prompts, result };
  };

  it("sends each rolled prompt only its own negative phrases, added to the studio's negative prompt", async () => {
    // Qwen-Image always sends its negative prompt.
    saveSettings({ batchMode: false, model: "qwen_image", negativePrompt: "blurry" });
    const value = context({ imageModels: [Z_IMAGE, QWEN_IMAGE], models: [Z_IMAGE, QWEN_IMAGE] });
    await render(value);
    const launch = await openBuilder(value);
    const { prompts, result } = rolledWithNegatives();
    await act(async () => launch.onReturn(result));
    await settle();

    await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(3));
    const requests = value.createImageJob.mock.calls.map(([request]) => request);
    expect(requests.map((request) => request.prompt)).toEqual(prompts);
    // The bearded prompt never gets the clean-shaven prompts' "beard" negative.
    expect(requests.map((request) => request.negativePrompt)).toEqual(["blurry, beard, stubble", "blurry", "blurry, beard, stubble"]);
  });

  it("Update keeps the negative phrases of the lines still in the batch and drops an edited line's", async () => {
    const value = context();
    saveSettings({ batchMode: false });
    await render(value);
    const launch = await openBuilder(value);
    const { prompts, result } = rolledWithNegatives();
    // Leave the jobs queued: this test is about the saved list.
    value.createImageJob.mockImplementation(async () => null);
    await act(async () => launch.onReturn(result));
    await settle();

    const textarea = container.querySelector('textarea[aria-label="Batch prompts"]');
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
    await act(async () => {
      setter.call(textarea, [prompts[0], prompts[1], "a woman, a braided updo"].join("\n"));
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const update = [...container.querySelectorAll("button")].find((button) => button.textContent.trim() === "Update");
    await click(update);
    await settle(2);

    expect(value.updatePromptBatch).toHaveBeenCalledTimes(1);
    expect(value.updatePromptBatch.mock.calls[0][1].negativePrompts).toEqual({ [prompts[0]]: "beard, stubble" });
  });

  it("sends no rolled negative phrases to an engine whose negative prompt is off", async () => {
    // Z-Image-Turbo's negative prompt is off at its default guidance.
    saveSettings({ batchMode: false });
    const value = context();
    await render(value);
    const launch = await openBuilder(value);
    await act(async () => launch.onReturn(rolledWithNegatives().result));
    await settle();

    await vi.waitFor(() => expect(value.createImageJob).toHaveBeenCalledTimes(3));
    expect(value.createImageJob.mock.calls.map(([request]) => request.negativePrompt)).toEqual(["", "", ""]);
  });

  it("a single prompt returned in Batch mode leaves Batch for the prompt box it fills", async () => {
    saveSettings({ batchMode: true, batchPromptsText: "an old line" });
    const value = context();
    await render(value);
    const launch = await openBuilder(value);
    await act(async () => launch.onReturn({ prompt: "a red fox in snow", mode: PROMPT_BUILDER_REPLACE }));
    await settle(2);
    expect(container.querySelector('textarea[aria-label="Batch prompts"]')).toBeNull();
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("a red fox in snow");
    expect(value.createImageJob).not.toHaveBeenCalled();
  });
});
