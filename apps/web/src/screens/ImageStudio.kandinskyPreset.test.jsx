import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";

globalThis.IS_REACT_ACT_ENVIRONMENT = true;

vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path) =>
      path === "/api/v1/host-capabilities"
        ? { memoryGb: 64, memoryKind: "unified", platform: "macos" }
        : {},
    ),
  };
});

import { AppContext } from "../context/AppContext.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { openSettingsTab } from "./imageStudio/studioTestUtils.js";

const MODEL = {
  id: "z_image_turbo",
  name: "Z-Image Turbo",
  type: "image",
  family: "z-image",
  capabilities: ["text_to_image"],
  defaults: { resolution: "1024x1024", steps: 8, guidanceScale: 1.0, count: 1 },
  limits: {
    resolutions: ["1024x1024"],
    count: [1, 2],
    minDimension: 256,
    maxDimension: 2048,
    requiresDimensionsMultipleOf: 16,
  },
  ui: { label: "Z-Image Turbo" },
};

const KANDINSKY = {
  id: "kandinsky_imagesr_2",
  name: "Kandinsky ImageSR 2.0",
  type: "utility",
  family: "kandinsky-imagesr",
  installState: "installed",
};

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    createImageJob: vi.fn(async () => ({ id: "job-1" })),
    createPreset: vi.fn(async (payload) => ({ id: payload.id })),
    refinePrompt: vi.fn(),
    deleteAsset: vi.fn(),
    purgeAsset: vi.fn(),
    gpuOptions: [],
    imageModels: [MODEL],
    models: [MODEL, KANDINSKY],
    macCapabilities: { features: { imageUpscaleKandinskyImagesr: { supported: true } } },
    importAsset: vi.fn(),
    latestImageAssets: [],
    recentImageAssets: [],
    studioLaunch: null,
    imageLocalJobs: [],
    loras: [],
    jobAction: vi.fn(),
    rememberLocalGenerationJob: vi.fn(),
    setActiveView: vi.fn(),
    setPreviewAsset: vi.fn(),
    presets: [],
    requestedGpu: "",
    selectedAsset: null,
    setRequestedGpu: vi.fn(),
    ...overrides,
  };
}

describe("ImageStudio Kandinsky preset apply and None restore (SW-7282)", () => {
  let container;
  let root;

  beforeEach(() => {
    window.localStorage?.clear?.();
    const mounted = mountRoot();
    container = mounted.container;
    root = mounted.root;
  });

  afterEach(() => {
    unmountRoot(root, container);
  });

  async function render(context) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
  }

  const generateButton = () =>
    [...container.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith("Generate"));

  it("applies a preset with advanced Kandinsky controls and restores the prior controls on None", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-kandinsky-preset" }));
    const priorControls = { oneStepT: 0.15, overlap: 0.1, tileBatchSize: 2, tileSize: 1024 };
    const presetControls = { oneStepT: 0.21, overlap: 0.25, tileBatchSize: 1, tileSize: 1024 };
    const preset = {
      id: "kandinsky-raw-t",
      name: "Kandinsky Raw T",
      scope: "project",
      workflow: "text_to_image",
      modes: ["text_to_image"],
      model: MODEL.id,
      loras: [],
      defaults: {
        upscaleEnabled: true,
        upscaleFactor: 2,
        upscaleEngine: "kandinsky-imagesr",
        upscaleKandinsky: presetControls,
      },
    };

    await render(baseContext({
      createImageJob,
      presets: [preset],
      studioLaunch: {
        id: "launch-prior-kandinsky",
        view: "Image",
        recipe: {
          mode: "text_to_image",
          model: MODEL.id,
          prompt: "sunlit studio portrait",
          loras: [],
          normalizedSettings: {},
          rawAdapterSettings: {
            upscale: {
              enabled: true,
              factor: 2,
              engine: "kandinsky-imagesr",
              ...priorControls,
            },
          },
        },
      },
    }));

    // 1. Apply the preset carrying raw `oneStepT` + tiling controls.
    await openSettingsTab("Style");
    const presetChip = [...container.querySelectorAll(".preset-chips button")].find(
      (b) => b.textContent.includes("Kandinsky Raw T"),
    );
    expect(presetChip).toBeTruthy();
    await click(presetChip);
    await click(generateButton());

    const presetUpscale = createImageJob.mock.calls[0][0].upscale;
    expect(presetUpscale).toEqual({
      enabled: true,
      factor: 2,
      engine: "kandinsky-imagesr",
      oneStepT: 0.21,
      overlap: 0.25,
      tileBatchSize: 1,
      tileSize: 1024,
    });
    expect(presetUpscale.creativity).toBeUndefined();

    // 2. Select None: previous advanced Kandinsky controls are restored intact.
    const noneChip = [...container.querySelectorAll(".preset-chips button")].find(
      (b) => b.textContent.trim() === "None",
    );
    expect(noneChip).toBeTruthy();
    await click(noneChip);
    await click(generateButton());

    const restoredUpscale = createImageJob.mock.calls[1][0].upscale;
    expect(restoredUpscale).toEqual({
      enabled: true,
      factor: 2,
      engine: "kandinsky-imagesr",
      oneStepT: 0.15,
      overlap: 0.1,
      tileBatchSize: 2,
      tileSize: 1024,
    });
    expect(restoredUpscale.creativity).toBeUndefined();
  });
});
