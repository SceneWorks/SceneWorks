import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, imageSize, mountRoot, setImageSize, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";
import { evaluateModelDimensions } from "../resolutionOverride.js";
import { fixedStepsForModel } from "../samplerOptions.js";
import { MAX_USER_JOB_LORAS } from "../presetUtils.js";
import { appendPromptToken, insertPromptToken, referencePromptToken } from "../imageReferenceLimits.js";

// SW-7100 (feature SW-F363): MiniMax-H3-Image text-to-image in the advanced Image Studio, from the
// SHIPPED catalog entry — the published 16 MP presets plus their ~36 MP scalings up to a
// 9408 px edge, no Steps / Guidance / Negative prompt control, and the §IV.2 "MiniMax-H3-Image" attribution on the generation surface.

vi.mock("../api.js", async (importOriginal) => {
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

import { AppContext } from "../context/AppContext.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { assetsApi } from "../api/assetsResources.js";
import { trainingApi } from "../api/trainingResources.js";
import { openSettingsTab } from "./imageStudio/studioTestUtils.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const MANIFEST_PATH = resolve(HERE, "../../../../config/manifests/builtin.models.jsonc");
const manifestModels = JSON5.parse(readFileSync(MANIFEST_PATH, "utf8")).models;
const installed = (id) => ({
  ...manifestModels.find((model) => model.id === id),
  installState: "installed",
  usable: true,
});

const H3_IMAGE = installed("minimax_h3_image");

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
    imageModels: [H3_IMAGE],
    models: [H3_IMAGE],
    importAsset: vi.fn(),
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
    updateAssetStatus: vi.fn(),
    ...overrides,
  };
}

const labelled = (container, text) =>
  [...container.querySelectorAll("label")].find(
    (node) => node.querySelector("input, select, textarea") && node.firstChild?.textContent?.trim() === text,
  );
const field = (container, text) => labelled(container, text)?.querySelector("input, select, textarea");
const generateButton = () =>
  [...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate"));

function setTextarea(element, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
  setter.call(element, value);
  element.dispatchEvent(new window.Event("input", { bubbles: true }));
}

describe("ImageStudio — MiniMax-H3-Image (SW-7100)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(context) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  it("sizes up to its largest published preset and hides steps, guidance and negative prompt", async () => {
    await render(baseContext());
    // Ratio + megapixels, up to its declared 24 MP ceiling (`limits.maxPixels`); every published
    // shape is a standard ratio, so the menu adds none of its own.
    expect([...field(container, "Aspect").options].map((option) => option.value)).toEqual(
      ["1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "9:21", "21:9"],
    );
    expect(field(container, "Aspect").value).toBe("1:1");
    expect(imageSize(container)).toBe("2048x2048");
    expect(container.querySelector(".aspect-picker-limit").textContent).toBe("up to 24.00 MP on this model");
    // Typing past the ceiling clamps to 24 MP: 21:9 at its widest on H3's 32 px grid.
    await setImageSize(container, { ratio: "21:9", megapixels: 40 });
    expect(imageSize(container)).toBe("7648x3264");
    expect(container.querySelector(".studio-model-attribution")?.textContent).toBe(
      "Powered by MiniMax-H3-Image",
    );
    await openSettingsTab("Sampling");
    for (const absent of ["Steps", "Guidance", "Negative prompt", "Guidance interval"]) {
      expect(field(container, absent), absent).toBeUndefined();
    }
    expect(field(container, "Seed")).toBeTruthy();
    expect(field(container, "Width override").getAttribute("max")).toBe("9408");
  });

  it("sends a 6272x2688 text-to-image job with no steps, guidance or negative prompt", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-h3-image" }));
    await render(baseContext({ createImageJob }));
    await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a harbour at dawn"));
    // 6272x2688 is 21:9 at 16.078125 MP (the model card's native 21:9 preset).
    await setImageSize(container, { ratio: "21:9", megapixels: 16.078125 });
    expect(imageSize(container)).toBe("6272x2688");
    await openSettingsTab("Sampling");
    await act(async () => setInput(field(container, "Seed"), "11"));
    await click(generateButton());
    const request = createImageJob.mock.calls[0][0];
    expect(request).toMatchObject({
      model: "minimax_h3_image",
      mode: "text_to_image",
      width: 6272,
      height: 2688,
      negativePrompt: "",
    });
    expect(String(request.seed)).toBe("11");
    expect(request.advanced?.steps).toBeUndefined();
    expect(request.advanced?.guidanceScale).toBeUndefined();
  });
});

describe("ImageStudio — MiniMax-H3-Image sampler (SW-7106)", () => {
  let container;
  let root;
  const OTHER = installed("qwen_image_2_1_turbo");

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(context, { open = true } = {}) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
    if (open) await openSettingsTab("Sampling");
    await act(async () => {});
  }

  const samplerSelect = () => container.querySelector('select[aria-label="MiniMax-H3-Image sampler"]');

  it("sits in the Sampling tab's model-specific group, defaulting to LCM at 1.1 / 0.9 / 0", async () => {
    await render(baseContext(), { open: false });
    expect(samplerSelect()).toBeNull();
    await openSettingsTab("Sampling");
    expect(samplerSelect().closest(".studio-settings-group")?.textContent).toContain("For this model");
    expect(samplerSelect().value).toBe("lcm");
    expect([...samplerSelect().options].map((option) => option.textContent)).toEqual([
      "Euler (official)",
      "Euler ancestral",
      "LCM (stochastic re-noise)",
    ]);
    expect(field(container, "Noise scale start").value).toBe("1.1");
    expect(field(container, "Noise scale end").value).toBe("0.9");
    expect(field(container, "Noise clip (std, 0 = off)").value).toBe("0");
  });

  it("sends the default LCM block 1.1 / 0.9 / 0 with a new job", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-h3-default" }));
    await render(baseContext({ createImageJob }));
    await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a harbour at dawn"));
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].advanced.h3ImageSampler).toEqual({
      sampler: "lcm",
      sNoise: 1.1,
      sNoiseEnd: 0.9,
      noiseClipStd: 0,
    });
  });

  it("replays an old job recorded without the block as Euler", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-h3-old" }));
    await render(baseContext({
      createImageJob,
      studioLaunch: { id: "reuse-old", view: "Image", recipe: { mode: "text_to_image", model: H3_IMAGE.id, prompt: "a cup", loras: [], normalizedSettings: {}, rawAdapterSettings: {} } },
    }));
    expect(samplerSelect().value).toBe("euler");
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].advanced.h3ImageSampler).toEqual({ sampler: "euler" });
  });

  it("reveals the LCM fields at their defaults and sends the block with the job", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-h3-lcm" }));
    await render(baseContext({ createImageJob }));
    expect(field(container, "Noise scale start").value).toBe("1.1");
    expect(field(container, "Noise scale end").value).toBe("0.9");
    expect(field(container, "Noise clip (std, 0 = off)").value).toBe("0");
    await act(async () => setInput(field(container, "Noise clip (std, 0 = off)"), "1.5"));
    await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a harbour at dawn"));
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].advanced.h3ImageSampler).toEqual({
      sampler: "lcm",
      sNoise: 1.1,
      sNoiseEnd: 0.9,
      noiseClipStd: 1.5,
    });
  });

  it("sends Euler explicitly and refuses an out-of-range LCM value before submitting", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-h3" }));
    await render(baseContext({ createImageJob }));
    await act(async () => setSelect(samplerSelect(), "euler"));
    await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a harbour at dawn"));
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].advanced.h3ImageSampler).toEqual({ sampler: "euler" });
    await act(async () => setSelect(samplerSelect(), "lcm"));
    await act(async () => setInput(field(container, "Noise scale start"), "0"));
    expect(container.textContent).toContain("Noise scale start must be between 0.01 and 2.");
    await click(generateButton());
    expect(createImageJob).toHaveBeenCalledTimes(1);
  });

  it("saves LCM 1.1 / 0.9 / 0 in a recipe preset and restores it intact", async () => {
    const buttonWithText = (text) => [...container.querySelectorAll("button")].find((b) => b.textContent.includes(text));
    const context = baseContext({ createImageJob: vi.fn(async () => ({ id: "job-h3-preset" })) });
    await render(context, { open: false });
    await openSettingsTab("Style");
    await act(async () => setInput(container.querySelector('input[aria-label="Preset name"]'), "H3 LCM"));
    await click(buttonWithText("Save as preset"));
    await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find((b) => b.textContent.includes("This project")));
    const preset = context.createPreset.mock.calls[0][0];
    const lcm = { sampler: "lcm", sNoise: 1.1, sNoiseEnd: 0.9, noiseClipStd: 0 };
    expect(preset.defaults.h3ImageSampler).toEqual(lcm);

    // The saved preset is selected; deselect it and move to Euler, then apply it again: every LCM
    // field comes back exactly.
    await render({ ...context, presets: [preset] }, { open: false });
    await click([...container.querySelectorAll(".preset-chips button")].find((b) => b.textContent === "None"));
    await openSettingsTab("Sampling");
    await act(async () => setSelect(samplerSelect(), "euler"));
    expect(field(container, "Noise scale start")).toBeUndefined();
    await openSettingsTab("Style");
    await click(buttonWithText("H3 LCM"));
    await openSettingsTab("Sampling");
    expect(samplerSelect().value).toBe("lcm");
    expect(field(container, "Noise scale start").value).toBe("1.1");
    expect(field(container, "Noise scale end").value).toBe("0.9");
    expect(field(container, "Noise clip (std, 0 = off)").value).toBe("0");
    await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a harbour at dawn"));
    await click(generateButton());
    expect(context.createImageJob.mock.calls.at(-1)[0].advanced.h3ImageSampler).toEqual(lcm);
  });

  it("restores the sampler from a gallery recipe (reuse settings)", async () => {
    const lcm = { sampler: "lcm", sNoise: 1.3, sNoiseEnd: 0.5, noiseClipStd: 2 };
    const createImageJob = vi.fn(async () => ({ id: "job-h3-reuse" }));
    await render(baseContext({
      createImageJob,
      studioLaunch: { id: "reuse", view: "Image", recipe: { mode: "text_to_image", model: H3_IMAGE.id, prompt: "a cup", loras: [], normalizedSettings: {}, rawAdapterSettings: { h3ImageSampler: lcm } } },
    }));
    expect(samplerSelect().value).toBe("lcm");
    expect(field(container, "Noise scale start").value).toBe("1.3");
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].advanced.h3ImageSampler).toEqual(lcm);
  });

  it("is hidden for every other model", async () => {
    await render(baseContext({ imageModels: [OTHER], models: [OTHER] }));
    expect(samplerSelect()).toBeNull();
    expect(field(container, "Noise scale start")).toBeUndefined();
  });
});

describe("MiniMax-H3-Image geometry and steps are this model's alone (SW-7100)", () => {
  const other = installed("qwen_image_2_1_turbo");
  const plain = { id: "plain", limits: { resolutions: ["1024x1024"] } };

  it("accepts a 6272 px edge for H3-Image and refuses it for other models", () => {
    const at = (model) =>
      evaluateModelDimensions({ model, resolution: "1024x1024", widthOverride: "6272", heightOverride: "2688" });
    expect(at(H3_IMAGE).invalid).toBe(false);
    expect(at(other).invalid).toBe(true);
    expect(at(plain).invalid).toBe(true);
    expect(at(plain).constraints.max).toBe(4096);
  });

  it("fixes steps only where hardMinSteps equals hardMaxSteps", () => {
    expect(fixedStepsForModel(H3_IMAGE)).toBe(6);
    const fixed = manifestModels.filter((model) => fixedStepsForModel(model) != null).map((model) => model.id);
    expect(fixed).toEqual(["minimax_h3_image"]);
    expect(fixedStepsForModel(other)).toBeNull();
    expect(fixedStepsForModel({ limits: { hardMaxSteps: 100000 } })).toBeNull();
  });
});

// SW-7101: the edit — up to sixteen ordered references, each named `<Picture N>` in the prompt by an
// Insert action — and H3-Image LoRAs (never H3's) up to the LoRA limit, from the SHIPPED entry.
describe("ImageStudio — MiniMax-H3-Image edit and LoRAs (SW-7101)", () => {
  let container;
  let root;
  const REFS = Array.from({ length: 17 }, (_, index) => ({
    id: `ref-${index}`,
    projectId: "project_1",
    type: "image",
    displayName: `Ref ${index}`,
    status: {},
  }));
  const lora = (name, family) => ({
    id: name.toLowerCase().replaceAll(" ", "_"),
    name,
    family,
    scope: "global",
  });

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(context) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  const pick = async (count) => {
    await click(
      [...document.body.querySelectorAll(".asset-picker-head button")].find((button) =>
        ["Select images", "Edit references"].includes(button.textContent),
      ),
    );
    const dialog = document.body.querySelector('[role="dialog"]');
    const cards = [...dialog.querySelectorAll(".asset-picker-card")];
    for (const card of cards) {
      if (card.classList.contains("selected")) await click(card);
    }
    for (const card of cards.slice(0, count)) await click(card);
    await click([...dialog.querySelectorAll("button")].find((button) => button.textContent === "Use Selection"));
  };

  it.each(["Character", "Dataset"])("submits a %s reference without creating a Workspace Asset", async (source) => {
    const id = source === "Dataset" ? "dataset-item:portraits:edited" : "character-portrait";
    const portrait = { id, projectId: "project_1", type: "image", displayName: "Saved portrait", origin: source === "Dataset" ? "dataset_source" : "character_studio", datasetOwned: source === "Dataset" };
    const context = baseContext({
      assets: source === "Character" ? [portrait] : [],
      characters: [{ id: "person", name: "Person", references: [{ assetId: id }] }],
    });
    vi.spyOn(trainingApi, "datasets").mockResolvedValue([{ id: "portraits", name: "Portraits" }]);
    vi.spyOn(trainingApi, "dataset").mockResolvedValue({ id: "portraits", items: [{ id: "edited", path: "images/edited.png", displayName: "Saved portrait" }] });
    const lookup = vi.spyOn(assetsApi, "item").mockResolvedValue(portrait);
    try {
      await render(context);
      await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "Change the background"));
      await click([...document.body.querySelectorAll(".mode-tabs button")].find((button) => button.textContent === "Edit"));
      await click([...document.body.querySelectorAll(".asset-picker-head button")].find((button) => button.textContent === "Select images"));
      await click([...document.body.querySelectorAll('[role="tab"]')].find((button) => button.textContent.startsWith(source)));
      await vi.waitFor(async () => {
        await act(async () => {});
        expect(document.body.querySelectorAll(".asset-picker-card")).toHaveLength(1);
      });
      await click(document.body.querySelector(".asset-picker-card"));
      await click([...document.body.querySelectorAll("button")].find((button) => button.textContent === "Use Selection"));
      await vi.waitFor(async () => {
        await act(async () => {});
        expect(container.querySelector(".ordered-reference small").title).toBe(id);
        expect(container.querySelector(".ordered-reference strong").textContent).toBe("Saved portrait");
      });
      expect(context.importAsset).not.toHaveBeenCalled();
      expect(context.assets).toHaveLength(source === "Character" ? 1 : 0);
      if (source === "Dataset") expect(lookup).toHaveBeenCalled();
      await click(generateButton());
      expect(context.createImageJob.mock.calls[0][0]).toMatchObject({ mode: "edit_image", referenceAssetIds: [id] });
    } finally {
      vi.restoreAllMocks();
    }
  });

  it("takes sixteen ordered references, inserts <Picture N>, and submits an edit with the sampler", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-h3-edit" }));
    await render(baseContext({ assets: REFS, createImageJob }));
    await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "Put the hat from"));
    await click([...document.body.querySelectorAll(".mode-tabs button")].find((b) => b.textContent === "Edit"));
    expect(container.textContent).toContain("Reference images (up to 16, in order)");

    await pick(17);
    expect(container.textContent).toContain("takes up to 16 reference images, but this request supplies 17.");
    expect(generateButton().disabled).toBe(true);

    await pick(16);
    expect(container.querySelectorAll(".ordered-reference")).toHaveLength(16);
    // Each image and the controls that act on it are ONE card: no second list of the same images.
    expect(container.querySelector(".studio-inputs .asset-preview-chips")).toBeNull();
    const second = container.querySelectorAll(".ordered-reference")[1];
    expect(second.querySelector(".ordered-reference-thumb")).toBeTruthy();
    expect(second.querySelector("strong").textContent).toBe("Ref 1");
    expect([...second.querySelectorAll("button")].map((button) => button.getAttribute("aria-label"))).toEqual([
      "Move Image 2 earlier", "Move Image 2 later", "Remove Image 2", "Insert <Picture 2> into the prompt",
    ]);
    expect(container.textContent).not.toContain("takes up to 16 reference images");
    const insert = (token) => container.querySelector(`button[aria-label="Insert ${token} into the prompt"]`);
    expect(insert("<Picture 16>")).toBeTruthy();
    await click(insert("<Picture 2>"));
    await click(insert("<Picture 1>"));
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(
      "Put the hat from <Picture 2> <Picture 1>",
    );
    // Once the user has placed a caret in the prompt, a token lands THERE, not at the end.
    const promptBox = container.querySelector('textarea[aria-label="Prompt"]');
    await act(async () => {
      promptBox.focus();
      promptBox.setSelectionRange("Put the hat".length, "Put the hat".length);
    });
    await click(insert("<Picture 3>"));
    expect(promptBox.value).toBe("Put the hat <Picture 3> from <Picture 2> <Picture 1>");

    // Every reference row is removable; the rest renumber and the request shrinks with them.
    await click(container.querySelector('button[aria-label="Remove Image 16"]'));
    await click(container.querySelector('button[aria-label="Remove Image 1"]'));
    expect(container.querySelectorAll(".ordered-reference")).toHaveLength(14);
    expect(insert("<Picture 15>")).toBeNull();

    // Edit inherits the t2i sampler surface: LCM 1.1 / 0.9 by default, no steps / guidance / negative.
    await openSettingsTab("Sampling");
    expect(container.querySelector('select[aria-label="MiniMax-H3-Image sampler"]').value).toBe("lcm");
    for (const absent of ["Steps", "Guidance", "Negative prompt"]) {
      expect(field(container, absent), absent).toBeUndefined();
    }
    await click(generateButton());
    const request = createImageJob.mock.calls[0][0];
    expect(request).toMatchObject({ model: "minimax_h3_image", mode: "edit_image" });
    expect(request.referenceAssetIds).toEqual(REFS.slice(1, 15).map((ref) => ref.id));
    expect(request.advanced.h3ImageSampler).toEqual({ sampler: "lcm", sNoise: 1.1, sNoiseEnd: 0.9, noiseClipStd: 0 });
    expect(request.advanced?.steps).toBeUndefined();
    expect(request.advanced?.guidanceScale).toBeUndefined();
  });

  it("offers H3-Image LoRAs up to the LoRA limit and never MiniMax-H3's", async () => {
    const imageLoras = Array.from({ length: MAX_USER_JOB_LORAS + 1 }, (_, index) =>
      lora(`H3 Image Style ${index}`, "minimax-h3-image"),
    );
    const builtins = [0, 1].map((index) => ({ ...lora(`Builtin Image Adapter ${index}`, "minimax-h3-image"), scope: "builtin" }));
    const createImageJob = vi.fn(async () => ({ id: "job-h3-loras" }));
    await render(baseContext({ createImageJob, loras: [...imageLoras, ...builtins, lora("MiniMax-H3 Turbo", "minimax-h3")] }));
    await openSettingsTab("LoRAs");
    const openPicker = () => click([...document.body.querySelectorAll("button")].find((b) => b.textContent === "Add LoRA"));
    const row = (name) => [...document.body.querySelectorAll(".lora-pick-row")].find((b) => b.textContent.includes(name));
    await openPicker();
    expect(row("MiniMax-H3 Turbo"), "an H3 video LoRA is never offered for H3-Image").toBeUndefined();
    for (let index = 0; index < MAX_USER_JOB_LORAS; index += 1) {
      if (index > 0) await openPicker();
      await click(row(`H3 Image Style ${index}`));
    }
    await openPicker();
    expect(row(`H3 Image Style ${MAX_USER_JOB_LORAS}`).disabled).toBe(true);
    expect(row("Builtin Image Adapter 0").disabled).toBe(false);
    await click(row("Builtin Image Adapter 0"));
    await openPicker();
    expect(row("Builtin Image Adapter 1").disabled).toBe(true);
    await act(async () => setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a harbour at dawn"));
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].loras.map((entry) => entry.id)).toEqual(
      [...imageLoras.slice(0, MAX_USER_JOB_LORAS), builtins[0]].map((entry) => entry.id),
    );
  });
});

describe("<Picture N> tokens are the H3-Image family's alone (SW-7101)", () => {
  it("names H3-Image references 1-based and no other model's", () => {
    expect(referencePromptToken(H3_IMAGE, 0)).toBe("<Picture 1>");
    expect(referencePromptToken(H3_IMAGE, 15)).toBe("<Picture 16>");
    expect(referencePromptToken({ ...H3_IMAGE, id: "my_h3_image_finetune" }, 1)).toBe("<Picture 2>");
    expect(referencePromptToken(installed("qwen_image_2_1"), 0)).toBeNull();
    expect(referencePromptToken({ family: "minimax-h3" }, 0)).toBeNull();
    expect(referencePromptToken(H3_IMAGE, -1)).toBeNull();
  });

  it("inserts a token at the selection, padding it from adjacent words", () => {
    const at = (start, end = start) => ({ start, end });
    expect(insertPromptToken("hat from", "<Picture 1>", at(3))).toEqual({
      prompt: "hat <Picture 1> from", caret: "hat <Picture 1>".length,
    });
    expect(insertPromptToken("put X here", "<Picture 2>", at(4, 5))).toEqual({
      prompt: "put <Picture 2> here", caret: "put <Picture 2>".length,
    });
    expect(insertPromptToken("tail", "<Picture 1>", at(0)).prompt).toBe("<Picture 1> tail");
    expect(insertPromptToken("head", "<Picture 1>", at(99)).prompt).toBe("head <Picture 1>");
    expect(insertPromptToken("", "<Picture 1>", at(0)).prompt).toBe("<Picture 1>");
    // No caret placed yet: append, exactly as before.
    expect(insertPromptToken("the hat from  ", "<Picture 2>", null)).toEqual({
      prompt: "the hat from <Picture 2>", caret: "the hat from <Picture 2>".length,
    });
  });

  it("appends a token with one separating space", () => {
    expect(appendPromptToken("", "<Picture 1>")).toBe("<Picture 1>");
    expect(appendPromptToken("the hat from  ", "<Picture 2>")).toBe("the hat from <Picture 2>");
  });
});
