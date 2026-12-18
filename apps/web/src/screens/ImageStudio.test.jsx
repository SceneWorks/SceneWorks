import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, imageSize, mountRoot, setFileInput, setImageSize, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";

// Pose loaders fetch best-effort on mount; stub the API so render never touches
// the network. The studio's own mutations go through context fns, not apiFetch.
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async () => ({})),
  };
});
vi.mock("../portableValidation.js", async (importOriginal) => ({
  ...await importOriginal(),
  validatePortableRequest: vi.fn(async () => ({ state: "valid" })),
  validatePortableRequestNow: vi.fn(() => ({ state: "server-required" })),
}));

import { AppContext } from "../context/AppContext.js";
import { apiFetch } from "../api.js";
import { CREATE_JOB_DEFINITIONS, makeCreateJob } from "../createJob.js";
import { BATCH_SUBMISSION_CONCURRENCY } from "../batchOps.js";
import { createModelLibraryGate, setModelLibraryHandler, MODEL_LIBRARY_UNAVAILABLE_CODE } from "../modelLibrary.js";
import {
  buildStructuredPromptRecipe,
  parseMagicPromptCaption,
  serializeCaption,
} from "../ideogramCaption.js";
import { MAX_LISTED_JOBS, PROMPT_REFINE_MODEL_ID, VISION_CAPTION_MODEL_ID } from "../constants.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { generateButton as studioGenerateButton, openPromptTool, openSettingsTab, promptToolButton } from "./imageStudio/studioTestUtils.js";

const Z_IMAGE = {
  id: "z_image_turbo",
  name: "Z Image Turbo",
  type: "image",
  family: "z-image",
  capabilities: ["text_to_image"],
  defaults: { resolution: "1024x1024" },
  limits: { resolutions: ["1024x1024", "1536x1024"] },
  loraCompatibility: {},
  ui: {},
};

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    createImageJob: vi.fn(),
    createPreset: vi.fn(async (payload) => ({ id: payload.id })),
    refinePrompt: vi.fn(),
    deleteAsset: vi.fn(),
    purgeAsset: vi.fn(),
    gpuOptions: [],
    imageModels: [Z_IMAGE],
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
    updateAssetStatus: vi.fn(),
    ...overrides,
  };
}

// Save-as-preset is an inline pair in the style-preset row (sc-15372): the dropdown opens a
// scope menu, and picking a scope both sets it and fires the save.
const saveButton = (container) =>
  [...container.querySelectorAll("button")].find((b) => b.textContent.includes("Save as preset"));
const nameInput = (container) => container.querySelector('input[aria-label="Preset name"]');
const saveWithScope = async (container, scopeLabel) => {
  await click(saveButton(container));
  await click(
    [...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find((b) =>
      b.textContent.includes(scopeLabel),
    ),
  );
};
const field = (container, labelText) => {
  const label = [...container.querySelectorAll("label")].find((node) =>
    node.textContent.trim().startsWith(labelText),
  );
  return label?.querySelector("input, select");
};
const clickReadyGenerate = async (button) => {
  await vi.waitFor(() => expect(button().disabled).toBe(false));
  await click(button());
};

describe("ImageStudio Save as Preset", () => {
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
    await act(async () => {}); // flush mount effects (pose loaders, etc.)
  }

  it("opens a launched prompt batch in Batch mode with one prompt per image (SW-7085)", async () => {
    const blocks = [
      "[3:4]\nDescription: A woman, {{woman_1}}, stands.\nStyle: 1960s print",
      "[16:9]\nDescription: A man, {{man_1}}, sits.\nLighting: Window light",
    ];
    await render(baseContext({
      studioLaunch: {
        id: "batch-launch",
        view: "Image",
        promptBatch: {
          id: "film_prints_prompts",
          name: "Film prints prompts",
          scope: "global",
          prompts: blocks,
          variables: [{ key: "woman_1", values: [] }, { key: "man_1", values: [] }],
        },
      },
    }));
    expect(container.querySelector(".batch-toggle")?.getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector("textarea.batch-prompts")?.value).toBe(blocks.join("\n---\n"));
    expect(container.textContent).toContain("2 prompts");
  });

  it("keeps a launched batch of ONE multi-line prompt as one prompt (SW-7085 review)", async () => {
    // A one-image dataset (or a run canceled after one image) saves a single block.
    const block = "[3:4]\nDescription: A woman, {{woman_1}}, stands.\nStyle: 1960s print\nLighting: Window light";
    await render(baseContext({
      studioLaunch: {
        id: "single-batch-launch",
        view: "Image",
        promptBatch: {
          id: "one_print_prompts",
          name: "One print prompts",
          scope: "global",
          prompts: [block],
          variables: [{ key: "woman_1", values: [] }],
        },
      },
    }));
    expect(container.querySelector("textarea.batch-prompts")?.value).toBe(`${block}\n---`);
    expect(container.textContent).toContain("1 prompt");
    expect(container.textContent).not.toContain("4 prompts");
  });

  // A [W:H] directive takes that exact shape at the Megapixels selector's value (its ceiling here is
  // the 1408x2048 preset's 2.75 MP, inside the 768..2048 preset sides), not the nearest preset
  // bucket. [16:9] is bound by the 2048 edge; an exact [WxH] stays exact.
  it("previews and submits ratio batches at the selected megapixels", async () => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true,
      batchPromptsText: "[10:8] first prompt\n[16:9] second prompt\n[832x1216] exact prompt\n[3:4] large portrait",
    }));
    let sequence = 0;
    const createImageJob = vi.fn(async () => ({ id: `ratio-${sequence++}` }));
    const studioContext = () => baseContext({ createImageJob, imageModels: [{ ...Z_IMAGE, limits: {
      resolutions: ["1024x1024", "1280x1024", "1600x1280", "1920x1080", "768x1024", "896x1152", "1408x2048"],
    } }] });
    await render(studioContext());
    // The studio opens at 1024x1024, so ratios start at 1 MP.
    const previewSize = () => container.querySelector(".batch-preview-res")?.textContent;
    expect(previewSize()).toBe("1144×912");
    await setImageSize(container, { megapixels: 2.75 });
    expect(previewSize()).toBe("1896×1520");
    // A wide Aspect cannot reach 2.75 MP inside the 2048 edge (2048x1152 is 2.25 MP), but the
    // selector still reads 2.75 and the batch follows it — also after leaving and reopening the tab.
    await setImageSize(container, { ratio: "16:9" });
    expect(imageSize(container)).toBe("2048x1152");
    await openSettingsTab("Sampling");
    await openSettingsTab("Model & output");
    expect(field(container, "Megapixels").value).toBe("2.75");
    expect(previewSize()).toBe("1896×1520");
    // Leaving and reopening the studio restores the same request, not the capped 2.25 MP.
    await act(async () => root.render(null));
    await render(studioContext());
    expect(imageSize(container)).toBe("2048x1152");
    expect(field(container, "Megapixels").value).toBe("2.75");
    expect(previewSize()).toBe("1896×1520");
    expect(container.querySelector(".batch-preview-text")?.textContent).toBe("first prompt");
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(4));
    expect(createImageJob.mock.calls.map(([payload]) => [payload.prompt, payload.width, payload.height]))
      .toEqual([["first prompt", 1896, 1520], ["second prompt", 2048, 1152], ["exact prompt", 832, 1216], ["large portrait", 1464, 1960]]);
  });

  it("queues batch image tags, saves them, and clears them for an older saved batch", async () => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "one\ntwo",
    }));
    const createImageJob = vi.fn(async () => ({ id: `tagged-${createImageJob.mock.calls.length}` }));
    const createPromptBatch = vi.fn(async () => ({ id: "tagged" }));
    await render(baseContext({ createImageJob, createPromptBatch, promptBatches: [
      { id: "old", name: "Older batch", scope: "global", prompts: ["old prompt"], variables: [] },
    ] }));
    await act(async () => {
      setInput(container.querySelector('input[aria-label="Batch image tags"]'), " Portrait, reference, portrait, ");
      setInput(container.querySelector('input[aria-label="Batch name"]'), "Tagged batch");
    });
    await click([...container.querySelectorAll(".batch-save button")].find((button) => button.textContent.includes("Save")));
    expect(createPromptBatch).toHaveBeenCalledWith(expect.objectContaining({ tags: ["portrait", "reference"] }));
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(2));
    for (const [payload] of createImageJob.mock.calls) expect(payload.tags).toEqual(["portrait", "reference"]);
    expect(JSON.parse(window.localStorage.getItem("sceneworks-studio-image-project_1")).batchTagsText)
      .toBe(" Portrait, reference, portrait, ");
    await click(container.querySelector(".batch-list-load"));
    expect(container.querySelector('input[aria-label="Batch image tags"]').value).toBe("");
  });

  it("preserves imported tags containing commas and quotes through saving and generation", async () => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true,
    }));
    const tags = ["red, wavy", 'say "hello"', "reference"];
    const imported = JSON.stringify({ name: "Quoted tags", prompts: ["one", "two"], variables: [], tags });
    const createImageJob = vi.fn(async () => ({ id: `quoted-${createImageJob.mock.calls.length}` }));
    const createPromptBatch = vi.fn(async () => ({ id: "quoted" }));
    await render(baseContext({ createImageJob, createPromptBatch }));
    const file = new File([imported], "batch.json", { type: "application/json" });
    file.text = async () => imported;
    await act(async () => setFileInput(container.querySelector(".batch-file-input"), [file]));
    // Import loads its file layer on first use (BatchPromptPanel), so the tags land after that load.
    await vi.waitFor(() => expect(container.querySelector(".batch-tags").value).toBe('"red, wavy", "say ""hello""", reference'));
    await click([...container.querySelectorAll(".batch-save button")].find((button) => button.textContent.includes("Save")));
    expect(createPromptBatch).toHaveBeenCalledWith(expect.objectContaining({ tags }));
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(2));
    for (const [payload] of createImageJob.mock.calls) expect(payload.tags).toEqual(tags);
  });

  // The settings tab strip belongs INSIDE the work-panel, not floating beneath it: the Purpose
  // zone is one elevated card (sc-10476 / sc-10490). It is the panel's LAST child — it bleeds to
  // the panel's edges and rounds its bottom corners — and the old Advanced disclosure is gone.
  it("nests the settings tab strip inside the work-panel as its last child", async () => {
    await render(baseContext());

    const strip = document.body.querySelector(".work-panel .image-settings-tabs");
    expect(strip).toBeTruthy();
    expect(strip.parentElement.lastElementChild).toBe(strip);
    expect(document.body.querySelector(".studio-shell > .image-settings-tabs")).toBeNull();
    expect(document.body.querySelector(".advanced-section")).toBeNull();
  });

  // The settings panels are a 4-column grid, so a bare hint span is a grid ITEM: it eats a
  // cell and shifts every control after it into the wrong column (sc-10493). Hints belong
  // inside the <label> they describe.
  it("puts no bare hint spans in the settings grids", async () => {
    await render(baseContext());
    for (const tab of ["Model & output", "Sampling", "Upscale & finish"]) {
      await openSettingsTab(tab);
      expect(document.body.querySelector(".image-settings-tabs .studio-grid > span.field-hint"), tab).toBeNull();
    }
    expect(document.body.textContent).not.toContain("Custom size overrides the Aspect dropdown");
  });

  it("normalizes a retired style-variations launch into the live Text mode", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({
      createImageJob,
      selectedAsset: { id: "asset-1", type: "image", name: "Legacy render" },
      studioLaunch: {
        id: "legacy-style-launch",
        view: "Image",
        assetId: "asset-1",
        mode: "style_variations",
      },
    }));

    const textTab = [...container.querySelectorAll(".mode-tabs button")]
      .find((button) => button.textContent === "Text");
    expect(textTab?.getAttribute("aria-selected")).toBe("true");

    await click([...container.querySelectorAll("button")]
      .find((button) => button.textContent.startsWith("Generate")));
    expect(createImageJob.mock.calls[0][0].mode).toBe("text_to_image");
  });

  it("snapshots the current config into a preset payload without the seed", async () => {
    const context = baseContext();
    await render(context);

    await openSettingsTab("Style");
    const input = nameInput(container);
    expect(input).toBeTruthy();
    await act(async () => setInput(input, "Atrium Look"));
    await saveWithScope(container, "This project");

    expect(context.createPreset).toHaveBeenCalledTimes(1);
    const payload = context.createPreset.mock.calls[0][0];
    expect(payload).toMatchObject({
      id: "atrium_look",
      name: "Atrium Look",
      scope: "project",
      workflow: "text_to_image",
      model: "z_image_turbo",
    });
    // The literal prompt rides in defaults; the seed never does.
    expect(payload.defaults.prompt).toBe("A cinematic frame of a neon street at midnight");
    expect(payload.defaults).not.toHaveProperty("seed");
    expect(container.textContent).toContain('Saved "Atrium Look" to this project.');
  });

  it("blocks a duplicate name client-side before calling the API", async () => {
    const context = baseContext({
      presets: [
        {
          id: "atrium_look",
          name: "Atrium Look",
          scope: "project",
          workflow: "text_to_image",
          model: "z_image_turbo",
          modes: ["text_to_image", "character_image"],
        },
      ],
    });
    await render(context);

    await openSettingsTab("Style");
    await act(async () => setInput(nameInput(container), "Atrium Look"));
    await saveWithScope(container, "This project");

    expect(context.createPreset).not.toHaveBeenCalled();
    expect(container.textContent).toContain("already exists");
  });

  it("normalizes a rejected preset creation into a safe error message", async () => {
    const context = baseContext({ createPreset: vi.fn(() => Promise.reject({ message: { detail: "not renderable" } })) });
    await render(context);

    await openSettingsTab("Style");
    await act(async () => setInput(nameInput(container), "Unavailable preset"));
    await saveWithScope(container, "This project");

    expect(container.textContent).toContain("Could not save this preset.");
  });
});

describe("Image Studio batch cardinality admission", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    vi.mocked(apiFetch).mockReset().mockResolvedValue({});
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

  it("confirms an enormous batch from cardinality without materializing its combinations", async () => {
    const values = Array.from({ length: 10 }, (_, index) => String(index));
    const keys = ["a", "b", "c", "d", "e", "f", "g"];
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        model: Z_IMAGE.id,
        batchMode: true,
        batchPromptsText: keys.map((key) => `{{${key}}}`).join(" "),
        batchVariableValues: Object.fromEntries(keys.map((key) => [key, values])),
      }),
    );
    const createImageJob = vi.fn();
    await render(baseContext({ createImageJob }));

    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));

    expect(container.querySelector(".batch-confirm")?.textContent).toContain("Queue 40000000 images");
    // SW-7479: focus moves to the confirmation (the shared BatchConfirm) when it opens.
    expect(document.activeElement).toBe(container.querySelector('.batch-confirm[role="alertdialog"][aria-label="Confirm a large batch"]'));
    expect(createImageJob).not.toHaveBeenCalled();
  });

  // Hold the first submission window so a ten-million-item run cannot walk the whole product.
  function heldJobs() {
    const pending = [];
    const createImageJob = vi.fn(() => new Promise((resolve) => pending.push(resolve)));
    const release = () => pending.splice(0).forEach((resolve, index) => resolve({ id: `held-${index}`, status: "queued" }));
    return { createImageJob, release };
  }

  it("runs a styled high-cardinality batch with over-cap prompts shortened, not stopped", async () => {
    const values = Array.from({ length: 10 }, (_, index) => String(index));
    const keys = ["a", "b", "c", "d", "e", "f", "g"];
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        model: Z_IMAGE.id,
        count: 1,
        styleId: "ghibli-style",
        batchMode: true,
        batchPromptsText: `${"x".repeat(3600)} ${keys.map((key) => `{{${key}}}`).join(" ")}`,
        batchVariableValues: Object.fromEntries(keys.map((key) => [key, values])),
      }),
    );
    const { createImageJob, release } = heldJobs();
    await render(baseContext({ createImageJob }));

    const note = [...container.querySelectorAll(".batch-hint")].find((node) => node.textContent.includes("end cut off"));
    expect(note?.textContent).toMatch(/^Batch items 1, 2, 3, 4, 5, 6, 7, 8 and \d+ more are longer than/);
    expect(container.querySelector(".batch-warning")).toBeNull();

    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    expect(container.querySelector(".batch-confirm")?.textContent).toContain("Queue 10000000 images");
    await click(container.querySelector(".batch-confirm .prompt-cta"));

    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(BATCH_SUBMISSION_CONCURRENCY));
    expect(createImageJob.mock.calls.every(([request]) => [...request.prompt].length <= 4000)).toBe(true);
    await click(container.querySelector(".batch-run-progress button"));
    await act(async () => release());
    await vi.waitFor(() => expect(container.querySelector(".batch-run-progress")?.textContent).toContain("/10000000 done"));
    expect(createImageJob).toHaveBeenCalledTimes(BATCH_SUBMISSION_CONCURRENCY);
  });

  it("keeps a confirmed styled Cartesian run cancelable", async () => {
    const values = Array.from({ length: 10 }, (_, index) => String(index));
    const keys = ["a", "b", "c", "d", "e", "f", "g"];
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        model: Z_IMAGE.id,
        count: 1,
        styleId: "ghibli-style",
        batchMode: true,
        batchPromptsText: `under budget ${keys.map((key) => `{{${key}}}`).join(" ")}`,
        batchVariableValues: Object.fromEntries(keys.map((key) => [key, values])),
      }),
    );
    const { createImageJob, release } = heldJobs();
    await render(baseContext({ createImageJob }));

    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await click(container.querySelector(".batch-confirm .prompt-cta"));

    await vi.waitFor(() => expect(container.querySelector(".batch-run-progress")?.textContent).toContain("Processed 0/10000000"));
    expect(container.querySelector(".batch-run-progress button")?.textContent).toBe("Stop");
    await click(container.querySelector(".batch-run-progress button"));
    await act(async () => release());
    await vi.waitFor(() => expect(container.querySelector(".batch-run-progress")?.textContent).toContain("/10000000 done"));
    expect(createImageJob.mock.calls.length).toBeLessThanOrEqual(BATCH_SUBMISSION_CONCURRENCY);
  });

  it("abandons a confirmed run on project switch", async () => {
    const values = Array.from({ length: 10 }, (_, index) => String(index));
    const keys = ["a", "b", "c", "d", "e", "f", "g"];
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, styleId: "ghibli-style", batchMode: true,
      batchPromptsText: keys.map((key) => `{{${key}}}`).join(" "),
      batchVariableValues: Object.fromEntries(keys.map((key) => [key, values])),
    }));
    const { createImageJob, release } = heldJobs();
    const context = baseContext({ createImageJob });
    await render(context);
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await click(container.querySelector(".batch-confirm .prompt-cta"));
    await render({ ...context, activeProject: { id: "project_2", name: "Other" } });
    await act(async () => release());
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 10)); });
    expect(createImageJob.mock.calls.length).toBeLessThanOrEqual(BATCH_SUBMISSION_CONCURRENCY);
    expect(container.querySelector(".batch-run-progress")).toBeNull();
  });

  // The in-flight window must not throttle an ordinary confirmed run: every resolved
  // prompt queues the moment the run is confirmed, instead of trickling in as earlier
  // jobs settle (which used to leave the tail of a 250-image batch unqueued until the
  // first 100 images had finished).
  it("queues a confirmed run in full without draining the in-flight window first", async () => {
    const values = Array.from({ length: 101 }, (_, index) => String(index));
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        model: Z_IMAGE.id,
        count: 1,
        batchMode: true,
        batchPromptsText: "{{value}}",
        batchVariableValues: { value: values },
      }),
    );
    let sequence = 0;
    const createImageJob = vi.fn(async () => ({ id: `batch-${sequence++}` }));
    await render(baseContext({ createImageJob }));

    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await click(container.querySelector(".batch-confirm .prompt-cta"));

    // Every prompt posted, not just the first windowful: the run is finished submitting
    // with all 101 jobs queued and none of them done yet.
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(101));
    expect(container.querySelector(".batch-run-progress")?.textContent).toContain("0/101 done");
  });

  it("shows first and last enqueue errors and counts failed submissions", async () => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "one\ntwo\nthree",
    }));
    const createImageJob = vi.fn().mockRejectedValueOnce(new Error("first failure"))
      .mockResolvedValueOnce({ id: "ok", status: "queued" })
      .mockRejectedValueOnce(new Error("last failure"));
    await render(baseContext({ createImageJob }));
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(3));
    expect(container.querySelector(".batch-run-progress").textContent).toContain("2/3 done · 2 failed");
    expect(container.querySelector(".batch-run-progress").textContent).toContain("first failure");
    expect(container.querySelector(".batch-run-progress").textContent).toContain("last failure");
  });

  it("retains actual creator errors across a successful submission", async () => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "one\ntwo\nthree",
    }));
    let posts = 0;
    vi.mocked(apiFetch).mockImplementation(async (path) => {
      if (path !== "/api/v1/image/jobs") return {};
      posts += 1;
      if (posts === 1) throw new Error("admission rejected");
      if (posts === 3) throw new Error("network unavailable");
      return { id: "ok", status: "queued" };
    });
    const setError = vi.fn();
    const createImageJob = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image,
      project: { id: "project_1", name: "My Project" }, token: "token", requestedGpu: "",
      setJobs: vi.fn(), setError });
    await render(baseContext({ createImageJob }));
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await vi.waitFor(() => expect(posts).toBe(3));
    expect(setError.mock.calls.map(([message]) => message)).toEqual(["admission rejected", "", "network unavailable"]);
    expect(container.querySelector(".batch-run-progress").textContent).toContain("2/3 done · 2 failed");
    expect(container.querySelector(".batch-run-progress").textContent).toContain("admission rejected");
    expect(container.querySelector(".batch-run-progress").textContent).toContain("network unavailable");
  });

  it.each(["resume", "stop", "project switch", "unmount"])("keeps the failed batch chunk owned through library recovery: %s", async (action) => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "one\ntwo\nthree",
    }));
    const rejection = { code: MODEL_LIBRARY_UNAVAILABLE_CODE, message: "Library disconnected",
      context: { availability: "installed_external_unavailable", modelId: "z_image" } };
    const prompts = [];
    vi.mocked(apiFetch).mockImplementation(async (path, _token, options) => {
      if (path !== "/api/v1/image/jobs") return {};
      const { prompt } = JSON.parse(options.body);
      prompts.push(prompt);
      if (prompts.length === 2) throw rejection;
      return { id: `job-${prompts.length}`, status: "queued" };
    });
    const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
    const unregister = setModelLibraryHandler(gate.block);
    try {
      const createImageJob = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image,
        project: { id: "project_1", name: "My Project" }, token: "token", requestedGpu: "",
        setJobs: vi.fn(), setError: vi.fn() });
      const context = baseContext({ createImageJob });
      await render(context);
      await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
      await vi.waitFor(() => expect(gate.getState().status).toBe("blocked"));
      expect(prompts).toEqual(["one", "two"]);
      if (action === "stop") await click(container.querySelector(".batch-run-progress button"));
      if (action === "project switch") await render({ ...context, activeProject: { id: "project_2", name: "Other" } });
      if (action === "unmount") await act(async () => root.render(null));
      await act(async () => { await Promise.all([gate.retry(), gate.retry()]); });
      if (action === "resume") {
        await vi.waitFor(() => expect(prompts).toEqual(["one", "two", "two", "three"]));
        expect(container.querySelector(".batch-run-progress").textContent).toContain("0/3 done");
      } else {
        expect(prompts).toEqual(["one", "two"]);
      }
    } finally {
      unregister();
      vi.mocked(apiFetch).mockReset().mockResolvedValue({});
    }
  });

  it("does not post after a project switch while creator confirmation is pending", async () => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "one\ntwo",
    }));
    let confirm;
    const beforeCreate = vi.fn(() => new Promise((resolve) => { confirm = resolve; }));
    const createImageJob = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image,
      project: { id: "project_1", name: "My Project" }, token: "token", requestedGpu: "",
      setJobs: vi.fn(), setError: vi.fn(), beforeCreate });
    const context = baseContext({ createImageJob });
    await render(context);
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    expect(beforeCreate).toHaveBeenCalledTimes(1);
    await render({ ...context, activeProject: { id: "project_2", name: "Other" } });
    await act(async () => confirm(true));
    expect(vi.mocked(apiFetch).mock.calls.filter(([path]) => path === "/api/v1/image/jobs")).toHaveLength(0);
  });

  it("accounts for and cancels a job returned after Stop", async () => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "one\ntwo",
    }));
    const pending = [];
    const createImageJob = vi.fn((request) => new Promise((resolve) => {
      pending.push(() => resolve({ id: `late-${request.prompt}`, status: "queued" }));
    }));
    const jobAction = vi.fn();
    await render(baseContext({ createImageJob, jobAction }));
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await click(container.querySelector(".batch-run-progress button"));
    await act(async () => { pending.forEach((finish) => finish()); });
    expect(createImageJob).toHaveBeenCalledTimes(2);
    expect(jobAction).toHaveBeenCalledTimes(2);
    expect(jobAction.mock.calls.map(([job]) => job.id).sort()).toEqual(["late-one", "late-two"]);
    expect(jobAction.mock.calls.every(([, action]) => action === "cancel")).toBe(true);
    expect(container.querySelector(".batch-run-progress").textContent).not.toContain("not queued");
  });

  it.each(["unmount", "project switch"])("stops an outstanding post on %s and cancels the returned job", async (action) => {
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "one\ntwo",
    }));
    const pending = [];
    const createImageJob = vi.fn((request) => new Promise((resolve) => {
      pending.push(() => resolve({ id: `late-${request.prompt}`, status: "queued" }));
    }));
    const jobAction = vi.fn();
    const context = baseContext({ createImageJob, jobAction });
    await render(context);
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    expect(createImageJob).toHaveBeenCalledTimes(2);
    if (action === "unmount") await act(async () => root.render(null));
    else await render({ ...context, activeProject: { id: "project_2", name: "Other" } });
    await act(async () => { pending.forEach((finish) => finish()); });
    expect(createImageJob).toHaveBeenCalledTimes(2);
    expect(jobAction).toHaveBeenCalledTimes(2);
    expect(jobAction.mock.calls.map(([job]) => job.id).sort()).toEqual(["late-one", "late-two"]);
    expect(jobAction.mock.calls.every(([, action]) => action === "cancel")).toBe(true);
  });

  it("releases a slot waiter on project switch without posting the tail", async () => {
    const values = Array.from({ length: MAX_LISTED_JOBS + 1 }, (_, index) => String(index));
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: Z_IMAGE.id, count: 1, batchMode: true, batchPromptsText: "{{value}}", batchVariableValues: { value: values },
    }));
    let sequence = 0;
    const createImageJob = vi.fn(async () => ({ id: `job-${sequence++}`, status: "queued" }));
    const jobAction = vi.fn();
    const context = baseContext({ createImageJob, jobAction });
    await render(context);
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await click(container.querySelector(".batch-confirm .prompt-cta"));
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(MAX_LISTED_JOBS));
    await render({ ...context, activeProject: { id: "project_2", name: "Other" } });
    expect(createImageJob).toHaveBeenCalledTimes(MAX_LISTED_JOBS);
    expect(jobAction).toHaveBeenCalledTimes(MAX_LISTED_JOBS);
  });

  // The window is still a real bound for a run far past the queue depth — it feeds that
  // many jobs at a time rather than posting a huge product in one burst.
  it("windows a confirmed run larger than the in-flight limit", async () => {
    const total = MAX_LISTED_JOBS + 1;
    const values = Array.from({ length: total }, (_, index) => String(index));
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        model: Z_IMAGE.id,
        count: 1,
        batchMode: true,
        batchPromptsText: "{{value}}",
        batchVariableValues: { value: values },
      }),
    );
    let sequence = 0;
    const createImageJob = vi.fn(async () => ({ id: `batch-${sequence++}` }));
    await render(baseContext({ createImageJob }));

    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await click(container.querySelector(".batch-confirm .prompt-cta"));
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(MAX_LISTED_JOBS));

    expect(container.querySelector(".batch-run-progress")?.textContent).toContain(
      `Processed ${MAX_LISTED_JOBS}/${total}`,
    );
    await click(
      [...container.querySelectorAll(".batch-run-progress button")].find((button) => button.textContent === "Stop"),
    );
    await vi.waitFor(() =>
      expect(container.querySelector(".batch-run-progress")?.textContent).toContain(`0/${total} done`),
    );
  });
});

describe("ImageStudio advanced model defaults", () => {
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

  it("preserves supported resolution while resetting model-specific advanced overrides", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [
          {
            ...Z_IMAGE,
            defaults: {
              resolution: "1024x1024",
              sampler: "euler",
              scheduler: "shift",
              schedulerShift: 1.5,
              steps: 12,
              guidanceScale: 2.5,
            },
            limits: {
              resolutions: ["1024x1024", "1536x1024"],
              samplers: ["default", "euler", "unipc"],
              schedulers: ["default", "shift", "karras"],
            },
          },
          {
            id: "qwen_image",
            name: "Qwen Image",
            type: "image",
            family: "qwen-image",
            capabilities: ["text_to_image"],
            defaults: {
              resolution: "1536x1024",
              sampler: "unipc",
              scheduler: "shift",
              schedulerShift: 4.2,
              steps: 28,
              guidanceScale: 6.5,
            },
            limits: {
              resolutions: ["1024x1024", "1536x1024"],
              samplers: ["default", "euler", "unipc"],
              schedulers: ["default", "shift", "karras"],
            },
            loraCompatibility: {},
            ui: {},
          },
        ],
      }),
    );

    await openSettingsTab("Sampling");
    await act(async () => setSelect(field(container, "Sampler"), "euler"));
    await act(async () => setSelect(field(container, "Scheduler"), "shift"));
    await act(async () => setInput(field(container, "Schedule shift"), "7.7"));
    await act(async () => setInput(field(container, "Steps"), "44"));
    await act(async () => setInput(field(container, "Guidance"), "11"));

    await openSettingsTab("Model");
    await act(async () => setSelect(field(container, "Model"), "qwen_image"));
    await act(async () => {});
    await openSettingsTab("Sampling");

    expect(field(container, "Sampler").value).toBe("unipc");
    expect(field(container, "Scheduler").value).toBe("shift");
    expect(field(container, "Schedule shift").value).toBe("4.2");
    expect(field(container, "Steps").value).toBe("");
    expect(field(container, "Steps").placeholder).toBe("28");
    expect(field(container, "Guidance").value).toBe("");
    expect(field(container, "Guidance").placeholder).toBe("6.5");

    // The model switch settles over several async steps; under a loaded run Generate can still be
    // disabled (or the submit still in flight) a tick later, so wait for both.
    const generateButton = () =>
      [...document.body.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate"));
    await vi.waitFor(() => expect(generateButton()?.disabled).toBe(false));
    await click(generateButton());
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalled());
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.model).toBe("qwen_image");
    expect(payload.advanced).toMatchObject({
      resolution: "1024x1024",
      sampler: "unipc",
      scheduler: "shift",
      schedulerShift: 4.2,
    });
    expect(payload.advanced).not.toHaveProperty("steps");
    expect(payload.advanced).not.toHaveProperty("guidanceScale");
  });
});

describe("ImageStudio resolution continuity", () => {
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

  // The size picker is a ratio + megapixels inside the model's own presets: their area band, their
  // side extent and their grid. A switch keeps the size when the destination can render it, and
  // otherwise keeps the RATIO (or the nearest one the destination can draw) and refits the size.
  it.each([
    ["fitting 3:2", "3:2", 4, ["1024x1024", "2048x2048"], "2048x1344", "2048x1344", "3:2", "2048x1344"],
    ["capped 3:2", "3:2", 4, ["1024x1024", "1536x1024"], "2048x1344", "1536x1024", "3:2", "1536x1024"],
    // 2:3 cannot be drawn inside a 768..1024 side range, so the refit takes the nearest shape it can;
    // back on the source, 768 is under ITS 1024 side floor, so it grows (keeping 3:4) to fit again.
    ["undrawable 2:3 portrait", "2:3", 4, ["768x768", "1024x1024"], "1344x2048", "768x1024", "3:4", "1024x1344"],
    ["capped square", "1:1", 4, ["1024x1024", "1536x1536"], "2048x2048", "1536x1536", "1:1", "1536x1536"],
  ])("keeps the %s composition through switching and submission", async (_, ratio, megapixels, options, previous, expected, expectedRatio, back) => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const source = { ...Z_IMAGE, limits: { resolutions: ["1024x1024", "2048x2048"] } };
    const destination = {
      ...Z_IMAGE,
      id: "destination",
      name: "Destination",
      limits: { resolutions: options },
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={baseContext({ createImageJob, imageModels: [source, destination] })}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await setImageSize(container, { ratio, megapixels });
    expect(imageSize(container)).toBe(previous);
    await act(async () => setSelect(field(container, "Model"), destination.id));
    expect(imageSize(container)).toBe(expected);
    expect(field(container, "Aspect").value).toBe(expectedRatio);

    await vi.waitFor(() => expect([...container.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate"))?.disabled).toBe(false));
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate")));
    expect(createImageJob.mock.calls[0][0].advanced.resolution).toBe(expected);

    // Returning to the source preserves the current choice where it fits there, rather than
    // restoring an old per-model preference or resetting to the square default.
    await act(async () => setSelect(field(container, "Model"), source.id));
    expect(imageSize(container)).toBe(back);
  });

  it("drops a remembered ratio the next model does not offer, even when the size carries over", async () => {
    const panorama = { ...Z_IMAGE, id: "panorama", name: "Panorama",
      limits: { resolutions: ["512x512", "1024x1024", "2048x2048", "2048x512", "512x2048"] } };
    const standard = { ...Z_IMAGE, id: "standard", name: "Standard",
      limits: { resolutions: ["512x512", "1024x1024", "2048x2048"] } };
    await act(async () => {
      root.render(
        <AppContext.Provider value={baseContext({ imageModels: [panorama, standard] })}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await setImageSize(container, { ratio: "4:1", megapixels: 1 });
    expect(imageSize(container)).toBe("2048x512");
    // 2048x512 is inside the standard model's presets, so the size is kept — but 4:1 is not on its
    // menu, so the picker reads the nearest shape it does offer and steps from THAT, not a hidden 4:1.
    await act(async () => setSelect(field(container, "Model"), standard.id));
    expect(imageSize(container)).toBe("2048x512");
    expect([...field(container, "Aspect").options].map((option) => option.value)).not.toContain("4:1");
    expect(field(container, "Aspect").value).toBe("21:9");
    await click(container.querySelector('button[aria-label="Increase megapixels"]'));
    const [width, height] = imageSize(container).split("x").map(Number);
    expect(Math.abs(Math.log(width / height / (21 / 9)))).toBeLessThan(0.08);
  });

  it("offers megapixels only up to the model's largest preset and steps within it", async () => {
    await act(async () => {
      root.render(
        <AppContext.Provider value={baseContext({ imageModels: [{ ...Z_IMAGE, limits: { resolutions: ["768x768", "1024x1024"] } }] })}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    expect(container.querySelector(".aspect-picker-limit").textContent).toBe("up to 1.00 MP on this model");
    expect([...field(container, "Aspect").options].map((option) => option.value)).toEqual(
      ["1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9"],
    );
    // Shapes its 768..1024 presets cannot draw are listed but disabled.
    const disabled = [...field(container, "Aspect").options].filter((option) => option.disabled).map((option) => option.value);
    expect(disabled).toEqual(["2:3", "3:2", "9:16", "16:9", "21:9"]);
    // Typing past the ceiling clamps to it; the + button is then spent.
    await setImageSize(container, { ratio: "1:1", megapixels: 9 });
    expect(imageSize(container)).toBe("1024x1024");
    const increase = container.querySelector('button[aria-label="Increase megapixels"]');
    expect(increase.disabled).toBe(true);
    // The box shows the requested step; the readout shows the on-grid result.
    await click(container.querySelector('button[aria-label="Decrease megapixels"]'));
    expect(field(container, "Megapixels").value).toBe("0.90");
    expect(imageSize(container)).toBe("960x960");
    expect(increase.disabled).toBe(false);
  });
});

describe("ImageStudio text encoder selector", () => {
  let container;
  let root;

  const DEFAULT_ENCODER = {
    id: "default",
    label: "Model encoder (default)",
    description: "Uses the model encoder.",
    isDefault: true,
  };
  const ALTERNATE_ENCODER = {
    id: "text_encoder_0123456789abcdef0123456789abcdef",
    label: "qwen3_artist (operator staged)",
    description: "Uses the staged encoder.",
    isDefault: false,
  };
  const modelWithEncoders = (options) => ({
    ...Z_IMAGE,
    textEncoderOptions: options,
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

  // The text encoder sits with the hardware/precision knobs in the Model & output tab.
  const openAdvanced = () => openSettingsTab("Model");
  const generate = () =>
    click(
      [...document.body.querySelectorAll("button")].find(
        (button) => button.textContent.startsWith("Generate"),
      ),
    );

  it("keeps the default payload unchanged and emits an explicit alternate", async () => {
    const context = baseContext({
      createImageJob: vi.fn(async () => ({ id: "job-encoder" })),
      imageModels: [modelWithEncoders([DEFAULT_ENCODER, ALTERNATE_ENCODER])],
    });
    await render(context);
    await openAdvanced();

    const selector = container.querySelector('select[aria-label="Text encoder model"]');
    expect(selector.value).toBe("default");
    await generate();
    expect(context.createImageJob.mock.calls[0][0].advanced).not.toHaveProperty(
      "textEncoderModel",
    );

    await act(async () => setSelect(selector, ALTERNATE_ENCODER.id));
    await generate();
    expect(context.createImageJob.mock.calls[1][0].advanced.textEncoderModel).toBe(
      ALTERNATE_ENCODER.id,
    );
  });

  it("preserves a selected encoder that disappears so submission fails closed server-side", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-stale-encoder" }));
    const context = baseContext({
      createImageJob,
      imageModels: [modelWithEncoders([DEFAULT_ENCODER, ALTERNATE_ENCODER])],
    });
    await render(context);
    await openAdvanced();
    await act(async () =>
      setSelect(
        container.querySelector('select[aria-label="Text encoder model"]'),
        ALTERNATE_ENCODER.id,
      ),
    );

    await render({
      ...context,
      imageModels: [modelWithEncoders([DEFAULT_ENCODER])],
    });
    const selector = container.querySelector('select[aria-label="Text encoder model"]');
    expect(selector.value).toBe(ALTERNATE_ENCODER.id);
    expect(selector.selectedOptions[0].disabled).toBe(true);
    expect(container.textContent).toContain("no longer staged");

    await generate();
    expect(createImageJob.mock.calls[0][0].advanced.textEncoderModel).toBe(
      ALTERNATE_ENCODER.id,
    );
  });

  it("restores the persisted selection and records it in a saved preset", async () => {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        model: Z_IMAGE.id,
        textEncoderModel: ALTERNATE_ENCODER.id,
      }),
    );
    const context = baseContext({
      imageModels: [modelWithEncoders([DEFAULT_ENCODER, ALTERNATE_ENCODER])],
    });
    await render(context);
    await openAdvanced();

    expect(container.querySelector('select[aria-label="Text encoder model"]').value).toBe(
      ALTERNATE_ENCODER.id,
    );
    expect(
      JSON.parse(
        window.localStorage.getItem("sceneworks-studio-image-project_1") || "{}",
      ).textEncoderModel,
    ).toBe(ALTERNATE_ENCODER.id);

    await openSettingsTab("Style");
    await act(async () => setInput(nameInput(container), "Alternate encoder preset"));
    await saveWithScope(container, "This project");
    expect(context.createPreset.mock.calls[0][0].defaults.textEncoderModel).toBe(
      ALTERNATE_ENCODER.id,
    );
  });

  it("restores an authored encoder from a workflow recipe and re-emits it", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-replayed-encoder" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [modelWithEncoders([DEFAULT_ENCODER, ALTERNATE_ENCODER])],
        studioLaunch: {
          id: "launch-text-encoder",
          view: "Image",
          assetId: "asset-text-encoder",
          recipe: {
            model: Z_IMAGE.id,
            mode: "text_to_image",
            prompt: "a fox",
            rawAdapterSettings: { textEncoderModel: ALTERNATE_ENCODER.id },
          },
        },
      }),
    );
    await openAdvanced();

    expect(container.querySelector('select[aria-label="Text encoder model"]').value).toBe(
      ALTERNATE_ENCODER.id,
    );
    // A launched recipe settles over several async steps; under a loaded run the Generate button
    // can still be disabled (or the submit still in flight) a tick after the encoder shows, so
    // wait for both rather than assume one tick.
    const generateButton = () =>
      [...document.body.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate"));
    await vi.waitFor(() => expect(generateButton()?.disabled).toBe(false));
    await generate();
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalled());
    expect(createImageJob.mock.calls[0][0].advanced.textEncoderModel).toBe(
      ALTERNATE_ENCODER.id,
    );
  });

  it("emits the same encoder id for every item in a batch run", async () => {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        model: Z_IMAGE.id,
        textEncoderModel: ALTERNATE_ENCODER.id,
        batchMode: true,
        batchPromptsText: "first prompt\nsecond prompt",
      }),
    );
    let sequence = 0;
    const createImageJob = vi.fn(async () => ({ id: `batch-encoder-${sequence++}` }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [modelWithEncoders([DEFAULT_ENCODER, ALTERNATE_ENCODER])],
      }),
    );

    const runBatch = [...container.querySelectorAll("button")].find((button) =>
      button.textContent.includes("Run batch"),
    );
    await click(runBatch);

    expect(createImageJob).toHaveBeenCalledTimes(2);
    for (const [payload] of createImageJob.mock.calls) {
      expect(payload.advanced.textEncoderModel).toBe(ALTERNATE_ENCODER.id);
    }
  });
});

describe("ImageStudio guidance method picker (epic 7434, sc-7449)", () => {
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

  // SDXL-shaped fixture: advertises CFG++ on the base menu so the picker renders
  // regardless of the test backend (the per-backend resolution is unit-tested in
  // samplerOptions.test.js).
  const SDXL = {
    ...Z_IMAGE,
    id: "sdxl",
    name: "Stable Diffusion XL",
    family: "sdxl",
    defaults: { resolution: "1024x1024", guidanceScale: 7 },
    limits: { resolutions: ["1024x1024"], guidanceMethods: ["cfg", "cfg_pp"] },
  };

  const openAdvanced = async () => openSettingsTab("Sampling");
  const generateButton = () =>
    [...document.body.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate"));
  const generate = async () => {
    await vi.waitFor(() => expect(generateButton()?.disabled).toBe(false));
    await click(generateButton());
  };

  it("hides the picker for a model that advertises no alternate methods", async () => {
    await render(baseContext({ imageModels: [Z_IMAGE] }));
    await openAdvanced();
    expect(field(container, "Guidance method")).toBeUndefined();
  });

  it("shows CFG++, defaults to the cfg no-op, and omits it from the payload", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({ createImageJob, imageModels: [SDXL] }));
    await openAdvanced();
    const picker = field(container, "Guidance method");
    expect(picker).toBeTruthy();
    expect([...picker.options].map((o) => o.value)).toEqual(["cfg", "cfg_pp"]);
    expect(picker.value).toBe("cfg");
    // The CFG++ low-cfg hint only appears once cfg_pp is selected.
    expect(container.textContent).not.toContain("reparameterizes guidance");

    await generate();
    // cfg is the N1 no-op — never sent, so existing recipes stay byte-identical.
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("guidanceMethod");
  });

  it("emits the selected non-default method and surfaces the low-cfg hint", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({ createImageJob, imageModels: [SDXL] }));
    await openAdvanced();
    await act(async () => setSelect(field(container, "Guidance method"), "cfg_pp"));
    expect(container.textContent).toContain("reparameterizes guidance");

    await generate();
    expect(createImageJob.mock.calls[0][0].advanced.guidanceMethod).toBe("cfg_pp");
  });

  it("round-trips the guidance method from a recipe (restore → re-emit)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [SDXL],
        studioLaunch: {
          id: "launch-1",
          view: "Image",
          assetId: "asset-1",
          recipe: {
            model: "sdxl",
            mode: "text_to_image",
            prompt: "a fox",
            rawAdapterSettings: { guidanceMethod: "cfg_pp" },
          },
        },
      }),
    );
    await openAdvanced();
    expect(field(container, "Guidance method").value).toBe("cfg_pp");

    await generate();
    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(1));
    expect(createImageJob.mock.calls[0][0].advanced.guidanceMethod).toBe("cfg_pp");
  });
});

describe("ImageStudio edit source picker", () => {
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

  async function openEditSourcePicker(context) {
    await render(context);
    await click([...document.body.querySelectorAll(".mode-tabs button")].find((button) => button.textContent === "Edit"));
    await click([...document.body.querySelectorAll(".asset-picker-head button")].find((button) => button.textContent === "Select image"));
    return document.body.querySelector('[role="dialog"]');
  }

  it("limits Image Edit source selection to active project images and shows the requested source tabs", async () => {
    const active = { id: "asset-active", projectId: "project_1", type: "image", displayName: "Active Plate", status: { trashed: false } };
    const trashed = { id: "asset-trashed", projectId: "project_1", type: "image", displayName: "Discarded Plate", status: { trashed: true } };
    const rejected = { id: "asset-rejected", projectId: "project_1", type: "image", displayName: "Rejected Plate", status: { rejected: true } };
    const otherProject = { id: "asset-other", projectId: "project_2", type: "image", displayName: "Other Project Plate", status: {} };
    const video = { id: "asset-video", projectId: "project_1", type: "video", displayName: "Video Clip", status: {} };

    const dialog = await openEditSourcePicker(
      baseContext({
        assets: [active, trashed, rejected, otherProject, video],
        imageModels: [{ ...Z_IMAGE, capabilities: ["edit_image"] }],
        selectedAsset: null,
      }),
    );

    const sourceTabs = [...dialog.querySelectorAll('[role="tab"]')].map((button) => button.textContent.trim());
    expect(sourceTabs).toEqual(["Assets1", "File Upload", "Character0", "Dataset"]);
    expect(dialog.textContent).toContain("Active Plate");
    expect(dialog.textContent).not.toContain("Discarded Plate");
    expect(dialog.textContent).not.toContain("Rejected Plate");
    expect(dialog.textContent).not.toContain("Other Project Plate");
    expect(dialog.textContent).not.toContain("Video Clip");
    expect(dialog.textContent).not.toContain("Renders");
  });

  it("filters the Character source tab by project, character, and active status", async () => {
    const mira = { id: "char-1", name: "Mira", approvedReferences: [{ assetId: "ref-mira" }] };
    const echo = { id: "char-2", name: "Echo", approvedReferences: [] };
    const assets = [
      { id: "ref-mira", projectId: "project_1", type: "image", displayName: "Mira Reference", status: {} },
      {
        id: "mira-render",
        projectId: "project_1",
        type: "image",
        displayName: "Mira Render",
        recipe: { normalizedSettings: { characterId: "char-1" } },
        status: {},
      },
      {
        id: "mira-trash",
        projectId: "project_1",
        type: "image",
        displayName: "Mira Discarded",
        recipe: { normalizedSettings: { characterId: "char-1" } },
        status: { trashed: true },
      },
      {
        id: "echo-render",
        projectId: "project_1",
        type: "image",
        displayName: "Echo Render",
        recipe: { normalizedSettings: { characterId: "char-2" } },
        status: {},
      },
      {
        id: "mira-other-project",
        projectId: "project_2",
        type: "image",
        displayName: "Mira Elsewhere",
        recipe: { normalizedSettings: { characterId: "char-1" } },
        status: {},
      },
    ];

    const dialog = await openEditSourcePicker(
      baseContext({
        assets,
        characters: [mira, echo],
        imageModels: [{ ...Z_IMAGE, capabilities: ["edit_image"] }],
        selectedAsset: null,
      }),
    );

    await click([...dialog.querySelectorAll('[role="tab"]')].find((button) => button.textContent.includes("Character")));
    expect(dialog.textContent).toContain("Mira Reference");
    expect(dialog.textContent).toContain("Mira Render");
    expect(dialog.textContent).not.toContain("Mira Discarded");
    expect(dialog.textContent).not.toContain("Echo Render");
    expect(dialog.textContent).not.toContain("Mira Elsewhere");

    await act(async () => {
      dialog.querySelector(".asset-picker-card").click();
    });
    await click([...dialog.querySelectorAll("button")].find((button) => button.textContent === "Use Selection"));

    expect(container.textContent).toContain("Mira Reference");
  });

  it("imports a File Upload source and submits it as the edit source image", async () => {
    const imported = {
      id: "uploaded-source",
      projectId: "project_1",
      type: "image",
      displayName: "uploaded.png",
      status: {},
    };
    const importAsset = vi.fn(async () => imported);
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));

    const dialog = await openEditSourcePicker(
      baseContext({
        assets: [],
        createImageJob,
        imageModels: [{ ...Z_IMAGE, capabilities: ["edit_image"] }],
        importAsset,
        selectedAsset: null,
      }),
    );

    await click([...dialog.querySelectorAll('[role="tab"]')].find((button) => button.textContent === "File Upload"));
    const file = new File(["image"], "source.png", { type: "image/png" });
    await act(async () => setFileInput(dialog.querySelector('input[type="file"]'), [file]));
    await act(async () => {});

    expect(importAsset).toHaveBeenCalledWith(file, { select: false, throwOnError: true });
    expect(document.body.querySelector('[role="dialog"]')).toBeNull();

    await click([...document.body.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate")));
    expect(createImageJob).toHaveBeenCalledWith(expect.objectContaining({ mode: "edit_image", sourceAssetId: "uploaded-source" }));
  });

  it("uses the standard source tabs for multiple edit references and preserves their selection order", async () => {
    const refA = { id: "ref-a", projectId: "project_1", type: "image", displayName: "Ref A", status: {} };
    const refB = { id: "ref-b", projectId: "project_1", type: "image", displayName: "Ref B", status: {} };
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const FLUX2_DEV = {
      ...Z_IMAGE,
      id: "flux2_dev",
      name: "FLUX.2 dev",
      capabilities: ["text_to_image", "edit_image"],
      ui: { multiReference: true },
    };

    await render(
      baseContext({
        assets: [refA, refB],
        characters: [{ id: "char-1", name: "Mira", approvedReferences: [{ assetId: refB.id }] }],
        createImageJob,
        imageModels: [FLUX2_DEV],
        selectedAsset: null,
      }),
    );
    await click([...document.body.querySelectorAll(".mode-tabs button")].find((button) => button.textContent === "Edit"));

    // The multi-image picker ("Select images") replaces the single source picker ("Select image").
    const headButtons = () => [...document.body.querySelectorAll(".asset-picker-head button")];
    expect(headButtons().some((button) => button.textContent === "Select images")).toBe(true);
    expect(headButtons().some((button) => button.textContent === "Select image")).toBe(false);

    await click(headButtons().find((button) => button.textContent === "Select images"));
    const dialog = document.body.querySelector('[role="dialog"]');
    const tabs = [...dialog.querySelectorAll('[role="tab"]')];
    expect(tabs.map((tab) => tab.firstChild.textContent)).toEqual(["Assets", "File Upload", "Character", "Dataset"]);
    expect(dialog.querySelector('[role="listbox"]').getAttribute("aria-multiselectable")).toBe("true");
    expect(dialog.querySelectorAll(".asset-picker-card")).toHaveLength(1);
    await click(dialog.querySelector(".asset-picker-card"));
    await click(tabs.find((tab) => tab.textContent.startsWith("Character")));
    expect(dialog.querySelector(".asset-picker-card").textContent).toContain("Ref B");
    await click(dialog.querySelector(".asset-picker-card"));
    await click([...dialog.querySelectorAll("button")].find((button) => button.textContent === "Use Selection"));

    // Reopening keeps both picks, including the one on the other source tab.
    await click(headButtons().find((button) => button.textContent === "Edit references"));
    const reopened = document.body.querySelector('[role="dialog"]');
    expect(reopened.textContent).toContain("2 selected");
    expect(reopened.querySelector('.asset-picker-card[aria-selected="true"]')).toBeTruthy();
    await click([...reopened.querySelectorAll("button")].find((button) => button.textContent === "Cancel"));

    await click([...document.body.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate")));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.mode).toBe("edit_image");
    expect(payload.referenceAssetIds).toEqual(["ref-a", "ref-b"]);
    expect(payload.sourceAssetId).toBeNull();
  });

  it.each([
    ["multiReference", "Select images"],
  ])("imports multiple edit references through the standard File Upload tab (%s)", async (capability, buttonLabel) => {
    const source = { id: "source", projectId: "project_1", type: "image", displayName: "Source", status: {} };
    const importAsset = vi.fn(async (file) => ({
      id: file.name, projectId: "project_1", type: "image", displayName: file.name, status: {},
    }));
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({
      assets: [source],
      importAsset,
      createImageJob,
      imageModels: [{ ...Z_IMAGE, capabilities: ["edit_image"], ui: { [capability]: true } }],
      selectedAsset: source,
    }));
    await click([...document.body.querySelectorAll(".mode-tabs button")].find((button) => button.textContent === "Edit"));
    await click([...container.querySelectorAll(".asset-picker-head button")].find((button) => button.textContent === buttonLabel));
    const dialog = document.body.querySelector('[role="dialog"]');
    const tabs = [...dialog.querySelectorAll('[role="tab"]')];
    expect(tabs.map((tab) => tab.firstChild.textContent)).toEqual(["Assets", "File Upload", "Character", "Dataset"]);
    await click(tabs.find((tab) => tab.textContent === "File Upload"));
    const input = dialog.querySelector('input[type="file"]');
    expect(input.accept).toBe("image/*");
    expect(input.multiple).toBe(true);
    const files = [
      new File(["a"], "a.png", { type: "image/png" }),
      new File(["b"], "b.png", { type: "image/png" }),
    ];
    await act(async () => setFileInput(input, files));
    expect(importAsset).toHaveBeenCalledTimes(2);
    for (const file of files) expect(importAsset).toHaveBeenCalledWith(file, { select: false, throwOnError: true });
    expect(document.body.querySelector('[role="dialog"]')).toBeNull();

    await click([...container.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate")));
    expect(createImageJob).toHaveBeenCalledWith(expect.objectContaining({
      mode: "edit_image", referenceAssetIds: ["a.png", "b.png"],
      sourceAssetId: null,
    }));
  });
});

// The Krea 2 image-edit surface (epic 10871, P4.1): edit REQUIRES the `image_edit`-role LoRA (R5),
// which the studio MANAGES for the user — auto-applied when installed, a one-click download when
// not — rather than leaving it to be hand-picked.
describe("ImageStudio Krea image edit LoRA (epic 10871)", () => {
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

  const KREA_RAW = {
    ...Z_IMAGE,
    id: "krea_2_raw",
    name: "Krea 2 Raw",
    family: "krea_2",
    capabilities: ["text_to_image", "edit_image"],
  };
  const EDIT_LORA = {
    id: "krea2_identity_edit",
    name: "Krea 2 Identity Edit",
    family: "krea_2",
    conditioningRole: "image_edit",
    defaultWeight: 1,
    scope: "builtin",
    installedPath: "/loras/krea2_identity_edit",
    installState: "installed",
  };
  const SOURCE = { id: "src-plate", projectId: "project_1", type: "image", displayName: "Plate", status: {} };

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
  const enterEdit = () =>
    click([...document.body.querySelectorAll(".mode-tabs button")].find((b) => b.textContent === "Edit"));

  it("auto-applies the installed edit LoRA to the payload with its conditioning role (R5)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({ createImageJob, imageModels: [KREA_RAW], loras: [EDIT_LORA], assets: [SOURCE], selectedAsset: null }),
    );
    await enterEdit();
    // The managed note tells the user it's automatic — no manual picking.
    expect(container.textContent).toContain("applied automatically");

    // Pick the source image, then generate.
    await click([...document.body.querySelectorAll(".asset-picker-head button")].find((b) => b.textContent === "Select image"));
    const dialog = document.body.querySelector('[role="dialog"]');
    await act(async () => dialog.querySelector(".asset-picker-card").click());
    await click([...dialog.querySelectorAll("button")].find((b) => b.textContent === "Use Selection"));
    await click([...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate")));

    const payload = createImageJob.mock.calls[0][0];
    expect(payload.mode).toBe("edit_image");
    expect(payload.sourceAssetId).toBe("src-plate");
    const editEntry = payload.loras.find((l) => l.id === "krea2_identity_edit");
    expect(editEntry).toBeTruthy();
    expect(editEntry.conditioningRole).toBe("image_edit");
    // Identity strength (sc-11798): with no slider interaction the payload carries the manifest
    // default weight, and the Identity strength control renders for the managed edit LoRA.
    expect(editEntry.weight).toBe(1);
    expect(container.textContent).toContain("Identity strength");
    // Deduped — auto-applied exactly once.
    expect(payload.loras.filter((l) => l.id === "krea2_identity_edit")).toHaveLength(1);
  });

  it("offers a one-click download and blocks Generate when the edit LoRA is not installed", async () => {
    const createLoraDownloadJob = vi.fn();
    await render(
      baseContext({
        imageModels: [KREA_RAW],
        loras: [{ ...EDIT_LORA, installState: "missing", installedPath: null }],
        assets: [SOURCE],
        createLoraDownloadJob,
      }),
    );
    await enterEdit();

    const download = [...document.body.querySelectorAll("button")].find((b) => b.textContent === "Download");
    expect(download).toBeTruthy();
    const generate = [...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate"));
    expect(generate.disabled).toBe(true);

    await click(download);
    expect(createLoraDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "krea2_identity_edit" }));
  });

  it("keeps the managed edit LoRA out of the manual picker while still offering other LoRAs", async () => {
    const KREA_STYLE = { id: "krea_style", name: "Krea Style", family: "krea_2", scope: "global", installState: "installed", installedPath: "/loras/krea_style" };
    await render(baseContext({ imageModels: [KREA_RAW], loras: [EDIT_LORA, KREA_STYLE], assets: [SOURCE] }));
    await enterEdit();
    await openSettingsTab("LoRAs");

    // The managed edit LoRA is filtered out — only the non-managed style LoRA is on offer.
    const addButton = document.body.querySelector(".lora-add");
    expect(addButton.getAttribute("data-count")).toBe("· 1 available");
    await click(addButton);
    const rows = [...document.body.querySelectorAll(".lora-pick-row")].map((node) => node.textContent);
    expect(rows.some((text) => text.includes("Krea Style"))).toBe(true);
    expect(rows.some((text) => text.includes("Krea 2 Identity Edit"))).toBe(false);
  });

  // Two-reference edit (epic 10871 P1.3): a model whose `ui.editReferences` adds an optional second
  // source — any two images, image 1 (required) + image 2 (optional), fixed order.
  const KREA_RAW_TWOREF = {
    ...KREA_RAW,
    ui: {
      editReferences: {
        secondaryLabel: "Image 2 (optional)",
        secondaryHint: "Optional — a second image to combine with Image 1.",
      },
    },
  };
  const SCENE = { id: "scene-plate", projectId: "project_1", type: "image", displayName: "Scene Plate", status: {} };
  const PERSON = { id: "person-plate", projectId: "project_1", type: "image", displayName: "Person Plate", status: {} };

  // Select an asset into the next empty source picker (the first picker's button flips to "Change"
  // once set, so the remaining "Select image" button is always the next empty slot).
  async function pickNextSource(assetName) {
    const btn = [...document.body.querySelectorAll(".asset-picker-head button")].find(
      (b) => b.textContent === "Select image",
    );
    await click(btn);
    const dialog = document.body.querySelector('[role="dialog"]');
    const card = [...dialog.querySelectorAll(".asset-picker-card")].find((c) => c.textContent.includes(assetName));
    await act(async () => card.click());
    await click([...dialog.querySelectorAll("button")].find((b) => b.textContent === "Use Selection"));
  }

  it("renders the optional second-image picker only when the model declares ui.editReferences", async () => {
    const { root: root2, container: c2 } = mountRoot();
    // Plain Krea (no editReferences) → no second-image slot.
    await act(async () => {
      root2.render(
        <AppContext.Provider value={baseContext({ imageModels: [KREA_RAW], loras: [EDIT_LORA], assets: [SCENE] })}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
    await click([...document.body.querySelectorAll(".mode-tabs button")].find((b) => b.textContent === "Edit"));
    expect(document.body.textContent).not.toContain("Image 2 (optional)");
    await unmountRoot(root2, c2);

    // Krea with editReferences → the labeled optional second-image slot appears.
    await render(baseContext({ imageModels: [KREA_RAW_TWOREF], loras: [EDIT_LORA], assets: [SCENE, PERSON] }));
    await enterEdit();
    expect(container.textContent).toContain("Image 2 (optional)");
    expect(container.textContent).toContain("No second image selected (optional)");
  });

  it("sends the ordered [image1, image2] pair as referenceAssetIds when a second image is chosen", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({ createImageJob, imageModels: [KREA_RAW_TWOREF], loras: [EDIT_LORA], assets: [SCENE, PERSON], selectedAsset: null }),
    );
    await enterEdit();
    await pickNextSource("Scene Plate"); // → sourceAssetId (image 1)
    await pickNextSource("Person Plate"); // → editSecondAssetId (image 2)
    await click([...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate")));

    const payload = createImageJob.mock.calls[0][0];
    expect(payload.mode).toBe("edit_image");
    // Fixed order preserved: image 1 first, image 2 second.
    expect(payload.referenceAssetIds).toEqual(["scene-plate", "person-plate"]);
    // The single sourceAssetId is dropped in favor of the ordered pair.
    expect(payload.sourceAssetId).toBeNull();
    // The edit LoRA is still auto-applied (R5).
    expect(payload.loras.some((l) => l.id === "krea2_identity_edit")).toBe(true);
  });

  it("falls back to the single sourceAssetId when no second image is chosen (image 2 is optional)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({ createImageJob, imageModels: [KREA_RAW_TWOREF], loras: [EDIT_LORA], assets: [SCENE, PERSON], selectedAsset: null }),
    );
    await enterEdit();
    await pickNextSource("Scene Plate");
    await click([...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate")));

    const payload = createImageJob.mock.calls[0][0];
    expect(payload.sourceAssetId).toBe("scene-plate");
    expect(payload.referenceAssetIds).toBeUndefined();
  });
});

describe("ImageStudio model picker capability gating", () => {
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

  // One model per capability class so each mode's picker can be checked in isolation.
  const T2I = { ...Z_IMAGE, id: "t2i_only", name: "T2I Only", capabilities: ["text_to_image"] };
  const T2I_ALTERNATE = {
    ...Z_IMAGE,
    id: "alternate_t2i_model",
    name: "Alternate T2I Model",
    capabilities: ["text_to_image"],
  };
  const EDIT_ONLY = { ...Z_IMAGE, id: "edit_only", name: "Edit Only", capabilities: ["edit_image", "image_to_image"] };
  const CHARACTER_ONLY = { ...Z_IMAGE, id: "character_only", name: "Character Only", capabilities: ["character_image"] };
  const LEGACY_NO_CAPABILITIES = {
    ...Z_IMAGE,
    id: "legacy_model",
    name: "Legacy Model",
    capabilities: undefined,
  };
  const EXPLICITLY_UNSUPPORTED = {
    ...Z_IMAGE,
    id: "unsupported_model",
    name: "Unsupported Model",
    capabilities: [],
  };
  const MAC_CAPS = {
    macGatingActive: true,
    platform: "darwin",
    notAvailableLabel: "Not available on Mac (MLX only)",
    features: {},
    training: { supportedKernels: [], lokrOnWanSupported: false },
  };
  const LANE_MODEL = {
    ...Z_IMAGE,
    id: "test_lane_model",
    name: "a text-only model",
    capabilities: ["text_to_image"],
    macSupport: { supported: true, features: { edit: false, reference: false } },
  };
  const QWEN_EDIT = {
    ...Z_IMAGE,
    id: "qwen_image_edit",
    name: "Qwen Image Edit",
    capabilities: ["edit_image"],
    macSupport: { supported: true, features: { edit: true, reference: false } },
  };
  const TORCH_ONLY_EDIT = {
    ...Z_IMAGE,
    id: "torch_only_edit",
    name: "Torch-only Edit",
    capabilities: ["edit_image"],
    macSupport: { supported: true, features: { edit: false, reference: false } },
  };

  const modelOptionValues = () => [...field(container, "Model").options].map((option) => option.value);
  const modeButton = (label) =>
    [...document.body.querySelectorAll(".mode-tabs button")].find((button) => button.textContent === label);

  it("Text tab lists only text_to_image models, excluding edit-only and character-only (sc-5549)", async () => {
    await render(baseContext({ imageModels: [EDIT_ONLY, T2I, T2I_ALTERNATE, CHARACTER_ONLY] }));

    const options = modelOptionValues();
    expect(options).toContain("t2i_only");
    expect(options).toContain("alternate_t2i_model");
    expect(options).not.toContain("edit_only");
    expect(options).not.toContain("character_only");
  });

  it("keeps Text empty and actionable when only edit/reference models are installed", async () => {
    const context = baseContext({ imageModels: [EDIT_ONLY, CHARACTER_ONLY] });
    await render(context);

    expect(modelOptionValues()).toEqual([]);
    expect(container.textContent).toContain("No installed model supports Text generation.");
    expect(
      [...container.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate")).disabled,
    ).toBe(true);

    await click(
      [...container.querySelectorAll("button")].find((button) => button.textContent === "Browse models"),
    );
    expect(context.setActiveView).toHaveBeenCalledWith("Models");

    // The empty Text picker must not strand the other valid modes.
    await click(modeButton("Edit"));
    await act(async () => {});
    expect(modelOptionValues()).toEqual(["edit_only"]);
    expect(field(container, "Model").value).toBe("edit_only");
  });

  it("accepts absent legacy capability metadata but rejects an explicit empty list", async () => {
    await render(baseContext({
      imageModels: [EXPLICITLY_UNSUPPORTED, LEGACY_NO_CAPABILITIES],
    }));

    expect(modelOptionValues()).toEqual(["legacy_model"]);
    expect(modelOptionValues()).not.toContain("unsupported_model");
  });

  it("rejects a programmatic Generate submit with a stale mode-incompatible restored model", async () => {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({ mode: "text_to_image", model: "edit_only" }),
    );
    const context = baseContext({
      createImageJob: vi.fn(),
      imageModels: [EDIT_ONLY, CHARACTER_ONLY],
    });
    await render(context);

    await act(async () => {
      container.querySelector("form").dispatchEvent(
        new Event("submit", { bubbles: true, cancelable: true }),
      );
    });

    expect(context.createImageJob).not.toHaveBeenCalled();
    expect(container.querySelector('[role="alert"]')?.textContent).toContain(
      "supports Text generation",
    );
  });

  it("rejects a programmatic batch run with a stale mode-incompatible restored model", async () => {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        mode: "text_to_image",
        model: "edit_only",
        batchMode: true,
        batchPromptsText: "first prompt\nsecond prompt",
      }),
    );
    const context = baseContext({
      createImageJob: vi.fn(),
      imageModels: [EDIT_ONLY, CHARACTER_ONLY],
    });
    await render(context);

    const runBatch = [...container.querySelectorAll("button")].find((button) =>
      button.textContent.includes("Run batch"),
    );
    expect(runBatch.disabled).toBe(true);

    // Exercise the React handler itself, bypassing the browser's disabled-button
    // suppression. runBatch must independently enforce eligibility.
    const reactPropsKey = Object.keys(runBatch).find((key) => key.startsWith("__reactProps"));
    await act(async () => {
      await runBatch[reactPropsKey].onClick();
    });

    expect(context.createImageJob).not.toHaveBeenCalled();
    expect(container.querySelector(".batch-warning[role='alert']")?.textContent).toContain(
      "supports Text generation",
    );
  });

  it("enables the Mac Edit tab when any available model supports edit mode (sc-5589)", async () => {
    await render(
      baseContext({
        imageModels: [LANE_MODEL, TORCH_ONLY_EDIT, QWEN_EDIT],
        macCapabilities: MAC_CAPS,
      }),
    );

    expect(field(container, "Model").value).toBe("test_lane_model");
    expect(modeButton("Edit").disabled).toBe(false);

    await click(modeButton("Edit"));
    await act(async () => {});

    expect(modeButton("Edit").className).toContain("active");
    expect(field(container, "Model").value).toBe("qwen_image_edit");
    expect(modelOptionValues()).toEqual(["qwen_image_edit"]);
  });

  it("disables the Mac Edit tab when no available model supports edit mode", async () => {
    await render(
      baseContext({
        imageModels: [LANE_MODEL, TORCH_ONLY_EDIT],
        macCapabilities: MAC_CAPS,
      }),
    );

    expect(modeButton("Edit").disabled).toBe(true);
    expect(modeButton("Edit").title).toBe("No available Mac model supports this mode.");
  });

  const openAdvanced = async (root) => openSettingsTab("Model", root);
  const openFinish = async (root) => openSettingsTab("Upscale & finish", root);

  // Generation-time quant-tier toggle (sc-8515). A quant-matrix model exposes per-tier install
  // state; the studio renders a picker only when >1 tier is installed, and routes the pick via
  // advanced.mlxQuantize (bf16→0, q8→8, q4→4). `installed` lists which tier keys are on disk.
  const matrixModel = (installed, defaultTier = "q4") => ({
    ...Z_IMAGE,
    id: "z_image_turbo",
    hasVariantMatrix: true,
    variants: ["q4", "q8", "bf16"].map((tier) => ({
      variant: tier,
      default: tier === defaultTier,
      installState: installed.includes(tier) ? "installed" : "missing",
    })),
  });
  const tierPicker = (root) =>
    [...root.querySelectorAll("label.quant-tier-picker select")][0] ?? null;
  const generateButton = () =>
    [...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate"));
  const clickGenerate = () => clickReadyGenerate(generateButton);

  it("explains saving a converted dense checkpoint and submits the chosen quant", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-saved-quant" }));
    const imported = {
      ...Z_IMAGE, id: "sick_ollie", name: "Sick Ollie", family: "krea_2", catalogScope: "user",
      hasVariantMatrix: false, runtimeQuantTiers: ["q4", "q8", "bf16"],
      sourceConversion: { sourceLabel: "BF16", targetTiers: ["q4", "q8"], persistence: "resolved_artifact_cache" },
    };
    await render(baseContext({ createImageJob, imageModels: [imported], macCapabilities: MAC_CAPS }));
    setSelect(field(container, "Model"), imported.id);
    const picker = tierPicker(container);
    expect(picker).toBeTruthy();
    setSelect(picker, "q4");
    expect(container.textContent).toContain("First use quantizes and saves a Q4 copy");
    expect(container.textContent).toContain("Later generations reuse the saved weights");
    await clickGenerate();
    expect(createImageJob.mock.calls.at(-1)[0].advanced.mlxQuantize).toBe(4);
    setSelect(tierPicker(container), "bf16");
    expect(container.textContent).not.toContain("First use quantizes and saves");
  });

  it.each(["Scaled FP8 (E4M3)", "INT8-ConvRot", "NVFP4"])("shows %s as read-only and restores builtin selection", async (label) => {
    const createImageJob = vi.fn(async () => ({ id: "job-fixed-source" }));
    const builtin = matrixModel(["q4", "q8"]);
    const imported = {
      ...Z_IMAGE,
      id: "community_krea",
      name: "Community Krea",
      family: "krea_2",
      catalogScope: "user",
      runtimeQuantTiers: ["q4", "q8", "bf16"],
      sourcePrecision: { label },
    };
    await render(baseContext({ createImageJob, imageModels: [builtin, imported], macCapabilities: MAC_CAPS }));
    setSelect(field(container, "Model"), imported.id);
    await openAdvanced(container);
    expect(container.querySelector(".settings-field-tier strong").textContent).toBe(label);
    expect(tierPicker(container)).toBeNull();
    await clickGenerate();
    const payload = createImageJob.mock.calls.at(-1)[0];
    expect(payload.model).toBe(imported.id);
    for (const key of ["quantTier", "mlxQuantize", "convRot", "mlxQuantizeExplicit"]) {
      expect(payload.advanced).not.toHaveProperty(key);
    }
    setSelect(field(container, "Model"), builtin.id);
    expect(tierPicker(container)).toBeTruthy();
    expect(container.querySelector(".settings-field-tier strong")).toBeNull();
  });

  it("shows ALL possible tiers, disabling the un-installed ones (sc-8515, availability guard)", async () => {
    await render(baseContext({ imageModels: [matrixModel(["q4", "bf16"])], macCapabilities: MAC_CAPS }));
    await act(async () => {});
    // Quant tier is an everyday Model & output knob, open by default — not behind a
    // disclosure (sc-15374).
    expect(document.body.querySelector('[role="tabpanel"][data-panel="model"] label.quant-tier-picker')).toBeTruthy();
    const picker = tierPicker(container);
    expect(picker).toBeTruthy();
    const options = [...picker.options].map((o) => o.value);
    // Every declared tier appears (smallest→largest) so the un-downloaded q8 is DISCOVERABLE…
    expect(options).toEqual(["q4", "q8", "bf16"]);
    // …but only the installed tiers are selectable; q8 (declared, not installed) is disabled so it can
    // never be picked or sent.
    const disabledByTier = Object.fromEntries([...picker.options].map((o) => [o.value, o.disabled]));
    expect(disabledByTier).toEqual({ q4: false, q8: true, bf16: false });
  });

  it("shows the picker with a single installed tier, disabling the un-downloaded rest (sc-8515)", async () => {
    await render(baseContext({ imageModels: [matrixModel(["q4"])], macCapabilities: MAC_CAPS }));
    await openAdvanced(container);
    await act(async () => {});
    const picker = tierPicker(container);
    // Even with one tier installed the picker now shows, so the other tiers are discoverable (greyed)…
    expect(picker).toBeTruthy();
    expect(picker.value).toBe("q4");
    // …and only the installed q4 is selectable; q8/bf16 are disabled and unsendable.
    const disabledByTier = Object.fromEntries([...picker.options].map((o) => [o.value, o.disabled]));
    expect(disabledByTier).toEqual({ q4: false, q8: true, bf16: true });
  });

  it("hides the picker when only ONE tier is possible at all — nothing to choose (sc-8515)", async () => {
    const singleTier = {
      ...Z_IMAGE,
      id: "z_image_turbo",
      hasVariantMatrix: true,
      variants: [{ variant: "q4", default: true, installState: "installed" }],
    };
    await render(baseContext({ imageModels: [singleTier], macCapabilities: MAC_CAPS }));
    await openAdvanced(container);
    await act(async () => {});
    expect(tierPicker(container)).toBeFalsy();
  });

  it("hides the picker for a model with no variant matrix (sc-8515)", async () => {
    await render(baseContext({ imageModels: [Z_IMAGE], macCapabilities: MAC_CAPS }));
    await openAdvanced(container);
    await act(async () => {});
    expect(tierPicker(container)).toBeFalsy();
  });

  // PiD decode and Upscale both super-resolve, so they're mutually exclusive: enabling one
  // disables the other (and the upscale sub-controls).
  it("makes PiD and Upscale mutually exclusive in Advanced", async () => {
    const PID_MODEL = {
      ...Z_IMAGE,
      id: "qwen_image",
      name: "Qwen Image",
      ui: { pid: { checkpointId: "pid_qwenimage" } },
    };
    await render(
      baseContext({
        imageModels: [PID_MODEL],
        models: [{ id: "pid_qwenimage", installState: "installed" }],
      }),
    );
    await openFinish(container);
    await act(async () => {});

    const pid = () => container.querySelector('.pid-decoder-toggle input[type="checkbox"]');
    const upscale = () => container.querySelector('.upscale-toggle input[type="checkbox"]');
    expect(pid()).toBeTruthy();
    expect(upscale()).toBeTruthy();
    // Both start enabled.
    expect(pid().disabled).toBe(false);
    expect(upscale().disabled).toBe(false);

    // PiD on → Upscale + its Scale/Engine sub-controls disable.
    await act(async () => pid().click());
    expect(upscale().disabled).toBe(true);
    expect(field(container, "Scale").disabled).toBe(true);
    expect(field(container, "Engine").disabled).toBe(true);

    // PiD off, Upscale on → PiD disables.
    await act(async () => pid().click());
    await act(async () => upscale().click());
    expect(pid().disabled).toBe(true);
  });

  it("shows Hires.fix settings for img2img models and keeps it exclusive with Upscale", async () => {
    const HIRES_MODEL = {
      ...Z_IMAGE,
      id: "krea_2_turbo",
      name: "Krea 2 Turbo",
      family: "krea_2",
      ui: { img2img: true },
      image: { supportsGuidance: false, supportsNegativePrompt: false },
    };
    await render(baseContext({ imageModels: [HIRES_MODEL], models: [HIRES_MODEL] }));
    await openFinish(container);
    await act(async () => {});

    const hires = () => container.querySelector('.hires-fix-toggle input[type="checkbox"]');
    const upscale = () => container.querySelector('.upscale-toggle input[type="checkbox"]');
    expect(hires()).toBeTruthy();
    expect(hires().disabled).toBe(false);
    expect(field(container, "Hires Steps")).toBeFalsy();

    await act(async () => hires().click());
    expect(field(container, "Hires Steps").value).toBe("0");
    expect(field(container, "Denoising Strength").value).toBe("0.7");
    expect(field(container, "Upscale by").value).toBe("2");
    expect(field(container, "Hires CFG Scale").placeholder).toBe("Inherit");
    expect(field(container, "Hires CFG Scale").disabled).toBe(true);
    expect(upscale().checked).toBe(false);

    await act(async () => upscale().click());
    expect(upscale().checked).toBe(true);
    expect(hires().checked).toBe(false);
    expect(field(container, "Hires Steps")).toBeFalsy();
  });

  it("still sends the resolved tier's mlxQuantize when only one tier is installed (sc-12090)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [matrixModel(["q4"])],
        macCapabilities: MAC_CAPS,
      }),
    );
    await openAdvanced(container);
    await act(async () => {});
    // The picker now shows (with q8/bf16 disabled) and q4 — the only installed tier — is selected…
    const picker = tierPicker(container);
    expect(picker).toBeTruthy();
    expect(picker.value).toBe("q4");
    await clickGenerate();
    // …and the resolved tier (q4) rides the payload, so the worker budgets/loads THAT tier instead of
    // defaulting to q8 against a tier the user never downloaded (#1516). It is NOT a deliberate pick (no
    // sticky), so the explicit marker is absent — the worker may capability-downtier.
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(4);
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("mlxQuantizeExplicit");
  });

  it("omits advanced.mlxQuantize on Generate for a model with no variant matrix (sc-8515)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({ createImageJob, imageModels: [Z_IMAGE], macCapabilities: MAC_CAPS }),
    );
    await openAdvanced(container);
    await act(async () => {});
    expect(tierPicker(container)).toBeFalsy();
    await clickGenerate();
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("mlxQuantize");
  });

  it("defaults to the declared default tier and sends its mlxQuantize on Generate (sc-8515)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [matrixModel(["q4", "q8", "bf16"], "q4")],
        macCapabilities: MAC_CAPS,
      }),
    );
    await openAdvanced(container);
    await act(async () => {});
    expect(tierPicker(container).value).toBe("q4");
    await clickGenerate();
    // Default q4 → mlxQuantize 4.
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(4);
  });

  it("routes the selected tier through advanced.mlxQuantize (bf16→0, sc-8515)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [matrixModel(["q4", "bf16"])],
        macCapabilities: MAC_CAPS,
      }),
    );
    await openAdvanced(container);
    await act(async () => {});
    setSelect(tierPicker(container), "bf16");
    await act(async () => {});
    // Reload-always: switching surfaces a transient "loading" note.
    expect(container.querySelector("label.quant-tier-picker [role='status']")).toBeTruthy();
    await clickGenerate();
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(0);
  });

  it("routes q8 through advanced.mlxQuantize as 8 (sc-8515)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [matrixModel(["q8", "bf16"])],
        macCapabilities: MAC_CAPS,
      }),
    );
    await openAdvanced(container);
    await act(async () => {});
    setSelect(tierPicker(container), "q8");
    await act(async () => {});
    await clickGenerate();
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(8);
  });

  // Per-model quality floor (sc-10731). A floored convert-at-install model (Anima base = q8 floor) is a
  // decoupled `mlxTiers` model: the DEFAULT clamps UP to the floor, and an EXPLICIT below-floor pick is
  // honored (never silently switched) but flagged with a non-blocking advisory.
  // `floor` is passed explicitly (no default) so `undefined` yields a genuinely non-floored model.
  const flooredModel = (mlxTiers, floor) => ({
    ...Z_IMAGE,
    id: "anima_base",
    name: "Anima 2B",
    hasVariantMatrix: false,
    variants: undefined,
    mlxTiers,
    minQualityTier: floor,
  });
  const floorNote = () => container.querySelector(".quant-tier-floor-note");

  it("floors the default tier to q8 and flags an explicit below-floor pick (sc-10731)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    // Even with the global default set to q4, the q8-floored model clamps the DEFAULT up to q8.
    window.localStorage.setItem("sceneworks-default-generation-quality", "q4");
    await render(
      baseContext({
        createImageJob,
        imageModels: [flooredModel(["q4", "q8"], "q8")],
        macCapabilities: MAC_CAPS,
      }),
    );
    await openAdvanced(container);
    await act(async () => {});
    const picker = tierPicker(container);
    expect(picker).toBeTruthy();
    // Acceptance #1: global q4 + floored model → q8 (floored), and no advisory at the floor.
    expect(picker.value).toBe("q8");
    expect(floorNote()).toBeFalsy();
    // Acceptance #2: explicitly pick the below-floor q4 → honored (value stays q4) + advisory appears.
    setSelect(picker, "q4");
    await act(async () => {});
    expect(tierPicker(container).value).toBe("q4");
    expect(floorNote()).toBeTruthy();
    expect(floorNote().textContent).toContain("Your pick is honored.");
    // The explicit q4 is honored on Generate (not switched back to the floor).
    await clickGenerate();
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(4);
  });

  it("does not call a DERIVED below-floor tier the user's honored pick (sc-22246)", async () => {
    // A variant-matrix model's clean fallback is q8 → q4, so with its q8 floor not installed the
    // derived default lands on q4 — below the floor — without any user pick.
    const model = { ...matrixModel(["q4", "bf16"]), minQualityTier: "q8" };
    await render(baseContext({ imageModels: [model], macCapabilities: MAC_CAPS }));
    await openAdvanced(container);
    await act(async () => {});
    expect(tierPicker(container).value).toBe("q4");
    expect(floorNote()).toBeTruthy();
    expect(floorNote().textContent).not.toContain("Your pick is honored.");
    expect(container.querySelector(".quant-tier-suggested-note")).toBeTruthy();
  });

  it("does not flag or clamp a NON-floored model's q4 default (sc-10731, acceptance #3)", async () => {
    // Same convert-at-install shape but no floor → the global q4 default is honored, no advisory.
    window.localStorage.setItem("sceneworks-default-generation-quality", "q4");
    await render(
      baseContext({
        imageModels: [flooredModel(["q4", "q8"], undefined)],
        macCapabilities: MAC_CAPS,
      }),
    );
    await openAdvanced(container);
    await act(async () => {});
    expect(tierPicker(container).value).toBe("q4");
    expect(floorNote()).toBeFalsy();
  });

  // Per-(screen, model) sticky last-tier (sc-10727 / epic 10721). An explicit pick is persisted and
  // reused as the default on the next visit to that model on this screen, surviving app restarts.
  it("persists the explicit tier pick per (screen, model) across a remount, above the declared default (sc-10727)", async () => {
    // All three tiers installed; declared default is q4.
    const model = matrixModel(["q4", "q8", "bf16"], "q4");
    await render(baseContext({ imageModels: [model], macCapabilities: MAC_CAPS }));
    await openAdvanced(container);
    await act(async () => {});
    // First visit: seeds on the declared default (no sticky stored yet).
    expect(tierPicker(container).value).toBe("q4");
    // User explicitly picks q8 → written to the persistent per-(screen, model) store.
    setSelect(tierPicker(container), "q8");
    await act(async () => {});
    expect(tierPicker(container).value).toBe("q8");
    // A deliberate pick is not labelled a suggestion (sc-22246).
    expect(container.querySelector(".quant-tier-suggested-note")).toBeFalsy();

    // Simulate an app restart: tear the tree down and mount a FRESH one (React state is gone; only
    // the persisted sticky survives), then re-render the SAME model. (The Advanced panel's open
    // state persists in the studio-settings blob, so it may already be open — guard the toggle.)
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render(baseContext({ imageModels: [model], macCapabilities: MAC_CAPS }));
    if (!tierPicker(container)) {
      await openAdvanced(container);
      await act(async () => {});
    }
    // The sticky q8 now seeds the picker, winning over the declared default q4 — persistence +
    // precedence (sticky > declared/base default) proven end-to-end. Still a chosen tier, not a suggestion.
    expect(tierPicker(container).value).toBe("q8");
    expect(container.querySelector(".quant-tier-suggested-note")).toBeFalsy();
  });

  it("labels a derived tier as a suggestion until the user keeps it, which makes it explicit (sc-22246)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const model = matrixModel(["q4", "q8", "bf16"], "q4");
    await render(baseContext({ createImageJob, imageModels: [model], macCapabilities: MAC_CAPS }));
    await openAdvanced(container);
    await act(async () => {});
    const note = () => container.querySelector(".quant-tier-suggested-note");
    // No sticky: q4 is a derived default — the picker says so, and the payload leaves it clampable.
    expect(tierPicker(container).value).toBe("q4");
    expect(note()).toBeTruthy();
    await clickGenerate();
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(4);
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("mlxQuantizeExplicit");

    // Keeping the suggested tier affirms it without switching tiers: the label goes away and the
    // same tier now rides the payload as a deliberate pick the worker honors.
    const keep = note().querySelector("button");
    expect(keep.getAttribute("aria-label")).toBe("Keep Q4 (smallest) as your pick");
    await click(keep);
    expect(tierPicker(container).value).toBe("q4");
    expect(note()).toBeFalsy();
    await clickGenerate();
    expect(createImageJob.mock.calls[1][0].advanced.mlxQuantize).toBe(4);
    expect(createImageJob.mock.calls[1][0].advanced.mlxQuantizeExplicit).toBe(true);
  });

  it("keeps the sticky independent per model — a pick on model X does not affect model Y (sc-10727)", async () => {
    const modelX = matrixModel(["q4", "q8", "bf16"], "q4");
    const modelY = { ...matrixModel(["q4", "q8", "bf16"], "q4"), id: "other_model", name: "Other Model" };

    await render(baseContext({ imageModels: [modelX], macCapabilities: MAC_CAPS }));
    await openAdvanced(container);
    await act(async () => {});
    setSelect(tierPicker(container), "q8");
    await act(async () => {});
    expect(tierPicker(container).value).toBe("q8");

    // Fresh mount, render a DIFFERENT model (Y). Its picker seeds on its OWN default (q4), untouched
    // by X's q8 sticky — a global (non-model-keyed) store would wrongly surface q8 here. (Advanced
    // may already be open from the persisted studio-settings blob — guard the toggle.)
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render(baseContext({ imageModels: [modelY], macCapabilities: MAC_CAPS }));
    if (!tierPicker(container)) {
      await openAdvanced(container);
      await act(async () => {});
    }
    expect(tierPicker(container).value).toBe("q4");
  });
});

describe("ImageStudio structured-prompt recipe round-trip (sc-6147)", () => {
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

  const IDEOGRAM = {
    ...Z_IMAGE,
    id: "ideogram_4",
    name: "Ideogram 4",
    family: "ideogram",
    capabilities: ["text_to_image"],
    structuredPrompt: true,
  };

  const CAPTION = {
    high_level_description: "A red fox in the snow",
    compositional_deconstruction: {
      background: "A snowy pine forest",
      elements: [{ type: "obj", desc: "a red fox sitting upright" }],
    },
  };

  const generateButton = () =>
    [...document.body.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate"));

  it("restores the builder from a recipe, then re-emits the same caption + blob on Generate", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const structuredPrompt = buildStructuredPromptRecipe({
      intent: "a red fox in the snow",
      caption: CAPTION,
      magicPromptBackend: "prompt_refine",
    });
    await render(
      baseContext({
        createImageJob,
        imageModels: [IDEOGRAM],
        studioLaunch: {
          id: "launch-1",
          view: "Image",
          assetId: "asset-1",
          // Mirrors a stored Ideogram asset: prompt = serialized caption, with the
          // full structured-prompt blob under rawAdapterSettings.structuredPrompt.
          recipe: {
            model: "ideogram_4",
            mode: "text_to_image",
            prompt: serializeCaption(CAPTION),
            rawAdapterSettings: { structuredPrompt },
          },
        },
      }),
    );

    // Restore selected the structured model and rehydrated the builder (Generate is
    // enabled, which requires a valid, non-empty caption in the form — not plain text).
    expect(field(container, "Model").value).toBe("ideogram_4");
    await vi.waitFor(() => expect(generateButton().disabled).toBe(false));
    expect(generateButton().disabled).toBe(false);

    await click(generateButton());

    const payload = createImageJob.mock.calls[0][0];
    // Top-level prompt is the canonical serialized caption — byte-identical to source.
    expect(payload.prompt).toBe(serializeCaption(CAPTION));
    // The full structured-prompt blob round-trips through advanced (→ rawAdapterSettings).
    expect(payload.advanced.structuredPrompt.caption).toEqual(CAPTION);
    expect(payload.advanced.structuredPrompt.intent).toBe("a red fox in the snow");
    expect(payload.advanced.structuredPrompt.magicPromptBackend).toBe("prompt_refine");
    expect(payload.advanced.structuredPrompt.runtimePrompt).toBe(serializeCaption(CAPTION));
  });

  it("does not attach a structured-prompt blob for non-structured models", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({ createImageJob, imageModels: [Z_IMAGE] }));

    await click(generateButton());

    const payload = createImageJob.mock.calls[0][0];
    expect(payload.advanced.structuredPrompt).toBeUndefined();
  });
});

describe("ImageStudio reference-image → JSON caption (epic 8102, sc-8108)", () => {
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

  const IDEOGRAM = {
    ...Z_IMAGE,
    id: "ideogram_4",
    name: "Ideogram 4",
    family: "ideogram",
    capabilities: ["text_to_image"],
    structuredPrompt: true,
  };

  const REF_ASSET = {
    id: "ref-asset-1",
    type: "image",
    projectId: "project_1",
    file: { path: "uploads/ref.png", mimeType: "image/png" },
  };

  // sc-8110: the reference-image flow goes live only when the vision captioner is installed (the
  // ModelAvailabilityGate gates it). Supply the catalog entry so the live picker + button render.
  const VISION_MODEL_INSTALLED = {
    id: VISION_CAPTION_MODEL_ID,
    type: "utility",
    macOnly: false, // cross-platform as of sc-8116 (epic 8103) — matches the real catalog entry
    installState: "installed",
  };

  // The vision model reply carries a grounded bbox; parseVisionCaption KEEPS bboxes (strips only
  // aspect_ratio), so the injected caption must still carry the box.
  const VISION_REPLY = JSON.stringify({
    aspect_ratio: "1:1",
    high_level_description: "a red fox in the snow",
    compositional_deconstruction: {
      background: "a snowy forest",
      elements: [{ type: "obj", bbox: [100, 100, 600, 600], desc: "a red fox" }],
    },
  });

  const buttonByText = (text) =>
    [...document.body.querySelectorAll("button")].find((b) => b.textContent.trim() === text);

  // Switch the structured builder to its Plain-text tab, where the reference-image flow lives.
  async function openPlainTab() {
    const plainTab = [...document.body.querySelectorAll(".structured-mode button")].find(
      (b) => b.textContent.trim() === "Plain text",
    );
    await click(plainTab);
  }

  const LOOP_MODEL = {
    id: "vision_sensenova_loop_9b", name: "SenseNova-Loop-9B", type: "utility",
    variants: [{ variant: "q4", installState: "installed" }, { variant: "q8", installState: "installed" }],
  };

  async function selectLoopReference() {
    await act(async () => {
      const modelSelect = document.body.querySelector(".structured-reference select");
      modelSelect.value = "loop";
      modelSelect.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await act(async () => {
      const tierSelect = document.body.querySelectorAll(".structured-reference select")[1];
      tierSelect.value = "q8";
      tierSelect.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await click(buttonByText("Select reference image"));
    await click(document.body.querySelector(".asset-picker-card"));
    await click(buttonByText("Use Selection"));
  }

  it("selects Loop, reports an invalid JSON caption, and keeps grounded boxes on retry", async () => {
    const imageCaption = vi.fn()
      .mockResolvedValueOnce("The reply is malformed.")
      .mockResolvedValueOnce(VISION_REPLY);
    await render(baseContext({ imageModels: [IDEOGRAM], models: [LOOP_MODEL], assets: [REF_ASSET], imageCaption }));
    await openPlainTab();
    await selectLoopReference();
    await click(buttonByText("✨ Generate JSON from image"));
    expect(document.body.querySelector(".structured-reference [role=alert]").textContent).toMatch(/json/i);
    expect(document.body.querySelector('[aria-label="Caption preview"]')).toBeNull();
    await click(buttonByText("✨ Generate JSON from image"));
    expect(imageCaption).toHaveBeenCalledTimes(2);
    for (const [arg] of imageCaption.mock.calls) {
      expect(arg).toMatchObject({ sourceAssetId: REF_ASSET.id, model: "sensenova/SenseNova-Loop-9B", variant: "q8" });
    }
    expect(document.body.querySelector('[aria-label="Caption preview"]').textContent).toContain("100");
  });

  it("writes Ideogram's caption with an installed Qwen4 tier (SW-7384)", async () => {
    const imageCaption = vi.fn(async () => VISION_REPLY);
    const qwen4 = { id: "vision_describe_qwen4_35b_a3b", type: "utility", variants: [{ variant: "q4", installState: "installed" }] };
    await render(baseContext({ imageModels: [IDEOGRAM], models: [VISION_MODEL_INSTALLED, qwen4], assets: [REF_ASSET], imageCaption }));
    await openPlainTab();
    const select = document.body.querySelector(".structured-reference select");
    expect(select.value).toBe("default");
    await act(async () => {
      select.value = "qwen4:q4";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await click(buttonByText("Select reference image"));
    await click(document.body.querySelector(".asset-picker-card"));
    await click(buttonByText("Use Selection"));
    await click(buttonByText("✨ Generate JSON from image"));
    expect(imageCaption).toHaveBeenCalledWith(expect.objectContaining({
      sourceAssetId: REF_ASSET.id, model: "aimeri/Qwen4-35B-A3B-heretic", variant: "q4",
    }));
    expect(document.body.querySelector('[aria-label="Caption preview"]').textContent).toContain("a red fox");
  });

  it.each([
    ["Gemma 4 31B", "vision_describe_gemma4_31b", "gemma4-31b:q4", "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2", "q4"],
    ["Gemma 4 26B-A4B", "vision_describe_gemma4_26b_a4b", "gemma4-26b-a4b:q8", "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated", "q8"],
  ])("writes Ideogram's caption with an installed %s tier (SW-7415)", async (_name, id, value, repo, variant) => {
    const imageCaption = vi.fn(async () => VISION_REPLY);
    const describer = { id, type: "utility", variants: [{ variant, installState: "installed" }] };
    await render(baseContext({ imageModels: [IDEOGRAM], models: [VISION_MODEL_INSTALLED, describer], assets: [REF_ASSET], imageCaption }));
    await openPlainTab();
    const select = document.body.querySelector(".structured-reference select");
    expect(select.value).toBe("default");
    await act(async () => {
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await click(buttonByText("Select reference image"));
    await click(document.body.querySelector(".asset-picker-card"));
    await click(buttonByText("Use Selection"));
    await click(buttonByText("✨ Generate JSON from image"));
    expect(imageCaption).toHaveBeenCalledWith(expect.objectContaining({
      sourceAssetId: REF_ASSET.id, model: repo, variant,
    }));
    expect(document.body.querySelector('[aria-label="Caption preview"]').textContent).toContain("a red fox");
  });

  it.each([[undefined, "A fox sits in the snow."], ["tags", "fox, sitting, snow"]])(
    "selects Loop and preserves the target's %s description style", async (captionStyle, text) => {
      const imageDescribe = vi.fn(async () => text);
      await render(baseContext({ imageModels: [{ ...Z_IMAGE, captionStyle }], models: [LOOP_MODEL], assets: [REF_ASSET], imageDescribe }));
      await click(promptToolButton("Prompt from image"));
      await selectLoopReference();
      await click(buttonByText("✨ Describe image"));
      expect(imageDescribe).toHaveBeenCalledWith(expect.objectContaining({
        sourceAssetId: REF_ASSET.id, model: "sensenova/SenseNova-Loop-9B", variant: "q8", captionStyle,
      }));
      expect(document.body.querySelector('textarea[aria-label="Prompt"]').value).toBe(text);
    },
  );

  it("shows the reference-image flow for Ideogram 4 in text-to-image mode", async () => {
    await render(
      baseContext({ imageModels: [IDEOGRAM], models: [VISION_MODEL_INSTALLED], imageCaption: vi.fn() }),
    );
    await openPlainTab();
    expect(buttonByText("✨ Generate JSON from image")).toBeTruthy();
    expect(document.body.querySelector(".structured-reference")).toBeTruthy();
  });

  it("gates the reference flow behind a download offer when the captioner is missing (sc-8110)", async () => {
    await render(
      baseContext({
        imageModels: [IDEOGRAM],
        models: [{ ...VISION_MODEL_INSTALLED, installState: "missing", recommended: true, name: "Vision Captioner" }],
        imageCaption: vi.fn(),
      }),
    );
    await openPlainTab();
    // The section is present (Ideogram 4 + t2i), but the live button is hidden behind the gate.
    expect(document.body.querySelector(".structured-reference")).toBeTruthy();
    expect(buttonByText("✨ Generate JSON from image")).toBeFalsy();
    expect(document.body.querySelector(".model-availability-gate")).toBeTruthy();
    expect(buttonByText("Download")).toBeTruthy();
  });

  it("captions a reference image into the builder, keeping bboxes (sc-8108)", async () => {
    const imageCaption = vi.fn(async () => VISION_REPLY);
    await render(
      baseContext({ imageModels: [IDEOGRAM], models: [VISION_MODEL_INSTALLED], assets: [REF_ASSET], imageCaption }),
    );
    await openPlainTab();

    // Pick the reference through the asset picker modal so the button enables.
    await click(buttonByText("Select reference image"));
    await click(document.body.querySelector(".asset-picker-card"));
    await click(buttonByText("Use Selection"));

    await click(buttonByText("✨ Generate JSON from image"));
    await act(async () => {});

    // Dispatched with the asset id, the project id, and the vision model's HF repo string.
    expect(imageCaption).toHaveBeenCalledTimes(1);
    const arg = imageCaption.mock.calls[0][0];
    expect(arg.sourceAssetId).toBe("ref-asset-1");
    expect(arg.projectId).toBe("project_1");
    expect(arg.model).toBe("huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated");

    // The builder is populated (it switched to the form) and the grounded bbox survived.
    const preview = document.body.querySelector('[aria-label="Caption preview"]');
    expect(preview).toBeTruthy();
    expect(preview.textContent).toContain("a red fox");
    expect(preview.textContent).toContain("100");
    // aspect_ratio is NOT a schema key and must be stripped.
    expect(preview.textContent).not.toContain("aspect_ratio");
  });
});

describe("ImageStudio Ideogram 4 auto-expand on plain-text Generate (sc-6501)", () => {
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

  const IDEOGRAM = {
    ...Z_IMAGE,
    id: "ideogram_4",
    name: "Ideogram 4",
    family: "ideogram",
    capabilities: ["text_to_image"],
    structuredPrompt: true,
  };

  const REFINE_READY = { id: PROMPT_REFINE_MODEL_ID, name: "Prompt Refiner", installState: "ready" };

  // A raw magic-prompt model reply (JSON string), as the worker would return it. `onMagicExpand`
  // runs it through parseMagicPromptCaption, so the caption the studio sends is EXPANDED.
  const RAW_CAPTION = JSON.stringify({
    aspect_ratio: "1:1",
    high_level_description: "A red fox on a sunny beach",
    compositional_deconstruction: {
      background: "a sunlit sandy beach with gentle waves",
      elements: [{ type: "obj", desc: "a red fox sitting on the sand" }],
    },
  });
  const EXPANDED = parseMagicPromptCaption(RAW_CAPTION).caption;

  const buttonByText = (text) =>
    [...document.body.querySelectorAll("button")].find((b) => b.textContent.trim() === text);
  const generateButton = () => studioGenerateButton();

  function setTextArea(element, value) {
    const setter = Object.getOwnPropertyDescriptor(
      window.HTMLTextAreaElement.prototype,
      "value",
    ).set;
    setter.call(element, value);
    element.dispatchEvent(new window.Event("input", { bubbles: true }));
  }

  async function enterPlainText(text) {
    // Switch the builder to its Plain text tab, then type the idea.
    await click(buttonByText("Plain text"));
    await act(async () => {
      setTextArea(document.body.querySelector('textarea[aria-label="Plain prompt"]'), text);
    });
  }

  it("auto-expands plain text to a JSON caption and never submits raw text", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const magicPrompt = vi.fn(async () => RAW_CAPTION);
    await render(
      baseContext({ createImageJob, magicPrompt, imageModels: [IDEOGRAM], models: [REFINE_READY] }),
    );

    await enterPlainText("a fox on a beach");
    await click(generateButton());
    await act(async () => {});

    expect(magicPrompt).toHaveBeenCalledTimes(1);
    const payload = createImageJob.mock.calls[0][0];
    // The engine receives the serialized JSON caption — NEVER the raw plain text.
    expect(payload.prompt).toBe(serializeCaption(EXPANDED));
    expect(payload.prompt).not.toBe("a fox on a beach");
    // Recipe records the expanded caption, the original idea, and the magic-prompt backend.
    expect(payload.advanced.structuredPrompt.caption).toEqual(EXPANDED);
    expect(payload.advanced.structuredPrompt.intent).toBe("a fox on a beach");
    expect(payload.advanced.structuredPrompt.magicPromptBackend).toBe(PROMPT_REFINE_MODEL_ID);
  });

  it("blocks generation (never raw text) when the prompt-refiner model is missing", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const magicPrompt = vi.fn(async () => RAW_CAPTION);
    await render(
      baseContext({
        createImageJob,
        magicPrompt,
        createModelDownloadJob: vi.fn(),
        imageModels: [IDEOGRAM],
        models: [{ id: PROMPT_REFINE_MODEL_ID, installState: "missing" }],
      }),
    );

    await enterPlainText("a fox on a beach");
    await click(generateButton());
    await act(async () => {});

    expect(magicPrompt).not.toHaveBeenCalled();
    expect(createImageJob).not.toHaveBeenCalled();
    // The block is surfaced (not silently dropped, never sent as raw text).
    const surfaced = [...document.body.querySelectorAll('[role="alert"]')].some((n) =>
      /download the prompt-refiner model/i.test(n.textContent),
    );
    expect(surfaced).toBe(true);
  });
});

describe("ImageStudio PiD decoder toggle (sc-7851)", () => {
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

  // PiD-eligible image model: declares the qwenimage backbone via ui.pid (mirrors the
  // manifest + worker pid_backbone_for). The checkpoint rides the full catalog (`models`)
  // as its own installable entry (sc-7852), distinct from the image-model picker.
  const PID_QWEN = { ...Z_IMAGE, id: "qwen_image", name: "Qwen Image", ui: { pid: { checkpointId: "pid_qwenimage" } } };
  const PID_CKPT = (installState) => ({ id: "pid_qwenimage", type: "utility", installState });

  const openAdvanced = async () => openSettingsTab("Upscale & finish");
  const pidLabel = () =>
    [...document.body.querySelectorAll("label")].find((l) => l.textContent.includes("PiD decoder"));
  const generateButton = () =>
    [...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate"));

  it("shows the toggle (default off) when eligible AND the checkpoint is installed", async () => {
    await render(baseContext({ imageModels: [PID_QWEN], models: [PID_QWEN, PID_CKPT("installed")] }));
    await openAdvanced();
    await act(async () => {});
    const toggle = pidLabel();
    expect(toggle).toBeTruthy();
    // Non-commercial marker is surfaced on the toggle copy.
    expect(toggle.textContent).toContain("Non-Commercial");
    expect(toggle.querySelector('input[type="checkbox"]').checked).toBe(false);
  });

  it("hides the toggle when the checkpoint is present but not installed (fail-closed)", async () => {
    await render(baseContext({ imageModels: [PID_QWEN], models: [PID_QWEN, PID_CKPT("missing")] }));
    await openAdvanced();
    await act(async () => {});
    expect(pidLabel()).toBeFalsy();
  });

  it("hides the toggle when the checkpoint entry is absent from the catalog (today's pre-sc-7852 state)", async () => {
    await render(baseContext({ imageModels: [PID_QWEN], models: [PID_QWEN] }));
    await openAdvanced();
    await act(async () => {});
    expect(pidLabel()).toBeFalsy();
  });

  it("hides the toggle for a non-eligible model even when a PiD checkpoint is installed", async () => {
    await render(baseContext({ imageModels: [Z_IMAGE], models: [Z_IMAGE, PID_CKPT("installed")] }));
    await openAdvanced();
    await act(async () => {});
    expect(pidLabel()).toBeFalsy();
  });

  it("emits advanced.usePid:true only when shown AND toggled on", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({ createImageJob, imageModels: [PID_QWEN], models: [PID_QWEN, PID_CKPT("installed")] }),
    );
    await openAdvanced();
    await act(async () => {});

    // Default off → no usePid in the payload.
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("usePid");

    // Toggle on → usePid:true rides advanced.
    await act(async () => pidLabel().querySelector('input[type="checkbox"]').click());
    await click(generateButton());
    expect(createImageJob.mock.calls[1][0].advanced.usePid).toBe(true);
  });

  const pidTargetSelect = () => document.body.querySelector(".pid-target-select select");

  it("reveals the 2K/4K output selector only when PiD is on (default 4K)", async () => {
    await render(baseContext({ imageModels: [PID_QWEN], models: [PID_QWEN, PID_CKPT("installed")] }));
    await openAdvanced();
    await act(async () => {});
    // Off → no selector.
    expect(pidTargetSelect()).toBeFalsy();
    // On → selector appears, defaulting to 4k.
    await act(async () => pidLabel().querySelector('input[type="checkbox"]').click());
    expect(pidTargetSelect()).toBeTruthy();
    expect(pidTargetSelect().value).toBe("4k");
  });

  it("emits advanced.pidTarget:'2k' only when 2K is picked (4K default omits it)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({ createImageJob, imageModels: [PID_QWEN], models: [PID_QWEN, PID_CKPT("installed")] }),
    );
    await openAdvanced();
    await act(async () => {});
    await act(async () => pidLabel().querySelector('input[type="checkbox"]').click());

    // Default 4K → usePid but no pidTarget.
    await click(generateButton());
    expect(createImageJob.mock.calls[0][0].advanced.usePid).toBe(true);
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("pidTarget");

    // Pick 2K → pidTarget:"2k" rides advanced.
    await act(async () => {
      const select = pidTargetSelect();
      select.value = "2k";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await click(generateButton());
    expect(createImageJob.mock.calls[1][0].advanced.pidTarget).toBe("2k");
  });
});

describe("ImageStudio alternate decoder capability hydration (sc-18315)", () => {
  let container;
  let root;

  const DECODER_ID = "wan_2_1_vae";
  const DECODER_MODEL = {
    ...Z_IMAGE,
    id: "krea_2_turbo",
    name: "Krea 2 Turbo",
    decoders: {
      byBackend: {
        candle: [],
        mlx: [
          {
            id: DECODER_ID,
            label: "Wan 2.1 VAE",
            available: true,
            estimatedSizeBytes: 335544320,
          },
        ],
      },
    },
  };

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

  it("preserves a saved MLX decoder while capabilities are delayed, then restores and submits it", async () => {
    const storageKey = "sceneworks-studio-image-project_1";
    window.localStorage.setItem(
      storageKey,
      JSON.stringify({ model: DECODER_MODEL.id, decoder: DECODER_ID }),
    );
    const createImageJob = vi.fn(async () => ({ id: "job-decoder" }));
    const pendingContext = baseContext({
      createImageJob,
      imageModels: [DECODER_MODEL],
      models: [DECODER_MODEL],
      macCapabilities: { macGatingActive: false, platform: "" },
      macCapabilitiesAuthoritative: false,
      preferencesHydrated: true,
    });

    await render(pendingContext);

    // The inert startup fallback is not Candle evidence: do not reconcile or persist the
    // restored MLX-only selection, and do not let a request silently omit it.
    expect(document.body.querySelector(".alternate-decoder-select")).toBeFalsy();
    expect(JSON.parse(window.localStorage.getItem(storageKey)).decoder).toBe(DECODER_ID);
    const generate = [...document.body.querySelectorAll("button")].find(
      (button) => button.textContent.startsWith("Generate"),
    );
    expect(generate.disabled).toBe(true);
    await act(async () => {
      document.body.querySelector(".studio-shell").dispatchEvent(
        new Event("submit", { bubbles: true, cancelable: true }),
      );
    });
    expect(createImageJob).not.toHaveBeenCalled();

    await render({
      ...pendingContext,
      macCapabilities: { macGatingActive: true, platform: "macos" },
      macCapabilitiesAuthoritative: true,
    });
    await openSettingsTab("Upscale & finish");

    const decoder = document.body.querySelector(".alternate-decoder-select select");
    expect(decoder).toBeTruthy();
    expect(decoder.value).toBe(DECODER_ID);
    expect(generate.disabled).toBe(false);
    await click(generate);
    expect(createImageJob).toHaveBeenCalledTimes(1);
    expect(createImageJob.mock.calls[0][0].advanced.decoder).toBe(DECODER_ID);
  });

  it("keeps a failed capability load recoverable without silently dropping the saved decoder", async () => {
    const storageKey = "sceneworks-studio-image-project_1";
    window.localStorage.setItem(
      storageKey,
      JSON.stringify({ model: DECODER_MODEL.id, decoder: DECODER_ID }),
    );
    const createImageJob = vi.fn(async () => ({ id: "job-native" }));
    const refreshMacCapabilities = vi.fn(async () => false);
    await render(
      baseContext({
        createImageJob,
        imageModels: [DECODER_MODEL],
        models: [DECODER_MODEL],
        macCapabilities: { macGatingActive: false, platform: "" },
        macCapabilitiesAuthoritative: false,
        macCapabilitiesError: "Could not load engine capabilities: API offline",
        macCapabilitiesLoading: false,
        refreshMacCapabilities,
        preferencesHydrated: true,
      }),
    );

    const recovery = document.body.querySelector(".decoder-capability-recovery");
    expect(recovery).toBeTruthy();
    expect(recovery.textContent).toContain("API offline");
    expect(recovery.textContent).toContain("restored decoder has not been changed");
    expect(JSON.parse(window.localStorage.getItem(storageKey)).decoder).toBe(DECODER_ID);

    await click(
      [...recovery.querySelectorAll("button")].find((button) => button.textContent === "Retry"),
    );
    expect(refreshMacCapabilities).toHaveBeenCalledTimes(1);
    expect(JSON.parse(window.localStorage.getItem(storageKey)).decoder).toBe(DECODER_ID);

    await click(
      [...recovery.querySelectorAll("button")].find(
        (button) => button.textContent === "Use Native VAE",
      ),
    );
    expect(document.body.querySelector(".decoder-capability-recovery")).toBeFalsy();
    expect(JSON.parse(window.localStorage.getItem(storageKey)).decoder).toBe("native");

    const generate = [...document.body.querySelectorAll("button")].find(
      (button) => button.textContent.startsWith("Generate"),
    );
    expect(generate.disabled).toBe(false);
    await click(generate);
    expect(createImageJob).toHaveBeenCalledTimes(1);
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("decoder");
  });
});

describe("ImageStudio Image-reference (img2img) tile (epic 8588, sc-8593/sc-10195)", () => {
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

  // Krea-like img2img model: a `ui.img2img` toggle, plain text-to-image capability, no vision
  // captioner in context (baseContext leaves `imageDescribe` undefined → describe flow unavailable).
  const KREA_IMG2IMG = { ...Z_IMAGE, id: "krea_2_turbo", name: "Krea 2 Turbo", ui: { img2img: true } };
  const tileByText = (text) => promptToolButton(text);
  const anyButton = (text) =>
    [...document.body.querySelectorAll("button")].find((b) => b.textContent.includes(text));
  function installFakeImageProbes() {
    const originalImage = global.Image;
    const probes = [];
    class FakeImageProbe {
      constructor() {
        this.naturalWidth = 0;
        this.naturalHeight = 0;
        this.onload = null;
        probes.push(this);
      }

      set src(value) {
        this._src = value;
      }

      get src() {
        return this._src;
      }
    }
    global.Image = FakeImageProbe;
    return { probes, restore: () => { global.Image = originalImage; } };
  }

  describe("normal Edit first-image sizing", () => {
    const portrait = { id: "edit-portrait", type: "image", projectId: "project_1", displayName: "Edit portrait", url: "/portrait.png", status: {} };
    const landscape = { ...portrait, id: "edit-landscape", displayName: "Edit landscape", url: "/landscape.png" };
    const editModel = (multiple = false) => ({ ...Z_IMAGE, id: "test_edit", name: "Edit model",
      capabilities: ["text_to_image", "edit_image"],
      limits: { resolutions: ["1024x1024", "1024x1536", "1536x1024"] },
      ui: multiple ? { multiReference: true } : { editReferences: true },
    });
    const editContext = (model) => baseContext({ assets: [portrait, landscape], imageModels: [model], models: [model] });
    const saveEdit = (extra = {}) => window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: "test_edit", mode: "edit_image", prompt: "Make it gold", resolution: "1024x1024", ...extra,
    }));
    async function pick(label, name) {
      const field = [...container.querySelectorAll(".asset-picker-field")]
        .find((node) => node.querySelector(".asset-picker-label")?.textContent.startsWith(label));
      await click(field.querySelector('button[aria-haspopup="dialog"]'));
      await click([...document.body.querySelectorAll(".asset-picker-card")].find((card) => card.textContent.includes(name)));
      await click(anyButton("Use Selection"));
    }
    async function finishProbe(probe, width, height) {
      probe.naturalWidth = width;
      probe.naturalHeight = height;
      await act(async () => probe.onload());
    }

    it.each(["single", "multiple", "flux3"])("sizes from image 1, preserves manual choices and ignores later images (%s)", async (kind) => {
      const { probes, restore } = installFakeImageProbes();
      const multiple = kind !== "single";
      const model = { ...editModel(multiple), ...(kind === "flux3" ? { id: "flux3_klein", family: "flux3" } : {}) };
      const context = editContext(model);
      saveEdit({ model: model.id, widthOverride: "1024", heightOverride: "1024" });
      try {
        await render(context);
        await pick(multiple ? "Reference images" : "Image 1", "Edit portrait");
        expect(probes).toHaveLength(1);
        await finishProbe(probes[0], 900, 1600);
        expect(imageSize(container)).toBe("1024x1536");
        await click(studioGenerateButton(container));
        await vi.waitFor(() => expect(context.createImageJob).toHaveBeenCalledTimes(1));
        expect(context.createImageJob.mock.calls[0][0]).toMatchObject({ width: 1024, height: 1536 });

        await setImageSize(container, { ratio: "1:1" });
        const manual = imageSize(container);
        await render({ ...context, assets: context.assets.map((asset) => ({ ...asset })), imageModels: [{ ...model }] });
        await pick(multiple ? "Reference images" : "Image 2", "Edit landscape");
        expect(probes).toHaveLength(1);
        expect(imageSize(container)).toBe(manual);
        if (multiple) {
          await click(container.querySelector('button[aria-label="Move image 2 earlier"]'));
        } else {
          await pick("Image 1", "Edit landscape");
        }
        expect(probes).toHaveLength(2);
        await finishProbe(probes[1], 1600, 900);
        expect(imageSize(container)).toBe("1536x1024");
      } finally { restore(); }
    });

    it("sizes from the first ordered MOSS input and follows a reorder", async () => {
      const { probes, restore } = installFakeImageProbes();
      const model = { ...editModel(true), id: "moss_image_base", family: "moss_image" };
      saveEdit({ model: model.id, referenceAssetIds: [portrait.id, landscape.id] });
      try {
        await render(editContext(model));
        await pick("Image 1", "Edit portrait");
        await finishProbe(probes[0], 900, 1600);
        expect(imageSize(container)).toBe("1024x1536");
        await pick("Image 2", "Edit landscape");
        expect(probes).toHaveLength(1);
        await click(container.querySelector('button[aria-label="Move image 2 earlier"]'));
        await finishProbe(probes[1], 1600, 900);
        expect(imageSize(container)).toBe("1536x1024");
      } finally { restore(); }
    });

    it.each([false, true])("preserves the saved size until an image is explicitly picked (global selection: %s)", async (selected) => {
      const { probes, restore } = installFakeImageProbes();
      saveEdit({ sourceAssetId: portrait.id, resolution: "1536x1024" });
      try {
        await render({ ...editContext(editModel()), selectedAsset: selected ? portrait : null });
        expect(probes).toHaveLength(0);
        expect(imageSize(container)).toBe("1536x1024");
        await pick("Image 1", "Edit portrait");
        await finishProbe(probes[0], 900, 1600);
        expect(imageSize(container)).toBe("1024x1536");
      } finally { restore(); }
    });

    it.each(["multiple", "flux3", "moss"])("preserves restored geometry when only later references change (%s)", async (kind) => {
      const { probes, restore } = installFakeImageProbes();
      const model = { ...editModel(true), ...(kind === "flux3" ? { id: "flux3_klein", family: "flux3" }
        : kind === "moss" ? { id: "moss_image_base", family: "moss_image" } : {}) };
      saveEdit({ model: model.id, resolution: "1536x1024", widthOverride: "1280", heightOverride: "768",
        referenceAssetIds: kind === "moss" ? [portrait.id, landscape.id] : [portrait.id],
      });
      try {
        await render(editContext(model));
        if (kind === "moss") {
          await pick("Image 2", "Edit portrait");
          await click(anyButton("Remove image 2"));
        } else {
          await pick("Reference images", "Edit landscape");
          await click(container.querySelector('button[aria-label="Remove image 2"]'));
        }
        expect(probes).toHaveLength(0);
        expect(imageSize(container)).toBe("1536x1024");
        expect(JSON.parse(window.localStorage.getItem("sceneworks-studio-image-project_1")))
          .toMatchObject({ widthOverride: "1280", heightOverride: "768" });
      } finally { restore(); }
    });

    it.each(["text_to_image", "edit_image"])("sizes a new Edit launch using its target model from %s", async (initialMode) => {
      const { probes, restore } = installFakeImageProbes();
      const from = editModel();
      const target = { ...editModel(), id: "target_edit" };
      const context = { ...editContext(from), imageModels: [from, target], models: [from, target] };
      saveEdit({ mode: initialMode, resolution: "1536x1024", sourceAssetId: landscape.id });
      try {
        await render(context);
        await render({ ...context, selectedAsset: portrait, studioLaunch: {
          id: `new-edit-target-${initialMode}`, view: "Image", mode: "edit_image", model: target.id, assetId: portrait.id,
        } });
        const active = probes.filter((probe) => typeof probe.onload === "function");
        expect(active).toHaveLength(1);
        await finishProbe(active[0], 900, 1600);
        expect(imageSize(container)).toBe("1024x1536");
      } finally { restore(); }
    });

    it("cancels a pending selection probe when a recipe supplies its own size", async () => {
      const { probes, restore } = installFakeImageProbes();
      const model = editModel();
      const context = editContext(model);
      saveEdit();
      try {
        await render(context);
        await pick("Image 1", "Edit portrait");
        const staleOnload = probes[0].onload;
        await render({ ...context, studioLaunch: { id: "edit-replay", view: "Image", assetId: portrait.id,
          recipe: { model: model.id, mode: "edit_image", prompt: "Replayed edit",
            normalizedSettings: { width: 1536, height: 1024, sourceAssetId: portrait.id } },
        } });
        expect(imageSize(container)).toBe("1536x1024");
        probes[0].naturalWidth = 900;
        probes[0].naturalHeight = 1600;
        await act(async () => staleOnload());
        expect(imageSize(container)).toBe("1536x1024");
        await pick("Image 1", "Edit portrait");
        expect(probes).toHaveLength(2);
        await finishProbe(probes[1], 900, 1600);
        expect(imageSize(container)).toBe("1024x1536");
      } finally { restore(); }
    });
  });

  it("hides the 'Image reference' tile for a plain t2i model without ui.img2img", async () => {
    // sc-10195: img2img is its own tile, gated purely on `ui.img2img`. A plain model with no captioner
    // shows neither the img2img nor the describe tile.
    await render(baseContext({ imageModels: [Z_IMAGE], models: [Z_IMAGE] }));
    expect(tileByText("Image reference")).toBeFalsy();
    expect(tileByText("Prompt from image")).toBeFalsy();
  });

  it("shows the 'Image reference' tile for a ui.img2img model even without the vision captioner", async () => {
    // img2img needs no captioner — the tile appears on the flag alone, decoupled from describe (sc-10195).
    await render(baseContext({ imageModels: [KREA_IMG2IMG], models: [KREA_IMG2IMG] }));
    expect(tileByText("Image reference")).toBeTruthy();
    // The describe tile stays hidden without a captioner, proving the two are independent now.
    expect(tileByText("Prompt from image")).toBeFalsy();
  });

  // Ideogram-like structured-prompt img2img model (epic 8588 A4.4, sc-10192): the free-text prompt-tools
  // strip is replaced by the JSON-caption builder, but the img2img "Image reference" tile must still
  // surface — reference-guided latent-init is orthogonal to how the prompt is authored.
  const IDEOGRAM_IMG2IMG = {
    ...Z_IMAGE,
    id: "ideogram_4",
    name: "Ideogram 4",
    family: "ideogram",
    structuredPrompt: true,
    ui: { img2img: true },
  };

  it("shows the 'Image reference' tile for a structured-prompt img2img model (Ideogram)", async () => {
    await render(baseContext({ imageModels: [IDEOGRAM_IMG2IMG], models: [IDEOGRAM_IMG2IMG] }));
    // The tile coexists with the structured caption builder…
    expect(tileByText("Image reference")).toBeTruthy();
    expect(document.body.querySelector(".structured-prompt-builder, .studio-prompt-box.structured")).toBeTruthy();
    // …but the free-text-only tools ("Prompt from image" / "Refine") stay out of the footer —
    // the caption builder owns image→caption + magic-expand, so this is the slim img2img-only set.
    expect(tileByText("Refine")).toBeFalsy();
    expect(tileByText("Prompt from image")).toBeFalsy();
  });

  it("activating the structured img2img tile reveals the reference-guidance panel", async () => {
    await render(baseContext({ imageModels: [IDEOGRAM_IMG2IMG], models: [IDEOGRAM_IMG2IMG] }));
    await click(tileByText("Image reference"));
    // The img2img panel's hint distinguishes it from the caption builder's own reference→caption picker.
    expect(
      [...document.body.querySelectorAll(".studio-tool-card .structured-hint")].some((p) =>
        p.textContent.includes("guide the render (image-to-image)"),
      ),
    ).toBe(true);
  });

  it("ignores a superseded reference probe that loads after the newer image", async () => {
    // Extensionless URLs keep the reference-status check (useImageReferenceStatus) from decoding
    // the file through its own Image after an async HEAD. That probe lands at a timing-dependent
    // point and would otherwise be counted among the aspect-snap probes this test orders by index.
    const { probes, restore } = installFakeImageProbes();
    const portrait = {
      id: "portrait",
      type: "image",
      projectId: "project_1",
      displayName: "Portrait reference",
      url: "/portrait",
      status: {},
    };
    const landscape = {
      id: "landscape",
      type: "image",
      projectId: "project_1",
      displayName: "Landscape reference",
      url: "/landscape",
      status: {},
    };
    const model = {
      ...KREA_IMG2IMG,
      defaults: { resolution: "1024x1024" },
      limits: { resolutions: ["1024x1536", "1536x1024"] },
    };

    try {
      await render(baseContext({ assets: [portrait, landscape], imageModels: [model], models: [model] }));
      await click(tileByText("Image reference"));
      await click(anyButton("Select reference image"));
      let cards = [...document.body.querySelectorAll(".asset-picker-card")];
      await click(cards.find((card) => card.textContent.includes("Portrait reference")));
      await click(anyButton("Use Selection"));
      expect(probes).toHaveLength(1);
      const staleOnload = probes[0].onload;

      await click(anyButton("Change"));
      cards = [...document.body.querySelectorAll(".asset-picker-card")];
      await click(cards.find((card) => card.textContent.includes("Landscape reference")));
      await click(anyButton("Use Selection"));
      expect(probes).toHaveLength(2);

      probes[1].naturalWidth = 1600;
      probes[1].naturalHeight = 900;
      await act(async () => {
        probes[1].onload();
      });
      expect(imageSize(container)).toBe("1536x1024");

      probes[0].naturalWidth = 900;
      probes[0].naturalHeight = 1600;
      await act(async () => {
        staleOnload();
      });
      expect(imageSize(container)).toBe("1536x1024");
    } finally {
      restore();
    }
  });

  it("restarts a pending reference probe when the model resolution options change", async () => {
    // Extensionless URL keeps useImageReferenceStatus from decoding the file through its own
    // Image after an async HEAD; that probe lands at a timing-dependent point and would be
    // counted among the aspect-snap probes this test asserts by index.
    const { probes, restore } = installFakeImageProbes();
    const portrait = {
      id: "portrait",
      type: "image",
      projectId: "project_1",
      displayName: "Portrait reference",
      url: "/portrait",
      status: {},
    };
    const oldCatalogModel = {
      ...KREA_IMG2IMG,
      defaults: { resolution: "1024x1536" },
      limits: { resolutions: ["1024x1536", "1536x1024"] },
    };
    const updatedCatalogModel = {
      ...oldCatalogModel,
      // The old bucket remains valid, but the refreshed catalog adds an exact
      // 3:4 match that must win for a 900x1200 reference.
      limits: { resolutions: ["1024x1536", "768x1024", "1536x1024"] },
    };
    const assets = [portrait];

    try {
      await render(
        baseContext({
          assets,
          imageModels: [oldCatalogModel],
          models: [oldCatalogModel],
        }),
      );
      await click(tileByText("Image reference"));
      await click(anyButton("Select reference image"));
      await click(document.body.querySelector(".asset-picker-card"));
      await click(anyButton("Use Selection"));
      expect(probes).toHaveLength(1);
      const staleOnload = probes[0].onload;
      // Both presets are 1.5 MP, so the carried-over 1024x1024 keeps its square shape and is
      // lifted into the model's band: 1216x1216 on the presets' 64 px grid.
      expect(imageSize(container)).toBe("1216x1216");

      // Keep the same asset and selected model id while refreshing its declared
      // resolution buckets. The in-flight probe must be cancelled and restarted
      // because its callback otherwise closes over the old options.
      await render(
        baseContext({
          assets,
          imageModels: [updatedCatalogModel],
          models: [updatedCatalogModel],
        }),
      );
      expect(probes).toHaveLength(2);
      expect(imageSize(container)).toBe("1216x1216");

      probes[1].naturalWidth = 900;
      probes[1].naturalHeight = 1200;
      await act(async () => {
        probes[1].onload();
      });
      expect(imageSize(container)).toBe("768x1024");

      probes[0].naturalWidth = 900;
      probes[0].naturalHeight = 1200;
      await act(async () => {
        staleOnload();
      });
      expect(imageSize(container)).toBe("768x1024");
    } finally {
      restore();
    }
  });
});

describe("ImageStudio strict-control panel (epic 8236, sc-8245)", () => {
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

  // A Fun-Union backbone advertising all three control modes (mirrors the manifest controlModes/
  // controlScale). The pose-only fixture omits canny/depth so the picker gates to a single tab.
  const FULL_CONTROL = {
    ...Z_IMAGE,
    id: "flux2_dev",
    name: "FLUX.2-dev",
    family: "flux2",
    ui: {
      poseLibrary: true,
      controlModes: ["pose", "canny", "depth"],
      controlScale: { label: "Control strength", default: 0.75, min: 0, max: 2, step: 0.05 },
    },
  };
  const POSE_ONLY = {
    ...Z_IMAGE,
    id: "pose_only",
    name: "Pose Only",
    family: "pose",
    ui: {
      poseLibrary: true,
      controlModes: ["pose"],
      controlScale: { label: "Control strength", default: 0.9, min: 0, max: 2, step: 0.05 },
    },
  };
  const NO_CONTROL = { ...Z_IMAGE, id: "plain", name: "Plain", family: "plain", ui: {} };

  const controlTabs = () =>
    [...document.body.querySelectorAll(".control-mode-tab")].map((b) => b.textContent.trim());
  const controlTabByLabel = (label) =>
    [...document.body.querySelectorAll(".control-mode-tab")].find((b) => b.textContent.trim() === label);
  // The structure-control panel is the Structure prompt tool's assist panel, closed by default;
  // open it so the gated inner content (mode tabs, control-image upload, slider) mounts before
  // the assertions below.
  // The panel loads on first open (ImageStudio's lazy ControlPanel); wait out its loading line.
  const expandControlPanel = async () => {
    await openPromptTool("Structure");
    await vi.waitFor(() => expect(document.body.textContent).not.toContain("Loading Structure…"));
  };
  const generate = async () =>
    click([...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate")));

  it("gates the picker to the backbone's supported modes (all three)", async () => {
    await render(baseContext({ imageModels: [FULL_CONTROL] }));
    await expandControlPanel();
    expect(controlTabs()).toEqual(["Pose", "Canny", "Depth"]);
  });

  it("shows only the pose tab for a pose-only backbone", async () => {
    await render(baseContext({ imageModels: [POSE_ONLY] }));
    await expandControlPanel();
    expect(controlTabs()).toEqual(["Pose"]);
  });

  it("hides the panel entirely for a backbone with no control modes", async () => {
    await render(baseContext({ imageModels: [NO_CONTROL] }));
    expect(promptToolButton("Structure")).toBeUndefined();
    expect(document.body.querySelector(".control-panel")).toBeNull();
  });

  it("re-gates and resets an unsupported mode when the backbone switches", async () => {
    await render(baseContext({ imageModels: [FULL_CONTROL, POSE_ONLY] }));
    await expandControlPanel();
    // Pick canny on the multi-mode backbone.
    await click(controlTabByLabel("Canny"));
    expect(controlTabByLabel("Canny").getAttribute("aria-pressed")).toBe("true");
    // Switch to the pose-only backbone → canny is gone, only pose remains, and pose is active.
    await openSettingsTab("Model");
    await act(async () => setSelect(field(container, "Model"), "pose_only"));
    await act(async () => {});
    expect(controlTabs()).toEqual(["Pose"]);
    expect(controlTabByLabel("Pose").getAttribute("aria-pressed")).toBe("true");
  });

  it("canny preprocess (derive) sends the control image as sourceAssetId + controlMode/controlScale", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const plate = { id: "ctrl-plate", projectId: "project_1", type: "image", displayName: "Plate", status: {} };
    await render(baseContext({ createImageJob, imageModels: [FULL_CONTROL], assets: [plate] }));
    await expandControlPanel();
    await click(controlTabByLabel("Canny"));
    // Open the control-image picker and double-click the asset to confirm it.
    await click(
      [...document.body.querySelectorAll(".asset-picker-head button")].find((b) => b.textContent === "Select image"),
    );
    const card = [...document.body.querySelectorAll(".asset-picker-card")].find((b) =>
      b.textContent.includes("Plate"),
    );
    await act(async () => card.dispatchEvent(new window.MouseEvent("dblclick", { bubbles: true })));

    await generate();
    const payload = createImageJob.mock.calls[0][0];
    // Derive mode → the asset rides as the source the worker auto-derives from; NOT advanced.controlImage.
    expect(payload.sourceAssetId).toBe("ctrl-plate");
    expect(payload.advanced.controlMode).toBe("canny");
    expect(payload.advanced).not.toHaveProperty("controlImage");
    expect(payload.advanced.controlScale).toBe(0.75);
  });

  it("use-as-is passthrough sends the control image as advanced.controlImage, not sourceAssetId", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const plate = { id: "ctrl-plate", projectId: "project_1", type: "image", displayName: "Plate", status: {} };
    await render(baseContext({ createImageJob, imageModels: [FULL_CONTROL], assets: [plate] }));
    await expandControlPanel();
    await click(controlTabByLabel("Depth"));
    await click(
      [...document.body.querySelectorAll(".asset-picker-head button")].find((b) => b.textContent === "Select image"),
    );
    const card = [...document.body.querySelectorAll(".asset-picker-card")].find((b) =>
      b.textContent.includes("Plate"),
    );
    await act(async () => card.dispatchEvent(new window.MouseEvent("dblclick", { bubbles: true })));
    // Flip the preprocess toggle ON → use-as-is passthrough.
    const toggle = [...document.body.querySelectorAll(".control-image-section input[type='checkbox']")][0];
    await act(async () => toggle.dispatchEvent(new window.MouseEvent("click", { bubbles: true })));

    await generate();
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.advanced.controlImage).toBe("ctrl-plate");
    expect(payload.sourceAssetId).toBeNull();
    expect(payload.advanced.controlMode).toBe("depth");
    expect(payload.advanced.controlScale).toBe(0.75);
  });
});

// Persistent studio screens now snapshot loadedBatchId, so a restart restores a batch that is
// still "loaded" — Save is stuck on "Update" with no path back to a blank batch. "New batch"
// unlinks and clears the authoring fields; the cleared state must also persist to the snapshot.
describe("Image Studio batch — New batch clears a restored loaded batch", () => {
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

  const batchSaveButton = () =>
    [...document.body.querySelectorAll(".batch-save .batch-btn")].find((b) => /Save|Update/.test(b.textContent));

  it("restores a loaded batch as Update, then New batch clears it back to a fresh Save", async () => {
    const savedBatch = { id: "batch-1", name: "Turnaround", scope: "global", prompts: ["a", "b"], variables: [], lastValues: {} };
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({
        mode: "text_to_image",
        model: "z_image_turbo",
        batchMode: true,
        batchName: "Turnaround",
        batchPromptsText: "a\nb",
        batchTagsText: "turnaround",
        loadedBatchId: "batch-1",
      }),
    );

    await render(
      baseContext({
        promptBatches: [savedBatch],
        createPromptBatch: vi.fn(async () => ({ id: "new" })),
        updatePromptBatch: vi.fn(async () => ({ id: "batch-1" })),
        deletePromptBatch: vi.fn(),
      }),
    );

    // Restored linked-to-a-saved-batch state: name + prompts filled, Save reads Update.
    expect(document.body.querySelector(".batch-name").value).toBe("Turnaround");
    expect(document.body.querySelector(".batch-prompts").value).toBe("a\nb");
    expect(document.body.querySelector(".batch-tags").value).toBe("turnaround");
    expect(batchSaveButton().textContent).toContain("Update");

    // Click New batch → unlink + clear the authoring fields, Save flips back to Save.
    await click(document.body.querySelector(".batch-new-link"));

    expect(document.body.querySelector(".batch-name").value).toBe("");
    expect(document.body.querySelector(".batch-prompts").value).toBe("");
    expect(document.body.querySelector(".batch-tags").value).toBe("");
    expect(batchSaveButton().textContent).toContain("Save");
    expect(document.body.querySelector(".batch-new-link")).toBeNull();

    // The cleared state persists so a subsequent restart stays fresh, not re-linked.
    const snap = JSON.parse(window.localStorage.getItem("sceneworks-studio-image-project_1") || "{}");
    expect(snap.loadedBatchId ?? null).toBeNull();
    expect(snap.batchName).toBe("");
  });
});

// Krea 2 multi-phase denoise Studio UI (epic 13879 S5, sc-13885). The editor is an experimental
// disclosure (default collapsed) shown ONLY for the model that advertises the "acceleration" LoRA
// compat (krea_2_raw) in text-to-image mode — matching the worker gate. The load-bearing acceptance
// is the ROUND-TRIP: the Turbo finish (4+4) preset builds a request whose `advanced.phases` equals
// the exact shape the worker's parse_multiphase_specs consumes, indexed into the job's own loras.
describe("ImageStudio multi-phase denoise (epic 13879 S5, sc-13885)", () => {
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

  const KREA_RAW_MP = {
    ...Z_IMAGE,
    id: "krea_2_raw",
    name: "Krea 2 Raw",
    family: "krea_2",
    capabilities: ["text_to_image", "edit_image"],
    loraCompatibility: { families: ["krea_2"], types: ["character", "style", "acceleration"] },
  };
  const TURBO_LORA = {
    id: "krea2_turbo_accel",
    name: "Krea Turbo",
    family: "krea_2",
    role: "accelerator",
    scope: "builtin",
    installState: "installed",
    installedPath: "/loras/krea2_turbo_accel",
  };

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

  // The editor sits in the Sampling tab's "For this model" group (no disclosure of its own).
  const multiPhaseSection = () => document.body.querySelector(".multiphase-section");

  it("shows the multi-phase editor only for an acceleration-compat model in text mode", async () => {
    // A model without the acceleration compat → no multi-phase editor, and no model group.
    await render(baseContext({ imageModels: [Z_IMAGE] }));
    await openSettingsTab("Sampling");
    expect(multiPhaseSection()).toBeNull();

    // krea_2_raw (advertises acceleration) in the default text-to-image mode → the editor shows
    // under "For this model", off until enabled.
    await render(baseContext({ imageModels: [KREA_RAW_MP], loras: [TURBO_LORA] }));
    expect(multiPhaseSection()).toBeTruthy();
    expect(multiPhaseSection().closest(".studio-settings-group")?.textContent).toContain("For this model");
    // The editor body is lazy-loaded (route budget), so wait for its chunk to resolve.
    await vi.waitFor(() => expect(multiPhaseSection().textContent).toContain("Enable multi-phase denoise"));
    expect(multiPhaseSection().querySelector('input[type="checkbox"]').checked).toBe(false);

    // Switching to Edit mode hides it — multi-phase renders from pure noise (worker rejects edits).
    await click([...document.body.querySelectorAll(".mode-tabs button")].find((b) => b.textContent === "Edit"));
    expect(multiPhaseSection()).toBeNull();
  });

  it("builds the canonical Turbo finish (4+4) request end-to-end and round-trips advanced.phases", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({ createImageJob, imageModels: [KREA_RAW_MP], loras: [TURBO_LORA] }));

    // Select the turbo accelerator LoRA in the LoRAs tab (it becomes request.loras[0]).
    await openSettingsTab("LoRAs");
    await click(document.body.querySelector(".lora-add"));
    await click(document.body.querySelector(".lora-pick-row"));

    // Open the Sampling tab's multi-phase editor and apply the Turbo finish (4+4) preset.
    await openSettingsTab("Sampling");
    await vi.waitFor(() => expect(document.body.textContent).toContain("Enable multi-phase denoise"));
    await click([...document.body.querySelectorAll("button")].find((b) => b.textContent === "Turbo finish (4+4)"));

    // Generate — the request must carry the phase list the worker parses, unchanged.
    await click([...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate")));

    const payload = createImageJob.mock.calls[0][0];
    // request.loras carries the turbo LoRA; the phase index points back into it.
    const turboIndex = payload.loras.findIndex((l) => l.id === "krea2_turbo_accel");
    expect(turboIndex).toBeGreaterThanOrEqual(0);
    expect(payload.advanced.phases).toEqual([
      { steps: 4, guidance: 3.5, loras: [] },
      { steps: 4, guidance: 0, loras: [{ index: turboIndex }] },
    ]);
  });

  it("omits advanced.phases when the editor is left off (single-phase Raw is unchanged)", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({ createImageJob, imageModels: [KREA_RAW_MP], loras: [TURBO_LORA] }));
    // Do NOT enable multi-phase — just generate a plain Raw job.
    await click([...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate")));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.advanced).not.toHaveProperty("phases");
  });
});

// ----------------------------------------------------------------------------------------------
// sc-15299 — the manifest `image` sub-block gates the Guidance / Negative prompt axes.
//
// The image-lane sibling of the `video` block sc-8445 shipped for (the since-retired) Krea Realtime, with the SAME
// absent-means-TRUE polarity. Both directions are pinned here: a declaring model loses the
// controls and stops sending the values, an undeclared model keeps everything, and the two keys
// are independent (an embedded-guidance engine keeps Guidance while losing Negative prompt).
//
// ⚠️ Payload assertions are NEVER made on a freshly mounted CFG-free model — both fields default
// to empty, so such an assertion would pass against no implementation at all. Each one runs
// through the RECIPE REPLAY path instead, which is the real leak: it restores model + guidance +
// negative together with the advanced-defaults reset deliberately suppressed
// (`skipAdvancedDefaultsReset`), so a non-empty override genuinely arrives on the CFG-free model.
// ----------------------------------------------------------------------------------------------
describe("ImageStudio CFG-free axis gating (sc-15299)", () => {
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

  const openAdvanced = async () => openSettingsTab("Sampling");
  const generate = () => clickReadyGenerate(() =>
    [...document.body.querySelectorAll("button")].find((b) => b.textContent.startsWith("Generate")));
  const labelStartingWith = (text) =>
    [...container.querySelectorAll("label")].find((node) => node.textContent.trim().startsWith(text));
  const setTextarea = async (element, value) => {
    await act(async () => {
      const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
      setter.call(element, value);
      element.dispatchEvent(new window.Event("input", { bubbles: true }));
    });
  };

  // Guidance-taking baseline: declares NO `image` block at all, which is the shape of the
  // overwhelming majority of the catalog. Absent means TRUE, so it must be untouched.
  const GUIDED = {
    ...Z_IMAGE,
    id: "sdxl",
    name: "Stable Diffusion XL",
    family: "sdxl",
    defaults: { resolution: "1024x1024", guidanceScale: 7 },
  };

  // Guidance-distilled: the descriptor is supports_guidance=false AND
  // supports_negative_prompt=false, so resolve_guidance / resolve_true_cfg / resolve_negative_prompt
  // all return None. Matches the shipped z_image_turbo / flux_schnell / krea_2_turbo declarations.
  const CFG_FREE = {
    ...Z_IMAGE,
    id: "flux_schnell",
    name: "FLUX.1 [schnell]",
    family: "flux",
    image: { supportsGuidance: false, supportsNegativePrompt: false },
  };

  // Embedded-guidance: a REAL guidance scale, no unconditional branch. Declares only the negative
  // axis absent — the shape of flux_dev / ideogram_4 / flux2_dev / sensenova / sana_sprint.
  const NO_NEGATIVE = {
    ...Z_IMAGE,
    id: "flux_dev",
    name: "FLUX.1 [dev]",
    family: "flux",
    defaults: { resolution: "1024x1024", guidanceScale: 3.5 },
    image: { supportsNegativePrompt: false },
  };

  it("keeps both controls, and sends both values, for a model that declares no image block", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(baseContext({ createImageJob, imageModels: [GUIDED] }));
    await openAdvanced();

    const guidance = labelStartingWith("Guidance")?.querySelector("input");
    expect(guidance, "an undeclared model keeps Guidance — absent means TRUE").toBeTruthy();
    await act(async () => setInput(guidance, "6.5"));
    const negative = labelStartingWith("Negative prompt")?.querySelector("textarea");
    expect(negative).toBeTruthy();
    await setTextarea(negative, "blurry, low quality");

    await generate();
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.negativePrompt).toBe("blurry, low quality");
    expect(payload.advanced.guidanceScale).toBe(6.5);
  });

  it("lets Turbo users enable negatives and shift independently of a default-only scheduler", async () => {
    const turbo = { ...GUIDED, id: "test_cfg_turbo", family: "test-cfg",
      image: { supportsGuidance: true, supportsNegativePrompt: true, negativePromptRequiresGuidance: true, supportsSchedulerShift: true },
      defaults: { ...GUIDED.defaults, guidanceScale: 1, schedulerShift: 6 },
      limits: { ...GUIDED.limits, samplers: ["default"], schedulers: ["default"] } };
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({ model: turbo.id, schedulerShift: 3 }));
    const createImageJob = vi.fn(async () => ({ id: "turbo-job" }));
    await render(baseContext({ imageModels: [turbo], createImageJob }));
    await openAdvanced();
    expect(labelStartingWith("Sampler")?.querySelector("select")).toBeTruthy();
    expect(labelStartingWith("Scheduler")?.querySelector("select")).toBeTruthy();
    expect(labelStartingWith("Negative prompt")).toBeUndefined();
    await generate();
    expect(createImageJob.mock.calls[0][0].advanced.schedulerShift).toBeUndefined();
    await act(async () => setInput(field(container, "Guidance"), "1.5"));
    const negative = labelStartingWith("Negative prompt").querySelector("textarea");
    await setTextarea(negative, "blurry");
    const shift = field(container, "Schedule shift");
    expect(shift.getAttribute("max")).toBeNull();
    await act(async () => setInput(shift, "18.375"));
    await generate();
    const payload = createImageJob.mock.calls.at(-1)[0];
    expect(payload.advanced.guidanceScale).toBe(1.5);
    expect(payload.negativePrompt).toBe("blurry");
    expect(payload.advanced.schedulerShift).toBe(18.375);
    expect(payload.advanced.scheduler).toBeUndefined();
    await act(async () => setInput(shift, ""));
    await generate();
    expect(createImageJob.mock.calls.at(-1)[0].advanced.schedulerShift).toBeUndefined();
  });

  it("keeps unsupported Shift disabled and omits a replayed override", async () => {
    const unsupported = { ...GUIDED, image: { ...GUIDED.image, supportsSchedulerShift: false } };
    window.localStorage.setItem("sceneworks-studio-image-project_1", JSON.stringify({
      model: unsupported.id, schedulerShift: 33.375, schedulerShiftExplicit: true,
    }));
    const createImageJob = vi.fn(async () => ({ id: "job-with-native-default" }));
    await render(baseContext({ imageModels: [unsupported], createImageJob }));
    await openAdvanced();
    expect(labelStartingWith("Sampler")?.querySelector("select")).toBeTruthy();
    expect(labelStartingWith("Scheduler")?.querySelector("select")).toBeTruthy();
    expect(field(container, "Schedule shift").disabled).toBe(true);
    await generate();
    expect(createImageJob.mock.calls[0][0].advanced.schedulerShift).toBeUndefined();
  });

  it("hides both controls for a CFG-free engine and sends neither, even from a replayed recipe", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [GUIDED, CFG_FREE],
        // The leak path: a recipe carries a real guidance scale AND a real negative onto the
        // CFG-free model, with the model-switch reset suppressed. Without the gate both reach
        // the worker (which discards them) and get recorded on this job's own recipe.
        studioLaunch: {
          id: "launch-1",
          view: "Image",
          assetId: "asset-1",
          recipe: {
            model: "flux_schnell",
            mode: "text_to_image",
            prompt: "a fox",
            negativePrompt: "blurry, low quality",
            rawAdapterSettings: { guidanceScale: 6.5 },
          },
        },
      }),
    );
    await openAdvanced();

    expect(labelStartingWith("Guidance")).toBeFalsy();
    expect(labelStartingWith("Negative prompt")).toBeFalsy();

    await generate();
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.model).toBe("flux_schnell");
    expect(payload.negativePrompt).toBe("");
    expect(payload.advanced).not.toHaveProperty("guidanceScale");
  });

  it("keeps Guidance but drops Negative prompt for an embedded-guidance engine", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    await render(
      baseContext({
        createImageJob,
        imageModels: [GUIDED, NO_NEGATIVE],
        // Same replay path, so the restored negative is genuinely non-empty when the gate runs.
        studioLaunch: {
          id: "launch-2",
          view: "Image",
          assetId: "asset-2",
          recipe: {
            model: "flux_dev",
            mode: "text_to_image",
            prompt: "a fox",
            negativePrompt: "blurry, low quality",
            rawAdapterSettings: { guidanceScale: 4.5 },
          },
        },
      }),
    );
    await openAdvanced();

    // The two keys are independent: guidance survives, the negative box is gone.
    expect(labelStartingWith("Guidance")?.querySelector("input")).toBeTruthy();
    expect(labelStartingWith("Negative prompt")).toBeFalsy();

    await generate();
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.model).toBe("flux_dev");
    expect(payload.advanced.guidanceScale).toBe(4.5);
    expect(payload.negativePrompt).toBe("");
  });

  // The seed effect (`ui.defaultNegativePrompt` → an empty negative box) must not fire for an
  // engine with no negative axis. Asserting the SUBMITTED negative here would be a false green:
  // the payload gate blanks it either way. The ghost is only observable once the user moves to a
  // model that CAN take a negative — the seeded text is still in studio state and reappears in
  // the box they can now see. That is the assertion, and it is the one that dies without the guard.
  it("never seeds a hidden default negative that resurfaces on the next model", async () => {
    const seeded = {
      ...CFG_FREE,
      id: "anima_turbo",
      ui: { defaultNegativePrompt: "worst quality, low quality" },
    };
    await render(baseContext({ imageModels: [seeded, GUIDED] }));
    await openAdvanced();
    expect(labelStartingWith("Negative prompt")).toBeFalsy();

    await openSettingsTab("Model");
    await act(async () => setSelect(field(container, "Model"), "sdxl"));
    await act(async () => {});
    await openAdvanced();
    const negative = labelStartingWith("Negative prompt")?.querySelector("textarea");
    expect(negative, "the guidance-taking model shows the box again").toBeTruthy();
    expect(negative.value).toBe("");
  });

  // A saved preset is a persisted recipe, so the same axis gate applies: banking a dead negative
  // or guidance on a CFG-free model would resurrect it when the preset is applied elsewhere.
  it("keeps the dead axes out of a preset saved on a CFG-free model", async () => {
    const createPreset = vi.fn(async (payload) => ({ id: payload.id }));
    await render(
      baseContext({
        createPreset,
        imageModels: [GUIDED, CFG_FREE],
        studioLaunch: {
          id: "launch-3",
          view: "Image",
          assetId: "asset-3",
          recipe: {
            model: "flux_schnell",
            mode: "text_to_image",
            prompt: "a fox",
            negativePrompt: "blurry, low quality",
            rawAdapterSettings: { guidanceScale: 6.5 },
          },
        },
      }),
    );

    await openSettingsTab("Style");
    await act(async () => setInput(nameInput(container), "My preset"));
    await saveWithScope(container, "This project");
    const defaults = createPreset.mock.calls[0][0].defaults;
    // The preset builder prunes empty values, so an absent key IS the blanked negative. Without
    // the gate this is the recipe's "blurry, low quality".
    expect(defaults.negativePrompt ?? "").toBe("");
    expect(defaults.guidanceScale).toBeUndefined();
  });

  // `PresetStackPreview` is captioned "Prompt sent" and exists so the user sees exactly what the
  // run will produce. Once submit started blanking `negativePrompt` for a CFG-free engine, the
  // preview's `Negative:` line became a promise the payload does not keep — hence the
  // `supportsNegativePrompt && stackAddsNegative` AND at the call site. General presets are
  // filtered on `kind === "general"` alone, so a preset carrying `defaults.negativePrompt` is
  // offered on every model, CFG-free included. Both directions are pinned: the SAME stack keeps
  // the line on a negative-taking model and loses it on the CFG-free one.
  it("drops the stack preview's Negative line on a CFG-free engine but keeps it otherwise", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-1" }));
    const stackPreset = {
      id: "film_look",
      name: "Film Look",
      kind: "general",
      prompt: { suffix: "Kodak Portra 400" },
      defaults: { negativePrompt: "blurry, low quality" },
    };
    await render(
      baseContext({ createImageJob, imageModels: [GUIDED, CFG_FREE], presets: [stackPreset] }),
    );

    await openSettingsTab("Style");
    const chip = [...container.querySelectorAll(".general-preset-chips .preset-chip")].find(
      (el) => el.textContent.trim() === "Film Look",
    );
    expect(chip, "the general preset must be offered").toBeTruthy();
    await click(chip);

    // SDXL takes a negative prompt, so the preview states the contribution AND the run sends it.
    let preview = container.querySelector(".preset-stack-preview");
    expect(preview.textContent).toContain("Kodak Portra 400");
    expect(preview.textContent).toContain("Negative: blurry, low quality");
    await generate();
    expect(createImageJob.mock.calls[0][0].negativePrompt).toBe("blurry, low quality");

    // Same stack, CFG-free engine: the composed PROMPT is still shown (it is still sent), but the
    // Negative line is gone — because the payload no longer carries it.
    await openSettingsTab("Model");
    await act(async () => setSelect(field(container, "Model"), "flux_schnell"));
    await act(async () => {});
    await openSettingsTab("Style");
    preview = container.querySelector(".preset-stack-preview");
    expect(preview.textContent).toContain("Kodak Portra 400");
    expect(preview.textContent).not.toContain("Negative:");

    await generate();
    const payload = createImageJob.mock.calls[1][0];
    expect(payload.model).toBe("flux_schnell");
    expect(payload.negativePrompt).toBe("");
  });
});
