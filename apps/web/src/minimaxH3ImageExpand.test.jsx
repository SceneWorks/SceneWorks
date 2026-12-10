import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { click, imageSize, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { openPromptTool, openSettingsTab, promptToolButton } from "./screens/imageStudio/studioTestUtils.js";
import {
  H3_IMAGE_EXPAND_COPY,
  h3ExpanderChoices,
  h3ImageProposedResolution,
  readH3ExpanderModel,
  resolveH3Expander,
  seedH3ExpanderModelFromServer,
  writeH3ExpanderModel,
} from "./minimaxH3ImageExpand.js";
import { writeSimpleStudioSnapshot } from "./simpleStudioStore.js";

// SW-7102 (feature SW-F363): MiniMax-H3-Image's prompt expander in both Image Studio views, from
// the SHIPPED catalog entries. The Expand prompt tool appears only for MiniMax-H3-Image with the
// expander installed; the expansion replaces the prompt only on Apply; the proposed size is a
// separate offer mapped onto the image model's own presets.

vi.mock("./api.js", async (importOriginal) => {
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

// Batch runs check each request's options before queueing it; this suite is about the expander.
vi.mock("./portableValidation.js", async (importOriginal) => ({
  ...(await importOriginal()),
  validatePortableRequest: vi.fn(async () => ({ state: "valid" })),
}));

import { AppContext } from "./context/AppContext.js";
import { ImageStudio } from "./screens/ImageStudio.jsx";
import { SimpleShell } from "./simple/SimpleShell.jsx";

// Run batch loads its runtime with a dynamic import (useImageBatchRun.js `loadRuntime`). The
// batch tests below wait a fixed number of macrotask turns for the run to finish, and a cold
// import of that module graph takes more turns than that, so whichever batch test runs first
// would race the import: it lost when this file ran alone and won only when another test file
// had already transformed the module. Load it once up front so the click resolves it from cache.
beforeAll(() => import("./screens/imageStudio/imageBatchRuntime.js"));

const HERE = dirname(fileURLToPath(import.meta.url));
const MANIFEST_PATH = resolve(HERE, "../../../config/manifests/builtin.models.jsonc");
const manifestModels = JSON5.parse(readFileSync(MANIFEST_PATH, "utf8")).models;
const withState = (id, installState) => ({
  ...manifestModels.find((model) => model.id === id),
  installState,
  usable: installState !== "missing",
});
const H3_IMAGE = withState("minimax_h3_image", "installed");
const PE = withState("minimax_h3_image_pe", "installed");
const QWEN_TURBO = withState("qwen_image_2_1_turbo", "installed");

const EXPANSION = {
  refinedPrompt: "A lighthouse on a basalt headland in thick sea fog, its beam a pale cone.",
  rewriteSuggestion: { whRatio: "16:9", workflow: "t2i", rewriterModelId: "minimax_h3_image_pe" },
};

function setTextarea(element, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
  setter.call(element, value);
  element.dispatchEvent(new window.Event("input", { bubbles: true }));
}

const buttonWithText = (root, text) =>
  [...root.querySelectorAll("button")].find((button) => button.textContent.trim().includes(text));

function context(models, overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    recentImageAssets: [],
    recentVideoAssets: [],
    jobs: [],
    imageModels: models.filter((model) => model.type === "image"),
    videoModels: [],
    audioModels: [],
    models,
    loras: [],
    imageLocalJobs: [],
    videoLocalJobs: [],
    audioLocalJobs: [],
    visibleWorkers: [],
    macCapabilities: null,
    gpuOptions: [],
    presets: [],
    latestImageAssets: [],
    studioLaunch: null,
    theme: "light",
    changeTheme: () => {},
    createImageJob: vi.fn(async () => ({ id: "job-1" })),
    createVideoJob: vi.fn(async () => null),
    createAudioJob: vi.fn(async () => null),
    createModelDownloadJob: vi.fn(async () => null),
    createLoraDownloadJob: vi.fn(async () => null),
    createPreset: vi.fn(async (payload) => ({ id: payload.id })),
    jobAction: vi.fn(async () => {}),
    rememberLocalGenerationJob: vi.fn(),
    refinePrompt: vi.fn(),
    qwenRewritePrompt: vi.fn(),
    h3ImageExpandPrompt: vi.fn(async () => EXPANSION),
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
    ...overrides,
  };
}

describe("h3ImageProposedResolution", () => {
  it("offers the preset whose ratio matches, closest in area to the current size", () => {
    expect(h3ImageProposedResolution("16:9", H3_IMAGE, "2048x2048")).toBe("5472x3072");
    expect(h3ImageProposedResolution("21:9", H3_IMAGE, "2048x2048")).toBe("6272x2688");
    expect(h3ImageProposedResolution("3:4", H3_IMAGE, "2048x2048")).toBe("3552x4736");
    // Two 1:1 presets: the one nearer the current area wins.
    expect(h3ImageProposedResolution("1:1", H3_IMAGE, "2048x2048")).toBe("2048x2048");
    expect(h3ImageProposedResolution("1:1", H3_IMAGE, "4096x4096")).toBe("4096x4096");
  });

  it("falls back to the ratio at the current area inside the model's edge limits", () => {
    expect(h3ImageProposedResolution("5:4", H3_IMAGE, "2048x2048")).toBe("2288x1824");
    const [width, height] = h3ImageProposedResolution("40:1", H3_IMAGE, "4096x4096")
      .split("x")
      .map(Number);
    expect(width).toBeLessThanOrEqual(H3_IMAGE.limits.maxDimension);
    expect(height % 16).toBe(0);
  });

  it("offers nothing for an unreadable ratio", () => {
    for (const ratio of ["", "adaptive", "0:1", "wide", undefined]) {
      expect(h3ImageProposedResolution(ratio, H3_IMAGE, "2048x2048")).toBe("");
    }
  });
});

describe("Expand prompt in the advanced Image Studio (SW-7102)", () => {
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

  async function render(value) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  it("expands, reviews and applies only on accept, with the size a separate offer", async () => {
    const value = context([H3_IMAGE, PE]);
    await render(value);
    const prompt = container.querySelector('textarea[aria-label="Prompt"]');
    await act(async () => setTextarea(prompt, "a lighthouse in fog"));
    await openPromptTool("Expand", container);
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand prompt"));
    await act(async () => {});
    expect(value.h3ImageExpandPrompt).toHaveBeenCalledWith(
      expect.objectContaining({
        prompt: "a lighthouse in fog",
        modelId: "minimax_h3_image",
        projectId: "project_1",
        sourceAssetIds: [],
      }),
    );
    // Reviewed, not applied: the user's prompt is untouched until Apply.
    expect(prompt.value).toBe("a lighthouse in fog");
    expect(container.querySelector(".qwen-rewrite-draft").value).toBe(EXPANSION.refinedPrompt);
    expect(container.textContent).toContain("Proposed size: 16:9 (5472x3072)");
    await click(buttonWithText(container, "Apply"));
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(EXPANSION.refinedPrompt);
    // Applying the prompt did not change the size; the size is its own accept.
    await openSettingsTab("Model");
    expect(imageSize(container)).toBe("2048x2048");
  });

  // Width/Height overrides outrank the Aspect preset, so accepting a proposed size has to clear
  // them (preset) or take them over (non-preset), or the render keeps the old override size.
  async function expandThenUseSize(ratio, saved) {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({ model: "minimax_h3_image", ...saved }),
    );
    const value = context([H3_IMAGE, PE], {
      h3ImageExpandPrompt: vi.fn(async () => ({
        ...EXPANSION,
        rewriteSuggestion: { ...EXPANSION.rewriteSuggestion, whRatio: ratio },
      })),
    });
    await render(value);
    await act(async () =>
      setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a lighthouse in fog"),
    );
    await openPromptTool("Expand", container);
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand prompt"));
    await act(async () => {});
    await click(buttonWithText(container, "Use this size"));
    await click(buttonWithText(document.body, "Generate"));
    return value.createImageJob.mock.calls[0][0];
  }

  it("submits an accepted preset size even with Width/Height overrides set", async () => {
    const job = await expandThenUseSize("16:9", { widthOverride: "2048", heightOverride: "2048" });
    expect(job).toMatchObject({ width: 5472, height: 3072 });
  });

  it("writes an accepted non-preset size into the override fields", async () => {
    const job = await expandThenUseSize("5:4", { widthOverride: "2048", heightOverride: "2048" });
    expect(job).toMatchObject({ width: 2288, height: 1824 });
  });

  it("does not ground the expander in a reference retained from another model", async () => {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({ model: "minimax_h3_image", referenceAssetId: "retained-asset" }),
    );
    const value = context([H3_IMAGE, PE]);
    await render(value);
    await act(async () =>
      setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a lighthouse in fog"),
    );
    await openPromptTool("Expand", container);
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand prompt"));
    await act(async () => {});
    expect(value.h3ImageExpandPrompt).toHaveBeenCalledWith(
      expect.objectContaining({ sourceAssetIds: [] }),
    );
  });

  // SW-7101: in the edit, the expander is grounded in exactly the ordered references the render
  // conditions on, in their <Picture N> order.
  it("grounds an edit's expansion in the ordered references the render sends", async () => {
    const refs = ["ref-a", "ref-b", "ref-c"];
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({ mode: "edit_image", model: "minimax_h3_image", referenceAssetIds: refs }),
    );
    const assets = refs.map((id) => ({ id, projectId: "project_1", type: "image", displayName: id, status: {} }));
    const value = context([H3_IMAGE, PE], { assets });
    await render(value);
    await act(async () =>
      setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "<Picture 1> in the coat from <Picture 3>"),
    );
    await openPromptTool("Expand", container);
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand edit instruction"));
    await act(async () => {});
    expect(value.h3ImageExpandPrompt).toHaveBeenCalledWith(
      expect.objectContaining({ modelId: "minimax_h3_image", sourceAssetIds: refs }),
    );
  });

  it("keeps the original prompt when the user declines the expansion", async () => {
    const value = context([H3_IMAGE, PE]);
    await render(value);
    const prompt = container.querySelector('textarea[aria-label="Prompt"]');
    await act(async () => setTextarea(prompt, "a lighthouse in fog"));
    await openPromptTool("Expand", container);
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand prompt"));
    await act(async () => {});
    await click(buttonWithText(container, "Keep original"));
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("a lighthouse in fog");
  });

  // Batch mode: with the Expand prompt tool selected, Run batch is one click — every resolved
  // prompt (variables filled in, a leading [size] kept) is expanded first, then the images are
  // queued with the expansions. The batch list itself is not changed.
  async function settle(rounds = 6, until = () => true) {
    // Lazy Image Studio chunks are transformed on first use, which takes real time when this file
    // runs alone, so a fixed round count races them: keep going until `until()` holds.
    for (let round = 0; round < rounds || (!until() && round < 2000); round += 1) {
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
    }
  }

  function saveBatch(batchPromptsText, extra = {}) {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({ model: "minimax_h3_image", count: 1, batchMode: true, batchPromptsText, ...extra }),
    );
  }

  it("expands every resolved batch prompt, then queues the images, in one click", async () => {
    const long = `a lighthouse ${"in rolling sea fog ".repeat(300)}`.trim();
    saveBatch("a fox\n[832x1216] {{tone}} heron", { batchVariableValues: { tone: ["grey", "white"] } });
    const events = [];
    let sequence = 0;
    const value = context([H3_IMAGE, PE], {
      h3ImageExpandPrompt: vi.fn(async ({ prompt }) => {
        events.push(`expand:${prompt}`);
        return { refinedPrompt: prompt === "a fox" ? long : `Expanded ${prompt}`, rewriteSuggestion: EXPANSION.rewriteSuggestion };
      }),
      createImageJob: vi.fn(async (request) => {
        events.push(`queue:${request.prompt.slice(0, 20)}`);
        return { id: `job-${sequence++}`, status: "queued" };
      }),
    });
    await render(value);
    expect(buttonWithText(container, "Run batch · 3")).toBeTruthy();
    await openPromptTool("Expand", container);
    expect(container.textContent).toContain(H3_IMAGE_EXPAND_COPY.batch.hint);
    await click(buttonWithText(container, "Expand & run batch · 3"));
    await settle( 6, () => events.length >= 6);

    // Every expansion finishes before the first image is queued.
    expect(events).toEqual([
      "expand:a fox",
      "expand:grey heron",
      "expand:white heron",
      `queue:${long.slice(0, 20)}`,
      "queue:Expanded grey heron",
      "queue:Expanded white heron",
    ]);
    const queued = value.createImageJob.mock.calls.map(([request]) => request);
    expect(queued.map((request) => [request.prompt, request.width, request.height])).toEqual([
      [long, 2048, 2048],
      ["Expanded grey heron", 832, 1216],
      ["Expanded white heron", 832, 1216],
    ]);
    expect(long.length).toBeGreaterThan(4000);
    expect(container.querySelector('textarea[aria-label="Batch prompts"]').value).toBe("a fox\n[832x1216] {{tone}} heron");
    expect(container.textContent).not.toContain("between 1 and 4000 characters");
  });

  it("takes proposed sizes only on request, and does not render a prompt that failed to expand", async () => {
    saveBatch("a fox\n[832x1216] a heron\nbroken");
    const value = context([H3_IMAGE, PE], {
      h3ImageExpandPrompt: vi.fn(async ({ prompt }) => {
        if (prompt === "broken") throw new Error("worker exploded");
        return { refinedPrompt: `Expanded ${prompt}`, rewriteSuggestion: EXPANSION.rewriteSuggestion };
      }),
      createImageJob: vi.fn(async () => ({ id: `job-${Math.random()}`, status: "queued" })),
    });
    await render(value);
    await openPromptTool("Expand", container);
    await click(container.querySelector(".batch-expand-sizes input"));
    await click(buttonWithText(container, "Expand & run batch · 3"));
    await settle();

    expect(value.createImageJob.mock.calls.map(([request]) => [request.prompt, request.width, request.height])).toEqual([
      ["Expanded a fox", 5472, 3072],
      ["Expanded a heron", 832, 1216],
    ]);
    expect(container.textContent).toContain("Prompt 3 was not expanded: worker exploded");
    expect(container.textContent).toContain("1 failed");
  });

  it("queues nothing when stopped during expansion", async () => {
    saveBatch("one\ntwo");
    const value = context([H3_IMAGE, PE], {
      h3ImageExpandPrompt: vi.fn(({ prompt, signal }) =>
        prompt === "one"
          ? Promise.resolve({ refinedPrompt: "Expanded one" })
          : new Promise((_resolve, reject) => {
              signal.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
            }),
      ),
    });
    await render(value);
    await openPromptTool("Expand", container);
    await click(buttonWithText(container, "Expand & run batch · 2"));
    await settle();
    expect(container.textContent).toContain("Expanding prompt 2 of 2");
    await click(buttonWithText(container, "Stop"));
    await settle();
    expect(value.createImageJob).not.toHaveBeenCalled();
    expect(container.textContent).toContain("2 not queued");
  });

  it("offers no Expand prompt tool without the expander or for another model", async () => {
    await render(context([H3_IMAGE, withState("minimax_h3_image_pe", "missing")]));
    expect(promptToolButton("Expand", container)).toBeUndefined();
    await render(context([QWEN_TURBO, PE]));
    expect(promptToolButton("Expand", container)).toBeUndefined();
  });
});

describe("Expand prompt in the Simple Image Studio (SW-7102)", () => {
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

  async function openImage(value) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <SimpleShell
            accent="teal"
            lockedToSimple={false}
            onAccentChange={() => {}}
            onModeChange={() => {}}
            onSimpleDefaultChange={() => {}}
            simpleDefault
          />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  it("expands, applies on accept, and offers the proposed size separately", async () => {
    const value = context([H3_IMAGE, PE]);
    await openImage(value);
    const prompt = container.querySelector("#su-image-prompt");
    await act(async () => setTextarea(prompt, "a lighthouse in fog"));
    await click(buttonWithText(container, "Expand prompt"));
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand prompt"));
    await act(async () => {});
    expect(value.h3ImageExpandPrompt).toHaveBeenCalledWith(
      expect.objectContaining({ prompt: "a lighthouse in fog", modelId: "minimax_h3_image" }),
    );
    expect(container.querySelector("#su-image-prompt").value).toBe("a lighthouse in fog");
    expect(container.textContent).toContain("Proposed size: 16:9 (5472x3072)");
    await click(buttonWithText(container, "Use this size"));
    await click(buttonWithText(container, "Apply"));
    expect(container.querySelector("#su-image-prompt").value).toBe(EXPANSION.refinedPrompt);
    await click(container.querySelector(".su-generate"));
    expect(value.createImageJob.mock.calls[0][0]).toMatchObject({
      model: "minimax_h3_image",
      prompt: EXPANSION.refinedPrompt,
      width: 5472,
      height: 3072,
    });
  });

  // SW-7101: Simple's edit grounds the expander in its ordered list — the armed tile first.
  it("grounds an edit's expansion in the ordered references the render sends", async () => {
    const refs = ["ref-a", "ref-b"].map((id) => ({ id, projectId: "project_1", type: "image", name: id, status: {} }));
    writeSimpleStudioSnapshot("project_1", {
      image: { mode: "edit_image", model: "minimax_h3_image", referenceAssetId: "ref-a", extraReferenceIds: ["ref-b"] },
    });
    const value = context([H3_IMAGE, PE], { assets: refs, recentImageAssets: refs });
    await openImage(value);
    await act(async () => setTextarea(container.querySelector("#su-image-prompt"), "<Picture 2> on <Picture 1>"));
    await click(buttonWithText(container, "Expand prompt"));
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand edit instruction"));
    await act(async () => {});
    expect(value.h3ImageExpandPrompt).toHaveBeenCalledWith(
      expect.objectContaining({ modelId: "minimax_h3_image", sourceAssetIds: ["ref-a", "ref-b"] }),
    );
  });

  it("offers no Expand prompt tile without the expander", async () => {
    await openImage(context([H3_IMAGE, withState("minimax_h3_image_pe", "missing")]));
    expect(buttonWithText(container, "Expand prompt")).toBeUndefined();
  });
});

describe("the Expand prompt wording", () => {
  it("says the prompt is not replaced on its own and names the references as <Picture N>", () => {
    expect(H3_IMAGE_EXPAND_COPY.hint).toContain("not changed on its own");
    expect(H3_IMAGE_EXPAND_COPY.editHint(2)).toContain("<Picture 1>…<Picture 2>");
    expect(H3_IMAGE_EXPAND_COPY.editHint(1)).toContain("1 reference in order");
  });
});

// SW-7208: the expander runs the model the user picks — MiniMax-H3-Image-PE or the abliterated
// Qwen3.8-27B the describer uses — and the pick is saved.
const DESCRIBER = withState("vision_describe_qwen3_8_27b", "installed");
const withPrompts = (entry, installState) => ({
  ...entry,
  conditionalPurposes: { describer_prompt_expansion: { installState } },
});

describe("the expander model choice (SW-7208)", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("needs an expander tier, or a describer tier plus MiniMax's prompt files", () => {
    const missingPe = withState("minimax_h3_image_pe", "missing");
    const missingDescriber = withState("vision_describe_qwen3_8_27b", "missing");
    const states = (models) =>
      Object.fromEntries(h3ExpanderChoices(models).map((choice) => [choice.id, choice.missing]));
    // An installed Qwen4 is not a choice: it describes images only.
    expect(states([withPrompts(PE, "installed"), DESCRIBER, withState("vision_describe_qwen4_35b_a3b", "installed")])).toEqual({
      minimax_h3_image_pe: null,
      vision_describe_qwen3_8_27b: null,
    });
    // The describer alone lacks the prompt files; MiniMax-H3-Image-PE's weights are never needed.
    expect(states([withPrompts(missingPe, "missing"), DESCRIBER])).toEqual({
      minimax_h3_image_pe: "weights",
      vision_describe_qwen3_8_27b: "prompts",
    });
    expect(states([withPrompts(missingPe, "installed"), DESCRIBER])).toEqual({
      minimax_h3_image_pe: "weights",
      vision_describe_qwen3_8_27b: null,
    });
    expect(states([withPrompts(PE, "installed"), missingDescriber])).toEqual({
      minimax_h3_image_pe: null,
      vision_describe_qwen3_8_27b: "weights",
    });
  });

  it("runs the saved model while it can, else the one that can", () => {
    const both = [withPrompts(PE, "installed"), DESCRIBER];
    expect(resolveH3Expander(both, "vision_describe_qwen3_8_27b").selected.id).toBe("vision_describe_qwen3_8_27b");
    expect(resolveH3Expander(both, "minimax_h3_image_pe").selected.id).toBe("minimax_h3_image_pe");
    const peOnly = [withPrompts(PE, "installed"), withState("vision_describe_qwen3_8_27b", "missing")];
    expect(resolveH3Expander(peOnly, "vision_describe_qwen3_8_27b").selected.id).toBe("minimax_h3_image_pe");
    // The describer without the prompt files is still offered, so its panel can fetch them.
    const describerOnly = [withPrompts(withState("minimax_h3_image_pe", "missing"), "missing"), DESCRIBER];
    const { selected, offered } = resolveH3Expander(describerOnly, "minimax_h3_image_pe");
    expect(offered).toBe(true);
    expect(selected).toMatchObject({ id: "vision_describe_qwen3_8_27b", available: false, missing: "prompts" });
    expect(resolveH3Expander([withState("minimax_h3_image_pe", "missing")], null).offered).toBe(false);
  });

  it("saves the pick locally and to the durable preference the API reads", async () => {
    const { apiFetch } = await import("./api.js");
    expect(readH3ExpanderModel()).toBe("minimax_h3_image_pe");
    writeH3ExpanderModel("vision_describe_qwen3_8_27b");
    expect(readH3ExpanderModel()).toBe("vision_describe_qwen3_8_27b");
    const put = apiFetch.mock.calls.find(([path, , options]) =>
      String(path).includes("ui-preferences") && options?.method === "PUT");
    expect(JSON.parse(put[2].body)).toEqual({ h3ImageExpanderModel: "vision_describe_qwen3_8_27b" });
    // An unknown stored value reads as the default; a server seed outside the two is ignored.
    seedH3ExpanderModelFromServer("minimax_h3");
    expect(readH3ExpanderModel()).toBe("vision_describe_qwen3_8_27b");
    seedH3ExpanderModelFromServer("minimax_h3_image_pe");
    expect(readH3ExpanderModel()).toBe("minimax_h3_image_pe");
  });

  it("never offers MiniMax-H3-Image-PE as the dataset describer", async () => {
    const { DESCRIBE_MODELS } = await import("./components/DatasetPromptBatchDialog.jsx");
    const ids = DESCRIBE_MODELS.flatMap((entry) => [entry.id, entry.repo]);
    expect(ids).toContain("vision_describe_qwen3_8_27b");
    for (const forbidden of ["minimax_h3_image_pe", "MiniMaxAI/MiniMax-H3-Image-PE", "SceneWorks/minimax-h3-image-pe"]) {
      expect(ids).not.toContain(forbidden);
    }
  });
});

describe("picking the expander model in the advanced Image Studio (SW-7208)", () => {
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

  async function render(value) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ImageStudio />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  const radio = (id) => container.querySelector(`input[name="h3-expander-model"][value="${id}"]`);

  it("expands with the picked model and keeps the pick", async () => {
    const value = context([H3_IMAGE, withPrompts(PE, "installed"), DESCRIBER]);
    await render(value);
    await act(async () =>
      setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a lighthouse in fog"),
    );
    await openPromptTool("Expand", container);
    expect(radio("minimax_h3_image_pe").checked).toBe(true);
    await click(radio("vision_describe_qwen3_8_27b"));
    expect(radio("vision_describe_qwen3_8_27b").checked).toBe(true);
    await click(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand prompt"));
    await act(async () => {});
    expect(value.h3ImageExpandPrompt).toHaveBeenLastCalledWith(
      expect.objectContaining({ prompt: "a lighthouse in fog", expanderModelId: "vision_describe_qwen3_8_27b" }),
    );
    expect(readH3ExpanderModel()).toBe("vision_describe_qwen3_8_27b");
  });

  // Run batch expands with the same picked model as the single-prompt control.
  it("expands a batch with the picked model", async () => {
    window.localStorage.setItem(
      "sceneworks-studio-image-project_1",
      JSON.stringify({ model: "minimax_h3_image", count: 1, batchMode: true, batchPromptsText: "a fox\na heron" }),
    );
    const value = context([H3_IMAGE, withPrompts(PE, "installed"), DESCRIBER], {
      h3ImageExpandPrompt: vi.fn(async ({ prompt }) => ({ refinedPrompt: `Expanded ${prompt}` })),
      createImageJob: vi.fn(async () => ({ id: `job-${Math.random()}`, status: "queued" })),
    });
    await render(value);
    await openPromptTool("Expand", container);
    await click(radio("vision_describe_qwen3_8_27b"));
    await click(buttonWithText(container, "Expand & run batch · 2"));
    for (let round = 0; round < 6; round += 1) {
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
    }
    expect(value.h3ImageExpandPrompt.mock.calls.map(([request]) => [request.prompt, request.expanderModelId])).toEqual([
      ["a fox", "vision_describe_qwen3_8_27b"],
      ["a heron", "vision_describe_qwen3_8_27b"],
    ]);
    expect(value.createImageJob.mock.calls.map(([request]) => request.prompt)).toEqual([
      "Expanded a fox",
      "Expanded a heron",
    ]);
  });

  it("offers MiniMax's prompt files alone when the describer lacks them", async () => {
    const downloadConditionalComponents = vi.fn(async () => ({ jobs: [] }));
    const value = context(
      [H3_IMAGE, withPrompts(withState("minimax_h3_image_pe", "missing"), "missing"), DESCRIBER],
      { downloadConditionalComponents },
    );
    await render(value);
    await act(async () =>
      setTextarea(container.querySelector('textarea[aria-label="Prompt"]'), "a lighthouse in fog"),
    );
    await openPromptTool("Expand", container);
    expect(radio("minimax_h3_image_pe").disabled).toBe(true);
    expect(radio("vision_describe_qwen3_8_27b").checked).toBe(true);
    expect(container.textContent).toContain("needs MiniMax’s prompt files");
    // Nothing to run yet: the expand button waits for the prompt files.
    expect(buttonWithText(container.querySelector(".qwen-rewrite-control"), "Expand prompt").disabled).toBe(true);
    await click(buttonWithText(container, "Download MiniMax’s prompt files"));
    expect(downloadConditionalComponents).toHaveBeenCalledWith("minimax_h3_image_pe", "describer_prompt_expansion");
    expect(value.h3ImageExpandPrompt).not.toHaveBeenCalled();
  });
});
