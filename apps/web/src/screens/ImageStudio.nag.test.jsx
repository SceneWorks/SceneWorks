import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppContext } from "../context/AppContext.js";
import { withoutInfoTips } from "../components/InfoTip.jsx";
import { click, mountRoot, setInput, setSelect, settle, unmountRoot } from "../testUtils/dom.js";
import { recipeFromWorkflowShare } from "../workflowShare.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { generateButton, openSettingsTab } from "./imageStudio/studioTestUtils.js";

vi.mock("../api.js", async (importOriginal) => ({
  ...await importOriginal(),
  apiFetch: vi.fn(async (path) => path === "/api/v1/host-capabilities"
    ? { memoryGb: 128, memoryKind: "unified", platform: "macos" }
    : {}),
}));

vi.mock("../hooks/useImageReferenceStatus.js", () => ({
  useImageReferenceStatus: ({ enabled, assetId }) => ({
    active: Boolean(enabled && assetId),
    pending: false,
    error: null,
  }),
}));

const catalogPath = resolve(dirname(fileURLToPath(import.meta.url)), "../testUtils/catalogBaseline/candidate-catalog.json");
const catalog = JSON.parse(readFileSync(catalogPath, "utf8")).models;
const installed = (id) => ({ ...catalog.find((entry) => entry.id === id), installState: "installed", usable: true });
const raw = installed("krea_2_raw");
const rawWithNag = {
  ...raw,
  ui: { ...raw.ui, defaultNegativePrompt: "curated CFG negative" },
  nag: { defaultGuidance: 3.5, cfgOffGuidance: 0 },
};
const zTurbo = { ...installed("z_image_turbo"), nag: { defaultGuidance: 0, cfgOffGuidance: 0 } };
// A model whose provider declares no NAG capability (SDXL-family checkpoints gained one in SW-7522).
const unsupported = installed("z_image");
const reference = {
  id: "asset_ref",
  type: "image",
  projectId: "project_1",
  displayName: "Starting image",
  width: 1024,
  height: 1024,
  status: {},
  file: { path: "assets/images/reference.png", mimeType: "image/png" },
};
const customNag = { negativePrompt: "watermark", phi: 6.25, tau: 0.01, alpha: 0.125 };

function baseContext(models = [rawWithNag, zTurbo, unsupported]) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [reference],
    characters: [],
    createImageJob: vi.fn(async () => ({ id: "job-nag" })),
    createPreset: vi.fn(async (payload) => payload),
    gpuOptions: [],
    imageModels: models,
    models,
    latestImageAssets: [],
    recentImageAssets: [],
    studioLaunch: null,
    imageLocalJobs: [],
    loras: [],
    rememberLocalGenerationJob: vi.fn(),
    presets: [],
    requestedGpu: "",
    selectedAsset: null,
  };
}

function setTextarea(element, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
  setter.call(element, value);
  element.dispatchEvent(new window.Event("input", { bubbles: true }));
}

describe("Image Studio NAG (SW-7328)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function render(context, tab = "Sampling") {
    await act(async () => root.render(
      <AppContext.Provider value={context}>
        <ImageStudio />
      </AppContext.Provider>,
    ));
    await openSettingsTab(tab, container);
  }

  const field = (name) => [...container.querySelectorAll("label")].find(
    (label) => withoutInfoTips(label.firstChild).trim() === name,
  )?.querySelector("input, select, textarea");
  const nagGroup = () => container.querySelector('[role="group"][aria-label="Normalized Attention Guidance"]');
  const nagToggle = () => nagGroup()?.querySelector('input[type="checkbox"]');
  const setNumber = (name, value) => act(async () => setInput(field(name), value));
  const setNegative = (name, value) => act(async () => setTextarea(field(name), value));
  const button = (name) => [...container.querySelectorAll("button")].find((item) => item.textContent.trim() === name);
  const submit = async () => {
    await settle({ microtasks: 12 });
    await click(generateButton(container));
  };
  const latestRequest = (context) => context.createImageJob.mock.calls.at(-1)[0];

  it("places NAG below the ordinary negative and preserves that draft across CFG changes", async () => {
    const context = baseContext();
    await render(context);
    const ordinary = field("Negative prompt");
    expect(ordinary.value).toBe("curated CFG negative");
    expect(ordinary.closest("label").nextElementSibling).toBe(nagGroup());
    expect(nagToggle().checked).toBe(false);
    await setNegative("Negative prompt", "my CFG draft");

    await setNumber("Guidance", "0");
    expect(field("Negative prompt")).toBeUndefined();
    await submit();
    expect(latestRequest(context).negativePrompt).toBe("");
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");

    await click(nagToggle());
    expect(field("NAG negative prompt").value).toBe("");
    expect(field("Phi").value).toBe("4.0");
    expect(field("Tau").value).toBe("2.5");
    expect(field("Alpha").value).toBe("0.25");
    expect(generateButton(container).disabled).toBe(true);
    expect(container.textContent).toContain("Enter a NAG negative prompt.");
    await setNegative("NAG negative prompt", "watermark");
    await submit();
    expect(latestRequest(context)).toMatchObject({
      negativePrompt: "",
      advanced: { guidanceScale: 0, nag: { negativePrompt: "watermark", phi: 4, tau: 2.5, alpha: 0.25 } },
    });

    await setNumber("Guidance", "");
    expect(field("Negative prompt").value).toBe("my CFG draft");
    expect(field("NAG negative prompt").value).toBe("watermark");
    expect(generateButton(container).disabled).toBe(true);
    expect(container.textContent).toContain("NAG requires CFG off.");
    await setNumber("Phi", "0");
    await submit();
    expect(latestRequest(context).negativePrompt).toBe("my CFG draft");
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
  });

  it("offers NAG on any model whose catalog entry declares it, from that capability (SW-7523)", async () => {
    // The shipped catalog entries, unmodified: Qwen-Image declares CFG 4 by default and 1 as off;
    // FLUX.1-dev's `guidance` is a distilled embedding, so only its route default decides CFG.
    const qwen = installed("qwen_image");
    const fluxDev = installed("flux_dev");
    expect(qwen.nag).toMatchObject({ defaultGuidance: 4, cfgOffGuidance: 1 });
    expect(fluxDev.nag).toMatchObject({ cfgOffGuidance: 1, guidance: "embedded" });
    const context = baseContext([qwen, fluxDev, unsupported]);
    await render(context);
    expect(nagGroup()).toBeTruthy();
    expect(nagGroup().querySelector(".studio-note")).toBeNull();
    await click(nagToggle());
    await setNegative("NAG negative prompt", "watermark");
    expect(generateButton(container).disabled).toBe(true);
    expect(container.textContent).toContain("NAG requires CFG off. Set all active guidance values to 1 or turn NAG off.");
    await setNumber("Guidance", "1");
    await submit();
    expect(latestRequest(context)).toMatchObject({
      model: qwen.id,
      advanced: { guidanceScale: 1, nag: { negativePrompt: "watermark", phi: 4, tau: 2.5, alpha: 0.25 } },
    });

    await openSettingsTab("Model", container);
    await act(async () => setSelect(field("Model"), fluxDev.id));
    await openSettingsTab("Sampling", container);
    await click(nagToggle());
    await setNegative("NAG negative prompt", "watermark");
    await setNumber("Guidance", "3.5");
    await submit();
    expect(latestRequest(context)).toMatchObject({
      model: fluxDev.id,
      advanced: { guidanceScale: 3.5, nag: { negativePrompt: "watermark" } },
    });

    await openSettingsTab("Model", container);
    await act(async () => setSelect(field("Model"), unsupported.id));
    await openSettingsTab("Sampling", container);
    expect(nagGroup()).toBeNull();
  });

  it("replaces a negative prompt that stays live at CFG off while NAG is on (SW-7523)", async () => {
    // Illustrious seeds a curated CFG negative and does not declare it inert at Guidance 1, so only
    // NAG itself can keep it off the wire (the server refuses both negatives together).
    const illustrious = installed("illustrious_xl_v2");
    expect(illustrious.ui.defaultNegativePrompt).toBeTruthy();
    expect(illustrious.image?.negativePromptRequiresGuidance).toBeUndefined();
    const context = baseContext([illustrious]);
    await render(context);
    await setNumber("Guidance", "1");
    expect(field("Negative prompt").value).toBe(illustrious.ui.defaultNegativePrompt);
    await click(nagToggle());
    expect(field("Negative prompt")).toBeUndefined();
    await setNegative("NAG negative prompt", "watermark");
    await submit();
    expect(latestRequest(context)).toMatchObject({
      negativePrompt: "",
      advanced: { guidanceScale: 1, nag: { negativePrompt: "watermark" } },
    });

    await click(nagToggle());
    expect(field("Negative prompt").value).toBe(illustrious.ui.defaultNegativePrompt);
    await submit();
    expect(latestRequest(context).negativePrompt).toBe(illustrious.ui.defaultNegativePrompt);
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
  });

  it("refuses invalid numbers and active PAG before submitting", async () => {
    const context = baseContext([rawWithNag]);
    await render(context);
    await setNumber("Guidance", "0");
    await click(nagToggle());
    await setNegative("NAG negative prompt", "watermark");
    await setNumber("Tau", "0");
    expect(generateButton(container).disabled).toBe(true);
    expect(container.textContent).toContain("NAG Tau must be between 0.01 and 20.");
    await setNumber("Tau", "2.5");
    await setNumber("Phi", "20.0000001");
    expect(container.textContent).toContain("NAG Phi must be between 0 and 20.");
    await setNumber("Phi", "4");
    await setNumber("Alpha", "1e-50");
    expect(container.textContent).toContain("NAG Alpha is too small.");
    await setNumber("Alpha", "0.25");
    await setNumber("PAG scale", "1");
    expect(generateButton(container).disabled).toBe(true);
    expect(container.textContent).toContain("NAG requires PAG off.");
    expect(context.createImageJob).not.toHaveBeenCalled();

    await setNegative("NAG negative prompt", "");
    await setNumber("Alpha", "0");
    await submit();
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
    expect(latestRequest(context).advanced.pag).toEqual({ scale: 1 });
  });

  it("uses effective default CFG off on Z-Image-Turbo and clears NAG on a manual model switch", async () => {
    const context = baseContext([zTurbo, unsupported]);
    await render(context);
    expect(field("Guidance").value).toBe("");
    expect(field("Negative prompt")).toBeUndefined();
    await click(nagToggle());
    await setNegative("NAG negative prompt", "watermark");
    await submit();
    expect(latestRequest(context).advanced.nag.negativePrompt).toBe("watermark");
    expect(latestRequest(context).advanced).not.toHaveProperty("guidanceScale");

    await openSettingsTab("Model", container);
    await act(async () => setSelect(field("Model"), unsupported.id));
    await openSettingsTab("Sampling", container);
    expect(nagGroup()).toBeNull();
    await setNumber("Guidance", "0");
    expect(field("Negative prompt")).toBeTruthy();
    await submit();
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
  });

  it("restores NAG drafts and presets with custom values and keeps old presets off", async () => {
    const context = baseContext([zTurbo]);
    await render(context);
    await click(nagToggle());
    await setNegative("NAG negative prompt", customNag.negativePrompt);
    for (const [name, value] of [["Phi", "6.25"], ["Tau", "0.01"], ["Alpha", "0.125"]]) {
      await setNumber(name, value);
    }

    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render(context);
    expect(nagToggle().checked).toBe(true);
    await submit();
    expect(latestRequest(context).advanced.nag).toEqual(customNag);

    await openSettingsTab("Style", container);
    await act(async () => setInput(container.querySelector('input[aria-label="Preset name"]'), "NAG test preset"));
    await click(button("Save as preset"));
    const projectScope = [...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")]
      .find((item) => item.textContent.includes("This project"));
    await click(projectScope);
    const saved = context.createPreset.mock.calls[0][0];
    expect(saved.defaults.nag).toEqual(customNag);
    const old = { ...saved, id: "old-preset", name: "Old preset", defaults: { mode: "text_to_image" } };
    await render({ ...context, presets: [saved, old] }, "Style");
    await click(button("Old preset"));
    await openSettingsTab("Sampling", container);
    expect(nagToggle().checked).toBe(false);

    await openSettingsTab("Style", container);
    await click(button("NAG test preset"));
    await openSettingsTab("Sampling", container);
    expect(nagToggle().checked).toBe(true);
    await submit();
    expect(latestRequest(context).advanced.nag).toEqual(customNag);
  });

  it("offers NAG on a character reference from the model's capability, as the server admits it", async () => {
    // SDXL with a character reference runs the IP-Adapter lane, which forwards NAG (SW-7523); only
    // strict-control carriers block it, never the mode.
    const sdxl = installed("sdxl");
    expect(sdxl.nag).toBeTruthy();
    const character = { id: "character_1", name: "Character", looks: [], approvedReferences: [{ assetId: reference.id, asset: reference }] };
    const recipe = {
      mode: "character_image",
      model: sdxl.id,
      prompt: "a portrait",
      negativePrompt: "",
      loras: [],
      normalizedSettings: { width: 1024, height: 1024, count: 1, characterId: character.id, referenceAssetId: reference.id },
      rawAdapterSettings: { guidanceScale: 1, nag: customNag },
    };
    const context = { ...baseContext([sdxl]), characters: [character] };
    await render({ ...context, studioLaunch: { id: "character", view: "Image", recipe } });
    expect(nagToggle().checked).toBe(true);
    expect(nagGroup().querySelector(".studio-note")).toBeNull();
    await submit();
    expect(latestRequest(context)).toMatchObject({
      mode: "character_image",
      referenceAssetId: reference.id,
      advanced: { guidanceScale: 1, nag: customNag },
    });
  });

  it("replays an imported img2img workflow and refuses a replay if its NAG capability is stale", async () => {
    const context = baseContext([zTurbo]);
    const envelope = {
      schemaVersion: 1,
      sceneworksWorkflow: "image",
      mode: "text_to_image",
      model: zTurbo.id,
      prompt: "ceramic teapot",
      loras: [],
      inputs: [],
      advanced: {
        strength: 0.65,
        nag: { ...customNag, tau: Math.fround(customNag.tau) },
        nagExecutionReport: { phi: 6.25, tau: 0.01, alpha: 0.125, activeSteps: 8, totalSteps: 8 },
      },
    };
    const report = { model: { state: "resolved", catalogId: zTurbo.id }, loras: [], styles: [], inputs: [], runnable: true };
    const recipe = recipeFromWorkflowShare(envelope, report, { models: [zTurbo], referenceAssetIds: [reference.id] });
    expect(recipe.rawAdapterSettings).not.toHaveProperty("nagExecutionReport");
    await render({ ...context, studioLaunch: { id: "imported", view: "Image", recipe } });
    expect(nagToggle().checked).toBe(true);
    expect(field("Tau").value).toBe("0.01");
    await submit();
    expect(latestRequest(context)).toMatchObject({
      referenceAssetId: reference.id,
      advanced: { strength: 0.65, nag: customNag },
    });

    const stale = { ...zTurbo, nag: undefined };
    await render({ ...context, imageModels: [stale], models: [stale] });
    expect(generateButton(container).disabled).toBe(true);
    expect(container.textContent).toContain("NAG is unavailable");
    await render({ ...context, imageModels: [stale], models: [stale], studioLaunch: {
      id: "older", view: "Image", recipe: { ...recipe, rawAdapterSettings: {} },
    } });
    expect(nagGroup()).toBeNull();
    await submit();
    expect(latestRequest(context).referenceAssetId).toBeNull();
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
  });
});
