// SW-7367 — saved RefMods in Image Studio: a settings tab of their own (never the LoRA picker), shown
// only for a model declaring `limits.maxRefMods`, with each RefMod's reference slots counted beside
// the native references, carried as `refModIds`, and kept in the draft while another model is picked.
// SW-7368 adds the composition controls Video Studio has, previewed by the same route, and presets that
// carry RefMods between the studios.
//
// Model fixtures are the SHIPPED manifest entries, so the picker's gate is the real declared cap.

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";

const refMod = (id, name, frames, extra = {}) => ({
  id, name, installState: "installed", tokenCount: frames * 1024, latent: { t: frames, h: 64, w: 64 },
  baseModel: "minimax_h3_ref", artifactSha256: "a".repeat(64), ...extra,
});
const REF_MODS = [
  refMod("refmod_ada", "Ada", 1, { kind: "image", mode: "encode" }),
  refMod("refmod_dance", "Dance", 13, { kind: "video", mode: "training" }),
  refMod("refmod_gone", "Gone", 2, { installState: "missing" }),
];

// The compose route, answering as the API does for the cases here: every contributing copy takes its
// frames, and a RefMod that goes over is refused by name.
function composed(draft) {
  const native = [draft.sourceAssetId, ...(draft.referenceAssetIds ?? [])].filter(Boolean).length;
  let total = native;
  const perRefMod = draft.refModIds.map(({ id, strength, options }) => {
    const entry = REF_MODS.find((item) => item.id === id);
    const axis = draft.refModComposition?.axes?.find((item) => item.id === options?.axis?.axis);
    const off = strength === 0 || (options?.axis && Math.sign(axis?.value ?? 0) !== (options.axis.side === "a" ? -1 : 1));
    const slots = off ? 0 : entry.latent.t * (options?.copies ?? 1);
    if (total + slots > 16) throw new ApiError(`RefMod “${entry.name}” (${id}) needs ${slots} of minimax_h3_image's 16 reference slots, but ${total} are already taken`, { status: 400 });
    total += slots;
    return slots;
  });
  return {
    blocks: [], activeEntries: perRefMod.flatMap((slots, at) => (slots ? [at] : [])), frameCurves: [],
    refModTokens: (total - native) * 1024, nativeConditionTokens: native * 1024, totalTokens: total * 1024,
    stepCurve: draft.refModComposition?.stepCurve ? [{ x: 0, y: 1 }, { x: 1, y: 0 }] : null,
    imageSlots: {
      total, cap: 16, native, perRefMod,
      stepMixes: draft.refModComposition?.stepCurve ? [1, 0.8, 0.6, 0.4, 0.2, 0] : null,
    },
    promptHint: "character: a red-haired cellist", promptHintRows: [],
  };
}

const api = vi.hoisted(() => ({ fetch: null }));
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  api.fetch = vi.fn(async (path, _token, options) =>
    String(path).startsWith("/api/v1/ref-mods")
      ? REF_MODS
      : path === "/api/v1/video/ref-mods/compose"
        ? composed(JSON.parse(options.body))
      : path === "/api/v1/host-capabilities"
        ? { memoryGb: 128, memoryKind: "unified", platform: "macos" }
        : {},
  );
  return { ...actual, apiFetch: api.fetch };
});
vi.mock("../hooks/usePortableFeedback.js", () => ({
  usePortableFeedback: vi.fn(() => ({ state: "valid" })),
  usePortableBatchFeedback: vi.fn(() => null),
}));

import { ApiError } from "../api.js";
import { AppContext } from "../context/AppContext.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { addRefMod, openRefModList } from "../testUtils/refMods.js";
import { generateButton, openSettingsTab, settingsTab } from "./imageStudio/studioTestUtils.js";
import { regenerateImage } from "../regenerateImage.js";
import { recipeFromWorkflowShare } from "../workflowShare.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const manifestModels = JSON5.parse(
  readFileSync(resolve(HERE, "../../../../config/manifests/builtin.models.jsonc"), "utf8"),
).models;
const installed = (id) => ({
  ...manifestModels.find((model) => model.id === id), installState: "installed", usable: true,
});
const H3_IMAGE = installed("minimax_h3_image");
const OTHER = installed("qwen_image_2_1_turbo");
const DRAFT = "sceneworks-studio-image-project_1";
const draft = (values) => window.localStorage.setItem(DRAFT, JSON.stringify(values));

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: Array.from({ length: 5 }, (_, at) => ({
      id: `asset_${at}`, type: "image", projectId: "project_1", displayName: `Picture ${at}`, file: { path: `a${at}.png` },
    })),
    characters: [],
    createImageJob: vi.fn(async () => ({ id: "job-1" })),
    createPreset: vi.fn(async (payload) => ({ id: payload.id })),
    refinePrompt: vi.fn(),
    deleteAsset: vi.fn(),
    purgeAsset: vi.fn(),
    gpuOptions: [],
    imageModels: [H3_IMAGE, OTHER],
    models: [H3_IMAGE, OTHER],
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
    preferencesHydrated: true,
    ...overrides,
  };
}

describe("RefMods in Image Studio (SW-7367)", () => {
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
    await settlePreview();
  }
  // The preview is debounced; let it resolve.
  const settlePreview = () => act(async () => new Promise((done) => setTimeout(done, 300)));
  async function choose(select, value) {
    await act(async () => {
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settlePreview();
  }
  async function type(input, value) {
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(input, value);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await settlePreview();
  }
  const refModReads = () => api.fetch.mock.calls.filter(([path]) => String(path).startsWith("/api/v1/ref-mods"));
  // The panel is fetched when its tab first opens.
  const openRefMods = async () => {
    await openSettingsTab("RefMods");
    await act(() => vi.dynamicImportSettled());
    await act(async () => {});
  };
  const picker = () => container.querySelector(".refmod-picker");
  const add = async (name) => {
    await addRefMod(picker(), name);
    await settlePreview();
  };
  const row = (name) => [...picker().querySelectorAll(".refmod-selection")].find((li) => li.textContent.includes(name));
  const pickModel = async (id) => {
    await openSettingsTab("Model & output");
    await choose(container.querySelector(".settings-field-model select"), id);
  };

  it("picks a RefMod, shows its slots and sends it with its strength on a text-to-image render", async () => {
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist" });
    const context = baseContext();
    await render(context);
    expect(settingsTab("RefMods").textContent).toContain("None");
    expect(picker(), "the panel starts closed").toBeNull();
    await openRefMods();

    const listed = (await openRefModList(picker())).map((item) => item.querySelector(".lora-slot-meta").textContent);
    expect(listed).toHaveLength(2);
    expect(listed[0]).toMatch(/^Ada.*1 slot$/);
    expect(listed[1]).toMatch(/^Dance.*13 slots$/);

    await add("Ada");
    await add("Dance");
    expect(row("Ada").textContent).toContain("1 slot");
    expect(row("Dance").textContent).toContain("13 slots");
    expect(picker().querySelector(".refmod-slot-total").textContent).toContain("14 of 16 reference slots used");
    expect(settingsTab("RefMods").textContent).toContain("2 selected · 14 slots");

    const strength = row("Dance").querySelector('input[type="range"]');
    await type(strength, "0");
    expect(row("Dance").textContent, "strength 0 takes no slot").toContain("0 slots");
    expect(picker().querySelector(".refmod-slot-total").textContent).toContain("1 of 16");

    await click(generateButton());
    const request = context.createImageJob.mock.calls[0][0];
    expect(request).toMatchObject({
      mode: "text_to_image",
      model: "minimax_h3_image",
      refModIds: [{ id: "refmod_ada", strength: 1 }, { id: "refmod_dance", strength: 0 }],
    });
    expect(request.loras).toEqual([]);

    await openSettingsTab("LoRAs");
    expect(container.querySelector(".image-settings-tabs [role='tabpanel']").textContent).not.toContain("Ada");
  });

  it("counts the native references and names the RefMod that does not fit", async () => {
    draft({
      mode: "edit_image", model: H3_IMAGE.id, prompt: "Put them on a stage",
      referenceAssetIds: ["asset_0", "asset_1", "asset_2"], refModIds: [{ id: "refmod_dance", strength: 1 }],
      settingsTab: "refmods",
    });
    const context = baseContext();
    await render(context);
    expect(picker().querySelector(".refmod-slot-total").textContent).toContain("16 of 16 reference slots used");
    expect(picker().querySelector(".refmod-slot-total").textContent).toContain("3 slots for reference images, 13 slots for RefMods");
    expect(generateButton().disabled).toBe(false);

    await add("Ada");
    const refusal = "RefMod “Ada” (refmod_ada) needs 1 of minimax_h3_image's 16 reference slots, but 16 are already taken";
    expect(picker().textContent).toContain(refusal);
    // A refused draft has no slot total, and the refusal is announced once: by the studio's error list.
    expect(picker().querySelector('[role="status"]')).toBeNull();
    const announced = [...container.querySelectorAll('[role="status"], [role="alert"], [aria-live]')];
    expect(announced.filter((node) => node.textContent.includes(refusal)).map((node) => node.getAttribute("aria-label"))).toEqual(["Generate errors"]);
    expect(generateButton().disabled).toBe(true);

    await click([...row("Ada").querySelectorAll("button")].find((button) => button.title === "Remove"));
    await click(generateButton());
    expect(context.createImageJob.mock.calls[0][0]).toMatchObject({
      mode: "edit_image",
      referenceAssetIds: ["asset_0", "asset_1", "asset_2"],
      refModIds: [{ id: "refmod_dance", strength: 1 }],
    });
  });

  it("hides RefMods on other models, keeps the draft's selection and never sends it", async () => {
    draft({
      mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", refModIds: [{ id: "refmod_ada", strength: 0.5 }],
    });
    const context = baseContext();
    await render(context);
    expect(settingsTab("RefMods").textContent).toContain("1 selected");

    await pickModel(OTHER.id);
    expect(settingsTab("RefMods")).toBeUndefined();
    await click(generateButton());
    expect(context.createImageJob.mock.calls[0][0].model).toBe(OTHER.id);
    expect(context.createImageJob.mock.calls[0][0]).not.toHaveProperty("refModIds");
    await act(async () => new Promise((done) => setTimeout(done, 600)));
    expect(JSON.parse(window.localStorage.getItem(DRAFT)).refModIds).toEqual([{ id: "refmod_ada", strength: 0.5 }]);

    await pickModel(H3_IMAGE.id);
    await click(generateButton());
    expect(context.createImageJob.mock.calls[1][0].refModIds).toEqual([{ id: "refmod_ada", strength: 0.5 }]);
  });

  it("reads no RefMod catalog for a model that takes none", async () => {
    draft({ mode: "text_to_image", model: OTHER.id, prompt: "A cellist" });
    await render(baseContext());
    expect(settingsTab("RefMods")).toBeUndefined();
    expect(refModReads()).toHaveLength(0);
  });

  it("blocks Generate for a selected RefMod whose file is missing or which was deleted", async () => {
    for (const [id, message] of [["refmod_gone", "RefMod Gone:"], ["refmod_deleted", "RefMod refmod_deleted is no longer saved"]]) {
      draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", refModIds: [{ id, strength: 1 }], settingsTab: "refmods" });
      await render(baseContext());
      expect(picker().textContent).toContain(message);
      expect(generateButton().disabled).toBe(true);
      await unmountRoot(root, container);
      ({ container, root } = mountRoot());
    }
  });

  const label = (text) => container.querySelector(`[aria-label="${text}"]`);
  const button = (text) => [...container.querySelectorAll("button")].find((item) => item.textContent.trim() === text);
  const drafts = () => api.fetch.mock.calls.filter(([path]) => path === "/api/v1/video/ref-mods/compose")
    .map(([, , options]) => JSON.parse(options.body));
  const compositionButton = () => container.querySelector(".refmod-picker-foot > .refmod-disclosure");
  const slotTotal = () => picker().querySelector(".refmod-slot-total").textContent;

  it("edits every composition control, previews the draft and sends exactly that", async () => {
    draft({
      mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", settingsTab: "refmods", scheduler: "beta",
      refModIds: [{ id: "refmod_ada", strength: 1 }, { id: "refmod_dance", strength: 1 }],
    });
    const context = baseContext();
    await render(context);
    expect(compositionButton().getAttribute("aria-expanded"), "closed until wanted").toBe("false");
    expect(slotTotal()).toContain("14,336 reference tokens");

    // Ada and Dance on opposite sides: only Dance's side is on, and the count follows the engine.
    await click(button("Add axis"));
    await choose(label("Axis for Ada"), "0");
    await choose(label("Axis for Dance"), "0");
    await choose(label("Axis side for Dance"), "b");
    await type(label("Axis axis1 value"), "0.5");
    expect(slotTotal()).toContain("13 of 16 reference slots used");
    expect(row("Ada").textContent).toContain("0 slots");

    await type(label("Copies of Ada"), "3");
    await choose(label("Retention preset"), "attribute_transfer");
    await click(label("Scramble RefMods"));
    await type(label("Scramble seed"), "42");
    await click(label("Use a step curve"));
    await choose(label("Step curve shape"), "linear");
    await choose(label("Dance frame curve"), "perFrame");
    await type(label("Dance per-frame values"), "0, 0.5, 1");
    expect(label("Ada frame curve"), "a one-frame RefMod has no frame curve here").toBeNull();
    expect(label("RefMod composition").textContent).toContain("This also changes your reference images, not only the RefMods.");
    expect(label("RefMod composition").textContent).toContain("Strength at each of the 6 denoising steps: 1.00, 0.80, 0.60, 0.40, 0.20, 0.00");

    const wanted = {
      refModIds: [
        { id: "refmod_ada", strength: 1, options: { copies: 3, axis: { axis: "axis1", side: "a" } } },
        { id: "refmod_dance", strength: 1, options: {
          axis: { axis: "axis1", side: "b" }, frameCurve: { type: "perFrame", values: [0, 0.5, 1] } } },
      ],
      refModComposition: {
        retention: 0.4, axes: [{ id: "axis1", value: 0.5 }], scrambleSeed: 42,
        stepCurve: { direction: "concept_at_end", shape: "linear", value: 1 },
      },
    };
    expect(drafts().at(-1)).toEqual({
      projectId: "project_1", model: H3_IMAGE.id, sourceAssetId: null, referenceAssetId: null, ...wanted, advanced: { scheduler: "beta" },
    });
    await click(generateButton());
    expect(context.createImageJob.mock.calls[0][0]).toMatchObject(wanted);
    await act(async () => new Promise((done) => setTimeout(done, 600)));
    expect(JSON.parse(window.localStorage.getItem(DRAFT))).toMatchObject(wanted);

    await click(button("Apply hint to prompt"));
    await click(generateButton());
    expect(context.createImageJob.mock.calls[1][0].prompt).toContain("A cellist. character: a red-haired cellist");
  });

  it("never sends a saved setting that has nothing to act on", async () => {
    const stepCurve = { direction: "concept_at_end", shape: "linear", value: 1 };
    const frameCurve = { type: "envelope", direction: "constant", shape: "linear", value: 0 };
    draft({
      mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", settingsTab: "refmods",
      refModIds: [{ id: "refmod_ada", strength: 1, options: { copies: 2, frameCurve } }], refModComposition: { retention: 0.5, stepCurve },
    });
    let context = baseContext();
    await render(context);
    expect(label("Composition for Ada").textContent).toContain("Its frame curve isn't sent");
    await click(generateButton());
    expect(context.createImageJob.mock.calls[0][0].refModIds).toEqual([{ id: "refmod_ada", strength: 1, options: { copies: 2 } }]);
    await click(button("Remove the curve"));
    expect(label("Composition for Ada").textContent).not.toContain("frame curve");

    // Without a RefMod or a reference image nothing is left to compose, so nothing is sent; what the
    // draft keeps stays visible, and one button clears it.
    await click([...row("Ada").querySelectorAll("button")].find((item) => item.title === "Remove"));
    await settlePreview();
    expect(compositionButton().textContent).toContain("Retention 0.50 · Step curve");
    expect(label("Master retention").value).toBe("0.5");
    expect(label("Use a step curve").checked).toBe(true);
    expect(label("Scramble RefMods")).toBeNull();
    expect(picker().textContent).toContain("Retention, axes and scramble are not sent without a RefMod.");
    expect(picker().textContent).toContain("The step curve is not sent without a RefMod or a reference image.");
    expect(settingsTab("RefMods").textContent).toContain("None");
    await click(generateButton());
    expect(context.createImageJob.mock.calls[1][0]).not.toHaveProperty("refModComposition");
    await click(button("Reset composition"));
    expect(container.querySelector(".refmod-composition-disclosure")).toBeNull();

    // With reference images alone the step curve acts on them, and only it is sent.
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    draft({
      mode: "edit_image", model: H3_IMAGE.id, prompt: "A stage", settingsTab: "refmods",
      referenceAssetIds: ["asset_0", "asset_1"], refModComposition: { retention: 0.5, stepCurve },
    });
    context = baseContext();
    await render(context);
    expect(settingsTab("RefMods").textContent).toContain("Step curve");
    expect(slotTotal()).toContain("2 of 16 reference slots used");
    expect(label("Master retention").value).toBe("0.5");
    await click(generateButton());
    expect(context.createImageJob.mock.calls[0][0].refModComposition).toEqual({ stepCurve });
    await click(label("Use a step curve"));
    await click(generateButton());
    expect(context.createImageJob.mock.calls[1][0]).not.toHaveProperty("refModComposition");
  });

  it("blocks Generate while a RefMod sits on an axis with no name", async () => {
    draft({
      mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", settingsTab: "refmods",
      refModIds: [{ id: "refmod_ada", strength: 1, options: { axis: { axis: "mood", side: "b" } } }],
      refModComposition: { axes: [{ id: "mood", value: 1 }] },
    });
    await render(baseContext());
    expect(generateButton().disabled).toBe(false);
    await type(label("Axis 1 name"), "");
    expect(generateButton().disabled).toBe(true);
    expect(picker().textContent).toContain("“Ada” is on axis 1, which has no name");
  });

  it("doesn't block Generate while the API can't answer, and checks again when it can or a RefMod is relinked", async () => {
    const original = api.fetch.getMockImplementation();
    onTestFinished(() => api.fetch.mockImplementation(original));
    let refMods = REF_MODS;
    let failure = new ApiError("Bad gateway", { status: 502 });
    api.fetch.mockImplementation(async (path, ...rest) => {
      if (path === "/api/v1/video/ref-mods/compose" && failure) throw failure;
      return String(path).startsWith("/api/v1/ref-mods") ? refMods : original(path, ...rest);
    });
    draft({
      mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", settingsTab: "refmods",
      refModIds: [{ id: "refmod_ada", strength: 1 }],
    });
    const context = baseContext();
    await render(context);
    expect(picker().textContent).toContain("Couldn't check the composition just now");
    expect(generateButton().disabled).toBe(false);
    failure = null;
    await act(async () => new Promise((done) => setTimeout(done, 2100)));
    expect(picker().textContent).not.toContain("Couldn't check the composition");
    expect(slotTotal()).toContain("1,024 reference tokens");

    // A refusal stands until the selected RefMod's catalog entry changes; relinking changes no draft.
    failure = new ApiError("RefMod “Ada” is missing its file", { status: 400 });
    refMods = [{ ...REF_MODS[0], installState: "missing" }];
    const finished = (id) => ({ id, type: "ref_mod_import", status: "completed" });
    await render({ ...context, jobs: [finished("job_1")] });
    await type(row("Ada").querySelector('input[type="range"]'), "0.5");
    expect(generateButton().disabled).toBe(true);
    failure = null;
    refMods = REF_MODS;
    await render({ ...context, jobs: [finished("job_1"), finished("job_2")] });
    expect(generateButton().disabled).toBe(false);
  });

  describe("presets (SW-7368)", () => {
    const VIDEO_PRESET = {
      id: "cellist_mix", name: "Cellist mix", scope: "global", workflow: "reference_to_video", model: "minimax_h3_ref",
      modes: ["reference_to_video"], prompt: { prefix: "cinematic clip" }, loras: [{ id: "video_lora", weight: 1 }],
      defaults: {
        mode: "reference_to_video", prompt: "A video prompt", duration: 5, steps: 20,
        refModIds: [{ id: "refmod_ada", strength: 0.7, options: { copies: 3 } }, { id: "refmod_left", strength: 1 }],
        refModComposition: { retention: 0.4, stepCurve: { direction: "concept_at_end", shape: "ease", value: 1 } },
      },
    };

    it("takes the RefMods and composition of a Video Studio preset, and nothing else of it", async () => {
      draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", settingsTab: "refmods", selectedPresetId: "none" });
      const context = baseContext({
        presets: [VIDEO_PRESET],
        studioLaunch: { id: "launch", view: "Image", presetId: VIDEO_PRESET.id },
      });
      await render(context);
      await openSettingsTab("Style");
      expect(container.textContent).toContain("Cellist mix (RefMods only)");
      await openRefMods();
      expect(picker().textContent).toContain("not in your catalog, so they were left out: refmod_left");
      await click(generateButton());
      const request = context.createImageJob.mock.calls[0][0];
      expect(request.refModIds).toEqual([{ id: "refmod_ada", strength: 0.7, options: { copies: 3 } }]);
      expect(request.refModComposition).toEqual(VIDEO_PRESET.defaults.refModComposition);
      expect(request).toMatchObject({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", recipePresetId: null, loras: [] });
    });

    it("drops the previous preset's composition when the next one has RefMods and none", async () => {
      const next = { ...VIDEO_PRESET, id: "plain_mix", name: "Plain mix", defaults: { refModIds: [{ id: "refmod_dance", strength: 1 }] } };
      draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", settingsTab: "refmods", selectedPresetId: "none" });
      const context = baseContext({ presets: [VIDEO_PRESET, next] });
      await render({ ...context, studioLaunch: { id: "a", view: "Image", presetId: VIDEO_PRESET.id } });
      expect(label("Master retention").value).toBe("0.4");
      await render({ ...context, studioLaunch: { id: "b", view: "Image", presetId: next.id } });
      expect(label("Master retention").value).toBe("1");
      await click(generateButton());
      const request = context.createImageJob.mock.calls[0][0];
      expect(request.refModIds).toEqual([{ id: "refmod_dance", strength: 1 }]);
      expect(request).not.toHaveProperty("refModComposition");
    });

    it("offers no Video Studio preset to a model without RefMods", async () => {
      draft({ mode: "text_to_image", model: OTHER.id, prompt: "A cellist" });
      await render(baseContext({ presets: [VIDEO_PRESET] }));
      await openSettingsTab("Style");
      expect(container.textContent).not.toContain("Cellist mix");
    });

    it("saves the RefMods and composition without pins, digests or names", async () => {
      draft({
        mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist",
        refModIds: [
          { id: "refmod_ada", strength: 0.5, artifactSha256: "a".repeat(64), latentSha256: "c".repeat(64), name: "Ada", options: { copies: 2 } },
        ],
        refModComposition: { retention: 0.7 },
      });
      const context = baseContext();
      await render(context);
      await openSettingsTab("Style");
      await type(label("Preset name"), "Cellist still");
      await click([...container.querySelectorAll("button")].find((item) => item.textContent.includes("Save as preset")));
      await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find((item) => item.textContent.includes("This project")));
      const { refModIds, refModComposition } = context.createPreset.mock.calls[0][0].defaults;
      expect(refModIds).toEqual([{ id: "refmod_ada", strength: 0.5, options: { copies: 2 } }]);
      expect(refModComposition).toEqual({ retention: 0.7 });
    });
  });

  it("regenerates an image whose job is gone with its recorded RefMods and composition", async () => {
    const refModIds = [{ id: "refmod_ada", strength: 0.5, artifactSha256: "a".repeat(64) }];
    const refModComposition = { retention: 0.7 };
    await regenerateImage({
      asset: {
        id: "asset_0", type: "image", projectId: "project_1",
        recipe: {
          model: "minimax_h3_image", mode: "text_to_image", prompt: "A cellist",
          normalizedSettings: { width: 1024, height: 1024, refModIds, refModComposition }, rawAdapterSettings: {},
        },
      },
      projectId: "project_1", token: "t", models: [H3_IMAGE], assets: [],
      beforeCreate: async () => true, onCreated: () => {}, isCurrentProject: () => true,
    });
    const [path, , options] = api.fetch.mock.calls.at(-1);
    expect(path).toBe("/api/v1/image/jobs");
    expect(JSON.parse(options.body)).toMatchObject({ refModIds, refModComposition });
  });

  // ---- SW-7369: handoff from Training Studio, drafts, replay -------------------------------------
  const SHA = "a".repeat(64);
  const launchRefMod = (refModId, refModName, id = "launch_1") => ({ id, view: "Image", refModId, refModName });
  const launchRecipe = (normalizedSettings, id = "replay_1") => ({
    id, view: "Image",
    recipe: { model: H3_IMAGE.id, mode: "text_to_image", prompt: "A cellist", normalizedSettings, rawAdapterSettings: {} },
  });
  const savedDraft = async () => {
    await act(async () => new Promise((done) => setTimeout(done, 600)));
    return JSON.parse(window.localStorage.getItem(DRAFT));
  };
  const sent = async (context) => {
    await click(generateButton());
    return context.createImageJob.mock.calls.at(-1)[0];
  };

  it("takes a RefMod from Training Studio: selects a model that uses it and opens the RefMods tab", async () => {
    draft({ mode: "character_image", model: OTHER.id, prompt: "A cellist" });
    const context = baseContext({ studioLaunch: launchRefMod("refmod_ada", "Ada") });
    await render(context);
    await act(() => vi.dynamicImportSettled());
    expect(settingsTab("RefMods").textContent).toContain("1 selected");
    expect(row("Ada")).toBeDefined();
    const request = await sent(context);
    // H3-Image has no character mode, so the launch lands in the mode a RefMod alone can render.
    expect(request).toMatchObject({
      model: H3_IMAGE.id, mode: "text_to_image", prompt: "A cellist", refModIds: [{ id: "refmod_ada", strength: 1 }],
    });
  });

  it("keeps the draft's other settings, and leaves a RefMod it already holds as it was", async () => {
    const held = { id: "refmod_ada", strength: 0.4, options: { copies: 2 }, artifactSha256: SHA };
    draft({ mode: "edit_image", model: H3_IMAGE.id, prompt: "On a stage", referenceAssetIds: ["asset_0"], refModIds: [held] });
    const context = baseContext({ studioLaunch: launchRefMod("refmod_ada", "Ada") });
    await render(context);
    expect(await sent(context)).toMatchObject({ mode: "edit_image", referenceAssetIds: ["asset_0"], refModIds: [held] });
  });

  it("adds a RefMod that does not fit and names it instead of dropping it", async () => {
    draft({
      mode: "edit_image", model: H3_IMAGE.id, prompt: "On a stage",
      referenceAssetIds: ["asset_0", "asset_1", "asset_2", "asset_3"], refModIds: [{ id: "refmod_ada", strength: 1 }],
    });
    await render(baseContext({ studioLaunch: launchRefMod("refmod_dance", "Dance") }));
    await act(() => vi.dynamicImportSettled());
    expect(row("Ada")).toBeDefined();
    expect(row("Dance")).toBeDefined();
    expect(picker().textContent).toContain("RefMod “Dance” (refmod_dance) needs 13 of minimax_h3_image's 16 reference slots, but 5 are already taken");
    expect(generateButton().disabled).toBe(true);
    await click([...row("Dance").querySelectorAll("button")].find((button) => button.title === "Remove"));
    expect(generateButton().disabled).toBe(false);
  });

  it("keeps the RefMod in the draft and says what to install when no installed model uses RefMods", async () => {
    draft({ mode: "text_to_image", model: OTHER.id, prompt: "A cellist" });
    const context = baseContext({
      imageModels: [OTHER], models: [{ ...H3_IMAGE, installState: "missing" }, OTHER], studioLaunch: launchRefMod("refmod_ada", "Ada"),
    });
    await render(context);
    const notice = () => [...container.querySelectorAll('[role="status"]')].find((node) => node.textContent.includes("“Ada”"));
    expect(notice().textContent).toContain("Download MiniMax-H3-Image in Models");
    const button = (text) => [...notice().querySelectorAll("button")].find((node) => node.textContent === text);
    await click(button("Open Models"));
    expect(context.setActiveView).toHaveBeenCalledWith("Models");
    const request = await sent(context);
    expect(request.model, "the selected model is left alone").toBe(OTHER.id);
    expect(request).not.toHaveProperty("refModIds");
    expect((await savedDraft()).refModIds).toEqual([{ id: "refmod_ada", strength: 1 }]);
    await click(button("Dismiss"));
    expect(notice()).toBeUndefined();
  });

  it("restores a draft's RefMods with their options, pin and composition", async () => {
    const refModIds = [
      { id: "refmod_dance", strength: 0.3, options: { axis: { axis: "mood", side: "b" } }, artifactSha256: SHA, name: "Dance" },
    ];
    const refModComposition = {
      retention: 0.4, axes: [{ id: "mood", value: 0.5 }], scrambleSeed: 9,
      stepCurve: { direction: "concept_at_end", shape: "ease", value: 1 },
    };
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", refModIds, refModComposition });
    const context = baseContext();
    await render(context);
    expect(await sent(context)).toMatchObject({ refModIds, refModComposition });
    expect(await savedDraft()).toMatchObject({ refModIds, refModComposition });

    await pickModel(OTHER.id);
    const other = await sent(context);
    expect(other).not.toHaveProperty("refModIds");
    expect(other).not.toHaveProperty("refModComposition");
    expect(await savedDraft()).toMatchObject({ refModIds, refModComposition });
  });

  it("replays an image's RefMods in place of the draft's, and clears them for an image made without any", async () => {
    draft({
      mode: "text_to_image", model: H3_IMAGE.id, prompt: "Old",
      refModIds: [{ id: "refmod_dance", strength: 1 }], refModComposition: { retention: 0.4 },
    });
    const refModIds = [{ id: "refmod_ada", strength: 0.6, options: { copies: 2 }, artifactSha256: SHA, name: "Ada" }];
    const refModComposition = { retention: 0.7, scrambleSeed: 3 };
    const context = baseContext();
    await render(context);
    // The pictures the RefMod was made from are not in this project: a replay never asks for them.
    await render({ ...context, assets: [], studioLaunch: launchRecipe({ refModIds, refModComposition }) });
    expect(await sent(context)).toMatchObject({ prompt: "A cellist", refModIds, refModComposition });

    await render({ ...context, studioLaunch: launchRecipe({}, "replay_2") });
    const plain = await sent(context);
    expect(plain).not.toHaveProperty("refModIds");
    expect(plain).not.toHaveProperty("refModComposition");
    expect(settingsTab("RefMods").textContent).toContain("None");
    expect((await savedDraft()).refModIds).toEqual([]);
  });

  it.each(["replayed image", "shared workflow"])("restores a %s's step curve, shows it and sends it", async (source) => {
    const stepCurve = { direction: "concept_at_end", shape: "linear", value: 1 };
    const refModComposition = { retention: 0.7, stepCurve };
    const refModIds = [{ id: "refmod_ada", strength: 0.6, artifactSha256: SHA, name: "Ada" }];
    const shared = (refMods) =>
      recipeFromWorkflowShare(
        { sceneworksWorkflow: "image", model: H3_IMAGE.id, mode: "text_to_image", prompt: "A cellist", width: 1024, height: 1024, refModComposition },
        { refMods },
      );
    const match = { state: "resolved", catalogId: "refmod_ada", catalogSha256: SHA, strength: 0.6, name: "Ada" };
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "Old", settingsTab: "refmods" });
    const context = baseContext();
    const studioLaunch = source === "shared workflow"
      ? { id: "share_1", view: "Image", recipe: shared([match]) }
      : launchRecipe({ refModIds, refModComposition });
    await render({ ...context, studioLaunch });
    await act(() => vi.dynamicImportSettled());
    expect(label("Use a step curve").checked).toBe(true);
    expect(label("Step curve direction").value).toBe("concept_at_end");
    expect(picker().textContent).toContain("Strength at each of the 6 denoising steps");
    expect(await sent(context)).toMatchObject({ refModIds, refModComposition });
    if (source !== "shared workflow") return;

    // None of its RefMods is here: the step curve alone is kept, in view and unsent until it has a slot.
    await render({ ...context, studioLaunch: { id: "share_2", view: "Image", recipe: shared([{ ...match, state: "missing" }]) } });
    expect(label("Use a step curve").checked).toBe(true);
    expect(label("Master retention")).toBeNull();
    expect(await sent(context)).not.toHaveProperty("refModComposition");
  });

  it("names a replayed RefMod that was deleted or whose file changed, and renders neither until the user decides", async () => {
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "Old", settingsTab: "refmods" });
    const context = baseContext();
    const deleted = { id: "refmod_deleted", strength: 1, artifactSha256: SHA, name: "Blue coat" };
    const changed = { id: "refmod_ada", strength: 0.5, artifactSha256: "b".repeat(64), name: "Ada" };
    await render({ ...context, studioLaunch: launchRecipe({ refModIds: [deleted, changed] }) });
    const button = (name, text) => [...row(name).querySelectorAll("button")].find((node) => node.textContent === text);
    expect(picker().textContent).toContain("RefMod Blue coat is no longer saved. Remove it to generate.");
    expect(generateButton().disabled).toBe(true);
    await click(label("Remove Blue coat"));
    expect(picker().textContent).toContain("RefMod Ada has changed since this image was made.");
    expect(row("Ada").textContent).toContain("re-created since this request was made");
    expect(generateButton().disabled).toBe(true);
    await click(button("Ada", "Use its current file"));
    expect((await sent(context)).refModIds).toEqual([{ id: "refmod_ada", strength: 0.5, name: "Ada" }]);
  });

  it("gives a replay's pinned RefMods back, deleted ones included, when a preset is applied and then cleared", async () => {
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "Old", selectedPresetId: "none" });
    const preset = {
      id: "dance_mix", name: "Dance mix", scope: "global", workflow: "text_to_image", model: H3_IMAGE.id, modes: ["text_to_image"], loras: [],
      defaults: { refModIds: [{ id: "refmod_dance", strength: 1, artifactSha256: "d".repeat(64) }] },
    };
    const context = baseContext({ presets: [preset] });
    const chip = async (name) => {
      await openSettingsTab("Style");
      await click([...container.querySelectorAll(".preset-chips button")].find((node) => node.textContent.includes(name)));
      await settlePreview();
    };
    const pinned = { id: "refmod_ada", strength: 0.5, artifactSha256: SHA, name: "Ada" };
    const deleted = { id: "refmod_deleted", strength: 1, artifactSha256: SHA, name: "Blue coat" };
    await render({ ...context, studioLaunch: launchRecipe({ refModIds: [pinned, deleted] }) });
    await chip("Dance mix");
    expect((await sent(context)).refModIds).toEqual([{ id: "refmod_dance", strength: 1 }]);
    await chip("None");
    await openRefMods();
    expect(picker().textContent).toContain("RefMod Blue coat is no longer saved. Remove it to generate.");
    expect(generateButton().disabled).toBe(true);
    await click([...row("Blue coat").querySelectorAll("button")].find((node) => node.title === "Remove"));
    expect((await sent(context)).refModIds).toEqual([pinned]);
  });

  it("gives the draft's RefMods back with None after presets that name a deleted RefMod", async () => {
    const held = { id: "refmod_ada", strength: 0.4 };
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "A cellist", selectedPresetId: "none", refModIds: [held] });
    const preset = (id, strength) => ({
      id, name: id, scope: "global", workflow: "text_to_image", model: H3_IMAGE.id, modes: ["text_to_image"], loras: [],
      defaults: { refModIds: [{ id: "refmod_dance", strength }, { id: "refmod_deleted", strength: 1 }] },
    });
    const context = baseContext({ presets: [preset("first_mix", 1), preset("second_mix", 0.5)] });
    await render(context);
    const chip = async (name) => {
      await openSettingsTab("Style");
      await click([...container.querySelectorAll(".preset-chips button")].find((node) => node.textContent.includes(name)));
      await settlePreview();
    };
    await chip("first_mix");
    expect((await sent(context)).refModIds).toEqual([{ id: "refmod_dance", strength: 1 }]);
    await chip("None");
    expect((await sent(context)).refModIds).toEqual([held]);
    await chip("first_mix");
    await chip("second_mix");
    expect((await sent(context)).refModIds).toEqual([{ id: "refmod_dance", strength: 0.5 }]);
    await chip("None");
    expect((await sent(context)).refModIds).toEqual([held]);
  });

  it("keeps a replayed one-frame RefMod's curve, which can turn it off, also on its current file", async () => {
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "Old", settingsTab: "refmods" });
    const context = baseContext();
    const off = { id: "refmod_ada", strength: 1, options: { frameCurve: { type: "perFrame", values: [0] } }, name: "Ada" };
    await render({ ...context, studioLaunch: launchRecipe({ refModIds: [{ ...off, artifactSha256: SHA }] }) });
    await act(() => vi.dynamicImportSettled());
    expect(label("Composition for Ada").textContent).toContain("Its frame curve came with the saved request");
    expect((await sent(context)).refModIds).toEqual([{ ...off, artifactSha256: SHA }]);
    await render({ ...context, studioLaunch: launchRecipe({ refModIds: [{ ...off, artifactSha256: "b".repeat(64) }] }, "replay_2") });
    await click([...row("Ada").querySelectorAll("button")].find((node) => node.textContent === "Use its current file"));
    expect((await sent(context)).refModIds).toEqual([off]);
    await click([...label("Composition for Ada").querySelectorAll("button")].find((node) => node.textContent === "Remove the curve"));
    expect((await sent(context)).refModIds).toEqual([{ id: "refmod_ada", strength: 1, name: "Ada" }]);
  });

  it("sends a batch's prompts with the same RefMods and composition", async () => {
    const refModIds = [{ id: "refmod_ada", strength: 0.5 }];
    draft({
      mode: "text_to_image", model: H3_IMAGE.id, prompt: "", batchMode: true, batchPromptsText: "a fox\n---\nan owl",
      refModIds, refModComposition: { retention: 0.7 },
    });
    const runBatch = vi.fn();
    await render(baseContext({ backgroundImageBatch: { runBatch, batchRun: null } }));
    await click([...container.querySelectorAll("button")].find((node) => /Generate 2|Run batch|Generate batch/i.test(node.textContent)));
    const { buildBatchJobRequest } = runBatch.mock.calls[0][0];
    expect(buildBatchJobRequest("a fox")).toMatchObject({ prompt: "a fox", refModIds, refModComposition: { retention: 0.7 } });
  });
});
