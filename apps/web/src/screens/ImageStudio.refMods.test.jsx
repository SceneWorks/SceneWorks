// SW-7367 — saved RefMods in Image Studio: a settings tab of their own (never the LoRA picker), shown
// only for a model declaring `limits.maxRefMods`, with each RefMod's reference slots counted beside
// the native references, carried as `refModIds`, and kept in the draft while another model is picked.
//
// Model fixtures are the SHIPPED manifest entries, so the picker's gate is the real declared cap.

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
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

const api = vi.hoisted(() => ({ fetch: null }));
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  api.fetch = vi.fn(async (path) =>
    String(path).startsWith("/api/v1/ref-mods")
      ? REF_MODS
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

import { AppContext } from "../context/AppContext.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { generateButton, openSettingsTab, settingsTab } from "./imageStudio/studioTestUtils.js";
import { regenerateImage } from "../regenerateImage.js";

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
    await act(async () => {});
  }
  async function choose(select, value) {
    await act(async () => {
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await act(async () => {});
  }
  const refModReads = () => api.fetch.mock.calls.filter(([path]) => String(path).startsWith("/api/v1/ref-mods"));
  // The panel is fetched when its tab first opens.
  const openRefMods = async () => {
    await openSettingsTab("RefMods");
    await act(() => vi.dynamicImportSettled());
    await act(async () => {});
  };
  const picker = () => container.querySelector(".refmod-picker");
  const add = (id) => choose(picker().querySelector('select[aria-label="Add a RefMod"]'), id);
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

    const options = [...picker().querySelectorAll("option")].map((option) => option.textContent);
    expect(options).toEqual(expect.arrayContaining(["Ada (1 slot)", "Dance (13 slots)"]));
    expect(options.join()).not.toContain("Gone");

    await add("refmod_ada");
    await add("refmod_dance");
    expect(row("Ada").textContent).toContain("1 slot");
    expect(row("Dance").textContent).toContain("13 slots");
    expect(picker().querySelector(".refmod-slot-total").textContent).toContain("14 of 16 reference slots used");
    expect(settingsTab("RefMods").textContent).toContain("2 selected · 14 slots");

    const strength = row("Dance").querySelector('input[type="range"]');
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(strength, "0");
      strength.dispatchEvent(new Event("input", { bubbles: true }));
    });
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

    await add("refmod_ada");
    const refusal = "RefMod Ada needs 1 slot, but 16 of 16 are already taken.";
    expect(picker().textContent).toContain(refusal);
    // The new total is announced, and the refusal exactly once: by the studio's error list.
    expect(picker().querySelector('[role="status"]').textContent).toContain("17 of 16 reference slots used");
    const announced = [...container.querySelectorAll('[role="status"], [role="alert"], [aria-live]')];
    expect(announced.filter((node) => node.textContent.includes(refusal)).map((node) => node.getAttribute("aria-label"))).toEqual(["Generate errors"]);
    expect(generateButton().disabled).toBe(true);

    await click([...row("Ada").querySelectorAll("button")].find((button) => button.textContent === "Remove"));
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
    expect(picker().textContent).toContain("RefMod Dance needs 13 slots, but 5 of 16 are already taken.");
    expect(generateButton().disabled).toBe(true);
    await click([...row("Dance").querySelectorAll("button")].find((button) => button.textContent === "Remove"));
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

  it("names a replayed RefMod that was deleted or whose file changed, and renders neither until the user decides", async () => {
    draft({ mode: "text_to_image", model: H3_IMAGE.id, prompt: "Old", settingsTab: "refmods" });
    const context = baseContext();
    const deleted = { id: "refmod_deleted", strength: 1, artifactSha256: SHA, name: "Blue coat" };
    const changed = { id: "refmod_ada", strength: 0.5, artifactSha256: "b".repeat(64), name: "Ada" };
    await render({ ...context, studioLaunch: launchRecipe({ refModIds: [deleted, changed] }) });
    const button = (name, text) => [...row(name).querySelectorAll("button")].find((node) => node.textContent === text);
    expect(picker().textContent).toContain("RefMod Blue coat is no longer saved. Remove it to generate.");
    expect(generateButton().disabled).toBe(true);
    await click(button("Blue coat", "Remove"));
    expect(picker().textContent).toContain("RefMod Ada has changed since this image was made.");
    expect(row("Ada").textContent).toContain("re-created since this request was made");
    expect(generateButton().disabled).toBe(true);
    await click(button("Ada", "Use its current file"));
    expect((await sent(context)).refModIds).toEqual([{ id: "refmod_ada", strength: 0.5, name: "Ada" }]);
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
