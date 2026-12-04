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
});
