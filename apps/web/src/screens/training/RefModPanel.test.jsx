// SW-6056 / SW-6057 — Training Studio → RefMod: ordered mixed inputs (stills, videos, GIFs,
// datasets, folders), masks and load caps, every engine extraction control, the server's plan
// preview with exclusions and frame/crop decisions, creation presets (apply/save/rename/delete),
// queueing a `ref_mod_create` job, the job's cancel/retry through the shared job actions, and the
// separate saved-RefMod catalog with the actual geometry and tokens.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../../testUtils/dom.js";

const PLAN = {
  recipe: { maxTokens: 8192 },
  sources: [
    { inputIndex: 0, label: "img_a", kind: "image", frameIndices: [0], fit: "own", crop: null,
      pixelWidth: 1024, pixelHeight: 1024, minSizeUpscaled: false, storedLatent: [1, 64, 64] },
    { inputIndex: 2, label: "walk.mp4", kind: "video", frameIndices: [0, 8, 16], fit: "centerCrop",
      crop: { x: 280, y: 0, width: 720, height: 720 }, pixelWidth: 1024, pixelHeight: 1024,
      minSizeUpscaled: false, storedLatent: [2, 64, 64] },
  ],
  excluded: [{ inputIndex: 1, label: "broken.mp4", reason: "unreadable: no video stream" }],
  latentShape: [24, 3, 64, 64], estimatedTokens: 3072, tokensPerFrame: 1024, tokenBudget: 8192,
  exact: true, tags: ["1 img, 1 vid"], warnings: ["refineSteps 5 only applies to training mode"],
};
const PREVIEW = {
  plan: PLAN,
  sources: [
    { inputIndex: 0, label: "img_a", status: "planned", original: { width: 1024, height: 1024, frames: 1 } },
    { inputIndex: 2, label: "broken.mp4", status: "excluded", reason: "no video stream" },
    { inputIndex: 2, label: "walk.mp4", status: "planned", original: { width: 1280, height: 720, frames: 120 } },
  ],
  skipped: [{ inputIndex: 2, folder: "assets/refs", name: "notes.txt", reason: "not an image or video" }],
  masks: [],
  framesEstimated: true,
  exact: false,
};
const OPTIONS = {
  concepts: [
    { id: "generic", description: "unspecified / mixed" },
    { id: "identity", description: "a specific person/character — use mode=\"encode\" for this" },
    { id: "pose_motion", description: "a pose, dance, gesture, camera move" },
    { id: "clothing", description: "an outfit / garment, decoupled from who's wearing it" },
    { id: "background", description: "environment / set / location plate" },
    { id: "style", description: "look/grade/animation style, not a concrete subject" },
  ],
};
// SW-7370: what the API answers for `encoder` — the models that supply the VAE encoder.
const encoderWire = (installed, licenseRequired = []) => {
  const options = [
    { model: "minimax_h3_ref", name: "MiniMax-H3 References", sizeBytes: 10 * 1024 ** 3 },
    { model: "minimax_h3_image", name: "MiniMax-H3-Image", sizeBytes: 2 * 1024 ** 3 },
  ].map((option) => ({
    ...option,
    installed: installed.includes(option.model),
    licenseRequired: licenseRequired.includes(option.model),
  }));
  const chosen = options.find((option) => option.installed) ?? options[0];
  return { model: chosen.model, installed: chosen.installed, options };
};
const IDENTITY = {
  name: "", description: "", conceptType: "identity", tags: [], mode: "encode", shortEdge: 1024,
  canvas: { kind: "firstSource" }, crop: "center", poolH: 16, poolW: 16, latentFrames: 16,
  frameSnap: "causal4k1", refineSteps: 0, refineLr: 0.02, multiplier: 1, maxTokens: 8192,
  dedupThreshold: 0.02, backgroundRetention: 0,
};
const WALK = {
  ...IDENTITY, description: "walk cycle", conceptType: "pose_motion", tags: ["gait"], mode: "training",
  shortEdge: 768, crop: "stretch", poolH: 8, poolW: 12, latentFrames: 7, frameSnap: "none",
  refineSteps: 250, refineLr: 0.05, multiplier: 3, maxTokens: 4096, dedupThreshold: 0.1,
  backgroundRetention: 0.4,
};
const PRESETS = [
  { id: "builtin_identity", name: "Identity (encode)", builtin: true, recipe: IDENTITY,
    load: { maxItems: 32, maxFrames: 240, maxEdge: 1024, gifFrames: "first" } },
  { id: "builtin_pooled", name: "Pooled (training, no refinement)", builtin: true,
    recipe: { ...IDENTITY, conceptType: "generic", mode: "training", maxTokens: 5120 },
    load: { maxItems: 32, maxFrames: 240, maxEdge: 1024, gifFrames: "first" } },
  { id: "refmodpreset_walk", name: "Walk", builtin: false, recipe: WALK,
    load: { maxItems: 12, maxFrames: 96, maxEdge: 768, gifFrames: "all" } },
];
const SAVED = [
  { id: "refmod_ada", name: "Ada", conceptType: "identity", mode: "encode", kind: "video", tokenCount: 8192,
    extraction: { latentShape: [24, 8, 64, 64], tokens: 8192 }, recipe: { ...IDENTITY, name: "Ada", shortEdge: 768 },
    installState: "installed", baseModel: "minimax_h3_ref", description: "portraits" },
  { id: "refmod_gone", name: "Gone", conceptType: "style", kind: "image", tokenCount: 256,
    installState: "missing", baseModel: "minimax_h3_ref" },
];

const apiCalls = vi.hoisted(() => []);
vi.mock("../../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      apiCalls.push({ path, options });
      if (path.endsWith("/ref-mods/preview")) return PREVIEW;
      // SW-6058: the panel lists the global library with the active project's.
      if (path === "/api/v1/ref-mods?projectId=project_1") return SAVED;
      if (path === "/api/v1/ref-mod-options") return OPTIONS;
      if (path === "/api/v1/ref-mod-presets" && !options.method) return PRESETS;
      if (path === "/api/v1/ref-mod-presets") return { id: "refmodpreset_new", builtin: false };
      return {};
    }),
  };
});

import { apiFetch } from "../../api.js";
import { AppContext } from "../../context/AppContext.js";
import { RefModPanel } from "./RefModPanel.jsx";

const image = (id) => ({
  id, type: "image", projectId: "project_1", displayName: id, status: "active",
  file: { path: `${id}.png`, mimeType: "image/png" },
});

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [image("img_a"), image("img_b")],
    characters: [],
    importAsset: vi.fn(),
    jobs: [],
    jobAction: vi.fn(),
    createRefModJob: vi.fn(async () => ({ id: "job_1", payload: { refModId: "refmod_new" } })),
    sendRefModToVideo: vi.fn(),
    sendRefModToImage: vi.fn(),
    setPreviewAsset: vi.fn(),
    trainingDatasets: [{ id: "ds_1", name: "Ada set" }],
    trainingDatasetsProjectId: "project_1",
    ...overrides,
  };
}

describe("Training Studio RefMod panel (SW-6056, SW-6057)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
    vi.useRealTimers();
  });

  async function render(context) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <RefModPanel />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  const button = (text) => [...container.querySelectorAll("button")].find((b) => b.textContent.trim() === text);
  const labelled = (text) =>
    [...container.querySelectorAll("label")].find((label) => label.textContent.trim().startsWith(text))?.querySelector("input, select");
  const status = () => container.querySelector('[aria-label="Expected token count"]');
  const lastPreviewBody = () =>
    JSON.parse(apiCalls.filter((call) => call.path.endsWith("/ref-mods/preview")).at(-1).options.body);

  async function pickImages(ids) {
    const field = [...container.querySelectorAll(".asset-picker-field")][0];
    await click(field.querySelector('button[aria-haspopup="dialog"]'));
    for (const id of ids) {
      const card = [...document.querySelectorAll(".asset-picker-card")].find((node) => node.textContent.includes(id));
      await click(card);
    }
    await click([...document.querySelectorAll(".asset-picker-footer button")].find((b) => b.textContent.trim() === "Use Selection"));
  }
  async function flushPreview() {
    await act(async () => {
      vi.advanceTimersByTime(400);
    });
    await act(async () => {});
  }

  it("says which installed model supplies the encoder, and what is downloaded when none does", async () => {
    const encoder = () => container.querySelector('[aria-label="RefMod encoder"]');
    const answer = (value) => apiFetch.mockImplementationOnce(async () => value);
    const context = baseContext({ setActiveView: vi.fn() });

    answer({ ...OPTIONS, encoder: encoderWire(["minimax_h3_image"]) });
    await render(context);
    expect(encoder().textContent).toContain("VAE installed by MiniMax-H3-Image");
    expect(button("Open Models")).toBeUndefined();

    // A finished creation may have downloaded the VAE: the encoder is read again.
    answer({ ...OPTIONS, encoder: encoderWire([]) });
    await render({ ...context, jobs: [{ id: "job_done", type: "ref_mod_create", status: "completed", result: {} }] });
    expect(encoder().textContent).toContain("needs the VAE from MiniMax-H3 References or MiniMax-H3-Image, and none is installed");
    expect(encoder().textContent).toContain("downloads it from MiniMax-H3 References (10");
    expect(encoder().textContent).toContain("To use MiniMax-H3-Image instead");
    await click(button("Open Models"));
    expect(context.setActiveView).toHaveBeenCalledWith("Models");
  });

  it("asks for the license of the installed model that supplies the encoder", async () => {
    apiFetch.mockImplementationOnce(async () => ({
      ...OPTIONS,
      encoder: encoderWire(["minimax_h3_image"], ["minimax_h3_image"]),
    }));
    const context = baseContext({ setActiveView: vi.fn() });
    await render(context);
    const encoder = container.querySelector('[aria-label="RefMod encoder"]');
    expect(encoder.textContent).toContain("MiniMax-H3-Image is installed");
    expect(encoder.textContent).toContain("license is not accepted yet");
    expect(encoder.textContent).not.toContain("No other model is needed");
    await click(button("Open Models"));
    expect(context.setActiveView).toHaveBeenCalledWith("Models");
  });

  it("does not ask for the license of a model that is not the encoder", async () => {
    apiFetch.mockImplementationOnce(async () => ({
      ...OPTIONS,
      encoder: encoderWire(["minimax_h3_ref", "minimax_h3_image"], ["minimax_h3_image"]),
    }));
    await render(baseContext());
    expect(container.querySelector('[aria-label="RefMod encoder"]').textContent).toContain(
      "VAE installed by MiniMax-H3 References",
    );
    expect(button("Open Models")).toBeUndefined();
  });

  it("queues ordered mixed inputs with the full recipe and shows the server's plan", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const context = baseContext();
    await render(context);
    expect(status().textContent).toContain("Add sources");
    expect(button("Create RefMod").disabled).toBe(true);

    await pickImages(["img_a", "img_b"]);
    await act(async () => setSelect(labelled("Training dataset"), "ds_1"));
    await click(button("Add dataset"));
    await act(async () => setInput(labelled("Project folder"), "assets/refs/"));
    await click(button("Add folder"));
    await flushPreview();
    expect(lastPreviewBody()).toEqual({
      inputs: [
        { kind: "asset", assetId: "img_a" },
        { kind: "asset", assetId: "img_b" },
        { kind: "dataset", datasetId: "ds_1" },
        { kind: "folder", path: "assets/refs" },
      ],
      load: { maxItems: 32, maxFrames: 240, maxEdge: 1024, gifFrames: "first" },
      recipe: IDENTITY,
    });
    // The plan: tokens (an upper bound while frame counts are estimated), exclusions, skips, decisions.
    expect(status().textContent).toContain("3,072 tokens (upper bound)");
    const planned = container.querySelector('[aria-label="Planned sources"]');
    expect(planned.textContent).toContain("broken.mp4 excluded — unreadable: no video stream");
    expect(planned.textContent).toContain("3 frames → center-crop 720×720 → 1024×1024; latent 2×64×64");
    expect(container.querySelector('[aria-label="Skipped folder entries"]').textContent).toContain(
      "assets/refs/notes.txt: not an image or video",
    );
    expect(container.textContent).toContain("Tags written: 1 img, 1 vid");
    expect(container.textContent).toContain("refineSteps 5 only applies to training mode");

    // A name is required; reorder so img_b leads, drop the dataset.
    expect(button("Create RefMod").disabled).toBe(true);
    await act(async () => setInput(labelled("Name"), "Ada"));
    await act(async () => setInput(labelled("Tags"), "face, studio"));
    await click(container.querySelector('button[aria-label="Move img_b earlier"]'));
    await click(container.querySelector('button[aria-label="Remove Dataset: Ada set"]'));
    await flushPreview();
    await click(button("Create RefMod"));
    expect(context.createRefModJob).toHaveBeenCalledWith({
      inputs: [
        { kind: "asset", assetId: "img_b" },
        { kind: "asset", assetId: "img_a" },
        { kind: "folder", path: "assets/refs" },
      ],
      load: { maxItems: 32, maxFrames: 240, maxEdge: 1024, gifFrames: "first" },
      recipe: { ...IDENTITY, name: "Ada", tags: ["face", "studio"] },
    });
    expect(container.textContent).toContain("refmod_new");

    // SW-6058: the RefMod can be saved to this project's library instead of the global one.
    await act(async () => setSelect(container.querySelector('select[aria-label="Save RefMod to"]'), "project"));
    await click(button("Create RefMod"));
    expect(context.createRefModJob).toHaveBeenLastCalledWith(expect.objectContaining({ scope: "project" }));
  });

  it("re-previews only plan changes and keeps Create disabled until the preview is fresh", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const context = baseContext();
    await render(context);
    await pickImages(["img_a"]);
    await flushPreview();
    const previews = () => apiCalls.filter((call) => call.path.endsWith("/ref-mods/preview")).length;
    expect(previews()).toBe(1);
    // Name, description and tags cannot change the plan: no new preview, Create enabled.
    await act(async () => setInput(labelled("Name"), "Ada"));
    await act(async () => setInput(labelled("Description"), "portraits"));
    await act(async () => setInput(labelled("Tags"), "face"));
    await flushPreview();
    expect(previews()).toBe(1);
    expect(button("Create RefMod").disabled).toBe(false);
    expect(container.textContent).toContain("Tags written: 1 img, 1 vid · face");
    // A plan change hides the stale plan and disables Create until the new preview lands.
    await act(async () => setInput(labelled("Short edge"), "768"));
    expect(status().textContent).toContain("Planning the RefMod");
    expect(container.querySelector('[aria-label="Planned sources"]')).toBeNull();
    expect(button("Create RefMod").disabled).toBe(true);
    await flushPreview();
    expect(previews()).toBe(2);
    expect(lastPreviewBody().recipe).toMatchObject({ name: "", description: "", tags: [], shortEdge: 768 });
    expect(button("Create RefMod").disabled).toBe(false);
  });

  it("masks dataset items with their subject masks and shows the unmasked sources", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const context = baseContext();
    await render(context);
    await act(async () => setSelect(labelled("Training dataset"), "ds_1"));
    await click(button("Add dataset"));
    await act(async () => setSelect(labelled("Mask"), "datasetSubjectMasks"));
    PREVIEW.maskWarnings = ["img_b is extracted unmasked: it is not a dataset item"];
    await flushPreview();
    expect(lastPreviewBody().mask).toEqual({ kind: "datasetSubjectMasks" });
    expect(container.textContent).toContain("img_b is extracted unmasked: it is not a dataset item");
    delete PREVIEW.maskWarnings;
  });

  it("exposes every extraction control, masks and load caps, with the concept's upstream description", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const context = baseContext();
    await render(context);
    await pickImages(["img_a", "img_b"]);
    expect(container.querySelector('[aria-label="Concept description"]').textContent).toBe(
      "Identity: a specific person/character — use mode=\"encode\" for this",
    );
    await act(async () => setSelect(labelled("Concept"), "clothing"));
    expect(container.querySelector('[aria-label="Concept description"]').textContent).toContain(
      "an outfit / garment, decoupled from who's wearing it",
    );
    // Encode controls: fixed canvas and fit.
    await act(async () => setSelect(labelled("Canvas"), "fixed"));
    await act(async () => setInput(labelled("Canvas width"), "1024"));
    await act(async () => setInput(labelled("Canvas height"), "576"));
    await act(async () => setSelect(labelled("Fit"), "stretch"));
    await act(async () => setInput(labelled("Repetition"), "2"));
    await act(async () => setSelect(labelled("Frame snap"), "clip17k5"));
    // Mask and load caps.
    await act(async () => setSelect(labelled("Mask"), "broadcast"));
    await act(async () => setInput(labelled("Max frames per video"), "48"));
    await act(async () => setSelect(labelled("GIFs"), "all"));
    await flushPreview();
    let body = lastPreviewBody();
    expect(body.recipe).toMatchObject({
      conceptType: "clothing", canvas: { kind: "fixed", width: 1024, height: 576 }, crop: "stretch",
      multiplier: 2, frameSnap: "clip17k5",
    });
    expect(body.load).toEqual({ maxItems: 32, maxFrames: 48, maxEdge: 1024, gifFrames: "all" });
    // A broadcast mask without an image is not sent.
    expect(body.mask).toBeUndefined();

    // Refined training mode: pool grid and refinement controls appear; the fixed canvas is dropped.
    await act(async () => setSelect(labelled("Method"), "refined"));
    expect(labelled("Canvas")).toBeUndefined();
    await act(async () => setInput(labelled("Pool height"), "8"));
    await act(async () => setInput(labelled("Refinement steps"), "250"));
    await act(async () => setInput(labelled("Refinement learning rate"), "0.05"));
    await act(async () => setInput(labelled("Background retention"), "0.4"));
    await act(async () => setInput(labelled("Near-duplicate threshold"), "0.1"));
    await flushPreview();
    body = lastPreviewBody();
    expect(body.recipe).toMatchObject({
      mode: "training", canvas: { kind: "firstSource" }, poolH: 8, refineSteps: 250, refineLr: 0.05,
      backgroundRetention: 0.4, dedupThreshold: 0.1,
    });

    // An out-of-range value is refused before the server is asked.
    await act(async () => setInput(labelled("Pool height"), "3"));
    expect(container.textContent).toContain("Pool height must be an even number");
    await act(async () => setInput(labelled("Name"), "Ada"));
    expect(button("Create RefMod").disabled).toBe(true);
    await click(button("Reset to identity preset"));
    expect(labelled("Short edge").value).toBe("1024");
    expect(labelled("Name").value).toBe("Ada");
    expect(labelled("Method").value).toBe("encode");
  });

  it("applies, saves, renames and deletes creation presets with every option", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    const context = baseContext();
    await render(context);
    await act(async () => setInput(labelled("Name"), "Walker"));
    await act(async () => setSelect(labelled("Creation preset"), "refmodpreset_walk"));
    expect(labelled("Method").value).toBe("refined");
    expect(labelled("Pool width").value).toBe("12");
    expect(labelled("Max frames per video").value).toBe("96");
    expect(labelled("GIFs").value).toBe("all");
    // An unnamed preset keeps the RefMod's name.
    expect(labelled("Name").value).toBe("Walker");
    expect(labelled("Preset name").value).toBe("Walk");

    await act(async () => setInput(labelled("Preset name"), "Walk 2"));
    // An edited load field is sent as a number (the API refuses a string).
    await act(async () => setInput(labelled("Max frames per video"), "64"));
    await click(button("Save as new preset"));
    const created = apiCalls.find((call) => call.path === "/api/v1/ref-mod-presets" && call.options.method === "POST");
    expect(JSON.parse(created.options.body)).toEqual({
      name: "Walk 2",
      recipe: { ...WALK, name: "Walker" },
      load: { maxItems: 12, maxFrames: 64, maxEdge: 768, gifFrames: "all" },
    });

    await act(async () => setSelect(labelled("Creation preset"), "refmodpreset_walk"));
    await act(async () => setInput(labelled("Preset name"), "Walk cycle"));
    await click(button("Rename preset"));
    const renamed = apiCalls.find((call) => call.options.method === "PATCH");
    expect(renamed.path).toBe("/api/v1/ref-mod-presets/refmodpreset_walk");
    expect(JSON.parse(renamed.options.body)).toEqual({ name: "Walk cycle" });

    await click(button("Delete preset"));
    const removed = apiCalls.find((call) => call.options.method === "DELETE");
    expect(removed.path).toBe("/api/v1/ref-mod-presets/refmodpreset_walk");

    // Built-ins are read-only.
    await act(async () => setSelect(labelled("Creation preset"), "builtin_pooled"));
    expect(button("Delete preset").disabled).toBe(true);
    expect(labelled("Method").value).toBe("pooled");
    confirm.mockRestore();
  });

  it("lists saved RefMods with their actual geometry, Reuse recipe, Use in Video Studio and Delete", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    const context = baseContext();
    await render(context);
    const catalog = container.querySelector('[aria-label="Saved RefMods"]');
    expect(catalog.textContent).toContain("Ada");
    expect(catalog.textContent).toContain("latent 8×64×64 · 8,192 tokens");
    expect(catalog.textContent).toContain("encode");
    expect(catalog.textContent).toContain("The saved file is missing.");

    const items = [...catalog.querySelectorAll(".refmod-catalog-item")];
    const action = (item, text) => [...item.querySelectorAll("button")].find((b) => b.textContent === text);
    expect(action(items[1], "Use in Video Studio").disabled).toBe(true);
    expect(action(items[1], "Reuse recipe").disabled).toBe(true);
    await click(action(items[0], "Use in Video Studio"));
    expect(context.sendRefModToVideo).toHaveBeenCalledWith(SAVED[0]);
    expect(action(items[1], "Use in Image Studio").disabled).toBe(true);
    await click(action(items[0], "Use in Image Studio"));
    expect(context.sendRefModToImage).toHaveBeenCalledWith(SAVED[0]);
    await click(action(items[0], "Reuse recipe"));
    expect(labelled("Short edge").value).toBe("768");

    await click(action(items[0], "Delete"));
    expect(confirm).toHaveBeenCalled();
    const removal = apiCalls.find((call) => call.options.method === "DELETE");
    expect(removal.path).toBe("/api/v1/ref-mods/refmod_ada");
    confirm.mockRestore();
  });

  it("checks the API's bounds, accepts any whole token budget and leaves an emptied field unset (SW-6062)", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    OPTIONS.bounds = { maxTokens: { min: 0, max: 6000 } };
    try {
      await render(baseContext());
      await pickImages(["img_a"]);
      await flushPreview();
      expect(labelled("Token budget").getAttribute("max")).toBe("6000");
      // 5000 is no multiple of 512, and the API takes it.
      await act(async () => setInput(labelled("Token budget"), "5000"));
      await flushPreview();
      expect(lastPreviewBody().recipe.maxTokens).toBe(5000);
      expect(container.textContent).not.toMatch(/Token budget must|threshold must|Max edge must/);
      // Above the served maximum: refused before any preview.
      const previews = apiCalls.filter((call) => call.path.endsWith("/ref-mods/preview")).length;
      await act(async () => setInput(labelled("Token budget"), "7000"));
      await flushPreview();
      expect(container.textContent).toContain("Token budget must be a whole number between 0 (no budget) and 6000.");
      expect(apiCalls.filter((call) => call.path.endsWith("/ref-mods/preview")).length).toBe(previews);
      // Emptied fields are unset: left out, so the server's defaults apply (never 0).
      await act(async () => setInput(labelled("Token budget"), ""));
      await act(async () => setInput(labelled("Near-duplicate threshold"), ""));
      await act(async () => setInput(labelled("Max edge"), ""));
      await flushPreview();
      const body = lastPreviewBody();
      expect(body.recipe).not.toHaveProperty("maxTokens");
      expect(body.recipe).not.toHaveProperty("dedupThreshold");
      expect(body.load).not.toHaveProperty("maxEdge");
      expect(container.textContent).not.toMatch(/Token budget must|threshold must|Max edge must/);
    } finally {
      delete OPTIONS.bounds;
    }
  });

  it("explains each recipe field and links each group to its guide section (SW-6062)", async () => {
    await render(baseContext());
    for (const label of ["Method", "Short edge (px)", "Token budget", "Frame snap", "Mask", "Creation preset", "GIFs"]) {
      const tip = container.querySelector(`button[aria-label="About ${label}"]`);
      expect(tip, `${label} has an InfoTip`).toBeTruthy();
    }
    const sections = [...container.querySelectorAll("[data-guide-section]")].map((node) => node.dataset.guideSection);
    expect(sections).toEqual(
      expect.arrayContaining([
        "sources-and-their-order",
        "subject-masks",
        "presets",
        "method-encode-pooled-or-refined",
        "choosing-a-method-extraction-tradeoffs",
        "loading-caps",
        "importing-and-exporting",
      ]),
    );
  });

  it("shows RefMod jobs with cancel for an active run and retry for a failed one", async () => {
    const running = {
      id: "job_run", type: "ref_mod_create", status: "running", projectId: "project_1",
      progress: 0.4, payload: { recipe: { name: "Ada" } }, result: {},
    };
    const failed = {
      id: "job_fail", type: "ref_mod_create", status: "failed", projectId: "project_1",
      progress: 1, attempts: 1, error: "RefMod support is not available in this build yet",
      payload: { recipe: { name: "Bo" } }, result: {},
    };
    const other = { id: "job_lora", type: "lora_train", status: "running", projectId: "project_1", payload: {} };
    const saved = {
      id: "job_ok", type: "ref_mod_create", status: "completed", projectId: "project_1", progress: 1,
      payload: { recipe: { name: "Saved" } }, result: { refModRegistered: true, refModId: "refmod_ok" },
    };
    const unregistered = {
      id: "job_unreg", type: "ref_mod_create", status: "completed", projectId: "project_1", progress: 1,
      payload: { recipe: { name: "Cy" } },
      result: { refModRegistered: false, refModRegistrationError: "RefMod artifact /x is missing" },
    };
    const context = baseContext({ jobs: [running, failed, other, saved, unregistered] });
    await render(context);
    const jobs = container.querySelector('[aria-label="RefMod jobs"]');
    expect(jobs.textContent).toContain("Create RefMod — Ada");
    expect(jobs.textContent).toContain("Create RefMod — Bo");
    expect(jobs.textContent).not.toContain("job_lora");
    // A registered completion lives in the catalog, not the job list; an unregistered one is shown.
    expect(jobs.textContent).not.toContain("Create RefMod — Saved");
    expect(jobs.textContent).toContain("Create RefMod — Cy");
    expect(jobs.querySelector('[role="alert"]').textContent).toContain("RefMod artifact /x is missing");

    await click([...jobs.querySelectorAll("button")].find((b) => b.textContent === "Cancel"));
    expect(context.jobAction).toHaveBeenCalledWith(running, "cancel");
    await click([...jobs.querySelectorAll("button")].find((b) => b.textContent === "Retry"));
    expect(context.jobAction).toHaveBeenCalledWith(failed, "retry", { body: {} });
  });
});
