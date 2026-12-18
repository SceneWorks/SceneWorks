// Every allow-listed knob a replayed recipe carries reaches a real Image Studio control
// (sc-15951, epic 15945).
//
// WHY THIS FILE EXISTS. The first cut of the dropped-workflow panel displayed ten knobs —
// `enhancePrompt`, `usePid`, `pidTarget`, `strength`, `textStyleGain`, `faceRestore`,
// `controlMode`, `controlScale`, `poses`, `phases` — as ordinary "Settings" rows beside
// "Steps — 28", while the injection effect named none of them. The user was told a recipe replayed
// faithfully when it had not, which is the exact failure epic 15945 exists to prevent.
//
// So every assertion here reads the RENDERED CONTROL, not the recipe and not the adapter. A test
// that asserted `rawAdapterSettings` would have passed against the broken build: the values were
// always in the recipe: nothing read them.
import React, { act } from "react";
import { readFileSync } from "node:fs";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { mountRoot, settleLazyImports, unmountRoot } from "../testUtils/dom.js";

vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return { ...actual, apiFetch: vi.fn(async () => ({})) };
});

import { AppContext } from "../context/AppContext.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { openPromptTool, openSettingsTab, promptToolButton } from "./imageStudio/studioTestUtils.js";
import { readLastTier } from "../lastTierStore.js";
import { recipeFromWorkflowShare } from "../workflowShare.js";

// One model that advertises every lane the knobs belong to, so a single mount can observe all of
// them: img2img, Krea's text-style gain, strict control (pose/canny/depth), FLUX-style prompt
// enhancement, a PiD backbone, and the acceleration LoRA compat that gates multi-phase denoise.
const EVERY_LANE = {
  id: "krea_2_raw",
  name: "Krea 2 Raw",
  type: "image",
  family: "krea2",
  capabilities: ["text_to_image"],
  installState: "installed",
  defaults: { resolution: "1024x1024" },
  limits: {
    resolutions: ["1024x1024", "1536x1024"],
    samplers: ["default", "euler"],
    schedulers: ["default", "shift"],
  },
  loraCompatibility: { types: ["acceleration"] },
  ui: {
    img2img: true,
    textStyleGain: { default: 1.0, min: 0.25, max: 1.75, step: 0.05, label: "Text style" },
    controlModes: ["pose", "canny", "depth"],
    controlScale: { default: 0.7, min: 0, max: 2, step: 0.05 },
    promptEnhance: true,
    pid: { checkpointId: "pid_qwenimage" },
  },
};

// A SECOND installed model, so a recipe can move the studio off whatever it mounted on — which is
// what arms the model-change reset the control knobs have to survive.
const OTHER_MODEL = {
  ...EVERY_LANE,
  id: "z_image_turbo",
  name: "Z Image Turbo",
  family: "z-image",
  loraCompatibility: {},
  ui: {
    ...EVERY_LANE.ui,
    controlScale: { default: 0.25, min: 0, max: 2, step: 0.05 },
    textStyleGain: { default: 1.0, min: 0.25, max: 1.75, step: 0.05, label: "Text style" },
  },
};

const FLUX2_DEV = {
  id: "flux2_dev",
  name: "FLUX.2 Dev",
  type: "image",
  family: "flux2-dev",
  capabilities: ["text_to_image", "edit_image", "character_image"],
  installState: "installed",
  defaults: { resolution: "1024x1024" },
  limits: { resolutions: ["1024x1024"] },
  ui: { promptEnhance: true },
};

const FLUX3 = {
  id: "flux3_klein", name: "FLUX 3 Klein", type: "image", family: "flux3",
  capabilities: ["text_to_image", "edit_image", "character_image"], installState: "installed",
  defaults: { resolution: "1024x1024" },
  limits: { resolutions: ["1024x1024", "1536x1024"], minDimension: 64,
    maxDimension: 4096, requiresDimensionsMultipleOf: 16 },
  ui: { multiReference: true, hideReferenceStrength: true },
};
const REAL_FLUX3_MODELS = JSON5.parse(readFileSync("../../config/manifests/builtin.models.jsonc", "utf8"))
  .models.filter(({ id }) => ["flux3_klein", "flux3_klein_base"].includes(id))
  .map((model) => ({ ...model, installState: "installed" }));
const FLUX3_REFERENCE = {
  id: "flux3-reference", type: "image", projectId: "project_1", displayName: "83 by 67 reference",
  width: 83, height: 67, status: {}, file: { path: "assets/images/reference.png", mimeType: "image/png" },
};

function flux3Recipe(width, height) {
  return {
    mode: "edit_image", model: FLUX3.id, prompt: "a lighthouse in heavy fog", loras: [],
    normalizedSettings: { width: 80, height: 64, count: 1 },
    rawAdapterSettings: {
      referenceAssetIds: [FLUX3_REFERENCE.id],
      flux3ReferenceEditing: { output: { requestedWidth: width, requestedHeight: height,
        canvas: { width: 83, height: 67 }, actualSize: { width: 80, height: 64 } } },
    },
  };
}

const PID_CHECKPOINT = { id: "pid_qwenimage", name: "PiD decoder", installState: "installed" };

const ACCEL_LORA = {
  id: "krea2_turbo_accel",
  name: "Krea 2 Turbo accelerator",
  family: "krea2",
  scope: "global",
  installState: "installed",
  role: "accelerator",
  type: "acceleration",
};
const STYLE_LORA = {
  id: "lora_grain",
  name: "Film grain",
  family: "krea2",
  scope: "global",
  installState: "installed",
};

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    createImageJob: vi.fn(),
    createPreset: vi.fn(),
    refinePrompt: vi.fn(),
    deleteAsset: vi.fn(),
    purgeAsset: vi.fn(),
    gpuOptions: [],
    imageModels: [EVERY_LANE, OTHER_MODEL, FLUX2_DEV, FLUX3],
    models: [EVERY_LANE, OTHER_MODEL, FLUX2_DEV, FLUX3, PID_CHECKPOINT],
    importAsset: vi.fn(),
    latestImageAssets: [],
    recentImageAssets: [],
    studioLaunch: null,
    imageLocalJobs: [],
    loras: [ACCEL_LORA, STYLE_LORA],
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

// The settings tabs render only the open panel, and the open tab is part of the persisted studio
// snapshot. A pre-tab-strip snapshot with `advancedOpen: true` reopens as the Sampling tab, so the
// snapshot is how the test opens it (and exercises that migration) without simulating clicks that
// are not what is under test. Controls in another tab open it explicitly.
function seedOpenDisclosures(extra = {}) {
  window.localStorage.setItem(
    "sceneworks-studio-image-project_1",
    JSON.stringify({ advancedOpen: true, ...extra }),
  );
}

function launch(recipe, overrides = {}) {
  return {
    id: `launch_${Math.random().toString(16).slice(2)}`,
    view: "Image",
    recipe,
    replaySeed: null,
    ...overrides,
  };
}

// The knobs under test, as one recipe. Values are deliberately non-default so a control still on
// its model default cannot pass by accident.
function everyKnobRecipe(overrides = {}) {
  return {
    mode: "text_to_image",
    model: EVERY_LANE.id,
    prompt: "a lighthouse in heavy fog",
    negativePrompt: "",
    loras: [],
    normalizedSettings: { width: 1024, height: 1024, count: 1 },
    rawAdapterSettings: {
      steps: 28,
      guidanceScale: 4.5,
      enhancePrompt: true,
      usePid: true,
      pidTarget: "2k",
      strength: 0.35,
      textStyleGain: 1.45,
      faceRestore: true,
      controlMode: "depth",
      controlScale: 0.85,
      ...overrides,
    },
  };
}

describe("a replayed recipe reaches every allow-listed control", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    seedOpenDisclosures();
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
    // A FLUX.3 layout recipe mounts the lazy layout editor: wait for its tracked import, not a
    // fixed flush that a cold chunk load outlasts on a loaded machine.
    await settleLazyImports();
  }

  const checkbox = (labelText) =>
    [...document.body.querySelectorAll("label")]
      .find((node) => node.textContent.includes(labelText))
      ?.querySelector('input[type="checkbox"]');
  const control = (labelText, selector = "input, select") =>
    [...document.body.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith(labelText))
      ?.querySelector(selector);
  const buttonByText = (text) =>
    [...document.body.querySelectorAll("button")].find((node) =>
      node.textContent.includes(text),
    );
  const click = async (node) =>
    act(async () => node.dispatchEvent(new MouseEvent("click", { bubbles: true })));
  // The strict-control panel is the Structure prompt tool's assist panel (closed by default), so the
  // tool has to be opened before its controls are in the DOM at all.
  // The panel loads on first open (ImageStudio's lazy ControlPanel); wait out its loading line.
  const openStructureControl = async () => {
    await openPromptTool("Structure");
    await vi.waitFor(() => expect(document.body.textContent).not.toContain("Loading Structure…"));
  };
  const structureToolOpen = () => promptToolButton("Structure")?.getAttribute("aria-pressed");
  const activeControlModeLabel = () =>
    document.body.querySelector(".control-mode-tab.active")?.textContent.trim();
  const modelSelect = () =>
    [...document.body.querySelectorAll("select")].find((node) =>
      [...node.options].some((option) => option.value === EVERY_LANE.id),
    );
  const phaseTitles = () =>
    [...document.body.querySelectorAll(".multiphase-phase-title")].map((node) =>
      node.textContent.trim(),
    );
  const multiPhaseToggle = () =>
    document.body.querySelector(".multiphase-section input[type='checkbox']") ??
    [...document.body.querySelectorAll("label")]
      .find((node) => node.textContent.includes("Multi-phase"))
      ?.querySelector('input[type="checkbox"]');
  // The studio writes its live state through to this snapshot, which is where the phase list can
  // be read in the editor's own id-keyed shape — the remapped structure, not a rendering of it.
  const persistedStudioSettings = () =>
    JSON.parse(window.localStorage.getItem("sceneworks-studio-image-project_1") ?? "{}");

  const editControl = async (node, value) => act(async () => {
    if (node.tagName === "INPUT") {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(node, value);
      node.dispatchEvent(new Event("input", { bubbles: true }));
    } else {
      node.value = value;
      node.dispatchEvent(new Event("change", { bubbles: true }));
    }
  });

  it.each(REAL_FLUX3_MODELS)("fresh real catalog $id exposes its ten-reference picker and submits all selections", async (model) => {
    expect(model.ui.multiReference).toBe(true);
    expect(model.limits.maxReferenceAssets).toBe(10);
    const assets = Array.from({ length: 10 }, (_, i) => ({ ...FLUX3_REFERENCE, id: `fresh-${i}`, displayName: `Fresh ${i}` }));
    seedOpenDisclosures({ model: model.id, mode: "edit_image", prompt: "combine these references" });
    const createImageJob = vi.fn(async () => ({ id: "fresh-ten" }));
    await render(baseContext({ assets, imageModels: [model], models: [model], createImageJob }));
    await click(buttonByText("Select images"));
    const choices = [...document.body.querySelectorAll('.asset-picker-grid [role="option"]')];
    expect(choices).toHaveLength(10);
    for (const choice of choices) await click(choice);
    await click(buttonByText("Use Selection"));
    await vi.waitFor(async () => {
      await act(async () => {});
      expect(buttonByText("Generate").disabled).toBe(false);
    });
    await click(buttonByText("Generate"));
    expect(createImageJob).toHaveBeenCalledTimes(1);
    expect(createImageJob.mock.calls[0][0].referenceAssetIds).toEqual(assets.map(({ id }) => id));
    expect(persistedStudioSettings().flux3ReferenceSlots).toHaveLength(10);
    expect(new Set(persistedStudioSettings().flux3ReferenceSlots.map(({ id }) => id)).size).toBe(10);
  });

  it.each(REAL_FLUX3_MODELS.flatMap((model) => ["edit_image", "character_image", "text_to_image"].flatMap((mode) =>
    [2, 10].flatMap((count) => ["flux3ReferenceEditing", "flux3Layout"].map((factKey) => ({ model, mode, count, factKey }))))))(
    "real catalog $model.id replays $mode / $count references from $factKey without dropping duplicate bindings", async ({ model, mode, count, factKey }) => {
      const ids = Array(count).fill(FLUX3_REFERENCE.id);
      const slots = ids.map((_, i) => `instance-${i}`);
      const layout = { version: 1, boxes: [{ id: "last-instance", desc: "remove last occurrence",
        from: `ref_image_${count - 1}`, reference_id: slots.at(-1), src_bbox: [0, 0.123456789012345, 1, 1], tgt_bbox: null }] };
      const recipe = flux3Recipe(null, 768);
      recipe.model = model.id;
      recipe.mode = mode;
      recipe.normalizedSettings.characterId = "saved-character";
      delete recipe.rawAdapterSettings.referenceAssetIds;
      recipe.rawAdapterSettings.enhancePrompt = true;
      const references = ids.map((assetId, ordinal) => ({ ordinal, assetId, orientedSize: [83, 67] }));
      if (factKey === "flux3Layout") {
        delete recipe.rawAdapterSettings.flux3ReferenceEditing;
        recipe.rawAdapterSettings.flux3Layout = { references, referenceInstanceIds: slots, authoring: layout };
        recipe.rawAdapterSettings.flux3ReferenceEditing = { output: { requestedWidth: null, requestedHeight: 768 } };
      } else {
        recipe.rawAdapterSettings.flux3ReferenceEditing.references = references;
        recipe.rawAdapterSettings.flux3_reference_ids = slots;
        recipe.rawAdapterSettings.flux3_layout = layout;
      }
      const createImageJob = vi.fn(async () => ({ id: "all-mode-replay" }));
      const character = { id: "saved-character", name: "Saved character", looks: [], approvedReferences: [{ assetId: FLUX3_REFERENCE.id, asset: FLUX3_REFERENCE }] };
      await render(baseContext({ assets: [FLUX3_REFERENCE], characters: [character], imageModels: [model], models: [model], createImageJob, studioLaunch: launch(recipe) }));
      await click(document.querySelector('[aria-label="Select last-instance"]'));
      expect(document.querySelector('[aria-label="Source reference"]').value).toBe(slots.at(-1));
      expect(buttonByText("Generate").disabled).toBe(false);
      await click(buttonByText("Generate"));
      const payload = createImageJob.mock.calls[0][0];
      expect(payload.mode).toBe(mode === "text_to_image" ? "edit_image" : mode);
      if (mode === "character_image") expect(payload.characterId).toBe("saved-character");
      expect(payload.referenceAssetIds).toEqual(ids);
      expect(payload.advanced.flux3_reference_ids).toEqual(slots);
      expect(payload.advanced.flux3_layout).toEqual(layout);
      expect(payload.advanced.enhancePrompt).toBe(true);
      expect(payload).not.toHaveProperty("width");
      expect(payload.height).toBe(768);
      expect(payload.advanced).not.toHaveProperty("flux3ReferenceEditing");
    },
  );

  it.each(REAL_FLUX3_MODELS)("real $id character references retain explicit ordered ownership through 2 to 1 to 0, Use c and character switch", async (model) => {
    const [a, b, c] = ["a", "b", "c"].map((id) => ({ ...FLUX3_REFERENCE, id: `distinct-${id}`, displayName: `Distinct ${id}` }));
    const first = { id: "ordered-character", name: "Ordered character", looks: [], approvedReferences: [a, b, c].map((asset) => ({ assetId: asset.id, asset })) };
    const second = { id: "new-character", name: "New character", looks: [], approvedReferences: [{ assetId: c.id, asset: c }] };
    const box = { id: "old-source", desc: "remove old source", from: "ref_image_0", src_bbox: [0, 0, 1, 1], tgt_bbox: null };
    const recipe = flux3Recipe(null, null);
    recipe.model = model.id;
    recipe.mode = "character_image";
    recipe.normalizedSettings.characterId = first.id;
    delete recipe.rawAdapterSettings.referenceAssetIds;
    recipe.rawAdapterSettings.flux3_reference_ids = ["instance-a", "instance-b"];
    recipe.rawAdapterSettings.flux3_layout = { version: 1, boxes: [box] };
    recipe.rawAdapterSettings.flux3ReferenceEditing.references = [a, b].map((asset, ordinal) => ({ ordinal, assetId: asset.id, orientedSize: [83, 67] }));
    const createImageJob = vi.fn(async () => ({ id: "ordered-transition" }));
    const context = baseContext({ assets: [a, b, c], characters: [first, second], imageModels: [model], models: [model], createImageJob });
    await render({ ...context, studioLaunch: launch(recipe) });
    await click(document.querySelector('[aria-label="Select old-source"]'));
    expect(container.querySelectorAll(".ordered-reference")).toHaveLength(2);
    await click(document.querySelector('[aria-label="Remove Image 1"]'));
    expect(container.querySelectorAll(".ordered-reference")).toHaveLength(1);
    expect(persistedStudioSettings().referenceAssetIds).toEqual([b.id]);
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("");
    await click(buttonByText("Generate"));
    const remaining = createImageJob.mock.calls.at(-1)[0];
    expect(remaining.referenceAssetIds).toEqual([b.id]);
    expect(remaining.referenceAssetId).toBeNull();
    expect(remaining.advanced.flux3_reference_ids).toEqual(["instance-b"]);
    expect(remaining.advanced.flux3_layout.boxes[0]).toEqual({ ...box, reference_id: "instance-a" });
    await click(document.querySelector('[aria-label="Remove Image 1"]'));
    expect(container.querySelector(".ordered-references")).not.toBeNull();
    expect(container.querySelectorAll(".ordered-reference")).toHaveLength(0);
    expect(persistedStudioSettings().referenceAssetIds).toEqual([]);
    expect(persistedStudioSettings().orderedCharacterReferences).toBe(true);
    expect(buttonByText("Generate").disabled).toBe(true);
    const beforeEmptySubmit = createImageJob.mock.calls.length;
    await act(async () => container.querySelector("form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
    expect(createImageJob).toHaveBeenCalledTimes(beforeEmptySubmit);
    expect(container.textContent).toContain("Select at least one reference image for this character request.");
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render(context);
    expect(persistedStudioSettings().referenceAssetIds).toEqual([]);
    expect(buttonByText("Generate").disabled).toBe(true);
    await click(document.querySelector('[aria-label="Use Distinct c as reference"]'));
    expect(container.querySelectorAll(".ordered-reference")).toHaveLength(1);
    await click(buttonByText("Generate"));
    const chosen = createImageJob.mock.calls.at(-1)[0];
    expect(chosen.characterId).toBe(first.id);
    expect(chosen.referenceAssetIds).toEqual([c.id]);
    expect(chosen.referenceAssetId).toBeNull();
    const cInstance = chosen.advanced.flux3_reference_ids[0];
    expect(cInstance).not.toBe("instance-a");
    expect(chosen.advanced.flux3_layout.boxes[0].reference_id).toBe("instance-a");
    await editControl([...document.querySelectorAll("select")].find((node) => [...node.options].some(({ value }) => value === second.id)), second.id);
    await click(buttonByText("Generate"));
    const changed = createImageJob.mock.calls.at(-1)[0];
    expect(changed.characterId).toBe(second.id);
    expect(changed.referenceAssetIds ?? [changed.referenceAssetId]).toEqual([c.id]);
    expect(changed.advanced.flux3_reference_ids[0]).not.toBe(cInstance);
    expect(changed.advanced.flux3_layout.boxes[0].reference_id).toBe("instance-a");
  });

  it.each(["explicit", "current"])("replaces stale ordered Ideogram references on a Library edit launch using the %s model", async (selection) => {
    const dev = { ...JSON5.parse(readFileSync("../../config/manifests/builtin.models.jsonc", "utf8")).models
      .find(({ id }) => id === "ideogram_4_6_dev"), installState: "installed" };
    const [old, source] = ["old-asset", "library-selection"].map((id) => ({ ...FLUX3_REFERENCE, id, displayName: id }));
    seedOpenDisclosures({ model: selection === "explicit" ? OTHER_MODEL.id : dev.id,
      mode: selection === "explicit" ? "text_to_image" : "edit_image", prompt: "move the vase",
      referenceAssetIds: [old.id, old.id] });
    const createImageJob = vi.fn(async () => ({ id: "edit-from-library" }));
    const studioLaunch = { id: `library-edit-${selection}`, view: "Image", mode: "edit_image", assetId: source.id,
      ...(selection === "explicit" ? { model: dev.id } : {}) };
    await render(baseContext({ assets: [old, source], selectedAsset: source, studioLaunch,
      imageModels: [OTHER_MODEL, dev], models: [OTHER_MODEL, dev], createImageJob }));
    expect(persistedStudioSettings().referenceAssetIds).toEqual([source.id]);
    const generate = buttonByText("Generate");
    await click(generate);
    expect(createImageJob.mock.calls[0][0]).toMatchObject({ model: dev.id, referenceAssetIds: [source.id] });

    await editControl([...container.querySelectorAll("select")].find((select) => [...select.options].some((option) => option.value === "structured")), "structured");
    expect(container.querySelector('[role="alert"]')?.textContent).toContain("Enter a JSON caption object");
    expect(generate.disabled).toBe(true);
    await act(async () => container.querySelector("form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
    expect(createImageJob).toHaveBeenCalledTimes(1);
  });

  it.each(REAL_FLUX3_MODELS.flatMap((model) => ["legacy recipe", "ordinary launch"].flatMap((kind) =>
    ["empty", "stale", "other-model stale"].map((prior) => ({ model, kind, prior })))))(
    "real $model.id migrates $kind source-only input over $prior ordered state", async ({ model, kind, prior }) => {
      const [a, b, c] = ["old-a", "old-b", "new-c"].map((id) => ({ ...FLUX3_REFERENCE, id, displayName: id }));
      seedOpenDisclosures({ model: prior === "other-model stale" ? OTHER_MODEL.id : model.id,
        mode: prior === "other-model stale" ? "text_to_image" : "edit_image", prompt: "new source only",
        referenceAssetIds: prior === "empty" ? [] : [a.id, b.id],
        flux3ReferenceSlots: prior === "empty" ? [] : [{ assetId: a.id, id: "stale-a" }, { assetId: b.id, id: "stale-b" }],
        flux3Layout: { version: 1, boxes: [{ id: "stale-box", desc: "old binding", from: "ref_image_0", src_bbox: [0, 0, 1, 1], tgt_bbox: null }] } });
      const createImageJob = vi.fn(async () => ({ id: "source-migration" }));
      const studioLaunch = kind === "legacy recipe"
        ? launch({ mode: "edit_image", model: model.id, prompt: "new source only", normalizedSettings: { sourceAssetId: c.id, width: 80, height: 64 }, rawAdapterSettings: {} })
        : { id: `ordinary-source-${model.id}-${prior}`, view: "Image", mode: "edit_image", model: model.id, assetId: c.id };
      await render(baseContext({ assets: [a, b, c], selectedAsset: kind === "ordinary launch" ? c : null,
        imageModels: [OTHER_MODEL, model], models: [OTHER_MODEL, model], createImageJob, studioLaunch }));
      expect(buttonByText("Generate").disabled).toBe(false);
      expect(persistedStudioSettings().referenceAssetIds).toEqual([c.id]);
      expect(persistedStudioSettings().flux3ReferenceSlots).toHaveLength(1);
      expect(persistedStudioSettings().flux3ReferenceSlots[0].id).not.toMatch(/^stale-/);
      expect(persistedStudioSettings().flux3Layout.boxes).toEqual([]);
      await click(buttonByText("Generate"));
      expect(createImageJob).toHaveBeenCalledTimes(1);
      expect(createImageJob.mock.calls[0][0].mode).toBe("edit_image");
      expect(createImageJob.mock.calls[0][0].referenceAssetIds).toEqual([c.id]);
    },
  );

  describe("asset-edit launch naming a FLUX.3 model the catalog has not delivered yet", () => {
    const source = { ...FLUX3_REFERENCE, id: "new-c", displayName: "new-c" };
    let studioLaunch;
    beforeEach(() => {
      // Each independent launch has its own ID, as it does in the App. Renders within a test
      // retain that ID to exercise deferred binding of the same intent.
      studioLaunch = { id: crypto.randomUUID(), view: "Image", mode: "edit_image", model: FLUX3.id, assetId: source.id };
    });
    const contextFor = (models) => baseContext({ assets: [source], selectedAsset: source, studioLaunch,
      imageModels: models, models, createImageJob: vi.fn(async () => ({ id: "late-source-job" })) });

    it("binds the source as the ordered reference once the model resolves to FLUX.3", async () => {
      await render(contextFor([OTHER_MODEL]));
      await render(contextFor([OTHER_MODEL, FLUX3]));
      expect(persistedStudioSettings().referenceAssetIds).toEqual([source.id]);
      expect(persistedStudioSettings().flux3ReferenceSlots).toHaveLength(1);
    });

    // Two edit-capable fallbacks, so a user can pick a model while the target is still missing.
    const FALLBACK_A = FLUX2_DEV;
    const FALLBACK_B = { ...FLUX2_DEV, id: "flux2_alt", name: "FLUX.2 Alt" };
    const pickerWith = (id) => [...document.body.querySelectorAll("select")]
      .find((node) => [...node.options].some((option) => option.value === id));
    const loaded = [FALLBACK_A, FALLBACK_B];

    it("re-selects the launch target after the automatic fallback model was shown", async () => {
      await render(contextFor(loaded));
      expect(persistedStudioSettings().model).toBe(FALLBACK_A.id);
      await render(contextFor([...loaded, FLUX3]));
      expect(persistedStudioSettings().model).toBe(FLUX3.id);
      expect(persistedStudioSettings().referenceAssetIds).toEqual([source.id]);
    });

    it("keeps a model the user picked while the catalog loads and binds nothing", async () => {
      await render(contextFor(loaded));
      await openSettingsTab("Model");
      await editControl(pickerWith(FALLBACK_B.id), FALLBACK_B.id);
      expect(persistedStudioSettings().model).toBe(FALLBACK_B.id);
      await render(contextFor([...loaded, FLUX3]));
      expect(persistedStudioSettings().model).toBe(FALLBACK_B.id);
      expect(persistedStudioSettings().flux3ReferenceSlots ?? []).toHaveLength(0);
    });

    it("keeps a mode the user picked while the catalog loads and binds nothing", async () => {
      await render(contextFor(loaded));
      await click(buttonByText("Text"));
      expect(persistedStudioSettings().mode).toBe("text_to_image");
      await render(contextFor([...loaded, FLUX3]));
      expect(persistedStudioSettings().mode).toBe("text_to_image");
      expect(persistedStudioSettings().model).not.toBe(FLUX3.id);
      expect(persistedStudioSettings().flux3ReferenceSlots ?? []).toHaveLength(0);
    });

    it("keeps a source the user picked while the catalog loads and binds nothing", async () => {
      const other = { ...FLUX3_REFERENCE, id: "user-picked", displayName: "user-picked" };
      const withAssets = (models) => ({ ...contextFor(models), assets: [source, other] });
      await render(withAssets(loaded));
      // Drive the real source picker: Change -> pick the other asset -> Use Selection.
      await click(buttonByText("Change"));
      const tile = [...document.body.querySelectorAll("*")]
        .filter((node) => node.children.length < 2 && node.textContent.trim() === other.displayName).at(0);
      await click(tile);
      await click(buttonByText("Use Selection"));
      await render(withAssets([...loaded, FLUX3]));
      expect(persistedStudioSettings().model).not.toBe(FLUX3.id);
      expect(persistedStudioSettings().flux3ReferenceSlots ?? []).toHaveLength(0);
      expect(persistedStudioSettings().referenceAssetIds ?? []).not.toContain(source.id);
      console.log("DIALOG", document.body.innerText?.slice(0, 600), [...document.body.querySelectorAll("button")].map((b) => b.textContent.trim()).join("|"));
    });

    it("binds nothing when the model resolves to a non-FLUX.3 family", async () => {
      await render(contextFor([OTHER_MODEL]));
      await render(contextFor([OTHER_MODEL, { ...FLUX3, family: "flux2", ui: {} }]));
      expect(persistedStudioSettings().flux3ReferenceSlots ?? []).toHaveLength(0);
    });
  });

  it.each([[null, null], [null, 768], [16, 48]])("persists scoped recipe axes %s / %s across a real studio unmount and hydration", async (width, height) => {
    const model = REAL_FLUX3_MODELS[0];
    const createImageJob = vi.fn(async () => ({ id: "hydrated-intent" }));
    const other = REAL_FLUX3_MODELS[1];
    const context = baseContext({ assets: [FLUX3_REFERENCE], imageModels: [model, other], models: [model, other], createImageJob });
    await render({ ...context, studioLaunch: launch(flux3Recipe(width, height)) });
    expect(persistedStudioSettings().referenceDimensionIntent).toEqual({ width, height, model: model.id, mode: "edit_image" });
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render(context);
    expect(buttonByText("Generate").disabled).toBe(false);
    await click(buttonByText("Generate"));
    const payload = createImageJob.mock.calls[0][0];
    if (width == null) expect(payload).not.toHaveProperty("width"); else expect(payload.width).toBe(width);
    if (height == null) expect(payload).not.toHaveProperty("height"); else expect(payload.height).toBe(height);
    expect(payload.referenceAssetIds).toEqual([FLUX3_REFERENCE.id]);
    await click([...document.querySelectorAll("button")].find((node) => node.textContent.trim() === "Text"));
    expect(persistedStudioSettings().referenceDimensionIntent).toBeNull();
    await click([...document.querySelectorAll("button")].find((node) => node.textContent.trim() === "Edit"));
    expect(persistedStudioSettings().referenceDimensionIntent).toBeNull();
    await render({ ...context, studioLaunch: launch(flux3Recipe(width, height)) });
    expect(persistedStudioSettings().referenceDimensionIntent).not.toBeNull();
    await openSettingsTab("Model");
    await editControl([...document.querySelectorAll("select")].find((node) => [...node.options].some(({ value }) => value === other.id)), other.id);
    expect(persistedStudioSettings().referenceDimensionIntent).toBeNull();
  });

  it.each(["flux3ReferenceEditing", "flux3Layout"])("restores actual worker-shaped ordered references from %s without a raw referenceAssetIds field", async (factKey) => {
    const other = { ...FLUX3_REFERENCE, id: "other-reference", displayName: "Other reference" };
    const orderedAssets = [FLUX3_REFERENCE.id, other.id, FLUX3_REFERENCE.id];
    const instanceIds = ["first-instance", "middle-instance", "last-instance"];
    const layout = { version: 1, boxes: [{ id: "worker-row", desc: "remove second occurrence", from: "ref_image_2",
      reference_id: "last-instance", src_bbox: [0, -0.123456789012345, 1, 1], tgt_bbox: null }] };
    const recipe = flux3Recipe(null, null);
    delete recipe.rawAdapterSettings.referenceAssetIds;
    recipe.rawAdapterSettings.flux3_layout = layout;
    const references = orderedAssets.map((assetId, ordinal) => ({ ordinal, assetId, orientedSize: [83, 67], contentSha256: "a".repeat(64) }));
    if (factKey === "flux3ReferenceEditing") {
      recipe.rawAdapterSettings.flux3ReferenceEditing.references = references;
      recipe.rawAdapterSettings.flux3_reference_ids = instanceIds;
    } else {
      delete recipe.rawAdapterSettings.flux3ReferenceEditing;
      recipe.rawAdapterSettings.flux3Layout = { references, referenceInstanceIds: instanceIds, authoring: layout };
    }
    expect(recipe.rawAdapterSettings).not.toHaveProperty("referenceAssetIds");
    seedOpenDisclosures({ model: FLUX3.id, mode: "edit_image", referenceAssetIds: ["stale-picker-asset"],
      flux3ReferenceSlots: [{ assetId: "stale-picker-asset", id: "stale-instance" }] });
    const createImageJob = vi.fn(async () => ({ id: "worker-replay" }));
    await render(baseContext({ assets: [FLUX3_REFERENCE, other], createImageJob, studioLaunch: launch(recipe) }));
    await click(document.querySelector('[aria-label="Select worker-row"]'));
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("last-instance");
    expect(persistedStudioSettings().referenceAssetIds).toEqual(orderedAssets);
    expect(persistedStudioSettings().flux3Layout).toEqual(layout);
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls[0][0].referenceAssetIds).toEqual(orderedAssets);
    expect(createImageJob.mock.calls[0][0].advanced.flux3_reference_ids).toEqual(instanceIds);
    expect(createImageJob.mock.calls[0][0].advanced.flux3_layout).toEqual(layout);
    expect(recipe.rawAdapterSettings).not.toHaveProperty("referenceAssetIds");
  });

  it.each(["approved selection", "character switch", "approved fallback"])("binds an ordinal-only source to its OLD attachment before %s", async (change) => {
    const other = { ...FLUX3_REFERENCE, id: "replacement-reference", displayName: "Replacement reference" };
    const first = { id: "first-character", name: "First character", looks: [], approvedReferences: [
      { assetId: FLUX3_REFERENCE.id, asset: FLUX3_REFERENCE }, { assetId: other.id, asset: other },
    ] };
    const second = { id: "second-character", name: "Second character", looks: [], approvedReferences: [{ assetId: other.id, asset: other }] };
    const box = { id: "ordinal-source", desc: "remove vase", from: "ref_image_0", src_bbox: [0, 0.123456789012345, 1, 1], tgt_bbox: null };
    const recipe = flux3Recipe(null, null);
    recipe.mode = "character_image";
    recipe.normalizedSettings.characterId = first.id;
    delete recipe.rawAdapterSettings.referenceAssetIds;
    recipe.rawAdapterSettings.flux3_layout = { version: 1, boxes: [box] };
    recipe.rawAdapterSettings.flux3_reference_ids = ["original-instance"];
    recipe.rawAdapterSettings.flux3ReferenceEditing.references = [{ ordinal: 0, assetId: FLUX3_REFERENCE.id,
      orientedSize: [83, 67], contentSha256: "b".repeat(64) }];
    if (change === "approved fallback") {
      // Legacy singular selection remains character-owned; an explicit ordered recipe owns its
      // attachments instead and must not be silently replaced by an approved-list refresh.
      delete recipe.rawAdapterSettings.flux3ReferenceEditing.references;
      recipe.rawAdapterSettings.referenceAssetId = FLUX3_REFERENCE.id;
    }
    const createImageJob = vi.fn(async () => ({ id: "replacement-job" }));
    const context = baseContext({ assets: [FLUX3_REFERENCE, other], characters: [first, second], createImageJob, studioLaunch: launch(recipe) });
    await render(context);
    await click(document.querySelector('[aria-label="Select ordinal-source"]'));
    expect(persistedStudioSettings().flux3Layout.boxes[0]).toEqual(box);
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("original-instance");
    if (change === "approved selection") {
      await click(document.querySelector('[aria-label="Use Replacement reference as reference"]'));
    } else if (change === "character switch") {
      await editControl([...document.querySelectorAll("select")].find((node) =>
        [...node.options].some(({ value }) => value === second.id)), second.id);
    } else {
      await render({ ...context, characters: [{ ...first, approvedReferences: [{ assetId: other.id, asset: other }] }, second] });
    }
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("");
    expect(document.querySelector('[role="alert"]').textContent).toMatch(/source attachment is missing/);
    const expected = { ...box, reference_id: "original-instance" };
    expect(persistedStudioSettings().flux3Layout.boxes[0]).toEqual(expected);
    await click(buttonByText("Generate"));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.referenceAssetIds ?? [payload.referenceAssetId]).toEqual([other.id]);
    expect(payload.advanced.flux3_reference_ids).toHaveLength(1);
    expect(payload.advanced.flux3_reference_ids[0]).not.toBe("original-instance");
    expect(payload.advanced.flux3_layout.boxes[0]).toEqual(expected);
  });

  it("replays the original layout document and duplicate attachment identities through reorder and submit", async () => {
    const layout = { version: 1, boxes: [
      { id: "precise", desc: '猫 "vase"', bbox: [0, -0.123456789012345, 1, 0.987654321098765] },
      { id: "remove", desc: "remove second instance", from: "ref_image_1", reference_id: "slot-second", src_bbox: [0, 0.111111111111111, 1, 1], tgt_bbox: null },
    ] };
    const recipe = flux3Recipe(null, null);
    recipe.rawAdapterSettings.referenceAssetIds = [FLUX3_REFERENCE.id, FLUX3_REFERENCE.id];
    recipe.rawAdapterSettings.flux3_layout = layout;
    recipe.rawAdapterSettings.flux3_reference_ids = ["slot-first", "slot-second"];
    const createImageJob = vi.fn(async () => ({ id: "layout-job" }));
    await render(baseContext({ assets: [FLUX3_REFERENCE], createImageJob, studioLaunch: launch(recipe) }));
    await click(document.querySelector('[aria-label="Select remove"]'));
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("slot-second");
    expect(document.querySelector('[aria-label="Target top"]')).toBeNull();
    await click(document.querySelector('[aria-label="Move Image 2 earlier"]'));
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("slot-second");
    await click(buttonByText("Generate"));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.referenceAssetIds).toEqual([FLUX3_REFERENCE.id, FLUX3_REFERENCE.id]);
    expect(payload.advanced.flux3_reference_ids).toEqual(["slot-second", "slot-first"]);
    expect(payload.advanced.flux3_layout).toEqual(layout);
    expect(persistedStudioSettings().flux3Layout).toEqual(layout);
    expect(persistedStudioSettings().flux3ReferenceSlots.map(({ id }) => id)).toEqual(["slot-second", "slot-first"]);
    // Remove one occurrence, not every attachment with this asset id.
    await click(document.querySelector('[aria-label="Remove Image 2"]'));
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls.at(-1)[0].referenceAssetIds).toEqual([FLUX3_REFERENCE.id]);
    expect(createImageJob.mock.calls.at(-1)[0].advanced.flux3_reference_ids).toEqual(["slot-second"]);
    expect(createImageJob.mock.calls.at(-1)[0].advanced.flux3_layout).toEqual(layout);
  });

  it("binds an ordinal-only native source before explicit reorder/removal without retargeting or rounding", async () => {
    const box = { id: "native-row", desc: "vase", bbox: null, from: "ref_image_1", src_bbox: [0, 0.123456789012345, 1, 1], tgt_bbox: null };
    const recipe = flux3Recipe(null, null);
    recipe.rawAdapterSettings.referenceAssetIds = [FLUX3_REFERENCE.id, FLUX3_REFERENCE.id];
    recipe.rawAdapterSettings.flux3_layout = { version: 1, boxes: [box] };
    recipe.rawAdapterSettings.flux3_reference_ids = ["first", "second"];
    const createImageJob = vi.fn(async () => ({ id: "native-layout" }));
    await render(baseContext({ assets: [FLUX3_REFERENCE], createImageJob, studioLaunch: launch(recipe) }));
    await click(document.querySelector('[aria-label="Select native-row"]'));
    expect(persistedStudioSettings().flux3Layout.boxes[0]).toEqual(box);
    await click(document.querySelector('[aria-label="Move Image 2 earlier"]'));
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls[0][0].advanced.flux3_layout.boxes[0]).toEqual({ ...box, reference_id: "second" });
    await click(document.querySelector('[aria-label="Remove Image 1"]'));
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("");
    expect(document.querySelector('[role="alert"]').textContent).toMatch(/source attachment is missing/);
    expect(persistedStudioSettings().flux3Layout.boxes[0]).toEqual({ ...box, reference_id: "second" });
  });

  it("preserves an absent native removal target until explicitly moved, then edits target geometry", async () => {
    const box = { id: "absent-target", desc: "vase", from: "ref_image_0", reference_id: "native-slot", src_bbox: [0, 0, 1, 1] };
    const recipe = flux3Recipe(null, null);
    recipe.rawAdapterSettings.flux3_layout = { version: 1, boxes: [box] };
    recipe.rawAdapterSettings.flux3_reference_ids = ["native-slot"];
    const createImageJob = vi.fn(async () => ({ id: "moved-native-removal" }));
    await render(baseContext({ assets: [FLUX3_REFERENCE], createImageJob, studioLaunch: launch(recipe) }));
    await click(document.querySelector('[aria-label="Select absent-target"]'));
    expect(persistedStudioSettings().flux3Layout.boxes[0]).toEqual(box);
    expect(document.querySelector('[aria-label="Select absent-target"]').textContent).toContain("Removal");
    expect(document.querySelector('[aria-label="Target left"]')).toBeNull();
    expect(buttonByText("Move object to target").disabled).toBe(false);
    expect(buttonByText("Remove object from output").disabled).toBe(true);
    await click(buttonByText("Move object to target"));
    await editControl(document.querySelector('[aria-label="Target left"]'), "0.123456789012345");
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls[0][0].advanced.flux3_layout.boxes[0]).toEqual({ ...box, tgt_bbox: [0.25, 0.123456789012345, 0.75, 0.75] });
  });

  it("authors labels, placements, moves and null-target removals in the actual Studio", async () => {
    const createImageJob = vi.fn(async () => ({ id: "authored-layout" }));
    await render(baseContext({ assets: [FLUX3_REFERENCE], createImageJob,
      studioLaunch: launch(flux3Recipe(null, null)) }));
    await click(buttonByText("Add placement box"));
    await editControl(document.querySelector('[aria-label="Box label"]'), "a red vase");
    await editControl(document.querySelector('[aria-label="Target left"]'), "0.123456789012345");
    await click(buttonByText("Add source edit"));
    await editControl(document.querySelector('[aria-label="Box label"]'), "move blue vase");
    await editControl(document.querySelector('[aria-label="Source top"]'), "0");
    await editControl(document.querySelector('[aria-label="Target right"]'), "1");
    await click(buttonByText("Remove object from output"));
    expect(document.querySelector('[aria-label="Target right"]')).toBeNull();
    await click(buttonByText("Move object to target"));
    expect(document.querySelector('[aria-label="Target right"]')).not.toBeNull();
    await click(buttonByText("Remove object from output"));
    await click(buttonByText("Generate"));
    const { advanced } = createImageJob.mock.calls[0][0];
    expect(advanced.flux3_layout.boxes).toMatchObject([
      { desc: "a red vase", bbox: [0.25, 0.123456789012345, 0.75, 0.75] },
      { desc: "move blue vase", from: "ref_image_0", reference_id: advanced.flux3_reference_ids[0], src_bbox: [0, 0.25, 0.75, 0.75], tgt_bbox: null },
    ]);
    expect(advanced).not.toHaveProperty("strength");
    expect(advanced).not.toHaveProperty("controlScale");
  });

  it("restores saved layout and slot ids on mount but hides and omits them on other models", async () => {
    const layout = { version: 1, boxes: [{ id: "saved", desc: "saved label", bbox: [0, 0, 1, 1] }] };
    seedOpenDisclosures({ model: FLUX3.id, mode: "edit_image", prompt: "vase", referenceAssetIds: [FLUX3_REFERENCE.id],
      flux3Layout: layout, flux3ReferenceSlots: [{ assetId: FLUX3_REFERENCE.id, id: "saved-slot" }] });
    const createImageJob = vi.fn(async () => ({ id: "saved-layout" }));
    await render(baseContext({ assets: [FLUX3_REFERENCE], selectedAsset: FLUX3_REFERENCE, createImageJob }));
    await click(document.querySelector('[aria-label="Select saved"]'));
    expect(document.querySelector('[aria-label="Box label"]').value).toBe("saved label");
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls[0][0].advanced.flux3_reference_ids).toEqual(["saved-slot"]);
    await openSettingsTab("Model");
    await editControl([...document.querySelectorAll("select")].find((node) =>
      [...node.options].some(({ value }) => value === FLUX2_DEV.id)), FLUX2_DEV.id);
    expect(document.querySelector('[aria-label="FLUX 3 layout editor"]')).toBeNull();
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls.at(-1)[0].advanced).not.toHaveProperty("flux3_layout");
  });

  it.each([[null, null], [512, 768], [512, null], [null, 768], [16, 48]])(
    "restores FLUX3 requested axes %s / %s through mounted submission, not actual image geometry",
    async (width, height) => {
      seedOpenDisclosures({ widthOverride: "2048", heightOverride: "1536" });
      const createImageJob = vi.fn(async () => ({ id: "job-flux3" }));
      await render(baseContext({ assets: [FLUX3_REFERENCE], createImageJob,
        studioLaunch: launch(flux3Recipe(width, height)) }));
      expect(control("Width override").value).toBe(width == null ? "" : String(width));
      expect(control("Height override").value).toBe(height == null ? "" : String(height));
      expect(control("Width override").min).toBe("16");
      expect(buttonByText("Generate").disabled).toBe(false);
      await click(buttonByText("Generate"));
      const payload = createImageJob.mock.calls[0][0];
      expect(payload.referenceAssetIds).toEqual([FLUX3_REFERENCE.id]);
      if (width == null) expect(payload).not.toHaveProperty("width");
      else expect(payload.width).toBe(width);
      if (height == null) expect(payload).not.toHaveProperty("height");
      else expect(payload.height).toBe(height);
    },
  );

  it.each([[undefined, undefined], [512, 768], [512, undefined], [undefined, 768], [16, 48]])(
    "submits imported FLUX3 reference workflow axes %s / %s without forging worker facts",
    async (width, height) => {
      const recipe = recipeFromWorkflowShare({
        sceneworksWorkflow: "image", mode: "edit_image", model: FLUX3.id,
        prompt: "a lighthouse", width, height, inputs: [{ kind: "reference" }],
      }, { model: { state: "resolved", catalogId: FLUX3.id }, loras: [], styles: [] },
      { referenceAssetIds: [FLUX3_REFERENCE.id], models: [FLUX3] });
      expect(recipe.rawAdapterSettings).not.toHaveProperty("flux3ReferenceEditing");
      const createImageJob = vi.fn(async () => ({ id: "job-shared-flux3" }));
      await render(baseContext({ assets: [FLUX3_REFERENCE], createImageJob, studioLaunch: launch(recipe) }));
      expect(buttonByText("Generate").disabled).toBe(false);
      await click(buttonByText("Generate"));
      const payload = createImageJob.mock.calls[0][0];
      expect(payload.advanced).not.toHaveProperty("flux3ReferenceEditing");
      if (width == null) expect(payload).not.toHaveProperty("width");
      else expect(payload.width).toBe(width);
      if (height == null) expect(payload).not.toHaveProperty("height");
      else expect(payload.height).toBe(height);
    },
  );

  it.each([[undefined, undefined], [512, 768], [512, undefined], [undefined, 48], [16, 48]])(
    "submits source-only imported FLUX3 workflow axes %s / %s through the existing launch binding",
    async (width, height) => {
      // The shipped FLUX3 UI uses the single-source edit picker, not multiReference.
      const model = { ...FLUX3, ui: { hideReferenceStrength: true } };
      const sourceAssetId = FLUX3_REFERENCE.id;
      const recipe = recipeFromWorkflowShare({
        sceneworksWorkflow: "image", mode: "edit_image", model: model.id,
        prompt: "a lighthouse", width, height, inputs: [{ kind: "source", count: 1 }],
      }, { model: { state: "resolved", catalogId: model.id }, loras: [], styles: [] },
      { sourceAssetId, models: [FLUX3] });
      expect(recipe.rawAdapterSettings).not.toHaveProperty("flux3ReferenceEditing");
      expect(recipe.rawAdapterSettings).not.toHaveProperty("referenceAssetIds");
      const createImageJob = vi.fn(async () => ({ id: "job-source-workflow" }));
      await render(baseContext({ imageModels: [model], models: [model], assets: [FLUX3_REFERENCE],
        createImageJob, studioLaunch: launch(recipe, { sourceAssetId }) }));
      expect(buttonByText("Generate").disabled).toBe(false);
      await click(buttonByText("Generate"));
      const payload = createImageJob.mock.calls[0][0];
      expect(payload.sourceAssetId).toBe(sourceAssetId);
      if (width == null) expect(payload).not.toHaveProperty("width");
      else expect(payload.width).toBe(width);
      if (height == null) expect(payload).not.toHaveProperty("height");
      else expect(payload.height).toBe(height);
      expect(payload.advanced).not.toHaveProperty("flux3ReferenceEditing");
    },
  );

  it.each(["Width override", "Height override", "Aspect"])(
    "disarms automatic reference sizing on a subsequent %s edit", async (field) => {
      const createImageJob = vi.fn(async () => ({ id: "job-edited-flux3" }));
      await render(baseContext({ assets: [FLUX3_REFERENCE], createImageJob,
        studioLaunch: launch(flux3Recipe(null, null)) }));
      // Picking 3:2 keeps the current 1.00 MP: 1280x832 on the fixture's 64 px preset grid.
      if (field === "Aspect") await openSettingsTab("Model");
      await editControl(control(field), field === "Aspect" ? "3:2" : "512");
      await click(buttonByText("Generate"));
      expect(createImageJob.mock.calls[0][0]).toMatchObject({
        width: field === "Width override" ? 512 : field === "Aspect" ? 1280 : 1024,
        height: field === "Height override" ? 512 : field === "Aspect" ? 832 : 1024,
      });
      await openSettingsTab("Sampling");
      expect(control("Width override").placeholder).not.toContain("Auto");
      expect(control("Height override").placeholder).not.toContain("Auto");
    },
  );

  it.each(["edit_image", "character_image"])(
    "uses optional small reference geometry with the emitted %s single-reference source", async (mode) => {
      const model = { ...FLUX3, ui: { hideReferenceStrength: true } };
      const character = { id: "flux3-character", name: "Reference character", looks: [],
        approvedReferences: [{ assetId: FLUX3_REFERENCE.id, asset: FLUX3_REFERENCE }] };
      const recipe = flux3Recipe(null, 48);
      recipe.mode = mode;
      delete recipe.rawAdapterSettings.referenceAssetIds;
      recipe.rawAdapterSettings.referenceAssetId = FLUX3_REFERENCE.id;
      recipe.normalizedSettings.characterId = character.id;
      recipe.normalizedSettings.sourceAssetId = FLUX3_REFERENCE.id;
      const createImageJob = vi.fn(async () => ({ id: "job-source-flux3" }));
      await render(baseContext({ imageModels: [model], models: [model], assets: [FLUX3_REFERENCE],
        characters: [character], createImageJob, studioLaunch: launch(recipe) }));
      expect(buttonByText("Generate").disabled).toBe(false);
      expect(control("Width override").min).toBe("16");
      await click(buttonByText("Generate"));
      const payload = createImageJob.mock.calls[0][0];
      expect(payload).not.toHaveProperty("width");
      expect(payload.height).toBe(48);
      expect(payload[mode === "edit_image" ? "sourceAssetId" : "referenceAssetId"]).toBe(FLUX3_REFERENCE.id);
    },
  );

  describe("FLUX.3 layout references when the recipe's model is not in the catalog yet", () => {
    const ids = [FLUX3_REFERENCE.id, FLUX3_REFERENCE.id];
    const slots = ["instance-0", "instance-1"];
    const layout = { version: 1, boxes: [{ id: "last-instance", desc: "remove last occurrence",
      from: "ref_image_1", reference_id: "instance-1", src_bbox: [0, 0.25, 1, 1], tgt_bbox: null }] };
    function layoutRecipe() {
      const recipe = flux3Recipe(null, 768);
      recipe.mode = "text_to_image";
      delete recipe.rawAdapterSettings.referenceAssetIds;
      recipe.rawAdapterSettings.flux3Layout = {
        references: ids.map((assetId, ordinal) => ({ ordinal, assetId, orientedSize: [83, 67] })),
        referenceInstanceIds: slots, authoring: layout,
      };
      return recipe;
    }
    const contextFor = (createImageJob, extra = {}) => baseContext({
      assets: [FLUX3_REFERENCE], createImageJob, studioLaunch: launch(layoutRecipe()), ...extra });

    it("restores them when the catalog arrives after the launch", async () => {
      const createImageJob = vi.fn(async () => ({ id: "late-layout" }));
      const context = contextFor(createImageJob, { imageModels: [], models: [] });
      await render(context);
      await render({ ...context, imageModels: [FLUX3], models: [FLUX3] });
      await click(buttonByText("Generate"));
      const payload = createImageJob.mock.calls[0][0];
      expect(payload.mode).toBe("edit_image");
      expect(payload.referenceAssetIds).toEqual(ids);
      expect(payload.advanced.flux3_reference_ids).toEqual(slots);
      expect(payload.advanced.flux3_layout).toEqual(layout);
    });

    it("restores nothing when the model resolves to a non-FLUX.3 family", async () => {
      const createImageJob = vi.fn(async () => ({ id: "late-non-flux3" }));
      const other = { ...FLUX3, family: "flux2", ui: {} };
      const context = contextFor(createImageJob, { imageModels: [], models: [] });
      await render(context);
      await render({ ...context, imageModels: [other], models: [other] });
      expect(persistedStudioSettings().flux3ReferenceSlots ?? []).toHaveLength(0);
      expect(persistedStudioSettings().orderedCharacterReferences ?? false).toBe(false);
    });

    it("ends a late-catalog replay in the same Studio state as a loaded-catalog replay", async () => {
      const state = async (late) => {
        const createImageJob = vi.fn(async () => ({ id: late ? "late-state" : "loaded-state" }));
        const context = contextFor(createImageJob, late ? { imageModels: [], models: [] } : { imageModels: [FLUX3], models: [FLUX3] });
        await render(context);
        if (late) await render({ ...context, imageModels: [FLUX3], models: [FLUX3] });
        const persisted = persistedStudioSettings();
        await click(buttonByText("Generate"));
        const payload = createImageJob.mock.calls[0][0];
        return { mode: persisted.mode, intent: persisted.referenceDimensionIntent,
          references: persisted.referenceAssetIds, payload: {
            mode: payload.mode, referenceAssetIds: payload.referenceAssetIds, height: payload.height,
            hasWidth: Object.hasOwn(payload, "width"), ids: payload.advanced.flux3_reference_ids } };
      };
      const loaded = await state(false);
      expect(loaded.intent).toMatchObject({ mode: "edit_image", width: null, height: 768 });
      expect(loaded.payload).toMatchObject({ mode: "edit_image", hasWidth: false, height: 768 });
      await unmountRoot(root, container);
      window.localStorage.clear();
      ({ container, root } = mountRoot());
      expect(await state(true)).toEqual(loaded);
    });

    it("lets a user mode change made while the catalog loads win over the deferred restore", async () => {
      const createImageJob = vi.fn(async () => ({ id: "user-wins" }));
      // The recipe's model is missing from a partially loaded catalog, so its replay stays pending.
      const context = contextFor(createImageJob, { imageModels: [OTHER_MODEL], models: [OTHER_MODEL] });
      await render(context);
      await click(buttonByText("With character"));
      expect(persistedStudioSettings().mode).toBe("character_image");
      await render({ ...context, imageModels: [OTHER_MODEL, FLUX3], models: [OTHER_MODEL, FLUX3] });
      expect(persistedStudioSettings().mode).toBe("character_image");
    });

    it("restores them identically when the catalog is already loaded", async () => {
      const createImageJob = vi.fn(async () => ({ id: "loaded-layout" }));
      await render(contextFor(createImageJob, { imageModels: [FLUX3], models: [FLUX3] }));
      await click(buttonByText("Generate"));
      const payload = createImageJob.mock.calls[0][0];
      expect(payload.mode).toBe("edit_image");
      expect(payload.referenceAssetIds).toEqual(ids);
      expect(payload.advanced.flux3_reference_ids).toEqual(slots);
      expect(payload.advanced.flux3_layout).toEqual(layout);
    });
  });

  it("keeps authored omitted axes while the model catalog is still loading", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-late-catalog" }));
    const context = baseContext({ imageModels: [], models: [], assets: [FLUX3_REFERENCE], createImageJob,
      studioLaunch: launch(flux3Recipe(null, 48)) });
    await render(context);
    await render({ ...context, imageModels: [FLUX3], models: [FLUX3] });
    expect(buttonByText("Generate").disabled).toBe(false);
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls[0][0]).not.toHaveProperty("width");
    expect(createImageJob.mock.calls[0][0].height).toBe(48);
  });

  it("drops automatic sizing on a same-model non-recipe launch", async () => {
    const createImageJob = vi.fn(async () => ({ id: "job-fresh-flux3" }));
    const context = baseContext({ assets: [FLUX3_REFERENCE], createImageJob,
      studioLaunch: launch(flux3Recipe(null, null)) });
    await render(context);
    await render({ ...context, studioLaunch: { id: "fresh-intent", view: "Image", mode: "edit_image" } });
    await click(buttonByText("Generate"));
    expect(createImageJob.mock.calls[0][0]).toMatchObject({ width: 1024, height: 1024 });
  });

  it("clears automatic sizing at a later ordinary recipe and retains the plain T2I floor", async () => {
    const context = baseContext({ assets: [FLUX3_REFERENCE],
      studioLaunch: launch(flux3Recipe(null, null)) });
    await render(context);
    const recipe = { ...flux3Recipe(16, 48), mode: "text_to_image" };
    // This is genuinely unconditioned T2I, not an API-valid reference-conditioned text recipe.
    delete recipe.rawAdapterSettings.referenceAssetIds;
    await render({ ...context, studioLaunch: launch(recipe) });
    expect(control("Width override").min).toBe("64");
    expect(buttonByText("Generate").disabled).toBe(true);
    await render({ ...context, studioLaunch: launch(everyKnobRecipe()) });
    expect(control("Width override").value).toBe("");
    expect(control("Height override").value).toBe("");
    expect(control("Width override").min).toBe("256");
  });


  it.each(["flux3_klein", "flux3_klein_base"])("offers only installed provider-supported packed tiers for %s and sends their exact identity", async (id) => {
    const packed = { ...FLUX3, id, hasVariantMatrix: true, variants: [
      { variant: id === "flux3_klein_base" ? "bf16" : "q4", installState: "installed" },
      { variant: "fp8r", installState: "installed" },
      { variant: "nvfp4", installState: "missing" },
    ] };
    const createImageJob = vi.fn(async () => ({ id: "job-packed" }));
    const context = baseContext({ imageModels: [packed], models: [packed], createImageJob,
      visibleWorkers: [{ status: "online", capabilities: ["candle", "nvfp4"] }],
      studioLaunch: launch({ model: id, mode: "text_to_image", prompt: "a fox", normalizedSettings: {}, rawAdapterSettings: {} }) });
    await render(context);
    // The quant tier picker sits in the Model & output tab.
    await openSettingsTab("Model");
    expect([...container.querySelectorAll("option")].some((option) => option.value === "fp8r")).toBe(false);
    expect([...container.querySelectorAll("option")].some((option) => option.value === "nvfp4")).toBe(false);
    await render({ ...context, visibleWorkers: [{ status: "online", capabilities: ["fp8r", "flux3_nvfp4"] }] });
    const picker = [...container.querySelectorAll("select")].find((node) => [...node.options].some((option) => option.value === "fp8r"));
    expect(picker).toBeTruthy();
    expect([...picker.options].find((option) => option.value === "nvfp4").disabled).toBe(true);
    await editControl(picker, "fp8r");
    expect(readLastTier("image", id)).toBe("fp8r");
    await click(buttonByText("Generate"));
    expect(createImageJob).toHaveBeenCalledTimes(1);
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.model).toBe(id);
    expect(payload.advanced.quantTier).toBe("fp8r");
    expect(payload.advanced).not.toHaveProperty("mlxQuantize");
    expect(payload.advanced).not.toHaveProperty("convRot");
  });


  it.each([true, false])("restores layout, duplicate bindings, optional geometry and FP8R together with backend eligibility %s", async (eligible) => {
    const packed = { ...FLUX3, hasVariantMatrix: true, variants: [
      { variant: "q8", installState: "installed" }, { variant: "fp8r", installState: "installed" },
    ] };
    const layout = { version: 1, boxes: [{ id: "combined-remove", desc: "remove second occurrence",
      from: "ref_image_1", reference_id: "second-instance", src_bbox: [0, 0.123456789012345, 1, 1], tgt_bbox: null }] };
    const recipe = flux3Recipe(null, 768);
    Object.assign(recipe.rawAdapterSettings, { quantTier: "fp8r", flux3_layout: layout,
      referenceAssetIds: [FLUX3_REFERENCE.id, FLUX3_REFERENCE.id],
      flux3_reference_ids: ["first-instance", "second-instance"] });
    const createImageJob = vi.fn(async () => ({ id: "combined-replay" }));
    await render(baseContext({ assets: [FLUX3_REFERENCE], imageModels: [packed], models: [packed], createImageJob,
      visibleWorkers: [{ status: "online", capabilities: eligible ? ["fp8r"] : ["candle"] }],
      studioLaunch: launch(recipe) }));
    expect(document.querySelector('[aria-label="Select combined-remove"]')).not.toBeNull();
    await click(document.querySelector('[aria-label="Select combined-remove"]'));
    expect(document.querySelector('[aria-label="Source reference"]').value).toBe("second-instance");
    expect(persistedStudioSettings().flux3Layout).toEqual(layout);
    if (!eligible) {
      expect(buttonByText("Generate").disabled).toBe(true);
      expect(container.textContent).toContain("Recipe FP8R (candle, sm_89+) unavailable");
      await act(async () => container.querySelector("form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
      expect(createImageJob).not.toHaveBeenCalled();
      return;
    }
    expect(buttonByText("Generate").disabled).toBe(false);
    await click(buttonByText("Generate"));
    expect(createImageJob).toHaveBeenCalledTimes(1);
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.referenceAssetIds).toEqual([FLUX3_REFERENCE.id, FLUX3_REFERENCE.id]);
    expect(payload).not.toHaveProperty("width");
    expect(payload.height).toBe(768);
    expect(payload.advanced.flux3_layout).toEqual(layout);
    expect(payload.advanced.flux3_reference_ids).toEqual(["first-instance", "second-instance"]);
    expect(payload.advanced.quantTier).toBe("fp8r");
    expect(payload.advanced).not.toHaveProperty("mlxQuantize");
    expect(payload.advanced).not.toHaveProperty("flux3ReferenceEditing");
  });

  it("replays saved FP8R rather than the current default without forwarding trusted reports", async () => {
    const packed = { ...FLUX3, hasVariantMatrix: true, variants: [
      { variant: "q8", installState: "installed" }, { variant: "fp8r", installState: "installed" },
    ], ui: { ...FLUX3.ui, promptEnhance: true } };
    const createImageJob = vi.fn(async () => ({ id: "job-replay" }));
    const recipe = { model: packed.id, mode: "text_to_image", prompt: "original fox", normalizedSettings: {},
      rawAdapterSettings: { quantTier: "fp8r", enhancePrompt: true,
        promptEnhancement: { originalPrompt: "original fox", effectivePrompt: "a fox in snow", mode: "t2i", outcome: "enhanced" } } };
    await render(baseContext({ imageModels: [packed], models: [packed], createImageJob,
      visibleWorkers: [{ status: "online", capabilities: ["fp8r"] }], studioLaunch: launch(recipe) }));
    await openSettingsTab("Model");
    const picker = [...container.querySelectorAll("select")].find((node) => [...node.options].some((option) => option.value === "fp8r"));
    expect(picker.value).toBe("fp8r");
    expect(container.querySelector('[aria-label="Keep FP8R (candle, sm_89+) as your pick"]')).toBeNull();
    expect(readLastTier("image", packed.id)).not.toBe("q8");
    await click(buttonByText("Generate"));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.prompt).toBe("original fox");
    expect(payload.advanced.quantTier).toBe("fp8r");
    expect(payload.advanced.enhancePrompt).toBe(true);
    expect(payload.advanced).not.toHaveProperty("promptEnhancement");
  });

  it("blocks an unavailable replay tier even for programmatic submits until explicitly abandoned", async () => {
    const packed = { ...FLUX3, hasVariantMatrix: true, variants: [
      { variant: "q8", installState: "installed" }, { variant: "fp8r", installState: "missing" },
    ] };
    const createImageJob = vi.fn(async () => ({ id: "job-new-settings" }));
    await render(baseContext({ imageModels: [packed], models: [packed], createImageJob,
      visibleWorkers: [{ status: "online", capabilities: ["fp8r"] }],
      studioLaunch: launch({ model: packed.id, mode: "text_to_image", prompt: "a fox", normalizedSettings: {}, rawAdapterSettings: { quantTier: "fp8r" } }) }));
    expect(buttonByText("Generate").disabled).toBe(true);
    expect(container.textContent).toContain("Recipe FP8R (candle, sm_89+) unavailable");
    await act(async () => container.querySelector("form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
    expect(createImageJob).not.toHaveBeenCalled();
    await click(buttonByText("use current settings"));
    await click(buttonByText("Generate"));
    expect(createImageJob).toHaveBeenCalledTimes(1);
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(8);
  });

  it.each([
    { sourcePrecision: { label: "BF16" } },
    { runtimeQuantTiers: ["q8"] },
    {},
  ])("releases the recipe tier when explicitly switching to a Krea fine tune for Identity Edit (%j)", async (precision) => {
    const base = { ...EVERY_LANE, capabilities: ["text_to_image", "edit_image"],
      hasVariantMatrix: true, variants: [{ variant: "bf16", installState: "installed" }] };
    const fineTune = { ...base, id: "kreamania_v5", name: "KreaMania V5", family: "krea_2",
      hasVariantMatrix: false, variants: [], ...precision };
    const editLora = { id: "krea2_identity_edit", name: "Krea 2 Identity Edit", family: "krea_2",
      conditioningRole: "image_edit", installState: "installed", defaultWeight: 1 };
    const createImageJob = vi.fn(async () => ({ id: "kreamania-edit" }));
    await render(baseContext({ imageModels: [base, fineTune], models: [base, fineTune],
      assets: [FLUX3_REFERENCE], loras: [editLora], createImageJob,
      studioLaunch: launch({ model: base.id, mode: "edit_image", prompt: "change the jacket to green",
        normalizedSettings: { width: 1024, height: 1024, sourceAssetId: FLUX3_REFERENCE.id },
        rawAdapterSettings: { mlxQuantize: 0 } }) }));
    expect(buttonByText("Generate").disabled).toBe(false);
    await openSettingsTab("Model");
    await act(async () => {
      const picker = modelSelect();
      picker.value = fineTune.id;
      picker.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(container.textContent).not.toContain("unavailable. Install it on a supported worker");
    expect(buttonByText("Generate").disabled).toBe(false);
    await click(buttonByText("Generate"));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.model).toBe(fineTune.id);
    expect(payload.mode).toBe("edit_image");
    expect(payload.sourceAssetId).toBe(FLUX3_REFERENCE.id);
    expect(payload.loras).toEqual([expect.objectContaining({ id: editLora.id, conditioningRole: "image_edit" })]);
    if (precision.runtimeQuantTiers) expect(payload.advanced.mlxQuantize).toBe(8);
    else expect(payload.advanced).not.toHaveProperty("mlxQuantize");
    expect(payload.advanced).not.toHaveProperty("quantTier");
  });


  it("serializes a sole installed FP8R tier even without a picker or prior explicit pick", async () => {
    const packed = { ...FLUX3, hasVariantMatrix: true, variants: [{ variant: "fp8r", installState: "installed" }] };
    const createImageJob = vi.fn(async () => ({ id: "job-single-fp8r" }));
    seedOpenDisclosures({ model: packed.id, prompt: "a fox" });
    await render(baseContext({ imageModels: [packed], models: [packed], createImageJob,
      visibleWorkers: [{ status: "online", capabilities: ["fp8r"] }] }));
    expect(container.querySelector(".quant-tier-picker")).toBeNull();
    expect(readLastTier("image", packed.id)).toBeNull();
    await click(buttonByText("Generate"));
    expect(createImageJob).toHaveBeenCalledTimes(1);
    expect(createImageJob.mock.calls[0][0].advanced.quantTier).toBe("fp8r");
    expect(createImageJob.mock.calls[0][0].advanced).not.toHaveProperty("mlxQuantize");
  });

  // SW-F384 retired Boogu, Lens and Mage-Flow; SW-7541 retired Bernini (Image). A recipe naming any
  // of them keeps that identity — never a silent remap to another family.
  it.each(["boogu_image", "lens_turbo", "mage_flow_edit", "bernini_image"])(
    "keeps an unavailable recipe model %s blocked until an explicit replacement is selected",
    async (retiredModel) => {
      const createImageJob = vi.fn(async () => ({ id: "replacement-job" }));
      await render(baseContext({ imageModels: [FLUX3], models: [FLUX3], createImageJob,
        studioLaunch: launch({ model: retiredModel, mode: "text_to_image", prompt: "a fox",
          normalizedSettings: {}, rawAdapterSettings: {} }) }));
      await openSettingsTab("Model");
      const picker = container.querySelector(".settings-field-model select");
      expect(picker.value).toBe(retiredModel);
      expect(container.textContent).toContain("This saved model is no longer available");
      expect(buttonByText("Generate").disabled).toBe(true);
      await act(async () => container.querySelector("form").dispatchEvent(
        new Event("submit", { bubbles: true, cancelable: true }),
      ));
      expect(createImageJob).not.toHaveBeenCalled();
      await act(async () => {
        picker.value = FLUX3.id;
        picker.dispatchEvent(new Event("change", { bubbles: true }));
      });
      expect(picker.value).toBe(FLUX3.id);
      expect(container.textContent).not.toContain("This saved model is no longer available");
      await click(buttonByText("Generate"));
      expect(createImageJob).toHaveBeenCalledTimes(1);
      expect(createImageJob.mock.calls[0][0].model).toBe(FLUX3.id);
    },
  );

  it("confirms the displayed recipe bits tier and reopens the same persisted format", async () => {
    const packed = { ...FLUX3, hasVariantMatrix: true, variants: [
      { variant: "q4", installState: "installed" }, { variant: "q8", installState: "installed" },
    ] };
    const createImageJob = vi.fn(async () => ({ id: "job-kept-q4" }));
    const context = baseContext({ imageModels: [packed], models: [packed], createImageJob });
    await render({ ...context, studioLaunch: launch({ model: packed.id, mode: "text_to_image", prompt: "a fox",
      normalizedSettings: {}, rawAdapterSettings: { mlxQuantize: 4 } }) });
    await openSettingsTab("Model");
    const keep = container.querySelector('[aria-label="Keep Q4 (smallest) as your pick"]');
    expect(keep).toBeTruthy();
    await click(keep);
    expect(readLastTier("image", packed.id)).toBe("q4");
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render(context);
    await openSettingsTab("Model");
    const picker = container.querySelector(".quant-tier-picker select");
    expect(picker.value).toBe("q4");
    await click(buttonByText("Generate"));
    expect(createImageJob).toHaveBeenCalledTimes(1);
    expect(createImageJob.mock.calls[0][0].advanced.mlxQuantize).toBe(4);
  });

  it.each(["mlx", "candle"])("retains FLUX3 reference enhancement and omits unsupported strength on %s", async (backend) => {
    const model = { ...FLUX3, ui: { ...FLUX3.ui, promptEnhance: true } };
    const recipe = flux3Recipe(null, null);
    recipe.rawAdapterSettings.enhancePrompt = true;
    const createImageJob = vi.fn(async () => ({ id: "job-enhance-edit" }));
    await render(baseContext({ imageModels: [model], models: [model], assets: [FLUX3_REFERENCE],
      macCapabilities: { macGatingActive: backend === "mlx", available: true, supported: true },
      createImageJob, studioLaunch: launch(recipe) }));
    await openSettingsTab("Model");
    expect(checkbox("Enhance prompt")?.checked).toBe(true);
    expect(control("Reference strength")).toBeUndefined();
    await click(buttonByText("Generate"));
    expect(createImageJob).toHaveBeenCalledTimes(1);
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.mode).toBe("edit_image");
    expect(payload.advanced.enhancePrompt).toBe(true);
    expect(payload.advanced).not.toHaveProperty("strength");
    expect(payload.advanced).not.toHaveProperty("ipAdapterScale");
    expect(payload.advanced).not.toHaveProperty("promptEnhancement");
  });


  it.each(["loading model", "enhancing prompt (32/73 tokens)", "step 1/16", "decoding"])("binds FLUX3 %s progress and cancel to the actual studio job", async (detail) => {
    const jobAction = vi.fn();
    const job = { id: "job-flux3-stage", type: "image_generate", status: "running", stage: "generating",
      message: "Image 1/1 — " + detail + ".", progress: 0.25, projectId: "project_1",
      payload: { model: FLUX3.id, prompt: "a fox", count: 1 }, result: {} };
    await render(baseContext({ imageLocalJobs: [job], jobAction }));
    expect(container.textContent).toContain(detail);
    const cancel = buttonByText("Cancel");
    expect(cancel).toBeTruthy();
    await click(cancel);
    expect(jobAction).toHaveBeenCalledWith(job, "cancel");
  });

  it("sets the PiD decoder and its output tier without exposing a forged Krea enhancement flag", async () => {
    await render(baseContext({ studioLaunch: launch(everyKnobRecipe()) }));

    await openSettingsTab("Model");
    expect(checkbox("Enhance prompt")).toBeUndefined();
    await openSettingsTab("Upscale & finish");
    expect(checkbox("PiD decoder").checked).toBe(true);
    expect(document.body.querySelector(".pid-target-select select").value).toBe("2k");
  });

  it("restores prompt enhancement only onto a route that can execute it", async () => {
    const recipe = everyKnobRecipe();
    recipe.model = FLUX2_DEV.id;
    recipe.rawAdapterSettings = { enhancePrompt: true };
    await render(baseContext({ studioLaunch: launch(recipe) }));

    await openSettingsTab("Model");
    expect(checkbox("Enhance prompt").checked).toBe(true);
  });

  it("clears replayed enhancement on Candle character routes and cannot submit it with a reference", async () => {
    const reference = {
      id: "asset_flux_character",
      type: "image",
      projectId: "project_1",
      displayName: "Flux character",
      status: {},
      file: { path: "assets/images/flux-character.png", mimeType: "image/png" },
    };
    const character = {
      id: "character_flux",
      name: "Flux character",
      looks: [],
      approvedReferences: [{ assetId: reference.id, asset: reference }],
    };
    const recipe = everyKnobRecipe();
    recipe.mode = "character_image";
    recipe.model = FLUX2_DEV.id;
    recipe.normalizedSettings = {
      ...recipe.normalizedSettings,
      characterId: character.id,
    };
    recipe.rawAdapterSettings = {
      enhancePrompt: true,
      referenceAssetId: reference.id,
    };
    const createImageJob = vi.fn(async () => ({ id: "job-flux-character" }));
    await render(
      baseContext({
        assets: [reference],
        characters: [character],
        createImageJob,
        studioLaunch: launch(recipe),
      }),
    );

    expect(checkbox("Enhance prompt")).toBeUndefined();
    expect(persistedStudioSettings().enhancePrompt).toBe(false);
    await click(buttonByText("Generate"));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.mode).toBe("character_image");
    expect(payload.referenceAssetId).toBe(reference.id);
    expect(payload.advanced).not.toHaveProperty("enhancePrompt");
  });

  it("restores a normalized singular character reference into the serialized request", async () => {
    const reference = { id: "normalized-ref", type: "image", projectId: "project_1", file: { path: "ref.png" } };
    const decoy = { ...reference, id: "decoy" };
    const character = { id: "character", name: "Character", looks: [], approvedReferences: [{ assetId: decoy.id, asset: decoy }, { assetId: reference.id, asset: reference }] };
    const recipe = { ...everyKnobRecipe(), mode: "character_image", model: FLUX2_DEV.id, normalizedSettings: { characterId: character.id, referenceAssetId: reference.id }, rawAdapterSettings: { referenceAssetId: "stale-raw" } };
    const context = baseContext({ assets: [decoy, reference], characters: [character], studioLaunch: launch(recipe) });
    await render(context);
    await click(buttonByText("Generate"));
    expect(context.createImageJob.mock.calls[0][0].referenceAssetId).toBe(reference.id);
  });

  for (const raw of [["stale"], []]) {
    it(`treats normalized empty reference list as authoritative over raw ${JSON.stringify(raw)} and prior state`, async () => {
      const multi = { ...FLUX2_DEV, ui: { multiReference: true } };
      const ref = { id: "stale", type: "image", projectId: "project_1", file: { path: "ref.png" } };
      seedOpenDisclosures({ mode: "edit_image", model: multi.id, referenceAssetIds: [ref.id] });
      const context = baseContext({ imageModels: [multi], assets: [ref], studioLaunch: launch({ ...everyKnobRecipe(), mode: "edit_image", model: multi.id, normalizedSettings: { referenceAssetIds: [] }, rawAdapterSettings: { referenceAssetIds: raw } }) });
      await render(context);
      expect(persistedStudioSettings().referenceAssetIds).toEqual([]);
      expect(buttonByText("Generate").disabled).toBe(true);
      expect(context.createImageJob).not.toHaveBeenCalled();
    });
  }
  // A one-image edit on a multi-reference model (every MiniMax-H3-Image edit) records its image as
  // `sourceAssetId` beside an EMPTY reference list. "Use this recipe" from the viewer must put that
  // source in the reference picker — the viewer's lineage source first, else the recorded one.
  for (const [label, launchExtra] of [["the viewer's lineage source", { assetId: "edited", sourceAssetId: "original" }], ["the recorded source", { assetId: "edited" }]]) {
    it(`prefills a multi-reference edit's picker from ${label} when the recorded list is empty`, async () => {
      const multi = { ...FLUX2_DEV, ui: { multiReference: true } };
      const original = { id: "original", type: "image", projectId: "project_1", file: { path: "original.png" } };
      const edited = { ...original, id: "edited", file: { path: "edited.png" } };
      seedOpenDisclosures({ mode: "edit_image", model: multi.id, referenceAssetIds: ["stale"] });
      const recipe = { ...everyKnobRecipe(), mode: "edit_image", model: multi.id,
        normalizedSettings: { sourceAssetId: "original", referenceAssetIds: [] } };
      const context = baseContext({ imageModels: [multi], assets: [original, edited], studioLaunch: launch(recipe, launchExtra) });
      await render(context);
      expect(persistedStudioSettings().referenceAssetIds).toEqual(["original"]);
      await click(buttonByText("Generate"));
      expect(context.createImageJob).toHaveBeenCalledOnce();
      expect(context.createImageJob.mock.calls[0][0].referenceAssetIds).toEqual(["original"]);
    });
  }
  it("falls back to raw ordered references only when the normalized list is absent", async () => {
    const multi = { ...FLUX2_DEV, ui: { multiReference: true } };
    const refs = ["second", "first"].map(id => ({ id, type: "image", projectId: "project_1", file: { path: `${id}.png` } }));
    const context = baseContext({ imageModels: [multi], assets: refs, studioLaunch: launch({ ...everyKnobRecipe(), mode: "edit_image", model: multi.id, normalizedSettings: {}, rawAdapterSettings: { referenceAssetIds: refs.map(r => r.id) } }) });
    await render(context);
    await click(buttonByText("Generate"));
    expect(context.createImageJob).toHaveBeenCalledOnce();
    expect(context.createImageJob.mock.calls[0][0].referenceAssetIds).toEqual(["second", "first"]);
  });

  it("leaves the boolean decoders OFF when the recipe did not record them", async () => {
    // `buildImageJobAdvanced` emits these only when they are on, so an absent key means the run had
    // them off — inheriting the user's own sticky toggle would replay someone else's recipe with a
    // decoder they never used.
    seedOpenDisclosures({ enhancePrompt: true, usePid: true, pidTarget: "2k" });
    const recipe = everyKnobRecipe();
    delete recipe.rawAdapterSettings.enhancePrompt;
    delete recipe.rawAdapterSettings.usePid;
    delete recipe.rawAdapterSettings.pidTarget;
    await render(baseContext({ studioLaunch: launch(recipe) }));

    await openSettingsTab("Model");
    expect(checkbox("Enhance prompt")).toBeUndefined();
    await openSettingsTab("Upscale & finish");
    expect(checkbox("PiD decoder").checked).toBe(false);
  });

  it("sets the Krea text-style gain", async () => {
    await render(baseContext({ studioLaunch: launch(everyKnobRecipe()) }));

    expect(control("Text style").value).toBe("1.45");
  });

  it("sets the control type and control strength", async () => {
    await render(baseContext({ studioLaunch: launch(everyKnobRecipe()) }));
    await openStructureControl();

    expect(activeControlModeLabel()).toBe("Depth");
    expect(document.body.querySelector(".control-scale input").value).toBe("0.85");
  });

  // THE ORDERING PROOF. `setModel` arms the model-change reset (`ImageStudio.jsx`), which writes
  // `setControlMode` / `setControlScale` / `setTextStyleGain` from the NEW model's declared
  // defaults — on the commit AFTER this effect ran. So a recipe that moves the studio to a
  // DIFFERENT model is the only shape that can catch that reset clobbering the replay, and it is
  // the shape "Use this workflow" takes almost every time.
  //
  // The two models declare different `controlScale` defaults (0.25 → 0.7), so a reset that won
  // would leave a value that is neither the recipe's nor a coincidence.
  it("keeps the recipe's control knobs when the launch also changes the model", async () => {
    seedOpenDisclosures({ model: OTHER_MODEL.id, controlMode: "pose", controlScale: 0.25 });
    const recipe = everyKnobRecipe();
    expect(recipe.model).toBe(EVERY_LANE.id);
    expect(EVERY_LANE.ui.controlScale.default).not.toBe(recipe.rawAdapterSettings.controlScale);

    await render(baseContext({ studioLaunch: launch(recipe) }));
    await openStructureControl();
    await openSettingsTab("Model");

    expect(modelSelect().value).toBe(EVERY_LANE.id);
    expect(activeControlModeLabel()).toBe("Depth");
    // 0.7 here would mean the model-change reset landed after the recipe and won.
    expect(document.body.querySelector(".control-scale input").value).toBe("0.85");
    await openSettingsTab("Sampling");
    expect(control("Text style").value).toBe("1.45");
  });

  it("sets img2img strength, which the reference slider shows once a reference is picked", async () => {
    const asset = {
      id: "asset_ref",
      type: "image",
      projectId: "project_1",
      displayName: "A lighthouse",
      status: {},
      file: { path: "assets/images/a.png", mimeType: "image/png" },
    };
    await render(baseContext({ assets: [asset], studioLaunch: launch(everyKnobRecipe()) }));

    // The slider renders only once there is a reference to be strong RELATIVE TO, so picking one
    // is the user step this replay cannot perform for them. The point of the assertion is that the
    // strength waiting behind it is the recipe's, not the 0.5 default.
    await click(buttonByText("Image reference"));
    await click(buttonByText("Select reference image"));
    await click(document.body.querySelector(".asset-picker-card"));
    await click(buttonByText("Use Selection"));

    expect(document.body.querySelector(".img2img-strength input").value).toBe("0.35");
  });

  it("sets face restoration on the pose panel", async () => {
    const reference = {
      id: "asset_face",
      type: "image",
      projectId: "project_1",
      displayName: "Mira",
      status: {},
      file: { path: "assets/images/mira.png", mimeType: "image/png" },
    };
    const character = {
      id: "char_1",
      name: "Mira",
      looks: [],
      approvedReferences: [{ assetId: reference.id, asset: reference }],
    };
    const poseModel = {
      ...EVERY_LANE,
      capabilities: ["text_to_image", "character_image"],
      ui: { ...EVERY_LANE.ui, poseLibrary: true },
    };
    const recipe = everyKnobRecipe();
    recipe.mode = "character_image";
    recipe.normalizedSettings = { ...recipe.normalizedSettings, characterId: character.id };
    recipe.rawAdapterSettings.referenceAssetId = reference.id;

    await render(
      baseContext({
        assets: [reference],
        characters: [character],
        imageModels: [poseModel, OTHER_MODEL],
        models: [poseModel, OTHER_MODEL, PID_CHECKPOINT],
        studioLaunch: launch(recipe),
      }),
    );

    expect(checkbox("Restore face").checked).toBe(true);
    await act(async () => root.render(null));
    await render(baseContext({ assets: [reference], characters: [character],
      imageModels: [poseModel, OTHER_MODEL], models: [poseModel, OTHER_MODEL, PID_CHECKPOINT] }));
    expect(checkbox("Restore face").checked).toBe(true);
  });

  it("replays shared pose records through the visible strict-pose picker and exact submit path", async () => {
    seedOpenDisclosures({ model: OTHER_MODEL.id, controlMode: "depth", count: 7 });
    const createImageJob = vi.fn(async () => ({ id: "job-pose-replay" }));
    const recipe = everyKnobRecipe({
      poses: [
        {
          keypoints: [[0.1, 0.2, 0.9]],
          hands: [[[0.3, 0.4]]],
          face: [[0.5, 0.6]],
        },
        { keypoints: [[0.7, 0.8]] },
      ],
    });
    delete recipe.rawAdapterSettings.controlMode;
    const studioLaunch = launch(recipe, { id: "shared-launch" });

    await render(baseContext({ createImageJob, studioLaunch }));

    // The launch switches models, but the model-default reset must not erase its selection. The
    // shared-pose launch opens the Structure tool on the poses it carries.
    await openSettingsTab("Model");
    expect(modelSelect().value).toBe(EVERY_LANE.id);
    expect(structureToolOpen()).toBe("true");
    expect(activeControlModeLabel()).toBe("Pose");
    expect(document.body.querySelector(".pose-category-name").textContent).toBe("Shared workflow");
    expect(document.body.querySelectorAll(".pose-thumb-placeholder")).toHaveLength(2);
    expect(document.body.textContent).toContain("2 poses selected");

    // Duplicates are independent records; removing the second leaves exactly the first payload.
    await click(document.body.querySelector('[aria-label="Deselect pose Shared workflow pose 2"]'));
    expect(document.body.textContent).toContain("1 pose selected");
    await click(buttonByText("Generate"));

    const payload = createImageJob.mock.calls[0][0];
    expect(payload.count).toBe(1);
    expect(payload.advanced.faceRestore).toBe(true);
    expect(payload.advanced).not.toHaveProperty("controlMode");
    expect(payload.advanced.poses).toEqual([
      {
        id: "workflow:shared-launch:0",
        keypoints: [[0.1, 0.2, 0.9]],
        hands: [[[0.3, 0.4]]],
        face: [[0.5, 0.6]],
      },
    ]);

    // A subsequent user model change owns a safe reset; transient records do not leak globally.
    await act(async () => {
      modelSelect().value = OTHER_MODEL.id;
      modelSelect().dispatchEvent(new Event("change", { bubbles: true }));
    });
    await act(async () => {});
    expect(document.body.querySelector(".pose-thumb-placeholder")).toBeNull();
  });

  it("clears a prior shared-pose launch when the next recipe omits advanced.poses", async () => {
    const first = everyKnobRecipe({ poses: [{ keypoints: [[1, 2]] }] });
    await render(baseContext({ studioLaunch: launch(first, { id: "with-poses" }) }));
    expect(document.body.querySelector(".pose-thumb-placeholder")).not.toBeNull();

    const second = everyKnobRecipe();
    const context = baseContext({ studioLaunch: launch(second, { id: "without-poses" }) });
    await render(context);
    expect(document.body.querySelector(".pose-thumb-placeholder")).toBeNull();
  });

  it("clears shared poses and face restoration at a same-model non-recipe launch boundary", async () => {
    const reference = {
      id: "asset_boundary_face",
      type: "image",
      projectId: "project_1",
      displayName: "Boundary face",
      status: {},
      file: { path: "assets/images/boundary.png", mimeType: "image/png" },
    };
    const character = {
      id: "char_boundary",
      name: "Boundary",
      looks: [],
      approvedReferences: [{ assetId: reference.id, asset: reference }],
    };
    const poseModel = {
      ...EVERY_LANE,
      capabilities: ["text_to_image", "character_image"],
      ui: { ...EVERY_LANE.ui, poseLibrary: true },
    };
    const recipe = everyKnobRecipe({
      poses: [{ keypoints: [[0.2, 0.8]] }],
      faceRestore: true,
    });
    recipe.mode = "character_image";
    recipe.normalizedSettings = {
      ...recipe.normalizedSettings,
      characterId: character.id,
    };
    recipe.rawAdapterSettings.referenceAssetId = reference.id;
    const createImageJob = vi.fn(async () => ({ id: "job-boundary" }));
    const common = {
      assets: [reference],
      characters: [character],
      createImageJob,
      imageModels: [poseModel],
      models: [poseModel, PID_CHECKPOINT],
    };

    await render(
      baseContext({
        ...common,
        studioLaunch: launch(recipe, { id: "recipe-boundary" }),
      }),
    );
    expect(document.body.querySelector(".pose-thumb-placeholder")).not.toBeNull();
    expect(checkbox("Restore face").checked).toBe(true);

    const characterLaunch = {
      id: "character-boundary",
      view: "Image",
      mode: "character_image",
      characterId: character.id,
      referenceAssetId: reference.id,
    };
    await render(baseContext({ ...common, studioLaunch: characterLaunch }));

    expect(document.body.querySelector(".pose-thumb-placeholder")).toBeNull();
    expect(document.body.textContent).not.toContain("pose selected");
    expect(checkbox("Restore face").checked).toBe(false);

    // Re-rendering the same launch with a new context object is not a new boundary. A choice the
    // user makes inside that launch must persist until a genuinely new launch id arrives.
    await click(checkbox("Restore face"));
    expect(checkbox("Restore face").checked).toBe(true);
    await render(baseContext({ ...common, studioLaunch: { ...characterLaunch } }));
    expect(checkbox("Restore face").checked).toBe(true);

    await click(buttonByText("Generate"));
    const payload = createImageJob.mock.calls[0][0];
    expect(payload.advanced).not.toHaveProperty("poses");
    expect(payload.advanced).not.toHaveProperty("faceRestore");
  });

  it("consumes no reset skip for a same-model recipe before a later manual model switch", async () => {
    seedOpenDisclosures({ model: EVERY_LANE.id, controlMode: "pose" });
    const recipe = everyKnobRecipe({ poses: [{ keypoints: [[0.4, 0.6]] }] });
    await render(baseContext({ studioLaunch: launch(recipe, { id: "same-model-poses" }) }));

    expect(document.body.querySelector(".pose-thumb-placeholder")).not.toBeNull();
    expect(structureToolOpen()).toBe("true");

    await openSettingsTab("Model");
    await act(async () => {
      modelSelect().value = OTHER_MODEL.id;
      modelSelect().dispatchEvent(new Event("change", { bubbles: true }));
    });
    await act(async () => {});

    expect(document.body.querySelector(".pose-thumb-placeholder")).toBeNull();
    expect(document.body.textContent).not.toContain("pose selected");
    expect(structureToolOpen()).toBe("false");
  });

  // Multi-phase denoise. A 3-phase schedule replaying as a single pass is a DIFFERENT image, not a
  // degraded one, so the schedule has to survive — including the `loras[].index` -> resolved-id
  // remap, which is the only genuinely new code on this path.
  it("replays a multi-phase schedule, remapping each phase's LoRA index to its id", async () => {
    const recipe = everyKnobRecipe();
    recipe.loras = [{ id: STYLE_LORA.id, weight: 0.8 }, { id: ACCEL_LORA.id }];
    recipe.rawAdapterSettings.phases = [
      { steps: 4, guidance: 3.5, loras: [] },
      { steps: 6, guidance: 0, loras: [{ index: 1, weight: 0.9 }] },
      { steps: 2, guidance: 1.5, loras: [{ index: 0 }] },
    ];
    await render(baseContext({ studioLaunch: launch(recipe) }));

    // The editor is on screen with all three phases — a single-pass replay would show none. Its body
    // is lazy-loaded (route budget), so wait for the chunk to resolve.
    await vi.waitFor(() => expect(phaseTitles()).toEqual(["Phase 1", "Phase 2", "Phase 3"]));
    expect(multiPhaseToggle().checked).toBe(true);

    // …and each phase's LoRA reference now names the resolved LoRA by its stable id, which is the
    // shape the editor mutates and `serializePhases` turns back into an index at submit.
    expect(persistedStudioSettings().multiPhasePhases).toEqual([
      { steps: 4, guidance: 3.5, loras: [] },
      { steps: 6, guidance: 0, loras: [{ id: ACCEL_LORA.id, weight: 0.9 }] },
      { steps: 2, guidance: 1.5, loras: [{ id: STYLE_LORA.id, weight: null }] },
    ]);
  });

  it("clears a stale schedule when the replayed recipe has no phases", async () => {
    seedOpenDisclosures({
      multiPhaseEnabled: true,
      multiPhasePhases: [{ steps: 8, guidance: 2, loras: [] }],
    });
    await render(baseContext({ studioLaunch: launch(everyKnobRecipe()) }));

    // The editor body is lazy-loaded; wait for its toggle before asserting the cleared state.
    await vi.waitFor(() => expect(multiPhaseToggle()).toBeTruthy());
    expect(phaseTitles()).toEqual([]);
    expect(multiPhaseToggle().checked).toBe(false);
  });
});
