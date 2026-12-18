// SW-6059 — RefMod composition in the Video Studio: per-RefMod copies / A/B axis / frame curve,
// master retention, axes, scrambling and the step curve; the engine-resolved preview (totals,
// curve samples, prompt hint) from the API's draft resolver; curve preset import/export; and every
// setting carried through the request, the durable draft, presets and recipe replay — with the
// resolved artifact pins intact.

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";
import { click, mountRoot, setInput, unmountRoot } from "../testUtils/dom.js";

const SHA = "ab".repeat(32);
const REF_MODS = [
  { id: "refmod_ada", name: "Ada", installState: "installed", tokenCount: 4096, baseModel: "minimax_h3_ref", artifactSha256: SHA },
  { id: "refmod_bo", name: "Bo", installState: "installed", tokenCount: 1024, baseModel: "minimax_h3_ref", artifactSha256: "cd".repeat(32) },
];
const PREVIEW = {
  options: [{ copies: 2 }],
  composition: { retention: 0.4 },
  blocks: [
    { entry: 0, refModId: "refmod_ada", copy: 0, strength: 0.4, mix: { kind: "uniform", strength: 0.4 }, tokens: 4096 },
    { entry: 0, refModId: "refmod_ada", copy: 1, strength: 0.4, mix: { kind: "uniform", strength: 0.4 }, tokens: 4096 },
  ],
  activeEntries: [0],
  expandedEntries: 2,
  scrambled: false,
  refModTokens: 8192,
  nativeConditionTokens: 0,
  totalTokens: 8192,
  frameCurves: [],
  stepCurve: [
    { x: 0, y: 1 },
    { x: 1, y: 0 },
  ],
  promptHint: "character: a red-haired cellist",
  promptHintRows: [{ entry: 0, refModId: "refmod_ada", name: "Ada", conceptType: "character", description: "a red-haired cellist" }],
};
const IMPORTED_CURVE = { direction: "concept_at_start", shape: "linear", value: 1 };

const calls = [];
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      const url = String(path);
      calls.push({ url, body: options.body ? JSON.parse(options.body) : undefined });
      if (url === "/api/v1/video/ref-mods/compose") return PREVIEW;
      if (url === "/api/v1/video/ref-mods/curves/import") {
        return { curve: IMPORTED_CURVE, source: "legacyName", presetJson: "{}" };
      }
      if (url === "/api/v1/video/ref-mods/curves/export") {
        return { fileName: "step-curve.json", mimeType: "application/json", data: btoa("{}") };
      }
      if (url.startsWith("/api/v1/ref-mods")) return REF_MODS;
      return {};
    }),
  };
});
vi.mock("../hooks/usePortableFeedback.js", () => ({
  usePortableFeedback: vi.fn(() => ({ state: "valid" })),
}));

import { AppContext } from "../context/AppContext.js";
import { VideoStudio } from "./VideoStudio.jsx";
import { chooseMenuItem, openRefModTab } from "../testUtils/refMods.js";
import { servedCatalogFacts } from "../testUtils/servedCatalogFacts.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const manifestModels = (() => {
  const parsed = JSON5.parse(readFileSync(resolve(HERE, "../../../../config/manifests/builtin.models.jsonc"), "utf8"));
  return Array.isArray(parsed) ? parsed : parsed.models;
})();
const shipped = (id) => ({
  ...manifestModels.find((model) => model.id === id),
  ...servedCatalogFacts(id),
  installState: "installed",
  usable: true,
});
const MINIMAX = shipped("minimax_h3");
const MINIMAX_REF = shipped("minimax_h3_ref");
const DRAFT_KEY = "sceneworks-studio-video-project_1";

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    createPersonDetectionJob: vi.fn(),
    createPersonTrackJob: vi.fn(),
    createVideoJob: vi.fn(),
    createPreset: vi.fn(async (payload) => ({ id: payload.id })),
    refinePrompt: vi.fn(),
    deleteAsset: vi.fn(),
    purgeAsset: vi.fn(),
    gpuOptions: [],
    importAsset: vi.fn(),
    latestVideoAssets: [],
    recentVideoAssets: [],
    studioLaunch: null,
    loras: [],
    jobs: [],
    videoLocalJobs: [],
    jobAction: vi.fn(),
    rememberLocalGenerationJob: vi.fn(),
    setActiveView: vi.fn(),
    setSelectedAssetId: vi.fn(),
    setPreviewAsset: vi.fn(),
    personTracks: [],
    personReadiness: {},
    presets: [],
    requestedGpu: "",
    saveTrackCorrections: vi.fn(),
    selectedAsset: null,
    setRequestedGpu: vi.fn(),
    updateAssetStatus: vi.fn(),
    models: [],
    videoModels: [MINIMAX_REF],
    preferencesHydrated: true,
    ...overrides,
  };
}

describe("RefMod composition in the Video Studio (SW-6059)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    calls.length = 0;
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
          <VideoStudio />
        </AppContext.Provider>,
      );
    });
    await settlePreview();
    await openRefModTab(container);
  }
  // The preview is debounced; let it resolve.
  async function settlePreview() {
    await act(async () => {
      await new Promise((resolveTimer) => setTimeout(resolveTimer, 300));
    });
  }

  // The picker holds the whole composition: each RefMod's options in its card, the request's below.
  const panel = () => container.querySelector(".refmod-picker");
  const requestComposition = () => container.querySelector('[aria-label="RefMod composition"]');
  const byLabel = (label) => panel()?.querySelector(`[aria-label="${label}"]`);
  const button = (text) => [...(panel()?.querySelectorAll("button") ?? [])].find((b) => b.textContent.trim() === text);
  const generate = () => [...container.querySelectorAll("button")].find((b) => b.textContent.includes("Render clip"));
  const promptBox = () => container.querySelector("textarea");
  const lastCompose = () => calls.filter((call) => call.url === "/api/v1/video/ref-mods/compose").at(-1)?.body;
  async function choose(select, value) {
    await act(async () => {
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }
  async function type(input, value) {
    await act(async () => setInput(input, value));
  }

  function seed(draft) {
    window.localStorage.setItem(
      DRAFT_KEY,
      JSON.stringify({ mode: "reference_to_video", model: MINIMAX_REF.id, prompt: "A cellist on a rooftop", ...draft }),
    );
  }

  it("edits every composition control and sends them in the engine's wire form", async () => {
    seed({ refModIds: [{ id: "refmod_ada", strength: 0.5 }] });
    const context = baseContext();
    await render(context);
    expect(requestComposition(), "the composition renders with a selected RefMod").toBeTruthy();

    await type(byLabel("Copies of Ada"), "2");
    await click(button("Add axis"));
    // Axis membership is by position (SW-6062), so the option value is the axis index.
    await choose(byLabel("Axis for Ada"), "0");
    await choose(byLabel("Axis side for Ada"), "b");
    await type(byLabel("Axis axis1 value"), "0.6");
    await choose(byLabel("Retention preset"), "attribute_transfer");
    await click(byLabel("Scramble RefMods"));
    await type(byLabel("Scramble seed"), "42");
    await click(byLabel("Use a step curve"));
    await choose(byLabel("Step curve shape"), "linear");
    await choose(byLabel("Ada frame curve"), "perFrame");
    await type(byLabel("Ada per-frame values"), "0, 0.5, 1");
    await settlePreview();

    const wantedSelections = [
      {
        id: "refmod_ada",
        strength: 0.5,
        options: {
          copies: 2,
          axis: { axis: "axis1", side: "b" },
          frameCurve: { type: "perFrame", values: [0, 0.5, 1] },
        },
      },
    ];
    const wantedComposition = {
      retention: 0.4,
      axes: [{ id: "axis1", value: 0.6 }],
      scrambleSeed: 42,
      stepCurve: { direction: "concept_at_end", shape: "linear", value: 1 },
    };
    // The preview resolves exactly what would be sent.
    expect(lastCompose()).toMatchObject({
      model: "minimax_h3_ref",
      refModIds: wantedSelections,
      refModComposition: wantedComposition,
    });
    await click(generate());
    const request = context.createVideoJob.mock.calls.at(-1)[0];
    expect(request.refModIds).toEqual(wantedSelections);
    expect(request.refModComposition).toEqual(wantedComposition);
    // The durable draft keeps every setting.
    const draft = JSON.parse(window.localStorage.getItem(DRAFT_KEY));
    expect(draft.refModIds).toEqual(wantedSelections);
    expect(draft.refModComposition).toEqual(wantedComposition);
  });

  it("shows the engine-resolved totals and step-curve preview", async () => {
    seed({ refModIds: [{ id: "refmod_ada", strength: 0.5, options: { copies: 2 } }], refModComposition: { retention: 0.4, stepCurve: { direction: "concept_at_end", shape: "ease", value: 1 } } });
    await render(baseContext());
    expect(panel().textContent).toContain("8,192 reference tokens");
    expect(panel().textContent).toContain("2 blocks, copies included");
    expect(panel().textContent).toContain("4,096 tokens × 2 copies");
    expect(byLabel("Step curve preview")).toBeTruthy();
    expect(byLabel("Step curve preview").querySelector("polyline").getAttribute("points")).not.toBe("");
  });

  it("explains the prompt hint and applies it only when asked", async () => {
    seed({ refModIds: [{ id: "refmod_ada", strength: 1 }] });
    const context = baseContext();
    await render(context);
    expect(panel().textContent).toContain("character: a red-haired cellist");
    expect(panel().textContent).toContain("never added to your prompt automatically");
    // Nothing was appended on its own.
    expect(promptBox().value).toBe("A cellist on a rooftop");
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].prompt).toBe("A cellist on a rooftop");
    await click(button("Apply hint to prompt"));
    expect(promptBox().value).toBe("A cellist on a rooftop. character: a red-haired cellist");
    // Applying again does not duplicate it.
    await click(button("Apply hint to prompt"));
    expect(promptBox().value).toBe("A cellist on a rooftop. character: a red-haired cellist");
  });

  it("imports and exports curve presets through the API and uses the imported curve", async () => {
    seed({ refModIds: [{ id: "refmod_ada", strength: 1 }], refModComposition: { stepCurve: { direction: "concept_at_end", shape: "ease", value: 1 } } });
    const created = vi.fn(() => "blob:curve");
    const revoked = vi.fn();
    URL.createObjectURL = created;
    URL.revokeObjectURL = revoked;
    await render(baseContext());
    await chooseMenuItem(panel(), "Step curve presets", "Use legacy curve: fade_in");
    expect(calls.find((call) => call.url.endsWith("/curves/import")).body).toEqual({ legacyName: "fade_in" });
    expect(byLabel("Step curve direction").value).toBe("concept_at_start");
    expect(byLabel("Step curve shape").value).toBe("linear");
    await settlePreview();
    expect(lastCompose().refModComposition.stepCurve).toEqual(IMPORTED_CURVE);
    await chooseMenuItem(panel(), "Step curve presets", "Export JSON");
    expect(calls.find((call) => call.url.endsWith("/curves/export")).body).toEqual({
      curve: IMPORTED_CURVE,
      format: "json",
      name: "step-curve",
    });
    expect(created).toHaveBeenCalledTimes(1);
    expect(panel().textContent).toContain("Exported step-curve.json");
  });

  it("restores a replayed recipe with its composition and pins, and offers to drop a stale pin", async () => {
    const recipe = {
      model: "minimax_h3_ref",
      mode: "reference_to_video",
      prompt: "A cellist",
      normalizedSettings: {
        refModIds: [
          { id: "refmod_ada", strength: 0.7, artifactSha256: SHA, options: { copies: 3 } },
          { id: "refmod_bo", strength: 1, artifactSha256: "ef".repeat(32) },
        ],
        refModComposition: { retention: "weak_reference", scrambleSeed: 9 },
      },
    };
    const context = baseContext({
      studioLaunch: { id: "replay-1", view: "Video", recipe },
    });
    await render(context);
    expect(byLabel("Copies of Ada").value).toBe("3");
    expect(byLabel("Scramble seed").value).toBe("9");
    expect(byLabel("Master retention").value).toBe("0.15");
    // Bo's file changed since the recipe ran (the catalog's sha differs): say so, offer the fix.
    const bo = [...container.querySelectorAll(".refmod-selection")].find((row) => row.textContent.includes("Bo"));
    expect(bo.textContent).toContain("re-created since this request was made");
    await click(generate());
    const request = context.createVideoJob.mock.calls.at(-1)[0];
    expect(request.refModIds).toEqual(recipe.normalizedSettings.refModIds);
    expect(request.refModComposition).toEqual(recipe.normalizedSettings.refModComposition);
    await click([...bo.querySelectorAll("button")].find((b) => b.textContent === "Use its current file"));
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModIds[1]).toEqual({ id: "refmod_bo", strength: 1 });
  });

  it("keeps a replayed step curve without any RefMod, and lets it be turned off (SW-6062)", async () => {
    const stepCurve = { direction: "concept_at_end", shape: "ease", value: 1 };
    const recipe = {
      model: "minimax_h3_ref",
      mode: "reference_to_video",
      prompt: "A cellist",
      normalizedSettings: {
        referenceAssetIds: ["asset_ref"],
        // Retention acts on RefMods only, so it is not sent without one; the step curve is.
        refModComposition: { retention: 0.5, stepCurve },
      },
    };
    const context = baseContext({
      assets: [{ id: "asset_ref", type: "image", displayName: "Ref", file: { width: 1024, height: 1024 } }],
      studioLaunch: { id: "replay-curve", view: "Video", recipe },
    });
    await render(context);
    expect(byLabel("Use a step curve").checked).toBe(true);
    expect(byLabel("Master retention").value).toBe("0.5");
    expect(panel().textContent).toContain("Retention, axes and scramble are not sent without a RefMod.");
    await click(generate());
    const request = context.createVideoJob.mock.calls.at(-1)[0];
    expect(request.refModIds ?? []).toEqual([]);
    expect(request.refModComposition).toEqual({ stepCurve });

    await click(byLabel("Use a step curve"));
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModComposition).toBeUndefined();
    await click([...panel().querySelectorAll("button")].find((node) => node.textContent === "Reset composition"));
    expect(requestComposition()).toBeNull();
  });

  it("blocks Render with the engine's refusal when the composition cannot resolve", async () => {
    const { ApiError, apiFetch } = await import("../api.js");
    const original = apiFetch.getMockImplementation();
    onTestFinished(() => apiFetch.mockImplementation(original));
    apiFetch.mockImplementation(async (path) => {
      const url = String(path);
      if (url === "/api/v1/video/ref-mods/compose") {
        throw new ApiError("refmod composition: RefMod 0 is on axis \"mood\", which the composition does not define", { status: 400 });
      }
      if (url.startsWith("/api/v1/ref-mods")) return REF_MODS;
      return {};
    });
    seed({ refModIds: [{ id: "refmod_ada", strength: 1, options: { axis: { axis: "mood", side: "a" } } }] });
    await render(baseContext());
    expect(generate().disabled).toBe(true);
    expect(container.textContent).toContain("does not define");
  });

  it("doesn't block Render while the API can't answer, and checks again when it can or a RefMod is relinked (SW-7368)", async () => {
    const { ApiError, apiFetch } = await import("../api.js");
    const original = apiFetch.getMockImplementation();
    onTestFinished(() => apiFetch.mockImplementation(original));
    let refMods = REF_MODS;
    let failure = new TypeError("Failed to fetch");
    apiFetch.mockImplementation(async (path, ...rest) => {
      if (String(path) === "/api/v1/video/ref-mods/compose" && failure) throw failure;
      return String(path).startsWith("/api/v1/ref-mods") ? refMods : original(path, ...rest);
    });
    seed({ refModIds: [{ id: "refmod_ada", strength: 1 }] });
    const context = baseContext();
    await render(context);
    expect(panel().textContent).toContain("Couldn't check the composition just now");
    expect(generate().disabled).toBe(false);
    failure = null;
    await act(async () => new Promise((done) => setTimeout(done, 2100)));
    expect(panel().textContent).not.toContain("Couldn't check the composition");
    expect(panel().textContent).toContain("8,192 reference tokens");

    // A refusal stands until the selected RefMod's catalog entry changes, with the draft untouched.
    failure = new ApiError("RefMod “Ada” is missing its file", { status: 400 });
    refMods = [{ ...REF_MODS[0], installState: "missing" }, REF_MODS[1]];
    const finished = (id) => ({ id, type: "ref_mod_import", status: "completed" });
    await render({ ...context, jobs: [finished("job_1")] });
    expect(generate().disabled).toBe(true);
    failure = null;
    refMods = REF_MODS;
    await render({ ...context, jobs: [finished("job_1"), finished("job_2")] });
    expect(generate().disabled).toBe(false);
  });

  it("blocks Render while a RefMod sits on an axis with no name (SW-6062)", async () => {
    // Side B on an axis set to −1: the RefMod is off. Clearing the axis name would otherwise send
    // it at full strength (the wire form drops the unnamed axis), so Render waits.
    seed({
      refModIds: [{ id: "refmod_ada", strength: 1, options: { axis: { axis: "mood", side: "b" } } }],
      refModComposition: { axes: [{ id: "mood", value: -1 }] },
    });
    await render(baseContext());
    expect(generate().disabled).toBe(false);
    await type(byLabel("Axis 1 name"), "");
    expect(generate().disabled).toBe(true);
    expect(container.textContent).toContain("“Ada” is on axis 1, which has no name");
    // Naming the axis again releases it, with Ada still on it.
    await type(byLabel("Axis 1 name"), "tone");
    await settlePreview();
    expect(generate().disabled).toBe(false);
    expect(lastCompose().refModIds).toEqual([
      { id: "refmod_ada", strength: 1, options: { axis: { axis: "tone", side: "b" } } },
    ]);
    // Taking Ada off the unnamed axis releases it too.
    await type(byLabel("Axis 1 name"), "");
    expect(generate().disabled).toBe(true);
    await choose(byLabel("Axis for Ada"), "");
    expect(generate().disabled).toBe(false);
  });

  it("saves a composition preset without pins and restores it", async () => {
    window.localStorage.setItem(
      DRAFT_KEY,
      JSON.stringify({
        mode: "text_to_video",
        model: MINIMAX.id,
        prompt: "A fox",
        refModIds: [{ id: "refmod_ada", strength: 0.5, artifactSha256: SHA, name: "Ada then", latentSha256: "ab".repeat(32), options: { copies: 2 } }],
        refModComposition: { retention: 0.7, axes: [{ id: "mood", value: -0.5 }] },
      }),
    );
    const context = baseContext({ videoModels: [MINIMAX] });
    await render(context);
    const tab = [...container.querySelectorAll('.studio-settings-tablist [role="tab"]')].find((node) =>
      node.textContent.includes("Style"),
    );
    if (tab && tab.getAttribute("aria-selected") !== "true") await click(tab);
    await act(async () => setInput(container.querySelector('input[aria-label="Preset name"]'), "Fox mix"));
    await click([...container.querySelectorAll("button")].find((b) => b.textContent.includes("Save as preset")));
    await click(
      [...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find((b) =>
        b.textContent.includes("This project"),
      ),
    );
    const payload = context.createPreset.mock.calls.at(-1)[0];
    expect(payload.defaults.refModIds).toEqual([{ id: "refmod_ada", strength: 0.5, options: { copies: 2 } }]);
    expect(payload.defaults.refModComposition).toEqual({ retention: 0.7, axes: [{ id: "mood", value: -0.5 }] });
  });
});

describe("RefMod composition presets in Reference → Video (SW-6059)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    calls.length = 0;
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
          <VideoStudio />
        </AppContext.Provider>,
      );
    });
    await act(async () => {
      await new Promise((resolveTimer) => setTimeout(resolveTimer, 300));
    });
    await openRefModTab(container);
  }
  const panelLabel = (label) => container.querySelector(`.refmod-picker [aria-label="${label}"]`);

  it("saves the composition, RefMods (unpinned) and H3 reference sizing — never reference media", async () => {
    const recipe = {
      model: "minimax_h3_ref",
      mode: "reference_to_video",
      prompt: "A cellist",
      rawAdapterSettings: { minimaxH3Tier: "q4", referenceImageResizeMode: "max", referenceImageShortEdge: 1536 },
      normalizedSettings: {
        referenceAssetIds: ["img_project_only"],
        refModIds: [{ id: "refmod_ada", strength: 0.7, artifactSha256: SHA, name: "Ada then", latentSha256: "ab".repeat(32), options: { copies: 3 } }],
        refModComposition: { retention: 0.4, scrambleSeed: 9 },
      },
    };
    const context = baseContext({ studioLaunch: { id: "replay-preset", view: "Video", recipe } });
    await render(context);
    // The compose draft prices the replayed reference sizing exactly as the submission sends it.
    const draft = calls.filter((call) => call.url === "/api/v1/video/ref-mods/compose").at(-1).body;
    expect(draft.advanced).toMatchObject({ referenceImageResizeMode: "max", referenceImageShortEdge: 1536 });
    const tab = [...container.querySelectorAll('.studio-settings-tablist [role="tab"]')].find((node) =>
      node.textContent.includes("Style"),
    );
    if (tab && tab.getAttribute("aria-selected") !== "true") await click(tab);
    await act(async () => setInput(container.querySelector('input[aria-label="Preset name"]'), "Cellist mix"));
    await click([...container.querySelectorAll("button")].find((b) => b.textContent.includes("Save as preset")));
    await click(
      [...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find((b) =>
        b.textContent.includes("This project"),
      ),
    );
    const payload = context.createPreset.mock.calls.at(-1)[0];
    expect(payload).toMatchObject({ workflow: "reference_to_video", model: "minimax_h3_ref" });
    expect(payload.defaults.refModIds).toEqual([{ id: "refmod_ada", strength: 0.7, options: { copies: 3 } }]);
    expect(payload.defaults.refModComposition).toEqual({ retention: 0.4, scrambleSeed: 9 });
    expect(payload.defaults.referenceImageResizeMode).toBe("max");
    expect(payload.defaults.referenceImageShortEdge).toBe(1536);
    expect(JSON.stringify(payload.defaults)).not.toContain("img_project_only");
    expect(JSON.stringify(payload.defaults)).not.toContain(SHA);
  });

  it("restores a Reference → Video preset, leaving out RefMods the catalog no longer lists", async () => {
    const preset = {
      id: "cellist_mix",
      name: "Cellist mix",
      scope: "global",
      workflow: "reference_to_video",
      model: "minimax_h3_ref",
      modes: ["reference_to_video"],
      defaults: {
        mode: "reference_to_video",
        refModIds: [
          { id: "refmod_ada", strength: 0.7, options: { copies: 3 } },
          { id: "refmod_gone", strength: 1 },
        ],
        refModComposition: { retention: 0.4, axes: [{ id: "mood", value: -0.5 }] },
        referenceImageResizeMode: "diffusers",
      },
    };
    const context = baseContext({
      presets: [preset],
      studioLaunch: { id: `preset-launch-${preset.id}`, view: "Video", presetId: preset.id, presetModel: preset.model, presetMode: "reference_to_video" },
    });
    await render(context);
    expect(panelLabel("Copies of Ada").value).toBe("3");
    expect(panelLabel("Master retention").value).toBe("0.4");
    expect(container.textContent).toContain("not in your catalog, so they were left out: refmod_gone");
    await click([...container.querySelectorAll("button")].find((b) => b.textContent.includes("Render clip")));
    const request = context.createVideoJob.mock.calls.at(-1)[0];
    expect(request.refModIds).toEqual([{ id: "refmod_ada", strength: 0.7, options: { copies: 3 } }]);
    expect(request.refModComposition).toEqual({ retention: 0.4, axes: [{ id: "mood", value: -0.5 }] });
    expect(request.advanced.referenceImageResizeMode).toBe("diffusers");
  });

  it("takes the RefMods and composition of an Image Studio preset, and nothing else of it (SW-7368)", async () => {
    const preset = {
      id: "cellist_still",
      name: "Cellist still",
      scope: "global",
      workflow: "text_to_image",
      model: "minimax_h3_image",
      loras: [{ id: "image_lora", weight: 1 }],
      defaults: {
        mode: "text_to_image",
        prompt: "An image prompt",
        refModIds: [{ id: "refmod_ada", strength: 0.7, options: { copies: 3 } }],
        refModComposition: { retention: 0.4 },
      },
    };
    window.localStorage.setItem(
      DRAFT_KEY,
      JSON.stringify({ mode: "reference_to_video", model: MINIMAX_REF.id, prompt: "A cellist" }),
    );
    const context = baseContext({
      presets: [preset],
      studioLaunch: { id: `preset-launch-${preset.id}`, view: "Video", presetId: preset.id },
    });
    await render(context);
    expect(panelLabel("Copies of Ada").value).toBe("3");
    await click([...container.querySelectorAll("button")].find((b) => b.textContent.includes("Render clip")));
    const request = context.createVideoJob.mock.calls.at(-1)[0];
    expect(request.refModIds).toEqual(preset.defaults.refModIds);
    expect(request.refModComposition).toEqual(preset.defaults.refModComposition);
    expect(request).toMatchObject({ mode: "reference_to_video", prompt: "A cellist", recipePresetId: null });
  });

  const still = (id, name, defaults) => ({
    id, name, scope: "global", workflow: "text_to_image", model: "minimax_h3_image", defaults: { mode: "text_to_image", ...defaults },
  });

  it("keeps every RefMod of a carried preset past this studio's cap, less the deleted ones (SW-7368)", async () => {
    const { apiFetch } = await import("../api.js");
    const original = apiFetch.getMockImplementation();
    onTestFinished(() => apiFetch.mockImplementation(original));
    const cap = MINIMAX_REF.limits.maxRefMods;
    const saved = Array.from({ length: cap + 1 }, (_, at) => ({ ...REF_MODS[1], id: `refmod_${at}`, name: `Person ${at}` }));
    apiFetch.mockImplementation(async (path, ...rest) =>
      String(path).startsWith("/api/v1/ref-mods") ? saved : original(path, ...rest));
    const preset = still("crowd", "Crowd", {
      refModIds: ["refmod_gone", ...saved.map(({ id }) => id)].map((id) => ({ id, strength: 1 })),
    });
    window.localStorage.setItem(DRAFT_KEY, JSON.stringify({ mode: "reference_to_video", model: MINIMAX_REF.id, prompt: "A crowd" }));
    const context = baseContext({ presets: [preset], studioLaunch: { id: "crowd-launch", view: "Video", presetId: preset.id } });
    await render(context);
    const rows = () => [...container.querySelectorAll(".refmod-selection")];
    const renderClip = () => [...container.querySelectorAll("button")].find((b) => b.textContent.includes("Render clip"));
    expect(rows()).toHaveLength(cap + 1);
    expect(container.textContent).toContain("left out: refmod_gone");
    expect(container.textContent).toContain(`takes up to ${cap} RefMods — remove 1`);
    expect(renderClip().disabled).toBe(true);
    await click([...rows()[0].querySelectorAll("button")].find((b) => b.title === "Remove"));
    await act(async () => new Promise((done) => setTimeout(done, 300)));
    await click(renderClip());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModIds.map(({ id }) => id)).toEqual(saved.slice(1).map(({ id }) => id));
  });

  it("drops the previous preset's composition when the next one has RefMods and none (SW-7368)", async () => {
    const presets = [
      still("mix_a", "Mix A", { refModIds: [{ id: "refmod_ada", strength: 1 }], refModComposition: { retention: 0.4 } }),
      still("mix_b", "Mix B", { refModIds: [{ id: "refmod_bo", strength: 1 }] }),
    ];
    window.localStorage.setItem(DRAFT_KEY, JSON.stringify({ mode: "reference_to_video", model: MINIMAX_REF.id, prompt: "A cellist" }));
    const context = baseContext({ presets });
    await render({ ...context, studioLaunch: { id: "a", view: "Video", presetId: "mix_a" } });
    expect(panelLabel("Master retention").value).toBe("0.4");
    await render({ ...context, studioLaunch: { id: "b", view: "Video", presetId: "mix_b" } });
    expect(panelLabel("Master retention").value).toBe("1");
    await click([...container.querySelectorAll("button")].find((b) => b.textContent.includes("Render clip")));
    const request = context.createVideoJob.mock.calls.at(-1)[0];
    expect(request.refModIds).toEqual([{ id: "refmod_bo", strength: 1 }]);
    expect(request).not.toHaveProperty("refModComposition");
  });
});
