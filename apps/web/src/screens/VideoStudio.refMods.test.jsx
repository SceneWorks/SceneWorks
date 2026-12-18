// SW-6056 — saved MiniMax-H3 RefMods in the Video Studio: a picker of their own (never the LoRA
// picker), shown only for a model declaring `limits.maxRefMods`, carried as `refModIds` on the
// request, persisted in the draft, restored from a recipe and preselected by "Use in Video Studio".
//
// Model fixtures are the SHIPPED manifest entries, so the picker's gate is the real declared cap.

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";

const REF_MODS = [
  { id: "refmod_ada", name: "Ada", installState: "installed", tokenCount: 8192, baseModel: "minimax_h3_ref" },
  { id: "refmod_bo", name: "Bo", installState: "installed", tokenCount: 1024, baseModel: "minimax_h3_ref" },
];

vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path) => (String(path).startsWith("/api/v1/ref-mods") ? REF_MODS : {})),
  };
});
vi.mock("../hooks/usePortableFeedback.js", () => ({
  usePortableFeedback: vi.fn(() => ({ state: "valid" })),
}));

import { assetsApi } from "../api/assetsResources.js";
import { projectsApi } from "../api/projectsResources.js";
import { AppContext } from "../context/AppContext.js";
import { VideoStudio } from "./VideoStudio.jsx";
import { addRefMod, openRefModTab } from "../testUtils/refMods.js";
import { servedCatalogFacts } from "../testUtils/servedCatalogFacts.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const manifestModels = (() => {
  const parsed = JSON5.parse(
    readFileSync(resolve(HERE, "../../../../config/manifests/builtin.models.jsonc"), "utf8"),
  );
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

describe("RefMods in the Video Studio (SW-6056)", () => {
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

  async function render(context, { openTab = true } = {}) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <VideoStudio />
        </AppContext.Provider>,
      );
    });
    // Let the picker's catalog fetch resolve.
    await act(async () => {});
    if (openTab) await openRefModTab(container);
    await act(async () => {});
  }

  const picker = () => container.querySelector(".refmod-picker");
  const generate = () =>
    [...container.querySelectorAll("button")].find((button) => button.textContent.includes("Render clip"));
  const modeTab = (label) =>
    [...container.querySelectorAll('.studio-mode-tabs [role="tab"]')].find((b) => b.textContent.trim() === label);

  it("lets a RefMod alone condition a Ref2VA render and sends it as refModIds", async () => {
    const context = baseContext();
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({ mode: "reference_to_video", model: MINIMAX_REF.id, prompt: "A cellist on a rooftop" }),
    );
    await render(context);
    expect(picker(), "the RefMod picker renders for minimax_h3_ref").toBeTruthy();
    // It is its own control: the LoRA picker never lists a RefMod.
    expect(container.querySelector(".lora-picker")?.textContent ?? "").not.toContain("Ada");
    // SW-6060: with nothing selected this is a text render on the reference checkpoint.
    expect(generate().disabled).toBe(false);

    await addRefMod(picker(), "Ada");
    expect(picker().textContent).toContain("Ada");
    expect(generate().disabled).toBe(false);

    const strength = picker().querySelector('input[type="range"]');
    await act(async () => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
      setter.call(strength, "0.4");
      strength.dispatchEvent(new Event("input", { bubbles: true }));
      strength.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModIds).toEqual([
      { id: "refmod_ada", strength: 0.4 },
    ]);
    // The selection persists in the durable draft.
    expect(JSON.parse(window.localStorage.getItem("sceneworks-studio-video-project_1")).refModIds).toEqual([
      { id: "refmod_ada", strength: 0.4 },
    ]);

    // Remove clears it; the request is then the plain reference-checkpoint render.
    const remove = [...picker().querySelectorAll("button")].find((b) => b.title === "Remove");
    await click(remove);
    expect(generate().disabled).toBe(false);
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModIds).toEqual([]);
  });

  it("reads one RefMod catalog for the picker and its composition (SW-6062)", async () => {
    const { apiFetch } = await import("../api.js");
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({
        mode: "reference_to_video",
        model: MINIMAX_REF.id,
        prompt: "A cellist",
        refModIds: [{ id: "refmod_ada", strength: 1 }],
      }),
    );
    await render(baseContext());
    expect(picker()).toBeTruthy();
    expect(container.querySelector('[aria-label="RefMod composition"]')).toBeTruthy();
    const listCalls = apiFetch.mock.calls.filter(([path]) => /^\/api\/v1\/ref-mods(\?|$)/.test(String(path)));
    expect(listCalls).toHaveLength(1);
  });

  it("keeps RefMods in their own settings tab, whose header says what is selected", async () => {
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({
        mode: "reference_to_video",
        model: MINIMAX_REF.id,
        prompt: "A cellist",
        refModIds: [{ id: "refmod_ada", strength: 1 }],
      }),
    );
    const context = baseContext();
    await render(context, { openTab: false });
    expect(picker(), "closed until its tab is opened").toBeNull();
    // Sent with the tab closed, too.
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModIds).toEqual([{ id: "refmod_ada", strength: 1 }]);
    expect((await openRefModTab(container)).textContent).toContain("1 selected");
    expect(picker()).toBeTruthy();
  });

  it("never offers or sends RefMods on a model that declares none", async () => {
    // The base entry with its declared cap removed stands in for any model that takes none.
    const { maxRefMods: _cap, ...limits } = MINIMAX.limits;
    const noRefMods = { ...MINIMAX, limits };
    const context = baseContext({ videoModels: [noRefMods] });
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({
        mode: "text_to_video",
        model: MINIMAX.id,
        prompt: "A fox",
        refModIds: [{ id: "refmod_ada", strength: 1 }],
      }),
    );
    await render(context);
    expect(picker()).toBeFalsy();
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModIds).toEqual([]);
  });

  it.each([
    MINIMAX,
    {
      ...MINIMAX,
      id: "imported_fl2va",
      name: "Imported FL2VA",
      minimaxH3Partition: "fl2va",
      capabilities: ["text_to_video", "image_to_video", "first_last_frame"],
    },
  ])("submits RefMods on $name with the selected model ID", async (model) => {
    const context = baseContext({ videoModels: [model] });
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({ mode: "text_to_video", model: model.id, prompt: "A fox" }),
    );
    await render(context);
    expect(picker()).toBeTruthy();
    await addRefMod(picker(), "Bo");
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
      model: model.id,
      mode: "text_to_video",
      refModIds: [{ id: "refmod_bo", strength: 1 }],
      referenceAssetIds: [],
    });
  });

  it("requires a contributing reference on an imported Ref2VA fine-tune", async () => {
    const model = {
      ...MINIMAX_REF,
      id: "imported_ref2va",
      name: "Imported Ref2VA",
      minimaxH3Partition: "ref2va",
      capabilities: ["reference_to_video"],
    };
    const context = baseContext({ videoModels: [model] });
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({
        mode: "reference_to_video",
        model: model.id,
        prompt: "A fox",
        refModIds: [{ id: "refmod_ada", strength: 0 }],
      }),
    );
    await render(context);
    expect(generate().disabled).toBe(true);
    await addRefMod(picker(), "Bo");
    expect(generate().disabled).toBe(false);
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
      model: model.id,
      mode: "reference_to_video",
      refModIds: [{ id: "refmod_ada", strength: 0 }, { id: "refmod_bo", strength: 1 }],
    });
  });

  it("preselects the RefMod a 'Use in Video Studio' launch names", async () => {
    const context = baseContext({
      videoModels: [MINIMAX, MINIMAX_REF],
      studioLaunch: {
        id: "launch-1",
        view: "Video",
        refModId: "refmod_bo",
        model: "minimax_h3_ref",
        mode: "reference_to_video",
      },
    });
    // The launch opens the RefMods tab itself.
    await render(context, { openTab: false });
    expect(modeTab("Reference → Video")?.getAttribute("aria-selected")).toBe("true");
    expect(picker()?.textContent).toContain("Bo");
    await click(generate());
    const request = context.createVideoJob.mock.calls.at(-1)[0];
    expect(request.model).toBe("minimax_h3_ref");
    expect(request.refModIds).toEqual([{ id: "refmod_bo", strength: 1 }]);
  });

  it("refuses more RefMods than the model declares instead of truncating them", async () => {
    const over = Array.from({ length: MINIMAX_REF.limits.maxRefMods + 1 }, (_, index) => ({
      id: `refmod_${index}`,
      strength: 1,
    }));
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({ mode: "reference_to_video", model: MINIMAX_REF.id, prompt: "A cellist", refModIds: over }),
    );
    const context = baseContext();
    await render(context);
    expect(generate().disabled).toBe(true);
    expect(container.textContent).toContain(`takes up to ${MINIMAX_REF.limits.maxRefMods} RefMods — remove 1`);
  });

  it("keeps every RefMod of a launch or replay past the model's cap and says how many to remove", async () => {
    const full = Array.from({ length: MINIMAX_REF.limits.maxRefMods }, (_, index) => ({ id: `refmod_${index}`, strength: 1 }));
    window.localStorage.setItem(
      "sceneworks-studio-video-project_1",
      JSON.stringify({ mode: "reference_to_video", model: MINIMAX_REF.id, prompt: "A cellist", refModIds: full }),
    );
    const context = baseContext({
      studioLaunch: { id: "launch-full", view: "Video", refModId: "refmod_bo", model: "minimax_h3_ref", mode: "reference_to_video" },
    });
    await render(context);
    expect(picker().textContent).toContain("Bo");
    expect(container.textContent).toContain(`takes up to ${full.length} RefMods — remove 1`);
    expect(generate().disabled).toBe(true);

    const refModIds = [...full, { id: "refmod_ada", strength: 1 }, { id: "refmod_bo", strength: 1 }];
    const recipe = { mode: "reference_to_video", model: "minimax_h3_ref", prompt: "A cellist", normalizedSettings: { refModIds } };
    await render({ ...context, studioLaunch: { id: "replay-over", view: "Video", recipe } });
    expect(container.textContent).toContain(`takes up to ${full.length} RefMods — remove 2`);
    expect(generate().disabled).toBe(true);
  });

  it("restores a recipe's RefMods and strengths on replay", async () => {
    const context = baseContext({
      studioLaunch: {
        id: "replay-1",
        view: "Video",
        recipe: {
          mode: "reference_to_video",
          model: "minimax_h3_ref",
          prompt: "A cellist",
          normalizedSettings: {
            width: 1344,
            height: 768,
            duration: 5.1667,
            refModIds: [{ id: "refmod_ada", strength: 0.25 }, { id: "refmod_ada", strength: 1 }],
          },
          rawAdapterSettings: {},
        },
      },
    });
    await render(context);
    expect(picker()?.textContent).toContain("Ada");
    await click(generate());
    expect(context.createVideoJob.mock.calls.at(-1)[0].refModIds).toEqual([
      { id: "refmod_ada", strength: 0.25 },
    ]);
  });
  // SW-6060 — MiniMax-H3 compositions in the studio.
  describe("MiniMax-H3 compositions (SW-6060)", () => {
    const videoAsset = (id, model) => ({
      id,
      type: "video",
      name: id,
      projectId: "project_1",
      createdAt: "2026-12-01T00:00:00Z",
      file: { width: 1344, height: 768, durationSeconds: 5.1667 },
      recipe: { model, mode: "text_to_video" },
      status: {},
    });

    it("continues an H3 clip with its guide settings, an optional end frame and RefMods", async () => {
      window.localStorage.setItem(
        "sceneworks-studio-video-project_1",
        JSON.stringify({
          mode: "extend_clip",
          model: MINIMAX.id,
          prompt: "The camera keeps moving",
          sourceClipAssetId: "clip_1",
          lastFrameAssetId: "end_1",
          refModIds: [{ id: "refmod_ada", strength: 0.5 }],
          h3MotionAnchorFrames: 39,
          h3TrimOverlap: false,
        }),
      );
      const context = baseContext({ videoModels: [MINIMAX] });
      await render(context);
      expect(container.querySelector('select[aria-label="Motion context frames"]')?.value).toBe("39");
      // The H3 continuation reads no clip-conditioning strength, so none is offered.
      expect(container.textContent).not.toContain("Clip strength");
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        model: "minimax_h3",
        mode: "extend_clip",
        sourceClipAssetId: "clip_1",
        lastFrameAssetId: "end_1",
        sourceAssetId: null,
        refModIds: [{ id: "refmod_ada", strength: 0.5 }],
        advanced: expect.objectContaining({ motionAnchorFrames: 39, trimOverlap: false }),
      });
    });

    it("blocks a composition the shared rule refuses, with its reason", async () => {
      // Audio beside only a zero-strength RefMod has no visual partner (SW-6062: a CONTRIBUTING
      // RefMod pairs with audio on the reference entry; one at strength 0 contributes nothing).
      window.localStorage.setItem(
        "sceneworks-studio-video-project_1",
        JSON.stringify({
          mode: "reference_to_video",
          model: MINIMAX_REF.id,
          prompt: "A cellist",
          referenceAudioAssetIds: ["voice_1"],
          refModIds: [{ id: "refmod_ada", strength: 0 }],
        }),
      );
      const context = baseContext({
        assets: [{ id: "voice_1", type: "audio", name: "voice", projectId: "project_1", status: {} }],
      });
      await render(context);
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("an audio reference must be paired");
    });

    it("pairs audio with a contributing RefMod, judged with the composition that is sent (SW-6062)", async () => {
      const seed = (refModComposition) =>
        window.localStorage.setItem(
          "sceneworks-studio-video-project_1",
          JSON.stringify({
            mode: "reference_to_video",
            model: MINIMAX_REF.id,
            prompt: "A cellist",
            referenceAudioAssetIds: ["voice_1"],
            refModIds: [{ id: "refmod_ada", strength: 1, options: { axis: { axis: "mood", side: "b" } } }],
            refModComposition,
          }),
        );
      const context = baseContext({
        assets: [{ id: "voice_1", type: "audio", name: "voice", projectId: "project_1", status: {} }],
      });
      // The axis points at side B, so the RefMod contributes and pairs with the audio.
      seed({ axes: [{ id: "mood", value: 0.8 }] });
      await render(context);
      expect(container.textContent).not.toContain("an audio reference must be paired");
      expect(generate().disabled).toBe(false);
      await unmountRoot(root, container);
      ({ container, root } = mountRoot());
      // The axis points at side A: the RefMod contributes nothing, so the audio is unpaired.
      seed({ axes: [{ id: "mood", value: -0.8 }] });
      await render(context);
      expect(container.textContent).toContain("an audio reference must be paired");
      expect(generate().disabled).toBe(true);
    });

    it("falls back to the default guide length when a restored one is not on the menu", async () => {
      window.localStorage.setItem(
        "sceneworks-studio-video-project_1",
        JSON.stringify({
          mode: "extend_clip",
          model: MINIMAX.id,
          prompt: "x",
          sourceClipAssetId: "clip_1",
          h3MotionAnchorFrames: 23,
        }),
      );
      const context = baseContext({ videoModels: [MINIMAX] });
      await render(context);
      // An off-menu restored length falls back to the default 22, which fits the shortest clip.
      expect(container.querySelector('select[aria-label="Motion context frames"]')?.value).toBe("22");
      expect(generate().disabled).toBe(false);
    });

    it("sends optional keyframes beside references on the reference entry", async () => {
      window.localStorage.setItem(
        "sceneworks-studio-video-project_1",
        JSON.stringify({
          mode: "reference_to_video",
          model: MINIMAX_REF.id,
          prompt: "A cellist",
          sourceAssetId: "first_1",
          lastFrameAssetId: "last_1",
          referenceAssetIds: ["portrait_1"],
        }),
      );
      const context = baseContext({
        assets: [
          { id: "first_1", type: "image", name: "first", projectId: "project_1", status: {} },
          { id: "last_1", type: "image", name: "last", projectId: "project_1", status: {} },
          { id: "portrait_1", type: "image", name: "portrait", projectId: "project_1", status: {} },
        ],
      });
      await render(context);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        model: "minimax_h3_ref",
        mode: "reference_to_video",
        sourceAssetId: "first_1",
        lastFrameAssetId: "last_1",
        referenceAssetIds: ["portrait_1"],
      });
    });

    it("offers Continue clip on an H3 clip and switches to Extend on that same entry", async () => {
      const context = baseContext({
        videoModels: [MINIMAX, MINIMAX_REF],
        recentVideoAssets: [videoAsset("h3_clip", "minimax_h3_ref"), videoAsset("ltx_clip", "ltx_2_5")],
      });
      await render(context);
      const buttons = [...container.querySelectorAll("button")].filter((b) => b.textContent === "Continue clip");
      expect(buttons).toHaveLength(1);
      await click(buttons[0]);
      expect(modeTab("Extend")?.getAttribute("aria-selected")).toBe("true");
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        model: "minimax_h3_ref",
        mode: "extend_clip",
        sourceClipAssetId: "h3_clip",
        advanced: expect.objectContaining({ motionAnchorFrames: 22, trimOverlap: true }),
      });
    });

    const tieredH3 = {
      ...MINIMAX,
      hasVariantMatrix: true,
      variants: ["q4", "q8"].map((variant) => ({ variant, installState: "installed" })),
    };
    const linkedAsset = (id, sceneOriginAssetId = id) => ({
      ...videoAsset(id, MINIMAX.id),
      displayName: id,
      listView: "summary",
      recipe: { model: MINIMAX.id, mode: "text_to_video", rawAdapterSettings: { minimaxH3Tier: "q8" } },
      h3Continuity: { version: 1, sceneOriginAssetId, tailFrames: 56, hasAudio: true, windowFrames: 192 },
    });
    const linkedRecipe = {
      mode: "extend_clip",
      model: MINIMAX.id,
      prompt: "Continue the shot",
      normalizedSettings: {
        width: 1344, height: 768, duration: 8, fps: 24, sourceClipAssetId: "parent_take",
        h3Continuity: { captureTailFrames: 56, overlapFrames: 39, regenerateFrames: 17, audioHoldFrames: 11 },
      },
      rawAdapterSettings: { h3Continuity: {} },
    };
    const continuityCheckbox = () => [...container.querySelectorAll("label")].find(
      (label) => /Use linked continuation|Save continuity for linked clips/.test(label.textContent),
    )?.querySelector("input");

    it("opts in to saving continuity only after the user requests it", async () => {
      const context = baseContext({ videoModels: [tieredH3] });
      await render(context);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0].advanced).not.toHaveProperty("h3Continuity");
      await click(continuityCheckbox());
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        model: MINIMAX.id, mode: "text_to_video", advanced: { h3Continuity: {} },
      });
    });

    it("continues from a linked take after reopening Studio and can start a new scene", async () => {
      const source = linkedAsset("parent_take", "scene_take");
      const origin = { ...linkedAsset("scene_take"), displayName: "Opening shot" };
      const context = baseContext({ videoModels: [tieredH3], assets: [source, origin], recentVideoAssets: [source] });
      await render(context);
      const continueLinked = [...container.querySelectorAll("button")].find((button) => button.textContent === "Continue linked clip");
      await click(continueLinked);
      expect(container.textContent).toContain("Source take: parent_take");
      expect(container.textContent).toContain("Scene origin: Opening shot");
      await unmountRoot(root, container);
      ({ container, root } = mountRoot());
      await render(context);
      expect(continuityCheckbox().checked).toBe(true);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        mode: "extend_clip",
        sourceClipAssetId: source.id,
        advanced: { h3Continuity: { overlapFrames: 22 } },
      });
      const newScene = [...container.querySelectorAll("button")].find((button) => button.textContent === "Start a new scene");
      await click(newScene);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        mode: "text_to_video", sourceClipAssetId: null, advanced: { h3Continuity: {} },
      });
    });

    it("locks a Recent Assets link to the actual tier and exact source resolution across hydration", async () => {
      const parent = { ...linkedAsset("parent_take"), file: { width: 640, height: 384 } };
      const other = {
        ...linkedAsset("other_take"),
        recipe: { ...parent.recipe, rawAdapterSettings: { minimaxH3Tier: "q4" } },
      };
      window.localStorage.setItem("sceneworks-last-tier", JSON.stringify({ video: { [MINIMAX.id]: "q4" } }));
      const context = baseContext({
        videoModels: [tieredH3],
        assets: [parent, other],
        recentVideoAssets: [parent],
      });
      await render(context, { openTab: false });
      await click([...container.querySelectorAll("button")].find((button) => button.textContent === "Continue linked clip"));
      expect(container.textContent).toContain("Model tier: Q8");
      const resolution = container.querySelector(".settings-field-aspect select");
      expect(resolution?.value).toBe("640x384");
      expect(resolution?.disabled).toBe(true);

      await unmountRoot(root, container);
      ({ container, root } = mountRoot());
      await render({ ...context, assets: [], assetCatalogComplete: false, preferencesHydrated: false }, { openTab: false });
      expect(generate().disabled).toBe(true);
      await render(context, { openTab: false });
      await render({ ...context, selectedAsset: other, selectedAssetId: other.id }, { openTab: false });
      expect(container.textContent).toContain("Source take: parent_take");
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        sourceClipAssetId: parent.id, width: 640, height: 384,
        advanced: { mlxQuantize: 8, h3Continuity: { overlapFrames: 22 } },
      });

      await click(continuityCheckbox());
      expect(container.querySelector('select[aria-label="Quant tier"]')?.value).toBe("q4");
      await render({ ...context, selectedAsset: parent, selectedAssetId: parent.id }, { openTab: false });
      await render({ ...context, selectedAsset: other, selectedAssetId: other.id }, { openTab: false });
      expect(generate().disabled).toBe(false);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0].sourceClipAssetId).toBe(other.id);
      expect(context.createVideoJob.mock.calls.at(-1)[0].advanced).toMatchObject({ mlxQuantize: 4, trimOverlap: true });
      expect(context.createVideoJob.mock.calls.at(-1)[0].advanced).not.toHaveProperty("h3Continuity");
    });

    it("uses the newly picked source's effective tier while linked", async () => {
      const parent = linkedAsset("parent_take");
      const effectiveQ4 = {
        ...linkedAsset("other_take"),
        recipe: { ...parent.recipe, rawAdapterSettings: { minimaxH3Tier: "q4", mlxQuantize: 8 } },
      };
      const context = baseContext({
        videoModels: [tieredH3],
        assets: [parent, effectiveQ4],
        studioLaunch: { id: "pick-new-parent", view: "Video", recipe: linkedRecipe },
      });
      await render(context, { openTab: false });
      const clipPicker = [...container.querySelectorAll(".asset-picker-field")].find(
        (field) => field.querySelector(".asset-picker-label")?.textContent === "Clip to continue",
      );
      await click(clipPicker.querySelector("button"));
      const other = [...document.querySelectorAll(".asset-picker-modal [role=option]")].find(
        (option) => option.textContent.includes("other_take"),
      );
      await click(other);
      await click([...document.querySelectorAll(".asset-picker-modal button")].find(
        (button) => button.textContent === "Use Selection",
      ));
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        sourceClipAssetId: effectiveQ4.id, advanced: { mlxQuantize: 4, h3Continuity: { overlapFrames: 39 } },
      });
    });

    it("blocks instead of substituting an installed tier when the source tier is unavailable", async () => {
      const parent = linkedAsset("parent_take");
      const context = baseContext({
        videoModels: [{ ...tieredH3, variants: [{ variant: "q4", installState: "installed" }] }],
        assets: [parent],
        studioLaunch: { id: "missing-source-tier", view: "Video", recipe: linkedRecipe },
      });
      await render(context, { openTab: false });
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("This linked take requires Q8");
      expect(context.createVideoJob).not.toHaveBeenCalled();
    });

    it("keeps a linked draft active and blocked if its model is missing", async () => {
      const parent = linkedAsset("parent_take");
      const context = baseContext({
        videoModels: [shipped("ltx_2_3")],
        assets: [parent],
        recentVideoAssets: [parent],
      });
      await render(context, { openTab: false });
      await click([...container.querySelectorAll("button")].find((button) => button.textContent === "Continue linked clip"));
      expect(modeTab("Extend")?.getAttribute("aria-selected")).toBe("true");
      expect(continuityCheckbox().checked).toBe(true);
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("Install MiniMax-H3 to continue this take");
      expect(context.createVideoJob).not.toHaveBeenCalled();
      await click(continuityCheckbox());
      expect(container.textContent).not.toContain("Install MiniMax-H3 to continue this take");
    });

    it("replays effective settings and reports exact net duration and independent audio hold", async () => {
      const context = baseContext({
        videoModels: [tieredH3],
        assets: [linkedAsset("parent_take")],
        studioLaunch: { id: "linked-replay", view: "Video", recipe: linkedRecipe },
      });
      await render(context);
      expect(container.textContent).toContain("Render 192 frames (8.00 s). Add 153 frames (6.38 s) when joined.");
      expect(container.textContent).toContain("trim 17 frames from the source tail and 22 from the new clip’s start");
      expect(container.textContent).toContain("Keep 11 frames of source audio");
      await click(generate());
      const request = context.createVideoJob.mock.calls.at(-1)[0];
      expect(request.sourceClipAssetId).toBe("parent_take");
      expect(request.advanced.h3Continuity).toEqual(linkedRecipe.normalizedSettings.h3Continuity);
      expect(request.advanced).not.toHaveProperty("trimOverlap");
      expect(request.advanced).not.toHaveProperty("motionAnchorFrames");
    });

    it("opts in to gentle protection, then resets the scene while keeping linked motion", async () => {
      const parent = linkedAsset("parent_take");
      const context = baseContext({
        videoModels: [tieredH3], assets: [parent], recentVideoAssets: [parent],
      });
      await render(context, { openTab: false });
      await click([...container.querySelectorAll("button")].find((button) => button.textContent === "Continue linked clip"));
      const select = (name) => [...container.querySelectorAll("label")].find(
        (label) => label.firstChild?.textContent === name,
      )?.querySelector("select");
      expect(select("Scene preservation").value).toBe("");
      await act(async () => setSelect(select("Scene preservation"), "gentle"));
      expect(container.textContent).toContain("Recommended when the shot should turn or reframe");
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        sourceClipAssetId: parent.id,
        advanced: { h3Continuity: { captureHeadFrames: 56, protection: { preset: "gentle", scene: "inherit" } } },
      });
      await act(async () => setSelect(select("Scene reference"), "reset"));
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0].advanced.h3Continuity.protection).toMatchObject({
        scene: "reset", front: null, trailing: null,
      });
    });

    it("plays and downloads a published render from the mixed project catalog", async () => {
      const tip = linkedAsset("final_take");
      const output = {
        id: "sequence_movie", type: "render", projectId: "project_1", displayName: "Linked H3 sequence",
        file: { path: "renders/linked sequence.mp4", mimeType: "video/mp4" },
      };
      const context = baseContext({
        videoModels: [tieredH3],
        assets: [videoAsset("unlinked", MINIMAX.id), output, tip],
        recentVideoAssets: [tip],
        jobs: [{
          id: "export_job", type: "timeline_export", projectId: "project_1", status: "completed",
          payload: { h3SequenceTipAssetId: tip.id, audioFeatherSamples: 960 },
          result: { assetIds: [output.id], renderPath: "staged/not-the-catalog-path.mp4" },
        }],
      });
      const preview = vi.spyOn(assetsApi, "h3Sequence").mockResolvedValue({
        plan: {
          width: 1344, height: 768, frameCount: 192, audioSampleCount: 256000,
          takes: [{ assetId: tip.id, videoFrames: [0, 192], audioSamples: [0, 256000], hasAudio: true }],
        },
        descendantAssetIds: [],
      });
      try {
        await render(context, { openTab: false });
        await click([...container.querySelectorAll("button")].find((button) => button.textContent === "Review sequence"));
        expect(preview).toHaveBeenCalledWith("project_1", tip.id, 960, "test-token", expect.anything());
        const panel = container.querySelector('section[aria-label="Review linked takes"]');
        expect([...panel.querySelector("select").options].map((option) => option.value)).toEqual([tip.id]);
        expect(panel.querySelector("a[download]").getAttribute("href")).toContain("/renders/linked%20sequence.mp4");
        await click([...panel.querySelectorAll("button")].find((button) => button.textContent === "Play export"));
        expect(context.setPreviewAsset).toHaveBeenCalledWith(output, [output]);
      } finally {
        preview.mockRestore();
      }
    });

    it("authors a continuous timeline without changing the ordinary duration menu", async () => {
      const context = baseContext({
        videoModels: [tieredH3],
        createVideoJob: vi.fn(async () => ({ id: "long_new" })),
      });
      await render(context, { openTab: false });
      const panel = () => container.querySelector('[aria-label="Continuous video settings"]');
      expect(panel()).toBeTruthy();
      await click(panel().querySelector('input[type="checkbox"]'));
      const totalFrames = [...panel().querySelectorAll("label")].find(
        (label) => label.firstChild.textContent === "Total duration (frames)",
      ).querySelector("input");
      await act(async () => setInput(totalFrames, "482"));
      expect(panel().textContent).toContain("482 frames · 20.083 s at 24 fps · 3 windows");
      const number = [...panel().querySelectorAll("label")].find(
        (label) => label.firstChild.textContent === "Window number",
      ).querySelector("input");
      await act(async () => setInput(number, "3"));
      const stage = [...panel().querySelectorAll("label")].find(
        (label) => label.firstChild.textContent === "Render through",
      ).querySelector("select");
      await act(async () => setSelect(stage, "window"));
      await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Render window preview")));
      const request = context.createVideoJob.mock.calls.at(-1)[0];
      expect(request.duration).toBeUndefined();
      expect(request.advanced.videoWindows).toMatchObject({ totalFrames: 482, pauseAfterWindow: 2, previewOnPause: true });
      expect(request.advanced.h3Continuity).toBeUndefined();
      expect(container.querySelector('[aria-label="Continuous video review"]')).toBeTruthy();

      await click(panel().querySelector('input[type="checkbox"]'));
      await click(generate());
      const ordinary = context.createVideoJob.mock.calls.at(-1)[0];
      expect(ordinary.duration).toBe(tieredH3.defaults.duration);
      expect(ordinary.advanced.videoWindows).toBeUndefined();
    });

    it("restores the exact window directions and seeds from a long-video recipe", async () => {
      const videoWindows = {
        totalFrames: 482, windowFrames: 192, overlapFrames: 39, handoffStep: 2, blend: "cosine",
        blendStrength: 0.8, preserveScene: false, seed: "18446744073709551615",
        windows: [{ window: 1, prompt: "The camera turns left", seed: "9007199254740993" }],
      };
      const context = baseContext({
        videoModels: [tieredH3],
        studioLaunch: {
          id: "video-window-replay", view: "Video", keepSeed: true,
          recipe: { mode: "text_to_video", model: MINIMAX.id, prompt: "A rider in the desert",
            normalizedSettings: { videoWindows, fps: 24 }, rawAdapterSettings: { steps: 4 } },
        },
      });
      await render(context, { openTab: false });
      await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Render continuous video")));
      expect(context.createVideoJob.mock.calls.at(-1)[0].advanced.videoWindows).toEqual(videoWindows);

      const random = vi.spyOn(crypto, "getRandomValues").mockImplementation((values) => {
        values.set([0x40000000, 1]);
        return values;
      });
      try {
        await render({
          ...context,
          studioLaunch: {
            ...context.studioLaunch,
            id: "video-window-variation", keepSeed: false,
            recipe: {
              ...context.studioLaunch.recipe,
              normalizedSettings: { videoWindows: { ...videoWindows, windows: [
                ...videoWindows.windows, { window: 2, seed: "4" },
              ] } },
            },
          },
        }, { openTab: false });
        await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Render continuous video")));
        expect(context.createVideoJob.mock.calls.at(-1)[0].advanced.videoWindows).toEqual({
          ...videoWindows,
          seed: "4611686018427387905",
          windows: [{ window: 1, prompt: "The camera turns left" }],
        });
      } finally {
        random.mockRestore();
      }
    });

    it("reopens and resumes a durable paused attempt after Queue history is cleared", async () => {
      const paused = {
        id: "saved-long-attempt", type: "video_generate", projectId: "project_1", status: "interrupted",
        createdAt: "2026-12-17T05:00:00Z", updatedAt: "2026-12-17T05:02:00Z",
        payload: { model: MINIMAX.id, prompt: "Ice drifting", longVideoRevision: 1, advanced: {
          steps: 4, videoWindows: { totalFrames: 482, pauseAfterWindow: 1, previewOnPause: true },
        } },
        result: { longVideo: { status: "paused", windowCount: 3, previewWindow: 1 } },
      };
      const history = vi.spyOn(projectsApi, "longVideoHistory").mockResolvedValue({ jobs: [paused] });
      const context = baseContext({ videoModels: [tieredH3], jobs: [paused] });
      try {
        await render(context, { openTab: false });
        const openReview = () => click([...container.querySelectorAll('[role="tab"]')].find(
          (button) => button.textContent === "Continuous video",
        ));
        await openReview();
        const preview = () => container.querySelector('video[aria-label="Window 2 preview"]');
        expect(preview()).toBeTruthy();

        await render({ ...context, jobs: [] }, { openTab: false });
        expect(preview()).toBeTruthy();
        await unmountRoot(root, container);
        ({ container, root } = mountRoot());
        await render({ ...context, jobs: [] }, { openTab: false });
        await openReview();
        expect(history).toHaveBeenCalledWith("project_1", "test-token", expect.objectContaining({ signal: expect.anything() }));
        expect(preview().getAttribute("src")).toContain("/api/v1/projects/project_1/long-video/saved-long-attempt/preview");
        const resume = [...container.querySelectorAll("button")].find((button) => button.textContent === "Resume final render");
        await click(resume);
        expect(context.jobAction).toHaveBeenCalledWith(paused, "retry", {
          body: { payloadChanges: { advanced: { steps: 4, videoWindows: { totalFrames: 482 } } } },
        });
      } finally {
        history.mockRestore();
      }
    });

    it("replays protected and end-anchor settings with the recorded asset identity when regenerating a take", async () => {
      const parent = linkedAsset("parent_take");
      const scene = {
        ...linkedAsset("scene_take"),
        h3Continuity: { ...parent.h3Continuity, version: 2, sceneOriginAssetId: "scene_take", hasSceneTail: true, headFrames: 22 },
      };
      const original = {
        ...linkedAsset("old_take"),
        h3Continuity: { ...parent.h3Continuity, parentAssetId: parent.id },
      };
      const protection = {
        preset: "strong", scene: "replace", sceneAssetId: scene.id,
        front: { frame: "origin", startStep: 2 }, trailing: null, contextNoise: 0.25, attention: null,
      };
      const endAnchor = { assetId: scene.id, frames: 22, audioHoldFrames: 5 };
      const context = baseContext({
        videoModels: [tieredH3], assets: [parent, scene, original],
        studioLaunch: {
          id: "protected-replacement", view: "Video", assetId: original.id,
          h3RecipeAssetId: original.id, replaceH3Take: true,
          recipe: {
            ...linkedRecipe,
            normalizedSettings: {
              ...linkedRecipe.normalizedSettings,
              h3Continuity: { ...linkedRecipe.normalizedSettings.h3Continuity, captureHeadFrames: 56, protection, endAnchor },
            },
          },
        },
      });
      await render(context, { openTab: false });
      expect(container.textContent).toContain("Regenerating old_take as a new branch.");
      expect(generate().disabled).toBe(false);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        sourceClipAssetId: parent.id, h3RecipeAssetId: original.id,
        advanced: { h3Continuity: { replacesAssetId: original.id, captureHeadFrames: 56, protection, endAnchor } },
      });
    });

    it("keeps a missing-state replay blocked until the user explicitly chooses ordinary Extend", async () => {
      const context = baseContext({
        videoModels: [tieredH3],
        assets: [videoAsset("parent_take", MINIMAX.id)],
        studioLaunch: { id: "missing-continuity", view: "Video", recipe: linkedRecipe },
      });
      await render(context);
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("Choose a linked take or use ordinary Extend.");
      await click(continuityCheckbox());
      expect(generate().disabled).toBe(false);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        mode: "extend_clip",
        sourceClipAssetId: "parent_take",
        advanced: { motionAnchorFrames: 22, trimOverlap: true },
      });
      expect(context.createVideoJob.mock.calls.at(-1)[0].advanced).not.toHaveProperty("h3Continuity");
    });

    it("continues a portrait clip at the matching portrait geometry, and says so", async () => {
      const portrait = { ...videoAsset("tall_clip", "minimax_h3"), file: { width: 720, height: 1280, durationSeconds: 5.1667 } };
      const context = baseContext({
        videoModels: [MINIMAX, MINIMAX_REF],
        assets: [portrait],
        recentVideoAssets: [portrait],
      });
      await render(context);
      const button = [...container.querySelectorAll("button")].find((b) => b.textContent === "Continue clip");
      await click(button);
      expect(container.textContent).toContain("Resolution set to 768x1344 to match the clip (720x1280).");
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        model: "minimax_h3",
        mode: "extend_clip",
        sourceClipAssetId: "tall_clip",
        width: 768,
        height: 1344,
      });
    });

    it("blocks a continuation whose clip aspect does not match the render, with the shared reason", async () => {
      const portrait = { ...videoAsset("tall_clip", "minimax_h3"), file: { width: 720, height: 1280 } };
      window.localStorage.setItem(
        "sceneworks-studio-video-project_1",
        JSON.stringify({
          mode: "extend_clip",
          model: MINIMAX.id,
          prompt: "x",
          sourceClipAssetId: "tall_clip",
          resolution: "1344x768",
        }),
      );
      const context = baseContext({ videoModels: [MINIMAX], assets: [portrait] });
      await render(context);
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("would reframe at the seam");
    });

    it("restores a continuation's guide settings from a recipe", async () => {
      const context = baseContext({
        videoModels: [MINIMAX],
        studioLaunch: {
          id: "replay-continuation",
          view: "Video",
          recipe: {
            mode: "extend_clip",
            model: "minimax_h3",
            prompt: "Onward",
            normalizedSettings: { width: 1344, height: 768, duration: 5.1667, sourceClipAssetId: "clip_9" },
            rawAdapterSettings: { motionAnchorFrames: 5, trimOverlap: false },
          },
        },
      });
      await render(context);
      await click(generate());
      expect(context.createVideoJob.mock.calls.at(-1)[0]).toMatchObject({
        mode: "extend_clip",
        sourceClipAssetId: "clip_9",
        advanced: expect.objectContaining({ motionAnchorFrames: 5, trimOverlap: false }),
      });
    });
  });

  describe("LTX-2.3 linked and continuous video", () => {
    const model = {
      ...shipped("ltx_2_3"),
      hasVariantMatrix: true,
      variants: ["q4", "q8"].map((variant) => ({ variant, installState: "installed" })),
    };
    const fullAssets = new Map();
    let loadAsset;
    beforeEach(() => {
      fullAssets.clear();
      loadAsset = vi.spyOn(assetsApi, "item").mockImplementation(async (_project, id) => fullAssets.get(id));
    });
    afterEach(() => loadAsset.mockRestore());

    const take = (id, hasAudio = true, adapterStack = []) => {
      const summary = {
        id, listView: "summary", type: "video", projectId: "project_1", displayName: id,
        file: { width: 384, height: 256, duration: 65 / 24, path: `video/${id}.mp4` },
        recipe: { model: model.id, mode: "text_to_video", rawAdapterSettings: { ltx23Tier: "q8" } },
        ltxContinuity: { version: 1, fps: 24, startFrame: 0, sceneOriginAssetId: id,
          windowFrames: 65, tailFrames: 49, headFrames: 25, hasAudio, digest: id },
      };
      fullAssets.set(id, { ...summary, listView: undefined, recipe: { ...summary.recipe, loras: adapterStack } });
      return summary;
    };
    const installedAdapter = (id, name) => ({
      id, name, installState: "installed", loraType: "style", family: "ltx-video",
      compatibility: { families: ["ltx-video"], generation: "2.3" },
    });
    const first = installedAdapter("first", "First saved LoRA");
    const second = installedAdapter("second", "Second saved LoRA");
    const stale = installedAdapter("stale", "Unrelated draft LoRA");
    const savedStack = [{ id: second.id, name: second.name, weight: 0.42 }, { id: first.id, name: first.name, weight: -0.25 }];
    const button = (label) => [...container.querySelectorAll("button")].find((node) => node.textContent.trim() === label);
    const generateContinuous = () => [...container.querySelectorAll(".studio-generate")].find((node) => node.textContent.startsWith("Render continuous video"));
    const field = (label) => [...container.querySelectorAll("label")].find((node) => node.firstChild.textContent.trim() === label);
    const check = (label) => [...container.querySelectorAll("label")].find((node) => node.textContent.trim() === label)?.querySelector("input[type=checkbox]");
    const continuous = () => container.querySelector('[aria-label="Continuous video settings"]');
    const renderRequest = async (context, control = generate()) => {
      expect(control?.disabled, container.querySelector(".studio-generate")?.closest("form")?.querySelector("[role=alert]")?.textContent).toBe(false);
      await click(control);
      return context.createVideoJob.mock.calls.at(-1)[0];
    };

    it.each(["macos", "linux"])("uses a silent summary's exact geometry, rate and tier after reopening on %s", async (platform) => {
      const parent = take("LTX parent", false);
      const other = take("LTX alternate");
      const context = baseContext({
        videoModels: [model], assets: [parent, other], recentVideoAssets: [parent],
        macCapabilities: { platform, macGatingActive: platform === "macos", candleGatingActive: platform === "linux" },
      });
      window.localStorage.setItem("sceneworks-last-tier", JSON.stringify({ video: { [model.id]: "q4" } }));
      await render(context, { openTab: false });
      await click(button("Continue linked clip"));
      await unmountRoot(root, container);
      ({ container, root } = mountRoot());
      await render({ ...context, assets: [], assetCatalogComplete: false }, { openTab: false });
      expect(generate().disabled).toBe(true);
      await render(context, { openTab: false });
      await render({ ...context, selectedAsset: other, selectedAssetId: other.id }, { openTab: false });
      expect(container.textContent).toContain("Source take: LTX parent");
      expect(container.textContent).toContain("Model tier: Q8");
      expect(container.textContent).toContain("The source has no saved audio.");
      expect(field("Motion overlap").querySelector("select").value).toBe("25");
      const request = await renderRequest(context);
      expect(request).toMatchObject({
        mode: "extend_clip", model: model.id, width: 384, height: 256, fps: 24, sourceClipAssetId: parent.id,
        advanced: { mlxQuantize: 8, ltxContinuity: { overlapFrames: 25, audioHoldFrames: 0 } },
      });
      expect(request.advanced).not.toHaveProperty("h3Continuity");
      expect(request.advanced).not.toHaveProperty("noAudio");

      expect(check("Mute generated audio")).toBeTruthy();
      await click(check("Mute generated audio"));
      expect((await renderRequest(context)).advanced).toMatchObject({ noAudio: true, ltxContinuity: { audioHoldFrames: 0 } });

      await click(check("Use linked continuation"));
      const ordinary = await renderRequest(context);
      expect(ordinary.fps).toBe(25);
      expect(ordinary.advanced).not.toHaveProperty("ltxContinuity");
      if (platform === "macos") expect(ordinary.advanced.mlxQuantize).toBe(4);
      else expect(ordinary.advanced).not.toHaveProperty("mlxQuantize");
    });

    it.each([
      ["saved", savedStack],
      ["empty", []],
    ])("locks the source's %s LoRA stack and restores the ordinary draft on exit", async (_name, adapterStack) => {
      const parent = take("locked-parent", true, adapterStack);
      const context = baseContext({
        videoModels: [model], assets: [parent], recentVideoAssets: [parent], loras: [first, second, stale],
      });
      window.localStorage.setItem("sceneworks-studio-video-project_1", JSON.stringify({
        model: model.id, mode: "text_to_video", selectedLoraIds: [stale.id, first.id],
        loraWeights: { [stale.id]: 0.55, [first.id]: 0.7 }, prompt: "An authored prompt",
      }));

      let finishLoading;
      const loaded = new Promise((resolve) => { finishLoading = resolve; });
      loadAsset.mockReturnValueOnce(loaded);
      await render(context, { openTab: false });
      await click(button("Review sequence"));
      await click(button("Continue from this take"));
      expect(loadAsset).toHaveBeenCalledWith("project_1", parent.id, "test-token", expect.objectContaining({ signal: expect.anything() }));
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("Loading the source take’s saved adapters");
      await act(async () => finishLoading(fullAssets.get(parent.id)));
      await click([...container.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent.startsWith("Character & LoRAs")));
      const locked = container.querySelector('[aria-label="Source take LoRAs"]');
      expect(locked?.querySelector("input[type=range], button")).toBeNull();
      if (adapterStack.length) {
        expect([...locked.querySelectorAll("li")].map((row) => row.textContent)).toEqual([
          "Second saved LoRA · weight 0.42", "First saved LoRA · weight -0.25",
        ]);
      } else {
        expect(locked.textContent).toContain("The source take used no LoRAs.");
      }

      await act(async () => {
        const prompt = container.querySelector("textarea");
        const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
        setter.call(prompt, "A newly authored continuation");
        prompt.dispatchEvent(new window.Event("input", { bubbles: true }));
      });
      const linked = await renderRequest(context);
      expect(linked.prompt).toBe("A newly authored continuation");
      expect(linked.loras.map(({ id, weight }) => ({ id, weight }))).toEqual(adapterStack.map(({ id, weight }) => ({ id, weight })));
      await click(check("Use linked continuation"));
      const ordinary = await renderRequest(context);
      expect(ordinary.loras.map(({ id, weight }) => ({ id, weight }))).toEqual([
        { id: stale.id, weight: 0.55 }, { id: first.id, weight: 0.7 },
      ]);
    });

    it("blocks linked rendering until the source's recorded adapters are installed", async () => {
      const parent = take("restore-parent", true, savedStack);
      const context = baseContext({ videoModels: [model], assets: [parent], recentVideoAssets: [parent], loras: [first] });
      await render(context, { openTab: false });
      await click(button("Continue linked clip"));
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("Restore the source take’s installed LoRAs in Character & LoRAs: Second saved LoRA");
      await render({ ...context, loras: [first, second] }, { openTab: false });
      expect((await renderRequest(context)).loras.map(({ id }) => id)).toEqual([second.id, first.id]);
    });

    it("explains scene and end anchor order or weight mismatches and lets the user clear them", async () => {
      const parent = take("adapted-parent", true, savedStack);
      const scene = take("scene-order-mismatch", true, [...savedStack].reverse());
      const end = take("end-weight-mismatch", true, [{ ...savedStack[0], weight: 0.5 }, savedStack[1]]);
      const context = baseContext({
        videoModels: [model], assets: [parent, scene, end], loras: [first, second],
        studioLaunch: {
          id: "anchors-with-incompatible-loras", view: "Video",
          recipe: { model: model.id, mode: "extend_clip", prompt: "Match the scene",
            normalizedSettings: { duration: 6, sourceClipAssetId: parent.id, ltxContinuity: {
              overlapFrames: 25, scene: { source: "replace", assetId: scene.id, strength: 0.25 },
              endAnchor: { assetId: end.id, frames: 17 },
            } } },
        },
      });
      await render(context, { openTab: false });
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("The scene take used a different LoRA stack");
      await act(async () => setSelect(field("Scene reference").querySelector("select"), "inherit"));
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("The end anchor take used a different LoRA stack");
      await act(async () => setSelect(field("End anchor take").querySelector("select"), ""));
      expect(await renderRequest(context)).toMatchObject({ sourceClipAssetId: parent.id });
    });

    it("clears the hidden scene strength when saving an unlinked take as its own scene", async () => {
      const savedScene = take("Existing scene");
      const scene = { ...savedScene, file: { ...savedScene.file, width: 768, height: 512 } };
      const context = baseContext({
        videoModels: [model], assets: [scene],
        studioLaunch: {
          id: "standalone-scene-roundtrip", view: "Video",
          recipe: { model: model.id, mode: "text_to_video", prompt: "An empty observatory",
            normalizedSettings: { width: 768, height: 512, fps: 24, duration: 6, ltxContinuity: { captureHeadFrames: 25 } },
            rawAdapterSettings: { ltx23Tier: "q8" },
          },
        },
      });
      await render(context, { openTab: false });
      const reference = () => field("Scene reference").querySelector("select");
      await act(async () => setSelect(reference(), "replace"));
      await act(async () => setSelect(field("Saved scene take").querySelector("select"), scene.id));
      await act(async () => setInput(field("Scene strength").querySelector("input"), "0.6"));
      expect((await renderRequest(context)).advanced.ltxContinuity.scene).toEqual({
        source: "replace", assetId: scene.id, strength: 0.6,
      });

      await act(async () => setSelect(reference(), "inherit"));
      expect(field("Scene strength")).toBeUndefined();
      expect((await renderRequest(context)).advanced.ltxContinuity.scene).toEqual({ source: "inherit", strength: 0 });

      await act(async () => setSelect(reference(), "replace"));
      expect(field("Scene strength").querySelector("input").value).toBe("0.25");
      await act(async () => setSelect(field("Saved scene take").querySelector("select"), scene.id));
      expect((await renderRequest(context)).advanced.ltxContinuity.scene).toEqual({
        source: "replace", assetId: scene.id, strength: 0.25,
      });
    });

    it.each(["macos", "linux"])("offers mute only for effective %s routes, including recipe replay", async (platform) => {
      const mlx = platform === "macos";
      const context = baseContext({ videoModels: [model],
        macCapabilities: { platform, macGatingActive: mlx, candleGatingActive: !mlx },
        studioLaunch: {
          id: "replay-muted-portable", view: "Video",
          recipe: { model: model.id, mode: "text_to_video", prompt: "A light breeze", rawAdapterSettings: { noAudio: true } },
        },
      });

      await render(context, { openTab: false });
      expect(Boolean(check("Mute generated audio"))).toBe(mlx);
      const ordinary = await renderRequest(context);
      expect(ordinary.advanced.noAudio).toBe(mlx ? true : undefined);
      expect(ordinary.advanced).not.toHaveProperty("ltxContinuity");

      await click(check("Save continuity for linked clips"));
      expect(check("Mute generated audio")?.checked).toBe(true);
      expect(await renderRequest(context)).toMatchObject({
        model: model.id, mode: "text_to_video", sourceClipAssetId: null,
        advanced: { ltxContinuity: { captureHeadFrames: 25 }, noAudio: true },
      });

      await click(check("Save continuity for linked clips"));
      await click(check("Continuous video"));
      expect(check("Mute generated audio")?.checked).toBe(true);
      const windows = await renderRequest(context, generateContinuous());
      expect(windows.advanced.noAudio).toBe(true);
      expect(windows.advanced.videoWindows).toBeTruthy();
    });

    it("explains a 64-frame continuous guide and accepts the same guide with 65 measured frames", async () => {
      const adapter = { ...installedAdapter("guide-lora", "Installed guide LoRA"), conditioningRole: "ic_lora" };
      const guide = take("Motion guide");
      const guideWithFrames = (frameCount) => ({ ...guide, file: { ...guide.file, frameCount } });
      const context = baseContext({
        videoModels: [model], assets: [guideWithFrames(64)], loras: [adapter],
        studioLaunch: {
          id: "continuous-guide", view: "Video",
          recipe: { model: model.id, mode: "text_to_video", prompt: "Follow the movement",
            loras: [{ id: adapter.id, weight: 1 }],
            normalizedSettings: { sourceClipAssetIds: [guide.id], fps: 25,
              videoWindows: { totalFrames: 1027, windowFrames: 361, overlapFrames: 25 } } },
        },
      });
      await render(context, { openTab: false });
      expect(generateContinuous().disabled).toBe(true);
      expect(container.textContent).toContain("Motion guide has 64 frames. Trim it to 57 frames or choose a guide with 65 frames");
      await render({ ...context, assets: [guideWithFrames(65)] }, { openTab: false });
      expect(await renderRequest(context, generateContinuous())).toMatchObject({
        sourceClipAssetIds: [guide.id], advanced: { videoWindows: { totalFrames: 1027 } },
      });

      await act(async () => setInput(field("Total duration (frames)").querySelector("input"), "64"));
      expect(generateContinuous().disabled).toBe(true);
      expect(container.textContent).toContain("Motion guide has 65 frames. Trim it to 57 frames");
    });

    it.each([
      { platform: "linux", linked: true, blocked: true },
      { platform: "linux", linked: false, blocked: true },
      { platform: "macos", linked: true, blocked: false },
      { platform: "macos", linked: false, blocked: false },
      { platform: "observe", linked: true, blocked: false },
    ])("validates a known off-grid continuity guide on $platform (linked=$linked)", async ({ platform, linked, blocked }) => {
      const adapter = { ...installedAdapter("carry-guide-lora", "Carry guide LoRA"), conditioningRole: "ic_lora" };
      const loras = [{ id: adapter.id, weight: 1 }];
      const parent = take("Guide motion parent", true, loras);
      const guide = take("Carry guide clip");
      const guideWithFrames = (frameCount) => ({ ...guide, file: { ...guide.file, frameCount } });
      const context = baseContext({
        videoModels: [model], assets: [parent, guideWithFrames(64)], loras: [adapter],
        macCapabilities: { platform, macGatingActive: platform === "macos", candleGatingActive: platform === "linux" },
        studioLaunch: {
          id: "carry-guide-grid", view: "Video",
          recipe: { model: model.id, mode: linked ? "extend_clip" : "text_to_video", prompt: "Frame the guide", loras,
            normalizedSettings: {
              sourceClipAssetId: linked ? parent.id : null, sourceClipAssetIds: [guide.id], duration: 6, ltxContinuity: {},
            } },
        },
      });
      await render(context, { openTab: false });
      expect(generate().disabled).toBe(blocked);
      if (blocked) {
        expect(container.textContent).toContain("Carry guide clip has 64 frames. Trim it to 57 frames or choose a guide with 65 frames for LTX-2.3 continuity on Candle.");
        await render({ ...context, assets: [parent, guideWithFrames(undefined)] }, { openTab: false });
        expect(generate().disabled).toBe(false);
        await render({ ...context, assets: [parent, guideWithFrames(65)] }, { openTab: false });
      }
      expect(await renderRequest(context)).toMatchObject({
        sourceClipAssetIds: [guide.id], advanced: { ltxContinuity: expect.any(Object) },
      });
    });

    it("keeps an ordinary Candle Extend available for a decoded source with 64 frames", async () => {
      const guide = take("Legacy source");
      const context = baseContext({
        videoModels: [model], assets: [{ ...guide, file: { ...guide.file, frameCount: 64 } }],
        macCapabilities: { platform: "linux", macGatingActive: false, candleGatingActive: true },
        studioLaunch: {
          id: "legacy-guide-grid", view: "Video",
          recipe: { model: model.id, mode: "extend_clip", prompt: "Continue driving",
            normalizedSettings: { sourceClipAssetId: guide.id, duration: 6 } },
        },
      });
      await render(context, { openTab: false });
      const request = await renderRequest(context);
      expect(request.sourceClipAssetId).toBe(guide.id);
      expect(request.advanced).not.toHaveProperty("ltxContinuity");
    });

    it("replays and regenerates a branch with saved scene and end inputs, then resets appearance independently", async () => {
      const parent = take("parent");
      const scene = take("scene");
      const end = take("end");
      const target = { ...take("earlier branch"), ltxContinuity: { ...take("earlier branch").ltxContinuity, parentAssetId: parent.id } };
      const ltxContinuity = {
        captureTailFrames: 49, captureHeadFrames: 25, overlapFrames: 25, regenerateFrames: 8, audioHoldFrames: 12,
        scene: { source: "replace", assetId: scene.id, strength: 0.25 },
        endAnchor: { assetId: end.id, frames: 17, audioHoldFrames: 8 },
      };
      const context = baseContext({
        videoModels: [model], assets: [parent, scene, end, target],
        studioLaunch: {
          id: "replace-ltx", view: "Video", assetId: target.id, ltxRecipeAssetId: target.id, replaceLtxTake: true,
          recipe: { model: model.id, mode: "extend_clip", prompt: "A car pulls away",
            normalizedSettings: { duration: 6, sourceClipAssetId: parent.id, ltxContinuity } },
        },
      });
      await render(context, { openTab: false });
      expect(field("Scene strength").querySelector("input").value).toBe("0.25");
      expect(field("End hold (frames)").querySelector("select").value).toBe("17");
      expect(await renderRequest(context)).toMatchObject({
        ltxRecipeAssetId: target.id, sourceClipAssetId: parent.id, advanced: {
          ltxContinuity: { ...ltxContinuity, replacesAssetId: target.id },
        },
      });
      await act(async () => setSelect(field("Scene reference").querySelector("select"), "reset"));
      const reset = await renderRequest(context);
      expect(reset).not.toHaveProperty("ltxRecipeAssetId");
      expect(reset.sourceClipAssetId).toBe(parent.id);
      expect(reset.advanced.ltxContinuity.scene).toEqual({ source: "reset", strength: 0 });
    });

    it("keeps the continuous draft bound to LTX-2.3 across a model change and restores legacy controls on exit", async () => {
      const newer = shipped("ltx_2_5");
      const context = baseContext({ videoModels: [model, newer] });
      await render(context, { openTab: false });
      await click(check("Continuous video"));
      await act(async () => setInput(field("Total duration (frames)").querySelector("input"), "1027"));
      await act(async () => setSelect([...container.querySelectorAll("select")].find((node) => [...node.options].some((option) => option.textContent === "24 fps")), "24"));
      expect(continuous().textContent).toContain("1,027 frames · 42.792 s at 24 fps · 3 windows");
      expect(continuous().textContent).toContain("2,054,000 audio samples at 48 kHz");
      expect(check("Preserve the opening scene at handoff")).toBeUndefined();
      expect(field("Window length").querySelector("select").value).toBe("361");
      expect(field("Window overlap").querySelector("select").value).toBe("25");
      await act(async () => setSelect(field("Render through").querySelector("select"), "blend"));
      await act(async () => setInput(field("Pause after blended steps").querySelector("input"), "7"));
      expect(await renderRequest(context, generateContinuous())).toMatchObject({
        model: model.id, fps: 24, advanced: { videoWindows: { totalFrames: 1027, windowFrames: 361, overlapFrames: 25, pauseAfterBlendStep: 7 } },
      });
      expect(context.createVideoJob.mock.calls.at(-1)[0]).not.toHaveProperty("duration");

      await act(async () => setSelect(container.querySelector(".settings-field-model select"), newer.id));
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("Restore the model used for this continuous video draft");
      expect(field("Total duration (frames)")).toBeUndefined();
      await click(check("Continuous video"));
      const ordinary = await renderRequest(context);
      expect(ordinary.model).toBe(newer.id);
      expect(ordinary.advanced).not.toHaveProperty("videoWindows");
      expect(ordinary.advanced).not.toHaveProperty("ltxContinuity");
    });

    it("requires an IC-LoRA for an additional decoded guide and leaves a bare link usable", async () => {
      const parent = take("parent");
      const guide = take("guide");
      const context = baseContext({
        videoModels: [model], assets: [parent, guide],
        studioLaunch: {
          id: "replay-decoded-guide", view: "Video",
          recipe: { model: model.id, mode: "extend_clip", prompt: "Keep driving",
            normalizedSettings: { duration: 6, sourceClipAssetId: parent.id, sourceClipAssetIds: [guide.id],
              ltxContinuity: { overlapFrames: 25 } } },
        },
      });
      await render(context, { openTab: false });
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("Decoded clip guides need a compatible IC-LoRA");
      const picker = [...container.querySelectorAll(".asset-picker-field")].find((node) => node.textContent.includes("Decoded clip guides"));
      await click(picker.querySelector("button.asset-picker-clear"));
      expect(await renderRequest(context)).toMatchObject({
        sourceClipAssetId: parent.id, sourceClipAssetIds: [], advanced: { ltxContinuity: { overlapFrames: 25 } },
      });
    });
  });

});
