// SW-7523 — Normalized Attention Guidance in the Advanced Video Studio.
//
// The control is offered from the selected model's DECLARED capability (`model.nag`, the
// provider's `NagCapability` projected into the catalog), never from a model-id list. The fixtures
// are the shipped catalog entries; the capability objects added to them are the ones the Candle
// routes declare in config/engine-capabilities/sga/candle-cuda.json.
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppContext } from "../context/AppContext.js";
import { withoutInfoTips } from "../components/InfoTip.jsx";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";
import { recipeFromWorkflowShare } from "../workflowShare.js";
import { VideoStudio } from "./VideoStudio.jsx";

vi.mock("../api.js", async (importOriginal) => ({
  ...await importOriginal(),
  apiFetch: vi.fn(async () => ({})),
}));

const catalogPath = resolve(dirname(fileURLToPath(import.meta.url)), "../testUtils/catalogBaseline/candidate-catalog.json");
const catalog = JSON.parse(readFileSync(catalogPath, "utf8")).models;
const installed = (id) => ({ ...catalog.find((entry) => entry.id === id), installState: "installed", usable: true });
// LTX-2.3 has no guidance axis; its route declares CFG off as the default (`ltx_2_3_distilled`).
// The capability is the shipped catalog's own per-mode declaration (`nagModes`).
const ltx = installed("ltx_2_3");
const h3 = installed("minimax_h3");
// Wan 2.2 T2V A14B guides with CFG 4 by default; Lightning's 4-step recipe runs CFG off.
const wan = installed("wan_2_2_t2v_14b");
// The same model as served without a declared capability: no control.
const { nag: _wanNag, nagModes: _wanNagModes, ...wanWithoutNag } = wan;
// LTX-2.5 declares NAG per transformer variant (`nagVariants`, from the export's
// `checkpoint_variants`): the distilled checkpoint declares it, the dev checkpoint does not.
const ltx25 = installed("ltx_2_5");
const customNag = { negativePrompt: "flicker, warped hands", phi: 6.25, tau: 0.01, alpha: 0.125 };

function baseContext(videoModels = [ltx]) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    createPersonDetectionJob: vi.fn(),
    createPersonTrackJob: vi.fn(),
    createVideoJob: vi.fn(async () => ({ id: "job-nag" })),
    createPreset: vi.fn(async (payload) => payload),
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
    videoModels,
  };
}

function setTextarea(element, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
  setter.call(element, value);
  element.dispatchEvent(new window.Event("input", { bubbles: true }));
}

describe("Video Studio NAG (SW-7523)", () => {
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

  const openSettingsTab = async (label) => {
    const tab = [...container.querySelectorAll('.studio-settings-tablist [role="tab"]')].find((node) =>
      node.textContent.includes(label),
    );
    if (tab && tab.getAttribute("aria-selected") !== "true") await click(tab);
  };

  async function render(context, tab = "Sampling") {
    await act(async () => root.render(
      <AppContext.Provider value={context}>
        <VideoStudio />
      </AppContext.Provider>,
    ));
    await openSettingsTab(tab);
  }

  const field = (name) => [...container.querySelectorAll("label")].find(
    (label) => withoutInfoTips(label.firstChild).trim() === name,
  )?.querySelector("input, select, textarea");
  const nagGroup = () => container.querySelector('[role="group"][aria-label="Normalized Attention Guidance"]');
  const nagToggle = () => nagGroup()?.querySelector('input[type="checkbox"]');
  const lightningToggle = () => [...container.querySelectorAll('input[type="checkbox"]')]
    .find((input) => input.closest("label")?.textContent.includes("Lightning"));
  const setNumber = (name, value) => act(async () => setInput(field(name), value));
  const setNegative = (name, value) => act(async () => setTextarea(field(name), value));
  const button = (name) => [...container.querySelectorAll("button")].find((item) => item.textContent.trim() === name);
  const renderButton = () => [...container.querySelectorAll("button")].find((item) => item.textContent.startsWith("Render clip"));
  const submit = () => click(renderButton());
  const latestRequest = (context) => context.createVideoJob.mock.calls.at(-1)[0];

  it("reads the shipped per-mode capabilities the server validates against", () => {
    expect(ltx.nagModes.text_to_video).toMatchObject({ defaultGuidance: 1, cfgOffGuidance: 1 });
    expect(wan.nagModes.text_to_video).toMatchObject({ defaultGuidance: 4, cfgOffGuidance: 1 });
    expect(wanWithoutNag).not.toHaveProperty("nag");
    expect(wanWithoutNag).not.toHaveProperty("nagModes");
  });

  it("offers NAG from the declared capability and sends the image wire object", async () => {
    const context = baseContext();
    await render(context);
    expect(nagGroup()).toBeTruthy();
    expect(nagToggle().checked).toBe(false);
    await submit();
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");

    await click(nagToggle());
    expect(field("Phi").value).toBe("4.0");
    expect(field("Tau").value).toBe("2.5");
    expect(field("Alpha").value).toBe("0.25");
    expect(renderButton().disabled).toBe(true);
    expect(container.textContent).toContain("Enter a NAG negative prompt.");
    await setNegative("NAG negative prompt", "watermark");
    await submit();
    expect(latestRequest(context)).toMatchObject({
      model: ltx.id,
      negativePrompt: "",
      advanced: { nag: { negativePrompt: "watermark", phi: 4, tau: 2.5, alpha: 0.25 } },
    });
    expect(latestRequest(context).advanced).not.toHaveProperty("guidanceScale");

    // Phi 0 is the exact bypass: nothing NAG-shaped rides the request.
    await setNumber("Phi", "0");
    await submit();
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
  });

  it("hides the control on a model without a declared capability and explains a restored one", async () => {
    await render(baseContext([wanWithoutNag]));
    expect(field("Guidance")).toBeTruthy();
    expect(nagGroup()).toBeNull();

    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    window.localStorage.setItem("sceneworks-studio-video-project_1", JSON.stringify({
      model: wanWithoutNag.id,
      nag: { enabled: true, negativePrompt: "watermark", phi: "4", tau: "2.5", alpha: "0.25" },
    }));
    const context = baseContext([wanWithoutNag]);
    await render(context);
    expect(nagToggle().checked).toBe(true);
    expect(nagGroup().textContent).toContain("This model does not offer NAG.");
    expect(renderButton().disabled).toBe(true);
    expect(container.textContent).toContain("NAG is unavailable");
    await click(nagToggle());
    expect(nagGroup()).toBeNull();
    await submit();
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
  });

  it("follows the selected checkpoint variant's declared capability", async () => {
    expect(ltx25.nagVariants).toMatchObject({ field: "transformerVariant", default: "distilled" });
    expect(ltx25.nagVariants.variants.distilled.nagModes.text_to_video).toMatchObject({ defaultGuidance: 1, cfgOffGuidance: 1 });
    expect(ltx25.nagVariants.variants.dev).toEqual({});

    const context = baseContext([ltx25]);
    await render(context);
    const variantPicker = () => container.querySelector('select[aria-label="LTX-2.5 transformer"]');
    expect(variantPicker().value).toBe("distilled");
    expect(nagToggle().disabled).toBe(false);
    await click(nagToggle());
    await setNegative("NAG negative prompt", "watermark");
    await submit();
    expect(latestRequest(context).advanced).toMatchObject({ transformerVariant: "distilled", nag: { negativePrompt: "watermark" } });

    // The dev checkpoint declares no NAG: the restored draft stays visible, disabled-with-reason,
    // and blocks the render until NAG is turned off.
    await act(async () => setSelect(variantPicker(), "dev"));
    expect(nagGroup().textContent).toContain("NAG is not available with the selected checkpoint variant (dev).");
    expect(renderButton().disabled).toBe(true);
    expect(container.textContent).toContain("Turn NAG off or select a variant that supports it.");
    await click(nagToggle());
    expect(nagToggle().disabled).toBe(true);
    await submit();
    expect(latestRequest(context).advanced).toMatchObject({ transformerVariant: "dev" });
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");

    // Back on distilled the control is offered again.
    await act(async () => setSelect(variantPicker(), "distilled"));
    expect(nagToggle().disabled).toBe(false);
  });

  it("requires CFG off, counts Lightning as CFG off and keeps the ordinary negative draft", async () => {
    const context = baseContext([wan]);
    await render(context);
    await setNegative("Negative prompt", "my CFG draft");
    await click(nagToggle());
    await setNegative("NAG negative prompt", "watermark");
    // Lightning (on by default) runs the CFG-off 4-step recipe, so NAG is valid without a Guidance.
    // The server judges a blank Guidance by the mode's declared default (CFG on), so the request
    // carries the CFG-off value the Lightning sampler runs anyway.
    expect(lightningToggle().checked).toBe(true);
    expect(field("Negative prompt")).toBeUndefined();
    await submit();
    expect(latestRequest(context)).toMatchObject({
      negativePrompt: "",
      advanced: { lightning: true, guidanceScale: 1, nag: { negativePrompt: "watermark" } },
    });

    await click(lightningToggle());
    expect(renderButton().disabled).toBe(true);
    expect(container.textContent).toContain("NAG requires CFG off. Set all active guidance values to 1");
    await setNumber("Guidance", "1");
    await submit();
    expect(latestRequest(context)).toMatchObject({
      negativePrompt: "",
      advanced: { lightning: false, guidanceScale: 1, nag: { negativePrompt: "watermark", phi: 4 } },
    });

    await click(nagToggle());
    expect(field("Negative prompt").value).toBe("my CFG draft");
    await submit();
    expect(latestRequest(context).negativePrompt).toBe("my CFG draft");
    expect(latestRequest(context).advanced).not.toHaveProperty("nag");
  });

  it("restores the NAG draft, presets and old presets", async () => {
    const context = baseContext();
    await render(context);
    await click(nagToggle());
    await setNegative("NAG negative prompt", customNag.negativePrompt);
    for (const [name, value] of [["Phi", "6.25"], ["Tau", "0.01"], ["Alpha", "0.125"]]) {
      await setNumber(name, value);
    }

    // The workspace snapshot keeps the draft across a remount.
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render(context);
    expect(nagToggle().checked).toBe(true);
    await submit();
    expect(latestRequest(context).advanced.nag).toEqual(customNag);

    await openSettingsTab("Style");
    await act(async () => setInput(container.querySelector('input[aria-label="Preset name"]'), "NAG clip preset"));
    await click(button("Save as preset"));
    await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")]
      .find((item) => item.textContent.includes("This project")));
    const saved = context.createPreset.mock.calls[0][0];
    expect(saved.defaults.nag).toEqual(customNag);

    // A preset saved before NAG existed turns it off; the NAG preset turns it back on.
    const old = { ...saved, id: "old-video-preset", name: "Old clip preset", defaults: { mode: "text_to_video" } };
    await render({ ...context, presets: [saved, old] }, "Style");
    await click(button("Old clip preset"));
    await openSettingsTab("Sampling");
    expect(nagToggle().checked).toBe(false);

    await openSettingsTab("Style");
    await click(button("NAG clip preset"));
    await openSettingsTab("Sampling");
    expect(nagToggle().checked).toBe(true);
    expect(field("Tau").value).toBe("0.01");
    await submit();
    expect(latestRequest(context).advanced.nag).toEqual(customNag);
  });

  it("replays a recipe and an imported video workflow with their NAG settings", async () => {
    const context = baseContext();
    const recipe = {
      model: ltx.id,
      mode: "text_to_video",
      prompt: "a lighthouse at dusk",
      normalizedSettings: {},
      rawAdapterSettings: { nag: { ...customNag, tau: Math.fround(customNag.tau) } },
    };
    await render({ ...context, studioLaunch: { id: "replay-nag", view: "Video", recipe } });
    expect(nagToggle().checked).toBe(true);
    expect(field("Tau").value).toBe("0.01");
    await submit();
    expect(latestRequest(context).advanced.nag).toEqual(customNag);

    // A recipe without NAG replays with NAG off rather than keeping the form's.
    await render({ ...context, studioLaunch: { id: "replay-plain", view: "Video", recipe: { ...recipe, rawAdapterSettings: {} } } });
    expect(nagToggle().checked).toBe(false);

    const envelope = {
      schemaVersion: 1,
      sceneworksWorkflow: "video",
      mode: "text_to_video",
      model: ltx.id,
      prompt: "a lighthouse at dusk",
      loras: [],
      inputs: [],
      advanced: {
        nag: customNag,
        nagExecutionReport: { phi: 6.25, tau: 0.01, alpha: 0.125, activeSteps: 8, totalSteps: 8 },
      },
    };
    const report = { model: { state: "resolved", catalogId: ltx.id }, loras: [], styles: [], inputs: [], runnable: true };
    const shared = recipeFromWorkflowShare(envelope, report, { models: [ltx] });
    expect(shared.rawAdapterSettings.nag).toEqual(customNag);
    expect(shared.rawAdapterSettings).not.toHaveProperty("nagExecutionReport");
    await render({ ...context, studioLaunch: { id: "shared-nag", view: "Video", recipe: shared } });
    expect(nagToggle().checked).toBe(true);
    await submit();
    expect(latestRequest(context).advanced.nag).toEqual(customNag);
  });

  it.each([{ model: ltx, neutralAxis: "Phi" }, { model: h3, neutralAxis: "Alpha" }])(
    "refuses active NAG on $model.id continuous video and preserves its draft after a neutral $neutralAxis",
    async ({ model, neutralAxis }) => {
      const videoWindows = { totalFrames: 720, seed: "18446744073709551615" };
      const context = baseContext([model]);
      await render({ ...context, studioLaunch: {
        id: "continuous-nag", view: "Video", keepSeed: true,
        recipe: { model: model.id, mode: "text_to_video", prompt: "A boat crosses the lake",
          normalizedSettings: { fps: 24, videoWindows }, rawAdapterSettings: { nag: customNag } },
      } });
      const generate = () => container.querySelector(".studio-generate");
      expect(generate().textContent).toContain("Render continuous video");
      expect(generate().disabled).toBe(true);
      expect(container.textContent).toContain("Turn off NAG to generate Continuous video.");
      await act(async () => generate().closest("form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true })));
      expect(context.createVideoJob).not.toHaveBeenCalled();

      await setNumber(neutralAxis, "0");
      expect(generate().disabled).toBe(false);
      await click(generate());
      expect(latestRequest(context).advanced.videoWindows).toEqual(videoWindows);
      expect(latestRequest(context).advanced).not.toHaveProperty("nag");
      expect(field("NAG negative prompt").value).toBe(customNag.negativePrompt);

      await openSettingsTab("Model & output");
      await click([...container.querySelectorAll('input[type="checkbox"]')].find(
        (input) => input.closest("label")?.textContent.trim() === "Continuous video",
      ));
      await openSettingsTab("Sampling");
      await setNumber(neutralAxis, neutralAxis === "Phi" ? String(customNag.phi) : String(customNag.alpha));
      expect(renderButton().disabled).toBe(false);
      await submit();
      expect(latestRequest(context).advanced.nag).toEqual(customNag);
      expect(latestRequest(context).advanced).not.toHaveProperty("videoWindows");
    },
  );

  const tiered = (model) => ({
    ...model, hasVariantMatrix: true, variants: [{ variant: "q4", installState: "installed" }],
  });
  const linkedParent = (model) => {
    const id = `${model.id}-parent`;
    const h3Parent = model.id === h3.id;
    return {
      id, projectId: "project_1", type: "video", displayName: "Saved source take",
      file: { width: 640, height: 384, path: "video/parent.mp4" },
      recipe: { model: model.id, loras: [], rawAdapterSettings: h3Parent ? { minimaxH3Tier: "q4" } : { ltx23Tier: "q4" } },
      ...(h3Parent
        ? { h3Continuity: { version: 2, sceneOriginAssetId: id, windowFrames: 192, tailFrames: 56, hasSceneTail: true, hasAudio: true } }
        : { ltxContinuity: { version: 1, sceneOriginAssetId: id, windowFrames: 145, tailFrames: 49, startFrame: 0, fps: 24, hasAudio: true } }),
    };
  };

  it.each([
    { description: "selective scene attention", protection: { preset: "gentle", attention: { balance: 1.25 } },
      refusal: "Turn off NAG or disable selective scene attention to render this take." },
    { description: "a trailing anchor selected by the strong preset", protection: { preset: "strong" } },
    { description: "a front anchor and context noise", protection: { preset: "gentle", contextNoise: 0.125 } },
    { description: "a strong preset with trailing explicitly off and neutral attention",
      protection: { preset: "strong", trailing: null, attention: { balance: 1 } } },
  ])("validates active NAG with MiniMax-H3 linked continuity and $description", async ({ protection, refusal }) => {
    const parent = linkedParent(h3);
    const h3Continuity = { overlapFrames: 22, protection };
    const context = baseContext([tiered(h3)]);
    await render({ ...context, assets: [parent], studioLaunch: {
      id: "h3-linked-nag", view: "Video",
      recipe: { model: h3.id, mode: "extend_clip", prompt: "Continue the shot",
        normalizedSettings: { duration: 8, fps: 24, sourceClipAssetId: parent.id, h3Continuity },
        rawAdapterSettings: { nag: customNag } },
    } });
    expect(renderButton().disabled).toBe(Boolean(refusal));
    if (refusal) {
      expect(container.textContent).toContain(refusal);
      await setNumber("Alpha", "0");
    }
    expect(renderButton().disabled).toBe(false);
    expect([...renderButton().form.querySelectorAll(":invalid")].map((element) => element.outerHTML)).toEqual([]);
    await submit();
    expect(latestRequest(context).advanced.h3Continuity).toEqual(h3Continuity);
    expect(latestRequest(context).advanced.nag).toEqual(refusal ? undefined : customNag);
  });

  it("keeps active NAG on an LTX-2.3 linked replay", async () => {
    const parent = linkedParent(ltx);
    const ltxContinuity = { overlapFrames: 25 };
    const context = baseContext([tiered(ltx)]);
    await render({ ...context, assets: [parent], studioLaunch: {
      id: "ltx-linked-nag", view: "Video",
      recipe: { model: ltx.id, mode: "extend_clip", prompt: "Continue the shot",
        normalizedSettings: { duration: 6, fps: 24, sourceClipAssetId: parent.id, ltxContinuity },
        rawAdapterSettings: { nag: customNag } },
    } });
    expect(renderButton().disabled).toBe(false);
    await submit();
    expect(latestRequest(context).advanced).toMatchObject({ ltxContinuity, nag: customNag });
  });

});
