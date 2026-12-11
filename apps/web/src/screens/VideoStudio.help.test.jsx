import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { waitForLazyScreenImports } from "../components/LazyScreen.jsx";
import { createHelpShell } from "../testUtils/helpIconTarget.jsx";

vi.mock("../api.js", async (importOriginal) => ({ ...(await importOriginal()), apiFetch: vi.fn(async () => ({})) }));
vi.mock("../hooks/usePortableFeedback.js", () => ({ usePortableFeedback: vi.fn(() => ({ state: "valid" })) }));

import { AppContext } from "../context/AppContext.js";
import { VideoStudio } from "./VideoStudio.jsx";
import { VideoUpscalePanel } from "./VideoUpscalePanel.jsx";

// SW-7500: the help icon follows Video Studio's sub-views (open Refine card, Upscale video view,
// open settings tab, mode) to the matching section of the video-studio topic.
const LTX = {
  id: "ltx_2_3",
  name: "LTX 2.3",
  type: "video",
  family: "ltx-video",
  capabilities: ["image_to_video", "text_to_video", "first_last_frame"],
  defaults: { duration: 6, resolution: "768x512", fps: 25 },
  limits: {},
  quantization: {},
  loraCompatibility: {},
  ui: {},
};

function context(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    createVideoJob: vi.fn(),
    createPreset: vi.fn(),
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
    videoModels: [LTX],
    ...overrides,
  };
}

const saveStudio = (state) => window.localStorage.setItem("sceneworks-studio-video-project_1", JSON.stringify(state));
const byText = (root, selector, text) => [...root.querySelectorAll(selector)].find((node) => node.textContent.trim().startsWith(text));

describe("Video Studio help icon (SW-7500)", () => {
  let container;
  let root;
  let shell;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    window.localStorage.setItem("sceneworks-studio-video-project_1", JSON.stringify({ mode: "text_to_video", model: "ltx_2_3" }));
    ({ container, root } = mountRoot());
    shell = createHelpShell();
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(value) {
    const { HelpShell } = shell;
    await act(async () => {
      root.render(<HelpShell><AppContext.Provider value={value}><VideoStudio /></AppContext.Provider></HelpShell>);
    });
    await act(async () => {});
  }
  const target = () => shell.iconTarget("advanced", "Video");

  it("follows the open settings tab, then the mode, then Refine and Upscale video", async () => {
    await render(context());
    expect(target()).toEqual({ topic: "video-studio", anchor: "model--output" });

    await click(byText(container, '.studio-settings-tablist [role="tab"]', "Sampling"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "sampling" });

    // Choosing the open tab again closes the strip; the mode decides.
    await click(byText(container, '.studio-settings-tablist [role="tab"]', "Sampling"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "text--video" });

    await click(byText(container, '.studio-mode-tabs [role="tab"]', "Image → Video"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "image--video" });

    await click(byText(container, "button", "Refine"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "refine" });
    await click(byText(container, "button", "Refine"));

    await click(byText(container, '[aria-label="Results view"] [role="tab"]', "Upscale video"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "upscale-video" });
  });

  // SW-7505: the Prompt guide dialog's own help button resolves to its section.
  it("opens the Prompt guide section while the Prompt guide dialog is open", async () => {
    await render(context());
    await click(byText(container, "button", "Prompt guide"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "prompt-guide" });
    await act(async () => waitForLazyScreenImports());
    const close = [...document.body.querySelectorAll('[role="dialog"] button')].find((node) => node.textContent.trim() === "Close");
    await click(close);
    expect(target()).toEqual({ topic: "video-studio", anchor: "model--output" });
  });

  it("links the empty batch and the missing-model gate to their sections", async () => {
    await render(context());
    const batchLink = byText(container, ".empty-panel a.help-link", "How to make a clip");
    expect(batchLink.getAttribute("href")).toBe("#help/video-studio/make-a-clip");

    await render(context({ videoModels: [] }));
    const gateLink = byText(container, "a.help-link", "Which model do I need?");
    expect(gateLink.getAttribute("href")).toBe("#help/video-studio/video-studio-needs-a-video-model");
    await click(gateLink);
    expect(shell.opened).toEqual([{ topic: "video-studio", anchor: "video-studio-needs-a-video-model" }]);
  });

  it("reports the Replace person comparison while it shows, and which view is picked", async () => {
    saveStudio({ mode: "text_to_video", model: "ltx_2_3", settingsTab: null });
    const replacement = { id: "rep", projectId: "project_1", type: "video", displayName: "Replacement", recipe: { mode: "replace_person" }, lineage: { sourceClipAssetId: "src" }, status: {} };
    const source = { id: "src", projectId: "project_1", type: "video", displayName: "Source", status: {} };
    await render(context({ assets: [source, replacement], recentVideoAssets: [replacement] }));
    expect(shell.subViews("advanced", "Video")).toEqual(["comparison=side_by_side", "mode=text_to_video"]);
    expect(target()).toEqual({ topic: "video-studio", anchor: "side-by-side-and-ab" });

    await click(byText(container, '[aria-label="Comparison mode"] button', "A/B"));
    expect(shell.subViews("advanced", "Video")).toEqual(["comparison=ab", "mode=text_to_video"]);

    // Without the source clip there is no comparison panel, so nothing is reported for it.
    await render(context({ assets: [replacement], recentVideoAssets: [replacement] }));
    expect(shell.subViews("advanced", "Video")).toEqual(["mode=text_to_video"]);
  });

  it("does not report a RefMods tab the selected model cannot show", async () => {
    saveStudio({ mode: "text_to_video", model: "ltx_2_3", settingsTab: "refmods" });
    await render(context());
    expect(shell.subViews("advanced", "Video")).toEqual(["mode=text_to_video"]);
    expect(target()).toEqual({ topic: "video-studio", anchor: "text--video" });
  });

  it("links the Replace person readiness notice and empty selection frame", async () => {
    saveStudio({ mode: "replace_person", model: "ltx_2_3" });
    const model = { ...LTX, capabilities: [...LTX.capabilities, "replace_person"] };
    await render(context({ videoModels: [model], personReadiness: { detect: { ready: false } } }));
    expect(byText(container, ".guidance-strip.warning a.help-link", "Learn more").getAttribute("href")).toBe("#help/video-studio/replace-person");
    expect(byText(container, ".empty-panel a.help-link", "Learn more").getAttribute("href")).toBe("#help/video-studio/analyze-source");
  });

  it("links the Upscale video platform notice", async () => {
    const { HelpShell } = shell;
    await act(async () => {
      root.render(<HelpShell><VideoUpscalePanel macCapabilities={{ macGatingActive: true, features: { videoUpscale: { supported: false } } }} /></HelpShell>);
    });
    expect(byText(container, ".mac-feature-block a.help-link", "Learn more").getAttribute("href")).toBe("#help/video-studio/upscale-video");
  });
});
