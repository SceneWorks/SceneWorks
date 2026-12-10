import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { createHelpShell } from "../testUtils/helpIconTarget.jsx";

vi.mock("../api.js", async (importOriginal) => ({ ...(await importOriginal()), apiFetch: vi.fn(async () => ({})) }));

import { AppContext } from "../context/AppContext.js";
import { SimpleUiContext } from "./SimpleUiContext.js";
import { createStudioStateStore } from "./useStudioState.js";
import { SimpleVideoStudio } from "./SimpleVideoStudio.jsx";

// SW-7500: on the Simple Video screen the help icon follows the open Refine panel, else the mode
// tab, to the Simple UI sections of the video-studio topic.
const LTX = {
  id: "ltx_2_3",
  name: "LTX 2.3",
  type: "video",
  family: "ltx-video",
  capabilities: ["image_to_video", "text_to_video"],
  defaults: { duration: 6, resolution: "768x512", fps: 25 },
  limits: { resolutions: ["768x512"], durations: [6] },
  installState: "installed",
  usable: true,
  ui: {},
};

function appContext(overrides = {}) {
  return {
    activeProject: { id: "project-1", name: "Default" },
    assets: [],
    recentImageAssets: [],
    videoModels: [LTX],
    loras: [],
    jobs: [],
    videoLocalJobs: [],
    createVideoJob: vi.fn(),
    rememberLocalGenerationJob: vi.fn(),
    refinePrompt: vi.fn(),
    createModelDownloadJob: vi.fn(),
    ...overrides,
  };
}

const simpleUi = () => ({
  breakpoint: "desktop",
  goTo: vi.fn(),
  openSheet: vi.fn(),
  closeSheet: vi.fn(),
  openGuide: vi.fn(),
  openPreview: vi.fn(),
  toast: vi.fn(),
  openInAdvanced: vi.fn(),
  uiLocked: false,
  dismissedJobIds: new Set(),
  dismissJob: vi.fn(),
  studioState: createStudioStateStore(),
});

const byText = (root, selector, text) => [...root.querySelectorAll(selector)].find((node) => node.textContent.replace(/\u00a0/g, " ").trim().startsWith(text));

describe("Simple Video help icon (SW-7500)", () => {
  let container;
  let root;
  let shell;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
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
      root.render(
        <HelpShell>
          <AppContext.Provider value={value}>
            <SimpleUiContext.Provider value={simpleUi()}><SimpleVideoStudio /></SimpleUiContext.Provider>
          </AppContext.Provider>
        </HelpShell>,
      );
    });
    await act(async () => {});
  }
  const target = () => shell.iconTarget("simple", "video");

  it("follows the mode tab and the Refine panel", async () => {
    await render(appContext());
    expect(target()).toEqual({ topic: "video-studio", anchor: "simple-text--video" });

    await click(byText(container, '[role="tab"]', "Image → Video"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "simple-image--video" });
    // Image → Video without a start frame says so and links to its section.
    expect(byText(container, ".su-empty a.help-link", "Learn more").getAttribute("href")).toBe("#help/video-studio/simple-image--video");

    await click(byText(container, "button", "Refine"));
    expect(target()).toEqual({ topic: "video-studio", anchor: "rewrite-prompt" });
  });

  it("links the missing model to its section", async () => {
    await render(appContext({ videoModels: [] }));
    const link = byText(container, "a.help-link", "How to add a video model");
    await click(link);
    expect(shell.opened).toEqual([{ topic: "video-studio", anchor: "video-studio-needs-a-video-model" }]);
  });
});
