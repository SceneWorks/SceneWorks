import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { createHelpShell } from "../testUtils/helpIconTarget.jsx";

const { apiFetchMock } = vi.hoisted(() => ({ apiFetchMock: vi.fn() }));
vi.mock("../api.js", async (importOriginal) => ({ ...(await importOriginal()), apiFetch: apiFetchMock }));

import { AppContext } from "../context/AppContext.js";
import { EditorScreen } from "./EditorScreen.jsx";

// SW-7500: the help icon follows the Video Editor's mode and, in Film mode, the workflow step.
const timeline = { id: "tl_1", name: "Main", aspectRatio: "16:9", fps: 30, width: 1280, height: 720, tracks: [{ id: "track_main", name: "Main", items: [] }] };
const film = {
  schemaVersion: 1,
  id: "film_1",
  projectId: "proj_1",
  revision: 1,
  title: "First film",
  originalScript: "",
  brief: "",
  structuredBrief: { synopsis: "", styleNotes: "", targetTotalSeconds: 30, beats: [], dialogue: [] },
  planning: { provider: "prompt_refiner", thinkingMode: "disabled", refinePrompts: false },
  productionPlan: {
    schemaVersion: 3, id: "film_1", version: 1, title: "First film", synopsis: "",
    model: { id: "minimax_h3", tier: "q4", fps: 24, resolution: "576x320" },
    limits: { maxRunSeconds: 3600, maxShotSeconds: 2700, maxAttemptsPerShot: 1, maxMemoryGb: 96 },
    sound: {},
    shots: [],
  },
  referencePack: { schemaVersion: 1, id: "film_1-references", version: 1, description: "", references: [], sound: [] },
  reviewPlan: { schemaVersion: 1, questions: [] },
  createdAt: "2026-09-16T00:00:00Z",
  updatedAt: "2026-09-16T00:00:00Z",
};

function context(overrides = {}) {
  return {
    activeProject: { id: "proj_1", name: "Proj" },
    token: "",
    activeTimeline: timeline,
    mediaAssets: [],
    timelines: [timeline],
    selectedTimelineId: "tl_1",
    setSelectedTimelineId: vi.fn(),
    setActiveTimeline: vi.fn(),
    setPreviewAsset: vi.fn(),
    sendAssetToImage: vi.fn(),
    sendAssetToVideo: vi.fn(),
    createTimeline: vi.fn(),
    extractTimelineFrame: vi.fn(),
    exportTimeline: vi.fn(),
    queueTimelineVideoJob: vi.fn(),
    saveTimeline: vi.fn(),
    refreshTimelines: vi.fn(),
    isActiveTimelineDirty: () => false,
    ...overrides,
  };
}

const byText = (root, selector, text) => [...root.querySelectorAll(selector)].find((node) => node.textContent.trim().startsWith(text));

describe("Video Editor help icon (SW-7500)", () => {
  let container;
  let root;
  let shell;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
    shell = createHelpShell();
    apiFetchMock.mockReset();
    apiFetchMock.mockImplementation(async (path) => {
      if (path === "/api/v1/projects/proj_1/films") return [film];
      if (path.endsWith("/film-runs")) return [];
      if (path.endsWith("/planners")) return { providers: [] };
      if (path.endsWith("/planning")) return null;
      return {};
    });
  });

  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function render(value) {
    const { HelpShell } = shell;
    await act(async () => {
      root.render(<HelpShell><AppContext.Provider value={value}><EditorScreen /></AppContext.Provider></HelpShell>);
    });
    await act(async () => {});
  }
  const target = () => shell.iconTarget("advanced", "Editor");

  it("opens Timeline mode, then the Film step the editor shows", async () => {
    await render(context());
    expect(target()).toEqual({ topic: "video-editor", anchor: "timeline-mode" });

    await click(byText(container, '[aria-label="Editor mode"] button', "Film"));
    await act(async () => {});
    expect(target()).toEqual({ topic: "video-editor", anchor: "script" });

    await click(byText(container, '[aria-label="Film workspace views"] [role="tab"]', "References"));
    expect(target()).toEqual({ topic: "video-editor", anchor: "references" });

    await click(byText(container, '[aria-label="Editor mode"] button', "Timeline"));
    expect(target()).toEqual({ topic: "video-editor", anchor: "timeline-mode" });
  });

  it("links the empty states to their sections", async () => {
    await render(context({ activeProject: null }));
    expect(byText(container, "a.help-link", "About workspaces").getAttribute("href")).toBe("#help/workspaces");

    await render(context({ activeTimeline: null, timelines: [] }));
    expect(target()).toEqual({ topic: "video-editor", anchor: "film-mode" });
    const start = byText(container, "a.help-link", "Learn more");
    expect(start.getAttribute("href")).toBe("#help/video-editor/starting-out");
    await click(start);
    expect(shell.opened).toEqual([{ topic: "video-editor", anchor: "starting-out" }]);
  });
});
