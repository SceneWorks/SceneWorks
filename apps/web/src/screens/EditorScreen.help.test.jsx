import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { createHelpShell } from "../testUtils/helpIconTarget.jsx";

const { apiFetchMock } = vi.hoisted(() => ({ apiFetchMock: vi.fn() }));
vi.mock("../api.js", async (importOriginal) => ({ ...(await importOriginal()), apiFetch: apiFetchMock }));

import { AppContext } from "../context/AppContext.js";
import { FilmPlanning } from "../components/editor/FilmPlanning.jsx";
import { FilmReview } from "../components/editor/FilmReview.jsx";
import { MediaBin } from "../components/editor/MediaBin.jsx";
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

  // E4: Back from Help restores the Film mode and step, and the timeline hydrating after the
  // editor mounts again does not switch it to Timeline.
  it("keeps the Film mode and step restored from Help while the timeline loads", async () => {
    await render(context());
    await click(byText(container, '[aria-label="Editor mode"] button', "Film"));
    await act(async () => {});
    await click(byText(container, '[aria-label="Film workspace views"] [role="tab"]', "References"));
    shell.leaveForHelp();
    const { HelpShell } = shell;
    await act(async () => root.render(<HelpShell />));

    const selectedMode = () => container.querySelector('[aria-label="Editor mode"] button[aria-pressed="true"]')?.textContent.trim();
    const selectedStep = () => container.querySelector('[aria-label="Film workspace views"] [role="tab"][aria-selected="true"]')?.textContent.trim();
    await render(context({ activeTimeline: null, timelines: [] }));
    expect(selectedMode()).toBe("Film");
    expect(selectedStep()).toMatch(/^References/);
    await render(context());
    expect(selectedMode()).toBe("Film");
    expect(selectedStep()).toMatch(/^References/);
    expect(target()).toEqual({ topic: "video-editor", anchor: "references" });
  });

  // SW-7505: the Guides dialog's own help button resolves to its section.
  it("opens the Guides section while the Guides dialog is open", async () => {
    await render(context());
    await click(byText(container, "button", "Guides"));
    expect(target()).toEqual({ topic: "video-editor", anchor: "guides" });
    const close = [...document.body.querySelectorAll('[role="dialog"] button')].find((node) => node.textContent.trim() === "Close");
    await click(close);
    expect(target()).toEqual({ topic: "video-editor", anchor: "timeline-mode" });
  });

  it("reports nothing without a project, and links the empty state to workspaces", async () => {
    await render(context({ activeProject: null }));
    expect(shell.subViews("advanced", "Editor")).toEqual([]);
    expect(target()).toEqual({ topic: "video-editor", anchor: null });
    expect(byText(container, "a.help-link", "About workspaces").getAttribute("href")).toBe("#help/workspaces");
  });

  it("opens Starting out from the Film start screen, and links the empty Timeline", async () => {
    await render(context({ activeTimeline: null, timelines: [] }));
    expect(shell.subViews("advanced", "Editor")).toEqual(["step=start", "mode=film"]);
    expect(target()).toEqual({ topic: "video-editor", anchor: "starting-out" });
    const start = byText(container, ".ve-film-start a.help-link", "Learn more");
    expect(start.getAttribute("href")).toBe("#help/video-editor/starting-out");
    await click(start);
    expect(shell.opened).toEqual([{ topic: "video-editor", anchor: "starting-out" }]);

    await click(byText(container, '[aria-label="Editor mode"] button', "Timeline"));
    expect(target()).toEqual({ topic: "video-editor", anchor: "timeline-mode" });
    expect(byText(container, ".empty-panel a.help-link", "Learn more").getAttribute("href")).toBe("#help/video-editor/timeline-mode");
  });

  it("links the empty media bin, the empty Review step and the missing Qwen planner", async () => {
    const { HelpShell } = shell;
    await act(async () => {
      root.render(
        <HelpShell>
          <MediaBin assets={[]} />
          <FilmReview draft={film} onChange={vi.fn()} projectId="proj_1" refreshTimelines={vi.fn()} setNotice={vi.fn()} setSelectedTimelineId={vi.fn()} token="" />
          <FilmPlanning availability={{ providers: [] }} draft={{ planning: { provider: "native" }, productionPlan: { model: { id: "video" } } }} onChange={vi.fn()} onInstall={vi.fn()} />
        </HelpShell>,
      );
    });
    await act(async () => {});
    expect(byText(container, ".ve-bin-empty a.help-link", "Learn more").getAttribute("href")).toBe("#help/video-editor/media-bin");
    const review = [...container.querySelectorAll("p")].find((node) => node.textContent.startsWith("Render a shot to review takes."));
    expect(review.querySelector("a.help-link").getAttribute("href")).toBe("#help/video-editor/review");
    expect(byText(container, "a.help-link", "About the Qwen3.8-27B planner").getAttribute("href")).toBe("#help/film-editor-guide/native-qwen38-27b");
  });
});
