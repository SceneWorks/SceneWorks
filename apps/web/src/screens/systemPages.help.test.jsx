// SW-7504 — the System pages report their sub-views to the help icon, and the icon target
// follows them: Queue opens "Move to top" while jobs are ticked and "Project" while the Project
// filter shows one workspace; Generation Stats opens "Run detail" while a run's detail shows.
// Resolved against the real docs/help corpus, as the Help screen does. Also pins the help links on
// the empty states and warnings of Queue, Generation Stats, Settings and Simple Queue.

import React, { act, useState } from "react";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppContext } from "../context/AppContext.js";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { readHelpTopicFiles } from "../help/helpTopicFiles.js";
import { externalGuideFiles } from "../help/externalGuides.js";
import { reportedSubViews } from "../help/useHelpSubView.js";
import { buildHelpCorpus } from "../help/topicFormat.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { QueueScreen } from "./QueueScreen.jsx";
import { DeviceTab } from "./settings/DeviceTab.jsx";
import { ServerTab } from "./settings/ServerTab.jsx";
import { SettingsTab } from "./settings/SettingsTab.jsx";
import { NO_WORKER_CONNECTED } from "../deviceSummary.js";
import { SimpleQueue } from "../simple/SimpleQueue.jsx";
import { SimpleUiContext } from "../simple/SimpleUiContext.js";

const feed = vi.hoisted(() => ({ rows: [] }));
vi.mock("../hooks/useGenerationMetrics.js", () => ({
  useGenerationMetrics: () => ({ rows: feed.rows, loading: false, error: "", refresh: () => {} }),
}));
globalThis.ResizeObserver ||= class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
const { StatsScreen } = await import("./StatsScreen.jsx");

const HELP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../docs/help");
const corpus = buildHelpCorpus([
  ...readHelpTopicFiles(HELP_ROOT),
  ...externalGuideFiles(resolve(HELP_ROOT, ".."), HELP_ROOT).files,
]);
const topics = new Map(corpus.topics.map((topic) => [topic.id, topic]));

let root, container, shell;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); vi.restoreAllMocks(); });

function Shell({ children }) {
  shell = useHelpActions(() => {});
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}
// Where the help icon would land for `page`: the sub-views reported now, resolved like Help does.
const iconTarget = (page) => resolveHelpTarget(
  { contexts: corpus.contexts, topics },
  { mode: "advanced", page, subView: reportedSubViews({ mode: "advanced", page, reports: [...shell.reports] }) },
);

describe("Queue sub-views", () => {
  const job = { id: "job-1", type: "image_generate", status: "queued", createdAt: "2026-12-10T10:00:00Z", payload: {} };
  let setProjectFilter;
  function Queue() {
    const [projectFilter, setFilter] = useState("all");
    setProjectFilter = setFilter;
    const value = {
      filteredJobs: [job], jobs: [job], gpuOptions: ["auto"], requestedGpu: "auto", setRequestedGpu: () => {},
      projectFilter, setProjectFilter: setFilter, projects: [{ id: "p1", name: "One" }],
      visibleWorkers: [], workersById: new Map(), models: [], assets: [], jobAction: () => {},
      prioritizeJobs: async () => true,
    };
    return <AppContext.Provider value={value}><QueueScreen /></AppContext.Provider>;
  }

  it("opens Move to top while jobs are selected, Project while filtered, else the topic top", async () => {
    await act(async () => root.render(<Shell><Queue /></Shell>));
    expect(iconTarget("Queue")).toEqual({ topic: "queue", anchor: null });

    await click(container.querySelector(".queue-job-selection input[type=checkbox]"));
    expect(iconTarget("Queue")).toEqual({ topic: "queue", anchor: "move-to-top" });

    await act(async () => setProjectFilter("p1"));
    // Both are active; the selection is the more specific facet.
    expect(iconTarget("Queue")).toEqual({ topic: "queue", anchor: "move-to-top" });
    await click(container.querySelector(".queue-job-selection input[type=checkbox]"));
    expect(iconTarget("Queue")).toEqual({ topic: "queue", anchor: "project" });

    await act(async () => setProjectFilter("all"));
    expect(iconTarget("Queue")).toEqual({ topic: "queue", anchor: null });
  });

  it("links its empty states to their sections", async () => {
    await act(async () => root.render(
      <Shell>
        <AppContext.Provider value={{
          filteredJobs: [], jobs: [], gpuOptions: ["auto"], requestedGpu: "auto", setRequestedGpu: () => {},
          projectFilter: "all", setProjectFilter: () => {}, projects: [], visibleWorkers: [], assets: [],
        }}>
          <QueueScreen />
        </AppContext.Provider>
      </Shell>,
    ));
    const hrefs = [...container.querySelectorAll("a.help-link")].map((link) => link.getAttribute("href"));
    expect(hrefs).toEqual(["#help/queue/gpu-workers", "#help/queue/project"]);
  });
});

const helpHrefs = () => [...container.querySelectorAll("a.help-link")].map((link) => link.getAttribute("href"));

describe("Settings and Simple Queue help links", () => {
  it("links an empty credential list to Service credentials", async () => {
    await act(async () => root.render(
      <SettingsTab DesktopUpdatesGroup={() => null} SCHEME_OPTIONS={[["bearer", "Bearer header"]]} credentials={[]} />,
    ));
    expect(container.textContent).toContain("No credentials saved.");
    expect(helpHrefs()).toEqual(["#help/settings/service-credentials"]);
  });

  it("links the Device tab's no-worker and unreadable-memory messages", async () => {
    await act(async () => root.render(
      <DeviceTab
        device={{ engine: "Detecting…", gpu: NO_WORKER_CONNECTED }}
        gpu={{ platform: "linux" }}
        cudaGpuMemory={false}
        macGpuMemory={false}
        visibleWorkers={[]}
      />,
    ));
    expect(container.textContent).toContain("GPU memory target unavailable");
    expect(helpHrefs()).toEqual(["#help/settings/this-machine", "#help/settings/memory-target"]);
  });

  it("links the Server tab's missing LAN address to Server", async () => {
    await act(async () => root.render(
      <ServerTab remote={{ enabled: false, passwordSet: false, minimumPasswordLength: 8 }} remotePassword="" remotePasswordCandidate={() => null} remotePort="7860" />,
    ));
    expect(container.textContent).toContain("LAN address");
    expect(helpHrefs()).toEqual(["#help/settings/server"]);
  });

  it("links the empty Simple Queue to its Simple UI section", async () => {
    await act(async () => root.render(
      <AppContext.Provider value={{ jobs: [] }}>
        <SimpleUiContext.Provider value={{ toast: () => {} }}>
          <SimpleQueue />
        </SimpleUiContext.Provider>
      </AppContext.Provider>,
    ));
    expect(container.textContent).toContain("Nothing in the queue.");
    expect(helpHrefs()).toEqual(["#help/queue/simple-ui"]);
  });
});

describe("Generation Stats sub-views", () => {
  beforeEach(() => {
    feed.rows = [{ jobId: "run-1", type: "image_generate", status: "completed", createdAt: "2026-12-10T10:00:00Z", metrics: { model: "m", steps: 20 } }];
  });

  it("opens Run detail while a run's detail shows and the topic top once it closes", async () => {
    await act(async () => root.render(<Shell><AppContext.Provider value={{ token: "t" }}><StatsScreen /></AppContext.Provider></Shell>));
    expect(iconTarget("Stats")).toEqual({ topic: "generation-stats", anchor: null });

    await click(container.querySelector(".stats-table tbody tr"));
    expect(container.querySelector(".stats-detail")).not.toBeNull();
    expect(iconTarget("Stats")).toEqual({ topic: "generation-stats", anchor: "run-detail" });

    await click(container.querySelector(".stats-detail-close"));
    expect(iconTarget("Stats")).toEqual({ topic: "generation-stats", anchor: null });
  });

  it("links the empty table to the run table section", async () => {
    feed.rows = [];
    await act(async () => root.render(<Shell><AppContext.Provider value={{ token: "t" }}><StatsScreen /></AppContext.Provider></Shell>));
    const hrefs = [...container.querySelectorAll("a.help-link")].map((link) => link.getAttribute("href"));
    expect(hrefs).toEqual(["#help/generation-stats/charts", "#help/generation-stats/charts", "#help/generation-stats/run-table"]);
  });
});
