// The dropped-workflow offer loads on its first request (SW-7470). Its code arriving late must not
// cost what the lazy panel boundary used to give: a chunk that fails to load (stale asset hashes
// after a redeploy) shows the "could not be loaded / Try again" notice instead of dropping the
// request, and a panel that fails to render stays inside its boundary instead of replacing the app.
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const hostLoad = vi.hoisted(() => ({ fail: false, imports: 0 }));
vi.mock("./components/WorkflowDropHost.jsx", async (importOriginal) => {
  hostLoad.imports += 1;
  if (hostLoad.fail) throw new TypeError("Failed to fetch dynamically imported module");
  return importOriginal();
});
const panel = vi.hoisted(() => ({ throws: false }));
vi.mock("./components/WorkflowDropPanel.jsx", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    WorkflowDropPanel: (props) => {
      if (panel.throws) throw new Error("panel render failed");
      return <actual.WorkflowDropPanel {...props} />;
    },
  };
});

import { App } from "./main.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { resetStartupTimingForTests } from "./startupTiming.js";
import { useWorkflowDropRequests } from "./hooks/useWorkflowDropRequests.js";

const PNG_HEAD = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

const INSPECT_BODY = {
  status: "workflow",
  workflow: {
    sceneworksWorkflow: "image",
    schemaVersion: 1,
    producer: { name: "SceneWorks", url: "https://example.invalid", version: "0.8.1" },
    mode: "text_to_image",
    model: "krea_2_turbo",
    prompt: "a lighthouse in heavy fog, cinematic",
    negativePrompt: "",
    seed: 880412,
    width: 1024,
    height: 1024,
    count: 1,
    advanced: {},
  },
  resolution: {
    model: { slug: "krea_2_turbo", state: "resolved", catalogId: "krea_2_turbo", name: "Krea 2 Turbo" },
    loras: [],
    styles: [],
    inputs: [],
    omitted: [],
    runnable: true,
    inputImagesRequired: 0,
  },
};

let container;
let root;

beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  hostLoad.fail = false;
  hostLoad.imports = 0;
  panel.throws = false;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

// Runs first: the hook keeps a loaded host for the rest of the file.
describe("useWorkflowDropRequests", () => {
  let latest;
  function Probe(props) {
    latest = useWorkflowDropRequests(props);
    return null;
  }

  it("loads nothing for an asset request without a project, which the hook would ignore", async () => {
    await act(async () => root.render(<Probe enabled projectId={null} />));
    await act(async () => latest.offerAssetWorkflow({ id: "asset-1" }));
    await settle();
    expect(latest.request).toBeNull();
    expect(hostLoad.imports).toBe(0);
  });

  // SW-7493: opening Help dismisses the offer. Before the host has loaded there is no offer, so
  // the pending request and the failed-load notice go instead, and nothing loads afterwards.
  it("drops a pending request and a failed-load notice on dismiss before the host loads", async () => {
    hostLoad.fail = true;
    await act(async () => root.render(<Probe enabled projectId="project" />));
    await act(async () => latest.offerAssetWorkflow({ id: "asset-1" }));
    await settle();
    expect(latest.loadFailed).toBe(true);
    const imports = hostLoad.imports;
    await act(async () => latest.dismiss());
    await settle();
    expect(latest.request).toBeNull();
    expect(latest.loadFailed).toBe(false);
    expect(latest.Host).toBeNull();
    expect(hostLoad.imports).toBe(imports);
  });
});

describe("App — the dropped-workflow offer's code fails to load or render", () => {
  let inspections;

  beforeEach(() => {
    FakeEventSource.instances = [];
    window.EventSource = FakeEventSource;
    window.localStorage.clear();
    window.localStorage.setItem("sceneworks-simple-ui-default", "true");
    window.innerWidth = 1440;
    inspections = 0;
    global.fetch = vi.fn((url) => {
      const path = new URL(url, "http://localhost").pathname;
      if (path.endsWith("/health")) return Promise.resolve(response({ status: "ok", authRequired: false }));
      if (path.endsWith("/access")) return Promise.resolve(response({ authRequired: false }));
      if (path.endsWith("/jobs/events/ticket")) return Promise.resolve(response({ ticket: "stream-ticket" }));
      if (path.endsWith("/projects")) {
        return Promise.resolve(response([{ id: "project-default", name: "Default Project" }]));
      }
      if (path.endsWith("/ui-preferences")) return Promise.resolve(response({}));
      if (path.endsWith("/workflows/inspect")) {
        inspections += 1;
        return Promise.resolve(response(INSPECT_BODY));
      }
      return Promise.resolve(response([]));
    });
  });

  afterEach(() => {
    resetStartupTimingForTests();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  async function dropOnNeutralChrome() {
    const event = new Event("drop", { bubbles: true, cancelable: true });
    const file = new File([new Uint8Array([...PNG_HEAD, 1, 2, 3, 4])], "shared.png", { type: "image/png" });
    event.dataTransfer = { dropEffect: "copy", files: [file], types: ["Files"] };
    await act(async () => {
      document.body.dispatchEvent(event);
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    await settle();
  }

  const button = (label) =>
    [...document.body.querySelectorAll("button")].find((node) => node.textContent.trim() === label);
  const notice = () =>
    [...document.body.querySelectorAll('.lazy-interaction-boundary[role="alert"]')].find((node) =>
      node.textContent.includes("Workflow details could not be loaded."),
    );

  it("shows the notice when the chunk fails, and Try again loads it and handles the drop", async () => {
    await act(async () => root.render(<App />));
    await settle();
    expect(container.querySelector(".su-root")).toBeTruthy();

    hostLoad.fail = true;
    await dropOnNeutralChrome();
    await vi.waitFor(() => expect(notice()).toBeTruthy());
    expect(inspections).toBe(0);

    hostLoad.fail = false;
    await act(async () => notice().querySelector("button").dispatchEvent(new MouseEvent("click", { bubbles: true })));
    await settle();

    // The drop made while the chunk was failing is the one the loaded host inspects and offers.
    await vi.waitFor(() => expect(button("Use this workflow")).toBeTruthy());
    expect(inspections).toBe(1);
    expect(notice()).toBeUndefined();
  });

  it("keeps a panel render error inside its boundary, with the shell still on screen", async () => {
    await act(async () => root.render(<App />));
    await settle();

    // React and jsdom report the caught render error; it is the point of this test.
    const preventExpectedError = (event) => event.preventDefault();
    window.addEventListener("error", preventExpectedError);
    vi.spyOn(console, "error").mockImplementation(() => {});
    panel.throws = true;
    try {
      await dropOnNeutralChrome();
      await vi.waitFor(() => expect(notice()).toBeTruthy());
    } finally {
      window.removeEventListener("error", preventExpectedError);
    }
    expect(container.querySelector(".su-root")).toBeTruthy();

    // Try again renders the panel afresh, for the offer the hook still holds.
    panel.throws = false;
    await act(async () => notice().querySelector("button").dispatchEvent(new MouseEvent("click", { bubbles: true })));
    await settle();
    expect(button("Use this workflow")).toBeTruthy();
    expect(inspections).toBe(1);
  });
});
