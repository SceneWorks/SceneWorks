import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./main.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";

// SW-7465: the fullscreen viewer opened from a dataset steps through exactly the items the
// grid shows, in grid order, including dataset-owned (file / Parquet imported) images that
// never appear in the project catalog.

const libraryAsset = (id, name) => ({
  id, projectId: "project-a", type: "image", displayName: name, status: {}, createdAt: "2026-10-24T00:00:00Z",
  file: { path: `assets/${id}.png`, mimeType: "image/png" },
});
const baseCatalog = [libraryAsset("asset-a", "A.png"), libraryAsset("asset-c", "C.png")];
const dataset = {
  id: "dataset-a", name: "Mixed Set", version: 1, modality: "image",
  items: [
    { assetId: "asset-a", displayName: "A.png", caption: { text: "a caption", triggerWords: [] } },
    { id: "owned-b", path: "b.png", displayName: "B.png", caption: { text: "", triggerWords: [] } },
    { assetId: "asset-c", displayName: "C.png", caption: { text: "c caption", triggerWords: [] } },
    { id: "owned-d", path: "d.png", displayName: "D.png", caption: { text: "", triggerWords: [] } },
  ],
};

describe("dataset viewer navigation", () => {
  let container;
  let root;
  let catalogReply;

  beforeEach(() => {
    catalogReply = () => ({ cursor: "epoch.1", reset: true, assets: baseCatalog, removedIds: [] });
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    window.EventSource = FakeEventSource;
    FakeEventSource.instances = [];
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    global.fetch = vi.fn(async (url) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) return response({ status: "ok", authRequired: false });
      if (path.endsWith("/access")) return response({ authRequired: false });
      if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "t" });
      if (path.endsWith("/projects")) return response([{ id: "project-a", name: "Project A" }]);
      if (path.endsWith("/projects/project-a/assets")) {
        return response(catalogReply(new URL(url).searchParams));
      }
      if (path.endsWith("/training/datasets/dataset-a")) return response(dataset);
      if (path.endsWith("/training/datasets")) {
        return response([{ id: "dataset-a", name: "Mixed Set", modality: "image", itemCount: 4 }]);
      }
      return response([]);
    });
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
  });

  async function openDataset() {
    await act(async () => root.render(<App />));
    await settle();
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((b) => b.textContent === "Data Sets").click();
    });
    await settle();
    await act(async () => document.body.querySelector(".compact-selector-pill").click());
    await act(async () => {
      [...document.body.querySelectorAll(".compact-selector-item")].find((b) => b.textContent.includes("Mixed Set")).click();
    });
    await settle();
  }

  const openCard = (id) =>
    act(async () => {
      document.body.querySelector(`.training-caption-card[data-caption-id="${id}"] .training-caption-card-thumb`).click();
    });
  const viewerTitle = () => document.body.querySelector('[role="dialog"] .preview-modal-meta strong')?.textContent;
  const arrow = (key) =>
    act(async () => {
      document.body.querySelector('[role="dialog"]').dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
    });
  // A viewer end renders its arrow disabled, so a disabled button counts as "no arrow".
const nav = (which) => {
  const button = document.body.querySelector(`.preview-nav-button.${which}`);
  return button && !button.disabled ? button : null;
};

  it("steps across library and dataset-owned items in grid order, buttons and arrow keys", async () => {
    await openDataset();
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(4);

    // Open the dataset-owned middle item: both arrows are available.
    await openCard("dataset-item:dataset-a:owned-b");
    expect(viewerTitle()).toBe("B.png");
    expect(nav("previous")).not.toBeNull();
    expect(nav("next")).not.toBeNull();

    await act(async () => nav("next").click());
    expect(viewerTitle()).toBe("C.png");
    expect(nav("next")).not.toBeNull();
    await act(async () => nav("previous").click());
    expect(viewerTitle()).toBe("B.png");
    await arrow("ArrowLeft");
    expect(viewerTitle()).toBe("A.png");
    expect(nav("previous")).toBeNull();
    await arrow("ArrowRight");
    expect(viewerTitle()).toBe("B.png");
    await arrow("ArrowRight");
    expect(viewerTitle()).toBe("C.png");
    await arrow("ArrowRight");
    expect(viewerTitle()).toBe("D.png");
    expect(nav("next")).toBeNull();
  });

  it("visits only the items the Missing filter shows", async () => {
    await openDataset();
    await act(async () => {
      const group = document.body.querySelector('[role="group"][aria-label="Filter images"]');
      [...group.querySelectorAll("button.dataset-health-tile")]
        .find((b) => b.querySelector(".dataset-health-tile-label").textContent === "Missing caption").click();
    });
    await settle();
    // Only the two uncaptioned dataset-owned items are left in the grid.
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(2);
    await openCard("dataset-item:dataset-a:owned-b");
    expect(viewerTitle()).toBe("B.png");
    expect(nav("previous")).toBeNull();
    // Next skips the hidden captioned C.png.
    await act(async () => nav("next").click());
    expect(viewerTitle()).toBe("D.png");
    expect(nav("next")).toBeNull();
  });

  it("drops a library member purged while the viewer is open instead of resurrecting it", async () => {
    await openDataset();
    await openCard("dataset-item:dataset-a:owned-b");
    expect(viewerTitle()).toBe("B.png");
    expect(nav("next")).not.toBeNull();

    // Another client purges C.png: the next catalog read reports it in removedIds.
    catalogReply = () => ({ cursor: "epoch.2", reset: false, assets: [], removedIds: ["asset-c"] });
    const job = { id: "job-1", type: "image_generate", projectId: "project-a", status: "completed", revision: 2,
      createdAt: "2026-10-24T00:00:03Z", updatedAt: "2026-10-24T00:00:03Z", payload: {},
      result: { assetIds: ["asset-x"], assets: [] } };
    await act(async () => FakeEventSource.instances[0].listeners["job.updated"]({ data: JSON.stringify(job) }));
    await settle();
    await vi.waitFor(() => {
      expect(global.fetch.mock.calls.some(([u]) => new URL(u).searchParams.get("since") === "epoch.1")).toBe(true);
    });

    // Next from B lands on dataset-owned D, not the purged C.
    await act(async () => nav("next").click());
    expect(viewerTitle()).toBe("D.png");
    await act(async () => nav("previous").click());
    expect(viewerTitle()).toBe("B.png");
  });

  it("visits a trashed library member the grid still shows, and opens it with arrows", async () => {
    catalogReply = () => ({
      cursor: "epoch.1", reset: true, removedIds: [],
      assets: [baseCatalog[0], { ...baseCatalog[1], status: { trashed: true } }],
    });
    await openDataset();
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(4);

    await openCard("dataset-item:dataset-a:owned-b");
    await act(async () => nav("next").click());
    expect(viewerTitle()).toBe("C.png");
    expect(nav("previous")).not.toBeNull();
    expect(nav("next")).not.toBeNull();
    await act(async () => nav("next").click());
    expect(viewerTitle()).toBe("D.png");

    // Opening the trashed member directly also shows its arrows.
    await act(async () => document.body.querySelector('[role="dialog"]').dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })));
    await openCard("asset-c");
    expect(viewerTitle()).toBe("C.png");
    expect(nav("previous")).not.toBeNull();
    expect(nav("next")).not.toBeNull();
  });
});
