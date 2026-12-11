import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./main.jsx";
import { FakeEventSource, response, settle, zImageTrainingTarget } from "./main.testSupport.jsx";
import { irisDepthTarget, irisTarget } from "./training/iris.testSupport.js";

// SW-7508: Data Sets has no training-target picker, so holdout (the Iris generation split) follows
// whether an Iris generation target is usable — not the first target, which is never Iris. The
// marks reach the server as each item's `split`, the field the API copies into the training plan
// and the worker hands the Iris trainer as `TrainingItem.model_options.split`.

const libraryAsset = (id, name) => ({
  id, projectId: "project-a", type: "image", displayName: name, status: {}, createdAt: "2026-12-01T00:00:00Z",
  file: { path: `assets/${id}.png`, mimeType: "image/png" },
});
const dataset = {
  id: "dataset-a", name: "Iris Set", version: 1, modality: "image",
  items: [
    { id: "item-a", assetId: "asset-a", displayName: "A.png", contentHash: "hash-a", caption: { text: "a red square", triggerWords: [] } },
    { id: "item-b", assetId: "asset-b", displayName: "B.png", contentHash: "hash-b", caption: { text: "a blue circle", triggerWords: [] }, split: "holdout" },
    { id: "item-c", assetId: "asset-c", displayName: "C.png", contentHash: "hash-c", caption: { text: "a green star", triggerWords: [] } },
  ],
};

describe("Data Sets Iris holdout", () => {
  let container;
  let root;
  let targets;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    window.EventSource = FakeEventSource;
    FakeEventSource.instances = [];
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    global.fetch = vi.fn(async (url, init) => {
      const path = new URL(url).pathname;
      const method = init?.method ?? "GET";
      if (path.endsWith("/health")) return response({ status: "ok", authRequired: false });
      if (path.endsWith("/access")) return response({ authRequired: false });
      if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "t" });
      if (path.endsWith("/projects")) return response([{ id: "project-a", name: "Project A" }]);
      if (path.endsWith("/projects/project-a/assets")) {
        return response({
          cursor: "epoch.1", reset: true, removedIds: [],
          assets: [libraryAsset("asset-a", "A.png"), libraryAsset("asset-b", "B.png"), libraryAsset("asset-c", "C.png")],
        });
      }
      if (path.endsWith("/training/targets")) return response({ schemaVersion: 1, targets });
      if (path.endsWith("/training/datasets/dataset-a/readiness")) {
        return response({ gate: "ready", subScores: {}, counts: { info: 0, warn: 0, fatal: 0 }, itemCount: 3, datasetFlags: [], items: [] });
      }
      if (path.endsWith("/training/datasets/dataset-a") && method === "PATCH") {
        const payload = JSON.parse(init.body);
        return response({ ...dataset, version: 2, items: payload.items });
      }
      if (path.endsWith("/training/datasets/dataset-a")) return response(dataset);
      if (path.endsWith("/training/datasets")) {
        return response([{ id: "dataset-a", name: "Iris Set", modality: "image", itemCount: 3 }]);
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
      [...document.body.querySelectorAll(".compact-selector-item")].find((b) => b.textContent.includes("Iris Set")).click();
    });
    await settle();
  }

  const button = (text) => [...document.body.querySelectorAll("button")].find((b) => b.textContent.trim() === text);
  const tile = (label) => [...document.body.querySelectorAll(".dataset-health-tile")]
    .find((node) => node.querySelector(".dataset-health-tile-label").textContent === label);
  const extrasToggle = (label) => [...document.body.querySelectorAll(".dataset-extras-toggle")].find((node) => node.textContent === label);
  const holdoutBox = (name) => document.body.querySelector(`input[aria-label="Holdout for ${name}"]`);
  const openExtras = async () => {
    await act(async () => document.body.querySelector("#dataset-results-tab-extras").click());
    await settle();
  };

  it("marks and unmarks holdout images while Iris is usable but not the first target, and saves them as each item's split", async () => {
    targets = [zImageTrainingTarget, irisTarget()];
    await openDataset();

    // The Holdout tile counts the saved holdout item.
    expect(tile("Holdout")).toBeTruthy();
    expect(tile("Holdout").querySelector(".dataset-health-tile-count").textContent).toBe("1");

    await openExtras();
    // The saved holdout item turns the column on by itself; the toggle names the Iris extra.
    expect(extrasToggle("Holdout · Iris")).toBeTruthy();
    expect(holdoutBox("B.png").checked).toBe(true);
    expect(holdoutBox("A.png").checked).toBe(false);

    // Mark A, unmark B.
    await act(async () => holdoutBox("A.png").click());
    await act(async () => holdoutBox("B.png").click());
    expect(holdoutBox("A.png").checked).toBe(true);
    expect(holdoutBox("B.png").checked).toBe(false);

    await act(async () => button("Save dataset").click());
    await settle();
    const save = global.fetch.mock.calls.find(([u, init]) =>
      new URL(u).pathname.endsWith("/training/datasets/dataset-a") && init?.method === "PATCH");
    expect(save).toBeTruthy();
    const items = JSON.parse(save[1].body).items;
    expect(items.map((item) => [item.id, item.split])).toEqual([
      ["item-a", "holdout"],
      ["item-b", "train"],
      ["item-c", undefined],
    ]);
  });

  it("offers no holdout when no Iris generation target is usable", async () => {
    // An Iris depth target shares the kernel but trains no generation holdout.
    targets = [zImageTrainingTarget, irisDepthTarget()];
    await openDataset();

    expect(tile("All")).toBeTruthy();
    expect(tile("Holdout")).toBeUndefined();
    await openExtras();
    expect(extrasToggle("Subject mask")).toBeTruthy();
    expect(extrasToggle("Holdout · Iris")).toBeUndefined();
    expect(holdoutBox("B.png")).toBeNull();
  });
});
