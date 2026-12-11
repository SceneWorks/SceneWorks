import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./main.jsx";
import { FakeEventSource, changeField, response, settle } from "./main.testSupport.jsx";

// SW-7466: the large viewer opened from a dataset runs in dataset mode — an N of M counter, a
// thumbnail strip, the item's editable caption (one draft shared with its card), its Doctor
// findings, Re-caption and Remove from dataset — and leaves the Library-only actions out.

const libraryAsset = (id, name) => ({
  id, projectId: "project-a", type: "image", displayName: name, status: {}, createdAt: "2026-10-24T00:00:00Z",
  file: { path: `assets/${id}.png`, mimeType: "image/png" },
});
const baseCatalog = [libraryAsset("asset-a", "A.png"), libraryAsset("asset-c", "C.png")];
// An upscale of asset-a: the Library folds it over its original, a dataset must not.
const upscaleOfA = { ...libraryAsset("asset-a-up", "A_up.png"), extra: { isUpscaled: true, upscaledFromAssetId: "asset-a" } };
const dataset = {
  id: "dataset-a", name: "Mixed Set", version: 1, modality: "image",
  items: [
    { id: "item-a", assetId: "asset-a", displayName: "A.png", contentHash: "hash-a", caption: { text: "a caption", triggerWords: [] } },
    { id: "owned-b", path: "b.png", displayName: "B.png", contentHash: "hash-b", caption: { text: "b caption", source: "imported", triggerWords: [] } },
    { id: "item-c", assetId: "asset-c", displayName: "C.png", contentHash: "hash-c", caption: { text: "c caption", triggerWords: [] } },
    { id: "owned-d", path: "d.png", displayName: "D.png", contentHash: "hash-d", caption: { text: "", triggerWords: [] } },
  ],
};
const readiness = {
  gate: "needs_attention", subScores: {}, counts: { info: 0, warn: 1, fatal: 0 }, itemCount: 4, datasetFlags: [],
  items: [{ itemId: "owned-b", flags: [{ check: "blur", severity: "warn", metrics: {} }] }],
};
const OWNED_B = "dataset-item:dataset-a:owned-b";

describe("dataset-mode large viewer", () => {
  let container;
  let root;
  let catalog;
  let datasetA;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    window.EventSource = FakeEventSource;
    FakeEventSource.instances = [];
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    catalog = baseCatalog;
    datasetA = dataset;
    global.fetch = vi.fn(async (url, init) => {
      const path = new URL(url).pathname;
      const method = init?.method ?? "GET";
      if (path.endsWith("/health")) return response({ status: "ok", authRequired: false });
      if (path.endsWith("/access")) return response({ authRequired: false });
      if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "t" });
      if (path.endsWith("/projects")) return response([{ id: "project-a", name: "Project A" }]);
      if (path.endsWith("/projects/project-a/assets")) {
        return response({ cursor: "epoch.1", reset: true, assets: catalog, removedIds: [] });
      }
      if (path.endsWith("/quality-ack")) return response({ ok: true });
      if (path.endsWith("/training/datasets/dataset-a/readiness")) return response(readiness);
      if (path.endsWith("/training/datasets/dataset-a")) return response(datasetA);
      if (path.endsWith("/training/datasets/dataset-new/readiness")) return response({ ...readiness, items: [] });
      if (path.endsWith("/training/datasets") && method === "POST") {
        const payload = JSON.parse(init.body);
        return response({
          id: "dataset-new", name: payload.name, version: 1, modality: "image",
          items: payload.items.map((item, index) => ({ ...item, id: `new-${index}`, caption: { text: "", triggerWords: [] } })),
        });
      }
      if (path.endsWith("/training/datasets/dataset-b")) {
        return response({ id: "dataset-b", name: "Other Set", version: 1, modality: "image", items: [] });
      }
      if (path.endsWith("/training/datasets")) {
        return response([
          { id: "dataset-a", name: "Mixed Set", modality: "image", itemCount: 4 },
          { id: "dataset-b", name: "Other Set", modality: "image", itemCount: 0 },
        ]);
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

  const openCard = async (id) => {
    await act(async () => {
      document.body.querySelector(`.training-caption-card[data-caption-id="${id}"] .training-caption-card-thumb`).click();
    });
    await settle();
    // The side panel is a lazy chunk; wait for it rather than its Suspense placeholder.
    await vi.waitFor(() => expect(viewer()?.querySelector("textarea.preview-dataset-caption")).toBeTruthy());
  };
  const viewer = () => document.body.querySelector('[role="dialog"].preview-modal');
  const viewerTitle = () => viewer()?.querySelector(".preview-modal-meta strong")?.textContent;
  const counter = () => viewer()?.querySelector(".preview-dataset-meta span")?.textContent;
  const viewerButton = (label) => [...(viewer()?.querySelectorAll("button") ?? [])].find((b) => b.textContent.trim() === label);
  const viewerCaption = () => viewer().querySelector("textarea.preview-dataset-caption");
  const cardCaption = (id) => document.body.querySelector(`.training-caption-card[data-caption-id="${id}"] textarea`);
  const unsaved = () => [...document.body.querySelectorAll(".dataset-status-pill.unsaved")].length > 0;

  it("shows the counter, a strip that jumps, the caption panel and no Library-only actions", async () => {
    await openDataset();
    await openCard(OWNED_B);

    expect(viewer().classList.contains("is-dataset")).toBe(true);
    expect(viewerTitle()).toBe("B.png");
    expect(counter()).toBe("2 of 4 · All filter · Mixed Set");
    expect(viewer().textContent).toContain("← → move · Esc close");

    // The strip shows every item of this small scope, the current one marked.
    const strip = viewer().querySelector('nav[aria-label="Dataset items"]');
    expect(strip.querySelectorAll("button")).toHaveLength(4);
    expect(strip.querySelector('[aria-current="true"]').getAttribute("aria-label")).toBe("Show B.png");

    // Caption panel: eyebrow, source pill and this item's caption.
    const panel = viewer().querySelector('aside[aria-label="Dataset item"]');
    expect(panel.querySelector(".eyebrow").textContent).toBe("Caption");
    expect(panel.querySelector(".training-caption-source").textContent).toBe("Imported");
    expect(viewerCaption().value).toBe("b caption");
    expect(panel.textContent).toContain("Edits join the dataset's unsaved changes.");

    // Library-only actions are absent; Save As stays.
    for (const label of ["Discard", "Purge", "Favorite", "Reject", "Use this recipe", "Re-Generate", "Edit"]) {
      expect(viewerButton(label)).toBeUndefined();
    }
    expect(viewerButton("Save As…")).toBeTruthy();

    // A strip thumbnail jumps straight to its item.
    await act(async () => strip.querySelector('[aria-label="Show D.png"]').click());
    expect(viewerTitle()).toBe("D.png");
    expect(counter()).toBe("4 of 4 · All filter · Mixed Set");
    expect(viewerCaption().value).toBe("");
    expect(viewer().querySelector('[aria-current="true"]').getAttribute("aria-label")).toBe("Show D.png");
  });

  it("shares one caption draft with the card, both ways, and marks the dataset unsaved", async () => {
    await openDataset();
    expect(unsaved()).toBe(false);
    await openCard(OWNED_B);

    await changeField(viewerCaption(), "b caption, edited in the viewer");
    expect(cardCaption(OWNED_B).value).toBe("b caption, edited in the viewer");
    expect(viewerCaption().value).toBe("b caption, edited in the viewer");
    expect(viewer().querySelector(".training-caption-source").textContent).toBe("Manual");
    expect(unsaved()).toBe(true);

    // An edit on the card shows in the open viewer.
    await changeField(cardCaption(OWNED_B), "edited on the card");
    expect(viewerCaption().value).toBe("edited on the card");
  });

  it("lists the item's Doctor findings and dismisses through the card's ack handler", async () => {
    await openDataset();
    await openCard(OWNED_B);

    const findings = viewer().querySelector('[aria-label="Quality findings"]');
    expect(findings).not.toBeNull();
    expect(findings.querySelector("li").classList.contains("tone-warn")).toBe(true);
    // Holdout is only offered while an Iris generation target is usable; none is served here.
    expect(viewer().textContent).not.toContain("Holdout (validation only)");

    const dismiss = [...findings.querySelectorAll("button")].find((b) => b.textContent === "Dismiss finding");
    const readinessFetches = () =>
      global.fetch.mock.calls.filter(([u]) => new URL(u).pathname.endsWith("/datasets/dataset-a/readiness")).length;
    const readinessBefore = readinessFetches();
    await act(async () => dismiss.click());
    // The ack request waits on the caption's SHA-256 (crypto.subtle), which resolves on a later
    // event-loop turn rather than in the microtasks `settle` flushes; wait for the request itself,
    // then for the readiness refetch it triggers, so no update lands after the test.
    const ack = await vi.waitFor(() => {
      const call = global.fetch.mock.calls.find(([u]) => new URL(u).pathname.endsWith("/items/owned-b/quality-ack"));
      expect(call).toBeTruthy();
      return call;
    });
    await vi.waitFor(() => expect(readinessFetches()).toBeGreaterThan(readinessBefore));
    await settle();
    expect(JSON.parse(ack[1].body)).toEqual(expect.objectContaining({ checks: ["blur"], expectedContentHash: "hash-b" }));
  });

  it("opens the item caption dialog for the shown item, above the viewer", async () => {
    await openDataset();
    await openCard(OWNED_B);
    await act(async () => viewer().querySelector("button.preview-dataset-recaption").click());
    await settle();

    const dialogs = [...document.body.querySelectorAll('[role="dialog"]')];
    const captionDialog = dialogs.find((d) => d.textContent.includes("Re-caption B.png"));
    expect(captionDialog).toBeTruthy();
    // Mounted after the viewer, so it stacks above it; the viewer stays open beneath.
    expect(dialogs.indexOf(captionDialog)).toBeGreaterThan(dialogs.indexOf(viewer()));
    expect(viewerTitle()).toBe("B.png");
  });

  it("removes the shown item from the dataset and advances, closing once the scope is empty", async () => {
    await openDataset();
    await openCard(OWNED_B);

    await act(async () => viewerButton("Remove from dataset").click());
    await settle();
    expect(document.body.querySelector(`.training-caption-card[data-caption-id="${OWNED_B}"]`)).toBeNull();
    expect(unsaved()).toBe(true);
    expect(viewerTitle()).toBe("C.png");
    expect(counter()).toBe("2 of 3 · All filter · Mixed Set");
    expect(viewer().querySelectorAll('nav[aria-label="Dataset items"] button')).toHaveLength(3);

    // Moving back first makes the next removal advance backwards, like a Library discard.
    await act(async () => viewer().querySelector(".preview-nav-button.previous").click());
    expect(viewerTitle()).toBe("A.png");
    await act(async () => viewerButton("Remove from dataset").click());
    await settle();
    expect(viewerTitle()).toBe("C.png");
    expect(counter()).toBe("1 of 2 · All filter · Mixed Set");

    await act(async () => viewerButton("Remove from dataset").click());
    await settle();
    expect(viewerTitle()).toBe("D.png");
    await act(async () => viewerButton("Remove from dataset").click());
    await settle();
    expect(viewer()).toBeNull();
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(0);
  });

  const viewerImageSrc = () => viewer().querySelector("img")?.getAttribute("src") ?? "";

  it("shows an original whose upscale is in the Library as itself, and removes that original", async () => {
    catalog = [...baseCatalog, upscaleOfA];
    await openDataset();
    await openCard("asset-a");

    expect(viewerTitle()).toBe("A.png");
    expect(counter()).toBe("1 of 4 · All filter · Mixed Set");
    expect(viewerImageSrc()).toContain("asset-a.png");
    expect(viewerImageSrc()).not.toContain("asset-a-up");
    expect(viewer().querySelector('nav[aria-label="Dataset items"] [aria-current="true"]').getAttribute("aria-label")).toBe("Show A.png");
    expect(viewerCaption().value).toBe("a caption");

    await changeField(viewerCaption(), "a caption, edited");
    expect(cardCaption("asset-a").value).toBe("a caption, edited");

    await act(async () => viewerButton("Remove from dataset").click());
    await settle();
    expect(document.body.querySelector('.training-caption-card[data-caption-id="asset-a"]')).toBeNull();
    expect(viewerTitle()).toBe("B.png");
    expect(counter()).toBe("1 of 3 · All filter · Mixed Set");
  });

  it("opens an original and its upscale, both members, each with its own image and data", async () => {
    catalog = [...baseCatalog, upscaleOfA];
    datasetA = {
      ...dataset,
      items: [
        dataset.items[0],
        { id: "item-a-up", assetId: "asset-a-up", displayName: "A_up.png", contentHash: "hash-a-up", caption: { text: "upscale caption", triggerWords: [] } },
        ...dataset.items.slice(1),
      ],
    };
    await openDataset();

    await openCard("asset-a");
    expect(viewerTitle()).toBe("A.png");
    expect(counter()).toBe("1 of 5 · All filter · Mixed Set");
    expect(viewerImageSrc()).not.toContain("asset-a-up");
    expect(viewerCaption().value).toBe("a caption");
    await act(async () => viewer().querySelector(".preview-nav-button.next").click());
    expect(viewerTitle()).toBe("A_up.png");
    expect(counter()).toBe("2 of 5 · All filter · Mixed Set");
    expect(viewerImageSrc()).toContain("asset-a-up.png");
    expect(viewerCaption().value).toBe("upscale caption");
    await act(async () => viewer().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })));
    await settle();
    expect(viewer()).toBeNull();

    await openCard("asset-a-up");
    expect(viewerTitle()).toBe("A_up.png");
    expect(viewerCaption().value).toBe("upscale caption");
    await changeField(viewerCaption(), "upscale, edited");
    expect(cardCaption("asset-a-up").value).toBe("upscale, edited");
    expect(cardCaption("asset-a").value).toBe("a caption");
  });

  it("stays open on the same item when a never-saved draft is first saved by Re-caption", async () => {
    catalog = [libraryAsset("asset-a", "A.png")];
    await act(async () => root.render(<App />));
    await settle();
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((b) => b.textContent === "Data Sets").click();
    });
    await settle();
    await changeField(document.body.querySelector('[aria-label="Dataset name"]'), "Fresh Set");
    await act(async () => [...document.body.querySelectorAll("button")].find((b) => b.textContent === "Add images").click());
    await act(async () => [...document.body.querySelectorAll('[role="menuitem"]')].find((m) => m.textContent === "From the library…").click());
    await act(async () => document.body.querySelector(".dataset-add-card").click());
    await act(async () => document.body.querySelector(".dataset-add-footer button.primary-action").click());
    await settle();
    await openCard("asset-a");
    expect(viewerTitle()).toBe("A.png");

    // Re-caption saves the draft first (its first save: the dataset gets an id) and then queues
    // the job; the viewer must not close under it.
    await act(async () => viewer().querySelector("button.preview-dataset-recaption").click());
    await settle();
    const captionDialog = [...document.body.querySelectorAll('[role="dialog"]')].find((d) => d.textContent.includes("Re-caption A.png"));
    await act(async () => captionDialog.querySelector("button.primary-action").click());
    await settle();

    expect(global.fetch.mock.calls.some(([u, init]) => new URL(u).pathname.endsWith("/training/datasets") && init?.method === "POST")).toBe(true);
    expect(viewer()).not.toBeNull();
    expect(viewerTitle()).toBe("A.png");
    expect(counter()).toBe("1 of 1 · All filter · Fresh Set");
    expect(viewerCaption()).toBeTruthy();
  });

  it("closes instead of lingering in dataset mode when another dataset opens", async () => {
    await openDataset();
    await openCard(OWNED_B);
    expect(viewer()).not.toBeNull();
    // The dataset selector sits behind the viewer. Switching datasets keeps the route, so only
    // the detach of the old dataset's preview controller can close the viewer.
    await act(async () => document.body.querySelector(".compact-selector-pill").click());
    await act(async () => {
      [...document.body.querySelectorAll(".compact-selector-item")].find((b) => b.textContent.includes("Other Set")).click();
    });
    await settle();
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(0);
    expect(viewer()).toBeNull();
  });
});
