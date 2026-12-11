// SW-7466: the dataset viewer's side panel and strip are lazy chunks. A chunk that fails to load
// (stale asset hashes after a redeploy) must not stay failed: Try again, or opening the viewer again,
// imports it afresh instead of replaying the rejected import until the app reloads.
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const panelLoad = vi.hoisted(() => ({ fail: true, imports: 0 }));
vi.mock("../screens/training/DatasetPreviewPanel.jsx", async (importOriginal) => {
  panelLoad.imports += 1;
  if (panelLoad.fail) throw new TypeError("Failed to fetch dynamically imported module");
  return importOriginal();
});
vi.mock("../assetActions.js", () => ({
  saveAssetAs: vi.fn(),
  revealAsset: vi.fn(),
  assetCanCarryWorkflow: () => false,
}));
vi.mock("../runtime.js", () => ({
  isDesktop: false,
  tauriInvoke: vi.fn(),
  setViewerFullscreen: vi.fn(() => Promise.resolve()),
  isPageFullscreen: () => false,
}));

import { FullscreenPreview } from "./assetPanels.jsx";
import { waitForLazyScreenImports } from "./LazyScreen.jsx";
import { createDatasetPreviewController } from "../training/datasetPreviewController.js";

const noop = () => {};
const preventExpectedError = (event) => event.preventDefault();
const item = (index) => ({
  id: `item-${index}`, projectId: "project-1", displayName: `Item ${index}.png`, type: "image", status: {},
  file: { path: `assets/item-${index}.png`, mimeType: "image/png" },
  recipe: { model: "m", prompt: "p" },
});

// `scope` is the grid the viewer steps through; the strip shows only when the open item is in it.
function makeController(members, scope = members) {
  const controller = createDatasetPreviewController("ds-1");
  controller.publish({
    datasetName: "Set", filterLabel: "All", video: false,
    memberById: new Map(members.map((entry) => [entry.id, entry])),
    captionDraftById: {}, readinessByKey: new Map(), holdoutById: {}, savedItemBySelection: new Map(),
    canToggleHoldout: false, canToggleItemAck: true, captioning: false,
    handlers: { updateCaption: vi.fn(), toggleHoldout: vi.fn(), toggleItemAck: vi.fn(), removeAsset: vi.fn(), recaption: vi.fn() },
  });
  controller.attach();
  controller.open(scope);
  return controller;
}

describe("FullscreenPreview — dataset panel chunk fails to load", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    panelLoad.fail = true;
    // React and jsdom report each caught chunk-load failure; they are the point of this test.
    window.addEventListener("error", preventExpectedError);
    vi.spyOn(console, "error").mockImplementation(() => {});
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
    window.removeEventListener("error", preventExpectedError);
  });

  const items = [item(1), item(2)];
  const open = async (controller) => {
    await act(async () =>
      root.render(
        <FullscreenPreview
          asset={items[0]}
          dataset={controller}
          deleteAsset={noop}
          nextAsset={null}
          onClose={noop}
          onPreviewAsset={noop}
          previousAsset={null}
          purgeAsset={noop}
          updateAssetStatus={noop}
        />,
      ),
    );
    await act(async () => waitForLazyScreenImports());
  };
  const notice = (label) =>
    [...document.body.querySelectorAll('.lazy-interaction-boundary[role="alert"]')].find((node) =>
      node.textContent.includes(`${label} could not be loaded.`),
    );
  const caption = () => document.body.querySelector("textarea.preview-dataset-caption");
  const strip = () => document.body.querySelector('nav[aria-label="Dataset items"]');

  // One test, in order: once the chunk loads, the module stays loaded for the rest of the file. The
  // panel and the strip import the same chunk, so each failure below is staged with one of them
  // importing at a time.
  it("imports afresh on reopen and on Try again, and loads the panel and strip once the chunk arrives", async () => {
    // Out of scope: no strip, so only the panel imports.
    await open(makeController(items, []));
    expect(panelLoad.imports).toBe(1);
    expect(caption()).toBeNull();
    // The notice sits in the panel's grid area, and the stage stays usable.
    expect(notice("Dataset item").classList.contains("preview-dataset-panel")).toBe(true);
    expect(document.body.querySelector(".preview-modal-stage img")).not.toBeNull();

    // Opening the viewer again imports again rather than replaying the rejected import.
    await act(async () => root.render(null));
    await open(makeController(items, []));
    expect(panelLoad.imports).toBe(2);
    expect(notice("Dataset item")).toBeTruthy();

    // The item comes into scope: the strip mounts and its own import fails too.
    await open(makeController(items));
    expect(panelLoad.imports).toBe(3);
    expect(strip()).toBeNull();
    expect(notice("Dataset items").classList.contains("preview-dataset-strip")).toBe(true);

    panelLoad.fail = false;
    await act(async () => notice("Dataset item").querySelector("button").click());
    await act(async () => waitForLazyScreenImports());
    await vi.waitFor(() => expect(caption()).not.toBeNull());
    expect(panelLoad.imports).toBe(4);

    await act(async () => notice("Dataset items").querySelector("button").click());
    await act(async () => waitForLazyScreenImports());
    await vi.waitFor(() => expect(strip()).not.toBeNull());
    expect(document.body.querySelector('.lazy-interaction-boundary[role="alert"]')).toBeNull();
  });
});
