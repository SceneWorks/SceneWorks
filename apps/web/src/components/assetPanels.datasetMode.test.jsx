// SW-7466: the large viewer in dataset mode, driven directly through a dataset preview controller
// (the dataset editor's live snapshot). Covers what the App-level test cannot reach cheaply: the
// holdout toggle (Iris only), video items, a large dataset's bounded strip, and the Library viewer
// keeping its full action set when no controller is passed.
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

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
import { DATASET_STRIP_RADIUS } from "../screens/training/DatasetPreviewPanel.jsx";
import { createDatasetPreviewController } from "../training/datasetPreviewController.js";

const noop = () => {};
const item = (index, type = "image") => ({
  id: `item-${index}`, projectId: "project-1", displayName: `Item ${index}.png`, type, status: {},
  file: { path: `assets/item-${index}.${type === "video" ? "mp4" : "png"}`, mimeType: type === "video" ? "video/mp4" : "image/png" },
  recipe: { model: "m", prompt: "p" },
});

function makeController(items, overrides = {}) {
  const handlers = {
    updateCaption: vi.fn(), toggleHoldout: vi.fn(), toggleItemAck: vi.fn(), removeAsset: vi.fn(), recaption: vi.fn(),
  };
  const controller = createDatasetPreviewController("ds-1");
  controller.publish({
    datasetName: "Set", filterLabel: "All", video: false,
    memberById: new Map(items.map((entry) => [entry.id, entry])),
    captionDraftById: {}, readinessByKey: new Map(), holdoutById: {}, savedItemBySelection: new Map(),
    canToggleHoldout: false, canToggleItemAck: true, captioning: false, handlers,
    ...overrides,
  });
  controller.attach();
  controller.open(items);
  return { controller, handlers };
}

describe("FullscreenPreview — dataset mode", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.clearAllMocks();
  });

  const render = async (props) => {
    await act(async () =>
      root.render(
        <FullscreenPreview
          deleteAsset={noop}
          nextAsset={null}
          onClose={noop}
          onEditImage={noop}
          onEditInStudio={noop}
          onPreviewAsset={noop}
          onRegenerate={noop}
          onUseRecipe={noop}
          previousAsset={null}
          purgeAsset={noop}
          updateAssetStatus={noop}
          {...props}
        />,
      ),
    );
    if (props.dataset) {
      await vi.waitFor(() => expect(document.body.querySelector("textarea.preview-dataset-caption")).toBeTruthy());
    }
  };
  const buttonLabels = () => [...document.body.querySelectorAll('[role="dialog"] button')].map((b) => b.textContent.trim());
  const holdoutBox = () =>
    [...document.body.querySelectorAll('[role="dialog"] label')].find((l) => l.textContent.includes("Holdout (validation only)"))?.querySelector("input");

  it("offers Holdout only when the editor allows it, and toggles it through the card's handler", async () => {
    const items = [item(1), item(2)];
    const plain = makeController(items);
    await render({ asset: items[0], dataset: plain.controller });
    expect(holdoutBox()).toBeUndefined();

    const iris = makeController(items, { canToggleHoldout: true });
    await render({ asset: items[0], dataset: iris.controller });
    expect(holdoutBox().checked).toBe(false);
    await act(async () => holdoutBox().click());
    expect(iris.handlers.toggleHoldout).toHaveBeenCalledWith("item-1", true);
  });

  it("hides Re-caption and Holdout for a video item but keeps the caption and Remove", async () => {
    const items = [item(1, "video"), item(2, "video")];
    const { controller, handlers } = makeController(items, { video: true, canToggleHoldout: false });
    await render({ asset: items[0], dataset: controller });
    expect(document.body.querySelector("button.preview-dataset-recaption")).toBeNull();
    expect(holdoutBox()).toBeUndefined();
    expect(document.body.querySelector("textarea.preview-dataset-caption").placeholder).toBe("Describe this clip…");
    const remove = [...document.body.querySelectorAll("button")].find((b) => b.textContent.includes("Remove from dataset"));
    await act(async () => remove.click());
    expect(handlers.removeAsset).toHaveBeenCalledWith("item-1");
  });

  // SW-7471: Re-caption had only its own class, so it rendered unpadded at 16px beside Remove.
  it("sizes Re-caption as a secondary action like Remove beside it", async () => {
    const items = [item(1), item(2)];
    const { controller, handlers } = makeController(items);
    await render({ asset: items[0], dataset: controller });
    const recaption = document.body.querySelector("button.preview-dataset-recaption");
    expect(recaption.classList.contains("secondary-action")).toBe(true);
    await act(async () => recaption.click());
    expect(handlers.recaption).toHaveBeenCalledWith(items[0]);
  });

  // SW-7471: a dataset's own clips have no poster. The strip showed the deleted-asset marker and the
  // stage player, given a 404 poster, stayed 150px tall and black.
  it("shows a dataset clip's own frame in the strip and plays it on the stage without a poster", async () => {
    const owned = (index) => ({
      ...item(index, "video"), datasetOwned: true, recipe: undefined,
      file: { path: `training/datasets/ds-1/videos/clip-${index}.mp4`, mimeType: "video/mp4" },
    });
    const items = [owned(1), owned(2)];
    const { controller } = makeController(items, { video: true });
    await render({ asset: items[0], dataset: controller });
    await vi.waitFor(() => expect(document.body.querySelector('nav[aria-label="Dataset items"]')).toBeTruthy());
    const strip = document.body.querySelector('nav[aria-label="Dataset items"]');
    expect(strip.querySelector(".asset-thumb-missing")).toBeNull();
    // The strip thumbnails seek to their first frame (WebKit paints nothing otherwise); the stage
    // player keeps the plain URL.
    expect([...strip.querySelectorAll("video")].map((node) => node.getAttribute("src")))
      .toEqual([expect.stringMatching(/videos\/clip-1\.mp4#t=0\.001$/), expect.stringMatching(/videos\/clip-2\.mp4#t=0\.001$/)]);
    const stage = document.body.querySelector(".preview-modal-stage video");
    expect(stage.getAttribute("src")).toContain("videos/clip-1.mp4");
    expect(stage.getAttribute("src")).not.toContain("#");
    expect(stage.getAttribute("poster") ?? "").toBe("");
  });

  it("bounds the strip to a window around the current item of a large dataset", async () => {
    const items = Array.from({ length: 2000 }, (_, index) => item(index));
    const onPreviewAsset = vi.fn();
    const { controller } = makeController(items);
    await render({ asset: items[1000], dataset: controller, onPreviewAsset });
    await vi.waitFor(() => expect(document.body.querySelector('nav[aria-label="Dataset items"]')).toBeTruthy());
    const strip = document.body.querySelectorAll('nav[aria-label="Dataset items"] button');
    expect(strip).toHaveLength(DATASET_STRIP_RADIUS * 2 + 1);
    expect(document.body.querySelector(".preview-dataset-meta span").textContent).toBe("1001 of 2000 · All filter · Set");
    await act(async () => strip[0].click());
    expect(onPreviewAsset).toHaveBeenCalledWith(items[1000 - DATASET_STRIP_RADIUS], "previous");
  });

  it("closes when the controller detaches", async () => {
    const items = [item(1), item(2)];
    const onClose = vi.fn();
    const { controller } = makeController(items);
    await render({ asset: items[0], dataset: controller, onClose });
    expect(onClose).not.toHaveBeenCalled();
    await act(async () => controller.detach());
    expect(onClose).toHaveBeenCalled();
  });

  it("shows the live member asked for, and closes once that item leaves the dataset", async () => {
    const items = [item(1), item(2)];
    const onClose = vi.fn();
    const { controller, handlers } = makeController(items);
    // The requested object is a stale copy; the viewer shows the live member with that id.
    await render({ asset: { ...items[0], displayName: "stale.png" }, dataset: controller, onClose });
    expect(document.body.querySelector(".preview-dataset-meta strong").textContent).toBe("Item 1.png");
    expect(document.body.querySelector(".preview-dataset-meta span").textContent).toBe("1 of 2 · All filter · Set");
    expect(onClose).not.toHaveBeenCalled();

    // e.g. a draft's uploaded item, re-keyed by the draft's first save.
    await act(async () => controller.publish({ ...controller.getSnapshot(), memberById: new Map([[items[1].id, items[1]]]) }));
    expect(onClose).toHaveBeenCalled();
    expect(handlers.updateCaption).not.toHaveBeenCalled();
  });

  it("keeps the Library action set when opened without a dataset", async () => {
    await render({ asset: item(1) });
    const labels = buttonLabels();
    for (const label of ["Use this recipe", "Re-Generate", "Edit", "Favorite", "Reject", "Discard"]) {
      expect(labels).toContain(label);
    }
    expect(document.body.querySelector(".preview-dataset-panel")).toBeNull();
    expect(document.body.querySelector('nav[aria-label="Dataset items"]')).toBeNull();
    expect(document.body.querySelector(".preview-modal").classList.contains("is-dataset")).toBe(false);
  });
});
