import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const actionMocks = vi.hoisted(() => ({
  assetCanCarryWorkflow: vi.fn(() => true),
  revealAsset: vi.fn(),
  saveAssetAs: vi.fn(),
}));

vi.mock("../assetActions.js", () => ({
  assetCanCarryWorkflow: actionMocks.assetCanCarryWorkflow,
  revealAsset: actionMocks.revealAsset,
  saveAssetAs: actionMocks.saveAssetAs,
}));

vi.mock("../runtime.js", () => ({
  isDesktop: true,
  isPageFullscreen: () => false,
  setViewerFullscreen: vi.fn(() => Promise.resolve()),
  tauriInvoke: vi.fn(),
}));

import { FullscreenPreview } from "./assetPanels.jsx";

const original = {
  id: "original",
  displayName: "Original",
  file: { mimeType: "image/png", path: "original.png" },
  projectId: "project-1",
  status: {},
  type: "image",
};
const edited = {
  ...original,
  id: "edited",
  displayName: "Edited",
  file: { mimeType: "image/png", path: "edited.png" },
  recipe: { mode: "edit_image" },
};

let container;
let root;

async function renderPreview() {
  root = createRoot(container);
  await act(async () => {
    root.render(
      <FullscreenPreview
        asset={edited}
        deleteAsset={() => {}}
        nextAsset={null}
        onClose={() => {}}
        onPreviewAsset={() => {}}
        previousAsset={null}
        purgeAsset={() => {}}
        sourceAsset={original}
        updateAssetStatus={() => {}}
      />,
    );
  });
}

function viewport() {
  return document.body.querySelector(".preview-zoom-viewport");
}

async function wheel(node) {
  await act(async () => {
    node.dispatchEvent(new WheelEvent("wheel", { bubbles: true, cancelable: true, clientX: 10, clientY: 10, deltaY: -1 }));
  });
}

const panes = () => [...document.body.querySelectorAll(".preview-compare-pane .preview-zoom-viewport")];
const transforms = () => panes().map((pane) => pane.querySelector(".preview-zoom-inner").style.transform);
const control = (label) => document.body.querySelector(`.preview-zoom-controls [aria-label="${label}"]`);
const click = (node) => act(async () => node.click());
const toggleCompare = () => click(document.body.querySelector(".preview-compare-toggle"));

async function pointer(node, type, clientX, clientY) {
  await act(async () => {
    node.dispatchEvent(new MouseEvent(type, { bubbles: true, clientX, clientY }));
  });
}

beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
});

afterEach(() => {
  if (root) {
    act(() => root.unmount());
    root = null;
  }
  container.remove();
});

describe("FullscreenPreview zoom viewport lifecycle (sc-21905)", () => {
  it("rebinds the native wheel listener to the replacement viewport after compare mode", async () => {
    const addSpy = vi.spyOn(HTMLElement.prototype, "addEventListener");
    const removeSpy = vi.spyOn(HTMLElement.prototype, "removeEventListener");
    try {
      await renderPreview();
      const firstViewport = viewport();

      await act(async () => {
        document.body.querySelector(".preview-compare-toggle").click();
      });
      expect(firstViewport.isConnected).toBe(false);

      await act(async () => {
        document.body.querySelector(".preview-compare-toggle").click();
      });
      const replacementViewport = viewport();
      expect(replacementViewport).not.toBe(firstViewport);
      await wheel(replacementViewport);
      expect(replacementViewport.classList).toContain("zoomed");

      const wheelAddsOn = (node) =>
        addSpy.mock.calls.filter(([type], index) => type === "wheel" && addSpy.mock.instances[index] === node);
      const wheelRemovesOn = (node) =>
        removeSpy.mock.calls.filter(([type], index) => type === "wheel" && removeSpy.mock.instances[index] === node);
      const firstWheelAdds = wheelAddsOn(firstViewport);
      const replacementWheelAdds = wheelAddsOn(replacementViewport);
      expect(firstWheelAdds).toHaveLength(1);
      expect(replacementWheelAdds).toHaveLength(1);
      expect(wheelRemovesOn(firstViewport)).toContainEqual(["wheel", firstWheelAdds[0][1]]);
    } finally {
      addSpy.mockRestore();
      removeSpy.mockRestore();
    }
  });
});

describe("FullscreenPreview compare zoom", () => {
  // Two 400x300 panes, the edited one to the right of the original.
  beforeEach(() => {
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function rect() {
      const left = panes().indexOf(this) === 1 ? 412 : 0;
      return { left, top: 0, width: 400, height: 300, right: left + 400, bottom: 300, x: left, y: 0 };
    });
  });
  afterEach(() => vi.restoreAllMocks());

  it.each([
    ["original", 0, 100],
    ["edited", 1, 512],
  ])("zooms both panes at the same image point from a wheel over the %s", async (_name, index, clientX) => {
    await renderPreview();
    await toggleCompare();
    expect(panes()).toHaveLength(2);

    await act(async () => {
      panes()[index].dispatchEvent(
        new WheelEvent("wheel", { bubbles: true, cancelable: true, clientX, clientY: 50, deltaY: -1 }),
      );
    });

    // Anchored at (100, 50) within whichever pane was under the cursor.
    const [first, second] = transforms();
    expect(first).toBe("translate(-20px, -10px) scale(1.2)");
    expect(second).toBe(first);
  });

  it.each([
    ["original", 0],
    ["edited", 1],
  ])("pans both panes when the %s is dragged", async (_name, index) => {
    await renderPreview();
    await toggleCompare();
    await click(control("Zoom in"));
    expect(transforms()).toEqual(Array(2).fill("translate(-40px, -30px) scale(1.2)"));

    const pane = panes()[index];
    await pointer(pane, "pointerdown", 200, 100);
    await pointer(pane, "pointermove", 215, 90);
    await pointer(pane, "pointerup", 215, 90);
    await pointer(pane, "pointermove", 300, 300);
    expect(transforms()).toEqual(Array(2).fill("translate(-25px, -40px) scale(1.2)"));
  });

  it("drives both panes from the zoom controls and resets when compare is left", async () => {
    await renderPreview();
    await toggleCompare();
    await click(control("Zoom in"));
    await click(control("Fit to view"));
    expect(transforms()).toEqual(Array(2).fill("translate(0px, 0px) scale(1)"));

    await click(control("Zoom in"));
    await toggleCompare();
    expect(panes()).toHaveLength(0);
    expect(viewport().classList).not.toContain("zoomed");
  });

  it("fits images of different resolutions to their panes by ratio", async () => {
    await renderPreview();
    await toggleCompare();
    const sizes = [[4000, 3000], [1024, 768]];
    for (const [index, pane] of panes().entries()) {
      const img = pane.querySelector("img");
      Object.defineProperty(img, "naturalWidth", { value: sizes[index][0] });
      Object.defineProperty(img, "naturalHeight", { value: sizes[index][1] });
      await act(async () => img.dispatchEvent(new Event("load")));
    }
    for (const pane of panes()) {
      const inner = pane.querySelector(".preview-zoom-inner");
      expect(inner.classList).toContain("uniform-fit");
      expect(Number(inner.style.getPropertyValue("--image-ratio"))).toBeCloseTo(4 / 3);
    }
  });
});
