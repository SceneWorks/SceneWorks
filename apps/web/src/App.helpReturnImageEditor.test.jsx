// E4, SW-7511 — Back from Help returns to the Image Editor with the image and the tool the user
// left. Help replaces the page, so the editor remounts on the way back; it reopens the image and
// selects the tool from what it reported (useHelpSubView / useRestoredSubView).

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

vi.mock("react-konva", async () => {
  const React = await import("react");
  const group = ({ children }) => React.createElement("div", null, children);
  const Image = React.forwardRef(function KonvaImageStub(props, ref) {
    React.useImperativeHandle(ref, () => ({ cache() {}, clearCache() {}, getLayer: () => ({ batchDraw() {} }) }), []);
    return React.createElement("i", { "data-konva-image": props.name });
  });
  return { Stage: group, Layer: group, Group: group, Image, Line: () => null, Rect: () => null, Transformer: () => null };
});
vi.mock("./imageDimensions.js", async (load) => ({
  ...(await load()),
  blobToImage: vi.fn(async (blob) => ({ image: fakeImageFromPng(blob.__bytes), objectUrl: "blob:x" })),
}));

import { App } from "./App.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { encodePng, fakeImageFromPng, makeCanvas } from "./testUtils/rgbaCanvas.js";

const ASSET = {
  id: "asset-1", projectId: "project", type: "image", displayName: "Harbour at dusk", tags: [], status: {}, createdAt: "2026-12-01T00:00:00Z",
  file: { path: "harbour.png", mimeType: "image/png" },
};
const SAVED = { ...ASSET, id: "asset-2", displayName: "Harbour, edited", createdAt: "2026-12-02T00:00:00Z", file: { path: "harbour-edited.png", mimeType: "image/png" } };

let root, container, saved, mediaGone;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  saved = null;
  mediaGone = false;
  window.innerWidth = 1440;
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  const createElement = document.createElement.bind(document);
  vi.spyOn(document, "createElement").mockImplementation((tag, options) =>
    tag === "canvas" ? makeCanvas() : createElement(tag, options),
  );
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(800);
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(600);
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  const image = new Blob(["png"], { type: "image/png" });
  image.__bytes = encodePng(64, 64, new Uint8ClampedArray(64 * 64 * 4).fill(200));
  vi.stubGlobal("fetch", vi.fn(async (url, init) => {
    const path = new URL(url).pathname;
    if (path.endsWith(".png") && mediaGone) return { ok: false, status: 404, headers: new Headers(), json: async () => ({}) };
    if (path.endsWith(".png")) return { ok: true, status: 200, headers: new Headers({ "content-type": "image/png" }), blob: async () => image };
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project", name: "Project" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/projects/project/assets")) return response(init?.method === "POST" ? (saved = SAVED) : [saved, ASSET].filter(Boolean));
    return response([]);
  }));
});
afterEach(async () => {
  await unmountRoot(root, container);
  window.history.replaceState(null, "", "/");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
const button = (label, scope = document.body) => [...scope.querySelectorAll("button")].find((element) => element.textContent.trim() === label);
const topbarTitle = () => container.querySelector(".topbar-title h1")?.textContent;
const imageShown = () => container.querySelector("[data-konva-image]") !== null;
const docName = () => container.querySelector(".ie-doc-name")?.textContent;
const selectedTool = () => container.querySelector('.ie-acc-head[data-active="true"] .ie-acc-label')?.textContent;

async function waitForImage() {
  await vi.waitFor(async () => {
    await act(async () => {});
    expect(imageShown()).toBe(true);
  }, { timeout: 3_000 });
}

async function openLibraryImage() {
  await act(async () => root.render(<App />));
  await settle();
  await click(navItem("Image Editor"));
  await click(button("Open", container));
  await click(button("Asset Library", document.body.querySelector(".dataset-add-modal")));
  await click(document.body.querySelector('.dataset-add-grid [role="option"]'));
  await click(button("Open", document.body.querySelector(".dataset-add-modal")));
  await waitForImage();
}

async function openUpload() {
  await click(button("Open", container));
  const bytes = encodePng(32, 32, new Uint8ClampedArray(32 * 32 * 4).fill(90));
  const upload = new File([bytes], "pier.png", { type: "image/png" });
  upload.__bytes = bytes;
  const input = document.body.querySelector(".dataset-add-dropzone input[type=file]");
  await act(async () => {
    Object.defineProperty(input, "files", { configurable: true, value: [upload] });
    input.dispatchEvent(new window.Event("change", { bubbles: true }));
  });
  await waitForImage();
}

// Back/forward: the browser fires popstate in a later task.
async function travel(step) {
  const before = window.location.href;
  await act(async () => {
    window.history.go(step);
    for (let tick = 0; tick < 50 && window.location.href === before; tick += 1) await new Promise((resolve) => setTimeout(resolve, 1));
    await new Promise((resolve) => setTimeout(resolve, 1));
  });
  await settle();
}

it.each([
  ["Back to Image Editor", async () => { expect(container.querySelector(".help-back").textContent).toBe("Back to Image Editor"); await click(container.querySelector(".help-back")); }],
  ["the browser's Back", () => travel(-1)],
])("returns to the Image Editor with the same image and tool (%s)", async (_way, goBack) => {
  await openLibraryImage();
  await click(button("Color grade", container));
  expect(selectedTool()).toBe("Color grade");

  await click(container.querySelector(".topbar .topbar-help"));
  expect(topbarTitle()).toBe("Help");
  expect(imageShown()).toBe(false);

  await goBack();
  expect(topbarTitle()).toBe("Image Editor");
  await waitForImage();
  expect(docName()).toBe("Harbour at dusk");
  expect(selectedTool()).toBe("Color grade");

  // Only the way back restores: a later visit starts empty.
  await click(navItem("Queue"));
  await click(navItem("Image Editor"));
  await act(async () => {});
  expect(imageShown()).toBe(false);
});

// Unsaved edits do not come back: Help opens only after the page leave guard has the user
// discard them. Back then reopens the source image with the tool that was selected.
it("returns to the source image and tool after unsaved edits were discarded to open Help", async () => {
  await openLibraryImage();
  await click(button("Transform", container));
  await click(button("Flip horizontal", container));

  await click(container.querySelector(".topbar .topbar-help"));
  expect(document.body.querySelector("#app-confirm-title")?.textContent).toBe("Leave Image Editor?");
  await click(button("Discard & leave"));
  expect(topbarTitle()).toBe("Help");

  await click(container.querySelector(".help-back"));
  await waitForImage();
  expect(docName()).toBe("Harbour at dusk");
  expect(selectedTool()).toBe("Transform");
});

// An image opened from a file has no library copy; Back reopens the same uploaded file.
it("returns to an uploaded image and its tool", async () => {
  await act(async () => root.render(<App />));
  await settle();
  await click(navItem("Image Editor"));
  await openUpload();
  await click(button("Crop", container));

  await click(container.querySelector(".topbar .topbar-help"));
  await click(container.querySelector(".help-back"));
  await waitForImage();
  expect(docName()).toBe("pier.png");
  expect(selectedTool()).toBe("Crop");
});

// After a Save the editor shows the saved copy; Back reopens that copy, not the original.
it("returns to the saved copy of an edited image", async () => {
  await openLibraryImage();
  await click(button("Transform", container));
  await click(button("Flip horizontal", container));
  await click(button("Save", container));
  await settle();

  await click(container.querySelector(".topbar .topbar-help"));
  expect(topbarTitle()).toBe("Help");
  await click(container.querySelector(".help-back"));
  await waitForImage();
  expect(docName()).toBe("Harbour, edited");
  expect(selectedTool()).toBe("Transform");
});

// A library image that cannot load on the way back leaves the editor empty, and the tool it had
// is not carried over to the next image the user opens.
it("does not carry the tool to another image when the image cannot reopen", async () => {
  await openLibraryImage();
  await click(button("Color grade", container));
  await click(container.querySelector(".topbar .topbar-help"));
  mediaGone = true;
  await click(container.querySelector(".help-back"));
  await vi.waitFor(() => expect(container.textContent).toContain("Failed to load asset (404)"));
  expect(imageShown()).toBe(false);

  await openUpload();
  expect(docName()).toBe("pier.png");
  expect(selectedTool()).toBe("Move");
});
