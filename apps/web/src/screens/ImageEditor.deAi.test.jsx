import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// A Konva stand-in that shows what the editor asked Konva to draw.
const konva = vi.hoisted(() => ({ images: new Map(), batchDraw: null, next: 0 }));
vi.mock("react-konva", async () => {
  const React = await import("react");
  const group = ({ children }) => React.createElement("div", null, children);
  const Image = React.forwardRef(function KonvaImageStub(props, ref) {
    const id = React.useRef(null);
    id.current ??= (konva.next += 1);
    React.useImperativeHandle(ref, () => ({
      cache() {}, clearCache() {}, getLayer: () => ({ batchDraw: () => konva.batchDraw(id.current) }),
    }), []);
    React.useEffect(() => {
      konva.images.set(id.current, { ...props, id: id.current });
      return () => { konva.images.delete(id.current); };
    });
    return null;
  });
  return { Stage: group, Layer: group, Group: group, Image, Line: () => null, Rect: () => null, Transformer: () => null };
});
vi.mock("../imageDimensions.js", async (load) => ({
  ...(await load()),
  blobToImage: vi.fn(async (blob) => ({ image: fakeImageFromPng(blob.__bytes), objectUrl: "blob:x" })),
}));

import { AppContext } from "../context/AppContext.js";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { encodePng, fakeImageFromPng, makeCanvas } from "../testUtils/rgbaCanvas.js";
import { ImageEditor } from "./ImageEditor.jsx";

let container;
let root;

beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  konva.images.clear();
  konva.batchDraw = vi.fn();
  ({ container, root } = mountRoot());
  const createElement = document.createElement.bind(document);
  vi.spyOn(document, "createElement").mockImplementation((tag, options) =>
    tag === "canvas" ? makeCanvas() : createElement(tag, options),
  );
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(800);
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(600);
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});

  const pixels = new Uint8ClampedArray(32 * 32 * 4);
  for (let i = 0; i < pixels.length; i += 4) pixels.set([40 + (i % 128), 120, 200, i % 8 ? 255 : 128], i);
  const blob = new Blob(["png"], { type: "image/png" });
  blob.__bytes = encodePng(32, 32, pixels);
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, status: 200, blob: async () => blob, json: async () => ({}) })));
});

afterEach(async () => {
  await unmountRoot(root, container);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const until = (check) => vi.waitFor(async () => {
  await act(async () => {});
  return check();
});
const button = (label) => [...container.querySelectorAll("button")].find((el) => el.textContent === label);
const drawn = () => [...konva.images.values()];
const preview = () => drawn().find(({ name }) => name !== "editor-image");
const layers = () => drawn().filter(({ name }) => name === "editor-image");
const applyReady = () => until(() => expect(button("Apply")?.disabled).toBe(false));

it("draws the De-AI preview, redraws it when a slider moves, and hides the result it replaces", async () => {
  const noop = () => {};
  const asset = { id: "a", projectId: "p", type: "image", displayName: "a", file: { path: "a.png", mimeType: "image/png" } };
  const context = {
    activeProject: { id: "p", name: "P" }, assets: [asset], characters: [], jobs: [], imageModels: [], token: "",
    requestedGpu: "auto", setPreviewAsset: noop, importAsset: noop, purgeAsset: noop, registerLeaveGuard: () => noop,
    trackEditorScratchOp: noop, releaseEditorScratchOp: noop, registerEditorScratchClaim: () => noop,
    editorLaunch: { id: 1, assetId: "a" }, clearEditorLaunch: noop,
  };
  await act(async () => root.render(<AppContext.Provider value={context}><ImageEditor /></AppContext.Provider>));
  await until(() => expect(layers()).toHaveLength(1));
  expect(preview()).toBeUndefined();

  await act(async () => button("De-AI").click());
  await applyReady();
  // The picture is partly transparent, so the preview must not add alpha of its own.
  expect(preview()).toMatchObject({ globalCompositeOperation: "source-atop" });
  const { id, image } = preview();
  expect(konva.batchDraw).toHaveBeenCalledWith(id);

  konva.batchDraw.mockClear();
  const before = new Uint8ClampedArray(image.data);
  const select = [...container.querySelectorAll("label")].find((el) => el.textContent.startsWith("Color preset")).querySelector("select");
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value").set.call(select, "faded");
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await applyReady();
  expect(preview().image).toBe(image);
  expect(image.data).not.toEqual(before);
  expect(konva.batchDraw).toHaveBeenCalledWith(id);

  await act(async () => button("Apply").click());
  await until(() => expect(layers()).toHaveLength(2));
  expect(preview()).toBeUndefined();
  expect(layers().map(({ visible }) => visible)).toEqual([true, true]);

  await act(async () => button("De-AI").click());
  await applyReady();
  expect(layers().map(({ visible }) => visible)).toEqual([true, false]);

  const field = (label) => [...container.querySelectorAll("label")]
    .find((node) => node.textContent.startsWith(label)).querySelector("input");
  await act(async () => field("Camera effects").click());
  await act(async () => {
    const lens = field("Lens distortion");
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(lens, "1");
    lens.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await applyReady();
  expect(preview()).toMatchObject({ globalCompositeOperation: "source-over" });
  expect(layers().map(({ visible }) => visible)).toEqual([false, false]);

  await act(async () => button("Apply").click());
  await until(() => expect(preview()).toBeUndefined());
  expect(layers().map(({ visible }) => visible)).toEqual([false, true]);
});
