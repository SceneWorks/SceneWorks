// SW-7499 — the Image Editor reports its sub-view to the help icon: the Keyboard shortcuts list
// while it is open, then the selected tool once an image is open.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { contexts, topics } from "virtual:help-topics";

vi.mock("react-konva", async () => {
  const React = await import("react");
  const group = ({ children }) => React.createElement("div", null, children);
  const Image = React.forwardRef(function KonvaImageStub(props, ref) {
    React.useImperativeHandle(ref, () => ({ cache() {}, clearCache() {}, getLayer: () => ({ batchDraw() {} }) }), []);
    return React.createElement("i", { "data-konva-image": props.name });
  });
  return { Stage: group, Layer: group, Group: group, Image, Line: () => null, Rect: () => null, Transformer: () => null };
});
vi.mock("../imageDimensions.js", async (load) => ({
  ...(await load()),
  blobToImage: vi.fn(async (blob) => ({ image: fakeImageFromPng(blob.__bytes), objectUrl: "blob:x" })),
}));

import { AppContext } from "../context/AppContext.js";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { reportedSubViews } from "../help/useHelpSubView.js";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { encodePng, fakeImageFromPng, makeCanvas } from "../testUtils/rgbaCanvas.js";
import { ImageEditor } from "./ImageEditor.jsx";

const asset = { id: "a", projectId: "p", type: "image", displayName: "a", file: { path: "a.png", mimeType: "image/png" } };
const noop = () => {};
const baseContext = {
  activeProject: { id: "p", name: "P" }, assets: [asset], characters: [], jobs: [], imageModels: [], token: "",
  requestedGpu: "auto", setPreviewAsset: noop, purgeAsset: vi.fn(async () => {}), registerLeaveGuard: () => noop,
  importAsset: vi.fn(async (file) => ({ id: "scratch", projectId: "p", file })), jobAction: vi.fn(),
  trackEditorScratchOp: vi.fn(), releaseEditorScratchOp: vi.fn(), registerEditorScratchClaim: () => noop,
  clearEditorLaunch: noop, visibleWorkers: [],
};

let root, container, shell;
function Shell({ children }) {
  shell = useHelpActions(noop);
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}
const target = () => resolveHelpTarget({ contexts, topics }, {
  mode: "advanced", page: "ImageEditor",
  subView: reportedSubViews({ mode: "advanced", page: "ImageEditor", reports: [...shell.reports] }),
});
const button = (label) => [...container.querySelectorAll("button")].find((el) => el.textContent.trim() === label);
const press = (label) => act(async () => button(label).click());

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  ({ container, root } = mountRoot());
  const createElement = document.createElement.bind(document);
  vi.spyOn(document, "createElement").mockImplementation((tag, options) =>
    tag === "canvas" ? makeCanvas() : createElement(tag, options),
  );
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(800);
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(600);
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  const blob = new Blob(["png"], { type: "image/png" });
  blob.__bytes = encodePng(64, 64, new Uint8ClampedArray(64 * 64 * 4).fill(200));
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true, status: 200, headers: new Headers({ "content-type": "application/json" }),
    blob: async () => blob, json: async () => ({}), text: async () => "{}",
  })));
});
afterEach(async () => { await unmountRoot(root, container); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const render = (context) => act(async () => root.render(
  <Shell><AppContext.Provider value={context}><ImageEditor /></AppContext.Provider></Shell>,
));

it("opens the page section with no image, and the shortcuts list's section while it is open", async () => {
  await render(baseContext);
  expect(target()).toEqual({ topic: "image-editor", anchor: null });
  expect(container.querySelector('a.help-link[href="#help/image-editor/opening-an-image"]')).not.toBeNull();
  await press("⌨");
  expect(target()).toEqual({ topic: "image-editor", anchor: "keyboard-shortcuts" });
  await press("⌨");
  expect(target()).toEqual({ topic: "image-editor", anchor: null });
});

it("opens the selected tool's section once an image is open", async () => {
  await render({ ...baseContext, editorLaunch: { id: 1, assetId: "a" } });
  await vi.waitFor(async () => {
    await act(async () => {});
    expect(container.querySelector("[data-konva-image]")).not.toBeNull();
  }, { timeout: 10_000 });
  expect(target()).toEqual({ topic: "image-editor", anchor: "move" });
  for (const [label, anchor] of [["Crop", "crop"], ["Color grade", "color-grade"], ["De-AI", "de-ai"], ["AI Edit", "ai-edit"]]) {
    await press(label);
    expect(target(), label).toEqual({ topic: "image-editor", anchor });
  }
  // The AI Edit panel links its missing-model note to help.
  expect(container.querySelector('a.help-link[href="#help/image-editor/ai-edit"]')).not.toBeNull();
  // The shortcuts list outranks the tool while it is open.
  await press("⌨");
  expect(target()).toEqual({ topic: "image-editor", anchor: "keyboard-shortcuts" });
});
