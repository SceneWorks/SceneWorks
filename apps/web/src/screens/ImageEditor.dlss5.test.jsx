import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// A Konva stand-in that records the images the editor draws.
const konva = vi.hoisted(() => ({ images: new Map(), next: 0 }));
vi.mock("react-konva", async () => {
  const React = await import("react");
  const group = ({ children }) => React.createElement("div", null, children);
  const Image = React.forwardRef(function KonvaImageStub(props, ref) {
    const id = React.useRef(null);
    id.current ??= (konva.next += 1);
    React.useImperativeHandle(ref, () => ({ cache() {}, clearCache() {}, getLayer: () => ({ batchDraw() {} }) }), []);
    React.useEffect(() => {
      konva.images.set(id.current, props);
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
import { blobBytes, decodePng, encodePng, fakeImageFromPng, makeCanvas } from "../testUtils/rgbaCanvas.js";
import { ImageEditor } from "./ImageEditor.jsx";

// The canvas stand-in draws every pixel in JavaScript, and the tool needs a picture of 256 px or more.
vi.setConfig({ testTimeout: 30_000 });

const WIDTH = 320;
const HEIGHT = 256;
const asset = { id: "a", projectId: "p", type: "image", displayName: "a", file: { path: "a.png", mimeType: "image/png" } };
const worker = (gpuId, ...capabilities) => ({ gpuId, status: "idle", capabilities: ["gpu", ...capabilities] });

let container;
let root;
let context;
let submitted;

const ORIGINAL = [40, 120, 200];
const RESULT = [200, 60, 20];

// Every other pixel has the given alpha, the rest are opaque.
function png(width, height, alpha, color) {
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < pixels.length; i += 4) pixels.set([...color, i % 8 ? 255 : alpha], i);
  const blob = new Blob(["png"], { type: "image/png" });
  blob.__bytes = encodePng(width, height, pixels);
  return blob;
}

beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  konva.images.clear();
  ({ container, root } = mountRoot());
  const createElement = document.createElement.bind(document);
  vi.spyOn(document, "createElement").mockImplementation((tag, options) =>
    tag === "canvas" ? makeCanvas() : createElement(tag, options),
  );
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(800);
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(600);
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  submitted = [];
  const noop = () => {};
  context = {
    activeProject: { id: "p", name: "P" }, assets: [asset], characters: [], jobs: [], imageModels: [], token: "",
    requestedGpu: "auto", setPreviewAsset: noop, purgeAsset: vi.fn(async () => {}), registerLeaveGuard: () => noop,
    importAsset: vi.fn(async (file) => ({ id: "scratch", projectId: "p", file })), jobAction: vi.fn(),
    trackEditorScratchOp: vi.fn(), releaseEditorScratchOp: vi.fn(), registerEditorScratchClaim: () => noop,
    editorLaunch: { id: 1, assetId: "a" }, clearEditorLaunch: noop, visibleWorkers: [worker("0"), worker("1", "image_dlss5")],
  };
});

afterEach(async () => {
  await unmountRoot(root, container);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const until = (check) => vi.waitFor(async () => {
  await act(async () => {});
  return check();
}, { timeout: 10_000 });
const button = (label) => [...container.querySelectorAll("button")].find((el) => el.textContent.trim() === label);
const press = (label) => act(async () => button(label).click());
const field = (label) =>
  [...container.querySelectorAll("label")].find((el) => el.textContent.startsWith(label)).querySelector("input");
const slide = (label, value) =>
  act(async () => {
    const input = field(label);
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, String(value));
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
const layers = () => [...konva.images.values()].filter(({ name }) => name === "editor-image");
const render = (changes = {}) => {
  Object.assign(context, changes);
  return act(async () =>
    root.render(<AppContext.Provider value={{ ...context }}><ImageEditor /></AppContext.Provider>),
  );
};

async function open({ alpha = 255, width = WIDTH, height = HEIGHT, ...changes } = {}) {
  const original = png(width, height, alpha, ORIGINAL);
  const result = png(width, height, alpha, RESULT);
  vi.stubGlobal("fetch", vi.fn(async (url, options) => {
    if (options?.method === "POST") submitted.push({ url: String(url), body: JSON.parse(options.body) });
    return {
      ok: true, status: 200, headers: new Headers({ "content-type": "application/json" }),
      blob: async () => (String(url).includes("result") ? result : original), json: async () => ({ id: "job" }), text: async () => JSON.stringify({ id: "job" }),
    };
  }));
  await render(changes);
  await until(() => expect(layers()).toHaveLength(1));
  await press("DLSS 5");
}

const jobPosts = () => submitted.filter(({ url }) => url.endsWith("/api/v1/jobs"));
const finish = (job) => render({ jobs: [{ id: "job", projectId: "p", type: "image_dlss5", ...job }] });

it("adds the result on top as one undoable layer and records the settings", async () => {
  await open({ alpha: 128 });
  const before = layers()[0];
  await press("Cinematic");
  await slide("Strength", 1.5);
  await act(async () => field("Adjust skin separately").click());
  await slide("Skin detail", 0.5);
  await press("Apply DLSS 5");
  await until(() => expect(jobPosts()).toHaveLength(1));

  const settings = { style: "cinematic", strength: 1.5, structure: 1, tone: 1, skin: 0.5 };
  expect(jobPosts()[0].body).toMatchObject({
    type: "image_dlss5",
    requestedGpu: "auto",
    fromImageEditor: true,
    payload: { projectId: "p", sourceAssetId: "scratch", settings },
  });
  expect(container.textContent).toContain("Applying DLSS 5…");

  await finish({ status: "completed", result: { assets: [{ ...asset, id: "result", file: { ...asset.file, path: "result.png" } }] } });
  await until(() => expect(layers()).toHaveLength(2));
  // The opened picture is still there, untouched. The result takes its transparency from it.
  expect(layers()[0]).toMatchObject({ image: before.image, visible: true, globalCompositeOperation: "source-over" });
  expect(layers()[1]).toMatchObject({ globalCompositeOperation: "source-atop", opacity: 1 });
  expect(layers()[1].image).toMatchObject({ naturalWidth: WIDTH, naturalHeight: HEIGHT });
  expect(context.releaseEditorScratchOp).toHaveBeenCalledOnce();

  context.importAsset.mockClear();
  await press("Save");
  await until(() => expect(context.importAsset).toHaveBeenCalledOnce());
  const { data } = decodePng(await blobBytes(context.importAsset.mock.calls[0][0]));
  expect([...data.slice(0, 8)]).toEqual([...RESULT, 128, ...RESULT, 255]);
  expect(JSON.stringify(context.importAsset.mock.calls[0][1])).toContain(
    JSON.stringify({ op: "dlss5", ...settings }),
  );

  await act(async () => container.querySelector('button[title^="Undo"]').click());
  await until(() => expect(layers()).toHaveLength(1));
});

it("sends the plain defaults and draws an opaque result normally", async () => {
  await open();
  await press("Apply DLSS 5");
  await until(() => expect(jobPosts()).toHaveLength(1));
  expect(jobPosts()[0].body.payload.settings).toEqual({ style: "default", strength: 1, structure: 1, tone: 1 });
  await finish({ status: "completed", result: { assets: [{ ...asset, id: "result", file: { ...asset.file, path: "result.png" } }] } });
  await until(() => expect(layers()).toHaveLength(2));
  expect(layers()[1].globalCompositeOperation).toBe("source-over");
});

it.each([
  ["failed", { error: "Not enough GPU memory for DLSS 5." }, "Not enough GPU memory for DLSS 5."],
  ["canceled", { message: "DLSS 5 canceled." }, "DLSS 5 canceled."],
])("leaves the document unchanged when the job is %s", async (status, detail, shown) => {
  await open();
  await press("Apply DLSS 5");
  await until(() => expect(jobPosts()).toHaveLength(1));
  await finish({ status: "running", progress: 0.3 });
  await press("Cancel");
  expect(context.jobAction).toHaveBeenCalledWith(expect.objectContaining({ id: "job" }), "cancel");
  await finish({ status, ...detail });
  await until(() => expect(container.textContent).toContain(shown));
  expect(layers()).toHaveLength(1);
  expect(container.querySelector('button[title^="Undo"]').disabled).toBe(true);
});

it.each([
  ["no worker is set up", { visibleWorkers: [worker("0")] }, "DLSS 5 is not set up."],
  ["the chosen GPU can't run it", { requestedGpu: "0" }, "GPU 0 can't run DLSS 5."],
  ["the image is too small", { width: 320, height: 200 }, "at least 256 pixels"],
])("can't start when %s", async (_, changes, reason) => {
  await open(changes);
  expect(button("Apply DLSS 5").disabled).toBe(true);
  expect(container.textContent).toContain(reason);
});

it("is not offered on a Mac", async () => {
  await open({ macCapabilities: { platform: "windows", features: {} } });
  expect(button("DLSS 5")).toBeTruthy();
  await render({ macCapabilities: { platform: "macos", features: {} } });
  expect(button("DLSS 5")).toBeUndefined();
});
