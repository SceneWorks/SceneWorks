import React, { act, useCallback, useRef, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../imageDimensions.js", () => ({
  blobToImage: vi.fn(async (blob) => ({ image: fakeImageFromPng(blob.__bytes), objectUrl: `blob:${(urls += 1)}` })),
}));

import { addLayer, createLayer, setLayerProps, singleLayerWorking } from "../../imageLayers.js";
import { mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { encodePng, fakeImage, fakeImageFromPng, makeCanvas } from "../../testUtils/rgbaCanvas.js";
import { DE_AI_DEFAULTS } from "./deAiMath.js";
import { compositeWorkingToCanvas } from "./export.js";
import { EditorDeAiPanel } from "./EditorDeAiPanel.jsx";
import { DE_AI_SETTINGS_KEY, useDeAiTool } from "./useDeAiTool.js";
import { useEditorHistory } from "./useEditorHistory.js";

let urls = 0;

function bitmap(width, height, alpha = () => 255) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const x = i % width;
    data.set([60 + x * 5, 110, x % 2 ? 90 : 140, alpha(x)], i * 4);
  }
  const blob = new Blob(["png"]);
  blob.__bytes = encodePng(width, height, data);
  return { image: fakeImage(width, height, data), blob, objectUrl: `blob:${(urls += 1)}` };
}

const openDocument = (width = 24, height = 16, alpha) =>
  singleLayerWorking({ id: "layer_1", ...bitmap(width, height, alpha), source: { name: "a.png" } });

describe("useDeAiTool", () => {
  let container;
  let root;
  let editor;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    ({ container, root } = mountRoot());
    const createElement = document.createElement.bind(document);
    vi.spyOn(document, "createElement").mockImplementation((tag, options) =>
      tag === "canvas" ? makeCanvas() : createElement(tag, options),
    );
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.restoreAllMocks();
  });

  // The editor's own document state and undo history around the hook and its panel.
  function Harness({ initial }) {
    const [working, setWorking] = useState(initial);
    const [tool, setTool] = useState("move");
    const [edits, setEdits] = useState([]);
    const [dirty, setDirty] = useState(false);
    const [status, setStatus] = useState({});
    const refs = {
      workingRef: useRef(working), layerIdRef: useRef(1), editsRef: useRef(edits), dirtyRef: useRef(false),
      savedAssetIdRef: useRef(null), boxesRef: useRef([]), boxColorRef: useRef(null), boxIdRef: useRef(0),
      checkpointRef: useRef(null), needsFitRef: useRef(false), aiOpRef: useRef(null),
    };
    refs.workingRef.current = working;
    refs.editsRef.current = edits;
    const noop = useCallback(() => {}, []);
    const history = useEditorHistory({
      ...refs, setEdits, setDirty, setSavedAssetId: noop, setBoxes: noop, setBoxColor: noop, setSelectedBoxId: noop,
      resetEditorOverlays: () => setTool("move"), setWorking, setStatus,
    });
    const deAi = useDeAiTool({
      working, workingRef: refs.workingRef, tool, checkpoint: history.checkpoint,
      nextLayerId: () => `layer_${(refs.layerIdRef.current += 1)}`, setWorking, setTool, setEdits, setDirty, setStatus,
    });
    editor = { working, setWorking, tool, setTool, edits, dirty, status, history, deAi };
    return tool === "deai" ? <EditorDeAiPanel actualSize={noop} working={working} {...deAi} /> : null;
  }

  const open = async (initial) => {
    await act(async () => root.render(<Harness initial={initial} key={(urls += 1)} />));
    await act(async () => editor.setTool("deai"));
  };
  const rendered = () => vi.waitFor(async () => {
    await act(async () => {});
    expect(editor.status.error ?? "").toBe("");
    expect(editor.deAi.deAiReady).toBe(true);
  });
  const shownPixels = () => new Uint8ClampedArray(editor.deAi.deAiPreview.canvas.data);
  const documentPixels = () => compositeWorkingToCanvas(editor.working).data;
  const field = (label) =>
    [...container.querySelectorAll("label")].find((el) => el.textContent.startsWith(label)).querySelector("input, select");
  const change = async (label, value) => {
    const input = field(label);
    const prototype = input.tagName === "SELECT" ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    await act(async () => {
      Object.getOwnPropertyDescriptor(prototype, "value").set.call(input, String(value));
      input.dispatchEvent(new Event(input.tagName === "SELECT" ? "change" : "input", { bubbles: true }));
    });
  };
  const button = (label) => [...container.querySelectorAll("button")].find((el) => el.textContent === label);
  const apply = async () => {
    await act(async () => button("Apply").click());
    await vi.waitFor(async () => {
      await act(async () => {});
      expect(editor.tool).toBe("move");
    });
  };

  it("previews the recipe on opening, and every control changes the preview", async () => {
    // Large enough that the size-scaled recipe survives rounding to whole levels.
    await open(openDocument(160, 160));
    await rendered();
    let before = shownPixels();
    expect(before).not.toEqual(documentPixels());
    for (const [label, value] of [
      ["Grain", 3], ["Shadow noise", 10], ["Midtone noise", 10], ["Highlight noise", 10],
      ["High pass radius", 10], ["Sharpening", 1], ["Color preset", "faded"], ["Preset strength", 0.4],
    ]) {
      await change(label, value);
      await rendered();
      expect(shownPixels().some((v, i) => v !== before[i]), label).toBe(true);
      before = shownPixels();
    }
  });

  it("applies exactly the previewed pixels as one De-AI layer, and one undo removes it", async () => {
    await open(openDocument());
    await change("Color preset", "warmPortrait");
    await rendered();
    const original = documentPixels();
    const shown = shownPixels();
    await apply();
    expect(editor.working.layers.map(({ name }) => name)).toEqual(["Background", "De-AI"]);
    expect(documentPixels()).toEqual(shown);
    expect(editor.dirty).toBe(true);
    expect(editor.edits).toEqual([expect.objectContaining({ op: "deAi", preset: "warmPortrait", sharpening: 0.3, seed: expect.any(Number) })]);

    await act(async () => editor.history.undo());
    expect(editor.working.layers.map(({ name }) => name)).toEqual(["Background"]);
    expect(documentPixels()).toEqual(original);
    expect(editor.history.historyFlags.canUndo).toBe(false);
    expect(editor.edits).toEqual([]);
  });

  it("keeps the document's transparency, soft edges included", async () => {
    await open(openDocument(24, 16, (x) => [0, 64, 128, 255][Math.floor(x / 6)]));
    await change("Color preset", "faded");
    await rendered();
    const alpha = documentPixels().filter((_, i) => i % 4 === 3);
    await apply();
    expect(documentPixels().filter((_, i) => i % 4 === 3)).toEqual(alpha);
  });

  it("works from everything visible, and a second run replaces the first instead of stacking on it", async () => {
    let doc = openDocument();
    doc = addLayer(doc, createLayer({ id: "hidden", name: "Hidden", ...bitmap(24, 16), visible: false }));
    await open(doc);
    await change("Color preset", "faded");
    await rendered();
    const once = shownPixels();
    await apply();
    await act(async () => editor.setTool("deai"));
    await change("Grain", 0);
    await change("Sharpening", 0);
    await rendered();
    // Same preset over the untouched background: the tiny image's recipe rounds to nothing else.
    expect(shownPixels().every((v, i) => Math.abs(v - once[i]) <= 2)).toBe(true);
    await apply();
    expect(editor.working.layers.map(({ name }) => name)).toEqual(["Background", "Hidden", "De-AI"]);
  });

  it("keeps a De-AI layer that was edited since, treating it as content", async () => {
    let doc = openDocument();
    doc = addLayer(doc, createLayer({ id: "edited", name: "De-AI", ...bitmap(24, 16) }));
    await open(doc);
    await rendered();
    await apply();
    expect(editor.working.layers.map(({ name }) => name)).toEqual(["Background", "De-AI", "De-AI"]);
  });

  it("starts the next image from the last settings at that image's size, and Reset restores the recipe", async () => {
    await open(openDocument(24, 16));
    await change("High pass radius", 6);
    await change("Grain", 2);
    const small = editor.deAi.deAiResolved;
    await open(openDocument(48, 32));
    expect(editor.deAi.deAiSettings).toMatchObject({ radius: 6, grain: 2 });
    expect(editor.deAi.deAiResolved.radius).toBeCloseTo(small.radius * 2, 10);
    expect(editor.deAi.deAiResolved.shadows).toBeCloseTo(small.shadows * 2, 10);
    await act(async () => button("Reset").click());
    expect(editor.deAi.deAiSettings).toEqual(DE_AI_DEFAULTS);
    expect(JSON.parse(window.localStorage.getItem(DE_AI_SETTINGS_KEY))).toEqual(DE_AI_DEFAULTS);
  });

  it("shows no preview and cannot apply when every step is off", async () => {
    await open(openDocument());
    await change("Sharpening", 0);
    await change("Grain", 0);
    expect(editor.deAi.deAiPreview).toBeNull();
    expect(button("Apply").disabled).toBe(true);
  });

  it("drops a finished preview when the layers change, then renders the new stack", async () => {
    await open(openDocument());
    await rendered();
    await act(async () => editor.setWorking((prev) => setLayerProps(prev, "layer_1", { opacity: 0.5 })));
    expect(editor.deAi.deAiReady).toBe(false);
    await rendered();
    expect(editor.deAi.deAiPreview.blendMode).toBe("source-atop");
  });

  it("adds nothing when the tool is closed while the layer is being encoded", async () => {
    await open(openDocument());
    await rendered();
    const { blobToImage } = await import("../../imageDimensions.js");
    let finish;
    blobToImage.mockImplementationOnce((blob) => new Promise((resolve) => {
      finish = () => resolve({ image: fakeImageFromPng(blob.__bytes), objectUrl: "blob:late" });
    }));
    await act(async () => button("Apply").click());
    await act(async () => editor.setTool("move"));
    await act(async () => finish());
    expect(editor.working.layers).toHaveLength(1);
    expect(editor.history.historyFlags.canUndo).toBe(false);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:late");
  });
});
