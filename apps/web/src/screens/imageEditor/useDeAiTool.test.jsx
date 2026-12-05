import React, { act, useCallback, useRef, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../imageDimensions.js", () => ({
  blobToImage: vi.fn(async (blob) => ({ image: fakeImageFromPng(blob.__bytes), objectUrl: `blob:${(urls += 1)}` })),
}));

import { addLayer, createLayer, replaceLayerBitmap, setLayerProps, singleLayerWorking } from "../../imageLayers.js";
import { mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { blobBytes, decodePng, encodePng, fakeImage, fakeImageFromPng, makeCanvas } from "../../testUtils/rgbaCanvas.js";
import { DE_AI_DEFAULTS, deAiRows } from "./deAiMath.js";
import { compositeWorkingToCanvas, workingToPngFile } from "./export.js";
import { EditorDeAiPanel } from "./EditorDeAiPanel.jsx";
import { DE_AI_SETTINGS_KEY, useDeAiTool } from "./useDeAiTool.js";
import { useEditorHistory } from "./useEditorHistory.js";

let urls = 0;

function bitmap(width, height, alpha = () => 255, shift = 0) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const x = i % width;
    data.set([60 + shift + x * 5, 110, x % 2 ? 90 : 140 - shift, alpha(x)], i * 4);
  }
  const blob = new Blob(["png"]);
  blob.__bytes = encodePng(width, height, data);
  return { image: fakeImage(width, height, data), blob, objectUrl: `blob:${(urls += 1)}` };
}

// toEqual walks a large pixel array far too slowly for a CI runner.
const expectSamePixels = (actual, expected) => {
  expect(actual.length).toBe(expected.length);
  expect(actual.findIndex((value, i) => value !== expected[i])).toBe(-1);
};

const openDocument = (width = 24, height = 16, alpha) =>
  singleLayerWorking({ id: "layer_1", ...bitmap(width, height, alpha), source: { name: "a.png" } });

describe("useDeAiTool", () => {
  let container;
  let root;
  let editor;
  let renders;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    renders = null;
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
      nextLayerId: () => `layer_${(refs.layerIdRef.current += 1)}`, isRestoringRef: history.isRestoringRef, setWorking, setTool, setEdits, setDirty, setStatus,
    });
    editor = { working, setWorking, tool, setTool, edits, dirty, status, history, deAi };
    renders?.push({ layers: working.layers, ready: deAi.deAiReady, preview: deAi.deAiPreview });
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
  }, { timeout: 10_000 });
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

  it("applies the warped composite as one layer and round-trips the warped alpha through PNG and history", async () => {
    let doc = openDocument(120, 96, (x) => (x > 33 && x < 99 ? 255 : 0));
    doc = addLayer(doc, createLayer({
      id: "foreground", name: "Foreground", ...bitmap(68, 43, (x) => (x > 3 ? 180 : 0)), transform: { x: 13, y: 10 },
    }));
    window.localStorage.setItem(DE_AI_SETTINGS_KEY, JSON.stringify({ sharpening: 0, grain: 0 }));
    await open(doc);
    expect(field("Camera effects").checked).toBe(false);
    expect(button("Apply").disabled).toBe(true);
    const original = documentPixels();

    await act(async () => field("Camera effects").click());
    await change("Lens distortion", 1);
    await change("Chromatic aberration", 1);
    await rendered();
    const shown = shownPixels();
    expect(shown.some((value, i) => i % 4 === 3 && value !== original[i])).toBe(true);
    expect(editor.deAi.deAiPreview.hidden).toEqual(doc.layers);
    await apply();
    expect(editor.working.layers.map(({ name }) => name)).toEqual(["Background", "Foreground", "De-AI"]);
    expectSamePixels(documentPixels(), shown);
    const file = await workingToPngFile(editor.working);
    expectSamePixels(decodePng(await blobBytes(file)).data, shown);

    const result = editor.working.layers.at(-1);
    await act(async () => editor.setWorking((prev) => setLayerProps(prev, result.id, { visible: false })));
    expectSamePixels(documentPixels(), original);
    await act(async () => editor.setWorking((prev) => setLayerProps(prev, result.id, { visible: true })));
    expectSamePixels(documentPixels(), shown);

    await act(async () => editor.history.undo());
    expect(editor.working.layers.map(({ name, visible }) => [name, visible])).toEqual([
      ["Background", true], ["Foreground", true],
    ]);
    expectSamePixels(documentPixels(), original);
    await act(async () => editor.history.redo());
    expectSamePixels(documentPixels(), shown);
    await act(async () => editor.setTool("deai"));
    await rendered();
    expectSamePixels(shownPixels(), shown);

    await act(async () => button("Reset").click());
    expect(editor.deAi.deAiSettings).toEqual(DE_AI_DEFAULTS);
    expect(field("Camera effects").checked).toBe(false);
  });

  it("uses the latest combined camera preview for Apply and PNG without tonal grain", async () => {
    window.localStorage.setItem(DE_AI_SETTINGS_KEY, JSON.stringify({
      camera: true, lensDistortion: 0.35, chromaticAberration: 0.25, moire: 0.3,
      noiseType: "sensor", sensorNoise: 0.5, grain: 3,
    }));
    await open(openDocument(128, 96));
    await rendered();
    const first = shownPixels();
    expect(field("Noise type").value).toBe("sensor");
    expect([...container.querySelectorAll("label")].some((el) => el.textContent.startsWith("Grain"))).toBe(false);

    await change("Sensor noise", 0.8);
    await change("Moiré", 0.7);
    await change("Lens distortion", -0.4);
    await rendered();
    expect(editor.deAi.deAiResolved).toMatchObject({
      moire: 0.7, sensorNoise: 0.8, lensDistortion: -0.4, shadows: 0, midtones: 0, highlights: 0,
    });
    const shown = shownPixels();
    expect(shown.some((value, i) => value !== first[i])).toBe(true);
    await apply();
    expect(editor.edits.at(-1)).toMatchObject({
      op: "deAi", moire: 0.7, sensorNoise: 0.8, lensDistortion: -0.4, seed: expect.any(Number),
    });
    expectSamePixels(documentPixels(), shown);
    expectSamePixels(decodePng(await blobBytes(await workingToPngFile(editor.working))).data, shown);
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
    const before = editor.working.layers;
    renders = [];
    await act(async () => editor.setWorking((prev) => setLayerProps(prev, "layer_1", { opacity: 0.5 })));
    // The first render with the new layers; the next preview may already be finished by now.
    expect(renders.find(({ layers }) => layers !== before)).toMatchObject({ ready: false, preview: null });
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

  it("reads every visible layer with its own opacity and position", async () => {
    let doc = openDocument();
    doc = addLayer(doc, createLayer({
      id: "over", name: "Over", ...bitmap(12, 8, undefined, 80), opacity: 0.5, transform: { x: 6, y: 4 },
    }));
    // Only a preset, so the result is the flattened document through a known curve.
    window.localStorage.setItem(DE_AI_SETTINGS_KEY, JSON.stringify({ sharpening: 0, grain: 0, preset: "blackWhite" }));
    await open(doc);
    await rendered();
    const flat = documentPixels();
    const out = new Uint8ClampedArray(flat.length);
    const rows = deAiRows(flat, 24, 16, editor.deAi.deAiResolved, { detail: null, seed: 1, out });
    while (!rows.next().done);
    expect(shownPixels()).toEqual(out);
  });

  it("never reuses a half-written or outdated high pass", async () => {
    // Every clock reading ends the time slice, so a pass pauses after each row.
    let clock = 0;
    vi.spyOn(performance, "now").mockImplementation(() => (clock += 20));
    vi.spyOn(Math, "random").mockReturnValue(0.25);
    const strong = { sharpening: 1, grain: 0, radius: 10 };
    const pause = () => act(async () => new Promise((resolve) => setTimeout(resolve, 12)));
    window.localStorage.setItem(DE_AI_SETTINGS_KEY, JSON.stringify(strong));
    // Few rows, but enough pixels for the scaled radius to reach about one pixel.
    await open(openDocument(4000, 40));
    await rendered();
    const wide = shownPixels();

    renders = [];
    await change("High pass radius", 5);
    await pause();
    expect(editor.deAi.deAiReady).toBe(false);
    await change("High pass radius", 10);
    await rendered();
    expectSamePixels(shownPixels(), wide);
    // The cancelled pass must stop, not finish and flash its own result.
    expect(renders.some(({ preview }) => preview?.settings.radius === 5)).toBe(false);

    const other = bitmap(4000, 40, undefined, 70);
    await act(async () => editor.setWorking((prev) => replaceLayerBitmap(prev, "layer_1", other)));
    await rendered();
    const reused = shownPixels();
    await open(singleLayerWorking({ id: "layer_1", ...other, source: {} }));
    await rendered();
    expectSamePixels(reused, shownPixels());
  }, 20_000);

  const applyWhileDecoding = async (during) => {
    const { blobToImage } = await import("../../imageDimensions.js");
    let finish;
    blobToImage.mockImplementationOnce((blob) => new Promise((resolve) => {
      finish = () => resolve({ image: fakeImageFromPng(blob.__bytes), objectUrl: "blob:late" });
    }));
    await act(async () => button("Apply").click());
    await during(blobToImage);
    await act(async () => finish());
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:late");
    expect(editor.working.layers.some(({ deAi }) => deAi)).toBe(false);
  };

  it("adds nothing when a layer changes while the new one is being encoded", async () => {
    await open(openDocument());
    await rendered();
    await applyWhileDecoding(() =>
      act(async () => editor.setWorking((prev) => setLayerProps(prev, "layer_1", { opacity: 0.5 }))));
    expect(editor.history.historyFlags.canUndo).toBe(false);
  });

  it("adds nothing when an undo is still restoring, and keeps Redo", async () => {
    await open(openDocument());
    await act(async () => {
      editor.history.checkpoint();
      editor.setWorking((prev) => replaceLayerBitmap(prev, "layer_1", bitmap(24, 16, undefined, 50)));
    });
    await rendered();
    let restore;
    let undoing;
    await applyWhileDecoding((blobToImage) => {
      blobToImage.mockImplementationOnce((blob) => new Promise((resolve) => {
        restore = () => resolve({ image: fakeImageFromPng(blob.__bytes), objectUrl: "blob:undone" });
      }));
      return act(async () => { undoing = editor.history.undo(); });
    });
    await act(async () => {
      restore();
      await undoing;
    });
    expect(editor.history.historyFlags).toEqual({ canUndo: false, canRedo: true });
  });

  it("explains that a transparent image needs the layers beneath, and refuses to apply an empty result", async () => {
    await open(openDocument(24, 16, (x) => (x < 12 ? 0 : 128)));
    await change("Color preset", "faded");
    await rendered();
    expect(container.querySelector("[role=status]").textContent).toContain("keep the layers beneath");
    await apply();
    await act(async () => editor.setWorking((prev) => setLayerProps(prev, "layer_1", { visible: false })));
    await act(async () => editor.setTool("deai"));
    await vi.waitFor(async () => {
      await act(async () => {});
      expect(container.querySelector("[role=status]")?.textContent).toContain("Nothing is visible");
    });
    expect(button("Apply").disabled).toBe(true);
    expect(editor.deAi.deAiPreview).toBeNull();
  });
});
