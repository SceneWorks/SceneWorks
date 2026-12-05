import { describe, expect, it } from "vitest";
import {
  BLEND_MODES,
  DEFAULT_BLEND_MODE,
  identityTransform,
  createLayer,
  deAiLayers,
  singleLayerWorking,
  activeLayerOf,
  layerById,
  addLayer,
  removeLayer,
  duplicateLayer,
  moveLayer,
  setLayerProps,
  setActiveLayer,
  replaceLayerBitmap,
  snapshotLayer,
  snapshotLayers,
  sameLayerStack,
  suppressedLayerIds,
  compositeLayersToCanvas,
  drawLayerIntoCrop,
  replaceLayerWithCroppedBitmap,
} from "./imageLayers.js";

// A minimal stand-in for a decoded bitmap — only naturalWidth/Height are read by
// the model, and the compositor passes the object straight to ctx.drawImage.
const fakeImage = (w = 100, h = 80) => ({ naturalWidth: w, naturalHeight: h });

const liveLayer = (id, overrides = {}) =>
  createLayer({ id, image: fakeImage(), objectUrl: `blob:${id}`, blob: { id }, ...overrides });

describe("blend modes (sc-6120)", () => {
  it("leads with Normal=source-over and exposes the common canvas blend tokens", () => {
    expect(BLEND_MODES[0]).toEqual({ value: "source-over", label: "Normal" });
    const values = BLEND_MODES.map((m) => m.value);
    expect(values).toContain("multiply");
    expect(values).toContain("screen");
    expect(values).toContain("overlay");
    // Every entry has a non-empty token + label, and tokens are unique.
    expect(BLEND_MODES.every((m) => m.value && m.label)).toBe(true);
    expect(new Set(values).size).toBe(values.length);
  });
});

describe("transform-aware layer crop (sc-13628)", () => {
  const recordingCropCtx = () => {
    const calls = [];
    return {
      calls,
      save: () => calls.push(["save"]),
      restore: () => calls.push(["restore"]),
      translate: (x, y) => calls.push(["translate", x, y]),
      rotate: (angle) => calls.push(["rotate", angle]),
      scale: (x, y) => calls.push(["scale", x, y]),
      drawImage: (...args) => calls.push(["drawImage", ...args]),
    };
  };

  it("translates the crop origin before baking move, rotation, and scale", () => {
    const image = fakeImage();
    const layer = liveLayer("moved", {
      image,
      opacity: 0.4,
      blendMode: "multiply",
      transform: { x: 30, y: -8, rotation: 90, scaleX: 2, scaleY: 0.5 },
    });
    const ctx = recordingCropCtx();

    drawLayerIntoCrop(ctx, layer, { x: 12, y: 7, width: 60, height: 40 });

    expect(ctx.calls).toEqual([
      ["save"],
      ["translate", -12, -7],
      ["translate", 30, -8],
      ["rotate", Math.PI / 2],
      ["scale", 2, 0.5],
      ["drawImage", image, 0, 0],
      ["restore"],
    ]);
    // Compositing properties are intentionally preserved outside the baked pixels.
    expect(layer).toMatchObject({ opacity: 0.4, blendMode: "multiply", visible: true });
  });

  it("combines straighten about the crop centre with the layer transform", () => {
    const image = fakeImage();
    const layer = liveLayer("rotated", {
      image,
      transform: { x: 9, y: 11, rotation: -15, scaleX: 1.25, scaleY: 0.75 },
    });
    const ctx = recordingCropCtx();

    drawLayerIntoCrop(ctx, layer, { x: 20, y: 30, width: 80, height: 60 }, 10);

    expect(ctx.calls).toEqual([
      ["save"],
      ["translate", 40, 30],
      ["rotate", (10 * Math.PI) / 180],
      ["translate", -60, -60],
      ["translate", 9, 11],
      ["rotate", (-15 * Math.PI) / 180],
      ["scale", 1.25, 0.75],
      ["drawImage", image, 0, 0],
      ["restore"],
    ]);
  });

  it("preserves stack metadata while normalizing the baked transform", () => {
    const original = liveLayer("hidden-top", {
      name: "Foreground",
      visible: false,
      opacity: 0.35,
      blendMode: "screen",
      transform: { x: 12, y: 4, rotation: 22, scaleX: 0.8, scaleY: 1.4 },
    });
    const replacement = { image: fakeImage(40, 30), objectUrl: "blob:crop", blob: { cropped: true } };

    const cropped = replaceLayerWithCroppedBitmap(original, replacement);

    expect(cropped).toMatchObject({
      id: "hidden-top",
      name: "Foreground",
      visible: false,
      opacity: 0.35,
      blendMode: "screen",
      ...replacement,
      transform: identityTransform(),
    });
  });
});

describe("layer model — creation + degenerate single-layer document (sc-6117)", () => {
  it("createLayer fills defaults and clamps opacity", () => {
    const layer = createLayer({ id: "a", blob: {}, opacity: 5 });
    expect(layer.name).toBe("Layer");
    expect(layer.visible).toBe(true);
    expect(layer.opacity).toBe(1); // clamped from 5
    expect(layer.blendMode).toBe(DEFAULT_BLEND_MODE);
    expect(layer.transform).toEqual(identityTransform());
    expect(createLayer({ id: "b", blob: {}, opacity: -2 }).opacity).toBe(0);
  });

  it("singleLayerWorking mirrors the old single-bitmap document", () => {
    const image = fakeImage(640, 480);
    const work = singleLayerWorking({ id: "bg", image, objectUrl: "blob:x", blob: {}, source: { kind: "upload", name: "p.png" } });
    expect(work.width).toBe(640);
    expect(work.height).toBe(480);
    expect(work.layers).toHaveLength(1);
    expect(work.activeLayerId).toBe("bg");
    expect(activeLayerOf(work).id).toBe("bg");
    expect(work.layers[0].name).toBe("Background");
  });

  it("activeLayerOf falls back to the bottom layer, then null", () => {
    const work = { layers: [liveLayer("a"), liveLayer("b")], activeLayerId: "missing" };
    expect(activeLayerOf(work).id).toBe("a");
    expect(activeLayerOf({ layers: [], activeLayerId: null })).toBeNull();
    expect(activeLayerOf(null)).toBeNull();
  });
});

describe("layer operations — add / delete / duplicate / reorder (sc-6117)", () => {
  const base = () => ({
    width: 100,
    height: 80,
    source: { kind: "blank", name: "x" },
    layers: [liveLayer("a"), liveLayer("b")],
    activeLayerId: "a",
  });

  it("addLayer inserts on top and activates the new layer", () => {
    const next = addLayer(base(), liveLayer("c"));
    expect(next.layers.map((l) => l.id)).toEqual(["a", "b", "c"]);
    expect(next.activeLayerId).toBe("c");
  });

  it("removeLayer drops the layer, returns it for URL revocation, and reseats active", () => {
    const { working, removed } = removeLayer(base(), "a");
    expect(working.layers.map((l) => l.id)).toEqual(["b"]);
    expect(removed.id).toBe("a");
    expect(removed.objectUrl).toBe("blob:a"); // caller revokes this
    expect(working.activeLayerId).toBe("b"); // active followed off the deleted layer
  });

  it("removeLayer refuses to delete the last layer (a document keeps ≥1)", () => {
    const single = { ...base(), layers: [liveLayer("a")], activeLayerId: "a" };
    const { working, removed } = removeLayer(single, "a");
    expect(removed).toBeNull();
    expect(working.layers).toHaveLength(1);
  });

  it("duplicateLayer clones metadata above the source, shares blob, takes a fresh image/url", () => {
    const src = base();
    src.layers[0] = liveLayer("a", { name: "Sky", opacity: 0.5, blendMode: "multiply" });
    const cloneImage = fakeImage();
    const next = duplicateLayer(src, "a", { id: "a2", image: cloneImage, objectUrl: "blob:a2" });
    expect(next.layers.map((l) => l.id)).toEqual(["a", "a2", "b"]);
    const clone = layerById(next, "a2");
    expect(clone.name).toBe("Sky copy");
    expect(clone.opacity).toBe(0.5);
    expect(clone.blendMode).toBe("multiply");
    expect(clone.blob).toBe(src.layers[0].blob); // shared by reference
    expect(clone.image).toBe(cloneImage); // its own decoded bitmap
    expect(clone.objectUrl).toBe("blob:a2");
    expect(next.activeLayerId).toBe("a2");
  });

  it("moveLayer reorders with clamping and is a no-op at the same index", () => {
    expect(moveLayer(base(), "a", 1).layers.map((l) => l.id)).toEqual(["b", "a"]);
    expect(moveLayer(base(), "b", 99).layers.map((l) => l.id)).toEqual(["a", "b"]); // clamped to top
    expect(moveLayer(base(), "a", 0)).toEqual(base()); // unchanged
  });

  it("setLayerProps patches metadata (clamping opacity, merging transform) without touching pixels", () => {
    const next = setLayerProps(base(), "b", { visible: false, opacity: 9, transform: { x: 10 } });
    const b = layerById(next, "b");
    expect(b.visible).toBe(false);
    expect(b.opacity).toBe(1);
    expect(b.transform).toEqual({ ...identityTransform(), x: 10 });
    expect(b.image).toBe(layerById(base(), "b") ? next.layers[1].image : null); // image untouched
  });

  it("setActiveLayer ignores unknown ids", () => {
    expect(setActiveLayer(base(), "b").activeLayerId).toBe("b");
    expect(setActiveLayer(base(), "ghost").activeLayerId).toBe("a");
  });

  it("replaceLayerBitmap swaps one layer's pixels, preserving metadata + the rest of the stack (sc-6119)", () => {
    const src = base();
    src.layers[1] = liveLayer("b", { name: "Sky", opacity: 0.5, visible: false });
    const img = fakeImage();
    const next = replaceLayerBitmap(src, "b", { image: img, objectUrl: "blob:new", blob: { fresh: 1 } });
    const b = layerById(next, "b");
    expect(b.image).toBe(img);
    expect(b.objectUrl).toBe("blob:new");
    expect(b.blob).toEqual({ fresh: 1 });
    // Metadata preserved.
    expect(b.name).toBe("Sky");
    expect(b.opacity).toBe(0.5);
    expect(b.visible).toBe(false);
    // The other layer is untouched (same object reference).
    expect(layerById(next, "a")).toBe(src.layers[0]);
    expect(next.activeLayerId).toBe("a");
  });
});

describe("snapshot representation + equality (sc-6117 undo integration)", () => {
  it("snapshotLayer keeps metadata + shared blob, drops live image/url", () => {
    const blob = { tag: 1 };
    const snap = snapshotLayer(liveLayer("a", { blob, opacity: 0.3, name: "n" }));
    expect(snap).toEqual({
      id: "a",
      name: "n",
      blob,
      visible: true,
      opacity: 0.3,
      blendMode: DEFAULT_BLEND_MODE,
      transform: identityTransform(),
    });
    expect(snap.blob).toBe(blob); // shared by reference → bounded memory
    expect("image" in snap).toBe(false);
    expect("objectUrl" in snap).toBe(false);
  });

  it("sameLayerStack tells overlay-only steps from pixel/structure changes", () => {
    const a = liveLayer("a");
    const b = liveLayer("b");
    const live = [a, b];
    // Identical content (snapshot of the same blobs) → equal.
    expect(sameLayerStack(live, snapshotLayers(live))).toBe(true);
    // A different blob (a bitmap edit) → not equal.
    expect(sameLayerStack(live, [{ ...snapshotLayer(a), blob: { other: 1 } }, snapshotLayer(b)])).toBe(false);
    // A metadata change (opacity) → not equal.
    expect(sameLayerStack(live, [{ ...snapshotLayer(a), opacity: 0.5 }, snapshotLayer(b)])).toBe(false);
    // Reorder → not equal.
    expect(sameLayerStack(live, [snapshotLayer(b), snapshotLayer(a)])).toBe(false);
    // Different length → not equal.
    expect(sameLayerStack(live, [snapshotLayer(a)])).toBe(false);
  });
});

describe("compositor — bottom→top, honoring visibility / opacity / blend / order (sc-6117)", () => {
  // A recording 2D-context stand-in: drawImage logs the image drawn and the alpha
  // + blend in force at draw time, so the test sees exactly what was composited.
  const recordingCtx = () => {
    const calls = [];
    let alpha = 1;
    let gco = "source-over";
    return {
      calls,
      get globalAlpha() {
        return alpha;
      },
      set globalAlpha(v) {
        alpha = v;
      },
      get globalCompositeOperation() {
        return gco;
      },
      set globalCompositeOperation(v) {
        gco = v;
      },
      save() {},
      restore() {},
      translate() {},
      rotate() {},
      scale() {},
      drawImage(image) {
        calls.push({ image, alpha, gco });
      },
    };
  };

  it("draws every visible layer bottom→top with its alpha + blend", () => {
    const bottom = liveLayer("a");
    const top = liveLayer("b", { opacity: 0.4, blendMode: "multiply" });
    const ctx = recordingCtx();
    compositeLayersToCanvas(ctx, [bottom, top]);
    expect(ctx.calls).toHaveLength(2);
    expect(ctx.calls[0]).toMatchObject({ image: bottom.image, alpha: 1, gco: "source-over" });
    expect(ctx.calls[1]).toMatchObject({ image: top.image, alpha: 0.4, gco: "multiply" });
  });

  it("skips hidden and fully-transparent layers (visibleOnly), but draws them when asked", () => {
    const visible = liveLayer("a");
    const hidden = liveLayer("b", { visible: false });
    const transparent = liveLayer("c", { opacity: 0 });
    const ctx = recordingCtx();
    compositeLayersToCanvas(ctx, [visible, hidden, transparent]);
    expect(ctx.calls.map((c) => c.image)).toEqual([visible.image]);

    const all = recordingCtx();
    compositeLayersToCanvas(all, [visible, hidden, transparent], { visibleOnly: false });
    expect(all.calls).toHaveLength(3);
  });

  it("skips layers with no decoded image", () => {
    const ctx = recordingCtx();
    compositeLayersToCanvas(ctx, [createLayer({ id: "x", blob: {} })]);
    expect(ctx.calls).toHaveLength(0);
  });
});

describe("De-AI layers (SW-7373)", () => {
  const ids = (layers) => layers.map(({ id }) => id);
  const stack = (...layers) => ({ width: 100, height: 80, layers, activeLayerId: layers[0].id });

  it("reads the visible layers and supersedes visible earlier results", () => {
    const { source, replaced } = deAiLayers([
      liveLayer("base"),
      liveLayer("off", { visible: false }),
      liveLayer("clear", { opacity: 0 }),
      liveLayer("old", { deAi: true }),
      liveLayer("kept", { deAi: true, visible: false }),
      liveLayer("text"),
    ]);
    expect(ids(source)).toEqual(["base", "text"]);
    expect(ids(replaced)).toEqual(["old"]);
  });

  it("treats an earlier result as content when nothing else is visible", () => {
    const { source, replaced } = deAiLayers([liveLayer("base", { visible: false }), liveLayer("old", { deAi: true })]);
    expect(ids(source)).toEqual(["old"]);
    expect(replaced).toEqual([]);
  });

  it("keeps the mark through undo, duplicate and crop, and drops it once the pixels are edited", () => {
    const doc = stack(liveLayer("a", { deAi: true }));
    const [layer] = doc.layers;
    const bitmap = { image: fakeImage(), objectUrl: "blob:n", blob: { id: "n" } };
    expect(createLayer(snapshotLayer(layer)).deAi).toBe(true);
    expect(layerById(duplicateLayer(doc, "a", { id: "b", ...bitmap }), "b").deAi).toBe(true);
    expect(replaceLayerWithCroppedBitmap(layer, bitmap).deAi).toBe(true);
    expect(replaceLayerBitmap(doc, "a", bitmap).layers[0].deAi).toBeUndefined();
  });

  it("retains an edited warp's covered layers when a newer warp is present or hidden", () => {
    const base = liveLayer("base", { visible: false });
    const initial = liveLayer("initial", { deAi: true, replacesLayerIds: ["base"] });
    const edited = liveLayer("edited", { replacesLayerIds: ["initial"] });
    const newest = liveLayer("newest", { deAi: true, replacesLayerIds: ["edited"] });
    const doc = stack(base, initial, edited, newest);
    const hidden = (work) => suppressedLayerIds(work.layers);

    expect(hidden(doc)).toEqual(new Set(["edited", "initial", "base"]));
    expect(hidden(setLayerProps(doc, "newest", { visible: false }))).toEqual(new Set(["initial", "base"]));
    expect(hidden(removeLayer(doc, "newest").working)).toEqual(new Set(["initial", "base"]));
    const original = setLayerProps(removeLayer(doc, "newest").working, "edited", { visible: false });
    expect(hidden(original)).toEqual(new Set(["base"]));
    const { source, replaced } = deAiLayers(doc.layers);
    expect(ids(source)).toEqual(["initial", "edited"]);
    expect(ids(replaced)).toEqual(["newest"]);
  });
});
