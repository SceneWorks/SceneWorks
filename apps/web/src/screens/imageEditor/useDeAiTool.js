import { useCallback, useEffect, useRef, useState } from "react";
import { blobToImage } from "../../imageDimensions.js";
import { DEFAULT_BLEND_MODE, addLayer, compositeLayersToCanvas, createLayer, deAiLayers, removeLayer } from "../../imageLayers.js";
import { canvasToPngBlob } from "./export.js";
import { bayerRows } from "./deAiBayer.js";
import { lensRows } from "./deAiLens.js";
import {
  DE_AI_DEFAULTS,
  changesLens,
  changesSensor,
  deAiRows,
  highPassRows,
  isEmpty,
  isIdentityDeAi,
  isOpaque,
  normalizeDeAiSettings,
  resolveDeAi,
  sharpens,
} from "./deAiMath.js";

export const DE_AI_SETTINGS_KEY = "sceneworks-ie-de-ai";

// The last settings carry over to the next image. They are stored at the recipe's reference
// size, so each image gets them rescaled to its own size.
export function readStoredDeAiSettings() {
  try {
    return normalizeDeAiSettings(JSON.parse(window.localStorage.getItem(DE_AI_SETTINGS_KEY)));
  } catch {
    return { ...DE_AI_DEFAULTS };
  }
}

function storeDeAiSettings(settings) {
  try {
    window.localStorage.setItem(DE_AI_SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    /* ignore (private mode etc.) */
  }
}

// Work through the rows in short slices, so a large image never freezes the editor. Resolves
// false when the run was cancelled partway.
const SLICE_MS = 16;
async function runRows(rows, isCancelled) {
  let sliceEnd = performance.now() + SLICE_MS;
  while (!rows.next().done) {
    if (performance.now() < sliceEnd) continue;
    await new Promise((resolve) => setTimeout(resolve, 0));
    if (isCancelled()) return false;
    sliceEnd = performance.now() + SLICE_MS;
  }
  return true;
}

// The De-AI tool (SW-7373). While it is active it renders the recipe over everything visible
// into one document-sized canvas; the editor draws that canvas as the preview, and Apply
// encodes the same canvas into a new layer, so what is applied is what was shown.
export function useDeAiTool({ working, workingRef, tool, checkpoint, nextLayerId, isRestoringRef, setWorking, setTool, setEdits, setDirty, setStatus }) {
  const [settings, setSettings] = useState(readStoredDeAiSettings);
  // The finished render records the exact layer and settings identities Apply expects.
  const [preview, setPreview] = useState(null);
  const [applying, setApplying] = useState(false);
  // Buffers kept between renders of one visit to the tool: moving a slider that does not
  // change the radius reuses the high pass. Null whenever the tool is closed.
  const buffersRef = useRef(null);

  const active = tool === "deai" && Boolean(working);
  const layers = working?.layers;
  const width = working?.width ?? 0;
  const height = working?.height ?? 0;
  const resolved = resolveDeAi(settings, width, height);
  const identity = isIdentityDeAi(resolved);

  useEffect(() => {
    if (!active) return undefined;
    buffersRef.current = { seed: Math.floor(Math.random() * 2 ** 32) };
    return () => {
      const canvas = buffersRef.current?.canvas;
      if (canvas) canvas.width = canvas.height = 0;
      buffersRef.current = null;
      setPreview(null);
    };
  }, [active]);

  useEffect(() => {
    if (!active || identity) {
      setPreview(null);
      return undefined;
    }
    const buffers = buffersRef.current;
    let cancelled = false;
    const isCancelled = () => cancelled;

    async function render() {
      // Let a burst of slider events settle into one render.
      await new Promise((resolve) => setTimeout(resolve, 0));
      if (cancelled) return;
      if (buffers.layers !== layers) {
        const { source, replaced } = deAiLayers(layers);
        const flat = document.createElement("canvas");
        flat.width = width;
        flat.height = height;
        const context = flat.getContext("2d", { willReadFrequently: true });
        compositeLayersToCanvas(context, source);
        const { data } = context.getImageData(0, 0, width, height);
        flat.width = flat.height = 0;
        if (buffers.canvas?.width !== width || buffers.canvas?.height !== height) {
          buffers.canvas = document.createElement("canvas");
          buffers.canvas.width = width;
          buffers.canvas.height = height;
          buffers.detail = null;
          buffers.out = null;
        }
        Object.assign(buffers, {
          layers, source, replaced, data, empty: isEmpty(data), opaque: isOpaque(data),
          lensKey: null, sensorInput: null, detailInput: null,
        });
      }
      if (buffers.empty) {
        setPreview({ canvas: null, empty: true, replaced: [], layers, settings });
        return;
      }
      const next = resolveDeAi(settings, width, height);
      const warped = changesLens(next);
      const replacesSources = warped && !buffers.opaque;
      let input = buffers.data;
      if (warped) {
        const key = `${next.lensDistortion}:${next.chromaticAberration}`;
        if (buffers.lensKey !== key) {
          if (buffers.lens?.length !== input.length) buffers.lens = new Uint8ClampedArray(input.length);
          // The new warp rewrites the buffer in place. Invalidate both caches before it starts.
          buffers.lensKey = null;
          buffers.sensorInput = null;
          buffers.detailInput = null;
          if (!(await runRows(lensRows(input, width, height, next, buffers.lens), isCancelled))) return;
          buffers.lensKey = key;
        }
        input = buffers.lens;
      }
      if (changesSensor(next)) {
        const key = `${next.moire}:${next.sensorNoise ?? 0}`;
        if (buffers.sensorInput !== input || buffers.sensorKey !== key) {
          if (buffers.sensor?.length !== input.length) buffers.sensor = new Uint8ClampedArray(input.length);
          buffers.sensorInput = null;
          buffers.detailInput = null;
          const rows = bayerRows(input, width, height, next, {
            seed: buffers.seed, opaque: buffers.opaque, out: buffers.sensor,
          });
          if (!(await runRows(rows, isCancelled))) return;
          buffers.sensorInput = input;
          buffers.sensorKey = key;
        }
        input = buffers.sensor;
      }

      if (sharpens(next) && (buffers.detailInput !== input || buffers.detailRadius !== next.radius)) {
        buffers.detail ??= new Int16Array(width * height * 3);
        // Not valid again until the whole pass is done: a cancelled one leaves it half written.
        buffers.detailInput = null;
        const rows = highPassRows(input, width, height, next.radius, buffers.detail, buffers.opaque);
        if (!(await runRows(rows, isCancelled))) return;
        buffers.detailRadius = next.radius;
        buffers.detailInput = input;
      }
      const context = buffers.canvas.getContext("2d");
      buffers.out ??= context.createImageData(width, height);
      const rows = deAiRows(input, width, height, next, {
        detail: buffers.detail, seed: buffers.seed, out: buffers.out.data, preserveAlpha: warped,
      });
      if (!(await runRows(rows, isCancelled))) return;
      context.putImageData(buffers.out, 0, 0);
      setPreview({
        canvas: buffers.canvas,
        blendMode: buffers.opaque || warped ? DEFAULT_BLEND_MODE : "source-atop",
        hidden: replacesSources ? [...buffers.replaced, ...buffers.source] : buffers.replaced,
        replacesLayerIds: replacesSources ? buffers.source.map(({ id }) => id) : undefined,
        replaced: buffers.replaced,
        layers,
        settings,
        resolved: next,
        seed: buffers.seed,
      });
    }

    render().catch((err) => {
      if (!cancelled) setStatus({ loading: false, error: err?.message || "Could not render De-AI." });
    });
    return () => {
      cancelled = true;
    };
  }, [active, identity, layers, width, height, settings, setStatus]);

  const updateSettings = useCallback((next) => {
    setSettings(next);
    storeDeAiSettings(next);
  }, []);
  const setDeAiValue = (key, value) => updateSettings(normalizeDeAiSettings({ ...settings, [key]: value }));
  const resetDeAi = () => updateSettings({ ...DE_AI_DEFAULTS });

  // A preview of an older layer stack must not cover the current one.
  const shown = active && preview?.layers === layers ? preview : null;
  const ready = Boolean(shown) && !shown.empty && shown.settings === settings;
  // A transparent document's result takes its alpha from the layers below, so it needs them.
  const note = shown?.empty
    ? "Nothing is visible to work on. If a De-AI layer is showing, turn on the layers beneath it."
    : shown?.blendMode === "source-atop"
      ? "This image has transparency, so keep the layers beneath the De-AI layer visible."
      : shown?.replacesLayerIds
        ? "Hide the De-AI layer after applying to see the original layers."
        : "";

  async function applyDeAi() {
    if (!ready || applying) return;
    const { canvas, blendMode, replaced, replacesLayerIds, resolved: applied, seed } = shown;
    const buffers = buffersRef.current;
    setApplying(true);
    try {
      const blob = await canvasToPngBlob(canvas);
      const { image, objectUrl } = await blobToImage(blob);
      // The tool was closed, the document changed, or an undo began while the layer was being
      // encoded. An undo still decoding would overwrite the stack this is about to extend.
      if (buffersRef.current !== buffers || workingRef.current?.layers !== layers || isRestoringRef.current) {
        URL.revokeObjectURL(objectUrl);
        return;
      }
      checkpoint();
      const layer = createLayer({
        id: nextLayerId(), name: "De-AI", image, objectUrl, blob, blendMode, deAi: true, replacesLayerIds,
      });
      setWorking((prev) => replaced.reduce((work, { id }) => removeLayer(work, id).working, addLayer(prev, layer)));
      for (const old of replaced) if (old.objectUrl) URL.revokeObjectURL(old.objectUrl);
      setEdits((prev) => [...prev, { op: "deAi", ...applied, seed }]);
      setDirty(true);
      setTool("move");
    } catch (err) {
      setStatus({ loading: false, error: err?.message || "Could not apply De-AI." });
    } finally {
      setApplying(false);
    }
  }

  return {
    deAiSettings: settings,
    deAiResolved: resolved,
    deAiPreview: shown?.empty ? null : shown,
    deAiNote: note,
    deAiIdle: identity || Boolean(shown?.empty),
    deAiReady: ready,
    deAiApplying: applying,
    setDeAiValue,
    resetDeAi,
    applyDeAi,
  };
}
