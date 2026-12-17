import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// konva's node build pulls in the native `canvas` package (not installed, and not
// usable in jsdom). The empty-state paths under test never mount the <Stage>, so
// stub react-konva to keep konva out of the import graph — mirroring how App.jsx
// lazy-loads the editor to keep konva off the test/initial path.
vi.mock("react-konva", async () => {
  const React = await import("react");
  const passthrough = (name) => ({ children }) => React.createElement("div", { "data-konva": name }, children);
  return { Stage: passthrough("stage"), Layer: passthrough("layer"), Image: () => null, Rect: () => null };
});

import { AppContext } from "../context/AppContext.js";
import { ScreenActiveContext } from "../context/ScreenActiveContext.js";
import { ImageEditor, upscaleFactorsForEngine, upscaleEngineHasSoftness, buildUpscaleJobBody, gradePixel, applyColorAdjustments, isIdentityAdjust, IDENTITY_COLOR_ADJUST, editCapableModels, buildEditJobBody, maskHasContent, detailCapableModels, buildDetailJobBody, tileControlNetModel, tileControlNetInstalled, TILE_CONTROLNET_MODEL_ID, sam3SegmentInstalled, sam3SegmentModel, SAM3_SEGMENT_MODEL_ID, rectToBbox, bboxToRect, isValidHexColor, boxPaletteIsValid, documentPalette, documentPaletteIsValid, boxIsValid, BOX_TYPES, MAX_BOX_PALETTE, MAX_DOCUMENT_PALETTE, BOX_PALETTE, MIN_BOX_PX, rectFromPoints, clampRectToCanvas, makeBox, boxFillStyle, addPaletteColor, removePaletteColor, boxMetadataGaps, paintBoxesOnContext, colorName, composeColorPrompt, boxesToIdeogramElements, buildSegmentJobBody, rectToSegmentBox, tintMaskRgbaInPlace, MASK_PREVIEW_RGBA } from "./ImageEditor.jsx";
import { leaveGuardMessage, leaveGuardArming, closeConfirmMessage, saveStatusIndicator } from "./imageEditor/leaveGuard.js";
import { createEditorLaunchGuard } from "./imageEditor/launchGuard.js";
import { modelIsInpaintCapable, editReferenceIds, importEditorReferenceFiles, MAX_EDIT_REFERENCES } from "./imageEditor/references.js";
import { editedFilename, buildSaveProvenance } from "./imageEditor/provenance.js";
import { cropRatioForKey, centeredCropRect, editOutputDims, editOutputAspectRatio, blankCanvasDims, BLANK_CANVAS_SIZES } from "./imageEditor/geometry.js";
import { boundedEditorCanvasDimensions, EDITOR_CANVAS_MAX_AREA, EDITOR_CANVAS_MAX_SIDE, exportEditorFile, editorDownloadPlan, editorDownloadNote, downloadSizeSentence, MAX_DESKTOP_EXPORT_BYTES, RASTER_REASON_DESKTOP_CAP, collectCropLayers } from "./imageEditor/export.js";
import { HISTORY_LIMIT, emptyHistory, historyCheckpoint, historyUndo, historyRedo, canUndo, canRedo, runGuardedRestore } from "./imageEditor/history.js";
import { InlineLayerName } from "./imageEditor/InlineLayerName.jsx";

import { verifyCaption, serializeCaption, ELEMENT_KEY_ORDER_OBJ } from "../ideogramCaption.js";
import { SAVE_WITHOUT_WORKFLOW_LABEL } from "../workflowEmbed.js";

// These tests cover the non-canvas surface of the editor (empty state, the inert
// tool scaffold, and the load affordances). The Konva <Stage> only mounts once a
// working image is present, which needs a real canvas — out of reach for jsdom —
// so canvas behaviour (zoom/pan/fit) is verified in the browser, not here. Simply
// mounting also asserts that importing react-konva/konva doesn't break jsdom.
function baseContext(overrides = {}) {
  return {
    activeProject: null,
    assets: [],
    characters: [],
    setPreviewAsset: vi.fn(),
    token: "",
    requestedGpu: "auto",
    jobs: [],
    importAsset: vi.fn(),
    purgeAsset: vi.fn(),
    registerLeaveGuard: vi.fn(() => () => {}),
    trackEditorScratchOp: vi.fn(),
    releaseEditorScratchOp: vi.fn(),
    registerEditorScratchClaim: vi.fn(() => () => {}),
    imageModels: [],
    ...overrides,
  };
}

const toolButtons = (container) => [...container.querySelectorAll(".ie-tool")];
const barButtons = (container) => [...container.querySelectorAll(".ie-topbar button")];
const barButton = (container, label) => barButtons(container).find((b) => b.textContent.trim() === label);

describe("ImageEditor scaffold", () => {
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

  async function render(context) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <ImageEditor />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  it("renders the empty state with the tool palette hidden until an image loads", async () => {
    await render(baseContext());

    expect(container.textContent).toContain("Open an image to start editing");
    // No working image → no Konva stage, view controls, or floating tool palette.
    expect(container.querySelector(".ie-viewbar")).toBeNull();
    expect(toolButtons(container)).toHaveLength(0);
  });

  it("offers always-enabled 'Open' + 'New layout' actions before an image loads", async () => {
    await render(baseContext());
    // Open (dialog picks the source) + New layout (blank canvas, sc-6092) + the
    // keyboard-shortcuts help toggle (sc-6111) are always present. The redesigned
    // top bar (epic 10243) also carries a layout switcher + theme toggle, so assert
    // the always-on actions by name rather than the exact button set.
    const labels = () => barButtons(container).map((b) => b.textContent.trim());
    expect(labels()).toEqual(expect.arrayContaining(["Open", "New layout", "⌨"]));
    expect(barButton(container, "Open").disabled).toBe(false);
    expect(barButton(container, "New layout").disabled).toBe(false);

    // Same with a project active.
    await render(baseContext({ activeProject: { id: "project_1", name: "My Project" } }));
    expect(labels()).toEqual(expect.arrayContaining(["Open", "New layout", "⌨"]));
    expect(barButton(container, "New layout").disabled).toBe(false);
  });

  // Keyboard-shortcut quick reference (sc-6111). The help panel + the `?` / Escape
  // bindings work before an image is open, so they're reachable in jsdom (the tool
  // hotkeys themselves need the Konva <Stage>, verified in the browser).
  it("toggles the keyboard-shortcut reference from the bar button and lists the set", async () => {
    await render(baseContext());
    expect(container.querySelector(".image-editor-shortcuts")).toBeNull();

    await act(async () => barButton(container, "⌨").click());
    const panel = container.querySelector(".image-editor-shortcuts");
    expect(panel).not.toBeNull();
    // Grouped reference covering tools, view, and edit.
    const text = panel.textContent;
    for (const cue of ["Tools", "View", "Edit", "Crop", "Color grade", "Zoom in", "Fit to view", "Undo", "Delete selected box"]) {
      expect(text).toContain(cue);
    }

    // The ✕ in the panel head closes it.
    await act(async () => panel.querySelector(".image-editor-shortcuts-head button").click());
    expect(container.querySelector(".image-editor-shortcuts")).toBeNull();
  });

  it("opens the reference with '?' and closes it with Escape, but not while typing", async () => {
    await render(baseContext());

    const press = async (key, target = window) =>
      act(async () => target.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true })));

    await press("?");
    expect(container.querySelector(".image-editor-shortcuts")).not.toBeNull();

    await press("Escape");
    expect(container.querySelector(".image-editor-shortcuts")).toBeNull();

    // A keystroke originating in a focused text field is left to the browser — the
    // panel must not toggle while the user is typing (e.g. an edit prompt).
    const input = document.createElement("input");
    document.body.appendChild(input);
    input.focus();
    await press("?", input);
    expect(container.querySelector(".image-editor-shortcuts")).toBeNull();
    input.remove();
  });

  // sc-13589 (F-008): under keep-alive the editor stays mounted and its window keydown
  // listener stays subscribed while another view is foregrounded. The `?` reference toggle
  // is the jsdom-reachable shortcut (the tool hotkeys need the Konva stage), so it stands in
  // for the whole handler: it must fire only when the screen is the active view. Mutation
  // guard: drop the screenActive gate and the backgrounded assertion below goes red.
  async function renderWithScreenActive(context, active) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <ScreenActiveContext.Provider value={active}>
            <ImageEditor />
          </ScreenActiveContext.Provider>
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  it("gates the '?' shortcut on screen activity under keep-alive (sc-13589)", async () => {
    const press = async () =>
      act(async () => window.dispatchEvent(new KeyboardEvent("keydown", { key: "?", bubbles: true })));

    // Backgrounded: the window listener is still subscribed, but the handler early-returns,
    // so `?` does NOT open the reference on the hidden editor.
    await renderWithScreenActive(baseContext(), false);
    await press();
    expect(container.querySelector(".image-editor-shortcuts")).toBeNull();

    // Flip to the active view (the real keep-alive transition): the same key now opens the
    // reference, proving the gate — not a broken handler — suppressed it while hidden.
    await renderWithScreenActive(baseContext(), true);
    await press();
    expect(container.querySelector(".image-editor-shortcuts")).not.toBeNull();
  });

  // sc-8730: the editorLaunch channel routes an asset into the editor canvas from
  // outside (the FullscreenPreview "Edit" button). The id-keyed effect calls openAsset
  // for the launched asset, which fetches its media URL — so a fetch to that URL is the
  // observable signal that the launch was consumed. Entering with no launch must not
  // auto-open anything, and consuming the launch calls clearEditorLaunch so navigating
  // back doesn't re-open a stale asset.
  describe("editorLaunch channel (sc-8730)", () => {
    const IMAGE_ASSET = {
      id: "asset-launch",
      type: "image",
      displayName: "Launched plate",
      projectId: "project_1",
      file: { path: "assets/images/launched.png" },
    };

    let fetchSpy;

    beforeEach(() => {
      fetchSpy = vi.spyOn(global, "fetch").mockResolvedValue({
        ok: true,
        status: 200,
        blob: async () => new Blob(["x"], { type: "image/png" }),
      });
    });

    afterEach(() => {
      fetchSpy.mockRestore();
    });

    it("does not auto-open anything when entering with no launch", async () => {
      await render(baseContext({ assets: [IMAGE_ASSET], editorLaunch: null }));
      expect(fetchSpy).not.toHaveBeenCalled();
    });

    it("opens the launched asset (fetches its media) and clears the launch", async () => {
      const clearEditorLaunch = vi.fn();
      await render(
        baseContext({
          assets: [IMAGE_ASSET],
          editorLaunch: { id: "launch-1", assetId: IMAGE_ASSET.id },
          clearEditorLaunch,
        }),
      );

      expect(fetchSpy).toHaveBeenCalledTimes(1);
      expect(fetchSpy.mock.calls[0][0]).toContain(
        "/api/v1/projects/project_1/files/assets/images/launched.png",
      );
      // Clearing is deliberately deferred until image decoding/open handling completes.
      // The ordering and cancellation behavior is pinned by the helper test below.
      expect(clearEditorLaunch).not.toHaveBeenCalled();
    });

    it("aborts an older asset fetch when a newer launch opens", async () => {
      const pending = [];
      fetchSpy.mockImplementation((_url, options) => new Promise((resolve) => pending.push({ resolve, signal: options.signal })));
      const nextAsset = { ...IMAGE_ASSET, id: "asset-next", file: { path: "assets/images/next.png" } };
      const context = baseContext({ assets: [IMAGE_ASSET, nextAsset], editorLaunch: { id: "first", assetId: IMAGE_ASSET.id }, clearEditorLaunch: vi.fn() });
      await render(context);
      await render({ ...context, editorLaunch: { id: "second", assetId: nextAsset.id } });
      expect(pending).toHaveLength(2);
      expect(pending[0].signal.aborted).toBe(true);
      expect(pending[1].signal.aborted).toBe(false);
      await act(async () => pending[0].resolve({ ok: false, status: 500 }));
      expect(container.textContent).not.toContain("Failed to load asset");
    });

    it("aborts a pending fetch on project switch and unmount", async () => {
      const signals = [];
      fetchSpy.mockImplementation((_url, options) => { signals.push(options.signal); return new Promise(() => {}); });
      const context = baseContext({ activeProject: { id: "project_1" }, assets: [IMAGE_ASSET], editorLaunch: { id: "first", assetId: IMAGE_ASSET.id }, clearEditorLaunch: vi.fn() });
      await render(context);
      await render({ ...context, activeProject: { id: "project_2" }, editorLaunch: null });
      expect(signals[0].aborted).toBe(true);
      await render({ ...context, activeProject: { id: "project_2" }, editorLaunch: { id: "second", assetId: IMAGE_ASSET.id } });
      await act(async () => root.unmount());
      expect(signals[1].aborted).toBe(true);
      root = createRoot(container);
    });

    it("cancels an in-flight decode and releases its URL when a newer image opens", async () => {
      const images = [];
      const OriginalImage = global.Image;
      global.Image = class { constructor() { this.naturalWidth = 20; this.naturalHeight = 20; images.push(this); } };
      const create = vi.spyOn(URL, "createObjectURL").mockReturnValueOnce("blob:first").mockReturnValueOnce("blob:second");
      const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
      try {
        const nextAsset = { ...IMAGE_ASSET, id: "asset-next", file: { path: "assets/images/next.png" } };
        const context = baseContext({ assets: [IMAGE_ASSET, nextAsset], editorLaunch: { id: "first", assetId: IMAGE_ASSET.id }, clearEditorLaunch: vi.fn() });
        await render(context);
        expect(images).toHaveLength(1);
        await render({ ...context, editorLaunch: { id: "second", assetId: nextAsset.id } });
        expect(revoke).toHaveBeenCalledWith("blob:first");
        expect(images[0].src).toBe("");
        expect(images).toHaveLength(2);
        await act(async () => images[1].onload());
        expect(revoke).not.toHaveBeenCalledWith("blob:second");
      } finally {
        global.Image = OriginalImage;
        create.mockRestore();
        revoke.mockRestore();
      }
    });

    it("ignores a launch whose asset isn't a renderable image in the project", async () => {
      const clearEditorLaunch = vi.fn();
      await render(
        baseContext({
          assets: [IMAGE_ASSET],
          editorLaunch: { id: "launch-2", assetId: "missing-asset" },
          clearEditorLaunch,
        }),
      );
      // openAsset returns early (asset not found) → no fetch. The launch is still
      // cleared so it doesn't linger and re-fire on the next id-keyed evaluation.
      expect(fetchSpy).not.toHaveBeenCalled();
      expect(clearEditorLaunch).toHaveBeenCalledTimes(1);
    });

    it("keeps a launch pending when discard is cancelled and only clears after opening", async () => {
      const openAsset = vi.fn(async () => {});
      const clearLaunch = vi.fn();
      const launch = { id: "launch-dirty", assetId: IMAGE_ASSET.id };

      const guard = createEditorLaunchGuard();
      expect(
        await guard.consume({
          launch,
          isCurrent: () => true,
          confirmDiscard: vi.fn(async () => false),
          openAsset,
          clearLaunch,
        }),
      ).toBe(false);
      expect(openAsset).not.toHaveBeenCalled();
      expect(clearLaunch).not.toHaveBeenCalled();

      expect(
        await guard.consume({
          launch,
          isCurrent: () => true,
          confirmDiscard: vi.fn(async () => true),
          openAsset,
          clearLaunch,
        }),
      ).toBe(true);
      expect(openAsset).toHaveBeenCalledWith(IMAGE_ASSET.id);
      expect(clearLaunch).toHaveBeenCalledTimes(1);
      expect(openAsset.mock.invocationCallOrder[0]).toBeLessThan(clearLaunch.mock.invocationCallOrder[0]);
    });

    it("serializes dirty transitions and ignores a stale launch replaced during confirmation", async () => {
      let resolveFirst;
      const firstConfirm = new Promise((resolve) => {
        resolveFirst = resolve;
      });
      const guard = createEditorLaunchGuard();
      let currentId = "launch-old";
      const confirmDiscard = vi.fn(() => firstConfirm);
      const openAsset = vi.fn(async () => {});
      const clearLaunch = vi.fn();
      const oldLaunch = { id: "launch-old", assetId: "asset-old" };

      const oldAttempt = guard.consume({
        launch: oldLaunch,
        isCurrent: (id) => currentId === id,
        confirmDiscard,
        openAsset,
        clearLaunch,
      });
      // A dirty-state rerender for the same launch must not raise a second prompt.
      await guard.consume({
        launch: oldLaunch,
        isCurrent: (id) => currentId === id,
        confirmDiscard,
        openAsset,
        clearLaunch,
      });
      expect(confirmDiscard).toHaveBeenCalledTimes(1);

      currentId = "launch-new";
      const newAttempt = guard.consume({
        launch: { id: "launch-new", assetId: "asset-new" },
        isCurrent: (id) => currentId === id,
        confirmDiscard: vi.fn(async () => true),
        openAsset,
        clearLaunch,
      });
      await newAttempt;
      resolveFirst(true);
      await oldAttempt;

      expect(openAsset).toHaveBeenCalledTimes(1);
      expect(openAsset).toHaveBeenCalledWith("asset-new");
      expect(clearLaunch).toHaveBeenCalledTimes(1);
    });
  });
});

describe("inline layer rename", () => {
  it("uses a keyboard-accessible inline field, commits Enter, and cancels Escape", async () => {
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);
    const onRename = vi.fn();
    const layer = { id: "layer-1", name: "Background" };

    await act(async () => root.render(<InlineLayerName layer={layer} onRename={onRename} />));
    const button = container.querySelector('button[title="Rename layer"]');
    await act(async () => button.click());
    let input = container.querySelector('input[aria-label="Rename Background"]');
    await act(async () => {
      const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
      setter.call(input, "  Plate  ");
      input.dispatchEvent(new window.Event("input", { bubbles: true }));
      input.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
    expect(onRename).toHaveBeenCalledWith("layer-1", "Plate");

    await act(async () => container.querySelector('button[title="Rename layer"]').click());
    input = container.querySelector('input[aria-label="Rename Background"]');
    await act(async () =>
      input.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true })),
    );
    expect(onRename).toHaveBeenCalledTimes(1);

    await act(async () => root.unmount());
    container.remove();
  });
});

// sc-8850: an in-flight AI op imports the working bitmap as a real "scratch" asset and
// (on success) loads the result back, then purges both. Navigating away mid-op unmounts
// the editor, so its in-component purge never fires. Two halves guard against orphans:
// (a) the leave guard fires while an AI op is pending — even though starting one does NOT
// set `dirty` — so the user is warned before abandoning it; and (b) App owns a scratch
// registry that survives the unmount and purges the scratch/result via the claim it
// registers. These tests cover both halves at the editor seam.
describe("in-flight AI-op scratch survival (sc-8850)", () => {
  it("leaveGuardMessage warns while an AI op is pending even when NOT dirty", () => {
    // The regression: the guard was gated only on `dirty`, so a running AI op (which never
    // sets dirty) left the editor unguarded and silently abandonable on a browser unload.
    expect(leaveGuardMessage({ dirty: false, aiOpPending: false })).toBeNull();
    expect(leaveGuardMessage({ dirty: false, aiOpPending: true })).toContain("still running");
    // The wording now speaks to a browser close/reload (the only surface that loses state
    // under keep-alive), not an in-app "leave"/"abandon".
    expect(leaveGuardMessage({ dirty: false, aiOpPending: true })).toContain("close or reload");
    // Unsaved edits still take precedence over the AI-op wording.
    expect(leaveGuardMessage({ dirty: true, aiOpPending: false })).toContain("unsaved edits");
    expect(leaveGuardMessage({ dirty: true, aiOpPending: true })).toContain("unsaved edits");
  });

  it("arms ONLY the beforeunload guard on unsaved work; the in-app nav guard is never armed (sc-11968)", () => {








    expect(leaveGuardArming({ dirty: true, aiOpPending: false })).toMatchObject({
      beforeUnload: true,
      inApp: true,
    });


    expect(leaveGuardArming({ dirty: false, aiOpPending: true })).toMatchObject({
      beforeUnload: true,
      inApp: true,
    });
    // Clean & idle: neither guard arms.
    expect(leaveGuardArming({ dirty: false, aiOpPending: false })).toMatchObject({
      message: null,
      beforeUnload: false,
      inApp: false,
    });
  });

  it("registers a survivor claim with App on mount and drops it on unmount", async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    const unregister = vi.fn();
    const registerEditorScratchClaim = vi.fn(() => unregister);
    const context = baseContext({ registerEditorScratchClaim });

    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <ImageEditor />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});

    // The editor claims its in-flight ops with App so the survivor sweep knows it is the
    // owner while mounted. The claim is a getter; with no op pending it reports an empty set.
    expect(registerEditorScratchClaim).toHaveBeenCalledTimes(1);
    const claimGetter = registerEditorScratchClaim.mock.calls[0][0];
    expect(typeof claimGetter).toBe("function");
    expect([...claimGetter()]).toEqual([]);

    // Unmounting (the App-mounts-only-active navigation, which caused the orphan bug)
    // releases the claim so App can sweep any op the editor left behind.
    await act(async () => root.unmount());
    expect(unregister).toHaveBeenCalledTimes(1);
    container.remove();
  });
});

// sc-11968: explicit Close/Discard + the unsaved-edits indicator. The confirm dialog it
// drives is covered end-to-end in appConfirm.test.jsx; here we pin the pure decision logic
// the editor top bar renders from (the actual bitmap/canvas surface needs a real canvas,
// verified in the browser).
describe("Close/Discard + unsaved indicator logic (sc-11968)", () => {
  it("only prompts a Close when there is something to lose", () => {
    // A clean doc closes silently (no confirm needed).
    expect(closeConfirmMessage({ dirty: false, aiOpPending: false })).toBeNull();
    // Unsaved edits win the wording.
    expect(closeConfirmMessage({ dirty: true, aiOpPending: false })).toBe(
      "Discard your unsaved edits and close this image?",
    );
    expect(closeConfirmMessage({ dirty: true, aiOpPending: true })).toContain("unsaved edits");
    // An in-flight AI op (which never sets dirty) is the fallback reason to confirm.
    expect(closeConfirmMessage({ dirty: false, aiOpPending: true })).toBe(
      "An image edit is still running. Close and abandon it?",
    );
  });

  it("reflects dirty as the unsaved indicator, else the saved hint, with dirty winning", () => {
    expect(saveStatusIndicator({ dirty: true, savedAssetId: null })).toBe("unsaved");
    expect(saveStatusIndicator({ dirty: false, savedAssetId: "asset-9" })).toBe("saved");
    expect(saveStatusIndicator({ dirty: false, savedAssetId: null })).toBeNull();
    // A dirty edit made after a Save reads as unsaved again, not "saved".
    expect(saveStatusIndicator({ dirty: true, savedAssetId: "asset-9" })).toBe("unsaved");
  });
});

describe("WebKit-safe editor canvas and export (sc-10380)", () => {
  it("keeps ordinary images at their source dimensions", () => {
    expect(boundedEditorCanvasDimensions(2048, 1536)).toEqual({
      width: 2048,
      height: 1536,
      scaled: false,
      sourceWidth: 2048,
      sourceHeight: 1536,
    });
  });

  it("preserves the supported 4096-square boundary without resampling", () => {
    expect(boundedEditorCanvasDimensions(4096, 4096)).toEqual({
      width: 4096,
      height: 4096,
      scaled: false,
      sourceWidth: 4096,
      sourceHeight: 4096,
    });
    expect(EDITOR_CANVAS_MAX_AREA).toBe(4096 * 4096);
  });

  it("bounds both the longest side and total area while preserving aspect", () => {
    const wide = boundedEditorCanvasDimensions(8192, 4096);
    expect(wide.scaled).toBe(true);
    expect(wide.width).toBeLessThanOrEqual(EDITOR_CANVAS_MAX_SIDE);
    expect(wide.height).toBeLessThanOrEqual(EDITOR_CANVAS_MAX_SIDE);
    expect(wide.width * wide.height).toBeLessThanOrEqual(EDITOR_CANVAS_MAX_AREA);
    expect(wide.width / wide.height).toBeCloseTo(2, 2);

    const square = boundedEditorCanvasDimensions(5000, 5000);
    expect(square.width * square.height).toBeLessThanOrEqual(EDITOR_CANVAS_MAX_AREA);
    expect(square.width).toBe(square.height);
  });

  it("routes desktop-generated PNG bytes through the native save command", async () => {
    const file = {
      name: "shot-edited.png", size: 3,
      slice: () => ({ arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer }),
    };
    const invoke = vi.fn().mockResolvedValue("/tmp/shot-edited.png");
    await expect(
      exportEditorFile(file, { desktop: true, invoke }),
    ).resolves.toBe("/tmp/shot-edited.png");
    expect(invoke).toHaveBeenCalledWith("begin_image_export", { suggestedFilename: "shot-edited.png", totalBytes: 3 });
    const [, chunk] = invoke.mock.calls.find(([command]) => command === "save_image_export");
    expect([...new Uint8Array(chunk)]).toEqual([1, 2, 3]);
  });

  it("retains browser download behavior outside the desktop shell", async () => {
    const file = new File(["png"], "shot.png", { type: "image/png" });
    let clickedAnchor;
    const click = vi
      .spyOn(window.HTMLAnchorElement.prototype, "click")
      .mockImplementation(function () { clickedAnchor = this; });
    const urlApi = {
      createObjectURL: vi.fn(() => "blob:test"),
      revokeObjectURL: vi.fn(),
    };
    await expect(
      exportEditorFile(file, {
        desktop: false,
        documentRef: document,
        urlApi,
      }),
    ).resolves.toBeNull();
    expect(click).toHaveBeenCalledTimes(1);
    expect(urlApi.createObjectURL).toHaveBeenCalledWith(file);
    expect(clickedAnchor.download).toBe("shot.png");
    expect(clickedAnchor.href).toBe("blob:test");
    expect(document.querySelector("a[download]")).toBeNull();
    expect(urlApi.revokeObjectURL).not.toHaveBeenCalled();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(urlApi.revokeObjectURL).toHaveBeenCalledWith("blob:test");
  });

  // sc-15954: the two shells must not disagree about what a download contains. The desktop
  // command takes a byte array from the webview and the browser hands an object URL to an
  // <a download>; both are handed the SAME File by exportEditorFile, so the proof is that the
  // bytes the desktop command receives are the bytes the object URL was made from.
  it("hands the desktop command exactly the bytes the browser path would write", async () => {
    const bytes = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 250]);
    // jsdom's Blob has no `arrayBuffer()`, so the File stands in for one the same way the desktop
    // test above does. What is under test is that BOTH branches see this one object.
    const file = { name: "shot.png", size: bytes.length, slice: () => ({ arrayBuffer: async () => bytes.buffer }), arrayBuffer: async () => bytes.buffer };

    const invoke = vi.fn().mockResolvedValue("/tmp/shot.png");
    await exportEditorFile(file, { desktop: true, invoke });
    const [, payload] = invoke.mock.calls.find(([command]) => command === "save_image_export");

    vi.spyOn(window.HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    let downloaded = null;
    const urlApi = {
      createObjectURL: vi.fn((blob) => {
        downloaded = blob;
        return "blob:test";
      }),
      revokeObjectURL: vi.fn(),
    };
    await exportEditorFile(file, { desktop: false, documentRef: document, urlApi });

    expect(downloaded).toBe(file);
    expect([...new Uint8Array(payload)]).toEqual([...bytes]);
    expect([...new Uint8Array(await downloaded.arrayBuffer())]).toEqual([...new Uint8Array(payload)]);
    expect(invoke.mock.calls[0][1].suggestedFilename).toBe(file.name);
    expect(document.querySelector("a[download]")).toBeNull();
  });
});

describe("crop decoded URL ownership", () => {
  it("waits for every decode and revokes successful URLs on partial failure", async () => {
    let resolveLate;
    const late = new Promise((resolve) => { resolveLate = resolve; });
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const operation = collectCropLayers([0, 1], (index) => index ? late : Promise.reject(new Error("bad crop")), () => true);
    resolveLate({ objectUrl: "blob:late" });
    await expect(operation).rejects.toThrow("bad crop");
    expect(revoke).toHaveBeenCalledWith("blob:late");
    revoke.mockRestore();
  });

  it("drops stale decoded layers and retains current successful layers", async () => {
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    let current = true;
    let resolve;
    const operation = collectCropLayers([1], () => new Promise((done) => { resolve = done; }), () => current);
    current = false;
    resolve({ objectUrl: "blob:stale" });
    await expect(operation).resolves.toBeNull();
    expect(revoke).toHaveBeenCalledWith("blob:stale");
    await expect(collectCropLayers([1], async () => ({ objectUrl: "blob:current" }), () => true)).resolves.toEqual([{ objectUrl: "blob:current" }]);
    expect(revoke).not.toHaveBeenCalledWith("blob:current");
    revoke.mockRestore();
  });
});

// ── What Download contains, per document state (sc-15954, epic 15945) ────────
//
// The editor is the one egress path that re-encodes, so it is the one that can silently destroy
// sc-15948's embedded recipe. `editorDownloadPlan` is the single decision both the exported bytes
// and the header caption are read from, which is what stops the claim and the file drifting.
describe("editor download plan", () => {
  const original = { blob: { id: "source-bytes", size: 4096 }, filename: "portrait.png" };

  function doc(overrides = {}, layerOverrides = {}) {
    const installedBlob = overrides.installedBlob ?? original.blob;
    return {
      width: 1024,
      height: 1024,
      source: {
        kind: "asset",
        name: "portrait.png",
        originalExport: { ...original, installedBlob, ...(overrides.originalExport ?? {}) },
      },
      layers: [
        {
          id: "bg",
          blob: installedBlob,
          image: { naturalWidth: 1024, naturalHeight: 1024 },
          visible: true,
          opacity: 1,
          blendMode: "source-over",
          transform: { x: 0, y: 0, scaleX: 1, scaleY: 1, rotation: 0 },
          ...layerOverrides,
        },
      ],
      ...overrides.doc,
    };
  }

  // The verdict is a PARAMETER now, not a field the editor derived itself: `read_workflow_chunk`
  // behind `POST /api/v1/workflows/inspect` decides it, and it arrives after the document is open.
  // `plan(doc)` with no second argument is therefore the pre-answer state, and it must never be
  // the same thing as "no recipe" — see the pending/unknown cases below.
  const plan = (work, state = "present", options = { desktop: false }) =>
    editorDownloadPlan(work, state, options);

  it("hands an untouched PNG straight through, under its own name", () => {
    expect(plan(doc())).toEqual({
      mode: "original",
      reason: null,
      filename: "portrait.png",
      workflow: "present",
      carriesWorkflow: true,
      hadWorkflow: true,
    });
  });

  it("treats an alpha-only active-layer replacement as an edited PNG export", () => {
    const cutoutBlob = { id: "color-key-alpha", size: 4096 };
    const cutout = doc({ installedBlob: original.blob }, { blob: cutoutBlob });
    expect(plan(cutout)).toMatchObject({ mode: "raster", carriesWorkflow: false, hadWorkflow: true });
  });

  // The AC's headline case: open a generated image, change nothing, Download. Before this story
  // that produced a re-encode with the recipe gone and nothing said about it.
  it("never re-rasterizes an unmodified generated image", () => {
    expect(plan(doc()).mode).toBe("original");
    expect(editorDownloadNote(plan(doc())).label).toBe("Recipe included");
  });

  // The passthrough is about the BYTES and the verdict is about their contents, so a document the
  // reader has not answered for yet still goes out untouched — what changes is only the sentence.
  it.each([
    ["pending", "Checking for a recipe…"],
    ["unknown", "Recipe unknown"],
    ["absent", null],
  ])("keeps the passthrough while the verdict is %s", (state, label) => {
    const result = plan(doc(), state);
    expect(result.mode).toBe("original");
    expect(result.carriesWorkflow).toBe(false);
    expect(editorDownloadNote(result)?.label ?? null).toBe(label);
  });

  // Every mutation the editor has replaces or supplements the layer stack, and each one has to
  // fall out of the passthrough. Deliberately NOT keyed on `dirty` — `runSave` clears that on a
  // thoroughly edited document — nor on `edits`, which transforms and layer props never append to.
  it.each([
    ["a crop / colour grade / AI write-back (new bitmap)", {}, { blob: { id: "other-bytes" } }],
    ["a moved layer", {}, { transform: { x: 12, y: 0, scaleX: 1, scaleY: 1, rotation: 0 } }],
    ["a scaled layer", {}, { transform: { x: 0, y: 0, scaleX: 2, scaleY: 1, rotation: 0 } }],
    ["a rotated layer", {}, { transform: { x: 0, y: 0, scaleX: 1, scaleY: 1, rotation: 90 } }],
    ["a faded layer", {}, { opacity: 0.5 }],
    ["a blend mode", {}, { blendMode: "multiply" }],
    ["a hidden layer", {}, { visible: false }],
  ])("re-rasterizes after %s", (_label, overrides, layerOverrides) => {
    const result = plan(doc(overrides, layerOverrides));
    expect(result.mode).toBe("raster");
    expect(result.carriesWorkflow).toBe(false);
    expect(result.filename).toBe("portrait-edited.png");
  });

  it("re-rasterizes once a second layer exists", () => {
    const work = doc();
    work.layers = [...work.layers, { ...work.layers[0], id: "top", blob: { id: "layer-2" } }];
    expect(plan(work).mode).toBe("raster");
  });

  // An outpaint/pad grows the document past the bitmap sitting in it, so the layer alone no
  // longer describes the file that would be written.
  it("re-rasterizes when the document is bigger than the bitmap in it", () => {
    const work = doc();
    work.width = 1536;
    expect(plan(work).mode).toBe("raster");
  });

  // The desktop shell refuses a payload over `MAX_EXPORT_BYTES` (apps/desktop/src/settings.rs).
  // Before sc-15954 that ceiling was unreachable — every editor export was a canvas raster bounded
  // by EDITOR_CANVAS_MAX_SIDE — and the byte-exact passthrough made it reachable, so an untouched
  // 300 MB source would have hard-errored on a file that used to download fine. The plan falls
  // back to the raster (the pre-sc-15954 behaviour) and says why, before the click.
  it("falls back to the raster on desktop for a source over the shell's export ceiling", () => {
    const work = doc({ originalExport: { blob: { id: "source-bytes", size: MAX_DESKTOP_EXPORT_BYTES + 1 } } });
    work.layers[0].blob = work.source.originalExport.installedBlob;
    const result = plan(work, "present", { desktop: true });
    expect(result.mode).toBe("raster");
    expect(result.reason).toBe(RASTER_REASON_DESKTOP_CAP);
    const note = editorDownloadNote(result);
    expect(note.label).toBe("Recipe not carried");
    expect(note.detail).toContain("256 MB");
    // The browser writes through an object URL and has no such ceiling, so the same file passes
    // through there.
    expect(plan(work, "present", { desktop: false }).mode).toBe("original");
  });

  // THE geometry trap this story exists for. `boundedEditorCanvasDimensions` resamples anything
  // over EDITOR_CANVAS_MAX_SIDE on load, so the canvas is a proxy and the document dimensions are
  // the proxy's. Re-embedding the envelope into that raster would attach a 8192²-wide recipe to a
  // 4096² file. The passthrough cannot: it ships the ORIGINAL blob, whose pixels and whose
  // envelope are the same file's.
  it("passes the original file through — not the downscaled proxy — for an untouched huge image", () => {
    const proxy = { id: "downscaled-proxy" };
    const work = doc({ installedBlob: proxy, doc: { width: 4096, height: 4096 } });
    work.layers[0].image = { naturalWidth: 4096, naturalHeight: 4096 };
    work.source.editorDownscaled = { width: 4096, height: 4096, scaled: true, sourceWidth: 8192, sourceHeight: 8192 };

    expect(plan(work).mode).toBe("original");
    // The bytes that go out are the source's, so nothing in the file can claim a resolution the
    // file does not have.
    expect(work.source.originalExport.blob).toBe(original.blob);
    expect(work.source.originalExport.blob).not.toBe(proxy);
  });

  // The invariant, stated directly: a freshly encoded raster NEVER carries an envelope. It is the
  // one thing that would let the editor emit a recipe that does not reproduce its file.
  it("never reports a re-encoded raster as carrying a recipe", () => {
    for (const work of [
      doc({}, { blob: { id: "edited" } }),
      doc({}, { opacity: 0.2 }),
      { width: 10, height: 10, source: { name: "x.png" }, layers: [] },
      null,
    ]) {
      const result = plan(work);
      if (result.mode === "raster") expect(result.carriesWorkflow).toBe(false);
    }
  });

  // A JPEG, a blank canvas, an AI result: none of them can carry the envelope, so the question is
  // ANSWERED rather than open, and the state is `absent` even when the caller passes something
  // else. `unknown` here would print "Recipe unknown" over every JPEG the editor ever opens.
  it("falls back to a raster for a source the editor could not vouch for", () => {
    const work = doc();
    delete work.source.originalExport;
    expect(plan(work, "unknown")).toEqual({
      mode: "raster",
      reason: null,
      filename: "portrait-edited.png",
      workflow: "absent",
      carriesWorkflow: false,
      hadWorkflow: false,
    });
    expect(editorDownloadNote(plan(work, "unknown"))).toBeNull();
  });
});

describe("editor download note", () => {
  const note = (plan, options) => editorDownloadNote(plan, options);
  const DOWNSCALED = { width: 4096, height: 4096, scaled: true, sourceWidth: 8192, sourceHeight: 8192 };

  // Silence is only correct when the READER walked the file and found nothing, and the download is
  // the size it looks. Every other combination says something.
  it("says nothing about an ordinary image the reader confirmed carries no recipe", () => {
    expect(note({ mode: "original", workflow: "absent" })).toBeNull();
    expect(note({ mode: "raster", workflow: "absent" })).toBeNull();
    expect(note(null)).toBeNull();
  });

  it("announces the loss on an edited document, in visible text", () => {
    const row = note({ mode: "raster", workflow: "present", carriesWorkflow: false });
    expect(row.tone).toBe("dropped");
    expect(row.label).toBe("Recipe not carried");
    expect(row.detail).toMatch(/is not in it/);
  });

  // The other direction is announced too. The passthrough puts an authored prompt into a
  // downloaded file where the old behaviour destroyed it, and someone deciding whether to send an
  // image to a client is owed that sentence — which is why it names the control that strips it.
  //
  // The control is named from the shared constant and the advice points at the LIBRARY: `runSave`
  // rasterizes, so an image saved to the Library from the editor never carries the recipe in the
  // first place and "save it here, then strip it" was directions to a copy that had already lost
  // what the user was trying to remove.
  it("announces the inclusion too, and names the real way to strip it", () => {
    const row = note({ mode: "original", workflow: "present", carriesWorkflow: true });
    expect(row.tone).toBe("included");
    expect(row.label).toBe("Recipe included");
    expect(row.detail).toContain(SAVE_WITHOUT_WORKFLOW_LABEL);
    expect(row.detail).toContain("in the Library");
  });

  // ── The two states a first cut left silent ──────────────────────────────────
  //
  // Both were `carriesWorkflow: false` before, indistinguishable from "this file has no recipe".
  // An untouched export then shipped a recipe with no pill at all, and an edited one dropped a
  // real recipe with no pill at all — the two outcomes AC2 forbids by name.
  it("renders a verdict that has not arrived rather than reading as 'no recipe'", () => {
    const row = note({ mode: "original", workflow: "pending" });
    expect(row.tone).toBe("pending");
    expect(row.label).toBe("Checking for a recipe…");
    expect(row.detail).toMatch(/not yet known/);
  });

  it.each([
    ["original", /anything in it travels/],
    ["raster", /anything the original carried is not in it/],
  ])("renders a verdict the reader could not produce (%s)", (mode, detail) => {
    const row = note({ mode, workflow: "unknown" });
    expect(row.tone).toBe("unknown");
    expect(row.label).toBe("Recipe unknown");
    expect(row.detail).toMatch(/not that it has none/);
    expect(row.detail).toMatch(detail);
  });

  // ── The resolution, which changed for everyone and not only for recipes ─────
  //
  // sc-15954 made the over-ceiling banner false: the downscale used to apply to the export too,
  // and now an untouched download is the ORIGINAL file at its original size. With no recipe in the
  // file there was no other surface at all, so a large scan's download silently changed size.
  it("states the resolution for a resampled source even when there is no recipe", () => {
    const row = note({ mode: "original", workflow: "absent" }, { downscaled: DOWNSCALED });
    expect(row.tone).toBe("size");
    expect(row.label).toBe("Original size");
    expect(row.detail).toContain("8192 × 8192");
    expect(row.detail).toContain("4096 × 4096");

    const edited = note({ mode: "raster", workflow: "absent" }, { downscaled: DOWNSCALED });
    expect(edited.label).toBe("Working size");
    expect(edited.detail).toMatch(/4096 × 4096 working size/);
  });

  // A recipe-free source over the desktop ceiling is the one case where nothing was RESIZED and
  // the download is still not the file you opened. "Working size" would be a claim about a resize
  // that did not happen, so the label names what actually changed.
  it("names the desktop-ceiling fallback for a recipe-free source", () => {
    const row = note({ mode: "raster", reason: RASTER_REASON_DESKTOP_CAP, workflow: "absent" });
    expect(row.label).toBe("Not the original file");
    expect(row.detail).toContain("256 MB");
    expect(row.detail).not.toMatch(/×/);
  });

  it("keeps the recipe headline and appends the resolution when both apply", () => {
    const row = note({ mode: "original", workflow: "present" }, { downscaled: DOWNSCALED });
    expect(row.label).toBe("Recipe included");
    expect(row.detail).toContain("8192 × 8192");
  });

  // The banner on the canvas and the pill beside the button render the same helper, so they cannot
  // describe the same click differently — including under the desktop ceiling, where an untouched
  // download IS the working copy.
  it("gives the banner one sentence per plan, and nothing when nothing was resampled", () => {
    expect(downloadSizeSentence({ mode: "original" }, null)).toBe("");
    expect(downloadSizeSentence({ mode: "original" }, { scaled: false })).toBe("");
    expect(downloadSizeSentence({ mode: "original" }, DOWNSCALED)).toMatch(
      /saves the original file at 8192 × 8192/,
    );
    expect(
      downloadSizeSentence({ mode: "raster", reason: RASTER_REASON_DESKTOP_CAP }, DOWNSCALED),
    ).toMatch(/writes a new PNG at the 4096 × 4096 working size/);
  });
});

// ── The two outcomes AC2 forbids, on the file that provoked them ─────────────
//
// An 8192² SeedVR2 upscale output is a routine SceneWorks artifact. It is over
// EDITOR_CANVAS_MAX_SIDE (so the canvas is a proxy) and it was over the deleted walker's 64 MiB
// scan ceiling (so the walker answered "no recipe" for it, whatever it carried). With the walker
// gone the reader answers, and both of the AC's named failures are unreachable:
//
// * untouched → the recipe ships FLAGGED, never silently;
// * edited → the loss is flagged, never silent.
//
// The one thing that could reopen either is a state that renders as nothing, which is why the two
// non-answers are asserted on the same document.
describe("the AC-forbidden outcomes, on an 8192² over-ceiling source", () => {
  const DOWNSCALED = { width: 4096, height: 4096, scaled: true, sourceWidth: 8192, sourceHeight: 8192 };
  const sourceBlob = { id: "8192-source", size: 90 * 1024 * 1024 };
  const proxyBlob = { id: "4096-proxy" };

  function doc({ edited = false } = {}) {
    return {
      width: 4096,
      height: 4096,
      source: {
        kind: "asset",
        name: "upscale.png",
        editorDownscaled: DOWNSCALED,
        originalExport: { blob: sourceBlob, filename: "upscale.png", installedBlob: proxyBlob },
      },
      layers: [
        {
          id: "bg",
          blob: edited ? { id: "cropped" } : proxyBlob,
          image: { naturalWidth: 4096, naturalHeight: 4096 },
          visible: true,
          opacity: 1,
          blendMode: "source-over",
          transform: { x: 0, y: 0, scaleX: 1, scaleY: 1, rotation: 0 },
        },
      ],
    };
  }

  const noteFor = (work, state) =>
    editorDownloadNote(editorDownloadPlan(work, state, { desktop: false }), {
      downscaled: DOWNSCALED,
    });

  it("flags the recipe on an untouched export instead of shipping it silently", () => {
    const plan = editorDownloadPlan(doc(), "present", { desktop: false });
    expect(plan.mode).toBe("original");
    expect(plan.carriesWorkflow).toBe(true);
    expect(noteFor(doc(), "present").label).toBe("Recipe included");
  });

  it("flags the loss on an edited export instead of dropping the recipe silently", () => {
    const plan = editorDownloadPlan(doc({ edited: true }), "present", { desktop: false });
    expect(plan.mode).toBe("raster");
    expect(plan.carriesWorkflow).toBe(false);
    expect(plan.hadWorkflow).toBe(true);
    expect(noteFor(doc({ edited: true }), "present").label).toBe("Recipe not carried");
  });

  // The states that used to be indistinguishable from "no recipe". Neither may render as nothing
  // on either branch, or one of the two outcomes above reopens for exactly this file.
  it.each([
    ["pending", false, "Checking for a recipe…"],
    ["pending", true, "Checking for a recipe…"],
    ["unknown", false, "Recipe unknown"],
    ["unknown", true, "Recipe unknown"],
  ])("still says something while the verdict is %s (edited: %s)", (state, edited, label) => {
    expect(noteFor(doc({ edited }), state).label).toBe(label);
  });

  // And the case with no recipe at all — a large scan, a foreign PNG — where sc-15954 still
  // changed which resolution the file downloads at.
  it("states the resolution change even with no recipe in the file", () => {
    expect(noteFor(doc(), "absent").detail).toContain("8192 × 8192");
    expect(noteFor(doc({ edited: true }), "absent").detail).toContain("4096 × 4096");
  });
});

describe("crop geometry", () => {
  it("resolves ratio keys, transposing only non-square ratios on rotate", () => {
    expect(cropRatioForKey("free", false)).toBeNull();
    expect(cropRatioForKey("1:1", false)).toBe(1);
    expect(cropRatioForKey("1:1", true)).toBe(1); // square is unaffected by rotate
    expect(cropRatioForKey("16:9", false)).toBeCloseTo(16 / 9);
    expect(cropRatioForKey("16:9", true)).toBeCloseTo(9 / 16);
    expect(cropRatioForKey("3:4", true)).toBeCloseTo(4 / 3);
  });

  it("centers the largest rect of the ratio that fits in the image", () => {
    // Square in a landscape image → limited by height, centered horizontally.
    expect(centeredCropRect(1000, 500, 1)).toEqual({ x: 250, y: 0, width: 500, height: 500 });
    // 16:9 in a 1000×500 image → limited by height (562.5 > 500), centered.
    const wide = centeredCropRect(1000, 500, 16 / 9);
    expect(wide.height).toBe(500);
    expect(wide.width).toBeCloseTo((500 * 16) / 9);
    expect(wide.x).toBeCloseTo((1000 - (500 * 16) / 9) / 2);
    expect(wide.y).toBe(0);
    // Freeform → centered 80% box.
    expect(centeredCropRect(800, 600, null)).toEqual({ x: 80, y: 60, width: 640, height: 480 });
  });
});

describe("box layout (Workstream A)", () => {
  it("normalizes a rect to a 0–1000 bbox in exact y_min,x_min,y_max,x_max order", () => {
    // Asymmetric rect in a 1000×1000 image makes the component order unambiguous.
    expect(rectToBbox({ x: 100, y: 200, width: 300, height: 400 }, 1000, 1000)).toEqual([200, 100, 600, 400]);
    // Non-square image: x scales by width, y by height, independently.
    expect(rectToBbox({ x: 250, y: 250, width: 250, height: 250 }, 500, 1000)).toEqual([250, 500, 500, 1000]);
  });

  it("clamps out-of-canvas rects and a full-canvas rect to the grid edges", () => {
    expect(rectToBbox({ x: 0, y: 0, width: 800, height: 600 }, 800, 600)).toEqual([0, 0, 1000, 1000]);
    // Overflow past the right/bottom and a negative origin clamp to [0,1000].
    expect(rectToBbox({ x: -50, y: -50, width: 2000, height: 2000 }, 800, 600)).toEqual([0, 0, 1000, 1000]);
  });

  it("rounds sub-pixel coordinates and survives a flipped (negative-size) rect", () => {
    // 1px in a 2000px canvas → 0.5 → rounds to 1 on the 0–1000 grid.
    expect(rectToBbox({ x: 1, y: 1, width: 0, height: 0 }, 2000, 2000)).toEqual([1, 1, 1, 1]);
    // A rect dragged up-left has negative width/height; min/max keep min ≤ max.
    expect(rectToBbox({ x: 400, y: 600, width: -300, height: -400 }, 1000, 1000)).toEqual([200, 100, 600, 400]);
  });

  it("round-trips a bbox back to image-pixel coordinates", () => {
    const rect = bboxToRect([200, 100, 600, 400], 1000, 1000);
    expect(rect).toEqual({ x: 100, y: 200, width: 300, height: 400 });
    // Quantized round-trip: rect → bbox → rect recovers the rect to grid resolution.
    const back = bboxToRect(rectToBbox({ x: 100, y: 200, width: 300, height: 400 }, 1000, 1000), 1000, 1000);
    expect(back).toEqual({ x: 100, y: 200, width: 300, height: 400 });
  });

  it("validates hex colors as strictly uppercase #RRGGBB", () => {
    expect(isValidHexColor("#FF0000")).toBe(true);
    expect(isValidHexColor("#ff0000")).toBe(false); // lowercase rejected (S3 is case-sensitive)
    expect(isValidHexColor("#F00")).toBe(false); // shorthand rejected
    expect(isValidHexColor("FF0000")).toBe(false); // missing '#'
    expect(isValidHexColor(null)).toBe(false);
  });

  it("enforces ≤5 valid colors per element and ≤16 across the document", () => {
    expect(MAX_BOX_PALETTE).toBe(5);
    expect(MAX_DOCUMENT_PALETTE).toBe(16);
    expect(boxPaletteIsValid(undefined)).toBe(true); // optional
    expect(boxPaletteIsValid(["#FF0000", "#00FF00"])).toBe(true);
    expect(boxPaletteIsValid(["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF"])).toBe(false);
    expect(boxPaletteIsValid(["#ff0000"])).toBe(false); // lowercase entry invalidates the palette

    // Document palette is the order-preserving, de-duplicated union of per-box palettes.
    const boxes = [
      { colorPalette: ["#FF0000", "#00FF00"] },
      { colorPalette: ["#00FF00", "#0000FF"] }, // #00FF00 already seen
    ];
    expect(documentPalette(boxes)).toEqual(["#FF0000", "#00FF00", "#0000FF"]);
    expect(documentPaletteIsValid(boxes)).toBe(true);

    // 17 distinct colors across boxes exceeds the overall cap of 16.
    const many = Array.from({ length: 17 }, (_, i) => ({
      colorPalette: [`#${i.toString(16).toUpperCase().padStart(6, "0")}`],
    }));
    expect(documentPalette(many)).toHaveLength(17);
    expect(documentPaletteIsValid(many)).toBe(false);
  });

  it("validates a box: positive geometry, known type, required desc, text iff type==='text'", () => {
    expect(BOX_TYPES).toEqual(["obj", "text"]);
    const obj = { rect: { x: 0, y: 0, width: 10, height: 10 }, type: "obj", desc: "a cat" };
    expect(boxIsValid(obj)).toBe(true);

    // Zero/negative geometry is invalid.
    expect(boxIsValid({ ...obj, rect: { x: 0, y: 0, width: 0, height: 10 } })).toBe(false);
    // Unknown type is invalid.
    expect(boxIsValid({ ...obj, type: "scribble" })).toBe(false);
    // Missing/blank desc is invalid.
    expect(boxIsValid({ ...obj, desc: "   " })).toBe(false);

    // A text box additionally requires a non-empty literal string.
    const text = { rect: { x: 0, y: 0, width: 10, height: 10 }, type: "text", desc: "a sign" };
    expect(boxIsValid(text)).toBe(false);
    expect(boxIsValid({ ...text, text: "OPEN" })).toBe(true);
  });
});

describe("box drawing tool (Workstream A, sc-6090)", () => {
  it("ships a palette of distinct, valid uppercase #RRGGBB colors", () => {
    expect(BOX_PALETTE.length).toBeGreaterThanOrEqual(6);
    expect(BOX_PALETTE.every((entry) => isValidHexColor(entry.value))).toBe(true);
    expect(BOX_PALETTE.every((entry) => typeof entry.name === "string" && entry.name)).toBe(true);
    const values = BOX_PALETTE.map((entry) => entry.value);
    expect(new Set(values).size).toBe(values.length); // all distinct
  });

  it("normalizes a drag into a positive-size rect regardless of direction", () => {
    expect(rectFromPoints({ x: 10, y: 20 }, { x: 40, y: 60 })).toEqual({ x: 10, y: 20, width: 30, height: 40 });
    // Dragged up-left → same rect (min origin, abs size).
    expect(rectFromPoints({ x: 40, y: 60 }, { x: 10, y: 20 })).toEqual({ x: 10, y: 20, width: 30, height: 40 });
  });

  it("clamps a box rect inside the canvas with a minimum size", () => {
    // Fully inside → unchanged.
    expect(clampRectToCanvas({ x: 10, y: 10, width: 100, height: 50 }, 800, 600)).toEqual({
      x: 10,
      y: 10,
      width: 100,
      height: 50,
    });
    // Overflowing the right/bottom edge → pushed back inside.
    expect(clampRectToCanvas({ x: 700, y: 500, width: 400, height: 400 }, 800, 600)).toEqual({
      x: 400,
      y: 200,
      width: 400,
      height: 400,
    });
    // Negative origin → clamped to 0.
    expect(clampRectToCanvas({ x: -20, y: -10, width: 100, height: 50 }, 800, 600)).toEqual({
      x: 0,
      y: 0,
      width: 100,
      height: 50,
    });
    // Sub-minimum size → grown to MIN_BOX_PX.
    const tiny = clampRectToCanvas({ x: 5, y: 5, width: 2, height: 1 }, 800, 600);
    expect(tiny.width).toBe(MIN_BOX_PX);
    expect(tiny.height).toBe(MIN_BOX_PX);
  });

  it("builds a box record with the sc-6089 shape and safe metadata defaults", () => {
    const box = makeBox("box_1", { x: 1, y: 2, width: 3, height: 4 }, "#FF0000");
    expect(box).toEqual({
      id: "box_1",
      rect: { x: 1, y: 2, width: 3, height: 4 },
      color: "#FF0000",
      type: "obj",
      desc: "",
      text: "",
      colorPalette: [],
    });
  });

  it("derives a translucent rgba fill from a hex color, with a neutral fallback", () => {
    expect(boxFillStyle("#FF0000", 0.18)).toBe("rgba(255,0,0,0.18)");
    expect(boxFillStyle("#2962FF", 0.18)).toBe("rgba(41,98,255,0.18)");
    // Invalid color → neutral grey so the overlay still renders.
    expect(boxFillStyle("nope", 0.18)).toBe("rgba(127,127,127,0.18)");
  });
});

describe("per-box metadata (Workstream A, sc-6091)", () => {
  it("appends palette colors, uppercasing and ignoring dups / invalid / over-cap", () => {
    expect(addPaletteColor([], "#ff0000")).toEqual(["#FF0000"]); // uppercased
    expect(addPaletteColor(["#FF0000"], "#FF0000")).toEqual(["#FF0000"]); // dup → unchanged
    expect(addPaletteColor(undefined, "#00FF00")).toEqual(["#00FF00"]); // absent palette ok
    expect(addPaletteColor(["#FF0000"], "nope")).toEqual(["#FF0000"]); // invalid → unchanged
    // At the ≤5 cap, a 6th is rejected (returns the same array reference).
    const full = ["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF"];
    expect(addPaletteColor(full, "#00FFFF")).toBe(full);
  });

  it("removes a palette color", () => {
    expect(removePaletteColor(["#FF0000", "#00FF00"], "#FF0000")).toEqual(["#00FF00"]);
    expect(removePaletteColor(undefined, "#FF0000")).toEqual([]);
  });

  it("reports the metadata gaps that block a valid Ideogram element", () => {
    // An obj box needs only a description.
    expect(boxMetadataGaps({ type: "obj", desc: "a cat" })).toEqual([]);
    expect(boxMetadataGaps({ type: "obj", desc: "" })).toContain("a description");
    // A text box also needs the literal text.
    expect(boxMetadataGaps({ type: "text", desc: "a sign", text: "" })).toContain("the literal text");
    expect(boxMetadataGaps({ type: "text", desc: "a sign", text: "OPEN" })).toEqual([]);
    // An over-cap / invalid palette is flagged.
    const tooMany = ["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF"];
    expect(boxMetadataGaps({ type: "obj", desc: "x", colorPalette: tooMany })).toContain("a valid color palette (≤5)");
  });
});

describe("blank-canvas new layout (Workstream A, sc-6092)", () => {
  it("derives W×H from an aspect + long-side, as multiples of 16 in [256,2048]", () => {
    expect(blankCanvasDims("1:1", 1024)).toEqual({ width: 1024, height: 1024 });
    // Landscape: long side is width; 16:9 of 1024 = 576.
    expect(blankCanvasDims("16:9", 1024)).toEqual({ width: 1024, height: 576 });
    // Portrait: long side is height.
    expect(blankCanvasDims("9:16", 1024)).toEqual({ width: 576, height: 1024 });
  });

  it("snaps to a multiple of 16 and clamps out-of-range sizes", () => {
    const dims = blankCanvasDims("3:2", 2048); // 2048 / 1.5 = 1365.33 → snaps to 1360
    expect(dims.width).toBe(2048);
    expect(dims.height % 16).toBe(0);
    expect(dims.height).toBe(1360);
    // Below the floor clamps up to 256; above the ceiling clamps to 2048.
    expect(blankCanvasDims("1:1", 100)).toEqual({ width: 256, height: 256 });
    expect(blankCanvasDims("1:1", 4000)).toEqual({ width: 2048, height: 2048 });
  });

  it("every preset size is itself a valid in-range multiple of 16", () => {
    expect(BLANK_CANVAS_SIZES.every((size) => size % 16 === 0 && size >= 256 && size <= 2048)).toBe(true);
  });
});

describe("bake → pass-through edit (Workstream A, sc-6093)", () => {
  it("paints each box as a solid colored rect onto the context, in order", () => {
    // Fake 2D context recording fillStyle at each fillRect call (jsdom has no canvas).
    const calls = [];
    const ctx = {
      _fill: null,
      set fillStyle(v) {
        this._fill = v;
      },
      get fillStyle() {
        return this._fill;
      },
      fillRect(x, y, w, h) {
        calls.push({ color: this._fill, x, y, w, h });
      },
    };
    const boxes = [
      { color: "#FF0000", rect: { x: 10, y: 20, width: 30, height: 40 } },
      { color: "#2962FF", rect: { x: 5, y: 6, width: 7, height: 8 } },
    ];
    paintBoxesOnContext(ctx, boxes);
    expect(calls).toEqual([
      { color: "#FF0000", x: 10, y: 20, w: 30, h: 40 },
      { color: "#2962FF", x: 5, y: 6, w: 7, h: 8 },
    ]);
  });

  it("no-ops on an empty/absent box list", () => {
    const calls = [];
    const ctx = { fillStyle: null, fillRect: () => calls.push(1) };
    paintBoxesOnContext(ctx, []);
    paintBoxesOnContext(ctx, undefined);
    expect(calls).toHaveLength(0);
  });
});

describe("auto color-prompt (Workstream A, sc-6094)", () => {
  it("maps palette colors to friendly names and falls back to the hex", () => {
    expect(colorName("#FF0000")).toBe("red");
    expect(colorName("#2962FF")).toBe("blue");
    expect(colorName("#123456")).toBe("#123456"); // custom → hex fallback
  });

  it("composes an editable color-keyed prompt, one clause per described box", () => {
    const boxes = [
      { color: "#FF0000", type: "obj", desc: "a sports car" },
      { color: "#2962FF", type: "text", text: "OPEN", desc: "neon sign" },
    ];
    expect(composeColorPrompt(boxes)).toBe(
      'Replace the red region with a sports car. Place the text "OPEN" in the blue region (neon sign).',
    );
  });

  it("skips boxes missing the needed text and returns '' when nothing is describable", () => {
    expect(composeColorPrompt([])).toBe("");
    expect(composeColorPrompt([{ color: "#FF0000", type: "obj", desc: "  " }])).toBe("");
    expect(composeColorPrompt([{ color: "#2962FF", type: "text", text: "", desc: "x" }])).toBe("");
    // A described obj among empty ones still composes.
    expect(
      composeColorPrompt([
        { color: "#FF0000", type: "obj", desc: "" },
        { color: "#00C853", type: "obj", desc: "a tree" },
      ]),
    ).toBe("Replace the green region with a tree.");
  });
});

describe("boxes → Ideogram elements[] adapter (Workstream A, sc-6095)", () => {
  const boxes = [
    {
      id: "box_1",
      type: "obj",
      desc: "a sports car",
      rect: { x: 100, y: 200, width: 300, height: 400 },
      colorPalette: ["#FF0000", "#000000"],
    },
    {
      id: "box_2",
      type: "text",
      text: "OPEN",
      desc: "neon sign",
      rect: { x: 0, y: 0, width: 500, height: 250 },
      colorPalette: [],
    },
  ];

  it("emits one element per box with bbox + S3 keys in canonical order", () => {
    const els = boxesToIdeogramElements(boxes, 1000, 1000);
    expect(els).toHaveLength(2);
    // obj: type, bbox, desc, color_palette — exact key order.
    expect(Object.keys(els[0])).toEqual([...ELEMENT_KEY_ORDER_OBJ]);
    expect(els[0]).toMatchObject({ type: "obj", bbox: [200, 100, 600, 400], desc: "a sports car" });
    expect(els[0].color_palette).toEqual(["#FF0000", "#000000"]);
    // text: type, bbox, text, desc, color_palette — and an empty palette is omitted.
    expect(Object.keys(els[1])).toEqual(["type", "bbox", "text", "desc"]);
    expect(els[1]).toMatchObject({ type: "text", bbox: [0, 0, 250, 500], text: "OPEN", desc: "neon sign" });
    expect("color_palette" in els[1]).toBe(false);
  });

  it("produces elements that pass the epic-4725 S3 verifier and serialize in order", () => {
    const caption = {
      compositional_deconstruction: { background: "a city street", elements: boxesToIdeogramElements(boxes, 1000, 1000) },
    };
    // No verifier ERRORS (key order is a warning at most; here it should be clean).
    expect(verifyCaption(caption).filter((i) => i.severity === "error")).toEqual([]);
    // Canonical serialization keeps the obj/text key order.
    const json = serializeCaption(caption);
    expect(json).toContain('{"type": "obj", "bbox": [200, 100, 600, 400], "desc": "a sports car"');
    expect(json).toContain('{"type": "text", "bbox": [0, 0, 250, 500], "text": "OPEN", "desc": "neon sign"}');
  });

  it("normalizes lowercase palette hex to uppercase and drops invalid entries", () => {
    const els = boxesToIdeogramElements(
      [{ type: "obj", desc: "x", rect: { x: 0, y: 0, width: 10, height: 10 }, colorPalette: ["#ff0000", "nope", "#00ff00"] }],
      100,
      100,
    );
    expect(els[0].color_palette).toEqual(["#FF0000", "#00FF00"]);
  });
});

describe("upscale job", () => {
  it("constrains factors per engine", () => {
    expect(upscaleFactorsForEngine("real-esrgan")).toEqual([2, 4]);
    expect(upscaleFactorsForEngine("seedvr2")).toEqual([2, 4]);
    expect(upscaleFactorsForEngine("aura-sr")).toEqual([4]);
    expect(upscaleFactorsForEngine("unknown")).toEqual([2, 4]);
  });

  it("exposes the softness control only for seedvr2 (sc-4815)", () => {
    expect(upscaleEngineHasSoftness("seedvr2")).toBe(true);
    expect(upscaleEngineHasSoftness("real-esrgan")).toBe(false);
    expect(upscaleEngineHasSoftness("aura-sr")).toBe(false);
  });

  it("builds the image_upscale job body the worker expects (sourceAssetId/factor/engine)", () => {
    const body = buildUpscaleJobBody({
      project: { id: "project_1", name: "My Project" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      factor: 4,
      engine: "real-esrgan",
      displayName: "shot.png",
    });
    expect(body).toEqual({
      type: "image_upscale",
      projectId: "project_1",
      projectName: "My Project",
      requestedGpu: "auto",
      payload: {
        projectId: "project_1",
        sourceAssetId: "asset_scratch",
        factor: 4,
        engine: "real-esrgan",
        displayName: "shot.png",
      },
    });
  });

  it("threads softness into a seedvr2 job, and omits it for engines that ignore it (sc-4815)", () => {
    const seed = buildUpscaleJobBody({
      project: { id: "project_1" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      factor: 2,
      engine: "seedvr2",
      displayName: "shot.png",
      softness: 0.5,
    });
    expect(seed.payload.engine).toBe("seedvr2");
    expect(seed.payload.softness).toBe(0.5);

    // Real-ESRGAN ignores softness even if a value is passed.
    const esrgan = buildUpscaleJobBody({
      project: { id: "project_1" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      factor: 2,
      engine: "real-esrgan",
      softness: 0.5,
    });
    expect(esrgan.payload).not.toHaveProperty("softness");

    // seedvr2 without an explicit softness omits the key (worker defaults to 0).
    const seedNoSoftness = buildUpscaleJobBody({
      project: { id: "project_1" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      factor: 2,
      engine: "seedvr2",
    });
    expect(seedNoSoftness.payload).not.toHaveProperty("softness");
  });

  it("threads creativity into a kandinsky-imagesr job, omits softness, and omits creativity on other engines (SW-7281)", () => {
    const kandinsky = buildUpscaleJobBody({
      project: { id: "project_1" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      factor: 4,
      engine: "kandinsky-imagesr",
      displayName: "shot.png",
      softness: 0.5,
      creativity: 6,
    });
    expect(kandinsky.payload).toEqual({
      projectId: "project_1",
      sourceAssetId: "asset_scratch",
      factor: 4,
      engine: "kandinsky-imagesr",
      displayName: "shot.png",
      creativity: 6,
    });
    const esrgan = buildUpscaleJobBody({
      project: { id: "project_1" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      factor: 2,
      engine: "real-esrgan",
      creativity: 6,
    });
    expect(esrgan.payload).not.toHaveProperty("creativity");
  });
});

describe("detail job", () => {
  it("filters to image_detail-capable models", () => {
    const models = [
      { id: "realvisxl", capabilities: ["text_to_image", "edit_image", "image_detail"] },
      { id: "flux", capabilities: ["text_to_image"] },
      { id: "sdxl", capabilities: ["image_detail"] },
    ];
    expect(detailCapableModels(models).map((m) => m.id)).toEqual(["realvisxl", "sdxl"]);
    expect(detailCapableModels([])).toEqual([]);
    expect(detailCapableModels(undefined)).toEqual([]);
  });

  it("builds the image_detail job body the worker expects (model + advanced.strength/cnScale)", () => {
    const body = buildDetailJobBody({
      project: { id: "project_1", name: "My Project" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      model: "realvisxl",
      strength: 0.55,
      cnScale: 0.7,
      displayName: "shot.png",
    });
    expect(body).toEqual({
      type: "image_detail",
      projectId: "project_1",
      projectName: "My Project",
      requestedGpu: "auto",
      payload: {
        projectId: "project_1",
        sourceAssetId: "asset_scratch",
        model: "realvisxl",
        displayName: "shot.png",
        advanced: { strength: 0.55, cnScale: 0.7 },
      },
    });
  });

  // The tile ControlNet is a `type:"utility"` dependency the Detail run needs but the image-only
  // picker never lists — the panel looks it up in the full catalog to gate the run + offer an install.
  it("finds the tile ControlNet in the full catalog by its utility id", () => {
    const models = [
      { id: "realvisxl", type: "image", installState: "installed" },
      { id: TILE_CONTROLNET_MODEL_ID, type: "utility", installState: "missing" },
    ];
    expect(tileControlNetModel(models)?.id).toBe(TILE_CONTROLNET_MODEL_ID);
    expect(tileControlNetModel([{ id: "realvisxl" }])).toBeNull();
    expect(tileControlNetModel(undefined)).toBeNull();
  });

  it("treats the tile ControlNet as ready only when present and not 'missing'", () => {
    // Absent from the catalog → not ready (so the run is gated, not silently allowed to fail).
    expect(tileControlNetInstalled([{ id: "realvisxl", installState: "installed" }])).toBe(false);
    expect(tileControlNetInstalled(undefined)).toBe(false);
    // Present but not downloaded → not ready.
    expect(
      tileControlNetInstalled([{ id: TILE_CONTROLNET_MODEL_ID, installState: "missing" }]),
    ).toBe(false);
    expect(
      tileControlNetInstalled([{ id: TILE_CONTROLNET_MODEL_ID, installState: "incomplete" }]),
    ).toBe(false);
    // Present and installed → ready.
    expect(
      tileControlNetInstalled([{ id: TILE_CONTROLNET_MODEL_ID, installState: "installed" }]),
    ).toBe(true);
  });
});

describe("save / export", () => {
  it("derives an -edited.png export filename, always PNG", () => {
    expect(editedFilename({ name: "shot.jpg" })).toBe("shot-edited.png");
    expect(editedFilename({ name: "portrait.png" })).toBe("portrait-edited.png");
    expect(editedFilename({ name: "no-extension" })).toBe("no-extension-edited.png");
    // Falls back to a default when the source has no usable name.
    expect(editedFilename(null)).toBe("image-edited.png");
    expect(editedFilename({})).toBe("image-edited.png");
  });

  it("builds provenance that links a saved edit to its asset source + edit chain", () => {
    const provenance = buildSaveProvenance({
      source: { kind: "asset", assetId: "asset_src", name: "shot.png" },
      edits: [{ op: "crop", width: 100, height: 100 }, { op: "upscale", engine: "real-esrgan", factor: 4 }],
      width: 400,
      height: 400,
    });
    expect(provenance).toEqual({
      editor: "image_editor",
      source: { kind: "asset", assetId: "asset_src", name: "shot.png" },
      edits: [{ op: "crop", width: 100, height: 100 }, { op: "upscale", engine: "real-esrgan", factor: 4 }],
      width: 400,
      height: 400,
    });
  });

  it("records uploads as a source kind with no asset id (nothing to link)", () => {
    const provenance = buildSaveProvenance({
      source: { kind: "upload", name: "drag.png" },
      edits: [],
      width: 10,
      height: 20,
    });
    expect(provenance.source).toEqual({ kind: "upload", name: "drag.png" });
    expect(provenance.edits).toEqual([]);
  });

  it("summarizes a multi-layer stack into provenance, omitting it for single-layer (sc-6121)", () => {
    const layers = [
      { name: "Background", opacity: 1, blendMode: "source-over", visible: true, image: {}, blob: {} },
      { name: "Sky", opacity: 0.5, blendMode: "multiply", visible: false, image: {}, blob: {} },
    ];
    const multi = buildSaveProvenance({ source: { kind: "upload", name: "x.png" }, edits: [], width: 4, height: 4, layers });
    expect(multi.layers).toEqual([
      { name: "Background", opacity: 1, blendMode: "source-over", visible: true },
      { name: "Sky", opacity: 0.5, blendMode: "multiply", visible: false },
    ]);
    // A single-layer document (or no layers) carries no summary — the flat bitmap is enough.
    expect(buildSaveProvenance({ source: { kind: "upload" }, edits: [], width: 4, height: 4, layers: [layers[0]] })).not.toHaveProperty("layers");
    expect(buildSaveProvenance({ source: { kind: "upload" }, edits: [], width: 4, height: 4 })).not.toHaveProperty("layers");
  });
});

describe("color grade", () => {
  it("treats an all-zero adjustment as the identity", () => {
    expect(isIdentityAdjust(IDENTITY_COLOR_ADJUST)).toBe(true);
    expect(isIdentityAdjust(null)).toBe(true);
    expect(isIdentityAdjust({ brightness: 0.1 })).toBe(false);
    expect(isIdentityAdjust({ contrast: 0, saturation: 0, temperature: 0.01 })).toBe(false);
  });

  it("leaves a pixel unchanged at the identity", () => {
    expect(gradePixel([100, 150, 200], IDENTITY_COLOR_ADJUST)).toEqual([100, 150, 200]);
  });

  it("brightness pushes toward white / black and clamps to [0,255]", () => {
    expect(gradePixel([100, 100, 100], { brightness: 1 })).toEqual([255, 255, 255]);
    expect(gradePixel([100, 100, 100], { brightness: -1 })).toEqual([0, 0, 0]);
  });

  it("contrast keeps mid-gray fixed and spreads extremes", () => {
    // 128 is the pivot — unchanged by any contrast.
    expect(gradePixel([128, 128, 128], { contrast: 0.5 })).toEqual([128, 128, 128]);
    // A darker pixel gets darker as contrast increases.
    expect(gradePixel([100, 100, 100], { contrast: 0.5 })[0]).toBeLessThan(100);
  });

  it("saturation of -1 fully desaturates to a single luma value", () => {
    const [r, g, b] = gradePixel([200, 50, 50], { saturation: -1 });
    expect(r).toBe(g);
    expect(g).toBe(b);
  });

  it("temperature warms (R up, B down) and cools (R down, B up)", () => {
    const warm = gradePixel([120, 120, 120], { temperature: 1 });
    expect(warm[0]).toBeGreaterThan(120);
    expect(warm[2]).toBeLessThan(120);
    const cool = gradePixel([120, 120, 120], { temperature: -1 });
    expect(cool[0]).toBeLessThan(120);
    expect(cool[2]).toBeGreaterThan(120);
  });

  it("applyColorAdjustments edits RGB in place, leaves alpha untouched, and no-ops at identity", () => {
    const data = new Uint8ClampedArray([100, 100, 100, 42]);
    applyColorAdjustments(data, { brightness: 1 });
    expect([data[0], data[1], data[2]]).toEqual([255, 255, 255]);
    expect(data[3]).toBe(42); // alpha preserved

    const untouched = new Uint8ClampedArray([10, 20, 30, 40]);
    applyColorAdjustments(untouched, IDENTITY_COLOR_ADJUST);
    expect([...untouched]).toEqual([10, 20, 30, 40]);
  });
});

describe("AI prompt edit", () => {
  it("filters models to those tagged edit_image / image_edit", () => {
    const models = [
      { id: "z_image_turbo", capabilities: ["text_to_image"] },
      { id: "qwen_image_edit_2511", capabilities: ["text_to_image", "edit_image"] },
      { id: "sdxl", capabilities: ["image_edit"] },
      { id: "no_caps" },
    ];
    expect(editCapableModels(models).map((m) => m.id)).toEqual(["qwen_image_edit_2511", "sdxl"]);
    expect(editCapableModels([])).toEqual([]);
    expect(editCapableModels(undefined)).toEqual([]);
  });

  it("builds the edit_image job body the /api/v1/image/jobs endpoint expects", () => {
    const body = buildEditJobBody({
      project: { id: "project_1", name: "My Project" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      model: "qwen_image_edit_2511",
      prompt: "make it night",
      seed: "42",
      width: 768,
      height: 1024,
    });
    expect(body).toEqual({
      projectId: "project_1",
      projectName: "My Project",
      requestedGpu: "auto",
      mode: "edit_image",
      sourceAssetId: "asset_scratch",
      model: "qwen_image_edit_2511",
      prompt: "make it night",
      negativePrompt: "",
      width: 768,
      height: 1024,
      fitMode: "crop",
      seed: 42,
      count: 1,
      advanced: {},
    });
  });

  it("threads a non-default fitMode (outpaint canvas-extend) into the body", () => {
    const body = buildEditJobBody({
      project: { id: "p", name: "P" },
      requestedGpu: "auto",
      sourceAssetId: "asset_scratch",
      model: "sdxl",
      prompt: "extend the scene",
      seed: "",
      width: 1820,
      height: 1024,
      fitMode: "outpaint",
    });
    expect(body.fitMode).toBe("outpaint");
    expect(body.width).toBe(1820);
  });

  it("computes output dims for the canvas-extend control (match / extend / crop)", () => {
    // Match canvas → working size unchanged (already 16-aligned), fit mode irrelevant.
    expect(editOutputDims(1024, 1024, "match", "outpaint")).toEqual({ width: 1024, height: 1024 });
    // 16:9 outpaint on a square → extend width, keep height at native (add side border).
    // 1820 (1024·16/9) is snapped up to the nearest multiple of 16 → 1824.
    expect(editOutputDims(1024, 1024, "16:9", "outpaint")).toEqual({ width: 1824, height: 1024 });
    // 16:9 pad behaves the same geometry as outpaint (extend, then bars vs generate).
    expect(editOutputDims(1024, 1024, "16:9", "pad")).toEqual({ width: 1824, height: 1024 });
    // 16:9 crop on a square → shrink to the aspect inside the image (trim height); 576 = 36·16.
    expect(editOutputDims(1024, 1024, "16:9", "crop")).toEqual({ width: 1024, height: 576 });
    // Portrait target on a square extends height.
    expect(editOutputDims(1024, 1024, "9:16", "outpaint")).toEqual({ width: 1024, height: 1824 });
    // Unknown aspect / zero dims fall back to the working size — snapped to a multiple of 16
    // (600 → 608), so the engine's size guard accepts an arbitrary imported/cropped source.
    expect(editOutputDims(800, 600, "bogus", "pad")).toEqual({ width: 800, height: 608 });
    // A cropped source at arbitrary dims (the z-image failure: 832×1165) snaps to 832×1168.
    expect(editOutputDims(832, 1165, "match", "crop")).toEqual({ width: 832, height: 1168 });
    expect(editOutputAspectRatio("1:1")).toBe(1);
    expect(editOutputAspectRatio("match")).toBeNull();
  });

  it("treats an empty/blank seed as null (random)", () => {
    const base = {
      project: { id: "p", name: "P" },
      requestedGpu: "auto",
      sourceAssetId: "a",
      model: "m",
      prompt: "x",
      width: 10,
      height: 10,
    };
    expect(buildEditJobBody({ ...base, seed: "" }).seed).toBeNull();
    expect(buildEditJobBody({ ...base, seed: null }).seed).toBeNull();
    expect(buildEditJobBody({ ...base, seed: 7 }).seed).toBe(7);
  });

  it("includes maskAssetId only when an inpaint mask is supplied", () => {
    const base = {
      project: { id: "p", name: "P" },
      requestedGpu: "auto",
      sourceAssetId: "a",
      model: "sdxl",
      prompt: "x",
      width: 10,
      height: 10,
    };
    expect("maskAssetId" in buildEditJobBody(base)).toBe(false);
    expect("maskAssetId" in buildEditJobBody({ ...base, maskAssetId: undefined })).toBe(false);
    expect(buildEditJobBody({ ...base, maskAssetId: "asset_mask" }).maskAssetId).toBe("asset_mask");
  });

  it("includes referenceAssetIds only when a non-empty reference list is supplied (sc-6107)", () => {
    const base = {
      project: { id: "p", name: "P" },
      requestedGpu: "auto",
      sourceAssetId: "work_scratch",
      model: "flux2_dev",
      prompt: "x",
      width: 10,
      height: 10,
    };
    expect("referenceAssetIds" in buildEditJobBody(base)).toBe(false);
    expect("referenceAssetIds" in buildEditJobBody({ ...base, referenceAssetIds: [] })).toBe(false);
    expect(
      buildEditJobBody({ ...base, referenceAssetIds: ["work_scratch", "ref_a"] }).referenceAssetIds,
    ).toEqual(["work_scratch", "ref_a"]);
  });

  it("includes loras only when a non-empty list is supplied (sc-10254)", () => {
    const base = {
      project: { id: "p", name: "P" },
      requestedGpu: "auto",
      sourceAssetId: "a",
      model: "flux2_dev",
      prompt: "x",
      width: 10,
      height: 10,
    };
    // Omitted entirely by default and for an empty list (worker sees no loras key).
    expect("loras" in buildEditJobBody(base)).toBe(false);
    expect("loras" in buildEditJobBody({ ...base, loras: [] })).toBe(false);
    // Passed through top-level (sibling of advanced), verbatim, when present.
    const loras = [{ id: "l1", name: "Film Grain", weight: 0.8 }];
    const body = buildEditJobBody({ ...base, loras });
    expect(body.loras).toEqual(loras);
    expect(body.advanced).toEqual({});
  });

  it("auto-applies the managed image-edit LoRA, deduped, with its role round-tripped (epic 10871, sc-11069)", () => {
    const base = {
      project: { id: "p", name: "P" },
      requestedGpu: "auto",
      sourceAssetId: "a",
      model: "krea_2_raw",
      prompt: "x",
      width: 10,
      height: 10,
    };
    const editLora = {
      id: "krea2_identity_edit",
      name: "Krea 2 Identity Edit",
      family: "krea_2",
      conditioningRole: "image_edit",
      defaultWeight: 1,
    };
    // Null editLora → nothing appended (edit models that need no such LoRA).
    expect("loras" in buildEditJobBody(base)).toBe(false);

    // With no manual picks, the managed LoRA is auto-applied — its `conditioningRole` MUST survive
    // (serializeLora) or the worker's edit lane rejects the run (R5).
    const auto = buildEditJobBody({ ...base, editLora });
    expect(auto.loras).toHaveLength(1);
    expect(auto.loras[0].id).toBe("krea2_identity_edit");
    expect(auto.loras[0].conditioningRole).toBe("image_edit");

    // Appended alongside manual picks, not replacing them.
    const withManual = buildEditJobBody({
      ...base,
      loras: [{ id: "l1", name: "Film Grain", weight: 0.8 }],
      editLora,
    });
    expect(withManual.loras.map((l) => l.id)).toEqual(["l1", "krea2_identity_edit"]);

    // Deduped by id: a selection that already carries the managed LoRA isn't doubled.
    const alreadyPresent = buildEditJobBody({
      ...base,
      loras: [{ id: "krea2_identity_edit", name: "Krea 2 Identity Edit", weight: 1, conditioningRole: "image_edit" }],
      editLora,
    });
    expect(alreadyPresent.loras.filter((l) => l.id === "krea2_identity_edit")).toHaveLength(1);

    // Identity strength (sc-11798): a finite editLoraWeight overrides the manifest default on the
    // auto-applied entry; absent/non-finite falls back to the LoRA's defaultWeight (1.0 here).
    expect(buildEditJobBody({ ...base, editLora }).loras[0].weight).toBe(1);
    expect(buildEditJobBody({ ...base, editLora, editLoraWeight: 1.35 }).loras[0].weight).toBe(1.35);
    expect(buildEditJobBody({ ...base, editLora, editLoraWeight: null }).loras[0].weight).toBe(1);
  });

  it("sends advanced.guidanceScale only for a finite override (sc-10275)", () => {
    const base = {
      project: { id: "p", name: "P" },
      requestedGpu: "auto",
      sourceAssetId: "a",
      model: "flux2_dev",
      prompt: "x",
      width: 10,
      height: 10,
    };
    // Empty / null / non-numeric → omitted, so the model's per-family default stands.
    expect(buildEditJobBody(base).advanced).toEqual({});
    expect(buildEditJobBody({ ...base, guidanceScale: "" }).advanced).toEqual({});
    expect(buildEditJobBody({ ...base, guidanceScale: null }).advanced).toEqual({});
    // A finite value (number or numeric string) rides advanced.guidanceScale.
    expect(buildEditJobBody({ ...base, guidanceScale: 3.5 }).advanced).toEqual({ guidanceScale: 3.5 });
    expect(buildEditJobBody({ ...base, guidanceScale: "4" }).advanced).toEqual({ guidanceScale: 4 });
  });
});

describe("reference conditioning (sc-6107)", () => {
  it("leads the multi-reference list with the working scratch image, then de-dupes + caps", () => {
    // Working image first (the worker prefers referenceAssetIds over sourceAssetId, so it must ride
    // in the list), then the user's picks.
    expect(editReferenceIds("work", ["a", "b"])).toEqual(["work", "a", "b"]);
    // De-dupe (a user re-picking the working image, or the same ref twice) preserving first order.
    expect(editReferenceIds("work", ["a", "work", "a", "b"])).toEqual(["work", "a", "b"]);
    // Capped at MAX_EDIT_REFERENCES total (the worker's MAX_EDIT_REFERENCES).
    expect(editReferenceIds("work", ["a", "b", "c", "d", "e"])).toEqual(
      ["work", "a", "b", "c", "d", "e"].slice(0, MAX_EDIT_REFERENCES),
    );
    expect(editReferenceIds("work", ["a", "b", "c", "d", "e"]).length).toBe(MAX_EDIT_REFERENCES);
  });

  it("trims blanks and tolerates a missing source / empty refs", () => {
    expect(editReferenceIds("  work  ", [" a ", "", "  "])).toEqual(["work", "a"]);
    expect(editReferenceIds("", ["a", "b"])).toEqual(["a", "b"]);
    expect(editReferenceIds("", [])).toEqual([]);
    expect(editReferenceIds("work", null)).toEqual(["work"]);
  });

  it("keeps successful reference imports and counts every rejected or invalid result", async () => {
    const files = [new File(["a"], "a.png"), new File(["b"], "b.png"), new File(["c"], "c.png")];
    const importAsset = vi
      .fn()
      .mockResolvedValueOnce({ id: "asset-a" })
      .mockRejectedValueOnce(new Error("bad image"))
      .mockResolvedValueOnce(null);

    await expect(importEditorReferenceFiles(files, importAsset)).resolves.toEqual({
      assets: [{ id: "asset-a" }],
      failureCount: 2,
    });
    expect(importAsset).toHaveBeenCalledTimes(3);
    expect(importAsset).toHaveBeenNthCalledWith(1, files[0], { throwOnError: true });
    expect(importAsset).toHaveBeenNthCalledWith(2, files[1], { throwOnError: true });
    expect(importAsset).toHaveBeenNthCalledWith(3, files[2], { throwOnError: true });
  });
});

describe("inpaint mask", () => {
  it("requires the SAM3 utility model to be installed, not merely present in the catalog", () => {
    const missing = { id: SAM3_SEGMENT_MODEL_ID, type: "utility", installState: "missing" };
    expect(sam3SegmentModel([missing])).toBe(missing);
    expect(sam3SegmentInstalled([missing])).toBe(false);
    expect(sam3SegmentInstalled([{ ...missing, installState: "incomplete" }])).toBe(false);
    expect(sam3SegmentInstalled([{ ...missing, installState: "installed" }])).toBe(true);
    expect(sam3SegmentInstalled([])).toBe(false);
  });

  it("flags only models tagged image_inpaint as mask-capable", () => {
    expect(modelIsInpaintCapable({ capabilities: ["edit_image", "image_inpaint"] })).toBe(true);
    expect(modelIsInpaintCapable({ capabilities: ["edit_image"] })).toBe(false);
    expect(modelIsInpaintCapable(null)).toBe(false);
    expect(modelIsInpaintCapable({})).toBe(false);
  });

  it("treats a mask as having content only with a non-erase stroke", () => {
    expect(maskHasContent([])).toBe(false);
    expect(maskHasContent(null)).toBe(false);
    // A single tap paints a dot — that counts as a mask region.
    expect(maskHasContent([{ points: [10, 10], size: 40, erase: false }])).toBe(true);
    // Erase-only strokes don't make a mask.
    expect(maskHasContent([{ points: [0, 0, 5, 5], size: 40, erase: true }])).toBe(false);
    expect(maskHasContent([{ points: [0, 0, 5, 5], size: 40, erase: false }])).toBe(true);
  });
});

// Undo/redo history reducer (sc-6106). Snapshots are opaque to the reducer, so the
// tests use plain marker objects in place of real working-image snapshots.
describe("undo/redo history (sc-6106)", () => {
  const A = { id: "A" };
  const B = { id: "B" };
  const C = { id: "C" };

  it("starts empty with nothing to undo or redo", () => {
    const h = emptyHistory();
    expect(h).toEqual({ past: [], future: [] });
    expect(canUndo(h)).toBe(false);
    expect(canRedo(h)).toBe(false);
  });

  it("a checkpoint records the pre-op snapshot and clears any redo branch", () => {
    let h = emptyHistory();
    h = historyCheckpoint(h, A);
    expect(h).toEqual({ past: [A], future: [] });
    expect(canUndo(h)).toBe(true);
    // A stale redo branch is dropped the moment a new op is committed.
    h = { past: [A], future: [C] };
    expect(historyCheckpoint(h, B)).toEqual({ past: [A, B], future: [] });
  });

  it("undo/redo on an exhausted stack is a no-op with a null restore target", () => {
    expect(historyUndo(emptyHistory(), B)).toEqual({ history: { past: [], future: [] }, restore: null });
    expect(historyRedo(emptyHistory(), B)).toEqual({ history: { past: [], future: [] }, restore: null });
  });

  it("walks a two-op session back and forth restoring each step", () => {
    // open (state A) → op1 (A→B) → op2 (B→C): each op checkpoints the pre-op state.
    let h = emptyHistory();
    h = historyCheckpoint(h, A); // committing op1, present is now B
    h = historyCheckpoint(h, B); // committing op2, present is now C
    expect(h).toEqual({ past: [A, B], future: [] });

    // undo from C → restores B, parks C on the redo branch.
    let step = historyUndo(h, C);
    expect(step.restore).toBe(B);
    expect(step.history).toEqual({ past: [A], future: [C] });
    h = step.history;

    // undo from B → restores A.
    step = historyUndo(h, B);
    expect(step.restore).toBe(A);
    expect(step.history).toEqual({ past: [], future: [B, C] });
    h = step.history;
    expect(canUndo(h)).toBe(false);
    expect(canRedo(h)).toBe(true);

    // redo from A → restores B, then C.
    step = historyRedo(h, A);
    expect(step.restore).toBe(B);
    expect(step.history).toEqual({ past: [A], future: [C] });
    step = historyRedo(step.history, B);
    expect(step.restore).toBe(C);
    expect(step.history).toEqual({ past: [A, B], future: [] });
    expect(canRedo(step.history)).toBe(false);
  });

  it("a new op after undo forks history, dropping the redo branch", () => {
    // ...A, B committed; undo back to B; then commit a different op D.
    let h = { past: [A], future: [C] }; // present is B, C is the undone branch
    const D = { id: "D" };
    h = historyCheckpoint(h, B);
    expect(h).toEqual({ past: [A, B], future: [] });
    // The redo target C is gone — redo now has nothing to restore.
    expect(historyRedo(h, D).restore).toBe(null);
  });

  it("bounds the undo depth, evicting the oldest snapshots", () => {
    let h = emptyHistory();
    for (let i = 0; i < HISTORY_LIMIT + 5; i += 1) h = historyCheckpoint(h, { id: i });
    expect(h.past).toHaveLength(HISTORY_LIMIT);
    // The five oldest (0..4) were evicted; the newest survive.
    expect(h.past[0]).toEqual({ id: 5 });
    expect(h.past[h.past.length - 1]).toEqual({ id: HISTORY_LIMIT + 4 });
  });

  it("honors a custom limit on checkpoint and undo", () => {
    let h = emptyHistory();
    h = historyCheckpoint(h, A, 2);
    h = historyCheckpoint(h, B, 2);
    h = historyCheckpoint(h, C, 2);
    expect(h.past).toEqual([B, C]);
  });

  it("does not mutate the input history", () => {
    const h = emptyHistory();
    const after = historyCheckpoint(h, A);
    expect(h).toEqual({ past: [], future: [] });
    expect(after).not.toBe(h);
  });
});

// Serialized undo/redo restore guard (sc-8852). A restore is async (it decodes
// changed layers via blobToImage before re-installing the working stack), so a
// rapid second Cmd-Z must not race the in-flight restore and corrupt the redo
// branch. These drive runGuardedRestore exactly as undo()/redo() wire it: a
// mutable `historyRef` + a "present" marker that the (deferred) restore updates,
// so a second call landing mid-restore would — without the guard — capture the
// stale present and push a duplicate onto `future`.
describe("serialized undo/redo restore (sc-8852)", () => {
  const A = { id: "A" };
  const B = { id: "B" };
  const C = { id: "C" };

  // Build a harness mirroring the component: undo()/redo() route through
  // runGuardedRestore with a shared guard ref, a synchronous historyRef, a live
  // "present" marker, and a controllable async restore whose promise resolution
  // is deferred until the test releases it.
  function makeHarness(initialHistory, initialPresent) {
    const guardRef = { current: false };
    const historyRef = { current: initialHistory };
    const present = { current: initialPresent };
    const restores = []; // { snapshot, resolve } for every restore that actually ran
    let pending = null; // the deferred controller for the in-flight restore

    const restore = (snapshot) =>
      new Promise((resolve) => {
        pending = {
          snapshot,
          resolve: () => {
            // Mirror restoreSnapshot's effect: the restored snapshot becomes the
            // new live "present" once the async work settles.
            present.current = snapshot;
            resolve();
          },
        };
        restores.push(pending);
      });

    const undo = () =>
      runGuardedRestore({
        guardRef,
        step: () => historyUndo(historyRef.current, present.current),
        commitHistory: (next) => {
          historyRef.current = next;
        },
        restore,
      });

    const redo = () =>
      runGuardedRestore({
        guardRef,
        step: () => historyRedo(historyRef.current, present.current),
        commitHistory: (next) => {
          historyRef.current = next;
        },
        restore,
      });

    return {
      guardRef,
      historyRef,
      present,
      restores,
      undo,
      redo,
      // Release the single in-flight restore (there is at most one under the guard).
      releasePending: async () => {
        const p = pending;
        pending = null;
        p.resolve();
        // Let the awaiting runGuardedRestore run its finally + return.
        await Promise.resolve();
        await Promise.resolve();
      },
    };
  }

  it("two rapid undos step back exactly once — the second is ignored mid-restore", async () => {
    // present is C, past=[A,B]; an undo→undo chain should land on B, not corrupt future.
    const h = makeHarness({ past: [A, B], future: [] }, C);

    const first = h.undo(); // starts restoring B, guard is now held
    const second = h.undo(); // lands mid-restore → ignored, no second step()

    // Exactly one restore was dispatched (the second call never ran step()).
    expect(h.restores).toHaveLength(1);
    expect(h.restores[0].snapshot).toBe(B);
    // History advanced exactly one step: C parked on future, B popped from past.
    expect(h.historyRef.current).toEqual({ past: [A], future: [C] });
    expect(await second).toBe(false); // ignored invocation reports "no step ran"

    await h.releasePending();
    expect(await first).toBe(true);
    // Guard released; no duplicate C pushed onto future.
    expect(h.guardRef.current).toBe(false);
    expect(h.historyRef.current).toEqual({ past: [A], future: [C] });
    expect(h.present.current).toBe(B);
  });

  it("undo then redo returns to the same present", async () => {
    const h = makeHarness({ past: [A, B], future: [] }, C);

    const undoDone = h.undo();
    await h.releasePending(); // restore B settles → present is B
    await undoDone;
    expect(h.present.current).toBe(B);
    expect(h.historyRef.current).toEqual({ past: [A], future: [C] });

    const redoDone = h.redo();
    await h.releasePending(); // restore C settles → present is C again
    await redoDone;
    expect(h.present.current).toBe(C);
    expect(h.historyRef.current).toEqual({ past: [A, B], future: [] });
  });

  it("clears the guard after a successful restore so the next undo runs", async () => {
    const h = makeHarness({ past: [A, B], future: [] }, C);

    const first = h.undo();
    await h.releasePending();
    await first;
    expect(h.guardRef.current).toBe(false);

    // A second, non-overlapping undo now proceeds (guard was released).
    const second = h.undo();
    expect(h.restores).toHaveLength(2);
    expect(h.restores[1].snapshot).toBe(A);
    await h.releasePending();
    await second;
    expect(h.present.current).toBe(A);
    expect(h.historyRef.current).toEqual({ past: [], future: [B, C] });
  });

  it("clears the guard even when a restore throws so undo is not wedged forever", async () => {
    const guardRef = { current: false };
    const historyRef = { current: { past: [A, B], future: [] } };
    let calls = 0;
    const failingRestore = async () => {
      calls += 1;
      if (calls === 1) throw new Error("decode failed");
    };
    const undo = () =>
      runGuardedRestore({
        guardRef,
        step: () => historyUndo(historyRef.current, C),
        commitHistory: (next) => {
          historyRef.current = next;
        },
        restore: failingRestore,
      });

    await expect(undo()).rejects.toThrow("decode failed");
    // finally released the guard despite the throw.
    expect(guardRef.current).toBe(false);
    // A subsequent undo works — history is not wedged.
    const ran = await undo();
    expect(ran).toBe(true);
    expect(calls).toBe(2);
    expect(guardRef.current).toBe(false);
  });

  it("normal single undo/redo is unchanged and reports it ran", async () => {
    const h = makeHarness({ past: [A], future: [] }, B);
    const done = h.undo();
    expect(h.restores).toHaveLength(1);
    expect(h.restores[0].snapshot).toBe(A);
    await h.releasePending();
    expect(await done).toBe(true);
    expect(h.historyRef.current).toEqual({ past: [], future: [B] });
    expect(h.present.current).toBe(A);
  });

  it("a no-op undo on an exhausted stack releases the guard and reports false", async () => {
    const h = makeHarness({ past: [], future: [] }, A);
    expect(await h.undo()).toBe(false);
    expect(h.restores).toHaveLength(0);
    expect(h.guardRef.current).toBe(false);
    // Redo likewise no-ops cleanly and leaves the guard free.
    expect(await h.redo()).toBe(false);
    expect(h.guardRef.current).toBe(false);
  });
});

// Smart-select (sc-3751): box-prompt segment job body + the pure rect/mask helpers.
describe("smart-select (sc-3751)", () => {
  it("builds an image_segment generic-jobs body with the box prompt", () => {
    const body = buildSegmentJobBody({
      project: { id: "proj_1", name: "Demo" },
      requestedGpu: "auto",
      sourceAssetId: "asset_src",
      box: [10, 20, 110, 220],
      displayName: "cat.png",
    });
    expect(body.type).toBe("image_segment");
    expect(body.projectId).toBe("proj_1");
    expect(body.projectName).toBe("Demo");
    expect(body.requestedGpu).toBe("auto");
    expect(body.payload).toEqual({
      projectId: "proj_1",
      sourceAssetId: "asset_src",
      box: [10, 20, 110, 220],
      displayName: "cat.png",
    });
  });

  it("converts a rect to an ordered, rounded [x1,y1,x2,y2] box", () => {
    expect(rectToSegmentBox({ x: 10.4, y: 20.6, width: 100.2, height: 199.9 })).toEqual([10, 21, 111, 221]);
    // Negative width/height (dragged up-left) is ordered to a positive box.
    expect(rectToSegmentBox({ x: 110, y: 220, width: -100, height: -200 })).toEqual([10, 20, 110, 220]);
  });

  it("tints a white-on-black mask to translucent-pink-on-transparent in place", () => {
    // 2 px: one white (foreground), one black (background).
    const data = new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]);
    const out = tintMaskRgbaInPlace(data);
    expect(out).toBe(data); // mutated in place
    // foreground → the preview pink
    expect([data[0], data[1], data[2], data[3]]).toEqual(MASK_PREVIEW_RGBA);
    // background → fully transparent (rgb untouched, alpha 0)
    expect(data[7]).toBe(0);
  });
});
