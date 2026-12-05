import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FullscreenPreview } from "./assetPanels.jsx";
import { ImageEditor } from "../screens/ImageEditor.jsx";
import { SimpleShell } from "../simple/SimpleShell.jsx";
import { AppContext } from "../context/AppContext.js";
import { click, mountRoot, setInput, unmountRoot } from "../testUtils/dom.js";
import { datasetOwnedAssets } from "../training/datasetHelpers.js";

vi.mock("react-konva", () => ({
  Stage: () => null,
  Layer: () => null,
  Group: () => null,
  Image: () => null,
  Line: () => null,
  Rect: () => null,
  Transformer: () => null,
}));

const projectId = "project-1";
const detectorVersion = "detector-v1";
const createPath = `/api/v1/projects/${projectId}/ai-analysis/jobs`;
const submissionCancelPath = (requestId) => `/api/v1/projects/${projectId}/ai-analysis/submissions/${requestId}/cancel`;
const artifact = (name, jobId = "analysis-1") => `${createPath}/${jobId}/diagnostics/${name}`;
const diagnosticsFor = (jobId) => Object.fromEntries(
  ["base", "residual", "spectrum"].map((name) => [name, artifact(name, jobId)]),
);
const baseDiagnostics = diagnosticsFor("analysis-1");

const original = { id: "original", projectId, type: "image", displayName: "Original plate", file: { path: "plate.jpg" }, status: {} };
const upscaled = {
  id: "upscaled", projectId, type: "image", displayName: "Upscaled plate", file: { path: "plate-2x.png" },
  extra: { upscaledFromAssetId: original.id }, lineage: { sourceAssetId: original.id }, status: {},
};
const pair = { ...upscaled, variants: { original, upscaled } };
const savedEdit = {
  id: "saved-edit", projectId, type: "image", displayName: "Saved plate edit", file: { path: "plate-edited.png" },
  extra: { editor: "image_editor" }, lineage: { sourceAssetId: original.id }, status: {},
};

const json = (payload, status = 200) => ({
  ok: status >= 200 && status < 300, status, json: async () => payload,
});

const resultJob = (score, interpretation, diagnostics = baseDiagnostics, id = "analysis-1") => ({
  id,
  status: "completed",
  result: { score, interpretation, detectorVersion, diagnostics },
});

const button = (label, inside = document.body) =>
  [...inside.querySelectorAll("button")].find((node) => node.textContent.trim() === label);
const dialog = () => document.querySelector(".image-ai-analysis-modal");

async function analyze(inside) {
  const trigger = button("Analyze for AI", inside);
  trigger.focus();
  await click(trigger);
  return trigger;
}

describe("Analyze for AI", () => {
  let root;
  let container;
  let calls;
  let endpoint;
  let objectUrl;
  let revokeUrl;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ root, container } = mountRoot());
    vi.useFakeTimers();
    calls = [];
    endpoint = vi.fn(async (path) => {
      if (path === createPath) return json({ id: "analysis-1", status: "queued" }, 201);
      if (path === "/api/v1/jobs/analysis-1") return json(resultJob(28, "inconclusive"));
      if (path.endsWith("/cancel")) return json({ status: "canceled" });
      if (path.startsWith(artifact(""))) {
        return { ok: true, status: 200, blob: async () => new Blob([path], { type: "image/png" }) };
      }
      if (path.includes("/files/")) {
        return { ok: true, status: 200, blob: async () => new Blob([path], { type: "image/jpeg" }) };
      }
      return json({});
    });
    vi.stubGlobal("fetch", vi.fn((url, options) => {
      const { pathname: path, searchParams } = new URL(url);
      calls.push({ path, searchParams, ...options });
      return endpoint(path, options);
    }));
    let serial = 0;
    objectUrl = vi.fn(() => `blob:diagnostic-${++serial}`);
    revokeUrl = vi.fn();
    vi.stubGlobal("URL", class extends URL {
      static createObjectURL = objectUrl;
      static revokeObjectURL = revokeUrl;
    });
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  function render(element, context = {}) {
    return act(async () => root.render(
      <AppContext.Provider value={{
        token: "remote-token", activeProject: { id: projectId }, assets: [], imageModels: [],
        ...context,
      }}>
        {element}
      </AppContext.Provider>,
    ));
  }

  const submissions = () => calls.filter(({ path }) => path === createPath);
  const finishPoll = () => act(async () => vi.advanceTimersByTimeAsync(1000));

  it("returns focus to the preview when analysis was opened from its context menu", async () => {
    await render(<FullscreenPreview asset={pair} onClose={vi.fn()} />);
    const preview = document.querySelector(".preview-modal");
    const stage = preview.querySelector(".preview-modal-stage");
    await act(async () => stage.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true })));
    const menuButton = button("Analyze for AI", preview.querySelector('[role="menu"]'));
    menuButton.focus();
    await click(menuButton);
    expect(document.activeElement).toBe(dialog());
    await click(button("Cancel analysis", dialog()));
    expect(dialog()).toBeNull();
    expect(document.activeElement).toBe(preview);
  });

  it("analyzes the exact fullscreen variant and passes that variant to Image Editor", async () => {
    const onEditImage = vi.fn();
    await render(<FullscreenPreview asset={pair} onEditImage={onEditImage} onClose={vi.fn()} />);
    const trigger = await analyze(document.querySelector(".preview-modal"));
    expect(submissions()[0].body.get("assetId")).toBe(upscaled.id);
    expect(submissions()[0].body.has("file")).toBe(false);
    expect(submissions()[0].headers.get("X-SceneWorks-Token")).toBe("remote-token");
    expect(dialog().textContent).toContain("Analyzing image");
    await finishPoll();
    expect(submissions()).toHaveLength(1);
    expect(dialog().textContent).toContain("Inconclusive");
    expect(dialog().textContent).toContain("28 / 100");
    expect(dialog().textContent).toContain(detectorVersion);
    expect(button("Error Level Analysis", dialog())).toBeUndefined();
    expect(button("Regional evidence", dialog())).toBeUndefined();

    await act(async () => dialog().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })));
    expect(document.activeElement).toBe(trigger);
    expect(document.querySelector(".preview-modal")).not.toBeNull();
    await click(button("Original", document.querySelector(".preview-modal")));
    await click(button("Edit", document.querySelector(".preview-modal")));
    expect(onEditImage).toHaveBeenCalledWith(original);
    await analyze(document.querySelector(".preview-modal"));
    expect(submissions()[1].body.get("assetId")).toBe(original.id);
  });

  const [savedImage] = datasetOwnedAssets({
    id: "ds-example", items: [{ id: "item-1", path: "images/03 (1).jpg" }],
  }, projectId);
  const draftUpload = {
    id: "dataset_upload_123", projectId, datasetOnly: true, type: "image",
    displayName: "draft.png", file: { path: "training/uploads/draft.png" },
  };

  it.each([
    ["saved image", savedImage],
    ["draft upload", draftUpload],
  ])("analyzes the exact Dataset %s displayed in fullscreen", async (_label, asset) => {
    await render(<FullscreenPreview asset={asset} onClose={vi.fn()} />, {
      activeProject: { id: "different-project" },
    });
    await analyze(document.querySelector(".preview-modal"));
    expect(submissions()).toHaveLength(1);
    expect([...submissions()[0].body.entries()]).toEqual([
      ["datasetPath", asset.file.path],
    ]);
    await finishPoll();
    expect(dialog().textContent).toContain("Inconclusive");
  });

  it("keeps Simple Library variants through catalog refresh and notices independent regional evidence", async () => {
    endpoint.mockImplementation(async (path) => {
      if (path === createPath) return json({ id: "analysis-1" }, 201);
      if (path === "/api/v1/jobs/analysis-1") {
        return json(resultJob(6, "low", {
          ...baseDiagnostics, ela: artifact("ela"), region: artifact("region"),
        }));
      }
      if (path.startsWith(artifact(""))) {
        return { ok: true, status: 200, blob: async () => new Blob([path], { type: "image/png" }) };
      }
      return json({});
    });
    await render(<SimpleShell requestedScreen="assets" />, { assets: [original, upscaled], assetsReady: true });
    await click(container.querySelector('.su-asset[title="Upscaled plate"]'));
    await click(button("Original", container.querySelector(".su-preview")));
    await render(<SimpleShell requestedScreen="assets" />, {
      assets: [{ ...original }, { ...upscaled }], assetsReady: true,
    });
    await analyze(container.querySelector(".su-preview"));
    expect(submissions()[0].body.get("assetId")).toBe(original.id);
    expect(container.querySelector(".su-preview-stage img").src).toContain("plate.jpg");
    await finishPoll();
    expect(dialog().textContent).toContain("Low evidence");
    expect(dialog().textContent).toContain("6 / 100");
    expect(button("Error Level Analysis", dialog())).toBeDefined();
    await click(button("Regional evidence", dialog()));
    const aligned = dialog().querySelector(".image-ai-diagnostic-image");
    expect(aligned.querySelectorAll("img")).toHaveLength(2);
    expect(aligned.querySelector("img").alt).toBe("");
    expect(aligned.querySelector(".image-ai-diagnostic-overlay").alt).toBe("Regional detector evidence over the analyzed image");
    expect(calls.find(({ path }) => path === artifact("region")).headers.get("X-SceneWorks-Token")).toBe("remote-token");
    await click(button("High-pass residual", dialog()));
    expect(dialog().querySelector(".image-ai-diagnostic-overlay").alt).toBe("High-pass residual over the analyzed image");
    await click(button("FFT spectrum", dialog()));
    expect(dialog().querySelectorAll(".image-ai-diagnostic-image img")).toHaveLength(1);
    expect(revokeUrl).toHaveBeenCalled();
  });

  it("opens a search result on the original while keeping its live upscaled counterpart and navigation", async () => {
    const other = { ...original, id: "other", displayName: "Original plate proof", createdAt: "2026-10-03" };
    await render(<SimpleShell requestedScreen="assets" />, {
      assets: [{ ...original, createdAt: "2026-10-01" }, upscaled, other], assetsReady: true,
    });
    await act(async () => setInput(container.querySelector('[aria-label="Search assets"]'), "Original plate"));
    expect(container.querySelector('.su-asset[title="Upscaled plate"]')).toBeNull();
    await click(container.querySelector('.su-asset[title="Original plate"]'));

    const preview = container.querySelector(".su-preview");
    expect(preview.querySelector(".su-preview-position").textContent.trim()).toMatch(/\/ 2$/);
    expect(button("Original", preview).getAttribute("aria-pressed")).toBe("true");
    expect(preview.querySelector(".su-preview-stage img").src).toContain("plate.jpg");
    await analyze(preview);
    expect(submissions()[0].body.get("assetId")).toBe(original.id);
    await click(button("Cancel analysis", dialog()));
    await click(button("Upscaled", preview));
    await analyze(preview);
    expect(submissions()[1].body.get("assetId")).toBe(upscaled.id);
    await click(button("Cancel analysis", dialog()));

    const navigation = [...preview.querySelectorAll(".su-preview-nav")].find((control) => !control.disabled);
    await click(navigation);
    expect(preview.querySelector(".su-preview-head strong").textContent).toBe(other.displayName);
  });

  it("submits the original uploaded JPEG even when the Image Editor builds a smaller PNG proxy", async () => {
    const jpegBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe1, 0x00, 0x06, 0x45, 0x78, 0x69, 0x66, 0xff, 0xd9]);
    const jpeg = new File([jpegBytes], "camera.jpg", { type: "image/jpeg" });
    const proxy = new Blob(["editor proxy"], { type: "image/png" });
    let decode = 0;
    vi.stubGlobal("Image", class {
      constructor() {
        this.naturalWidth = ++decode === 1 ? 8000 : 4096;
        this.naturalHeight = 600;
      }
      set src(value) {
        if (value) Promise.resolve().then(() => this.onload?.());
      }
    });
    const drawImage = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage });
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((callback) => callback(proxy));
    await render(<ImageEditor />);
    const drop = new Event("drop", { bubbles: true });
    Object.defineProperty(drop, "dataTransfer", { value: { files: [jpeg] } });
    await act(async () => container.querySelector(".ie-canvas").dispatchEvent(drop));
    await act(async () => vi.advanceTimersByTimeAsync(20));
    expect(drawImage).toHaveBeenCalled();
    expect(objectUrl).toHaveBeenLastCalledWith(proxy);
    await analyze(container.querySelector(".ie-topbar"));
    const body = submissions()[0].body;
    expect(body.has("assetId")).toBe(false);
    expect(body.get("file")).toBe(jpeg);
  });

  it("analyzes a Library image opened in the editor by asset ID", async () => {
    vi.stubGlobal("Image", class {
      naturalWidth = 600;
      naturalHeight = 600;
      set src(value) {
        if (value) Promise.resolve().then(() => this.onload?.());
      }
    });
    await render(<ImageEditor />, {
      assets: [original, upscaled],
      editorLaunch: { id: "launch-1", assetId: original.id },
      clearEditorLaunch: vi.fn(),
    });
    await act(async () => vi.advanceTimersByTimeAsync(20));
    expect(container.querySelector(".ie-doc-name").textContent).toBe(original.displayName);
    await analyze(container.querySelector(".ie-topbar"));
    expect(submissions()[0].body.get("assetId")).toBe(original.id);
    expect(submissions()[0].body.has("file")).toBe(false);
  });

  it.each(["Advanced Library", "Simple Library", "Image Editor"])(
    "compares the saved edit with its linked original in %s",
    async (entryPoint) => {
      const fallback = endpoint.getMockImplementation();
      endpoint.mockImplementation(async (path, options) => {
        if (path === createPath && options.body.get("assetId") === original.id) {
          return json({ id: "analysis-original", status: "queued" }, 201);
        }
        if (path === "/api/v1/jobs/analysis-original") {
          return json(resultJob(91, "inconclusive", diagnosticsFor("analysis-original"), "analysis-original"));
        }
        return fallback(path, options);
      });
      const assets = [savedEdit];
      if (entryPoint === "Image Editor") {
        vi.stubGlobal("Image", class {
          naturalWidth = 600;
          naturalHeight = 600;
          set src(value) {
            if (value) Promise.resolve().then(() => this.onload?.());
          }
        });
        await render(<ImageEditor />, {
          assets, editorLaunch: { id: "launch-saved", assetId: savedEdit.id }, clearEditorLaunch: vi.fn(),
        });
        await act(async () => vi.advanceTimersByTimeAsync(20));
      } else if (entryPoint === "Simple Library") {
        await render(<SimpleShell requestedScreen="assets" />, { assets, assetsReady: true });
        await click(container.querySelector('.su-asset[title="Saved plate edit"]'));
      } else {
        await render(<FullscreenPreview asset={savedEdit} onClose={vi.fn()} />);
      }
      await analyze(document.body);
      expect(submissions().map(({ body }) => [...body.entries()])).toEqual([
        [["assetId", savedEdit.id]], [["assetId", original.id]],
      ]);
      await finishPoll();
      expect(dialog().querySelector('[aria-label="Saved edit"]').textContent).toContain("28 / 100");
      expect(dialog().querySelector('[aria-label="Linked original"]').textContent).toContain("91 / 100");
      expect(dialog().textContent).toContain("Saved edit diagnostics");
    },
  );

  it("retains the edit score when the original fails and retries only the original", async () => {
    const fallback = endpoint.getMockImplementation();
    let originalMissing = true;
    endpoint.mockImplementation(async (path, options) => {
      if (path === createPath && options.body.get("assetId") === original.id) {
        return originalMissing
          ? json({ detail: "Original image file not found" }, 404)
          : json({ id: "analysis-original", status: "queued" }, 201);
      }
      if (path === "/api/v1/jobs/analysis-original") {
        return json(resultJob(18, "low", diagnosticsFor("analysis-original"), "analysis-original"));
      }
      return fallback(path, options);
    });
    await render(<FullscreenPreview asset={savedEdit} onClose={vi.fn()} />);
    await analyze(document.body);
    await finishPoll();
    const originalPanel = dialog().querySelector('[aria-label="Linked original"]');
    expect(originalPanel.querySelector('[role="alert"]').textContent).toContain("Analysis failed");
    expect(dialog().querySelector('[aria-label="Saved edit"]').textContent).toContain("28 / 100");

    originalMissing = false;
    await click(button("Try again", originalPanel));
    await finishPoll();
    expect(originalPanel.textContent).toContain("18 / 100");
    expect(submissions().map(({ body }) => body.get("assetId"))).toEqual([savedEdit.id, original.id, original.id]);
  });

  it("cancels both jobs when the comparison closes before either finishes", async () => {
    const fallback = endpoint.getMockImplementation();
    endpoint.mockImplementation(async (path, options) => {
      if (path === createPath && options.body.get("assetId") === original.id) {
        return json({ id: "analysis-original", status: "queued" }, 201);
      }
      return fallback(path, options);
    });
    await render(<FullscreenPreview asset={savedEdit} onClose={vi.fn()} />);
    await analyze(document.body);
    await click(button("Cancel analysis", dialog()));
    expect(dialog()).toBeNull();
    expect(calls.filter(({ path }) => path.endsWith("/cancel")).map(({ path }) => path)).toEqual([
      "/api/v1/jobs/analysis-1/cancel", "/api/v1/jobs/analysis-original/cancel",
    ]);
  });

  it("shows job failures without an evidence score and lets the current image retry", async () => {
    let fails = true;
    endpoint.mockImplementation(async (path) => {
      if (path === createPath) return json({ id: "analysis-1" }, 201);
      if (path === "/api/v1/jobs/analysis-1") {
        return json(fails ? { status: "failed", error: "Unsupported image encoding." } : resultJob(84, "strong"));
      }
      return { ok: true, status: 200, blob: async () => new Blob() };
    });
    await render(<FullscreenPreview asset={pair} onClose={vi.fn()} />);
    await analyze(document.querySelector(".preview-modal"));
    await finishPoll();
    expect(dialog().querySelector('[role="alert"]').textContent).toContain("Unsupported image encoding.");
    expect(dialog().textContent).not.toContain("AI evidence score");
    expect(dialog().textContent).not.toContain("Inconclusive");
    fails = false;
    await click(button("Try again", dialog()));
    await finishPoll();
    expect(dialog().textContent).toContain("Strong evidence");
    expect(submissions().map(({ body }) => body.get("assetId"))).toEqual([upscaled.id, upscaled.id]);
  });

  it("cancels a late enqueue when the selected image changes", async () => {
    let finishEnqueue;
    endpoint.mockImplementation(async (path) => {
      if (path.endsWith("/cancel")) return json({ status: "canceled" });
      return new Promise((resolve) => { finishEnqueue = resolve; });
    });
    await render(<FullscreenPreview asset={pair} onClose={vi.fn()} />);
    await analyze(document.querySelector(".preview-modal"));
    expect(dialog()).not.toBeNull();
    await render(<FullscreenPreview asset={original} onClose={vi.fn()} />);
    expect(dialog()).toBeNull();
    const submission = submissions()[0];
    const requestId = submission.searchParams.get("requestId");
    expect(requestId).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(submission.signal.aborted).toBe(true);
    expect(calls.find(({ path }) => path === submissionCancelPath(requestId)).signal.aborted).toBe(false);
    await act(async () => finishEnqueue(json({ id: "analysis-1" }, 201)));
    expect(calls.find(({ path }) => path === "/api/v1/jobs/analysis-1/cancel").method).toBe("POST");
    expect(calls.some(({ path }) => path === "/api/v1/jobs/analysis-1")).toBe(false);
    expect(dialog()).toBeNull();
  });

  it.each(["submission", "poll"])("bounds a stalled %s and sends the matching cancellation", async (stalled) => {
    endpoint.mockImplementation(async (path) => {
      if (path.endsWith("/cancel")) return json({ status: "canceled" });
      if (path === createPath && stalled === "poll") {
        // Spending most of the budget on the POST must leave only the remainder for polling.
        return new Promise((resolve) => window.setTimeout(() => resolve(json({ id: "analysis-1" }, 201)), 250000));
      }
      return new Promise(() => {});
    });
    await render(<FullscreenPreview asset={pair} onClose={vi.fn()} />);
    await analyze(document.querySelector(".preview-modal"));
    expect(dialog().textContent).toContain("Analyzing image");
    await act(async () => vi.advanceTimersByTimeAsync(300000));

    const submission = submissions()[0];
    const poll = calls.find(({ path }) => path === "/api/v1/jobs/analysis-1");
    expect(submission.signal.aborted).toBe(true);
    const cancelPath = stalled === "poll"
      ? "/api/v1/jobs/analysis-1/cancel"
      : submissionCancelPath(submission.searchParams.get("requestId"));
    expect(poll?.signal.aborted).toBe(stalled === "poll" ? true : undefined);
    const cancellation = calls.find(({ path }) => path === cancelPath);
    expect(cancellation.method).toBe("POST");
    expect(cancellation.signal.aborted).toBe(false);
    expect(dialog().querySelector('[role="alert"]').textContent).toContain("Image analysis timed out.");
    expect(button("Try again", dialog())).toBeDefined();
  });

  it("keeps the current result when a previous selection answers late", async () => {
    let finishOldPoll;
    let nextJob = 0;
    const currentDiagnostics = Object.fromEntries(
      Object.entries(baseDiagnostics).map(([name, path]) => [name, path.replace("analysis-1", "analysis-2")]),
    );
    endpoint.mockImplementation(async (path) => {
      if (path === createPath) return json({ id: `analysis-${++nextJob}` }, 201);
      if (path === "/api/v1/jobs/analysis-1") {
        return new Promise((resolve) => { finishOldPoll = resolve; });
      }
      if (path === "/api/v1/jobs/analysis-2") {
        return json({ ...resultJob(11, "low", currentDiagnostics), id: "analysis-2" });
      }
      return { ok: true, status: 200, blob: async () => new Blob() };
    });
    await render(<FullscreenPreview asset={pair} onClose={vi.fn()} />);
    await analyze(document.querySelector(".preview-modal"));
    await finishPoll();
    await render(<FullscreenPreview asset={original} onClose={vi.fn()} />);
    await analyze(document.querySelector(".preview-modal"));
    await finishPoll();
    expect(dialog().textContent).toContain("11 / 100");
    await act(async () => finishOldPoll(json(resultJob(89, "strong"))));
    expect(dialog().textContent).toContain("11 / 100");
    expect(dialog().textContent).not.toContain("89 / 100");
  });
});
