import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FullscreenPreview } from "./assetPanels.jsx";
import { ImageEditor } from "../screens/ImageEditor.jsx";
import { SimpleShell } from "../simple/SimpleShell.jsx";
import { AppContext } from "../context/AppContext.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";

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
const artifact = (name) => `${createPath}/analysis-1/diagnostics/${name}`;
const baseDiagnostics = {
  base: artifact("base"),
  residual: artifact("residual"),
  spectrum: artifact("spectrum"),
};

const original = { id: "original", projectId, type: "image", displayName: "Original plate", file: { path: "plate.jpg" }, status: {} };
const upscaled = {
  id: "upscaled", projectId, type: "image", displayName: "Upscaled plate", file: { path: "plate-2x.png" },
  extra: { upscaledFromAssetId: original.id }, status: {},
};
const pair = { ...upscaled, variants: { original, upscaled } };

const json = (payload, status = 200) => ({
  ok: status >= 200 && status < 300, status, json: async () => payload,
});

const resultJob = (score, interpretation, diagnostics = baseDiagnostics) => ({
  id: "analysis-1",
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
  await act(async () => vi.dynamicImportSettled());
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
      const path = new URL(url).pathname;
      calls.push({ path, ...options });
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

  it("analyzes the exact fullscreen variant and passes that variant to Image Editor", async () => {
    const onEditImage = vi.fn();
    await render(<FullscreenPreview asset={pair} onEditImage={onEditImage} onClose={vi.fn()} />);
    const trigger = await analyze(document.querySelector(".preview-modal"));
    expect(submissions()[0].body.get("assetId")).toBe(upscaled.id);
    expect(submissions()[0].body.has("file")).toBe(false);
    expect(submissions()[0].headers.get("X-SceneWorks-Token")).toBe("remote-token");
    expect(dialog().textContent).toContain("Analyzing image");
    await finishPoll();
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
    await act(async () => finishEnqueue(json({ id: "analysis-1" }, 201)));
    expect(calls.find(({ path }) => path === "/api/v1/jobs/analysis-1/cancel").method).toBe("POST");
    expect(calls.some(({ path }) => path === "/api/v1/jobs/analysis-1")).toBe(false);
    expect(dialog()).toBeNull();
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
