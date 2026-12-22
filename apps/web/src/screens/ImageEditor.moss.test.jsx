import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import JSON5 from "json5";

vi.mock("react-konva", async () => {
  const React = await import("react");
  const passthrough = (name) => ({ children }) => React.createElement("div", { "data-konva": name }, children);
  return { Stage: passthrough("stage"), Layer: passthrough("layer"), Image: () => null, Rect: () => null };
});

import { waitForLazyScreenImports } from "../components/LazyScreen.jsx";
import { AppContext } from "../context/AppContext.js";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";
import { mossEditorDefaults, resolveMossEditSampling } from "../mossEditSampling.js";
import { mossEditDefaults } from "../mossImage.js";
import { ImageEditorBoxesPanel } from "./imageEditor/ImageEditorToolPanel.jsx";
import { useBoxesToolPanel } from "./imageEditor/useImageEditorPanels.js";
import { ImageEditor } from "./ImageEditor.jsx";

const manifest = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../config/manifests/builtin.models.jsonc");
const catalog = JSON5.parse(readFileSync(manifest, "utf8")).models.find(({ id }) => id === "moss_image_sft");
const purposes = [...new Set(catalog.conditionalComponents.flatMap(({ requiredFor }) => requiredFor))];
// The catalog projection's PAG and NAG declarations for both MOSS models.
const guidance = {
  pag: { numBlocks: 42, blockDomain: "layers", defaultLayers: [20], defaultStart: 0, defaultStop: 1, maxScale: 15, recommendedScale: 2.5 },
  nag: { cfgOffGuidance: 1, defaultGuidance: 3 },
};
const install = (installed) => Object.fromEntries(purposes.map((id) => [id, { installState: installed(id) ? "installed" : "missing" }]));
const model = (extra = {}) => ({
  ...catalog, ...guidance, installState: "installed", usable: true, capabilities: ["text_to_image", "edit_image"],
  conditionalPurposes: install(() => true), ...extra,
});
const changeField = (node, value) => act(async () => (node.tagName === "SELECT" ? setSelect : setInput)(node, value));
const ASSET = { id: "asset-1", type: "image", displayName: "Plate", projectId: "p", file: { path: "assets/images/plate.png" } };

describe("Image Editor MOSS edit controls", () => {
  let root, container, sent, context, originalImage;
  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ root, container } = mountRoot());
    sent = [];
    originalImage = global.Image;
    global.Image = class {
      naturalWidth = 1024;
      naturalHeight = 1024;
      set src(_value) { queueMicrotask(() => this.onload?.()); }
    };
    global.URL.createObjectURL = vi.fn(() => "blob:editor");
    global.URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(new Proxy({}, { get: (target, key) => target[key] ?? (() => {}) }));
    HTMLCanvasElement.prototype.toBlob = function toBlob(done) { done(new Blob(["png"], { type: "image/png" })); };
    vi.spyOn(global, "fetch").mockImplementation(async (url, options) => {
      const json = (value) => ({ ok: true, status: 200, headers: new Headers({ "content-type": "application/json" }), json: async () => value, text: async () => JSON.stringify(value) });
      if (options?.method === "POST" && String(url).includes("/image/jobs")) {
        sent.push(JSON.parse(options.body));
        return json({ id: `job-${sent.length}`, status: "queued" });
      }
      if (String(url).includes("/workflows/inspect")) return json({ status: "no_workflow", workflow: null, resolution: null });
      return { ok: true, status: 200, blob: async () => new Blob(["png"], { type: "image/png" }) };
    });
  });
  afterEach(async () => {
    await unmountRoot(root, container);
    global.Image = originalImage;
    delete HTMLCanvasElement.prototype.toBlob;
    vi.restoreAllMocks();
  });

  async function open(entry, extra = {}) {
    context = {
      activeProject: { id: "p", name: "Project" }, assets: [ASSET], characters: [], setPreviewAsset: vi.fn(), token: "t",
      requestedGpu: "auto", jobs: [], importAsset: vi.fn(async () => ({ id: "scratch" })), purgeAsset: vi.fn(async () => {}),
      registerLeaveGuard: vi.fn(() => () => {}), trackEditorScratchOp: vi.fn(), releaseEditorScratchOp: vi.fn(),
      registerEditorScratchClaim: vi.fn(() => () => {}), models: [entry], imageModels: [entry],
      editorLaunch: { id: "launch", assetId: ASSET.id }, clearEditorLaunch: vi.fn(),
      confirmWorkflowEmbeddingBeforeGeneration: vi.fn(async () => true), ...extra,
    };
    await act(async () => root.render(<AppContext.Provider value={context}><ImageEditor /></AppContext.Provider>));
    for (let tick = 0; tick < 40 && !container.querySelector(".ie-recipe-note"); tick += 1) await act(async () => {});
    await click([...container.querySelectorAll(".ie-acc-head")].find((node) => node.textContent.trim() === "AI Edit"));
    await act(async () => { await waitForLazyScreenImports(); });
    await changeField(container.querySelector(".ie-insp-body textarea.ie-textarea"), "make it blue");
  }
  const control = (label) => {
    const found = [...container.querySelectorAll("label")].find((node) => {
      const own = node.cloneNode(true);
      for (const inner of own.querySelectorAll("select, .field-hint, button")) inner.remove();
      return own.textContent.trim() === label;
    });
    return found?.querySelector("input, select, textarea") ?? container.querySelector(`[aria-label="${label}"]`);
  };
  const set = (label, value) => { const node = control(label); expect(node, label).toBeTruthy(); return changeField(node, value); };
  const button = (name) => [...container.querySelectorAll("button")].find((node) => node.textContent.trim() === name);
  async function generate() {
    await click(button("Generate edit"));
    for (let tick = 0; tick < 20 && !sent.length; tick += 1) await act(async () => {});
    return sent.at(-1)?.advanced;
  }

  it("sends an untouched edit without any of the new controls", async () => {
    await open(model());
    const advanced = await generate();
    expect(Object.keys(advanced).sort()).toEqual(["guidanceScale", "mossImage", "mossImageAdvanced", "mossImageEdit", "schedulerShift", "steps"]);
    expect(advanced.mossImage).toEqual({ acceleration: "off", max_sequence_length: 4096, training_shift: 1, uncond_skip_layers: [] });
    expect(advanced).toMatchObject({ steps: 30, guidanceScale: 4, schedulerShift: 5 });
  });

  it.each([
    ["built-in MOSS", {}],
    ["an imported fine-tune", { id: "serenity", policyModel: "moss_image_sft" }],
  ])("sends every sampling and guidance control for %s", async (_name, extra) => {
    await open(model(extra));
    await set("Sampler", "er_sde");
    await set("Scheduler", "beta");
    await set("Unconditional skip layers", "[22]");
    await set("Unconditional skip start", "0.1");
    await set("Unconditional skip stop", "0.6");
    await click(control("Skip-layer guidance"));
    await set("SLG layers", "[20,21]");
    await set("SLG scale", "1.5");
    await set("SLG start", "0.2");
    await set("SLG stop", "0.8");
    await set("PAG scale", "2.5");
    await set("PAG blocks", "20, 21");
    expect(await generate()).toMatchObject({
      sampler: "er_sde", scheduler: "beta", pag: { scale: 2.5, layers: [20, 21] },
      mossImage: { uncond_skip_layers: [22], uncond_skip_start: 0.1, uncond_skip_stop: 0.6, slg: { layers: [20, 21], scale: 1.5, start: 0.2, stop: 0.8 } },
    });
  });

  it("runs each acceleration with its own steps, CFG, shift and precision", async () => {
    await open(model());
    const acceleration = () => control("Acceleration");
    expect([...acceleration().options].map(({ value }) => value)).toEqual(["off", "turbo8_bf16", "dmd2_bf16", "turbo4_bf16"]);
    await set("Acceleration", "dmd2_bf16");
    expect([control("Sampler").value, control("Scheduler").value, control("Steps").value, control("Guidance").value]).toEqual(["lcm", "default", "8", ""]);
    await set("Acceleration", "turbo4_bf16");
    expect(control("Steps").value).toBe("4");
    await set("Acceleration precision", "turbo4_fp32");
    await set("Steps", "6");
    await set("Guidance", "2");
    await set("Schedule shift", "3");
    expect(await generate()).toMatchObject({ steps: 6, guidanceScale: 2, schedulerShift: 3, mossImage: { acceleration: "turbo4_fp32" } });
  });

  it("brings the ordinary edit back when acceleration is switched off", async () => {
    await open(model());
    await set("Acceleration", "dmd2_bf16");
    await set("Guidance", "2");
    await set("Acceleration", "off");
    expect([control("Sampler").value, control("Scheduler").value, control("Steps").value, control("Guidance").value]).toEqual(["euler", "moss_training_grid", "30", "4"]);
  });

  it("sends NAG with CFG off and leaves the ordinary negative prompt out", async () => {
    await open(model());
    await set("Negative prompt", "grain");
    await click(control("Normalized Attention Guidance (NAG)"));
    await set("NAG negative prompt", "fog");
    expect(container.textContent).toContain("NAG requires CFG off");
    expect(button("Generate edit").disabled).toBe(true);
    await set("Guidance", "1");
    expect(control("Negative prompt")).toBeNull();
    expect((await generate()).nag).toEqual({ negativePrompt: "fog", phi: 4, tau: 2.5, alpha: 0.25 });
    expect(sent.at(-1).negativePrompt).toBe("");
  });

  it("offers a missing acceleration package and waits for it", async () => {
    const downloadConditionalComponents = vi.fn(async () => ({ jobs: [{ id: "download", status: "queued" }] }));
    await open(model({ conditionalPurposes: install((id) => id === "moss_image_edit") }), { downloadConditionalComponents });
    expect(button("Generate edit").disabled).toBe(false);
    await set("Acceleration", "turbo8_bf16");
    expect(button("Generate edit").disabled).toBe(true);
    await click(button("Download acceleration components"));
    expect(downloadConditionalComponents).toHaveBeenCalledWith("moss_image_sft", "moss_turbo8_bf16");
    expect(container.textContent).toContain("8-step package: missing. queued");
  });

  it.each([
    ["answer", (request) => request.resolve({ jobs: [{ id: "old", status: "queued" }] })],
    ["failure", (request) => request.reject(new Error("old package failed"))],
  ])("ignores a late download %s for a package that is no longer selected", async (_name, settle) => {
    const requests = [];
    const downloadConditionalComponents = vi.fn(() => new Promise((resolve, reject) => { requests.push({ resolve, reject }); }));
    await open(model({ conditionalPurposes: install((id) => id === "moss_image_edit") }), { downloadConditionalComponents });
    await set("Acceleration", "turbo8_bf16");
    await click(button("Download acceleration components"));
    expect(button("Download acceleration components").disabled).toBe(true);
    await set("Acceleration", "dmd2_bf16");
    await act(async () => settle(requests[0]));
    expect(container.textContent).toContain("DMD2 package: missing. Install");
    expect(container.textContent).not.toContain("old package failed");
    expect(button("Download acceleration components").disabled).toBe(false);
    await click(button("Download acceleration components"));
    expect(downloadConditionalComponents).toHaveBeenLastCalledWith("moss_image_sft", "moss_dmd2_bf16");
  });

  it("offers the same controls in the Boxes panel, which appear once a box is drawn", async () => {
    const setMossEditSettings = vi.fn(), downloadConditionalComponents = vi.fn(async () => ({ jobs: [] })), entry = model({ conditionalPurposes: install((id) => id === "moss_image_edit") });
    const box = { id: "box", color: "#ff0000", desc: "a hat" };
    const settings = { ...mossEditorDefaults(), acceleration: "turbo8_bf16" };
    const scope = {
      mossEdit: true, mossEditReady: false, mossEditError: "", mossImageEdit: mossEditDefaults(), mossEditSettings: settings, setMossEditSettings,
      mossSampling: resolveMossEditSampling(entry, settings), mossBackend: "candle", downloadConditionalComponents,
      boxes: [box], boxColor: box.color, selectedBoxGaps: [], refAssetIds: [], imageAssets: [], jobs: [], maxEditReferences: 4,
      editModel: entry.id, editModels: [entry], selectedEditModel: entry, editPrompt: "",
    };
    function Boxes() { return <ImageEditorBoxesPanel {...useBoxesToolPanel(scope)} />; }
    await act(async () => root.render(<AppContext.Provider value={{ assets: [] }}><Boxes /></AppContext.Provider>));
    await act(async () => { await waitForLazyScreenImports(); });
    for (const label of ["Sampler", "Scheduler", "Steps", "Guidance", "Unconditional skip layers", "PAG scale", "Normalized Attention Guidance (NAG)"]) {
      expect(control(label), label).toBeTruthy();
    }
    await click(button("Download acceleration components"));
    expect(downloadConditionalComponents).toHaveBeenCalledWith(entry.id, "moss_turbo8_bf16");
    await set("Sampler", "er_sde");
    expect(setMossEditSettings.mock.calls.at(-1)[0](settings).sampler).toBe("er_sde");
  });
});
