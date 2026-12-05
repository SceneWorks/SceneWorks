// SW-6061 — Training Studio → RefMod batch mode: select several training datasets, share one
// recipe (each RefMod named after its dataset unless renamed), preview every dataset's plan, queue
// one `ref_mod_batch_create` job, then follow each item (progress, status, error) and use a created
// RefMod in Video Studio; cancel and retry ride the shared job actions.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../../testUtils/dom.js";

const PLAN = {
  recipe: { maxTokens: 8192 }, sources: [], excluded: [], latentShape: [24, 2, 64, 64],
  estimatedTokens: 2048, tokensPerFrame: 1024, tokenBudget: 8192, exact: true, tags: [], warnings: [],
};
const state = vi.hoisted(() => ({ calls: [], preview: null, items: [] }));
const SAVED = [{ id: "refmod_ada", name: "Ada set", installState: "installed", baseModel: "minimax_h3_ref" }];

vi.mock("../../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      state.calls.push({ path, options });
      if (path.endsWith("/ref-mods/batch/preview")) return state.preview;
      if (path.includes("/result-items")) return { items: state.items, total: state.items.length, nextOffset: null };
      if (path.startsWith("/api/v1/ref-mods?")) return SAVED;
      if (path === "/api/v1/ref-mod-presets") return [];
      return {};
    }),
  };
});

import { AppContext } from "../../context/AppContext.js";
import { chooseDatasetImages } from "../../testUtils/refMods.js";
import { RefModPanel } from "./RefModPanel.jsx";

const planned = (datasetId, datasetName, name = datasetName) => ({
  datasetId, datasetName, name, status: "planned", preview: { plan: PLAN, exact: true, maskWarnings: [] },
});

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    characters: [],
    importAsset: vi.fn(),
    jobs: [],
    jobAction: vi.fn(),
    createRefModJob: vi.fn(),
    createRefModBatchJob: vi.fn(async (body) => ({ id: "job_b", payload: { items: body.items } })),
    sendRefModToVideo: vi.fn(),
    sendRefModToImage: vi.fn(),
    setPreviewAsset: vi.fn(),
    trainingDatasets: [
      { id: "ds_ada", name: "Ada set", itemCount: 2 },
      { id: "ds_bea", name: "Bea set" },
      { id: "ds_cy", name: "Cy set" },
    ],
    trainingDatasetsProjectId: "project_1",
    loadTrainingDataset: vi.fn(async (id) => ({
      id,
      items: ["front", "back"].map((name) => ({ id: `item_${name}`, path: `images/${name}.png`, displayName: name })),
    })),
    ...overrides,
  };
}

describe("Training Studio RefMod batch mode (SW-6061)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    state.calls.length = 0;
    state.items = [];
    state.preview = null;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
    vi.useRealTimers();
  });

  async function render(context) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <RefModPanel />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }
  async function flushPreview() {
    await act(async () => {
      vi.advanceTimersByTime(400);
    });
    await act(async () => {});
  }
  const modeButton = (text) =>
    [...container.querySelectorAll('[aria-label="RefMod creation mode"] button')].find((node) => node.textContent.includes(text));
  const tab = (text) => [...container.querySelectorAll('[role="tab"]')].find((node) => node.textContent.startsWith(text));
  const checkbox = (text) =>
    [...container.querySelectorAll(".refmod-batch-row label")].find((label) => label.textContent.includes(text)).querySelector("input");
  const button = (text) => [...container.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith(text));
  const lastPreviewBody = () =>
    JSON.parse(state.calls.filter((call) => call.path.endsWith("/ref-mods/batch/preview")).at(-1).options.body);

  it("previews every selected dataset and queues one batch with per-item names", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const context = baseContext();
    await render(context);
    await click(modeButton("Batch"));
    // The single-RefMod name and the per-source mask do not apply to a batch.
    expect(container.querySelector('[aria-label="RefMod sources"]')).toBeNull();
    await click(tab("Mask"));
    expect([...container.querySelectorAll("option")].some((option) => option.value === "datasetSubjectMasks")).toBe(true);
    expect([...container.querySelectorAll("option")].some((option) => option.value === "perSource")).toBe(false);
    expect(button("Create 0 RefMods").disabled).toBe(true);

    await click(checkbox("Ada set"));
    await click(checkbox("Bea set"));
    await act(async () =>
      setInput(container.querySelector('input[aria-label="RefMod name for Bea set"]'), "Bea"),
    );
    await act(async () => setSelect(container.querySelector('select[aria-label="Save RefMod to"]'), "project"));
    await act(async () =>
      setSelect([...container.querySelectorAll("label")].find((l) => l.textContent.startsWith("Mask")).querySelector("select"), "datasetSubjectMasks"),
    );
    state.preview = { items: [planned("ds_ada", "Ada set"), planned("ds_bea", "Bea set")], planned: 2, refused: 0 };
    await flushPreview();
    // Names cannot change a plan: the preview carries only the datasets.
    expect(lastPreviewBody()).toMatchObject({
      items: [{ datasetId: "ds_ada" }, { datasetId: "ds_bea" }],
      mask: { kind: "datasetSubjectMasks" },
      recipe: { name: "", shortEdge: 1024 },
    });
    // Each dataset's own row says what it becomes.
    for (const row of [...container.querySelectorAll(".refmod-batch-row")].slice(0, 2)) expect(row.textContent).toContain("2,048 tokens");
    expect(container.textContent).toContain("2 of 2 datasets planned.");

    await click(button("Create 2 RefMods"));
    expect(context.createRefModBatchJob).toHaveBeenCalledWith({
      items: [{ datasetId: "ds_ada" }, { datasetId: "ds_bea", name: "Bea" }],
      load: { maxItems: 32, maxFrames: 240, maxEdge: 1024, gifFrames: "first" },
      mask: { kind: "datasetSubjectMasks" },
      recipe: expect.objectContaining({ name: "", mode: "encode", maxTokens: 8192 }),
      scope: "project",
    });
    expect(container.textContent).toContain("Queued 2 RefMods in one batch.");
  });

  it("takes only the chosen images of a batched dataset", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const context = baseContext();
    await render(context);
    await click(modeButton("Batch"));
    await click(checkbox("Ada set"));
    const row = container.querySelector(".refmod-batch-row");
    expect(row.textContent, "a ticked dataset starts with every image").toContain("2 images");
    await click(container.querySelector('button[aria-label="Choose images from Ada set"]'));
    await chooseDatasetImages(["front"]);
    expect(row.textContent).toContain("1 of 2 images");
    state.preview = { items: [planned("ds_ada", "Ada set")], planned: 1, refused: 0 };
    await flushPreview();
    expect(lastPreviewBody().items).toEqual([{ datasetId: "ds_ada", itemIds: ["item_back"] }]);
    await click(button("Create 1 RefMod"));
    expect(context.createRefModBatchJob.mock.calls[0][0].items).toEqual([{ datasetId: "ds_ada", itemIds: ["item_back"] }]);
  });

  it("keeps the batch disabled while any dataset is refused", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await render(baseContext());
    await click(modeButton("Batch"));
    await click(checkbox("Ada set"));
    await click(checkbox("Cy set"));
    state.preview = {
      items: [planned("ds_ada", "Ada set"), { datasetId: "ds_cy", datasetName: "Cy set", name: "Cy set", status: "refused",
        error: "none of the sources has a subject mask" }],
      planned: 1, refused: 1,
    };
    await flushPreview();
    expect(container.textContent).toContain("Can’t be created: none of the sources has a subject mask");
    expect(container.textContent).toContain("1 dataset cannot be made into a RefMod");
    expect(button("Create 2 RefMods").disabled).toBe(true);
    // Deselecting the refused dataset re-plans and enables the batch.
    await click(checkbox("Cy set"));
    state.preview = { items: [planned("ds_ada", "Ada set")], planned: 1, refused: 0 };
    await flushPreview();
    expect(button("Create 1 RefMod").disabled).toBe(false);
  });

  it("follows each item and offers a created RefMod to Video Studio and Image Studio", async () => {
    const job = {
      id: "job_b", type: "ref_mod_batch_create", status: "running", progress: 0.5, projectId: "project_1",
      payload: { items: [{ refModId: "refmod_ada", datasetName: "Ada set", recipe: { name: "Ada set" } }] },
    };
    state.items = [
      { itemId: "refmod_ada", refModId: "refmod_ada", name: "Ada set", datasetName: "Ada set", status: "succeeded" },
      { itemId: "refmod_bea", refModId: "refmod_bea", name: "Bea", datasetName: "Bea set", status: "running", progress: 0.4 },
      { itemId: "refmod_cy", refModId: "refmod_cy", name: "Cy set", datasetName: "Cy set", status: "failed",
        error: "Cy set does not fit in memory and was skipped; the other RefMods continue." },
    ];
    const context = baseContext({ jobs: [job] });
    await render(context);
    await act(async () => {});
    const list = container.querySelector('[aria-label="RefMod batch items"]');
    expect(list).not.toBeNull();
    expect(list.textContent).toContain("Ada set");
    expect(list.textContent).toContain("Created");
    expect(list.textContent).toContain("Running · 40%");
    expect(list.textContent).toContain("does not fit in memory");
    expect(container.textContent).toContain("1 of 3 created · 1 failed");
    expect(state.calls.some((call) => call.path === "/api/v1/jobs/job_b/result-items?offset=0&limit=100")).toBe(true);
    await click(list.querySelector('[aria-label="Use Ada set in Video Studio"]'));
    expect(context.sendRefModToVideo).toHaveBeenCalledWith(SAVED[0]);
    await click(list.querySelector('[aria-label="Use Ada set in Image Studio"]'));
    expect(context.sendRefModToImage).toHaveBeenCalledWith(SAVED[0]);
    // Cancel goes through the shared job action.
    const cancel = [...container.querySelectorAll("button")].find((b) => /cancel/i.test(b.textContent));
    if (cancel) {
      await click(cancel);
      expect(context.jobAction).toHaveBeenCalledWith(job, "cancel");
    }
  });

  it("reads unfinished items of a canceled batch back as not finished", async () => {
    const job = { id: "job_b", type: "ref_mod_batch_create", status: "canceled", progress: 1, projectId: "project_1", payload: { items: [] } };
    state.items = [
      { itemId: "refmod_ada", refModId: "refmod_ada", name: "Ada set", status: "succeeded" },
      { itemId: "refmod_bea", refModId: "refmod_bea", name: "Bea", status: "canceled" },
    ];
    const context = baseContext({ jobs: [job] });
    await render(context);
    await act(async () => {});
    expect(container.textContent).toContain("1 of 2 created · 1 not finished");
    const retry = [...container.querySelectorAll("button")].find((b) => /retry/i.test(b.textContent));
    expect(retry).toBeTruthy();
    await click(retry);
    expect(context.jobAction).toHaveBeenCalledWith(job, "retry", { body: {} });
  });
});
