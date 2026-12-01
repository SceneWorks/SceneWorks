// SW-6056 — Training Studio → RefMod: ordered image selection, the editable identity-preset recipe,
// the geometry-only token preview, queueing a `ref_mod_create` job, the job's cancel/retry through
// the shared job actions, and the separate saved-RefMod catalog with "Use in Video Studio".

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, unmountRoot } from "../../testUtils/dom.js";

const PREVIEW = {
  sourceCount: 2, frameWidth: 1024, frameHeight: 1024, latentWidth: 64, latentHeight: 64,
  tokensPerFrame: 1024, frames: 2, fittedFrames: 2, expectedTokens: 2048, maxTokens: 8192,
  budgetApplied: false, singleFrameOverBudget: false,
};
const SAVED = [
  { id: "refmod_ada", name: "Ada", conceptType: "identity", kind: "video", tokenCount: 8192,
    installState: "installed", baseModel: "minimax_h3_ref", description: "portraits" },
  { id: "refmod_gone", name: "Gone", conceptType: "style", kind: "image", tokenCount: 256,
    installState: "missing", baseModel: "minimax_h3_ref" },
];

const apiCalls = vi.hoisted(() => []);
vi.mock("../../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      apiCalls.push({ path, options });
      if (path.endsWith("/ref-mods/preview")) return PREVIEW;
      if (path === "/api/v1/ref-mods") return SAVED;
      return {};
    }),
  };
});

import { AppContext } from "../../context/AppContext.js";
import { RefModPanel } from "./RefModPanel.jsx";

const image = (id) => ({
  id, type: "image", projectId: "project_1", displayName: id, status: "active",
  file: { path: `${id}.png`, mimeType: "image/png" },
});

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [image("img_a"), image("img_b")],
    characters: [],
    importAsset: vi.fn(),
    jobs: [],
    jobAction: vi.fn(),
    createRefModJob: vi.fn(async () => ({ id: "job_1", payload: { refModId: "refmod_new" } })),
    sendRefModToVideo: vi.fn(),
    setPreviewAsset: vi.fn(),
    ...overrides,
  };
}

describe("Training Studio RefMod panel (SW-6056)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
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

  const button = (text) => [...container.querySelectorAll("button")].find((b) => b.textContent.trim() === text);
  const labelled = (text) =>
    [...container.querySelectorAll("label")].find((label) => label.textContent.trim().startsWith(text))?.querySelector("input, select");
  const status = () => container.querySelector('[aria-label="Expected token count"]');

  async function pickImages(ids) {
    const field = [...container.querySelectorAll(".asset-picker-field")][0];
    await click(field.querySelector('button[aria-haspopup="dialog"]'));
    for (const id of ids) {
      const card = [...document.querySelectorAll(".asset-picker-card")].find((node) => node.textContent.includes(id));
      await click(card);
    }
    await click([...document.querySelectorAll(".asset-picker-footer button")].find((b) => b.textContent.trim() === "Use Selection"));
  }
  async function flushPreview() {
    await act(async () => {
      vi.advanceTimersByTime(400);
    });
    await act(async () => {});
  }

  it("queues the ordered images with the identity-preset recipe and shows the token preview", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const context = baseContext();
    await render(context);
    expect(status().textContent).toContain("Select images");
    expect(button("Create RefMod").disabled).toBe(true);

    await pickImages(["img_a", "img_b"]);
    await flushPreview();
    expect(status().textContent).toContain("2,048 tokens");
    const preview = apiCalls.find((call) => call.path.endsWith("/ref-mods/preview"));
    expect(JSON.parse(preview.options.body)).toEqual({
      sourceAssetIds: ["img_a", "img_b"],
      recipe: { shortEdge: 1024, maxTokens: 8192 },
    });

    // A name is required; reorder so img_b leads.
    expect(button("Create RefMod").disabled).toBe(true);
    await act(async () => setInput(labelled("Name"), "Ada"));
    await act(async () => setInput(labelled("Tags"), "face, studio"));
    await click(container.querySelector('button[aria-label="Move img_b earlier"]'));
    await click(button("Create RefMod"));
    expect(context.createRefModJob).toHaveBeenCalledWith({
      sourceAssetIds: ["img_b", "img_a"],
      recipe: {
        mode: "encode", name: "Ada", description: "", conceptType: "identity",
        tags: ["face", "studio"], shortEdge: 1024, maxTokens: 8192,
      },
    });
    expect(container.textContent).toContain("refmod_new");
  });

  it("refuses an out-of-range recipe before asking the server and surfaces a server refusal", async () => {
    const context = baseContext({
      createRefModJob: vi.fn(async () => {
        throw new Error("Asset img_a is not a still image; a RefMod is built from project images");
      }),
    });
    await render(context);
    await pickImages(["img_a"]);
    await act(async () => setInput(labelled("Name"), "Ada"));
    await act(async () => setInput(labelled("Short edge"), "1000"));
    expect(container.textContent).toContain("Short edge must be a multiple of 64");
    expect(button("Create RefMod").disabled).toBe(true);

    await click(button("Reset to identity preset"));
    expect(labelled("Short edge").value).toBe("1024");
    expect(labelled("Name").value).toBe("Ada");
    await click(button("Create RefMod"));
    expect(container.textContent).toContain("not a still image");
  });

  it("lists saved RefMods in their own catalog with Use in Video Studio and Delete", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    const context = baseContext();
    await render(context);
    const catalog = container.querySelector('[aria-label="Saved RefMods"]');
    expect(catalog.textContent).toContain("Ada");
    expect(catalog.textContent).toContain("8,192 tokens");
    expect(catalog.textContent).toContain("The saved file is missing.");

    const items = [...catalog.querySelectorAll(".refmod-catalog-item")];
    const use = (item) => [...item.querySelectorAll("button")].find((b) => b.textContent === "Use in Video Studio");
    expect(use(items[1]).disabled).toBe(true);
    await click(use(items[0]));
    expect(context.sendRefModToVideo).toHaveBeenCalledWith(SAVED[0]);

    await click([...items[0].querySelectorAll("button")].find((b) => b.textContent === "Delete"));
    expect(confirm).toHaveBeenCalled();
    const removal = apiCalls.find((call) => call.options.method === "DELETE");
    expect(removal.path).toBe("/api/v1/ref-mods/refmod_ada");
    confirm.mockRestore();
  });

  it("shows RefMod jobs with cancel for an active run and retry for a failed one", async () => {
    const running = {
      id: "job_run", type: "ref_mod_create", status: "running", projectId: "project_1",
      progress: 0.4, payload: { recipe: { name: "Ada" } }, result: {},
    };
    const failed = {
      id: "job_fail", type: "ref_mod_create", status: "failed", projectId: "project_1",
      progress: 1, attempts: 1, error: "RefMod support is not available in this build yet",
      payload: { recipe: { name: "Bo" } }, result: {},
    };
    const other = { id: "job_lora", type: "lora_train", status: "running", projectId: "project_1", payload: {} };
    const saved = {
      id: "job_ok", type: "ref_mod_create", status: "completed", projectId: "project_1", progress: 1,
      payload: { recipe: { name: "Saved" } }, result: { refModRegistered: true, refModId: "refmod_ok" },
    };
    const unregistered = {
      id: "job_unreg", type: "ref_mod_create", status: "completed", projectId: "project_1", progress: 1,
      payload: { recipe: { name: "Cy" } },
      result: { refModRegistered: false, refModRegistrationError: "RefMod artifact /x is missing" },
    };
    const context = baseContext({ jobs: [running, failed, other, saved, unregistered] });
    await render(context);
    const jobs = container.querySelector('[aria-label="RefMod jobs"]');
    expect(jobs.textContent).toContain("Create RefMod — Ada");
    expect(jobs.textContent).toContain("Create RefMod — Bo");
    expect(jobs.textContent).not.toContain("job_lora");
    // A registered completion lives in the catalog, not the job list; an unregistered one is shown.
    expect(jobs.textContent).not.toContain("Create RefMod — Saved");
    expect(jobs.textContent).toContain("Create RefMod — Cy");
    expect(jobs.querySelector('[role="alert"]').textContent).toContain("RefMod artifact /x is missing");

    await click([...jobs.querySelectorAll("button")].find((b) => b.textContent === "Cancel"));
    expect(context.jobAction).toHaveBeenCalledWith(running, "cancel");
    await click([...jobs.querySelectorAll("button")].find((b) => b.textContent === "Retry"));
    expect(context.jobAction).toHaveBeenCalledWith(failed, "retry", { body: {} });
  });
});
