import { afterEach, describe, expect, it, vi } from "vitest";
import { API_BASE_URL } from "./api.js";
import { refModsApi } from "./api/refModsResources.js";
import {
  REFMOD_CONCEPT_TYPES,
  REFMOD_DEFAULT_BOUNDS,
  batchBody,
  batchItemCounts,
  batchPreviewBody,
  batchPreviewError,
  completedRefModJobsKey,
  describeBatchItemStatus,
  isRefModJob,
  creationBody,
  defaultLoadOptions,
  describePlan,
  describePlannedSource,
  describeRefModMode,
  describeRefModResult,
  draftFromRecipe,
  isRefModUsable,
  refModAvailability,
  refModExportFileName,
  refModImportForm,
  remoteImportBody,
  remoteImportError,
  identityPresetRecipe,
  isUnset,
  loadDraftError,
  loadForApi,
  previewBody,
  refModBounds,
  recipeDraftError,
  recipeForApi,
  recipeMethod,
  withMethod,
  writtenTags,
} from "./refMods.js";

afterEach(() => vi.unstubAllGlobals());

// The engine's identity preset, every field (crates/sceneworks-core: RefModRecipe::identity).
const IDENTITY = {
  name: "Ada",
  description: "portraits",
  conceptType: "identity",
  tags: ["face", "studio"],
  mode: "encode",
  shortEdge: 1024,
  canvas: { kind: "firstSource" },
  crop: "center",
  poolH: 16,
  poolW: 16,
  latentFrames: 16,
  frameSnap: "causal4k1",
  refineSteps: 0,
  refineLr: 0.02,
  multiplier: 1,
  maxTokens: 8192,
  dedupThreshold: 0.02,
  backgroundRetention: 0,
};

describe("RefMod recipe helpers (SW-6056, SW-6057)", () => {
  it("starts from the identity preset and sends every engine recipe field", () => {
    const draft = identityPresetRecipe(" Ada ", " portraits ", " face, , studio ");
    expect(recipeForApi(draft)).toEqual(IDENTITY);
    expect(recipeMethod(draft)).toBe("encode");
  });

  it("round-trips every field of a stored recipe through the editable draft", () => {
    const stored = {
      ...IDENTITY,
      conceptType: "pose_motion",
      mode: "training",
      shortEdge: 768,
      crop: "stretch",
      poolH: 8,
      poolW: 12,
      latentFrames: 7,
      frameSnap: "clip17k5",
      refineSteps: 250,
      refineLr: 0.05,
      multiplier: 3,
      maxTokens: 4096,
      dedupThreshold: 0.1,
      backgroundRetention: 0.4,
    };
    expect(recipeForApi(draftFromRecipe(stored))).toEqual(stored);
    const fixed = { ...IDENTITY, canvas: { kind: "fixed", width: 1024, height: 576 } };
    expect(recipeForApi(draftFromRecipe(fixed))).toEqual(fixed);
    expect(recipeMethod(draftFromRecipe(stored))).toBe("refined");
  });

  it("switches between encode, pooled and refined as upstream defines them", () => {
    const draft = identityPresetRecipe("x");
    const pooled = withMethod({ ...draft, canvasKind: "fixed" }, "pooled");
    expect(pooled).toMatchObject({ mode: "training", refineSteps: 0, canvasKind: "firstSource" });
    expect(recipeMethod(pooled)).toBe("pooled");
    const refined = withMethod(pooled, "refined");
    expect(refined).toMatchObject({ mode: "training", refineSteps: 500 });
    expect(withMethod(refined, "encode")).toMatchObject({ mode: "encode", refineSteps: 0 });
  });

  it("pre-checks every recipe and load field against the engine's bounds", () => {
    const ok = identityPresetRecipe("x");
    expect(recipeDraftError(ok)).toBe("");
    expect(recipeDraftError({ ...ok, maxTokens: 0 })).toBe("");
    for (const [change, needle] of [
      [{ shortEdge: 1000 }, "multiple of 64"],
      [{ shortEdge: 192 }, "between 256 and 2048"],
      [{ maxTokens: 70000 }, "Token budget"],
      [{ maxTokens: "abc" }, "Token budget"],
      [{ canvasKind: "fixed", canvasWidth: 1000 }, "Canvas sides"],
      [{ canvasKind: "fixed", mode: "training" }, "encode mode only"],
      [{ poolH: 3 }, "Pool height"],
      [{ latentFrames: 17 }, "Latent frames"],
      [{ refineSteps: 2001 }, "Refinement steps"],
      [{ refineLr: 0 }, "learning rate"],
      [{ multiplier: 11 }, "Repetition"],
      [{ dedupThreshold: 2 }, "Near-duplicate"],
      [{ backgroundRetention: -0.1 }, "Background retention"],
      [{ tags: "x".repeat(65) }, "64 characters"],
    ]) {
      expect(recipeDraftError({ ...ok, ...change })).toContain(needle);
    }
    expect(loadDraftError(defaultLoadOptions())).toBe("");
    expect(loadDraftError({ ...defaultLoadOptions(), maxEdge: 1000 })).toContain("multiple of 64");
    expect(loadDraftError({ ...defaultLoadOptions(), maxFrames: 1 })).toContain("Max frames");
    expect(loadDraftError({ ...defaultLoadOptions(), maxItems: 0 })).toContain("max items");
  });

  it("builds the creation body from ordered inputs, masks and load caps", () => {
    const body = creationBody({
      inputs: [
        { key: "1", kind: "asset", assetId: "img_a" },
        { key: "2", kind: "dataset", datasetId: "ds_1" },
        { key: "3", kind: "folder", path: "assets/refs" },
      ],
      mask: { kind: "broadcast", assetId: "mask_m", assetIds: [] },
      load: { maxItems: "8", maxFrames: "48", maxEdge: "768", gifFrames: "all" },
      draft: identityPresetRecipe("Ada"),
    });
    expect(body.inputs).toEqual([
      { kind: "asset", assetId: "img_a" },
      { kind: "dataset", datasetId: "ds_1" },
      { kind: "folder", path: "assets/refs" },
    ]);
    expect(body.mask).toEqual({ kind: "broadcast", assetId: "mask_m" });
    expect(body.load).toEqual({ maxItems: 8, maxFrames: 48, maxEdge: 768, gifFrames: "all" });
    expect(
      creationBody({ inputs: [], mask: { kind: "none" }, load: defaultLoadOptions(), draft: identityPresetRecipe() }).mask,
    ).toBeUndefined();
  });

  it("previews without the text fields and sends dataset subject masks", () => {
    const args = {
      inputs: [{ key: "1", kind: "dataset", datasetId: "ds_1" }],
      mask: { kind: "datasetSubjectMasks", assetId: "", assetIds: [] },
      load: defaultLoadOptions(),
      draft: identityPresetRecipe("Ada", "portraits", "face"),
    };
    const preview = previewBody(args);
    expect(preview.recipe).toMatchObject({ name: "", description: "", tags: [] });
    expect(preview.mask).toEqual({ kind: "datasetSubjectMasks" });
    expect(creationBody(args).recipe).toMatchObject({ name: "Ada", description: "portraits", tags: ["face"] });
    expect(writtenTags({ tags: ["1 img, 0 vid"] }, args.draft)).toEqual(["1 img, 0 vid", "face"]);
  });

  it("carries upstream's concept descriptions verbatim", () => {
    expect(REFMOD_CONCEPT_TYPES.map((concept) => concept.id)).toEqual([
      "generic", "identity", "pose_motion", "clothing", "background", "style",
    ]);
    expect(REFMOD_CONCEPT_TYPES[3].description).toBe("an outfit / garment, decoupled from who's wearing it");
  });

  it("describes the plan, each planned source and a saved RefMod's actual result", () => {
    const plan = {
      latentShape: [24, 8, 64, 64], estimatedTokens: 8192, tokensPerFrame: 1024, tokenBudget: 8192,
      exact: true, recipe: { maxTokens: 8192 },
    };
    expect(describePlan(plan)).toBe("≈ 8,192 tokens — 8 latent frames at 64×64, 1,024 tokens per frame, budget 8,192");
    expect(describePlan(plan, { exact: false })).toContain("(upper bound)");
    expect(describePlan(null)).toBe("");
    expect(
      describePlannedSource({
        kind: "video", frameIndices: [0, 5, 10], fit: "centerCrop", crop: { x: 0, y: 0, width: 720, height: 720 },
        pixelWidth: 1024, pixelHeight: 1024, minSizeUpscaled: false, storedLatent: [1, 64, 64],
      }),
    ).toBe("3 frames → center-crop 720×720 → 1024×1024; latent 1×64×64");
    expect(describeRefModResult({ extraction: { latentShape: [24, 2, 64, 64], tokens: 2048 } })).toBe(
      "latent 2×64×64 · 2,048 tokens",
    );
    expect(describeRefModResult({ tokenCount: 100 })).toBe("100 tokens");
  });

  it("keys catalog refreshes on completed RefMod jobs only", () => {
    const jobs = [
      { id: "b", type: "ref_mod_create", status: "completed" },
      { id: "a", type: "ref_mod_create", status: "completed" },
      { id: "c", type: "ref_mod_create", status: "running" },
      { id: "d", type: "lora_train", status: "completed" },
    ];
    expect(completedRefModJobsKey(jobs)).toBe("a,b");
    expect(completedRefModJobsKey(undefined)).toBe("");
  });

  // SW-6061: a batch refreshes the catalog when it ends any way: a canceled or failed batch keeps
  // the RefMods it finished.
  it("keys catalog refreshes on every ended RefMod batch", () => {
    const jobs = [
      { id: "b1", type: "ref_mod_batch_create", status: "canceled" },
      { id: "b2", type: "ref_mod_batch_create", status: "completed" },
      { id: "b3", type: "ref_mod_batch_create", status: "running" },
      { id: "b4", type: "ref_mod_batch_create", status: "interrupted" },
    ];
    expect(completedRefModJobsKey(jobs)).toBe("b1,b2,b4");
    expect(isRefModJob(jobs[0])).toBe(true);
  });

  it("builds batch requests, refusals and item labels", () => {
    const draft = { ...identityPresetRecipe("ignored"), tags: "face" };
    const load = defaultLoadOptions();
    const body = batchBody({
      items: [{ datasetId: "ds_a", name: "  " }, { datasetId: "ds_b", name: " Bea " }],
      mask: { kind: "perSource", assetIds: ["m"] },
      load,
      draft,
      scope: "project",
    });
    expect(body.items).toEqual([{ datasetId: "ds_a" }, { datasetId: "ds_b", name: "Bea" }]);
    expect(body.mask).toBeUndefined();
    expect(body.recipe.name).toBe("");
    expect(body.recipe.tags).toEqual(["face"]);
    expect(body.scope).toBe("project");
    const preview = batchPreviewBody({
      items: [{ datasetId: "ds_b", name: "Bea" }],
      mask: { kind: "datasetSubjectMasks" },
      load,
      draft,
    });
    expect(preview.items).toEqual([{ datasetId: "ds_b" }]);
    expect(preview.mask).toEqual({ kind: "datasetSubjectMasks" });
    expect(preview.recipe.tags).toEqual([]);
    expect(preview.scope).toBeUndefined();
    expect(batchPreviewError({ items: [{ status: "planned" }] })).toBe("");
    expect(batchPreviewError({ items: [{ status: "refused" }, { status: "refused" }] })).toContain("2 datasets");
    expect(describeBatchItemStatus({ status: "running", progress: 0.25 })).toBe("Running · 25%");
    expect(describeBatchItemStatus({ status: "succeeded", reused: true })).toBe("Created (kept from an earlier attempt)");
    expect(describeBatchItemStatus({ status: "interrupted" })).toBe("Interrupted");
    expect(
      batchItemCounts([{ status: "succeeded" }, { status: "failed" }, { status: "interrupted" }, { status: "pending" }]),
    ).toEqual({ total: 4, succeeded: 1, failed: 1, running: 0, pending: 1, canceled: 1 });
  });

  it("encodes identifiers in every RefMod route", async () => {
    const fetch = vi.fn(async () => new Response(JSON.stringify({ ok: true })));
    vi.stubGlobal("fetch", fetch);
    await refModsApi.list("token");
    await refModsApi.item("refmod_a/../x", "token", { method: "DELETE" });
    await refModsApi.preview("p 1", "token", { method: "POST", body: "{}" });
    await refModsApi.createJob("p 1", "token", { method: "POST", body: "{}" });
    await refModsApi.batchPreview("p 1", "token", { method: "POST", body: "{}" });
    await refModsApi.createBatchJob("p 1", "token", { method: "POST", body: "{}" });
    await refModsApi.options("token");
    await refModsApi.presets("token");
    await refModsApi.preset("refmodpreset_a/b", "token", { method: "PATCH", body: "{}" });
    expect(fetch.mock.calls.map(([url]) => url.slice(API_BASE_URL.length))).toEqual([
      "/api/v1/ref-mods",
      "/api/v1/ref-mods/refmod_a%2F..%2Fx",
      "/api/v1/projects/p%201/ref-mods/preview",
      "/api/v1/projects/p%201/ref-mods/jobs",
      "/api/v1/projects/p%201/ref-mods/batch/preview",
      "/api/v1/projects/p%201/ref-mods/batch/jobs",
      "/api/v1/ref-mod-options",
      "/api/v1/ref-mod-presets",
      "/api/v1/ref-mod-presets/refmodpreset_a%2Fb",
    ]);
    expect(fetch.mock.calls[1][1].method).toBe("DELETE");
  });
});

describe("portable RefMod helpers (SW-6058)", () => {
  const file = (name, size = 8) => {
    const value = new File([new Uint8Array(4)], name);
    Object.defineProperty(value, "size", { value: size });
    return value;
  };

  it("pairs legacy sidecars by stem and refuses oversized or foreign files before uploading", () => {
    const { form, accepted, refused } = refModImportForm([
      file("a.safetensors"),
      file("A.json"),
      file("a.json"),
      file("big.safetensors", 32 * 1024 * 1024 + 1),
      file("notes.txt"),
      file("sidecar.json", 2 * 1024 * 1024),
      file("sidecar.safetensors"),
    ]);
    expect(accepted).toBe(2);
    expect(form.getAll("file").map((f) => f.name)).toEqual(["a.safetensors", "sidecar.safetensors"]);
    expect(form.getAll("sidecar").map((f) => f.name)).toEqual(["a.json"]);
    expect(refused.map((item) => item.fileName)).toEqual(["A.json", "big.safetensors", "notes.txt", "sidecar.json"]);
    expect(refused[1].error).toContain("RefLoRA bundle");
    // A name applies to a single file only.
    expect(refModImportForm([file("x.safetensors")], { name: " Ada " }).form.get("name")).toBe("Ada");
    expect(refModImportForm([file("x.safetensors"), file("y.safetensors")], { name: "Ada" }).form.get("name")).toBeNull();
  });

  it("reads availability, the legacy mode spelling and export names", () => {
    expect(isRefModUsable({ installState: "installed" })).toBe(true);
    expect(refModAvailability({ installState: "stale" })).toMatchObject({ usable: false, label: "Changed on disk" });
    expect(refModAvailability({ installState: "missing", artifactState: { message: "moved" } })).toEqual({
      usable: false,
      label: "Missing file",
      message: "moved",
    });
    expect(refModAvailability(undefined).usable).toBe(false);
    expect(describeRefModMode({ mode: "training", modeAlias: "pooled" })).toBe("training (written as “pooled”)");
    expect(describeRefModMode({ mode: "encode" })).toBe("encode");
    expect(refModExportFileName({ exportFileName: "Ada Lovelace.safetensors" })).toBe("Ada Lovelace.safetensors");
    expect(refModExportFileName({ exportFileName: "Ada.safetensors" }, { sidecar: true })).toBe("Ada.json");
    expect(refModExportFileName({ id: "refmod_a" })).toBe("refmod_a.safetensors");
  });

  it("routes import, inspect, export, rename and relink with encoded ids", async () => {
    const fetch = vi.fn(async () => new Response(JSON.stringify({ ok: true })));
    vi.stubGlobal("fetch", fetch);
    await refModsApi.importFiles({ sources: [{ path: "/x" }] }, "token");
    await refModsApi.inspect("refmod_a/b", "token");
    await refModsApi.exportFile("refmod_a/b", { stripProvenance: true }, "token");
    await refModsApi.exportFile("refmod_a", { sidecar: true }, "token");
    await refModsApi.rename("refmod_a/b", "Ada", "token");
    await refModsApi.relink("refmod_a/b", { sources: [{ path: "/y" }] }, "token");
    expect(fetch.mock.calls.map(([url]) => url.slice(API_BASE_URL.length))).toEqual([
      "/api/v1/ref-mods/import",
      "/api/v1/ref-mods/refmod_a%2Fb/inspect",
      "/api/v1/ref-mods/refmod_a%2Fb/export?provenance=strip&format=safetensors",
      "/api/v1/ref-mods/refmod_a/export?provenance=keep&format=sidecar",
      "/api/v1/ref-mods/refmod_a%2Fb",
      "/api/v1/ref-mods/refmod_a%2Fb/relink",
    ]);
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ sources: [{ path: "/x" }] });
    expect(fetch.mock.calls[4][1].method).toBe("PATCH");
    expect(fetch.mock.calls[5][1].method).toBe("POST");
  });
});

describe("RefMod libraries and download imports (SW-6058)", () => {
  it("targets the project library only with a project, and builds explicit download sources", () => {
    const file = new File([new Uint8Array(4)], "a.safetensors");
    const { form } = refModImportForm([file], { scope: "project", projectId: "p1" });
    expect(form.get("scope")).toBe("project");
    expect(form.get("projectId")).toBe("p1");
    expect(refModImportForm([file], { scope: "project" }).form.get("scope")).toBeNull();
    expect(
      remoteImportBody({
        kind: "hf",
        repo: " a/b ",
        revision: "v2",
        files: "x.safetensors,\n y.safetensors\n",
        scope: "project",
        projectId: "p1",
      }),
    ).toEqual({
      sources: [{ repo: "a/b", files: ["x.safetensors", "y.safetensors"], revision: "v2" }],
      scope: "project",
      projectId: "p1",
    });
    expect(remoteImportBody({ kind: "url", url: " https://h/a.safetensors " })).toEqual({
      sources: [{ sourceUrl: "https://h/a.safetensors" }],
    });
    expect(remoteImportError({ kind: "hf", repo: "nope", files: "a.safetensors" })).toContain("owner/name");
    expect(remoteImportError({ kind: "hf", repo: "a/b", files: "" })).toContain("whole-repo");
    expect(remoteImportError({ kind: "hf", repo: "a/b", files: "a.json" })).toContain("not a .safetensors");
    expect(remoteImportError({ kind: "hf", repo: "a/b", files: "a.safetensors" })).toBe("");
    expect(remoteImportError({ kind: "url", url: "https://h/a.bin" })).toContain(".safetensors");
    expect(remoteImportError({ kind: "url", url: "https://h/a.safetensors?download=1" })).toBe("");
    // A completed download import refreshes the catalog like a completed creation.
    expect(
      completedRefModJobsKey([
        { id: "j2", type: "ref_mod_import", status: "completed" },
        { id: "j1", type: "ref_mod_create", status: "completed" },
        { id: "j3", type: "ref_mod_import", status: "running" },
      ]),
    ).toBe("j1,j2");
  });
});

// SW-6062: the form checks the bounds GET /api/v1/ref-mod-options serves (no invented step), and an
// empty number field is unset — left out of the request so the server's default applies, never 0.
describe("RefMod form bounds and unset fields (SW-6062)", () => {
  const SERVED = {
    bounds: {
      shortEdge: { min: 256, max: 2048, step: 64 },
      maxTokens: { min: 0, max: 65536 },
      canvas: { min: 32, max: 4096, step: 32 },
      pool: { min: 2, max: 64, step: 2 },
      latentFrames: { min: 1, max: 16 },
      refineSteps: { min: 0, max: 2000 },
      refineLr: { min: 0, max: 1, exclusiveMin: true },
      multiplier: { min: 1, max: 10 },
      dedupThreshold: { min: 0, max: 1 },
      backgroundRetention: { min: 0, max: 1 },
      tags: { max: 32, maxChars: 64 },
      inputs: { max: 256 },
      load: {
        maxItems: { min: 1, max: 256 },
        maxFrames: { min: 2, max: 4800 },
        maxEdge: { min: 256, max: 4096, step: 64 },
      },
    },
  };

  it("accepts any whole token budget the API accepts", () => {
    const draft = identityPresetRecipe("x");
    expect(recipeDraftError({ ...draft, maxTokens: 5000 })).toBe("");
    expect(recipeDraftError({ ...draft, maxTokens: "5000" }, refModBounds(SERVED))).toBe("");
    expect(recipeForApi({ ...draft, maxTokens: "5000" }).maxTokens).toBe(5000);
    expect(recipeDraftError({ ...draft, maxTokens: 5000.5 }, refModBounds(SERVED))).toContain("Token budget");
    expect(recipeDraftError({ ...draft, maxTokens: 65537 }, refModBounds(SERVED))).toContain("65536");
  });

  it("lays the served bounds over the local ones, range by range", () => {
    const bounds = refModBounds({
      bounds: { maxTokens: { min: 0, max: 4096 }, load: { maxFrames: { min: 2, max: 100 } }, unknown: { max: 1 } },
    });
    expect(bounds.maxTokens).toEqual({ min: 0, max: 4096 });
    expect(bounds.load.maxFrames).toEqual({ min: 2, max: 100 });
    // Ranges the API did not send keep their local values.
    expect(bounds.shortEdge).toEqual(REFMOD_DEFAULT_BOUNDS.shortEdge);
    expect(bounds.load.maxEdge).toEqual(REFMOD_DEFAULT_BOUNDS.load.maxEdge);
    expect(bounds.unknown).toBeUndefined();
    const draft = identityPresetRecipe("x");
    expect(recipeDraftError({ ...draft, maxTokens: 5000 }, bounds)).toContain("between 0 (no budget) and 4096");
    expect(loadDraftError({ ...defaultLoadOptions(), maxFrames: 101 }, bounds)).toContain("between 2 and 100");
    // A missing or malformed response leaves the local bounds.
    expect(refModBounds(undefined)).toEqual(REFMOD_DEFAULT_BOUNDS);
    expect(refModBounds({ bounds: "nope" })).toEqual(REFMOD_DEFAULT_BOUNDS);
    // A step the API states is checked; one it does not state is not.
    expect(recipeDraftError({ ...draft, shortEdge: 1000 }, refModBounds(SERVED))).toContain("multiple of 64");
    expect(
      recipeDraftError({ ...draft, shortEdge: 1000 }, refModBounds({ bounds: { shortEdge: { min: 256, max: 2048 } } })),
    ).toBe("");
  });

  it("leaves empty number fields out of the request instead of sending 0", () => {
    const draft = { ...identityPresetRecipe("x"), dedupThreshold: "", backgroundRetention: " ", maxTokens: "" };
    expect(isUnset("")).toBe(true);
    expect(isUnset(" ")).toBe(true);
    expect(isUnset(0)).toBe(false);
    expect(recipeDraftError(draft)).toBe("");
    const recipe = recipeForApi(draft);
    expect(recipe).not.toHaveProperty("dedupThreshold");
    expect(recipe).not.toHaveProperty("backgroundRetention");
    expect(recipe).not.toHaveProperty("maxTokens");
    expect(recipe.shortEdge).toBe(1024);
    // An explicit 0 is a value, and is sent.
    expect(recipeForApi({ ...identityPresetRecipe("x"), backgroundRetention: 0 }).backgroundRetention).toBe(0);
    const load = { ...defaultLoadOptions(), maxFrames: "", maxEdge: "" };
    expect(loadDraftError(load)).toBe("");
    expect(loadForApi(load)).toEqual({ maxItems: 32, gifFrames: "first" });
    // A fixed canvas has no server default, so its sides stay required.
    expect(
      recipeDraftError({ ...identityPresetRecipe("x"), canvasKind: "fixed", canvasWidth: "" }),
    ).toContain("Canvas sides");
  });
});
