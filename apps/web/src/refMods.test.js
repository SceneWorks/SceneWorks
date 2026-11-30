import { afterEach, describe, expect, it, vi } from "vitest";
import { API_BASE_URL } from "./api.js";
import { refModsApi } from "./api/refModsResources.js";
import {
  completedRefModJobsKey,
  describeTokenPreview,
  identityPresetRecipe,
  recipeDraftError,
  recipeForApi,
} from "./refMods.js";

afterEach(() => vi.unstubAllGlobals());

describe("RefMod recipe helpers (SW-6056)", () => {
  it("starts from the identity preset and sends a canonical encode recipe", () => {
    const draft = identityPresetRecipe(" Ada ", " portraits ", " face, , studio ");
    expect(draft).toMatchObject({ conceptType: "identity", shortEdge: 1024, maxTokens: 8192 });
    expect(recipeForApi(draft)).toEqual({
      mode: "encode",
      name: "Ada",
      description: "portraits",
      conceptType: "identity",
      tags: ["face", "studio"],
      shortEdge: 1024,
      maxTokens: 8192,
    });
  });

  it("pre-checks the geometry fields against the server's bounds", () => {
    const ok = identityPresetRecipe("x");
    expect(recipeDraftError(ok)).toBe("");
    expect(recipeDraftError({ ...ok, maxTokens: 0 })).toBe("");
    expect(recipeDraftError({ ...ok, shortEdge: 1000 })).toContain("multiple of 64");
    expect(recipeDraftError({ ...ok, shortEdge: 192 })).toContain("between 256 and 2048");
    expect(recipeDraftError({ ...ok, maxTokens: 70000 })).toContain("Token budget");
    expect(recipeDraftError({ ...ok, maxTokens: "abc" })).toContain("Token budget");
  });

  it("describes the geometry-only preview, naming a budget fit", () => {
    const preview = {
      frames: 26, fittedFrames: 8, tokensPerFrame: 1024, expectedTokens: 8192,
      frameWidth: 1024, frameHeight: 1024,
    };
    expect(describeTokenPreview(preview)).toBe("≈ 8,192 tokens — 8 of 26 frames × 1,024 tokens at 1024×1024");
    expect(describeTokenPreview({ ...preview, frames: 1, fittedFrames: 1, expectedTokens: 1024 })).toBe(
      "≈ 1,024 tokens — 1 frame × 1,024 tokens at 1024×1024",
    );
    expect(describeTokenPreview(null)).toBe("");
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

  it("encodes identifiers in every RefMod route", async () => {
    const fetch = vi.fn(async () => new Response(JSON.stringify({ ok: true })));
    vi.stubGlobal("fetch", fetch);
    await refModsApi.list("token");
    await refModsApi.item("refmod_a/../x", "token", { method: "DELETE" });
    await refModsApi.preview("p 1", "token", { method: "POST", body: "{}" });
    await refModsApi.createJob("p 1", "token", { method: "POST", body: "{}" });
    expect(fetch.mock.calls.map(([url]) => url.slice(API_BASE_URL.length))).toEqual([
      "/api/v1/ref-mods",
      "/api/v1/ref-mods/refmod_a%2F..%2Fx",
      "/api/v1/projects/p%201/ref-mods/preview",
      "/api/v1/projects/p%201/ref-mods/jobs",
    ]);
    expect(fetch.mock.calls[1][1].method).toBe("DELETE");
  });
});
