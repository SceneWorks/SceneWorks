import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
vi.mock("../api.js", async (original) => ({ ...await original(), apiFetch: vi.fn(async () => ({})) }));
import { act } from "react";
import { currentCandidate } from "../testUtils/catalogBaseline/candidate.js";
import { mount, reference } from "../testUtils/catalogBaseline/harness.jsx";

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  vi.stubGlobal("fetch", vi.fn(() => { throw new Error("Studio test must not execute a model"); }));
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("PuLID character controls", () => {
  it.each(["macos", "linux"])("retains reference strength and hides inactive CFG start on %s", async (platform) => {
    const approved = { id: "baseline-reference", assetId: reference.id, asset: reference, approved: true };
    const character = { id: "baseline-character", name: "Baseline Character", type: "person",
      references: [approved], approvedReferences: [approved], status: {} };
    const mounted = await mount(currentCandidate(), {
      platform, studio: "image", model: "pulid_flux_dev", mode: "character_image",
    }, { characterId: character.id }, { characters: [character], selectedCharacter: character });
    try {
      // The reference panel is lazy-loaded the first time Image Studio mounts.
      for (let attempt = 0; attempt < 20 && !mounted.container.querySelector(".character-reference-picker"); attempt += 1) {
        await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
      }
      const labels = [...mounted.container.querySelectorAll("label")].map((label) => label.textContent);
      expect(labels.some((label) => /Reference strength/.test(label)), labels.join(" | ")).toBe(true);
      expect(labels.some((label) => /Identity start step|timestepToStartCfg/.test(label))).toBe(false);
    } finally {
      await mounted.close();
    }
  });
});
