// sc-17161 — the client half of the video `limits` seam.
//
// Every assertion that names a MiniMax-H3 number reads it out of the REAL manifest bytes rather
// than a retyped copy: a retyped fixture is the false green that let GH #2074 ship a mode nobody
// could submit, and the caps/steps floors here have exactly the same failure shape (a control that
// renders but cannot produce an accepted job).

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import JSON5 from "json5";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_MAX_REFERENCE_ASSETS,
  DEFAULT_MAX_REFERENCE_AUDIO_ASSETS,
  DEFAULT_MAX_SOURCE_CLIP_ASSETS,
  formatDurationOption,
  formatDurationSeconds,
  referenceCaps,
  videoResolutionOptions,
} from "./videoModelLimits.js";
import { DEFAULT_MAX_REF_MODS, maxRefModsForModel, minStepsForModel, normalizeRefModSelections } from "./modelLimits.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const MANIFEST_PATH = resolve(HERE, "../../../config/manifests/builtin.models.jsonc");
const manifest = JSON5.parse(readFileSync(MANIFEST_PATH, "utf8"));
const byId = (id) => manifest.models.find((model) => model.id === id);
const minimaxH3 = byId("minimax_h3");
const minimaxH3Ref = byId("minimax_h3_ref");

describe("videoResolutionOptions", () => {
  it("honors the shipped Wan 5B per-edge floor in both orientations", () => {
    const wan = byId("wan_2_2");
    expect(wan.limits.minDimension).toBe(480);
    expect(videoResolutionOptions(wan)).toEqual(wan.limits.resolutions);
    const model = { ...wan, limits: { ...wan.limits, resolutions: ["448x832", "832x448", "480x832", "832x480"] } };
    expect(videoResolutionOptions(model)).toEqual(["480x832", "832x480"]);
    expect(videoResolutionOptions({ limits: { minDimension: 480 } }, ["448x832", "832x480"])).toEqual(["832x480"]);
    expect(videoResolutionOptions({}, ["448x832"])).toEqual(["448x832"]);
  });
});

describe("referenceCaps", () => {
  it("falls back to the pre-sc-17160 blankets for a model that declares nothing", () => {
    expect(referenceCaps({ limits: {} })).toEqual({
      images: DEFAULT_MAX_REFERENCE_ASSETS,
      clips: DEFAULT_MAX_SOURCE_CLIP_ASSETS,
      audio: DEFAULT_MAX_REFERENCE_AUDIO_ASSETS,
      combined: null,
      clipsDeclared: false,
      refMods: DEFAULT_MAX_REF_MODS,
    });
    // Audio is the one that must be ZERO: it is surface no engine before MiniMax-H3 consumed, so
    // the picker stays hidden until a model declares it rather than offering a silent no-op.
    expect(referenceCaps({}).audio).toBe(0);
    expect(referenceCaps(null).audio).toBe(0);
  });

  it("reads MiniMax-H3 Ref2VA's four caps from the shipped manifest", () => {
    const caps = referenceCaps(minimaxH3Ref);
    expect(caps).toEqual({
      images: minimaxH3Ref.limits.maxReferenceAssets,
      clips: minimaxH3Ref.limits.maxSourceClipAssets,
      audio: minimaxH3Ref.limits.maxReferenceAudioAssets,
      combined: minimaxH3Ref.limits.maxCombinedReferenceAssets,
      clipsDeclared: true,
      refMods: minimaxH3Ref.limits.maxRefMods,
    });
    // The shape that makes the combined cap irreducible: the per-list caps sum PAST it, so a
    // selection can satisfy all three pickers and still be refused.
    expect(caps.images + caps.clips + caps.audio).toBeGreaterThan(caps.combined);
  });

  it("gives the text-to-video partition zero of every reference kind", () => {
    // `minimax_h3` has no reference-conditioning path at all, so every list is 0 and no reference
    // picker can appear for it — an engine can never be handed conditioning it would ignore.
    expect(referenceCaps(minimaxH3)).toMatchObject({ images: 0, clips: 0, audio: 0 });
  });

  it("treats a non-integer or negative declaration as undeclared", () => {
    expect(referenceCaps({ limits: { maxReferenceAssets: "9" } }).images).toBe(
      DEFAULT_MAX_REFERENCE_ASSETS,
    );
    expect(referenceCaps({ limits: { maxSourceClipAssets: -1 } }).clipsDeclared).toBe(false);
    expect(referenceCaps({ limits: { maxReferenceAudioAssets: 2.5 } }).audio).toBe(0);
  });

  it("separates 'declares a clip cap' from 'resolves to a non-zero clip cap'", () => {
    // The blanket default is 8, so `clips > 0` is true for a model that never said it takes
    // reference clips — which is why the picker keys on `clipsDeclared`.
    const undeclared = referenceCaps({ limits: {} });
    expect(undeclared.clips).toBeGreaterThan(0);
    expect(undeclared.clipsDeclared).toBe(false);
  });
});

describe("minStepsForModel", () => {
  it("reads the declared floor for both MiniMax-H3 partitions", () => {
    expect(minStepsForModel(minimaxH3)).toBe(minimaxH3.limits.hardMinSteps);
    expect(minStepsForModel(minimaxH3Ref)).toBe(minimaxH3Ref.limits.hardMinSteps);
    // Not the historical hardcoded 1 the Steps input used to allow.
    expect(minStepsForModel(minimaxH3)).toBeGreaterThan(1);
  });

  it("falls back to 1 when a model declares no floor", () => {
    expect(minStepsForModel({ limits: {} })).toBe(1);
    expect(minStepsForModel(null)).toBe(1);
    expect(minStepsForModel({ limits: { hardMinSteps: 0 } })).toBe(1);
  });
});

describe("duration labels", () => {
  it("renders the twenty-two shipped MiniMax-H3 rungs as 2dp seconds plus their frame count", () => {
    const fps = minimaxH3.defaults.fps;
    const labels = minimaxH3.limits.durations.map((value) => formatDurationOption(value, fps));
    expect(labels).toHaveLength(22);
    expect(labels[0]).toBe("5.17s · 124 frames");
    expect(labels.at(-1)).toBe("20.04s · 481 frames");
    // Every rung's frame count must land on the 17n+5 lattice — this is what makes the menu a
    // lattice rather than a rounded slider, and it is derived from the shipped seconds.
    for (const [index, duration] of minimaxH3.limits.durations.entries()) {
      const frames = Math.round(duration * fps);
      expect(frames % 17, `rung ${index} (${duration}s) is off the 17n+5 lattice`).toBe(5);
    }
  });

  it("labels only the offered rungs, including the extended ceiling", () => {
    // An exact 15-second rung does not exist; the next supported count is 362 frames.
    expect(minimaxH3.limits.durations).not.toContain(15);
    expect(minimaxH3.limits.hardMaxDuration).toBe(Math.max(...minimaxH3.limits.durations));
    const labels = minimaxH3.limits.durations.map((value) =>
      formatDurationOption(value, minimaxH3.defaults.fps),
    );
    expect(labels).toContain("15.08s · 362 frames");
    expect(labels).toContain("20.04s · 481 frames");
    expect(labels.some((label) => label.startsWith("21"))).toBe(false);
  });

  it("leaves integral durations alone and degrades without an fps", () => {
    expect(formatDurationSeconds(8)).toBe("8");
    expect(formatDurationSeconds(8.0)).toBe("8");
    expect(formatDurationOption(6, 25)).toBe("6s · 150 frames");
    expect(formatDurationOption(6, undefined)).toBe("6s");
    expect(formatDurationOption(6, 0)).toBe("6s");
    expect(formatDurationSeconds("nope")).toBe("");
  });
});

// SW-6056 — saved RefMods: a declared cap (zero when undeclared, like audio) and the canonical
// selection shape restored drafts and recipes are normalized to.
describe("RefMod caps and selections", () => {
  it("offers RefMods only on the model that declares limits.maxRefMods", () => {
    expect(DEFAULT_MAX_REF_MODS).toBe(0);
    expect(referenceCaps({ limits: {} }).refMods).toBe(0);
    // SW-6060: both MiniMax-H3 entries take RefMods on their own checkpoint.
    expect(referenceCaps(minimaxH3).refMods).toBe(minimaxH3.limits.maxRefMods);
    expect(minimaxH3.limits.maxRefMods).toBeGreaterThan(0);
    expect(minimaxH3Ref.limits.maxRefMods).toBeGreaterThan(0);
    expect(referenceCaps(minimaxH3Ref).refMods).toBe(minimaxH3Ref.limits.maxRefMods);
    expect(referenceCaps({ limits: { maxRefMods: 2.5 } }).refMods).toBe(0);
  });

  it("uses the same RefMod cap in the shared form helper and the video reference limits", () => {
    for (const [model, expected] of [
      [null, 0],
      [{ limits: {} }, 0],
      [{ limits: { maxRefMods: 0 } }, 0],
      [{ limits: { maxRefMods: 2 } }, 2],
      [{ limits: { maxRefMods: -1 } }, 0],
      [{ limits: { maxRefMods: 2.5 } }, 0],
      [{ limits: { maxRefMods: "2" } }, 0],
      [minimaxH3Ref, minimaxH3Ref.limits.maxRefMods],
    ]) {
      expect(maxRefModsForModel(model)).toBe(expected);
      expect(referenceCaps(model).refMods).toBe(expected);
    }
  });

  it("normalizes restored selections to unique ids with strengths in 0..1", () => {
    expect(normalizeRefModSelections(undefined)).toEqual([]);
    expect(normalizeRefModSelections("refmod_a")).toEqual([]);
    expect(
      normalizeRefModSelections([
        { id: " refmod_a ", strength: 0.5 },
        { id: "refmod_a", strength: 1 },
        { id: "refmod_b" },
        { id: "refmod_c", strength: 7 },
        { id: "refmod_d", strength: -1 },
        { id: "refmod_e", strength: null },
        { id: "refmod_f", strength: "0.3" },
        { id: "" },
        null,
      ]),
    ).toEqual([
      { id: "refmod_a", strength: 0.5 },
      { id: "refmod_b", strength: 1 },
      { id: "refmod_c", strength: 1 },
      { id: "refmod_d", strength: 0 },
      // A null or non-numeric strength is absent, not zero.
      { id: "refmod_e", strength: 1 },
      { id: "refmod_f", strength: 1 },
    ]);
  });

  it("keeps every selection past the model's cap, which the studios refuse by count", () => {
    const many = Array.from({ length: minimaxH3Ref.limits.maxRefMods + 2 }, (_, index) => ({ id: `refmod_${index}`, strength: 1 }));
    expect(normalizeRefModSelections(many)).toEqual(many);
    expect(normalizeRefModSelections(many, { editing: true })).toEqual(many);
  });
});
