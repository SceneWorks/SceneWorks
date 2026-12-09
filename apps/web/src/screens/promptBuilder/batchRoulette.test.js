import { describe, expect, it } from "vitest";
import { assemblePrompt, editStep, emptyBuild, setStepPinned, stepText } from "./buildState.js";
import { PROMPT_BUILDER_CATALOG } from "./catalog.js";
import {
  BATCH_ROULETTE_MAX,
  batchCount,
  batchResult,
  DISTINCT_ATTEMPTS,
  duplicateCount,
  emptyCount,
  PROMPT_BUILDER_BATCH,
  promptKey,
  removeBatchEntry,
  rerollBatchEntry,
  rollBatch,
} from "./batchRoulette.js";
import { createRng, rollBuild } from "./roulette.js";

// SW-7478 (E17): Batch Roulette's rolls, duplicate avoidance, and single-entry reroll and remove.
const real = PROMPT_BUILDER_CATALOG;
const promptOf = (build) => assemblePrompt(build, real);

// A rolled build with the Subject and Environment steps pinned, as a user would set up a
// consistent character in a consistent place.
function pinnedCharacter(seed = 11) {
  let build = rollBuild(emptyBuild("woman"), real, createRng(seed));
  build = setStepPinned(build, real, "subject", true);
  return setStepPinned(build, real, "environment", true);
}

// Every step pinned: no roll can change anything.
function everythingPinned() {
  let build = rollBuild(emptyBuild("man"), real, createRng(5));
  for (const step of real.steps) build = setStepPinned(build, real, step.id, true);
  return build;
}

describe("Batch Roulette rolls (SW-7478)", () => {
  it("AC1: N = 4 gives 4 distinct prompts that all keep the pinned Subject and Environment text", () => {
    const base = pinnedCharacter();
    const subject = stepText(base, real, "subject");
    const environment = stepText(base, real, "environment");
    const entries = rollBatch(base, real, 4, createRng(3), promptOf);
    expect(entries).toHaveLength(4);
    expect(new Set(entries.map((entry) => promptKey(entry.prompt))).size).toBe(4);
    expect(duplicateCount(entries)).toBe(0);
    for (const entry of entries) {
      expect(stepText(entry.build, real, "subject")).toBe(subject);
      expect(stepText(entry.build, real, "environment")).toBe(environment);
      // The prompt is exactly what Replace would return for that roll.
      expect(entry.prompt).toBe(assemblePrompt(entry.build, real));
      expect(entry.prompt).toContain(subject);
    }
    expect(new Set(entries.map((entry) => entry.id)).size).toBe(4);
  });

  it("is reproducible from a seed and leaves the base build untouched", () => {
    const base = pinnedCharacter();
    const before = JSON.stringify(base);
    const prompts = (seed) => rollBatch(base, real, 6, createRng(seed), promptOf).map((entry) => entry.prompt);
    expect(prompts(9)).toEqual(prompts(9));
    expect(prompts(9)).not.toEqual(prompts(10));
    expect(JSON.stringify(base)).toBe(before);
  });

  it("keeps a hand-edited step's text in every entry", () => {
    const base = editStep(pinnedCharacter(), "pose", "leaning on a railing");
    for (const entry of rollBatch(base, real, 5, createRng(4), promptOf)) {
      expect(stepText(entry.build, real, "pose")).toBe("leaning on a railing");
    }
  });

  it("rolls again rather than repeat a prompt: 100 entries from a free build are all different", () => {
    const entries = rollBatch(emptyBuild(), real, BATCH_ROULETTE_MAX, createRng(1), promptOf);
    expect(entries).toHaveLength(BATCH_ROULETTE_MAX);
    expect(duplicateCount(entries)).toBe(0);
  });

  it("keeps the duplicates and counts them when the pins leave too few combinations", () => {
    const base = everythingPinned();
    let calls = 0;
    const counted = (build) => {
      calls += 1;
      return promptOf(build);
    };
    const entries = rollBatch(base, real, 3, createRng(2), counted);
    expect(entries).toHaveLength(3);
    expect(new Set(entries.map((entry) => entry.prompt))).toEqual(new Set([promptOf(base)]));
    expect(duplicateCount(entries)).toBe(2);
    // The first entry is new; each later one gives up after the bounded number of rolls.
    expect(calls).toBe(1 + 2 * DISTINCT_ATTEMPTS);
  });

  it("a fully pinned 100-entry batch stays fast (bounded retries)", () => {
    const base = everythingPinned();
    const started = performance.now();
    const entries = rollBatch(base, real, BATCH_ROULETTE_MAX, createRng(8), promptOf);
    const elapsed = performance.now() - started;
    expect(duplicateCount(entries)).toBe(BATCH_ROULETTE_MAX - 1);
    // Measured about 85 ms locally (see DISTINCT_ATTEMPTS); the bound leaves room for slow CI hosts.
    expect(elapsed).toBeLessThan(2000);
  });

  it("compares prompts without case or spacing differences", () => {
    expect(promptKey("  A red  Coat,\nboots ")).toBe("a red coat, boots");
    expect(duplicateCount([{ prompt: "A red coat" }, { prompt: "a  red coat " }, { prompt: "a blue coat" }])).toBe(1);
    expect(emptyCount([{ prompt: "" }, { prompt: "  " }, { prompt: "x" }])).toBe(2);
  });
});

describe("Batch Roulette entry edits (SW-7478)", () => {
  it("AC1: rerolling one entry changes only that entry, keeps its id, and avoids the other prompts", () => {
    const base = pinnedCharacter();
    const entries = rollBatch(base, real, 4, createRng(3), promptOf);
    const rerolled = rerollBatchEntry(entries, entries[1].id, base, real, createRng(77), promptOf);
    expect(rerolled).toHaveLength(4);
    expect(rerolled[0]).toBe(entries[0]);
    expect(rerolled[2]).toBe(entries[2]);
    expect(rerolled[3]).toBe(entries[3]);
    expect(rerolled[1].id).toBe(entries[1].id);
    expect(rerolled[1].prompt).not.toBe(entries[1].prompt);
    expect(duplicateCount(rerolled)).toBe(0);
    expect(stepText(rerolled[1].build, real, "subject")).toBe(stepText(base, real, "subject"));
  });

  it("AC1: removing one entry leaves the others exactly as they were", () => {
    const entries = rollBatch(pinnedCharacter(), real, 4, createRng(3), promptOf);
    const left = removeBatchEntry(entries, entries[2].id);
    expect(left).toEqual([entries[0], entries[1], entries[3]]);
  });

  it("returns the list as a batch result, one { prompt } per entry in order", () => {
    const entries = rollBatch(pinnedCharacter(), real, 3, createRng(3), promptOf);
    expect(batchResult(entries)).toEqual({
      mode: PROMPT_BUILDER_BATCH,
      prompts: entries.map((entry) => ({ prompt: entry.prompt })),
    });
  });

  it("reads a typed count as a whole number from 1 to the maximum", () => {
    expect(batchCount("4")).toBe(4);
    expect(batchCount(" 12 ")).toBe(12);
    expect(batchCount("250")).toBe(BATCH_ROULETTE_MAX);
    for (const bad of ["", "0", "-3", "2.5", "four", null]) expect(batchCount(bad)).toBeNull();
  });
});
