import { describe, expect, it } from "vitest";
import { cardinality, extractKeys, iterateBatch, joinPromptLines, splitPromptLines } from "../../promptBatch.js";
import { editStep, emptyBuild, setStepPinned, stepText } from "./buildState.js";
import { PROMPT_BUILDER_CATALOG } from "./catalog.js";
import { formatPrompt } from "./promptFormat.js";
import { PROMPT_FORMAT_DIRECTIVES } from "./returnPrompt.js";
import {
  BATCH_ROULETTE_MAX,
  batchCount,
  batchCountProblem,
  batchPromptText,
  batchResult,
  DISTINCT_ATTEMPTS,
  duplicateCount,
  emptyCount,
  hasUnsavedBatchList,
  negativePromptsByPrompt,
  overLimit,
  PROMPT_BUILDER_BATCH,
  promptKey,
  removeBatchEntry,
  rerollBatchEntry,
  rollBatch,
} from "./batchRoulette.js";
import { createRng, rollBuild } from "./roulette.js";

// SW-7478 (E17): Batch Roulette's rolls, duplicate avoidance, and single-entry reroll and remove.
const real = PROMPT_BUILDER_CATALOG;
// The builder's build-to-prompt function for a target model (none: phrases, no limit).
const formatFor = (model) => (build) => formatPrompt(build, real, model);
const formatOf = formatFor(null);
const promptOf = (build) => formatOf(build).prompt;
// A structured-prompt model (directive lines) and a model with the smallest prompt limit.
const STRUCTURED = { id: "structured", structuredPrompt: true };
const SHORT_WINDOW = { id: "short", image: {} };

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
    const entries = rollBatch(base, real, 4, createRng(3), formatOf);
    expect(entries).toHaveLength(4);
    expect(new Set(entries.map((entry) => promptKey(entry.prompt))).size).toBe(4);
    expect(duplicateCount(entries)).toBe(0);
    for (const entry of entries) {
      expect(stepText(entry.build, real, "subject")).toBe(subject);
      expect(stepText(entry.build, real, "environment")).toBe(environment);
      // The prompt is exactly what Replace would return for that roll.
      expect(entry.prompt).toBe(promptOf(entry.build));
      expect(entry).toMatchObject({ negativePrompt: "", length: entry.prompt.length, limit: null });
      expect(entry.prompt).toContain(subject);
    }
    expect(new Set(entries.map((entry) => entry.id)).size).toBe(4);
  });

  it("is reproducible from a seed and leaves the base build untouched", () => {
    const base = pinnedCharacter();
    const before = JSON.stringify(base);
    const prompts = (seed) => rollBatch(base, real, 6, createRng(seed), formatOf).map((entry) => entry.prompt);
    expect(prompts(9)).toEqual(prompts(9));
    expect(prompts(9)).not.toEqual(prompts(10));
    expect(JSON.stringify(base)).toBe(before);
  });

  it("keeps a hand-edited step's text in every entry", () => {
    const base = editStep(pinnedCharacter(), "pose", "leaning on a railing");
    for (const entry of rollBatch(base, real, 5, createRng(4), formatOf)) {
      expect(stepText(entry.build, real, "pose")).toBe("leaning on a railing");
    }
  });

  it("rolls again rather than repeat a prompt: 100 entries from a free build are all different", () => {
    const entries = rollBatch(emptyBuild(), real, BATCH_ROULETTE_MAX, createRng(1), formatOf);
    expect(entries).toHaveLength(BATCH_ROULETTE_MAX);
    expect(duplicateCount(entries)).toBe(0);
  });

  it("keeps the duplicates and counts them when the pins leave too few combinations", () => {
    const base = everythingPinned();
    let calls = 0;
    const counted = (build) => {
      calls += 1;
      return formatOf(build);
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
    const entries = rollBatch(base, real, BATCH_ROULETTE_MAX, createRng(8), formatOf);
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
    const entries = rollBatch(base, real, 4, createRng(3), formatOf);
    const rerolled = rerollBatchEntry(entries, entries[1].id, base, real, createRng(77), formatOf);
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
    const entries = rollBatch(pinnedCharacter(), real, 4, createRng(3), formatOf);
    const left = removeBatchEntry(entries, entries[2].id);
    expect(left).toEqual([entries[0], entries[1], entries[3]]);
  });

  it("returns the list as a batch result, one { prompt, negativePrompt } per entry in order", () => {
    const withNegative = (build) => ({ ...formatOf(build), negative: "blurry, lowres" });
    const entries = rollBatch(pinnedCharacter(), real, 3, createRng(3), withNegative);
    expect(batchResult(entries)).toEqual({
      mode: PROMPT_BUILDER_BATCH,
      prompts: entries.map((entry) => ({ prompt: entry.prompt, negativePrompt: "blurry, lowres" })),
      // Every entry has the same negative phrases: one set.
      negative: "blurry, lowres",
    });
  });

  it("returns the de-duplicated union of the entries' negative phrases when they differ", () => {
    const entries = [
      { prompt: "a fox", negativePrompt: "blurry, lowres" },
      { prompt: "a heron", negativePrompt: "Lowres, watermark" },
      { prompt: "a crane", negativePrompt: "" },
    ];
    expect(batchResult(entries).negative).toBe("blurry, lowres, watermark");
    expect(batchResult(entries.slice(2)).negative).toBe("");
  });

  it("reads a typed count as a whole number from 1 to the maximum, and refuses anything else with a reason", () => {
    expect(batchCount("4")).toBe(4);
    expect(batchCount(" 12 ")).toBe(12);
    expect(batchCount(String(BATCH_ROULETTE_MAX))).toBe(BATCH_ROULETTE_MAX);
    for (const bad of ["", "0", "-3", "2.5", "four", null, "250"]) expect(batchCount(bad)).toBeNull();
    expect(batchCountProblem("")).toBe("Enter how many prompts to roll.");
    expect(batchCountProblem("0")).toBe("Enter a whole number from 1 to 100.");
    expect(batchCountProblem("2.5")).toBe("Enter a whole number from 1 to 100.");
    expect(batchCountProblem("250")).toBe("Batch Roulette rolls at most 100 prompts at a time.");
    expect(batchCountProblem("100")).toBeNull();
  });
});

describe("Batch Roulette and the target model's format and limit (SW-7478, SW-7474)", () => {
  it("compares entries as the studio will send them: cut to the model's limit", () => {
    // A hand-written Pose longer than the limit hides every later step's roll after the cut.
    const long = `standing ${"very ".repeat(900)}still`;
    const base = editStep(pinnedCharacter(), "pose", long);
    const entries = rollBatch(base, real, 3, createRng(6), formatFor(SHORT_WINDOW));
    expect(entries.every((entry) => entry.limit === 4000 && overLimit(entry))).toBe(true);
    // The full prompts differ, but the cut prompts are one prompt three times.
    expect(new Set(entries.map((entry) => entry.prompt)).size).toBeGreaterThan(1);
    expect(duplicateCount(entries)).toBe(2);
    // With no limit the same rolls are all different.
    expect(duplicateCount(rollBatch(base, real, 3, createRng(6), formatOf))).toBe(0);
  });

  it("flags only the entries over the limit", () => {
    expect(overLimit({ length: 4001, limit: 4000 })).toBe(true);
    expect(overLimit({ length: 4000, limit: 4000 })).toBe(false);
    expect(overLimit({ length: 90000, limit: null })).toBe(false);
  });

  it("keeps a structured model's directive lines as one multi-line prompt in the batch", () => {
    const entries = rollBatch(pinnedCharacter(), real, 3, createRng(5), formatFor(STRUCTURED));
    const prompts = entries.map((entry) => entry.prompt);
    for (const prompt of prompts) {
      expect(prompt.split("\n").length).toBeGreaterThan(1);
      for (const line of prompt.split("\n")) expect(line).toMatch(/^[A-Z][A-Za-z ]*: \S/);
    }
    expect(formatFor(STRUCTURED)(entries[0].build).format).toBe(PROMPT_FORMAT_DIRECTIVES);
    // Saved as a batch, each prompt is a `---` block and loads back as the same three prompts.
    const text = joinPromptLines(prompts);
    expect(text.split("\n---\n")).toHaveLength(3);
    expect(splitPromptLines(text)).toEqual(prompts);
    expect(batchPromptText("Subject: a {{hero}}\n\n  Style: ink  ", PROMPT_FORMAT_DIRECTIVES)).toBe("Subject: a { {hero} }\nStyle: ink");
  });
});

describe("Batch Roulette entries as prompt-batch lines (SW-7478)", () => {
  it("keeps hand-typed {{…}} and line breaks literal: each entry stays one prompt with no batch variables", () => {
    const typed = "a {{hero}} with a {{red|blue}} cape\nstanding {{{tall}}}";
    expect(batchPromptText(typed)).toBe("a { {hero} } with a { {red|blue} } cape standing { { {tall} } }");
    const base = editStep(pinnedCharacter(), "pose", typed);
    const prompts = rollBatch(base, real, 3, createRng(4), formatOf).map((entry) => entry.prompt);
    for (const prompt of prompts) {
      expect(prompt).toContain("a { {hero} } with a { {red|blue} } cape standing");
      expect(prompt).not.toContain("\n");
    }
    // Saved and loaded as a batch, the list is still exactly these three prompts.
    const loaded = splitPromptLines(joinPromptLines(prompts));
    expect(loaded).toEqual(prompts);
    expect(extractKeys(loaded)).toEqual([]);
    expect(cardinality(loaded, [], 1)).toBe(3);
    expect([...iterateBatch(loaded, [])].map((entry) => entry.prompt)).toEqual(prompts);
  });

  it("tells whether the studio's batch list holds text no saved batch holds", () => {
    const saved = [{ id: "kept", prompts: ["a fox", "a heron"] }, { id: "multi", prompts: ["two\nlines"] }];
    expect(hasUnsavedBatchList("", saved, joinPromptLines)).toBe(false);
    expect(hasUnsavedBatchList("  \n ", saved, joinPromptLines)).toBe(false);
    expect(hasUnsavedBatchList("a fox\na heron", saved, joinPromptLines)).toBe(false);
    expect(hasUnsavedBatchList(joinPromptLines(["two\nlines"]), saved, joinPromptLines)).toBe(false);
    expect(hasUnsavedBatchList("a fox\na crane", saved, joinPromptLines)).toBe(true);
    expect(hasUnsavedBatchList("a fox", [], joinPromptLines)).toBe(true);
  });
});

describe("negativePromptsByPrompt (SW-7483)", () => {
  it("keys each prompt's own negative phrases by its line and leaves out prompts without any", () => {
    expect(negativePromptsByPrompt([
      { prompt: "a clean-shaven man", negativePrompt: "beard, stubble" },
      { prompt: "a bearded man", negativePrompt: "" },
    ])).toEqual({ "a clean-shaven man": "beard, stubble" });
  });
});
