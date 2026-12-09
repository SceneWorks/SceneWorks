import { describe, expect, it } from "vitest";
import {
  appendPhrase,
  assemblePrompt,
  clearStep,
  editStep,
  emptyBuild,
  filledStepCount,
  hasUnreturnedWork,
  isStepEdited,
  reducePromptBuild,
  removePhrase,
  stepText,
  toggleOption,
} from "./buildState.js";
import { resolvePromptBuilderCatalog } from "./catalog.js";
import { applyBuiltPrompt } from "./returnPrompt.js";

const option = (id, phrase) => ({ id, title: id, phrase, tag: id });
const catalog = resolvePromptBuilderCatalog({
  schemaVersion: 1,
  steps: [
    {
      id: "subject",
      title: "Subject",
      categories: [
        { id: "age", title: "Age", selection: "single", options: [option("young", "a young adult"), option("old", "an elderly person")] },
        { id: "hair", title: "Hair", selection: "single", options: [option("curly", "curly hair"), option("bald", "a shaved head")] },
      ],
    },
    {
      id: "clothing",
      title: "Clothing",
      categories: [
        { id: "accessories", title: "Accessories", selection: "multiple", options: [option("hat", "a felt hat"), option("scarf", "a wool scarf"), option("watch", "a wristwatch.")] },
      ],
    },
    {
      id: "environment",
      title: "Environment",
      categories: [{ id: "setting", title: "Setting", selection: "single", options: [option("beach", "on a beach"), option("forest", "in a forest")] }],
    },
  ],
}, { styleGroups: [], appearanceEntries: [] });

function pick(build, ...picks) {
  return picks.reduce((state, [categoryId, optionId]) => toggleOption(state, catalog, categoryId, optionId), build);
}

describe("Prompt Builder build state (SW-7472)", () => {
  it("replaces a single-select pick, toggles it off again, and keeps multi-select picks in pick order", () => {
    let build = pick(emptyBuild(), ["age", "young"], ["age", "old"]);
    expect(build.selections.age).toEqual(["old"]);
    build = pick(build, ["age", "old"]);
    expect(build.selections).toEqual({});
    build = pick(build, ["accessories", "scarf"], ["accessories", "hat"]);
    expect(build.selections.accessories).toEqual(["scarf", "hat"]);
    expect(stepText(build, catalog, "clothing")).toBe("a wool scarf, a felt hat");
  });

  it("assembles the steps' text in step order, whatever order the picks came in", () => {
    const build = pick(emptyBuild(), ["setting", "beach"], ["accessories", "watch"], ["hair", "curly"], ["age", "young"]);
    expect(stepText(build, catalog, "subject")).toBe("a young adult, curly hair");
    expect(assemblePrompt(build, catalog)).toBe("a young adult, curly hair, a wristwatch, on a beach");
    expect(filledStepCount(build, catalog)).toBe(3);
  });

  it("keeps a hand-edited step's text when other steps change", () => {
    let build = pick(emptyBuild(), ["age", "young"]);
    build = editStep(build, "subject", "my own subject");
    build = pick(build, ["setting", "forest"], ["accessories", "hat"], ["setting", "beach"]);
    expect(stepText(build, catalog, "subject")).toBe("my own subject");
    expect(isStepEdited(build, "subject")).toBe(true);
    expect(assemblePrompt(build, catalog)).toBe("my own subject, a felt hat, on a beach");
  });

  it("adds and removes phrases inside an edited step's own text", () => {
    let build = editStep(emptyBuild(), "subject", "a dancer");
    build = pick(build, ["hair", "curly"]);
    expect(stepText(build, catalog, "subject")).toBe("a dancer, curly hair");
    build = pick(build, ["hair", "bald"]);
    expect(stepText(build, catalog, "subject")).toBe("a dancer, a shaved head");
    build = pick(build, ["hair", "bald"]);
    expect(stepText(build, catalog, "subject")).toBe("a dancer");
  });

  it("leaves an edited step's text alone when an unpicked phrase was reworded", () => {
    let build = pick(emptyBuild(), ["hair", "curly"]);
    build = editStep(build, "subject", "tight curls");
    build = pick(build, ["hair", "curly"]);
    expect(stepText(build, catalog, "subject")).toBe("tight curls");
  });

  it("clears one step's picks, text and edited flag, or everything", () => {
    let build = pick(emptyBuild(), ["age", "young"], ["setting", "beach"]);
    build = editStep(build, "subject", "custom");
    build = clearStep(build, catalog, "subject");
    expect(stepText(build, catalog, "subject")).toBe("");
    expect(isStepEdited(build, "subject")).toBe(false);
    expect(build.selections).toEqual({ setting: ["beach"] });
    expect(reducePromptBuild(build, { type: "clearAll" }, catalog)).toEqual(emptyBuild());
  });

  it("reports unreturned work only while picks or typed text exist", () => {
    expect(hasUnreturnedWork(emptyBuild())).toBe(false);
    expect(hasUnreturnedWork(editStep(emptyBuild(), "subject", "  "))).toBe(false);
    expect(hasUnreturnedWork(editStep(emptyBuild(), "subject", "typed"))).toBe(true);
    expect(hasUnreturnedWork(pick(emptyBuild(), ["age", "young"]))).toBe(true);
  });

  it("ignores unknown categories and options, and stays plain serializable data", () => {
    const build = pick(emptyBuild(), ["age", "young"], ["age", "nope"], ["nope", "young"]);
    expect(build.selections).toEqual({ age: ["young"] });
    expect(JSON.parse(JSON.stringify(editStep(build, "subject", "x")))).toEqual(editStep(build, "subject", "x"));
  });

  it("joins and removes phrases with tidy separators", () => {
    expect(appendPhrase("", "a cat.")).toBe("a cat");
    expect(appendPhrase("a dog,", "a cat")).toBe("a dog, a cat");
    expect(removePhrase("a, b, c", "b")).toBe("a, c");
    expect(removePhrase("a, b", "a")).toBe("b");
    expect(removePhrase("a, b", "z")).toBe("a, b");
  });
});

describe("applyBuiltPrompt (SW-7472)", () => {
  it("replaces or appends the built prompt", () => {
    expect(applyBuiltPrompt("old idea", "new prompt", "replace")).toBe("new prompt");
    expect(applyBuiltPrompt("old idea", "new prompt", "append")).toBe("old idea, new prompt");
    expect(applyBuiltPrompt("old idea.", "new prompt", "append")).toBe("old idea. new prompt");
    expect(applyBuiltPrompt("   ", "new prompt", "append")).toBe("new prompt");
  });
});
