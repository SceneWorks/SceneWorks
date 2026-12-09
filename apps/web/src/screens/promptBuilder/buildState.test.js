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
  normalizeBuild,
  reducePromptBuild,
  removePhrase,
  replacePhrase,
  stepText,
  switchVariant,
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
    expect(removePhrase("a, b.", "b")).toBe("a");
  });

  it("removes only a whole comma-separated part, never a match inside hand-typed words", () => {
    expect(removePhrase("outstanding light, standing", "standing")).toBe("outstanding light");
    expect(removePhrase("standing tall, standing", "standing")).toBe("standing tall");
    expect(removePhrase("outstanding light", "standing")).toBe("outstanding light");
    expect(removePhrase("Standing, x", "standing")).toBe("Standing, x");
    // A phrase with its own commas still matches as one part.
    expect(removePhrase("a dancer, warm skin, soft greens, dusk", "warm skin, soft greens.")).toBe("a dancer, dusk");
  });

  it("unpicking a tile leaves a longer hand-typed word that contains its phrase intact", () => {
    let build = editStep(emptyBuild(), "environment", "a sunlit forest path");
    build = pick(build, ["setting", "forest"]);
    expect(stepText(build, catalog, "environment")).toBe("a sunlit forest path, in a forest");
    build = editStep(build, "environment", "within a forest glade, in a forest");
    build = pick(build, ["setting", "forest"]);
    expect(stepText(build, catalog, "environment")).toBe("within a forest glade");
  });
});

const variantOption = (id, variants) => ({ id, title: id, variants });
const wording = (phrase) => ({ phrase, tag: phrase });
const variantCatalog = resolvePromptBuilderCatalog({
  schemaVersion: 1,
  steps: [
    {
      id: "subject",
      title: "Subject",
      categories: [
        {
          id: "age",
          title: "Age",
          selection: "single",
          subjectVariants: true,
          options: [variantOption("young", {
            man: wording("a young man"),
            woman: wording("a young woman"),
            person: wording("a young person"),
          })],
        },
        {
          id: "beard",
          title: "Facial hair",
          selection: "single",
          subjectVariants: true,
          options: [variantOption("full-beard", { man: wording("a full beard"), person: wording("a full beard") })],
        },
        { id: "colour", title: "Hair colour", selection: "single", options: [option("red", "red hair")] },
      ],
    },
    {
      id: "clothing",
      title: "Clothing",
      categories: [
        {
          id: "outfit",
          title: "Outfit",
          selection: "multiple",
          subjectVariants: true,
          options: [
            variantOption("gown", { woman: wording("an evening gown") }),
            variantOption("suit", { man: wording("a suit and tie"), woman: wording("a trouser suit"), person: wording("a suit") }),
          ],
        },
      ],
    },
    {
      id: "environment",
      title: "Environment",
      categories: [{ id: "setting", title: "Setting", selection: "single", options: [option("beach", "on a beach")] }],
    },
  ],
}, { styleGroups: [], appearanceEntries: [] });

function pickIn(build, ...picks) {
  return picks.reduce((state, [categoryId, optionId]) => toggleOption(state, variantCatalog, categoryId, optionId), build);
}

describe("Prompt Builder subject variants (SW-7475)", () => {
  it("starts a fresh build as Person and keeps the variant through Clear all", () => {
    expect(emptyBuild()).toEqual({ version: 1, variant: "person", selections: {}, edits: {} });
    expect(emptyBuild("man").variant).toBe("man");
    expect(emptyBuild("robot").variant).toBe("person");
    const build = pickIn(emptyBuild("woman"), ["age", "young"]);
    expect(reducePromptBuild(build, { type: "clearAll" }, variantCatalog)).toEqual(emptyBuild("woman"));
  });

  it("loads an older build without a variant, or malformed data, as a safe Person build", () => {
    expect(normalizeBuild({ version: 1, selections: { age: ["young"] }, edits: { subject: "typed" } })).toEqual({
      version: 1, variant: "person", selections: { age: ["young"] }, edits: { subject: "typed" },
    });
    expect(normalizeBuild({ variant: "man", selections: { age: "young", beard: [], outfit: ["suit", 3, "suit"] }, edits: { subject: 7 } })).toEqual({
      version: 1, variant: "man", selections: { outfit: ["suit"] }, edits: {},
    });
    expect(normalizeBuild(null)).toEqual(emptyBuild());
    expect(normalizeBuild([])).toEqual(emptyBuild());
  });

  it("assembles each variant's own wording and ignores picks the variant does not offer", () => {
    const build = pickIn(emptyBuild("man"), ["age", "young"], ["beard", "full-beard"], ["outfit", "gown"]);
    expect(build.selections).toEqual({ age: ["young"], beard: ["full-beard"] });
    expect(assemblePrompt(build, variantCatalog)).toBe("a young man, a full beard");
  });

  it("keeps every selection the new variant offers, drops the rest and lists them; variant-free steps are untouched", () => {
    let build = pickIn(emptyBuild("person"), ["age", "young"], ["beard", "full-beard"], ["colour", "red"], ["outfit", "suit"], ["setting", "beach"]);
    const { build: next, dropped } = switchVariant(build, variantCatalog, "woman");
    expect(next.variant).toBe("woman");
    expect(next.selections).toEqual({ age: ["young"], colour: ["red"], outfit: ["suit"], setting: ["beach"] });
    expect(dropped).toEqual([
      { stepId: "subject", categoryId: "beard", categoryTitle: "Facial hair", optionId: "full-beard", title: "full-beard" },
    ]);
    // Steps nobody edited re-derive in the new wording.
    expect(stepText(next, variantCatalog, "subject")).toBe("a young woman, red hair");
    expect(stepText(next, variantCatalog, "clothing")).toBe("a trouser suit");
    expect(stepText(next, variantCatalog, "environment")).toBe(stepText(build, variantCatalog, "environment"));
    // The reducer action produces the same build.
    expect(reducePromptBuild(build, { type: "setVariant", variant: "woman" }, variantCatalog)).toEqual(next);
    build = pickIn(next, ["outfit", "gown"]);
    const back = switchVariant(build, variantCatalog, "man");
    expect(back.dropped.map((item) => item.optionId)).toEqual(["gown"]);
    expect(back.build.selections.outfit).toEqual(["suit"]);
  });

  it("returns the build unchanged for the same or an unknown variant", () => {
    const build = pickIn(emptyBuild("man"), ["beard", "full-beard"]);
    expect(switchVariant(build, variantCatalog, "man")).toEqual({ build, dropped: [] });
    expect(switchVariant(build, variantCatalog, "robot")).toEqual({ build, dropped: [] });
  });

  it("in a hand-edited step removes a dropped phrase and swaps a kept one only where it stands as a whole part", () => {
    let build = pickIn(emptyBuild("man"), ["age", "young"], ["beard", "full-beard"]);
    build = editStep(build, "subject", "a young man, a full beard, smiling");
    let next = switchVariant(build, variantCatalog, "woman").build;
    expect(stepText(next, variantCatalog, "subject")).toBe("a young woman, smiling");
    expect(isStepEdited(next, "subject")).toBe(true);

    // A reworded phrase is the user's text: nothing to swap or remove.
    build = editStep(build, "subject", "a young man's portrait, full beard");
    next = switchVariant(build, variantCatalog, "woman").build;
    expect(stepText(next, variantCatalog, "subject")).toBe("a young man's portrait, full beard");
    expect(next.selections).toEqual({ age: ["young"] });
  });

  it("replaces only a whole comma-separated part", () => {
    expect(replacePhrase("a young man, smiling", "a young man", "a young woman")).toBe("a young woman, smiling");
    expect(replacePhrase("smiling, a young man.", "a young man", "a young woman")).toBe("smiling, a young woman.");
    expect(replacePhrase("a young manly look", "a young man", "a young woman")).toBe("a young manly look");
    expect(replacePhrase("text", "", "x")).toBe("text");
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
