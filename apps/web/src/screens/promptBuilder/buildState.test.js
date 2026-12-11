import { describe, expect, it } from "vitest";
import {
  appendPhrase,
  clearStep,
  DROP_NOT_IN_VARIANT,
  DROP_SINGLE_SELECT,
  DROP_UNKNOWN_CATEGORY,
  DROP_UNKNOWN_OPTION,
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
import { applyBuiltPrompt, mergeNegativePhrases, PROMPT_FORMAT_DIRECTIVES, PROMPT_FORMAT_PHRASES } from "./returnPrompt.js";

// The non-empty step texts in step order (the prompt itself is promptFormat.js `formatPrompt`).
const stepsText = (build, catalog) => catalog.steps.map((step) => stepText(build, catalog, step.id)).filter((text) => text.trim());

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
    expect(stepsText(build, catalog)).toEqual(["a young adult, curly hair", "a wristwatch", "on a beach"]);
    expect(filledStepCount(build, catalog)).toBe(3);
  });

  it("keeps a hand-edited step's text when other steps change", () => {
    let build = pick(emptyBuild(), ["age", "young"]);
    build = editStep(build, "subject", "my own subject");
    build = pick(build, ["setting", "forest"], ["accessories", "hat"], ["setting", "beach"]);
    expect(stepText(build, catalog, "subject")).toBe("my own subject");
    expect(isStepEdited(build, "subject")).toBe(true);
    expect(stepsText(build, catalog)).toEqual(["my own subject", "a felt hat", "on a beach"]);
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
            { ...variantOption("gown", { woman: wording("an evening gown") }), title: "Evening gown" },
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
    expect(emptyBuild()).toEqual({ version: 1, variant: "person", selections: {}, edits: {}, roulette: { variantPinned: false, categoryStates: {}, pinnedOptions: {} } });
    expect(emptyBuild("man").variant).toBe("man");
    expect(emptyBuild("robot").variant).toBe("person");
    const build = pickIn(emptyBuild("woman"), ["age", "young"]);
    expect(reducePromptBuild(build, { type: "clearAll" }, variantCatalog)).toEqual(emptyBuild("woman"));
  });

  it("normalizeBuild reads an older build without a variant or version as a Person version 1 build", () => {
    expect(normalizeBuild({ selections: { age: ["young"] }, edits: { subject: "typed" } }, variantCatalog)).toEqual({
      build: { version: 1, variant: "person", selections: { age: ["young"] }, edits: { subject: "typed" }, roulette: { variantPinned: false, categoryStates: {}, pinnedOptions: {} } },
      dropped: [],
      unreadable: null,
    });
    expect(normalizeBuild(null, variantCatalog)).toEqual({ build: emptyBuild(), dropped: [], unreadable: null });
  });

  it("normalizeBuild keeps only the first valid id of a single-select category", () => {
    const { build, dropped } = normalizeBuild({ version: 1, variant: "man", selections: { age: ["young", "young"], beard: ["nope", "full-beard"], outfit: ["suit"] } }, variantCatalog);
    expect(build.selections).toEqual({ age: ["young"], beard: ["full-beard"], outfit: ["suit"] });
    expect(dropped).toEqual([{ categoryId: "beard", optionId: "nope", title: "nope", reason: DROP_UNKNOWN_OPTION }]);
    const multiple = normalizeBuild({ variant: "person", selections: { setting: ["beach", "beach"], colour: ["red"] } }, variantCatalog);
    expect(multiple.build.selections).toEqual({ setting: ["beach"], colour: ["red"] });
    const forest = resolvePromptBuilderCatalog({
      schemaVersion: 1,
      steps: [{ id: "environment", title: "Environment", categories: [
        { id: "setting", title: "Setting", selection: "single", options: [option("beach", "on a beach"), option("forest", "in a forest")] },
      ] }],
    }, { styleGroups: [], appearanceEntries: [] });
    expect(normalizeBuild({ selections: { setting: ["forest", "beach"] } }, forest)).toEqual({
      build: { ...emptyBuild(), selections: { setting: ["forest"] } },
      dropped: [{ categoryId: "setting", optionId: "beach", title: "beach", reason: DROP_SINGLE_SELECT }],
      unreadable: null,
    });
  });

  it("normalizeBuild drops ids that do not exist or that the variant does not offer, naming them by catalog title", () => {
    const { build, dropped } = normalizeBuild({
      version: 1,
      variant: "woman",
      selections: { age: ["young"], beard: ["full-beard"], outfit: ["gown", 3, "ghost"], gone: ["x"] },
      edits: { subject: "typed", nowhere: "lost", clothing: 7 },
    }, variantCatalog);
    expect(build).toEqual({ version: 1, variant: "woman", selections: { age: ["young"], outfit: ["gown"] }, edits: { subject: "typed" }, roulette: { variantPinned: false, categoryStates: {}, pinnedOptions: {} } });
    expect(dropped).toEqual([
      { categoryId: "beard", optionId: "full-beard", title: "full-beard", reason: DROP_NOT_IN_VARIANT },
      { categoryId: "outfit", optionId: "ghost", title: "ghost", reason: DROP_UNKNOWN_OPTION },
      { categoryId: "gone", optionId: "x", title: "x", reason: DROP_UNKNOWN_CATEGORY },
    ]);
  });

  it("normalizeBuild maps an unknown variant to Person and drops the picks Person lacks", () => {
    const { build, dropped } = normalizeBuild({ variant: "robot", selections: { outfit: ["gown", "suit"], beard: ["full-beard"] } }, variantCatalog);
    expect(build.variant).toBe("person");
    expect(build.selections).toEqual({ outfit: ["suit"], beard: ["full-beard"] });
    expect(dropped).toEqual([{ categoryId: "outfit", optionId: "gown", title: "Evening gown", reason: DROP_NOT_IN_VARIANT }]);
  });

  it("normalizeBuild refuses an unsupported version or non-object data instead of reading it as version 1", () => {
    for (const version of [2, 0, "1", null]) {
      const result = normalizeBuild({ version, variant: "man", selections: { age: ["young"] } }, variantCatalog);
      expect(result.build).toEqual(emptyBuild());
      expect(result.dropped).toEqual([]);
      expect(result.unreadable).toMatch(/cannot read/);
    }
    for (const raw of [[], "build", 3]) {
      const result = normalizeBuild(raw, variantCatalog);
      expect(result.build).toEqual(emptyBuild());
      expect(result.unreadable).toMatch(/not in a format/);
    }
  });

  it("assembles each variant's own wording and ignores picks the variant does not offer", () => {
    const build = pickIn(emptyBuild("man"), ["age", "young"], ["beard", "full-beard"], ["outfit", "gown"]);
    expect(build.selections).toEqual({ age: ["young"], beard: ["full-beard"] });
    expect(stepsText(build, variantCatalog)).toEqual(["a young man, a full beard"]);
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

  it("names a dropped pick the old variant hid by its catalog title, not its raw id", () => {
    // A hidden pick: Man does not offer the gown, but the stored selection still holds it.
    const build = { ...emptyBuild("man"), selections: { outfit: ["gown", "suit"] } };
    const { build: next, dropped } = switchVariant(build, variantCatalog, "person");
    expect(dropped).toEqual([
      { stepId: "clothing", categoryId: "outfit", categoryTitle: "Outfit", optionId: "gown", title: "Evening gown" },
    ]);
    expect(next.selections).toEqual({ outfit: ["suit"] });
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

  it("appends directive lines on a new line (SW-7474)", () => {
    expect(applyBuiltPrompt("Subject: a man\n", "Style: noir", "append", PROMPT_FORMAT_DIRECTIVES)).toBe("Subject: a man\nStyle: noir");
    expect(applyBuiltPrompt("Subject: a man.", "Style: noir", "append", PROMPT_FORMAT_DIRECTIVES)).toBe("Subject: a man.\nStyle: noir");
    expect(applyBuiltPrompt("", "Style: noir", "append", PROMPT_FORMAT_DIRECTIVES)).toBe("Style: noir");
    expect(applyBuiltPrompt("Subject: a man", "Style: noir", "replace", PROMPT_FORMAT_DIRECTIVES)).toBe("Style: noir");
    expect(applyBuiltPrompt("a man", "noir", "append", PROMPT_FORMAT_PHRASES)).toBe("a man, noir");
  });
});

describe("mergeNegativePhrases (SW-7474)", () => {
  it("adds only the phrases the negative prompt lacks, compared by comma part in any case", () => {
    expect(mergeNegativePhrases("lowres, bad anatomy", "beard, Bad Anatomy, stubble, beard")).toBe("lowres, bad anatomy, beard, stubble");
    expect(mergeNegativePhrases("lowres, bad anatomy.", "beard")).toBe("lowres, bad anatomy. beard");
    expect(mergeNegativePhrases("", "beard, stubble")).toBe("beard, stubble");
    expect(mergeNegativePhrases(null, "beard")).toBe("beard");
    expect(mergeNegativePhrases("lowres, beard", "BEARD")).toBe("lowres, beard");
    // "bad" is not a comma part of "bad anatomy", so it is added.
    expect(mergeNegativePhrases("bad anatomy", "bad")).toBe("bad anatomy, bad");
  });
});
