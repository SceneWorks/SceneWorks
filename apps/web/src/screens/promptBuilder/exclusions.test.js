import { describe, expect, it } from "vitest";
import { emptyBuild, switchVariant, toggleOption } from "./buildState.js";
import { PROMPT_BUILDER_CATALOG, resolvePromptBuilderCatalog } from "./catalog.js";
import { activeConflicts, candidateConflicts, describeConflict, exclusionsFor } from "./exclusions.js";

const option = (id, title) => ({ id, title, phrase: title.toLowerCase(), tag: id });
const catalog = resolvePromptBuilderCatalog({
  schemaVersion: 1,
  steps: [
    {
      id: "subject",
      title: "Subject",
      categories: [
        { id: "hair", title: "Hair", selection: "single", options: [option("bald", "Shaved head"), option("curly", "Curly")] },
        { id: "colour", title: "Hair colour", selection: "single", options: [option("red", "Copper red"), option("black", "Black")] },
        {
          id: "beard",
          title: "Facial hair",
          selection: "single",
          subjectVariants: true,
          options: [{ id: "full-beard", title: "Full beard", variants: { man: { phrase: "a full beard", tag: "beard" } } }],
        },
      ],
    },
    {
      id: "clothing",
      title: "Clothing",
      categories: [
        { id: "shoes", title: "Footwear", selection: "single", options: [option("barefoot", "Barefoot"), option("boots", "Boots")] },
        { id: "extras", title: "Accessories", selection: "multiple", options: [option("hat", "Hat"), option("hood", "Hood")] },
      ],
    },
    {
      id: "environment",
      title: "Environment",
      categories: [{ id: "weather", title: "Weather", selection: "single", options: [option("snow", "Snowfall"), option("clear", "Clear sky")] }],
    },
  ],
  exclusions: [
    { option: "bald", category: "colour" },
    { options: ["barefoot", "snow"] },
    { options: ["hat", "hood"] },
    { option: "full-beard", category: "weather" },
  ],
}, { styleGroups: [], appearanceEntries: [] });

function pick(build, ...picks) {
  return picks.reduce((state, [categoryId, optionId]) => toggleOption(state, catalog, categoryId, optionId), build);
}

describe("Prompt Builder exclusions (SW-7475)", () => {
  it("lists no conflict for a build without excluded picks", () => {
    expect(activeConflicts(pick(emptyBuild(), ["hair", "curly"], ["colour", "red"], ["shoes", "boots"], ["weather", "snow"]), catalog)).toEqual([]);
  });

  it("reports an option-to-category conflict and an option pair, each naming both sides", () => {
    const build = pick(emptyBuild(), ["hair", "bald"], ["colour", "red"], ["shoes", "barefoot"], ["weather", "snow"]);
    const conflicts = activeConflicts(build, catalog);
    expect(conflicts).toEqual([
      {
        exclusion: { type: "category", option: "bald", category: "colour" },
        option: { stepId: "subject", categoryId: "hair", optionId: "bald" },
        others: [{ stepId: "subject", categoryId: "colour", optionId: "red" }],
      },
      {
        exclusion: { type: "options", options: ["barefoot", "snow"] },
        option: { stepId: "clothing", categoryId: "shoes", optionId: "barefoot" },
        others: [{ stepId: "environment", categoryId: "weather", optionId: "snow" }],
      },
    ]);
    expect(conflicts.map((conflict) => describeConflict(conflict, catalog, build.variant))).toEqual([
      '"Shaved head" and Hair colour "Copper red" exclude each other.',
      '"Barefoot" and "Snowfall" exclude each other.',
    ]);
  });

  it("checks a candidate against the other picks, ignoring the pick a single-select candidate replaces", () => {
    let build = pick(emptyBuild(), ["hair", "curly"], ["colour", "red"]);
    expect(candidateConflicts(build, catalog, "hair", "bald").map((conflict) => conflict.exclusion))
      .toEqual([{ type: "category", option: "bald", category: "colour" }]);
    expect(candidateConflicts(build, catalog, "hair", "curly")).toEqual([]);
    // From the category side: a colour candidate conflicts with the picked shaved head.
    build = pick(emptyBuild(), ["hair", "bald"], ["colour", "red"]);
    expect(candidateConflicts(build, catalog, "colour", "black")).toHaveLength(1);
    // The single-select candidate replaces the current pick, so the old pick never conflicts with it.
    build = pick(emptyBuild(), ["shoes", "barefoot"]);
    expect(candidateConflicts(build, catalog, "shoes", "boots")).toEqual([]);
    expect(candidateConflicts(build, catalog, "weather", "snow")).toHaveLength(1);
    // A multi-select candidate keeps the category's other picks.
    build = pick(emptyBuild(), ["extras", "hat"]);
    expect(candidateConflicts(build, catalog, "extras", "hood")).toHaveLength(1);
  });

  it("ignores a candidate or pick the build's variant does not offer", () => {
    const man = pick(emptyBuild("man"), ["beard", "full-beard"], ["weather", "snow"]);
    expect(activeConflicts(man, catalog)).toHaveLength(1);
    const woman = switchVariant(man, catalog, "woman").build;
    expect(activeConflicts(woman, catalog)).toEqual([]);
    expect(candidateConflicts(pick(emptyBuild("woman"), ["weather", "snow"]), catalog, "beard", "full-beard")).toEqual([]);
    expect(candidateConflicts(pick(emptyBuild("person"), ["weather", "snow"]), catalog, "no-such", "x")).toEqual([]);
  });

  it("finds every exclusion an option takes part in, from either side", () => {
    expect(exclusionsFor(catalog, "hair", "bald")).toEqual([{ type: "category", option: "bald", category: "colour" }]);
    expect(exclusionsFor(catalog, "colour", "red")).toEqual([{ type: "category", option: "bald", category: "colour" }]);
    expect(exclusionsFor(catalog, "weather", "snow")).toEqual([
      { type: "options", options: ["barefoot", "snow"] },
      { type: "category", option: "full-beard", category: "weather" },
    ]);
    expect(exclusionsFor(catalog, "shoes", "boots")).toEqual([]);
  });

  it("names both sides of every shipped exclusion when both are picked", () => {
    for (const exclusion of PROMPT_BUILDER_CATALOG.exclusions) {
      const sides = exclusion.type === "options" ? exclusion.options : [exclusion.option];
      let build = emptyBuild();
      for (const id of sides) build = toggleOption(build, PROMPT_BUILDER_CATALOG, PROMPT_BUILDER_CATALOG.categoryIdByOption.get(id), id);
      if (exclusion.type === "category") {
        const first = PROMPT_BUILDER_CATALOG.categoryById.get(exclusion.category).options[0];
        build = toggleOption(build, PROMPT_BUILDER_CATALOG, exclusion.category, first.id);
      }
      const conflicts = activeConflicts(build, PROMPT_BUILDER_CATALOG);
      expect(conflicts.map((conflict) => conflict.exclusion)).toEqual([exclusion]);
      expect(describeConflict(conflicts[0], PROMPT_BUILDER_CATALOG, build.variant)).toMatch(/^".+" and .*".+" exclude each other\.$/);
    }
  });
});
