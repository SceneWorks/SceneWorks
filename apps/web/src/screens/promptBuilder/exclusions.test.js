import { describe, expect, it } from "vitest";
import { emptyBuild, switchVariant, toggleOption } from "./buildState.js";
import { catalogView, PROMPT_BUILDER_CATALOG, resolvePromptBuilderCatalog, SUBJECT_VARIANTS } from "./catalog.js";
import { activeConflicts, candidateConflicts, describeConflict, exclusionsFor } from "./exclusions.js";
import { createRng } from "./roulette.js";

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

// The straightforward computation the indexed checks replaced (SW-7476): every pick of the build
// against every exclusion. Kept here as the reference the indexed version must agree with.
function referencePicks(build, catalog) {
  const view = catalogView(catalog, build.variant);
  const picks = [];
  for (const step of view.steps) {
    for (const category of step.categories) {
      const ids = build.selections?.[category.id] ?? [];
      for (const option of category.options) {
        if (ids.includes(option.id)) picks.push({ stepId: step.id, categoryId: category.id, optionId: option.id });
      }
    }
  }
  return picks;
}

function referenceConflictsAmong(picks, catalog) {
  const byOption = new Map(picks.map((pick) => [pick.optionId, pick]));
  const conflicts = [];
  for (const exclusion of catalog.exclusions ?? []) {
    if (exclusion.type === "options") {
      const [first, second] = exclusion.options.map((id) => byOption.get(id));
      if (first && second) conflicts.push({ exclusion, option: first, others: [second] });
      continue;
    }
    const option = byOption.get(exclusion.option);
    const others = option ? picks.filter((pick) => pick.categoryId === exclusion.category) : [];
    if (others.length) conflicts.push({ exclusion, option, others });
  }
  return conflicts;
}

function referenceCandidateConflicts(build, catalog, categoryId, optionId) {
  const view = catalogView(catalog, build.variant);
  const category = view.categoryById.get(categoryId);
  if (!category?.options.some((option) => option.id === optionId)) return [];
  const candidate = { stepId: category.stepId, categoryId, optionId };
  const others = referencePicks(build, catalog).filter(
    (pick) => pick.categoryId !== categoryId || (category.selection === "multiple" && pick.optionId !== optionId),
  );
  return referenceConflictsAmong([...others, candidate], catalog).filter(
    (conflict) => conflict.option === candidate || conflict.others.includes(candidate),
  );
}

describe("Indexed exclusion checks (SW-7476)", () => {
  it("agree with checking every pick against every exclusion, across many random builds on the shipped catalog", () => {
    const catalog = PROMPT_BUILDER_CATALOG;
    const categories = [...catalog.categoryById.values()];
    const named = [...new Set(catalog.exclusions.flatMap((exclusion) => (exclusion.type === "options" ? exclusion.options : [exclusion.option])))];
    let conflictsSeen = 0;
    let candidateConflictsSeen = 0;
    for (let seed = 1; seed <= 100; seed += 1) {
      const rng = createRng(seed);
      const choose = (items) => items[Math.floor(rng() * items.length)];
      // Raw picks straight from the master catalog: excluded pairs, options the variant lacks,
      // several picks in a single-select category and repeats are all fair game here.
      const selections = {};
      for (const category of categories) {
        if (rng() < 0.45) selections[category.id] = Array.from({ length: 1 + Math.floor(rng() * 3) }, () => choose(category.options).id);
      }
      for (let extra = 0; extra < 6; extra += 1) {
        const optionId = choose(named);
        const categoryId = catalog.categoryIdByOption.get(optionId);
        selections[categoryId] = [...(selections[categoryId] ?? []), optionId];
      }
      const build = { ...emptyBuild(choose(SUBJECT_VARIANTS)), selections };
      const conflicts = activeConflicts(build, catalog);
      expect(conflicts).toEqual(referenceConflictsAmong(referencePicks(build, catalog), catalog));
      conflictsSeen += conflicts.length;
      for (let check = 0; check < 16; check += 1) {
        const optionId = check % 2 ? choose(named) : choose(choose(categories).options).id;
        const categoryId = catalog.categoryIdByOption.get(optionId);
        const indexed = candidateConflicts(build, catalog, categoryId, optionId);
        expect(indexed).toEqual(referenceCandidateConflicts(build, catalog, categoryId, optionId));
        candidateConflictsSeen += indexed.length;
      }
    }
    // The builds really did break exclusions, so the agreement covers non-empty results.
    expect(conflictsSeen).toBeGreaterThan(100);
    expect(candidateConflictsSeen).toBeGreaterThan(100);
  });
});
